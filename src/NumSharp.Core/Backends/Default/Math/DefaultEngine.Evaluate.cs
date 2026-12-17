using System;
using System.Collections.Concurrent;
using System.Globalization;
using System.Text;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Kernels;

namespace NumSharp.Backends
{
    /// <summary>
    /// np.evaluate — fused expression evaluation (roadmap Wave 6.1).
    ///
    /// Compiles an <see cref="NDExpr"/> tree to ONE NDIter pass: every
    /// elementwise node runs inside a single inner-loop kernel, so a chained
    /// expression like (a-b)/(a+b) reads each operand once and writes the
    /// result once — no intermediate arrays, no extra memory traffic. The POC
    /// measured 2.8–5.4× over NumPy's unfused ufunc chains for exactly these
    /// shapes.
    ///
    /// Semantics:
    ///   • dtypes follow NumPy 2.x result_type per NODE (NDExpr.Typing.cs):
    ///     the fused result is bit-compatible with the unfused NumPy sequence,
    ///     including int32 wraparound before promotion.
    ///   • operands broadcast together exactly like a ufunc call; repeated
    ///     NDArray references deduplicate to one iterator operand.
    ///   • out= joins the broadcast (never stretched), needs a same_kind cast
    ///     from the resolved dtype, and may alias an input — COPY_IF_OVERLAP
    ///     gives ufunc-grade overlap safety.
    ///   • a root ReduceNode (NDExpr.Sum/Prod/Min/Max/Mean) runs a one-pass
    ///     accumulating kernel over the inputs only: sum(a*b) never
    ///     materializes a*b.
    ///
    /// Per call, everything that depends only on the tree and the operand dtypes
    /// — binding, the typing pass, the vector plan, the kernel — comes from a
    /// cached <see cref="NDExprProgram"/>: the root's own slot for a hoisted tree,
    /// or the global structural cache (<see cref="NDExprProgramCache"/>) for a tree
    /// rebuilt per call, keyed by the tree's structural hash and verified node by
    /// node. The host does only what depends on the SHAPES: the iteration shape
    /// (an identical-dims fast path skips the broadcast machinery), the result
    /// allocation and the iterator.
    ///
    /// Known divergences from NumPy (documented, by design):
    ///   • float32/float16 sum/prod/mean accumulate in float64 (NumPy uses
    ///     pairwise accumulation at the input dtype) — fused results can
    ///     differ in the last ulps, usually MORE accurate.
    /// </summary>
    public partial class DefaultEngine
    {
        // Per-arity flag arrays for the evaluate iterator configs — allocated
        // once per input count (Wave 2.2 discipline: no per-call new[] for
        // call-invariant data).
        private static readonly ConcurrentDictionary<int, NDIterPerOpFlags[]> s_evalElementwiseFlags = new();
        private static readonly ConcurrentDictionary<int, NDIterPerOpFlags[]> s_evalReduceFlags = new();

        private static NDIterPerOpFlags[] EvalElementwiseFlags(int nIn)
            => s_evalElementwiseFlags.GetOrAdd(nIn, static n =>
            {
                var flags = new NDIterPerOpFlags[n + 1];
                for (int i = 0; i < n; i++)
                    flags[i] = NDIterPerOpFlags.READONLY | NDIterPerOpFlags.OVERLAP_ASSUME_ELEMENTWISE_PER_OP;
                flags[n] = NDIterPerOpFlags.WRITEONLY
                           | NDIterPerOpFlags.NO_BROADCAST
                           | NDIterPerOpFlags.OVERLAP_ASSUME_ELEMENTWISE_PER_OP;
                return flags;
            });

        // Per-arity flag arrays for the MASKED (where=) evaluate config — the same input flags as
        // EvalElementwiseFlags, but the output is WRITEMASKED (so ForEach's masked driver only writes
        // its mask-true runs, leaving masked-off slots untouched) and a trailing ARRAYMASK mask operand
        // is appended (NumPy's ufunc where= layout: the mask rides as op[nop], outputs WRITEMASKED —
        // ufunc_object.c:2190-2226). The array is nIn+2 long: [inputs…, masked output, mask].
        private static readonly ConcurrentDictionary<int, NDIterPerOpFlags[]> s_evalElementwiseMaskedFlags = new();

        private static NDIterPerOpFlags[] EvalElementwiseMaskedFlags(int nIn)
            => s_evalElementwiseMaskedFlags.GetOrAdd(nIn, static n =>
            {
                var flags = new NDIterPerOpFlags[n + 2];
                for (int i = 0; i < n; i++)
                    flags[i] = NDIterPerOpFlags.READONLY | NDIterPerOpFlags.OVERLAP_ASSUME_ELEMENTWISE_PER_OP;
                // READWRITE, not WRITEONLY: NumPy's masked ufunc loop reads a passed-in out, and only a READ
                // operand's COPY_IF_OVERLAP temporary starts from the array's values, so with WRITEONLY an
                // out overlapping an input got heap bytes at the mask's False positions (the temporary is
                // written back whole). A fresh result is never copied or buffered, so it is unaffected.
                flags[n] = NDIterPerOpFlags.READWRITE
                           | NDIterPerOpFlags.WRITEMASKED
                           | NDIterPerOpFlags.NO_BROADCAST
                           | NDIterPerOpFlags.OVERLAP_ASSUME_ELEMENTWISE_PER_OP;
                flags[n + 1] = NDIterPerOpFlags.READONLY | NDIterPerOpFlags.ARRAYMASK;
                return flags;
            });

        private static NDIterPerOpFlags[] EvalReduceFlags(int nIn)
            => s_evalReduceFlags.GetOrAdd(nIn, static n =>
            {
                var flags = new NDIterPerOpFlags[n];
                for (int i = 0; i < n; i++)
                    flags[i] = NDIterPerOpFlags.READONLY | NDIterPerOpFlags.OVERLAP_ASSUME_ELEMENTWISE_PER_OP;
                return flags;
            });

        /// <inheritdoc/>
        /// <exception cref="ValueError">A read-only <paramref name="out"/> (<c>output array is read-only</c>); a
        ///     <paramref name="casting"/> name that is not a rule; an <paramref name="order"/> that is not 'C' / 'F' / 'A' /
        ///     'K'.</exception>
        /// <exception cref="StringComputationNotSupportedException">A node takes a text operand (S, U or StringDType) that
        ///     np.evaluate does not compute yet: the six comparisons compute on text, every other node waits for a later phase
        ///     of np.evaluate's text support (the message names it).</exception>
        /// <exception cref="TypeError">A comparison of text that NumPy refuses (S with U, text with a number): NumPy's own
        ///     <c>UFuncTypeError</c> text, raised by the comparison's guard when the call runs.</exception>
        /// <exception cref="ArgumentException">Both <paramref name="dtype"/> and <paramref name="out"/>; an empty
        ///     <paramref name="operands"/> list; an <paramref name="out"/> not reachable from the result dtype under
        ///     <paramref name="casting"/>; a <paramref name="where"/> that is not boolean.</exception>
        /// <exception cref="ArgumentNullException"><paramref name="expr"/> is null, or an entry of
        ///     <paramref name="operands"/> is.</exception>
        /// <exception cref="NotSupportedException"><paramref name="dtype"/>, a non-'K' <paramref name="order"/> or a
        ///     <paramref name="where"/> mask for a reduction tree.</exception>
        /// <remarks>
        ///     The checks run in the order np.evaluate ran them before they moved here (D11): the writeable check, then the
        ///     keyword bundle (<see cref="BuildEvaluateOptions"/>); the tree's own checks follow in
        ///     <see cref="EvaluateTree"/> / <see cref="EvaluateOperands"/> (the program build, which lowers the nodes that
        ///     compute on text, see NDExpr.Text.cs).
        /// </remarks>
        public override NDArray Evaluate(NDExpr expr, NDArray[] operands = null, NDArray @out = null, NDArray where = null,
            DType dtype = null, string casting = null, char order = 'K')
        {
            // The fused inner loop writes @out through the iterator, bypassing the guarded setters (the same class of
            // gap as the ufunc out= path), so a non-writeable target is refused up front, as the ufuncs this fuses do.
            if (@out is not null)
                NumSharpException.ThrowIfNotWriteable(@out.Shape, "output array");
            var options = BuildEvaluateOptions(dtype, casting, order, @out is not null, where);
            // null operands: the tree embeds its arrays; a list (even an empty one, which EvaluateOperands refuses) names
            // the positional leaves
            return operands is null ? EvaluateTree(expr, @out, options) : EvaluateOperands(expr, operands, @out, options);
        }

        /// <summary>
        ///     Validates and RESOLVES the <c>np.evaluate</c> keyword bundle (plan P4.5), so the internal paths only ever see
        ///     a legal, resolved <see cref="NDEvaluateOptions"/>: a bad casting string or order char raises here, before any
        ///     work and independent of the tree's shape, and the <c>dtype</c> / <c>out</c> conflict is caught before either
        ///     is used. Moved from np.evaluate's facade with the keywords (D11).
        /// </summary>
        /// <param name="dtype">The requested result dtype (an implicit root cast), or null for the natural type.</param>
        /// <param name="casting">The out= cast rule string, or null for <c>same_kind</c>.</param>
        /// <param name="order">The fresh-result order char ('C'/'F'/'A'/'K', case-insensitive).</param>
        /// <param name="hasOut">Whether a caller <c>out=</c> was supplied (which fixes the result dtype, conflicting with
        ///     <paramref name="dtype"/>).</param>
        /// <param name="where">The optional boolean write mask (validated for boolean-ness by the evaluation, alongside the
        ///     reduction-tree rejection), or null for an unmasked pass.</param>
        /// <returns>The resolved keyword bundle.</returns>
        /// <exception cref="ArgumentException">Both <paramref name="dtype"/> and an <c>out=</c> were given.</exception>
        /// <exception cref="ValueError"><paramref name="casting"/> is not a legal rule, or <paramref name="order"/> is not one
        ///     of 'C'/'F'/'A'/'K'.</exception>
        internal static NDEvaluateOptions BuildEvaluateOptions(DType dtype, string casting, char order, bool hasOut, NDArray where = null)
        {
            // out= already pins the result dtype, so a second pin via dtype= is contradictory: reject the pair rather than
            // silently double-casting (NumPy's ufunc lets both differ because dtype= is a COMPUTE dtype there; evaluate's
            // dtype= is a RESULT cast, so it collapses onto out=).
            if (dtype is not null && hasOut)
                throw new ArgumentException(
                    "np.evaluate: specify either dtype= or out=, not both — out= already fixes the result dtype.");

            // The order char is validated even for a reduction tree (a bad order= is a bad argument regardless of what the
            // tree is); the evaluation then applies it only to a fresh elementwise result.
            char o = char.ToUpperInvariant(order);
            if (o != 'C' && o != 'F' && o != 'A' && o != 'K')
                throw new ValueError($"order must be one of 'C', 'F', 'A', or 'K' (got '{order}')");

            // ParseCasting raises NumPy's verbatim "casting must be one of …" for a bad string; null keeps the same_kind
            // default the struct supplies. The where= mask's boolean-ness (and its rejection on a reduction tree) is checked
            // by the evaluation, next to the identical dtype= / order= guards, so the whole reduction-tree keyword contract
            // lives in one place.
            NPY_CASTING? c = casting is null ? (NPY_CASTING?)null : DTypeCasting.ParseCasting(casting);
            return new NDEvaluateOptions(dtype?.typecode, c, order, where, dtype);
        }

        /// <summary>
        /// Evaluate a tree whose array leaves are embedded NDArrays
        /// (<see cref="NDExpr.Arr"/> / implicit conversion).
        /// </summary>
        /// <param name="expr">The tree.</param>
        /// <param name="out">The caller's result array, or null.</param>
        /// <param name="options">The resolved keywords.</param>
        /// <returns>The evaluated array, or <paramref name="out"/> holding it.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="expr"/> is null.</exception>
        [NDScoped] // engine boundary: any leaf wrappers BindArrays mints are reclaimed; the fused result (or @out) is yielded
        private unsafe NDArray EvaluateTree(NDExpr expr, NDArray @out, in NDEvaluateOptions options)
        {
            if (expr is null) throw new ArgumentNullException(nameof(expr));

            // The root's slot, else the global structural cache, else a build — and the distinct arrays the
            // tree references in binding order (the operand list the program was compiled against).
            var program = expr.GetProgram(null, out var operands);
            return EvaluateCore(program, operands, @out, options);
        }

        /// <summary>
        /// Evaluate a tree built over positional <see cref="NDExpr.Input"/>
        /// leaves against an explicit operand list.
        /// </summary>
        /// <param name="expr">The tree.</param>
        /// <param name="operands">The positional operands (not null: the caller chose this path for a list).</param>
        /// <param name="out">The caller's result array, or null.</param>
        /// <param name="options">The resolved keywords.</param>
        /// <returns>The evaluated array, or <paramref name="out"/> holding it.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="expr"/> is null, or an operand is.</exception>
        /// <exception cref="ArgumentException"><paramref name="operands"/> is empty.</exception>
        private unsafe NDArray EvaluateOperands(NDExpr expr, NDArray[] operands, NDArray @out, in NDEvaluateOptions options)
        {
            if (expr is null) throw new ArgumentNullException(nameof(expr));
            if (operands is null) throw new ArgumentNullException(nameof(operands));
            if (operands.Length == 0)
                throw new ArgumentException("operands must not be empty.", nameof(operands));
            foreach (var op in operands)
                if (op is null)
                    throw new ArgumentNullException(nameof(operands), "no operand may be null.");

            var program = expr.GetProgram(operands);
            return EvaluateCore(program, operands, @out, options);
        }

        /// <summary>
        /// The <see cref="CompiledExpression"/> entry: a program compiled ahead of time, evaluated
        /// against <paramref name="operands"/> (the program's own embedded arrays, or a positional list
        /// the handle has already matched to the compiled dtype signature).
        /// </summary>
        /// <param name="program">The compiled program.</param>
        /// <param name="operands">The arrays bound to the program's inputs, in the program's order.</param>
        /// <param name="out">NumPy's <c>out=</c>, or <c>null</c> for a fresh result.</param>
        /// <param name="options">The resolved <c>dtype=</c> / <c>casting=</c> / <c>order=</c> keywords; <c>default</c> for none.</param>
        /// <returns><paramref name="out"/> when given, else a fresh array bound to this engine.</returns>
        /// <exception cref="IncorrectShapeException">The operands do not broadcast together.</exception>
        /// <exception cref="ValueError"><paramref name="out"/> or a keyword is refused by NumPy's rules for the program's
        ///     ufuncs.</exception>
        /// <exception cref="NotSupportedException">A node the fused path does not evaluate for these dtypes.</exception>
        /// <remarks>An engine derived from this one overrides it to observe or reroute compiled evaluations and calls
        ///     <c>base</c> to run them.</remarks>
        public override NDArray Evaluate(NDExprProgram program, NDArray[] operands, NDArray @out, in NDEvaluateOptions options = default)
            => EvaluateCore(program, operands, @out, options);

        /// <summary>True when every operand has exactly the same dimensions (no broadcasting to resolve).</summary>
        private static bool AllSameDims(NDArray[] ops)
        {
            var d0 = ops[0].Shape.dimensions;
            for (int i = 1; i < ops.Length; i++)
            {
                var d = ops[i].Shape.dimensions;
                if (d.Length != d0.Length)
                    return false;
                for (int k = 0; k < d.Length; k++)
                    if (d[k] != d0[k])
                        return false;
            }

            return true;
        }

        /// <summary>
        /// The clean (C-strided, offset 0) shape every input operand broadcasts to. Identical dims — the
        /// common case, and the only one for a single operand — is one clone of the first operand's
        /// dims; anything else runs <see cref="BroadcastInputDims"/>.
        /// </summary>
        private static Shape ResolveInputShape(NDArray[] ops)
            => AllSameDims(ops) ? ops[0].Shape.Clean() : new Shape(BroadcastInputDims(ops), copy: false);

        /// <summary>
        /// The broadcast of every input operand's dimensions, computed NumPy's way (aligned from the
        /// right; a 1 stretches, any other extent must agree) into ONE fresh <c>long[]</c>. The pairwise
        /// <see cref="Broadcast(Shape, Shape)"/> fold this replaces built two Shapes per operand (dims
        /// and strides each) and the host then cloned the result twice more through
        /// <see cref="Shape.Clean"/> — ~450 ns and ~1 KB per call, the whole gap between <c>a*b+c</c>
        /// (identical dims, 404 ns at n = 8) and <c>a*b+k</c> with a 0-d <c>k</c> (823 ns), i.e. the
        /// parameter form a sweep uses so ONE kernel serves every constant. A mismatch raises the
        /// ufunc-layer text with EVERY operand's shape listed, as NumPy does (<c>operands could not be
        /// broadcast together with shapes (2,3) (2,3) (4,) </c> — trailing space included); the fold
        /// could only name its running shape and the offending operand.
        /// </summary>
        private static long[] BroadcastInputDims(NDArray[] ops)
        {
            int nd = 0;
            for (int i = 0; i < ops.Length; i++)
            {
                int n = ops[i].Shape.NDim;
                if (n > nd)
                    nd = n;
            }

            var dims = new long[nd];
            for (int d = 0; d < nd; d++)
                dims[d] = 1;

            for (int i = 0; i < ops.Length; i++)
            {
                var od = ops[i].Shape.dimensions;
                int off = nd - od.Length;
                for (int k = 0; k < od.Length; k++)
                {
                    long v = od[k];
                    if (v == 1)
                        continue;
                    ref long cur = ref dims[off + k];
                    if (cur == 1)
                        cur = v;
                    else if (cur != v)
                        throw EvaluateBroadcastError(ops);
                }
            }

            return dims;
        }

        private static IncorrectShapeException EvaluateBroadcastError(NDArray[] ops)
        {
            var sb = new StringBuilder("operands could not be broadcast together with shapes ");
            foreach (var op in ops)
                sb.Append(op.Shape.ToPythonTuple()).Append(' ');
            return new IncorrectShapeException(sb.ToString());
        }

        private unsafe NDArray EvaluateCore(NDExprProgram program, NDArray[] inputs, NDArray @out, in NDEvaluateOptions options = default)
        {
            // A program over text runs its stages first and then the numeric remainder's own program through this method
            // again (DefaultEngine.Evaluate.Text.cs); it has no kernel, reduction or average of its own to dispatch on.
            if (program.TextPlan is not null)
                return EvaluateTextPlan(program, inputs, @out, options);

            ThrowIfReductionKeywords(program.IsReduction, options);

            // A result asked for as TEXT (a text out= or dtype=): the kernels write numbers only, so the natural result is
            // computed first and then cast — NumPy's formatting of each number, cut to the width (DefaultEngine.Evaluate.Text.cs).
            if (options.HasTextDtype || (@out is not null && @out.typecode == NPTypeCode.String))
                return EvaluateIntoText(program, inputs, @out, options);

            // Staged float fmax / fmin nodes run as NumPy's own ufunc calls before the remainder (NDExpr.FMaxStages.cs):
            // their answers depend on NumPy's inner-loop calls, which no fused kernel has.
            if (program.FMaxPlan is not null)
                return EvaluateFMaxPlan(program, inputs, @out, options);

            // A weighted average reduces over TWO sub-trees (values, weights); it is host-computed like
            // the M4c summation kinds, so it precedes the elementwise + single-child-reduce dispatch.
            // Both reductions finish in the layout NumPy's own call allocates (AsNumPyReductionLayout): the routes
            // below compute over a C-ordered child and apply keepdims as a reshape.
            if (program.Average is not null)
            {
                var avg = program.Average;
                var avgOps = Concat(program.AvgValuesProgram.IteratorOperands(inputs), program.AvgWeightsProgram.IteratorOperands(inputs));
                return AsNumPyReductionLayout(EvaluateWeightedAverage(program, inputs, @out, options), avgOps,
                    avg.Axis, avg.Keepdims, argReduction: false, @out);
            }

            if (program.Reduce is not null)
            {
                var reduce = program.Reduce;
                return AsNumPyReductionLayout(EvaluateReduce(program, inputs, @out, options), program.IteratorOperands(inputs),
                    reduce.Axis, reduce.Keepdims, argReduction: reduce.Kind is NDExprReduceKind.ArgMax or NDExprReduceKind.ArgMin,
                    @out);
            }

            // Plan P6.3 — a tree that is ONE elementwise op over array leaves (abs(a), maximum(a, b),
            // a + b) has nothing to fuse, so the fused NDIter pass only ADDS fixed cost over the engine's
            // own whole-array kernel (measured: it LOST at 1K — maximum(a,b) 0.59×, abs(a) 0.63×).
            // Delegate that op to ExecuteUnaryOp/ExecuteBinaryOp on a PLAIN call (no out=/where=/dtype=/
            // non-'K' order — those shape the result and stay on the general path) when every leaf input
            // is C-contiguous. The C-contiguity guard is load-bearing, not incidental: it makes the result
            // C-contiguous on BOTH paths (the fused strict-F heuristic never fires for C inputs), so the
            // delegated bytes match the fused ones — and both paths are already gated bit-exact to NumPy,
            // so equal-to-NumPy makes them equal to each other. Any input that fails the guard (F/strided/
            // transposed/broadcast) returns null and falls through to the fused pass below (still correct).
            if (program.DirectOp.Kind != NDExprDirectKind.None && !NDExpr.DisableDirectOp
                && @out is null && !options.HasWhere && !options.HasDtype && !options.HasExplicitOrder)
            {
                var direct = TryDelegateDirectSingleOp(program, inputs);
                if (direct is not null)
                    return direct;
            }

            // The iterator streams the non-parameter inputs; a 0-d parameter reaches the kernel through
            // the aux block instead (NDExpr.Params.cs) and never joins the broadcast — it has no dims.
            var ops = program.IteratorOperands(inputs);
            var kernel = program.Kernel;
            var resolvedType = program.ResultType;

            // dtype= is an implicit root cast (plan P4.5): the tree still COMPUTES at its natural NEP50
            // result type, and the result is cast to the requested dtype on the way to a FRESH buffer — the
            // exact out= buffered-cast machinery below. dtype= and a caller out= are mutually exclusive (the
            // API rejects both), so this only ever widens a fresh allocation's dtype.
            var targetType = options.Dtype ?? resolvedType;

            // where= (plan P4.5): the boolean write mask. NumPy requires it to be exactly bool (its
            // _wheremask_converter casts with the 'safe' rule, which only bool→bool passes) — validate it
            // with the same check the ufunc where= path uses, so the verbatim TypeError text matches. When
            // present it rides the iterator as a trailing ARRAYMASK operand below and ForEach's masked driver
            // runs the fused kernel per mask-true run, leaving masked-off destination slots untouched.
            NDArray where = options.Where;
            if (where is not null)
                ValidateWhereMask(where);

            if (@out is not null)
                ValidateOutCast(resolvedType, @out.typecode, "evaluate", options.Casting);

            // NumPy's trivial loop (DefaultEngine.Evaluate.Trivial.cs; perf review 2026-09-23, lever 1): a
            // call whose operands are trivially iterable — identical dims, one shared contiguous order (or
            // 1-D), no cast, no overlap with a provided out other than an exact alias — runs the fused kernel
            // ONCE, without NDIter's ~140 ns construction + drive (measured at n = 8). It only ever DECLINES
            // (null), so every other call, including every call that must raise, continues below unchanged.
            if (where is null)
            {
                var trivial = TryEvaluateTrivialLoop(program, inputs, ops, @out, resolvedType, targetType, options.Order);
                if (trivial is not null)
                    return trivial;
            }

            // Iteration shape: the inputs' broadcast (one clone for identical dims, one fresh dims
            // array otherwise — ResolveInputShape), then out and the where mask join per the ufunc rules
            // (both broadcast in, but a provided out is never stretched — its verbatim errors live in
            // ResolveUfuncIterationShape). A where= without out= still joins the mask so the fresh result's
            // shape includes it (NumPy: where broadcasts with everything). An out with exactly the inputs'
            // broadcast dims makes the out join an identity transform that cannot raise, so it is skipped
            // (the *UfuncInto routes skip it the same way) — ResolveUfuncIterationShape + Clean() allocate.
            Shape inputShape = ResolveInputShape(ops);
            Shape iterShape = (where is null && (@out is null || SameDims(inputShape, @out.Shape)))
                ? inputShape
                : ResolveUfuncIterationShape(inputShape, ops, @out, where).Clean();

            // NumPy-aligned layout preservation (mirrors TryExecuteBinaryOpViaNDIter):
            // by default ('K') the result is column-major only when every input operand is
            // strictly F-contiguous, so the iterator coalesces to ONE contiguous inner loop.
            // Forcing C-order here made np.evaluate stride across rows on F/transposed
            // operands — ~16x slower than the unfused chain (the fused F/T cliff). order=
            // (plan P4.5) overrides that heuristic for the FRESH result: 'C' forces C, 'F'
            // forces F even from C inputs, 'A'/'K' keep the heuristic. A provided out keeps
            // its own layout (order= applies to a fresh alloc only).
            bool allStrictFContig = AreAllInputsStrictFContig(ops, iterShape);
            bool wantFOrder = @out is null && ResolveEvalOrder(options.Order, allStrictFContig);
            Shape targetShape = wantFOrder
                ? new Shape(iterShape.dimensions, 'F', copy: false)
                : iterShape;
            // order='K' (the default) is NumPy's ufunc output rule, not the strict-F heuristic: the fresh result is laid
            // out in NpyIter's K order over the call's operands (KeepOrderLayout) - C for C operands, F for F operands
            // even beside a broadcast or 0-d one, and a 3-D transpose's own permutation, which a C / F choice could
            // not give (np.evaluate((NDExpr)x * 2) of a permuted x was C where NumPy's x * 2 keeps the permutation).
            if (@out is null && options.IsCallerKeepOrder)
                targetShape = KeepOrderLayout(ops, iterShape);

            var target = @out ?? NewArray(targetType, targetShape, false);
            if (target.size == 0)
                return target;

            // Iterate in the RESULT buffer's own memory order so the output writes never stride — F when the target
            // is strictly F-contig (a fresh 'F' / K alloc or a provided F-contig out), the iterator's K order for a
            // FRESH permuted one (it then finds the shared permutation and coalesces), C otherwise (a provided strided
            // out keeps the C traversal it always had). Elementwise results are order-independent, so this changes
            // only traversal (perf), never values.
            var order = (target.Shape.IsFContiguous && !target.Shape.IsContiguous)
                ? NPY_ORDER.NPY_FORTRANORDER
                : @out is null && !target.Shape.IsContiguous ? NPY_ORDER.NPY_KEEPORDER : NPY_ORDER.NPY_CORDER;

            // where= appends ONE more operand (the mask) and flips the output to WRITEMASKED, so the
            // operand/flag/dtype arrays are all one slot longer and the output is followed by the mask.
            bool masked = where is not null;
            int nData = ops.Length;              // input operands (the mask/out are extras)
            int nOps = nData + (masked ? 2 : 1); // inputs + output [+ mask]

            bool outNeedsCast = target.typecode != resolvedType;
            var globalFlags = NDIterGlobalFlags.EXTERNAL_LOOP | NDIterGlobalFlags.COPY_IF_OVERLAP;
            var casting = NPY_CASTING.NPY_SAFE_CASTING;
            NPTypeCode[] opDtypes = null;
            if (outNeedsCast)
            {
                // The kernel writes the resolved dtype into the out operand's
                // buffer; the buffer write-back casts (same_kind was validated, so
                // the iterator runs UNSAFE exactly like NumPy's ufunc layer, and
                // under WRITEMASKED the same flush also honours the mask).
                globalFlags |= NDIterGlobalFlags.BUFFERED
                             | NDIterGlobalFlags.GROWINNER
                             | NDIterGlobalFlags.DELAY_BUFALLOC;
                casting = NPY_CASTING.NPY_UNSAFE_CASTING;
                opDtypes = new NPTypeCode[nOps];
                // Each ITERATOR operand keeps its own dtype (the kernel reads it as such; only the output is cast).
                // These are the inputs minus the hoisted 0-d parameters, so the program's InputTypes, which list the
                // parameters too, line up with them only when no parameter precedes an array: copying the first nData
                // of those named an array with a parameter's dtype, the buffered iterator cast the array to it, and
                // the kernel read the cast bytes as the array's own dtype (k * x with a 0-d int64 k and a float32 x,
                // dtype=float32, gave [3e-45, 6e-45, ...]).
                for (int i = 0; i < nData; i++)
                    opDtypes[i] = ops[i].typecode;
                opDtypes[nData] = resolvedType;
                if (masked)
                    opDtypes[nData + 1] = NPTypeCode.Empty; // the mask is never cast (bool → nonzero test)
            }

            var operands = new NDArray[nOps];
            Array.Copy(ops, operands, nData);
            operands[nData] = target;
            if (masked)
                operands[nData + 1] = where;

            using var iter = NDIterRef.MultiNew(
                nOps, operands,
                globalFlags, order, casting,
                masked ? EvalElementwiseMaskedFlags(nData) : EvalElementwiseFlags(nData),
                opDtypes);

            // Parameters: their single elements packed once, here, into the aux block the kernel's
            // prologue loads (16 bytes per parameter) — read BEFORE the pass, so one aliasing `out`
            // keeps its original value.
            byte* aux = null;
            if (program.ParamCount > 0)
            {
                // stackalloc memory lives until the METHOD returns, so the block-scoped declaration is safe.
                byte* buf = stackalloc byte[NDExprParamPlan.SlotBytes * program.ParamCount];
                program.PackParams(inputs, buf);
                aux = buf;
            }

            iter.ForEach(kernel, aux);
            return target;
        }

        /// <summary>
        /// The keywords a reduction tree refuses, checked before any work (and, for a tree over text, before its stages read
        /// any text): <c>dtype=</c> and <c>order=</c> shape a FRESH elementwise result (a reduction fixes its own result
        /// dtype — its accumulator — and layout, and NumPy's reductions carry no <c>order=</c>), and <c>where=</c> is the
        /// ufunc masked-WRITE convention, meaningful only for a per-element result (a masked REDUCTION skips elements from
        /// the accumulation, a different operation np.evaluate's host-computed kinds do not run). <c>casting=</c> governs
        /// <c>out=</c> validation and threads through to the reduce paths; a bare or explicit 'K' order is the no-op
        /// default.
        /// </summary>
        /// <param name="isReduction">Whether the tree's root (for a text tree, its remainder's root) is a reduction.</param>
        /// <param name="options">The call's resolved keywords.</param>
        /// <exception cref="NotSupportedException">A reduction tree given <c>dtype=</c>, a non-'K' <c>order=</c> or a
        ///     <c>where=</c> mask; the message names the remedy.</exception>
        private static void ThrowIfReductionKeywords(bool isReduction, in NDEvaluateOptions options)
        {
            if (!isReduction)
                return;
            if (options.HasDtype || options.HasExplicitOrder)
                throw new NotSupportedException(
                    "np.evaluate: dtype= and order= are not supported on a reduction tree (a reduction " +
                    "fixes its result dtype and layout). Cast the reduction result instead: " +
                    "np.evaluate(expr).astype(dtype).");
            // Rejected rather than silently ignored; the remedy is to mask the inputs before reducing.
            if (options.HasWhere)
                throw new NotSupportedException(
                    "np.evaluate: where= is not supported on a reduction tree (a masked reduction is a " +
                    "different operation). Mask the inputs before reducing instead, e.g. " +
                    "np.evaluate(NDExpr.Sum(NDExpr.Where(mask, expr, NDExpr.Const(0)))).");
        }

        /// <summary>
        /// Plan P6.3: delegate a single-op-over-array-leaves program to the engine's own whole-array
        /// kernel (<see cref="ExecuteUnaryOp"/>/<see cref="ExecuteBinaryOp"/>), or return null to keep the
        /// fused pass. Called only after the caller confirmed a plain call with a delegatable
        /// <see cref="NDExprProgram.DirectOp"/>; this method adds the last gate — every leaf input must be
        /// C-contiguous, so the result is C-contiguous on both paths and the delegated bytes match the
        /// fused ones exactly. A unary op forces the fused-resolved dtype through <c>typeCode</c> (the
        /// engine op then resolves the same NumPy dtype it always would); a binary op lets
        /// <c>ExecuteBinaryOp</c> promote the two strong operands (identical to the fused typing).
        /// </summary>
        /// <param name="program">The built program whose <see cref="NDExprProgram.DirectOp"/> is non-None.</param>
        /// <param name="inputs">The call's inputs, indexed by <see cref="NDExprDirectOp.Input0"/>/<see cref="NDExprDirectOp.Input1"/>.</param>
        /// <returns>The delegated result (a fresh array), or null when a leaf input is not C-contiguous.</returns>
        private unsafe NDArray TryDelegateDirectSingleOp(NDExprProgram program, NDArray[] inputs)
        {
            var d = program.DirectOp;
            var a = inputs[d.Input0];

            // A same-dtype float add/multiply against a 0-d operand is delegated for NaN parity (see the
            // 0-d exception below). Its array operand may also be F-contiguous: both paths then allocate an
            // F result (the fused strict-F rule ignores the 0-d operand; TryScalarBroadcastBinaryOp keeps the
            // array's layout), so the layouts still agree.
            if (d.Kind == NDExprDirectKind.Binary)
            {
                var b0 = inputs[d.Input1];
                if ((a.ndim == 0) != (b0.ndim == 0)
                    && a.typecode == b0.typecode && a.typecode == program.ResultType
                    && DirectILKernelGenerator.HasNaNOperandOrder(d.BinOp, a.typecode))
                {
                    var arrayShape = a.ndim == 0 ? b0.Shape : a.Shape;
                    if (!arrayShape.IsBroadcasted && (arrayShape.IsContiguous || arrayShape.IsFContiguous))
                    {
                        NDExpr.DirectOpDelegations++;
                        return ExecuteBinaryOp(a, b0, d.BinOp);
                    }
                    return null;
                }
            }

            // A non-C-contiguous leaf (F/transposed/strided/negative-stride/broadcast) would let the two
            // paths disagree on the RESULT layout (the fused strict-F heuristic vs the engine kernel), so
            // it is not delegated — the fused pass handles every layout correctly.
            if (!a.Shape.IsContiguous)
                return null;

            if (d.Kind == NDExprDirectKind.Unary)
            {
                NDExpr.DirectOpDelegations++;
                // typeCode = the fused-resolved result dtype: for a single op this equals the dtype the
                // engine op resolves on its own, so it merely pins the shared answer (and keeps the two
                // promotion engines from ever drifting on an edge dtype).
                return ExecuteUnaryOp(a, d.UnOp, program.ResultType);
            }

            var b = inputs[d.Input1];
            if (!b.Shape.IsContiguous)
                return null;

            // A 0-d array operand is the ONE case where ExecuteBinaryOp's own promotion diverges from the
            // fused typing: its _FindCommonType still applies value-based scalar promotion to a 0-d array
            // (int32 + int64-0d → int32) where the fused NEP50 pass treats a 0-d array as a STRONG
            // participant (→ int64). For two ndim ≥ 1 strong arrays the two promotion engines agree, so the
            // delegated dtype needs no forcing — and NOT forcing it is what keeps ExecuteBinaryOp's own
            // guards intact (a forced dtype= bypassed the "Integers to negative integer powers" check that
            // the fused path raises). So delegate only when neither operand is 0-d; a 0-d-operand binary
            // (a rare single-op form) stays on the fused pass.
            //
            // The exception, handled at the top: a same-dtype float add/multiply has no promotion question
            // (both engines answer that dtype), and it is the one 0-d case the fused pass cannot reproduce
            // bit-for-bit. NumPy runs `a + k` as its trivial loop, whose SIMD body keeps the 0-d operand's
            // NaN and whose tail the array's when both are NaN (DirectILKernelGenerator.NaNOperandOrder.cs);
            // the engine's scalar-broadcast kernel models that region split, the fused kernel (a hoisted
            // parameter) keeps the second operand's NaN.
            if (a.ndim == 0 || b.ndim == 0)
                return null;

            NDExpr.DirectOpDelegations++;
            return ExecuteBinaryOp(a, b, d.BinOp);
        }

        /// <summary>
        /// N-input analogue of <see cref="AreAllOperandsStrictFContig"/> for the fused
        /// elementwise path: true when the result is multi-dimensional (NDim &gt; 1,
        /// size &gt; 1) and every NON-scalar input operand is strictly F-contiguous
        /// (<c>IsFContiguous &amp;&amp; !IsContiguous</c>), with at least one such operand.
        /// Scalars / size-1 operands don't force the decision. When true, np.evaluate
        /// allocates the result column-major and iterates F-order so the iterator
        /// coalesces to one contiguous inner loop instead of striding across rows (the
        /// F/transpose cliff). Broadcast (stride-0), strided and C-contig inputs all
        /// return false → the C-order default.
        /// </summary>
        internal static bool AreAllInputsStrictFContig(NDArray[] ops, Shape resultShape)
        {
            if (resultShape.NDim <= 1 || resultShape.size <= 1)
                return false;

            bool anyPureF = false;
            for (int i = 0; i < ops.Length; i++)
            {
                var s = ops[i].Shape;
                if (s.IsScalar || s.size <= 1)
                    continue;                                   // scalars don't force a preference
                if (!(s.IsFContiguous && !s.IsContiguous))
                    return false;                               // a non-scalar non-pure-F input → C default
                anyPureF = true;
            }

            return anyPureF;
        }

        /// <summary>
        /// The layout NumPy's ufunc allocates for a fresh <c>order='K'</c> result over <paramref name="ops"/>: dense,
        /// positive strides, its axes in NpyIter's K order (<see cref="NumPyIteratorAxisOrder"/>, a port of
        /// <c>npyiter_find_best_axis_ordering</c>: by stride magnitude, a broadcast / extent-1 axis abstaining, C winning
        /// a conflict between operands). C for C operands, F for F operands (a broadcast or 0-d operand beside them
        /// abstains), the shared permutation of permuted operands.
        /// </summary>
        /// <param name="ops">The call's iterator operands (each broadcastable to <paramref name="iterShape"/>).</param>
        /// <param name="iterShape">The iteration (broadcast) shape.</param>
        /// <returns><paramref name="iterShape"/> itself when the K order is C (or the result has at most one axis), else
        /// a fresh dense shape over the same dimensions in the K order.</returns>
        /// <remarks>
        /// The order is taken over the call's LEAF operands, as the other NumPy-layout routes of np.evaluate take it
        /// (<c>MaterializeChildNumPyLayout</c>); NumPy decides it per statement over that statement's operands, which
        /// gives the same order whenever the operands agree and, on a conflict, C either way. A tree whose
        /// intermediate permutations disagree with each other could still differ (no such tree is known to the oracle).
        /// </remarks>
        internal static Shape KeepOrderLayout(NDArray[] ops, Shape iterShape)
        {
            int nd = iterShape.NDim;
            if (nd <= 1 || ops.Length == 0)
                return iterShape;
            int[] mem = NumPyIteratorAxisOrder(ops, iterShape);   // logical axes, OUTERMOST first
            bool isC = true;
            for (int i = 0; i < nd; i++)
                isC &= mem[i] == i;
            if (isC)
                return iterShape;

            // npyiter_new_temp_array: element strides accumulate from the innermost memory axis outward.
            long[] dims = iterShape.dimensions;
            var strides = new long[nd];
            long acc = 1;
            for (int i = nd - 1; i >= 0; i--)
            {
                strides[mem[i]] = acc;
                acc *= dims[mem[i]];
            }
            return new Shape(dims, strides, copy: false);
        }

        /// <summary>
        /// Resolve np.evaluate's <c>order=</c> (plan P4.5) to whether the FRESH elementwise result is
        /// allocated F-contiguous: <c>'C'</c> → never (row-major), <c>'F'</c> → always (column-major, even
        /// from C-contiguous inputs), <c>'A'</c>/<c>'K'</c> → today's heuristic (<paramref
        /// name="allStrictFContig"/> — F only when every input is strictly F-contiguous). The order char is
        /// already validated at the API boundary, so the default arm is unreachable for a legal call and is
        /// only a defensive C fallback.
        /// </summary>
        /// <param name="order">The (API-validated) order char: 'C'/'F'/'A'/'K', case-insensitive.</param>
        /// <param name="allStrictFContig">Whether the input operands make the <c>'K'</c> heuristic prefer F.</param>
        /// <returns>True to allocate the fresh result column-major (F), false for row-major (C).</returns>
        private static bool ResolveEvalOrder(char order, bool allStrictFContig)
        {
            switch (order)
            {
                case 'C':
                case 'c':
                    return false;
                case 'F':
                case 'f':
                    return true;
                case 'A':
                case 'a':
                case 'K':
                case 'k':
                    return allStrictFContig;
                default:
                    return allStrictFContig; // API-validated; defensive
            }
        }

        // =====================================================================
        // Fused reductions
        // =====================================================================

        private static string ReduceUfuncName(NDExprReduceKind kind) => kind switch
        {
            NDExprReduceKind.Sum => "add",
            NDExprReduceKind.Prod => "multiply",
            NDExprReduceKind.Min => "minimum",
            NDExprReduceKind.Max => "maximum",
            NDExprReduceKind.Any => "logical_or",
            NDExprReduceKind.All => "logical_and",
            NDExprReduceKind.Ptp => "ptp",
            NDExprReduceKind.NanMin => "nanmin",
            NDExprReduceKind.NanMax => "nanmax",
            NDExprReduceKind.ArgMax => "argmax",
            NDExprReduceKind.ArgMin => "argmin",
            NDExprReduceKind.NanMean => "nanmean",
            NDExprReduceKind.Var => "var",
            NDExprReduceKind.Std => "std",
            _ => "mean",
        };

        // ---- flat keepdims (plan P2 M5) ----------------------------------------------------------
        // NumPy's reductions honor keepdims with axis=None too: np.sum(a, axis=None, keepdims=True) is
        // shape (1,)*a.ndim, one element kept broadcast-friendly. Every reduce host path (fold /
        // delegating / stat / average) produces the flat result as a 0-d scalar, so keepdims is a pure
        // SHAPE post-step — reshape that one element to (1,…,1). These three helpers keep it uniform
        // across the four paths. Tuple axis is NOT offered (every NumSharp reduction is single-axis).

        /// <summary>
        /// The result shape for a FLAT (axis=None) reduction: the 0-d scalar shape without keepdims, or
        /// (1,)*<paramref name="childNdim"/> with it (NumPy's <c>keepdims=True</c> shape). A 0-d child
        /// (<paramref name="childNdim"/> 0) stays 0-d either way, matching <c>np.sum(scalar, keepdims=True)</c>.
        /// </summary>
        /// <param name="childNdim">The reduced expression's rank.</param>
        /// <param name="keepdims">Whether the reduced axes are kept as size 1.</param>
        /// <returns>A 0-d scalar shape, or the all-ones (1,…,1) shape of rank <paramref name="childNdim"/>.</returns>
        private static Shape FlatReduceShape(int childNdim, bool keepdims)
        {
            if (!keepdims || childNdim == 0)
                return Shape.NewScalar();
            var dims = new long[childNdim];
            for (int i = 0; i < childNdim; i++) dims[i] = 1;
            return new Shape(dims, copy: false);
        }

        /// <summary>
        /// Normalize a FLAT reduction's single-element result to its NumPy shape: (1,)*<paramref
        /// name="childNdim"/> when <paramref name="keepdims"/> is set, else a 0-d scalar. The result
        /// holds exactly one element, so this is a free reshape — the VALUE is identical, only the
        /// wrapper rank differs; a 0-d child stays 0-d. Used by the delegating / stat / average paths,
        /// which produce their flat result as a materialized <see cref="NDArray"/> (the fold path
        /// allocates the shape directly via <see cref="FlatReduceShape"/>).
        /// <para>
        /// The <c>keepdims=false</c> branch reshapes to 0-d rather than passing the input through — a
        /// FLAT reduce is a scalar, and a DELEGATED engine reduction can hand back a spurious rank:
        /// <c>np.nanmin</c>/<c>np.nanmax</c> on a size-1 1-D input return shape <c>(1,)</c>, not <c>()</c>
        /// (a pre-existing engine quirk the fold/ptp/argmax paths do not have). Normalizing here keeps
        /// evaluate's flat contract 0-d regardless of the delegate's shape.
        /// </para>
        /// </summary>
        /// <param name="reduced">The single-element result of a flat reduction (0-d or a spurious (1,)).</param>
        /// <param name="childNdim">The reduced expression's rank.</param>
        /// <param name="keepdims">Whether to keep every axis as size 1.</param>
        /// <returns>A 0-d scalar (keepdims off), or a (1,…,1) view (keepdims on).</returns>
        private static NDArray KeepdimsFlat(NDArray reduced, int childNdim, bool keepdims)
        {
            if (keepdims && childNdim > 0)
            {
                var dims = new long[childNdim];
                for (int i = 0; i < childNdim; i++) dims[i] = 1;
                return RelabelOrReshape(reduced, new Shape(dims, copy: false));
            }
            // A flat reduce is a 0-d scalar; normalize away any spurious rank from a delegated reduction
            // (Shape.NewScalar() is the canonical 0-d shape the fold path allocates via FlatReduceShape).
            return reduced.ndim == 0 ? reduced : RelabelOrReshape(reduced, Shape.NewScalar());
        }

        /// <summary>
        /// Gives a reduction's fresh result another rank over the same elements — keepdims' re-inserted axis, a flat
        /// reduction's (1,)*ndim or 0-d — keeping it the OWNER of its buffer, as NumPy's reduction allocates its result
        /// directly in that shape: a fresh C-contiguous owner is relabelled in place
        /// (<see cref="UnmanagedStorage.SetShapeUnsafe"/>; an extent-1 axis inserted into C order keeps C order), anything
        /// else is reshaped (a view, which the dispatch's <see cref="AsNumPyReductionLayout"/> then relays out).
        /// </summary>
        /// <param name="reduced">The reduction's result (consumed: returned relabelled, or as the reshape's base).</param>
        /// <param name="target">The C-ordered shape to give it (the same element count).</param>
        /// <returns><paramref name="reduced"/> relabelled, or a reshaped view of it.</returns>
        private static NDArray RelabelOrReshape(NDArray reduced, Shape target)
        {
            var s = reduced.Shape;
            if (s.OwnsData && s.offset == 0 && s.IsContiguous && s.size == target.size)
            {
                reduced.Storage.SetShapeUnsafe(target);
                return reduced;
            }
            return reduced.reshape(target);
        }

        /// <summary>The dimensions of <paramref name="dims"/> with an extent-1 axis inserted at <paramref name="axis"/>
        /// (keepdims' re-inserted axis), as a fresh C-ordered shape.</summary>
        /// <param name="dims">The reduced result's dimensions.</param>
        /// <param name="axis">The insertion position, 0 to <c>dims.Length</c> (a negative one counts from the end of the
        ///     result's rank plus one, as np.expand_dims reads it).</param>
        /// <returns>The keepdims shape.</returns>
        private static Shape WithUnitAxis(long[] dims, int axis)
        {
            int nd = dims.Length + 1;
            if (axis < 0)
                axis += nd;
            var kd = new long[nd];
            for (int d = 0, rd = 0; d < nd; d++)
                kd[d] = d == axis ? 1 : dims[rd++];
            return new Shape(kd, copy: false);
        }

        /// <summary>
        /// Validate a caller <c>out=</c> for a FLAT reduction: it must be 0-d without keepdims, or exactly
        /// (1,)*ndim of the child with it — NumPy's reduction checks over every axis
        /// (<see cref="ReductionArguments.ValidateOperands(long[], bool[], bool, NDArray, NDArray, string)"/>, the
        /// <c>PyUFunc_ReduceWrapper</c> port np.sum uses), with their texts.
        /// </summary>
        /// <param name="out">The caller-supplied output array.</param>
        /// <param name="childDims">The reduced expression's (broadcast) dimensions.</param>
        /// <param name="keepdims">Whether the reduction keeps every axis as size 1.</param>
        /// <param name="ufuncName">The ufunc NumPy's text names (<see cref="ReduceOutUfuncName"/> for a fused kind).</param>
        /// <exception cref="ValueError">The out's rank differs (<c>output parameter for reduction operation add has the
        ///     wrong number of dimensions: Found 1 but expected 0</c>, with NumPy's <c>(must match the operand's when
        ///     keepdims=True)</c> under keepdims), or under keepdims one of its axes fails NumPy's other reduction checks
        ///     (the texts <see cref="ReductionArguments.ValidateOperands(long[], bool[], bool, NDArray, NDArray, string)"/>
        ///     documents).</exception>
        /// <exception cref="IncorrectShapeException">Under keepdims, an axis of the out longer than 1 that does not
        ///     broadcast with the input (NumPy's "remapped shapes" text).</exception>
        /// <remarks>
        ///     The rank check alone used to raise a bare <see cref="ArgumentException"/>, without the keepdims suffix, and
        ///     named the fused kind (<c>mean</c>, <c>ptp</c>, <c>nanmax</c>, <c>var</c>) where NumPy names the ufunc it
        ///     reduces through (<c>add</c>, <c>maximum</c>, <c>fmax</c>, <c>add</c>); a keepdims out of the right rank and
        ///     another size got the rank text.
        /// </remarks>
        private static void ValidateFlatReduceOut(NDArray @out, long[] childDims, bool keepdims, string ufuncName)
        {
            var axisFlags = new bool[childDims.Length];
            Array.Fill(axisFlags, true);
            ReductionArguments.ValidateOperands(childDims, axisFlags, keepdims, @out, null, ufuncName);
        }

        /// <summary>
        ///     <see cref="ValidateFlatReduceOut"/> for a fused reduction kind: NumPy's reduction checks under the ufunc the
        ///     kind reduces through, or for <c>ArgMax</c> / <c>ArgMin</c> np.argmax's exact-shape check (<c>output array
        ///     does not match result of np.argmax.</c>).
        /// </summary>
        /// <param name="out">The caller-supplied output array.</param>
        /// <param name="childDims">The reduced child's (broadcast) dimensions.</param>
        /// <param name="keepdims">Whether the reduction keeps every axis as size 1.</param>
        /// <param name="kind">The reduction kind.</param>
        /// <exception cref="ValueError">The out's shape is not the flat result's (NumPy's texts).</exception>
        /// <exception cref="IncorrectShapeException">Under keepdims, an out axis that does not broadcast with the input.</exception>
        private static void ValidateFlatReduceOut(NDArray @out, long[] childDims, bool keepdims, NDExprReduceKind kind)
        {
            if (kind is NDExprReduceKind.ArgMax or NDExprReduceKind.ArgMin)
            {
                var resultDims = new long[keepdims ? childDims.Length : 0];
                Array.Fill(resultDims, 1L);
                ValidateArgOutShape(@out, resultDims, kind == NDExprReduceKind.ArgMax ? "argmax" : "argmin");
                return;
            }

            ValidateFlatReduceOut(@out, childDims, keepdims, ReduceOutUfuncName(kind));
        }

        /// <summary>
        ///     Validates a caller <c>out=</c> of an AXIS reduction against the result's shape before anything is computed,
        ///     with NumPy's checks and texts: <c>PyUFunc_ReduceWrapper</c>'s (<see cref="ReductionArguments.ValidateOperands(long[], bool[], bool, NDArray, NDArray, string)"/>)
        ///     for the ufunc kinds, <c>np.argmax</c>'s exact-shape check for the index kinds.
        /// </summary>
        /// <param name="out">The caller's output array.</param>
        /// <param name="childDims">The reduced child's (broadcast) dimensions.</param>
        /// <param name="axis">The reduced axis as given (negative counts from the end).</param>
        /// <param name="keepdims">Whether the reduced axis stays as length 1.</param>
        /// <param name="kind">The reduction kind; null for the weighted average.</param>
        /// <exception cref="ValueError"><paramref name="out"/> has the wrong rank (<c>output parameter for reduction
        ///     operation add has the wrong number of dimensions: Found 2 but expected 1</c>), a length-1 axis where the
        ///     result is longer, or (an index kind) another shape (<c>output array does not match result of
        ///     np.argmax.</c>).</exception>
        /// <exception cref="IncorrectShapeException">The out's shape does not broadcast with the reduction (NumPy's
        ///     "remapped shapes" text).</exception>
        /// <remarks>
        ///     <para>
        ///     The final copy into <paramref name="out"/> is a broadcasting <c>np.copyto</c>, which used to be the only
        ///     check: <c>Sum(a, 0)</c> of a (3, 4) array into a (2, 4) out wrote the four sums twice.
        ///     </para>
        ///     <para>
        ///     Nothing is checked where the route raises first: an axis out of the child's range (the route's own
        ///     AxisError; a 0-d child's axis 0 / -1 is the flat reduction, which <see cref="ValidateFlatReduceOut"/>
        ///     checks), and an index kind's empty axis (NumPy's <c>attempt to get argmax of an empty sequence</c> comes
        ///     before its out check).
        ///     </para>
        /// </remarks>
        private static void ValidateAxisReduceOut(NDArray @out, long[] childDims, int axis, bool keepdims, NDExprReduceKind? kind)
        {
            int nd = childDims.Length;
            if (axis < -nd || axis >= nd)
                return;
            int ax = axis < 0 ? axis + nd : axis;

            if (kind is NDExprReduceKind.ArgMax or NDExprReduceKind.ArgMin)
            {
                if (childDims[ax] == 0)
                    return;
                var resultDims = new long[keepdims ? nd : nd - 1];
                for (int d = 0, k = 0; d < nd; d++)
                {
                    if (d == ax)
                    {
                        if (keepdims)
                            resultDims[k++] = 1;
                        continue;
                    }
                    resultDims[k++] = childDims[d];
                }
                ValidateArgOutShape(@out, resultDims, kind == NDExprReduceKind.ArgMax ? "argmax" : "argmin");
                return;
            }

            var axisFlags = new bool[nd];
            axisFlags[ax] = true;
            ReductionArguments.ValidateOperands(childDims, axisFlags, keepdims, @out, null,
                kind is NDExprReduceKind k2 ? ReduceOutUfuncName(k2) : "average");
        }

        /// <summary>
        ///     The ufunc whose reduction raises a reduction kind's <c>out=</c> errors in NumPy, as its text names it:
        ///     <c>np.mean</c>, <c>np.var</c>, <c>np.std</c> and <c>np.nanmean</c> sum through <c>add.reduce</c>,
        ///     <c>np.ptp</c> writes through <c>maximum.reduce</c>, <c>np.nanmax</c> / <c>np.nanmin</c> are
        ///     <c>fmax.reduce</c> / <c>fmin.reduce</c>.
        /// </summary>
        /// <param name="kind">A ufunc-backed reduction kind (not an index kind).</param>
        /// <returns>The ufunc's name.</returns>
        /// <exception cref="ArgumentOutOfRangeException">An index kind (its texts name <c>np.argmax</c>, not a
        ///     ufunc).</exception>
        /// <remarks>Not <see cref="ReduceUfuncName"/>, which names the zero-size errors and the routes' own texts
        ///     (<c>mean</c>, <c>ptp</c>, <c>nanmax</c>, …).</remarks>
        private static string ReduceOutUfuncName(NDExprReduceKind kind) => kind switch
        {
            NDExprReduceKind.Sum or NDExprReduceKind.Mean or NDExprReduceKind.NanMean
                or NDExprReduceKind.Var or NDExprReduceKind.Std => "add",
            NDExprReduceKind.Prod => "multiply",
            NDExprReduceKind.Min => "minimum",
            NDExprReduceKind.Max or NDExprReduceKind.Ptp => "maximum",
            NDExprReduceKind.Any => "logical_or",
            NDExprReduceKind.All => "logical_and",
            NDExprReduceKind.NanMin => "fmin",
            NDExprReduceKind.NanMax => "fmax",
            _ => throw new ArgumentOutOfRangeException(nameof(kind), kind, "an index reduction's out= texts name np.argmax / np.argmin"),
        };

        /// <summary>
        ///     Whether an axis reduction over a 0-d child is NumPy's FLAT reduction: PyUFunc_GenericReduction's integer-axis
        ///     branch accepts axis 0 / -1 of a 0-d operand as selecting no axis (<c>np.sum(np.array(2.0), axis=0)</c> is
        ///     <c>2.0</c>), and reports every other axis against rank 0.
        /// </summary>
        /// <param name="inputs">The call's array inputs (the child's leaves).</param>
        /// <param name="kind">The reduction kind.</param>
        /// <param name="axis">The axis as given.</param>
        /// <returns><c>true</c> to run the flat reduction instead of the axis route.</returns>
        /// <remarks>
        ///     <c>Mean</c> is NOT a ufunc reduction there: NumPy's <c>_mean</c> counts the reduced items first
        ///     (<c>_count_reduce_items</c> runs <c>normalize_axis_index(0, 0)</c>), so <c>np.mean(0-d, axis=0)</c> raises
        ///     the AxisError the axis route raises. The child broadcasts its leaves, so it is 0-d exactly when every leaf
        ///     is (a hoisted 0-d parameter is a leaf too); reading the leaves allocates nothing on the hot axis route.
        /// </remarks>
        private static bool ZeroDimAxisIsFlat(NDArray[] inputs, NDExprReduceKind kind, int axis)
        {
            if ((axis != 0 && axis != -1) || kind == NDExprReduceKind.Mean)
                return false;
            foreach (var leaf in inputs ?? Array.Empty<NDArray>())
                if (leaf.ndim != 0)
                    return false;
            return true;
        }

        /// <summary>
        /// A fresh reduction result in the layout NumPy's own call allocates: owning its data, and along an axis laid out
        /// in the CHILD's K order (<see cref="NumPyReduceLayout"/>: NumPy reduces its K-ordered temporary, whose remaining
        /// axes keep their memory order and whose kept axis, under keepdims, sits at its memory position) — or C for
        /// <c>argmax</c> / <c>argmin</c>, which NumPy computes over a C-ordered copy. np.evaluate's reduction routes compute
        /// over a C-ordered child and apply keepdims as a reshape (a view), so a permuted or F child's result, and every
        /// keepdims result, came back in another layout than NumPy's (the evaltext oracle excused it).
        /// </summary>
        /// <param name="result">The reduction's result (consumed: returned as is, or released after its values are
        ///     copied into the relaid array).</param>
        /// <param name="childOps">The child's leaf operands (the iterator operands of the reduced sub-tree(s)).</param>
        /// <param name="axis">The reduced axis (negative counts from the end), or null for a flat reduction.</param>
        /// <param name="keepdims">Whether the reduced axis is kept as size 1.</param>
        /// <param name="argReduction">True for <c>argmax</c> / <c>argmin</c> (a C-ordered result).</param>
        /// <param name="out">The caller's <c>out=</c>, or null; a result written into it keeps out's own layout.</param>
        /// <returns><paramref name="result"/> when it already has NumPy's layout and owns its data, else a fresh owning
        ///     array in that layout holding the same values.</returns>
        /// <remarks>Values never change: the relayout is a logical copy. Only a result that differs pays it — a C child
        ///     without keepdims (the common call) is returned untouched.</remarks>
        private NDArray AsNumPyReductionLayout(NDArray result, NDArray[] childOps, int? axis, bool keepdims, bool argReduction,
                                               NDArray @out)
        {
            if (@out is not null || result is null || ReferenceEquals(result, @out) || result.ndim == 0)
                return result;

            // Flat (axis=None) keepdims: (1,)*ndim — one element, every stride one element on both sides; only the
            // ownership can differ (np.evaluate reshaped its 0-d answer).
            Shape want;
            if (axis is null || argReduction || childOps.Length == 0)
                want = new Shape(result.Shape.dimensions, copy: false);
            else
            {
                want = NumPyReduceLayout(childOps, axis.Value, keepdims);
                // A 0-d child's axis 0 / -1 is the flat reduction (ZeroDimAxisIsFlat), and an all-0-d child set has no
                // axis to place: keep the result's own dims then.
                if (want.NDim != result.ndim)
                    want = new Shape(result.Shape.dimensions, copy: false);
            }

            var have = result.Shape;
            if (have.OwnsData && have.offset == 0 && have.strides.AsSpan().SequenceEqual(want.strides))
                return result;

            var laid = NewArray(result.GetTypeCode, want, false);
            try
            {
                UnmanagedStorage.Copyto(laid, result, NPY_CASTING.NPY_UNSAFE_CASTING);
            }
            catch
            {
                laid.Dispose();
                throw;
            }
            result.Dispose();
            return laid;
        }

        /// <summary>
        /// NumPy's layout for an axis reduction of a child whose leaf operands are <paramref name="childOps"/>: the
        /// child's K order (<see cref="NumPyIteratorAxisOrder"/> over the leaves — the temporary NumPy reduces is laid out
        /// that way), dense, with the reduced axis removed, or kept at extent 1 at its memory position under
        /// <paramref name="keepdims"/> (so its stride is the product of the extents inside it). Probed (NumPy 2.4.2):
        /// <c>np.sum(t, axis=0, keepdims=True)</c> of a <c>(3,4,2)</c> transpose with element strides <c>(4,1,12)</c> has
        /// strides <c>(32,8,32)</c> bytes; a C <c>(3,4)</c> along axis 1 <c>(8,8)</c>; an F one along axis 1 <c>(8,24)</c>.
        /// </summary>
        /// <param name="childOps">The child's leaf operands (non-empty).</param>
        /// <param name="axis">The reduced axis (negative counts from the end of the child's rank).</param>
        /// <param name="keepdims">Whether the reduced axis is kept as size 1.</param>
        /// <returns>The result layout (element strides).</returns>
        private static Shape NumPyReduceLayout(NDArray[] childOps, int axis, bool keepdims)
        {
            Shape iter = ResolveInputShape(childOps);
            int nd = iter.NDim;
            if (nd == 0)
                return Shape.NewScalar();
            int ax = axis < 0 ? axis + nd : axis;
            int[] mem = NumPyIteratorAxisOrder(childOps, iter);   // logical axes, OUTERMOST first
            long[] cdims = iter.dimensions;

            int ond = keepdims ? nd : nd - 1;
            var dims = new long[ond];
            var strides = new long[ond];
            for (int a = 0, o = 0; a < nd; a++)
            {
                if (a == ax)
                {
                    if (keepdims)
                        dims[o++] = 1;
                    continue;
                }
                dims[o++] = cdims[a];
            }

            // Innermost memory axis first: each axis's stride is the product of the extents inside it; the kept axis
            // (extent 1) takes the running product and leaves it unchanged, the dropped one is skipped.
            long acc = 1;
            for (int i = nd - 1; i >= 0; i--)
            {
                int a = mem[i];
                if (a == ax)
                {
                    if (keepdims)
                        strides[a] = acc;
                    continue;
                }
                strides[keepdims || a < ax ? a : a - 1] = acc;
                acc *= cdims[a];
            }
            return new Shape(dims, strides, copy: false);
        }

        /// <summary>Two operand lists as one (the weighted average's values and weights leaves).</summary>
        /// <param name="a">The first list.</param>
        /// <param name="b">The second list.</param>
        /// <returns>A new array holding <paramref name="a"/>'s then <paramref name="b"/>'s operands.</returns>
        private static NDArray[] Concat(NDArray[] a, NDArray[] b)
        {
            var r = new NDArray[a.Length + b.Length];
            a.CopyTo(r, 0);
            b.CopyTo(r, a.Length);
            return r;
        }

        private unsafe NDArray EvaluateReduce(NDExprProgram program, NDArray[] inputs, NDArray @out, in NDEvaluateOptions options = default)
        {
            var reduce = program.Reduce;

            // Plan P2 M4-tail + M4c — the range / NaN-aware min-max kinds AND the int64 index kinds are
            // host-delegated: materialize the child and reduce THAT buffer through the already-NumPy-exact
            // engine reduction. The min/max/ptp kinds are bit-identical regardless of layout because their
            // VALUE does not depend on summation order; argmax/argmin's index does depend on the C-order
            // tie/NaN rule, but the materialized child is the fresh C-contiguous buffer NumPy's own argmax
            // builds, so it matches too. Either way they need neither the fold kernel below nor the
            // pairwise divert the summation kinds do. Handles BOTH flat and axis, so it must run before
            // the axis dispatch.
            if (reduce.Kind is NDExprReduceKind.Ptp or NDExprReduceKind.NanMin or NDExprReduceKind.NanMax
                or NDExprReduceKind.ArgMax or NDExprReduceKind.ArgMin)
                return EvaluateDelegatingReduce(program, inputs, @out, options);

            // complex128 Max / Min delegate too (parity QA-21): NumPy's CDOUBLE_maximum / minimum fold is a SELECTION
            // whose answer — the first NaN-bearing element, the earlier of a tie — depends on the visiting order, and
            // np.max / np.min already walk NumPy's order on every layout (logical along a reversed axis, K order for a
            // flat reduction). The fused fold below walks the iterator's memory order, so a reversed view returned
            // another NaN. The result dtype of Max / Min is the child's, so ResultType names the child's dtype here.
            if (reduce.Kind is NDExprReduceKind.Max or NDExprReduceKind.Min && program.ResultType == NPTypeCode.Complex)
                return EvaluateDelegatingReduce(program, inputs, @out, options);

            // Plan P2 M4c (summation kinds) — NanMean/Var/Std. These are NOT order-independent (they
            // sum), so they can't ride EvaluateDelegatingReduce's engine np.nanmean/np.var (whose flat
            // sum is a drifting multi-accumulator fold). Instead the host materializes the child once and
            // reproduces NumPy's nanmean / _var op for op over the SAME pairwise sum the M1/M2 diverts
            // use — bit-exact, no fold kernel, handling BOTH flat and axis (so it precedes the axis
            // dispatch, like the delegating kinds).
            if (reduce.Kind is NDExprReduceKind.NanMean or NDExprReduceKind.Var or NDExprReduceKind.Std)
                return EvaluateStatReduce(program, inputs, @out, options);

            // A 0-d child with axis 0 / -1 is the FLAT reduction (falls through to it below): PyUFunc_GenericReduction's
            // integer-axis branch, the rule np.sum / np.prod / np.max / np.min / np.any / np.all (and np.count_nonzero /
            // np.nansum / np.nanprod, which these kinds stand for) apply. The axis route would raise AxisError there.
            if (reduce.Axis is int ax && !ZeroDimAxisIsFlat(inputs, reduce.Kind, ax))
                return EvaluateAxisReduce(program, inputs, @out, ax, options);

            var ops = program.IteratorOperands(inputs);
            var accType = program.ReduceAccType;
            var resultType = program.ResultType;

            // The element count AND the reduced expression's rank in one pass: a flat keepdims reduce
            // returns shape (1,)*childNdim (plan P2 M5), so the rank must be known before the out check
            // and the result allocation, not only for the reduction loop.
            long n;
            int childNdim;
            long[] childDims;   // the out= check needs the extents, not only the rank
            if (AllSameDims(ops))
            {
                n = ops[0].size;
                childNdim = ops[0].ndim;
                childDims = ops[0].Shape.dimensions;
            }
            else
            {
                var bdims = BroadcastInputDims(ops);
                n = 1;
                foreach (var d in bdims)
                    n *= d;
                childNdim = bdims.Length;
                childDims = bdims;
            }

            if (@out is not null)
            {
                ValidateOutCast(resultType, @out.typecode, "evaluate", options.Casting);
                ValidateFlatReduceOut(@out, childDims, reduce.Keepdims, reduce.Kind);
            }

            // -------------------------------------------------------------------------------------
            // Plan P2.1 — flat Sum/Mean/Prod at NumPy-EXACT precision.
            //
            // The 4-accumulator fold that FlatReduceKernel emits below is an order-of-summation drift
            // from NumPy's pairwise add.reduce (and its lane-interleaved product is wrong for a
            // non-associative float multiply) — MisalignedRegistry E1. For the dtypes NumPy reduces
            // through a well-defined pairwise (sum) or sequential (prod) schedule we reproduce it
            // BIT-FOR-BIT: materialize the child sub-tree through the already-bit-exact elementwise
            // engine — a fresh, contiguous array in NumPy's own K-order layout — then reduce that
            // buffer IN MEMORY ORDER with the same pairwise kernel np.sum runs, or a sequential
            // product for np.prod. Because the materialized layout matches the intermediate NumPy
            // itself would build, the memory-order reduction equals np.<reduce>(materialized child).
            //
            // Deliberately NOT diverted (still folded below, still E1/#12-excused — each a later
            // milestone): Half (no float16 pairwise kernel yet); complex Prod (a complex-multiply
            // chain, npy_cmul FMA-contracted on NumPy's win-amd64 build, not on .NET's — gap #12);
            // Min/Max (the clamp fold is value-exact; the complex-NaN-order case E5 is separate).
            if (n > 0)
            {
                var childProgram = program.ChildElementwiseProgram;
                var exprType = childProgram.ResultType;            // the child expression's dtype
                bool pairwiseSum = (reduce.Kind == NDExprReduceKind.Sum || reduce.Kind == NDExprReduceKind.Mean)
                    && (exprType == NPTypeCode.Single || exprType == NPTypeCode.Double || exprType == NPTypeCode.Complex);
                bool sequentialProd = reduce.Kind == NDExprReduceKind.Prod
                    && (exprType == NPTypeCode.Single || exprType == NPTypeCode.Double);

                // NumPy's np.mean of an INTEGER / bool child is a float64 sum through a BUFFERED cast — a pairwise sum
                // per np.getbufsize() chunk, added from +0.0 — then the divide (DefaultEngine.Evaluate.Stream.cs,
                // ExactIntegerMeanSumInto). The 4-accumulator fold below matched neither the chunking nor the
                // pairwise order (up to a few ULP off on large integers).
                if (reduce.Kind == NDExprReduceKind.Mean && IsIntegerMeanChild(exprType))
                {
                    byte* imSlot = stackalloc byte[NDExprParamPlan.SlotBytes];
                    *(ulong*)imSlot = 0;          // +0.0: add.reduce's identity (chunk sums are ADDED into it)
                    *(ulong*)(imSlot + 8) = 0;
                    ExactIntegerMeanSumInto(program, inputs, n, imSlot);
                    DivideAccByCount(imSlot, NPTypeCode.Double, n);   // np._mean: true_divide(sum, count) in float64
                    var imResult = @out ?? NewArray(resultType, FlatReduceShape(childNdim, reduce.Keepdims), false);
                    byte* imDst = (byte*)imResult.Address + (long)imResult.Shape.offset * imResult.typecode.SizeOf();
                    NDIterCasting.ConvertValue(imSlot, imDst, NPTypeCode.Double, imResult.typecode);
                    return imResult;
                }

                // Plan "Perf review" item 3 — flat Min / Max over float / integer children through NumPy's own
                // contiguous reduction schedule (DefaultEngine.Evaluate.MinMax.cs): the same ±0-tie and
                // NaN-payload bits as np.max / np.min (the fold below only matched the value), streamed without a
                // temp where the operands allow. Declines to the fold for the layouts / dtypes it does not serve.
                // A float16 child takes NumPy's sequential HALF_maximum / HALF_minimum fold instead
                // (TryExactFlatMinMaxHalf): its first NaN and first ±0 are decided by the visiting order.
                if ((reduce.Kind == NDExprReduceKind.Min || reduce.Kind == NDExprReduceKind.Max)
                    && (NumPyMinMaxReduce.Supports(exprType) || exprType == NPTypeCode.Half))
                {
                    byte* mmSlot = stackalloc byte[NDExprParamPlan.SlotBytes];
                    var mmOp = reduce.Kind == NDExprReduceKind.Max ? MinMaxOp.Max : MinMaxOp.Min;
                    if (exprType == NPTypeCode.Half
                            ? TryExactFlatMinMaxHalf(childProgram, inputs, n, mmOp, mmSlot)
                            : TryExactFlatMinMax(childProgram, inputs, n, mmOp, exprType, mmSlot))
                    {
                        // Min / Max preserve the child dtype, so the slot already holds the result dtype; a caller
                        // out= (validated above) takes the same same_kind conversion the fold path uses.
                        var mmResult = @out ?? NewArray(resultType, FlatReduceShape(childNdim, reduce.Keepdims), false);
                        byte* mmDst = (byte*)mmResult.Address + (long)mmResult.Shape.offset * mmResult.typecode.SizeOf();
                        NDIterCasting.ConvertValue(mmSlot, mmDst, exprType, mmResult.typecode);
                        return mmResult;
                    }
                }

                if (pairwiseSum || sequentialProd)
                {
                    // The reduction runs at the child (== result) dtype; a 16-byte slot holds
                    // any scalar including Complex.
                    byte* accSlot = stackalloc byte[NDExprParamPlan.SlotBytes];
                    *(ulong*)accSlot = 0;
                    *(ulong*)(accSlot + 8) = 0;

                    // Plan P2 M3 — stream the SAME pairwise / sequential schedule over the child without
                    // materializing it (DefaultEngine.Evaluate.Stream.cs): bit-identical to the materialized
                    // reduce below by construction, ~2x faster (no N-element temp written and read back).
                    // Serves contiguous inputs in one shared memory order; anything else returns false and
                    // takes the materialize path unchanged.
                    if (!TryStreamFlatReduce(childProgram, inputs, n, sequentialProd, accSlot))
                    {
                        // Materialize the child once (fresh + contiguous); `using` releases it after the
                        // reduce — it never escapes.
                        using var materialized = EvaluateCore(childProgram, inputs, null);
                        byte* mSrc = (byte*)materialized.Address
                                     + (long)materialized.Shape.offset * exprType.SizeOf();

                        if (sequentialProd)
                            SequentialProductInto(mSrc, n, exprType, accSlot);   // np.multiply.reduce order
                        else
                            PairwiseSumInto(mSrc, n, exprType, accSlot);         // np.add.reduce (pairwise)
                    }

                    if (reduce.Kind == NDExprReduceKind.Mean)
                        DivideAccByCount(accSlot, exprType, n);              // np._mean: divide at result dtype

                    // Flat keepdims (plan P2 M5) allocates (1,)*childNdim — still ONE element at offset
                    // 0, so the direct single-element write below is unchanged; only the wrapper rank
                    // differs. A caller out= (already ValidateFlatReduceOut'd) is used as given.
                    var reduceResult = @out ?? NewArray(resultType, FlatReduceShape(childNdim, reduce.Keepdims), false);
                    byte* rDst = (byte*)reduceResult.Address
                                 + (long)reduceResult.Shape.offset * reduceResult.typecode.SizeOf();
                    NDIterCasting.ConvertValue(accSlot, rDst, exprType, reduceResult.typecode);
                    return reduceResult;
                }
            }

            // Slot 0 (16 bytes) is the accumulator — wide enough for decimal / Complex; the hoisted
            // parameters follow it (NDExprParamPlan.ReduceParamOffset), packed once per call.
            byte* slot = stackalloc byte[NDExprParamPlan.SlotBytes * (1 + program.ParamCount)];
            *(ulong*)slot = 0;
            *(ulong*)(slot + 8) = 0;
            if (program.ParamCount > 0)
                program.PackParams(inputs, slot + NDExprParamPlan.ReduceParamOffset);

            if (n == 0)
            {
                switch (reduce.Kind)
                {
                    case NDExprReduceKind.Min:
                    case NDExprReduceKind.Max:
                        // NumPy's ValueError (it derives from ArgumentException), as np.max / np.min raise it.
                        throw new ValueError(
                            $"zero-size array to reduction operation {ReduceUfuncName(reduce.Kind)} which has no identity");
                    case NDExprReduceKind.Prod:
                        WriteOne(slot, accType);
                        break;
                    case NDExprReduceKind.Mean:
                        WriteMeanOfEmpty(slot, accType); // NaN, like np.mean([]) (NumPy warns)
                        break;
                    case NDExprReduceKind.All:
                        *slot = 1; // np.all([]) == True (vacuous truth); Any([]) keeps the zeroed slot (False)
                        break;
                        // Sum / Any: identity 0 already in the slot.
                }
            }
            else
            {
                switch (reduce.Kind)
                {
                    case NDExprReduceKind.Prod:
                        WriteOne(slot, accType);
                        break;
                    case NDExprReduceKind.Min:
                    case NDExprReduceKind.Max:
                        WriteMinMaxIdentity(slot, accType, isMin: reduce.Kind == NDExprReduceKind.Min);
                        break;
                    case NDExprReduceKind.All:
                        *slot = 1; // logical_and identity True; the kernel folds AND into it (Any: 0 already)
                        break;
                        // Sum / Mean / Any: identity 0 already in the slot.
                }

                // Plan lever 3 (bool folds): a flat Any / All / count-of-true over a bool child streams through
                // the child's SIMD kernel + vectorized block scans (DefaultEngine.Evaluate.Stream.cs) — exact by
                // construction (OR / AND / an integer count do not depend on order). Anything else, or operands
                // the streams cannot walk, folds through the scalar kernel below exactly as before.
                if (!TryStreamBoolFold(program, inputs, n, reduce.Kind, accType, slot))
                {
                    var kernel = program.FlatReduceKernel;
                    using var iter = NDIterRef.MultiNew(
                        ops.Length, ops,
                        NDIterGlobalFlags.EXTERNAL_LOOP, NPY_ORDER.NPY_KEEPORDER,
                        NPY_CASTING.NPY_SAFE_CASTING,
                        EvalReduceFlags(ops.Length),
                        null);

                    iter.ForEach(kernel, slot);
                }

                if (reduce.Kind == NDExprReduceKind.Mean)
                {
                    switch (accType)
                    {
                        case NPTypeCode.Double:
                            *(double*)slot /= n;
                            break;
                        case NPTypeCode.Decimal:
                            *(decimal*)slot /= n;
                            break;
                        case NPTypeCode.Complex:
                            *(System.Numerics.Complex*)slot = ComplexDivideByCountLikeNumPy(*(System.Numerics.Complex*)slot, n);
                            break;
                        default:
                            throw new NotSupportedException($"mean accumulator {accType} — typing bug.");
                    }
                }
            }

            // Flat keepdims (plan P2 M5): (1,)*childNdim is one element at offset 0, so the direct write
            // is unchanged — only the result's wrapper rank differs from the 0-d scalar form.
            var result = @out ?? NewArray(resultType, FlatReduceShape(childNdim, reduce.Keepdims), false);
            byte* dst = (byte*)result.Address
                        + (long)result.Shape.offset * result.typecode.SizeOf();
            NDIterCasting.ConvertValue(slot, dst, accType, result.typecode);
            return result;
        }

        /// <summary>
        /// Host-delegated reductions (plan P2 M4-tail + M4c): the value kinds <c>Ptp</c> / <c>NanMin</c> /
        /// <c>NanMax</c> and the int64 index kinds <c>ArgMax</c> / <c>ArgMin</c> — each answered by the
        /// corresponding public engine reduction (<see cref="np.ptp(NDArray,NDAxis?,NDArray,bool)"/> /
        /// <see cref="np.nanmin(NDArray,int?,NDArray,bool,object,NDArray)"/> / <see cref="np.nanmax(NDArray,int?,NDArray,bool,object,NDArray)"/> /
        /// <see cref="np.argmax(NDArray,int,bool)"/> / <see cref="np.argmin(NDArray,int,bool)"/>) over the child's
        /// values. How the child reaches it decides which BITS come back, so the routes differ per kind:
        /// <list type="bullet">
        /// <item><c>NanMax</c> / <c>NanMin</c> try <see cref="TryExactNanMinMaxEval"/> first: float32/float64 run NumPy's
        /// own <c>fmax</c>/<c>fmin</c> reduction schedules over the buffer NumPy itself reduces (a bare leaf in place, a
        /// computed child over all-C / all-F operands streamed, anything else materialized in NumPy's K-order layout), and
        /// float16 / complex128 run NumPy's sequential BINARY_LOOP fold — so the ±0 sign of a tie and WHICH NaN an all-NaN
        /// slice returns (payload intact) match NumPy. Integer children decline to the materialize route below, where
        /// every schedule is exact (integers have no bit-distinct ties).</item>
        /// <item>complex128 <c>Max</c> / <c>Min</c> (parity QA-21) try <see cref="TryComplexMinMaxEval"/> first: the
        /// engine's <c>np.max</c> / <c>np.min</c> over the buffer NumPy reduces (a bare leaf in place, a computed child
        /// materialized in NumPy's K-order layout), so the first NaN-bearing element and the earlier of a tie are chosen
        /// in NumPy's visiting order. An empty or 0-d child declines to the materialize route below, whose engine call
        /// raises NumPy's zero-size error or returns the lone element.</item>
        /// <item><c>ArgMax</c> / <c>ArgMin</c> try <see cref="TryStreamArgReduce"/> first. Either way the index follows the
        /// LOGICAL C-order first-occurrence / first-NaN rule (NumPy's argmax ravels in C order), which no buffer layout
        /// can change — exact on both routes.</item>
        /// <item><c>Ptp</c> always materializes the child through <see cref="EvaluateCore"/> and reduces that buffer. Its
        /// VALUE is exact (a max minus a min is order-free), but a float result's ±0 sign and NaN payload follow the
        /// materialized buffer's visiting order, which for a PERMUTED computed child is not NumPy's K-order layout —
        /// those bits are not pinned (the same gap the unfused <c>np.max(x * 1, axis)</c> has).</item>
        /// </list>
        /// </summary>
        /// <remarks>
        /// The value kinds preserve the child dtype and the index kinds always yield int64, so
        /// <see cref="ReduceNode.ResolveReduceResultType"/> already equals the engine reduction's own result dtype — no
        /// post-cast is needed except into a caller <paramref name="out"/> of a different (same_kind-castable) dtype. A flat
        /// <c>argmax</c>/<c>argmin</c> returns a scalar <c>long</c>, wrapped into a 0-d int64 array here. The summation
        /// kinds (Sum/Mean/Prod, NanMean/Var/Std) cannot delegate like this — their result depends on the SUMMATION order
        /// even in value — which is why they take the pairwise divert (<see cref="EvaluateStatReduce"/>) instead.
        /// </remarks>
        /// <param name="program">The compiled reduction program; its <c>Reduce</c> carries the kind, axis and keepdims.</param>
        /// <param name="inputs">The call's operand arrays, driving the child's materialization / streaming.</param>
        /// <param name="out">Optional destination; must be 0-d (or <c>(1,)*ndim</c> under keepdims) for a flat reduction and the
        /// reduced shape for an axis one. Null allocates a fresh result.</param>
        /// <param name="options">The call's options; only <see cref="NDEvaluateOptions.Casting"/> is read here — the rule a caller
        /// <paramref name="out"/>'s dtype is checked against before any compute.</param>
        /// <returns>The reduced array (a fresh 0-d scalar / reduced-shape array, or <paramref name="out"/> itself when supplied).</returns>
        /// <exception cref="ArgumentException">A flat reduction was given a wrong-rank <paramref name="out"/>; or the engine
        /// reduction rejects a zero-size input with NumPy's text — <c>zero-size array to reduction operation maximum which has
        /// no identity</c> for Ptp (its max half runs first) and complex Max (<c>… minimum …</c> for Min),
        /// <c>… fmax …</c> / <c>… fmin …</c> for NanMax / NanMin,
        /// <c>attempt to get argmax of an empty sequence</c> (argmin likewise) for the index kinds; or an axis reduction's
        /// out of another shape (NumPy's <see cref="ValueError"/> texts, checked before computing), or an out dtype not
        /// reachable under <see cref="NDEvaluateOptions.Casting"/>.</exception>
        /// <exception cref="IncorrectShapeException">An axis reduction's out does not broadcast with the reduction (NumPy's
        /// "remapped shapes" text).</exception>
        /// <exception cref="NotSupportedException">The dispatcher routed a non-delegating kind here — an internal bug.</exception>
        private unsafe NDArray EvaluateDelegatingReduce(NDExprProgram program, NDArray[] inputs, NDArray @out, in NDEvaluateOptions options = default)
        {
            var reduce = program.Reduce;
            var resultType = program.ResultType;

            // Validate the out cast up front (same order as the fold paths: the cast rule is checked
            // before any compute), so an illegal out dtype fails with evaluate's message, not the
            // engine reduction's. An axis reduction's out shape is checked here too (the final copy broadcasts).
            if (@out is not null)
            {
                ValidateOutCast(resultType, @out.typecode, "evaluate", options.Casting);
                if (reduce.Axis is int outAxis)
                    ValidateAxisReduceOut(@out, BroadcastInputDims(program.IteratorOperands(inputs)), outAxis,
                        reduce.Keepdims, reduce.Kind);
            }

            // ArgMax / ArgMin stream the child instead of materializing it (DefaultEngine.Evaluate.ArgStream.cs): a bare
            // leaf goes straight to the engine argmax, a computed child over all-C operands is produced block by block
            // into L1 and folded as it arrives. `computed` then has exactly the contract of the engine calls below
            // (flat: 0-d int64; axis: keepdims applied), so the shared tail is unchanged. Null = declined, nothing
            // allocated — the materialize route below runs as before.
            NDArray computed = null;
            int childNdim = 0;
            if (reduce.Kind is NDExprReduceKind.ArgMax or NDExprReduceKind.ArgMin)
                computed = TryStreamArgReduce(program, inputs, out childNdim);
            // NanMax / NanMin over a float child run NumPy's own fmax / fmin schedules over the buffer NumPy reduces
            // (DefaultEngine.Evaluate.MinMaxAxis.cs) — the materialize-then-np.nanmax route below walks EvaluateCore's layout,
            // which for a permuted child is not NumPy's, and fmax's ±0-tie / NaN-payload bits depend on it. Same contract as
            // the engine calls below; null = declined, nothing allocated.
            else if (reduce.Kind is NDExprReduceKind.NanMax or NDExprReduceKind.NanMin)
                computed = TryExactNanMinMaxEval(program, inputs, out childNdim);
            // complex128 Max / Min: np.max / np.min over the buffer NumPy reduces (TryComplexMinMaxEval); same contract,
            // null = declined (an empty or 0-d child), nothing allocated.
            else if (reduce.Kind is NDExprReduceKind.Max or NDExprReduceKind.Min)
                computed = TryComplexMinMaxEval(program, inputs, out childNdim);

            if (computed is null)
            {
                // Materialize the child once (fresh + contiguous). `using` releases it at the end of this block,
                // after the delegated reduction has read it; every delegated reduction allocates a FRESH result
                // (Ptp is a subtract, NanMin/NanMax are reductions, ArgMax/ArgMin allocate their index array), so
                // `computed` never aliases `materialized`. Each is the engine member np.ptp / np.nanmin / np.nanmax /
                // np.argmax / np.argmin dispatch to.
                using var materialized = EvaluateCore(program.ChildElementwiseProgram, inputs, null);
                childNdim = materialized.ndim;

                // A FLAT reduce (axis == null) calls the engine reductions WITHOUT keepdims — they return a
                // 0-d scalar, which KeepdimsFlat below reshapes to (1,)*childNdim when requested (plan P2 M5);
                // the AXIS path passes keepdims straight through, since the engine reduction already keeps
                // the reduced axis as size 1. (np.argmax/argmin's flat form is a scalar `long` regardless,
                // wrapped into a 0-d int64 array.)
                bool axisKd = reduce.Axis is int && reduce.Keepdims;
                computed = reduce.Kind switch
                {
                    NDExprReduceKind.Ptp    => Ptp(materialized, reduce.Axis, null, axisKd),
                    NDExprReduceKind.NanMin => NanMin(materialized, reduce.Axis, axisKd),
                    NDExprReduceKind.NanMax => NanMax(materialized, reduce.Axis, axisKd),
                    // complex128 only (the dispatcher's gate); an empty or 0-d child reaches this arm.
                    NDExprReduceKind.Max => ReduceAMax(materialized, reduce.Axis, axisKd),
                    NDExprReduceKind.Min => ReduceAMin(materialized, reduce.Axis, axisKd),
                    NDExprReduceKind.ArgMax => reduce.Axis is int axMax
                        ? ArgMax(materialized, axMax, reduce.Keepdims)
                        : FlatArgIndex(materialized, isMax: true),
                    NDExprReduceKind.ArgMin => reduce.Axis is int axMin
                        ? ArgMin(materialized, axMin, reduce.Keepdims)
                        : FlatArgIndex(materialized, isMax: false),
                    _ => throw new NotSupportedException(
                        $"EvaluateDelegatingReduce reached with non-delegating kind {reduce.Kind} — dispatch bug."),
                };
            }

            // Flat keepdims (plan P2 M5): keep every axis as size 1 → (1,)*childNdim over the
            // child's rank. A 0-d child stays 0-d; keepdims=false is a no-op.
            if (reduce.Axis is null)
                computed = KeepdimsFlat(computed, childNdim, reduce.Keepdims);

            if (@out is null)
                return computed;

            // A flat reduction's out must be 0-d (or (1,)*childNdim under keepdims); NumPy rejects any other with its
            // reduction texts (the fold path raises the identical ones — see EvaluateReduce), checked after the compute
            // here as np.argmax checks after its empty test. The axis case's out shape was checked before computing.
            if (reduce.Axis is null)
                ValidateFlatReduceOut(@out, BroadcastInputDims(program.IteratorOperands(inputs)), reduce.Keepdims, reduce.Kind);

            // The cast was validated under the caller's casting= before computing, so the copy itself is unchecked
            // (a fixed same_kind here refused what casting='unsafe' had allowed), matching the axis fold path's tail.
            UnmanagedStorage.Copyto(@out, computed, NPY_CASTING.NPY_UNSAFE_CASTING);
            return @out;
        }

        /// <summary>
        ///     np.argmax / np.argmin's flat form over a materialized child, as <see cref="EvaluateDelegatingReduce"/> returns
        ///     it: the engine's 0-d index (<see cref="ArgMax(NDArray)"/> / <see cref="ArgMin(NDArray)"/>, the members
        ///     np.argmax's and np.argmin's <c>long</c> forms read) read as a <c>long</c> and wrapped into a fresh 0-d int64
        ///     array.
        /// </summary>
        /// <param name="materialized">The materialized child.</param>
        /// <param name="isMax">True for the index of the maximum, false for the minimum's.</param>
        /// <returns>A fresh 0-d int64 array holding the flat index (the first occurrence, NaN first, as NumPy's).</returns>
        /// <exception cref="ValueError">An empty child: <c>attempt to get argmax of an empty sequence</c> (argmin likewise),
        ///     raised by the engine member.</exception>
        private NDArray FlatArgIndex(NDArray materialized, bool isMax)
        {
            // The engine's 0-d index is a temporary of this call, released once its value is read: np.argmax's long form
            // left it to its caller's scope, and not every route into this host runs under one (the engine's
            // compiled-program and positional Evaluate overloads open none).
            using var index = isMax ? ArgMax(materialized) : ArgMin(materialized);
            return NewScalar((long)index);
        }

        // =====================================================================================
        // Plan P2 M4c (summation kinds) — NanMean / Var / Std, host-computed over the materialized
        // child with the SAME NumPy-exact pairwise sum the M1/M2 diverts use.
        //
        // These CANNOT delegate to the engine's np.nanmean/np.var (their flat sum is a drifting
        // multi-accumulator SIMD fold, not NumPy's pairwise), and they CANNOT be tree rewrites
        // (nanmean's divisor is a per-slab non-NaN count; var/std are two-pass with a ddof divisor).
        // So the host materializes the child once and reproduces NumPy's own algorithm op for op:
        //   NanMean = pairwise_sum(NaN→0) / count_of_non_NaN
        //   Var     = pairwise_sum((x − mean)²) / max(N − ddof, 0),  mean = pairwise_sum(x) / N
        //   Std     = sqrt(Var)
        // A FLAT reduction folds the child's buffer in MEMORY order (bit-exact for a C- or
        // F-contiguous child alike, since np.add.reduce over a contiguous buffer iterates memory
        // order); the AXIS path rides the engine's own bit-exact axis add.reduce over the
        // C-contiguous child (the strict-F multi-D axis corner is the same one M2 leaves excused).
        // Float16 and Decimal are rejected — a bit-exact float16 var needs a float16 pairwise kernel
        // (the "Half not diverted" gap M1/M2 share) and Decimal has neither a NumPy analog nor a
        // pairwise kernel here. Bit-exact vs NumPy 2.4.2 for the other 13 dtypes; NO excuse.
        // =====================================================================================
        /// <summary>
        ///     The host route of <c>NanMean</c>, <c>Var</c> and <c>Std</c> (see the block above): the child materialized once,
        ///     then NumPy's own algorithm over the pairwise sum, flat or along one axis.
        /// </summary>
        /// <param name="program">The compiled reduction program; its <c>Reduce</c> carries the kind, axis, keepdims and ddof.</param>
        /// <param name="inputs">The call's operand arrays.</param>
        /// <param name="out">Optional destination: 0-d (or <c>(1,)*ndim</c> under keepdims) for a flat reduction, the
        ///     reduced shape for an axis one; null allocates a fresh result.</param>
        /// <param name="options">The call's options; only <see cref="NDEvaluateOptions.Casting"/> is read (the rule the
        ///     out's dtype is checked against before computing).</param>
        /// <returns>The reduced array, or <paramref name="out"/> itself when supplied.</returns>
        /// <exception cref="ArgumentException">An out of the wrong shape (NumPy's <see cref="ValueError"/> texts) or of a
        ///     dtype the casting rule refuses.</exception>
        /// <exception cref="IncorrectShapeException">An axis reduction's out does not broadcast with the reduction.</exception>
        /// <exception cref="NotSupportedException">A float16 or decimal child (no bit-exact pairwise sum for them).</exception>
        private unsafe NDArray EvaluateStatReduce(NDExprProgram program, NDArray[] inputs, NDArray @out, in NDEvaluateOptions options = default)
        {
            var reduce = program.Reduce;
            var resultType = program.ResultType;

            // Validate the out cast up front (same order as every reduce path), and an axis reduction's out shape: the
            // final copy broadcasts.
            if (@out is not null)
            {
                ValidateOutCast(resultType, @out.typecode, "evaluate", options.Casting);
                if (reduce.Axis is int outAxis)
                    ValidateAxisReduceOut(@out, BroadcastInputDims(program.IteratorOperands(inputs)), outAxis,
                        reduce.Keepdims, reduce.Kind);
            }

            using var materialized = EvaluateCore(program.ChildElementwiseProgram, inputs, null);
            NPTypeCode ct = materialized.typecode;

            // Half needs a float16 pairwise sum kernel that does not exist (NumPy accumulates a float16
            // variance IN float16 — a widen-to-float32 computation is NOT bit-exact, ~30% of inputs
            // differ); Decimal has no NumPy analog and no pairwise kernel. Reject both with a directed
            // message rather than silently returning a divergent value.
            if (ct == NPTypeCode.Half || ct == NPTypeCode.Decimal)
                throw new NotSupportedException(
                    $"np.evaluate {ReduceUfuncName(reduce.Kind)} does not support the {ct} dtype yet " +
                    $"(a bit-exact float16/decimal reduction needs a pairwise sum kernel that dtype lacks; " +
                    $"use np.{ReduceUfuncName(reduce.Kind)} directly). Plan P2 M-Half/M-Decimal.");

            // np.nanmean reads its axis through np.sum first (ufunc.reduce's rule: a 0-d child takes axis 0 / -1 as no
            // axis, the flat answer), where np.var / np.std count the reduced items with normalize_axis_index (which
            // raises for every axis of a 0-d child): only NanMean drops the axis here.
            int? axis = reduce.Axis;
            if (reduce.Kind == NDExprReduceKind.NanMean && materialized.ndim == 0 && axis is 0 or -1)
                axis = null;

            NDArray computed = reduce.Kind == NDExprReduceKind.NanMean
                ? ExactNanMean(materialized, axis, reduce.Keepdims, resultType)
                : ExactVarStd(materialized, axis, reduce.Keepdims, reduce.Ddof,
                              sqrtResult: reduce.Kind == NDExprReduceKind.Std, resultType);

            // ExactNanMean/ExactVarStd apply keepdims on the AXIS path (via FinishReduced); a FLAT reduce
            // returns a 0-d scalar, so keep every axis as size 1 here → (1,)*childNdim (plan P2 M5).
            if (axis is null)
                computed = KeepdimsFlat(computed, materialized.ndim, reduce.Keepdims);

            if (@out is null)
                return computed;

            // A flat reduction's out must be 0-d (or (1,)*childNdim under keepdims); NumPy rejects any other with its
            // reduction texts (the same as the fold / delegating paths). The axis out shape was checked before computing.
            if (axis is null)
                ValidateFlatReduceOut(@out, materialized.Shape.dimensions, reduce.Keepdims, reduce.Kind);

            // The cast was validated under the caller's casting= up front: the copy itself is unchecked.
            UnmanagedStorage.Copyto(@out, computed, NPY_CASTING.NPY_UNSAFE_CASTING);
            return @out;
        }

        // =====================================================================================
        // Plan P2 M4c-average — weighted np.average, host-computed over the TWO materialized children.
        //
        // np.average(v, w) = Σ(v·w) / Σ(w), with BOTH sums and the product forced to ONE result dtype
        // (NumPy's `np.multiply(v, w, dtype=rt).sum(dtype=rt) / w.sum(dtype=rt)`), so an integer average
        // is a float64 computation with no integer wrap. The host materializes the two children once
        // (the M1/M2 route — fresh, contiguous arrays at their natural dtypes), casts each to the result
        // dtype, forms the product and reduces the product and the weights with the SAME NumPy-exact
        // pairwise sum (`ExactSumArray`) the M1/M2 diverts use — NOT the drifting multi-accumulator
        // engine sum the library `np.average` itself uses, which is exactly why the fused Average is
        // BIT-EXACT with NumPy where the library `np.average` is only allclose at large N. Then divides.
        //
        // Zero total weight (an empty input included) raises DivideByZeroException with NumPy's verbatim
        // "Weights sum to zero, can't be normalized" — checked BEFORE the divide, exactly as
        // np.average does; a NaN weight makes the denominator NaN (NaN != 0), so it is not a zero and
        // the result is NaN, matching NumPy. Half / Decimal result dtypes are rejected (no pairwise sum
        // kernel — the gap M1/M2/M4c-summation share). Bit-exact vs NumPy 2.4.2 for Single/Double/
        // Complex; NO MisalignedRegistry excuse.
        // =====================================================================================
        /// <summary>
        ///     The weighted average's host route (see the block above): <c>Σ(v·w) / Σ(w)</c> at the result dtype, both sums
        ///     NumPy's pairwise <c>add.reduce</c>, streamed when the operands allow and materialized otherwise.
        /// </summary>
        /// <param name="program">The weighted-average program (its <c>Average</c> carries the axis and keepdims).</param>
        /// <param name="inputs">The call's operand arrays (both sub-trees read from this one list).</param>
        /// <param name="out">Optional destination: 0-d (or <c>(1,)*ndim</c> under keepdims) for a flat average, the reduced
        ///     shape for an axis one; null allocates a fresh result.</param>
        /// <param name="options">The call's options; only <see cref="NDEvaluateOptions.Casting"/> is read.</param>
        /// <returns>The average, or <paramref name="out"/> itself when supplied.</returns>
        /// <exception cref="ArgumentException">An out of the wrong shape (<see cref="ValueError"/>, the reduction texts
        ///     naming <c>average</c>: np.average itself has no out=) or of a dtype the casting rule refuses.</exception>
        /// <exception cref="IncorrectShapeException">An axis average's out does not broadcast with the reduction.</exception>
        /// <exception cref="AxisError">The axis is out of range for the broadcast values' rank.</exception>
        /// <exception cref="ZeroDivisionError">A total weight is exactly zero (<c>Weights sum to zero, can't be
        ///     normalized</c>).</exception>
        /// <exception cref="NotSupportedException">A float16 or decimal result dtype.</exception>
        private unsafe NDArray EvaluateWeightedAverage(NDExprProgram program, NDArray[] inputs, NDArray @out, in NDEvaluateOptions options = default)
        {
            var avg = program.Average;
            NPTypeCode rt = program.ResultType;   // Single / Double / Complex (Half / Decimal rejected below)

            // Validate the out cast up front (same order as every reduce path: the cast rule is checked
            // before any compute), so an illegal out dtype fails with evaluate's message; an axis average's out
            // shape too, over the broadcast of both sub-trees' operands (the final copy broadcasts).
            if (@out is not null)
            {
                ValidateOutCast(rt, @out.typecode, "evaluate", options.Casting);
                if (avg.Axis is int outAxis)
                    ValidateAxisReduceOut(@out,
                        BroadcastInputDims(Concat(program.AvgValuesProgram.IteratorOperands(inputs),
                                                  program.AvgWeightsProgram.IteratorOperands(inputs))),
                        outAxis, avg.Keepdims, null);
            }

            // A bit-exact float16 / decimal average needs a pairwise sum kernel that dtype lacks (the
            // "Half not diverted" gap M1/M2/M4c-summation share). Reject with a directed message rather
            // than silently returning a divergent value — use np.average directly for those.
            if (rt == NPTypeCode.Half || rt == NPTypeCode.Decimal)
                throw new NotSupportedException(
                    $"np.evaluate average does not support the {rt} result dtype yet " +
                    "(a bit-exact float16/decimal reduction needs a pairwise sum kernel that dtype lacks; " +
                    "use np.average directly). Plan P2 M-Half/M-Decimal.");

            NDArray num, den;
            int? nax;
            int avgChildNdim;

            // Plan lever 4 — stream both sums with no temporaries (DefaultEngine.Evaluate.Stream.cs, the M3
            // machinery): Σ(v·w) and Σ(w) are two NumPy-exact Sum reductions over the children
            // AvgNumeratorProgram / AvgDenominatorProgram, each driven by the SAME pairwise recursion / axis
            // schedule the materialize route's ExactSumArray runs — so the result is bit-identical to it for
            // C-contiguous operands, and for all-F operands the flat stream walks MEMORY order exactly as
            // NumPy's `.sum()` of the F-contiguous product does (the C copy below did not: it summed F inputs
            // in C order). Anything the streams decline (broadcast, strided, mixed order, F along an axis,
            // empty) takes the materialize route unchanged.
            if (!TryStreamWeightedAverage(program, inputs, avg, rt, out num, out den, out nax, out avgChildNdim))
            {
                // Materialize both children once (fresh, contiguous, at their natural dtypes). NOT `using`:
                // ToResultContig REUSES the materialized array when it is already result-dtype and
                // C-contiguous (the common case — v/w bare arrays or a same-dtype expression), so vRt/wRt
                // then ALIAS vMat/wMat and ownership is tracked by the ReferenceEquals guards below rather
                // than a scope disposer that would double-dispose the shared array. The enclosing
                // [NDScoped] Evaluate reclaims either on an exception between here and the disposes.
                NDArray vMat = EvaluateCore(program.AvgValuesProgram, inputs, null);
                NDArray wMat = EvaluateCore(program.AvgWeightsProgram, inputs, null);

                // Bring each child to the result dtype as a C-contiguous array — REUSED when the
                // materialize already produced one (no redundant copy; the whole ~23x-at-100K cost of the
                // bare-array average was two such copies), else a fresh copy/astype. A fresh array leaves
                // the now-spent materialize intermediate to dispose here; a reused one aliases it, so the
                // single dispose of vRt/wRt below (995 / 1012) frees it exactly once.
                NDArray vRt = ToResultContig(vMat, rt);
                NDArray wRt = ToResultContig(wMat, rt);
                if (!ReferenceEquals(vRt, vMat)) vMat.Dispose();
                if (!ReferenceEquals(wRt, wMat)) wMat.Dispose();

                // Product at the result dtype (the two children broadcast together, like any fused binary);
                // guard C-contiguity for ExactSumArray (a C-input multiply is C, but stay defensive).
                NDArray prod0 = vRt * wRt;
                NDArray prod = prod0.Shape.IsContiguous ? prod0 : prod0.copy();
                if (!ReferenceEquals(prod, prod0)) prod0.Dispose();
                vRt.Dispose();

                // Denominator weights at the result dtype, broadcast to the PRODUCT's shape so the total
                // weight counts each element as many times as the numerator does (a same-shape average — the
                // np.average contract — needs no broadcast; wForDen is then wRt itself).
                NDArray wForDen = SameDims(wRt.Shape, prod.Shape)
                    ? wRt
                    : NDArray.broadcast_to(wRt, prod.Shape).copy();

                // np.average's normalize_axis_tuple(axis, a.ndim, argname="axis"): NumPy's AxisError names the argument
                // ("axis: axis 2 is out of bounds for array of dimension 2").
                nax = avg.Axis is int rawAxis ? Shape.check_and_adjust_axis(prod.ndim, rawAxis, "axis") : (int?)null;
                avgChildNdim = prod.ndim;                      // the (broadcast) rank — the flat keepdims result is (1,)*avgChildNdim

                num = ExactSumArray(prod, nax, rt);            // Σ(v·w) at rt (pairwise / axis add.reduce)
                den = ExactSumArray(wForDen, nax, rt);         // Σ(w)   at rt

                prod.Dispose();
                if (!ReferenceEquals(wForDen, wRt)) wForDen.Dispose();
                wRt.Dispose();
            }

            // NumPy raises BEFORE dividing when any (per-slab) total weight is exactly zero.
            if (AverageDenominatorHasZero(den, rt))
            {
                num.Dispose();
                den.Dispose();
                throw new ZeroDivisionError("Weights sum to zero, can't be normalized");
            }

            NDArray computed = num / den;                      // rt/rt → rt (complex divide is bit-exact)
            num.Dispose();
            den.Dispose();

            if (avg.Keepdims && nax is int kdAxis)
            {
                NDArray kd = RelabelOrReshape(computed, WithUnitAxis(computed.Shape.dimensions, kdAxis));
                computed = kd;
            }
            else if (avg.Axis is null)
            {
                // Flat keepdims (plan P2 M5): keep every axis as size 1 → (1,)*avgChildNdim over the
                // (broadcast) product's rank. keepdims=false is a no-op; a 0-d child stays 0-d.
                computed = KeepdimsFlat(computed, avgChildNdim, avg.Keepdims);
            }

            if (@out is null)
                return computed;

            // A flat average's out must be 0-d (or (1,)*avgChildNdim under keepdims), checked with the reduction texts
            // of the fold / delegating / stat paths over the broadcast of both sub-trees' operands (np.average has no
            // out=, so the text names "average"). The axis out shape was checked before computing.
            if (avg.Axis is null)
                ValidateFlatReduceOut(@out,
                    BroadcastInputDims(Concat(program.AvgValuesProgram.IteratorOperands(inputs),
                                              program.AvgWeightsProgram.IteratorOperands(inputs))),
                    avg.Keepdims, "average");

            // The cast was validated under the caller's casting= up front: the copy itself is unchecked.
            UnmanagedStorage.Copyto(@out, computed, NPY_CASTING.NPY_UNSAFE_CASTING);
            return @out;
        }

        /// <summary>
        /// A C-contiguous view of <paramref name="m"/> at dtype <paramref name="rt"/> for the weighted-average
        /// pairwise sums: <paramref name="m"/> ITSELF when it is already result-dtype and C-contiguous (the
        /// common case — the materialize already produced exactly that, so no copy is made), a C-order
        /// <c>copy()</c> when it is result-dtype but not C-contiguous (F/strided — normalize so the memory-order
        /// pairwise sum equals NumPy's C-order sum), or a fresh <c>astype(rt)</c> for a different dtype.
        /// <para>
        /// CALLER CONTRACT: the return value ALIASES <paramref name="m"/> in the first case, so the caller must
        /// test <c>ReferenceEquals(result, m)</c> before disposing <paramref name="m"/> — disposing both would
        /// double-free the shared array. Mirrors the reuse pattern of <see cref="EnsureContiguous"/>. The result
        /// is always C-contiguous, which <see cref="ExactSumArray"/> requires for its memory-order fold.
        /// </para>
        /// </summary>
        /// <param name="m">A freshly materialized child (any dtype/layout).</param>
        /// <param name="rt">The average's result dtype.</param>
        /// <returns><paramref name="m"/> reused, or a fresh C-contiguous array at <paramref name="rt"/>.</returns>
        private static NDArray ToResultContig(NDArray m, NPTypeCode rt)
            => m.typecode == rt
                ? (m.Shape.IsContiguous ? m : m.copy())   // already rt + C-contiguous → reuse (was a redundant copy); F/strided → normalize to C
                : m.astype(DType.From(rt));               // a dtype change always yields a fresh C-contiguous array

        /// <summary>Do two shapes have identical dimensions (so no broadcast is needed for the denominator sum)?</summary>
        /// <param name="a">The first shape.</param>
        /// <param name="b">The second shape.</param>
        /// <returns>True when the dimension arrays match element for element.</returns>
        private static bool SameDims(Shape a, Shape b)
        {
            var da = a.dimensions; var db = b.dimensions;
            if (da.Length != db.Length) return false;
            for (int i = 0; i < da.Length; i++)
                if (da[i] != db[i]) return false;
            return true;
        }

        /// <summary>
        /// Does any element of the (fresh, C-contiguous) denominator <paramref name="den"/> equal exactly
        /// zero — NumPy's <c>scl == 0.0</c> zero-weight check (per slab for the axis form)? A complex
        /// denominator is zero iff BOTH components are zero; a NaN denominator is NOT zero (so a NaN weight
        /// yields NaN, not a raise), matching NumPy.
        /// </summary>
        /// <param name="den">The denominator (total weight) array, dtype <paramref name="rt"/>.</param>
        /// <param name="rt">The denominator dtype (Single / Double / Complex).</param>
        /// <returns>True when any total weight is exactly zero.</returns>
        /// <exception cref="NotSupportedException"><paramref name="rt"/> is not a served average dtype (a typing bug).</exception>
        private static unsafe bool AverageDenominatorHasZero(NDArray den, NPTypeCode rt)
        {
            long n = den.size;
            byte* p = (byte*)den.Address + (long)den.Shape.offset * rt.SizeOf();
            switch (rt)
            {
                case NPTypeCode.Single: { float* f = (float*)p; for (long i = 0; i < n; i++) if (f[i] == 0f) return true; return false; }
                case NPTypeCode.Double: { double* f = (double*)p; for (long i = 0; i < n; i++) if (f[i] == 0d) return true; return false; }
                case NPTypeCode.Complex: { var z = (System.Numerics.Complex*)p; for (long i = 0; i < n; i++) if (z[i].Real == 0d && z[i].Imaginary == 0d) return true; return false; }
                default: throw new NotSupportedException($"average denominator dtype {rt} — typing bug.");
            }
        }

        /// <summary>
        /// <c>np.nanmean</c> over the freshly materialized child. Result dtype <paramref name="resultT"/>
        /// (int/bool/char→float64, float32/float64 preserved, complex128 preserved). A float/complex
        /// child skips NaN per element (an all-NaN slice → NaN); an integer/bool/char child carries no
        /// NaN and is exactly the plain mean.
        /// </summary>
        private unsafe NDArray ExactNanMean(NDArray m, int? axis, bool keepdims, NPTypeCode resultT)
        {
            NPTypeCode ct = m.typecode;
            bool floaty = ct == NPTypeCode.Single || ct == NPTypeCode.Double || ct == NPTypeCode.Complex;
            // Compute dtype: complex stays complex, float32 stays float32, everything else → float64.
            NPTypeCode accT = ct == NPTypeCode.Single ? NPTypeCode.Single
                            : ct == NPTypeCode.Complex ? NPTypeCode.Complex
                            : NPTypeCode.Double;

            if (axis is null)
            {
                long n = m.size;
                // A memory-order accT source buffer (m's buffer directly for a float/complex child;
                // a widened float64 buffer for an integer/bool/char child).
                using var srcHolder = StatFlatSource(m, accT, out byte* src);

                if (!floaty)
                {
                    // No NaN — nanmean == mean: pairwise sum / n at accT (float64).
                    return FlatMeanScalar(src, n, accT, n, resultT);
                }

                // Build the NaN-cleaned buffer and count the finite elements (memory order).
                var cleaned = NewArray(accT, new Shape(n), false);
                byte* cp = (byte*)cleaned.Address;
                long count = BuildCleanedFlat(src, cp, n, accT);

                byte* slot = stackalloc byte[NDExprParamPlan.SlotBytes];
                *(ulong*)slot = 0; *(ulong*)(slot + 8) = 0;
                PairwiseSumInto(cp, n, accT, slot);
                cleaned.Dispose();

                DivideSlotByCount(slot, accT, count);              // total / count (Smith form for complex)
                return ScalarFromSlot(slot, accT, resultT);
            }

            // ---- axis ----
            int nd = m.ndim;
            int ax = NormalizeAxis(axis.Value, nd);
            long axisSize = m.Shape.dimensions[ax];
            NDArray w = EnsureContiguous(m, accT);                 // C-contiguous accT child

            NDArray reduced;
            if (!floaty)
            {
                reduced = ExactSumArray(w, ax, accT);              // float64 axis sum (no NaN)
                DivideByConst(reduced, accT, axisSize);            // / axisSize
            }
            else
            {
                // Per-slab: nansum(cleaned) / count(present). `cleaned` is NaN→0, `present` is 1.0/0.0.
                var cleaned = NewArray(accT, w.Shape.Clone(), false);
                var present = NewArray(NPTypeCode.Double, w.Shape.Clone(), false);
                BuildCleanedAndPresent(
                    (byte*)w.Address + (long)w.Shape.offset * accT.SizeOf(),
                    (byte*)cleaned.Address, (double*)present.Address, w.size, accT);

                NDArray totals = ExactSumArray(cleaned, ax, accT);
                NDArray counts = ExactSumArray(present, ax, NPTypeCode.Double); // exact integer counts as float64
                cleaned.Dispose(); present.Dispose();

                DivideByCounts(totals, accT, counts);              // per-element total/count
                counts.Dispose();
                reduced = totals;
            }

            return FinishReduced(reduced, ax, keepdims, accT, resultT);
        }

        /// <summary>
        /// <c>np.var</c> (or <c>np.std</c> when <paramref name="sqrtResult"/>) over the materialized
        /// child: NumPy's two-pass <c>_var</c> — <c>mean = Σx / N</c>, then <c>Σ(x − mean)² / max(N −
        /// ddof, 0)</c> — reproduced over the exact pairwise sum. A complex128 child yields a REAL
        /// float64 result (<c>|x − mean|²</c>). NaN PROPAGATES (every element participates), and an
        /// empty / degenerate divisor yields NaN / ±inf, matching NumPy.
        /// </summary>
        private unsafe NDArray ExactVarStd(NDArray m, int? axis, bool keepdims, int ddof, bool sqrtResult, NPTypeCode resultT)
        {
            NPTypeCode ct = m.typecode;
            bool complexInput = ct == NPTypeCode.Complex;
            // Mean/accumulate dtype and deviation (|x−mean|²) dtype.
            NPTypeCode accT = ct == NPTypeCode.Single ? NPTypeCode.Single
                            : complexInput ? NPTypeCode.Complex
                            : NPTypeCode.Double;
            NPTypeCode devT = complexInput ? NPTypeCode.Double : accT; // complex variance is real

            if (axis is null)
            {
                long n = m.size;
                using var srcHolder = StatFlatSource(m, accT, out byte* src);

                // mean = Σx / n (Smith divide for complex).
                byte* meanSlot = stackalloc byte[NDExprParamPlan.SlotBytes];
                *(ulong*)meanSlot = 0; *(ulong*)(meanSlot + 8) = 0;
                PairwiseSumInto(src, n, accT, meanSlot);
                DivideSlotByCount(meanSlot, accT, n);

                // d2[i] = (x−mean)² (real) or |x−mean|² (complex), in memory order → a devT buffer.
                var d2flat = NewArray(devT, new Shape(n), false);
                BuildSquaredDeviationsFlat(src, (byte*)d2flat.Address, meanSlot, n, accT, devT);

                byte* ssum = stackalloc byte[NDExprParamPlan.SlotBytes];
                *(ulong*)ssum = 0; *(ulong*)(ssum + 8) = 0;
                PairwiseSumInto((byte*)d2flat.Address, n, devT, ssum);
                d2flat.Dispose();

                DivideSlotByCount(ssum, devT, System.Math.Max(n - ddof, 0));
                if (sqrtResult) SqrtSlot(ssum, devT);
                return ScalarFromSlot(ssum, devT, resultT);
            }

            // ---- axis ----
            int nd = m.ndim;
            int ax = NormalizeAxis(axis.Value, nd);
            long axisSize = m.Shape.dimensions[ax];
            NDArray w = EnsureContiguous(m, accT);                 // C-contiguous accT child

            // mean along axis, kept as size-1 for the broadcast subtract.
            NDArray meanReduced = ExactSumArray(w, ax, accT);
            DivideByConst(meanReduced, accT, axisSize);
            NDArray meanKD = NDArray.expand_dims(meanReduced, ax);
            NDArray dOrig = w - meanKD;                            // broadcast subtract (elementwise-exact)
            NDArray d = dOrig.Shape.IsContiguous ? dOrig : dOrig.copy(); // the sq-dev loop reads memory order
            if (!ReferenceEquals(d, dOrig)) dOrig.Dispose();
            meanReduced.Dispose();                                 // meanKD is a view of it; consumed by the subtract

            // d2[i] = (x−mean)² / |x−mean|², memory order → devT buffer of d's shape.
            var d2 = NewArray(devT, d.Shape.Clone(), false);
            BuildSquaredDeviationsContig(
                (byte*)d.Address + (long)d.Shape.offset * accT.SizeOf(),
                (byte*)d2.Address, d.size, accT, devT);
            d.Dispose();

            NDArray sumsq = ExactSumArray(d2, ax, devT);
            d2.Dispose();
            DivideByConst(sumsq, devT, System.Math.Max(axisSize - ddof, 0));
            if (sqrtResult) SqrtInPlace(sumsq, devT);

            return FinishReduced(sumsq, ax, keepdims, devT, resultT);
        }

        // ---- shared stat helpers -----------------------------------------------------------------

        /// <summary>
        /// Exact NumPy <c>add.reduce</c> of a fresh C-contiguous array (dtype <paramref name="accT"/> ∈
        /// {Single, Double, Complex}) — flat (<paramref name="axis"/> null → 0-d) or along an axis
        /// (→ reduced), reusing the pairwise (flat) / axis (M2) primitives.
        /// </summary>
        private unsafe NDArray ExactSumArray(NDArray a, int? axis, NPTypeCode accT)
        {
            if (axis is null)
            {
                byte* slot = stackalloc byte[NDExprParamPlan.SlotBytes];
                *(ulong*)slot = 0; *(ulong*)(slot + 8) = 0;
                byte* src = (byte*)a.Address + (long)a.Shape.offset * accT.SizeOf();
                PairwiseSumInto(src, a.size, accT, slot);
                var r = NewArray(accT, Shape.NewScalar(), false);
                NDIterCasting.ConvertValue(slot, (byte*)r.Address + (long)r.Shape.offset * accT.SizeOf(), accT, accT);
                return r;
            }

            int nd = a.ndim;
            int ax = NormalizeAxis(axis.Value, nd);
            var reducedDims = new long[nd - 1];
            for (int d = 0, rd = 0; d < nd; d++) if (d != ax) reducedDims[rd++] = a.Shape.dimensions[d];
            Shape reducedShape = reducedDims.Length > 0 ? new Shape(reducedDims, copy: false) : Shape.NewScalar();
            return ExactAxisSum(a, ax, accT, reducedShape);
        }

        /// <summary>
        /// A memory-order source buffer of dtype <paramref name="accT"/> over the FLAT child <paramref
        /// name="m"/>: for a float/complex child (already accT) it points straight at the child's buffer
        /// with no allocation (returns null holder); for an integer/bool/char child it allocates a
        /// float64 buffer and widens the child's memory-order elements into it (via per-element
        /// <see cref="NDIterCasting.ConvertValue"/>, so every source dtype is handled uniformly).
        /// </summary>
        private unsafe NDArray StatFlatSource(NDArray m, NPTypeCode accT, out byte* src)
        {
            NPTypeCode ct = m.typecode;
            if (ct == accT)
            {
                src = (byte*)m.Address + (long)m.Shape.offset * accT.SizeOf();
                return null; // no buffer to dispose
            }

            long n = m.size;
            var buf = NewArray(accT, new Shape(n), false);
            byte* srcB = (byte*)m.Address + (long)m.Shape.offset * ct.SizeOf();
            byte* dstB = (byte*)buf.Address;
            int ss = ct.SizeOf(), ds = accT.SizeOf();
            for (long i = 0; i < n; i++)
                NDIterCasting.ConvertValue(srcB + i * ss, dstB + i * ds, ct, accT);
            src = dstB;
            return buf;
        }

        /// <summary>Ensure a C-contiguous child of dtype <paramref name="accT"/> for the axis path.</summary>
        private static NDArray EnsureContiguous(NDArray m, NPTypeCode accT)
            => m.typecode == accT
                ? (m.Shape.IsContiguous ? m : m.copy())
                : m.astype(DType.From(accT)); // astype returns a fresh C-contiguous array

        /// <summary>Flat mean of a real/complex source into a fresh 0-d scalar (accT) cast to <paramref name="resultT"/>.</summary>
        private unsafe NDArray FlatMeanScalar(byte* src, long n, NPTypeCode accT, long count, NPTypeCode resultT)
        {
            byte* slot = stackalloc byte[NDExprParamPlan.SlotBytes];
            *(ulong*)slot = 0; *(ulong*)(slot + 8) = 0;
            PairwiseSumInto(src, n, accT, slot);
            DivideSlotByCount(slot, accT, count);
            return ScalarFromSlot(slot, accT, resultT);
        }

        /// <summary>Wrap a 16-byte accumulator slot of dtype <paramref name="fromT"/> into a fresh 0-d array cast to <paramref name="toT"/>.</summary>
        private unsafe NDArray ScalarFromSlot(byte* slot, NPTypeCode fromT, NPTypeCode toT)
        {
            var r = NewArray(toT, Shape.NewScalar(), false);
            NDIterCasting.ConvertValue(slot, (byte*)r.Address + (long)r.Shape.offset * toT.SizeOf(), fromT, toT);
            return r;
        }

        /// <summary>Divide a 16-byte accumulator slot (Single/Double/Complex) in place by an integer count.</summary>
        private static unsafe void DivideSlotByCount(byte* slot, NPTypeCode tc, long count)
        {
            switch (tc)
            {
                case NPTypeCode.Single: *(float*)slot /= (float)count; break;
                case NPTypeCode.Double: *(double*)slot /= (double)count; break;
                case NPTypeCode.Complex:
                    *(System.Numerics.Complex*)slot = ComplexDivideByCountLikeNumPy(*(System.Numerics.Complex*)slot, count);
                    break;
                default: throw new NotSupportedException($"stat divide for {tc} — typing bug.");
            }
        }

        /// <summary>Square root of a 16-byte accumulator slot (Single/Double) in place.</summary>
        private static unsafe void SqrtSlot(byte* slot, NPTypeCode tc)
        {
            switch (tc)
            {
                case NPTypeCode.Single: *(float*)slot = MathF.Sqrt(*(float*)slot); break;
                case NPTypeCode.Double: *(double*)slot = System.Math.Sqrt(*(double*)slot); break;
                default: throw new NotSupportedException($"stat sqrt for {tc} — typing bug.");
            }
        }

        /// <summary>Divide every element of a fresh reduced array (Single/Double/Complex) by a constant integer count.</summary>
        private static unsafe void DivideByConst(NDArray arr, NPTypeCode tc, long count)
        {
            long nEl = arr.size;
            byte* p = (byte*)arr.Address + (long)arr.Shape.offset * tc.SizeOf();
            switch (tc)
            {
                case NPTypeCode.Single: { float* f = (float*)p; float d = (float)count; for (long i = 0; i < nEl; i++) f[i] /= d; break; }
                case NPTypeCode.Double: { double* f = (double*)p; double d = (double)count; for (long i = 0; i < nEl; i++) f[i] /= d; break; }
                case NPTypeCode.Complex: { var f = (System.Numerics.Complex*)p; for (long i = 0; i < nEl; i++) f[i] = ComplexDivideByCountLikeNumPy(f[i], count); break; }
                default: throw new NotSupportedException($"stat divide-by-const for {tc} — typing bug.");
            }
        }

        /// <summary>Divide totals[i] (Single/Double/Complex) by the per-element float64 count[i] (nanmean's per-slab divisor).</summary>
        private static unsafe void DivideByCounts(NDArray totals, NPTypeCode tc, NDArray counts)
        {
            long nEl = totals.size;
            byte* p = (byte*)totals.Address + (long)totals.Shape.offset * tc.SizeOf();
            double* c = (double*)((byte*)counts.Address + (long)counts.Shape.offset * sizeof(double));
            switch (tc)
            {
                case NPTypeCode.Single: { float* f = (float*)p; for (long i = 0; i < nEl; i++) f[i] /= (float)c[i]; break; }
                case NPTypeCode.Double: { double* f = (double*)p; for (long i = 0; i < nEl; i++) f[i] /= c[i]; break; }
                case NPTypeCode.Complex: { var f = (System.Numerics.Complex*)p; for (long i = 0; i < nEl; i++) f[i] = ComplexDivideByCountLikeNumPy(f[i], (long)c[i]); break; }
                default: throw new NotSupportedException($"stat divide-by-counts for {tc} — typing bug.");
            }
        }

        /// <summary>Elementwise square root of a fresh reduced array (Single/Double) in place.</summary>
        private static unsafe void SqrtInPlace(NDArray arr, NPTypeCode tc)
        {
            long nEl = arr.size;
            byte* p = (byte*)arr.Address + (long)arr.Shape.offset * tc.SizeOf();
            switch (tc)
            {
                case NPTypeCode.Single: { float* f = (float*)p; for (long i = 0; i < nEl; i++) f[i] = MathF.Sqrt(f[i]); break; }
                case NPTypeCode.Double: { double* f = (double*)p; for (long i = 0; i < nEl; i++) f[i] = System.Math.Sqrt(f[i]); break; }
                default: throw new NotSupportedException($"stat sqrt for {tc} — typing bug.");
            }
        }

        /// <summary>Apply keepdims (re-insert the size-1 axis) and cast a fresh reduced array to <paramref name="resultT"/>.</summary>
        private static NDArray FinishReduced(NDArray reduced, int axis, bool keepdims, NPTypeCode fromT, NPTypeCode resultT)
        {
            NDArray r = keepdims ? RelabelOrReshape(reduced, WithUnitAxis(reduced.Shape.dimensions, axis)) : reduced;
            return fromT == resultT ? r : r.astype(DType.From(resultT));
        }

        /// <summary>
        /// Build the flat NaN-cleaned buffer (NaN→0) from a memory-order source and return the count of
        /// finite elements. A complex element is NaN if EITHER component is NaN (np.isnan semantics).
        /// </summary>
        private static unsafe long BuildCleanedFlat(byte* src, byte* cleaned, long n, NPTypeCode accT)
        {
            long count = 0;
            switch (accT)
            {
                case NPTypeCode.Single:
                {
                    float* s = (float*)src; float* d = (float*)cleaned;
                    for (long i = 0; i < n; i++) { float v = s[i]; bool nan = float.IsNaN(v); d[i] = nan ? 0f : v; if (!nan) count++; }
                    break;
                }
                case NPTypeCode.Double:
                {
                    double* s = (double*)src; double* d = (double*)cleaned;
                    for (long i = 0; i < n; i++) { double v = s[i]; bool nan = double.IsNaN(v); d[i] = nan ? 0d : v; if (!nan) count++; }
                    break;
                }
                case NPTypeCode.Complex:
                {
                    var s = (System.Numerics.Complex*)src; var d = (System.Numerics.Complex*)cleaned;
                    for (long i = 0; i < n; i++) { var v = s[i]; bool nan = double.IsNaN(v.Real) || double.IsNaN(v.Imaginary); d[i] = nan ? System.Numerics.Complex.Zero : v; if (!nan) count++; }
                    break;
                }
                default: throw new NotSupportedException($"nanmean clean for {accT} — typing bug.");
            }
            return count;
        }

        /// <summary>Build the C-contiguous NaN-cleaned buffer (NaN→0) and the parallel float64 present buffer (1.0 finite / 0.0 NaN) for the axis nanmean.</summary>
        private static unsafe void BuildCleanedAndPresent(byte* src, byte* cleaned, double* present, long n, NPTypeCode accT)
        {
            switch (accT)
            {
                case NPTypeCode.Single:
                {
                    float* s = (float*)src; float* d = (float*)cleaned;
                    for (long i = 0; i < n; i++) { float v = s[i]; bool nan = float.IsNaN(v); d[i] = nan ? 0f : v; present[i] = nan ? 0d : 1d; }
                    break;
                }
                case NPTypeCode.Double:
                {
                    double* s = (double*)src; double* d = (double*)cleaned;
                    for (long i = 0; i < n; i++) { double v = s[i]; bool nan = double.IsNaN(v); d[i] = nan ? 0d : v; present[i] = nan ? 0d : 1d; }
                    break;
                }
                case NPTypeCode.Complex:
                {
                    var s = (System.Numerics.Complex*)src; var d = (System.Numerics.Complex*)cleaned;
                    for (long i = 0; i < n; i++) { var v = s[i]; bool nan = double.IsNaN(v.Real) || double.IsNaN(v.Imaginary); d[i] = nan ? System.Numerics.Complex.Zero : v; present[i] = nan ? 0d : 1d; }
                    break;
                }
                default: throw new NotSupportedException($"nanmean clean for {accT} — typing bug.");
            }
        }

        /// <summary>Flat squared-deviation buffer from a memory-order source and a scalar mean slot (real: (x−m)²; complex: |x−m|² into a float64 buffer).</summary>
        private static unsafe void BuildSquaredDeviationsFlat(byte* src, byte* d2, byte* meanSlot, long n, NPTypeCode accT, NPTypeCode devT)
        {
            switch (accT)
            {
                case NPTypeCode.Single:
                {
                    float* s = (float*)src; float* o = (float*)d2; float m = *(float*)meanSlot;
                    for (long i = 0; i < n; i++) { float t = s[i] - m; o[i] = t * t; }
                    break;
                }
                case NPTypeCode.Double:
                {
                    double* s = (double*)src; double* o = (double*)d2; double m = *(double*)meanSlot;
                    for (long i = 0; i < n; i++) { double t = s[i] - m; o[i] = t * t; }
                    break;
                }
                case NPTypeCode.Complex:
                {
                    var s = (System.Numerics.Complex*)src; double* o = (double*)d2; var m = *(System.Numerics.Complex*)meanSlot;
                    // |x−m|² as re²+im² (two separate multiplies + add — NOT an FMA; verified to match
                    // np.var(complex) bit-for-bit over 20,000 adversarial inputs, where an FMA does not).
                    for (long i = 0; i < n; i++) { double tr = s[i].Real - m.Real; double ti = s[i].Imaginary - m.Imaginary; o[i] = tr * tr + ti * ti; }
                    break;
                }
                default: throw new NotSupportedException($"var deviations for {accT} — typing bug.");
            }
        }

        /// <summary>Squared-deviation buffer from an already-differenced C-contiguous buffer (real: x²; complex: |x|² into float64).</summary>
        private static unsafe void BuildSquaredDeviationsContig(byte* d, byte* d2, long n, NPTypeCode accT, NPTypeCode devT)
        {
            switch (accT)
            {
                case NPTypeCode.Single:
                {
                    float* s = (float*)d; float* o = (float*)d2;
                    for (long i = 0; i < n; i++) { float t = s[i]; o[i] = t * t; }
                    break;
                }
                case NPTypeCode.Double:
                {
                    double* s = (double*)d; double* o = (double*)d2;
                    for (long i = 0; i < n; i++) { double t = s[i]; o[i] = t * t; }
                    break;
                }
                case NPTypeCode.Complex:
                {
                    var s = (System.Numerics.Complex*)d; double* o = (double*)d2;
                    for (long i = 0; i < n; i++) { double tr = s[i].Real; double ti = s[i].Imaginary; o[i] = tr * tr + ti * ti; }
                    break;
                }
                default: throw new NotSupportedException($"var deviations for {accT} — typing bug.");
            }
        }

        // Axis-aware fused reduction: one pass over the inputs, accumulating into a per-output
        // operand under a REDUCE iterator. evaluate(Sum(a*b, axis:k)) never materializes a*b.
        /// <summary>
        ///     The axis form of <c>Sum</c>, <c>Prod</c>, <c>Mean</c>, real <c>Min</c> / <c>Max</c>, <c>Any</c> and <c>All</c>:
        ///     NumPy's exact schedules where they exist (the pairwise / sequential diverts, the exact min / max, the bool
        ///     folds), the seeded fused fold otherwise.
        /// </summary>
        /// <param name="program">The compiled reduction program.</param>
        /// <param name="inputs">The call's operand arrays.</param>
        /// <param name="out">Optional destination of the reduced shape (keepdims included); null allocates.</param>
        /// <param name="axis">The reduced axis (negative counts from the end of the child's broadcast rank).</param>
        /// <param name="options">The call's options; only <see cref="NDEvaluateOptions.Casting"/> is read.</param>
        /// <returns>The reduced array, or <paramref name="out"/> itself when supplied.</returns>
        /// <exception cref="AxisError"><paramref name="axis"/> is out of range for the child's rank.</exception>
        /// <exception cref="ArgumentException">The out's dtype is refused by the casting rule, or its shape is not the
        ///     result's (NumPy's <see cref="ValueError"/> texts); a <c>Min</c> / <c>Max</c> along an empty axis
        ///     (<see cref="ValueError"/>: <c>zero-size array to reduction operation maximum which has no identity</c>).</exception>
        /// <exception cref="IncorrectShapeException">The out does not broadcast with the reduction.</exception>
        /// <remarks><c>Mean</c> along an empty axis is NaN in the result dtype (NumPy's 0 / 0), and <c>Sum</c> / <c>Prod</c> /
        ///     <c>Any</c> / <c>All</c> return their identity, as NumPy's do.</remarks>
        private unsafe NDArray EvaluateAxisReduce(NDExprProgram program, NDArray[] inputs, NDArray @out, int axis, in NDEvaluateOptions options = default)
        {
            var reduce = program.Reduce;
            var ops = program.IteratorOperands(inputs);

            // Broadcast all inputs to one shape (same rule as the elementwise path).
            Shape inputShape = ResolveInputShape(ops);
            int ndim = inputShape.NDim;
            axis = NormalizeAxis(axis, ndim);

            var accType = program.ReduceAccType;
            var resultType = program.ResultType;

            if (@out is not null)
            {
                ValidateOutCast(resultType, @out.typecode, "evaluate", options.Casting);
                ValidateAxisReduceOut(@out, inputShape.dimensions, axis, reduce.Keepdims, reduce.Kind);
            }

            // Output (reduced) shape = input shape with `axis` removed; reduce-all on 1-D → scalar.
            long axisSize = inputShape[axis];
            var reducedDims = new long[ndim - 1];
            for (int d = 0, rd = 0; d < ndim; d++) if (d != axis) reducedDims[rd++] = inputShape[d];
            Shape reducedShape = reducedDims.Length > 0 ? new Shape(reducedDims, copy: false) : Shape.NewScalar();

            // NumPy's reductions without an identity refuse an empty reduced axis, even when the result itself is empty
            // (PyArray_CopyInitialReduceValues raises before any element is read). The fold below seeds every slot with
            // the kind's start value and skips an empty axis, so the seed came back as the answer: -inf / +inf, or an
            // integer dtype's extreme.
            if (axisSize == 0 && reduce.Kind is NDExprReduceKind.Min or NDExprReduceKind.Max)
                throw new ValueError(
                    $"zero-size array to reduction operation {ReduceUfuncName(reduce.Kind)} which has no identity");

            // -------------------------------------------------------------------------------------
            // Plan P2 M2 — axis Sum/Mean/Prod at NumPy-EXACT precision (mirrors the flat M1 divert).
            //
            // program.AxisReduceKernel below is the 4-accumulator fold: an order-of-summation drift
            // from NumPy's add.reduce (pairwise on a contiguous reduced axis, sequential otherwise)
            // and a lane-interleaved product that reorders the non-associative float multiply —
            // MisalignedRegistry E1. For the dtypes NumPy reduces through a well-defined schedule we
            // reproduce it BIT-FOR-BIT: materialize the child through the already-bit-exact
            // elementwise engine (a fresh, C-contiguous K-order array — the same intermediate NumPy's
            // own unfused np.<reduce>(a*b, axis) would build) and reduce THAT buffer with the exact
            // schedule np.sum · np.prod use. Sum/Mean ride the engine's own axis add.reduce (the
            // IL-emitted pairwise kernel — bit-for-bit np.add.reduce on every layout, PINNED for a
            // contiguous reduced axis, SLAB-sequential for an outer one); Prod runs a sequential
            // memory-order fold (np.multiply.reduce is never pairwise).
            //
            // Gated to a C-contiguous materialized child (!all-strict-F): a fresh child is C-contig
            // unless every input is strictly F-contiguous, in which case NumPy's own reduce would
            // pairwise the (F-contiguous) axis-0 and yield an F-ordered result — an F-layout corner
            // left on the folded path (still E1-excused, and value-exact over the corpus's benign
            // pools). Deliberately NOT diverted (each a later milestone): Half at any axis (no float16
            // pairwise kernel yet); complex Prod (a complex-multiply chain, npy_cmul FMA-contracted on
            // NumPy's win-amd64 build, not on .NET's — the documented multiply gap #12, which an order
            // fix cannot close). Empty reductions (axisSize == 0 / reducedShape.size == 0) stay on the
            // folded path — its seeded 0/1 identities are order-independent and already value-exact.
            var childProgram = program.ChildElementwiseProgram;
            var childType = childProgram.ResultType;
            bool exactKind = axisSize > 0 && reducedShape.size > 0
                             && (((reduce.Kind == NDExprReduceKind.Sum || reduce.Kind == NDExprReduceKind.Mean)
                                  && (childType == NPTypeCode.Single || childType == NPTypeCode.Double || childType == NPTypeCode.Complex))
                                 || (reduce.Kind == NDExprReduceKind.Prod
                                     && (childType == NPTypeCode.Single || childType == NPTypeCode.Double)));
            bool strictF = AreAllInputsStrictFContig(ops, inputShape);
            bool diverts = exactKind && !strictF;

            // The strict-F corner (plan lever 4 follow-up): NumPy reduces the F-contiguous child its own
            // np.sum(a*b, axis) materializes in MEMORY order, which the F-aware stream reproduces (see
            // TryStreamAxisReduce) — so when it streams, this case is NumPy-exact and joins the divert path
            // (child-dtype accumulator). When it cannot stream (a broadcast size-1 operand, …) the fold path
            // below runs exactly as before; the C materialize route is never used here, since a C copy would
            // reduce in the wrong order.
            NDArray fStreamed = exactKind && strictF
                ? TryStreamAxisReduce(childProgram, inputs, axis, reduce.Kind == NDExprReduceKind.Prod, reducedShape)
                : null;
            if (fStreamed is not null)
                diverts = true;

            // The dtype of the reduced accumulator (outAcc): the child dtype on the divert path
            // (NumPy accumulates a float sum at the INPUT precision — f32 stays f32, never the f64
            // accType the fold path widens to), else the folded path's accType.
            NPTypeCode redType = diverts ? childType : accType;
            NDArray outAcc;

            if (diverts)
            {
                // Plan P2 M3 — stream the same PINNED-pairwise / SLAB-sequential schedule over an
                // all-C-contiguous child without materializing it (DefaultEngine.Evaluate.Stream.cs);
                // element-for-element identical to the materialized reduce below. Null = not streamable
                // (strided / broadcast / mixed-order inputs), so fall through to the materialize path.
                outAcc = fStreamed ?? TryStreamAxisReduce(childProgram, inputs, axis,
                    reduce.Kind == NDExprReduceKind.Prod, reducedShape);
                if (outAcc is null)
                {
                    // Materialize the child once (fresh + C-contiguous); `using` releases it after the
                    // reduce — outAcc is a fresh array, never a view into it, so this is safe.
                    using var materialized = EvaluateCore(childProgram, inputs, null);
                    outAcc = reduce.Kind == NDExprReduceKind.Prod
                        ? SequentialAxisProd(materialized, axis, childType, reducedShape)   // np.multiply.reduce order
                        : ExactAxisSum(materialized, axis, childType, reducedShape);        // np.add.reduce (pairwise / SLAB)
                }
            }
            else
            {
                // Plan lever 3, axis form: Any / All / a count of a bool child stream through the child's SIMD kernel
                // and vectorized byte folds (exact by construction — OR / AND / a count are order-free). Null (nothing
                // allocated) for every other kind, layout or an empty reduction: the seeded axis fold below runs as
                // before. The stream result may be F-contiguous (an all-F walk); every step after this branch treats
                // outAcc as a dense block, exactly as for the F-aware Sum stream above.
                // Axis lever (perf review 2026-09-23): Min / Max reduce the buffer NumPy reduces with NumPy's exact
                // per-element schedule (DefaultEngine.Evaluate.MinMaxAxis.cs) — a bare leaf in place, an all-C / all-F
                // computed child streamed, any other float child materialized in NumPy's own layout. Null for every
                // other kind and whatever it declines (broadcast leaf, non-streamable integer child, …).
                outAcc = TryExactAxisMinMaxEval(program, inputs, axis, reduce.Kind, axisSize, reducedShape)
                         ?? TryStreamAxisBoolFold(program, inputs, axis, reduce.Kind, accType, reducedShape);
                if (outAcc is null)
                {
                    outAcc = NewArray(accType, reducedShape, false);
                    if (outAcc.size != 0)
                    {
                        // Seed the accumulator with the reduction identity (Mean accumulates a Sum).
                        var seedOp = reduce.Kind switch
                        {
                            NDExprReduceKind.Prod => ReductionOp.Prod,
                            NDExprReduceKind.Min => ReductionOp.Min,
                            NDExprReduceKind.Max => ReductionOp.Max,
                            // logical_or / logical_and: SeedReduceIdentity writes False / True per output slot
                            // (GetIdentity(Any) == false, GetIdentity(All) == true); the kernel folds OR / AND.
                            NDExprReduceKind.Any => ReductionOp.Any,
                            NDExprReduceKind.All => ReductionOp.All,
                            _ => ReductionOp.Sum, // Sum / Mean
                        };
                        ILKernelGenerator.SeedReduceIdentity(outAcc, seedOp);

                        if (axisSize != 0)
                        {
                            var kernel = program.AxisReduceKernel;

                            // op_axes: identity for every input; output maps reduce axis → -1 (stride 0).
                            var opAxes = new int[ops.Length + 1][];
                            for (int i = 0; i < ops.Length; i++)
                            {
                                var a = new int[ndim];
                                for (int d = 0; d < ndim; d++) a[d] = d;
                                opAxes[i] = a;
                            }
                            var outAxes = new int[ndim];
                            for (int d = 0, oc = 0; d < ndim; d++) outAxes[d] = (d == axis) ? -1 : oc++;
                            opAxes[ops.Length] = outAxes;

                            var operands = new NDArray[ops.Length + 1];
                            for (int i = 0; i < ops.Length; i++)
                            {
                                bool same = ops[i].ndim == ndim;
                                if (same)
                                    for (int d = 0; d < ndim; d++)
                                        if (ops[i].Shape.dimensions[d] != inputShape[d]) { same = false; break; }
                                operands[i] = same ? ops[i] : NDArray.broadcast_to(ops[i], inputShape);
                            }
                            operands[ops.Length] = outAcc;

                            var opFlags = new NDIterPerOpFlags[ops.Length + 1];
                            for (int i = 0; i < ops.Length; i++) opFlags[i] = NDIterPerOpFlags.READONLY;
                            opFlags[ops.Length] = NDIterPerOpFlags.READWRITE;

                            using var iter = NDIterRef.AdvancedNew(
                                operands.Length, operands,
                                NDIterGlobalFlags.REDUCE_OK | NDIterGlobalFlags.EXTERNAL_LOOP,
                                NPY_ORDER.NPY_KEEPORDER, NPY_CASTING.NPY_NO_CASTING,
                                opFlags, null, ndim, opAxes);

                            // Same aux layout as the flat kernel (slot 0 reserved, parameters after it).
                            byte* aux = null;
                            if (program.ParamCount > 0)
                            {
                                // stackalloc memory lives until the METHOD returns, so the block-scoped declaration is safe.
                                byte* buf = stackalloc byte[NDExprParamPlan.SlotBytes * (1 + program.ParamCount)];
                                program.PackParams(inputs, buf + NDExprParamPlan.ReduceParamOffset);
                                aux = buf;
                            }

                            iter.ForEach(kernel, aux);
                        }
                    }
                }
            }

            // Mean: divide by the reduced-axis count at the accumulator dtype (redType), matching
            // NumPy's _methods._mean — f32 divides in f32, complex through the Smith-form
            // reciprocal-multiply (component-wise division keeps the other part finite and diverges
            // on a NaN slice). Shared by both paths.
            if (reduce.Kind == NDExprReduceKind.Mean && outAcc.size != 0)
            {
                if (axisSize == 0)
                {
                    // np.mean of an empty slice is the sum 0 divided by the count 0: NaN (nan+nanj for complex), with a
                    // RuntimeWarning NumSharp has no channel for. The divide below skips a zero count, so the seed 0 was
                    // the answer. The slot dtypes are the fold's (Double, Complex, Decimal: an empty axis never takes the
                    // divert path), the ones the flat empty Mean writes.
                    int elementSize = redType.SizeOf();
                    byte* acc = (byte*)outAcc.Address + outAcc.Shape.offset * elementSize;
                    for (long i = 0, n = outAcc.size; i < n; i++)
                        WriteMeanOfEmpty(acc + i * elementSize, redType);
                }
                else if (redType == NPTypeCode.Complex)
                {
                    // np.mean divides the complex sum by the count through the COMPLEX true_divide
                    // loop, not component-wise — see ComplexDivideByCountLikeNumPy. outAcc is a fresh
                    // reduction result on every path above (C-contiguous, writeable), so the division
                    // runs through a typed pointer — the boxed GetAtIndex/SetAtIndex round trip it
                    // replaces cost ~5 ns per output (a 3×1M axis-0 complex mean spent ~5 ms there).
                    // Any other layout keeps the boxed loop, which honors every stride. (An F-contiguous
                    // accumulator — the F-aware stream's — is a dense block too; element order is irrelevant
                    // to an elementwise divide.)
                    if ((outAcc.Shape.IsContiguous || outAcc.Shape.IsFContiguous) && !outAcc.Shape.IsBroadcasted && outAcc.Shape.IsWriteable)
                    {
                        var p = (System.Numerics.Complex*)((byte*)outAcc.Address + outAcc.Shape.offset * sizeof(System.Numerics.Complex));
                        for (long i = 0, n = outAcc.size; i < n; i++)
                            p[i] = ComplexDivideByCountLikeNumPy(p[i], axisSize);
                    }
                    else
                    {
                        for (long i = 0; i < outAcc.size; i++)
                            outAcc.SetAtIndex(ComplexDivideByCountLikeNumPy((System.Numerics.Complex)outAcc.GetAtIndex(i), axisSize), i);
                    }
                }
                else
                {
                    ILKernelGenerator.MeanDivideByCount(outAcc, axisSize);
                }
            }

            // Cast accumulator dtype → result dtype (no-op when equal — the divert path already
            // reduces at the result precision; the fold path's f16/f32 mean accumulates in double
            // and narrows here).
            NDArray reduced = redType == resultType ? outAcc : Cast(outAcc, resultType, copy: true);

            if (reduce.Keepdims)
            {
                var kd = new long[ndim];
                for (int d = 0, rd = 0; d < ndim; d++) kd[d] = (d == axis) ? 1 : reduced.Shape.dimensions[rd++];
                reduced = RelabelOrReshape(reduced, new Shape(kd, copy: false));
            }

            // The out's shape and the cast to its dtype were validated before computing (the cast under the caller's
            // casting=), so the copy itself is unchecked, as NumPy's iterator writes it. Copying under a fixed
            // same_kind refused the float -> int write casting='unsafe' had just allowed.
            if (@out is not null) { UnmanagedStorage.Copyto(@out, reduced, NPY_CASTING.NPY_UNSAFE_CASTING); return @out; }
            return reduced;
        }

        /// <summary>
        /// np.mean's final <c>true_divide(sum, count)</c> runs NumPy's COMPLEX division loop (Smith's
        /// method with the real divisor: <c>rat = 0, scl = 1/n</c>), so <c>out_r = (re + im*0)*scl</c>
        /// and <c>out_i = (im - re*0)*scl</c> — a NaN or inf in EITHER part poisons BOTH
        /// (<c>nan*0 = nan</c>). System.Numerics' component-wise <c>z / n</c> keeps the other part
        /// finite and diverged from np.mean on every NaN-carrying complex slice (probed 2.4.2:
        /// <c>np.mean([nan+1j, 2+3j]) == nan+nanj</c>). Shared with the engine's np.mean
        /// (<see cref="ILKernelGenerator.MeanDivideByCount"/>), which divided component-wise too.
        /// </summary>
        /// <param name="z">The complex sum.</param>
        /// <param name="n">The count it is divided by (≥ 1).</param>
        /// <returns>NumPy's <c>z / (n+0j)</c>.</returns>
        internal static System.Numerics.Complex ComplexDivideByCountLikeNumPy(System.Numerics.Complex z, long n)
        {
            double scl = 1.0 / n;
            double re = z.Real, im = z.Imaginary;
            return new System.Numerics.Complex((re + im * 0.0) * scl, (im - re * 0.0) * scl);
        }

        /// <summary>
        /// NumPy-exact pairwise sum of <paramref name="n"/> CONTIGUOUS <paramref name="tc"/> elements at
        /// <paramref name="src"/> into the 16-byte accumulator at <paramref name="dst"/> (which the caller
        /// pre-zeroes). Reuses the SAME kernel np.add.reduce runs
        /// (<see cref="ILKernelGenerator.TryEmitPairwiseSumKernel"/>) through its PINNED route — a
        /// stride-0 output makes the kernel fold the whole input into the single slot
        /// (<c>*dst += fold(src, n, 1)</c>) — so the result is bit-identical to NumPy's <c>pairwise_sum</c>.
        /// Only float32 / float64 / complex128 have a pairwise kernel; the flat-reduce divert gates on
        /// exactly those, so a missing kernel here is a wiring bug, not a runtime input case. On a process
        /// without SIMD the kernel is the scalar port (<see cref="ILKernelGenerator.GetPairwiseSumKernel"/>),
        /// the same bits: this used to ask for the SIMD kernel alone and threw on every flat
        /// <c>np.evaluate</c> sum / mean / var there (found by the oracle's x64-scalar profile).
        /// </summary>
        /// <param name="src">Base of the contiguous source buffer (logical element 0).</param>
        /// <param name="n">Element count (must be &gt; 0).</param>
        /// <param name="tc">The element dtype (Single, Double or Complex).</param>
        /// <param name="dst">The pre-zeroed 16-byte accumulator slot the sum is written into.</param>
        /// <exception cref="NotSupportedException">No pairwise sum kernel exists for <paramref name="tc"/>.</exception>
        private static unsafe void PairwiseSumInto(byte* src, long n, NPTypeCode tc, byte* dst)
        {
            var kernel = ILKernelGenerator.GetPairwiseSumKernel(tc)
                ?? throw new NotSupportedException($"No pairwise sum kernel for {tc}.");
            // The pairwise kernel is an NDInnerLoopFunc over operands [in, out]: a stride-0 OUTPUT
            // selects its PINNED route, which reduces the whole `n`-element contiguous input into the
            // single (pre-zeroed) accumulator slot.
            void** dataptrs = stackalloc void*[2];
            long* strides = stackalloc long[2];
            dataptrs[0] = src;
            dataptrs[1] = dst;
            strides[0] = tc.SizeOf();   // contiguous input
            strides[1] = 0;             // stride 0 ⇒ reduce into dst
            kernel(dataptrs, strides, n, null);
        }

        /// <summary>
        /// NumPy-exact sequential product of <paramref name="n"/> contiguous elements into
        /// <paramref name="dst"/> — a plain scalar <c>acc *= x</c> chain, matching np.multiply.reduce
        /// exactly (a lane-interleaved fold would REORDER the non-associative float multiply and diverge).
        /// float32 / float64 only; complex Prod stays on the folded path (its npy_cmul FMA gap is
        /// documented as #12, not an order artifact this can fix).
        /// </summary>
        /// <param name="src">Base of the contiguous source buffer.</param>
        /// <param name="n">Element count (must be &gt; 0).</param>
        /// <param name="tc">The element dtype (Single or Double).</param>
        /// <param name="dst">The accumulator slot the product is written into.</param>
        /// <exception cref="NotSupportedException"><paramref name="tc"/> is not Single or Double.</exception>
        private static unsafe void SequentialProductInto(byte* src, long n, NPTypeCode tc, byte* dst)
        {
            switch (tc)
            {
                case NPTypeCode.Single:
                {
                    float* p = (float*)src;
                    float acc = 1f;
                    for (long i = 0; i < n; i++) acc *= p[i];
                    *(float*)dst = acc;
                    break;
                }
                case NPTypeCode.Double:
                {
                    double* p = (double*)src;
                    double acc = 1d;
                    for (long i = 0; i < n; i++) acc *= p[i];
                    *(double*)dst = acc;
                    break;
                }
                default:
                    throw new NotSupportedException($"Sequential product for {tc} is not diverted here.");
            }
        }

        /// <summary>
        /// Divide the mean accumulator in place by the element count at the RESULT dtype, matching
        /// NumPy's <c>_methods._mean</c>: float32 divides in float32 (the count cast to float32) and
        /// float64 in float64, and complex divides through the same Smith-form reciprocal-multiply np
        /// uses (<see cref="ComplexDivideByCountLikeNumPy"/>, which poisons BOTH components on a NaN part).
        /// </summary>
        /// <param name="acc">The accumulator slot holding the sum on entry, the mean on return.</param>
        /// <param name="tc">The accumulator dtype (Single, Double or Complex).</param>
        /// <param name="n">The element count the mean divides by.</param>
        /// <exception cref="NotSupportedException"><paramref name="tc"/> is not a diverted mean dtype.</exception>
        private static unsafe void DivideAccByCount(byte* acc, NPTypeCode tc, long n)
        {
            switch (tc)
            {
                case NPTypeCode.Single:
                    *(float*)acc /= (float)n;    // np.float32 / n → float32 (n cast to float32, as NumPy does)
                    break;
                case NPTypeCode.Double:
                    *(double*)acc /= (double)n;
                    break;
                case NPTypeCode.Complex:
                    *(System.Numerics.Complex*)acc =
                        ComplexDivideByCountLikeNumPy(*(System.Numerics.Complex*)acc, n);
                    break;
                default:
                    throw new NotSupportedException($"Mean divide for {tc} is not diverted here.");
            }
        }

        /// <summary>
        /// NumPy-exact axis <c>add.reduce</c> of a FRESH, C-contiguous <paramref name="child"/> along
        /// <paramref name="axis"/> (plan P2 M2), returning a fresh reduced array of dtype
        /// <paramref name="tc"/> and shape <paramref name="reducedShape"/>. A 1-D child (reduce-to-
        /// scalar) folds through the flat pairwise helper — which also covers Complex, dodging the
        /// engine's complex 1-D axis-reduce throw; a multi-D child delegates to the engine's own axis
        /// <see cref="DefaultEngine.ReduceAdd"/>, whose IL-emitted pairwise kernel is bit-for-bit
        /// identical to NumPy's <c>pairwise_sum</c> on a contiguous input (pairwise when the reduced
        /// axis is contiguous, sequential streaming when it is outer) and allocates a C-order result
        /// (C input → C output), so the bytes equal <c>np.add.reduce(materialized child, axis)</c>.
        /// Only Single / Double / Complex reach here (the M2 divert gate); <paramref name="tc"/> is
        /// passed as the loop dtype so the reduction accumulates at the child's precision (a float sum
        /// stays float, never the widened f64 accType the fold path uses).
        /// </summary>
        /// <param name="child">The freshly materialized, C-contiguous child expression result.</param>
        /// <param name="axis">The already-normalized reduction axis.</param>
        /// <param name="tc">The child (and reduced) dtype — Single, Double or Complex.</param>
        /// <param name="reducedShape">The output shape (input shape with <paramref name="axis"/> removed; scalar for a 1-D child).</param>
        /// <returns>A fresh reduced array; a writeable 0-d scalar for a 1-D child, else the engine's axis-reduce result.</returns>
        private unsafe NDArray ExactAxisSum(NDArray child, int axis, NPTypeCode tc, Shape reducedShape)
        {
            if (child.ndim == 1)
            {
                // Reduce-all over the only axis → a scalar; the flat pairwise fold IS np.add.reduce and
                // handles Complex (unlike the engine's 1-D complex axis path, which throws).
                byte* accSlot = stackalloc byte[NDExprParamPlan.SlotBytes];
                *(ulong*)accSlot = 0;
                *(ulong*)(accSlot + 8) = 0;
                byte* src = (byte*)child.Address + (long)child.Shape.offset * tc.SizeOf();
                PairwiseSumInto(src, child.size, tc, accSlot);
                var scalar = NewArray(tc, reducedShape, false);
                NDIterCasting.ConvertValue(accSlot,
                    (byte*)scalar.Address + (long)scalar.Shape.offset * tc.SizeOf(), tc, tc);
                return scalar;
            }

            // Multi-D: the engine's axis add.reduce over the C-contiguous child rides the same pairwise
            // kernel np.add.reduce runs — bit-exact on every layout — and returns a C-order result the
            // size of reducedShape. The explicit dtype keeps the accumulation at the child precision.
            return ReduceAdd(child, axis, keepdims: false, dtype: DType.From(tc), @out: null);
        }

        /// <summary>
        /// NumPy-exact axis <c>multiply.reduce</c> of a FRESH, C-contiguous <paramref name="child"/>
        /// along <paramref name="axis"/> (plan P2 M2). NumPy's product reduction is never pairwise —
        /// it accumulates in increasing axis-coordinate order — so this is a plain sequential fold in
        /// that order, which the child's C-contiguous layout makes a straight memory walk:
        /// <list type="bullet">
        ///   <item>innermost axis (<c>inner == 1</c>): each output is the sequential product of one
        ///         contiguous <c>axisSize</c>-stripe.</item>
        ///   <item>outer axis (<c>inner &gt; 1</c>): SLAB — seed the output run to 1, then stream
        ///         <c>out[o·inner+i] *= child[(o·axisSize+j)·inner+i]</c> over increasing j, exactly
        ///         NumPy's outer-axis reduce loop.</item>
        /// </list>
        /// Both are bit-identical to <c>np.multiply.reduce(child, axis)</c>. Only Single / Double reach
        /// here — complex Prod stays folded (npy_cmul FMA gap #12, not an order artifact this can fix).
        /// </summary>
        /// <param name="child">The freshly materialized, C-contiguous child expression result.</param>
        /// <param name="axis">The already-normalized reduction axis.</param>
        /// <param name="tc">The child (and reduced) dtype — Single or Double.</param>
        /// <param name="reducedShape">The output shape (input shape with <paramref name="axis"/> removed).</param>
        /// <returns>A fresh C-contiguous reduced array holding the sequential products.</returns>
        /// <exception cref="NotSupportedException"><paramref name="tc"/> is not Single or Double.</exception>
        private unsafe NDArray SequentialAxisProd(NDArray child, int axis, NPTypeCode tc, Shape reducedShape)
        {
            var dims = child.Shape.dimensions;
            int nd = dims.Length;
            long axisSize = dims[axis];
            long inner = 1; for (int d = axis + 1; d < nd; d++) inner *= dims[d];
            long outer = 1; for (int d = 0; d < axis; d++) outer *= dims[d];

            var result = NewArray(tc, reducedShape, false); // C-contiguous, outer*inner elements
            byte* srcB = (byte*)child.Address + (long)child.Shape.offset * tc.SizeOf();
            byte* dstB = (byte*)result.Address + (long)result.Shape.offset * tc.SizeOf();

            switch (tc)
            {
                case NPTypeCode.Single:
                {
                    float* src = (float*)srcB;
                    float* dst = (float*)dstB;
                    if (inner == 1)
                    {
                        for (long o = 0; o < outer; o++)
                        {
                            float acc = 1f;
                            long baseIdx = o * axisSize;
                            for (long j = 0; j < axisSize; j++) acc *= src[baseIdx + j];
                            dst[o] = acc;
                        }
                    }
                    else
                    {
                        long outCount = outer * inner;
                        for (long k = 0; k < outCount; k++) dst[k] = 1f;
                        for (long o = 0; o < outer; o++)
                            for (long j = 0; j < axisSize; j++)
                            {
                                long b = (o * axisSize + j) * inner;
                                long ob = o * inner;
                                for (long i = 0; i < inner; i++) dst[ob + i] *= src[b + i];
                            }
                    }
                    break;
                }
                case NPTypeCode.Double:
                {
                    double* src = (double*)srcB;
                    double* dst = (double*)dstB;
                    if (inner == 1)
                    {
                        for (long o = 0; o < outer; o++)
                        {
                            double acc = 1d;
                            long baseIdx = o * axisSize;
                            for (long j = 0; j < axisSize; j++) acc *= src[baseIdx + j];
                            dst[o] = acc;
                        }
                    }
                    else
                    {
                        long outCount = outer * inner;
                        for (long k = 0; k < outCount; k++) dst[k] = 1d;
                        for (long o = 0; o < outer; o++)
                            for (long j = 0; j < axisSize; j++)
                            {
                                long b = (o * axisSize + j) * inner;
                                long ob = o * inner;
                                for (long i = 0; i < inner; i++) dst[ob + i] *= src[b + i];
                            }
                    }
                    break;
                }
                default:
                    throw new NotSupportedException($"Sequential axis product for {tc} is not diverted here.");
            }

            return result;
        }

        private static unsafe void WriteOne(byte* slot, NPTypeCode accType)
        {
            switch (accType)
            {
                case NPTypeCode.Int64: *(long*)slot = 1; break;
                case NPTypeCode.UInt64: *(ulong*)slot = 1; break;
                case NPTypeCode.Double: *(double*)slot = 1.0; break;
                case NPTypeCode.Decimal: *(decimal*)slot = 1m; break;
                case NPTypeCode.Complex: *(System.Numerics.Complex*)slot = System.Numerics.Complex.One; break;
                default:
                    throw new NotSupportedException($"prod accumulator {accType} — typing bug.");
            }
        }

        private static unsafe void WriteMeanOfEmpty(byte* slot, NPTypeCode accType)
        {
            switch (accType)
            {
                case NPTypeCode.Double: *(double*)slot = double.NaN; break;
                case NPTypeCode.Decimal: *(decimal*)slot = 0m; break; // decimal has no NaN
                case NPTypeCode.Complex: *(System.Numerics.Complex*)slot = new System.Numerics.Complex(double.NaN, double.NaN); break;
                default:
                    throw new NotSupportedException($"mean accumulator {accType} — typing bug.");
            }
        }

        private static unsafe void WriteMinMaxIdentity(byte* slot, NPTypeCode accType, bool isMin)
        {
            switch (accType)
            {
                case NPTypeCode.Boolean: *slot = isMin ? (byte)1 : (byte)0; break;
                case NPTypeCode.Byte: *slot = isMin ? byte.MaxValue : byte.MinValue; break;
                case NPTypeCode.SByte: *(sbyte*)slot = isMin ? sbyte.MaxValue : sbyte.MinValue; break;
                case NPTypeCode.Int16: *(short*)slot = isMin ? short.MaxValue : short.MinValue; break;
                case NPTypeCode.UInt16: *(ushort*)slot = isMin ? ushort.MaxValue : ushort.MinValue; break;
                case NPTypeCode.Char: *(char*)slot = isMin ? char.MaxValue : char.MinValue; break;
                case NPTypeCode.Int32: *(int*)slot = isMin ? int.MaxValue : int.MinValue; break;
                case NPTypeCode.UInt32: *(uint*)slot = isMin ? uint.MaxValue : uint.MinValue; break;
                case NPTypeCode.Int64: *(long*)slot = isMin ? long.MaxValue : long.MinValue; break;
                case NPTypeCode.UInt64: *(ulong*)slot = isMin ? ulong.MaxValue : ulong.MinValue; break;
                case NPTypeCode.Half: *(Half*)slot = isMin ? Half.PositiveInfinity : Half.NegativeInfinity; break;
                case NPTypeCode.Single: *(float*)slot = isMin ? float.PositiveInfinity : float.NegativeInfinity; break;
                case NPTypeCode.Double: *(double*)slot = isMin ? double.PositiveInfinity : double.NegativeInfinity; break;
                case NPTypeCode.Decimal: *(decimal*)slot = isMin ? decimal.MaxValue : decimal.MinValue; break;
                case NPTypeCode.Complex:
                    // (±inf, ±inf) is the identity under the lexicographic (real, imag) order the
                    // complex clamp folds with — mirrors ILKernelGenerator.SeedReduceIdentity.
                    *(System.Numerics.Complex*)slot = isMin
                        ? new System.Numerics.Complex(double.PositiveInfinity, double.PositiveInfinity)
                        : new System.Numerics.Complex(double.NegativeInfinity, double.NegativeInfinity);
                    break;
                default:
                    throw new NotSupportedException($"min/max accumulator {accType} — typing bug.");
            }
        }
    }
}
