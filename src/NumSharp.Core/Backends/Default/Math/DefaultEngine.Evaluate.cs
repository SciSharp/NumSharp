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
    ///   • a root ReduceNode (NDExpr.Sum/Prod/Min/Max/Mean/...) is NumPy's
    ///     function over the tree's values: streamed in the function's own
    ///     schedule when the operands allow (sum(a*b) never writes a*b), the
    ///     function itself otherwise (DefaultEngine.Evaluate.Reduce.cs).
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
    /// The values, dtypes and layouts are NumPy's; what is by design NumSharp's own
    /// is the keywords' meaning where np.evaluate has no NumPy counterpart
    /// (dtype= casts the result, casting= also governs a reduction's out=).
    /// </summary>
    public partial class DefaultEngine
    {
        // Per-arity flag arrays for the evaluate iterator configs — allocated
        // once per input count (Wave 2.2 discipline: no per-call new[] for
        // call-invariant data).
        private static readonly ConcurrentDictionary<int, NDIterPerOpFlags[]> s_evalElementwiseFlags = new();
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
            if (program.Average is not null)
                return EvaluateWeightedAverage(program, inputs, @out, options);

            // Any other root reduction: streamed, or NumPy's function over the reduced operand (DefaultEngine.Evaluate.Reduce.cs).
            if (program.Reduce is not null)
                return EvaluateReduce(program, inputs, @out, options);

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
        /// Gives a STREAMED reduction's result the shape and strides NumPy's reduction allocates: along an axis the operands'
        /// K order (<see cref="NumPyReduceLayout"/>), the kept axis at its memory position under <paramref name="keepdims"/>;
        /// for a flat reduction 0-d, or <c>(1,)*ndim</c>.
        /// </summary>
        /// <param name="streamed">The stream's own fresh result, without the reduced axes. Relabelled in place, so it stays the
        ///     owner of its buffer, as NumPy's result is.</param>
        /// <param name="ops">The streamed operands (non-empty, of one shape).</param>
        /// <param name="axis">The normalized reduced axis, or null for a flat reduction.</param>
        /// <param name="keepdims">Whether the reduced axes stay with extent 1.</param>
        /// <returns><paramref name="streamed"/>.</returns>
        /// <remarks>
        /// Nothing moves: a stream writes its outputs in the memory order it walks (C, or F for operands in F order), and that
        /// order is the operands' K order, so NumPy's strides name the same elements. Only a stream's result qualifies; np.sum
        /// and its siblings lay their own results out.
        /// </remarks>
        private static NDArray InReductionLayout(NDArray streamed, NDArray[] ops, int? axis, bool keepdims)
        {
            Shape want;
            if (axis is int reduced)
                want = NumPyReduceLayout(ops, reduced, keepdims);
            else if (keepdims)
            {
                var ones = new long[ops[0].ndim];
                Array.Fill(ones, 1);
                want = new Shape(ones, copy: false);
            }
            else
                want = Shape.NewScalar();
            streamed.Storage.SetShapeUnsafe(want);
            return streamed;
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

        // =====================================================================================
        // Plan P2 M4c-average — weighted np.average over TWO sub-trees.
        //
        // np.average(v, weights=w, axis) is a NumPy FUNCTION, not a formula over a broadcast: weights of the values' shape
        // stand as they are, weights of another shape must be the reduced axis's and are laid along it
        // (_weights_are_valid), and without an axis NumPy refuses them. So the statement needs each sub-tree's OWN shape:
        //   • both sub-trees of one shape over operands np.sum's schedule can stream → the two sums, NumPy's
        //     np.multiply(v, w, dtype=rt).sum(axis) and w.sum(axis, dtype=rt), run without a temporary
        //     (TryStreamWeightedAverage), then divide;
        //   • anything else → the engine's np.average (DefaultEngine.Average, NumPy's function statement by statement) over
        //     the two operands as NumPy holds them (StatementOperand): its shape rules, errors, float16 and decimal.
        // Before 2026-12-22 the second case materialized both sub-trees over ALL leaves, multiplied them and broadcast the
        // weights to the product, so one-dimensional weights met the LAST axis whatever axis was asked: another number for a
        // square array, a broadcast error for a (3, 4) one, and an answer where NumPy asks for an axis.
        //
        // Both sums run at ONE result dtype (an int·int average is float64 arithmetic, never a wrapping product), and a zero
        // total weight raises NumPy's ZeroDivisionError before anything is divided; a NaN weight is not zero and gives NaN.
        // =====================================================================================
        /// <summary>
        ///     The weighted average's route (see the block above): NumPy's <c>np.average(values, axis, weights,
        ///     keepdims=...)</c> over the two sub-trees, streamed when they have one shape and one memory order, otherwise
        ///     through this engine's <see cref="Average"/>.
        /// </summary>
        /// <param name="program">The weighted-average program (its <c>Average</c> carries the axis and keepdims).</param>
        /// <param name="inputs">The call's operand arrays (both sub-trees read from this one list).</param>
        /// <param name="out">Optional destination: 0-d (or <c>(1,)*ndim</c> under keepdims) for a flat average, the reduced
        ///     shape for an axis one; null allocates a fresh result.</param>
        /// <param name="options">The call's options; only <see cref="NDEvaluateOptions.Casting"/> is read.</param>
        /// <returns>The average in the layout NumPy's division allocates, writeable and owned by the caller (0-d for a flat
        ///     average), or <paramref name="out"/> itself when supplied.</returns>
        /// <exception cref="ValueError">An out of the wrong shape (the reduction texts naming <c>average</c>: np.average
        ///     itself has no out=), or weights that are not of the reduced axis's length (<c>Shape of weights must be
        ///     consistent with shape of a along specified axis.</c>).</exception>
        /// <exception cref="UFuncOutputCastingError">An out of a dtype the casting rule refuses.</exception>
        /// <exception cref="TypeError">Weights of another shape without an axis (<c>Axis must be specified when shapes of a
        ///     and weights differ.</c>).</exception>
        /// <exception cref="IncorrectShapeException">A sub-tree's own operands do not broadcast, or an axis average's out does
        ///     not broadcast with the reduction.</exception>
        /// <exception cref="AxisError">The axis is out of range for the VALUES' rank.</exception>
        /// <exception cref="ZeroDivisionError">A total weight is exactly zero (<c>Weights sum to zero, can't be
        ///     normalized</c>), an empty average's included.</exception>
        /// <exception cref="OverflowException">A decimal product or sum leaves decimal's range.</exception>
        private NDArray EvaluateWeightedAverage(NDExprProgram program, NDArray[] inputs, NDArray @out, in NDEvaluateOptions options = default)
        {
            var avg = program.Average;

            // The out checks come first, before any work, in every reduce route's order: the cast rule, then the shape - over
            // the VALUES' own shape, which is the shape np.average reduces (the weights only ever stand along its axis).
            if (@out is not null)
            {
                ValidateOutCast(program.ResultType, @out.typecode, "evaluate", options.Casting);
                long[] valueDims = StatementOperandDims(program.AvgValues, inputs);
                if (avg.Axis is int outAxis)
                    ValidateAxisReduceOut(@out, valueDims, outAxis, avg.Keepdims, null);
                else
                    ValidateFlatReduceOut(@out, valueDims, avg.Keepdims, "average");
            }

            NDArray result = StreamedWeightedAverage(program, inputs, avg);
            if (result is null)
            {
                NDArray values1 = null, values2 = null, weights1 = null, weights2 = null;
                try
                {
                    // Values, then weights, then the function: the order in which NumPy's sequence raises.
                    NDArray values = StatementOperand(program.AvgValues, inputs, out values1, out values2);
                    NDArray weights = StatementOperand(program.AvgWeights, inputs, out weights1, out weights2);
                    result = Average(values, avg.Axis is int axis ? new[] { axis } : null, weights, returned: false, avg.Keepdims).avg;
                }
                finally
                {
                    // A view before the buffer it views; the average is a fresh array, never one of its operands.
                    values1?.Dispose();
                    values2?.Dispose();
                    weights1?.Dispose();
                    weights2?.Dispose();
                }
            }

            if (@out is null)
                return AsOwnWriteableResult(result);

            try
            {
                // The cast was validated under the caller's casting= up front: the copy itself is unchecked.
                UnmanagedStorage.Copyto(@out, result, NPY_CASTING.NPY_UNSAFE_CASTING);
            }
            finally
            {
                result.Dispose();
            }
            return @out;
        }

        /// <summary>
        ///     The weighted average computed from its two STREAMED sums (<see cref="TryStreamWeightedAverage"/>), as np.average's
        ///     last statements: <c>np.multiply(a, wgt).sum(axis, keepdims) / wgt.sum(axis, keepdims)</c> after the check for a
        ///     zero total.
        /// </summary>
        /// <param name="program">The weighted-average program.</param>
        /// <param name="inputs">The call's operand arrays.</param>
        /// <param name="avg">The bound average node (its axis / keepdims).</param>
        /// <returns>The average, a fresh array laid out as NumPy's division allocates it, or null when the operands do not stream
        ///     (the caller then runs np.average's statement).</returns>
        /// <exception cref="AxisError">The axis is out of range for the values' rank.</exception>
        /// <exception cref="ZeroDivisionError">A total weight is exactly zero.</exception>
        /// <remarks>Both sums get their reduction's shape before the division, keepdims included, because the division chooses its
        ///     own layout: over (5, 1) sums it is C-ordered whatever order the operands had, which laying the quotient out as a
        ///     sum missed.</remarks>
        private NDArray StreamedWeightedAverage(NDExprProgram program, NDArray[] inputs, WeightedAverageNode avg)
        {
            if (!TryStreamWeightedAverage(program, inputs, avg, program.ResultType, out var num, out var den, out int? axis))
                return null;

            try
            {
                // NumPy raises BEFORE dividing when any (per-slab) total weight is exactly zero.
                if (AverageDenominatorHasZero(den, program.ResultType))
                    throw new ZeroDivisionError("Weights sum to zero, can't be normalized");
                var ops = program.IteratorOperands(inputs);
                InReductionLayout(num, ops, axis, avg.Keepdims);
                InReductionLayout(den, ops, axis, avg.Keepdims);
                return num / den;                      // rt/rt → rt (complex divide is bit-exact)
            }
            finally
            {
                num.Dispose();
                den.Dispose();
            }
        }

        /// <summary>Do two shapes have identical dimensions (so nothing has to broadcast)?</summary>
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

        // ---- shared stat helpers -----------------------------------------------------------------

        /// <summary>Wrap a 16-byte accumulator slot of dtype <paramref name="fromT"/> into a fresh 0-d array cast to <paramref name="toT"/>.</summary>
        private unsafe NDArray ScalarFromSlot(byte* slot, NPTypeCode fromT, NPTypeCode toT)
        {
            var r = NewArray(toT, Shape.NewScalar(), false);
            NDIterCasting.ConvertValue(slot, (byte*)r.Address + (long)r.Shape.offset * toT.SizeOf(), fromT, toT);
            return r;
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
        /// <remarks>
        /// When both parts are NaN each keeps its OWN (NumPy 2.5.4: the mean of <c>nan1 + nan2 j</c> is <c>nan1 + nan2 j</c>),
        /// written out because the plain <c>re + im * 0.0</c> leaves the choice to RyuJIT, which may swap an addition's
        /// operands: np.mean of one array answered with another NaN once the method was compiled at tier 1.
        /// </remarks>
        internal static System.Numerics.Complex ComplexDivideByCountLikeNumPy(System.Numerics.Complex z, long n)
        {
            double scl = 1.0 / n;
            double re = z.Real, im = z.Imaginary;
            double outRe = double.IsNaN(re) ? re : re + im * 0.0;
            double outIm = double.IsNaN(im) ? im : im - re * 0.0;
            return new System.Numerics.Complex(outRe * scl, outIm * scl);
        }

        /// <summary>
        /// NumPy-exact pairwise sum of <paramref name="n"/> CONTIGUOUS <paramref name="tc"/> elements at
        /// <paramref name="src"/> into the 16-byte accumulator at <paramref name="dst"/> (which the caller
        /// pre-zeroes). Reuses the SAME kernel np.add.reduce runs
        /// (<see cref="ILKernelGenerator.TryEmitPairwiseSumKernel"/>) through its PINNED route — a
        /// stride-0 output makes the kernel fold the whole input into the single slot
        /// (<c>*dst += fold(src, n, 1)</c>) — so the result is bit-identical to NumPy's <c>pairwise_sum</c>.
        /// Only float32 / float64 / complex128 have a pairwise kernel; the flat-reduce divert gates on
        /// exactly those, so a missing kernel here is a wiring bug, not a runtime input case.
        /// </summary>
        /// <param name="src">Base of the contiguous source buffer (logical element 0).</param>
        /// <param name="n">Element count (must be &gt; 0).</param>
        /// <param name="tc">The element dtype (Single, Double or Complex).</param>
        /// <param name="dst">The pre-zeroed 16-byte accumulator slot the sum is written into.</param>
        /// <exception cref="NotSupportedException">No pairwise sum kernel exists for <paramref name="tc"/>.</exception>
        private static unsafe void PairwiseSumInto(byte* src, long n, NPTypeCode tc, byte* dst)
        {
            var kernel = ILKernelGenerator.TryEmitPairwiseSumKernel(tc)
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

    }
}
