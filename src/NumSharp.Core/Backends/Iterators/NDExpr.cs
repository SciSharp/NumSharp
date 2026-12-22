using System;
using System.Collections.Generic;
using System.Globalization;
using System.Reflection.Emit;
using System.Text;
using NumSharp.Backends.Kernels;

// =============================================================================
// NDExpr.cs — Expression DSL (Tier 3C of the custom-op API)
// =============================================================================
//
// A small algebraic AST over NDIter operands. Compiles to an
// NDInnerLoopFunc by emitting (scalarBody, vectorBody) pairs that
// DirectILKernelGenerator.FusedLoop puts into one loop per memory pattern; a large
// tree becomes several such kernels that run block by block (NDExpr.Blocks.cs).
//
// TYPE DISCIPLINE — TWO MODES
// ---------------------------
// Legacy mode (Compile): all intermediate computation happens in the output
// dtype. Input loads auto-promote to output dtype; constants are pushed as
// output dtype. Simple, but does NOT match NumPy for mixed-dtype trees
// (NumPy computes each ufunc node at its own result_type — int32*int32
// wraps in int32 even when the final result is float64).
//
// NumPy mode (CompileNumPy, used by np.evaluate): a typing pass resolves
// every node to its NumPy 2.x result_type (NEP50, incl. weak python-scalar
// semantics for constants); emission computes each node at its resolved
// dtype and converts at node edges. See NDExpr.Typing.cs.
//
// For fine-grained type control, use ExecuteElementWise directly (Tier 3B).
//
// SIMD
// ----
// The vector path is enabled iff every input type equals the output type
// (in NumPy mode: the whole tree resolves homogeneous) AND every node's op
// supports SIMD (NDExpr.Vector.cs has the plans for trees of several dtypes).
// Otherwise the compiled kernel carries a scalar-only body.
//
// =============================================================================

namespace NumSharp.Backends.Iteration
{
    /// <summary>
    /// Abstract expression node. Subclasses describe computations over
    /// NDIter operands; Compile() produces an NDInnerLoopFunc.
    /// </summary>
    public abstract partial class NDExpr
    {
        // ----- Contract (internal API used by the compiler) -----

        /// <summary>
        /// Emit scalar code. On exit, the evaluation stack must have exactly
        /// one value of dtype <c>ctx.OutputType</c>.
        /// </summary>
        public abstract void EmitScalar(ILGenerator il, NDExprCompileContext ctx);

        /// <summary>
        /// Emit vector code. On exit, the evaluation stack must have exactly
        /// one <c>Vector{W}&lt;T&gt;</c> of element type <c>ctx.OutputType</c>.
        /// Called only when <see cref="SupportsSimd"/> is true and all input
        /// types equal the output type.
        /// </summary>
        public abstract void EmitVector(ILGenerator il, NDExprCompileContext ctx);

        /// <summary>
        /// True if this node and its entire sub-tree have a SIMD emit path. Structural and
        /// type-independent — prefer <see cref="SupportsSimdAt"/> for the compile decision, since
        /// some ops only vectorize at certain element types/runtimes.
        /// </summary>
        public bool SupportsSimd => EveryNode(static node => node.HasSimd);

        /// <summary>
        /// Whether this node and its sub-tree have a SIMD emit path WHEN every operand and the
        /// output share element type <paramref name="t"/> (the compiler only vectorizes a tree when
        /// all its types are equal — see <see cref="Compile"/>). Defaults to the structural
        /// <see cref="SupportsSimd"/>; nodes whose SIMD-ability is type- or runtime-dependent
        /// override this. The key case: rounding ops (Floor/Ceil/Round/Truncate) bind a per-type
        /// <c>Vector{N}</c> BCL method that exists only for float/double on a capable runtime, so
        /// vectorizing them at an integer type (or on a runtime without the method) would hit the
        /// emitter's "Could not find ..." throw — this gate routes those to scalar instead.
        /// </summary>
        /// <param name="t">The one element type of every operand and the output.</param>
        /// <returns>False when any node of the tree has to run element by element.</returns>
        public bool SupportsSimdAt(NPTypeCode t) => EveryNode(node => node.HasSimdAt(t));

        /// <summary>Whether this node itself, whatever its operands are, has a SIMD emit path at some element type: one node's
        /// part of <see cref="SupportsSimd"/>.</summary>
        internal abstract bool HasSimd { get; }

        /// <summary>Whether this node itself has a SIMD emit path at one element type: one node's part of
        /// <see cref="SupportsSimdAt"/>, to override where the type or the runtime decides.</summary>
        /// <param name="t">The element type.</param>
        /// <returns>False when the node has to run element by element at that type.</returns>
        internal virtual bool HasSimdAt(NPTypeCode t) => HasSimd;

        /// <summary>
        /// Stable structural signature. Used to derive a cache key when the
        /// user doesn't supply one.
        /// </summary>
        /// <param name="sb">Receives the text.</param>
        /// <remarks>
        /// A node that several others read is written once and only named after that. So the text grows with the nodes, not with
        /// the paths to them, and two trees whose kernels compute differently (one delegate call per element that two nodes
        /// read, or two calls) have two texts.
        /// </remarks>
        public void AppendSignature(StringBuilder sb) => new NDExprSignature(sb).Write(this);

        /// <summary>One node's part of <see cref="AppendSignature"/>: what it is, then its operands.</summary>
        /// <param name="sb">Receives the text.</param>
        /// <param name="nodes">Writes the operands. Never write one any other way: it is what keeps a shared one from being
        /// written again.</param>
        internal abstract void WriteNode(StringBuilder sb, NDExprSignature nodes);

        // ----- Compilation -----

        /// <summary>
        /// Compile the tree to an inner loop that computes every node at ONE dtype, the output's: the raw contract of the
        /// custom-op API. np.evaluate's kernels type every node as NumPy does (<see cref="CompileNumPy(NPTypeCode[], out NPTypeCode, string)"/>).
        /// </summary>
        /// <param name="inputTypes">The dtype behind each <see cref="Input"/> leaf; each is converted as it is loaded.</param>
        /// <param name="outputType">The dtype of the output and of every node.</param>
        /// <param name="cacheKey">The kernel's cache key, or null to derive one from the tree. Two trees must not share a key: the
        /// second gets the first one's kernel.</param>
        /// <returns>The compiled (cached) inner loop over the inputs and then the output.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="inputTypes"/> is null.</exception>
        /// <exception cref="ArgumentException"><paramref name="inputTypes"/> is empty.</exception>
        /// <exception cref="InvalidOperationException">The tree reads an input past the list.</exception>
        public NDInnerLoopFunc Compile(
            NPTypeCode[] inputTypes, NPTypeCode outputType, string? cacheKey)
        {
            if (inputTypes is null) throw new ArgumentNullException(nameof(inputTypes));
            try
            {
                return ExpandAndCompile();
            }
            catch (InsufficientExecutionStackException)
            {
                return NDExprStack.OnLargeStack(ExpandAndCompile);
            }

            NDInnerLoopFunc ExpandAndCompile()
            {
                // The objects a tree calls get their numbers by binding, and the loop brings them itself.
                var context = new NDExprBindContext();
                var tree = Holds(NDExprContent.Callee) && !Holds(NDExprContent.Array) ? BindArrays(context) : this;
                var loop = (Holds(NDExprContent.Select) ? SelectNode.Expand(tree, null) : tree).CompileAt(inputTypes, outputType, cacheKey, divide: true);
                return NDExprCalleeLoop.Over(loop, context.Callees);
            }
        }

        /// <summary><see cref="Compile(NPTypeCode[], NPTypeCode, string)"/> of the whole tree or of a part of it.</summary>
        /// <param name="inputTypes">The dtype behind each <see cref="Input"/> leaf.</param>
        /// <param name="outputType">The dtype of the output and of every node.</param>
        /// <param name="cacheKey">The kernel's cache key, or null to derive one.</param>
        /// <param name="divide">Whether a tree too large for one kernel becomes several (<see cref="NDExprParts"/>); false for
        /// the parts themselves.</param>
        /// <returns>The compiled (cached) inner loop.</returns>
        /// <exception cref="ArgumentException"><paramref name="inputTypes"/> is empty.</exception>
        /// <exception cref="InvalidOperationException">The tree reads an input past the list.</exception>
        /// <exception cref="InsufficientExecutionStackException">The tree is too deep for this thread
        /// (<see cref="NDExprStack"/>).</exception>
        private NDInnerLoopFunc CompileAt(NPTypeCode[] inputTypes, NPTypeCode outputType, string? cacheKey, bool divide)
        {
            string key = cacheKey ?? DeriveCacheKey(inputTypes, outputType);

            // Type-aware: a tree only vectorizes when every operand and the output share a type
            // (AllEqual), so SupportsSimdAt is evaluated at that single shared type. This catches
            // ops that vectorize only at certain element types/runtimes (e.g. rounding ops, which
            // have no Vector{N} method for integers or on pre-.NET-9 runtimes). float16 has vector
            // bodies for arithmetic only, which SupportsSimdAt does not know.
            bool wantSimd = AllEqual(inputTypes, outputType) && outputType != NPTypeCode.Half && SupportsSimdAt(outputType);

            var types = new Dictionary<NDExpr, NPTypeCode>(ReferenceEqualityComparer.Instance);
            int work = 0;
            (this as InputNode)?.ThrowIfPast(inputTypes.Length);
            foreach (var node in NDExprSharedNodes.OperandsFirst(this, out _))
            {
                types[node] = outputType;
                for (int i = 0; i < node.OperandCount; i++)
                {
                    var operand = node.OperandAt(i);
                    (operand as InputNode)?.ThrowIfPast(inputTypes.Length);
                    types[operand] = outputType;
                }

                work += wantSimd ? node.VectorWork(types) : 1;
            }

            if (divide && NDExprParts.TryCompile(this, inputTypes, null, types, wantSimd, work,
                    (part, partTypes, _) => part.CompileAt(partTypes, outputType, null, divide: false)) is { } loop)
                return DirectILKernelGenerator.CachedInnerLoop(key, loop);

            // The nodes that several others read, each kept in a local once computed (NDExpr.SharedNodes.cs); null for the
            // usual tree, which has none. The two bodies hold different types, so each has its own locals.
            var shared = NDExprSharedNodes.Of(this);
            var scalarShared = NDExprSharedLocals.For(shared);
            var vectorShared = wantSimd ? NDExprSharedLocals.For(shared) : null;
            var callees = Holds(NDExprContent.Callee) ? NDExprCalleeLocals.Of(types.Keys) : null;

            DirectILKernelGenerator.FusedBody scalarBody = (il, operand) =>
            {
                scalarShared?.BeginBody(il);
                new NDExprCompileContext(inputTypes, outputType, Array.Empty<LocalBuilder>(), vectorMode: false)
                    { Shared = scalarShared, Operand = operand, Callees = callees }.EmitScalar(il, this);
            };
            // A bool operand rides the byte lanes (Vector{N}<bool> is not a type), as in a NumPy-typed tree of bools.
            DirectILKernelGenerator.FusedBody vectorBody = (il, operand) =>
            {
                vectorShared?.BeginBody(il);
                new NDExprCompileContext(inputTypes, outputType, Array.Empty<LocalBuilder>(), vectorMode: true)
                    { Shared = vectorShared, Operand = operand }.EmitVector(il, this);
            };

            var operandTypes = new NPTypeCode[inputTypes.Length + 1];
            Array.Copy(inputTypes, operandTypes, inputTypes.Length);
            operandTypes[inputTypes.Length] = outputType;
            return DirectILKernelGenerator.CompileFusedInnerLoop(new DirectILKernelGenerator.FusedLoopSource
            {
                OperandTypes = operandTypes,
                ReadOnce = NDExprParamPlan.Create(inputTypes, null).ReadOnce(this, types.Keys),
                Lane = outputType,
                ScalarBody = scalarBody,
                VectorBody = wantSimd ? vectorBody : null,
                Prologue = callees is null ? null : callees.EmitPrologue,
                Operations = work,
                Key = key,
            });
        }

        private protected string DeriveCacheKey(NPTypeCode[] inputTypes, NPTypeCode outputType)
        {
            var sb = new StringBuilder("NDExpr:");
            AppendSignature(sb);
            sb.Append(":in=");
            for (int i = 0; i < inputTypes.Length; i++)
            {
                if (i > 0) sb.Append(',');
                sb.Append(inputTypes[i]);
            }
            sb.Append(":out=").Append(outputType);
            return sb.ToString();
        }

        private static bool AllEqual(NPTypeCode[] inputs, NPTypeCode output)
        {
            foreach (var t in inputs) if (t != output) return false;
            return true;
        }

        /// <summary>
        /// A sub-32-bit integer result lives on the IL stack as an int32 that the arithmetic did
        /// NOT wrap (byte 200 + 100 is 300 there; a ROOT node is truncated for free by its stind.i1
        /// store). A PARENT node converts the intermediate to a wider dtype, so the wrap must
        /// happen at the node or <c>sqrt(add(u8, u8))</c> reads 300 where NumPy reads 44 — the
        /// uint8/int8/int16 cells of the evaluate oracle tier. One conv.* opcode; no-op elsewhere.
        /// </summary>
        internal static void EmitNormalizeNarrowInt(ILGenerator il, NPTypeCode t)
        {
            switch (t)
            {
                case NPTypeCode.Byte: il.Emit(OpCodes.Conv_U1); break;
                case NPTypeCode.SByte: il.Emit(OpCodes.Conv_I1); break;
                case NPTypeCode.Int16: il.Emit(OpCodes.Conv_I2); break;
                case NPTypeCode.UInt16:
                case NPTypeCode.Char: il.Emit(OpCodes.Conv_U2); break;
            }
        }

        // ===================================================================
        // Leaf factories
        // ===================================================================

        /// <summary>
        /// The operand at a position of the list an evaluation is given, for an expression that is written once and evaluated over
        /// other arrays each time: <c>np.evaluate(expr, operands)</c>, a <see cref="Compile(NPTypeCode[])"/>d handle, an iterator.
        /// </summary>
        /// <param name="index">The 0-based position.</param>
        /// <returns>The leaf. Naming one position twice reads one operand.</returns>
        /// <exception cref="ArgumentOutOfRangeException"><paramref name="index"/> is negative. A position past the list is
        /// refused when the list is there (<see cref="InvalidOperationException"/>).</exception>
        /// <remarks>An expression has leaves of one kind: positions or arrays (<see cref="Arr"/>), with C# strings among
        /// either.</remarks>
        public static NDExpr Input(int index) => new InputNode(index);

        /// <summary>
        /// A literal, typed by the C# type it is written with, as the ufuncs type a number beside an array. The integers,
        /// <c>float</c>, <c>double</c>, <c>bool</c> and <c>Complex</c> are WEAK, NumPy's Python numbers: they adopt the dtype of the
        /// array they meet (<c>int32 + 2</c> is int32, <c>float16 + 2.5</c> float16, <c>uint8 + 18446744073709551615</c> an
        /// OverflowError). <c>Half</c>, <c>decimal</c> and <c>char</c> are STRONG and promote like a 0-d array of their dtype.
        /// </summary>
        /// <param name="value">The number.</param>
        /// <returns>The leaf.</returns>
        /// <remarks>
        /// Beside an array of a lower kind there is no dtype to adopt, and the literal brings its own: <c>bool + 2</c> is int64 and
        /// <c>int8 * 2.0</c> float64, as in NumPy, and the narrower C# types keep their width, <c>bool + (short)2</c> int16 and
        /// <c>int8 * 2f</c> float32. The value is compiled into the kernel, so a number that changes from call to call belongs in a
        /// 0-d array.
        /// </remarks>
        public static NDExpr Const(double value) => new ConstNode(value);

        /// <inheritdoc cref="Const(double)"/>
        public static NDExpr Const(float value) => new ConstNode(value);

        /// <inheritdoc cref="Const(double)"/>
        public static NDExpr Const(long value) => new ConstNode(value);

        /// <inheritdoc cref="Const(double)"/>
        public static NDExpr Const(ulong value) => new ConstNode(value);

        /// <inheritdoc cref="Const(double)"/>
        public static NDExpr Const(int value) => new ConstNode(value);

        /// <inheritdoc cref="Const(double)"/>
        public static NDExpr Const(uint value) => new ConstNode(value);

        /// <inheritdoc cref="Const(double)"/>
        public static NDExpr Const(short value) => new ConstNode(value);

        /// <inheritdoc cref="Const(double)"/>
        public static NDExpr Const(ushort value) => new ConstNode(value);

        /// <inheritdoc cref="Const(double)"/>
        public static NDExpr Const(sbyte value) => new ConstNode(value);

        /// <inheritdoc cref="Const(double)"/>
        public static NDExpr Const(byte value) => new ConstNode(value);

        /// <inheritdoc cref="Const(double)"/>
        public static NDExpr Const(bool value) => new ConstNode(value);

        /// <inheritdoc cref="Const(double)"/>
        public static NDExpr Const(System.Numerics.Complex value) => new ConstNode(value);

        /// <inheritdoc cref="Const(double)"/>
        public static NDExpr Const(Half value) => new ConstNode(value);

        /// <inheritdoc cref="Const(double)"/>
        public static NDExpr Const(decimal value) => new ConstNode(value);

        /// <inheritdoc cref="Const(double)"/>
        public static NDExpr Const(char value) => new ConstNode(value);

        // ===================================================================
        // Binary factories
        // ===================================================================

        // Arithmetic
        public static NDExpr Add(NDExpr a, NDExpr b) => new BinaryNode(BinaryOp.Add, a, b);
        public static NDExpr Subtract(NDExpr a, NDExpr b) => new BinaryNode(BinaryOp.Subtract, a, b);
        public static NDExpr Multiply(NDExpr a, NDExpr b) => new BinaryNode(BinaryOp.Multiply, a, b);
        public static NDExpr Divide(NDExpr a, NDExpr b) => new BinaryNode(BinaryOp.Divide, a, b);
        public static NDExpr Mod(NDExpr a, NDExpr b) => new BinaryNode(BinaryOp.Mod, a, b);
        public static NDExpr Power(NDExpr a, NDExpr b) => new BinaryNode(BinaryOp.Power, a, b);
        public static NDExpr FloorDivide(NDExpr a, NDExpr b) => new BinaryNode(BinaryOp.FloorDivide, a, b);
        public static NDExpr ATan2(NDExpr y, NDExpr x) => new BinaryNode(BinaryOp.ATan2, y, x);

        // Bitwise
        public static NDExpr BitwiseAnd(NDExpr a, NDExpr b) => new BinaryNode(BinaryOp.BitwiseAnd, a, b);
        public static NDExpr BitwiseOr(NDExpr a, NDExpr b) => new BinaryNode(BinaryOp.BitwiseOr, a, b);
        public static NDExpr BitwiseXor(NDExpr a, NDExpr b) => new BinaryNode(BinaryOp.BitwiseXor, a, b);

        // Scalar-branchy combinators compiled to IL
        public static NDExpr Min(NDExpr a, NDExpr b) => new MinMaxNode(isMin: true, a, b);
        public static NDExpr Max(NDExpr a, NDExpr b) => new MinMaxNode(isMin: false, a, b);
        public static NDExpr Clamp(NDExpr x, NDExpr lo, NDExpr hi) => Min(Max(x, lo), hi);
        public static NDExpr Where(NDExpr cond, NDExpr a, NDExpr b) => new WhereNode(cond, a, b);

        // ===================================================================
        // Logical / N-ary selection / clip (Phase 4.3)
        //
        // LogicalAnd/Or/Xor are a DEDICATED node (LogicalNode), not the 4.2
        // mechanical BinaryOp route: their result is always Boolean via a
        // NONZERO-TEST of each operand at its OWN dtype (`(a != 0) op (b != 0)`),
        // which no engine BinaryOp expresses. Select is a node of its own (NDExpr.Select.cs);
        // Clip has a node of its own (NDExpr.Clip.cs).
        // ===================================================================

        /// <summary>
        /// Element-wise logical AND (np.logical_and): the result is ALWAYS Boolean, formed by
        /// nonzero-testing each operand at its OWN dtype — <c>(a != 0) &amp; (b != 0)</c> — so it is
        /// NOT the bitwise <see cref="BitwiseAnd"/> (<c>&amp;</c>). Every dtype is accepted, complex
        /// included (a complex is truthy iff either component is nonzero); a NaN is truthy
        /// (<c>NaN != 0</c>), and ±0 is falsy. Vectorizes on a SIMD lane (each operand becomes a
        /// truthiness mask, combined by a vector AND).
        /// </summary>
        /// <param name="a">First operand (nonzero-tested).</param>
        /// <param name="b">Second operand (nonzero-tested).</param>
        /// <returns>A Boolean-typed expression node computing the logical AND.</returns>
        public static NDExpr LogicalAnd(NDExpr a, NDExpr b) => new LogicalNode(LogicalOp.And, a, b);

        /// <summary>
        /// Element-wise logical OR (np.logical_or) — <c>(a != 0) | (b != 0)</c>, always Boolean. See
        /// <see cref="LogicalAnd"/> for the nonzero-test / dtype / NaN semantics; NOT the bitwise
        /// <see cref="BitwiseOr"/>.
        /// </summary>
        /// <param name="a">First operand (nonzero-tested).</param>
        /// <param name="b">Second operand (nonzero-tested).</param>
        /// <returns>A Boolean-typed expression node computing the logical OR.</returns>
        public static NDExpr LogicalOr(NDExpr a, NDExpr b) => new LogicalNode(LogicalOp.Or, a, b);

        /// <summary>
        /// Element-wise logical XOR (np.logical_xor) — <c>(a != 0) ^ (b != 0)</c>, always Boolean. See
        /// <see cref="LogicalAnd"/>; NOT the bitwise <see cref="BitwiseXor"/>.
        /// </summary>
        /// <param name="a">First operand (nonzero-tested).</param>
        /// <param name="b">Second operand (nonzero-tested).</param>
        /// <returns>A Boolean-typed expression node computing the logical XOR.</returns>
        public static NDExpr LogicalXor(NDExpr a, NDExpr b) => new LogicalNode(LogicalOp.Xor, a, b);

        /// <summary>
        /// Takes each element from the first choice whose condition holds there: <c>np.select(condlist, choicelist, default)</c>,
        /// with its dtype and its treatment of literals. <see cref="Switch"/> is the chain of <see cref="Where"/>s, which differs
        /// in both and accepts numbers as conditions.
        /// </summary>
        /// <param name="condlist">The conditions, bool each; where several hold, the first one counts.</param>
        /// <param name="choicelist">As many choices.</param>
        /// <param name="default">The value where no condition holds; null is np.select's own default, the literal 0.</param>
        /// <returns>An expression node with the choices' and the default's common dtype, promoted over all of them together.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="condlist"/>, <paramref name="choicelist"/> or an element of one
        /// is null.</exception>
        /// <exception cref="ValueError">The lists differ in length (<c>list of cases must be same length as list of
        /// conditions</c>), or are empty (<c>select with an empty condition list is not possible</c>).</exception>
        /// <remarks>
        /// <para>A literal is cast to that dtype and never refused for its size: <c>Select({ c }, { int8 }, 300)</c> has 44 where
        /// <c>c</c> is false, and <see cref="Where"/> an <see cref="OverflowError"/>. An integer literal in
        /// <paramref name="choicelist"/> beside unsigned integers is an <see cref="InvalidCastException"/> when the expression is
        /// evaluated, however small it is; as the default it is not.</para>
        /// <para>A condition that is not bool is a <see cref="TypeError"/> when the expression is evaluated.</para>
        /// <para>np.select evaluates every choice for every element. Here only the chosen one is computed, which shows when a
        /// choice calls a delegate or would raise.</para>
        /// </remarks>
        public static NDExpr Select(NDExpr[] condlist, NDExpr[] choicelist, NDExpr @default = null)
        {
            if (condlist is null) throw new ArgumentNullException(nameof(condlist));
            if (choicelist is null) throw new ArgumentNullException(nameof(choicelist));
            // np.select's order: a difference in length is reported before emptiness.
            if (condlist.Length != choicelist.Length)
                throw new ValueError("list of cases must be same length as list of conditions");
            if (condlist.Length == 0)
                throw new ValueError("select with an empty condition list is not possible");
            // Copies: the lists stay the caller's, who may fill them again for the next expression.
            return new SelectNode((NDExpr[])condlist.Clone(), (NDExpr[])choicelist.Clone(), @default ?? Const(0));
        }

        /// <summary>
        /// Limits the values of <paramref name="x"/> to a range: <c>np.clip(x, lo, hi)</c>, with np.clip's dtype, its treatment
        /// of literal bounds and its answer for a value that equals a bound. <see cref="Clamp"/> is the shorter
        /// <c>np.minimum(np.maximum(x, lo), hi)</c>, which differs from it in these three points.
        /// </summary>
        /// <param name="x">The values to clip.</param>
        /// <param name="lo">The lower bound, or null for none.</param>
        /// <param name="hi">The upper bound, or null for none. Without either the result is a copy.</param>
        /// <returns>An expression node clipping <paramref name="x"/> to <c>[lo, hi]</c>. Its dtype is
        /// <c>result_type(x, lo, hi)</c>, promoted over the three together: int16 values between uint16 and float16 bounds are
        /// float32, where two steps give float64.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="x"/> is null.</exception>
        /// <remarks>
        /// <para>An integer literal at or past the limits of an integer <paramref name="x"/> clips nothing and is ignored
        /// (<c>Clip(int8, -1000, 1000)</c> is a copy); any other literal that does not fit the dtype is an
        /// <see cref="OverflowError"/> when the expression is evaluated.</para>
        /// <para>Float bounds that are literals or 0-d arrays keep a value equal to them, sign of zero included:
        /// <c>Clip(-0.0, 0.0, 1.0)</c> is -0.0. Bounds that are arrays win the tie, and it is 0.0.</para>
        /// </remarks>
        public static NDExpr Clip(NDExpr x, NDExpr lo = null, NDExpr hi = null) => new ClipNode(x, lo, hi);

        // ===================================================================
        // Elementwise binary ufunc family (Phase 4 coverage) — every node here
        // rides the shared BinaryNode kernel; the scalar emit is the SAME per-op
        // emitter the engine's own ufuncs use (DirectILKernelGenerator.
        // EmitScalarOperation), so results are byte-for-byte the unfused chain.
        // ===================================================================

        /// <summary>
        /// NaN-PROPAGATING element-wise maximum (np.maximum) — an exact alias of <see cref="Max"/>.
        /// A NaN operand WINS (the result is NaN if either input is NaN); contrast <see cref="FMax"/>,
        /// which ignores NaN. Provided so <c>np.maximum</c> ports verbatim; identical node, cost and
        /// dtype to <see cref="Max"/> (plain result_type promotion, complex compares lexicographically).
        /// </summary>
        /// <param name="a">First operand.</param>
        /// <param name="b">Second operand.</param>
        /// <returns>An expression node computing the NaN-propagating maximum of <paramref name="a"/> and <paramref name="b"/>.</returns>
        public static NDExpr Maximum(NDExpr a, NDExpr b) => Max(a, b);

        /// <summary>
        /// NaN-PROPAGATING element-wise minimum (np.minimum) — an exact alias of <see cref="Min"/>.
        /// A NaN operand WINS; contrast <see cref="FMin"/>. See <see cref="Maximum"/>.
        /// </summary>
        /// <param name="a">First operand.</param>
        /// <param name="b">Second operand.</param>
        /// <returns>An expression node computing the NaN-propagating minimum of <paramref name="a"/> and <paramref name="b"/>.</returns>
        public static NDExpr Minimum(NDExpr a, NDExpr b) => Min(a, b);

        /// <summary>
        /// NaN-IGNORING element-wise maximum (np.fmax): when exactly one operand is NaN the OTHER
        /// (the number) is returned — the opposite of <see cref="Maximum"/>/<see cref="Max"/>, which
        /// propagate NaN. Dtype-preserving (plain result_type promotion, like maximum). Scalar-only in
        /// the fused kernel (no SIMD lane), so a tree containing it runs scalar end-to-end.
        /// </summary>
        /// <param name="a">First operand.</param>
        /// <param name="b">Second operand.</param>
        /// <returns>An expression node computing the NaN-ignoring maximum.</returns>
        public static NDExpr FMax(NDExpr a, NDExpr b) => new BinaryNode(BinaryOp.FMax, a, b);

        /// <summary>
        /// NaN-IGNORING element-wise minimum (np.fmin): the non-NaN operand wins. See <see cref="FMax"/>.
        /// </summary>
        /// <param name="a">First operand.</param>
        /// <param name="b">Second operand.</param>
        /// <returns>An expression node computing the NaN-ignoring minimum.</returns>
        public static NDExpr FMin(NDExpr a, NDExpr b) => new BinaryNode(BinaryOp.FMin, a, b);

        /// <summary>
        /// C-style floating remainder (np.fmod): the result takes the sign of the DIVIDEND
        /// (<paramref name="a"/>), unlike <see cref="Mod"/> which is floored and takes the divisor's
        /// sign — so <c>Fmod(-7,3) == -1</c> where <c>Mod(-7,3) == 2</c>. Promotion follows Mod:
        /// integer stays integer, a bool pair falls to the int8 loop; there is NO complex loop, so a
        /// complex operand throws a no-loop <see cref="NotSupportedException"/> at typing time.
        /// </summary>
        /// <param name="a">Dividend (its sign is the result's sign).</param>
        /// <param name="b">Divisor.</param>
        /// <returns>An expression node computing the truncated remainder.</returns>
        public static NDExpr Fmod(NDExpr a, NDExpr b) => new BinaryNode(BinaryOp.Fmod, a, b);

        /// <summary>
        /// Magnitude of <paramref name="a"/> with the sign of <paramref name="b"/> (np.copysign) — an
        /// EXACT sign-bit copy, so <c>CopySign(3, -0.0)</c> is <c>-3</c> and the sign of ±0/±NaN is
        /// honoured bit-for-bit. Float-only ufunc: bool/int operands PROMOTE to their tier float
        /// (bool/i8/u8→f16, i16/u16→f32, i32+→f64, chosen per input like arctan2), and a complex
        /// operand has no loop (throws at typing time).
        /// </summary>
        /// <param name="a">The value whose magnitude is kept.</param>
        /// <param name="b">The value whose sign is copied.</param>
        /// <returns>An expression node computing the copysign.</returns>
        public static NDExpr CopySign(NDExpr a, NDExpr b) => new BinaryNode(BinaryOp.CopySign, a, b);

        /// <summary>
        /// The next representable value after <paramref name="a"/> toward <paramref name="b"/>
        /// (np.nextafter) — an EXACT one-ULP bit step (bit-exact with NumPy). Same float-tier promotion
        /// as <see cref="CopySign"/>; complex has no loop (throws at typing time).
        /// </summary>
        /// <param name="a">Start value.</param>
        /// <param name="b">Direction to step toward.</param>
        /// <returns>An expression node computing nextafter.</returns>
        public static NDExpr NextAfter(NDExpr a, NDExpr b) => new BinaryNode(BinaryOp.NextAfter, a, b);

        /// <summary>
        /// Numerically stable <c>log(exp(a)+exp(b))</c> (np.logaddexp). Same float-tier promotion as
        /// <see cref="CopySign"/> (complex has no loop). NOT bit-exact with NumPy — the managed fdlibm
        /// <c>log1p</c> it composes over differs ≤2 ULP from NumPy's closed UCRT <c>log1p</c> (the same
        /// documented ~ULP envelope as the unary transcendentals), so it is gated within 2 ULP, not
        /// byte-for-byte.
        /// </summary>
        /// <param name="a">First log-domain value.</param>
        /// <param name="b">Second log-domain value.</param>
        /// <returns>An expression node computing logaddexp.</returns>
        public static NDExpr LogAddExp(NDExpr a, NDExpr b) => new BinaryNode(BinaryOp.LogAddExp, a, b);

        /// <summary>
        /// Base-2 stable log-sum-exp <c>log2(2**a + 2**b)</c> (np.logaddexp2). See
        /// <see cref="LogAddExp"/> — ≤2 ULP vs NumPy (the extra LOG2E product), not bit-exact.
        /// </summary>
        /// <param name="a">First value.</param>
        /// <param name="b">Second value.</param>
        /// <returns>An expression node computing logaddexp2.</returns>
        public static NDExpr LogAddExp2(NDExpr a, NDExpr b) => new BinaryNode(BinaryOp.LogAddExp2, a, b);

        /// <summary>
        /// <c>sqrt(a**2 + b**2)</c> without spurious overflow/underflow (np.hypot). Same float-tier
        /// promotion as <see cref="CopySign"/> (complex has no loop). Bit-exact with NumPy at every float
        /// dtype: the node runs np.hypot's own kernel, UCRT's faithfully rounded <c>sqrt(a*a + b*b)</c> with
        /// its power-of-two rescale (parity QA-25), so float64 matches NumPy byte for byte too.
        /// </summary>
        /// <param name="a">First leg.</param>
        /// <param name="b">Second leg.</param>
        /// <returns>An expression node computing the hypotenuse.</returns>
        public static NDExpr Hypot(NDExpr a, NDExpr b) => new BinaryNode(BinaryOp.Hypot, a, b);

        /// <summary>
        /// The Heaviside step function (np.heaviside): <c>0</c> if <paramref name="x"/>&lt;0,
        /// <paramref name="h0"/> if <paramref name="x"/>==0, <c>1</c> if <paramref name="x"/>&gt;0, and
        /// the positive canonical NaN if <paramref name="x"/> is NaN. NOT commutative — <paramref name="x"/>
        /// selects the branch and <paramref name="h0"/> is ONLY the exact-zero fill (its bits, NaN sign
        /// included, pass through). Same float-tier promotion as <see cref="CopySign"/>; complex has no
        /// loop. Bit-exact with NumPy at every supported dtype.
        /// </summary>
        /// <param name="x">The value whose sign selects the step branch.</param>
        /// <param name="h0">The fill returned where <paramref name="x"/> is exactly zero.</param>
        /// <returns>An expression node computing the Heaviside step.</returns>
        public static NDExpr Heaviside(NDExpr x, NDExpr h0) => new BinaryNode(BinaryOp.Heaviside, x, h0);

        /// <summary>
        /// Greatest common divisor of |a| and |b| (np.gcd). INTEGER-ONLY: valid only when the two
        /// operands promote to a real integer dtype (a bool paired with an integer is fine, but a
        /// bool/bool pair, any float/complex/decimal, and the uint64+signed pair — which promotes to
        /// float64 — all have NO loop and throw a "did not contain a loop" <see cref="NotSupportedException"/>
        /// at typing time). The result can be NEGATIVE where the magnitude wraps the signed range
        /// (<c>Gcd(int8 -128, -128) == -128</c>); <c>Gcd(0,0) == 0</c>. Scalar-only in the fused kernel.
        /// </summary>
        /// <param name="a">First operand.</param>
        /// <param name="b">Second operand.</param>
        /// <returns>An expression node computing the GCD.</returns>
        public static NDExpr Gcd(NDExpr a, NDExpr b) => new BinaryNode(BinaryOp.Gcd, a, b);

        /// <summary>
        /// Lowest common multiple of |a| and |b| (np.lcm): 0 if either is 0, else <c>|a|/gcd*|b|</c>
        /// (divide-before-multiply, so the product WRAPS the dtype on overflow, matching NumPy).
        /// Same INTEGER-ONLY loop coverage / no-loop errors as <see cref="Gcd"/>.
        /// </summary>
        /// <param name="a">First operand.</param>
        /// <param name="b">Second operand.</param>
        /// <returns>An expression node computing the LCM.</returns>
        public static NDExpr Lcm(NDExpr a, NDExpr b) => new BinaryNode(BinaryOp.Lcm, a, b);

        /// <summary>
        /// Bit shift left (np.left_shift). Integer loops only: a bool pair falls to the int8 loop, an
        /// integer pair keeps its promoted integer dtype, and float/complex — plus the uint64+signed
        /// pair (which promotes to float64) — have NO loop and throw a "not supported for the input
        /// types" <see cref="NotSupportedException"/> at typing time. A shift count outside
        /// <c>[0, bitwidth)</c> follows NumPy's overflow rule at the result width. Scalar-only.
        /// </summary>
        /// <param name="a">The value to shift.</param>
        /// <param name="b">The shift count.</param>
        /// <returns>An expression node computing the left shift.</returns>
        public static NDExpr LeftShift(NDExpr a, NDExpr b) => new BinaryNode(BinaryOp.LeftShift, a, b);

        /// <summary>
        /// Bit shift right (np.right_shift) — arithmetic for signed, logical for unsigned. Same integer
        /// loop coverage / no-loop errors and overflow rule as <see cref="LeftShift"/>.
        /// </summary>
        /// <param name="a">The value to shift.</param>
        /// <param name="b">The shift count.</param>
        /// <returns>An expression node computing the right shift.</returns>
        public static NDExpr RightShift(NDExpr a, NDExpr b) => new BinaryNode(BinaryOp.RightShift, a, b);

        // ===================================================================
        // Unary factories
        // ===================================================================

        // Core arithmetic
        public static NDExpr Sqrt(NDExpr x) => new UnaryNode(UnaryOp.Sqrt, x);
        public static NDExpr Abs(NDExpr x) => new UnaryNode(UnaryOp.Abs, x);
        public static NDExpr Negate(NDExpr x) => new UnaryNode(UnaryOp.Negate, x);
        public static NDExpr Square(NDExpr x) => new UnaryNode(UnaryOp.Square, x);
        public static NDExpr Reciprocal(NDExpr x) => new UnaryNode(UnaryOp.Reciprocal, x);
        public static NDExpr Sign(NDExpr x) => new UnaryNode(UnaryOp.Sign, x);
        public static NDExpr Cbrt(NDExpr x) => new UnaryNode(UnaryOp.Cbrt, x);

        // Exp / Log family
        public static NDExpr Exp(NDExpr x) => new UnaryNode(UnaryOp.Exp, x);
        public static NDExpr Exp2(NDExpr x) => new UnaryNode(UnaryOp.Exp2, x);
        public static NDExpr Expm1(NDExpr x) => new UnaryNode(UnaryOp.Expm1, x);
        public static NDExpr Log(NDExpr x) => new UnaryNode(UnaryOp.Log, x);
        public static NDExpr Log2(NDExpr x) => new UnaryNode(UnaryOp.Log2, x);
        public static NDExpr Log10(NDExpr x) => new UnaryNode(UnaryOp.Log10, x);
        public static NDExpr Log1p(NDExpr x) => new UnaryNode(UnaryOp.Log1p, x);

        // Trigonometric
        public static NDExpr Sin(NDExpr x) => new UnaryNode(UnaryOp.Sin, x);
        public static NDExpr Cos(NDExpr x) => new UnaryNode(UnaryOp.Cos, x);
        public static NDExpr Tan(NDExpr x) => new UnaryNode(UnaryOp.Tan, x);
        public static NDExpr Sinh(NDExpr x) => new UnaryNode(UnaryOp.Sinh, x);
        public static NDExpr Cosh(NDExpr x) => new UnaryNode(UnaryOp.Cosh, x);
        public static NDExpr Tanh(NDExpr x) => new UnaryNode(UnaryOp.Tanh, x);
        public static NDExpr ASin(NDExpr x) => new UnaryNode(UnaryOp.ASin, x);
        public static NDExpr ACos(NDExpr x) => new UnaryNode(UnaryOp.ACos, x);
        public static NDExpr ATan(NDExpr x) => new UnaryNode(UnaryOp.ATan, x);
        public static NDExpr Asinh(NDExpr x) => new UnaryNode(UnaryOp.Asinh, x);
        public static NDExpr Acosh(NDExpr x) => new UnaryNode(UnaryOp.Acosh, x);
        public static NDExpr Atanh(NDExpr x) => new UnaryNode(UnaryOp.Atanh, x);
        public static NDExpr Deg2Rad(NDExpr x) => new UnaryNode(UnaryOp.Deg2Rad, x);
        public static NDExpr Rad2Deg(NDExpr x) => new UnaryNode(UnaryOp.Rad2Deg, x);

        // Rounding
        public static NDExpr Floor(NDExpr x) => new UnaryNode(UnaryOp.Floor, x);
        public static NDExpr Ceil(NDExpr x) => new UnaryNode(UnaryOp.Ceil, x);
        public static NDExpr Round(NDExpr x) => new UnaryNode(UnaryOp.Round, x);

        /// <summary>
        /// Round to <paramref name="decimals"/> decimal places (np.round(x, decimals) / np.around) — a
        /// DTYPE-PRESERVING port of NumPy's <c>PyArray_Round</c>. For <c>decimals == 0</c> this is exactly
        /// <see cref="Round(NDExpr)"/> (banker's rint); for <c>decimals != 0</c> it composes
        /// <c>op2(rint(op1(x, 10^|decimals|)), 10^|decimals|)</c> (mul→div for positive, div→mul for
        /// negative). Every dtype behaves as NumPy 2.4.2 does:
        /// <list type="bullet">
        /// <item>float / complex: computed at the input's own float dtype (complex rounds each lane), dtype PRESERVED;</item>
        /// <item>INTEGER, <c>decimals ≥ 0</c>: the IDENTITY (an integer has no fractional part — no float round-trip, so a huge int64 is untouched);</item>
        /// <item>INTEGER, <c>decimals &lt; 0</c>: the round runs in float64 and is CAST BACK to the integer dtype, so an out-of-range result WRAPS (e.g. <c>round(uint8 255, -1)</c> → 4);</item>
        /// <item>BOOL with <c>decimals != 0</c>: THROWS NumPy's <c>UFuncTypeError</c> "Cannot cast ufunc 'multiply'/'divide' output from dtype('float64') to dtype('bool')…" (the multiply/divide output cannot cast back to bool).</item>
        /// </list>
        /// Scalar-only in the fused kernel (the multi-step composition's SIMD form is deferred).
        /// </summary>
        /// <param name="x">The operand to round.</param>
        /// <param name="decimals">The number of decimal places (negative rounds to tens/hundreds/…).</param>
        /// <returns>An expression node computing <paramref name="x"/> rounded to <paramref name="decimals"/> places, dtype preserved.</returns>
        public static NDExpr Round(NDExpr x, int decimals)
            => decimals == 0 ? new UnaryNode(UnaryOp.Round, x) : new RoundNode(x, decimals);

        /// <summary>
        /// Round to the nearest integer, half-to-even (np.rint) — the TRUE ufunc form of round-half-to-even.
        /// The VALUE is identical to <see cref="Round"/> (both are banker's rounding, and Rint aliases Round
        /// at every kernel emit site), but the DTYPE differs: where <see cref="Round"/> PRESERVES the input
        /// dtype (an integer array rounds to itself unchanged), <c>Rint</c> PROMOTES to a float tier
        /// (bool/int8/uint8→float16, int16/uint16→float32, int32+→float64; float/complex/decimal preserved) —
        /// so <c>Rint(int32)</c> is a float64 while <c>Round(int32)</c> is the int32 identity. Complex rounds
        /// the real and imaginary parts separately. Vectorizes at float32/float64 on a capable runtime, exactly
        /// like <see cref="Round"/>.
        /// </summary>
        /// <param name="x">The operand.</param>
        /// <returns>An expression node computing <paramref name="x"/> rounded half-to-even, at the promoted float tier.</returns>
        public static NDExpr Rint(NDExpr x) => new UnaryNode(UnaryOp.Rint, x);

        public static NDExpr Truncate(NDExpr x) => new UnaryNode(UnaryOp.Truncate, x);

        // Bitwise / logical
        public static NDExpr BitwiseNot(NDExpr x) => new UnaryNode(UnaryOp.BitwiseNot, x);
        public static NDExpr LogicalNot(NDExpr x) => new UnaryNode(UnaryOp.LogicalNot, x);

        // Predicates (returns numeric 0/1 at output dtype — NumPy-compatible)
        public static NDExpr IsNaN(NDExpr x) => new UnaryNode(UnaryOp.IsNan, x);
        public static NDExpr IsFinite(NDExpr x) => new UnaryNode(UnaryOp.IsFinite, x);
        public static NDExpr IsInf(NDExpr x) => new UnaryNode(UnaryOp.IsInf, x);

        // ===================================================================
        // Elementwise unary ufunc family (Phase 4 coverage) — every node here
        // rides the shared UnaryNode kernel; the scalar/vector emit is the SAME
        // per-op emitter the engine's own ufuncs use (DirectILKernelGenerator.
        // EmitUnary{Scalar,Vector}Operation), so a fused unary node is
        // byte-for-byte the unfused chain. Real/Imag/Angle/Rint/Round(decimals)/
        // Cast (the dtype-CHANGING unary set) are a separate follow-up.
        // ===================================================================

        /// <summary>
        /// Identity at every numeric dtype (np.positive). The loaded value IS the result — a fused
        /// tree wrapping an operand in <see cref="Positive"/> compiles to a pure copy (and vectorizes
        /// as one). Its only observable effect is dtype: it is dtype-PRESERVING, so unlike a bare
        /// operand it forces the result to that operand's dtype. **BOOL has no loop** — NumPy rejects
        /// <c>np.positive</c> on a boolean array (there is no <c>dtype=</c> escape in the fused tier),
        /// so a bool child throws at typing.
        /// </summary>
        /// <param name="x">The operand.</param>
        /// <returns>An expression node evaluating to <paramref name="x"/> unchanged (dtype preserved).</returns>
        public static NDExpr Positive(NDExpr x) => new UnaryNode(UnaryOp.Positive, x);

        /// <summary>
        /// Complex conjugate (np.conjugate). For Complex it flips the sign of the imaginary part; for
        /// every REAL float/int dtype it is the identity (dtype preserved) — with ONE NumPy quirk: a
        /// <b>bool</b> child promotes to <b>int8</b> (probed 2.4.2: <c>np.conjugate(bool_).dtype ==
        /// int8</c>), it does not stay bool. Scalar-only in the fused kernel (the complex path has no
        /// SIMD lane), so a tree containing it runs scalar end-to-end.
        /// </summary>
        /// <param name="x">The operand.</param>
        /// <returns>An expression node computing the element-wise complex conjugate of <paramref name="x"/>.</returns>
        public static NDExpr Conjugate(NDExpr x) => new UnaryNode(UnaryOp.Conjugate, x);

        /// <summary>NumPy alias of <see cref="Conjugate"/> (np.conj). Identical node, cost and dtype.</summary>
        /// <param name="x">The operand.</param>
        /// <returns>An expression node computing the element-wise complex conjugate of <paramref name="x"/>.</returns>
        public static NDExpr Conj(NDExpr x) => new UnaryNode(UnaryOp.Conjugate, x);

        /// <summary>
        /// Float-only absolute value (np.fabs). Differs from <see cref="Abs"/> in two dtype-level ways:
        /// it PROMOTES bool/int to the tier float (bool/int8/uint8→float16, int16/uint16→float32,
        /// int32+→float64; floats/decimal preserved) — so <c>Fabs(int)</c> is always a float where
        /// <c>Abs(int)</c> preserves int — and it has NO COMPLEX loop (a complex child throws at typing
        /// with NumPy's coercion TypeError). The operation itself is <see cref="Abs"/>'s (clear the IEEE
        /// sign bit), applied AFTER the int→float promotion, so <c>Fabs(int.MinValue)</c> is the exact
        /// float magnitude, never the wrapped integer abs.
        /// </summary>
        /// <param name="x">The operand.</param>
        /// <returns>An expression node computing the float-valued absolute value of <paramref name="x"/>.</returns>
        public static NDExpr Fabs(NDExpr x) => new UnaryNode(UnaryOp.Fabs, x);

        /// <summary>
        /// Distance to the adjacent representable value away from zero — one ULP (np.spacing). A
        /// float-only ufunc: it PROMOTES bool/int to the tier float (like <see cref="Fabs"/>), preserves
        /// floats/decimal, and has NO COMPLEX loop (a complex child throws at typing). float32/float64
        /// are SIGNED (carry the sign of x); float16 is NumPy's separate always-positive
        /// <c>npy_half_spacing</c>. Pure bit-arithmetic (no transcendental), so it is IEEE-exact and
        /// portable — no host-libm dependence.
        /// </summary>
        /// <param name="x">The operand.</param>
        /// <returns>An expression node computing the one-ULP spacing at each element of <paramref name="x"/>.</returns>
        public static NDExpr Spacing(NDExpr x) => new UnaryNode(UnaryOp.Spacing, x);

        /// <summary>
        /// IEEE sign-bit predicate (np.signbit) — result is always <b>bool</b>. NOT <c>x &lt; 0</c>: it
        /// reads the raw sign bit, so <c>-0.0</c> and a NEGATIVE NaN are True while <c>+0.0</c>, <c>+inf</c>
        /// and a positive NaN are False. Signed integers use the two's-complement MSB (<c>x &lt; 0</c>);
        /// unsigned/bool/char are always False; COMPLEX has no loop (a complex child throws at typing).
        /// Scalar-only in the fused kernel (bool result, no vector body here), so a tree containing it
        /// runs scalar end-to-end.
        /// </summary>
        /// <param name="x">The operand.</param>
        /// <returns>An expression node evaluating True where <paramref name="x"/>'s sign bit is set.</returns>
        public static NDExpr SignBit(NDExpr x) => new UnaryNode(UnaryOp.SignBit, x);

        /// <summary>
        /// Test for positive infinity (np.isposinf) — result is <b>bool</b>, True only where <c>x == +inf</c>.
        /// Integer/bool inputs are all-False (no infinity). A COMPLEX child throws at typing with NumPy's
        /// ambiguity TypeError ("…not supported for complex128 values because it would be ambiguous.") —
        /// a DIFFERENT message from the ufunc no-loop family, because isposinf is a FUNCTION, not a ufunc.
        /// Scalar-only in the fused kernel.
        /// </summary>
        /// <param name="x">The operand.</param>
        /// <returns>An expression node evaluating True where <paramref name="x"/> is positive infinity.</returns>
        public static NDExpr IsPosInf(NDExpr x) => new UnaryNode(UnaryOp.IsPosInf, x);

        /// <summary>
        /// Test for negative infinity (np.isneginf) — result is <b>bool</b>, True only where <c>x == -inf</c>.
        /// See <see cref="IsPosInf"/> for the integer/bool (all-False) and complex (ambiguity TypeError)
        /// behavior. Scalar-only in the fused kernel.
        /// </summary>
        /// <param name="x">The operand.</param>
        /// <returns>An expression node evaluating True where <paramref name="x"/> is negative infinity.</returns>
        public static NDExpr IsNegInf(NDExpr x) => new UnaryNode(UnaryOp.IsNegInf, x);

        /// <summary>
        /// Population count of the absolute value — the number of set bits in <c>|x|</c> (np.bitwise_count).
        /// INTEGER/BOOL ONLY: every integer/bool/char dtype maps to a <b>uint8</b> result, while
        /// float/float16/complex/decimal have NO loop and throw at typing. It CONSUMES the input dtype
        /// (a wide value is counted at its own width, never truncated to the uint8 output first) and a
        /// signed negative counts the magnitude (<c>bitwise_count(-1) == 1</c>, not 8). Scalar-only in
        /// the fused kernel.
        /// </summary>
        /// <param name="x">The operand.</param>
        /// <returns>An expression node computing the per-element set-bit count of <c>|x|</c> as uint8.</returns>
        public static NDExpr BitwiseCount(NDExpr x) => new UnaryNode(UnaryOp.BitwiseCount, x);

        /// <summary>
        /// Real part (np.real) — the complex→real component extractor. A COMPLEX child yields its real
        /// lane as <b>float64</b>; every REAL child is the IDENTITY with its dtype PRESERVED (the real
        /// part of a real number is itself), so <c>Real(int32)</c> is int32, not a float. Unlike the
        /// standalone <c>np.real</c> (which returns a writeable VIEW onto a complex array's real lane),
        /// the fused node produces a fresh value stream — a read, not an alias. Scalar-only in the fused
        /// kernel (the complex path has no SIMD lane), so a tree containing it runs scalar end-to-end.
        /// </summary>
        /// <param name="x">The operand.</param>
        /// <returns>An expression node computing the element-wise real part of <paramref name="x"/>; for a Python-scalar
        ///     literal (<see cref="Const(long)"/>, <see cref="Const(double)"/>, <see cref="Const(System.Numerics.Complex)"/>,
        ///     a bool), the literal of its real part.</returns>
        /// <remarks>
        ///     np.real is a function, not a ufunc: of a Python scalar it returns the Python scalar's <c>.real</c>
        ///     (<c>np.real(7)</c> is the int 7, <c>np.real(1+2j)</c> the float 1.0, <c>np.real(True)</c> the int 1), which
        ///     stays WEAK in the next statement — <c>np.real(7) + uint8</c> is uint8. So a weak literal folds to the literal
        ///     of its real part; a node typed the literal at its default dtype and made it strong (int64 + uint8 = int64).
        ///     A strong literal (float16, decimal, char) is NumPy's scalar object, whose <c>.real</c> keeps its dtype:
        ///     it stays a node.
        /// </remarks>
        public static NDExpr Real(NDExpr x)
            => x is ConstNode { IsStrong: false } literal ? literal.RealPart() : new UnaryNode(UnaryOp.Real, x);

        /// <summary>
        /// Imaginary part (np.imag) — the complex→real component extractor. A COMPLEX child yields its
        /// imaginary lane as <b>float64</b>; every REAL child yields <b>zero</b> with its dtype PRESERVED
        /// (the imaginary part of a real number is zero, so <c>Imag(int32)</c> is int32 zeros) — and the
        /// child's VALUE is not read on that path (the result does not depend on it), matching np.imag's
        /// <c>zeros_like</c>. Scalar-only in the fused kernel.
        /// </summary>
        /// <param name="x">The operand.</param>
        /// <returns>An expression node computing the element-wise imaginary part of <paramref name="x"/>; for a
        ///     Python-scalar literal, the literal of its imaginary part.</returns>
        /// <remarks>
        ///     As <see cref="Real"/>: of a Python scalar np.imag returns the Python scalar's <c>.imag</c>, a weak literal
        ///     (<c>np.imag(7)</c> is the int 0, <c>np.imag(7.5)</c> the float 0.0, <c>np.imag(1+2j)</c> the float 2.0), so
        ///     <c>np.imag(7.5) + float32</c> is float32. A strong literal stays a node.
        /// </remarks>
        public static NDExpr Imag(NDExpr x)
            => x is ConstNode { IsStrong: false } literal ? literal.ImagPart() : new UnaryNode(UnaryOp.Imag, x);

        /// <summary>
        /// Phase angle in radians (np.angle) — the counterclockwise angle from the positive real axis in
        /// <c>(-pi, pi]</c>. A COMPLEX child yields <c>atan2(imag, real)</c> as <b>float64</b>; a REAL
        /// child yields <c>atan2(0, x)</c> — <c>0</c> for x ≥ 0, <c>pi</c> for x &lt; 0, <c>NaN</c> for
        /// NaN — at NumPy's per-dtype float tier (bool/int32+/f64→f64, int8/uint8/f16→f16,
        /// int16/uint16/char/f32→f32). <b>Radians only</b>: the fused primitive has no <c>deg=</c> — a
        /// caller wanting degrees composes <c>Angle(x) * (180/pi)</c>. Uses the host <c>atan2</c>, so it
        /// is bit-exact vs NumPy only within the host-pinned evaluate tier (win-amd64 shares MSVC
        /// <c>ucrtbase</c>). Scalar-only in the fused kernel.
        /// </summary>
        /// <param name="x">The operand.</param>
        /// <returns>An expression node computing the element-wise phase angle of <paramref name="x"/> in radians.</returns>
        public static NDExpr Angle(NDExpr x) => new UnaryNode(UnaryOp.Angle, x);

        /// <summary>
        /// Convert to <paramref name="dtype"/> (np.ndarray.astype with the default <c>casting='unsafe'</c>) —
        /// the fused analog of <c>expr.astype(dtype)</c>. Computes <paramref name="x"/> at its own dtype,
        /// then converts each element to <paramref name="dtype"/> with the SAME per-element conversion the
        /// engine's own casts use, so the RESULT dtype is exactly <paramref name="dtype"/> regardless of the
        /// child. Every conversion is allowed (float→int TRUNCATES toward zero, over/underflow WRAPS, a
        /// complex→real cast drops the imaginary part), matching NumPy's default-unsafe astype. Cast is the
        /// building block for <c>Round(decimals)</c> (which must cast a float round back to an integer dtype).
        /// </summary>
        /// <remarks>
        /// <para>
        /// One overload takes every dtype spelling through <see cref="DType"/>'s conversions: an
        /// <see cref="NPTypeCode"/> (<c>NDExpr.Cast(x, NPTypeCode.Single)</c>), a <see cref="System.Type"/>
        /// (<c>NDExpr.Cast(x, typeof(float))</c>), a dtype string (<c>"float32"</c>, <c>"U5"</c>, <c>"S3"</c>) or a
        /// <see cref="DType"/> itself (<c>np.dtypes.StringDType()</c>). A TEXT target is a whole descriptor — the class
        /// (<c>S</c>, <c>U</c>, StringDType) and the width or NA object — which the storage lane
        /// <see cref="NPTypeCode.String"/> alone does not carry, so <c>NPTypeCode.String</c> is refused by the conversion
        /// itself (<see cref="NotSupportedException"/>) and a text cast names its descriptor.
        /// </para>
        /// <para>
        /// A cast whose operand or target is TEXT never enters the fused kernel: it is NumPy's own
        /// <c>x.astype(dtype)</c> run as a stage (docs/plans/evaluate-text.md) — a number formatted as text
        /// (<c>int64 → &lt;U21</c>, a narrower width cuts it), text parsed into a number (NumPy's <c>int(str)</c> /
        /// <c>float(str)</c>, its errors included) or text recast between classes and widths.
        /// </para>
        /// <para>
        /// <b>Scalar-only in the fused kernel</b> for now: a tree containing a numeric <c>Cast</c> runs scalar
        /// end-to-end (the SIMD-widening cast lanes are Phase 5). <b>Parity envelope:</b> bit-exact vs
        /// NumPy's <c>astype</c> for IN-RANGE, non-NaN conversions; the C-undefined edges (NaN/±inf/
        /// out-of-range → integer, complex→real) inherit the engine's own documented cast behaviour
        /// (host-dependent, the <c>astype_full</c> class), not a distinct guarantee.
        /// </para>
        /// </remarks>
        /// <param name="x">The operand to convert.</param>
        /// <param name="dtype">The target dtype: any of the 15 NumSharp types, or a text descriptor (<c>S</c> / <c>U</c> of a
        ///     width, or StringDType with its NA object).</param>
        /// <returns>An expression node evaluating <paramref name="x"/> converted to <paramref name="dtype"/>.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="x"/> or <paramref name="dtype"/> is null.</exception>
        /// <exception cref="NotSupportedException">The dtype was spelled as <see cref="NPTypeCode.String"/>, a storage lane
        ///     without a text class or width (raised by the conversion to <see cref="DType"/>).</exception>
        public static NDExpr Cast(NDExpr x, DType dtype)
            => new CastNode(x, dtype ?? throw new ArgumentNullException(nameof(dtype)));

        // ===================================================================
        // Comparison factories (produce 0/1 at output dtype)
        // ===================================================================

        public static NDExpr Equal(NDExpr a, NDExpr b) => new ComparisonNode(ComparisonOp.Equal, a, b);
        public static NDExpr NotEqual(NDExpr a, NDExpr b) => new ComparisonNode(ComparisonOp.NotEqual, a, b);
        public static NDExpr Less(NDExpr a, NDExpr b) => new ComparisonNode(ComparisonOp.Less, a, b);
        public static NDExpr LessEqual(NDExpr a, NDExpr b) => new ComparisonNode(ComparisonOp.LessEqual, a, b);
        public static NDExpr Greater(NDExpr a, NDExpr b) => new ComparisonNode(ComparisonOp.Greater, a, b);
        public static NDExpr GreaterEqual(NDExpr a, NDExpr b) => new ComparisonNode(ComparisonOp.GreaterEqual, a, b);

        // ===================================================================
        // Call — invoke an arbitrary .NET delegate or MethodInfo per element.
        // ===================================================================
        //
        // Three entry points:
        //   (a) Typed Func<...> overloads — allow passing method groups
        //       (e.g. `Math.Sqrt`, `Math.Pow`) without an explicit cast.
        //       C# overload resolution picks these when the compiler can infer
        //       the delegate signature from the method group.
        //
        //   (b) `Call(Delegate func, params NDExpr[] args)` — catch-all for
        //       any pre-constructed delegate. Method groups will NOT bind to
        //       this directly (the C# compiler needs a specific delegate
        //       target type). Cast or use a typed Func<...> overload.
        //
        //   (c) `Call(MethodInfo, ...)` and `Call(MethodInfo, object target, ...)`
        //       — bypass the delegate layer entirely. Static and instance methods
        //       respectively. Useful when reflecting over types at runtime.
        //
        // Implementation notes:
        //   * A delegate to one method, static or of an object (a lambda is one), is
        //     emitted as a direct `call` opcode to that `MethodInfo`.
        //   * The object, or a delegate that needs its `Invoke`, is an input of the
        //     evaluation like an array: numbered by binding, loaded once by the
        //     kernel's prologue (NDExpr.Callees.cs). No table keeps it.
        //   * SIMD is always disabled for trees containing a CallNode.
        //   * Argument values are auto-converted from `ctx.OutputType` to each
        //     parameter's dtype; the return value is converted back to
        //     `ctx.OutputType` before leaving the node.

        /// <summary>Invoke a static method (no target).</summary>
        public static NDExpr Call(System.Reflection.MethodInfo method, params NDExpr[] args)
            => new CallNode(method, target: null, args);

        /// <summary>Invoke an instance method on a target object.</summary>
        public static NDExpr Call(System.Reflection.MethodInfo method, object target, params NDExpr[] args)
            => new CallNode(method, target, args);

        /// <summary>Invoke any delegate. Method-group arguments need a typed Func overload; use a cast or the typed overloads below.</summary>
        public static NDExpr Call(Delegate func, params NDExpr[] args)
            => new CallNode(func, args);

        // Typed Func<...> overloads — enable `NDExpr.Call(Math.Sqrt, x)` without cast.
        public static NDExpr Call<TR>(Func<TR> func)
            => new CallNode(func, Array.Empty<NDExpr>());
        public static NDExpr Call<T1, TR>(Func<T1, TR> func, NDExpr a1)
            => new CallNode(func, new[] { a1 });
        public static NDExpr Call<T1, T2, TR>(Func<T1, T2, TR> func, NDExpr a1, NDExpr a2)
            => new CallNode(func, new[] { a1, a2 });
        public static NDExpr Call<T1, T2, T3, TR>(Func<T1, T2, T3, TR> func, NDExpr a1, NDExpr a2, NDExpr a3)
            => new CallNode(func, new[] { a1, a2, a3 });
        public static NDExpr Call<T1, T2, T3, T4, TR>(Func<T1, T2, T3, T4, TR> func, NDExpr a1, NDExpr a2, NDExpr a3, NDExpr a4)
            => new CallNode(func, new[] { a1, a2, a3, a4 });
    }

    // =========================================================================
    // Compile-time context shared with each node
    // =========================================================================

    public sealed class NDExprCompileContext
    {
        public NPTypeCode[] InputTypes { get; }
        public NPTypeCode OutputType { get; }
        public LocalBuilder[] InputLocals { get; }
        public bool VectorMode { get; }

        /// <summary>
        /// Per-node resolved dtypes (NumPy result_type mode, produced by the
        /// typing pass for <see cref="NDExpr.CompileNumPy"/>). Null in legacy
        /// mode, where every node computes at <see cref="OutputType"/>.
        /// Keyed by node reference.
        /// </summary>
        public IReadOnlyDictionary<NDExpr, NPTypeCode>? NodeTypes { get; }

        /// <summary>
        /// Vector mode: the kernel's compute lane dtype W. Every node typed W emits a
        /// <c>Vector&lt;W&gt;</c>; every Boolean-typed node emits a <c>Vector&lt;W&gt;</c> LANE MASK
        /// (all-ones / zero lanes). <see cref="NPTypeCode.Boolean"/> is "byte mode": every operand is
        /// bool and nodes carry canonical 0/1 bytes. Equals <see cref="OutputType"/> in legacy mode.
        /// </summary>
        public NPTypeCode VectorLaneType { get; }

        internal bool ByteMode => VectorLaneType == NPTypeCode.Boolean;

        /// <summary>
        /// P5.2 mixed-width vector mode (ndexpr-evaluate.md): nodes compute at their OWN dtype in a
        /// container of <c>elemCount·sizeof(dtype)</c> bytes — <c>Vector128</c> for a half-lane
        /// dtype, the full <c>Vector256</c> for a lane-sized one — and each node edge widens exactly
        /// (<see cref="NDExprVec.EmitWidenEdge"/>). False = the uniform v2 contract, where every node
        /// emits one shared <c>Vector&lt;W&gt;</c>. Only meaningful when <see cref="VectorMode"/>.
        /// </summary>
        internal bool MixedWidth { get; }

        /// <summary>
        /// The vector container width (bits) a node of dtype <paramref name="t"/> emits at: the
        /// full <see cref="DirectILKernelGenerator.VectorBits"/> in uniform mode, or — in mixed-width
        /// mode — the lane's element count times <paramref name="t"/>'s size (always 128 or 256; the
        /// plan's container rule admits nothing else).
        /// </summary>
        /// <param name="t">The node's dtype (never Boolean/Half in mixed mode — the plan excludes them).</param>
        /// <returns>The container width in bits.</returns>
        internal int ContainerBits(NPTypeCode t)
            => MixedWidth
                ? DirectILKernelGenerator.VectorBits * DirectILKernelGenerator.GetTypeSize(t)
                    / DirectILKernelGenerator.GetTypeSize(VectorLaneType)
                : DirectILKernelGenerator.VectorBits;

        /// <summary>
        /// Per input index: the position of that input among the kernel's ITERATOR operands (an
        /// index into <see cref="InputLocals"/>), or -1 when the input is a PARAMETER — a 0-d array
        /// np.evaluate hoists into the kernel's aux block once per call instead of streaming it
        /// through the iterator (<see cref="ParamLocals"/>). Null = every input is an operand at its
        /// own index (the legacy / positional-handle contract).
        /// </summary>
        internal int[]? InputSlots { get; }

        /// <summary>Per input index: its index into <see cref="ParamLocals"/>, or -1 for an iterator operand. Null when there are no parameters.</summary>
        internal int[]? InputParams { get; }

        /// <summary>
        /// The parameters' locals, loaded ONCE by the kernel prologue: the scalar value in scalar
        /// mode, its broadcast <c>Vector&lt;lane(W)&gt;</c> (a lane mask for a bool parameter in
        /// W-mode) in vector mode — so a parameter costs nothing per element, exactly like a literal.
        /// </summary>
        internal LocalBuilder[]? ParamLocals { get; }

        public NDExprCompileContext(
            NPTypeCode[] inputTypes, NPTypeCode outputType,
            LocalBuilder[] inputLocals, bool vectorMode)
            : this(inputTypes, outputType, inputLocals, vectorMode, null)
        {
        }

        public NDExprCompileContext(
            NPTypeCode[] inputTypes, NPTypeCode outputType,
            LocalBuilder[] inputLocals, bool vectorMode,
            IReadOnlyDictionary<NDExpr, NPTypeCode>? nodeTypes,
            NPTypeCode vectorLaneType = NPTypeCode.Empty)
            : this(inputTypes, outputType, inputLocals, vectorMode, nodeTypes, vectorLaneType, null, null, null)
        {
        }

        /// <summary>
        /// The parameter-aware context np.evaluate compiles with: <paramref name="inputSlots"/> /
        /// <paramref name="inputParams"/> route each <see cref="InputNode"/> to an iterator local or a
        /// parameter local (see <see cref="InputSlots"/>).
        /// </summary>
        /// <param name="inputTypes">Every input's dtype, parameters included, in input order.</param>
        /// <param name="outputType">The kernel's output dtype.</param>
        /// <param name="inputLocals">The iterator operands' locals, in operand order.</param>
        /// <param name="vectorMode">True when emitting the vector body.</param>
        /// <param name="nodeTypes">The typing pass's node→dtype table (NumPy mode), or null (legacy).</param>
        /// <param name="vectorLaneType">The vector body's lane dtype W (vector mode).</param>
        /// <param name="inputSlots">Input → operand slot map, or null for the identity map.</param>
        /// <param name="inputParams">Input → parameter index map, or null when there are no parameters.</param>
        /// <param name="paramLocals">The parameters' prologue-loaded locals, or null.</param>
        /// <param name="mixedWidth">P5.2 mixed-width vector mode (see <see cref="MixedWidth"/>); false = uniform v2.</param>
        internal NDExprCompileContext(
            NPTypeCode[] inputTypes, NPTypeCode outputType,
            LocalBuilder[] inputLocals, bool vectorMode,
            IReadOnlyDictionary<NDExpr, NPTypeCode>? nodeTypes,
            NPTypeCode vectorLaneType,
            int[]? inputSlots, int[]? inputParams, LocalBuilder[]? paramLocals,
            bool mixedWidth = false)
        {
            InputTypes = inputTypes;
            OutputType = outputType;
            InputLocals = inputLocals;
            VectorMode = vectorMode;
            NodeTypes = nodeTypes;
            VectorLaneType = vectorLaneType == NPTypeCode.Empty ? outputType : vectorLaneType;
            InputSlots = inputSlots;
            InputParams = inputParams;
            ParamLocals = paramLocals;
            MixedWidth = mixedWidth;
        }

        /// <summary>
        /// Emits the value of iterator operand <c>k</c> where a loop loads its operands on demand
        /// (<see cref="DirectILKernelGenerator.FusedBody"/>). Null when they wait in <see cref="InputLocals"/>, the legacy
        /// contract.
        /// </summary>
        internal Action<int>? Operand { get; init; }

        /// <summary>
        /// The locals of the nodes that several others read, or null when the tree has none. Set together with
        /// <see cref="NDExprSharedLocals.BeginBody"/>: a context serves one copy of a body.
        /// </summary>
        internal NDExprSharedLocals? Shared { get; init; }

        /// <summary>The values that read no array, or null when no node of the tree asks for them.</summary>
        internal NDExprStillValues? Still { get; init; }

        /// <summary>The objects the tree calls, loaded by the prologue; null when it calls none.</summary>
        internal NDExprCalleeLocals? Callees { get; init; }

        /// <summary>Whether an operand is one number for the whole evaluation, the question of the nodes whose loop depends on it
        /// (<see cref="NDExpr.StepOperands"/>).</summary>
        /// <param name="operand">The operand.</param>
        /// <returns>True for a literal, a hoisted 0-d operand and what is computed from these alone. In the legacy mode only for
        /// a literal: every input streams there.</returns>
        internal bool StandsStill(NDExpr operand) => operand is ConstNode || Still is not null && Still.Contains(operand);

        /// <summary>
        /// Emits the scalar value of a node's operand, or of the root: the only way one node's body may emit another node,
        /// because a node that several others read is computed at the first of them and loaded from its local by the rest.
        /// </summary>
        /// <param name="il">The kernel's IL stream; one value of the node's dtype is left on its stack.</param>
        /// <param name="node">The node to emit.</param>
        /// <exception cref="InsufficientExecutionStackException">The tree is too deep for this thread
        /// (<see cref="NDExprStack"/>).</exception>
        internal void EmitScalar(ILGenerator il, NDExpr node)
        {
            NDExprStack.Descend();
            if (Shared is null || !Shared.Nodes.TryGetSlot(node, out int slot))
            {
                node.EmitScalar(il, this);
                return;
            }

            if (!Shared.IsComputed(slot))
                EmitShared(il, node, slot);
            Shared.Load(il, slot);
        }

        /// <summary>The vector twin of <see cref="EmitScalar"/>. A vector body has no branches, so the first reader in the
        /// order of emission always runs before the others.</summary>
        /// <param name="il">The kernel's IL stream; the node's vector is left on its stack.</param>
        /// <param name="node">The node to emit.</param>
        /// <exception cref="InsufficientExecutionStackException">The tree is too deep for this thread
        /// (<see cref="NDExprStack"/>).</exception>
        internal void EmitVector(ILGenerator il, NDExpr node)
        {
            NDExprStack.Descend();
            if (Shared is null || !Shared.Nodes.TryGetSlot(node, out int slot))
            {
                node.EmitVector(il, this);
                return;
            }

            if (!Shared.IsComputed(slot))
            {
                node.EmitVector(il, this);
                Shared.Store(il, slot, VectorTypeOf(TypeOf(node)));
            }

            Shared.Load(il, slot);
        }

        /// <summary>
        /// Computes the shared nodes that a branch of <paramref name="where"/> reads and code outside the branch reads too.
        /// Emitted before the test: a value computed inside a branch exists only for the elements that take it, so a later
        /// reader would load what an earlier element left in the local.
        /// </summary>
        /// <param name="il">The kernel's IL stream; nothing is left on its stack.</param>
        /// <param name="where">The where about to be emitted.</param>
        internal void EmitBeforeBranches(ILGenerator il, WhereNode where)
        {
            if (Shared?.Nodes.ComputedBefore(where) is not { } nodes)
                return;
            foreach (var node in nodes)
                if (Shared.Nodes.TryGetSlot(node, out int slot) && !Shared.IsComputed(slot))
                    EmitShared(il, node, slot);
        }

        /// <summary>Computes a shared node into its local.</summary>
        /// <param name="il">The kernel's IL stream; nothing is left on its stack.</param>
        /// <param name="node">The node.</param>
        /// <param name="slot">Its number.</param>
        private void EmitShared(ILGenerator il, NDExpr node, int slot)
        {
            node.EmitScalar(il, this);
            Shared!.Store(il, slot, DirectILKernelGenerator.GetClrType(TypeOf(node)));
        }

        /// <summary>The CLR type of the vector a node of dtype <paramref name="t"/> leaves on the stack, which its local must
        /// have: its own container in mixed-width mode; otherwise a full vector, of the lane for a mask and of its own dtype
        /// for a value.</summary>
        /// <param name="t">The node's dtype.</param>
        /// <returns>A closed <c>Vector128</c> / <c>Vector256</c> / <c>Vector512</c> type.</returns>
        private Type VectorTypeOf(NPTypeCode t)
        {
            if (MixedWidth)
                return VectorMethodCache.V(ContainerBits(t), DirectILKernelGenerator.GetClrType(t));
            var element = t == NPTypeCode.Boolean ? VectorLaneType : t;
            return DirectILKernelGenerator.GetVectorType(DirectILKernelGenerator.GetSimdLaneType(element));
        }

        /// <summary>Emits the current value of input <paramref name="index"/>: a parameter's local, or its iterator operand.</summary>
        /// <param name="il">The kernel's IL stream; the value, or its vector, is left on its stack.</param>
        /// <param name="index">The input index (the <see cref="InputNode"/> index).</param>
        internal void EmitInput(ILGenerator il, int index)
        {
            if (InputParams is not null && InputParams[index] >= 0)
            {
                il.Emit(OpCodes.Ldloc, ParamLocals![InputParams[index]]);
                return;
            }

            int operand = InputSlots is null ? index : InputSlots[index];
            if (Operand is null)
                il.Emit(OpCodes.Ldloc, InputLocals[operand]);
            else
                Operand(operand);
        }

        /// <summary>
        /// The dtype this node computes at: its typing-pass entry in NumPy
        /// mode, or the uniform <see cref="OutputType"/> in legacy mode.
        /// </summary>
        internal NPTypeCode TypeOf(NDExpr node)
            => NodeTypes is null
                ? OutputType
                : NodeTypes.TryGetValue(node, out var t)
                    ? t
                    : throw new InvalidOperationException(
                        $"NDExpr typing pass produced no dtype for node {node.GetType().Name} — typing/emission mismatch.");
    }

    // =========================================================================
    // Node: Input(i) — reference operand i
    // =========================================================================

    public sealed partial class InputNode : NDExpr
    {
        private readonly int _index;

        /// <summary>A leaf that stands for operand <paramref name="index"/> of the evaluation.</summary>
        /// <param name="index">The 0-based position in the operand list.</param>
        /// <exception cref="ArgumentOutOfRangeException"><paramref name="index"/> is negative. One past the operand list is only
        /// found when the tree is typed: the leaf does not know the list.</exception>
        public InputNode(int index) : base(NDExprContent.Input)
        {
            if (index < 0) throw new ArgumentOutOfRangeException(nameof(index));
            _index = index;
        }

        // `new`: the leaf's input index hides the inherited factory NDExpr.Index (np.strings.index), which is a static
        // method of the base class and never called through a leaf.
        internal new int Index => _index;

        /// <inheritdoc/>
        internal override bool HasSimd => true;

        /// <summary>Refuses a leaf that stands for an operand the compile was not given.</summary>
        /// <param name="inputs">The number of operands it was given.</param>
        /// <exception cref="InvalidOperationException">The leaf's position is past them.</exception>
        internal void ThrowIfPast(int inputs) => ThrowIfPast(_index, inputs);

        /// <summary><see cref="ThrowIfPast(int)"/> for a leaf known by its position.</summary>
        /// <param name="position">The position the leaf names.</param>
        /// <param name="inputs">The number of operands.</param>
        /// <exception cref="InvalidOperationException">The position is past them.</exception>
        internal static void ThrowIfPast(int position, int inputs)
        {
            if (position >= inputs)
                throw new InvalidOperationException(
                    string.Create(CultureInfo.InvariantCulture, $"Input({position}) out of range; compile provided {inputs} inputs."));
        }

        /// <inheritdoc/>
        /// <exception cref="InvalidOperationException">The leaf stands for an operand past the list.</exception>
        public override void EmitScalar(ILGenerator il, NDExprCompileContext ctx)
        {
            ThrowIfPast(ctx.InputTypes.Length);

            // An iterator operand's element, or a parameter's once-loaded local (a 0-d
            // array np.evaluate hoisted into the aux block) — the node cannot tell the two apart.
            ctx.EmitInput(il, _index);
            // Leave this node's resolved dtype on the stack. Legacy mode
            // resolves every node to OutputType (auto-promote at load);
            // NumPy mode resolves to the operand's native dtype, so parents
            // convert at their edges instead.
            var inType = ctx.InputTypes[_index];
            DirectILKernelGenerator.EmitConvertTo(il, inType, ctx.TypeOf(this));
        }

        /// <inheritdoc/>
        /// <exception cref="InvalidOperationException">The leaf stands for an operand past the list.</exception>
        public override void EmitVector(ILGenerator il, NDExprCompileContext ctx)
        {
            ThrowIfPast(ctx.InputTypes.Length);

            // The loop delivers this input's vector in the representation the plan chose:
            // the shared Vector<lane(W)> (uniform v2 — a bool operand is its lane mask), or
            // the input's OWN-dtype, possibly partial, vector in mixed-width mode. Any conversion
            // to the CONSUMING node's dtype happens at that parent's edge (EmitVectorChildAs), never
            // here — a leaf read twice by nodes of different dtypes widens per edge. A parameter's
            // local likewise holds its prologue-built broadcast vector.
            ctx.EmitInput(il, _index);
        }

        /// <inheritdoc/>
        internal override void WriteNode(StringBuilder sb, NDExprSignature nodes)
            => sb.Append("In[").Append(_index).Append(']');
    }

    // =========================================================================
    // Node: Constant
    // =========================================================================

    /// <summary>
    /// The CLR spelling of a literal, which decides its NEP50 behaviour. NumPy tells a Python
    /// literal (weak: adopts the dtype of the array it meets) from a NumPy scalar (strong: a full
    /// promotion participant); C# has no such split, so NumSharp maps it by TYPE, the same house
    /// rule <c>np.r_</c> and <c>np.select</c> use: <c>bool</c>, the integer primitives, <c>float</c>/
    /// <c>double</c> and <c>Complex</c> are the Python literals (weak); <c>Half</c>, <c>decimal</c>
    /// and <c>char</c> — which have no Python literal — are strong. A <c>ulong</c> above
    /// <c>long.MaxValue</c> is still a Python int, but only <c>uint64</c> can carry it (NumPy:
    /// <c>np.uint64(1) + 2**64-1</c> is uint64; <c>np.int64(1) + 2**64-1</c> raises OverflowError).
    /// </summary>
    internal enum NDExprLiteralKind : byte
    {
        Bool,      // weak — Python bool
        Int,       // weak — Python int (fits long)
        UInt64,    // weak — Python int above long.MaxValue (default dtype uint64)
        Float,     // weak — Python float
        Complex,   // weak — Python complex
        Half,      // strong — np.float16 scalar (no Python literal)
        Decimal,   // strong — NumSharp-only dtype
        Char,      // strong — NumSharp-only dtype
    }

    public sealed partial class ConstNode : NDExpr
    {
        private readonly NDExprLiteralKind _kind;
        private readonly NPTypeCode _own;              // the dtype of the C# type it was written with
        private readonly long _i;                      // Bool (0/1) / Int / Char (code unit)
        private readonly ulong _u;                     // UInt64
        private readonly double _f;                    // Float / Half (exact as double)
        private readonly System.Numerics.Complex _c;   // Complex
        private readonly decimal _m;                   // Decimal

        /// <summary>A literal of one C# type (<see cref="NDExpr.Const(double)"/> says what the types mean).</summary>
        /// <param name="v">The value.</param>
        public ConstNode(double v) : this(NDExprLiteralKind.Float, NPTypeCode.Double) { _f = v; }

        /// <inheritdoc cref="ConstNode(double)"/>
        public ConstNode(float v) : this(NDExprLiteralKind.Float, NPTypeCode.Single) { _f = v; }

        /// <inheritdoc cref="ConstNode(double)"/>
        public ConstNode(long v) : this(v, NPTypeCode.Int64) { }

        /// <inheritdoc cref="ConstNode(double)"/>
        /// <remarks>C#'s int is Python's int, whose own dtype is int64.</remarks>
        public ConstNode(int v) : this(v, NPTypeCode.Int64) { }

        /// <inheritdoc cref="ConstNode(double)"/>
        public ConstNode(uint v) : this(v, NPTypeCode.UInt32) { }

        /// <inheritdoc cref="ConstNode(double)"/>
        public ConstNode(short v) : this(v, NPTypeCode.Int16) { }

        /// <inheritdoc cref="ConstNode(double)"/>
        public ConstNode(ushort v) : this(v, NPTypeCode.UInt16) { }

        /// <inheritdoc cref="ConstNode(double)"/>
        public ConstNode(sbyte v) : this(v, NPTypeCode.SByte) { }

        /// <inheritdoc cref="ConstNode(double)"/>
        public ConstNode(byte v) : this(v, NPTypeCode.Byte) { }

        /// <inheritdoc cref="ConstNode(double)"/>
        public ConstNode(ulong v) : this(v <= long.MaxValue ? NDExprLiteralKind.Int : NDExprLiteralKind.UInt64, NPTypeCode.UInt64)
        {
            // A Python int is one kind; only its VALUE decides whether int64 can hold it.
            if (_kind == NDExprLiteralKind.Int) _i = (long)v;
            else _u = v;
            _f = v;
        }

        /// <inheritdoc cref="ConstNode(double)"/>
        public ConstNode(bool v) : this(NDExprLiteralKind.Bool, NPTypeCode.Boolean) { _i = v ? 1 : 0; _f = _i; }

        /// <inheritdoc cref="ConstNode(double)"/>
        public ConstNode(System.Numerics.Complex v) : this(NDExprLiteralKind.Complex, NPTypeCode.Complex) { _c = v; _f = v.Real; }

        /// <inheritdoc cref="ConstNode(double)"/>
        public ConstNode(Half v) : this(NDExprLiteralKind.Half, NPTypeCode.Half) { _f = (double)v; }

        /// <inheritdoc cref="ConstNode(double)"/>
        public ConstNode(decimal v) : this(NDExprLiteralKind.Decimal, NPTypeCode.Decimal) { _m = v; _f = (double)v; }

        /// <inheritdoc cref="ConstNode(double)"/>
        public ConstNode(char v) : this(NDExprLiteralKind.Char, NPTypeCode.Char) { _i = v; _f = v; }

        /// <summary>An integer literal written with a certain C# type.</summary>
        /// <param name="v">The value.</param>
        /// <param name="own">The type's dtype.</param>
        private ConstNode(long v, NPTypeCode own) : this(NDExprLiteralKind.Int, own) { _i = v; _f = v; }

        /// <summary>What the constructors share; each then sets the value.</summary>
        /// <param name="kind">How the literal is typed.</param>
        /// <param name="own">The dtype of its C# type.</param>
        private ConstNode(NDExprLiteralKind kind, NPTypeCode own) : base(NDExprContent.Nothing)
        {
            _kind = kind;
            _own = own;
        }

        internal NDExprLiteralKind Kind => _kind;

        /// <summary>The dtype of the C# type the literal was written with: what a weak one is beside an array of a lower kind, where
        /// it has no dtype to adopt (<see cref="NDExprTypeRules.PromoteUfunc"/>).</summary>
        internal NPTypeCode Own => _own;

        /// <summary>True for a Python-int literal that fits <c>long</c> (the negative-exponent check reads <see cref="IntegerValue"/>).</summary>
        internal bool IsIntegerLiteral => _kind == NDExprLiteralKind.Int;
        internal long IntegerValue => _i;
        internal double FloatValue => _f;

        /// <summary>Whether the literal is a NaN, or a complex number with a NaN part.</summary>
        internal bool HoldsNaN => _kind == NDExprLiteralKind.Complex
            ? double.IsNaN(_c.Real) || double.IsNaN(_c.Imaginary)
            : double.IsNaN(_f);

        /// <summary>Strong literals (Half / decimal / char) participate in promotion as a 0-d array of that dtype.</summary>
        internal bool IsStrong => _kind == NDExprLiteralKind.Half || _kind == NDExprLiteralKind.Decimal || _kind == NDExprLiteralKind.Char;

        internal NPTypeCode StrongType => _kind switch
        {
            NDExprLiteralKind.Half => NPTypeCode.Half,
            NDExprLiteralKind.Decimal => NPTypeCode.Decimal,
            NDExprLiteralKind.Char => NPTypeCode.Char,
            _ => throw new InvalidOperationException($"{_kind} literal is weak — it has no fixed dtype."),
        };

        /// <summary>
        ///     The Python scalar's <c>.real</c> as a new weak literal: an int (a bool's is the int 1 or 0) is itself, a
        ///     float itself (sign and NaN bits kept), a complex its real part as a float.
        /// </summary>
        /// <returns>A fresh node, never this one: one node at two places of a tree is typed once.</returns>
        /// <exception cref="InvalidOperationException">A strong literal (float16, decimal, char): its <c>.real</c> keeps
        ///     its dtype and is computed by a node.</exception>
        internal ConstNode RealPart() => _kind switch
        {
            NDExprLiteralKind.Bool => new ConstNode(_i),
            NDExprLiteralKind.Int or NDExprLiteralKind.UInt64 or NDExprLiteralKind.Float => Copy(),
            NDExprLiteralKind.Complex => new ConstNode(_c.Real),
            _ => throw new InvalidOperationException($"a {_kind} literal is strong: its real part is a node."),
        };

        /// <summary>
        ///     The Python scalar's <c>.imag</c> as a new weak literal: an int's (and a bool's) is the int 0, a float's the
        ///     float +0.0, a complex's its imaginary part as a float (a -0.0 kept).
        /// </summary>
        /// <returns>A fresh node.</returns>
        /// <exception cref="InvalidOperationException">A strong literal (float16, decimal, char).</exception>
        internal ConstNode ImagPart() => _kind switch
        {
            NDExprLiteralKind.Int or NDExprLiteralKind.Bool or NDExprLiteralKind.UInt64 => new ConstNode(0L),
            NDExprLiteralKind.Float => new ConstNode(0.0),
            NDExprLiteralKind.Complex => new ConstNode(_c.Imaginary),
            _ => throw new InvalidOperationException($"a {_kind} literal is strong: its imaginary part is a node."),
        };

        /// <inheritdoc/>
        internal override bool HasSimd => true;

        public override void EmitScalar(ILGenerator il, NDExprCompileContext ctx)
        {
            EmitLoadTyped(il, ctx.TypeOf(this));
        }

        public override void EmitVector(ILGenerator il, NDExprCompileContext ctx)
        {
            var t = ctx.TypeOf(this);
            if (t == NPTypeCode.Boolean && !ctx.ByteMode)
            {
                // A Boolean-typed literal in W-mode is a constant lane mask.
                if (AsDouble() != 0.0 || (_kind == NDExprLiteralKind.Complex && _c != System.Numerics.Complex.Zero))
                    NDExprVec.EmitAllBitsSet(il, ctx.VectorLaneType);
                else
                    NDExprVec.EmitZero(il, ctx.VectorLaneType);
                return;
            }

            if (t == NPTypeCode.Half)
            {
                // The f16 tree's lane is Vector256<ushort> of raw f16 bits, so a Half literal broadcasts
                // its bit pattern — computed as (Half)AsDouble(), the SAME narrow EmitLoadTyped's scalar
                // Half case runs — rather than a Half struct (which Vector256.Create(ushort) can't take).
                ushort bits = System.BitConverter.HalfToUInt16Bits((Half)AsDouble());
                il.Emit(OpCodes.Ldc_I4, (int)bits);
                il.Emit(OpCodes.Conv_U2);
                DirectILKernelGenerator.EmitVectorCreate(il, NPTypeCode.Half);   // Vector256.Create(ushort)
                return;
            }

            // The literal's container follows its ADOPTED dtype: the full lane vector in uniform
            // mode (ContainerBits == VectorBits there, so this is the pre-P5.2 emission verbatim),
            // or the partial Vector128 of a half-lane dtype in mixed-width mode (e.g. the int32 `2`
            // of `i4*2+f8` — the parent's edge widens the PRODUCT, never the literal).
            EmitLoadTyped(il, t);
            DirectILKernelGenerator.EmitVectorCreateAt(il, t, ctx.ContainerBits(t));
        }

        // ---- the literal's value in the widest carrier of each family --------------------

        /// <summary>The value as an integer (truncating a float literal toward zero, like NumPy's int cast of an adopted float).</summary>
        private long AsInt64() => _kind switch
        {
            NDExprLiteralKind.UInt64 => unchecked((long)_u),
            NDExprLiteralKind.Float or NDExprLiteralKind.Half => (long)_f,
            NDExprLiteralKind.Decimal => (long)_m,
            NDExprLiteralKind.Complex => (long)_c.Real,
            _ => _i,
        };

        private double AsDouble() => _kind switch
        {
            NDExprLiteralKind.UInt64 => _u,
            NDExprLiteralKind.Decimal => (double)_m,
            NDExprLiteralKind.Complex => _c.Real,
            _ => _f,
        };

        private decimal AsDecimal() => _kind switch
        {
            NDExprLiteralKind.Decimal => _m,
            NDExprLiteralKind.UInt64 => _u,
            NDExprLiteralKind.Int or NDExprLiteralKind.Bool or NDExprLiteralKind.Char => _i,
            NDExprLiteralKind.Complex => (decimal)_c.Real,
            _ => (decimal)_f,
        };

        private System.Numerics.Complex AsComplex() => _kind switch
        {
            NDExprLiteralKind.Complex => _c,
            _ => new System.Numerics.Complex(AsDouble(), 0.0),
        };

        /// <summary>
        ///     Pushes a complex literal as NumPy's complex64 value: a <see cref="System.Numerics.Complex"/> whose parts are
        ///     rounded to float32 (overflow to infinity), as <c>CFLOAT_setitem</c> packs a Python complex. Used where the
        ///     literal meets a float16 / float32 operand in a comparison (<see cref="ComparisonNode"/>).
        /// </summary>
        /// <param name="il">The IL stream.</param>
        /// <exception cref="InvalidOperationException">The literal is not a complex one — a caller bug.</exception>
        internal void EmitLoadComplex64(ILGenerator il)
        {
            if (_kind != NDExprLiteralKind.Complex)
                throw new InvalidOperationException($"EmitLoadComplex64 needs a complex literal, not a {_kind} one.");
            il.Emit(OpCodes.Ldc_R8, (double)(float)_c.Real);
            il.Emit(OpCodes.Ldc_R8, (double)(float)_c.Imaginary);
            il.Emit(OpCodes.Newobj, typeof(System.Numerics.Complex).GetConstructor(new[] { typeof(double), typeof(double) })
                ?? throw new MissingMethodException(typeof(System.Numerics.Complex).FullName, ".ctor(double,double)"));
        }

        /// <summary>
        /// Pushes the literal as a complex number whose parts, where they are 1, 0 or -0, the JIT does not know the value of
        /// (<see cref="DirectILKernelGenerator.EmitHiddenLiteral"/>): an operand of complex arithmetic.
        /// </summary>
        /// <param name="il">The IL stream.</param>
        internal void EmitLoadComplexHidden(ILGenerator il)
        {
            var z = AsComplex();
            foreach (double part in new[] { z.Real, z.Imaginary })
            {
                if (part is 0 or 1)
                    DirectILKernelGenerator.EmitHiddenLiteral(il, NPTypeCode.Double, part);
                else
                    il.Emit(OpCodes.Ldc_R8, part);
            }

            il.Emit(OpCodes.Newobj, typeof(System.Numerics.Complex).GetConstructor(new[] { typeof(double), typeof(double) })
                ?? throw new MissingMethodException(typeof(System.Numerics.Complex).FullName, ".ctor(double,double)"));
        }

        /// <summary>Push the literal as a value of <paramref name="target"/> (its adopted / resolved dtype).</summary>
        internal void EmitLoadTyped(ILGenerator il, NPTypeCode target)
        {
            switch (target)
            {
                case NPTypeCode.Single:
                    il.Emit(OpCodes.Ldc_R4, (float)AsDouble());
                    return;
                case NPTypeCode.Double:
                    il.Emit(OpCodes.Ldc_R8, AsDouble());
                    return;
                case NPTypeCode.Int64:
                case NPTypeCode.UInt64:
                    il.Emit(OpCodes.Ldc_I8, AsInt64());
                    return;
                case NPTypeCode.Boolean:
                    // A bool's numeric value is exactly 0 or 1 (NumPy: bool(x) of a nonzero literal is True).
                    il.Emit(AsDouble() != 0.0 || (_kind == NDExprLiteralKind.Complex && _c != System.Numerics.Complex.Zero)
                        ? OpCodes.Ldc_I4_1 : OpCodes.Ldc_I4_0);
                    return;
                // The IL stack holds sub-64-bit integers as int32 bit patterns — a uint32 above
                // int.MaxValue is its two's-complement image, exactly what Ldc_I4 wants. A narrower one has to be
                // in its dtype's range: what reads it from the stack (a comparison) takes all 32 bits. NumPy's typing
                // lets no other literal through; Compile's single dtype does.
                case NPTypeCode.Byte:
                    il.Emit(OpCodes.Ldc_I4, (int)unchecked((byte)AsInt64()));
                    return;
                case NPTypeCode.SByte:
                    il.Emit(OpCodes.Ldc_I4, (int)unchecked((sbyte)AsInt64()));
                    return;
                case NPTypeCode.Int16:
                    il.Emit(OpCodes.Ldc_I4, (int)unchecked((short)AsInt64()));
                    return;
                case NPTypeCode.UInt16:
                case NPTypeCode.Char:
                    il.Emit(OpCodes.Ldc_I4, (int)unchecked((ushort)AsInt64()));
                    return;
                case NPTypeCode.Int32:
                case NPTypeCode.UInt32:
                    il.Emit(OpCodes.Ldc_I4, unchecked((int)AsInt64()));
                    return;
                case NPTypeCode.Half:
                    // No Ldc for Half — load double then convert (Half consts arise from NEP50 weak
                    // adoption: f2_array + 2.5 stays f2; a strong Half literal stores its exact double).
                    il.Emit(OpCodes.Ldc_R8, AsDouble());
                    DirectILKernelGenerator.EmitConvertTo(il, NPTypeCode.Double, NPTypeCode.Half);
                    return;
                case NPTypeCode.Decimal:
                {
                    // decimal(int lo, int mid, int hi, bool isNegative, byte scale) — exact for every
                    // literal kind (an integer literal is a scale-0 decimal, a decimal literal is itself).
                    int[] bits = decimal.GetBits(AsDecimal());
                    il.Emit(OpCodes.Ldc_I4, bits[0]);
                    il.Emit(OpCodes.Ldc_I4, bits[1]);
                    il.Emit(OpCodes.Ldc_I4, bits[2]);
                    il.Emit((bits[3] & unchecked((int)0x80000000)) != 0 ? OpCodes.Ldc_I4_1 : OpCodes.Ldc_I4_0);
                    il.Emit(OpCodes.Ldc_I4, (bits[3] >> 16) & 0xFF);
                    il.Emit(OpCodes.Newobj, typeof(decimal).GetConstructor(new[] { typeof(int), typeof(int), typeof(int), typeof(bool), typeof(byte) })
                        ?? throw new MissingMethodException(typeof(decimal).FullName, ".ctor(int,int,int,bool,byte)"));
                    return;
                }
                case NPTypeCode.Complex:
                {
                    var z = AsComplex();
                    il.Emit(OpCodes.Ldc_R8, z.Real);
                    il.Emit(OpCodes.Ldc_R8, z.Imaginary);
                    il.Emit(OpCodes.Newobj, typeof(System.Numerics.Complex).GetConstructor(new[] { typeof(double), typeof(double) })
                        ?? throw new MissingMethodException(typeof(System.Numerics.Complex).FullName, ".ctor(double,double)"));
                    return;
                }
                default:
                    throw new NotSupportedException(
                        $"ConstNode cannot emit for output dtype {target}.");
            }
        }

        /// <summary>
        ///     Appends the literal's part of the kernel key: its kind, the C# type it was written with and its exact value, so two
        ///     literals that differ in any of them compile to distinct kernels (2, 2.0 and (short)2 type differently; 2m and 2 emit
        ///     differently at a Decimal target).
        /// </summary>
        /// <param name="sb">The key being built.</param>
        /// <param name="nodes">Unused: a literal reads nothing.</param>
        /// <remarks>
        ///     The kernel cache is keyed by this text, and the kernel bakes the literal into its IL, so the text must be
        ///     INJECTIVE over the values the IL can tell apart: a float is written as its 64 bits (hex), as the structural
        ///     cache compares it (<see cref="StructureEquals"/>). Text from .NET's formatter is not injective, and a collision
        ///     hands a tree another literal's kernel — a wrong result, silently: <c>ToString("R")</c> prints every NaN alike,
        ///     on the .NET 10 runtime (10.0.1) prints 2^-25 and the double below it as the same 16 digits, and without an
        ///     invariant culture prints <c>Complex(1.5, 2)</c> and <c>Complex(1, 5.2)</c> alike under a comma decimal separator
        ///     ("1,5,2"). A decimal's invariant text is exact and keeps its scale (1.0m and 1.00m, which emit different
        ///     constants, stay apart); an integer's digits are exact in every culture.
        /// </remarks>
        internal override void WriteNode(StringBuilder sb, NDExprSignature nodes)
        {
            sb.Append("Const").Append((int)_kind);
            if (_own is not (NPTypeCode.Int64 or NPTypeCode.Double))
                sb.Append('t').Append((int)_own);
            sb.Append('[');
            switch (_kind)
            {
                case NDExprLiteralKind.UInt64: sb.Append(_u); break;
                case NDExprLiteralKind.Complex:
                    AppendBits(sb, _c.Real);
                    sb.Append(',');
                    AppendBits(sb, _c.Imaginary);
                    break;
                case NDExprLiteralKind.Decimal: sb.Append(_m.ToString(System.Globalization.CultureInfo.InvariantCulture)); break;
                case NDExprLiteralKind.Float:
                case NDExprLiteralKind.Half: AppendBits(sb, _f); break;
                default: sb.Append(_i); break;
            }
            sb.Append(']');
        }

        /// <summary>Appends a double's 64 bits as 16 hex digits: the exact, culture-free key text of a float literal.</summary>
        /// <param name="sb">The key being built.</param>
        /// <param name="value">The value (every NaN payload and both zeros keep their own text).</param>
        private static void AppendBits(StringBuilder sb, double value)
            => sb.Append(BitConverter.DoubleToInt64Bits(value).ToString("X16", System.Globalization.CultureInfo.InvariantCulture));
    }

    // =========================================================================
    // Node: Binary op
    // =========================================================================

    public sealed partial class BinaryNode : NDExpr
    {
        private readonly BinaryOp _op;
        private readonly NDExpr _left;
        private readonly NDExpr _right;

        public BinaryNode(BinaryOp op, NDExpr left, NDExpr right)
        {
            _op = op;
            _left = Reads(left, nameof(left));
            _right = Reads(right, nameof(right));
        }

        /// <inheritdoc/>
        internal override bool HasSimd => IsSimdOp(_op);

        // Must match DirectILKernelGenerator.EmitVectorOperation's supported set.
        // Mod, Power, FloorDivide, ATan2 are scalar-only.
        private static bool IsSimdOp(BinaryOp op)
            => op == BinaryOp.Add || op == BinaryOp.Subtract ||
               op == BinaryOp.Multiply || op == BinaryOp.Divide ||
               op == BinaryOp.BitwiseAnd || op == BinaryOp.BitwiseOr ||
               op == BinaryOp.BitwiseXor;

        public override void EmitScalar(ILGenerator il, NDExprCompileContext ctx)
        {
            var my = ctx.TypeOf(this);
            if (TryEmitPower(il, ctx, my))
                return;
            foreach (var operand in new[] { _left, _right })
            {
                if (TryEmitIdentity(il, operand, my))
                    continue;
                ctx.EmitScalar(il, operand);
                DirectILKernelGenerator.EmitConvertTo(il, ctx.TypeOf(operand), my);
            }

            // NumPy's bool loops: add(bool,bool) is logical OR, multiply is
            // logical AND. The generic Add opcode would store byte 2 for
            // True+True, which is not a valid bool.
            if (my == NPTypeCode.Boolean && _op == BinaryOp.Add)
            {
                il.Emit(OpCodes.Or);
                return;
            }

            if (my == NPTypeCode.Boolean && _op == BinaryOp.Multiply)
            {
                il.Emit(OpCodes.And);
                return;
            }

            // NumPy's integer power loops refuse a negative exponent PER ELEMENT ("Integers to
            // negative integer powers are not allowed."), a literal one too: an empty base has no
            // element to refuse, and a masked call only those the mask selects.
            if (_op == BinaryOp.Power && NDExprTypeRules.IsSignedInteger(my))
                EmitNegativeExponentGuard(il, my);

            DirectILKernelGenerator.EmitScalarOperation(il, _op, my, NaNOrder(ctx));
            EmitNormalizeNarrowInt(il, my);
        }

        /// <summary>
        /// Which NaN this node has to keep. The unfused NumPy chain runs it as an elementwise ufunc: float add and multiply keep
        /// the SECOND operand's when both are NaN, whatever order RyuJIT gives the instruction, and pinning that costs a
        /// comparison and a mask per vector. Nothing has to be pinned when at most one NaN can come in.
        /// </summary>
        /// <param name="ctx">The compile context holding the per-node dtypes.</param>
        /// <returns><see cref="NaNOperandOrder.Unpinned"/> for an operand that is never NaN (a literal but NaN itself, an integer,
        /// a bool), or one node read twice; NumPy's order otherwise.</returns>
        private NaNOperandOrder NaNOrder(NDExprCompileContext ctx)
        {
            return ReferenceEquals(_left, _right) || NeverNaN(_left) || NeverNaN(_right)
                ? NaNOperandOrder.Unpinned
                : NaNOperandOrder.NumPyUfunc;

            bool NeverNaN(NDExpr operand)
                => operand is ConstNode literal
                    ? !literal.HoldsNaN
                    : ctx.NodeTypes is not null && (ctx.TypeOf(operand) == NPTypeCode.Boolean || NDExprTypeRules.IsIntegerKind(ctx.TypeOf(operand)));
        }

        /// <summary>
        /// Emits an operand that leaves every number as it is, the literal of <c>x * 1</c>, <c>x / 1</c>, <c>x - 0</c> and
        /// <c>x + -0.0</c>, so that the JIT cannot drop the operation: NumPy's instruction runs, and makes a signaling NaN quiet.
        /// </summary>
        /// <param name="il">The kernel's IL stream; the value at <paramref name="my"/> is left on its stack.</param>
        /// <param name="operand">One of this node's operands.</param>
        /// <param name="my">This node's dtype.</param>
        /// <returns>False, with nothing emitted, for every other operand.</returns>
        private bool TryEmitIdentity(ILGenerator il, NDExpr operand, NPTypeCode my)
        {
            if (operand is not ConstNode literal)
                return false;
            if (my == NPTypeCode.Complex)
            {
                // A real literal's imaginary part is 0, so z - 1 holds im - 0.
                literal.EmitLoadComplexHidden(il);
                return true;
            }

            if (!NDExprVec.IsFloatLane(my) || literal.Kind == NDExprLiteralKind.Complex)
                return false;
            double value = literal.FloatValue;
            bool zero = value == 0, negative = double.IsNegative(value), right = ReferenceEquals(operand, _right);
            if (!(_op switch
                {
                    BinaryOp.Multiply => value == 1,
                    BinaryOp.Divide => value == 1 && right,
                    BinaryOp.Subtract => zero && !negative && right,
                    BinaryOp.Add => zero && negative,
                    _ => false,
                }))
                return false;
            DirectILKernelGenerator.EmitHiddenLiteral(il, my, value);
            return true;
        }

        internal const string NegativeIntegerPowerMessage = "Integers to negative integer powers are not allowed.";

        /// <summary>
        /// Emits the check of an integer power's exponent: <see cref="ValueError"/> when it is negative, as NumPy raises it.
        /// Unsigned exponents cannot be negative and skip the guard entirely.
        /// </summary>
        /// <param name="il">The kernel's IL stream; the base and the exponent stay on its stack.</param>
        /// <param name="expType">The exponent's dtype, a signed integer.</param>
        private static void EmitNegativeExponentGuard(ILGenerator il, NPTypeCode expType)
        {
            var ok = il.DefineLabel();
            il.Emit(OpCodes.Dup);
            if (expType == NPTypeCode.Int64) il.Emit(OpCodes.Ldc_I8, 0L); else il.Emit(OpCodes.Ldc_I4_0);
            il.Emit(OpCodes.Bge, ok);
            il.Emit(OpCodes.Ldstr, NegativeIntegerPowerMessage);
            il.Emit(OpCodes.Newobj, typeof(ValueError).GetConstructor(new[] { typeof(string) })
                ?? throw new MissingMethodException(typeof(ValueError).FullName, ".ctor(string)"));
            il.Emit(OpCodes.Throw);
            il.MarkLabel(ok);
        }

        public override void EmitVector(ILGenerator il, NDExprCompileContext ctx)
        {
            var my = ctx.TypeOf(this);
            if (TryEmitPower(il, ctx, my))
                return;

            if (my == NPTypeCode.Boolean)
            {
                // NumPy's bool add / multiply are logical or / and (see EmitScalar); bitwise ops on
                // bools are the logical ops too. Byte mode runs the engine's normalized 0/1 byte ops
                // (Vector{N}<bool> arithmetic does not exist — emitting it threw NotSupportedException
                // once the SIMD block ran); W-mode combines lane masks bitwise.
                EmitVectorChildAs(il, ctx, _left, NPTypeCode.Boolean);
                EmitVectorChildAs(il, ctx, _right, NPTypeCode.Boolean);
                var logical = _op == BinaryOp.Add ? BinaryOp.BitwiseOr
                            : _op == BinaryOp.Multiply ? BinaryOp.BitwiseAnd
                            : _op;
                if (ctx.ByteMode)
                {
                    DirectILKernelGenerator.EmitVectorOperation(il, logical, NPTypeCode.Boolean);
                    return;
                }

                var clr = DirectILKernelGenerator.GetClrType(ctx.VectorLaneType);
                switch (logical)
                {
                    case BinaryOp.BitwiseOr: NDExprVec.EmitOr(il, clr); return;
                    case BinaryOp.BitwiseAnd: NDExprVec.EmitAnd(il, clr); return;
                    default: NDExprVec.EmitXor(il, clr); return;
                }
            }

            if (my == NPTypeCode.Half)
            {
                // f16 arithmetic lane: both children arrive as Vector256<ushort> (raw f16 bits, the
                // Half tree's lane). HalfArithVec256 widens to float32, runs one Avx.Add/Sub/Mul/Div,
                // and narrows (RTNE) with the operand-order NaN pin — round-to-f16 PER NODE, exactly as
                // the scalar HalfArithScalarStruct and NumPy's HALF loop (astype 'e'->'f') do, so the
                // vector body is bit-for-bit the scalar body (the vector==scalar contract).
                EmitVectorChildAs(il, ctx, _left, NPTypeCode.Half);
                EmitVectorChildAs(il, ctx, _right, NPTypeCode.Half);
                il.Emit(OpCodes.Ldc_I4, (int)_op);
                il.EmitCall(OpCodes.Call,
                    DirectILKernelGenerator.GetHelper(nameof(DirectILKernelGenerator.HalfArithVec256)), null);
                return;
            }

            // Uniform mode: my == lane, children arrive at the lane dtype (a bool child becomes
            // exact 1/0 lanes) and ContainerBits == VectorBits, so the op emission is the pre-P5.2
            // one verbatim. Mixed-width mode: children arrive at their OWN dtype and the edge
            // widens exactly; the op runs at THIS node's dtype in its own container — a half-lane
            // node at Vector128, which is what keeps e.g. an int32 multiply wrapping at int32.
            foreach (var operand in new[] { _left, _right })
            {
                if (TryEmitIdentity(il, operand, my))
                    DirectILKernelGenerator.EmitVectorCreateAt(il, my, ctx.ContainerBits(my));
                else
                    EmitVectorChildAs(il, ctx, operand, my);
            }

            // Same NaN operand order as EmitScalar, so the vector body stays bit-for-bit the scalar body.
            DirectILKernelGenerator.EmitVectorOperationAt(il, _op, my, ctx.ContainerBits(my), NaNOrder(ctx));
        }

        /// <inheritdoc/>
        internal override void WriteNode(StringBuilder sb, NDExprSignature nodes)
        {
            sb.Append(_op).Append(_exponentStandsStill ? "Still(" : "(");
            nodes.Write(_left);
            sb.Append(',');
            nodes.Write(_right);
            sb.Append(')');
        }
    }

    // =========================================================================
    // Node: Unary op
    // =========================================================================

    public sealed partial class UnaryNode : NDExpr
    {
        private readonly UnaryOp _op;
        private readonly NDExpr _child;

        public UnaryNode(UnaryOp op, NDExpr child)
        {
            _op = op;
            _child = Reads(child, nameof(child));
        }

        /// <inheritdoc/>
        internal override bool HasSimd => IsSimdUnary(_op);

        /// <inheritdoc/>
        internal override bool HasSimdAt(NPTypeCode t) => IsSimdUnaryAt(_op, t);

        // Type/runtime-aware refinement of IsSimdUnary. The rounding family binds a per-type
        // Vector{N} BCL method that exists only for float/double on a capable runtime (Floor/Ceil
        // .NET 7+, Round/Truncate .NET 9+), so its SIMD-ability depends on the element type AND the
        // running runtime — defer to the shared capability gate. This is what lets the fused path
        // vectorize Round/Truncate on .NET 9+ while (a) staying scalar on net8.0 and (b) NOT
        // crashing on integer rounding, where the typing keeps the dtype and there is no
        // Vector{N}.Floor(int) (the gate returns false -> scalar identity emit).
        // exp/log/sin/cos are likewise type+host-gated: NDFloatMath's vector overloads are float32-only and need
        // hardware FMA, so the fused path must defer to the same capability gate the direct kernel
        // uses (at f8/f2 or without FMA it stays scalar — same bits, one lane at a time).
        private static bool IsSimdUnaryAt(UnaryOp op, NPTypeCode t)
            => IsRoundingOp(op)
                ? DirectILKernelGenerator.RoundingVectorSimdAvailable(op, t)
                : (op == UnaryOp.Exp || op == UnaryOp.Log ||
                   op == UnaryOp.Sin || op == UnaryOp.Cos || op == UnaryOp.Tanh)
                    ? DirectILKernelGenerator.NumPyFloatKernelSimdAvailable(op, t)
                    // integer reciprocal is the sentinel'd C division (no vector integer divide);
                    // integer sqrt does not exist (the node types to a float tier first).
                    : op == UnaryOp.Reciprocal
                        ? (t == NPTypeCode.Single || t == NPTypeCode.Double)
                        : IsSimdUnary(op);

        // Structural SIMD set used by the type-independent HasSimd. The rounding family
        // (Floor/Ceil/Round/Truncate) is gated per type+runtime by IsSimdUnaryAt instead, so it is
        // omitted here — SupportsSimdAt is the gate the compiler actually consults.
        //
        // Positive (identity vector = a load→store copy) and Fabs (Vector.Abs, same as Abs) have a
        // proven vector body in EmitUnaryVectorOperation, and each only ever reaches a float/int SIMD
        // lane where that body is bit-identical to its scalar body: identity copies bits exactly, and
        // sign-bit-clear (Fabs=Abs) is exact incl. inf/NaN; Fabs PROMOTES int→float so the plan declines
        // the mixed-dtype tree before asking (my=float ≠ int lane), and Half is never a SIMD lane
        // (CanUseSimd(Half) is false), so a f16 tree stays scalar regardless.
        //
        // Spacing is deliberately SCALAR-ONLY: EmitVectorSpacing and the scalar SpacingD produce a
        // DIFFERENT NaN PAYLOAD at an inf/NaN input (7ff8…0001 vs C#'s fff8…0000) — both NaN, but the
        // difference surfaces bit-for-bit through composition (spacing(inf)+inf), which the fused-vs-
        // scalar metamorphic contract would flag. The scalar path is bit-exact vs NumPy for finite
        // values (NaN is tokenized by the oracle), and spacing is rare, so parity beats the SIMD win.
        private static bool IsSimdUnary(UnaryOp op)
            => op == UnaryOp.Negate || op == UnaryOp.Abs || op == UnaryOp.Fabs || op == UnaryOp.Sqrt ||
               op == UnaryOp.Square || op == UnaryOp.Reciprocal || op == UnaryOp.Positive ||
               op == UnaryOp.Deg2Rad || op == UnaryOp.Rad2Deg || op == UnaryOp.BitwiseNot;

        // Predicates leave a bool (I4 0/1) on the stack — not outputType. The wrapper
        // below converts to outputType so the factory's Stind matches.
        private static bool IsPredicateResult(UnaryOp op)
            => op == UnaryOp.IsNan || op == UnaryOp.IsFinite || op == UnaryOp.IsInf;

        // NumPy preserves integer dtypes through floor/ceil/round/trunc — the op
        // is an identity there (and Math.Floor has no integer overloads to call).
        // Rint shares Round's kernel, so it belongs to the rounding family for the SIMD gate
        // (IsSimdUnaryAt → RoundingVectorSimdAvailable) and the identity-early-returns. Those
        // early-returns fire only for an INTEGER result dtype, which Rint never has (it promotes
        // int→float), so including it here is correct AND inert on that branch — it matters only for
        // routing the SIMD-availability probe to the Vector.Round path (which Rint vectorizes through).
        private static bool IsRoundingOp(UnaryOp op)
            => op == UnaryOp.Floor || op == UnaryOp.Ceil ||
               op == UnaryOp.Round || op == UnaryOp.Rint || op == UnaryOp.Truncate;

        private static bool IsIntegerKind(NPTypeCode t)
            => t == NPTypeCode.Boolean || t == NPTypeCode.Byte || t == NPTypeCode.SByte ||
               t == NPTypeCode.Int16 || t == NPTypeCode.UInt16 || t == NPTypeCode.Char ||
               t == NPTypeCode.Int32 || t == NPTypeCode.UInt32 ||
               t == NPTypeCode.Int64 || t == NPTypeCode.UInt64;

        // NumPy's npy_cabs (hypot, positive NaN) — the engine's own complex |z| helper, which the
        // generic complex Abs emitter wraps back into a Complex(|z|, 0); np.absolute's loop is D->d.
        private static readonly System.Reflection.MethodInfo s_complexAbs =
            typeof(NumSharp.Utilities.NDComplexMath).GetMethod("Abs", new[] { typeof(System.Numerics.Complex) })
            ?? throw new MissingMethodException(typeof(NumSharp.Utilities.NDComplexMath).FullName, "Abs");

        // np.real / np.imag / np.angle over a COMPLEX child — static pass-by-value extractors so the
        // Complex already on the IL stack is consumed with one call (no local/address), mirroring the
        // s_complexAbs pattern above. Real/Imag are lane extracts (→double); Angle is atan2(im,re) (host-libm).
        private static readonly System.Reflection.MethodInfo s_complexReal =
            typeof(NumSharp.Utilities.NDComplexMath).GetMethod("RealPart", new[] { typeof(System.Numerics.Complex) })
            ?? throw new MissingMethodException(typeof(NumSharp.Utilities.NDComplexMath).FullName, "RealPart");
        private static readonly System.Reflection.MethodInfo s_complexImag =
            typeof(NumSharp.Utilities.NDComplexMath).GetMethod("ImagPart", new[] { typeof(System.Numerics.Complex) })
            ?? throw new MissingMethodException(typeof(NumSharp.Utilities.NDComplexMath).FullName, "ImagPart");
        private static readonly System.Reflection.MethodInfo s_complexAngle =
            typeof(NumSharp.Utilities.NDComplexMath).GetMethod("Angle", new[] { typeof(System.Numerics.Complex) })
            ?? throw new MissingMethodException(typeof(NumSharp.Utilities.NDComplexMath).FullName, "Angle");

        // Math.Atan2(y, x) for the REAL-input np.angle path: atan2(0, x).
        private static readonly System.Reflection.MethodInfo s_atan2 =
            typeof(System.Math).GetMethod("Atan2", new[] { typeof(double), typeof(double) })
            ?? throw new MissingMethodException(typeof(System.Math).FullName, "Atan2");

        public override void EmitScalar(ILGenerator il, NDExprCompileContext ctx)
        {
            var my = ctx.TypeOf(this);
            var childType = ctx.TypeOf(_child);

            // LogicalNot needs a special path. DirectILKernelGenerator's emit uses Ldc_I4_0+Ceq
            // which is only correct when the input value fits in I4 (Int32 and narrower).
            // For Int64/Single/Double/Decimal the types mismatch on the stack. Rewrite
            // as (x == 0) using the comparison emit, which handles all types correctly.
            // The test runs at the CHILD's dtype (NumPy: logical_not(f8) inspects f8).
            if (_op == UnaryOp.LogicalNot)
            {
                ctx.EmitScalar(il, _child);
                WhereNode.EmitPushZeroPublic(il, childType);
                DirectILKernelGenerator.EmitComparisonOperation(il, ComparisonOp.Equal, childType);
                DirectILKernelGenerator.EmitConvertTo(il, NPTypeCode.Int32, my);
                return;
            }

            // The "emit at the child's dtype, then convert the result" family: the classification
            // predicates (isnan/isinf/isfinite — NumPy inspects the input at its own dtype without
            // promoting it), the sign-bit / ±inf predicates (signbit/isposinf/isneginf, bool result),
            // and bitwise_count (a uint8 count that must NOT pre-convert the input to the output width,
            // which would truncate a wide value before counting). All leave an I4 on the stack — a 0/1
            // bool for the predicates, the int32 count for bitwise_count — which EmitConvertTo casts to
            // `my` (Boolean for the predicates, Byte for bitwise_count). Complex children of the ops
            // without a complex loop are rejected at typing, so this path only ever sees a valid dtype.
            if (IsPredicateResult(_op) || _op == UnaryOp.SignBit ||
                _op == UnaryOp.IsPosInf || _op == UnaryOp.IsNegInf || _op == UnaryOp.BitwiseCount)
            {
                ctx.EmitScalar(il, _child);
                DirectILKernelGenerator.EmitUnaryScalarOperation(il, _op, childType);
                DirectILKernelGenerator.EmitConvertTo(il, NPTypeCode.Int32, my);
                return;
            }

            // np.absolute's complex loop is `D->d`: |z| is a float64 magnitude (npy_cabs = hypot),
            // not a complex with a zero imaginary part. The engine's complex Abs emitter already
            // leaves that double on the stack, so the child is consumed at its own dtype and no
            // edge conversion applies (the typing pass resolves this node to Double).
            if (_op == UnaryOp.Abs && childType == NPTypeCode.Complex)
            {
                ctx.EmitScalar(il, _child);
                il.EmitCall(OpCodes.Call, s_complexAbs, null);   // Complex -> double (npy_cabs)
                DirectILKernelGenerator.EmitConvertTo(il, NPTypeCode.Double, my);
                return;
            }

            // np.real / np.imag / np.angle — the complex→real component extractors (NOT ufuncs, so no
            // engine kernel; handled entirely here before the generic EmitUnaryScalarOperation tail,
            // which would throw for these ops). For a COMPLEX child the value is extracted as a double
            // (real lane / imag lane / atan2(im,re)); for a REAL child the op degenerates — real is the
            // identity (dtype preserved), imag is a constant zero (the child value is NOT read), and
            // angle is atan2(0, x) computed in double then narrowed to the AngleRealTier `my`. Complex
            // never reaches the SIMD path (scalar-only), so these live only in the scalar emit.
            if (_op == UnaryOp.Real)
            {
                ctx.EmitScalar(il, _child);
                if (childType == NPTypeCode.Complex)
                {
                    il.EmitCall(OpCodes.Call, s_complexReal, null);          // Complex -> double (z.Real)
                    DirectILKernelGenerator.EmitConvertTo(il, NPTypeCode.Double, my);   // my == Double: no-op
                }
                // else: my == childType (dtype preserved), the loaded value IS the result — identity.
                return;
            }
            if (_op == UnaryOp.Imag)
            {
                if (childType == NPTypeCode.Complex)
                {
                    ctx.EmitScalar(il, _child);
                    il.EmitCall(OpCodes.Call, s_complexImag, null);          // Complex -> double (z.Imaginary)
                    DirectILKernelGenerator.EmitConvertTo(il, NPTypeCode.Double, my);   // my == Double: no-op
                }
                else
                {
                    // imag(real) is zeros_like — the result does not depend on the child value, so the
                    // child is NOT emitted (its operand pointer is still advanced by the iterator). Push
                    // a zero of the preserved dtype `my`.
                    WhereNode.EmitPushZeroPublic(il, my);
                }
                return;
            }
            if (_op == UnaryOp.Angle)
            {
                if (childType == NPTypeCode.Complex)
                {
                    ctx.EmitScalar(il, _child);
                    il.EmitCall(OpCodes.Call, s_complexAngle, null);         // Complex -> double atan2(im,re)
                    DirectILKernelGenerator.EmitConvertTo(il, NPTypeCode.Double, my);   // my == Double: no-op
                }
                else
                {
                    // atan2(0, x): 0 for x >= 0, pi for x < 0, NaN for NaN. Compute in double (the only
                    // possible outputs {+0, pi, NaN} narrow to the AngleRealTier exactly, so this matches
                    // NumPy computing arctan2 directly at that tier — the engine np.angle route).
                    il.Emit(OpCodes.Ldc_R8, 0.0);                            // y = 0
                    ctx.EmitScalar(il, _child);
                    DirectILKernelGenerator.EmitConvertTo(il, childType, NPTypeCode.Double);   // x -> double
                    il.EmitCall(OpCodes.Call, s_atan2, null);               // Math.Atan2(0, x)
                    DirectILKernelGenerator.EmitConvertTo(il, NPTypeCode.Double, my);
                }
                return;
            }

            ctx.EmitScalar(il, _child);
            DirectILKernelGenerator.EmitConvertTo(il, childType, my);

            // Identity cases at integer/bool dtypes (NumPy preserves the value).
            if (IsRoundingOp(_op) && IsIntegerKind(my))
                return;
            if (_op == UnaryOp.Abs && my == NPTypeCode.Boolean)
                return;

            // NumPy invert on bool is logical not; the raw Not opcode on the
            // I4 0/1 would produce -1/-2.
            if (_op == UnaryOp.BitwiseNot && my == NPTypeCode.Boolean)
            {
                il.Emit(OpCodes.Ldc_I4_1);
                il.Emit(OpCodes.Xor);
                return;
            }

            // Integer reciprocal is C truncating 1/x with NumPy's probed per-dtype 1/0 sentinel
            // (0x80..0 for int32/int64/uint64, 0 for every narrower type and uint32) — the same
            // table the engine's ReciprocalInteger route implements; the generic emitter's
            // double round-trip / raw div would throw or mis-sentinel.
            if (_op == UnaryOp.Reciprocal && NDExprTypeRules.IsIntegerKind(my))
            {
                il.EmitCall(OpCodes.Call, NDExprIntegerReciprocal.For(my), null);
                return;
            }

            if (_op == UnaryOp.Negate && NDExprVec.IsFloatLane(my))
            {
                DirectILKernelGenerator.EmitFusedNegate(il, my, bits: 0);
                return;
            }

            DirectILKernelGenerator.EmitUnaryScalarOperation(il, _op, my);
            // negate / invert / square / abs(int8 min) leave an unwrapped int32 for narrow ints — see BinaryNode.
            EmitNormalizeNarrowInt(il, my);
        }

        public override void EmitVector(ILGenerator il, NDExprCompileContext ctx)
        {
            var my = ctx.TypeOf(this);
            var childType = ctx.TypeOf(_child);
            var lane = ctx.VectorLaneType;

            if (my == NPTypeCode.Boolean)
            {
                EmitBooleanVector(il, ctx, childType, lane);
                return;
            }

            // my == lane: the child arrives at the lane dtype (a bool child becomes exact 1/0 lanes).
            EmitVectorChildAs(il, ctx, _child, my);
            if (IsRoundingOp(_op) && IsIntegerKind(my))
                return;                                   // floor/ceil/round/trunc are the identity on integers
            if (_op == UnaryOp.Negate && NDExprVec.IsFloatLane(my))
                DirectILKernelGenerator.EmitFusedNegate(il, my, DirectILKernelGenerator.VectorBits);
            else
                DirectILKernelGenerator.EmitUnaryVectorOperation(il, _op, my);
        }

        /// <summary>The Boolean-typed unary nodes: predicates, logical not, and the bool identities.</summary>
        private void EmitBooleanVector(ILGenerator il, NDExprCompileContext ctx, NPTypeCode childType, NPTypeCode lane)
        {
            if (ctx.ByteMode)
            {
                // Everything is a 0/1 byte vector here.
                switch (_op)
                {
                    case UnaryOp.LogicalNot:
                    case UnaryOp.BitwiseNot:
                        ctx.EmitVector(il, _child);
                        DirectILKernelGenerator.EmitUnaryVectorOperation(il, UnaryOp.LogicalNot, NPTypeCode.Boolean);
                        return;
                    case UnaryOp.IsNan:
                    case UnaryOp.IsInf:
                        il.EmitCall(OpCodes.Call, VectorMethodCache.Zero(DirectILKernelGenerator.VectorBits, typeof(byte)), null);
                        return;
                    case UnaryOp.IsFinite:
                        il.Emit(OpCodes.Ldc_I4_1);
                        DirectILKernelGenerator.EmitVectorCreate(il, NPTypeCode.Boolean);
                        return;
                    default:                              // abs / floor / ceil / trunc on bool: identity
                        ctx.EmitVector(il, _child);
                        return;
                }
            }

            // A numeric child is read at its OWN dtype — the lane W in the uniform plan, any dtype of W's
            // size in a same-width tree — and the mask it yields is retyped to W (a no-op at W): a float64
            // NaN test inside an int64-lane kernel must compare float64 lanes, not their int64 bits.
            switch (_op)
            {
                case UnaryOp.LogicalNot:
                    if (childType == NPTypeCode.Boolean)
                    {
                        ctx.EmitVector(il, _child);
                        NDExprVec.EmitNot(il, lane);
                    }
                    else
                    {
                        ctx.EmitVector(il, _child);       // value at its own dtype
                        NDExprVec.EmitIsZeroMask(il, childType);
                        NDExprVec.EmitReinterpret(il, childType, lane);
                    }
                    return;

                case UnaryOp.BitwiseNot:                  // ~bool == logical not (child is bool by the gate)
                    ctx.EmitVector(il, _child);
                    NDExprVec.EmitNot(il, lane);
                    return;

                case UnaryOp.IsNan:
                    if (!NDExprVec.IsFloatLane(childType) || childType == NPTypeCode.Boolean)
                    {
                        NDExprVec.EmitZero(il, lane);      // integers / bools are never NaN
                        return;
                    }
                    ctx.EmitVector(il, _child);
                    il.Emit(OpCodes.Dup);
                    il.EmitCall(OpCodes.Call, VectorMethodCache.Equals(DirectILKernelGenerator.VectorBits, DirectILKernelGenerator.GetClrType(childType)), null);
                    NDExprVec.EmitNot(il, childType);      // ~(x == x)
                    NDExprVec.EmitReinterpret(il, childType, lane);
                    return;

                case UnaryOp.IsInf:
                    if (!NDExprVec.IsFloatLane(childType) || childType == NPTypeCode.Boolean)
                    {
                        NDExprVec.EmitZero(il, lane);
                        return;
                    }
                    ctx.EmitVector(il, _child);
                    NDExprVec.EmitAbs(il, childType);
                    NDExprVec.EmitPositiveInfinity(il, childType);
                    il.EmitCall(OpCodes.Call, VectorMethodCache.Equals(DirectILKernelGenerator.VectorBits, DirectILKernelGenerator.GetClrType(childType)), null);
                    NDExprVec.EmitReinterpret(il, childType, lane);
                    return;

                case UnaryOp.IsFinite:
                    if (!NDExprVec.IsFloatLane(childType) || childType == NPTypeCode.Boolean)
                    {
                        NDExprVec.EmitAllBitsSet(il, lane);
                        return;
                    }
                    ctx.EmitVector(il, _child);
                    NDExprVec.EmitAbs(il, childType);
                    NDExprVec.EmitPositiveInfinity(il, childType);
                    il.EmitCall(OpCodes.Call, VectorMethodCache.LessThan(DirectILKernelGenerator.VectorBits, DirectILKernelGenerator.GetClrType(childType)), null);
                    NDExprVec.EmitReinterpret(il, childType, lane);
                    return;                                // |x| < inf: NaN lanes compare false, like np.isfinite

                default:                                   // abs / floor / ceil / trunc on a bool mask: identity
                    ctx.EmitVector(il, _child);
                    return;
            }
        }

        /// <inheritdoc/>
        internal override void WriteNode(StringBuilder sb, NDExprSignature nodes)
        {
            sb.Append(_op).Append('(');
            nodes.Write(_child);
            sb.Append(')');
        }
    }

    /// <summary>
    /// Cast node — <c>expr.astype(target)</c> in the fused tree. Wraps a child and carries the TARGET
    /// dtype (which a plain <see cref="UnaryOp"/> enum cannot, having no payload), so it is a distinct
    /// node type rather than a <see cref="UnaryNode"/>. Its result dtype is the target; the child is
    /// computed at its own dtype and converted per element with <see cref="DirectILKernelGenerator.EmitConvertTo"/>
    /// — the exact conversion the engine's casts and every other node edge already use, which is why a
    /// <c>Cast</c> is byte-for-byte <c>np.evaluate(child).astype(target)</c> for in-range values.
    /// SCALAR-ONLY for now (<see cref="CanEmitVectorV2"/> is false), deferring the widening cast lanes to
    /// Phase 5; a tree containing a <c>Cast</c> therefore runs scalar end-to-end.
    /// </summary>
    public sealed partial class CastNode : NDExpr
    {
        private readonly NDExpr _child;
        private readonly NPTypeCode _target;

        /// <summary>The whole descriptor of a TEXT target (<c>S</c> / <c>U</c> of a width, StringDType with its NA object),
        ///     which the storage lane in <see cref="_target"/> cannot name; null for a numeric target.</summary>
        private readonly DType _textTarget;

        /// <summary>Construct a cast of <paramref name="child"/> to <paramref name="target"/>.</summary>
        /// <param name="child">The sub-expression to convert.</param>
        /// <param name="target">The target element dtype.</param>
        /// <exception cref="ArgumentNullException"><paramref name="child"/> is null.</exception>
        /// <exception cref="NotSupportedException"><paramref name="target"/> is <see cref="NPTypeCode.String"/>: the storage
        ///     lane names no text class or width, so a text cast is built from its descriptor
        ///     (<see cref="NDExpr.Cast(NDExpr, DType)"/>) — the refusal <see cref="DType.From(NPTypeCode)"/> gives the lane.</exception>
        public CastNode(NDExpr child, NPTypeCode target)
        {
            _child = Reads(child, nameof(child));
            // A bare lane would reach the cast stage with no descriptor to cast to: refuse it here, with the text every
            // other lane-only dtype request gets, rather than at the first evaluation.
            if (target == NPTypeCode.String)
                throw new NotSupportedException(DType.StringLaneHasNoDType);
            _target = target;
        }

        /// <summary>
        ///     Construct a cast of <paramref name="child"/> to a dtype descriptor: a numeric one keeps only its type code (the
        ///     fused kernel's convert), a TEXT one is kept whole for the cast stage (NDExpr.Text.cs), which runs NumPy's
        ///     <c>astype</c> to exactly that class, width and NA object.
        /// </summary>
        /// <param name="child">The sub-expression to convert.</param>
        /// <param name="target">The target dtype (not null: the factory checks it).</param>
        /// <exception cref="ArgumentNullException"><paramref name="child"/> is null.</exception>
        internal CastNode(NDExpr child, DType target)
        {
            _child = Reads(child, nameof(child));
            _target = target.typecode;
            _textTarget = _target == NPTypeCode.String ? target : null;
            // A cast TO text has no kernel: only the text plan runs it, as NumPy's astype stage, so a tree over numbers alone
            // (Cast(age, "U5")) has to take that plan too.
            if (_textTarget is not null)
                Is(NDExprContent.TextFunction);
        }

        /// <summary>The target dtype this node converts to (its result dtype; <see cref="NPTypeCode.String"/> for a text
        ///     target, whose descriptor is <see cref="TextTarget"/>).</summary>
        internal NPTypeCode Target => _target;

        /// <summary>The descriptor of a text target, or null for a numeric cast.</summary>
        internal DType TextTarget => _textTarget;

        // NDComplexMath.RealPart(Complex)->double — np.astype's complex→real rule is "take the real
        // part" (with a ComplexWarning), so a complex source is reduced to its real lane BEFORE the
        // numeric convert. Static pass-by-value (a Complex on the IL stack consumed with one call).
        private static readonly System.Reflection.MethodInfo s_complexRealForCast =
            typeof(NumSharp.Utilities.NDComplexMath).GetMethod("RealPart", new[] { typeof(System.Numerics.Complex) })
            ?? throw new MissingMethodException(typeof(NumSharp.Utilities.NDComplexMath).FullName, "RealPart");

        // Scalar-only: the SIMD-widening cast lanes are Phase 5. Keeping HasSimd false is
        // consistent with CanEmitVectorV2 (the gate np.evaluate actually consults) returning false.
        /// <inheritdoc/>
        internal override bool HasSimd => false;

        public override void EmitScalar(ILGenerator il, NDExprCompileContext ctx)
        {
            var childType = ctx.TypeOf(_child);

            // Identity — nothing to convert.
            if (_target == childType)
            {
                ctx.EmitScalar(il, _child);
                return;
            }

            // astype-to-bool is a NONZERO test at the SOURCE dtype (np: 0→False, everything else incl.
            // NaN/±inf→True; complex → any-part-nonzero). EmitConvertTo's to==Boolean branch does
            // `ldc.i4.0; cgt.un`, which is a stack-type mismatch for a float/double/complex source (it
            // was only ever reached from a 0/1 Int32 at node edges — this Cast is its first float/complex
            // caller). Emit the type-correct `child != 0` via the comparison kernel instead, which leaves
            // a 0/1 the Boolean store writes as-is.
            if (_target == NPTypeCode.Boolean)
            {
                ctx.EmitScalar(il, _child);
                WhereNode.EmitPushZeroPublic(il, childType);
                DirectILKernelGenerator.EmitComparisonOperation(il, ComparisonOp.NotEqual, childType);
                return;
            }

            // complex → a NON-complex, NON-bool target: NumPy takes the REAL part (ComplexWarning), then
            // converts real→target. EmitConvertTo has no complex-source path here (it mis-handles
            // complex→int and ACCESS-VIOLATES on complex→Half), so extract the real lane to a double
            // first and let EmitConvertTo do the real→target step it already handles bit-exactly.
            if (childType == NPTypeCode.Complex)
            {
                ctx.EmitScalar(il, _child);
                il.EmitCall(OpCodes.Call, s_complexRealForCast, null);        // Complex -> double (real part)
                DirectILKernelGenerator.EmitAssignmentConversion(il, NPTypeCode.Double, _target);
                return;
            }

            // Everything else — real→real, int→int, float→int (NumPy-faithful Converts.*), any→complex,
            // real↔half — is what EmitConvertTo handles bit-exactly at node edges; decimal is the arrays' own cast.
            ctx.EmitScalar(il, _child);
            DirectILKernelGenerator.EmitAssignmentConversion(il, childType, _target);
        }

        // Never invoked: CanEmitVectorV2 returns false, so no tree containing a CastNode takes the
        // vector body. Kept as an explicit guard rather than a silent scalar fallback.
        public override void EmitVector(ILGenerator il, NDExprCompileContext ctx)
            => throw new InvalidOperationException(
                "CastNode is scalar-only (Phase 5 adds the widening cast lanes); it must not reach the vector body.");

        /// <summary>
        ///     Appends this cast to the legacy string key: the target's type code, and for a text target its whole descriptor
        ///     (NumPy's repr: the class, the width and a StringDType's NA object), since <c>Cast(x, "U5")</c> and
        ///     <c>Cast(x, "U3")</c> share the lane but not the result.
        /// </summary>
        /// <param name="sb">The key under construction.</param>
        /// <param name="nodes">Writes the operand.</param>
        internal override void WriteNode(StringBuilder sb, NDExprSignature nodes)
        {
            sb.Append("cast").Append((int)_target);
            if (_textTarget is not null)
                sb.Append('[').Append(_textTarget.ToString(true)).Append(']');
            sb.Append('(');
            nodes.Write(_child);
            sb.Append(')');
        }
    }

    /// <summary>
    /// Round-to-decimals node — <c>np.round(x, decimals)</c> with <c>decimals != 0</c> (the
    /// <c>decimals == 0</c> case is the plain <see cref="UnaryOp.Round"/> node, so the factory only
    /// builds a <c>RoundNode</c> for a nonzero <c>decimals</c>, which is baked into the node and folded
    /// into its identity). A DTYPE-PRESERVING port of NumPy's <c>PyArray_Round</c>: it composes
    /// <c>op2(rint(op1(x, f)), f)</c> with <c>f = 10^|decimals|</c> (mul→div for positive decimals,
    /// div→mul for negative), at the input's own float dtype for a float/complex child, at float64 (then
    /// cast back, wrapping) for an integer child with negative decimals, and as the identity for an
    /// integer child with positive decimals. Scalar-only (<see cref="CanEmitVectorV2"/> false) — the
    /// multi-step composition's SIMD form is deferred.
    /// </summary>
    public sealed partial class RoundNode : NDExpr
    {
        private readonly NDExpr _child;
        private readonly int _decimals;   // guaranteed != 0 (the factory routes 0 to UnaryOp.Round)

        /// <summary>Construct <c>round(child, decimals)</c>; <paramref name="decimals"/> must be nonzero.</summary>
        /// <param name="child">The sub-expression to round.</param>
        /// <param name="decimals">The number of decimal places (nonzero).</param>
        /// <exception cref="ArgumentNullException"><paramref name="child"/> is null.</exception>
        public RoundNode(NDExpr child, int decimals)
        {
            _child = Reads(child, nameof(child));
            _decimals = decimals;
        }

        /// <summary>The decimals this node rounds to (part of its program identity).</summary>
        internal int Decimals => _decimals;

        // NDComplexMath.RealPart/ImagPart(Complex)->double and the Complex(double,double) ctor — the
        // complex child is rounded LANE BY LANE at float64 (its real/imag parts are float64), then
        // reassembled, matching NumPy's `arr.real = a.real.round(); arr.imag = a.imag.round()`.
        private static readonly System.Reflection.MethodInfo s_realPart =
            typeof(NumSharp.Utilities.NDComplexMath).GetMethod("RealPart", new[] { typeof(System.Numerics.Complex) })
            ?? throw new MissingMethodException(typeof(NumSharp.Utilities.NDComplexMath).FullName, "RealPart");
        private static readonly System.Reflection.MethodInfo s_imagPart =
            typeof(NumSharp.Utilities.NDComplexMath).GetMethod("ImagPart", new[] { typeof(System.Numerics.Complex) })
            ?? throw new MissingMethodException(typeof(NumSharp.Utilities.NDComplexMath).FullName, "ImagPart");
        private static readonly System.Reflection.ConstructorInfo s_complexCtor =
            typeof(System.Numerics.Complex).GetConstructor(new[] { typeof(double), typeof(double) })
            ?? throw new MissingMethodException(typeof(System.Numerics.Complex).FullName, ".ctor(double,double)");
        private static readonly System.Reflection.MethodInfo s_floatToHalf =
            typeof(Half).GetMethod("op_Explicit", new[] { typeof(float) })
            ?? throw new MissingMethodException(typeof(Half).FullName, "op_Explicit(float)");

        /// <inheritdoc/>
        internal override bool HasSimd => false;

        // NumPy's power_of_ten (calculation.c): a small exact table for n < 9, then 1e9 multiplied by
        // 10 exactly (n-9) more times — reproduced so `f` is bit-identical to NumPy's (Math.Pow(10,n)
        // can be 1 ULP off, and f is applied then un-applied, so the error would not fully cancel).
        // n is always the NON-negative magnitude |decimals|.
        private static readonly double[] s_p10 = { 1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8 };
        private static double PowerOfTen(int n)
        {
            if (n < 9)
                return s_p10[n];
            double ret = 1e9;
            for (int k = 9; k < n; k++)
                ret *= 10.0;
            return ret;
        }

        // The 8 integer widths + Char (NOT bool — a bool child with decimals != 0 throws at typing).
        private static bool IsIntType(NPTypeCode t)
            => t == NPTypeCode.Byte || t == NPTypeCode.SByte ||
               t == NPTypeCode.Int16 || t == NPTypeCode.UInt16 || t == NPTypeCode.Char ||
               t == NPTypeCode.Int32 || t == NPTypeCode.UInt32 ||
               t == NPTypeCode.Int64 || t == NPTypeCode.UInt64;

        // Push the constant f (a double) onto the stack at working dtype w (Double / Single / Half only —
        // integer/decimal children round via the Double bridge, so w is never those here).
        private static void EmitPushConst(ILGenerator il, double f, NPTypeCode w)
        {
            switch (w)
            {
                case NPTypeCode.Double: il.Emit(OpCodes.Ldc_R8, f); break;
                case NPTypeCode.Single: il.Emit(OpCodes.Ldc_R4, (float)f); break;
                case NPTypeCode.Half: il.Emit(OpCodes.Ldc_R4, (float)f); il.EmitCall(OpCodes.Call, s_floatToHalf, null); break;
                default: throw new InvalidOperationException($"RoundNode constant push unsupported for {w}.");
            }
        }

        // Given a value of dtype w on the stack, leave `op2(rint(op1(value, f)), f)` (dtype w). This IS
        // NumPy's PyArray_Round inner sequence at precision w: multiply→rint→divide (decimals > 0) or
        // divide→rint→multiply (decimals < 0), reusing the SAME per-element multiply/divide (BinaryNode)
        // and rint (UnaryOp.Round) emitters the engine's own ufuncs use.
        private void EmitRoundSequence(ILGenerator il, NPTypeCode w)
        {
            double f = PowerOfTen(System.Math.Abs(_decimals));
            var op1 = _decimals > 0 ? BinaryOp.Multiply : BinaryOp.Divide;
            var op2 = _decimals > 0 ? BinaryOp.Divide : BinaryOp.Multiply;
            EmitPushConst(il, f, w);
            DirectILKernelGenerator.EmitScalarOperation(il, op1, w);        // value op1 f
            DirectILKernelGenerator.EmitUnaryScalarOperation(il, UnaryOp.Round, w);   // rint (banker's)
            EmitPushConst(il, f, w);
            DirectILKernelGenerator.EmitScalarOperation(il, op2, w);        // (rinted) op2 f
        }

        public override void EmitScalar(ILGenerator il, NDExprCompileContext ctx)
        {
            var ct = ctx.TypeOf(_child);
            var my = ctx.TypeOf(this);   // == ct (dtype-preserving); bool threw at typing.

            // Complex: round each float64 lane and reassemble (NumPy rounds .real and .imag separately).
            if (ct == NPTypeCode.Complex)
            {
                ctx.EmitScalar(il, _child);
                var zloc = il.DeclareLocal(typeof(System.Numerics.Complex));
                il.Emit(OpCodes.Stloc, zloc);
                il.Emit(OpCodes.Ldloc, zloc); il.EmitCall(OpCodes.Call, s_realPart, null);   // -> double (real)
                EmitRoundSequence(il, NPTypeCode.Double);
                il.Emit(OpCodes.Ldloc, zloc); il.EmitCall(OpCodes.Call, s_imagPart, null);   // -> double (imag)
                EmitRoundSequence(il, NPTypeCode.Double);
                il.Emit(OpCodes.Newobj, s_complexCtor);                                       // new Complex(rr, ri)
                return;
            }

            // Integer / char with POSITIVE decimals: the identity (no fractional part — and no float
            // round-trip, so a huge int64 is untouched). Result dtype = the integer dtype.
            if (IsIntType(ct) && _decimals > 0)
            {
                ctx.EmitScalar(il, _child);
                return;
            }

            // Everything else — float (at its own dtype), integer with negative decimals (float64 bridge
            // then cast BACK, wrapping), decimal (float64 bridge). Working dtype w: a float child rounds
            // at its own precision; an integer/decimal child rounds in float64.
            NPTypeCode w = (ct == NPTypeCode.Half || ct == NPTypeCode.Single || ct == NPTypeCode.Double)
                ? ct : NPTypeCode.Double;
            ctx.EmitScalar(il, _child);
            DirectILKernelGenerator.EmitConvertTo(il, ct, w);   // int/decimal -> double; float ct==w no-op
            EmitRoundSequence(il, w);
            DirectILKernelGenerator.EmitConvertTo(il, w, my);   // double -> int (WRAP) / decimal; float w==my no-op
        }

        // Never invoked: CanEmitVectorV2 returns false, so no tree containing a RoundNode vectorizes.
        public override void EmitVector(ILGenerator il, NDExprCompileContext ctx)
            => throw new InvalidOperationException(
                "RoundNode is scalar-only; it must not reach the vector body.");

        /// <inheritdoc/>
        internal override void WriteNode(StringBuilder sb, NDExprSignature nodes)
        {
            sb.Append("round").Append(_decimals).Append('(');
            nodes.Write(_child);
            sb.Append(')');
        }
    }

    /// <summary>
    /// NumPy's integer reciprocal loop is <c>1/x</c> in C with the platform's 1/0 result, probed
    /// per dtype against 2.4.2 (win-amd64): the sign-bit sentinel for int32 / int64 / uint64, 0 for
    /// every narrower type and uint32. Mirrors <c>DefaultEngine.ReciprocalInteger</c> so the fused
    /// and unfused paths agree bit-for-bit; one static per dtype, resolved once for the emitters.
    /// </summary>
    internal static class NDExprIntegerReciprocal
    {
        public static sbyte SByte(sbyte x) => x == 0 ? (sbyte)0 : (sbyte)(1 / x);
        public static byte Byte(byte x) => x == 0 ? (byte)0 : (byte)(1 / x);
        public static short Int16(short x) => x == 0 ? (short)0 : (short)(1 / x);
        public static ushort UInt16(ushort x) => x == 0 ? (ushort)0 : (ushort)(1 / x);
        public static char Char(char x) => x == 0 ? (char)0 : (char)(1 / x);
        public static int Int32(int x) => x == 0 ? int.MinValue : 1 / x;
        public static uint UInt32(uint x) => x == 0 ? 0u : 1u / x;
        public static long Int64(long x) => x == 0 ? long.MinValue : 1 / x;
        public static ulong UInt64(ulong x) => x == 0 ? 0x8000000000000000UL : 1UL / x;

        private static readonly System.Collections.Concurrent.ConcurrentDictionary<NPTypeCode, System.Reflection.MethodInfo> s_cache = new();

        public static System.Reflection.MethodInfo For(NPTypeCode t)
            => s_cache.GetOrAdd(t, static tc =>
            {
                string name = tc switch
                {
                    NPTypeCode.SByte => nameof(SByte),
                    NPTypeCode.Byte => nameof(Byte),
                    NPTypeCode.Int16 => nameof(Int16),
                    NPTypeCode.UInt16 => nameof(UInt16),
                    NPTypeCode.Char => nameof(Char),
                    NPTypeCode.Int32 => nameof(Int32),
                    NPTypeCode.UInt32 => nameof(UInt32),
                    NPTypeCode.Int64 => nameof(Int64),
                    NPTypeCode.UInt64 => nameof(UInt64),
                    _ => throw new NotSupportedException($"integer reciprocal has no {tc} loop"),
                };
                return typeof(NDExprIntegerReciprocal).GetMethod(name)
                       ?? throw new MissingMethodException(typeof(NDExprIntegerReciprocal).FullName, name);
            });
    }

    // =========================================================================
    // Node: Comparison op (produces numeric 0/1 at output dtype)
    //
    // Comparisons in NumPy return bool arrays, but NDExpr's single-output-dtype
    // model collapses that to "0 or 1 at output dtype", which composes cleanly
    // with arithmetic (e.g. (x > 0) * x for ReLU). The I4 0/1 produced by
    // EmitComparisonOperation is converted to the output dtype after emission.
    //
    // Scalar-only — SIMD would require writing bool output and rerouting through
    // the Comparison kernel pipeline, which is beyond this tier.
    // =========================================================================

    /// <summary>
    /// What a comparison is written as. Over numbers the three are one comparison, with one kernel; NumPy keeps them apart where
    /// an operand is text.
    /// </summary>
    internal enum NDExprComparisonForm : byte
    {
        /// <summary>The ufunc (<c>np.equal</c>): a pair it has no loop for, text beside numbers, is its TypeError.</summary>
        Function,

        /// <summary>The operator <c>==</c> or <c>!=</c>: such a pair is unequal everywhere, as <c>array_richcompare</c>
        /// answers.</summary>
        Operator,

        /// <summary>The reduction factories' truth test (<see cref="ComparisonNode.TruthTest"/>): <c>x != 0</c> as <c>Any</c>,
        /// <c>All</c> and <c>CountNonzero</c> spell it. <c>np.count_nonzero(text)</c> reads the truth value.</summary>
        TruthTest,
    }

    public sealed partial class ComparisonNode : NDExpr
    {
        private readonly ComparisonOp _op;
        private readonly NDExpr _left;
        private readonly NDExpr _right;

        /// <summary>How it is written; part of the node's identity (structural hash and equality), not of its kernel's.</summary>
        private readonly NDExprComparisonForm _form;

        /// <summary>A comparison as NumPy's function makes it.</summary>
        /// <param name="op">The comparison.</param>
        /// <param name="left">The first operand.</param>
        /// <param name="right">The second operand.</param>
        /// <exception cref="ArgumentNullException"><paramref name="left"/> or <paramref name="right"/> is null.</exception>
        public ComparisonNode(ComparisonOp op, NDExpr left, NDExpr right)
            : this(op, left, right, NDExprComparisonForm.Function)
        {
        }

        /// <summary>A comparison in one of its forms.</summary>
        /// <param name="op">The comparison.</param>
        /// <param name="left">The first operand.</param>
        /// <param name="right">The second operand.</param>
        /// <param name="form">The form; <see cref="NDExprComparisonForm.Operator"/> is for <c>==</c> and <c>!=</c> only.</param>
        /// <exception cref="ArgumentNullException"><paramref name="left"/> or <paramref name="right"/> is null.</exception>
        internal ComparisonNode(ComparisonOp op, NDExpr left, NDExpr right, NDExprComparisonForm form)
        {
            _op = op;
            _left = Reads(left, nameof(left));
            _right = Reads(right, nameof(right));
            _form = form;
        }

        /// <summary>
        /// The truth test of the reduction factories <c>NDExpr.Any</c>, <c>NDExpr.All</c> and
        /// <c>NDExpr.CountNonzero</c>: <c>x != 0</c>, flagged so the text
        /// lowering can tell it from a user's own <c>NotEqual(x, 0)</c> (<see cref="IsTruthTest"/>).
        /// </summary>
        /// <param name="x">The tested expression.</param>
        /// <returns>The flagged <c>x != 0</c> node.</returns>
        internal static ComparisonNode TruthTest(NDExpr x) => new(ComparisonOp.NotEqual, x, Const(0), NDExprComparisonForm.TruthTest);

        /// <summary>Whether this node is the factories' truth test (see <see cref="TruthTest"/>).</summary>
        internal bool IsTruthTest => _form == NDExprComparisonForm.TruthTest;

        /// <summary>Whether this node is an operator <c>==</c> or <c>!=</c> (<see cref="NDExprComparisonForm.Operator"/>).</summary>
        internal bool IsOperator => _form == NDExprComparisonForm.Operator;

        /// <summary>
        /// The tested operand <c>x</c> when this node is the reduction factories' nonzero test <c>x != 0</c> — a
        /// <see cref="ComparisonOp.NotEqual"/> whose right operand is the integer literal 0, exactly the form
        /// <c>NDExpr.Any</c>, <c>NDExpr.All</c> and <c>NDExpr.CountNonzero</c>
        /// build — otherwise null. For a Boolean-typed <c>x</c> the test is the identity (a bool is nonzero iff it is
        /// true), which lets the host reduce <c>x</c>'s own mask kernel rather than the comparison NEP50 types as
        /// <c>bool</c> vs a weak int, i.e. an int64 compare the vector plan declines as mixed-width. Any other
        /// literal, operand order or comparison returns null, so a caller never rewrites a genuine comparison.
        /// </summary>
        internal NDExpr NonzeroTestOperand
            => _op == ComparisonOp.NotEqual && _right is ConstNode c && c.IsIntegerLiteral && c.IntegerValue == 0
                ? _left
                : null;

        /// <inheritdoc/>
        internal override bool HasSimd => false;

        public override void EmitScalar(ILGenerator il, NDExprCompileContext ctx)
        {
            var my = ctx.TypeOf(this); // Boolean in NumPy mode; OutputType legacy
            var lT = ctx.TypeOf(_left);
            var rT = ctx.TypeOf(_right);
            // NumPy compares at the operands' common dtype (result_type of the
            // two children — with the exact int64/uint64 `qQ` loops, see
            // NDExprTypeRules.ComparisonType), then yields bool. Legacy mode
            // compares at OutputType, where both children already sit.
            var cmpType = ctx.NodeTypes is null
                ? ctx.OutputType
                : NDExprTypeRules.ComparisonType(lT, rT);

            EmitOperandAt(il, ctx, _left, lT, rT, cmpType);
            EmitOperandAt(il, ctx, _right, rT, lT, cmpType);
            DirectILKernelGenerator.EmitComparisonOperation(il, _op, cmpType);
            // EmitComparisonOperation leaves an I4 (0 or 1) on the stack.
            DirectILKernelGenerator.EmitConvertTo(il, NPTypeCode.Int32, my);
        }

        /// <summary>
        ///     Pushes one operand of the comparison at the comparison dtype <paramref name="cmpType"/>.
        /// </summary>
        /// <param name="il">The IL stream.</param>
        /// <param name="ctx">The compile context.</param>
        /// <param name="child">The operand to push.</param>
        /// <param name="childType">The operand's resolved dtype.</param>
        /// <param name="otherType">The other operand's resolved dtype.</param>
        /// <param name="cmpType">The dtype both operands are compared at.</param>
        /// <remarks>
        ///     A weak Python complex compared with a float16 / float32 operand is NumPy's complex64 loop
        ///     (<c>np.result_type(float32_array, 1j)</c> is complex64): the literal's parts round to float32. NumSharp has one
        ///     complex width, so the comparison stays complex128 with the literal's parts rounded — exact, because the float
        ///     operand widens into complex64 without rounding and widening keeps every order and equality
        ///     (<see cref="NumSharp.Backends.DefaultEngine.PackPythonScalarForFloatLoop"/>, the engine's same rule).
        ///     Complex comparisons are never vector-emitted (the comparison dtype is never a vector lane), so only the
        ///     scalar body needs this.
        /// </remarks>
        private static void EmitOperandAt(ILGenerator il, NDExprCompileContext ctx, NDExpr child, NPTypeCode childType,
            NPTypeCode otherType, NPTypeCode cmpType)
        {
            if (cmpType == NPTypeCode.Complex && child is ConstNode c && c.Kind == NDExprLiteralKind.Complex
                && otherType is NPTypeCode.Half or NPTypeCode.Single)
            {
                c.EmitLoadComplex64(il);
                return;
            }

            ctx.EmitScalar(il, child);
            DirectILKernelGenerator.EmitConvertTo(il, childType, cmpType);
        }

        public override void EmitVector(ILGenerator il, NDExprCompileContext ctx)
        {
            var lane = ctx.VectorLaneType;
            var cmpType = ctx.NodeTypes is null
                ? ctx.OutputType
                : NDExprTypeRules.ComparisonType(ctx.TypeOf(_left), ctx.TypeOf(_right));

            if (cmpType == NPTypeCode.Boolean && !ctx.ByteMode)
            {
                // Two bool masks compared in W-mode: the truth table on lane masks.
                //   eq: a == b  ne: a ^ b  lt: ~a & b  le: ~a | b  gt: a & ~b  ge: a | ~b
                var clr = DirectILKernelGenerator.GetClrType(lane);
                var vecType = VectorMethodCache.V(DirectILKernelGenerator.VectorBits, clr);
                var locA = il.DeclareLocal(vecType);
                var locB = il.DeclareLocal(vecType);
                EmitVectorChildAs(il, ctx, _left, NPTypeCode.Boolean);
                il.Emit(OpCodes.Stloc, locA);
                EmitVectorChildAs(il, ctx, _right, NPTypeCode.Boolean);
                il.Emit(OpCodes.Stloc, locB);
                switch (_op)
                {
                    case ComparisonOp.Equal:
                        il.Emit(OpCodes.Ldloc, locA); il.Emit(OpCodes.Ldloc, locB); NDExprVec.EmitXor(il, clr); NDExprVec.EmitNot(il, lane);
                        return;
                    case ComparisonOp.NotEqual:
                        il.Emit(OpCodes.Ldloc, locA); il.Emit(OpCodes.Ldloc, locB); NDExprVec.EmitXor(il, clr);
                        return;
                    case ComparisonOp.Less:
                        il.Emit(OpCodes.Ldloc, locB); il.Emit(OpCodes.Ldloc, locA); NDExprVec.EmitAndNot(il, clr);   // b & ~a
                        return;
                    case ComparisonOp.LessEqual:
                        il.Emit(OpCodes.Ldloc, locA); NDExprVec.EmitNot(il, lane); il.Emit(OpCodes.Ldloc, locB); NDExprVec.EmitOr(il, clr);
                        return;
                    case ComparisonOp.Greater:
                        il.Emit(OpCodes.Ldloc, locA); il.Emit(OpCodes.Ldloc, locB); NDExprVec.EmitAndNot(il, clr);   // a & ~b
                        return;
                    default: // GreaterEqual
                        il.Emit(OpCodes.Ldloc, locB); NDExprVec.EmitNot(il, lane); il.Emit(OpCodes.Ldloc, locA); NDExprVec.EmitOr(il, clr);
                        return;
                }
            }

            // Compare at the common dtype (== the lane, or bool bytes in byte mode; any dtype of the
            // lane's size in a same-width tree): the comparison kernel's own vector compare — NaN lanes
            // false, NotEqual as ~Equals (NaN != NaN true), unsigned lanes through the unsigned-aware
            // generic compares.
            EmitVectorChildAs(il, ctx, _left, cmpType);
            EmitVectorChildAs(il, ctx, _right, cmpType);
            DirectILKernelGenerator.EmitVectorCompareMask(il, _op, cmpType);
            // Every mask of a W-mode kernel is a Vector<W>: an int64 compare's mask selects float64 lanes
            // as the same bits. Nothing is emitted when the compare ran at W (the uniform plan).
            if (!ctx.ByteMode)
                NDExprVec.EmitReinterpret(il, cmpType, lane);
        }

        /// <inheritdoc/>
        internal override void WriteNode(StringBuilder sb, NDExprSignature nodes)
        {
            // The form is left out on purpose: this text keys the KERNEL, and a function, an operator and a truth test emit the
            // same IL, so they share one kernel. The program identity (NDExpr.Structure.cs) does carry it.
            sb.Append("Cmp").Append(_op).Append('(');
            nodes.Write(_left);
            sb.Append(',');
            nodes.Write(_right);
            sb.Append(')');
        }
    }

    // =========================================================================
    // Node: Min/Max — scalar-only branchy select
    //
    // Min(a, b) = a < b ? a : b
    // Max(a, b) = a > b ? a : b
    // NaN handling: matches NumPy's minimum/maximum — if either operand is NaN,
    // result is NaN (because the C# compare opcodes on NaN return 0).
    //
    // Branch-free equivalent via Math.Min/Math.Max would handle NaN differently
    // (returns the non-NaN operand) — NumPy's np.minimum/np.maximum return NaN,
    // so the branchy lowering matches NumPy exactly. For NumPy's np.fmin/np.fmax
    // (NaN-skipping) users can compose with IsNaN + Where. np.clip has a node of its
    // own (NDExpr.Clip.cs): its loops select differently at a tie.
    // =========================================================================

    public sealed partial class MinMaxNode : NDExpr
    {
        private readonly bool _isMin;
        private readonly NDExpr _left;
        private readonly NDExpr _right;

        /// <summary>
        /// Builds an np.minimum / np.maximum node: NaN-propagating, and for complex128 NumPy's <c>CLE</c> / <c>CGE</c>
        /// selection (a tie keeps <paramref name="left"/>). Prefer the <see cref="NDExpr.Min"/> / <see cref="NDExpr.Max"/>
        /// factories; this is what they call.
        /// </summary>
        /// <param name="isMin">True for np.minimum, false for np.maximum.</param>
        /// <param name="left">The first operand (<c>x1</c>).</param>
        /// <param name="right">The second operand (<c>x2</c>).</param>
        /// <exception cref="ArgumentNullException"><paramref name="left"/> or <paramref name="right"/> is null.</exception>
        public MinMaxNode(bool isMin, NDExpr left, NDExpr right)
        {
            _isMin = isMin;
            _left = Reads(left, nameof(left));
            _right = Reads(right, nameof(right));
        }

        /// <inheritdoc/>
        internal override bool HasSimd => false;

        /// <summary>
        /// Emits the per-element body: both children converted to this node's dtype, then the engine's own scalar clamp
        /// (<see cref="DirectILKernelGenerator.EmitScalarClamp"/>), the body its maximum / minimum ufuncs run, so fused and
        /// unfused results agree bit for bit.
        /// </summary>
        /// <param name="il">The kernel's IL stream; one value of this node's dtype is left on its stack.</param>
        /// <param name="ctx">The compile context holding the per-node dtypes.</param>
        /// <exception cref="NotSupportedException">The node's dtype is not one of the 15 element dtypes.</exception>
        public override void EmitScalar(ILGenerator il, NDExprCompileContext ctx)
        {
            var my = ctx.TypeOf(this);
            ctx.EmitScalar(il, _left);
            DirectILKernelGenerator.EmitConvertTo(il, ctx.TypeOf(_left), my);
            ctx.EmitScalar(il, _right);
            DirectILKernelGenerator.EmitConvertTo(il, ctx.TypeOf(_right), my);

            // np.maximum / np.minimum: the engine's own scalar clamp, the body its ufunc kernels
            // run — NaN-propagating; a float32 / float64 ±0 tie goes to the SECOND operand (Math.Max
            // resolves a -0/+0 tie to +0 and diverged from np.maximum), a float16 or complex128 tie to
            // the FIRST (NumPy's HALF_maximum ge / CDOUBLE_maximum CGE); complex compares
            // lexicographically on (real, imag); char / decimal / bool covered.
            // One body for all 15 dtypes, so fused and unfused agree bit-for-bit.
            DirectILKernelGenerator.EmitScalarOperation(il, _isMin ? BinaryOp.Minimum : BinaryOp.Maximum, my);
        }

        public override void EmitVector(ILGenerator il, NDExprCompileContext ctx)
        {
            var my = ctx.TypeOf(this);
            if (my == NPTypeCode.Boolean)
            {
                // np.maximum(bool, bool) is logical or, minimum is logical and.
                EmitVectorChildAs(il, ctx, _left, NPTypeCode.Boolean);
                EmitVectorChildAs(il, ctx, _right, NPTypeCode.Boolean);
                if (ctx.ByteMode)
                {
                    DirectILKernelGenerator.EmitVectorOperation(il, _isMin ? BinaryOp.BitwiseAnd : BinaryOp.BitwiseOr, NPTypeCode.Boolean);
                    return;
                }
                var clr = DirectILKernelGenerator.GetClrType(ctx.VectorLaneType);
                if (_isMin) NDExprVec.EmitAnd(il, clr); else NDExprVec.EmitOr(il, clr);
                return;
            }

            // The fuzz-validated np.maximum / np.minimum vector body: NaN-propagating (first operand's
            // NaN preferred), ±0 tie → second operand, integer lanes on the bare hardware min/max.
            EmitVectorChildAs(il, ctx, _left, my);
            EmitVectorChildAs(il, ctx, _right, my);
            DirectILKernelGenerator.EmitVectorMinOrMax(il, isMax: !_isMin, my, propagateNaN: true);
        }

        /// <inheritdoc/>
        internal override void WriteNode(StringBuilder sb, NDExprSignature nodes)
        {
            sb.Append(_isMin ? "Min(" : "Max(");
            nodes.Write(_left);
            sb.Append(',');
            nodes.Write(_right);
            sb.Append(')');
        }
    }

    // =========================================================================
    // Node: Where(cond, a, b) — scalar-only ternary
    //
    // cond is evaluated at the output dtype. Non-zero means "true".
    // Equivalent to np.where(cond, a, b), with cond coerced to bool.
    // =========================================================================

    public sealed partial class WhereNode : NDExpr
    {
        private readonly NDExpr _cond;
        private readonly NDExpr _a;
        private readonly NDExpr _b;
        private readonly NPTypeCode _dtype;   // Empty: promoted over the two branches

        /// <summary><c>np.where(cond, a, b)</c>, whose dtype is promoted over the two branches.</summary>
        /// <param name="cond">The condition; a number is true when it is not 0.</param>
        /// <param name="a">The values where it holds.</param>
        /// <param name="b">The values elsewhere.</param>
        /// <exception cref="ArgumentNullException">An operand is null.</exception>
        public WhereNode(NDExpr cond, NDExpr a, NDExpr b) : this(cond, a, b, NPTypeCode.Empty)
        {
        }

        /// <summary>A choice between two values whose dtype is given: a case of an np.select, which promotes over all of its
        /// cases (<see cref="SelectNode.Expand"/>).</summary>
        /// <param name="cond">The condition.</param>
        /// <param name="a">The values where it holds.</param>
        /// <param name="b">The values elsewhere.</param>
        /// <param name="dtype">The dtype both are converted to; it must hold a literal among them exactly.
        /// <see cref="NPTypeCode.Empty"/> to promote it over the two.</param>
        /// <exception cref="ArgumentNullException">An operand is null.</exception>
        internal WhereNode(NDExpr cond, NDExpr a, NDExpr b, NPTypeCode dtype)
        {
            _cond = Reads(cond, nameof(cond));
            _a = Reads(a, nameof(a));
            _b = Reads(b, nameof(b));
            _dtype = dtype;
        }

        /// <inheritdoc/>
        internal override bool HasSimd => false;

        /// <summary>
        /// Emits the choice for one element: the condition, then only the branch it selects.
        /// </summary>
        /// <param name="il">The kernel's IL stream; one value of this node's dtype is left on its stack.</param>
        /// <param name="ctx">The compile context holding the per-node dtypes.</param>
        /// <remarks>NumPy computes both branches for every element before np.where chooses. Computing one gives the same values and
        /// less work, and is visible only through a delegate, which is not called for the elements that take the other branch. A
        /// node that is also read outside the branches is computed first, whichever branch runs.</remarks>
        public override void EmitScalar(ILGenerator il, NDExprCompileContext ctx)
        {
            var my = ctx.TypeOf(this);
            var condType = ctx.TypeOf(_cond);
            var lblElse = il.DefineLabel();
            var lblEnd = il.DefineLabel();

            ctx.EmitBeforeBranches(il, this);

            // Evaluate cond at its own dtype (NumPy nonzero-tests the
            // condition without promoting it), then compare to zero so we
            // have a verifiable I4 0/1 on the stack before brfalse.
            ctx.EmitScalar(il, _cond);
            EmitPushZero(il, condType);
            DirectILKernelGenerator.EmitComparisonOperation(il, ComparisonOp.NotEqual, condType);

            il.Emit(OpCodes.Brfalse, lblElse);

            ctx.EmitScalar(il, _a);
            DirectILKernelGenerator.EmitAssignmentConversion(il, ctx.TypeOf(_a), my);
            il.Emit(OpCodes.Br, lblEnd);

            il.MarkLabel(lblElse);
            ctx.EmitScalar(il, _b);
            DirectILKernelGenerator.EmitAssignmentConversion(il, ctx.TypeOf(_b), my);

            il.MarkLabel(lblEnd);
        }

        private static void EmitPushZero(ILGenerator il, NPTypeCode type)
            => EmitPushZeroPublic(il, type);

        public static void EmitPushZeroPublic(ILGenerator il, NPTypeCode type)
        {
            switch (type)
            {
                case NPTypeCode.Single:
                    il.Emit(OpCodes.Ldc_R4, 0f);
                    break;
                case NPTypeCode.Double:
                    il.Emit(OpCodes.Ldc_R8, 0d);
                    break;
                case NPTypeCode.Int64:
                case NPTypeCode.UInt64:
                    il.Emit(OpCodes.Ldc_I8, 0L);
                    break;
                case NPTypeCode.Boolean:
                case NPTypeCode.Byte:
                case NPTypeCode.SByte:
                case NPTypeCode.Int16:
                case NPTypeCode.UInt16:
                case NPTypeCode.Int32:
                case NPTypeCode.UInt32:
                case NPTypeCode.Char:
                    // Every sub-64-bit integer (SByte included — its absence used to throw
                    // "Zero-push unsupported for SByte" out of Where/LogicalNot over an int8
                    // operand) sits on the IL stack as an int32.
                    il.Emit(OpCodes.Ldc_I4_0);
                    break;
                case NPTypeCode.Decimal:
                    var fld = typeof(decimal).GetField(nameof(decimal.Zero));
                    il.Emit(OpCodes.Ldsfld, fld!);
                    break;
                case NPTypeCode.Complex:
                    // System.Numerics.Complex.Zero is a static readonly field (0 + 0i). Needed when
                    // a mixed where(cond, complex, real) promotes the real operand to complex.
                    var cZero = typeof(System.Numerics.Complex).GetField(nameof(System.Numerics.Complex.Zero));
                    il.Emit(OpCodes.Ldsfld, cZero!);
                    break;
                case NPTypeCode.Half:
                    // Half has no Zero constant; push float 0 and convert via the explicit operator.
                    il.Emit(OpCodes.Ldc_R4, 0f);
                    il.Emit(OpCodes.Call, typeof(Half).GetMethod("op_Explicit", new[] { typeof(float) })
                        ?? throw new MissingMethodException(typeof(Half).FullName, "op_Explicit(float)"));
                    break;
                default:
                    throw new NotSupportedException($"Zero-push unsupported for {type}");
            }
        }

        public override void EmitVector(ILGenerator il, NDExprCompileContext ctx)
        {
            var my = ctx.TypeOf(this);
            var lane = ctx.VectorLaneType;
            // The select runs at the RESULT's dtype: W in the uniform plan (and for a bool result, whose
            // branches are W masks), or this node's own dtype in a same-width tree — float64 branches
            // chosen by an int64 comparison's mask.
            var sel = my == NPTypeCode.Boolean || ctx.ByteMode ? lane : my;
            var vecType = VectorMethodCache.V(DirectILKernelGenerator.VectorBits, DirectILKernelGenerator.GetSimdLaneType(sel));
            var locMask = il.DeclareLocal(vecType);
            var locA = il.DeclareLocal(vecType);
            var locB = il.DeclareLocal(vecType);

            // cond → lane mask: a bool child already IS one (W-mode); a numeric child is nonzero-
            // tested at its own dtype; byte mode turns the 0/1 (or any nonzero) bytes into a mask.
            EmitVectorChildAs(il, ctx, _cond, NPTypeCode.Boolean);
            if (ctx.ByteMode)
                NDExprVec.EmitBytesToMask(il);
            else
                NDExprVec.EmitReinterpret(il, lane, sel);   // the Vector<W> mask typed at the select's dtype (no-op at W)
            il.Emit(OpCodes.Stloc, locMask);

            EmitVectorChildAs(il, ctx, _a, my);
            il.Emit(OpCodes.Stloc, locA);
            EmitVectorChildAs(il, ctx, _b, my);
            il.Emit(OpCodes.Stloc, locB);

            il.Emit(OpCodes.Ldloc, locMask);
            il.Emit(OpCodes.Ldloc, locA);
            il.Emit(OpCodes.Ldloc, locB);
            NDExprVec.EmitSelect(il, sel);
        }

        /// <inheritdoc/>
        internal override void WriteNode(StringBuilder sb, NDExprSignature nodes)
        {
            sb.Append("Where");
            if (_dtype != NPTypeCode.Empty)
                sb.Append(_dtype);
            sb.Append('(');
            nodes.Write(_cond);
            sb.Append(',');
            nodes.Write(_a);
            sb.Append(',');
            nodes.Write(_b);
            sb.Append(')');
        }
    }

    // =========================================================================
    // Node: Logical — element-wise logical_and / logical_or / logical_xor
    //
    // Result is ALWAYS Boolean, formed by NONZERO-TESTING each operand at its
    // own dtype (`(a != 0) op (b != 0)`) — NumPy's logical-ufunc semantics, and
    // the reason this is a dedicated node rather than a BinaryOp: no engine op
    // both nonzero-tests and yields bool. Every dtype is accepted, complex
    // included; a NaN is truthy, ±0 falsy. Vectorizes: each child becomes a
    // truthiness lane mask, combined by a vector AND/OR/XOR (byte mode uses the
    // engine's canonical-bool logical op).
    // =========================================================================

    /// <summary>The three logical combinators of <see cref="LogicalNode"/>.</summary>
    public enum LogicalOp : byte
    {
        /// <summary>logical_and — <c>(a != 0) &amp; (b != 0)</c>.</summary>
        And = 0,
        /// <summary>logical_or — <c>(a != 0) | (b != 0)</c>.</summary>
        Or = 1,
        /// <summary>logical_xor — <c>(a != 0) ^ (b != 0)</c>.</summary>
        Xor = 2,
    }

    public sealed partial class LogicalNode : NDExpr
    {
        private readonly LogicalOp _op;
        private readonly NDExpr _left;
        private readonly NDExpr _right;

        public LogicalNode(LogicalOp op, NDExpr left, NDExpr right)
        {
            _op = op;
            _left = Reads(left, nameof(left));
            _right = Reads(right, nameof(right));
        }

        /// <inheritdoc/>
        internal override bool HasSimd => false;

        public override void EmitScalar(ILGenerator il, NDExprCompileContext ctx)
        {
            var my = ctx.TypeOf(this); // Boolean in NumPy mode; OutputType in legacy mode.

            // Each operand nonzero-tested at its OWN dtype: `child != 0` leaves an I4 (0/1) on the
            // stack (EmitComparisonOperation covers every dtype — Boolean by truth value, Complex by
            // `z != 0+0i`, Decimal/Half by their operators). Two I4 0/1 values combine with the plain
            // integer And/Or/Xor opcode (identical to the logical combination on 0/1).
            EmitNonzero(il, ctx, _left);
            EmitNonzero(il, ctx, _right);
            switch (_op)
            {
                case LogicalOp.And: il.Emit(OpCodes.And); break;
                case LogicalOp.Or: il.Emit(OpCodes.Or); break;
                default: il.Emit(OpCodes.Xor); break;
            }

            // The result is an I4 0/1; normalize to `my` (a no-op for Boolean, whose stack form IS an
            // I4 0/1 — reached from an Int32 source so EmitConvertTo's →bool path is safe here).
            DirectILKernelGenerator.EmitConvertTo(il, NPTypeCode.Int32, my);
        }

        /// <summary>Emit <paramref name="child"/> then <c>!= 0</c> at the child's own dtype, leaving an I4 0/1.</summary>
        private static void EmitNonzero(ILGenerator il, NDExprCompileContext ctx, NDExpr child)
        {
            var ct = ctx.TypeOf(child);
            ctx.EmitScalar(il, child);
            WhereNode.EmitPushZeroPublic(il, ct);
            DirectILKernelGenerator.EmitComparisonOperation(il, ComparisonOp.NotEqual, ct);
        }

        public override void EmitVector(ILGenerator il, NDExprCompileContext ctx)
        {
            // Each child → a Boolean lane mask (a comparison child already IS one; a numeric child is
            // nonzero-tested via EmitValueToMask; byte mode carries canonical 0/1 bytes). The masks
            // combine with the vector AND/OR/XOR — canonical all-ones/zero masks stay canonical, so the
            // root packs a correct bool output.
            EmitVectorChildAs(il, ctx, _left, NPTypeCode.Boolean);
            EmitVectorChildAs(il, ctx, _right, NPTypeCode.Boolean);

            if (ctx.ByteMode)
            {
                // Every operand is bool: the engine's canonical-bool logical op (xor → not_equal).
                var boolOp = _op switch
                {
                    LogicalOp.And => BinaryOp.BitwiseAnd,
                    LogicalOp.Or => BinaryOp.BitwiseOr,
                    _ => BinaryOp.BitwiseXor,
                };
                DirectILKernelGenerator.EmitVectorOperation(il, boolOp, NPTypeCode.Boolean);
                return;
            }

            var clr = DirectILKernelGenerator.GetClrType(ctx.VectorLaneType);
            switch (_op)
            {
                case LogicalOp.And: NDExprVec.EmitAnd(il, clr); break;
                case LogicalOp.Or: NDExprVec.EmitOr(il, clr); break;
                default: NDExprVec.EmitXor(il, clr); break;
            }
        }

        /// <inheritdoc/>
        internal override void WriteNode(StringBuilder sb, NDExprSignature nodes)
        {
            sb.Append("Logical").Append(_op).Append('(');
            nodes.Write(_left);
            sb.Append(',');
            nodes.Write(_right);
            sb.Append(')');
        }
    }

    // =========================================================================
    // Node: Call — invoke an arbitrary .NET method (delegate or MethodInfo).
    //
    // FOUR PATHS
    // ----------
    // 1. A static method: `call <methodinfo>`. A delegate to one, when it is the only one the delegate calls, or a MethodInfo
    //    without an instance.
    //
    // 2. A delegate to one instance method: `call <methodinfo>` on the object it is bound to. That is what C# makes of a
    //    lambda, one without captures included, and the JIT may inline it.
    //
    // 3. A MethodInfo with the caller's object: `callvirt <methodinfo>`.
    //
    // 4. Any other delegate (several handlers, a method built at run time, a static method bound to its first argument):
    //    `callvirt Invoke`.
    //
    // For 2 to 4 the kernel needs a managed object. It is an input of the evaluation, numbered like an array, and the
    // kernel's prologue loads it into a local (NDExpr.Callees.cs).
    //
    // TYPE DISCIPLINE
    // ---------------
    // Per-argument auto-conversion from `ctx.OutputType` to the method's param
    // dtype; return value converted from the method's return dtype to
    // `ctx.OutputType`. Same model as InputNode's auto-convert — keeps the DSL
    // uniform.
    //
    // Unsupported param/return types (anything not in the 12-type set) are
    // rejected at node construction time.
    //
    // SIMD
    // ----
    // Always false. A managed call from inside a vector loop kills SIMD.
    // =========================================================================

    public sealed partial class CallNode : NDExpr
    {
        private enum Kind
        {
            StaticMethod,  // `call <methodinfo>`
            BoundMethod,   // the object of a delegate, then `call <methodinfo>`: exactly the method the delegate would run
            BoundTarget,   // the caller's object, then `callvirt <methodinfo>`
            Delegate,      // the delegate, then `callvirt Invoke`
        }

        /// <summary>
        ///     What a call needs to know of a method: its parameters' and result's dtypes and its name in the kernel cache.
        /// </summary>
        /// <remarks>Read by reflection once per method, because an expression over a delegate is commonly built anew for every
        ///     call. The table does not keep a method alive, or a collectible assembly could not be unloaded.</remarks>
        private sealed class Signature
        {
            private static readonly System.Runtime.CompilerServices.ConditionalWeakTable<System.Reflection.MethodInfo, Signature> s_known = new();

            /// <summary>The parameters' dtypes.</summary>
            internal readonly NPTypeCode[] Parameters;

            /// <summary>The result's dtype.</summary>
            internal readonly NPTypeCode Result;

            /// <summary>The method's identity (<see cref="BuildMethodSignatureId"/>).</summary>
            internal readonly string Id;

            /// <summary>A hash of <see cref="Id"/>.</summary>
            internal readonly uint Hash;

            /// <summary>Reads a method.</summary>
            /// <param name="method">The method.</param>
            /// <exception cref="ArgumentException">A parameter or the result is not one of the 15 dtypes, or it returns
            ///     void.</exception>
            private Signature(System.Reflection.MethodInfo method)
            {
                Parameters = MapParamCodes(method.GetParameters());
                Result = MapReturnCode(method.ReturnType, method);
                Id = BuildMethodSignatureId(method);
                Hash = (uint)Id.GetHashCode();
            }

            /// <summary>The signature of a method.</summary>
            /// <param name="method">The method the kernel calls.</param>
            /// <returns>The signature.</returns>
            /// <exception cref="ArgumentException">A parameter or the result is not one of the 15 dtypes, or it returns
            ///     void.</exception>
            internal static Signature Of(System.Reflection.MethodInfo method) => s_known.GetValue(method, static m => new Signature(m));
        }

        private readonly Kind _kind;
        private readonly System.Reflection.MethodInfo _method;
        private readonly Type _calleeType;   // what the object is called as; null for a static method
        private readonly object _callee;     // the object, until binding gives it a number; null for a static method
        private readonly int _number;        // its number once bound, else -1
        private readonly NDExpr[] _args;
        private readonly Signature _signature;

        /// <summary>
        ///     A node that calls <paramref name="func"/> once per element with <paramref name="args"/>' values, converted to
        ///     the delegate's parameter dtypes; the result converts from its return dtype to the node's dtype.
        /// </summary>
        /// <param name="func">The function: one static or one instance method (a lambda, a closure) is called directly; a
        ///     delegate with several handlers, one compiled from an expression tree and one bound to a static method's first
        ///     argument through its <c>Invoke</c>. Closures of one lambda share a kernel, and nothing keeps a closure alive
        ///     but the expression.</param>
        /// <param name="args">One expression per parameter of the delegate's own signature.</param>
        /// <exception cref="ArgumentNullException"><paramref name="func"/>, <paramref name="args"/> or an element of it
        ///     is null.</exception>
        /// <exception cref="ArgumentException">The delegate takes another number of arguments, a parameter or the return
        ///     type is not one of the 15 dtypes, or it returns void.</exception>
        /// <exception cref="InvalidOperationException">The delegate type has no <c>Invoke</c> method.</exception>
        /// <remarks>
        ///     The parameters are read from the method the kernel calls. A delegate bound to its method's first argument hides
        ///     that argument from its callers (the <c>Closure</c> of <c>Expression&lt;T&gt;.Compile()</c>, an interpreted
        ///     lambda's closure, a closed static delegate), so counting the target method's parameters refused
        ///     <c>Func&lt;double, double&gt;</c>s ("expects 2 arg(s), got 1"). A
        ///     <see cref="System.Reflection.Emit.DynamicMethod"/> has no metadata token to name it in the kernel cache, so its
        ///     delegate is always called through <c>Invoke</c>.
        /// </remarks>
        public CallNode(Delegate func, NDExpr[] args)
        {
            if (func is null) throw new ArgumentNullException(nameof(func));
            var mi = func.Method;
            var target = func.Target;
            // Calling the method itself is right when the delegate would run nothing else and passes nothing of its own but the
            // object; and a metadata token must name it.
            bool direct = RunsOneMethod(func) && mi.DeclaringType is not null && mi is not System.Reflection.Emit.DynamicMethod;
            if (direct && target is null && mi.IsStatic)
            {
                _kind = Kind.StaticMethod;
                _method = mi;
            }
            else if (direct && target is not null && !mi.IsStatic && !mi.DeclaringType!.IsValueType)
            {
                _kind = Kind.BoundMethod;
                _method = mi;
                _callee = target;
                _calleeType = mi.DeclaringType;
            }
            else
            {
                _kind = Kind.Delegate;
                _callee = func;
                _calleeType = func.GetType();
                _method = _calleeType.GetMethod("Invoke") ?? throw new InvalidOperationException("Delegate has no Invoke method.");
            }

            _number = -1;
            _args = ReadsAll(args);
            _signature = SignatureFor(_method, $"Delegate {mi.Name}");
        }

        /// <summary>
        ///     A node that calls a method found by reflection once per element.
        /// </summary>
        /// <param name="method">The method; a virtual one runs the object's override.</param>
        /// <param name="target">The object of an instance method, whose state is read at every call; null for a static
        ///     method.</param>
        /// <param name="args">One expression per parameter.</param>
        /// <exception cref="ArgumentNullException"><paramref name="method"/>, <paramref name="args"/> or an element of it is
        ///     null.</exception>
        /// <exception cref="ArgumentException">The method takes another number of arguments, a parameter or the return type is
        ///     not one of the 15 dtypes, it returns void, or it needs an object and has none, or the wrong one.</exception>
        public CallNode(System.Reflection.MethodInfo method, object? target, NDExpr[] args)
        {
            if (method is null) throw new ArgumentNullException(nameof(method));
            _method = method;
            _number = -1;
            _args = ReadsAll(args, holdsCallee: target is not null);
            _signature = SignatureFor(method, $"Method {method.Name}");
            if (target is null)
            {
                if (!method.IsStatic)
                    throw new ArgumentException(
                        $"Method {method.Name} is an instance method; pass a target object.",
                        nameof(target));
                _kind = Kind.StaticMethod;
                return;
            }

            if (method.IsStatic)
                throw new ArgumentException(
                    $"Method {method.Name} is static; do not pass a target object.",
                    nameof(target));
            if (!method.DeclaringType!.IsInstanceOfType(target))
                throw new ArgumentException(
                    $"Target is {target.GetType().FullName}, method declares {method.DeclaringType.FullName}.",
                    nameof(target));
            _kind = Kind.BoundTarget;
            _callee = target;
            // A struct stays in its box, which a local of its own type could not hold.
            _calleeType = method.DeclaringType.IsValueType ? typeof(object) : method.DeclaringType;
        }

        /// <summary>The same call over other arguments, its object under a number.</summary>
        /// <param name="source">The node to copy.</param>
        /// <param name="args">One argument per parameter; read into an array of the node's own.</param>
        /// <param name="number">The object's number, or -1 for a static method.</param>
        private CallNode(CallNode source, NDExpr[] args, int number)
        {
            _kind = source._kind;
            _method = source._method;
            _calleeType = source._calleeType;
            _signature = source._signature;
            _number = number;
            _args = ReadsAll(args, holdsCallee: number >= 0);
        }

        /// <summary>Whether invoking a delegate runs one method and nothing else.</summary>
        /// <param name="func">The delegate.</param>
        /// <returns>False for one that handlers were added to: <c>Method</c> names the last of them only.</returns>
        private static bool RunsOneMethod(Delegate func)
#if NET9_0_OR_GREATER
            => func.HasSingleTarget;
#else
            => func.GetInvocationList().Length == 1;
#endif

        /// <summary>Reads the signature of the method the kernel calls and checks the number of arguments.</summary>
        /// <param name="method">The method.</param>
        /// <param name="name">What the caller gave, for the message.</param>
        /// <returns>The signature.</returns>
        /// <exception cref="ArgumentException">The number differs, or a type is not one of the 15 dtypes.</exception>
        private Signature SignatureFor(System.Reflection.MethodInfo method, string name)
        {
            int parameters = method.GetParameters().Length;
            if (parameters != _args.Length)
                throw new ArgumentException(string.Create(CultureInfo.InvariantCulture, $"{name} expects {parameters} arg(s), got {_args.Length}."), "args");
            return Signature.Of(method);
        }

        /// <summary>The number of the object a kernel has to load for this call, and the type it is called as; null for a static
        ///     method.</summary>
        /// <exception cref="InvalidOperationException">The object has no number: the tree was not bound.</exception>
        internal (int Number, Type Type)? Callee
            => _kind == Kind.StaticMethod ? null
                : _number >= 0 ? (_number, _calleeType)
                : throw new InvalidOperationException("CallNode must be bound before compilation: its object has no number.");

        /// <summary>Takes the arguments as this node's operands, in an array of its own: the caller's (a <c>params</c> array, or
        /// one they go on filling) may change after the node is built, and a node must not.</summary>
        /// <param name="args">The arguments.</param>
        /// <param name="holdsCallee">Whether the call needs an object; decided by the kind when it is known already.</param>
        /// <returns>The operands to store.</returns>
        /// <exception cref="ArgumentNullException">The list or an argument is null.</exception>
        private NDExpr[] ReadsAll(NDExpr[] args, bool? holdsCallee = null)
        {
            if (args is null) throw new ArgumentNullException(nameof(args));
            foreach (var a in args)
                if (a is null) throw new ArgumentNullException(nameof(args), "No arg may be null.");
            var own = new NDExpr[args.Length];
            for (int i = 0; i < own.Length; i++)
                own[i] = Reads(args[i], nameof(args));
            // Recorded with the operands, which every constructor takes: evaluating the tree runs the caller's code.
            Is(NDExprContent.Call);
            if (holdsCallee ?? _kind != Kind.StaticMethod)
                Is(NDExprContent.Callee);
            return own;
        }

        private static NPTypeCode[] MapParamCodes(System.Reflection.ParameterInfo[] parameters)
        {
            var codes = new NPTypeCode[parameters.Length];
            for (int i = 0; i < parameters.Length; i++)
            {
                var pt = parameters[i].ParameterType;
                var tc = pt.GetTypeCode();
                if (!IsSupported(tc))
                    throw new ArgumentException(
                        string.Create(CultureInfo.InvariantCulture, $"Parameter {i} type {pt.Name} is not one of the 15 supported NPTypeCode dtypes."),
                        nameof(parameters));
                codes[i] = tc;
            }
            return codes;
        }

        private static NPTypeCode MapReturnCode(Type returnType, System.Reflection.MethodInfo mi)
        {
            if (returnType == typeof(void))
                throw new ArgumentException(
                    $"Method {mi.Name} returns void; NDExpr.Call requires a value-returning method.");
            var tc = returnType.GetTypeCode();
            if (!IsSupported(tc))
                throw new ArgumentException(
                    $"Return type {returnType.Name} of {mi.Name} is not one of the 15 supported NPTypeCode dtypes.");
            return tc;
        }

        // All 15 NumSharp dtypes: every one has a CLR type the edge conversions (EmitConvertTo)
        // handle, so a method taking/returning sbyte, Half or Complex composes like any other.
        private static bool IsSupported(NPTypeCode code)
            => code switch
            {
                NPTypeCode.Boolean or NPTypeCode.Byte or NPTypeCode.SByte or NPTypeCode.Int16 or NPTypeCode.UInt16 or
                NPTypeCode.Int32 or NPTypeCode.UInt32 or NPTypeCode.Int64 or NPTypeCode.UInt64 or
                NPTypeCode.Char or NPTypeCode.Half or NPTypeCode.Single or NPTypeCode.Double or
                NPTypeCode.Decimal or NPTypeCode.Complex => true,
                _ => false,
            };

        /// <summary>
        ///     The method's identity in the kernel cache key and the program cache's structural comparison: two
        ///     <see cref="CallNode"/>s with equal ids emit the same <c>call</c>, so they share one compiled kernel.
        /// </summary>
        /// <param name="mi">The method the node calls (for a delegate, the delegate's target method).</param>
        /// <returns>The declaring type's full name, the method's name, metadata token and module version id, and for a
        ///     generic method instantiation its type arguments.</returns>
        /// <remarks>
        ///     Every instantiation of a generic METHOD has the same name, token and module (a generic TYPE's arguments are
        ///     in its full name), so without the type arguments <c>Call(F&lt;long&gt;, x)</c> was served the kernel compiled
        ///     for <c>Call(F&lt;int&gt;, x)</c> and silently ran <c>F&lt;int&gt;</c>.
        /// </remarks>
        private static string BuildMethodSignatureId(System.Reflection.MethodInfo mi)
        {
            var sb = new StringBuilder();
            sb.Append(mi.DeclaringType?.FullName ?? "_");
            sb.Append('.').Append(mi.Name);
            sb.Append('#').Append(mi.MetadataToken);
            // Module handle disambiguates when the same metadata token collides
            // across dynamic assemblies (can happen with DynamicMethod).
            sb.Append('@').Append(mi.Module.ModuleVersionId);
            if (mi.IsGenericMethod)
            {
                sb.Append('<');
                var typeArguments = mi.GetGenericArguments();
                for (int i = 0; i < typeArguments.Length; i++)
                {
                    if (i > 0) sb.Append(',');
                    AppendTypeIdentity(sb, typeArguments[i]);
                }
                sb.Append('>');
            }
            return sb.ToString();
        }

        /// <summary>
        ///     Writes a type argument's identity the way <see cref="BuildMethodSignatureId"/> writes the method's: name,
        ///     metadata token and module version id, recursing into a constructed generic type's arguments and an array's
        ///     element type.
        /// </summary>
        /// <param name="sb">The id being built.</param>
        /// <param name="t">A closed type argument.</param>
        /// <remarks>The token and module of EVERY type involved are written (a constructed type's full name names its
        ///     arguments' assemblies but not their modules), so two dynamic assemblies with one name still give two
        ///     ids.</remarks>
        private static void AppendTypeIdentity(StringBuilder sb, Type t)
        {
            if (t.HasElementType)
            {
                // An array (the only element type a generic argument can have): its element, then its shape.
                AppendTypeIdentity(sb, t.GetElementType()!);
                sb.Append(t.IsSZArray ? "[]" : "[" + t.GetArrayRank().ToString(CultureInfo.InvariantCulture) + "]");
                return;
            }

            var definition = t.IsConstructedGenericType ? t.GetGenericTypeDefinition() : t;
            sb.Append(definition.FullName ?? definition.Name);
            sb.Append('#').Append(definition.MetadataToken);
            sb.Append('@').Append(definition.Module.ModuleVersionId);
            if (!t.IsConstructedGenericType)
                return;

            sb.Append('[');
            var arguments = t.GetGenericArguments();
            for (int i = 0; i < arguments.Length; i++)
            {
                if (i > 0) sb.Append(',');
                AppendTypeIdentity(sb, arguments[i]);
            }
            sb.Append(']');
        }

        /// <inheritdoc/>
        internal override bool HasSimd => false;

        /// <inheritdoc/>
        /// <exception cref="InvalidOperationException">The tree was not bound.</exception>
        public override void EmitScalar(ILGenerator il, NDExprCompileContext ctx)
        {
            if (Callee is { } callee)
                ctx.Callees!.EmitLoad(il, callee);
            bool ofAStruct = _kind == Kind.BoundTarget && _method.DeclaringType!.IsValueType;
            if (ofAStruct)
                il.Emit(OpCodes.Unbox, _method.DeclaringType!);
            for (int i = 0; i < _args.Length; i++)
            {
                ctx.EmitScalar(il, _args[i]);
                // Each arg leaves its own resolved dtype on the stack
                // (== ctx.OutputType in legacy mode) — convert to the
                // method's parameter dtype if different.
                DirectILKernelGenerator.EmitConvertTo(il, ctx.TypeOf(_args[i]), _signature.Parameters[i]);
            }

            // A delegate has settled which override it runs, so a virtual call could reach another one.
            il.EmitCall(_kind is Kind.StaticMethod or Kind.BoundMethod || ofAStruct ? OpCodes.Call : OpCodes.Callvirt, _method, null);
            DirectILKernelGenerator.EmitConvertTo(il, _signature.Result, ctx.TypeOf(this));
        }

        /// <inheritdoc/>
        /// <exception cref="InvalidOperationException">Always: a call computes one element.</exception>
        public override void EmitVector(ILGenerator il, NDExprCompileContext ctx)
        {
            throw new InvalidOperationException("CallNode has no vector path.");
        }

        /// <inheritdoc/>
        /// <remarks>The object's number and not the object: two closures of one lambda run one kernel, each over its own
        ///     captures.</remarks>
        internal override void WriteNode(StringBuilder sb, NDExprSignature nodes)
        {
            sb.Append("Call").Append((int)_kind).Append('[').Append(_signature.Id);
            if (_kind != Kind.StaticMethod)
                sb.Append(",#").Append(_number);
            sb.Append("](");
            for (int i = 0; i < _args.Length; i++)
            {
                if (i > 0) sb.Append(',');
                nodes.Write(_args[i]);
            }
            sb.Append(')');
        }
    }
}
