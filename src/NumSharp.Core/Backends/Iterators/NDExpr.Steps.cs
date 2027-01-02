using System;
using System.Collections.Generic;
using System.Reflection.Emit;
using NumSharp.Backends.Kernels;

// =============================================================================
// NDExpr.Steps.cs — the two ufuncs that compute something else over an operand that stands still
// =============================================================================
//
// NumPy tells every loop how far each operand moves from one element to the next. Two of its loops look at that step and,
// when it is 0, give other answers:
//
//   • np.power over float32 / float64 reads an exponent that stands still once, and for -1, 0, 0.5, 1 and 2 it computes 1/x,
//     1, sqrt(x), x and x*x instead of calling pow. (-inf) ** 0.5 is then nan where pow gives inf, (-0.0) ** 0.5 is -0.0
//     where pow gives 0.0, and one square in two thousand differs in its last bit. It is also 10 to 45 times faster.
//   • np.clip over float32 / float64, between two bounds that stand still, keeps an element that equals a bound:
//     np.clip(-0.0, 0.0, 1.0) is -0.0. Between bounds that move the bound wins, and it is 0.0.
//
// Who stands still?
//
//   • WHAT READS NO ARRAY: a literal, a 0-d operand, a formula of these. NumPy holds one number there, whatever the shapes,
//     so the kernel is compiled for it: a literal exponent becomes its short form, any other such exponent and such bounds
//     run the very bodies np.power and np.clip run for them.
//   • WHAT READS ARRAYS moves when it has the shape of the result: the ordinary call, for which the kernel is compiled too. A
//     value that is REPEATED (a column beside a matrix, one element beside many, a view that repeats itself) may stand still
//     or not: NumPy decides it from the layout of every operand and the size of its buffer. The engine has a port of that
//     decision for np.power and np.clip (DefaultEngine.UfuncInnerSteps.cs); a call that repeats an exponent or a bound asks it
//     (NDExprStepNodes) and runs the same tree compiled with the other loop in the nodes it names. Every element of such a
//     NumPy call has the call's one exponent and bounds, so testing them per element is NumPy's test.
// =============================================================================

namespace NumSharp.Backends.Iteration
{
    public abstract partial class NDExpr
    {
        /// <summary>
        ///     The operands NumPy looks at to choose this node's loop: when all of them stand still it runs another one, with
        ///     other answers.
        /// </summary>
        /// <param name="types">The typing pass's node→dtype table.</param>
        /// <returns>A bit per operand position; 0 for a node that has one loop, which is nearly every node.</returns>
        internal virtual int StepOperands(IReadOnlyDictionary<NDExpr, NPTypeCode> types) => 0;

        /// <summary>
        ///     This node computed by the loop NumPy runs when the operands it looks at stand still, whatever they are.
        /// </summary>
        /// <returns>The node over the same operands. Its loop is settled, so <see cref="StepOperands"/> is 0.</returns>
        /// <exception cref="InvalidOperationException">The node has one loop: a caller's mistake.</exception>
        internal virtual NDExpr WithTheOtherLoop()
            => throw new InvalidOperationException($"{GetType().Name} has no loop that depends on a step.");

        /// <summary>Emits one of a node's operands converted to the dtype the node computes in, in the kind of code the context is
        ///     for.</summary>
        /// <param name="il">The kernel's IL stream; the value, or its vector, is left on its stack.</param>
        /// <param name="ctx">The compile context.</param>
        /// <param name="operand">The operand.</param>
        /// <param name="to">The dtype.</param>
        private protected static void EmitOperandAs(ILGenerator il, NDExprCompileContext ctx, NDExpr operand, NPTypeCode to)
        {
            if (ctx.VectorMode)
            {
                EmitVectorChildAs(il, ctx, operand, to);
                return;
            }

            ctx.EmitScalar(il, operand);
            DirectILKernelGenerator.EmitConvertTo(il, ctx.TypeOf(operand), to);
        }
    }

    public sealed partial class BinaryNode
    {
        /// <summary>What a power by a literal exponent is computed as, in place of <c>pow</c>.</summary>
        private enum PowerForm : byte
        {
            /// <summary>No short form: the power loop itself.</summary>
            None,

            /// <summary>Exponent 0, of either sign: 1, whatever the base is (a NaN too).</summary>
            One,

            /// <summary>Exponent 1: the base, its bits untouched.</summary>
            Base,

            /// <summary>Exponent 2: the base times itself.</summary>
            Square,

            /// <summary>Exponent 0.5: the square root, so <c>-inf</c> gives nan and <c>-0.0</c> itself.</summary>
            SquareRoot,

            /// <summary>Exponent -1: one divided by the base.</summary>
            Reciprocal,
        }

        /// <inheritdoc/>
        /// <remarks>The exponent of a float32 / float64 power. NumPy's float16 and complex powers have one loop each, and its
        ///     integer loops give the same answer for every step.</remarks>
        internal override int StepOperands(IReadOnlyDictionary<NDExpr, NPTypeCode> types)
            => _op == BinaryOp.Power && !_exponentStandsStill && NDExprVec.IsFloatLane(types[this]) ? 1 << 1 : 0;

        /// <summary>Whether NumPy's loop for an exponent that stands still computes this power although the exponent reads
        ///     arrays (<see cref="WithTheOtherLoop"/>).</summary>
        private readonly bool _exponentStandsStill;

        /// <summary>An operation with all that is known about it: how it was written, and for a power whether its loop is
        ///     settled.</summary>
        /// <param name="op">The operation.</param>
        /// <param name="left">The first operand.</param>
        /// <param name="right">The second operand.</param>
        /// <param name="isOperator">Whether it was written as an operator (<see cref="IsOperator"/>).</param>
        /// <param name="exponentStandsStill">Whether a power runs the loop for an exponent that stands still.</param>
        /// <exception cref="ArgumentNullException">An operand is null.</exception>
        internal BinaryNode(BinaryOp op, NDExpr left, NDExpr right, bool isOperator, bool exponentStandsStill = false) : this(op, left, right)
        {
            IsOperator = isOperator;
            _exponentStandsStill = exponentStandsStill;
        }

        /// <inheritdoc/>
        internal override bool IsOperator { get; }

        /// <inheritdoc/>
        internal override NDExpr WithTheOtherLoop() => new BinaryNode(_op, _left, _right, IsOperator, exponentStandsStill: true);

        /// <summary>This operation over other operands.</summary>
        /// <param name="left">The first operand.</param>
        /// <param name="right">The second operand.</param>
        /// <returns>This node when neither changed.</returns>
        private BinaryNode Over(NDExpr left, NDExpr right)
            => ReferenceEquals(left, _left) && ReferenceEquals(right, _right) ? this : new BinaryNode(_op, left, right, IsOperator, _exponentStandsStill);

        /// <summary>
        ///     The short form of this node, when it is a power by a literal that has one.
        /// </summary>
        /// <param name="my">The node's dtype.</param>
        /// <returns><see cref="PowerForm.None"/> for every other node. An integer power has only the forms that are exact in
        ///     wrapping arithmetic: NumPy's integer loop multiplies too.</returns>
        private PowerForm FormOf(NPTypeCode my)
        {
            // (One that the evaluation brings has none: IsOfTheFormula.)
            if (_op != BinaryOp.Power || _right is not ConstNode exponent)
                return PowerForm.None;

            if (NDExprVec.IsFloatLane(my))
            {
                // NumPy compares the exponent after converting it to the loop's dtype: 0.50000001 is 0.5 in a float32 power.
                double value = my == NPTypeCode.Single ? (float)exponent.FloatValue : exponent.FloatValue;
                return value == 0 ? PowerForm.One   // either zero
                    : value == 1 ? PowerForm.Base
                    : value == 2 ? PowerForm.Square
                    : value == 0.5 ? PowerForm.SquareRoot
                    : value == -1 ? PowerForm.Reciprocal
                    : PowerForm.None;
            }

            if (!NDExprTypeRules.IsIntegerKind(my) || exponent.Kind is not (NDExprLiteralKind.Int or NDExprLiteralKind.Bool))
                return PowerForm.None;
            return exponent.IntegerValue switch
            {
                0 => PowerForm.One,
                1 => PowerForm.Base,
                2 => PowerForm.Square,
                _ => PowerForm.None,
            };
        }

        /// <summary>
        ///     Emits the power NumPy computes where that is not the plain operation: a literal exponent's short form, and the
        ///     float32 / float64 loops, which depend on whether the exponent stands still.
        /// </summary>
        /// <param name="il">The kernel's IL stream; the node's value, or its vector, is left on its stack.</param>
        /// <param name="ctx">The compile context.</param>
        /// <param name="my">The node's dtype.</param>
        /// <returns>False, with nothing emitted, for a node that is no power and for an integer, float16, complex or decimal
        ///     power without a short form: they have one loop, the operation emitter's.</returns>
        private bool TryEmitPower(ILGenerator il, NDExprCompileContext ctx, NPTypeCode my)
        {
            var form = FormOf(my);
            if (form != PowerForm.None)
            {
                EmitPowerForm(il, ctx, my, form);
                return true;
            }

            if (_op != BinaryOp.Power || !NDExprVec.IsFloatLane(my))
                return false;

            EmitOperandAs(il, ctx, _left, my);
            EmitOperandAs(il, ctx, _right, my);
            // The value of a literal is known not to be one of the five, so only an exponent that differs from call to call has
            // to be compared with them.
            bool compares = _right is not ConstNode && (_exponentStandsStill || ctx.StandsStill(_right));
            if (ctx.VectorMode)
            {
                int bits = ctx.ContainerBits(my);
                if (compares)
                    DirectILKernelGenerator.EmitPowerStrideZeroVectorBody(il, my, bits);
                else
                    DirectILKernelGenerator.EmitPowerLanesBody(il, my, bits);
            }
            else if (compares)
                DirectILKernelGenerator.EmitPowerStrideZeroBody(il, my, my, my);
            else
                DirectILKernelGenerator.EmitScalarOperation(il, BinaryOp.Power, my);
            return true;
        }

        /// <summary>Emits a literal exponent's short form.</summary>
        /// <param name="il">The kernel's IL stream; the node's value, or its vector, is left on its stack.</param>
        /// <param name="ctx">The compile context.</param>
        /// <param name="my">The node's dtype.</param>
        /// <param name="form">The form; not <see cref="PowerForm.None"/>.</param>
        private void EmitPowerForm(ILGenerator il, NDExprCompileContext ctx, NPTypeCode my, PowerForm form)
        {
            if (form == PowerForm.Reciprocal)
                EmitOne();
            // Also where the answer does not need it: NumPy has computed the base before it looks at the exponent, and the base may
            // call a delegate or raise. The JIT drops one that does neither.
            EmitOperandAs(il, ctx, _left, my);
            switch (form)
            {
                case PowerForm.One:
                    il.Emit(OpCodes.Pop);
                    EmitOne();
                    return;
                case PowerForm.Base:
                    return;
                case PowerForm.Square:
                    il.Emit(OpCodes.Dup);
                    EmitArithmetic(BinaryOp.Multiply);
                    return;
                case PowerForm.Reciprocal:
                    EmitArithmetic(BinaryOp.Divide);
                    return;
                default:
                    if (ctx.VectorMode)
                        il.EmitCall(OpCodes.Call, VectorMethodCache.Generic(ctx.ContainerBits(my), "Sqrt",
                            DirectILKernelGenerator.GetClrType(my), paramCount: 1), null);
                    else
                        DirectILKernelGenerator.EmitUnaryScalarOperation(il, UnaryOp.Sqrt, my);
                    return;
            }

            void EmitOne()
            {
                DirectILKernelGenerator.EmitLoadOne(il, my);
                if (ctx.VectorMode)
                    DirectILKernelGenerator.EmitVectorCreateAt(il, my, ctx.ContainerBits(my));
            }

            void EmitArithmetic(BinaryOp op)
            {
                // At most one NaN comes in (the base's), so there is no choice between two to keep in NumPy's order.
                if (ctx.VectorMode)
                {
                    DirectILKernelGenerator.EmitVectorOperationAt(il, op, my, ctx.ContainerBits(my), NaNOperandOrder.Unpinned);
                    return;
                }

                DirectILKernelGenerator.EmitScalarOperation(il, op, my, NaNOperandOrder.Unpinned);
                EmitNormalizeNarrowInt(il, my);
            }
        }
    }

    /// <summary>
    ///     The values of one expression that stand still: one number for the whole evaluation, because they read no array. A
    ///     literal, a 0-d operand hoisted into the kernel's parameters, and whatever is computed from these alone.
    /// </summary>
    /// <remarks>Complete once built, so several threads may read one.</remarks>
    internal sealed class NDExprStillValues
    {
        private readonly bool[] _isParam;
        private readonly NDExprNodeMap<bool> _computed = new();

        /// <summary>Starts with the leaves; <see cref="Of"/> adds the rest.</summary>
        /// <param name="isParam">Per input, whether it is a hoisted 0-d parameter; null for none.</param>
        private NDExprStillValues(bool[] isParam) => _isParam = isParam;

        /// <summary>Finds the still values of an expression.</summary>
        /// <param name="root">The expression, bound.</param>
        /// <param name="isParam">Per input, whether it is a hoisted 0-d parameter; null for none.</param>
        /// <returns>The values.</returns>
        /// <exception cref="InsufficientExecutionStackException">The tree is too deep for this thread
        /// (<see cref="NDExprStack"/>).</exception>
        internal static NDExprStillValues Of(NDExpr root, bool[] isParam)
        {
            var still = new NDExprStillValues(isParam);
            foreach (var node in NDExprSharedNodes.OperandsFirst(root, out _))
            {
                bool all = true;
                for (int k = 0; k < node.OperandCount && all; k++)
                    all = still.Contains(node.OperandAt(k));
                if (all)
                    still._computed.Set(node, true);
            }

            return still;
        }

        /// <summary>Whether no node is computed from numbers alone.</summary>
        internal bool IsEmpty => _computed.Count == 0;

        /// <summary>Whether a value stands still.</summary>
        /// <param name="node">A node of the expression.</param>
        /// <returns>False for one that reads an operand the iterator streams, a 0-d one of a positional program
        ///     included.</returns>
        internal bool Contains(NDExpr node)
            => node is InputNode leaf ? _isParam is not null && _isParam[leaf.Index] : node.IsLeaf || _computed.TryGet(node, out _);
    }

    /// <summary>
    ///     The nodes of one program that have a second loop (<see cref="NDExpr.StepOperands"/>) and read an array where NumPy
    ///     looks. The kernel computes the loop for operands that move, which is right for an ordinary call; <see cref="StandingStill"/>
    ///     finds the calls and the nodes for which it is not.
    /// </summary>
    /// <remarks>Immutable and shared by the calls of its program.</remarks>
    internal sealed class NDExprStepNodes
    {
        /// <summary>An operand of such a node, as its ufunc call receives it.</summary>
        /// <param name="Reads">The streamed inputs it is computed from; none for a value that stands still.</param>
        /// <param name="IsLeaf">Whether it is the caller's array itself, with that array's strides. Any other is a new array to
        ///     NumPy, dense and laid out as the statements before it decide (NDExpr.Layouts.cs).</param>
        /// <param name="Dtype">Its dtype before the call casts it.</param>
        internal readonly record struct Operand(int[] Reads, bool IsLeaf, NPTypeCode Dtype);

        /// <summary>One node.</summary>
        /// <param name="Node">The node.</param>
        /// <param name="Operands">Its operands in the ufunc's order.</param>
        /// <param name="Reads">The streamed inputs all of them read together, which give the call its shape.</param>
        /// <param name="Steps">The operands NumPy looks at, a bit per position (<see cref="NDExpr.StepOperands"/>).</param>
        /// <param name="Loop">The dtype of the loop.</param>
        /// <param name="IsRoot">Whether the node is the expression itself, whose <c>out=</c> and <c>where=</c> are operands of the
        ///     same call.</param>
        internal readonly record struct Entry(NDExpr Node, Operand[] Operands, int[] Reads, int Steps, NPTypeCode Loop, bool IsRoot);

        private readonly Entry[] _entries;
        private readonly int[] _reads;       // the streamed inputs of all the nodes
        private readonly int[] _lookedAt;    // those of them that are themselves an exponent or a bound
        private readonly bool _withRoot;

        /// <summary>Stores the nodes; only <see cref="Of"/> collects them.</summary>
        /// <param name="entries">The nodes, at least one.</param>
        private NDExprStepNodes(Entry[] entries)
        {
            _entries = entries;
            var reads = new SortedSet<int>();
            var lookedAt = new SortedSet<int>();
            foreach (var entry in entries)
            {
                reads.UnionWith(entry.Reads);
                _withRoot |= entry.IsRoot;
                for (int k = 0; k < entry.Operands.Length; k++)
                    if ((entry.Steps >> k & 1) != 0 && entry.Operands[k] is { IsLeaf: true, Reads.Length: 1 } leaf)
                        lookedAt.Add(leaf.Reads[0]);
            }

            _reads = new int[reads.Count];
            reads.CopyTo(_reads);
            _lookedAt = new int[lookedAt.Count];
            lookedAt.CopyTo(_lookedAt);
        }

        /// <summary>
        ///     Finds the nodes of an expression whose loop depends on the shapes and layouts of a call.
        /// </summary>
        /// <param name="root">The expression, bound.</param>
        /// <param name="types">The typing pass's table of it.</param>
        /// <param name="isParam">Per input, whether it is a hoisted 0-d parameter; null for none.</param>
        /// <returns>The nodes, or null when there are none: the kernel is right for every call.</returns>
        /// <exception cref="InsufficientExecutionStackException">The tree is too deep for this thread
        /// (<see cref="NDExprStack"/>).</exception>
        internal static NDExprStepNodes Of(NDExpr root, IReadOnlyDictionary<NDExpr, NPTypeCode> types, bool[] isParam)
        {
            bool any = false;
            foreach (var node in types.Keys)
                any |= node.StepOperands(types) != 0;
            if (!any)
                return null;

            var entries = new List<Entry>();
            var reads = new NDExprNodeMap<int[]>();
            foreach (var node in NDExprSharedNodes.OperandsFirst(root, out _))
            {
                int[] all = Array.Empty<int>();
                for (int k = 0; k < node.OperandCount; k++)
                    all = Union(all, Reads(node.OperandAt(k)));
                reads.Set(node, all);

                int steps = node.StepOperands(types);
                if (steps == 0)
                    continue;
                var operands = new Operand[node.OperandCount];
                bool looksAtAnArray = false;
                for (int k = 0; k < operands.Length; k++)
                {
                    var operand = node.OperandAt(k);
                    operands[k] = new Operand(Reads(operand), operand.IsLeaf, types[operand]);
                    looksAtAnArray |= (steps >> k & 1) != 0 && operands[k].Reads.Length != 0;
                }

                if (looksAtAnArray)
                    entries.Add(new Entry(node, operands, all, steps, types[node], ReferenceEquals(node, root)));
            }

            return entries.Count == 0 ? null : new NDExprStepNodes(entries.ToArray());

            int[] Reads(NDExpr node)
            {
                if (node is InputNode leaf)
                    return isParam is null || !isParam[leaf.Index] ? new[] { leaf.Index } : Array.Empty<int>();
                return !node.IsLeaf && reads.TryGet(node, out var known) ? known : Array.Empty<int>();
            }
        }

        /// <summary>The union of two sorted lists of inputs.</summary>
        /// <param name="a">One list.</param>
        /// <param name="b">The other.</param>
        /// <returns>One of the two when it holds the other, so that a long chain over the same inputs keeps one list.</returns>
        private static int[] Union(int[] a, int[] b)
        {
            if (ReferenceEquals(a, b) || b.Length == 0)
                return a;
            if (a.Length == 0)
                return b;
            var both = new List<int>(a.Length + b.Length);
            for (int i = 0, j = 0; i < a.Length || j < b.Length;)
            {
                int next = j == b.Length || i < a.Length && a[i] <= b[j] ? a[i] : b[j];
                both.Add(next);
                if (i < a.Length && a[i] == next)
                    i++;
                if (j < b.Length && b[j] == next)
                    j++;
            }

            return both.Count == a.Length ? a : both.Count == b.Length ? b : both.ToArray();
        }

        /// <summary>
        ///     The nodes for which NumPy runs its other loop in this call.
        /// </summary>
        /// <param name="program">The program these nodes belong to.</param>
        /// <param name="inputs">The call's inputs.</param>
        /// <param name="out">The call's <c>out=</c>, or null.</param>
        /// <param name="where">The call's <c>where=</c>, or null.</param>
        /// <returns>A flag per node, or null when there are none and the kernel is right. It is null too when the operands do not
        ///     broadcast, which the evaluation reports.</returns>
        /// <remarks>
        ///     A value that has the shape of its call moves, whatever order NumPy walks the axes in and whether it buffers: only a
        ///     value repeated along some axis has to be looked into, and most calls repeat none. That is asked of all the nodes
        ///     together first, with a comparison per input.
        /// </remarks>
        internal bool[] StandingStill(NDExprProgram program, NDArray[] inputs, NDArray @out, NDArray where)
        {
            if (!RepeatsAnInput(inputs, @out, where))
                return null;
            bool[] still = null;
            for (int i = 0; i < _entries.Length; i++)
                if (Repeats(_entries[i], inputs, @out, where) && DefaultEngine.StandsStillInNumPy(program, _entries[i], inputs, @out, where))
                    (still ??= new bool[_entries.Length])[i] = true;
            return still;
        }

        /// <summary>Whether some input is repeated along an axis that another input, <c>out=</c> or <c>where=</c> is longer in, or
        ///     repeats itself.</summary>
        /// <param name="inputs">The call's inputs.</param>
        /// <param name="out">The call's <c>out=</c>, or null.</param>
        /// <param name="where">The call's <c>where=</c>, or null.</param>
        /// <returns>False when all of them have one shape: then every operand of every node has it.</returns>
        private bool RepeatsAnInput(NDArray[] inputs, NDArray @out, NDArray where)
        {
            ulong axes = LongAxes(inputs[_reads[0]]);
            // One element: its step is the array's own or 0, depending on how NumPy makes the call.
            if (axes == 0)
                return true;
            for (int i = 1; i < _reads.Length; i++)
                if (LongAxes(inputs[_reads[i]]) != axes)
                    return true;
            foreach (int input in _lookedAt)
                if (inputs[input].Shape.IsBroadcasted)
                    return true;
            return _withRoot && Joins(axes, @out, where);
        }

        /// <summary>Whether a node's call repeats every operand NumPy looks at, so that all their steps may be 0.</summary>
        /// <param name="entry">The node.</param>
        /// <param name="inputs">The call's inputs.</param>
        /// <param name="out">The call's <c>out=</c>, or null.</param>
        /// <param name="where">The call's <c>where=</c>, or null.</param>
        /// <returns>False when one of them has the shape of the call: it moves.</returns>
        private static bool Repeats(in Entry entry, NDArray[] inputs, NDArray @out, NDArray where)
        {
            ulong axes = 0;
            foreach (int input in entry.Reads)
                axes |= LongAxes(inputs[input]);
            if (axes == 0 || entry.IsRoot && Joins(axes, @out, where))
                return true;
            for (int k = 0; k < entry.Operands.Length; k++)
            {
                var operand = entry.Operands[k];
                if ((entry.Steps >> k & 1) == 0 || operand.Reads.Length == 0)
                    continue;
                ulong own = 0;
                foreach (int input in operand.Reads)
                    own |= LongAxes(inputs[input]);
                if (own == axes && !(operand.IsLeaf && inputs[operand.Reads[0]].Shape.IsBroadcasted))
                    return false;
            }

            return true;
        }

        /// <summary>Whether <c>out=</c> or <c>where=</c> gives a call an axis its inputs do not have, along which all of them are
        ///     repeated.</summary>
        /// <param name="axes">The inputs' axes.</param>
        /// <param name="out">The call's <c>out=</c>, or null.</param>
        /// <param name="where">The call's <c>where=</c>, or null.</param>
        /// <returns>True when one does.</returns>
        private static bool Joins(ulong axes, NDArray @out, NDArray where)
            => @out is not null && (LongAxes(@out) & ~axes) != 0 || where is not null && (LongAxes(where) & ~axes) != 0;

        /// <summary>The axes with extent other than one, including empty axes.</summary>
        /// <param name="array">The array.</param>
        /// <returns>A bit per axis, the last axis lowest, as broadcasting lines them up.</returns>
        internal static ulong LongAxes(NDArray array)
        {
            var dims = array.Shape.dimensions;
            ulong axes = 0;
            for (int k = 0; k < dims.Length; k++)
                if (dims[k] != 1)
                    axes |= 1UL << (dims.Length - 1 - k);
            return axes;
        }

        /// <summary>The expression with NumPy's other loop in some of these nodes.</summary>
        /// <param name="root">The expression the nodes were found in.</param>
        /// <param name="still">A flag per node (<see cref="StandingStill"/>).</param>
        /// <returns>The expression, over the same inputs.</returns>
        /// <exception cref="InsufficientExecutionStackException">The tree is too deep for this thread
        /// (<see cref="NDExprStack"/>).</exception>
        internal NDExpr WithTheOtherLoop(NDExpr root, bool[] still)
        {
            var nodes = new HashSet<NDExpr>(ReferenceEqualityComparer.Instance);
            for (int i = 0; i < still.Length; i++)
                if (still[i])
                    nodes.Add(_entries[i].Node);
            return root.BindArrays(new NDExprBindContext
            {
                NodeRewrite = (node, rebuilt) => nodes.Contains(node) ? rebuilt.WithTheOtherLoop() : null,
            });
        }
    }
}
