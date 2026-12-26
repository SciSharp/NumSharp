using System;
using System.Collections.Generic;
using System.Threading;
using NumSharp.Backends.Kernels;

// =============================================================================
// NDExpr.Statements.cs — the parts of a tree np.evaluate runs as NumPy statements of their own, before the fused kernel
// =============================================================================
//
// np.evaluate promises the answer of the unfused NumPy sequence and fuses that sequence into one pass. Some kinds of node
// cannot be fused and keep that promise, so each is LOWERED into a statement: per call its operands are evaluated on their
// own (a leaf as it is, a literal as the Python scalar NumPy would see, a computed subtree into the fresh array NumPy's
// ufunc would allocate — its K-order layout), the statement runs over whole arrays, and its result joins the rest of the
// tree as a positional input. The rest stays fused. A statement's operands are lowered before it, so they never hold one.
//
//   • a REDUCTION below the root: (x - mean(x)) / std(x). Its value depends on every element of its operand, so it is there before
//     the loop that reads it starts. It is evaluated like a reduction at the root of an expression, its operand streamed where
//     that is possible (DefaultEngine.Evaluate.Reduce.cs), and what reads it stays fused: a softmax over an axis,
//     exp(x - m) / sum(exp(x - m)) with m = max(x), is a maximum, a streamed sum and one elementwise pass.
//   • float32 / float64 fmax / fmin (parity QA-20). NumPy gives a ±0 tie and a NaN pair one answer inside whole SIMD
//     vectors of an inner-loop call and the C library's answer elsewhere (DefaultEngine, Default.FMaxFMin.Positions.cs), so
//     an element's bits depend on where it falls in the calls NumPy makes for that ufunc call: on the operands' layouts, the
//     broadcast, NpyIter's buffering. A fused kernel has no such calls and would answer every element by one rule; the
//     engine's np.fmax / np.fmin has NumPy's. Only float32 / float64 nodes (float16, the integers and complex have
//     position-independent loops), and only over at least one array: a constant-only fmax stays fused.
//   • a value that calls a DELEGATE and that several statements read: an operand of each of two fmax calls, a reduction's
//     operand and its where= mask, an average's values and weights. Every statement is evaluated separately, so the delegate
//     would be called again for each, and a random source or a counter would answer differently. NumPy computes v = f(x)
//     once; so does the statement (NDExprSharedNodes.CallsReadByStatements). Inside ONE kernel a shared value needs no
//     statement: it is kept in a local (NDExpr.SharedNodes.cs).
//   • a value that calls a delegate and READS NO ARRAY: x + f(k) with a 0-d k. NumPy calls f once and adds one number to
//     every element; the kernel would call it for each of them.
//   • a function that needs its operands whole, np.isin for one (NDExpr.ArrayFunctions.cs). No kernel computes it.
// =============================================================================

namespace NumSharp.Backends.Iteration
{
    public sealed partial class BinaryNode
    {
        /// <summary>The binary op this node applies (read by the lowering, which makes statements of fmax / fmin only).</summary>
        public BinaryOp Op => _op;
    }

    /// <summary>
    /// One statement of a <see cref="NDExprStatementPlan"/>. Immutable and shared by every call of its program.
    /// </summary>
    internal abstract class NDExprStatement
    {
        /// <summary>The operands, in the statement's argument order. Each is evaluated for this statement alone.</summary>
        internal readonly NDExprStatementOperand[] Operands;

        /// <summary>The dtype of the result: the remainder reads it as an input of this dtype.</summary>
        internal readonly NPTypeCode Dtype;

        /// <summary>Stores the parts.</summary>
        /// <param name="dtype">The result's dtype.</param>
        /// <param name="operands">The operands.</param>
        protected NDExprStatement(NPTypeCode dtype, params NDExprStatementOperand[] operands)
        {
            Dtype = dtype;
            Operands = operands;
        }

        /// <summary>Whether the statement is a ufunc call, which takes the evaluation's <c>out=</c> and <c>where=</c> itself when
        /// it is the whole expression: NumPy's masked or <c>out=</c> call has inner-loop positions of its own. The layout of its
        /// result is that of a ufunc over its two operands.</summary>
        internal virtual bool TakesOutAndWhere => false;

        /// <summary>Whether NumPy's function has an <c>out=</c> of its own rules, which it gets when it is the whole
        /// expression and there is no <c>where=</c>, no cast and no other casting rule.</summary>
        internal virtual bool TakesOut => TakesOutAndWhere;

        /// <summary>Runs the statement for one call.</summary>
        /// <param name="engine">The engine evaluating the call.</param>
        /// <param name="args">The operands' arrays, parallel to <see cref="Operands"/>.</param>
        /// <param name="out">The evaluation's <c>out=</c> when the statement takes it, or null.</param>
        /// <param name="where">The evaluation's <c>where=</c> when the statement takes it, or null.</param>
        /// <returns>The result: a fresh array, <paramref name="out"/>, or one of <paramref name="args"/> that the call
        /// made.</returns>
        internal abstract NDArray Run(DefaultEngine engine, NDArray[] args, NDArray @out, NDArray where);
    }

    /// <summary>
    /// A program's statements (see the file header) in evaluation order, and the remainder tree over the original inputs
    /// followed by one positional input per statement result. Immutable and shared by every call of its program; the remainder's
    /// and each computed operand's programs cache on their own roots.
    /// </summary>
    internal sealed class NDExprStatementPlan
    {
        /// <summary>The statements, inner first (one reads only original inputs and earlier statements' results).</summary>
        internal readonly NDExprStatement[] Statements;

        /// <summary>The node of the lowered tree that each statement computes. When a statement is refused, an elementwise one
        /// that NumPy runs before it may not fit either, and NumPy names that one.</summary>
        internal readonly NDExpr[] Nodes;

        private readonly NDExpr _remainder;   // over the plan's inputs
        private NDExprPart _remainderPart;

        /// <summary>The tree with every lowered node replaced by the positional leaf of its result, over just the plan's inputs that it
        /// reads (an original input index, or <c>InputCount + k</c> for statement <c>k</c>'s result), so an input only the statements
        /// read joins neither its broadcast nor its iterator.</summary>
        internal NDExprPart Remainder => NDExprPart.FirstUse(ref _remainderPart, _remainder);

        /// <summary>The number of original inputs (statement <c>k</c>'s result is input <c>InputCount + k</c> of the plan).</summary>
        internal readonly int InputCount;

        /// <summary>One of several expressions, in the order in which NumPy computes them.</summary>
        internal sealed class Turn
        {
            private readonly NDExpr _rest;   // over the plan's inputs
            private NDExprPart _item;

            /// <summary>How many of the plan's statements are there when it is computed: its own, and those of the expressions before
            ///     it.</summary>
            internal readonly int Statements;

            /// <summary>Whether nothing shows when it is computed after a later one: it runs none of the caller's code, and refuses
            ///     nothing but its operands' shapes and its <c>out=</c>.</summary>
            internal readonly bool MayWait;

            /// <summary>The plan's input that is the expression's value, or -1 when something is left to compute.</summary>
            internal int Value => _rest is InputNode leaf ? leaf.Index : -1;

            /// <summary>What the statements leave of it, over the plan's inputs that it reads.</summary>
            internal NDExprPart Item => NDExprPart.FirstUse(ref _item, _rest);

            /// <summary>Stores what is known of it.</summary>
            /// <param name="statements">The statements before it.</param>
            /// <param name="rest">What they leave of it, over the plan's inputs.</param>
            /// <param name="mayWait">Whether it may be computed after a later one.</param>
            internal Turn(int statements, NDExpr rest, bool mayWait)
            {
                Statements = statements;
                _rest = rest;
                MayWait = mayWait;
            }
        }

        /// <summary>For a program over several expressions, each of them; null for one.</summary>
        internal readonly Turn[] Turns;

        private int[][] _readUpTo;

        /// <summary>
        /// Per statement, those whose results it is the last to read: no later statement reads them, no expression and not the
        /// remainder.
        /// </summary>
        /// <remarks>
        /// A call gives the memory of such a result back at once, and the next result gets it while it is still in the cache. Kept until
        /// the end, the values between the layers of a network came to lie in new memory each, which the system clears page by page: a
        /// training step took half as long again. Listed by the first call that runs the plan, which needs every operand in the form
        /// that this reads (<see cref="NDExprStatementOperand.Part"/>).
        /// </remarks>
        internal int[][] ReadUpTo
        {
            get
            {
                if (Volatile.Read(ref _readUpTo) is { } known)
                    return known;
                // Two threads may both list them, to the same effect.
                known = NDExprStack.WithRoom(List);
                Volatile.Write(ref _readUpTo, known);
                return known;

                int[][] List()
                {
                    int count = Statements.Length;
                    var last = new int[count];
                    for (int s = 0; s < count; s++)
                        foreach (var operand in Statements[s].Operands)
                            if (operand.IsComputed)
                                foreach (int input in operand.Part.Inputs)
                                    IsReadBy(s, input);
                            else
                                IsReadBy(s, operand.Input);

                    // The remainder reads what all expressions read, whether they are computed with it or before. (One that is a leaf is the
                    // last statement's result, which no statement reads.)
                    foreach (var node in NDExprSharedNodes.OperandsFirst(_remainder, out _))
                        for (int k = 0; k < node.OperandCount; k++)
                            if (node.OperandAt(k) is InputNode leaf)
                                IsReadBy(-1, leaf.Index);

                    var lists = new List<int>[count];
                    for (int k = 0; k < count; k++)
                        // (The first statement reads no other's result, so 0 is nobody.)
                        if (last[k] > 0)
                            (lists[last[k]] ??= new List<int>()).Add(k);
                    return Array.ConvertAll(lists, list => list?.ToArray() ?? Array.Empty<int>());

                    void IsReadBy(int statement, int input)
                    {
                        if (input >= InputCount)
                            last[input - InputCount] = statement;
                    }
                }
            }
        }

        /// <summary>Stores a plan; only <see cref="Lower"/> builds one.</summary>
        /// <param name="statements">The statements.</param>
        /// <param name="nodes">The node each of them computes.</param>
        /// <param name="remainder">The remainder tree, over the plan's inputs.</param>
        /// <param name="inputCount">The original input count.</param>
        /// <param name="turns">Several expressions one by one, or null for one.</param>
        private NDExprStatementPlan(NDExprStatement[] statements, NDExpr[] nodes, NDExpr remainder, int inputCount, Turn[] turns)
        {
            Turns = turns;
            Statements = statements;
            Nodes = nodes;
            _remainder = remainder;
            InputCount = inputCount;
        }

        /// <summary>Whether the remainder's root is a reduction.</summary>
        internal bool IsReduction => _remainder is ReduceNode or WeightedAverageNode;

        /// <summary>
        /// Whether the remainder is just the LAST statement's result — the expression was one float fmax / fmin at its root, so
        /// that statement can take the call's out= / where= itself.
        /// </summary>
        internal bool RootIsLastStatement => _remainder is InputNode leaf && leaf.Index == InputCount + Statements.Length - 1;

        /// <summary>
        /// Lowers a bound tree's reductions below the root, its float32 / float64 fmax / fmin nodes, the functions that need their
        /// operands whole, and the delegate values that NumPy computes once, into statements; null when it has none of them.
        /// </summary>
        /// <param name="bound">The bound tree (positional leaves).</param>
        /// <param name="inputTypes">The program's input dtypes.</param>
        /// <param name="isParam">Per input, whether it is a hoisted 0-d parameter; null for none.</param>
        /// <param name="nodeTypes">The typing pass's table of the tree.</param>
        /// <param name="first">Values to evaluate first besides those, computed nodes below the root (<see cref="NDExprSharedValues"/>);
        /// null for none.</param>
        /// <returns>The plan, or null.</returns>
        internal static NDExprStatementPlan TryLower(NDExpr bound, NPTypeCode[] inputTypes, bool[] isParam,
            IReadOnlyDictionary<NDExpr, NPTypeCode> nodeTypes, HashSet<NDExpr> first = null)
        {
            HashSet<NDExpr> fmax = null;
            foreach (var (node, type) in nodeTypes)
                if (node is BinaryNode { Op: BinaryOp.FMax or BinaryOp.FMin } && type is NPTypeCode.Single or NPTypeCode.Double)
                    (fmax ??= new HashSet<NDExpr>(ReferenceEqualityComparer.Instance)).Add(node);
            // A float fmax over constants alone is counted here and stays fused below: a delegate's value it shares with the
            // rest is then stored where a local would do. Several expressions may be evaluated one by one (NDExpr.Tuple.cs).
            var once = NDExprSharedNodes.CallsReadByStatements(bound, node => node is ArrayFunctionNode or TupleNode || fmax is not null && fmax.Contains(node));
            if (bound.Holds(NDExprContent.Call))
                AddStillCalls(bound, isParam, ref once);
            if (fmax is null && once is null && first is null && !bound.Holds(NDExprContent.ArrayFunction) && !ReducesInside(bound))
                return null;

            // One of several expressions that no other reads is a root like the only one: it has the call's out= under its own rule.
            var roots = (bound as TupleNode)?.ReadByNoOther();
            return Lower(bound, inputTypes.Length, (node, rebuilt) =>
            {
                if (roots is not null && roots.Contains(node))
                    return null;
                if (node is ReduceNode or WeightedAverageNode)
                    return ReferenceEquals(node, bound) ? null : new NDExprValueStatement(NDExprStatementOperand.Of(rebuilt), nodeTypes[node]);

                if (rebuilt is ArrayFunctionNode function)
                {
                    var operands = new NDExprStatementOperand[function.OperandCount];
                    for (int i = 0; i < operands.Length; i++)
                        operands[i] = NDExprStatementOperand.Of(function.OperandAt(i));
                    return new NDExprArrayStatement(function.Function, function.Number, nodeTypes[node], operands);
                }

                if (fmax is not null && fmax.Contains(node))
                {
                    var left = rebuilt.OperandAt(0);
                    var right = rebuilt.OperandAt(1);
                    // An operand must be something NumPy's unfused call holds: an array (it reads an input) or a bare literal
                    // (a Python scalar). An arithmetic expression of literals has no temporary, and a constant-only fmax
                    // keeps its weak NEP 50 type in the fused tree: neither is lowered.
                    bool leftReads = left.Holds(NDExprContent.Input), rightReads = right.Holds(NDExprContent.Input);
                    if ((leftReads || rightReads) && (leftReads || left is ConstNode) && (rightReads || right is ConstNode))
                        return new NDExprUfuncStatement(((BinaryNode)node).Op, NDExprStatementOperand.Of(left),
                            NDExprStatementOperand.Of(right), nodeTypes[node]);
                }

                return once is not null && once.Contains(node) || first is not null && first.Contains(node)
                    ? new NDExprValueStatement(NDExprStatementOperand.Of(rebuilt), nodeTypes[node])
                    : null;
            }, nodeTypes);
        }

        /// <summary>Whether an expression reduces something on the way to its value, and not only at the end.</summary>
        /// <param name="root">The expression.</param>
        /// <returns>True for a reduction anywhere below the root, an argument of the root's own reduction included
        ///     (<c>Var(x, 1, mean: Mean(x, 1, keepdims: true))</c>).</returns>
        internal static bool ReducesInside(NDExpr root)
        {
            if (!root.Holds(NDExprContent.Reduction))
                return false;
            if (root is not (ReduceNode or WeightedAverageNode))
                return true;
            for (int k = 0; k < root.OperandCount; k++)
                if (root.OperandAt(k).Holds(NDExprContent.Reduction))
                    return true;
            return false;
        }

        /// <summary>The plan that evaluates some values before the rest of a tree.</summary>
        /// <param name="bound">The bound tree.</param>
        /// <param name="inputCount">The number of its inputs.</param>
        /// <param name="values">The nodes to evaluate first, at least one, none of them a leaf or the root.</param>
        /// <param name="nodeTypes">The typing pass's table of the tree; null for one over text, which has none.</param>
        /// <returns>The plan.</returns>
        /// <exception cref="InsufficientExecutionStackException">The tree is too deep for this thread
        /// (<see cref="NDExprStack"/>).</exception>
        internal static NDExprStatementPlan EvaluatingFirst(NDExpr bound, int inputCount, HashSet<NDExpr> values,
            IReadOnlyDictionary<NDExpr, NPTypeCode> nodeTypes)
            => Lower(bound, inputCount, (node, rebuilt)
                => values.Contains(node) ? new NDExprValueStatement(NDExprStatementOperand.Of(rebuilt), nodeTypes?[node] ?? NPTypeCode.Empty) : null, nodeTypes);

        /// <summary>Takes statements out of a tree.</summary>
        /// <param name="bound">The bound tree.</param>
        /// <param name="inputCount">The number of its inputs.</param>
        /// <param name="statementOf">Asked for every node, with the node over what already took its operands' place: the statement
        /// that computes it, or null for one that stays.</param>
        /// <param name="nodeTypes">The typing pass's table of the tree; null for one over text.</param>
        /// <returns>The plan, or null when every node stays.</returns>
        private static NDExprStatementPlan Lower(NDExpr bound, int inputCount, Func<NDExpr, NDExpr, NDExprStatement> statementOf,
            IReadOnlyDictionary<NDExpr, NPTypeCode> nodeTypes)
        {
            var statements = new List<NDExprStatement>();
            var nodes = new List<NDExpr>();
            var remainder = bound.BindArrays(new NDExprBindContext
            {
                NodeRewrite = (node, rebuilt) =>
                {
                    if (statementOf(node, rebuilt) is not { } statement)
                        return null;
                    statements.Add(statement);
                    nodes.Add(node);
                    return NDExpr.Input(inputCount + statements.Count - 1);   // the leaf that stands for its result
                },
            });
            if (statements.Count == 0)
                return null;

            var turns = bound is TupleNode ? TurnsOf(bound, remainder, nodes, nodeTypes) : null;
            return new NDExprStatementPlan(statements.ToArray(), nodes.ToArray(), remainder, inputCount, turns);
        }

        /// <summary>Lists several expressions with what each needs before it is computed.</summary>
        /// <param name="bound">The tuple.</param>
        /// <param name="remainder">What the statements leave of it, over the plan's inputs.</param>
        /// <param name="nodes">The node of each statement.</param>
        /// <param name="nodeTypes">The typing pass's table of the tuple; null for expressions over text.</param>
        /// <returns>The expressions.</returns>
        /// <remarks>Every node is looked at once, however many of the expressions read it: the gradients of a network are as many as its
        ///     weights, and each holds the whole network.</remarks>
        private static Turn[] TurnsOf(NDExpr bound, NDExpr remainder, List<NDExpr> nodes, IReadOnlyDictionary<NDExpr, NPTypeCode> nodeTypes)
        {
            var number = new Dictionary<NDExpr, int>(ReferenceEqualityComparer.Instance);
            foreach (var node in nodes)
                number.Add(node, number.Count);
            var turns = new Turn[bound.OperandCount];
            // The statements stand in the order of the expressions that read them first. So what an earlier expression holds needs none
            // that is not there already.
            int needed = 0;
            var seen = new HashSet<NDExpr>(ReferenceEqualityComparer.Instance);
            var harmless = new HashSet<NDExpr>(ReferenceEqualityComparer.Instance);
            var open = new Stack<NDExpr>();
            for (int i = 0; i < turns.Length; i++)
            {
                var item = bound.OperandAt(i);
                open.Push(item);
                while (open.TryPop(out var node))
                {
                    if (!seen.Add(node))
                        continue;
                    if (number.TryGetValue(node, out int statement))
                        needed = Math.Max(needed, statement + 1);
                    for (int k = 0; k < node.OperandCount; k++)
                        open.Push(node.OperandAt(k));
                }

                var rest = remainder.OperandAt(i);
                bool mayWait = rest.IsLeaf || nodeTypes is not null && rest is not (ReduceNode or WeightedAverageNode or ArrayFunctionNode)
                    && !NDExprTuplePlan.MayStop(item, nodeTypes, harmless, number);
                turns[i] = new Turn(needed, rest, mayWait);
            }

            return turns;
        }

        /// <summary>
        /// Adds the largest values that call a delegate and read no array.
        /// </summary>
        /// <param name="bound">The bound tree.</param>
        /// <param name="isParam">Per input, whether it is a hoisted 0-d parameter; null for none.</param>
        /// <param name="values">The values to evaluate once so far, or null; receives them.</param>
        private static void AddStillCalls(NDExpr bound, bool[] isParam, ref HashSet<NDExpr> values)
        {
            var still = NDExprStillValues.Of(bound, isParam);
            foreach (var reader in NDExprSharedNodes.OperandsFirst(bound, out _))
            {
                if (still.Contains(reader))
                    continue;   // part of a larger one
                for (int k = 0; k < reader.OperandCount; k++)
                    if (reader.OperandAt(k) is var value && value.Holds(NDExprContent.Call) && still.Contains(value))
                        (values ??= new HashSet<NDExpr>(ReferenceEqualityComparer.Instance)).Add(value);
            }
        }

        /// <summary>An <see cref="NDExprArrayFunction"/> as a statement before the fused rest.</summary>
        private sealed class NDExprArrayStatement : NDExprStatement
        {
            private readonly NDExprArrayFunction _function;
            private readonly int _number;

            /// <summary>Stores the call.</summary>
            /// <param name="function">The function.</param>
            /// <param name="number">Its number among the objects that the evaluation brings, or -1.</param>
            /// <param name="dtype">The dtype of its result.</param>
            /// <param name="operands">Its operands.</param>
            public NDExprArrayStatement(NDExprArrayFunction function, int number, NPTypeCode dtype, NDExprStatementOperand[] operands) : base(dtype, operands)
            {
                _function = function;
                _number = number;
            }

            /// <inheritdoc/>
            internal override bool TakesOut => _function.HasOut;

            /// <inheritdoc/>
            /// <exception cref="Exception">NumPy's refusal.</exception>
            /// <remarks>In a scope of its own: an engine's member leaves its temporaries to the scope of the np.* function that calls it,
            ///     and here no such function does.</remarks>
            [NDScoped]
            internal override NDArray Run(DefaultEngine engine, NDArray[] args, NDArray @out, NDArray where)
            {
                var result = NDExprArrayFunction.Current(_function, _number).Run(engine, args, @out);
                // An evaluation answers with an array, where the function may have given NumPy's scalar.
                return ReferenceEquals(result, @out) ? result : DefaultEngine.AsOwnWriteableResult(result);
            }
        }

        /// <summary><c>np.fmax</c> / <c>np.fmin</c> of two operands at the node's float loop dtype.</summary>
        private sealed class NDExprUfuncStatement : NDExprStatement
        {
            /// <summary><see cref="BinaryOp.FMax"/> or <see cref="BinaryOp.FMin"/>.</summary>
            private readonly BinaryOp Op;

            /// <summary>Stores the call.</summary>
            /// <param name="op">The op.</param>
            /// <param name="left">The first operand.</param>
            /// <param name="right">The second operand.</param>
            /// <param name="dtype">The node's NEP 50 dtype (float32 or float64).</param>
            public NDExprUfuncStatement(BinaryOp op, NDExprStatementOperand left, NDExprStatementOperand right, NPTypeCode dtype)
                : base(dtype, left, right)
                => Op = op;

            /// <inheritdoc/>
            internal override bool TakesOutAndWhere => true;

            /// <inheritdoc/>
            /// <remarks><c>dtype=</c> is the node's NEP 50 dtype: the fused typing reads a 0-d array as strong, which the engine (it
            /// takes any 0-d operand for a Python scalar) would not. It never changes NumPy's loop.</remarks>
            /// <exception cref="IncorrectShapeException">The operands do not broadcast, or not into <paramref name="out"/>.</exception>
            /// <exception cref="TypeError"><paramref name="out"/> cannot hold the result's dtype.</exception>
            internal override NDArray Run(DefaultEngine engine, NDArray[] args, NDArray @out, NDArray where)
                => engine.ExecuteBinaryOp(args[0], args[1], Op, @out, where, Dtype);
        }

        /// <summary>A value that is evaluated once, before what reads it: a reduction, a value that calls a delegate and is read by
        /// several statements or reads no array, or one that the call would repeat (NDExpr.Repeats.cs).</summary>
        private sealed class NDExprValueStatement : NDExprStatement
        {
            /// <summary>Stores the value.</summary>
            /// <param name="value">The computed subtree.</param>
            /// <param name="dtype">Its dtype.</param>
            public NDExprValueStatement(NDExprStatementOperand value, NPTypeCode dtype) : base(dtype, value)
            {
            }

            /// <inheritdoc/>
            /// <remarks>Evaluating the operand was the statement: its array is the result, and the call keeps it.</remarks>
            internal override NDArray Run(DefaultEngine engine, NDArray[] args, NDArray @out, NDArray where) => args[0];
        }
    }
}
