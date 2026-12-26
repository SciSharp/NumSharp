using System;
using System.Collections.Generic;

// =============================================================================
// NDExpr.SharedValues.cs — a value that several statements read is computed once where that is cheaper
// =============================================================================
//
// e = np.exp(x - m); e / np.sum(e) computes its exponentials once. np.evaluate runs the sum as a statement of its own
// (NDExpr.Statements.cs) and streams its operand, so nothing is written, and the loop that divides computes e again. For x * x + 1
// that is the cheaper way: two instructions against a store, a load and, over a large array, the memory. For an exponential it takes
// twice as long as NumPy's statements would in this library.
//
// Which it is depends on the expression and on the sizes of a call. So a call of a program that runs in statements asks here: a value
// that several of them read, the loop over the rest included, is evaluated first when computing it again costs more than an array of
// it. The figures are those of the parts that a call repeats (NDExpr.Repeats.cs). No answer depends on it. A value that calls a
// DELEGATE is always evaluated once: how often that runs is visible, and the program's own plan sees to it.
// =============================================================================

namespace NumSharp.Backends.Iteration
{
    /// <summary>
    ///     The values that several statements of one program read, for deciding call by call which to evaluate first.
    /// </summary>
    /// <remarks>Immutable but for the plans it keeps, and shared by the calls of its program.</remarks>
    internal sealed class NDExprSharedValues
    {
        /// <summary>What an array of a value costs beyond the loops that compute it and read it, per element, in additions of a vector
        ///     loop (<see cref="NDExprRepeats.CostOf"/>): a store, a load, and its share of the memory.</summary>
        private const int Storing = 4;

        /// <summary>The plans a program keeps: one per set of values that some call evaluates first. More start over.</summary>
        private const int MostPlans = 16;

        /// <summary>The nodes whose lists are kept on the stack.</summary>
        private const int NodesOnStack = 256;

        /// <summary>What <see cref="_operands"/> holds for a literal.</summary>
        private const int Number = int.MinValue;

        /// <summary>A plan and the values it evaluates first.</summary>
        /// <param name="Values">The values' nodes, descending.</param>
        /// <param name="Plan">The plan.</param>
        /// <param name="Next">The one made before it.</param>
        private sealed record Kept(int[] Values, NDExprStatementPlan Plan, Kept Next);

        /// <summary>What the latest call came to: calls of one expression usually have one shape.</summary>
        /// <param name="Dims">The dimensions of its inputs.</param>
        /// <param name="Plan">The plan, or null for the program's own.</param>
        private sealed record Decided(long[][] Dims, NDExprStatementPlan Plan);

        private readonly NDExpr[] _nodes;      // each after what it reads, the root last
        private readonly int[][] _operands;    // per node and operand: a node, or -1 - an input, or Number
        private readonly long[] _cost;         // per node: what one element of it costs, with all it reads
        private readonly bool[] _isApart;      // per node: a statement of the program's own plan, or a reduction at the root
        private readonly bool[] _isStored;     // per node: some statement needs an array of it anyway
        private long _most;                    // the most that one element of a value can save

        private Kept _plans;
        private int _planCount;
        private Decided _latest;

        /// <summary>Lists the nodes; only <see cref="Of"/> makes one.</summary>
        /// <param name="nodes">The nodes, operands first.</param>
        /// <param name="types">Their dtypes.</param>
        /// <param name="still">Those that are numbers, computed from literals and 0-d parameters alone.</param>
        /// <param name="statements">The nodes that the program's plan runs as statements.</param>
        private NDExprSharedValues(List<NDExpr> nodes, IReadOnlyDictionary<NDExpr, NPTypeCode> types, NDExprStillValues still, HashSet<NDExpr> statements)
        {
            int n = nodes.Count;
            _nodes = nodes.ToArray();
            _operands = new int[n][];
            _cost = new long[n];
            _isApart = new bool[n];
            _isStored = new bool[n];
            var number = new NDExprNodeMap<int>();
            for (int i = 0; i < n; i++)
            {
                var node = _nodes[i];
                number.Set(node, i);
                _isApart[i] = statements.Contains(node) || node is ReduceNode or WeightedAverageNode;
                // The result of a statement is an array, and a number is computed before the loop: neither costs an element anything.
                bool isFree = _isApart[i] || still.Contains(node);
                long cost = isFree ? 0 : NDExprRepeats.CostOf(node, types);
                var operands = _operands[i] = new int[node.OperandCount];
                for (int k = 0; k < operands.Length; k++)
                {
                    var operand = node.OperandAt(k);
                    if (!operand.IsLeaf && number.TryGet(operand, out int at))
                    {
                        operands[k] = at;
                        if (!isFree)
                            cost += _cost[at];
                        _isStored[at] |= _isApart[i] && !(node is ReduceNode { IsStreamed: true });
                    }
                    else
                        operands[k] = operand is InputNode leaf ? -1 - leaf.Index : Number;
                }

                // A node read twice counts twice, so the sum doubles along a chain that shares.
                _cost[i] = Math.Min(cost, long.MaxValue >> 32);
            }
        }

        /// <summary>
        ///     Lists the nodes of a program that runs in statements.
        /// </summary>
        /// <param name="program">The program.</param>
        /// <returns>The nodes, or null when no two statements read a value that costs something to compute.</returns>
        /// <exception cref="InsufficientExecutionStackException">The tree is too deep for this thread
        /// (<see cref="NDExprStack"/>).</exception>
        internal static NDExprSharedValues Of(NDExprProgram program)
        {
            var nodes = NDExprSharedNodes.OperandsFirst(program.Bound, out _);
            var values = new NDExprSharedValues(nodes, program.NodeTypes(), NDExprStillValues.Of(program.Bound, program.IsParam),
                new HashSet<NDExpr>(program.StatementPlan.Nodes, ReferenceEqualityComparer.Instance));
            // As over arrays without end: what is not worth it there never is.
            return values.Choose(null, nodes.Count <= NodesOnStack ? stackalloc int[nodes.Count] : new int[nodes.Count]) > 0 ? values : null;
        }

        /// <summary>
        ///     The plan for one call.
        /// </summary>
        /// <param name="program">The program these nodes belong to.</param>
        /// <param name="inputs">The call's inputs.</param>
        /// <returns>The plan that evaluates some values first, or null for the program's own.</returns>
        internal NDExprStatementPlan PlanFor(NDExprProgram program, NDArray[] inputs)
        {
            var latest = _latest;
            if (latest is not null && HaveDims(inputs, latest.Dims))
                return latest.Plan;

            // Over small operands nothing is worth it, whatever their shapes come to.
            double elements = 1;
            foreach (var input in inputs)
                elements *= Math.Max(1, input.size);
            NDExprStatementPlan plan = null;
            if (elements * _most >= NDExprRepeats.WorthAnEvaluation && TryCountElements(inputs, out var counts))
            {
                Span<int> chosen = _nodes.Length <= NodesOnStack ? stackalloc int[_nodes.Length] : new int[_nodes.Length];
                int count = Choose(counts, chosen);
                if (count > 0)
                    plan = PlanOf(program, chosen[..count]);
            }

            // Two threads may both store theirs, and one is forgotten.
            _latest = new Decided(Array.ConvertAll(inputs, input => input.Shape.dimensions), plan);
            return plan;
        }

        /// <summary>Whether a call's inputs have some dimensions.</summary>
        /// <param name="inputs">The inputs.</param>
        /// <param name="dims">The dimensions, one array per input.</param>
        /// <returns>True when all have.</returns>
        private static bool HaveDims(NDArray[] inputs, long[][] dims)
        {
            for (int i = 0; i < inputs.Length; i++)
            {
                var own = inputs[i].Shape.dimensions;
                if (!ReferenceEquals(own, dims[i]) && !own.AsSpan().SequenceEqual(dims[i]))
                    return false;
            }

            return true;
        }

        /// <summary>Counts the elements of every node's value.</summary>
        /// <param name="inputs">The call's inputs.</param>
        /// <param name="counts">Receives them.</param>
        /// <returns>False when some operands do not fit together, which the evaluation reports.</returns>
        private bool TryCountElements(NDArray[] inputs, out long[] counts)
        {
            counts = new long[_nodes.Length];
            var shapes = new Shape[_nodes.Length];
            for (int i = 0; i < shapes.Length; i++)
            {
                var operands = new Shape[_operands[i].Length];
                for (int k = 0; k < operands.Length; k++)
                {
                    int operand = _operands[i][k];
                    operands[k] = operand >= 0 ? shapes[operand] : operand == Number ? Shape.NewScalar() : inputs[-1 - operand].Shape;
                }

                if (!_nodes[i].TryShapeOver(operands, out shapes[i]))
                    return false;
                counts[i] = shapes[i].size;
            }

            return true;
        }

        /// <summary>
        ///     Chooses the values to evaluate first.
        /// </summary>
        /// <param name="counts">The elements of every node's value; null for as many as it takes.</param>
        /// <param name="chosen">Receives the nodes, readers before what they read; as long as there are nodes.</param>
        /// <returns>How many there are.</returns>
        /// <remarks>
        ///     A value that is evaluated first is read by one loop from then on, and so is all that only it reads. The loops are told apart
        ///     however many there are: a network and its gradient have a few per layer. With a bit for each of the first 64, everything
        ///     behind them was computed again by every loop that reads it, a chain of 500 layers in 2.9 s instead of 17 ms.
        /// </remarks>
        private int Choose(long[] counts, Span<int> chosen)
        {
            int n = _nodes.Length, loops = 1, count = 0;
            // Per node the loops that compute it, ascending. Readers come before what they read.
            var computedIn = new int[n][];
            computedIn[n - 1] = new[] { 0 };
            for (int i = n - 1; i >= 0; i--)
            {
                var own = computedIn[i];
                int again = own.Length - 1;
                if (!_isApart[i] && i < n - 1 && again > 0 && IsWorthIt(i, again, counts))
                {
                    chosen[count++] = i;
                    own = new[] { loops++ };
                }

                foreach (int operand in _operands[i])
                    if (operand >= 0)
                        // Each operand of a statement is evaluated on its own.
                        computedIn[operand] = Both(computedIn[operand], _isApart[i] ? new[] { loops++ } : own);
            }

            return count;
        }

        /// <summary>The loops of two readers together.</summary>
        /// <param name="a">Some loops, ascending, or null for none.</param>
        /// <param name="b">Others.</param>
        /// <returns>All of them, ascending. One of the two arrays when it has all: most nodes are computed by the loop that computes
        ///     their reader, and share its list.</returns>
        private static int[] Both(int[] a, int[] b)
        {
            if (a is null || ReferenceEquals(a, b))
                return b;
            var all = new int[a.Length + b.Length];
            int i = 0, k = 0, n = 0;
            while (i < a.Length || k < b.Length)
            {
                int next = k == b.Length || i < a.Length && a[i] <= b[k] ? a[i] : b[k];
                if (i < a.Length && a[i] == next)
                    i++;
                if (k < b.Length && b[k] == next)
                    k++;
                all[n++] = next;
            }

            return n == a.Length ? a : n == b.Length ? b : all[..n];
        }

        /// <summary>Whether evaluating a value first pays.</summary>
        /// <param name="node">The value.</param>
        /// <param name="again">How many loops would compute it a second time.</param>
        /// <param name="counts">The elements of every node's value, or null.</param>
        /// <returns>True when it does; never for a formula of literals.</returns>
        private bool IsWorthIt(int node, int again, long[] counts)
        {
            if (!_nodes[node].Holds(NDExprContent.Input))
                return false;   // without a limit too: nothing is there to evaluate it over
            long saved = again * _cost[node] - (_isStored[node] ? 0 : Storing);
            if (counts is null)
            {
                _most = Math.Max(_most, saved);
                return saved > 0;
            }

            return NDExprRepeats.WorthAnEvaluation == 0 || (double)counts[node] * saved >= NDExprRepeats.WorthAnEvaluation;
        }

        /// <summary>The plan that evaluates some values first.</summary>
        /// <param name="program">The program.</param>
        /// <param name="values">The values' nodes, as <see cref="Choose"/> lists them.</param>
        /// <returns>The plan, made at the first call that needs it.</returns>
        private NDExprStatementPlan PlanOf(NDExprProgram program, ReadOnlySpan<int> values)
        {
            var kept = _plans;
            for (var plan = kept; plan is not null; plan = plan.Next)
                if (values.SequenceEqual(plan.Values))
                    return plan.Plan;

            var first = new HashSet<NDExpr>(ReferenceEqualityComparer.Instance);
            foreach (int value in values)
                first.Add(_nodes[value]);
            // Two threads may both make it, to the same effect.
            var made = NDExprStack.WithRoom(() => NDExprStatementPlan.TryLower(program.Bound, program.InputTypes, program.IsParam, program.NodeTypes(), first));
            bool full = _planCount >= MostPlans;
            _plans = new Kept(values.ToArray(), made, full ? null : kept);
            _planCount = full ? 1 : _planCount + 1;
            return made;
        }
    }

    public sealed partial class ReduceNode
    {
        /// <summary>Whether the reduction usually runs without an array of its operand (DefaultEngine.Evaluate.Reduce.cs). The spreads, the
        ///     medians and np.nanmean, and any with a start value, a mask or a dtype, are given one.</summary>
        internal bool IsStreamed => !_args.HasOperands && _args.Dtype is null
            && _kind is NDExprReduceKind.Sum or NDExprReduceKind.Prod or NDExprReduceKind.Mean or NDExprReduceKind.Min or NDExprReduceKind.Max or NDExprReduceKind.NanMin or NDExprReduceKind.NanMax
                or NDExprReduceKind.Any or NDExprReduceKind.All or NDExprReduceKind.ArgMax or NDExprReduceKind.ArgMin;
    }
}
