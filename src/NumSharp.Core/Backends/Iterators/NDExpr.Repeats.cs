using System;
using System.Collections.Generic;
using NumSharp.Backends.Kernels;

// =============================================================================
// NDExpr.Repeats.cs — a part over an operand that a call repeats is computed once per element of that operand
// =============================================================================
//
// m * np.exp(row) over a 256 x 256 m is 256 exponentials and a loop of products: NumPy computes np.exp(row) first and
// broadcasts the result. The fused loop walks the elements of the RESULT, so it computed each exponential 256 times, 20 times
// slower than the statements, and called a delegate that often too: with a counter for f, m + f(row) was 1 to 12 where NumPy
// adds one row of 1 to 4 to every line.
//
// Which parts those are is a matter of a call's shapes, not of the expression. So a call whose operands differ in shape asks
// here: the largest parts that have fewer elements than what reads them are evaluated first, each over its own operands, and
// the rest runs over their results (NDExprStatementPlan, the machinery of the statements that are always apart). A part is
// evaluated like any expression, so sin(row + column[:k]) in it is looked at in the same way.
//
// That costs an evaluation and an array, a few hundred nanoseconds: over small operands the loop repeats the work instead
// (WorthAnEvaluation). A part that calls a DELEGATE is always evaluated first, because how often it runs is visible.
// =============================================================================

namespace NumSharp.Backends.Iteration
{
    /// <summary>
    ///     The nodes of one program, for finding the parts of it that a call would compute over and over.
    /// </summary>
    /// <remarks>Immutable but for the plans it keeps, and shared by the calls of its program.</remarks>
    internal sealed class NDExprRepeats
    {
        /// <summary>How much computing has to be saved for a part to be evaluated first, in additions of one element
        ///     (<see cref="CostOf"/>). 0 evaluates first whatever is computed twice, the values that several statements read included
        ///     (<see cref="NDExprSharedValues"/>).</summary>
        /// <remarks>An evaluation and its array cost some 300 ns more than the loop that reads it, in which a vector loop makes
        ///     about this many additions. Measured over matrices of 32 to 65,536 elements with functions, roots and arithmetic of a
        ///     row or a column, float64 and float32: the faster way is taken, or the two are within a tenth. The answers do not
        ///     depend on it. Settable for tests.</remarks>
        internal static long WorthAnEvaluation = 5000;

        /// <summary>The plans a program keeps: one per set of parts that some call needed. More start over, so that shapes that
        ///     change from call to call cannot collect plans without end.</summary>
        private const int MostPlans = 16;

        /// <summary>The bit of <see cref="AxesOf"/> that says that some array is read; the others are axes.</summary>
        private const ulong ReadsAnArray = 1UL << 63;

        /// <summary>What <see cref="_operands"/> holds for a literal or a hoisted 0-d operand.</summary>
        private const int Number = int.MinValue;

        /// <summary>A plan and the parts it evaluates.</summary>
        /// <param name="Parts">The parts' nodes, ascending.</param>
        /// <param name="Plan">The plan.</param>
        /// <param name="Next">The one made before it.</param>
        private sealed record Kept(int[] Parts, NDExprStatementPlan Plan, Kept Next);

        private readonly NDExpr[] _nodes;      // each after what it reads, the root last
        private readonly int[][] _operands;    // per node and operand: a node, or -1 - an input, or Number
        private readonly long[] _cost;         // per node: what one element of it costs, with all it reads
        private readonly bool _calls;

        private Kept _plans;
        private int _planCount;

        /// <summary>Lists the nodes; only <see cref="Of"/> makes one.</summary>
        /// <param name="nodes">The nodes, operands first.</param>
        /// <param name="types">Their dtypes.</param>
        /// <param name="isParam">Per input, whether it is a hoisted 0-d parameter; null for none.</param>
        private NDExprRepeats(List<NDExpr> nodes, IReadOnlyDictionary<NDExpr, NPTypeCode> types, bool[] isParam)
        {
            _nodes = nodes.ToArray();
            _operands = new int[_nodes.Length][];
            _cost = new long[_nodes.Length];
            _calls = _nodes[^1].Holds(NDExprContent.Call);
            var number = new NDExprNodeMap<int>();
            for (int i = 0; i < _nodes.Length; i++)
            {
                var node = _nodes[i];
                number.Set(node, i);
                long cost = CostOf(node, types);
                var operands = _operands[i] = new int[node.OperandCount];
                for (int k = 0; k < operands.Length; k++)
                {
                    var operand = node.OperandAt(k);
                    if (!operand.IsLeaf && number.TryGet(operand, out int at))
                    {
                        operands[k] = at;
                        cost += _cost[at];
                    }
                    else
                        operands[k] = operand is InputNode leaf && (isParam is null || !isParam[leaf.Index]) ? -1 - leaf.Index : Number;
                }

                // A node read twice counts twice, so the sum doubles along a chain that shares.
                _cost[i] = Math.Min(cost, long.MaxValue >> 32);
            }
        }

        /// <summary>
        ///     Lists the nodes of a program.
        /// </summary>
        /// <param name="program">The program: one that runs as a loop or a reduction, not over text and not in statements.</param>
        /// <returns>The nodes, or null when no call can repeat a part: everything below the root is an operand.</returns>
        /// <exception cref="InsufficientExecutionStackException">The tree is too deep for this thread
        /// (<see cref="NDExprStack"/>).</exception>
        internal static NDExprRepeats Of(NDExprProgram program)
        {
            var nodes = NDExprSharedNodes.OperandsFirst(program.Bound, out _);
            return nodes.Count < 2 ? null : new NDExprRepeats(nodes, program.NodeTypes(), program.IsParam);
        }

        /// <summary>
        ///     What one element of a node costs, in additions of a vector loop.
        /// </summary>
        /// <param name="node">The node.</param>
        /// <param name="types">The nodes' dtypes.</param>
        /// <returns>The order of magnitude.</returns>
        internal static int CostOf(NDExpr node, IReadOnlyDictionary<NDExpr, NPTypeCode> types)
        {
            // Element by element: a call of the C library, or arithmetic without vectors.
            const int call = 64;
            var type = types.TryGetValue(node, out var t) ? t : NPTypeCode.Double;
            if (node is CallNode || type is NPTypeCode.Half or NPTypeCode.Decimal or NPTypeCode.Complex)
                return call;
            return node switch
            {
                UnaryNode unary when unary.IsFunction => type == NPTypeCode.Single ? NDExprParts.WorkOfAFunction : call,
                BinaryNode { Op: BinaryOp.Power or BinaryOp.ATan2 or BinaryOp.Mod or BinaryOp.FloorDivide or BinaryOp.Fmod } => call,
                BinaryNode { Op: BinaryOp.Divide } or UnaryNode { Op: UnaryOp.Sqrt or UnaryOp.Reciprocal } => 4,
                _ => node.VectorWork(types),
            };
        }

        /// <summary>
        ///     The axes along which an array is longer than one element.
        /// </summary>
        /// <param name="array">The array, of at most 62 axes.</param>
        /// <returns>A bit per axis, the last axis lowest, as broadcasting lines them up, and <see cref="ReadsAnArray"/>.</returns>
        private static ulong AxesOf(NDArray array)
        {
            var dims = array.Shape.dimensions;
            ulong axes = ReadsAnArray;
            for (int k = 0; k < dims.Length; k++)
                if (dims[k] != 1)
                    axes |= 1UL << (dims.Length - 1 - k);
            return axes;
        }

        /// <summary>
        ///     Whether a call of some size can have a part that is worth evaluating first.
        /// </summary>
        /// <param name="elements">The elements of its result, or more.</param>
        /// <returns>False when all it computes is less than one evaluation; true for an expression that calls a delegate.</returns>
        internal bool MayPay(double elements) => _calls || elements * _cost[^1] >= WorthAnEvaluation;

        /// <summary>
        ///     The evaluation of one call in parts, when it repeats some.
        /// </summary>
        /// <param name="program">The program these nodes belong to.</param>
        /// <param name="inputs">The call's inputs, which broadcast.</param>
        /// <param name="dims">The shape they broadcast to, the last axis first.</param>
        /// <returns>The plan, or null when the loop computes nothing twice that is worth it.</returns>
        internal NDExprStatementPlan PlanFor(NDExprProgram program, NDArray[] inputs, ReadOnlySpan<long> dims)
        {
            long all = Elements(ulong.MaxValue, dims);
            if (all == 0 || !MayPay(all))
                return null;

            int n = _nodes.Length;
            Span<ulong> axes = n <= 64 ? stackalloc ulong[n] : new ulong[n];
            for (int i = 0; i < n; i++)
            {
                ulong own = 0;
                foreach (int operand in _operands[i])
                    own |= operand >= 0 ? axes[operand] : operand == Number ? 0 : AxesOf(inputs[-1 - operand]);
                axes[i] = own;
            }

            // Readers before what they read. `loop` is what the loop that computes a node walks; 0 for one that none computes.
            Span<ulong> loop = n <= 64 ? stackalloc ulong[n] : new ulong[n];
            Span<int> parts = n <= 64 ? stackalloc int[n] : new int[n];
            loop.Clear();
            loop[n - 1] = axes[n - 1];
            int count = 0;
            for (int i = n - 1; i >= 0; i--)
            {
                if (loop[i] == 0)
                    continue;
                // Each operand of a reduction is an array of its own.
                bool apart = _nodes[i] is ReduceNode or WeightedAverageNode;
                foreach (int operand in _operands[i])
                {
                    if (operand < 0)
                        continue;
                    ulong walked = apart ? axes[operand] : loop[i];
                    if (axes[operand] == walked)
                        loop[operand] = walked;
                    else if ((axes[operand] & ReadsAnArray) != 0 && IsWorthIt(operand, walked, axes[operand], dims) && !parts[..count].Contains(operand))
                        parts[count++] = operand;
                }
            }

            if (count == 0)
                return null;
            parts = parts[..count];
            parts.Sort();
            return PlanOf(program, parts);
        }

        /// <summary>Whether evaluating a part first pays, or shows.</summary>
        /// <param name="node">The part.</param>
        /// <param name="walked">The axes of the loop that would compute it.</param>
        /// <param name="own">Its own.</param>
        /// <param name="dims">The call's shape, the last axis first.</param>
        /// <returns>True for one that calls a delegate.</returns>
        private bool IsWorthIt(int node, ulong walked, ulong own, ReadOnlySpan<long> dims)
            => _nodes[node].Holds(NDExprContent.Call) || (double)(Elements(walked, dims) - Elements(own, dims)) * _cost[node] >= WorthAnEvaluation;

        /// <summary>The number of elements of a value that has some of a call's axes.</summary>
        /// <param name="axes">The axes.</param>
        /// <param name="dims">The call's shape, the last axis first.</param>
        /// <returns>The product of their lengths.</returns>
        private static long Elements(ulong axes, ReadOnlySpan<long> dims)
        {
            long elements = 1;
            for (int d = 0; d < dims.Length; d++)
                if ((axes >> d & 1) != 0)
                    elements *= dims[d];
            return elements;
        }

        /// <summary>The plan that evaluates some parts first.</summary>
        /// <param name="program">The program.</param>
        /// <param name="parts">The parts' nodes, ascending.</param>
        /// <returns>The plan, made at the first call that needs it.</returns>
        private NDExprStatementPlan PlanOf(NDExprProgram program, ReadOnlySpan<int> parts)
        {
            var kept = _plans;
            for (var plan = kept; plan is not null; plan = plan.Next)
                if (parts.SequenceEqual(plan.Parts))
                    return plan.Plan;

            var nodes = new HashSet<NDExpr>(ReferenceEqualityComparer.Instance);
            foreach (int part in parts)
                nodes.Add(_nodes[part]);
            // Two threads may both make it, to the same effect.
            var made = NDExprStack.WithRoom(() => NDExprStatementPlan.EvaluatingFirst(program.Bound, program.InputTypes.Length, nodes, program.NodeTypes()));
            bool full = _planCount >= MostPlans;
            _plans = new Kept(parts.ToArray(), made, full ? null : kept);
            _planCount = full ? 1 : _planCount + 1;
            return made;
        }
    }

    public sealed partial class UnaryNode
    {
        /// <summary>Whether this is a function that is computed by a polynomial or a call of the C library, and not by an
        ///     instruction or a few.</summary>
        internal bool IsFunction => _op is UnaryOp.Exp or UnaryOp.Exp2 or UnaryOp.Expm1 or UnaryOp.Log or UnaryOp.Log2 or UnaryOp.Log10 or UnaryOp.Log1p
            or UnaryOp.Sin or UnaryOp.Cos or UnaryOp.Tan or UnaryOp.Sinh or UnaryOp.Cosh or UnaryOp.Tanh or UnaryOp.ASin or UnaryOp.ACos or UnaryOp.ATan
            or UnaryOp.Asinh or UnaryOp.Acosh or UnaryOp.Atanh or UnaryOp.Cbrt;
    }
}
