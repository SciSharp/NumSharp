using System;
using System.Collections.Generic;
using NumSharp.Backends.Kernels;

// =============================================================================
// NDExpr.Routes.cs — how each node of an expression is computed that one vector kernel cannot hold
// =============================================================================
//
// A vector kernel has one number of lanes. A node without a vector body (sign, log2, a cast), or a step from one element size to
// another (an int32 comparison that selects float64), therefore used to send the WHOLE expression through the loop that computes
// one element after another: nine operations at 6 ns an element because one of them was np.sign, where np.sign and the eight others
// as statements take 0.4. The statements are fast because each function has a loop of its own in the engine.
//
// So such an expression is divided, and each node goes the way that suits it (NDExprWay):
//
//     Vectors     in a vector kernel, together with its neighbours whose vectors have as many lanes
//     Engine      by the engine's own loop for the function (DefaultEngine.InnerLoops.cs): tables, float16 bit kernels, vector
//                 functions, conversions, comparisons of two dtypes. No second implementation of them is kept here, and none
//                 falls behind
//     Elements    one element after another, together with its neighbours of the kind: what has no better loop anywhere, a
//                 delegate, a decimal
//
// The parts run one after the other over blocks of a first-level cache (NDExpr.Blocks.cs), so nothing is stored that a statement
// would not store, and only a few KB of it at a time.
//
// WIDER REGISTERS. An expression that one vector kernel does hold is divided too, where the engine computes one of its functions in
// 512 bits and the kernels have 256 (DefaultEngine.HasWiderLoop). A float32 tanh then takes 0.4 ns an element and not 0.9, an
// exponential 0.5 and not 0.8. Inner loops too short for the engine's wide loops keep the whole kernel.
//
// CONVERSIONS. A node converts its operands to its own dtype, which the element kernel does on the way. A vector kernel or an engine
// loop reads one dtype per operand, so the plan writes those conversions out: the operand becomes a Cast node, which has the engine's
// astype loop. Two readers that need one conversion share it. The dtypes of everything else stay what they were; the plan checks that
// and gives up on an expression for which it does not hold.
// =============================================================================

namespace NumSharp.Backends.Iteration
{
    /// <summary>What computes a node of a divided expression.</summary>
    internal enum NDExprRoute : byte
    {
        /// <summary>A kernel that computes one element after another.</summary>
        Elements,

        /// <summary>A vector kernel.</summary>
        Vectors,

        /// <summary>A loop of the engine, for this node alone.</summary>
        Engine,
    }

    /// <summary>The way one node is computed.</summary>
    /// <param name="Route">What computes it.</param>
    /// <param name="Lane">For <see cref="NDExprRoute.Vectors"/>, the dtype whose vectors have the lanes it computes in; bool for a
    ///     node over truth values, which are masks of any lanes.</param>
    /// <param name="Loop">For <see cref="NDExprRoute.Engine"/>, the loop over its operands and its value.</param>
    /// <param name="Reads">Per operand, the dtype it is converted to before the node reads it, <see cref="NPTypeCode.Empty"/> for one
    ///     read as it is; empty when all are.</param>
    internal sealed record NDExprWay(NDExprRoute Route, NPTypeCode Lane, NDInnerLoopFunc Loop, NPTypeCode[] Reads)
    {
        /// <summary>One element after another, each operand converted on the way.</summary>
        internal static readonly NDExprWay ByElement = new(NDExprRoute.Elements, NPTypeCode.Empty, null, Array.Empty<NPTypeCode>());

        /// <summary>In vectors.</summary>
        /// <param name="lane">The dtype that decides the lanes.</param>
        /// <param name="reads">The operands' dtypes, or none for as they are.</param>
        /// <returns>The way.</returns>
        internal static NDExprWay InVectors(NPTypeCode lane, params NPTypeCode[] reads) => new(NDExprRoute.Vectors, lane, null, reads);

        /// <summary>By the engine, or one element after another where it has no loop.</summary>
        /// <param name="loop">The loop, or null.</param>
        /// <param name="reads">The operands' dtypes, or none for as they are.</param>
        /// <returns>The way.</returns>
        internal static NDExprWay ByEngine(NDInnerLoopFunc loop, params NPTypeCode[] reads)
            => loop is not null ? new(NDExprRoute.Engine, NPTypeCode.Empty, loop, reads)
                // One element's conversion to float16 costs more than most functions, a block's next to nothing.
                : Array.IndexOf(reads, NPTypeCode.Half) >= 0 ? new(NDExprRoute.Elements, NPTypeCode.Empty, null, reads)
                : ByElement;
    }

    /// <summary>What a node knows when it is asked for its way (<see cref="NDExpr.WayOf"/>).</summary>
    internal sealed class NDExprRouting
    {
        private readonly Dictionary<NDExpr, NPTypeCode> _types;

        /// <summary>Whether a function with a vector body goes to the engine where that has wider registers than the kernels.</summary>
        internal readonly bool TakesWider;

        /// <summary>Collects it.</summary>
        /// <param name="types">The typing pass's table.</param>
        /// <param name="takesWider">Whether functions go to the engine for its wider registers.</param>
        internal NDExprRouting(Dictionary<NDExpr, NPTypeCode> types, bool takesWider)
        {
            _types = types;
            TakesWider = takesWider;
        }

        /// <summary>A node's dtype.</summary>
        /// <param name="node">The node, or an operand of one.</param>
        /// <returns>The dtype; <see cref="NPTypeCode.Empty"/> for a bound that np.clip drops.</returns>
        internal NPTypeCode this[NDExpr node] => _types.TryGetValue(node, out var type) ? type : NPTypeCode.Empty;

        /// <summary>The dtypes, for the questions a node already answers.</summary>
        internal IReadOnlyDictionary<NDExpr, NPTypeCode> Types => _types;
    }

    /// <summary>
    ///     The plan of an expression that one vector kernel cannot hold: the way of each node, and the expression with the
    ///     conversions written out that those ways need.
    /// </summary>
    internal sealed class NDExprRoutes
    {
        /// <summary>The expression.</summary>
        internal readonly NDExpr Tree;

        /// <summary>The dtype of each of its nodes.</summary>
        internal readonly Dictionary<NDExpr, NPTypeCode> Types;

        private readonly NDExprNodeMap<NDExprWay> _ways;

        /// <summary>Stores a plan; only <see cref="TryPlan"/> makes one.</summary>
        /// <param name="tree">The expression.</param>
        /// <param name="types">Its nodes' dtypes.</param>
        /// <param name="ways">Its nodes' ways.</param>
        private NDExprRoutes(NDExpr tree, Dictionary<NDExpr, NPTypeCode> types, NDExprNodeMap<NDExprWay> ways)
        {
            Tree = tree;
            Types = types;
            _ways = ways;
        }

        /// <summary>A node's way.</summary>
        /// <param name="node">A node of <see cref="Tree"/> whose value differs from element to element.</param>
        /// <returns>The way.</returns>
        internal NDExprWay Of(NDExpr node) => _ways.TryGet(node, out var way) ? way : NDExprWay.ByElement;

        /// <summary>Whether some function of an expression is computed by the engine in wider registers than a kernel has.</summary>
        /// <param name="types">The typing pass's table of the expression.</param>
        /// <returns>True when dividing the expression there may pay, however well one vector kernel holds it
        ///     (<see cref="NDExprCosts.GainInWiderRegisters"/>).</returns>
        internal static bool HasWiderFunction(Dictionary<NDExpr, NPTypeCode> types)
        {
            foreach (var (node, type) in types)
                if (type == NPTypeCode.Single && node is UnaryNode unary && DefaultEngine.HasWiderLoop(unary.Op, type))
                    return true;
            return false;
        }

        /// <summary>
        ///     Plans an expression.
        /// </summary>
        /// <param name="root">The expression, bound and typed.</param>
        /// <param name="inputTypes">Every input's dtype, parameters included.</param>
        /// <param name="isParam">Per input, whether it is a hoisted 0-d parameter; null for none.</param>
        /// <param name="types">The typing pass's table.</param>
        /// <param name="takesWider">Whether functions go to the engine for its wider registers.</param>
        /// <returns>The plan, or null when every node is computed one element after another.</returns>
        /// <exception cref="InsufficientExecutionStackException">The tree is too deep for this thread
        /// (<see cref="NDExprStack"/>).</exception>
        internal static NDExprRoutes TryPlan(NDExpr root, NPTypeCode[] inputTypes, bool[] isParam, Dictionary<NDExpr, NPTypeCode> types, bool takesWider)
        {
            var still = NDExprStillValues.Of(root, isParam);
            var routing = new NDExprRouting(types, takesWider);
            var asked = new List<(NDExpr Node, NDExprWay Way)>();
            var ways = new NDExprNodeMap<NDExprWay>();
            bool divides = false;
            foreach (var node in NDExprSharedNodes.OperandsFirst(root, out _))
            {
                if (still.Contains(node))
                    continue;   // a number: every part that reads it computes it for itself
                var way = node.WayOf(routing);
                asked.Add((node, way));
                ways.Set(node, way);
                divides |= way.Route != NDExprRoute.Elements;
            }

            if (!divides)
                return null;

            // Two readers of one value that convert it alike read one conversion. Leaves have no identity: an input is its number.
            var conversions = new List<(NDExpr Value, NPTypeCode To, NDExpr Cast)>();
            var context = new NDExprBindContext
            {
                OperandRewrite = (reader, index, operand) =>
                {
                    if (!ways.TryGet(reader, out var way) || index >= way.Reads.Length)
                        return operand;
                    NPTypeCode has = routing[reader.OperandAt(index)], needs = way.Reads[index];
                    // A bound that np.clip drops because the values' own dtype has nothing beyond it. Beside values that are converted
                    // first it would clip them.
                    if (has == NPTypeCode.Empty)
                        return null;
                    // A vector kernel turns a bool into 1 and 0 of any lanes itself.
                    if (needs == NPTypeCode.Empty || needs == has
                        || has == NPTypeCode.Boolean && way.Route == NDExprRoute.Vectors && DirectILKernelGenerator.FusedBoolInputMasksAvailable(way.Lane))
                        return operand;
                    foreach (var (value, to, cast) in conversions)
                        if (to == needs && (ReferenceEquals(value, operand) || value is InputNode a && operand is InputNode b && a.Index == b.Index))
                            return cast;
                    var made = new CastNode(operand, needs);
                    conversions.Add((operand, needs, made));
                    return made;
                },
            };
            var tree = root.BindArrays(context);
            tree.ResolveNumPyTypes(inputTypes, out var typesNow, isParam);

            var waysNow = new NDExprNodeMap<NDExprWay>();
            foreach (var (node, way) in asked)
            {
                // A conversion must not have changed what anything is: it is the one the node made itself.
                var now = context.Rebuilt.TryGet(node, out var rebuilt) ? rebuilt : node;
                if (!typesNow.TryGetValue(now, out var type) || type != types[node])
                    return null;
                waysNow.Set(now, way);
            }

            foreach (var (value, to, cast) in conversions)
                waysNow.Set(cast, NDExprWay.ByEngine(DefaultEngine.CastInnerLoop(typesNow[value], to)));
            return new NDExprRoutes(tree, typesNow, waysNow);
        }
    }

    public abstract partial class NDExpr
    {
        /// <summary>
        ///     How this node is computed when no vector kernel holds the whole expression.
        /// </summary>
        /// <param name="routing">What is known of the expression.</param>
        /// <returns>The way; one element after another for a node that knows no better.</returns>
        internal virtual NDExprWay WayOf(NDExprRouting routing) => NDExprWay.ByElement;

        /// <summary>Whether a dtype has vectors on this host.</summary>
        /// <param name="type">The dtype.</param>
        /// <returns>False for bool, char, float16, decimal and complex128, and for every dtype without vector hardware.</returns>
        private protected static bool HasVectors(NPTypeCode type) => DirectILKernelGenerator.CanUseSimd(type);

        /// <summary>Whether a truth test of a value is a mask of the lanes of a dtype, so that a vector kernel makes it on the
        ///     way.</summary>
        /// <param name="value">The value's dtype.</param>
        /// <param name="lane">The dtype that decides the lanes; bool for none yet.</param>
        /// <returns>False when the value has to become a bool first.</returns>
        private protected static bool IsMaskOf(NPTypeCode value, NPTypeCode lane)
            => value == NPTypeCode.Boolean
               || HasVectors(value) && HasVectors(lane) && DirectILKernelGenerator.GetTypeSize(value) == DirectILKernelGenerator.GetTypeSize(lane);
    }

    public sealed partial class BinaryNode
    {
        /// <inheritdoc/>
        internal override NDExprWay WayOf(NDExprRouting routing)
        {
            var my = routing[this];
            if (my == NPTypeCode.Boolean)
                return NDExprWay.InVectors(my);
            if (MayRaise(routing.Types))
                return NDExprWay.ByElement;
            if (HasVectorBodyAt(my))
                return NDExprWay.InVectors(my, my, my);
            var (left, right) = (routing[_left], routing[_right]);
            // arctan2 of two small integers has a table of its own.
            if (left == right && left != my && DefaultEngine.BinaryInnerLoop(_op, left, my) is { } table)
                return NDExprWay.ByEngine(table);
            return NDExprWay.ByEngine(DefaultEngine.BinaryInnerLoop(_op, my, my), my, my);
        }
    }

    public sealed partial class UnaryNode
    {
        /// <inheritdoc/>
        internal override NDExprWay WayOf(NDExprRouting routing)
        {
            var my = routing[this];
            var child = routing[_child];
            if (my == NPTypeCode.Decimal || child == NPTypeCode.Decimal)
                return NDExprWay.ByElement;
            if (my == NPTypeCode.Boolean)
            {
                if (child == NPTypeCode.Boolean)
                    return NDExprWay.InVectors(child);   // a mask, or its opposite
                if (_op == UnaryOp.LogicalNot)
                    return HasVectors(child) ? NDExprWay.InVectors(child)
                        : child == NPTypeCode.Complex ? NDExprWay.ByElement
                        : NDExprWay.InVectors(my, my);
                if ((IsPredicateResult(_op) || IsSignPredicate(_op)) && HasVectors(child))
                    return NDExprWay.InVectors(child);
                return NDExprWay.ByEngine(DefaultEngine.UnaryInnerLoop(_op, child, my));
            }

            // A loop for the pair as it stands: a function of integers read from a table, the bits of an integer counted.
            if (child != my && DefaultEngine.UnaryInnerLoop(_op, child, my) is { } direct)
                return NDExprWay.ByEngine(direct);
            // The others that read their operand as it is, |z| and the angle of z, would get its real part.
            if (child != my && (child == NPTypeCode.Complex || _op is UnaryOp.Angle or UnaryOp.BitwiseCount))
                return NDExprWay.ByElement;
            if (IsIdentityAt(my) && (HasVectors(my) || my == NPTypeCode.Half && DirectILKernelGenerator.FusedHalfArithAvailable)
                || HasVectors(my) && IsSimdUnaryAt(_op, my) && !(routing.TakesWider && DefaultEngine.HasWiderLoop(_op, my)))
                return NDExprWay.InVectors(my, my);
            // np.rint is the engine's round.
            return NDExprWay.ByEngine(DefaultEngine.UnaryInnerLoop(_op == UnaryOp.Rint ? UnaryOp.Round : _op, my, my), my);
        }
    }

    public sealed partial class CastNode
    {
        /// <inheritdoc/>
        internal override NDExprWay WayOf(NDExprRouting routing)
        {
            var from = routing[_child];
            if (from == NPTypeCode.Decimal || _target == NPTypeCode.Decimal)
                return NDExprWay.ByElement;
            // To and from bool is what every vector kernel does with a mask.
            if (HasVectors(from) && (from == _target || _target == NPTypeCode.Boolean))
                return NDExprWay.InVectors(from);
            if (from == NPTypeCode.Boolean && (HasVectors(_target) || _target == from))
                return NDExprWay.InVectors(_target);
            return from == _target ? NDExprWay.ByElement : NDExprWay.ByEngine(DefaultEngine.CastInnerLoop(from, _target));
        }
    }

    public sealed partial class RoundNode
    {
        /// <inheritdoc/>
        internal override NDExprWay WayOf(NDExprRouting routing)
            => HasVectorBodyAt(routing[this])
                ? NDExprWay.InVectors(routing[this])
                : NDExprWay.ByEngine(DefaultEngine.RoundInnerLoop(routing[this], _decimals));
    }

    public sealed partial class ComparisonNode
    {
        /// <inheritdoc/>
        internal override NDExprWay WayOf(NDExprRouting routing)
        {
            var (left, right) = (routing[_left], routing[_right]);
            var compared = NDExprTypeRules.ComparisonType(left, right);
            if (compared == NPTypeCode.Boolean)
                return NDExprWay.InVectors(compared);
            if (left == NPTypeCode.Decimal || right == NPTypeCode.Decimal)
                return NDExprWay.ByElement;
            if (HasVectors(compared) && (left == compared || left == NPTypeCode.Boolean) && (right == compared || right == NPTypeCode.Boolean))
                return NDExprWay.InVectors(compared);
            // A complex literal beside float16 or float32 is read at complex64, which no loop of the engine does.
            if (LiteralAtComplex64(routing.Types) is not null)
                return NDExprWay.ByElement;
            // Each operand as it is stored: the engine knows a cheaper comparison of int32 with 2.5 than one of float64s.
            return NDExprWay.ByEngine(DefaultEngine.ComparisonInnerLoop(_op, left, right));
        }
    }

    public sealed partial class MinMaxNode
    {
        /// <inheritdoc/>
        internal override NDExprWay WayOf(NDExprRouting routing)
        {
            var my = routing[this];
            return my == NPTypeCode.Boolean ? NDExprWay.InVectors(my)
                : HasVectors(my) ? NDExprWay.InVectors(my, my, my)
                : NDExprWay.ByEngine(DefaultEngine.BinaryInnerLoop(_isMin ? BinaryOp.Minimum : BinaryOp.Maximum, my, my), my, my);
        }
    }

    public sealed partial class WhereNode
    {
        /// <inheritdoc/>
        internal override NDExprWay WayOf(NDExprRouting routing)
        {
            var my = routing[this];
            // The truth of a complex number is found element by element, which leaves nothing to win here.
            if (my == NPTypeCode.Decimal || routing[_cond] == NPTypeCode.Complex)
                return NDExprWay.ByElement;
            var test = IsMaskOf(routing[_cond], my) ? NPTypeCode.Empty : NPTypeCode.Boolean;
            return my == NPTypeCode.Boolean || HasVectors(my)
                ? NDExprWay.InVectors(my, test, my, my)
                : NDExprWay.ByEngine(DefaultEngine.WhereInnerLoop(my), NPTypeCode.Boolean, my, my);
        }
    }

    public sealed partial class LogicalNode
    {
        /// <inheritdoc/>
        internal override NDExprWay WayOf(NDExprRouting routing)
        {
            var (left, right) = (routing[_left], routing[_right]);
            if (left == NPTypeCode.Complex || right == NPTypeCode.Complex)
                return NDExprWay.ByElement;
            var lane = HasVectors(left) ? left : HasVectors(right) ? right : NPTypeCode.Boolean;
            return NDExprWay.InVectors(lane, IsMaskOf(left, lane) ? NPTypeCode.Empty : NPTypeCode.Boolean, IsMaskOf(right, lane) ? NPTypeCode.Empty : NPTypeCode.Boolean);
        }
    }
}
