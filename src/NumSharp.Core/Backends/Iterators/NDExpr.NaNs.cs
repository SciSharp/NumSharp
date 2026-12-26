using System.Collections.Generic;
using NumSharp.Backends.Kernels;

// =============================================================================
// NDExpr.NaNs.cs — where a kernel has to care which of two NaNs an operation keeps
// =============================================================================
//
// NumPy's float add and multiply return the second operand's NaN when both operands are one. The JIT may exchange the operands of these
// instructions, so a kernel cannot leave that to them: it clears the first operand where the second is NaN, two or three instructions beside
// every sum and product of two computed values. For a polynomial in Horner's form that is more than the polynomial.
//
// Which NaN was kept shows in one place only, a result that is NaN. So there are three kinds of trees:
//
//   HIDDEN   the result is a bool or an integer (x * x - y * y + p < 4). No NaN shows in it, and nothing has to be kept.
//   WATCHED  the result is a float. The loop computes without keeping anything and looks at each vector before it stores it. One with a NaN,
//            and a stretch behind it, is computed again by the body that keeps NumPy's (DirectILKernelGenerator.FusedLoop.cs). A look costs as
//            much as keeping one NaN, so it pays from two on.
//   KEPT     everything else: signbit and copysign make numbers from the sign of a NaN, a called function from whatever it likes.
// =============================================================================

namespace NumSharp.Backends.Iteration
{
    /// <summary>What a kernel does about the NaNs that NumPy's operations would keep.</summary>
    internal enum NDExprNaNs
    {
        /// <summary>Every sum and product keeps NumPy's operand: right for every tree, and the only way for some.</summary>
        Kept,

        /// <summary>The vector loop looks at its result and keeps NumPy's NaNs only where there is one.</summary>
        Watched,

        /// <summary>No operation has to keep any: the result is no float.</summary>
        Hidden,
    }

    public abstract partial class NDExpr
    {
        /// <summary>The operations that must have to keep a NaN for a look at the result to be cheaper.</summary>
        private const int WorthALook = 2;

        /// <summary>
        ///     Which kind of tree a kernel computes.
        /// </summary>
        /// <param name="nodeTypes">Every node of the tree with its dtype.</param>
        /// <param name="result">The dtype of the result.</param>
        /// <returns><see cref="NDExprNaNs.Kept"/> also where no operation keeps anything, so that nothing changes there.</returns>
        internal static NDExprNaNs NaNsOf(IReadOnlyDictionary<NDExpr, NPTypeCode> nodeTypes, NPTypeCode result)
        {
            int keeping = 0;
            foreach (var pair in nodeTypes)
            {
                // A float16 operation goes through float32 and has its own rule; complex and decimal have no vectors.
                if (pair.Value is NPTypeCode.Half or NPTypeCode.Complex or NPTypeCode.Decimal || pair.Key.ShowsTheBitsOfANaN)
                    return NDExprNaNs.Kept;
                if (pair.Key is BinaryNode node && node.KeepsOneOfTwoNaNs(nodeTypes))
                    keeping++;
            }

            if (keeping == 0)
                return NDExprNaNs.Kept;
            return result is not (NPTypeCode.Single or NPTypeCode.Double) ? NDExprNaNs.Hidden : keeping >= WorthALook ? NDExprNaNs.Watched : NDExprNaNs.Kept;
        }

        /// <summary>
        ///     Whether this node can make a number that depends on the sign or the payload of a NaN it reads. True unless a node says otherwise:
        ///     a wrong false would let another number out, a wrong true costs time.
        /// </summary>
        internal virtual bool ShowsTheBitsOfANaN => true;
    }

    public sealed partial class InputNode
    {
        /// <inheritdoc/>
        internal override bool ShowsTheBitsOfANaN => false;
    }

    public sealed partial class ConstNode
    {
        /// <inheritdoc/>
        internal override bool ShowsTheBitsOfANaN => false;
    }

    public sealed partial class BinaryNode
    {
        /// <inheritdoc/>
        internal override bool ShowsTheBitsOfANaN => _op == BinaryOp.CopySign;

        /// <summary>Whether this is an operation whose NaN has to be chosen: <see cref="NaNOrder"/> for a kernel that keeps NumPy's.</summary>
        /// <param name="nodeTypes">Every node of the tree with its dtype.</param>
        /// <returns>True for a float32 or float64 sum or product of two values that can both be NaN.</returns>
        internal bool KeepsOneOfTwoNaNs(IReadOnlyDictionary<NDExpr, NPTypeCode> nodeTypes)
            => nodeTypes.TryGetValue(this, out var my) && DirectILKernelGenerator.HasNaNOperandOrder(_op, my)
               && !ReferenceEquals(_left, _right) && !IsNeverNaN(_left, nodeTypes) && !IsNeverNaN(_right, nodeTypes);

        /// <summary>Whether an operand is no NaN, whatever the arrays hold.</summary>
        /// <param name="operand">One of this node's operands.</param>
        /// <param name="nodeTypes">Every node of the tree with its dtype, or null without a typing pass.</param>
        /// <returns>True for a literal but NaN itself, for an integer and for a bool.</returns>
        private static bool IsNeverNaN(NDExpr operand, IReadOnlyDictionary<NDExpr, NPTypeCode> nodeTypes)
            => operand is ConstNode literal
                ? !literal.HoldsNaN
                : nodeTypes is not null && nodeTypes.TryGetValue(operand, out var type) && (type == NPTypeCode.Boolean || NDExprTypeRules.IsIntegerKind(type));
    }

    public sealed partial class UnaryNode
    {
        /// <inheritdoc/>
        internal override bool ShowsTheBitsOfANaN => _op == UnaryOp.SignBit;
    }

    public sealed partial class CastNode
    {
        /// <inheritdoc/>
        /// <remarks>Every NaN becomes the same integer, and stays a NaN as a float.</remarks>
        internal override bool ShowsTheBitsOfANaN => false;
    }

    public sealed partial class RoundNode
    {
        /// <inheritdoc/>
        internal override bool ShowsTheBitsOfANaN => false;
    }

    public sealed partial class ComparisonNode
    {
        /// <inheritdoc/>
        internal override bool ShowsTheBitsOfANaN => false;
    }

    public sealed partial class MinMaxNode
    {
        /// <inheritdoc/>
        internal override bool ShowsTheBitsOfANaN => false;
    }

    public sealed partial class WhereNode
    {
        /// <inheritdoc/>
        internal override bool ShowsTheBitsOfANaN => false;
    }

    public sealed partial class LogicalNode
    {
        /// <inheritdoc/>
        internal override bool ShowsTheBitsOfANaN => false;
    }

    internal sealed partial class ClipNode
    {
        /// <inheritdoc/>
        internal override bool ShowsTheBitsOfANaN => false;
    }
}
