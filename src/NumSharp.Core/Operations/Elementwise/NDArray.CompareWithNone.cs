using NumSharp.Backends;
using NumSharp.Backends.Kernels;
using NumSharp.Generic;

// =============================================================================
// NDArray.CompareWithNone.cs — the comparison operators beside null
// =============================================================================
//
// null is Python's None. NumPy compares it with every element, so `a == null` is False and `a != null` True as many times as `a` has
// elements, and `a < null` is a TypeError unless there is nothing to compare. None of them asks whether there IS an array: that is
// `a is null`.
//
//     a == null              array([False, False])
//     null == null           array(True), a 0-d array: None == None
//     a < null               TypeError: '<' not supported between instances of 'float' and 'NoneType'
//     null < a               TypeError: '>' not supported between instances of 'float' and 'NoneType'
//
// The last one names the operator Python runs. None cannot order itself, so Python asks the array, whose method is the mirrored one.
// =============================================================================

namespace NumSharp
{
    public partial class NDArray
    {
        /// <summary>
        ///     One of NumPy's six comparison functions of two operands, either of which may be null for Python's <c>None</c>:
        ///     <c>np.less(x1, None)</c>.
        /// </summary>
        /// <param name="op">The comparison.</param>
        /// <param name="x1">The first operand, or null.</param>
        /// <param name="x2">The second operand, or null.</param>
        /// <returns>The bool result in the broadcast shape; 0-d for two nulls.</returns>
        /// <exception cref="TypeError">An ordering beside null that compares an element.</exception>
        /// <exception cref="IncorrectShapeException">The operands do not broadcast.</exception>
        /// <remarks>A refusal names <paramref name="op"/> and the operands in their order. An operator beside null is
        ///     <see cref="CompareWithNone"/>.</remarks>
        internal static NDArray<bool> Comparison(ComparisonOp op, NDArray x1, NDArray x2)
        {
            // None computes nothing: the engine is that of the operand there is.
            var engine = (x1 ?? x2)?.TensorEngine ?? TensorEngine.Default;
            return (op switch
            {
                ComparisonOp.Equal => engine.Compare(x1, x2),
                ComparisonOp.NotEqual => engine.NotEqual(x1, x2),
                ComparisonOp.Less => engine.Less(x1, x2),
                ComparisonOp.LessEqual => engine.LessEqual(x1, x2),
                ComparisonOp.Greater => engine.Greater(x1, x2),
                _ => engine.GreaterEqual(x1, x2),
            }).IntoGeneric<bool>();
        }

        /// <summary>
        ///     A comparison operator of which an operand is null, as Python computes it beside <c>None</c> (the file header).
        /// </summary>
        /// <param name="op">The operator as it is written.</param>
        /// <param name="lhs">The left operand, or null.</param>
        /// <param name="rhs">The right operand, or null.</param>
        /// <returns>For <c>==</c> False and for <c>!=</c> True in the shape of the operand that is not null; for two nulls the 0-d
        ///     answer of <c>None == None</c>. An ordering gives an empty array of an operand without elements.</returns>
        /// <exception cref="TypeError">An ordering that compares an element.</exception>
        internal static NDArray<bool> CompareWithNone(ComparisonOp op, NDArray lhs, NDArray rhs)
        {
            // An array without a shape has nothing to compare, whatever stands beside it.
            if ((lhs ?? rhs) is { Shape: { IsEmpty: true } } shapeless)
                return np.empty(shapeless.Shape, NPTypeCode.Boolean).IntoGeneric<bool>();
            // A C# number or string is Python's own object. It cannot order itself against None any more than None can, so that error
            // names the operator as it is written.
            return lhs is null && rhs is { WasScalarArgument: false } ? Comparison(Mirrored(op), rhs, null) : Comparison(op, lhs, rhs);
        }

        /// <summary>The operand an operator's <c>object</c> stands for in a comparison: null stays null, Python's <c>None</c>.</summary>
        /// <param name="value">The value as the operator received it.</param>
        /// <returns>The array of <see cref="OperatorOperand"/> (a new one unless <paramref name="value"/> is an array), or null.</returns>
        /// <exception cref="System.NotSupportedException">The value has no NumSharp array form.</exception>
        internal static NDArray ComparisonOperand(object value) => value is null ? null : OperatorOperand(value);

        /// <summary>The comparison that Python asks of the right operand when the left one cannot answer: <c>a &lt; b</c> is
        ///     <c>b &gt; a</c>.</summary>
        /// <param name="op">The operator as it is written.</param>
        /// <returns>The operator with its operands exchanged.</returns>
        internal static ComparisonOp Mirrored(ComparisonOp op) => op switch
        {
            ComparisonOp.Less => ComparisonOp.Greater,
            ComparisonOp.LessEqual => ComparisonOp.GreaterEqual,
            ComparisonOp.Greater => ComparisonOp.Less,
            ComparisonOp.GreaterEqual => ComparisonOp.LessEqual,
            _ => op,
        };
    }
}
