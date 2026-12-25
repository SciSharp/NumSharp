using NumSharp.Backends.Kernels;
using NumSharp.Generic;

namespace NumSharp
{
    public partial class NDArray
    {
        /// <summary>
        ///     NumPy's <c>a &lt; b</c>, <c>np.less</c>: whether each element of one array is less than the other's, with broadcasting.
        /// </summary>
        /// <param name="lhs">The left operand; null is Python's <c>None</c>.</param>
        /// <param name="rhs">The right operand; null is Python's <c>None</c>.</param>
        /// <returns>The bool result in the broadcast shape, False where an element is NaN. It is an array and never a C# bool.</returns>
        /// <exception cref="TypeError">An operand is null, with which nothing is ordered (<c>'&lt;' not supported between instances of
        ///     'float' and 'NoneType'</c>), unless the other has no elements; or a pair of dtypes without a loop, text beside
        ///     numbers.</exception>
        /// <exception cref="IncorrectShapeException">The operands do not broadcast (NumPy's ValueError text).</exception>
        public static NDArray<bool> operator <(NDArray lhs, NDArray rhs)
        {
            if (lhs is null || rhs is null)
                return CompareWithNone(ComparisonOp.Less, lhs, rhs);

            // An uninitialized array (no shape at all) compares to an empty result. A zero-size array goes to the ufunc,
            // which broadcasts it with the other operand as NumPy does: (0,3) against (2,1,3) is (2,0,3), and (0,) against
            // (3,) raises NumPy's broadcast error (this branch used to answer the left operand's shape for both).
            if (lhs.Shape.IsEmpty)
                return np.empty(lhs.Shape, NPTypeCode.Boolean).MakeGeneric<bool>();

            return lhs.TensorEngine.Less(lhs, rhs).IntoGeneric<bool>();
        }

        /// <summary><c>a &lt; b</c> of an array and a C# value.</summary>
        /// <param name="lhs">The array; null is Python's <c>None</c>.</param>
        /// <param name="rhs">The value: a number is Python's, which takes the array's dtype (NEP 50); null is <c>None</c>.</param>
        /// <returns>The bool result.</returns>
        /// <exception cref="TypeError">An operand is null and the other has elements, or the dtypes have no loop.</exception>
        /// <exception cref="IncorrectShapeException">The operands do not broadcast.</exception>
        /// <exception cref="System.NotSupportedException"><paramref name="rhs"/> has no NumSharp array form.</exception>
        // Scope: reclaims the ComparisonOperand temp while yielding the typed result (see NDArray.Equals.cs). The
        // NDArray×NDArray operator above owns no temp and stays unscoped on its hot path.
        [NDScoped]
        public static NDArray<bool> operator <(NDArray lhs, object rhs) => lhs < ComparisonOperand(rhs);

        /// <summary><c>a &lt; b</c> of a C# value and an array.</summary>
        /// <param name="lhs">The value: a number is Python's, null is <c>None</c>.</param>
        /// <param name="rhs">The array; null is Python's <c>None</c>.</param>
        /// <returns>The bool result.</returns>
        /// <exception cref="TypeError">An operand is null and the other has elements, or the dtypes have no loop.</exception>
        /// <exception cref="IncorrectShapeException">The operands do not broadcast.</exception>
        /// <exception cref="System.NotSupportedException"><paramref name="lhs"/> has no NumSharp array form.</exception>
        [NDScoped]
        public static NDArray<bool> operator <(object lhs, NDArray rhs) => ComparisonOperand(lhs) < rhs;

        /// <summary>
        ///     NumPy's <c>a &lt;= b</c>, <c>np.less_equal</c>: whether each element of one array is at most the other's, with
        ///     broadcasting.
        /// </summary>
        /// <param name="lhs">The left operand; null is Python's <c>None</c>.</param>
        /// <param name="rhs">The right operand; null is Python's <c>None</c>.</param>
        /// <returns>The bool result in the broadcast shape, False where an element is NaN. It is an array and never a C# bool.</returns>
        /// <exception cref="TypeError">An operand is null and the other has elements (<c>'&lt;=' not supported between instances of
        ///     'float' and 'NoneType'</c>), or the dtypes have no loop.</exception>
        /// <exception cref="IncorrectShapeException">The operands do not broadcast (NumPy's ValueError text).</exception>
        public static NDArray<bool> operator <=(NDArray lhs, NDArray rhs)
        {
            if (lhs is null || rhs is null)
                return CompareWithNone(ComparisonOp.LessEqual, lhs, rhs);

            // An uninitialized array (no shape at all) compares to an empty result. A zero-size array goes to the ufunc,
            // which broadcasts it with the other operand as NumPy does: (0,3) against (2,1,3) is (2,0,3), and (0,) against
            // (3,) raises NumPy's broadcast error (this branch used to answer the left operand's shape for both).
            if (lhs.Shape.IsEmpty)
                return np.empty(lhs.Shape, NPTypeCode.Boolean).MakeGeneric<bool>();

            return lhs.TensorEngine.LessEqual(lhs, rhs).IntoGeneric<bool>();
        }

        /// <summary><c>a &lt;= b</c> of an array and a C# value.</summary>
        /// <param name="lhs">The array; null is Python's <c>None</c>.</param>
        /// <param name="rhs">The value: a number is Python's, which takes the array's dtype (NEP 50); null is <c>None</c>.</param>
        /// <returns>The bool result.</returns>
        /// <exception cref="TypeError">An operand is null and the other has elements, or the dtypes have no loop.</exception>
        /// <exception cref="IncorrectShapeException">The operands do not broadcast.</exception>
        /// <exception cref="System.NotSupportedException"><paramref name="rhs"/> has no NumSharp array form.</exception>
        [NDScoped]
        public static NDArray<bool> operator <=(NDArray lhs, object rhs) => lhs <= ComparisonOperand(rhs);

        /// <summary><c>a &lt;= b</c> of a C# value and an array.</summary>
        /// <param name="lhs">The value: a number is Python's, null is <c>None</c>.</param>
        /// <param name="rhs">The array; null is Python's <c>None</c>.</param>
        /// <returns>The bool result.</returns>
        /// <exception cref="TypeError">An operand is null and the other has elements, or the dtypes have no loop.</exception>
        /// <exception cref="IncorrectShapeException">The operands do not broadcast.</exception>
        /// <exception cref="System.NotSupportedException"><paramref name="lhs"/> has no NumSharp array form.</exception>
        [NDScoped]
        public static NDArray<bool> operator <=(object lhs, NDArray rhs) => ComparisonOperand(lhs) <= rhs;
    }
}
