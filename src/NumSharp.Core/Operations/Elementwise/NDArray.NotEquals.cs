using NumSharp.Backends.Kernels;
using NumSharp.Generic;

namespace NumSharp
{
    public partial class NDArray
    {
        /// <summary>
        ///     NumPy's <c>a != b</c> (<c>array_richcompare</c>): the elementwise not_equal ufunc over the broadcast operands,
        ///     as a typed bool array — NOT a reference or value-inequality test. Where the ufunc has no loop for a string
        ///     operand (text against numbers, two string classes that do not compare) the answer is True everywhere instead
        ///     of an error, as NumPy's operator gives it.
        /// </summary>
        /// <param name="lhs">The left operand; null is Python's <c>None</c>, from which every element differs.</param>
        /// <param name="rhs">The right operand; null is Python's <c>None</c>.</param>
        /// <returns>
        ///     The bool comparison in the broadcast shape: beside null, True for every element of the other operand. Two nulls
        ///     are a 0-d False; an uninitialized <paramref name="lhs"/> (no shape at all) gives an empty bool array of its shape.
        /// </returns>
        /// <exception cref="IncorrectShapeException">The operands do not broadcast (NumPy's ValueError text).</exception>
        /// <remarks>
        ///     <para>Footgun: <c>if (a != b)</c> does not compile into an inequality test — the result is an array. Use
        ///     <c>!a.array_equal(b)</c> (or <c>np.any(a != b)</c>) for one bool, <c>a is not null</c> to ask whether there is an
        ///     array, and <see cref="object.ReferenceEquals"/> for identity.</para>
        ///     <para>The null answers (<see cref="CompareWithNone"/>) and the uninitialized-array answer stay here; the
        ///     comparison itself is <see cref="Backends.DefaultEngine.RichCompareEquality"/>, the engine's (the np-layer dtype
        ///     plan, P1c).</para>
        ///     <para>Not scoped: the engine returns a bool-typed result that <c>AsGeneric</c> passes through, so this hot path
        ///     mints no temporary to reclaim (see the <c>==</c> operator).</para>
        /// </remarks>
        public static NDArray<bool> operator !=(NDArray lhs, NDArray rhs)
        {
            if (lhs is null || rhs is null)
                return CompareWithNone(ComparisonOp.NotEqual, lhs, rhs);

            // An uninitialized array (no shape at all) compares to an empty result. A zero-size array goes to the ufunc,
            // which broadcasts it with the other operand as NumPy does: (0,3) against (2,1,3) is (2,0,3), and (0,) against
            // (3,) raises NumPy's broadcast error (this branch used to answer the left operand's shape for both).
            if (lhs.Shape.IsEmpty)
                return np.empty(lhs.Shape, NPTypeCode.Boolean).MakeGeneric<bool>();

            // NumPy's array_richcompare: the not_equal ufunc, or _failed_comparison_workaround's True constant where it
            // has no loop for a string operand — the engine's (DefaultEngine.RichCompareEquality).
            return Backends.DefaultEngine.RichCompareEquality(lhs, rhs, notEqual: true);
        }

        /// <summary><c>a != b</c> of an array and a C# value.</summary>
        /// <param name="lhs">The array; null is Python's <c>None</c>.</param>
        /// <param name="rhs">The value: a number is Python's, which takes the array's dtype (NEP 50); null is <c>None</c>.</param>
        /// <returns>The bool result: True for every element beside null, 0-d False for two nulls.</returns>
        /// <exception cref="IncorrectShapeException">The operands do not broadcast.</exception>
        /// <exception cref="System.NotSupportedException"><paramref name="rhs"/> has no NumSharp array form.</exception>
        // Scope: reclaims the ComparisonOperand temp while yielding the typed result (see NDArray.Equals.cs). The
        // NDArray×NDArray operator above owns no temp and stays unscoped on its hot path.
        [NDScoped]
        public static NDArray<bool> operator !=(NDArray lhs, object rhs) => lhs != ComparisonOperand(rhs);

        /// <summary><c>a != b</c> of a C# value and an array.</summary>
        /// <param name="lhs">The value: a number is Python's, null is <c>None</c>.</param>
        /// <param name="rhs">The array; null is Python's <c>None</c>.</param>
        /// <returns>The bool result: True for every element beside null, 0-d False for two nulls.</returns>
        /// <exception cref="IncorrectShapeException">The operands do not broadcast.</exception>
        /// <exception cref="System.NotSupportedException"><paramref name="lhs"/> has no NumSharp array form, a
        ///     <see cref="NDMaskedArray"/> among them (<c>np.ma.not_equal</c> compares one).</exception>
        [NDScoped]
        public static NDArray<bool> operator !=(object lhs, NDArray rhs) => ComparisonOperand(lhs) != rhs;
    }
}
