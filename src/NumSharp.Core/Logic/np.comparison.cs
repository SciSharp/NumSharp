using NumSharp.Backends;
using NumSharp.Backends.Kernels;
using NumSharp.Generic;

namespace NumSharp
{
    public static partial class np
    {
        #region None

        /// <summary>The engine a comparison runs on when one of its operands may be null, Python's <c>None</c>.</summary>
        /// <param name="x1">The first operand, or null.</param>
        /// <param name="x2">The second operand, or null.</param>
        /// <returns>The engine of the first operand there is; the default one for two nulls.</returns>
        private static TensorEngine EngineOf(NDArray x1, NDArray x2) => (x1 ?? x2)?.TensorEngine ?? TensorEngine.Default;

        /// <summary>
        ///     A comparison function beside null, Python's <c>None</c>, whose other operand is a C# value. A refusal names the function's
        ///     own order, <c>np.less(None, a)</c>, where the operator <c>None &lt; a</c> asks the array for <c>a > None</c>.
        /// </summary>
        /// <param name="op">The function's comparison.</param>
        /// <param name="x1">The first operand, or null.</param>
        /// <param name="x2">The second operand, or null.</param>
        /// <returns>False for every element (<c>equal</c>), True for every element (<c>not_equal</c>); 0-d for two nulls.</returns>
        /// <exception cref="TypeError">An ordering that compares an element.</exception>
        /// <exception cref="System.NotSupportedException">The value has no NumSharp array form.</exception>
        [NDScoped]
        private static NDArray<bool> CompareWithNone(ComparisonOp op, object x1, object x2)
            => NDArray.Comparison(op, NDArray.ComparisonOperand(x1), NDArray.ComparisonOperand(x2));

        #endregion

        #region equal

        /// <summary>
        /// Return (x1 == x2) element-wise.
        /// Mirrors NumPy's ufunc signature: <c>equal(x1, x2, /, out=None, *, where=True, dtype=None)</c>.
        /// A plain call returns a bool-dtype array (the instance is an <see cref="NDArray{T}"/> of bool —
        /// cast or use the <c>==</c> operator for the typed wrapper).
        /// </summary>
        /// <param name="x1">Input array; null is Python's <c>None</c>: none of its elements equals it.</param>
        /// <param name="x2">Input array, or null for <c>None</c>.</param>
        /// <param name="@out">A location into which the result is stored; any numeric dtype (bool casts same_kind to all of them, True→1); returned as-is.</param>
        /// <param name="where">Boolean mask: only mask-true elements are computed/written; masked-off out slots keep prior contents.</param>
        /// <param name="dtype">Validate-only (NumPy parity): comparisons have bool loops only — any non-bool request raises the no-loop TypeError.</param>
        /// <remarks>https://numpy.org/doc/stable/reference/generated/numpy.equal.html</remarks>
        /// <exception cref="ValueError">A <c>numpy.matrix</c> operand whose result cannot be a matrix: more than two axes longer than 1 (<c>shape too large to be a matrix.</c>).</exception>
        /// <remarks>
        ///     A <c>numpy.char.chararray</c> input gives a chararray VIEW of a text result (NumPy's
        ///     <c>__array_wrap__</c>), a plain array of a result of another dtype; a chararray
        ///     <paramref name="out"/> comes back as a new chararray view of it.
        /// </remarks>
        /// <exception cref="ValueError">A short <c>numpy.char.chararray</c> input (0-d, or 1-d with at most
        ///     <c>np.getbufsize()</c> elements) that NumPy's trivial loop copies into a loop dtype
        ///     that is not string data — bool for the logical ufuncs, StringDType beside a
        ///     StringDType operand — without a <paramref name="where"/> mask: the finalize error
        ///     (<c>Can only create a chararray from string data.</c>).</exception>
        public static NDArray equal(NDArray x1, NDArray x2, NDArray @out = null, NDArray where = null, DType dtype = null)
            => EngineOf(x1, x2).Compare(x1, x2, dtype, @out, where);

        /// <summary>
        /// Return (x1 == x2) element-wise with scalar.
        /// </summary>
        /// <param name="x1">Input array, or null for Python's <c>None</c>.</param>
        /// <param name="x2">Scalar or array-like value, or null.</param>
        /// <returns>Output array of bools.</returns>
        public static NDArray<bool> equal(NDArray x1, object x2) => x1 is null || x2 is null ? CompareWithNone(ComparisonOp.Equal, x1, x2) : x1 == x2;

        /// <summary>
        /// Return (x1 == x2) element-wise with scalar on left.
        /// </summary>
        /// <param name="x1">Scalar or array-like value, or null for Python's <c>None</c>.</param>
        /// <param name="x2">Input array, or null.</param>
        /// <returns>Output array of bools.</returns>
        public static NDArray<bool> equal(object x1, NDArray x2) => x1 is null || x2 is null ? CompareWithNone(ComparisonOp.Equal, x1, x2) : x1 == x2;

        #endregion

        #region not_equal

        /// <summary>
        /// Return (x1 != x2) element-wise.
        /// Mirrors NumPy's ufunc signature: <c>not_equal(x1, x2, /, out=None, *, where=True, dtype=None)</c>.
        /// A plain call returns a bool-dtype array (the instance is an <see cref="NDArray{T}"/> of bool —
        /// cast or use the <c>!=</c> operator for the typed wrapper).
        /// </summary>
        /// <param name="x1">Input array; null is Python's <c>None</c>: each of its elements differs from it.</param>
        /// <param name="x2">Input array, or null for <c>None</c>.</param>
        /// <param name="@out">A location into which the result is stored; any numeric dtype (bool casts same_kind to all of them, True→1); returned as-is.</param>
        /// <param name="where">Boolean mask: only mask-true elements are computed/written; masked-off out slots keep prior contents.</param>
        /// <param name="dtype">Validate-only (NumPy parity): comparisons have bool loops only — any non-bool request raises the no-loop TypeError.</param>
        /// <remarks>https://numpy.org/doc/stable/reference/generated/numpy.not_equal.html</remarks>
        /// <exception cref="ValueError">A <c>numpy.matrix</c> operand whose result cannot be a matrix: more than two axes longer than 1 (<c>shape too large to be a matrix.</c>).</exception>
        /// <remarks>
        ///     A <c>numpy.char.chararray</c> input gives a chararray VIEW of a text result (NumPy's
        ///     <c>__array_wrap__</c>), a plain array of a result of another dtype; a chararray
        ///     <paramref name="out"/> comes back as a new chararray view of it.
        /// </remarks>
        /// <exception cref="ValueError">A short <c>numpy.char.chararray</c> input (0-d, or 1-d with at most
        ///     <c>np.getbufsize()</c> elements) that NumPy's trivial loop copies into a loop dtype
        ///     that is not string data — bool for the logical ufuncs, StringDType beside a
        ///     StringDType operand — without a <paramref name="where"/> mask: the finalize error
        ///     (<c>Can only create a chararray from string data.</c>).</exception>
        public static NDArray not_equal(NDArray x1, NDArray x2, NDArray @out = null, NDArray where = null, DType dtype = null)
            => EngineOf(x1, x2).NotEqual(x1, x2, dtype, @out, where);

        /// <summary>
        /// Return (x1 != x2) element-wise with scalar.
        /// </summary>
        /// <param name="x1">Input array, or null for Python's <c>None</c>.</param>
        /// <param name="x2">Scalar or array-like value, or null.</param>
        /// <returns>Output array of bools.</returns>
        public static NDArray<bool> not_equal(NDArray x1, object x2) => x1 is null || x2 is null ? CompareWithNone(ComparisonOp.NotEqual, x1, x2) : x1 != x2;

        /// <summary>
        /// Return (x1 != x2) element-wise with scalar on left.
        /// </summary>
        /// <param name="x1">Scalar or array-like value, or null for Python's <c>None</c>.</param>
        /// <param name="x2">Input array, or null.</param>
        /// <returns>Output array of bools.</returns>
        public static NDArray<bool> not_equal(object x1, NDArray x2) => x1 is null || x2 is null ? CompareWithNone(ComparisonOp.NotEqual, x1, x2) : x1 != x2;

        #endregion

        #region less

        /// <summary>
        /// Return (x1 &lt; x2) element-wise.
        /// Mirrors NumPy's ufunc signature: <c>less(x1, x2, /, out=None, *, where=True, dtype=None)</c>.
        /// A plain call returns a bool-dtype array (the instance is an <see cref="NDArray{T}"/> of bool —
        /// cast or use the <c>&lt;</c> operator for the typed wrapper).
        /// </summary>
        /// <param name="x1">Input array; null is Python's <c>None</c>: ordering an element with it is a TypeError.</param>
        /// <param name="x2">Input array, or null for <c>None</c>.</param>
        /// <param name="@out">A location into which the result is stored; any numeric dtype (bool casts same_kind to all of them, True→1); returned as-is.</param>
        /// <param name="where">Boolean mask: only mask-true elements are computed/written; masked-off out slots keep prior contents.</param>
        /// <param name="dtype">Validate-only (NumPy parity): comparisons have bool loops only — any non-bool request raises the no-loop TypeError.</param>
        /// <remarks>https://numpy.org/doc/stable/reference/generated/numpy.less.html</remarks>
        /// <exception cref="ValueError">A <c>numpy.matrix</c> operand whose result cannot be a matrix: more than two axes longer than 1 (<c>shape too large to be a matrix.</c>).</exception>
        /// <remarks>
        ///     A <c>numpy.char.chararray</c> input gives a chararray VIEW of a text result (NumPy's
        ///     <c>__array_wrap__</c>), a plain array of a result of another dtype; a chararray
        ///     <paramref name="out"/> comes back as a new chararray view of it.
        /// </remarks>
        /// <exception cref="ValueError">A short <c>numpy.char.chararray</c> input (0-d, or 1-d with at most
        ///     <c>np.getbufsize()</c> elements) that NumPy's trivial loop copies into a loop dtype
        ///     that is not string data — bool for the logical ufuncs, StringDType beside a
        ///     StringDType operand — without a <paramref name="where"/> mask: the finalize error
        ///     (<c>Can only create a chararray from string data.</c>).</exception>
        public static NDArray less(NDArray x1, NDArray x2, NDArray @out = null, NDArray where = null, DType dtype = null)
            => EngineOf(x1, x2).Less(x1, x2, dtype, @out, where);

        /// <summary>
        /// Return (x1 &lt; x2) element-wise with scalar.
        /// </summary>
        /// <param name="x1">Input array, or null for Python's <c>None</c>.</param>
        /// <param name="x2">Scalar or array-like value, or null.</param>
        /// <returns>Output array of bools.</returns>
        /// <exception cref="TypeError">An operand is null and an element is compared with it (<c>'&lt;' not supported between
        ///     instances of 'float' and 'NoneType'</c>).</exception>
        public static NDArray<bool> less(NDArray x1, object x2) => x1 is null || x2 is null ? CompareWithNone(ComparisonOp.Less, x1, x2) : x1 < x2;

        /// <summary>
        /// Return (x1 &lt; x2) element-wise with scalar on left.
        /// </summary>
        /// <param name="x1">Scalar or array-like value, or null for Python's <c>None</c>.</param>
        /// <param name="x2">Input array, or null.</param>
        /// <returns>Output array of bools.</returns>
        /// <exception cref="TypeError">An operand is null and an element is compared with it (<c>'&lt;' not supported between
        ///     instances of 'float' and 'NoneType'</c>).</exception>
        public static NDArray<bool> less(object x1, NDArray x2) => x1 is null || x2 is null ? CompareWithNone(ComparisonOp.Less, x1, x2) : x1 < x2;

        #endregion

        #region greater

        /// <summary>
        /// Return (x1 &gt; x2) element-wise.
        /// Mirrors NumPy's ufunc signature: <c>greater(x1, x2, /, out=None, *, where=True, dtype=None)</c>.
        /// A plain call returns a bool-dtype array (the instance is an <see cref="NDArray{T}"/> of bool —
        /// cast or use the <c>&gt;</c> operator for the typed wrapper).
        /// </summary>
        /// <param name="x1">Input array; null is Python's <c>None</c>: ordering an element with it is a TypeError.</param>
        /// <param name="x2">Input array, or null for <c>None</c>.</param>
        /// <param name="@out">A location into which the result is stored; any numeric dtype (bool casts same_kind to all of them, True→1); returned as-is.</param>
        /// <param name="where">Boolean mask: only mask-true elements are computed/written; masked-off out slots keep prior contents.</param>
        /// <param name="dtype">Validate-only (NumPy parity): comparisons have bool loops only — any non-bool request raises the no-loop TypeError.</param>
        /// <remarks>https://numpy.org/doc/stable/reference/generated/numpy.greater.html</remarks>
        /// <exception cref="ValueError">A <c>numpy.matrix</c> operand whose result cannot be a matrix: more than two axes longer than 1 (<c>shape too large to be a matrix.</c>).</exception>
        /// <remarks>
        ///     A <c>numpy.char.chararray</c> input gives a chararray VIEW of a text result (NumPy's
        ///     <c>__array_wrap__</c>), a plain array of a result of another dtype; a chararray
        ///     <paramref name="out"/> comes back as a new chararray view of it.
        /// </remarks>
        /// <exception cref="ValueError">A short <c>numpy.char.chararray</c> input (0-d, or 1-d with at most
        ///     <c>np.getbufsize()</c> elements) that NumPy's trivial loop copies into a loop dtype
        ///     that is not string data — bool for the logical ufuncs, StringDType beside a
        ///     StringDType operand — without a <paramref name="where"/> mask: the finalize error
        ///     (<c>Can only create a chararray from string data.</c>).</exception>
        public static NDArray greater(NDArray x1, NDArray x2, NDArray @out = null, NDArray where = null, DType dtype = null)
            => EngineOf(x1, x2).Greater(x1, x2, dtype, @out, where);

        /// <summary>
        /// Return (x1 &gt; x2) element-wise with scalar.
        /// </summary>
        /// <param name="x1">Input array, or null for Python's <c>None</c>.</param>
        /// <param name="x2">Scalar or array-like value, or null.</param>
        /// <returns>Output array of bools.</returns>
        /// <exception cref="TypeError">An operand is null and an element is compared with it (<c>'&gt;' not supported between
        ///     instances of 'float' and 'NoneType'</c>).</exception>
        public static NDArray<bool> greater(NDArray x1, object x2) => x1 is null || x2 is null ? CompareWithNone(ComparisonOp.Greater, x1, x2) : x1 > x2;

        /// <summary>
        /// Return (x1 &gt; x2) element-wise with scalar on left.
        /// </summary>
        /// <param name="x1">Scalar or array-like value, or null for Python's <c>None</c>.</param>
        /// <param name="x2">Input array, or null.</param>
        /// <returns>Output array of bools.</returns>
        /// <exception cref="TypeError">An operand is null and an element is compared with it (<c>'&gt;' not supported between
        ///     instances of 'float' and 'NoneType'</c>).</exception>
        public static NDArray<bool> greater(object x1, NDArray x2) => x1 is null || x2 is null ? CompareWithNone(ComparisonOp.Greater, x1, x2) : x1 > x2;

        #endregion

        #region less_equal

        /// <summary>
        /// Return (x1 &lt;= x2) element-wise.
        /// Mirrors NumPy's ufunc signature: <c>less_equal(x1, x2, /, out=None, *, where=True, dtype=None)</c>.
        /// A plain call returns a bool-dtype array (the instance is an <see cref="NDArray{T}"/> of bool —
        /// cast or use the <c>&lt;=</c> operator for the typed wrapper).
        /// </summary>
        /// <param name="x1">Input array; null is Python's <c>None</c>: ordering an element with it is a TypeError.</param>
        /// <param name="x2">Input array, or null for <c>None</c>.</param>
        /// <param name="@out">A location into which the result is stored; any numeric dtype (bool casts same_kind to all of them, True→1); returned as-is.</param>
        /// <param name="where">Boolean mask: only mask-true elements are computed/written; masked-off out slots keep prior contents.</param>
        /// <param name="dtype">Validate-only (NumPy parity): comparisons have bool loops only — any non-bool request raises the no-loop TypeError.</param>
        /// <remarks>https://numpy.org/doc/stable/reference/generated/numpy.less_equal.html</remarks>
        /// <exception cref="ValueError">A <c>numpy.matrix</c> operand whose result cannot be a matrix: more than two axes longer than 1 (<c>shape too large to be a matrix.</c>).</exception>
        /// <remarks>
        ///     A <c>numpy.char.chararray</c> input gives a chararray VIEW of a text result (NumPy's
        ///     <c>__array_wrap__</c>), a plain array of a result of another dtype; a chararray
        ///     <paramref name="out"/> comes back as a new chararray view of it.
        /// </remarks>
        /// <exception cref="ValueError">A short <c>numpy.char.chararray</c> input (0-d, or 1-d with at most
        ///     <c>np.getbufsize()</c> elements) that NumPy's trivial loop copies into a loop dtype
        ///     that is not string data — bool for the logical ufuncs, StringDType beside a
        ///     StringDType operand — without a <paramref name="where"/> mask: the finalize error
        ///     (<c>Can only create a chararray from string data.</c>).</exception>
        public static NDArray less_equal(NDArray x1, NDArray x2, NDArray @out = null, NDArray where = null, DType dtype = null)
            => EngineOf(x1, x2).LessEqual(x1, x2, dtype, @out, where);

        /// <summary>
        /// Return (x1 &lt;= x2) element-wise with scalar.
        /// </summary>
        /// <param name="x1">Input array, or null for Python's <c>None</c>.</param>
        /// <param name="x2">Scalar or array-like value, or null.</param>
        /// <returns>Output array of bools.</returns>
        /// <exception cref="TypeError">An operand is null and an element is compared with it (<c>'&lt;=' not supported between
        ///     instances of 'float' and 'NoneType'</c>).</exception>
        public static NDArray<bool> less_equal(NDArray x1, object x2) => x1 is null || x2 is null ? CompareWithNone(ComparisonOp.LessEqual, x1, x2) : x1 <= x2;

        /// <summary>
        /// Return (x1 &lt;= x2) element-wise with scalar on left.
        /// </summary>
        /// <param name="x1">Scalar or array-like value, or null for Python's <c>None</c>.</param>
        /// <param name="x2">Input array, or null.</param>
        /// <returns>Output array of bools.</returns>
        /// <exception cref="TypeError">An operand is null and an element is compared with it (<c>'&lt;=' not supported between
        ///     instances of 'float' and 'NoneType'</c>).</exception>
        public static NDArray<bool> less_equal(object x1, NDArray x2) => x1 is null || x2 is null ? CompareWithNone(ComparisonOp.LessEqual, x1, x2) : x1 <= x2;

        #endregion

        #region greater_equal

        /// <summary>
        /// Return (x1 &gt;= x2) element-wise.
        /// Mirrors NumPy's ufunc signature: <c>greater_equal(x1, x2, /, out=None, *, where=True, dtype=None)</c>.
        /// A plain call returns a bool-dtype array (the instance is an <see cref="NDArray{T}"/> of bool —
        /// cast or use the <c>&gt;=</c> operator for the typed wrapper).
        /// </summary>
        /// <param name="x1">Input array; null is Python's <c>None</c>: ordering an element with it is a TypeError.</param>
        /// <param name="x2">Input array, or null for <c>None</c>.</param>
        /// <param name="@out">A location into which the result is stored; any numeric dtype (bool casts same_kind to all of them, True→1); returned as-is.</param>
        /// <param name="where">Boolean mask: only mask-true elements are computed/written; masked-off out slots keep prior contents.</param>
        /// <param name="dtype">Validate-only (NumPy parity): comparisons have bool loops only — any non-bool request raises the no-loop TypeError.</param>
        /// <remarks>https://numpy.org/doc/stable/reference/generated/numpy.greater_equal.html</remarks>
        /// <exception cref="ValueError">A <c>numpy.matrix</c> operand whose result cannot be a matrix: more than two axes longer than 1 (<c>shape too large to be a matrix.</c>).</exception>
        /// <remarks>
        ///     A <c>numpy.char.chararray</c> input gives a chararray VIEW of a text result (NumPy's
        ///     <c>__array_wrap__</c>), a plain array of a result of another dtype; a chararray
        ///     <paramref name="out"/> comes back as a new chararray view of it.
        /// </remarks>
        /// <exception cref="ValueError">A short <c>numpy.char.chararray</c> input (0-d, or 1-d with at most
        ///     <c>np.getbufsize()</c> elements) that NumPy's trivial loop copies into a loop dtype
        ///     that is not string data — bool for the logical ufuncs, StringDType beside a
        ///     StringDType operand — without a <paramref name="where"/> mask: the finalize error
        ///     (<c>Can only create a chararray from string data.</c>).</exception>
        public static NDArray greater_equal(NDArray x1, NDArray x2, NDArray @out = null, NDArray where = null, DType dtype = null)
            => EngineOf(x1, x2).GreaterEqual(x1, x2, dtype, @out, where);

        /// <summary>
        /// Return (x1 &gt;= x2) element-wise with scalar.
        /// </summary>
        /// <param name="x1">Input array, or null for Python's <c>None</c>.</param>
        /// <param name="x2">Scalar or array-like value, or null.</param>
        /// <returns>Output array of bools.</returns>
        /// <exception cref="TypeError">An operand is null and an element is compared with it (<c>'&gt;=' not supported between
        ///     instances of 'float' and 'NoneType'</c>).</exception>
        public static NDArray<bool> greater_equal(NDArray x1, object x2) => x1 is null || x2 is null ? CompareWithNone(ComparisonOp.GreaterEqual, x1, x2) : x1 >= x2;

        /// <summary>
        /// Return (x1 &gt;= x2) element-wise with scalar on left.
        /// </summary>
        /// <param name="x1">Scalar or array-like value, or null for Python's <c>None</c>.</param>
        /// <param name="x2">Input array, or null.</param>
        /// <returns>Output array of bools.</returns>
        /// <exception cref="TypeError">An operand is null and an element is compared with it (<c>'&gt;=' not supported between
        ///     instances of 'float' and 'NoneType'</c>).</exception>
        public static NDArray<bool> greater_equal(object x1, NDArray x2) => x1 is null || x2 is null ? CompareWithNone(ComparisonOp.GreaterEqual, x1, x2) : x1 >= x2;

        #endregion
    }
}
