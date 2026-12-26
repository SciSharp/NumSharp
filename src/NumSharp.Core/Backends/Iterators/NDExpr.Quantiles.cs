using System;
using System.Collections.Generic;

// =============================================================================
// NDExpr.Quantiles.cs — medians, percentiles and quantiles of an expression
// =============================================================================
//
// Which element stands in the middle depends on all of them, and NumPy finds it by partitioning a copy. So each of these is NumPy's
// function over the array of the expression, computed first in one fused pass:
//
//     (x - Median(x)) / Median(Abs(x - Median(x)))          a robust score: two medians, three passes
//
// np.median and np.nanmedian have the arguments of a reduction and are two (NDExpr.Reductions.cs). A quantile has a second operand, the
// fractions, whose axes come first in the result: a function over whole arrays (NDExpr.ArrayFunctions.cs).
// =============================================================================

namespace NumSharp.Backends.Iteration
{
    /// <summary><c>np.quantile</c>, <c>np.percentile</c>, and their NaN-skipping forms.</summary>
    internal sealed class NDExprQuantile : NDExprArrayFunction
    {
        /// <summary>Whether the fractions are out of 100.</summary>
        internal readonly bool IsPercentile;

        /// <summary>Whether a NaN counts as missing.</summary>
        internal readonly bool SkipsNaN;

        /// <summary>The axis, a tuple of axes, or null.</summary>
        internal readonly NDAxis? Axis;

        /// <summary>How to estimate, by NumPy's name.</summary>
        internal readonly string Method;

        /// <summary>Whether the reduced axes stay with length 1.</summary>
        internal readonly bool Keepdims;

        private readonly bool _hasWeights;

        /// <summary>Stores the settings.</summary>
        /// <param name="isPercentile">Whether the fractions are out of 100.</param>
        /// <param name="skipsNaN">Whether a NaN counts as missing.</param>
        /// <param name="axis">The axis, a tuple of axes, or null for all elements.</param>
        /// <param name="method">How to estimate, by NumPy's name.</param>
        /// <param name="keepdims">Whether the reduced axes stay with length 1.</param>
        /// <param name="hasWeights">Whether the third operand is weights.</param>
        internal NDExprQuantile(bool isPercentile, bool skipsNaN, NDAxis? axis, string method, bool keepdims, bool hasWeights)
            : base((skipsNaN ? "nan" : "") + (isPercentile ? "percentile" : "quantile"), $"{axis},{method},{keepdims},{hasWeights}")
        {
            IsPercentile = isPercentile;
            SkipsNaN = skipsNaN;
            Axis = axis;
            Method = method;
            Keepdims = keepdims;
            _hasWeights = hasWeights;
        }

        /// <inheritdoc/>
        internal override bool HasOut => true;

        /// <inheritdoc/>
        /// <remarks>float64 for integers, but their own dtype with a whole fraction and with a method that picks an element; float32 keeps
        ///     float32 beside a Python float and not beside an array of float64: the function is asked.</remarks>
        internal override NPTypeCode TypeOf(NDExprTypeInfo[] operands) => DtypeOverOnes(new NDExprQuantile(IsPercentile, SkipsNaN, null, Method, false, _hasWeights), operands);

        /// <inheritdoc/>
        internal override bool TryShapeOver(Shape[] operands, out Shape result)
        {
            if (!NDExprReduceArguments.TryReduce(operands[0], Axis, Keepdims, out result))
                return false;
            if (SkipsNaN && operands[0].size == 0)
                return true;   // np.nanquantile of nothing is np.nanmean of it, which has no axes for the fractions
            var dims = new List<long>(operands[1].dimensions);
            dims.AddRange(result.dimensions);
            result = new Shape(dims.ToArray(), copy: false);
            return true;
        }

        /// <inheritdoc/>
        internal override NDArray Run(TensorEngine engine, NDArray[] operands, NDArray @out)
        {
            NDArray a = operands[0], q = operands[1], weights = _hasWeights ? operands[2] : null;
            var axes = Axis?.ToArray();
            return (IsPercentile, SkipsNaN) switch
            {
                (true, false) => engine.Percentile(a, q, axes, @out, false, Method, Keepdims, weights),
                (false, false) => engine.Quantile(a, q, axes, @out, false, Method, Keepdims, weights),
                (true, true) => engine.NanPercentile(a, q, axes, @out, false, Method, Keepdims, weights),
                _ => engine.NanQuantile(a, q, axes, @out, false, Method, Keepdims, weights),
            };
        }

        /// <inheritdoc/>
        internal override void Write(NDExprFormula formula, NDExpr[] operands)
        {
            formula.Write($"np.{Name}(");
            formula.Alone(operands[0]);
            formula.Write(", ");
            formula.Alone(operands[1]);
            if (Axis is { } axis)
                formula.Keyword("axis", axis.ToString());
            if (Method != "linear")
                formula.Keyword("method", Method is null ? "None" : Backends.Printing.PyRepr.Str(Method));
            if (Keepdims)
                formula.Keyword("keepdims", "True");
            formula.Keyword("weights", _hasWeights ? operands[2] : null);
            formula.Write(")");
        }
    }

    public abstract partial class NDExpr
    {
        /// <summary>Builds the call of one of the four quantile functions.</summary>
        /// <param name="isPercentile">Whether the fractions are out of 100.</param>
        /// <param name="skipsNaN">Whether a NaN counts as missing.</param>
        /// <param name="a">The expression.</param>
        /// <param name="q">The fractions.</param>
        /// <param name="axis">The axis or axes, or null.</param>
        /// <param name="method">The method's name.</param>
        /// <param name="keepdims">Whether the reduced axes stay.</param>
        /// <param name="weights">The weights, or null.</param>
        /// <returns>The node.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="a"/> or <paramref name="q"/> is null.</exception>
        private static NDExpr QuantileOf(bool isPercentile, bool skipsNaN, NDExpr a, NDExpr q, NDAxis? axis, string method, bool keepdims, NDExpr weights)
        {
            var function = new NDExprQuantile(isPercentile, skipsNaN, axis, method, keepdims, weights is not null);
            return weights is null ? new ArrayFunctionNode(function, a, q) : new ArrayFunctionNode(function, a, q, weights);
        }

        /// <summary>
        ///     <c>np.percentile</c> of an expression: the value below which a given part of its elements lie, out of 100.
        ///     <c>Clip(x, Percentile(x, 1), Percentile(x, 99))</c> cuts the outliers off.
        /// </summary>
        /// <param name="a">The expression, of real numbers.</param>
        /// <param name="q">The percentages, 0 to 100: a number, or an array of them, whose axis is then the first of the result.</param>
        /// <param name="axis">The axis (negative counts from the end), a tuple of axes taken together (<c>(0, 2)</c>), or null for all
        ///     elements.</param>
        /// <param name="method">How to estimate between two elements: <c>"linear"</c>, or one of NumPy's twelve others. Those that pick an
        ///     element (<c>"lower"</c>, <c>"higher"</c>, <c>"nearest"</c>, <c>"inverted_cdf"</c>, <c>"closest_observation"</c>) keep the
        ///     dtype of the expression.</param>
        /// <param name="keepdims">Keep the reduced axes with length 1, so the result broadcasts against the expression.</param>
        /// <param name="weights">How often each element counts, shaped like <paramref name="a"/> or like its axis; with
        ///     <c>method: "inverted_cdf"</c> only. Null for once each.</param>
        /// <returns>The node.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="a"/> or <paramref name="q"/> is null.</exception>
        /// <remarks>
        ///     A statement of its own: the expression is computed into an array first. Two percentiles of one expression cost less as one
        ///     call with both than as two. float32 stays float32 beside a number; an array of float64 percentages makes float64. The
        ///     evaluation refuses what np.percentile refuses: a percentage past 100, a method NumPy does not have, complex numbers.
        /// </remarks>
        public static NDExpr Percentile(NDExpr a, NDExpr q, NDAxis? axis = null, string method = "linear", bool keepdims = false, NDExpr weights = null)
            => QuantileOf(true, false, a, q, axis, method, keepdims, weights);

        /// <summary><see cref="Percentile(NDExpr, NDExpr, NDAxis?, string, bool, NDExpr)"/> with the axis as one <c>int</c>: what a C# integer
        ///     binds, forwarding to the NDAxis form.</summary>
        /// <param name="axis">The axis; a negative value counts from the end.</param>
        /// <inheritdoc cref="Percentile(NDExpr, NDExpr, NDAxis?, string, bool, NDExpr)"/>
        public static NDExpr Percentile(NDExpr a, NDExpr q, int axis, string method = "linear", bool keepdims = false, NDExpr weights = null)
            => Percentile(a, q, (NDAxis?)axis, method, keepdims, weights);

        /// <summary><see cref="Percentile(NDExpr, NDExpr, NDAxis?, string, bool, NDExpr)"/> with the axes as an <c>int[]</c>: what an
        ///     <c>int[]</c> and a bare <c>null</c> bind, forwarding to the NDAxis form.</summary>
        /// <param name="axis">The axes as NumPy's tuple, or null for all elements.</param>
        /// <inheritdoc cref="Percentile(NDExpr, NDExpr, NDAxis?, string, bool, NDExpr)"/>
        public static NDExpr Percentile(NDExpr a, NDExpr q, int[] axis, string method = "linear", bool keepdims = false, NDExpr weights = null)
            => Percentile(a, q, (NDAxis?)axis, method, keepdims, weights);

        /// <summary><c>np.quantile</c> of an expression: <see cref="Percentile(NDExpr, NDExpr, NDAxis?, string, bool, NDExpr)"/> with fractions
        ///     from 0 to 1.</summary>
        /// <param name="a">The expression, of real numbers.</param>
        /// <param name="q">The fractions, 0 to 1: a number, or an array of them, whose axis is then the first of the result. The integers 0
        ///     and 1 give the smallest and the largest element in the expression's own dtype.</param>
        /// <param name="axis">The axis (negative counts from the end), a tuple of axes taken together, or null for all elements.</param>
        /// <param name="method">How to estimate between two elements, by NumPy's name.</param>
        /// <param name="keepdims">Keep the reduced axes with length 1, so the result broadcasts against the expression.</param>
        /// <param name="weights">How often each element counts, with <c>method: "inverted_cdf"</c> only; null for once each.</param>
        /// <returns>The node.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="a"/> or <paramref name="q"/> is null.</exception>
        /// <remarks>Everything else is <see cref="Percentile(NDExpr, NDExpr, NDAxis?, string, bool, NDExpr)"/>'s.</remarks>
        public static NDExpr Quantile(NDExpr a, NDExpr q, NDAxis? axis = null, string method = "linear", bool keepdims = false, NDExpr weights = null)
            => QuantileOf(false, false, a, q, axis, method, keepdims, weights);

        /// <summary><see cref="Quantile(NDExpr, NDExpr, NDAxis?, string, bool, NDExpr)"/> with the axis as one <c>int</c>: what a C# integer
        ///     binds, forwarding to the NDAxis form.</summary>
        /// <param name="axis">The axis; a negative value counts from the end.</param>
        /// <inheritdoc cref="Quantile(NDExpr, NDExpr, NDAxis?, string, bool, NDExpr)"/>
        public static NDExpr Quantile(NDExpr a, NDExpr q, int axis, string method = "linear", bool keepdims = false, NDExpr weights = null)
            => Quantile(a, q, (NDAxis?)axis, method, keepdims, weights);

        /// <summary><see cref="Quantile(NDExpr, NDExpr, NDAxis?, string, bool, NDExpr)"/> with the axes as an <c>int[]</c>: what an <c>int[]</c>
        ///     and a bare <c>null</c> bind, forwarding to the NDAxis form.</summary>
        /// <param name="axis">The axes as NumPy's tuple, or null for all elements.</param>
        /// <inheritdoc cref="Quantile(NDExpr, NDExpr, NDAxis?, string, bool, NDExpr)"/>
        public static NDExpr Quantile(NDExpr a, NDExpr q, int[] axis, string method = "linear", bool keepdims = false, NDExpr weights = null)
            => Quantile(a, q, (NDAxis?)axis, method, keepdims, weights);

        /// <summary><c>np.nanpercentile</c> of an expression: <see cref="Percentile(NDExpr, NDExpr, NDAxis?, string, bool, NDExpr)"/> of the
        ///     elements that are not NaN. A row of nothing but NaN gives NaN.</summary>
        /// <param name="a">The expression, of real numbers.</param>
        /// <param name="q">The percentages, 0 to 100: a number, or an array of them.</param>
        /// <param name="axis">The axis (negative counts from the end), a tuple of axes taken together, or null for all elements.</param>
        /// <param name="method">How to estimate between two elements, by NumPy's name.</param>
        /// <param name="keepdims">Keep the reduced axes with length 1, so the result broadcasts against the expression.</param>
        /// <param name="weights">How often each element counts, with <c>method: "inverted_cdf"</c> only; null for once each.</param>
        /// <returns>The node.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="a"/> or <paramref name="q"/> is null.</exception>
        public static NDExpr NanPercentile(NDExpr a, NDExpr q, NDAxis? axis = null, string method = "linear", bool keepdims = false, NDExpr weights = null)
            => QuantileOf(true, true, a, q, axis, method, keepdims, weights);

        /// <summary><see cref="NanPercentile(NDExpr, NDExpr, NDAxis?, string, bool, NDExpr)"/> with the axis as one <c>int</c>: what a C#
        ///     integer binds, forwarding to the NDAxis form.</summary>
        /// <param name="axis">The axis; a negative value counts from the end.</param>
        /// <inheritdoc cref="NanPercentile(NDExpr, NDExpr, NDAxis?, string, bool, NDExpr)"/>
        public static NDExpr NanPercentile(NDExpr a, NDExpr q, int axis, string method = "linear", bool keepdims = false, NDExpr weights = null)
            => NanPercentile(a, q, (NDAxis?)axis, method, keepdims, weights);

        /// <summary><see cref="NanPercentile(NDExpr, NDExpr, NDAxis?, string, bool, NDExpr)"/> with the axes as an <c>int[]</c>: what an
        ///     <c>int[]</c> and a bare <c>null</c> bind, forwarding to the NDAxis form.</summary>
        /// <param name="axis">The axes as NumPy's tuple, or null for all elements.</param>
        /// <inheritdoc cref="NanPercentile(NDExpr, NDExpr, NDAxis?, string, bool, NDExpr)"/>
        public static NDExpr NanPercentile(NDExpr a, NDExpr q, int[] axis, string method = "linear", bool keepdims = false, NDExpr weights = null)
            => NanPercentile(a, q, (NDAxis?)axis, method, keepdims, weights);

        /// <summary><c>np.nanquantile</c> of an expression: <see cref="Quantile(NDExpr, NDExpr, NDAxis?, string, bool, NDExpr)"/> of the elements
        ///     that are not NaN. A row of nothing but NaN gives NaN.</summary>
        /// <param name="a">The expression, of real numbers.</param>
        /// <param name="q">The fractions, 0 to 1: a number, or an array of them.</param>
        /// <param name="axis">The axis (negative counts from the end), a tuple of axes taken together, or null for all elements.</param>
        /// <param name="method">How to estimate between two elements, by NumPy's name.</param>
        /// <param name="keepdims">Keep the reduced axes with length 1, so the result broadcasts against the expression.</param>
        /// <param name="weights">How often each element counts, with <c>method: "inverted_cdf"</c> only; null for once each.</param>
        /// <returns>The node.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="a"/> or <paramref name="q"/> is null.</exception>
        public static NDExpr NanQuantile(NDExpr a, NDExpr q, NDAxis? axis = null, string method = "linear", bool keepdims = false, NDExpr weights = null)
            => QuantileOf(false, true, a, q, axis, method, keepdims, weights);

        /// <summary><see cref="NanQuantile(NDExpr, NDExpr, NDAxis?, string, bool, NDExpr)"/> with the axis as one <c>int</c>: what a C# integer
        ///     binds, forwarding to the NDAxis form.</summary>
        /// <param name="axis">The axis; a negative value counts from the end.</param>
        /// <inheritdoc cref="NanQuantile(NDExpr, NDExpr, NDAxis?, string, bool, NDExpr)"/>
        public static NDExpr NanQuantile(NDExpr a, NDExpr q, int axis, string method = "linear", bool keepdims = false, NDExpr weights = null)
            => NanQuantile(a, q, (NDAxis?)axis, method, keepdims, weights);

        /// <summary><see cref="NanQuantile(NDExpr, NDExpr, NDAxis?, string, bool, NDExpr)"/> with the axes as an <c>int[]</c>: what an
        ///     <c>int[]</c> and a bare <c>null</c> bind, forwarding to the NDAxis form.</summary>
        /// <param name="axis">The axes as NumPy's tuple, or null for all elements.</param>
        /// <inheritdoc cref="NanQuantile(NDExpr, NDExpr, NDAxis?, string, bool, NDExpr)"/>
        public static NDExpr NanQuantile(NDExpr a, NDExpr q, int[] axis, string method = "linear", bool keepdims = false, NDExpr weights = null)
            => NanQuantile(a, q, (NDAxis?)axis, method, keepdims, weights);

        /// <summary>
        ///     <c>np.median</c> of an expression: its middle element, or the mean of the two. The outlier-proof centre:
        ///     <c>Abs(x - Median(x))</c> are the deviations that a robust spread is the median of.
        /// </summary>
        /// <param name="a">The expression.</param>
        /// <param name="axis">The axis to reduce (negative counts from the end), a tuple of axes reduced together (<c>(0, 2)</c>), or null
        ///     for every axis.</param>
        /// <param name="keepdims">Keep the reduced axes with length 1, so the result broadcasts against the expression.</param>
        /// <returns>A reduction node, an expression for <c>np.evaluate</c> or <see cref="Compile()"/>, or a part of one; it computes nothing
        ///     itself.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="a"/> is null.</exception>
        /// <remarks>The expression is computed into an array first, which np.median partitions. float64 for integers and bool, the
        ///     expression's dtype otherwise. A NaN is the answer of its row; <see cref="NanMedian(NDExpr, NDAxis?, bool)"/> skips it.
        ///     np.median's <c>overwrite_input=</c> has no use here: an expression never writes into its operands.</remarks>
        public static NDExpr Median(NDExpr a, NDAxis? axis = null, bool keepdims = false)
            => new ReduceNode(NDExprReduceKind.Median, NotNull(a), new NDExprReduceArguments(axis, keepdims: keepdims));

        /// <summary><see cref="Median(NDExpr, NDAxis?, bool)"/> with the axis as one <c>int</c>: what a C# integer binds, forwarding to the
        ///     NDAxis form.</summary>
        /// <param name="axis">The axis; a negative value counts from the end.</param>
        /// <inheritdoc cref="Median(NDExpr, NDAxis?, bool)"/>
        public static NDExpr Median(NDExpr a, int axis, bool keepdims = false) => Median(a, (NDAxis?)axis, keepdims);

        /// <summary><see cref="Median(NDExpr, NDAxis?, bool)"/> with the axes as an <c>int[]</c>: what an <c>int[]</c> and a bare <c>null</c>
        ///     bind, forwarding to the NDAxis form.</summary>
        /// <param name="axis">The axes as NumPy's tuple, or null for every axis.</param>
        /// <inheritdoc cref="Median(NDExpr, NDAxis?, bool)"/>
        public static NDExpr Median(NDExpr a, int[] axis, bool keepdims = false) => Median(a, (NDAxis?)axis, keepdims);

        /// <summary><c>np.nanmedian</c> of an expression: <see cref="Median(NDExpr, NDAxis?, bool)"/> of the elements that are not NaN. A row of
        ///     nothing but NaN gives NaN.</summary>
        /// <param name="a">The expression.</param>
        /// <param name="axis">The axis to reduce (negative counts from the end), a tuple of axes reduced together, or null for every
        ///     axis.</param>
        /// <param name="keepdims">Keep the reduced axes with length 1, so the result broadcasts against the expression.</param>
        /// <returns>A reduction node, an expression for <c>np.evaluate</c> or <see cref="Compile()"/>, or a part of one; it computes nothing
        ///     itself.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="a"/> is null.</exception>
        public static NDExpr NanMedian(NDExpr a, NDAxis? axis = null, bool keepdims = false)
            => new ReduceNode(NDExprReduceKind.NanMedian, NotNull(a), new NDExprReduceArguments(axis, keepdims: keepdims));

        /// <summary><see cref="NanMedian(NDExpr, NDAxis?, bool)"/> with the axis as one <c>int</c>: what a C# integer binds, forwarding to the
        ///     NDAxis form.</summary>
        /// <param name="axis">The axis; a negative value counts from the end.</param>
        /// <inheritdoc cref="NanMedian(NDExpr, NDAxis?, bool)"/>
        public static NDExpr NanMedian(NDExpr a, int axis, bool keepdims = false) => NanMedian(a, (NDAxis?)axis, keepdims);

        /// <summary><see cref="NanMedian(NDExpr, NDAxis?, bool)"/> with the axes as an <c>int[]</c>: what an <c>int[]</c> and a bare
        ///     <c>null</c> bind, forwarding to the NDAxis form.</summary>
        /// <param name="axis">The axes as NumPy's tuple, or null for every axis.</param>
        /// <inheritdoc cref="NanMedian(NDExpr, NDAxis?, bool)"/>
        public static NDExpr NanMedian(NDExpr a, int[] axis, bool keepdims = false) => NanMedian(a, (NDAxis?)axis, keepdims);
    }
}
