using System;
using System.Collections.Generic;
using System.Reflection.Emit;
using System.Text;
using NumSharp.Backends.Kernels;

// =============================================================================
// NDExpr.Reductions.cs — reductions of an expression (sum, mean, max, argmax, average, ...)
// =============================================================================
//
// A reduction IS NumPy's function over the array NumPy's sequence holds for the reduced tree: np.evaluate(NDExpr.Var(tree, axis,
// ddof: 1)) is np.var(t, axis, ddof=1). The nodes only carry the call; the host (DefaultEngine.Evaluate.Reduce.cs) streams t
// through the function's own schedule where the operands allow, and otherwise runs the engine's function over it. One that stands
// inside an expression, (x - mean(x)) / std(x), is evaluated the same way before the loop that reads it (NDExpr.Statements.cs), so
// everything below is about a reduction at the root of some expression.
//
// The factories have the function's signature without out= (np.evaluate's own argument): NumPy's names, order and defaults,
// as the np.* overload trio (NDAxis? axis = null, int axis, int[] axis; argmax / argmin one integer, int?). A parameter that
// is an ARRAY in NumPy is an expression here (where=, mean=, initial=, weights=): a statement operand of its own, evaluated
// over exactly the arrays it reads, never a part of the reduced tree's broadcast.
//
// Where the reduced tree is a rewrite: Any / All / CountNonzero reduce the truth test x != 0 (ComparisonNode.TruthTest:
// flagged, because over text NumPy reads a truth value where a comparison with 0 has no loop), NanSum / NanProd the NaN
// replacement Where(IsNaN(x), fill, x). The streams read the rewrite; the function is called on x (ReduceNode.StatementOperand).
// =============================================================================

namespace NumSharp.Backends.Iteration
{
    public abstract partial class NDExpr
    {
        /// <summary>
        ///     <c>np.sum</c> of an expression, <c>add.reduce</c>'s bits included: <c>Sum(x * y)</c> adds the products
        ///     in NumPy's pairwise order without writing the array of products first.
        /// </summary>
        /// <param name="a">The expression to reduce. A plain array converts to one.</param>
        /// <param name="axis">The axis to reduce (negative counts from the end), a tuple of axes reduced together
        ///     (<c>(0, 2)</c>), or null for every axis. It is checked against the expression's rank when the
        ///     expression is evaluated.</param>
        /// <param name="dtype">The dtype the elements are converted to before they are added, and the result's;
        ///     null for NumPy's own: int64 / uint64 for bool and the integers, the expression's dtype otherwise. Ask
        ///     for a wider one when a sum of float32 loses digits or a product overflows.</param>
        /// <param name="keepdims">Keep the reduced axes with length 1, so the result broadcasts against the
        ///     expression.</param>
        /// <param name="initial">The value the sum starts from (<c>np.sum</c>'s <c>initial=</c>): a number, a 0-d
        ///     array, or an expression of those; null for 0.</param>
        /// <param name="where">A bool array or expression that selects the elements to add (<c>np.sum</c>'s
        ///     <c>where=</c>), broadcast against <paramref name="a"/>; null for all of them. Not np.evaluate's own
        ///     <c>where:</c>, which masks the writes of an elementwise result.</param>
        /// <returns>A reduction node, an expression for <c>np.evaluate</c> or <see cref="Compile()"/>, or a part of one
        ///     (<c>x / Sum(x)</c>); it computes nothing itself.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="a"/> is null.</exception>
        /// <remarks>
        ///     Over operands that share one dense memory order the elements are produced block by block and added as
        ///     they come; any other layout is evaluated into the temporary NumPy's sequence would hold. An empty sum
        ///     is 0. Evaluating it raises what <c>np.sum</c> raises: <see cref="AxisError"/> for an axis out of
        ///     range, <see cref="ValueError"/> for a repeated one.
        /// </remarks>
        public static NDExpr Sum(NDExpr a, NDAxis? axis = null, DType dtype = null, bool keepdims = false,
            NDExpr initial = null, NDExpr @where = null)
            => new ReduceNode(NDExprReduceKind.Sum, NotNull(a),
                new NDExprReduceArguments(axis, dtype: dtype, keepdims: keepdims, initial: initial, @where: @where));

        /// <summary>
        ///     <see cref="Sum(NDExpr, NDAxis?, DType, bool, NDExpr, NDExpr)"/> with the axis as one <c>int</c>: what
        ///     a C# integer binds, forwarding to the NDAxis form.
        /// </summary>
        /// <param name="axis">The axis; a negative value counts from the end.</param>
        /// <inheritdoc cref="Sum(NDExpr, NDAxis?, DType, bool, NDExpr, NDExpr)"/>
        public static NDExpr Sum(NDExpr a, int axis, DType dtype = null, bool keepdims = false, NDExpr initial = null,
            NDExpr @where = null)
            => Sum(a, (NDAxis?)axis, dtype, keepdims, initial, @where);

        /// <summary>
        ///     <see cref="Sum(NDExpr, NDAxis?, DType, bool, NDExpr, NDExpr)"/> with the axes as an <c>int[]</c>: what
        ///     an <c>int[]</c> and a bare <c>null</c> bind, forwarding to the NDAxis form.
        /// </summary>
        /// <param name="axis">The axes as NumPy's tuple (an empty array reduces none), or null for every
        ///     axis.</param>
        /// <inheritdoc cref="Sum(NDExpr, NDAxis?, DType, bool, NDExpr, NDExpr)"/>
        public static NDExpr Sum(NDExpr a, int[] axis, DType dtype = null, bool keepdims = false, NDExpr initial = null,
            NDExpr @where = null)
            => Sum(a, (NDAxis?)axis, dtype, keepdims, initial, @where);

        /// <summary>
        ///     <c>np.prod</c> of an expression: its elements multiplied in NumPy's order, one after the other from 1.
        /// </summary>
        /// <param name="a">The expression to reduce. A plain array converts to one.</param>
        /// <param name="axis">The axis to reduce (negative counts from the end), a tuple of axes reduced together
        ///     (<c>(0, 2)</c>), or null for every axis. It is checked against the expression's rank when the
        ///     expression is evaluated.</param>
        /// <param name="dtype">The dtype the elements are converted to before they are multiplied, and the
        ///     result's; null for NumPy's own: int64 / uint64 for bool and the integers, the expression's dtype
        ///     otherwise. Ask for a wider one when a sum of float32 loses digits or a product overflows.</param>
        /// <param name="keepdims">Keep the reduced axes with length 1, so the result broadcasts against the
        ///     expression.</param>
        /// <param name="initial">The value the product starts from (<c>np.prod</c>'s <c>initial=</c>): a number,
        ///     a 0-d array, or an expression of those; null for 1.</param>
        /// <param name="where">A bool array or expression that selects the elements to multiply (<c>np.prod</c>'s
        ///     <c>where=</c>), broadcast against <paramref name="a"/>; null for all of them. Not np.evaluate's own
        ///     <c>where:</c>, which masks the writes of an elementwise result.</param>
        /// <returns>A reduction node, an expression for <c>np.evaluate</c> or <see cref="Compile()"/>, or a part of one
        ///     (<c>x / Sum(x)</c>); it computes nothing itself.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="a"/> is null.</exception>
        /// <remarks>
        ///     NumPy has no pairwise product, so where an overflow meets a zero decides between infinity and NaN, as
        ///     it does in NumPy. An empty product is 1. Evaluating it raises what <c>np.prod</c> raises:
        ///     <see cref="AxisError"/> for an axis out of range, <see cref="ValueError"/> for a repeated one.
        /// </remarks>
        public static NDExpr Prod(NDExpr a, NDAxis? axis = null, DType dtype = null, bool keepdims = false,
            NDExpr initial = null, NDExpr @where = null)
            => new ReduceNode(NDExprReduceKind.Prod, NotNull(a),
                new NDExprReduceArguments(axis, dtype: dtype, keepdims: keepdims, initial: initial, @where: @where));

        /// <summary>
        ///     <see cref="Prod(NDExpr, NDAxis?, DType, bool, NDExpr, NDExpr)"/> with the axis as one <c>int</c>: what
        ///     a C# integer binds, forwarding to the NDAxis form.
        /// </summary>
        /// <param name="axis">The axis; a negative value counts from the end.</param>
        /// <inheritdoc cref="Prod(NDExpr, NDAxis?, DType, bool, NDExpr, NDExpr)"/>
        public static NDExpr Prod(NDExpr a, int axis, DType dtype = null, bool keepdims = false, NDExpr initial = null,
            NDExpr @where = null)
            => Prod(a, (NDAxis?)axis, dtype, keepdims, initial, @where);

        /// <summary>
        ///     <see cref="Prod(NDExpr, NDAxis?, DType, bool, NDExpr, NDExpr)"/> with the axes as an <c>int[]</c>:
        ///     what an <c>int[]</c> and a bare <c>null</c> bind, forwarding to the NDAxis form.
        /// </summary>
        /// <param name="axis">The axes as NumPy's tuple (an empty array reduces none), or null for every
        ///     axis.</param>
        /// <inheritdoc cref="Prod(NDExpr, NDAxis?, DType, bool, NDExpr, NDExpr)"/>
        public static NDExpr Prod(NDExpr a, int[] axis, DType dtype = null, bool keepdims = false, NDExpr initial = null,
            NDExpr @where = null)
            => Prod(a, (NDAxis?)axis, dtype, keepdims, initial, @where);

        /// <summary>
        ///     <c>np.min</c> of an expression, in its own dtype. A NaN anywhere is the answer; use
        ///     <see cref="NanMin(NDExpr, NDAxis?, bool, NDExpr, NDExpr)"/> to skip them.
        /// </summary>
        /// <param name="a">The expression to reduce. A plain array converts to one.</param>
        /// <param name="axis">The axis to reduce (negative counts from the end), a tuple of axes reduced together
        ///     (<c>(0, 2)</c>), or null for every axis. It is checked against the expression's rank when the
        ///     expression is evaluated.</param>
        /// <param name="keepdims">Keep the reduced axes with length 1, so the result broadcasts against the
        ///     expression.</param>
        /// <param name="initial">The value the minimum starts from (<c>np.min</c>'s <c>initial=</c>): a number, a
        ///     0-d array, or an expression of those; null for none. It is also the largest answer possible.</param>
        /// <param name="where">A bool array or expression that selects the elements to compare (<c>np.min</c>'s
        ///     <c>where=</c>), broadcast against <paramref name="a"/>; null for all of them. Not np.evaluate's own
        ///     <c>where:</c>, which masks the writes of an elementwise result. Needs an
        ///     <paramref name="initial"/>.</param>
        /// <returns>A reduction node, an expression for <c>np.evaluate</c> or <see cref="Compile()"/>, or a part of one
        ///     (<c>x / Sum(x)</c>); it computes nothing itself.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="a"/> is null.</exception>
        /// <remarks>
        ///     There is no minimum of nothing: an empty reduction, and a <paramref name="where"/> without an
        ///     <paramref name="initial"/>, is NumPy's <see cref="ValueError"/>. Evaluating it raises what
        ///     <c>np.min</c> raises: <see cref="AxisError"/> for an axis out of range, <see cref="ValueError"/> for a
        ///     repeated one.
        /// </remarks>
        public static NDExpr Min(NDExpr a, NDAxis? axis = null, bool keepdims = false, NDExpr initial = null,
            NDExpr @where = null)
            => new ReduceNode(NDExprReduceKind.Min, NotNull(a),
                new NDExprReduceArguments(axis, keepdims: keepdims, initial: initial, @where: @where));

        /// <summary>
        ///     <see cref="Min(NDExpr, NDAxis?, bool, NDExpr, NDExpr)"/> with the axis as one <c>int</c>: what a C#
        ///     integer binds, forwarding to the NDAxis form.
        /// </summary>
        /// <param name="axis">The axis; a negative value counts from the end.</param>
        /// <inheritdoc cref="Min(NDExpr, NDAxis?, bool, NDExpr, NDExpr)"/>
        public static NDExpr Min(NDExpr a, int axis, bool keepdims = false, NDExpr initial = null, NDExpr @where = null)
            => Min(a, (NDAxis?)axis, keepdims, initial, @where);

        /// <summary>
        ///     <see cref="Min(NDExpr, NDAxis?, bool, NDExpr, NDExpr)"/> with the axes as an <c>int[]</c>: what an
        ///     <c>int[]</c> and a bare <c>null</c> bind, forwarding to the NDAxis form.
        /// </summary>
        /// <param name="axis">The axes as NumPy's tuple (an empty array reduces none), or null for every
        ///     axis.</param>
        /// <inheritdoc cref="Min(NDExpr, NDAxis?, bool, NDExpr, NDExpr)"/>
        public static NDExpr Min(NDExpr a, int[] axis, bool keepdims = false, NDExpr initial = null, NDExpr @where = null)
            => Min(a, (NDAxis?)axis, keepdims, initial, @where);

        /// <summary>
        ///     <c>np.max</c> of an expression, in its own dtype. A NaN anywhere is the answer; use
        ///     <see cref="NanMax(NDExpr, NDAxis?, bool, NDExpr, NDExpr)"/> to skip them.
        /// </summary>
        /// <param name="a">The expression to reduce. A plain array converts to one.</param>
        /// <param name="axis">The axis to reduce (negative counts from the end), a tuple of axes reduced together
        ///     (<c>(0, 2)</c>), or null for every axis. It is checked against the expression's rank when the
        ///     expression is evaluated.</param>
        /// <param name="keepdims">Keep the reduced axes with length 1, so the result broadcasts against the
        ///     expression.</param>
        /// <param name="initial">The value the maximum starts from (<c>np.max</c>'s <c>initial=</c>): a number, a
        ///     0-d array, or an expression of those; null for none. It is also the smallest answer possible.</param>
        /// <param name="where">A bool array or expression that selects the elements to compare (<c>np.max</c>'s
        ///     <c>where=</c>), broadcast against <paramref name="a"/>; null for all of them. Not np.evaluate's own
        ///     <c>where:</c>, which masks the writes of an elementwise result. Needs an
        ///     <paramref name="initial"/>.</param>
        /// <returns>A reduction node, an expression for <c>np.evaluate</c> or <see cref="Compile()"/>, or a part of one
        ///     (<c>x / Sum(x)</c>); it computes nothing itself.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="a"/> is null.</exception>
        /// <remarks>
        ///     There is no maximum of nothing: an empty reduction, and a <paramref name="where"/> without an
        ///     <paramref name="initial"/>, is NumPy's <see cref="ValueError"/>. Evaluating it raises what
        ///     <c>np.max</c> raises: <see cref="AxisError"/> for an axis out of range, <see cref="ValueError"/> for a
        ///     repeated one.
        /// </remarks>
        public static NDExpr Max(NDExpr a, NDAxis? axis = null, bool keepdims = false, NDExpr initial = null,
            NDExpr @where = null)
            => new ReduceNode(NDExprReduceKind.Max, NotNull(a),
                new NDExprReduceArguments(axis, keepdims: keepdims, initial: initial, @where: @where));

        /// <summary>
        ///     <see cref="Max(NDExpr, NDAxis?, bool, NDExpr, NDExpr)"/> with the axis as one <c>int</c>: what a C#
        ///     integer binds, forwarding to the NDAxis form.
        /// </summary>
        /// <param name="axis">The axis; a negative value counts from the end.</param>
        /// <inheritdoc cref="Max(NDExpr, NDAxis?, bool, NDExpr, NDExpr)"/>
        public static NDExpr Max(NDExpr a, int axis, bool keepdims = false, NDExpr initial = null, NDExpr @where = null)
            => Max(a, (NDAxis?)axis, keepdims, initial, @where);

        /// <summary>
        ///     <see cref="Max(NDExpr, NDAxis?, bool, NDExpr, NDExpr)"/> with the axes as an <c>int[]</c>: what an
        ///     <c>int[]</c> and a bare <c>null</c> bind, forwarding to the NDAxis form.
        /// </summary>
        /// <param name="axis">The axes as NumPy's tuple (an empty array reduces none), or null for every
        ///     axis.</param>
        /// <inheritdoc cref="Max(NDExpr, NDAxis?, bool, NDExpr, NDExpr)"/>
        public static NDExpr Max(NDExpr a, int[] axis, bool keepdims = false, NDExpr initial = null, NDExpr @where = null)
            => Max(a, (NDAxis?)axis, keepdims, initial, @where);

        /// <summary>
        ///     <c>np.mean</c> of an expression: float64 for bool and integers, else the expression's dtype. <c>Mean(x
        ///     &gt; t)</c> is the fraction of the elements above <c>t</c>.
        /// </summary>
        /// <param name="a">The expression to reduce. A plain array converts to one.</param>
        /// <param name="axis">The axis to reduce (negative counts from the end), a tuple of axes reduced together
        ///     (<c>(0, 2)</c>), or null for every axis. It is checked against the expression's rank when the
        ///     expression is evaluated.</param>
        /// <param name="dtype">The dtype the elements are summed in, and the result's; null for NumPy's own:
        ///     float64 for bool and the integers, the expression's dtype otherwise.</param>
        /// <param name="keepdims">Keep the reduced axes with length 1, so the result broadcasts against the
        ///     expression.</param>
        /// <param name="where">A bool array or expression that selects the elements to average (<c>np.mean</c>'s
        ///     <c>where=</c>), broadcast against <paramref name="a"/>; null for all of them. Not np.evaluate's own
        ///     <c>where:</c>, which masks the writes of an elementwise result.</param>
        /// <returns>A reduction node, an expression for <c>np.evaluate</c> or <see cref="Compile()"/>, or a part of one
        ///     (<c>x / Sum(x)</c>); it computes nothing itself.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="a"/> is null.</exception>
        /// <remarks>
        ///     A NaN gives NaN (<see cref="NanMean(NDExpr, NDAxis?, DType, bool, NDExpr)"/> skips them), and so does
        ///     an empty mean. float32 elements are summed in float32: ask for <c>dtype: np.float64</c> over millions
        ///     of them. Evaluating it raises what <c>np.mean</c> raises: <see cref="AxisError"/> for an axis out of
        ///     range, <see cref="ValueError"/> for a repeated one.
        /// </remarks>
        public static NDExpr Mean(NDExpr a, NDAxis? axis = null, DType dtype = null, bool keepdims = false,
            NDExpr @where = null)
            => new ReduceNode(NDExprReduceKind.Mean, NotNull(a),
                new NDExprReduceArguments(axis, dtype: dtype, keepdims: keepdims, @where: @where));

        /// <summary>
        ///     <see cref="Mean(NDExpr, NDAxis?, DType, bool, NDExpr)"/> with the axis as one <c>int</c>: what a C#
        ///     integer binds, forwarding to the NDAxis form.
        /// </summary>
        /// <param name="axis">The axis; a negative value counts from the end.</param>
        /// <inheritdoc cref="Mean(NDExpr, NDAxis?, DType, bool, NDExpr)"/>
        public static NDExpr Mean(NDExpr a, int axis, DType dtype = null, bool keepdims = false, NDExpr @where = null)
            => Mean(a, (NDAxis?)axis, dtype, keepdims, @where);

        /// <summary>
        ///     <see cref="Mean(NDExpr, NDAxis?, DType, bool, NDExpr)"/> with the axes as an <c>int[]</c>: what an
        ///     <c>int[]</c> and a bare <c>null</c> bind, forwarding to the NDAxis form.
        /// </summary>
        /// <param name="axis">The axes as NumPy's tuple (an empty array reduces none), or null for every
        ///     axis.</param>
        /// <inheritdoc cref="Mean(NDExpr, NDAxis?, DType, bool, NDExpr)"/>
        public static NDExpr Mean(NDExpr a, int[] axis, DType dtype = null, bool keepdims = false, NDExpr @where = null)
            => Mean(a, (NDAxis?)axis, dtype, keepdims, @where);

        /// <summary>
        ///     <c>np.var</c> of an expression: the mean squared distance from the mean. The second argument is the
        ///     AXIS, as in NumPy: write <c>Var(x, ddof: 1)</c> for the sample variance.
        /// </summary>
        /// <param name="a">The expression to reduce. A plain array converts to one.</param>
        /// <param name="axis">The axis to reduce (negative counts from the end), a tuple of axes reduced together
        ///     (<c>(0, 2)</c>), or null for every axis. It is checked against the expression's rank when the
        ///     expression is evaluated.</param>
        /// <param name="dtype">The dtype the elements are summed in, and the result's; null for NumPy's own:
        ///     float64 for bool and the integers, the expression's dtype otherwise.</param>
        /// <param name="ddof">Delta degrees of freedom: the divisor is the element count minus this, so 1 gives
        ///     the sample variance instead of the population's.</param>
        /// <param name="keepdims">Keep the reduced axes with length 1, so the result broadcasts against the
        ///     expression.</param>
        /// <param name="where">A bool array or expression that selects the elements to include (<c>np.var</c>'s
        ///     <c>where=</c>), broadcast against <paramref name="a"/>; null for all of them. Not np.evaluate's own
        ///     <c>where:</c>, which masks the writes of an elementwise result.</param>
        /// <param name="mean">The mean over the same axes, shaped as <c>Mean(a, axis, keepdims: true)</c> gives
        ///     it, when it is known already; null to compute it.</param>
        /// <param name="correction">The array API's name for <paramref name="ddof"/>; null to use that one. Both
        ///     at once is NumPy's <see cref="ValueError"/>.</param>
        /// <returns>A reduction node, an expression for <c>np.evaluate</c> or <see cref="Compile()"/>, or a part of one
        ///     (<c>x / Sum(x)</c>); it computes nothing itself.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="a"/> is null.</exception>
        /// <remarks>
        ///     The variance needs the mean first, so the expression is evaluated once into a temporary, as NumPy's
        ///     statement does. Complex elements give a real float64 variance. A divisor of 0 or less gives infinity
        ///     or NaN. Evaluating it raises what <c>np.var</c> raises: <see cref="AxisError"/> for an axis out of
        ///     range, <see cref="ValueError"/> for a repeated one.
        /// </remarks>
        public static NDExpr Var(NDExpr a, NDAxis? axis = null, DType dtype = null, int ddof = 0, bool keepdims = false,
            NDExpr @where = null, NDExpr mean = null, int? correction = null)
            => new ReduceNode(NDExprReduceKind.Var, NotNull(a),
                new NDExprReduceArguments(axis, dtype: dtype, ddof: ddof, keepdims: keepdims, @where: @where, mean: mean, correction: correction));

        /// <summary>
        ///     <see cref="Var(NDExpr, NDAxis?, DType, int, bool, NDExpr, NDExpr, int?)"/> with the axis as one
        ///     <c>int</c>: what a C# integer binds, forwarding to the NDAxis form.
        /// </summary>
        /// <param name="axis">The axis; a negative value counts from the end.</param>
        /// <inheritdoc cref="Var(NDExpr, NDAxis?, DType, int, bool, NDExpr, NDExpr, int?)"/>
        public static NDExpr Var(NDExpr a, int axis, DType dtype = null, int ddof = 0, bool keepdims = false,
            NDExpr @where = null, NDExpr mean = null, int? correction = null)
            => Var(a, (NDAxis?)axis, dtype, ddof, keepdims, @where, mean, correction);

        /// <summary>
        ///     <see cref="Var(NDExpr, NDAxis?, DType, int, bool, NDExpr, NDExpr, int?)"/> with the axes as an
        ///     <c>int[]</c>: what an <c>int[]</c> and a bare <c>null</c> bind, forwarding to the NDAxis form.
        /// </summary>
        /// <param name="axis">The axes as NumPy's tuple (an empty array reduces none), or null for every
        ///     axis.</param>
        /// <inheritdoc cref="Var(NDExpr, NDAxis?, DType, int, bool, NDExpr, NDExpr, int?)"/>
        public static NDExpr Var(NDExpr a, int[] axis, DType dtype = null, int ddof = 0, bool keepdims = false,
            NDExpr @where = null, NDExpr mean = null, int? correction = null)
            => Var(a, (NDAxis?)axis, dtype, ddof, keepdims, @where, mean, correction);

        /// <summary>
        ///     <c>np.std</c> of an expression, the square root of its variance. The second argument is the AXIS, as
        ///     in NumPy: write <c>Std(x, ddof: 1)</c> for the sample standard deviation.
        /// </summary>
        /// <param name="a">The expression to reduce. A plain array converts to one.</param>
        /// <param name="axis">The axis to reduce (negative counts from the end), a tuple of axes reduced together
        ///     (<c>(0, 2)</c>), or null for every axis. It is checked against the expression's rank when the
        ///     expression is evaluated.</param>
        /// <param name="dtype">The dtype the elements are summed in, and the result's; null for NumPy's own:
        ///     float64 for bool and the integers, the expression's dtype otherwise.</param>
        /// <param name="ddof">Delta degrees of freedom: the divisor is the element count minus this, so 1 gives
        ///     the sample deviation instead of the population's.</param>
        /// <param name="keepdims">Keep the reduced axes with length 1, so the result broadcasts against the
        ///     expression.</param>
        /// <param name="where">A bool array or expression that selects the elements to include (<c>np.std</c>'s
        ///     <c>where=</c>), broadcast against <paramref name="a"/>; null for all of them. Not np.evaluate's own
        ///     <c>where:</c>, which masks the writes of an elementwise result.</param>
        /// <param name="mean">The mean over the same axes, shaped as <c>Mean(a, axis, keepdims: true)</c> gives
        ///     it, when it is known already; null to compute it.</param>
        /// <param name="correction">The array API's name for <paramref name="ddof"/>; null to use that one. Both
        ///     at once is NumPy's <see cref="ValueError"/>.</param>
        /// <returns>A reduction node, an expression for <c>np.evaluate</c> or <see cref="Compile()"/>, or a part of one
        ///     (<c>x / Sum(x)</c>); it computes nothing itself.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="a"/> is null.</exception>
        /// <remarks>
        ///     Everything else is <see cref="Var(NDExpr, NDAxis?, DType, int, bool, NDExpr, NDExpr, int?)"/>'s.
        ///     Evaluating it raises what <c>np.std</c> raises: <see cref="AxisError"/> for an axis out of range,
        ///     <see cref="ValueError"/> for a repeated one.
        /// </remarks>
        public static NDExpr Std(NDExpr a, NDAxis? axis = null, DType dtype = null, int ddof = 0, bool keepdims = false,
            NDExpr @where = null, NDExpr mean = null, int? correction = null)
            => new ReduceNode(NDExprReduceKind.Std, NotNull(a),
                new NDExprReduceArguments(axis, dtype: dtype, ddof: ddof, keepdims: keepdims, @where: @where, mean: mean, correction: correction));

        /// <summary>
        ///     <see cref="Std(NDExpr, NDAxis?, DType, int, bool, NDExpr, NDExpr, int?)"/> with the axis as one
        ///     <c>int</c>: what a C# integer binds, forwarding to the NDAxis form.
        /// </summary>
        /// <param name="axis">The axis; a negative value counts from the end.</param>
        /// <inheritdoc cref="Std(NDExpr, NDAxis?, DType, int, bool, NDExpr, NDExpr, int?)"/>
        public static NDExpr Std(NDExpr a, int axis, DType dtype = null, int ddof = 0, bool keepdims = false,
            NDExpr @where = null, NDExpr mean = null, int? correction = null)
            => Std(a, (NDAxis?)axis, dtype, ddof, keepdims, @where, mean, correction);

        /// <summary>
        ///     <see cref="Std(NDExpr, NDAxis?, DType, int, bool, NDExpr, NDExpr, int?)"/> with the axes as an
        ///     <c>int[]</c>: what an <c>int[]</c> and a bare <c>null</c> bind, forwarding to the NDAxis form.
        /// </summary>
        /// <param name="axis">The axes as NumPy's tuple (an empty array reduces none), or null for every
        ///     axis.</param>
        /// <inheritdoc cref="Std(NDExpr, NDAxis?, DType, int, bool, NDExpr, NDExpr, int?)"/>
        public static NDExpr Std(NDExpr a, int[] axis, DType dtype = null, int ddof = 0, bool keepdims = false,
            NDExpr @where = null, NDExpr mean = null, int? correction = null)
            => Std(a, (NDAxis?)axis, dtype, ddof, keepdims, @where, mean, correction);

        /// <summary>
        ///     <c>np.ptp</c> of an expression: its maximum minus its minimum, in its own dtype.
        /// </summary>
        /// <param name="a">The expression to reduce. A plain array converts to one.</param>
        /// <param name="axis">The axis to reduce (negative counts from the end), a tuple of axes reduced together
        ///     (<c>(0, 2)</c>), or null for every axis. It is checked against the expression's rank when the
        ///     expression is evaluated.</param>
        /// <param name="keepdims">Keep the reduced axes with length 1, so the result broadcasts against the
        ///     expression.</param>
        /// <returns>A reduction node, an expression for <c>np.evaluate</c> or <see cref="Compile()"/>, or a part of one
        ///     (<c>x / Sum(x)</c>); it computes nothing itself.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="a"/> is null.</exception>
        /// <remarks>
        ///     An integer range wider than the dtype WRAPS, as in NumPy: cast the expression first
        ///     (<see cref="Cast(NDExpr, DType)"/>). A NaN gives NaN, and an empty reduction is NumPy's
        ///     <see cref="ValueError"/>. Evaluating it raises what <c>np.ptp</c> raises: <see cref="AxisError"/> for
        ///     an axis out of range, <see cref="ValueError"/> for a repeated one.
        /// </remarks>
        public static NDExpr Ptp(NDExpr a, NDAxis? axis = null, bool keepdims = false)
            => new ReduceNode(NDExprReduceKind.Ptp, NotNull(a), new NDExprReduceArguments(axis, keepdims: keepdims));

        /// <summary>
        ///     <see cref="Ptp(NDExpr, NDAxis?, bool)"/> with the axis as one <c>int</c>: what a C# integer binds,
        ///     forwarding to the NDAxis form.
        /// </summary>
        /// <param name="axis">The axis; a negative value counts from the end.</param>
        /// <inheritdoc cref="Ptp(NDExpr, NDAxis?, bool)"/>
        public static NDExpr Ptp(NDExpr a, int axis, bool keepdims = false)
            => Ptp(a, (NDAxis?)axis, keepdims);

        /// <summary>
        ///     <see cref="Ptp(NDExpr, NDAxis?, bool)"/> with the axes as an <c>int[]</c>: what an <c>int[]</c> and a
        ///     bare <c>null</c> bind, forwarding to the NDAxis form.
        /// </summary>
        /// <param name="axis">The axes as NumPy's tuple (an empty array reduces none), or null for every
        ///     axis.</param>
        /// <inheritdoc cref="Ptp(NDExpr, NDAxis?, bool)"/>
        public static NDExpr Ptp(NDExpr a, int[] axis, bool keepdims = false)
            => Ptp(a, (NDAxis?)axis, keepdims);

        /// <summary>
        ///     <c>np.any</c> of an expression: whether some element is true, that is not zero. A NaN is true. False
        ///     for nothing.
        /// </summary>
        /// <param name="a">The expression to reduce. A plain array converts to one.</param>
        /// <param name="axis">The axis to reduce (negative counts from the end), a tuple of axes reduced together
        ///     (<c>(0, 2)</c>), or null for every axis. It is checked against the expression's rank when the
        ///     expression is evaluated.</param>
        /// <param name="keepdims">Keep the reduced axes with length 1, so the result broadcasts against the
        ///     expression.</param>
        /// <param name="where">A bool array or expression that selects the elements to test (<c>np.any</c>'s
        ///     <c>where=</c>), broadcast against <paramref name="a"/>; null for all of them. Not np.evaluate's own
        ///     <c>where:</c>, which masks the writes of an elementwise result.</param>
        /// <returns>A reduction node, an expression for <c>np.evaluate</c> or <see cref="Compile()"/>, or a part of one
        ///     (<c>x / Sum(x)</c>); it computes nothing itself.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="a"/> is null.</exception>
        /// <remarks>
        ///     The scan stops at the first true element of an answer, so a delegate in the expression may not see
        ///     every element. Evaluating it raises what <c>np.any</c> raises: <see cref="AxisError"/> for an axis out
        ///     of range, <see cref="ValueError"/> for a repeated one.
        /// </remarks>
        public static NDExpr Any(NDExpr a, NDAxis? axis = null, bool keepdims = false, NDExpr @where = null)
            => new ReduceNode(NDExprReduceKind.Any, ComparisonNode.TruthTest(NotNull(a)),
                new NDExprReduceArguments(axis, keepdims: keepdims, @where: @where));

        /// <summary>
        ///     <see cref="Any(NDExpr, NDAxis?, bool, NDExpr)"/> with the axis as one <c>int</c>: what a C# integer
        ///     binds, forwarding to the NDAxis form.
        /// </summary>
        /// <param name="axis">The axis; a negative value counts from the end.</param>
        /// <inheritdoc cref="Any(NDExpr, NDAxis?, bool, NDExpr)"/>
        public static NDExpr Any(NDExpr a, int axis, bool keepdims = false, NDExpr @where = null)
            => Any(a, (NDAxis?)axis, keepdims, @where);

        /// <summary>
        ///     <see cref="Any(NDExpr, NDAxis?, bool, NDExpr)"/> with the axes as an <c>int[]</c>: what an
        ///     <c>int[]</c> and a bare <c>null</c> bind, forwarding to the NDAxis form.
        /// </summary>
        /// <param name="axis">The axes as NumPy's tuple (an empty array reduces none), or null for every
        ///     axis.</param>
        /// <inheritdoc cref="Any(NDExpr, NDAxis?, bool, NDExpr)"/>
        public static NDExpr Any(NDExpr a, int[] axis, bool keepdims = false, NDExpr @where = null)
            => Any(a, (NDAxis?)axis, keepdims, @where);

        /// <summary>
        ///     <c>np.all</c> of an expression: whether every element is true, that is not zero. A NaN is true. True
        ///     for nothing.
        /// </summary>
        /// <param name="a">The expression to reduce. A plain array converts to one.</param>
        /// <param name="axis">The axis to reduce (negative counts from the end), a tuple of axes reduced together
        ///     (<c>(0, 2)</c>), or null for every axis. It is checked against the expression's rank when the
        ///     expression is evaluated.</param>
        /// <param name="keepdims">Keep the reduced axes with length 1, so the result broadcasts against the
        ///     expression.</param>
        /// <param name="where">A bool array or expression that selects the elements to test (<c>np.all</c>'s
        ///     <c>where=</c>), broadcast against <paramref name="a"/>; null for all of them. Not np.evaluate's own
        ///     <c>where:</c>, which masks the writes of an elementwise result.</param>
        /// <returns>A reduction node, an expression for <c>np.evaluate</c> or <see cref="Compile()"/>, or a part of one
        ///     (<c>x / Sum(x)</c>); it computes nothing itself.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="a"/> is null.</exception>
        /// <remarks>
        ///     The scan stops at the first false element of an answer, so a delegate in the expression may not see
        ///     every element. Evaluating it raises what <c>np.all</c> raises: <see cref="AxisError"/> for an axis out
        ///     of range, <see cref="ValueError"/> for a repeated one.
        /// </remarks>
        public static NDExpr All(NDExpr a, NDAxis? axis = null, bool keepdims = false, NDExpr @where = null)
            => new ReduceNode(NDExprReduceKind.All, ComparisonNode.TruthTest(NotNull(a)),
                new NDExprReduceArguments(axis, keepdims: keepdims, @where: @where));

        /// <summary>
        ///     <see cref="All(NDExpr, NDAxis?, bool, NDExpr)"/> with the axis as one <c>int</c>: what a C# integer
        ///     binds, forwarding to the NDAxis form.
        /// </summary>
        /// <param name="axis">The axis; a negative value counts from the end.</param>
        /// <inheritdoc cref="All(NDExpr, NDAxis?, bool, NDExpr)"/>
        public static NDExpr All(NDExpr a, int axis, bool keepdims = false, NDExpr @where = null)
            => All(a, (NDAxis?)axis, keepdims, @where);

        /// <summary>
        ///     <see cref="All(NDExpr, NDAxis?, bool, NDExpr)"/> with the axes as an <c>int[]</c>: what an
        ///     <c>int[]</c> and a bare <c>null</c> bind, forwarding to the NDAxis form.
        /// </summary>
        /// <param name="axis">The axes as NumPy's tuple (an empty array reduces none), or null for every
        ///     axis.</param>
        /// <inheritdoc cref="All(NDExpr, NDAxis?, bool, NDExpr)"/>
        public static NDExpr All(NDExpr a, int[] axis, bool keepdims = false, NDExpr @where = null)
            => All(a, (NDAxis?)axis, keepdims, @where);

        /// <summary>
        ///     <c>np.count_nonzero</c> of an expression, an int64: <c>CountNonzero(x &gt; t)</c> counts the elements
        ///     above <c>t</c>.
        /// </summary>
        /// <param name="a">The expression to reduce. A plain array converts to one.</param>
        /// <param name="axis">The axis to reduce (negative counts from the end), a tuple of axes reduced together
        ///     (<c>(0, 2)</c>), or null for every axis. It is checked against the expression's rank when the
        ///     expression is evaluated.</param>
        /// <param name="keepdims">Keep the reduced axes with length 1, so the result broadcasts against the
        ///     expression.</param>
        /// <returns>A reduction node, an expression for <c>np.evaluate</c> or <see cref="Compile()"/>, or a part of one
        ///     (<c>x / Sum(x)</c>); it computes nothing itself.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="a"/> is null.</exception>
        /// <remarks>
        ///     It is np.count_nonzero, not <c>np.sum(x != 0)</c>, which a <c>Sum</c> of the comparison spells; the
        ///     numbers are the same. Evaluating it raises what <c>np.count_nonzero</c> raises:
        ///     <see cref="AxisError"/> for an axis out of range, <see cref="ValueError"/> for a repeated one.
        /// </remarks>
        public static NDExpr CountNonzero(NDExpr a, NDAxis? axis = null, bool keepdims = false)
            => new ReduceNode(NDExprReduceKind.Sum, ComparisonNode.TruthTest(NotNull(a)),
                new NDExprReduceArguments(axis, keepdims: keepdims));

        /// <summary>
        ///     <see cref="CountNonzero(NDExpr, NDAxis?, bool)"/> with the axis as one <c>int</c>: what a C# integer
        ///     binds, forwarding to the NDAxis form.
        /// </summary>
        /// <param name="axis">The axis; a negative value counts from the end.</param>
        /// <inheritdoc cref="CountNonzero(NDExpr, NDAxis?, bool)"/>
        public static NDExpr CountNonzero(NDExpr a, int axis, bool keepdims = false)
            => CountNonzero(a, (NDAxis?)axis, keepdims);

        /// <summary>
        ///     <see cref="CountNonzero(NDExpr, NDAxis?, bool)"/> with the axes as an <c>int[]</c>: what an
        ///     <c>int[]</c> and a bare <c>null</c> bind, forwarding to the NDAxis form.
        /// </summary>
        /// <param name="axis">The axes as NumPy's tuple (an empty array reduces none), or null for every
        ///     axis.</param>
        /// <inheritdoc cref="CountNonzero(NDExpr, NDAxis?, bool)"/>
        public static NDExpr CountNonzero(NDExpr a, int[] axis, bool keepdims = false)
            => CountNonzero(a, (NDAxis?)axis, keepdims);

        /// <summary>
        ///     <c>np.nansum</c> of an expression: its sum with every NaN taken as 0, so an all-NaN sum is 0, not NaN.
        /// </summary>
        /// <param name="a">The expression to reduce. A plain array converts to one.</param>
        /// <param name="axis">The axis to reduce (negative counts from the end), a tuple of axes reduced together
        ///     (<c>(0, 2)</c>), or null for every axis. It is checked against the expression's rank when the
        ///     expression is evaluated.</param>
        /// <param name="dtype">The dtype the elements are converted to before they are added, and the result's;
        ///     null for NumPy's own: int64 / uint64 for bool and the integers, the expression's dtype otherwise. Ask
        ///     for a wider one when a sum of float32 loses digits or a product overflows.</param>
        /// <param name="keepdims">Keep the reduced axes with length 1, so the result broadcasts against the
        ///     expression.</param>
        /// <param name="initial">The value the sum starts from (<c>np.nansum</c>'s <c>initial=</c>): a number, a
        ///     0-d array, or an expression of those; null for 0.</param>
        /// <param name="where">A bool array or expression that selects the elements to add (<c>np.nansum</c>'s
        ///     <c>where=</c>), broadcast against <paramref name="a"/>; null for all of them. Not np.evaluate's own
        ///     <c>where:</c>, which masks the writes of an elementwise result.</param>
        /// <returns>A reduction node, an expression for <c>np.evaluate</c> or <see cref="Compile()"/>, or a part of one
        ///     (<c>x / Sum(x)</c>); it computes nothing itself.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="a"/> is null.</exception>
        /// <remarks>
        ///     Integers and bool hold no NaN: <c>np.sum</c>. Text too, whose NaN replacement NumPy skips. Evaluating
        ///     it raises what <c>np.nansum</c> raises: <see cref="AxisError"/> for an axis out of range,
        ///     <see cref="ValueError"/> for a repeated one.
        /// </remarks>
        public static NDExpr NanSum(NDExpr a, NDAxis? axis = null, DType dtype = null, bool keepdims = false,
            NDExpr initial = null, NDExpr @where = null)
            => new ReduceNode(NDExprReduceKind.Sum, Where(IsNaN(NotNull(a)), Const(0), a),
                new NDExprReduceArguments(axis, dtype: dtype, keepdims: keepdims, initial: initial, @where: @where), nanFamily: true);

        /// <summary>
        ///     <see cref="NanSum(NDExpr, NDAxis?, DType, bool, NDExpr, NDExpr)"/> with the axis as one <c>int</c>:
        ///     what a C# integer binds, forwarding to the NDAxis form.
        /// </summary>
        /// <param name="axis">The axis; a negative value counts from the end.</param>
        /// <inheritdoc cref="NanSum(NDExpr, NDAxis?, DType, bool, NDExpr, NDExpr)"/>
        public static NDExpr NanSum(NDExpr a, int axis, DType dtype = null, bool keepdims = false, NDExpr initial = null,
            NDExpr @where = null)
            => NanSum(a, (NDAxis?)axis, dtype, keepdims, initial, @where);

        /// <summary>
        ///     <see cref="NanSum(NDExpr, NDAxis?, DType, bool, NDExpr, NDExpr)"/> with the axes as an <c>int[]</c>:
        ///     what an <c>int[]</c> and a bare <c>null</c> bind, forwarding to the NDAxis form.
        /// </summary>
        /// <param name="axis">The axes as NumPy's tuple (an empty array reduces none), or null for every
        ///     axis.</param>
        /// <inheritdoc cref="NanSum(NDExpr, NDAxis?, DType, bool, NDExpr, NDExpr)"/>
        public static NDExpr NanSum(NDExpr a, int[] axis, DType dtype = null, bool keepdims = false, NDExpr initial = null,
            NDExpr @where = null)
            => NanSum(a, (NDAxis?)axis, dtype, keepdims, initial, @where);

        /// <summary>
        ///     <c>np.nanprod</c> of an expression: its product with every NaN taken as 1, so an all-NaN product is 1,
        ///     not NaN.
        /// </summary>
        /// <param name="a">The expression to reduce. A plain array converts to one.</param>
        /// <param name="axis">The axis to reduce (negative counts from the end), a tuple of axes reduced together
        ///     (<c>(0, 2)</c>), or null for every axis. It is checked against the expression's rank when the
        ///     expression is evaluated.</param>
        /// <param name="dtype">The dtype the elements are converted to before they are multiplied, and the
        ///     result's; null for NumPy's own: int64 / uint64 for bool and the integers, the expression's dtype
        ///     otherwise. Ask for a wider one when a sum of float32 loses digits or a product overflows.</param>
        /// <param name="keepdims">Keep the reduced axes with length 1, so the result broadcasts against the
        ///     expression.</param>
        /// <param name="initial">The value the product starts from (<c>np.nanprod</c>'s <c>initial=</c>): a
        ///     number, a 0-d array, or an expression of those; null for 1.</param>
        /// <param name="where">A bool array or expression that selects the elements to multiply
        ///     (<c>np.nanprod</c>'s <c>where=</c>), broadcast against <paramref name="a"/>; null for all of them. Not
        ///     np.evaluate's own <c>where:</c>, which masks the writes of an elementwise result.</param>
        /// <returns>A reduction node, an expression for <c>np.evaluate</c> or <see cref="Compile()"/>, or a part of one
        ///     (<c>x / Sum(x)</c>); it computes nothing itself.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="a"/> is null.</exception>
        /// <remarks>
        ///     Integers and bool hold no NaN: <c>np.prod</c>. Evaluating it raises what <c>np.nanprod</c> raises:
        ///     <see cref="AxisError"/> for an axis out of range, <see cref="ValueError"/> for a repeated one.
        /// </remarks>
        public static NDExpr NanProd(NDExpr a, NDAxis? axis = null, DType dtype = null, bool keepdims = false,
            NDExpr initial = null, NDExpr @where = null)
            => new ReduceNode(NDExprReduceKind.Prod, Where(IsNaN(NotNull(a)), Const(1), a),
                new NDExprReduceArguments(axis, dtype: dtype, keepdims: keepdims, initial: initial, @where: @where), nanFamily: true);

        /// <summary>
        ///     <see cref="NanProd(NDExpr, NDAxis?, DType, bool, NDExpr, NDExpr)"/> with the axis as one <c>int</c>:
        ///     what a C# integer binds, forwarding to the NDAxis form.
        /// </summary>
        /// <param name="axis">The axis; a negative value counts from the end.</param>
        /// <inheritdoc cref="NanProd(NDExpr, NDAxis?, DType, bool, NDExpr, NDExpr)"/>
        public static NDExpr NanProd(NDExpr a, int axis, DType dtype = null, bool keepdims = false, NDExpr initial = null,
            NDExpr @where = null)
            => NanProd(a, (NDAxis?)axis, dtype, keepdims, initial, @where);

        /// <summary>
        ///     <see cref="NanProd(NDExpr, NDAxis?, DType, bool, NDExpr, NDExpr)"/> with the axes as an <c>int[]</c>:
        ///     what an <c>int[]</c> and a bare <c>null</c> bind, forwarding to the NDAxis form.
        /// </summary>
        /// <param name="axis">The axes as NumPy's tuple (an empty array reduces none), or null for every
        ///     axis.</param>
        /// <inheritdoc cref="NanProd(NDExpr, NDAxis?, DType, bool, NDExpr, NDExpr)"/>
        public static NDExpr NanProd(NDExpr a, int[] axis, DType dtype = null, bool keepdims = false, NDExpr initial = null,
            NDExpr @where = null)
            => NanProd(a, (NDAxis?)axis, dtype, keepdims, initial, @where);

        /// <summary>
        ///     <c>np.nanmean</c> of an expression: the mean of its elements that are not NaN; NaN where there is
        ///     none.
        /// </summary>
        /// <param name="a">The expression to reduce. A plain array converts to one.</param>
        /// <param name="axis">The axis to reduce (negative counts from the end), a tuple of axes reduced together
        ///     (<c>(0, 2)</c>), or null for every axis. It is checked against the expression's rank when the
        ///     expression is evaluated.</param>
        /// <param name="dtype">The dtype the elements are summed in, and the result's; null for NumPy's own:
        ///     float64 for bool and the integers, the expression's dtype otherwise.</param>
        /// <param name="keepdims">Keep the reduced axes with length 1, so the result broadcasts against the
        ///     expression.</param>
        /// <param name="where">A bool array or expression that selects the elements to average
        ///     (<c>np.nanmean</c>'s <c>where=</c>), broadcast against <paramref name="a"/>; null for all of them. Not
        ///     np.evaluate's own <c>where:</c>, which masks the writes of an elementwise result.</param>
        /// <returns>A reduction node, an expression for <c>np.evaluate</c> or <see cref="Compile()"/>, or a part of one
        ///     (<c>x / Sum(x)</c>); it computes nothing itself.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="a"/> is null.</exception>
        /// <remarks>
        ///     The count and the sum both read the elements, so a float expression is evaluated once into a
        ///     temporary, as NumPy's statement does. Integers and bool hold no NaN: <c>np.mean</c>. Evaluating it
        ///     raises what <c>np.nanmean</c> raises: <see cref="AxisError"/> for an axis out of range,
        ///     <see cref="ValueError"/> for a repeated one.
        /// </remarks>
        public static NDExpr NanMean(NDExpr a, NDAxis? axis = null, DType dtype = null, bool keepdims = false,
            NDExpr @where = null)
            => new ReduceNode(NDExprReduceKind.NanMean, NotNull(a),
                new NDExprReduceArguments(axis, dtype: dtype, keepdims: keepdims, @where: @where));

        /// <summary>
        ///     <see cref="NanMean(NDExpr, NDAxis?, DType, bool, NDExpr)"/> with the axis as one <c>int</c>: what a C#
        ///     integer binds, forwarding to the NDAxis form.
        /// </summary>
        /// <param name="axis">The axis; a negative value counts from the end.</param>
        /// <inheritdoc cref="NanMean(NDExpr, NDAxis?, DType, bool, NDExpr)"/>
        public static NDExpr NanMean(NDExpr a, int axis, DType dtype = null, bool keepdims = false, NDExpr @where = null)
            => NanMean(a, (NDAxis?)axis, dtype, keepdims, @where);

        /// <summary>
        ///     <see cref="NanMean(NDExpr, NDAxis?, DType, bool, NDExpr)"/> with the axes as an <c>int[]</c>: what an
        ///     <c>int[]</c> and a bare <c>null</c> bind, forwarding to the NDAxis form.
        /// </summary>
        /// <param name="axis">The axes as NumPy's tuple (an empty array reduces none), or null for every
        ///     axis.</param>
        /// <inheritdoc cref="NanMean(NDExpr, NDAxis?, DType, bool, NDExpr)"/>
        public static NDExpr NanMean(NDExpr a, int[] axis, DType dtype = null, bool keepdims = false, NDExpr @where = null)
            => NanMean(a, (NDAxis?)axis, dtype, keepdims, @where);

        /// <summary>
        ///     <c>np.nanmin</c> of an expression: its smallest element that is not NaN; NaN where there is none.
        /// </summary>
        /// <param name="a">The expression to reduce. A plain array converts to one.</param>
        /// <param name="axis">The axis to reduce (negative counts from the end), a tuple of axes reduced together
        ///     (<c>(0, 2)</c>), or null for every axis. It is checked against the expression's rank when the
        ///     expression is evaluated.</param>
        /// <param name="keepdims">Keep the reduced axes with length 1, so the result broadcasts against the
        ///     expression.</param>
        /// <param name="initial">The value the minimum starts from (<c>np.nanmin</c>'s <c>initial=</c>): a
        ///     number, a 0-d array, or an expression of those; null for none. It is also the largest answer
        ///     possible.</param>
        /// <param name="where">A bool array or expression that selects the elements to compare
        ///     (<c>np.nanmin</c>'s <c>where=</c>), broadcast against <paramref name="a"/>; null for all of them. Not
        ///     np.evaluate's own <c>where:</c>, which masks the writes of an elementwise result. Needs an
        ///     <paramref name="initial"/>.</param>
        /// <returns>A reduction node, an expression for <c>np.evaluate</c> or <see cref="Compile()"/>, or a part of one
        ///     (<c>x / Sum(x)</c>); it computes nothing itself.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="a"/> is null.</exception>
        /// <remarks>
        ///     NumPy's <c>fmin.reduce</c>. An empty reduction is its <see cref="ValueError"/>. Evaluating it raises
        ///     what <c>np.nanmin</c> raises: <see cref="AxisError"/> for an axis out of range,
        ///     <see cref="ValueError"/> for a repeated one.
        /// </remarks>
        public static NDExpr NanMin(NDExpr a, NDAxis? axis = null, bool keepdims = false, NDExpr initial = null,
            NDExpr @where = null)
            => new ReduceNode(NDExprReduceKind.NanMin, NotNull(a),
                new NDExprReduceArguments(axis, keepdims: keepdims, initial: initial, @where: @where));

        /// <summary>
        ///     <see cref="NanMin(NDExpr, NDAxis?, bool, NDExpr, NDExpr)"/> with the axis as one <c>int</c>: what a C#
        ///     integer binds, forwarding to the NDAxis form.
        /// </summary>
        /// <param name="axis">The axis; a negative value counts from the end.</param>
        /// <inheritdoc cref="NanMin(NDExpr, NDAxis?, bool, NDExpr, NDExpr)"/>
        public static NDExpr NanMin(NDExpr a, int axis, bool keepdims = false, NDExpr initial = null, NDExpr @where = null)
            => NanMin(a, (NDAxis?)axis, keepdims, initial, @where);

        /// <summary>
        ///     <see cref="NanMin(NDExpr, NDAxis?, bool, NDExpr, NDExpr)"/> with the axes as an <c>int[]</c>: what an
        ///     <c>int[]</c> and a bare <c>null</c> bind, forwarding to the NDAxis form.
        /// </summary>
        /// <param name="axis">The axes as NumPy's tuple (an empty array reduces none), or null for every
        ///     axis.</param>
        /// <inheritdoc cref="NanMin(NDExpr, NDAxis?, bool, NDExpr, NDExpr)"/>
        public static NDExpr NanMin(NDExpr a, int[] axis, bool keepdims = false, NDExpr initial = null, NDExpr @where = null)
            => NanMin(a, (NDAxis?)axis, keepdims, initial, @where);

        /// <summary>
        ///     <c>np.nanmax</c> of an expression: its largest element that is not NaN; NaN where there is none.
        /// </summary>
        /// <param name="a">The expression to reduce. A plain array converts to one.</param>
        /// <param name="axis">The axis to reduce (negative counts from the end), a tuple of axes reduced together
        ///     (<c>(0, 2)</c>), or null for every axis. It is checked against the expression's rank when the
        ///     expression is evaluated.</param>
        /// <param name="keepdims">Keep the reduced axes with length 1, so the result broadcasts against the
        ///     expression.</param>
        /// <param name="initial">The value the maximum starts from (<c>np.nanmax</c>'s <c>initial=</c>): a
        ///     number, a 0-d array, or an expression of those; null for none. It is also the smallest answer
        ///     possible.</param>
        /// <param name="where">A bool array or expression that selects the elements to compare
        ///     (<c>np.nanmax</c>'s <c>where=</c>), broadcast against <paramref name="a"/>; null for all of them. Not
        ///     np.evaluate's own <c>where:</c>, which masks the writes of an elementwise result. Needs an
        ///     <paramref name="initial"/>.</param>
        /// <returns>A reduction node, an expression for <c>np.evaluate</c> or <see cref="Compile()"/>, or a part of one
        ///     (<c>x / Sum(x)</c>); it computes nothing itself.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="a"/> is null.</exception>
        /// <remarks>
        ///     NumPy's <c>fmax.reduce</c>. An empty reduction is its <see cref="ValueError"/>. Evaluating it raises
        ///     what <c>np.nanmax</c> raises: <see cref="AxisError"/> for an axis out of range,
        ///     <see cref="ValueError"/> for a repeated one.
        /// </remarks>
        public static NDExpr NanMax(NDExpr a, NDAxis? axis = null, bool keepdims = false, NDExpr initial = null,
            NDExpr @where = null)
            => new ReduceNode(NDExprReduceKind.NanMax, NotNull(a),
                new NDExprReduceArguments(axis, keepdims: keepdims, initial: initial, @where: @where));

        /// <summary>
        ///     <see cref="NanMax(NDExpr, NDAxis?, bool, NDExpr, NDExpr)"/> with the axis as one <c>int</c>: what a C#
        ///     integer binds, forwarding to the NDAxis form.
        /// </summary>
        /// <param name="axis">The axis; a negative value counts from the end.</param>
        /// <inheritdoc cref="NanMax(NDExpr, NDAxis?, bool, NDExpr, NDExpr)"/>
        public static NDExpr NanMax(NDExpr a, int axis, bool keepdims = false, NDExpr initial = null, NDExpr @where = null)
            => NanMax(a, (NDAxis?)axis, keepdims, initial, @where);

        /// <summary>
        ///     <see cref="NanMax(NDExpr, NDAxis?, bool, NDExpr, NDExpr)"/> with the axes as an <c>int[]</c>: what an
        ///     <c>int[]</c> and a bare <c>null</c> bind, forwarding to the NDAxis form.
        /// </summary>
        /// <param name="axis">The axes as NumPy's tuple (an empty array reduces none), or null for every
        ///     axis.</param>
        /// <inheritdoc cref="NanMax(NDExpr, NDAxis?, bool, NDExpr, NDExpr)"/>
        public static NDExpr NanMax(NDExpr a, int[] axis, bool keepdims = false, NDExpr initial = null, NDExpr @where = null)
            => NanMax(a, (NDAxis?)axis, keepdims, initial, @where);

        /// <summary>
        ///     <c>np.argmax</c> of an expression: the int64 index of its largest element, along an axis or into the
        ///     flattened expression.
        /// </summary>
        /// <param name="a">The expression to reduce. A plain array converts to one.</param>
        /// <param name="axis">The axis to reduce (negative counts from the end), or null for the index into the
        ///     flattened expression. NumPy takes ONE axis here: a tuple is its TypeError when the expression is
        ///     evaluated.</param>
        /// <param name="keepdims">Keep the reduced axes with length 1, so the result broadcasts against the
        ///     expression.</param>
        /// <returns>A reduction node, an expression for <c>np.evaluate</c> or <see cref="Compile()"/>, or a part of one
        ///     (<c>x / Sum(x)</c>); it computes nothing itself.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="a"/> is null.</exception>
        /// <remarks>
        ///     The first of equal elements wins, and the first NaN wins over every number, in the expression's
        ///     logical order whatever its memory layout. An empty reduction is NumPy's <see cref="ValueError"/>.
        ///     Evaluating it raises what <c>np.argmax</c> raises: <see cref="AxisError"/> for an axis out of range,
        ///     <see cref="TypeError"/> for a tuple of axes.
        /// </remarks>
        public static NDExpr ArgMax(NDExpr a, NDAxis? axis = null, bool keepdims = false)
            => new ReduceNode(NDExprReduceKind.ArgMax, NotNull(a), new NDExprReduceArguments(axis, keepdims: keepdims));

        /// <summary>
        ///     <see cref="ArgMax(NDExpr, NDAxis?, bool)"/> with the axis as an <c>int?</c>: what a C# integer, an
        ///     <c>int?</c> and a bare <c>null</c> bind (NumPy's axis here is one integer or None), forwarding to the
        ///     NDAxis form.
        /// </summary>
        /// <param name="axis">The axis (negative counts from the end), or null for the flattened expression.</param>
        /// <inheritdoc cref="ArgMax(NDExpr, NDAxis?, bool)"/>
        public static NDExpr ArgMax(NDExpr a, int? axis, bool keepdims = false) => ArgMax(a, NDAxis.FromNullable(axis), keepdims);

        /// <summary>
        ///     <c>np.argmin</c> of an expression: the int64 index of its smallest element, along an axis or into the
        ///     flattened expression.
        /// </summary>
        /// <param name="a">The expression to reduce. A plain array converts to one.</param>
        /// <param name="axis">The axis to reduce (negative counts from the end), or null for the index into the
        ///     flattened expression. NumPy takes ONE axis here: a tuple is its TypeError when the expression is
        ///     evaluated.</param>
        /// <param name="keepdims">Keep the reduced axes with length 1, so the result broadcasts against the
        ///     expression.</param>
        /// <returns>A reduction node, an expression for <c>np.evaluate</c> or <see cref="Compile()"/>, or a part of one
        ///     (<c>x / Sum(x)</c>); it computes nothing itself.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="a"/> is null.</exception>
        /// <remarks>
        ///     The first of equal elements wins, and the first NaN wins over every number, in the expression's
        ///     logical order whatever its memory layout. An empty reduction is NumPy's <see cref="ValueError"/>.
        ///     Evaluating it raises what <c>np.argmin</c> raises: <see cref="AxisError"/> for an axis out of range,
        ///     <see cref="TypeError"/> for a tuple of axes.
        /// </remarks>
        public static NDExpr ArgMin(NDExpr a, NDAxis? axis = null, bool keepdims = false)
            => new ReduceNode(NDExprReduceKind.ArgMin, NotNull(a), new NDExprReduceArguments(axis, keepdims: keepdims));

        /// <summary>
        ///     <see cref="ArgMin(NDExpr, NDAxis?, bool)"/> with the axis as an <c>int?</c>: what a C# integer, an
        ///     <c>int?</c> and a bare <c>null</c> bind (NumPy's axis here is one integer or None), forwarding to the
        ///     NDAxis form.
        /// </summary>
        /// <param name="axis">The axis (negative counts from the end), or null for the flattened expression.</param>
        /// <inheritdoc cref="ArgMin(NDExpr, NDAxis?, bool)"/>
        public static NDExpr ArgMin(NDExpr a, int? axis, bool keepdims = false) => ArgMin(a, NDAxis.FromNullable(axis), keepdims);

        /// <summary>
        ///     <c>np.average</c> of an expression: its mean, or with <paramref name="weights"/> the weighted mean
        ///     <c>sum(a * weights) / sum(weights)</c> without the array of products. Second comes the AXIS, as in
        ///     NumPy: write <c>Average(x, weights: w)</c>.
        /// </summary>
        /// <param name="a">The values to average.</param>
        /// <param name="axis">The axis to reduce (negative counts from the end), a tuple of axes reduced together
        ///     (<c>(0, 2)</c>), or null for every axis. It is checked against the expression's rank when the
        ///     expression is evaluated. Needed when the weights do not have the values' shape.</param>
        /// <param name="weights">The weights: of the values' shape, or ONE-dimensional with the axis's length,
        ///     and then they stand along the axis (one weight per row for <c>axis: 0</c>). They never broadcast: any
        ///     other shape is NumPy's error. Null for a plain mean.</param>
        /// <param name="keepdims">Keep the reduced axes with length 1, so the result broadcasts against the
        ///     expression.</param>
        /// <returns>A reduction node, an expression for <c>np.evaluate</c> or <see cref="Compile()"/>, or a part of one
        ///     (<c>x / Sum(x)</c>); it computes nothing itself.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="a"/> is null.</exception>
        /// <remarks>
        ///     <para>The dtype is NumPy's, keyed on the VALUES: <c>result_type(a, weights, float64)</c> for bool and integers, else
        ///     <c>result_type(a, weights)</c>. The products and both sums run in it, so an integer average never wraps. A NaN on
        ///     either side gives NaN.</para>
        ///     <para>Evaluating it raises <see cref="TypeError"/> for weights of another shape without an axis, <see cref="ValueError"/>
        ///     for weights that do not fit the axis, <see cref="ZeroDivisionError"/> when they sum to zero (an empty average
        ///     included), and <see cref="AxisError"/> for an axis out of the values' rank. np.average's <c>returned=</c> asks for a
        ///     second result, which an expression does not have.</para>
        /// </remarks>
        public static NDExpr Average(NDExpr a, NDAxis? axis = null, NDExpr weights = null, bool keepdims = false)
            => weights is null ? new ReduceNode(NDExprReduceKind.Mean, NotNull(a), new NDExprReduceArguments(axis, keepdims: keepdims, isAverage: true))
                : new WeightedAverageNode(a, weights, axis, keepdims);

        /// <summary>
        ///     <see cref="Average(NDExpr, NDAxis?, NDExpr, bool)"/> with the axis as one <c>int</c>: what a C#
        ///     integer binds, forwarding to the NDAxis form.
        /// </summary>
        /// <param name="axis">The axis; a negative value counts from the end.</param>
        /// <inheritdoc cref="Average(NDExpr, NDAxis?, NDExpr, bool)"/>
        public static NDExpr Average(NDExpr a, int axis, NDExpr weights = null, bool keepdims = false)
            => Average(a, (NDAxis?)axis, weights, keepdims);

        /// <summary>
        ///     <see cref="Average(NDExpr, NDAxis?, NDExpr, bool)"/> with the axes as an <c>int[]</c>: what an
        ///     <c>int[]</c> and a bare <c>null</c> bind, forwarding to the NDAxis form.
        /// </summary>
        /// <param name="axis">The axes as NumPy's tuple, or null for every axis.</param>
        /// <inheritdoc cref="Average(NDExpr, NDAxis?, NDExpr, bool)"/>
        public static NDExpr Average(NDExpr a, int[] axis, NDExpr weights = null, bool keepdims = false)
            => Average(a, (NDAxis?)axis, weights, keepdims);

        /// <summary>
        ///     <c>np.nanvar</c> of an expression: the variance of its elements that are not NaN. Its rows may miss different elements;
        ///     each is divided by the number it has.
        /// </summary>
        /// <param name="a">The expression to reduce. A plain array converts to one.</param>
        /// <param name="axis">The axis to reduce (negative counts from the end), a tuple of axes reduced together (<c>(0, 2)</c>), or null
        ///     for every axis.</param>
        /// <param name="dtype">The dtype the elements are summed in, and the result's, a float one; null for NumPy's own: float64 for bool
        ///     and the integers, the expression's dtype otherwise.</param>
        /// <param name="ddof">Delta degrees of freedom: the divisor is the number of elements that are not NaN minus this.</param>
        /// <param name="keepdims">Keep the reduced axes with length 1, so the result broadcasts against the expression.</param>
        /// <param name="where">A bool array or expression that selects the elements to include, broadcast against <paramref name="a"/>;
        ///     null for all of them.</param>
        /// <param name="mean">The mean over the same axes, shaped as <c>NanMean(a, axis, keepdims: true)</c> gives it, when it is known
        ///     already; null to compute it.</param>
        /// <param name="correction">The array API's name for <paramref name="ddof"/>; null to use that one. Both at once is NumPy's
        ///     <see cref="ValueError"/>.</param>
        /// <returns>A reduction node, an expression for <c>np.evaluate</c> or <see cref="Compile()"/>, or a part of one; it computes nothing
        ///     itself.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="a"/> is null.</exception>
        /// <remarks>The expression is evaluated once into a temporary, as NumPy's statement does. A row without enough elements gives
        ///     NaN. Evaluating it raises what <c>np.nanvar</c> raises.</remarks>
        public static NDExpr NanVar(NDExpr a, NDAxis? axis = null, DType dtype = null, int ddof = 0, bool keepdims = false,
            NDExpr @where = null, NDExpr mean = null, int? correction = null)
            => new ReduceNode(NDExprReduceKind.NanVar, NotNull(a),
                new NDExprReduceArguments(axis, dtype: dtype, ddof: ddof, keepdims: keepdims, @where: @where, mean: mean, correction: correction));

        /// <summary><see cref="NanVar(NDExpr, NDAxis?, DType, int, bool, NDExpr, NDExpr, int?)"/> with the axis as one <c>int</c>: what a C#
        ///     integer binds, forwarding to the NDAxis form.</summary>
        /// <param name="axis">The axis; a negative value counts from the end.</param>
        /// <inheritdoc cref="NanVar(NDExpr, NDAxis?, DType, int, bool, NDExpr, NDExpr, int?)"/>
        public static NDExpr NanVar(NDExpr a, int axis, DType dtype = null, int ddof = 0, bool keepdims = false,
            NDExpr @where = null, NDExpr mean = null, int? correction = null)
            => NanVar(a, (NDAxis?)axis, dtype, ddof, keepdims, @where, mean, correction);

        /// <summary><see cref="NanVar(NDExpr, NDAxis?, DType, int, bool, NDExpr, NDExpr, int?)"/> with the axes as an <c>int[]</c>: what an
        ///     <c>int[]</c> and a bare <c>null</c> bind, forwarding to the NDAxis form.</summary>
        /// <param name="axis">The axes as NumPy's tuple (an empty array reduces none), or null for every axis.</param>
        /// <inheritdoc cref="NanVar(NDExpr, NDAxis?, DType, int, bool, NDExpr, NDExpr, int?)"/>
        public static NDExpr NanVar(NDExpr a, int[] axis, DType dtype = null, int ddof = 0, bool keepdims = false,
            NDExpr @where = null, NDExpr mean = null, int? correction = null)
            => NanVar(a, (NDAxis?)axis, dtype, ddof, keepdims, @where, mean, correction);

        /// <summary><c>np.nanstd</c> of an expression: the square root of its
        ///     <see cref="NanVar(NDExpr, NDAxis?, DType, int, bool, NDExpr, NDExpr, int?)"/>.</summary>
        /// <param name="a">The expression to reduce. A plain array converts to one.</param>
        /// <param name="axis">The axis to reduce (negative counts from the end), a tuple of axes reduced together, or null for every
        ///     axis.</param>
        /// <param name="dtype">The dtype the elements are summed in, and the result's, a float one; null for NumPy's own.</param>
        /// <param name="ddof">Delta degrees of freedom: the divisor is the number of elements that are not NaN minus this.</param>
        /// <param name="keepdims">Keep the reduced axes with length 1, so the result broadcasts against the expression.</param>
        /// <param name="where">A bool array or expression that selects the elements to include; null for all of them.</param>
        /// <param name="mean">The mean over the same axes, shaped as <c>NanMean(a, axis, keepdims: true)</c> gives it; null to compute
        ///     it.</param>
        /// <param name="correction">The array API's name for <paramref name="ddof"/>; null to use that one.</param>
        /// <returns>A reduction node, an expression for <c>np.evaluate</c> or <see cref="Compile()"/>, or a part of one; it computes nothing
        ///     itself.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="a"/> is null.</exception>
        public static NDExpr NanStd(NDExpr a, NDAxis? axis = null, DType dtype = null, int ddof = 0, bool keepdims = false,
            NDExpr @where = null, NDExpr mean = null, int? correction = null)
            => new ReduceNode(NDExprReduceKind.NanStd, NotNull(a),
                new NDExprReduceArguments(axis, dtype: dtype, ddof: ddof, keepdims: keepdims, @where: @where, mean: mean, correction: correction));

        /// <summary><see cref="NanStd(NDExpr, NDAxis?, DType, int, bool, NDExpr, NDExpr, int?)"/> with the axis as one <c>int</c>: what a C#
        ///     integer binds, forwarding to the NDAxis form.</summary>
        /// <param name="axis">The axis; a negative value counts from the end.</param>
        /// <inheritdoc cref="NanStd(NDExpr, NDAxis?, DType, int, bool, NDExpr, NDExpr, int?)"/>
        public static NDExpr NanStd(NDExpr a, int axis, DType dtype = null, int ddof = 0, bool keepdims = false,
            NDExpr @where = null, NDExpr mean = null, int? correction = null)
            => NanStd(a, (NDAxis?)axis, dtype, ddof, keepdims, @where, mean, correction);

        /// <summary><see cref="NanStd(NDExpr, NDAxis?, DType, int, bool, NDExpr, NDExpr, int?)"/> with the axes as an <c>int[]</c>: what an
        ///     <c>int[]</c> and a bare <c>null</c> bind, forwarding to the NDAxis form.</summary>
        /// <param name="axis">The axes as NumPy's tuple (an empty array reduces none), or null for every axis.</param>
        /// <inheritdoc cref="NanStd(NDExpr, NDAxis?, DType, int, bool, NDExpr, NDExpr, int?)"/>
        public static NDExpr NanStd(NDExpr a, int[] axis, DType dtype = null, int ddof = 0, bool keepdims = false,
            NDExpr @where = null, NDExpr mean = null, int? correction = null)
            => NanStd(a, (NDAxis?)axis, dtype, ddof, keepdims, @where, mean, correction);

        /// <summary><c>np.nanargmax</c> of an expression: where its largest element is, of those that are not NaN. A row of nothing but NaN
        ///     raises, where <see cref="ArgMax(NDExpr, NDAxis?, bool)"/> gives the first NaN.</summary>
        /// <param name="a">The expression to reduce. A plain array converts to one.</param>
        /// <param name="axis">The axis (negative counts from the end), or null to count all elements in row-major order. One integer: a
        ///     tuple is NumPy's <see cref="TypeError"/>.</param>
        /// <param name="keepdims">Keep the reduced axis with length 1.</param>
        /// <returns>A reduction node, an expression for <c>np.evaluate</c> or <see cref="Compile()"/>, or a part of one, int64; it computes
        ///     nothing itself.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="a"/> is null.</exception>
        public static NDExpr NanArgMax(NDExpr a, NDAxis? axis = null, bool keepdims = false)
            => new ReduceNode(NDExprReduceKind.NanArgMax, NotNull(a), new NDExprReduceArguments(axis, keepdims: keepdims));

        /// <summary><see cref="NanArgMax(NDExpr, NDAxis?, bool)"/> with the axis as an <c>int?</c>: what a C# integer and a bare <c>null</c>
        ///     bind, forwarding to the NDAxis form.</summary>
        /// <param name="axis">The axis, or null for all elements.</param>
        /// <inheritdoc cref="NanArgMax(NDExpr, NDAxis?, bool)"/>
        public static NDExpr NanArgMax(NDExpr a, int? axis, bool keepdims = false) => NanArgMax(a, NDAxis.FromNullable(axis), keepdims);

        /// <summary><c>np.nanargmin</c> of an expression: where its smallest element is, of those that are not NaN (the
        ///     <see cref="NanArgMax(NDExpr, NDAxis?, bool)"/> twin).</summary>
        /// <param name="a">The expression to reduce. A plain array converts to one.</param>
        /// <param name="axis">The axis (negative counts from the end), or null to count all elements in row-major order.</param>
        /// <param name="keepdims">Keep the reduced axis with length 1.</param>
        /// <returns>A reduction node, an expression for <c>np.evaluate</c> or <see cref="Compile()"/>, or a part of one, int64; it computes
        ///     nothing itself.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="a"/> is null.</exception>
        public static NDExpr NanArgMin(NDExpr a, NDAxis? axis = null, bool keepdims = false)
            => new ReduceNode(NDExprReduceKind.NanArgMin, NotNull(a), new NDExprReduceArguments(axis, keepdims: keepdims));

        /// <summary><see cref="NanArgMin(NDExpr, NDAxis?, bool)"/> with the axis as an <c>int?</c>: what a C# integer and a bare <c>null</c>
        ///     bind, forwarding to the NDAxis form.</summary>
        /// <param name="axis">The axis, or null for all elements.</param>
        /// <inheritdoc cref="NanArgMin(NDExpr, NDAxis?, bool)"/>
        public static NDExpr NanArgMin(NDExpr a, int? axis, bool keepdims = false) => NanArgMin(a, NDAxis.FromNullable(axis), keepdims);

        /// <summary>The check every factory makes before it builds its rewrite around the expression, so that a null names the
        ///     caller's parameter and not a node's.</summary>
        /// <param name="a">The caller's expression.</param>
        /// <returns><paramref name="a"/>.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="a"/> is null.</exception>
        private static NDExpr NotNull(NDExpr a) => a ?? throw new ArgumentNullException(nameof(a));

        /// <summary>Types an expression that is a statement of its own (a reduction's mask or start value): a literal at its
        ///     root has its own dtype, since nothing beside it could give it another.</summary>
        /// <param name="tree">The expression, or null (nothing to type).</param>
        /// <param name="inputTypes">The program's input dtypes.</param>
        /// <param name="nodeTypes">Receives every node's dtype.</param>
        internal static void InferStatementType(NDExpr tree, NPTypeCode[] inputTypes, Dictionary<NDExpr, NPTypeCode> nodeTypes)
        {
            if (tree is null)
                return;
            var t = tree.InferType(inputTypes, nodeTypes);
            ResolveChild(tree, t, t.Own, nodeTypes);
        }
    }

    /// <summary>
    ///     What a reduction node carries beside the reduced expression: the arguments of its NumPy function, by NumPy's names,
    ///     without <c>out=</c>. One immutable bundle, so that a new keyword is one field here and one argument in the
    ///     statement, not a parameter through every pass over the tree.
    /// </summary>
    /// <remarks>
    ///     <see cref="Initial"/>, <see cref="Where"/> and <see cref="Mean"/> are arrays in NumPy, so they are expressions here,
    ///     and STATEMENTS of their own: each is evaluated over exactly the arrays it reads (<see cref="NDExprStatementOperand"/>)
    ///     and handed to the function, whose shape rules then apply to it. All of the bundle is part of the node's identity: two
    ///     trees that differ in any of it are two cached programs.
    /// </remarks>
    internal sealed class NDExprReduceArguments
    {
        /// <summary>The axis as given (one, a tuple, or null for every axis); normalized by the function that reduces.</summary>
        internal readonly NDAxis? Axis;

        /// <summary>Whether the reduced axes stay with length 1.</summary>
        internal readonly bool Keepdims;

        /// <summary>The requested loop and result dtype, or null for the function's own.</summary>
        internal readonly DType Dtype;

        /// <summary>np.var / np.std's delta degrees of freedom; 0 for every other function.</summary>
        internal readonly int Ddof;

        /// <summary>np.var / np.std's second name for <see cref="Ddof"/>, or null when it was not given.</summary>
        internal readonly int? Correction;

        /// <summary>The value the reduction starts from, or null.</summary>
        internal readonly NDExpr Initial;

        /// <summary>The mask of the elements taken, or null for all.</summary>
        internal readonly NDExpr Where;

        /// <summary>np.var / np.std's precomputed mean, or null.</summary>
        internal readonly NDExpr Mean;

        /// <summary>Whether a mean is np.average's without weights: the same numbers, and refusals of its own.</summary>
        internal readonly bool IsAverage;

        /// <summary>Stores the arguments.</summary>
        /// <param name="axis">The axis as given.</param>
        /// <param name="dtype">The requested dtype, or null.</param>
        /// <param name="ddof">Delta degrees of freedom.</param>
        /// <param name="keepdims">Whether the reduced axes stay.</param>
        /// <param name="initial">The start value, or null.</param>
        /// <param name="where">The mask, or null.</param>
        /// <param name="mean">The precomputed mean, or null.</param>
        /// <param name="correction">The second name for <paramref name="ddof"/>, or null.</param>
        /// <param name="isAverage">Whether it is np.average's mean.</param>
        internal NDExprReduceArguments(NDAxis? axis, DType dtype = null, int ddof = 0, bool keepdims = false,
            NDExpr initial = null, NDExpr @where = null, NDExpr mean = null, int? correction = null, bool isAverage = false)
        {
            IsAverage = isAverage;
            Axis = axis;
            Dtype = dtype;
            Ddof = ddof;
            Keepdims = keepdims;
            Initial = initial;
            Where = @where;
            Mean = mean;
            Correction = correction;
        }

        /// <summary>Whether one of the arguments is an expression to evaluate before the reduction runs.</summary>
        internal bool HasOperands => Initial is not null || Where is not null || Mean is not null;

        /// <summary>The same arguments over other expressions (a pass over the tree rebuilt them).</summary>
        /// <param name="initial">The start value, or null.</param>
        /// <param name="where">The mask, or null.</param>
        /// <param name="mean">The precomputed mean, or null.</param>
        /// <returns>This bundle when nothing changed, so that an unchanged node stays the same instance.</returns>
        internal NDExprReduceArguments WithOperands(NDExpr initial, NDExpr @where, NDExpr mean)
            => ReferenceEquals(initial, Initial) && ReferenceEquals(@where, Where) && ReferenceEquals(mean, Mean)
                ? this
                : new NDExprReduceArguments(Axis, Dtype, Ddof, Keepdims, initial, @where, mean, Correction, IsAverage);

        /// <summary>The shape a reduction leaves.</summary>
        /// <param name="operand">The shape of what is reduced.</param>
        /// <param name="axis">The axis, a tuple of them, or null for every one.</param>
        /// <param name="keepdims">Whether the reduced axes stay with length 1.</param>
        /// <param name="result">Receives it.</param>
        /// <returns>False for an axis that the function refuses: out of range, or named twice.</returns>
        internal static bool TryReduce(in Shape operand, NDAxis? axis, bool keepdims, out Shape result)
        {
            result = default;
            var dims = operand.dimensions;
            int nd = dims.Length;
            var isReduced = new bool[nd];
            if (axis is not { } given)
                Array.Fill(isReduced, true);
            else if (nd > 0 || given.IsTuple || given[0] is not (0 or -1))   // NumPy lets axis 0 and -1 of a number pass
                for (int i = 0; i < given.Count; i++)
                {
                    int ax = given[i] < 0 ? given[i] + nd : given[i];
                    if (ax < 0 || ax >= nd || isReduced[ax])
                        return false;
                    isReduced[ax] = true;
                }

            var left = new List<long>(nd);
            for (int d = 0; d < nd; d++)
                if (!isReduced[d])
                    left.Add(dims[d]);
                else if (keepdims)
                    left.Add(1);
            result = new Shape(left.ToArray(), copy: false);
            return true;
        }

        /// <summary>Binds the expressions, in the order every pass visits them: initial, where, mean, after the reduced
        ///     expression.</summary>
        /// <param name="ctx">The binding pass.</param>
        /// <returns>The bound bundle.</returns>
        internal NDExprReduceArguments BindArrays(NDExprBindContext ctx)
            => HasOperands ? WithOperands(Initial?.BindArrays(ctx), Where?.BindArrays(ctx), Mean?.BindArrays(ctx)) : this;

        /// <summary>
        ///     Types the expressions, each on its own: they are statements, so none takes part in the reduced expression's
        ///     promotion. Needed all the same, because a node NumPy has no loop for is refused at typing.
        /// </summary>
        /// <param name="inputTypes">The program's input dtypes.</param>
        /// <param name="nodeTypes">Receives every node's dtype.</param>
        internal void InferTypes(NPTypeCode[] inputTypes, Dictionary<NDExpr, NPTypeCode> nodeTypes)
        {
            NDExpr.InferStatementType(Initial, inputTypes, nodeTypes);
            NDExpr.InferStatementType(Where, inputTypes, nodeTypes);
            NDExpr.InferStatementType(Mean, inputTypes, nodeTypes);
        }

        /// <summary>Folds the arguments into a node's structural hash, absent ones included (a mask must not hash as a
        ///     mean).</summary>
        /// <param name="h">The hasher.</param>
        /// <param name="operands">The walk's operand numbering.</param>
        internal void HashStructure(ref NDExprStructureHasher h, NDExprOperandScratch operands)
        {
            h.Add(Axis is { } axis ? (ulong)(uint)axis.GetHashCode() : ulong.MaxValue);
            h.Add((Keepdims ? 1UL : 0UL) | (Initial is null ? 0UL : 2UL) | (Where is null ? 0UL : 4UL) | (Mean is null ? 0UL : 8UL)
                  | (Correction is null ? 0UL : 16UL) | (Dtype is null ? 0UL : 32UL) | (IsAverage ? 64UL : 0UL));
            h.Add((ulong)(long)Ddof);
            if (Correction is int correction)
                h.Add((ulong)(long)correction);
            if (Dtype is not null)
                h.Add((ulong)(uint)Dtype.GetHashCode());
            Initial?.HashStructure(ref h, operands);
            Where?.HashStructure(ref h, operands);
            Mean?.HashStructure(ref h, operands);
        }

        /// <summary>Whether these arguments are a bound node's, in the walk's operand numbering.</summary>
        /// <param name="bound">The bound node's arguments.</param>
        /// <param name="operands">The walk's operand numbering.</param>
        /// <returns>True when every argument agrees.</returns>
        internal bool StructureEquals(NDExprReduceArguments bound, NDExprOperandScratch operands)
        {
            return Nullable.Equals(Axis, bound.Axis) && Keepdims == bound.Keepdims && Ddof == bound.Ddof && IsAverage == bound.IsAverage
                   && Correction == bound.Correction && Equals(Dtype, bound.Dtype)
                   && Same(Initial, bound.Initial) && Same(Where, bound.Where) && Same(Mean, bound.Mean);

            bool Same(NDExpr mine, NDExpr other)
                => mine is null ? other is null : other is not null && mine.StructureEquals(other, operands);
        }

        /// <summary>Writes the arguments into a node's text signature; the plain ones (no axis, no keyword) write
        ///     nothing.</summary>
        /// <param name="sb">The signature.</param>
        /// <param name="nodes">Writes the arguments that are expressions.</param>
        internal void WriteNode(StringBuilder sb, NDExprSignature nodes)
        {
            if (Axis is { } axis) sb.Append("_ax").Append(axis);
            if (Keepdims) sb.Append("_kd");
            if (IsAverage) sb.Append("_avg");
            if (Dtype is not null) sb.Append("_dt").Append(Dtype);
            if (Ddof != 0) sb.Append("_dd").Append(Ddof);
            if (Correction is int correction) sb.Append("_co").Append(correction);
            Append("_init", Initial);
            Append("_where", Where);
            Append("_mean", Mean);

            void Append(string name, NDExpr operand)
            {
                if (operand is null)
                    return;
                sb.Append(name).Append('(');
                nodes.Write(operand);
                sb.Append(')');
            }
        }
    }

    // =========================================================================
    // Node: ReduceNode — a reduction over an elementwise tree (see the file header).
    //
    // dtype rules without dtype= (NumPy 2.5.4, probed):
    //   sum/prod: bool/int→int64, uint→uint64, floats preserved
    //   min/max:  input dtype preserved
    //   mean:     bool/int→float64, floats preserved
    // =========================================================================

    /// <summary>
    ///     A reduction of an expression: the call of a NumPy function over the array the expression
    ///     stands for. Build one with a factory (<see cref="NDExpr.Sum(NDExpr, NDAxis?, DType, bool, NDExpr, NDExpr)"/> and its
    ///     siblings), which knows the function's keywords and rewrites.
    /// </summary>
    public sealed partial class ReduceNode : NDExpr
    {
        private readonly NDExprReduceKind _kind;
        private readonly NDExpr _child;
        private readonly NDExprReduceArguments _args;

        /// <summary>
        ///     Set by the <c>NanSum</c> / <c>NanProd</c> factories, whose child is their NaN replacement
        ///     <c>Where(IsNaN(x), fill, x)</c>: the node IS <c>np.nansum</c> / <c>np.nanprod</c> of <c>x</c>. Over numbers the
        ///     replacement is exactly NumPy's, so the streamed kernels run it as it stands and the function is called on
        ///     <c>x</c> (<see cref="StatementOperand"/>); over TEXT NumPy's <c>_replace_nan</c> returns the
        ///     array unchanged (a string dtype is not inexact) and the call is <c>np.sum</c> / <c>np.prod</c> of <c>x</c>, which
        ///     the text lowering reads the flag for — a user's own <c>Sum(Where(IsNaN(x), 0, x))</c> runs its statements
        ///     (<c>np.where</c> of a Python int beside StringDType raises). Part of the node identity.
        /// </summary>
        private readonly bool _nanFamily;

        /// <summary>
        ///     Builds a reduction of <paramref name="child"/> as it stands. The factories are the usual way: they spell the
        ///     truth tests and NaN replacements that <c>Any</c>, <c>CountNonzero</c> or <c>NanSum</c> stand for, and take the
        ///     functions' other keywords.
        /// </summary>
        /// <param name="kind">The reduction.</param>
        /// <param name="child">The reduced expression.</param>
        /// <param name="axis">The axis, a tuple of axes, or null for every axis.</param>
        /// <param name="keepdims">Whether the reduced axes stay with length 1.</param>
        /// <param name="ddof">Var / Std's delta degrees of freedom.</param>
        /// <exception cref="ArgumentNullException"><paramref name="child"/> is null.</exception>
        public ReduceNode(NDExprReduceKind kind, NDExpr child, NDAxis? axis = null, bool keepdims = false, int ddof = 0)
            : this(kind, child, new NDExprReduceArguments(axis, keepdims: keepdims, ddof: ddof))
        {
        }

        /// <summary>Builds a reduction with every argument, optionally marked as the NaN-skipping factories'
        ///     (<see cref="_nanFamily"/>).</summary>
        /// <param name="kind">The reduction.</param>
        /// <param name="child">The reduced expression.</param>
        /// <param name="arguments">The function's arguments.</param>
        /// <param name="nanFamily">True for <c>NanSum</c> / <c>NanProd</c>: <paramref name="child"/> is their NaN replacement
        ///     of one <c>x</c>.</param>
        /// <exception cref="ArgumentNullException"><paramref name="child"/> is null.</exception>
        internal ReduceNode(NDExprReduceKind kind, NDExpr child, NDExprReduceArguments arguments, bool nanFamily = false)
        {
            _kind = kind;
            _child = Reads(child, nameof(child));
            _args = arguments;
            _nanFamily = nanFamily;
            Is(NDExprContent.Reduction);

            // The arguments that are expressions are this node's operands too.
            for (int i = 1; i < OperandCount; i++)
                Reads(OperandAt(i), nameof(arguments));
        }

        /// <summary>The reduction.</summary>
        public NDExprReduceKind Kind => _kind;

        /// <summary>The reduced expression as the streams read it (see <see cref="StatementOperand"/>).</summary>
        public NDExpr Child => _child;

        /// <summary>The function's arguments.</summary>
        internal NDExprReduceArguments Arguments => _args;

        /// <summary>The reduction axes, or null for a reduction over all elements.</summary>
        public NDAxis? Axis => _args.Axis;

        /// <summary>Whether reduced dimensions are retained with length one.</summary>
        public bool Keepdims => _args.Keepdims;

        /// <summary>
        ///     Whether this is the <c>CountNonzero</c> factories' node, <c>Sum</c> of their truth test: NumPy's function is
        ///     <c>np.count_nonzero(x)</c>, not <c>np.sum(x != 0)</c>. A user's own <c>Sum(NotEqual(x, 0))</c> is the latter.
        /// </summary>
        internal bool IsCountNonzero => _kind == NDExprReduceKind.Sum && _child is ComparisonNode { IsTruthTest: true };

        /// <summary>
        ///     The expression NumPy's function is called on. It is the child, except for the factories that spell their
        ///     function as a rewrite for the streamed kernels: <c>Any</c> / <c>All</c> / <c>CountNonzero</c> (a truth test of
        ///     <c>x</c>) and <c>NanSum</c> / <c>NanProd</c> (a replacement of <c>x</c>'s NaNs) are <c>np.any(x)</c>,
        ///     <c>np.nansum(x)</c>, ... — the function reads <c>x</c> itself, so a plain array needs no temporary at all.
        /// </summary>
        internal NDExpr StatementOperand
        {
            get
            {
                if (_child is ComparisonNode { IsTruthTest: true } test
                    && _kind is NDExprReduceKind.Any or NDExprReduceKind.All or NDExprReduceKind.Sum)
                    return test.NonzeroTestOperand;
                return TryGetNanReplacement(out var x, out _) ? x : _child;
            }
        }

        /// <summary>Whether this is the <c>NanSum</c> / <c>NanProd</c> factories' node (see <see cref="_nanFamily"/>).</summary>
        internal bool IsNanFamily => _nanFamily;

        /// <summary>
        ///     The factories' NaN replacement of this node's child, <c>Where(IsNaN(x), fill, x)</c>, taken apart: the replaced
        ///     operand <c>x</c> (the where's else branch, the same expression the IsNaN tests) and the fill literal.
        /// </summary>
        /// <param name="x">Receives the replaced operand.</param>
        /// <param name="fill">Receives the fill (0 for NanSum, 1 for NanProd).</param>
        /// <returns>True for a NaN-family node whose child has the factories' shape; false otherwise (the general lowering
        ///     then applies, which is only reachable through a hand-built node).</returns>
        private bool TryGetNanReplacement(out NDExpr x, out NDExpr fill)
        {
            if (_nanFamily && _child is WhereNode { Condition: UnaryNode { Op: UnaryOp.IsNan } } where)
            {
                x = where.Else;
                fill = where.Then;
                return true;
            }

            x = fill = null;
            return false;
        }

        /// <summary>
        ///     Whether the function's call is the plain one a stream computes: no start value, mask or precomputed mean, and no
        ///     <c>dtype=</c> but the one the function would pick itself. The axis is not judged here.
        /// </summary>
        /// <param name="childType">The reduced expression's dtype.</param>
        /// <returns>True for a plain call.</returns>
        internal bool RunsTheDefaultLoop(NPTypeCode childType)
            => !_args.HasOperands
               && (_args.Dtype is null || _args.Dtype.typecode == ResolveReduceResultType(_kind, childType, null));

        /// <summary>Never SIMD: a reduction has no elementwise vector body; the host drives it.</summary>
        internal override bool HasSimd => false;

        /// <summary>A reduction needs its operand whole, so it has no value per element: np.evaluate runs it before the loop that
        ///     reads it.</summary>
        /// <param name="il">Unused.</param>
        /// <param name="ctx">Unused.</param>
        /// <exception cref="InvalidOperationException">Always: only a raw kernel
        ///     (<see cref="NDExpr.Compile(NPTypeCode[], NPTypeCode, string)"/>) asks.</exception>
        public override void EmitScalar(ILGenerator il, NDExprCompileContext ctx)
            => throw new InvalidOperationException($"The reduction {_kind} needs its operand whole, so it has no element-wise kernel. Evaluate the expression with np.evaluate.");

        /// <summary>A reduction has no vector path either (see <see cref="EmitScalar"/>).</summary>
        /// <param name="il">Unused.</param>
        /// <param name="ctx">Unused.</param>
        /// <exception cref="InvalidOperationException">Always.</exception>
        public override void EmitVector(ILGenerator il, NDExprCompileContext ctx) => EmitScalar(il, ctx);

        /// <summary>Folds the node into a text signature: the kind, every argument and the reduced expression.</summary>
        /// <param name="sb">The signature.</param>
        /// <param name="nodes">Writes the operands.</param>
        internal override void WriteNode(StringBuilder sb, NDExprSignature nodes)
        {
            sb.Append(_nanFamily ? "ReduceNan" : "Reduce").Append(_kind);
            _args.WriteNode(sb, nodes);
            sb.Append('(');
            nodes.Write(_child);
            sb.Append(')');
        }

        /// <summary>Binds the reduced expression, then the arguments' expressions, rebuilding this node over them (keeping the
        ///     NaN-family mark, part of its identity).</summary>
        /// <param name="ctx">The binding pass.</param>
        /// <returns>This node, or a copy over the bound expressions.</returns>
        internal override NDExpr BindNode(NDExprBindContext ctx)
            => With(_child.BindArrays(ctx), _args.BindArrays(ctx));

        /// <summary>This reduction over another child and other arguments.</summary>
        /// <param name="child">The reduced expression.</param>
        /// <param name="arguments">The arguments.</param>
        /// <returns>This node when neither changed, else a new one with the same kind and marks.</returns>
        private ReduceNode With(NDExpr child, NDExprReduceArguments arguments)
            => ReferenceEquals(child, _child) && ReferenceEquals(arguments, _args)
                ? this
                : new ReduceNode(_kind, child, arguments, _nanFamily);

        /// <summary>Types the reduced expression (a literal has its own dtype, the one of the array that the function makes of
        ///     it), the arguments, and the result.</summary>
        /// <param name="inputTypes">The program's input dtypes.</param>
        /// <param name="nodeTypes">Receives every node's dtype.</param>
        /// <returns>The result dtype, always a strong one.</returns>
        internal override NDExprTypeInfo InferNode(
            NPTypeCode[] inputTypes, Dictionary<NDExpr, NPTypeCode> nodeTypes)
        {
            var ct = _child.InferType(inputTypes, nodeTypes);
            var childType = ResolveChild(_child, ct, ct.Own, nodeTypes);
            _args.InferTypes(inputTypes, nodeTypes);

            var result = ResolveReduceResultType(_kind, childType, _args.Dtype);
            nodeTypes[this] = result;
            return NDExprTypeInfo.Strong(result);
        }

        /// <summary>The dtype a reduction's result has: the requested one, else the function's own.</summary>
        /// <param name="kind">The reduction.</param>
        /// <param name="child">The reduced expression's dtype.</param>
        /// <param name="dtype">The function's <c>dtype=</c>, or null; only the kinds whose factory has the parameter carry
        ///     one.</param>
        /// <returns>The dtype.</returns>
        /// <exception cref="NotSupportedException">An unknown kind (a new kind's missing arm).</exception>
        internal static NPTypeCode ResolveReduceResultType(NDExprReduceKind kind, NPTypeCode child, DType dtype)
        {
            if (dtype is not null)
                return dtype.typecode;

            switch (kind)
            {
                case NDExprReduceKind.Sum:
                case NDExprReduceKind.Prod:
                    return child switch
                    {
                        NPTypeCode.Boolean or NPTypeCode.SByte or NPTypeCode.Int16 or
                        NPTypeCode.Int32 or NPTypeCode.Int64 => NPTypeCode.Int64,
                        NPTypeCode.Byte or NPTypeCode.UInt16 or NPTypeCode.Char or
                        NPTypeCode.UInt32 or NPTypeCode.UInt64 => NPTypeCode.UInt64,
                        _ => child, // floats / Decimal / Complex preserved
                    };

                case NDExprReduceKind.Min:
                case NDExprReduceKind.Max:
                case NDExprReduceKind.Ptp:
                case NDExprReduceKind.NanMin:
                case NDExprReduceKind.NanMax:
                    return child;

                case NDExprReduceKind.ArgMax:
                case NDExprReduceKind.ArgMin:
                case NDExprReduceKind.NanArgMax:
                case NDExprReduceKind.NanArgMin:
                    // an INDEX, not a value — always int64 (NumPy's intp), regardless of the child dtype.
                    return NPTypeCode.Int64;

                case NDExprReduceKind.Mean:
                case NDExprReduceKind.NanMean:
                case NDExprReduceKind.Median:
                case NDExprReduceKind.NanMedian:
                    // The float widths are preserved (float16 via a float32 intermediate), complex128 stays complex (its mean is
                    // complex), and every integer/bool/char widens to float64.
                    return child switch
                    {
                        NPTypeCode.Half or NPTypeCode.Single or NPTypeCode.Double or
                        NPTypeCode.Decimal or NPTypeCode.Complex => child,
                        _ => NPTypeCode.Double,
                    };

                case NDExprReduceKind.Var:
                case NDExprReduceKind.Std:
                case NDExprReduceKind.NanVar:
                case NDExprReduceKind.NanStd:
                    // var/std preserve the float widths, but — like NumPy — a complex128 child yields a REAL float64 result (the
                    // variance of complex data is the mean squared |deviation|). Integer/bool/char widen to float64.
                    return child switch
                    {
                        NPTypeCode.Half or NPTypeCode.Single or NPTypeCode.Double or NPTypeCode.Decimal => child,
                        _ => NPTypeCode.Double, // Complex → real float64; int/bool/char → float64
                    };

                case NDExprReduceKind.Any:
                case NDExprReduceKind.All:
                    return NPTypeCode.Boolean;

                default:
                    throw new NotSupportedException($"Unknown reduce kind {kind}.");
            }
        }
    }

    // =========================================================================
    // Node: WeightedAverageNode — a weighted average over TWO trees
    // (plan P2 M4c-average). np.average(values, weights) = Σ(values·weights) / Σ(weights).
    //
    // Unlike every other reduction it reduces over TWO operand trees, which the single-child
    // ReduceNode cannot carry — so it is a node of its own, host-computed. NumPy's np.average is a
    // function with rules about its operands, not a formula over their broadcast: weights of another
    // shape than the values' must be the reduced axis's, and stand along it. So the host needs each
    // tree's OWN shape (NDExprProgram.AvgValues / AvgWeights). Trees of one shape stream NumPy's two
    // sums, both at the ONE result dtype (an int·int product is a float64 product, never a wrapping
    // int64 one); every other pair is evaluated into the arrays NumPy's sequence holds and handed to
    // the engine's np.average. See DefaultEngine.EvaluateWeightedAverage.
    //
    // dtype rule (NumPy _average, probed 2.4.2 — keyed on the VALUES dtype, NOT the combined type):
    //   values integer/bool → result_type(values, weights, float64)   (int average is ≥ float64)
    //   else                → result_type(values, weights)             (f2/f2 → f2)
    // =========================================================================

    /// <summary>
    /// A fused weighted average <c>Σ(values·weights) / Σ(weights)</c> over two elementwise
    /// sub-trees (<see cref="NDExpr.Average(NDExpr, NDAxis?, NDExpr, bool)"/>), with <c>np.average</c>'s own rules for weights of
    /// another shape. Like <see cref="ReduceNode"/> it is host-driven and has no element-wise kernel.
    /// </summary>
    public sealed partial class WeightedAverageNode : NDExpr
    {
        private readonly NDExpr _values;
        private readonly NDExpr _weights;
        private readonly NDAxis? _axis;    // null = flat (reduce-all); else the axis, or the tuple of axes, reduced
        private readonly bool _keepdims;

        /// <summary>Build a weighted-average node over <paramref name="values"/> and <paramref name="weights"/>.</summary>
        /// <param name="values">The value expression (numerator's left factor).</param>
        /// <param name="weights">The weight expression (numerator's right factor and the denominator).</param>
        /// <param name="axis">The reduction axis, a tuple of axes, or null for a flat (reduce-all) average.</param>
        /// <param name="keepdims">When true, the reduced axis (or every axis, for a flat average) is kept as size 1.</param>
        /// <exception cref="ArgumentNullException"><paramref name="values"/> or <paramref name="weights"/> is null.</exception>
        public WeightedAverageNode(NDExpr values, NDExpr weights, NDAxis? axis = null, bool keepdims = false)
        {
            _values = Reads(values, nameof(values));
            _weights = Reads(weights, nameof(weights));
            _axis = axis;
            _keepdims = keepdims;
            Is(NDExprContent.Reduction);
        }

        /// <summary>The value sub-tree.</summary>
        public NDExpr Values => _values;

        /// <summary>The weight sub-tree.</summary>
        public NDExpr Weights => _weights;

        /// <summary>The reduction axis (or tuple) as given, or null for a flat average.</summary>
        public NDAxis? Axis => _axis;

        /// <summary>True when the reduced axis is kept as a size-1 dimension.</summary>
        public bool Keepdims => _keepdims;

        /// <summary>Never SIMD — a reduction has no elementwise vector body; the host drives it.</summary>
        internal override bool HasSimd => false;

        /// <summary>A weighted average needs its operands whole, so it has no value per element (see
        ///     <see cref="ReduceNode.EmitScalar"/>).</summary>
        /// <param name="il">Unused.</param>
        /// <param name="ctx">Unused.</param>
        /// <exception cref="InvalidOperationException">Always.</exception>
        public override void EmitScalar(ILGenerator il, NDExprCompileContext ctx)
            => throw new InvalidOperationException("np.average needs its operands whole, so it has no element-wise kernel. Evaluate the expression with np.evaluate.");

        /// <summary>A weighted average has no vector path either.</summary>
        /// <param name="il">Unused.</param>
        /// <param name="ctx">Unused.</param>
        /// <exception cref="InvalidOperationException">Always.</exception>
        public override void EmitVector(ILGenerator il, NDExprCompileContext ctx) => EmitScalar(il, ctx);

        /// <summary>Fold the node's identity into a structural signature (axis / keepdims + both children).</summary>
        /// <param name="sb">The signature builder.</param>
        /// <param name="nodes">Writes the operands.</param>
        internal override void WriteNode(StringBuilder sb, NDExprSignature nodes)
        {
            // Axis / keepdims are read by the host per evaluation (flat vs axis path, output shape), so
            // they are part of the identity even though the two child kernels are axis-independent.
            sb.Append("WAvg");
            if (_axis is { } ax) sb.Append("_ax").Append(ax);
            if (_keepdims) sb.Append("_kd");
            sb.Append('(');
            nodes.Write(_values);
            sb.Append(',');
            nodes.Write(_weights);
            sb.Append(')');
        }

        /// <summary>Binds the values, then the weights: the order the structural hash numbers the arrays in and the order NumPy
        ///     evaluates them in, so changing it desynchronizes operand indices.</summary>
        /// <param name="ctx">The binding pass.</param>
        /// <returns>This node, or a copy over the bound sub-trees.</returns>
        internal override NDExpr BindNode(NDExprBindContext ctx)
        {
            var v = _values.BindArrays(ctx);
            var w = _weights.BindArrays(ctx);
            return ReferenceEquals(v, _values) && ReferenceEquals(w, _weights)
                ? this
                : new WeightedAverageNode(v, w, _axis, _keepdims);
        }

        /// <summary>Types both sub-trees to strong dtypes (a literal has its own, the one of the array that np.average makes of
        ///     it) and the result, so the dtype announced is the one np.average finds.</summary>
        /// <param name="inputTypes">The program's input dtypes.</param>
        /// <param name="nodeTypes">Receives every node's dtype.</param>
        /// <returns>The result dtype, always a strong one.</returns>
        internal override NDExprTypeInfo InferNode(
            NPTypeCode[] inputTypes, Dictionary<NDExpr, NPTypeCode> nodeTypes)
        {
            var vt = _values.InferType(inputTypes, nodeTypes);
            var vType = ResolveChild(_values, vt, vt.Own, nodeTypes);
            var wt = _weights.InferType(inputTypes, nodeTypes);
            var wType = ResolveChild(_weights, wt, wt.Own, nodeTypes);

            var result = ResolveAverageResultType(vType, wType);
            nodeTypes[this] = result;
            return NDExprTypeInfo.Strong(result);
        }

        /// <summary>
        /// NumPy's <c>np.average</c> result dtype (probed 2.4.2), keyed on the VALUES dtype: an
        /// integer/bool values tree lifts the pair to <c>result_type(values, weights, float64)</c> (so an
        /// integer average is always at least float64 and the product never wraps), otherwise the plain
        /// <c>result_type(values, weights)</c> (float16 when both are float16). Always a float, complex or
        /// decimal dtype.
        /// </summary>
        /// <param name="values">The values sub-tree's resolved dtype.</param>
        /// <param name="weights">The weights sub-tree's resolved dtype.</param>
        /// <returns>The weighted average's result dtype.</returns>
        private static NPTypeCode ResolveAverageResultType(NPTypeCode values, NPTypeCode weights)
        {
            var common = NDExprTypeRules.PromoteStrong(values, weights);
            bool valuesIntBool = values == NPTypeCode.Boolean || NDExprTypeRules.IsIntegerKind(values);
            return valuesIntBool ? NDExprTypeRules.PromoteStrong(common, NPTypeCode.Double) : common;
        }
    }
}
