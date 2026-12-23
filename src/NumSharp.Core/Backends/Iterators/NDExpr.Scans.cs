using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;

// =============================================================================
// NDExpr.Scans.cs — running totals, differences and the area under an expression (np.cumsum, np.diff, np.trapezoid, ...)
// =============================================================================
//
// What an element of a running total is depends on all the ones before it along the axis, so no loop over elements that stand for
// themselves computes it. Each of these is a function over whole arrays (NDExpr.ArrayFunctions.cs): CumSum(price * volume) computes the
// products in one pass, np.cumsum adds them up, and what is written around it is one pass again. The order in which np.cumsum adds
// is its own, one element after the other, which a sum in pairs would not give the last bits of.
// =============================================================================

namespace NumSharp.Backends.Iteration
{
    /// <summary>A running total: <c>np.cumsum</c>, <c>np.cumprod</c>, and their NaN-skipping forms.</summary>
    internal sealed class NDExprScan : NDExprArrayFunction
    {
        /// <summary><see cref="NDExprReduceKind.Sum"/> or <see cref="NDExprReduceKind.Prod"/>.</summary>
        internal readonly NDExprReduceKind Total;

        /// <summary>Whether a NaN counts as nothing.</summary>
        internal readonly bool SkipsNaN;

        /// <summary>The axis, or null.</summary>
        internal readonly int? Axis;

        /// <summary>The dtype to add or multiply in, or null.</summary>
        internal readonly DType Dtype;

        /// <summary>Stores the settings.</summary>
        /// <param name="total"><see cref="NDExprReduceKind.Sum"/> or <see cref="NDExprReduceKind.Prod"/>.</param>
        /// <param name="skipsNaN">Whether a NaN counts as nothing.</param>
        /// <param name="axis">The axis, or null for all elements in row-major order.</param>
        /// <param name="dtype">The dtype to add or multiply in, or null for the function's own.</param>
        internal NDExprScan(NDExprReduceKind total, bool skipsNaN, int? axis, DType dtype)
            : base((skipsNaN ? "nan" : "") + (total == NDExprReduceKind.Sum ? "cumsum" : "cumprod"), $"{axis},{dtype}")
        {
            Total = total;
            SkipsNaN = skipsNaN;
            Axis = axis;
            Dtype = dtype;
        }

        /// <inheritdoc/>
        internal override bool HasOut => true;

        /// <inheritdoc/>
        internal override NPTypeCode TypeOf(NDExprTypeInfo[] operands)
            => operands[0].Own == NPTypeCode.String && Dtype is null ? NPTypeCode.String : ReduceNode.ResolveReduceResultType(Total, operands[0].Own, Dtype);

        /// <inheritdoc/>
        internal override bool TryShapeOver(Shape[] operands, out Shape result)
        {
            // Without an axis the result is a row of all elements; a number counts as a row of one.
            result = Axis is null || operands[0].NDim == 0 ? new Shape(operands[0].size) : operands[0];
            return Axis is not { } axis || axis >= -result.NDim && axis < result.NDim;
        }

        /// <inheritdoc/>
        internal override NDArray Run(TensorEngine engine, NDArray[] operands, NDArray @out) => (Total == NDExprReduceKind.Sum, SkipsNaN) switch
        {
            (true, false) => engine.ReduceCumAdd(operands[0], Axis, Dtype, @out),
            (false, false) => engine.ReduceCumMul(operands[0], Axis, Dtype, @out),
            (true, true) => engine.NanCumSum(operands[0], Axis, Dtype, @out),
            _ => engine.NanCumProd(operands[0], Axis, Dtype, @out),
        };

        /// <inheritdoc/>
        internal override void Write(NDExprFormula formula, NDExpr[] operands)
        {
            formula.Write($"np.{Name}(");
            formula.Alone(operands[0]);
            if (Axis is { } axis)
                formula.Keyword("axis", axis.ToString(CultureInfo.InvariantCulture));
            if (Dtype is not null)
                formula.Keyword("dtype", NDExprFormula.Dtype(Dtype));
            formula.Write(")");
        }
    }

    /// <summary>A running total of the Array API: <c>np.cumulative_sum</c>, <c>np.cumulative_prod</c>. It never makes a row of an array
    ///     with several axes, and can start from 0 or 1.</summary>
    internal sealed class NDExprCumulative : NDExprArrayFunction
    {
        /// <summary><see cref="NDExprReduceKind.Sum"/> or <see cref="NDExprReduceKind.Prod"/>.</summary>
        internal readonly NDExprReduceKind Total;

        /// <summary>The axis, or null.</summary>
        internal readonly int? Axis;

        /// <summary>The dtype to add or multiply in, or null.</summary>
        internal readonly DType Dtype;

        /// <summary>Whether 0 or 1 stands before the first total.</summary>
        internal readonly bool HasInitial;

        /// <summary>Stores the settings.</summary>
        /// <param name="total"><see cref="NDExprReduceKind.Sum"/> or <see cref="NDExprReduceKind.Prod"/>.</param>
        /// <param name="axis">The axis, or null for the only one.</param>
        /// <param name="dtype">The dtype to add or multiply in, or null for the function's own.</param>
        /// <param name="include_initial">Whether 0 or 1 stands before the first total.</param>
        internal NDExprCumulative(NDExprReduceKind total, int? axis, DType dtype, bool include_initial)
            : base(total == NDExprReduceKind.Sum ? "cumulative_sum" : "cumulative_prod", $"{axis},{dtype},{include_initial}")
        {
            Total = total;
            Axis = axis;
            Dtype = dtype;
            HasInitial = include_initial;
        }

        /// <inheritdoc/>
        internal override bool HasOut => true;

        /// <inheritdoc/>
        internal override NPTypeCode TypeOf(NDExprTypeInfo[] operands)
            => operands[0].Own == NPTypeCode.String && Dtype is null ? NPTypeCode.String : ReduceNode.ResolveReduceResultType(Total, operands[0].Own, Dtype);

        /// <inheritdoc/>
        internal override bool TryShapeOver(Shape[] operands, out Shape result)
        {
            result = operands[0].NDim == 0 ? new Shape(1) : operands[0];   // a number counts as a row of one
            int nd = result.NDim, axis = Axis is not { } given ? 0 : given < 0 ? given + nd : given;
            if (axis < 0 || axis >= nd || Axis is null && nd > 1)
                return false;
            if (HasInitial)
            {
                var dims = (long[])result.dimensions.Clone();
                dims[axis]++;
                result = new Shape(dims, copy: false);
            }

            return true;
        }

        /// <inheritdoc/>
        internal override NDArray Run(TensorEngine engine, NDArray[] operands, NDArray @out)
            => Total == NDExprReduceKind.Sum ? engine.CumulativeSum(operands[0], Axis, Dtype, @out, HasInitial) : engine.CumulativeProd(operands[0], Axis, Dtype, @out, HasInitial);

        /// <inheritdoc/>
        internal override void Write(NDExprFormula formula, NDExpr[] operands)
        {
            formula.Write($"np.{Name}(");
            formula.Alone(operands[0]);
            if (Axis is { } axis)
                formula.Keyword("axis", axis.ToString(CultureInfo.InvariantCulture));
            if (Dtype is not null)
                formula.Keyword("dtype", NDExprFormula.Dtype(Dtype));
            if (HasInitial)
                formula.Keyword("include_initial", "True");
            formula.Write(")");
        }
    }

    /// <summary><c>np.diff</c>: each element less the one before it along an axis.</summary>
    internal sealed class NDExprDiff : NDExprArrayFunction
    {
        /// <summary>How often the differences are taken.</summary>
        internal readonly int N;

        /// <summary>The axis.</summary>
        internal readonly int Axis;

        /// <summary>Whether the operand after the first is put before it.</summary>
        internal readonly bool HasPrepend;

        /// <summary>Whether the last operand is put behind it.</summary>
        internal readonly bool HasAppend;

        /// <summary>Stores the settings.</summary>
        /// <param name="n">How often the differences are taken.</param>
        /// <param name="axis">The axis.</param>
        /// <param name="hasPrepend">Whether the operand after the first is put before it.</param>
        /// <param name="hasAppend">Whether the last operand is put behind it.</param>
        internal NDExprDiff(int n, int axis, bool hasPrepend, bool hasAppend) : base("diff", $"{n},{axis},{hasPrepend},{hasAppend}")
        {
            N = n;
            Axis = axis;
            HasPrepend = hasPrepend;
            HasAppend = hasAppend;
        }

        /// <inheritdoc/>
        /// <remarks>What is put at the ends is joined to the array first, which has a dtype for both; not when there is no difference to
        ///     take.</remarks>
        internal override NPTypeCode TypeOf(NDExprTypeInfo[] operands)
            => operands.Length == 1 || N == 0 ? operands[0].Own : DtypeOverOnes(new NDExprDiff(1, -1, HasPrepend, HasAppend), operands);

        /// <inheritdoc/>
        internal override bool TryShapeOver(Shape[] operands, out Shape result)
        {
            result = operands[0];
            int nd = result.NDim, axis = Axis < 0 ? Axis + nd : Axis;
            if (N == 0)
                return true;
            if (N < 0 || axis < 0 || axis >= nd)
                return false;
            var dims = (long[])result.dimensions.Clone();
            for (int i = 1; i < operands.Length; i++)
            {
                if (operands[i].NDim != 0 && operands[i].NDim != nd)
                    return false;
                dims[axis] += operands[i].NDim == 0 ? 1 : operands[i].dimensions[axis];
            }

            dims[axis] = Math.Max(0, dims[axis] - N);
            result = new Shape(dims, copy: false);
            return true;
        }

        /// <inheritdoc/>
        internal override NDArray Run(TensorEngine engine, NDArray[] operands, NDArray @out)
            => engine.Diff(operands[0], N, Axis, HasPrepend ? operands[1] : null, HasAppend ? operands[^1] : null);

        /// <inheritdoc/>
        internal override void Write(NDExprFormula formula, NDExpr[] operands)
        {
            formula.Write("np.diff(");
            formula.Alone(operands[0]);
            if (N != 1)
                formula.Keyword("n", N.ToString(CultureInfo.InvariantCulture));
            if (Axis != -1)
                formula.Keyword("axis", Axis.ToString(CultureInfo.InvariantCulture));
            // A number is an array of its own dtype here, which is joined to the other.
            if (HasPrepend)
            {
                formula.Write(", prepend=");
                formula.Alone(operands[1]);
            }

            if (HasAppend)
            {
                formula.Write(", append=");
                formula.Alone(operands[^1]);
            }

            formula.Write(")");
        }
    }

    /// <summary><c>np.ediff1d</c>: the differences of all elements in row-major order, with numbers put at the ends of the
    ///     result.</summary>
    internal sealed class NDExprEdiff1d : NDExprArrayFunction
    {
        /// <summary>Whether the operand after the first stands behind the differences.</summary>
        internal readonly bool HasEnd;

        /// <summary>Whether the last operand stands before them.</summary>
        internal readonly bool HasBegin;

        /// <summary>Stores what stands at the ends.</summary>
        /// <param name="hasEnd">Whether the operand after the first stands behind the differences.</param>
        /// <param name="hasBegin">Whether the last operand stands before them.</param>
        internal NDExprEdiff1d(bool hasEnd, bool hasBegin) : base("ediff1d", $"{hasEnd},{hasBegin}")
        {
            HasEnd = hasEnd;
            HasBegin = hasBegin;
        }

        /// <inheritdoc/>
        internal override NPTypeCode TypeOf(NDExprTypeInfo[] operands) => operands[0].Own;

        /// <inheritdoc/>
        internal override bool TryShapeOver(Shape[] operands, out Shape result)
        {
            long size = Math.Max(operands[0].size - 1, 0);
            for (int i = 1; i < operands.Length; i++)
                size += operands[i].size;
            result = new Shape(size);
            return true;
        }

        /// <inheritdoc/>
        internal override NDArray Run(TensorEngine engine, NDArray[] operands, NDArray @out)
            => engine.Ediff1d(operands[0], HasEnd ? operands[1] : null, HasBegin ? operands[^1] : null);

        /// <inheritdoc/>
        internal override void Write(NDExprFormula formula, NDExpr[] operands)
        {
            formula.Write("np.ediff1d(");
            formula.Alone(operands[0]);
            if (HasEnd)
            {
                formula.Write(", to_end=");
                formula.Alone(operands[1]);
            }

            if (HasBegin)
            {
                formula.Write(", to_begin=");
                formula.Alone(operands[^1]);
            }

            formula.Write(")");
        }
    }

    /// <summary><c>np.trapezoid</c>: the area under an array along an axis.</summary>
    internal sealed class NDExprTrapezoid : NDExprArrayFunction
    {
        /// <summary>Whether the second operand says where the samples lie.</summary>
        internal readonly bool HasX;

        /// <summary>How far apart they lie otherwise.</summary>
        internal readonly double Dx;

        /// <summary>The axis.</summary>
        internal readonly int Axis;

        /// <summary>Stores the settings.</summary>
        /// <param name="hasX">Whether the second operand says where the samples lie.</param>
        /// <param name="dx">How far apart they lie otherwise.</param>
        /// <param name="axis">The axis.</param>
        internal NDExprTrapezoid(bool hasX, double dx, int axis) : base("trapezoid", FormattableString.Invariant($"{hasX},{BitConverter.DoubleToInt64Bits(dx):x},{axis}"))
        {
            HasX = hasX;
            Dx = dx;
            Axis = axis;
        }

        /// <inheritdoc/>
        /// <remarks>The widths are multiplied into sums and halved: float64 for integers, with float32 widths what they promote
        ///     to.</remarks>
        internal override NPTypeCode TypeOf(NDExprTypeInfo[] operands) => DtypeOverOnes(new NDExprTrapezoid(HasX, Dx, -1), operands);

        /// <summary>The dimensions of what lies between neighbours along an axis.</summary>
        /// <param name="dims">The dimensions of the samples.</param>
        /// <param name="axis">The axis, negative from the end.</param>
        /// <returns>A new array, one shorter along the axis; null when there is no such axis.</returns>
        private static long[] Between(long[] dims, int axis)
        {
            int at = axis < 0 ? axis + dims.Length : axis;
            if (at < 0 || at >= dims.Length)
                return null;
            var between = (long[])dims.Clone();
            between[at] = Math.Max(between[at] - 1, 0);
            return between;
        }

        /// <inheritdoc/>
        internal override bool TryShapeOver(Shape[] operands, out Shape result)
        {
            result = operands[0];
            if (Between(result.dimensions, Axis) is not { } strips)
                return false;
            if (HasX)
            {
                // Positions in a row count along the axis; positions of more axes have the same one.
                var widths = Between(operands[1].dimensions, operands[1].NDim == 1 ? 0 : Axis);
                if (widths is null)
                    return false;
                if (widths.Length == 1)
                {
                    var along = new long[strips.Length];
                    Array.Fill(along, 1);
                    along[Axis < 0 ? Axis + along.Length : Axis] = widths[0];
                    widths = along;
                }

                if (!DefaultEngine.TryBroadcast(new[] { new Shape(widths, copy: false), new Shape(strips, copy: false) }, out var joint))
                    return false;
                strips = joint.dimensions;
            }

            var rest = new List<long>(strips);
            rest.RemoveAt(Axis < 0 ? Axis + strips.Length : Axis);
            result = new Shape(rest.ToArray(), copy: false);
            return true;
        }

        /// <inheritdoc/>
        internal override NDArray Run(TensorEngine engine, NDArray[] operands, NDArray @out) => engine.Trapezoid(operands[0], HasX ? operands[1] : null, Dx, Axis);

        /// <inheritdoc/>
        internal override void Write(NDExprFormula formula, NDExpr[] operands)
        {
            formula.Write("np.trapezoid(");
            formula.Alone(operands[0]);
            if (HasX)
            {
                formula.Write(", x=");
                formula.Alone(operands[1]);
            }

            if (Dx != 1 || double.IsNaN(Dx))
                formula.Keyword("dx", NDExprFormula.Number(Dx));
            if (Axis != -1)
                formula.Keyword("axis", Axis.ToString(CultureInfo.InvariantCulture));
            formula.Write(")");
        }
    }

    /// <summary><c>np.unwrap</c>: a phase without its jumps, along an axis.</summary>
    internal sealed class NDExprUnwrap : NDExprArrayFunction
    {
        /// <summary>The smallest jump to take out, or null for half a period.</summary>
        internal readonly double? Discont;

        /// <summary>The axis.</summary>
        internal readonly int Axis;

        /// <summary>Whether the second operand is the period.</summary>
        internal readonly bool HasPeriod;

        /// <summary>Stores the settings.</summary>
        /// <param name="discont">The smallest jump to take out, or null for half a period.</param>
        /// <param name="axis">The axis.</param>
        /// <param name="hasPeriod">Whether the second operand is the period, 2 pi otherwise.</param>
        internal NDExprUnwrap(double? discont, int axis, bool hasPeriod)
            : base("unwrap", FormattableString.Invariant($"{(discont is { } d ? BitConverter.DoubleToInt64Bits(d).ToString("x", CultureInfo.InvariantCulture) : "")},{axis},{hasPeriod}"))
        {
            Discont = discont;
            Axis = axis;
            HasPeriod = hasPeriod;
        }

        /// <inheritdoc/>
        /// <remarks>An integer period keeps integers, 2 pi makes float64 of them: the function is asked.</remarks>
        internal override NPTypeCode TypeOf(NDExprTypeInfo[] operands) => DtypeOverOnes(new NDExprUnwrap(Discont, -1, HasPeriod), operands);

        /// <inheritdoc/>
        internal override bool TryShapeOver(Shape[] operands, out Shape result)
        {
            result = operands[0];
            return Axis >= -result.NDim && Axis < result.NDim;
        }

        /// <inheritdoc/>
        internal override NDArray Run(TensorEngine engine, NDArray[] operands, NDArray @out) => engine.Unwrap(operands[0], Discont, Axis, HasPeriod ? operands[1] : null);

        /// <inheritdoc/>
        internal override void Write(NDExprFormula formula, NDExpr[] operands)
        {
            formula.Write("np.unwrap(");
            formula.Alone(operands[0]);
            if (Discont is { } discont)
                formula.Keyword("discont", NDExprFormula.Number(discont));
            if (Axis != -1)
                formula.Keyword("axis", Axis.ToString(CultureInfo.InvariantCulture));
            formula.Keyword("period", HasPeriod ? operands[1] : null);   // of a C# number only the kind counts: Python's
            formula.Write(")");
        }
    }

    public abstract partial class NDExpr
    {
        /// <summary>
        ///     <c>np.cumsum</c> of an expression: the sum of its elements so far, along an axis. The equity curve of a trade list is
        ///     <c>CumSum(quantity * change)</c>.
        /// </summary>
        /// <param name="a">The expression.</param>
        /// <param name="axis">The axis to add along; null for a row of all elements in row-major order.</param>
        /// <param name="dtype">The dtype to add in, and the result's; null for np.cumsum's own, int64 or uint64 for smaller integers and
        ///     bool.</param>
        /// <returns>The node. It has the shape of <paramref name="a"/> along an axis, and one dimension without.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="a"/> is null.</exception>
        /// <remarks>A statement of its own: the expression is computed into an array first. Its elements are added one after the other,
        ///     unlike <see cref="Sum(NDExpr, NDAxis?, DType, bool, NDExpr, NDExpr)"/>'s, so the last one can differ from the sum in the
        ///     last bits, as in NumPy. A NaN makes everything behind it NaN: <see cref="NanCumSum"/> skips it. The evaluation refuses an axis
        ///     that is not there.</remarks>
        public static NDExpr CumSum(NDExpr a, int? axis = null, DType dtype = null) => new ArrayFunctionNode(new NDExprScan(NDExprReduceKind.Sum, false, axis, dtype), a);

        /// <summary>
        ///     <c>np.cumprod</c> of an expression: the product of its elements so far, along an axis. A growth curve is
        ///     <c>CumProd(1 + rate)</c>.
        /// </summary>
        /// <param name="a">The expression.</param>
        /// <param name="axis">The axis to multiply along; null for a row of all elements in row-major order.</param>
        /// <param name="dtype">The dtype to multiply in, and the result's; null for np.cumprod's own, int64 or uint64 for smaller
        ///     integers and bool, which wrap.</param>
        /// <returns>The node, shaped like <see cref="CumSum"/>'s.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="a"/> is null.</exception>
        /// <remarks>A statement of its own, like <see cref="CumSum"/>.</remarks>
        public static NDExpr CumProd(NDExpr a, int? axis = null, DType dtype = null) => new ArrayFunctionNode(new NDExprScan(NDExprReduceKind.Prod, false, axis, dtype), a);

        /// <summary><c>np.nancumsum</c> of an expression: <see cref="CumSum"/> with a NaN counted as 0, so that what comes behind it is
        ///     still a number.</summary>
        /// <param name="a">The expression.</param>
        /// <param name="axis">The axis to add along; null for a row of all elements in row-major order.</param>
        /// <param name="dtype">The dtype to add in, and the result's; null for the function's own.</param>
        /// <returns>The node, shaped like <see cref="CumSum"/>'s.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="a"/> is null.</exception>
        public static NDExpr NanCumSum(NDExpr a, int? axis = null, DType dtype = null) => new ArrayFunctionNode(new NDExprScan(NDExprReduceKind.Sum, true, axis, dtype), a);

        /// <summary><c>np.nancumprod</c> of an expression: <see cref="CumProd"/> with a NaN counted as 1.</summary>
        /// <param name="a">The expression.</param>
        /// <param name="axis">The axis to multiply along; null for a row of all elements in row-major order.</param>
        /// <param name="dtype">The dtype to multiply in, and the result's; null for the function's own.</param>
        /// <returns>The node, shaped like <see cref="CumSum"/>'s.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="a"/> is null.</exception>
        public static NDExpr NanCumProd(NDExpr a, int? axis = null, DType dtype = null) => new ArrayFunctionNode(new NDExprScan(NDExprReduceKind.Prod, true, axis, dtype), a);

        /// <summary>
        ///     <c>np.cumulative_sum</c> of an expression, the Array API's <see cref="CumSum"/>: with
        ///     <paramref name="include_initial"/> it starts from 0 and is one longer, so that element i is the sum of what stands before i.
        /// </summary>
        /// <param name="x">The expression.</param>
        /// <param name="axis">The axis to add along. Null is for one axis: this function never makes a row of several, it refuses.</param>
        /// <param name="dtype">The dtype to add in, and the result's; null for the function's own, as in <see cref="CumSum"/>.</param>
        /// <param name="include_initial">Whether a 0 stands before the first sum.</param>
        /// <returns>The node.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="x"/> is null.</exception>
        public static NDExpr CumulativeSum(NDExpr x, int? axis = null, DType dtype = null, bool include_initial = false)
            => new ArrayFunctionNode(new NDExprCumulative(NDExprReduceKind.Sum, axis, dtype, include_initial), x);

        /// <summary><c>np.cumulative_prod</c> of an expression, the Array API's <see cref="CumProd"/>: with
        ///     <paramref name="include_initial"/> it starts from 1 and is one longer.</summary>
        /// <param name="x">The expression.</param>
        /// <param name="axis">The axis to multiply along. Null is for one axis: this function never makes a row of several, it
        ///     refuses.</param>
        /// <param name="dtype">The dtype to multiply in, and the result's; null for the function's own, as in <see cref="CumProd"/>.</param>
        /// <param name="include_initial">Whether a 1 stands before the first product.</param>
        /// <returns>The node.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="x"/> is null.</exception>
        public static NDExpr CumulativeProd(NDExpr x, int? axis = null, DType dtype = null, bool include_initial = false)
            => new ArrayFunctionNode(new NDExprCumulative(NDExprReduceKind.Prod, axis, dtype, include_initial), x);

        /// <summary>
        ///     <c>np.ediff1d</c> of an expression: the differences of its elements in row-major order, whatever its shape, with numbers of
        ///     your own at the ends. <see cref="Diff"/> takes them along an axis.
        /// </summary>
        /// <param name="ary">The expression.</param>
        /// <param name="to_end">What stands behind the differences, a number or several; null for nothing.</param>
        /// <param name="to_begin">What stands before them, or null.</param>
        /// <returns>The node: one dimension, the dtype of <paramref name="ary"/>, which the ends are cast to.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="ary"/> is null.</exception>
        /// <remarks>The evaluation refuses what np.ediff1d refuses: bools, and an end of another kind of number (1.5 beside
        ///     integers).</remarks>
        public static NDExpr Ediff1d(NDExpr ary, NDExpr to_end = null, NDExpr to_begin = null)
            => new ArrayFunctionNode(new NDExprEdiff1d(to_end is not null, to_begin is not null), Given(ary, to_end, to_begin));

        /// <summary>
        ///     <c>np.trapezoid</c> of an expression: the area under it along an axis. The energy of a signal is
        ///     <c>Trapezoid(v * v, t)</c>.
        /// </summary>
        /// <param name="y">The expression: the heights.</param>
        /// <param name="x">Where they stand, a row or an array like <paramref name="y"/>; null for <paramref name="dx"/> apart.</param>
        /// <param name="dx">How far apart they stand when <paramref name="x"/> is null.</param>
        /// <param name="axis">The axis.</param>
        /// <returns>The node: <paramref name="y"/> without the axis.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="y"/> is null.</exception>
        /// <remarks>A statement of its own: both operands are computed into arrays first. float32 heights over float64 positions make
        ///     float64.</remarks>
        public static NDExpr Trapezoid(NDExpr y, NDExpr x = null, double dx = 1.0, int axis = -1) => new ArrayFunctionNode(new NDExprTrapezoid(x is not null, dx, axis), Given(y, x));

        /// <summary>
        ///     <c>np.unwrap</c> of an expression: an angle that jumps by a period where it passes the end of its range, made continuous.
        ///     <c>Unwrap(Angle(signal))</c> is a signal's phase.
        /// </summary>
        /// <param name="p">The expression, of one axis or more.</param>
        /// <param name="discont">The smallest jump to take out; null for half a period, below which it has no effect.</param>
        /// <param name="axis">The axis.</param>
        /// <param name="period">The size of the range; null for 2 pi. An integer keeps integers what they are, any other number makes
        ///     float64 of them.</param>
        /// <returns>The node, shaped like <paramref name="p"/>.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="p"/> is null.</exception>
        /// <remarks>The evaluation refuses what np.unwrap refuses: complex numbers, a period that the integers cannot hold.</remarks>
        public static NDExpr Unwrap(NDExpr p, double? discont = null, int axis = -1, NDExpr period = null)
            => new ArrayFunctionNode(new NDExprUnwrap(discont, axis, period is not null), Given(p, period));

        /// <summary>The operands of a function of which the later ones may be left out.</summary>
        /// <param name="first">The first, which must not: a null one is the node's to refuse.</param>
        /// <param name="others">The others.</param>
        /// <returns>The first and the others that are there.</returns>
        private static NDExpr[] Given(NDExpr first, params NDExpr[] others) => others.Where(operand => operand is not null).Prepend(first).ToArray();

        /// <summary>
        ///     <c>np.diff</c> of an expression: each element less the one before it, <c>Diff(position) / Diff(time)</c>. One element fewer
        ///     along the axis than the expression, unless something is put at its ends.
        /// </summary>
        /// <param name="a">The expression, of one axis or more.</param>
        /// <param name="n">How often: 2 gives the differences of the differences. 0 gives the expression itself.</param>
        /// <param name="axis">The axis.</param>
        /// <param name="prepend">What stands before the first element: a number, which makes the result as long as the expression, or an
        ///     array of the same rank; null for nothing.</param>
        /// <param name="append">What stands behind the last, or null.</param>
        /// <returns>The node.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="a"/> is null.</exception>
        /// <remarks>
        ///     A statement of its own: the expression is computed into an array first. Unsigned integers wrap, and bools give whether two
        ///     neighbours differ. A number at an end is joined to the array as an array of its own dtype: <c>prepend: 0</c> beside
        ///     float32 makes float64, as in NumPy; write <c>prepend: 0f</c>. A negative <paramref name="n"/>, an axis that is not there and an
        ///     expression without axes are refused by the evaluation.
        /// </remarks>
        public static NDExpr Diff(NDExpr a, int n = 1, int axis = -1, NDExpr prepend = null, NDExpr append = null)
            => new ArrayFunctionNode(new NDExprDiff(n, axis, prepend is not null, append is not null), Given(a, prepend, append));
    }
}
