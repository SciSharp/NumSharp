using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Numerics;
using System.Reflection;
using System.Text.RegularExpressions;
using System.Threading;
using AwesomeAssertions.Execution;
using NumSharp.Backends.Iteration;

namespace NumSharp.Tests.Backends.Iterators
{
    /// <summary>
    ///     An expression prints the NumPy statement it stands for (NDExpr.Formula.cs): valid Python, with the brackets Python
    ///     needs and no others, every array and every part that is read twice under a name.
    /// </summary>
    /// <remarks>
    ///     Here the texts are compared as texts. That Python reads them as meant is checked where NumPy runs:
    ///     <c>EvaluateFormulaLiveParityTests</c> of the pythonnet suite evaluates hundreds of them. The printed form of every case
    ///     of the oracle's evaluate corpora (51,735) gave the recorded bytes in NumPy 2.5.4 when the printer was written.
    /// </remarks>
    [TestClass]
    public class NDExprFormulaTests
    {
        private static readonly NDExpr x = NDExpr.Input(0), y = NDExpr.Input(1), z = NDExpr.Input(2), w = NDExpr.Input(3);

        /// <summary>Every factory of <see cref="NDExpr"/> on operands by position, and NumPy's statement for it: the function of
        ///     that name, or for a name NumPy does not have the statement it is documented as.</summary>
        private static readonly (string Factory, NDExpr Expression, string Formula)[] Factories =
        {
            // the operators
            (nameof(NDExpr.Add), NDExpr.Add(x, y), "in0 + in1"), (nameof(NDExpr.Subtract), NDExpr.Subtract(x, y), "in0 - in1"),
            (nameof(NDExpr.Multiply), NDExpr.Multiply(x, y), "in0 * in1"), (nameof(NDExpr.Divide), NDExpr.Divide(x, y), "in0 / in1"),
            (nameof(NDExpr.FloorDivide), NDExpr.FloorDivide(x, y), "in0 // in1"), (nameof(NDExpr.Mod), NDExpr.Mod(x, y), "in0 % in1"),
            (nameof(NDExpr.BitwiseAnd), NDExpr.BitwiseAnd(x, y), "in0 & in1"), (nameof(NDExpr.BitwiseOr), NDExpr.BitwiseOr(x, y), "in0 | in1"),
            (nameof(NDExpr.BitwiseXor), NDExpr.BitwiseXor(x, y), "in0 ^ in1"), (nameof(NDExpr.BitwiseNot), NDExpr.BitwiseNot(x), "~in0"),
            (nameof(NDExpr.LeftShift), NDExpr.LeftShift(x, y), "in0 << in1"), (nameof(NDExpr.RightShift), NDExpr.RightShift(x, y), "in0 >> in1"),
            (nameof(NDExpr.StopGradient), NDExpr.StopGradient(x), "+in0"),
            (nameof(NDExpr.CustomGradient), NDExpr.CustomGradient(x, (x, (g, _) => g)), "+in0"),
            (nameof(NDExpr.MatMul), NDExpr.MatMul(x, y), "np.matmul(in0, in1)"),
            (nameof(NDExpr.Reshape), NDExpr.Reshape(x, 2, 3), "np.reshape(in0, (2, 3))"),
            (nameof(NDExpr.Transpose), NDExpr.Transpose(x, 1, 0), "np.transpose(in0, (1, 0))"),
            (nameof(NDExpr.BroadcastTo), NDExpr.BroadcastTo(x, 2, 3), "np.broadcast_to(in0, (2, 3))"),
            (nameof(NDExpr.Flip), NDExpr.Flip(x, -1), "np.flip(in0, -1)"),
            (nameof(NDExpr.Slice), NDExpr.Slice(x + y, 1, 0, 2), "(in0 + in1)[:, 0:2]"),
            (nameof(NDExpr.Concatenate), NDExpr.Concatenate(1, x, y), "np.concatenate([in0, in1], axis=1)"),
            (nameof(NDExpr.Pick), NDExpr.Pick(x, y), "np.take_along_axis(in0, in1, -1)"),
            (nameof(NDExpr.Negate), NDExpr.Negate(x), "-in0"), (nameof(NDExpr.Positive), NDExpr.Positive(x), "+in0"),
            (nameof(NDExpr.Less), NDExpr.Less(x, y), "in0 < in1"), (nameof(NDExpr.LessEqual), NDExpr.LessEqual(x, y), "in0 <= in1"),
            (nameof(NDExpr.Greater), NDExpr.Greater(x, y), "in0 > in1"), (nameof(NDExpr.GreaterEqual), NDExpr.GreaterEqual(x, y), "in0 >= in1"),
            // functions whose operator would answer something else
            (nameof(NDExpr.Power), NDExpr.Power(x, y), "np.power(in0, in1)"),
            (nameof(NDExpr.Equal), NDExpr.Equal(x, y), "np.equal(in0, in1)"), (nameof(NDExpr.NotEqual), NDExpr.NotEqual(x, y), "np.not_equal(in0, in1)"),
            // two operands
            (nameof(NDExpr.ATan2), NDExpr.ATan2(x, y), "np.arctan2(in0, in1)"), (nameof(NDExpr.Hypot), NDExpr.Hypot(x, y), "np.hypot(in0, in1)"),
            (nameof(NDExpr.CopySign), NDExpr.CopySign(x, y), "np.copysign(in0, in1)"), (nameof(NDExpr.NextAfter), NDExpr.NextAfter(x, y), "np.nextafter(in0, in1)"),
            (nameof(NDExpr.Heaviside), NDExpr.Heaviside(x, y), "np.heaviside(in0, in1)"), (nameof(NDExpr.Fmod), NDExpr.Fmod(x, y), "np.fmod(in0, in1)"),
            (nameof(NDExpr.LogAddExp), NDExpr.LogAddExp(x, y), "np.logaddexp(in0, in1)"), (nameof(NDExpr.LogAddExp2), NDExpr.LogAddExp2(x, y), "np.logaddexp2(in0, in1)"),
            (nameof(NDExpr.Gcd), NDExpr.Gcd(x, y), "np.gcd(in0, in1)"), (nameof(NDExpr.Lcm), NDExpr.Lcm(x, y), "np.lcm(in0, in1)"),
            (nameof(NDExpr.Maximum), NDExpr.Maximum(x, y), "np.maximum(in0, in1)"), (nameof(NDExpr.Minimum), NDExpr.Minimum(x, y), "np.minimum(in0, in1)"),
            (nameof(NDExpr.FMax), NDExpr.FMax(x, y), "np.fmax(in0, in1)"), (nameof(NDExpr.FMin), NDExpr.FMin(x, y), "np.fmin(in0, in1)"),
            (nameof(NDExpr.LogicalAnd), NDExpr.LogicalAnd(x, y), "np.logical_and(in0, in1)"), (nameof(NDExpr.LogicalOr), NDExpr.LogicalOr(x, y), "np.logical_or(in0, in1)"),
            (nameof(NDExpr.LogicalXor), NDExpr.LogicalXor(x, y), "np.logical_xor(in0, in1)"), (nameof(NDExpr.LogicalNot), NDExpr.LogicalNot(x), "np.logical_not(in0)"),
            // one operand
            (nameof(NDExpr.Abs), NDExpr.Abs(x), "np.abs(in0)"), (nameof(NDExpr.Fabs), NDExpr.Fabs(x), "np.fabs(in0)"), (nameof(NDExpr.Sign), NDExpr.Sign(x), "np.sign(in0)"),
            (nameof(NDExpr.SignBit), NDExpr.SignBit(x), "np.signbit(in0)"), (nameof(NDExpr.Spacing), NDExpr.Spacing(x), "np.spacing(in0)"),
            (nameof(NDExpr.Sqrt), NDExpr.Sqrt(x), "np.sqrt(in0)"), (nameof(NDExpr.Cbrt), NDExpr.Cbrt(x), "np.cbrt(in0)"), (nameof(NDExpr.Square), NDExpr.Square(x), "np.square(in0)"),
            (nameof(NDExpr.Reciprocal), NDExpr.Reciprocal(x), "np.reciprocal(in0)"), (nameof(NDExpr.Exp), NDExpr.Exp(x), "np.exp(in0)"),
            (nameof(NDExpr.Exp2), NDExpr.Exp2(x), "np.exp2(in0)"), (nameof(NDExpr.Expm1), NDExpr.Expm1(x), "np.expm1(in0)"), (nameof(NDExpr.Log), NDExpr.Log(x), "np.log(in0)"),
            (nameof(NDExpr.Log2), NDExpr.Log2(x), "np.log2(in0)"), (nameof(NDExpr.Log10), NDExpr.Log10(x), "np.log10(in0)"), (nameof(NDExpr.Log1p), NDExpr.Log1p(x), "np.log1p(in0)"),
            (nameof(NDExpr.Sin), NDExpr.Sin(x), "np.sin(in0)"), (nameof(NDExpr.Cos), NDExpr.Cos(x), "np.cos(in0)"), (nameof(NDExpr.Tan), NDExpr.Tan(x), "np.tan(in0)"),
            (nameof(NDExpr.ASin), NDExpr.ASin(x), "np.arcsin(in0)"), (nameof(NDExpr.ACos), NDExpr.ACos(x), "np.arccos(in0)"), (nameof(NDExpr.ATan), NDExpr.ATan(x), "np.arctan(in0)"),
            (nameof(NDExpr.Sinh), NDExpr.Sinh(x), "np.sinh(in0)"), (nameof(NDExpr.Cosh), NDExpr.Cosh(x), "np.cosh(in0)"), (nameof(NDExpr.Tanh), NDExpr.Tanh(x), "np.tanh(in0)"),
            (nameof(NDExpr.Asinh), NDExpr.Asinh(x), "np.arcsinh(in0)"), (nameof(NDExpr.Acosh), NDExpr.Acosh(x), "np.arccosh(in0)"), (nameof(NDExpr.Atanh), NDExpr.Atanh(x), "np.arctanh(in0)"),
            (nameof(NDExpr.Deg2Rad), NDExpr.Deg2Rad(x), "np.deg2rad(in0)"), (nameof(NDExpr.Rad2Deg), NDExpr.Rad2Deg(x), "np.rad2deg(in0)"),
            (nameof(NDExpr.Floor), NDExpr.Floor(x), "np.floor(in0)"), (nameof(NDExpr.Ceil), NDExpr.Ceil(x), "np.ceil(in0)"), (nameof(NDExpr.Truncate), NDExpr.Truncate(x), "np.trunc(in0)"),
            (nameof(NDExpr.Rint), NDExpr.Rint(x), "np.rint(in0)"), (nameof(NDExpr.Round), NDExpr.Round(x), "np.round(in0)"), (nameof(NDExpr.Round), NDExpr.Round(x, -2), "np.round(in0, -2)"),
            (nameof(NDExpr.IsNaN), NDExpr.IsNaN(x), "np.isnan(in0)"), (nameof(NDExpr.IsInf), NDExpr.IsInf(x), "np.isinf(in0)"), (nameof(NDExpr.IsFinite), NDExpr.IsFinite(x), "np.isfinite(in0)"),
            (nameof(NDExpr.IsPosInf), NDExpr.IsPosInf(x), "np.isposinf(in0)"), (nameof(NDExpr.IsNegInf), NDExpr.IsNegInf(x), "np.isneginf(in0)"),
            (nameof(NDExpr.Real), NDExpr.Real(x), "np.real(in0)"), (nameof(NDExpr.Imag), NDExpr.Imag(x), "np.imag(in0)"), (nameof(NDExpr.Angle), NDExpr.Angle(x), "np.angle(in0)"),
            (nameof(NDExpr.Conjugate), NDExpr.Conjugate(x), "np.conjugate(in0)"), (nameof(NDExpr.Conj), NDExpr.Conj(x), "np.conjugate(in0)"),
            (nameof(NDExpr.BitwiseCount), NDExpr.BitwiseCount(x), "np.bitwise_count(in0)"), (nameof(NDExpr.Cast), NDExpr.Cast(x, np.float32), "in0.astype(np.float32)"),
            // functions that other nodes compute, and np.isin
            (nameof(NDExpr.Sinc), NDExpr.Sinc(x), "np.sinc(in0)"), (nameof(NDExpr.I0), NDExpr.I0(x), "np.i0(in0)"), (nameof(NDExpr.Fix), NDExpr.Fix(x), "np.trunc(in0)"),
            (nameof(NDExpr.IsReal), NDExpr.IsReal(x), "np.isreal(in0)"), (nameof(NDExpr.IsComplex), NDExpr.IsComplex(x), "np.iscomplex(in0)"),
            (nameof(NDExpr.FloatPower), NDExpr.FloatPower(x, y), "np.float_power(in0, in1)"), (nameof(NDExpr.Ldexp), NDExpr.Ldexp(x, y), "np.ldexp(in0, in1)"),
            (nameof(NDExpr.Divmod), NDExpr.Divmod(x, y).Quotient, "in0 // in1"), (nameof(NDExpr.Divmod), NDExpr.Divmod(x, y).Remainder, "in0 % in1"),
            (nameof(NDExpr.Modf), NDExpr.Modf(x).Fractional, "np.modf(in0)[0]"), (nameof(NDExpr.Modf), NDExpr.Modf(x).Integral, "np.modf(in0)[1]"),
            (nameof(NDExpr.Frexp), NDExpr.Frexp(x).Mantissa, "np.frexp(in0)[0]"), (nameof(NDExpr.Frexp), NDExpr.Frexp(x).Exponent, "np.frexp(in0)[1]"),
            (nameof(NDExpr.NanToNum), NDExpr.NanToNum(x), "np.nan_to_num(in0)"), (nameof(NDExpr.NanToNum), NDExpr.NanToNum(x, y, z, w), "np.nan_to_num(in0, nan=in1, posinf=in2, neginf=in3)"),
            (nameof(NDExpr.NanToNum), NDExpr.NanToNum(x, neginf: -1), "np.nan_to_num(in0, neginf=-1)"),
            (nameof(NDExpr.Complex), NDExpr.Complex(x, y), "np.vectorize(complex, otypes=[complex])(in0, in1)"),
            (nameof(NDExpr.IsIn), NDExpr.IsIn(x, y), "np.isin(in0, in1)"), (nameof(NDExpr.IsIn), NDExpr.IsIn(x, y, true, true, "sort"), "np.isin(in0, in1, assume_unique=True, invert=True, kind='sort')"),
            // choices
            (nameof(NDExpr.Where), NDExpr.Where(x, y, z), "np.where(in0, in1, in2)"), (nameof(NDExpr.Clip), NDExpr.Clip(x, y, z), "np.clip(in0, in1, in2)"),
            (nameof(NDExpr.Clip), NDExpr.Clip(x, null, z), "np.clip(in0, None, in2)"), (nameof(NDExpr.Clip), NDExpr.Clip(x), "np.clip(in0, None, None)"),
            (nameof(NDExpr.Select), NDExpr.Select(new[] { x, y }, new[] { z, w }), "np.select([in0, in1], [in2, in3], 0)"),
            // text
            (nameof(NDExpr.StrLen), NDExpr.StrLen(x), "np.strings.str_len(in0)"), (nameof(NDExpr.IsAlpha), NDExpr.IsAlpha(x), "np.strings.isalpha(in0)"),
            (nameof(NDExpr.IsDigit), NDExpr.IsDigit(x), "np.strings.isdigit(in0)"), (nameof(NDExpr.IsSpace), NDExpr.IsSpace(x), "np.strings.isspace(in0)"),
            (nameof(NDExpr.IsAlnum), NDExpr.IsAlnum(x), "np.strings.isalnum(in0)"), (nameof(NDExpr.IsLower), NDExpr.IsLower(x), "np.strings.islower(in0)"),
            (nameof(NDExpr.IsUpper), NDExpr.IsUpper(x), "np.strings.isupper(in0)"), (nameof(NDExpr.IsTitle), NDExpr.IsTitle(x), "np.strings.istitle(in0)"),
            (nameof(NDExpr.IsDecimal), NDExpr.IsDecimal(x), "np.strings.isdecimal(in0)"), (nameof(NDExpr.IsNumeric), NDExpr.IsNumeric(x), "np.strings.isnumeric(in0)"),
            (nameof(NDExpr.Find), NDExpr.Find(x, y), "np.strings.find(in0, in1)"), (nameof(NDExpr.RFind), NDExpr.RFind(x, y, 1), "np.strings.rfind(in0, in1, start=1)"),
            (nameof(NDExpr.Index), NDExpr.Index(x, y, 1, z), "np.strings.index(in0, in1, start=1, end=in2)"), (nameof(NDExpr.RIndex), NDExpr.RIndex(x, y), "np.strings.rindex(in0, in1)"),
            (nameof(NDExpr.Count), NDExpr.Count(x, y), "np.strings.count(in0, in1)"), (nameof(NDExpr.StartsWith), NDExpr.StartsWith(x, y), "np.strings.startswith(in0, in1)"),
            (nameof(NDExpr.EndsWith), NDExpr.EndsWith(x, y, 0, -1), "np.strings.endswith(in0, in1, start=0, end=-1)"),
            // reductions
            (nameof(NDExpr.Sum), NDExpr.Sum(x), "np.sum(in0)"), (nameof(NDExpr.Prod), NDExpr.Prod(x), "np.prod(in0)"), (nameof(NDExpr.Mean), NDExpr.Mean(x), "np.mean(in0)"),
            (nameof(NDExpr.Var), NDExpr.Var(x), "np.var(in0)"), (nameof(NDExpr.Std), NDExpr.Std(x), "np.std(in0)"), (nameof(NDExpr.Ptp), NDExpr.Ptp(x), "np.ptp(in0)"),
            (nameof(NDExpr.Any), NDExpr.Any(x), "np.any(in0)"), (nameof(NDExpr.All), NDExpr.All(x), "np.all(in0)"),
            (nameof(NDExpr.CountNonzero), NDExpr.CountNonzero(x), "np.count_nonzero(in0)"),
            (nameof(NDExpr.ArgMax), NDExpr.ArgMax(x), "np.argmax(in0)"), (nameof(NDExpr.ArgMin), NDExpr.ArgMin(x), "np.argmin(in0)"),
            (nameof(NDExpr.NanSum), NDExpr.NanSum(x), "np.nansum(in0)"), (nameof(NDExpr.NanProd), NDExpr.NanProd(x), "np.nanprod(in0)"),
            (nameof(NDExpr.NanMean), NDExpr.NanMean(x), "np.nanmean(in0)"), (nameof(NDExpr.NanMin), NDExpr.NanMin(x), "np.nanmin(in0)"), (nameof(NDExpr.NanMax), NDExpr.NanMax(x), "np.nanmax(in0)"),
            (nameof(NDExpr.Average), NDExpr.Average(x), "np.average(in0)"), (nameof(NDExpr.Average), NDExpr.Average(x, 1, y), "np.average(in0, axis=1, weights=in1)"),
            (nameof(NDExpr.Max), NDExpr.Max(x), "np.max(in0)"), (nameof(NDExpr.Max), NDExpr.Max(x, y), "np.maximum(in0, in1)"),
            (nameof(NDExpr.Min), NDExpr.Min(x), "np.min(in0)"), (nameof(NDExpr.Min), NDExpr.Min(x, y), "np.minimum(in0, in1)"),
            (nameof(NDExpr.NanVar), NDExpr.NanVar(x, 1, ddof: 1), "np.nanvar(in0, axis=1, ddof=1)"), (nameof(NDExpr.NanStd), NDExpr.NanStd(x), "np.nanstd(in0)"),
            (nameof(NDExpr.NanArgMax), NDExpr.NanArgMax(x), "np.nanargmax(in0)"), (nameof(NDExpr.NanArgMin), NDExpr.NanArgMin(x, 0), "np.nanargmin(in0, axis=0)"),
            (nameof(NDExpr.Median), NDExpr.Median(x, (0, 2)), "np.median(in0, axis=(0, 2))"), (nameof(NDExpr.NanMedian), NDExpr.NanMedian(x, keepdims: true), "np.nanmedian(in0, keepdims=True)"),
            (nameof(NDExpr.Percentile), NDExpr.Percentile(x, 50), "np.percentile(in0, 50)"), (nameof(NDExpr.Percentile), NDExpr.Percentile(x, y, 1, "lower", true), "np.percentile(in0, in1, axis=1, method='lower', keepdims=True)"),
            (nameof(NDExpr.Quantile), NDExpr.Quantile(x, 0.5, method: "inverted_cdf", weights: y), "np.quantile(in0, 0.5, method='inverted_cdf', weights=in1)"),
            (nameof(NDExpr.NanPercentile), NDExpr.NanPercentile(x, 5.0), "np.nanpercentile(in0, 5.0)"), (nameof(NDExpr.NanQuantile), NDExpr.NanQuantile(x, y), "np.nanquantile(in0, in1)"),
            // running totals, differences, positions
            (nameof(NDExpr.Scan), NDExpr.Scan(NDExpr.Prev * x + y, z, 0), "NDExpr.Scan(NDExpr.Prev * in0 + in1, in2, axis=0)"), (nameof(NDExpr.Shift), NDExpr.Shift(x + y, -1), "NDExpr.Shift(in0 + in1, -1)"),
            (nameof(NDExpr.CumSum), NDExpr.CumSum(x * y, 0), "np.cumsum(in0 * in1, axis=0)"), (nameof(NDExpr.CumProd), NDExpr.CumProd(x, dtype: np.float32), "np.cumprod(in0, dtype=np.float32)"),
            (nameof(NDExpr.NanCumSum), NDExpr.NanCumSum(x), "np.nancumsum(in0)"), (nameof(NDExpr.NanCumProd), NDExpr.NanCumProd(x, -1), "np.nancumprod(in0, axis=-1)"),
            (nameof(NDExpr.Diff), NDExpr.Diff(x), "np.diff(in0)"), (nameof(NDExpr.Diff), NDExpr.Diff(x, 2, 0, y, 1), "np.diff(in0, n=2, axis=0, prepend=in1, append=1)"), (nameof(NDExpr.Diff), NDExpr.Diff(x, append: y), "np.diff(in0, append=in1)"),
            (nameof(NDExpr.Diff), NDExpr.Diff(x, prepend: 1.5f, append: (short)2), "np.diff(in0, prepend=np.float32(1.5), append=np.int16(2))"),
            (nameof(NDExpr.CumulativeSum), NDExpr.CumulativeSum(x, include_initial: true), "np.cumulative_sum(in0, include_initial=True)"), (nameof(NDExpr.CumulativeProd), NDExpr.CumulativeProd(x, 1, np.int32), "np.cumulative_prod(in0, axis=1, dtype=np.int32)"),
            (nameof(NDExpr.Ediff1d), NDExpr.Ediff1d(x), "np.ediff1d(in0)"), (nameof(NDExpr.Ediff1d), NDExpr.Ediff1d(x, 1, y), "np.ediff1d(in0, to_end=1, to_begin=in1)"),
            (nameof(NDExpr.Trapezoid), NDExpr.Trapezoid(x * x, y), "np.trapezoid(in0 * in0, x=in1)"), (nameof(NDExpr.Trapezoid), NDExpr.Trapezoid(x, dx: 0.5, axis: 0), "np.trapezoid(in0, dx=0.5, axis=0)"),
            (nameof(NDExpr.Unwrap), NDExpr.Unwrap(x), "np.unwrap(in0)"), (nameof(NDExpr.Unwrap), NDExpr.Unwrap(x, 2, 0, 360), "np.unwrap(in0, discont=2.0, axis=0, period=360)"), (nameof(NDExpr.Unwrap), NDExpr.Unwrap(x, period: 4f), "np.unwrap(in0, period=4.0)"),
            (nameof(NDExpr.Take), NDExpr.Take(x, y), "np.take(in0, in1)"), (nameof(NDExpr.Take), NDExpr.Take(x, y, 1, "clip"), "np.take(in0, in1, axis=1, mode='clip')"),
            // what NumPy spells out
            (nameof(NDExpr.If), NDExpr.If(x, y, z), "np.where(in0, in1, in2)"), (nameof(NDExpr.IfNot), NDExpr.IfNot(x, y, z), "np.where(in0, in2, in1)"),
            (nameof(NDExpr.When), NDExpr.When(x, y), "np.where(in0, in1, 0)"), (nameof(NDExpr.Unless), NDExpr.Unless(x, y), "np.where(in0, 0, in1)"),
            (nameof(NDExpr.Switch), NDExpr.Switch(x, (y, z), (w, x)), "np.where(in1, in2, np.where(in3, in0, in0))"),
            (nameof(NDExpr.Mux), NDExpr.Mux(x, y, z), "np.where(np.equal(in0, 0), in1, np.where(np.equal(in0, 1), in2, 0))"),
            (nameof(NDExpr.Bucketize), NDExpr.Bucketize(x, y, z), "0 + np.where(in0 >= in1, 1, 0) + np.where(in0 >= in2, 1, 0)"),
            (nameof(NDExpr.ClampMin), NDExpr.ClampMin(x, y), "np.maximum(in0, in1)"), (nameof(NDExpr.ClampMax), NDExpr.ClampMax(x, y), "np.minimum(in0, in1)"),
            (nameof(NDExpr.Clamp), NDExpr.Clamp(x, y, z), "np.minimum(np.maximum(in0, in1), in2)"), (nameof(NDExpr.Saturate), NDExpr.Saturate(x), "np.minimum(np.maximum(in0, 0.0), 1.0)"),
            (nameof(NDExpr.NanTo), NDExpr.NanTo(x, y), "np.where(np.isnan(in0), in1, in0)"), (nameof(NDExpr.Coalesce), NDExpr.Coalesce(x, y), "np.where(np.isfinite(in0), in0, in1)"),
            (nameof(NDExpr.Relu), NDExpr.Relu(x), "np.maximum(in0, 0)"), (nameof(NDExpr.LeakyRelu), NDExpr.LeakyRelu(x, y), "np.where(in0 > 0.0, in0, in0 * in1)"),
            (nameof(NDExpr.Elu), NDExpr.Elu(x, y), "np.where(in0 > 0.0, in0, in1 * (np.exp(in0) - 1.0))"), (nameof(NDExpr.Sigmoid), NDExpr.Sigmoid(x), "1.0 / (1.0 + np.exp(-in0))"),
            (nameof(NDExpr.Swish), NDExpr.Swish(x), "in0 * (1.0 / (1.0 + np.exp(-in0)))"),
            (nameof(NDExpr.Softplus), NDExpr.Softplus(x), "np.maximum(in0, 0.0) + np.log(1.0 + np.exp(-np.abs(in0)))"),
            (nameof(NDExpr.Gelu), NDExpr.Gelu(x), "0.5 * in0 * (1.0 + np.tanh(0.7978845608028654 * (in0 + 0.044715 * in0 * in0 * in0)))"),
            (nameof(NDExpr.HardSigmoid), NDExpr.HardSigmoid(x), "np.minimum(np.maximum(in0 / 6.0 + 0.5, 0.0), 1.0)"), (nameof(NDExpr.Step), NDExpr.Step(x), "np.where(in0 > 0.0, 1, 0)"),
            (nameof(NDExpr.Nand), NDExpr.Nand(x, y), "np.logical_not(in0 & in1)"), (nameof(NDExpr.Nor), NDExpr.Nor(x, y), "np.logical_not(in0 | in1)"),
            (nameof(NDExpr.Xnor), NDExpr.Xnor(x, y), "np.logical_not(in0 ^ in1)"), (nameof(NDExpr.Implies), NDExpr.Implies(x, y), "np.logical_not(in0) | in1"),
            (nameof(NDExpr.Majority3), NDExpr.Majority3(x, y, z), "in0 & in1 | in0 & in2 | in1 & in2"),
            (nameof(NDExpr.IsPositive), NDExpr.IsPositive(x), "in0 > 0.0"), (nameof(NDExpr.IsNegative), NDExpr.IsNegative(x), "in0 < 0.0"),
            (nameof(NDExpr.IsInteger), NDExpr.IsInteger(x), "np.equal(np.floor(in0), in0)"),
            (nameof(NDExpr.IsClose), NDExpr.IsClose(x, y, z, w), "np.isclose(in0, in1, rtol=in2, atol=in3)"), (nameof(NDExpr.IsClose), NDExpr.IsClose(x, 0.1), "np.isclose(in0, 0.1)"),
            (nameof(NDExpr.IsClose), NDExpr.IsClose(x, y, 1e-5, 0, equal_nan: true), "np.isclose(in0, in1, atol=0, equal_nan=True)"),
            (nameof(NDExpr.SameSign), NDExpr.SameSign(x, y), "np.equal(in0 < 0.0, in1 < 0.0)"), (nameof(NDExpr.Between), NDExpr.Between(x, y, z), "(in0 >= in1) & (in0 <= in2)"),
            (nameof(NDExpr.Cmp), NDExpr.Cmp(x, y), "np.where(in0 > in1, 1, np.where(in0 < in1, -1, 0))"),
            (nameof(NDExpr.StepToward), NDExpr.StepToward(x, y, z), "in0 + np.minimum(np.maximum(in1 - in0, -in2), in2)"),
            (nameof(NDExpr.MaxMagnitude), NDExpr.MaxMagnitude(x, y), "np.where(np.abs(in0) >= np.abs(in1), in0, in1)"),
            (nameof(NDExpr.Median3), NDExpr.Median3(x, y, z), "np.maximum(np.minimum(in0, in1), np.minimum(np.maximum(in0, in1), in2))"),
            (nameof(NDExpr.Threshold), NDExpr.Threshold(x, y, z), "np.where(in0 > in1, in0, in2)"), (nameof(NDExpr.Lerp), NDExpr.Lerp(x, y, z), "in0 + (in1 - in0) * in2"),
            // leaves
            (nameof(NDExpr.Input), NDExpr.Input(12), "in12"), (nameof(NDExpr.Const), NDExpr.Const(2.5), "2.5"), (nameof(NDExpr.Arr), NDExpr.Arr(np.arange(3)), "a0"),
            (nameof(NDExpr.Call), NDExpr.Call(System.Math.Sqrt, x), "Math.Sqrt(in0)"),
        };

        /// <summary>Runs one assertion per row and reports every row that differs.</summary>
        /// <param name="rows">What each row is about, its expression and its text.</param>
        private static void Prints(params (string What, NDExpr Expression, string Formula)[] rows)
        {
            using var scope = new AssertionScope();
            foreach (var (what, expression, formula) in rows)
                expression.ToString().Should().Be(formula, "of {0}", what);
        }

        /// <summary>Every factory prints NumPy's function of the name, or the statement it is documented as.</summary>
        [TestMethod]
        public void EveryFactory_PrintsNumPysStatement() => Prints(Factories);

        /// <summary>The table above misses no factory, the ones that give several expressions included: a new one says here what it
        ///     is in NumPy.</summary>
        [TestMethod]
        public void EveryFactory_IsInTheTable()
        {
            static bool MakesExpressions(Type type) => typeof(NDExpr).IsAssignableFrom(type) || type.IsGenericType && type.GetGenericArguments().Any(MakesExpressions);

            var factories = typeof(NDExpr).GetMethods(BindingFlags.Public | BindingFlags.Static).Where(m => !m.IsSpecialName && MakesExpressions(m.ReturnType)).Select(m => m.Name).Distinct().ToArray();
            factories.Should().Contain("Modf", "a pair of expressions counts");
            factories.Except(Factories.Select(row => row.Factory)).Should().BeEmpty();
        }

        /// <summary>Every function a text names is one of NumPy's, by the name it has there: each exists on <see cref="np"/>, whose
        ///     names are NumPy's.</summary>
        [TestMethod]
        public void EveryFunction_HasItsNameInNumPy()
        {
            var names = Factories.SelectMany(row => Regex.Matches(row.Formula, @"np\.([a-z_0-9.]+)\(").Select(m => m.Groups[1].Value)).Distinct().ToArray();
            names.Should().HaveCountGreaterThan(90, "the texts name the functions");
            using var scope = new AssertionScope();
            foreach (string name in names)
            {
                var (type, member) = name.StartsWith("strings.") ? (typeof(np.strings), name["strings.".Length..]) : (typeof(np), name);
                type.GetMember(member, BindingFlags.Public | BindingFlags.Static | BindingFlags.Instance).Should().NotBeEmpty("np.{0} is a function of NumPy", name);
            }
        }

        /// <summary>
        ///     Brackets stand where Python would read another tree without them: a looser operator inside a tighter one, the right
        ///     side of an operator of the same binding, comparisons beside each other, a sum that is cast. The orders of binding
        ///     are <c>| ^ &amp; &lt;&lt; + * -x</c> and the calls, comparisons looser than all.
        /// </summary>
        [TestMethod]
        public void Brackets_StandWherePythonNeedsThem() => Prints(
            ("a sum in a product", (x + y) * z, "(in0 + in1) * in2"), ("a product in a sum", x + y * z, "in0 + in1 * in2"),
            ("a difference from the left", x - y - z, "in0 - in1 - in2"), ("a difference from the right", x - (y - z), "in0 - (in1 - in2)"),
            ("a sum from the right rounds differently", x + (y + z), "in0 + (in1 + in2)"), ("quotients from the left", x / y / z, "in0 / in1 / in2"),
            ("a quotient by a quotient", x / (y / z), "in0 / (in1 / in2)"), ("a remainder of a product", x * y % z, "in0 * in1 % in2"), ("a product of a remainder", x * (y % z), "in0 * (in1 % in2)"),
            ("floor division", NDExpr.FloorDivide(x + y, NDExpr.FloorDivide(y, z)), "(in0 + in1) // (in1 // in2)"),
            ("bits of a comparison", (x > y) & (y > z), "(in0 > in1) & (in1 > in2)"), ("and in or", x & y | z & w, "in0 & in1 | in2 & in3"),
            ("or in and", (x | y) & (z | w), "(in0 | in1) & (in2 | in3)"), ("xor between them", x & y ^ z | w, "in0 & in1 ^ in2 | in3"), ("xor of an or", x ^ (y | z), "in0 ^ (in1 | in2)"),
            ("a shift of a sum", (x + y) << z, "in0 + in1 << in2"), ("a sum of a shift", x + (y << z), "in0 + (in1 << in2)"), ("a shift by a shift", x << (y >> z), "in0 << (in1 >> in2)"),
            ("shifts from the left", x << y >> z, "in0 << in1 >> in2"), ("bits of a shift", x & y << z, "in0 & in1 << in2"),
            ("a negated sum", -(x + y), "-(in0 + in1)"), ("a negated product", -(x * y), "-(in0 * in1)"), ("a product of a sign", -x * y, "-in0 * in1"), ("a product with a sign", x * -y, "in0 * -in1"),
            ("two signs", -(-x), "--in0"), ("three kinds of signs", ~+-x, "~+-in0"), ("a sign of a call", -NDExpr.Exp(x), "-np.exp(in0)"), ("a sign less a sign", x - -y, "in0 - -in1"),
            ("a comparison of comparisons", (x > y) == (y > z), "(in0 > in1) == (in1 > in2)"), ("a comparison of sums", x + y > z - w, "in0 + in1 > in2 - in3"),
            ("a comparison is no chain", (x < y) < z, "(in0 < in1) < in2"), ("nor on the right", x < (y < z), "in0 < (in1 < in2)"), ("a comparison of functions", NDExpr.Equal(x, y) == z, "np.equal(in0, in1) == in2"),
            ("a sum of comparisons", (x > y) + (y > z), "(in0 > in1) + (in1 > in2)"), ("a sign of a comparison", ~(x > y), "~(in0 > in1)"),
            ("arguments need none", NDExpr.Where(x > y, x + y, -z), "np.where(in0 > in1, in0 + in1, -in2)"),
            ("a sum that is cast", NDExpr.Cast(x + y, np.float32) * z, "(in0 + in1).astype(np.float32) * in2"), ("a sign that is cast", NDExpr.Cast(-x, np.int8), "(-in0).astype(np.int8)"),
            ("a call that is cast", NDExpr.Cast(NDExpr.Exp(x), np.float32), "np.exp(in0).astype(np.float32)"), ("a cast that is cast", NDExpr.Cast(NDExpr.Cast(x, np.int8), np.@bool), "in0.astype(np.int8).astype(np.bool)"),
            ("a negative number", x * -2, "in0 * -2"), ("a negative number that is subtracted", x - -2.5, "in0 - -2.5"), ("a negative base", NDExpr.Power(-2, x), "np.power(-2, in0)"),
            ("a negative complex number", x * new Complex(-1, -2), "in0 * (-1-2j)"), ("one without a real part", x * new Complex(0, -2), "in0 * -2j"));

        /// <summary>
        ///     A C# number prints as the Python number it is in an expression, digit for digit. The types that have a dtype of their
        ///     own (half, char, decimal) print with it.
        /// </summary>
        [TestMethod]
        public void Literals_ArePythons() => Prints(
            ("an int", x + 3, "in0 + 3"), ("a long", x + long.MinValue, "in0 + -9223372036854775808"), ("a ulong", x + ulong.MaxValue, "in0 + 18446744073709551615"), ("a byte", x + (byte)200, "in0 + 200"),
            ("a bool", x + true, "in0 + True"), ("false", x + false, "in0 + False"), ("a whole double", x + 2.0, "in0 + 2.0"), ("negative zero", x + -0.0, "in0 + -0.0"), ("the shortest digits", x + 0.1, "in0 + 0.1"),
            ("small", x + 1e-7, "in0 + 1e-07"), ("large", x + 1e300, "in0 + 1e+300"), ("where the exponent starts", x + 1e16, "in0 + 1e+16"), ("and below", x + 1e15, "in0 + 1000000000000000.0"),
            ("the smallest", x + double.Epsilon, "in0 + 5e-324"), ("NaN", x + double.NaN, "in0 + np.nan"), ("infinity", x + double.PositiveInfinity, "in0 + np.inf"), ("minus infinity", x - double.NegativeInfinity, "in0 - -np.inf"),
            ("complex", x + new Complex(1, -2), "in0 + (1-2j)"), ("imaginary", x + new Complex(0, 1), "in0 + 1j"), ("a complex zero with a sign", x + new Complex(-0.0, 1), "in0 + complex(-0.0, 1.0)"),
            ("a complex NaN", x + new Complex(double.NaN, double.PositiveInfinity), "in0 + complex(np.nan, np.inf)"),
            ("a half", x + (Half)0.1, "in0 + np.float16(0.1)"), ("a char", x + 'a', "in0 + np.uint16(97)"), ("a decimal", x + 1.10m, "in0 + Decimal('1.10')"));

        /// <summary>
        ///     A C# <c>float</c> or a short integer has a width that a ufunc sees, and the text gives it the same one:
        ///     <c>uint8 / 255f</c> is float32, where Python's <c>uint8 / 255.0</c> is float64. Among numbers alone each has the type it was
        ///     written in, Python's own none but Python's. To np.where, np.select and the bounds of np.clip every number is Python's, and to a
        ///     comparison with an array.
        /// </summary>
        [TestMethod]
        public void NumbersOfOtherWidths_KeepThem() => Prints(
            ("a float beside an operand", x / 255f, "in0 / np.float32(255.0)"), ("on the left", 0.1f * x, "np.float32(0.1) * in0"), ("in a function", NDExpr.Hypot(x, 0.5f), "np.hypot(in0, np.float32(0.5))"),
            ("in np.maximum", NDExpr.Maximum(x, 0.5f), "np.maximum(in0, np.float32(0.5))"), ("a short integer beside an operand adopts its dtype", x * (short)3, "in0 * 3"), ("a byte", x + (byte)200, "in0 + 200"),
            ("a float alone", x * NDExpr.Sqrt(0.5f), "in0 * np.sqrt(np.float32(0.5))"), ("a short alone", NDExpr.Sqrt((short)4), "np.sqrt(np.int16(4))"), ("a sign", -NDExpr.Const(0.5f), "np.negative(np.float32(0.5))"),
            ("two floats", NDExpr.Const(1.5f) * 0.5f, "np.multiply(np.float32(1.5), np.float32(0.5))"), ("a float and an int", NDExpr.Const(1.5f) * 2, "np.multiply(np.float32(1.5), 2)"),
            ("a short and a bool", NDExpr.Const((short)5) + true, "np.add(np.int16(5), True)"), ("a uint and a double", NDExpr.Const(5u) * 0.5, "np.multiply(np.uint32(5), 0.5)"), ("a short and a half", NDExpr.Const((short)5) + (Half)0.5, "np.int16(5) + np.float16(0.5)"),
            ("a small ulong", NDExpr.Sqrt(5UL), "np.sqrt(np.uint64(5))"), ("a ulong past int64", NDExpr.Const((short)5) + ulong.MaxValue, "np.add(np.int16(5), np.uint64(18446744073709551615))"), ("and alone", NDExpr.Sqrt(ulong.MaxValue), "np.sqrt(np.uint64(18446744073709551615))"),
            ("a comparison", x > 0.1f, "in0 > 0.10000000149011612"), ("of numbers", NDExpr.Const(0.1f) < 0.1, "np.less(np.float32(0.1), 0.1)"), ("a float that is clipped", NDExpr.Clip(0.5f, 0, 1f), "np.clip(np.float32(0.5), 0, 1.0)"), ("np.where", NDExpr.Where(x, 0.5f, y), "np.where(in0, 0.5, in1)"),
            ("np.clip", NDExpr.Clip(x, 0f, 255f), "np.clip(in0, 0.0, 255.0)"), ("np.select", NDExpr.Select(new[] { x }, new[] { y }, 0.5f), "np.select([in0], [in1], 0.5)"),
            ("a cast", NDExpr.Cast(0.1f, "U9"), "np.asarray(np.float32(0.1)).astype(np.dtype('<U9'))"), ("np.round", NDExpr.Round(0.25f, 1), "np.round(np.float32(0.25), 1)"), ("a reduction", NDExpr.Sum(0.5f), "np.sum(np.float32(0.5))"),
            ("a keyword, which is cast", NDExpr.Sum(x, 0, initial: 0.5f), "np.sum(in0, axis=0, initial=0.5)"), ("the number itself", NDExpr.Const(0.1f), "np.float32(0.1)"));

        /// <summary>
        ///     An operator over numbers alone is written as its function. Python would compute it itself, and its result is a number
        ///     that adopts another's dtype, where NumPy's function gives a scalar with one: <c>float32 * -0.5</c> is float32,
        ///     <c>float32 * np.negative(0.5)</c> float64.
        /// </summary>
        /// <remarks>A cast is written through <c>np.asarray</c>, because a Python number has no astype and <c>np.int8(300)</c>
        ///     raises, where a cast wraps.</remarks>
        [TestMethod]
        public void NumbersAlone_AreNumPysToCompute() => Prints(
            ("a sum", NDExpr.Const(1) + 2, "np.add(1, 2)"), ("a difference", NDExpr.Const(1) - 2, "np.subtract(1, 2)"), ("a product", NDExpr.Const(2.5) * 2, "np.multiply(2.5, 2)"), ("a quotient", NDExpr.Const(1) / 2, "np.divide(1, 2)"),
            ("a floor division", NDExpr.FloorDivide(1, 2), "np.floor_divide(1, 2)"), ("a remainder", NDExpr.Const(1) % 2, "np.remainder(1, 2)"),
            ("bits", NDExpr.Const(1) & 2, "np.bitwise_and(1, 2)"), ("either", NDExpr.Const(1) | 2, "np.bitwise_or(1, 2)"), ("one of them", NDExpr.Const(1) ^ 2, "np.bitwise_xor(1, 2)"),
            ("a shift", NDExpr.Const(1) << 2, "np.left_shift(1, 2)"), ("a shift to the right", NDExpr.Const(8) >> 2, "np.right_shift(8, 2)"),
            ("a sign", -NDExpr.Const(0.5) * x, "np.negative(0.5) * in0"), ("a plus", +NDExpr.Const(0.5), "np.positive(0.5)"), ("a complement", ~NDExpr.Const(true), "np.invert(True)"),
            ("comparisons", (NDExpr.Const(1) < 2) & (NDExpr.Const(1) <= 2) & (NDExpr.Const(1) > 2) & (NDExpr.Const(1) >= 2) & (NDExpr.Const(1) == 2) & (NDExpr.Const(1) != 2),
                "np.less(1, 2) & np.less_equal(1, 2) & np.greater(1, 2) & np.greater_equal(1, 2) & np.equal(1, 2) & np.not_equal(1, 2)"),
            ("a sum that goes on", NDExpr.Const(1) + 2 + 3, "np.add(1, 2) + 3"), ("a number with a dtype", (NDExpr)(Half)1 + 2, "np.float16(1.0) + 2"),
            ("a cast", NDExpr.Cast(300, np.int8), "np.asarray(300).astype(np.int8)"), ("a cast of a number with a dtype", NDExpr.Cast((Half)1.5, np.int8), "np.float16(1.5).astype(np.int8)"));

        /// <summary>
        ///     Arrays are numbered in the order the text comes to them, one name per array however often it is read, and a 0-d
        ///     array is the scalar it is read as, with its dtype.
        /// </summary>
        [TestMethod]
        public void Arrays_HaveNames_AndScalarsTheirValue()
        {
            using var a = np.arange(6.0).reshape(2, 3);
            using var b = np.arange(3.0);
            using var one = np.ones(1);
            NDExpr p = a, q = b;
            Prints(
                ("two arrays", p * q + p, "a0 * a1 + a0"), ("the other way round", q * p + q, "a0 * a1 + a0"), ("the same array in another node", p * NDExpr.Arr(a), "a0 * a0"),
                ("an array of one element", p * one, "a0 * a1"), ("with a position, which np.evaluate refuses", p * x, "a0 * in0"),
                ("float64", p * NDArray.Scalar(0.1), "a0 * np.float64(0.1)"), ("float32", p * NDArray.Scalar(0.1f), "a0 * np.float32(0.1)"), ("float16", p * NDArray.Scalar((Half)0.1), "a0 * np.float16(0.1)"),
                ("int8", p * NDArray.Scalar((sbyte)-3), "a0 * np.int8(-3)"), ("uint64", p * NDArray.Scalar(ulong.MaxValue), "a0 * np.uint64(18446744073709551615)"), ("bool", p * NDArray.Scalar(true), "a0 * np.True_"),
                ("char", p * NDArray.Scalar('a'), "a0 * np.uint16(97)"), ("decimal", p * NDArray.Scalar(1.50m), "a0 * Decimal('1.50')"), ("complex128", p * NDArray.Scalar(new Complex(1, 2)), "a0 * np.complex128((1+2j))"),
                ("NaN", p * NDArray.Scalar(double.NaN), "a0 * np.float64('nan')"), ("an infinite float32", p * NDArray.Scalar(float.NegativeInfinity), "a0 * np.float32('-inf')"));
        }

        /// <summary>
        ///     Texts: a fixed-width scalar as wide as its text is <c>np.str_</c> or <c>np.bytes_</c>, one with another dtype says so,
        ///     because the dtype decides how wide a result is.
        /// </summary>
        [TestMethod]
        public void Texts_KeepTheirDtype()
        {
            using var words = np.array(new[] { "ab", "cd" });
            using var bytes = words.astype(np.dtype("S"));
            using var wide = np.array("ab").astype(np.dtype("U5"));
            using var variable = np.array("ab").astype(np.dtypes.StringDType());
            using var missing = np.array("ab").astype(np.dtypes.StringDType(na_object: double.NaN));
            NDExpr t = words;
            Prints(
                ("a C# string", t + "ab", "a0 + np.str_('ab')"), ("an empty one", t + "", "a0 + np.str_('')"), ("a quote", t + "it's", "a0 + np.str_(\"it's\")"), ("a character outside the plane", t + "\U0001F600", "a0 + np.str_('\U0001F600')"),
                ("a comparison", t == "ab", "a0 == np.str_('ab')"), ("its function", NDExpr.Equal(t, "ab"), "np.equal(a0, np.str_('ab'))"),
                ("bytes", NDExpr.Equal(bytes, NDExpr.Arr(np.array("ab").astype(np.dtype("S")))), "np.equal(a0, np.bytes_(b'ab'))"),
                ("a wide scalar", t + NDExpr.Arr(wide), "a0 + np.array('ab', dtype=np.dtype('<U5'))"), ("a StringDType scalar", t + NDExpr.Arr(variable), "a0 + np.array('ab', dtype=np.dtypes.StringDType())"),
                ("one with a missing value", t + NDExpr.Arr(missing), "a0 + np.array('ab', dtype=np.dtypes.StringDType(na_object=np.nan))"),
                ("casts", NDExpr.Cast(NDExpr.Cast(t, "U5"), np.dtypes.StringDType(na_object: null, coerce: false)), "a0.astype(np.dtype('<U5')).astype(np.dtypes.StringDType(na_object=None, coerce=False))"),
                ("a strict StringDType", NDExpr.Cast(t, np.dtypes.StringDType(coerce: false)), "a0.astype(np.dtypes.StringDType(coerce=False))"), ("bytes of a width", NDExpr.Cast(t, "S3"), "a0.astype(np.dtype('S3'))"));
        }

        /// <summary>The dtypes of casts and reductions by their names in NumPy; char is uint16 there, and decimal is Python's.</summary>
        [TestMethod]
        public void Dtypes_HaveNumPysNames()
        {
            var names = new (NPTypeCode Dtype, string Name)[]
            {
                (NPTypeCode.Boolean, "np.bool"), (NPTypeCode.SByte, "np.int8"), (NPTypeCode.Byte, "np.uint8"), (NPTypeCode.Int16, "np.int16"), (NPTypeCode.UInt16, "np.uint16"), (NPTypeCode.Int32, "np.int32"),
                (NPTypeCode.UInt32, "np.uint32"), (NPTypeCode.Int64, "np.int64"), (NPTypeCode.UInt64, "np.uint64"), (NPTypeCode.Half, "np.float16"), (NPTypeCode.Single, "np.float32"), (NPTypeCode.Double, "np.float64"),
                (NPTypeCode.Complex, "np.complex128"), (NPTypeCode.Char, "np.uint16"), (NPTypeCode.Decimal, "Decimal"),
            };
            Prints(names.Select(n => ($"a cast to {n.Dtype}", NDExpr.Cast(x, n.Dtype), $"in0.astype({n.Name})")).ToArray());
        }

        /// <summary>The keywords of a reduction: those that were given, in the order of NumPy's signatures, expressions
        ///     included.</summary>
        [TestMethod]
        public void Reductions_PrintTheKeywordsTheyWereGiven() => Prints(
            ("an axis", NDExpr.Sum(x, 0), "np.sum(in0, axis=0)"), ("a negative one", NDExpr.Sum(x, -1), "np.sum(in0, axis=-1)"), ("several", NDExpr.Sum(x, new[] { 0, 2 }), "np.sum(in0, axis=(0, 2))"),
            ("one in a tuple", NDExpr.Sum(x, new[] { 1 }), "np.sum(in0, axis=(1,))"), ("none in a tuple", NDExpr.Sum(x, new int[0]), "np.sum(in0, axis=())"),
            ("all of sum's", NDExpr.Sum(x * y, 0, np.float32, true, 1.5, x > 2), "np.sum(in0 * in1, axis=0, dtype=np.float32, keepdims=True, initial=1.5, where=in0 > 2)"),
            ("max", NDExpr.Max(x, 0, true, y, z), "np.max(in0, axis=0, keepdims=True, initial=in1, where=in2)"), ("mean", NDExpr.Mean(x, 1, np.float64, true, y), "np.mean(in0, axis=1, dtype=np.float64, keepdims=True, where=in1)"),
            ("var", NDExpr.Var(x, 0, np.float32, 1, true, y, z), "np.var(in0, axis=0, dtype=np.float32, ddof=1, keepdims=True, where=in1, mean=in2)"), ("std", NDExpr.Std(x, correction: 1), "np.std(in0, correction=1)"),
            ("argmax", NDExpr.ArgMax(x + 1, 1, true), "np.argmax(in0 + 1, axis=1, keepdims=True)"), ("ptp", NDExpr.Ptp(x, 1, true), "np.ptp(in0, axis=1, keepdims=True)"),
            ("average", NDExpr.Average(x * 2, 1, y + 1, true), "np.average(in0 * 2, axis=1, weights=in1 + 1, keepdims=True)"),
            ("nansum, not the NaN replacement it is computed with", NDExpr.NanSum(x * y, 1, np.float64, true, 2, z), "np.nansum(in0 * in1, axis=1, dtype=np.float64, keepdims=True, initial=2, where=in2)"),
            ("count_nonzero, not the test it is computed with", NDExpr.CountNonzero(x > 1, new[] { 0, 1 }, true), "np.count_nonzero(in0 > 1, axis=(0, 1), keepdims=True)"),
            ("any, not the test it is computed with", NDExpr.Any(x - y, 1, false, z), "np.any(in0 - in1, axis=1, where=in2)"));

        /// <summary>
        ///     A part that is read twice is written once, where the text comes to it first, and named: that is how often it is
        ///     computed, and a recurrence would otherwise double its text at every step.
        /// </summary>
        [TestMethod]
        public void PartsReadTwice_AreNamedOnce()
        {
            var sum = x + y;
            var sigmoid = NDExpr.Sigmoid(x);
            var inner = NDExpr.Exp(x);
            var outer = inner * 2;
            var centered = x - y;
            Prints(
                ("a square", sum * sum, "(t0 := in0 + in1) * t0"), ("a derivative", sigmoid * (1 - sigmoid), "(t0 := 1.0 / (1.0 + np.exp(-in0))) * (1 - t0)"),
                ("a part of a part", outer * outer + inner, "(t0 := (t1 := np.exp(in0)) * 2) * t0 + t1"), ("two parts", (outer + centered) * (centered - outer), "((t0 := np.exp(in0) * 2) + (t1 := in0 - in1)) * (t1 - t0)"),
                ("in an argument", NDExpr.Where(centered > 0, centered, -centered), "np.where((t0 := in0 - in1) > 0, t0, -t0)"), ("in a keyword", NDExpr.Sum(centered, 0, where: centered > 0), "np.sum((t0 := in0 - in1), axis=0, where=t0 > 0)"),
                ("in a list", NDExpr.Select(new[] { sum > 0, sum < 0 }, new[] { sum, y }), "np.select([(t0 := in0 + in1) > 0, t0 < 0], [t0, in1], 0)"), ("in a cast", NDExpr.Cast(sum, np.int32) * sum, "(t0 := in0 + in1).astype(np.int32) * t0"),
                ("numbers and operands are not parts", (x + 2) * (x - 2), "(in0 + 2) * (in0 - 2)"), ("equal parts built apart are two", (x + y) * (x + y), "(in0 + in1) * (in0 + in1)"));

            NDExpr step = x;
            for (int i = 0; i < 60; i++)
                step = step * step + 1;
            step.ToString().Length.Should().BeLessThan(1500, "sixty steps are sixty names, not 2^60 texts");
        }

        /// <summary>A delegate prints by the name C# gives it: a static method with its class, a local function by its own name, a
        ///     lambda as Python's own <c>&lt;lambda&gt;</c>.</summary>
        [TestMethod]
        public void Delegates_PrintTheirNames()
        {
            static double Twice(double v) => 2 * v;
            int offset = 3;
            Prints(
                ("a method", NDExpr.Call(System.Math.Pow, x, 2), "Math.Pow(in0, 2)"), ("a method of this class", NDExpr.Call(Half, x), "NDExprFormulaTests.Half(in0)"), ("a local function", NDExpr.Call(Twice, x), "Twice(in0)"),
                ("a lambda", NDExpr.Call((double v) => v + 1, x) + 1, "<lambda>(in0) + 1"), ("a lambda that captures", NDExpr.Call((double v) => v + offset, x), "<lambda>(in0)"));
        }

        /// <summary>A method with a name of its own, for <see cref="Delegates_PrintTheirNames"/>.</summary>
        /// <param name="v">Any number.</param>
        /// <returns>Half of it.</returns>
        private static double Half(double v) => v / 2;

        /// <summary>
        ///     Beside a matrix or a chararray an operator and its function are two statements, so each prints as it was written:
        ///     <c>a0 * a1</c> is the matrix product, <c>np.multiply(a0, a1)</c> the product of the elements. Between plain arrays they
        ///     are one, and print as the operator.
        /// </summary>
        [TestMethod]
        public void SubclassOperands_KeepOperatorsAndFunctionsApart()
        {
            using var plain = np.arange(4.0).reshape(2, 2);
            using var matrix = np.asmatrix(plain);
            NDExpr m = matrix, p = plain;
            Prints(
                ("a product", m * p + 1, "a0 * a1 + 1"), ("of elements", np.multiply(m, p) + 1, "np.multiply(a0, a1) + 1"), ("a comparison", (m > 1) & (p < 2), "(a0 > 1) & (a1 < 2)"), ("and its function", np.greater(m, 1) & (p < 2), "np.greater(a0, 1) & (a1 < 2)"),
                ("equality", m == p, "a0 == a1"), ("and its function", np.equal(m, p), "np.equal(a0, a1)"), ("None", m == null, "a0 == None"), ("and its function", np.equal(m, null), "np.equal(a0, None)"),
                ("a sign", -m * 2, "np.negative(a0) * 2"), ("a reduction", NDExpr.Sum(m * m, 0), "np.sum(a0 * a0, axis=0)"), ("a sum of products", (m + p) * (m - np.add(m, p)), "(a0 + a1) * (a0 - np.add(a0, a1))"),
                ("plain arrays", p * p, "a0 * a0"), ("and their function", np.multiply(p, p) + 1, "a0 * a0 + 1"));
        }

        /// <summary>A handle prints its statement and, as a comment that Python skips, the dtypes it was compiled for.</summary>
        [TestMethod]
        public void CompiledExpression_PrintsItsStatementAndDtypes()
        {
            using var a = np.arange(3.0);
            using var b = np.arange(3);
            ((NDExpr)a * b + 2.5).Compile().ToString().Should().Be("a0 * a1 + 2.5  # (float64, int64) -> float64");
            (x * y).Compile(NPTypeCode.Single, NPTypeCode.Int32).ToString().Should().Be("in0 * in1  # (float32, int32) -> float64");
            NDExpr.CountNonzero(x > 1, 0).Compile(NPTypeCode.Byte).ToString().Should().Be("np.count_nonzero(in0 > 1, axis=0)  # (uint8) -> int64");
        }

        /// <summary>
        ///     Printing never fails: a disposed scalar has a name in place of a value, and an expression of 200,000 levels, deeper
        ///     than a thread's stack would hold, prints whole.
        /// </summary>
        [TestMethod]
        public void DisposedAndDeepExpressions_Print()
        {
            var scalar = NDArray.Scalar(2.5);
            var expression = x * scalar;
            expression.ToString().Should().Be("in0 * np.float64(2.5)");
            scalar.Dispose();
            expression.ToString().Should().Be("in0 * a0");

            NDExpr left = x, right = x;
            for (int i = 0; i < 200_000; i++)
            {
                left = left + y;
                right = NDExpr.Exp(right);
            }

            string sum = left.ToString(), exponentials = right.ToString();
            sum.Should().StartWith("in0 + in1 + in1 + ").And.HaveLength(3 + 200_000 * " + in1".Length);
            exponentials.Should().StartWith("np.exp(np.exp(").And.EndWith("np.exp(in0" + new string(')', 200_000)).And.HaveLength(3 + 200_000 * "np.exp()".Length);
        }

        /// <summary>The text is Python whatever the thread's culture writes for a decimal point and a minus sign.</summary>
        [TestMethod]
        public void Texts_DoNotDependOnTheCulture()
        {
            var culture = (CultureInfo)CultureInfo.GetCultureInfo("de-DE").Clone();
            culture.NumberFormat.NegativeSign = "~";
            var saved = Thread.CurrentThread.CurrentCulture;
            Thread.CurrentThread.CurrentCulture = culture;
            try
            {
                Prints(
                    ("numbers", x * -1.5 - 3 + -4L + new Complex(-1.5, -2.5) + 1.25m, "in0 * -1.5 - 3 + -4 + (-1.5-2.5j) + Decimal('1.25')"),
                    ("scalars", x * NDArray.Scalar(-1.5) + NDArray.Scalar(-7) + NDArray.Scalar(-1.5m), "in0 * np.float64(-1.5) + np.int32(-7) + Decimal('-1.5')"),
                    ("keywords", NDExpr.Var(NDExpr.Round(x, -2), -1, ddof: -1), "np.var(np.round(in0, -2), axis=-1, ddof=-1)"));
            }
            finally
            {
                Thread.CurrentThread.CurrentCulture = saved;
            }
        }
    }
}
