using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Runtime.InteropServices;
using AwesomeAssertions;
using AwesomeAssertions.Execution;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using NumSharp;
using NumSharp.Backends.Iteration;
using NumSharp.Interop.PythonNet;
using Python.Runtime;

namespace NumSharp.Tests.Interop
{
    /// <summary>
    ///     The text an <see cref="NDExpr"/> prints IS the NumPy statement it stands for: it runs in Python, over the same arrays,
    ///     and answers what <c>np.evaluate</c> answers.
    /// </summary>
    /// <remarks>
    ///     A printer can be wrong in ways that read right: a bracket too few (<c>a - b - c</c> for <c>a - (b - c)</c>), an operator
    ///     whose function differs (<c>a ** 0.5</c> is np.sqrt, not np.power), a sum of two literals that Python adds itself. So
    ///     every text is compared twice: with the same statement written as calls of NumPy's functions, where neither brackets nor
    ///     operators exist, and with <c>np.evaluate</c>. Both comparisons are exact. For invalid float-to-int64 casts the
    ///     printer follows the local NumPy wheel and the engine follows the project's x64 NumPy reference.
    /// </remarks>
    [TestClass]
    public class EvaluateFormulaLiveParityTests : InteropTestBase
    {
        /// <summary>Python's half: runs a statement over named arrays and says what came out, as one line of text.</summary>
        private const string Outcome = """
            import warnings
            def outcome(statement, names):
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore')
                        r = np.asarray(eval(statement, {'np': np, **names}))
                except Exception as e:
                    return 'raises'
                if r.dtype.kind == 'f':
                    r = np.where(np.isnan(r), np.nan, r).astype(r.dtype)     # which NaN it is, no statement says
                return f"{r.dtype} {r.shape} {r.tolist() if r.dtype.kind == 'T' else r.tobytes().hex()}"
            """;

        /// <summary>What a statement answers in NumPy.</summary>
        /// <param name="statement">Python.</param>
        /// <param name="names">The arrays it names, a <c>dict</c>.</param>
        /// <returns>The dtype, the shape and the bytes; <c>raises</c> for an error.</returns>
        /// <remarks>Call under the GIL, after <see cref="Outcome"/> has run in <see cref="InteropTestBase.Scope"/>.</remarks>
        private string InNumPy(string statement, PyDict names)
        {
            using PyObject text = statement.ToPython();
            using PyObject outcome = Scope.Get("outcome");
            using PyObject answer = outcome.Invoke(text, names);
            return answer.As<string>();
        }

        /// <summary>What np.evaluate answers, in the words of <see cref="Outcome"/>.</summary>
        /// <param name="expression">The expression.</param>
        /// <param name="operands">The operands of a positional expression, or null.</param>
        /// <returns>The dtype, the shape and the bytes; <c>raises</c> for an error.</returns>
        private static string InNumSharp(NDExpr expression, NDArray[] operands)
        {
            NDArray result;
            try
            {
                result = np.evaluate(expression, operands);
            }
            catch (Exception)
            {
                return "raises";
            }

            using (result)
            {
                if (result.typecode is NPTypeCode.Half or NPTypeCode.Single or NPTypeCode.Double && result.size > 0)
                {
                    using var isNaN = np.isnan(result);
                    using var one = NDArray.Scalar(BitConverter.Int64BitsToDouble(0x7FF8000000000000));   // Python's NaN; C#'s has the sign bit set
                    np.copyto(result, one, "same_kind", isNaN);
                }

                string shape = result.ndim == 1 ? $"({result.shape[0]},)" : $"({string.Join(", ", result.shape)})";
                return $"{result.dtype} {shape} {Convert.ToHexString(ByteContract.NsBytes(result)).ToLowerInvariant()}";
            }
        }

        /// <summary>
        ///     Statements over embedded arrays: every form a text can take (operators, functions, keywords, lists, methods, names of
        ///     parts, scalars, texts) beside the calls it means.
        /// </summary>
        [TestMethod]
        public void EveryForm_RunsInNumPy()
        {
            using var a = np.array(new double[,] { { 1.5, -2, 3 }, { 0.25, 5, -6 } });
            using var b = np.array(new[] { 2.0, -0.5, 4 });
            using var i = np.array(new[,] { { 5, -3, 12 }, { 7, 0, 2 } });
            using var f = np.array(new[] { 0.1f, 3f, 7f });
            using var gaps = np.array(new[] { 1.0, double.NaN, 3 });
            using var words = np.array(new[] { "ab", "cde", "" });
            using var bytes = words.astype(np.dtype("S"));
            NDExpr A = a, B = b, I = i, F = f, G = gaps, W = words, S = bytes;
            var centered = A - B;
            var parts = A * A;

            // The expression, the calls it means, the arrays a0, a1, ... in the order the text comes to them. np.evaluate itself has
            // to agree but for the last column: what is said there of its answer is another array class or a copy.
            var rows = new (NDExpr Expression, string Calls, NDArray[] Arrays)[]
            {
                (A * B + 2.5, "np.add(np.multiply(a0, a1), 2.5)", new[] { a, b }),
                (A - (B - A), "np.subtract(a0, np.subtract(a1, a0))", new[] { a, b }),
                (-(A + B) * 2, "np.multiply(np.negative(np.add(a0, a1)), 2)", new[] { a, b }),
                (NDExpr.FloorDivide(I, 3) % 2, "np.remainder(np.floor_divide(a0, 3), 2)", new[] { i }),
                (I & 6 | (I << 2) ^ 5, "np.bitwise_or(np.bitwise_and(a0, 6), np.bitwise_xor(np.left_shift(a0, 2), 5))", new[] { i }),
                (~(I >> 1), "np.invert(np.right_shift(a0, 1))", new[] { i }),
                ((A > 1) == (B < 3), "np.equal(np.greater(a0, 1), np.less(a1, 3))", new[] { a, b }),
                (1 < A, "np.less(1, a0)", new[] { a }),
                (NDExpr.Equal(A, 5) | NDExpr.NotEqual(B, 2), "np.bitwise_or(np.equal(a0, 5), np.not_equal(a1, 2))", new[] { a, b }),
                (NDExpr.Power(A, 2) + NDExpr.Power(NDExpr.Abs(F), 0.5), "np.add(np.power(a0, 2), np.power(np.abs(a1), 0.5))", new[] { a, f }),
                (NDExpr.Power(I > 2, 2), "np.power(np.greater(a0, 2), 2)", new[] { i }),
                (F * -NDExpr.Const(0.5), "np.multiply(a0, np.negative(0.5))", new[] { f }),
                (F * -0.5, "np.multiply(a0, -0.5)", new[] { f }),
                (F * (NDExpr.Const(1) + 2), "np.multiply(a0, np.add(1, 2))", new[] { f }),
                (F + 1e300, "np.add(a0, 1e300)", new[] { f }),
                (F * NDArray.Scalar(0.5), "np.multiply(a0, np.float64(0.5))", new[] { f }),
                (F * NDArray.Scalar((Half)0.1), "np.multiply(a0, np.float16(0.1))", new[] { f }),
                (F + 0.1f, "np.add(a0, np.float32(0.1))", new[] { f }),
                (I / 2.5f, "np.divide(a0, np.float32(2.5))", new[] { i }),
                (F * NDExpr.Sqrt(0.5f), "np.multiply(a0, np.sqrt(np.float32(0.5)))", new[] { f }),
                (NDExpr.Cast(300, np.int8) + I, "np.add(np.asarray(300).astype(np.int8), a0)", new[] { i }),
                (NDExpr.Cast(A + 0.5, np.int32) * 2, "np.multiply(np.add(a0, 0.5).astype(np.int32), 2)", new[] { a }),
                (NDExpr.Round(A, 1) + NDExpr.Rint(B), "np.add(np.round(a0, 1), np.rint(a1))", new[] { a, b }),
                (parts * parts + parts, "np.add(np.multiply(np.multiply(a0, a0), np.multiply(a0, a0)), np.multiply(a0, a0))", new[] { a }),
                (NDExpr.Where(centered > 0, centered, -centered), "np.where(np.greater(np.subtract(a0, a1), 0), np.subtract(a0, a1), np.negative(np.subtract(a0, a1)))", new[] { a, b }),
                (NDExpr.Select(new[] { centered > 3, centered < 0 }, new[] { centered, B }, -1),
                    "np.select([np.greater(np.subtract(a0, a1), 3), np.less(np.subtract(a0, a1), 0)], [np.subtract(a0, a1), a1], -1)", new[] { a, b }),
                (NDExpr.Clip(A, null, B) + NDExpr.Clip(A, 0, 2), "np.add(np.clip(a0, None, a1), np.clip(a0, 0, 2))", new[] { a, b }),
                (NDExpr.NanToNum(G / 0, 2.5) + NDExpr.NanToNum(G, posinf: 7, neginf: -7), "np.add(np.nan_to_num(np.divide(a0, 0), nan=2.5), np.nan_to_num(a0, posinf=7, neginf=-7))", new[] { gaps }),
                (NDExpr.NanToNum(G, B), "np.nan_to_num(a0, nan=a1)", new[] { gaps, b }),
                (NDExpr.NanToNum(float.PositiveInfinity) * F, "np.multiply(np.nan_to_num(np.float32('inf')), a0)", new[] { f }),
                (NDExpr.Modf(A * 1.25).Fractional - NDExpr.Modf(F).Integral, "np.subtract(np.modf(np.multiply(a0, 1.25))[0], np.modf(a1)[1])", new[] { a, f }),
                (NDExpr.Ldexp(NDExpr.Frexp(A).Mantissa, NDExpr.Frexp(A).Exponent + 1), "np.ldexp(np.frexp(a0)[0], np.add(np.frexp(a0)[1], 1))", new[] { a }),
                (NDExpr.Divmod(I, 4).Quotient * 10 + NDExpr.Divmod(I, 4).Remainder, "np.add(np.multiply(np.floor_divide(a0, 4), 10), np.remainder(a0, 4))", new[] { i }),
                (NDExpr.FloatPower(I, 2) + NDExpr.Fix(A), "np.add(np.float_power(a0, 2), np.trunc(a1))", new[] { i, a }),
                (NDExpr.Where(NDExpr.IsReal(A) & !NDExpr.IsComplex(I), A, 0), "np.where(np.bitwise_and(np.isreal(a0), np.logical_not(np.iscomplex(a1))), a0, 0)", new[] { a, i }),
                (NDExpr.Where(NDExpr.IsIn(A * 2, B), A, NDExpr.IsIn(A, B, invert: true)), "np.where(np.isin(np.multiply(a0, 2), a1), a0, np.isin(a0, a1, invert=True))", new[] { a, b }),
                (NDExpr.IsIn(I, I + 1, kind: "table"), "np.isin(a0, np.add(a0, 1), kind='table')", new[] { i }),
                (NDExpr.Complex(A, B) * 2, "np.multiply(np.vectorize(complex, otypes=[complex])(a0, a1), 2)", new[] { a, b }),
                (NDExpr.Sinc(NDExpr.Const(0.0)) + A * NDExpr.I0(0), "np.add(np.sinc(0.0), np.multiply(a0, np.i0(0)))", new[] { a }),
                (NDExpr.Sum(I * 2, 1, np.int64, true, 5, I > 0), "np.sum(np.multiply(a0, 2), axis=1, dtype=np.int64, keepdims=True, initial=5, where=np.greater(a0, 0))", new[] { i }),
                (NDExpr.Max(centered, new[] { 0, 1 }, initial: 100, where: centered > 0), "np.max(np.subtract(a0, a1), axis=(0, 1), initial=100, where=np.greater(np.subtract(a0, a1), 0))", new[] { a, b }),
                (NDExpr.Var(I, 1, ddof: 1), "np.var(a0, axis=1, ddof=1)", new[] { i }),
                (NDExpr.Std(I, 0, correction: 1), "np.std(a0, axis=0, correction=1)", new[] { i }),
                (NDExpr.Average(I, 1, B), "np.average(a0, axis=1, weights=a1)", new[] { i, b }),
                (NDExpr.NanSum(G * 2) , "np.nansum(np.multiply(a0, 2))", new[] { gaps }),
                (NDExpr.NanMean(G, 0, keepdims: true), "np.nanmean(a0, axis=0, keepdims=True)", new[] { gaps }),
                (NDExpr.CountNonzero(A > B, 0), "np.count_nonzero(np.greater(a0, a1), axis=0)", new[] { a, b }),
                (NDExpr.Any(I - 5, 0), "np.any(np.subtract(a0, 5), axis=0)", new[] { i }),
                (NDExpr.ArgMax(A * -1, 1), "np.argmax(np.multiply(a0, -1), axis=1)", new[] { a }),
                (NDExpr.Ptp(A), "np.ptp(a0)", new[] { a }),
                ((A - NDExpr.Mean(A, 1, keepdims: true)) / NDExpr.Max(A), "np.divide(np.subtract(a0, np.mean(a0, axis=1, keepdims=True)), np.max(a0))", new[] { a }),
                (NDExpr.Where(A > NDExpr.Mean(A, 0), A, NDExpr.Sum(I, 0)), "np.where(np.greater(a0, np.mean(a0, axis=0)), a0, np.sum(a1, axis=0))", new[] { a, i }),
                (centered * NDExpr.Sum(centered * centered, 0) - NDExpr.Sum(centered), "np.subtract(np.multiply(np.subtract(a0, a1), np.sum(np.square(np.subtract(a0, a1)), axis=0)), np.sum(np.subtract(a0, a1)))", new[] { a, b }),
                (NDExpr.Max(NDExpr.Sum(A * A, 1)) - NDExpr.Average(A), "np.subtract(np.max(np.sum(np.multiply(a0, a0), axis=1)), np.average(a0))", new[] { a }),
                (NDExpr.Sum(I, 0, where: I > NDExpr.Min(I) + 1) + NDExpr.CountNonzero(I), "np.add(np.sum(a0, axis=0, where=np.greater(a0, np.add(np.min(a0), 1))), np.count_nonzero(a0))", new[] { i }),
                ((A - NDExpr.Median(A)) / NDExpr.NanStd(A, 0, ddof: 1), "np.divide(np.subtract(a0, np.median(a0)), np.nanstd(a0, axis=0, ddof=1))", new[] { a }),
                (NDExpr.Clip(A, NDExpr.Percentile(A, 25), NDExpr.Quantile(A, 0.75, 1, "higher", true)), "np.clip(a0, np.percentile(a0, 25), np.quantile(a0, 0.75, axis=1, method='higher', keepdims=True))", new[] { a }),
                (NDExpr.NanPercentile(G, B * 10 + 5) - NDExpr.NanMedian(G), "np.subtract(np.nanpercentile(a0, np.add(np.multiply(a1, 10), 5)), np.nanmedian(a0))", new[] { gaps, b }),
                (NDExpr.CumSum(A * B, 1) - NDExpr.CumProd(I, 0, np.float64), "np.subtract(np.cumsum(np.multiply(a0, a1), axis=1), np.cumprod(a2, axis=0, dtype=np.float64))", new[] { a, b, i }),
                (NDExpr.Diff(A * 2, prepend: 0) + NDExpr.Diff(NDExpr.NanCumSum(G), append: 1.5f), "np.add(np.diff(np.multiply(a0, 2), prepend=0), np.diff(np.nancumsum(a1), append=np.float32(1.5)))", new[] { a, gaps }),
                (NDExpr.Trapezoid(A * A, B) + NDExpr.Trapezoid(I, dx: 2), "np.add(np.trapezoid(np.multiply(a0, a0), a1), np.trapezoid(a2, dx=2.0))", new[] { a, b, i }),
                (NDExpr.Unwrap(A * 3, axis: 0) - NDExpr.Unwrap(I, 1, period: 4), "np.subtract(np.unwrap(np.multiply(a0, 3), axis=0), np.unwrap(a1, discont=1.0, period=4))", new[] { a, i }),
                (NDExpr.CumulativeSum(A, 1, include_initial: true) * 2, "np.multiply(np.cumulative_sum(a0, axis=1, include_initial=True), 2)", new[] { a }),
                (NDExpr.Ediff1d(I * 2, 7, B > 0) + 1, "np.add(np.ediff1d(np.multiply(a0, 2), to_end=7, to_begin=np.greater(a1, 0)), 1)", new[] { i, b }),
                (NDExpr.Take(A, NDExpr.Mod(I, 3), 1) * NDExpr.Take(B, 1), "np.multiply(np.take(a0, np.remainder(a1, 3), axis=1), np.take(a2, 1))", new[] { a, i, b }),
                (NDExpr.Take(A, I, mode: "wrap") + NDExpr.NanArgMin(G), "np.add(np.take(a0, a1, mode='wrap'), np.nanargmin(a2))", new[] { a, i, gaps }),
                (NDExpr.StrLen(W) * NDExpr.ArgMax(NDExpr.StrLen(W)), "np.multiply(np.strings.str_len(a0), np.argmax(np.strings.str_len(a0)))", new[] { words }),
                (NDExpr.Find(W, "d") + NDExpr.StrLen(W), "np.add(np.strings.find(a0, 'd'), np.strings.str_len(a0))", new[] { words }),
                (NDExpr.StartsWith(W, "b", 1) | NDExpr.EndsWith(W, "d", 0, 2), "np.bitwise_or(np.strings.startswith(a0, 'b', 1), np.strings.endswith(a0, 'd', 0, 2))", new[] { words }),
                (NDExpr.Count(W, "c", end: 1), "np.strings.count(a0, 'c', 0, 1)", new[] { words }),
                (W == "ab", "np.equal(a0, 'ab')", new[] { words }),
                ("ab" == W, "np.equal('ab', a0)", new[] { words }),
                (NDExpr.IsAlpha(S) & (NDExpr.StrLen(S) > 2), "np.bitwise_and(np.strings.isalpha(a0), np.greater(np.strings.str_len(a0), 2))", new[] { bytes }),
                (W + "x", "np.add(a0, 'x')", new[] { words }),
                (W + NDExpr.Arr(np.array("x").astype(np.dtype("U4"))), "np.add(a0, np.array('x', '<U4'))", new[] { words }),
                (NDExpr.Cast(I, "U3"), "a0.astype('<U3')", new[] { i }),
                (NDExpr.StrLen(NDExpr.Cast(W, np.dtypes.StringDType(na_object: double.NaN))), "np.strings.str_len(a0.astype(np.dtypes.StringDType(na_object=np.nan)))", new[] { words }),
                (A + NDExpr.Const(new System.Numerics.Complex(-0.0, 1)), "np.add(a0, complex(-0.0, 1.0))", new[] { a }),
            };

            using var scope = new AssertionScope();
            using (Gil())
            {
                Scope.Exec(Outcome);
                foreach (var (expression, calls, arrays) in rows)
                {
                    using var names = new PyDict();
                    for (int k = 0; k < arrays.Length; k++)
                        using (PyObject exported = arrays[k].ToNumpy())
                            names[$"a{k}"] = exported;

                    string text = expression.ToString(), expected = InNumPy(calls, names);
                    expected.Should().NotBe("raises", "{0} is a statement", calls);
                    InNumPy(text, names).Should().Be(expected, "{0} is what {1} means", text, calls);
                    InNumSharp(expression, null).Should().Be(expected, "np.evaluate computes {0}", text);
                }
            }
        }

        /// <summary>
        ///     A C# number of every type beside an array of every dtype: the text gives NumPy the number that np.evaluate computes
        ///     with, dtype included (<c>uint8 / 255f</c> is float32, as <c>a0 / np.float32(255.0)</c> is).
        /// </summary>
        /// <remarks>
        ///     Three combinations have no statement in NumPy, whose numbers have no such types, and np.evaluate keeps what NumSharp's
        ///     functions do: a <c>float</c> takes the dtype of a float16 array, an integer that is no <c>int</c> or <c>long</c> keeps its
        ///     own beside a bool array, and a complex number beside float16 or float32 makes complex128, the one complex dtype there
        ///     is. The test expects exactly these to differ, so a text that gets another one wrong fails, and so does one that finds a
        ///     way to say them.
        /// </remarks>
        [TestMethod]
        public void EveryNumberType_BesideEveryDtype()
        {
            var numbers = new (string Type, NDExpr Number)[]
            {
                ("bool", true), ("sbyte", (sbyte)3), ("byte", (byte)3), ("short", (short)3), ("ushort", (ushort)3), ("int", 3), ("uint", 3u), ("long", 3L), ("ulong", 3UL),
                ("Half", (Half)2.5), ("float", 2.1f), ("double", 2.1), ("Complex", new System.Numerics.Complex(1, 2)),
            };
            var dtypes = new[]
            {
                NPTypeCode.Boolean, NPTypeCode.SByte, NPTypeCode.Byte, NPTypeCode.Int16, NPTypeCode.UInt16, NPTypeCode.Int32, NPTypeCode.UInt32, NPTypeCode.Int64, NPTypeCode.UInt64, NPTypeCode.Half, NPTypeCode.Single,
                NPTypeCode.Double, NPTypeCode.Complex,
            };
            var nodes = new Func<NDExpr, NDExpr, NDExpr>[]
            {
                NDExpr.Power, (x, v) => x * v, (x, v) => v + x, (x, v) => x / v, (x, v) => v - x, NDExpr.Maximum, (x, v) => x > v, (x, v) => v == x, (x, v) => NDExpr.Where(x, v, x), (x, v) => NDExpr.Where(x, v, 1),
                (x, v) => NDExpr.Clip(x, v), (x, v) => NDExpr.Select(new[] { x > 1 }, new[] { x }, v), (x, v) => x * NDExpr.Sqrt(v), (x, v) => x * -v, (x, v) => x * (v * v), (x, v) => x * (v + 1), (x, v) => x * (v / 2.5), (x, v) => x * (v < 2.1),
                (x, v) => x * NDExpr.Cast(v, np.float16), (x, v) => NDExpr.StrLen(NDExpr.Cast(v, "U20")) + x, (x, v) => x * NDExpr.Round(v, 1), (x, v) => NDExpr.LogicalAnd(x, v), (x, v) => NDExpr.Sum(x, 0, initial: v),
            };

            var differ = new SortedSet<string>(StringComparer.Ordinal);
            int compared = 0;
            using var scope = new AssertionScope();
            using (Gil())
            {
                Scope.Exec(Outcome);
                foreach (var dtype in dtypes)
                {
                    using var array = np.array(new[] { 0, 1, 3, 2 }).astype(dtype);
                    using var names = new PyDict();
                    using (PyObject exported = array.ToNumpy())
                        names["a0"] = exported;
                    foreach (var (type, number) in numbers)
                    {
                        // What NumPy cannot say.
                        bool isInexpressible = type == "float" && dtype == NPTypeCode.Half || type == "Complex" && dtype is NPTypeCode.Half or NPTypeCode.Single
                                               || type is "sbyte" or "byte" or "short" or "ushort" or "uint" or "ulong" && dtype == NPTypeCode.Boolean;
                        // A complex power is the C library's cpow in NumPy, which differs in the last bit (F5 of the oracle's ledger).
                        bool isHostsPower = type == "Complex" || dtype == NPTypeCode.Complex;
                        foreach (var node in nodes.Skip(isHostsPower ? 1 : 0))
                        {
                            var expression = node(array, number);
                            string text = expression.ToString(), answer = InNumSharp(expression, null), expected = InNumPy(text, names);
                            compared++;
                            if (isInexpressible && answer != expected)
                                differ.Add($"{type} beside {array.dtype}");
                            else
                                answer.Should().Be(expected, "of {0} with a {1} beside {2}", text, type, array.dtype);
                        }
                    }
                }
            }

            compared.Should().BeGreaterThan(3800, "13 types of numbers, 13 dtypes and 23 nodes were compared");
            differ.Should().Equal("Complex beside float16", "Complex beside float32", "byte beside bool", "float beside float16", "sbyte beside bool", "short beside bool", "uint beside bool", "ulong beside bool", "ushort beside bool");
        }

        /// <summary>Over a matrix an operator and its function are two statements. The text says which one an expression is, and NumPy
        ///     computes from it what np.evaluate does: the matrix product, or the product of the elements.</summary>
        [TestMethod]
        public void OverAMatrix_TheTextTellsTheTwoProductsApart()
        {
            using var plain = np.array(new double[,] { { 1, 2 }, { 3, 4 } });
            using var matrix = np.asmatrix(plain);
            NDExpr m = matrix;
            using (Gil())
            {
                Scope.Exec(Outcome);
                using var names = new PyDict();
                using (PyObject exported = plain.ToNumpy())
                using (PyObject asMatrix = Python.np.with("np.asmatrix(a)", ("a", exported)))
                {
                    names["a0"] = asMatrix;
                    names["a1"] = exported;
                }

                string product = InNumPy("np.dot(np.asarray(a0), a1) + 1", names), elements = InNumPy("np.asarray(a0) * a1 + 1", names);
                product.Should().NotBe(elements);
                foreach (var (expression, text, expected) in new[] { (m * plain + 1, "a0 * a1 + 1", product), (np.multiply(m, plain) + 1, "np.multiply(a0, a1) + 1", elements) })
                {
                    expression.ToString().Should().Be(text);
                    InNumPy(text, names).Should().Be(expected, "of {0}", text);
                    InNumSharp(expression, null).Should().Be(expected, "of {0}", text);
                }
            }
        }

        /// <summary>
        ///     Random expressions of up to forty nodes over four dtypes, with parts that are read again: the text, the same
        ///     statement in calls alone, and np.evaluate, errors included.
        /// </summary>
        /// <param name="seed">The seed of the expressions.</param>
        [TestMethod]
        [DataRow(1), DataRow(2), DataRow(3), DataRow(4)]
        public void RandomExpressions_MeanTheirCalls(int seed)
        {
            var random = new Random(seed);
            using var a = np.array(new double[,] { { 1.5, -2, 3 }, { 0.25, 5, -6 } });
            using var b = np.array(new[] { 2f, -0.5f, 4f });
            using var i = np.array(new[,] { { 5, -3, 12 }, { 7, 0, 2 } });
            using var u = np.array(new byte[] { 200, 3, 0 });
            var operands = new[] { a, b, i, u };
            int answers = 0, errors = 0, named = 0;

            using var scope = new AssertionScope();
            using (Gil())
            {
                Scope.Exec(Outcome);
                using var names = new PyDict();
                // A division by zero can feed +inf into astype('i8'). Arm64 NumPy saturates that to Int64.MaxValue.
                // Converts.ToInt64 deliberately gives x64 NumPy's Int64.MinValue on every CPU. Keep the printer check
                // native and apply that rule at the cast itself, before any parent operation reads the result.
                Scope.Exec("""
                    def as_i8(x):
                        return np.asarray(x).astype('i8')
                    def x64_i8(x):
                        a = np.asarray(x)
                        result = as_i8(a)
                        if a.dtype.kind == 'f':
                            valid = (a >= -(2.0**63)) & (a < 2.0**63)
                            np.copyto(result, np.iinfo(np.int64).min, where=~valid)
                        return result
                    """);
                using var nativeCast = Scope.Get("as_i8");
                using var referenceCast = Scope.Get("x64_i8");
                for (int k = 0; k < operands.Length; k++)
                    using (PyObject exported = operands[k].ToNumpy())
                        names[$"in{k}"] = exported;
                using var x64Names = names.Copy();
                names["as_i8"] = nativeCast;
                x64Names["as_i8"] = referenceCast;

                for (int n = 0; n < 250; n++)
                {
                    var (expression, calls) = new RandomExpression(random).Make(random.Next(2, 6));
                    string text = expression.ToString(), expected = InNumPy(calls, names);
                    InNumPy(text, names).Should().Be(expected, "{0} is what {1} means", text, calls);
                    if (calls.Contains("as_i8("))
                    {
                        string reference = InNumPy(calls, x64Names);
                        if (reference != expected)
                        {
                            RuntimeInformation.ProcessArchitecture.Should().Be(Architecture.Arm64, "only Arm64 has a distinct cast result here");
                            expected.Should().NotBe("raises", "the native cast must produce an answer for {0}", text);
                            reference.Should().NotBe("raises", "the x64 cast must produce an answer for {0}", text);
                            Console.WriteLine("Platform-dependent int64 cast in {0}: native {1}, x64 {2}", text, expected, reference);
                        }
                        expected = reference;
                    }
                    InNumSharp(expression, operands).Should().Be(expected, "np.evaluate computes {0}", text);
                    if (expected == "raises") errors++; else answers++;
                    if (text.Contains(":=")) named++;
                }
            }

            answers.Should().BeGreaterThan(100, "most of the expressions compute something");
            errors.Should().BePositive("some of them are refused");
            named.Should().BeGreaterThan(20, "and parts are read again");
        }

        /// <summary>
        ///     Draws an expression and writes the calls it means beside it.
        /// </summary>
        /// <remarks>Operators are drawn as C#'s operators where there are any, so that what they build is tested too.</remarks>
        private sealed class RandomExpression
        {
            private readonly Random _random;

            /// <summary>What was made so far, for a later node to read again.</summary>
            private readonly List<(NDExpr Expression, string Calls)> _made = new();

            private static readonly (Func<NDExpr, NDExpr, NDExpr> Make, string Function)[] Binary =
            {
                ((p, q) => p + q, "add"), ((p, q) => p - q, "subtract"), ((p, q) => p * q, "multiply"), ((p, q) => p / q, "divide"), ((p, q) => p % q, "remainder"), (NDExpr.FloorDivide, "floor_divide"),
                ((p, q) => p & q, "bitwise_and"), ((p, q) => p | q, "bitwise_or"), ((p, q) => p ^ q, "bitwise_xor"), ((p, q) => p < q, "less"), ((p, q) => p >= q, "greater_equal"), ((p, q) => p == q, "equal"),
                ((p, q) => p != q, "not_equal"), (NDExpr.Equal, "equal"), (NDExpr.Maximum, "maximum"), (NDExpr.Minimum, "minimum"), (NDExpr.FMax, "fmax"), (NDExpr.CopySign, "copysign"), (NDExpr.LogicalAnd, "logical_and"),
                (NDExpr.LogicalOr, "logical_or"),
            };

            private static readonly (Func<NDExpr, NDExpr> Make, string Function)[] Unary =
            {
                (p => -p, "negative"), (p => +p, "positive"), (p => ~p, "invert"), (p => !p, "logical_not"), (NDExpr.Abs, "abs"), (NDExpr.Square, "square"), (NDExpr.Floor, "floor"), (NDExpr.Sign, "sign"), (NDExpr.IsNaN, "isnan"),
            };

            /// <summary>An empty draw.</summary>
            /// <param name="random">Decides everything.</param>
            internal RandomExpression(Random random) => _random = random;

            /// <summary>Draws one expression.</summary>
            /// <param name="depth">How many levels of nodes at most.</param>
            /// <returns>The expression and its calls.</returns>
            internal (NDExpr Expression, string Calls) Make(int depth)
            {
                if (depth == 0 || _random.Next(8) == 0)
                    return Leaf();
                if (_made.Count > 0 && _random.Next(5) == 0)
                    return _made[_random.Next(_made.Count)];

                (NDExpr, string) made;
                int kind = _random.Next(20);
                if (kind < 12)
                {
                    var (make, function) = Binary[_random.Next(Binary.Length)];
                    var (p, pCalls) = Make(depth - 1);
                    var (q, qCalls) = Make(depth - 1);
                    made = (make(p, q), $"np.{function}({pCalls}, {qCalls})");
                }
                else if (kind < 17)
                {
                    var (make, function) = Unary[_random.Next(Unary.Length)];
                    var (p, pCalls) = Make(depth - 1);
                    made = (make(p), $"np.{function}({pCalls})");
                }
                else if (kind < 18)
                {
                    var (p, pCalls) = Make(depth - 1);
                    bool isSingle = _random.Next(2) == 0;
                    made = (NDExpr.Cast(p, isSingle ? np.float32 : np.int64), isSingle ? $"np.asarray({pCalls}).astype('f4')" : $"as_i8({pCalls})");
                }
                else
                {
                    var (c, cCalls) = Make(depth - 1);
                    var (p, pCalls) = Make(depth - 1);
                    var (q, qCalls) = Make(depth - 1);
                    made = (NDExpr.Where(c, p, q), $"np.where({cCalls}, {pCalls}, {qCalls})");
                }

                _made.Add(made);
                return made;
            }

            /// <summary>Draws an operand or a number.</summary>
            /// <returns>The leaf and its text.</returns>
            private (NDExpr Expression, string Calls) Leaf()
            {
                switch (_random.Next(8))
                {
                    case 0:
                        int whole = _random.Next(-4, 9);
                        return (whole, whole.ToString(CultureInfo.InvariantCulture));
                    case 1:
                        double number = new[] { 0.5, -1.5, 2.0, 1e10, -0.0 }[_random.Next(5)];
                        return (number, new[] { "0.5", "-1.5", "2.0", "1e10", "-0.0" }[Array.IndexOf(new[] { 0.5, -1.5, 2.0, 1e10, 0 }, number)]);
                    case 2:
                        return (true, "True");
                    default:
                        int k = _random.Next(4);
                        return (NDExpr.Input(k), $"in{k}");
                }
            }
        }
    }
}
