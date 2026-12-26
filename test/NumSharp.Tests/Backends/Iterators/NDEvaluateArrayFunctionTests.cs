using System;
using System.Collections.Generic;
using System.Linq;
using AwesomeAssertions.Execution;
using NumSharp.Backends.Iteration;
using NumSharp.Statistics;

namespace NumSharp.Tests.Backends.Iterators
{
    /// <summary>
    ///     Functions that need their operands whole (NDExpr.ArrayFunctions.cs) as parts of an expression: the running totals, the
    ///     differences, the quantiles and np.take. Each is np.*'s own call, over arrays that the expression around it computes.
    /// </summary>
    /// <remarks>
    ///     np.* is the reference here: its functions have parity tests of their own, and block S3 of the oracle's
    ///     <c>evaluate_statements.jsonl</c> compares the expressions with NumPy. np.isin and np.nan_to_num:
    ///     <c>NDEvaluateFunctionTests</c>. The medians and the NaN-skipping spreads are reductions:
    ///     <c>NDEvaluateReductionKeywordTests</c>.
    /// </remarks>
    [TestClass]
    public class NDEvaluateArrayFunctionTests
    {
        /// <summary>Runs a call and says what came of it: dtype, shape, strides and bytes, or the error.</summary>
        /// <param name="call">The call.</param>
        /// <returns>The text.</returns>
        private static string Outcome(Func<NDArray> call)
        {
            NDArray r;
            try
            {
                r = call();
            }
            catch (Exception e)
            {
                return $"{(e is TypeError ? nameof(TypeError) : e.GetType().Name)}: {e.Message}";
            }

            using var dense = r.copy('C');
            return $"{r.dtype} ({string.Join(",", r.shape)}) [{string.Join(",", r.shape.Select((d, i) => d == 1 ? 0 : r.strides[i]))}] {(r.typecode == NPTypeCode.String ? r.ToString(false) : Convert.ToHexString(dense.tobytes()))}";
        }

        /// <summary>A draw of one function: the node over an expression, and the call over its array.</summary>
        /// <param name="rng">The source.</param>
        /// <param name="nd">The rank of the operand; an axis is now and then one that is not there.</param>
        /// <returns>A description, the node and the call.</returns>
        private static (string What, Func<NDExpr, NDExpr> Node, Func<NDArray, NDArray> Call) Draw(System.Random rng, int nd)
        {
            int axis = rng.Next(-nd - (rng.Next(8) == 0 ? 1 : 0), nd + (rng.Next(8) == 0 ? 1 : 0));
            int? along = rng.Next(3) == 0 ? null : axis;
            DType dtype = rng.Next(3) == 0 ? new[] { np.float64, np.float32, np.int64, np.complex128 }[rng.Next(4)] : null;
            switch (rng.Next(11))
            {
                case 6:
                {
                    bool initial = rng.Next(2) == 0;
                    return rng.Next(2) == 0
                        ? ($"cumulative_sum({along}, {dtype}, {initial})", x => NDExpr.CumulativeSum(x, along, dtype, initial), x => np.cumulative_sum(x, along, dtype, null, initial))
                        : ($"cumulative_prod({along}, {dtype}, {initial})", x => NDExpr.CumulativeProd(x, along, dtype, initial), x => np.cumulative_prod(x, along, dtype, null, initial));
                }
                case 7:
                {
                    NDArray end = rng.Next(2) == 0 ? new NDArray[] { 7, 2.5f, np.array(new sbyte[] { 1, 2 }) }[rng.Next(3)] : null, begin = rng.Next(3) == 0 ? 3 : null;
                    return ($"ediff1d({end}, {begin})", x => NDExpr.Ediff1d(x, end is null ? null : NDExpr.Arr(end), begin is null ? null : NDExpr.Arr(begin)), x => np.ediff1d(x, end, begin));
                }
                case 8:
                {
                    double? discont = rng.Next(3) == 0 ? 3.5 : null;
                    NDArray period = rng.Next(3) switch { 0 => null, 1 => np.array(6L), _ => np.array(4.0) };
                    return ($"unwrap({discont}, {axis}, {period})", x => NDExpr.Unwrap(x, discont, axis, period is null ? null : NDExpr.Arr(period)), x => np.unwrap(x, discont, axis, period));
                }
                case 9:
                {
                    double dx = rng.Next(2) == 0 ? 1 : 0.25;
                    return ($"trapezoid({dx}, {axis})", x => NDExpr.Trapezoid(x, null, dx, axis), x => np.trapezoid(x, null, dx, axis));
                }
                case 10:
                {
                    // The positions: a row as long as the axis or not, or an array of its own shape.
                    int length = rng.Next(2, 5);
                    NDArray at = rng.Next(3) == 0 && nd > 1 ? np.arange(24f).reshape(2, 3, 4) : np.arange(length) * 0.5;
                    return ($"trapezoid at ({string.Join(",", at.shape)}), {axis}", x => NDExpr.Trapezoid(x, at, axis: axis), x => np.trapezoid(x, at, axis: axis));
                }
                case 0: return ($"cumsum({along}, {dtype})", x => NDExpr.CumSum(x, along, dtype), x => np.cumsum(x, along, dtype));
                case 1: return ($"cumprod({along}, {dtype})", x => NDExpr.CumProd(x, along, dtype), x => np.cumprod(x, along, dtype));
                case 2: return rng.Next(2) == 0 ? ($"nancumsum({along}, {dtype})", x => NDExpr.NanCumSum(x, along, dtype), x => np.nancumsum(x, along, dtype)) : ($"nancumprod({along}, {dtype})", x => NDExpr.NanCumProd(x, along, dtype), x => np.nancumprod(x, along, dtype));
                case 3:
                {
                    int n = rng.Next(12) == 0 ? -1 : rng.Next(4);
                    NDArray prepend = rng.Next(3) == 0 ? new NDArray[] { 1, 2.5, 3f, (NDArray)(sbyte)4 }[rng.Next(4)] : null, append = rng.Next(3) == 0 ? new NDArray[] { 7, 0.5f }[rng.Next(2)] : null;
                    return ($"diff({n}, {axis}, {prepend}, {append})", x => NDExpr.Diff(x, n, axis, prepend is null ? null : NDExpr.Arr(prepend), append is null ? null : NDExpr.Arr(append)),
                        x => n == 0 ? np.diff(x, n, axis, prepend, append).copy('K') : np.diff(x, n, axis, prepend, append));   // of no difference: x itself, and the caller's own here
                }
                case 4:
                {
                    NDArray indices = rng.Next(4) switch { 0 => 1, 1 => np.array(new[] { 0, -1, 2 }), 2 => np.array(new[,] { { 1, 0 }, { 5, -7 } }), _ => np.array(new[] { 0.5 }) };
                    string mode = new[] { "raise", "wrap", "clip", "bad" }[rng.Next(rng.Next(6) == 0 ? 4 : 3)];
                    return ($"take({indices}, {along}, {mode})", x => NDExpr.Take(x, indices, along, mode), x => np.take(x, indices, along, null, mode));
                }
                default:
                {
                    NDAxis? axes = along is null ? (NDAxis?)null : rng.Next(3) == 0 && nd > 1 ? new NDAxis(0, 1) : new NDAxis(axis);
                    string method = rng.Next(3) == 0 ? new[] { "lower", "nearest", "hazen", "inverted_cdf", "no such" }[rng.Next(5)] : "linear";
                    bool keepdims = rng.Next(2) == 0, nan = rng.Next(2) == 0;
                    return rng.Next(2) == 0
                        ? rng.Next(4) switch
                        {
                            0 => ($"percentile 30 {axes} {method} {keepdims} {nan}", x => nan ? NDExpr.NanPercentile(x, 30, axes, method, keepdims) : NDExpr.Percentile(x, 30, axes, method, keepdims),
                                x => nan ? np.nanpercentile(x, 30, axes, null, false, method, keepdims) : np.percentile(x, 30, axes, null, false, method, keepdims)),
                            1 => ($"percentile of an array {axes} {method} {keepdims}", x => NDExpr.Percentile(x, np.array(new[] { 5.0, 50, 95 }), axes, method, keepdims), x => np.percentile(x, np.array(new[] { 5.0, 50, 95 }), axes, null, false, method, keepdims)),
                            2 => ($"percentile 130 {axes}", x => NDExpr.Percentile(x, 130, axes), x => np.percentile(x, 130, axes)),
                            _ => ($"percentile of float32s {axes}", x => NDExpr.Percentile(x, np.array(new[] { 25f, 75f }), axes), x => np.percentile(x, np.array(new[] { 25f, 75f }), axes)),
                        }
                        : rng.Next(3) switch
                        {
                            0 => ($"quantile 0.3 {axes} {method} {keepdims} {nan}", x => nan ? NDExpr.NanQuantile(x, 0.3, axes, method, keepdims) : NDExpr.Quantile(x, 0.3, axes, method, keepdims),
                                x => nan ? np.nanquantile(x, 0.3, axes, null, false, method, keepdims) : np.quantile(x, 0.3, axes, null, false, method, keepdims)),
                            1 => ($"quantile 1 {axes} {keepdims}", x => NDExpr.Quantile(x, 1, axes, keepdims: keepdims), x => np.quantile(x, 1, axes, keepdims: keepdims)),
                            _ => ($"weighted quantile {axes}", x => NDExpr.Quantile(x, 0.5, axes, "inverted_cdf", weights: NDExpr.Abs(x) + 1), x => np.quantile(x, 0.5, axes, method: "inverted_cdf", weights: np.add(np.abs(x), 1))),
                        };
                }
            }
        }

        /// <summary>
        ///     An <c>out=</c> is what np.evaluate returns, itself and not an array over its memory, when it is one of the operands too and
        ///     when there is nothing to write.
        /// </summary>
        /// <param name="n">The length of the operands.</param>
        [NDScoped]
        [TestMethod]
        [DataRow(0), DataRow(3), DataRow(40)]
        public void Out_IsReturnedAsItIs(int n)
        {
            var other = np.arange((double)n) * 3 % 4;
            using var scope = new AssertionScope();
            foreach (var (name, of) in new (string, Func<NDExpr, NDExpr>)[]
                     {
                         ("fmax(b, o)", o => NDExpr.FMax(other, o)), ("fmin(o, b)", o => NDExpr.FMin(o, other)), ("fmax(o * 2, b)", o => NDExpr.FMax(o * 2, other)), ("cumsum(o)", o => NDExpr.CumSum(o)), ("cumprod(o)", o => NDExpr.CumProd(o, 0)),
                         ("nancumsum(o)", o => NDExpr.NanCumSum(o)), ("o + b", o => o + other), ("o * 2 + b", o => o * 2 + other), ("sqrt(o)", o => NDExpr.Sqrt(o)), ("o", o => o), ("o - mean(b)", o => o - NDExpr.Sum(other)),
                         ("diff(o, 0)", o => NDExpr.Diff(o, 0)), ("where(o > b, o, b)", o => NDExpr.Where(o > other, o, other)), ("clip(o, 1, None)", o => NDExpr.Clip(o, 1.0, null)), ("sort-free take", o => NDExpr.Take(o, np.arange(n), 0, "clip")),
                     })
            {
                NDArray o = np.arange((double)n) + 0.5, expected = np.evaluate(of(o.copy()));
                np.evaluate(of(o), @out: o).Should().BeSameAs(o, name);
                o.tobytes().Should().Equal(expected.tobytes(), name);
            }
        }

        /// <summary>
        ///     Every function with random arguments, over every dtype and in five layouts, of an array and of a computed one, alone and
        ///     inside an expression: the dtype, shape, memory order and bytes of np.*'s calls, or their refusal. The dtype and the shape
        ///     that the node says beforehand are the result's.
        /// </summary>
        [NDScoped]
        [TestMethod]
        public void RandomCalls_AreNps()
        {
            var rng = new System.Random(24);
            int answers = 0, refusals = 0;
            using var scope = new AssertionScope();
            foreach (var type in new[]
                     {
                         NPTypeCode.Boolean, NPTypeCode.SByte, NPTypeCode.Byte, NPTypeCode.Int16, NPTypeCode.UInt16, NPTypeCode.Int32, NPTypeCode.UInt32, NPTypeCode.Int64, NPTypeCode.UInt64, NPTypeCode.Char, NPTypeCode.Half,
                         NPTypeCode.Single, NPTypeCode.Double, NPTypeCode.Decimal, NPTypeCode.Complex,
                     })
            {
                var c = (np.arange(24) * 7 % 11 - (type.IsUnsigned() || type is NPTypeCode.Boolean or NPTypeCode.Char ? 0 : 4)).reshape(2, 3, 4).astype(type);
                foreach (var (layout, x) in new[] { ("C", c), ("F", c.copy('F')), ("reversed", c["::-1, :, ::-1"]), ("a matrix", c["1"]), ("a row", c["1, 2"]) })
                    for (int draw = 0; draw < 24; draw++)
                    {
                        var (what, node, call) = Draw(rng, x.ndim);
                        string where = $"of {what} over {type}, {layout}", expected = Outcome(() => call(x));
                        Outcome(() => np.evaluate(node(x))).Should().Be(expected, where);
                        if (type != NPTypeCode.Boolean)
                            Outcome(() => np.evaluate(node((NDExpr)x + x))).Should().Be(Outcome(() => call(np.add(x, x))), "{0}, computed", where);
                        Outcome(() => np.evaluate(node(x) * 2)).Should().Be(Outcome(() => np.multiply(call(x), 2)), "{0}, times 2", where);

                        bool isRefused = expected.Contains("Error: ") || expected.Contains("Exception: ");
                        if (isRefused)
                        {
                            refusals++;
                            continue;
                        }

                        answers++;
                        var program = node(x).GetProgram(null, out var inputs, out _);
                        program.ResultType.Should().Be(np.evaluate(node(x)).typecode, "it was announced {0}", where);
                        var function = (ArrayFunctionNode)program.Bound;
                        var shapes = Enumerable.Range(0, function.OperandCount).Select(i => function.OperandAt(i) is InputNode leaf ? inputs[leaf.Index].Shape : function.OperandAt(i) is ConstNode ? Shape.NewScalar() : x.Shape).ToArray();
                        function.TryShapeOver(shapes, out var shape).Should().BeTrue(where);
                        shape.dimensions.Should().Equal(np.evaluate(node(x)).shape, "it was announced {0}", where);
                    }
            }

            answers.Should().BeGreaterThan(1000);
            refusals.Should().BeGreaterThan(200);
        }

        /// <summary>
        ///     Two calls that differ in one setting are two programs: over one array each gives its own function's answer, whichever
        ///     was compiled first.
        /// </summary>
        [NDScoped]
        [TestMethod]
        public void OneSettingApart_AreTwoPrograms()
        {
            var x = np.array(new[] { 0.5, 4, 8.25, 1, 7, 2.5, 6, 3 });
            NDExpr X = x;
            var calls = new List<(string, Func<NDExpr>, Func<NDArray>)>();
            foreach (double? discont in new double?[] { null, 3.5, 5, 7 })
                foreach (NDArray period in new NDArray[] { null, 6.0, 4.0 })
                    calls.Add(($"unwrap({discont}, {period})", () => NDExpr.Unwrap(X, discont, period: period is null ? null : NDExpr.Arr(period)), () => np.unwrap(x, discont, period: period)));
            foreach (string method in new[] { "linear", "inverted_cdf", "averaged_inverted_cdf", "closest_observation", "interpolated_inverted_cdf", "hazen", "weibull", "median_unbiased", "normal_unbiased", "lower", "higher", "midpoint", "nearest" })
            {
                calls.Add(($"quantile {method}", () => NDExpr.Quantile(X, 0.3, method: method), () => np.quantile(x, 0.3, method: method)));
                calls.Add(($"nanpercentile {method}", () => NDExpr.NanPercentile(X, 30.0, method: method), () => np.nanpercentile(x, 30.0, method: method)));
            }

            using var scope = new AssertionScope();
            var answers = new HashSet<string>();
            for (int round = 0; round < 2; round++)
                foreach (var (what, expression, call) in calls)
                {
                    string expected = Outcome(call);
                    Outcome(() => np.evaluate(expression())).Should().Be(expected, "of {0}, round {1}", what, round);
                    answers.Add(expected);
                }

            answers.Count.Should().BeGreaterThan(12, "the settings show in the answers");
        }

        /// <summary>A robust z-score, a drawdown, a histogram stretch, a table looked up: the formulas these functions are for, against the
        ///     same statements.</summary>
        [NDScoped]
        [TestMethod]
        public void Formulas_AreTheirStatements()
        {
            var x = np.array(new[] { 3.0, -1, 4, 1, -5, 9, 2, -6, 5, 3, 5, 8, 9, 7, -9, 3 }).reshape(4, 4);
            NDExpr X = x;
            var palette = np.arange(12f).reshape(4, 3) / 7;
            var pixels = np.array(new[,] { { 0, 3, 1 }, { 2, 2, 0 } });
            using var scope = new AssertionScope();
            foreach (var (name, expression, statements) in new (string, Func<NDExpr>, Func<NDArray>)[]
                     {
                         ("robust z-score", () => (X - NDExpr.Median(X)) / NDExpr.Median(NDExpr.Abs(X - NDExpr.Median(X))), () => np.divide(np.subtract(x, np.median(x)), np.median(np.abs(np.subtract(x, np.median(x)))))),
                         ("of every row", () => (X - NDExpr.Median(X, 1, keepdims: true)) / NDExpr.NanStd(X, 1, ddof: 1, keepdims: true),
                             () => np.divide(np.subtract(x, np.median(x, 1, keepdims: true)), np.nanstd(x, 1, ddof: 1, keepdims: true))),
                         ("share of the running total", () => NDExpr.CumSum(NDExpr.Abs(X), 0) / NDExpr.Sum(NDExpr.Abs(X), 0), () => np.divide(np.cumsum(np.abs(x), 0), np.sum(np.abs(x), 0))),
                         ("growth", () => NDExpr.CumProd(1 + X / 100, 1) - 1, () => np.subtract(np.cumprod(np.add(1, np.divide(x, 100)), 1), 1)),
                         ("speed", () => NDExpr.Diff(X * X, axis: 0) / 0.5, () => np.divide(np.diff(np.multiply(x, x), axis: 0), 0.5)),
                         ("moving average by differences", () => NDExpr.Diff(NDExpr.CumSum(X), prepend: 0.0) - NDExpr.Quantile(X, 0.5), () => np.subtract(np.diff(np.cumsum(x), prepend: 0.0), np.quantile(x, 0.5))),
                         ("energy", () => NDExpr.Trapezoid(X * X, np.arange(4) / 10.0) / 2, () => np.divide(np.trapezoid(np.multiply(x, x), np.arange(4) / 10.0), 2)),
                         ("phase", () => NDExpr.Unwrap(NDExpr.ATan2(X, 2), axis: 0) / System.Math.PI, () => np.divide(np.unwrap(np.arctan2(x, 2), axis: 0), System.Math.PI)),
                         ("where each row begins", () => NDExpr.CumulativeSum(NDExpr.CountNonzero(X > 0, 1), include_initial: true) + 1, () => np.add(np.cumulative_sum(np.count_nonzero(np.greater(x, 0), 1), include_initial: true), 1)),
                         ("what changed", () => NDExpr.Ediff1d(X, to_begin: 1.0) != 0, () => np.not_equal(np.ediff1d(x, to_begin: 1.0), 0)),
                         ("stretch between the percentiles", () => NDExpr.Clip((X - NDExpr.Percentile(X, 2)) / (NDExpr.Percentile(X, 98) - NDExpr.Percentile(X, 2)), 0, 1),
                             () => np.clip(np.divide(np.subtract(x, np.percentile(x, 2)), np.subtract(np.percentile(x, 98), np.percentile(x, 2))), 0, 1)),
                         ("a palette", () => NDExpr.Take(palette, pixels, 0) * 0.5f + 0.25f, () => np.add(np.multiply(np.take(palette, pixels, 0), 0.5f), 0.25f)),
                         ("positions computed", () => NDExpr.Take(X, NDExpr.NanArgMax(X, 1) + 4 * (NDExpr)np.arange(4)), () => np.take(x, np.add(np.nanargmax(x, 1), np.multiply(4, np.arange(4))))),
                     })
                Outcome(() => np.evaluate(expression())).Should().Be(Outcome(statements), "of {0}", name);
        }

        /// <summary>
        ///     <c>out=</c> of an expression that is one of these functions is the function's own: np.cumsum writes into it whatever its dtype,
        ///     and refuses one of another shape in its words. np.diff has none, so its result is copied as an elementwise one is. Any other
        ///     keyword makes the result an operand of the last step.
        /// </summary>
        [NDScoped]
        [TestMethod]
        public void Out_IsTheFunctionsOwn()
        {
            var x = np.arange(6.0).reshape(2, 3) + 0.5;
            NDExpr X = x;
            using var scope = new AssertionScope();
            foreach (var (what, expression, call) in new (string, Func<NDExpr>, Func<NDArray, NDArray>)[]
                     {
                         ("cumsum", () => NDExpr.CumSum(X, 1), o => np.cumsum(x, 1, @out: o)), ("of a computed operand", () => NDExpr.CumSum(X * 2, 1), o => np.cumsum(x * 2, 1, @out: o)),
                         ("take", () => NDExpr.Take(X, np.array(new[] { 2, 0, 1 }), 1), o => np.take(x, np.array(new[] { 2, 0, 1 }), 1, o)),
                         ("percentile", () => NDExpr.Percentile(X, np.array(new[] { 10.0, 90 }), 1), o => np.percentile(x, np.array(new[] { 10.0, 90 }), 1, o)), ("median", () => NDExpr.Median(X, 0), o => np.median(x, 0, o)),
                         ("nanvar", () => NDExpr.NanVar(X, 0), o => np.nanvar(x, 0, null, o)), ("cumulative_sum", () => NDExpr.CumulativeSum(X, 0, include_initial: true), o => np.cumulative_sum(x, 0, null, o, true)),
                     })
                foreach (var make in new Func<NDArray>[]
                         {
                             () => np.zeros(new Shape(2, 3)), () => np.zeros(new Shape(2, 3), np.int32), () => np.zeros(new Shape(2, 3), np.float32), () => np.zeros(new Shape(2, 2)), () => np.zeros(3), () => np.zeros(new Shape(3), np.int64), () => np.zeros(new Shape(3, 2)),
                         })
                {
                    NDArray mine = make(), theirs = make();
                    string into = $"{what} into ({string.Join(",", mine.shape)}) {mine.dtype}";
                    Outcome(() => np.evaluate(expression(), @out: mine)).Should().Be(Outcome(() => call(theirs)), into);
                    mine.ToArray<double>().Should().Equal(theirs.ToArray<double>(), into);
                }

            var differences = np.zeros(new Shape(2, 2));
            np.evaluate(NDExpr.Diff(X), @out: differences).Should().BeSameAs(differences);
            differences.ToArray<double>().Should().Equal(1, 1, 1, 1);
            ((Action)(() => np.evaluate(NDExpr.Diff(X), @out: np.zeros(new Shape(2, 2), np.int32)))).Should().Throw<TypeError>("float64 does not go into int32 under same_kind");
            np.evaluate(NDExpr.CumSum(X, 1), @out: np.zeros(new Shape(2, 3), np.float32), casting: "same_kind").ToArray<float>().Should().Equal(0.5f, 2, 4.5f, 3.5f, 8, 13.5f);
            ((Action)(() => np.evaluate(NDExpr.CumSum(X, 1), @out: np.zeros(new Shape(2, 3), np.int32), casting: "same_kind"))).Should().Throw<TypeError>("the rule that was asked for");

            var kept = np.full(new Shape(2, 3), -1.0);
            np.evaluate(NDExpr.CumSum(X, 1), @out: kept, where: x > 2).ToArray<double>().Should().Equal(-1, -1, 4.5, 3.5, 8, 13.5);
            np.evaluate(NDExpr.CumSum(X, 1), dtype: np.int32).ToArray<int>().Should().Equal(0, 2, 4, 3, 8, 13);
            np.evaluate(NDExpr.CumSum(X, 1), order: 'F').strides.Should().Equal(8, 16);
            np.evaluate(NDExpr.CumSum(x.copy('F'), 1), order: 'A').strides.Should().Equal(8, 16);
        }

        /// <summary>
        ///     Regression pin (2026-12-23): the build of a program asks np.trapezoid for its dtype, and np.trapezoid evaluates an
        ///     expression itself. That one emptied the list of what the outer expression calls and of its literals: the first
        ///     evaluation of a formula ended in a null reference inside its kernel.
        /// </summary>
        /// <remarks>Each expression here is evaluated for the first time, which is the call that builds: the structures are met nowhere
        ///     else. Two threads' scratches never meet, and a build two levels deep is one more of the same.</remarks>
        [NDScoped]
        [TestMethod]
        public void ProgramBuilds_MayEvaluateExpressions()
        {
            var x = np.arange(9.0);
            int calls = 0;
            double Half(double v)
            {
                calls++;
                return v / 2;
            }

            var called = NDExpr.Call((Func<double, double>)Half, x);
            np.evaluate(NDExpr.Trapezoid(called * 3.25 + 1.5, dx: 0.125) - 7.75).ToArray<double>().Should().Equal(np.trapezoid(x / 2 * 3.25 + 1.5, dx: 0.125).ToArray<double>().Select(v => v - 7.75));
            calls.Should().Be(9);
            np.evaluate(NDExpr.Trapezoid(called, NDExpr.CumSum(called + 0.375)) * 2.625).ToArray<double>().Should().Equal(np.multiply(np.trapezoid(x / 2, np.cumsum(x / 2 + 0.375)), 2.625).ToArray<double>());
            np.evaluate(NDExpr.Trapezoid(NDExpr.Input(1) * 5.125) + NDExpr.Input(0), new NDArray[] { x, x + 1 }).ToArray<double>().Should().Equal(np.add(np.trapezoid((x + 1) * 5.125), x).ToArray<double>());
        }

        /// <summary>
        ///     The result is an array of the caller's own, and the operands stay the caller's: np.diff without a difference to take gives
        ///     its operand back, which an evaluation copies.
        /// </summary>
        [TestMethod]
        public void Results_AreTheCallersOwn()
        {
            using var x = np.arange(4.0);
            var same = np.evaluate(NDExpr.Diff(x, 0));
            same.Should().NotBeSameAs(x);
            same[0] = 9.0;
            same.Dispose();
            x.IsDisposed.Should().BeFalse();
            x.ToArray<double>().Should().Equal(new double[] { 0, 1, 2, 3 }, "nothing was written into it");
            np.evaluate(NDExpr.Diff(x, 0) + 1).ToArray<double>().Should().Equal(1, 2, 3, 4);
            np.evaluate(NDExpr.Diff((NDExpr)x * 2, 0)).ToArray<double>().Should().Equal(0, 2, 4, 6);
            x.ToArray<double>().Should().Equal(0, 1, 2, 3);

            var one = np.evaluate(NDExpr.Take(x, 2));
            one.ndim.Should().Be(0);
            one.flags.writeable.Should().BeTrue("a number too is an array that may be written");
            np.evaluate(NDExpr.Percentile(x, 50)).flags.writeable.Should().BeTrue();
        }

        /// <summary>
        ///     Over a matrix these are np.*'s calls over the matrix, whose results decide what is computed around them: np.cumsum without
        ///     an axis is 1 x N, np.take by a row of positions a matrix.
        /// </summary>
        [NDScoped]
        [TestMethod]
        public void Matrices_AreHandedOn()
        {
            var plain = np.arange(9.0).reshape(3, 3) % 5;
            var m = np.asmatrix(plain);
            var rows = np.array(new[] { 2, 0 });
            using var scope = new AssertionScope();
            foreach (var (what, expression, call) in new (string, Func<NDExpr, NDExpr>, Func<NDArray, NDArray>)[]
                     {
                         ("cumsum", x => NDExpr.CumSum(x), x => np.cumsum(x)), ("cumsum along", x => NDExpr.CumSum(x * 2, 1), x => np.cumsum(np.multiply(x, 2), 1)), ("diff", x => NDExpr.Diff(x, axis: 0), x => np.diff(x, axis: 0)),
                         ("take", x => NDExpr.Take(x, rows), x => np.take(x, rows)), ("take rows", x => NDExpr.Take(x, rows, 0) + 1, x => np.add(np.take(x, rows, 0), 1)), ("take one", x => NDExpr.Take(x, 4), x => np.take(x, 4)),
                         ("percentile", x => NDExpr.Percentile(x, 50, 0), x => np.percentile(x, 50, 0)), ("percentiles", x => NDExpr.Percentile(x * 2, np.array(new[] { 5.0, 50, 95 }), 0), x => np.percentile(np.multiply(x, 2), np.array(new[] { 5.0, 50, 95 }), 0)),
                         ("median", x => x - NDExpr.Median(x, 1), x => np.subtract(x, np.median(x, 1))), ("nanvar", x => NDExpr.NanVar(x, 0), x => np.nanvar(x, 0)), ("isin", x => NDExpr.IsIn(x, rows) & (x > 1), x => np.bitwise_and(np.isin(x, rows), np.greater(x, 1))),
                         ("unwrap", x => NDExpr.Unwrap(x * 3), x => np.unwrap(np.multiply(x, 3))), ("trapezoid", x => NDExpr.Trapezoid(x, axis: 0), x => np.trapezoid(x, axis: 0)), ("ediff1d", x => NDExpr.Ediff1d(x), x => np.ediff1d(x)),
                         ("cumulative_sum", x => NDExpr.CumulativeSum(x, 1, include_initial: true), x => np.cumulative_sum(x, 1, include_initial: true)), ("unwrap inside", x => NDExpr.Unwrap(x) + 1, x => np.add(np.unwrap(x), 1)),
                         ("nan_to_num", x => NDExpr.NanToNum(x / 0, np.zeros(3)), x => np.nan_to_num(np.divide(x, 0), nan: np.zeros(3))), ("nothing", x => NDExpr.Diff(x, 0), x => np.diff(x, 0)), ("one row's total", x => NDExpr.CumSum(NDExpr.Take(x, 1, 0), 0) + 1, x => np.add(np.cumsum(np.take(x, 1, 0), 0), 1)), ("of nothing", x => NDExpr.Diff(x * 2, 0) + 1, x => np.add(np.multiply(x, 2), 1)),
                     })
            {
                string expected = Outcome(() => call(m));
                Outcome(() => np.evaluate(expression(m))).Should().Be(expected, "of {0}", what);
                np.evaluate(expression(m)).GetType().Should().Be(call(m).GetType(), "of {0}", what);
                if (expression(m) is not ReduceNode)   // which has a dtype of its own
                {
                    Outcome(() => np.evaluate(expression(m), dtype: np.complex128)).Should().Be(Outcome(() => call(m).astype(np.complex128)), "of {0} and cast", what);
                    np.evaluate(expression(m), dtype: np.complex128).GetType().Should().Be(call(m).GetType(), "of {0} and cast", what);
                }

                if (what is "take" or "take rows" or "percentiles" or "isin" or "nan_to_num")
                    continue;   // these embed an array, and an expression does so with all of them or with none
                Outcome(() => np.evaluate(expression(NDExpr.Input(0)), new NDArray[] { m })).Should().Be(expected, "of {0} by position", what);
                np.evaluate(expression(NDExpr.Input(0)), new NDArray[] { m }).GetType().Should().Be(call(m).GetType(), "of {0} by position", what);
            }

            var same = np.evaluate(NDExpr.Diff(m, 0));
            same[0, 0] = 7.0;
            plain.GetDouble(0, 0).Should().Be(0, "the answer is the caller's own");
            var narrow = np.evaluate(NDExpr.CumSum(m), dtype: np.float32);
            narrow.Should().BeOfType<NDMatrix>();
            narrow.shape.Should().Equal(new long[] { 1, 9 }, "a keyword leaves what the function made of the matrix");
            var into = np.zeros(new Shape(3, 3));
            np.evaluate(NDExpr.CumSum(m, 0), @out: into).Should().BeSameAs(into);
            into.ToArray<double>().Should().Equal(np.cumsum(plain, 0).ToArray<double>());
        }

        /// <summary>Text goes to np.* as it is: a running concatenation, elements taken by position, and refusals.</summary>
        [NDScoped]
        [TestMethod]
        public void Text_IsNpsToAnswer()
        {
            var words = np.array(new[] { "b", "ab", "", "c" });
            var variable = words.astype(np.dtypes.StringDType());
            var some = np.array(new[] { 2, 1, 1 });
            using var scope = new AssertionScope();
            foreach (var text in new[] { words, variable })
            {
                foreach (var (what, expression, call) in new (string, Func<NDExpr, NDExpr>, Func<NDArray, NDArray>)[]
                         {
                             ("cumsum", x => NDExpr.CumSum(x), x => np.cumsum(x)), ("take", x => NDExpr.Take(x, some), x => np.take(x, some)), ("diff", x => NDExpr.Diff(x), x => np.diff(x)), ("median", x => NDExpr.Median(x), x => np.median(x)),
                             ("percentile", x => NDExpr.Percentile(x, 50, method: "lower"), x => np.percentile(x, 50, method: "lower")), ("nanargmax", x => NDExpr.NanArgMax(x), x => np.nanargmax(x, (int?)null)), ("nanstd", x => NDExpr.NanStd(x), x => np.nanstd(x)),
                             ("diff of nothing", x => NDExpr.Diff(x, 0), x => np.diff(x, 0)),
                         })
                    Outcome(() => np.evaluate(expression(text))).Should().Be(Outcome(() => call(text)), "np.{0} of {1}", what, text.dtype);
                np.evaluate(NDExpr.StrLen(NDExpr.Take(text, some)) + NDExpr.NanArgMax(text)).ToArray<long>().Should().Equal(3, 5, 5);
            }
        }

        /// <summary>An operand that does not fit what these give is refused by NumPy's first statement that fails, which knows their
        ///     shapes.</summary>
        [NDScoped]
        [TestMethod]
        public void Shapes_AreKnownToTheRefusals()
        {
            NDExpr x = np.arange(12.0).reshape(3, 4), five = np.arange(5.0);
            using var scope = new AssertionScope();
            foreach (var (expression, shapes) in new (NDExpr, string)[]
                     {
                         (NDExpr.CumSum(x) + five, "(12,) (5,) "), (NDExpr.CumSum(x, 0) + five, "(3,4) (5,) "), (NDExpr.Diff(x) * five, "(3,3) (5,) "), (NDExpr.Diff(x, 2, 0, prepend: 1.0) * five, "(2,4) (5,) "),
                         (NDExpr.CumulativeProd(x, 0, null, true) + five, "(4,4) (5,) "), (NDExpr.Ediff1d(x, 1.0) + five, "(12,) (5,) "), (NDExpr.Trapezoid(x) + five, "(3,) (5,) "), (NDExpr.Trapezoid(x, np.ones(new Shape(2, 1, 4))) + five, "(2,3) (5,) "), (NDExpr.Trapezoid(x, np.ones(new Shape(2, 1, 4)), axis: 0) + five, "(2,4) (5,) "),
                         ((NDExpr.Take(NDExpr.Sum(x), np.array(new[] { 0, 0 }), 0) + five) * NDExpr.Arr(np.ones(3)), "(2,) (5,) "), (NDExpr.Unwrap(x) + five, "(3,4) (5,) "), (NDExpr.Take(x, np.arange(6) % 3, 1) - five, "(3,6) (5,) "), (NDExpr.Percentile(x, np.array(new[] { 1.0, 2 }), 0) / five, "(2,4) (5,) "), (NDExpr.Median(x, 1) + five, "(3,) (5,) "),
                         (NDExpr.NanPercentile(NDExpr.Arr(np.zeros(new Shape(0, 4))), np.array(new[] { 1.0, 2 }), 0) + five, "(4,) (5,) "),
                         (x * five + NDExpr.CumSum(x, 7), "(3,4) (5,) "), (NDExpr.IsIn(x, five) | NDExpr.IsIn(five, x), "(3,4) (5,) "),
                     })
                ((Action)(() => np.evaluate(expression))).Should().Throw<IncorrectShapeException>("of {0}", expression).WithMessage("operands could not be broadcast together with shapes " + shapes);
            ((Action)(() => np.evaluate(NDExpr.CumSum(x, 7) + x * five))).Should().Throw<AxisError>("the running total stands first");
        }
    }
}
