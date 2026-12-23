using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Runtime.InteropServices;
using AwesomeAssertions.Execution;
using NumSharp.Backends.Iteration;

namespace NumSharp.Tests.Backends.Iterators
{
    /// <summary>
    ///     A reduction node takes its np.* function's arguments, by NumPy's names, in NumPy's order and with its defaults:
    ///     <c>np.evaluate(NDExpr.Sum(tree, axis, dtype, keepdims, initial, where))</c> is <c>np.sum(t, axis, dtype, ...)</c>.
    ///     Until 2026-12-22 a node took one axis, keepdims and (in the second place, where NumPy has the axis) ddof.
    /// </summary>
    /// <remarks>The NumPy differential is block C13 of the <c>evaluate.jsonl</c> corpus; these tests hold the signature, the
    ///     sweep over NumSharp's dtypes and layouts, and what the corpus grammar cannot express (masks and means that are
    ///     expressions, positional handles, the program cache).</remarks>
    [TestClass]
    public class NDEvaluateReductionKeywordTests
    {
        /// <summary>One call's arguments beside its operand; a function takes those it has.</summary>
        /// <param name="Axis">The axis, a tuple, or null.</param>
        /// <param name="Keepdims">Keep the reduced axes.</param>
        /// <param name="Dtype">The loop dtype, or null.</param>
        /// <param name="Initial">The start value, or null.</param>
        /// <param name="Where">The mask, or null.</param>
        /// <param name="Mean">np.var's precomputed mean, or null.</param>
        /// <param name="Ddof">np.var's ddof.</param>
        /// <param name="Correction">np.var's correction, or null.</param>
        private sealed record Keywords(NDAxis? Axis = null, bool Keepdims = false, DType Dtype = null, NDArray Initial = null,
            NDArray Where = null, NDArray Mean = null, int Ddof = 0, int? Correction = null)
        {
            /// <summary>The call as text, for a failure message.</summary>
            /// <returns>The arguments that were given.</returns>
            public override string ToString()
                => $"axis={Axis?.ToString() ?? "None"}, keepdims={Keepdims}, dtype={Dtype?.ToString() ?? "None"}, initial={Initial is not null}, "
                   + $"where={(Where is null ? "None" : $"({string.Join(",", Where.shape)}) {Where.typecode}")}, mean={Mean is not null}, ddof={Ddof}, correction={Correction}";
        }

        /// <summary>The functions, with the keywords each has beside axis and keepdims.</summary>
        private static readonly (string Function, string Factory, string Keywords)[] Functions =
        {
            ("sum", "Sum", "dtype initial where"), ("prod", "Prod", "dtype initial where"), ("mean", "Mean", "dtype where"),
            ("var", "Var", "dtype where mean ddof correction"), ("std", "Std", "dtype where mean ddof correction"),
            ("min", "Min", "initial where"), ("max", "Max", "initial where"), ("ptp", "Ptp", ""), ("any", "Any", "where"), ("all", "All", "where"),
            ("count_nonzero", "CountNonzero", ""), ("nansum", "NanSum", "dtype initial where"), ("nanprod", "NanProd", "dtype initial where"),
            ("nanmean", "NanMean", "dtype where"), ("nanmin", "NanMin", "initial where"), ("nanmax", "NanMax", "initial where"),
            ("argmax", "ArgMax", ""), ("argmin", "ArgMin", ""), ("nanvar", "NanVar", "dtype where mean ddof correction"), ("nanstd", "NanStd", "dtype where mean ddof correction"),
            ("nanargmax", "NanArgMax", ""), ("nanargmin", "NanArgMin", ""), ("median", "Median", ""), ("nanmedian", "NanMedian", ""),
        };

        /// <summary>The reduction node of a call.</summary>
        /// <param name="function">The function's name.</param>
        /// <param name="x">The reduced expression.</param>
        /// <param name="k">The arguments.</param>
        /// <returns>The node.</returns>
        private static NDExpr Node(string function, NDExpr x, Keywords k)
        {
            static NDExpr Of(NDArray a) => a is null ? null : NDExpr.Arr(a);
            NDExpr initial = Of(k.Initial), where = Of(k.Where), mean = Of(k.Mean);
            return function switch
            {
                "sum" => NDExpr.Sum(x, k.Axis, k.Dtype, k.Keepdims, initial, where),
                "prod" => NDExpr.Prod(x, k.Axis, k.Dtype, k.Keepdims, initial, where),
                "mean" => NDExpr.Mean(x, k.Axis, k.Dtype, k.Keepdims, where),
                "var" => NDExpr.Var(x, k.Axis, k.Dtype, k.Ddof, k.Keepdims, where, mean, k.Correction),
                "std" => NDExpr.Std(x, k.Axis, k.Dtype, k.Ddof, k.Keepdims, where, mean, k.Correction),
                "min" => NDExpr.Min(x, k.Axis, k.Keepdims, initial, where),
                "max" => NDExpr.Max(x, k.Axis, k.Keepdims, initial, where),
                "ptp" => NDExpr.Ptp(x, k.Axis, k.Keepdims),
                "any" => NDExpr.Any(x, k.Axis, k.Keepdims, where),
                "all" => NDExpr.All(x, k.Axis, k.Keepdims, where),
                "count_nonzero" => NDExpr.CountNonzero(x, k.Axis, k.Keepdims),
                "nansum" => NDExpr.NanSum(x, k.Axis, k.Dtype, k.Keepdims, initial, where),
                "nanprod" => NDExpr.NanProd(x, k.Axis, k.Dtype, k.Keepdims, initial, where),
                "nanmean" => NDExpr.NanMean(x, k.Axis, k.Dtype, k.Keepdims, where),
                "nanmin" => NDExpr.NanMin(x, k.Axis, k.Keepdims, initial, where),
                "nanmax" => NDExpr.NanMax(x, k.Axis, k.Keepdims, initial, where),
                "argmax" => NDExpr.ArgMax(x, k.Axis, k.Keepdims),
                "argmin" => NDExpr.ArgMin(x, k.Axis, k.Keepdims),
                "nanvar" => NDExpr.NanVar(x, k.Axis, k.Dtype, k.Ddof, k.Keepdims, where, mean, k.Correction),
                "nanstd" => NDExpr.NanStd(x, k.Axis, k.Dtype, k.Ddof, k.Keepdims, where, mean, k.Correction),
                "nanargmax" => NDExpr.NanArgMax(x, k.Axis, k.Keepdims),
                "nanargmin" => NDExpr.NanArgMin(x, k.Axis, k.Keepdims),
                "median" => NDExpr.Median(x, k.Axis, k.Keepdims),
                "nanmedian" => NDExpr.NanMedian(x, k.Axis, k.Keepdims),
                _ => throw new ArgumentOutOfRangeException(nameof(function), function, null),
            };
        }

        /// <summary>The same call of the np.* function over an array.</summary>
        /// <param name="function">The function's name.</param>
        /// <param name="x">The array.</param>
        /// <param name="k">The arguments.</param>
        /// <returns>The function's result.</returns>
        private static NDArray Call(string function, NDArray x, Keywords k) => function switch
        {
            "sum" => np.sum(x, k.Axis, k.Dtype, null, k.Keepdims, k.Initial, k.Where),
            "prod" => np.prod(x, k.Axis, k.Dtype, null, k.Keepdims, k.Initial, k.Where),
            "mean" => np.mean(x, k.Axis, k.Dtype, null, k.Keepdims, k.Where),
            "var" => np.var(x, k.Axis, k.Dtype, null, k.Ddof, k.Keepdims, k.Where, k.Mean, k.Correction),
            "std" => np.std(x, k.Axis, k.Dtype, null, k.Ddof, k.Keepdims, k.Where, k.Mean, k.Correction),
            "min" => np.min(x, k.Axis, null, k.Keepdims, k.Initial, k.Where),
            "max" => np.max(x, k.Axis, null, k.Keepdims, k.Initial, k.Where),
            "ptp" => np.ptp(x, k.Axis, null, k.Keepdims),
            "any" => np.any(x, k.Axis, null, k.Keepdims, k.Where),
            "all" => np.all(x, k.Axis, null, k.Keepdims, k.Where),
            "count_nonzero" => np.count_nonzero(x, k.Axis, k.Keepdims),
            "nansum" => np.nansum(x, k.Axis, k.Dtype, null, k.Keepdims, k.Initial, k.Where),
            "nanprod" => np.nanprod(x, k.Axis, k.Dtype, null, k.Keepdims, k.Initial, k.Where),
            "nanmean" => np.nanmean(x, k.Axis, k.Dtype, null, k.Keepdims, k.Where),
            "nanmin" => np.nanmin(x, k.Axis, null, k.Keepdims, k.Initial, k.Where),
            "nanmax" => np.nanmax(x, k.Axis, null, k.Keepdims, k.Initial, k.Where),
            "argmax" => np.argmax(x, k.Axis, null, k.Keepdims),
            "argmin" => np.argmin(x, k.Axis, null, k.Keepdims),
            "nanvar" => np.nanvar(x, k.Axis, k.Dtype, null, k.Ddof, k.Keepdims, k.Where, k.Mean, k.Correction),
            "nanstd" => np.nanstd(x, k.Axis, k.Dtype, null, k.Ddof, k.Keepdims, k.Where, k.Mean, k.Correction),
            "nanargmax" => np.nanargmax(x, k.Axis, null, k.Keepdims),
            "nanargmin" => np.nanargmin(x, k.Axis, null, k.Keepdims),
            "median" => np.median(x, k.Axis, null, false, k.Keepdims),
            "nanmedian" => np.nanmedian(x, k.Axis, null, false, k.Keepdims),
            _ => throw new ArgumentOutOfRangeException(nameof(function), function, null),
        };

        /// <summary>What a call gives, as one line: its result's dtype, shape, strides and bytes, or its exception's class and
        ///     NumPy text.</summary>
        /// <param name="call">The call; its result is released here.</param>
        /// <returns>The line.</returns>
        private static unsafe string Outcome(Func<NDArray> call)
        {
            try
            {
                using var r = call();
                using var c = r.copy('C');
                var b = new byte[c.size * c.dtypesize];
                if (b.Length > 0)
                    Marshal.Copy((IntPtr)((byte*)c.Address + c.Shape.offset * c.dtypesize), b, 0, b.Length);
                return $"{r.typecode} ({string.Join(",", r.shape)}) strides [{string.Join(",", r.strides)}] {Convert.ToHexString(b)}";
            }
            catch (Exception e) when (e is not AssertFailedException)
            {
                // An AxisError is an ArgumentOutOfRangeException too: .NET appends the parameter to NumPy's text.
                int tail = e.Message.IndexOf(" (Parameter '", StringComparison.Ordinal);
                return $"{e.GetType().Name}: {(tail < 0 ? e.Message : e.Message[..tail])}";
            }
        }

        /// <summary>
        ///     Every factory has its function's signature: the same names in the same order with the same defaults, <c>out</c>
        ///     (np.evaluate's own argument), np.average's <c>returned</c> (a second result) and np.median's <c>overwrite_input</c> (an
        ///     expression never writes into its operands) apart; and beside it the two
        ///     integer forms every np.* function with an axis has, <c>int</c> and <c>int[]</c>, or <c>int?</c> alone for an
        ///     index and for a function along one axis.
        /// </summary>
        [TestMethod]
        public void EveryFactory_HasItsFunctionsSignature()
        {
            static string Signature(MethodBase m) => string.Join(", ", m.GetParameters().Where(p => p.Name is not ("out" or "returned" or "overwrite_input"))
                .Select(p => p.Name + (p.HasDefaultValue ? "=" + (p.DefaultValue ?? "None") : "")));

            using (new AssertionScope())
                foreach (var (function, factory) in Functions.Select(f => (f.Function, f.Factory)).Concat(new[]
                         {
                             ("average", "Average"), ("percentile", "Percentile"), ("quantile", "Quantile"), ("nanpercentile", "NanPercentile"), ("nanquantile", "NanQuantile"),
                             ("cumsum", "CumSum"), ("cumprod", "CumProd"), ("nancumsum", "NanCumSum"), ("nancumprod", "NanCumProd"), ("diff", "Diff"), ("take", "Take"),
                             ("cumulative_sum", "CumulativeSum"), ("cumulative_prod", "CumulativeProd"), ("ediff1d", "Ediff1d"), ("trapezoid", "Trapezoid"), ("unwrap", "Unwrap"),
                         }))
                {
                    // (np.ediff1d alone has no axis.)
                    MethodInfo[] Of(Type type, string name) => type.GetMethods(BindingFlags.Public | BindingFlags.Static)
                        .Where(m => m.Name == name && (function == "ediff1d" || m.GetParameters().Any(p => p.Name == "axis"))).ToArray();
                    string AxisType(MethodInfo m) => m.GetParameters().SingleOrDefault(p => p.Name == "axis")?.ParameterType.ToString() ?? "no axis";

                    // (np.* over an expression is made from the factory: NDExprNpFunctionTests)
                    MethodInfo[] functions = Of(typeof(np), function).Where(m => m.ReturnType != typeof(NDExpr)).ToArray(), factories = Of(typeof(NDExpr), factory);
                    factories.Select(AxisType).Should().BeEquivalentTo(functions.Select(AxisType), "NDExpr.{0} takes the axes np.{1} takes", factory, function);
                    foreach (var node in factories)
                        Signature(node).Should().Be(Signature(functions.Single(f => AxisType(f) == AxisType(node))), "NDExpr.{0} with {1}", factory, AxisType(node));
                    // NDExpr.Min(x, y) / Max(x, y) are np.minimum / np.maximum, elementwise.
                    typeof(NDExpr).GetMethods(BindingFlags.Public | BindingFlags.Static).Count(m => m.Name == factory)
                        .Should().Be(factories.Length + (factory is "Min" or "Max" ? 1 : 0), "NDExpr.{0} has no other form", factory);
                }
        }

        /// <summary>
        ///     Every function with a random draw of its keywords, over dtypes, layouts and every kind of axis (none, one, a
        ///     tuple of one, of some, of all, the empty tuple, one named twice, one out of range): the result or the refusal of
        ///     the np.* call, and the dtype a compiled handle announces, for a plain array and for a computed one.
        /// </summary>
        [NDScoped]
        [TestMethod]
        public void EveryKeyword_IsItsFunctions()
        {
            var rng = new System.Random(17);
            var axes = new (string Name, NDAxis? Axis)[]
            {
                ("None", null), ("1", 1), ("-1", -1), ("(0, 2)", (0, 2)), ("(1,)", new[] { 1 }), ("()", new int[0]), ("(0, 1, 2)", (0, 1, 2)),
                ("(2, 1)", (2, 1)), ("(0, 0)", (0, 0)), ("5", 5),
            };
            int cells = 0, computed = 0;
            using (new AssertionScope())
                foreach (var dtype in new[]
                         {
                             NPTypeCode.Boolean, NPTypeCode.SByte, NPTypeCode.UInt16, NPTypeCode.Int32, NPTypeCode.UInt64, NPTypeCode.Half,
                             NPTypeCode.Single, NPTypeCode.Double, NPTypeCode.Complex, NPTypeCode.Decimal,
                         })
                {
                    var flat = np.array(Enumerable.Range(0, 60).Select(_ => dtype switch
                    {
                        NPTypeCode.Boolean => rng.Next(2),
                        NPTypeCode.UInt16 or NPTypeCode.UInt64 => rng.Next(0, 9),
                        NPTypeCode.SByte or NPTypeCode.Int32 => rng.Next(-9, 9),
                        _ => System.Math.Round((rng.NextDouble() - 0.4) * 20, 3),
                    }).ToArray()).reshape(3, 4, 5).astype(dtype);
                    var mask = np.array(Enumerable.Range(0, 60).Select(_ => rng.Next(4) > 0).ToArray()).reshape(3, 4, 5);
                    var row = np.array(new[] { true, false, true, true, true });
                    foreach (var (layout, x) in new[] { ("C", flat), ("F", flat.copy('F')), ("reversed", flat["..., ::-1"].copy()["..., ::-1"]) })
                    {
                        NDExpr tree = dtype == NPTypeCode.Boolean ? NDExpr.LogicalNot(NDExpr.LogicalNot(x)) : NDExpr.Arr(x) + NDExpr.Arr(x) - x;
                        NDArray evaluated = np.evaluate(tree);
                        foreach (var (function, _, has) in Functions)
                            foreach (var (axisName, axis) in axes)
                                for (int draw = 0; draw < 2; draw++)
                                {
                                    bool Has(string keyword) => has.Contains(keyword) && rng.Next(3) == 0;
                                    bool keepdims = rng.Next(2) == 0;
                                    var k = new Keywords(axis, keepdims,
                                        Has("dtype") ? new[] { np.float64, np.float32, np.complex128, np.int64 }[rng.Next(4)] : null,
                                        Has("initial") ? new NDArray[] { 3, 2.5, NDArray.Scalar(-1.5f), NDArray.Scalar(7) }[rng.Next(4)] : null,
                                        Has("where") ? new[] { mask, row, mask.copy('F'), (NDArray)true, NDArray.Scalar(false) }[rng.Next(5)] : null,
                                        Ddof: Has("ddof") ? rng.Next(3) : 0,
                                        Correction: Has("correction") ? rng.Next(3) : null);
                                    // np.var's mean= has the shape of the mean over the same axes, kept.
                                    if (Has("mean") && axisName is not ("5" or "(0, 0)") && dtype != NPTypeCode.Decimal)
                                        k = k with { Mean = np.mean(x, axis, keepdims: true) };

                                    string call = $"{function} of {dtype} in {layout}, {k}";
                                    string want = Outcome(() => Call(function, x, k));
                                    Outcome(() => np.evaluate(Node(function, x, k))).Should().Be(want, call);
                                    Outcome(() => np.evaluate(Node(function, tree, k))).Should().Be(Outcome(() => Call(function, evaluated, k)), "{0}, computed", call);
                                    cells++;
                                    if (!want.Contains("Error") && !want.Contains("Exception"))
                                    {
                                        computed++;
                                        Node(function, x, k).Compile().ResultType.ToString().Should().Be(want.Split(' ')[0], "{0}: the announced dtype", call);
                                    }
                                }
                    }
                }
            cells.Should().Be(10 * 3 * 24 * 10 * 2);
            computed.Should().BeGreaterThan(cells / 2, "most calls are legal ones");
        }

        /// <summary>Values printed by NumPy 2.5.4 for each keyword, over <c>x = np.arange(24.).reshape(2, 3, 4) % 7 - 2</c>.</summary>
        [NDScoped]
        [TestMethod]
        public void Keywords_GiveNumPysValues()
        {
            var cells = np.arange(24.0).reshape(2, 3, 4);
            NDExpr x = NDExpr.Arr(cells) % 7.0 - 2.0;
            var big = np.array(new[] { 16777216f, 1f, 1f, 1f });
            double[] Values(NDExpr reduction)
            {
                using var r = np.evaluate(reduction);
                return r.astype(np.float64).ToArray<double>();
            }

            using (new AssertionScope())
            {
                Values(NDExpr.Sum(x, (0, 2))).Should().Equal(2, 13, 3);
                Values(NDExpr.Sum(x, new[] { 0, 1 }, keepdims: true)).Should().Equal(6, 5, 4, 3);
                Values(NDExpr.Sum(x, new int[0])).Length.Should().Be(24, "the empty tuple reduces nothing");
                Values(NDExpr.Sum(x, where: x > 0)).Should().Equal(30);
                Values(NDExpr.Sum(x, 1, initial: 10, where: x > 0)).Should().Equal(12, 13, 15, 13, 17, 15, 12, 13);
                Values(NDExpr.Prod(x, 2, where: NDExpr.NotEqual(x, 0))).Should().Equal(2, -48, -2, 24, 6, 8);
                Values(NDExpr.Max(x, 1, initial: 3, where: x < 2)).Should().Equal(3, 3, 3, 3, 3, 3, 3, 3);
                Values(NDExpr.Min(x, (0, 1), initial: 0)).Should().Equal(-2, -2, -2, -2);
                Values(NDExpr.Mean(x, 2, where: x > 0)).Should().Equal(1, 3, 1.5, 3.5, 2, 4);
                Values(NDExpr.Var(x, 1)).Should().Equal(2.8888888888888893, 2.8888888888888893, 2.888888888888889, 2.8888888888888893,
                    2.8888888888888893, 6, 2.8888888888888893, 2.8888888888888893);
                Values(NDExpr.Var(x, ddof: 1)).Should().Equal(4.195652173913044);
                Values(NDExpr.Std(x, 2, correction: 1)).Should().Equal(
                    1.2909944487358056, 2.6299556396765835, 1.2909944487358056, 2.943920288775949, 1.2909944487358056, 2.6299556396765835);
                Values(NDExpr.Any(x, (0, 1), where: x > 3)).Should().Equal(1, 1, 1, 0);
                Values(NDExpr.CountNonzero(x, (1, 2))).Should().Equal(10, 10);
                Values(NDExpr.Mean(big, dtype: np.float64)).Should().Equal(4194304.75);
                Values(NDExpr.Mean(big)).Should().Equal(4194304);
            }
        }

        /// <summary>
        ///     A mask, a start value and a mean are expressions of their own: each keeps its shape, takes its own dtype and
        ///     never joins the reduced expression's broadcast, and a mean may itself be a reduction.
        /// </summary>
        [NDScoped]
        [TestMethod]
        public void ArgumentsThatAreExpressions_AreStatementsOfTheirOwn()
        {
            var x = np.arange(12.0).reshape(3, 4);
            var row = np.array(new[] { 1.0, -1.0, 2.0, -2.0 });
            var start = NDArray.Scalar(100.0);
            NDExpr t = NDExpr.Arr(x) * 2;
            var evaluated = np.evaluate(t);
            using (new AssertionScope())
            {
                Outcome(() => np.evaluate(NDExpr.Sum(t, 0, where: NDExpr.Arr(row) > 0))).Should().Be(
                    Outcome(() => np.sum(evaluated, 0, where: row > 0)), "the mask is one row");
                Outcome(() => np.evaluate(NDExpr.Sum(t, 1, initial: NDExpr.Arr(start) + 1))).Should().Be(
                    Outcome(() => np.sum(evaluated, 1, initial: 101.0)), "the start value is computed");
                Outcome(() => np.evaluate(NDExpr.Var(t, 1, mean: NDExpr.Mean(t, 1, keepdims: true)))).Should().Be(
                    Outcome(() => np.var(evaluated, 1, mean: np.mean(evaluated, 1, keepdims: true))), "the mean is a reduction");
                Outcome(() => np.evaluate(NDExpr.Std(t, (0, 1), ddof: 1, mean: NDExpr.Mean(t, (0, 1), keepdims: true)))).Should().Be(
                    Outcome(() => np.std(evaluated, (0, 1), ddof: 1, mean: np.mean(evaluated, (0, 1), keepdims: true))));
                // A float fmax is a stage of its own (its answers depend on NumPy's calls): inside a mask too.
                Outcome(() => np.evaluate(NDExpr.Sum(t, 0, where: NDExpr.FMax(x, row) > 3))).Should().Be(
                    Outcome(() => np.sum(evaluated, 0, where: np.fmax(x, row) > 3)));
                Outcome(() => np.evaluate(NDExpr.Max(NDExpr.FMax(x, row), 1, initial: 2, where: NDExpr.Arr(x) < 9))).Should().Be(
                    Outcome(() => np.max(np.fmax(x, row), 1, initial: 2, where: x < 9)));

                Outcome(() => np.evaluate(NDExpr.Sum(t, where: t > NDExpr.Mean(t)))).Should().Be(
                    Outcome(() => np.sum(evaluated, where: evaluated > np.mean(evaluated))), "a reduction inside the mask");
            }
        }

        /// <summary>
        ///     A positional handle numbers the reduced expression's arrays first, then the arguments': the arrays embedded in
        ///     another order, and an array read on both sides, land where they belong.
        /// </summary>
        [NDScoped]
        [TestMethod]
        public void PositionalOperands_ReachEveryArgument()
        {
            var x = np.arange(12.0).reshape(3, 4);
            var mask = x % 3 == 0;
            var start = NDArray.Scalar(5.0);
            NDExpr reduction = NDExpr.Sum(NDExpr.Square(NDExpr.Input(1)), 1, initial: NDExpr.Input(2), where: NDExpr.Input(0));
            var want = np.sum(np.square(x), 1, initial: 5.0, where: mask).ToArray<double>();
            using (new AssertionScope())
            {
                np.evaluate(reduction, new[] { mask, x, start }).ToArray<double>().Should().Equal(want);
                var handle = reduction.Compile(NPTypeCode.Boolean, NPTypeCode.Double, NPTypeCode.Double);
                handle.IsReduction.Should().BeTrue();
                handle.Evaluate(new[] { mask, x, start }).ToArray<double>().Should().Equal(want);
                np.evaluate(NDExpr.Sum(x, 1, initial: NDExpr.Max(x), where: NDExpr.Arr(x) > 1)).ToArray<double>().Should().Equal(
                    np.sum(x, 1, initial: 11.0, where: x > 1).ToArray<double>(), "x is read by all three");
            }
        }

        /// <summary>
        ///     The program cache tells every argument apart: calls whose trees differ in one argument only, evaluated in turn and
        ///     again, each give their own answer.
        /// </summary>
        [NDScoped]
        [TestMethod]
        public void CallsThatDifferInOneArgument_AreDifferentPrograms()
        {
            var x = np.arange(1.0, 7.0).reshape(2, 3);
            var odd = x % 2 == 1;
            var big = x > 3;
            var center = np.array(new double[] { 3 });
            var calls = new (string Name, Func<NDExpr> Node, double[] Want)[]
            {
                ("sum", () => NDExpr.Sum(x), new double[] { 21 }), ("sum, initial 1", () => NDExpr.Sum(x, initial: 1), new double[] { 22 }),
                ("sum, initial 2", () => NDExpr.Sum(x, initial: 2), new double[] { 23 }), ("sum, odd", () => NDExpr.Sum(x, where: odd), new double[] { 9 }),
                ("sum, big", () => NDExpr.Sum(x, where: big), new double[] { 15 }), ("sum, axis 0", () => NDExpr.Sum(x, 0), new double[] { 5, 7, 9 }),
                ("sum, axis (0,)", () => NDExpr.Sum(x, new[] { 0 }), new double[] { 5, 7, 9 }), ("sum, axis (0, 1)", () => NDExpr.Sum(x, (0, 1)), new double[] { 21 }),
                ("sum, axis ()", () => NDExpr.Sum(x, new int[0]), new double[] { 1, 2, 3, 4, 5, 6 }), ("sum, float32", () => NDExpr.Sum(x, dtype: np.float32), new double[] { 21 }),
                ("var", () => NDExpr.Var(x), new[] { 2.9166666666666665 }), ("var, axis 1", () => NDExpr.Var(x, 1), new[] { 0.6666666666666666, 0.6666666666666666 }),
                ("var, ddof 1", () => NDExpr.Var(x, ddof: 1), new[] { 3.5 }), ("var, correction 2", () => NDExpr.Var(x, correction: 2), new[] { 4.375 }),
                ("var, where", () => NDExpr.Var(x, where: center), null), ("var, mean", () => NDExpr.Var(x, mean: center), new[] { 3.1666666666666665 }),
            };
            using (new AssertionScope())
            {
                for (int round = 0; round < 2; round++)
                    foreach (var (name, node, want) in calls)
                    {
                        if (want is null)
                        {
                            Outcome(() => np.evaluate(node())).Should().Be(Outcome(() => np.var(x, where: center)), "{0}: a mask must be bool", name);
                            continue;
                        }
                        np.evaluate(node()).astype(np.float64).ToArray<double>().Should().Equal(want, name);
                    }
                np.evaluate(NDExpr.Sum(x, dtype: np.float32)).typecode.Should().Be(NPTypeCode.Single);
            }
        }

        /// <summary>
        ///     Text beside a reduction's arguments is the function's to judge, as in NumPy: a StringDType sum starts from a
        ///     string, a number is parsed from one, and the refusals are np.sum's and np.max's.
        /// </summary>
        [NDScoped]
        [TestMethod]
        public void TextArguments_AreTheFunctionsOwn()
        {
            var names = np.array(new object[] { "ab", "c", "def" }, np.dtypes.StringDType());
            var x = np.array(new double[] { 1, 2, 3 });
            var cities = np.array(new[] { "paris", "rome" });
            using (new AssertionScope())
            {
                Outcome(() => np.evaluate(NDExpr.Max(names))).Should().Be(Outcome(() => np.max(names)), "the control");
                foreach (var (what, node, call) in new (string, Func<NDExpr>, Func<NDArray>)[]
                         {
                             ("sum of names from a string", () => NDExpr.Sum(names, initial: "x"), () => np.sum(names, initial: "x")),
                             ("sum of numbers from \"5\"", () => NDExpr.Sum(x, initial: "5"), () => np.sum(x, initial: "5")),
                             ("sum of numbers from \"abc\"", () => NDExpr.Sum(x, initial: "abc"), () => np.sum(x, initial: "abc")),
                             ("max of text along a tuple", () => NDExpr.Max(cities, (0, 0)), () => np.max(cities, (0, 0))),
                             ("argmax of text along a tuple", () => NDExpr.ArgMax(cities, new[] { 0 }), () => np.argmax(cities, new[] { 0 })),
                         })
                    Outcome(() => np.evaluate(node())).Should().Be(Outcome(call), what);
            }
        }

        /// <summary>
        ///     np.average's argument order: the axis second, the weights by name or third; without weights it is the mean. The
        ///     tuple axes are np.average's own.
        /// </summary>
        [NDScoped]
        [TestMethod]
        public void Average_TakesTheAxisSecond()
        {
            var x = np.arange(24.0).reshape(2, 3, 4) % 7.0;
            var w = (np.arange(24.0) % 5.0 + 1.0).reshape(2, 3, 4);
            var perRow = np.array(new[] { 1.0, 2.0, 4.0 });
            var plane = np.array(new double[,] { { 1, 2, 3 }, { 4, 5, 6 } });
            NDArray Eager(NDAxis? axis, NDArray weights, bool keepdims = false) => np.average(x, axis, weights, keepdims: keepdims);
            using (new AssertionScope())
                foreach (var tree in new NDExpr[] { x, NDExpr.Arr(x) * 1 })
                {
                    Outcome(() => np.evaluate(NDExpr.Average(tree))).Should().Be(Outcome(() => np.mean(x)));
                    Outcome(() => np.evaluate(NDExpr.Average(tree, 1, keepdims: true))).Should().Be(Outcome(() => np.mean(x, 1, keepdims: true)));
                    Outcome(() => np.evaluate(NDExpr.Average(tree, weights: w))).Should().Be(Outcome(() => Eager(null, w)));
                    Outcome(() => np.evaluate(NDExpr.Average(tree, 1, perRow))).Should().Be(Outcome(() => Eager(1, perRow)));
                    Outcome(() => np.evaluate(NDExpr.Average(tree, (0, 1), plane))).Should().Be(Outcome(() => Eager((0, 1), plane)), "weights for two axes");
                    foreach (NDAxis axis in new NDAxis[] { (0, 1), new[] { 2 }, (0, 1, 2), (2, 0), (0, 0), new[] { 7 }, new int[0] })
                        foreach (bool keepdims in new[] { false, true })
                            Outcome(() => np.evaluate(NDExpr.Average(tree, axis, w, keepdims))).Should().Be(
                                Outcome(() => Eager(axis, w, keepdims)), "axis {0}, keepdims {1}", axis, keepdims);
                }
        }
    }
}
