using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.InteropServices;
using AwesomeAssertions.Execution;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Unmanaged.Pooling;

namespace NumSharp.Tests.Backends.Iterators
{
    /// <summary>
    ///     A reduction in np.evaluate is NumPy's function over the array NumPy's sequence holds for the reduced tree:
    ///     <c>np.evaluate(NDExpr.Var(tree, axis))</c> is <c>np.var(t, axis)</c>, bits, dtype, layout, <c>out=</c> rule and
    ///     errors. Until 2026-12-22 what did not stream ran copies of the algorithms kept beside np.evaluate, which missed the
    ///     mean of integers along an axis, var / std along an axis of an F-ordered operand and every float16 sum, and refused
    ///     var, std and nanmean of float16 and decimal.
    /// </summary>
    /// <remarks>The NumPy differential is block C12 of the <c>evaluate.jsonl</c> corpus (2,130 cells, order-sensitive values);
    ///     these tests hold the rule over NumSharp's 15 dtypes and what the corpus grammar cannot express.</remarks>
    [TestClass]
    public class NDEvaluateReductionTests
    {
        /// <summary>One reduction in its two spellings: the fused node, and the NumPy function over an array.</summary>
        /// <param name="Name">The function's name.</param>
        /// <param name="Node">The node over an expression, an axis (null for every axis) and keepdims.</param>
        /// <param name="Function">The function over an array, an axis, keepdims and an out array (null for none).</param>
        private sealed record Reduction(string Name, Func<NDExpr, int?, bool, NDExpr> Node, Func<NDArray, int?, bool, NDArray, NDArray> Function);

        /// <summary>Every reduction that has a node.</summary>
        private static readonly Reduction[] Reductions =
        {
            new("sum", (e, a, k) => a is int x ? NDExpr.Sum(e, x, keepdims: k) : NDExpr.Sum(e, keepdims: k), (v, a, k, o) => np.sum(v, NDAxis.FromNullable(a), @out: o, keepdims: k)),
            new("prod", (e, a, k) => a is int x ? NDExpr.Prod(e, x, keepdims: k) : NDExpr.Prod(e, keepdims: k), (v, a, k, o) => np.prod(v, NDAxis.FromNullable(a), @out: o, keepdims: k)),
            new("mean", (e, a, k) => a is int x ? NDExpr.Mean(e, x, keepdims: k) : NDExpr.Mean(e, keepdims: k), (v, a, k, o) => np.mean(v, NDAxis.FromNullable(a), @out: o, keepdims: k)),
            new("var", (e, a, k) => a is int x ? NDExpr.Var(e, x, keepdims: k) : NDExpr.Var(e, keepdims: k), (v, a, k, o) => np.var(v, NDAxis.FromNullable(a), @out: o, keepdims: k)),
            new("std", (e, a, k) => a is int x ? NDExpr.Std(e, x, keepdims: k) : NDExpr.Std(e, keepdims: k), (v, a, k, o) => np.std(v, NDAxis.FromNullable(a), @out: o, keepdims: k)),
            new("min", (e, a, k) => a is int x ? NDExpr.Min(e, x, keepdims: k) : NDExpr.Min(e, keepdims: k), (v, a, k, o) => np.min(v, NDAxis.FromNullable(a), @out: o, keepdims: k)),
            new("max", (e, a, k) => a is int x ? NDExpr.Max(e, x, keepdims: k) : NDExpr.Max(e, keepdims: k), (v, a, k, o) => np.max(v, NDAxis.FromNullable(a), @out: o, keepdims: k)),
            new("ptp", (e, a, k) => a is int x ? NDExpr.Ptp(e, x, keepdims: k) : NDExpr.Ptp(e, keepdims: k), (v, a, k, o) => np.ptp(v, NDAxis.FromNullable(a), @out: o, keepdims: k)),
            new("nansum", (e, a, k) => a is int x ? NDExpr.NanSum(e, x, keepdims: k) : NDExpr.NanSum(e, keepdims: k), (v, a, k, o) => np.nansum(v, NDAxis.FromNullable(a), @out: o, keepdims: k)),
            new("nanprod", (e, a, k) => a is int x ? NDExpr.NanProd(e, x, keepdims: k) : NDExpr.NanProd(e, keepdims: k), (v, a, k, o) => np.nanprod(v, NDAxis.FromNullable(a), @out: o, keepdims: k)),
            new("nanmean", (e, a, k) => a is int x ? NDExpr.NanMean(e, x, keepdims: k) : NDExpr.NanMean(e, keepdims: k), (v, a, k, o) => np.nanmean(v, NDAxis.FromNullable(a), @out: o, keepdims: k)),
            new("nanmin", (e, a, k) => a is int x ? NDExpr.NanMin(e, x, keepdims: k) : NDExpr.NanMin(e, keepdims: k), (v, a, k, o) => np.nanmin(v, NDAxis.FromNullable(a), @out: o, keepdims: k)),
            new("nanmax", (e, a, k) => a is int x ? NDExpr.NanMax(e, x, keepdims: k) : NDExpr.NanMax(e, keepdims: k), (v, a, k, o) => np.nanmax(v, NDAxis.FromNullable(a), @out: o, keepdims: k)),
            new("any", (e, a, k) => a is int x ? NDExpr.Any(e, x, keepdims: k) : NDExpr.Any(e, keepdims: k), (v, a, k, o) => np.any(v, NDAxis.FromNullable(a), @out: o, keepdims: k)),
            new("all", (e, a, k) => a is int x ? NDExpr.All(e, x, keepdims: k) : NDExpr.All(e, keepdims: k), (v, a, k, o) => np.all(v, NDAxis.FromNullable(a), @out: o, keepdims: k)),
            new("argmax", (e, a, k) => a is int x ? NDExpr.ArgMax(e, x, keepdims: k) : NDExpr.ArgMax(e, keepdims: k), (v, a, k, o) => np.argmax(v, a, @out: o, keepdims: k)),
            new("argmin", (e, a, k) => a is int x ? NDExpr.ArgMin(e, x, keepdims: k) : NDExpr.ArgMin(e, keepdims: k), (v, a, k, o) => np.argmin(v, a, @out: o, keepdims: k)),
            new("count_nonzero", (e, a, k) => a is int x ? NDExpr.CountNonzero(e, x, keepdims: k) : NDExpr.CountNonzero(e, keepdims: k), (v, a, k, o) => np.count_nonzero(v, NDAxis.FromNullable(a), keepdims: k)),
        };

        /// <summary>An array's elements in logical order as hexadecimal bytes: the comparison that sees a last bit, for every
        ///     dtype.</summary>
        /// <param name="a">The array, any layout.</param>
        /// <returns>The text.</returns>
        private static unsafe string Hex(NDArray a)
        {
            using var c = a.copy('C');
            var b = new byte[c.size * c.dtypesize];
            if (b.Length > 0)
                Marshal.Copy((IntPtr)((byte*)c.Address + c.Shape.offset * c.dtypesize), b, 0, b.Length);
            return Convert.ToHexString(b);
        }

        /// <summary>What a call gives, as one line: its result's dtype, shape, strides and bytes, or its exception's class and
        ///     NumPy text.</summary>
        /// <param name="call">The call; its result is released here.</param>
        /// <returns>The line.</returns>
        private static string Outcome(Func<NDArray> call)
        {
            try
            {
                using var r = call();
                return $"{r.typecode} ({string.Join(",", r.shape)}) strides [{string.Join(",", r.strides)}] {Hex(r)}";
            }
            catch (Exception e) when (e is not AssertFailedException)
            {
                // An AxisError is an ArgumentOutOfRangeException too: .NET appends the parameter to NumPy's text.
                int tail = e.Message.IndexOf(" (Parameter '", StringComparison.Ordinal);
                return $"{e.GetType().Name}: {(tail < 0 ? e.Message : e.Message[..tail])}";
            }
        }

        /// <summary>Values whose sum depends on the order of the additions (24 binades of both signs, or integers past 2^53),
        ///     in any dtype.</summary>
        /// <param name="shape">The shape.</param>
        /// <param name="dtype">The dtype.</param>
        /// <param name="seed">The seed.</param>
        /// <returns>A fresh C-ordered array.</returns>
        private static NDArray Values(int[] shape, NPTypeCode dtype, int seed)
        {
            var rng = new System.Random(seed);
            var v = new double[shape.Aggregate(1, (x, y) => x * y)];
            for (int i = 0; i < v.Length; i++)
                v[i] = dtype switch
                {
                    NPTypeCode.Boolean => rng.Next(2),
                    NPTypeCode.Byte or NPTypeCode.UInt16 or NPTypeCode.UInt32 or NPTypeCode.Char => rng.Next(0, 200),
                    NPTypeCode.SByte or NPTypeCode.Int16 or NPTypeCode.Int32 => rng.Next(-100, 100),
                    NPTypeCode.Int64 => (rng.NextDouble() - 0.5) * 9e18,
                    NPTypeCode.UInt64 => rng.NextDouble() * 9e18,
                    NPTypeCode.Half => (rng.NextDouble() - 0.4) * 60,
                    NPTypeCode.Decimal => System.Math.Round((rng.NextDouble() - 0.4) * 60, 6),
                    _ => System.Math.ScaleB(rng.NextDouble() - 0.4, rng.Next(-12, 12)),
                };
            return np.array(v).reshape(shape).astype(dtype);
        }

        /// <summary>The memory spellings of one array that a reduction walks differently.</summary>
        /// <param name="a">The array.</param>
        /// <returns>Each layout's name and an array equal to <paramref name="a"/> in it, left to the caller's scope.</returns>
        private static IEnumerable<(string Name, NDArray View)> Layouts(NDArray a)
        {
            yield return ("C", a);
            if (a.ndim > 1)
                yield return ("F", a.copy('F'));
            yield return ("every second column", np.repeat(a, 2, axis: a.ndim - 1)["..., ::2"]);
            yield return ("reversed", a["..., ::-1"].copy()["..., ::-1"]);
            if (a.ndim > 2)
                yield return ("permuted", a.transpose(new[] { 1, 2, 0 }).copy('C').transpose(new[] { 2, 0, 1 }));
        }

        /// <summary>
        ///     Every reduction × dtype × layout × axis × keepdims, over a plain array and over a computed tree: the dtype, shape,
        ///     strides and bits of NumPy's function, or its refusal, and the dtype a compiled handle announces.
        /// </summary>
        [NDScoped]
        [TestMethod]
        public void EveryReduction_IsItsFunctionOverTheTreesValues()
        {
            var dtypes = new[]
            {
                NPTypeCode.Boolean, NPTypeCode.Byte, NPTypeCode.SByte, NPTypeCode.Int16, NPTypeCode.UInt16, NPTypeCode.Int32,
                NPTypeCode.UInt32, NPTypeCode.Int64, NPTypeCode.UInt64, NPTypeCode.Char, NPTypeCode.Half, NPTypeCode.Single,
                NPTypeCode.Double, NPTypeCode.Decimal, NPTypeCode.Complex,
            };
            int cells = 0;
            using (new AssertionScope())
                foreach (var dtype in dtypes)
                    foreach (var shape in new[] { new[] { 21 }, new[] { 3, 11 }, new[] { 2, 3, 9 } })
                        foreach (var (layout, x) in Layouts(Values(shape, dtype, 100 + (int)dtype)))
                        {
                            // The tree keeps the dtype: the values themselves for bool, one more operation for the others.
                            NDExpr tree = dtype == NPTypeCode.Boolean ? NDExpr.LogicalNot(NDExpr.LogicalNot(x)) : NDExpr.Arr(x) + NDExpr.Arr(x) - x;
                            NDArray evaluated = np.evaluate(tree);
                            foreach (var r in Reductions)
                                for (int axis = -1; axis < shape.Length; axis++)
                                {
                                    int? ax = axis < 0 ? null : axis;
                                    bool keepdims = (cells & 1) == 1;
                                    string where = $"{r.Name} of {dtype} ({string.Join(",", shape)}) {layout}, axis {ax?.ToString() ?? "None"}, keepdims {keepdims}";
                                    cells++;
                                    string plain = Outcome(() => np.evaluate(r.Node(x, ax, keepdims)));
                                    plain.Should().Be(Outcome(() => r.Function(x, ax, keepdims, null)), where);
                                    Outcome(() => np.evaluate(r.Node(tree, ax, keepdims))).Should().Be(
                                        Outcome(() => r.Function(evaluated, ax, keepdims, null)), "{0}, computed", where);
                                    if (!plain.Contains("Error") && !plain.Contains("Exception"))
                                        r.Node(x, ax, keepdims).Compile().ResultType.ToString().Should().Be(plain.Split(' ')[0], "{0}: the announced dtype", where);
                                }
                        }
            cells.Should().BeGreaterThan(4000, "the sweep must have run");
        }

        /// <summary>
        ///     An operand of a product in one of the layouts arrays come in: dense in some order of its axes, a part of a longer one,
        ///     every second element, from last to first along any axis, repeated along any axis, of fewer axes, or a single element.
        /// </summary>
        /// <param name="shape">The shape of the product.</param>
        /// <param name="dtype">The dtype.</param>
        /// <param name="rng">Where the layout and the values come from.</param>
        /// <param name="whole">Whether it must have the product's shape itself (the other operand then may have less).</param>
        /// <returns>The layout in words and the array, left to the caller's scope.</returns>
        private static (string Layout, NDArray Array) Spelling(int[] shape, NPTypeCode dtype, System.Random rng, bool whole)
        {
            int nd = shape.Length;
            NDArray Made(params int[] s) => Values(s, dtype, rng.Next());
            int[] With(int axis, int extent)
            {
                var s = (int[])shape.Clone();
                s[axis] = extent;
                return s;
            }

            int at = rng.Next(nd);
            string Along(string index) => string.Join(", ", Enumerable.Range(0, nd).Select(d => d == at ? index : ":"));
            switch (rng.Next(whole ? 7 : 11))
            {
                case 0: return ("C", Made(shape));
                case 1: return ("F", Made(shape).copy('F'));
                case 2:
                {
                    // Dense, its axes in any order.
                    var order = Enumerable.Range(0, nd).ToArray();
                    rng.Shuffle(order);
                    return ($"axes {string.Join("", order)}", Made(order.Select(d => shape[d]).ToArray()).transpose(order.Select((_, d) => Array.IndexOf(order, d)).ToArray()));
                }
                case 3: return ($"a part along {at}", Made(With(at, shape[at] + 3))[Along($"1:{shape[at] + 1}")]);
                case 4: return ($"every second along {at}", Made(With(at, 2 * shape[at]))[Along("::2")]);
                case 5: return ($"reversed along {at}", Made(shape)[Along("::-1")]);
                case 6: return ($"F, reversed along {at}", Made(shape).copy('F')[Along("::-1")]);
                case 7: return ($"repeated along {at}", Made(With(at, 1)));
                case 8: return ("the last axis", Made(shape[^1]));
                case 9: return ("a view repeated along the first", np.broadcast_to(Made(shape.Skip(1).ToArray()), new Shape(shape.Select(d => (long)d).ToArray())));
                default: return ("one element", Made(Enumerable.Repeat(1, nd).ToArray()));
            }
        }

        /// <summary>
        ///     The reduction of a product is NumPy's function over the product, dtype, shape, strides and bits, in whatever two layouts
        ///     its factors lie; and it never writes the product where it would not for two row-major factors.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for another result, or for a written
        ///     product.</exception>
        /// <remarks>
        ///     <para>
        ///     3,000 random cells over ten dtypes and fourteen shapes: short rows and long ones, blocks that end inside a row, columns
        ///     that are fetched 32 rows at a time and blocks that go on into the next 32, three axes, axes of one element, whose place
        ///     in the result NumPy decides without asking them. Only an index has a condition: np.argmax counts in row-major order, so it streams where the product
        ///     lies so.
        ///     </para>
        ///     <para>
        ///     Until 2026-12-23 a product streamed when its factors were dense in one common order; the others were written out first and
        ///     then took 0.8 to 1.5 times as long as the two statements.
        ///     </para>
        /// </remarks>
        [NDScoped]
        [TestMethod]
        public void AnyTwoLayouts_AreReducedAsTheirProduct_WithoutWritingIt()
        {
            var shapes = new[]
            {
                new[] { 40, 3 }, new[] { 3, 40 }, new[] { 33, 90 }, new[] { 2, 2100 }, new[] { 2100, 2 }, new[] { 5, 4, 60 }, new[] { 60, 3, 5 }, new[] { 1500 },
                new[] { 50, 300 }, new[] { 300, 50 }, new[] { 1, 12, 30 }, new[] { 12, 1, 30 }, new[] { 30, 12, 1 }, new[] { 1, 40 },
            };
            var dtypes = new[]
            {
                NPTypeCode.Double, NPTypeCode.Single, NPTypeCode.Complex, NPTypeCode.Int32, NPTypeCode.Int64, NPTypeCode.Int16, NPTypeCode.Byte, NPTypeCode.UInt32,
                NPTypeCode.Boolean, NPTypeCode.Half,
            };
            var rng = new System.Random(17);
            var streams = new Dictionary<(string, NPTypeCode, int[], int), bool>();
            int streamed = 0, cells = 0;
            using (new AssertionScope())
                for (int cell = 0; cell < 3000; cell++)
                {
                    int[] shape = shapes[rng.Next(shapes.Length)];
                    NPTypeCode dtype = dtypes[rng.Next(dtypes.Length)];
                    var reduction = Reductions[rng.Next(Reductions.Length)];
                    int axis = rng.Next(-1, shape.Length);
                    int? ax = axis < 0 ? null : axis;
                    bool keepdims = rng.Next(2) == 0;

                    // Whether this reduction of this dtype streams at all, from the plainest case.
                    if (!streams.TryGetValue((reduction.Name, dtype, shape, axis), out bool expected))
                    {
                        var plain = Values(shape, dtype, 1);
                        int streamedBefore = NDExpr.StreamingReductions;
                        Outcome(() => np.evaluate(reduction.Node((NDExpr)plain * plain, ax, false)));
                        streams[(reduction.Name, dtype, shape, axis)] = expected = NDExpr.StreamingReductions != streamedBefore;
                    }

                    bool first = rng.Next(2) == 0;
                    var (la, a) = Spelling(shape, dtype, rng, whole: first);
                    var (lb, b) = Spelling(shape, dtype, rng, whole: !first);
                    var product = np.multiply(a, b);
                    string statements = Outcome(() => reduction.Function(product, ax, keepdims, null));
                    int before = NDExpr.StreamingReductions;
                    string fused = Outcome(() => np.evaluate(reduction.Node((NDExpr)a * b, ax, keepdims)));
                    string what = $"{reduction.Name}(axis={(ax is int given ? given.ToString() : "None")}, keepdims={keepdims}) of {dtype} ({string.Join(",", shape)}): {la} * {lb}";
                    fused.Should().Be(statements, "{0}", what);
                    cells++;
                    // What streams inside a function that got the written product (np.var's count over a dense mask, np.sum of the mask that
                    // np.nansum hands on, np.count_nonzero of float16) is not the product.
                    if (reduction.Name is "var" or "std" or "ptp" or "nanmean" || dtype == NPTypeCode.Half || dtype == NPTypeCode.Boolean && reduction.Name.StartsWith("nan"))
                        continue;
                    expected &= !reduction.Name.StartsWith("arg") || product.Shape.IsContiguous;
                    (NDExpr.StreamingReductions != before).Should().Be(expected, "{0} streams like two row-major factors", what);
                    streamed += expected ? 1 : 0;
                }
            streamed.Should().BeGreaterThan(cells / 3, "the sweep is about the streamed forms");
        }

        /// <summary>
        ///     The mean of integers along an axis adds in NumPy's order. Under cancellation another order gives any other answer:
        ///     the row [2**63 - 1, -(2**63 - 1), 1, …, 7] has the mean 28 / 9 in NumPy 2.5.4, and had 14 / 9 here.
        /// </summary>
        [NDScoped]
        [TestMethod]
        public void MeanOfIntegersAlongAnAxis_AddsInNumPysOrder()
        {
            var rows = np.array(new long[,]
            {
                { 9223372036854775807, -9223372036854775807, 1, 2, 3, 4, 5, 6, 7 },
                { 4611686018427387905, 3, 2305843009213693953, 5, 1152921504606846979, 7, 11, 13, 9007199254740993 },
            });
            using (new AssertionScope())
            {
                np.evaluate(NDExpr.Mean(rows, 1)).ToArray<double>().Should().Equal(3.111111111111111, 8.977175257225189e+17);
                np.evaluate(NDExpr.Mean(NDExpr.Arr(rows) * 1, 1)).ToArray<double>().Should().Equal(3.111111111111111, 8.977175257225189e+17);
                np.evaluate(NDExpr.Mean(rows.T, 0)).ToArray<double>().Should().Equal(3.111111111111111, 8.977175257225189e+17);
            }
        }

        /// <summary>
        ///     Rows longer than a buffer fill: NumPy's bits for the mean and the variance of int64, as a plain array and as a
        ///     computed one (values printed by NumPy 2.5.4).
        /// </summary>
        [NDScoped]
        [TestMethod]
        public void LongIntegerRows_GiveNumPysBits()
        {
            var whole = np.array(NDEvaluateReferenceData.Raw(60_000, 9)).astype(np.int64).reshape(3, 20_000);
            string[] means = { "0x4363d664815e4c97", "0x434622c50861f598", "0x432285f97224edf0" };
            string[] variances = { "0x47b553bd89ddfc17", "0x47b53af0c41cab8f", "0x47b56a851ac51f3f" };
            string[] Bits(NDArray a) => a.ToArray<double>().Select(v => "0x" + BitConverter.DoubleToInt64Bits(v).ToString("x16")).ToArray();
            using (new AssertionScope())
            {
                Bits(np.evaluate(NDExpr.Mean(whole, 1))).Should().Equal(means);
                Bits(np.evaluate(NDExpr.Mean(NDExpr.Arr(whole) * 1, 1))).Should().Equal(means);
                Bits(np.evaluate(NDExpr.Mean(NDExpr.Arr(whole.T) * 1, 0))).Should().Equal(means);
                Bits(np.evaluate(NDExpr.Var(NDExpr.Arr(whole) * 1, 1, keepdims: false))).Should().Equal(variances);
            }
        }

        /// <summary>
        ///     Without <c>casting=</c> an <c>out=</c> follows the function's own rule, for every reduction and every dtype of
        ///     out: np.sum picks its loop from it and stores unsafely, np.argmax takes a safe cast, a refusal is the function's.
        ///     The array handed in is the one returned.
        /// </summary>
        /// <remarks><c>np.count_nonzero</c> has no <c>out=</c>: a count is written under <c>same_kind</c>.</remarks>
        [NDScoped]
        [TestMethod]
        public void Out_FollowsTheFunctionsOwnRule()
        {
            var x = Values(new[] { 4, 9 }, NPTypeCode.Double, 3);
            var singles = Values(new[] { 4, 9 }, NPTypeCode.Single, 4);
            var whole = Values(new[] { 4, 9 }, NPTypeCode.Int32, 5);
            using (new AssertionScope())
                foreach (var operand in new[] { x, singles, whole })
                    foreach (var r in Reductions.Where(r => r.Name != "count_nonzero"))
                        foreach (var target in new[] { NPTypeCode.Double, NPTypeCode.Single, NPTypeCode.Int64, NPTypeCode.Int32, NPTypeCode.Boolean, NPTypeCode.Complex })
                            foreach (int? axis in new int?[] { null, 0, 1 })
                            {
                                var shape = axis is int a ? new Shape(operand.shape[1 - a]) : new Shape();
                                string Fused(NDExpr reduced) => Outcome(() =>
                                {
                                    var o = np.zeros(shape, target);
                                    np.evaluate(reduced, @out: o).Should().BeSameAs(o);
                                    return o;
                                });
                                string want = Outcome(() => r.Function(operand, axis, false, np.zeros(shape, target)));
                                Fused(r.Node(operand, axis, false)).Should().Be(want, "{0} of {1} into {2}, axis {3}", r.Name, operand.typecode, target, axis);
                                Fused(r.Node(NDExpr.Arr(operand) * 1, axis, false)).Should().Be(want, "{0} of computed {1} into {2}, axis {3}", r.Name, operand.typecode, target, axis);
                            }
        }

        /// <summary>
        ///     An explicit <c>casting=</c> is np.evaluate's own promise: the natural result, written into <c>out=</c> under that
        ///     rule. A refused cast and a wrong shape are reported before anything is computed or written.
        /// </summary>
        [NDScoped]
        [TestMethod]
        public void ExplicitCasting_GovernsTheOut()
        {
            var x = np.array(new double[,] { { 1.5, 2.5 }, { 3.5, 4.75 } });
            var whole = np.full(new Shape(2), -1);
            var wide = np.zeros(new Shape(2));
            var wrong = np.full(new Shape(3), -1.0);
            using (new AssertionScope())
            {
                Action refused = () => np.evaluate(NDExpr.Sum(x, 0), @out: whole, casting: "same_kind");
                refused.Should().Throw<UFuncOutputCastingError>("float64 does not go into int32 under same_kind");
                whole.ToArray<int>().Should().Equal(-1, -1);
                np.evaluate(NDExpr.Sum(x, 0), @out: whole, casting: "unsafe").ToArray<int>().Should().Equal(5, 7);
                np.evaluate(NDExpr.ArgMax(x, 0), @out: wide, casting: "same_kind").ToArray<double>().Should().Equal(
                    new double[] { 1, 1 }, "np.argmax itself refuses a float64 out; the caller's rule allows it");
                Action shape = () => np.evaluate(NDExpr.Sum(NDExpr.Arr(x) * 2, 0), @out: wrong, casting: "unsafe");
                shape.Should().Throw<Exception>();
                wrong.ToArray<double>().Should().Equal(-1, -1, -1);
                Action count = () => np.evaluate(NDExpr.CountNonzero(x, 0), @out: np.zeros(new Shape(2), np.@bool));
                count.Should().Throw<UFuncOutputCastingError>("a count does not go into bool, and np.count_nonzero has no out= of its own");
                np.evaluate(NDExpr.CountNonzero(x, 0), @out: wide).ToArray<double>().Should().Equal(2, 2);
            }
        }

        /// <summary>
        ///     Every flat reduction answers with a 0-d array of the caller's own: writeable, whichever route computed it (NumPy's
        ///     functions answer with an immutable scalar; an evaluation answers with an array).
        /// </summary>
        [NDScoped]
        [TestMethod]
        public void FlatResults_AreWriteableArraysOfTheirOwn()
        {
            var x = np.arange(6).astype(np.float64).reshape(2, 3);
            using (new AssertionScope())
            {
                foreach (var r in Reductions)
                    foreach (var (what, node) in new[] { ("plain", r.Node(x, null, false)), ("computed", r.Node(NDExpr.Arr(x) * 2, null, false)), ("strided", r.Node(NDExpr.Arr(x.T["::2"]) * 2, null, false)) })
                    {
                        var result = np.evaluate(node);
                        result.ndim.Should().Be(0);
                        result.Shape.IsWriteable.Should().BeTrue("{0}, {1}", r.Name, what);
                        result.Shape.OwnsData.Should().BeTrue("{0}, {1}", r.Name, what);
                    }
                np.evaluate(NDExpr.Average(x, weights: x)).Shape.IsWriteable.Should().BeTrue("average, streamed");
                np.evaluate(NDExpr.Average(x.T["::2"], weights: x.T["::2"])).Shape.IsWriteable.Should().BeTrue("average, np.average itself");
            }
        }

        /// <summary>
        ///     An operand of a positional list that the reduced tree does not read changes nothing: not the element count, not the
        ///     shape, not the axis.
        /// </summary>
        [NDScoped]
        [TestMethod]
        public void UnreadOperand_TakesNoPart()
        {
            var x = np.arange(6).astype(np.float64).reshape(2, 3);
            var k = NDArray.Scalar(2.0);
            var other = np.zeros(new Shape(4, 5));
            var same = np.zeros(new Shape(2, 3));
            using (new AssertionScope())
            {
                np.evaluate(NDExpr.Sum(NDExpr.Input(0) * 1, 0), new[] { x, other }).ToArray<double>().Should().Equal(3, 5, 7);
                np.evaluate(NDExpr.Sum(NDExpr.Input(0) * 1), new[] { x, same }).ToArray<double>().Should().Equal(15);
                np.evaluate(NDExpr.Sum(NDExpr.Input(0) * 3), new[] { k, same }).ToArray<double>().Should().Equal(
                    new[] { 6.0 }, "the tree is 0-d: six streamed elements beside it are not its elements");
                np.evaluate(NDExpr.Mean(NDExpr.Input(1)), new[] { other, x }).ToArray<double>().Should().Equal(2.5);
                // Beside one of these the six elements would be 24, or another six in two rows.
                foreach (var beside in new[] { np.zeros(new Shape(4, 2, 3)), np.zeros(new Shape(2, 1)), np.zeros(new Shape(3)), np.zeros(new Shape(1, 1)) })
                {
                    string what = $"beside an operand of shape ({string.Join(", ", beside.shape)})";
                    np.evaluate(NDExpr.Sum(NDExpr.Input(0) * 1), new[] { x, beside }).ToArray<double>().Should().Equal(new[] { 15.0 }, what);
                    np.evaluate(NDExpr.Sum(NDExpr.Input(1) * 1, 0), new[] { beside, x }).ToArray<double>().Should().Equal(new[] { 3.0, 5, 7 }, what);
                    np.evaluate(NDExpr.ArgMax(NDExpr.Input(0) * 1, 1), new[] { x, beside }).ToArray<long>().Should().Equal(new[] { 2L, 2 }, what);
                    np.evaluate(NDExpr.CountNonzero(NDExpr.Input(0) * 1, 1), new[] { x, beside }).ToArray<long>().Should().Equal(new[] { 2L, 3 }, what);
                }
                np.evaluate(NDExpr.Sum(NDExpr.Const(5)), new[] { same }).ToArray<long>().Should().Equal(new[] { 5L }, "np.sum(5)");
            }
        }

        /// <summary>
        ///     np.real of real numbers is the array itself, and np.real and np.imag of complex ones are views of every second number.
        ///     NumPy reduces a view where it lies, row by row where its rows are apart, and so does np.evaluate: a dense array of the
        ///     same numbers is added up in another order.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for another result than the function's over the
        ///     view, or for data that do not tell the two orders apart.</exception>
        /// <remarks>Until 2026-12-23 the parts were written into an array of their own first: the sum of 28,000 real parts whose rows
        ///     lie apart differed from NumPy's in the last bit for every other array.</remarks>
        [NDScoped]
        [TestMethod]
        public void AViewOfAnOperand_IsReducedWhereItLies()
        {
            // Wider than what is read of them: rows of exactly twice the elements would be one run of every second number.
            NDArray wide = Values(new[] { 40, 1403 }, NPTypeCode.Double, 5), part = wide[":, :1400:2"], z = np.multiply(wide[":, ::2"], new System.Numerics.Complex(0.3, 1))[":, 1:"];
            using (new AssertionScope())
                foreach (var (name, tree, view) in new[]
                         {
                             ("the real part of every second column", NDExpr.Real(part), np.real(part)), ("the real part of complex numbers", NDExpr.Real(z), np.real(z)),
                             ("the imaginary part", NDExpr.Imag(z), np.imag(z)), ("the real part of the imaginary part", NDExpr.Real(NDExpr.Imag(z)), np.imag(z)),
                             ("the imaginary part of the real part", NDExpr.Imag(NDExpr.Real(z)), np.imag(np.real(z))),
                         })
                {
                    if (!name.StartsWith("the imaginary part of the"))   // zeros
                        using (NDArray dense = view.copy())
                            Outcome(() => np.sum(dense)).Should().NotBe(Outcome(() => np.sum(view)), "the control: {0}, copied, has another sum", name);
                    foreach (var r in Reductions)
                        foreach (int? axis in new int?[] { null, 0, 1 })
                            Outcome(() => np.evaluate(r.Node(tree, axis, false))).Should().Be(Outcome(() => r.Function(view, axis, false, null)), "{0} of {1}, axis {2}", r.Name, name, axis?.ToString() ?? "None");
                }
        }

        /// <summary>
        ///     A part of a computed array is a view of something nobody else sees, so the array need not be written: its real parts are
        ///     streamed whatever the layouts of the operands are. What does not stream gets the view, and the array behind it goes back
        ///     to the pool.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for another value, for a sum that wrote the array, or
        ///     for memory that a call keeps.</exception>
        /// <remarks>The pool's counters are the process's, so the test runs alone.</remarks>
        [NDScoped]
        [TestMethod, DoNotParallelize]
        public void APartOfAComputedArray_IsAViewOfNothingThatStays()
        {
            NDArray z = np.multiply(Values(new[] { 60, 70 }, NPTypeCode.Double, 3), new System.Numerics.Complex(0.3, 1)), row = z["1"].copy(), turned = np.ascontiguousarray(z.T).T;
            NDExpr product = (NDExpr)z * row + turned;
            NDArray parts = np.imag(np.add(np.multiply(z, row), turned));
            foreach (int? axis in new int?[] { null, 0, 1 })
            {
                int before = NDExpr.StreamingReductions;
                Outcome(() => np.evaluate(axis is int a ? NDExpr.Sum(NDExpr.Imag(product), a) : NDExpr.Sum(NDExpr.Imag(product)))).Should().Be(Outcome(() => np.sum(parts, NDAxis.FromNullable(axis))));
                NDExpr.StreamingReductions.Should().Be(before + 1, "axis {0}", axis?.ToString() ?? "None");
            }

            long Held() => SizeBucketedBufferPool.Hits + SizeBucketedBufferPool.Misses + SizeBucketedBufferPool.ZeroedAllocs - SizeBucketedBufferPool.Returns - SizeBucketedBufferPool.ReturnsFreed;
            NDExpr spread = NDExpr.Var(NDExpr.Imag(product), 0);
            Outcome(() => np.evaluate(spread)).Should().Be(Outcome(() => np.var(parts, 0)));
            long held = Held();
            for (int i = 0; i < 100; i++)
                np.evaluate(spread).Dispose();
            (Held() - held).Should().BeLessThan(50, "100 calls hold nothing");
        }

        /// <summary>
        ///     Parts of parts, over real and over complex numbers: np.real of a real array is that array, np.imag of one is an array of zeros, and a
        ///     chain of the two can have either anywhere. What reads such a value gets a view of the array that was computed, where there is one, so
        ///     every kind of reader is asked about every chain.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for another value, dtype or layout.</exception>
        /// <remarks>Regression pin (fixed 2026-12-24): <c>np.evaluate(NDExpr.Max(NDExpr.Real(NDExpr.Imag((NDExpr)x * 2))))</c> over real numbers
        ///     was the maximum of <c>x * 2</c> and not 0. The random expressions of <c>NDEvaluateRouteTests</c> have such a chain once in
        ///     20,000.</remarks>
        [NDScoped]
        [TestMethod]
        public void PartsOfParts_AreNumPys()
        {
            var readers = new (string Name, Func<NDExpr, NDExpr> Node, Func<NDArray, NDArray> Function)[]
            {
                ("sum", e => NDExpr.Sum(e), v => np.sum(v)), ("sum 0", e => NDExpr.Sum(e, 0), v => np.sum(v, 0)), ("max", e => NDExpr.Max(e), v => np.max(v)), ("max -1", e => NDExpr.Max(e, -1), v => np.max(v, -1)),
                ("argmax", e => NDExpr.ArgMax(e), v => np.array(np.argmax(v))), ("mean 1", e => NDExpr.Mean(e, 1), v => np.mean(v, 1)), ("var", e => NDExpr.Var(e), v => np.var(v)), ("any 0", e => NDExpr.Any(e, 0), v => np.any(v, 0)),
                ("count_nonzero 0", e => NDExpr.CountNonzero(e, 0), v => np.count_nonzero(v, 0)), ("median 0", e => NDExpr.Median(e, 0), v => np.median(v, 0)), ("cumsum 1", e => NDExpr.CumSum(e, 1), v => np.cumsum(v, 1)),
                ("average", e => NDExpr.Average(e, 0, weights: e * 0 + 1), v => np.average(v, 0, weights: v * 0 + 1)), ("take", e => NDExpr.Take(e, 3), v => np.take(v, 3)), ("a formula", e => e + 1, v => v + 1),
                ("shifted", e => NDExpr.CumSum(NDExpr.Shift(e, 1), 0), v => np.cumsum(v[":, :-1"], 0)),
            };
            var parts = new (string Name, Func<NDExpr, NDExpr> Node, Func<NDArray, NDArray> Function)[] { ("real", NDExpr.Real, v => np.real(v)), ("imag", NDExpr.Imag, v => np.imag(v)) };
            var chains = parts.Select(p => new[] { p }).ToList();
            for (int k = 0; k < chains.Count && chains[k].Length < 3; k++)
                chains.AddRange(parts.Select(p => chains[k].Append(p).ToArray()));
            chains.Should().HaveCount(14);

            using var scope = new AssertionScope();
            foreach (var dtype in new[] { NPTypeCode.Boolean, NPTypeCode.Int32, NPTypeCode.Half, NPTypeCode.Double, NPTypeCode.Complex })
            {
                NDArray x = Values(new[] { 4, 6 }, dtype, 7);
                if (dtype == NPTypeCode.Complex)
                    x = x + Values(new[] { 4, 6 }, NPTypeCode.Double, 8) * new System.Numerics.Complex(0, 1);
                foreach (var (what, tree, value) in new (string, NDExpr, NDArray)[] { ("an array", x, x), ("a computed one", (NDExpr)x + x, x + x), ("a transposed one", (NDExpr)x.T + x.T, x.T + x.T) })
                    foreach (var chain in chains)
                    {
                        // The first of a chain is the innermost.
                        var node = chain.Aggregate(tree, (e, part) => part.Node(e));
                        var part = chain.Aggregate(value, (v, p) => p.Function(v));
                        foreach (var reader in readers)
                            Outcome(() => np.evaluate(reader.Node(node))).Should().Be(Outcome(() => reader.Function(part)), "{0} of {1} of {2}, {3}", reader.Name, string.Join(" of ", Enumerable.Reverse(chain).Select(p => p.Name)), what, dtype);
                    }
            }
        }

        /// <summary>
        ///     Over the parts of complex numbers NumPy's loops go in steps of two numbers, and which of several NaN np.max gives, or
        ///     which of two zeros np.nanmax and np.fmax, depends on that. The parts of an operand and of a computed array give the
        ///     statement's choice.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for another choice, or for data that do not show
        ///     it.</exception>
        /// <remarks>NumPy 2.5.4 over random arrays of these two kinds: np.max of the real parts and of their copy differ in 9 of 10,
        ///     np.nanmax in 2 of 10.</remarks>
        [NDScoped]
        [TestMethod]
        public void PartsOfComplexNumbers_AreComparedInNumPysOrder()
        {
            var rng = new System.Random(11);
            double Zero() => rng.Next(2) == 0 ? 0.0 : -0.0;
            double NaNs() => rng.Next(8) != 0 ? rng.NextDouble() : BitConverter.Int64BitsToDouble(0x7FF8000000000000L | (long)rng.Next(1, 1000) << 20);
            string[] names = { "min", "max", "nanmin", "nanmax", "ptp", "argmax", "argmin", "sum", "nansum", "mean" };
            int differ = 0;
            using (new AssertionScope())
                foreach (var (kind, value) in new (string, Func<double>)[] { ("zeros", Zero), ("NaN", NaNs) })
                    foreach (int[] shape in new[] { new[] { 40 }, new[] { 3, 50 }, new[] { 50, 3 }, new[] { 20, 40 }, new[] { 4, 5, 30 } })
                        for (int rep = 0; rep < 6; rep++)
                        {
                            NDArray z = np.array(Enumerable.Range(0, shape.Aggregate(1, (x, y) => x * y)).Select(_ => new System.Numerics.Complex(value(), value())).ToArray()).reshape(shape);
                            NDArray f = z.copy('F'), other = np.imag(z).copy();
                            foreach (var (name, tree, view) in new[]
                                     {
                                         ("np.real(z)", NDExpr.Real(z), np.real(z)), ("np.imag(f)", NDExpr.Imag(f), np.imag(f)),
                                         ("np.real(np.conj(z))", NDExpr.Real(NDExpr.Conj(NDExpr.Conj(z))), np.real(np.conj(np.conj(z)))),
                                     })
                            {
                                // (which NaN a sum over every second number keeps is up to np.sum's own loop, and there to the compiler)
                                foreach (var r in Reductions.Where(r => names.Contains(r.Name) && !(kind == "NaN" && r.Name is "sum" or "mean")))
                                    for (int axis = -1; axis < shape.Length; axis++)
                                    {
                                        int? ax = axis < 0 ? null : axis;
                                        string expected = Outcome(() => r.Function(view, ax, false, null));
                                        Outcome(() => np.evaluate(r.Node(tree, ax, false))).Should().Be(expected, "{0} of {1}, {2}, ({3}), axis {4}", r.Name, name, kind, string.Join(",", shape), ax?.ToString() ?? "None");
                                        differ += Outcome(() => r.Function(view.copy(), ax, false, null)) == expected ? 0 : 1;
                                    }

                                Outcome(() => np.evaluate(NDExpr.FMax(tree, other))).Should().Be(Outcome(() => np.fmax(view, other)), "np.fmax({0}, y), {1}", name, kind);
                                Outcome(() => np.evaluate(NDExpr.FMin(other, tree))).Should().Be(Outcome(() => np.fmin(other, view)), "np.fmin(y, {0}), {1}", name, kind);
                            }
                        }
            differ.Should().BeGreaterThan(200, "the data show the difference");
        }

        /// <summary>
        ///     The caller's own function runs once per element under every reduction, those that read their operand twice (ptp) or
        ///     need its mean first (var) included.
        /// </summary>
        [NDScoped]
        [TestMethod]
        public void DelegateInTheTree_IsCalledOncePerElement()
        {
            var x = np.arange(12).astype(np.float64).reshape(3, 4);
            int calls = 0;
            Func<double, double> counted = v => { calls++; return v; };
            using (new AssertionScope())
                foreach (var name in new[] { "sum", "prod", "mean", "var", "std", "min", "max", "ptp", "nanmean", "nanmax", "argmax" })
                    foreach (int? axis in new int?[] { null, 0, 1 })
                        foreach (var operand in new[] { x, x.copy('F'), x[":, ::-1"] })
                        {
                            var r = Reductions.Single(q => q.Name == name);
                            calls = 0;
                            np.evaluate(r.Node(NDExpr.Call(counted, NDExpr.Arr(operand)), axis, false));
                            calls.Should().Be(12, "{0} along {1}", name, axis);
                        }
        }

        /// <summary>
        ///     A streamed reduction answers with the same NaN as its function, payload and sign: the data hold several NaNs, so
        ///     which one survives shows the order and the operand rule of every addition, comparison and multiplication. The shapes
        ///     walk each streamed form: a chain over blocks, short rows many to a block, long rows eight at a time with every
        ///     remainder, slabs shorter and longer than a block. The function reads the array itself, reversed and stepped too.
        /// </summary>
        /// <remarks>The oracle reads every NaN as one value, so it cannot see this. A streamed product used to leave the choice
        ///     to RyuJIT: 1,098 of 1,152 products over such data differed from np.prod (2026-12-22), and so did np.sum of a reversed or
        ///     stepped array since .NET 10 (<c>PairwiseSumNaNTests</c>, 2026-12-24).</remarks>
        [NDScoped]
        [TestMethod]
        public void StreamedReductions_KeepTheirFunctionsNaN()
        {
            var rng = new System.Random(7);
            // One value in six is a quiet NaN with its own payload and sign; the others stay near 1, so no product overflows
            // before it meets one.
            double Value() => rng.Next(6) == 0
                ? BitConverter.Int64BitsToDouble((rng.Next(2) == 0 ? 0x7FF8000000000000L : unchecked((long)0xFFF8000000000000UL)) | (long)rng.Next(1, 1000) << 30)
                : 0.5 + rng.NextDouble();
            NDArray Data(int[] shape, NPTypeCode dtype)
            {
                int n = shape.Aggregate(1, (a, b) => a * b);
                if (dtype == NPTypeCode.Complex)
                    return np.array(Enumerable.Range(0, n).Select(_ => new System.Numerics.Complex(Value(), Value())).ToArray()).reshape(shape);
                // The payload bits sit above bit 29, so the conversion to float32 keeps them; float16 has ten.
                if (dtype == NPTypeCode.Half)
                    return np.array(Enumerable.Range(0, n).Select(_ => rng.Next(6) == 0 ? BitConverter.UInt16BitsToHalf((ushort)(0x7E00 | rng.Next(2) << 15 | rng.Next(1, 512))) : (Half)(0.5 + rng.NextDouble())).ToArray()).reshape(shape);
                return np.array(Enumerable.Range(0, n).Select(_ => Value()).ToArray()).reshape(shape).astype(dtype);
            }

            string[] names = { "sum", "prod", "mean", "min", "max", "nanmin", "nanmax" };
            int streamedCells = 0;
            using (new AssertionScope())
                foreach (var dtype in new[] { NPTypeCode.Double, NPTypeCode.Single, NPTypeCode.Half, NPTypeCode.Complex })
                    foreach (var shape in new[]
                             {
                                 new[] { 9 }, new[] { 300 }, new[] { 5000 }, new[] { 5, 9 }, new[] { 20, 70 }, new[] { 70, 20 },
                                 new[] { 8, 200 }, new[] { 11, 200 }, new[] { 9, 1100 }, new[] { 3, 2500 }, new[] { 2500, 3 }, new[] { 4, 5, 300 },
                             })
                        for (int rep = 0; rep < 3; rep++)
                        {
                            var x = Data(shape, dtype);
                            foreach (var order in new[] { "C", "F", "reversed", "stepped" })
                            {
                                NDArray v = x.copy(order == "F" ? 'F' : 'C');
                                if (order == "reversed")
                                    v = v["..., ::-1"];
                                else if (order == "stepped")
                                    np.copyto(v = np.zeros(new Shape(shape.Select((d, k) => k == shape.Length - 1 ? 2L * d : d).ToArray()), dtype)["..., ::2"], x);
                                // Two negations: a computed operand whose elements keep their bits.
                                NDExpr tree = NDExpr.Negate(NDExpr.Negate(v));
                                var evaluated = np.evaluate(tree);
                                foreach (var r in Reductions.Where(r => names.Contains(r.Name)))
                                    for (int axis = -1; axis < shape.Length; axis++)
                                    {
                                        int? ax = axis < 0 ? null : axis;
                                        int before = NDExpr.StreamingReductions;
                                        string got = Hex(np.evaluate(r.Node(tree, ax, false)));
                                        if (NDExpr.StreamingReductions != before)
                                            streamedCells++;
                                        got.Should().Be(Hex(r.Function(evaluated, ax, false, null)),
                                            "{0} of {1} ({2}) in {3} order, axis {4}", r.Name, dtype, string.Join(",", shape), order, ax?.ToString() ?? "None");
                                    }
                            }
                        }
            streamedCells.Should().BeGreaterThan(1000, "the sweep is about the streamed forms");
        }

        /// <summary>
        ///     The mean of a computed mask or integer array, on each way of adding: the count of a mask, the exact integer sum
        ///     while no partial sum can pass 2**53, and NumPy's float64 additions one buffer fill at a time beyond that, whose
        ///     fills follow <c>np.setbufsize</c>. <c>np.nanmean</c> of a dtype without a NaN is the same statement.
        /// </summary>
        [NDScoped]
        [TestMethod]
        public void MeansOfMasksAndIntegers_AreTheirFunctions_OnEveryWayOfAdding()
        {
            var raw = NDEvaluateReferenceData.Raw(60_000, 21);
            var many = np.arange(4_300_000).astype(np.int32) * 499;   // 4.3 million int32: past 2**53 / 2**31 elements
            var flags = np.array(raw.Select(v => (v >> 40) % 3 == 0).ToArray());
            var dtypes = new[] { NPTypeCode.SByte, NPTypeCode.Byte, NPTypeCode.Int16, NPTypeCode.UInt16, NPTypeCode.Int32, NPTypeCode.UInt32, NPTypeCode.Int64, NPTypeCode.UInt64 };

            // Each computed operand beside the array it stands for.
            var operands = new List<(string Name, NDExpr Tree)> { ("mask", ~(~NDExpr.Arr(flags))), ("4.3 million int32", NDExpr.Arr(many) - 7) };
            foreach (var dtype in dtypes)
                operands.Add((dtype.ToString(), NDExpr.Arr(np.array(raw).astype(dtype)) * 1));
            var kept = np.getbufsize();
            using (new AssertionScope())
                try
                {
                    foreach (int bufsize in new[] { (int)kept, 1024 })
                    {
                        np.setbufsize(bufsize);
                        foreach (var (name, tree) in operands)
                            foreach (string f in new[] { "mean", "nanmean" })
                            {
                                var r = Reductions.Single(q => q.Name == f);
                                int before = NDExpr.StreamingReductions;
                                string got = Outcome(() => np.evaluate(r.Node(tree, null, false)));
                                NDExpr.StreamingReductions.Should().Be(before + 1, "{0} of {1} streams", f, name);
                                got.Should().Be(Outcome(() => r.Function(np.evaluate(tree), null, false, null)), "{0} of {1}, buffer {2}", f, name, bufsize);
                            }
                    }
                }
                finally
                {
                    np.setbufsize((int)kept);
                }

            var grid = ~(~NDExpr.Arr(flags.reshape(300, 200)));
            var columns = ~(~NDExpr.Arr(flags.reshape(300, 200).copy('F')));
            using (new AssertionScope())
                foreach (var tree in new[] { grid, columns })
                    foreach (string f in new[] { "mean", "nanmean" })
                        foreach (int axis in new[] { 0, 1 })
                            foreach (bool keepdims in new[] { false, true })
                            {
                                var r = Reductions.Single(q => q.Name == f);
                                Outcome(() => np.evaluate(r.Node(tree, axis, keepdims))).Should().Be(
                                    Outcome(() => r.Function(np.evaluate(tree), axis, keepdims, null)), "{0} of a mask along {1}, keepdims {2}", f, axis, keepdims);
                            }
        }

        /// <summary>
        ///     Products of rows, at every length and row count around the streams' cuts: eight rows to a group, eight groups' rows
        ///     to a block, rows longer than a block, and one row. Values of both signs near 1 whose last bits follow the order of
        ///     the multiplications.
        /// </summary>
        [NDScoped]
        [TestMethod]
        public void ProductsOfRows_AreNpProds_AroundEveryCut()
        {
            var rng = new System.Random(3);
            using (new AssertionScope())
                foreach (var dtype in new[] { NPTypeCode.Double, NPTypeCode.Single })
                {
                    int block = 8192 / dtype.SizeOf();
                    foreach (int k in new[] { 1, 2, 3, block / 8 - 1, block / 8, block / 8 + 1, block / 3, block - 1, block, block + 1, 2 * block + 5 })
                        foreach (int rows in new[] { 1, 7, 8, 9, 17 })
                        {
                            var x = np.array(Enumerable.Range(0, rows * k).Select(_ => (rng.Next(2) * 2 - 1) * (0.93 + rng.NextDouble() * 0.14)).ToArray()).reshape(rows, k).astype(dtype);
                            NDExpr tree = NDExpr.Negate(NDExpr.Negate(x));
                            Outcome(() => np.evaluate(NDExpr.Prod(tree, 1))).Should().Be(Outcome(() => np.prod(x, 1)), "{0} rows of {1} {2}", rows, k, dtype);
                            NDExpr turned = NDExpr.Negate(NDExpr.Negate(x.T.copy('F')));   // the same rows as an F array's columns
                            Outcome(() => np.evaluate(NDExpr.Prod(turned, 0))).Should().Be(Outcome(() => np.prod(x.T.copy('F'), 0)), "{0} columns of {1} {2}", rows, k, dtype);
                            Outcome(() => np.evaluate(NDExpr.Prod(tree))).Should().Be(Outcome(() => np.prod(x)), "all of ({0},{1}) {2}", rows, k, dtype);
                            Outcome(() => np.evaluate(NDExpr.Prod(tree, 0))).Should().Be(Outcome(() => np.prod(x, 0)), "({0},{1}) {2} along 0", rows, k, dtype);
                        }
                }
        }

        /// <summary>
        ///     The engine's functions that fold masks through the streamed kernels (np.any, np.all, np.count_nonzero, the sum of
        ///     a bool array) answer for arrays large enough to take that route, in every order: np.evaluate hands a plain array to
        ///     them, so they must not ask np.evaluate back.
        /// </summary>
        [NDScoped]
        [TestMethod]
        public void MaskFunctions_AndTheirFusedForms_AgreeAtStreamSizes()
        {
            var flat = np.arange(60_000);
            var mask = (flat % 7 == 3).reshape(300, 200);
            var sparse = (flat == 41_234).reshape(300, 200);
            using (new AssertionScope())
                foreach (var m in new[] { mask, sparse, mask.copy('F'), sparse.T, mask["::2"], np.zeros(new Shape(300, 200), np.@bool), np.ones(new Shape(300, 200), np.@bool) })
                    foreach (int? axis in new int?[] { null, 0, 1 })
                    {
                        var numbers = m.astype(np.int64);
                        long[] want = np.sum(numbers, NDAxis.FromNullable(axis)).ToArray<long>();
                        long extent = axis is int a ? m.shape[a] : m.size;
                        NDExpr Fold(Func<NDExpr, NDExpr> flatForm, Func<NDExpr, int, NDExpr> axisForm) => axis is int x ? axisForm(m, x) : flatForm(m);
                        np.count_nonzero(m, NDAxis.FromNullable(axis)).ToArray<long>().Should().Equal(want);
                        np.sum(m, NDAxis.FromNullable(axis)).ToArray<long>().Should().Equal(want);
                        np.evaluate(Fold(e => NDExpr.CountNonzero(e), (e, x) => NDExpr.CountNonzero(e, x))).ToArray<long>().Should().Equal(want);
                        np.evaluate(Fold(e => NDExpr.Sum(e), (e, x) => NDExpr.Sum(e, x))).ToArray<long>().Should().Equal(want);
                        np.any(m, NDAxis.FromNullable(axis)).ToArray<bool>().Should().Equal(want.Select(c => c > 0));
                        np.evaluate(Fold(e => NDExpr.Any(e), (e, x) => NDExpr.Any(e, x))).ToArray<bool>().Should().Equal(want.Select(c => c > 0));
                        np.all(m, NDAxis.FromNullable(axis)).ToArray<bool>().Should().Equal(want.Select(c => c == extent));
                        np.evaluate(Fold(e => NDExpr.All(e), (e, x) => NDExpr.All(e, x))).ToArray<bool>().Should().Equal(want.Select(c => c == extent));
                    }
        }
    }
}
