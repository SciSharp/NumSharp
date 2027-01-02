using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AwesomeAssertions.Execution;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Unmanaged.Pooling;

namespace NumSharp.Tests.Backends.Iterators
{
    /// <summary>
    ///     Many rows of a few elements, whose operands do not form one run, are computed as a few long runs
    ///     (<see cref="NDIterRef.ForEachRun"/>): the values of the statements, wherever the operands and the result lie.
    /// </summary>
    /// <remarks>
    ///     What that saves is held by <c>OpenBugs.NDExpr.ShortRows.cs</c>. The operands of a run are <see cref="NDIterRunsTests"/>, the
    ///     copies of their rows <see cref="Kernels.RowCopyTests"/>.
    ///     <para>The reference is NumPy's statement sequence over contiguous copies of the operands, which no driver for rows is
    ///     involved in. Which NaN np.spacing returns depends on the length of the loop, so NaNs count as equal.</para>
    /// </remarks>
    [TestClass]
    public class NDEvaluateShortRowTests
    {
        /// <summary>The dtypes, one of each size and class twice.</summary>
        private static readonly NPTypeCode[] Dtypes =
        {
            NPTypeCode.Boolean, NPTypeCode.Byte, NPTypeCode.Int16, NPTypeCode.Half, NPTypeCode.Int32, NPTypeCode.Single, NPTypeCode.Int64, NPTypeCode.Double, NPTypeCode.Decimal,
            NPTypeCode.Complex, NPTypeCode.SByte, NPTypeCode.UInt64,
        };

        /// <summary>Different numbers for the elements of an array, exact in every dtype.</summary>
        /// <param name="dtype">The dtype.</param>
        /// <param name="seed">Where they begin.</param>
        /// <param name="dims">The shape.</param>
        /// <returns>A row-major array of values from 1 to 97 (bools: some of each).</returns>
        private static NDArray Numbers(NPTypeCode dtype, int seed, params long[] dims)
        {
            var v = new double[dims.Aggregate(1L, (a, b) => a * b)];
            for (int i = 0; i < v.Length; i++)
                v[i] = dtype == NPTypeCode.Boolean ? (i * 7 + seed) % 3 % 2 : (i * 31L + seed) % 97 + 1;
            return np.array(v).astype(dtype).reshape(dims);
        }

        /// <summary>The ways an operand of <paramref name="rows"/> x <paramref name="width"/> can lie, by name.</summary>
        /// <param name="dtype">Its dtype.</param>
        /// <param name="seed">Where its numbers begin.</param>
        /// <param name="rows">The rows.</param>
        /// <param name="width">The elements of a row.</param>
        /// <returns>Each way's name and the array, one that broadcasts to the shape or a view of it.</returns>
        private static (string How, NDArray Array)[] EveryWay(NPTypeCode dtype, int seed, long rows, long width) => new[]
        {
            ("dense", Numbers(dtype, seed, rows, width)),
            ("a row", Numbers(dtype, seed, width)),
            ("a column", Numbers(dtype, seed, rows, 1)),
            ("cut from wider rows", Numbers(dtype, seed, rows, width + 3)[$":, 2:{width + 2}"]),
            ("every second column", Numbers(dtype, seed, rows, 2 * width)[":, ::2"]),
            ("columns from last to first", Numbers(dtype, seed, rows, width)[":, ::-1"]),
            ("rows from last to first", Numbers(dtype, seed, rows, width)["::-1"]),
            ("both from last to first, with gaps", Numbers(dtype, seed, 2 * rows, 3 * width)["::-2, ::-3"]),
            ("transposed", Numbers(dtype, seed, width, rows).T),
            ("every second row", Numbers(dtype, seed, 2 * rows, width)["::2"]),
            ("one value", Numbers(dtype, seed, 1, 1)),
        };

        /// <summary>A result as one line; NaNs count as equal.</summary>
        /// <param name="r">The array.</param>
        /// <returns>Dtype, shape and bytes.</returns>
        private static string Text(NDArray r) => NDEvaluateSharedNodeTests.Text(r, anyNaN: true);

        /// <summary>The kernel calls over runs that an action makes on this thread.</summary>
        /// <param name="action">The action.</param>
        /// <returns>The calls; 0 when the rows were computed one by one.</returns>
        private static long RunsOf(Action action)
        {
            long before = NDIterRef.RunCalls;
            action();
            return NDIterRef.RunCalls - before;
        }

        /// <summary>
        ///     Two operands, each lying in any of eleven ways, in rows of 1 to 40 elements: the values are those of the contiguous
        ///     arrays, and the rows are computed in runs whenever they do not form one already.
        /// </summary>
        /// <param name="dtype">The dtype of the first operand; the second one's is another, so that a run holds two sizes.</param>
        /// <exception cref="Exception">The assertion framework's failure exception for a wrong value or dtype, or for rows of three
        ///     that are computed one by one.</exception>
        [NDScoped]
        [TestMethod]
        [DynamicData(nameof(EveryDtype))]
        public void AnyTwoLayouts_InRowsOfAnyLength(NPTypeCode dtype)
        {
            NPTypeCode other = dtype is NPTypeCode.Decimal ? NPTypeCode.Int32 : dtype is NPTypeCode.Double ? NPTypeCode.Single : NPTypeCode.Int16;
            using var scope = new AssertionScope();
            foreach (long width in new long[] { 1, 2, 3, 4, 5, 8, 17, 40 })
            {
                const long rows = 90;
                foreach (var (how, a) in EveryWay(dtype, 1, rows, width))
                    foreach (var (how2, b) in EveryWay(other, 50, rows, width))
                    {
                        // An addition keeps every dtype's own loop; one operand twice makes it a tree, not a single function.
                        NDArray result = null;
                        long runs = RunsOf(() => result = np.evaluate((NDExpr)a + b + a));
                        NDArray first = np.ascontiguousarray(a), second = np.ascontiguousarray(b);
                        NDArray expected = np.add(np.add(first, second), first);
                        Text(result).Should().Be(Text(expected), "{0} {1} + {2} {3} in rows of {4}", how, dtype, how2, other, width);
                        if (width == 3 && a.ndim == 2 && how is "cut from wider rows" or "columns from last to first")
                            runs.Should().BeInRange(1, 3, "{0} + {1}: 270 elements", how, how2);
                    }
            }
        }

        /// <summary>The rows of <see cref="AnyTwoLayouts_InRowsOfAnyLength"/>.</summary>
        public static IEnumerable<object[]> EveryDtype => Dtypes.Select(t => new object[] { t });

        /// <summary>
        ///     The result goes into an array that lies in any way, where its rows are apart: the values arrive, and the elements of its
        ///     owner beside them stay.
        /// </summary>
        /// <param name="dtype">The dtype of the operands and the result.</param>
        /// <exception cref="Exception">The assertion framework's failure exception for a wrong or a touched element.</exception>
        [NDScoped]
        [TestMethod]
        [DynamicData(nameof(EveryDtype))]
        public void AResultThatLiesApart(NPTypeCode dtype)
        {
            using var scope = new AssertionScope();
            foreach (long width in new long[] { 1, 3, 4, 9, 33 })
            {
                const long rows = 70;
                NDArray x = Numbers(dtype, 3, rows, width), row = Numbers(dtype, 11, width);
                string expected = Text(np.add(np.multiply(x, row), x));
                foreach (string slices in new[]
                         {
                             $":{rows}, 1:{width + 1}", $":{rows}, :{2 * width}:2", $":{rows}, {width - 1}::-1", $"{rows - 1}::-1, 2:{width + 2}", $"::2, 1:{width + 1}",
                         })
                {
                    NDArray owner = Numbers(dtype, 60, 2 * rows, 2 * width + 3), untouched = owner.copy();
                    NDArray part = owner[slices];
                    np.evaluate((NDExpr)x * row + x, @out: part).Should().BeSameAs(part);
                    Text(part).Should().Be(expected, "{0} into [{1}] of a wider array, rows of {2}", dtype, slices, width);
                    np.copyto(part, untouched[slices]);
                    Text(owner).Should().Be(Text(untouched), "{0} into [{1}]: nothing beside the result is written", dtype, slices);
                }
            }
        }

        /// <summary>
        ///     Several expressions in one pass over rows of any length and operands that lie in any way: each has the values of its
        ///     statements, and one run serves them all.
        /// </summary>
        /// <param name="dtype">The dtype of the first operand; the second one's is another.</param>
        /// <exception cref="Exception">The assertion framework's failure exception for a wrong value, or for rows of three that are
        ///     computed one by one.</exception>
        /// <remarks>A pass has a kernel call for each expression, so a call of it per row cost more than separate evaluations in
        ///     runs: 298 us instead of 15 for two expressions over (10000, 3) and a column. Now 10.</remarks>
        [NDScoped]
        [TestMethod]
        [DynamicData(nameof(EveryDtype))]
        public void SeveralExpressions_InOneRun(NPTypeCode dtype)
        {
            NPTypeCode other = dtype is NPTypeCode.Decimal ? NPTypeCode.Int32 : dtype is NPTypeCode.Double ? NPTypeCode.Single : NPTypeCode.Int16;
            using var scope = new AssertionScope();
            foreach (long width in new long[] { 1, 3, 4, 17, 40 })
            {
                const long rows = 90;
                foreach (var (how, a) in EveryWay(dtype, 1, rows, width))
                    foreach (var (how2, b) in EveryWay(other, 50, rows, width))
                    {
                        NDExpr x = a, y = b, sum = x + y;
                        NDArray[] results = null;
                        int before = NDExpr.TuplePasses;
                        long runs = RunsOf(() => results = np.evaluate(new[] { sum, sum * x, NDExpr.Max(x, y) + 1 }));
                        NDArray first = np.ascontiguousarray(a), second = np.ascontiguousarray(b), both = np.add(first, second);
                        string what = $"{how} {dtype} and {how2} {other} in rows of {width}";
                        Text(results[0]).Should().Be(Text(both), "the sum of {0}", what);
                        Text(results[1]).Should().Be(Text(np.multiply(both, first)), "its product, of {0}", what);
                        Text(results[2]).Should().Be(Text(np.add(np.maximum(first, second), 1)), "the maximum of {0}", what);
                        if (width == 3 && a.ndim == 2 && how is "cut from wider rows" or "columns from last to first")
                        {
                            // An addition of decimals may overflow, so each expression is evaluated by itself.
                            runs.Should().BeInRange(1, dtype == NPTypeCode.Decimal ? 9 : 3, "{0}", what);
                            (NDExpr.TuplePasses - before).Should().Be(dtype == NPTypeCode.Decimal ? 0 : 1, "{0}", what);
                        }
                    }
            }
        }

        /// <summary>
        ///     The results of one pass each in an array that lies in its own way, some of them over the operands: every value arrives, and
        ///     nothing beside them is written.
        /// </summary>
        /// <param name="dtype">The dtype of the operands and the results.</param>
        /// <exception cref="Exception">The assertion framework's failure exception for a wrong or a touched element.</exception>
        [NDScoped]
        [TestMethod]
        [DynamicData(nameof(EveryDtype))]
        public void SeveralResultsThatLieApart(NPTypeCode dtype)
        {
            using var scope = new AssertionScope();
            foreach (long width in new long[] { 1, 3, 9, 33 })
            {
                const long rows = 70;
                NDArray row = Numbers(dtype, 11, width);
                string[] ways = { $":{rows}, 1:{width + 1}", $":{rows}, :{2 * width}:2", $":{rows}, {width - 1}::-1", $"{rows - 1}::-1, 2:{width + 2}", $"::2, 1:{width + 1}" };
                for (int k = 0; k < ways.Length; k++)
                {
                    // x is overwritten by the first expression, which the second and third have read; the third goes beside it.
                    NDArray ownerX = Numbers(dtype, 60, 2 * rows, 2 * width + 3), ownerY = Numbers(dtype, 70, 2 * rows, 2 * width + 3), beforeX = ownerX.copy(), beforeY = ownerY.copy();
                    NDArray x = ownerX[ways[k]], y = ownerY[ways[(k + 2) % ways.Length]];
                    NDArray wasX = x.copy('C'), wasY = y.copy('C');
                    NDExpr X = x, Y = y;
                    int before = NDExpr.TuplePasses;
                    var results = np.evaluate(new[] { X * row + Y, Y + X, X + X }, @out: new[] { x, null, y });
                    string what = $"{dtype}, rows of {width}, [{ways[k]}] and [{ways[(k + 2) % ways.Length]}]";
                    (NDExpr.TuplePasses - before).Should().Be(dtype == NPTypeCode.Decimal ? 0 : 1, "{0}", what);
                    results[0].Should().BeSameAs(x);
                    Text(x).Should().Be(Text(np.add(np.multiply(wasX, row), wasY)), "the first, over an operand: {0}", what);
                    Text(results[1]).Should().Be(Text(np.add(wasY, wasX)), "the second: {0}", what);
                    Text(y).Should().Be(Text(np.add(wasX, wasX)), "the third, over the other: {0}", what);
                    np.copyto(x, wasX);
                    np.copyto(y, wasY);
                    Text(ownerX).Should().Be(Text(beforeX), "{0}: nothing beside the first is written", what);
                    Text(ownerY).Should().Be(Text(beforeY), "{0}: nothing beside the third is written", what);
                }
            }
        }

        /// <summary>
        ///     Two kinds of <c>out=</c> that a pass writes and no run may: one that lies in columns, for which nothing is fetched into a panel
        ///     as it is for an operand, and one whose rows are one row of memory, which has no room for a run. Whichever of the results it is.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a wrong element or a run.</exception>
        [NDScoped]
        [TestMethod]
        public void SeveralResultsThatNoRunMayWrite()
        {
            NDArray a = Numbers(NPTypeCode.Double, 3, 300, 300), b = Numbers(NPTypeCode.Double, 90, 300, 300), sum = np.add(a, b), product = np.multiply(a, b);
            NDExpr x = a, y = b;
            using var scope = new AssertionScope();
            foreach (var (first, second) in new (NDArray, NDArray)[] { (null, np.zeros(new Shape(300, 300)).T), (np.zeros(new Shape(300, 300)).T, null) })
            {
                NDArray[] results = null;
                int before = NDExpr.TuplePasses;
                RunsOf(() => results = np.evaluate(new[] { x + y, x * y }, @out: new[] { first, second })).Should().Be(0, "a call per row of 300");
                (NDExpr.TuplePasses - before).Should().Be(1);
                Text(results[0].copy('C')).Should().Be(Text(sum));
                Text(results[1].copy('C')).Should().Be(Text(product));
            }

            // Ninety rows of three in the place of one row, of one element each, and of one element: the last value written stays, and what
            // lies beside it is not touched.
            NDArray c = Numbers(NPTypeCode.Double, 3, 90, 3), d = Numbers(NPTypeCode.Double, 50, 90, 3);
            var exprs = new[] { (NDExpr)c + d, (NDExpr)c * d };
            NDArray[] fresh = { np.add(c, d), np.multiply(c, d) };
            foreach (var (strides, kept) in new[] { (new long[] { 0, 8 }, "89"), (new long[] { 8, 0 }, ":, 2"), (new long[] { 0, 0 }, "89, 2") })
                foreach (int which in new[] { 0, 1 })
                {
                    NDArray memory = np.full(new Shape(160), -1.0), alone = np.full(new Shape(160), -1.0);
                    NDArray Repeated(NDArray of) => NDArray.as_strided(of["8:98"], new Shape(90, 3), strides, false, true);
                    var into = new NDArray[2];
                    into[which] = Repeated(memory);
                    NDArray[] results = null;
                    string what = $"result {which} in steps of {strides[0]} and {strides[1]} bytes";
                    RunsOf(() => results = np.evaluate(exprs, @out: into)).Should().Be(0, "{0}", what);
                    np.evaluate(exprs[which], @out: Repeated(alone));
                    memory.ToArray<double>().Should().Equal(alone.ToArray<double>(), "{0} is what its expression leaves alone", what);
                    double[] last = fresh[which][kept].ToArray<double>();
                    memory.ToArray<double>().Should().Equal(Enumerable.Range(0, 160).Select(i => i >= 8 && i < 8 + last.Length ? last[i - 8] : -1), "{0}", what);
                    Text(results[1 - which]).Should().Be(Text(fresh[1 - which]), "{0}", what);
                }
        }

        /// <summary>
        ///     A result that is asked for in another dtype is converted run by run, whatever its rows are: the bytes of the statement's
        ///     astype, for a new array, one row, one axis, and an array that lies in any way.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a wrong or a touched element, or for a
        ///     conversion that is not made in runs.</exception>
        /// <remarks>It went through the iterator's buffers, row by row: 48,000 float64 in rows of three to float32 in 78 us, now in
        ///     12, their two statements in 34.</remarks>
        [NDScoped]
        [TestMethod]
        public void AResultOfAnotherDtype()
        {
            using var scope = new AssertionScope();
            // Rows that lie apart: up to 1 KB they are copied together, a longer one is read where it lies and ends the run.
            foreach (var (width, runs) in new[] { (100L, 4L), (127L, 5L), (128L, 40L), (200L, 40L), (1500L, 80L) })
            {
                NDArray part = Numbers(NPTypeCode.Double, 4, 40, width + 1)[":, 1:"], single = null;
                RunsOf(() => single = np.evaluate((NDExpr)part * 2.0 + part, dtype: np.float32)).Should().Be(runs, "40 rows of {0}, cut from longer ones", width);
                Text(single).Should().Be(Text(np.add(np.multiply(part, 2.0), part).astype(np.float32)), "40 rows of {0}", width);
            }

            foreach (var (from, to) in new[]
                     {
                         (NPTypeCode.Double, NPTypeCode.Single), (NPTypeCode.Single, NPTypeCode.Double), (NPTypeCode.Double, NPTypeCode.Int32), (NPTypeCode.Int32, NPTypeCode.Half), (NPTypeCode.Half, NPTypeCode.Complex),
                         (NPTypeCode.Complex, NPTypeCode.Single), (NPTypeCode.Int64, NPTypeCode.Byte), (NPTypeCode.Byte, NPTypeCode.Boolean), (NPTypeCode.Decimal, NPTypeCode.Double), (NPTypeCode.Double, NPTypeCode.Decimal),
                     })
                foreach (long[] dims in new[] { new long[] { 80, 3 }, new long[] { 3, 1500 }, new long[] { 80, 1 }, new long[] { 2500 }, new long[] { 6, 5, 4 }, new long[] { 1, 1 } })
                {
                    string what = $"{from} to {to}, ({string.Join(",", dims)})";
                    NDArray x = Numbers(from, 3, dims), row = Numbers(from, 11, dims[^1]), expected = np.add(np.multiply(x, row), x).astype(to);
                    NDExpr tree = (NDExpr)x * row + x;
                    NDArray result = null;
                    RunsOf(() => result = np.evaluate(tree, dtype: to, casting: "unsafe")).Should().BeGreaterThan(0, "{0}: converted in runs", what);
                    Text(result).Should().Be(Text(expected), "{0}: a new array", what);

                    string lead = string.Concat(Enumerable.Repeat(":, ", dims.Length - 1));
                    foreach (string last in new[] { $"1:{dims[^1] + 1}", $":{2 * dims[^1]}:2", $"{dims[^1] - 1}::-1" })
                    {
                        NDArray owner = Numbers(to, 60, dims.Select((d, k) => k == dims.Length - 1 ? 2 * d + 3 : d).ToArray()), untouched = owner.copy(), part = owner[lead + last];
                        np.evaluate(tree, @out: part, casting: "unsafe");
                        Text(part).Should().Be(Text(expected), "{0}: into [{1}{2}]", what, lead, last);
                        np.copyto(part, untouched[lead + last]);
                        Text(owner).Should().Be(Text(untouched), "{0}: nothing beside [{1}{2}] is written", what, lead, last);
                    }
                }

            NDArray wide = Numbers(NPTypeCode.Double, 1, 3, 1500), longRow = Numbers(NPTypeCode.Double, 2, 1500);
            RunsOf(() => np.evaluate((NDExpr)wide * longRow + 1.0, dtype: np.float32)).Should().Be(6, "a row of 1,500 is cut in two");
            RunsOf(() => np.evaluate((NDExpr)wide * longRow + 1.0)).Should().Be(0, "no conversion: a call per long row");
        }

        /// <summary>
        ///     Three and four axes, one of them short, the operands broadcast along any: a batch of images with a gain per image, per
        ///     column or per channel.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a wrong value.</exception>
        [NDScoped]
        [TestMethod]
        public void MoreAxes_AndEveryBroadcast()
        {
            using var scope = new AssertionScope();
            long[] full = { 5, 6, 7, 3 };
            NDArray image = Numbers(NPTypeCode.Single, 1, full);
            for (int repeated = 0; repeated < 16; repeated++)
            {
                NDArray gain = Numbers(NPTypeCode.Single, 5, full.Select((n, d) => (repeated >> d & 1) != 0 ? 1 : n).ToArray());
                foreach (var (how, img) in new[]
                         {
                             ("as it is", image), ("channels first", Numbers(NPTypeCode.Single, 1, 3, 5, 6, 7).transpose(new[] { 1, 2, 3, 0 })), ("bgr", image["..., ::-1"]),
                             ("upside down", image[":, ::-1"]), ("two axes swapped", Numbers(NPTypeCode.Single, 1, 6, 5, 7, 3).swapaxes(0, 1)),
                         })
                {
                    NDArray dense = np.ascontiguousarray(img), wide = np.ascontiguousarray(np.broadcast_to(gain, new Shape(full)));
                    Text(np.evaluate((NDExpr)img * gain - img)).Should().Be(Text(np.subtract(np.multiply(dense, wide), dense)), "{0}, a gain of ({1})", how, gain.Shape);
                }
            }
        }

        /// <summary>
        ///     The limits: twelve rows and more, of at most 2,048 bytes, of which at most 768 are copied. Beyond them there is a call of
        ///     the kernel per row, with the same values.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for another number of kernel calls or for a wrong
        ///     value.</exception>
        /// <remarks>A run is 8 KB of the largest dtype, cut to whole rows and to a multiple of 64 elements where there is
        ///     room.</remarks>
        [NDScoped]
        [TestMethod]
        public void WhatBecomesARun()
        {
            using var scope = new AssertionScope();
            foreach (var (rows, width, dtype, layout, runs) in new (long, long, NPTypeCode, string, long)[]
                     {
                         // The number of rows.
                         (11, 3, NPTypeCode.Double, "row", 0), (12, 3, NPTypeCode.Double, "row", 1), (320, 3, NPTypeCode.Double, "row", 1), (321, 3, NPTypeCode.Double, "row", 2),
                         // 960 = 15 * 64 doubles are the 3 * 64 * 5 that fit into 1,024; 1,920 floats; 384 complexes.
                         (3200, 3, NPTypeCode.Double, "row", 10), (6400, 3, NPTypeCode.Single, "row", 10), (1280, 3, NPTypeCode.Complex, "row", 10), (81920, 3, NPTypeCode.Byte, "row", 31),
                         // 5 * 64 = 320 does not fit three times, 17 * 64 = 1,088 not once: whole rows then.
                         (960, 5, NPTypeCode.Double, "row", 5), (1020, 17, NPTypeCode.Double, "row", 17),
                         // The width: 2,048 bytes of the largest dtype.
                         (40, 256, NPTypeCode.Double, "row", 10), (40, 257, NPTypeCode.Double, "row", 0), (40, 512, NPTypeCode.Single, "row", 10), (40, 513, NPTypeCode.Single, "row", 0),
                         // The bytes that are copied: 96 doubles are 768, and a kernel would read a stepped operand one by one as well.
                         (40, 96, NPTypeCode.Double, "column", 4), (40, 97, NPTypeCode.Double, "column", 0), (40, 96, NPTypeCode.Double, "part", 4), (40, 97, NPTypeCode.Double, "part", 0),
                         (40, 96, NPTypeCode.Double, "reversed", 4), (40, 97, NPTypeCode.Double, "reversed", 0), (40, 256, NPTypeCode.Double, "transposed", 10), (40, 48, NPTypeCode.Double, "column and part", 2),
                         (40, 49, NPTypeCode.Double, "column and part", 0),
                     })
            {
                NDArray x = Numbers(dtype, 1, rows, width);
                NDArray Laid(string how) => how switch
                {
                    "row" => Numbers(dtype, 9, width),
                    "column" => Numbers(dtype, 9, rows, 1),
                    "part" => Numbers(dtype, 9, rows, width + 1)[":, 1:"],
                    "reversed" => Numbers(dtype, 9, rows, width)[":, ::-1"],
                    _ => Numbers(dtype, 9, width, rows).T,
                };
                // A row that repeats is not copied: beside it, one operand alone is measured.
                NDArray k = Laid(layout.Split(" and ")[0]), k2 = Laid(layout.Contains(" and ") ? layout.Split(" and ")[1] : "row"), result = null;
                RunsOf(() => result = np.evaluate(((NDExpr)x + k) * k2)).Should().Be(runs, "{0} rows of {1} {2}, {3}", rows, width, dtype, layout);
                Text(result).Should().Be(Text(np.multiply(np.add(x, np.ascontiguousarray(k)), np.ascontiguousarray(k2))), "{0} rows of {1} {2}, {3}", rows, width, dtype, layout);
            }
        }

        /// <summary>
        ///     Operands that lie in columns beside one that lies in rows, a matrix and its transpose among them: the values are the
        ///     statements', for every dtype, for whole arrays and for parts, from last to first, over two and three axes, and for a
        ///     result that lies in columns itself.
        /// </summary>
        /// <param name="dtype">The dtype of the operands and the result.</param>
        /// <exception cref="Exception">The assertion framework's failure exception for a wrong value, or for an element beside the
        ///     result that was written.</exception>
        /// <remarks>Such an operand's rows are fetched a few at a time, transposed. The shapes are on both sides of what decides that:
        ///     4 rows, 256 columns, 8 KB a row (32 rows up to there, 16 beyond), a row in one run or in pieces.</remarks>
        [NDScoped]
        [TestMethod]
        [DynamicData(nameof(EveryDtype))]
        public void OperandsThatLieInColumns(NPTypeCode dtype)
        {
            using var scope = new AssertionScope();
            foreach (long[] dims in new[]
                     {
                         new long[] { 3, 300 }, new long[] { 4, 256 }, new long[] { 40, 255 }, new long[] { 40, 300 }, new long[] { 70, 513 }, new long[] { 17, 1100 }, new long[] { 9, 2600 },
                         new long[] { 5, 36, 90 }, new long[] { 6, 5, 300 }, new long[] { 3, 300, 7 },
                     })
            {
                int nd = dims.Length;
                long[] back = Enumerable.Reverse(dims).ToArray();
                NDArray inRows = Numbers(dtype, 1, dims), rows = np.ascontiguousarray(inRows);
                NDArray Columns(int seed, Func<long, long> extent, string part) => Numbers(dtype, seed, back.Select(extent).ToArray())[string.Join(", ", back.Select(_ => part))].T;
                var ways = new List<(string, NDArray)>
                {
                    ("transposed", Numbers(dtype, 7, back).T), ("transposed, a part", Columns(8, d => d + 2, "1:-1")), ("transposed, from last to first", Columns(9, d => d, "::-1")),
                    ("transposed, every second", Columns(10, d => 2 * d, "::2")), ("transposed, its last axis from last to first", Numbers(dtype, 11, back)["::-1"].T),
                };
                if (nd == 3)
                    ways.Add(("its axes in the order 1, 2, 0", Numbers(dtype, 12, dims[1], dims[2], dims[0]).transpose(new[] { 2, 0, 1 })));
                foreach (var (how, x) in ways)
                {
                    NDArray columns = np.ascontiguousarray(x), expected = np.add(np.multiply(rows, columns), columns);
                    Text(np.evaluate((NDExpr)inRows * x + x)).Should().Be(Text(expected), "{0} ({1}): {2}", dtype, string.Join(",", dims), how);

                    // The result in columns, as every second element of an array: what lies between them stays.
                    NDArray owner = Numbers(dtype, 60, back.Select((d, k) => k == nd - 1 ? 2 * d : d).ToArray()), untouched = owner.copy();
                    NDArray target = owner["..., ::2"].T;
                    np.evaluate((NDExpr)inRows * x + x, @out: target);
                    Text(target).Should().Be(Text(expected), "{0} ({1}): {2}, into columns", dtype, string.Join(",", dims), how);
                    Text(owner["..., 1::2"]).Should().Be(Text(untouched["..., 1::2"]), "{0} ({1}): {2}, beside the result", dtype, string.Join(",", dims), how);
                }
            }

            // The result's columns are adjacent inside another axis: a run goes on into the next four rows.
            long columnsOfOne = System.Math.Max(4, 1200 / dtype.SizeOf());
            NDArray a = Numbers(dtype, 1, 6, 4, columnsOfOne), row = Numbers(dtype, 2, columnsOfOne);
            NDArray into = np.zeros(new Shape(6, columnsOfOne, 4), DType.From(dtype)).transpose(new[] { 0, 2, 1 });
            np.evaluate((NDExpr)a * row + a, @out: into);
            Text(into).Should().Be(Text(np.add(np.multiply(a, row), a)), "{0}: into columns inside an axis", dtype);
        }

        /// <summary>
        ///     A row beside a column is one call of the kernel over up to 8 KB, whole rows if they fit and even pieces of one if not, and
        ///     a call ends where the fetched rows do: 32 of them up to 8 KB a row, 16 beyond.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for another number of calls.</exception>
        /// <remarks>Without that the kernel read a column's elements one by one, each from a cache line of its own: 2,000 x 2,000
        ///     float64 took 45 ms, now 8, and their two statements 26. Fewer than 4 rows, or 256 columns, are left as they are.</remarks>
        [NDScoped]
        [TestMethod]
        public void AMatrixBesideItsTranspose_IsReadInPieces()
        {
            using var scope = new AssertionScope();
            foreach (var (rows, width, dtype, runs) in new (long, long, NPTypeCode, long)[]
                     {
                         (3, 400, NPTypeCode.Double, 0), (4, 255, NPTypeCode.Double, 0), (4, 256, NPTypeCode.Double, 1), (12, 257, NPTypeCode.Double, 4),
                         // Three rows of 300 are a run; 32 rows are eleven of them, the last with two; the other eight three.
                         (40, 300, NPTypeCode.Double, 14), (32, 300, NPTypeCode.Double, 11), (40, 600, NPTypeCode.Single, 14),
                         // 1,024 doubles are the longest piece: 3,000 are three, and 16 rows of 1,100 two each.
                         (40, 3000, NPTypeCode.Double, 120), (20, 1100, NPTypeCode.Double, 40), (4, 1024, NPTypeCode.Double, 4),
                         (40, 300, NPTypeCode.Complex, 40), (40, 300, NPTypeCode.Byte, 3),
                     })
            {
                NDArray x = Numbers(dtype, 1, rows, width), y = Numbers(dtype, 9, width, rows).T, result = null;
                RunsOf(() => result = np.evaluate((NDExpr)x + y + x)).Should().Be(runs, "{0} rows of {1} {2}", rows, width, dtype);
                Text(result).Should().Be(Text(np.add(np.add(x, np.ascontiguousarray(y)), x)), "{0} rows of {1} {2}", rows, width, dtype);
            }
        }

        /// <summary>
        ///     Operands that form one run together stay one kernel call, in either order of memory, and so does an expression of a
        ///     single long axis.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when they are cut into blocks.</exception>
        [NDScoped]
        [TestMethod]
        public void OneRun_StaysOneRun()
        {
            NDArray x = Numbers(NPTypeCode.Double, 1, 400, 3), y = Numbers(NPTypeCode.Double, 2, 400, 3), one = Numbers(NPTypeCode.Double, 3, 1, 1);
            RunsOf(() => np.evaluate((NDExpr)x * y + one).Dispose()).Should().Be(0, "dense operands");
            RunsOf(() => np.evaluate((NDExpr)x.T * y.T + one).Dispose()).Should().Be(0, "column-major operands");
            RunsOf(() => np.evaluate((NDExpr)x["::2"].reshape(-1) * 2.0 + 1.0).Dispose()).Should().Be(0, "one axis");
            RunsOf(() => np.evaluate((NDExpr)Numbers(NPTypeCode.Double, 1, 3, 400) * Numbers(NPTypeCode.Double, 2, 3, 1) + 1.0).Dispose()).Should().Be(0, "three long rows");
        }

        /// <summary>
        ///     The result may be an operand, the same elements or others of the same memory: every value is computed from what the
        ///     operands held before, as in NumPy.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a value computed from another
        ///     result.</exception>
        [NDScoped]
        [TestMethod]
        public void AResultThatIsAnOperand()
        {
            using var scope = new AssertionScope();
            foreach (var (what, into, from) in new[]
                     {
                         ("itself", ":, 1:4", ":, 1:4"), ("one column on", ":, 1:4", ":, 2:5"), ("one column back", ":, 2:5", ":, 1:4"), ("one row on", ":-1, 1:4", "1:, 1:4"),
                         ("one row back", "1:, 1:4", ":-1, 1:4"), ("itself from last to first", ":, 1:4", ":, 3:0:-1"),
                     })
            {
                NDArray owner = Numbers(NPTypeCode.Double, 1, 500, 6), before = owner.copy(), row = Numbers(NPTypeCode.Double, 2, 3);
                NDArray target = owner[into];
                np.evaluate((NDExpr)owner[from] * row + target, @out: target);
                NDArray expected = before.copy();
                np.copyto(expected[into], np.add(np.multiply(before[from], row), before[into]));
                Text(owner).Should().Be(Text(expected), "the operand is {0}", what);
            }
        }

        /// <summary>
        ///     A delegate is called once per element, in the order of the iteration, and what it throws reaches the caller.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for another sequence of calls or another
        ///     exception.</exception>
        /// <exception cref="InvalidOperationException">What the second delegate throws; the test catches it.</exception>
        [NDScoped]
        [TestMethod]
        public void ADelegate_IsCalledOncePerElement_InOrder()
        {
            NDArray x = np.arange(150.0).reshape(50, 3), row = np.array(new[] { 1000.0, 2000.0, 3000.0 });
            var seen = new List<double>();
            Func<double, double> note = v => { seen.Add(v); return v; };
            NDArray result = null;
            RunsOf(() => result = np.evaluate(NDExpr.Call(note, (NDExpr)x + row))).Should().Be(1, "50 rows are one run");
            seen.Should().Equal(np.add(x, row).ToArray<double>(), "every element once, one after another");
            result.ToArray<double>().Should().Equal(seen);

            // Fetched by columns, called by rows.
            NDArray wide = np.arange(12000.0).reshape(40, 300), columns = np.arange(12000.0).reshape(300, 40).T;
            seen.Clear();
            RunsOf(() => result = np.evaluate(NDExpr.Call(note, (NDExpr)wide * columns))).Should().Be(14, "a matrix beside its transpose");
            seen.Should().Equal(np.multiply(wide, columns).ToArray<double>(), "every element once, one after another");

            Func<double, double> refuse = v => v > 1100 ? throw new InvalidOperationException("too large") : v;
            var act = () => np.evaluate(NDExpr.Call(refuse, (NDExpr)x + row));
            act.Should().Throw<InvalidOperationException>().WithMessage("too large");
            result = np.evaluate((NDExpr)x + row + 1.0);
            Text(result).Should().Be(Text(np.add(np.add(x, row), 1.0)), "the next evaluation is not touched by it");
        }

        /// <summary>
        ///     More operands than their blocks fit on the stack, every one of them apart: the blocks come from the pool and go back to
        ///     it, also when the kernel throws.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a wrong value or for a buffer that is
        ///     kept.</exception>
        /// <exception cref="InvalidOperationException">What the delegate throws; the test catches it.</exception>
        [NDScoped]
        [TestMethod]
        public void ManyOperandsThatLieApart()
        {
            var parts = Enumerable.Range(0, 9).Select(i => Numbers(NPTypeCode.Double, i, 2000, 5)[":, 1:4"]).ToArray();
            NDExpr Sum() => parts.Skip(1).Aggregate((NDExpr)parts[0], (sum, part) => sum + part);
            NDArray expected = parts.Skip(1).Aggregate(np.ascontiguousarray(parts[0]), (sum, part) => np.add(sum, np.ascontiguousarray(part)));
            NDArray result = null;
            RunsOf(() => result = np.evaluate(Sum())).Should().Be(7, "6,000 elements in runs of 960");
            Text(result).Should().Be(Text(expected));

            Func<double, double> refuse = _ => throw new InvalidOperationException("no");
            for (int i = 0; i < 200; i++)
            {
                var act = () => np.evaluate(NDExpr.Call(refuse, Sum()));
                act.Should().Throw<InvalidOperationException>();
            }

            Text(np.evaluate(Sum())).Should().Be(Text(expected), "after 200 that failed");
        }

        /// <summary>The blocks that come from the pool go back to it, whether the kernel returns or throws, and whether its values are
        ///     kept or reduced.</summary>
        /// <exception cref="Exception">The assertion framework's failure exception when a call keeps one.</exception>
        /// <exception cref="InvalidOperationException">What the delegate throws; the test catches it.</exception>
        /// <remarks>The pool's counters are the process's, so the test runs alone; arrays that other tests left to the finalizer can
        ///     only make the number of held buffers smaller.</remarks>
        [NDScoped]
        [TestMethod, DoNotParallelize]
        public void ABlockFromThePool_GoesBack()
        {
            var parts = Enumerable.Range(0, 9).Select(i => Numbers(NPTypeCode.Double, i, 2000, 5)[":, 1:4"]).ToArray();
            NDExpr sum = parts.Skip(1).Aggregate((NDExpr)parts[0], (all, part) => all + part);
            Func<double, double> refuse = _ => throw new InvalidOperationException("no");
            NDExpr refused = NDExpr.Call(refuse, sum);
            NDArray result = np.zeros(new Shape(2000, 3), np.float64);
            long Held() => SizeBucketedBufferPool.Hits + SizeBucketedBufferPool.Misses + SizeBucketedBufferPool.ZeroedAllocs - SizeBucketedBufferPool.Returns - SizeBucketedBufferPool.ReturnsFreed;

            foreach (var (what, call) in new (string, Action)[]
                     {
                         ("returns", () => np.evaluate(sum, @out: result)),
                         ("throws", () => ((Action)(() => np.evaluate(refused, @out: result))).Should().Throw<InvalidOperationException>()),
                         ("returns, reduced along the rows", () => np.evaluate(NDExpr.Sum(sum, 1)).Dispose()), ("returns, reduced along the columns", () => np.evaluate(NDExpr.Max(sum, 0)).Dispose()),
                         ("throws, reduced", () => ((Action)(() => np.evaluate(NDExpr.Sum(refused)))).Should().Throw<InvalidOperationException>()),
                         ("throws, its rows reduced", () => ((Action)(() => np.evaluate(NDExpr.ArgMax(refused, 1)))).Should().Throw<InvalidOperationException>()),
                         ("throws, its columns counted", () => ((Action)(() => np.evaluate(NDExpr.CountNonzero(refused, 0)))).Should().Throw<InvalidOperationException>()),
                     })
            {
                call();
                long before = Held();
                for (int i = 0; i < 100; i++)
                    call();
                (Held() - before).Should().BeLessThan(50, "100 calls of a kernel that {0} hold nothing", what);
            }
        }

        /// <summary>
        ///     When the kernel throws, a result that shares memory with an operand is left as it was: it was being computed into a copy,
        ///     which is dropped, as NumPy drops it. A result of its own keeps the runs that were complete.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when the copy is written back.</exception>
        /// <exception cref="InvalidOperationException">What the delegate throws; the test catches it.</exception>
        [NDScoped]
        [TestMethod]
        public void AFailure_LeavesAnOverlappingResultAsItWas()
        {
            NDArray owner = np.arange(3000.0).reshape(500, 6), before = owner.copy(), row = np.array(new[] { 0.5, 0.25, 0.125 });
            Func<double, double> refuse = v => v > 2990 ? throw new InvalidOperationException("the last rows") : -v;
            NDArray target = owner[":, 1:4"];
            var act = () => np.evaluate(NDExpr.Call(refuse, (NDExpr)owner[":, 2:5"] + row), @out: target);
            act.Should().Throw<InvalidOperationException>().WithMessage("the last rows");
            Text(owner).Should().Be(Text(before), "the elements computed before the failure were a copy's");

            NDArray own = np.zeros(new Shape(500, 3), np.float64);
            act = () => np.evaluate(NDExpr.Call(refuse, (NDExpr)owner[":, 2:5"] + row), @out: own);
            act.Should().Throw<InvalidOperationException>();
            own.GetDouble(0, 0).Should().Be(-2.5, "the first run was complete");
        }

        /// <summary>
        ///     An expression that is divided into parts (a function of the engine beside vectors) computes its short rows as runs as
        ///     well, and so does one that computes element after element.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a wrong value or for rows computed one by
        ///     one.</exception>
        [NDScoped]
        [TestMethod]
        public void EveryWayOfComputing_TakesRuns()
        {
            NDArray x = Numbers(NPTypeCode.Single, 1, 700, 3), row = Numbers(NPTypeCode.Single, 2, 3), column = Numbers(NPTypeCode.Double, 3, 700, 1), whole = Numbers(NPTypeCode.Int32, 4, 700, 5)[":, :3"];
            using var scope = new AssertionScope();
            foreach (var (formula, tree, statements) in new (string, Func<NDExpr>, Func<NDArray>)[]
                     {
                         ("sign(x - row) * x", () => NDExpr.Sign((NDExpr)x - row) * x, () => np.multiply(np.sign(np.subtract(x, row)), x)),
                         ("where(whole > row, column, x)", () => NDExpr.Where((NDExpr)whole > row, column, x), () => np.where(np.greater(whole, row), column, x)),
                         ("(x * column).astype(int32) + whole", () => NDExpr.Cast((NDExpr)x * column, np.int32) + whole, () => np.add(np.multiply(x, column).astype(np.int32), whole)),
                         ("exp(-(x - row) ** 2)", () => NDExpr.Exp(-NDExpr.Square((NDExpr)x - row) / 1000f), () => np.exp(np.divide(np.negative(np.square(np.subtract(x, row))), 1000f))),
                     })
            {
                foreach (var kernels in Enum.GetValues<NDExprKernels>())
                {
                    NDExpr.Kernels = kernels;
                    try
                    {
                        NDArray result = null;
                        RunsOf(() => result = np.evaluate(tree())).Should().BeInRange(2, 3, "{0}, {1}: 2,100 elements", formula, kernels);
                        Text(result).Should().Be(Text(statements()), "{0}, {1}", formula, kernels);
                    }
                    finally
                    {
                        NDExpr.Kernels = NDExprKernels.Planned;
                    }
                }
            }
        }

        /// <summary>
        ///     An expression that is run over an iterator of one's own (<see cref="NDIterRef.ExecuteExpression"/>) takes runs too, but
        ///     where a row is computed from rows before it: a sum into an output that repeats along the row, a running sum from one row
        ///     to the next. Those keep the order in which the iterator walks.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a wrong value or another number of kernel
        ///     calls.</exception>
        [NDScoped]
        [TestMethod]
        public void AnIteratorOfOnesOwn()
        {
            void Run(NDExpr expression, NDArray[] operands, NDIterGlobalFlags flags = 0)
            {
                var perOp = operands.Select(_ => NDIterPerOpFlags.READONLY).ToArray();
                perOp[^1] = NDIterPerOpFlags.READWRITE;
                using var iter = NDIterRef.MultiNew(operands.Length, operands, NDIterGlobalFlags.EXTERNAL_LOOP | flags, NPY_ORDER.NPY_CORDER, NPY_CASTING.NPY_SAFE_CASTING, perOp);
                iter.ExecuteExpression(expression, operands.SkipLast(1).Select(o => o.typecode).ToArray(), operands[^1].typecode);
            }

            NDArray x = Numbers(NPTypeCode.Double, 1, 50, 3), row = Numbers(NPTypeCode.Double, 2, 3), result = np.zeros(new Shape(50, 3), np.float64);
            NDExpr sum = NDExpr.Input(0) + NDExpr.Input(1);
            RunsOf(() => Run(sum, new[] { x, row, result })).Should().Be(1, "50 rows are one run");
            Text(result).Should().Be(Text(np.add(x, row)));

            NDArray sums = np.zeros(new Shape(50, 1), np.float64), repeated = np.lib.stride_tricks.as_strided(sums, new Shape(50, 3), new long[] { 8, 0 }, writeable: true);
            RunsOf(() => Run(sum, new[] { x, repeated, repeated }, NDIterGlobalFlags.REDUCE_OK)).Should().Be(0, "every element of a row is added to the same output");
            Text(sums).Should().Be(Text(np.sum(x, 1, keepdims: true)), "the sum of each row");

            NDArray running = np.zeros(new Shape(51, 4), np.float64);
            RunsOf(() => Run(sum, new[] { x, running[":-1, :3"], running["1:, :3"] })).Should().Be(0, "a row is computed from the one before it");
            Text(running["1:, :3"]).Should().Be(Text(np.cumsum(x, 0)), "the running sum of the rows");

            running = np.zeros(new Shape(51, 4), np.float64);
            RunsOf(() => Run(sum, new[] { x, running[":0:-1, :3"], running["-2::-1, :3"] })).Should().Be(0, "the same upwards");
            Text(running["-2::-1, :3"]).Should().Be(Text(np.cumsum(x, 0)), "the running sum, from the last row up");

            // Columns of a square that are written as its rows are read: both begin with the same element.
            NDArray square = Numbers(NPTypeCode.Double, 3, 50, 50), expected = square.copy();
            for (int i = 0; i < 50; i++)
                for (int j = 0; j < 3; j++)
                    expected.SetDouble(expected.GetDouble(i, j) + row.GetDouble(j), j, i);
            RunsOf(() => Run(sum, new[] { square[":, :3"], row, square.T[":, :3"] })).Should().Be(0, "a row reads what the rows before it wrote");
            Text(square).Should().Be(Text(expected));

            NDArray both = Numbers(NPTypeCode.Double, 3, 50, 4), before = both.copy();
            RunsOf(() => Run(sum, new[] { both[":, 1:"], row, both[":, 1:"] })).Should().Be(1, "the output lies exactly as an input does");
            Text(both[":, 1:"]).Should().Be(Text(np.add(before[":, 1:"], row)));
        }

        /// <summary>Threads that evaluate one expression at the same time have blocks of their own.</summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a value of another thread's run.</exception>
        [TestMethod]
        public void Threads_DoNotShareBlocks()
        {
            var owners = Enumerable.Range(0, 4).Select(i => Numbers(NPTypeCode.Double, i, 3000, 5)).ToArray();
            using var row = Numbers(NPTypeCode.Double, 7, 3);
            var expected = owners.Select(o => { using var part = o[":, 1:4"]; using var t = np.multiply(part, row); using var r = np.add(t, part); return Text(r); }).ToArray();
            Parallel.For(0, 64, new ParallelOptions { MaxDegreeOfParallelism = 4 }, i =>
            {
                using var part = owners[i % 4][":, 1:4"];
                using var result = np.evaluate((NDExpr)part * row + part);
                Text(result).Should().Be(expected[i % 4]);
            });
            foreach (var owner in owners)
                owner.Dispose();
        }

        /// <summary>
        ///     Random expressions over random layouts of two to four axes, in rows of 1 to 8 elements, against their statements.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a wrong value.</exception>
        [NDScoped]
        [TestMethod]
        public void RandomExpressions_EqualTheirStatements()
        {
            var rng = new System.Random(16);
            using var assertions = new AssertionScope();
            long inRuns = 0;
            for (int draw = 0; draw < 400; draw++)
            {
                var dims = Enumerable.Range(0, rng.Next(2, 5)).Select(_ => (long)rng.Next(1, 12)).ToArray();
                dims[^1] = rng.Next(1, 9);
                NDArray Operand()
                {
                    var order = Enumerable.Range(0, dims.Length).ToArray();
                    if (rng.Next(3) == 0)
                        rng.Shuffle(order);
                    var extents = new long[dims.Length];
                    var slices = new string[dims.Length];
                    for (int k = 0; k < dims.Length; k++)
                        (extents[k], slices[k]) = rng.Next(8) switch
                        {
                            0 => (1L, ":"), 1 => (2 * dims[order[k]], "::2"), 2 => (dims[order[k]], "::-1"), 3 => (dims[order[k]] + 2, "1:-1"), 4 => (3 * dims[order[k]], "::-3"),
                            _ => (dims[order[k]], ":"),
                        };
                    var back = new int[dims.Length];
                    for (int k = 0; k < back.Length; k++)
                        back[order[k]] = k;
                    return np.broadcast_to(Numbers(rng.Next(2) == 0 ? NPTypeCode.Double : NPTypeCode.Single, draw, extents)[string.Join(",", slices)].transpose(back), new Shape(dims));
                }

                NDArray a = Operand(), b = Operand(), c = Operand();
                NDArray result = null;
                inRuns += RunsOf(() => result = np.evaluate(((NDExpr)a - b) * c / (NDExpr.Abs(b) + 1f))) > 0 ? 1 : 0;
                NDArray x = np.ascontiguousarray(a), y = np.ascontiguousarray(b), z = np.ascontiguousarray(c);
                Text(result).Should().Be(Text(np.divide(np.multiply(np.subtract(x, y), z), np.add(np.abs(y), 1f))), "draw {0}: ({1})", draw, string.Join(",", dims));
            }

            inRuns.Should().BeGreaterThan(200, "most draws are many short rows");
        }

        /// <summary>
        ///     The remainder of a division by zero is the C library's NaN, as NumPy's, also where the compiler knows both operands: it
        ///     folds <c>1.0 % 0.0</c> with a library of its own, whose NaN has the other sign.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a NaN with other bits.</exception>
        /// <remarks>Whether an integer is a NaN is such an operand, always false. The statements compute it at run time.</remarks>
        [NDScoped]
        [TestMethod]
        public void ARemainderTheCompilerKnows_IsTheLibrarys()
        {
            NDArray counts = np.arange(20);
            using var scope = new AssertionScope();
            foreach (var dtype in new[] { NPTypeCode.Single, NPTypeCode.Double })
            {
                NDArray zeros = np.isnan(counts).astype(dtype), ones = np.isfinite(counts).astype(dtype);
                NDExpr zero = NDExpr.Cast(NDExpr.IsNaN(counts), dtype), one = NDExpr.Cast(NDExpr.IsFinite(counts), dtype);
                foreach (var (what, tree, statement) in new (string, NDExpr, NDArray)[]
                         {
                             ("1 mod 0", NDExpr.Mod(one, zero), np.mod(ones, zeros)), ("0 mod 0", NDExpr.Mod(zero, zero), np.mod(zeros, zeros)),
                             ("1 fmod 0", NDExpr.Fmod(one, zero), np.fmod(ones, zeros)), ("a literal mod 0", NDExpr.Mod(1.0, zero), np.mod(1.0, zeros)),
                             ("infinity mod 1", NDExpr.Mod(NDExpr.Divide(one, zero), one), np.mod(np.divide(ones, zeros), ones)), ("5 mod 0", NDExpr.Mod(NDExpr.Multiply(one, 5.0), zero), np.mod(np.multiply(ones, 5.0), zeros)),
                         })
                    NDEvaluateSharedNodeTests.Text(np.evaluate(tree)).Should().Be(NDEvaluateSharedNodeTests.Text(statement), "{0}, {1}", what, dtype);
            }
        }
    }
}
