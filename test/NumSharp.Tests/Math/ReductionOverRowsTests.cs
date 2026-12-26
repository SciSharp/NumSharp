using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.Intrinsics.X86;
using AwesomeAssertions;
using AwesomeAssertions.Execution;
using NumSharp.Backends;
using NumSharp.Backends.Iteration;

namespace NumSharp.Tests.Math
{
    /// <summary>
    ///     The sum, the mean, the variance, the maximum and the minimum along axes whose elements lie next to each other, which
    ///     <see cref="NumPyRowReduce"/> computes for eight rows at a time: NumPy's bits for every length of a row, and the bytes of the routes
    ///     that take one row after another for every layout and special value.
    /// </summary>
    /// <remarks>
    ///     Which way a reduction goes does not show in its result, so <see cref="NumPyRowReduce.Runs"/> proves that the rows went here, and
    ///     <see cref="NumPyRowReduce.Disabled"/> gives the other routes' answer. Both belong to the current thread.
    /// </remarks>
    [TestClass]
    public class ReductionOverRowsTests
    {
        /// <summary>The lengths of the rows: every one up to three vectors, and those around the places where NumPy's pairwise sum changes its
        /// form (8, 128) and where its halves are no longer equal.</summary>
        private static readonly int[] Lengths =
        {
            2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 31, 32, 33, 40, 47, 63, 64, 65, 100, 127, 128, 129,
            135, 136, 137, 200, 255, 256, 257, 264, 300, 511, 512, 513, 1000, 1031, 4099,
        };

        /// <summary>
        ///     Signed 24-bit integers of a multiplicative sequence, divided by 2**20: numbers that both languages build without rounding, and
        ///     whose sums round differently in every order.
        /// </summary>
        /// <param name="count">How many.</param>
        /// <param name="dtype">float32 or float64.</param>
        /// <returns>A fresh 1-D array.</returns>
        private static NDArray Sequence(int count, string dtype)
            => np.array(Enumerable.Range(0, count).Select(k => ((long)(unchecked((uint)k * 2654435761u + 12345u) >> 8) - (1 << 23)) / 1048576.0).ToArray()).astype(np.dtype(dtype));

        /// <summary>One step of FNV-1a over 64 bits.</summary>
        /// <param name="digest">The digest so far.</param>
        /// <param name="value">What to add.</param>
        /// <returns>The new digest.</returns>
        private static ulong Mix(ulong digest, ulong value) => unchecked((digest ^ value) * 0x100000001B3ul);

        /// <summary>FNV-1a over an array's bytes in C order.</summary>
        /// <param name="a">The array.</param>
        /// <returns>The digest.</returns>
        private static ulong Digest(NDArray a) => Bytes(a).Aggregate(0xCBF29CE484222325ul, (digest, b) => Mix(digest, b));

        /// <summary>An array's bytes in C order: signs of zeros and payloads of NaN included.</summary>
        /// <param name="a">The array.</param>
        /// <returns>The bytes.</returns>
        private static unsafe byte[] Bytes(NDArray a)
        {
            using var c = a.copy('C');
            return new ReadOnlySpan<byte>((byte*)c.Address + c.Shape.offset * c.dtypesize, checked((int)(c.size * c.dtypesize))).ToArray();
        }

        /// <summary>
        ///     NumPy's bits for rows of every length, along the last axis of (3, 7, n) and along the last two of (11, 5, n).
        /// </summary>
        /// <param name="dtype">The dtype.</param>
        /// <param name="function">What is computed.</param>
        /// <param name="numpy">The digest of NumPy's results over all lengths, one after another.</param>
        /// <exception cref="Exception">The assertion framework's failure exception for another bit.</exception>
        /// <remarks>
        ///     <code>
        ///     k = np.arange(21 * n, dtype=np.uint64)
        ///     x = ((((k * 2654435761 + 12345) &amp; 0xFFFFFFFF) >> 8).astype(np.int64) - (1 &lt;&lt; 23)) * 2.0 ** -20    # as dtype, (3, 7, n)
        ///     np.sum(x, -1)  np.mean(x, -1)  np.var(x, -1)  np.std(x, -1, ddof=1)  np.max(x, -1)  np.min(x, -1)  np.sum(x * x, -1)
        ///     np.sum(x, (1, 2))  np.mean(x, (1, 2))  np.var(x, (1, 2))    # of (11, 5, n), the lengths up to 200
        ///     </code>
        ///     NumPy 2.5.4, the same with its AVX2 and its AVX-512 loops.
        /// </remarks>
        [NDScoped]
        [TestMethod]
        [DataRow("float32", "sum", 0xBD8BB5673F03C8ACul), DataRow("float32", "mean", 0xA330321780ED6649ul), DataRow("float32", "var", 0x77956D2B756EBE05ul),
         DataRow("float32", "std", 0x7F7AC2300E450A74ul), DataRow("float32", "max", 0x77BE96D63F559A4Aul), DataRow("float32", "min", 0x09CF1BBD6B753258ul),
         DataRow("float32", "sum of squares", 0x5FB5485652C67030ul), DataRow("float32", "sum over two axes", 0x745DE2E9D73647DAul),
         DataRow("float32", "mean over two axes", 0xB614B114ADE27882ul), DataRow("float32", "var over two axes", 0xA257CF34AA04A8C9ul),
         DataRow("float64", "sum", 0x37FF9E185843376Eul), DataRow("float64", "mean", 0x18E880B5ADC1BEB1ul), DataRow("float64", "var", 0x5DF64207BCE6F9DAul),
         DataRow("float64", "std", 0x0BC3E45B70A82C28ul), DataRow("float64", "max", 0x1F53F3C2FD551B38ul), DataRow("float64", "min", 0xDC767935399E5123ul),
         DataRow("float64", "sum of squares", 0x2391AA85431D6D7Ful), DataRow("float64", "sum over two axes", 0xA2E9E919337EACF2ul),
         DataRow("float64", "mean over two axes", 0xA88BEB7E30E073B4ul), DataRow("float64", "var over two axes", 0xEC25A330AC9D604Eul)]
        public void EveryLength_GivesNumPysBits(string dtype, string function, ulong numpy)
        {
            bool two = function.EndsWith("two axes");
            var set = new NDAxis(1, 2);
            Func<NDArray, NDArray> call = function switch
            {
                "sum" => x => np.sum(x, -1), "mean" => x => np.mean(x, -1), "var" => x => np.var(x, -1), "std" => x => np.std(x, -1, ddof: 1),
                "max" => x => np.max(x, -1), "min" => x => np.min(x, -1), "sum of squares" => x => np.evaluate(NDExpr.Sum((NDExpr)x * x, -1)),
                "sum over two axes" => x => np.sum(x, set), "mean over two axes" => x => np.mean(x, set), _ => x => np.var(x, set),
            };
            foreach (bool alone in new[] { false, true })
            {
                ulong digest = 0xCBF29CE484222325ul;
                NumPyRowReduce.Disabled = alone;
                try
                {
                    foreach (int n in two ? Lengths.Take(40) : Lengths)
                    {
                        var x = two ? Sequence(55 * n, dtype).reshape(11, 5, n) : Sequence(21 * n, dtype).reshape(3, 7, n);
                        int before = NumPyRowReduce.Runs;
                        digest = Mix(digest, Digest(call(x)));
                        // A computed operand is evaluated in blocks of 8 KB: a row that has one for itself is summed alone.
                        bool one = function == "sum of squares" && 2 * n * x.dtypesize > 8192;
                        if (Avx.IsSupported && !alone && !one)
                            NumPyRowReduce.Runs.Should().BeGreaterThan(before, "rows of {0} go eight at a time", n);
                    }
                }
                finally
                {
                    NumPyRowReduce.Disabled = false;
                }

                digest.Should().Be(numpy, alone ? "one row after another" : "eight rows at a time");
            }
        }

        /// <summary>
        ///     The rows of an array in every layout that a view can have, over ordinary numbers and over every kind of special value: the bytes,
        ///     the strides and the writeability of the routes that take one row after another.
        /// </summary>
        /// <param name="single">Whether float32 or float64.</param>
        /// <exception cref="Exception">The assertion framework's failure exception for another byte.</exception>
        /// <remarks>Those routes are held to NumPy's bits by the oracle, which NaN of several included. Layouts that are not served are among
        ///     these on purpose: they must stay as they were.</remarks>
        [NDScoped]
        [TestMethod]
        [DataRow(true), DataRow(false)]
        public void AnyLayoutAndValue_GivesTheBytesOfOneRowAfterAnother(bool single)
        {
            var random = new System.Random(single ? 41 : 42);
            var here = new Dictionary<string, int>();
            using var scope = new AssertionScope();
            for (int turn = 0; turn < 260; turn++)
            {
                var (x, axis, layout) = Operand(random, single);
                var set = x.ndim < 3 ? new NDAxis(0, 1) : turn % 3 == 0 ? new NDAxis(0, x.ndim - 1) : new NDAxis(x.ndim - 2, x.ndim - 1);
                foreach (var (name, call) in new (string, Func<NDArray>)[]
                         {
                             ("sum", () => np.sum(x, axis)), ("mean, keepdims", () => np.mean(x, axis, keepdims: true)), ("var, keepdims", () => np.var(x, axis, keepdims: true)),
                             ("std, ddof 1", () => np.std(x, axis, ddof: 1)), ("max", () => np.max(x, axis)), ("min, keepdims", () => np.min(x, axis, keepdims: true)),
                             ("nanmax", () => np.nanmax(x, axis)), ("nanmin", () => np.nanmin(x, axis)), ("sum over a set", () => np.sum(x, set, keepdims: true)),
                             ("var over a set", () => np.var(x, set)), ("sum(-(x * x))", () => np.evaluate(NDExpr.Sum(-((NDExpr)x * x), axis, keepdims: true))),
                         })
                {
                    NDArray expected;
                    NumPyRowReduce.Disabled = true;
                    try
                    {
                        expected = call();
                    }
                    finally
                    {
                        NumPyRowReduce.Disabled = false;
                    }

                    int before = NumPyRowReduce.Runs;
                    var actual = call();
                    if (NumPyRowReduce.Runs != before)
                        here[layout] = here.GetValueOrDefault(layout) + 1;
                    actual.Shape.strides.Should().Equal(expected.Shape.strides, "{0} of {1}", name, layout);
                    actual.Shape.IsWriteable.Should().Be(expected.Shape.IsWriteable, "{0} of {1}", name, layout);
                    Bytes(actual).AsSpan().SequenceEqual(Bytes(expected)).Should().BeTrue("{0} of {1}, shape {2}", name, layout, x.Shape);
                }
            }

            if (!Avx.IsSupported)
                return;
            // Of the other two layouts only what is computed first has such rows: the deviations of a variance, a formula's values.
            foreach (string layout in new[] { "C", "C, 4-D", "the kept axes exchanged", "rows with gaps", "F along axis 0", "every second row" })
                here.GetValueOrDefault(layout).Should().BeGreaterThan(100, "most reductions of {0} have such rows", layout);
        }

        /// <summary>A random operand: an array or a view, and the axis along which its elements lie next to each other.</summary>
        /// <param name="random">The random numbers.</param>
        /// <param name="single">Whether float32 or float64.</param>
        /// <returns>The operand, the axis and the layout's name.</returns>
        private static (NDArray X, int Axis, string Layout) Operand(System.Random random, bool single)
        {
            int n = random.Next(4) switch { 0 => random.Next(2, 9), 1 => random.Next(8, 40), 2 => random.Next(1, 20) * 8, _ => random.Next(100, 300) };
            int a = random.Next(3, 20), b = random.Next(2, 6), c = random.Next(2, 4);
            NDArray Some(params int[] shape) => Values(random, single, shape.Aggregate((p, q) => p * q)).reshape(shape);
            return random.Next(8) switch
            {
                0 => (Some(a * b, n), 1, "C"),
                1 => (Some(a, b, c, n), 3, "C, 4-D"),
                2 => (np.transpose(Some(a, b, n), new[] { 1, 0, 2 }), 2, "the kept axes exchanged"),
                3 => (Some(a, n + 3)[$":, 1:{n + 1}"], 1, "rows with gaps"),
                4 => (np.transpose(Some(a, b, n), new[] { 2, 1, 0 }), 0, "F along axis 0"),
                5 => (Some(a, b, c, n)["::2, 1:, :, :"], 3, "every second row"),
                6 => (Some(a, b, n)[":, :, ::-1"], 2, "a reversed axis"),
                _ => (np.broadcast_to(Some(a, 1, n), new Shape(a, b, n)), 2, "a repeated axis"),
            };
        }

        /// <summary>
        ///     Random values of one kind: ordinary ones, huge ones whose sums overflow, tiny ones below the normal range, and ordinary ones with
        ///     zeros of both signs, infinities or NaNs of their own payloads, signaling ones too, now and then or everywhere.
        /// </summary>
        /// <param name="random">The random numbers.</param>
        /// <param name="single">Whether float32 or float64.</param>
        /// <param name="count">How many.</param>
        /// <returns>A fresh 1-D array.</returns>
        private static unsafe NDArray Values(System.Random random, bool single, int count)
        {
            var x = new NDArray(single ? NPTypeCode.Single : NPTypeCode.Double, new Shape(count), false);
            int kind = random.Next(10);
            double scale = kind == 1 ? single ? 1e38 : 1e308 : kind == 2 ? single ? 1e-41 : 1e-310 : 1;
            double often = kind switch { 3 => 0.6, 4 => 1, 5 => 0.01, 6 => 0.001, 7 => 0.02, 8 => 0.5, _ => 0 };
            for (int i = 0; i < count; i++)
            {
                double value = (random.NextDouble() - (kind == 9 ? 1 : 0.5)) * scale;
                bool special = random.NextDouble() < often, negative = random.Next(2) == 0;
                if (special && kind < 5)
                    value = negative ? -0d : 0d;
                if (special && kind == 5)
                    value = negative ? double.NegativeInfinity : double.PositiveInfinity;
                // A NaN is written as bits: a conversion would make a signaling one quiet.
                if (single)
                    ((float*)x.Address)[i] = special && kind > 5
                        ? BitConverter.UInt32BitsToSingle(0x7F800001u + (uint)random.Next(0x7FFFFE) | (negative ? 0x80000000u : 0)) : (float)value;
                else
                    ((double*)x.Address)[i] = special && kind > 5
                        ? BitConverter.UInt64BitsToDouble(0x7FF0000000000001ul + (ulong)random.NextInt64(0xFFFFFFFFFFFFE) | (negative ? 1ul << 63 : 0)) : value;
            }

            return x;
        }

        /// <summary>
        ///     Which rows go eight at a time: those for which NumPy's iterator hands its loop a whole row as one run, and for each layout that is
        ///     close to that but not it, none.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for another answer.</exception>
        [NDScoped]
        [TestMethod]
        public void OnlyDenseRows_AreServed()
        {
            if (!Avx.IsSupported)
                Assert.Inconclusive("without AVX no rows are.");
            NDArray x = Sequence(4 * 5 * 6, "float32").reshape(4, 5, 6), flat = Sequence(120, "float32");
            NDArray Windows(long step, long width) => np.lib.stride_tricks.as_strided(flat, new Shape(10, width), new[] { step * 4, 4L });
            using var scope = new AssertionScope();
            foreach (var (name, array, axes, served) in new (string, NDArray, int[], bool)[]
                     {
                         ("the last axis", x, new[] { 2 }, true), ("the last two", x, new[] { 1, 2 }, true), ("the first axis", x, new[] { 0 }, false),
                         ("the middle axis", x, new[] { 1 }, false), ("the first and the last", x, new[] { 0, 2 }, false), ("every axis, which is one row", x, new[] { 0, 1, 2 }, false),
                         ("the first axis of an F array", np.asfortranarray(x), new[] { 0 }, true), ("the first two of an F array", np.asfortranarray(x), new[] { 0, 1 }, true),
                         ("the last axis of an F array", np.asfortranarray(x), new[] { 2 }, false), ("rows with gaps", x[":, :, :4"], new[] { 2 }, true),
                         ("two axes with gaps inside", x[":, :, :4"], new[] { 1, 2 }, false), ("two axes with gaps around", x[":, :3, :"], new[] { 1, 2 }, true),
                         ("one row", x[":1, :1, :"], new[] { 2 }, false), ("two rows", x[":1, :2, :"], new[] { 2 }, true), ("rows of one element", x[":, :, :1"], new[] { 2 }, false),
                         ("rows of two", x[":, :, :2"], new[] { 2 }, true), ("every second element", x[":, :, ::2"], new[] { 2 }, false),
                         ("reversed rows", x[":, :, ::-1"], new[] { 2 }, false), ("rows in reversed order", x["::-1, :, :"], new[] { 2 }, false),
                         ("a row given twice", np.broadcast_to(x[":1, :, :"], new Shape(4, 5, 6)), new[] { 2 }, false), ("windows two elements apart", Windows(2, 7), new[] { 1 }, true),
                         ("windows one element apart, as near as the elements of a window", Windows(1, 7), new[] { 1 }, false), ("float64", x.astype(np.float64), new[] { 2 }, true),
                         ("float16", x.astype(np.float16), new[] { 2 }, false), ("int32", x.astype(np.int32), new[] { 2 }, false), ("complex128", x.astype(np.complex128), new[] { 2 }, false),
                         ("no rows", x[":0, :, :"], new[] { 2 }, false), ("no elements", x[":, :, :0"], new[] { 2 }, false), ("axes of one element between", x.reshape(4, 1, 5, 1, 6), new[] { 3, 4 }, true),
                     })
            {
                var reduced = Enumerable.Range(0, array.ndim).Select(d => axes.Contains(d)).ToArray();
                NumPyRowReduce.Serves(array, reduced).Should().Be(served, name);
            }
        }

        /// <summary>
        ///     The rows of a group come from as many runs of the inner kept axis as it takes, and their results go where the output has them:
        ///     every number of rows up to three groups, in two runs or more, along every pair of kept axes.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for another sum.</exception>
        [NDScoped]
        [TestMethod]
        public void EveryNumberOfRows_LandsInItsPlace()
        {
            using var scope = new AssertionScope();
            for (int a = 1; a <= 6; a++)
                for (int b = 1; b <= 9; b++)
                    for (int gap = 0; gap <= 1; gap++)
                    {
                        // Every element of a row is the row's number, so a sum names the row it was taken from.
                        var rows = np.arange(a * (b + gap)).reshape(a, b + gap, 1);
                        var x = np.broadcast_to(rows, new Shape(a, b + gap, 3)).copy().astype(np.float32)[$":, :{b}, :"];
                        foreach (var view in new[] { x, np.transpose(x, new[] { 1, 0, 2 }) })
                        {
                            var number = view[":, :, 0"];
                            np.array_equal(np.sum(view, -1), number * 3).Should().BeTrue("sums of {0}", view.Shape);
                            np.array_equal(np.max(view, -1), number).Should().BeTrue("maxima of {0}", view.Shape);
                            np.array_equal(np.max(view.astype(np.float64), -1), number).Should().BeTrue("float64 maxima of {0}", view.Shape);
                            np.array_equal(np.sum(view.astype(np.float64), -1, keepdims: true)[":, :, 0"], number * 3).Should().BeTrue("float64 sums of {0}", view.Shape);
                            np.array_equal(np.var(view, -1), np.zeros_like(number)).Should().BeTrue("variances of {0}", view.Shape);
                        }
                    }
        }

        /// <summary>
        ///     What shares the way of a sum over several axes and is none: a product, a sum from a number of the caller's, over chosen elements
        ///     or into an array of the caller's. The rows here are ones that a plain sum takes eight at a time.
        /// </summary>
        /// <param name="dtype">The dtype.</param>
        /// <exception cref="Exception">The assertion framework's failure exception for another number.</exception>
        [NDScoped]
        [TestMethod]
        [DataRow("float32"), DataRow("float64")]
        public void OtherReductionsOverTheSameRows_KeepTheirMeaning(string dtype)
        {
            // Small whole numbers, so that every order gives the same: 1, 2, 3 and so on around to 3 in rows of 12.
            NDArray x = (np.arange(9 * 3 * 4) % 3 + 1).astype(np.dtype(dtype)).reshape(9, 3, 4), odd = np.equal(x, 1);
            var set = new NDAxis(1, 2);
            NDArray sums = np.full(new Shape(9), 24.0, np.dtype(dtype));
            using var scope = new AssertionScope();
            np.array_equal(np.sum(x, set), sums).Should().BeTrue();
            np.array_equal(np.prod(x, set), np.full(new Shape(9), 1296.0, np.dtype(dtype))).Should().BeTrue("(1 * 2 * 3) ** 4");
            np.array_equal(np.sum(x, set, initial: 2.5), sums + 2.5).Should().BeTrue("from 2.5");
            np.array_equal(np.prod(x, set, initial: 0), np.zeros(new Shape(9), np.dtype(dtype))).Should().BeTrue("a product from 0, which is where a sum starts");
            np.array_equal(np.sum(x, set, where: odd), np.full(new Shape(9), 4.0, np.dtype(dtype))).Should().BeTrue("the ones");
            np.array_equal(np.mean(x, set, where: odd), np.ones(new Shape(9), np.dtype(dtype))).Should().BeTrue("the mean of the ones");
            np.array_equal(np.var(x, set, mean: np.zeros(new Shape(9, 1, 1), np.dtype(dtype))), np.full(new Shape(9), 56.0 / 12, np.dtype(dtype))).Should().BeTrue("around a mean of the caller's");
            var into = np.zeros(new Shape(9), np.float64);
            np.sum(x, set, @out: into).Should().BeSameAs(into);
            np.array_equal(into, sums).Should().BeTrue("into an array of float64");
        }

        /// <summary>
        ///     The results go where the array that takes them has them, which need not be the order of the rows: that array's axes exchanged,
        ///     stepped and reversed, and nothing between its elements is written.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a result in another place.</exception>
        [NDScoped]
        [TestMethod]
        public void TheResults_MayLieInAnyOrder()
        {
            if (!Avx.IsSupported)
                Assert.Inconclusive("without AVX no rows are served.");
            var last = new[] { false, false, true };
            using var scope = new AssertionScope();
            foreach (string dtype in new[] { "float32", "float64" })
            {
                NDArray x = Sequence(4 * 9 * 12, dtype).reshape(4, 9, 12), sums = np.sum(x, -1), deviations = np.var(x, -1) * 12;
                foreach (var (name, room, take) in new (string, NDArray, Func<NDArray, NDArray>)[]
                         {
                             ("exchanged", np.full((9, 4), -1.5, np.dtype(dtype)), a => a.T), ("every second column", np.full((4, 18), -1.5, np.dtype(dtype)), a => a[":, ::2"]),
                             ("every second row", np.full((8, 9), -1.5, np.dtype(dtype)), a => a["::2, :"]), ("reversed", np.full((4, 9), -1.5, np.dtype(dtype)), a => a["::-1, ::-1"]),
                             ("exchanged and stepped", np.full((18, 4), -1.5, np.dtype(dtype)), a => a["::2, :"].T),
                         })
                {
                    var target = take(room);
                    NumPyRowReduce.TrySum(x, target, last, keepdims: false).Should().BeTrue(name);
                    np.array_equal(target, sums).Should().BeTrue("sums of {0}, {1}", dtype, name);
                    ((long)np.count_nonzero(np.equal(room, -1.5))).Should().Be(room.size - sums.size, "the places between, {0}", name);
                    NumPyRowReduce.TrySumOfSquaredDeviations(x, target, last, keepdims: false).Should().BeTrue(name);
                    np.allclose(target, deviations, 1e-5).Should().BeTrue("deviations of {0}, {1}", dtype, name);
                }
            }
        }

        /// <summary>
        ///     No byte outside the rows is read: rows of every short length that begin where readable memory begins and end where it ends.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for another sum; a byte too many ends the process.</exception>
        [TestMethod]
        public unsafe void Rows_AreReadToTheirEndAndNoFurther()
        {
            if (!FencedMemory.IsSupported)
                Assert.Inconclusive("the fences need VirtualAlloc (Windows).");
            using var memory = new FencedMemory(4);
            float* results = stackalloc float[8];
            double* wide = stackalloc double[8];
            foreach (bool atEnd in new[] { true, false })
                for (int rows = 2; rows <= 8; rows += 3)
                    for (int n = 2; n <= 140; n += n < 35 ? 1 : 7)
                    {
                        float* x = (float*)memory.Place(rows * n * sizeof(float), atEnd);
                        for (int i = 0; i < rows * n; i++)
                            x[i] = 1;
                        NumPyRowReduce.TrySumDense(NPTypeCode.Single, (byte*)x, rows, n, (byte*)results).Should().Be(Avx.IsSupported);
                        if (Avx.IsSupported)
                            results[rows - 1].Should().Be(n);
                        double* y = (double*)memory.Place(rows * n * sizeof(double), atEnd);
                        for (int i = 0; i < rows * n; i++)
                            y[i] = 1;
                        NumPyRowReduce.TrySumDense(NPTypeCode.Double, (byte*)y, rows, n, (byte*)wide).Should().Be(Avx.IsSupported);
                        if (Avx.IsSupported)
                            wide[rows - 1].Should().Be(n);
                    }
        }

        /// <summary>
        ///     A sum divided by the count of its elements: NumPy divides a float32 sum in float64 and rounds once more, which is the float32
        ///     quotient up to a count of 2**24, and is computed as one up to there. Zero gives NaN and the infinities.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for another quotient.</exception>
        [NDScoped]
        [TestMethod]
        public unsafe void DivisionByTheCount_RoundsAsNumPyDoes()
        {
            var random = new System.Random(8);
            var single = new NDArray(NPTypeCode.Single, new Shape(4099), false);
            var wide = new NDArray(NPTypeCode.Double, new Shape(4099), false);
            using var scope = new AssertionScope();
            foreach (long count in new[] { 0L, 1, 2, 3, 5, 7, 10, 48, 100, 255, 641, 1000, 65537, 1000003, (1 << 24) - 1, 1 << 24, (1 << 24) + 1, (1L << 31) + 3, random.Next(1 << 24), random.Next(1 << 24) })
            {
                float* f = (float*)single.Address;
                double* d = (double*)wide.Address;
                var quotients = new float[4099];
                var wideQuotients = new double[4099];
                for (int i = 0; i < quotients.Length; i++)
                {
                    // Any bits at all: NaNs, infinities and numbers below the normal range too.
                    f[i] = BitConverter.Int32BitsToSingle(random.Next(int.MinValue, int.MaxValue));
                    d[i] = BitConverter.Int64BitsToDouble(random.NextInt64(long.MinValue, long.MaxValue));
                    quotients[i] = (float)((double)f[i] / count);
                    wideQuotients[i] = d[i] / count;
                }

                DefaultEngine.DivideByCountLikeNumPy(single, count);
                DefaultEngine.DivideByCountLikeNumPy(wide, count);
                for (int i = 0; i < quotients.Length; i++)
                {
                    // Of 0 / 0 the sign is the processor's; the payload of a NaN that was divided stays.
                    if (BitConverter.SingleToInt32Bits(f[i]) != BitConverter.SingleToInt32Bits(quotients[i]))
                        f[i].Should().Be(quotients[i], "the {0}th divided by {1}", i, count);
                    if (BitConverter.DoubleToInt64Bits(d[i]) != BitConverter.DoubleToInt64Bits(wideQuotients[i]))
                        d[i].Should().Be(wideQuotients[i], "the {0}th divided by {1}", i, count);
                }
            }
        }
    }
}
