using System;
using System.Collections.Generic;
using System.Linq;
using AwesomeAssertions;
using AwesomeAssertions.Execution;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using NumSharp.Backends.Iteration;

namespace NumSharp.Tests.Backends.Kernels
{
    /// <summary>
    ///     Which of several NaNs a sum keeps: NumPy's (win-amd64), payload and sign, for float16, float32 and float64, whatever the length
    ///     and the stride are, in np.sum, in np.mean and in the sum of an expression.
    /// </summary>
    /// <remarks>
    ///     <para>x86 keeps the NaN of an addition's first operand, and the JIT chooses which operand that is wherever both are in registers: it
    ///     chose otherwise for two halves of a run on .NET 11 than before, and for a reversed or stepped block since .NET 10. An expression, which
    ///     reads its operands into a dense block first, then answered with another NaN than np.sum over the array itself.</para>
    ///     <para>The oracle reads every NaN as one value, so it cannot see any of this. The complex sum and the sum along an outer axis follow
    ///     other rules, which are not NumPy's yet (<c>OpenBugs.Reductions.cs</c>, groups 8 and 15).</para>
    /// </remarks>
    [TestClass]
    public class PairwiseSumNaNTests
    {
        /// <summary>The dtypes whose sums run in the pairwise folds.</summary>
        private static readonly NPTypeCode[] Dtypes = { NPTypeCode.Double, NPTypeCode.Single, NPTypeCode.Half };

        /// <summary>Lengths around every place where the sum changes its form: 8 accumulators, blocks of 128, their halves.</summary>
        private static readonly int[] Lengths = Enumerable.Range(1, 26).Concat(new[] { 31, 32, 33, 63, 64, 65, 71, 72, 73 }).Concat(Enumerable.Range(120, 18))
            .Concat(new[] { 199, 255, 256, 257, 263, 272, 300, 511, 1000, 4100, 9001 }).ToArray();

        /// <summary>The bits of a NaN that names an element.</summary>
        /// <param name="dtype">The dtype.</param>
        /// <param name="i">The element's number; its payload, and every third one is negative.</param>
        /// <returns>The bits of a quiet NaN.</returns>
        private static ulong NaN(NPTypeCode dtype, int i) => dtype switch
        {
            NPTypeCode.Double => 0x7FF8000000000000UL | (i % 3 == 0 ? 1UL << 63 : 0) | (uint)(i + 1),
            NPTypeCode.Single => 0x7FC00000UL | (i % 3 == 0 ? 1UL << 31 : 0) | (uint)(i + 1),
            _ => 0x7E00UL | (i % 3 == 0 ? 1UL << 15 : 0) | (uint)(i % 511 + 1),   // ten bits: two elements 1,533 apart look alike
        };

        /// <summary>An array of ones and NaNs that name their elements.</summary>
        /// <param name="dtype">The dtype.</param>
        /// <param name="nan">Whether each element is a NaN.</param>
        /// <param name="step">The stride, in elements; negative for a reversed view.</param>
        /// <returns>The elements in this order; the last one is the buffer's last, so a load past it meets the guard page of a run with
        ///     <c>NUMSHARP_DEBUG_GUARD_PAGES=1</c>.</returns>
        private static NDArray Laid(NPTypeCode dtype, bool[] nan, int step)
        {
            NDArray dense = dtype switch
            {
                NPTypeCode.Double => np.array(nan.Select((is1, i) => is1 ? NaN(dtype, i) : 0x3FF0000000000000UL).ToArray()).view(np.float64),
                NPTypeCode.Single => np.array(nan.Select((is1, i) => is1 ? (uint)NaN(dtype, i) : 0x3F800000u).ToArray()).view(np.float32),
                _ => np.array(nan.Select((is1, i) => is1 ? (ushort)NaN(dtype, i) : (ushort)0x3C00).ToArray()).view(np.float16),
            };
            if (step == 1)
                return dense;
            var x = np.zeros(new Shape((nan.Length - 1) * System.Math.Abs(step) + 1), dtype)[$"::{step}"];
            np.copyto(x, dense);
            return x;
        }

        /// <summary>The bits of one element.</summary>
        /// <param name="a">The array.</param>
        /// <param name="i">The element's number.</param>
        /// <returns>Its bits.</returns>
        private static ulong Bits(NDArray a, int i = 0)
        {
            a = a.reshape(-1);
            return a.typecode switch
            {
                NPTypeCode.Double => BitConverter.DoubleToUInt64Bits(a.GetDouble(i)),
                NPTypeCode.Single => BitConverter.SingleToUInt32Bits(a.GetSingle(i)),
                _ => BitConverter.HalfToUInt16Bits(a.GetHalf(i)),
            };
        }

        /// <summary>
        ///     The element whose NaN NumPy's sum of a run keeps: pairwise_sum over the elements' numbers instead of their values, each addition
        ///     keeping one of its operands. It named NumPy 2.5.4's NaN for 3,168 random sums of the three dtypes (2026-12-24).
        /// </summary>
        /// <param name="nan">Whether each element is a NaN.</param>
        /// <param name="from">The run's first element.</param>
        /// <param name="n">The run's length.</param>
        /// <returns>The element's number, -1 for a run without a NaN.</returns>
        private static int Kept(bool[] nan, int from, int n)
        {
            int At(int i) => nan[from + i] ? from + i : -1;
            static int Element(int sum, int element) => sum >= 0 ? sum : element;     // beside an element the running sum's
            static int Partial(int left, int right) => right >= 0 ? right : left;     // of two sums the later one's
            if (n > 128)
            {
                int half = n / 2;
                half -= half % 8;
                return Partial(Kept(nan, from, half), Kept(nan, from + half, n - half));
            }

            int kept = -1, i = 0;
            if (n >= 8)
            {
                var r = Enumerable.Range(0, 8).Select(At).ToArray();
                for (i = 8; i < n - n % 8; i++)
                    r[i % 8] = Element(r[i % 8], At(i));
                kept = Partial(Partial(Partial(r[0], r[1]), Partial(r[2], r[3])), Partial(Partial(r[4], r[5]), Partial(r[6], r[7])));
            }

            for (; i < n; i++)
                kept = Element(kept, At(i));
            return kept;
        }

        /// <summary>The sum of an expression whose elements are the array's: two negations leave a NaN as it was.</summary>
        /// <param name="x">The array.</param>
        /// <param name="axis">The axis; null for every element.</param>
        /// <returns>The sum, streamed.</returns>
        private static NDArray Streamed(NDArray x, int? axis = null) => np.evaluate(axis is { } a ? NDExpr.Sum(-(-(NDExpr)x), a) : NDExpr.Sum(-(-(NDExpr)x)));

        /// <summary>Rows printed by NumPy 2.5.4, the same for the three dtypes and the strides 1, 2 and 3; the model gives them too.</summary>
        /// <param name="n">The length.</param>
        /// <param name="at">The elements that are NaNs.</param>
        /// <param name="kept">The one whose NaN the sum is.</param>
        /// <exception cref="Exception">The assertion framework's failure exception for another one.</exception>
        [NDScoped]
        [DataTestMethod]
        [DataRow(2, "0 1", 0)]
        [DataRow(7, "2 6", 2)]
        [DataRow(8, "0 7", 7)]
        [DataRow(8, "3 4", 4)]
        [DataRow(9, "0 8", 0)]
        [DataRow(9, "5 8", 5)]
        [DataRow(16, "2 10", 2)]
        [DataRow(16, "1 14", 14)]
        [DataRow(20, "3 11 17", 3)]
        [DataRow(23, "6 16 22", 6)]
        [DataRow(64, "1 30 40 49 50", 30)]
        [DataRow(128, "6 34 48 52 72", 6)]
        [DataRow(129, "18 24 83 96 125", 125)]
        [DataRow(130, "22 102 109 114 122", 102)]
        [DataRow(200, "12 130 131 133 191", 191)]
        [DataRow(257, "16 47 95 174 222", 222)]
        [DataRow(300, "91 161 260 263 265", 263)]
        [DataRow(1000, "1 37 334 436 502", 502)]
        public void NumPysRows_AreKept(int n, string at, int kept)
        {
            var nan = new bool[n];
            foreach (var i in at.Split(' ').Select(int.Parse))
                nan[i] = true;
            Kept(nan, 0, n).Should().Be(kept, "the model");
            using var scope = new AssertionScope();
            foreach (var dtype in Dtypes)
                foreach (int step in new[] { 1, 2, 3, -1 })
                {
                    var x = Laid(dtype, nan, step);
                    Bits(np.sum(x)).Should().Be(NaN(dtype, kept), "np.sum of {0}, step {1}", dtype, step);
                    Bits(Streamed(x)).Should().Be(NaN(dtype, kept), "the sum of an expression over {0}, step {1}", dtype, step);
                }
        }

        /// <summary>Every length around a change of form, at the strides with loads of their own, with few NaNs, many, and nothing else.</summary>
        /// <exception cref="Exception">The assertion framework's failure exception for another NaN than the model's.</exception>
        [NDScoped]
        [TestMethod]
        public void EveryLengthAndStride_KeepsNumPysNaN()
        {
            var rng = new System.Random(11);
            using var scope = new AssertionScope();
            foreach (int n in Lengths)
                foreach (double share in new[] { 2.5 / n, 0.3, 1 })
                {
                    var nan = Enumerable.Range(0, n).Select(_ => rng.NextDouble() < share).ToArray();
                    int kept = Kept(nan, 0, n);
                    foreach (var dtype in Dtypes)
                        foreach (int step in new[] { 1, 2, 3, -1, -2 })
                        {
                            var x = Laid(dtype, nan, step);
                            string what = $"{n} {dtype}, step {step}, {nan.Count(v => v)} NaNs";
                            if (kept < 0)
                            {
                                Convert.ToDouble(np.sum(x).astype(np.float64).GetDouble()).Should().Be(n, "{0}", what);
                                continue;
                            }

                            Bits(np.sum(x)).Should().Be(NaN(dtype, kept), "np.sum: {0}", what);
                            Bits(Streamed(x)).Should().Be(NaN(dtype, kept), "streamed: {0}", what);
                            // The mean divides the sum: x / n keeps x's NaN.
                            if (dtype != NPTypeCode.Half)
                                Bits(np.mean(x)).Should().Be(NaN(dtype, kept), "np.mean: {0}", what);
                        }
                }
        }

        /// <summary>Rows of a view added into one total, as NumPy 2.5.4 printed them, the same for the three dtypes. It copies short rows into its
        ///     buffer and adds them as one run; long rows are runs of their own, and the later one's NaN stays.</summary>
        /// <param name="rows">The rows.</param>
        /// <param name="columns">Their length; the rows of the array behind the view are longer, or they would be one run anyway.</param>
        /// <param name="at">The elements that are NaNs, counted row by row.</param>
        /// <param name="kept">The one whose NaN the total is.</param>
        /// <exception cref="Exception">The assertion framework's failure exception for another one.</exception>
        [NDScoped]
        [DataTestMethod]
        [DataRow(2, 3, "1 2 4 5", 1)]
        [DataRow(2, 3, "1 3 4 5", 1)]
        [DataRow(4, 3, "3 6 7 8", 7)]
        [DataRow(4, 3, "0 8 9 10", 0)]
        [DataRow(5, 7, "18 26 27 34", 27)]
        [DataRow(5, 7, "6 18 26 28", 6)]
        [DataRow(3, 8, "2 4 16 17", 4)]
        [DataRow(3, 8, "1 3 12 15", 15)]
        [DataRow(4, 31, "17 26 54 116", 54)]
        [DataRow(4, 31, "38 51 52 100", 38)]
        [DataRow(2, 130, "139 146 172 252", 252)]
        [DataRow(2, 130, "93 106 203 229", 229)]
        [DataRow(3, 130, "25 149 201 337", 337)]
        [DataRow(3, 130, "23 120 278 346", 346)]
        [DataRow(3, 300, "4 392 432 489", 489)]
        [DataRow(3, 300, "440 717 783 875", 875)]
        [DataRow(2, 5000, "918 4616 8411 9396", 9396)]
        [DataRow(2, 5000, "1393 2011 4183 4516", 4516)]
        public void TotalsOfRows_KeepNumPysNaN(int rows, int columns, string at, int kept)
        {
            var nan = new bool[rows * columns];
            foreach (var i in at.Split(' ').Select(int.Parse))
                nan[i] = true;
            using var scope = new AssertionScope();
            foreach (var dtype in Dtypes)
            {
                var x = np.zeros(new Shape(rows, columns + 2), dtype)[$":, :{columns}"];
                np.copyto(x, Laid(dtype, nan, 1).reshape(rows, columns));
                Bits(np.sum(x)).Should().Be(NaN(dtype, kept), "np.sum of {0}", dtype);
                Bits(Streamed(x)).Should().Be(NaN(dtype, kept), "the sum of an expression over {0}", dtype);
            }
        }

        /// <summary>A sum per row, whatever the rows' stride is: each row is a run.</summary>
        /// <exception cref="Exception">The assertion framework's failure exception for another NaN than the model's.</exception>
        [NDScoped]
        [TestMethod]
        public void SumsOfRows_KeepNumPysNaN()
        {
            var rng = new System.Random(12);
            using var scope = new AssertionScope();
            foreach (var (rows, columns) in new[] { (2, 3), (5, 7), (3, 8), (4, 31), (2, 130), (3, 300) })
                foreach (double share in new[] { 1.5 / columns, 0.4 })
                {
                    var nan = Enumerable.Range(0, rows * columns).Select(_ => rng.NextDouble() < share).ToArray();
                    foreach (var dtype in Dtypes)
                        foreach (int step in new[] { 1, 2, -1 })
                        {
                            var x = np.zeros(new Shape(rows, columns * System.Math.Abs(step)), dtype)[$":, ::{step}"];
                            np.copyto(x, Laid(dtype, nan, 1).reshape(rows, columns));
                            NDArray sums = np.sum(x, 1), streamed = Streamed(x, 1);
                            for (int r = 0; r < rows; r++)
                                if (Kept(nan, r * columns, columns) is >= 0 and var kept)
                                {
                                    Bits(sums, r).Should().Be(NaN(dtype, kept), "row {0} of ({1}, {2}) {3}, step {4}", r, rows, columns, dtype, step);
                                    Bits(streamed, r).Should().Be(NaN(dtype, kept), "row {0} of ({1}, {2}) {3}, step {4}, streamed", r, rows, columns, dtype, step);
                                }
                        }
                }
        }
    }
}
