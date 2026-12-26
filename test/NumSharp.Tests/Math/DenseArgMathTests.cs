using System;
using System.Linq;
using System.Numerics;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Math
{
    [TestClass]
    public class DenseArgMathTests
    {
        [TestMethod]
        public void ArgBlockEdgesAndOffsetViews()
        {
            foreach (int n in new[] { 511, 512, 513, 1024, 4095, 4096, 4097, 4129, 8193, 16383, 16384, 16385 })
            {
                var values = new int[n + 1];
                values[0] = int.MaxValue; // outside the input
                int hi = n / 2, lo = hi - 1;
                values[hi + 1] = values[n] = 37;
                values[lo + 1] = values[n - 1] = -37;
                Check(np.array(values), hi, lo);
                Check(np.array(values.Select(v => unchecked((sbyte)v)).ToArray()), hi, lo);
                Check(np.array(values.Select(v => (long)v).ToArray()), hi, lo);
                Check(np.array(values.Select(v => (float)v).ToArray()), hi, lo);
                Check(np.array(values.Select(v => (double)v).ToArray()), hi, lo);
            }

            static void Check(NDArray data, long max, long min)
            {
                using var owner = data;
                using var input = data["1:"];
                Assert.AreEqual(max, np.argmax(input));
                Assert.AreEqual(min, np.argmin(input));
            }
        }

        [TestMethod]
        public void FirstNaNOrFirstZeroWinsAcrossBlocks()
        {
            const int n = 16421;
            foreach (int at in new[] { 0, 1, 7, 8, 15, 31, 32, 4095, 4096, 4097, 16384, n - 1 })
            {
                var values = new double[n];
                values[0] = double.PositiveInfinity;
                values[1] = double.NegativeInfinity;
                values[at] = values[n - 1] = double.NaN;
                using var doubles = np.array(values);
                using var singles = np.array(values.Select(v => (float)v).ToArray());
                using var complex = np.array(values.Select(v => new Complex(-1, v)).ToArray());
                foreach (var a in new NDArray[] { doubles, singles, complex })
                {
                    Assert.AreEqual((long)at, np.argmax(a));
                    Assert.AreEqual((long)at, np.argmin(a));
                }
            }
            var zeros = new double[n];
            zeros[0] = -0.0;
            using var mixed = np.array(zeros);
            Assert.AreEqual(0L, np.argmax(mixed));
            Assert.AreEqual(0L, np.argmin(mixed));
        }

        [TestMethod]
        public void ComplexLexicographicOrderAndImaginaryNaN()
        {
            var values = Enumerable.Repeat(new Complex(0, 1), 3 * 1025).ToArray();
            values[33] = values[1024] = new Complex(1, 3);
            values[34] = new Complex(1, -500);
            values[37] = new Complex(-1, 0);
            values[1025 + 513] = new Complex(-2, double.NaN);
            values[1025 + 514] = new Complex(double.NaN, 0);
            values[2050 + 93] = new Complex(0, 9);
            values[2050 + 94] = new Complex(0, -9);
            using var data = np.array(values);
            using var a = data.reshape(3, 1025);
            using var hi = np.argmax(a, axis: -1);
            using var lo = np.argmin(a, axis: -1);
            CollectionAssert.AreEqual(new long[] { 33, 513, 93 }, hi.ToArray<long>());
            CollectionAssert.AreEqual(new long[] { 37, 513, 94 }, lo.ToArray<long>());
            Assert.AreEqual(1538L, np.argmax(data));
            Assert.AreEqual(1538L, np.argmin(data));
        }

        [TestMethod]
        public void DecimalUniformAndMixedRepresentations()
        {
            foreach (bool negative in new[] { false, true })
            {
                var values = Enumerable.Range(0, 2051)
                    .Select(i => new decimal(i % 811, 3, 4, negative, 7)).ToArray();
                values[1024] = new decimal(-1, 3, 4, negative, 7);
                Check(values);
                values[^1] = new decimal(1, 0, 0, !negative, 0);
                Check(values);
                values[^1] = new decimal(0, 3, 4, negative, 1);
                Check(values);
            }
            var ties = Enumerable.Repeat(1.000m, 8193).ToArray();
            ties[^1] = 1m;
            Check(ties);

            static void Check(decimal[] values)
            {
                using var source = np.array(values);
                using var matrix = source.reshape(1, -1);
                using var hi = np.argmax(matrix, 1);
                using var lo = np.argmin(matrix, 1);
                long max = Array.IndexOf(values, values.Max()), min = Array.IndexOf(values, values.Min());
                Assert.AreEqual(max, np.argmax(source));
                Assert.AreEqual(min, np.argmin(source));
                Assert.AreEqual(max, hi.ToArray<long>()[0]);
                Assert.AreEqual(min, lo.ToArray<long>()[0]);
            }
        }

        [TestMethod]
        public void EqualRunsPreserveBitsAndResumeTheOrdinaryLoop()
        {
            // Compare the run path with the short dense path on the same bytes. End
            // with a singleton followed by a nonuniform suffix. The slice has an offset.
            var raw = Enumerable.Range(0, 129).Select(i => i / 97.0).ToArray();
            raw[0] = -0.0;
            raw[1] = 0.0;
            raw[2] = BitConverter.Int64BitsToDouble(0x7ff8000000001234L);
            raw[3] = BitConverter.Int64BitsToDouble(unchecked((long)0xfff8000000005678UL));
            Check(raw);
            Check(raw.Select(x => (float)x).ToArray());
            Check(raw.Select(x => new Complex(x, -0.125)).ToArray());
            Check(Enumerable.Range(0, 129).Select(i => i / 101m).ToArray());

            static void Check<T>(T[] input) where T : unmanaged
            {
                var indices = Enumerable.Range(0, input.Length).SelectMany(i =>
                    Enumerable.Repeat(i, i < 100 ? 49 : 1)).ToArray();
                using var owner = np.array(new T[] { default }.Concat(indices.Select(i => input[i])).ToArray());
                using var x = owner["1:"];
                using var small = np.array(input);
                foreach (bool sin in new[] { false, true })
                {
                    using var result = sin ? np.sin(x) : np.exp(x);
                    using var reference = sin ? np.sin(small) : np.exp(small);
                    byte[] actual = result.tobytes(), expected = reference.tobytes();
                    int width = expected.Length / input.Length;
                    Assert.AreEqual(indices.Length * width, actual.Length);
                    for (int i = 0; i < actual.Length; i++)
                        if (actual[i] != expected[indices[i / width] * width + i % width])
                            Assert.Fail($"{typeof(T)} sin={sin}, byte {i}");
                }
            }
        }

        [TestMethod]
        public void WideIntegerMissAndDtypeOverride()
        {
            var values = Enumerable.Repeat(1023UL, 524289).ToArray();
            values[^1] = ulong.MaxValue;
            using var x = np.array(values);
            using var e = np.exp(x);
            using var s = np.sin(x);
            Assert.AreEqual(double.PositiveInfinity, e.GetAtIndex<double>(values.Length - 1));
            Assert.AreEqual(System.Math.Sin((double)ulong.MaxValue), s.GetAtIndex<double>(values.Length - 1));
            Assert.AreEqual(System.Math.Sin(1023.0), s.GetAtIndex<double>(values.Length - 2));
            using var bytes = np.array(Enumerable.Repeat((byte)3, 8192).ToArray());
            using var promoted = np.sin(bytes, dtype: np.float64);
            Assert.AreEqual(NPTypeCode.Double, promoted.typecode);
            Assert.AreEqual(System.Math.Sin(3), promoted.GetAtIndex<double>(8191));
        }
    }
}
