using System;
using System.Linq;
using System.Numerics;
using System.Runtime.InteropServices;

namespace NumSharp.Tests.Sorting
{
    /// <summary>Value sort regressions. The ordering and tie groups were probed with NumPy 2.5.4.</summary>
    [TestClass]
    public class SortValueKernelTests
    {
        // Sort an independently constructed permutation. For 1025 items 37 is coprime to the length.
        private static void CheckLine<T>(T[] ordered) where T : unmanaged
        {
            var input = Enumerable.Range(0, ordered.Length).Select(i => ordered[(i * 37) % ordered.Length]).ToArray();
            using var a = np.array(input);
            using var result = np.sort(a);
            using var descending = np.sort(a, descending: true);
            AssertBytes(ordered, result);
            AssertBytes(Enumerable.Reverse(ordered).ToArray(), descending);
            AssertBytes(input, a);
            a.sort(kind: "mergesort");
            AssertBytes(ordered, a);
        }

        private static void AssertBytes<T>(T[] expected, NDArray actual) where T : unmanaged
        {
            var bytes = MemoryMarshal.AsBytes(expected.AsSpan());
            Assert.IsTrue(bytes.SequenceEqual(actual.tobytes()), $"Wrong sorted {typeof(T).Name} bits, n={expected.Length}");
        }

        [TestMethod]
        public void NumericLines_SortedCopyDescendingAndStableInPlace()
        {
            var i = Enumerable.Range(0, 1025).ToArray();
            CheckLine(i.Select(j => j >= 600).ToArray());
            CheckLine(i.Select(j => (byte)(j / 5)).ToArray());
            CheckLine(i.Select(j => (sbyte)(j / 5 - 100)).ToArray());
            CheckLine(i.Select(j => (short)(short.MinValue + j / 5)).ToArray());
            CheckLine(i.Select(j => (ushort)(ushort.MaxValue - 205 + j / 5)).ToArray());
            CheckLine(i.Select(j => (char)(65000 + j / 5)).ToArray());
            CheckLine(i.Select(j => j / 5 - 100).ToArray());
            CheckLine(i.Select(j => uint.MaxValue - 205 + (uint)j / 5).ToArray());
            CheckLine(i.Select(j => long.MinValue + j / 5).ToArray());
            CheckLine(i.Select(j => ulong.MaxValue - 205 + (ulong)j / 5).ToArray());
            CheckLine(i.Select(j => (Half)((j - 512) / 8.0)).ToArray());
            CheckLine(i.Select(j => (j - 512) / 8f).ToArray());
            CheckLine(i.Select(j => (j - 512) / 8d).ToArray());
            CheckLine(i.Select(j => (j - 512) / 1000m).ToArray());
            CheckLine(i.Select(j => new Complex(j / 17, j % 17 - 8)).ToArray());
        }

        [TestMethod]
        public void WideKeys_ResolveRunsOfTwoAndLongRunsWithoutTruncating()
        {
            // Runs with the same upper word, including repeated keys, a two-item run
            // and a trailing run larger than the insertion limit.
            var keys = Enumerable.Range(0, 1025).Select(i =>
                ((ulong)(i < 700 ? i / 2 : 350) << 32) | (uint)(3 * i)).ToArray();
            CheckLine(keys);
            CheckLine(keys.Select(k => BitConverter.UInt64BitsToDouble(k | 0x3FF0000000000000UL)).ToArray());
            CheckLine(Enumerable.Range(0, 1025).Select(i => i == 0 ? long.MinValue : i == 1024 ? long.MaxValue : (long)i - 512).ToArray());
        }

        [TestMethod]
        public void OffsetsAndNegativeStrides_OnlyWriteTheSelectedElements()
        {
            // A stepped 16-bit line has the stride of a dense 32-bit line.
            // The alternate lanes belong to the caller.
            foreach (int n in new[] { 15, 16, 17, 79, 80, 81, 120, 127, 128, 255, 256, 257, 511, 512, 513, 1025 })
            {
                var values = Enumerable.Range(0, 2 * n).Select(i => (ushort)((i * 353) % 65521)).ToArray();
                var expected = (ushort[])values.Clone();
                var selected = values.Where((_, i) => i % 2 != 0).OrderBy(v => v).ToArray();
                for (int j = 0; j < n; j++) expected[2 * j + 1] = selected[j];
                using var owner = np.array(values);
                using var stepped = owner["1::2"];
                stepped.sort();
                AssertBytes(expected, owner);
                using var reverse = owner["::-2"];
                reverse.sort();
                for (int j = 0; j < n; j++) expected[2 * j + 1] = selected[n - 1 - j];
                AssertBytes(expected, owner);
            }
        }

        [TestMethod]
        public void MixedLines_RebindDestinationAcrossCountingAndRadix()
        {
            const int n = 1025;
            var a = Enumerable.Range(0, n * 4).Select(i =>
                i / n % 2 == 0 ? (i * 37) % 101 - 50 : unchecked(i * 1327217885)).ToArray();
            var expected = Enumerable.Range(0, 4).SelectMany(j => a.Skip(n * j).Take(n).OrderBy(x => x)).ToArray();
            using var owner = np.array(a);
            using var rows = owner.reshape(4, n);
            using var transposed = rows.T;
            using var sorted = np.sort(transposed, axis: 0);
            Assert.IsTrue(sorted.Shape.IsFContiguous);
            using var back = sorted.T;
            AssertBytes(expected, back);
            AssertBytes(a, owner);
            using var cube = rows.reshape(2, 2, n);
            cube.sort(axis: -1);
            AssertBytes(expected, owner);
        }

        [TestMethod]
        public void LateRangeMiss_DoesNotWrapOrWriteAPartialHistogram()
        {
            var data = Enumerable.Range(0, 1025).Select(i => ulong.MaxValue - (ulong)(i % 13)).ToArray();
            data[1024] = 0;
            using var a = np.array(data);
            a.sort();
            AssertBytes(data.OrderBy(v => v).ToArray(), a);
        }

        [TestMethod]
        public void Boolean_NoncanonicalBytesAndVectorTail()
        {
            foreach (int n in new[] { 63, 64, 65, 256, 289 })
            {
                byte[] values = Enumerable.Range(0, n).Select(i => (byte)(i % 2)).ToArray();
                values[n - 1] = 255;
                values[17] = 6;
                using var bytes = np.array(values);
                using var a = bytes.view(np.bool_);
                using var sorted = np.sort(a);
                AssertBytes(values.OrderBy(x => x).ToArray(), sorted);
                AssertBytes(values, bytes);
            }
        }

        // NumPy stable groups for [3, -0, nan1, 2, 0, -inf, -1, 0, nan2, inf, 1, 2, -0, -1].
        // Repeating the pattern interleaves equal values with different bit representations.
        private static void StableFloat<T>(T[] pattern) where T : unmanaged
        {
            const int times = 47;
            int[][] groups = [[5], [6, 13], [1, 4, 7, 12], [10], [3, 11], [0], [9], [2, 8]];
            foreach (bool descending in new[] { false, true })
            {
                var order = descending ? groups.Take(7).Reverse().Append(groups[7]) : groups.AsEnumerable();
                var expected = order.SelectMany(group => Enumerable.Range(0, times)
                    .SelectMany(_ => group.Select(j => pattern[j]))).ToArray();
                using var a = np.array(Enumerable.Repeat(pattern, times).SelectMany(v => v).ToArray());
                using var result = np.sort(a, stable: true, descending: descending);
                AssertBytes(expected, result);
            }
        }

        [TestMethod]
        public void StableFloats_KeepZeroSignsAndNaNPayloads()
        {
            StableFloat<Half>([(Half)3, (Half)(-0d), BitConverter.UInt16BitsToHalf(0x7E07), (Half)2, (Half)0, Half.NegativeInfinity,
                (Half)(-1), (Half)0, BitConverter.UInt16BitsToHalf(0xFE03), Half.PositiveInfinity, (Half)1, (Half)2, (Half)(-0d), (Half)(-1)]);
            StableFloat<float>([3, -0f, BitConverter.UInt32BitsToSingle(0x7FC00007), 2, 0, float.NegativeInfinity,
                -1, 0, BitConverter.UInt32BitsToSingle(0xFFC00003), float.PositiveInfinity, 1, 2, -0f, -1]);
            StableFloat<double>([3, -0d, BitConverter.UInt64BitsToDouble(0x7FF8000000000007), 2, 0, double.NegativeInfinity,
                -1, 0, BitConverter.UInt64BitsToDouble(0xFFF8000000000003), double.PositiveInfinity, 1, 2, -0d, -1]);
        }

        [TestMethod]
        public void LargeInt16_AllPatternsFourTimes()
        {
            const int n = 4 * 65536;
            // An odd multiplier permutes the 16-bit domain. NumPy gives four
            // consecutive copies of every representable value in numeric order.
            var raw = new ushort[n];
            var expected = new ushort[n];
            var signed = new short[n];
            var signedExpected = new short[n];
            for (int i = 0; i < n; i++)
            {
                raw[i] = unchecked((ushort)(i * 353));
                signed[i] = unchecked((short)raw[i]);
                expected[i] = (ushort)(i / 4);
                signedExpected[i] = (short)(short.MinValue + i / 4);
            }
            using var a = np.array(raw);
            using var b = np.array(signed);
            using var x = np.sort(a);
            using var y = np.sort(b, stable: true);
            AssertBytes(expected, x);
            AssertBytes(signedExpected, y);
        }

        [TestMethod]
        public void Complex_LongRealTiesSortByImaginaryComponent()
        {
            CheckLine(Enumerable.Range(0, 1025).Select(i => new Complex(i / 513, i % 513 - 256)).ToArray());
        }

        [TestMethod]
        public void StableComplex_AllNanClassesAndZeroTies()
        {
            double nan = BitConverter.UInt64BitsToDouble(0x7FF8000000000007);
            Complex[] pattern = [new(3, 4), new(2, 6), new(3, 2), new(-0d, 2), new(0, 2), new(-1, 2), new(3, -1),
                new(nan, 9), new(7, nan), new(nan, -3), new(nan, nan), new(-2, nan), new(8, 0), new(3, -1)];
            int[][] groups = [[5], [3, 4], [1], [6, 13], [2], [0], [12], [11], [8], [9], [7], [10]];
            var expected = groups.SelectMany(g => Enumerable.Range(0, 41).SelectMany(_ => g.Select(j => pattern[j]))).ToArray();
            using var a = np.array(Enumerable.Repeat(pattern, 41).SelectMany(x => x).ToArray());
            using var result = np.sort(a, kind: "stable");
            AssertBytes(expected, result);
        }

        [TestMethod]
        public void StableDecimal_ExactScalesAndFallback()
        {
            foreach (decimal largest in new[] { 4.3m, decimal.MaxValue })
            {
                decimal[] pattern = [largest, 2.0m, 1.2m, 2.00m, -1m, 0m, -0.0m];
                decimal[] expected = Enumerable.Range(0, 50).SelectMany(_ => pattern).OrderBy(x => x).ToArray();
                using var a = np.array(Enumerable.Range(0, 50).SelectMany(_ => pattern).ToArray());
                using var sorted = np.sort(a, stable: true);
                AssertBytes(expected, sorted);
            }
        }
    }
}
