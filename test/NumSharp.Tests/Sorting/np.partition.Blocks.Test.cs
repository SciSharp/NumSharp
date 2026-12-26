using System;
using System.Linq;
using System.Numerics;
using System.Runtime.InteropServices;

namespace NumSharp.Tests.Sorting
{
    [TestClass]
    public class PartitionBlockTests
    {
        // NumPy's single-kth contract. Construct the complete independent sorted
        // line before shuffling it. Positions between anchors can vary by CPU.
        private static void Check<T>(T[] sorted, int k, bool strided = false) where T : unmanaged
        {
            int n = sorted.Length;
            int step = n % 37 == 0 ? 41 : 37;
            var input = Enumerable.Range(0, n).Select(i => sorted[(i * step) % n]).ToArray();
            var storage = new T[strided ? 2 * n : n + 1];
            Array.Fill(storage, sorted[n / 3]);
            for (int i = 0; i < n; i++) storage[strided ? 2 * (n - i) - 1 : i + 1] = input[i];
            using var owner = np.array((T[])storage.Clone());
            using var a = owner[strided ? "::-2" : "1:"];
            using var p = np.partition(a, k - n);
            using var j = np.argpartition(a, k);
            using var idx = a.argpartition(k - n);
            long[] ids = j.ToArray<long>();
            CollectionAssert.AreEqual(ids, idx.ToArray<long>());
            AssertBytes(storage, owner);

            bool[] seen = new bool[n];
            var expected = new T[n];
            for (int i = 0; i < n; i++)
            {
                long id = ids[i];
                Assert.IsTrue((ulong)id < (ulong)n && !seen[id]);
                seen[id] = true;
                int pos = (int)(id * step % n);
                expected[i] = sorted[pos];
                if (!expected[i].Equals(sorted[k]))
                    Assert.IsTrue(i < k && pos < k || i > k && pos > k, $"{typeof(T).Name} n={n}, k={k}, i={i}");
                storage[strided ? 2 * (n - i) - 1 : i + 1] = expected[i];
            }
            AssertBytes(expected, p);
            a.partition(k);
            AssertBytes(storage, owner);
        }

        private static void AssertBytes<T>(T[] expected, NDArray actual) where T : unmanaged
            => Assert.IsTrue(MemoryMarshal.AsBytes(expected.AsSpan()).SequenceEqual(actual.tobytes()), typeof(T).Name);

        [TestMethod]
        public void OffsetAtBufferEndAndReversedStride_AllDtypes()
        {
            var r = Enumerable.Range(0, 1025);
            foreach (bool step in new[] { false, true })
            {
                Check(r.Select(i => i >= 514).ToArray(), 512, step);
                Check(r.Select(i => (sbyte)(i / 5 - 100)).ToArray(), 512, step);
                Check(r.Select(i => (byte)(i / 5)).ToArray(), 512, step);
                Check(r.Select(i => (short)(short.MinValue + i)).ToArray(), 512, step);
                Check(r.Select(i => (ushort)(65535 - 1024 + i)).ToArray(), 512, step);
                Check(r.Select(i => (char)(65535 - 1024 + i)).ToArray(), 512, step);
                Check(r.Select(i => int.MinValue + i).ToArray(), 512, step);
                Check(r.Select(i => uint.MaxValue - 1024 + (uint)i).ToArray(), 512, step);
                Check(r.Select(i => long.MinValue + i).ToArray(), 512, step);
                Check(r.Select(i => ulong.MaxValue - 1024 + (ulong)i).ToArray(), 512, step);
                Check(r.Select(i => (Half)((i - 512) / 8.0)).ToArray(), 512, step);
                Check(r.Select(i => (i - 512) / 8f).ToArray(), 512, step);
                Check(r.Select(i => (i - 512) / 8d).ToArray(), 512, step);
                Check(r.Select(i => (i - 512) / 1000m).ToArray(), 512, step);
                Check(r.Select(i => new Complex(i / 11, i % 11 - 5)).ToArray(), 512, step);
            }
        }

        [TestMethod]
        public void VectorTailsAndBlockCrossings()
        {
            foreach (int n in new[] { 255, 256, 257, 258, 259, 260, 261, 383, 384, 385, 511, 512, 513 })
            {
                var r = Enumerable.Range(0, n);
                Check(r.Select(i => (byte)(i / 3)).ToArray(), n / 2);
                Check(r.Select(i => (Half)((i - 204) / 4d)).ToArray(), n / 2);
                Check(r.Select(i => (i - n / 2) * 1e200).ToArray(), n / 2);
                Check(r.Select(i => new Complex(i / 3, i % 3)).ToArray(), n / 2);
            }
        }

        [TestMethod]
        public void NaNTailsSignedZerosAndComplexComponents()
        {
            // NumPy puts finite complex numbers first, then imaginary NaNs,
            // real NaNs, and finally (NaN,NaN). Include payloads of both signs.
            double nan = BitConverter.UInt64BitsToDouble(0x7ff8000000000013);
            double[] values = { double.NegativeInfinity, -1, -0d, 0, 1, double.PositiveInfinity, nan, -nan };
            Complex[] complex = { new(-1, -2), new(-1, 0), new(2, 0), new(-1, nan),
                                  new(1, nan), new(nan, -1), new(nan, 3), new(nan, nan) };
            var r = Enumerable.Range(0, 1025);
            foreach (int k in new[] { 512, 903 })
            {
                Check(r.Select(i => values[i * 8 / 1025]).ToArray(), k);
                Check(r.Select(i => (float)values[i * 8 / 1025]).ToArray(), k, true);
                Check(r.Select(i => (Half)values[i * 8 / 1025]).ToArray(), k);
                Check(r.Select(i => complex[i * 8 / 1025]).ToArray(), k, true);
            }
            using var a = np.array(values);
            using var ids = a.argpartition(Array.Empty<int>());
            CollectionAssert.AreEqual(Enumerable.Range(0, values.Length).Select(i => (long)i).ToArray(), ids.ToArray<long>());
        }

        [TestMethod]
        public void DecimalKeysPreserveRepresentationsAndFallbackAtTheLastInput()
        {
            decimal[] values = { -4294967295m, -1.00m, -1m, new decimal(0, 0, 0, true, 9), 0m,
                                 0.000000001m, 1.0m, 1.00m, 4294967295m };
            var sorted = Enumerable.Range(0, 1025).Select(i => values[i * values.Length / 1025]).ToArray();
            foreach (bool step in new[] { false, true })
            {
                Check(sorted, 512, step);
                // The last shuffled element is sorted[n-37]. Only it needs
                // a coefficient wider than 32 bits, or a scale above nine.
                var wide = (decimal[])sorted.Clone();
                wide[^37] = 4294967295.0m;
                Check(wide, 512, step);
                Array.Fill(wide, 0m);
                wide[^37] = 0.0000000000m;
                Check(wide, 512, step);
            }
        }

        [TestMethod]
        public void DecimalMultipleAnchorsKeepScaleAndSignAcrossColumnSwaps()
        {
            // Two columns, one with mixed scale keys and one requiring the
            // comparison fallback on its last element. Zero and one have ties.
            decimal[] values = { -4294967295m, -1.0m, new decimal(0, 0, 0, true, 9),
                                 0m, 0.000000001m, 1.00m, 1m, 4294967295m };
            const int n = 1025;
            int[] ks = { 768, 257, 512, 257 };
            var input = Enumerable.Range(0, n * 2).Select(i => values[(i * 37 % 1031) % values.Length]).ToArray();
            input[^1] = decimal.MinValue;
            using var flat = np.array((decimal[])input.Clone());
            using var a = flat.reshape(n, 2);
            using var p = np.partition(a, ks, axis: 0);
            using var j = a.argpartition(ks, axis: 0);
            var ids = j.ToArray<long>();
            var expected = new decimal[input.Length];
            for (int col = 0; col < 2; col++)
            {
                var sorted = Enumerable.Range(0, n).Select(i => input[i * 2 + col]).OrderBy(v => v).ToArray();
                bool[] seen = new bool[n];
                for (int i = 0; i < n; i++)
                {
                    long id = ids[2 * i + col];
                    Assert.IsTrue((ulong)id < n && !seen[id]);
                    seen[id] = true;
                    decimal v = expected[2 * i + col] = input[2 * id + col];
                    foreach (int k in ks)
                        Assert.IsTrue(i < k ? v <= sorted[k] : i > k ? v >= sorted[k] : v == sorted[k]);
                }
            }
            AssertBytes(input, a);
            AssertBytes(expected, p);
            a.partition(ks, axis: 0);
            AssertBytes(expected, a);
        }
    }
}
