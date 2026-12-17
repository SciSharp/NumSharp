using System;
using System.Linq;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Manipulation
{
    [TestClass]
    public class UniqueShortAndDecimalTests
    {
        // np.unique_inverse(np.arange(n, dtype="f8")[::-1]). The offset stride-two
        // view ends on the owner's last element. Check the insertion cutover on both sides.
        [TestMethod]
        public void ShortDoubleInverse_PreservesThePermutationAndInput()
        {
            foreach (int n in new[] { 1, 2, 8, 31, 32, 33, 65, 119, 120, 121 })
            {
                var data = Enumerable.Repeat(double.NaN, 2 * n).ToArray();
                for (int i = 0; i < n; i++) data[2 * i + 1] = n - 1 - i;
                using var storage = np.array(data);
                using var stride = storage["1::2"];
                using var dense = stride.copy();
                foreach (var a in new[] { stride, dense })
                {
                    var (values, inverse) = np.unique_inverse(a);
                    using (values)
                    using (inverse)
                    {
                        Assert.IsTrue(values.flags.owndata && values.Shape.IsWriteable);
                        CollectionAssert.AreEqual(a.shape, inverse.shape);
                        for (int i = 0; i < n; i++)
                        {
                            Assert.AreEqual((double)i, values.GetDouble(i));
                            Assert.AreEqual((long)n - 1 - i, inverse.GetInt64(i));
                        }
                        values.SetDouble(-1, 0);
                        Assert.AreEqual((double)n - 1, a.GetDouble(0));
                    }
                }
            }
        }

        [TestMethod]
        public void ShortDoubleStableOrder_RetainsNegativeZeroAndFirstNaNBits()
        {
            // NumPy 2.5.4 unique(tile(a, copies), True, True, True), including a signaling NaN.
            const ulong first = 0x7ff0000000000001;
            const ulong second = 0xfff8000000001234;
            using var row = np.array(new[] { -0.0, 0.0, double.PositiveInfinity, double.NegativeInfinity,
                BitConverter.UInt64BitsToDouble(first), 1.0, -1.0, BitConverter.UInt64BitsToDouble(second) });
            foreach (int copies in new[] { 4, 15, 16 })
            {
                using var a = np.broadcast_to(row, new Shape(copies, 8));
                var (values, indices, inverse, counts) = np.unique(a, true, true, true);
                using (values)
                using (indices)
                using (inverse)
                using (counts)
                {
                    Assert.AreEqual(0x8000000000000000UL, BitConverter.DoubleToUInt64Bits(values.GetDouble(2)));
                    Assert.AreEqual(first, BitConverter.DoubleToUInt64Bits(values.GetDouble(5)));
                    CollectionAssert.AreEqual(new long[] { 3, 6, 0, 5, 2, 4 }, indices.ToArray<long>());
                    CollectionAssert.AreEqual(new long[] { copies, copies, 2 * copies, copies, copies, 2 * copies }, counts.ToArray<long>());
                    long[] tile = { 2, 2, 4, 0, 5, 3, 1, 5 };
                    CollectionAssert.AreEqual(a.shape, inverse.shape);
                    CollectionAssert.AreEqual(Enumerable.Repeat(tile, copies).SelectMany(x => x).ToArray(), inverse.ToArray<long>());
                }
                var all = np.unique_all(a);
                using (all.values)
                using (all.indices)
                using (all.inverse_indices)
                using (all.counts)
                {
                    Assert.AreEqual(5L + 2 * copies, all.values.size);
                    for (int i = 0; i < 2 * copies; i++)
                    {
                        Assert.AreEqual(i % 2 == 0 ? first : second, BitConverter.DoubleToUInt64Bits(all.values.GetDouble(i + 5)));
                        Assert.AreEqual(8L * (i / 2) + (i % 2 == 0 ? 4 : 7), all.indices.GetInt64(i + 5));
                    }
                }
            }
        }

        [TestMethod]
        public void DecimalKeys_ExpandBothRadixBuffersWithoutLosingScale()
        {
            // np.unique_all([Decimal(i * step).scaleb(-2) for i in np.arange(n)*73 % n]).
            // Two key bytes vary at 4096. At 4097 the step makes a third byte vary.
            foreach (int n in new[] { 4095, 4096, 4097 })
            {
                int step = n == 4097 ? 257 : 1;
                var expected = Enumerable.Range(0, n).Select(i => new decimal(i * step, 0, 0, false, 2)).ToArray();
                var input = Enumerable.Range(0, n).Select(i => expected[i * 73 % n]).ToArray();
                using var a = np.array(input);
                var before = a.tobytes();
                using var bare = np.unique_values(a);
                var (values, indices, inverse, counts) = np.unique_all(a);
                using (values)
                using (indices)
                using (inverse)
                using (counts)
                {
                    Assert.AreEqual((long)n, values.size);
                    CollectionAssert.AreEqual(values.tobytes(), bare.tobytes());
                    for (int i = 0; i < n; i++)
                    {
                        int rank = i * 73 % n;
                        Assert.AreEqual((long)i, indices.GetInt64(rank));
                        Assert.AreEqual((long)rank, inverse.GetInt64(i));
                        Assert.AreEqual(1L, counts.GetInt64(i));
                        decimal value = values.GetAtIndex<decimal>(i);
                        Assert.AreEqual(expected[i], value);
                        Assert.AreEqual((byte)2, value.Scale);
                    }
                }
                CollectionAssert.AreEqual(before, a.tobytes());
            }
        }

        [TestMethod]
        public void DecimalOrderedRuns_KeepIdentityOrderBeforeCompaction()
        {
            // np.unique_all(np.repeat([Decimal(i).scaleb(-2) for i in range(-1024, 1024)], 2))
            var expected = Enumerable.Range(-1024, 2048).Select(i => i * 0.01m).ToArray();
            using var a = np.array(expected.SelectMany(x => new[] { x, x }).ToArray());
            var (values, indices, inverse, counts) = np.unique_all(a);
            using (values)
            using (indices)
            using (inverse)
            using (counts)
            {
                CollectionAssert.AreEqual(expected, values.ToArray<decimal>());
                CollectionAssert.AreEqual(Enumerable.Range(0, 2048).Select(i => 2L * i).ToArray(), indices.ToArray<long>());
                CollectionAssert.AreEqual(Enumerable.Range(0, 4096).Select(i => i / 2L).ToArray(), inverse.ToArray<long>());
                CollectionAssert.AreEqual(Enumerable.Repeat(2L, 2048).ToArray(), counts.ToArray<long>());
            }
        }

        [TestMethod]
        public void DecimalLastElementCanRejectTheWholeLine()
        {
            // np.unique_all(array([Decimal(i%3 + 1) for i in range(4096)] + [last], dtype=object))
            foreach (decimal last in new[] { new decimal(0, 0, 0, true, 0), 0.0000000000000000000000000001m,
                2.000m, 9223372036854775808m, 1208925819614629174706176m, decimal.MaxValue, decimal.MinValue })
            {
                var data = Enumerable.Range(0, 4096).Select(i => (decimal)(i % 3 + 1)).Append(last).ToArray();
                using var a = np.array(data);
                using var bare = np.unique(a).values;
                var (values, indices, inverse, counts) = np.unique_all(a);
                using (values)
                using (indices)
                using (inverse)
                using (counts)
                {
                    decimal[] want = last == 2 ? new[] { 1m, 2m, 3m }
                        : last < 1 ? new[] { last, 1m, 2m, 3m } : new[] { 1m, 2m, 3m, last };
                    CollectionAssert.AreEqual(want, values.ToArray<decimal>());
                    CollectionAssert.AreEqual(want, bare.ToArray<decimal>());
                    CollectionAssert.AreEqual(last == 2 ? new long[] { 0, 1, 2 } : last < 1
                        ? new long[] { 4096, 0, 1, 2 } : new long[] { 0, 1, 2, 4096 }, indices.ToArray<long>());
                    CollectionAssert.AreEqual(last == 2 ? new long[] { 1366, 1366, 1365 } : last < 1
                        ? new long[] { 1, 1366, 1365, 1365 } : new long[] { 1366, 1365, 1365, 1 }, counts.ToArray<long>());
                    Assert.AreEqual(last == 2 ? 1L : last < 1 ? 0L : 3L, inverse.GetInt64(4096));
                    if (last == 0m) CollectionAssert.AreEqual(decimal.GetBits(last), decimal.GetBits(values.GetAtIndex<decimal>(0)));
                }
            }
        }
    }
}
