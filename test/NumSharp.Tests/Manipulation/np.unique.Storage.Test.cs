using System;
using System.Linq;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Manipulation
{
    [TestClass]
    public class UniqueStorageTests
    {
        private static readonly NPTypeCode[] Numeric =
        {
            NPTypeCode.Boolean, NPTypeCode.Byte, NPTypeCode.SByte, NPTypeCode.UInt16, NPTypeCode.Int16,
            NPTypeCode.UInt32, NPTypeCode.Int32, NPTypeCode.UInt64, NPTypeCode.Int64, NPTypeCode.Char,
            NPTypeCode.Half, NPTypeCode.Single, NPTypeCode.Double, NPTypeCode.Decimal, NPTypeCode.Complex
        };

        [TestMethod]
        public void DistinctResultsOwnTheirStorageAcrossDtypes()
        {
            // NumPy 2.5.4 unique_all([3,2,4,0,1][::-1]). The inverse and indices differ.
            foreach (var type in Numeric)
            {
                bool bits = type == NPTypeCode.Boolean;
                using var raw = np.array(bits ? new[] { 0, 1 } : new[] { 3, 2, 4, 0, 1 });
                using var storage = raw.astype(type);
                var before = storage.tobytes();
                using var a = storage["::-1"];
                NDArray[] result = np.unique_all(a);
                try
                {
                    Assert.AreEqual(type, result[0].typecode);
                    foreach (int slot in new[] { 0, 1, 3 })
                        Assert.IsTrue(result[slot].flags.owndata && result[slot].Shape.IsWriteable, type.ToString());
                    using var actual = result[0].astype(NPTypeCode.Int64);
                    CollectionAssert.AreEqual(bits ? new long[] { 0, 1 } : new long[] { 0, 1, 2, 3, 4 }, actual.ToArray<long>());
                    CollectionAssert.AreEqual(bits ? new long[] { 1, 0 } : new long[] { 1, 0, 3, 4, 2 }, result[1].ToArray<long>());
                    CollectionAssert.AreEqual(bits ? new long[] { 1, 0 } : new long[] { 1, 0, 4, 2, 3 }, result[2].ToArray<long>());
                    CollectionAssert.AreEqual(Enumerable.Repeat(1L, (int)a.size).ToArray(), result[3].ToArray<long>());
                    result[1].SetInt64(99, 0);
                    Assert.AreEqual(1L, result[2].GetInt64(0));
                    Assert.AreEqual(1L, result[3].GetInt64(0));
                    CollectionAssert.AreEqual(before, storage.tobytes());
                }
                finally
                {
                    foreach (var output in result) output.Dispose();
                }
            }
        }

        [TestMethod]
        public void FloatRunBoundariesAtBufferEnd()
        {
            // The only duplicate is at a vector boundary or in the tail. The offset slice
            // ends at the last byte of its owner. Also exercise the all-distinct return.
            foreach (var type in new[] { NPTypeCode.Single, NPTypeCode.Double })
            foreach (int n in new[] { 1, 4, 5, 8, 9, 16, 17, 31, 32, 33, 65 })
            foreach (int repeat in new[] { 0, 4, 8, 16, 32, n - 1 })
            {
                if (repeat >= n) continue;
                var input = Enumerable.Range(-1, n + 1).ToArray();
                if (repeat > 0) input[repeat + 1] = input[repeat];
                using var raw = np.array(input);
                using var owner = raw.astype(type);
                using var view = owner["1:"];
                var before = owner.tobytes();
                var (values, counts) = np.unique_counts(view);
                using (values)
                using (counts)
                {
                    Assert.IsTrue(values.flags.owndata && values.Shape.IsWriteable);
                    using var v = values.astype(NPTypeCode.Int32);
                    var expected = Enumerable.Range(0, n).Where(i => repeat == 0 || i != repeat).ToArray();
                    CollectionAssert.AreEqual(expected, v.ToArray<int>());
                    CollectionAssert.AreEqual(expected.Select(i => i == repeat - 1 ? 2L : 1L).ToArray(), counts.ToArray<long>());
                    if (type == NPTypeCode.Single) values.SetSingle(99f, 0);
                    else values.SetDouble(99d, 0);
                    CollectionAssert.AreEqual(before, owner.tobytes());
                }
            }
        }

        [TestMethod]
        public void FloatNaNTailKeepsTheSortPayloadAndCounts()
        {
            // NumPy 2.5.4 x86-simd-sort moves [A, B, C] to [B, C, A], including the signaling NaN.
            uint[] single = { 0x7fc12345, 0xffc12346, 0x7f812347 };
            ulong[] wide = { 0x7ff8000000000005, 0xfff8000000000006, 0x7ff0000000000007 };
            using var f = np.array(single.Select(BitConverter.UInt32BitsToSingle).ToArray());
            using var d = np.array(wide.Select(BitConverter.UInt64BitsToDouble).ToArray());
            foreach (var a in new[] { f, d })
            foreach (bool collapse in new[] { true, false })
            {
                var (values, counts) = np.unique(a, return_counts: true, equal_nan: collapse);
                using (values)
                using (counts)
                {
                    CollectionAssert.AreEqual(collapse ? new long[] { 3 } : new long[] { 1, 1, 1 }, counts.ToArray<long>());
                    int[] order = collapse ? new[] { 1 } : new[] { 1, 2, 0 };
                    if (a.typecode == NPTypeCode.Single)
                        CollectionAssert.AreEqual(order.Select(i => single[i]).ToArray(),
                            values.ToArray<float>().Select(BitConverter.SingleToUInt32Bits).ToArray());
                    else
                        CollectionAssert.AreEqual(order.Select(i => wide[i]).ToArray(),
                            values.ToArray<double>().Select(BitConverter.DoubleToUInt64Bits).ToArray());
                }
            }
        }

        [TestMethod]
        public void EqualNanFalseKeepsEveryLaneAcrossVectorBoundaries()
        {
            // NumPy 2.5.4 unique_all(full(n, nan)) retains every input in stable order.
            foreach (int n in new[] { 8, 17, 33, 65 })
            foreach (var type in new[] { NPTypeCode.Single, NPTypeCode.Double })
            {
                using var raw = np.array(Enumerable.Repeat(double.NaN, n).ToArray());
                using var a = raw.astype(type);
                using var collapsed = np.unique(a).values;
                Assert.AreEqual(1L, collapsed.size);
                var (values, indices, inverse, counts) = np.unique_all(a);
                using (values)
                using (indices)
                using (inverse)
                using (counts)
                {
                    var order = Enumerable.Range(0, n).Select(i => (long)i).ToArray();
                    CollectionAssert.AreEqual(a.tobytes(), values.tobytes());
                    CollectionAssert.AreEqual(order, indices.ToArray<long>());
                    CollectionAssert.AreEqual(order, inverse.ToArray<long>());
                    CollectionAssert.AreEqual(Enumerable.Repeat(1L, n).ToArray(), counts.ToArray<long>());
                }
            }
        }

        [TestMethod]
        public void IntegerCountsOnBothSidesOfRadixHandoff()
        {
            // np.unique_counts((np.arange(32768, dtype=np.int32) % k)[::-1])
            const int n = 32768;
            foreach (int k in new[] { 4095, 4096, 4097 })
            {
                using var raw = np.array(Enumerable.Range(0, n).Select(i => i % k).ToArray());
                using var a = raw["::-1"];
                var (values, counts) = np.unique_counts(a);
                using (values)
                using (counts)
                {
                    CollectionAssert.AreEqual(Enumerable.Range(0, k).ToArray(), values.ToArray<int>());
                    var expected = Enumerable.Range(0, k).Select(i => n / k + (i < n % k ? 1L : 0L)).ToArray();
                    CollectionAssert.AreEqual(expected, counts.ToArray<long>());
                }
            }
        }

        [TestMethod]
        public void RawBoolBytesGroupAllNonzeroEntries()
        {
            // np.array([255,1,0,0,2,1,128,0,3], np.uint8).view(np.bool_)
            using var a = np.frombuffer(new byte[] { 255, 1, 0, 0, 2, 1, 128, 0, 3 }, NPTypeCode.Boolean);
            var (values, indices, inverse, counts) = np.unique_all(a);
            using (values)
            using (indices)
            using (inverse)
            using (counts)
            {
                CollectionAssert.AreEqual(new byte[] { 0, 1 }, values.tobytes());
                CollectionAssert.AreEqual(new long[] { 2, 1 }, indices.ToArray<long>());
                CollectionAssert.AreEqual(new long[] { 1, 1, 0, 0, 1, 1, 1, 0, 1 }, inverse.ToArray<long>());
                CollectionAssert.AreEqual(new long[] { 3, 6 }, counts.ToArray<long>());
                var (v, c) = np.unique_counts(a);
                using (v)
                using (c)
                {
                    CollectionAssert.AreEqual(new byte[] { 0, 1 }, v.tobytes());
                    CollectionAssert.AreEqual(new long[] { 3, 6 }, c.ToArray<long>());
                }
            }
        }

        [TestMethod]
        public void DecimalRunsUseValueEqualityAndFirstInputIndex()
        {
            // The integer-valued NumPy reference has the same ordering and equality.
            using var a = np.array(new decimal[] { 1m, 2m, 1.00m, 2.0m, 1m, 3m, 2m, 3.0m, 1m, 3.00m,
                1.0m, 2.00m, 4m, 3m, 2m, 1m, 1m, 2m, 0m, 1m });
            var (values, indices, inverse, counts) = np.unique_all(a);
            using (values)
            using (indices)
            using (inverse)
            using (counts)
            {
                CollectionAssert.AreEqual(new decimal[] { 0, 1, 2, 3, 4 }, values.ToArray<decimal>());
                CollectionAssert.AreEqual(new long[] { 18, 0, 1, 5, 12 }, indices.ToArray<long>());
                CollectionAssert.AreEqual(new long[] { 1, 8, 6, 4, 1 }, counts.ToArray<long>());
                CollectionAssert.AreEqual(new long[] { 1, 2, 1, 2, 1, 3, 2, 3, 1, 3, 1, 2, 4, 3, 2, 1, 1, 2, 0, 1 },
                    inverse.ToArray<long>());
            }
        }
    }
}
