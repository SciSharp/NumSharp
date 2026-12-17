using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Fuzz
{
    [TestClass]
    public class UniqueStorageOracleTests
    {
        // Derive two layouts from the independent NumPy unique_all tuples. Repeating a
        // whole block leaves the first positions unchanged, tiles the inverse and scales
        // the counts. Reversing the distinct golden values gives a known permutation.
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void UniqueStorage_NumPy()
        {
            using var corpus = FuzzCorpus.Open("multioutput.jsonl");
            var seen = new HashSet<string>();
            foreach (var c in corpus)
            {
                if (c.Op != "unique_all") continue;
                var source = c.Operands[0];
                var slots = c.Expected.Slots;
                var type = FuzzCorpus.DtypeToTC(source.Dtype);
                seen.Add(source.Dtype);
                var expected = FuzzCorpus.FromHex(slots[0].Buffer);
                using var raw = np.frombuffer(FuzzCorpus.FromHex(source.Buffer), type);
                using var distinct = np.frombuffer(expected, type);
                using var descending = distinct["::-1"];
                var reversed = np.unique_all(descending);
                using (reversed.values)
                using (reversed.indices)
                using (reversed.inverse_indices)
                using (reversed.counts)
                {
                    CollectionAssert.AreEqual(expected, reversed.values.tobytes(), c.Id);
                    Assert.AreEqual(type, reversed.values.typecode, c.Id);
                    for (long i = 0; i < distinct.size; i++)
                    {
                        Assert.AreEqual(distinct.size - 1 - i, reversed.indices.GetInt64(i), c.Id);
                        Assert.AreEqual(distinct.size - 1 - i, reversed.inverse_indices.GetInt64(i), c.Id);
                        Assert.AreEqual(1L, reversed.counts.GetInt64(i), c.Id);
                    }
                }

                var indices = FuzzCorpus.FromHex(slots[1].Buffer);
                var inverse = MemoryMarshal.Cast<byte, long>(FuzzCorpus.FromHex(slots[2].Buffer));
                var counts = MemoryMarshal.Cast<byte, long>(FuzzCorpus.FromHex(slots[3].Buffer));
                foreach (int copies in new[] { 1, 7, 20, 21, 257 })
                {
                    using var repeated = np.broadcast_to(raw, new Shape(copies, raw.size));
                    for (int flags = 0; flags < 8; flags++)
                    {
                        NDArray[] result = np.unique(repeated, return_index: (flags & 1) != 0,
                            return_inverse: (flags & 2) != 0, return_counts: (flags & 4) != 0);
                        try
                        {
                            int slot = 0;
                            Assert.AreEqual(type, result[slot].typecode, c.Id);
                            CollectionAssert.AreEqual(expected, result[slot++].tobytes(), c.Id);
                            if ((flags & 1) != 0) CollectionAssert.AreEqual(indices, result[slot++].tobytes(), c.Id);
                            if ((flags & 2) != 0)
                            {
                                var inv = result[slot++];
                                CollectionAssert.AreEqual(repeated.shape, inv.shape, c.Id);
                                var actual = inv.ToArray<long>();
                                for (int i = 0; i < copies; i++)
                                    Assert.IsTrue(actual.AsSpan(i * inverse.Length, inverse.Length).SequenceEqual(inverse), c.Id);
                            }
                            if ((flags & 4) != 0)
                            {
                                var freq = result[slot++];
                                for (int i = 0; i < counts.Length; i++)
                                    Assert.AreEqual(counts[i] * copies, freq.GetInt64(i), c.Id);
                            }
                            Assert.AreEqual(slot, result.Length, c.Id);
                        }
                        finally
                        {
                            foreach (var output in result) output.Dispose();
                        }
                    }
                }
            }
            Assert.IsTrue(seen.IsSupersetOf(new[] { "int32", "float64", "uint8", "complex128" }));
        }

        // Preserve the NumPy tuple's ranks under a strictly increasing map from 0..3
        // to signed decimal coefficients. Repeating a complete tile preserves its first
        // indices. At scale 28 these include values far below one, without rounding.
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void UniqueStorage_DecimalFromNumPyRanks()
        {
            using var corpus = FuzzCorpus.Open("multioutput.jsonl");
            foreach (var c in corpus)
            {
                if (c.Op != "unique_all" || c.Operands[0].Dtype != "int32") continue;
                var slots = c.Expected.Slots;
                var tile = MemoryMarshal.Cast<byte, int>(FuzzCorpus.FromHex(c.Operands[0].Buffer));
                var ranks = MemoryMarshal.Cast<byte, int>(FuzzCorpus.FromHex(slots[0].Buffer));
                var inverse = MemoryMarshal.Cast<byte, long>(FuzzCorpus.FromHex(slots[2].Buffer));
                var counts = MemoryMarshal.Cast<byte, long>(FuzzCorpus.FromHex(slots[3].Buffer));
                foreach (byte scale in new byte[] { 0, 2, 28 })
                {
                    decimal[] map =
                    {
                        new decimal(-1, int.MaxValue, 0, true, scale), new decimal(1, 0, 0, true, scale),
                        new decimal(0, 0, 0, false, scale), new decimal(-1, int.MaxValue, 0, false, scale)
                    };
                    var data = new decimal[tile.Length];
                    for (int i = 0; i < data.Length; i++) data[i] = map[tile[i]];
                    using var row = np.array(data);
                    foreach (int copies in new[] { 682, 683, 1366 })
                    {
                        using var repeated = np.broadcast_to(row, new Shape(copies, row.size));
                        var (values, indices, inv, freq) = np.unique_all(repeated);
                        using (values)
                        using (indices)
                        using (inv)
                        using (freq)
                        {
                            Assert.AreEqual(NPTypeCode.Decimal, values.typecode);
                            Assert.AreEqual((long)ranks.Length, values.size);
                            CollectionAssert.AreEqual(repeated.shape, inv.shape);
                            CollectionAssert.AreEqual(FuzzCorpus.FromHex(slots[1].Buffer), indices.tobytes());
                            for (int i = 0; i < ranks.Length; i++)
                            {
                                CollectionAssert.AreEqual(decimal.GetBits(map[ranks[i]]), decimal.GetBits(values.GetAtIndex<decimal>(i)));
                                Assert.AreEqual(counts[i] * copies, freq.GetInt64(i));
                            }
                            var actual = inv.ToArray<long>();
                            for (int i = 0; i < copies; i++)
                                Assert.IsTrue(actual.AsSpan(i * inverse.Length, inverse.Length).SequenceEqual(inverse));
                        }
                    }
                }
                return;
            }
            Assert.Fail("Missing NumPy unique_all/int32 fixture.");
        }
    }
}
