using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Fuzz
{
    /// <summary>
    /// The ordinary astype corpus broadcasts four rows. Exercise the 64-element run cutoff
    /// with the same independent golden bytes, including the sign and payload of every NaN.
    /// </summary>
    [TestClass]
    public class BroadcastCastOracleTests
    {
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void BroadcastCasts_NumPy()
        {
            using var cases = FuzzCorpus.Open("astype_full.jsonl");
            var pairs = new HashSet<(NPTypeCode, NPTypeCode)>();
            foreach (var c in cases)
            {
                if (c.Layout != "c_contiguous_2d") continue;
                var operand = c.Operands[0];
                if (operand.Dtype == "char" || c.Expected.Dtype == "char") continue;
                // The uint16 reference covers Char on either side, including Char <-> UInt16.
                foreach (var from in StorageTypes(operand.Dtype))
                foreach (var to in StorageTypes(c.Expected.Dtype))
                {
                    Check(from, FuzzCorpus.FromHex(operand.Buffer), to, FuzzCorpus.FromHex(c.Expected.Buffer));
                    pairs.Add((from, to));
                }
            }
            Assert.AreEqual(14 * 14, pairs.Count);
        }

        private static IEnumerable<NPTypeCode> StorageTypes(string name)
        {
            yield return FuzzCorpus.DtypeToTC(name);
            if (name == "uint16") yield return NPTypeCode.Char;
        }

        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void BroadcastCasts_Decimal()
        {
            // Decimal has no NumPy dtype. The 0 and 1 values of the bool fixture are exact in
            // every numeric dtype, so its NumPy output bytes also work as inputs to the inverse.
            using var cases = FuzzCorpus.Open("astype_full.jsonl");
            var types = new HashSet<NPTypeCode>();
            foreach (var c in cases)
            {
                if (c.Layout != "c_contiguous_2d" || c.Operands[0].Dtype != "bool") continue;
                var numbers = Array.ConvertAll(FuzzCorpus.FromHex(c.Operands[0].Buffer), x => (decimal)x);
                var decimals = MemoryMarshal.AsBytes(numbers.AsSpan()).ToArray();
                var other = FuzzCorpus.DtypeToTC(c.Expected.Dtype);
                var values = FuzzCorpus.FromHex(c.Expected.Buffer);
                Check(NPTypeCode.Decimal, decimals, other, values);
                Check(other, values, NPTypeCode.Decimal, decimals);
                if (other == NPTypeCode.Boolean)
                    Check(NPTypeCode.Decimal, decimals, NPTypeCode.Decimal, decimals);
                types.Add(other);
            }
            Assert.AreEqual(14, types.Count);

            // Also replay fractional, signed and larger values from the independent CLR oracle.
            using var decimalCases = FuzzCorpus.Open("decimal_astype.jsonl");
            int checkedCases = 0;
            foreach (var c in decimalCases)
            {
                var operand = c.Operands[0];
                if (operand.Shape.Length != 1 || operand.Strides[0] != 1 || operand.Offset != 0 ||
                    operand.Shape[0] != operand.BufferSize) continue;
                Check(FuzzCorpus.DtypeToTC(operand.Dtype), FuzzCorpus.FromHex(operand.Buffer),
                      FuzzCorpus.DtypeToTC(c.Expected.Dtype), FuzzCorpus.FromHex(c.Expected.Buffer));
                checkedCases++;
            }
            Assert.IsTrue(checkedCases >= 13);
        }

        private static void Check(NPTypeCode from, byte[] input, NPTypeCode to, byte[] expected)
        {
            using var source = np.frombuffer(input, from);
            using var reversed = source["::-1"];
            int width = checked((int)source.size);
            int size = expected.Length / width;
            foreach (int repeats in new[] { 63, 64, 65 })
            foreach (bool reverse in new[] { false, true })
            {
                using var rows = np.broadcast_to(reverse ? reversed : source, new Shape(repeats, width));
                using var columns = rows.T;
                foreach (bool transpose in new[] { false, true })
                {
                    var a = transpose ? columns : rows;
                    string context = $"{from} -> {to}, repeats={repeats}, reversed={reverse}, transposed={transpose}";
                    using var result = a.astype(to);
                    Verify(result, context);
                    if (from == to)
                    {
                        using var copy = np.copy(a);
                        Verify(copy, "np.copy " + context);
                    }

                    void Verify(NDArray actual, string label)
                    {
                        Assert.AreEqual(to, actual.typecode, label);
                        Assert.AreEqual(size, actual.dtypesize, label);
                        Assert.IsTrue(actual.flags.owndata && actual.Shape.IsWriteable, label);
                        CollectionAssert.AreEqual(a.shape, actual.shape, label);
                        CollectionAssert.AreEqual(transpose ? new long[] { repeats, 1 } : new long[] { 1, repeats },
                                                  actual.Shape.Strides, label);

                        // tobytes() is in logical C order, independent of the physical runs.
                        var bytes = actual.tobytes();
                        Assert.AreEqual(expected.Length * repeats, bytes.Length, label);
                        for (int i = 0; i < width; i++)
                        {
                            var want = expected.AsSpan((reverse ? width - 1 - i : i) * size, size);
                            for (int j = 0; j < repeats; j++)
                            {
                                int index = transpose ? i * repeats + j : j * width + i;
                                if (!want.SequenceEqual(bytes.AsSpan(index * size, size)))
                                    Assert.Fail($"{label}, element {i}, copy {j}");
                            }
                        }
                    }
                }
            }
        }
    }
}
