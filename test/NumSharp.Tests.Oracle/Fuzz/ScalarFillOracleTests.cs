using System;
using System.Linq;
using System.Runtime.InteropServices;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Fuzz
{
    [TestClass]
    [TestCategory("FuzzMatrix")]
    public class ScalarFillOracleTests
    {
        // NumPy 2.5.4 (also 2.4.2), np.ones(1, dt).tobytes().hex() and
        // np.full(1, 42, dt).tobytes().hex(). Char has the uint16 representation.
        [TestMethod]
        public void ConvertedScalarBytesAndLayouts()
        {
            Check(NPTypeCode.Boolean, "01", "01");
            Check(NPTypeCode.Byte, "01", "2a");
            Check(NPTypeCode.SByte, "01", "2a");
            Check(NPTypeCode.Int16, "0100", "2a00");
            Check(NPTypeCode.UInt16, "0100", "2a00");
            Check(NPTypeCode.Char, "0100", "2a00");
            Check(NPTypeCode.Half, "003c", "4051");
            Check(NPTypeCode.Int32, "01000000", "2a000000");
            Check(NPTypeCode.UInt32, "01000000", "2a000000");
            Check(NPTypeCode.Single, "0000803f", "00002842");
            Check(NPTypeCode.Int64, "0100000000000000", "2a00000000000000");
            Check(NPTypeCode.UInt64, "0100000000000000", "2a00000000000000");
            Check(NPTypeCode.Double, "000000000000f03f", "0000000000004540");
            Check(NPTypeCode.Complex, "000000000000f03f0000000000000000", "00000000000045400000000000000000");
            // Decimal has no NumPy dtype. Use CLR storage as the independent reference.
            Check(NPTypeCode.Decimal, DecimalBytes(1m), DecimalBytes(42m));

            static string DecimalBytes(decimal value) =>
                Convert.ToHexString(MemoryMarshal.AsBytes(new decimal[] { value }.AsSpan()));

            static void Check(DType dt, string one, string answer)
            {
                var zero = new string('0', one.Length);
                using var a = np.ones(new Shape(3, 4, 5), dt);
                using var f = np.full(a.Shape, 42, dt, order: 'F');
                using var permuted = np.transpose(a, new[] { 1, 2, 0 });
                using var stepped = a["1:,::-2,::2"];
                using var first = a[":1"];
                using var repeated = np.broadcast_to(first, new Shape(9, 4, 5));
                using var k = np.ones_like(permuted);
                using var k42 = np.full_like(permuted, 42);
                using var z = np.full_like(stepped, 0);
                using var b = np.full_like(repeated, 42);
                using var auto = np.ones_like(f, order: 'A');
                using var forced = np.full_like(f, 0, order: 'C');
                using var scalar = np.full(Shape.Scalar, 42, dt);
                using var empty = np.ones(new Shape(0, 4), dt);
                using var emptyLike = np.full_like(empty, 42);
                using var fromInt = np.full_like(a, 0, NPTypeCode.Int32);
                Verify(a, dt, one, [3, 4, 5], [20, 5, 1]);
                Verify(f, dt, answer, [3, 4, 5], [1, 3, 12]);
                Verify(k, dt, one, [4, 5, 3], [5, 1, 20]);
                Verify(k42, dt, answer, [4, 5, 3], [5, 1, 20]);
                Verify(z, dt, zero, [2, 2, 3], [6, 3, 1]);
                Verify(b, dt, answer, [9, 4, 5], [1, 45, 9]);
                Verify(auto, dt, one, [3, 4, 5], [1, 3, 12]);
                Verify(forced, dt, zero, [3, 4, 5], [20, 5, 1]);
                Verify(scalar, dt, answer, [], []);
                Verify(empty, dt, one, [0, 4], [0, 0]);
                Verify(emptyLike, dt, answer, [0, 4], [0, 0]);
                Verify(fromInt, NPTypeCode.Int32, "00000000", [3, 4, 5], [20, 5, 1]);
            }

            static void Verify(NDArray a, DType dtype, string hex, long[] shape, long[] strides)
            {
                Assert.AreEqual(dtype, a.dtype);
                CollectionAssert.AreEqual(shape, a.shape);
                CollectionAssert.AreEqual(strides, a.Shape.Strides.ToArray());
                Assert.IsTrue(a.flags.owndata && a.Shape.IsWriteable);
                byte[] item = Convert.FromHexString(hex);
                byte[] expected = Enumerable.Repeat(item, (int)a.size).SelectMany(x => x).ToArray();
                CollectionAssert.AreEqual(expected, a.tobytes(), dtype.ToString());
            }
        }

        [TestMethod]
        public void TextZeroAndOneAreCharacters()
        {
            foreach (var dt in new[] { np.dtype("S3"), np.dtype("U3"), np.dtypes.StringDType() })
            {
                using var one = np.ones(new Shape(3, 5), dt, order: 'F');
                using var another = np.ones_like(one);
                using var zero = np.full(one.Shape, 0, dt);
                using var like = np.full_like(one, 0);
                foreach (var a in new[] { one, another, zero, like })
                {
                    Assert.AreEqual(dt, a.dtype);
                    string expected = ReferenceEquals(a, zero) || ReferenceEquals(a, like) ? "0" : "1";
                    foreach (int i in new[] { 0, 7, 14 })
                    {
                        object actual = a.item(i);
                        Assert.AreEqual(expected, actual is byte[] bytes ? System.Text.Encoding.ASCII.GetString(bytes) : (string)actual);
                    }
                }
            }
        }
    }
}
