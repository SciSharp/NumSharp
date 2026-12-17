using System;
using System.Linq;
using System.Numerics;
using System.Runtime.InteropServices;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Fuzz
{
    [TestClass]
    [TestCategory("FuzzMatrix")]
    public class EyeTriOracleTests
    {
        [TestMethod]
        public void RectangularDiagonalAndTriangleBytes()
        {
            // NumPy 2.5.4 and 2.4.2. Rows below are the logical masks from eye and tri.
            // Compare the entire C-order byte stream and also check physical strides.
            Verify(true);
            Verify((byte)1);
            Verify((sbyte)1);
            Verify((short)1);
            Verify((ushort)1);
            Verify((char)1); // NumPy uint16
            Verify(1);
            Verify(1u);
            Verify(1L);
            Verify(1UL);
            Verify((Half)1);
            Verify(1f);
            Verify(1d);
            Verify(Complex.One);
            Verify(1m); // CLR reference for Decimal

            static void Verify<T>(T one) where T : unmanaged
            {
                DType dt = typeof(T);
                Check(3, 5, 1, ["01000", "00100", "00010"], ["11000", "11100", "11110"]);
                Check(5, 3, -2, ["000", "000", "100", "010", "001"], ["000", "000", "100", "110", "111"]);
                Check(2, 4, 0, ["1000", "0100"], ["1000", "1100"]);
                Check(1, 4, 3, ["0001"], ["1111"]);
                Check(3, 1, -1, ["0", "1", "0"], ["0", "1", "1"]);
                Check(2, 3, int.MinValue, ["000", "000"], ["000", "000"]);
                Check(2, 3, int.MaxValue, ["000", "000"], ["111", "111"]);
                Check(0, 3, 0, [], []);
                Check(2, 0, -1, ["", ""], ["", ""]);

                void Check(int rows, int cols, int k, string[] eye, string[] triangle)
                {
                    using var c = np.eye(rows, cols, k, dt);
                    using var f = np.eye(rows, cols, k, dt, order: 'f');
                    using var t = np.tri(rows, cols, k, dt);
                    CheckResult(c, eye, false);
                    CheckResult(f, eye, true);
                    CheckResult(t, triangle, false);

                    void CheckResult(NDArray result, string[] mask, bool fortran)
                    {
                        Assert.AreEqual(dt, result.dtype);
                        CollectionAssert.AreEqual(new long[] { rows, cols }, result.shape);
                        bool empty = rows == 0 || cols == 0;
                        long[] strides = empty ? [0, 0] : fortran ? [1, rows] : [cols, 1];
                        CollectionAssert.AreEqual(strides, result.Shape.Strides.ToArray());
                        Assert.AreEqual(!fortran || rows <= 1 || cols <= 1, result.Shape.IsContiguous);
                        Assert.AreEqual(fortran || rows <= 1 || cols <= 1, result.Shape.IsFContiguous);
                        Assert.IsTrue(result.flags.owndata && result.Shape.IsWriteable);
                        T[] values = string.Concat(mask).Select(bit => bit == '1' ? one : default).ToArray();
                        CollectionAssert.AreEqual(MemoryMarshal.AsBytes(values.AsSpan()).ToArray(), result.tobytes());
                    }
                }
            }
        }

        [TestMethod]
        public void TextUsesIntegerSetitemForEyeAndBooleanCastForTri()
        {
            foreach (var dt in new[] { np.dtype("S3"), np.dtype("U3"), np.dtype("S"), np.dtype("U"), np.dtypes.StringDType() })
            {
                using var f = np.eye(2, 3, 1, dt, order: 'F');
                using var t = np.tri(2, 3, 1, dt);
                CollectionAssert.AreEqual(new long[] { 1, 2 }, f.Shape.Strides.ToArray());
                CollectionAssert.AreEqual(new long[] { 3, 1 }, t.Shape.Strides.ToArray());
                Check(f, ["", "1", "", "", "", "1"]);
                bool shortText = dt.Equals(np.dtype("U3")) || dt.Equals(np.dtype("S3"));
                Check(t, shortText ? ["Tru", "Tru", "Fal", "Tru", "Tru", "Tru"]
                                   : ["True", "True", "False", "True", "True", "True"]);
            }

            var strict = np.dtypes.StringDType(coerce: false);
            using var cast = np.tri(2, 2, 0, strict);
            Check(cast, ["True", "False", "True", "True"]);
            using var beyondRight = np.eye(2, 3, 3, strict, 'F');
            Check(beyondRight, ["", "", "", "", "", ""]);
            foreach (var (n, m, k) in new[] { (2, 3, 0), (2, 3, -2), (0, 3, 0), (3, 0, -1) })
            {
                var ex = Assert.ThrowsExactly<ValueError>(() => np.eye(n, m, k, strict, 'F'));
                Assert.AreEqual("StringDType only allows string data when string coercion is disabled.", ex.Message);
            }

            static void Check(NDArray a, string[] expected)
            {
                Assert.AreEqual((long)expected.Length, a.size);
                for (int i = 0; i < expected.Length; i++)
                {
                    object actual = a.item(i);
                    Assert.AreEqual(expected[i], actual is byte[] bytes ? System.Text.Encoding.ASCII.GetString(bytes) : (string)actual);
                }
            }
        }
    }
}
