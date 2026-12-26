using System;
using System.Linq;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Fuzz
{
    [TestClass]
    public class EmptyAllocationOracleTests
    {
        // NumPy 2.5.4. Check shape, strides/itemsize, ownership and writeability.
        // np.empty's uninitialized numeric and fixed-text bytes are unspecified.
        // NumSharp Char uses uint16, Decimal uses V16 for the layout comparison.
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void EmptyAndEmptyLikeLayouts()
        {
            foreach (var code in new[]
            {
                NPTypeCode.Boolean, NPTypeCode.Byte, NPTypeCode.SByte, NPTypeCode.Int16, NPTypeCode.UInt16,
                NPTypeCode.Char, NPTypeCode.Half, NPTypeCode.Int32, NPTypeCode.UInt32, NPTypeCode.Single,
                NPTypeCode.Int64, NPTypeCode.UInt64, NPTypeCode.Double, NPTypeCode.Decimal, NPTypeCode.Complex
            })
                Check(code);
            Check(np.dtype("S3"));
            Check(np.dtype("U3"));
            Check(np.dtypes.StringDType());

            static void Check(DType dtype)
            {
                using var a = np.empty(new Shape(3, 4, 5), dtype);
                using var f = np.empty(a.Shape, dtype, order: 'F');
                using var scalar = np.empty(Shape.Scalar, dtype);
                using var zero = np.empty(new Shape(0, 4), dtype);
                Verify(a, dtype, [3,4,5], [20,5,1]);
                Verify(f, dtype, [3,4,5], [1,3,12]);
                Verify(scalar, dtype, [], []);
                Verify(zero, dtype, [0,4], [0,0]);

                using var permuted = np.transpose(a, new[] { 1, 2, 0 });
                using var stepped = a["1:,::-2,::2"];
                using var first = a[":1"];
                using var repeated = np.broadcast_to(first, new Shape(9, 4, 5));
                using var k = np.empty_like(permuted);
                using var changed = np.empty_like(permuted, shape: new Shape(3, 4));
                using var sliced = np.empty_like(stepped);
                using var b = np.empty_like(repeated);
                using var auto = np.empty_like(f, order: 'A');
                using var c = np.empty_like(f, order: 'C');
                using var forced = np.empty_like(a, NPTypeCode.Double, order: 'F');
                using var likeZero = np.empty_like(zero);
                using var likeScalar = np.empty_like(scalar);
                Verify(k, dtype, [4,5,3], [5,1,20]);
                Verify(changed, dtype, [3,4], [4,1]);
                Verify(sliced, dtype, [2,2,3], [6,3,1]);
                Verify(b, dtype, [9,4,5], [1,45,9]);
                Verify(auto, dtype, [3,4,5], [1,3,12]);
                Verify(c, dtype, [3,4,5], [20,5,1]);
                Verify(forced, NPTypeCode.Double, [3,4,5], [1,3,12]);
                Verify(likeZero, dtype, [0,4], [0,0]);
                Verify(likeScalar, dtype, [], []);
            }

            static void Verify(NDArray a, DType dtype, long[] shape, long[] strides)
            {
                Assert.AreEqual(dtype, a.dtype);
                CollectionAssert.AreEqual(shape, a.shape);
                CollectionAssert.AreEqual(strides, a.Shape.Strides.ToArray());
                Assert.IsTrue(a.flags.owndata && a.Shape.IsWriteable);
            }
        }

        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void EmptyResultsAreIndependentAndReferenceCellsAreInitialized()
        {
            using var source = np.array(new[] { 17, 21, 29 });
            using var a = np.empty_like(source);
            using var b = np.empty_like(source);
            a.SetAtIndex(8, 2);
            b.SetAtIndex(9, 2);
            Assert.AreEqual(29, source.GetAtIndex<int>(2));
            Assert.AreEqual(8, a.GetAtIndex<int>(2));
            Assert.AreEqual(9, b.GetAtIndex<int>(2));

            // NumPy's StringDType must yield valid empty strings, even over a reused buffer.
            var text = np.dtypes.StringDType();
            using (var previous = np.array(new[] { "a long non-inline string", "another" }, text)) { }
            using var x = np.empty(new Shape(2), text);
            using var y = np.empty_like(x);
            Assert.AreEqual("", (string)x.item(0));
            Assert.AreEqual("", (string)y.item(1));
        }
    }
}
