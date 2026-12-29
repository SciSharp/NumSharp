using System;

namespace NumSharp.Tests.Math
{
    [TestClass]
    public sealed class Complex64ElementwiseExtremaTests
    {
        [TestMethod]
        public void MaxMinSelectLexicographicallyAndKeepTheFirstSignedZero()
        {
            using NDArray left = np.array(new Complex64[] { new(2, -3), new(float.NaN, 4), new(-0.0f, 0), new(5, 7) });
            using NDArray right = np.array(new Complex64[] { new(2, 6), new(3, 4), new(0, -0.0f), new(5, float.NaN) });
            using NDArray maximum = np.maximum(left, right);
            using NDArray minimum = np.minimum(left, right);

            Assert.AreEqual(DType.Complex64, maximum.dtype);
            Assert.AreEqual(new Complex64(2, 6), maximum.GetAtIndex<Complex64>(0));
            Assert.AreEqual(new Complex64(2, -3), minimum.GetAtIndex<Complex64>(0));
            Assert.IsTrue(float.IsNaN(maximum.GetAtIndex<Complex64>(1).Real));
            Assert.IsTrue(float.IsNaN(minimum.GetAtIndex<Complex64>(3).Imaginary));
            Assert.AreEqual(int.MinValue, BitConverter.SingleToInt32Bits(maximum.GetAtIndex<Complex64>(2).Real));
            Assert.AreEqual(0, BitConverter.SingleToInt32Bits(minimum.GetAtIndex<Complex64>(2).Imaginary));
        }

        [TestMethod]
        public void FMaxFMinIgnoreNaNAndPreserveMaskedOutSlots()
        {
            using NDArray left = np.array(new Complex64[] { new(2, -3), new(float.NaN, 4), new(-0.0f, 0), new(5, 7) });
            using NDArray right = np.array(new Complex64[] { new(2, 6), new(3, 4), new(0, -0.0f), new(5, float.NaN) });
            using NDArray maximum = np.fmax(left, right);
            Assert.AreEqual(new Complex64(3, 4), maximum.GetAtIndex<Complex64>(1));
            Assert.AreEqual(new Complex64(5, 7), maximum.GetAtIndex<Complex64>(3));

            Complex64 sentinel = new Complex64(91, 2);
            using NDArray output = np.array(new[] { sentinel, sentinel, sentinel, sentinel });
            using NDArray mask = np.array(new[] { true, false, true, false });
            Assert.AreSame(output, np.fmin(left, right, @out: output, where: mask));
            CollectionAssert.AreEqual(new[] { new Complex64(2, -3), sentinel, new Complex64(-0.0f, 0), sentinel },
                output.ToArray<Complex64>());
        }
    }
}
