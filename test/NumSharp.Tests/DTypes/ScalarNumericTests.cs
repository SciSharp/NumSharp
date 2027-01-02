using System;
using System.Numerics;

namespace NumSharp.Tests.DTypes
{
    [TestClass]
    public class ScalarNumericTests
    {
        [TestMethod]
        public void ScalarNumericMethods_RequireTheMatchingNumPyScalar()
        {
            using NDArray explicitArray = np.array(7);
            using NDArray boolean = NDArray.Scalar(true);
            using NDArray floating = NDArray.Scalar(2.5);
            using NDArray integer = NDArray.Scalar(7);

            AttributeError arrayError = Assert.ThrowsException<AttributeError>(() => explicitArray.bit_count());
            Assert.AreEqual("'numpy.ndarray' object has no attribute 'bit_count'", arrayError.Message);
            AttributeError boolError = Assert.ThrowsException<AttributeError>(() => boolean.is_integer());
            Assert.AreEqual("'numpy.bool' object has no attribute 'is_integer'", boolError.Message);
            AttributeError floatError = Assert.ThrowsException<AttributeError>(() => _ = floating.numerator);
            Assert.AreEqual("'numpy.float64' object has no attribute 'numerator'", floatError.Message);
            AttributeError integerError = Assert.ThrowsException<AttributeError>(() => integer.as_integer_ratio());
            Assert.AreEqual("'numpy.int32' object has no attribute 'as_integer_ratio'", integerError.Message);
        }

        [TestMethod]
        public void IndexedScalar_NumericMembersUseTheSelectedValue()
        {
            using NDArray integers = np.array(new[] { 0L, long.MinValue });
            using NDArray integer = integers[1];
            Assert.AreEqual(1, integer.bit_count());
            Assert.AreSame(integer, integer.numerator);
            Assert.AreEqual(1, integer.denominator);

            using NDArray floats = np.array(new[] { 0d, -double.Epsilon });
            using NDArray floating = floats[1];
            Assert.AreEqual((-BigInteger.One, BigInteger.One << 1074), floating.as_integer_ratio());
            Assert.IsFalse(floating.is_integer());
        }

        [TestMethod]
        public void DisposedScalar_RefusesNumericMembers()
        {
            NDArray scalar = NDArray.Scalar(7);
            scalar.Dispose();
            Assert.ThrowsException<ObjectDisposedException>(() => scalar.is_integer());
            Assert.ThrowsException<ObjectDisposedException>(() => scalar.bit_count());
        }
    }
}
