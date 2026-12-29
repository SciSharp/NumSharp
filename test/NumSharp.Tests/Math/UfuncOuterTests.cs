using System;

namespace NumSharp.Tests.Math
{
    [TestClass]
    public class UfuncOuterTests
    {
        [TestMethod]
        public void ConcatenatesShapesAndKeepsStridedInputTraversal()
        {
            using NDArray flat = np.arange(12, dtype: np.int32);
            using NDArray owner = flat.reshape(3, 4);
            using NDArray transposed = owner.T;
            using NDArray left = transposed["::-2", "1:"];
            using NDArray rightOwner = np.array(new[] { 10, 20, 30 });
            using NDArray right = rightOwner["::-1"];
            using NDArray result = np.ufunc.subtract.outer(left, right);

            CollectionAssert.AreEqual(new long[] { 2, 2, 3 }, result.shape);
            CollectionAssert.AreEqual(new[] { -23, -13, -3, -19, -9, 1, -25, -15, -5, -21, -11, -1 }, result.ToArray<int>());
            CollectionAssert.AreEqual(new long[] { 12, 24, 4 }, result.strides);
        }

        [TestMethod]
        public void StrongScalarDtypesParticipateInPromotion()
        {
            using NDArray small = np.array(new sbyte[] { 1, 2 });
            using NDArray scalar = np.ufunc.add.outer(300, small);
            using NDArray reverse = np.ufunc.add.outer(small, 300);
            Assert.AreEqual(np.int64, scalar.dtype);
            Assert.AreEqual(np.int64, reverse.dtype);
            CollectionAssert.AreEqual(new long[] { 301, 302 }, scalar.ToArray<long>());
            CollectionAssert.AreEqual(new long[] { 301, 302 }, reverse.ToArray<long>());

            using NDArray floats = np.array(new[] { 2f, 3f });
            using NDArray sum = np.ufunc.add.outer(1.0, floats);
            Assert.AreEqual(np.float64, sum.dtype);
            CollectionAssert.AreEqual(new[] { 3.0, 4.0 }, sum.ToArray<double>());
        }

        [TestMethod]
        public void WritesMaskedResultIntoAnOverlappingOut()
        {
            using NDArray digits = np.arange(12, dtype: np.int64);
            using NDArray left = digits[":2"];
            using NDArray right = digits["2:5"];
            using NDArray window = digits[":6"];
            using NDArray output = window.reshape(2, 3);
            using NDArray mask = np.array(new[,] { { true, false, true }, { false, true, false } });

            Assert.AreSame(output, np.ufunc.multiply.outer(left, right, @out: output, where: mask));
            CollectionAssert.AreEqual(new long[] { 0, 1, 0, 3, 3, 5 }, output.ToArray<long>());
        }

        [TestMethod]
        public void DivmodUsesBothDestinationsAndPreservesArgumentOrder()
        {
            using NDArray numerator = np.array(new[] { -7, 7 });
            using NDArray denominator = np.array(new[] { 3, -3 });
            using NDArray quotient = np.empty(new Shape(2, 2), np.int32);
            using NDArray remainder = np.empty(new Shape(2, 2), np.int32);
            (NDArray actualQuotient, NDArray actualRemainder) =
                np.ufunc.divmod.outer(numerator, denominator, @out: (quotient, remainder));

            Assert.AreSame(quotient, actualQuotient);
            Assert.AreSame(remainder, actualRemainder);
            CollectionAssert.AreEqual(new[] { -3, 2, 2, -3 }, quotient.ToArray<int>());
            CollectionAssert.AreEqual(new[] { 2, -1, 1, -2 }, remainder.ToArray<int>());
        }

        [TestMethod]
        public void KeepsEmptyAxesAndUsesTheRequestedLoopDtype()
        {
            using NDArray left = np.array(new sbyte[] { 2, 3 });
            using NDArray empty = np.empty(new Shape(0, 4), np.int32);
            using NDArray emptyResult = np.ufunc.power.outer(left, empty);
            CollectionAssert.AreEqual(new long[] { 2, 0, 4 }, emptyResult.shape);

            using NDArray powers = np.array(new[] { -1, 2 });
            using NDArray result = np.ufunc.power.outer(left, powers, dtype: np.float32);
            Assert.AreEqual(np.float32, result.dtype);
            CollectionAssert.AreEqual(new[] { 0.5f, 4f, 1f / 3f, 9f }, result.ToArray<float>());
        }

        [TestMethod]
        public void PreservesAnExplicitLaneSharingDescriptorOnFreshOutputsOnly()
        {
            using NDArray input = np.array(new[] { 2, 3 });
            using NDArray fresh = np.ufunc.add.outer(input, input, dtype: np.longdouble);
            Assert.AreEqual(np.longdouble, fresh.dtype);
            using NDArray provided = np.empty(new Shape(2, 2), np.float64);
            Assert.AreSame(provided, np.ufunc.add.outer(input, input, @out: provided, dtype: np.longdouble));
            Assert.AreEqual(np.float64, provided.dtype);

            (NDArray quotient, NDArray remainder) =
                np.ufunc.divmod.outer(input, input, @out: (provided, null), dtype: np.longdouble);
            using (remainder)
            {
                Assert.AreSame(provided, quotient);
                Assert.AreEqual(np.float64, quotient.dtype);
                Assert.AreEqual(np.longdouble, remainder.dtype);
            }
        }

        [TestMethod]
        public void RejectsMatrixAndResultRanksAboveNumPyLimit()
        {
            using NDArray input = np.array(new[] { 1, 2 });
            using NDArray matrix = np.matrix(input);
            Assert.AreEqual("add.outer() was passed a numpy matrix as first argument. Special handling of matrix is removed. Convert to a ndarray via 'matrix.A' ",
                Assert.ThrowsExactly<TypeError>(() => np.ufunc.add.outer(matrix, input)).Message);

            long[] dims = new long[64];
            Array.Fill(dims, 1L);
            using NDArray rank64 = np.empty(new Shape(dims));
            Assert.AreEqual("maximum supported dimension for an ndarray is 64, but `add.outer()` result would have 65.",
                Assert.ThrowsExactly<ValueError>(() => np.ufunc.add.outer(rank64, input)).Message);
        }
    }
}
