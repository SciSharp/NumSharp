using System;

namespace NumSharp.Tests.Math
{
    [TestClass]
    public class UfuncReduceTests
    {
        [TestMethod]
        public void CastsAnArithmeticOutputBetweenBufferFills()
        {
            long previous = np.setbufsize(16);
            try
            {
                double[] sums = new double[17];
                sums[^2] = sums[^1] = 0.75;
                double[] products = new double[17];
                Array.Fill(products, 1.0);
                products[^2] = products[^1] = 1.5;
                using NDArray addends = np.array(sums);
                using NDArray factors = np.array(products);
                using NDArray output = np.empty(Shape.Scalar, np.int64);
                Assert.AreSame(output, np.ufunc.add.reduce(addends, dtype: np.float64, @out: output));
                Assert.AreEqual(0L, output.GetAtIndex<long>(0));
                Assert.AreSame(output, np.ufunc.multiply.reduce(factors, @out: output));
                Assert.AreEqual(1L, output.GetAtIndex<long>(0));
            }
            finally
            {
                np.setbufsize(previous);
            }
        }

        [TestMethod]
        public void PreservesLaneSharingDtypeClasses()
        {
            using NDArray source = np.array(new[] { 2L, 3L, 4L });
            using NDArray sum = np.ufunc.add.reduce(source, dtype: np.longdouble);
            using NDArray min = np.ufunc.minimum.reduce(source, dtype: np.longdouble);
            using NDArray scan = np.ufunc.multiply.accumulate(source, dtype: np.longdouble);
            using NDArray segments = np.ufunc.maximum.reduceat(source, new[] { 0, 2 }, dtype: np.longdouble);
            Assert.AreEqual(np.longdouble, sum.dtype);
            Assert.AreEqual(np.longdouble, min.dtype);
            Assert.AreEqual(np.longdouble, scan.dtype);
            Assert.AreEqual(np.longdouble, segments.dtype);

            using NDArray wide = source.astype(np.longdouble);
            using NDArray natural = np.ufunc.multiply.reduce(wide);
            Assert.AreEqual(np.longdouble, natural.dtype);
            CollectionAssert.AreEqual(new[] { 24d }, natural.ToArray<double>());
        }

        [TestMethod]
        public void RefusesUnsupportedTextOutputCombinationsExplicitly()
        {
            using NDArray source = np.array(new[,] { { 2, 3 }, { 4, 5 } });
            using NDArray output = np.empty(new Shape(2), np.dtype("S15"));
            Assert.ThrowsExactly<NotSupportedException>(
                () => np.ufunc.add.reduce(source, axis: 1, dtype: np.float64, initial: null, @out: output));
            Assert.ThrowsExactly<NotSupportedException>(
                () => np.ufunc.maximum.reduce(source, axis: 1, dtype: np.float64, @out: output));
        }

        [TestMethod]
        public void RunsArithmeticAndExtremumMethodsInComplex64()
        {
            using NDArray source = np.array(new[] { new Complex64(2, 1), new Complex64(3, 0) });
            using NDArray sum = np.ufunc.add.reduce(source);
            using NDArray product = np.ufunc.multiply.reduce(source);
            using NDArray maximum = np.ufunc.maximum.reduce(source);
            using NDArray minimum = np.ufunc.minimum.reduce(source);
            using NDArray sums = np.ufunc.add.accumulate(source);
            using NDArray products = np.ufunc.multiply.accumulate(source);
            using NDArray indexedProduct = np.ufunc.multiply.reduceat(source, new[] { 0 });
            using NDArray indexedMaximum = np.ufunc.maximum.reduceat(source, new[] { 0 });
            using NDArray indexedMinimum = np.ufunc.minimum.reduceat(source, new[] { 0 });
            Assert.AreEqual(new Complex64(5, 1), sum.GetAtIndex<Complex64>(0));
            Assert.AreEqual(new Complex64(6, 3), product.GetAtIndex<Complex64>(0));
            Assert.AreEqual(new Complex64(3, 0), maximum.GetAtIndex<Complex64>(0));
            Assert.AreEqual(new Complex64(2, 1), minimum.GetAtIndex<Complex64>(0));
            CollectionAssert.AreEqual(new[] { new Complex64(2, 1), new Complex64(5, 1) }, sums.ToArray<Complex64>());
            CollectionAssert.AreEqual(new[] { new Complex64(2, 1), new Complex64(6, 3) }, products.ToArray<Complex64>());
            CollectionAssert.AreEqual(new[] { new Complex64(6, 3) }, indexedProduct.ToArray<Complex64>());
            CollectionAssert.AreEqual(new[] { new Complex64(3, 0) }, indexedMaximum.ToArray<Complex64>());
            CollectionAssert.AreEqual(new[] { new Complex64(2, 1) }, indexedMinimum.ToArray<Complex64>());
        }

        [TestMethod]
        public void ReducesAxisZeroByDefaultAndSupportsAxisSets()
        {
            using NDArray input = np.array(new sbyte[,] { { 2, 3 }, { 4, 5 } });
            using NDArray sum = np.ufunc.add.reduce(input);
            using NDArray product = np.ufunc.multiply.reduce(input);
            using NDArray max = np.ufunc.maximum.reduce(input);
            using NDArray min = np.ufunc.minimum.reduce(input);
            Assert.AreEqual(np.int64, sum.dtype);
            Assert.AreEqual(np.int64, product.dtype);
            Assert.AreEqual(np.int8, max.dtype);
            Assert.AreEqual(np.int8, min.dtype);
            CollectionAssert.AreEqual(new long[] { 6, 8 }, sum.ToArray<long>());
            CollectionAssert.AreEqual(new long[] { 8, 15 }, product.ToArray<long>());
            CollectionAssert.AreEqual(new sbyte[] { 4, 5 }, max.ToArray<sbyte>());
            CollectionAssert.AreEqual(new sbyte[] { 2, 3 }, min.ToArray<sbyte>());

            using NDArray every = np.ufunc.multiply.reduce(input, axis: new[] { 0, -1 }, keepdims: true);
            CollectionAssert.AreEqual(new long[] { 1, 1 }, every.shape);
            CollectionAssert.AreEqual(new long[] { 120 }, every.ToArray<long>());
            using NDArray none = np.ufunc.add.reduce(input, axis: Array.Empty<int>());
            CollectionAssert.AreEqual(new long[] { 2, 3, 4, 5 }, none.ToArray<long>());
            using NDArray all = np.ufunc.add.reduce(input, axis: null);
            Assert.AreEqual(0, all.ndim);
            CollectionAssert.AreEqual(new long[] { 14 }, all.ToArray<long>());
        }

        [TestMethod]
        public void CombinesLoopDtypeMaskAndSeedWithAnOverlappingOutput()
        {
            using NDArray input = np.array(new[,] { { 130, 127, 128 }, { 0, -2, 1 } });
            using NDArray mask = np.array(new[] { true, false, true });
            using NDArray @out = input[":", 1];
            Assert.AreSame(@out, np.ufunc.minimum.reduce(input, axis: -1, dtype: np.int8, @out: @out, initial: 5, @where: mask));
            CollectionAssert.AreEqual(new[] { 130, -128, 128, 0, 0, 1 }, input.ToArray<int>());

            using NDArray numeric = np.array(new[] { 130, 127, 128 });
            using NDArray scalarOut = np.empty(Shape.Scalar, np.float64);
            Assert.AreSame(scalarOut, np.ufunc.maximum.reduce(numeric, dtype: np.int8, @out: scalarOut));
            CollectionAssert.AreEqual(new[] { 127d }, scalarOut.ToArray<double>());
        }

        [TestMethod]
        public void OnlyTheBooleanLiteralTrueOmitsTheMask()
        {
            using NDArray source = np.array(new[] { 1, 2 });
            using NDArray result = np.ufunc.maximum.reduce(source, @where: true);
            CollectionAssert.AreEqual(new[] { 2 }, result.ToArray<int>());
            using NDArray scalarMask = np.array(true);
            Assert.AreEqual("reduction operation 'maximum' does not have an identity, so to use a where mask one has to specify 'initial'",
                Assert.ThrowsExactly<ValueError>(() => np.ufunc.maximum.reduce(source, @where: scalarMask)).Message);
            Assert.AreEqual("reduction operation 'add' does not have an identity, so to use a where mask one has to specify 'initial'",
                Assert.ThrowsExactly<ValueError>(() => np.ufunc.add.reduce(source, initial: null, @where: scalarMask)).Message);
        }

        [TestMethod]
        public void DistinguishesAnOmittedInitialFromNone()
        {
            using NDArray empty = np.empty(new Shape(0), np.int8);
            using NDArray sum = np.ufunc.add.reduce(empty);
            using NDArray product = np.ufunc.multiply.reduce(empty);
            CollectionAssert.AreEqual(new long[] { 0 }, sum.ToArray<long>());
            CollectionAssert.AreEqual(new long[] { 1 }, product.ToArray<long>());
            Assert.AreEqual("zero-size array to reduction operation add which has no identity",
                Assert.ThrowsExactly<ValueError>(() => np.ufunc.add.reduce(empty, initial: null)).Message);
            Assert.AreEqual("zero-size array to reduction operation multiply which has no identity",
                Assert.ThrowsExactly<ValueError>(() => np.ufunc.multiply.reduce(empty, initial: null)).Message);

            using NDArray signedZero = np.array(new[,] { { -0d, -0d }, { 2d, 3d } });
            using NDArray omitted = np.ufunc.add.reduce(signedZero, axis: 1);
            using NDArray unseeded = np.ufunc.add.reduce(signedZero, axis: 1, initial: null);
            Assert.AreEqual(0L, BitConverter.DoubleToInt64Bits(omitted.GetAtIndex<double>(0)));
            Assert.AreEqual(long.MinValue, BitConverter.DoubleToInt64Bits(unseeded.GetAtIndex<double>(0)));
            Assert.AreEqual(5d, unseeded.GetAtIndex<double>(1));

            using NDArray mask = np.array(new[] { true, true });
            Assert.AreEqual("reduction operation 'add' does not have an identity, so to use a where mask one has to specify 'initial'",
                Assert.ThrowsExactly<ValueError>(() => np.ufunc.add.reduce(signedZero, initial: null, @where: mask)).Message);
        }
    }
}
