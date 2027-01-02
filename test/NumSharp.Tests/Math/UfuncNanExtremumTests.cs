using System;

namespace NumSharp.Tests.Math
{
    [TestClass]
    public class UfuncNanExtremumTests
    {
        [TestMethod]
        public void NaNSkippingReductionsKeepNaNOnlyUntilANumberArrives()
        {
            using NDArray input = np.array(new[,] { { double.NaN, 2, double.NaN, -1 }, { double.NaN, double.NaN, 4, 0 } });
            using NDArray maximum = np.ufunc.fmax.reduce(input, axis: 1);
            using NDArray minimum = np.ufunc.fmin.reduce(input, axis: -1);
            CollectionAssert.AreEqual(new[] { 2.0, 4.0 }, maximum.ToArray<double>());
            CollectionAssert.AreEqual(new[] { -1.0, 0.0 }, minimum.ToArray<double>());

            using NDArray scan = np.ufunc.fmin.accumulate(input, axis: new[] { 1 });
            CollectionAssert.AreEqual(new[] { double.NaN, 2, 2, -1, double.NaN, double.NaN, 4, 0 }, scan.ToArray<double>());

            using NDArray segments = np.ufunc.fmax.reduceat(input, new[] { 0, 2, 2, 1 }, axis: 1);
            CollectionAssert.AreEqual(new[] { 2, double.NaN, double.NaN, 2, double.NaN, 4, 4, 4 }, segments.ToArray<double>());
        }

        [TestMethod]
        public void CombinesInitialWithMaskAndNumericLoopDtype()
        {
            using NDArray input = np.array(new[,] { { double.NaN, 2, double.NaN, -1 }, { double.NaN, double.NaN, 4, 0 } });
            using NDArray mask = np.array(new[] { true, false, true, false });
            using NDArray output = np.empty(new Shape(2), np.float64);
            Assert.AreSame(output, np.ufunc.fmax.reduce(input, 1, np.float32, output, initial: 3, @where: mask));
            CollectionAssert.AreEqual(new[] { 3d, 4d }, output.ToArray<double>());
            Assert.AreEqual("reduction operation 'fmin' does not have an identity, so to use a where mask one has to specify 'initial'",
                Assert.ThrowsExactly<ValueError>(() => np.ufunc.fmin.reduce(input, 1, @where: mask)).Message);
        }

        [TestMethod]
        public void TextLoopRefusalsNameTheRequestedUfunc()
        {
            using NDArray numeric = np.array(new[] { 1, 2 });
            UFuncNoLoopError maxError = Assert.ThrowsExactly<UFuncNoLoopError>(
                () => np.ufunc.fmax.reduce(numeric, dtype: np.dtype("U")));
            StringAssert.StartsWith(maxError.Message, "ufunc 'fmax' did not contain a loop");

            using NDArray text = np.array(new[] { "1", "2" }, np.dtypes.StringDType());
            UFuncNoLoopError minError = Assert.ThrowsExactly<UFuncNoLoopError>(
                () => np.ufunc.fmin.reduce(text, dtype: np.int32));
            StringAssert.StartsWith(minError.Message, "ufunc 'fmin' did not contain a loop");
        }

        [TestMethod]
        public void SupportsHalfAndIntegerExtremaAndReportsEmptyReduction()
        {
            using NDArray input = np.array(new[] { Half.NaN, (Half)2, Half.NaN, (Half)1 });
            using NDArray scan = np.ufunc.fmax.accumulate(input);
            Assert.AreEqual(np.float16, scan.dtype);
            CollectionAssert.AreEqual(new[] { Half.NaN, (Half)2, (Half)2, (Half)2 }, scan.ToArray<Half>());

            using NDArray integers = np.array(new sbyte[] { -2, 3, -1, 4 });
            using NDArray segments = np.ufunc.fmin.reduceat(integers, new[] { 0, 1 });
            Assert.AreEqual(np.int8, segments.dtype);
            CollectionAssert.AreEqual(new sbyte[] { -2, -1 }, segments.ToArray<sbyte>());

            using NDArray empty = np.empty(new Shape(0, 3));
            Assert.AreEqual("zero-size array to reduction operation fmax which has no identity",
                Assert.ThrowsExactly<ValueError>(() => np.ufunc.fmax.reduce(empty)).Message);
        }
    }
}
