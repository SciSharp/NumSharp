using System;
using System.Numerics;

namespace NumSharp.Tests.Math
{
    [TestClass]
    public class UfuncAccumulateTests
    {
        [TestMethod]
        public void ArithmeticUsesTheScanAxisAndAccumulatorPromotion()
        {
            using NDArray source = np.array(new sbyte[,] { { 2, 3 }, { 4, 5 } });
            using NDArray reversed = source[":", "::-1"];
            using NDArray sums = np.ufunc.add.accumulate(source);
            using NDArray products = np.ufunc.multiply.accumulate(reversed, axis: new[] { -1 });
            Assert.AreEqual(np.int64, sums.dtype);
            Assert.AreEqual(np.int64, products.dtype);
            CollectionAssert.AreEqual(new long[] { 2, 3, 6, 8 }, sums.ToArray<long>());
            CollectionAssert.AreEqual(new long[] { 3, 6, 5, 20 }, products.ToArray<long>());

            using NDArray unsigned = np.array(new byte[] { 1, 2, 3 });
            using NDArray unsignedSums = np.ufunc.add.accumulate(unsigned, axis: null);
            Assert.AreEqual(np.uint64, unsignedSums.dtype);
            CollectionAssert.AreEqual(new ulong[] { 1, 3, 6 }, unsignedSums.ToArray<ulong>());
            Assert.ThrowsExactly<ValueError>(() => np.ufunc.multiply.accumulate(source, axis: null));
            using NDArray scalar = np.array(1);
            Assert.AreEqual("cannot accumulate on a scalar",
                Assert.ThrowsExactly<TypeError>(() => np.ufunc.add.accumulate(scalar)).Message);
        }

        [TestMethod]
        public void ArithmeticPreservesOverlappingOutputsAndTheirDtype()
        {
            using NDArray source = np.array(new sbyte[] { 0, 1, 2, 3, 4 });
            using NDArray input = source[":-1"];
            using NDArray destination = source["1:"];
            Assert.AreSame(destination, np.ufunc.add.accumulate(input, @out: destination));
            CollectionAssert.AreEqual(new sbyte[] { 0, 0, 1, 3, 6 }, source.ToArray<sbyte>());

            using NDArray wide = np.array(new sbyte[] { 120, 120, 120 });
            using NDArray result = np.empty(new Shape(3), np.bool_);
            Assert.AreSame(result, np.ufunc.multiply.accumulate(wide, @out: result));
            CollectionAssert.AreEqual(new[] { true, true, false }, result.ToArray<bool>());
        }

        [TestMethod]
        public void AccumulatesReversedStridedAndBroadcastInputs()
        {
            using NDArray source = np.array(new[,] { { 5, 1, 4 }, { 6, 8, 2 } });
            using NDArray transposed = source.T;
            using NDArray reversed = transposed["::-1", ":"];
            using NDArray actual = np.ufunc.maximum.accumulate(reversed, axis: new[] { -2 });
            CollectionAssert.AreEqual(new[] { 4, 2, 4, 8, 5, 8 }, actual.ToArray<int>());
            Assert.IsTrue(actual.flags.f_contiguous);

            using NDArray first = source[0, ":"];
            using NDArray broadcast = np.broadcast_to(first, (4, 3));
            using NDArray minimum = np.ufunc.minimum.accumulate(broadcast, axis: -1);
            CollectionAssert.AreEqual(new[] { 5, 1, 1, 5, 1, 1, 5, 1, 1, 5, 1, 1 }, minimum.ToArray<int>());
            Assert.IsTrue(minimum.flags.c_contiguous);
        }

        [TestMethod]
        public void UsesOriginalWidthAndCarriesNaNAndSignedZero()
        {
            double nan = BitConverter.Int64BitsToDouble(unchecked((long)0xfff8000000000123UL));
            using NDArray doubles = np.array(new[] { 0.0, -0.0, nan, 1.0, double.NaN });
            using NDArray maximum = np.ufunc.maximum.accumulate(doubles);
            double[] values = maximum.ToArray<double>();
            Assert.AreEqual(long.MinValue, BitConverter.DoubleToInt64Bits(values[1]));
            for (int i = 2; i < values.Length; i++)
                Assert.AreEqual(BitConverter.DoubleToInt64Bits(nan), BitConverter.DoubleToInt64Bits(values[i]));

            using NDArray halves = np.array(new[] { (Half)0.0, BitConverter.Int16BitsToHalf(short.MinValue), (Half)2 });
            using NDArray minimum = np.ufunc.minimum.accumulate(halves);
            Assert.AreEqual(np.float16, minimum.dtype);
            CollectionAssert.AreEqual(new short[] { 0, 0, 0 }, Array.ConvertAll(minimum.ToArray<Half>(), BitConverter.HalfToInt16Bits));

            using NDArray complex = np.array(new[] { new Complex(2, 1), new Complex(2, 0), new Complex(1, 4) });
            using NDArray complexMaximum = np.ufunc.maximum.accumulate(complex);
            CollectionAssert.AreEqual(new[] { new Complex(2, 1), new Complex(2, 1), new Complex(2, 1) },
                complexMaximum.ToArray<Complex>());
        }

        [TestMethod]
        public void UsesTheResolvedDtypeAndReturnsTheExactOut()
        {
            using NDArray input = np.array(new sbyte[] { 1, 4, -5 });
            using NDArray width = np.ufunc.maximum.accumulate(input, axis: null);
            Assert.AreEqual(np.int8, width.dtype);
            using NDArray output = np.empty(new Shape(3), np.float32);
            Assert.AreSame(output, np.ufunc.minimum.accumulate(input, dtype: np.float16, @out: output));
            CollectionAssert.AreEqual(new[] { 1f, 1f, -5f }, output.ToArray<float>());

            using NDArray self = np.array(new[] { false, true, false });
            Assert.AreSame(self, np.ufunc.maximum.accumulate(self, @out: self));
            CollectionAssert.AreEqual(new[] { false, true, true }, self.ToArray<bool>());
            using NDArray identical = input.view();
            Assert.AreSame(identical, np.ufunc.maximum.accumulate(input, @out: identical));
            CollectionAssert.AreEqual(new sbyte[] { 1, 4, 4 }, input.ToArray<sbyte>());
        }

        [TestMethod]
        public void OverlappingOutputUsesTheOriginalValues()
        {
            using NDArray buffer = np.array(new[] { 4, 1, 7, 2, 9 });
            using NDArray input = buffer[":-1"];
            using NDArray output = buffer["1:"];
            Assert.AreSame(output, np.ufunc.maximum.accumulate(input, @out: output));
            CollectionAssert.AreEqual(new[] { 4, 4, 4, 7, 7 }, buffer.ToArray<int>());

            using NDArray repeated = np.array(new[] { 4, 1, 7 });
            using NDArray window = np.lib.stride_tricks.as_strided(repeated, new Shape(2, 2), new long[] { 4, 4 });
            Assert.AreSame(window, np.ufunc.maximum.accumulate(window, axis: 1, @out: window));
            CollectionAssert.AreEqual(new[] { 4, 1, 7 }, repeated.ToArray<int>());
        }

        [TestMethod]
        public void ValidatesAxesAndOutputAndAcceptsEmptyInputs()
        {
            using NDArray scalar = np.array(1);
            Assert.AreEqual("cannot accumulate on a scalar",
                Assert.ThrowsExactly<TypeError>(() => np.ufunc.minimum.accumulate(scalar, -1)).Message);
            Assert.ThrowsExactly<AxisError>(() => np.ufunc.minimum.accumulate(scalar, new[] { 0 }));

            using NDArray empty = np.empty(new Shape(2, 0), np.uint32);
            using NDArray result = np.ufunc.maximum.accumulate(empty);
            CollectionAssert.AreEqual(new long[] { 2, 0 }, result.shape);
            Assert.AreEqual(np.uint32, result.dtype);
            Assert.AreEqual("accumulate does not allow multiple axes",
                Assert.ThrowsExactly<ValueError>(() => np.ufunc.maximum.accumulate(empty, axis: null)).Message);
            Assert.ThrowsExactly<AxisError>(() => np.ufunc.maximum.accumulate(empty, (0, 3)));
            Assert.AreEqual("accumulate does not allow multiple axes",
                Assert.ThrowsExactly<ValueError>(() => np.ufunc.maximum.accumulate(empty, Array.Empty<int>())).Message);

            using NDArray data = np.array(new[] { 1, 2 });
            using NDArray wrong = np.empty(new Shape(3), np.int32);
            Assert.AreEqual("provided out is the wrong size for the accumulation.",
                Assert.ThrowsExactly<IncorrectShapeException>(() => np.ufunc.maximum.accumulate(data, @out: wrong)).Message);
            wrong.setflags(write: false);
            Assert.AreEqual("output array is read-only",
                Assert.ThrowsExactly<ValueError>(() => np.ufunc.maximum.accumulate(data, axis: 3, @out: wrong)).Message);
        }

        [TestMethod]
        public void AccumulatesAtRanksAboveTheStackScratchLimit()
        {
            long[] dimensions = new long[70];
            Array.Fill(dimensions, 1L);
            dimensions[50] = 3;
            using NDArray values = np.array(new[] { 2, 1, 3 });
            using NDArray input = values.reshape(dimensions);
            using NDArray result = np.ufunc.maximum.accumulate(input, 50);
            CollectionAssert.AreEqual(dimensions, result.shape);
            CollectionAssert.AreEqual(new[] { 2, 2, 3 }, result.ToArray<int>());
        }

        [TestMethod]
        public void TextScansPreserveTheDtypeAndApplyItsMissingValueRule()
        {
            const string text = "another long input spanning the inline cell";
            DType dtype = np.dtypes.StringDType(na_object: double.NaN);
            using NDArray source = np.array(new object[] { "BB", double.NaN, text }, dtype);
            using NDArray minimum = np.ufunc.minimum.accumulate(source);
            CollectionAssert.AreEqual(new[] { "BB", "BB", "BB" },
                new[] { minimum.item(0), minimum.item(1), minimum.item(2) });
            using NDArray maximum = np.ufunc.maximum.accumulate(source);
            Assert.AreEqual(dtype, maximum.dtype);
            Assert.AreEqual("array(['BB', nan, nan], dtype=StringDType(na_object=nan))", maximum.ToString(true));

            using NDArray words = np.array(new[] { "bb", "a", text }, np.dtypes.StringDType());
            Assert.AreSame(words, np.ufunc.maximum.accumulate(words, @out: words));
            CollectionAssert.AreEqual(new[] { "", "a", text },
                new[] { words.item(0), words.item(1), words.item(2) });
        }

        [TestMethod]
        public void FixedWidthTextNeedsAnExplicitNumericLoop()
        {
            using NDArray source = np.array(new[] { "2", "1", "4" }, np.dtype("U3"));
            Assert.ThrowsExactly<UFuncNoLoopError>(() => np.ufunc.maximum.accumulate(source));
            using NDArray result = np.ufunc.maximum.accumulate(source, dtype: np.int64);
            CollectionAssert.AreEqual(new long[] { 2, 2, 4 }, result.ToArray<long>());

            using NDArray output = np.array(new[] { "x", "x", "x" }, np.dtype("U3"));
            Assert.AreEqual("invalid literal for int() with base 10: np.str_('x')", Assert.ThrowsExactly<ValueError>(
                () => np.ufunc.maximum.accumulate(source, dtype: np.int64, @out: output)).Message);
        }

        [TestMethod]
        public void StringComparisonErrorFinishesLanesAndDiscardsOverlappingOutput()
        {
            DType dtype = np.dtypes.StringDType(na_object: null);
            using NDArray input = np.array(new object[,]
            {
                { "b", null, "a", "x", "q" },
                { "z", "f", "a", "k", "r" }
            }, dtype);
            using NDArray output = np.full(new Shape(2, 5), "OLD", dtype);
            Assert.AreEqual("Cannot compare null that is not a nan-like value", Assert.ThrowsExactly<ValueError>(
                () => np.ufunc.maximum.accumulate(input, axis: -1, @out: output)).Message);
            Assert.AreEqual("b", output.item(0, 1));
            Assert.AreEqual("x", output.item(0, 4));
            Assert.AreEqual("z", output.item(1, 4));

            using NDArray baseArray = np.array(new object[] { "b", null, "a", "x", "q", "end" }, dtype);
            using NDArray src = baseArray[":-1"];
            using NDArray dst = baseArray["1:"];
            Assert.ThrowsExactly<ValueError>(() => np.ufunc.minimum.accumulate(src, @out: dst));
            CollectionAssert.AreEqual(new object[] { "b", null, "a", "x", "q", "end" },
                new[] { baseArray.item(0), baseArray.item(1), baseArray.item(2), baseArray.item(3), baseArray.item(4), baseArray.item(5) });
        }

        [TestMethod]
        public void WrapsTheResultOfAMatrixInput()
        {
            using NDArray values = np.array(new[,] { { 2, 1 }, { 1, 2 } });
            using NDMatrix matrix = np.asmatrix(values);
            using NDArray result = np.ufunc.maximum.accumulate(matrix);
            Assert.IsInstanceOfType<NDMatrix>(result);
            CollectionAssert.AreEqual(new[] { 2, 1, 2, 2 }, result.ToArray<int>());
        }
    }
}
