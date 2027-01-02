using System;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Math
{
    [TestClass]
    public class UfuncOrderedFoldTests
    {
        [TestMethod]
        public void LdexpRejectsUniformFoldMethodsAfterIndexValidation()
        {
            using NDArray input = np.array(new int[] { 1, 2, 3 });
            TypeError accumulate = Assert.ThrowsExactly<TypeError>(() => np.ufunc.ldexp.accumulate(input));
            Assert.AreEqual("the resolved dtypes are not compatible with ldexp.accumulate. Resolved (dtype('float64'), dtype('int32'), dtype('float64'))",
                accumulate.Message);
            TypeError reduceat = Assert.ThrowsExactly<TypeError>(() => np.ufunc.ldexp.reduceat(input, new int[] { 1 }));
            Assert.AreEqual("the resolved dtypes are not compatible with ldexp.reduceat. Resolved (dtype('float64'), dtype('int32'), dtype('float64'))",
                reduceat.Message);
            IndexError bounds = Assert.ThrowsExactly<IndexError>(() => np.ufunc.ldexp.reduceat(input, new int[] { -1 }));
            Assert.AreEqual("index -1 out-of-bounds in ldexp.reduceat [0, 3)", bounds.Message);
        }

        [TestMethod]
        public void LdexpDiscardsAnOverlappingOutputWhenTheLoopRaises()
        {
            using NDArray input = np.array(new int[] { 1024, 2 });
            using NDArray output = input["0:1"];
            using NDArray scalar = output.reshape(Shape.Scalar);
            using IDisposable policy = np.errstate(over: "raise");
            FloatingPointError error = Assert.ThrowsExactly<FloatingPointError>(() => np.ufunc.ldexp.reduce(input, @out: scalar, initial: 1));
            Assert.AreEqual("overflow encountered in reduce", error.Message);
            Assert.AreEqual(1024, input.GetAtIndex<int>(0));

            using NDArray mantissa = np.array(new double[] { 1, 2 });
            using NDArray reversed = mantissa["::-1"];
            using NDArray outer = reversed.reshape(2, 1);
            using NDArray exponent = np.array(new int[] { 1024 });
            Assert.AreEqual("overflow encountered in ldexp", Assert.ThrowsExactly<FloatingPointError>(
                () => np.ufunc.ldexp.outer(mantissa, exponent, @out: outer)).Message);
            CollectionAssert.AreEqual(new double[] { 1, 2 }, mantissa.ToArray<double>());
        }

        [TestMethod]
        public void LdexpIdentifiesReductionInitializationAndOverlapWritebackCasts()
        {
            using NDArray input = np.array(new int[] { 1022, 0 });
            using NDArray output = input["0:1"];
            using NDArray scalar = output.reshape(Shape.Scalar);
            using NDArray half = np.empty(Shape.Scalar, DType.Half);
            using IDisposable policy = np.errstate(all: "raise");
            Assert.AreEqual("invalid value encountered in cast", Assert.ThrowsExactly<FloatingPointError>(
                () => np.ufunc.ldexp.reduce(input, @out: scalar, initial: 1)).Message);
            Assert.AreEqual(int.MinValue, input.GetAtIndex<int>(0));
            Assert.AreEqual("overflow encountered in cast", Assert.ThrowsExactly<FloatingPointError>(
                () => np.ufunc.ldexp.reduce(input, dtype: DType.Single, @out: half, initial: 65536f)).Message);
            Assert.IsTrue(Half.IsPositiveInfinity(half.GetAtIndex<Half>(0)));
        }

        [TestMethod]
        public void LdexpRetainsTheExactLongDoubleLoopClass()
        {
            (DType left, DType right, DType output) = np.ufunc.ldexp.resolve_dtypes((np.dtype("g"), np.dtype("i"), null), casting: "no");
            Assert.AreSame(DTypeRegistry.LongDouble, left.Meta);
            Assert.AreSame(DTypeRegistry.CInt, right.Meta);
            Assert.AreSame(DTypeRegistry.LongDouble, output.Meta);
        }

        [TestMethod]
        public void TemporalDivisionKeepsTheFloatingPrecisionOfTheDivisor()
        {
            DType delta = np.dtype("m8[D]");
            using NDArray input = np.array(new double[] { 9, 2.5 });
            using NDArray output = np.empty(Shape.Scalar, delta);
            using NDArray ticks = output.view(DType.Int64);

            Assert.AreSame(output, np.ufunc.true_divide.reduce(input, @out: output));
            Assert.AreEqual(3L, ticks.GetAtIndex<long>(0));
            Assert.AreSame(output, np.ufunc.floor_divide.reduce(input, @out: output));
            Assert.AreEqual(3L, ticks.GetAtIndex<long>(0));
        }

        [TestMethod]
        public void TemporalDivisionReportsTheStatusOfTheSelectedLoop()
        {
            using IDisposable policy = np.errstate(all: "raise");
            using NDArray output = np.empty(Shape.Scalar, np.dtype("m8[D]"));
            using NDArray tiny = np.array(new double[] { 9, 1e-19 });
            using NDArray zero = NDArray.Scalar(0L);
            using NDArray zeros = np.broadcast_to(zero, new Shape(3));

            Assert.AreEqual("invalid value encountered in reduce",
                Assert.ThrowsExactly<FloatingPointError>(() => np.ufunc.true_divide.reduce(tiny, @out: output)).Message);
            Assert.AreEqual("divide by zero encountered in reduce",
                Assert.ThrowsExactly<FloatingPointError>(() => np.ufunc.true_divide.reduce(zeros, @out: output)).Message);
        }

        [TestMethod]
        public void TemporalSubtractionOverflowLeavesOtherReductionLinesIntact()
        {
            DType delta = np.dtype("m8[D]");
            using NDArray ticks = np.array(new long[,] { { long.MinValue + 1, 1 }, { 9, 2 } });
            using NDArray input = ticks.view(delta);
            using NDArray output = np.empty(2, delta);
            using NDArray outputTicks = output.view(DType.Int64);

            OverflowError error = Assert.ThrowsExactly<OverflowError>(
                () => np.ufunc.subtract.reduce(input, axis: 1, @out: output));
            Assert.AreEqual("Overflow in timedelta64 - timedelta64 subtraction", error.Message);
            CollectionAssert.AreEqual(new long[] { long.MinValue + 1, 7 }, outputTicks.ToArray<long>());
        }

        [TestMethod]
        public void Complex64PowerRoundsAtEachUnfusedMultiply()
        {
            using NDArray input = np.array(new Complex64[] { new(1.556191f, -0.021921825f), new(6, 0) });
            using NDArray output = np.ufunc.power.reduce(input);
            Assert.AreEqual(new Complex64(14.160639f, -1.1996512f), output.GetAtIndex<Complex64>(0));
        }

        [TestMethod]
        public void NegativeIntegerPowerKeepsTheCompletedDisjointOutput()
        {
            using NDArray input = np.array(new long[] { 2, 3, -1, 2, 4, 2 });
            using NDArray scalar = np.empty(Shape.Scalar, DType.Int64);
            using NDArray segments = np.empty(2, DType.Int64);
            Assert.ThrowsExactly<ValueError>(() => np.ufunc.power.reduce(input, @out: scalar));
            Assert.AreEqual(8L, scalar.GetAtIndex<long>(0));
            Assert.ThrowsExactly<ValueError>(() => np.ufunc.power.reduceat(input, new int[] { 0, 4 }, @out: segments));
            CollectionAssert.AreEqual(new long[] { 8, 16 }, segments.ToArray<long>());

            using NDArray rows = np.array(new long[,] { { 2, 3, -1, 2 }, { 2, 1, 2, 1 } });
            using NDArray scan = np.full(rows.Shape, 99L);
            Assert.ThrowsExactly<ValueError>(() => np.ufunc.power.accumulate(rows, axis: 1, @out: scan));
            CollectionAssert.AreEqual(new long[] { 2, 8, 99, 99, 2, 2, 4, 4 }, scan.ToArray<long>());
        }

        [TestMethod]
        public void ReduceCanWriteIntoASelectedInputRow()
        {
            using NDArray input = np.array(new short[,] { { 8, 99, 1 }, { 2, 1, -3 } });
            using NDArray output = input["0, :"];

            Assert.AreSame(output, np.ufunc.subtract.reduce(input, @out: output));
            CollectionAssert.AreEqual(new short[] { 6, 98, 4, 2, 1, -3 }, input.ToArray<short>());
        }

        [TestMethod]
        public void AccumulateUsesTheOriginalOperandsWhenOutputOverlaps()
        {
            using NDArray owner = np.array(new short[] { 64, 2, 2, 2, 0 });
            using NDArray input = owner["0:4"];
            using NDArray output = owner["1:5"];

            Assert.AreSame(output, np.ufunc.floor_divide.accumulate(input, @out: output));
            CollectionAssert.AreEqual(new short[] { 64, 64, 32, 16, 8 }, owner.ToArray<short>());
        }

        [TestMethod]
        public void ReduceAtUsesTheOriginalSegmentsWhenOutputOverlaps()
        {
            using NDArray input = np.array(new short[] { 10, 3, 7, 2 });
            using NDArray output = input["1:3"];

            Assert.AreSame(output, np.ufunc.subtract.reduceat(input, new int[] { 0, 2 }, @out: output));
            CollectionAssert.AreEqual(new short[] { 10, 7, 5, 2 }, input.ToArray<short>());
        }

        [TestMethod]
        public void ReduceCastsTheAccumulatorBackAtBufferBoundaries()
        {
            using NDArray input = np.full(64, 0.25);
            input.SetAtIndex(300.75, 0);
            using NDArray output = np.empty(Shape.Scalar, DType.SByte);
            long previous = np.setbufsize(16);
            try
            {
                Assert.AreSame(output, np.ufunc.subtract.reduce(input, dtype: DType.Double, @out: output));
                Assert.AreEqual((sbyte)28, output.GetAtIndex<sbyte>(0));
            }
            finally
            {
                np.setbufsize(previous);
            }
        }

        [TestMethod]
        public void OverlappingCastOutputIsWrittenAfterTheCompleteReduction()
        {
            using NDArray input = np.full(64, 0.25);
            input.SetAtIndex(300.75, 0);
            using NDArray bytes = input.view(DType.SByte);
            using NDArray first = bytes["0:1"];
            using NDArray output = first.reshape(Shape.Scalar);
            long previous = np.setbufsize(16);
            try
            {
                Assert.AreSame(output, np.ufunc.subtract.reduce(input, dtype: DType.Double, @out: output));
                Assert.AreEqual((sbyte)29, output.GetAtIndex<sbyte>(0));
            }
            finally
            {
                np.setbufsize(previous);
            }
        }
    }
}
