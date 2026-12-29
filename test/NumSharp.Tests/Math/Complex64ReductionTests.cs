using System;
using System.Runtime.Intrinsics.X86;

namespace NumSharp.Tests.Math
{
    [TestClass]
    public sealed class Complex64ReductionTests
    {
        [TestMethod]
        public void AccumulateWritesAnExactAliasInPlace()
        {
            using NDArray input = np.array(new Complex64[] { new(1, 2), new(2, -1), new(3, 4), new(-1, -2) });
            Assert.AreSame(input, np.ufunc.add.accumulate(input, axis: 0, @out: input));
            Assert.AreEqual(8, input.dtypesize);
            CollectionAssert.AreEqual(new Complex64[] { new(1, 2), new(3, 1), new(6, 5), new(5, 3) },
                input.ToArray<Complex64>());
        }

        [TestMethod]
        public void AccumulateBuffersAShiftedOverlap()
        {
            using NDArray owner = np.array(new Complex64[] { new(1, 0), new(2, 0), new(3, 0), new(4, 0), new(9, 0) });
            using NDArray input = owner[":4"];
            using NDArray output = owner["1:"];
            Assert.AreSame(output, np.ufunc.multiply.accumulate(input, axis: 0, @out: output));
            CollectionAssert.AreEqual(new Complex64[] { new(1, 0), new(1, 0), new(2, 0), new(6, 0), new(24, 0) },
                owner.ToArray<Complex64>());
        }

        [TestMethod]
        public void ReduceAtKeepsASingleElementsZeroBitsAndGuardedEnd()
        {
            using NDArray owner = np.array(new Complex64[] { new(7, 8), new(1, 2), new(3, 4), new(-0f, -0f) });
            using NDArray input = owner["1:"];
            using NDArray output = np.ufunc.add.reduceat(input, new[] { 0, 2, 2 });
            Assert.AreEqual(8, output.dtypesize);
            Assert.AreEqual(new Complex64(4, 6), output.GetAtIndex<Complex64>(0));
            for (int i = 1; i < 3; i++)
            {
                Complex64 value = output.GetAtIndex<Complex64>(i);
                Assert.AreEqual(int.MinValue, BitConverter.SingleToInt32Bits(value.Real));
                Assert.AreEqual(int.MinValue, BitConverter.SingleToInt32Bits(value.Imaginary));
            }
        }

        [TestMethod]
        [WindowsOnly]
        public void AddScanUsesNumPysNaNOrderForPackedAndOverlappingLines()
        {
            Complex64 first = new(BitConverter.UInt32BitsToSingle(0x7fc00011), 1);
            Complex64 second = new(BitConverter.UInt32BitsToSingle(0xffc00022), 2);
            using NDArray source = np.array(new[] { first, second, new Complex64(3, 4) });
            using NDArray twoValues = source[":2"];
            using NDArray packed = np.cumsum(twoValues);
            using NDArray overlapping = np.cumsum(source);
            using NDArray storage = np.empty(2, dtype: DType.Complex64);
            using NDArray reversed = storage["::-1"];
            Assert.AreSame(reversed, np.cumsum(twoValues, @out: reversed));
            Assert.AreEqual(0xffc00022U, BitConverter.SingleToUInt32Bits(packed.GetAtIndex<Complex64>(1).Real));
            Assert.AreEqual(0x7fc00011U, BitConverter.SingleToUInt32Bits(overlapping.GetAtIndex<Complex64>(1).Real));
            Assert.AreEqual(0x7fc00011U, BitConverter.SingleToUInt32Bits(reversed.ToArray<Complex64>()[1].Real));
        }

        [TestMethod]
        [WindowsOnly]
        public void MultiplyScanChangesFmaGroupingForTwoCells()
        {
            if (!Fma.IsSupported)
                Assert.Inconclusive("This NumPy fixture uses the x64 FMA dispatch.");

            using NDArray source = np.array(new Complex64[] { new(1.1924756f, -1.2498457f), new(1.1453674f, -1.0599693f), new(3, 4) });
            using NDArray twoValues = source[":2"];
            using NDArray packed = np.cumprod(twoValues);
            using NDArray scalar = np.cumprod(source);
            Assert.AreEqual(0xc02c8366U, BitConverter.SingleToUInt32Bits(packed.GetAtIndex<Complex64>(1).Imaginary));
            Assert.AreEqual(0xc02c8367U, BitConverter.SingleToUInt32Bits(scalar.GetAtIndex<Complex64>(1).Imaginary));

            using NDArray overflow = np.array(new Complex64[] { new(3e38f, float.PositiveInfinity), new(2, 2), new(2, 2) });
            using NDArray prefixes = np.cumprod(overflow);
            Assert.AreEqual(new Complex64(float.NegativeInfinity, float.PositiveInfinity), prefixes.GetAtIndex<Complex64>(1));
            Assert.AreEqual(float.NegativeInfinity, prefixes.GetAtIndex<Complex64>(2).Real);
            Assert.IsTrue(float.IsNaN(prefixes.GetAtIndex<Complex64>(2).Imaginary));
        }

        [TestMethod]
        [WindowsOnly]
        public void MultiplyReductionKeepsInputNaNWhenAnotherProductIsInvalid()
        {
            Complex64 nan = new(float.PositiveInfinity, BitConverter.UInt32BitsToSingle(0x7fc00011));
            using NDArray source = np.array(new Complex64[] { default, nan });
            using NDArray whole = np.prod(source);
            using NDArray indexed = np.ufunc.multiply.reduceat(source, new[] { 0 });
            Complex64 total = whole.GetAtIndex<Complex64>(0);
            Complex64 segment = indexed.GetAtIndex<Complex64>(0);
            Assert.AreEqual(0x7fc00011U, BitConverter.SingleToUInt32Bits(total.Real));
            Assert.AreEqual(0x7fc00011U, BitConverter.SingleToUInt32Bits(total.Imaginary));
            Assert.AreEqual(0x7fc00011U, BitConverter.SingleToUInt32Bits(segment.Real));
            Assert.AreEqual(0x7fc00011U, BitConverter.SingleToUInt32Bits(segment.Imaginary));
        }
    }
}
