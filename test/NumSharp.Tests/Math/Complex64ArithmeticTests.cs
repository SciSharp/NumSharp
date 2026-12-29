using System;
using System.Numerics;
using System.Runtime.InteropServices;
using NumSharp.Backends.Iteration;

namespace NumSharp.Tests.Math
{
    [TestClass]
    public class Complex64ArithmeticTests
    {
        [TestMethod]
        public void ExponentialPreservesComplex64AndHandlesSignedZeroAndNonfiniteComponents()
        {
            using NDArray input = np.array(new[]
            {
                new Complex64(0f, -0f), new Complex64(1f, 2f),
                new Complex64(float.PositiveInfinity, 0f), new Complex64(-101f, 0f),
            });
            using NDArray result = np.exp(input);
            Assert.AreSame(DType.Complex64, result.dtype);
            Complex64 zero = result.GetAtIndex<Complex64>(0);
            Assert.AreEqual(1f, zero.Real);
            Assert.AreEqual(int.MinValue, BitConverter.SingleToInt32Bits(zero.Imaginary));
            Complex64 finite = result.GetAtIndex<Complex64>(1);
            Assert.AreEqual(-1.1312044f, finite.Real, 0.0000005f);
            Assert.AreEqual(2.4717267f, finite.Imaginary, 0.000001f);
            Assert.AreEqual(new Complex64(float.PositiveInfinity, 0f), result.GetAtIndex<Complex64>(2));
            Assert.AreEqual(10, BitConverter.SingleToInt32Bits(result.GetAtIndex<Complex64>(3).Real));

            using NDArray output = np.full(4, new Complex64(-1f, -1f), dtype: DType.Complex64);
            using NDArray mask = np.array(new[] { true, false, true, true });
            using NDArray reversed = input["::-1"];
            Assert.AreSame(output, np.exp(reversed, @out: output, where: mask));
            Assert.AreEqual(new Complex64(-1f, -1f), output.GetAtIndex<Complex64>(1));
            Assert.AreEqual(finite, output.GetAtIndex<Complex64>(2));
        }

        [TestMethod]
        public void FusedAndEagerUnaryOperationsKeepThePromotedWidth()
        {
            using NDArray input = np.array(new[] { 0f, 1f });
            NDExpr promoted = NDExpr.Input(0) + Complex.ImaginaryOne;
            NDArray[] operands = { input };

            using NDArray magnitude = np.evaluate(NDExpr.Abs(promoted), operands);
            using NDArray real = np.evaluate(NDExpr.Real(promoted), operands);
            using NDArray imag = np.evaluate(NDExpr.Imag(promoted), operands);
            using NDArray angle = np.evaluate(NDExpr.Angle(promoted), operands);
            Assert.AreSame(DType.Single, magnitude.dtype);
            Assert.AreSame(DType.Single, real.dtype);
            Assert.AreSame(DType.Single, imag.dtype);
            Assert.AreSame(DType.Single, angle.dtype);
            Assert.AreEqual(1f, magnitude.GetAtIndex<float>(0));
            Assert.AreEqual(1.4142135f, magnitude.GetAtIndex<float>(1), 0.0000002f);
            CollectionAssert.AreEqual(new[] { 0f, 1f }, real.ToArray<float>());
            CollectionAssert.AreEqual(new[] { 1f, 1f }, imag.ToArray<float>());
            Assert.AreEqual(1.5707964f, angle.GetAtIndex<float>(0), 0.0000002f);
            Assert.AreEqual(0.7853982f, angle.GetAtIndex<float>(1), 0.0000002f);

            using NDArray actual = np.evaluate(NDExpr.Sin(promoted), operands);
            using NDArray complex = np.evaluate(promoted, operands);
            using NDArray eager = np.sin(complex);
            Assert.AreSame(DType.Complex64, actual.dtype);
            Assert.AreSame(DType.Complex64, eager.dtype);
            CollectionAssert.AreEqual(eager.tobytes(), actual.tobytes());
            Assert.AreEqual(1.2984576f, actual.GetAtIndex<Complex64>(1).Real, 0.0000003f);
            Assert.AreEqual(0.6349639f, actual.GetAtIndex<Complex64>(1).Imaginary, 0.0000003f);
        }

        [TestMethod]
        public void WeakComplexUsesTheFloat32OperandWidth()
        {
            using NDArray real = np.array(new float[] { .1f, 3.25f });
            using NDArray weak = new Complex(.2, -.3);
            using NDArray strong = new Complex64(.2f, -.3f);
            using NDArray sum = np.add(real, weak);
            using NDArray difference = np.subtract(strong, real);
            Assert.AreSame(DType.Complex64, sum.dtype);
            Assert.AreSame(DType.Complex64, difference.dtype);
            CollectionAssert.AreEqual(new[] { new Complex64(.3f, -.3f), new Complex64(3.45f, -.3f) },
                sum.ToArray<Complex64>());
            CollectionAssert.AreEqual(new[] { new Complex64(.1f, -.3f), new Complex64(-3.05f, -.3f) },
                difference.ToArray<Complex64>());
        }

        [TestMethod]
        [WindowsOnly]
        public void EagerAndFusedComplex64MultiplyUseTheSameContraction()
        {
            if (RuntimeInformation.ProcessArchitecture != Architecture.X64)
                Assert.Inconclusive("The fixture records NumPy's Windows x64 complex multiplication.");
            Complex64 left = new(BitConverter.UInt32BitsToSingle(0xbf136df3), BitConverter.UInt32BitsToSingle(0x3f4adc95));
            Complex64 right = new(BitConverter.UInt32BitsToSingle(0xbc6a0464), BitConverter.UInt32BitsToSingle(0x3eb4b055));
            using NDArray a = np.array(new[] { left, left });
            using NDArray b = np.array(new[] { right, right });
            using NDArray zero = np.zeros(2, DType.Complex64);
            using NDArray product = np.multiply(a, b);
            using NDArray eager = np.add(product, zero);
            using NDArray fused = np.evaluate(NDExpr.Input(0) * NDExpr.Input(1) + NDExpr.Input(2), new[] { a, b, zero });
            Assert.AreEqual(0xbe5bb4c8u, BitConverter.SingleToUInt32Bits(eager.GetAtIndex<Complex64>(0).Imaginary));
            CollectionAssert.AreEqual(eager.tobytes(), fused.tobytes());
        }

        [TestMethod]
        [WindowsOnly]
        public void Complex64MultiplyPreservesInvalidCrossProductNaNSign()
        {
            if (RuntimeInformation.ProcessArchitecture != Architecture.X64)
                Assert.Inconclusive("The fixture records NumPy's Windows x64 complex multiplication.");
            using NDArray zero = np.zeros(2, DType.Complex64);
            using NDArray reversed = zero["::-1"];
            using NDArray infinity = np.array(new[] { new Complex64(0f, float.PositiveInfinity) });
            using NDArray contiguousResult = np.multiply(zero, infinity);
            using NDArray reversedResult = np.multiply(reversed, infinity);
            uint[] expected = { 0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000 };
            using NDArray contiguousBits = contiguousResult.view(DType.UInt32);
            using NDArray reversedBits = reversedResult.view(DType.UInt32);
            CollectionAssert.AreEqual(expected, contiguousBits.ToArray<uint>());
            CollectionAssert.AreEqual(expected, reversedBits.ToArray<uint>());
        }

        [TestMethod]
        public void Complex64MaskedMultiplyComputesNarrowBeforeStoringIntoWideOutput()
        {
            using NDArray a = np.array(new[] { new Complex64(1, 2), new Complex64(3, -4), new Complex64(-5, -1) });
            using NDArray b = np.array(new[] { new Complex64(2, -3), new Complex64(3, 1), new Complex64(7, 1) });
            using NDArray mask = np.array(new[] { true, false, true });
            using NDArray owner = np.full(6, new Complex(-9, 3));
            using NDArray output = owner["5:0:-2"];
            Assert.AreSame(output, np.multiply(a, b, @out: output, where: mask));
            CollectionAssert.AreEqual(new[] { new Complex(8, 1), new Complex(-9, 3), new Complex(-34, -12) },
                output.ToArray<Complex>());
            Assert.AreEqual(new Complex(-9, 3), owner.GetAtIndex<Complex>(2));
        }

        [TestMethod]
        public void Complex64WeakIntegerRoundsThroughDoubleInsteadOfTheTypedArrayCast()
        {
            const long wide = (1L << 60) + (1L << 36) + 1;
            using NDArray zero = np.zeros(1, DType.Complex64);
            using NDArray weak = wide;
            using NDArray sum = np.add(zero, weak);
            using NDArray strong = np.array(new[] { wide });
            using NDArray typedCast = strong.astype(DType.Complex64);
            Assert.AreEqual(0x5D800000, BitConverter.SingleToInt32Bits(sum.GetAtIndex<Complex64>(0).Real));
            Assert.AreEqual(0x5D800001, BitConverter.SingleToInt32Bits(typedCast.GetAtIndex<Complex64>(0).Real));
        }

        [TestMethod]
        public void MagnitudeFollowsNumPyForReversedInputAndForwardOrReversedOutput()
        {
            using NDArray owner = np.full(3, new Complex64(.1f, .2f), dtype: DType.Complex64);
            using NDArray input = owner["::-1"];
            using NDArray forward = np.abs(input);
            using NDArray storage = np.empty(3, DType.Single);
            using NDArray reverse = storage["::-1"];
            Assert.AreSame(reverse, np.abs(input, @out: reverse));
            Assert.AreEqual(0x3E64F92E, BitConverter.SingleToInt32Bits(forward.GetAtIndex<float>(0)));
            Assert.AreEqual(0x3E64F92F, BitConverter.SingleToInt32Bits(reverse.GetAtIndex<float>(0)));
            using NDArray mask = np.array(new[] { true, false, true });
            Assert.AreSame(reverse, np.abs(input, @out: reverse, where: mask));
            Assert.AreEqual(0x3E64F92E, BitConverter.SingleToInt32Bits(reverse.GetAtIndex<float>(0)));
            Assert.AreEqual(0x3E64F92F, BitConverter.SingleToInt32Bits(reverse.GetAtIndex<float>(1)));
        }

        [TestMethod]
        public void Complex64MultiplyMatchesNumPyAcrossTheVectorBoundary()
        {
            using NDArray a = np.array(new[]
            {
                new Complex64(.1f, .2f), new Complex64(2.71f, -3.14f), new Complex64(.7f, .13f),
                new Complex64(-.17f, .29f), new Complex64(.1234567f, 2.34f),
            });
            using NDArray b = np.array(new[]
            {
                new Complex64(.3f, .4f), new Complex64(7.12f, 4.11f), new Complex64(-.6f, .46f),
                new Complex64(-.31f, -.1f), new Complex64(.3f, .9f),
            });
            using NDArray result = np.multiply(a, b);
            CollectionAssert.AreEqual(
                Convert.FromHexString("CECC4CBDCDCCCC3D6ACD0042CB7F33C159A8F5BE23DB793E5452A73D984C95BDE46904C00C28503F"),
                result.tobytes());
        }

        [TestMethod]
        public void Complex64OverlapCopiesInputsAndAdditionPicksTheRightNaN()
        {
            using NDArray owner = np.array(new[]
            {
                new Complex64(0, 0), new Complex64(BitConverter.Int32BitsToSingle(0x7FC00021), 0),
                new Complex64(2, 0), new Complex64(3, 0), new Complex64(4, 0), new Complex64(5, 0),
            });
            using NDArray lhs = owner[":5"];
            using NDArray rhs = np.full(5, new Complex64(10, 0), dtype: DType.Complex64);
            rhs.SetAtIndex(new Complex64(BitConverter.Int32BitsToSingle(unchecked((int)0xFFC00022)), 0), 1);
            using NDArray result = np.add(lhs, rhs);
            Assert.AreEqual(unchecked((int)0xFFC00022), BitConverter.SingleToInt32Bits(result.GetAtIndex<Complex64>(1).Real));

            using NDArray output = owner["1:"];
            Assert.AreSame(output, np.add(lhs, rhs, @out: output));
            CollectionAssert.AreEqual(result.tobytes(), output.tobytes());
        }

        [TestMethod]
        public void EffectiveReversedStridesSelectScalarMultiplicationWithForwardMask()
        {
            using NDArray a = np.full(5, ComplexFromBits(0x3DD1855B, 0xBD58157C), dtype: DType.Complex64);
            using NDArray b = np.full(5, ComplexFromBits(0x3F414053, 0xBFD2D9CE), dtype: DType.Complex64);
            using NDArray left = a["::-1"];
            using NDArray right = b["::-1"];
            using NDArray owner = np.empty(5, DType.Complex64);
            using NDArray output = owner["::-1"];
            using NDArray forward = np.multiply(left, right);
            bool hasX86Fma = System.Runtime.Intrinsics.X86.Fma.IsSupported;
            bool hasArmFma = System.Runtime.Intrinsics.Arm.AdvSimd.Arm64.IsSupported;
            bool windowsX64 = OperatingSystem.IsWindows() && RuntimeInformation.ProcessArchitecture == Architecture.X64;
            bool packedContracts = hasX86Fma || hasArmFma || windowsX64;
            uint scalarReal = OperatingSystem.IsWindows() && (hasX86Fma || windowsX64) ? 0xBC1E7A49 : 0xBC1E7A48;
            uint packedReal = packedContracts ? 0xBC1E7A49 : 0xBC1E7A48;
            uint packedImaginary = packedContracts ? 0xBE555947 : 0xBE555946;
            Assert.AreEqual(ComplexFromBits(scalarReal, 0xBE555946), forward.GetAtIndex<Complex64>(0));
            Assert.AreSame(output, np.multiply(left, right, @out: output));
            Assert.AreEqual(ComplexFromBits(packedReal, packedImaginary), output.GetAtIndex<Complex64>(0));
            using NDArray mask = np.array(new[] { true, true, false, true, true });
            Assert.AreSame(output, np.multiply(left, right, @out: output, where: mask));
            Assert.AreEqual(ComplexFromBits(scalarReal, 0xBE555946), output.GetAtIndex<Complex64>(0));
            Assert.AreEqual(ComplexFromBits(packedReal, packedImaginary), output.GetAtIndex<Complex64>(2));
        }

        [TestMethod]
        public void Complex64ArithmeticPreservesCompetingNaNPayloads()
        {
            using NDArray a = np.full(5, ComplexFromBits(0xFFC00011, 0x3F800000), dtype: DType.Complex64);
            using NDArray b = np.full(5, ComplexFromBits(0x7FC00021, 0xFFC00022), dtype: DType.Complex64);
            using NDArray left = a["::-1"];
            using NDArray right = b["::-1"];
            using NDArray sum = np.add(a, b);
            using NDArray reversedSum = np.add(left, right);
            using NDArray product = np.multiply(a, b);
            using NDArray reversedProduct = np.multiply(left, right);
            using NDArray quotient = np.divide(a, b);
            AssertComplexBits(0x7FC00021, 0xFFC00022, sum);
            AssertComplexBits(0xFFC00011, 0xFFC00022, reversedSum);
            AssertComplexBits(0xFFC00011, 0xFFC00011, product);
            AssertComplexBits(0x7FC00021, 0x7FC00021, reversedProduct);
            AssertComplexBits(0x7FC00021, 0x7FC00021, quotient);
        }

        private static Complex64 ComplexFromBits(uint real, uint imaginary)
            => new(BitConverter.UInt32BitsToSingle(real), BitConverter.UInt32BitsToSingle(imaginary));

        private static void AssertComplexBits(uint real, uint imaginary, NDArray array)
        {
            foreach (Complex64 value in array.ToArray<Complex64>())
            {
                Assert.AreEqual(real, BitConverter.SingleToUInt32Bits(value.Real));
                Assert.AreEqual(imaginary, BitConverter.SingleToUInt32Bits(value.Imaginary));
            }
        }
    }
}
