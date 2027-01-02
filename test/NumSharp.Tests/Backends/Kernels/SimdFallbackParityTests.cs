using System;
using System.Linq;
using System.Numerics;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Backends.Kernels
{
    // Run under the default JIT, DOTNET_EnableAVX=0 and DOTNET_EnableHWIntrinsic=0.
    [TestClass]
    public class SimdFallbackParityTests
    {
        [TestMethod]
        public void PairwiseTreeStillAppliesWhenThereIsNoHardwareVector()
        {
            // NumPy 2.5.4, np.resize([1e20, 1, -1e20, 7, 2, -3, 8, 11], 136).
            // Real pairwise leaves use eight accumulators. Complex leaves use four per part.
            double[] basis = { 1e20, 1, -1e20, 7, 2, -3, 8, 11 };
            var values = Enumerable.Range(0, 136).Select(i => basis[i % 8]).ToArray();
            using var real = np.array(values);
            using var single = real.astype(np.float32);
            using var complex = real.astype(NPTypeCode.Complex);
            using var sum64 = np.nansum(real);
            using var sum32 = np.nansum(single);
            using var mean = np.mean(real);
            using var complexMean = np.mean(complex);
            Assert.AreEqual(306d, sum64.GetAtIndex<double>(0));
            Assert.AreEqual(306f, sum32.GetAtIndex<float>(0));
            Assert.AreEqual(2.25, mean.GetAtIndex<double>(0));
            Assert.AreEqual(Complex.Zero, complexMean.GetAtIndex<Complex>(0));
        }

        [TestMethod]
        public void ScalarShiftAndDirectPolynomialCallsCanUseScalarLoops()
        {
            using var signed = np.array(new sbyte[] { -128, -1, 1, 127 });
            using var shifted = np.left_shift(signed, 2);
            CollectionAssert.AreEqual(new sbyte[] { 0, -4, 4, -4 }, shifted.ToArray<sbyte>());
            using var coefficients = np.array(new[] { 1d, 2d, 3d });
            using var companion = np.polynomial.legendre.legcompanion(coefficients);
            Assert.AreEqual(0.19245008972987543, companion.GetAtIndex<double>(1), 1e-15);
            using var weight = np.polynomial.chebyshev.chebweight(.25);
            Assert.AreEqual(1.0327955589886444, weight.GetAtIndex<double>(0), 1e-15);
        }

        [TestMethod]
        public void SquarePreservesTheSignAndPayloadOfAnImaginaryNaN()
        {
            // np.square(z).view(np.uint64), both signs and a pair with different NaNs.
            const ulong positive = 0x7ff800000000000a;
            const ulong negative = 0xfff8000000000014;
            var first = BitConverter.UInt64BitsToDouble(positive);
            var second = BitConverter.UInt64BitsToDouble(negative);
            using var input = np.array(new[]
            {
                new Complex(1, first), new Complex(-1, second),
                new Complex(first, second), new Complex(second, first)
            });
            using var squared = np.square(input);
            var bits = new ulong[8];
            Buffer.BlockCopy(squared.tobytes(), 0, bits, 0, bits.Length * sizeof(ulong));
            CollectionAssert.AreEqual(new[] { positive, positive, negative, negative, positive, positive, negative, negative }, bits);
        }
    }
}
