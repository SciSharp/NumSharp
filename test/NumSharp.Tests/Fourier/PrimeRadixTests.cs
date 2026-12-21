using System;
using System.Linq;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using NumSharp.Fourier;

namespace NumSharp.Tests.Fourier;

[TestClass]
public class PrimeRadixTests
{
    [TestMethod]
    public unsafe void RadixGatesCheckTheWholeSourceBeforeWriting()
    {
        const int prime = 79;
        var data = new double[prime * 8 + 1];
        var output = new double[data.Length];
        var roots = new double[2 * prime];
        fixed (double* parent = data, dst = output, w = roots)
        {
            // Both cases start one lane into the source and finish at its end.
            double* src = parent + 1;
            Assert.AreEqual(Avx.IsSupported, RadixSums.TryComplex(4, prime, src, dst, w, true));
            Assert.AreEqual(Vector256.IsHardwareAccelerated, RadixSums.TryReal(8, prime, src, dst, w, forward: true));
            Array.Fill(output, -1);
            Assert.IsFalse(RadixSums.TryComplex(3, prime, src, dst, w, true));
            Assert.IsFalse(RadixSums.TryReal(7, prime, src, dst, w, forward: true));
            foreach (double value in new[] { double.NaN, double.NegativeInfinity, double.MaxValue, 1e303 })
            {
                data[^1] = value;
                Assert.IsFalse(RadixSums.TryComplex(4, prime, src, dst, w, false));
                Assert.IsFalse(RadixSums.TryReal(8, prime, src, dst, w, forward: true));
            }
            Assert.IsTrue(output.All(x => x == -1));
        }
    }

    [TestMethod]
    public unsafe void FrequencyGuardChecksTheLastScalarBeforeWriting()
    {
        if (!Vector256.IsHardwareAccelerated) return;
        foreach (int length in new[] { 13, 17, 31, 43, 79, 89 })
        {
            var elements = new double[2 * length + 1];
            var output = new double[elements.Length];
            var roots = new double[2 * length];
            fixed (double* parent = elements, dst = output, w = roots)
            {
                double* src = parent + 1;
                var complex = Frequencies<double>.Create(length, 1, 1, w, complex: true);
                var real = Frequencies<double>.Create(length, 1, 1, w, complex: false);
                foreach (double value in new[] { double.NaN, double.PositiveInfinity, double.MaxValue })
                {
                    Array.Fill(output, -1.0);
                    elements[^1] = value;
                    Assert.IsFalse(complex.Complex(src, dst, true));
                    Assert.IsFalse(real.Real(src + length, dst, true));
                    Assert.IsFalse(real.Real(src + length, dst, false));
                    Assert.IsTrue(output.All(x => x == -1));
                    Assert.AreEqual(value, elements[^1]);
                }
            }
        }
    }

    [TestMethod]
    public unsafe void LargePassFallsBackAtTheWorkingSetLimit()
    {
        const int p = 13;
        int width = 256 * 1024 / sizeof(double) / p / 4 * 4;
        var a = new double[(width + 4) * p];
        var b = new double[a.Length];
        var coefficients = new double[2 * p];
        fixed (double* src = a, dst = b, w = coefficients)
        {
            Assert.AreEqual(Vector256.IsHardwareAccelerated, RadixSums.TryReal(width, p, src, dst, w, forward: true));
            Assert.IsFalse(RadixSums.TryReal(width + 4, p, src, dst, w, forward: true));
            Assert.AreEqual(Avx.IsSupported, RadixSums.TryComplex(width / 2, p, src, dst, w, false));
            Assert.IsFalse(RadixSums.TryComplex(width / 2 + 2, p, src, dst, w, false));
        }
    }

    [TestMethod]
    public void OddRadicesPreserveViewOrderAndTransformDirection()
    {
        foreach (int length in new[] { 13, 17, 28, 31, 43, 44, 52, 62, 76, 79, 89, 93, 104, 158, 169, 316, 632 })
        {
            using var parent = np.array(Enumerable.Range(0, length * 2).Select(i => (double)(i % 17 - 8)).ToArray());
            using var step = parent["1::2"];
            using var repeated = np.broadcast_to(step, new Shape(3, length));
            using var f = np.asfortranarray(repeated);
            using var c = np.array(Enumerable.Range(0, length * 3)
                .Select(i => (double)((2 * (i % length) + 1) % 17 - 8)).ToArray());
            using var dense = c.reshape(3, length);
            foreach (string norm in new[] { "forward", "backward", "ortho" })
            {
                foreach (var input in new[] { repeated, f })
                {
                    using var y = np.fft.fft(input, norm: norm);
                    using var expected = np.fft.fft(dense, norm: norm);
                    CollectionAssert.AreEqual(expected.tobytes(), y.tobytes());
                    using var z = np.fft.rfft(input, norm: norm);
                    using var real = np.fft.rfft(dense, norm: norm);
                    CollectionAssert.AreEqual(real.tobytes(), z.tobytes());
                    using var inverse = np.fft.irfft(z, n: length, norm: norm);
                    var values = inverse.ToArray<double>();
                    for (int i = 0; i < values.Length; ++i)
                        Assert.AreEqual((double)((2 * (i % length) + 1) % 17 - 8), values[i], 1e-12);
                }
            }
        }
    }
}
