using System.Numerics;

namespace NumSharp.Tests.Fourier
{
    /// <summary>
    ///     Regression coverage for two things the float32/float16 FFT port established (FFT_PARITY.md §7):
    ///
    ///     1. The pre-existing DOUBLE-engine bug in the radix-7 / radix-11 codelets' <c>ido&gt;1</c> branch
    ///        (<c>Cfftp.Pass7</c>/<c>Pass11</c> applied <c>special_mul</c> to <c>ca</c>/<c>cb</c> instead of
    ///        <c>ca±cb</c>), which made <c>np.fft.fft(double, n)</c> silently wrong for any <c>n</c> with a
    ///        radix-7/11 factor at ido&gt;1 (49, 98, 121, 143, 259, …). Verified here against a
    ///        codelet-independent direct O(n²) DFT so the check survives corpus regeneration and needs no
    ///        NumPy. (The differential corpus also covers it now via the added n=49/121 sweep sizes.)
    ///
    ///     2. Single-precision outputs round-trip at their native dtype. The NumPy 2.5.4 differential
    ///        corpus checks dtype and values at each transform.
    /// </summary>
    [TestClass]
    public class NpFftFloat32ParityTest : TestClass
    {
        // Naive DFT in double — the ground truth, independent of pocketfft's codelets.
        private static Complex[] DirectDft(Complex[] x, bool forward)
        {
            int n = x.Length;
            var y = new Complex[n];
            double sign = forward ? -1.0 : 1.0;
            for (int k = 0; k < n; k++)
            {
                Complex s = Complex.Zero;
                for (int m = 0; m < n; m++)
                {
                    double ang = sign * 2.0 * System.Math.PI * k * m / n;
                    s += x[m] * new Complex(System.Math.Cos(ang), System.Math.Sin(ang));
                }
                y[k] = s;
            }
            return y;
        }

        private static Complex[] DeterministicComplex(int n)
        {
            // A fixed, well-conditioned signal (no NumPy dependency) — enough to exercise every butterfly.
            var x = new Complex[n];
            for (int m = 0; m < n; m++)
                x[m] = new Complex(System.Math.Sin(0.7 * m + 0.1), System.Math.Cos(0.37 * m - 0.2));
            return x;
        }

        [DataTestMethod]
        // radix-7 (ido>1): 49=7², 98=2·7², 259=7·37, 343=7³. radix-11 (ido>1): 121=11², 143=11·13.
        [DataRow(49)]
        [DataRow(98)]
        [DataRow(121)]
        [DataRow(143)]
        [DataRow(259)]
        [DataRow(343)]
        public void Fft_Pass7_Pass11_Ido_GreaterThan1_MatchesDirectDft(int n)
        {
            var x = DeterministicComplex(n);
            var got = np.fft.fft(np.array(x)).Data<Complex>();
            var want = DirectDft(x, forward: true);

            // Direct DFT vs mixed-radix FFT differ only by floating accumulation (~n·eps); a wide absolute
            // tolerance still catches the pre-fix bug, which was wrong by O(1) on ~half the elements.
            for (int k = 0; k < n; k++)
            {
                got[k].Real.Should().BeApproximately(want[k].Real, 1e-9, $"real[{k}] n={n}");
                got[k].Imaginary.Should().BeApproximately(want[k].Imaginary, 1e-9, $"imag[{k}] n={n}");
            }
        }

        [DataTestMethod]
        [DataRow(49)]
        [DataRow(121)]
        [DataRow(259)]
        public void Ifft_Pass7_Pass11_Ido_GreaterThan1_MatchesDirectDft(int n)
        {
            var x = DeterministicComplex(n);
            var got = np.fft.ifft(np.array(x)).Data<Complex>();
            var raw = DirectDft(x, forward: false);
            for (int k = 0; k < n; k++)
            {
                got[k].Real.Should().BeApproximately(raw[k].Real / n, 1e-9, $"real[{k}] n={n}");
                got[k].Imaginary.Should().BeApproximately(raw[k].Imaginary / n, 1e-9, $"imag[{k}] n={n}");
            }
        }

        [TestMethod]
        public void Fft_Float32_ReturnsComplex64_ValuesNearDouble()
        {
            float[] xf = { 0.5f, -0.13f, 0.64f, 1.52f, -0.23f, -0.23f, 1.57f, 0.76f };
            using NDArray a32 = np.array(xf);
            using NDArray y = np.fft.fft(a32);
            Assert.AreSame(DType.Complex64, y.dtype);
            using NDArray a64 = a32.astype(NPTypeCode.Double);
            using NDArray y64 = np.fft.fft(a64);
            Complex[] yd = y64.ToArray<Complex>();
            Complex64[] yv = y.ToArray<Complex64>();
            for (int k = 0; k < 8; k++)
            {
                // float32-precision agreement with the double transform (relative ~1e-6).
                double scale = System.Math.Max(1.0, System.Math.Abs(yd[k].Real) + System.Math.Abs(yd[k].Imaginary));
                System.Math.Abs(yv[k].Real - yd[k].Real).Should().BeLessThan(1e-5 * scale);
                System.Math.Abs(yv[k].Imaginary - yd[k].Imaginary).Should().BeLessThan(1e-5 * scale);
            }
        }

        [TestMethod]
        public void Rfft_Irfft_Float32_RoundTrips()
        {
            float[] xf = { 1f, 2f, 3f, 4f, 3f, 2f };
            using NDArray a = np.array(xf);
            using NDArray spectrum = np.fft.rfft(a);
            using NDArray result = np.fft.irfft(spectrum, n: 6);
            Assert.AreSame(DType.Single, result.dtype);
            float[] r = result.ToArray<float>();
            for (int i = 0; i < 6; i++)
                r[i].Should().BeApproximately(xf[i], 1e-4f);
        }

        [TestMethod]
        public void Fft_Float32MagnitudeAndPhaseMatchNumPy()
        {
            using NDArray input = np.array(new float[] { 0, 1, 0 });
            using NDArray spectrum = np.fft.fft(input);
            using NDArray amplitude = np.abs(spectrum);
            using NDArray phase = np.angle(spectrum);
            Assert.AreSame(DType.Single, amplitude.dtype);
            Assert.AreSame(DType.Single, phase.dtype);
            CollectionAssert.AreEqual(new[] { 1f, 0.99999994f, 0.99999994f }, amplitude.ToArray<float>());
            CollectionAssert.AreEqual(new[] { 0f, -2.0943952f, 2.0943952f }, phase.ToArray<float>());
        }
    }
}
