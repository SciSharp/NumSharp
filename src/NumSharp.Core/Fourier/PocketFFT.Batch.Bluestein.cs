using System;
using System.Numerics;

// =============================================================================
// The batched pocketfft engine, Bluestein half: pocketfft's fftblue<T0>::fft and exec_r (pocketfft_hdronly.h lines
// 2413-2509) on a register of independent lines (Vector<TS>), as pocketfft's general_nd / general_r2c / general_c2r run
// them with vtype_t<T> for every length whose plan is Bluestein (a large prime factor the cost model keeps off FFTPACK:
// complex 101, 331 or 1009; 316 = 4 * 79 is not one - its FFTPACK cost, generic radix-79 pass included, is the lower).
//
// The statements are the scalar engine's (PocketFFT.Bluestein.cs / .Single.cs) with each complex value a lane register:
// the chirp bk and its spectrum bkf stay the plan's scalars, shared by every lane; the two inner length-n2 transforms are
// the batched complex passes; the scratch comes from the caller instead of an ArrayPool rental per line. The products
// keep Cmplx.SpecialMul's operand order and the negation is FftLanes.Neg, so every lane gets the scalar engine's bits.
// =============================================================================

namespace NumSharp.Fourier
{
    /// <summary>
    ///     What the batched Bluestein transform needs from a scalar <see cref="Fftblue"/> / <see cref="FftblueF"/> plan:
    ///     its lengths, its inner FFTPACK plan, and its chirp tables, shared rather than recomputed.
    /// </summary>
    /// <typeparam name="TS">The precision.</typeparam>
    internal interface IFftblueData<TS> where TS : unmanaged
    {
        /// <summary>The transform length <c>n</c>.</summary>
        long Length { get; }

        /// <summary>The convolution length <c>n2</c> (pocketfft's <c>good_size_cmplx(2n - 1)</c>).</summary>
        long PaddedLength { get; }

        /// <summary>The length-<see cref="PaddedLength"/> complex plan the convolution runs on.</summary>
        ICfftpData<TS> Inner { get; }

        /// <summary>The chirp <c>bk</c>, <see cref="Length"/> values.</summary>
        ReadOnlySpan<Tw<TS>> Chirp { get; }

        /// <summary>The normalized spectrum of the zero-padded chirp <c>bkf</c>, <c>n2 / 2 + 1</c> values.</summary>
        ReadOnlySpan<Tw<TS>> ChirpSpectrum { get; }
    }

    internal static unsafe partial class FftBatch<TS>
    {
        /// <summary>
        ///     pocketfft's <c>fftblue::fft&lt;fwd&gt;</c> on a batch: multiply by the chirp, transform the zero-padded
        ///     sequence forward, multiply by the chirp's spectrum, transform back, multiply by the chirp and
        ///     <paramref name="fct"/> — the scalar engine's statements, lane-parallel.
        /// </summary>
        /// <param name="plan">The scalar Bluestein plan whose tables and inner plan drive the transform.</param>
        /// <param name="fwd">The direction.</param>
        /// <param name="c">The lanes' data, <c>plan.Length</c> elements, transformed in place.</param>
        /// <param name="fct">The normalization factor, applied in the last multiplication as the scalar engine does
        ///     (even when it is 1).</param>
        /// <param name="akf">Scratch of <c>plan.PaddedLength</c> elements: the convolution buffer.</param>
        /// <param name="ch">Scratch of <c>plan.PaddedLength</c> elements: the inner transforms' ping-pong buffer.</param>
        internal static void BlueFft(IFftblueData<TS> plan, bool fwd, C* c, TS fct, C* akf, C* ch)
        {
            if (fwd) BlueFft<FftForward>(plan, c, fct, akf, ch);
            else BlueFft<FftBackward>(plan, c, fct, akf, ch);
        }

        /// <summary>
        ///     <see cref="BlueFft(IFftblueData{TS}, bool, C*, TS, C*, C*)"/> with the direction as a type, so the
        ///     chirp products and both inner transforms are the direction's branch-free copies.
        /// </summary>
        /// <typeparam name="D">The direction (<see cref="FftForward"/> or <see cref="FftBackward"/>).</typeparam>
        /// <param name="plan">The scalar Bluestein plan whose tables and inner plan drive the transform.</param>
        /// <param name="c">The lanes' data, <c>plan.Length</c> elements, transformed in place.</param>
        /// <param name="fct">The normalization factor, applied in the last multiplication.</param>
        /// <param name="akf">Scratch of <c>plan.PaddedLength</c> elements: the convolution buffer.</param>
        /// <param name="ch">Scratch of <c>plan.PaddedLength</c> elements: the inner transforms' ping-pong buffer.</param>
        private static void BlueFft<D>(IFftblueData<TS> plan, C* c, TS fct, C* akf, C* ch) where D : struct, IFftDirection
        {
            // Constants in each instantiation: the SpecialMul direction tests below fold.
            bool fwd = D.IsForward;
            long n = plan.Length, n2 = plan.PaddedLength;
            ICfftpData<TS> inner = plan.Inner;
            fixed (Tw<TS>* bk = plan.Chirp, bkf = plan.ChirpSpectrum)
            {
                // initialize a_k and FFT it
                for (long m = 0; m < n; ++m)
                    akf[m] = C.SpecialMul(fwd, c[m], bk[m]);
                // pocketfft pads with akf[0] * 0, not a literal zero: a lane holding inf or NaN pads with NaN, as the scalar
                // engine does for that line.
                C zero = akf[0] * TS.Zero;
                for (long m = n; m < n2; ++m)
                    akf[m] = zero;

                PassAll<FftForward>(inner, akf, ch, TS.One);

                // do the convolution
                akf[0] = C.SpecialMul(!fwd, akf[0], bkf[0]);
                for (long m = 1; m < (n2 + 1) / 2; ++m)
                {
                    akf[m] = C.SpecialMul(!fwd, akf[m], bkf[m]);
                    akf[n2 - m] = C.SpecialMul(!fwd, akf[n2 - m], bkf[m]);
                }
                if ((n2 & 1) == 0)
                    akf[n2 / 2] = C.SpecialMul(!fwd, akf[n2 / 2], bkf[n2 / 2]);

                // inverse FFT
                PassAll<FftBackward>(inner, akf, ch, TS.One);

                // multiply by b_k
                for (long m = 0; m < n; ++m)
                    c[m] = C.SpecialMul(fwd, akf[m], bk[m]) * fct;
            }
        }

        /// <summary>
        ///     pocketfft's <c>fftblue::exec_r</c> on a batch: the real transform through the complex chirp-z, producing
        ///     (forward) or consuming (backward) the FFTPACK half-complex layout through the interleaved reinterpret of the
        ///     complex buffer, exactly as the scalar engine's <see cref="Fftblue.ExecR"/>.
        /// </summary>
        /// <param name="plan">The scalar Bluestein plan.</param>
        /// <param name="c">The lanes' data, <c>plan.Length</c> registers: real input forward, half-complex input backward;
        ///     transformed in place.</param>
        /// <param name="fct">The normalization factor.</param>
        /// <param name="fwd">True for real-to-half-complex, false for half-complex-to-real.</param>
        /// <param name="tmp">Scratch of <c>plan.Length</c> complex elements: the complex sequence transformed.</param>
        /// <param name="akf">Scratch of <c>plan.PaddedLength</c> elements for <see cref="BlueFft"/>.</param>
        /// <param name="ch">Scratch of <c>plan.PaddedLength</c> elements for <see cref="BlueFft"/>.</param>
        internal static void BlueExecR(IFftblueData<TS> plan, Vector<TS>* c, TS fct, bool fwd, C* tmp, C* akf, C* ch)
        {
            long n = plan.Length;
            // td[2m] = tmp[m].r, td[2m + 1] = tmp[m].i: C is the real register then the imaginary one, the layout
            // pocketfft's &tmp[1].r reinterpret walks (cmplx<vtype_t<T>> is {r, i} too).
            Vector<TS>* td = (Vector<TS>*)tmp;
            if (fwd)
            {
                Vector<TS> zero = TS.Zero * c[0];
                for (long m = 0; m < n; ++m)
                    tmp[m] = new C(c[m], zero);
                BlueFft(plan, true, tmp, fct, akf, ch);
                c[0] = tmp[0].r;
                // std::copy_n(&tmp[1].r, n-1, &c[1])
                for (long i = 0; i < n - 1; ++i)
                    c[1 + i] = td[2 + i];
            }
            else
            {
                tmp[0] = new C(c[0], c[0] * TS.Zero);
                // std::copy_n(c+1, n-1, &tmp[1].r)
                for (long i = 0; i < n - 1; ++i)
                    td[2 + i] = c[1 + i];
                if ((n & 1) == 0) tmp[n / 2].i = TS.Zero * c[0];
                // The conjugate-symmetric upper half; the negation is the scalar engine's -tmp[m].i, a sign flip.
                for (long m = 1; 2 * m < n; ++m)
                    tmp[n - m] = new C(tmp[m].r, FftLanes<TS>.Neg(tmp[m].i));
                BlueFft(plan, false, tmp, fct, akf, ch);
                for (long m = 0; m < n; ++m)
                    c[m] = tmp[m].r;
            }
        }
    }
}
