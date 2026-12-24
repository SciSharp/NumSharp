using System.Collections.Concurrent;
using System.Numerics;

// =============================================================================
// Port of pocketfft's pocketfft_c<T0> / pocketfft_r<T0> plan dispatch
// (pocketfft_hdronly.h lines 2515-2583): choose the mixed-radix FFTPACK plan
// when largest_prime_factor(n)^2 <= n, else cost-compare it against Bluestein.
// Plus a bounded per-length plan cache keyed by (len, isReal) — pocketfft's
// numpy build has POCKETFFT_CACHE_SIZE==0 (no cache, a fresh plan per call), so
// caching only saves the (deterministic) twiddle setup and never changes bits.
// =============================================================================

namespace NumSharp.Fourier
{
    /// <summary>
    ///     Flexible complex 1-D transform: FFTPACK mixed-radix or Bluestein, chosen from the length alone as pocketfft_c
    ///     does. <see cref="Exec"/> transforms one line; the batched engine transforms <see cref="Vector{T}.Count"/>
    ///     lines at once through the <see cref="IBatchedComplexPlan{TS}"/> view, with the same bits per line.
    /// </summary>
    public sealed unsafe class PocketFFTComplexPlan : IBatchedComplexPlan<double>
    {
        private readonly Cfftp packplan;
        private readonly Fftblue blueplan;

        /// <summary>The transform length.</summary>
        public long Length { get; }

        /// <inheritdoc/>
        long IBatchedComplexPlan<double>.BatchScratchLength
            => packplan != null ? Length : 2 * ((IFftblueData<double>)blueplan).PaddedLength;

        /// <inheritdoc/>
        FftBatch<double>.C* IBatchedComplexPlan<double>.ExecBatch(FftBatch<double>.C* c, FftBatch<double>.C* scratch, double fct, bool fwd,
            bool resultMayStayInScratch)
        {
            if (packplan != null)
                return FftBatch<double>.PassAll(packplan, c, scratch, fct, fwd, resultMayStayInScratch);
            else
            {
                // Bluestein's two scratch halves: the convolution buffer, then the inner transforms' ping-pong buffer.
                long n2 = ((IFftblueData<double>)blueplan).PaddedLength;
                FftBatch<double>.BlueFft(blueplan, fwd, c, fct, scratch, scratch + n2);
                return c;
            }
        }

        public PocketFFTComplexPlan(long length)
        {
            Length = length;
            long tmp = (length < 50) ? 0 : PocketFFTUtil.LargestPrimeFactor(length);
            if (tmp * tmp <= length)
            {
                packplan = new Cfftp(length);
                return;
            }
            double comp1 = PocketFFTUtil.CostGuess(length);
            double comp2 = 2 * PocketFFTUtil.CostGuess(PocketFFTUtil.GoodSizeCmplx(2 * length - 1));
            comp2 *= 1.5; // fudge factor that appears to give good overall performance
            if (comp2 < comp1)
                blueplan = new Fftblue(length);
            else
                packplan = new Cfftp(length);
        }

        public void Exec(Cmplx* c, double fct, bool fwd)
        {
            if (packplan != null) packplan.Exec(c, fct, fwd);
            else blueplan.Exec(c, fct, fwd);
        }
    }

    /// <summary>
    ///     Flexible real 1-D transform: FFTPACK mixed-radix or Bluestein, chosen from the length alone as pocketfft_r
    ///     does. <see cref="Exec"/> transforms one line; the batched engine transforms <see cref="Vector{T}.Count"/>
    ///     lines at once through the <see cref="IBatchedRealPlan{TS}"/> view, with the same bits per line.
    /// </summary>
    public sealed unsafe class PocketFFTRealPlan : IBatchedRealPlan<double>
    {
        private readonly Rfftp packplan;
        private readonly Fftblue blueplan;

        /// <summary>The transform length.</summary>
        public long Length { get; }

        /// <inheritdoc/>
        long IBatchedRealPlan<double>.BatchScratchLength
            => packplan != null ? (Length + 1) / 2 : Length + 2 * ((IFftblueData<double>)blueplan).PaddedLength;

        /// <inheritdoc/>
        Vector<double>* IBatchedRealPlan<double>.ExecBatch(Vector<double>* c, FftBatch<double>.C* scratch, double fct, bool r2hc,
            bool resultMayStayInScratch)
        {
            if (packplan != null)
                // The FFTPACK passes ping-pong between the data and Length lane registers of scratch.
                return FftBatch<double>.RealExec(packplan, c, (Vector<double>*)scratch, fct, r2hc, resultMayStayInScratch);
            else
            {
                // Bluestein's three scratch parts: the complex sequence (Length), the convolution buffer and the inner
                // transforms' ping-pong buffer (PaddedLength each).
                long n2 = ((IFftblueData<double>)blueplan).PaddedLength;
                FftBatch<double>.BlueExecR(blueplan, c, fct, r2hc, scratch, scratch + Length, scratch + Length + n2);
                return c;
            }
        }

        public PocketFFTRealPlan(long length)
        {
            Length = length;
            long tmp = (length < 50) ? 0 : PocketFFTUtil.LargestPrimeFactor(length);
            if (tmp * tmp <= length)
            {
                packplan = new Rfftp(length);
                return;
            }
            double comp1 = 0.5 * PocketFFTUtil.CostGuess(length);
            double comp2 = 2 * PocketFFTUtil.CostGuess(PocketFFTUtil.GoodSizeCmplx(2 * length - 1));
            comp2 *= 1.5; // fudge factor that appears to give good overall performance
            if (comp2 < comp1)
                blueplan = new Fftblue(length);
            else
                packplan = new Rfftp(length);
        }

        // r2hc == fwd (forward real->halfcomplex); backward is halfcomplex->real.
        public void Exec(double* c, double fct, bool r2hc)
        {
            if (packplan != null) packplan.Exec(c, fct, r2hc);
            else blueplan.ExecR(c, fct, r2hc);
        }
    }

    /// <summary>Bounded plan cache. Plans are immutable + deterministic, so sharing them across
    /// transforms of the same length is safe and reproduces numpy bit-for-bit (only the twiddle
    /// setup is saved). Bounded so a program touching many distinct lengths cannot leak.</summary>
    public static class PocketFFTPlanCache
    {
        private const int MaxEntries = 64;
        private static readonly ConcurrentDictionary<long, PocketFFTComplexPlan> _cplx = new();
        private static readonly ConcurrentDictionary<long, PocketFFTRealPlan> _real = new();

        public static PocketFFTComplexPlan GetComplex(long len)
        {
            if (_cplx.TryGetValue(len, out var p)) return p;
            p = new PocketFFTComplexPlan(len);
            if (_cplx.Count >= MaxEntries) _cplx.Clear();
            _cplx[len] = p;
            return p;
        }

        public static PocketFFTRealPlan GetReal(long len)
        {
            if (_real.TryGetValue(len, out var p)) return p;
            p = new PocketFFTRealPlan(len);
            if (_real.Count >= MaxEntries) _real.Clear();
            _real[len] = p;
            return p;
        }
    }
}
