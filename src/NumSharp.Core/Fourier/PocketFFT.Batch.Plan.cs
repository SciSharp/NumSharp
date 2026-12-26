using System.Numerics;

// =============================================================================
// The batched engine's plan seam: what PocketFFTDriver's batched runners call on a cached plan
// (PocketFFTComplexPlan / PocketFFTRealPlan and their single-precision twins). A plan runs a batch of
// Vector<TS>.Count lines through whichever algorithm it chose for its length (FFTPACK mixed-radix or Bluestein,
// pocketfft_c / pocketfft_r's choice, which depends on the length alone) and states how much scratch that needs, so the
// driver allocates the scratch once per call instead of the scalar engine's rental per line.
// =============================================================================

namespace NumSharp.Fourier
{
    /// <summary>
    ///     A complex plan that transforms a batch of <see cref="Vector{T}.Count"/> lines at once
    ///     (<see cref="FftBatch{TS}"/>), bit-identical to its scalar <c>Exec</c> on every line.
    /// </summary>
    /// <typeparam name="TS">The precision.</typeparam>
    internal unsafe interface IBatchedComplexPlan<TS> where TS : unmanaged, IBinaryFloatingPointIeee754<TS>
    {
        /// <summary>The transform length.</summary>
        long Length { get; }

        /// <summary>
        ///     The scratch <see cref="ExecBatch"/> needs, in <see cref="FftBatch{TS}.C"/> elements: the length for the
        ///     FFTPACK plan (its ping-pong buffer), twice the padded length for Bluestein (its convolution buffer and the
        ///     inner transforms' ping-pong buffer).
        /// </summary>
        long BatchScratchLength { get; }

        /// <summary>Transforms the batch: <see cref="FftBatch{TS}.PassAll"/> or <see cref="FftBatch{TS}.BlueFft"/>.</summary>
        /// <param name="c">The lanes' data, <see cref="Length"/> elements.</param>
        /// <param name="scratch">At least <see cref="BatchScratchLength"/> elements, not overlapping <paramref name="c"/>;
        ///     its content on entry is ignored.</param>
        /// <param name="fct">The normalization factor.</param>
        /// <param name="fwd">The direction.</param>
        /// <param name="resultMayStayInScratch">True accepts the result at the start of <paramref name="scratch"/> when the
        ///     FFTPACK passes end there (no copy back, the same values); false always returns <paramref name="c"/>.</param>
        /// <returns>The buffer holding the <see cref="Length"/> result elements.</returns>
        FftBatch<TS>.C* ExecBatch(FftBatch<TS>.C* c, FftBatch<TS>.C* scratch, TS fct, bool fwd, bool resultMayStayInScratch);
    }

    /// <summary>
    ///     A real plan that transforms a batch of <see cref="Vector{T}.Count"/> lines at once
    ///     (<see cref="FftBatch{TS}"/>), bit-identical to its scalar <c>Exec</c> on every line.
    /// </summary>
    /// <typeparam name="TS">The precision.</typeparam>
    internal unsafe interface IBatchedRealPlan<TS> where TS : unmanaged, IBinaryFloatingPointIeee754<TS>
    {
        /// <summary>The transform length.</summary>
        long Length { get; }

        /// <summary>
        ///     The scratch <see cref="ExecBatch"/> needs, in <see cref="FftBatch{TS}.C"/> elements (two lane registers
        ///     each): half the length rounded up for the FFTPACK plan, the length plus twice the padded length for
        ///     Bluestein.
        /// </summary>
        long BatchScratchLength { get; }

        /// <summary>
        ///     Transforms the batch: <see cref="FftBatch{TS}.RealExec"/> or <see cref="FftBatch{TS}.BlueExecR"/>.
        /// </summary>
        /// <param name="c">The lanes' data, <see cref="Length"/> registers: real input forward, FFTPACK half-complex
        ///     input backward.</param>
        /// <param name="scratch">At least <see cref="BatchScratchLength"/> elements, not overlapping
        ///     <paramref name="c"/>.</param>
        /// <param name="fct">The normalization factor.</param>
        /// <param name="r2hc">True for real-to-half-complex, false for half-complex-to-real.</param>
        /// <param name="resultMayStayInScratch">True accepts the result at the start of <paramref name="scratch"/> when the
        ///     FFTPACK passes end there (no copy back, the same values); false always returns <paramref name="c"/>.</param>
        /// <returns>The buffer holding the <see cref="Length"/> result registers.</returns>
        Vector<TS>* ExecBatch(Vector<TS>* c, FftBatch<TS>.C* scratch, TS fct, bool r2hc, bool resultMayStayInScratch);
    }
}
