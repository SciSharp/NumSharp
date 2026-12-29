// DefaultFftEngine's kernels: the three _pocketfft_umath ufuncs NumPy's _raw_fft calls last (numpy/fft/_pocketfft_umath.cpp:
// fft / ifft, rfft_n_even / rfft_n_odd, irfft), each one call into NumSharp's managed pocketfft port
// (PocketFFTDriver.Execute, whose isReal / isForward arguments select the same three transforms). A provider (MKL, FFTW,
// cuFFT) overrides them; the public members keep NumPy's statements around them (np-layer dtype plan, phase PE, E3).

using System;

namespace NumSharp.Backends
{
    public partial class DefaultFftEngine
    {
        /// <summary>
        ///     The complex-to-complex transform, NumPy's <c>fft</c> / <c>ifft</c> ufunc: every lane of
        ///     <paramref name="a"/> along <paramref name="axis"/> cropped or zero-padded to <paramref name="n"/> points,
        ///     transformed, and scaled by <paramref name="fct"/>. fft, ifft, the N-D complex transforms, every axis but the
        ///     last of rfftn and irfftn, and hfft / ihfft through them all end here.
        /// </summary>
        /// <param name="a">The real or complex numeric operand.</param>
        /// <param name="n">The transform and output length along the axis, at least 1.</param>
        /// <param name="axis">The transformed axis, already normalized to <c>[0, a.ndim)</c>.</param>
        /// <param name="forward">True for the forward transform (exponent sign -1), false for the inverse.</param>
        /// <param name="fct">The normalization factor applied to the result: 1, <c>1/sqrt(n)</c> or <c>1/n</c>, computed in
        ///     the operand's real dtype and carried as a double.</param>
        /// <param name="out">The output the caller passed, its shape checked against <c>a.shape</c> with the axis
        ///     replaced by <paramref name="n"/> and its writeability checked; null to allocate one.</param>
        /// <param name="singlePrecision">The current operand has float32, float16, or complex64 dtype and a default
        ///     result dtype of complex64.</param>
        /// <param name="unitFactor">The factor is NumPy's Python int 1 (norm None or "backward"), which makes NumPy's loop
        ///     resolution take the double loop even for a complex64-precision operand.</param>
        /// <returns>A complex array of <c>a.shape</c> with the axis replaced by <paramref name="n"/>, or
        ///     <paramref name="out"/> itself holding the result.</returns>
        /// <exception cref="TypeError">An <paramref name="out"/> whose dtype cannot receive the loop output under
        ///     same_kind casting.</exception>
        protected virtual NDArray C2CKernel(NDArray a, int n, int axis, bool forward, double fct, NDArray @out,
            bool singlePrecision, bool unitFactor)
            => PocketFFTDriver.Execute(a, n, axis, isReal: false, isForward: forward, fct, @out, singlePrecision, unitFactor);

        /// <summary>
        ///     The real-to-complex transform, NumPy's <c>rfft_n_even</c> / <c>rfft_n_odd</c> ufunc: every lane of
        ///     <paramref name="a"/> along <paramref name="axis"/> cropped or zero-padded to <paramref name="n"/> real points
        ///     and transformed forward, keeping the <c>n // 2 + 1</c> non-negative frequencies, scaled by
        ///     <paramref name="fct"/>. rfft, the last axis of rfftn / rfft2, and ihfft end here.
        /// </summary>
        /// <param name="a">The real numeric operand.</param>
        /// <param name="n">The number of input points per lane, at least 1.</param>
        /// <param name="axis">The transformed axis, already normalized to <c>[0, a.ndim)</c>.</param>
        /// <param name="fct">The normalization factor applied to the result, computed in the operand's real dtype.</param>
        /// <param name="out">The output the caller passed, its shape checked (the axis of length <c>n // 2 + 1</c>) and its
        ///     writeability checked; null to allocate one.</param>
        /// <param name="singlePrecision">The current operand has float32 or float16 dtype and a default result dtype
        ///     of complex64.</param>
        /// <param name="unitFactor">The factor is NumPy's Python int 1 (norm None or "backward"), which makes NumPy take the
        ///     double loop.</param>
        /// <returns>A complex array of <c>a.shape</c> with the axis replaced by <c>n // 2 + 1</c>, or
        ///     <paramref name="out"/> itself holding the result.</returns>
        /// <exception cref="TypeError">An <paramref name="out"/> whose dtype cannot receive the loop output under
        ///     same_kind casting (the message names <c>rfft_n_even</c> or <c>rfft_n_odd</c> by the parity of
        ///     <paramref name="n"/>).</exception>
        protected virtual NDArray R2CKernel(NDArray a, int n, int axis, double fct, NDArray @out,
            bool singlePrecision, bool unitFactor)
            => PocketFFTDriver.Execute(a, n, axis, isReal: true, isForward: true, fct, @out, singlePrecision, unitFactor);

        /// <summary>
        ///     The complex-to-real transform, NumPy's <c>irfft</c> ufunc: every lane of <paramref name="a"/> along
        ///     <paramref name="axis"/> read as the non-negative half of a Hermitian spectrum (its first <c>n // 2 + 1</c>
        ///     terms, zero-padded when shorter), transformed backward to <paramref name="n"/> real points and scaled by
        ///     <paramref name="fct"/>. irfft, the last axis of irfftn / irfft2, and hfft end here.
        /// </summary>
        /// <param name="a">The half spectrum as a numeric array.</param>
        /// <param name="n">The output length per lane, at least 1.</param>
        /// <param name="axis">The transformed axis, already normalized to <c>[0, a.ndim)</c>.</param>
        /// <param name="fct">The normalization factor applied to the result, computed in the operand's real dtype.</param>
        /// <param name="out">The output the caller passed, its shape checked (the axis of length <paramref name="n"/>) and
        ///     its writeability checked; null to allocate one.</param>
        /// <param name="singlePrecision">The default output dtype is float16 for a float16 operand or
        ///     float32 for a float32 or complex64 operand.</param>
        /// <param name="unitFactor">The factor is NumPy's Python int 1 (norm None or "backward"), which makes NumPy take the
        ///     double loop.</param>
        /// <returns>A real array of <c>a.shape</c> with the axis replaced by <paramref name="n"/>, or
        ///     <paramref name="out"/> itself holding the result.</returns>
        /// <exception cref="TypeError">An <paramref name="out"/> whose dtype cannot receive the loop output under
        ///     same_kind casting.</exception>
        protected virtual NDArray C2RKernel(NDArray a, int n, int axis, double fct, NDArray @out,
            bool singlePrecision, bool unitFactor)
            => PocketFFTDriver.Execute(a, n, axis, isReal: true, isForward: false, fct, @out, singlePrecision, unitFactor);
    }
}
