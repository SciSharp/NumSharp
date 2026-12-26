using System.Runtime.CompilerServices;
using System;
using System.Globalization;
using System.Numerics;
using NumSharp.Fourier;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Kernels;

// =============================================================================
// The umath driver (port of numpy fft/_pocketfft_umath.cpp's fft_loop /
// rfft_impl / irfft_loop). For each 1-D lane along the transform axis it does
// copy_input (gather min(nin,n) strided elements, zero-pad) -> plan.exec(buffer,
// fct, dir) -> copy_output (scatter), including the exact FFTPACK half-complex
// packing. The all-but-axis walk mirrors AxisSort.DriveAllButAxis but is done
// with an explicit stride odometer so every layout (contiguous / strided /
// transposed / broadcast-read / sliced-offset) is handled directly.
//
// On win-amd64 numpy always takes this scalar per-lane path (POCKETFFT_NO_VECTORS
// is defined for MSVC), so this driver + the scalar engine == numpy bit-for-bit.
// On Linux and macOS numpy's pocketfft is vectorized and a call covering at least
// VLEN lines runs them VLEN at a time (pocketfft::c2c / r2c / c2r); the batched
// runners (PocketFFTDriver.Batched.cs) are that path, Vector<T>.Count lines at a
// time on the batched engine, which gives every line the scalar engine's bits.
// =============================================================================

namespace NumSharp
{
    /// <summary>
    ///     numpy's <c>_pocketfft_umath</c> loops: every 1-D line of an operand along one axis gathered, transformed by the
    ///     managed pocketfft port, and scattered into the output — line by line through the scalar engine, or
    ///     <see cref="System.Numerics.Vector{T}.Count"/> lines at a time through the batched engine when the host
    ///     vectorizes and the call has at least two lines (the same bits either way).
    /// </summary>
    public static unsafe partial class PocketFFTDriver
    {
        private static bool HasOneSignal(in Shape shape, int axis)
        {
            for (int d = 0; d < shape.NDim; d++)
                if (d != axis && shape.dimensions[d] > 1 && shape.strides[d] != 0)
                    return false;
            return true;
        }

        /// <summary>
        /// Run a 1-D pocketfft transform along <paramref name="axis"/> of <paramref name="a"/>.
        /// </summary>
        /// <param name="a">Input array. Coerced to complex128 (c2c / irfft) or double (rfft).</param>
        /// <param name="n">The transform length: c2c/irfft output length, rfft input (npts).</param>
        /// <param name="axis">Transform axis (negative allowed).</param>
        /// <param name="isReal">true = real transform (rfft when forward, irfft when inverse).</param>
        /// <param name="isForward">true = forward (fft/rfft), false = inverse (ifft/irfft).</param>
        /// <param name="fct">Normalisation factor applied inside the transform.</param>
        /// <param name="out">Optional preallocated output (shape = a.shape with axis-&gt;n_out).</param>
        /// <param name="floatPrec">
        ///     The value being transformed is float32/float16 precision (numpy returns complex64/float32/
        ///     float16). NumSharp keeps the result dtype complex128/float64 (no complex64 — issue #569) but
        ///     reproduces numpy's VALUES. numpy computes almost every one of these in DOUBLE and rounds the
        ///     output to the numpy result precision — so here the double engine runs and the result is
        ///     rounded element-wise (complex outputs → float32 components; irfft/hfft real output → float32,
        ///     or float16 when the input is a float16 real array). The ONE exception is <c>rfft</c> of a
        ///     float32 real input, which numpy runs through its single-precision <c>ff-&gt;F</c> loop; that
        ///     case (and only that) takes the single-precision <see cref="RfftpF"/> engine and needs no
        ///     rounding (it already produces float values). The <paramref name="fct"/> arrives already
        ///     computed in the right real_dtype (see <c>RawFft</c>).
        /// </param>
        public static NDArray Execute(NDArray a, int n, int axis, bool isReal, bool isForward, double fct, NDArray @out = null, bool floatPrec = false, bool effNormUnity = true)
        {
            int ndim = a.ndim;
            if (ndim == 0)
                throw new ArgumentException("FFT requires an array with at least one dimension.");
            int ax = axis < 0 ? axis + ndim : axis;
            if (ax < 0 || ax >= ndim)
                throw new ArgumentOutOfRangeException(nameof(axis), string.Create(CultureInfo.InvariantCulture, $"axis {axis} is out of bounds for array of dimension {ndim}"));
            if (n < 1)
                throw new ArgumentException(string.Create(CultureInfo.InvariantCulture, $"Invalid number of FFT data points ({n}) specified."));

            // Resolve n_out and the input/output dtypes per transform kind.
            long nout;
            NPTypeCode inDtype, outDtype;
            if (!isReal)
            {
                nout = n; inDtype = NPTypeCode.Complex; outDtype = NPTypeCode.Complex;
            }
            else if (isForward)
            {
                nout = (long)n / 2 + 1; inDtype = NPTypeCode.Double; outDtype = NPTypeCode.Complex; // rfft
            }
            else
            {
                nout = n; inDtype = NPTypeCode.Complex; outDtype = NPTypeCode.Double; // irfft
            }

            // Widen real input while packing a lane into pocketfft's work
            // buffer. Supplied outputs can overlap the input and need the
            // original whole-array conversion before any output is touched.
            // Keep UInt64 on the cast kernel. A direct UInt64-to-double conversion on .NET 8
            // can round the upper half of its range differently from the NumPy cast.
            // A multi-line complex batch gathers from complex storage. Keep the
            // direct real packer for a single signal, including a broadcast.
            bool packReal = @out is null && !floatPrec && n >= 16 &&
                (!isReal || (isForward && a.Shape.IsBroadcasted)) && HasOneSignal(a.Shape, ax) &&
                a.TensorEngine is Backends.DefaultEngine && a.GetTypeCode is
                    NPTypeCode.Byte or NPTypeCode.SByte or NPTypeCode.Int16 or NPTypeCode.UInt16 or
                    NPTypeCode.Char or NPTypeCode.Int32 or NPTypeCode.UInt32 or NPTypeCode.Int64 or
                    NPTypeCode.Double;
            NDArray src = a.GetTypeCode == inDtype || packReal ? a : a.astype(inDtype, copy: false);

            // Build the output shape = input shape with axis -> nout, laid out as NumPy's _raw_fft allocates it:
            // `out = empty_like(a, shape=..., dtype=...)`, whose order 'K' keeps the INPUT's axis order
            // (PyArray_NewLikeArrayWithShape: C stays C, F stays F, a permutation or a broadcast's stride ranking is kept)
            // with the transformed axis resized (parity QA-36 / QA-48: it was always C). copy_output below writes through
            // outAxisStride and the lane strides, so any dense layout is written right; the N-D forms inherit each pass's
            // order because every pass's input is the previous result. The original operand votes, not the dtype cast
            // `src` (NumPy's empty_like sees `a`).
            var outDims = (long[])src.Shape.dimensions.Clone();
            outDims[ax] = nout;
            var outShape = Shape.NewLikeLayout(a.Shape, 'K', outDims);

            NDArray result;
            NDArray castTarget = null;   // set when out's dtype is a same_kind cast OF the loop dtype
            if (!(@out is null))
            {
                if (@out.ndim != ndim)
                    throw new ArgumentException("output array has wrong shape.");
                for (int d = 0; d < ndim; d++)
                    if (@out.Shape.dimensions[d] != outDims[d])
                        throw new ArgumentException("output array has wrong shape.");

                NPTypeCode outTc = @out.GetTypeCode;
                if (outTc == outDtype)
                {
                    // Exact loop dtype: the engine writes straight into out (in place, any layout).
                    result = @out;
                }
                else if (NDIterCasting.CanCast(outDtype, outTc, NPY_CASTING.NPY_SAME_KIND_CASTING))
                {
                    // NumPy's ufunc out= accepts any same_kind cast FROM the loop output dtype — e.g.
                    // irfft's float64 into a complex128 (imag=0) or float32 out. Compute in the loop
                    // dtype, then cast into out at the end. (fft/rfft's loop is complex128, whose only
                    // same_kind target here is complex128, so those still require a complex out.)
                    result = a.TensorEngine.NewArray(outDtype, outShape, false);
                    castTarget = @out;
                }
                else
                {
                    // NumPy's ufunc-cast rejection (its UFuncOutputCastingError, exactly as
                    // DefaultEngine.UfuncOut.ValidateOutCast renders it). NumPy's pocketfft gufuncs take (a, fct) or
                    // (a, fct, n): the output follows the inputs, which the text does not print.
                    throw new UFuncOutputCastingError(UfuncName(isReal, isForward, n), 1, "same_kind", outDtype.AsNumpyDescr(),
                        outTc.AsNumpyDescr(), 2);
                }
            }
            else if (ConvertedCopyIsTheOutput(a, src, inDtype, outDtype, outShape))
            {
                // The operand was converted into a private complex128 copy just above, and that copy already has the
                // output's shape and NumPy's output layout: transform it in place. The result is the same bytes in the
                // same layout as a fresh output (each line is gathered whole before it is written back, and no two lines
                // share an element), one array and one stream through memory fewer - fft2 of a float64 or int32 1000^2
                // array otherwise wrote the converted copy, then read it into a second fresh array.
                result = src;
            }
            else
            {
                // the transform's result binds the operand's engine, the engine whose np.fft call this is (the shared
                // FFT sub-engine has none of its own)
                result = a.TensorEngine.NewArray(outDtype, outShape, false);
            }

            long nin = src.Shape.dimensions[ax];
            long inAxisStride = src.Shape.strides[ax];
            long outAxisStride = result.Shape.strides[ax];
            long[] inStrides = src.Shape.strides;
            long[] outStrides = result.Shape.strides;
            long inBase0 = src.Shape.offset;
            long outBase0 = result.Shape.offset;

            // Number of independent 1-D transforms (product of all-but-axis dims).
            long lanes = 1;
            for (int d = 0; d < ndim; d++) if (d != ax) lanes *= src.Shape.dimensions[d];
            if (lanes == 0) return castTarget ?? result; // an empty non-axis dimension: nothing to do

            // A broadcast of one signal has identical input at every batch coordinate.
            // Inspect the original strides: a dtype conversion may have materialized it.
            // A zero stride on the transform axis alone does NOT make the lanes equal.
            long copies = 1;
            if (@out is null && lanes > 1 && (outAxisStride == 1 || outAxisStride == lanes) && a.Shape.IsBroadcasted &&
                HasOneSignal(a.Shape, ax))
            {
                copies = lanes;
                lanes = 1;
            }

            // Compute mode for a float32/float16-precision transform (numpy parity — see the docs on
            // `floatPrec`). numpy runs a SINGLE-precision loop when the operand already matches one WITHOUT
            // a real->complex128 promotion — i.e. a complex64-precision operand (fft/ifft/irfft of an N-D
            // intermediate: a complex operand under floatPrec) OR rfft of a float32 REAL input. Every other
            // float32/float16 transform promotes real->complex128 and is DOUBLE-computed then ROUNDED to
            // numpy's result precision (fft/ifft/irfft of a real float32/float16 first leaf; rfft(float16)).
            //   useSingle : run the single engine (no rounding — it already produces float values).
            //   roundTo   : else, round the double result — complex output -> Single (complex64 components);
            //               irfft/hfft real output -> Single (float32), or Half when the input is float16.
            bool useSingle = floatPrec
                && !effNormUnity                                   // ortho/forward (float fct) -> single loop; backward/None (int fct=1) -> double
                && (a.typecode == NPTypeCode.Complex               // fft/ifft/irfft on a complex64-precision operand
                    || (isReal && isForward && a.typecode == NPTypeCode.Single)); // rfft(float32) ff->F loop
            NPTypeCode? roundTo = null;
            if (floatPrec && !useSingle)
                roundTo = (isReal && !isForward && a.typecode == NPTypeCode.Half) ? NPTypeCode.Half : NPTypeCode.Single;

            // NumPy's pocketfft gufunc uses the output lane as its work buffer when
            // its stride is one. Keep the scratch buffer for supplied outputs (which
            // may alias the input), strided outputs and the narrower float engine.
            bool direct = @out is null && outAxisStride == 1 && !ReferenceEquals(src, result);
            // SIMD can select a different NaN when several lanes are exceptional.
            // Preserve the scalar engine's bytes and its order of overlapping writes.
            // An exact in-place complex transform reads each independent line
            // in full before storing it, including intermediate passes of fftn.
            bool batch = lanes >= 2 && !packReal && !DisableBatchedRun &&
                (@out is null || (result.Shape.IsContiguous || result.Shape.IsFContiguous) &&
                    ((!isReal && ReferenceEquals(src, result)) ||
                     NDMemOverlap.SolveMayShareMemory(src, result, 0) == MemOverlap.No)) &&
                BatchRange(src, useSingle, fct);
            // Each kind runs batched (numpy's vectorized pocketfft path, Vector<T>.Count lines at a time) when UseBatched
            // allows - a vectorizing host, two lines or more, a batch buffer within MaxBatchBytes - and per line through
            // the scalar engine otherwise. Both give every line the same bits, so the choice is speed and memory only.
            if (!isReal)
            {
                if (useSingle)
                {
                    var plan = Fourier.PocketFFTPlanCacheF.GetComplex(n);
                    if (batch && UseBatched(FftLaneWidth.Single, lanes, ComplexBatchBytes<float>(plan)))
                        RunC2CBatched<float>(plan, src, result, ax, ndim, n, nin, inAxisStride, outAxisStride, inStrides, outStrides, inBase0, outBase0, lanes, isForward, (float)fct);
                    else RunC2CF(src, result, ax, ndim, n, nin, inAxisStride, outAxisStride, inStrides, outStrides, inBase0, outBase0, lanes, isForward, (float)fct);
                }
                else
                {
                    var plan = Fourier.PocketFFTPlanCache.GetComplex(n);
                    if (batch && UseBatched(FftLaneWidth.Double, lanes, ComplexBatchBytes<double>(plan)))
                        RunC2CBatched<double>(plan, src, result, ax, ndim, n, nin, inAxisStride, outAxisStride, inStrides, outStrides, inBase0, outBase0, lanes, isForward, fct);
                    else RunC2C(src, result, ax, ndim, n, nin, inAxisStride, outAxisStride, inStrides, outStrides, inBase0, outBase0, lanes, isForward, fct, direct);
                }
            }
            else if (isForward)
            {
                if (useSingle)
                {
                    var plan = Fourier.PocketFFTPlanCacheF.GetReal(n);
                    if (batch && UseBatched(FftLaneWidth.Single, lanes, RealBatchBytes<float>(plan)))
                        RunR2CBatched<float>(plan, src, result, ax, ndim, n, nin, inAxisStride, outAxisStride, inStrides, outStrides, inBase0, outBase0, lanes, (float)fct);
                    else RunR2CF(src, result, ax, ndim, n, nin, inAxisStride, outAxisStride, inStrides, outStrides, inBase0, outBase0, lanes, (float)fct);
                }
                else
                {
                    var plan = Fourier.PocketFFTPlanCache.GetReal(n);
                    if (batch && UseBatched(FftLaneWidth.Double, lanes, RealBatchBytes<double>(plan)))
                        RunR2CBatched<double>(plan, src, result, ax, ndim, n, nin, inAxisStride, outAxisStride, inStrides, outStrides, inBase0, outBase0, lanes, fct);
                    else RunR2C(src, result, ax, ndim, n, nin, inAxisStride, outAxisStride, inStrides, outStrides, inBase0, outBase0, lanes, fct, direct);
                }
            }
            else
            {
                if (useSingle)
                {
                    var plan = Fourier.PocketFFTPlanCacheF.GetReal(n);
                    if (batch && UseBatched(FftLaneWidth.Single, lanes, RealBatchBytes<float>(plan)))
                        RunC2RBatched<float>(plan, src, result, ax, ndim, n, nin, inAxisStride, outAxisStride, inStrides, outStrides, inBase0, outBase0, lanes, (float)fct);
                    else RunC2RF(src, result, ax, ndim, n, nin, inAxisStride, outAxisStride, inStrides, outStrides, inBase0, outBase0, lanes, (float)fct);
                }
                else
                {
                    var plan = Fourier.PocketFFTPlanCache.GetReal(n);
                    if (batch && UseBatched(FftLaneWidth.Double, lanes, RealBatchBytes<double>(plan)))
                        RunC2RBatched<double>(plan, src, result, ax, ndim, n, nin, inAxisStride, outAxisStride, inStrides, outStrides, inBase0, outBase0, lanes, fct);
                    else RunC2R(src, result, ax, ndim, n, nin, inAxisStride, outAxisStride, inStrides, outStrides, inBase0, outBase0, lanes, fct, direct);
                }
            }

            GC.KeepAlive(src);
            if (copies > 1)
            {
                byte* data = (byte*)result.Address;
                int itemSize = result.itemsize;
                if (outAxisStride == 1)
                    NDIterRef.RepeatContiguousRow(data, nout * itemSize, copies);
                else
                {
                    // KEEPORDER puts broadcast batch axes first in physical memory
                    // for a repeated row. Each output frequency has adjacent copies.
                    for (long k = 0; k < nout; k++)
                        ILKernelGenerator.ReplicateFirstElement(data + k * copies * itemSize, copies, itemSize);
                }
            }

            if (roundTo.HasValue)
                RoundInPlace(result, roundTo.Value == NPTypeCode.Half);

            if (castTarget is not null)   // NB: NDArray overloads != element-wise; use `is not null`.
            {
                // Cast the loop-dtype result into the requested out (float64->complex128 sets imag=0;
                // float64->float32/float16 narrows), writing through out's own strides. Returns out.
                np.copyto(castTarget, result);
                return castTarget;
            }
            return result;
        }

        // Reject NaNs, infinities and extreme finite components before they can overflow
        // a butterfly. The converted input is double or pairs of doubles even in single mode.
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static bool BatchRange(NDArray src, bool single, double scale)
        {
            if (src.size == 0) return true;
            double limit = single ? 1e12 : 1e240;
            if (!(Math.Abs(scale) <= 1e6)) return false;
            var shape = src.Shape;
            int parts = src.GetTypeCode == NPTypeCode.Complex ? 2 : 1;
            double* start = (double*)src.Address + shape.offset * parts;
            if (shape.IsContiguous || shape.IsFContiguous)
                return InRange(start, shape.size * parts, limit);

            long width = shape.dimensions[^1], step = shape.strides[^1] * parts;
            for (long row = 0; row < shape.size / width; row++)
            {
                long index = row;
                double* p = start;
                for (int d = shape.NDim - 2; d >= 0; d--)
                {
                    p += index % shape.dimensions[d] * shape.strides[d] * parts;
                    index /= shape.dimensions[d];
                }
                if (step == parts)
                {
                    if (!InRange(p, width * parts, limit)) return false;
                }
                else
                {
                    for (long j = 0; j < width; j++, p += step)
                        if (!(Math.Abs(*p) <= limit) || parts == 2 && !(Math.Abs(p[1]) <= limit))
                            return false;
                }
            }
            return true;

            static bool InRange(double* p, long count, double limit)
            {
                long i = 0;
                if (Vector.IsHardwareAccelerated)
                {
                    var bound = new Vector<double>(limit);
                    for (; i <= count - Vector<double>.Count; i += Vector<double>.Count)
                        if (!Vector.LessThanOrEqualAll(Vector.Abs(Vector.Load(p + i)), bound))
                            return false;
                }
                for (; i < count; i++)
                    if (!(Math.Abs(p[i]) <= limit)) return false;
                return true;
            }
        }

        /// <summary>
        ///     Whether a complex-to-complex pass may write its result into the complex128 copy <see cref="Execute"/> just
        ///     converted the operand into: the copy is private to this call (<paramref name="src"/> is not the caller's
        ///     <paramref name="a"/>), the pass keeps the dtype (complex128 in and out) and the shape (the axis keeps its
        ///     length), and the copy's strides and offset are exactly the output layout NumPy's <c>empty_like(a, ...)</c>
        ///     gives (<paramref name="outShape"/>) - so the returned array is indistinguishable from a fresh output.
        /// </summary>
        /// <param name="a">The caller's operand.</param>
        /// <param name="src">The operand as the engine reads it: <paramref name="a"/> itself, or its dtype-converted copy.</param>
        /// <param name="inDtype">The dtype the engine reads.</param>
        /// <param name="outDtype">The dtype the engine writes.</param>
        /// <param name="outShape">The output's shape and layout (NumPy's <c>empty_like</c> order 'K').</param>
        /// <returns>True to transform <paramref name="src"/> in place and return it.</returns>
        private static bool ConvertedCopyIsTheOutput(NDArray a, NDArray src, NPTypeCode inDtype, NPTypeCode outDtype, Shape outShape)
        {
            if (ReferenceEquals(src, a) || inDtype != outDtype || !src.Shape.IsWriteable || src.Shape.offset != 0)
                return false;
            long[] dims = src.Shape.dimensions, strides = src.Shape.strides;
            long[] outDims = outShape.dimensions, outStrides = outShape.strides;
            if (dims.Length != outDims.Length)
                return false;
            for (int d = 0; d < dims.Length; d++)
                if (dims[d] != outDims[d] || strides[d] != outStrides[d])
                    return false;
            return true;
        }

        // NumPy's ufunc name for the out= cast-error message (matches the fft ufunc registration:
        // fft/ifft, rfft_n_even/rfft_n_odd by input parity, irfft).
        private static string UfuncName(bool isReal, bool isForward, long n)
        {
            if (!isReal) return isForward ? "fft" : "ifft";
            if (isForward) return (n % 2 == 0) ? "rfft_n_even" : "rfft_n_odd";
            return "irfft";
        }

        // Advance the all-but-axis odometer (rightmost non-axis dim fastest), updating both bases.
        private static void Advance(long[] idx, int ndim, int ax, NDArray src,
            long[] inStrides, long[] outStrides, ref long inBase, ref long outBase)
        {
            for (int d = ndim - 1; d >= 0; d--)
            {
                if (d == ax) continue;
                idx[d]++;
                inBase += inStrides[d];
                outBase += outStrides[d];
                if (idx[d] < src.Shape.dimensions[d]) return;
                idx[d] = 0;
                inBase -= src.Shape.dimensions[d] * inStrides[d];
                outBase -= src.Shape.dimensions[d] * outStrides[d];
            }
        }

        // Same layout as copy_input in _pocketfft_umath.cpp. All transform lengths
        // originate in the Int32 n argument, including the padded half-spectrum.
        private static void CopyInput<T>(T* src, long stride, T* dst, long count, long length) where T : unmanaged
        {
            var output = new Span<T>(dst, (int)length);
            if (stride == 1)
                new ReadOnlySpan<T>(src, (int)count).CopyTo(output);
            else if (stride == 0 && count != 0)
                output[..(int)count].Fill(*src);
            else
                for (long k = 0; k < count; k++)
                    dst[k] = src[k * stride];
            output[(int)count..].Clear();
        }

        // Same copy_input contract as above. width counts the doubles per
        // output sample, including the positive-zero imaginary component.
        private static void PackReal(NDArray a, long offset, long stride, double* dst, int width, long count, long length)
        {
            void* data = a.Address;
            switch (a.GetTypeCode)
            {
                case NPTypeCode.SByte: Pack((sbyte*)data + offset); break;
                case NPTypeCode.Byte: Pack((byte*)data + offset); break;
                case NPTypeCode.Int16: Pack((short*)data + offset); break;
                case NPTypeCode.Char:
                case NPTypeCode.UInt16: Pack((ushort*)data + offset); break;
                case NPTypeCode.Int32: Pack((int*)data + offset); break;
                case NPTypeCode.UInt32: Pack((uint*)data + offset); break;
                case NPTypeCode.Int64: Pack((long*)data + offset); break;
                case NPTypeCode.Double: Pack((double*)data + offset); break;
                default: throw new NotSupportedException();
            }

            void Pack<T>(T* src) where T : unmanaged, INumberBase<T>
            {
                if (width == 2)
                {
                    var output = (Cmplx*)dst;
                    if (stride == 0 && count > 0)
                        new Span<Cmplx>(output, (int)count).Fill(new Cmplx(double.CreateChecked(*src), 0.0));
                    else
                        for (long i = 0; i < count; i++, src += stride)
                            output[i] = new Cmplx(double.CreateChecked(*src), 0.0);
                    new Span<Cmplx>(output + count, (int)(length - count)).Clear();
                }
                else
                {
                    for (long i = 0; i < count; i++, src += stride)
                        dst[i] = double.CreateChecked(*src);
                    new Span<double>(dst + count, (int)(length - count)).Clear();
                }
            }
        }

        private static void RunC2C(NDArray src, NDArray result, int ax, int ndim, long n, long nin,
            long inAxisStride, long outAxisStride, long[] inStrides, long[] outStrides,
            long inBase0, long outBase0, long lanes, bool fwd, double fct, bool direct)
        {
            var plan = Fourier.PocketFFTPlanCache.GetComplex(n);
            Complex* ipAddr = (Complex*)src.Address;
            Complex* opAddr = (Complex*)result.Address;
            var bufArr = direct ? null : new Cmplx[n];
            var idx = new long[ndim];
            long inBase = inBase0, outBase = outBase0;
            long ncopy = nin <= n ? nin : n;
            fixed (Cmplx* scratch = bufArr)
            {
                for (long lane = 0; lane < lanes; lane++)
                {
                    // Complex and Cmplx both store a real double followed by an imaginary double.
                    Cmplx* buf = direct ? (Cmplx*)(opAddr + outBase) : scratch;
                    if (src.GetTypeCode == NPTypeCode.Complex)
                        CopyInput((Cmplx*)(ipAddr + inBase), inAxisStride, buf, ncopy, n);
                    else
                        PackReal(src, inBase, inAxisStride, (double*)buf, 2, ncopy, n);
                    plan.Exec(buf, fct, fwd);

                    if (!direct)
                        for (long k = 0; k < n; k++)
                            opAddr[outBase + k * outAxisStride] = new Complex(buf[k].r, buf[k].i);
                    if (lane + 1 < lanes) Advance(idx, ndim, ax, src, inStrides, outStrides, ref inBase, ref outBase);
                }
            }
        }

        private static void RunR2C(NDArray src, NDArray result, int ax, int ndim, long npts, long nin,
            long inAxisStride, long outAxisStride, long[] inStrides, long[] outStrides,
            long inBase0, long outBase0, long lanes, double fct, bool direct)
        {
            var plan = Fourier.PocketFFTPlanCache.GetReal(npts);
            double* ipAddr = (double*)src.Address;
            Complex* opAddr = (Complex*)result.Address;
            var bufArr = direct ? null : new double[npts];
            var idx = new long[ndim];
            long inBase = inBase0, outBase = outBase0;
            long ncopy = nin <= npts ? nin : npts;
            long half = (npts - 1) / 2;
            fixed (double* scratch = bufArr)
            {
                for (long lane = 0; lane < lanes; lane++)
                {
                    // Offset packed R0,R1,I1,... by one double. R1 and the remaining
                    // pairs then land at their final addresses, even for odd lengths.
                    double* buf = direct ? (double*)(opAddr + outBase) + 1 : scratch;
                    if (src.GetTypeCode == NPTypeCode.Double)
                        CopyInput(ipAddr + inBase, inAxisStride, buf, ncopy, npts);
                    else
                        PackReal(src, inBase, inAxisStride, buf, 1, ncopy, npts);
                    plan.Exec(buf, fct, true);

                    opAddr[outBase] = new Complex(buf[0], 0.0);
                    if (direct)
                    {
                        if ((npts & 1) == 0)
                            buf[npts] = 0.0; // imaginary part of the Nyquist bin
                    }
                    else
                    {
                        for (long kk = 1; kk <= half; kk++)
                            opAddr[outBase + kk * outAxisStride] = new Complex(buf[2 * kk - 1], buf[2 * kk]);
                        if ((npts & 1) == 0)
                            opAddr[outBase + (npts / 2) * outAxisStride] = new Complex(buf[npts - 1], 0.0);
                    }

                    if (lane + 1 < lanes) Advance(idx, ndim, ax, src, inStrides, outStrides, ref inBase, ref outBase);
                }
            }
        }

        private static void RunC2R(NDArray src, NDArray result, int ax, int ndim, long nout, long nin,
            long inAxisStride, long outAxisStride, long[] inStrides, long[] outStrides,
            long inBase0, long outBase0, long lanes, double fct, bool direct)
        {
            var plan = Fourier.PocketFFTPlanCache.GetReal(nout);
            Complex* ipAddr = (Complex*)src.Address;
            double* opAddr = (double*)result.Address;
            var bufArr = direct ? null : new double[nout];
            var idx = new long[ndim];
            long inBase = inBase0, outBase = outBase0;
            long half = (nout - 1) / 2;
            long ncopy = nin - 1; if (ncopy > half) ncopy = half; if (ncopy < 0) ncopy = 0;
            fixed (double* scratch = bufArr)
            {
                for (long lane = 0; lane < lanes; lane++)
                {
                    double* buf = direct ? opAddr + outBase : scratch;
                    // build FFTPACK half-complex buffer from the complex half-spectrum
                    buf[0] = nin >= 1 ? ipAddr[inBase].Real : 0.0;
                    if (nout > 1)
                    {
                        CopyInput(ipAddr + inBase + inAxisStride, inAxisStride, (Complex*)(buf + 1), ncopy, half);
                        if ((nout & 1) == 0)
                            buf[nout - 1] = (nout / 2 >= nin) ? 0.0 : ipAddr[inBase + (nout / 2) * inAxisStride].Real;
                    }

                    plan.Exec(buf, fct, false);

                    if (!direct)
                        for (long k = 0; k < nout; k++)
                            opAddr[outBase + k * outAxisStride] = buf[k];

                    if (lane + 1 < lanes) Advance(idx, ndim, ax, src, inStrides, outStrides, ref inBase, ref outBase);
                }
            }
        }

        // =====================================================================================
        // SINGLE-PRECISION lane runners — numpy's single fft loops (Ff->F / ff->F / Ff->f). These are
        // reached when the operand already matches a single loop WITHOUT a real->complex128 promotion:
        //   * fft/ifft/irfft of a COMPLEX64-precision value (a complex operand under floatPrec — the
        //     N-D intermediates: numpy's fft(complex64) is single, NOT round(double)); and
        //   * rfft of a float32 REAL input (numpy's ff->F loop).
        // (fft/ifft/irfft of a float32/float16 REAL input instead promote real->complex128 and run
        // DOUBLE + round — RoundInPlace — because numpy's own loop selection does; likewise rfft(float16).)
        // The operand is still the double/complex128 up-cast (lossless), narrowed to float on read; the
        // transform + fct run in the single engine; each result is up-cast float->double on write, so the
        // stored bytes are numpy's complex64/float32 result up-cast into complex128/float64.
        // =====================================================================================

        private static void RunC2CF(NDArray src, NDArray result, int ax, int ndim, long n, long nin,
            long inAxisStride, long outAxisStride, long[] inStrides, long[] outStrides,
            long inBase0, long outBase0, long lanes, bool fwd, float fct)
        {
            var plan = Fourier.PocketFFTPlanCacheF.GetComplex(n);
            Complex* ipAddr = (Complex*)src.Address;
            Complex* opAddr = (Complex*)result.Address;
            var bufArr = new CmplxF[n];
            var idx = new long[ndim];
            long inBase = inBase0, outBase = outBase0;
            long ncopy = nin <= n ? nin : n;
            fixed (CmplxF* buf = bufArr)
            {
                for (long lane = 0; lane < lanes; lane++)
                {
                    for (long k = 0; k < ncopy; k++)
                    {
                        Complex v = ipAddr[inBase + k * inAxisStride];
                        buf[k] = new CmplxF((float)v.Real, (float)v.Imaginary);
                    }
                    for (long k = ncopy; k < n; k++) buf[k] = new CmplxF(0f, 0f);

                    plan.Exec(buf, fct, fwd);

                    for (long k = 0; k < n; k++)
                    {
                        CmplxF v = buf[k];
                        opAddr[outBase + k * outAxisStride] = new Complex(v.r, v.i);
                    }
                    if (lane + 1 < lanes) Advance(idx, ndim, ax, src, inStrides, outStrides, ref inBase, ref outBase);
                }
            }
        }

        private static void RunR2CF(NDArray src, NDArray result, int ax, int ndim, long npts, long nin,
            long inAxisStride, long outAxisStride, long[] inStrides, long[] outStrides,
            long inBase0, long outBase0, long lanes, float fct)
        {
            var plan = Fourier.PocketFFTPlanCacheF.GetReal(npts);
            double* ipAddr = (double*)src.Address;
            Complex* opAddr = (Complex*)result.Address;
            var bufArr = new float[npts];
            var idx = new long[ndim];
            long inBase = inBase0, outBase = outBase0;
            long ncopy = nin <= npts ? nin : npts;
            long half = (npts - 1) / 2;
            fixed (float* buf = bufArr)
            {
                for (long lane = 0; lane < lanes; lane++)
                {
                    for (long k = 0; k < ncopy; k++) buf[k] = (float)ipAddr[inBase + k * inAxisStride];
                    for (long k = ncopy; k < npts; k++) buf[k] = 0f;

                    plan.Exec(buf, fct, true);

                    // pack FFTPACK half-complex R0,R1,I1,... into complex128 (float->double on write)
                    opAddr[outBase] = new Complex(buf[0], 0.0);
                    for (long kk = 1; kk <= half; kk++)
                        opAddr[outBase + kk * outAxisStride] = new Complex(buf[2 * kk - 1], buf[2 * kk]);
                    if ((npts & 1) == 0)
                        opAddr[outBase + (npts / 2) * outAxisStride] = new Complex(buf[npts - 1], 0.0);

                    if (lane + 1 < lanes) Advance(idx, ndim, ax, src, inStrides, outStrides, ref inBase, ref outBase);
                }
            }
        }

        private static void RunC2RF(NDArray src, NDArray result, int ax, int ndim, long nout, long nin,
            long inAxisStride, long outAxisStride, long[] inStrides, long[] outStrides,
            long inBase0, long outBase0, long lanes, float fct)
        {
            var plan = Fourier.PocketFFTPlanCacheF.GetReal(nout);
            Complex* ipAddr = (Complex*)src.Address;
            double* opAddr = (double*)result.Address;
            var bufArr = new float[nout];
            var idx = new long[ndim];
            long inBase = inBase0, outBase = outBase0;
            long half = (nout - 1) / 2;
            long ncopy = nin - 1; if (ncopy > half) ncopy = half; if (ncopy < 0) ncopy = 0;
            fixed (float* buf = bufArr)
            {
                for (long lane = 0; lane < lanes; lane++)
                {
                    // build FFTPACK half-complex buffer from the complex half-spectrum (double->float on read)
                    buf[0] = nin >= 1 ? (float)ipAddr[inBase].Real : 0f;
                    if (nout > 1)
                    {
                        for (long kk = 1; kk <= ncopy; kk++)
                        {
                            Complex v = ipAddr[inBase + kk * inAxisStride];
                            buf[2 * kk - 1] = (float)v.Real;
                            buf[2 * kk] = (float)v.Imaginary;
                        }
                        for (long kk = ncopy + 1; kk <= half; kk++)
                        {
                            buf[2 * kk - 1] = 0f;
                            buf[2 * kk] = 0f;
                        }
                        if ((nout & 1) == 0)
                            buf[nout - 1] = (nout / 2 >= nin) ? 0f : (float)ipAddr[inBase + (nout / 2) * inAxisStride].Real;
                    }

                    plan.Exec(buf, fct, false);

                    for (long k = 0; k < nout; k++)
                        opAddr[outBase + k * outAxisStride] = buf[k];   // float -> double on write

                    if (lane + 1 < lanes) Advance(idx, ndim, ax, src, inStrides, outStrides, ref inBase, ref outBase);
                }
            }
        }

        // Round every element of a freshly-computed DOUBLE result down to numpy's float32/float16 result
        // precision, stored back as double/complex128 — numpy computes float32/float16 fft in double and
        // casts the OUTPUT to complex64/float32/float16. `half`: round reals to float16 (irfft/hfft of a
        // float16 real input); otherwise float32 (all complex outputs, and float32 real outputs). Walks the
        // result through its own offset/strides (contiguous fast path + a full odometer for a strided out=).
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static void RoundInPlace(NDArray result, bool half)
        {
            long size = result.size;
            if (size == 0) return;
            int ndim = result.ndim;
            long[] dims = result.Shape.dimensions;
            long[] strides = result.Shape.strides;
            long off = result.Shape.offset;
            bool contig = result.Shape.IsContiguous;

            if (result.typecode == NPTypeCode.Complex)
            {
                Complex* p = (Complex*)result.Address;
                if (contig)
                    for (long i = 0; i < size; i++)
                    {
                        Complex z = p[off + i];
                        p[off + i] = half ? new Complex((double)(Half)z.Real, (double)(Half)z.Imaginary)
                                          : new Complex((double)(float)z.Real, (double)(float)z.Imaginary);
                    }
                else
                {
                    var idx = new long[ndim];
                    long b = off;
                    for (long i = 0; i < size; i++)
                    {
                        Complex z = p[b];
                        p[b] = half ? new Complex((double)(Half)z.Real, (double)(Half)z.Imaginary)
                                    : new Complex((double)(float)z.Real, (double)(float)z.Imaginary);
                        b = NextOffset(idx, dims, strides, ndim, b);
                    }
                }
            }
            else // Double (irfft/hfft real output)
            {
                double* p = (double*)result.Address;
                if (contig)
                    for (long i = 0; i < size; i++)
                        p[off + i] = half ? (double)(Half)p[off + i] : (double)(float)p[off + i];
                else
                {
                    var idx = new long[ndim];
                    long b = off;
                    for (long i = 0; i < size; i++)
                    {
                        p[b] = half ? (double)(Half)p[b] : (double)(float)p[b];
                        b = NextOffset(idx, dims, strides, ndim, b);
                    }
                }
            }
        }

        // Advance a C-order odometer over all dims (rightmost fastest), returning the next base offset.
        private static long NextOffset(long[] idx, long[] dims, long[] strides, int ndim, long cur)
        {
            for (int d = ndim - 1; d >= 0; d--)
            {
                idx[d]++;
                cur += strides[d];
                if (idx[d] < dims[d]) return cur;
                idx[d] = 0;
                cur -= dims[d] * strides[d];
            }
            return cur; // past the last element; value unused
        }
    }
}
