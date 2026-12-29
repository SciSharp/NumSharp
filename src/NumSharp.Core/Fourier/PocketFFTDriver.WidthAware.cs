using System;
using System.Buffers;
using System.Globalization;
using System.Numerics;
using System.Runtime.CompilerServices;
using NumSharp.Backends.Iteration;
using NumSharp.Fourier;

namespace NumSharp
{
    public static unsafe partial class PocketFFTDriver
    {
        private const int StackLength = 64;

        /// <summary>Transforms each lane along <paramref name="axis"/>, with cropping or zero-padding to <paramref name="n"/>.</summary>
        /// <param name="a">The input array.</param>
        /// <param name="n">The transform length.</param>
        /// <param name="axis">The transform axis.</param>
        /// <param name="isReal">Selects a real/Hermitian transform.</param>
        /// <param name="isForward">Selects the forward direction.</param>
        /// <param name="fct">The normalization factor, computed in the real dtype of the input.</param>
        /// <param name="out">Optional destination with the required shape.</param>
        /// <param name="floatPrec">Use the float32/float16 output width for the default destination.</param>
        /// <param name="effNormUnity">The effective normalization is None or backward, with a Python integer factor.</param>
        [NDScoped]
        private static NDArray ExecuteWidthAware(NDArray a, int n, int axis, bool isReal, bool isForward, double fct,
            NDArray @out, bool floatPrec, bool effNormUnity)
        {
            int ndim = a.ndim;
            if (ndim == 0)
                throw new ArgumentException("FFT requires an array with at least one dimension.");
            int ax = axis < 0 ? axis + ndim : axis;
            if (ax < 0 || ax >= ndim)
                throw new ArgumentOutOfRangeException(nameof(axis), string.Create(CultureInfo.InvariantCulture, $"axis {axis} is out of bounds for array of dimension {ndim}"));
            if (n < 1)
                throw new ArgumentException(string.Create(CultureInfo.InvariantCulture, $"Invalid number of FFT data points ({n}) specified."));

            bool realInput = isReal && isForward;
            bool realOutput = isReal && !isForward;
            NPTypeCode inputType = a.typecode;
            int outputLength = realInput ? n / 2 + 1 : n;

            // NumPy's legacy ufunc chooses the single loop when its operand and floating normalization factor match.
            // Its Python int factor for the backward norm chooses the double loop. Resolution precedes the out cast.
            if (realInput && inputType is NPTypeCode.Complex64 or NPTypeCode.Complex)
                throw new TypeError(
                    $"ufunc '{UfuncName(isReal, isForward, n)}' not supported for the input types, " +
                    "and the inputs could not be safely coerced to any supported types according to the casting rule ''safe''");

            bool singleLoop = !effNormUnity && (realInput ? inputType == NPTypeCode.Single : inputType == NPTypeCode.Complex64);
            NPTypeCode loopType = realOutput
                ? (singleLoop ? NPTypeCode.Single : NPTypeCode.Double)
                : (singleLoop ? NPTypeCode.Complex64 : NPTypeCode.Complex);
            floatPrec |= inputType is NPTypeCode.Half or NPTypeCode.Single or NPTypeCode.Complex64;
            NPTypeCode resultType = floatPrec
                ? (realOutput ? (inputType == NPTypeCode.Half ? NPTypeCode.Half : NPTypeCode.Single) : NPTypeCode.Complex64)
                : loopType;

            long[] dims = a.Shape.dimensions;
            if (@out is not null)
            {
                if (@out.ndim != ndim)
                    throw new ArgumentException("output array has wrong shape.");
                for (int d = 0; d < ndim; d++)
                    if (@out.Shape.dimensions[d] != (d == ax ? outputLength : dims[d]))
                        throw new ArgumentException("output array has wrong shape.");
                NumSharpException.ThrowIfNotWriteable(@out.Shape, "output array");

                NPTypeCode destinationType = @out.typecode;
                if (!NDIterCasting.CanCast(loopType, destinationType, NPY_CASTING.NPY_SAME_KIND_CASTING))
                    throw new UFuncOutputCastingError(UfuncName(isReal, isForward, n), 1, "same_kind",
                        loopType.AsNumpyDescr(), destinationType.AsNumpyDescr(), 2);
                // Common complex and real out dtypes can be written directly by the scatter step.
                // Real transforms can also store into complex or Decimal through the usual cast.
                resultType = !realOutput || destinationType is NPTypeCode.Half or NPTypeCode.Single or NPTypeCode.Double
                    ? destinationType
                    : loopType;
            }

            NDArray result = @out is not null && @out.typecode == resultType ? @out : null;
            if (result is null)
            {
                long[] outputDims = (long[])dims.Clone();
                outputDims[ax] = outputLength;
                result = a.TensorEngine.NewArray(resultType, Shape.NewLikeLayout(a.Shape, 'K', outputDims), false);
            }

            long lanes = 1;
            for (int d = 0; d < ndim; d++)
                if (d != ax)
                    lanes *= dims[d];
            if (lanes == 0)
                return @out ?? result;

            NDArray src = inputType is NPTypeCode.Complex64 or NPTypeCode.Complex or NPTypeCode.Half or NPTypeCode.Single or NPTypeCode.Double
                ? a
                : a.astype(realInput ? NPTypeCode.Double : NPTypeCode.Complex, copy: false);
            // Gathering a complete lane protects exact dense in-place transforms. A differently mapped output can
            // overwrite a future lane, so snapshot the input only when the buffers can overlap across lanes.
            if (ReferenceEquals(result, @out) && lanes > 1
                && !(ReferenceEquals(src, result) && (src.Shape.IsContiguous || src.Shape.IsFContiguous))
                && NDMemOverlap.SolveMayShareMemory(src, result, maxWork: 1) != MemOverlap.No)
                src = src.copy('K');

            if (singleLoop)
            {
                if (!isReal)
                {
                    if (resultType == NPTypeCode.Complex64)
                        RunC2CF<Complex64>(src, result, ax, n, lanes, isForward, (float)fct);
                    else
                        RunC2CF<Complex>(src, result, ax, n, lanes, isForward, (float)fct);
                }
                else if (realInput)
                {
                    if (resultType == NPTypeCode.Complex64)
                        RunR2CF<Complex64>(src, result, ax, n, lanes, (float)fct);
                    else
                        RunR2CF<Complex>(src, result, ax, n, lanes, (float)fct);
                }
                else if (resultType == NPTypeCode.Single)
                    RunC2RF<float>(src, result, ax, n, lanes, (float)fct);
                else if (resultType == NPTypeCode.Half)
                    RunC2RF<Half>(src, result, ax, n, lanes, (float)fct);
                else
                    RunC2RF<double>(src, result, ax, n, lanes, (float)fct);
            }
            else
            {
                switch (src.typecode)
                {
                    case NPTypeCode.Complex64: RunDouble<Complex64>(src, result, ax, n, lanes, isReal, isForward, fct); break;
                    case NPTypeCode.Half: RunDouble<Half>(src, result, ax, n, lanes, isReal, isForward, fct); break;
                    case NPTypeCode.Single: RunDouble<float>(src, result, ax, n, lanes, isReal, isForward, fct); break;
                    case NPTypeCode.Double: RunDouble<double>(src, result, ax, n, lanes, isReal, isForward, fct); break;
                    case NPTypeCode.Complex: RunDouble<Complex>(src, result, ax, n, lanes, isReal, isForward, fct); break;
                    default: throw new NotSupportedException($"FFT input type {src.typecode} is unsupported.");
                }
            }

            GC.KeepAlive(src);
            if (@out is not null && !ReferenceEquals(result, @out))
            {
                np.copyto(@out, result);
                return @out;
            }
            return result;
        }

        private static void RunDouble<TIn>(NDArray src, NDArray result, int ax, int n, long lanes, bool real, bool forward, double fct)
            where TIn : unmanaged
        {
            if (!real)
            {
                if (result.typecode == NPTypeCode.Complex64)
                    RunC2C<TIn, Complex64>(src, result, ax, n, lanes, forward, fct);
                else
                    RunC2C<TIn, Complex>(src, result, ax, n, lanes, forward, fct);
            }
            else if (forward)
            {
                if (result.typecode == NPTypeCode.Complex64)
                    RunR2C<TIn, Complex64>(src, result, ax, n, lanes, fct);
                else
                    RunR2C<TIn, Complex>(src, result, ax, n, lanes, fct);
            }
            else if (result.typecode == NPTypeCode.Half)
                RunC2R<TIn, Half>(src, result, ax, n, lanes, fct);
            else if (result.typecode == NPTypeCode.Single)
                RunC2R<TIn, float>(src, result, ax, n, lanes, fct);
            else
                RunC2R<TIn, double>(src, result, ax, n, lanes, fct);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Cmplx ReadComplex<T>(T* cell) where T : unmanaged
        {
            if (typeof(T) == typeof(Complex))
            {
                Complex z = *(Complex*)cell;
                return new Cmplx(z.Real, z.Imaginary);
            }
            if (typeof(T) == typeof(Complex64))
            {
                Complex64 z = *(Complex64*)cell;
                return new Cmplx(z.Real, z.Imaginary);
            }
            return new Cmplx(ReadReal(cell), 0);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static double ReadReal<T>(T* cell) where T : unmanaged
        {
            if (typeof(T) == typeof(float))
                return *(float*)cell;
            if (typeof(T) == typeof(Half))
                return Utilities.Converts.ToDouble(*(Half*)cell);
            return *(double*)cell;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void StoreComplex<T>(T* cell, double real, double imag) where T : unmanaged
        {
            if (typeof(T) == typeof(Complex64))
                *(Complex64*)cell = new Complex64((float)real, (float)imag);
            else
                *(Complex*)cell = new Complex(real, imag);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void StoreComplex<T>(T* cell, float real, float imag) where T : unmanaged
        {
            if (typeof(T) == typeof(Complex64))
                *(Complex64*)cell = new Complex64(real, imag);
            else
                *(Complex*)cell = new Complex(real, imag);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void StoreReal<T>(T* cell, double value) where T : unmanaged
        {
            if (typeof(T) == typeof(Half))
                *(Half*)cell = Utilities.Converts.ToHalf(value);
            else if (typeof(T) == typeof(float))
                *(float*)cell = (float)value;
            else
                *(double*)cell = value;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void StoreReal<T>(T* cell, float value) where T : unmanaged
        {
            if (typeof(T) == typeof(Half))
                *(Half*)cell = Utilities.Converts.ToHalf(value);
            else if (typeof(T) == typeof(float))
                *(float*)cell = value;
            else
                *(double*)cell = value;
        }

        private readonly ref struct TransformBuffer<T> where T : unmanaged
        {
            private readonly T[] _rented;
            internal readonly Span<T> Span;

            internal TransformBuffer(Span<T> stack, int length)
            {
                _rented = stack.Length >= length ? null : ArrayPool<T>.Shared.Rent(length);
                Span = _rented is null ? stack[..length] : _rented.AsSpan(0, length);
            }

            public void Dispose()
            {
                if (_rented is not null)
                    ArrayPool<T>.Shared.Return(_rented);
            }
        }

        private static void Advance(Span<long> indices, int axis, long[] dims, long[] inputStrides, long[] outputStrides,
            ref long inputBase, ref long outputBase)
        {
            for (int d = dims.Length - 1; d >= 0; d--)
            {
                if (d == axis)
                    continue;
                indices[d]++;
                inputBase += inputStrides[d];
                outputBase += outputStrides[d];
                if (indices[d] < dims[d])
                    return;
                indices[d] = 0;
                inputBase -= dims[d] * inputStrides[d];
                outputBase -= dims[d] * outputStrides[d];
            }
        }

        private static void RunC2C<TIn, TOut>(NDArray src, NDArray result, int ax, int n, long lanes, bool forward, double fct)
            where TIn : unmanaged
            where TOut : unmanaged
        {
            PocketFFTComplexPlan plan = PocketFFTPlanCache.GetComplex(n);
            if (TryBatch<double, TIn, TOut>(plan, src, result, ax, n, lanes, forward, fct))
                return;
            TIn* ip = (TIn*)src.Address;
            TOut* output = (TOut*)result.Address;
            long[] dims = src.Shape.dimensions;
            long[] inputStrides = src.Shape.strides;
            long[] outputStrides = result.Shape.strides;
            long inputStep = inputStrides[ax], outputStep = outputStrides[ax];
            long inputBase = src.Shape.offset, outputBase = result.Shape.offset;
            long copied = Math.Min(dims[ax], n);
            Span<long> indices = dims.Length <= StackLength ? stackalloc long[dims.Length] : new long[dims.Length];
            Span<Cmplx> stack = n <= StackLength ? stackalloc Cmplx[n] : default;
            using TransformBuffer<Cmplx> scratch = new(stack, n);

            fixed (Cmplx* buffer = scratch.Span)
            {
                for (long lane = 0; lane < lanes; lane++)
                {
                    for (long k = 0; k < copied; k++)
                        buffer[k] = ReadComplex(ip + inputBase + k * inputStep);
                    for (long k = copied; k < n; k++)
                        buffer[k] = default;

                    plan.Exec(buffer, fct, forward);

                    for (long k = 0; k < n; k++)
                    {
                        Cmplx point = buffer[k];
                        StoreComplex(output + outputBase + k * outputStep, point.r, point.i);
                    }

                    if (lane + 1 < lanes)
                        Advance(indices, ax, dims, inputStrides, outputStrides, ref inputBase, ref outputBase);
                }
            }
        }

        private static void RunR2C<TIn, TOut>(NDArray src, NDArray result, int ax, int n, long lanes, double fct)
            where TIn : unmanaged
            where TOut : unmanaged
        {
            PocketFFTRealPlan plan = PocketFFTPlanCache.GetReal(n);
            if (TryBatch<double, TIn, TOut>(plan, src, result, ax, n, lanes, true, fct))
                return;
            TIn* ip = (TIn*)src.Address;
            TOut* output = (TOut*)result.Address;
            long[] dims = src.Shape.dimensions;
            long[] inputStrides = src.Shape.strides;
            long[] outputStrides = result.Shape.strides;
            long inputStep = inputStrides[ax], outputStep = outputStrides[ax];
            long inputBase = src.Shape.offset, outputBase = result.Shape.offset;
            long copied = Math.Min(dims[ax], n);
            long half = (n - 1) / 2;
            Span<long> indices = dims.Length <= StackLength ? stackalloc long[dims.Length] : new long[dims.Length];
            Span<double> stack = n <= StackLength ? stackalloc double[n] : default;
            using TransformBuffer<double> scratch = new(stack, n);

            fixed (double* buffer = scratch.Span)
            {
                for (long lane = 0; lane < lanes; lane++)
                {
                    for (long k = 0; k < copied; k++)
                        buffer[k] = ReadReal(ip + inputBase + k * inputStep);
                    for (long k = copied; k < n; k++)
                        buffer[k] = 0.0;

                    plan.Exec(buffer, fct, true);

                    StoreComplex(output + outputBase, buffer[0], 0.0);
                    for (long k = 1; k <= half; k++)
                        StoreComplex(output + outputBase + k * outputStep, buffer[2 * k - 1], buffer[2 * k]);
                    if ((n & 1) == 0)
                        StoreComplex(output + outputBase + (n / 2) * outputStep, buffer[n - 1], 0.0);

                    if (lane + 1 < lanes)
                        Advance(indices, ax, dims, inputStrides, outputStrides, ref inputBase, ref outputBase);
                }
            }
        }

        private static void RunC2R<TIn, TOut>(NDArray src, NDArray result, int ax, int n, long lanes, double fct)
            where TIn : unmanaged
            where TOut : unmanaged
        {
            PocketFFTRealPlan plan = PocketFFTPlanCache.GetReal(n);
            if (TryBatch<double, TIn, TOut>(plan, src, result, ax, n, lanes, false, fct))
                return;
            TIn* ip = (TIn*)src.Address;
            TOut* output = (TOut*)result.Address;
            long[] dims = src.Shape.dimensions;
            long[] inputStrides = src.Shape.strides;
            long[] outputStrides = result.Shape.strides;
            long inputStep = inputStrides[ax], outputStep = outputStrides[ax];
            long inputBase = src.Shape.offset, outputBase = result.Shape.offset;
            long inputLength = dims[ax];
            long half = (n - 1) / 2;
            long copied = Math.Clamp(inputLength - 1, 0, half);
            Span<long> indices = dims.Length <= StackLength ? stackalloc long[dims.Length] : new long[dims.Length];
            Span<double> stack = n <= StackLength ? stackalloc double[n] : default;
            using TransformBuffer<double> scratch = new(stack, n);

            fixed (double* buffer = scratch.Span)
            {
                for (long lane = 0; lane < lanes; lane++)
                {
                    buffer[0] = inputLength > 0 ? ReadComplex(ip + inputBase).r : 0.0;
                    for (long k = 1; k <= copied; k++)
                    {
                        Cmplx point = ReadComplex(ip + inputBase + k * inputStep);
                        buffer[2 * k - 1] = point.r;
                        buffer[2 * k] = point.i;
                    }
                    for (long k = copied + 1; k <= half; k++)
                    {
                        buffer[2 * k - 1] = 0.0;
                        buffer[2 * k] = 0.0;
                    }
                    if ((n & 1) == 0)
                        buffer[n - 1] = (n / 2 < inputLength) ? ReadComplex(ip + inputBase + (n / 2) * inputStep).r : 0.0;

                    plan.Exec(buffer, fct, false);

                    for (long k = 0; k < n; k++)
                        StoreReal(output + outputBase + k * outputStep, buffer[k]);

                    if (lane + 1 < lanes)
                        Advance(indices, ax, dims, inputStrides, outputStrides, ref inputBase, ref outputBase);
                }
            }
        }

        private static void RunC2CF<TOut>(NDArray src, NDArray result, int ax, int n, long lanes, bool forward, float fct)
            where TOut : unmanaged
        {
            PocketFFTComplexPlanF plan = PocketFFTPlanCacheF.GetComplex(n);
            if (TryBatch<float, Complex64, TOut>(plan, src, result, ax, n, lanes, forward, fct))
                return;
            Complex64* ip = (Complex64*)src.Address;
            TOut* output = (TOut*)result.Address;
            long[] dims = src.Shape.dimensions;
            long[] inputStrides = src.Shape.strides;
            long[] outputStrides = result.Shape.strides;
            long inputStep = inputStrides[ax], outputStep = outputStrides[ax];
            long inputBase = src.Shape.offset, outputBase = result.Shape.offset;
            long copied = Math.Min(dims[ax], n);
            Span<long> indices = dims.Length <= StackLength ? stackalloc long[dims.Length] : new long[dims.Length];
            Span<CmplxF> stack = n <= StackLength ? stackalloc CmplxF[n] : default;
            using TransformBuffer<CmplxF> scratch = new(stack, n);

            fixed (CmplxF* buffer = scratch.Span)
            {
                for (long lane = 0; lane < lanes; lane++)
                {
                    for (long k = 0; k < copied; k++)
                    {
                        Complex64 point = ip[inputBase + k * inputStep];
                        buffer[k] = new CmplxF(point.Real, point.Imaginary);
                    }
                    for (long k = copied; k < n; k++)
                        buffer[k] = default;

                    plan.Exec(buffer, fct, forward);

                    for (long k = 0; k < n; k++)
                    {
                        CmplxF point = buffer[k];
                        StoreComplex(output + outputBase + k * outputStep, point.r, point.i);
                    }

                    if (lane + 1 < lanes)
                        Advance(indices, ax, dims, inputStrides, outputStrides, ref inputBase, ref outputBase);
                }
            }
        }

        private static void RunR2CF<TOut>(NDArray src, NDArray result, int ax, int n, long lanes, float fct)
            where TOut : unmanaged
        {
            PocketFFTRealPlanF plan = PocketFFTPlanCacheF.GetReal(n);
            if (TryBatch<float, float, TOut>(plan, src, result, ax, n, lanes, true, fct))
                return;
            float* ip = (float*)src.Address;
            TOut* output = (TOut*)result.Address;
            long[] dims = src.Shape.dimensions;
            long[] inputStrides = src.Shape.strides;
            long[] outputStrides = result.Shape.strides;
            long inputStep = inputStrides[ax], outputStep = outputStrides[ax];
            long inputBase = src.Shape.offset, outputBase = result.Shape.offset;
            long copied = Math.Min(dims[ax], n);
            long half = (n - 1) / 2;
            Span<long> indices = dims.Length <= StackLength ? stackalloc long[dims.Length] : new long[dims.Length];
            Span<float> stack = n <= StackLength ? stackalloc float[n] : default;
            using TransformBuffer<float> scratch = new(stack, n);

            fixed (float* buffer = scratch.Span)
            {
                for (long lane = 0; lane < lanes; lane++)
                {
                    for (long k = 0; k < copied; k++)
                        buffer[k] = ip[inputBase + k * inputStep];
                    for (long k = copied; k < n; k++)
                        buffer[k] = 0f;

                    plan.Exec(buffer, fct, true);

                    StoreComplex(output + outputBase, buffer[0], 0f);
                    for (long k = 1; k <= half; k++)
                        StoreComplex(output + outputBase + k * outputStep, buffer[2 * k - 1], buffer[2 * k]);
                    if ((n & 1) == 0)
                        StoreComplex(output + outputBase + (n / 2) * outputStep, buffer[n - 1], 0f);

                    if (lane + 1 < lanes)
                        Advance(indices, ax, dims, inputStrides, outputStrides, ref inputBase, ref outputBase);
                }
            }
        }

        private static void RunC2RF<TOut>(NDArray src, NDArray result, int ax, int n, long lanes, float fct)
            where TOut : unmanaged
        {
            PocketFFTRealPlanF plan = PocketFFTPlanCacheF.GetReal(n);
            if (TryBatch<float, Complex64, TOut>(plan, src, result, ax, n, lanes, false, fct))
                return;
            Complex64* ip = (Complex64*)src.Address;
            TOut* output = (TOut*)result.Address;
            long[] dims = src.Shape.dimensions;
            long[] inputStrides = src.Shape.strides;
            long[] outputStrides = result.Shape.strides;
            long inputStep = inputStrides[ax], outputStep = outputStrides[ax];
            long inputBase = src.Shape.offset, outputBase = result.Shape.offset;
            long inputLength = dims[ax];
            long half = (n - 1) / 2;
            long copied = Math.Clamp(inputLength - 1, 0, half);
            Span<long> indices = dims.Length <= StackLength ? stackalloc long[dims.Length] : new long[dims.Length];
            Span<float> stack = n <= StackLength ? stackalloc float[n] : default;
            using TransformBuffer<float> scratch = new(stack, n);

            fixed (float* buffer = scratch.Span)
            {
                for (long lane = 0; lane < lanes; lane++)
                {
                    buffer[0] = inputLength > 0 ? ip[inputBase].Real : 0f;
                    for (long k = 1; k <= copied; k++)
                    {
                        Complex64 point = ip[inputBase + k * inputStep];
                        buffer[2 * k - 1] = point.Real;
                        buffer[2 * k] = point.Imaginary;
                    }
                    for (long k = copied + 1; k <= half; k++)
                    {
                        buffer[2 * k - 1] = 0f;
                        buffer[2 * k] = 0f;
                    }
                    if ((n & 1) == 0)
                        buffer[n - 1] = (n / 2 < inputLength) ? ip[inputBase + (n / 2) * inputStep].Real : 0f;

                    plan.Exec(buffer, fct, false);

                    for (long k = 0; k < n; k++)
                        StoreReal(output + outputBase + k * outputStep, buffer[k]);

                    if (lane + 1 < lanes)
                        Advance(indices, ax, dims, inputStrides, outputStrides, ref inputBase, ref outputBase);
                }
            }
        }
    }
}
