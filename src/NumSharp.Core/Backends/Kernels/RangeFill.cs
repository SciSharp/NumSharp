using System.Runtime.CompilerServices;
using System;
using System.Numerics;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace NumSharp.Backends.Kernels
{
    internal static unsafe class RangeFill
    {
        // arange has already stored the first two elements with the descriptor's
        // setitem. Integer progressions are modular at the lane width, so adding
        // a vector's worth of delta gives exactly start + i * delta after wrap.
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        internal static void Integers<T>(T* dst, long n) where T : unmanaged, IBinaryInteger<T>
        {
            T delta = unchecked(dst[1] - dst[0]);
            T next = unchecked(dst[1] + delta);
            long i = 2;
            if (Vector.IsHardwareAccelerated && n >= 64)
            {
                int width = Vector<T>.Count;
                Span<T> first = stackalloc T[width];
                for (int j = 0; j < width; j++)
                {
                    first[j] = next;
                    next = unchecked(next + delta);
                }
                var x = new Vector<T>(first);
                var step = new Vector<T>(unchecked(delta * T.CreateChecked(width)));
                for (; i <= n - width; i += width)
                {
                    x.Store(dst + i);
                    x += step;
                }
                next = x[0];
            }
            for (; i < n; i++)
            {
                dst[i] = next;
                next = unchecked(next + delta);
            }
        }

        // For a positive-zero start and unit step the indices are
        // exactly the requested values, up to the binary32 precision
        // boundary. Two independent sequences avoid a dependency per
        // store. Starting at zero keeps the stores aligned.
        private static void UnitRange(float* dst, long n)
        {
            var first = Vector256.Create(0f, 1, 2, 3, 4, 5, 6, 7);
            var second = first + Vector256.Create(8f);
            long i = 0;
            if (Avx512F.IsSupported && n <= 1L << 20)
            {
                var lo = Vector512.Create(first, second);
                var hi = lo + Vector512.Create(16f);
                var step = Vector512.Create(32f);
                for (; i <= n - 32; i += 32)
                {
                    lo.Store(dst + i);
                    hi.Store(dst + i + 16);
                    lo += step;
                    hi += step;
                }
            }
            else
            {
                var step = Vector256.Create(16f);
                for (; i <= n - 16; i += 16)
                {
                    first.Store(dst + i);
                    second.Store(dst + i + 8);
                    first += step;
                    second += step;
                }
            }
            for (; i < n; i++) dst[i] = i;
        }

        // Only the indices advance by addition. Never accumulate the rounded
        // floating step, and keep the multiply separate from the final add.
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        internal static void Real<T>(T* dst, long n) where T : unmanaged, IFloatingPointIeee754<T>
        {
            T start = dst[0], delta = dst[1] - start;
            // The .NET 10 general loop keeps up once the range spills
            // beyond 4 MiB. On .NET 8 the two sequences still win, using
            // 256-bit stores for the larger buffers.
#if NET10_0_OR_GREATER
            const long unitLimit = 1L << 20;
#else
            const long unitLimit = 1L << 24;
#endif
            if (typeof(T) == typeof(float) && Avx2.IsSupported && n >= 64 && n <= unitLimit &&
                start == T.Zero && !T.IsNegative(start) && delta == T.One)
            {
                UnitRange((float*)dst, n);
                return;
            }
            long i = 2;
            if (Vector.IsHardwareAccelerated && n >= 64 && T.IsFinite(start) && T.IsFinite(delta))
            {
                int width = Vector<T>.Count;
                long end = Math.Min(n, sizeof(T) == 4 ? 1L << 24 : 1L << 53);
                Span<T> seed = stackalloc T[width];
                for (int j = 0; j < width; j++) seed[j] = T.CreateChecked(j + 2);
                var index = new Vector<T>(seed);
                var advance = new Vector<T>(T.CreateChecked(width));
                var offset = new Vector<T>(start);
                var step = new Vector<T>(delta);
                for (; i <= end - width; i += width)
                {
                    (offset + index * step).Store(dst + i);
                    index += advance;
                }
            }
            for (; i < n; i++) dst[i] = start + T.CreateChecked(i) * delta;
        }

        // Cache the lane numbers so the loop can keep its running index in a register.
        private static readonly Vector<double> FirstIndices = CreateFirstIndices();

        private static Vector<double> CreateFirstIndices()
        {
            Span<double> lanes = stackalloc double[Vector<double>.Count];
            for (int j = 0; j < lanes.Length; j++)
                lanes[j] = j;
            return new Vector<double>(lanes);
        }

        // NumPy builds the ramp in float64, rounds the product before adding start,
        // then casts to the output dtype. Advance the exact indices, never the samples.
        // The caller handles exceptional steps, the tail and the exact endpoint.
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        internal static long Linspace<T>(T* dst, long count, double start, double step) where T : unmanaged
        {
            int width = Vector<double>.Count;
            int block = 2 * width;
            if (!Vector.IsHardwareAccelerated || count < block || count > 1L << 53 ||
                !double.IsFinite(start) || !double.IsFinite(step) || step == 0 ||
                (typeof(T) != typeof(double) && typeof(T) != typeof(float)))
                return 0;

            var index = FirstIndices;
            var offset = new Vector<double>(width);
            var advance = new Vector<double>(block);
            var scale = new Vector<double>(step);
            var origin = new Vector<double>(start);
            long i = 0;
            for (; i <= count - block; i += block, index += advance)
            {
                var first = index * scale + origin;
                var second = (index + offset) * scale + origin;
                if (typeof(T) == typeof(float))
                    Vector.Narrow(first, second).Store((float*)dst + i);
                else
                {
                    first.Store((double*)dst + i);
                    second.Store((double*)dst + i + width);
                }
            }
            return i;
        }

        // Zero-based arange and np.fft bins. Avoid adding a zero
        // offset here, since that would erase a negative zero at DC.
        internal static void ScaledIndices(double* dst, long first, long n, double scale)
        {
            long i = 0;
            if (Vector.IsHardwareAccelerated && n >= Vector<double>.Count && n <= 1L << 53)
            {
                int width = Vector<double>.Count;
                Span<double> seed = stackalloc double[width];
                for (int j = 0; j < width; j++) seed[j] = first + j;
                var index = new Vector<double>(seed);
                var advance = new Vector<double>(width);
                var step = new Vector<double>(scale);
                for (; i <= n - width; i += width)
                {
                    (index * step).Store(dst + i);
                    index += advance;
                }
            }
            for (; i < n; i++) dst[i] = (first + i) * scale;
        }
    }
}
