using System;
using System.Numerics;

namespace NumSharp.Backends.Kernels
{
    internal static unsafe class RangeFill
    {
        // arange has already stored the first two elements with the descriptor's
        // setitem. Integer progressions are modular at the lane width, so adding
        // a vector's worth of delta gives exactly start + i * delta after wrap.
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

        // Only the indices advance by addition. Never accumulate the rounded
        // floating step, and keep the multiply separate from the final add.
        internal static void Real<T>(T* dst, long n) where T : unmanaged, IFloatingPointIeee754<T>
        {
            T start = dst[0], delta = dst[1] - start;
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

        // np.fft's integer aranges multiplied by val. Avoid adding a zero
        // offset here, since that would erase a negative zero at DC.
        internal static void Frequencies(double* dst, long first, long n, double scale)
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
