using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;

namespace NumSharp.Fourier
{
    /// <summary>
    /// The last (ido == 1) passg/radfg/radbg can be too narrow for RadixSums.
    /// Vectorize consecutive output frequencies instead. Each lane still uses
    /// pocketfft's original order of products and additions, including the
    /// different grouping in the complex and real passes.
    /// </summary>
    internal sealed unsafe class Frequencies<T> where T : unmanaged, IFloatingPointIeee754<T>
    {
        private readonly int n, half, width;
        private readonly T[] table;

        internal static Frequencies<T> Create(long ip, long l1, long ido, T* roots, bool complex)
        {
            // Bound the expanded table to 32 KiB and keep wide batches on the
            // existing path, which shares roots between independent inputs.
            if (!Vector256.IsHardwareAccelerated || ido != 1 || ip < 13 || ip > 89 || l1 > 8)
                return null;
            // For short radices, prefer RadixSums if it can already use
            // complete vectors. Scattering the frequencies costs more there.
            if (ip < 53 && (complex ? 2 * l1 : l1) % Vector256<T>.Count == 0)
                return null;
            return new Frequencies<T>((int)ip, (int)l1, roots);
        }

        private Frequencies(int ip, int lanes, T* roots)
        {
            n = ip;
            width = lanes;
            half = n / 2;
            int v = Vector256<T>.Count;
            table = new T[((half + v - 1) / v) * v * half * 2];
            // Group the plan's own twiddles in consumption order. Pad only the
            // final coefficient vector. The caller's buffers have no padding.
            for (int l = 0; l < half; l++)
            for (int j = 1; j <= half; j++)
            {
                int source = 2 * ((l + 1) * j % n);
                int offset = ((l / v) * half + j - 1) * 2 * v + l % v;
                table[offset] = roots[source];
                table[offset + v] = roots[source + 1];
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector256<T> Mul(T* w, T x) => Vector256.Load(w) * Vector256.Create(x);

        internal bool Complex(T* cc, T* ch, bool forward)
        {
            if (!RadixSums.InRange(cc, 2 * width * n))
                return false;

            // CH holds (sum.r, sum.i, difference.r, difference.i) per pair.
            // Apply the direction to differences before multiplication so the
            // real part of the reflected sum still starts with -w1.i * h1.i.
            for (int k = 0; k < width; k++)
            {
                T* src = cc + 2 * k * n;
                T* data = ch + 2 * k * n;
                data[0] = src[0];
                data[1] = src[1];
                for (int j = 1; j <= half; j++)
                {
                    T* a = src + 2 * j;
                    T* b = src + 2 * (n - j);
                    T* p = data + 2 + 4 * (j - 1);
                    p[0] = a[0] + b[0];
                    p[1] = a[1] + b[1];
                    T dr = a[0] - b[0], di = a[1] - b[1];
                    p[2] = forward ? -dr : dr;
                    p[3] = forward ? -di : di;
                }
            }

            int v = Vector256<T>.Count;
            fixed (T* weights = table)
            for (int k = 0; k < width; k++)
            {
                T* src = ch + 2 * k * n;
                T* dst = cc + 2 * k;
                T r = src[0], i = src[1];
                for (int j = 2; j < 2 * n; j += 4)
                {
                    r += src[j];
                    i += src[j + 1];
                }
                dst[0] = r;
                dst[1] = i;
                T* w = weights;
                for (int l = 1; l <= half; l += v)
                {
                    T* p = src + 2;
                    var ar = Vector256.Create(src[0]) + Mul(w, p[0]) + Mul(w + 2 * v, p[4]);
                    var ai = Vector256.Create(src[1]) + Mul(w, p[1]) + Mul(w + 2 * v, p[5]);
                    var br = Mul(w + v, -p[3]) - Mul(w + 3 * v, p[7]);
                    var bi = Mul(w + v, p[2]) + Mul(w + 3 * v, p[6]);
                    w += 4 * v;
                    p += 8;
                    int j = 2;
                    for (; j + 1 < half; j += 2, p += 8, w += 4 * v)
                    {
                        ar += Mul(w, p[0]) + Mul(w + 2 * v, p[4]);
                        ai += Mul(w, p[1]) + Mul(w + 2 * v, p[5]);
                        br -= Mul(w + v, p[3]) + Mul(w + 3 * v, p[7]);
                        bi += Mul(w + v, p[2]) + Mul(w + 3 * v, p[6]);
                    }
                    if (j < half)
                    {
                        ar += Mul(w, p[0]);
                        ai += Mul(w, p[1]);
                        br -= Mul(w + v, p[3]);
                        bi += Mul(w + v, p[2]);
                        w += 2 * v;
                    }
                    var lr = ar + br;
                    var li = ai + bi;
                    var hr = ar - br;
                    var hi = ai - bi;
                    for (int h = 0; h < v && l + h <= half; h++)
                    {
                        T* lo = dst + 2 * width * (l + h);
                        T* high = dst + 2 * width * (n - l - h);
                        lo[0] = lr[h];
                        lo[1] = li[h];
                        high[0] = hr[h];
                        high[1] = hi[h];
                    }
                }
            }
            return true;
        }

        internal bool Real(T* cc, T* ch, bool forward)
        {
            if (!RadixSums.InRange(cc, width * n))
                return false;
            // Forward outputs are packed in cc. Backward outputs go to ch.
            // Finish reading cc before the forward scatter overwrites it.
            if (forward)
            {
                for (int k = 0; k < width; k++)
                {
                    T* p = ch + k * n;
                    p[0] = cc[k];
                    for (int j = 1; j <= half; j++)
                    {
                        T a = cc[k + (n - j) * width], b = cc[k + j * width];
                        p[2 * j - 1] = a + b;
                        p[2 * j] = a - b;
                    }
                }
            }

            int v = Vector256<T>.Count;
            fixed (T* weights = table)
            for (int k = 0; k < width; k++)
            {
                T* src = ch + k * n;
                T* dst = forward ? cc + k * n : ch + k;
                if (!forward)
                {
                    // Use cc itself as packed scratch once the input has been
                    // checked. These columns are disjoint from the output.
                    src = cc + k * n;
                    for (int j = 1; j < n; j++)
                        src[j] *= T.One + T.One;
                }
                T dc = src[0];
                for (int j = 1; j < n; j += 2)
                    dc += src[j];
                *dst = dc;
                T* w = weights;
                for (int l = 1; l <= half; l += v)
                {
                    T* p = src + 1;
                    var a = Vector256.Create(src[0]) + Mul(w, p[0]) + Mul(w + 2 * v, p[2]);
                    var b = Mul(w + v, p[1]) + Mul(w + 3 * v, p[3]);
                    w += 4 * v;
                    p += 4;
                    int j = 2;
                    for (; j + 3 < half; j += 4, p += 8, w += 8 * v)
                    {
                        a += Mul(w, p[0]) + Mul(w + 2 * v, p[2]) + Mul(w + 4 * v, p[4]) + Mul(w + 6 * v, p[6]);
                        b += Mul(w + v, p[1]) + Mul(w + 3 * v, p[3]) + Mul(w + 5 * v, p[5]) + Mul(w + 7 * v, p[7]);
                    }
                    if (j + 1 < half)
                    {
                        a += Mul(w, p[0]) + Mul(w + 2 * v, p[2]);
                        b += Mul(w + v, p[1]) + Mul(w + 3 * v, p[3]);
                        w += 4 * v;
                        p += 4;
                        j += 2;
                    }
                    if (j < half)
                    {
                        a += Mul(w, p[0]);
                        b += Mul(w + v, p[1]);
                        w += 2 * v;
                    }
                    var lo = forward ? a : a - b;
                    var hi = forward ? b : a + b;
                    for (int h = 0; h < v && l + h <= half; h++)
                    {
                        dst[forward ? 2 * (l + h) - 1 : (l + h) * width] = lo[h];
                        dst[forward ? 2 * (l + h) : (n - l - h) * width] = hi[h];
                    }
                }
            }
            return true;
        }
    }
}
