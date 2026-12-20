using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace NumSharp.Fourier
{
    /// <summary>
    /// The independent ik sums in pocketfft's passg, radfg and radbg. Pack
    /// adjacent ik values together and keep each output pair in registers.
    /// Each lane retains the scalar summation order, including the 4/2/1 and
    /// 2/1 groups. Do not contract the products with the following additions.
    /// </summary>
    internal static unsafe class RadixSums
    {
        // Scanning down a very wide column between consecutive terms loses
        // locality. Bound the size of the source pass before scanning its data.
        private const int MaxSourceBytes = 256 * 1024;

        internal static bool TryComplex<T>(long idl1, long ip, T* src, T* dst, T* roots, bool forward)
            where T : unmanaged, IFloatingPointIeee754<T>
        {
            // Cmplx and CmplxF are sequential pairs of real and imaginary
            // components. Width and the indices below are in scalar lanes.
            long width = idl1 * 2;
            if (!Avx.IsSupported || width % Vector256<T>.Count != 0 || !InRange(src, ip * width))
                return false;

            long half = (ip + 1) / 2;
            // Fold the direction into each imaginary root instead of allocating
            // passg's conjugated table per transform. The reflected output starts
            // with (-w1.i * h1.i - w2.i * h2.i, w1.i * h1.r + w2.i * h2.r).
            // Negating a completed sum would give the wrong sign on exact zero.
            var dir = Vector256.Create(forward ? T.NegativeZero : T.Zero);
            var flip = typeof(T) == typeof(double)
                ? Vector256.Create(-0.0, 0.0, -0.0, 0.0).As<double, T>()
                : Vector256.Create(-0f, 0f, -0f, 0f, -0f, 0f, -0f, 0f).As<float, T>();
            for (long l = 1; l < half; ++l)
            for (long k = 0; k < width; k += Vector256<T>.Count)
            {
                T* a = src + k, b = a + ip * width;
                var left = Vector256.Load(a) + Vector256.Load(a + width) * Vector256.Create(roots[2 * l])
                         + Vector256.Load(a + 2 * width) * Vector256.Create(roots[4 * l]);
                var im1 = Vector256.Create(roots[2 * l + 1]) ^ dir;
                var im2 = Vector256.Create(roots[4 * l + 1]) ^ dir;
                var right = AddSubtract(Swap(Vector256.Load(b - width)) * (im1 ^ flip),
                                            Swap(Vector256.Load(b - 2 * width)) * im2);

                long m = 2 * l, j = 3;
                a += 3 * width;
                b -= 3 * width;
                for (; j + 1 < half; j += 2, a += 2 * width, b -= 2 * width)
                {
                    long u = 2 * Next(ref m, l, ip);
                    long v = 2 * Next(ref m, l, ip);
                    left += Vector256.Load(a) * Vector256.Create(roots[u]) + Vector256.Load(a + width) * Vector256.Create(roots[v]);
                    var pair = Vector256.Load(b) * (Vector256.Create(roots[u + 1]) ^ dir)
                             + Vector256.Load(b - width) * (Vector256.Create(roots[v + 1]) ^ dir);
                    right = AddSubtract(right, Swap(pair));
                }
                if (j < half)
                {
                    long u = 2 * Next(ref m, l, ip);
                    left += Vector256.Load(a) * Vector256.Create(roots[u]);
                    right = AddSubtract(right, Swap(Vector256.Load(b)) * (Vector256.Create(roots[u + 1]) ^ dir));
                }

                left.Store(dst + l * width + k);
                right.Store(dst + (ip - l) * width + k);
            }
            return true;
        }

        // radfg reads cc and writes ch. radbg reverses those buffers.
        internal static bool TryReal<T>(long width, long ip, T* src, T* dst, T* roots)
            where T : unmanaged, IFloatingPointIeee754<T>
        {
            if (!Vector256.IsHardwareAccelerated || width % Vector256<T>.Count != 0 || !InRange(src, ip * width))
                return false;

            long half = (ip + 1) / 2;
            for (long l = 1; l < half; ++l)
            for (long k = 0; k < width; k += Vector256<T>.Count)
            {
                T* a = src + k, b = a + ip * width;
                var left = Vector256.Load(a) + Vector256.Load(a + width) * Vector256.Create(roots[2 * l])
                         + Vector256.Load(a + 2 * width) * Vector256.Create(roots[4 * l]);
                var right = Vector256.Load(b - width) * Vector256.Create(roots[2 * l + 1])
                          + Vector256.Load(b - 2 * width) * Vector256.Create(roots[4 * l + 1]);
                long m = 2 * l, j = 3;
                a += 3 * width;
                b -= 3 * width;
                for (; j + 3 < half; j += 4, a += 4 * width, b -= 4 * width)
                {
                    long i0 = 2 * Next(ref m, l, ip), i1 = 2 * Next(ref m, l, ip);
                    long i2 = 2 * Next(ref m, l, ip), i3 = 2 * Next(ref m, l, ip);
                    left += Vector256.Load(a) * Vector256.Create(roots[i0])
                          + Vector256.Load(a + width) * Vector256.Create(roots[i1])
                          + Vector256.Load(a + 2 * width) * Vector256.Create(roots[i2])
                          + Vector256.Load(a + 3 * width) * Vector256.Create(roots[i3]);
                    right += Vector256.Load(b) * Vector256.Create(roots[i0 + 1])
                           + Vector256.Load(b - width) * Vector256.Create(roots[i1 + 1])
                           + Vector256.Load(b - 2 * width) * Vector256.Create(roots[i2 + 1])
                           + Vector256.Load(b - 3 * width) * Vector256.Create(roots[i3 + 1]);
                }
                if (j + 1 < half)
                {
                    long i0 = 2 * Next(ref m, l, ip), i1 = 2 * Next(ref m, l, ip);
                    left += Vector256.Load(a) * Vector256.Create(roots[i0])
                          + Vector256.Load(a + width) * Vector256.Create(roots[i1]);
                    right += Vector256.Load(b) * Vector256.Create(roots[i0 + 1])
                           + Vector256.Load(b - width) * Vector256.Create(roots[i1 + 1]);
                    j += 2;
                    a += 2 * width;
                    b -= 2 * width;
                }
                if (j < half)
                {
                    long i0 = 2 * Next(ref m, l, ip);
                    left += Vector256.Load(a) * Vector256.Create(roots[i0]);
                    right += Vector256.Load(b) * Vector256.Create(roots[i0 + 1]);
                }

                left.Store(dst + l * width + k);
                right.Store(dst + (ip - l) * width + k);
            }
            return true;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static long Next(ref long index, long increment, long ip)
        {
            index += increment;
            if (index >= ip) index -= ip;
            return index;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector256<T> Swap<T>(Vector256<T> v) where T : unmanaged =>
            typeof(T) == typeof(double) ? Avx.Permute(v.AsDouble(), 5).As<double, T>()
                                        : Avx.Permute(v.AsSingle(), 0xb1).As<float, T>();

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector256<T> AddSubtract<T>(Vector256<T> a, Vector256<T> b) where T : unmanaged =>
            typeof(T) == typeof(double) ? Avx.AddSubtract(a.AsDouble(), b.AsDouble()).As<double, T>()
                                        : Avx.AddSubtract(a.AsSingle(), b.AsSingle()).As<float, T>();

        private static bool InRange<T>(T* data, long count) where T : unmanaged, IFloatingPointIeee754<T>
        {
            if (count > MaxSourceBytes / sizeof(T))
                return false;
            // Retain scalar NaN priority and exceptional arithmetic. These
            // bounds leave headroom even if every term adds with the same sign.
            var bound = Vector256.Create(T.CreateChecked(typeof(T) == typeof(double) ? 1e280 : 1e25));
            for (long k = 0; k < count; k += Vector256<T>.Count)
                if (!Vector256.LessThanAll(Vector256.Abs(Vector256.Load(data + k)), bound))
                    return false;
            return true;
        }
    }
}
