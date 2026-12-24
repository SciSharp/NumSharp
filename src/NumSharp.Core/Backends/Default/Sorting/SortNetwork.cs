using System;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace NumSharp.Backends.Sorting
{
    /// <summary>Bitonic merge networks for short rows of values. Never swap indices with these kernels.</summary>
    internal static unsafe class SortNetwork
    {
        internal static bool Enabled(long n) =>
            n is >= 8 and <= 64 && Vector128.IsHardwareAccelerated &&
            (Sse41.IsSupported || System.Runtime.Intrinsics.Arm.AdvSimd.IsSupported);

        internal static uint* SortOrRadix(uint* keys, uint* tmp, long n, int bytes, long* hist)
        {
            if (!Enabled(n)) return RadixSort.SortU32(keys, tmp, n, bytes, hist);
            Sort(keys, (int)n);
            return keys;
        }

        internal static void Sort(uint* keys, int n) =>
            Network<uint, Vector128<uint>, UIntLanes>.Sort(keys, n, uint.MaxValue);

        // This entry is only for ordinary doubles after the key scan has
        // excluded NaNs and negative zero. Equal values have identical bits.
        internal static void SortDoubles(double* p, int n) =>
            Network<double, Vector256<double>, DoubleLanes>.Sort(p, n, double.PositiveInfinity);

        private interface IQuad<V> where V : unmanaged
        {
            static abstract V Adjacent(V v);
            static abstract V Across(V v, bool reverse);
            static abstract V Flip(V v);
            static abstract void Split(ref V a, ref V b);
        }

        private readonly struct UIntLanes : IQuad<Vector128<uint>>
        {
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            private static Vector128<uint> Pair(Vector128<uint> a, Vector128<uint> b, Vector128<uint> low)
                => Vector128.ConditionalSelect(low, Vector128.Min(a, b), Vector128.Max(a, b));

            public static Vector128<uint> Adjacent(Vector128<uint> v) =>
                Pair(v, Vector128.Shuffle(v, Vector128.Create(1u, 0u, 3u, 2u)),
                    Vector128.Create(uint.MaxValue, 0u, uint.MaxValue, 0u));

            public static Vector128<uint> Flip(Vector128<uint> v) =>
                Vector128.Shuffle(v, Vector128.Create(3u, 2u, 1u, 0u));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector128<uint> Across(Vector128<uint> v, bool reverse) =>
                Pair(v, reverse ? Flip(v) : Vector128.Shuffle(v, Vector128.Create(2u, 3u, 0u, 1u)),
                    Vector128.Create(ulong.MaxValue, 0UL).AsUInt32());

            public static void Split(ref Vector128<uint> a, ref Vector128<uint> b)
            {
                var lo = Vector128.Min(a, b);
                b = Vector128.Max(a, b);
                a = lo;
            }
        }

        // AVX supports four doubles even on processors without AVX2 integer shuffles.
        private readonly struct DoubleLanes : IQuad<Vector256<double>>
        {
            public static Vector256<double> Adjacent(Vector256<double> v)
            {
                var b = Avx.Permute(v, 5);
                return Avx.Blend(Avx.Min(v, b), Avx.Max(v, b), 10);
            }

            public static Vector256<double> Flip(Vector256<double> v) => Avx2.IsSupported
                ? Avx2.Permute4x64(v, 0x1B) : Avx.Permute(Avx.Permute2x128(v, v, 1), 5);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector256<double> Across(Vector256<double> v, bool reverse)
            {
                var b = reverse ? Flip(v) : Avx.Permute2x128(v, v, 1);
                return Avx.Blend(Avx.Min(v, b), Avx.Max(v, b), 12);
            }

            public static void Split(ref Vector256<double> a, ref Vector256<double> b)
            {
                var lo = Avx.Min(a, b);
                b = Avx.Max(a, b);
                a = lo;
            }
        }

        // A quad is four consecutive keys. Reverse the upper of two sorted
        // runs, compare the halves, then halve the distance down to adjacent lanes.
        private static class Network<T, V, Q> where T : unmanaged where V : unmanaged where Q : struct, IQuad<V>
        {
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            private static V Load(T* p) => Unsafe.ReadUnaligned<V>(p);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            private static V Four(V v) => Q.Adjacent(Q.Across(Q.Adjacent(v), true));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            private static V Finish(V v) => Q.Adjacent(Q.Across(v, false));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            private static void Eight(ref V a, ref V b)
            {
                a = Four(a);
                b = Q.Flip(Four(b));
                Q.Split(ref a, ref b);
                a = Finish(a);
                b = Finish(b);
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            private static void Sixteen(T* keys)
            {
                V a = Load(keys), b = Load(keys + 4);
                V c = Load(keys + 8), d = Load(keys + 12);
                Eight(ref a, ref b);
                Eight(ref c, ref d);
                c = Q.Flip(c);
                d = Q.Flip(d);
                Q.Split(ref a, ref d);
                Q.Split(ref b, ref c);
                Q.Split(ref a, ref b);
                Q.Split(ref d, ref c);
                Unsafe.WriteUnaligned(keys, Finish(a));
                Unsafe.WriteUnaligned(keys + 4, Finish(b));
                Unsafe.WriteUnaligned(keys + 8, Finish(d));
                Unsafe.WriteUnaligned(keys + 12, Finish(c));
            }

            private static void Merge(T* p, int length)
            {
                int half = length / 2;
                for (int i = 0; i < half; i += 4)
                {
                    V a = Load(p + i);
                    V b = Q.Flip(Load(p + length - 4 - i));
                    Q.Split(ref a, ref b);
                    Unsafe.WriteUnaligned(p + i, a);
                    Unsafe.WriteUnaligned(p + length - 4 - i, Q.Flip(b));
                }
                for (int step = half / 2; step >= 4; step /= 2)
                {
                    for (int block = 0; block < length; block += step * 2)
                    for (int i = block; i < block + step; i += 4)
                    {
                        V a = Load(p + i);
                        V b = Load(p + i + step);
                        Q.Split(ref a, ref b);
                        Unsafe.WriteUnaligned(p + i, a);
                        Unsafe.WriteUnaligned(p + i + step, b);
                    }
                }
                for (int i = 0; i < length; i += 4)
                    Unsafe.WriteUnaligned(p + i, Finish(Load(p + i)));
            }

            [SkipLocalsInit]
            [MethodImpl(MethodImplOptions.AggressiveOptimization)]
            internal static void Sort(T* keys, int n, T largest)
            {
                if (n == 8)
                {
                    V a = Load(keys), b = Load(keys + 4);
                    Eight(ref a, ref b);
                    Unsafe.WriteUnaligned(keys, a);
                    Unsafe.WriteUnaligned(keys + 4, b);
                    return;
                }

                // Padding lives in private storage. keys[n] might be the first
                // saved NaN, a neighbouring row or the start of a guard page.
                int width = n <= 16 ? 16 : n <= 32 ? 32 : 64;
                T* padded = stackalloc T[64];
                T* p = keys;
                if (n != width)
                {
                    p = padded;
                    new ReadOnlySpan<T>(keys, n).CopyTo(new Span<T>(p, n));
                    new Span<T>(p + n, width - n).Fill(largest);
                }
                for (int i = 0; i < width; i += 16) Sixteen(p + i);
                if (width >= 32) Merge(p, 32);
                if (width == 64)
                {
                    Merge(p + 32, 32);
                    Merge(p, 64);
                }
                if (p != keys)
                    new ReadOnlySpan<T>(p, n).CopyTo(new Span<T>(keys, n));
            }
        }
    }
}
