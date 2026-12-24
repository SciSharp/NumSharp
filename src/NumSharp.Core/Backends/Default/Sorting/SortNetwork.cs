using System;
using System.Numerics;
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
            if (!Enabled(n) && !(bytes == 4 && WideEnabled(n))) return RadixSort.SortU32(keys, tmp, n, bytes, hist);
            Sort(keys, (int)n);
            return keys;
        }

        internal static bool WideEnabled(long n) =>
            Avx2.IsSupported && (n is >= 8 and <= 128 || ShortTail(n));

        // One to four elements past a power of two need no second network.
        // Sort the full prefix, then insert each remaining value in order.
        internal static bool ShortTail(long n) =>
            n is >= 32 and <= 516 && n - (1 << BitOperations.Log2((uint)n)) <= 4;

        private static int Prefix(int n) => ShortTail(n) ? 1 << BitOperations.Log2((uint)n) : n;

        private static void InsertTail<T>(T* data, int prefix, int n) where T : unmanaged, INumber<T>
        {
            for (int i = prefix; i < n; ++i)
            {
                T value = data[i];
                int lo = 0, hi = i;
                while (lo < hi)
                {
                    int mid = (lo + hi) / 2;
                    if (data[mid] <= value) lo = mid + 1;
                    else hi = mid;
                }
                if (lo == i) continue;
                new ReadOnlySpan<T>(data + lo, i - lo).CopyTo(new Span<T>(data + lo + 1, i - lo));
                data[lo] = value;
            }
        }

        // A contiguous integer row already contains the keys. Compare signed
        // keys as signed lanes so there is no per-element sign-bit conversion.
        internal static void SortSigned(int* keys, int n)
        {
            int prefix = Prefix(n);
            Network<uint, Vector256<uint>, WideIntLanes<int>>.Sort((uint*)keys, prefix, int.MaxValue);
            if (prefix != n) InsertTail(keys, prefix, n);
        }

        internal static void Sort(uint* keys, int n)
        {
            if (Avx2.IsSupported)
            {
                int prefix = Prefix(n);
                Network<uint, Vector256<uint>, WideIntLanes<uint>>.Sort(keys, prefix, uint.MaxValue);
                if (prefix != n) InsertTail(keys, prefix, n);
            }
            else
                Network<uint, Vector128<uint>, UIntLanes>.Sort(keys, n, uint.MaxValue);
        }

        // This entry is only for ordinary doubles after the key scan has
        // excluded NaNs and negative zero. Equal values have identical bits.
        internal static void SortDoubles(double* p, int n)
        {
            int prefix = Prefix(n);
            Network<double, Vector256<double>, DoubleLanes>.Sort(p, prefix, double.PositiveInfinity);
            if (prefix != n) InsertTail(p, prefix, n);
        }

        private interface ILanes<V> where V : unmanaged
        {
            static abstract V Adjacent(V v);
            static abstract V Across(V v, bool reverse);
            static virtual V Halves(V v, bool reverse) => v;
            static abstract V Flip(V v);
            static abstract void Split(ref V a, ref V b);
        }

        private readonly struct UIntLanes : ILanes<Vector128<uint>>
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

        // Each 128-bit half is first sorted independently. The final
        // merge compares mirrored lanes, then distances 2 and 1.
        private readonly struct WideIntLanes<T> : ILanes<Vector256<uint>> where T : unmanaged
        {
            private static Vector256<uint> Min(Vector256<uint> a, Vector256<uint> b) =>
                Vector256.Min(a.As<uint, T>(), b.As<uint, T>()).AsUInt32();

            private static Vector256<uint> Max(Vector256<uint> a, Vector256<uint> b) =>
                Vector256.Max(a.As<uint, T>(), b.As<uint, T>()).AsUInt32();

            public static Vector256<uint> Adjacent(Vector256<uint> v)
            {
                var b = Avx2.Shuffle(v, 0xb1);
                return Avx2.Blend(Min(v, b), Max(v, b), 0xaa);
            }

            public static Vector256<uint> Flip(Vector256<uint> v) =>
                Avx2.PermuteVar8x32(v, Vector256.Create(7u, 6u, 5u, 4u, 3u, 2u, 1u, 0u));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector256<uint> Across(Vector256<uint> v, bool reverse)
            {
                var b = reverse ? Avx2.Shuffle(v, 0x1b) : Avx2.Shuffle(v, 0x4e);
                return Avx2.Blend(Min(v, b), Max(v, b), 0xcc);
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector256<uint> Halves(Vector256<uint> v, bool reverse)
            {
                var b = reverse ? Flip(v) : Avx2.Permute2x128(v, v, 1);
                return Avx2.Blend(Min(v, b), Max(v, b), 0xf0);
            }

            public static void Split(ref Vector256<uint> a, ref Vector256<uint> b)
            {
                var lo = Min(a, b);
                b = Max(a, b);
                a = lo;
            }
        }

        // AVX supports four doubles even on processors without AVX2 integer shuffles.
        private readonly struct DoubleLanes : ILanes<Vector256<double>>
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

        // Reverse the upper of two sorted
        // runs, compare the halves, then halve the distance down to adjacent lanes.
        private static class Network<T, V, Q> where T : unmanaged where V : unmanaged where Q : struct, ILanes<V>
        {
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            private static V Load(T* p) => Unsafe.ReadUnaligned<V>(p);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            private static V SortLanes(V v)
            {
                v = Q.Adjacent(Q.Across(Q.Adjacent(v), true));
                return Lanes == 4 ? v : Q.Adjacent(Q.Across(Q.Halves(v, true), false));
            }

            private static int Lanes => sizeof(V) / sizeof(T);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            private static V Finish(V v) => Q.Adjacent(Q.Across(Q.Halves(v, false), false));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            private static void TwoVectors(ref V a, ref V b)
            {
                a = SortLanes(a);
                b = Q.Flip(SortLanes(b));
                Q.Split(ref a, ref b);
                a = Finish(a);
                b = Finish(b);
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            private static void FourVectors(T* keys)
            {
                V a = Load(keys), b = Load(keys + Lanes);
                V c = Load(keys + 2 * Lanes), d = Load(keys + 3 * Lanes);
                TwoVectors(ref a, ref b);
                TwoVectors(ref c, ref d);
                c = Q.Flip(c);
                d = Q.Flip(d);
                Q.Split(ref a, ref d);
                Q.Split(ref b, ref c);
                Q.Split(ref a, ref b);
                Q.Split(ref d, ref c);
                Unsafe.WriteUnaligned(keys, Finish(a));
                Unsafe.WriteUnaligned(keys + Lanes, Finish(b));
                Unsafe.WriteUnaligned(keys + 2 * Lanes, Finish(d));
                Unsafe.WriteUnaligned(keys + 3 * Lanes, Finish(c));
            }

            private static void Merge(T* p, int length)
            {
                int half = length / 2;
                for (int i = 0; i < half; i += Lanes)
                {
                    V a = Load(p + i);
                    V b = Q.Flip(Load(p + length - Lanes - i));
                    Q.Split(ref a, ref b);
                    Unsafe.WriteUnaligned(p + i, a);
                    Unsafe.WriteUnaligned(p + length - Lanes - i, Q.Flip(b));
                }
                for (int step = half / 2; step >= Lanes; step /= 2)
                {
                    for (int block = 0; block < length; block += step * 2)
                    for (int i = block; i < block + step; i += Lanes)
                    {
                        V a = Load(p + i);
                        V b = Load(p + i + step);
                        Q.Split(ref a, ref b);
                        Unsafe.WriteUnaligned(p + i, a);
                        Unsafe.WriteUnaligned(p + i + step, b);
                    }
                }
                for (int i = 0; i < length; i += Lanes)
                    Unsafe.WriteUnaligned(p + i, Finish(Load(p + i)));
            }

            [SkipLocalsInit]
            [MethodImpl(MethodImplOptions.AggressiveOptimization)]
            internal static void Sort(T* keys, int n, T largest)
            {
                if (n == Lanes)
                {
                    Unsafe.WriteUnaligned(keys, SortLanes(Load(keys)));
                    return;
                }
                // Padding lives in private storage. keys[n] might be the first
                // saved NaN, a neighbouring row or the start of a guard page.
                int width = (int)BitOperations.RoundUpToPowerOf2((uint)n);
                T* padded = stackalloc T[128];
                T* p = keys;
                if (n != width)
                {
                    // Above 128 the dispatcher admits only powers of two.
                    if (width > 128) throw new ArgumentOutOfRangeException(nameof(n));
                    p = padded;
                    new ReadOnlySpan<T>(keys, n).CopyTo(new Span<T>(p, n));
                    new Span<T>(p + n, width - n).Fill(largest);
                }
                if (width == 2 * Lanes)
                {
                    V a = Load(p), b = Load(p + Lanes);
                    TwoVectors(ref a, ref b);
                    Unsafe.WriteUnaligned(p, a);
                    Unsafe.WriteUnaligned(p + Lanes, b);
                }
                else
                {
                    for (int i = 0; i < width; i += 4 * Lanes) FourVectors(p + i);
                    for (int length = 8 * Lanes; length <= width; length *= 2)
                    for (int i = 0; i < width; i += length)
                        Merge(p + i, length);
                }
                if (p != keys)
                    new ReadOnlySpan<T>(p, n).CopyTo(new Span<T>(keys, n));
            }
        }
    }
}
