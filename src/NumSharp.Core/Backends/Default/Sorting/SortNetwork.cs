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
            if (bytes == 4 && n is >= 4096 and <= 131072 && Avx2.IsSupported)
            {
                if (n <= 32768 && AxisSort.TryWidePrefix(keys, tmp, (int)n, (int*)hist)) return keys;
                VectorKeySort.Sort(keys, tmp, (int)n);
                return keys;
            }
            if (!Enabled(n) && !(bytes == 4 && WideEnabled(n))) return RadixSort.SortU32(keys, tmp, n, bytes, hist);
            Sort(keys, (int)n);
            return keys;
        }

        internal static bool WideEnabled(long n) =>
            Avx2.IsSupported && (n is >= 8 and <= 128 or >= 896 and <= 1024 || ShortTail(n));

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

        // This entry is only for ordinary doubles after the caller has
        // excluded NaNs and negative zero. Equal values have identical bits.
        internal static void SortDoubles(double* p, int n)
        {
            int prefix = Prefix(n);
            Network<double, Vector256<double>, DoubleLanes>.Sort(p, prefix, double.PositiveInfinity);
            if (prefix != n) InsertTail(p, prefix, n);
        }

        // Signed and unsigned 32-bit values that fit the corresponding
        // 16-bit range can share one unsigned network. The preflight
        // touches only private storage until every lane is known to fit.
        [SkipLocalsInit]
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        internal static bool TryPacked(uint* values, int n, bool signed)
        {
            int count = Prefix(n);
            if (count < 32 || (count & 7) != 0 || count > 1024) return false;
            uint sign = signed ? 32768u : 0u;
            var bias = Vector256.Create(sign);
            ushort* keys = stackalloc ushort[1024];
            var check = Vector256<uint>.Zero;
            for (int i = 0; i <= count - 16; i += 16)
            {
                var a = Avx.LoadVector256(values + i) + bias;
                var b = Avx.LoadVector256(values + i + 8) + bias;
                check |= a | b;
                Avx2.PackUnsignedSaturate(a.AsInt32(), b.AsInt32()).Store(keys + i);
            }
            if ((count & 8) != 0)
            {
                var a = Avx.LoadVector256(values + count - 8) + bias;
                check |= a;
                Sse41.PackUnsignedSaturate(a.GetLower().AsInt32(), a.GetUpper().AsInt32()).Store(keys + count - 8);
            }
            if (!Vector256.EqualsAll(check >> 16, Vector256<uint>.Zero)) return false;
            Network<ushort, Vector256<ushort>, ShortLanes>.Sort(keys, count, ushort.MaxValue);
            for (int i = 0; i < count; i += 8)
                (Avx2.ConvertToVector256Int32(keys + i).AsUInt32() - bias).Store(values + i);
            if (count != n)
            {
                if (signed) InsertTail((int*)values, count, n);
                else InsertTail(values, count, n);
            }
            return true;
        }

        private readonly struct ShortLanes : ILanes<Vector256<ushort>>
        {
            // Sort independent columns first. Each stage then combines
            // adjacent sorted strips into one twice as wide. Fold the
            // second strip back across the first and compare mirrored
            // rows, then repeat within each half down to a single row.
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            private static void Fold(ref Vector256<ushort> a, ref Vector256<ushort> b, int width)
            {
                b = width switch
                {
                    2 => FlipTwo(b),
                    4 => FlipFour(b),
                    8 => FlipEight(b),
                    _ => Flip(b)
                };
                Split(ref a, ref b);
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            private static Vector256<ushort> Row(Vector256<ushort> v, int width) => width switch
            {
                2 => Adjacent(v),
                4 => Adjacent(Across(v, true)),
                8 => Adjacent(Across(Halves(v, true), false)),
                _ => Adjacent(Across(Halves(Outer(v, true), false), false))
            };

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            private static void Strip(ref Vector256<ushort> a, ref Vector256<ushort> b,
                ref Vector256<ushort> c, ref Vector256<ushort> d, ref Vector256<ushort> e, ref Vector256<ushort> f,
                ref Vector256<ushort> g, ref Vector256<ushort> h, int width)
            {
                Fold(ref a, ref h, width); Fold(ref b, ref g, width); Fold(ref c, ref f, width); Fold(ref d, ref e, width);
                Fold(ref a, ref d, width); Fold(ref b, ref c, width); Fold(ref e, ref h, width); Fold(ref f, ref g, width);
                Fold(ref a, ref b, width); Fold(ref c, ref d, width); Fold(ref e, ref f, width); Fold(ref g, ref h, width);
                a = Row(a, width); b = Row(b, width); c = Row(c, width); d = Row(d, width);
                e = Row(e, width); f = Row(f, width); g = Row(g, width); h = Row(h, width);
            }

            [MethodImpl(MethodImplOptions.AggressiveOptimization)]
            internal static void EightVectors(ushort* p)
            {
                var a = Avx.LoadVector256(p); var b = Avx.LoadVector256(p + 16);
                var c = Avx.LoadVector256(p + 32); var d = Avx.LoadVector256(p + 48);
                var e = Avx.LoadVector256(p + 64); var f = Avx.LoadVector256(p + 80);
                var g = Avx.LoadVector256(p + 96); var h = Avx.LoadVector256(p + 112);
                Split(ref a, ref c); Split(ref b, ref d); Split(ref e, ref g); Split(ref f, ref h);
                Split(ref a, ref e); Split(ref b, ref f); Split(ref c, ref g); Split(ref d, ref h);
                Split(ref a, ref b); Split(ref c, ref d); Split(ref e, ref f); Split(ref g, ref h);
                Split(ref c, ref e); Split(ref d, ref f);
                Split(ref b, ref e); Split(ref d, ref g);
                Split(ref b, ref c); Split(ref d, ref e); Split(ref f, ref g);
                Strip(ref a, ref b, ref c, ref d, ref e, ref f, ref g, ref h, 2);
                Strip(ref a, ref b, ref c, ref d, ref e, ref f, ref g, ref h, 4);
                Strip(ref a, ref b, ref c, ref d, ref e, ref f, ref g, ref h, 8);
                Strip(ref a, ref b, ref c, ref d, ref e, ref f, ref g, ref h, 16);
                Unsafe.WriteUnaligned(p, a);
                Unsafe.WriteUnaligned(p + 16, b);
                Unsafe.WriteUnaligned(p + 32, c);
                Unsafe.WriteUnaligned(p + 48, d);
                Unsafe.WriteUnaligned(p + 64, e);
                Unsafe.WriteUnaligned(p + 80, f);
                Unsafe.WriteUnaligned(p + 96, g);
                Unsafe.WriteUnaligned(p + 112, h);
            }

            private static Vector256<ushort> FlipTwo(Vector256<ushort> v) =>
                Avx2.Shuffle(v.AsByte(), Vector256.Create(0x0504070601000302UL, 0x0d0c0f0e09080b0aUL,
                    0x0504070601000302UL, 0x0d0c0f0e09080b0aUL).AsByte()).AsUInt16();

            private static Vector256<ushort> FlipFour(Vector256<ushort> v) =>
                Avx2.Shuffle(v.AsByte(), Vector256.Create(0x0100030205040706UL, 0x09080b0a0d0c0f0eUL,
                    0x0100030205040706UL, 0x09080b0a0d0c0f0eUL).AsByte()).AsUInt16();

            public static Vector256<ushort> Adjacent(Vector256<ushort> v)
            {
                var b = FlipTwo(v);
                return Avx2.Blend(Avx2.Min(v, b), Avx2.Max(v, b), 0xaa);
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector256<ushort> Across(Vector256<ushort> v, bool reverse)
            {
                var b = reverse ? FlipFour(v) : Avx2.Shuffle(v.AsUInt32(), 0xb1).AsUInt16();
                return Avx2.Blend(Avx2.Min(v, b), Avx2.Max(v, b), 0xcc);
            }

            private static Vector256<ushort> FlipEight(Vector256<ushort> v) =>
                Avx2.Shuffle(v.AsByte(), Vector256.Create(0x09080b0a0d0c0f0eUL, 0x0100030205040706UL,
                    0x09080b0a0d0c0f0eUL, 0x0100030205040706UL).AsByte()).AsUInt16();

            public static Vector256<ushort> Flip(Vector256<ushort> v) =>
                Avx2.Permute4x64(FlipEight(v).AsUInt64(), 0x4e).AsUInt16();

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector256<ushort> Halves(Vector256<ushort> v, bool reverse)
            {
                var b = reverse ? FlipEight(v) : Avx2.Shuffle(v.AsUInt32(), 0x4e).AsUInt16();
                return Avx2.Blend(Avx2.Min(v, b), Avx2.Max(v, b), 0xf0);
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector256<ushort> Outer(Vector256<ushort> v, bool reverse)
            {
                var b = reverse ? Flip(v) : Avx2.Permute4x64(v.AsUInt64(), 0x4e).AsUInt16();
                return Avx2.Blend(Avx2.Min(v, b).AsUInt32(), Avx2.Max(v, b).AsUInt32(), 0xf0).AsUInt16();
            }

            public static void Split(ref Vector256<ushort> a, ref Vector256<ushort> b)
            {
                var lo = Avx2.Min(a, b);
                b = Avx2.Max(a, b);
                a = lo;
            }
        }

        private interface ILanes<V> where V : unmanaged
        {
            static abstract V Adjacent(V v);
            static abstract V Across(V v, bool reverse);
            static virtual V Halves(V v, bool reverse) => v;
            static virtual V Outer(V v, bool reverse) => v;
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
                var b = reverse ? Flip(v) : Avx2.Permute4x64(v.AsUInt64(), 0x4e).AsUInt32();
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
                if (Lanes == 4) return v;
                v = Q.Adjacent(Q.Across(Q.Halves(v, true), false));
                return Lanes == 8 ? v : Q.Adjacent(Q.Across(Q.Halves(Q.Outer(v, true), false), false));
            }

            private static int Lanes => sizeof(V) / sizeof(T);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            private static V Finish(V v) => Q.Adjacent(Q.Across(Q.Halves(Q.Outer(v, false), false), false));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            private static void TwoVectors(ref V a, ref V b)
            {
                a = SortLanes(a);
                b = Q.Flip(SortLanes(b));
                Q.Split(ref a, ref b);
                a = Finish(a);
                b = Finish(b);
            }

            // Keep a separate JIT budget. Inlining the whole four-vector
            // block into Sort leaves per-lane calls on .NET 8.
            [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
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

            // The last two inter-vector stages and the within-lane
            // comparisons are independent for each group of four vectors.
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            private static void FinishFour(T* p, V a, V b, V c, V d)
            {
                Q.Split(ref a, ref c);
                Q.Split(ref b, ref d);
                Q.Split(ref a, ref b);
                Q.Split(ref c, ref d);
                Unsafe.WriteUnaligned(p, Finish(a));
                Unsafe.WriteUnaligned(p + Lanes, Finish(b));
                Unsafe.WriteUnaligned(p + 2 * Lanes, Finish(c));
                Unsafe.WriteUnaligned(p + 3 * Lanes, Finish(d));
            }

            [MethodImpl(MethodImplOptions.AggressiveOptimization)]
            private static void Merge(T* p, int length)
            {
                // Merge the two four-vector runs in registers. The upper
                // run is now in reverse order, so write its four maxima
                // in the same order as the four minima before finishing.
                if (length == 8 * Lanes)
                {
                    V a0 = Load(p), a1 = Load(p + Lanes);
                    V a2 = Load(p + 2 * Lanes), a3 = Load(p + 3 * Lanes);
                    V b0 = Q.Flip(Load(p + 7 * Lanes)), b1 = Q.Flip(Load(p + 6 * Lanes));
                    V b2 = Q.Flip(Load(p + 5 * Lanes)), b3 = Q.Flip(Load(p + 4 * Lanes));
                    Q.Split(ref a0, ref b0);
                    Q.Split(ref a1, ref b1);
                    Q.Split(ref a2, ref b2);
                    Q.Split(ref a3, ref b3);
                    FinishFour(p, a0, a1, a2, a3);
                    FinishFour(p + 4 * Lanes, b0, b1, b2, b3);
                    return;
                }
                int half = length / 2;
                for (int i = 0; i < half; i += Lanes)
                {
                    V a = Load(p + i);
                    V b = Q.Flip(Load(p + length - Lanes - i));
                    Q.Split(ref a, ref b);
                    Unsafe.WriteUnaligned(p + i, a);
                    Unsafe.WriteUnaligned(p + length - Lanes - i, Q.Flip(b));
                }
                for (int step = half / 2; step >= 4 * Lanes; step /= 2)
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
                for (int i = 0; i < length; i += 4 * Lanes)
                    FinishFour(p + i, Load(p + i), Load(p + i + Lanes),
                        Load(p + i + 2 * Lanes), Load(p + i + 3 * Lanes));
            }

            [SkipLocalsInit]
            [MethodImpl(MethodImplOptions.AggressiveOptimization)]
            internal static void Sort(T* keys, int n, T largest)
            {
                System.Diagnostics.Debug.Assert(n >= Lanes && n <= 1024);
                if (n == Lanes)
                {
                    Unsafe.WriteUnaligned(keys, SortLanes(Load(keys)));
                    return;
                }
                // AVX2 suppresses accesses to masked-off words, even at
                // a guard page. Avoid a padded stack copy for two vectors.
                if (typeof(V) == typeof(Vector256<uint>) && n < 16)
                {
                    uint* p32 = (uint*)keys;
                    var mask = Avx2.CompareGreaterThan(Vector256.Create(n), Vector256.Create(8, 9, 10, 11, 12, 13, 14, 15)).AsUInt32();
                    var first = Avx.LoadVector256(p32);
                    var last = Avx2.MaskLoad(p32 + 8, mask) | Avx2.AndNot(mask, Vector256.Create(Unsafe.As<T, uint>(ref largest)));
                    TwoVectors(ref Unsafe.As<Vector256<uint>, V>(ref first), ref Unsafe.As<Vector256<uint>, V>(ref last));
                    Avx.Store(p32, first);
                    Avx2.MaskStore(p32 + 8, mask, last);
                    return;
                }
                // Padding lives in private storage. keys[n] might be the first
                // saved NaN, a neighbouring row or the start of a guard page.
                int width = (int)BitOperations.RoundUpToPowerOf2((uint)n);
                T* p = keys;
                T* padded = stackalloc T[128];
                if (n != width)
                {
                    if (width > 1024) throw new ArgumentOutOfRangeException(nameof(n));
                    if (width <= 128) p = padded;
                    else
                    {
                        T* large = stackalloc T[1024];
                        p = large;
                    }
                    // Use complete vectors for the copy in both directions.
                    // The final load ends exactly at element n-1. Fill
                    // before copying, so no input value can be overwritten.
                    var broadcast = Vector256.Create(largest);
                    V fill = Unsafe.As<Vector256<T>, V>(ref broadcast);
                    int last = n - Lanes;
                    for (int i = width - Lanes; i >= last; i -= Lanes)
                        Unsafe.WriteUnaligned(p + i, fill);
                    for (int i = 0; i < last; i += Lanes)
                        Unsafe.WriteUnaligned(p + i, Load(keys + i));
                    Unsafe.WriteUnaligned(p + last, Load(keys + last));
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
                    int block = 4 * Lanes;
                    if (typeof(V) == typeof(Vector256<ushort>) && width >= 8 * Lanes)
                    {
                        block = 8 * Lanes;
                        for (int i = 0; i < width; i += block) ShortLanes.EightVectors((ushort*)(p + i));
                    }
                    else for (int i = 0; i < width; i += block) FourVectors(p + i);
                    for (int length = 2 * block; length <= width; length *= 2)
                    for (int i = 0; i < width; i += length)
                        Merge(p + i, length);
                }
                if (p != keys)
                {
                    int last = n - Lanes;
                    for (int i = 0; i < last; i += Lanes)
                        Unsafe.WriteUnaligned(keys + i, Load(p + i));
                    Unsafe.WriteUnaligned(keys + last, Load(p + last));
                }
            }
        }
    }
}
