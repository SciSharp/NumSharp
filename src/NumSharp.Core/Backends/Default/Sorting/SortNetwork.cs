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

        // One or two complete float vectors fit entirely in registers.
        // Compare uint keys so the numeric and exceptional paths use the
        // same ordering. Only store once every lane is known to qualify.
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        internal static bool TrySingleRow(int* src, int n)
        {
            var first = Avx.LoadVector256(src);
            var last = n == 16 ? Avx.LoadVector256(src + 8) : first;
            var sign = Vector256.Create(int.MinValue);
            var max = Avx2.Max(first & ~sign, last & ~sign);
            if (Vector256.GreaterThanAny(max, Vector256.Create(0x7f800000)) ||
                Vector256.EqualsAny(first, sign) || Vector256.EqualsAny(last, sign))
                return false;

            var a = (first ^ (sign | Avx2.ShiftRightArithmetic(first, 31))).AsUInt32();
            if (n == 8)
                a = Network<uint, Vector256<uint>, WideIntLanes<uint>>.SortLanes(a);
            else
            {
                var b = (last ^ (sign | Avx2.ShiftRightArithmetic(last, 31))).AsUInt32();
                Network<uint, Vector256<uint>, WideIntLanes<uint>>.TwoVectors(ref a, ref b);
                (b.AsInt32() ^ (sign | ~Avx2.ShiftRightArithmetic(b.AsInt32(), 31))).Store(src + 8);
            }
            (a.AsInt32() ^ (sign | ~Avx2.ShiftRightArithmetic(a.AsInt32(), 31))).Store(src);
            return true;
        }

        // The ends overlap for 8..15 bytes. Keep the first eight keys and
        // pad just the duplicate lanes in the upper half with the largest key.
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        internal static void SortBytes(byte* data, int n, bool signed)
        {
            var index = Vector128.Create(0x0706050403020100UL, 0x0f0e0d0c0b0a0908UL).AsByte();
            var sign = Vector128.Create(signed ? (byte)128 : (byte)0);
            var x = Vector128.Create(Unsafe.ReadUnaligned<ulong>(data),
                Unsafe.ReadUnaligned<ulong>(data + n - 8)).AsByte() ^ sign;
            var pad = Vector128.LessThan(index - Vector128.Create((byte)8), Vector128.Create((byte)(16 - n)));
            x |= pad;
            x = Stage(x, index, 1, 1);
            x = Stage(x, index, 3, 2);
            x = Stage(x, index, 1, 1);
            x = Stage(x, index, 7, 4);
            x = Stage(x, index, 2, 2);
            x = Stage(x, index, 1, 1);
            x = Stage(x, index, 15, 8);
            x = Stage(x, index, 4, 4);
            x = Stage(x, index, 2, 2);
            x = Stage(x, index, 1, 1) ^ sign;
            var end = Ssse3.Shuffle(x, index + Vector128.Create((byte)(n - 8)));
            Unsafe.WriteUnaligned(data, x.AsUInt64().ToScalar());
            Unsafe.WriteUnaligned(data + n - 8, end.AsUInt64().ToScalar());

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            static Vector128<byte> Stage(Vector128<byte> a, Vector128<byte> idx, byte swap, byte high)
            {
                var b = Ssse3.Shuffle(a, idx ^ Vector128.Create(swap));
                var mask = Vector128.Equals(idx & Vector128.Create(high), Vector128.Create(high));
                return Sse41.BlendVariable(Sse2.Min(a, b), Sse2.Max(a, b), mask);
            }
        }

        // Keep two packed vectors in registers. Missing lanes are sentinels
        // and the final access is masked on both sides of the network.
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        internal static bool TryPackedPair(uint* values, int n, bool signed)
        {
            var mask = Avx2.CompareGreaterThan(Vector256.Create(n),
                Vector256.Create(24, 25, 26, 27, 28, 29, 30, 31)).AsUInt32();
            var bias = Vector256.Create(signed ? 32768u : 0u);
            var a = Vector256.Load(values) + bias;
            var b = Vector256.Load(values + 8) + bias;
            var c = Vector256.Load(values + 16) + bias;
            var d = Avx2.MaskLoad(values + 24, mask) + bias;
            if (!Vector256.EqualsAll((a | b | c | d) >> 16, Vector256<uint>.Zero)) return false;
            d |= Avx2.AndNot(mask, Vector256.Create(65535u));
            var x = Avx2.PackUnsignedSaturate(a.AsInt32(), b.AsInt32());
            var y = Avx2.PackUnsignedSaturate(c.AsInt32(), d.AsInt32());
            Network<ushort, Vector256<ushort>, ShortLanes>.TwoVectors(ref x, ref y);
            (Avx2.ConvertToVector256Int32(x.GetLower()).AsUInt32() - bias).Store(values);
            (Avx2.ConvertToVector256Int32(x.GetUpper()).AsUInt32() - bias).Store(values + 8);
            (Avx2.ConvertToVector256Int32(y.GetLower()).AsUInt32() - bias).Store(values + 16);
            Avx2.MaskStore(values + 24, mask, Avx2.ConvertToVector256Int32(y.GetUpper()).AsUInt32() - bias);
            return true;
        }

        internal static bool PartitionEnabled(long n) => n is >= 4096 and <= 1048576 && Avx2.IsSupported;

        internal static uint* SortOrRadix(uint* keys, uint* tmp, long n, int bytes, long* hist)
        {
            if (bytes == 4 && PartitionEnabled(n))
            {
                VectorKeySort.Sort(keys, tmp, (int)n);
                return keys;
            }
            if (bytes == 4 && n is >= 4096 and <= 32768 && Vector128.IsHardwareAccelerated &&
                AxisSort.TryWidePrefix(keys, tmp, (int)n, (int*)hist)) return keys;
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
            Network<int, Vector256<int>, WideIntLanes<int>>.Sort(keys, prefix, int.MaxValue);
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

        // Each SIMD lane belongs to a different line. The vector at p + i * stride
        // holds element i of all these lines, so no horizontal shuffle is needed.
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        internal static void SortAdjacentLines<T>(T* start, long stride, long rows, int n) where T : unmanaged
        {
            int lanes = Vector<T>.Count;
            System.Diagnostics.Debug.Assert(rows >= lanes && n is 8 or 16 or 32);
            for (long row = 0; ; row = Math.Min(row + lanes, rows - lanes))
            {
                T* p = start + row;
                for (int i = 0; i < n; i += 8)
                    SortEightPositions(p + i * stride, stride, false);
                for (int size = 16; size <= n; size *= 2)
                {
                    for (int i = 0; i < n; i += size)
                    {
                        // Compare mirrored positions in the two ordered runs.
                        // Each half is now bitonic. Halve the distance until
                        // the last three stages fit in eight registers.
                        T* a = p + i * stride;
                        T* b = a + (size - 1) * stride;
                        for (int j = 0; j < size / 2; j++)
                            SplitAt(a + j * stride, b - j * stride);
                        if (size == 32)
                        {
                            for (int j = 0; j < 8; j++)
                            {
                                SplitAt(a + j * stride, a + (j + 8) * stride);
                                SplitAt(a + (j + 16) * stride, a + (j + 24) * stride);
                            }
                        }
                    }
                    for (int i = 0; i < n; i += 8)
                        SortEightPositions(p + i * stride, stride, true);
                }
                // End at the last line. Repeating sorted integer lanes is safe.
                if (row == rows - lanes) return;
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            static void SplitAt(T* p, T* q)
            {
                var a = Unsafe.ReadUnaligned<Vector<T>>(p);
                var b = Unsafe.ReadUnaligned<Vector<T>>(q);
                Unsafe.WriteUnaligned(p, Vector.Min(a, b));
                Unsafe.WriteUnaligned(q, Vector.Max(a, b));
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static void SortEightPositions<T>(T* p, long stride, bool merge) where T : unmanaged
        {
            var a = Unsafe.ReadUnaligned<Vector<T>>(p);
            var b = Unsafe.ReadUnaligned<Vector<T>>(p + stride);
            var c = Unsafe.ReadUnaligned<Vector<T>>(p + 2 * stride);
            var d = Unsafe.ReadUnaligned<Vector<T>>(p + 3 * stride);
            var e = Unsafe.ReadUnaligned<Vector<T>>(p + 4 * stride);
            var f = Unsafe.ReadUnaligned<Vector<T>>(p + 5 * stride);
            var g = Unsafe.ReadUnaligned<Vector<T>>(p + 6 * stride);
            var h = Unsafe.ReadUnaligned<Vector<T>>(p + 7 * stride);
            if (!merge)
            {
                Split(ref a, ref c); Split(ref b, ref d); Split(ref e, ref g); Split(ref f, ref h);
            }
            Split(ref a, ref e); Split(ref b, ref f); Split(ref c, ref g); Split(ref d, ref h);
            if (merge)
            {
                Split(ref a, ref c); Split(ref b, ref d); Split(ref e, ref g); Split(ref f, ref h);
            }
            Split(ref a, ref b); Split(ref c, ref d); Split(ref e, ref f); Split(ref g, ref h);
            if (!merge)
            {
                Split(ref c, ref e); Split(ref d, ref f);
                Split(ref b, ref e); Split(ref d, ref g);
                Split(ref b, ref c); Split(ref d, ref e); Split(ref f, ref g);
            }
            Unsafe.WriteUnaligned(p, a);
            Unsafe.WriteUnaligned(p + stride, b);
            Unsafe.WriteUnaligned(p + 2 * stride, c);
            Unsafe.WriteUnaligned(p + 3 * stride, d);
            Unsafe.WriteUnaligned(p + 4 * stride, e);
            Unsafe.WriteUnaligned(p + 5 * stride, f);
            Unsafe.WriteUnaligned(p + 6 * stride, g);
            Unsafe.WriteUnaligned(p + 7 * stride, h);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            static void Split(ref Vector<T> v, ref Vector<T> w)
            {
                var low = Vector.Min(v, w);
                w = Vector.Max(v, w);
                v = low;
            }
        }

        // Keep full 16-bit rows in registers. Flipping the sign bit maps
        // signed order to unsigned without widening the input.
        internal static bool WordEnabled => Ssse3.IsSupported && Sse41.IsSupported;

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        internal static void SortWords(ushort* values, int n, bool signed)
        {
            System.Diagnostics.Debug.Assert(n is 8 or 16 or 32 && WordEnabled);
            if (Avx2.IsSupported && n >= 16)
            {
                var bias = Vector256.Create(signed ? (ushort)32768 : (ushort)0);
                var a = Vector256.Load(values) ^ bias;
                if (n == 16)
                    a = Network<ushort, Vector256<ushort>, ShortLanes>.SortLanes(a);
                else
                {
                    var b = Vector256.Load(values + 16) ^ bias;
                    Network<ushort, Vector256<ushort>, ShortLanes>.TwoVectors(ref a, ref b);
                    (b ^ bias).Store(values + 16);
                }
                (a ^ bias).Store(values);
                return;
            }

            if (signed) FlipWords(values, n);
            Network<ushort, Vector128<ushort>, WordLanes>.Sort(values, n, ushort.MaxValue);
            if (signed) FlipWords(values, n);

            static void FlipWords(ushort* p, int n)
            {
                var sign = Vector128.Create((ushort)32768);
                for (int i = 0; i < n; i += 8)
                    (Vector128.Load(p + i) ^ sign).Store(p + i);
            }
        }

        private readonly struct WordLanes : ILanes<Vector128<ushort>>
        {
            public static Vector128<ushort> Adjacent(Vector128<ushort> v)
            {
                var b = Ssse3.Shuffle(v.AsByte(),
                    Vector128.Create(0x0504070601000302UL, 0x0d0c0f0e09080b0aUL).AsByte()).AsUInt16();
                return Sse41.Blend(Sse41.Min(v, b), Sse41.Max(v, b), 0xaa);
            }

            public static Vector128<ushort> Across(Vector128<ushort> v, bool reverse)
            {
                var b = reverse
                    ? Ssse3.Shuffle(v.AsByte(), Vector128.Create(0x0100030205040706UL, 0x09080b0a0d0c0f0eUL).AsByte()).AsUInt16()
                    : Sse2.Shuffle(v.AsUInt32(), 0xb1).AsUInt16();
                return Sse41.Blend(Sse41.Min(v, b), Sse41.Max(v, b), 0xcc);
            }

            public static Vector128<ushort> Flip(Vector128<ushort> v) =>
                Ssse3.Shuffle(v.AsByte(), Vector128.Create(0x09080b0a0d0c0f0eUL, 0x0100030205040706UL).AsByte()).AsUInt16();

            public static Vector128<ushort> Halves(Vector128<ushort> v, bool reverse)
            {
                var b = reverse ? Flip(v) : Sse2.Shuffle(v.AsUInt32(), 0x4e).AsUInt16();
                return Sse41.Blend(Sse41.Min(v, b), Sse41.Max(v, b), 0xf0);
            }

            public static void Split(ref Vector128<ushort> a, ref Vector128<ushort> b)
            {
                var lo = Sse41.Min(a, b);
                b = Sse41.Max(a, b);
                a = lo;
            }
        }

        // Without AVX2, pack the row in private storage before the
        // four-vector word network. A miss must leave the input intact.
        [SkipLocalsInit]
        private static bool TryPackLongs128(ulong* values, int n, bool signed)
        {
            ulong bias = signed ? 32768UL : 0UL;
            ushort* packed = stackalloc ushort[32];
            for (int i = 0; i < n; i++)
            {
                ulong x = unchecked(values[i] + bias);
                if (x > ushort.MaxValue) return false;
                packed[i] = (ushort)x;
            }
            for (int i = n; i < 32; i++) packed[i] = ushort.MaxValue;
            SortWords(packed, 32, false);
            for (int i = 0; i < n; ++i) values[i] = unchecked((ulong)packed[i] - bias);
            return true;
        }

        // Check every lane before narrowing. The shuffle need not preserve
        // lane order because all 32 words are sorted together.
        [SkipLocalsInit]
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        internal static bool TryPackLongs(ulong* values, int n, bool signed)
        {
            System.Diagnostics.Debug.Assert(n is >= 29 and <= 32 && WordEnabled);
            if (!Avx2.IsSupported) return TryPackLongs128(values, n, signed);
            var mask = Avx2.CompareGreaterThan(Vector256.Create((long)n),
                Vector256.Create(28L, 29L, 30L, 31L)).AsUInt64();
            var bias = Vector256.Create(signed ? 32768UL : 0UL);
            var a = Vector256.Load(values) + bias;
            var b = Vector256.Load(values + 4) + bias;
            var c = Vector256.Load(values + 8) + bias;
            var d = Vector256.Load(values + 12) + bias;
            var e = Vector256.Load(values + 16) + bias;
            var f = Vector256.Load(values + 20) + bias;
            var g = Vector256.Load(values + 24) + bias;
            var h = Avx2.MaskLoad(values + 28, mask) + bias;
            var check = ((a | b) | (c | d)) | ((e | f) | (g | h));
            if ((check >> 16) != Vector256<ulong>.Zero) return false;
            h |= Avx2.AndNot(mask, Vector256.Create(65535UL));
            var x = Avx2.PackUnsignedSaturate(LowWords(a, b), LowWords(c, d));
            var y = Avx2.PackUnsignedSaturate(LowWords(e, f), LowWords(g, h));
            Network<ushort, Vector256<ushort>, ShortLanes>.TwoVectors(ref x, ref y);
            ushort* keys = stackalloc ushort[32];
            x.Store(keys);
            y.Store(keys + 16);
            for (int i = 0; i < 28; i += 4)
                (Avx2.ConvertToVector256Int64(keys + i).AsUInt64() - bias).Store(values + i);
            Avx2.MaskStore(values + 28, mask, Avx2.ConvertToVector256Int64(keys + 28).AsUInt64() - bias);
            return true;

            static Vector256<int> LowWords(Vector256<ulong> x, Vector256<ulong> y) =>
                Avx.Shuffle(x.AsSingle(), y.AsSingle(), 0x88).AsInt32();
        }

        private readonly struct ShortLanes : ILanes<Vector256<ushort>>
        {
            public static Vector256<ushort> Mirror(Vector256<ushort> value, int width) => width switch
            {
                2 => FlipTwo(value),
                4 => FlipFour(value),
                8 => FlipEight(value),
                _ => Flip(value)
            };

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

        internal static void SortLeaf(int* source, int* target, int n) =>
            Leaf<int, WideIntLanes<int>>(source, target, n, int.MaxValue);

        internal static void SortLeaf(uint* source, uint* target, int n) =>
            Leaf<uint, WideIntLanes<uint>>(source, target, n, uint.MaxValue);

        internal static void SortLeaf(double* source, double* target, int n) =>
            Leaf<double, DoubleLanes>(source, target, n, double.PositiveInfinity);

        // Each leaf may be a subrange of the input or the alternating scratch
        // buffer. Pad privately. Only the first n values belong to this leaf.
        [SkipLocalsInit]
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static void Leaf<T, Q>(T* source, T* target, int n, T largest)
            where T : unmanaged where Q : struct, ILanes<Vector256<T>>
        {
            int lanes = Vector256<T>.Count;
            System.Diagnostics.Debug.Assert(n <= 16 * lanes && Avx2.IsSupported);
            if (n <= 4 * lanes)
            {
                if (n >= lanes) Network<T, Vector256<T>, Q>.Sort(source, n, largest);
                else if (n > 1) new Span<T>(source, n).Sort();
                if (source != target) new ReadOnlySpan<T>(source, n).CopyTo(new Span<T>(target, n));
                return;
            }

            T* p = stackalloc T[16 * Vector256<T>.Count];
            int width = (n <= 8 * lanes ? 8 : 16) * lanes;
            var fill = Vector256.Create(largest);
            int last = n - lanes;
            for (int i = width - lanes; i >= last; i -= lanes) fill.Store(p + i);
            for (int i = 0; i < last; i += lanes)
                Vector256.Load(source + i).Store(p + i);
            Vector256.Load(source + last).Store(p + last);
            Columns<T, Q>.EightVectors(p);
            if (n > 8 * lanes)
            {
                Columns<T, Q>.EightVectors(p + 8 * lanes);
                for (int i = 0; i < 8 * lanes; i += lanes)
                {
                    var a = Vector256.Load(p + i);
                    var b = Q.Flip(Vector256.Load(p + 15 * lanes - i));
                    Q.Split(ref a, ref b);
                    a.Store(p + i);
                    Q.Flip(b).Store(p + 15 * lanes - i);
                }
                MergeHalf<T, Q>(p);
                MergeHalf<T, Q>(p + 8 * lanes);
            }
            for (int i = 0; i < last; i += lanes)
                Vector256.Load(p + i).Store(target + i);
            Vector256.Load(p + last).Store(target + last);
        }

        // Complete each half of a sixteen-vector bitonic merge in registers.
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static void MergeHalf<T, Q>(T* p)
            where T : unmanaged where Q : struct, ILanes<Vector256<T>>
        {
            int lanes = Vector256<T>.Count;
            var a = Vector256.Load(p);
            var b = Vector256.Load(p + lanes);
            var c = Vector256.Load(p + 2 * lanes);
            var d = Vector256.Load(p + 3 * lanes);
            var e = Vector256.Load(p + 4 * lanes);
            var f = Vector256.Load(p + 5 * lanes);
            var g = Vector256.Load(p + 6 * lanes);
            var h = Vector256.Load(p + 7 * lanes);
            Q.Split(ref a, ref e);
            Q.Split(ref b, ref f);
            Q.Split(ref c, ref g);
            Q.Split(ref d, ref h);
            Network<T, Vector256<T>, Q>.FinishFour(p, a, b, c, d);
            Network<T, Vector256<T>, Q>.FinishFour(p + 4 * lanes, e, f, g, h);
        }

        // Direct min/max avoids per-comparison calls after the JIT spends
        // its inlining budget on the horizontal merges. Only ordinary
        // doubles without negative zero or NaN reach this network.
        private static class Columns<T, Q> where T : unmanaged where Q : struct, ILanes<Vector256<T>>
        {
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            private static void Split(ref Vector256<T> a, ref Vector256<T> b)
            {
                if (typeof(T) == typeof(double))
                {
                    var lower = Avx.Min(a.AsDouble(), b.AsDouble());
                    b = Avx.Max(a.AsDouble(), b.AsDouble()).As<double, T>();
                    a = lower.As<double, T>();
                    return;
                }
                var lo = Vector256.Min(a, b);
                b = Vector256.Max(a, b);
                a = lo;
            }

            // Sort independent columns first. Each stage then combines
            // adjacent sorted strips into one twice as wide. Fold the
            // second strip back across the first and compare mirrored
            // rows, then repeat within each half down to a single row.
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            private static void Fold(ref Vector256<T> a, ref Vector256<T> b, int width)
            {
                b = Q.Mirror(b, width);
                Split(ref a, ref b);
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            private static Vector256<T> Row(Vector256<T> v, int width) => width switch
            {
                2 => Q.Adjacent(v),
                4 => Q.Adjacent(Q.Across(v, true)),
                8 => Q.Adjacent(Q.Across(Q.Halves(v, true), false)),
                _ => Q.Adjacent(Q.Across(Q.Halves(Q.Outer(v, true), false), false))
            };

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            private static void Strip(ref Vector256<T> a, ref Vector256<T> b,
                ref Vector256<T> c, ref Vector256<T> d, ref Vector256<T> e, ref Vector256<T> f,
                ref Vector256<T> g, ref Vector256<T> h, int width)
            {
                Fold(ref a, ref h, width); Fold(ref b, ref g, width); Fold(ref c, ref f, width); Fold(ref d, ref e, width);
                Fold(ref a, ref d, width); Fold(ref b, ref c, width); Fold(ref e, ref h, width); Fold(ref f, ref g, width);
                Fold(ref a, ref b, width); Fold(ref c, ref d, width); Fold(ref e, ref f, width); Fold(ref g, ref h, width);
                a = Row(a, width); b = Row(b, width); c = Row(c, width); d = Row(d, width);
                e = Row(e, width); f = Row(f, width); g = Row(g, width); h = Row(h, width);
            }

            [MethodImpl(MethodImplOptions.AggressiveOptimization)]
            internal static void EightVectors(T* p)
            {
                var a = Vector256.Load(p);
                var b = Vector256.Load(p + Vector256<T>.Count);
                var c = Vector256.Load(p + 2 * Vector256<T>.Count);
                var d = Vector256.Load(p + 3 * Vector256<T>.Count);
                var e = Vector256.Load(p + 4 * Vector256<T>.Count);
                var f = Vector256.Load(p + 5 * Vector256<T>.Count);
                var g = Vector256.Load(p + 6 * Vector256<T>.Count);
                var h = Vector256.Load(p + 7 * Vector256<T>.Count);
                Split(ref a, ref c); Split(ref b, ref d); Split(ref e, ref g); Split(ref f, ref h);
                Split(ref a, ref e); Split(ref b, ref f); Split(ref c, ref g); Split(ref d, ref h);
                Split(ref a, ref b); Split(ref c, ref d); Split(ref e, ref f); Split(ref g, ref h);
                Split(ref c, ref e); Split(ref d, ref f);
                Split(ref b, ref e); Split(ref d, ref g);
                Split(ref b, ref c); Split(ref d, ref e); Split(ref f, ref g);
                Strip(ref a, ref b, ref c, ref d, ref e, ref f, ref g, ref h, 2);
                Strip(ref a, ref b, ref c, ref d, ref e, ref f, ref g, ref h, 4);
                if (Vector256<T>.Count >= 8)
                    Strip(ref a, ref b, ref c, ref d, ref e, ref f, ref g, ref h, 8);
                if (Vector256<T>.Count == 16)
                    Strip(ref a, ref b, ref c, ref d, ref e, ref f, ref g, ref h, 16);
                Unsafe.WriteUnaligned(p, a);
                Unsafe.WriteUnaligned(p + Vector256<T>.Count, b);
                Unsafe.WriteUnaligned(p + 2 * Vector256<T>.Count, c);
                Unsafe.WriteUnaligned(p + 3 * Vector256<T>.Count, d);
                Unsafe.WriteUnaligned(p + 4 * Vector256<T>.Count, e);
                Unsafe.WriteUnaligned(p + 5 * Vector256<T>.Count, f);
                Unsafe.WriteUnaligned(p + 6 * Vector256<T>.Count, g);
                Unsafe.WriteUnaligned(p + 7 * Vector256<T>.Count, h);
            }
        }

        private interface ILanes<V> where V : unmanaged
        {
            static abstract V Adjacent(V v);
            static abstract V Across(V v, bool reverse);
            static virtual V Halves(V v, bool reverse) => v;
            static virtual V Outer(V v, bool reverse) => v;
            static abstract V Flip(V v);
            static virtual V Mirror(V v, int width) => throw new NotSupportedException();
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
        private readonly struct WideIntLanes<T> : ILanes<Vector256<T>> where T : unmanaged
        {
            public static Vector256<T> Mirror(Vector256<T> value, int width) => width switch
            {
                2 => Avx2.Shuffle(value.AsUInt32(), 0xb1).As<uint, T>(),
                4 => Avx2.Shuffle(value.AsUInt32(), 0x1b).As<uint, T>(),
                _ => Flip(value)
            };

            public static Vector256<T> Adjacent(Vector256<T> v)
            {
                var b = Avx2.Shuffle(v.AsUInt32(), 0xb1).As<uint, T>();
                return Avx2.Blend(Vector256.Min(v, b).AsUInt32(), Vector256.Max(v, b).AsUInt32(), 0xaa).As<uint, T>();
            }

            public static Vector256<T> Flip(Vector256<T> v) =>
                Avx2.PermuteVar8x32(v.AsUInt32(), Vector256.Create(7u, 6u, 5u, 4u, 3u, 2u, 1u, 0u)).As<uint, T>();

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector256<T> Across(Vector256<T> v, bool reverse)
            {
                var b = reverse ? Avx2.Shuffle(v.AsUInt32(), 0x1b).As<uint, T>() : Avx2.Shuffle(v.AsUInt32(), 0x4e).As<uint, T>();
                return Avx2.Blend(Vector256.Min(v, b).AsUInt32(), Vector256.Max(v, b).AsUInt32(), 0xcc).As<uint, T>();
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector256<T> Halves(Vector256<T> v, bool reverse)
            {
                var b = reverse ? Flip(v) : Avx2.Permute4x64(v.AsUInt64(), 0x4e).As<ulong, T>();
                return Avx2.Blend(Vector256.Min(v, b).AsUInt32(), Vector256.Max(v, b).AsUInt32(), 0xf0).As<uint, T>();
            }

            public static void Split(ref Vector256<T> a, ref Vector256<T> b)
            {
                var lo = Vector256.Min(a, b);
                b = Vector256.Max(a, b);
                a = lo;
            }
        }

        // AVX supports four doubles even on processors without AVX2 integer shuffles.
        private readonly struct DoubleLanes : ILanes<Vector256<double>>
        {
            public static Vector256<double> Mirror(Vector256<double> v, int width) =>
                width == 2 ? Avx.Permute(v, 5) : Flip(v);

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
            internal static V SortLanes(V v)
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
            internal static void TwoVectors(ref V a, ref V b)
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
            internal static void FinishFour(T* p, V a, V b, V c, V d)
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
                if ((typeof(V) == typeof(Vector256<uint>) || typeof(V) == typeof(Vector256<int>)) && n < 16)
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
                        for (int i = 0; i < width; i += block) Columns<ushort, ShortLanes>.EightVectors((ushort*)(p + i));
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
