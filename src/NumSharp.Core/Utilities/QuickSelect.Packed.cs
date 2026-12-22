using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace NumSharp.Utilities
{
    internal static partial class QuickSelect
    {
        // NumPy dispatches long single-kth selections to a SIMD partition.
        // Inside either side of a single rank the order is unspecified. Never
        // use this for the multi-kth path, which reproduces NumPy's tie order.
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static unsafe bool CanPack<T>(long n, long kth) where T : unmanaged
        {
            if (!Avx2.IsSupported || sizeof(T) > 8 || n < 512 || n > int.MaxValue ||
                kth < 64 || kth >= n - 64) return false;

            // The AVX2 index permutation needs two register halves. For
            // short byte lines and outer ranks of wide integers the block
            // scan costs less. Use the same cutoffs for both APIs.
            if (!Avx512F.IsSupported)
            {
                if (sizeof(T) == 1 && typeof(T) != typeof(bool) && n < 768) return false;
                if (typeof(T) == typeof(int) || typeof(T) == typeof(uint) ||
                    typeof(T) == typeof(long) || typeof(T) == typeof(ulong))
                    return Math.Min(kth, n - kth - 1) >= n / 8;
            }
            return true;
        }

        // One set bit per key. Move matching lanes to the front, preserving
        // the other lanes at the back. Apply the same permutation to the
        // optional 64-bit payload (indices, or the original Decimal bits).
        private static class LaneOrder
        {
            internal static readonly Vector256<int>[] Lanes = new Vector256<int>[256];
            internal static readonly Vector256<int>[] Low = new Vector256<int>[256];
            internal static readonly Vector256<int>[] High = new Vector256<int>[256];
            internal static readonly Vector128<byte>[] Bytes = new Vector128<byte>[256];
            internal static readonly Vector128<byte>[] Words = new Vector128<byte>[256];

            static LaneOrder()
            {
                for (int mask = 0; mask < 256; mask++)
                {
                    int left = 0, right = BitOperations.PopCount((uint)mask);
                    for (int lane = 0; lane < 8; lane++)
                    {
                        int pos = (mask & (1 << lane)) != 0 ? left++ : right++;
                        Lanes[mask] = Lanes[mask].WithElement(pos, lane);
                        Bytes[mask] = Bytes[mask].WithElement(pos, (byte)lane);
                        Words[mask] = Words[mask].WithElement(2 * pos, (byte)(2 * lane))
                                                 .WithElement(2 * pos + 1, (byte)(2 * lane + 1));
                        int i = 2 * (pos & 3);
                        var pairs = pos < 4 ? Low : High;
                        pairs[mask] = pairs[mask].WithElement(i, 2 * lane).WithElement(i + 1, 2 * lane + 1);
                    }
                }
            }
        }

        // Narrow to the one window that still needs the ordinary select.
        // The inputs have already gone through any NaN compaction. The trim
        // and vector comparisons must agree on the ordering of every lane.
        [SkipLocalsInit]
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static unsafe int Narrow<T>(T* v, long* ids, ref long n, ref long kth)
            where T : unmanaged, IComparable<T>
        {
            int length = (int)n, k = (int)kth;
            if (typeof(T) == typeof(bool))
            {
                // There are only two classes. Compare the raw bytes to
                // zero and keep every original noncanonical true byte.
                SplitLine(v, ids, length, default, false);
                n = 0;
                return 0;
            }
            // Keep the old tie decisions for floating-point signed zeros.
            if (typeof(T) == typeof(float) && new ReadOnlySpan<int>(v, length).Contains(int.MinValue) ||
                typeof(T) == typeof(double) && new ReadOnlySpan<long>(v, length).Contains(long.MinValue) ||
                typeof(T) == typeof(Half) && new ReadOnlySpan<short>(v, length).Contains(short.MinValue))
                return 0;

            T* sample = stackalloc T[65];
            long* pivots = stackalloc long[PivotStackMax];
            int limit = 2 * Log2(n);
            int offset = 0;
            T lower = default;
            bool hasLower = false;
            // Two saved batches require at most 2 * 8 * 8 elements plus a tail.
            while (length >= 144 && limit-- > 0)
            {
                int count = length >= 16384 ? 65 : length >= 1024 ? 17 : 9;
                int step = length / count;
                for (int j = 0; j < count; j++)
                    sample[j] = v[offset + step / 2 + j * step];

                if (!hasLower && length == n && OrderedSample(sample, count, out bool descending) &&
                    TryOrdered(v, ids, length, descending))
                {
                    n = 0;
                    return 0;
                }

                // Estimate the requested quantile. Near an edge, leave
                // one extra sample on its side so we can discard the other.
                int rank = (int)((long)k * count / length);
                if (rank < count / 3) rank++;
                else if (rank > 2 * count / 3) rank--;
                int top = 0;
                IntroSelectBlock(sample, count, rank, pivots, ref top);
                T pivot = sample[rank];
                // A previous split left only keys >= lower. If the sample
                // selects that bound again, separate equals from greater
                // keys. This guarantees progress on low-cardinality inputs.
                bool upper = hasLower && !LtV(lower, pivot);
                int cut = SplitLine(v + offset, ids == null ? null : ids + offset, length, pivot, upper);
                if (k < cut)
                {
                    if (upper)
                    {
                        length = 0;
                        break;
                    }
                    length = cut;
                }
                else
                {
                    lower = pivot;
                    hasLower = true;
                    offset += cut;
                    k -= cut;
                    length -= cut;
                }
            }
            n = length;
            kth = k;
            return offset;
        }

        // A monotone sample only suggests a direction. Verify the entire
        // line, including a possible wrap (NumPy's rolled-range worst case),
        // before touching either the keys or the companion column.
        private static unsafe bool OrderedSample<T>(T* sample, int count, out bool descending)
            where T : unmanaged, IComparable<T>
        {
            int up = 0, down = 0;
            for (int i = 1; i < count; i++)
            {
                if (LtV(sample[i - 1], sample[i])) up++;
                else if (LtV(sample[i], sample[i - 1])) down++;
                if (up > 1 && down > 1) break;
            }
            descending = down > up;
            return up <= 1 || down <= 1;
        }

        private static unsafe bool TryOrdered<T>(T* v, long* ids, int n, bool descending)
            where T : unmanaged, IComparable<T>
        {
            int run = OrderedRun(v, n, descending);
            if (run < n)
            {
                if (descending ? LtV(v[n - 1], v[0]) : LtV(v[0], v[n - 1])) return false;
                if (OrderedRun(v + run, n - run, descending) != n - run) return false;
            }
            if (run == n && !descending) return true;
            OrderRuns(new Span<T>(v, n), run, descending);
            if (ids != null) OrderRuns(new Span<long>(ids, n), run, descending);
            return true;
        }

        private static void OrderRuns<T>(Span<T> line, int run, bool descending)
        {
            line[..run].Reverse();
            line[run..].Reverse();
            if (!descending) line.Reverse();
        }

        private static unsafe int OrderedRun<T>(T* v, int n, bool descending) where T : unmanaged, IComparable<T>
        {
            if (typeof(T) == typeof(char))
                return OrderedRun((ushort*)v, n, descending);
            int width = 32 / sizeof(T);
            int i = 0;
            for (; i < n - width; i += width)
            {
                uint stops;
                if (typeof(T) == typeof(Half))
                {
                    var a = HalfKeys(Vector256.Load((short*)v + i));
                    var b = HalfKeys(Vector256.Load((short*)v + i + 1));
                    stops = Vector256.ExtractMostSignificantBits(descending
                        ? Vector256.LessThan(a, b) : Vector256.GreaterThan(a, b));
                }
                else
                {
                    var a = Vector256.Load(v + i);
                    var b = Vector256.Load(v + i + 1);
                    stops = Vector256.ExtractMostSignificantBits(descending
                        ? Vector256.LessThan(a, b) : Vector256.GreaterThan(a, b));
                }
                if (stops != 0) return i + BitOperations.TrailingZeroCount(stops) + 1;
            }
            for (; i < n - 1; i++)
                if (descending ? LtV(v[i], v[i + 1]) : LtV(v[i + 1], v[i])) return i + 1;
            return n;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector256<short> HalfKeys(Vector256<short> bits)
        {
            var sign = Vector256.ShiftRightArithmetic(bits, 15);
            return ((bits & Vector256.Create(short.MaxValue)) ^ sign) - sign;
        }

        // Choose the same key width for value and index selection. Process
        // eight lanes except for 64-bit keys on AVX2, where four fit in a
        // register. Each generic block type fixes the width of its loads.
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static unsafe int SplitLine<T>(T* v, long* ids, int length, T pivot, bool upper)
            where T : unmanaged, IComparable<T>
        {
            if (Avx512F.IsSupported || sizeof(T) <= 4)
                return ids == null
                    ? SplitEight<T, byte>(v, null, length, pivot, upper)
                    : SplitEight<T, Vector512<long>>(v, ids, length, pivot, upper);

            return ids == null
                ? Split<T, Vector256<T>, byte>(v, null, length, pivot, upper)
                : Split<T, Vector256<T>, Vector256<long>>(v, ids, length, pivot, upper);
        }

        private static unsafe int SplitEight<T, I>(T* v, long* ids, int n, T pivot, bool upper)
            where T : unmanaged, IComparable<T> where I : unmanaged
            => sizeof(T) switch
            {
                1 => Split<T, ulong, I>(v, ids, n, pivot, upper),
                2 => Split<T, Vector128<ushort>, I>(v, ids, n, pivot, upper),
                4 => Split<T, Vector256<T>, I>(v, ids, n, pivot, upper),
                _ => Split<T, Vector512<T>, I>(v, ids, n, pivot, upper)
            };

        // V is a block of keys. I is the corresponding block of payloads,
        // or byte when there is no payload. No copy spans an input boundary.
        [SkipLocalsInit]
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static unsafe int Split<T, V, I>(T* v, long* ids, int n, T pivot, bool upper)
            where T : unmanaged, IComparable<T> where V : unmanaged where I : unmanaged
        {
            int width = sizeof(V) / sizeof(T);
            int left = 0, right = n;
            while (((right - left) & (width - 1)) != 0)
            {
                bool take = typeof(T) == typeof(bool) ? *(byte*)(v + left) == 0
                    : upper ? !LtV(pivot, v[left]) : LtV(v[left], pivot);
                if (take)
                    left++;
                else
                {
                    right--;
                    Swap(v, left, right);
                    if (sizeof(I) > 1) Swap(ids, left, right);
                }
            }

            // Reserve one batch at each end. Between the two write cursors
            // there are always two batches of slack around the unread data.
            // Read from the end with less slack, moving inwards, so a full
            // vector store on the opposite end cannot touch an unread key.
            const int batch = 8;
            int size = batch * width;
            V* keys = stackalloc V[2 * batch];
            I* payload = stackalloc I[2 * batch];
            for (int i = 0; i < batch; i++)
            {
                keys[i] = Unsafe.ReadUnaligned<V>(v + left + i * width);
                keys[i + batch] = Unsafe.ReadUnaligned<V>(v + right - size + i * width);
                if (sizeof(I) > 1)
                {
                    payload[i] = Unsafe.ReadUnaligned<I>(ids + left + i * width);
                    payload[i + batch] = Unsafe.ReadUnaligned<I>(ids + right - size + i * width);
                }
            }

            int lo = left + size, hi = right - size;
            fixed (Vector256<int>* lanes = LaneOrder.Lanes, pairs = LaneOrder.Low)
            {
                while (lo < hi)
                {
                    int start, delta, count = Math.Min(hi - lo, size);
                    if (lo - left < size)
                    {
                        start = lo;
                        lo += count;
                        delta = width;
                    }
                    else
                    {
                        start = hi - width;
                        hi -= count;
                        delta = -width;
                    }
                    for (int i = 0; i < count; i += width, start += delta)
                    {
                        V block = Unsafe.ReadUnaligned<V>(v + start);
                        I tags = sizeof(I) > 1 ? Unsafe.ReadUnaligned<I>(ids + start) : default;
                        int take = Place(v, ids, left, right, block, tags, pivot, upper, lanes, pairs);
                        left += take;
                        right -= width - take;
                    }
                }
                for (int i = 0; i < 2 * batch; i++)
                {
                    int take = Place(v, ids, left, right, keys[i], sizeof(I) > 1 ? payload[i] : default,
                                     pivot, upper, lanes, pairs);
                    left += take;
                    right -= width - take;
                }
            }
            return left;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static uint SmallMask<T>(Vector128<byte> bytes, T pivot, bool upper) where T : unmanaged
        {
            if (typeof(T) == typeof(bool))
                return Vector128.ExtractMostSignificantBits(Vector128.Equals(bytes, Vector128<byte>.Zero));

            if (typeof(T) == typeof(Half))
            {
                var bits = bytes.AsInt16();
                var sign = Vector128.ShiftRightArithmetic(bits, 15);
                var keys = ((bits & Vector128.Create(short.MaxValue)) ^ sign) - sign;
                var bound = Vector128.Create((short)HalfOrderKey(Unsafe.BitCast<T, ushort>(pivot)));
                return Vector128.ExtractMostSignificantBits(upper
                    ? Vector128.LessThanOrEqual(keys, bound) : Vector128.LessThan(keys, bound));
            }
            if (typeof(T) == typeof(char))
            {
                var bound = Vector128.Create(Unsafe.BitCast<T, ushort>(pivot));
                return Vector128.ExtractMostSignificantBits(upper
                    ? Vector128.LessThanOrEqual(bytes.AsUInt16(), bound) : Vector128.LessThan(bytes.AsUInt16(), bound));
            }
            var x = bytes.As<byte, T>();
            var p = Vector128.Create(pivot);
            return Vector128.ExtractMostSignificantBits(upper ? Vector128.LessThanOrEqual(x, p) : Vector128.LessThan(x, p));
        }

        // Write the same packed vector at both ends. The caller commits
        // just the matching prefix on the left and the remaining suffix on
        // the right. On the last vector both addresses coincide.
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static unsafe int Place<T, V, I>(T* v, long* ids, int left, int right, V block, I tags,
            T pivot, bool upper, Vector256<int>* lanes, Vector256<int>* pairs)
            where T : unmanaged where V : unmanaged where I : unmanaged
        {
            int width = sizeof(V) / sizeof(T);
            right -= width;
            uint mask;
            if (sizeof(T) <= 2)
            {
                var bytes = sizeof(V) == 8 ? Vector128.CreateScalarUnsafe(Unsafe.BitCast<V, ulong>(block)).AsByte()
                    : Unsafe.BitCast<V, Vector128<byte>>(block);
                mask = SmallMask(bytes, pivot, upper) & 255;
                var packed = Ssse3.Shuffle(bytes, sizeof(T) == 1 ? LaneOrder.Bytes[mask] : LaneOrder.Words[mask]);
                if (sizeof(V) == 8)
                    Store(v + left, v + right, packed.AsUInt64().ToScalar());
                else
                    Store(v + left, v + right, packed);
            }
            else if (sizeof(V) == 32)
            {
                var keys = Unsafe.BitCast<V, Vector256<T>>(block);
                var p = Vector256.Create(pivot);
                mask = Vector256.ExtractMostSignificantBits(upper
                    ? Vector256.LessThanOrEqual(keys, p) : Vector256.LessThan(keys, p));
                Store(v + left, v + right, Avx2.PermuteVar8x32(keys.AsInt32(), width == 4 ? pairs[mask] : lanes[mask]));
            }
            else
            {
                var keys = Unsafe.BitCast<V, Vector512<T>>(block);
                var p = Vector512.Create(pivot);
                mask = (uint)Vector512.ExtractMostSignificantBits(upper
                    ? Vector512.LessThanOrEqual(keys, p) : Vector512.LessThan(keys, p));
                Store(v + left, v + right, Avx512F.PermuteVar8x64(keys.AsInt64(), Avx512F.ConvertToVector512Int64(lanes[mask])));
            }

            if (sizeof(I) == 64 && !Avx512F.IsSupported)
            {
                var pair = Unsafe.BitCast<I, Vector512<int>>(tags);
                var low = Permute(pair.GetLower(), pair.GetUpper(), pairs[mask]);
                var high = Permute(pair.GetLower(), pair.GetUpper(), LaneOrder.High[mask]);
                Store(ids + left, ids + right, low);
                Store(ids + left + 4, ids + right + 4, high);
            }
            else if (sizeof(I) == 64)
                Store(ids + left, ids + right, Avx512F.PermuteVar8x64(Unsafe.BitCast<I, Vector512<long>>(tags),
                    Avx512F.ConvertToVector512Int64(lanes[mask])));
            else if (sizeof(I) == 32)
                Store(ids + left, ids + right, Avx2.PermuteVar8x32(Unsafe.BitCast<I, Vector256<int>>(tags), pairs[mask]));
            return BitOperations.PopCount(mask);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector256<int> Permute(Vector256<int> lo, Vector256<int> hi, Vector256<int> pos)
        {
            // Each index is two 32-bit lanes. Bits 0..2 select the
            // lane within a half, bit 3 chooses which half supplies it.
            var a = Avx2.PermuteVar8x32(lo, pos);
            var b = Avx2.PermuteVar8x32(hi, pos);
            return Avx.BlendVariable(a.AsSingle(), b.AsSingle(), Avx2.ShiftLeftLogical(pos, 28).AsSingle()).AsInt32();
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static unsafe void Store<V>(void* left, void* right, V packed) where V : unmanaged
        {
            Unsafe.WriteUnaligned(left, packed);
            Unsafe.WriteUnaligned(right, packed);
        }
    }
}
