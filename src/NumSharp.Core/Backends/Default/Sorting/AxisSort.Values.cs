using System;
using System.Numerics;
using System.Runtime.Intrinsics;
using System.Runtime.CompilerServices;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Unmanaged.Pooling;

namespace NumSharp.Backends.Sorting
{
    internal static unsafe partial class AxisSort
    {
        // One or two dimensions leave at most one outer stride after NumPy's _new_sortlike
        // removes the sort axis. The same line kernels handle offsets, gaps and negative steps.
        private static void SortRows(NDArray target, int axis, NDInnerLoopFunc kernel, LineCtx* c, bool reverse)
        {
            Shape shape = target.Shape;
            int width = target.itemsize;
            long rows = target.ndim == 1 ? 1 : shape.dimensions[1 - axis];
            long step = target.ndim == 1 ? 0 : shape.strides[1 - axis] * (long)width;
            byte* start = (byte*)target.Address + shape.offset * width;
            for (long i = 0; i < rows; i++)
            {
                byte* line = start + i * step;
                kernel((void**)&line, &step, 1, c);
                if (reverse)
                {
                    switch (width)
                    {
                        case 1: Reverse<byte>(line, c); break;
                        case 2: Reverse<ushort>(line, c); break;
                        case 4: Reverse<uint>(line, c); break;
                        case 8: Reverse<ulong>(line, c); break;
                        case 16: Reverse<UInt128>(line, c); break;
                    }
                }
            }
        }

        private static void Reverse<T>(byte* line, LineCtx* c) where T : unmanaged
        {
            if (c->inStride == sizeof(T))
            {
                new Span<T>(line, (int)c->n).Reverse();
                return;
            }
            for (long i = 0, j = c->n - 1; i < j; i++, j--)
            {
                T* lo = (T*)(line + i * c->inStride);
                T* hi = (T*)(line + j * c->inStride);
                T v = *lo;
                *lo = *hi;
                *hi = v;
            }
        }

        // Reversing a value sort is valid only when every tie is bit-identical and
        // there is no NaN class to keep at the end. Never reverse an index sort.
        private static bool CanReverseValues(NDArray target)
        {
            if (target.ndim > 2 || target.size > int.MaxValue) return false;
            NPTypeCode tc = target.GetTypeCode;
            if (tc.IsInteger() || tc is NPTypeCode.Boolean or NPTypeCode.Char) return true;
            if (!target.Shape.IsContiguous && !target.Shape.IsFContiguous) return false;

            byte* p = (byte*)target.Address + target.Shape.offset * target.itemsize;
            long n = target.size;
            switch (tc)
            {
                case NPTypeCode.Half:
                    for (long i = 0; i < n; i++)
                    {
                        ushort b = ((ushort*)p)[i];
                        if ((b & 0x7FFF) > 0x7C00 || b == 0x8000) return false;
                    }
                    break;
                case NPTypeCode.Single:
                    for (long i = 0; i < n; i++)
                    {
                        uint b = ((uint*)p)[i];
                        if ((b & 0x7FFFFFFF) > 0x7F800000 || b == 0x80000000) return false;
                    }
                    break;
                case NPTypeCode.Complex:
                    n *= 2;
                    goto case NPTypeCode.Double;
                case NPTypeCode.Double:
                    for (long i = 0; i < n; i++)
                        if (ExceptionalDouble(((double*)p)[i])) return false;
                    break;
                case NPTypeCode.Decimal:
                    Span<int> words = stackalloc int[4];
                    for (long i = 0; i < n; i++)
                    {
                        decimal.GetBits(((decimal*)p)[i], words);
                        if ((words[1] | words[2]) != 0 || !CanonicalDecimal((uint)words[0], words[3])) return false;
                    }
                    break;
                default: return false;
            }
            return true;
        }

        // A trailing decimal zero at nonzero scale or a negative zero permits
        // distinct encodings of equal values. Keep the comparison path for those.
        private static bool CanonicalDecimal(uint coefficient, int flags) =>
            (coefficient != 0 || flags >= 0) && ((flags & 0x00FF0000) == 0 || coefficient % 10 != 0);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static bool ExceptionalDouble(double x) => double.IsNaN(x) || BitConverter.DoubleToUInt64Bits(x) == 0x8000000000000000UL;

        // One lazy allocation for the whole axis walk. A compact integer line needs no keys at
        // all. Like NumPy's radixsort0, alternate with the value buffer only for dense keys
        // exactly as wide as the elements. A 16-bit slice with stride 4 is NOT a uint buffer.
        private static void PrepareKeys(byte* line, LineCtx* c, int width, bool indexed = false)
        {
            bool direct = line != null && c->inStride == width;
            long column = checked(c->n * width);
            int histogram = width * 256 * sizeof(long);
            if (c->workspace == null)
            {
                c->workspaceBytes = checked(histogram + column * (indexed ? 4 : direct ? 1 : 2));
                c->workspace = (byte*)SizeBucketedBufferPool.Take(c->workspaceBytes);
                c->count = (long*)c->workspace;
            }
            byte* keys = c->workspace + histogram;
            byte* other = direct ? line : keys + column;
            if (width == 4)
            {
                c->k32 = (uint*)keys;
                c->t32 = (uint*)other;
            }
            else
            {
                c->k64 = (ulong*)keys;
                c->t64 = (ulong*)other;
                if (indexed)
                {
                    c->idx = (long*)(keys + 2 * column);
                    c->it = (long*)(keys + 3 * column);
                }
            }
        }

        // Integer ties have identical bits. For floats a decreasing run must be
        // strict so a reversal cannot exchange the two zeros. An unordered
        // comparison (NaN) fails both probes and reaches the normal sort.
        private static bool TryMonotone<T>(byte* line, LineCtx* c, bool strict) where T : unmanaged, INumber<T>
        {
            if (c->inStride != sizeof(T) || c->n < 32 || c->n > int.MaxValue) return false;
            T* data = (T*)line;
            int n = (int)c->n;
            int i = 1;
            if (data[0] <= data[n - 1])
            {
                if (Vector256.IsHardwareAccelerated && Vector256<T>.IsSupported)
                {
                    for (; i <= n - Vector256<T>.Count; i += Vector256<T>.Count)
                        if (!Vector256.LessThanOrEqualAll(Vector256.Load(data + i - 1), Vector256.Load(data + i)))
                            return false;
                }
                // The 128-bit unsigned 64-bit comparison costs more than the scalar scan.
                else if (Vector128.IsHardwareAccelerated && Vector128<T>.IsSupported && typeof(T) != typeof(ulong))
                {
                    for (; i <= n - Vector128<T>.Count; i += Vector128<T>.Count)
                        if (!Vector128.LessThanOrEqualAll(Vector128.Load(data + i - 1), Vector128.Load(data + i)))
                            return false;
                }
                for (; i < n; i++)
                    if (!(data[i - 1] <= data[i])) return false;
                return true;
            }
            if (Vector256.IsHardwareAccelerated && Vector256<T>.IsSupported)
            {
                for (; i <= n - Vector256<T>.Count; i += Vector256<T>.Count)
                {
                    var a = Vector256.Load(data + i - 1);
                    var b = Vector256.Load(data + i);
                    if (!(strict ? Vector256.GreaterThanAll(a, b) : Vector256.GreaterThanOrEqualAll(a, b)))
                        return false;
                }
            }
            else if (Vector128.IsHardwareAccelerated && Vector128<T>.IsSupported && typeof(T) != typeof(ulong))
            {
                for (; i <= n - Vector128<T>.Count; i += Vector128<T>.Count)
                {
                    var a = Vector128.Load(data + i - 1);
                    var b = Vector128.Load(data + i);
                    if (!(strict ? Vector128.GreaterThanAll(a, b) : Vector128.GreaterThanOrEqualAll(a, b)))
                        return false;
                }
            }
            for (; i < n; i++)
                if (!(strict ? data[i - 1] > data[i] : data[i - 1] >= data[i])) return false;
            new Span<T>(data, n).Reverse();
            return true;
        }

        // Flip the sign bit on nonnegative lanes, all bits on negative lanes.
        // Stop BEFORE a vector with -0 or NaN so the scalar tail sees every exceptional value.
        internal static long FloatKeys<T>(T* data, T* keys, long n, T infinity)
            where T : unmanaged, IBinaryInteger<T>, IMinMaxValue<T>
        {
            long i = 0;
            if (!Vector256.IsHardwareAccelerated)
            {
                if (!Vector128.IsHardwareAccelerated) return 0;
                var sign128 = Vector128.Create(T.MinValue);
                var limit = Vector128.Create(infinity);
                for (; i <= n - Vector128<T>.Count; i += Vector128<T>.Count)
                {
                    var v = Vector128.Load(data + i);
                    if (Vector128.GreaterThanAny(v & ~sign128, limit) || Vector128.EqualsAny(v, sign128)) break;
                    (v ^ (sign128 | Vector128.LessThan(v, Vector128<T>.Zero))).Store(keys + i);
                }
                return i;
            }
            var sign = Vector256.Create(T.MinValue);
            var inf = Vector256.Create(infinity);
            for (; i <= n - Vector256<T>.Count; i += Vector256<T>.Count)
            {
                var v = Vector256.Load(data + i);
                if (Vector256.GreaterThanAny(v & ~sign, inf) || Vector256.EqualsAny(v, sign)) break;
                (v ^ (sign | Vector256.LessThan(v, Vector256<T>.Zero))).Store(keys + i);
            }
            return i;
        }

        internal static long FloatValues<T>(T* data, T* keys, long n) where T : unmanaged, IBinaryInteger<T>, IMinMaxValue<T>
        {
            long i = 0;
            if (!Vector256.IsHardwareAccelerated)
            {
                if (!Vector128.IsHardwareAccelerated) return 0;
                var sign128 = Vector128.Create(T.MinValue);
                for (; i <= n - Vector128<T>.Count; i += Vector128<T>.Count)
                {
                    var k = Vector128.Load(keys + i);
                    (k ^ (sign128 | ~Vector128.LessThan(k, Vector128<T>.Zero))).Store(data + i);
                }
                return i;
            }
            var sign = Vector256.Create(T.MinValue);
            for (; i <= n - Vector256<T>.Count; i += Vector256<T>.Count)
            {
                var k = Vector256.Load(keys + i);
                (k ^ (sign | ~Vector256.LessThan(k, Vector256<T>.Zero))).Store(data + i);
            }
            return i;
        }

        // An ndarray can expose noncanonical Boolean bytes. They sort by unsigned
        // byte value in NumPy, so bail out before changing the line if any exceed 1.
        private static bool TryBooleanSort(byte* line, LineCtx* c)
        {
            // A short strided Boolean line usually needs just two output runs.
            if (c->inStride != 1 && c->n < StridedByteMin)
                return TryCountingSort<byte>(line, c);
            if (!Vector128.IsHardwareAccelerated || c->inStride != 1 || c->n < 16 || c->n > int.MaxValue)
                return false;
            int n = (int)c->n, i = 0, ones = 0;
            if (Vector256.IsHardwareAccelerated && n >= 32)
            {
                var one = Vector256.Create((byte)1);
                var max = Vector256<byte>.Zero;
                for (; i <= n - 32; i += 32)
                {
                    var v = Vector256.Load(line + i);
                    max = Vector256.Max(max, v);
                    ones += BitOperations.PopCount(Vector256.Equals(v, one).ExtractMostSignificantBits());
                }
                if (Vector256.GreaterThanAny(max, one)) return false;
            }
            else
            {
                var one = Vector128.Create((byte)1);
                var max = Vector128<byte>.Zero;
                for (; i <= n - 16; i += 16)
                {
                    var v = Vector128.Load(line + i);
                    max = Vector128.Max(max, v);
                    ones += BitOperations.PopCount(Vector128.Equals(v, one).ExtractMostSignificantBits());
                }
                if (Vector128.GreaterThanAny(max, one)) return false;
            }
            for (; i < n; i++)
            {
                if (line[i] > 1) return false;
                ones += line[i];
            }
            new Span<byte>(line, n - ones).Clear();
            new Span<byte>(line + n - ones, ones).Fill(1);
            return true;
        }

        // Use the same insertion base case as NumPy's quicksort on a short
        // contiguous integer row. No keys or scatter buffers are needed.
        private static bool TryIntegerLine<T>(byte* line, LineCtx* c)
            where T : unmanaged, IBinaryInteger<T>, IMinMaxValue<T>
        {
            if (sizeof(T) == 4 && c->inStride == 4 && SortNetwork.WideEnabled(c->n))
            {
                if (TryMonotone<T>(line, c, strict: false)) return true;
                if (typeof(T) == typeof(int)) SortNetwork.SortSigned((int*)line, (int)c->n);
                else SortNetwork.Sort((uint*)line, (int)c->n);
                return true;
            }
            if (sizeof(T) <= 4 && SortNetwork.Enabled(c->n))
                return TryMonotone<T>(line, c, strict: false);
            if (c->n <= 16 && c->inStride == sizeof(T))
            {
                T* data = (T*)line;
                for (int i = 1; i < c->n; i++)
                {
                    T v = data[i];
                    int j = i;
                    while (j > 0 && data[j - 1] > v)
                    {
                        data[j] = data[j - 1];
                        j--;
                    }
                    data[j] = v;
                }
                return true;
            }
            // At 128 strided bytes the scattered output of a sparse histogram
            // cost 13–23% more than one radix pass on worker2.
            if (sizeof(T) == 1 && c->inStride != 1 && c->n < StridedByteMin) return false;
            if (TryMonotone<T>(line, c, strict: false) || TryCountingSort<T>(line, c)) return true;
            // For a large unsigned 16-bit domain, the full histogram indexes
            // by the value itself. Keep the range check off that hot loop.
            if (sizeof(T) > 1 && c->n >= 128 && c->n <= int.MaxValue &&
                !(sizeof(T) == 2 && T.MinValue == T.Zero && c->n >= Full16Min) &&
                TryMediumRange<T>(line, c)) return true;
            if (sizeof(T) == 2 && c->n >= Full16Min && c->n <= int.MaxValue)
            {
                CountFull16<T>(line, c);
                return true;
            }
            return false;
        }

        // A short 64-bit row with a compact range can use the four-lane
        // uint network. Verify every difference before writing to the view.
        [SkipLocalsInit]
        private static bool TryNarrowLine<T, K>(byte* line, LineCtx* c)
            where T : unmanaged where K : struct, IKey64<T>
        {
            K k = default;
            ulong first = k.To(*(T*)line);
            ulong origin = first <= int.MaxValue ? 0 : Math.Min(first - int.MaxValue, ulong.MaxValue - uint.MaxValue);
            uint* keys = stackalloc uint[64];
            for (int i = 0; i < c->n; i++)
            {
                ulong delta = unchecked(k.To(*(T*)(line + i * c->inStride)) - origin);
                if (delta > uint.MaxValue) return false;
                keys[i] = (uint)delta;
            }
            SortNetwork.Sort(keys, (int)c->n);
            for (int i = 0; i < c->n; i++)
                *(T*)(line + i * c->inStride) = k.From(origin + keys[i]);
            return true;
        }

        // The histogram wins by 128 values on compact random inputs. A range
        // miss never writes the line, so a late outlier can still fall back.
        private const int CountingMin = 128;
        private const int StridedByteMin = 256;
        private const int Full16Bins = 1 << 16;
        private const int Full16Min = 4 * Full16Bins;

        // At least four entries per bin on average amortize the larger histogram.
        // Every wide 16-bit row of this length takes this path, so the single
        // workspace can be reused unchanged. Compact rows need no workspace.
        private static void CountFull16<T>(byte* line, LineCtx* c)
            where T : unmanaged, IBinaryInteger<T>, IMinMaxValue<T>
        {
            if (c->workspace == null)
            {
                c->workspaceBytes = Full16Bins * sizeof(int);
                c->workspace = (byte*)SizeBucketedBufferPool.Take(c->workspaceBytes);
            }
            var counts = new Span<int>(c->workspace, Full16Bins);
            counts.Clear();
            int sign = typeof(T) == typeof(short) ? 0x8000 : 0;
            for (int i = 0; i < c->n; i++) counts[*(ushort*)(line + i * c->inStride) ^ sign]++;
            WriteCounts<T>(line, c, counts, ulong.CreateTruncating(T.MinValue));
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static bool TryCountingSort<T>(byte* line, LineCtx* c)
            where T : unmanaged, IBinaryInteger<T>, IMinMaxValue<T>
        {
            if (c->n < CountingMin || c->n > int.MaxValue) return false;
            int n = (int)c->n;
            long stride = c->inStride;
            // Subtract the type minimum modulo 2^64. Negative and positive neighbours
            // get adjacent keys, even for Int64. Clamp both ends to prevent wraparound.
            ulong bias = ulong.CreateTruncating(T.MinValue);
            int bins = sizeof(T) == 1 ? 256 : 512;
            ulong first = unchecked(ulong.CreateTruncating(*(T*)line) - bias);
            ulong min = sizeof(T) == 1 || first < 256 ? 0 : Math.Min(first - 256, ulong.MaxValue - 511);
            ulong origin = unchecked(min + bias);
            Span<int> counts = stackalloc int[bins];
            counts.Clear();
            for (int i = 0; i < n; i++)
            {
                ulong bucket = unchecked(ulong.CreateTruncating(*(T*)(line + i * stride)) - origin);
                if (bucket >= (ulong)bins) return false;
                counts[(int)bucket]++;
            }
            WriteCounts<T>(line, c, counts, origin);
            return true;
        }

        // Retry a compact-range miss on longer lines. A full-width input normally
        // rejects at the second value, before clearing the larger histogram.
        [SkipLocalsInit]
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static bool TryMediumRange<T>(byte* line, LineCtx* c)
            where T : unmanaged, IBinaryInteger<T>, IMinMaxValue<T>
        {
            const int bins = 4096;
            long step = c->inStride;
            ulong bias = ulong.CreateTruncating(T.MinValue);
            ulong first = unchecked(ulong.CreateTruncating(*(T*)line) - bias);
            ulong min = first < bins / 2 ? 0 : Math.Min(first - bins / 2, ulong.MaxValue - (bins - 1));
            ulong origin = unchecked(min + bias);
            if (unchecked(ulong.CreateTruncating(*(T*)(line + step)) - origin) >= bins) return false;
            if (c->n < bins) return TryTwoDigits<T>(line, step, (int)c->n, origin);
            int* counts = stackalloc int[bins];
            new Span<int>(counts, bins).Clear();
            int n = (int)c->n;
            for (int i = 0; i < n; i++)
            {
                ulong bucket = unchecked(ulong.CreateTruncating(*(T*)(line + i * step)) - origin);
                if (bucket >= bins) return false;
                counts[(int)bucket]++;
            }
            WriteCounts<T>(line, c, new ReadOnlySpan<int>(counts, bins), origin);
            return true;
        }

        // A 4096-bin scan costs more than two six-bit passes on a shorter
        // line. Save the checked deltas so the scatter sees exactly the keys
        // counted, even on a strided view. A miss leaves the whole line intact.
        [SkipLocalsInit]
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static bool TryTwoDigits<T>(byte* line, long step, int n, ulong origin)
            where T : unmanaged, IBinaryInteger<T>
        {
            const int bins = 64;
            int* low = stackalloc int[2 * bins];
            int* high = low + bins;
            new Span<int>(low, 2 * bins).Clear();
            ushort* keys = stackalloc ushort[2 * n]; // n < 4096
            ushort* tmp = keys + n;
            for (int i = 0; i < n; i++)
            {
                ulong delta = unchecked(ulong.CreateTruncating(*(T*)(line + i * step)) - origin);
                if (delta >= bins * bins) return false;
                int k = (int)delta;
                keys[i] = (ushort)k;
                low[k & 63]++;
                high[k >> 6]++;
            }

            int a = 0, b = 0;
            for (int i = 0; i < bins; i++)
            {
                int x = low[i], y = high[i];
                low[i] = a;
                high[i] = b;
                a += x;
                b += y;
            }
            for (int i = 0; i < n; i++)
                tmp[low[keys[i] & 63]++] = keys[i];
            for (int i = 0; i < n; i++)
            {
                uint k = tmp[i];
                int index = high[k >> 6]++;
                *(T*)(line + index * step) = T.CreateTruncating(unchecked(origin + k));
            }
            return true;
        }

        private static void WriteCounts<T>(byte* line, LineCtx* c, ReadOnlySpan<int> counts, ulong origin)
            where T : unmanaged, IBinaryInteger<T>
        {
            long stride = c->inStride;
            int written = 0;
            for (int j = 0; j < counts.Length; j++)
            {
                int count = counts[j];
                if (count == 0) continue;
                T value = T.CreateTruncating(unchecked(origin + (uint)j));
                if (stride == sizeof(T))
                    new Span<T>((T*)line + written, count).Fill(value);
                else
                    for (int k = 0; k < count; k++) *(T*)(line + (written + k) * stride) = value;
                written += count;
                if (written == c->n) break;
            }
        }

        // For ordinary binary16 values the float-flip mapping is reversible, so
        // two radix bytes suffice without widening through float or rounding.
        private static void SortLineHalf(byte* line, LineCtx* c)
        {
            PrepareKeys(null, c, 4);
            long n = c->n, stride = c->inStride;
            uint* keys = c->k32;
            long done = 0;
            if (stride == 2 && Vector128.IsHardwareAccelerated)
            {
                // Binary16 uses the same ordered integer transform. Widen the
                // transformed bits, never the floating-point values.
                if (Vector256.IsHardwareAccelerated)
                {
                    var sign = Vector256.Create(short.MinValue);
                    for (; done <= n - 16; done += 16)
                    {
                        var v = Vector256.Load((short*)line + done);
                        if (Vector256.GreaterThanAny(v & ~sign, Vector256.Create((short)0x7c00)) ||
                            Vector256.EqualsAny(v, sign)) break;
                        var pair = Vector256.Widen((v ^ (sign | Vector256.LessThan(v, Vector256<short>.Zero))).AsUInt16());
                        pair.Lower.Store(keys + done);
                        pair.Upper.Store(keys + done + 8);
                    }
                }
                else
                {
                    var sign = Vector128.Create(short.MinValue);
                    for (; done <= n - 8; done += 8)
                    {
                        var v = Vector128.Load((short*)line + done);
                        if (Vector128.GreaterThanAny(v & ~sign, Vector128.Create((short)0x7c00)) ||
                            Vector128.EqualsAny(v, sign)) break;
                        var pair = Vector128.Widen((v ^ (sign | Vector128.LessThan(v, Vector128<short>.Zero))).AsUInt16());
                        pair.Lower.Store(keys + done);
                        pair.Upper.Store(keys + done + 4);
                    }
                }
            }
            for (long i = done; i < n; i++)
            {
                ushort b = *(ushort*)(line + i * stride);
                if (b == 0x8000 || (b & 0x7FFF) > 0x7C00)
                {
                    if (c->stable) StableHalfSpecial(line, c);
                    else SortLineScalar<Half, HalfCmp>(line, c);
                    return;
                }
                keys[i] = (ushort)(b ^ (((short)b >> 15) | 0x8000));
            }
            uint* result = SortNetwork.SortOrRadix(keys, c->t32, n, 2, c->count);
            for (long i = 0; i < n; i++)
                *(ushort*)(line + i * stride) = HalfBits(result[i]);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static ushort HalfBits(uint key) => (ushort)(key ^ (((key >> 15) - 1) | 0x8000));

        // Keep both zero signs and all NaN payloads in input order. As in the
        // Single/Double kernels, the upper end of the key buffer is free for ties.
        private static void StableHalfSpecial(byte* line, LineCtx* c)
        {
            long n = c->n, s = c->inStride, m = 0;
            for (long i = 0; i < c->n; i++)
            {
                ushort b = *(ushort*)(line + i * s);
                int mag = b & 0x7FFF;
                if (mag == 0 || mag > 0x7C00) c->k32[--n] = b;
                else c->k32[m++] = HArgKey16(b);
            }
            uint* result = SortNetwork.SortOrRadix(c->k32, c->t32, m, 2, c->count);
            long p = 0, j = 0;
            while (j < m && result[j] < 0x8000) *(ushort*)(line + p++ * s) = HalfBits(result[j++]);
            for (long i = c->n; i > n; )
            {
                ushort b = (ushort)c->k32[--i];
                if ((b & 0x7FFF) == 0) *(ushort*)(line + p++ * s) = b;
            }
            while (j < m) *(ushort*)(line + p++ * s) = HalfBits(result[j++]);
            for (long i = c->n; i > n; )
            {
                ushort b = (ushort)c->k32[--i];
                if ((b & 0x7FFF) != 0) *(ushort*)(line + p++ * s) = b;
            }
        }

        // The two adjacent 8-byte key columns are dead after the permutation
        // is known. They now hold one line of 16-byte values, including all bits
        // the ordering keys do not encode. Never gather in place over unread data.
        private static T* GatherWide<T>(byte* line, LineCtx* c, long* order) where T : unmanaged
        {
            T* result = (T*)c->k64;
            for (int i = 0; i < c->n; i++)
                result[i] = *(T*)(line + order[i] * c->inStride);
            return result;
        }

        private static void StoreWide<T>(byte* line, LineCtx* c, T* result) where T : unmanaged
        {
            if (c->inStride == sizeof(T))
            {
                Buffer.MemoryCopy(result, line, c->n * sizeof(T), c->n * sizeof(T));
                return;
            }
            for (int i = 0; i < c->n; i++)
                *(T*)(line + i * c->inStride) = result[i];
        }

        // A 128-value complex line already amortizes the histograms. Decimal's
        // cheaper comparison needs a longer line before a permutation pays off.
        private const int ComplexRadixMin = 128;
        private const int DecimalRadixMin = 256;

        // A real-valued complex row has the same order as its real parts.
        // Reject a nonzero imaginary bit pattern, NaN or negative real zero
        // before writing anything. Equal admitted values have identical bits.
        [SkipLocalsInit]
        private static bool TryShortRealComplex(byte* line, long stride, int n)
        {
            double* real = stackalloc double[64];
            for (int i = 0; i < n; i++)
            {
                Complex v = *(Complex*)(line + i * stride);
                if (BitConverter.DoubleToUInt64Bits(v.Imaginary) != 0 || ExceptionalDouble(v.Real))
                    return false;
                real[i] = v.Real;
            }
            SortNetwork.SortDoubles(real, n);
            for (int i = 0; i < n; i++)
                *(Complex*)(line + i * stride) = new Complex(real[i], 0.0);
            return true;
        }

        private static void SortLineComplex(byte* line, LineCtx* c)
        {
            int n = (int)c->n;
            if (n is >= 8 and <= 64 && System.Runtime.Intrinsics.X86.Avx.IsSupported &&
                TryShortRealComplex(line, c->inStride, n)) return;
            if (n < ComplexRadixMin && !c->stable)
            {
                SortLineScalar<Complex, ComplexCmp>(line, c);
                return;
            }
            PrepareKeys(null, c, 8, indexed: true);
            ulong imaginary = 0;
            for (int i = 0; i < n; i++)
            {
                Complex v = *(Complex*)(line + i * c->inStride);
                if (ExceptionalDouble(v.Real) || ExceptionalDouble(v.Imaginary))
                {
                    if (!c->stable)
                    {
                        SortLineScalar<Complex, ComplexCmp>(line, c);
                        return;
                    }
                    // The stable index kernel knows all four NaN classes and zero ties.
                    LineCtx index = *c;
                    index.outStride = sizeof(long);
                    ArgLineC128(line, (byte*)c->idx, &index);
                    StoreWide(line, c, GatherWide<Complex>(line, c, c->idx));
                    return;
                }
                imaginary |= BitConverter.DoubleToUInt64Bits(v.Imaginary);
                c->k64[i] = FKey64(v.Real);
                c->idx[i] = i;
            }
            // A real array promoted to complex has only positive zero imaginary
            // components. Reversible real keys then encode the entire value and
            // there is no index permutation or secondary order to compute.
            if (imaginary == 0 && n >= ComplexRadixMin)
            {
                ulong* realKeys = n <= 4096 && TryTwoPass(c->k64, c->t64, n, (int*)c->count)
                    ? c->k64
                    : RadixSort.SortValues64(c->k64, c->t64, n, c->count);
                for (int i = 0; i < n; i++)
                    *(Complex*)(line + i * c->inStride) = new Complex(FVal64(realKeys[i]), 0.0);
                return;
            }
            long* order = RadixSort.ArgSortU64(c->k64, c->t64, c->idx, c->it, n, c->count);
            Complex* result = GatherWide<Complex>(line, c, order);
            // A distinct real part already decides the order. Only its ties
            // need the secondary comparison. No two equal values differ in bits.
            for (int i = 1; i < n; i++)
            {
                if (result[i].Real != result[i - 1].Real) continue;
                int first = i - 1;
                while (i < n && result[i].Real == result[first].Real) i++;
                int count = i - first;
                if (count < ComplexRadixMin)
                {
                    new Span<Complex>(result + first, count).Sort(default(ComplexCmp));
                    continue;
                }
                // A long run (e.g. pure imaginary input) can reuse the now-dead
                // permutation columns for a second value sort on the imaginary part.
                ulong* keys = (ulong*)c->idx;
                for (int j = 0; j < count; j++) keys[j] = FKey64(result[first + j].Imaginary);
                ulong* sorted = RadixSort.SortValues64(keys, (ulong*)c->it, count, c->count);
                double real = result[first].Real;
                for (int j = 0; j < count; j++)
                    result[first + j] = new Complex(real, FVal64(sorted[j]));
            }
            StoreWide(line, c, result);
        }

        // Exact fixed-point keys for common Decimal inputs. A 32-bit coefficient
        // times 10^9 fits a signed long. Never order a Decimal by a double cast.
        private static void SortLineDecimal(byte* line, LineCtx* c)
        {
            if (c->n < DecimalRadixMin)
            {
                CompareDecimals(line, c);
                return;
            }
            if (c->inStride == sizeof(decimal) && TryOrderedDecimal((decimal*)line, (int)c->n))
                return;
            PrepareKeys(null, c, 8, indexed: true);
            if (!TryDecimalKeys(line, c->inStride, c->n, c->k64, c->idx, canonicalOnly: !c->stable))
            {
                CompareDecimals(line, c);
                return;
            }
            long* order = RadixSort.ArgSortU64(c->k64, c->t64, c->idx, c->it, c->n, c->count);
            StoreWide(line, c, GatherWide<decimal>(line, c, order));
        }

        // A partition permutes the original Decimal representations alongside
        // these keys, so equal keys need not have identical scale or zero sign.
        internal static bool TryDecimalKeys(byte* line, long stride, long n, ulong* keys, long* payload,
            bool canonicalOnly, bool keepBits = false)
        {
            ReadOnlySpan<uint> factors = [1000000000, 100000000, 10000000, 1000000, 100000, 10000, 1000, 100, 10, 1];
            Span<int> words = stackalloc int[4];
            for (long i = 0; i < n; i++)
            {
                decimal.GetBits(*(decimal*)(line + i * stride), words);
                int scale = (words[3] >> 16) & 255;
                uint low = (uint)words[0];
                // The default comparison sort can permute ties. Keep
                // it for signed zero and non-minimal scales where this is visible.
                if ((words[1] | words[2]) != 0 || scale >= factors.Length ||
                    (canonicalOnly && !CanonicalDecimal(low, words[3])))
                    return false;
                long v = (long)low * factors[scale];
                keys[i] = (ulong)(words[3] < 0 ? -v : v) ^ 0x8000000000000000UL;
                payload[i] = keepBits ? ((long)words[3] << 32) | low : i;
            }
            return true;
        }

        // Reversing equal decimals with different scales or zero signs can
        // visibly exchange their encodings. Defer those rows to the usual sort.
        private static bool TryOrderedDecimal(decimal* p, int n)
        {
            bool reverse = p[0] > p[n - 1];
            for (int i = 1; i < n; i++)
            {
                int cmp = decimal.Compare(p[i - 1], p[i]);
                if (reverse ? cmp < 0 : cmp > 0) return false;
                if (cmp == 0 && *(UInt128*)(p + i - 1) != *(UInt128*)(p + i)) return false;
            }
            if (reverse) new Span<decimal>(p, n).Reverse();
            return true;
        }

        private static void CompareDecimals(byte* line, LineCtx* c)
        {
            if (!c->stable)
            {
                SortLineScalar<decimal, DecimalCmp>(line, c);
                return;
            }
            PrepareKeys(null, c, 8, indexed: true);
            LineCtx index = *c;
            index.outStride = sizeof(long);
            ArgLineScalar<decimal, DecimalCmp>(line, (byte*)c->idx, &index);
            StoreWide(line, c, GatherWide<decimal>(line, c, c->idx));
        }
    }
}
