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
        // One or two dimensions leave at most one outer stride. For a dense
        // permutation with the sorted axis innermost, all higher-rank lines
        // are also disjoint and can be visited in physical memory order.
        private static void SortRows(NDArray target, int axis, NDInnerLoopFunc kernel, LineCtx* c, bool reverse)
        {
            Shape shape = target.Shape;
            int width = target.itemsize;
            long rows = shape.size / c->n;
            long step = target.ndim == 2 ? shape.strides[1 - axis] * (long)width : c->n * width;
            byte* start = (byte*)target.Address + shape.offset * width;
            // A block of adjacent, disjoint lines is already laid out for a
            // vertical sorting network. Walk negative outer strides in physical
            // order. Reverse an integer sort by reversing the element stride.
            if (target.ndim == 2 && c->n is 8 or 16 or 32 && target.GetTypeCode is NPTypeCode.UInt32 or NPTypeCode.Int32 &&
                (step == width || step == -width) && rows >= Vector<uint>.Count && SortNetwork.Enabled(c->n))
            {
                long stride = shape.strides[axis];
                if (stride >= rows || stride <= -rows)
                {
                    if (step < 0) start += (rows - 1) * step;
                    if (reverse)
                    {
                        start += (c->n - 1) * c->inStride;
                        stride = -stride;
                    }
                    if (target.GetTypeCode == NPTypeCode.UInt32)
                        SortNetwork.SortAdjacentLines((uint*)start, stride, rows, (int)c->n);
                    else
                        SortNetwork.SortAdjacentLines((int*)start, stride, rows, (int)c->n);
                    return;
                }
            }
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

        // A NaN fails both probes. For floats verify the zero signs
        // before reversing a nonincreasing run.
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
                    if (!Vector256.GreaterThanOrEqualAll(a, b))
                        return false;
                }
            }
            else if (Vector128.IsHardwareAccelerated && Vector128<T>.IsSupported && typeof(T) != typeof(ulong))
            {
                for (; i <= n - Vector128<T>.Count; i += Vector128<T>.Count)
                {
                    var a = Vector128.Load(data + i - 1);
                    var b = Vector128.Load(data + i);
                    if (!Vector128.GreaterThanOrEqualAll(a, b))
                        return false;
                }
            }
            for (; i < n; i++)
                if (!(data[i - 1] >= data[i])) return false;
            // Equal nonzero numbers have identical bits. A reversal can
            // change the order of signed zeros, which goes through the
            // stable zero handler instead. Check only after the scan succeeds.
            if (strict && (typeof(T) == typeof(float)
                ? new ReadOnlySpan<int>(data, n).Contains(int.MinValue)
                : new ReadOnlySpan<long>(data, n).Contains(long.MinValue))) return false;
            new Span<T>(data, n).Reverse();
            return true;
        }

        private static void FlipSign32(uint* src, uint* dst, int n)
        {
            int i = 0;
            if (Vector256.IsHardwareAccelerated)
            {
                var sign = Vector256.Create(0x80000000u);
                for (; i <= n - 8; i += 8)
                    (Vector256.Load(src + i) ^ sign).Store(dst + i);
            }
            else if (Vector128.IsHardwareAccelerated)
            {
                var sign = Vector128.Create(0x80000000u);
                for (; i <= n - 4; i += 4)
                    (Vector128.Load(src + i) ^ sign).Store(dst + i);
            }
            for (; i < n; i++) dst[i] = src[i] ^ 0x80000000u;
        }

        // Gather whole vectors using the logical stride. Stop before the
        // first exceptional vector so the existing scalar path can resume.
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static long GatherSingleKeys(byte* line, long stride, uint* keys, long n)
        {
            var offsets = Vector256.Create(0, 1, 2, 3, 4, 5, 6, 7) * (int)stride;
            var sign = Vector256.Create(int.MinValue);
            var infinity = Vector256.Create(0x7f800000);
            long i = 0;
            for (; i <= n - 8; i += 8)
            {
                var v = System.Runtime.Intrinsics.X86.Avx2.GatherVector256((int*)(line + i * stride), offsets, 1);
                if (Vector256.GreaterThanAny(v & ~sign, infinity) || Vector256.EqualsAny(v, sign)) break;
                (v ^ (sign | (v >> 31))).AsUInt32().Store(keys + i);
            }
            return i;
        }

        // Flip the sign bit on nonnegative lanes, all bits on negative lanes.
        // Stop BEFORE a vector with -0 or NaN so the scalar tail sees every exceptional value.
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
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

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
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
            // Count canonical byte booleans in short rows without allocating
            // a key column or touching the next (possibly unmapped) row.
            if (c->n is >= 2 and < 16 || (c->inStride != 1 && c->n < 128))
            {
                long stride = c->inStride;
                int set = 0;
                for (int k = 0; k < c->n; k++)
                {
                    byte x = line[k * stride];
                    if (x > 1) return false;
                    set += x;
                }
                for (int k = 0; k < c->n; k++)
                    line[k * stride] = (byte)(k < c->n - set ? 0 : 1);
                return true;
            }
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
            if (n == 32 && Vector256.IsHardwareAccelerated)
            {
                var index = Vector256.Create((sbyte)0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
                    16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31);
                var mask = Vector256.GreaterThan(index, Vector256.Create((sbyte)(31 - ones)));
                (mask.AsByte() & Vector256.Create((byte)1)).Store(line);
                return true;
            }
            new Span<byte>(line, n - ones).Clear();
            new Span<byte>(line + n - ones, ones).Fill(1);
            return true;
        }

        // Constant integer vectors only need a copy. Fuse the equality
        // check with that copy so the hot path reads each cache line once.
        // A late miss leaves an ordinary private copy ready for sorting.
        [NDScoped]
        private static NDArray CopyMaybeConstant64(NDArray a, NPY_SORTKIND kind)
        {
            int n = (int)a.size;
            ulong* source = (ulong*)a.Address + a.Shape.offset;
            var output = a.TensorEngine.NewArray(a.typecode, Shape.Vector(n), false);
            ulong* dest = (ulong*)output.Address;
            ulong value = source[0];
            int width = Vector<ulong>.Count;
            var expected = new Vector<ulong>(value);
            var diff = Vector<ulong>.Zero;
            int i = 0;
            for (; i <= n - 4 * width; i += 4 * width)
            {
                var x = Unsafe.ReadUnaligned<Vector<ulong>>(source + i);
                var y = Unsafe.ReadUnaligned<Vector<ulong>>(source + i + width);
                var z = Unsafe.ReadUnaligned<Vector<ulong>>(source + i + 2 * width);
                var w = Unsafe.ReadUnaligned<Vector<ulong>>(source + i + 3 * width);
                Unsafe.WriteUnaligned(dest + i, x);
                Unsafe.WriteUnaligned(dest + i + width, y);
                Unsafe.WriteUnaligned(dest + i + 2 * width, z);
                Unsafe.WriteUnaligned(dest + i + 3 * width, w);
                diff |= ((x ^ expected) | (y ^ expected)) | ((z ^ expected) | (w ^ expected));
            }
            bool equal = diff == Vector<ulong>.Zero;
            for (; i < n; i++)
            {
                ulong x = source[i];
                dest[i] = x;
                equal &= x == value;
            }
            GC.KeepAlive(a);
            if (!equal) SortInPlace(output, 0, kind);
            return output;
        }

        private static bool SampleConstant64(NDArray a)
        {
            ulong* p = (ulong*)a.Address + a.Shape.offset;
            return p[0] == p[1] && p[0] == p[a.size / 2] && p[0] == p[a.size - 1];
        }

        // Sample only to choose a route. Leave compact, constant and
        // monotone vectors on the counting and ordered-run paths.
        private static bool IsWideVector(NDArray a)
        {
            uint* p = (uint*)a.Address + a.Shape.offset;
            uint sign = a.typecode == NPTypeCode.Int32 ? 0x80000000u : 0;
            uint min = p[0] ^ sign, max = min, last = min;
            bool up = false, down = false;
            for (int i = 1; i < 8; i++)
            {
                uint value = p[i] ^ sign;
                up |= value > last;
                down |= value < last;
                min = Math.Min(min, value);
                max = Math.Max(max, value);
                last = value;
            }
            return up && down && max - min >= 4096;
        }

        [NDScoped]
        private static NDArray SortWideVector(NDArray a)
        {
            int n = (int)a.size;
            var output = a.TensorEngine.NewArray(a.typecode, Shape.Vector(n), false);
            uint* source = (uint*)a.Address + a.Shape.offset;
            long bytes = VectorKeySort.CopyScratchBytes(n);
            IntPtr scratch = SizeBucketedBufferPool.Take(bytes);
            try
            {
                if (a.typecode == NPTypeCode.Int32)
                    VectorKeySort.SortCopy((int*)source, (int*)output.Address, (int*)scratch, n);
                else
                    VectorKeySort.SortCopy(source, (uint*)output.Address, (uint*)scratch, n);
            }
            finally
            {
                SizeBucketedBufferPool.Return(scratch, bytes);
                GC.KeepAlive(a);
            }
            return output;
        }

        // Like NumPy's buffered _new_sortlike loop, gather the logical
        // line once and scatter the result back through its original stride.
        [SkipLocalsInit]
        private static void SortStrided32(byte* line, long stride, int n, bool signed)
        {
            uint* data = stackalloc uint[n];
            for (int i = 0; i < n; i++) data[i] = *(uint*)(line + i * stride);
            SortContiguous32(data, n, signed);
            for (int i = 0; i < n; i++) *(uint*)(line + i * stride) = data[i];
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void SortContiguous32(uint* data, int n, bool signed)
        {
            if (n is >= 25 and <= 32 && SortNetwork.TryPackedPair(data, n, signed)) return;
            if (n > 32 && SortNetwork.TryPacked(data, n, signed)) return;
            if (signed) SortNetwork.SortSigned((int*)data, n);
            else SortNetwork.Sort(data, n);
        }

        // Use the same insertion base case as NumPy's quicksort on a short
        // contiguous integer row. No keys or scatter buffers are needed.
        private static bool TryIntegerLine<T>(byte* line, LineCtx* c)
            where T : unmanaged, IBinaryInteger<T>, IMinMaxValue<T>
        {
            if (sizeof(T) == 1 && c->n is >= 8 and <= 16 && c->inStride == 1 &&
                System.Runtime.Intrinsics.X86.Ssse3.IsSupported && System.Runtime.Intrinsics.X86.Sse41.IsSupported)
            {
                SortNetwork.SortBytes(line, (int)c->n, typeof(T) == typeof(sbyte));
                return true;
            }
            if (sizeof(T) == 2 && c->n is 8 or 16 or 32 && c->inStride == 2 && SortNetwork.WordEnabled)
            {
                SortNetwork.SortWords((ushort*)line, (int)c->n, typeof(T) == typeof(short));
                return true;
            }
            if (sizeof(T) == 4 && SortNetwork.WideEnabled(c->n))
            {
                if (TryMonotone<T>(line, c, strict: false)) return true;
                if (c->inStride == 4) SortContiguous32((uint*)line, (int)c->n, typeof(T) == typeof(int));
                else SortStrided32(line, c->inStride, (int)c->n, typeof(T) == typeof(int));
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

        // An aligned block of eight keys cannot cross the signed wrap point.
        // Keep one vector accumulator per key. The OR tests all lanes before
        // the first write, including a late value outside the block.
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static bool TryEightBins(uint* data, int n)
        {
            uint first = data[0] & ~7u;
            if (((data[1] ^ first) | (data[n / 2] ^ first) | (data[n - 1] ^ first)) >= 8)
                return false;
            var a = Vector256<uint>.Zero;
            var b = a; var c = a; var d = a;
            var e = a; var f = a; var g = a; var h = a;
            var check = a;
            int i = 0;
            for (; i <= n - 8; i += 8)
            {
                var v = Vector256.Load(data + i) ^ Vector256.Create(first);
                check |= v;
                a -= Vector256.Equals(v, Vector256<uint>.Zero);
                b -= Vector256.Equals(v, Vector256.Create(1u));
                c -= Vector256.Equals(v, Vector256.Create(2u));
                d -= Vector256.Equals(v, Vector256.Create(3u));
                e -= Vector256.Equals(v, Vector256.Create(4u));
                f -= Vector256.Equals(v, Vector256.Create(5u));
                g -= Vector256.Equals(v, Vector256.Create(6u));
                h -= Vector256.Equals(v, Vector256.Create(7u));
            }
            if (!Vector256.EqualsAll(check >> 3, Vector256<uint>.Zero)) return false;
            Span<uint> counts = stackalloc uint[8]
            {
                Vector256.Sum(a), Vector256.Sum(b), Vector256.Sum(c), Vector256.Sum(d),
                Vector256.Sum(e), Vector256.Sum(f), Vector256.Sum(g), Vector256.Sum(h)
            };
            for (; i < n; ++i)
            {
                uint index = data[i] ^ first;
                if (index >= 8) return false;
                counts[(int)index]++;
            }
            for (int j = 0; j < counts.Length; ++j)
            {
                int count = (int)counts[j];
                new Span<uint>(data, count).Fill(first + (uint)j);
                data += count;
            }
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
            if (sizeof(T) == 4 && stride == 4 && n >= 4096 && Vector256.IsHardwareAccelerated &&
                TryEightBins((uint*)line, n)) return true;
            // Subtract the type minimum modulo 2^64. Negative and positive neighbours
            // get adjacent keys, even for Int64. Clamp both ends to prevent wraparound.
            ulong bias = ulong.CreateTruncating(T.MinValue);
            int bins = sizeof(T) == 1 ? 256 : 512;
            ulong first = unchecked(ulong.CreateTruncating(*(T*)line) - bias);
            ulong min = sizeof(T) == 1 || first < 256 ? 0 : Math.Min(first - 256, ulong.MaxValue - 511);
            ulong origin = unchecked(min + bias);
            Span<int> counts = stackalloc int[bins];
            counts.Clear();
            if (sizeof(T) == 4 && stride == 4 && n >= 4096 && min <= uint.MaxValue - 511)
            {
                fixed (int* histogram = counts)
                    if (!CountSmall32((uint*)line, n, unchecked((uint)origin), histogram)) return false;
                WriteCounts<T>(line, c, counts, origin);
                return true;
            }
            for (int i = 0; i < n; i++)
            {
                ulong bucket = unchecked(ulong.CreateTruncating(*(T*)(line + i * stride)) - origin);
                if (bucket >= (ulong)bins) return false;
                counts[(int)bucket]++;
            }
            WriteCounts<T>(line, c, counts, origin);
            return true;
        }

        [SkipLocalsInit]
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static bool CountSmall32(uint* p, int n, uint origin, int* counts)
        {
            // Separate counters avoid a loop-carried dependency on
            // repeating inputs. Probe before clearing the extra bins.
            if (((p[1] - origin) | (p[n - 1] - origin)) >= 512) return false;
            int* b1 = stackalloc int[3 * 512];
            new Span<int>(b1, 3 * 512).Clear();
            int* b2 = b1 + 512;
            int* b3 = b2 + 512;
            int i = 0;
            for (; i <= n - 4; i += 4)
            {
                uint a = p[i] - origin, b = p[i + 1] - origin;
                uint c = p[i + 2] - origin, d = p[i + 3] - origin;
                if ((a | b | c | d) >= 512) return false;
                counts[a]++;
                b1[b]++;
                b2[c]++;
                b3[d]++;
            }
            for (int j = 0; j < 512; j += Vector128<int>.Count)
                (Vector128.Load(counts + j) + Vector128.Load(b1 + j) +
                 Vector128.Load(b2 + j) + Vector128.Load(b3 + j)).Store(counts + j);
            for (; i < n; ++i)
            {
                uint k = p[i] - origin;
                if (k >= 512) return false;
                counts[(int)k]++;
            }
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

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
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

        // Count the fractional bits needed to encode this coordinate exactly.
        private static bool IncludeFraction(double x, int limit, ref int bits)
        {
            if (x == 0) return true;
            if (!double.IsFinite(x) || Math.Abs(x) > limit) return false;
            int zeros = Math.Min(52, BitOperations.TrailingZeroCount(BitConverter.DoubleToUInt64Bits(x)));
            bits = Math.Max(bits, 52 - Math.ILogB(x) - zeros);
            return bits <= 30;
        }

        // In [2^23, 2^24) successive float32 numbers differ by one.
        // Bias four scaled coordinates into that interval so the low byte
        // is the histogram index. Require an exact bitwise round trip,
        // including the sign of zero, before counting any of the lanes.
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static int CountSingleGrid(float* data, int n, float scale, int* counts)
        {
            var factor = Vector128.Create(scale);
            var origin = Vector128.Create(12582912f + 128f);
            var top = origin.AsUInt32() >> 8;
            int i = 0;
            for (; i <= n - 4; i += 4)
            {
                var values = Vector128.Load(data + i) * factor;
                var encoded = values + origin;
                var bits = encoded.AsUInt32();
                if ((bits >> 8) != top || (encoded - origin).AsUInt32() != values.AsUInt32())
                    return -1;
                counts[(byte)bits.GetElement(0)]++;
                counts[(byte)bits.GetElement(1)]++;
                counts[(byte)bits.GetElement(2)]++;
                counts[(byte)bits.GetElement(3)]++;
            }
            return i;
        }

        // Detect a compact grid of exactly representable binary fractions.
        // The sample only chooses a scale. A full range and exactness check
        // precedes any write, so a late miss can take the usual radix path.
        [SkipLocalsInit]
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static bool TryFixedPoint<T>(T* data, int n) where T : unmanaged, IFloatingPointIeee754<T>
        {
            int bits = 0;
            for (int i = 0; i < 16; ++i)
                if (!IncludeFraction(double.CreateTruncating(data[i]), 128, ref bits)) return false;
            T scale = T.CreateChecked(1 << bits);
            int* counts = stackalloc int[256];
            new Span<int>(counts, 256).Clear();
            int first = typeof(T) == typeof(float) && Vector128.IsHardwareAccelerated
                ? CountSingleGrid((float*)data, n, float.CreateChecked(scale), counts) : 0;
            if (first < 0) return false;
            for (int i = first; i < n; ++i)
            {
                T x = data[i] * scale;
                int k = int.CreateTruncating(x);
                if (unchecked((uint)(k + 128)) >= 256 || T.CreateTruncating(k) != x ||
                    (k == 0 && T.IsNegative(x))) return false;
                counts[k + 128]++;
            }

            int written = 0;
            for (int i = 0; i < 256; ++i)
            {
                int count = counts[i];
                if (count == 0) continue;
                new Span<T>(data + written, count).Fill(T.CreateTruncating(i - 128) / scale);
                written += count;
            }
            return true;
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

        // An ordinary double can be sorted directly. Buffer a strided
        // source while checking it, leaving all original bits intact for
        // the signed-zero and NaN paths if a later lane is exceptional.
        [SkipLocalsInit]
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static bool TryDoubleNetwork(byte* line, LineCtx* c)
        {
            int n = (int)c->n;
            long stride = c->inStride;
            if (stride == sizeof(double))
            {
                double* src = (double*)line;
                // Broad exponent ranges favor the two-digit prefix route.
                if (n >= 4096 && (Math.Abs(src[0]) > 65536 || Math.Abs(src[1]) > 65536 ||
                    Math.Abs(src[2]) > 65536 || Math.Abs(src[3]) > 65536)) return false;
                int i = 0;
                if (Vector256.IsHardwareAccelerated)
                {
                    var negativeZero = Vector256.Create(long.MinValue);
                    for (; i <= n - 4; i += 4)
                    {
                        var a = Vector256.Load(src + i);
                        if (!Vector256.EqualsAll(a, a) || Vector256.EqualsAny(a.AsInt64(), negativeZero))
                            return false;
                    }
                }
                for (; i < n; i++) if (ExceptionalDouble(src[i])) return false;
                if (n >= 896)
                {
                    PrepareKeys(line, c, sizeof(double));
                    VectorKeySort.Sort(src, (double*)c->k64, n);
                }
                else SortNetwork.SortDoubles(src, n);
                return true;
            }

            System.Diagnostics.Debug.Assert(n <= 1024);
            double* data = stackalloc double[n];
            for (int i = 0; i < n; i++)
            {
                double x = *(double*)(line + i * stride);
                if (ExceptionalDouble(x)) return false;
                data[i] = x;
            }
            SortNetwork.SortDoubles(data, n);
            for (int i = 0; i < n; i++) *(double*)(line + i * stride) = data[i];
            return true;
        }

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

        // Consecutive real ties need the imaginary comparison too. Reject
        // unordered components so the existing four-class sort handles NaNs.
        private static bool OrderedComplex(Complex* p, int n)
        {
            if (ExceptionalDouble(p[0].Real) || ExceptionalDouble(p[0].Imaginary)) return false;
            for (int i = 1; i < n; i++)
            {
                Complex a = p[i - 1], b = p[i];
                if (ExceptionalDouble(b.Real) || ExceptionalDouble(b.Imaginary) || a.Real > b.Real ||
                    (a.Real == b.Real && a.Imaginary > b.Imaginary)) return false;
            }
            return true;
        }

        // If both coordinates are exact multiples of one binary step, a
        // six-bit digit per coordinate preserves NumPy's lexicographic order.
        // Equal keys must be bit-identical, including the signs of both zeros.
        [SkipLocalsInit]
        private static bool TryComplexCounts(Complex* data, int n)
        {
            int bits = 0;
            for (int i = 0; i < 16; ++i)
                if (!IncludeFraction(data[i].Real, 32, ref bits) || !IncludeFraction(data[i].Imaginary, 32, ref bits))
                    return false;

            double scale = 1 << bits;
            int* counts = stackalloc int[64 * 64];
            new Span<int>(counts, 64 * 64).Clear();
            for (int i = 0; i < n; ++i)
            {
                double real = data[i].Real * scale, imag = data[i].Imaginary * scale;
                int x = (int)real, y = (int)imag;
                if (unchecked((uint)(x + 32)) >= 64 || unchecked((uint)(y + 32)) >= 64 ||
                    x != real || y != imag || (x == 0 && double.IsNegative(real)) ||
                    (y == 0 && double.IsNegative(imag))) return false;
                counts[(x + 32) * 64 + y + 32]++;
            }
            double step = 1 / scale;
            for (int k = 0; k < 64 * 64; k++)
            {
                int count = counts[k];
                if (count == 0) continue;
                var value = new Complex(((k >> 6) - 32) * step, ((k & 63) - 32) * step);
                new Span<Complex>(data, count).Fill(value);
                data += count;
            }
            return true;
        }

        private static void SortLineComplex(byte* line, LineCtx* c)
        {
            int n = (int)c->n;
            if (n >= 128 && c->inStride == sizeof(Complex) && OrderedComplex((Complex*)line, n)) return;
            if (n >= 8192 && c->inStride == sizeof(Complex) && TryComplexCounts((Complex*)line, n)) return;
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
