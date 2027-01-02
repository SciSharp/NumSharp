using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using NumSharp.Backends.Unmanaged.Pooling;

namespace NumSharp.Backends.Sorting
{
    internal static unsafe partial class AxisSort
    {
        // A global scatter for every byte repeatedly streams both arrays
        // through memory. Scatter the sign, exponent and five fraction bits
        // directly into the result, then reuse scratch for one bucket at a time.
        private const int LargeFloatMin = 1 << 22;
        // Below the large fresh-copy threshold the line sorter can
        // stage medium-length runs in the already rented key column.
        private const int BucketLineMin = 1 << 19;

        [NDScoped]
        private static NDArray SortLargeFloat<T>(NDArray a, NPY_SORTKIND kind)
            where T : unmanaged, IFloatingPointIeee754<T>
        {
            int n = (int)a.size;
            T* source = (T*)a.Address + a.Shape.offset;
            var output = a.TensorEngine.NewArray(a.typecode, Shape.Vector(n), false);
            try
            {
                if (!TryFloatBuckets(source, (T*)output.Address, (T*)output.Address, n))
                {
                    long bytes = (long)n * sizeof(T);
                    Buffer.MemoryCopy(source, output.Address, bytes, bytes);
                    SortInPlace(output, 0, kind);
                }
                return output;
            }
            finally
            {
                GC.KeepAlive(a);
            }
        }

        // A fresh sort can group values in the output itself. In place,
        // group them in the existing key column first. The last scatter
        // then writes directly to the original line, including its offset.
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static bool TryFloatBuckets<T>(T* source, T* stage, T* dest, int n)
            where T : unmanaged, IFloatingPointIeee754<T>
        {
            // Leave ordered runs and compact fixed-point inputs to the
            // existing linear scan and counting paths.
            bool up = false, down = false;
            double largestSample = 0;
            int bits = 0;
            bool compact = true;
            for (int i = 0; i < 16; i++)
            {
                if (i > 0)
                {
                    up |= source[i] > source[i - 1];
                    down |= source[i] < source[i - 1];
                }
                if (compact)
                {
                    double x = double.CreateTruncating(source[i]);
                    largestSample = Math.Max(largestSample, Math.Abs(x));
                    compact = IncludeFraction(x, 128, ref bits);
                }
            }
            if (!up || !down || (compact && largestSample * (1 << bits) <= 128)) return false;

            int bins = sizeof(T) == 4 ? 1 << 14 : 1 << 17;
            int bytes = bins * sizeof(int);
            int* ends = (int*)SizeBucketedBufferPool.Take(bytes);
            try
            {
                new Span<int>(ends, bins).Clear();
                for (int i = 0; i < n; ++i) ends[FloatBucket(source + i)]++;

                // Exclude all-ones exponents and the bucket containing -0.
                // The general sort preserves stable zero order and NaN payloads.
                for (int i = 0; i < 32; ++i)
                    if (ends[bins / 2 - 1 - i] != 0 || ends[bins - 1 - i] != 0) return false;
                if (ends[bins / 2] != 0) return false;

                int sum = 0, largest = 0, used = 0;
                for (int i = 0; i < bins; ++i)
                {
                    int bucket = BucketInOrder(i, bins);
                    int count = ends[bucket];
                    if (count > 0) used++;
                    largest = Math.Max(count, largest);
                    ends[bucket] = sum;
                    sum += count;
                }
                // Concentrated inputs and sparse, broad exponents favor the
                // existing counting and full-column radix paths respectively.
                if (largest > n / 4 || used > 2048) return false;
                for (int i = 0; i < n; ++i)
                    stage[ends[FloatBucket(source + i)]++] = source[i];
                if (sizeof(T) == 4 && stage != dest && System.Runtime.Intrinsics.X86.Avx2.IsSupported)
                {
                    // Each run now has a single sign. Finite positive
                    // bits increase with value and negative bits decrease.
                    int first = 0;
                    for (int j = 0; j < bins; ++j)
                    {
                        int end = ends[BucketInOrder(j, bins)];
                        if (end == first) continue;
                        uint* target = (uint*)dest + first;
                        VectorKeySort.SortTo((uint*)stage + first, target, end - first);
                        if (j < bins / 2) new Span<uint>(target, end - first).Reverse();
                        first = end;
                    }
                    return true;
                }

                long scratchBytes = (long)largest * sizeof(T);
                T* tmp = (T*)SizeBucketedBufferPool.Take(scratchBytes);
                try
                {
                    SortFloatBuckets(stage, dest, tmp, ends, bins);
                    return true;
                }
                finally
                {
                    SizeBucketedBufferPool.Return((IntPtr)tmp, scratchBytes);
                }
            }
            finally
            {
                SizeBucketedBufferPool.Return((IntPtr)ends, bytes);
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static int FloatBucket<T>(T* p) where T : unmanaged =>
            (int)(TopWord(p) >> (sizeof(T) == 4 ? 18 : 15));

        // Keep raw bits in the hot scatter. Visit negative buckets in
        // descending bit order, followed by nonnegative ones in ascending order.
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static int BucketInOrder(int i, int bins) => i < bins / 2 ? bins - 1 - i : i - bins / 2;

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static int Fraction<T>(T* p) where T : unmanaged =>
            sizeof(T) == 4 ? (int)*(uint*)p : (int)(*(ulong*)p >> 29);

        // Two stable nine-bit passes cover the remaining float32 bits.
        // For doubles, keep all 64 bits and finish ties on the original value.
        // Negative buckets have the opposite fraction order.
        [SkipLocalsInit]
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static void SortFloatBuckets<T>(T* stage, T* dest, T* tmp, int* ends, int bins)
            where T : unmanaged, IFloatingPointIeee754<T>
        {
            int* low = stackalloc int[1024];
            int* high = low + 512;
            int next = 0;
            for (int j = 0; j < bins; j++)
            {
                int start = next;
                next = ends[BucketInOrder(j, bins)];
                int length = next - start;
                if (length == 0) continue;
                T* input = stage + start;
                T* p = dest + start;
                if (length < 128)
                {
                    if (input != p)
                        new ReadOnlySpan<T>(input, length).CopyTo(new Span<T>(p, length));
                    if (length > 1) new Span<T>(p, length).Sort();
                    continue;
                }
                new Span<int>(low, 1024).Clear();
                for (int i = 0; i < length; i++)
                {
                    int bits = Fraction(input + i);
                    low[bits & 511]++;
                    high[(bits >> 9) & 511]++;
                }
                int l = 0, h = 0;
                for (int i = 0; i < 512; i++)
                {
                    int a = low[i], b = high[i];
                    low[i] = l;
                    high[i] = h;
                    l += a;
                    h += b;
                }
                for (int i = 0; i < length; i++)
                    tmp[low[Fraction(input + i) & 511]++] = input[i];
                if (j < bins / 2)
                {
                    T* last = p + length - 1;
                    for (int i = 0; i < length; i++)
                        last[-high[(Fraction(tmp + i) >> 9) & 511]++] = tmp[i];
                }
                else
                {
                    for (int i = 0; i < length; i++)
                        p[high[(Fraction(tmp + i) >> 9) & 511]++] = tmp[i];
                }
                if (sizeof(T) == 8 && !TryFinishPrefix(p, length))
                    new Span<T>(p, length).Sort();
            }
        }
    }
}
