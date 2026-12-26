using System;
using NumSharp.Backends.Sorting;
using NumSharp.Backends.Unmanaged.Pooling;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        /// <summary>
        ///     The stable float64 argsort for a single line within the radix core's insertion limit.
        ///     Only the keys and output permutation are needed. The largest key is above +infinity,
        ///     so every NaN stays in input order at the end. The gather reads the original bits.
        /// </summary>
        private static unsafe void ArgSortShortUniqueDouble(double* src, long* order, int n)
        {
            ulong* keys = stackalloc ulong[n];
            for (int i = 0; i < n; i++)
            {
                double x = src[i];
                keys[i] = double.IsNaN(x) ? ulong.MaxValue : AxisSort.FArgKey64(x);
                order[i] = i;
            }
            RadixSort.ArgInsertionU64(keys, order, n);
        }

        // The histogram and key conversion can cost more than a comparison sort on short
        // inputs. The sorted inverse was the last crossover in the decimal cutoff sweep.
        private const int DecimalUniqueRadixMin = 4096;

        /// <summary>
        ///     With a common scale, decimal order is exactly the order of the signed coefficients.
        ///     Use the two halves of the private 16-byte-per-element copy as alternating 64-bit
        ///     radix columns. On failure the copy is untouched for the general decimal comparer.
        /// </summary>
        private static unsafe bool TrySortUniqueDecimal(decimal* values, long* order, int n)
        {
            // Check the entire line before overwriting any value. A wide coefficient or mixed
            // scales require the BCL comparison. Reject negative zero to retain its original sign.
            Span<int> bits = stackalloc int[4];
            byte scale = values[0].Scale;
            bool ordered = true;
            for (int i = 0; i < n; i++)
            {
                decimal.GetBits(values[i], bits);
                if (bits[2] != 0 || bits[1] < 0 || (bits[3] & int.MaxValue) != (scale << 16) ||
                    (bits[3] < 0 && (bits[0] | bits[1]) == 0))
                    return false;
                if (ordered && i > 0 && values[i] < values[i - 1]) ordered = false;
            }

            // A nondecreasing line already has its final values and stable permutation.
            if (order != null)
                for (int i = 0; i < n; i++) order[i] = i;
            if (ordered) return true;

            const ulong sign = 1UL << 63;
            ulong* keys = (ulong*)values;
            ulong* tmp = keys + n;
            // Forward compaction writes at most eight bytes for each sixteen already read.
            for (int i = 0; i < n; i++)
            {
                decimal.GetBits(values[i], bits);
                long magnitude = ((long)bits[1] << 32) | (uint)bits[0];
                keys[i] = (ulong)(bits[3] < 0 ? -magnitude : magnitude) ^ sign;
            }

            const long histBytes = 8 * 256 * sizeof(long);
            long indexBytes = (long)n * sizeof(long);
            long* hist = null;
            long* alternate = null;
            try
            {
                hist = (long*)SizeBucketedBufferPool.Take(histBytes);
                ulong* sorted;
                if (order == null)
                    sorted = RadixSort.SortU64(keys, tmp, n, hist);
                else
                {
                    alternate = (long*)SizeBucketedBufferPool.Take(indexBytes);
                    long* indices = RadixSort.ArgSortU64(keys, tmp, order, alternate, n, hist, out sorted);
                    if (indices != order) Buffer.MemoryCopy(indices, order, indexBytes, indexBytes);
                }

                // Skipped constant byte passes can leave the sorted keys in either half.
                // Expand away from the unread keys: backward from the low half, forward from the high.
                int step = sorted == keys ? -1 : 1;
                int pos = sorted == keys ? n - 1 : 0;
                for (int i = 0; i < n; i++, pos += step)
                {
                    long coefficient = (long)(sorted[pos] ^ sign);
                    long magnitude = Math.Abs(coefficient); // Int64.MinValue excluded above
                    values[pos] = new decimal((int)magnitude, (int)(magnitude >> 32), 0, coefficient < 0, scale);
                }
                return true;
            }
            finally
            {
                if (alternate != null) SizeBucketedBufferPool.Return((IntPtr)alternate, indexBytes);
                if (hist != null) SizeBucketedBufferPool.Return((IntPtr)hist, histBytes);
            }
        }

        /// <summary>
        ///     Sort a private C-order float32/64 copy for unique's values or counts. The output itself
        ///     holds the radix keys. Only the alternate column and histogram need pooled scratch.
        ///     Partition NaNs with x86-simd-sort's end swaps before touching their payloads. Preserve
        ///     unique's raw-key order (-0 before +0). The stable argsort path uses input order instead.
        /// </summary>
        private static unsafe void SortUniqueFloats(NDArray sorted)
        {
            int n = (int)sorted.size;
            if (n <= 1) return;

            bool wide = sorted.typecode == NPTypeCode.Double;
            long bytes = (long)n * (wide ? sizeof(double) : sizeof(float));
            long histBytes = (wide ? 8 : 4) * 256 * sizeof(long);
            void* tmp = null;
            long* hist = null;
            try
            {
                tmp = (void*)SizeBucketedBufferPool.Take(bytes);
                hist = (long*)SizeBucketedBufferPool.Take(histBytes);
                if (wide)
                {
                    double* values = (double*)sorted.Address;
                    ulong* keys = (ulong*)values;
                    // Before the first exceptional block every lane is an ordinary
                    // reversible key. The scalar suffix still owns all end swaps.
                    int start = (int)AxisSort.FloatKeys((long*)values, (long*)keys, n, 0x7ff0000000000000L);
                    for (int i = start; i < n;)
                    {
                        double v = values[i];
                        if (double.IsNaN(v))
                        {
                            values[i] = values[--n];
                            values[n] = v;
                        }
                        else keys[i++] = AxisSort.FKey64(v);
                    }
                    ulong* r = RadixSort.SortValues64(keys, (ulong*)tmp, n, hist);
                    int done = (int)AxisSort.FloatValues((long*)values, (long*)r, n);
                    for (int i = done; i < n; i++) values[i] = AxisSort.FVal64(r[i]);
                }
                else
                {
                    float* values = (float*)sorted.Address;
                    uint* keys = (uint*)values;
                    // Before the first exceptional block every lane is an ordinary
                    // reversible key. The scalar suffix still owns all end swaps.
                    int start = (int)AxisSort.FloatKeys((int*)values, (int*)keys, n, 0x7f800000);
                    for (int i = start; i < n;)
                    {
                        float v = values[i];
                        if (float.IsNaN(v))
                        {
                            values[i] = values[--n];
                            values[n] = v;
                        }
                        else keys[i++] = AxisSort.FKey32(v);
                    }
                    uint* r = RadixSort.SortU32(keys, (uint*)tmp, n, 4, hist);
                    int done = (int)AxisSort.FloatValues((int*)values, (int*)r, n);
                    for (int i = done; i < n; i++) values[i] = AxisSort.FVal32(r[i]);
                }
            }
            finally
            {
                if (hist != null) SizeBucketedBufferPool.Return((IntPtr)hist, histBytes);
                if (tmp != null) SizeBucketedBufferPool.Return((IntPtr)tmp, bytes);
            }
        }
    }
}
