using System;
using NumSharp.Backends.Sorting;
using NumSharp.Backends.Unmanaged.Pooling;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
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
                    for (int i = 0; i < n;)
                    {
                        double v = values[i];
                        if (double.IsNaN(v))
                        {
                            values[i] = values[--n];
                            values[n] = v;
                        }
                        else keys[i++] = AxisSort.FKey64(v);
                    }
                    ulong* r = RadixSort.SortU64(keys, (ulong*)tmp, n, hist);
                    for (int i = 0; i < n; i++) values[i] = AxisSort.FVal64(r[i]);
                }
                else
                {
                    float* values = (float*)sorted.Address;
                    uint* keys = (uint*)values;
                    for (int i = 0; i < n;)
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
                    for (int i = 0; i < n; i++) values[i] = AxisSort.FVal32(r[i]);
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
