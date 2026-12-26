using System;
using System.Numerics;
using System.Runtime.CompilerServices;

namespace NumSharp.Backends.Sorting;

internal static unsafe partial class AxisSort
{
    // Numeric argsort is stable. Capture the offsets while counting, then
    // scatter the original indices in encounter order. If an offset does not
    // fit the histogram, no output has been written and radix can start over.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static bool TryCountingArg<T>(byte* src, byte* dst, LineCtx* c)
        where T : unmanaged, IBinaryInteger<T>, IMinMaxValue<T>
    {
        if (c->n < 256 || c->n > int.MaxValue) return false;
        int n = (int)c->n;
        ulong bias = ulong.CreateTruncating(T.MinValue);
        ulong first = unchecked(ulong.CreateTruncating(*(T*)src) - bias);
        ulong low = sizeof(T) == 1 || first < 256 ? 0 : System.Math.Min(first - 256, ulong.MaxValue - 511);
        ulong origin = unchecked(low + bias);
        Span<int> counts = stackalloc int[sizeof(T) == 1 ? 256 : 512];
        counts.Clear();
        // One 16-bit offset per key fits either radix workspace.
        ushort* offsets = sizeof(T) == 8 ? (ushort*)c->k64 : (ushort*)c->k32;
        long step = c->inStride;
        if (sizeof(T) > 1 && unchecked(ulong.CreateTruncating(*(T*)(src + (n - 1) * step)) - origin) >= 512)
            return false;
        for (int i = 0; i < n; i++)
        {
            ulong k = unchecked(ulong.CreateTruncating(*(T*)(src + i * step)) - origin);
            if (k >= (ulong)counts.Length) return false;
            offsets[i] = (ushort)k;
            counts[(int)k]++;
        }
        int start = 0;
        for (int i = 0; i < counts.Length; i++)
        {
            int length = counts[i];
            counts[i] = start;
            start += length;
        }

        long stride = c->outStride;
        if (stride == sizeof(long))
            for (int i = 0; i < n; i++) ((long*)dst)[counts[offsets[i]]++] = i;
        else
            for (int i = 0; i < n; i++) *(long*)(dst + counts[offsets[i]]++ * stride) = i;
        return true;
    }

    // A float key and its original position fit in one 64-bit word.
    // For doubles keep the full key in the first scratch column, fetching
    // it only for groups whose high words match. Both zeros share a key
    // and NaNs are ordered stably after infinity.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static bool TryPackedOrder<T>(byte* src, byte* dst, LineCtx* c) where T : unmanaged
    {
        if (c->n < 512 || c->n > int.MaxValue) return false;
        int n = (int)c->n;
        long step = c->inStride;
        bool wide = sizeof(T) == sizeof(double);
        if (wide)
        {
            // Prefer ordinary radix when most values share their top bits.
            ulong a = *(ulong*)src >> 32;
            ulong b = *(ulong*)(src + step) >> 32;
            ulong d = *(ulong*)(src + 2 * step) >> 32;
            if (a == b || a == d || b == d) return false;
            // The conventional path separates NaNs before radix sorting.
            // It avoids long high-word runs on inputs rich in special values.
            for (int j = 0; j < 12; j++)
                if (!double.IsFinite(*(double*)(src + j * step))) return false;
        }

        ulong* packed = (ulong*)c->idx;
        for (int i = 0; i < n; i++)
        {
            ulong key;
            if (wide)
            {
                double x = *(double*)(src + i * step);
                key = double.IsNaN(x) ? ulong.MaxValue : FArgKey64(x);
                c->k64[i] = key;
                key &= 0xffffffff00000000UL;
            }
            else
            {
                float x = *(float*)(src + i * step);
                key = (ulong)(float.IsNaN(x) ? uint.MaxValue : FArgKey32(x)) << 32;
            }
            packed[i] = key | (uint)i;
        }

        var sorted = RadixSort.HighWords(packed, (ulong*)c->it, n, c->count);
        if (wide && !ResolveTiedPrefixes(sorted, c->k64, n)) return false;
        long stride = c->outStride;
        for (int i = 0; i < n; i++)
            *(long*)(dst + i * stride) = (uint)sorted[i];
        return true;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static bool ResolveTiedPrefixes(ulong* sorted, ulong* full, int n)
    {
        for (int i = 1; i < n;)
        {
            ulong prefix = sorted[i - 1] >> 32;
            if (prefix != sorted[i] >> 32)
            {
                i++;
                continue;
            }
            int begin = i - 1;
            // A prefix containing only equal keys is already stable.
            // Bound insertion work for other ties, including clusters
            // with many distinct low words and a common exponent.
            ulong first = full[(uint)sorted[begin]];
            while (i < n && prefix == sorted[i] >> 32 && first == full[(uint)sorted[i]]) i++;
            while (i < n && prefix == sorted[i] >> 32)
            {
                if (i - begin >= 24) return false;
                ulong v = sorted[i];
                ulong key = full[(uint)v];
                int j = i;
                while (j > begin && full[(uint)sorted[j - 1]] > key)
                {
                    sorted[j] = sorted[j - 1];
                    j--;
                }
                sorted[j] = v;
                i++;
            }
        }
        return true;
    }
}
