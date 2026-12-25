using System;
using System.Runtime.CompilerServices;

namespace NumSharp.Backends.Sorting
{
    internal static unsafe partial class AxisSort
    {
        // Two 9-bit digits cover most of the order on dispersed keys.
        // After the two stable scatters only keys with the same prefix can
        // be inverted. Bound the insertion work to one move per element
        // on average. A miss leaves a permutation of every original key,
        // so full radix sort can finish without consulting the input.
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        internal static bool TryWidePrefix<T>(T* keys, T* tmp, int n, int* counts)
            where T : unmanaged, System.Numerics.IBinaryInteger<T>
        {
            // Clustered exponents should bypass the extra histogram.
            // Rejecting a promising prefix here affects only performance.
            ulong sample = 0;
            for (int i = 0; i < 16; ++i)
                sample |= 1UL << (int)(TopWord(keys + i) >> 23);
            if (System.Numerics.BitOperations.PopCount(sample) < 10) return false;

            int* upper = counts + 512;
            new Span<int>(counts, 1024).Clear();
            for (int i = 0; i < n; i++)
            {
                uint word = TopWord(keys + i);
                counts[(word >> 14) & 511]++;
                upper[word >> 23]++;
            }
            int lo = 0, hi = 0;
            for (int j = 0; j < 512; ++j)
            {
                int a = counts[j], b = upper[j];
                if (b > (n >> 4)) return false;
                counts[j] = lo;
                upper[j] = hi;
                lo += a;
                hi += b;
            }
            for (int i = 0; i < n; i++)
                tmp[counts[(TopWord(keys + i) >> 14) & 511]++] = keys[i];
            for (int i = 0; i < n; i++)
                keys[upper[TopWord(tmp + i) >> 23]++] = tmp[i];

            return TryFinishPrefix(keys, n);
        }

        // Shift only actual inversions. When keys share a leading word
        // every move stays within that run, even on a budget miss.
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        internal static bool TryFinishPrefix<T>(T* keys, int n)
            where T : unmanaged, System.Numerics.IBinaryInteger<T>
        {
            int budget = n;
            for (int i = 1; i < n; i++)
            {
                T v = keys[i];
                if (v >= keys[i - 1]) continue;
                int j = i;
                do
                {
                    keys[j] = keys[j - 1];
                    j--;
                } while (j > 0 && v < keys[j - 1]);
                keys[j] = v;
                budget -= i - j;
                if (budget < 0) return false;
            }
            return true;
        }

        // As in RadixSort.TryThreePass, compress the two ordered exponent bands
        // into one digit. Shorter lines need only a 16-bit prefix to separate
        // most neighbours. Always carry the full key and resolve every tie.
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static bool TryTwoPass<T>(T* keys, T* tmp, int n, int* counts) where T : unmanaged
        {
            // Keep the sign, five exponent bits and ten significand bits.
            // In the transformed keys the two sign halves run in opposite
            // exponent directions. Centre both windows on the exponent bias.
            int shift = sizeof(T) == 4 ? 21 : 18;
            uint mask = (1u << (31 - shift)) - 1;
            uint start = (mask + 1) / 2 - 64;
            int* upper = counts + 256;
            new Span<int>(counts, 512).Clear();
            for (int i = 0; i < n; i++)
            {
                uint word = TopWord(keys + i);
                uint digit = unchecked(((word >> shift) & mask) - start);
                if (digit >= 128) return false; // No keys touched on a range miss.
                counts[(byte)(word >> (shift - 8))]++;
                upper[digit + ((word >> 24) & 128)]++;
            }

            Starts(counts);
            Starts(upper);
            for (int i = 0; i < n; i++)
                tmp[counts[(byte)(TopWord(keys + i) >> (shift - 8))]++] = keys[i];
            for (int i = 0; i < n; i++)
            {
                uint word = TopWord(tmp + i);
                uint digit = ((word >> shift) & mask) - start;
                keys[upper[digit + ((word >> 24) & 128)]++] = tmp[i];
            }

            // All discarded bits are less significant than the prefix.
            // Only runs of equal prefixes can be out of order.
            for (int i = 1; i < n; i++)
            {
                uint prefix = TopWord(keys + i - 1) >> (shift - 8);
                if (TopWord(keys + i) >> (shift - 8) != prefix) continue;
                int first = i - 1;
                while (++i < n && TopWord(keys + i) >> (shift - 8) == prefix) { }
                int length = i - first;
                if (length == 2)
                {
                    if (sizeof(T) == 4 ? ((uint*)keys)[first] > ((uint*)keys)[first + 1]
                                       : ((ulong*)keys)[first] > ((ulong*)keys)[first + 1])
                        (keys[first], keys[first + 1]) = (keys[first + 1], keys[first]);
                    continue;
                }

                T* result = sizeof(T) == 4
                    ? (T*)RadixSort.SortU32((uint*)(keys + first), (uint*)(tmp + first), length, 4, (long*)counts)
                    : (T*)RadixSort.SortU64((ulong*)(keys + first), (ulong*)(tmp + first), length, (long*)counts);
                if (result != keys + first)
                    Buffer.MemoryCopy(result, keys + first, length * sizeof(T), length * sizeof(T));
            }
            return true;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static uint TopWord<T>(T* p) where T : unmanaged =>
            sizeof(T) == 4 ? *(uint*)p : (uint)(*(ulong*)p >> 32);

        private static void Starts(int* counts)
        {
            int sum = 0;
            for (int i = 0; i < 256; i++)
            {
                int c = counts[i];
                counts[i] = sum;
                sum += c;
            }
        }
    }
}
