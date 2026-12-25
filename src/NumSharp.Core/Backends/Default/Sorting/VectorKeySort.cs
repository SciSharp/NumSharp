using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace NumSharp.Backends.Sorting
{
    // Value keys only. In the manner of NumPy's x86-simd-sort dispatch,
    // partition whole vectors and let a bitonic network finish small runs.
    internal static unsafe class VectorKeySort
    {
        private static readonly Vector256<int>[] s_order = Permutations();

        // One AVX2 shuffle places all the low lanes before all the high
        // lanes. Stability is immaterial here: equal keys are bit-identical.
        private static Vector256<int>[] Permutations()
        {
            var result = new Vector256<int>[256];
            int* indices = stackalloc int[8];
            for (int mask = 0; mask < 256; ++mask)
            {
                int lower = 0, upper = 7;
                for (int i = 0; i < 8; ++i)
                    indices[(mask & (1 << i)) != 0 ? lower++ : upper--] = i;
                result[mask] = Vector256.Load(indices);
            }
            return result;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static uint Median(uint a, uint b, uint c)
            => Math.Max(Math.Min(a, b), Math.Min(Math.Max(a, b), c));

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        internal static void Sort(uint* keys, uint* tmp, int n)
        {
            fixed (Vector256<int>* order = s_order)
                Split(keys, tmp, n, 2 * BitOperations.Log2((uint)n), order, false);
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static void Split(uint* src, uint* dst, int n, int depth, Vector256<int>* order, bool copy)
        {
            if (n <= 128 || depth == 0)
            {
                if (n >= 8 && n <= 128) SortNetwork.Sort(src, n);
                else if (n > 1) new Span<uint>(src, n).Sort();
                if (copy) new ReadOnlySpan<uint>(src, n).CopyTo(new Span<uint>(dst, n));
                return;
            }

            int q = n >> 3;
            uint pivot = Median(Median(src[0], src[q], src[2 * q]),
                Median(src[3 * q], src[4 * q], src[5 * q]), Median(src[6 * q], src[7 * q], src[n - 1]));
            var cut = Vector256.Create(pivot);
            int lo = 0, hi = n, i = 0;
            // Peel the partial vector first. The last full stores must
            // either be disjoint or have exactly the same start address.
            for (; i < (n & 7); i++)
            {
                uint x = src[i];
                dst[x <= pivot ? lo++ : --hi] = x;
            }
            for (; i <= n - 8; i += 8)
            {
                // lo and hi delimit the unused interval in the other
                // column. Each store commits only its end of the vector.
                // The uncommitted lanes are overwritten before recursion.
                var v = Avx.LoadVector256(src + i);
                int mask = Avx.MoveMask(Avx2.CompareEqual(Avx2.Min(v, cut), v).AsSingle());
                var shuffled = Avx2.PermuteVar8x32(v, order[mask].AsUInt32());
                Avx.Store(dst + lo, shuffled);
                Avx.Store(dst + hi - 8, shuffled);
                int count = BitOperations.PopCount((uint)mask);
                lo += count;
                hi -= 8 - count;
            }
            if (lo == n)
            {
                new Span<uint>(src, n).Sort();
                if (copy) new ReadOnlySpan<uint>(src, n).CopyTo(new Span<uint>(dst, n));
                return;
            }
            Split(dst, src, lo, depth - 1, order, !copy);
            Split(dst + lo, src + lo, n - lo, depth - 1, order, !copy);
        }
    }
}
