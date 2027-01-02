using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace NumSharp.Backends.Sorting
{
    // Value keys only. Partition whole vectors and let a bitonic network
    // finish the leaves, as in NumPy's x86-simd-sort dispatch.
    internal static unsafe class VectorKeySort
    {
        private static readonly Vector256<int>[] s_words = Permutations(1);
        private static readonly Vector256<int>[] s_pairs = Permutations(2);

        // An AVX2 shuffle places low lanes before high lanes. Preserve the
        // two words of each double as a pair. Equal keys are bit-identical.
        private static Vector256<int>[] Permutations(int words)
        {
            int lanes = 8 / words;
            var result = new Vector256<int>[1 << lanes];
            int* indices = stackalloc int[8];
            for (int mask = 0; mask < result.Length; ++mask)
            {
                int lower = 0, upper = lanes - 1;
                for (int i = 0; i < lanes; ++i)
                {
                    int dest = (mask & (1 << i)) != 0 ? lower++ : upper--;
                    for (int k = 0; k < words; k++)
                        indices[dest * words + k] = i * words + k;
                }
                result[mask] = Vector256.Load(indices);
            }
            return result;
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        internal static void Sort<T>(T* keys, T* tmp, int n) where T : unmanaged, IEquatable<T>
        {
            System.Diagnostics.Debug.Assert(Avx2.IsSupported &&
                (typeof(T) == typeof(uint) || typeof(T) == typeof(int) || typeof(T) == typeof(double)));
            fixed (Vector256<int>* order = sizeof(T) == 4 ? s_words : s_pairs)
                Split(keys, tmp, n, 2 * BitOperations.Log2((uint)n), order, false);
        }

        // The input is an expendable run in the staging column. Start
        // the alternating split with the result on the other side.
        internal static void SortTo(uint* source, uint* target, int n)
        {
            if (n <= 128)
            {
                SortNetwork.SortLeaf(source, target, n);
                return;
            }
            fixed (Vector256<int>* order = s_words)
                Split(source, target, n, 2 * BitOperations.Log2((uint)n), order, true);
        }

        // Median of three medians from the beginning, middle and end.
        // Only the first three lanes participate in the final median.
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector256<T> Pivot<T>(T* src, int n) where T : unmanaged, IEquatable<T>
        {
            if (typeof(T) == typeof(float))
            {
                float* p = (float*)src;
                var x = Sse.LoadVector128(p);
                var y = Sse.LoadVector128(p + (n >> 1));
                var z = Sse.LoadVector128(p + n - 4);
                var a = Sse.Max(Sse.Min(x, y), Sse.Min(Sse.Max(x, y), z));
                var b = Sse.Shuffle(a, a, 0x55);
                var c = Sse.Shuffle(a, a, 0xaa);
                var m = Sse.Max(Sse.Min(a, b), Sse.Min(Sse.Max(a, b), c));
                return Avx2.BroadcastScalarToVector256(m).As<float, T>();
            }
            if (typeof(T) == typeof(double))
            {
                double* p = (double*)src;
                var x = Avx.LoadVector256(p);
                var y = Avx.LoadVector256(p + (n >> 1));
                var z = Avx.LoadVector256(p + n - 4);
                var a = Avx.Max(Avx.Min(x, y), Avx.Min(Avx.Max(x, y), z));
                var b = Avx2.Permute4x64(a, 0x55);
                var c = Avx2.Permute4x64(a, 0xaa);
                var m = Avx.Max(Avx.Min(a, b), Avx.Min(Avx.Max(a, b), c));
                return Avx2.Permute4x64(m, 0).As<double, T>();
            }
            else
            {
                var x = Vector128.Load(src);
                var y = Vector128.Load(src + (n >> 1));
                var z = Vector128.Load(src + n - 4);
                var a = Vector128.Max(Vector128.Min(x, y), Vector128.Min(Vector128.Max(x, y), z));
                var b = Sse2.Shuffle(a.AsUInt32(), 0x55).As<uint, T>();
                var c = Sse2.Shuffle(a.AsUInt32(), 0xaa).As<uint, T>();
                var m = Vector128.Max(Vector128.Min(a, b), Vector128.Min(Vector128.Max(a, b), c));
                return Avx2.BroadcastScalarToVector256(m.AsUInt32()).As<uint, T>();
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static int Mask<T>(Vector256<T> v, Vector256<T> cut) where T : unmanaged, IEquatable<T> =>
            typeof(T) == typeof(double)
                ? Avx.MoveMask(Avx.CompareLessThanOrEqual(v.AsDouble(), cut.AsDouble()))
                : typeof(T) == typeof(int)
                    ? Avx.MoveMask(Avx2.CompareGreaterThan(v.AsInt32(), cut.AsInt32()).AsSingle()) ^ 255
                    : Avx.MoveMask(Avx2.CompareEqual(Avx2.Min(v.AsUInt32(), cut.AsUInt32()), v.AsUInt32()).AsSingle());

        // Give dispersed 32-bit keys one scatter before the network. A
        // load of about 104 leaves room for variation around the 128-key
        // leaf size. One extra cache line per block also spreads the write
        // streams across L1 sets. A clustered input can abandon this pass
        // at any point because only scratch has been touched.
        private const int BlockKeys = 128 + 16;

        private static int Blocks(int n) => n is >= 4096 and <= 32768 ? (n + 103) / 104 : 0;

        internal static long CopyScratchBytes(int n)
        {
            int blocks = Blocks(n);
            return (blocks == 0 ? n : (blocks + 1L) * BlockKeys) * sizeof(uint);
        }

        [SkipLocalsInit]
        private static bool TryBlocks<T>(T* source, T* result, T* scratch, int n, int blocks)
            where T : unmanaged, IEquatable<T>
        {
            int* next = stackalloc int[blocks];
            for (int i = 0; i < blocks; i++) next[i] = i * BlockKeys;
            uint sign = typeof(T) == typeof(int) ? 0x80000000u : 0;
            for (int i = 0; i < n; i++)
            {
                uint key = ((uint*)source)[i] ^ sign;
                uint block = (uint)(((ulong)key * (uint)blocks) >> 32);
                int slot = next[block]++;
                if (slot >= (block + 1) * BlockKeys) return false;
                scratch[slot] = source[i];
            }

            // The last block of scratch is reserved for a single partition
            // when a bucket is just larger than the network.
            T* tmp = scratch + blocks * BlockKeys;
            for (int i = 0; i < blocks; i++)
            {
                int length = next[i] - i * BlockKeys;
                if (length == 0) continue;
                T* p = scratch + i * BlockKeys;
                if (length > 128) PartitionCopy(p, result, tmp, length);
                else if (typeof(T) == typeof(int)) SortNetwork.SortLeaf((int*)p, (int*)result, length);
                else SortNetwork.SortLeaf((uint*)p, (uint*)result, length);
                result += length;
            }
            return true;
        }

        // The initial partition can read a separate, immutable input. Every
        // subsequent exchange stays in the output or its scratch column.
        internal static void SortCopy<T>(T* source, T* result, T* scratch, int n)
            where T : unmanaged, IEquatable<T>
        {
            int blocks = Blocks(n);
            if (blocks > 0 && TryBlocks(source, result, scratch, n, blocks)) return;
            PartitionCopy(source, result, scratch, n);
        }

        private static void PartitionCopy<T>(T* source, T* result, T* scratch, int n)
            where T : unmanaged, IEquatable<T>
        {
            int depth = 2 * BitOperations.Log2((uint)n);
            fixed (Vector256<int>* order = s_words)
            {
                int lo = Partition(source, result, n, order);
                Split(result, scratch, lo, depth, order, false);
                if (lo < n) Split(result + lo, scratch + lo, n - lo, depth, order, false);
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static int Partition<T>(T* src, T* dst, int n, Vector256<int>* order)
            where T : unmanaged, IEquatable<T>
        {
            int lanes = Vector256<T>.Count;
            var cut = Pivot(src, n);
            // The high lanes are reversed. Masking the unused lanes off
            // puts them in the middle, outside both committed ends.
            nint left = 0;
            int remainder = n & (lanes - 1);
            if (remainder != 0)
            {
                var v = Vector256.Load(src);
                int mask = Mask(v, cut) & ((1 << remainder) - 1);
                var shuffled = Avx2.PermuteVar8x32(v.AsInt32(), order[mask]).As<int, T>();
                shuffled.Store(dst);
                shuffled.Store(dst + n - lanes);
                left = BitOperations.PopCount((uint)mask);
            }

            // The free interval now contains a whole number of vectors.
            // Each store commits only its end of the vector. The last
            // two stores coincide and fill the entire remaining interval.
            T* end = src + n;
            T* top = dst + n - remainder - lanes;
            for (T* p = src + remainder; p < end; p += lanes, top -= lanes)
            {
                var v = Vector256.Load(p);
                int mask = Mask(v, cut);
                var shuffled = Avx2.PermuteVar8x32(v.AsInt32(), order[(nuint)(uint)mask]).As<int, T>();
                shuffled.Store(dst + left);
                shuffled.Store(top + left);
                left += BitOperations.PopCount((uint)mask);
            }
            return (int)left;
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static void Split<T>(T* src, T* dst, int n, int depth, Vector256<int>* order, bool copy)
            where T : unmanaged, IEquatable<T>
        {
            int lanes = Vector256<T>.Count;
            if (n <= 16 * lanes)
            {
                T* target = copy ? dst : src;
                if (typeof(T) == typeof(double)) SortNetwork.SortLeaf((double*)src, (double*)target, n);
                else if (typeof(T) == typeof(int)) SortNetwork.SortLeaf((int*)src, (int*)target, n);
                else SortNetwork.SortLeaf((uint*)src, (uint*)target, n);
                return;
            }
            if (depth == 0)
            {
                new Span<T>(src, n).Sort();
                if (copy) new ReadOnlySpan<T>(src, n).CopyTo(new Span<T>(dst, n));
                return;
            }

            int lo = Partition(src, dst, n, order);
            if (lo == n)
            {
                if (new ReadOnlySpan<T>(src, n).IndexOfAnyExcept(src[0]) >= 0)
                    new Span<T>(src, n).Sort();
                if (copy) new ReadOnlySpan<T>(src, n).CopyTo(new Span<T>(dst, n));
                return;
            }
            Split(dst, src, lo, depth - 1, order, !copy);
            Split(dst + lo, src + lo, n - lo, depth - 1, order, !copy);
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        internal static bool TrySingle(float* values, uint* keys, int n)
        {
            // Fuse key generation with the first partition. Only touch
            // the scratch column until the full input has qualified.
            var cut = Pivot(values, n);
            var sign = Vector256.Create(int.MinValue);
            var infinity = Vector256.Create(0x7F800000);
            int remainder = n & 7;
            nint left = 0;
            uint* top = keys + n - remainder - 8;
            fixed (Vector256<int>* order = s_words)
            {
                for (int i = 0; i < remainder; i++)
                {
                    int bits = BitConverter.SingleToInt32Bits(values[i]);
                    if ((bits & int.MaxValue) > 0x7F800000 || bits == int.MinValue) return false;
                    uint k = AxisSort.FKey32(values[i]);
                    if (values[i] <= cut.GetElement(0)) keys[left++] = k;
                    else keys[n - i - 1 + left] = k;
                }
                float* end = values + n;
                for (float* p = values + remainder; p < end; p += 8, top -= 8)
                {
                    var v = Avx.LoadVector256(p);
                    var b = v.AsInt32();
                    if (Vector256.GreaterThanAny(b & ~sign, infinity) || Vector256.EqualsAny(b, sign)) return false;
                    int mask = Avx.MoveMask(Avx.CompareLessThanOrEqual(v, cut));
                    var flipped = b ^ (sign | Avx2.ShiftRightArithmetic(b, 31));
                    var shuffled = Avx2.PermuteVar8x32(flipped, order[(uint)mask]).AsUInt32();
                    shuffled.Store(keys + left);
                    shuffled.Store(top + left);
                    left += BitOperations.PopCount((uint)mask);
                }
                int lo = (int)left;
                int depth = 2 * BitOperations.Log2((uint)n);
                uint* dst = (uint*)values;
                Split(keys, dst, lo, depth, order, false);
                if (lo != n) Split(keys + lo, dst + lo, n - lo, depth, order, false);
            }
            return true;
        }
    }
}
