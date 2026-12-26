using System;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

// =============================================================================
// SortedSearch.cs — np.searchsorted over float32, float64, int32 and int64, many keys at a time
// =============================================================================
//
// NumPy 2.5 bisects for all keys together (numpy/_core/src/npysort/binsearch.cpp, gh-30517): every key has the same interval length, halved once a
// pass, and its own base. DirectILKernelGenerator.Search.cs is that algorithm statement for statement, one key after another, eight cycles a key
// and pass; and a pass goes over all the keys, so a million of them are read from memory once per halving.
//
// Nothing passes from one key to another. So here a block of keys that stays in the first-level cache goes through all its passes, and in a pass
// eight keys of 4 bytes (four of 8) are compared at once. Each key meets the same pivots in the same order as in NumPy's loop, which is what
// decides the answer when the haystack is not sorted.
// =============================================================================

namespace NumSharp.Backends.Kernels
{
    /// <summary>The bisection of <c>np.searchsorted</c> in vectors: same pivots, same comparisons, same answers as the emitted kernel, also for NaNs and
    ///     for a haystack that is not sorted.</summary>
    internal static unsafe class SortedSearch
    {
        /// <summary>The keys that go through their passes together: 4 KB of them at most, beside as much for their bases.</summary>
        internal const int Block = 512;

        /// <summary>Fewer keys are left to the emitted kernel, which begins sooner.</summary>
        private const int FewestKeys = 16;

        /// <summary>Test hook: on the current thread, the emitted kernel answers everything.</summary>
        [ThreadStatic] internal static bool Disabled;

        /// <summary>Test hook: how many searches ran here on the current thread; nothing else shows which kernel ran.</summary>
        [ThreadStatic] internal static int Runs;

        /// <summary>Whether a key goes behind a pivot: <c>less(pivot, key)</c> for side='left', <c>less_equal(pivot, key)</c> for 'right', with NumPy's
        ///     order of floats, in which NaN is the largest.</summary>
        private interface ISide
        {
            /// <summary>The comparison, lane by lane.</summary>
            /// <typeparam name="T">float, double, int or long.</typeparam>
            /// <param name="pivot">The elements of the haystack.</param>
            /// <param name="key">The keys.</param>
            /// <returns>All bits where the key goes behind.</returns>
            static abstract Vector256<T> Behind<T>(Vector256<T> pivot, Vector256<T> key);
        }

        /// <summary>side='left': the first place whose element is not less than the key.</summary>
        private readonly struct Left : ISide
        {
            /// <inheritdoc/>
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector256<T> Behind<T>(Vector256<T> pivot, Vector256<T> key)
                => typeof(T) == typeof(int) || typeof(T) == typeof(long)
                    ? Vector256.LessThan(pivot, key)
                    // A number is less than NaN, and NaN than nothing: not (pivot >= key), unless the pivot is NaN.
                    : Vector256.AndNot(Vector256.Equals(pivot, pivot), Vector256.GreaterThanOrEqual(pivot, key));
        }

        /// <summary>side='right': the first place whose element is greater than the key.</summary>
        private readonly struct Right : ISide
        {
            /// <inheritdoc/>
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector256<T> Behind<T>(Vector256<T> pivot, Vector256<T> key)
                => typeof(T) == typeof(int) || typeof(T) == typeof(long)
                    ? ~Vector256.GreaterThan(pivot, key)
                    // Everything is less than NaN or equal to it.
                    : Vector256.LessThanOrEqual(pivot, key) | ~Vector256.Equals(key, key);
        }

        /// <summary>
        ///     Finds the places of many keys in a dense haystack.
        /// </summary>
        /// <param name="type">The dtype of both.</param>
        /// <param name="left">side='left' or 'right'.</param>
        /// <param name="haystack">Its first element.</param>
        /// <param name="length">Its elements.</param>
        /// <param name="keys">The first key; the keys lie side by side.</param>
        /// <param name="count">How many.</param>
        /// <param name="places">Receives an index per key. Overlaps neither of the two.</param>
        /// <returns>False, with nothing written, for other dtypes, few keys, an empty haystack, one of more elements than int32 counts, and without
        ///     AVX2.</returns>
        internal static bool TryRun(NPTypeCode type, bool left, void* haystack, long length, void* keys, long count, long* places)
        {
            if (Disabled || !Avx2.IsSupported || count < FewestKeys || length is < 1 or > int.MaxValue)
                return false;
            switch (type)
            {
                case NPTypeCode.Single when left: Four<float, Left>((float*)haystack, length, (float*)keys, count, places); break;
                case NPTypeCode.Single: Four<float, Right>((float*)haystack, length, (float*)keys, count, places); break;
                case NPTypeCode.Int32 when left: Four<int, Left>((int*)haystack, length, (int*)keys, count, places); break;
                case NPTypeCode.Int32: Four<int, Right>((int*)haystack, length, (int*)keys, count, places); break;
                case NPTypeCode.Double when left: Eight<double, Left>((double*)haystack, length, (double*)keys, count, places); break;
                case NPTypeCode.Double: Eight<double, Right>((double*)haystack, length, (double*)keys, count, places); break;
                case NPTypeCode.Int64 when left: Eight<long, Left>((long*)haystack, length, (long*)keys, count, places); break;
                case NPTypeCode.Int64: Eight<long, Right>((long*)haystack, length, (long*)keys, count, places); break;
                default: return false;
            }

            Runs++;
            return true;
        }

        /// <summary>Keys of 4 bytes, eight in a vector, their bases beside them as int32.</summary>
        /// <typeparam name="T">float or int.</typeparam>
        /// <typeparam name="TSide">The side.</typeparam>
        /// <param name="a">The haystack.</param>
        /// <param name="length">Its elements, at least 1.</param>
        /// <param name="keys">The keys.</param>
        /// <param name="count">How many.</param>
        /// <param name="places">Receives an index per key.</param>
        [SkipLocalsInit]
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static void Four<T, TSide>(T* a, long length, T* keys, long count, long* places) where T : unmanaged where TSide : struct, ISide
        {
            int* at = stackalloc int[Block];
            T* some = stackalloc T[Block];
            for (long done = 0; done < count; done += Block)
            {
                int now = (int)Math.Min(Block, count - done), whole = now + 7 & -8;
                T* k = Filled(keys + done, some, now, whole);
                long left = length, half = left >> 1;
                left -= half;

                // The first pivot is the same for all: every base is 0.
                Vector256<T> one = Vector256.Create(a[half]);
                Vector256<int> step = Vector256.Create((int)half);
                for (int i = 0; i < whole; i += 8)
                    (TSide.Behind(one, Vector256.Load(k + i)).AsInt32() & step).Store(at + i);

                while (left > 1)
                {
                    half = left >> 1;
                    left -= half;
                    float* pivots = (float*)(a + half);
                    step = Vector256.Create((int)half);
                    for (int i = 0; i < whole; i += 8)
                        (Vector256.Load(at + i) + (TSide.Behind(Pivots<T>(pivots, at + i), Vector256.Load(k + i)).AsInt32() & step)).Store(at + i);
                }

                // One element is left for each key: before it or behind it. A mask is -1, so taking it away adds one.
                for (int i = 0; i < whole; i += 8)
                    (Vector256.Load(at + i) - TSide.Behind(Pivots<T>((float*)a, at + i), Vector256.Load(k + i)).AsInt32()).Store(at + i);
                long* to = places + done;
                int w = 0;
                for (; w + 8 <= now; w += 8)
                {
                    var (low, high) = Vector256.Widen(Vector256.Load(at + w));
                    low.Store(to + w);
                    high.Store(to + w + 4);
                }

                for (; w < now; w++)
                    to[w] = at[w];
            }
        }

        /// <summary>Keys of 8 bytes, four in a vector, their bases as int64.</summary>
        /// <typeparam name="T">double or long.</typeparam>
        /// <typeparam name="TSide">The side.</typeparam>
        /// <param name="a">The haystack.</param>
        /// <param name="length">Its elements, at least 1.</param>
        /// <param name="keys">The keys.</param>
        /// <param name="count">How many.</param>
        /// <param name="places">Receives an index per key.</param>
        [SkipLocalsInit]
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static void Eight<T, TSide>(T* a, long length, T* keys, long count, long* places) where T : unmanaged where TSide : struct, ISide
        {
            long* at = stackalloc long[Block];
            T* some = stackalloc T[Block];
            for (long done = 0; done < count; done += Block)
            {
                int now = (int)Math.Min(Block, count - done), whole = now + 3 & -4;
                T* k = Filled(keys + done, some, now, whole);
                long left = length, half = left >> 1;
                left -= half;
                Vector256<T> one = Vector256.Create(a[half]);
                Vector256<long> step = Vector256.Create(half);
                for (int i = 0; i < whole; i += 4)
                    (TSide.Behind(one, Vector256.Load(k + i)).AsInt64() & step).Store(at + i);
                while (left > 1)
                {
                    half = left >> 1;
                    left -= half;
                    double* pivots = (double*)(a + half);
                    step = Vector256.Create(half);
                    for (int i = 0; i < whole; i += 4)
                        (Vector256.Load(at + i) + (TSide.Behind(Pivots<T>(pivots, at + i), Vector256.Load(k + i)).AsInt64() & step)).Store(at + i);
                }

                for (int i = 0; i < whole; i += 4)
                    (Vector256.Load(at + i) - TSide.Behind(Pivots<T>((double*)a, at + i), Vector256.Load(k + i)).AsInt64()).Store(at + i);
                new ReadOnlySpan<long>(at, now).CopyTo(new Span<long>(places + done, now));
            }
        }

        /// <summary>The keys of a block, with the last one repeated behind them when they fill no whole vector.</summary>
        /// <typeparam name="T">Their type.</typeparam>
        /// <param name="keys">The keys.</param>
        /// <param name="room">Room for a block.</param>
        /// <param name="now">How many there are.</param>
        /// <param name="whole">How many the vectors hold.</param>
        /// <returns><paramref name="keys"/> themselves, or their copy.</returns>
        private static T* Filled<T>(T* keys, T* room, int now, int whole) where T : unmanaged
        {
            if (now == whole)
                return keys;
            new ReadOnlySpan<T>(keys, now).CopyTo(new Span<T>(room, now));
            for (int i = now; i < whole; i++)
                room[i] = keys[now - 1];
            return room;
        }

        /// <summary>Eight elements of the haystack.</summary>
        /// <typeparam name="T">float or int: the elements are moved as bits.</typeparam>
        /// <param name="from">The element at index 0.</param>
        /// <param name="at">Eight indices.</param>
        /// <returns>The elements.</returns>
        /// <remarks>Loads and not a gather, which newer microcode has made several times slower on Intel's processors up to Ice Lake.</remarks>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector256<T> Pivots<T>(float* from, int* at)
            => Vector256.Create(from[at[0]], from[at[1]], from[at[2]], from[at[3]], from[at[4]], from[at[5]], from[at[6]], from[at[7]]).As<float, T>();

        /// <summary>Four elements of the haystack.</summary>
        /// <typeparam name="T">double or long.</typeparam>
        /// <param name="from">The element at index 0.</param>
        /// <param name="at">Four indices.</param>
        /// <returns>The elements.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector256<T> Pivots<T>(double* from, long* at)
            => Vector256.Create(from[at[0]], from[at[1]], from[at[2]], from[at[3]]).As<double, T>();
    }
}
