using System;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;

// =============================================================================
// RowGather.cs — the same few places taken from many rows: np.take(a, indices, axis=-1)
// =============================================================================
//
// The kernel of np.take (DirectILKernelGenerator.Take.cs) serves every shape and mode, so it asks for each element of each row which mode it
// runs in, whether the index is negative and whether it is in bounds, and multiplies three times for the two addresses. But every row uses the
// same indices. Here they are resolved once, with the mode's rule and its error, and a row is a load of the place, a load and a store.
// =============================================================================

namespace NumSharp.Backends.Kernels
{
    /// <summary>Takes elements of 1 to 16 bytes at the same places of many dense rows.</summary>
    internal static unsafe class RowGather
    {
        /// <summary>The rows from which resolving the indices beforehand pays.</summary>
        internal const long FewestRows = 4;

        /// <summary>The indices whose places find room on the stack, 4 KB of it: making an array for them costs as much as taking hundreds of
        ///     elements.</summary>
        internal const int OnStack = 512;

        /// <summary>Test hook: on the current thread, the kernel for every shape serves these too.</summary>
        [ThreadStatic] internal static bool Disabled;

        /// <summary>Test hook: how many calls ran here on the current thread; nothing else shows which loop ran.</summary>
        [ThreadStatic] internal static int Runs;

        /// <summary>Whether a call is one for these loops.</summary>
        /// <param name="rows">The rows.</param>
        /// <param name="length">The elements of a row.</param>
        /// <param name="width">The bytes taken at a place.</param>
        /// <returns>False for few rows, for empty ones and for wider or odd slabs.</returns>
        internal static bool Serves(long rows, long length, long width)
            => !Disabled && rows >= FewestRows && length > 0 && width is 1 or 2 or 4 or 8 or 16;

        /// <summary>Takes elements at the places that indices name.</summary>
        /// <param name="from">The first row; the rows are dense and lie behind each other.</param>
        /// <param name="length">The elements of a row, at least 1.</param>
        /// <param name="rows">The rows.</param>
        /// <param name="indices">The indices, as int64, or as int32 for <paramref name="is32"/>.</param>
        /// <param name="is32">Whether they are int32.</param>
        /// <param name="count">How many.</param>
        /// <param name="mode">0 raise, 1 wrap, 2 clip.</param>
        /// <param name="to">Receives <paramref name="count"/> elements a row, side by side. Must not overlap the rows.</param>
        /// <param name="width">An element's bytes: 1, 2, 4, 8 or 16.</param>
        /// <returns><paramref name="count"/>, or the number of the first index that 'raise' refuses; then nothing was taken.</returns>
        [SkipLocalsInit]
        internal static long Take(byte* from, long length, long rows, void* indices, bool is32, long count, int mode, byte* to, long width)
        {
            if (count > OnStack)
            {
                using var places = new NDArray(NPTypeCode.Int64, new Shape(count), false);
                return Take(from, length, rows, indices, is32, count, mode, to, width, (long*)places.Address);
            }

            long* few = stackalloc long[OnStack];
            return Take(from, length, rows, indices, is32, count, mode, to, width, few);
        }

        /// <summary><see cref="Take(byte*, long, long, void*, bool, long, int, byte*, long)"/> with room for the places.</summary>
        /// <param name="from">The first row.</param>
        /// <param name="length">The elements of a row.</param>
        /// <param name="rows">The rows.</param>
        /// <param name="indices">The indices.</param>
        /// <param name="is32">Whether they are int32.</param>
        /// <param name="count">How many.</param>
        /// <param name="mode">The mode.</param>
        /// <param name="to">Receives the elements.</param>
        /// <param name="width">An element's bytes.</param>
        /// <param name="at">Room for <paramref name="count"/> places.</param>
        /// <returns>The same.</returns>
        private static long Take(byte* from, long length, long rows, void* indices, bool is32, long count, int mode, byte* to, long width, long* at)
        {
            long resolved = Resolve(indices, is32, count, length, mode, at);
            if (resolved == count)
                Run(from, length, rows, at, count, to, width);
            return resolved;
        }

        /// <summary>
        ///     Turns indices into places, each as NumPy's mode says: 'raise' counts a negative one from the end once and refuses what is outside then,
        ///     'wrap' takes the remainder, 'clip' the nearest end.
        /// </summary>
        /// <param name="indices">The indices, as int64, or as int32 for <paramref name="is32"/>.</param>
        /// <param name="is32">Whether they are int32.</param>
        /// <param name="count">How many.</param>
        /// <param name="length">The elements of a row, at least 1.</param>
        /// <param name="mode">0 raise, 1 wrap, 2 clip.</param>
        /// <param name="at">Receives the places, all in <c>[0, length)</c>.</param>
        /// <returns><paramref name="count"/>, or the number of the first index that 'raise' refuses.</returns>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static long Resolve(void* indices, bool is32, long count, long length, int mode, long* at)
        {
            for (long j = 0; j < count; j++)
            {
                long index = is32 ? ((int*)indices)[j] : ((long*)indices)[j];
                if ((ulong)index >= (ulong)length)
                {
                    if (mode == 0)
                    {
                        index += index < 0 ? length : 0;
                        if ((ulong)index >= (ulong)length)
                            return j;
                    }
                    else if (mode == 1)
                    {
                        index %= length;
                        index += index < 0 ? length : 0;
                    }
                    else
                        index = index < 0 ? 0 : length - 1;
                }

                at[j] = index;
            }

            return count;
        }

        /// <summary>Takes the elements at resolved places.</summary>
        /// <param name="from">The first row; the rows are dense and lie behind each other.</param>
        /// <param name="length">The elements of a row.</param>
        /// <param name="rows">The rows.</param>
        /// <param name="at">The places (<see cref="Resolve"/>).</param>
        /// <param name="count">How many.</param>
        /// <param name="to">Receives <paramref name="count"/> elements a row, side by side. Must not overlap the rows.</param>
        /// <param name="width">An element's bytes: 1, 2, 4, 8 or 16.</param>
        private static void Run(byte* from, long length, long rows, long* at, long count, byte* to, long width)
        {
            switch (width)
            {
                case 1: Run(from, length, rows, at, count, to); break;
                case 2: Run((ushort*)from, length, rows, at, count, (ushort*)to); break;
                case 4: Run((uint*)from, length, rows, at, count, (uint*)to); break;
                case 8: Run((ulong*)from, length, rows, at, count, (ulong*)to); break;
                default: Run((Vector128<byte>*)from, length, rows, at, count, (Vector128<byte>*)to); break;
            }

            Runs++;
        }

        /// <summary><see cref="Run(byte*, long, long, long*, long, byte*, long)"/> for one width.</summary>
        /// <typeparam name="T">Bits of the width.</typeparam>
        /// <param name="from">The first row.</param>
        /// <param name="length">The elements of a row.</param>
        /// <param name="rows">The rows.</param>
        /// <param name="at">The places.</param>
        /// <param name="count">How many.</param>
        /// <param name="to">Receives the elements.</param>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static void Run<T>(T* from, long length, long rows, long* at, long count, T* to) where T : unmanaged
        {
            for (; rows > 0; rows--, from += length, to += count)
            {
                long j = 0;
                for (; j <= count - 4; j += 4)
                {
                    T a = from[at[j]], b = from[at[j + 1]], c = from[at[j + 2]], d = from[at[j + 3]];
                    to[j] = a;
                    to[j + 1] = b;
                    to[j + 2] = c;
                    to[j + 3] = d;
                }

                for (; j < count; j++)
                    to[j] = from[at[j]];
            }
        }
    }
}
