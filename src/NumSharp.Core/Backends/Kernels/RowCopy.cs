using System;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

// =============================================================================
// RowCopy.cs — many short rows copied into adjacent elements, and back
// =============================================================================
//
// Three of six columns, a column repeated along rows of four, the channels of an image from last to first: rows of a few elements
// each, which a loop that wants a long run has to have side by side (NDIter.Execution.Runs.cs). A copy kernel called once per row costs
// more than the row. Here one call copies all of them, and a row costs a load and a store per vector it fills a part of:
//
//     32 bytes and more     whole vectors, the last of them ending with the row and overlapping the one before
//     shorter               one vector. What it writes past the row's end is overwritten by the next row, what it reads past it
//                           belongs to the rows behind; the few rows for which it would not are copied exactly
//     from last to first    the same, the lanes reversed
//     one value             a vector of the value
//     columns of a matrix   a transposition, a tile at a time (DirectILKernelGenerator.TransposeTile): the elements of each column
//                           are adjacent, so a cache line gives as many rows as it has elements
//     any other step        element by element
//
// Elements are bits here, so there is one form per width of 1, 2, 4, 8 and 16 bytes and none per dtype.
// =============================================================================

namespace NumSharp.Backends.Kernels
{
    /// <summary>Copies between rows at any two steps and one dense block.</summary>
    internal static unsafe class RowCopy
    {
        /// <summary>The bytes a dense block needs behind its last element: <see cref="Gather(byte*, byte*, int, long, long, long, long)"/>
        ///     stores whole vectors into it.</summary>
        internal const int Slack = 32;

        /// <summary>From this many elements on, a stepped row is worth a call of the strided copy kernel.</summary>
        private const int LongRow = 16;

        /// <summary>Copies rows into adjacent elements.</summary>
        /// <param name="dst">The first element of the block. <see cref="Slack"/> bytes behind the block's end may be written too.</param>
        /// <param name="src">The first element of the first row. Nothing is read outside the range the rows span, but between them
        ///     anything may be.</param>
        /// <param name="size">An element's bytes: 1, 2, 4, 8 or 16.</param>
        /// <param name="count">The elements of a row, at least 1.</param>
        /// <param name="step">The bytes from one element of a row to the next; 0 for one value, negative for a row that goes down.</param>
        /// <param name="rows">The number of rows, at least 1.</param>
        /// <param name="outer">The bytes from one row to the next, of any sign; 0 for one row over and over.</param>
        /// <exception cref="NotSupportedException">The size is another one.</exception>
        internal static void Gather(byte* dst, byte* src, int size, long count, long step, long rows, long outer)
        {
            if (outer == 0 && rows > 1)
            {
                // One row over and over: once from memory, then from the block itself.
                Gather(dst, src, size, count, step, 1, 0);
                Repeat(dst, count * size, rows);
                return;
            }

            if (step == size)
            {
                GatherForward(dst, src, count * size, rows, outer);
                return;
            }

            if (Math.Abs(outer) == size && Math.Abs(step) > size)
            {
                FromColumns(dst, count * size, src, size, count, step, rows, outer);
                return;
            }

            switch (size)
            {
                case 1: Gather<byte>(dst, src, count, step, rows, outer); return;
                case 2: Gather<ushort>(dst, src, count, step, rows, outer); return;
                case 4: Gather<uint>(dst, src, count, step, rows, outer); return;
                case 8: Gather<ulong>(dst, src, count, step, rows, outer); return;
                case 16: Elements<Vector128<byte>>(dst, size, count * size, src, step, outer, count, rows); return;
                default: throw new NotSupportedException("elements have 1, 2, 4, 8 or 16 bytes.");
            }
        }

        /// <summary>Copies adjacent elements out into rows, and nothing between or behind them.</summary>
        /// <param name="dst">The first element of the first row.</param>
        /// <param name="src">The first element of the block.</param>
        /// <param name="size">An element's bytes: 1, 2, 4, 8 or 16.</param>
        /// <param name="count">The elements of a row, at least 1.</param>
        /// <param name="step">The bytes from one element of a row to the next, not 0.</param>
        /// <param name="rows">The number of rows, at least 1.</param>
        /// <param name="outer">The bytes from one row to the next.</param>
        /// <exception cref="NotSupportedException">The size is another one.</exception>
        internal static void Scatter(byte* dst, byte* src, int size, long count, long step, long rows, long outer)
        {
            long bytes = count * size;
            if (step == size)
            {
                Adjacent(dst, outer, src, bytes, bytes, rows);
                return;
            }

            // Columns that reach into each other are written one row after another: the later one is there in the end.
            if (Math.Abs(outer) == size && Math.Abs(step) > size && Math.Abs(step) >= rows * size)
            {
                // The rows of the block are the columns of what is written. Going down, the last one has the lowest address.
                if (outer > 0)
                    DirectILKernelGenerator.TransposeTile(src, bytes, dst, step, count, rows, size);
                else
                    DirectILKernelGenerator.TransposeTile(src + (rows - 1) * bytes, -bytes, dst + (rows - 1) * outer, step, count, rows, size);
                return;
            }

            if (count >= LongRow && DirectILKernelGenerator.GetStridedMoveKernel(size) is { } move)
            {
                for (; rows > 0; rows--, src += bytes, dst += outer)
                    move(dst, step, src, size, count);
                return;
            }

            switch (size)
            {
                case 1: Elements<byte>(dst, step, outer, src, size, bytes, count, rows); return;
                case 2: Elements<ushort>(dst, step, outer, src, size, bytes, count, rows); return;
                case 4: Elements<uint>(dst, step, outer, src, size, bytes, count, rows); return;
                case 8: Elements<ulong>(dst, step, outer, src, size, bytes, count, rows); return;
                case 16: Elements<Vector128<byte>>(dst, step, outer, src, size, bytes, count, rows); return;
                default: throw new NotSupportedException("elements have 1, 2, 4, 8 or 16 bytes.");
            }
        }

        /// <summary>
        ///     Copies rows whose elements lie in columns, those of one column adjacent, into rows of adjacent elements: a transposed
        ///     matrix.
        /// </summary>
        /// <param name="dst">The first element of the first row to write.</param>
        /// <param name="rowBytes">The bytes from it to the next one's, at least a row's.</param>
        /// <param name="src">The first element of the first row to read.</param>
        /// <param name="size">An element's bytes: 1, 2, 4, 8 or 16.</param>
        /// <param name="count">The elements of a row, at least 1.</param>
        /// <param name="step">The bytes from one of them to the next, more than an element's.</param>
        /// <param name="rows">The number of rows, at least 1.</param>
        /// <param name="outer">The bytes from one row to the next: an element's, up or down.</param>
        /// <remarks>Nothing beside the rows is read or written.</remarks>
        internal static void FromColumns(byte* dst, long rowBytes, byte* src, int size, long count, long step, long rows, long outer)
        {
            if (size == 16)
            {
                PairsFromColumns(dst, rowBytes, src, count, step, rows, outer);
                return;
            }

            // Going down, the last row has the lowest address: read from there, written from the block's last row upwards.
            if (outer > 0)
                DirectILKernelGenerator.TransposeTile(src, step, dst, rowBytes, rows, count, size);
            else
                DirectILKernelGenerator.TransposeTile(src + (rows - 1) * outer, step, dst + (rows - 1) * rowBytes, -rowBytes, rows, count, size);
        }

        /// <summary><see cref="FromColumns"/> for elements of 16 bytes, of which a vector holds two: two columns at a time, each from
        ///     its first row to its last. (The transposition has no vector form for them and goes along the rows, through as many
        ///     cache lines as there are columns.)</summary>
        /// <param name="dst">The first element of the first row to write.</param>
        /// <param name="rowBytes">The bytes from it to the next one's.</param>
        /// <param name="src">The first element of the first row to read.</param>
        /// <param name="count">The elements of a row.</param>
        /// <param name="step">The bytes from one of them to the next.</param>
        /// <param name="rows">The number of rows.</param>
        /// <param name="outer">The bytes from one row to the next, 16 or -16.</param>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static void PairsFromColumns(byte* dst, long rowBytes, byte* src, long count, long step, long rows, long outer)
        {
            long i = 0;
            if (Avx2.IsSupported && outer > 0)
                for (; i + 2 <= count; i += 2, dst += 32)
                {
                    byte* one = src + i * step, two = one + step, to = dst;
                    long r = 0;
                    for (; r + 2 <= rows; r += 2, one += 32, two += 32, to += 2 * rowBytes)
                    {
                        Vector256<ulong> a = Vector256.Load((ulong*)one), b = Vector256.Load((ulong*)two);
                        Avx2.Permute2x128(a, b, 0x20).Store((ulong*)to);
                        Avx2.Permute2x128(a, b, 0x31).Store((ulong*)(to + rowBytes));
                    }

                    if (r < rows)
                        Vector256.Create(Vector128.Load((ulong*)one), Vector128.Load((ulong*)two)).Store((ulong*)to);
                }

            for (; i < count; i++, dst += 16)
            {
                byte* from = src + i * step, to = dst;
                for (long r = 0; r < rows; r++, from += outer, to += rowBytes)
                    Vector128.Load(from).Store(to);
            }
        }

        /// <summary>Repeats the first row of a block to its end.</summary>
        /// <param name="block">The block, whose first row is filled.</param>
        /// <param name="rowBytes">A row's bytes.</param>
        /// <param name="rows">The rows of the block, the first one among them.</param>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        internal static void Repeat(byte* block, long rowBytes, long rows)
        {
            // Each copy doubles what there is, up to a piece that stays in the first-level cache.
            const long largest = 4096;
            long total = rows * rowBytes, filled = rowBytes, piece = rowBytes;
            while (filled < total)
            {
                long bytes = Math.Min(piece, total - filled);
                Buffer.MemoryCopy(block, block + filled, bytes, bytes);
                filled += bytes;
                if (piece < largest)
                    piece = filled;
            }
        }

        /// <summary>The rows at the beginning or the end of a block for which a vector would reach past everything the rows
        ///     span.</summary>
        /// <param name="bytes">A row's bytes, fewer than a vector's.</param>
        /// <param name="rows">The number of rows.</param>
        /// <param name="outer">The bytes from one row to the next; 0 for a single row.</param>
        /// <returns>Their number, which may be all of them.</returns>
        private static long RowsAtTheEdge(long bytes, long rows, long outer)
            => outer == 0 ? rows : Math.Min(rows, (32 - bytes + Math.Abs(outer) - 1) / Math.Abs(outer));

        /// <summary><see cref="Gather(byte*, byte*, int, long, long, long, long)"/> for rows of adjacent elements.</summary>
        /// <param name="dst">The first byte of the block.</param>
        /// <param name="src">The first byte of the first row.</param>
        /// <param name="bytes">A row's bytes.</param>
        /// <param name="rows">The number of rows.</param>
        /// <param name="outer">The bytes from one row to the next.</param>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static void GatherForward(byte* dst, byte* src, long bytes, long rows, long outer)
        {
            if (bytes >= 32 || !Vector256.IsHardwareAccelerated)
            {
                Adjacent(dst, bytes, src, outer, bytes, rows);
                return;
            }

            // The vector reaches up, so the exact rows are the highest ones: the last, or the first when the rows go down.
            long edge = RowsAtTheEdge(bytes, rows, outer);
            if (outer < 0)
            {
                Adjacent(dst, bytes, src, outer, bytes, edge);
                dst += edge * bytes;
                src += edge * outer;
            }

            for (long r = rows - edge; r > 0; r--, src += outer, dst += bytes)
                Vector256.Load(src).Store(dst);
            if (outer >= 0)
                Adjacent(dst, bytes, src, outer, bytes, edge);
        }

        /// <summary><see cref="Gather(byte*, byte*, int, long, long, long, long)"/> for one width and any step but its own.</summary>
        /// <typeparam name="T">An unsigned integer of the width.</typeparam>
        /// <param name="dst">The first element of the block.</param>
        /// <param name="src">The first element of the first row.</param>
        /// <param name="count">The elements of a row.</param>
        /// <param name="step">The bytes from one element of a row to the next.</param>
        /// <param name="rows">The number of rows.</param>
        /// <param name="outer">The bytes from one row to the next; 0 only for a single row.</param>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static void Gather<T>(byte* dst, byte* src, long count, long step, long rows, long outer) where T : unmanaged
        {
            long bytes = count * sizeof(T);
            if (step == 0)
            {
                if (outer == sizeof(T) && DirectILKernelGenerator.TryRepeatShortRuns(src, dst, rows * sizeof(T), sizeof(T), count))
                    return;
                for (; rows > 0; rows--, src += outer, dst += bytes)
                {
                    var value = Vector256.Create(*(T*)src);
                    for (long at = 0; at < bytes; at += 32)
                        value.Store((T*)(dst + at));
                }

                return;
            }

            if (step == -sizeof(T) && Avx2.IsSupported)
            {
                // The first vector ends with the row's first element, which is its highest.
                byte* top = src + sizeof(T) - 32;
                if (bytes >= 32)
                {
                    for (; rows > 0; rows--, top += outer, dst += bytes)
                    {
                        for (long at = 0; at + 32 < bytes; at += 32)
                            Reversed<T>(Vector256.Load(top - at)).Store(dst + at);
                        Reversed<T>(Vector256.Load(top + 32 - bytes)).Store(dst + bytes - 32);
                    }

                    return;
                }

                // It reaches down, so the exact rows are the lowest ones: the first, or the last when the rows go down.
                long edge = RowsAtTheEdge(bytes, rows, outer), inside = rows - edge;
                if (outer > 0)
                {
                    Elements<T>(dst, sizeof(T), bytes, src, step, outer, count, edge);
                    dst += edge * bytes;
                    top += edge * outer;
                }

                for (long r = inside; r > 0; r--, top += outer, dst += bytes)
                    Reversed<T>(Vector256.Load(top)).Store(dst);
                if (outer <= 0)
                    Elements<T>(dst, sizeof(T), bytes, src + inside * outer, step, outer, count, edge);
                return;
            }

            if (count >= LongRow && DirectILKernelGenerator.GetStridedMoveKernel(sizeof(T)) is { } move)
            {
                for (; rows > 0; rows--, src += outer, dst += bytes)
                    move(dst, sizeof(T), src, step, count);
                return;
            }

            Elements<T>(dst, sizeof(T), bytes, src, step, outer, count, rows);
        }

        /// <summary>A vector's elements from last to first.</summary>
        /// <typeparam name="T">An unsigned integer of their width.</typeparam>
        /// <param name="v">The vector.</param>
        /// <returns>The reversed vector.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector256<byte> Reversed<T>(Vector256<byte> v) where T : unmanaged
        {
            if (sizeof(T) == 8)
                return Avx2.Permute4x64(v.AsUInt64(), 0b00_01_10_11).AsByte();
            if (sizeof(T) == 4)
                return Avx2.PermuteVar8x32(v.AsUInt32(), Vector256.Create(7u, 6, 5, 4, 3, 2, 1, 0)).AsByte();
            // Within the halves, then the halves.
            var within = sizeof(T) == 2
                ? Vector256.Create((byte)14, 15, 12, 13, 10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1, 14, 15, 12, 13, 10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1)
                : Vector256.Create((byte)15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
            var halves = Avx2.Shuffle(v, within);
            return Avx2.Permute2x128(halves, halves, 0x01);
        }

        /// <summary>The bytes of a row up to which <see cref="TryCopy"/> copies it: a longer one is worth a call of the library's own
        ///     memory move, which picks wider registers and better instructions than a loop here does.</summary>
        private const int ShortRow = 512;

        /// <summary>The rows from which a call for them is cheap beside them.</summary>
        private const int ManyRows = 8;

        /// <summary>The bytes that the rows of one call may lie apart: what the first-level cache holds, so no row is evicted before the
        ///     next call goes on beside it.</summary>
        private const long NearBytes = 32 << 10;

        /// <summary>
        ///     Copies an array between two layouts that both have its last axis adjacent, when the rows along it are short: a transposed
        ///     array whose last axis stayed the last, as the heads of an attention have it. Copied row by row, a row of 64 bytes costs a
        ///     call and a step of the odometer, five times what its bytes cost.
        /// </summary>
        /// <param name="src">Element 0 of the source.</param>
        /// <param name="dst">Element 0 of the destination, whose elements are all different places and do not overlap the source's.</param>
        /// <param name="srcStrides">The source's strides, in elements; any on the axes before the last one.</param>
        /// <param name="dstStrides">The destination's.</param>
        /// <param name="shape">The lengths, none of them 0.</param>
        /// <param name="ndim">The axes.</param>
        /// <param name="size">An element's bytes. Elements are moved as bits, so any dtype can be copied.</param>
        /// <returns>False, with nothing copied, for one axis, another last axis and longer rows.</returns>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        internal static bool TryCopy(byte* src, byte* dst, long* srcStrides, long* dstStrides, long* shape, int ndim, int size)
        {
            int last = ndim - 1;
            if (last < 1 || srcStrides[last] != 1 || dstStrides[last] != 1 || shape[last] > ShortRow / size)
                return false;
            // The axis whose rows go into one call: the one next to the rows, unless it is short (the four heads) and there is a longer
            // one whose rows are near each other as well. No order of the rows shows in a copy.
            int many = last - 1;
            if (shape[many] < ManyRows)
                for (int d = many - 1; d >= 0; d--)
                    if (shape[d] > shape[many] && shape[d] * Math.Max(Math.Abs(srcStrides[d]), Math.Abs(dstStrides[d])) * size <= NearBytes)
                        many = d;

            long calls = 1;
            long* at = stackalloc long[last];
            for (int d = 0; d < last; d++)
            {
                at[d] = 0;
                if (d != many)
                    calls *= shape[d];
            }

            for (; calls > 0; calls--)
            {
                Adjacent(dst, dstStrides[many] * size, src, srcStrides[many] * size, shape[last] * size, shape[many]);
                for (int d = last - 1; d >= 0; d--)
                {
                    if (d == many)
                        continue;
                    src += srcStrides[d] * size;
                    dst += dstStrides[d] * size;
                    if (++at[d] < shape[d])
                        break;
                    at[d] = 0;
                    src -= srcStrides[d] * shape[d] * size;
                    dst -= dstStrides[d] * shape[d] * size;
                }
            }

            return true;
        }

        /// <summary>Copies rows of adjacent bytes, and reads and writes none beside them.</summary>
        /// <param name="dst">The first byte of the first row to write.</param>
        /// <param name="dstOuter">The bytes from it to the next one's.</param>
        /// <param name="src">The first byte of the first row to read. The two do not overlap.</param>
        /// <param name="srcOuter">The bytes from it to the next one's.</param>
        /// <param name="bytes">A row's bytes, at least 1.</param>
        /// <param name="rows">The number of rows; 0 for nothing.</param>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static void Adjacent(byte* dst, long dstOuter, byte* src, long srcOuter, long bytes, long rows)
        {
            // Two moves of one width that overlap cover every length between the width and twice that.
            if (bytes >= 32)
                for (; rows > 0; rows--, dst += dstOuter, src += srcOuter)
                {
                    for (long at = 0; at + 32 < bytes; at += 32)
                        Vector256.Load(src + at).Store(dst + at);
                    Vector256.Load(src + bytes - 32).Store(dst + bytes - 32);
                }
            else if (bytes >= 16)
                Two<Vector128<byte>>(dst, dstOuter, src, srcOuter, bytes - 16, rows);
            else if (bytes >= 8)
                Two<ulong>(dst, dstOuter, src, srcOuter, bytes - 8, rows);
            else if (bytes >= 4)
                Two<uint>(dst, dstOuter, src, srcOuter, bytes - 4, rows);
            else if (bytes >= 2)
                Two<ushort>(dst, dstOuter, src, srcOuter, bytes - 2, rows);
            else
                Two<byte>(dst, dstOuter, src, srcOuter, 0, rows);
        }

        /// <summary>Copies rows by two moves each.</summary>
        /// <typeparam name="T">What a move moves.</typeparam>
        /// <param name="dst">The first byte of the first row to write.</param>
        /// <param name="dstOuter">The bytes from it to the next one's.</param>
        /// <param name="src">The first byte of the first row to read.</param>
        /// <param name="srcOuter">The bytes from it to the next one's.</param>
        /// <param name="second">Where in a row the second move begins, at most a move behind the first.</param>
        /// <param name="rows">The number of rows.</param>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void Two<T>(byte* dst, long dstOuter, byte* src, long srcOuter, long second, long rows) where T : unmanaged
        {
            for (; rows > 0; rows--, dst += dstOuter, src += srcOuter)
            {
                T first = *(T*)src, last = *(T*)(src + second);
                *(T*)dst = first;
                *(T*)(dst + second) = last;
            }
        }

        /// <summary>Copies rows one element after another, and reads and writes none beside them.</summary>
        /// <typeparam name="T">A type of an element's width.</typeparam>
        /// <param name="dst">The first element of the first row to write.</param>
        /// <param name="dstStep">The bytes from it to the row's next one.</param>
        /// <param name="dstOuter">The bytes from it to the next row's first.</param>
        /// <param name="src">The first element of the first row to read.</param>
        /// <param name="srcStep">The bytes from it to the row's next one.</param>
        /// <param name="srcOuter">The bytes from it to the next row's first.</param>
        /// <param name="count">The elements of a row.</param>
        /// <param name="rows">The number of rows; 0 for nothing.</param>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static void Elements<T>(byte* dst, long dstStep, long dstOuter, byte* src, long srcStep, long srcOuter, long count, long rows)
            where T : unmanaged
        {
            for (; rows > 0; rows--, dst += dstOuter, src += srcOuter)
            {
                byte* to = dst, from = src;
                for (long i = 0; i < count; i++, to += dstStep, from += srcStep)
                    *(T*)to = *(T*)from;
            }
        }
    }
}
