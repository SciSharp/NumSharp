using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using NumSharp.Utilities;

// =============================================================================
// SimdMatMul.Panels - the managed float32 and float64 products over panels, at the processor's full width
// =============================================================================
//
// The product is cut into panels of two registers of columns and tiles of six or eight rows; an emitted kernel
// (DirectILKernelGenerator.MatMul.Panel.cs) computes a tile with all its sums in registers. Around it:
//
//   depth     in parts whose panel is half of a first-level cache (16 KB): the panel is read once for each tile of rows
//   rows      in blocks of eight tiles, which a second-level cache holds
//   right     copied into panels when its rows are not side by side in memory (a transposed one), or when it is large and read often
//   left      read where it is, unless many panels read it and its rows are not in C order or fall into the same places of the cache
//
// THE BITS. Every element of the result adds its products in increasing depth, one after the other, from zero: neither the blocks nor
// the registers' width change that. What does change bits is whether a product is rounded before it is added, and the older routes of
// this class fuse the columns that fill whole groups of 256 bits and round in the rest; so does this one, column by column
// (`fusedCols`). A result that isn't finite is left to those routes: which NaN survives depends on the order of an instruction's
// operands.
//
// =============================================================================

namespace NumSharp.Backends.Kernels
{
    public static partial class SimdMatMul
    {
        /// <summary>
        ///     Test hook: true leaves the products of the current thread to the older routes. Both give the same bits, so a test needs it to
        ///     have something to compare with.
        /// </summary>
        [ThreadStatic] internal static bool PanelsDisabled;

        /// <summary>Test hook: how many products were computed over panels on the current thread; nothing else shows which route ran.</summary>
        [ThreadStatic] internal static int PanelRuns;

        /// <summary>
        ///     Test hook: the registers' width, 256 or 512, instead of the one the size of the product decides (0); products that are too small
        ///     for the route come here too then. A width that the processor doesn't have stops the process with an invalid instruction.
        /// </summary>
        [ThreadStatic] internal static int PanelBits;

        /// <summary>The fewest multiplications for which a product comes here; below, the plain loops are done before the panels are set up
        ///     (0.1 microseconds).</summary>
        private const int PanelWork = 512;

        /// <summary>The fewest when the older route has whole registers too, because the right operand's rows lie side by side.</summary>
        private const int AdjacentPanelWork = 1 << 12;

        /// <summary>The fewest when columns are left over besides: they take a kernel, a copy and a tile of their own here.</summary>
        private const int UnevenPanelWork = 1 << 15;

        /// <summary>The fewest multiplications for 512-bit registers. A processor lowers its clock for them, which a short product doesn't win
        ///     back.</summary>
        private const int WidePanelWork = 1 << 13;

        /// <summary>Bytes of a panel of the right operand over one part of the depth: half of a first-level cache of 32 KB, which leaves room
        ///     for the tile of the left operand.</summary>
        private const int PanelBytes = 16 << 10;

        /// <summary>A right operand up to this size is read where it is: all of it stays in the first-level cache.</summary>
        private const int DirectBytes = 24 << 10;

        /// <summary>Copies up to this size are made on the stack, which costs nothing; larger ones ask for memory (0.1 microseconds).</summary>
        private const int PanelStackBytes = 8 << 10;

        /// <summary>Whether a product is computed over panels.</summary>
        /// <param name="rows">Rows of the result. A single one has better routes of its own.</param>
        /// <param name="cols">Columns of the result. A single one is a dot product per row.</param>
        /// <param name="depth">The length of the axis that is summed.</param>
        /// <param name="adjacent">Whether the right operand's rows lie side by side in memory.</param>
        /// <param name="group">Columns that fill 256 bits: 8 for float32, 4 for float64.</param>
        /// <returns>False for a product that the older routes compute sooner, without 256-bit registers, and where emitted kernels or this
        ///     route are turned off.</returns>
        private static bool PanelsServe(long rows, long cols, long depth, bool adjacent, int group)
        {
            if (rows < 2 || cols < 2 || !Avx.IsSupported || PanelsDisabled || !DirectILKernelGenerator.Enabled)
                return false;
            if (PanelBits != 0)
                return true;
            // Without whole registers the older routes take the numbers one by one: then this one wins as soon as it is set up.
            if (!adjacent || cols < group)
                return IsWorth(rows, cols, depth, PanelWork);
            // Over a very short depth it mostly loads and stores the result.
            return depth >= 4 && IsWorth(rows, cols, depth, cols % group == 0 ? AdjacentPanelWork : UnevenPanelWork);
        }

        /// <summary>Whether a product has at least a number of multiplications.</summary>
        /// <param name="rows">Rows of the result.</param>
        /// <param name="cols">Columns of the result.</param>
        /// <param name="depth">The length of the axis that is summed.</param>
        /// <param name="work">The number.</param>
        /// <returns>True if it has. The three lengths are never multiplied when that could overflow.</returns>
        private static bool IsWorth(long rows, long cols, long depth, int work)
        {
            long area = rows * cols;
            return area >= work || area * depth >= work;
        }

        /// <summary>Computes a product over panels, unless a number of the result is not finite.</summary>
        /// <param name="single">True for float32, false for float64.</param>
        /// <param name="left">Element (0, 0) of the left operand.</param>
        /// <param name="leftRow">Signed bytes from one of its rows to the next; 0 for a broadcast one.</param>
        /// <param name="leftNext">Signed bytes from one element of a row to the next.</param>
        /// <param name="right">Element (0, 0) of the right operand.</param>
        /// <param name="rightRow">Signed bytes from one of its rows to the next.</param>
        /// <param name="rightNext">Signed bytes from one element of a row to the next.</param>
        /// <param name="result">Where the product goes: <paramref name="rows"/> x <paramref name="cols"/> adjacent numbers in C order, all
        ///     zero. It must not overlap an operand.</param>
        /// <param name="rows">Rows of the result, at least 1.</param>
        /// <param name="cols">Columns of the result, at least 1.</param>
        /// <param name="depth">The length of the axis that is summed, at least 1.</param>
        /// <param name="fusedCols">How many columns, from the first, add their products unrounded: a multiple of 256 bits; 0 without
        ///     <see cref="Fma"/>. The other columns round each product. Another number than the older route's changes the last bits.</param>
        /// <returns>
        ///     True when the product is there. False when it holds an infinity or a NaN, or numbers so large that the check's own sum
        ///     overflows: then <paramref name="result"/> holds numbers in progress, and the caller clears it and takes the older route.
        /// </returns>
        /// <exception cref="OutOfMemoryException">There is no memory for the copies of the operands.</exception>
        [SkipLocalsInit]
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static unsafe bool TryPanels(bool single, byte* left, nint leftRow, nint leftNext, byte* right, nint rightRow, nint rightNext,
            byte* result, long rows, long cols, long depth, long fusedCols)
        {
            int size = single ? sizeof(float) : sizeof(double), group = 32 / size;
            bool wide = PanelBits == 0 ? Avx512F.IsSupported && IsWorth(rows, cols, depth, WidePanelWork) : PanelBits == 512;
            int bits = wide ? 512 : 256, lanes = bits / 8 / size, width = 2 * lanes;
            // Two registers of sums a row, two of columns and one of the left operand: 15 of 16 registers, or 19 of 32.
            int most = Avx512F.VL.IsSupported ? DirectILKernelGenerator.ProductPanelRows : 6, block = 8 * most;
            int part = PanelBytes / (width * size), deepest = (int)Math.Min(part, depth);
            nint resultRow = (nint)cols * size;

            // The columns after the last whole group: they are computed as a group of which the rest is zero.
            int tail = (int)((cols - fusedCols) % group);
            // A copy of the right operand pays when it is read more than twice, or when its rows have to be gathered anyway.
            bool packRight = rightNext != size || (rows > 2 * most && cols * deepest * size > DirectBytes);
            // Rows in C order are read where they are, however many panels read them; others touch a line of the cache for every depth, and a
            // copy pays from eight panels on.
            bool packLeft = cols >= 8 * width && (leftNext != size || Collides(leftRow));
            long rightBytes = packRight ? (cols + group - 1) / group * 32 * deepest : tail != 0 ? 32L * deepest : 0;
            rightBytes = (rightBytes + 63) & ~63L;
            long bytes = rightBytes + (packLeft ? (long)Math.Min(block, rows) * deepest * size : 0);
            byte* heap = null, copies, tile = stackalloc byte[DirectILKernelGenerator.ProductPanelRows * 32];
            // The tile's spare columns go through the kernel too: what the stack held there could be numbers that slow the processor down.
            if (tail != 0)
                new UnmanagedSpan<byte>(tile, DirectILKernelGenerator.ProductPanelRows * 32).Clear();
            if (bytes <= PanelStackBytes)
            {
                byte* stack = stackalloc byte[(int)bytes + 64];
                copies = (byte*)(((nuint)stack + 63) & ~(nuint)63);
            }
            else
                copies = heap = (byte*)NativeMemory.AlignedAlloc((nuint)bytes, 64);
            byte* leftCopy = copies + rightBytes;

            try
            {
                for (long k = 0; k < depth; k += part)
                {
                    int deep = (int)Math.Min(part, depth - k);
                    byte* rightHere = right + (nint)k * rightRow;
                    if (packRight)
                    {
                        for (long j = 0; j < cols;)
                        {
                            Panel(j, out _, out _, out int columns, out int filled);
                            PackColumns(rightHere + (nint)j * rightNext, rightRow, rightNext, copies + (nint)j * deep * size, columns, filled, deep, size);
                            j += columns;
                        }
                    }
                    else if (tail != 0)
                        PackColumns(rightHere + (nint)(cols - tail) * size, rightRow, rightNext, copies, group, tail, deep, size);

                    for (long i = 0; i < rows; i += block)
                    {
                        int high = (int)Math.Min(block, rows - i);
                        byte* leftHere = left + (nint)i * leftRow + (nint)k * leftNext;
                        if (packLeft)
                            for (int r = 0, taken; r < high; r += taken)
                            {
                                taken = TileRows(high - r, most);
                                PackRows(leftHere + r * leftRow, leftRow, leftNext, leftCopy + (nint)r * deep * size, taken, deep, size);
                            }

                        for (long j = 0; j < cols;)
                        {
                            bool fused = Panel(j, out int panelBits, out int registers, out int columns, out int filled);
                            byte* panel = rightHere + (nint)j * size;
                            nint panelNext = rightRow;
                            if (packRight || filled < columns)
                            {
                                panel = packRight ? copies + (nint)j * deep * size : copies;
                                panelNext = columns * size;
                            }

                            for (int r = 0, taken; r < high; r += taken)
                            {
                                taken = TileRows(high - r, most);
                                ProductPanel kernel = DirectILKernelGenerator.GetProductPanel(single, panelBits, registers, taken, fused);
                                byte* rowsHere = packLeft ? leftCopy + (nint)r * deep * size : leftHere + r * leftRow;
                                nint row = packLeft ? size : leftRow, next = packLeft ? taken * size : leftNext;
                                byte* to = result + (nint)(i + r) * resultRow + (nint)j * size;
                                if (filled == columns)
                                {
                                    kernel(rowsHere, row, next, panel, panelNext, to, resultRow, deep);
                                    continue;
                                }

                                // The result has no room for a whole group here: the kernel gets a tile of its own.
                                for (int t = 0; t < taken; t++)
                                    CopyRow(to + t * resultRow, tile + t * 32, filled * size);
                                kernel(rowsHere, row, next, panel, panelNext, tile, 32, deep);
                                for (int t = 0; t < taken; t++)
                                    CopyRow(tile + t * 32, to + t * resultRow, filled * size);
                            }

                            j += columns;
                        }

                        // An infinity or a NaN stays one to the end of its sum, so the last part of the depth shows all of them. The first part
                        // shows nearly all that come from the operands, before the time for the others is spent.
                        if ((k == 0 || k + deep == depth) && !(single
                                ? IsFinite((float*)(result + (nint)i * resultRow), high * cols, wide)
                                : IsFinite((double*)(result + (nint)i * resultRow), high * cols, wide)))
                            return false;
                    }
                }
            }
            finally
            {
                if (heap != null)
                    NativeMemory.AlignedFree(heap);
            }

            PanelRuns++;
            return true;

            // The panel that starts at a column: the widest that the columns of its kind still fill.
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            bool Panel(long j, out int panelBits, out int registers, out int columns, out int filled)
            {
                bool whole = j < fusedCols;
                long remaining = (whole ? fusedCols : cols) - j;
                (panelBits, registers, columns) = remaining >= width ? (bits, 2, width) : remaining >= lanes ? (bits, 1, lanes) : (256, 1, group);
                filled = (int)Math.Min(columns, remaining);
                return whole;
            }
        }

        /// <summary>How many rows the next tile takes: as many as the registers hold, but the last two share what is left, since one row alone
        ///     takes nearly as long as four.</summary>
        /// <param name="left">Rows that are still to do.</param>
        /// <param name="most">Rows that the registers hold.</param>
        /// <returns>1 to <paramref name="most"/>.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static int TileRows(int left, int most) => left <= most ? left : left < 2 * most ? (left + 1) / 2 : most;

        /// <summary>
        ///     Whether a stride puts what lies that far apart into the same few places of the first-level cache, which holds eight lines a
        ///     place: near a multiple of 2 KB. The rows of a tile then push each other out, and a copy of them is cheaper.
        /// </summary>
        /// <param name="step">The stride in bytes.</param>
        /// <returns>True for a multiple of 2,048, give or take two cache lines; false for strides below that.</returns>
        private static bool Collides(nint step) => step is >= 1920 or <= -1920 && ((step + 128) & 2047) <= 256;

        /// <summary>Copies one panel of the right operand, the columns of each depth side by side.</summary>
        /// <param name="right">Element (depth 0, column 0) of the panel in the operand.</param>
        /// <param name="rightRow">Signed bytes from one depth to the next.</param>
        /// <param name="rightNext">Signed bytes from one column to the next.</param>
        /// <param name="to">Where the copy goes: <paramref name="depth"/> x <paramref name="columns"/> adjacent elements.</param>
        /// <param name="columns">Columns of the panel.</param>
        /// <param name="filled">How many of them the operand has; the others become zeros, which add nothing to their sums.</param>
        /// <param name="depth">Rows of the panel.</param>
        /// <param name="size">Bytes of an element, 4 or 8.</param>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static unsafe void PackColumns(byte* right, nint rightRow, nint rightNext, byte* to, int columns, int filled, int depth, int size)
        {
            nint row = columns * size;
            if (filled < columns)
                new UnmanagedSpan<byte>(to, row * depth).Clear();
            if (rightNext == size)
                for (int k = 0; k < depth; k++, right += rightRow, to += row)
                    CopyRow(right, to, filled * size);
            else if (rightRow == size)
                DirectILKernelGenerator.TransposeTile(right, rightNext, to, row, depth, filled, size);
            else
                CopyElements(right, rightRow, rightNext, to, row, depth, filled, size);
        }

        /// <summary>Copies the rows of one tile of the left operand, the rows' elements of each depth side by side.</summary>
        /// <param name="left">Element (row 0, depth 0) of the tile in the operand.</param>
        /// <param name="leftRow">Signed bytes from one row to the next.</param>
        /// <param name="leftNext">Signed bytes from one depth to the next.</param>
        /// <param name="to">Where the copy goes: <paramref name="depth"/> x <paramref name="rows"/> adjacent elements.</param>
        /// <param name="rows">Rows of the tile.</param>
        /// <param name="depth">Elements of a row.</param>
        /// <param name="size">Bytes of an element, 4 or 8.</param>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static unsafe void PackRows(byte* left, nint leftRow, nint leftNext, byte* to, int rows, int depth, int size)
        {
            nint row = rows * size;
            if (leftNext == size)
                DirectILKernelGenerator.TransposeTile(left, leftRow, to, row, depth, rows, size);
            else if (leftRow == size)
                for (int k = 0; k < depth; k++, left += leftNext, to += row)
                    CopyRow(left, to, rows * size);
            else
                CopyElements(left, leftNext, leftRow, to, row, depth, rows, size);
        }

        /// <summary>Copies elements that have a stride in both directions, one by one.</summary>
        /// <param name="from">The first element.</param>
        /// <param name="fromRow">Signed bytes from one row of the source to the next.</param>
        /// <param name="fromNext">Signed bytes from one element of a row to the next.</param>
        /// <param name="to">Where the first one goes; the elements of a row become adjacent.</param>
        /// <param name="toRow">Bytes from one row of the copy to the next.</param>
        /// <param name="rows">Rows to copy.</param>
        /// <param name="cols">Elements of a row.</param>
        /// <param name="size">Bytes of an element, 4 or 8.</param>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static unsafe void CopyElements(byte* from, nint fromRow, nint fromNext, byte* to, nint toRow, int rows, int cols, int size)
        {
            for (int r = 0; r < rows; r++, from += fromRow, to += toRow)
            {
                byte* at = from;
                if (size == 4)
                    for (int c = 0; c < cols; c++, at += fromNext)
                        ((uint*)to)[c] = *(uint*)at;
                else
                    for (int c = 0; c < cols; c++, at += fromNext)
                        ((ulong*)to)[c] = *(ulong*)at;
            }
        }

        /// <summary>Copies a few adjacent elements without a call.</summary>
        /// <param name="from">The first byte to read.</param>
        /// <param name="to">The first byte to write; the two must not overlap.</param>
        /// <param name="bytes">How many: a multiple of 4. Exactly these are read and written, so the last elements of a buffer are safe.</param>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static unsafe void CopyRow(byte* from, byte* to, int bytes)
        {
            int at = 0;
            for (; at <= bytes - 32; at += 32)
                Vector256.Load(from + at).Store(to + at);
            for (; at < bytes; at += 4)
                *(uint*)(to + at) = *(uint*)(from + at);
        }

        /// <summary>
        ///     Whether adjacent numbers are all finite. They are added up, which costs one instruction a register: a sum with an infinity or
        ///     a NaN in it is not finite.
        /// </summary>
        /// <typeparam name="T">float or double.</typeparam>
        /// <param name="numbers">The first number.</param>
        /// <param name="count">How many.</param>
        /// <param name="wide">Whether to use 512-bit registers.</param>
        /// <returns>False if one is not finite, and also if finite ones are so large that their sum overflows: the caller loses time then,
        ///     no result.</returns>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static unsafe bool IsFinite<T>(T* numbers, long count, bool wide) where T : unmanaged, IFloatingPointIeee754<T>
        {
            long i = 0;
            T rest = T.Zero;
            if (wide && Avx512F.IsSupported)
            {
                Vector512<T> a = Vector512<T>.Zero, b = a, c = a, d = a;
                for (int step = 4 * Vector512<T>.Count; i <= count - step; i += step)
                {
                    a += Vector512.Load(numbers + i);
                    b += Vector512.Load(numbers + i + Vector512<T>.Count);
                    c += Vector512.Load(numbers + i + 2 * Vector512<T>.Count);
                    d += Vector512.Load(numbers + i + 3 * Vector512<T>.Count);
                }

                rest = Vector512.Sum(a + b + (c + d));
            }

            Vector256<T> e = Vector256<T>.Zero, f = e, g = e, h = e;
            for (int step = 4 * Vector256<T>.Count; i <= count - step; i += step)
            {
                e += Vector256.Load(numbers + i);
                f += Vector256.Load(numbers + i + Vector256<T>.Count);
                g += Vector256.Load(numbers + i + 2 * Vector256<T>.Count);
                h += Vector256.Load(numbers + i + 3 * Vector256<T>.Count);
            }

            rest += Vector256.Sum(e + f + (g + h));
            for (; i < count; i++)
                rest += numbers[i];
            return T.IsFinite(rest);
        }
    }
}
