using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using NumSharp.Backends.Kernels;

// =============================================================================
// NumPySlabReduce.cs — the sum of many rows of a few columns, the columns' sums kept in registers
// =============================================================================
//
// WHY THIS EXISTS
// ---------------
// Samples lie in rows and their features in columns, and `x.sum(axis=0)` adds a hundred thousand rows of ten numbers. The loop that serves
// a slab adds one row to the result at a time, which is right for a row of a thousand numbers; for ten of them it is a call, a load and a
// store of the result around two additions, 19 ns a row. Here the sums of all columns stay in registers from the first row to the last,
// and a row takes as long as one addition, 1.5 ns.
//
// THE SAME BITS
// -------------
// * NumPy's iterator has the reduced axis outside of the columns, so its loop is the elementwise one: `out[c] = out[c] + x[r, c]`, row
//   after row from +0. So is this one. Which registers hold the sums changes nothing, and neither does it to add a column twice, in two
//   sums of its own, where the last register overlaps the one before.
// * Which of two NaNs an addition keeps depends on the order of the instruction's operands, in NumPy's loop on the place in the row besides
//   (DirectILKernelGenerator.NaNOperandOrder.cs). So a result with a NaN is left to the routes that have that order.
//
// Integers may be added in any order, wrapping as they do. For them several rows are taken together as one wide row, which the widening
// kernels of any slab serve, and the sums of the group's rows are added at the end (SumOfGroupedRows).
// =============================================================================

namespace NumSharp.Backends
{
    /// <summary>
    ///     The sum along an axis whose elements lie further apart than a few kept ones that lie side by side: <c>np.sum(x, axis=0)</c> of a
    ///     narrow matrix, and what <c>np.mean</c>, <c>np.var</c> and <c>np.std</c> make of it.
    /// </summary>
    /// <remarks>Needs AVX for the float32 and float64 sums. Where a method doesn't serve a layout, a dtype or a processor, it returns false
    ///     and has written nothing, so the caller's own route stands behind it.</remarks>
    internal static unsafe class NumPySlabReduce
    {
        /// <summary>
        ///     Test hook: on the current thread, reductions keep the routes they have without this file. Both must give the same bytes, so a
        ///     test can compare them.
        /// </summary>
        [ThreadStatic] internal static bool Disabled;

        /// <summary>Test hook: how many reductions were computed here on the current thread; nothing else shows which route ran.</summary>
        [ThreadStatic] internal static int Runs;

        /// <summary>The widest row, in bytes. The loop that adds a row at a time catches up at about four times this width.</summary>
        internal const int MostBytes = 1024;

        /// <summary>The fewest rows that are worth setting the registers up.</summary>
        private const int FewestRows = 6;

        /// <summary>The rows that are added before the next columns are looked at: they stay in the first-level cache meanwhile.</summary>
        private const int Block = 32;

        /// <summary>
        ///     Adds the rows of a float32 or float64 array along its reduced axes into a fresh result: the additions of NumPy's
        ///     <c>add.reduce</c>.
        /// </summary>
        /// <param name="operand">The array, in any layout.</param>
        /// <param name="result">A result of the same dtype. It need not be initialized; what it holds when this returns false is to be
        ///     overwritten.</param>
        /// <param name="reduced">Per axis of the operand, whether it is reduced. Several reduced axes are served when they lie behind each
        ///     other like one: the pixels of an image.</param>
        /// <param name="keepdims">Whether the result has the reduced axes too, with length 1.</param>
        /// <returns>False when the kept axes inside the reduced ones are not one dense run of 2 to <see cref="MostBytes"/> bytes' worth of
        ///     elements, for a reversed or repeated axis, few rows, another dtype, a sum that is NaN, and without AVX.</returns>
        /// <remarks>The rows are read through their address, which keeps no array from being collected. The caller has to: by using both arrays
        ///     afterwards, or in a scope of its own.</remarks>
        internal static bool TrySum(NDArray operand, NDArray result, ReadOnlySpan<bool> reduced, bool keepdims)
        {
            if (Disabled || !Avx.IsSupported || operand.size == 0)
                return false;
            return operand.GetTypeCode switch
            {
                NPTypeCode.Single => TrySum<float>(operand, result, reduced, keepdims),
                NPTypeCode.Double => TrySum<double>(operand, result, reduced, keepdims),
                _ => false
            };
        }

        /// <summary><see cref="TrySum(NDArray, NDArray, ReadOnlySpan{bool}, bool)"/> for one dtype.</summary>
        /// <typeparam name="T">float or double.</typeparam>
        /// <param name="operand">The array.</param>
        /// <param name="result">The result.</param>
        /// <param name="reduced">Per axis, whether it is reduced.</param>
        /// <param name="keepdims">Whether the result has the reduced axes.</param>
        /// <returns>False when the layout isn't served or a sum is NaN.</returns>
        private static bool TrySum<T>(NDArray operand, NDArray result, ReadOnlySpan<bool> reduced, bool keepdims) where T : unmanaged, IBinaryFloatingPointIeee754<T>
        {
            Shape from = operand.Shape, into = result.Shape;
            long[] dims = from.dimensions, steps = from.strides, places = into.strides;
            int most = dims.Length, outer = 0, open = 0, more = 0;

            // The reduced axes as one: the innermost of them, and each that goes on where the ones inside it end.
            long rows = 1, step = 0;
            for (int d = 0; d < most; d++)
                if (reduced[d] && dims[d] > 1)
                {
                    more++;
                    if (step == 0 || steps[d] < step)
                        step = steps[d];
                }

            if (step < 2)
                return false;   // dense rows (NumPyRowReduce.cs), a reversed or a repeated axis
            for (; more > 0; more--)
            {
                int next = most - 1;
                while (next >= 0 && !(reduced[next] && dims[next] > 1 && steps[next] == step * rows))
                    next--;
                if (next < 0)
                    return false;
                rows *= dims[next];
            }

            if (rows < FewestRows)
                return false;

            // The kept axes that lie inside a row have to be one run, in the operand and in the result; the others are walked around it.
            long* length = stackalloc long[5 * most], jump = length + most, place = jump + most, at = place + most, into1 = at + most;
            for (int d = 0, k = 0; d < most; d++)
            {
                // Each axis' stride in the result, which has only the kept ones without keepdims.
                into1[d] = keepdims || !reduced[d] ? places[k++] : 0;
                if (reduced[d] || dims[d] <= 1)
                    continue;
                if (steps[d] <= 0)
                    return false;
                if (steps[d] < step)
                {
                    open++;
                    continue;
                }

                if (steps[d] < step * rows)
                    return false;   // between the reduced axes
                (length[outer], jump[outer], place[outer], at[outer]) = (dims[d], steps[d], into1[d], 0);
                outer++;
            }

            long columns = 1;
            for (; open > 0; open--)
            {
                int next = most - 1;
                while (next >= 0 && (reduced[next] || dims[next] <= 1 || steps[next] != columns || into1[next] != columns))
                    next--;
                if (next < 0)
                    return false;
                columns *= dims[next];
            }

            if (columns < 2 || columns * sizeof(T) > MostBytes || step < columns)
                return false;

            T* x = (T*)operand.Address + from.offset, sums = (T*)result.Address + into.offset;
            while (true)
            {
                if (!Sum(x, rows, step, (int)columns, sums))
                    return false;
                int d = outer - 1;
                for (; d >= 0; d--)
                {
                    x += jump[d];
                    sums += place[d];
                    if (++at[d] < length[d])
                        break;
                    x -= length[d] * jump[d];
                    sums -= length[d] * place[d];
                    at[d] = 0;
                }

                if (d < 0)
                    break;
            }

            Runs++;
            return true;
        }

        /// <summary>Adds rows of a few columns, from +0.</summary>
        /// <typeparam name="T">float or double.</typeparam>
        /// <param name="x">Element (0, 0).</param>
        /// <param name="rows">The rows, at least 1.</param>
        /// <param name="step">Elements from one row to the next, at least <paramref name="columns"/>.</param>
        /// <param name="columns">The columns: 2 to <see cref="MostBytes"/> bytes' worth.</param>
        /// <param name="sums">Receives a sum per column, side by side.</param>
        /// <returns>False when a sum is NaN: which one is for a loop with NumPy's order of operands to say.</returns>
        [SkipLocalsInit]
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        internal static bool Sum<T>(T* x, long rows, long step, int columns, T* sums) where T : unmanaged, IBinaryFloatingPointIeee754<T>
        {
            // The widest register that the columns fill; the last one overlaps the one before, so no number outside the row is read.
            if (columns >= Vector256<T>.Count)
                Sum<T, Whole<T>>(x, rows, step, columns, sums);
            else if (columns >= Vector128<T>.Count)
                Sum<T, Half<T>>(x, rows, step, columns, sums);
            else
                Sum<T, Pair<T>>(x, rows, step, columns, sums);

            for (int c = 0; c < columns; c++)
                if (T.IsNaN(sums[c]))
                    return false;
            return true;
        }

        /// <summary><see cref="Sum{T}"/> with registers of one width.</summary>
        /// <typeparam name="T">float or double.</typeparam>
        /// <typeparam name="TRun">How many columns a register takes, and how it is loaded.</typeparam>
        /// <param name="x">Element (0, 0).</param>
        /// <param name="rows">The rows.</param>
        /// <param name="step">Elements from one row to the next.</param>
        /// <param name="columns">The columns, at least as many as a register takes.</param>
        /// <param name="sums">Receives the sums.</param>
        [SkipLocalsInit]
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static void Sum<T, TRun>(T* x, long rows, long step, int columns, T* sums) where T : unmanaged where TRun : struct, IRun<T>
        {
            int registers = (columns + TRun.Count - 1) / TRun.Count, wide = Vector256<T>.Count;
            // A register has a place of its own here, also the last one: its columns are partly the ones of the register before.
            T* held = stackalloc T[MostBytes / sizeof(T) + 2 * Vector256<T>.Count];
            for (int v = 0; v < registers; v++)
                Vector256<T>.Zero.Store(held + v * wide);
            for (long row = 0; row < rows; row += Block, x += Block * step)
            {
                int some = (int)Math.Min(Block, rows - row);
                for (int v = 0, taken; v < registers; v += taken)
                {
                    int left = registers - v;
                    taken = left >= 8 ? 8 : left >= 4 ? 4 : left;
                    int last = v + taken == registers ? columns - TRun.Count - v * TRun.Count : (taken - 1) * TRun.Count;
                    AddRows<T, TRun>(x + v * TRun.Count, some, step, taken, last, held + v * wide);
                }
            }

            for (int v = 0; v < registers - 1; v++)
                TRun.Store(Vector256.Load(held + v * wide), sums + v * TRun.Count);
            TRun.Store(Vector256.Load(held + (registers - 1) * wide), sums + columns - TRun.Count);
        }

        /// <summary>Adds a few rows into one to four registers, or eight.</summary>
        /// <typeparam name="T">float or double.</typeparam>
        /// <typeparam name="TRun">How a register is loaded.</typeparam>
        /// <param name="x">The first column of the first register in the first row.</param>
        /// <param name="rows">The rows.</param>
        /// <param name="step">Elements from one row to the next.</param>
        /// <param name="registers">1, 2, 3, 4 or 8. The first ones take neighbouring columns.</param>
        /// <param name="last">Where the last register's columns begin, counted from <paramref name="x"/>.</param>
        /// <param name="held">The sums so far, a whole vector for each register; receives the new ones.</param>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static void AddRows<T, TRun>(T* x, int rows, long step, int registers, int last, T* held) where T : unmanaged where TRun : struct, IRun<T>
        {
            int wide = Vector256<T>.Count, run = TRun.Count;
            Vector256<T> a = Vector256.Load(held);
            if (registers == 1)
            {
                for (; rows > 0; rows--, x += step)
                    a += TRun.Load(x + last);
                a.Store(held);
                return;
            }

            Vector256<T> b = Vector256.Load(held + wide);
            if (registers == 2)
            {
                for (; rows > 0; rows--, x += step)
                {
                    a += TRun.Load(x);
                    b += TRun.Load(x + last);
                }

                a.Store(held);
                b.Store(held + wide);
                return;
            }

            Vector256<T> c = Vector256.Load(held + 2 * wide);
            if (registers == 3)
            {
                for (; rows > 0; rows--, x += step)
                {
                    a += TRun.Load(x);
                    b += TRun.Load(x + run);
                    c += TRun.Load(x + last);
                }

                a.Store(held);
                b.Store(held + wide);
                c.Store(held + 2 * wide);
                return;
            }

            Vector256<T> d = Vector256.Load(held + 3 * wide);
            if (registers == 4)
            {
                for (; rows > 0; rows--, x += step)
                {
                    a += TRun.Load(x);
                    b += TRun.Load(x + run);
                    c += TRun.Load(x + 2 * run);
                    d += TRun.Load(x + last);
                }
            }
            else
            {
                Vector256<T> e = Vector256.Load(held + 4 * wide), f = Vector256.Load(held + 5 * wide), g = Vector256.Load(held + 6 * wide), h = Vector256.Load(held + 7 * wide);
                for (; rows > 0; rows--, x += step)
                {
                    a += TRun.Load(x);
                    b += TRun.Load(x + run);
                    c += TRun.Load(x + 2 * run);
                    d += TRun.Load(x + 3 * run);
                    e += TRun.Load(x + 4 * run);
                    f += TRun.Load(x + 5 * run);
                    g += TRun.Load(x + 6 * run);
                    h += TRun.Load(x + last);
                }

                e.Store(held + 4 * wide);
                f.Store(held + 5 * wide);
                g.Store(held + 6 * wide);
                h.Store(held + 7 * wide);
            }

            a.Store(held);
            b.Store(held + wide);
            c.Store(held + 2 * wide);
            d.Store(held + 3 * wide);
        }

        /// <summary>A part of a row that one register takes.</summary>
        /// <typeparam name="T">float or double.</typeparam>
        private interface IRun<T> where T : unmanaged
        {
            /// <summary>Its elements.</summary>
            static abstract int Count { get; }

            /// <summary>Loads exactly these elements.</summary>
            /// <param name="p">The first.</param>
            /// <returns>A vector that begins with them; the rest is zero.</returns>
            static abstract Vector256<T> Load(T* p);

            /// <summary>Stores exactly these elements.</summary>
            /// <param name="v">A vector that begins with them.</param>
            /// <param name="p">Where the first goes.</param>
            static abstract void Store(Vector256<T> v, T* p);
        }

        /// <summary>A whole vector: 8 float32 or 4 float64 elements.</summary>
        /// <typeparam name="T">float or double.</typeparam>
        private readonly struct Whole<T> : IRun<T> where T : unmanaged
        {
            /// <inheritdoc/>
            public static int Count => Vector256<T>.Count;

            /// <inheritdoc/>
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector256<T> Load(T* p) => Vector256.Load(p);

            /// <inheritdoc/>
            public static void Store(Vector256<T> v, T* p) => v.Store(p);
        }

        /// <summary>Half a vector: 4 float32 or 2 float64 elements.</summary>
        /// <typeparam name="T">float or double.</typeparam>
        private readonly struct Half<T> : IRun<T> where T : unmanaged
        {
            /// <inheritdoc/>
            public static int Count => Vector128<T>.Count;

            /// <inheritdoc/>
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector256<T> Load(T* p) => Vector128.Load(p).ToVector256();

            /// <inheritdoc/>
            public static void Store(Vector256<T> v, T* p) => v.GetLower().Store(p);
        }

        /// <summary>Two float32 elements; float64 has no use for it, two of them being half a vector.</summary>
        /// <typeparam name="T">float.</typeparam>
        private readonly struct Pair<T> : IRun<T> where T : unmanaged
        {
            /// <inheritdoc/>
            public static int Count => 2;

            /// <inheritdoc/>
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector256<T> Load(T* p) => Vector128.CreateScalar(*(ulong*)p).As<ulong, T>().ToVector256();

            /// <inheritdoc/>
            public static void Store(Vector256<T> v, T* p) => *(ulong*)p = v.AsUInt64().ToScalar();
        }

        // -----------------------------------------------------------------------------------------------------------------------------------
        // Integers
        // -----------------------------------------------------------------------------------------------------------------------------------

        /// <summary>The elements of a wide row that several narrow ones make. Its sums are 8 bytes each, a quarter of a first-level cache.</summary>
        private const int WideRow = 1024;

        /// <summary>
        ///     Whether a sum along an axis is one of dense rows of a few columns, for <see cref="SumOfGroupedRows"/>.
        /// </summary>
        /// <param name="shape">The operand's shape, not empty.</param>
        /// <param name="axis">The reduced axis.</param>
        /// <param name="columns">Receives the kept elements of a row.</param>
        /// <returns>False for a layout that isn't dense in C or Fortran order with the reduced axis outermost, for wide rows, which the kernels
        ///     serve well themselves, and for few numbers.</returns>
        internal static bool HasNarrowDenseRows(in Shape shape, int axis, out long columns)
        {
            long rows = shape.dimensions[axis];
            columns = rows == 0 ? 0 : shape.size / rows;
            // Dense, and nothing lies further apart than the reduced axis' elements: then the others make up the row.
            return !Disabled && columns is >= 1 and <= 64 && rows >= 2 * WideRow / columns && shape.strides[axis] == columns
                   && (shape.IsContiguous || shape.IsFContiguous);
        }

        /// <summary>
        ///     Sums dense rows of a few integers with a kernel for wide slabs: groups of rows as one row each, then the sums within a group.
        /// </summary>
        /// <param name="kernel">The kernel that sums along the first of two axes, from the operand's dtype into the result's.</param>
        /// <param name="x">The first element.</param>
        /// <param name="size">Bytes of an operand's element.</param>
        /// <param name="rows">The rows, at least two groups.</param>
        /// <param name="columns">The columns, 1 to 64.</param>
        /// <param name="sums">Receives a sum per column, side by side, 8 bytes each.</param>
        /// <param name="inexact">Whether the sums are float64: right only where every partial sum is an integer that float64 holds.</param>
        [SkipLocalsInit]
        internal static void SumOfGroupedRows(AxisReductionKernel kernel, byte* x, int size, long rows, long columns, byte* sums, bool inexact)
        {
            long group = WideRow / columns, wide = group * columns, many = rows / group, rest = rows - many * group;
            long* dims = stackalloc long[2], steps = stackalloc long[2], places = stackalloc long[1];
            byte* parts = stackalloc byte[WideRow * 8];
            (dims[0], dims[1], steps[0], steps[1], places[0]) = (many, wide, wide, 1, 1);
            kernel(x, parts, steps, dims, places, 0, many, 2, wide);
            if (rest > 0)
            {
                (dims[0], dims[1], steps[0]) = (rest, columns, columns);
                kernel(x + many * wide * size, sums, steps, dims, places, 0, rest, 2, columns);
            }
            else
                new Span<byte>(sums, (int)columns * 8).Clear();

            for (long g = 0; g < group; g++)
                for (long c = 0; c < columns; c++)
                    if (inexact)
                        ((double*)sums)[c] += ((double*)parts)[g * columns + c];
                    else
                        ((long*)sums)[c] += ((long*)parts)[g * columns + c];   // two's complement: the same bits for uint64
            Runs++;
        }
    }
}
