using System;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

// =============================================================================
// Default.Reduction.ArgAxis.Rows.cs — argmax and argmin of short rows side by side, and of the columns of a narrow matrix
// =============================================================================
//
// The class of a sample is the argmax of ten scores: many rows, each too short for a vector loop of its own, which costs 30 ns before it has
// compared anything. Eight rows of 4-byte elements (four of 8 bytes) are transposed instead, a square at a time: then a vector holds one
// column of all of them, one comparison per column decides for eight rows, and the column's number goes where it was better.
//
// The other way round, along the first axis of a narrow matrix, a vector should hold a row, and a row is too short. There as many rows as
// make two kilobytes are folded as one row, and each column's winners are compared at the end. Equal values go to the smaller index, whichever
// lane found it.
//
// The rule is the one of the other loops (IArgRule), in its vector form: strictly better, the first NaN of floats wins. Nothing is left to
// decide by the order, so there is no way back to another loop.
// =============================================================================

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        /// <summary>
        ///     Test hook: true leaves short rows and narrow matrices to the older loops on the current thread. The answers are the same, so a
        ///     test needs both to compare.
        /// </summary>
        [ThreadStatic] internal static bool DisableArgRowsSideBySide;

        /// <summary>Test hook: how many calls took short rows side by side, or several rows as one, on the current thread.</summary>
        [ThreadStatic] internal static int ArgRowsSideBySideRuns;

        /// <summary>
        ///     Whether rows of a length are folded side by side.
        /// </summary>
        /// <typeparam name="T">The element type.</typeparam>
        /// <param name="length">The elements of a row, at least 2.</param>
        /// <returns>True for elements of 4 and 8 bytes with AVX2, up to the length from which a vector loop along the row is as fast.</returns>
        private static unsafe bool FoldsRowsSideBySide<T>(long length) where T : unmanaged
            => Avx2.IsSupported && !DisableArgRowsSideBySide && (sizeof(T) == 4 ? length <= 128 : sizeof(T) == 8 && length <= 64);

        /// <summary>The <see cref="AxisArgMode.Rows"/> walk for short rows: a vector of rows at a time.</summary>
        /// <typeparam name="T">The element type, of 4 or 8 bytes.</typeparam>
        /// <typeparam name="TRule">The selection rule.</typeparam>
        /// <param name="p">The call's plan.</param>
        /// <param name="source">The first element of the first row.</param>
        /// <param name="dst">Receives an index per row, in the plan's order.</param>
        [SkipLocalsInit]
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static unsafe void FoldRowsSideBySide<T, TRule>(in AxisArgPlan p, T* source, long* dst) where T : unmanaged where TRule : struct, IArgRule<T>
        {
            int side = Vector256<T>.Count;
            T** rows = stackalloc T*[8];
            long* some = stackalloc long[8];
            var cur = new AxisArgCursor(p);
            // The rows of a matrix are one step apart; following the cursor through them costs more than comparing ten elements.
            bool even = p.OuterCount == 1;
            long step = even ? p.OuterIn[0] : 0;
            for (long t = 0; t < p.OuterTotal; t += side)
            {
                int held = (int)Math.Min(side, p.OuterTotal - t);
                if (even)
                    for (int k = 0; k < held; k++)
                        rows[k] = source + (t + k) * step;
                else
                    for (int k = 0; k < held; k++)
                    {
                        rows[k] = source + cur.In;
                        cur.Advance();
                    }

                // The last group may be short: its last row again, whose answers nobody reads.
                for (int k = held; k < side; k++)
                    rows[k] = rows[held - 1];
                long* to = held == side ? dst + t : some;
                if (sizeof(T) == 4)
                    FoldEightRows<T, TRule>(rows, (int)p.AxisLength, to);
                else
                    FoldFourRows<T, TRule>(rows, (int)p.AxisLength, to);
                for (int k = 0; held < side && k < held; k++)
                    dst[t + k] = some[k];
            }

            ArgRowsSideBySideRuns++;
        }

        /// <summary>The index of the extreme of each of eight rows of 4-byte elements.</summary>
        /// <typeparam name="T">The element type.</typeparam>
        /// <typeparam name="TRule">The selection rule.</typeparam>
        /// <param name="rows">The rows.</param>
        /// <param name="length">Their elements, at least 2.</param>
        /// <param name="indices">Receives eight indices.</param>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static unsafe void FoldEightRows<T, TRule>(T** rows, int length, long* indices) where T : unmanaged where TRule : struct, IArgRule<T>
        {
            Vector256<T> best = default;
            Vector256<uint> index = Vector256<uint>.Zero;
            for (int at = 0; at < length; at += 8)
            {
                // The last square ends with the row: it meets some columns twice, and none of them is better than itself.
                int from = length >= 8 ? Math.Min(at, length - 8) : 0;
                Vector256<float> a = Load4(rows[0] + from, length), b = Load4(rows[1] + from, length), c = Load4(rows[2] + from, length), d = Load4(rows[3] + from, length);
                Vector256<float> e = Load4(rows[4] + from, length), f = Load4(rows[5] + from, length), g = Load4(rows[6] + from, length), h = Load4(rows[7] + from, length);
                // Rows to columns, in steps of two, four and eight.
                Vector256<double> ab0 = Avx.UnpackLow(a, b).AsDouble(), ab1 = Avx.UnpackHigh(a, b).AsDouble(), cd0 = Avx.UnpackLow(c, d).AsDouble(), cd1 = Avx.UnpackHigh(c, d).AsDouble();
                Vector256<double> ef0 = Avx.UnpackLow(e, f).AsDouble(), ef1 = Avx.UnpackHigh(e, f).AsDouble(), gh0 = Avx.UnpackLow(g, h).AsDouble(), gh1 = Avx.UnpackHigh(g, h).AsDouble();
                Vector256<double> t0 = Avx.UnpackLow(ab0, cd0), t1 = Avx.UnpackHigh(ab0, cd0), t2 = Avx.UnpackLow(ab1, cd1), t3 = Avx.UnpackHigh(ab1, cd1);
                Vector256<double> u0 = Avx.UnpackLow(ef0, gh0), u1 = Avx.UnpackHigh(ef0, gh0), u2 = Avx.UnpackLow(ef1, gh1), u3 = Avx.UnpackHigh(ef1, gh1);
                Vector256<uint> number = Vector256.Create((uint)from);
                Vector256<T> column = Avx.Permute2x128(t0, u0, 0x20).As<double, T>();
                if (at == 0)
                    best = column;
                else
                    Take<T, TRule>(column, number, ref best, ref index);
                Take<T, TRule>(Avx.Permute2x128(t1, u1, 0x20).As<double, T>(), number += Vector256<uint>.One, ref best, ref index);
                Take<T, TRule>(Avx.Permute2x128(t2, u2, 0x20).As<double, T>(), number += Vector256<uint>.One, ref best, ref index);
                Take<T, TRule>(Avx.Permute2x128(t3, u3, 0x20).As<double, T>(), number += Vector256<uint>.One, ref best, ref index);
                Take<T, TRule>(Avx.Permute2x128(t0, u0, 0x31).As<double, T>(), number += Vector256<uint>.One, ref best, ref index);
                Take<T, TRule>(Avx.Permute2x128(t1, u1, 0x31).As<double, T>(), number += Vector256<uint>.One, ref best, ref index);
                Take<T, TRule>(Avx.Permute2x128(t2, u2, 0x31).As<double, T>(), number += Vector256<uint>.One, ref best, ref index);
                Take<T, TRule>(Avx.Permute2x128(t3, u3, 0x31).As<double, T>(), number += Vector256<uint>.One, ref best, ref index);
            }

            Avx2.ConvertToVector256Int64(index.GetLower()).Store(indices);
            Avx2.ConvertToVector256Int64(index.GetUpper()).Store(indices + 4);
        }

        /// <summary>The index of the extreme of each of four rows of 8-byte elements.</summary>
        /// <typeparam name="T">The element type.</typeparam>
        /// <typeparam name="TRule">The selection rule.</typeparam>
        /// <param name="rows">The rows.</param>
        /// <param name="length">Their elements, at least 2.</param>
        /// <param name="indices">Receives four indices.</param>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static unsafe void FoldFourRows<T, TRule>(T** rows, int length, long* indices) where T : unmanaged where TRule : struct, IArgRule<T>
        {
            Vector256<T> best = default;
            Vector256<ulong> index = Vector256<ulong>.Zero;
            for (int at = 0; at < length; at += 4)
            {
                int from = length >= 4 ? Math.Min(at, length - 4) : 0;
                Vector256<double> a = Load8(rows[0] + from, length), b = Load8(rows[1] + from, length), c = Load8(rows[2] + from, length), d = Load8(rows[3] + from, length);
                Vector256<double> t0 = Avx.UnpackLow(a, b), t1 = Avx.UnpackHigh(a, b), u0 = Avx.UnpackLow(c, d), u1 = Avx.UnpackHigh(c, d);
                Vector256<ulong> number = Vector256.Create((ulong)from);
                Vector256<T> column = Avx.Permute2x128(t0, u0, 0x20).As<double, T>();
                if (at == 0)
                    best = column;
                else
                    Take<T, TRule>(column, number, ref best, ref index);
                Take<T, TRule>(Avx.Permute2x128(t1, u1, 0x20).As<double, T>(), number += Vector256<ulong>.One, ref best, ref index);
                Take<T, TRule>(Avx.Permute2x128(t0, u0, 0x31).As<double, T>(), number += Vector256<ulong>.One, ref best, ref index);
                Take<T, TRule>(Avx.Permute2x128(t1, u1, 0x31).As<double, T>(), number += Vector256<ulong>.One, ref best, ref index);
            }

            index.AsInt64().Store(indices);
        }

        /// <summary>Puts a column in the place of the best so far, in the rows where it is better.</summary>
        /// <typeparam name="T">The element type.</typeparam>
        /// <typeparam name="TRule">The selection rule.</typeparam>
        /// <param name="column">The column's elements.</param>
        /// <param name="number">Its number, in every lane.</param>
        /// <param name="best">The best elements so far.</param>
        /// <param name="index">Their columns.</param>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void Take<T, TRule>(Vector256<T> column, Vector256<uint> number, ref Vector256<T> best, ref Vector256<uint> index)
            where T : unmanaged where TRule : struct, IArgRule<T>
        {
            Vector256<T> better = TRule.BetterMask(column, best);
            best = Avx.BlendVariable(best.AsSingle(), column.AsSingle(), better.AsSingle()).As<float, T>();
            index = Avx.BlendVariable(index.AsSingle(), number.AsSingle(), better.AsSingle()).AsUInt32();
        }

        /// <summary><see cref="Take{T,TRule}(Vector256{T}, Vector256{uint}, ref Vector256{T}, ref Vector256{uint})"/> for 8-byte elements.</summary>
        /// <typeparam name="T">The element type.</typeparam>
        /// <typeparam name="TRule">The selection rule.</typeparam>
        /// <param name="column">The column's elements.</param>
        /// <param name="number">Its number, in every lane.</param>
        /// <param name="best">The best elements so far.</param>
        /// <param name="index">Their columns.</param>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void Take<T, TRule>(Vector256<T> column, Vector256<ulong> number, ref Vector256<T> best, ref Vector256<ulong> index)
            where T : unmanaged where TRule : struct, IArgRule<T>
        {
            Vector256<T> better = TRule.BetterMask(column, best);
            best = Avx.BlendVariable(best.AsDouble(), column.AsDouble(), better.AsDouble()).As<double, T>();
            index = Avx.BlendVariable(index.AsDouble(), number.AsDouble(), better.AsDouble()).AsUInt64();
        }

        /// <summary>Eight elements of a row, or a shorter row with its first element in the places behind it: that is never better.</summary>
        /// <typeparam name="T">The element type, of 4 bytes.</typeparam>
        /// <param name="row">The first element.</param>
        /// <param name="length">The elements of the whole row; fewer than eight are all that is read.</param>
        /// <returns>The elements as float32 bits.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static unsafe Vector256<float> Load4<T>(T* row, int length) where T : unmanaged
        {
            if (length >= 8)
                return Avx.LoadVector256((float*)row);
            Vector256<float> there = NumPyRowReduce.Lanes(length);
            return Avx.BlendVariable(Avx.BroadcastScalarToVector256((float*)row), Avx.MaskLoad((float*)row, there), there);
        }

        /// <summary><see cref="Load4{T}"/> for four elements of 8 bytes.</summary>
        /// <typeparam name="T">The element type, of 8 bytes.</typeparam>
        /// <param name="row">The first element.</param>
        /// <param name="length">The elements of the whole row.</param>
        /// <returns>The elements as float64 bits.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static unsafe Vector256<double> Load8<T>(T* row, int length) where T : unmanaged
        {
            if (length >= 4)
                return Avx.LoadVector256((double*)row);
            Vector256<double> there = NumPyRowReduce.LanesF64(length);
            return Avx.BlendVariable(Avx.BroadcastScalarToVector256((double*)row), Avx.MaskLoad((double*)row, there), there);
        }

        /// <summary>
        ///     The <see cref="AxisArgMode.Slab"/> fold of a dense matrix with narrow rows: several rows as one.
        /// </summary>
        /// <typeparam name="T">The element type.</typeparam>
        /// <typeparam name="TRule">The selection rule.</typeparam>
        /// <param name="x">Element (0, 0).</param>
        /// <param name="rows">The rows.</param>
        /// <param name="columns">The columns.</param>
        /// <param name="indices">Receives the row of each column's extreme, side by side.</param>
        /// <param name="best">Room for the running values: <see cref="AxisArgScratchBytes"/>.</param>
        /// <returns>False, with nothing written, for rows of 64 bytes and more and for few rows.</returns>
        [SkipLocalsInit]
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static unsafe bool FoldGroupedRows<T, TRule>(T* x, long rows, long columns, long* indices, T* best) where T : unmanaged where TRule : struct, IArgRule<T>
        {
            // At most 512 lanes: each has an index of 8 bytes besides its value.
            long group = columns * sizeof(T) < 64 ? Math.Min(2048 / sizeof(T), 512) / columns : 0;
            if (group < 2 || rows < 4 * group || DisableArgRowsSideBySide)
                return false;
            long wide = group * columns, many = rows / group;
            long* where = stackalloc long[512];
            FoldSlabChunk<T, TRule>(x, wide, many, 1, (int)wide, where, 1, best);
            for (long c = 0; c < columns; c++)
            {
                // A lane's index counts groups; its row is that many groups and its own place further. The first lane needn't have the first
                // of equal values.
                T value = best[c];
                long index = where[c] * group;
                for (long g = 1; g < group; g++)
                {
                    T one = best[g * columns + c];
                    long at = where[g * columns + c] * group + g;
                    if (TRule.Better(one, value) || at < index && !TRule.Better(value, one))
                        (value, index) = (one, at);
                }

                // The rows that fill no group come last, so they have to be better.
                for (long r = many * group; r < rows; r++)
                    if (TRule.Better(x[r * columns + c], value))
                        (value, index) = (x[r * columns + c], r);
                indices[c] = index;
            }

            ArgRowsSideBySideRuns++;
            return true;
        }
    }
}
