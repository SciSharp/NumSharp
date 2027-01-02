using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

// =============================================================================
// Default.Reduction.MinMax.Rows.cs — the maximum and the minimum of many dense rows, eight rows at a time
// =============================================================================
//
// The rows of NumPyRowReduce.cs, for np.max, np.min, np.nanmax and np.nanmin. NumPy's schedule (Default.Reduction.MinMax.Exact.cs) shows in
// a result only where a comparison does not decide it: in the sign of a zero, when a row holds zeros of both signs, and in a NaN. Every
// other maximum is the same number in whatever order the elements are compared. So eight rows are compared side by side in the order that
// is fastest, and the rows whose result is a zero, and every row of a group that holds a NaN, are reduced once more, each alone, in NumPy's
// order.
//
// Rows of a FEW elements that are reduced across the rows (np.max(x, axis=0) of a narrow matrix) get their speed the other way round: as many
// of them as make two kilobytes are one row to the vectors, and the group's own rows are compared at the end. A NaN in the result, or a zero
// while the operand holds negative zeros, sends the slab back to the loop with NumPy's order.
// =============================================================================

namespace NumSharp.Backends
{
    internal static partial class NumPyMinMaxReduce
    {
        /// <summary>
        ///     The rows of <see cref="ReduceAxis{T,TLane}"/>, eight at a time, when they are float32 or float64 rows whose elements lie next to
        ///     each other: the same bits, in a tenth of the time for rows of 32 elements.
        /// </summary>
        /// <typeparam name="T">The element type.</typeparam>
        /// <typeparam name="TLane">The lane rule.</typeparam>
        /// <param name="x">Element 0 of the operand.</param>
        /// <param name="dims">Its dimensions, none of them 0.</param>
        /// <param name="xs">Its strides, in elements.</param>
        /// <param name="o">Element 0 of the result, which the operand must not overlap.</param>
        /// <param name="os">The result's strides in elements, by the operand's axes.</param>
        /// <param name="axis">The reduced axis.</param>
        /// <returns>False, with nothing written, for every other dtype and layout, and without AVX.</returns>
        /// <remarks>An operand of zeros costs both passes: every one of its rows ends in a zero.</remarks>
        private static unsafe bool TryReduceRows<T, TLane>(T* x, ReadOnlySpan<long> dims, ReadOnlySpan<long> xs, T* o, ReadOnlySpan<long> os, int axis)
            where T : unmanaged, INumber<T> where TLane : struct, ILane<T>
        {
            if (typeof(T) != typeof(float) && typeof(T) != typeof(double) || !NumPyRowReduce.IsSupported)
                return false;
            long* room = stackalloc long[4 * dims.Length];
            Span<bool> reduced = stackalloc bool[dims.Length];
            reduced.Clear();
            reduced[axis] = true;
            if (!NumPyRowReduce.RowWalk.TryStart(dims, xs, os, reduced, room, out var walk, out long length))
                return false;
            NumPyRowReduce.Run<T, RowExtremes<T, TLane>>(x, o, walk, length);
            NumPyRowReduce.Runs++;
            return true;
        }

        /// <summary>The bytes of a wide row that <see cref="TryReduceGroupedRows{T,TLane}"/> makes of narrow ones.</summary>
        private const int GroupBytes = 2048;

        /// <summary>
        ///     The extremes of the columns of a dense slab whose rows are narrow, a group of rows at a time: the same bits as one row after the
        ///     other, whose loop has a call and mostly single elements for each of them.
        /// </summary>
        /// <typeparam name="T">The element type.</typeparam>
        /// <typeparam name="TLane">The lane rule.</typeparam>
        /// <param name="o">Receives an extreme per column, side by side.</param>
        /// <param name="x">The first element; row lies behind row.</param>
        /// <param name="rows">The rows.</param>
        /// <param name="columns">The columns.</param>
        /// <returns>False for rows of 64 bytes and more, for few rows, for the rules that skip NaN, and when a result is a NaN or a zero whose
        ///     sign the order decides. What <paramref name="o"/> holds then is to be overwritten.</returns>
        private static unsafe bool TryReduceGroupedRows<T, TLane>(T* o, T* x, long rows, long columns) where T : unmanaged, INumber<T> where TLane : struct, ILane<T>
        {
            bool inexact = typeof(T) == typeof(float) || typeof(T) == typeof(double);
            long group = columns * sizeof(T) < 64 ? GroupBytes / (columns * sizeof(T)) : 0;
            if (group == 0 || rows < 4 * group || inexact && !TLane.PropagatesNaN || NumPySlabReduce.Disabled)
                return false;
            long wide = group * columns, many = rows / group, k = 1;
            T* parts = stackalloc T[GroupBytes / sizeof(T)];
            CopyRun(parts, 1, x, 1, wide);
            for (; k + SlabFuse <= many; k += SlabFuse)
                CombineRun8<T, TLane>(parts, x + k * wide, wide, wide);
            for (; k < many; k++)
                CombineRun<T, TLane>(parts, 1, x + k * wide, 1, wide);
            // The rows that fill no group begin at the first column too.
            if (rows * columns > many * wide)
                CombineRun<T, TLane>(parts, 1, x + many * wide, 1, rows * columns - many * wide);

            bool zero = false;
            for (long c = 0; c < columns; c++)
            {
                T best = parts[c];
                for (long g = 1; g < group; g++)
                    best = TLane.S(best, parts[g * columns + c]);
                if (inexact && T.IsNaN(best))
                    return false;
                zero |= T.IsZero(best);
                o[c] = best;
            }

            if (inexact && zero && HasNegativeZero(x, rows * columns))
                return false;
            NumPySlabReduce.Runs++;
            return true;
        }

        /// <summary>Whether a -0.0 is among adjacent numbers. Without one, every zero that a comparison returns is the same zero.</summary>
        /// <typeparam name="T">float or double.</typeparam>
        /// <param name="x">The first number.</param>
        /// <param name="count">How many.</param>
        /// <returns>True if there is one.</returns>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        internal static unsafe bool HasNegativeZero<T>(T* x, long count) where T : unmanaged, INumber<T>
        {
            // As integers: equal to a sign bit and nothing else.
            long i = 0;
            if (typeof(T) == typeof(float))
            {
                var sign = Vector256.Create(0x80000000u);
                for (; i <= count - 32; i += 32)
                {
                    var some = Vector256.Equals(Vector256.Load((uint*)(x + i)), sign) | Vector256.Equals(Vector256.Load((uint*)(x + i + 8)), sign)
                             | Vector256.Equals(Vector256.Load((uint*)(x + i + 16)), sign) | Vector256.Equals(Vector256.Load((uint*)(x + i + 24)), sign);
                    if (some != Vector256<uint>.Zero)
                        return true;
                }
            }
            else
            {
                var sign = Vector256.Create(0x8000000000000000ul);
                for (; i <= count - 16; i += 16)
                {
                    var some = Vector256.Equals(Vector256.Load((ulong*)(x + i)), sign) | Vector256.Equals(Vector256.Load((ulong*)(x + i + 4)), sign)
                             | Vector256.Equals(Vector256.Load((ulong*)(x + i + 8)), sign) | Vector256.Equals(Vector256.Load((ulong*)(x + i + 12)), sign);
                    if (some != Vector256<ulong>.Zero)
                        return true;
                }
            }

            for (; i < count; i++)
                if (T.IsZero(x[i]) && T.IsNegative(x[i]))
                    return true;
            return false;
        }

        /// <summary>The extremes of eight rows.</summary>
        /// <typeparam name="T">float or double.</typeparam>
        /// <typeparam name="TLane">The lane rule: which extreme, and how <see cref="ReduceRow{T,TLane}"/> treats NaN.</typeparam>
        private readonly unsafe struct RowExtremes<T, TLane> : NumPyRowReduce.IRows<T> where T : unmanaged, INumber<T> where TLane : struct, ILane<T>
        {
            /// <inheritdoc />
            [MethodImpl(MethodImplOptions.AggressiveOptimization)]
            public static bool Reduce(T** rows, long length, int held, T* results)
            {
                int lanes = Vector256<T>.Count;
                T* r0 = rows[0], r1 = rows[1], r2 = rows[2], r3 = rows[3], r4 = rows[4], r5 = rows[5], r6 = rows[6], r7 = rows[7];
                Vector256<T> e0 = First(r0, length), e1 = First(r1, length), e2 = First(r2, length), e3 = First(r3, length);
                Vector256<T> e4 = First(r4, length), e5 = First(r5, length), e6 = First(r6, length), e7 = First(r7, length);
                // One comparison finds a NaN in either of two vectors.
                var notNumbers = Unordered(e0, e1) | Unordered(e2, e3) | Unordered(e4, e5) | Unordered(e6, e7);
                for (long k = lanes; k < length; k += lanes)
                {
                    // The last vector ends with the row and compares some elements twice, which changes no extreme.
                    long at = Math.Min(k, length - lanes);
                    Vector256<T> a = Vector256.Load(r0 + at), b = Vector256.Load(r1 + at), c = Vector256.Load(r2 + at), d = Vector256.Load(r3 + at);
                    e0 = TLane.P256(e0, a);
                    e1 = TLane.P256(e1, b);
                    e2 = TLane.P256(e2, c);
                    e3 = TLane.P256(e3, d);
                    notNumbers |= Unordered(a, b) | Unordered(c, d);
                    a = Vector256.Load(r4 + at);
                    b = Vector256.Load(r5 + at);
                    c = Vector256.Load(r6 + at);
                    d = Vector256.Load(r7 + at);
                    e4 = TLane.P256(e4, a);
                    e5 = TLane.P256(e5, b);
                    e6 = TLane.P256(e6, c);
                    e7 = TLane.P256(e7, d);
                    notNumbers |= Unordered(a, b) | Unordered(c, d);
                }

                uint again;
                if (typeof(T) == typeof(float))
                {
                    var extremes = Halves(Fours(Pairs(e0, e1), Pairs(e2, e3)), Fours(Pairs(e4, e5), Pairs(e6, e7)));
                    extremes.Store(results);
                    again = Vector256.Equals(extremes, Vector256<T>.Zero).ExtractMostSignificantBits();
                }
                else
                {
                    Vector256<T> lower = Halves(Pairs(e0, e1), Pairs(e2, e3)), upper = Halves(Pairs(e4, e5), Pairs(e6, e7));
                    lower.Store(results);
                    upper.Store(results + 4);
                    again = Vector256.Equals(lower, Vector256<T>.Zero).ExtractMostSignificantBits()
                            | Vector256.Equals(upper, Vector256<T>.Zero).ExtractMostSignificantBits() << 4;
                }

                // A comparison with a NaN keeps its second operand, whichever that was here: nothing of the group counts.
                if (notNumbers.ExtractMostSignificantBits() != 0)
                    again = 0xFF;
                if (again != 0)
                    ReduceAgain(rows, length, again & (1u << held) - 1, results);
                return true;
            }

            /// <summary>The first vector of a row; for a shorter row its elements, and its first one in the places behind them.</summary>
            /// <param name="row">The row.</param>
            /// <param name="length">Its elements.</param>
            /// <returns>A vector that holds nothing but elements of the row; no byte behind it is read.</returns>
            /// <remarks>Zeros in those places would not make a wrong result, only a slow one: the largest of negative numbers and a zero is the
            ///     zero, and a row that ends in one is reduced again.</remarks>
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            private static Vector256<T> First(T* row, long length)
            {
                if (length >= Vector256<T>.Count)
                    return Vector256.Load(row);
                if (typeof(T) == typeof(float))
                {
                    var some = NumPyRowReduce.Lanes((int)length);
                    return Avx.BlendVariable(Avx.BroadcastScalarToVector256((float*)row), Avx.MaskLoad((float*)row, some), some).As<float, T>();
                }

                var few = NumPyRowReduce.LanesF64((int)length);
                return Avx.BlendVariable(Avx.BroadcastScalarToVector256((double*)row), Avx.MaskLoad((double*)row, few), few).As<double, T>();
            }

            /// <summary>Halves the elements that are left of two rows: neighbours' places alternate, a row's own are compared.</summary>
            /// <param name="a">One row's elements.</param>
            /// <param name="b">The other's.</param>
            /// <returns>In every 128 bits the extremes of a, b, a, b (float64: a, b).</returns>
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            private static Vector256<T> Pairs(Vector256<T> a, Vector256<T> b)
                => typeof(T) == typeof(float)
                    ? TLane.P256(Avx.UnpackLow(a.AsSingle(), b.AsSingle()).As<float, T>(), Avx.UnpackHigh(a.AsSingle(), b.AsSingle()).As<float, T>())
                    : TLane.P256(Avx.UnpackLow(a.AsDouble(), b.AsDouble()).As<double, T>(), Avx.UnpackHigh(a.AsDouble(), b.AsDouble()).As<double, T>());

            /// <summary>Halves the elements that are left of four float32 rows.</summary>
            /// <param name="a">Two rows' (<see cref="Pairs"/>).</param>
            /// <param name="b">The other two's.</param>
            /// <returns>In every 128 bits one extreme per row.</returns>
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            private static Vector256<T> Fours(Vector256<T> a, Vector256<T> b)
                => TLane.P256(Avx.Shuffle(a.AsSingle(), b.AsSingle(), 0x44).As<float, T>(), Avx.Shuffle(a.AsSingle(), b.AsSingle(), 0xEE).As<float, T>());

            /// <summary>Brings the two halves of each row together.</summary>
            /// <param name="a">The first rows', one extreme per row in every 128 bits.</param>
            /// <param name="b">The other rows'.</param>
            /// <returns>One extreme per row, in the rows' order.</returns>
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            private static Vector256<T> Halves(Vector256<T> a, Vector256<T> b)
                => TLane.P256(Avx.Permute2x128(a.AsSingle(), b.AsSingle(), 0x20).As<float, T>(), Avx.Permute2x128(a.AsSingle(), b.AsSingle(), 0x31).As<float, T>());

            /// <summary>Reduces some rows once more, each alone, in NumPy's order.</summary>
            /// <param name="rows">The rows.</param>
            /// <param name="length">The elements of a row.</param>
            /// <param name="which">A bit per row.</param>
            /// <param name="results">Their results are replaced.</param>
            [MethodImpl(MethodImplOptions.NoInlining)]
            private static void ReduceAgain(T** rows, long length, uint which, T* results)
            {
                for (int k = 0; k < NumPyRowReduce.Group; k++)
                    if ((which & 1u << k) != 0)
                        results[k] = ReduceRow<T, TLane>(rows[k], length);
            }
        }
    }
}
