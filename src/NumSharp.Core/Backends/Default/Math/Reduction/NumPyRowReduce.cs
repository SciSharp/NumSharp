using System;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using NumSharp.Backends.Kernels;

// =============================================================================
// NumPyRowReduce.cs — the sum and the variance of many dense rows, eight rows at a time
// =============================================================================
//
// WHY THIS EXISTS
// ---------------
// A reduction along the innermost axis is one call of the loop per row. For the rows machine learning has, 32 to 512 float32 elements,
// the additions are the small part of it: a row of 32 is four vectors, and around them stand the iterator's step, the kernel's call, the
// call of the fold in it and the sum across the last vector, 27 ns together. The four additions also wait for each other, one row being
// one chain of them. Eight rows side by side have eight chains that do not wait for each other, one step of the walk, one call, and their
// eight sums across a vector are six instructions: 2 to 3 ns a row.
//
// THE SAME BITS
// -------------
// * Every row is summed as if it were alone, in the order of NumPy's pairwise_sum (loops_utils.h.src), which is the order of the
//   emitted fold (ILKernelGenerator.Reduction.Pairwise.cs): fewer than eight elements one after another from -0.0; up to 128 in eight
//   accumulators, ((r0+r1)+(r2+r3)) + ((r4+r5)+(r6+r7)), then the rest one after another; longer rows in two halves, the first a multiple
//   of eight. The result is that added to the reduction's +0. The rows only share the instruction, never a value.
// * Of two NaNs that meet in an addition x86 keeps the first operand's, and the JIT may exchange the operands. So a row whose result is
//   NaN is summed again by the emitted fold, which writes the choice out. Every other value does not depend on the operands' order.
// * The variance (NumPy's _var over one axis: the mean, the deviations, their squares, the sum) reads a row twice while it is in the
//   cache and stores no deviation. An array with a NaN in the result goes to the statements one by one.
//
// WHICH ROWS
// ----------
// The reduced axis has a stride of one element, and every kept axis a larger one: NumPy's iterator then has the reduced axis innermost
// and hands the loop one whole row at a time, however long (nothing is buffered without a cast). Several reduced axes are one, as in
// NumPy, when each goes on where the ones inside it end: the pixels of an image. Any other layout keeps its route. The kept axes may lie
// in any order in memory, the results in any other.
// =============================================================================

namespace NumSharp.Backends
{
    /// <summary>
    ///     The sum and the variance of float32 and float64 rows, eight rows at a time: what <c>np.sum</c>, <c>np.mean</c>, <c>np.var</c> and
    ///     <c>np.std</c> compute along an axis whose elements lie next to each other. Each row's result has the bits it has when the row is
    ///     summed alone; what is saved is the call and the walk per row, a tenth of the time for rows of 32 elements.
    /// </summary>
    /// <remarks>
    ///     Needs AVX. Without it, and for a layout or a dtype that is not served, the methods return false and have written nothing the caller
    ///     would have to undo, so the caller's own route stands behind each of them.
    /// </remarks>
    internal static unsafe class NumPyRowReduce
    {
        /// <summary>The rows that are reduced side by side: as many as a float32 vector has elements, so one vector takes their results.</summary>
        internal const int Group = 8;

        /// <summary>
        ///     Test hook: on the current thread, reductions keep the routes they have without this file. Both must give the same bytes, so a
        ///     test can compare them.
        /// </summary>
        [ThreadStatic] internal static bool Disabled;

        /// <summary>
        ///     Test hook: how many reductions were computed here on the current thread. The other routes give the same bits, so nothing else
        ///     shows that a reduction no longer comes here.
        /// </summary>
        [ThreadStatic] internal static int Runs;

        /// <summary>Whether this processor has the instructions, and no test has turned them off.</summary>
        internal static bool IsSupported => Avx.IsSupported && !Disabled;

        // -----------------------------------------------------------------------------------------------------------------------------------
        // The rows
        // -----------------------------------------------------------------------------------------------------------------------------------

        /// <summary>
        ///     Walks over the rows of a reduction in the order they have in memory, and names where each begins and where its result goes, a
        ///     group at a time.
        /// </summary>
        /// <remarks>A group may take its rows from several runs of the innermost kept axis: (100, 2, 32) reduced along its last axis still
        ///     has eight rows in every group, whatever the strides are.</remarks>
        internal struct RowWalk
        {
            /// <summary>Per kept axis, outermost first: its length, the elements from one row to the next, those from one result to the
            /// next, and how far the walk is.</summary>
            private readonly long* _length, _step, _resultStep, _at;

            /// <summary>The innermost of the kept axes in these arrays.</summary>
            private readonly int _inner;

            /// <summary>The first element of the next row, and the place of its result, in elements.</summary>
            private long _row, _result;

            /// <summary>The rows that are left.</summary>
            private long _left;

            /// <summary>A walk over axes that are already in order.</summary>
            /// <param name="room">Four numbers per axis: the lengths, the steps, the steps of the results, zeros.</param>
            /// <param name="most">The axes there is room for, which is the distance between those four.</param>
            /// <param name="axes">The axes, at least one.</param>
            /// <param name="rows">The product of the lengths.</param>
            private RowWalk(long* room, int most, int axes, long rows)
            {
                _length = room;
                _step = room + most;
                _resultStep = room + 2 * most;
                _at = room + 3 * most;
                _inner = axes - 1;
                _row = _result = 0;
                _left = rows;
            }

            /// <summary>
            ///     A walk over the rows of an operand along its reduced axes, when they are rows the loops here can take: see the top of the
            ///     file.
            /// </summary>
            /// <param name="lengths">The operand's dimensions, none of them 0.</param>
            /// <param name="steps">Its strides, in elements.</param>
            /// <param name="resultSteps">The result's strides in elements, one per axis of the operand; a reduced axis' is not read.</param>
            /// <param name="reduced">Per axis of the operand, whether it is reduced.</param>
            /// <param name="room">Four numbers per axis of the operand, for the walk to keep: it lives as long as they do.</param>
            /// <param name="walk">The walk; default when the rows are not served.</param>
            /// <param name="elements">The elements of a row: the product of the reduced axes.</param>
            /// <returns>False for a single row, for rows of one element and for a layout where a row is not one dense run.</returns>
            internal static bool TryStart(ReadOnlySpan<long> lengths, ReadOnlySpan<long> steps, ReadOnlySpan<long> resultSteps, ReadOnlySpan<bool> reduced,
                long* room, out RowWalk walk, out long elements)
            {
                walk = default;
                int most = lengths.Length, axes = 0, open = 0;
                for (int d = 0; d < most; d++)
                    if (reduced[d] && lengths[d] > 1)
                        open++;
                // The reduced axes from the inside out: each has to go on where the ones inside it end, the first after one element.
                long widest = elements = 1;
                for (; open > 0; open--)
                {
                    int next = most - 1;
                    while (next >= 0 && !(reduced[next] && lengths[next] > 1 && steps[next] == elements))
                        next--;
                    if (next < 0)
                        return false;
                    widest = elements;
                    elements *= lengths[next];
                }

                if (elements < 2)
                    return false;
                long* length = room, step = room + most, resultStep = room + 2 * most, at = room + 3 * most;
                long rows = 1;
                for (int d = 0; d < most; d++)
                {
                    if (reduced[d] || lengths[d] <= 1)
                        continue;
                    // A repeated axis (0), a reversed one or one inside the row or level with it: NumPy's iterator does not have the
                    // reduced axes innermost then, or not surely.
                    if (steps[d] <= widest)
                        return false;
                    rows *= lengths[d];
                    int place = axes++;
                    for (; place > 0 && step[place - 1] < steps[d]; place--)
                        (length[place], step[place], resultStep[place]) = (length[place - 1], step[place - 1], resultStep[place - 1]);
                    (length[place], step[place], resultStep[place]) = (lengths[d], steps[d], resultSteps[d]);
                }

                if (rows < 2)
                    return false;

                // An axis that goes on where the one inside it ends is one axis with it, for the rows and for the results. The axes left
                // move to the end of the arrays, and then to the front.
                int kept = axes - 1;
                for (int d = axes - 2; d >= 0; d--)
                {
                    if (step[d] == step[kept] * length[kept] && resultStep[d] == resultStep[kept] * length[kept])
                    {
                        length[kept] *= length[d];
                        continue;
                    }

                    kept--;
                    (length[kept], step[kept], resultStep[kept]) = (length[d], step[d], resultStep[d]);
                }

                axes -= kept;
                for (int d = 0; d < axes; d++)
                    (length[d], step[d], resultStep[d], at[d]) = (length[d + kept], step[d + kept], resultStep[d + kept], 0);
                walk = new RowWalk(room, most, axes, rows);
                return true;
            }

            /// <summary>A walk over rows that lie one behind the other and whose results do.</summary>
            /// <param name="rows">The number of rows, at least 1.</param>
            /// <param name="length">The elements of a row.</param>
            /// <param name="room">Four numbers for the walk to keep.</param>
            /// <returns>The walk.</returns>
            internal static RowWalk Dense(long rows, long length, long* room)
            {
                (room[0], room[1], room[2], room[3]) = (rows, length, 1, 0);
                return new RowWalk(room, 1, 1, rows);
            }

            /// <summary>
            ///     The next group.
            /// </summary>
            /// <typeparam name="T">The element type.</typeparam>
            /// <param name="source">Element 0 of the operand.</param>
            /// <param name="target">Element 0 of the result.</param>
            /// <param name="rows">Receives the first element of each row; <see cref="Group"/> places.</param>
            /// <param name="results">Receives the place of each result; <see cref="Group"/> places.</param>
            /// <param name="dense">Whether the group is full and its results lie next to each other in this order.</param>
            /// <returns>The rows of the group, fewer than <see cref="Group"/> only for the last one; 0 when none is left.</returns>
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            internal int Next<T>(T* source, T* target, T** rows, T** results, out bool dense) where T : unmanaged
            {
                int held = 0;
                dense = false;
                long step = _step[_inner], resultStep = _resultStep[_inner];
                while (held < Group && _left > 0)
                {
                    int take = (int)Math.Min(Group - held, _length[_inner] - _at[_inner]);
                    T* row = source + _row, result = target + _result;
                    for (int k = held; k < held + take; k++, row += step, result += resultStep)
                    {
                        rows[k] = row;
                        results[k] = result;
                    }
                    dense = take == Group && resultStep == 1;
                    held += take;
                    _left -= take;
                    _row += take * step;
                    _result += take * resultStep;
                    if ((_at[_inner] += take) == _length[_inner])
                        NextRun();
                }

                return held;
            }

            /// <summary>Goes on from the end of the innermost axis: back to its start, one step along the axis around it.</summary>
            private void NextRun()
            {
                for (int d = _inner; d >= 0 && _at[d] == _length[d]; d--)
                {
                    _at[d] = 0;
                    _row -= _length[d] * _step[d];
                    _result -= _length[d] * _resultStep[d];
                    if (d == 0)
                        return;   // the last row was read; nothing asks for another
                    _at[d - 1]++;
                    _row += _step[d - 1];
                    _result += _resultStep[d - 1];
                }
            }
        }

        /// <summary>
        ///     Whether an array's rows along its reduced axes are rows the loops here can take, for a caller that would allocate a result
        ///     for nothing otherwise.
        /// </summary>
        /// <param name="operand">The array.</param>
        /// <param name="reduced">Per axis, whether it is reduced.</param>
        /// <returns>False for another dtype, a single row, rows of one element, an empty array and a layout where a row is not one dense
        ///     run.</returns>
        internal static bool Serves(NDArray operand, ReadOnlySpan<bool> reduced)
        {
            if (!IsSupported || operand.GetTypeCode is not (NPTypeCode.Single or NPTypeCode.Double) || operand.size == 0)
                return false;
            long* room = stackalloc long[4 * operand.ndim];
            // The strides of the results do not decide: any do here.
            return RowWalk.TryStart(operand.Shape.dimensions, operand.Shape.strides, operand.Shape.strides, reduced, room, out _, out _);
        }

        /// <summary>One reduction of eight rows.</summary>
        /// <typeparam name="T">float or double.</typeparam>
        internal interface IRows<T> where T : unmanaged
        {
            /// <summary>Reduces a group.</summary>
            /// <param name="rows">The first element of each of the eight rows. A group that is not full names its last row again, so all
            ///     eight can be read.</param>
            /// <param name="length">The elements of a row, at least 2.</param>
            /// <param name="held">The rows that count: the results of the others may be left out.</param>
            /// <param name="results">Receives eight results.</param>
            /// <returns>False when these rows need the caller's own route, for the whole array.</returns>
            static abstract bool Reduce(T** rows, long length, int held, T* results);
        }

        /// <summary>
        ///     Reduces all rows of a walk.
        /// </summary>
        /// <typeparam name="T">float or double.</typeparam>
        /// <typeparam name="TRows">The reduction.</typeparam>
        /// <param name="source">Element 0 of the operand.</param>
        /// <param name="target">Element 0 of the result, which the operand must not overlap.</param>
        /// <param name="walk">The rows; walked to the end.</param>
        /// <param name="length">The elements of a row.</param>
        /// <returns>False when a group was refused: the result is then partly written and to be computed otherwise.</returns>
        /// <remarks>Optimized from the first call on. An array of a million rows is one call: it would run in the JIT's first, slow code
        ///     until the timer has the better one ready.</remarks>
        [SkipLocalsInit]
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        internal static bool Run<T, TRows>(T* source, T* target, RowWalk walk, long length) where T : unmanaged where TRows : struct, IRows<T>
        {
            T** rows = stackalloc T*[Group], places = stackalloc T*[Group];
            T* results = stackalloc T[Group];
            for (int held; (held = walk.Next(source, target, rows, places, out bool dense)) != 0;)
            {
                if (dense)
                {
                    if (!TRows.Reduce(rows, length, Group, places[0]))
                        return false;
                    continue;
                }

                for (int k = held; k < Group; k++)
                    rows[k] = rows[held - 1];
                if (!TRows.Reduce(rows, length, held, results))
                    return false;
                for (int k = 0; k < held; k++)
                    *places[k] = results[k];
            }

            return true;
        }

        // -----------------------------------------------------------------------------------------------------------------------------------
        // What the routes call
        // -----------------------------------------------------------------------------------------------------------------------------------

        /// <summary>
        ///     <c>np.sum</c> along one axis or several, into a fresh result: the additions of NumPy's <c>add.reduce</c>, the zero it starts
        ///     from included.
        /// </summary>
        /// <param name="operand">A float32 or float64 array.</param>
        /// <param name="result">A result of the same dtype that does not overlap the operand. It need not be initialized: every element is
        ///     written.</param>
        /// <param name="reduced">Per axis of the operand, whether it is reduced.</param>
        /// <param name="keepdims">Whether the result has the reduced axes, with length 1.</param>
        /// <returns>False, with nothing written, when the rows are not served; the caller's route sums them.</returns>
        internal static bool TrySum(NDArray operand, NDArray result, ReadOnlySpan<bool> reduced, bool keepdims)
        {
            var type = operand.GetTypeCode;
            if (!IsSupported || type is not (NPTypeCode.Single or NPTypeCode.Double) || result.GetTypeCode != type || operand.size == 0)
                return false;
            long* room = stackalloc long[5 * operand.ndim];
            if (!TryStart(operand.Shape, result.Shape, reduced, keepdims, room, out var walk, out long length))
                return false;
            if (type == NPTypeCode.Single)
                Run<float, SingleSums>(Start<float>(operand), Start<float>(result), walk, length);
            else
                Run<double, DoubleSums>(Start<double>(operand), Start<double>(result), walk, length);
            Runs++;
            return true;
        }

        /// <summary>
        ///     Sums rows that lie one behind the other in a buffer, as <see cref="TrySum"/> does: the blocks a computed operand is evaluated in.
        /// </summary>
        /// <param name="type">float32 or float64.</param>
        /// <param name="buffer">The first row.</param>
        /// <param name="rows">The number of rows, at least 1.</param>
        /// <param name="length">The elements of a row.</param>
        /// <param name="results">Receives a sum per row, next to each other.</param>
        /// <returns>False, with nothing written, when there is no such loop; the caller folds the rows itself.</returns>
        internal static bool TrySumDense(NPTypeCode type, byte* buffer, long rows, long length, byte* results)
        {
            if (!IsSupported || length < 2 || rows < 2 || type is not (NPTypeCode.Single or NPTypeCode.Double))
                return false;
            long* room = stackalloc long[4];
            var walk = RowWalk.Dense(rows, length, room);
            if (type == NPTypeCode.Single)
                Run<float, SingleSums>((float*)buffer, (float*)results, walk, length);
            else
                Run<double, DoubleSums>((double*)buffer, (double*)results, walk, length);
            Runs++;
            return true;
        }

        /// <summary>
        ///     The sums of the squared deviations of <c>np.var</c> along one axis or several, into a fresh result: each row's mean, then
        ///     <c>(x - mean)**2</c> summed, with NumPy's rounding at every step and no array of deviations.
        /// </summary>
        /// <param name="operand">A float32 or float64 array.</param>
        /// <param name="result">A result as <see cref="TrySum"/> takes it.</param>
        /// <param name="reduced">Per axis of the operand, whether it is reduced.</param>
        /// <param name="keepdims">Whether the result has the reduced axes, with length 1.</param>
        /// <returns>False when the rows are not served, or when a result is NaN (a NaN or an infinity among the elements): which NaN is a
        ///     matter of the operands' order in each of NumPy's statements, so the caller computes them. The result is to be overwritten
        ///     then.</returns>
        internal static bool TrySumOfSquaredDeviations(NDArray operand, NDArray result, ReadOnlySpan<bool> reduced, bool keepdims)
        {
            var type = operand.GetTypeCode;
            if (!IsSupported || type is not (NPTypeCode.Single or NPTypeCode.Double) || result.GetTypeCode != type || operand.size == 0)
                return false;
            long* room = stackalloc long[5 * operand.ndim];
            if (!TryStart(operand.Shape, result.Shape, reduced, keepdims, room, out var walk, out long length) || length > MostDivisor)
                return false;
            bool served = type == NPTypeCode.Single
                ? Run<float, SingleDeviations>(Start<float>(operand), Start<float>(result), walk, length)
                : Run<double, DoubleDeviations>(Start<double>(operand), Start<double>(result), walk, length);
            if (served)
                Runs++;
            return served;
        }

        /// <summary>
        ///     The largest count that a float32 sum may be divided by in float32. NumPy divides it in float64 and rounds the quotient to
        ///     float32, which is the float32 quotient as long as float32 holds the count: two roundings give one when the wider format has
        ///     twice the digits and two more.
        /// </summary>
        internal const long MostDivisor = 1 << 24;

        /// <summary><see cref="RowWalk.TryStart"/> for an operand and its result.</summary>
        /// <param name="operand">The operand's shape.</param>
        /// <param name="result">The result's shape.</param>
        /// <param name="reduced">Per axis of the operand, whether it is reduced.</param>
        /// <param name="keepdims">Whether the result has those axes too.</param>
        /// <param name="room">Five numbers per axis of the operand: the walk's four and the result's stride.</param>
        /// <param name="walk">The walk.</param>
        /// <param name="elements">The elements of a row.</param>
        /// <returns>Whether the rows are served.</returns>
        private static bool TryStart(in Shape operand, in Shape result, ReadOnlySpan<bool> reduced, bool keepdims, long* room, out RowWalk walk,
            out long elements)
        {
            int rank = operand.dimensions.Length;
            var resultSteps = new Span<long>(room + 4 * rank, rank);
            for (int d = 0, k = 0; d < rank; d++)
                resultSteps[d] = keepdims ? result.strides[d] : reduced[d] ? 0 : result.strides[k++];
            return RowWalk.TryStart(operand.dimensions, operand.strides, resultSteps, reduced, room, out walk, out elements);
        }

        /// <summary>Element 0 of an array.</summary>
        /// <typeparam name="T">Its element type.</typeparam>
        /// <param name="array">The array; a view as well.</param>
        /// <returns>The address, valid while the array lives.</returns>
        private static T* Start<T>(NDArray array) where T : unmanaged => (T*)array.Address + array.Shape.offset;

        // -----------------------------------------------------------------------------------------------------------------------------------
        // What is summed
        // -----------------------------------------------------------------------------------------------------------------------------------

        /// <summary>What a fold adds up for each element of its rows.</summary>
        /// <remarks><c>means</c> is null for a term that has none. It holds the rows' means as one vector, and behind it a vector per row
        ///     filled with that row's mean (<see cref="Spread(Vector256{float}, float*)"/>), on cache lines.</remarks>
        private interface ITerm
        {
            /// <summary>The terms of eight consecutive elements of one row.</summary>
            /// <param name="elements">The elements.</param>
            /// <param name="means">The means, or null.</param>
            /// <param name="row">Which of the fold's rows.</param>
            /// <returns>The terms.</returns>
            static abstract Vector256<float> OfRow(Vector256<float> elements, float* means, int row);

            /// <summary>The terms of one element of each of eight rows.</summary>
            /// <param name="elements">The elements, a row's in each place.</param>
            /// <param name="means">The means, or null.</param>
            /// <returns>The terms.</returns>
            static abstract Vector256<float> OfColumn(Vector256<float> elements, float* means);

            /// <summary><see cref="OfRow(Vector256{float}, float*, int)"/> for four float64 elements.</summary>
            /// <param name="elements">The elements.</param>
            /// <param name="means">The means, or null.</param>
            /// <param name="row">Which of the fold's four rows.</param>
            /// <returns>The terms.</returns>
            static abstract Vector256<double> OfRow(Vector256<double> elements, double* means, int row);

            /// <summary><see cref="OfColumn(Vector256{float}, float*)"/> for four float64 rows.</summary>
            /// <param name="elements">The elements, a row's in each place.</param>
            /// <param name="means">The means, or null.</param>
            /// <returns>The terms.</returns>
            static abstract Vector256<double> OfColumn(Vector256<double> elements, double* means);
        }

        /// <summary>The element itself: <c>add.reduce</c>.</summary>
        private readonly struct Element : ITerm
        {
            /// <inheritdoc />
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector256<float> OfRow(Vector256<float> elements, float* means, int row) => elements;

            /// <inheritdoc />
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector256<float> OfColumn(Vector256<float> elements, float* means) => elements;

            /// <inheritdoc />
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector256<double> OfRow(Vector256<double> elements, double* means, int row) => elements;

            /// <inheritdoc />
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector256<double> OfColumn(Vector256<double> elements, double* means) => elements;
        }

        /// <summary>The square of the element's distance from its row's mean, rounded after the subtraction and after the product as in NumPy's
        ///     two statements; never a fused multiplication.</summary>
        private readonly struct SquaredDeviation : ITerm
        {
            /// <inheritdoc />
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector256<float> OfRow(Vector256<float> elements, float* means, int row)
            {
                var deviations = Avx.Subtract(elements, Avx.LoadVector256(means + 8 + 8 * row));
                return Avx.Multiply(deviations, deviations);
            }

            /// <inheritdoc />
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector256<float> OfColumn(Vector256<float> elements, float* means)
            {
                var deviations = Avx.Subtract(elements, Avx.LoadVector256(means));
                return Avx.Multiply(deviations, deviations);
            }

            /// <inheritdoc />
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector256<double> OfRow(Vector256<double> elements, double* means, int row)
            {
                var deviations = Avx.Subtract(elements, Avx.LoadVector256(means + 4 + 4 * row));
                return Avx.Multiply(deviations, deviations);
            }

            /// <inheritdoc />
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector256<double> OfColumn(Vector256<double> elements, double* means)
            {
                var deviations = Avx.Subtract(elements, Avx.LoadVector256(means));
                return Avx.Multiply(deviations, deviations);
            }
        }

        // -----------------------------------------------------------------------------------------------------------------------------------
        // Groups of eight
        // -----------------------------------------------------------------------------------------------------------------------------------

        /// <summary>The sums of eight float32 rows.</summary>
        private readonly struct SingleSums : IRows<float>
        {
            /// <inheritdoc />
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static bool Reduce(float** rows, long length, int held, float* results)
            {
                // The reduction starts at +0, which turns the sum of negative zeros into a positive one.
                var sums = Avx.Add(Vector256<float>.Zero, Fold<Element>(rows, 0, length, null));
                Avx.Store(results, sums);
                int notNumbers = Avx.MoveMask(Avx.CompareUnordered(sums, sums));
                if (notNumbers != 0)
                    SumAgain(rows, length, notNumbers, results);
                return true;
            }
        }

        /// <summary>The sums of eight float64 rows, four at a time: a row's eight accumulators are two vectors.</summary>
        private readonly struct DoubleSums : IRows<double>
        {
            /// <inheritdoc />
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static bool Reduce(double** rows, long length, int held, double* results)
            {
                for (int first = 0; first < held; first += 4)
                {
                    var sums = Avx.Add(Vector256<double>.Zero, Fold<Element>(rows + first, 0, length, null));
                    Avx.Store(results + first, sums);
                    int notNumbers = Avx.MoveMask(Avx.CompareUnordered(sums, sums));
                    if (notNumbers != 0)
                        SumAgain(rows + first, length, notNumbers, results + first);
                }

                return true;
            }
        }

        /// <summary>The sums of the squared deviations of eight float32 rows.</summary>
        private readonly struct SingleDeviations : IRows<float>
        {
            /// <inheritdoc />
            [SkipLocalsInit]
            [MethodImpl(MethodImplOptions.AggressiveOptimization)]
            public static bool Reduce(float** rows, long length, int held, float* results)
            {
                byte* bytes = stackalloc byte[9 * 32 + 31];
                var means = (float*)(((nint)bytes + 31) & ~31);
                Spread(Avx.Divide(Avx.Add(Vector256<float>.Zero, Fold<Element>(rows, 0, length, null)), Vector256.Create((float)length)), means);
                var sums = Avx.Add(Vector256<float>.Zero, Fold<SquaredDeviation>(rows, 0, length, means));
                Avx.Store(results, sums);
                return Avx.MoveMask(Avx.CompareUnordered(sums, sums)) == 0;
            }
        }

        /// <summary>The sums of the squared deviations of eight float64 rows, four at a time.</summary>
        private readonly struct DoubleDeviations : IRows<double>
        {
            /// <inheritdoc />
            [SkipLocalsInit]
            [MethodImpl(MethodImplOptions.AggressiveOptimization)]
            public static bool Reduce(double** rows, long length, int held, double* results)
            {
                byte* bytes = stackalloc byte[5 * 32 + 31];
                var means = (double*)(((nint)bytes + 31) & ~31);
                for (int first = 0; first < held; first += 4)
                {
                    Spread(Avx.Divide(Avx.Add(Vector256<double>.Zero, Fold<Element>(rows + first, 0, length, null)), Vector256.Create((double)length)), means);
                    var sums = Avx.Add(Vector256<double>.Zero, Fold<SquaredDeviation>(rows + first, 0, length, means));
                    Avx.Store(results + first, sums);
                    if (Avx.MoveMask(Avx.CompareUnordered(sums, sums)) != 0)
                        return false;
                }

                return true;
            }
        }

        /// <summary>
        ///     Sums the rows whose sum came out as NaN once more, each alone with the emitted fold: of several NaNs in a row it keeps the one
        ///     NumPy keeps, where the additions above leave that to the JIT.
        /// </summary>
        /// <param name="rows">The rows.</param>
        /// <param name="length">The elements of a row.</param>
        /// <param name="which">A bit per row to sum.</param>
        /// <param name="results">Their sums are replaced.</param>
        /// <remarks>Not inlined: the loops it is called from should hold nothing of it.</remarks>
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static void SumAgain(float** rows, long length, int which, float* results)
        {
            var fold = ILKernelGenerator.TryGetPairwiseFoldSingle();
            for (int k = 0; k < Group; k++)
                if ((which & 1 << k) != 0)
                    results[k] = fold is null ? results[k] : ILKernelGenerator.AddPartialSums(0f, fold(rows[k], length, 1));
        }

        /// <summary><see cref="SumAgain(float**, long, int, float*)"/> for four float64 rows.</summary>
        /// <param name="rows">The rows.</param>
        /// <param name="length">The elements of a row.</param>
        /// <param name="which">A bit per row to sum.</param>
        /// <param name="results">Their sums are replaced.</param>
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static void SumAgain(double** rows, long length, int which, double* results)
        {
            var fold = ILKernelGenerator.TryGetPairwiseFoldDouble();
            for (int k = 0; k < Group / 2; k++)
                if ((which & 1 << k) != 0)
                    results[k] = fold is null ? results[k] : ILKernelGenerator.AddPartialSums(0d, fold(rows[k], length, 1));
        }

        /// <summary>Writes eight means as <see cref="ITerm"/> reads them.</summary>
        /// <param name="means">A mean per row.</param>
        /// <param name="to">Receives nine vectors: the means, then each eight times.</param>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void Spread(Vector256<float> means, float* to)
        {
            Avx.Store(to, means);
            for (int row = 0; row < 8; row++)
                Avx.Store(to + 8 + 8 * row, Avx.BroadcastScalarToVector256(to + row));
        }

        /// <summary><see cref="Spread(Vector256{float}, float*)"/> for four float64 rows.</summary>
        /// <param name="means">A mean per row.</param>
        /// <param name="to">Receives five vectors: the means, then each four times.</param>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void Spread(Vector256<double> means, double* to)
        {
            Avx.Store(to, means);
            for (int row = 0; row < 4; row++)
                Avx.Store(to + 4 + 4 * row, Avx.BroadcastScalarToVector256(to + row));
        }

        // -----------------------------------------------------------------------------------------------------------------------------------
        // The folds
        // -----------------------------------------------------------------------------------------------------------------------------------

        /// <summary>
        ///     NumPy's pairwise sum over the same stretch of eight float32 rows.
        /// </summary>
        /// <typeparam name="TTerm">What is added for an element.</typeparam>
        /// <param name="rows">The rows.</param>
        /// <param name="at">Where the stretch begins in each.</param>
        /// <param name="length">Its elements. Fewer than eight only for a whole row: the halves of a longer one have at least 64.</param>
        /// <param name="means">What <typeparamref name="TTerm"/> reads, or null.</param>
        /// <returns>A sum per row, without the reduction's zero.</returns>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static Vector256<float> Fold<TTerm>(float** rows, long at, long length, float* means) where TTerm : struct, ITerm
        {
            if (length > 128)
            {
                long half = length / 2;
                half -= half % 8;
                var first = Fold<TTerm>(rows, at, half, means);
                return Avx.Add(first, Fold<TTerm>(rows, at + half, length - half, means));
            }

            long whole = length & ~7L;
            if (whole == 0)
                return AddColumns<TTerm>(Vector256.Create(-0f), rows, at, Lanes((int)length), 0, (int)length, means);

            float* r0 = rows[0] + at, r1 = rows[1] + at, r2 = rows[2] + at, r3 = rows[3] + at;
            float* r4 = rows[4] + at, r5 = rows[5] + at, r6 = rows[6] + at, r7 = rows[7] + at;
            // One vector per row is its eight accumulators.
            var s0 = TTerm.OfRow(Avx.LoadVector256(r0), means, 0);
            var s1 = TTerm.OfRow(Avx.LoadVector256(r1), means, 1);
            var s2 = TTerm.OfRow(Avx.LoadVector256(r2), means, 2);
            var s3 = TTerm.OfRow(Avx.LoadVector256(r3), means, 3);
            var s4 = TTerm.OfRow(Avx.LoadVector256(r4), means, 4);
            var s5 = TTerm.OfRow(Avx.LoadVector256(r5), means, 5);
            var s6 = TTerm.OfRow(Avx.LoadVector256(r6), means, 6);
            var s7 = TTerm.OfRow(Avx.LoadVector256(r7), means, 7);
            for (long k = 8; k < whole; k += 8)
            {
                s0 = Avx.Add(s0, TTerm.OfRow(Avx.LoadVector256(r0 + k), means, 0));
                s1 = Avx.Add(s1, TTerm.OfRow(Avx.LoadVector256(r1 + k), means, 1));
                s2 = Avx.Add(s2, TTerm.OfRow(Avx.LoadVector256(r2 + k), means, 2));
                s3 = Avx.Add(s3, TTerm.OfRow(Avx.LoadVector256(r3 + k), means, 3));
                s4 = Avx.Add(s4, TTerm.OfRow(Avx.LoadVector256(r4 + k), means, 4));
                s5 = Avx.Add(s5, TTerm.OfRow(Avx.LoadVector256(r5 + k), means, 5));
                s6 = Avx.Add(s6, TTerm.OfRow(Avx.LoadVector256(r6 + k), means, 6));
                s7 = Avx.Add(s7, TTerm.OfRow(Avx.LoadVector256(r7 + k), means, 7));
            }

            // Neighbours first, then the pairs, each row in its own half of a vector: (r0+r1)+(r2+r3) in the lower halves and
            // (r4+r5)+(r6+r7) in the upper ones, which the last addition brings together.
            var a = Avx.HorizontalAdd(Avx.HorizontalAdd(s0, s1), Avx.HorizontalAdd(s2, s3));
            var b = Avx.HorizontalAdd(Avx.HorizontalAdd(s4, s5), Avx.HorizontalAdd(s6, s7));
            var sums = Avx.Add(Avx.Permute2x128(a, b, 0x20), Avx.Permute2x128(a, b, 0x31));
            // The last vector of a row overlaps what was added already; only the columns behind it are.
            return whole == length ? sums : AddColumns<TTerm>(sums, rows, at + length - 8, Lanes(8), 8 - (int)(length - whole), 8, means);
        }

        /// <summary><see cref="Fold{TTerm}(float**, long, long, float*)"/> for four float64 rows.</summary>
        /// <typeparam name="TTerm">What is added for an element.</typeparam>
        /// <param name="rows">The rows.</param>
        /// <param name="at">Where the stretch begins in each.</param>
        /// <param name="length">Its elements; fewer than eight only for a whole row.</param>
        /// <param name="means">What <typeparamref name="TTerm"/> reads, or null.</param>
        /// <returns>A sum per row, without the reduction's zero.</returns>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static Vector256<double> Fold<TTerm>(double** rows, long at, long length, double* means) where TTerm : struct, ITerm
        {
            if (length > 128)
            {
                long half = length / 2;
                half -= half % 8;
                var first = Fold<TTerm>(rows, at, half, means);
                return Avx.Add(first, Fold<TTerm>(rows, at + half, length - half, means));
            }

            long whole = length & ~7L;
            Vector256<double> sums;
            if (whole == 0)
            {
                sums = AddColumns<TTerm>(Vector256.Create(-0d), rows, at, LanesF64((int)Math.Min(length, 4)), 0, (int)Math.Min(length, 4), means);
                return length <= 4 ? sums : AddColumns<TTerm>(sums, rows, at + 4, LanesF64((int)length - 4), 0, (int)length - 4, means);
            }

            double* r0 = rows[0] + at, r1 = rows[1] + at, r2 = rows[2] + at, r3 = rows[3] + at;
            // Two vectors per row: the accumulators 0 to 3 and 4 to 7.
            var s0 = TTerm.OfRow(Avx.LoadVector256(r0), means, 0);
            var t0 = TTerm.OfRow(Avx.LoadVector256(r0 + 4), means, 0);
            var s1 = TTerm.OfRow(Avx.LoadVector256(r1), means, 1);
            var t1 = TTerm.OfRow(Avx.LoadVector256(r1 + 4), means, 1);
            var s2 = TTerm.OfRow(Avx.LoadVector256(r2), means, 2);
            var t2 = TTerm.OfRow(Avx.LoadVector256(r2 + 4), means, 2);
            var s3 = TTerm.OfRow(Avx.LoadVector256(r3), means, 3);
            var t3 = TTerm.OfRow(Avx.LoadVector256(r3 + 4), means, 3);
            for (long k = 8; k < whole; k += 8)
            {
                s0 = Avx.Add(s0, TTerm.OfRow(Avx.LoadVector256(r0 + k), means, 0));
                t0 = Avx.Add(t0, TTerm.OfRow(Avx.LoadVector256(r0 + k + 4), means, 0));
                s1 = Avx.Add(s1, TTerm.OfRow(Avx.LoadVector256(r1 + k), means, 1));
                t1 = Avx.Add(t1, TTerm.OfRow(Avx.LoadVector256(r1 + k + 4), means, 1));
                s2 = Avx.Add(s2, TTerm.OfRow(Avx.LoadVector256(r2 + k), means, 2));
                t2 = Avx.Add(t2, TTerm.OfRow(Avx.LoadVector256(r2 + k + 4), means, 2));
                s3 = Avx.Add(s3, TTerm.OfRow(Avx.LoadVector256(r3 + k), means, 3));
                t3 = Avx.Add(t3, TTerm.OfRow(Avx.LoadVector256(r3 + k + 4), means, 3));
            }

            sums = Avx.Add(SumsAcross(s0, s1, s2, s3), SumsAcross(t0, t1, t2, t3));
            int rest = (int)(length - whole);
            if (rest > 4)
                sums = AddColumns<TTerm>(sums, rows, at + length - 8, LanesF64(4), 8 - rest, 4, means);
            return rest == 0 ? sums : AddColumns<TTerm>(sums, rows, at + length - 4, LanesF64(4), Math.Max(0, 4 - rest), 4, means);
        }

        /// <summary><c>(v0+v1)+(v2+v3)</c> of each of four vectors.</summary>
        /// <param name="a">The first.</param>
        /// <param name="b">The second.</param>
        /// <param name="c">The third.</param>
        /// <param name="d">The fourth.</param>
        /// <returns>The four sums in this order.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector256<double> SumsAcross(Vector256<double> a, Vector256<double> b, Vector256<double> c, Vector256<double> d)
        {
            Vector256<double> ab = Avx.HorizontalAdd(a, b), cd = Avx.HorizontalAdd(c, d);
            return Avx.Add(Avx.Permute2x128(ab, cd, 0x20), Avx.Permute2x128(ab, cd, 0x31));
        }

        /// <summary>
        ///     Adds elements of eight float32 rows one after another to their running sums: a row of fewer than eight, or what is left of one
        ///     behind its last whole eight.
        /// </summary>
        /// <typeparam name="TTerm">What is added for an element.</typeparam>
        /// <param name="sums">The running sums.</param>
        /// <param name="rows">The rows.</param>
        /// <param name="at">Where a vector is loaded from in each.</param>
        /// <param name="lanes">All ones in the places that may be read: no byte outside a row is touched.</param>
        /// <param name="first">The first place of the vector to add.</param>
        /// <param name="end">The place behind the last.</param>
        /// <param name="means">What <typeparamref name="TTerm"/> reads, or null.</param>
        /// <returns>The sums.</returns>
        [SkipLocalsInit]
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static Vector256<float> AddColumns<TTerm>(Vector256<float> sums, float** rows, long at, Vector256<float> lanes, int first, int end,
            float* means) where TTerm : struct, ITerm
        {
            // Element k of every row into one vector: the transpose of an 8 by 8 block, its pairs, its fours, its halves.
            Vector256<float> r0 = Avx.MaskLoad(rows[0] + at, lanes), r1 = Avx.MaskLoad(rows[1] + at, lanes);
            Vector256<float> r2 = Avx.MaskLoad(rows[2] + at, lanes), r3 = Avx.MaskLoad(rows[3] + at, lanes);
            Vector256<float> r4 = Avx.MaskLoad(rows[4] + at, lanes), r5 = Avx.MaskLoad(rows[5] + at, lanes);
            Vector256<float> r6 = Avx.MaskLoad(rows[6] + at, lanes), r7 = Avx.MaskLoad(rows[7] + at, lanes);
            Vector256<float> a = Avx.UnpackLow(r0, r1), b = Avx.UnpackHigh(r0, r1), c = Avx.UnpackLow(r2, r3), d = Avx.UnpackHigh(r2, r3);
            Vector256<float> e = Avx.UnpackLow(r4, r5), f = Avx.UnpackHigh(r4, r5), g = Avx.UnpackLow(r6, r7), h = Avx.UnpackHigh(r6, r7);
            Vector256<float> p0 = Avx.Shuffle(a, c, 0x44), p1 = Avx.Shuffle(a, c, 0xEE), p2 = Avx.Shuffle(b, d, 0x44), p3 = Avx.Shuffle(b, d, 0xEE);
            Vector256<float> q0 = Avx.Shuffle(e, g, 0x44), q1 = Avx.Shuffle(e, g, 0xEE), q2 = Avx.Shuffle(f, h, 0x44), q3 = Avx.Shuffle(f, h, 0xEE);
            float* columns = stackalloc float[64];
            Avx.Store(columns, Avx.Permute2x128(p0, q0, 0x20));
            Avx.Store(columns + 8, Avx.Permute2x128(p1, q1, 0x20));
            Avx.Store(columns + 16, Avx.Permute2x128(p2, q2, 0x20));
            Avx.Store(columns + 24, Avx.Permute2x128(p3, q3, 0x20));
            Avx.Store(columns + 32, Avx.Permute2x128(p0, q0, 0x31));
            Avx.Store(columns + 40, Avx.Permute2x128(p1, q1, 0x31));
            Avx.Store(columns + 48, Avx.Permute2x128(p2, q2, 0x31));
            Avx.Store(columns + 56, Avx.Permute2x128(p3, q3, 0x31));
            for (int k = first; k < end; k++)
                sums = Avx.Add(sums, TTerm.OfColumn(Avx.LoadVector256(columns + 8 * k), means));
            return sums;
        }

        /// <summary><see cref="AddColumns{TTerm}(Vector256{float}, float**, long, Vector256{float}, int, int, float*)"/> for up to four elements of
        ///     four float64 rows.</summary>
        /// <typeparam name="TTerm">What is added for an element.</typeparam>
        /// <param name="sums">The running sums.</param>
        /// <param name="rows">The rows.</param>
        /// <param name="at">Where a vector is loaded from in each.</param>
        /// <param name="lanes">All ones in the places that may be read.</param>
        /// <param name="first">The first place of the vector to add.</param>
        /// <param name="end">The place behind the last.</param>
        /// <param name="means">What <typeparamref name="TTerm"/> reads, or null.</param>
        /// <returns>The sums.</returns>
        [SkipLocalsInit]
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static Vector256<double> AddColumns<TTerm>(Vector256<double> sums, double** rows, long at, Vector256<double> lanes, int first, int end,
            double* means) where TTerm : struct, ITerm
        {
            Vector256<double> r0 = Avx.MaskLoad(rows[0] + at, lanes), r1 = Avx.MaskLoad(rows[1] + at, lanes);
            Vector256<double> r2 = Avx.MaskLoad(rows[2] + at, lanes), r3 = Avx.MaskLoad(rows[3] + at, lanes);
            Vector256<double> a = Avx.UnpackLow(r0, r1), b = Avx.UnpackHigh(r0, r1), c = Avx.UnpackLow(r2, r3), d = Avx.UnpackHigh(r2, r3);
            double* columns = stackalloc double[16];
            Avx.Store(columns, Avx.Permute2x128(a, c, 0x20));
            Avx.Store(columns + 4, Avx.Permute2x128(b, d, 0x20));
            Avx.Store(columns + 8, Avx.Permute2x128(a, c, 0x31));
            Avx.Store(columns + 12, Avx.Permute2x128(b, d, 0x31));
            for (int k = first; k < end; k++)
                sums = Avx.Add(sums, TTerm.OfColumn(Avx.LoadVector256(columns + 4 * k), means));
            return sums;
        }

        /// <summary>Eight ones and eight zeros: a vector loaded from the middle has as many ones in front as one wants.</summary>
        private static ReadOnlySpan<int> OnesThenZeros => new[] { -1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0 };

        /// <summary>A mask with the first places set.</summary>
        /// <param name="count">How many of a vector's eight.</param>
        /// <returns>The mask.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector256<float> Lanes(int count) => Vector256.Create(OnesThenZeros.Slice(8 - count, 8)).AsSingle();

        /// <summary><see cref="Lanes"/> for float64.</summary>
        /// <param name="count">How many of a vector's four.</param>
        /// <returns>The mask.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector256<double> LanesF64(int count) => Vector256.Create(OnesThenZeros.Slice(8 - 2 * count, 8)).AsDouble();
    }
}
