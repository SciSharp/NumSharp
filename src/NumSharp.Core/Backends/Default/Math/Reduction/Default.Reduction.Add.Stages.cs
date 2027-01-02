using System;
using NumSharp.Backends.Iteration;

// =============================================================================
// Default.Reduction.Add.Stages.cs — a sum or an extreme over several axes, one after the other where that gives the same
// =============================================================================
//
// NumPy reduces a set of axes in one walk, and the port of that walk (NumPyReduceIterator) takes whatever comes: any layout, a cast in
// between, a mask. It pays for that with a call per innermost run, and a cast loop with a buffer besides: the mean of the pixels of an
// image, (512, 512, 3) bytes over the first two axes, took 13 ms, while the sum along its first axis alone takes 0.06.
//
// These can be done in stages without changing a bit:
//
//   * integers, whose sums wrap and don't depend on the order; and their float64 sums while every partial sum is an integer below 2^53.
//     The reduced axes are summed one at a time, the outermost first: its loop adds whole rows.
//   * the other float64 sums of integers over the axes around a few kept columns: each integer is rounded first, as in NumPy's buffer,
//     and then NumPySlabReduce adds them in NumPy's order.
//   * float32 and float64, when the innermost run of memory is reduced. NumPy adds the pairwise sum of each such run to its output, run
//     after run: `out += pairwise(run)`. So the runs' sums may be computed first, all of them, and then added in the iterator's order, as long as
//     that adds them one by one, which it does when a kept axis is the innermost of the others. A sum
//     that is -0.0 comes out of the first stage as +0.0, which changes nothing: the output starts from +0.0 and adding either leaves it.
//   * the maximum and the minimum, one axis at a time as for integers. Of floats the order shows in which NaN survives and in the sign of a
//     zero, so a result with a NaN goes back to the walk, and one with a zero does when the operand holds a -0.0 at all.
//
// Neighbouring reduced axes that are one run of memory are one axis first (MergeNeighbours): the height and the width of an image in planes. The
// loops over one axis are the best there are, and two stages over the two of them took up to twenty times longer than the walk's one.
// =============================================================================

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        /// <summary>The fewest elements for which stages pay: each makes an array of its own.</summary>
        private const long StagedSumMinimum = 1024;

        /// <summary>Whether the sum of a dtype's elements in a loop is the same in any order.</summary>
        /// <param name="input">The elements' dtype.</param>
        /// <param name="loop">The loop's dtype.</param>
        /// <param name="count">How many elements make one output.</param>
        /// <returns>True for integers, bool and char in a 64-bit integer loop, which wraps; and in the float64 loop when no partial sum can
        ///     leave the integers that float64 holds.</returns>
        private static bool IsOrderFreeSum(NPTypeCode input, NPTypeCode loop, long count)
        {
            double most = IntegerMaxMagnitude(input);   // 0 for a 64-bit integer, negative for what is no integer
            return loop is NPTypeCode.Int64 or NPTypeCode.UInt64 ? most >= 0 : loop == NPTypeCode.Double && most > 0 && count * most <= 9007199254740992.0;
        }

        /// <summary>
        ///     Sums an array over several axes in stages, where that gives the bits of NumPy's one walk (see the file header).
        /// </summary>
        /// <param name="input">The array.</param>
        /// <param name="result">The fresh result in the loop's dtype, laid out in the iterator's order. Written only when this returns
        ///     true.</param>
        /// <param name="flags">Per axis, whether it is reduced.</param>
        /// <param name="keepdims">Whether <paramref name="result"/> has the reduced axes, with length 1.</param>
        /// <param name="loop">The loop's dtype.</param>
        /// <returns>False when the order of the additions matters and the stages don't keep it, when fewer than two axes are reduced, for
        ///     few elements, and when a test has turned <see cref="NumPySlabReduce"/> off.</returns>
        /// <remarks><c>[NDScoped]</c>: the stages' arrays are released on every way out.</remarks>
        [NDScoped]
        private unsafe bool TrySumInStages(NDArray input, NDArray result, bool[] flags, bool keepdims, NPTypeCode loop)
        {
            Shape shape = input.Shape;
            long[] dims = shape.dimensions, steps = shape.strides;
            int nd = dims.Length, axes = 0;
            long count = 1;
            for (int d = 0; d < nd; d++)
                if (flags[d] && dims[d] > 1)
                {
                    axes++;
                    count *= dims[d];
                }

            NPTypeCode type = input.GetTypeCode;
            if (NumPySlabReduce.Disabled || axes < 2 || input.size < StagedSumMinimum)
                return false;

            if (IsOrderFreeSum(type, loop, count))
            {
                // Outermost first. An axis that is gone moves the ones behind it forward.
                NDArray current = MergeNeighbours(input, flags, out bool[] reduced);
                (dims, steps, nd) = (current.Shape.dimensions, current.Shape.strides, reduced.Length);
                Span<bool> gone = stackalloc bool[nd];
                gone.Clear();
                while (true)
                {
                    int next = -1, place = 0;
                    for (int d = 0, at = 0; d < nd; d++)
                    {
                        if (gone[d])
                            continue;
                        if (reduced[d] && (next < 0 || Math.Abs(steps[d]) > Math.Abs(steps[next])))
                            (next, place) = (d, at);
                        at++;
                    }

                    if (next < 0)
                        break;
                    current = ReduceAddAlong(current, place, keepdims: false, dtype: loop, @out: null, initial: null, @where: null);
                    gone[next] = true;
                }

                return CopySameLayout(current, result, flags, keepdims);
            }

            // Integers whose sum leaves what float64 holds exactly: NumPy rounds each on its way into the iterator's buffer and adds row after
            // row to a few kept columns, which is the slab's loop over the rounded numbers. With the innermost axis reduced its buffers cut
            // the pairwise sums, and only the walk knows where. The cast is made only for what the slab's loop is sure to take.
            if (loop == NPTypeCode.Double && IntegerMaxMagnitude(type) >= 0)
            {
                for (int d = 0; d < nd; d++)
                    if (flags[d] && dims[d] > 1 && steps[d] is >= -1 and <= 1)
                        return false;
                return result.size * sizeof(double) <= NumPySlabReduce.MostBytes && NumPySlabReduce.TrySum(Cast(input, NPTypeCode.Double, copy: true), result, flags, keepdims);
            }

            if (type != loop || loop is not (NPTypeCode.Single or NPTypeCode.Double) || HasReversedOrBroadcastAxis(shape))
                return false;

            // The reduced axes that are one dense run with each other; the innermost has to be one of them.
            var run = new bool[nd];
            long elements = 1;
            for (int d = nd - 1; d >= 0; d--)
                if (flags[d] && !run[d] && dims[d] > 1 && steps[d] == elements)
                {
                    run[d] = true;
                    elements *= dims[d];
                    axes--;
                    d = nd;   // from the start: the axes may lie in any order in memory
                }

            if (elements < 2 || axes == 0)
                return false;

            // The runs' sums have to be added one after the other. The iterator does that while a kept axis is the innermost of those that are
            // left. With a reduced one there (rows that have a gap behind each), it would take their sums for a run and add them pairwise.
            int inner = -1;
            for (int d = 0; d < nd; d++)
                if (!run[d] && dims[d] > 1 && (inner < 0 || steps[d] < steps[inner]))
                    inner = d;
            if (flags[inner])
                return false;
            long zero = 0;
            NDArray rows = AddMulThroughIterator(input, run, keepdims: true, @out: null, @where: null, loop, (byte*)&zero, multiply: false);
            NPTypeCode into = result.GetTypeCode;
            new Utilities.UnmanagedSpan<byte>((byte*)result.Address + result.Shape.offset * into.SizeOf(), result.size * into.SizeOf()).Clear();
            var it = NumPyReduceIterator.Build(rows.Shape, flags, keepdims, result.Shape, null, false, false, NDIterBufferManager.CurrentBufferSize);
            RunAddMul(it, result, rows, null, loop, multiply: false, skip: 0);
            return true;
        }

        /// <summary>
        ///     A view of an array in which reduced axes that lie beside each other and go on in memory where the inner one ends are one axis.
        /// </summary>
        /// <param name="a">The array.</param>
        /// <param name="flags">Per axis, whether it is reduced.</param>
        /// <param name="merged">Receives the same for the view's axes.</param>
        /// <returns>The view, or <paramref name="a"/> itself when nothing can be merged. The kept axes are the same in both.</returns>
        private static NDArray MergeNeighbours(NDArray a, bool[] flags, out bool[] merged)
        {
            Shape shape = a.Shape;
            int nd = flags.Length, n = 0;
            long[] dims = new long[nd], steps = new long[nd];
            merged = new bool[nd];
            for (int d = 0; d < nd; d++)
                if (flags[d] && n > 0 && merged[n - 1] && steps[n - 1] == shape.dimensions[d] * shape.strides[d])
                    (dims[n - 1], steps[n - 1]) = (dims[n - 1] * shape.dimensions[d], shape.strides[d]);
                else
                    (dims[n], steps[n], merged[n++]) = (shape.dimensions[d], shape.strides[d], flags[d]);
            if (n == nd)
                return a;
            Array.Resize(ref merged, n);
            return new NDArray(a.Storage.Alias(new Shape(dims[..n], steps[..n], shape.offset, shape.bufferSize))) { TensorEngine = a.TensorEngine };
        }

        /// <summary>
        ///     The maximum or the minimum over several axes in stages, where that gives the bits of NumPy's one walk (see the file header).
        /// </summary>
        /// <param name="a">The array.</param>
        /// <param name="flags">Per axis, whether it is reduced; none of these axes is empty.</param>
        /// <param name="keepdims">Whether the result keeps the reduced axes with length 1.</param>
        /// <param name="op">The reduction, NumPy's NaN-skipping ones included.</param>
        /// <returns>The fresh result in the iterator's layout; null for the layouts and dtypes that <see cref="TryExactAxisMinMax(NDArray, int, MinMaxOp)"/>
        ///     declines, for fewer than two axes, for few elements, and where the order of the comparisons shows.</returns>
        /// <remarks><c>[NDScoped]</c>: the stages' arrays are released on every way out.</remarks>
        [NDScoped]
        private unsafe NDArray TryMaxMinInStages(NDArray a, bool[] flags, bool keepdims, MinMaxOp op)
        {
            Shape shape = a.Shape;
            long[] dims = shape.dimensions, steps = shape.strides;
            int nd = dims.Length, axes = 0;
            for (int d = 0; d < nd; d++)
                if (flags[d] && dims[d] > 1)
                    axes++;
            NPTypeCode type = a.GetTypeCode;
            bool inexact = NumPyMinMaxReduce.IsFloat(type);
            // A gap in the operand could hold a -0.0 that is none of its numbers, and a walk for the rare zero result doesn't pay.
            bool dense = shape.IsContiguous || shape.IsFContiguous;
            if (NumPySlabReduce.Disabled || axes < 2 || a.size < StagedSumMinimum || !NumPyMinMaxReduce.Supports(type) || inexact && !dense)
                return null;

            NDArray current = MergeNeighbours(a, flags, out bool[] reduced);
            (dims, steps, nd) = (current.Shape.dimensions, current.Shape.strides, reduced.Length);
            Span<bool> gone = stackalloc bool[nd];
            gone.Clear();
            while (true)
            {
                int next = -1, place = 0;
                for (int d = 0, at = 0; d < nd; d++)
                {
                    if (gone[d])
                        continue;
                    if (reduced[d] && (next < 0 || Math.Abs(steps[d]) > Math.Abs(steps[next])))
                        (next, place) = (d, at);
                    at++;
                }

                if (next < 0)
                    break;
                current = TryExactAxisMinMax(current, place, op);
                if (current is null)
                    return null;
                gone[next] = true;
            }

            if (inexact)
            {
                bool zero = false;
                for (long i = 0; i < current.size; i++)
                {
                    double one = type == NPTypeCode.Single ? ((float*)current.Address)[current.Shape.offset + i] : ((double*)current.Address)[current.Shape.offset + i];
                    if (double.IsNaN(one))
                        return null;
                    zero |= one == 0;
                }

                byte* first = (byte*)a.Address + shape.offset * type.SizeOf();
                if (zero && (type == NPTypeCode.Single ? NumPyMinMaxReduce.HasNegativeZero((float*)first, a.size) : NumPyMinMaxReduce.HasNegativeZero((double*)first, a.size)))
                    return null;
            }

            var it = NumPyReduceIterator.Build(shape, flags, keepdims, null, null, false, false, NDIterBufferManager.CurrentBufferSize);
            var result = NewArray(type, it.ResultDims.Length == 0 ? Shape.Scalar : new Shape(it.ResultDims, it.ResultStrides, copy: false), false);
            if (!CopySameLayout(current, result, flags, keepdims))
                return null;
            NumPySlabReduce.Runs++;
            return result.ndim == 0 ? result.PyArray_Return() : result;
        }

        /// <summary>Copies a dense array over another one of its kept axes, when both have them in the same order in memory.</summary>
        /// <param name="from">The array: the kept axes only.</param>
        /// <param name="to">The dense result.</param>
        /// <param name="flags">Per axis of the reduced operand, whether it was reduced.</param>
        /// <param name="keepdims">Whether <paramref name="to"/> has the reduced axes too.</param>
        /// <returns>False when the orders differ: nothing is copied.</returns>
        private static unsafe bool CopySameLayout(NDArray from, NDArray to, bool[] flags, bool keepdims)
        {
            Shape a = from.Shape, b = to.Shape;
            if (a.size != b.size || from.GetTypeCode != to.GetTypeCode)
                return false;
            for (int d = 0, k = 0; d < flags.Length; d++)
                if (!flags[d])
                {
                    if (a.dimensions[k] > 1 && a.strides[k] != b.strides[keepdims ? d : k])
                        return false;
                    k++;
                }

            long bytes = a.size * from.dtypesize;
            Buffer.MemoryCopy((byte*)from.Address + a.offset * from.dtypesize, (byte*)to.Address + b.offset * to.dtypesize, bytes, bytes);
            return true;
        }
    }
}
