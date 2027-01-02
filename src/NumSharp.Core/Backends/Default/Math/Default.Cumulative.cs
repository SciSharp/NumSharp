// NumPy's np.cumulative_sum and np.cumulative_prod (numpy/_core/fromnumeric.py) as DefaultEngine's members, with the body they share.

using System;
using NumSharp.Backends.Iteration;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        /// <inheritdoc />
        public override NDArray CumulativeSum(NDArray x, int? axis = null, DType dtype = null, NDArray @out = null, bool include_initial = false)
            => CumulativeFunc(x, add: true, axis, dtype, @out, include_initial);

        /// <inheritdoc />
        public override NDArray CumulativeProd(NDArray x, int? axis = null, DType dtype = null, NDArray @out = null, bool include_initial = false)
            => CumulativeFunc(x, add: false, axis, dtype, @out, include_initial);

        /// <summary>
        ///     NumPy's <c>_cumulative_func(x, func, axis, dtype, out, include_initial)</c>, the shared body of
        ///     <see cref="CumulativeSum"/> and <see cref="CumulativeProd"/>: <c>func.accumulate</c> is <see cref="ReduceCumAdd"/>
        ///     (<c>np.add.accumulate</c>) or <see cref="ReduceCumMul"/> (<c>np.multiply.accumulate</c>), always called with an integer
        ///     axis, so it never takes their flattening branch.
        /// </summary>
        /// <param name="x">The input; read as at least 1-D.</param>
        /// <param name="add">True for the sum (identity 0), false for the product (identity 1).</param>
        /// <param name="axis">The axis, or <c>null</c> (axis 0 of a 1-D input, an error otherwise).</param>
        /// <param name="dtype">The accumulator / result dtype, or <c>null</c> for the accumulate's own rule.</param>
        /// <param name="out">The output array, or <c>null</c>.</param>
        /// <param name="include_initial">Prepend the identity along the axis.</param>
        /// <returns>The result, or <paramref name="out"/> itself.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="x"/> is null.</exception>
        /// <exception cref="ValueError">A missing axis for an N-D input, or an ill-shaped <paramref name="out"/>.</exception>
        /// <exception cref="AxisError">An out-of-bounds axis reaching the accumulate.</exception>
        /// <exception cref="IndexError">An out-of-bounds axis on the <paramref name="out"/> + include branch.</exception>
        /// <remarks>Scoped by <c>[NDScoped]</c>: the at-least-1-D view, the slice of <paramref name="out"/>, the accumulate's result
        ///     before the identity is prepended and the identity block are released on return; the returned array and the caller's
        ///     arrays (built before the scope opened) are not.</remarks>
        [NDScoped]
        private NDArray CumulativeFunc(NDArray x, bool add, int? axis, DType dtype, NDArray @out, bool include_initial)
        {
            if (x is null) throw new ArgumentNullException(nameof(x));

            // x = np.atleast_1d(x): a 0-d input accumulates as a one-element 1-D array (cumulative_sum(5) is [5]).
            var x1 = NDArray.atleast_1d(x);
            int ndim = x1.ndim;
            int identity = add ? 0 : 1;

            int ax;
            if (axis is null)
            {
                // No flattening, unlike np.cumsum: the axis is required once there is more than one.
                if (ndim >= 2)
                    throw new ValueError("For arrays which have more than one dimension ``axis`` argument is required.");
                ax = 0;
            }
            else
            {
                ax = axis.Value;
            }

            if (@out is not null && include_initial)
            {
                // item = [slice(None)] * x_ndim; item[axis] = slice(1, None). Python's list assignment accepts -ndim..ndim-1
                // and raises IndexError beyond, BEFORE the accumulate would have raised its AxisError.
                if (ax < -ndim || ax >= ndim)
                    throw new IndexError("list assignment index out of range");
                int slot = ax < 0 ? ax + ndim : ax;
                var item = new Slice[ndim];
                for (int i = 0; i < ndim; i++)
                    item[i] = Slice.All;
                item[slot] = new Slice(1, null);

                // func.accumulate(x, axis=axis, dtype=dtype, out=out[tuple(item)]): the sums land after the first slot.
                var tail = @out[item];
                if (add)
                    ReduceCumAdd(x1, ax, dtype, tail);
                else
                    ReduceCumMul(x1, ax, dtype, tail);

                // item[axis] = 0; out[tuple(item)] = func.identity: the identity as the Python int it is (weak), cast into
                // out's dtype by the assignment.
                item[slot] = Slice.Index(0);
                @out[item] = identity;
                return @out;
            }

            // res = func.accumulate(x, axis=axis, dtype=dtype, out=out)
            var res = add ? ReduceCumAdd(x1, ax, dtype, @out) : ReduceCumMul(x1, ax, dtype, @out);
            if (include_initial)
            {
                // initial_shape = list(x.shape); initial_shape[axis] = 1 (the accumulate already validated the axis).
                var initialDims = (long[])x1.Shape.dimensions.Clone();
                initialDims[ax < 0 ? ax + ndim : ax] = 1;

                // np.full_like(res, func.identity, shape=initial_shape) is NumPy's empty_like(res, shape=...) followed by
                // copyto(..., casting='unsafe'): res's dtype and class, laid out like res.
                var initial = NDArray.empty_like(res, null, new Shape(initialDims, copy: false), 'K', null);
                UnmanagedStorage.Copyto(initial, identity, NPY_CASTING.NPY_UNSAFE_CASTING);

                // res = np.concat([initial, res], axis=axis)
                res = NDArray.concatenate(new[] { initial, res }, ax, null, null, "same_kind");
            }

            return res;
        }
    }
}
