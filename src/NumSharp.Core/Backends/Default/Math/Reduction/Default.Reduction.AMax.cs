using System;
using NumSharp.Backends.Kernels;
using NumSharp.Utilities;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        /// <summary>
        ///     NumPy's <c>np.max</c> / <c>np.amax</c> (<c>np.maximum.reduce</c>) over <paramref name="axis"/>, or over
        ///     every axis when it is null.
        /// </summary>
        /// <param name="arr">The array.</param>
        /// <param name="axis">The reduced axis (negative values count from the end), a tuple of axes reduced together in ONE
        ///     pass of NumPy's reduction iterator (the NaN and the +-0 tie NumPy's visiting order keeps; the empty tuple
        ///     reduces none: every output is its element), or null for every axis. A 0-d input accepts the INTEGERS 0 and -1
        ///     (NumPy's backward-compatibility rule) and nothing else; a tuple item gets no such allowance.</param>
        /// <param name="keepdims">Whether the reduced axes stay with length one.</param>
        /// <param name="dtype">The loop dtype (<c>dtype=</c>), or null for the input's.</param>
        /// <param name="out">NumPy's <c>out=</c>, or null; any keyword takes <see cref="MaxMinNumPy"/>.</param>
        /// <param name="initial">NumPy's <c>initial=</c>, or null.</param>
        /// <param name="where">NumPy's <c>where=</c> bool mask, or null.</param>
        /// <returns>The maximum (a read-only 0-d scalar for a full reduction), or
        ///     <paramref name="out"/> itself when given.</returns>
        /// <exception cref="NotSupportedException"><paramref name="dtype"/> together with a keyword.</exception>
        /// <exception cref="AxisError"><paramref name="axis"/> (or an item of a tuple) is out of range — checked before any
        ///     shortcut.</exception>
        /// <exception cref="ValueError">A tuple names an axis twice (<c>duplicate value in 'axis'</c>, after the out / where
        ///     checks); a <c>StringDType</c> max over two axes or more (<c>reduction operation 'maximum' is not
        ///     reorderable, so at most one axis may be specified</c>).</exception>
        /// <exception cref="ArgumentException">An empty reduction ("zero-size array to reduction operation maximum which has
        ///     no identity", NumPy's ValueError).</exception>
        /// <exception cref="TypeError">Fixed-width text, or a string <paramref name="dtype"/>: NumPy's refusal (its verbatim
        ///     text). A <c>StringDType</c> input computes.</exception>
        /// <exception cref="ValueError">A numeric <paramref name="dtype"/> over text that does not parse as that number
        ///     (NumPy casts the text first: <c>could not convert string to float</c>).</exception>
        /// <remarks><see cref="NDAnchoredAttribute"/>: the reduction engines read <paramref name="arr"/>'s raw address
        ///     (the float16 walks and the exact schedules among them), and every front door — <c>np.max</c>,
        ///     <c>np.amax</c>, <c>ndarray.max</c>, <see cref="AMax"/> — reaches them through this method, which opens no
        ///     scope; the weaver roots <paramref name="arr"/> until it returns, so a caller's temporary cannot be collected
        ///     under the kernel.</remarks>
        [NDAnchored]
        public override NDArray ReduceAMax(NDArray arr, NDAxis? axis, bool keepdims = false, DType dtype = null,
            NDArray @out = null, object initial = null, NDArray @where = null)
        {
            // A tuple: one axis or every axis is the integer / None route (NumPy's same flags); any other tuple is
            // maximum.reduce's own statements over the whole set (MaxMinOverAxisSet: the keyword path's reduction iterator),
            // which raise in NumPy's order.
            if (axis is { IsTuple: true } tuple)
            {
                if (ReductionArguments.TryIntegerForm(arr.ndim, tuple, out int? single))
                    return ReduceAMaxAlong(arr, single, keepdims, dtype, @out, initial, @where);
                return MaxMinOverAxisSet(arr, tuple, keepdims, dtype, @out, initial, @where, MinMaxOp.Max);
            }
            return ReduceAMaxAlong(arr, ReductionArguments.IntegerAxis(axis), keepdims, dtype, @out, initial, @where);
        }

        /// <summary>
        ///     The integer-axis and <c>None</c> routes of <see cref="ReduceAMax"/> (see it for the whole contract): the keyword
        ///     path, the text routes, and the exact schedules / kernels over one axis or every axis.
        /// </summary>
        /// <param name="arr">The array.</param>
        /// <param name="axis_">The reduced axis, or null for every axis; a 0-d input accepts 0 and -1.</param>
        /// <param name="keepdims">Whether the reduced axes stay with length one.</param>
        /// <param name="dtype">The loop dtype, or null for the input's.</param>
        /// <param name="out">NumPy's <c>out=</c>, or null.</param>
        /// <param name="initial">NumPy's <c>initial=</c>, or null.</param>
        /// <param name="where">NumPy's <c>where=</c>, or null.</param>
        /// <returns>The maximum (see <see cref="ReduceAMax"/>).</returns>
        /// <exception cref="NotSupportedException"><paramref name="dtype"/> together with a keyword.</exception>
        /// <exception cref="AxisError"><paramref name="axis_"/> is out of range.</exception>
        /// <exception cref="ArgumentException">An empty reduction (NumPy's ValueError text).</exception>
        /// <exception cref="TypeError">See <see cref="ReduceAMax"/>.</exception>
        /// <exception cref="ValueError">See <see cref="ReduceAMax"/>.</exception>
        /// <remarks><see cref="NDAnchoredAttribute"/>, as on <see cref="ReduceAMax"/>: the engines below read
        ///     <paramref name="arr"/>'s raw address, so the weaver roots it until this returns.</remarks>
        [NDAnchored]
        private NDArray ReduceAMaxAlong(NDArray arr, int? axis_, bool keepdims, DType dtype, NDArray @out, object initial,
            NDArray @where)
        {
            if (HasComplex64ReductionOperand(arr, dtype, @out) && !arr.Shape.IsEmpty)
                return MaxMinNumPy(arr, axis_, @out, keepdims, initial, @where, MinMaxOp.Max, dtype);

            // NumPy's out= / initial= / where=: ufunc.reduce's keyword path, the reduction iterator and the seeded exact
            // engines (MaxMinNumPy), whose prologue checks the arguments in NumPy's order. A keyword-less call keeps the
            // route below. dtype= has no keyword route: the keyword path's loop is promote_types(out, arr).
            if (@out is not null || initial is not null || @where is not null)
            {
                if (dtype is not null)
                    throw new NotSupportedException(
                        "TensorEngine.ReduceAMax: dtype= together with out=, initial= or where= is not implemented " +
                        "(np.maximum.reduce takes them together; the keyword path computes in promote_types(out, arr))");
                return MaxMinNumPy(arr, axis_, @out, keepdims, initial, @where, MinMaxOp.Max);
            }
            // Text, or a string dtype= request: NumPy's max checks its arguments first (the axis, and the dtype= class where
            // NumPy reads it), then refuses with its verbatim text (fixed width) or computes on the text (StringDType).
            // A numeric dtype= over text: NumPy casts the text to that number type first (a parse), then reduces the numbers.
            if (Strings.NDStringUfuncs.ParseForNumericReduce("max", arr, axis_, dtype) is { } parsed)
                return Strings.NDStringUfuncs.ReduceParsed(parsed, p => ReduceAMax(p, axis_, keepdims, dtype));
            // StringDType: NumPy's maximum.reduce computes (strings plan D18) once its checks passed.
            if (Strings.NDStringUfuncs.VStringReduces("max", arr, axis_, dtype))
                return Strings.NDVStringReduction.MaxMin(true, arr, axis_, keepdims, null, null, null);
            Strings.NDStringUfuncs.ThrowIfReduce("max", arr, axis_, dtype);
            // The ufunc reduce's axis check, before every shortcut below (empty, 0-d and one-element inputs included).
            ReductionArguments.CheckReduceAxis(arr.ndim, axis_);
            NPTypeCode? typeCode = UfuncLoopCode(dtype);
            var shape = arr.Shape;

            // Handle empty arrays - need to check axis-specific behavior
            if (shape.IsEmpty || shape.size == 0)
            {
                return HandleEmptyArrayMinMaxReduction(arr, axis_, keepdims, typeCode, "maximum");
            }

            if (shape.IsScalar || (shape.size == 1 && shape.NDim == 1))
                return HandleScalarReduction(arr, keepdims, typeCode, null);

            // float16 without a dtype= cast: NumPy's sequential HALF_maximum fold in its visiting order, bit for bit on every
            // layout (first NaN verbatim, first ±0) — Default.Reduction.MinMax.Half.cs, flat and per axis. A reduced axis of
            // extent 1 copies its lone elements there too, exactly as HandleTrivialAxisReduction would.
            if (arr.GetTypeCode == NPTypeCode.Half && (typeCode == null || typeCode == NPTypeCode.Half))
                return HalfMinMaxReduce(arr, axis_, keepdims, isMax: true, nanIgnore: false);

            // complex128 without a dtype= cast: NumPy's sequential CDOUBLE_maximum loop in NumPy's visiting order (the first
            // NaN wins verbatim, a tie keeps the earlier element), through the reduction iterator of the keyword path
            // (Default.Reduction.MinMax.Keywords.cs). The IL kernels below walk memory order, so a reversed axis returned
            // another NaN's bits.
            if (arr.GetTypeCode == NPTypeCode.Complex && (typeCode == null || typeCode == NPTypeCode.Complex))
                return MaxMinNumPy(arr, axis_, null, keepdims, null, null, MinMaxOp.Max);

            // A broadcast input (a stride-0 axis) without a dtype= cast: the exact engines decline it (a zero stride changes
            // NpyIter's axis sort — its ambiguous-comparison rule), and the IL kernels below match only the value; the
            // reduction iterator ports that sort, so the ±0 tie and the NaN bits are NumPy's here too.
            if (shape.IsBroadcasted && (typeCode == null || typeCode == arr.GetTypeCode))
                return MaxMinNumPy(arr, axis_, null, keepdims, null, null, MinMaxOp.Max);

            // bool reduced along its innermost axis (the smallest stride: one NumPy reduce-form call per output): NumPy's
            // BOOL_logical_or stops at the first deciding byte of each row, and so does the keyword path's bool loop, while
            // the IL axis kernel below reads every byte (0.19x NumPy on rows of 10,000). Both answers are exact (the op is
            // order-free), so this is the faster route only.
            if (arr.GetTypeCode == NPTypeCode.Boolean && axis_ != null && (typeCode == null || typeCode == NPTypeCode.Boolean)
                && ReducedAxisIsInnermost(shape, axis_.Value))
                return MaxMinNumPy(arr, axis_, null, keepdims, null, null, MinMaxOp.Max);

            if (axis_ == null)
            {
                // NumPy's exact flat schedule (coalesced runs, NumPy's buffering decision, chained contiguous / strided
                // calls — Default.Reduction.MinMax.Exact.cs) for a same-dtype reduction, so the float ±0-tie and
                // NaN-payload bits equal NumPy's on every non-broadcast layout; a dtype= request, a broadcast input or an
                // unsupported dtype declines (null) to the IL kernel below, as before.
                var r = typeCode == null || typeCode == arr.GetTypeCode
                    ? TryExactFlatMinMaxScalar(arr, MinMaxOp.Max)
                    : null;
                r ??= NewScalar(max_elementwise_il(arr, typeCode));
                if (keepdims) { var ks = new long[arr.ndim]; for (int i = 0; i < arr.ndim; i++) ks[i] = 1; r.Storage.Reshape(new Shape(ks, copy: false)); }
                else if (!r.Shape.IsScalar && r.Shape.size == 1 && r.ndim == 1) r.Storage.Reshape(Shape.Scalar);
                return r.PyArray_Return();
            }

            var axis = NormalizeAxis(axis_.Value, arr.ndim);
            var outputType = typeCode ?? arr.GetTypeCode;

            if (shape[axis] == 1)
                return HandleTrivialAxisReduction(arr, axis, keepdims, outputType, null);

            // NumPy's exact per-element schedule (ROW simd_reduce_c / strided 8-accumulator unroll / SLAB sequential
            // fold — see Default.Reduction.MinMax.Exact.cs): the float ±0-tie and NaN-payload bits equal NumPy's on
            // every non-broadcast layout. Only a same-dtype reduction qualifies (a dtype= request keeps the casting
            // kernel); null = declined (broadcast input, unsupported dtype) → the kernels below, as before.
            if (outputType == arr.GetTypeCode)
            {
                var exact = TryExactAxisMinMax(arr, axis, MinMaxOp.Max);
                if (exact is not null)
                {
                    if (keepdims)
                        ExpandReducedAxis(exact, arr.Shape, axis);
                    // Same PyArray_Return rule as ExecuteAxisReduction: a fresh 0-d result is a read-only scalar.
                    return exact.PyArray_Return();
                }
            }

            return ExecuteAxisReduction(arr, axis, keepdims, outputType, ReductionOp.Max);
        }
    }
}
