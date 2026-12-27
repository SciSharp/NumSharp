using System;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Kernels;
using NumSharp.Utilities;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        /// <summary>
        ///     <c>np.sum</c> / <c>ndarray.sum</c> / <c>np.add.reduce</c>: the add reduction of <paramref name="arr"/>
        ///     over <paramref name="axis"/> (every axis when null), computed the way NumPy's
        ///     <c>PyUFunc_ReduceWrapper</c> computes it — the result is first assigned the loop's IDENTITY (+0.0 for an
        ///     inexact loop, 0 / False otherwise) and only then does the add loop run over every element. A sum of only
        ///     negative zeros is therefore +0.0 (each part of a complex), including the one-element and length-1-axis
        ///     reductions that look like a plain copy.
        /// </summary>
        /// <param name="arr">The array to reduce; any dtype and any layout (contiguous, strided, reversed, F, broadcast, 0-d).</param>
        /// <param name="axis">The axis to reduce (negative counts from the last), a tuple of axes reduced together (the empty
        /// tuple reduces none: every output is the identity plus its one element), or null to reduce every axis. A 0-d
        /// array also accepts the INTEGERS 0 and -1, which ufunc.reduce reads as "every axis" (NumPy's
        /// backward-compatibility rule); a tuple item gets no such allowance.</param>
        /// <param name="keepdims">When true the reduced axes stay in the result with length 1.</param>
        /// <param name="dtype">NumPy's <c>dtype=</c>: the LOOP dtype — every element is cast to it (unsafely, element by
        /// element) before it is added, and the sum is computed and returned in it. Null selects the NEP 50 accumulator
        /// (int64 for bool and signed integers, uint64 for unsigned integers and Char, the input dtype otherwise).</param>
        /// <param name="out">NumPy's <c>out=</c>, an array of the result's shape that receives the sum and is returned, or
        /// null for a fresh result. With it the call is NumPy's <c>add.reduce</c> with an out operand
        /// (<see cref="ReduceIntoOut"/>): the reduce prologue checks it first (read-only, rank, length: NumPy's texts), the
        /// loop is <paramref name="dtype"/>, else <c>promote_types(out.dtype, arr.dtype)</c> WITHOUT the NEP 50 widening (an
        /// int8 sum into a bool out wraps in int8 and stores False for [100, 100, 56]; a float32 sum into a float64 out adds
        /// in float64), and the result reaches it with an unsafe cast (see the remarks for the one residual).</param>
        /// <param name="initial">NumPy's <c>initial=</c>: the start value of every output instead of the identity, or null.
        /// With it (or with <paramref name="where"/>) the call is PyUFunc_ReduceWrapper's keyword path
        /// (<see cref="AddMulNumPy"/>).</param>
        /// <param name="where">NumPy's <c>where=</c> mask of the elements to add, or null (a 0-d true mask is no mask).</param>
        /// <returns>The sum: a read-only 0-d scalar for a full reduction without keepdims, otherwise a fresh array (or
        /// <paramref name="out"/>).</returns>
        /// <exception cref="AxisError"><paramref name="axis"/> (or an item of a tuple) is out of range for
        /// <paramref name="arr"/>'s rank.</exception>
        /// <exception cref="ValueError"><paramref name="out"/> is read-only, or has the wrong rank or a length that cannot hold
        /// the result (the reduce prologue's texts); an <paramref name="initial"/> the loop cannot hold; a tuple names an
        /// axis twice (<c>duplicate value in 'axis'</c>, after the out / where checks and every item's bounds); a
        /// <c>StringDType</c> sum over two axes or more (<c>reduction operation 'add' is not reorderable, so at most one
        /// axis may be specified</c>).</exception>
        /// <exception cref="IncorrectShapeException"><paramref name="out"/> or <paramref name="where"/> does not broadcast
        /// against the input (NumPy's "remapped shapes" text).</exception>
        /// <exception cref="ArgumentException"><paramref name="where"/> is not a bool array (NumPy's TypeError text).</exception>
        /// <exception cref="OverflowError">An integer <paramref name="initial"/> past the loop's range.</exception>
        /// <exception cref="TypeError">A C# scalar as <paramref name="out"/>, a complex <paramref name="initial"/> for a real
        /// loop, or NumPy's text refusals.</exception>
        /// <remarks>
        ///     <para>
        ///     The loop dtype decides the arithmetic, so three dtype relations are told apart before anything is summed:
        ///     the default accumulator (or a <c>dtype=</c> naming it) and the input's own dtype keep the existing
        ///     same-type / widening kernels; any OTHER loop casts the input first (<see cref="ReduceAddInCastLoop"/>),
        ///     exactly NumPy's semantics (its buffered iterator casts each element before the add loop sees it). The
        ///     kernels only ever converted per element for a few widening pairs: float→int accumulated in double and
        ///     truncated the TOTAL, a negative int saturated into an unsigned loop, and a complex / float16 loop read the
        ///     input buffer as its own dtype (out-of-bounds reads, a CLR crash for complex→real).
        ///     </para>
        ///     <para>
        ///     The bool loop is NumPy's logical-OR add (<c>True + True</c> is <c>True</c>), i.e. <c>np.any</c>.
        ///     </para>
        ///     <para>
        ///     With <paramref name="out"/> the sum is computed in the loop dtype and copied into out with an unsafe cast, so
        ///     an out of another dtype receives NumPy's cast of the loop's result. NumPy differs in one place: past one buffer
        ///     fill (<c>np.getbufsize()</c> elements) its iterator carries the partial sum through out's dtype between fills,
        ///     where this route rounds into out once.
        ///     </para>
        /// </remarks>
        public override NDArray ReduceAdd(NDArray arr, NDAxis? axis, bool keepdims = false, DType dtype = null, NDArray @out = null,
            object initial = null, NDArray @where = null)
        {
            // A tuple. NumPy builds the same reduction flags for a tuple of ONE axis as for that integer, and for a tuple of
            // EVERY axis as for None, so those take the integer / None routes below (their exact schedules, their text
            // routes). Any other tuple - a set of two axes or more short of every axis, the empty tuple of an input with
            // dimensions, or a tuple NumPy refuses - is add.reduce's own statements through the reduction iterator over the
            // whole set at once (AddMulNumPy from the identity), which raise in NumPy's order: the out / where converters,
            // each item's bounds, then the repeat.
            if (axis is { IsTuple: true } tuple)
            {
                if (ReductionArguments.TryIntegerForm(arr.ndim, tuple, out int? single))
                    return ReduceAddAlong(arr, single, keepdims, dtype, @out, initial, @where);
                return AddMulNumPy(arr, tuple, keepdims, dtype, @out, initial, IsTrueScalarMask(@where) ? null : @where,
                    multiply: false);
            }
            return ReduceAddAlong(arr, ReductionArguments.IntegerAxis(axis), keepdims, dtype, @out, initial, @where);
        }

        /// <summary>
        ///     The integer-axis and <c>None</c> routes of <see cref="ReduceAdd"/>: NumPy's add.reduce over
        ///     <paramref name="axis_"/> (every axis when null), with the schedules and the shortcuts each route keeps (see
        ///     <see cref="ReduceAdd"/> for the whole contract).
        /// </summary>
        /// <param name="arr">The array to reduce.</param>
        /// <param name="axis_">The axis (negative counts from the last), or null for every axis; a 0-d input also accepts 0
        ///     and -1 (ufunc.reduce's backward-compatibility rule).</param>
        /// <param name="keepdims">When true the reduced axes stay with length 1.</param>
        /// <param name="dtype">The loop dtype, or null for NumPy's resolution.</param>
        /// <param name="out">NumPy's <c>out=</c>, or null.</param>
        /// <param name="initial">NumPy's <c>initial=</c>, or null.</param>
        /// <param name="where">NumPy's <c>where=</c>, or null.</param>
        /// <returns>The sum (see <see cref="ReduceAdd"/>).</returns>
        /// <exception cref="AxisError"><paramref name="axis_"/> is out of range.</exception>
        /// <exception cref="ValueError">See <see cref="ReduceAdd"/>.</exception>
        /// <exception cref="IncorrectShapeException">See <see cref="ReduceAdd"/>.</exception>
        /// <exception cref="ArgumentException">See <see cref="ReduceAdd"/>.</exception>
        /// <exception cref="OverflowError">See <see cref="ReduceAdd"/>.</exception>
        /// <exception cref="TypeError">See <see cref="ReduceAdd"/>.</exception>
        private NDArray ReduceAddAlong(NDArray arr, int? axis_, bool keepdims, DType dtype, NDArray @out, object initial,
            NDArray @where)
        {
            // initial= / where=: PyUFunc_ReduceWrapper's statements through NumPy's reduction iterator (AddMulNumPy) — the
            // start value replaced, the masked runs. Python's where=True (a 0-d true mask) is no mask, and add has an
            // identity, so such a call is the plain call below.
            if (IsTrueScalarMask(@where))
                @where = null;
            if (initial is not null || @where is not null)
                return AddMulNumPy(arr, axis_, keepdims, dtype, @out, initial, @where, multiply: false);

            // out=: add.reduce with an out operand (ReduceIntoOut) — the text routes into out, the reduce prologue on
            // (out, arr), the loop promote_types(out, arr) when dtype= is null (NumPy adds no NEP 50 widening once out is
            // given), the unsafe store. It computes the sum through this method again without out, so every route below
            // runs without one.
            if (@out is not null)
                return ReduceIntoOut("sum", arr, axis_, keepdims, dtype, @out);

            // StringDType: NumPy's add.reduce computes (strings plan D18) once its checks passed — the axis, the dtype=
            // loop resolution, one axis at most, an empty reduction's identity.
            if (Strings.NDStringUfuncs.VStringReduces("sum", arr, axis_, dtype, @out))
                return Strings.NDVStringReduction.Sum(arr, axis_, keepdims, @out);
            // Fixed-width text, or a string dtype= request: NumPy's sum checks its arguments first (the axis, and the dtype=
            // class where NumPy reads it), then refuses with its verbatim text.
            Strings.NDStringUfuncs.ThrowIfReduce("sum", arr, axis_, dtype);
            NPTypeCode? typeCode = UfuncLoopCode(dtype);
            var shape = arr.Shape;
            var inputType = arr.GetTypeCode;
            var accumulatorType = inputType.GetAccumulatingType();
            // NumPy's loop dtype: the dtype= request, else the NEP 50 accumulator (an out= never reaches this point: the
            // out= rule above resolved the loop and computes the sum through here without out).
            var loopType = typeCode ?? accumulatorType;

            if (shape.IsEmpty)
            {
                // The UNINITIALIZED shape sentinel (not a size-0 array — that is the next branch): the identity of the loop.
                var defaultVal = loopType.GetDefaultValue();
                if (@out is not null) { @out.SetAtIndex(defaultVal, 0); return @out; }
                return NewScalar(defaultVal);
            }

            // A char loop (dtype=char; no input's accumulator is char) is NumSharp's uint16 proxy, which the add kernels
            // have no loop for: the sum in the uint16 loop, handed back as char (ReduceInCharLoop).
            if (loopType == NPTypeCode.Char)
                return ReduceInCharLoop(arr, axis_, keepdims, product: false);

            if (shape.size == 0)
                return HandleEmptyArrayReduction(arr, axis_, keepdims, typeCode, @out, ReductionOp.Sum);

            // The flat sum of a float loop is NumPy's exact add.reduce — the identity start, NpyIter's call schedule and a
            // pairwise sum per call — whether the input already is the loop dtype or is cast into it (NumPyAddReduce). One
            // element keeps SumOfOneElement below; a broadcast operand and the rest of the engine's declines keep the
            // routes that follow.
            if (axis_ == null && shape.size > 1 && NumPyAddReduce.SupportsLoop(loopType))
            {
                var exact = TryExactFlatSum(arr, keepdims, loopType, @out);
                if (exact is not null)
                    return exact;
            }

            // An axis that leaves ONE output — a 1-D operand's only axis, or any axis whose siblings all have extent 1
            // ((n,1) along 0, (1,n,1) along 1) — is the flat reduction in NumPy: its iterator drops the extent-1 axes, so
            // the call schedule is the axis=None one, np.getbufsize() fills of a cast loop included. The axis routes
            // below summed a cast loop's whole cast copy in one pairwise call instead (float64 -> float32 over 20,000
            // elements: 0x4706ada8 where NumPy gives 0x4706ada6; plan docs/plans/api-parameter-parity.md, item X5).
            // A cast-free loop over a forward axis stays on the axis kernel: both routes are then one pairwise call over
            // the run, and the kernel measured 10-20 % faster for it (1-D float64 at 100K: 6.2 vs 7.4 µs). A REVERSED
            // axis takes the flat engine even without a cast: NumPy walks it in logical order (DONT_NEGATE_STRIDES),
            // the flat engine does too, and the axis kernel walks memory order (finding 5 of the plan).
            if (axis_ != null && shape.size > 1 && @out is null && NumPyAddReduce.SupportsLoop(loopType))
            {
                int oneAxis = NormalizeAxis(axis_.Value, shape.NDim);
                if (IsOnlyNonUnitAxis(shape, oneAxis) && (loopType != inputType || shape.strides[oneAxis] < 0))
                {
                    var exact = TryExactOneOutputAxisSum(arr, oneAxis, keepdims, loopType);
                    if (exact is not null)
                        return exact;
                }
            }

            // ONE element per output — a one-element input reduced flat (or over its only axis; a 0-d input reads axis 0
            // and -1 as every axis) — is still identity + x in NumPy, never a copy of x. HandleScalarReduction stays the
            // copy amin/amax need (they have no identity). Taken before the cast-loop and bool-loop branches: the
            // identity add casts the lone element into any loop itself (WriteIdentityPlus), and for a bool loop
            // False OR bool(x) is that cast, so the cast copy those branches would make first is one allocation and one
            // pass too many.
            if (shape.size == 1 && (axis_ == null || shape.NDim <= 1))
            {
                if (axis_ != null)
                {
                    if (shape.NDim == 0)
                    {
                        if (axis_.Value != 0 && axis_.Value != -1)
                            throw new AxisError(axis_.Value, 0);
                    }
                    else
                        NormalizeAxis(axis_.Value, shape.NDim);
                }

                return SumOfOneElement(arr, keepdims, loopType, @out);
            }

            // A length-1 axis gives every output exactly one element: identity + x again (HandleTrivialAxisReduction's
            // copy stays for amin/amax/nanmin/nanmax, which have no identity) — before the cast loop for the same reason.
            if (axis_ != null && shape.NDim > 0)
            {
                var unitAxis = NormalizeAxis(axis_.Value, arr.ndim);
                if (shape[unitAxis] == 1)
                    return SumOverLengthOneAxis(arr, unitAxis, keepdims, loopType, @out);
            }

            // A bool sum along an axis is the count of its nonzero elements: exact in int64, and in float64 (a count never
            // reaches 2^53), whatever the order. np.evaluate's CountNonzero axis stream counts a C- or F-contiguous operand
            // in NumPy's result layout; the axis kernel walked every output's column one element at a time (np.sum(bool
            // (2500,4000), axis=0, dtype=float64) took 27 ms, NumPy 5 ms; plan item X7).
            if (axis_ != null && inputType == NPTypeCode.Boolean && @out is null
                && (loopType == NPTypeCode.Int64 || loopType == NPTypeCode.Double))
            {
                var counted = TryCountBoolAxisSum(arr, NormalizeAxis(axis_.Value, arr.ndim), keepdims, loopType);
                if (counted is not null)
                    return counted;
            }

            // An operand with a REVERSED or a BROADCAST axis (a stride <= 0 on an axis longer than 1) in an inexact loop:
            // NumPy's reduction iterator keeps every axis in its logical order (DONT_NEGATE_STRIDES) and lets a stride-0
            // operand abstain from its axis sort, so a reversed axis is added from its first logical element and a
            // broadcast row is one call of the add loop. The axis kernels below walk memory order (plan
            // api-parameter-parity finding 5, X12 for a broadcast axis), and the flat engine above declines a broadcast
            // operand (finding 10: NumPy's per-row calls). ReduceAddThroughIterator is the port of that iterator with
            // NumPy's add loops, a cast loop's buffer fills included. Integer and bool loops are exact in any order and keep
            // their kernels; a decimal input, or a cast without dynamic code, keeps the routes the flat engine keeps them on.
            if (@out is null && shape.size > 1 && NumPyAddReduce.SupportsLoop(loopType) && HasReversedOrBroadcastAxis(shape)
                && inputType != NPTypeCode.Decimal && (inputType == loopType || DirectILKernelGenerator.Enabled))
            {
                var flags = new bool[shape.NDim];
                if (axis_ is null)
                    Array.Fill(flags, true);
                else
                    flags[NormalizeAxis(axis_.Value, shape.NDim)] = true;
                return ReduceAddThroughIterator(arr, flags, keepdims, loopType);
            }

            // A cast loop over a contiguous run LONGER than NumPy's buffer: the buffered iterator casts and sums one fill
            // (np.getbufsize() elements) at a time, each a pairwise sum of its own, where the cast copy below sums the whole
            // run in one pairwise call - np.mean of an int64 row of 20,000 elements missed its last bits. The reduction
            // iterator has the fills; it also needs no cast copy. Runs of a fill or less are one call on both sides.
            if (axis_ != null && loopType != inputType && @out is null && NumPyAddReduce.SupportsLoop(loopType)
                && inputType != NPTypeCode.Decimal && DirectILKernelGenerator.Enabled
                && IsRunLongerThanTheBuffer(shape, axis_.Value)
                && !IsExactIntegerWideningAxisSum(arr, axis_.Value, inputType, loopType))
            {
                var flags = new bool[shape.NDim];
                flags[NormalizeAxis(axis_.Value, shape.NDim)] = true;
                return ReduceAddThroughIterator(arr, flags, keepdims, loopType);
            }

            // A loop dtype that is neither the input's own nor its default accumulator: NumPy casts every element into it
            // before the add loop runs, so the cast copy is reduced in its own dtype (no kernel converts per element for
            // every such pair — see the remarks). The axis kernels' own widening paths are NOT the cast copy's order in
            // general — float32 -> float64 and float16 -> float32 summed a contiguous axis differently from NumPy — but
            // float32 -> float64 over a non-innermost axis is (IsSequentialWideningAxisSum), and so is an integer ->
            // float64 sum the axis kernel provably computes exactly (IsExactIntegerWideningAxisSum): both run directly.
            if (loopType != inputType && loopType != accumulatorType
                && !(axis_ != null && (IsSequentialWideningAxisSum(arr, axis_.Value, inputType, loopType)
                                       || IsExactIntegerWideningAxisSum(arr, axis_.Value, inputType, loopType))))
                return ReduceAddInCastLoop(arr, axis_, keepdims, loopType, @out);

            // NumPy's bool add loop is logical OR: a bool loop over a bool input is np.any (identity False).
            if (loopType == NPTypeCode.Boolean)
                return ReduceAddBooleanLoop(arr, axis_, keepdims, @out);

            if (axis_ == null)
                return HandleElementWiseSum(arr, keepdims, typeCode, @out);

            var axis = NormalizeAxis(axis_.Value, arr.ndim);
            var outputType = loopType;

            // Half AXIS sum: reproduce NumPy's HALF_add reduce (float32 intermediate, narrowed per
            // inner-loop call) in a FLOAT32 shadow accumulator, then narrow to Half ONCE. The NDIter
            // HalfSumKernel rounds the shadow to float16 precision (RoundToF16) per call — PINNED
            // (contiguous reduced axis) folds the stripe in float32 pairwise (ones(4096)->4096); SLAB
            // (reduced axis outer) rounds per step and SATURATES (ones((4096,3),axis=0)->2048). The
            // float32 shadow (vs re-widening the half accumulator from memory every step) + the
            // in-place RoundToF16 is what makes the large-kept SLAB beat NumPy instead of losing to
            // its hardware F16C. The OLD Double-accumulator path returned 4096 for that SLAB case — a
            // real divergence this fixes. dtype=float16 on a float16 input IS this loop (NumPy runs the same
            // HALF_add), so the explicit spelling takes it too; other loops arrived here already cast.
            if (arr.typecode == NPTypeCode.Half && loopType == NPTypeCode.Half)
            {
                // Both temporaries are this branch's own intermediates: `wide` is consumed by the
                // narrowing astype COPY, and `halfResult` is element-copied into @out when one is
                // given — leaving either undisposed stranded a pooled buffer per f16 axis sum
                // (caught by UndisposedIntermediateTests via the instance oracle tier, 2026-09-18).
                var wide = ExecuteAxisReduction(arr, axis, keepdims, NPTypeCode.Single, ReductionOp.Sum);
                NDArray halfResult;
                try
                {
                    halfResult = wide.astype(NPTypeCode.Half);
                }
                finally
                {
                    wide.Dispose();
                }
                if (@out is null) return halfResult.PyArray_Return();
                try
                {
                    for (long i = 0; i < halfResult.size; i++) @out.SetAtIndex(halfResult.GetAtIndex(i), i);
                }
                finally
                {
                    halfResult.Dispose();
                }
                return @out;
            }

            return ExecuteAxisReduction(arr, axis, keepdims, outputType, ReductionOp.Sum);
        }

        /// <summary>
        ///     Whether some axis of <paramref name="shape"/> longer than 1 has a stride of 0 (a broadcast view) or a negative
        ///     one (a reversed view): the layouts whose sum NumPy's reduction iterator orders differently from the axis
        ///     kernels' memory walk and the flat engine's broadcast decline.
        /// </summary>
        /// <param name="shape">The operand's shape.</param>
        /// <returns>True when such an axis exists; extent-1 axes never count (NumPy's iterator drops them).</returns>
        private static bool HasReversedOrBroadcastAxis(Shape shape)
        {
            var dims = shape.dimensions;
            var strides = shape.strides;
            for (int d = 0; d < dims.Length; d++)
                if (dims[d] > 1 && strides[d] <= 0)
                    return true;
            return false;
        }

        /// <summary>
        ///     Whether a reduction along <paramref name="axis"/> sums RUNS that NumPy's buffered iterator cuts: the axis is
        ///     the operand's innermost one in memory (each output is then a pairwise sum over the axis, not one addition per
        ///     outer step) and holds more elements than one buffer fill (<see cref="np.getbufsize"/>, thread-local).
        /// </summary>
        /// <param name="shape">The operand's shape.</param>
        /// <param name="axis">The reduced axis (negative counts from the last; out of range returns false so the route that
        /// follows raises NumPy's AxisError).</param>
        /// <returns>True when a cast loop over the axis takes more than one fill per output.</returns>
        private static bool IsRunLongerThanTheBuffer(Shape shape, int axis)
        {
            int nd = shape.NDim;
            if (axis < -nd || axis >= nd)
                return false;
            int ax = axis < 0 ? axis + nd : axis;
            if (shape.dimensions[ax] <= NDIterBufferManager.CurrentBufferSize)
                return false;
            // A kept axis with a strictly smaller stride is iterated inside the reduced one: every output is then a
            // sequential sum in both routes, whatever the fills. (A tie counts as a run: the iterator decides it.)
            long axisStride = Math.Abs(shape.strides[ax]);
            for (int d = 0; d < nd; d++)
                if (d != ax && shape.dimensions[d] > 1 && Math.Abs(shape.strides[d]) < axisStride)
                    return false;
            return true;
        }

        /// <summary>
        ///     Whether <c>np.sum(arr, axis, dtype=float64)</c> of a float32 <paramref name="arr"/> may run the axis kernel's
        ///     own float32 → float64 path instead of reducing a cast copy: when the reduced axis is NOT the operand's
        ///     smallest-|stride| axis, every output is a SEQUENTIAL sum (<c>out += next slab</c>) in both NumPy's buffered
        ///     loop and that kernel, and the per-element conversion is exact, so the bits are the cast copy's — 10 of 10
        ///     probed layouts (C, F, strided rows / columns, reversed, 3-D, transposed 3-D), and NumPy itself on C axis 0 /
        ///     F axis 1. Over the innermost axis NumPy sums each output pairwise, which only the cast copy reproduces (the
        ///     kernel differed on all 8 such probes), so that case keeps the copy.
        /// </summary>
        /// <param name="arr">The operand.</param>
        /// <param name="axis">The reduced axis (negative counts from the last; out of range returns false so the copy
        /// route raises NumPy's AxisError).</param>
        /// <param name="src">The input dtype.</param>
        /// <param name="loop">The loop dtype.</param>
        /// <returns>True for a float32 → float64 reduction over a non-innermost axis of a non-broadcast operand.</returns>
        private static bool IsSequentialWideningAxisSum(NDArray arr, int axis, NPTypeCode src, NPTypeCode loop)
        {
            if (src != NPTypeCode.Single || loop != NPTypeCode.Double)
                return false;
            var shape = arr.Shape;
            int nd = shape.NDim;
            if (axis < -nd || axis >= nd || nd < 2 || shape.IsBroadcasted)
                return false;
            int ax = axis < 0 ? axis + nd : axis;
            if (shape.dimensions[ax] < 2)
                return false;
            long axisStride = Math.Abs(shape.strides[ax]);
            for (int d = 0; d < nd; d++)
                if (d != ax && shape.dimensions[d] > 1 && Math.Abs(shape.strides[d]) < axisStride)
                    return true;   // some kept axis is strictly tighter: the reduced axis is not the innermost
            return false;          // (a tie — two axes of one stride — counts as innermost and keeps the copy)
        }

        /// <summary>
        ///     Whether <c>np.sum(arr, axis, dtype=float64)</c> of an integer <paramref name="arr"/> may run the axis kernel
        ///     (its integer → float64 widening path) instead of reducing a cast copy, because the kernel's result is then
        ///     provably NumPy's bits:
        ///     <list type="bullet">
        ///         <item>an input of 32 bits or less whose largest possible sum, <c>axis length × max |x|</c>, is at most
        ///         2^53: every partial sum is an integer float64 holds exactly, so every summation order (NumPy's pairwise
        ///         innermost order, the kernel's accumulators) gives the same result;</item>
        ///         <item>an int64 / uint64 input over a NON-innermost axis: its sums can round, but every route the
        ///         kernel takes for these two pairs is sequential per output (the widening kernel keeps them off its
        ///         multi-accumulator path), which is NumPy's slab order (<c>out += next slab</c>), and the per-element
        ///         conversion is the same correctly rounded one NumPy's cast makes.</item>
        ///     </list>
        /// </summary>
        /// <param name="arr">The operand.</param>
        /// <param name="axis">The reduced axis (negative counts from the last; out of range returns false so the copy
        /// route raises NumPy's AxisError).</param>
        /// <param name="src">The input dtype.</param>
        /// <param name="loop">The loop dtype.</param>
        /// <returns>True when the axis kernel's sum is NumPy's; false keeps the cast copy (an int64 / uint64 innermost
        /// axis, which NumPy sums pairwise, or a bound that does not hold).</returns>
        private static bool IsExactIntegerWideningAxisSum(NDArray arr, int axis, NPTypeCode src, NPTypeCode loop)
        {
            if (loop != NPTypeCode.Double)
                return false;
            // The largest magnitude one element of the input dtype holds; 0 marks a 64-bit integer (no useful bound).
            double maxAbs = IntegerMaxMagnitude(src);
            if (maxAbs < 0)
                return false;
            var shape = arr.Shape;
            int nd = shape.NDim;
            if (axis < -nd || axis >= nd || shape.IsBroadcasted)
                return false;
            int ax = axis < 0 ? axis + nd : axis;
            if (maxAbs > 0)
                return shape.dimensions[ax] * maxAbs <= 9007199254740992.0;   // 2^53, computed in double: no overflow

            // int64 / uint64: only where some kept axis is strictly tighter than the reduced one (a slab reduction).
            if (nd < 2 || shape.dimensions[ax] < 2)
                return false;
            long axisStride = Math.Abs(shape.strides[ax]);
            for (int d = 0; d < nd; d++)
                if (d != ax && shape.dimensions[d] > 1 && Math.Abs(shape.strides[d]) < axisStride)
                    return true;
            return false;
        }

        /// <summary>
        ///     The largest magnitude one element of an integer, bool or char dtype holds — the bound that makes a sum of
        ///     <c>n</c> such elements exact in float64 whenever <c>n × bound ≤ 2^53</c> (every partial sum is then an
        ///     integer float64 holds, so every summation order gives the same, correctly rounded result).
        /// </summary>
        /// <param name="src">The element dtype.</param>
        /// <returns>The bound (1 for bool, 255 for uint8, 2^31 for int32, …); 0 for int64 / uint64, whose elements alone
        /// can exceed 2^53 (no useful bound); -1 for a dtype that is not an integer, bool or char.</returns>
        private static double IntegerMaxMagnitude(NPTypeCode src) => src switch
        {
            NPTypeCode.Boolean => 1.0,
            NPTypeCode.SByte => 128.0,
            NPTypeCode.Byte => 255.0,
            NPTypeCode.Int16 => 32768.0,
            NPTypeCode.UInt16 or NPTypeCode.Char => 65535.0,
            NPTypeCode.Int32 => 2147483648.0,
            NPTypeCode.UInt32 => 4294967295.0,
            NPTypeCode.Int64 or NPTypeCode.UInt64 => 0.0,
            _ => -1.0,
        };

        /// <summary>
        ///     <c>np.sum(arr, axis)</c> of a bool <paramref name="arr"/> in the int64 or float64 loop, as the count of its
        ///     nonzero elements (NumPy's bool → number cast is <c>x != 0</c>, so a count is the sum exactly, in any order).
        ///     Served by the CountNonzero axis stream (<see cref="TryStream"/>), which reads a C- or F-contiguous operand in
        ///     place and returns the counts in that operand's order (C for C, F for F), NumPy's K-order reduction layout.
        /// </summary>
        /// <param name="arr">A bool operand with at least one element.</param>
        /// <param name="axis">The normalized reduced axis.</param>
        /// <param name="keepdims">Keep the reduced axis with length 1.</param>
        /// <param name="loopType">Int64 (np.sum's default bool loop) or Double (a <c>dtype=float64</c> request).</param>
        /// <returns>The sums, a read-only 0-d scalar when every axis is reduced without keepdims; null when the operand is
        /// neither C- nor F-contiguous, does not stream, or dynamic code is unavailable (the caller's routes then run). A
        /// keepdims result owns its data, as NumPy's reduction result does.</returns>
        private NDArray TryCountBoolAxisSum(NDArray arr, int axis, bool keepdims, NPTypeCode loopType)
        {
            var shape = arr.Shape;
            if (!DirectILKernelGenerator.Enabled || shape.size == 0 || !(shape.IsContiguous || shape.IsFContiguous))
                return null;

            // The counts are taken WITHOUT keepdims: the axis is re-inserted below on the fresh counts, at NumPy's place.
            var counts = TryStream(NDExpr.CountNonzero(NDExpr.Arr(arr), axis, false));
            if (counts is null)
                return null;
            if (loopType == NPTypeCode.Double)
            {
                // Exact: a count is an integer below 2^53. astype keeps the counts' layout (order 'K').
                var wide = counts.astype(np.float64, copy: true);
                counts.Dispose();
                counts = wide;
            }

            if (keepdims)
            {
                // ExpandReducedAxis relabels the owning counts in place (the kept axis at NumPy's sorted place): their
                // order (C for C, F for F) and OWNDATA stay.
                ExpandReducedAxis(counts, arr.Shape, axis);
                return counts;
            }
            return counts.ndim == 0 ? counts.PyArray_Return() : counts;
        }

        private NDArray HandleElementWiseSum(NDArray arr, bool keepdims, NPTypeCode? typeCode, NDArray @out)
        {
            var result = sum_elementwise_il(arr, typeCode);
            if (@out is not null) { @out.SetAtIndex(result, 0); return @out; }
            var r = NewScalar(result);
            if (keepdims) { var ks = new long[arr.ndim]; for (int i = 0; i < arr.ndim; i++) ks[i] = 1; r.Storage.Reshape(new Shape(ks, copy: false)); }
            else if (!r.Shape.IsScalar && r.Shape.size == 1 && r.ndim == 1) r.Storage.Reshape(Shape.Scalar);
            return r.PyArray_Return();
        }

        // The callers handle out= before dispatch. Both axis executors always allocate a fresh, dense result.
        private unsafe NDArray ExecuteAxisReduction(NDArray arr, int axis, bool keepdims, NPTypeCode outputType, ReductionOp op)
        {
            var shape = arr.Shape;
            var inputType = arr.GetTypeCode;

            // NDIter-driven per-chunk path (the migration target). Currently serves the
            // (dtype, op) combinations that the legacy DirectILKernelGenerator path covers
            // only with a slow scalar kernel — Complex sum/prod/min/max. Returns null when
            // no per-chunk kernel exists yet, so we fall through to the Direct path below.
            bool useNDIter = UseNDIterReduce(inputType, outputType, op);
            // f64/f32 Min/Max only WIN on the stride-ordered NDIter reduce path where the
            // Direct whole-array kernel collapses to a cache-hostile coordinate walk — i.e.
            // broadcast (stride 0) or negative strides. For C/F-contiguous and positive-strided
            // inputs the Direct kernel's per-array (not per-stripe) traversal is faster, so keep
            // it there. (Sum/Mean always prefer NDIter — their pairwise/streaming kernels beat
            // Direct on every layout. Complex/Decimal Min/Max are NOT gated: their NDIter path
            // is a strict win over the legacy scalar Direct kernel on all layouts.)
            if (useNDIter && (op == ReductionOp.Min || op == ReductionOp.Max)
                && (inputType == NPTypeCode.Double || inputType == NPTypeCode.Single)
                && !MinMaxLayoutFavorsNDIter(shape))
                useNDIter = false;
            if (useNDIter)
            {
                var npyIterResult = ExecuteAxisReductionNDIter(arr, axis, keepdims, outputType, op);
                if (npyIterResult is not null) return npyIterResult;
            }

            // A sliced matrix can have a contiguous reduction axis even when successive
            // rows are separated by gaps. Keep repeated rows on the broadcast shortcut below.
            if (shape.NDim == 2 && !shape.IsContiguous && !shape.IsFContiguous
                && (shape.strides[axis] is 1 or -1) && shape.strides[1 - axis] != 0
                && shape.dimensions[axis] >= 16 && (outputType is NPTypeCode.Int64 or NPTypeCode.UInt64)
                && DirectILKernelGenerator.Enabled && DirectILKernelGenerator.CanReduceIntegerRows(inputType, outputType, op))
            {
                return outputType == NPTypeCode.Int64
                    ? ReduceIntegerMatrix<long>(arr, axis, keepdims, op)
                    : ReduceIntegerMatrix<ulong>(arr, axis, keepdims, op);
            }

            // The accumulator determines modular arithmetic. This includes Boolean -> Int64 and Char -> UInt64.
            // Inexact loops can depend on the iterator's grouping and even the SIMD lane's NaN priority.
            bool repeatRow = op is ReductionOp.Sum or ReductionOp.Prod
                && outputType.IsInteger() && ShouldReuseReductionRow(in shape, axis);
            bool innerContiguous = repeatRow ? shape.strides[axis] == 1 : shape.IsContiguous && axis == arr.ndim - 1;
            var key = new AxisReductionKernelKey(inputType, outputType, op, innerContiguous);
            var kernel = DirectILKernelGenerator.TryGetAxisReductionKernel(key);
            if (kernel == null)
                throw new NotSupportedException($"Axis reduction kernel not available for {op}({inputType}) -> {outputType}.");

            var result = AllocateReductionResult(outputType, Shape.GetAxis(shape, axis), shape, axis);

            long axisSize = shape.dimensions[axis];
            long outputSize = result.size > 0 ? result.size : 1;
            byte* inputAddr = (byte*)arr.Address + shape.offset * arr.dtypesize;

            // Dense rows of a few integers: several of them go through the kernel as one wide row (NumPySlabReduce.cs), whose loop is the
            // vectors' and not one call a row. The order of the additions is free, also into float64 while every partial sum is exact.
            if (op == ReductionOp.Sum && !repeatRow && !innerContiguous && IsOrderFreeSum(inputType, outputType, axisSize)
                && NumPySlabReduce.HasNarrowDenseRows(in shape, axis, out long columns))
            {
                NumPySlabReduce.SumOfGroupedRows(kernel, inputAddr, arr.dtypesize, axisSize, columns, (byte*)result.Address, outputType == NPTypeCode.Double);
                if (keepdims)
                    ExpandReducedAxis(result, arr.Shape, axis);
                return result.PyArray_Return();
            }

            fixed (long* inputStrides = shape.strides)
            fixed (long* inputDims = shape.dimensions)
            fixed (long* outputStrides = result.Shape.strides)
            {
                if (repeatRow)
                {
                    // Present the reduced axis as a 1-D operand with its full length and signed stride.
                    // Even when that stride is zero, every repetition contributes to the reduction.
                    kernel(inputAddr, result.Address, inputStrides + axis, inputDims + axis, outputStrides,
                        axis: 0, axisSize, ndim: 1, outputSize: 1);
                    ILKernelGenerator.ReplicateFirstElement((byte*)result.Address, outputSize, result.dtypesize);
                }
                else
                {
                    kernel(inputAddr, result.Address, inputStrides, inputDims, outputStrides, axis, axisSize, arr.ndim, outputSize);
                }
            }

            if (keepdims)
                ExpandReducedAxis(result, arr.Shape, axis);
            return result.PyArray_Return();
        }

        private unsafe NDArray ReduceIntegerMatrix<T>(NDArray arr, int axis, bool keepdims, ReductionOp op)
            where T : unmanaged, System.Numerics.INumberBase<T>
        {
            var shape = arr.Shape;
            long width = shape.dimensions[axis];
            // Read reversed runs forwards. Keep the signed step between runs so output
            // positions still follow the logical order of the retained axis.
            long start = shape.offset - (shape.strides[axis] < 0 ? width - 1 : 0);
            byte* input = (byte*)arr.Address + start * arr.dtypesize;
            var rows = new DirectILKernelGenerator.IntegerReductionRows<T>(arr.GetTypeCode, op, 1);
            var result = AllocateReductionResult(InfoOf<T>.NPTypeCode, Shape.GetAxis(shape, axis), shape, axis);
            rows.ReduceMatrix(input, shape.strides[1 - axis] * arr.dtypesize, width, (T*)result.Address, result.size);
            if (keepdims)
                ExpandReducedAxis(result, shape, axis);
            return result.PyArray_Return();
        }

        /// <summary>
        /// Every output visits the same sequence of input addresses exactly when all retained
        /// axes of length greater than one have zero stride. Skip the fill for very small savings.
        /// </summary>
        private static bool ShouldReuseReductionRow(in Shape shape, int axis)
        {
            // We still read the first row. Below 32 avoided reads the fill can cost as much as
            // reducing the remaining rows (see the crossover in docs/plans/default-engine-performance.md).
            const int MinSkippedElements = 32;
            if (shape.size - shape.dimensions[axis] < MinSkippedElements)
                return false;

            for (int d = 0; d < shape.NDim; d++)
                if (d != axis && shape.dimensions[d] > 1 && shape.strides[d] != 0)
                    return false;
            return true;
        }

        /// <summary>
        ///     Allocates a single-axis reduction's output in the layout NumPy's reduce iterator gives it
        ///     (<c>npyiter_new_temp_array</c>): the input's axes in NpyIter's order — sorted by |stride|, C winning
        ///     ties — with the reduced axis dropped (<see cref="Shape.ReductionOutputShape(long[], Shape, int)"/>). A C-contiguous input
        ///     yields a C result, an F-contiguous one an F result (issue #610), and any other order — a transposed 3-D
        ///     input — keeps the input's memory order for the remaining axes (until 2026-10-05 those were reordered to
        ///     C; plan api-parameter-parity A4). The reduction kernels write each output element through
        ///     <c>outputStrides</c> (the general/slab paths use them directly; the C-contiguous fast paths are gated on a
        ///     C-contiguous INPUT, which gives a C result), so filling such a buffer costs no extra copy — exactly how NumPy
        ///     allocates the output operand and writes into it. A 0-D or 1-D result is both C- and F-contiguous, so only
        ///     rank &gt;= 2 results consult the order. keepdims re-inserts the reduced axis with
        ///     <see cref="UnmanagedStorage.ExpandDimension"/>, which preserves the order (unlike a Reshape to a fresh
        ///     C-shape, which would reset it). ArgMax/ArgMin do NOT use this: NumPy allocates their index output in
        ///     C-order regardless of input (probed 2.4.2).
        /// </summary>
        /// <param name="outputType">The result dtype.</param>
        /// <param name="outputDims">The result's dims: the input's without <paramref name="axis"/>, or the keepdims form (the
        ///     input's with <paramref name="axis"/> set to 1) — told apart by their length. Adopted by the result's shape.</param>
        /// <param name="inputShape">The reduced array's shape (the layout the order is taken from).</param>
        /// <param name="axis">The reduced axis, already normalized.</param>
        /// <returns>A fresh, uninitialized result.</returns>
        private NDArray AllocateReductionResult(NPTypeCode outputType, long[] outputDims, Shape inputShape, int axis)
        {
            if (outputDims.Length == 0)
                return NewArray(outputType, Shape.Scalar, false);
            // A 1-D result has one layout, and a C-contiguous input's order is C's (NpyIter's sort keeps it).
            if (outputDims.Length == 1 || inputShape.IsContiguous)
                return NewArray(outputType, new Shape(outputDims, copy: false), false);
            return NewArray(outputType, Shape.ReductionOutputShape(outputDims, inputShape, axis), false);
        }

        /// <summary>
        ///     keepdims' re-insertion of the reduced axis into a fresh axis-reduction result, with the stride NumPy gives
        ///     it. NumPy's reduction iterator allocates its out WITH the reduced axis, kept at extent 1 in the input's
        ///     memory order (<c>npyiter_new_temp_array</c>: the axis takes the running stride at its sorted place without
        ///     growing it - <see cref="Shape.ReductionOutputShape(long[], Shape, int)"/>'s keepdims form), so an F input's
        ///     <c>np.sum(a, axis=1, keepdims=True)</c> has element strides (1, 2, 2) for (2, 1, 4) (probed 2.4.2), where
        ///     inserting the axis C-style before its neighbour gives (1, 8, 2). Only <c>.strides</c> shows it: the flags
        ///     never read an extent-1 axis.
        /// </summary>
        /// <param name="result">The reduction's fresh result, without the reduced axis (relabelled in place).</param>
        /// <param name="input">The shape the result's layout was taken from (the reduced array's, or the K-order copy's
        ///     the reduction walked).</param>
        /// <param name="axis">The reduced axis, normalized.</param>
        /// <remarks>The relabel needs the result to be a fresh owner (offset 0, exactly its elements) whose kept axes
        ///     already have the keepdims layout's strides - what <see cref="AllocateReductionResult"/> (or a C allocation
        ///     for a C input) gives. Any other result keeps <see cref="UnmanagedStorage.ExpandDimension"/>'s C-style
        ///     insert, as before. A zero-size result gets NumPy's all-zero strides (a fresh zero-size allocation).</remarks>
        private static void ExpandReducedAxis(NDArray result, in Shape input, int axis)
        {
            int nd = input.dimensions.Length;
            if (result.ndim != nd - 1 || (uint)axis >= (uint)nd)
            {
                result.Storage.ExpandDimension(axis);
                return;
            }

            var keptDims = (long[])input.dimensions.Clone();
            keptDims[axis] = 1;
            // ForFreshAllocation: a zero-size result is a fresh zero-size allocation in NumPy, whose strides are all zero
            // (np.sum(np.zeros((0, 3)), axis=1, keepdims=True).strides == (0, 0)); a dense layout passes unchanged.
            var layout = Shape.ReductionOutputShape(keptDims, input, axis).ForFreshAllocation();

            // Valid only over a fresh buffer whose kept axes are already where the keepdims layout puts them (an
            // extent-1 kept axis addresses nothing, so its stride may differ).
            var rs = result.Shape;
            bool match = rs.offset == 0 && result.Storage.Count == result.size;
            for (int d = 0, k = 0; d < nd && match; d++)
            {
                if (d == axis)
                    continue;
                if (rs.dimensions[k] > 1 && rs.strides[k] != layout.strides[d])
                    match = false;
                k++;
            }

            if (match)
                result.Storage.SetShapeUnsafe(layout);
            else
                result.Storage.ExpandDimension(axis);
        }

        /// <summary>
        ///     Gives a keepdims result that already carries its reduced axes (extent 1, from a chain of single-axis
        ///     reductions) NumPy's layout for them: each kept axis takes the running stride at its sorted place
        ///     (<see cref="Shape.ReductionOutputShape(long[], Shape, int)"/>'s keepdims form, which serves any set of reduced
        ///     axes), so <c>np.any(f, axis=(0, 2), keepdims=True)</c> of an F (2, 3, 4) bool array has strides (1, 1, 3) as
        ///     in NumPy 2.4.2, where the chain leaves the last reduced axis whatever stride its step gave it.
        /// </summary>
        /// <param name="result">The chain's fresh result, of <paramref name="input"/>'s rank (relabelled in place).</param>
        /// <param name="input">The reduced array's shape (its memory order is NumPy's vote).</param>
        /// <param name="anyReducedAxis">One of the reduced axes, normalized (the keepdims form ignores which).</param>
        /// <remarks>Only <c>.strides</c> changes: the relabel runs only over a fresh owner (offset 0, exactly its elements)
        ///     whose axes longer than 1 already have the layout's strides, so no element moves. Any other result is left
        ///     as it is.</remarks>
        private static void RelabelKeptAxes(NDArray result, in Shape input, int anyReducedAxis)
        {
            int nd = input.dimensions.Length;
            var rs = result.Shape;
            if (rs.dimensions.Length != nd || rs.offset != 0 || result.Storage.Count != result.size)
                return;

            var layout = Shape.ReductionOutputShape((long[])rs.dimensions.Clone(), input, anyReducedAxis).ForFreshAllocation();
            for (int d = 0; d < nd; d++)
                if (rs.dimensions[d] > 1 && rs.strides[d] != layout.strides[d])
                    return;

            result.Storage.SetShapeUnsafe(layout);
        }

        /// <summary>
        ///     Zero-filled sibling of <see cref="AllocateReductionResult"/>, for the degenerate
        ///     size-1-axis std/var paths whose result is all zeros: the layout still follows the
        ///     input's memory order (F for an F-contig input), matching NumPy (issue #610). Unlike
        ///     the executors above, <paramref name="dims"/> is already the FINAL result shape (the
        ///     caller having applied keepdims), so no ExpandDimension follows.
        /// </summary>
        private NDArray AllocateReductionZeros(NPTypeCode outputType, long[] dims, Shape inputShape)
        {
            var order = dims.Length >= 2 ? OrderResolver.Resolve('K', inputShape) : 'C';
            var zeroShape = order == 'F' ? new Shape(dims, 'F', copy: false) : new Shape(dims, copy: false);
            return NewArray(outputType, zeroShape, true);
        }

        /// <summary>
        ///     Gate for the NDIter-driven per-chunk reduction path. Returns true only for
        ///     (dtype, op) combinations that have a kernel in
        ///     <see cref="Kernels.ILKernelGenerator.GetReduceInnerLoop"/>; everything else
        ///     stays on the legacy <see cref="Kernels.DirectILKernelGenerator"/> path.
        ///     Acts as the per-dtype rollback switch (Plan §6).
        /// </summary>
        private static bool UseNDIterReduce(NPTypeCode inputType, NPTypeCode outputType, ReductionOp op)
        {
            // Complex same-type sum/prod/min/max/mean. The legacy complex axis paths were:
            // a scalar axis kernel (sum/prod/min/max — already ~parity under -c Release) and,
            // for the DEFAULT complex mean, the per-output-row-allocating MeanAxisComplex
            // (15–45× slower than NumPy — the genuine bottleneck). The NDIter double-pair
            // path puts all five on the migration-target architecture at parity-or-better and
            // collapses mean to a one-pass sum kernel + scalar divide.
            if (inputType == NPTypeCode.Complex && outputType == NPTypeCode.Complex)
                return op == ReductionOp.Sum || op == ReductionOp.Prod ||
                       op == ReductionOp.Min || op == ReductionOp.Max ||
                       op == ReductionOp.Mean;

            // Half SUM routes to the float32-shadow HalfSumKernel (outputType==Single; ReduceAdd
            // narrows to Half) — NumPy's exact per-orientation reduce via per-call RoundToF16 (PINNED
            // pairwise, SLAB per-step-round saturation). Half MEAN still accumulates in Double then
            // divides and casts back (outputType==Double). Half PROD/MIN/MAX stay on the Direct path.
            if (inputType == NPTypeCode.Half)
                return (op == ReductionOp.Sum && outputType == NPTypeCode.Single)
                    || (op == ReductionOp.Mean && outputType == NPTypeCode.Double);

            // Decimal: the legacy path is both cache-hostile AND lossy (it accumulates through
            // a double bridge). The NDIter kernels are full-precision Decimal on contiguous
            // stripes — 7–12× faster everywhere AND more accurate. No NumPy reference type.
            if (inputType == NPTypeCode.Decimal && outputType == NPTypeCode.Decimal)
                return op == ReductionOp.Sum || op == ReductionOp.Prod ||
                       op == ReductionOp.Min || op == ReductionOp.Max ||
                       op == ReductionOp.Mean;

            // Phase 6 — numeric migration onto the per-chunk target architecture.
            // Double AND float32 SUM, MEAN (mean = Sum kernel + MeanDivideByCount), and
            // MIN/MAX. SUM's PINNED path uses PairwiseFold (ported 1:1 from NumPy's
            // pairwise_sum) so it is BIT-FOR-BIT identical to NumPy for both dtypes — which
            // is what makes float32 safe to route (its earlier exclusion was a flat-
            // accumulator divergence the pairwise leaf removes); SLAB stays the streaming
            // Vector256 add. MIN/MAX route to SimdMinMaxSameType (NaN-propagating, dual-mode)
            // so f64/f32 min/max are SIMD on every layout instead of collapsing on the
            // C-contiguity-gated Direct kernel for negcol/broadcast/strided inputs.
            // Integer Sum (NEP50 widening), integer Min/Max, and Prod stay on the Direct
            // path (GetReduceInnerLoop returns null for those → caller falls back).
            if ((inputType == NPTypeCode.Double || inputType == NPTypeCode.Single) && outputType == inputType)
                return op == ReductionOp.Sum || op == ReductionOp.Mean ||
                       op == ReductionOp.Min || op == ReductionOp.Max;

            return false;
        }

        /// <summary>
        ///     Layout gate for the f64/f32 Min/Max NDIter routing (see ExecuteAxisReduction).
        ///     Returns true only where the Direct whole-array axis kernel collapses to a
        ///     cache-hostile coordinate walk — broadcast (stride 0, repeated reads) or any
        ///     negative stride (backward traversal). Contiguous and positive-strided inputs
        ///     stay on the faster Direct kernel.
        /// </summary>
        private static bool MinMaxLayoutFavorsNDIter(Shape shape)
        {
            if (shape.IsBroadcasted) return true;
            var strides = shape.strides;
            for (int i = 0; i < strides.Length; i++)
                if (strides[i] < 0) return true;
            return false;
        }

        /// <summary>
        ///     Axis reduction via the 2-operand REDUCE iterator + a per-chunk
        ///     <see cref="Kernels.ILKernelGenerator"/> kernel. Mirrors
        ///     <see cref="ExecuteAxisReduction"/>'s output shape and keepdims handling,
        ///     but seeds the reduction identity and lets the iterator drive the inner loop.
        ///     Returns null when no per-chunk kernel exists for the key (caller falls back).
        /// </summary>
        private unsafe NDArray ExecuteAxisReductionNDIter(NDArray arr, int axis, bool keepdims, NPTypeCode outputType, ReductionOp op)
        {
            // Mean is computed as a one-pass Sum kernel followed by a scalar divide by the
            // reduced-axis length — there is no separate "mean" inner loop.
            var kernelOp = op == ReductionOp.Mean ? ReductionOp.Sum : op;
            var key = new ILKernelGenerator.ReduceKernelKey(kernelOp, arr.GetTypeCode, outputType);
            var kernel = ILKernelGenerator.GetReduceInnerLoop(key);
            if (kernel is null) return null;

            var shape = arr.Shape;
            var result = AllocateReductionResult(outputType, Shape.GetAxis(shape, axis), shape, axis);

            // Many float32 or float64 rows whose elements lie next to each other: eight at a time, each in the order the
            // iterator and the kernel below would add it in (NumPyRowReduce.cs).
            Span<bool> reduced = stackalloc bool[shape.NDim];
            reduced.Clear();
            reduced[axis] = true;
            // Rows of a few kept elements, the reduced axis outside: the sums stay in registers (NumPySlabReduce.cs).
            if (kernelOp != ReductionOp.Sum
                || !(NumPyRowReduce.TrySum(arr, result, reduced, keepdims: false) || NumPySlabReduce.TrySum(arr, result, reduced, keepdims: false)))
            {
                // The per-chunk kernel folds into the existing output slot(s), so the output
                // must carry the reduction identity (0/1/±inf) before the iterator runs.
                ILKernelGenerator.SeedReduceIdentity(result, kernelOp);

                using (var iter = NDIterRef.NewReduce(arr, result, axis))
                    iter.ForEach(kernel);
            }

            // Mean: divide the accumulated sums by the reduced-axis length (NumPy parity).
            if (op == ReductionOp.Mean)
                ILKernelGenerator.MeanDivideByCount(result, shape.dimensions[axis]);

            if (keepdims)
                ExpandReducedAxis(result, arr.Shape, axis);
            // Same PyArray_Return rule as ExecuteAxisReduction's exit; the output was already
            // allocated in KEEPORDER (F for an F-contig input), so there is nothing to reorder.
            return result.PyArray_Return();
        }

        /// <summary>
        /// Handle empty array min/max reductions.
        /// NumPy behavior:
        /// - np.min([]) raises ValueError (no identity for min/max)
        /// - np.min(zeros((0,3)), axis=0) raises ValueError (reducing along empty dimension)
        /// - np.min(zeros((0,3)), axis=1) returns [] with shape (0,) (output is also empty)
        /// </summary>
        private NDArray HandleEmptyArrayMinMaxReduction(NDArray arr, int? axis_, bool keepdims, NPTypeCode? typeCode, string opName)
        {
            var shape = arr.Shape;

            // No axis specified - always throw for empty arrays (no identity element for min/max). NumPy's type is
            // ValueError (it derives from ArgumentException, so a handler for that still catches it).
            if (axis_ == null)
                throw new ValueError($"zero-size array to reduction operation {opName} which has no identity");

            var axis = NormalizeAxis(axis_.Value, arr.ndim);

            // If the axis being reduced has size 0, we're reducing over an empty dimension
            // which results in an error (no values to take min/max of)
            if (shape.dimensions[axis] == 0)
                throw new ValueError($"zero-size array to reduction operation {opName} which has no identity");

            // If the axis being reduced has size > 0, but the result would be empty,
            // return an empty array of the correct shape
            var resultShape = Shape.GetAxis(shape, axis);
            var outputType = typeCode ?? arr.GetTypeCode;
            var result = NewArray(outputType, new Shape(resultShape, copy: false), false);

            // The kept axis at NumPy's keepdims place: all-zero strides for an empty result, the running stride for a reduced
            // axis of length 0 (np.sum(np.zeros((2, 0, 3)), axis=1, keepdims=True).strides == (24, 24, 8)).
            if (keepdims)
                ExpandReducedAxis(result, shape, axis);
            return result;
        }

        /// <summary>
        ///     The add reduction of an array with no element: the loop's identity (zero) in every output, NumPy's
        ///     <c>add.reduce</c> over an empty operand. Flat, the result is the 0-d zero (keepdims: <c>(1,)*ndim</c>); along
        ///     an axis, zeros of the reduced shape — itself 0-d when a 1-D input loses its only axis.
        /// </summary>
        /// <param name="arr">The size-0 operand.</param>
        /// <param name="axis_">The axis to reduce, or null for every axis.</param>
        /// <param name="keepdims">When true the reduced axis (every axis, flat) stays in the result with length 1.</param>
        /// <param name="typeCode">The <c>dtype=</c> loop, or null for the input's NEP 50 accumulator (int / bool to int64
        ///     or uint64, floats kept).</param>
        /// <param name="out">An output to fill with the identity and return, or null (ReduceAdd routes its out= elsewhere,
        ///     so its one call passes null).</param>
        /// <param name="op">The reduction (ReduceAdd passes <see cref="ReductionOp.Sum"/>); the identity is zero whatever it
        ///     is.</param>
        /// <returns><paramref name="out"/> when given; otherwise NumPy's read-only scalar stand-in for a 0-d result (flat,
        ///     or a 1-D input along its axis), a fresh writeable array for any other shape.</returns>
        /// <exception cref="AxisError"><paramref name="axis_"/> is out of range for <paramref name="arr"/>'s rank.</exception>
        private NDArray HandleEmptyArrayReduction(NDArray arr, int? axis_, bool keepdims, NPTypeCode? typeCode, NDArray @out, ReductionOp op)
        {
            var shape = arr.Shape;
            if (axis_ == null)
            {
                // NumPy parity: empty reduction uses accumulating type (int/bool -> int64/uint64, floats preserved).
                var defaultType = typeCode ?? arr.typecode.GetAccumulatingType();
                var defaultVal = defaultType.GetDefaultValue();
                if (@out is not null) { @out.SetAtIndex(defaultVal, 0); return @out; }
                var r = NewScalar(defaultVal);
                if (keepdims) { var ks = new long[arr.ndim]; for (int i = 0; i < arr.ndim; i++) ks[i] = 1; r.Storage.Reshape(new Shape(ks, copy: false)); }
                return r.PyArray_Return();
            }
            var axis = NormalizeAxis(axis_.Value, arr.ndim);
            var resultShape = Shape.GetAxis(shape, axis);
            var outputType = typeCode ?? arr.GetTypeCode.GetAccumulatingType();
            var result = NewArray(outputType, new Shape(resultShape, copy: false), true);
            // The kept axis at NumPy's keepdims place: all-zero strides for an empty result, the running stride for a reduced
            // axis of length 0 (np.sum(np.zeros((2, 0, 3)), axis=1, keepdims=True).strides == (24, 24, 8)).
            if (keepdims)
                ExpandReducedAxis(result, shape, axis);
            if (@out is not null) { UnmanagedStorage.Copyto(@out, result, NPY_CASTING.NPY_SAME_KIND_CASTING); return @out; }
            // A 1-D input reduced along its only axis leaves a 0-d result, which NumPy hands back as a scalar
            // (PyArray_Return) exactly as it does for a non-empty input; this exit returned it writeable
            // (np.sum(np.zeros(0), -1), np.trapezoid of an empty integrand). A no-op for an array result.
            return result.PyArray_Return();
        }

        /// <summary>
        ///     Degenerate flat reduction of a 0-d scalar or single-element 1-D array: the result is the
        ///     lone element, reshaped to a numpy scalar (0-d) or, under <paramref name="keepdims"/>, to
        ///     all-ones. A COPY, which is right only for a reduction whose result IS the lone element —
        ///     prod (which passes its RESOLVED accumulating dtype, so the element is cast/widened; 1 * x is
        ///     x) and amin/amax/nanmin/nanmax (which pass <c>null</c> to PRESERVE the input dtype; they
        ///     have no identity, NumPy copies the first element). The helper does not decide widening, the
        ///     caller does: a null <paramref name="typeCode"/> clones the input verbatim, a non-null one
        ///     casts to it. np.sum / np.mean do NOT come here — their identity add turns a -0.0 into +0.0
        ///     (<see cref="SumOfOneElement"/>).
        /// </summary>
        /// <param name="arr">The size-&#8804;1 operand.</param>
        /// <param name="keepdims">When true, the result keeps the input rank with every axis length 1.</param>
        /// <param name="typeCode">The resolved output dtype (already widened for sum/prod), or null to preserve <paramref name="arr"/>'s dtype (amin/amax).</param>
        /// <param name="out">Optional pre-allocated output; when non-null the single value is written into slot 0 and it is returned.</param>
        /// <returns>The reduced scalar as an <see cref="NDArray"/> — a read-only numpy scalar on the 0-d exit, or the writeable <paramref name="out"/> when supplied.</returns>
        private NDArray HandleScalarReduction(NDArray arr, bool keepdims, NPTypeCode? typeCode, NDArray @out)
        {
            var r = typeCode.HasValue ? Cast(arr, typeCode.Value, true) : arr.Clone();
            if (@out is not null) { @out.SetAtIndex(r.GetAtIndex(0), 0); return @out; }
            if (keepdims) { var ks = new long[arr.ndim]; for (int i = 0; i < arr.ndim; i++) ks[i] = 1; r.Storage.Reshape(new Shape(ks, copy: false)); }
            else if (!r.Shape.IsScalar && r.Shape.size == 1 && r.ndim == 1) r.Storage.Reshape(Shape.Scalar);
            // A 0-d exit — including keepdims over a 0-d input, whose (1,)*0 reshape is still
            // 0-d — is a numpy SCALAR (read-only); (1,) keepdims results pass through writeable.
            return r.PyArray_Return();
        }

        /// <summary>
        ///     Reduction over an axis of LENGTH 1 by COPYING each lone element (cast to
        ///     <paramref name="outputType"/>): right only for the reductions without an identity —
        ///     amin/amax/nanmin/nanmax, where NumPy copies the first element (PyArray_CopyInitialReduceValues) —
        ///     and for prod (1 * x is x). np.sum and np.mean go to <see cref="SumOverLengthOneAxis"/> instead: their
        ///     identity add makes a -0.0 element +0.0.
        /// </summary>
        /// <param name="arr">The input; <c>arr.shape[axis] == 1</c>.</param>
        /// <param name="axis">The normalized reduced axis.</param>
        /// <param name="keepdims">When true the reduced axis stays in the result with length 1.</param>
        /// <param name="outputType">The result dtype each element is converted to.</param>
        /// <param name="out">Unsupported: a non-null value returns null (every caller passes null).</param>
        /// <returns>The copied slab in KEEPORDER layout, a 0-d scalar for a 1-D input, or null when <paramref name="out"/> is given.</returns>
        private NDArray HandleTrivialAxisReduction(NDArray arr, int axis, bool keepdims, NPTypeCode outputType, NDArray @out)
        {
            if (@out is not null) return null;
            var shape = arr.Shape;
            long[] resultDims;
            if (keepdims) { resultDims = (long[])shape.dimensions.Clone(); resultDims[axis] = 1; }
            else { resultDims = new long[arr.ndim - 1]; for (int d = 0, rd = 0; d < arr.ndim; d++) if (d != axis) resultDims[rd++] = shape.dimensions[d]; }
            if (resultDims.Length == 0)
            {
                var v = arr.GetAtIndex(0);
                if (outputType != arr.GetTypeCode) v = Converts.ChangeType(v, outputType);
                return NewScalar(v).PyArray_Return();
            }
            // KEEPORDER: reducing a size-1 axis of an F-contiguous input keeps F-contig; SetAtIndex
            // writes each element through the result's strides, so an F-order buffer fills correctly
            // with no copy (resultDims already carries the final keepdims shape) (issue #610).
            var result = AllocateReductionResult(outputType, resultDims, shape, axis);
            if (outputType == arr.GetTypeCode) for (long i = 0; i < result.size; i++) result.SetAtIndex(arr.GetAtIndex(i), i);
            else for (long i = 0; i < result.size; i++) result.SetAtIndex(Converts.ChangeType(arr.GetAtIndex(i), outputType), i);
            return result;
        }

        /// <summary>
        ///     Normalizes a possibly-negative axis to a non-negative index and validates bounds.
        ///     Matches NumPy's axis normalization exactly.
        /// </summary>
        /// <param name="axis">The axis value (can be negative).</param>
        /// <param name="ndim">The number of dimensions in the array.</param>
        /// <returns>The normalized non-negative axis.</returns>
        /// <exception cref="AxisError">If the axis is out of bounds after normalization.</exception>
        internal static int NormalizeAxis(int axis, int ndim)
        {
            int originalAxis = axis;
            if (axis < 0)
                axis += ndim;
            if (axis < 0 || axis >= ndim)
                throw new AxisError(originalAxis, ndim);
            return axis;
        }
    }
}
