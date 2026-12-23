using System;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Kernels;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        // =============================================================================
        // np.evaluate's root reductions
        // =============================================================================
        //
        // np.evaluate(NDExpr.Sum(tree)) is np.sum(t), t being the array NumPy's sequence holds for the tree. Two routes give
        // that answer, and nothing else computes a reduction here:
        //   • STREAMED (TryStreamReduction): t is never written. The tree's kernel produces it block by block into L1
        //     scratch, in the order in which t would lie in memory, and each block is folded in the schedule NumPy's reduction
        //     runs over t, which follows from t's dimensions and that order;
        //   • the STATEMENT (ReduceStatement): the engine's np.sum / np.mean / np.var / ... over t itself: the array as it is
        //     for a plain leaf (nothing to compute, nothing to copy), otherwise the tree evaluated over exactly the inputs it
        //     reads into the layout NumPy's ufunc allocates (StatementOperand).
        //
        // Until 2026-12-22 what did not stream went through copies of the algorithms kept here (a four-accumulator fold, a
        // _var and a nanmean of their own, a C-ordered temporary), written before the engine's functions were ports of
        // NumPy's statements. They missed NumPy's bits for the mean of integers along an axis (by any amount under
        // cancellation: [2**63 - 1, -(2**63 - 1), 1, ..., 7] had the mean 14 / 9 instead of 28 / 9), for var / std along an
        // axis of an F-ordered or transposed operand and for float16; refused var, std and nanmean of float16 and decimal;
        // and ran scalar loops where the functions are vectorized. A reduction added here is a new arm of ReduceStatement;
        // it gets a streamed form only with its own schedule.
        // =============================================================================

        /// <summary>
        ///     Evaluates a program whose root is a reduction: streamed when the operands allow, else NumPy's function over the
        ///     reduced operand (see the section header).
        /// </summary>
        /// <param name="program">The reduction program (its <c>Reduce</c> carries the kind and the function's arguments).</param>
        /// <param name="inputs">The call's operand arrays.</param>
        /// <param name="out">NumPy's <c>out=</c>, or null for a fresh result.</param>
        /// <param name="options">The call's keywords; only an explicit <c>casting=</c> is read, a rule NumPy's reductions do
        ///     not have.</param>
        /// <returns>The reduced array in NumPy's layout, writeable and owned by the caller (a flat reduction is 0-d), or
        ///     <paramref name="out"/> itself.</returns>
        /// <exception cref="AxisError">The axis is out of range for the reduced operand's rank.</exception>
        /// <exception cref="ValueError">An <paramref name="out"/> of the wrong shape (NumPy's reduction texts), an axis named
        ///     twice, or an empty reduction without an identity (<c>zero-size array to reduction operation maximum which has
        ///     no identity</c>, <c>attempt to get argmax of an empty sequence</c>).</exception>
        /// <exception cref="UFuncOutputCastingError">An <paramref name="out"/> dtype the explicit <c>casting=</c> rule
        ///     refuses (a <see cref="TypeError"/>).</exception>
        /// <exception cref="TypeError">An <paramref name="out"/> dtype NumPy's function refuses (np.argmax takes a safe cast
        ///     to intp), or a tuple axis for np.argmax / np.argmin.</exception>
        /// <exception cref="IncorrectShapeException">The tree's operands do not broadcast, or the out does not broadcast with
        ///     the reduction.</exception>
        /// <exception cref="OverflowException">A decimal sum or product leaves decimal's range.</exception>
        private NDArray EvaluateReduce(NDExprProgram program, NDArray[] inputs, NDArray @out, in NDEvaluateOptions options = default)
        {
            var reduce = program.Reduce;
            NDExprStatementOperand operand = program.ReduceOperand;

            // casting= is np.evaluate's own keyword (NumPy's reductions have none): the natural result, written into out under
            // that rule. Both checks come before any work. Without it the function's rule decides (np.sum casts into out
            // unsafely and picks its loop from it, np.argmax takes a safe cast).
            if (@out is not null && options.HasExplicitCasting)
            {
                ValidateOutCast(program.ResultType, @out.typecode, "evaluate", options.Casting);
                ValidateReduceOut(@out, StatementOperandDims(operand, inputs), reduce.Arguments.Axis, reduce.Arguments.Keepdims, reduce.Kind);
                using var natural = EvaluateReduce(program, inputs, null);
                UnmanagedStorage.Copyto(@out, natural, NPY_CASTING.NPY_UNSAFE_CASTING);
                return @out;
            }

            // A plain leaf has nothing to fuse: its function reads it in place, on every layout. An out of another dtype is
            // the function's too: NumPy picks the loop from it (add.reduce accumulates at promote_types(out, a)).
            if (operand.Tree is not null && (@out is null || @out.typecode == program.ResultType))
            {
                var streamed = TryStreamReduction(program, inputs, @out);
                if (streamed is not null)
                {
                    if (@out is null)
                        return streamed;
                    using (streamed)
                        UnmanagedStorage.Copyto(@out, streamed, NPY_CASTING.NPY_UNSAFE_CASTING);   // one dtype: no cast
                    return @out;
                }
            }

            // Each operand with the arrays its evaluation made: a view (or the array itself), then the buffer behind it.
            NDArray owned1 = null, owned2 = null, owned3 = null, owned4 = null, owned5 = null, owned6 = null, owned7 = null, owned8 = null;
            try
            {
                NDArray x = StatementOperand(operand, inputs, out owned1, out owned2), initial = null, where = null, mean = null;
                if (program.ReduceArgumentOperands is { } arguments)
                {
                    if (arguments[0] is not null) initial = StatementOperand(arguments[0], inputs, out owned3, out owned4);
                    if (arguments[1] is not null) where = StatementOperand(arguments[1], inputs, out owned5, out owned6);
                    if (arguments[2] is not null) mean = StatementOperand(arguments[2], inputs, out owned7, out owned8);
                }

                return ReduceStatement(reduce.Kind, reduce.IsNanFamily, reduce.IsCountNonzero, reduce.Arguments, x, initial, where, mean, @out);
            }
            finally
            {
                // A view before the buffer it views. No reduction returns a view of its operand.
                owned1?.Dispose();
                owned2?.Dispose();
                owned3?.Dispose();
                owned4?.Dispose();
                owned5?.Dispose();
                owned6?.Dispose();
                owned7?.Dispose();
                owned8?.Dispose();
            }
        }

        /// <summary>
        ///     The NumPy function a reduction node stands for, run over its operand: <c>np.sum(x, axis, dtype, out,
        ///     keepdims, initial, where)</c> and its siblings, through this engine's members.
        /// </summary>
        /// <param name="kind">The reduction.</param>
        /// <param name="nanFamily">np.nansum / np.nanprod for a <paramref name="kind"/> of Sum / Prod.</param>
        /// <param name="count">np.count_nonzero for a <paramref name="kind"/> of Sum.</param>
        /// <param name="arguments">The function's arguments; its expressions come evaluated in the parameters below.</param>
        /// <param name="x">The reduced operand (for the truth and NaN-family factories the operand of their rewrite, so that
        ///     np.any / np.count_nonzero / np.nansum read the values themselves).</param>
        /// <param name="initial">The start value, or null.</param>
        /// <param name="where">The mask, or null.</param>
        /// <param name="mean">np.var / np.std's precomputed mean, or null.</param>
        /// <param name="out">NumPy's <c>out=</c>, or null.</param>
        /// <returns>The result: <paramref name="out"/>, or a fresh writeable array (a flat reduction's read-only 0-d stand-in
        ///     for NumPy's scalar is made writeable: np.evaluate answers with an array of its own).</returns>
        /// <exception cref="UFuncOutputCastingError">An <paramref name="out"/> for a count that int64 does not go into
        ///     (NumPy's np.count_nonzero has no <c>out=</c>: the elementwise <c>same_kind</c> rule applies).</exception>
        /// <exception cref="NotSupportedException">A kind without a function here (a new kind's missing arm).</exception>
        /// <exception cref="Exception">Whatever the function raises, with NumPy's class and text (see
        ///     <see cref="EvaluateReduce"/>).</exception>
        internal NDArray ReduceStatement(NDExprReduceKind kind, bool nanFamily, bool count, NDExprReduceArguments arguments,
            NDArray x, NDArray initial, NDArray @where, NDArray mean, NDArray @out)
        {
            NDAxis? axis = arguments.Axis;
            DType dtype = arguments.Dtype;
            bool keepdims = arguments.Keepdims;

            if (count)
            {
                if (@out is null)
                    return AsOwnWriteableResult(CountNonZero(x, axis, keepdims));

                // np.count_nonzero has no out=, so there is no NumPy rule for one: the count is written as an elementwise
                // result is, under the same_kind default (an explicit casting= was handled by the caller).
                ValidateOutCast(NPTypeCode.Int64, @out.typecode, "evaluate", NPY_CASTING.NPY_SAME_KIND_CASTING);
                ValidateReduceOut(@out, x.Shape.dimensions, axis, keepdims, kind);
                using var counted = CountNonZero(x, axis, keepdims);
                UnmanagedStorage.Copyto(@out, counted, NPY_CASTING.NPY_UNSAFE_CASTING);
                return @out;
            }

            if (arguments.IsAverage)
            {
                if (@out is null)
                    return AsOwnWriteableResult(Average(x, axis?.ToArray(), null, returned: false, keepdims).avg);
                // np.average has no out=: its mean goes there, once it has passed what np.average asks of the axis.
                if (axis is { } given)
                    Shape.normalize_axis_tuple(given.ToArray(), x.ndim, "axis");
            }

            // np.ptp / np.any / np.all have a member for a tuple and one for an integer or None, as np.* calls them.
            int[] tuple = axis is { IsTuple: true } several ? several.ToArray() : null;
            int? single = tuple is null ? ReductionArguments.IntegerAxis(axis) : null;
            if (tuple is not null && kind is NDExprReduceKind.ArgMax or NDExprReduceKind.ArgMin)
                throw new TypeError("'tuple' object cannot be interpreted as an integer");   // np.argmax's argument parser
            if (tuple is not null && kind is NDExprReduceKind.NanArgMax or NDExprReduceKind.NanArgMin)
                throw NanArgTupleRefusal(x, axis!.Value);

            NDArray result = kind switch
            {
                NDExprReduceKind.Sum => nanFamily
                    ? NanSum(x, axis, keepdims, dtype, @out, initial, @where)
                    : ReduceAdd(x, axis, keepdims, dtype, @out, initial, @where),
                NDExprReduceKind.Prod => nanFamily
                    ? NanProd(x, axis, keepdims, dtype, @out, initial, @where)
                    : ReduceProduct(x, axis, keepdims, dtype, @out, initial, @where),
                NDExprReduceKind.Mean => ReduceMean(x, axis, keepdims, dtype, @out, @where),
                NDExprReduceKind.Var => ReduceVar(x, axis, keepdims, arguments.Ddof, dtype, @out, @where, mean, arguments.Correction),
                NDExprReduceKind.Std => ReduceStd(x, axis, keepdims, arguments.Ddof, dtype, @out, @where, mean, arguments.Correction),
                NDExprReduceKind.NanMean => NanMean(x, axis, dtype, keepdims, @out, @where),
                NDExprReduceKind.Min => ReduceAMin(x, axis, keepdims, null, @out, initial, @where),
                NDExprReduceKind.Max => ReduceAMax(x, axis, keepdims, null, @out, initial, @where),
                NDExprReduceKind.NanMin => NanMin(x, axis, keepdims, @out, initial, @where),
                NDExprReduceKind.NanMax => NanMax(x, axis, keepdims, @out, initial, @where),
                NDExprReduceKind.Ptp => tuple is null ? Ptp(x, single, @out, keepdims) : Ptp(x, tuple, @out, keepdims),
                NDExprReduceKind.Any => tuple is null ? Any(x, single, @out, keepdims, @where) : Any(x, tuple, @out, keepdims, @where),
                NDExprReduceKind.All => tuple is null ? All(x, single, @out, keepdims, @where) : All(x, tuple, @out, keepdims, @where),
                NDExprReduceKind.ArgMax => ReduceArgMax(x, single, keepdims, @out),
                NDExprReduceKind.ArgMin => ReduceArgMin(x, single, keepdims, @out),
                NDExprReduceKind.NanVar => NanVar(x, axis, dtype, arguments.Ddof, keepdims, @out, @where, mean, arguments.Correction),
                NDExprReduceKind.NanStd => NanStd(x, axis, dtype, arguments.Ddof, keepdims, @out, @where, mean, arguments.Correction),
                NDExprReduceKind.NanArgMax => NanArgMax(x, single, @out, keepdims),
                NDExprReduceKind.NanArgMin => NanArgMin(x, single, @out, keepdims),
                NDExprReduceKind.Median => Median(x, axis?.ToArray(), @out, keepdims: keepdims),
                NDExprReduceKind.NanMedian => NanMedian(x, axis?.ToArray(), @out, keepdims: keepdims),
                _ => throw new NotSupportedException($"np.evaluate has no statement for the reduction {kind}."),
            };
            return ReferenceEquals(result, @out) ? result : AsOwnWriteableResult(result);
        }

        /// <summary>
        ///     A reduction's fresh result as np.evaluate returns it: writeable. The engine's functions mark a 0-d result
        ///     read-only (NumPy's scalar is immutable); an evaluation answers with an array, as numexpr's does, whichever
        ///     route computed it.
        /// </summary>
        /// <param name="result">The fresh result (it owns its data).</param>
        /// <returns><paramref name="result"/> itself, its write protection lifted when it was a 0-d scalar.</returns>
        internal static NDArray AsOwnWriteableResult(NDArray result)
        {
            if (!result.Shape.IsWriteable && result.Shape.OwnsData)
                result.Storage.SetShapeUnsafe(result.Shape.WithFlags(flagsToSet: ArrayFlags.WRITEABLE));
            return result;
        }

        /// <summary>
        ///     A caller's <c>out=</c> checked against a reduction's result shape before any work, with NumPy's checks and
        ///     texts: <c>PyUFunc_ReduceWrapper</c>'s
        ///     (<see cref="ReductionArguments.ValidateOperands(long[], bool[], bool, NDArray, NDArray, string)"/>) under the
        ///     ufunc the function reduces through, or np.argmax's exact-shape check for the index kinds.
        /// </summary>
        /// <param name="out">The caller's output array.</param>
        /// <param name="operandDims">The reduced operand's dimensions.</param>
        /// <param name="axis">The reduced axis as given: one, a tuple, or null for every axis.</param>
        /// <param name="keepdims">Whether the reduced axes stay with length 1.</param>
        /// <param name="kind">The reduction, or null for the weighted average.</param>
        /// <exception cref="ValueError">The out has the wrong rank (<c>output parameter for reduction operation add has the
        ///     wrong number of dimensions: Found 2 but expected 1</c>), a length-1 axis where the result is longer, or for an
        ///     index kind another shape (<c>output array does not match result of np.argmax.</c>).</exception>
        /// <exception cref="IncorrectShapeException">The out does not broadcast with the reduction (NumPy's "remapped shapes"
        ///     text).</exception>
        /// <remarks>Nothing is checked where the function raises first: an axis out of range or named twice, and an index kind's
        ///     empty reduction (<c>attempt to get argmax of an empty sequence</c> comes before NumPy's out check). The copy
        ///     into the out broadcasts, so without this check four sums went into a (2, 4) out twice.</remarks>
        private static void ValidateReduceOut(NDArray @out, long[] operandDims, NDAxis? axis, bool keepdims, NDExprReduceKind? kind)
        {
            int nd = operandDims.Length;
            var reduced = new bool[nd];
            if (axis is not { } given)
                Array.Fill(reduced, true);
            else if (nd > 0 || given.IsTuple || given[0] is not (0 or -1))   // a 0-d operand's axis 0 / -1 is no axis
                for (int i = 0; i < given.Count; i++)
                {
                    int ax = given[i];
                    if (ax < -nd || ax >= nd)
                        return;
                    if (ax < 0)
                        ax += nd;
                    if (reduced[ax])
                        return;
                    reduced[ax] = true;
                }

            if (kind is not (NDExprReduceKind.ArgMax or NDExprReduceKind.ArgMin or NDExprReduceKind.NanArgMax or NDExprReduceKind.NanArgMin))
            {
                ReductionArguments.ValidateOperands(operandDims, reduced, keepdims, @out, null,
                    kind is { } ufunc ? ReduceOutUfuncName(ufunc) : "average");
                return;
            }

            var resultDims = new long[keepdims ? nd : nd - Array.FindAll(reduced, r => r).Length];
            for (int d = 0, k = 0; d < nd; d++)
            {
                if (reduced[d] && operandDims[d] == 0)
                    return;
                if (!reduced[d])
                    resultDims[k++] = operandDims[d];
                else if (keepdims)
                    resultDims[k++] = 1;
            }
            ValidateArgOutShape(@out, resultDims, kind is NDExprReduceKind.ArgMax or NDExprReduceKind.NanArgMax ? "argmax" : "argmin");
        }

        /// <summary>
        ///     The reduction computed without writing the reduced array, or null (nothing allocated, nothing computed) when
        ///     the operands or the kind have no streamed schedule; the caller then runs the statement, which also raises every
        ///     error (an axis out of range, an empty reduction without an identity).
        /// </summary>
        /// <param name="program">The reduction program over a COMPUTED operand.</param>
        /// <param name="inputs">The call's operand arrays.</param>
        /// <param name="out">The caller's out (of the result's dtype), or null: only its shape is checked here, before any
        ///     work.</param>
        /// <returns>A fresh writeable result in NumPy's layout, keepdims applied, or null.</returns>
        /// <exception cref="ValueError"><paramref name="out"/> does not have the result's shape.</exception>
        /// <exception cref="IncorrectShapeException"><paramref name="out"/> does not broadcast with the reduction.</exception>
        private NDArray TryStreamReduction(NDExprProgram program, NDArray[] inputs, NDArray @out)
        {
            var reduce = program.Reduce;

            // The reduced array has the shape its own operands broadcast to. The program has no others: a positional operand nobody reads
            // is not among its inputs, and one that only an argument reads (where:, initial:, mean:) makes the call another loop's.
            var child = program.ChildElementwiseProgram;
            if (!program.ReduceOperand.ReadsStreamedInput(program.IsParam) || !reduce.RunsTheDefaultLoop(child.ResultType))
                return null;
            var ops = program.IteratorOperands(inputs);
            if (!TryDescribe(child, inputs, ops, out var array))
                return null;
            long[] dims = array.Dims;
            if (dims.Length == 0 || array.Size == 0)
                return null;

            // One axis or every axis, spelled as a tuple too; a set between the two is the function's own schedule, and an axis
            // the function refuses its error.
            var arguments = reduce.Arguments;
            int? axis = null;
            if (arguments.Axis is { IsTuple: true } tuple)
            {
                if (reduce.Kind is NDExprReduceKind.ArgMax or NDExprReduceKind.ArgMin
                    || !ReductionArguments.TryIntegerForm(dims.Length, tuple, out axis))
                    return null;
            }
            else if (arguments.Axis is { } given)
            {
                int ax = given[0] < 0 ? given[0] + dims.Length : given[0];
                if (ax < 0 || ax >= dims.Length)
                    return null;
                axis = ax;
            }

            if (@out is not null)
                ValidateReduceOut(@out, dims, arguments.Axis, arguments.Keepdims, reduce.Kind);

            NDArray result = axis is int reduced
                ? TryStreamAxisReduction(program, inputs, array, reduced)
                : TryStreamFlatReduction(program, inputs, array);
            return result is null ? null : InReductionLayout(result, array, axis, arguments.Keepdims);
        }

        /// <summary>
        ///     A reduction of a plain array through the streamed kernels, for this engine's OWN functions; null when it does not
        ///     stream. np.sum counts a mask this way and np.any / np.all fold one, because the byte streams beat their kernels
        ///     there. They must come here and not to np.evaluate, which answers a reduction of a plain array by calling them.
        /// </summary>
        /// <param name="reduction">A reduction tree over embedded arrays (<c>NDExpr.CountNonzero(NDExpr.Arr(mask),
        ///     axis)</c>).</param>
        /// <returns>The fresh writeable result in NumPy's layout, or null (nothing computed) for an array that is not dense: the
        ///     functions have kernels of their own for its strides.</returns>
        private NDArray TryStream(NDExpr reduction)
        {
            var program = reduction.GetProgram(null, out var inputs);
            return IsSharedDensePermutation(inputs) ? TryStreamReduction(program, inputs, null) : null;
        }

        /// <summary>The streamed reductions over every element, each in the schedule its NumPy function runs over the reduced
        ///     array's memory.</summary>
        /// <param name="program">The reduction program.</param>
        /// <param name="inputs">The call's operand arrays.</param>
        /// <param name="array">The reduced array, not empty.</param>
        /// <returns>A fresh writeable 0-d result, or null when this kind or dtype does not stream.</returns>
        private unsafe NDArray TryStreamFlatReduction(NDExprProgram program, NDArray[] inputs, in StreamedArray array)
        {
            long n = array.Size;
            var reduce = program.Reduce;
            var child = program.ChildElementwiseProgram;
            NPTypeCode childType = child.ResultType;

            // Wide enough for any accumulator; zero is add's identity, and the sum streams add into it.
            byte* slot = stackalloc byte[NDExprParamPlan.SlotBytes];
            *(ulong*)slot = 0;
            *(ulong*)(slot + 8) = 0;

            switch (reduce.Kind)
            {
                case NDExprReduceKind.ArgMax:
                case NDExprReduceKind.ArgMin:
                    return TryStreamArgReduce(program, inputs, array, -1);

                case NDExprReduceKind.Any:
                case NDExprReduceKind.All:
                    *slot = reduce.Kind == NDExprReduceKind.All ? (byte)1 : (byte)0;   // the identities of AND and OR
                    return TryStreamBoolFold(program, inputs, array, reduce.Kind, NPTypeCode.Boolean, slot)
                        ? ScalarFromSlot(slot, NPTypeCode.Boolean)
                        : null;

                case NDExprReduceKind.Sum:
                    if (childType == NPTypeCode.Boolean)
                        return TryStreamBoolFold(program, inputs, array, reduce.Kind, NPTypeCode.Int64, slot)
                            ? ScalarFromSlot(slot, NPTypeCode.Int64)
                            : null;
                    return TryStreamFlatReduce(child, inputs, array, sequentialProd: false, slot) ? ScalarFromSlot(slot, childType) : null;

                case NDExprReduceKind.Prod:
                    return TryStreamFlatReduce(child, inputs, array, sequentialProd: true, slot) ? ScalarFromSlot(slot, childType) : null;

                case NDExprReduceKind.NanMean when childType == NPTypeCode.Boolean || IsIntegerMeanChild(childType):
                    // A dtype without a NaN: np.nanmean hands the array to np.mean.
                    goto case NDExprReduceKind.Mean;

                case NDExprReduceKind.Mean:
                    // np._mean: the sum in its loop (float64 for integers and masks), then the engine's own division by the
                    // count. The sum of a mask is the number of its true elements, exactly.
                    if (childType == NPTypeCode.Boolean)
                    {
                        if (!TryStreamBoolFold(program, inputs, array, NDExprReduceKind.Sum, NPTypeCode.Int64, slot))
                            return null;
                        *(double*)slot = *(long*)slot;
                        return AsOwnWriteableResult(FinishMeanLikeNumPy(ScalarFromSlot(slot, NPTypeCode.Double), n, NPTypeCode.Double, float16Result: false));
                    }
                    if (IsIntegerMeanChild(childType))
                    {
                        StreamIntegerMeanSum(child, inputs, array, slot);
                        return AsOwnWriteableResult(FinishMeanLikeNumPy(ScalarFromSlot(slot, NPTypeCode.Double), n, NPTypeCode.Double, float16Result: false));
                    }

                    return TryStreamFlatReduce(child, inputs, array, sequentialProd: false, slot)
                        ? AsOwnWriteableResult(FinishMeanLikeNumPy(ScalarFromSlot(slot, childType), n, childType, float16Result: false))
                        : null;

                case NDExprReduceKind.Min:
                case NDExprReduceKind.Max:
                case NDExprReduceKind.NanMin:
                case NDExprReduceKind.NanMax:
                    return TryStreamFlatMinMax(child, inputs, array, MinMaxOpOf(reduce.Kind), slot) ? ScalarFromSlot(slot, childType) : null;

                default:
                    // Ptp reads its operand twice, Var / Std / NanMean need the mean or the count first: their functions
                    // take the operand as an array.
                    return null;
            }
        }

        /// <summary>The streamed reductions along one axis, each in the schedule its NumPy function runs over the reduced
        ///     array's memory.</summary>
        /// <param name="program">The reduction program.</param>
        /// <param name="inputs">The call's operand arrays.</param>
        /// <param name="array">The reduced array, of rank 1 or more and not empty.</param>
        /// <param name="axis">The reduced axis, normalized.</param>
        /// <returns>A fresh writeable result without the reduced axis, dense in the array's memory order, or null when this kind or
        ///     dtype does not stream.</returns>
        private NDArray TryStreamAxisReduction(NDExprProgram program, NDArray[] inputs, in StreamedArray array, int axis)
        {
            var reduce = program.Reduce;
            var child = program.ChildElementwiseProgram;
            NPTypeCode childType = child.ResultType;

            switch (reduce.Kind)
            {
                case NDExprReduceKind.ArgMax:
                case NDExprReduceKind.ArgMin:
                    return TryStreamArgReduce(program, inputs, array, axis);

                case NDExprReduceKind.Any:
                case NDExprReduceKind.All:
                    return TryStreamAxisBoolFold(program, inputs, array, axis, reduce.Kind, NPTypeCode.Boolean);

                case NDExprReduceKind.Sum:
                    return childType == NPTypeCode.Boolean
                        ? TryStreamAxisBoolFold(program, inputs, array, axis, reduce.Kind, NPTypeCode.Int64)
                        : TryStreamAxisReduce(child, inputs, array, axis, sequentialProd: false);

                case NDExprReduceKind.Prod:
                    return TryStreamAxisReduce(child, inputs, array, axis, sequentialProd: true);

                case NDExprReduceKind.Mean:
                case NDExprReduceKind.NanMean when childType == NPTypeCode.Boolean:   // no NaN in the dtype: np.mean
                {
                    if (childType == NPTypeCode.Boolean)
                    {
                        // The float64 sum of a mask is the number of its true elements, exactly.
                        using var counts = TryStreamAxisBoolFold(program, inputs, array, axis, NDExprReduceKind.Sum, NPTypeCode.Int64);
                        return counts is null
                            ? null
                            : AsOwnWriteableResult(FinishMeanLikeNumPy(counts.astype(np.float64, copy: true), array.Dims[axis], NPTypeCode.Double, float16Result: false));
                    }

                    var sum = TryStreamAxisReduce(child, inputs, array, axis, sequentialProd: false);
                    return sum is null ? null : AsOwnWriteableResult(FinishMeanLikeNumPy(sum, array.Dims[axis], childType, float16Result: false));
                }

                case NDExprReduceKind.Min:
                case NDExprReduceKind.Max:
                case NDExprReduceKind.NanMin:
                case NDExprReduceKind.NanMax:
                    return TryStreamAxisMinMax(child, inputs, array, axis, MinMaxOpOf(reduce.Kind));

                default:
                    return null;
            }
        }

        /// <summary>The ufunc of a min / max reduction kind (np.nanmax IS np.fmax.reduce on an array).</summary>
        /// <param name="kind">Min, Max, NanMin or NanMax.</param>
        /// <returns>The op.</returns>
        private static MinMaxOp MinMaxOpOf(NDExprReduceKind kind) => kind switch
        {
            NDExprReduceKind.Max => MinMaxOp.Max,
            NDExprReduceKind.Min => MinMaxOp.Min,
            NDExprReduceKind.NanMax => MinMaxOp.FMax,
            _ => MinMaxOp.FMin,
        };
    }
}
