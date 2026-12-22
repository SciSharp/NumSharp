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
        //     scratch, and each block is folded in the schedule NumPy's reduction runs over t. Only for operands that form
        //     one dense run in one shared memory order, where that schedule is known;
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
        /// <param name="program">The reduction program (its <c>Reduce</c> carries the kind, axis, keepdims and ddof).</param>
        /// <param name="inputs">The call's operand arrays.</param>
        /// <param name="out">NumPy's <c>out=</c>, or null for a fresh result.</param>
        /// <param name="options">The call's keywords; only an explicit <c>casting=</c> is read, a rule NumPy's reductions do
        ///     not have.</param>
        /// <returns>The reduced array in NumPy's layout, writeable and owned by the caller (a flat reduction is 0-d), or
        ///     <paramref name="out"/> itself.</returns>
        /// <exception cref="AxisError">The axis is out of range for the reduced operand's rank.</exception>
        /// <exception cref="ValueError">An <paramref name="out"/> of the wrong shape (NumPy's reduction texts), or an empty
        ///     reduction without an identity (<c>zero-size array to reduction operation maximum which has no identity</c>,
        ///     <c>attempt to get argmax of an empty sequence</c>).</exception>
        /// <exception cref="UFuncOutputCastingError">An <paramref name="out"/> dtype the explicit <c>casting=</c> rule
        ///     refuses (a <see cref="TypeError"/>).</exception>
        /// <exception cref="TypeError">An <paramref name="out"/> dtype NumPy's function refuses (np.argmax takes a safe cast
        ///     to intp).</exception>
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
                ValidateReduceOut(@out, StatementOperandDims(operand, inputs), reduce);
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

            NDArray owned1 = null, owned2 = null;
            try
            {
                return ReduceStatement(reduce, StatementOperand(operand, inputs, out owned1, out owned2), @out);
            }
            finally
            {
                // A view before the buffer it views. No reduction returns a view of its operand.
                owned1?.Dispose();
                owned2?.Dispose();
            }
        }

        /// <summary>
        ///     The NumPy function a reduction node stands for, run over its operand: <c>np.sum(x, axis, out=...,
        ///     keepdims=...)</c> and its siblings, through this engine's members.
        /// </summary>
        /// <param name="reduce">The reduction node.</param>
        /// <param name="x">The reduced operand (for the truth and NaN-family factories the operand of their rewrite, so that
        ///     np.any / np.count_nonzero / np.nansum read the values themselves).</param>
        /// <param name="out">NumPy's <c>out=</c>, or null.</param>
        /// <returns>The result: <paramref name="out"/>, or a fresh writeable array (a flat reduction's read-only 0-d stand-in
        ///     for NumPy's scalar is made writeable: np.evaluate answers with an array of its own).</returns>
        /// <exception cref="UFuncOutputCastingError">An <paramref name="out"/> for a count that int64 does not go into
        ///     (NumPy's np.count_nonzero has no <c>out=</c>: the elementwise <c>same_kind</c> rule applies).</exception>
        /// <exception cref="NotSupportedException">A kind without a function here (a new kind's missing arm).</exception>
        /// <exception cref="Exception">Whatever the function raises, with NumPy's class and text (see
        ///     <see cref="EvaluateReduce"/>).</exception>
        private NDArray ReduceStatement(ReduceNode reduce, NDArray x, NDArray @out)
        {
            NDAxis? axis = NDAxis.FromNullable(reduce.Axis);
            bool keepdims = reduce.Keepdims;

            if (reduce.IsCountNonzero)
            {
                if (@out is null)
                    return AsOwnWriteableResult(CountNonZero(x, axis, keepdims));

                // np.count_nonzero has no out=, so there is no NumPy rule for one: the count is written as an elementwise
                // result is, under the same_kind default (an explicit casting= was handled by the caller).
                ValidateOutCast(NPTypeCode.Int64, @out.typecode, "evaluate", NPY_CASTING.NPY_SAME_KIND_CASTING);
                ValidateReduceOut(@out, x.Shape.dimensions, reduce);
                using var count = CountNonZero(x, axis, keepdims);
                UnmanagedStorage.Copyto(@out, count, NPY_CASTING.NPY_UNSAFE_CASTING);
                return @out;
            }

            NDArray result = reduce.Kind switch
            {
                NDExprReduceKind.Sum => reduce.IsNanFamily
                    ? NanSum(x, axis, keepdims, null, @out)
                    : ReduceAdd(x, axis, keepdims, null, @out),
                NDExprReduceKind.Prod => reduce.IsNanFamily
                    ? NanProd(x, axis, keepdims, null, @out)
                    : ReduceProduct(x, axis, keepdims, null, @out),
                NDExprReduceKind.Mean => ReduceMean(x, axis, keepdims, null, @out),
                NDExprReduceKind.Var => ReduceVar(x, axis, keepdims, reduce.Ddof, null, @out),
                NDExprReduceKind.Std => ReduceStd(x, axis, keepdims, reduce.Ddof, null, @out),
                NDExprReduceKind.NanMean => NanMean(x, axis, null, keepdims, @out),
                NDExprReduceKind.Min => ReduceAMin(x, axis, keepdims, null, @out),
                NDExprReduceKind.Max => ReduceAMax(x, axis, keepdims, null, @out),
                NDExprReduceKind.NanMin => NanMin(x, axis, keepdims, @out),
                NDExprReduceKind.NanMax => NanMax(x, axis, keepdims, @out),
                NDExprReduceKind.Ptp => Ptp(x, reduce.Axis, @out, keepdims),
                NDExprReduceKind.Any => Any(x, reduce.Axis, @out, keepdims),
                NDExprReduceKind.All => All(x, reduce.Axis, @out, keepdims),
                NDExprReduceKind.ArgMax => ReduceArgMax(x, reduce.Axis, keepdims, @out),
                NDExprReduceKind.ArgMin => ReduceArgMin(x, reduce.Axis, keepdims, @out),
                _ => throw new NotSupportedException($"np.evaluate has no statement for the reduction {reduce.Kind}."),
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
        private static NDArray AsOwnWriteableResult(NDArray result)
        {
            if (!result.Shape.IsWriteable && result.Shape.OwnsData)
                result.Storage.SetShapeUnsafe(result.Shape.WithFlags(flagsToSet: ArrayFlags.WRITEABLE));
            return result;
        }

        /// <summary>A caller's <c>out=</c> checked against a reduction's result shape, with NumPy's texts, before any
        ///     work.</summary>
        /// <param name="out">The caller's output array.</param>
        /// <param name="operandDims">The reduced operand's dimensions.</param>
        /// <param name="reduce">The reduction.</param>
        /// <exception cref="ValueError">The out does not have the result's shape.</exception>
        /// <exception cref="IncorrectShapeException">The out does not broadcast with the reduction.</exception>
        /// <remarks>Nothing is checked for an axis out of the operand's range: the reduction reports it.</remarks>
        private static void ValidateReduceOut(NDArray @out, long[] operandDims, ReduceNode reduce)
        {
            if (reduce.Axis is int axis && operandDims.Length > 0)
                ValidateAxisReduceOut(@out, operandDims, axis, reduce.Keepdims, reduce.Kind);
            else
                ValidateFlatReduceOut(@out, operandDims, reduce.Keepdims, reduce.Kind);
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

            // One shape for every streamed input, and an operand that has it: with a 0-d array or an operand the tree does
            // not read beside it, a program streams inputs the reduced tree never sees, whose count is not the tree's.
            var ops = program.IteratorOperands(inputs);
            if (ops.Length == 0 || !AllSameDims(ops) || !program.ReduceOperand.ReadsStreamedInput(program.IsParam))
                return null;
            long[] dims = ops[0].Shape.dimensions;
            long n = ops[0].size;
            if (n == 0 || dims.Length == 0)
                return null;

            int? axis = null;
            if (reduce.Axis is int given)
            {
                int ax = given < 0 ? given + dims.Length : given;
                if (ax < 0 || ax >= dims.Length)
                    return null;
                axis = ax;
            }

            if (@out is not null)
                ValidateReduceOut(@out, dims, reduce);

            NDArray result = axis is int reduced
                ? TryStreamAxisReduction(program, inputs, dims, reduced)
                : TryStreamFlatReduction(program, inputs, n);
            // np.argmax streams over C-ordered operands only, whose K order is the C order its result has.
            return result is null ? null : InReductionLayout(result, ops, axis, reduce.Keepdims);
        }

        /// <summary>
        ///     A reduction of a plain array through the streamed kernels, for this engine's OWN functions; null when it does not
        ///     stream. np.sum counts a mask this way and np.any / np.all fold one, because the byte streams beat their kernels
        ///     there. They must come here and not to np.evaluate, which answers a reduction of a plain array by calling them.
        /// </summary>
        /// <param name="reduction">A reduction tree over embedded arrays (<c>NDExpr.CountNonzero(NDExpr.Arr(mask),
        ///     axis)</c>).</param>
        /// <returns>The fresh writeable result in NumPy's layout, or null (nothing computed).</returns>
        private NDArray TryStream(NDExpr reduction)
        {
            var program = reduction.GetProgram(null, out var inputs);
            return TryStreamReduction(program, inputs, null);
        }

        /// <summary>The streamed reductions over every element, each in the schedule its NumPy function runs over the reduced
        ///     array's memory.</summary>
        /// <param name="program">The reduction program.</param>
        /// <param name="inputs">The call's operand arrays (the streamed ones of one shape).</param>
        /// <param name="n">The element count (&gt; 0).</param>
        /// <returns>A fresh writeable 0-d result, or null when this kind or these operands do not stream.</returns>
        private unsafe NDArray TryStreamFlatReduction(NDExprProgram program, NDArray[] inputs, long n)
        {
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
                    return TryStreamArgReduce(program, inputs);

                case NDExprReduceKind.Any:
                case NDExprReduceKind.All:
                    *slot = reduce.Kind == NDExprReduceKind.All ? (byte)1 : (byte)0;   // the identities of AND and OR
                    return TryStreamBoolFold(program, inputs, n, reduce.Kind, NPTypeCode.Boolean, slot)
                        ? ScalarFromSlot(slot, NPTypeCode.Boolean)
                        : null;

                case NDExprReduceKind.Sum:
                    if (childType == NPTypeCode.Boolean)
                        return TryStreamBoolFold(program, inputs, n, reduce.Kind, NPTypeCode.Int64, slot)
                            ? ScalarFromSlot(slot, NPTypeCode.Int64)
                            : null;
                    return TryStreamFlatReduce(child, inputs, n, sequentialProd: false, slot) ? ScalarFromSlot(slot, childType) : null;

                case NDExprReduceKind.Prod:
                    return TryStreamFlatReduce(child, inputs, n, sequentialProd: true, slot) ? ScalarFromSlot(slot, childType) : null;

                case NDExprReduceKind.NanMean when childType == NPTypeCode.Boolean || IsIntegerMeanChild(childType):
                    // A dtype without a NaN: np.nanmean hands the array to np.mean.
                    goto case NDExprReduceKind.Mean;

                case NDExprReduceKind.Mean:
                    // np._mean: the sum in its loop (float64 for integers and masks), then the engine's own division by the
                    // count. The sum of a mask is the number of its true elements, exactly.
                    if (childType == NPTypeCode.Boolean)
                    {
                        if (!TryStreamBoolFold(program, inputs, n, NDExprReduceKind.Sum, NPTypeCode.Int64, slot))
                            return null;
                        *(double*)slot = *(long*)slot;
                        return AsOwnWriteableResult(FinishMeanLikeNumPy(ScalarFromSlot(slot, NPTypeCode.Double), n, NPTypeCode.Double, float16Result: false));
                    }
                    if (IsIntegerMeanChild(childType))
                        return TryStreamIntegerMeanSum(child, inputs, n, slot)
                            ? AsOwnWriteableResult(FinishMeanLikeNumPy(ScalarFromSlot(slot, NPTypeCode.Double), n, NPTypeCode.Double, float16Result: false))
                            : null;
                    return TryStreamFlatReduce(child, inputs, n, sequentialProd: false, slot)
                        ? AsOwnWriteableResult(FinishMeanLikeNumPy(ScalarFromSlot(slot, childType), n, childType, float16Result: false))
                        : null;

                case NDExprReduceKind.Min:
                case NDExprReduceKind.Max:
                case NDExprReduceKind.NanMin:
                case NDExprReduceKind.NanMax:
                    return TryStreamFlatMinMax(child, inputs, n, MinMaxOpOf(reduce.Kind), slot) ? ScalarFromSlot(slot, childType) : null;

                default:
                    // Ptp reads its operand twice, Var / Std / NanMean need the mean or the count first: their functions
                    // take the operand as an array.
                    return null;
            }
        }

        /// <summary>The streamed reductions along one axis, each in the schedule its NumPy function runs over the reduced
        ///     array's memory.</summary>
        /// <param name="program">The reduction program.</param>
        /// <param name="inputs">The call's operand arrays (the streamed ones of one shape).</param>
        /// <param name="dims">That shape (rank 1 or more, no extent of 0).</param>
        /// <param name="axis">The reduced axis, normalized.</param>
        /// <returns>A fresh writeable, dense result without the reduced axis (C-contiguous, or F-contiguous for operands
        ///     walked in F order), or null when this kind or these operands do not stream.</returns>
        private NDArray TryStreamAxisReduction(NDExprProgram program, NDArray[] inputs, long[] dims, int axis)
        {
            var reduce = program.Reduce;
            var child = program.ChildElementwiseProgram;
            NPTypeCode childType = child.ResultType;

            var reducedDims = new long[dims.Length - 1];
            for (int d = 0, rd = 0; d < dims.Length; d++)
                if (d != axis)
                    reducedDims[rd++] = dims[d];
            Shape reducedShape = reducedDims.Length > 0 ? new Shape(reducedDims, copy: false) : Shape.NewScalar();

            switch (reduce.Kind)
            {
                case NDExprReduceKind.ArgMax:
                case NDExprReduceKind.ArgMin:
                    return TryStreamArgReduce(program, inputs);

                case NDExprReduceKind.Any:
                case NDExprReduceKind.All:
                    return TryStreamAxisBoolFold(program, inputs, axis, reduce.Kind, NPTypeCode.Boolean, reducedShape);

                case NDExprReduceKind.Sum:
                    return childType == NPTypeCode.Boolean
                        ? TryStreamAxisBoolFold(program, inputs, axis, reduce.Kind, NPTypeCode.Int64, reducedShape)
                        : TryStreamAxisReduce(child, inputs, axis, sequentialProd: false, reducedShape);

                case NDExprReduceKind.Prod:
                    return TryStreamAxisReduce(child, inputs, axis, sequentialProd: true, reducedShape);

                case NDExprReduceKind.Mean:
                case NDExprReduceKind.NanMean when childType == NPTypeCode.Boolean:   // no NaN in the dtype: np.mean
                {
                    if (childType == NPTypeCode.Boolean)
                    {
                        // The float64 sum of a mask is the number of its true elements, exactly.
                        using var counts = TryStreamAxisBoolFold(program, inputs, axis, NDExprReduceKind.Sum, NPTypeCode.Int64, reducedShape);
                        return counts is null
                            ? null
                            : AsOwnWriteableResult(FinishMeanLikeNumPy(counts.astype(np.float64, copy: true), dims[axis], NPTypeCode.Double, float16Result: false));
                    }

                    var sum = TryStreamAxisReduce(child, inputs, axis, sequentialProd: false, reducedShape);
                    return sum is null ? null : AsOwnWriteableResult(FinishMeanLikeNumPy(sum, dims[axis], childType, float16Result: false));
                }

                case NDExprReduceKind.Min:
                case NDExprReduceKind.Max:
                case NDExprReduceKind.NanMin:
                case NDExprReduceKind.NanMax:
                    return TryStreamAxisMinMax(child, inputs, axis, MinMaxOpOf(reduce.Kind), reducedShape);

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
