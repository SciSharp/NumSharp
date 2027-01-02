using System;
using System.Reflection;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Strings;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        [NDAnchored]
        internal override unsafe NDArray ReduceOrderedUfunc(NDArray array, NDAxis? axis, DType dtype, NDArray output,
            bool keepdims, object initial, NDArray where, string name)
        {
            UfuncLoopCode(dtype);
            ReductionArguments.ValidateParsedArguments(output, where);
            bool[] flags = ReductionArguments.AxisFlags(array.ndim, axis);
            bool comparison = IsComparisonUfunc(name);
            DType loop = ResolveOrderedLoop(array.dtype, dtype, output?.dtype, name, "reduce", out DType operand);
            if (where is { WasPythonBool: true } && IsTrueScalarMask(where))
                where = null;
            bool reorderable = name is "gcd" or "hypot" or "logaddexp" or "logaddexp2";
            if (!reorderable)
            {
                bool seen = false;
                foreach (bool reduced in flags)
                {
                    if (!reduced)
                        continue;
                    if (seen)
                        throw new ValueError($"reduction operation '{name}' is not reorderable, so at most one axis may be specified");
                    seen = true;
                }
            }
            ReductionArguments.ValidateOperands(array, flags, keepdims, output, where, name);

            bool fromFirst = initial is null || initial == Missing.Value && !reorderable;
            byte* seed = stackalloc byte[ReductionInitial.SlotBytes];
            Span<byte> slot = new(seed, ReductionInitial.SlotBytes);
            if (fromFirst)
            {
                ValidateReductionWithoutIdentity(array.Shape, flags, where, name);
                seed = null;
            }
            else
            {
                object value = initial == Missing.Value ? OrderedIdentity(name) : initial;
                if (IsTemporal(loop))
                    *(long*)seed = PackTemporalInitial(value, loop);
                else
                    ReductionInitial.TryPack(value, loop.typecode, slot);
            }

            bool directComparison = comparison && output is not null && output.dtype == loop && output.Storage.IsDataAligned;
            if ((output is null || directComparison) && where is null && !keepdims && array.ndim == 1 && flags[0] &&
                array.size != 0 && array.dtype == loop && operand == loop && array.Storage.IsDataAligned)
            {
                NDArray scalar = output ?? NewArray(loop, Shape.Scalar, fillZeros: false);
                try
                {
                    byte* first = (byte*)array.Address + array.Shape.offset * loop.itemsize;
                    OrderedFold fold = new(array, scalar, -1, loop, seed: (nint)(fromFirst ? first : seed));
                    ExecuteResolvedFold(fold, name, comparison, null, null, fromFirst ? 1 : 0, null);
                    return output ?? scalar.PyArray_Return();
                }
                catch
                {
                    if (output is null)
                        scalar.Dispose();
                    throw;
                }
            }
            bool writeback = output is not null &&
                (NDMemOverlap.SolveMayShareMemory(output, array, 1) != MemOverlap.No ||
                 where is not null && NDMemOverlap.SolveMayShareMemory(output, where, 1) != MemOverlap.No);
            bool allocate = output is null || writeback;
            bool outCast = !allocate && (output.dtype != loop || !output.Storage.IsDataAligned);
            bool inCast = array.dtype != operand || !array.Storage.IsDataAligned;
            NumPyReduceIterator iterator = NumPyReduceIterator.Build(array.Shape, flags, keepdims, output?.Shape,
                where?.Shape, outCast, inCast, NDIterBufferManager.CurrentBufferSize, replaceOut: writeback);
            NDArray result = allocate ? NewArray(loop, iterator.ResultDims.Length == 0
                ? Shape.Scalar : new Shape(iterator.ResultDims, iterator.ResultStrides, copy: false), fillZeros: false) : output;
            try
            {
                long skip = comparison ? InitializeComparisonReduction(result, array, flags, keepdims, seed) : IsTemporal(loop)
                    ? InitializeTemporalReduction(result, array, flags, keepdims, loop, fromFirst, fromFirst ? 0 : *(long*)seed)
                    : InitializeReduction(result, array, flags, keepdims, loop.typecode, seed, observeLdexpCast: name == "ldexp");
                OrderedFold fold = new(array, result, -1, loop, operand);
                FloatingPointStatus status = FloatingPointStatus.None;
                if (name == "ldexp")
                    status = ExecuteLdexpReduction(fold, iterator, where, skip);
                else
                    ExecuteResolvedFold(fold, name, comparison, iterator, where, skip, null);
                if (status != FloatingPointStatus.None)
                    FloatingPointErrors.Active.Report("reduce", status);
                if (writeback)
                {
                    CopyOrderedResult(output, result, comparison);
                    if (name == "ldexp")
                        ReportLdexpCast(result, output);
                }
                return output ?? result.PyArray_Return();
            }
            catch
            {
                if (output is null)
                    result.Dispose();
                throw;
            }
            finally
            {
                if (writeback)
                    result.Dispose();
            }
        }

        [NDAnchored]
        internal override NDArray AccumulateOrderedUfunc(NDArray array, NDAxis? axis, DType dtype, NDArray output, string name)
        {
            UfuncLoopCode(dtype);
            ReductionArguments.ValidateParsedArguments(output, null);
            int ax = NDAxis.NormalizeUfuncSingleAxis(axis, array.ndim, "accumulate");
            bool comparison = IsComparisonUfunc(name);
            DType loop = ResolveOrderedLoop(array.dtype, dtype, output?.dtype, name, "accumulate", out _);
            if (output is not null && !SameDimensions(output.Shape, array.Shape))
                throw MisfitOutError(output, array, ax, loop);
            if (array.size == 0)
                return output ?? NewArray(loop, AccumulateOutputLayout(array.Shape), fillZeros: false);

            using NDArray cast = array.dtype == loop && array.Storage.IsDataAligned ? null
                : comparison ? CastComparisonInput(array) : IsTemporal(loop) ? CastTemporalReduction(array, loop) : array.astype(loop, 'K');
            NDArray source = cast ?? array;
            bool direct = output is not null && output.dtype == loop && output.Storage.IsDataAligned &&
                NDMemOverlap.SolveMayHaveInternalOverlap(output, 1) == MemOverlap.No &&
                (NDMemOverlap.IsElementwiseAlias(source, output) ||
                 NDMemOverlap.SolveMayShareMemory(output, source, 1) == MemOverlap.No);
            NDArray result = direct ? output : !comparison && NDStringUfuncs.IsText(output) ? output.astype(loop, 'K')
                : NewArray(loop, AccumulateOutputLayout(array.Shape), fillZeros: false);
            try
            {
                ExecuteResolvedFold(new OrderedFold(source, result, ax, loop), name, comparison, null, null, 0, null);
                if (!direct && output is not null)
                    CopyOrderedResult(output, result, comparison);
                return output ?? result;
            }
            catch
            {
                if (output is null)
                    result.Dispose();
                throw;
            }
            finally
            {
                if (!direct && output is not null)
                    result.Dispose();
            }
        }

        [NDScoped]
        internal override unsafe NDArray ReduceAtOrderedUfunc(NDArray array, object indices, NDAxis? axis, DType dtype,
            NDArray output, string name)
        {
            NDArray starts = ReduceAtIndices(indices);
            UfuncLoopCode(dtype);
            ReductionArguments.ValidateParsedArguments(output, null);
            int ax = NDAxis.NormalizeUfuncSingleAxis(axis, array.ndim, "reduceat");
            ValidateReduceAtBounds(starts, array.Shape.dimensions[ax], name);
            DType loop = ResolveOrderedLoop(array.dtype, dtype, output?.dtype, name, "reduceat", out _);
            if (IsComparisonUfunc(name))
                return ExecuteComparisonFold(new OrderedFold(array, output, ax, loop), name, null, null, 0, starts);
            using NDArray cast = IsTemporal(loop) && (array.dtype != loop || !array.Storage.IsDataAligned)
                ? CastTemporalReduction(array, loop) : OrderedReductionInput(array, loop);
            bool outputCast = output is not null && output.dtype != loop &&
                (IsTemporal(loop) || IsTemporal(output.dtype) || NDStringUfuncs.IsText(output));
            using NDArray temporary = !outputCast ? null : NDStringUfuncs.IsText(output) ? output.astype(loop, 'K')
                : NewArray(loop, AccumulateOutputLayout(output.Shape), fillZeros: false);
            NDArray result = ExecuteNumericFold(new OrderedFold(cast ?? array, temporary ?? output, ax, loop), name,
                null, null, 0, starts);
            if (!outputCast)
                return result;
            CopyOrderedResult(output, result);
            return output;
        }

        private static readonly object OrderedZero = 0;
        private static readonly object OrderedNegativeInfinity = double.NegativeInfinity;

        private static object OrderedIdentity(string name)
            => name is "logaddexp" or "logaddexp2" ? OrderedNegativeInfinity : OrderedZero;

        private static NDArray OrderedReductionInput(NDArray array, DType loop)
            => NDStringUfuncs.IsText(array) || array.typecode == NPTypeCode.Void ? array.astype(loop, 'K') : null;

        [NDScopedCovered]
        private NDArray ExecuteResolvedFold(OrderedFold fold, string name, bool comparison, NumPyReduceIterator iterator,
            NDArray mask, long skip, NDArray starts)
            => comparison ? ExecuteComparisonFold(fold, name, iterator, mask, skip, starts)
                : ExecuteNumericFold(fold, name, iterator, mask, skip, starts);

        private static void CopyOrderedResult(NDArray output, NDArray input, bool comparison = false)
        {
            if (comparison)
                CopyComparisonOutput(output, input);
            else if ((IsTemporal(output.dtype) || IsTemporal(input.dtype)) &&
                !NDStringUfuncs.IsText(output) && !NDStringUfuncs.IsText(input))
                CopyTemporalReduction(output, input);
            else
                UnmanagedStorage.Copyto(output, input, NPY_CASTING.NPY_UNSAFE_CASTING);
        }

        private static DType ResolveOrderedLoop(DType input, DType dtype, DType output, string name, string method,
            out DType operand)
        {
            if (IsComparisonUfunc(name))
                return operand = ResolveComparisonFoldLoop(input, dtype, output, name, method);
            DTypeMeta requested = dtype?.Meta;
            if (name == "ldexp")
            {
                BinaryUfuncSignature ldexpSignature = new(requested, null, null, null);
                BinaryUfuncLoop ldexp = ResolveLdexpDTypes(new UfuncDTypeOperand(output), new UfuncDTypeOperand(input),
                    null, ldexpSignature, NPY_CASTING.NPY_UNSAFE_CASTING, reduction: true);
                if (method != "reduce")
                    throw new TypeError($"the resolved dtypes are not compatible with ldexp.{method}. " +
                        $"Resolved ({ldexp.Left.ToString(true)}, {ldexp.Right.ToString(true)}, {ldexp.Output.ToString(true)})");
                operand = ldexp.Right;
                return ldexp.Left;
            }
            if (requested is not null && requested.Kind is not ('i' or 'u') && name is "gcd" or "lcm")
                throw new UFuncNoLoopError(name, 2, requested, input.Meta, requested);
            if (requested == DTypeRegistry.Bool && name == "subtract")
                throw NoMatchingUfuncLoop(name);
            if (dtype is null && (IsTemporal(input) || IsTemporal(output)))
            {
                if (name is "subtract" or "divide" or "floor_divide" or "remainder")
                    return ResolveOrderedTemporalLoop(input, output, name, method, out operand);
                if (name is "gcd" or "lcm")
                    throw new UFuncNoLoopError(name, 2, output?.Meta, input.Meta, null);
                throw NDStringUfuncs.NotSupportedForInputTypes(name);
            }
            BinaryUfuncSignature signature = new(requested, requested, null, null);
            BinaryUfuncLoop loop = ResolveBinaryUfuncDTypes(name, new UfuncDTypeOperand(output),
                new UfuncDTypeOperand(input), null, null, signature, NPY_CASTING.NPY_UNSAFE_CASTING, reduction: true, outputs: 1);
            operand = loop.Right;
            return loop.Left;
        }

        private static DType ResolveOrderedTemporalLoop(DType input, DType output, string name, string method, out DType operand)
        {
            DType left = output ?? input;
            BinaryUfuncLoop loop = ResolveTemporalUfuncDTypes(name, left, input, left.Meta, input.Meta,
                default, comparison: false, originalFirst: left.Meta);
            if (loop.Left != loop.Output || method != "reduce" && loop.Right != loop.Output)
                throw new TypeError($"the resolved dtypes are not compatible with {name}.{method}. " +
                    $"Resolved ({loop.Left.ToString(true)}, {loop.Right.ToString(true)}, {loop.Output.ToString(true)})");
            operand = loop.Right;
            return loop.Left;
        }
    }
}
