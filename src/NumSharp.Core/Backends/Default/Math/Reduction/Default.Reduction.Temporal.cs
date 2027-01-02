using System;
using System.Reflection;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Kernels;
using NumSharp.Backends.Temporal;
using static NumSharp.Backends.NumPyMinMaxReduce;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        private static bool HasTemporalReductionOperand(NDArray array, DType dtype, NDArray output)
            => IsTemporal(array.dtype) || IsTemporal(dtype) || IsTemporal(output?.dtype);

        private readonly record struct TemporalReductionLoop(DType Accumulator, DType Operand);

        private static string TemporalReductionName(BinaryOp operation)
            => operation == BinaryOp.Add ? "add" : NumPyMinMaxReduce.UfuncName(ExtremumReductionOperation(operation));

        private static TemporalReductionLoop ResolveTemporalReduction(DType input, DType dtype, DType output,
            BinaryOp operation, string method)
        {
            DType first = output ?? input;
            bool add = operation == BinaryOp.Add;
            bool firstTemporal = IsTemporal(first);
            bool inputTemporal = IsTemporal(input);
            string name = TemporalReductionName(operation);
            DType accumulator, operand;
            if (add && (firstTemporal || inputTemporal))
            {
                if ((!firstTemporal && first.kind is not ('b' or 'i' or 'u')) ||
                    (!inputTemporal && input.kind is not ('b' or 'i' or 'u')) || first.kind == 'M' && input.kind == 'M')
                    throw new UFuncBinaryResolutionError(name, first, input);

                DType common = firstTemporal && inputTemporal ? PromoteTemporalReduction(first, input)
                    : NativeReductionDescriptor(firstTemporal ? first : input);
                accumulator = operand = common;
                if (common.kind == 'M')
                {
                    DType delta = DTypeRegistry.TimeDelta64.Descr(common.DatetimeMetadata.Value);
                    DType left = first.kind == 'M' ? common : delta;
                    operand = input.kind == 'M' ? common : delta;
                    if (left != accumulator || (method != "reduce" && operand != accumulator))
                        throw new TypeError($"the resolved dtypes are not compatible with {name}.{method}. " +
                            $"Resolved ({left.ToString(true)}, {operand.ToString(true)}, {accumulator.ToString(true)})");
                }
            }
            else if (dtype is not null && !IsTemporal(dtype) && dtype.kind is 'b' or 'i' or 'u' or 'f' or 'c')
                accumulator = operand = dtype;
            else if (dtype is not null && !IsTemporal(dtype))
                throw new UFuncNoLoopError(name, 2, dtype.Meta, input.Meta, dtype.Meta);
            else if (firstTemporal || inputTemporal)
            {
                if (dtype is null && (!firstTemporal || !inputTemporal))
                {
                    DType temporal = firstTemporal ? first : input;
                    DType other = firstTemporal ? input : first;
                    if (other.Meta is StringDTypeMeta)
                        throw new UFuncNoLoopError(name, 2, first, input, null);
                    if (temporal.kind != 'm' || other.kind is not ('b' or 'i' or 'u') || other.typecode == NPTypeCode.UInt64)
                        throw new UFuncNoLoopError(name, 2, first.Meta, input.Meta, null);
                }
                accumulator = operand = PromoteTemporalReduction(first, input);
            }
            else
            {
                // The legacy uniform resolver falls back to the actual numeric descriptors
                // for a class-only temporal signature. Add has no datetime accumulator.
                if (add && dtype.kind == 'M' || input.kind is not ('b' or 'i' or 'u' or 'f' or 'c'))
                    throw new UFuncNoLoopError(name, 2, dtype.Meta, input.Meta, dtype.Meta);
                accumulator = operand = PromoteTemporalReduction(first, input);
            }

            return new TemporalReductionLoop(accumulator, operand);
        }

        private static DType PromoteTemporalReduction(DType first, DType input)
            => first.Equals(input) ? NativeReductionDescriptor(input) : DTypePromotion.PromoteTypes(first, input);

        private static DType NativeReductionDescriptor(DType dtype)
            => dtype.isnative ? dtype : dtype.WithByteOrder(DType.NPY_NATIVE);

        [NDAnchored]
        private unsafe NDArray ReduceTemporal(NDArray array, NDAxis? axis, DType dtype, NDArray output,
            bool keepdims, object initial, NDArray where, BinaryOp operation)
        {
            ReductionArguments.ValidateParsedArguments(output, where);
            bool[] flags = ReductionArguments.AxisFlags(array.ndim, axis);
            string name = TemporalReductionName(operation);
            TemporalReductionLoop loop = ResolveTemporalReduction(array.dtype, dtype, output?.dtype, operation, "reduce");
            ReductionArguments.ValidateOperands(array, flags, keepdims, output, where, name);

            if (!IsTemporal(loop.Accumulator))
            {
                using NDArray inputTicks = NumericTemporalView(array);
                using NDArray outputTicks = NumericTemporalView(output);
                if (inputTicks is not null && outputTicks is not null && (initial is null || initial == Missing.Value))
                {
                    ValidateReductionWithoutIdentity(array.Shape, flags, where, name);
                    MaxMinThroughIterator(inputTicks, flags, keepdims, outputTicks, where, loop.Accumulator.typecode,
                        null, ExtremumReductionOperation(operation), array, output);
                    return output;
                }
                object seedArgument = initial == Missing.Value ? null : initial;
                NDArray numeric = operation == BinaryOp.Add
                    ? AddMulNumPy(array, axis, keepdims, loop.Accumulator, output, seedArgument, where,
                        multiply: false, startFromFirst: initial is null)
                    : MaxMinNumPy(inputTicks ?? array, axis, outputTicks ?? output, keepdims, seedArgument,
                        where, ExtremumReductionOperation(operation), loop.Accumulator, treatTrueScalarAsNoMask: false);
                return output ?? PreserveReductionDescriptor(numeric, inputTicks ?? array, loop.Accumulator, null);
            }

            // COPY_IF_OVERLAP substitutes a loop-typed accumulator and commits it only after the loop succeeds.
            bool writeback = output is not null && (NDMemOverlap.SolveMayShareMemory(output, array, 1) != MemOverlap.No ||
                where is not null && NDMemOverlap.SolveMayShareMemory(output, where, 1) != MemOverlap.No);
            if (!writeback)
                ValidateTemporalReductionCast(loop.Accumulator, output?.dtype);
            bool seedFromFirst = initial is null || initial == Missing.Value && operation != BinaryOp.Add;
            if (seedFromFirst)
                ValidateReductionWithoutIdentity(array.Shape, flags, where, name);

            long seed = 0;
            if (!seedFromFirst)
            {
                if (initial != Missing.Value)
                    seed = PackTemporalInitial(initial, loop.Accumulator);
                else if (loop.Accumulator.kind == 'M' && loop.Accumulator.DatetimeMetadata.Value.IsGeneric)
                    seed = PackTemporalInitial(0L, loop.Accumulator);
            }
            NumPyReduceIterator.Loop<long, long> fold = GetTemporalFold(operation, loop.Accumulator.kind == 'M');
            if (array.ndim == 1 && flags[0] && !keepdims && output is null && where is null &&
                array.Shape.IsContiguous && array.Storage.IsDataAligned && array.dtype.Equals(loop.Operand))
                return ReduceTemporalVector(array, loop.Accumulator, fold, seedFromFirst, seed);

            bool outputCast = output is not null && !writeback &&
                (!output.Storage.IsDataAligned || !output.dtype.Equals(loop.Accumulator));
            bool inputCast = !array.Storage.IsDataAligned || !array.dtype.Equals(loop.Operand);
            NumPyReduceIterator iterator = NumPyReduceIterator.Build(array.Shape, flags, keepdims, output?.Shape, where?.Shape,
                outputCast, inputCast, NDIterBufferManager.CurrentBufferSize, replaceOut: writeback);
            bool allocate = output is null || writeback;
            NDArray result = allocate ? NewArray(loop.Accumulator, iterator.ResultDims.Length == 0
                ? Shape.Scalar : new Shape(iterator.ResultDims, iterator.ResultStrides, copy: false), fillZeros: false) : output;
            try
            {
                long skip = InitializeTemporalReduction(result, array, flags, keepdims, loop.Accumulator, seedFromFirst, seed);
                if (iterator.IterSize != 0)
                {
                    byte* o = (byte*)result.Address + result.Shape.offset * result.dtypesize;
                    byte* x = (byte*)array.Address + array.Shape.offset * array.dtypesize;
                    byte* m = where is null ? null : (byte*)where.Address + where.Shape.offset;
                    if (!outputCast && !inputCast)
                        iterator.Run(o, NPTypeCode.Int64, x, NPTypeCode.Int64, m, NPTypeCode.Int64, skip, fold);
                    else
                        iterator.Run(o, result.dtypesize, new TemporalReductionCast(result.dtype, loop.Accumulator).Run,
                            new TemporalReductionCast(loop.Accumulator, result.dtype).Run, x, array.dtypesize,
                            new TemporalReductionCast(array.dtype, loop.Operand).Run, skip, fold, m);
                }
                if (writeback)
                {
                    CopyTemporalReduction(output, result);
                    result.Dispose();
                }
                return output ?? result.PyArray_Return();
            }
            catch
            {
                if (allocate)
                    result.Dispose();
                throw;
            }
        }

        [NDAnchored]
        private unsafe NDArray ReduceTemporalVector(NDArray array, DType loop, NumPyReduceIterator.Loop<long, long> fold,
            bool seedFromFirst, long seed)
        {
            long* ticks = (long*)array.Address + array.Shape.offset;
            long count = array.size;
            if (seedFromFirst)
            {
                seed = *ticks++;
                count--;
            }
            if (count != 0)
            {
                if (fold.Reduce != null)
                    seed = fold.Reduce(seed, ticks, 1, count);
                else
                    fold.Binary(&seed, 0, ticks, 1, count);
            }
            NDArray result = NewArray(loop, Shape.Scalar, fillZeros: false);
            *(long*)result.Address = seed;
            return result.PyArray_Return();
        }

        private static unsafe long PackTemporalInitial(object initial, DType loop)
        {
            long ticks;
            if (initial is NDArray source && source.ndim == 0)
            {
                byte* item = (byte*)source.Address + source.Shape.offset * source.dtypesize;
                if (source.dtype.kind is 'b' or 'i' or 'u' or 'f' or 'c' or 'M' or 'm')
                    new TemporalReductionCast(source.dtype, loop).Run(item, 0, (byte*)&ticks, 0, 1);
                else
                    loop.Meta.setitem(loop, source.dtype.Meta.getitem(source.dtype, item, source.Storage.InternalArray),
                        (byte*)&ticks, null);
                GC.KeepAlive(source);
            }
            else
                loop.Meta.setitem(loop, initial, (byte*)&ticks, null);
            return ticks;
        }

        private unsafe long InitializeTemporalReduction(NDArray result, NDArray input, bool[] flags, bool keepdims,
            DType loop, bool seedFromFirst, long seed)
        {
            if (result.ndim == 0)
            {
                byte* destination = (byte*)result.Address + result.Shape.offset * result.dtypesize;
                if (!seedFromFirst)
                    new TemporalReductionCast(loop, result.dtype).Run((byte*)&seed, 0, destination, 0, 1);
                else
                    new TemporalReductionCast(input.dtype, result.dtype).Run(
                        (byte*)input.Address + input.Shape.offset * input.dtypesize, 0, destination, 0, 1);
                return seedFromFirst ? 1 : 0;
            }
            if (!seedFromFirst)
            {
                using NDArray initial = NewArray(loop, Shape.Scalar, fillZeros: false);
                *(long*)initial.Address = seed;
                CopyTemporalReduction(result, initial);
                return 0;
            }
            if (result.size == 0)
                return 0;

            Slice[] first = new Slice[flags.Length];
            for (int d = 0; d < flags.Length; d++)
                first[d] = flags[d] ? (keepdims ? new Slice(0, 1) : Slice.Index(0)) : Slice.All;
            using NDArray view = first.Length == 0 ? input.view() : input[first];
            CopyTemporalReduction(result, view);
            return result.size;
        }

        [NDAnchored]
        private NDArray AccumulateTemporal(NDArray array, NDAxis? axis, DType dtype, NDArray output, BinaryOp operation)
        {
            ReductionArguments.ValidateParsedArguments(output, null);
            int ax = NDAxis.NormalizeUfuncSingleAxis(axis, array.ndim, "accumulate");
            DType loop = ResolveTemporalReduction(array.dtype, dtype, output?.dtype, operation, "accumulate").Accumulator;
            if (!IsTemporal(loop))
            {
                using NDArray inputTicks = NumericTemporalView(array);
                using NDArray outputTicks = NumericTemporalView(output);
                NDArray numeric = operation == BinaryOp.Add
                    ? base.AccumulateUfunc(array, axis, loop, output, multiply: false)
                    : AccumulateExtremum(inputTicks ?? array, axis, loop, outputTicks ?? output, operation);
                return output ?? numeric;
            }
            if (output is not null && !SameDimensions(output.Shape, array.Shape))
                throw MisfitOutError(output, array, ax, loop);
            ValidateTemporalReductionCast(loop, output?.dtype);
            if (array.size == 0)
                return output ?? NewArray(loop, AccumulateOutputLayout(array.Shape), fillZeros: false);

            using NDArray cast = array.dtype.Equals(loop) && array.Storage.IsDataAligned ? null : CastTemporalReduction(array, loop);
            NDArray input = cast ?? array;
            bool direct = output is not null && output.dtype.Equals(loop) && output.Storage.IsDataAligned &&
                (NDMemOverlap.IsElementwiseAlias(input, output) || NDMemOverlap.SolveMayShareMemory(output, input, 1) == MemOverlap.No);
            NDArray result = direct ? output : NewArray(loop, AccumulateOutputLayout(array.Shape), fillZeros: false);
            try
            {
                bool orderMatters = direct && result.ndim > 1 && !result.Shape.IsContiguous && !result.Shape.IsFContiguous &&
                    NDMemOverlap.SolveMayHaveInternalOverlap(result, 1) != MemOverlap.No;
                RunTemporalScan(input, result, ax, operation, orderMatters);
                if (output is null || direct)
                    return result;
                CopyTemporalReduction(output, result);
                result.Dispose();
                return output;
            }
            catch
            {
                if (!direct)
                    result.Dispose();
                throw;
            }
        }

        [NDScopedCovered]
        private unsafe NDArray ReduceAtTemporal(NDArray array, NDArray starts, int axis, DType dtype, NDArray output, BinaryOp operation)
        {
            DType loop = ResolveTemporalReduction(array.dtype, dtype, output?.dtype, operation, "reduceat").Accumulator;
            if (!IsTemporal(loop))
            {
                using NDArray inputTicks = NumericTemporalView(array);
                using NDArray outputTicks = NumericTemporalView(output);
                NDArray numeric = ExecuteReduceAt(inputTicks ?? array, starts, axis, loop, outputTicks ?? output, operation, TemporalReductionName(operation));
                return output ?? numeric;
            }
            ValidateTemporalReductionCast(loop, output?.dtype);
            using NDArray cast = array.dtype.Equals(loop) && array.Storage.IsDataAligned ? null : CastTemporalReduction(array, loop);
            bool outputCast = output is not null && !output.dtype.Equals(loop);
            using NDArray temporary = outputCast ? NewArray(loop, AccumulateOutputLayout(output.Shape), fillZeros: false) : null;
            NDArray result = operation == BinaryOp.Add
                ? RunReduceAt<long>(cast ?? array, starts, axis, loop, temporary ?? output, null,
                    &TryAddTemporalToAccumulator, static () => new OverflowError(DeltaAdditionOverflow))
                : RunReduceAt(cast ?? array, starts, axis, loop, temporary ?? output, GetTemporalFold(operation).Reduce);
            if (!outputCast)
                return result;
            CopyTemporalReduction(output, result);
            return output;
        }

        private static NDArray NumericTemporalView(NDArray array)
            => IsTemporal(array?.dtype) ? array.view(DType.Int64) : null;

        private NDArray CastTemporalReduction(NDArray input, DType descriptor)
        {
            NDArray result = NewArray(descriptor, NDIter.CopyAsShape(input.Shape, 'K'), fillZeros: false);
            try
            {
                CopyTemporalReduction(result, input);
                return result;
            }
            catch
            {
                result.Dispose();
                throw;
            }
        }

        [NDAnchored]
        private static unsafe void CopyTemporalReduction(NDArray destination, NDArray source)
        {
            if (source.dtype.Equals(destination.dtype))
            {
                UnmanagedStorage.Copyto(destination, source, NPY_CASTING.NPY_NO_CASTING);
                return;
            }
            TemporalReductionCast cast = new(source.dtype, destination.dtype);
            UnmanagedStorage.RawArrayAssignArray(destination.Storage, source.Storage, null,
                static (p, s, n, context) => ((TemporalReductionCast*)context)->Run((byte*)p[0], s[0], (byte*)p[1], s[1], n),
                &cast);
        }

        private static unsafe NumPyReduceIterator.Loop<long, long> GetTemporalFold(BinaryOp operation, bool dateAccumulator = false)
            => operation switch
            {
                BinaryOp.Add when dateAccumulator => new(null, &AddTemporalDateRun),
                BinaryOp.Add => new(null, &AddTemporalDeltaRun),
                BinaryOp.Maximum => NumPyMinMaxLoops.Seq<long, TemporalMaxFold>(),
                BinaryOp.Minimum => NumPyMinMaxLoops.Seq<long, TemporalMinFold>(),
                BinaryOp.FMax => NumPyMinMaxLoops.Seq<long, TemporalFMaxFold>(),
                BinaryOp.FMin => NumPyMinMaxLoops.Seq<long, TemporalFMinFold>(),
                _ => throw new ArgumentOutOfRangeException(nameof(operation))
            };

        private static void RunTemporalScan(NDArray input, NDArray output, int axis, BinaryOp operation, bool orderMatters)
        {
            switch (operation)
            {
                case BinaryOp.Add: RunTemporalScan<TemporalAddFold>(input, output, axis, orderMatters, deferOverflow: true); break;
                case BinaryOp.Maximum: RunTemporalScan<TemporalMaxFold>(input, output, axis, orderMatters); break;
                case BinaryOp.Minimum: RunTemporalScan<TemporalMinFold>(input, output, axis, orderMatters); break;
                case BinaryOp.FMax: RunTemporalScan<TemporalFMaxFold>(input, output, axis, orderMatters); break;
                case BinaryOp.FMin: RunTemporalScan<TemporalFMinFold>(input, output, axis, orderMatters); break;
                default: throw new ArgumentOutOfRangeException(nameof(operation));
            }
        }

        private static unsafe void RunTemporalScan<TRule>(NDArray input, NDArray output, int axis,
            bool orderMatters, bool deferOverflow = false) where TRule : struct, ISequentialNanRule<long>
        {
            if (!orderMatters)
            {
                NDAxisIter.ExecuteSameType<long, SequentialScan<long, TRule>>(input.Storage, output.Storage, axis, deferOverflow);
                return;
            }

            // An output cell shared by two scan lines must receive the last write in NumPy's outer iterator order.
            using NDIterRef iterator = NDIterRef.AdvancedNew(2, [output, input], NDIterGlobalFlags.MULTI_INDEX,
                NPY_ORDER.NPY_KEEPORDER, NPY_CASTING.NPY_NO_CASTING, [NDIterPerOpFlags.READWRITE, NDIterPerOpFlags.READONLY]);
            iterator.RemoveAxis(axis);
            iterator.RemoveMultiIndex();
            iterator.EnableExternalLoop();
            bool overflow = false;
            iterator.ExecuteGeneric(new TemporalScanLines<TRule>(input.Shape.dimensions[axis], input.Shape.strides[axis],
                output.Shape.strides[axis], &overflow));
            if (overflow)
                throw new OverflowError(DeltaAdditionOverflow);
        }

        private readonly unsafe struct TemporalScanLines<TRule>(long length, long inputStride, long outputStride, bool* overflow)
            : INDInnerLoop where TRule : struct, ISequentialNanRule<long>
        {
            public void Execute(void** pointers, long* strides, long count)
            {
                byte* destination = (byte*)pointers[0];
                byte* source = (byte*)pointers[1];
                for (long i = 0; i < count; i++)
                {
                    try
                    {
                        SequentialScan<long, TRule>.Execute((long*)source, (long*)destination, inputStride, outputStride, length);
                    }
                    catch (OverflowError)
                    {
                        *overflow = true;
                    }
                    destination += strides[0];
                    source += strides[1];
                }
            }
        }

        private readonly struct TemporalMaxFold : ISequentialNanRule<long>
        {
            public static long Fold(long a, long b) => a == TemporalCalendar.NaT || b == TemporalCalendar.NaT
                ? TemporalCalendar.NaT : Math.Max(a, b);
        }

        private readonly struct TemporalMinFold : ISequentialNanRule<long>
        {
            public static long Fold(long a, long b) => Math.Min(a, b);
        }

        private readonly struct TemporalFMaxFold : ISequentialNanRule<long>
        {
            public static long Fold(long a, long b) => Math.Max(a, b);
        }

        private readonly struct TemporalFMinFold : ISequentialNanRule<long>
        {
            public static long Fold(long a, long b) => a == TemporalCalendar.NaT ? b
                : b == TemporalCalendar.NaT ? a : Math.Min(a, b);
        }

        private readonly struct TemporalAddFold : ISequentialNanRule<long>
        {
            public static long Fold(long a, long b) => AddTemporalCounts(a, b, DeltaAdditionOverflow);
        }

        private const string DeltaAdditionOverflow = "Overflow in timedelta64 + timedelta64 addition";
        private const string DateAdditionOverflow = "Overflow in datetime64 + timedelta64 addition";

        private static long AddTemporalCounts(long a, long b, string overflow)
        {
            if (!TryAddTemporalCounts(a, b, out long sum))
                throw new OverflowError(overflow);
            return sum;
        }

        private static bool TryAddTemporalCounts(long a, long b, out long sum)
        {
            if (a == TemporalCalendar.NaT || b == TemporalCalendar.NaT)
            {
                sum = TemporalCalendar.NaT;
                return true;
            }
            sum = unchecked(a + b);
            return ((a ^ sum) & (b ^ sum)) >= 0 && sum != TemporalCalendar.NaT;
        }

        private static unsafe void AddTemporalDateRun(long* o, long os, long* x, long xs, long n)
            => AddTemporalRun(o, os, x, xs, n, DateAdditionOverflow);

        private static unsafe void AddTemporalDeltaRun(long* o, long os, long* x, long xs, long n)
            => AddTemporalRun(o, os, x, xs, n, DeltaAdditionOverflow);

        private static unsafe void AddTemporalRun(long* output, long outputStride, long* source, long sourceStride,
            long count, string overflow)
        {
            if (outputStride == 0)
            {
                if (!TryAddTemporalToAccumulator(output, source, sourceStride, count))
                    throw new OverflowError(overflow);
                return;
            }
            for (long i = 0; i < count; i++)
            {
                *output = AddTemporalCounts(*output, *source, overflow);
                output += outputStride;
                source += sourceStride;
            }
        }

        private static unsafe bool TryAddTemporalToAccumulator(long* output, long* source, long stride, long count)
        {
            long accumulator = *output;
            for (long i = 0; i < count; i++)
            {
                if (!TryAddTemporalCounts(accumulator, *source, out long sum))
                {
                    *output = accumulator;
                    return false;
                }
                accumulator = sum;
                source += stride;
            }
            *output = accumulator;
            return true;
        }
    }
}
