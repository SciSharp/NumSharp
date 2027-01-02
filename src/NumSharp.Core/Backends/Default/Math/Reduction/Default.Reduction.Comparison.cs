using System;
using NumSharp.Backends.Iteration;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        private static DType ResolveComparisonFoldLoop(DType input, DType dtype, DType output, string name, string method)
        {
            DTypeMeta inputClass = input.Meta;
            DTypeMeta outputClass = output?.Meta;
            if (dtype is not null)
            {
                DTypeMeta requested = dtype.Meta;
                if (inputClass is VStringDTypeMeta)
                    throw new UFuncNoLoopError(name, 2, requested, inputClass, requested);
                if (requested != DTypeRegistry.Bool)
                    throw NoMatchingUfuncLoop(name);

                if (output is not null && !CanCompareCastToBoolean(output))
                    throw new UFuncInputCastingError(name, 2, "unsafe", output, DType.Boolean, 0);
                if (!CanCompareCastToBoolean(input))
                {
                    // NumPy's legacy reduction resolver receives the input in both slots
                    // unless an output was supplied. Its first input cast is checked first.
                    throw new UFuncInputCastingError(name, 2, "unsafe", input, DType.Boolean, output is null ? 0 : 1);
                }
                return DType.Boolean;
            }

            // PyUFunc_SimpleBinaryComparisonTypeResolver compares common input descriptors.
            // The bool output also has to be a valid input for a subsequent fold step.
            if (inputClass == DTypeRegistry.Bool &&
                (outputClass is null || IsBinaryUfuncNumber(outputClass) || outputClass == DTypeRegistry.TimeDelta64))
                return DType.Boolean;

            if (inputClass is VStringDTypeMeta)
            {
                DTypeMeta left = outputClass is null or VStringDTypeMeta || outputClass == DTypeRegistry.Str
                    ? DTypeRegistry.Bool : outputClass;
                throw new UFuncNoLoopError(name, 2, left, inputClass, null);
            }
            if (output is null)
            {
                if (inputClass is VoidDTypeMeta)
                    throw new UFuncNoLoopError(name, 2, null, inputClass, null);
                throw NoMatchingUfuncLoop(name);
            }
            if (IsTemporal(input) && IsTemporal(output) && inputClass != outputClass)
                throw new UFuncBinaryResolutionError(name, output, input);
            if (inputClass == outputClass && (inputClass is StringDTypeMeta || IsTemporal(input)) ||
                outputClass is VStringDTypeMeta && inputClass == DTypeRegistry.Str ||
                (inputClass == DTypeRegistry.TimeDelta64 && output.kind is 'i' or 'u' ||
                 outputClass == DTypeRegistry.TimeDelta64 && input.kind is 'i' or 'u'))
                throw NoMatchingUfuncLoop(name);

            DTypeMeta accumulator = IsBinaryUfuncNumber(inputClass) && IsBinaryUfuncNumber(outputClass)
                ? DTypeRegistry.Bool : outputClass;
            throw new UFuncNoLoopError(name, 2, accumulator, inputClass, null);
        }

        private NDArray ExecuteComparisonFold(OrderedFold fold, string name, NumPyReduceIterator iterator,
            NDArray mask, long skip, NDArray starts)
            => name switch
            {
                "equal" => ExecuteComparisonFold<BoolEqualFold>(fold, iterator, mask, skip, starts),
                "not_equal" => ExecuteComparisonFold<BoolXorFold>(fold, iterator, mask, skip, starts),
                "less" => ExecuteComparisonFold<BoolLessFold>(fold, iterator, mask, skip, starts),
                "less_equal" => ExecuteComparisonFold<BoolLessEqualFold>(fold, iterator, mask, skip, starts),
                "greater" => ExecuteComparisonFold<BoolGreaterFold>(fold, iterator, mask, skip, starts),
                "greater_equal" => ExecuteComparisonFold<BoolGreaterEqualFold>(fold, iterator, mask, skip, starts),
                _ => throw new ArgumentOutOfRangeException(nameof(name))
            };

        private unsafe NDArray ExecuteComparisonFold<TRule>(OrderedFold fold, NumPyReduceIterator iterator,
            NDArray mask, long skip, NDArray starts) where TRule : struct, ISequentialNanRule<byte>
        {
            if (starts is not null && (ComparisonRequiresTransfer(fold.Input) ||
                fold.Output is not null && ComparisonRequiresTransfer(fold.Output)))
                return ExecuteComparisonReduceAt<TRule>(fold, starts);
            if (iterator is null)
                return ExecuteOrderedFold<byte, TRule>(fold, null, mask, skip, starts);

            NDArray input = fold.Input;
            NDArray output = fold.Output;
            if (!ComparisonRequiresTransfer(input) && !ComparisonRequiresTransfer(output))
                return ExecuteOrderedFold<byte, TRule>(fold, iterator, mask, skip, starts);

            int inputSize = input.Storage.ItemBytes;
            int outputSize = output.Storage.ItemBytes;
            byte* x = (byte*)input.Address + input.Shape.offset * inputSize;
            byte* o = (byte*)output.Address + output.Shape.offset * outputSize;
            byte* m = mask is null ? null : (byte*)mask.Address + mask.Shape.offset;
            try
            {
                iterator.Run(o, outputSize,
                    ResolveReductionTransfer(output.dtype, DType.Boolean, output.Storage.VStringSlice?.Allocator, null),
                    ResolveReductionTransfer(DType.Boolean, output.dtype, null, output.Storage.VStringSlice?.Allocator),
                    x, inputSize, ResolveReductionTransfer(input.dtype, DType.Boolean, input.Storage.VStringSlice?.Allocator, null),
                    skip, NumPyMinMaxLoops.Seq<byte, TRule>(), m);
            }
            finally
            {
                GC.KeepAlive(input);
                GC.KeepAlive(output);
                GC.KeepAlive(mask);
            }
            return output;
        }

        private NDArray ExecuteComparisonReduceAt<TRule>(OrderedFold fold, NDArray starts)
            where TRule : struct, ISequentialNanRule<byte>
        {
            using NDArray input = ComparisonRequiresTransfer(fold.Input) ? CastComparisonInput(fold.Input) : null;
            NDArray source = input ?? fold.Input;
            NDArray output = fold.Output;
            if (output is null || !ComparisonRequiresTransfer(output))
                return ExecuteOrderedFold<byte, TRule>(new OrderedFold(source, output, fold.Axis, fold.Loop),
                    null, null, 0, starts);

            // reduceat's UPDATEIFCOPY output takes a dtype-converted copy of the
            // destination. Retain its shape so the segment iterator validates it.
            using NDArray temporary = CastComparisonInput(output);
            ExecuteOrderedFold<byte, TRule>(new OrderedFold(source, temporary, fold.Axis, fold.Loop), null, null, 0, starts);
            CopyComparisonOutput(output, temporary);
            return output;
        }

        // Use truth rather than raw byte equality. Views can have noncanonical true bytes.
        private readonly struct BoolEqualFold : ISequentialNanRule<byte>
        {
            public static byte Fold(byte left, byte right) => (byte)((left != 0) == (right != 0) ? 1 : 0);
        }

        private readonly struct BoolLessFold : ISequentialNanRule<byte>
        {
            public static byte Fold(byte left, byte right) => (byte)(left == 0 && right != 0 ? 1 : 0);
        }

        private readonly struct BoolLessEqualFold : ISequentialNanRule<byte>
        {
            public static byte Fold(byte left, byte right) => (byte)(left == 0 || right != 0 ? 1 : 0);
        }

        private readonly struct BoolGreaterFold : ISequentialNanRule<byte>
        {
            public static byte Fold(byte left, byte right) => (byte)(left != 0 && right == 0 ? 1 : 0);
        }

        private readonly struct BoolGreaterEqualFold : ISequentialNanRule<byte>
        {
            public static byte Fold(byte left, byte right) => (byte)(left != 0 || right == 0 ? 1 : 0);
        }
    }
}
