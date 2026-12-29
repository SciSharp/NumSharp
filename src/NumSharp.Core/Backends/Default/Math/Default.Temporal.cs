using System;
using System.Runtime.CompilerServices;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Kernels;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        private static bool HasTemporalOperand(NDArray lhs, NDArray rhs)
            => lhs.typecode is NPTypeCode.DateTime64 or NPTypeCode.TimeDelta64
                || rhs.typecode is NPTypeCode.DateTime64 or NPTypeCode.TimeDelta64;

        private unsafe NDArray ExecuteTemporalBinary(NDArray lhs, NDArray rhs, BinaryOp op,
            DType dtype, NDArray output, NDArray where)
        {
            string name = UfuncName(op);
            if (dtype is not null)
                ThrowIfNotGeneralDType(dtype);
            Strings.NDStringUfuncs.ThrowIfOutWhereInvalid(output, where);
            DType left = lhs.dtype, right = rhs.dtype;
            bool leftTemporal = left.Meta is DatetimeDTypeMeta;
            bool rightTemporal = right.Meta is DatetimeDTypeMeta;
            bool leftDate = left.kind == 'M';
            bool rightDate = right.kind == 'M';
            if ((!leftTemporal && !(left.typecode.IsInteger() || left.typecode == NPTypeCode.Boolean))
                || (!rightTemporal && !(right.typecode.IsInteger() || right.typecode == NPTypeCode.Boolean))
                || (op == BinaryOp.Add && leftDate && rightDate)
                || (op == BinaryOp.Subtract && rightDate && !leftDate))
                throw new UFuncBinaryResolutionError(name, left, right);

            DatetimeMetaData units = leftTemporal && rightTemporal
                ? DatetimeMetaData.GreatestCommonDivisor(left.DatetimeMetadata.Value, right.DatetimeMetadata.Value,
                    strictWithNonlinearUnits1: !leftDate && !rightDate, strictWithNonlinearUnits2: !leftDate && !rightDate)
                : (left.DatetimeMetadata ?? right.DatetimeMetadata).Value;

            bool dateResult = (leftDate || rightDate) && !(leftDate && rightDate);
            DatetimeDTypeMeta outputClass = dateResult ? DTypeRegistry.DateTime64 : DTypeRegistry.TimeDelta64;
            DType result = outputClass.Descr(units);
            DType leftLoop = ResolveTemporalInput(left, units, name, 0);
            DType rightLoop = ResolveTemporalInput(right, units, name, 1);
            if (output is not null && !DTypeCasting.CanCastTypeTo(result, output.dtype, NPY_CASTING.NPY_SAME_KIND_CASTING))
                throw new UFuncOutputCastingError(name, 1, "same_kind", result, output.dtype, 2);
            if (output is not null && output.dtype.Meta is not DatetimeDTypeMeta)
                throw new NotSupportedException($"Temporal {name} requires a temporal output array.");

            (Shape input, _) = BroadcastUfuncInputs(lhs, rhs, output, where);
            Shape iteration = ResolveUfuncIterationShape(input.Clean(), new[] { lhs, rhs }, output, where);
            NDArray target = output ?? NewArray(result,
                WhereResultShape(iteration.Clean(), lhs.Shape, rhs.Shape, where), false);
            try
            {
                if (target.size != 0)
                {
                    // Resolve input units during buffer fills, before the masked kernel runs.
                    // Output casts run on selected cells during the iterator's write-back.
                    DType outLoop = output?.dtype.DatetimeMetadata == result.DatetimeMetadata ? null : result;
                    bool buffered = leftLoop is not null || rightLoop is not null || (output is not null && outLoop is not null);
                    NDIterGlobalFlags flags = NDIterGlobalFlags.EXTERNAL_LOOP | NDIterGlobalFlags.COPY_IF_OVERLAP;
                    DType[] descriptors = null;
                    if (buffered)
                    {
                        flags |= NDIterGlobalFlags.BUFFERED | NDIterGlobalFlags.DELAY_BUFALLOC | NDIterGlobalFlags.GROWINNER;
                        descriptors = where is null ? new[] { leftLoop, rightLoop, outLoop }
                            : new[] { leftLoop, rightLoop, outLoop, null };
                    }
                    using NDIterRef iterator = NDIterRef.AdvancedNew(where is null ? 3 : 4,
                        where is null ? new[] { lhs, rhs, target } : new[] { lhs, rhs, target, where },
                        flags, NPY_ORDER.NPY_KEEPORDER,
                        buffered ? NPY_CASTING.NPY_UNSAFE_CASTING : NPY_CASTING.NPY_NO_CASTING,
                        where is null ? s_ufuncBinaryOutFlags : s_ufuncBinaryOutMaskedFlags, opDescrs: descriptors);
                    iterator.ForEach(op == BinaryOp.Subtract ? TemporalBinaryLoop<TemporalSubtract> : TemporalBinaryLoop<TemporalAdd>);
                }
                return output ?? target.PyArray_Return();
            }
            catch
            {
                if (output is null)
                    target.Dispose();
                throw;
            }
        }

        private static DType ResolveTemporalInput(DType input, DatetimeMetaData units, string op, int operand)
        {
            if (input.Meta is not DatetimeDTypeMeta temporal)
                return input.typecode == NPTypeCode.Int64 ? null : DType.Int64;
            if (input.DatetimeMetadata == units)
                return null;
            DType loop = temporal.Descr(units);
            if (!DTypeCasting.CanCastTypeTo(input, loop, NPY_CASTING.NPY_SAME_KIND_CASTING))
                throw new UFuncInputCastingError(op, 2, "same_kind", input, loop, operand);
            return loop;
        }

        private interface ITemporalBinary
        {
            static abstract long Combine(long left, long right);
        }

        private readonly struct TemporalAdd : ITemporalBinary
        {
            public static long Combine(long left, long right) => unchecked(left + right);
        }

        private readonly struct TemporalSubtract : ITemporalBinary
        {
            public static long Combine(long left, long right) => unchecked(left - right);
        }

        private static unsafe void TemporalBinaryLoop<TOp>(void** pointers, long* strides, long count, void* auxiliary)
            where TOp : struct, ITemporalBinary
        {
            byte* left = (byte*)pointers[0], right = (byte*)pointers[1], output = (byte*)pointers[2];
            for (long i = 0; i < count; i++)
            {
                long a = Unsafe.ReadUnaligned<long>(left);
                long b = Unsafe.ReadUnaligned<long>(right);
                long value = a == long.MinValue || b == long.MinValue
                    ? long.MinValue
                    : TOp.Combine(a, b);
                Unsafe.WriteUnaligned(output, value);
                left += strides[0];
                right += strides[1];
                output += strides[2];
            }
        }
    }
}
