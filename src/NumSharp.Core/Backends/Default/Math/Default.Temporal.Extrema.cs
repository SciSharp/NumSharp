using NumSharp.Backends.Iteration;
using NumSharp.Backends.Kernels;
using NumSharp.Backends.Strings;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        private NDArray ExecuteTemporalExtremum(NDArray lhs, NDArray rhs, BinaryOp op, DType dtype, NDArray output, NDArray where)
        {
            if (dtype is not null)
                ThrowIfNotGeneralDType(dtype);
            NDStringUfuncs.ThrowIfOutWhereInvalid(output, where);
            string name = UfuncName(op);
            DType left = lhs.dtype, right = rhs.dtype;
            if (dtype is not null && dtype.Meta is not DatetimeDTypeMeta)
            {
                if (dtype.kind is not ('b' or 'i' or 'u' or 'c' or 'f'))
                    throw NDStringUfuncs.VStringNoLoop(name, [NDStringUfuncs.DispatchMeta(lhs), NDStringUfuncs.DispatchMeta(rhs)], dtype.Meta);
                int operand = DTypeCasting.CanCastTypeTo(left, dtype, NPY_CASTING.NPY_SAME_KIND_CASTING) ? 1 : 0;
                throw new UFuncInputCastingError(name, 2, "same_kind", operand == 0 ? left : right, dtype, operand);
            }

            bool leftTemporal = left.Meta is DatetimeDTypeMeta, rightTemporal = right.Meta is DatetimeDTypeMeta;
            if (!(leftTemporal && rightTemporal ||
                  left.kind == 'm' && right.kind is 'i' or 'u' or 'b' && right.typecode != NPTypeCode.UInt64 ||
                  right.kind == 'm' && left.kind is 'i' or 'u' or 'b' && left.typecode != NPTypeCode.UInt64))
            {
                if ((left.kind is 'S' or 'U' || right.kind is 'S' or 'U') && !lhs.Storage.IsVString && !rhs.Storage.IsVString)
                    throw NDStringUfuncs.NoLoop(name, left, right);
                throw NDStringUfuncs.VStringNoLoop(name, [NDStringUfuncs.DispatchMeta(lhs), NDStringUfuncs.DispatchMeta(rhs)]);
            }

            DType result = CommonTemporalExtremumType(left, right);
            if (!result.isnative)
                result = result.WithByteOrder(DType.NPY_NATIVE);
            DType leftLoop = TemporalExtremumInput(left, result, name, 0);
            DType rightLoop = TemporalExtremumInput(right, result, name, 1);
            return RunTemporalBinary(lhs, rhs, op, result, leftLoop, rightLoop, output, where);
        }

        private static DType TemporalExtremumInput(DType input, DType loop, string name, int operand)
        {
            if (input == loop)
                return null;
            if (!DTypeCasting.CanCastTypeTo(input, loop, NPY_CASTING.NPY_SAME_KIND_CASTING))
                throw new UFuncInputCastingError(name, 2, "same_kind", input, loop, operand);
            // Integers already count the selected duration's units. Buffer them as
            // signed 64-bit values, which have the same payload as timedelta64.
            if (input.Meta is not DatetimeDTypeMeta)
                return input == DType.Int64 ? null : DType.Int64;
            return loop;
        }

        private readonly struct TemporalExtremum<TRule> : ITemporalBinary where TRule : struct, ISequentialNanRule<long>
        {
            public static long Combine(long left, long right) => TRule.Fold(left, right);
        }
    }
}
