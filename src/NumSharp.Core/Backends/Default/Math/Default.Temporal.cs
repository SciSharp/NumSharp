using System;
using System.Runtime.CompilerServices;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Kernels;
using NumSharp.Backends.Strings;
using NumSharp.Backends.Temporal;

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
            BinaryUfuncLoop loop = ResolveTemporalAddSubtractDTypes(left, right, op);
            DType result = loop.Output;
            DatetimeMetaData units = result.DatetimeMetadata.Value;
            DType leftLoop = ResolveTemporalInput(left, units, name, 0);
            DType rightLoop = ResolveTemporalInput(right, units, name, 1);
            return RunTemporalBinary(lhs, rhs, op, result, leftLoop, rightLoop, output, where);
        }

        private unsafe NDArray RunTemporalBinary(NDArray lhs, NDArray rhs, BinaryOp op,
            DType result, DType leftLoop, DType rightLoop, NDArray output, NDArray where, NDInnerLoopFunc resolvedKernel = null)
        {
            string name = UfuncName(op);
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
                    DType outLoop = output is null || output.dtype == result ? null : result;
                    bool buffered = leftLoop is not null || rightLoop is not null || outLoop is not null;
                    NDIterGlobalFlags flags = NDIterGlobalFlags.EXTERNAL_LOOP | NDIterGlobalFlags.COPY_IF_OVERLAP;
                    DType[] descriptors = null;
                    if (buffered)
                    {
                        flags |= NDIterGlobalFlags.BUFFERED | NDIterGlobalFlags.DELAY_BUFALLOC | NDIterGlobalFlags.GROWINNER;
                        descriptors = where is null ? new[] { leftLoop, rightLoop, outLoop }
                            : new[] { leftLoop, rightLoop, outLoop, null };
                    }
                    NDIterPerOpFlags[] operandFlags = where is not null ? s_ufuncBinaryOutMaskedFlags
                        : op == BinaryOp.Multiply && outLoop is not null ? s_temporalMultiplyBufferedOutFlags : s_ufuncBinaryOutFlags;
                    using NDIterRef iterator = NDIterRef.AdvancedNew(where is null ? 3 : 4,
                        where is null ? new[] { lhs, rhs, target } : new[] { lhs, rhs, target, where },
                        flags, NPY_ORDER.NPY_KEEPORDER,
                        buffered ? NPY_CASTING.NPY_UNSAFE_CASTING : NPY_CASTING.NPY_NO_CASTING,
                        operandFlags, opDescrs: descriptors);
                    NDInnerLoopFunc kernel = resolvedKernel ?? op switch
                    {
                        BinaryOp.Add => TemporalBinaryLoop<TemporalAdd>,
                        BinaryOp.Subtract => TemporalBinaryLoop<TemporalSubtract>,
                        BinaryOp.Maximum => TemporalBinaryLoop<TemporalExtremum<TemporalMaxFold>>,
                        BinaryOp.Minimum => TemporalBinaryLoop<TemporalExtremum<TemporalMinFold>>,
                        BinaryOp.FMax => TemporalBinaryLoop<TemporalExtremum<TemporalFMaxFold>>,
                        BinaryOp.FMin => TemporalBinaryLoop<TemporalExtremum<TemporalFMinFold>>,
                        _ => throw new ArgumentOutOfRangeException(nameof(op))
                    };
                    bool overflow = false;
                    iterator.ForEach(kernel, &overflow);
                    if (overflow)
                    {
                        iterator.MarkFailed();
                        throw new OverflowError(lhs.dtype.kind == 'm' ? DurationTimesIntegerOverflow : IntegerTimesDurationOverflow);
                    }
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
            public static long Combine(long left, long right)
                => left == long.MinValue || right == long.MinValue ? long.MinValue : unchecked(left + right);
        }

        private readonly struct TemporalSubtract : ITemporalBinary
        {
            public static long Combine(long left, long right)
                => left == long.MinValue || right == long.MinValue ? long.MinValue : unchecked(left - right);
        }

        private static unsafe void TemporalBinaryLoop<TOp>(void** pointers, long* strides, long count, void* auxiliary)
            where TOp : struct, ITemporalBinary
        {
            byte* left = (byte*)pointers[0], right = (byte*)pointers[1], output = (byte*)pointers[2];
            for (long i = 0; i < count; i++)
            {
                long a = Unsafe.ReadUnaligned<long>(left);
                long b = Unsafe.ReadUnaligned<long>(right);
                Unsafe.WriteUnaligned(output, TOp.Combine(a, b));
                left += strides[0];
                right += strides[1];
                output += strides[2];
            }
        }

        private static BinaryUfuncLoop ResolveTemporalUfuncDTypes(string name, DType left, DType right,
            DTypeMeta a, DTypeMeta b, BinaryUfuncSignature signature, bool comparison, DTypeMeta originalFirst)
        {
            bool aTemporal = left.Meta is DatetimeDTypeMeta, bTemporal = right.Meta is DatetimeDTypeMeta;
            bool aDate = left.kind == 'M', bDate = right.kind == 'M';
            bool aInteger = left.kind is 'i' or 'u' or 'b', bInteger = right.kind is 'i' or 'u' or 'b';

            if (name is "add" or "subtract" && (aTemporal || bTemporal))
                return ResolveTemporalAddSubtractDTypes(left, right, name == "add" ? BinaryOp.Add : BinaryOp.Subtract);

            if (comparison || IsExtremumUfunc(name))
            {
                if (comparison && signature.Output is not null && signature.Output != DTypeRegistry.Bool)
                    throw NoMatchingUfuncLoop(name);
                if (comparison && (!aTemporal || !bTemporal || aDate != bDate) &&
                    signature.Left is null && signature.Right is null && signature.Output == DTypeRegistry.Bool)
                    return BinaryUfuncLoop.Uniform(DType.Boolean);
                if (comparison && aTemporal && bTemporal && aDate != bDate)
                    throw new UFuncBinaryResolutionError(name, left, right);
                if (!(aTemporal && bTemporal ||
                      aTemporal && !aDate && bInteger && right.typecode != NPTypeCode.UInt64 ||
                      bTemporal && !bDate && aInteger && left.typecode != NPTypeCode.UInt64))
                {
                    if (signature != default)
                        throw NoMatchingUfuncLoop(name);
                    throw NDStringUfuncs.VStringNoLoop(name, [originalFirst, b]);
                }

                DType dtype = CommonTemporalExtremumType(left, right);
                return new BinaryUfuncLoop(dtype, dtype, comparison ? DType.Boolean : dtype);
            }

            if (!aDate && !bDate)
            {
                if (aTemporal && bTemporal && name is "divide" or "floor_divide" or "remainder" or "divmod")
                {
                    DType dtype = DTypePromotion.PromoteTypes(left, right);
                    return name switch
                    {
                        "divide" => new BinaryUfuncLoop(dtype, dtype, DType.Double),
                        "floor_divide" => new BinaryUfuncLoop(dtype, dtype, DType.Int64),
                        "divmod" => new BinaryUfuncLoop(dtype, dtype, DType.Int64, dtype),
                        _ => BinaryUfuncLoop.Uniform(dtype)
                    };
                }
                if (name == "multiply" && aTemporal != bTemporal)
                {
                    DType number = aTemporal ? right : left;
                    DType count = TemporalFactorLoop(number, allowBool: true);
                    if (count is not null)
                        return aTemporal ? new BinaryUfuncLoop(left, count, left) : new BinaryUfuncLoop(count, right, right);
                }
                if (aTemporal && !bTemporal && name is "divide" or "floor_divide")
                {
                    DType divisor = TemporalFactorLoop(right, allowBool: false);
                    if (divisor is not null)
                        return new BinaryUfuncLoop(left, divisor, left);
                }
            }

            if (name is "multiply" or "divide" or "floor_divide" or "remainder" or "divmod")
                throw new UFuncBinaryResolutionError(name, left, right);
            if (signature != default)
                throw NoMatchingUfuncLoop(name);
            if (name is "gcd" or "lcm")
                throw NDStringUfuncs.VStringNoLoop(name, [originalFirst, b]);
            throw NDStringUfuncs.NotSupportedForInputTypes(name);
        }

        private static DType TemporalFactorLoop(DType number, bool allowBool)
            => number.kind switch
            {
                'f' => DType.Double,
                'i' or 'u' => DType.Int64,
                'b' when allowBool => DType.Int64,
                _ => null
            };

        private static DType CommonTemporalExtremumType(DType left, DType right)
        {
            if (left.Meta is not DatetimeDTypeMeta)
                return right;
            if (right.Meta is not DatetimeDTypeMeta)
                return left;
            if (left.Meta == right.Meta)
                return DTypePromotion.PromoteTypes(left, right);
            DatetimeMetaData units = DatetimeMetaData.GreatestCommonDivisor(left.DatetimeMetadata.Value, right.DatetimeMetadata.Value,
                strictWithNonlinearUnits1: false, strictWithNonlinearUnits2: false);
            return DTypeRegistry.DateTime64.Descr(units);
        }

        private static BinaryUfuncLoop ResolveTemporalAddSubtractDTypes(DType left, DType right, BinaryOp operation)
        {
            bool leftTime = left.Meta is DatetimeDTypeMeta, rightTime = right.Meta is DatetimeDTypeMeta;
            bool leftDate = left.kind == 'M', rightDate = right.kind == 'M';
            if (!leftTime && left.kind is not ('i' or 'u' or 'b') || !rightTime && right.kind is not ('i' or 'u' or 'b') ||
                operation == BinaryOp.Add && leftDate && rightDate || operation == BinaryOp.Subtract && rightDate && !leftDate)
                throw new UFuncBinaryResolutionError(UfuncName(operation), left, right);

            DatetimeMetaData units = leftTime && rightTime
                ? DatetimeMetaData.GreatestCommonDivisor(left.DatetimeMetadata.Value, right.DatetimeMetadata.Value,
                    strictWithNonlinearUnits1: !leftDate && !rightDate, strictWithNonlinearUnits2: !leftDate && !rightDate)
                : (left.DatetimeMetadata ?? right.DatetimeMetadata).Value;

            DType timeDelta = DTypeRegistry.TimeDelta64.Descr(units);
            if (!leftDate && !rightDate)
                return BinaryUfuncLoop.Uniform(timeDelta);
            DType dateTime = DTypeRegistry.DateTime64.Descr(units);
            return new BinaryUfuncLoop(leftDate ? dateTime : timeDelta, rightDate ? dateTime : timeDelta,
                leftDate != rightDate ? dateTime : timeDelta);
        }
    }
}
