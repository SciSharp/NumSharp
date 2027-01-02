using System;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Kernels;
using NumSharp.Backends.Strings;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        private const string DurationTimesIntegerOverflow = "Overflow in timedelta64 * int64 multiplication";
        private const string IntegerTimesDurationOverflow = "Overflow in int64 * timedelta64 multiplication";

        // If an overflow stops a run, the buffer still flushes. Prime it from the destination to avoid writing
        // uninitialized cells. Untouched slots in a cast out can round-trip through the accumulator's unit on error.
        private static readonly NDIterPerOpFlags[] s_temporalMultiplyBufferedOutFlags =
        [
            NDIterPerOpFlags.READONLY | NDIterPerOpFlags.OVERLAP_ASSUME_ELEMENTWISE_PER_OP,
            NDIterPerOpFlags.READONLY | NDIterPerOpFlags.OVERLAP_ASSUME_ELEMENTWISE_PER_OP,
            NDIterPerOpFlags.READWRITE | NDIterPerOpFlags.NO_BROADCAST | NDIterPerOpFlags.OVERLAP_ASSUME_ELEMENTWISE_PER_OP,
        ];

        private unsafe NDArray ExecuteTemporalMultiply(NDArray lhs, NDArray rhs, DType dtype, NDArray output, NDArray where)
        {
            if (dtype is not null)
                ThrowIfNotGeneralDType(dtype);
            NDStringUfuncs.ThrowIfOutWhereInvalid(output, where);
            DType left = lhs.dtype, right = rhs.dtype;
            BinaryUfuncLoop loop = ResolveTemporalUfuncDTypes("multiply", left, right, left.Meta, right.Meta,
                default, comparison: false, left.Meta);
            DType result = NativeReductionDescriptor(loop.Output);
            bool durationFirst = left.kind == 'm';
            DType factor = durationFirst ? loop.Right : loop.Left;
            DType leftType = durationFirst ? result : factor;
            DType rightType = durationFirst ? factor : result;
            NDInnerLoopFunc kernel = (durationFirst, factor.typecode) switch
            {
                (true, NPTypeCode.Int64) => TemporalMultiplyIntegerLoop<DurationTimesInteger>,
                (false, NPTypeCode.Int64) => TemporalMultiplyIntegerLoop<IntegerTimesDuration>,
                (true, _) => TemporalBinaryLoop<DurationTimesDouble>,
                (false, _) => TemporalBinaryLoop<DoubleTimesDuration>,
            };
            return RunTemporalBinary(lhs, rhs, BinaryOp.Multiply, result, left == leftType ? null : leftType,
                right == rightType ? null : rightType, output, where, kernel);
        }

        private static unsafe void TemporalMultiplyIntegerLoop<TOp>(void** pointers, long* strides, long count, void* auxiliary)
            where TOp : struct, ITemporalBinary
        {
            try
            {
                TemporalBinaryLoop<TOp>(pointers, strides, count, null);
            }
            catch (OverflowError)
            {
                // NumPy returns from the overflowing run but still calls the kernel for later runs in this iterator.
                *(bool*)auxiliary = true;
            }
        }

        private static long MultiplyDurationInteger(long duration, long factor, string overflow)
        {
            if (duration == long.MinValue)
                return long.MinValue;
            long high = Math.BigMul(duration, factor, out long low);
            if (high != (low >> 63) || low == long.MinValue)
                throw new OverflowError(overflow);
            return low;
        }

        private static long MultiplyDurationDouble(long duration, long factor)
        {
            if (duration == long.MinValue)
                return long.MinValue;
            double product = duration * BitConverter.Int64BitsToDouble(factor);
            const double limit = 9223372036854775808d;
            return product >= -limit && product < limit ? (long)product : long.MinValue;
        }

        private readonly struct DurationTimesInteger : ITemporalBinary
        {
            public static long Combine(long duration, long factor)
                => MultiplyDurationInteger(duration, factor, DurationTimesIntegerOverflow);
        }

        private readonly struct IntegerTimesDuration : ITemporalBinary
        {
            public static long Combine(long factor, long duration)
                => MultiplyDurationInteger(duration, factor, IntegerTimesDurationOverflow);
        }

        private readonly struct DurationTimesDouble : ITemporalBinary
        {
            public static long Combine(long duration, long factor) => MultiplyDurationDouble(duration, factor);
        }

        private readonly struct DoubleTimesDuration : ITemporalBinary
        {
            public static long Combine(long factor, long duration) => MultiplyDurationDouble(duration, factor);
        }
    }
}
