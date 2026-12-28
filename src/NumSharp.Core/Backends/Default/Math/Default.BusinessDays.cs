using System.Globalization;
using System.Runtime.CompilerServices;
using NumSharp.Backends.Iteration;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        private static readonly NDIterPerOpFlags[] s_businessDayOperands =
        {
            NDIterPerOpFlags.READONLY | NDIterPerOpFlags.ALIGNED,
            NDIterPerOpFlags.READONLY | NDIterPerOpFlags.ALIGNED,
            NDIterPerOpFlags.WRITEONLY | NDIterPerOpFlags.ALIGNED | NDIterPerOpFlags.ALLOCATE,
        };

        internal static unsafe NDArray ExecuteBusinessDays(NDArray left, NDArray right, NDArray output,
            NDBusinessDayCalendar calendar, BusinessDayRoll? roll)
        {
            if (!calendar.HasBusinessDays)
                throw new ValueError("the business day weekmask must have at least one valid business day");
            DType day = NDBusinessDayCalendar.Day;
            DType rhsType = roll.HasValue ? DType.Int64 : day;
            DType resultType = roll.HasValue ? day : DType.Int64;
            ValidateBusinessOperand(left.dtype, day, 0, write: false);
            ValidateBusinessOperand(right.dtype, rhsType, 1, write: false);
            if (output is not null)
            {
                if (!output.Shape.IsWriteable)
                    throw new ValueError("operand array with iterator write flag set is read-only");
                ValidateBusinessOperand(output.dtype, resultType, 2, write: true);
            }

            // The int64-to-timedelta loop stores the count in the target unit directly, with the output's byte order.
            using NDArray outputStorage = !roll.HasValue && output?.typecode == NPTypeCode.TimeDelta64
                ? output.view(DType.Int64.WithByteOrder(output.dtype.byteorder)) : null;
            NDArray[] operands = [left, right, outputStorage ?? output];
            NDIterRef iterator = NDIterRef.AdvancedNew(3, operands,
                NDIterGlobalFlags.EXTERNAL_LOOP | NDIterGlobalFlags.BUFFERED | NDIterGlobalFlags.ZEROSIZE_OK,
                NPY_ORDER.NPY_KEEPORDER, NPY_CASTING.NPY_SAFE_CASTING, s_businessDayOperands,
                opDescrs: [day, rhsType, resultType]);
            NDArray target = iterator.GetOperandArray()[2];
            try
            {
                try
                {
                    if (roll is BusinessDayRoll rule)
                        iterator.ForEach((p, s, count, _) => BusinessDayLoop(p, s, count, calendar, rule));
                    else
                        iterator.ForEach((p, s, count, _) => BusinessDayLoop(p, s, count, calendar, null));
                }
                finally
                {
                    iterator.Dispose();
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

        private static void ValidateBusinessOperand(DType actual, DType expected, int operand, bool write)
        {
            if (DTypeCasting.CanCastTypeTo(write ? expected : actual, write ? actual : expected, NPY_CASTING.NPY_SAFE_CASTING))
                return;
            string message = write
                ? string.Create(CultureInfo.InvariantCulture, $"Iterator requested dtype could not be cast from {expected.ToString(true)} to {actual.ToString(true)}, the operand {operand} dtype, according to the rule 'safe'")
                : string.Create(CultureInfo.InvariantCulture, $"Iterator operand {operand} dtype could not be cast from {actual.ToString(true)} to {expected.ToString(true)} according to the rule 'safe'");
            throw new TypeError(message);
        }

        private static unsafe void BusinessDayLoop(void** pointers, long* strides, long count,
            NDBusinessDayCalendar calendar, BusinessDayRoll? roll)
        {
            byte* left = (byte*)pointers[0], right = (byte*)pointers[1], output = (byte*)pointers[2];
            for (long i = 0; i < count; i++)
            {
                long a = Unsafe.ReadUnaligned<long>(left), b = Unsafe.ReadUnaligned<long>(right);
                long result = roll.HasValue ? calendar.Offset(a, b, roll.Value) : calendar.Count(a, b);
                Unsafe.WriteUnaligned(output, result);
                left += strides[0];
                right += strides[1];
                output += strides[2];
            }
        }
    }
}
