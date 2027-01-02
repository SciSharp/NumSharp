using System;
using System.Globalization;
using System.Runtime.CompilerServices;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Temporal;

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

        private static readonly NDIterPerOpFlags[] s_businessDayTestOperands =
        [
            NDIterPerOpFlags.READONLY | NDIterPerOpFlags.ALIGNED,
            NDIterPerOpFlags.WRITEONLY | NDIterPerOpFlags.ALIGNED | NDIterPerOpFlags.ALLOCATE,
        ];

        internal static unsafe NDArray TestBusinessDays(NDArray dates, NDArray output, NDBusinessDayCalendar calendar)
        {
            if (!calendar.HasBusinessDays)
                throw new ValueError("the business day weekmask must have at least one valid business day");
            const NDIterGlobalFlags flags = NDIterGlobalFlags.EXTERNAL_LOOP | NDIterGlobalFlags.BUFFERED | NDIterGlobalFlags.ZEROSIZE_OK;
            DType day = NDBusinessDayCalendar.Day;
            NDIterRef.ThrowIfReferenceOperandUnsupported(dates.dtype, day, flags);
            if (output is not null && !output.Shape.IsWriteable)
                throw new ValueError("operand array with iterator write flag set is read-only");

            using NDArray packedDates = dates.Storage.UsesByteStrides && dates.typecode == NPTypeCode.DateTime64
                ? dates.getfield(DType.Int64.WithByteOrder(dates.dtype.byteorder)) : null;
            DType outputType = output?.dtype;
            if (outputType is { typecode: NPTypeCode.Void, itemsize: 0, RecordLayout: null, SubarrayLayout: null })
                return TestZeroWidthBusinessDays(dates, packedDates, output, day);

            using NDArray rawTicks = outputType?.typecode == NPTypeCode.TimeDelta64
                ? (output.Storage.UsesByteStrides ? output.getfield(DType.Int64.WithByteOrder(outputType.byteorder))
                    : output.view(DType.Int64.WithByteOrder(outputType.byteorder))) : null;
            NDIterRef iterator;
            try
            {
                iterator = NDIterRef.AdvancedNew(2, [packedDates ?? dates, rawTicks ?? output],
                    flags,
                    NPY_ORDER.NPY_KEEPORDER, NPY_CASTING.NPY_SAFE_CASTING, s_businessDayTestOperands,
                    opDtypes: null, opAxesNDim: -1, opAxes: null, iterShape: null, bufferSize: NDIterBufferManager.DefaultBufferSize,
                    opDescrs: [packedDates is null ? day : DType.Int64, DType.Boolean],
                    shapeValidated: false, allowPackedNumeric: true, byteStridedLoop: true);
            }
            catch (IncorrectShapeException error) when (output is not null)
            {
                throw BusinessBroadcastError(dates, output, error);
            }
            NDArray target = iterator.GetOperandArray()[1];
            try
            {
                try
                {
                    TemporalCasting.UnitConversion conversion = default;
                    if (packedDates is not null)
                    {
                        ValidateBusinessOperand(dates.dtype, day, 0, write: false);
                        if (dates.dtype.DatetimeMetadata != day.DatetimeMetadata)
                            conversion = new TemporalCasting.UnitConversion(dates.dtype, day);
                    }
                    if (conversion.IsIdentity)
                        iterator.ForEach((pointers, strides, count, _) => TestBusinessDayLoop(pointers, strides, count, calendar));
                    else
                        iterator.ForEach((pointers, strides, count, _) => TestConvertedBusinessDays(pointers, strides, count, calendar, conversion));
                }
                catch (Exception) when (iterator.MarkFailed())
                {
                    throw;
                }
                finally
                {
                    iterator.Dispose();
                }
                if (output is not null)
                    return output;
                if (dates is not NDMatrix)
                    return target.PyArray_Return();
                NDMatrix matrix = NDMatrix.From(target, dates);
                target.Dispose();
                return matrix;
            }
            catch
            {
                if (output is null)
                    target.Dispose();
                throw;
            }
        }

        private static unsafe NDArray TestZeroWidthBusinessDays(NDArray dates, NDArray packedDates, NDArray output, DType day)
        {
            Shape shape;
            try
            {
                shape = Shape.BroadcastShape(dates.Shape, output.Shape);
            }
            catch (IncorrectShapeException error)
            {
                throw BusinessBroadcastError(dates, output, error);
            }
            const NDIterGlobalFlags flags = NDIterGlobalFlags.EXTERNAL_LOOP | NDIterGlobalFlags.BUFFERED | NDIterGlobalFlags.ZEROSIZE_OK;
            NDIterRef.ThrowStridePassRefusals(2, [dates, output], s_businessDayTestOperands, flags, shape.dimensions, opAxes: null);
            ValidateBusinessOperand(dates.dtype, day, 0, write: false);
            if (dates.dtype.DatetimeMetadata == day.DatetimeMetadata)
                return output;

            // NumPy still performs the date transfer into the iterator even though each result occupies zero bytes.
            using NDIterRef iterator = NDIterRef.AdvancedNew(1, [packedDates ?? dates], flags,
                NPY_ORDER.NPY_KEEPORDER, NPY_CASTING.NPY_SAFE_CASTING, s_businessDayTestOperands,
                opDtypes: null, opAxesNDim: -1, opAxes: null, iterShape: shape.dimensions, bufferSize: NDIterBufferManager.DefaultBufferSize,
                opDescrs: [packedDates is null ? day : DType.Int64], shapeValidated: false,
                allowPackedNumeric: true, byteStridedLoop: true);
            if (packedDates is null)
                iterator.ForEach(static (_, _, _, _) => { });
            else
            {
                TemporalCasting.UnitConversion conversion = new(dates.dtype, day);
                iterator.ForEach((pointers, strides, count, _) =>
                {
                    byte* source = (byte*)pointers[0];
                    for (long i = 0; i < count; i++, source += strides[0])
                        conversion.Convert(Unsafe.ReadUnaligned<long>(source));
                });
            }
            return output;
        }

        private static ValueError BusinessBroadcastError(NDArray dates, NDArray output, IncorrectShapeException error)
            => new($"operands could not be broadcast together with shapes {dates.Shape.ToPythonTuple()} {output.Shape.ToPythonTuple()} ", error);

        private static unsafe void TestBusinessDayLoop(void** pointers, long* strides, long count, NDBusinessDayCalendar calendar)
        {
            byte* dates = (byte*)pointers[0], result = (byte*)pointers[1];
            for (long i = 0; i < count; i++)
            {
                *result = calendar.IsBusinessDay(Unsafe.ReadUnaligned<long>(dates)) ? (byte)1 : (byte)0;
                dates += strides[0];
                result += strides[1];
            }
        }

        private static unsafe void TestConvertedBusinessDays(void** pointers, long* strides, long count,
            NDBusinessDayCalendar calendar, TemporalCasting.UnitConversion conversion)
        {
            byte* dates = (byte*)pointers[0], result = (byte*)pointers[1];
            for (long i = 0; i < count; i++)
            {
                *result = calendar.IsBusinessDay(conversion.Convert(Unsafe.ReadUnaligned<long>(dates))) ? (byte)1 : (byte)0;
                dates += strides[0];
                result += strides[1];
            }
        }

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
