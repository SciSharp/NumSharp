using System;
using System.Runtime.CompilerServices;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Strings;

namespace NumSharp.Backends.Temporal
{
    internal static class TemporalCasting
    {
        internal static NDArray AsType(NDArray source, DType requested, char order, string casting, bool copy)
        {
            OrderResolver.Resolve(order, source.Shape);
            NPY_CASTING rule = DTypeCasting.ParseCastingSameValue(casting, out bool sameValue);
            DType from = source.dtype;
            DType to = requested;
            if (requested.Meta is DatetimeDTypeMeta requestedTime
                && requested.DatetimeMetadata.Value.IsGeneric && from.DatetimeMetadata is { IsGeneric: false } units)
            {
                to = requestedTime.Descr(units);
            }

            NPY_CASTING? safety = DTypeCasting.GetCastInfo(from, to, null, out long viewOffset);
            if (safety == NPY_CASTING.NPY_NO_CASTING && viewOffset == 0)
            {
                if (!copy && NDStringCasting.OrderSatisfied(order, source.Shape))
                    return source;
                return NDIter.CopyAs(to, source, order);
            }
            if (sameValue)
                throw new InvalidCastException(
                    $"Cannot cast {(source.ndim == 0 ? "scalar" : "array data")} from {from.ToString(true)} to {to.ToString(true)} " +
                    $"according to the rule '{DTypeCasting.SameValueName}'");
            if (!DTypeCasting.CanCastTypeTo(from, to, rule))
                throw DTypeCasting.InvalidCastError(from, to, rule, source.ndim == 0);

            if (from.typecode == NPTypeCode.String || to.typecode == NPTypeCode.String)
                throw new NotSupportedException("Text conversion for datetime64 and timedelta64 requires calendar parsing.");

            if (to.Meta is not DatetimeDTypeMeta)
            {
                using NDArray counts = source.view(DType.Int64);
                return NDIter.CopyAs(to, counts, order);
            }
            if (from.Meta is not DatetimeDTypeMeta)
                return CopyCounts(source, to, order, useRawView: false);
            if (from.Meta != to.Meta)
                return CopyCounts(source, to, order, useRawView: true);
            return ConvertUnits(source, to, order);
        }

        private static NDArray CopyCounts(NDArray source, DType destination, char order, bool useRawView)
        {
            NDArray result = NDArray.ForOverwrite(destination, NDIter.CopyAsShape(source.Shape, order));
            result.TensorEngine = source.TensorEngine;
            try
            {
                using NDArray output = result.view(DType.Int64);
                using NDArray ticks = useRawView ? source.view(DType.Int64) : null;
                NDIter.Copy(output, ticks ?? source);
                return result;
            }
            catch
            {
                result.Dispose();
                throw;
            }
        }

        private struct UnitConversion
        {
            public DatetimeMetaData Source;
            public DatetimeMetaData Target;
            public long Numerator;
            public long Denominator;
            public long PositiveLimit;
            public long NegativeLimit;
        }

        private static unsafe NDArray ConvertUnits(NDArray source, DType destination, char order)
        {
            NDArray result = NDArray.ForOverwrite(destination, NDIter.CopyAsShape(source.Shape, order));
            result.TensorEngine = source.TensorEngine;
            try
            {
                CopyUnits(result.Storage, source.Storage, null);
                return result;
            }
            catch
            {
                result.Dispose();
                throw;
            }
        }

        internal static unsafe void CopyUnits(UnmanagedStorage destination, UnmanagedStorage source, UnmanagedStorage mask)
        {
            NumSharpException.ThrowIfNotWriteable(destination.Shape);
            Shape.AssignmentBroadcastStrides(destination.Shape.dimensions, source.Shape.dimensions, source.Shape.strides,
                "input array", stripLeadingUnitAxes: true);
            if (mask is not null)
                Shape.AssignmentBroadcastStrides(destination.Shape.dimensions, mask.Shape.dimensions, mask.Shape.strides,
                    "where mask", stripLeadingUnitAxes: false);

            DatetimeMetaData from = source.Descr.DatetimeMetadata.Value;
            DatetimeMetaData to = destination.Descr.DatetimeMetadata.Value;
            (long numerator, long denominator) = DatetimeMetaData.ConversionFactor(from, to);
            if (numerator <= 0 || denominator <= 0)
                throw new OverflowError("Overflow when converting between datetime64 units");

            bool calendar = destination.Descr.kind == 'M'
                && (TemporalCalendar.IsCalendarUnit(from.@base) || TemporalCalendar.IsCalendarUnit(to.@base));
            UnitConversion conversion = new()
            {
                Source = from,
                Target = to,
                Numerator = numerator,
                Denominator = denominator,
                PositiveLimit = long.MaxValue / numerator,
                NegativeLimit = -(long.MaxValue - denominator + 1) / numerator,
            };
            NDInnerLoopFunc kernel = calendar ? CalendarLoop : LinearLoop;
            using NDArray temporary = NDMemOverlap.StoragesMayShareMemory(source, destination) ? new NDArray(source.Clone()) : null;
            UnmanagedStorage.RawArrayAssignArray(destination, temporary?.Storage ?? source, mask, kernel, &conversion);
        }

        private static unsafe void LinearLoop(void** pointers, long* strides, long count, void* context)
        {
            UnitConversion* state = (UnitConversion*)context;
            byte* source = (byte*)pointers[0], target = (byte*)pointers[1];
            for (long i = 0; i < count; i++)
            {
                long ticks = Unsafe.ReadUnaligned<long>(source);
                if (ticks != TemporalCalendar.NaT)
                {
                    if (ticks < state->NegativeLimit || ticks > state->PositiveLimit)
                        throw new OverflowError("Overflow when converting between datetime64 units");
                    ticks = (ticks * state->Numerator - (ticks < 0 ? state->Denominator - 1 : 0)) / state->Denominator;
                }
                Unsafe.WriteUnaligned(target, ticks);
                source += strides[0];
                target += strides[1];
            }
        }

        private static unsafe void CalendarLoop(void** pointers, long* strides, long count, void* context)
        {
            UnitConversion* state = (UnitConversion*)context;
            DatetimeMetaData from = state->Source, to = state->Target;
            long limit = long.MaxValue / from.num;
            byte* source = (byte*)pointers[0], target = (byte*)pointers[1];
            for (long i = 0; i < count; i++)
            {
                long ticks = Unsafe.ReadUnaligned<long>(source);
                if (ticks != TemporalCalendar.NaT)
                {
                    if (from.IsGeneric)
                        throw new ValueError("Cannot convert a NumPy datetime value other than NaT with generic units");
                    if (ticks < -limit || ticks > limit)
                        throw new OverflowError("Overflow when converting between datetime64 units");
                    Int128 days = TemporalCalendar.ToDays(ticks * from.num, from.@base);
                    ticks = TemporalCalendar.FloorDivide(TemporalCalendar.FromDays(days, to.@base), to.num);
                }
                Unsafe.WriteUnaligned(target, ticks);
                source += strides[0];
                target += strides[1];
            }
        }
    }
}
