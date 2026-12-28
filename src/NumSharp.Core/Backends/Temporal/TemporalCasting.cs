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

        internal readonly struct UnitConversion
        {
            private readonly DatetimeMetaData _from;
            private readonly DatetimeMetaData _to;
            private readonly long _numerator;
            private readonly long _denominator;
            private readonly long _positiveLimit;
            private readonly long _negativeLimit;
            private readonly long _calendarLimit;

            internal UnitConversion(DType from, DType to)
            {
                _from = from.DatetimeMetadata.Value;
                _to = to.DatetimeMetadata.Value;
                (_numerator, _denominator) = DatetimeMetaData.ConversionFactor(_from, _to);
                if (_numerator <= 0 || _denominator <= 0 || _from.num <= 0 || _to.num <= 0)
                    throw Overflow();
                _positiveLimit = long.MaxValue / _numerator;
                _negativeLimit = -(long.MaxValue - _denominator + 1) / _numerator;
                IsCalendar = to.kind == 'M'
                    && (TemporalCalendar.IsCalendarUnit(_from.@base) || TemporalCalendar.IsCalendarUnit(_to.@base));
                _calendarLimit = IsCalendar ? long.MaxValue / _from.num : 0;
            }

            internal bool IsCalendar { get; }
            internal bool IsIdentity => _denominator == 0;

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            internal long Convert(long ticks)
            {
                if (_denominator == 0)
                    return ticks; // Identity when no units change.
                return IsCalendar ? Calendar(ticks) : Linear(ticks);
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            internal long Linear(long ticks)
            {
                if (ticks == TemporalCalendar.NaT)
                    return ticks;
                if (ticks < _negativeLimit || ticks > _positiveLimit)
                    throw Overflow();
                return (ticks * _numerator - (ticks < 0 ? _denominator - 1 : 0)) / _denominator;
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            internal long Calendar(long ticks)
            {
                if (ticks == TemporalCalendar.NaT)
                    return ticks;
                if (_from.IsGeneric)
                    throw new ValueError("Cannot convert a NumPy datetime value other than NaT with generic units");
                if (ticks < -_calendarLimit || ticks > _calendarLimit)
                    throw Overflow();
                Int128 days = TemporalCalendar.ToDays(ticks * _from.num, _from.@base);
                return TemporalCalendar.FloorDivide(TemporalCalendar.FromDays(days, _to.@base), _to.num);
            }

            private static OverflowError Overflow() => new("Overflow when converting between datetime64 units");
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

            UnitConversion conversion = new(source.Descr, destination.Descr);
            NDInnerLoopFunc kernel = conversion.IsCalendar ? CalendarLoop : LinearLoop;
            using NDArray temporary = NDMemOverlap.StoragesMayShareMemory(source, destination) ? new NDArray(source.Clone()) : null;
            UnmanagedStorage.RawArrayAssignArray(destination, temporary?.Storage ?? source, mask, kernel, &conversion);
        }

        private static unsafe void LinearLoop(void** pointers, long* strides, long count, void* context)
        {
            UnitConversion* state = (UnitConversion*)context;
            byte* source = (byte*)pointers[0], target = (byte*)pointers[1];
            for (long i = 0; i < count; i++)
            {
                Unsafe.WriteUnaligned(target, state->Linear(Unsafe.ReadUnaligned<long>(source)));
                source += strides[0];
                target += strides[1];
            }
        }

        private static unsafe void CalendarLoop(void** pointers, long* strides, long count, void* context)
        {
            UnitConversion* state = (UnitConversion*)context;
            byte* source = (byte*)pointers[0], target = (byte*)pointers[1];
            for (long i = 0; i < count; i++)
            {
                Unsafe.WriteUnaligned(target, state->Calendar(Unsafe.ReadUnaligned<long>(source)));
                source += strides[0];
                target += strides[1];
            }
        }
    }
}
