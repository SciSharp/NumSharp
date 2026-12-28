using System;
using System.Collections;
using NumSharp.Backends;
using NumSharp.Backends.Iteration;

namespace NumSharp
{
    public static partial class np
    {
        /// <summary>Normalize weekdays and holidays for reuse in business-day operations.</summary>
        public static NDBusinessDayCalendar busdaycalendar(object weekmask = null, object holidays = null)
            => NDBusinessDayCalendar.Create(weekmask, holidays);

        /// <summary>Count valid business days from the start date up to the end date, excluding the end date.</summary>
        public static NDArray busday_count(object begindates, object enddates, object weekmask = null,
            object holidays = null, NDBusinessDayCalendar busdaycal = null, NDArray @out = null)
        {
            NDBusinessDayCalendar calendar = ResolveBusinessCalendar(weekmask, holidays, busdaycal, "busday_count");
            DType generic = DTypeRegistry.DateTime64.singleton;
            using NDArray starts = begindates is NDArray ? null : BusinessArray(begindates, generic);
            using NDArray ends = enddates is NDArray ? null : BusinessArray(enddates, generic);
            return DefaultEngine.ExecuteBusinessDays(starts ?? (NDArray)begindates, ends ?? (NDArray)enddates,
                @out, calendar, null);
        }

        /// <summary>Roll dates onto valid days and then apply an offset in business days.</summary>
        public static NDArray busday_offset(object dates, object offsets, string roll = "raise", object weekmask = null,
            object holidays = null, NDBusinessDayCalendar busdaycal = null, NDArray @out = null)
        {
            BusinessDayRoll rule = roll switch
            {
                "raise" => BusinessDayRoll.Raise,
                "nat" => BusinessDayRoll.NaT,
                "forward" or "following" => BusinessDayRoll.Following,
                "backward" or "preceding" => BusinessDayRoll.Preceding,
                "modifiedfollowing" => BusinessDayRoll.ModifiedFollowing,
                "modifiedpreceding" => BusinessDayRoll.ModifiedPreceding,
                null => throw new TypeError("bad argument type for built-in operation"),
                _ => throw new ValueError($"Invalid business day roll parameter \"{roll}\""),
            };
            NDBusinessDayCalendar calendar = ResolveBusinessCalendar(weekmask, holidays, busdaycal, "busday_offset");
            using NDArray datesArray = dates is NDArray ? null : BusinessArray(dates, DTypeRegistry.DateTime64.singleton);
            using NDArray offsetsArray = offsets is NDArray ? null : BusinessArray(offsets, DType.Int64);
            NDArray shifts = offsetsArray ?? (NDArray)offsets;
            if (!DTypeCasting.CanCastTypeTo(shifts.dtype, DType.Int64, NPY_CASTING.NPY_SAFE_CASTING))
                throw new TypeError(DTypeCasting.InvalidCastError(shifts.dtype, DType.Int64,
                    NPY_CASTING.NPY_SAFE_CASTING, shifts.ndim == 0).Message);
            return DefaultEngine.ExecuteBusinessDays(datesArray ?? (NDArray)dates, shifts, @out, calendar, rule);
        }

        private static NDBusinessDayCalendar ResolveBusinessCalendar(object weekmask, object holidays,
            NDBusinessDayCalendar calendar, string name)
        {
            if (calendar is null)
                return NDBusinessDayCalendar.Create(weekmask, holidays, allowEmptyWeek: true);
            if (weekmask is not null || holidays is not null)
                throw new ValueError($"Cannot supply both the weekmask/holidays and the busdaycal parameters to {name}()");
            return calendar;
        }

        internal static NDArray BusinessArray(object value, DType dtype) => value switch
        {
            string or byte[] => UnmanagedStorage.FromAnyScalar(value, dtype),
            Array array when dtype.typecode == NPTypeCode.Int64 && array.GetType() == typeof(long[]) => np.array((long[])array),
            Array array when dtype.typecode == NPTypeCode.Int64 && array.GetType() == typeof(int[]) => np.array((int[])array, dtype),
            Array array => UnmanagedStorage.FromManagedText(array, dtype, ndmin: 0, 'C'),
            IEnumerable sequence => UnmanagedStorage.FromManagedText(UnmanagedStorage.SequenceItems(sequence), dtype, ndmin: 0, 'C'),
            _ => UnmanagedStorage.FromAnyScalar(value, dtype),
        };
    }
}
