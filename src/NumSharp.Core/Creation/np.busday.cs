using System.Reflection;
using System.Runtime.InteropServices;
using NumSharp.Backends;
using NumSharp.Backends.Iteration;

namespace NumSharp
{
    public static partial class np
    {
        /// <summary>Normalize weekdays and holidays for reuse in business-day operations.</summary>
        public static NDBusinessDayCalendar busdaycalendar(object weekmask = null, object holidays = null)
            => NDBusinessDayCalendar.Create(weekmask, holidays);

        /// <summary>Tests whether each date belongs to a business day in the selected calendar.</summary>
        public static NDArray is_busday(object dates, [Optional] object weekmask, [Optional] object holidays,
            [Optional] object busdaycal, [Optional] object @out)
        {
            NDBusinessDayCalendar calendar = NDBusinessDayCalendar.ForMembership(weekmask, holidays, busdaycal);
            DType day = NDBusinessDayCalendar.Day;
            using NDArray converted = dates switch
            {
                NDArray { IsNumPyScalar: true } scalar when !scalar.dtype.Equals(day) => scalar.astype(day),
                NDArray => null,
                _ => DefaultEngine.BusinessArray(dates, day),
            };
            if (@out is not (Missing or NDArray))
                throw new ValueError("busday_offset: must provide a NumPy array for 'out'");
            return DefaultEngine.TestBusinessDays(converted ?? (NDArray)dates, @out as NDArray, calendar);
        }

        /// <summary>Count valid business days from the start date up to the end date, excluding the end date.</summary>
        public static NDArray busday_count(object begindates, object enddates, object weekmask = null,
            object holidays = null, NDBusinessDayCalendar busdaycal = null, NDArray @out = null)
        {
            NDBusinessDayCalendar calendar = ResolveBusinessCalendar(weekmask, holidays, busdaycal, "busday_count");
            DType generic = DTypeRegistry.DateTime64.singleton;
            using NDArray starts = begindates is NDArray ? null : DefaultEngine.BusinessArray(begindates, generic);
            using NDArray ends = enddates is NDArray ? null : DefaultEngine.BusinessArray(enddates, generic);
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
            using NDArray datesArray = dates is NDArray ? null : DefaultEngine.BusinessArray(dates, DTypeRegistry.DateTime64.singleton);
            using NDArray offsetsArray = offsets is NDArray ? null : DefaultEngine.BusinessArray(offsets, DType.Int64);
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
    }
}
