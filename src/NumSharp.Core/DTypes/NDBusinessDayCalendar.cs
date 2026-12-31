using System;
using System.Numerics;
using System.Reflection;
using System.Text;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Strings;
using NumSharp.Backends.Temporal;

namespace NumSharp
{
    /// <summary>A week mask and a sorted, normalized set of holidays for NumPy's business-day operations.</summary>
    public sealed class NDBusinessDayCalendar
    {
        internal static readonly DType Day = DTypeRegistry.DateTime64.Descr(NPY_DATETIMEUNIT.NPY_FR_D);
        internal static readonly NDBusinessDayCalendar Default = new(0b00011111, Array.Empty<long>());

        private readonly byte _week;
        private readonly long[] _holidays;
        private readonly int _daysPerWeek;
        internal bool HasBusinessDays => _daysPerWeek != 0;

        private NDBusinessDayCalendar(byte week, long[] holidays)
        {
            _week = week;
            _holidays = holidays;
            _daysPerWeek = BitOperations.PopCount((uint)week);
        }

        /// <summary>The seven weekdays from Monday to Sunday as a new Boolean array.</summary>
        public NDArray weekmask
        {
            get
            {
                bool[] mask = new bool[7];
                for (int i = 0; i < mask.Length; i++)
                    mask[i] = IsWeekday(i);
                return np.array(mask);
            }
        }

        /// <summary>The normalized holidays as a new datetime64[D] array.</summary>
        public NDArray holidays => np.array(_holidays, Day);

        internal static NDBusinessDayCalendar Create(object weekmask, object holidays, bool allowEmptyWeek = false)
        {
            if (weekmask is null && holidays is null)
                return Default;
            byte week = ParseWeek(weekmask);
            long[] normalized = Normalize(week, holidays);
            if (week == 0 && !allowEmptyWeek)
                throw new ValueError("Cannot construct a numpy.busdaycal with a weekmask of all zeros");
            return new NDBusinessDayCalendar(week, normalized);
        }

        internal static NDBusinessDayCalendar ForMembership(object weekmask, object holidays, object calendar)
        {
            bool hasWeekmask = weekmask is not Missing;
            bool hasHolidays = holidays is not Missing;
            if (!hasWeekmask && !hasHolidays && calendar is Missing)
                return Default;

            // NumPy converts weekmask and holidays in argument order before checking the calendar type or conflicts.
            if (weekmask is null)
                throw new ValueError("Couldn't convert object into a business day weekmask");
            byte week = ParseWeek(hasWeekmask ? weekmask : null);
            if (holidays is null)
                throw new ValueError("holidays must be a provided as a one-dimensional array");
            long[] normalized = Normalize(week, hasHolidays ? holidays : null);
            if (calendar is Missing)
                return new NDBusinessDayCalendar(week, normalized);
            if (calendar is not NDBusinessDayCalendar supplied)
                throw new TypeError($"is_busday() argument 4 must be numpy.busdaycalendar, not {(calendar is null ? "None" : NDPyObject.TypeName(calendar))}");
            if (hasWeekmask || hasHolidays)
                throw new ValueError("Cannot supply both the weekmask/holidays and the busdaycal parameters to is_busday()");
            return supplied;
        }

        private static byte ParseWeek(object value)
        {
            if (value is null)
                return 0b00011111;
            if (value is byte[] encoded)
                value = Encoding.UTF8.GetString(encoded);
            if (value is NDArray array)
            {
                if (array.ndim != 1 || array.size != 7)
                    throw new ValueError("A business day weekmask array must have length 7");
                if (array.typecode == NPTypeCode.Boolean)
                    return ParseWeek(array.ToArray<bool>());
                using NDArray converted = array.astype(DType.Boolean);
                return ParseWeek(converted.ToArray<bool>());
            }
            if (value is bool[] flags)
            {
                if (flags.Length != 7)
                    throw new ValueError("A business day weekmask array must have length 7");
                byte mask = 0;
                for (int i = 0; i < flags.Length; i++)
                    if (flags[i])
                        mask |= (byte)(1 << i);
                return mask;
            }
            if (value is Array sequence)
            {
                using NDArray converted = np.asarray(sequence);
                return ParseWeek(converted);
            }
            if (value is not string source)
                throw new ValueError("Couldn't convert object into a business day weekmask");

            byte result = 0;
            bool bits = source.Length == 7;
            if (bits)
            {
                for (int i = 0; i < 7; i++)
                {
                    if (source[i] == '1')
                        result |= (byte)(1 << i);
                    else if (source[i] != '0')
                    {
                        bits = false;
                        break;
                    }
                }
                if (bits)
                    return result;
            }

            result = 0;
            ReadOnlySpan<char> text = source.AsSpan().Trim();
            while (!text.IsEmpty)
            {
                if (text.Length < 3)
                    throw new ValueError($"Invalid business day weekmask string \"{source}\"");
                int weekday = text[..3] switch
                {
                    "Mon" => 0, "Tue" => 1, "Wed" => 2, "Thu" => 3,
                    "Fri" => 4, "Sat" => 5, "Sun" => 6,
                    _ => throw new ValueError($"Invalid business day weekmask string \"{source}\""),
                };
                result |= (byte)(1 << weekday);
                text = text[3..].TrimStart();
            }
            return result;
        }

        private static long[] Normalize(byte week, object holidays)
        {
            if (holidays is null)
                return Array.Empty<long>();
            using NDArray inferred = holidays is NDArray ? null : NumSharp.Backends.DefaultEngine.BusinessArray(holidays, Day);
            NDArray input = inferred ?? (NDArray)holidays;
            if (!DTypeCasting.CanCastTypeTo(input.dtype, Day, NPY_CASTING.NPY_SAFE_CASTING))
                throw new ValueError("Cannot safely convert provided holidays input into an array of dates");
            if (input.ndim != 1)
                throw new ValueError("holidays must be a provided as a one-dimensional array");
            if (input.size == 0 || week == 0)
                return Array.Empty<long>();

            NDArray converted = input.astype(Day, casting: "safe", copy: false);
            using NDArray owned = ReferenceEquals(converted, input) ? null : converted;
            using NDArray payload = converted.view(DType.Int64);
            long[] dates = payload.ToArray<long>();
            Array.Sort(dates);
            int count = 0;
            foreach (long date in dates)
            {
                if (date == TemporalCalendar.NaT || (week & (1 << Weekday(date))) == 0
                    || (count != 0 && dates[count - 1] == date))
                    continue;
                dates[count++] = date;
            }
            if (count != dates.Length)
                Array.Resize(ref dates, count);
            return dates;
        }

        internal long Count(long begin, long end)
        {
            if (begin == TemporalCalendar.NaT || end == TemporalCalendar.NaT)
                throw new ValueError("Cannot compute a business day count with a NaT (not-a-time) date");
            if (begin == end)
                return 0;
            bool reverse = begin > end;
            long start = reverse ? end : begin;
            long stop = reverse ? begin : end;
            ulong span = unchecked((ulong)stop - (ulong)start);
            long count = unchecked((long)(span / 7 * (uint)_daysPerWeek));
            if (_holidays.Length != 0)
            {
                int first = FindHolidayBound(start, after: reverse);
                count -= FindHolidayBound(stop, after: reverse, first) - first;
            }
            int remaining = (int)(span % 7);
            if (remaining != 0)
            {
                int day = Weekday(start);
                if (reverse && ++day == 7)
                    day = 0;
                uint window = (uint)(_week | (_week << 7)) >> day;
                count += BitOperations.PopCount(window & ((1u << remaining) - 1));
            }
            return reverse ? unchecked(-count) : count;
        }

        internal long Offset(long date, long offset, BusinessDayRoll roll)
        {
            date = Roll(date, roll, out int day);
            if (date == TemporalCalendar.NaT || offset == 0)
                return date;

            int direction = offset > 0 ? 1 : -1;
            long shifted = unchecked(date + (offset / _daysPerWeek) * 7);
            long remaining = offset % _daysPerWeek;
            if (_holidays.Length == 0)
                return AdvanceWithoutHolidays(shifted, day, remaining, direction);

            int nextHoliday;
            if (direction > 0)
            {
                int first = FindHolidayBound(date, after: false);
                nextHoliday = FindHolidayBound(shifted, after: true, first);
                remaining += nextHoliday - first;
            }
            else
            {
                int end = FindHolidayBound(date, after: true);
                int first = FindHolidayBound(shifted, after: false, limit: end);
                remaining -= end - first;
                nextHoliday = first - 1;
            }
            while (remaining != 0)
            {
                shifted = unchecked(shifted + direction);
                day = StepWeekday(day, direction);
                if ((uint)nextHoliday < (uint)_holidays.Length && _holidays[nextHoliday] == shifted)
                    nextHoliday += direction;
                else if (IsWeekday(day))
                    remaining -= direction;
            }
            return shifted;
        }

        private long AdvanceWithoutHolidays(long date, int day, long remaining, int direction)
        {
            while (remaining != 0)
            {
                date = unchecked(date + direction);
                day = StepWeekday(day, direction);
                if (IsWeekday(day))
                    remaining -= direction;
            }
            return date;
        }

        private long Roll(long date, BusinessDayRoll roll, out int day)
        {
            day = Weekday(date);
            if (date == TemporalCalendar.NaT)
            {
                if (roll == BusinessDayRoll.Raise)
                    throw new ValueError("NaT input in busday_offset");
                return date;
            }
            if (IsWeekday(day) && !IsHoliday(date))
                return date;
            if (roll == BusinessDayRoll.Raise)
                throw new ValueError("Non-business day date in busday_offset");
            if (roll == BusinessDayRoll.NaT)
                return TemporalCalendar.NaT;

            int direction = roll is BusinessDayRoll.Following or BusinessDayRoll.ModifiedFollowing ? 1 : -1;
            int rolledDay = day;
            long rolled = NearestBusinessDay(date, direction, ref rolledDay);
            if (roll is BusinessDayRoll.ModifiedFollowing or BusinessDayRoll.ModifiedPreceding)
            {
                (Int128 originalYear, int originalMonth, _) = TemporalCalendar.DateFromDays(date);
                (Int128 rolledYear, int rolledMonth, _) = TemporalCalendar.DateFromDays(rolled);
                if (originalYear != rolledYear || originalMonth != rolledMonth)
                    return NearestBusinessDay(date, -direction, ref day);
            }
            day = rolledDay;
            return rolled;
        }

        private long NearestBusinessDay(long date, int direction, ref int day)
        {
            do
            {
                date = unchecked(date + direction);
                day = StepWeekday(day, direction);
            } while (!IsWeekday(day) || IsHoliday(date));
            return date;
        }

        internal bool IsBusinessDay(long date) => date != TemporalCalendar.NaT && IsWeekday(Weekday(date)) && !IsHoliday(date);

        private bool IsWeekday(int day) => (_week & (1 << day)) != 0;

        private bool IsHoliday(long date)
        {
            int index = FindHolidayBound(date, after: false);
            return index < _holidays.Length && _holidays[index] == date;
        }

        private int FindHolidayBound(long date, bool after, int lo = 0, int? limit = null)
        {
            int hi = limit ?? _holidays.Length;
            while (lo < hi)
            {
                int mid = lo + (hi - lo) / 2;
                long holiday = _holidays[mid];
                if (holiday < date || (after && holiday == date))
                    lo = mid + 1;
                else
                    hi = mid;
            }
            return lo;
        }

        private static int StepWeekday(int day, int direction)
        {
            day += direction;
            return day == 7 ? 0 : day == -1 ? 6 : day;
        }

        private static int Weekday(long date)
        {
            int weekday = (int)(unchecked(date - 4) % 7);
            return weekday < 0 ? weekday + 7 : weekday;
        }
    }

    internal enum BusinessDayRoll
    {
        Raise,
        NaT,
        Following,
        Preceding,
        ModifiedFollowing,
        ModifiedPreceding,
    }
}
