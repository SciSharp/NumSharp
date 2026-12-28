using System;

namespace NumSharp.Backends.Temporal
{
    /// <summary>Proleptic Gregorian calendar conversions for NumPy's epoch and unit metadata.</summary>
    internal static class TemporalCalendar
    {
        internal const long NaT = long.MinValue;

        internal static bool IsCalendarUnit(NPY_DATETIMEUNIT unit)
            => unit is NPY_DATETIMEUNIT.NPY_FR_Y or NPY_DATETIMEUNIT.NPY_FR_M;

        internal static Int128 FloorDivide(Int128 dividend, Int128 divisor)
        {
            Int128 quotient = dividend / divisor;
            return dividend < 0 && dividend % divisor != 0 ? quotient - 1 : quotient;
        }

        internal static long FloorDivide(long dividend, long divisor)
        {
            if (divisor == 1)
                return dividend;
            long quotient = dividend / divisor;
            return dividend < 0 && dividend % divisor != 0 ? quotient - 1 : quotient;
        }

        // Gregorian 400-year eras, shifted to March so the leap day closes the year.
        internal static Int128 DaysFromDate(Int128 year, int month, int day)
        {
            year -= month <= 2 ? 1 : 0;
            Int128 era = FloorDivide(year, 400);
            int yearOfEra = (int)(year - era * 400);
            int marchMonth = month + (month > 2 ? -3 : 9);
            int dayOfYear = (153 * marchMonth + 2) / 5 + day - 1;
            int dayOfEra = yearOfEra * 365 + yearOfEra / 4 - yearOfEra / 100 + dayOfYear;
            return era * 146097 + dayOfEra - 719468;
        }

        internal static (Int128 Year, int Month, int Day) DateFromDays(Int128 days)
        {
            days += 719468;
            Int128 era = FloorDivide(days, 146097);
            int dayOfEra = (int)(days - era * 146097);
            (int yearOfEra, int month, int day) = DateInEra(dayOfEra);
            return (era * 400 + yearOfEra, month, day);
        }

        private static (int Year, int Month, int Day) DateInEra(int dayOfEra)
        {
            int yearOfEra = (dayOfEra - dayOfEra / 1460 + dayOfEra / 36524 - dayOfEra / 146096) / 365;
            int dayOfYear = dayOfEra - (365 * yearOfEra + yearOfEra / 4 - yearOfEra / 100);
            int marchMonth = (5 * dayOfYear + 2) / 153;
            int day = dayOfYear - (153 * marchMonth + 2) / 5 + 1;
            int month = marchMonth + (marchMonth < 10 ? 3 : -9);
            return (yearOfEra + (month <= 2 ? 1 : 0), month, day);
        }

        internal static Int128 UnitsPerDay(NPY_DATETIMEUNIT unit) => unit switch
        {
            NPY_DATETIMEUNIT.NPY_FR_D => 1,
            NPY_DATETIMEUNIT.NPY_FR_h => 24,
            NPY_DATETIMEUNIT.NPY_FR_m => 1440,
            NPY_DATETIMEUNIT.NPY_FR_s => 86400,
            NPY_DATETIMEUNIT.NPY_FR_ms => 86400000,
            NPY_DATETIMEUNIT.NPY_FR_us => 86400000000L,
            NPY_DATETIMEUNIT.NPY_FR_ns => 86400000000000L,
            NPY_DATETIMEUNIT.NPY_FR_ps => 86400000000000000L,
            NPY_DATETIMEUNIT.NPY_FR_fs => (Int128)86400000000000000L * 1000,
            NPY_DATETIMEUNIT.NPY_FR_as => (Int128)86400000000000000L * 1000000,
            _ => throw new ArgumentOutOfRangeException(nameof(unit)),
        };

        internal static Int128 ToDays(long ticks, NPY_DATETIMEUNIT unit)
        {
            if (unit == NPY_DATETIMEUNIT.NPY_FR_W)
                return unchecked(ticks * 7);
            if (unit == NPY_DATETIMEUNIT.NPY_FR_Y)
                return DaysFromDate(unchecked(1970 + ticks), 1, 1);
            if (unit == NPY_DATETIMEUNIT.NPY_FR_M)
            {
                long year = FloorDivide(ticks, 12);
                int month = (int)(ticks - year * 12) + 1;
                return DaysFromDate(1970 + year, month, 1);
            }
            Int128 units = UnitsPerDay(unit);
            return units <= long.MaxValue ? FloorDivide(ticks, (long)units) : ticks < 0 ? -1 : 0;
        }

        internal static long FromDays(Int128 days, NPY_DATETIMEUNIT unit)
        {
            if (unit == NPY_DATETIMEUNIT.NPY_FR_W)
                return unchecked((long)FloorDivide(days, 7));
            if (IsCalendarUnit(unit))
            {
                Int128 year;
                int month;
                if (days >= long.MinValue && days <= long.MaxValue - 719468)
                {
                    long shifted = (long)days + 719468;
                    long era = FloorDivide(shifted, 146097);
                    (int yearOfEra, month, _) = DateInEra((int)(shifted - era * 146097));
                    year = era * 400 + yearOfEra;
                }
                else
                {
                    (year, month, _) = DateFromDays(days);
                }
                return unit == NPY_DATETIMEUNIT.NPY_FR_Y
                    ? unchecked((long)(year - 1970))
                    : unchecked((long)((year - 1970) * 12 + month - 1));
            }
            return unchecked((long)(days * UnitsPerDay(unit)));
        }
    }
}
