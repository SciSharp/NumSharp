using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text;

namespace NumSharp.Backends.Temporal
{
    internal static class TemporalText
    {
        internal const long AttosecondsPerSecond = 1_000_000_000_000_000_000L;
        internal static readonly Int128 AttosecondsPerDay = (Int128)86400 * AttosecondsPerSecond;

        internal static DType ResolveDateUnits(DatetimeDTypeMeta date, IReadOnlyList<object> values)
        {
            NPY_DATETIMEUNIT finest = NPY_DATETIMEUNIT.NPY_FR_GENERIC;
            foreach (object value in values)
            {
                NPY_DATETIMEUNIT unit = value switch
                {
                    string text => ParseDate(text.AsSpan()).Unit,
                    byte[] bytes => ParseDate(Encoding.ASCII.GetString(bytes)).Unit,
                    _ => NPY_DATETIMEUNIT.NPY_FR_GENERIC,
                };
                if (unit != NPY_DATETIMEUNIT.NPY_FR_GENERIC && (finest == NPY_DATETIMEUNIT.NPY_FR_GENERIC || unit > finest))
                    finest = unit;
            }
            return date.Descr(finest);
        }

        internal readonly struct DateParts
        {
            public readonly Int128 Days;
            public readonly Int128 Clock;
            public readonly NPY_DATETIMEUNIT Unit;

            internal DateParts(Int128 days, Int128 clock, NPY_DATETIMEUNIT unit)
            {
                Days = days;
                Clock = clock;
                Unit = unit;
            }

            internal long ToTicks(DatetimeMetaData metadata)
            {
                if (Unit == NPY_DATETIMEUNIT.NPY_FR_GENERIC)
                    return TemporalCalendar.NaT;
                NPY_DATETIMEUNIT unit = metadata.@base;
                if (unit == NPY_DATETIMEUNIT.NPY_FR_GENERIC)
                    throw new ValueError("Cannot create a NumPy datetime other than NaT with generic units");

                long ticks = TemporalCalendar.FromDays(Days, unit);
                if (unit >= NPY_DATETIMEUNIT.NPY_FR_h)
                    ticks = unchecked(ticks + (long)(Clock / (AttosecondsPerDay / TemporalCalendar.UnitsPerDay(unit))));
                return (long)TemporalCalendar.FloorDivide(ticks, metadata.num);
            }
        }

        // NumPy's parse_iso_8601_datetime: partial ISO dates select the finest specified
        // unit, fractional seconds select a group of three digits, and offsets shift UTC.
        internal static DateParts ParseDate(ReadOnlySpan<char> text)
        {
            if (text.IsEmpty || text.Equals("NaT", StringComparison.OrdinalIgnoreCase))
                return new DateParts(0, 0, NPY_DATETIMEUNIT.NPY_FR_GENERIC);

            if (text.Equals("today", StringComparison.OrdinalIgnoreCase))
            {
                DateTime today = DateTime.Today;
                return new DateParts(TemporalCalendar.DaysFromDate(today.Year, today.Month, today.Day),
                    0, NPY_DATETIMEUNIT.NPY_FR_D);
            }
            if (text.Equals("now", StringComparison.OrdinalIgnoreCase))
            {
                long seconds = DateTimeOffset.UtcNow.ToUnixTimeSeconds();
                Int128 days = TemporalCalendar.FloorDivide(seconds, 86400);
                return new DateParts(days, (seconds - days * 86400) * AttosecondsPerSecond, NPY_DATETIMEUNIT.NPY_FR_s);
            }

            int position = 0;
            while (position < text.Length && char.IsWhiteSpace(text[position]))
                position++;
            bool negative = position < text.Length && text[position] == '-';
            if (position < text.Length && text[position] is '+' or '-')
                position++;
            int yearStart = position;
            long year = 0;
            while (position < text.Length && IsDigit(text[position]))
                year = unchecked(year * 10 + text[position++] - '0');
            if (position == yearStart)
                throw ParseError(text, position);
            if (negative)
                year = -year;
            if (position == text.Length)
                return new DateParts(TemporalCalendar.DaysFromDate(year, 1, 1), 0, NPY_DATETIMEUNIT.NPY_FR_Y);

            Expect(text, ref position, '-');
            int month = ReadPair(text, ref position);
            if (month is < 1 or > 12)
                throw RangeError(text, "Month");
            if (position == text.Length)
                return new DateParts(TemporalCalendar.DaysFromDate(year, month, 1), 0, NPY_DATETIMEUNIT.NPY_FR_M);

            Expect(text, ref position, '-');
            int day = ReadPair(text, ref position);
            if (day < 1 || day > DaysInMonth(year, month))
                throw RangeError(text, "Day");
            Int128 daysFromEpoch = TemporalCalendar.DaysFromDate(year, month, day);
            if (position == text.Length)
                return new DateParts(daysFromEpoch, 0, NPY_DATETIMEUNIT.NPY_FR_D);

            if (text[position] is not ('T' or ' '))
                throw ParseError(text, position);
            position++;
            int hour = ReadPair(text, ref position);
            if (hour >= 24)
                throw RangeError(text, "Hours");
            int minute = 0, second = 0;
            NPY_DATETIMEUNIT best = NPY_DATETIMEUNIT.NPY_FR_h;
            if (Take(text, ref position, ':'))
            {
                best = NPY_DATETIMEUNIT.NPY_FR_m;
                minute = ReadPair(text, ref position);
                if (minute >= 60)
                    throw RangeError(text, "Minutes");
                if (Take(text, ref position, ':'))
                {
                    best = NPY_DATETIMEUNIT.NPY_FR_s;
                    second = ReadPair(text, ref position);
                    if (second >= 60)
                        throw RangeError(text, "Seconds");
                }
            }

            long fraction = 0;
            if (best == NPY_DATETIMEUNIT.NPY_FR_s && Take(text, ref position, '.'))
            {
                int digits = 0;
                while (digits < 18 && position < text.Length && IsDigit(text[position]))
                {
                    fraction = fraction * 10 + text[position++] - '0';
                    digits++;
                }
                best = NPY_DATETIMEUNIT.NPY_FR_ms + System.Math.Max(0, (digits - 1) / 3);
                for (; digits < 18; digits++)
                    fraction *= 10;
            }

            int offsetSeconds = ReadOffset(text, ref position);
            Int128 clock = (Int128)((hour * 60 + minute) * 60 + second - offsetSeconds) * AttosecondsPerSecond + fraction;
            Int128 dayShift = TemporalCalendar.FloorDivide(clock, AttosecondsPerDay);
            return new DateParts(daysFromEpoch + dayShift, clock - dayShift * AttosecondsPerDay, best);
        }

        internal static long ParseDuration(ReadOnlySpan<char> text)
        {
            if (text.IsEmpty || text.Equals("NaT", StringComparison.OrdinalIgnoreCase))
                return TemporalCalendar.NaT;
            if (long.TryParse(text, NumberStyles.Integer, CultureInfo.InvariantCulture, out long value))
                return value;
            throw new ValueError("Could not convert object to NumPy timedelta");
        }

        private static int ReadOffset(ReadOnlySpan<char> text, ref int position)
        {
            int offset = 0;
            if (position < text.Length && text[position] is '+' or '-')
            {
                int sign = text[position++] == '-' ? -1 : 1;
                int hour = ReadPair(text, ref position);
                if (hour >= 24)
                    throw RangeError(text, "Timezone hours offset");
                int minute = 0;
                if (position < text.Length)
                {
                    Take(text, ref position, ':');
                    minute = ReadPair(text, ref position);
                    if (minute >= 60)
                        throw RangeError(text, "Timezone minutes offset");
                }
                offset = sign * (hour * 60 + minute) * 60;
            }
            else
            {
                Take(text, ref position, 'Z');
            }
            while (position < text.Length && char.IsWhiteSpace(text[position]))
                position++;
            if (position != text.Length)
                throw ParseError(text, position);
            return offset;
        }

        private static int DaysInMonth(long year, int month) => month switch
        {
            2 => year % 4 == 0 && (year % 100 != 0 || year % 400 == 0) ? 29 : 28,
            4 or 6 or 9 or 11 => 30,
            _ => 31,
        };

        private static bool IsDigit(char c) => c is >= '0' and <= '9';

        private static int ReadPair(ReadOnlySpan<char> text, ref int position)
        {
            if (position + 1 >= text.Length || !IsDigit(text[position]) || !IsDigit(text[position + 1]))
                throw ParseError(text, position);
            int value = (text[position] - '0') * 10 + text[position + 1] - '0';
            position += 2;
            return value;
        }

        private static bool Take(ReadOnlySpan<char> text, ref int position, char expected)
        {
            if (position == text.Length || text[position] != expected)
                return false;
            position++;
            return true;
        }

        private static void Expect(ReadOnlySpan<char> text, ref int position, char expected)
        {
            if (!Take(text, ref position, expected))
                throw ParseError(text, position);
        }

        private static ValueError ParseError(ReadOnlySpan<char> text, int position)
            => new(string.Create(CultureInfo.InvariantCulture, $"Error parsing datetime string \"{text.ToString()}\" at position {position}"));

        private static ValueError RangeError(ReadOnlySpan<char> text, string component)
            => new($"{component} out of range in datetime string \"{text.ToString()}\"");
    }
}
