using System;
using System.Globalization;
using System.Runtime.CompilerServices;
using NumSharp.Backends.Iteration;

namespace NumSharp.Backends.Temporal
{
    internal static class TemporalFormatting
    {
        private const int MaxIsoLength = 62;

        internal static int WriteFixedIso(Span<char> text, long ticks, DatetimeMetaData input)
            => WriteIso(text, ticks, input, input.@base, null, false, false, NPY_CASTING.NPY_UNSAFE_CASTING);

        internal static int WriteDuration(Span<char> text, long ticks, DatetimeMetaData unit)
        {
            if (ticks == TemporalCalendar.NaT)
            {
                "NaT".AsSpan().CopyTo(text);
                return 3;
            }
            ReadOnlySpan<char> label = unit.@base switch
            {
                NPY_DATETIMEUNIT.NPY_FR_Y => "years",
                NPY_DATETIMEUNIT.NPY_FR_M => "months",
                NPY_DATETIMEUNIT.NPY_FR_W => "weeks",
                NPY_DATETIMEUNIT.NPY_FR_D => "days",
                NPY_DATETIMEUNIT.NPY_FR_h => "hours",
                NPY_DATETIMEUNIT.NPY_FR_m => "minutes",
                NPY_DATETIMEUNIT.NPY_FR_s => "seconds",
                NPY_DATETIMEUNIT.NPY_FR_ms => "milliseconds",
                NPY_DATETIMEUNIT.NPY_FR_us => "microseconds",
                NPY_DATETIMEUNIT.NPY_FR_ns => "nanoseconds",
                NPY_DATETIMEUNIT.NPY_FR_ps => "picoseconds",
                NPY_DATETIMEUNIT.NPY_FR_fs => "femtoseconds",
                NPY_DATETIMEUNIT.NPY_FR_as => "attoseconds",
                _ => "generic time units"
            };
            unchecked(ticks * unit.num).TryFormat(text, out int length, default, CultureInfo.InvariantCulture);
            text[length++] = ' ';
            label.CopyTo(text[length..]);
            return length + label.Length;
        }

        private static readonly NDIterPerOpFlags[] s_formatOperands =
            { NDIterPerOpFlags.READONLY, NDIterPerOpFlags.WRITEONLY };

        [NewSubtype("source")]
        internal static unsafe NDArray Format(NDArray source, string unit, object timezone, string casting)
        {
            NPY_CASTING rule = DTypeCasting.ParseCasting(casting);
            if (timezone is byte[] timezoneBytes)
                timezone = System.Text.Encoding.UTF8.GetString(timezoneBytes);
            if (source?.dtype.kind != 'M')
                throw new TypeError("input must have type NumPy datetime");
            DatetimeMetaData input = source.dtype.DatetimeMetadata.Value;
            NPY_DATETIMEUNIT output = unit switch
            {
                null => input.@base,
                "auto" => NPY_DATETIMEUNIT.NPY_FR_ERROR,
                _ => DatetimeMetaData.ParseUnit(unit),
            };
            if (unit is not null && output != NPY_DATETIMEUNIT.NPY_FR_ERROR
                && !DatetimeMetaData.CanCastDatetime64Units(input.@base, output, rule))
                throw new TypeError($"Cannot create a datetime string as units '{unit}' from a NumPy datetime " +
                    $"with units '{input.UnitString}' according to the rule '{DTypeCasting.CastingToString(rule)}'");

            bool utcSuffix = timezone is "UTC";
            bool useSystemZone = timezone is "local";
            TimeZoneInfo zone = timezone switch
            {
                null or "naive" or "UTC" => null,
                "local" => TimeZoneInfo.Local,
                TimeZoneInfo specified => specified,
                string text => throw new ValueError($"Unsupported timezone input string \"{text}\""),
                _ => throw new TypeError("timezone must be 'naive', 'UTC', 'local' or a TimeZoneInfo"),
            };
            int width = GetWidth(output, zone is not null);
            DType dtype = DTypeRegistry.Str.Descr(width);
            NDArray result = NDArray.ForOverwrite(dtype, NDIter.CopyAsShape(source.Shape, 'K'));
            try
            {
                using NDIterRef iterator = NDIterRef.AdvancedNew(2, new[] { source, result },
                    NDIterGlobalFlags.EXTERNAL_LOOP | NDIterGlobalFlags.ZEROSIZE_OK,
                    NPY_ORDER.NPY_KEEPORDER, NPY_CASTING.NPY_NO_CASTING, s_formatOperands, opDescrs: new DType[2]);
                iterator.ForEach((pointers, strides, count, _) =>
                {
                    byte* src = (byte*)pointers[0], dst = (byte*)pointers[1];
                    Span<char> text = stackalloc char[MaxIsoLength];
                    for (long i = 0; i < count; i++)
                    {
                        long ticks = Unsafe.ReadUnaligned<long>(src);
                        int length = WriteIso(text, ticks, input, output, zone, utcSuffix, useSystemZone, rule);
                        Span<uint> cell = new(dst, width);
                        for (int c = 0; c < length; c++)
                            cell[c] = text[c];
                        cell[length..].Clear();
                        src += strides[0];
                        dst += strides[1];
                    }
                });
                if (result.ndim != 0)
                    return result;
                using (result)
                    return NDArray.PyArray_Scalar(result.Storage);
            }
            catch
            {
                result.Dispose();
                throw;
            }
        }

        private static int GetWidth(NPY_DATETIMEUNIT unit, bool local)
        {
            if (unit == NPY_DATETIMEUNIT.NPY_FR_ERROR)
                return MaxIsoLength;
            if (unit == NPY_DATETIMEUNIT.NPY_FR_GENERIC)
                return 4;
            if (unit == NPY_DATETIMEUNIT.NPY_FR_Y)
                return 22;
            if (unit == NPY_DATETIMEUNIT.NPY_FR_M)
                return 25;
            if (unit <= NPY_DATETIMEUNIT.NPY_FR_D)
                return 28;
            int offset = local ? 4 : 0;
            if (unit <= NPY_DATETIMEUNIT.NPY_FR_s)
                return 32 + offset + ((int)unit - (int)NPY_DATETIMEUNIT.NPY_FR_h) * 3;
            return 42 + offset + ((int)unit - (int)NPY_DATETIMEUNIT.NPY_FR_ms) * 3;
        }

        private static int WriteIso(Span<char> text, long ticks, DatetimeMetaData input, NPY_DATETIMEUNIT requested,
            TimeZoneInfo zone, bool utc, bool systemZone, NPY_CASTING casting)
        {
            if (ticks == TemporalCalendar.NaT)
            {
                if (zone is not null && !systemZone)
                    throw new ValueError("year must be in 1..9999, not 0");
                "NaT".AsSpan().CopyTo(text);
                return 3;
            }
            if (input.IsGeneric)
                throw new ValueError("Cannot convert a NumPy datetime value other than NaT with generic units");
            if (requested == NPY_DATETIMEUNIT.NPY_FR_GENERIC)
            {
                "NaT".AsSpan().CopyTo(text);
                return 3;
            }
            if (input.num == 0)
                ticks = 0;
            else if (ticks < -long.MaxValue / input.num || ticks > long.MaxValue / input.num)
                throw new OverflowError("Overflow when converting between datetime64 units");
            ticks *= input.num;

            Int128 days = TemporalCalendar.ToDays(ticks, input.@base);
            Int128 clock = 0;
            if (input.@base >= NPY_DATETIMEUNIT.NPY_FR_h)
            {
                Int128 units = TemporalCalendar.UnitsPerDay(input.@base);
                clock = (ticks - days * units) * (TemporalText.AttosecondsPerDay / units);
            }
            (Int128 year, int month, int day) = TemporalCalendar.DateFromDays(days);
            bool local = zone is not null && (!systemZone || (year >= 1970 && year < 10000));
            NPY_DATETIMEUNIT unit = requested == NPY_DATETIMEUNIT.NPY_FR_W ? NPY_DATETIMEUNIT.NPY_FR_D : requested;
            if (unit == NPY_DATETIMEUNIT.NPY_FR_ERROR)
            {
                unit = Precision(month, day, clock);
                if (unit == NPY_DATETIMEUNIT.NPY_FR_h || (local && unit < NPY_DATETIMEUNIT.NPY_FR_m))
                    unit = NPY_DATETIMEUNIT.NPY_FR_m;
                else if (unit < NPY_DATETIMEUNIT.NPY_FR_D)
                    unit = NPY_DATETIMEUNIT.NPY_FR_D;
            }
            int offset = 0;
            if (local)
            {
                if (year < 1 || year > 9999)
                    throw new ValueError(string.Create(CultureInfo.InvariantCulture, $"year must be in 1..9999, not {unchecked((int)year)}"));
                int seconds = (int)(clock / TemporalText.AttosecondsPerSecond);
                DateTime datetime = new((int)year, month, day, seconds / 3600, seconds / 60 % 60, seconds % 60, DateTimeKind.Utc);
                offset = (int)zone.GetUtcOffset(datetime).TotalMinutes;
                clock += (Int128)offset * 60 * TemporalText.AttosecondsPerSecond;
                Int128 dayShift = TemporalCalendar.FloorDivide(clock, TemporalText.AttosecondsPerDay);
                clock -= dayShift * TemporalText.AttosecondsPerDay;
                if (dayShift != 0)
                    (year, month, day) = TemporalCalendar.DateFromDays(days + dayShift);
                if (unit <= NPY_DATETIMEUNIT.NPY_FR_D && casting != NPY_CASTING.NPY_UNSAFE_CASTING)
                    throw new TypeError("Cannot create a local timezone-based date string from a NumPy datetime without forcing 'unsafe' casting");
            }
            if (casting is not (NPY_CASTING.NPY_UNSAFE_CASTING or NPY_CASTING.NPY_SAME_KIND_CASTING))
            {
                NPY_DATETIMEUNIT actual = Precision(month, day, clock);
                if (actual > unit)
                    throw new TypeError($"Cannot create a string with unit precision '{new DatetimeMetaData(unit).UnitString}' " +
                        $"from the NumPy datetime, which has data at unit precision '{new DatetimeMetaData(actual).UnitString}', " +
                        "requires 'unsafe' or 'same_kind' casting");
            }
            year.TryFormat(text, out int length, year < 0 ? "D3" : "D4", CultureInfo.InvariantCulture);
            if (unit >= NPY_DATETIMEUNIT.NPY_FR_M)
                AppendPair(text, ref length, '-', month);
            if (unit >= NPY_DATETIMEUNIT.NPY_FR_D)
                AppendPair(text, ref length, '-', day);
            if (unit < NPY_DATETIMEUNIT.NPY_FR_h)
                return length;

            int wholeSeconds = (int)(clock / TemporalText.AttosecondsPerSecond);
            AppendPair(text, ref length, 'T', wholeSeconds / 3600);
            if (unit >= NPY_DATETIMEUNIT.NPY_FR_m)
                AppendPair(text, ref length, ':', wholeSeconds / 60 % 60);
            if (unit >= NPY_DATETIMEUNIT.NPY_FR_s)
                AppendPair(text, ref length, ':', wholeSeconds % 60);
            if (unit >= NPY_DATETIMEUNIT.NPY_FR_ms)
            {
                text[length++] = '.';
                Span<char> fraction = stackalloc char[18];
                ((long)(clock % TemporalText.AttosecondsPerSecond)).TryFormat(fraction, out _, "D18", CultureInfo.InvariantCulture);
                int digits = ((int)unit - (int)NPY_DATETIMEUNIT.NPY_FR_ms + 1) * 3;
                fraction[..digits].CopyTo(text[length..]);
                length += digits;
            }
            if (local)
            {
                AppendPair(text, ref length, offset < 0 ? '-' : '+', System.Math.Abs(offset) / 60);
                int absolute = System.Math.Abs(offset) % 60;
                text[length++] = (char)('0' + absolute / 10);
                text[length++] = (char)('0' + absolute % 10);
            }
            else if (utc)
            {
                text[length++] = 'Z';
            }
            return length;
        }

        private static NPY_DATETIMEUNIT Precision(int month, int day, Int128 clock)
        {
            long fraction = (long)(clock % TemporalText.AttosecondsPerSecond);
            if (fraction != 0)
            {
                NPY_DATETIMEUNIT unit = NPY_DATETIMEUNIT.NPY_FR_as;
                while (fraction % 1000 == 0)
                {
                    fraction /= 1000;
                    unit--;
                }
                return unit;
            }
            int seconds = (int)(clock / TemporalText.AttosecondsPerSecond);
            if (seconds % 60 != 0)
                return NPY_DATETIMEUNIT.NPY_FR_s;
            if (seconds % 3600 != 0)
                return NPY_DATETIMEUNIT.NPY_FR_m;
            if (seconds != 0)
                return NPY_DATETIMEUNIT.NPY_FR_h;
            if (day != 1)
                return NPY_DATETIMEUNIT.NPY_FR_D;
            return month != 1 ? NPY_DATETIMEUNIT.NPY_FR_M : NPY_DATETIMEUNIT.NPY_FR_Y;
        }

        private static void AppendPair(Span<char> text, ref int length, char separator, int value)
        {
            text[length++] = separator;
            text[length++] = (char)('0' + value / 10);
            text[length++] = (char)('0' + value % 10);
        }
    }
}
