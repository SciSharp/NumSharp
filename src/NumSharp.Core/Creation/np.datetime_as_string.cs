using NumSharp.Backends.Temporal;

namespace NumSharp
{
    public static partial class np
    {
        /// <summary>Format a datetime64 array as fixed-width Unicode ISO 8601 text.</summary>
        /// <param name="arr">The datetime64 values.</param>
        /// <param name="unit">The display unit, or "auto" for the minimum lossless precision.</param>
        /// <param name="timezone">"naive", "UTC", "local", or a <see cref="System.TimeZoneInfo"/>.</param>
        /// <param name="casting">The rule applied to the display unit.</param>
        public static NDArray datetime_as_string(NDArray arr, string unit = null, object timezone = null, string casting = "same_kind")
            => TemporalFormatting.Format(arr, unit, timezone, casting);
    }
}
