using System;

namespace NumSharp
{
    /// <summary>The eight-byte payload of a NumPy timedelta64 element. The array dtype supplies the unit.</summary>
    public readonly struct TimeDelta64Value : IEquatable<TimeDelta64Value>
    {
        /// <summary>Counts units of the dtype.</summary>
        public readonly long Ticks;

        public TimeDelta64Value(long ticks) => Ticks = ticks;

        public static TimeDelta64Value NaT => new(long.MinValue);

        public bool IsNaT => Ticks == long.MinValue;

        public bool Equals(TimeDelta64Value other) => Ticks == other.Ticks;

        public override bool Equals(object obj) => obj is TimeDelta64Value other && Equals(other);

        public override int GetHashCode() => Ticks.GetHashCode();
    }
}
