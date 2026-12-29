using System;

namespace NumSharp
{
    /// <summary>The eight-byte payload of a NumPy datetime64 element. The array dtype supplies the unit.</summary>
    public readonly struct DateTime64Value : IEquatable<DateTime64Value>
    {
        /// <summary>Counts units of the dtype from the Unix epoch.</summary>
        public readonly long Ticks;

        public DateTime64Value(long ticks) => Ticks = ticks;

        public static DateTime64Value NaT => new(long.MinValue);

        public bool IsNaT => Ticks == long.MinValue;

        public bool Equals(DateTime64Value other) => Ticks == other.Ticks;

        public override bool Equals(object obj) => obj is DateTime64Value other && Equals(other);

        public override int GetHashCode() => Ticks.GetHashCode();
    }
}
