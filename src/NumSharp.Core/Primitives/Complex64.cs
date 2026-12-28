using System;
using System.Globalization;
using System.Numerics;
using System.Runtime.InteropServices;

namespace NumSharp
{
    /// <summary>A NumPy complex64 value with two adjacent IEEE 754 binary32 components.</summary>
    [StructLayout(LayoutKind.Sequential)]
    public readonly struct Complex64 : IEquatable<Complex64>
    {
        public readonly float Real;
        public readonly float Imaginary;

        public Complex64(float real, float imaginary)
        {
            Real = real;
            Imaginary = imaginary;
        }

        public static implicit operator Complex(Complex64 value) => new Complex(value.Real, value.Imaginary);

        public static explicit operator Complex64(Complex value) => new Complex64((float)value.Real, (float)value.Imaginary);

        public static bool operator ==(Complex64 left, Complex64 right)
            => left.Real == right.Real && left.Imaginary == right.Imaginary;

        public static bool operator !=(Complex64 left, Complex64 right) => !(left == right);

        public bool Equals(Complex64 other) => Real.Equals(other.Real) && Imaginary.Equals(other.Imaginary);

        public override bool Equals(object obj) => obj is Complex64 other && Equals(other);

        public override int GetHashCode() => HashCode.Combine(Real, Imaginary);

        public override string ToString() => string.Create(CultureInfo.InvariantCulture, $"<{Real}; {Imaginary}>");
    }
}
