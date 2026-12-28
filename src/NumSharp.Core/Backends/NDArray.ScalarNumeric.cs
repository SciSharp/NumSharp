using System;
using System.Numerics;

namespace NumSharp
{
    public partial class NDArray
    {
        /// <summary>Counts the set bits in the absolute value of a NumPy integer scalar.</summary>
        [NDAnchored]
        public int bit_count()
        {
            RequireIntegerScalar(nameof(bit_count));
            ulong magnitude = typecode switch
            {
                NPTypeCode.SByte => Magnitude(GetAtIndex<sbyte>(0)),
                NPTypeCode.Byte => GetAtIndex<byte>(0),
                NPTypeCode.Int16 => Magnitude(GetAtIndex<short>(0)),
                NPTypeCode.UInt16 => GetAtIndex<ushort>(0),
                NPTypeCode.Int32 => Magnitude(GetAtIndex<int>(0)),
                NPTypeCode.UInt32 => GetAtIndex<uint>(0),
                NPTypeCode.Int64 => Magnitude(GetAtIndex<long>(0)),
                NPTypeCode.UInt64 => GetAtIndex<ulong>(0),
                _ => throw MissingScalarMember(nameof(bit_count)),
            };
            return BitOperations.PopCount(magnitude);
        }

        /// <summary>Returns this NumPy integer scalar itself. The return value shares this object's lifetime.</summary>
        [NDBorrowed]
        public NDArray numerator
        {
            get
            {
                RequireIntegerScalar(nameof(numerator));
                return this;
            }
        }

        /// <summary>Returns one, the denominator of a NumPy integer scalar.</summary>
        public int denominator
        {
            get
            {
                RequireIntegerScalar(nameof(denominator));
                return 1;
            }
        }

        /// <summary>Whether a NumPy integer or floating-point scalar has a finite integral value.</summary>
        public bool is_integer()
        {
            RequireScalarReceiver(nameof(is_integer));
            if (IsIntegerScalarType(typecode))
                return true;

            double value = ReadFloatingScalar(nameof(is_integer));
            return double.IsFinite(value) && value == Math.Truncate(value);
        }

        /// <summary>Returns the NumPy floating-point scalar as an exact, reduced fraction with a positive denominator.</summary>
        public (BigInteger numerator, BigInteger denominator) as_integer_ratio()
        {
            RequireScalarReceiver(nameof(as_integer_ratio));
            double value = ReadFloatingScalar(nameof(as_integer_ratio));
            if (double.IsNaN(value))
                throw new ValueError("cannot convert NaN to integer ratio");
            if (double.IsInfinity(value))
                throw new OverflowError("cannot convert Infinity to integer ratio");
            if (value == 0)
                return (BigInteger.Zero, BigInteger.One);

            // Half and Single widen exactly. Decode the same significand and exponent NumPy obtains with frexp,
            // then cancel its trailing zero bits before building either arbitrary-precision integer.
            ulong bits = BitConverter.DoubleToUInt64Bits(value);
            int biasedExponent = (int)((bits >> 52) & 0x7ff);
            ulong significand = bits & 0x000f_ffff_ffff_ffff;
            if (biasedExponent != 0)
                significand |= 1UL << 52;

            int trailingZeros = BitOperations.TrailingZeroCount(significand);
            int exponent = Math.Max(biasedExponent, 1) - 1075 + trailingZeros;
            long signedSignificand = (long)(significand >> trailingZeros);
            if ((bits >> 63) != 0)
                signedSignificand = -signedSignificand;

            BigInteger numerator = new BigInteger(signedSignificand);
            if (exponent >= 0)
                return (numerator << exponent, BigInteger.One);
            return (numerator, BigInteger.One << -exponent);
        }

        private static bool IsIntegerScalarType(NPTypeCode code) => code is >= NPTypeCode.SByte and <= NPTypeCode.UInt64;

        private static ulong Magnitude(long value) => unchecked((ulong)(value < 0 ? -value : value));

        private void RequireIntegerScalar(string name)
        {
            RequireScalarReceiver(name);
            if (!IsIntegerScalarType(typecode))
                throw MissingScalarMember(name);
        }

        private void RequireScalarReceiver(string name)
        {
            ObjectDisposedException.ThrowIf(IsDisposed, this);
            if (!IsNumPyScalar)
                throw MissingScalarMember(name);
        }

        [NDAnchored]
        private double ReadFloatingScalar(string name) => typecode switch
        {
            NPTypeCode.Half => (double)GetAtIndex<Half>(0),
            NPTypeCode.Single => GetAtIndex<float>(0),
            NPTypeCode.Double => GetAtIndex<double>(0),
            _ => throw MissingScalarMember(name),
        };

        private AttributeError MissingScalarMember(string name)
        {
            if (!IsNumPyScalar)
                return new AttributeError($"'numpy.ndarray' object has no attribute '{name}'", name, this);

            NDScalarType scalarType = NDScalarType.Of(dtype.Meta);
            return new AttributeError($"'{scalarType.__module__}.{scalarType.__name__}' object has no attribute '{name}'", name, this);
        }
    }
}
