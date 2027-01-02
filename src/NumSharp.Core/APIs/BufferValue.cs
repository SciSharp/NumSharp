using System;
using System.Collections;
using System.Numerics;
using NumSharp.Utilities;

namespace NumSharp
{
    internal static class BufferValue
    {
        internal static byte Byte(object value)
        {
            if (value is byte native)
                return native;
            BigInteger integer = Integer(value, 'B');
            if (integer < byte.MinValue || integer > byte.MaxValue)
                throw InvalidValue('B');
            return (byte)integer;
        }

        internal static object Convert(object value, DType dtype, char format)
        {
            if (value?.GetType() == dtype.type)
                return value;
            if (format == '?')
                return Truth(value);
            if (format is 'e' or 'f' or 'd')
                return Floating(value, format);

            BigInteger integer = Integer(value, format);
            if (format == 'P' && integer < 0 && integer >= (long)nint.MinValue)
                integer += BigInteger.One << (IntPtr.Size * 8);
            try
            {
                return dtype.typecode switch
                {
                    NPTypeCode.SByte => (sbyte)integer,
                    NPTypeCode.Byte => (byte)integer,
                    NPTypeCode.Int16 => (short)integer,
                    NPTypeCode.UInt16 => (ushort)integer,
                    NPTypeCode.Int32 => (int)integer,
                    NPTypeCode.UInt32 => (uint)integer,
                    NPTypeCode.Int64 => (long)integer,
                    NPTypeCode.UInt64 => (ulong)integer,
                    _ => throw new NotImplementedError($"memoryview: format {format} not supported"),
                };
            }
            catch (OverflowException)
            {
                throw InvalidValue(format);
            }
        }

        private static BigInteger Integer(object value, char format)
            => NDArray.TryIntegerIndex(value, out BigInteger integer) ? integer : throw InvalidType(format);

        private static object Floating(object value, char format)
        {
            if (value is NDArray array)
            {
                ObjectDisposedException.ThrowIf(array.IsDisposed, array);
                if (array.ndim != 0 || array.dtype.kind == 'c' && (!array.IsNumPyScalar || array.Shape.IsWriteable))
                    throw InvalidType(format);
                value = array.GetAtIndex(0);
            }

            double number = value switch
            {
                double x => x,
                float x => x,
                Half x => (double)x,
                decimal x => (double)x,
                Complex x => x.Real,
                Complex64 x => x.Real,
                ulong x => Converts.ToDouble(x),
                _ => IntegerAsDouble(value, format),
            };

            if (format == 'd')
                return number;
            if (format == 'f')
                return (float)number;
            if (double.IsFinite(number) && Math.Abs(number) >= 65520)
                throw InvalidValue(format);
            return (Half)number;
        }

        private static double IntegerAsDouble(object value, char format)
        {
            double number = PythonInt.ToDouble(Integer(value, format));
            return double.IsFinite(number) ? number : throw InvalidValue(format);
        }

        private static bool Truth(object value)
        {
            if (value is NDArray array)
            {
                ObjectDisposedException.ThrowIf(array.IsDisposed, array);
                return (bool)array;
            }
            return value switch
            {
                null => false,
                string text => text.Length != 0,
                ICollection collection => collection.Count != 0,
                float x => x != 0,
                double x => x != 0,
                Half x => x != (Half)0,
                decimal x => x != 0,
                Complex x => x != Complex.Zero,
                Complex64 x => x != default,
                _ => !NDArray.TryIntegerIndex(value, out BigInteger integer) || !integer.IsZero,
            };
        }

        private static TypeError InvalidType(char format) => new($"memoryview: invalid type for format '{format}'");
        private static ValueError InvalidValue(char format) => new($"memoryview: invalid value for format '{format}'");
    }
}
