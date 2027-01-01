using System;
using System.Collections;
using System.Globalization;
using System.Numerics;
using System.Text;
using NumSharp.Backends.Strings;

namespace NumSharp
{
    public partial class poly1d
    {
        /// <summary>Returns the coefficient vector, optionally converting its dtype or copying its storage.</summary>
        /// <remarks>When a copy is unnecessary the result is the polynomial's borrowed coefficient array, as with
        /// <see cref="coeffs"/>. A forced or converted copy has independent ownership.</remarks>
        public NDArray __array__(DType t = null, bool? copy = null) => LiveCoefficients().__array__(t, copy);

        /// <summary>Iterates the coefficients from the highest degree to the constant term.</summary>
        /// <remarks>The iterator reads the live coefficient array. Keep the polynomial alive while iterating.</remarks>
        public IEnumerator __iter__() => IterateCoefficients(LiveCoefficients());

        private static IEnumerator IterateCoefficients(NDArray coefficients)
        {
            long size = coefficients.size;
            for (long index = 0; index < size; index++)
            {
                ObjectDisposedException.ThrowIf(coefficients.IsDisposed, coefficients);
                yield return coefficients.GetAtIndex(index);
            }
        }

        /// <summary>Returns the degree of the polynomial.</summary>
        public long __len__() => LiveCoefficients().size - 1;

        /// <summary>Formats the coefficients and places powers on a separate line above the polynomial.</summary>
        public string __str__()
        {
            NDArray coefficients = LiveCoefficients();
            DType dtype = coefficients.dtype;
            if (dtype.kind is 'S' or 'U' or 'T')
                throw new ValueError($"Unknown format code 'g' for object of type '{(dtype.kind == 'S' ? "str" : "numpy.str_")}'");
            StringBuilder terms = new();
            for (long i = 0; i < coefficients.size; i++)
            {
                (double real, double imaginary) = NumericCoefficient(coefficients.GetAtIndex(i));
                if (real == 0 && imaginary == 0 && terms.Length == 0)
                    continue;
                string coefficient = imaginary == 0 ? FormatCoefficient(real)
                    : real == 0 ? $"{FormatCoefficient(imaginary)}j"
                    : $"({FormatCoefficient(real)} + {FormatCoefficient(imaginary)}j)";
                if (coefficient == "0")
                    continue;
                bool negative = coefficient[0] == '-';
                if (terms.Length != 0)
                {
                    terms.Append(negative ? " - " : " + ");
                    terms.Append(coefficient, negative ? 1 : 0, coefficient.Length - (negative ? 1 : 0));
                }
                else
                {
                    terms.Append(coefficient);
                }
                long power = coefficients.size - i - 1;
                if (power != 0)
                {
                    terms.Append(' ').Append(_variable);
                    if (power != 1)
                        terms.Append("**").Append(power.ToString(CultureInfo.InvariantCulture));
                }
            }
            return terms.Length == 0 ? " \n0" : RaisePowers(terms.ToString());
        }

        private static string FormatCoefficient(double number)
            => double.IsNaN(number) ? "nan" : double.IsPositiveInfinity(number) ? "inf"
                : double.IsNegativeInfinity(number) ? "-inf" : number.ToString("g4", CultureInfo.InvariantCulture);

        private static string RaisePowers(string terms)
        {
            StringBuilder result = new(" ");
            StringBuilder top = new(), bottom = new();
            int topWidth = 0, bottomWidth = 0, start = 0;
            for (int marker = terms.IndexOf("**", StringComparison.Ordinal); marker >= 0;
                marker = terms.IndexOf("**", start, StringComparison.Ordinal))
            {
                int end = marker + 2;
                while (end < terms.Length && char.IsAsciiDigit(terms[end]))
                    end++;
                ReadOnlySpan<char> part = terms.AsSpan(start, marker - start);
                ReadOnlySpan<char> power = terms.AsSpan(marker + 2, end - marker - 2);
                int partWidth = 0;
                foreach (Rune unused in part.EnumerateRunes())
                    partWidth++;
                int topPadding = Math.Max(0, partWidth - 1), bottomPadding = Math.Max(0, power.Length - 1);
                if (topWidth + topPadding + power.Length > 70 || bottomWidth + partWidth + bottomPadding > 70)
                {
                    result.Append(top).Append('\n').Append(bottom).Append("\n ");
                    top.Clear();
                    bottom.Clear();
                    topWidth = bottomWidth = 0;
                }
                top.Append(' ', topPadding).Append(power);
                bottom.Append(part).Append(' ', bottomPadding);
                topWidth += topPadding + power.Length;
                bottomWidth += partWidth + bottomPadding;
                start = end;
            }
            return result.Append(top).Append('\n').Append(bottom).Append(terms.AsSpan(start)).ToString();
        }

        /// <summary>Raises the polynomial to a nonnegative integer power.</summary>
        public poly1d __pow__(object val)
        {
            NDArray coefficients = LiveCoefficients();
            ulong power = ParsePower(val);
            NDArray result = np.array(new[] { 1L });
            try
            {
                // NumPy starts with an int64 polynomial and multiplies in this order at every step.
                for (ulong i = 0; i < power; i++)
                {
                    NDArray next = np.polymul(coefficients, result);
                    result.Dispose();
                    result = next;
                }
                return new poly1d(result);
            }
            finally
            {
                result.Dispose();
            }
        }

        /// <summary>Adds these coefficients to another polynomial or coefficient sequence.</summary>
        public poly1d __radd__(object other) => ReflectedSum(other, subtract: false);

        /// <summary>Subtracts these coefficients from another polynomial or coefficient sequence.</summary>
        public poly1d __rsub__(object other) => ReflectedSum(other, subtract: true);

        /// <summary>Divides a scalar by each coefficient, or divides a polynomial and returns its quotient and remainder.</summary>
        public object __rtruediv__(object other)
        {
            NDArray coefficients = LiveCoefficients();
            using NDScope scope = NDScope.Open();
            if (other is null)
                throw NullOperandError("+", first: true);
            if (NDArray.isscalar(other) || other is byte[])
            {
                NDArray scalar = other is byte[] bytes ? NDArray.PythonBytesLiteral(bytes) : NDArray.FromPythonOperand(other);
                return FromFresh(np.true_divide(scalar, coefficients));
            }

            poly1d polynomial = other as poly1d;
            using poly1d constructed = polynomial is null ? Coerce(other) : null;
            (NDArray quotient, NDArray remainder) = np.polydiv((polynomial ?? constructed).LiveCoefficients(), coefficients);
            return WrapQuotient(quotient, remainder);
        }

        private poly1d ReflectedSum(object other, bool subtract)
        {
            NDArray coefficients = LiveCoefficients();
            if (other is null)
                throw NullOperandError(subtract ? "-" : "+", first: subtract);
            using NDScope scope = NDScope.Open();
            poly1d polynomial = other as poly1d;
            using poly1d constructed = polynomial is null ? Coerce(other) : null;
            NDArray peer = (polynomial ?? constructed).LiveCoefficients();
            return FromFresh(subtract ? np.polysub(peer, coefficients) : np.polyadd(coefficients, peer));
        }

        private static poly1d Coerce(object value)
        {
            // NumPy's poly1d constructor promotes a scalar to a one-element coefficient vector.
            NDArray array = value is byte[] bytes ? NDArray.PythonBytesLiteral(bytes) : NDArray.FromPythonOperand(value);
            return new poly1d(NDArray.PythonScalarAsArray(array));
        }

        private TypeError NullOperandError(string operation, bool first)
        {
            string type = NDPyObject.TypeName(_coeffs.GetAtIndex(0));
            return first ? new TypeError($"unsupported operand type(s) for {operation}: 'NoneType' and '{type}'")
                : new TypeError($"unsupported operand type(s) for {operation}: '{type}' and 'NoneType'");
        }

        private NDArray LiveCoefficients()
        {
            NDArray coefficients = _coeffs;
            ObjectDisposedException.ThrowIf(coefficients is null || coefficients.IsDisposed, this);
            return coefficients;
        }

        private static ulong ParsePower(object value)
        {
            const string invalid = "Power to non-negative integers only.";
            NDArray scalar = value as NDArray;
            if (scalar is not null)
            {
                ObjectDisposedException.ThrowIf(scalar.IsDisposed, scalar);
                if (!scalar.IsNumPyScalar)
                    throw new ValueError(invalid);
                value = scalar.item();
            }
            switch (value)
            {
                case bool flag when scalar is null: return flag ? 1UL : 0UL;
                case byte number: return number;
                case ushort number: return number;
                case uint number: return number;
                case ulong number: return number;
                case sbyte number when number >= 0: return (ulong)number;
                case short number when number >= 0: return (ulong)number;
                case int number when number >= 0: return (ulong)number;
                case long number when number >= 0: return (ulong)number;
                case BigInteger number when number.Sign >= 0:
                    if (number > ulong.MaxValue)
                        throw new OverflowError("Python int too large to convert to C unsigned long long");
                    return (ulong)number;
                case string text:
                    _ = PythonInt.Parse(text, 10, numpyStr: scalar is not null);
                    break;
                case byte[] bytes:
                    _ = PythonInt.ParseBytes(bytes, 10);
                    break;
                case Complex when scalar is null:
                    throw new TypeError("int() argument must be a string, a bytes-like object or a real number, not 'complex'");
                case bool:
                    throw new TypeError("'numpy.bool' object cannot be interpreted as an integer");
                case Half or float or double or decimal or Complex64 or Complex:
                    (double real, double imag) = NumericCoefficient(value);
                    if (double.IsNaN(real))
                        throw new ValueError("cannot convert float NaN to integer");
                    if (double.IsInfinity(real))
                        throw new OverflowError("cannot convert float infinity to integer");
                    if (real >= 0 && real == Math.Truncate(real) && imag == 0)
                    {
                        string type = scalar is null ? value is Complex64 ? "numpy.complex64" : "float"
                            : $"numpy.{scalar.dtype.name}";
                        throw new TypeError($"'{type}' object cannot be interpreted as an integer");
                    }
                    break;
            }
            throw new ValueError(invalid);
        }

        private static (double Real, double Imaginary) NumericCoefficient(object value) => value switch
        {
            Complex complex => (complex.Real, complex.Imaginary),
            Complex64 complex => (complex.Real, complex.Imaginary),
            Half half => ((double)half, 0),
            _ => (Convert.ToDouble(value, CultureInfo.InvariantCulture), 0),
        };

        private static NDArray TrimByteOrderedCoefficients(NDArray coefficients)
        {
            long first = 0;
            for (; first < coefficients.size; first++)
            {
                (double real, double imaginary) = NumericCoefficient(coefficients.GetAtIndex(first));
                if (real != 0 || imaginary != 0)
                    break;
            }
            return coefficients[new Slice(first, null)];
        }
    }
}
