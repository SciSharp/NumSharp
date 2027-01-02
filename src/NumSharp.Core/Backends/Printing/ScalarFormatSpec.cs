using System;
using System.Globalization;
using System.Numerics;
using System.Text;
using NumSharp.Backends.Strings;

namespace NumSharp.Backends.Printing
{
    internal readonly struct ScalarFormatSpec
    {
        private readonly char _align;
        private readonly Rune _fill;
        private readonly char _sign;
        private readonly char _type;
        private readonly char _group;
        private readonly int _width;
        private readonly int _precision;
        private readonly bool _alternate;
        private readonly bool _positiveZero;
        private readonly bool _explicitAlign;
        private readonly bool _zeroPad;

        private ScalarFormatSpec(string spec)
        {
            int i = 0;
            _fill = new Rune(' ');
            bool explicitFill = false;
            if (Rune.TryGetRuneAt(spec, 0, out Rune fill))
            {
                int width = fill.Utf16SequenceLength;
                if (spec.Length > width && IsAlignment(spec[width]))
                {
                    explicitFill = true;
                    _fill = fill;
                    i = width;
                }
            }
            if (i < spec.Length && IsAlignment(spec[i]))
            {
                _explicitAlign = true;
                _align = spec[i++];
            }
            if (i < spec.Length && spec[i] is '+' or '-' or ' ')
                _sign = spec[i++];
            if (i < spec.Length && spec[i] == 'z')
            {
                _positiveZero = true;
                i++;
            }
            if (i < spec.Length && spec[i] == '#')
            {
                _alternate = true;
                i++;
            }
            if (i < spec.Length && spec[i] == '0')
            {
                _zeroPad = true;
                if (!explicitFill)
                    _fill = new Rune('0');
                i++;
            }
            _width = ReadNumber(spec, ref i);
            if (i < spec.Length && spec[i] is ',' or '_')
            {
                _group = spec[i++];
                if (i < spec.Length && spec[i] is ',' or '_' && spec[i] != _group)
                    throw new ValueError("Cannot specify both ',' and '_'.");
            }
            _precision = -1;
            if (i < spec.Length && spec[i] == '.')
            {
                i++;
                if (i == spec.Length || !char.IsAsciiDigit(spec[i]))
                    throw new ValueError("Format specifier missing precision");
                _precision = ReadNumber(spec, ref i);
            }
            if (i < spec.Length)
                _type = spec[i++];
            if (i < spec.Length)
                throw new ValueError($"Invalid format specifier {PyRepr.Str(spec)}");
            if (_group != '\0' && _type != '\0' && _type is not ('d' or 'e' or 'E' or 'f' or 'F' or 'g' or 'G' or '%') &&
                !(_group == '_' && _type is 'b' or 'o' or 'x' or 'X'))
                throw new ValueError($"Cannot specify '{_group}' with '{_type}'.");
        }

        internal static string Format(NDArray value, string spec)
        {
            ScalarFormatSpec format = new(spec);
            if (value.dtype.kind is 'S' or 'U' or 'T' or 'V' or 'm' or 'M')
            {
                string text = value.dtype.kind == 'S' ? PyRepr.Bytes((byte[])value.item())
                    : value.dtype.kind is 'm' or 'M' or 'V' ? value.ToString() : NDPyObject.Str(value.item());
                return format.Text(text, value.dtype.kind == 'U' ? "numpy.str_" : "str");
            }
            if (value.dtype.kind == 'c')
            {
                object item = value.item();
                return format.ComplexNumber(item is Complex64 narrow ? (Complex)narrow : (Complex)item);
            }
            if (value.dtype.kind is 'i' or 'u' or 'b')
                return format.Integer(value.IntFromElement(), value.dtype.kind == 'b' ? "bool" : "int");
            return format.Float(value.FloatFromElement());
        }

        private string Text(string text, string name)
        {
            if (_type is not ('\0' or 's'))
                throw Unknown(name);
            if (_group != '\0')
                throw new ValueError($"Cannot specify '{_group}' with 's'.");
            if (_sign != '\0')
                throw new ValueError("Sign not allowed in string format specifier");
            if (_alternate)
                throw new ValueError("Alternate form (#) not allowed in string format specifier");
            if (_positiveZero)
                throw new ValueError("Negative zero coercion (z) not allowed in string format specifier");
            if (_align == '=')
                throw new ValueError("'=' alignment not allowed in string format specifier");
            if (_precision >= 0 && _precision < PyRepr.CodePointLength(text))
            {
                int end = 0;
                int count = 0;
                foreach (Rune rune in text.EnumerateRunes())
                {
                    if (count++ == _precision)
                        break;
                    end += rune.Utf16SequenceLength;
                }
                text = text[..end];
            }
            return Pad(text, textual: true);
        }

        private string Integer(BigInteger value, string type)
        {
            if (_type is 'e' or 'E' or 'f' or 'F' or 'g' or 'G' or '%')
                return Float((double)value);
            if (_type is not ('\0' or 'd' or 'n' or 'b' or 'o' or 'x' or 'X' or 'c'))
                throw Unknown(type);
            if (_precision >= 0)
                throw new ValueError("Precision not allowed in integer format specifier");
            if (_positiveZero)
                throw new ValueError("Negative zero coercion (z) not allowed in integer format specifier");
            if (_type == 'c')
            {
                if (_sign != '\0')
                    throw new ValueError("Sign not allowed with integer format specifier 'c'");
                if (_alternate)
                    throw new ValueError("Alternate form (#) not allowed with integer format specifier 'c'");
                if (value < 0 || value >= 0x110000)
                    throw new OverflowError("%c arg not in range(0x110000)");
                string character = value >= 0xD800 && value <= 0xDFFF ? ((char)(int)value).ToString() : char.ConvertFromUtf32((int)value);
                return Pad(character);
            }
            int radix = _type switch { 'b' => 2, 'o' => 8, 'x' or 'X' => 16, _ => 10 };
            BigInteger magnitude = BigInteger.Abs(value);
            string digits;
            if (radix == 10)
                digits = magnitude.ToString(CultureInfo.InvariantCulture);
            else
            {
                StringBuilder reversed = new();
                string alphabet = _type == 'X' ? "0123456789ABCDEF" : "0123456789abcdef";
                do
                {
                    magnitude = BigInteger.DivRem(magnitude, radix, out BigInteger remainder);
                    reversed.Append(alphabet[(int)remainder]);
                }
                while (!magnitude.IsZero);
                char[] order = new char[reversed.Length];
                for (int i = 0; i < order.Length; i++)
                    order[i] = reversed[order.Length - 1 - i];
                digits = new string(order);
            }
            string sign = value.Sign < 0 ? "-" : PositiveSign();
            string prefix = _alternate && radix != 10 ? "0" + _type : "";
            if (_group != '\0')
                digits = Group(digits.AsSpan(), radix == 10 ? 3 : 4, sign.Length + prefix.Length, pad: true);
            return Pad(sign + prefix + digits, prefixLength: sign.Length + prefix.Length);
        }

        private string Float(double value)
        {
            string digits = GroupFloat(FloatDigits(value, _sign), value, pad: true);
            return Pad(digits, prefixLength: digits[0] is '+' or '-' or ' ' ? 1 : 0);
        }

        private string GroupFloat(string digits, double value, bool pad)
        {
            if (_group != '\0' && double.IsFinite(value))
            {
                int sign = digits[0] is '+' or '-' or ' ' ? 1 : 0;
                int fraction = digits.AsSpan().IndexOfAny(".eE%");
                if (fraction < 0)
                    fraction = digits.Length;
                digits = string.Concat(digits.AsSpan(0, sign),
                    Group(digits.AsSpan(sign, fraction - sign), 3, sign + digits.Length - fraction, pad),
                    digits.AsSpan(fraction));
            }
            return digits;
        }

        private string FloatDigits(double value, char sign, bool complexComponent = false)
        {
            if (_type is not ('\0' or 'e' or 'E' or 'f' or 'F' or 'g' or 'G' or 'n' or '%'))
                throw Unknown("float");
            if (_positiveZero && double.IsNegative(value) && (value == 0 || _type is 'f' or 'F' &&
                _precision is >= 0 and <= 15 && Math.Round(value, _precision) == 0))
                value = 0;
            if (_type == '\0' && _precision < 0)
            {
                string repr = NDPyObject.Str(value);
                if (complexComponent)
                {
                    if (repr.EndsWith(".0", StringComparison.Ordinal))
                        repr = _alternate ? repr[..^1] : repr[..^2];
                    else if (_alternate && double.IsFinite(value) && !repr.Contains('.'))
                    {
                        int exponentPosition = repr.AsSpan().IndexOfAny('e', 'E');
                        repr = exponentPosition < 0 ? repr + "." : repr.Insert(exponentPosition, ".");
                    }
                }
                return !repr.StartsWith('-') && sign is '+' or ' ' ? sign + repr : repr;
            }
            char code = _type switch { '\0' or 'n' => 'g', '%' => 'f', _ => _type };
            string format = "%" + (sign is '+' or ' ' ? sign.ToString() : "") + (_alternate ? "#" : "") + "." +
                (_precision < 0 ? 6 : _precision).ToString(CultureInfo.InvariantCulture) + code;
            string result = PrintfFormatter.Format(format, _type == '%' ? value * 100 : value, NPTypeCode.Double);
            if (_type == '\0' && !complexComponent && double.IsFinite(value) && result.AsSpan().IndexOfAny(".eE") < 0)
            {
                int integerDigits = result[0] is '+' or '-' or ' ' ? result.Length - 1 : result.Length;
                if (value == 0 || integerDigits < Math.Max(1, _precision))
                    return result + ".0";
                string exponent = "%" + (sign is '+' or ' ' ? sign.ToString() : "") + (_alternate ? "#" : "") + "." +
                    Math.Max(0, _precision - 1).ToString(CultureInfo.InvariantCulture) + "e";
                return PrintfFormatter.Format(exponent, value, NPTypeCode.Double);
            }
            return _type == '%' ? result + '%' : result;
        }

        private string ComplexNumber(Complex value)
        {
            if (_type is not ('\0' or 'e' or 'E' or 'f' or 'F' or 'g' or 'G' or 'n'))
                throw Unknown("complex");
            if (_fill.Value == '0')
                throw new ValueError("Zero padding is not allowed in complex format specifier");
            if (_align == '=')
                throw new ValueError("'=' alignment flag is not allowed in complex format specifier");
            if (_type == '\0' && _precision < 0 && _sign == '\0' && !_alternate && _group == '\0')
                return Pad(ArrayFormatter.PythonComplexRepr(value));
            bool defaultType = _type == '\0';
            bool omitReal = defaultType && value.Real == 0 && !double.IsNegative(value.Real);
            if (omitReal)
                return Pad(GroupFloat(FloatDigits(value.Imaginary, _sign, complexComponent: true), value.Imaginary, pad: false) + "j");
            string real = GroupFloat(FloatDigits(value.Real, _sign, complexComponent: true), value.Real, pad: false);
            string imaginary = GroupFloat(FloatDigits(value.Imaginary, '+', complexComponent: true), value.Imaginary, pad: false);
            return Pad(defaultType ? "(" + real + imaginary + "j)" : real + imaginary + "j");
        }

        private string Pad(string text, bool textual = false, int prefixLength = 0)
        {
            int padding = _width - PyRepr.CodePointLength(text);
            if (padding <= 0)
                return text;
            char alignment = _explicitAlign ? _align : textual ? '<' : _zeroPad ? '=' : '>';
            return alignment switch
            {
                '<' => text + RepeatedFill(padding),
                '^' => RepeatedFill(padding / 2) + text + RepeatedFill(padding - padding / 2),
                '=' => text[..prefixLength] + RepeatedFill(padding) + text[prefixLength..],
                _ => RepeatedFill(padding) + text,
            };
        }

        private string RepeatedFill(int count)
        {
            if (_fill.IsBmp)
                return new string((char)_fill.Value, count);
            return string.Create(checked(2 * count), _fill, static (span, fill) =>
            {
                for (int i = 0; i < span.Length; i += 2)
                    fill.EncodeToUtf16(span[i..]);
            });
        }

        private string Group(ReadOnlySpan<char> digits, int spacing, int suffixAndPrefix, bool pad)
        {
            int length = digits.Length;
            if (pad && _fill.Value == '0' && (_explicitAlign ? _align == '=' : _zeroPad))
            {
                int required = _width - suffixAndPrefix;
                if (required > 0)
                    length = Math.Max(length, required - (required - 1) / (spacing + 1));
            }
            int zeros = length - digits.Length;
            StringBuilder output = new(length + length / spacing);
            for (int i = 0; i < length; i++)
            {
                if (i > 0 && (length - i) % spacing == 0)
                    output.Append(_group);
                output.Append(i < zeros ? '0' : digits[i - zeros]);
            }
            return output.ToString();
        }

        private string PositiveSign() => _sign is '+' or ' ' ? _sign.ToString() : "";
        private ValueError Unknown(string type) => new($"Unknown format code {PyRepr.Str(_type.ToString())} for object of type '{type}'");
        private static bool IsAlignment(char c) => c is '<' or '>' or '^' or '=';

        private static int ReadNumber(string text, ref int index)
        {
            int start = index;
            while (index < text.Length && char.IsAsciiDigit(text[index]))
                index++;
            if (start == index)
                return 0;
            if (!int.TryParse(text.AsSpan(start, index - start), NumberStyles.None, CultureInfo.InvariantCulture, out int result))
                throw new ValueError("Too many decimal digits in format string");
            return result;
        }
    }
}
