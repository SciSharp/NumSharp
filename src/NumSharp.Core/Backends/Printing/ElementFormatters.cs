using System;
using System.Collections.Generic;
using System.Globalization;
using System.Numerics;
using NumSharp.Backends;

namespace NumSharp.Backends.Printing
{
    /// <summary>
    ///     Formats a single array element to its aligned string, mirroring the per-dtype formatter
    ///     classes in <c>numpy/_core/arrayprint.py</c> (BoolFormat, IntegerFormat, FloatingFormat,
    ///     ComplexFloatingFormat).
    /// </summary>
    internal interface IElementFormatter
    {
        string Format(object value);

        string FormatAt(UnmanagedStorage storage, long offset) => Format(storage.ElementAtResolvedOffset(offset));
    }

    /// <summary>Port of NumPy's <c>BoolFormat</c>.</summary>
    /// <summary>
    ///     NumPy's <c>'numpystr'</c> formatter (<c>arrayprint.repr_format</c>) for the fixed-width string dtypes: each
    ///     element is Python's <c>repr()</c> of the <c>str</c> / <c>bytes</c> scalar — quoted and escaped
    ///     (<see cref="PyRepr"/>), and NEVER padded, because NumPy does not align string columns (<c>['a' 'bbb']</c>).
    /// </summary>
    internal sealed class StringReprFormat : IElementFormatter
    {
        /// <summary>Formats one element as NumPy prints it inside an array.</summary>
        /// <param name="value">The element as the string storage reads it: a <see cref="string"/> for <c>U</c>, a
        ///     <see cref="T:byte[]"/> for <c>S</c> (trailing NULs already stripped, as NumPy's scalar strips them).</param>
        /// <returns><c>'text'</c> for <c>U</c>, <c>b'bytes'</c> for <c>S</c>.</returns>
        public string Format(object value) => value is byte[] bytes ? PyRepr.Bytes(bytes) : PyRepr.Str((string)value);
    }

    /// <summary>
    ///     The element formatter of a <c>numpy.char.chararray</c> with one or more axes: NumPy's <c>_formatArray</c> reads
    ///     each element through <c>chararray.__getitem__</c>, so a <c>str</c> / <c>bytes</c> element is printed with its
    ///     trailing whitespace stripped (<c>chararray(['a', ' b'], dtype='&lt;U2')</c> for <c>['a\t', ' b']</c>). The line
    ///     wrapping then measures the stripped texts, as NumPy's does.
    /// </summary>
    internal sealed class StrippedTextReprFormat : IElementFormatter
    {
        /// <summary>The formatter of the unstripped data (<see cref="StringReprFormat"/>).</summary>
        private readonly IElementFormatter _inner;

        /// <summary>Wraps the formatter NumPy builds over the array's plain data.</summary>
        /// <param name="inner">The formatter that prints one (stripped) element.</param>
        internal StrippedTextReprFormat(IElementFormatter inner) => _inner = inner;

        /// <summary>Formats one element as <c>chararray.__getitem__</c> returns it.</summary>
        /// <param name="value">The element as the string storage reads it (<see cref="string"/> for <c>U</c>, <c>byte[]</c>
        ///     for <c>S</c>, trailing NULs already stripped).</param>
        /// <returns>The stripped value's repr.</returns>
        public string Format(object value) => _inner.Format(NDCharArray.StripValue(value));
    }

    /// <summary>
    ///     NumPy's <c>numpystr</c> formatter for a NEP 55 <c>StringDType</c> array: <c>repr()</c> of each element OBJECT, never
    ///     padded - a text prints quoted with CPython's escapes (<c>'a'</c>, <c>"a'b"</c>, <c>'e\nf'</c>), an NA element prints
    ///     the repr of the descriptor's NA object (<c>None</c>, <c>nan</c>, <c>'NA'</c>).
    /// </summary>
    internal sealed class VStringReprFormat : IElementFormatter
    {
        /// <summary>Formats one element as NumPy prints it inside an array.</summary>
        /// <param name="value">The element as the StringDType storage reads it: a <see cref="string"/>, or the NA object.</param>
        /// <returns>The element's repr.</returns>
        public string Format(object value) => Strings.NDPyObject.Repr(value);
    }

    internal sealed class BoolFormat : IElementFormatter
    {
        private readonly string _true;

        // add an extra space so " True" and "False" align, except in 0d arrays.
        public BoolFormat(int rank) => _true = rank != 0 ? " True" : "True";

        public string Format(object value) => Convert.ToBoolean(value) ? _true : "False";
    }

    /// <summary>Port of NumPy's <c>IntegerFormat</c>.</summary>
    internal sealed class IntegerFormat : IElementFormatter
    {
        private static readonly CultureInfo CI = CultureInfo.InvariantCulture;
        private readonly char _sign;
        private readonly int _width;

        public IntegerFormat(IEnumerable<object> values, char sign)
        {
            int positiveWidth = 0;
            int negativeWidth = 0;
            Span<char> text = stackalloc char[20];
            foreach (object value in values)
            {
                if (value is ulong unsigned)
                {
                    unsigned.TryFormat(text, out int length, provider: CI);
                    positiveWidth = Math.Max(positiveWidth, length);
                    continue;
                }
                long signed = value is char character ? character : Convert.ToInt64(value, CI);
                signed.TryFormat(text, out int width, provider: CI);
                if (signed < 0)
                    negativeWidth = Math.Max(negativeWidth, width);
                else
                    positiveWidth = Math.Max(positiveWidth, width);
            }
            _sign = sign == ' ' && negativeWidth != 0 ? '-' : sign;
            if (positiveWidth > 0 && _sign is '+' or ' ')
                positiveWidth++;
            _width = Math.Max(negativeWidth, positiveWidth);
        }

        public string Format(object value) => SignedString(value).PadLeft(_width);

        private string SignedString(object value)
        {
            string s = DecimalString(value);
            if (s[0] == '-')
                return s; // negative already carries its sign
            return _sign switch
            {
                '+' => "+" + s,
                ' ' => " " + s,
                _ => s
            };
        }

        // Plain base-10 string of an integer-like boxed value (no overflow on long.MinValue / UInt64).
        internal static string DecimalString(object value) => value switch
        {
            sbyte x => x.ToString(CI),
            byte x => x.ToString(CI),
            short x => x.ToString(CI),
            ushort x => x.ToString(CI),
            int x => x.ToString(CI),
            uint x => x.ToString(CI),
            long x => x.ToString(CI),
            ulong x => x.ToString(CI),
            char x => ((int)x).ToString(CI),
            bool x => x ? "1" : "0",
            _ => Convert.ToInt64(value, CI).ToString(CI)
        };
    }

    /// <summary>Port of NumPy's <c>FloatingFormat</c> (the two-pass <c>fillFormat</c> column sizer).</summary>
    internal sealed class FloatingFormat : IElementFormatter
    {
        private readonly FloatKind _kind;
        private readonly bool _signPlus;
        private readonly char _sign;
        private readonly PrintOptions _opts;

        private bool _expFormat;
        private int _padLeft;
        private int _padRight;
        private int _expSize;
        private int _precision;
        private int _minDigits;
        private bool _unique;
        private TrimMode _trim;

        public FloatingFormat(IEnumerable<object> values, FloatKind kind, int finfoPrecision,
            PrintOptions opts, char sign)
            : this(FloatBits(values, kind), kind, finfoPrecision, opts, sign)
        {
        }

        internal FloatingFormat(IEnumerable<ulong> values, FloatKind kind, int finfoPrecision, PrintOptions opts, char sign)
        {
            _kind = kind;
            _opts = opts;
            _sign = sign;
            _signPlus = sign == '+';

            if (opts.floatmode == "unique")
                _precision = -1;
            else
                _precision = opts.precision;

            FillFormat(values, finfoPrecision);
        }

        private double NativeRatio(double maxAbs, double minAbs) => _kind switch
        {
            // numpy float32/float16 divide by upcasting to float, dividing, then (for half) narrowing.
            FloatKind.Single => (float)maxAbs / (float)minAbs,
            FloatKind.Half => (double)(Half)((float)maxAbs / (float)minAbs),
            _ => maxAbs / minAbs
        };

        private double AsDouble(ulong bits) => _kind switch
        {
            FloatKind.Half => (double)BitConverter.UInt16BitsToHalf((ushort)bits),
            FloatKind.Single => BitConverter.UInt32BitsToSingle((uint)bits),
            _ => BitConverter.UInt64BitsToDouble(bits),
        };

        private static IEnumerable<ulong> FloatBits(IEnumerable<object> values, FloatKind kind)
        {
            foreach (object value in values)
                yield return GetBits(value, kind);
        }

        private static ulong GetBits(object value, FloatKind kind) => kind switch
        {
            FloatKind.Half => BitConverter.HalfToUInt16Bits((Half)value),
            FloatKind.Single => BitConverter.SingleToUInt32Bits((float)value),
            _ => BitConverter.DoubleToUInt64Bits(Convert.ToDouble(value, CultureInfo.InvariantCulture)),
        };

        private void FillFormat(IEnumerable<ulong> data, int finfoPrecision)
        {
            bool anyFinite = false;
            bool anyNonFinite = false;
            double maxAbs = double.NegativeInfinity, minAbs = double.PositiveInfinity;
            bool anyNonZero = false;
            bool anyNegInf = false;
            bool anyNegSign = false;

            foreach (ulong bits in data)
            {
                double d = AsDouble(bits);
                if (double.IsFinite(d))
                {
                    anyFinite = true;
                    if (double.IsNegative(d))
                        anyNegSign = true;
                    if (d != 0.0)
                    {
                        double a = Math.Abs(d);
                        anyNonZero = true;
                        if (a > maxAbs) maxAbs = a;
                        if (a < minAbs) minAbs = a;
                    }
                }
                else
                {
                    anyNonFinite = true;
                    anyNegInf |= double.IsNegativeInfinity(d);
                }
            }

            // pass 1: exponential vs positional
            if (anyNonZero)
            {
                double expCutoff = _opts.legacy <= 202 ? 1e8 : Math.Pow(10.0, Math.Min(8, finfoPrecision));
                // NumPy computes max/min in the array's native float precision (np.max/np.min return
                // the native dtype and the division happens at that precision), so the ratio must be
                // evaluated there too — float16/float32 ratios differ from the double ratio at the
                // 1000 boundary.
                if (maxAbs >= expCutoff ||
                    (!_opts.suppress && (minAbs < 0.0001 || NativeRatio(maxAbs, minAbs) > 1000.0)))
                {
                    _expFormat = true;
                }
            }

            if (!anyFinite)
            {
                _padLeft = 0;
                _padRight = 0;
                _trim = TrimMode.Zeros;
                _expSize = -1;
                _unique = true;
                _minDigits = -1;
            }
            else if (_expFormat)
            {
                FillExponential(data);
            }
            else
            {
                FillPositional(data);
            }

            // legacy > 113: account for sign == ' ' by adding one to pad_left when no negatives.
            if (_sign == ' ' && !anyNegSign)
                _padLeft += 1;

            // non-finite values may need wider pad_left so nan/inf fit the field.
            if (anyNonFinite)
            {
                bool neginf = _sign != '-' || anyNegInf;
                int offset = _padRight + 1; // +1 for decimal point
                _padLeft = Math.Max(_padLeft,
                    Math.Max(_opts.nanstr.Length - offset,
                        _opts.infstr.Length + (neginf ? 1 : 0) - offset));
            }
        }

        private void FillPositional(IEnumerable<ulong> data)
        {
            var trim = TrimMode.Zeros;
            bool unique = true;
            if (_opts.floatmode == "fixed")
            {
                trim = TrimMode.Keep;
                unique = false;
            }

            int padLeft = 0, padRight = 0;
            Dragon4Options measure = FloatPrintOptions(scientific: false, _precision, -1, unique, trim, -1, -1, -1);
            foreach (ulong bits in data)
            {
                if (!double.IsFinite(AsDouble(bits)))
                    continue;
                ReadOnlySpan<char> s = Dragon4.PrintSpan(bits, _kind, measure);
                int dot = s.IndexOf('.');
                int left = dot >= 0 ? dot : s.Length;
                if (_opts.legacy <= 113 && s[0] is '-' or '+')
                    left--;
                padLeft = Math.Max(padLeft, left);
                padRight = Math.Max(padRight, dot >= 0 ? s.Length - dot - 1 : 0);
            }

            _padLeft = _opts.legacy <= 113 ? padLeft + 1 : padLeft;
            _padRight = padRight;
            _expSize = -1;
            _unique = unique;

            if (_opts.floatmode == "fixed" || _opts.floatmode == "maxprec_equal")
            {
                _precision = _minDigits = _padRight;
                _trim = TrimMode.Keep;
            }
            else
            {
                _trim = TrimMode.Zeros;
                _minDigits = 0;
            }
        }

        private void FillExponential(IEnumerable<ulong> data)
        {
            var trim = TrimMode.Zeros;
            bool unique = true;
            if (_opts.floatmode == "fixed" || _opts.legacy <= 113)
            {
                trim = TrimMode.Keep;
                unique = false;
            }

            int padLeft = 0, fracMax = 0, expSize = 0;
            Dragon4Options measure = FloatPrintOptions(scientific: true, _precision, -1, unique, trim, -1, -1, -1);
            foreach (ulong bits in data)
            {
                if (!double.IsFinite(AsDouble(bits)))
                    continue;
                ReadOnlySpan<char> s = Dragon4.PrintSpan(bits, _kind, measure);
                int e = s.IndexOf('e');
                int dot = s[..e].IndexOf('.');
                padLeft = Math.Max(padLeft, dot >= 0 ? dot : e);
                fracMax = Math.Max(fracMax, dot >= 0 ? e - dot - 1 : 0);
                expSize = Math.Max(expSize, s.Length - e - 2);
            }

            _expSize = expSize;
            _trim = TrimMode.Keep;
            _precision = fracMax;
            _minDigits = fracMax;
            _unique = unique;
            _padLeft = _opts.legacy <= 113 ? 3 : padLeft;
            _padRight = _expSize + 2 + _precision;
        }

        public string Format(object value)
        {
            ulong bits = GetBits(value, _kind);
            double d = AsDouble(bits);

            if (!double.IsFinite(d))
            {
                string ret;
                if (double.IsNaN(d))
                {
                    string s = _sign == '+' ? "+" : "";
                    ret = s + _opts.nanstr;
                }
                else
                {
                    string s = d < 0 ? "-" : (_sign == '+' ? "+" : "");
                    ret = s + _opts.infstr;
                }

                int field = _padLeft + _padRight + 1;
                int deficit = field - ret.Length;
                return deficit > 0 ? new string(' ', deficit) + ret : ret;
            }

            return Dragon4.Print(bits, _kind, FloatPrintOptions(_expFormat, _precision, _minDigits, _unique,
                _trim, _padLeft, _padRight, _expSize));
        }

        private Dragon4Options FloatPrintOptions(bool scientific, int precision, int minimum, bool unique, TrimMode trim,
            int left, int right, int exponent)
            => new(scientific, unique ? DigitMode.Unique : DigitMode.Exact,
                scientific ? CutoffMode.TotalLength : CutoffMode.FractionLength,
                precision, minimum, _signPlus, trim, left, right, exponent);
    }

    /// <summary>Port of NumPy's <c>ComplexFloatingFormat</c>.</summary>
    internal sealed class ComplexFloatingFormat : IElementFormatter
    {
        private readonly FloatingFormat _real;
        private readonly FloatingFormat _imag;
        private readonly bool _single;

        public ComplexFloatingFormat(IEnumerable<object> values, PrintOptions opts, char sign, bool single = false)
        {
            _single = single;
            FloatKind kind = single ? FloatKind.Single : FloatKind.Double;
            int precision = single ? 6 : 15;
            _real = new FloatingFormat(Components(values, imaginary: false), kind, precision, opts, sign);
            _imag = new FloatingFormat(Components(values, imaginary: true), kind, precision, opts, '+');
        }

        internal ComplexFloatingFormat(IEnumerable<ulong> real, IEnumerable<ulong> imaginary,
            PrintOptions opts, char sign, bool single)
        {
            _single = single;
            FloatKind kind = single ? FloatKind.Single : FloatKind.Double;
            int precision = single ? 6 : 15;
            _real = new FloatingFormat(real, kind, precision, opts, sign);
            _imag = new FloatingFormat(imaginary, kind, precision, opts, '+');
        }

        private IEnumerable<object> Components(IEnumerable<object> values, bool imaginary)
        {
            foreach (object value in values)
            {
                if (_single)
                {
                    Complex64 complex = (Complex64)value;
                    yield return imaginary ? complex.Imaginary : complex.Real;
                }
                else
                {
                    Complex complex = (Complex)value;
                    yield return imaginary ? complex.Imaginary : complex.Real;
                }
            }
        }

        private void GetComponents(object value, out object real, out object imaginary)
        {
            if (_single)
            {
                Complex64 z = (Complex64)value;
                real = z.Real;
                imaginary = z.Imaginary;
            }
            else
            {
                Complex z = (Complex)value;
                real = z.Real;
                imaginary = z.Imaginary;
            }
        }

        public string Format(object value)
        {
            GetComponents(value, out object real, out object imaginary);
            string r = _real.Format(real);
            string i = _imag.Format(imaginary);

            // insert 'j' just before the trailing whitespace of the imaginary part.
            int sp = i.Length;
            while (sp > 0 && i[sp - 1] == ' ')
                sp--;
            i = i.Substring(0, sp) + "j" + i.Substring(sp);

            return r + i;
        }
    }
}
