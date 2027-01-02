using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;

namespace NumSharp.Tests.Backends.Strings
{
    /// <summary>
    ///     Pins NumSharp's text → decimal conversion (decimal has no NumPy analog): <c>float()</c>'s grammar and error
    ///     texts, but the text's EXACT decimal - the value <see cref="decimal.Parse(string, NumberStyles, IFormatProvider)"/>
    ///     gives it, digits, scale and the sign of zero included - on every route: <c>astype</c> of str / bytes /
    ///     StringDType, <c>np.array(texts, dtype)</c>, element stores, the scalar <c>(decimal)</c> cast and the
    ///     <c>(decimal[])</c> casts. The owner's decision of 2026-12-16 ("Fix astype too").
    /// </summary>
    /// <remarks>
    ///     Before, the decimal target rode the float family and went through a double, then the double's exact binary
    ///     expansion: <c>"0.3"</c> was <c>0.2999999999999999888977697537</c>, <c>"1.50"</c> lost its scale, and
    ///     <see cref="decimal.MaxValue"/>'s text raised OverflowException. What a decimal cannot hold keeps the float →
    ///     decimal cast's answer, 0: the words inf / nan and a magnitude past <see cref="decimal.MaxValue"/>.
    /// </remarks>
    [TestClass]
    public class TextToDecimalExactTests
    {
        /// <summary>decimal.Parse's bits for a text, or 0's when it overflows (the cast's out-of-range rule).</summary>
        /// <param name="text">A text <c>float()</c> accepts (finite, no underscores, no surrounding whitespace).</param>
        /// <returns>The expected decimal.</returns>
        private static decimal Expected(string text)
            => decimal.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out decimal v) ? v : 0m;

        /// <summary>Asserts two decimals are the same bits: value, scale and sign of zero.</summary>
        /// <param name="actual">The parsed value.</param>
        /// <param name="expected">The expected value.</param>
        /// <param name="because">The case, for the failure text.</param>
        /// <exception cref="AssertFailedException">The bits differ.</exception>
        private static void SameBits(decimal actual, decimal expected, string because)
            => decimal.GetBits(actual).Should().Equal(decimal.GetBits(expected),
                $"{because}: got {actual.ToString(CultureInfo.InvariantCulture)}, expected {expected.ToString(CultureInfo.InvariantCulture)}");

        /// <summary>
        ///     <c>"0.3"</c> is 0.3 exactly on every text → decimal route - not the double's
        ///     <c>0.2999999999999999888977697537</c> - and <see cref="decimal.MaxValue"/>'s text is
        ///     <see cref="decimal.MaxValue"/>, not an OverflowException.
        /// </summary>
        /// <exception cref="AssertFailedException">A route reads a different value.</exception>
        [TestMethod]
        public void EveryRoute_ReadsTheExactDecimal()
        {
            string max = "79228162514264337593543950335";
            var expected = new[] { 0.3m, decimal.MaxValue };
            var texts = new[] { "0.3", max };

            np.array(texts).astype(typeof(decimal)).ToArray<decimal>().Should().Equal(expected, "U astype");
            np.array(texts, "S29").astype(typeof(decimal)).ToArray<decimal>().Should().Equal(expected, "S astype");
            np.array(texts.Cast<object>().ToArray(), np.dtypes.StringDType()).astype(typeof(decimal)).ToArray<decimal>()
                .Should().Equal(expected, "StringDType astype");
            np.array(texts, typeof(decimal)).ToArray<decimal>().Should().Equal(expected, "np.array(texts, decimal)");
            ((decimal[])np.array(texts)).Should().Equal(expected, "(decimal[]) cast");

            var store = np.zeros(new Shape(2), typeof(decimal));
            store[0] = "0.3";
            store[1] = max;
            store.ToArray<decimal>().Should().Equal(expected, "element store");

            ((decimal)np.array("0.3")).Should().Be(0.3m, "scalar cast");
            ((decimal)np.array(max)).Should().Be(decimal.MaxValue, "scalar cast of the max");
            ((decimal)np.array("0.3", "S3")).Should().Be(0.3m, "scalar cast of a bytes array (its element is a byte[])");
            ((decimal)np.array(new object[] { "0.3" }, np.dtypes.StringDType())[0]).Should().Be(0.3m, "scalar cast of a StringDType array");
        }

        /// <summary>
        ///     Texts longer than the general parser's 256-character stack buffer - long fractions that round, long integers
        ///     that overflow to 0, long mantissas an exponent scales back into range, trailing zeros, underscores and
        ///     surrounding spaces - parse exactly as decimal.Parse on every source (str, bytes, StringDType), on both sides
        ///     of the buffer's edge: past it the run is widened into a heap buffer instead.
        /// </summary>
        /// <exception cref="AssertFailedException">A long text's bits differ from decimal.Parse's.</exception>
        [TestMethod]
        public void LongTexts_PastTheStackBuffer_AreDecimalParses()
        {
            var rng = new System.Random(1216);   // System's: inside NumSharp.Tests, Random names a namespace
            string Digits(int n)
            {
                var chars = new char[n];
                for (int k = 0; k < n; k++)
                    chars[k] = (char)('0' + (k == 0 ? 1 + rng.Next(9) : rng.Next(10)));   // no leading zero
                return new string(chars);
            }

            // (text, the text decimal.Parse reads: underscores and spaces are the grammar's, not the number's)
            var cases = new List<(string Text, string Number)>();
            foreach (int length in new[] { 255, 256, 257, 300, 1000, 5000 })
            {
                string fraction = "0." + Digits(length - 2);
                string integer = Digits(length);
                string scaled = "1" + new string('0', length - 6) + "e-" + (length - 16).ToString("D3", CultureInfo.InvariantCulture);
                string zeros = "1." + new string('0', length - 2);
                string negative = "-" + Digits(length - 1).Insert(10, ".");
                cases.AddRange(new[] { (fraction, fraction), (integer, integer), (scaled, scaled), (zeros, zeros), (negative, negative) });
            }
            string grouped = string.Join("_", Enumerable.Range(0, 100).Select(_ => Digits(3)).ToArray()).Insert(0, "0.");
            cases.Add((grouped, grouped.Replace("_", "")));
            string padded = "   " + "0." + Digits(400) + "   ";
            cases.Add((padded, padded.Trim()));
            // Guards: the lengths straddle the stack buffer, so both of SlowDecimal's buffers run.
            cases.Should().Contain(c => c.Number.Length == 256).And.Contain(c => c.Number.Length == 257);

            string[] texts = cases.Select(c => c.Text).ToArray();
            int width = texts.Max(t => t.Length);
            var sources = new (string Name, NDArray Array)[]
            {
                ("str", np.array(texts)),
                ("bytes", np.array(texts, "S" + width.ToString(CultureInfo.InvariantCulture))),
                ("StringDType", np.array(texts.Cast<object>().ToArray(), np.dtypes.StringDType())),
            };
            foreach (var (name, array) in sources)
            {
                decimal[] parsed = array.astype(typeof(decimal)).ToArray<decimal>();
                for (int i = 0; i < cases.Count; i++)
                    SameBits(parsed[i], Expected(cases[i].Number), $"{name} text of {cases[i].Text.Length} characters");
            }
        }

        /// <summary>
        ///     Over a deterministic corpus that walks both of the parser's routes - the one-pass fast path (up to 19
        ///     significant digits, scale 0 to 28, small powers) and decimal.Parse's general case (more digits, rounding,
        ///     large exponents) - every text's decimal is decimal.Parse's, bit for bit.
        /// </summary>
        /// <exception cref="AssertFailedException">A text's bits differ from decimal.Parse's.</exception>
        [TestMethod]
        public void Corpus_MatchesDecimalParse_BitForBit()
        {
            var texts = new List<string>
            {
                "0", "-0", "+0", "0.0", "-0.0", "0.000", ".5", "5.", "-.5", "+5.", "1.50", "1.50e1", "1.5e1", "12e3", "0e5",
                "-0e5", "0.0e2", "0.000e-30", "1e-28", "1e28", "1e-29", "0.5e-28", "1.5e-28", "2.5e-28", "1e19", "1e20",
                "18446744073709551615", "18446744073709551616", "9999999999999999999", "99999999999999999999",
                "1234567890123456789", "12345678901234567890", "0.0000000000000000000000000001",
                "0.00000000000000000000000000005", "0.00000000000000000000000000015", "1.23456789012345678901234567891",
                "123456789012345678901234567890e-2", "79228162514264337593543950335", "79228162514264337593543950335.4",
                "79228162514264337593543950335.5", "-79228162514264337593543950335", "79228162514264337593543950336",
                "7.9228162514264337593543950335e28", "1e29", "1E+5", "1e-99999", "1e100001", "000123.4500", "1e0", "1e-0",
            };
            // Generated texts: every digit count from 1 to 31, the point at every position, and a spread of exponents.
            var rng = new System.Random(20261216);   // System's: inside NumSharp.Tests, Random names a namespace
            for (int digits = 1; digits <= 31; digits++)
            {
                for (int k = 0; k < 12; k++)
                {
                    var chars = new char[digits];
                    for (int i = 0; i < digits; i++)
                        chars[i] = (char)('0' + rng.Next(10));
                    string body = new string(chars);
                    int point = rng.Next(digits + 1);
                    string number = point == digits ? body : body.Substring(0, point) + "." + body.Substring(point);
                    if (rng.Next(3) == 0)
                        number += "e" + (rng.Next(61) - 30).ToString(CultureInfo.InvariantCulture);
                    if (rng.Next(2) == 0)
                        number = "-" + number;
                    texts.Add(number);
                }
            }

            decimal[] parsed = np.array(texts.ToArray()).astype(typeof(decimal)).ToArray<decimal>();
            for (int i = 0; i < texts.Count; i++)
                SameBits(parsed[i], Expected(texts[i]), $"\"{texts[i]}\"");
        }

        /// <summary>
        ///     The decimal family accepts exactly what <c>float()</c> accepts and refuses the rest with <c>float()</c>'s
        ///     ValueError text: surrounding whitespace, valid underscores, the words; no doubled or edge underscore, no lone
        ///     sign, point or exponent, no second point, no base prefix, no inner space.
        /// </summary>
        /// <exception cref="AssertFailedException">decimal and float64 disagree on a text, or the errors differ.</exception>
        [TestMethod]
        public void Grammar_IsFloats()
        {
            string[] texts =
            {
                " 1.5 ", "\t2\n", "1_000.5", "1_0e1_0", "1__0", "_1", "1_", "1._5", "1e", "e5", ".", "+", "-", "", "  ",
                "inf", "-inf", "Infinity", "nan", "-NaN", "infinit", "1.5.2", "0x10", "1 2", "1,5", "++1", "1e+", "1e5.5",
            };
            foreach (string t in texts)
            {
                string floatError = Error(() => np.array(new[] { t }).astype(typeof(double)));
                string decimalError = Error(() => np.array(new[] { t }).astype(typeof(decimal)));
                decimalError.Should().Be(floatError, $"\"{t}\" must be accepted or refused as float() does");
            }

            static string Error(Action act)
            {
                try
                {
                    act();
                    return "ok";
                }
                catch (ValueError e)
                {
                    return e.Message;
                }
            }
        }

        /// <summary>
        ///     The words inf / infinity / nan (any case and sign) and every magnitude past <see cref="decimal.MaxValue"/>
        ///     (after rounding) are the float → decimal cast's 0, consistently: 2^96, the first integer past the max, used to
        ///     raise OverflowException while 1e30 gave 0. Mantissas whose power of ten wraps the parser's 128-bit
        ///     accumulator back below 2^96 are 0 too (positive zero, whatever the text's sign: decimal.Parse's overflow).
        /// </summary>
        /// <exception cref="AssertFailedException">A non-finite or out-of-range text is not 0.</exception>
        [TestMethod]
        public void NonFiniteAndOutOfRange_AreZero()
        {
            string[] zeros =
            {
                "inf", "-inf", "INF", "Infinity", "-infinity", "nan", "-nan", "NaN", "1e30", "-1e30", "1e29",
                "79228162514264337593543950336", "7.9228162514264337593543950336e28", "79228162514264337593543950335.5",
                "1e100001",
            };
            np.array(zeros).astype(typeof(decimal)).ToArray<decimal>().Should().AllSatisfy(v => v.Should().Be(0m));

            // Mantissas whose power of ten wraps a UInt128 to a value below 2^96 - built as m = t * 5^-k (mod 2^(128-k)),
            // so (m * 10^k) mod 2^128 = t * 2^k: a parser that checked the 96-bit bound only after the multiplies would
            // read 1373540178634609812812467773e28 as 3489660928 instead of out of range. Random texts reach such a value
            // once in about 2^32, so they are listed here.
            string[] wrapping = { "1373540178634609812812467773e28", "97722898506576817009409856994e28", "45777872193394572720815083067e20", "-2747080357269219625624935546e28" };
            decimal[] wrapped = np.array(wrapping).astype(typeof(decimal)).ToArray<decimal>();
            for (int i = 0; i < wrapping.Length; i++)
                SameBits(wrapped[i], 0m, $"\"{wrapping[i]}\" is past decimal.MaxValue");

            np.array(new[] { "79228162514264337593543950335.4", "-79228162514264337593543950335" }).astype(typeof(decimal))
                .ToArray<decimal>().Should().Equal(decimal.MaxValue, decimal.MinValue);
        }

        /// <summary>
        ///     Scale and the sign of zero are kept, as decimal.Parse keeps them, so a decimal's own text parses back to the
        ///     same bits; past 28 fraction digits the value rounds half to even.
        /// </summary>
        /// <exception cref="AssertFailedException">A scale, a sign or a rounding differs.</exception>
        [TestMethod]
        public void ScaleSignAndRounding_AreDecimalParses()
        {
            decimal[] v = np.array(new[] { "1.50", "1.50e1", "-0.0", "000123.4500", "0.5e-28", "1.5e-28", "2.5e-28", "1e-30" })
                .astype(typeof(decimal)).ToArray<decimal>();
            v[0].ToString(CultureInfo.InvariantCulture).Should().Be("1.50");
            v[1].ToString(CultureInfo.InvariantCulture).Should().Be("15.0");
            decimal.GetBits(v[2]).Should().Equal(new[] { 0, 0, 0, unchecked((int)0x80010000) }, "-0.0 keeps its sign bit and scale 1");
            v[3].ToString(CultureInfo.InvariantCulture).Should().Be("123.4500");
            v[4].Should().Be(0m, "half of 1e-28 rounds to the even 0");
            v[5].Should().Be(2e-28m, "1.5e-28 rounds half to even, to 2e-28");
            v[6].Should().Be(2e-28m, "2.5e-28 rounds half to even, to 2e-28");
            v[7].Should().Be(0m, "below the resolution");
        }

        /// <summary>
        ///     A decimal's exact text (the <c>(string[])</c> cast) parses back to the same bits on every route, scale
        ///     included - the round trip astype's float text could not make.
        /// </summary>
        /// <exception cref="AssertFailedException">A value does not survive the round trip.</exception>
        [TestMethod]
        public void ExactText_RoundTrips()
        {
            decimal[] values = { decimal.MaxValue, decimal.MinValue, 1.50m, 0.0001m, 1e-28m, 12345678901234567890.123m, 0.3m, 0.000m };
            string[] text = (string[])np.array(values);
            text.Should().Equal("79228162514264337593543950335", "-79228162514264337593543950335", "1.50", "0.0001",
                "0.0000000000000000000000000001", "12345678901234567890.123", "0.3", "0.000");
            decimal[] back = (decimal[])np.array(text);
            for (int i = 0; i < values.Length; i++)
                SameBits(back[i], values[i], text[i]);
        }

        /// <summary>
        ///     Unicode decimal digits and Unicode whitespace in a str element take CPython's rewrite before the grammar,
        ///     as for float: Arabic-Indic and fullwidth digits are digits, an EM SPACE around the number is whitespace.
        /// </summary>
        /// <exception cref="AssertFailedException">A rewritten text parses differently.</exception>
        [TestMethod]
        public void UnicodeDigitsAndSpaces_AreRewrittenFirst()
        {
            string arabic = "١٢.٥";          // ARABIC-INDIC ONE, TWO, '.', FIVE
            string fullwidth = "３.１４";        // FULLWIDTH THREE '.' ONE FOUR
            string spaced = " " + "7.25" + " ";    // EM SPACE on both sides
            // Guards: an editor or tool that normalized these to ASCII look-alikes would make the test pass vacuously.
            ((int)arabic[0]).Should().Be(0x0661);
            ((int)fullwidth[0]).Should().Be(0xFF13);
            ((int)spaced[0]).Should().Be(0x2003);
            np.array(new[] { arabic, fullwidth, spaced }).astype(typeof(decimal)).ToArray<decimal>()
                .Should().Equal(12.5m, 3.14m, 7.25m);
        }

        /// <summary>
        ///     The refusals quote the text as float()'s do for each source: an array element as NumPy's scalar
        ///     (<c>np.str_('…')</c> / <c>np.bytes_(b'…')</c>), a stored or scalar-converted Python str as <c>'…'</c>; a
        ///     StringDType missing value is the missing-data ValueError.
        /// </summary>
        /// <exception cref="AssertFailedException">An error type or text differs.</exception>
        [TestMethod]
        public void Refusals_AreFloats()
        {
            new Action(() => np.array(new[] { "abc" }).astype(typeof(decimal))).Should().Throw<ValueError>()
                .WithMessage("could not convert string to float: np.str_('abc')");
            new Action(() => np.array(new[] { "abc" }, "S3").astype(typeof(decimal))).Should().Throw<ValueError>()
                .WithMessage("could not convert string to float: np.bytes_(b'abc')");
            new Action(() => { var a = np.zeros(new Shape(1), typeof(decimal)); a[0] = "abc"; }).Should().Throw<ValueError>()
                .WithMessage("could not convert string to float: 'abc'");
            new Action(() => _ = (decimal)np.array("abc")).Should().Throw<ValueError>()
                .WithMessage("could not convert string to float: 'abc'");
            // NumPy 2.4.2: float(np.array(b'abc', dtype='S3')) quotes a Python bytes; a StringDType element is a Python str.
            new Action(() => _ = (decimal)np.array("abc", "S3")).Should().Throw<ValueError>()
                .WithMessage("could not convert string to float: b'abc'");
            new Action(() => np.array(new object[] { "abc" }, np.dtypes.StringDType()).astype(typeof(decimal))).Should().Throw<ValueError>()
                .WithMessage("could not convert string to float: 'abc'");
            new Action(() => np.array(new object[] { "1", null }, np.dtypes.StringDType(na_object: null)).astype(typeof(decimal)))
                .Should().Throw<ValueError>().WithMessage("Arrays with missing data cannot be converted to a non-nullable type");
        }
    }
}
