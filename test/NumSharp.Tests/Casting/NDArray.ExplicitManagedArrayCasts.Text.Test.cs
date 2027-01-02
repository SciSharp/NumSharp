using System;
using System.Linq;
using System.Numerics;

namespace NumSharp.Tests.Casting
{
    /// <summary>
    ///     Pins the text half of NDArray's explicit casts into C# arrays: the rule "numbers convert as <c>astype</c> does,
    ///     text stays text" (the owner's choice of 2026-12-16, over "astype everywhere", after the measured matrix of both).
    /// </summary>
    /// <remarks>
    ///     <para>
    ///         A text array (str <c>U</c>, bytes <c>S</c>, StringDType <c>T</c>) keeps its text when the C# element type is a
    ///         text unit: <c>char</c> reads one character per element (character grids), a <c>byte[]</c> leaf is an
    ///         element's bytes one level deeper than the rank, <c>string</c> is the text, and a missing value is
    ///         <c>null</c>. Every other number parses the text as <c>astype</c> does, including its truthiness for
    ///         <c>bool</c>. Every dtype casts to <c>string</c> (NumPy's text of a number, the character of a char) and to
    ///         <c>object[]</c> (<c>tolist()</c> as nested arrays).
    ///     </para>
    ///     <para>
    ///         Expected values are NumPy 2.4.2's: <c>astype</c> for the parses, the ASCII codecs and the number texts,
    ///         <c>tolist()</c> for the element reads. The matrix test holds the 36 cells of the approved decision page.
    ///     </para>
    /// </remarks>
    [TestClass]
    public class ExplicitManagedArrayTextCastTests
    {
        /// <summary>The StringDType whose missing value is None (NumPy's <c>StringDType(na_object=None)</c>).</summary>
        private static DType NoneNA => np.dtypes.StringDType(na_object: null);

        /// <summary>The StringDType whose missing value is NaN (NumPy's <c>StringDType(na_object=np.nan)</c>).</summary>
        private static DType NaNNA => np.dtypes.StringDType(na_object: double.NaN);

        /// <summary>
        ///     The 36 cells of the approved decision page, six sources by six casts: numbers keep astype's meaning, a char
        ///     array is characters, text gives characters, bytes and strings, and a missing value is null.
        /// </summary>
        /// <exception cref="AssertFailedException">A cell differs from the page.</exception>
        [TestMethod]
        public void Matrix_EveryApprovedCell()
        {
            // int32 [72, 105]: astype everywhere.
            var i = np.array(new[] { 72, 105 });
            ((int[])i).Should().Equal(72, 105);
            ((char[])i).Should().Equal('H', 'i');
            ((byte[])i).Should().Equal(72, 105);
            new Action(() => _ = (byte[][])i).Should().Throw<InvalidCastException>();
            ((string[])i).Should().Equal("72", "105");
            ((object[])i).Should().Equal(72, 105);

            // char ['H', 'i']: a number to astype, a character to string.
            var c = np.array(new[] { 'H', 'i' });
            ((int[])c).Should().Equal(72, 105);
            ((char[])c).Should().Equal('H', 'i');
            ((byte[])c).Should().Equal(72, 105);
            new Action(() => _ = (byte[][])c).Should().Throw<InvalidCastException>();
            ((string[])c).Should().Equal("H", "i");
            ((object[])c).Should().Equal('H', 'i');

            // str ["h", "i"]: no number, but characters, bytes, text.
            var hi = np.array(new[] { "h", "i" });
            new Action(() => _ = (int[])hi).Should().Throw<ValueError>().WithMessage("invalid literal for int() with base 10: np.str_('h')");
            ((char[])hi).Should().Equal('h', 'i');
            new Action(() => _ = (byte[])hi).Should().Throw<InvalidCastException>().WithMessage("*bytes are byte[][]*");
            var hiBytes = (byte[][])hi;
            hiBytes.Should().HaveCount(2);
            hiBytes[0].Should().Equal((byte)'h');
            hiBytes[1].Should().Equal((byte)'i');
            ((string[])hi).Should().Equal("h", "i");
            ((object[])hi).Should().Equal("h", "i");

            // str ["12", "34"]: numbers parse; two-character elements are not chars.
            var digits = np.array(new[] { "12", "34" });
            ((int[])digits).Should().Equal(12, 34);
            new Action(() => _ = (char[])digits).Should().Throw<InvalidCastException>().WithMessage("*element at (0,) (\"12\") is 2 characters long*");
            new Action(() => _ = (byte[])digits).Should().Throw<InvalidCastException>();
            var digitBytes = (byte[][])digits;
            digitBytes[0].Should().Equal((byte)'1', (byte)'2');
            digitBytes[1].Should().Equal((byte)'3', (byte)'4');
            ((string[])digits).Should().Equal("12", "34");
            ((object[])digits).Should().Equal("12", "34");

            // bytes [b"ab", b"c"]: no number, no characters; bytes as stored, text as ASCII.
            var bytes = np.array(new[] { "ab", "c" }, "S2");
            new Action(() => _ = (int[])bytes).Should().Throw<ValueError>().WithMessage("invalid literal for int() with base 10: b'ab'");
            new Action(() => _ = (char[])bytes).Should().Throw<InvalidCastException>().WithMessage("*byte strings, not characters*");
            new Action(() => _ = (byte[])bytes).Should().Throw<InvalidCastException>();
            var stored = (byte[][])bytes;
            stored[0].Should().Equal((byte)'a', (byte)'b');
            stored[1].Should().Equal((byte)'c');
            ((string[])bytes).Should().Equal("ab", "c");
            var bytesList = (object[])bytes;
            bytesList[0].Should().BeOfType<byte[]>().Which.Should().Equal((byte)'a', (byte)'b');

            // StringDType ["a", NA]: the missing value is null wherever the target can hold null.
            var t = np.array(new object[] { "a", null }, NoneNA);
            new Action(() => _ = (int[])t).Should().Throw<ValueError>();
            new Action(() => _ = (char[])t).Should().Throw<InvalidCastException>().WithMessage("*missing value (NA) at (1,)*");
            new Action(() => _ = (byte[])t).Should().Throw<InvalidCastException>();
            var tBytes = (byte[][])t;
            tBytes[0].Should().Equal((byte)'a');
            tBytes[1].Should().BeNull();
            // Explicit arrays: Equal("a", null) would bind the (IEnumerable<char>, comparer) overload with a null comparer.
            ((string[])t).Should().Equal(new[] { "a", null });
            ((object[])t).Should().Equal(new object[] { "a", null });
        }

        /// <summary>
        ///     A str array of single characters casts to <c>char[]</c>, <c>char[][]</c> and <c>char[,]</c> at its own rank
        ///     (NumPy's <c>np.array(list("..."))</c> idiom and character grids, read in logical order from any view), and
        ///     <c>""</c> is <c>'\0'</c>, the NUL a one-character str stores.
        /// </summary>
        /// <exception cref="AssertFailedException">A character or the structure differs.</exception>
        [TestMethod]
        public void CharCasts_ReadCharacterGrids()
        {
            var grid = np.array(new[,] { { "#", "." }, { ".", "@" } });
            var jagged = (char[][])grid;
            jagged.Should().HaveCount(2);
            jagged[0].Should().Equal('#', '.');
            jagged[1].Should().Equal('.', '@');

            var rect = (char[,])grid;
            rect[1, 1].Should().Be('@');
            rect[0, 1].Should().Be('.');

            // The transposed view reads in logical order.
            ((char[][])grid.T)[0].Should().Equal('#', '.');
            ((char[][])grid.T)[1].Should().Equal('.', '@');

            ((char[])np.array(new[] { "", "x" })).Should().Equal('\0', 'x');
            ((char[])np.array(new object[] { "a", "b" }, np.dtypes.StringDType())).Should().Equal('a', 'b');
            ((char[])np.array("q")).Should().Equal('q');
        }

        /// <summary>
        ///     A char cast refuses whatever is not one C# character, naming the element: an element of two or more
        ///     characters, a character above U+FFFF (two C# chars), a bytes array and a missing value.
        /// </summary>
        /// <exception cref="AssertFailedException">A refusal is missing or names the wrong element.</exception>
        [TestMethod]
        public void CharCasts_RefuseWhatIsNotOneCharacter()
        {
            new Action(() => _ = (char[])np.array(new[] { "a", "ab" })).Should().Throw<InvalidCastException>()
                .WithMessage("Cannot convert to char[]: the element at (1,) (\"ab\") is 2 characters long, and a char holds one; cast to string[] instead.");

            string grin = char.ConvertFromUtf32(0x1F600);
            new Action(() => _ = (char[])np.array(new[] { "a", grin })).Should().Throw<InvalidCastException>()
                .WithMessage("*element at (1,) is U+1F600, a character above U+FFFF that takes two C# chars*");

            new Action(() => _ = (char[][])np.array(new[,] { { "a", "b" }, { "cd", "e" } })).Should().Throw<InvalidCastException>()
                .WithMessage("*element at (1, 0) (\"cd\")*");

            new Action(() => _ = (char[])np.array(new[] { "a" }, "S1")).Should().Throw<InvalidCastException>()
                .WithMessage("*bytes*array to char[]: its elements are byte strings, not characters*");

            new Action(() => _ = (char[])np.array(new object[] { "a", double.NaN }, NaNNA)).Should().Throw<InvalidCastException>()
                .WithMessage("*missing value (NA) at (1,) has no character*");
        }

        /// <summary>
        ///     A byte cast of text gives each element's bytes one level deeper than the rank (a 0-d array as one element):
        ///     bytes as stored, str and StringDType ASCII-encoded with CPython's error text, a missing value null; the
        ///     vector, a wrong depth and every rectangular byte cast refuse a text array.
        /// </summary>
        /// <exception cref="AssertFailedException">A byte string, a refusal or the error text differs.</exception>
        [TestMethod]
        public void ByteCasts_GiveTextBytesOneLevelDeeper()
        {
            // np.array([['a', 'bc'], ['d', '']], dtype='S2').tolist() -> [[b'a', b'bc'], [b'd', b'']]
            var b2 = (byte[][][])np.array(new[,] { { "a", "bc" }, { "d", "" } }, "S2");
            b2.Should().HaveCount(2);
            b2[0][1].Should().Equal((byte)'b', (byte)'c');
            b2[1][1].Should().BeEmpty();

            var zeroD = (byte[][])np.array("ab", "S2");
            zeroD.Should().ContainSingle().Which.Should().Equal((byte)'a', (byte)'b');

            // np.array(['a', 'é']).astype('S') raises UnicodeEncodeError
            string eAcute = ((char)0xE9).ToString();
            new Action(() => _ = (byte[][])np.array(new[] { "a", eAcute })).Should().Throw<UnicodeEncodeError>()
                .WithMessage("'ascii' codec can't encode character '\\xe9' in position 0: ordinal not in range(128)");

            new Action(() => _ = (byte[])np.array(new[] { "ab" })).Should().Throw<InvalidCastException>()
                .WithMessage("Cannot convert a 1-D text array of shape (1,) to byte[]: a text's bytes are one byte[] per element, so this array's bytes are byte[][]*");
            new Action(() => _ = (byte[][][])np.array(new[] { "ab" }, "S2")).Should().Throw<InvalidCastException>()
                .WithMessage("*this array's bytes are byte[][]*");
            new Action(() => _ = (byte[,])np.array(new[,] { { "a" } })).Should().Throw<InvalidCastException>()
                .WithMessage("*this array's bytes are byte[][][]*");
        }

        /// <summary>
        ///     Every dtype casts to string: NumPy's text of a number (<c>astype(str)</c>), the character of a char (while
        ///     <c>astype("U")</c> keeps its uint16 digits), bytes decoded as ASCII with CPython's error text, StringDType's
        ///     missing value as null (a string NA object as itself), in every shape and from views.
        /// </summary>
        /// <exception cref="AssertFailedException">A string or the structure differs.</exception>
        [TestMethod]
        public void StringCasts_ReadEveryDtypeAsText()
        {
            // np.array([1, 2.5]).astype(str) -> ['1.0', '2.5']; bools and complex as NumPy prints them.
            ((string[])np.array(new[] { 1.0, 2.5 })).Should().Equal("1.0", "2.5");
            ((string[])np.array(new[] { true, false })).Should().Equal("True", "False");
            ((string[])np.array(new[] { new Complex(1, 2) })).Should().Equal("(1+2j)");

            var chars = np.array(new[] { 'H', 'i' });
            ((string[])chars).Should().Equal("H", "i");
            ((string[])(Array)chars.astype("U")).Should().Equal("72", "105");

            ((string[])np.array(new[] { "ab", "c" }, "S2")).Should().Equal("ab", "c");
            new Action(() => _ = (string[])np.frombuffer(new byte[] { 0xff }, "S1")).Should().Throw<UnicodeDecodeError>()
                .WithMessage("'ascii' codec can't decode byte 0xff in position 0: ordinal not in range(128)");

            ((string[])np.array(new object[] { "a", double.NaN }, NaNNA)).Should().Equal(new[] { "a", null });
            ((string[])np.array(new object[] { "a", null }, NoneNA)).Should().Equal(new[] { "a", null });

            ((string[])np.array("hey")).Should().Equal("hey");

            var m = np.arange(4).astype(NPTypeCode.Int32).reshape(2, 2);
            var rect = (string[,])m;
            rect[1, 0].Should().Be("2");
            var jagged = (string[][])m.T;
            jagged[0].Should().Equal("0", "2");
            jagged[1].Should().Equal("1", "3");

            new Action(() => _ = (string[])m).Should().Throw<InvalidCastException>()
                .WithMessage("Cannot convert a 2-D array of shape (2, 2) to string[], which has 1 dimension*");
        }

        /// <summary>
        ///     Every other number parses text exactly as <c>astype</c> does: a literal parses, anything else raises
        ///     NumPy's <c>ValueError</c>, a missing value refuses a non-nullable target, and <c>bool</c> is the text's
        ///     truthiness (<c>"False"</c> is true) with a missing value taking its NA object's truth.
        /// </summary>
        /// <exception cref="AssertFailedException">A parsed value or a refusal differs.</exception>
        [TestMethod]
        public void NumberCasts_ParseTextAsAstype()
        {
            ((int[])np.array(new[] { "12", "-3" })).Should().Equal(12, -3);
            ((double[])np.array(new[] { "1.5" })).Should().Equal(1.5);
            ((int[])np.array(new[] { "12" }, "S2")).Should().Equal(12);
            ((int[])np.array(new object[] { "12" }, np.dtypes.StringDType())).Should().Equal(12);

            var grid = (long[][])np.array(new[,] { { "1", "2" }, { "3", "4" } });
            grid[1].Should().Equal(3L, 4L);
            ((float[,])np.array(new[,] { { "0.5" } }))[0, 0].Should().Be(0.5f);

            new Action(() => _ = (int[])np.array(new[] { "abc" })).Should().Throw<ValueError>()
                .WithMessage("invalid literal for int() with base 10: np.str_('abc')");
            new Action(() => _ = (double[])np.array(new object[] { "12", double.NaN }, NaNNA)).Should().Throw<ValueError>()
                .WithMessage("Arrays with missing data cannot be converted to a non-nullable type");

            // np.array(['True', 'False', '']).astype(bool) -> [True, True, False]
            ((bool[])np.array(new[] { "True", "False", "" })).Should().Equal(true, true, false);
            // StringDType(na_object=None) / (na_object=nan): NA is None's truth (False) / NaN's (True)
            ((bool[])np.array(new object[] { "a", "", null }, NoneNA)).Should().Equal(true, false, false);
            ((bool[])np.array(new object[] { "a", "", double.NaN }, NaNNA)).Should().Equal(true, false, true);
        }

        /// <summary>
        ///     <c>(object[])</c> is NumPy's <c>tolist()</c> as nested arrays for every dtype: boxed numbers, strings, byte
        ///     strings, StringDType's NA object itself, one <c>object[]</c> per row; a 0-d array is one element and null
        ///     converts to null.
        /// </summary>
        /// <exception cref="AssertFailedException">An element or the nesting differs.</exception>
        [TestMethod]
        public void ObjectCast_IsToListAsArrays()
        {
            var nested = (object[])np.arange(4).astype(NPTypeCode.Int32).reshape(2, 2);
            nested.Should().HaveCount(2);
            nested[0].Should().BeOfType<object[]>().Which.Should().Equal(0, 1);
            nested[1].Should().BeOfType<object[]>().Which.Should().Equal(2, 3);

            var na = (object[])np.array(new object[] { "a", double.NaN }, NaNNA);
            na[0].Should().Be("a");
            na[1].Should().BeOfType<double>().Which.Should().Be(double.NaN);

            ((object[])NDArray.Scalar(5)).Should().Equal(5);
            ((object[])(NDArray)null).Should().BeNull();
            ((string[])(NDArray)null).Should().BeNull();
            ((char[][])(NDArray)null).Should().BeNull();
        }
    }
}
