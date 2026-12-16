using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Numerics;
using System.Text;
using static NumSharp.Tests.Casting.ExplicitManagedArrayCastSupport;

namespace NumSharp.Tests.Casting
{
    /// <summary>
    ///     Exhaustive coverage of NDArray's explicit casts into C# arrays, text side ("numbers convert as astype does, text
    ///     stays text"): the string, char and byte-string families at every rank from every kind of source, every wrong
    ///     byte-string depth, text views, empty text, every kind of StringDType NA object in every family, NULs, non-ASCII
    ///     bytes and characters above U+FFFF, the parse into every number target, NumPy's text of every dtype's edge
    ///     values, and <c>object[]</c> at every rank.
    /// </summary>
    /// <remarks>
    ///     Every expected value is NumPy 2.4.2's (<c>astype</c>, <c>tolist()</c>, the ASCII codecs), probed on the owner's
    ///     host; where NumPy's text depends on the platform's C <c>long</c> (the int64 / uint64 / uint32 overflow texts)
    ///     only the exception type is asserted, because NumSharp pins the Linux texts.
    /// </remarks>
    [TestClass]
    public class ExplicitManagedArrayTextCoverageTests
    {
        /// <summary>The texts <c>s0</c>, <c>s1</c>, ... for a shape.</summary>
        /// <param name="size">The element count.</param>
        /// <returns>The texts.</returns>
        private static string[] Texts(int size) => Enumerable.Range(0, size).Select(k => "s" + k.ToString(CultureInfo.InvariantCulture)).ToArray();

        /// <summary>
        ///     The string family at every rank (vector 0-d / 1-D, jagged and rectangular 2-6) from every kind of source:
        ///     str, bytes (ASCII-decoded), StringDType, int32 (NumPy's text), char (the character) and decimal (the exact
        ///     text, scale kept) - each result in the source's shape (the axis order kept, every jagged level uniform) and
        ///     its texts in logical C order.
        /// </summary>
        /// <exception cref="AssertFailedException">A shape or a text differs.</exception>
        [TestMethod]
        public void StringCasts_EveryRank_EveryKindOfSource()
        {
            for (int rank = 1; rank <= MaxRank; rank++)
            {
                long[] dims = DimsFor(rank);
                int size = Size(dims);
                var shape = new Shape(dims);
                string[] texts = Texts(size);
                decimal[] decimals = Enumerable.Range(0, size).Select(k => k * 0.25m).ToArray();
                var sources = new (string Name, NDArray Source, string[] Expected)[]
                {
                    ("str", np.array(texts).reshape(shape), texts),
                    ("bytes", np.array(texts, "S3").reshape(shape), texts),
                    ("StringDType", np.array(texts.Cast<object>().ToArray(), np.dtypes.StringDType()).reshape(shape), texts),
                    ("int32", np.arange(size).astype(NPTypeCode.Int32).reshape(shape), Enumerable.Range(0, size).Select(k => k.ToString(CultureInfo.InvariantCulture)).ToArray()),
                    ("char", np.arange(65, 65 + size).astype(NPTypeCode.Char).reshape(shape), Enumerable.Range(0, size).Select(k => ((char)(65 + k)).ToString()).ToArray()),
                    ("decimal", np.array(decimals).reshape(shape), decimals.Select(d => d.ToString(CultureInfo.InvariantCulture)).ToArray()),
                };
                foreach (var (name, source, expected) in sources)
                {
                    var targets = rank == 1
                        ? new[] { typeof(string[]) }
                        : new[] { Jagged(typeof(string), rank), typeof(string).MakeArrayType(rank) };
                    foreach (var target in targets)
                    {
                        var result = (Array)Cast(target, source);
                        result.GetType().Should().Be(target);
                        ShapeOf(result).Should().Equal(dims, $"{name} rank {rank} as {target} keeps the source's axis order");
                        Flatten(result).Cast<string>().Should().Equal(expected, $"{name} rank {rank} as {target}");
                    }
                }
            }
            ((string[])np.array("s0")).Should().Equal("s0");
            ((string[])np.array("s0", "S2")).Should().Equal("s0");
            ((string[])np.array(7)).Should().Equal("7");
            ((string[])np.array(1.5m)).Should().Equal("1.5");
        }

        /// <summary>
        ///     The char family at every rank: a str array of single characters (NumPy's <c>&lt;U1</c>) casts to the
        ///     vector, the jagged and the rectangular char arrays of its own rank in the source's shape and C order,
        ///     StringDType single characters too, and a 0-d str to a one-element vector.
        /// </summary>
        /// <exception cref="AssertFailedException">A shape or a character differs.</exception>
        [TestMethod]
        public void CharCasts_EveryRank()
        {
            for (int rank = 1; rank <= MaxRank; rank++)
            {
                long[] dims = DimsFor(rank);
                int size = Size(dims);
                string[] letters = Enumerable.Range(0, size).Select(k => ((char)('a' + k % 26)).ToString()).ToArray();
                var expected = letters.Select(s => (object)s[0]).ToList();
                var source = np.array(letters).reshape(new Shape(dims));
                var targets = rank == 1
                    ? new[] { typeof(char[]) }
                    : new[] { Jagged(typeof(char), rank), typeof(char).MakeArrayType(rank) };
                foreach (var target in targets)
                {
                    var result = (Array)Cast(target, source);
                    ShapeOf(result).Should().Equal(dims, $"rank {rank} as {target} keeps the source's axis order");
                    Flatten(result).Should().Equal(expected, $"rank {rank} as {target}");
                }
            }
            var t = np.array(new object[] { "x", "y", "z", "w" }, np.dtypes.StringDType()).reshape(2, 2);
            ((char[][])t)[1].Should().Equal('z', 'w');
            ((char[,])t)[0, 1].Should().Be('y');
            ((char[])np.array("q")).Should().Equal('q');
        }

        /// <summary>
        ///     Every operator that reads text as numbers or characters - the 12 number dtypes past <c>byte</c>, bool and
        ///     char, as vector, jagged 2-6 and rectangular 2-6 - accepts a str, bytes or StringDType array of exactly its own
        ///     rank (a vector also a 0-d array; a char target refuses a bytes array of its rank, whose elements are byte
        ///     strings), and refuses every other rank from 0 to 7 with the number casts' text naming the shape. The refused
        ///     arrays hold text no number parses, so the refusal proves the rank is checked before any element is parsed.
        /// </summary>
        /// <exception cref="AssertFailedException">An operator accepts a wrong rank, refuses its own, parses before it checks
        ///     the rank, or words a refusal differently.</exception>
        [TestMethod]
        public void TextSources_EveryParsingOperator_RefusesEveryOtherRank_NamingTheShape()
        {
            // byte is the byte-string family (ByteStrings_EveryRank_AndEveryWrongShapeRefused), string the text family.
            foreach (var code in Dtypes.Where(c => c != NPTypeCode.Byte))
            {
                Type element = ElementType(code);
                // "1" as each target reads it: the parse for numbers, truthiness for bool, the character for char.
                object one = code switch
                {
                    NPTypeCode.Char => '1',
                    NPTypeCode.Boolean => true,
                    NPTypeCode.Half => (Half)1,
                    NPTypeCode.Complex => new Complex(1, 0),
                    _ => Convert.ChangeType(1, element, CultureInfo.InvariantCulture),
                };
                foreach (var (kind, rank, target) in Targets(element))
                {
                    for (int sourceRank = 0; sourceRank <= MaxRank + 1; sourceRank++)
                    {
                        long[] dims = Enumerable.Repeat(2L, sourceRank).ToArray();
                        bool accepted = kind == "vector" ? sourceRank <= 1 : sourceRank == rank;
                        string spelling = Spelling(element, kind, rank);
                        foreach (var (name, source) in TextArrays(accepted ? "1" : "x", dims))
                        {
                            if (accepted && code == NPTypeCode.Char && name == "bytes")
                            {
                                // A byte string is no character (the owner's text rule): refused once the rank fits.
                                new Action(() => Cast(target, source)).Should().Throw<InvalidCastException>($"{spelling} of a {sourceRank}-D bytes array")
                                    .WithMessage($"Cannot convert a bytes (|S1) array to {spelling}: its elements are byte strings, not characters; cast to string[] for their ASCII text, or to byte[][] for their bytes.");
                                continue;
                            }
                            if (accepted)
                            {
                                var result = (Array)Cast(target, source);
                                result.GetType().Should().Be(target, $"{spelling} of a {sourceRank}-D {name} array");
                                Flatten(result).Should().AllSatisfy(v => v.Should().Be(one), $"{spelling} of {name} \"1\"");
                                continue;
                            }
                            new Action(() => Cast(target, source)).Should().Throw<InvalidCastException>($"{spelling} of a {sourceRank}-D {name} array")
                                .WithMessage($"Cannot convert a {sourceRank}-D array of shape {Tuple(dims)} to {spelling}, which has {rank} dimension{(rank == 1 ? "" : "s")}: use the cast whose rank equals the array's, or reshape the array first.");
                        }
                    }
                }
            }
        }

        /// <summary>
        ///     A str, a bytes and a StringDType array of <paramref name="dims"/> whose every element is
        ///     <paramref name="text"/> (an empty <paramref name="dims"/> gives 0-d arrays).
        /// </summary>
        /// <param name="text">The element text, ASCII.</param>
        /// <param name="dims">The shape; empty for 0-d.</param>
        /// <returns>The three arrays, each named by its kind.</returns>
        private static IEnumerable<(string Name, NDArray Source)> TextArrays(string text, long[] dims)
        {
            string[] texts = Enumerable.Repeat(text, Size(dims)).ToArray();
            // A 0-d array is element 0 of a one-element vector: one spelling for every kind, StringDType included.
            NDArray Shaped(NDArray vector) => dims.Length == 0 ? vector[0] : vector.reshape(new Shape(dims));
            yield return ("str", Shaped(np.array(texts)));
            yield return ("bytes", Shaped(np.array(texts, "S" + text.Length.ToString(CultureInfo.InvariantCulture))));
            yield return ("StringDType", Shaped(np.array(texts.Cast<object>().ToArray(), np.dtypes.StringDType())));
        }

        /// <summary>
        ///     Byte strings at every rank from 0 to 5 (the depths 2 to 6): each element's bytes one level deeper than the
        ///     rank, a 0-d array as one element; str and StringDType ASCII-encoded; and every wrong depth, the vector and every
        ///     rectangular byte cast refused with the text that names the depth that does work.
        /// </summary>
        /// <exception cref="AssertFailedException">A byte string, a refusal or its text differs.</exception>
        [TestMethod]
        public void ByteStrings_EveryRank_AndEveryWrongShapeRefused()
        {
            for (int rank = 0; rank <= MaxRank - 1; rank++)
            {
                long[] dims = rank == 0 ? Array.Empty<long>() : DimsFor(rank);
                int size = Size(dims);
                string[] texts = Texts(size);
                NDArray source = rank == 0 ? np.array("s0", "S2") : np.array(texts, "S3").reshape(new Shape(dims));
                int depth = System.Math.Max(rank, 1) + 1;   // System's: inside NumSharp.Tests, Math names a namespace
                ByteStrings((Array)Cast(Jagged(typeof(byte), depth), source), depth)
                    .Select(b => Encoding.ASCII.GetString(b)).Should().Equal(texts, $"rank {rank} bytes");

                string expectedDepth = "byte" + string.Concat(Enumerable.Repeat("[]", depth));
                string prefix = $"Cannot convert a {rank}-D text array of shape {Tuple(dims)} to ";
                string suffix = $": a text's bytes are one byte[] per element, so this array's bytes are {expectedDepth}; parse numbers with astype(np.uint8) instead.";
                foreach (var (kind, targetRank, target) in Targets(typeof(byte)))
                {
                    if (kind == "jagged" && targetRank == depth)
                        continue;
                    new Action(() => Cast(target, source)).Should().Throw<InvalidCastException>($"{target} of a {rank}-D bytes array")
                        .WithMessage(prefix + Spelling(typeof(byte), kind, targetRank) + suffix);
                }
            }

            var str = np.array(new[,] { { "ab", "c" }, { "", "xyz" } });
            ByteStrings((byte[][][])str, 3).Select(b => Encoding.ASCII.GetString(b)).Should().Equal("ab", "c", "", "xyz");
            var t = np.array(new object[] { "ab", "c" }, np.dtypes.StringDType());
            ((byte[][])t)[0].Should().Equal((byte)'a', (byte)'b');
        }

        /// <summary>
        ///     Text views - transposed, stepped, reversed, a tail that ends on the buffer's last element, a broadcast - cast
        ///     in logical C order to strings, characters, byte strings and parsed numbers.
        /// </summary>
        /// <exception cref="AssertFailedException">A view's elements come back in another order.</exception>
        [TestMethod]
        public void TextViews_CastInLogicalOrder()
        {
            string[,] grid = { { "a", "b", "c", "d" }, { "e", "f", "g", "h" }, { "i", "j", "k", "l" } };
            var u = np.array(grid);
            var views = new (string Name, NDArray View, Func<int, int, (int, int)> Map, int Rows, int Cols)[]
            {
                ("transposed", u.T, (i, j) => (j, i), 4, 3),
                ("stepped", u["::2, 1::2"], (i, j) => (2 * i, 1 + 2 * j), 2, 2),
                ("reversed", u["::-1, ::-1"], (i, j) => (2 - i, 3 - j), 3, 4),
                ("tail", u["1:, 2:"], (i, j) => (1 + i, 2 + j), 2, 2),
                ("broadcast", np.broadcast_to(u["1"], new Shape(2, 4)), (i, j) => (1, j), 2, 4),
            };
            foreach (var (name, view, map, rows, cols) in views)
            {
                var expected = new List<string>();
                for (int i = 0; i < rows; i++)
                    for (int j = 0; j < cols; j++)
                    {
                        var (r, c) = map(i, j);
                        expected.Add(grid[r, c]);
                    }
                Flatten((string[][])view).Cast<string>().Should().Equal(expected, name);
                Flatten((string[,])view).Cast<string>().Should().Equal(expected, name);
                Flatten((char[][])view).Should().Equal(expected.Select(s => (object)s[0]), name);
                Flatten((char[,])view).Should().Equal(expected.Select(s => (object)s[0]), name);
                ByteStrings((byte[][][])view, 3).Select(b => Encoding.ASCII.GetString(b)).Should().Equal(expected, name);
            }

            var digits = np.array(new[,] { { "1", "2", "3" }, { "4", "5", "6" } });
            Flatten((int[][])digits.T).Should().Equal(new object[] { 1, 4, 2, 5, 3, 6 });
            Flatten((double[,])digits["::-1"]).Should().Equal(new object[] { 4.0, 5.0, 6.0, 1.0, 2.0, 3.0 });
        }

        /// <summary>Empty text arrays give empty results of the exact type in every family, nested by their shape.</summary>
        /// <exception cref="AssertFailedException">A result is not empty or has another type.</exception>
        [TestMethod]
        public void EmptyTextArrays_GiveEmptyResults()
        {
            var empty = np.array(Array.Empty<string>());
            ((string[])empty).Should().BeEmpty();
            ((char[])empty).Should().BeEmpty();
            ((byte[][])empty).Should().BeEmpty();
            ((object[])empty).Should().BeEmpty();
            ((int[])empty).Should().BeEmpty();
            ((decimal[])empty).Should().BeEmpty();

            var noColumns = np.array(Array.Empty<string>()).reshape(2, 0);
            ((string[][])noColumns).Should().HaveCount(2).And.AllSatisfy(row => row.Should().BeEmpty());
            ((char[][])noColumns).Should().HaveCount(2).And.AllSatisfy(row => row.Should().BeEmpty());
            ((byte[][][])noColumns).Should().HaveCount(2).And.AllSatisfy(row => row.Should().BeEmpty());
            ((string[,])noColumns).GetLength(0).Should().Be(2);

            var noRows = np.array(Array.Empty<string>()).reshape(0, 3);
            ((string[][])noRows).Should().BeEmpty();
            ((char[,])noRows).GetLength(1).Should().Be(3);
        }

        /// <summary>
        ///     Every kind of StringDType NA object in every family, as NumPy 2.4.2 answers: None and NaN have no text (null
        ///     for string and byte strings, refused for char), a string NA object reads as itself (<c>tolist()</c>);
        ///     <c>object[]</c> keeps the NA object; bool is false for None and the string object, true for NaN; a parse
        ///     target refuses missing data.
        /// </summary>
        /// <exception cref="AssertFailedException">A family answers an NA differently.</exception>
        [TestMethod]
        public void MissingValues_EveryFamily_EveryKindOfNAObject()
        {
            foreach (var (label, na) in new (string, object)[] { ("None", null), ("NaN", double.NaN), ("'N/A'", "N/A") })
            {
                var dtype = np.dtypes.StringDType(na_object: na);
                var a = np.array(new object[] { "x", na }, dtype);
                bool stringNA = na is string;

                ((string[])a).Should().Equal(new[] { "x", stringNA ? "N/A" : null }, label);
                var objects = (object[])a;
                objects[0].Should().Be("x");
                if (na is double)
                    objects[1].Should().BeOfType<double>().Which.Should().Be(double.NaN, label);
                else
                    objects[1].Should().Be(na, label);

                var bytes = (byte[][])a;
                bytes[0].Should().Equal((byte)'x');
                if (stringNA)
                    Encoding.ASCII.GetString(bytes[1]).Should().Be("N/A");
                else
                    bytes[1].Should().BeNull(label);

                new Action(() => _ = (char[])a).Should().Throw<InvalidCastException>(label)
                    .WithMessage(stringNA ? "*element at (1,) (\"N/A\") is 3 characters long*" : "*missing value (NA) at (1,) has no character*");

                ((bool[])np.array(new object[] { "", na }, dtype)).Should().Equal(new[] { false, na is double }, $"{label}: NumPy's NA truth");

                new Action(() => _ = (long[])np.array(new object[] { "1", na }, dtype)).Should().Throw<ValueError>(label)
                    .WithMessage("Arrays with missing data cannot be converted to a non-nullable type");

                var grid = np.array(new object[] { "x", na, "y", "z" }, dtype).reshape(2, 2);
                ((string[][])grid)[0].Should().Equal(new[] { "x", stringNA ? "N/A" : null }, label);
            }
        }

        /// <summary>
        ///     NULs, non-ASCII bytes and characters above U+FFFF: an embedded NUL is kept and trailing NULs are dropped
        ///     (bytes and str alike); a bytes element above 0x7F stays raw as byte strings and raises CPython's
        ///     UnicodeDecodeError as text; an astral character is one Python character but two C# chars, so it stays in a
        ///     string, refuses char and raises UnicodeEncodeError (position counted in code points) as byte strings.
        /// </summary>
        /// <exception cref="AssertFailedException">A NUL, byte or character is handled differently.</exception>
        [TestMethod]
        public void NulsNonAsciiAndAstralCharacters()
        {
            // np.array([b'a\x00b', b'ab\x00'], dtype='S3').tolist() -> [b'a\x00b', b'ab']
            var s = np.frombuffer(new byte[] { 97, 0, 98, 97, 98, 0 }, "S3");
            ((string[])s).Should().Equal("a\0b", "ab");
            ((byte[][])s)[0].Should().Equal((byte)97, (byte)0, (byte)98);
            ((byte[][])s)[1].Should().Equal((byte)97, (byte)98);
            ((object[])s)[0].Should().BeOfType<byte[]>();

            var u = np.array(new[] { "a\0b", "ab\0" });
            ((string[])u).Should().Equal("a\0b", "ab");
            new Action(() => _ = (char[])u).Should().Throw<InvalidCastException>().WithMessage("*element at (0,)*3 characters long*");

            var high = np.frombuffer(new byte[] { 97, 98, 0xE9 }, "S3");
            new Action(() => _ = (string[])high).Should().Throw<UnicodeDecodeError>()
                .WithMessage("'ascii' codec can't decode byte 0xe9 in position 2: ordinal not in range(128)");
            ((byte[][])high)[0].Should().Equal((byte)97, (byte)98, (byte)0xE9);

            string grin = char.ConvertFromUtf32(0x1F600);
            var astral = np.array(new[] { "a" + grin });
            ((string[])astral).Should().Equal("a" + grin);
            new Action(() => _ = (byte[][])astral).Should().Throw<UnicodeEncodeError>()
                .WithMessage("'ascii' codec can't encode character '\\U0001f600' in position 1: ordinal not in range(128)");
            new Action(() => _ = (char[])np.array(new[] { grin })).Should().Throw<InvalidCastException>()
                .WithMessage("*U+1F600, a character above U+FFFF that takes two C# chars*");
        }

        /// <summary>
        ///     Text parses into every number target exactly as NumPy 2.4.2's <c>astype</c>: integer ranges checked
        ///     (OverflowError), whitespace and underscores accepted, a float literal refused by an integer target, float
        ///     specials and the signs of zero and NaN kept, float16 / float32 rounding and overflow to infinity, complex in
        ///     every form, bytes and StringDType sources alike.
        /// </summary>
        /// <exception cref="AssertFailedException">A parsed value or a refusal differs from NumPy's.</exception>
        [TestMethod]
        public void TextParse_EveryNumberTarget_AsNumPy()
        {
            ((sbyte[])np.array(new[] { "127", "-128" })).Should().Equal((sbyte)127, (sbyte)-128);
            new Action(() => _ = (sbyte[])np.array(new[] { "128" })).Should().Throw<OverflowError>().WithMessage("Python integer 128 out of bounds for int8");
            ((short[])np.array(new[] { "-32768" })).Should().Equal((short)-32768);
            new Action(() => _ = (short[])np.array(new[] { "32768" })).Should().Throw<OverflowError>().WithMessage("Python integer 32768 out of bounds for int16");
            ((ushort[])np.array(new[] { "65535" })).Should().Equal((ushort)65535);
            new Action(() => _ = (ushort[])np.array(new[] { "-1" })).Should().Throw<OverflowError>().WithMessage("Python integer -1 out of bounds for uint16");
            ((int[])np.array(new[] { " 12 ", "1_000" })).Should().Equal(12, 1000);
            new Action(() => _ = (int[])np.array(new[] { "1.5" })).Should().Throw<ValueError>().WithMessage("invalid literal for int() with base 10: np.str_('1.5')");
            new Action(() => _ = (int[])np.array(new[] { "" })).Should().Throw<ValueError>().WithMessage("invalid literal for int() with base 10: np.str_('')");
            ((uint[])np.array(new[] { "4294967295" })).Should().Equal(uint.MaxValue);
            new Action(() => _ = (uint[])np.array(new[] { "-1" })).Should().Throw<OverflowError>().WithMessage("Python integer -1 out of bounds for uint32");
            new Action(() => _ = (uint[])np.array(new[] { "4294967296" })).Should().Throw<OverflowError>();
            ((long[])np.array(new[] { "9223372036854775807" })).Should().Equal(long.MaxValue);
            new Action(() => _ = (long[])np.array(new[] { "9223372036854775808" })).Should().Throw<OverflowError>();
            ((ulong[])np.array(new[] { "18446744073709551615" })).Should().Equal(ulong.MaxValue);
            new Action(() => _ = (ulong[])np.array(new[] { "18446744073709551616" })).Should().Throw<OverflowError>();

            ((Half[])np.array(new[] { "1e5", "0.1" })).Should().Equal(Half.PositiveInfinity, (Half)0.0999755859375);
            ((float[])np.array(new[] { "3.4e39", "0.1" })).Should().Equal(float.PositiveInfinity, 0.1f);
            double[] d = (double[])np.array(new[] { "1e400", "-inf", "nan", "-nan", "-0", " 1.5 " });
            d[0].Should().Be(double.PositiveInfinity);
            d[1].Should().Be(double.NegativeInfinity);
            BitConverter.DoubleToInt64Bits(d[2]).Should().Be(0x7FF8000000000000L, "NumPy's nan is the positive quiet NaN");
            BitConverter.DoubleToInt64Bits(d[3]).Should().Be(unchecked((long)0xFFF8000000000000UL), "float('-nan') sets the sign bit");
            BitConverter.DoubleToInt64Bits(d[4]).Should().Be(BitConverter.DoubleToInt64Bits(-0.0));
            d[5].Should().Be(1.5);
            ((Complex[])np.array(new[] { "1+2j", "(3-4j)", "j" })).Should().Equal(new Complex(1, 2), new Complex(3, -4), new Complex(0, 1));

            ((double[])np.array(new[] { " 2.5 " }, "S5")).Should().Equal(2.5);
            new Action(() => _ = (int[])np.array(new[] { "0x10" }, "S4")).Should().Throw<ValueError>().WithMessage("invalid literal for int() with base 10: b'0x10'");
            ((int[])np.array(new object[] { "7" }, np.dtypes.StringDType())).Should().Equal(7);
            ((bool[])np.array(new[] { "b", "" }, "S1")).Should().Equal(true, false);
        }

        /// <summary>
        ///     <c>(string[])</c> of every dtype's extremes and specials is NumPy's text of each value (<c>astype(str)</c>):
        ///     the integer edges, float16 / float32 / float64 shortest repr with its exponent forms, signed zero, nan and the
        ///     infinities, complex in NumPy's form; the char and decimal dtypes read the C# way (the character, the exact
        ///     digits and scale).
        /// </summary>
        /// <exception cref="AssertFailedException">A text differs from NumPy's.</exception>
        [TestMethod]
        public void NumbersToString_EveryDtypesEdgeValues_AsNumPy()
        {
            ((string[])np.array(new[] { true, false })).Should().Equal("True", "False");
            ((string[])np.array(new sbyte[] { -128, 127 })).Should().Equal("-128", "127");
            ((string[])np.array(new byte[] { 0, 255 })).Should().Equal("0", "255");
            ((string[])np.array(new short[] { -32768, 32767 })).Should().Equal("-32768", "32767");
            ((string[])np.array(new ushort[] { 65535 })).Should().Equal("65535");
            ((string[])np.array(new[] { int.MinValue, int.MaxValue })).Should().Equal("-2147483648", "2147483647");
            ((string[])np.array(new[] { uint.MaxValue })).Should().Equal("4294967295");
            ((string[])np.array(new[] { long.MinValue, long.MaxValue })).Should().Equal("-9223372036854775808", "9223372036854775807");
            ((string[])np.array(new[] { ulong.MaxValue })).Should().Equal("18446744073709551615");
            ((string[])np.array(new[] { (Half)0.1, (Half)(-0.0), Half.PositiveInfinity, Half.NegativeInfinity, Half.NaN, (Half)65504, (Half)6e-08 }))
                .Should().Equal("0.1", "-0.0", "inf", "-inf", "nan", "6.55e+04", "6e-08");
            ((string[])np.array(new[] { 0.1f, -0.0f, 1e-45f, 3.4028235e38f, float.NaN, 16777217.0f }))
                .Should().Equal("0.1", "-0.0", "1e-45", "3.4028235e+38", "nan", "1.6777216e+07");
            ((string[])np.array(new[] { 0.1, -0.0, 5e-324, 1e300, 1e16, 123456789.123, double.NaN, double.NegativeInfinity }))
                .Should().Equal("0.1", "-0.0", "5e-324", "1e+300", "1e+16", "123456789.123", "nan", "-inf");
            ((string[])np.array(new[] { new Complex(1, 2), new Complex(-0.0, -0.0), new Complex(double.NaN, double.PositiveInfinity), new Complex(0, 1e300) }))
                .Should().Equal("(1+2j)", "(-0-0j)", "(nan+infj)", "1e+300j");
            ((string[])np.array(new[] { 'A', 'z' })).Should().Equal("A", "z");
            ((string[])np.array(new[] { decimal.MaxValue, decimal.MinValue, 1.50m, 0m, 0.0001m }))
                .Should().Equal("79228162514264337593543950335", "-79228162514264337593543950335", "1.50", "0", "0.0001");
        }

        /// <summary>
        ///     <c>(object[])</c> is <c>tolist()</c> as nested arrays at every rank (one <c>object[]</c> per axis position)
        ///     for every kind of element: each dtype boxed as its own CLR type, str as string, bytes as byte[], StringDType's
        ///     NA object kept; a 0-d array is one element and empty axes give empty levels.
        /// </summary>
        /// <exception cref="AssertFailedException">A level, an element or its type differs.</exception>
        [TestMethod]
        public void ObjectCast_EveryRank_EveryKindOfElement()
        {
            for (int rank = 1; rank <= MaxRank; rank++)
            {
                long[] dims = DimsFor(rank);
                int size = Size(dims);
                var nested = (object[])np.arange(size).astype(NPTypeCode.Int32).reshape(new Shape(dims));
                Depth(nested).Should().Be(rank);
                Elements(nested).Should().Equal(Enumerable.Range(0, size).Cast<object>(), $"rank {rank}");
            }
            foreach (NPTypeCode dtype in Dtypes)
                ((object[])np.arange(2).astype(dtype))[1].Should().BeOfType(ElementType(dtype), dtype.ToString());
            ((object[])np.array(new[] { "a" }))[0].Should().BeOfType<string>();
            ((object[])np.array(new[] { "a" }, "S1"))[0].Should().BeOfType<byte[]>();
            ((object[])np.array(new object[] { null }, np.dtypes.StringDType(na_object: null)))[0].Should().BeNull();
            ((object[])np.array(3.5)).Should().Equal(3.5);
            ((object[])np.zeros(new Shape(2, 0), typeof(int))).Should().HaveCount(2).And.AllSatisfy(row => ((object[])row).Should().BeEmpty());

            static int Depth(object[] level) => level.Length > 0 && level[0] is object[] child ? 1 + Depth(child) : 1;

            // The shared Flatten follows the static element type, which is object for these rows: walk the rows by value.
            static IEnumerable<object> Elements(object[] level) => level.SelectMany(x => x is object[] row ? Elements(row) : new[] { x });
        }
    }
}
