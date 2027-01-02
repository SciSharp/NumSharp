using System;
using System.Collections;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.InteropServices;
using System.Text;
using static NumSharp.Tests.Casting.ExplicitManagedArrayCastSupport;

namespace NumSharp.Tests.Casting
{
    /// <summary>
    ///     The text element casts read each element straight from its cell (2026-12-19: no string per element, no flat array
    ///     of element objects, no flat result laid out again) - every char and byte-string route, and the StringDType parse
    ///     into nested results - checked against the reading they used to stage: <c>tolist()</c>'s elements, and the
    ///     C-ordered flat parse of <c>ToArray</c>. Every layout the row walk meets (C, transposed, reversed, stepped, an offset
    ///     slice, a broadcast row, 0-d), every fast-path branch (one BMP code point, a lone surrogate unit, one- to three-byte
    ///     UTF-8, ASCII byte strings, embedded NULs) and every slow-path branch (two or more characters, an astral character,
    ///     an NA object of every kind, a text outside ASCII, a unit past U+10FFFF).
    /// </summary>
    /// <remarks>
    ///     The direct reads convert each element as they meet it, in the view's C order, so the FIRST bad element in C order
    ///     decides the exception, whatever kind it is - pinned by
    ///     <see cref="Chars_TheFirstBadElementInCOrderRaises_WhateverItsKind"/>.
    /// </remarks>
    [TestClass]
    public class TextElementDirectReadTests
    {
        /// <summary>One code point above U+FFFF: one Python character, two C# chars.</summary>
        private static readonly string Grin = char.ConvertFromUtf32(0x1F600);

        /// <summary>
        ///     The views the row walk meets, of a (2, 3) source: itself, transposed, reversed on both axes, stepped, an
        ///     offset slice, and a row broadcast to four rows (stride 0).
        /// </summary>
        /// <param name="grid">A (2, 3) array.</param>
        /// <returns>The named views.</returns>
        private static IEnumerable<(string Name, NDArray View)> Layouts(NDArray grid)
        {
            yield return ("C", grid);
            yield return ("transposed", grid.T);
            yield return ("reversed", grid["::-1, ::-1"]);
            yield return ("stepped", grid[":, ::2"]);
            yield return ("offset", grid["1:, 1:"]);
            yield return ("broadcast", np.broadcast_to(grid["0:1, :"], new Shape(4, 3)));
        }

        /// <summary>The 1-D views the vector routes meet, of a six-element source.</summary>
        /// <param name="flat">A six-element vector.</param>
        /// <returns>The named views, a 0-d element among them.</returns>
        private static IEnumerable<(string Name, NDArray View)> VectorLayouts(NDArray flat)
        {
            yield return ("C", flat);
            yield return ("reversed", flat["::-1"]);
            yield return ("stepped", flat["::2"]);
            yield return ("offset", flat["2:"]);
            yield return ("broadcast", np.broadcast_to(flat["1:2"], new Shape(5)));
            yield return ("0-d", flat["4"]);
        }

        /// <summary>The same texts as str (the narrowest width and a wider one) and as StringDType, each shaped (2, 3).</summary>
        /// <param name="texts">Six texts.</param>
        /// <returns>The named sources.</returns>
        private static IEnumerable<(string Name, NDArray Source)> TextKinds(string[] texts)
        {
            var narrow = np.array(texts);
            yield return ("str", narrow.reshape(2, 3));
            yield return ("str (wide)", narrow.astype(np.dtype("U5")).reshape(2, 3));
            yield return ("StringDType", np.array(texts.Cast<object>().ToArray(), np.dtypes.StringDType()).reshape(2, 3));
        }

        /// <summary>A view's elements as <c>tolist()</c> reads them, in C order (a 0-d view as one element).</summary>
        /// <param name="view">The array.</param>
        /// <returns>The elements.</returns>
        private static List<object> Elements(NDArray view)
        {
            object list = view.tolist();
            return view.ndim == 0 ? new List<object> { list } : FlattenList((IList)list, view.ndim);
        }

        /// <summary>The char an element reads as: <c>""</c> is <c>'\0'</c>, one character is itself.</summary>
        /// <param name="element">A string of at most one char.</param>
        /// <returns>The char.</returns>
        private static char CharOf(object element) => element is string { Length: 1 } one ? one[0] : '\0';

        /// <summary>
        ///     Asserts every char route of <paramref name="view"/> gives the characters element access reads, in the view's
        ///     C order: <c>char[]</c> and <c>List&lt;char&gt;</c> for a vector or 0-d view; <c>char[][]</c>, <c>char[,]</c> and
        ///     <c>List&lt;List&lt;char&gt;&gt;</c> for a 2-D view.
        /// </summary>
        /// <param name="view">A text view whose every element is at most one character.</param>
        /// <param name="label">The case.</param>
        /// <exception cref="AssertFailedException">A route reads a character differently or nests it wrongly.</exception>
        private static void ShouldReadChars(NDArray view, string label)
        {
            var expected = Elements(view).Select(CharOf).ToList();
            if (view.ndim <= 1)
            {
                ((char[])view).Should().Equal(expected, label);
                ((List<char>)view).Should().Equal(expected, label);
                return;
            }
            var jagged = (char[][])view;
            ShapeOf(jagged).Should().Equal(view.shape, label);
            Flatten(jagged).Cast<char>().Should().Equal(expected, label);
            var grid = (char[,])view;
            ShapeOf(grid).Should().Equal(view.shape, label);
            grid.Cast<char>().Should().Equal(expected, label);
            var lists = (List<List<char>>)view;
            ListShape(lists, 2).Should().Equal(view.shape, label);
            FlattenList(lists, 2).Cast<char>().Should().Equal(expected, label);
        }

        /// <summary>
        ///     One character per element - ASCII, empty, and one to three UTF-8 bytes (é, €, 中) - reads as element access
        ///     reads it through every char route, from str of two widths and StringDType, in every layout.
        /// </summary>
        /// <exception cref="AssertFailedException">A route reads a character differently.</exception>
        [TestMethod]
        public void Chars_OneCharacterPerElement_EveryKindAndLayout()
        {
            var texts = new[] { "a", "", "é", "€", "中", "z" };
            foreach (var (kind, source) in TextKinds(texts))
            {
                foreach (var (layout, view) in Layouts(source))
                    ShouldReadChars(view, $"{kind} {layout}");
                foreach (var (layout, view) in VectorLayouts(source.reshape(-1)))
                    ShouldReadChars(view, $"{kind} vector {layout}");
            }
        }

        /// <summary>
        ///     A lone surrogate unit in a str cell is one C# char (Python and a char both hold one): the fast read takes the
        ///     unit as it is, exactly as element access reads its one-char string.
        /// </summary>
        /// <exception cref="AssertFailedException">A surrogate unit reads differently.</exception>
        [TestMethod]
        public void Chars_LoneSurrogateUnits_AreOneCharEach()
        {
            uint[] units = { 0x61, 0xD800, 0xDFFF, 0x62, 0xDBFF, 0x63 };
            var lone = np.frombuffer(MemoryMarshal.AsBytes(units.AsSpan()).ToArray(), "U1");
            ((char[])lone).Should().Equal('a', '\uD800', '\uDFFF', 'b', '\uDBFF', 'c');
            foreach (var (layout, view) in Layouts(lone.reshape(2, 3)))
                ShouldReadChars(view, $"lone surrogates {layout}");
        }

        /// <summary>
        ///     A StringDType missing value: no character for None and NaN (refused, naming the coordinates in the view's C
        ///     order), the NA object's own character for a one-character string NA object, and <c>'\0'</c> for an empty one.
        /// </summary>
        /// <exception cref="AssertFailedException">A missing value reads or refuses differently.</exception>
        [TestMethod]
        public void Chars_MissingValues_EveryKindOfNAObject()
        {
            foreach (var na in new object[] { null, double.NaN })
            {
                var dtype = np.dtypes.StringDType(na_object: na);
                var vector = np.array(new object[] { "a", na, "b" }, dtype);
                new Action(() => _ = (char[])vector).Should().Throw<InvalidCastException>()
                    .WithMessage("Cannot convert to char[]: the missing value (NA) at (1,) has no character.");
                new Action(() => _ = (List<char>)vector).Should().Throw<InvalidCastException>().WithMessage("*missing value (NA) at (1,)*");
                var grid = np.array(new object[] { "a", "b", "c", na, "d", "e" }, dtype).reshape(2, 3);
                new Action(() => _ = (char[][])grid).Should().Throw<InvalidCastException>().WithMessage("*missing value (NA) at (1, 0)*");
                new Action(() => _ = (char[,])grid).Should().Throw<InvalidCastException>().WithMessage("*missing value (NA) at (1, 0)*");
                new Action(() => _ = (List<List<char>>)grid).Should().Throw<InvalidCastException>().WithMessage("*missing value (NA) at (1, 0)*");
                // The transposed view's C order meets the NA at (0, 1).
                new Action(() => _ = (char[][])grid.T).Should().Throw<InvalidCastException>().WithMessage("*missing value (NA) at (0, 1)*");
            }

            // "x" IS the NA object here (stored as a missing value, read back as "x"); a null would be coerced to "None".
            var x = np.array(new object[] { "a", "x", "x", "b" }, np.dtypes.StringDType(na_object: "x"));
            ((char[])x).Should().Equal('a', 'x', 'x', 'b');
            ((List<List<char>>)x.reshape(2, 2))[1].Should().Equal('x', 'b');
            var empty = np.array(new object[] { "a", "" }, np.dtypes.StringDType(na_object: ""));
            ((char[])empty).Should().Equal('a', '\0');
        }

        /// <summary>
        ///     The first element in the view's C order that cannot become a char raises, whatever stops it: two characters,
        ///     an astral character, or a str unit past U+10FFFF (the reader's SystemError) - in every form, a transposed view
        ///     counting in its own C order.
        /// </summary>
        /// <exception cref="AssertFailedException">Another element raises, or with another exception.</exception>
        [TestMethod]
        public void Chars_TheFirstBadElementInCOrderRaises_WhateverItsKind()
        {
            // C order meets (0, 2) "cd" first; the transposed view's C order meets (1, 1) - the astral character - first.
            var texts = new[] { "a", "b", "cd", "e", Grin, "f" };
            foreach (var (kind, source) in TextKinds(texts))
            {
                foreach (Action cast in new Action[] { () => _ = (char[][])source, () => _ = (char[,])source, () => _ = (List<List<char>>)source })
                    cast.Should().Throw<InvalidCastException>(kind).WithMessage("*element at (0, 2) (\"cd\") is 2 characters long*");
                foreach (Action cast in new Action[] { () => _ = (char[][])source.T, () => _ = (char[,])source.T, () => _ = (List<List<char>>)source.T })
                    cast.Should().Throw<InvalidCastException>(kind).WithMessage("*element at (1, 1) is U+1F600, a character above U+FFFF*");
                new Action(() => _ = (char[])source.reshape(-1)).Should().Throw<InvalidCastException>(kind)
                    .WithMessage("Cannot convert to char[]: the element at (2,) (\"cd\") is 2 characters long, and a char holds one; cast to string[] instead.");
            }

            // A str unit past U+10FFFF is no character at all: the reader's SystemError when it comes first, the refusal
            // of an earlier two-character element when that comes first.
            uint[] badFirst = { 0x110000, 0, 0x61, 0x62 };
            new Action(() => _ = (char[])np.frombuffer(MemoryMarshal.AsBytes(badFirst.AsSpan()).ToArray(), "U2")).Should().Throw<SystemError>();
            uint[] twoFirst = { 0x61, 0x62, 0x110000, 0 };
            new Action(() => _ = (char[])np.frombuffer(MemoryMarshal.AsBytes(twoFirst.AsSpan()).ToArray(), "U2")).Should()
                .Throw<InvalidCastException>().WithMessage("*element at (0,) (\"ab\") is 2 characters long*");
        }

        /// <summary>The byte string an element reads as: a bytes element as it is, a text ASCII-encoded, a non-text NA null.</summary>
        /// <param name="element">The element as <c>tolist()</c> reads it (its text all ASCII).</param>
        /// <returns>The bytes, or null.</returns>
        private static byte[] BytesOf(object element)
            => element switch
            {
                byte[] stored => stored,
                string text => Encoding.ASCII.GetBytes(text),
                _ => null,
            };

        /// <summary>
        ///     Asserts the byte-string routes of <paramref name="view"/> give each element's bytes as element access reads
        ///     them, in the view's C order, one level deeper than the rank: <c>byte[][]</c> and <c>List&lt;List&lt;byte&gt;&gt;</c>
        ///     for a vector or 0-d view, <c>byte[][][]</c> and <c>List&lt;List&lt;List&lt;byte&gt;&gt;&gt;</c> for a 2-D view -
        ///     every list leaf exactly as long as its capacity.
        /// </summary>
        /// <param name="view">A text view whose every text is ASCII.</param>
        /// <param name="label">The case.</param>
        /// <exception cref="AssertFailedException">A route reads an element's bytes differently.</exception>
        private static void ShouldReadByteStrings(NDArray view, string label)
        {
            var expected = Elements(view).Select(BytesOf).ToList();
            // The text's levels (a 0-d view counts as a one-element vector); the bytes sit one level below them.
            int depth = System.Math.Max(view.ndim, 1);   // spelled out: NumSharp.Tests.Math is a namespace here
            Array jagged = depth == 1 ? (byte[][])view : (byte[][][])view;
            var leaves = ByteStrings(jagged, depth + 1);
            leaves.Count.Should().Be(expected.Count, label);
            for (int i = 0; i < leaves.Count; i++)
            {
                if (expected[i] is null)
                    leaves[i].Should().BeNull($"{label} element {i}: a missing value without text");
                else
                    leaves[i].Should().Equal(expected[i], $"{label} element {i}");
            }

            IList lists = depth == 1 ? (List<List<byte>>)view : (List<List<List<byte>>>)view;
            var listLeaves = FlattenList(lists, depth);
            listLeaves.Count.Should().Be(expected.Count, label);
            for (int i = 0; i < listLeaves.Count; i++)
            {
                var leaf = (List<byte>)listLeaves[i];
                if (expected[i] is null)
                {
                    leaf.Should().BeNull($"{label} element {i}: a missing value without text");
                    continue;
                }
                leaf.Should().Equal(expected[i], $"{label} element {i}");
                leaf.Capacity.Should().Be(leaf.Count, $"{label} element {i}: the bytes were written into the list's own array");
            }
        }

        /// <summary>
        ///     Byte strings from bytes, str (two widths) and StringDType - empty, NUL-embedded, full-width and short texts -
        ///     read straight from the cells in every layout: trailing NULs dropped, embedded NULs kept.
        /// </summary>
        /// <exception cref="AssertFailedException">A route reads an element's bytes differently.</exception>
        [TestMethod]
        public void ByteStrings_EveryKindAndLayout()
        {
            var texts = new[] { "a", "", "bc", "d\0e", "fgh", "ij" };
            var sources = TextKinds(texts).Append(("bytes", np.array(texts).astype(np.dtype("S3")).reshape(2, 3)));
            foreach (var (kind, source) in sources)
            {
                foreach (var (layout, view) in Layouts(source))
                    ShouldReadByteStrings(view, $"{kind} {layout}");
                foreach (var (layout, view) in VectorLayouts(source.reshape(-1)))
                    ShouldReadByteStrings(view, $"{kind} vector {layout}");
            }
        }

        /// <summary>
        ///     A StringDType missing value as byte strings: null for None and NaN, the NA object's ASCII bytes for a string NA
        ///     object (empty for <c>""</c>), in both leaf forms and every layout.
        /// </summary>
        /// <exception cref="AssertFailedException">A missing value reads differently.</exception>
        [TestMethod]
        public void ByteStrings_MissingValues_EveryKindOfNAObject()
        {
            foreach (var na in new object[] { null, double.NaN, "N/A", "" })
            {
                var grid = np.array(new object[] { "a", na, "bc", "d", na, "e" }, np.dtypes.StringDType(na_object: na)).reshape(2, 3);
                foreach (var (layout, view) in Layouts(grid))
                    ShouldReadByteStrings(view, $"NA {na ?? "None"} {layout}");
            }
        }

        /// <summary>
        ///     A text outside ASCII raises CPython's UnicodeEncodeError for the first such element in the view's C order (str
        ///     and StringDType, both leaf forms), and a str unit past U+10FFFF the reader's SystemError.
        /// </summary>
        /// <exception cref="AssertFailedException">Another element raises, or with another exception.</exception>
        [TestMethod]
        public void ByteStrings_TheFirstTextOutsideAsciiInCOrderRaises()
        {
            // C order meets '€' first; the transposed view's C order meets 'é' first.
            var texts = new[] { "a", "€", "é", "b" };
            foreach (var kind in new[] { "str", "StringDType" })
            {
                var grid = (kind == "str" ? np.array(texts) : np.array(texts.Cast<object>().ToArray(), np.dtypes.StringDType())).reshape(2, 2);
                foreach (Action cast in new Action[] { () => _ = (byte[][][])grid, () => _ = (List<List<List<byte>>>)grid })
                    cast.Should().Throw<UnicodeEncodeError>(kind)
                        .WithMessage("'ascii' codec can't encode character '\\u20ac' in position 0: ordinal not in range(128)");
                foreach (Action cast in new Action[] { () => _ = (byte[][][])grid.T, () => _ = (List<List<List<byte>>>)grid.T })
                    cast.Should().Throw<UnicodeEncodeError>(kind)
                        .WithMessage("'ascii' codec can't encode character '\\xe9' in position 0: ordinal not in range(128)");
            }

            uint[] units = { 0x61, 0x110000 };
            var past = np.frombuffer(MemoryMarshal.AsBytes(units.AsSpan()).ToArray(), "U1");
            new Action(() => _ = (byte[][])past).Should().Throw<SystemError>();
            new Action(() => _ = (List<List<byte>>)past).Should().Throw<SystemError>();
        }

        /// <summary>
        ///     A StringDType parse into nested results - <c>double[][]</c>, <c>float[][]</c>, <c>long[][]</c>, <c>bool[][]</c>
        ///     and their lists, and a 0-d array into <c>List&lt;double&gt;</c> - equals the C-ordered flat parse of
        ///     <c>ToArray</c> in every layout.
        /// </summary>
        /// <exception cref="AssertFailedException">A nested parse differs from the flat one.</exception>
        [TestMethod]
        public void StringDTypeParse_NestedResults_EqualTheFlatParse_EveryLayout()
        {
            var numbers = np.array(new object[] { "1", "2.5", "-3", "4e2", "inf", "6" }, np.dtypes.StringDType()).reshape(2, 3);
            var integers = np.array(new object[] { "1", "-2", "30", "4", "-50", "6" }, np.dtypes.StringDType()).reshape(2, 3);
            var truths = np.array(new object[] { "", "a", "", "0", "x", "" }, np.dtypes.StringDType()).reshape(2, 3);
            foreach (var (layout, view) in Layouts(numbers))
            {
                Flatten((double[][])view).Should().Equal(view.ToArray<double>().Cast<object>(), layout);
                FlattenList((List<List<double>>)view, 2).Should().Equal(view.ToArray<double>().Cast<object>(), layout);
                Flatten((float[][])view).Should().Equal(view.ToArray<float>().Cast<object>(), layout);
                FlattenList((List<List<float>>)view, 2).Should().Equal(view.ToArray<float>().Cast<object>(), layout);
            }
            foreach (var (layout, view) in Layouts(integers))
            {
                Flatten((long[][])view).Should().Equal(view.ToArray<long>().Cast<object>(), layout);
                FlattenList((List<List<long>>)view, 2).Should().Equal(view.ToArray<long>().Cast<object>(), layout);
            }
            foreach (var (layout, view) in Layouts(truths))
            {
                Flatten((bool[][])view).Should().Equal(view.ToArray<bool>().Cast<object>(), layout);
                FlattenList((List<List<bool>>)view, 2).Should().Equal(view.ToArray<bool>().Cast<object>(), layout);
            }
            ((List<double>)numbers.reshape(-1)["3"]).Should().Equal(400.0);
        }

        /// <summary>
        ///     A StringDType parse that fails raises what the flat parse raises - the first bad text in the view's C order,
        ///     or the missing-data ValueError - in both nested forms.
        /// </summary>
        /// <exception cref="AssertFailedException">A nested parse raises differently from the flat one.</exception>
        [TestMethod]
        public void StringDTypeParse_Failures_RaiseWhatTheFlatParseRaises()
        {
            var bad = np.array(new object[] { "1", "x", "y", "2" }, np.dtypes.StringDType()).reshape(2, 2);
            foreach (var view in new[] { bad, bad.T })
            {
                string expected = null;
                try
                {
                    _ = view.ToArray<double>();
                }
                catch (ValueError e)
                {
                    expected = e.Message;
                }
                expected.Should().NotBeNull("the flat parse refuses the bad texts");
                new Action(() => _ = (double[][])view).Should().Throw<ValueError>().Which.Message.Should().Be(expected);
                new Action(() => _ = (List<List<double>>)view).Should().Throw<ValueError>().Which.Message.Should().Be(expected);
            }

            var missing = np.array(new object[] { "1", null }, np.dtypes.StringDType(na_object: null)).reshape(1, 2);
            new Action(() => _ = (double[][])missing).Should().Throw<ValueError>()
                .WithMessage("Arrays with missing data cannot be converted to a non-nullable type");
            new Action(() => _ = (List<List<long>>)missing).Should().Throw<ValueError>()
                .WithMessage("Arrays with missing data cannot be converted to a non-nullable type");
        }
    }
}
