using System;
using System.Collections.Generic;
using System.Linq;
using AwesomeAssertions.Execution;

namespace NumSharp.Tests.Logic
{
    /// <summary>
    ///     null in a comparison is Python's <c>None</c>: no element equals it, and none is ordered with it. The operators and the
    ///     functions of every array class answer as NumPy does for <c>a == None</c> and <c>a &lt; None</c>, and whether there is an
    ///     array at all stays C#'s own question, <c>a is null</c>.
    /// </summary>
    /// <remarks>Expected values and texts were printed by NumPy 2.5.4.</remarks>
    [TestClass]
    public class ComparisonWithNullTests
    {
        /// <summary>A null variable of the array type, which binds the operators of two arrays.</summary>
        private static readonly NDArray None = null;

        /// <summary>A null value of no type, which binds the operators that take an object.</summary>
        private static readonly object Nothing = null;

        /// <summary>The six operators as C# writes them, with NumPy's function of each and the operator Python asks of the right
        ///     operand when the left one is None.</summary>
        private static readonly (string Symbol, string Mirrored, Func<NDArray, NDArray, NDArray> Operator, Func<NDArray, NDArray, NDArray> Function)[] Six =
        {
            ("==", "==", (x, y) => x == y, (x, y) => np.equal(x, y)), ("!=", "!=", (x, y) => x != y, (x, y) => np.not_equal(x, y)),
            ("<", ">", (x, y) => x < y, (x, y) => np.less(x, y)), ("<=", ">=", (x, y) => x <= y, (x, y) => np.less_equal(x, y)),
            (">", "<", (x, y) => x > y, (x, y) => np.greater(x, y)), (">=", "<=", (x, y) => x >= y, (x, y) => np.greater_equal(x, y)),
        };

        /// <summary>Two elements of every dtype, with the name Python has for one.</summary>
        /// <returns>The arrays.</returns>
        private static IEnumerable<(NDArray Array, string Element)> EveryDtype()
        {
            foreach (var (type, element) in new[]
                     {
                         (NPTypeCode.Boolean, "bool"), (NPTypeCode.SByte, "int"), (NPTypeCode.Byte, "int"), (NPTypeCode.Int16, "int"), (NPTypeCode.UInt16, "int"), (NPTypeCode.Char, "int"), (NPTypeCode.Int32, "int"),
                         (NPTypeCode.UInt32, "int"), (NPTypeCode.Int64, "int"), (NPTypeCode.UInt64, "int"), (NPTypeCode.Half, "float"), (NPTypeCode.Single, "float"), (NPTypeCode.Double, "float"),
                         (NPTypeCode.Decimal, "float"), (NPTypeCode.Complex, "complex"),
                     })
                yield return (np.array(new[] { 0, 1 }).astype(type), element);
            var text = np.array(new[] { "ab", "" });
            yield return (text, "str");
            yield return (text.astype("S"), "bytes");
            yield return (text.astype(np.dtypes.StringDType()), "str");
        }

        /// <summary>A bool result as text: its shape and elements.</summary>
        /// <param name="r">The result.</param>
        /// <returns>Such as <c>(2) FT</c>.</returns>
        private static string Bools(NDArray r) => $"({string.Join(",", r.shape)}) {string.Concat(r.ToArray<bool>().Select(v => v ? 'T' : 'F'))}";

        /// <summary>What a call refuses.</summary>
        /// <param name="call">The call.</param>
        /// <returns>The exception's type and text, or what it answered.</returns>
        private static string Refusal(Func<NDArray> call)
        {
            try
            {
                return "answered " + Bools(call());
            }
            catch (Exception e)
            {
                return $"{e.GetType().Name}: {e.Message}";
            }
        }

        /// <summary>
        ///     == and != give one answer per element beside null, over every dtype and shape, on either side, as operators and as
        ///     functions, for a null array, a null object, a null string and the literal. Two nulls are None and None, one answer.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for an answer that is not NumPy's.</exception>
        [NDScoped]
        [TestMethod]
        public void Equality_IsOneAnswerPerElement()
        {
            using var scope = new AssertionScope();
            foreach (var (a, element) in EveryDtype())
            {
                foreach (var r in new[] { a == None, None == a, a == Nothing, Nothing == a, a == null, null == a, a == (string)null, np.equal(a, None), np.equal(None, a), np.equal(a, Nothing), np.equal(Nothing, a) })
                    Bools(r).Should().Be("(2) FF", "{0} ({1}) == None", a.dtype, element);
                foreach (var r in new[] { a != None, None != a, a != Nothing, Nothing != a, a != null, null != a, a != (string)null, np.not_equal(a, None), np.not_equal(None, a), np.not_equal(a, Nothing), np.not_equal(Nothing, a) })
                    Bools(r).Should().Be("(2) TT", "{0} ({1}) != None", a.dtype, element);
            }

            var nan = np.array(new[] { double.NaN, double.PositiveInfinity, -0.0 });
            Bools(nan == null).Should().Be("(3) FFF");
            Bools(nan != null).Should().Be("(3) TTT", "a NaN differs from None as any number does");
            Bools(np.array(1.5) == null).Should().Be("() F");
            Bools(np.zeros(new Shape(0, 3)) == null).Should().Be("(0,3) ");
            Bools(np.arange(6).reshape(2, 3)["::-1, ::2"] != null).Should().Be("(2,2) TTTT");

            Bools(None == (NDArray)null).Should().Be("() T", "None == None");
            Bools(None != (NDArray)null).Should().Be("() F");
            Bools(np.equal(None, None)).Should().Be("() T");
            Bools(np.not_equal(None, Nothing)).Should().Be("() F");
        }

        /// <summary>
        ///     An ordering beside null is NumPy's TypeError, which names the element's Python type. An operator with null on its left
        ///     is the mirrored one of the array; a function keeps the order it was called in.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for an answer, or for another text.</exception>
        [NDScoped]
        [TestMethod]
        public void Orderings_AreTypeErrors()
        {
            using var scope = new AssertionScope();
            foreach (var (a, element) in EveryDtype())
                foreach (var (symbol, mirrored, op, function) in Six.Skip(2))
                {
                    string Text(string sign, string left, string right) => $"TypeError: '{sign}' not supported between instances of '{left}' and '{right}'";
                    Refusal(() => op(a, null)).Should().Be(Text(symbol, element, "NoneType"), "{0} {1} None", a.dtype, symbol);
                    Refusal(() => op(null, a)).Should().Be(Text(mirrored, element, "NoneType"), "None {0} {1}", symbol, a.dtype);
                    Refusal(() => function(a, null)).Should().Be(Text(symbol, element, "NoneType"), "{0} of {1} and None", symbol, a.dtype);
                    Refusal(() => function(null, a)).Should().Be(Text(symbol, "NoneType", element), "{0} of None and {1}", symbol, a.dtype);
                    Refusal(() => op(null, null)).Should().Be(Text(symbol, "NoneType", "NoneType"), "None {0} None", symbol);
                    Refusal(() => function(null, null)).Should().Be(Text(symbol, "NoneType", "NoneType"));
                }

            var f8 = np.array(new[] { 1.0, 2.0 });
            foreach (var (what, call, text) in new (string, Func<NDArray>, string)[]
                     {
                         ("f8 < (object)null", () => f8 < Nothing, "'<' not supported between instances of 'float' and 'NoneType'"), ("(object)null < f8", () => Nothing < f8, "'>' not supported between instances of 'float' and 'NoneType'"),
                         ("f8 >= null", () => f8 >= null, "'>=' not supported between instances of 'float' and 'NoneType'"), ("null >= f8", () => null >= f8, "'<=' not supported between instances of 'float' and 'NoneType'"),
                         ("np.less(f8, (object)null)", () => np.less(f8, Nothing), "'<' not supported between instances of 'float' and 'NoneType'"),
                         ("np.greater_equal((object)null, f8)", () => np.greater_equal(Nothing, f8), "'>=' not supported between instances of 'NoneType' and 'float'"),
                         ("a 0-d array", () => np.array(1.5) < null, "'<' not supported between instances of 'float' and 'NoneType'"),
                     })
                Refusal(call).Should().Be("TypeError: " + text, "{0}", what);
        }

        /// <summary>
        ///     An ordering that compares nothing has nothing to refuse: an array without elements gives an array without elements, and a
        ///     mask that selects none leaves <c>out=</c> as it was. A mask that selects one element raises, and writes nothing.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a refusal without a comparison, or for a write
        ///     before one.</exception>
        [NDScoped]
        [TestMethod]
        public void Orderings_OfNothing_Answer()
        {
            using var scope = new AssertionScope();
            NDArray empty = np.zeros(new Shape(0, 3)), f8 = np.array(new[] { 1.0, 2.0, 3.0 }), none = np.array(new[] { false, false, false }), one = np.array(new[] { false, true, false });
            foreach (var (symbol, _, op, function) in Six.Skip(2))
            {
                Bools(op(empty, null)).Should().Be("(0,3) ", "an empty array {0} None", symbol);
                Bools(op(null, empty)).Should().Be("(0,3) ", "None {0} an empty array", symbol);
                Bools(function(null, empty)).Should().Be("(0,3) ");
            }

            var written = np.array(new[] { true, false, true });
            np.less(f8, None, @out: written, where: none).Should().BeSameAs(written);
            Bools(written).Should().Be("(3) TFT");
            Refusal(() => np.less(f8, None, @out: written, where: one)).Should().Be("TypeError: '<' not supported between instances of 'float' and 'NoneType'");
            Refusal(() => np.less(f8, None, @out: written)).Should().Be("TypeError: '<' not supported between instances of 'float' and 'NoneType'");
            Bools(written).Should().Be("(3) TFT", "a refused call writes nothing");
        }

        /// <summary>
        ///     <c>out=</c>, <c>where=</c> and <c>dtype=</c> are those of any other call: the answers are cast into the out array, the mask
        ///     broadcasts, and what is wrong with the call is refused before an element is compared.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception.</exception>
        [NDScoped]
        [TestMethod]
        public void OutWhereAndDtype_AreTheCalls()
        {
            using var scope = new AssertionScope();
            var f8 = np.array(new[] { 1.0, double.NaN, 3.0 });
            var ints = np.array(new[] { 5L, 6L, 7L });
            np.not_equal(f8, None, @out: ints).Should().BeSameAs(ints);
            ints.ToArray<long>().Should().Equal(1, 1, 1);
            var floats = np.array(new[] { 5.0, 6.0, 7.0 });
            np.equal(None, f8, @out: floats, where: np.array(new[] { true, false, true })).ToArray<double>().Should().Equal(0, 6, 0);
            Bools(np.equal(f8, None, where: np.ones(new Shape(2, 3), np.@bool))).Should().Be("(2,3) FFFFFF");
            Bools(np.equal(f8, None, @out: np.ones(new Shape(2, 3), np.@bool))).Should().Be("(2,3) FFFFFF");
            Bools(np.equal(f8, None, dtype: np.@bool)).Should().Be("(3) FFF");
            np.equal(f8, None, @out: f8).ToArray<double>().Should().Equal(new[] { 0.0, 0, 0 }, "the operand is its own out=");

            foreach (var (name, function) in new (string, Func<NDArray, NDArray, NDArray, DType, NDArray>)[]
                     {
                         ("equal", (x, o, w, t) => np.equal(x, None, @out: o, where: w, dtype: t)), ("less", (x, o, w, t) => np.less(x, None, @out: o, where: w, dtype: t)),
                     })
            {
                ((Action)(() => function(f8, np.zeros(new Shape(2), np.@bool), null, null))).Should().Throw<Exception>().Which.Message.Should().Be("operands could not be broadcast together with shapes (3,) () (2,) ", "np.{0}", name);
                ((Action)(() => function(f8, null, null, np.float64))).Should().Throw<TypeError>().Which.Message.Should().Be($"No loop matching the specified signature and casting was found for ufunc {name}");
                ((Action)(() => function(f8, np.broadcast_to(np.array(new[] { true }), new Shape(3)), null, null))).Should().Throw<ValueError>().Which.Message.Should().Be("output array is read-only", "np.{0}", name);
                ((Action)(() => function(f8, null, np.array(new[] { 1L, 0, 1 }), null))).Should().Throw<Exception>().Which.Message.Should().Be("Cannot cast array data from dtype('int64') to dtype('bool') according to the rule 'safe'", "np.{0}", name);
            }
        }

        /// <summary>The result lies in memory as a ufunc's over the array does: F for a transposed one, C for a repeated one, and the
        ///     axes' own order for any other.</summary>
        /// <exception cref="Exception">The assertion framework's failure exception.</exception>
        [NDScoped]
        [TestMethod]
        public void Layout_IsTheUfuncs()
        {
            using var scope = new AssertionScope();
            var turned = np.arange(6).reshape(2, 3).T == null;
            (turned.Shape.IsFContiguous, turned.Shape.IsContiguous).Should().Be((true, false));
            var repeated = np.broadcast_to(np.arange(3), new Shape(4, 3)) == null;
            (repeated.Shape.IsFContiguous, repeated.Shape.IsContiguous).Should().Be((false, true), "a copy of it would be F");
            (np.arange(24).reshape(2, 3, 4).transpose(new[] { 1, 0, 2 }) != null).strides.Should().Equal(4L, 12, 1);
        }

        /// <summary>
        ///     The other array classes: a matrix gives a matrix; a chararray compares text only and refuses None, == and != included; an
        ///     object array of lists has no list that equals it; a masked array keeps its mask.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception.</exception>
        [NDScoped]
        [TestMethod]
        public void MatricesTextArraysListsAndMaskedArrays_AreNumPys()
        {
            using var scope = new AssertionScope();
            var m = np.matrix(new[,] { { 1, 2 }, { 3, 4 } });
            NDMatrix noMatrix = null;
            foreach (NDArray r in new NDArray[] { m == null, None == m, m == noMatrix, noMatrix == m, Nothing == m, np.equal(m, None), np.equal(None, m) })
            {
                r.Should().BeOfType<NDMatrix>();
                Bools(r).Should().Be("(2,2) FFFF");
            }

            Refusal(() => m < null).Should().Be("TypeError: '<' not supported between instances of 'int' and 'NoneType'");
            Refusal(() => noMatrix <= m).Should().Be("TypeError: '>=' not supported between instances of 'int' and 'NoneType'");

            var t = np.@char.array(new[] { "ab ", "cd" });
            foreach (var call in new Func<NDArray>[] { () => t == null, () => None == t, () => t != Nothing, () => t < null, () => None >= t })
                Refusal(call).Should().Be("TypeError: comparison of non-string arrays");
            Refusal(() => np.equal(t, None)).Should().Be("ValueError: Can only create a chararray from string data.", "np.equal copies a short chararray into an object array");
            Bools(np.equal(np.@char.array(new[,] { { "ab", "cd" } }), None)).Should().Be("(1,2) FF", "and leaves one of two axes where it is");

            var lists = np.@char.split(np.array(new[] { "a b", "c" }));
            NDListArray noLists = null;
            foreach (var r in new[] { lists == None, None == lists, lists == Nothing, lists == noLists, noLists == lists })
                Bools(r).Should().Be("(2) FF");
            Bools(None != lists).Should().Be("(2) TT");
            Bools(noLists == np.arange(3)).Should().Be("(3) FFF", "a null variable of the class is None as any other");
            Refusal(() => lists < None).Should().Be("TypeError: '<' not supported between instances of 'list' and 'NoneType'");
            Refusal(() => None < lists).Should().Be("TypeError: '>' not supported between instances of 'list' and 'NoneType'");

            var x = np.ma.array(np.array(new[] { 1.0, 2.0, 3.0 }), mask: np.array(new[] { false, true, false }));
            NDMaskedArray noMasked = null;
            foreach (var (what, r, data) in new[] { ("equal(x, None)", np.ma.equal(x, null), "(3) FTF"), ("equal(None, x)", np.ma.equal(null, x), "(3) FFF"), ("not_equal(x, None)", np.ma.not_equal(x, null), "(3) TTT"), ("not_equal(None, x)", np.ma.not_equal(null, x), "(3) TFT") })
            {
                Bools(r.data).Should().Be(data, "np.ma.{0} writes the first operand back where the mask is set", what);
                Bools(r.mask).Should().Be("(3) FTF");
            }

            foreach (var (call, sign) in new (Func<NDMaskedArray>, string)[] { (() => x < None, "<"), (() => None < x, ">"), (() => x >= noMasked, ">="), (() => noMasked >= x, "<="), (() => Nothing > x, "<"), (() => np.ma.less(x, null), "<") })
                call.Should().Throw<TypeError>().Which.Message.Should().Be($"'{sign}' not supported between instances of 'float' and 'NoneType'");
            ((Func<NDMaskedArray>)(() => noMasked < np.arange(3))).Should().Throw<TypeError>().Which.Message.Should().Be("'>' not supported between instances of 'int' and 'NoneType'");
            ((Func<NDMaskedArray>)(() => noMasked < (NDMaskedArray)null)).Should().Throw<TypeError>().Which.Message.Should().Be("'<' not supported between instances of 'NoneType' and 'NoneType'");
            (np.ma.array(np.zeros(0)) < noMasked).shape.Should().Equal(0L);
        }

        /// <summary>A C# number or string beside a null array is Python's own beside None: one answer, and an error in the order it is
        ///     written, since neither can order itself.</summary>
        /// <exception cref="Exception">The assertion framework's failure exception.</exception>
        [NDScoped]
        [TestMethod]
        public void NumbersAndStrings_BesideANullArray()
        {
            using var scope = new AssertionScope();
            foreach (var r in new[] { None == "abc", "abc" == None, None == 2.5, 2.5 == None, None == 3 })
                Bools(r).Should().Be("() F");
            foreach (var r in new[] { None != "abc", "abc" != None, None != 2.5 })
                Bools(r).Should().Be("() T");
            foreach (var (call, text) in new (Func<NDArray>, string)[]
                     {
                         (() => None < "abc", "'<' not supported between instances of 'NoneType' and 'str'"), (() => "abc" < None, "'<' not supported between instances of 'str' and 'NoneType'"),
                         (() => "abc" >= None, "'>=' not supported between instances of 'str' and 'NoneType'"), (() => None <= 2.5, "'<=' not supported between instances of 'NoneType' and 'float'"),
                         (() => 2.5 > None, "'>' not supported between instances of 'float' and 'NoneType'"), (() => "abc" > None, "'>' not supported between instances of 'str' and 'NoneType'"),
                         (() => "abc" <= None, "'<=' not supported between instances of 'str' and 'NoneType'"),
                     })
                Refusal(call).Should().Be("TypeError: " + text);
        }

        /// <summary>What asks whether there is an array is C#'s, and the functions that give one bool are too.</summary>
        /// <exception cref="Exception">The assertion framework's failure exception.</exception>
        [NDScoped]
        [TestMethod]
        public void WhetherThereIsAnArray_IsCSharps()
        {
            using var scope = new AssertionScope();
            NDArray a = np.arange(3), nothing = null;
            (a is null, nothing is null, nothing?.size, a.Equals(null)).Should().Be((false, true, null, false));
            np.array_equal(a, nothing).Should().BeFalse();
            ((bool)(np.array(new[] { 1.0 }) == null)).Should().BeFalse("bool() of one element");
            ((Action)(() => _ = (bool)(a == null))).Should().Throw<Exception>("bool() of three").Which.Message.Should().Contain("ambiguous");
            (Bools(new NDArray(NPTypeCode.Int32) == null), Bools(null != new NDArray(NPTypeCode.Int32)), Bools(new NDArray(NPTypeCode.Int32) < null)).Should().Be(("() F", "() T", "() F"), "an array without a shape is no null either, and has nothing to order");

            np.where(np.array(new[] { 1.0, double.NaN }) == null, 0.0, 7.0).ToArray<double>().Should().Equal(7, 7);
            a[a == null].size.Should().Be(0);
            a[a != null].ToArray<long>().Should().Equal(0, 1, 2);
        }
    }
}
