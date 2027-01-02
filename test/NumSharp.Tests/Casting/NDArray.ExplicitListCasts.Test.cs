using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Numerics;
using System.Reflection;
using System.Text;
using static NumSharp.Tests.Casting.ExplicitManagedArrayCastSupport;

namespace NumSharp.Tests.Casting
{
    /// <summary>
    ///     Exhaustive coverage of NDArray's explicit casts into lists: <c>List&lt;T&gt;</c> and nested
    ///     <c>List&lt;List&lt;T&gt;&gt;</c> to depth 6 for the 15 dtypes and string (97 operators with <c>List&lt;object&gt;</c>)
    ///     - null, every rank, the same values as the matching array cast bit for bit (so astype's conversion, NaN payloads
    ///     and -0 included), every layout, empty axes, 0-d arrays, the text families (characters, byte strings one level
    ///     deeper, strings, missing values), <c>tolist()</c> itself, the capacity refusals, freshness and the binding routes.
    /// </summary>
    /// <remarks>
    ///     The list family shares the array casts' rules and helpers, so every value here is compared with the array cast of
    ///     the same shape - whose own values the array coverage tests hold to <c>astype</c> and NumPy. The owner chose the
    ///     family on 2026-12-16, on a page of its measured costs.
    /// </remarks>
    [TestClass]
    public class ExplicitListCastTests
    {
        /// <summary>The element types with a list family: the 15 dtypes, then string.</summary>
        private static readonly Type[] Elements = Dtypes.Select(ElementType).Append(typeof(string)).ToArray();

        /// <summary>
        ///     All 97 list conversions (the 15 dtypes and string at depths 1 to 6, plus <c>List&lt;object&gt;</c>) turn a null
        ///     NDArray into null - C# calls a user-defined conversion even for a null source.
        /// </summary>
        /// <exception cref="AssertFailedException">An operator throws, returns non-null, or one is missing.</exception>
        [TestMethod]
        public void EveryListOperator_ConvertsNullToNull()
        {
            var operators = typeof(NDArray).GetMethods(BindingFlags.Public | BindingFlags.Static)
                .Where(m => m.Name == "op_Explicit" && m.ReturnType.IsGenericType
                            && m.ReturnType.GetGenericTypeDefinition() == typeof(List<>))
                .ToArray();
            operators.Should().HaveCount(16 * MaxRank + 1);
            foreach (var op in operators)
                op.Invoke(null, new object[] { null }).Should().BeNull(op.ReturnType.ToString());
            foreach (var element in Elements)
                for (int depth = 1; depth <= MaxRank; depth++)
                    Operator(ListOf(element, depth)).Should().NotBeNull($"{ListSpelling(element, depth)} needs an operator");
            Operator(ListOf(element: typeof(object), 1)).Should().NotBeNull("(List<object>)nd is tolist()");
            Operator(ListOf(typeof(int), MaxRank + 1)).Should().BeNull("depth 7 is past MAX_RANK");
        }

        /// <summary>
        ///     Every list operator accepts exactly its own rank (a flat list also a 0-d array) and refuses every other rank
        ///     from 0 to 7 with the array casts' text naming the rank, the shape as a Python tuple, the target and its depth;
        ///     <c>List&lt;object&gt;</c> takes every rank, as <c>tolist()</c> does.
        /// </summary>
        /// <exception cref="AssertFailedException">An operator accepts a wrong rank, refuses its own, or words a refusal
        ///     differently.</exception>
        [TestMethod]
        public void EveryListOperator_RefusesEveryOtherRank_NamingTheShape()
        {
            foreach (var element in Elements)
            {
                for (int depth = 1; depth <= MaxRank; depth++)
                {
                    Type target = ListOf(element, depth);
                    string spelling = ListSpelling(element, depth);
                    for (int sourceRank = 0; sourceRank <= MaxRank + 1; sourceRank++)
                    {
                        long[] dims = Enumerable.Repeat(2L, sourceRank).ToArray();
                        NDArray source = sourceRank == 0 ? np.array(0.0) : np.zeros(new Shape(dims), typeof(double));
                        bool accepted = depth == 1 ? sourceRank <= 1 : sourceRank == depth;
                        if (accepted)
                        {
                            Cast(target, source).Should().BeOfType(target, $"{spelling} of a {sourceRank}-D array");
                            continue;
                        }
                        new Action(() => Cast(target, source)).Should().Throw<InvalidCastException>($"{spelling} of a {sourceRank}-D array")
                            .WithMessage($"Cannot convert a {sourceRank}-D array of shape {Tuple(dims)} to {spelling}, which has {depth} dimension{(depth == 1 ? "" : "s")}: use the cast whose rank equals the array's, or reshape the array first.");
                    }
                }
            }
            for (int rank = 0; rank <= MaxRank + 1; rank++)
            {
                NDArray source = rank == 0 ? np.array(0.0) : np.zeros(new Shape(Enumerable.Repeat(2L, rank).ToArray()), typeof(double));
                ((List<object>)source).Should().NotBeNull($"(List<object>) of a {rank}-D array is tolist()");
            }
        }

        /// <summary>
        ///     Every list operator that reads text as numbers or characters (the 12 number dtypes past <c>byte</c>, bool and
        ///     char, depths 1 to 6) accepts a str, bytes or StringDType array of exactly its rank (a flat list also 0-d; a
        ///     char list refuses a bytes array of its rank) and refuses every other rank from 0 to 7 with the shape's text.
        ///     The refused arrays hold text no number parses, so the refusal proves the rank is checked before any parse.
        /// </summary>
        /// <exception cref="AssertFailedException">An operator accepts a wrong rank, refuses its own, parses before it checks
        ///     the rank, or words a refusal differently.</exception>
        [TestMethod]
        public void TextSources_EveryParsingListOperator_RefusesEveryOtherRank()
        {
            foreach (var code in Dtypes.Where(c => c != NPTypeCode.Byte))
            {
                Type element = ElementType(code);
                for (int depth = 1; depth <= MaxRank; depth++)
                {
                    string spelling = ListSpelling(element, depth);
                    for (int sourceRank = 0; sourceRank <= MaxRank + 1; sourceRank++)
                    {
                        long[] dims = Enumerable.Repeat(2L, sourceRank).ToArray();
                        bool accepted = depth == 1 ? sourceRank <= 1 : sourceRank == depth;
                        foreach (var (name, source) in TextArrays(accepted ? "1" : "x", dims))
                        {
                            if (accepted && code == NPTypeCode.Char && name == "bytes")
                            {
                                new Action(() => Cast(ListOf(element, depth), source)).Should().Throw<InvalidCastException>($"{spelling} of a {sourceRank}-D bytes array")
                                    .WithMessage($"Cannot convert a bytes (|S1) array to {spelling}: its elements are byte strings, not characters;*");
                                continue;
                            }
                            if (accepted)
                            {
                                var list = (IList)Cast(ListOf(element, depth), source);
                                ListShape(list, depth).Should().Equal(sourceRank == 0 ? new long[] { 1 } : dims, $"{spelling} of {name}");
                                continue;
                            }
                            new Action(() => Cast(ListOf(element, depth), source)).Should().Throw<InvalidCastException>($"{spelling} of a {sourceRank}-D {name} array")
                                .WithMessage($"Cannot convert a {sourceRank}-D array of shape {Tuple(dims)} to {spelling}, which has {depth} dimension{(depth == 1 ? "" : "s")}: use the cast whose rank equals the array's, or reshape the array first.");
                        }
                    }
                }
            }
        }

        /// <summary>
        ///     For a source of every dtype (its special values: NaN payloads, -0, infinities, integer edges, decimal and
        ///     complex extremes, repeated to fill each shape), every list operator of every element type and depth holds
        ///     exactly the values of the array cast of the same shape - the flat <c>T[]</c> at depth 1, the jagged
        ///     <c>T[][]...</c> above it - bit for bit, nested in the source's shape.
        /// </summary>
        /// <param name="sourceType">The source dtype.</param>
        /// <exception cref="AssertFailedException">A list differs from the array cast in a value, a bit, or its shape.</exception>
        [TestMethod]
        [DataRow(NPTypeCode.Boolean)]
        [DataRow(NPTypeCode.Byte)]
        [DataRow(NPTypeCode.SByte)]
        [DataRow(NPTypeCode.Int16)]
        [DataRow(NPTypeCode.UInt16)]
        [DataRow(NPTypeCode.Int32)]
        [DataRow(NPTypeCode.UInt32)]
        [DataRow(NPTypeCode.Int64)]
        [DataRow(NPTypeCode.UInt64)]
        [DataRow(NPTypeCode.Char)]
        [DataRow(NPTypeCode.Half)]
        [DataRow(NPTypeCode.Single)]
        [DataRow(NPTypeCode.Double)]
        [DataRow(NPTypeCode.Decimal)]
        [DataRow(NPTypeCode.Complex)]
        public void EveryListOperator_HoldsTheArrayCastsValues_BitForBit(NPTypeCode sourceType)
        {
            NDArray specials = Specials(sourceType);
            foreach (var element in Elements)
            {
                for (int depth = 1; depth <= MaxRank; depth++)
                {
                    long[] dims = DimsFor(depth);
                    NDArray source = np.resize(specials, new Shape(dims));
                    Type arrayTarget = depth == 1 ? element.MakeArrayType() : Jagged(element, depth);
                    var list = (IList)Cast(ListOf(element, depth), source);
                    ListShape(list, depth).Should().Equal(dims, $"{sourceType} as {ListSpelling(element, depth)} keeps the shape");
                    ShouldBitEqual(FlattenList(list, depth), Flatten((Array)Cast(arrayTarget, source)),
                        $"{sourceType} as {ListSpelling(element, depth)}");
                }
            }
        }

        /// <summary>
        ///     Every layout - F order, transposed, stepped, reversed, a view that ends on its buffer's last element, a
        ///     broadcast (stride 0) - casts to the list of its rank as its logical C-order elements, for every dtype.
        /// </summary>
        /// <param name="dtype">The dtype under test.</param>
        /// <exception cref="AssertFailedException">A layout's elements come back in another order or value.</exception>
        [TestMethod]
        [DataRow(NPTypeCode.Boolean)]
        [DataRow(NPTypeCode.Byte)]
        [DataRow(NPTypeCode.SByte)]
        [DataRow(NPTypeCode.Int16)]
        [DataRow(NPTypeCode.UInt16)]
        [DataRow(NPTypeCode.Int32)]
        [DataRow(NPTypeCode.UInt32)]
        [DataRow(NPTypeCode.Int64)]
        [DataRow(NPTypeCode.UInt64)]
        [DataRow(NPTypeCode.Char)]
        [DataRow(NPTypeCode.Half)]
        [DataRow(NPTypeCode.Single)]
        [DataRow(NPTypeCode.Double)]
        [DataRow(NPTypeCode.Decimal)]
        [DataRow(NPTypeCode.Complex)]
        public void EveryLayout_ListsItsLogicalElements(NPTypeCode dtype)
        {
            Type element = ElementType(dtype);
            var m = np.arange(24).reshape(4, 6).astype(dtype);
            var a3 = np.arange(24).reshape(2, 3, 4).astype(dtype);
            var views = new (string Name, NDArray View)[]
            {
                ("1-D stepped reverse", np.arange(10).astype(dtype)["::-3"]),
                ("1-D strided column", m[":, 2"]),
                ("1-D broadcast", np.broadcast_to(np.array(5).astype(dtype), new Shape(4))),
                ("2-D F", np.asfortranarray(m)),
                ("2-D transposed", m.T),
                ("2-D stepped", m["::2, 1::2"]),
                ("2-D reversed", m["::-1, ::-1"]),
                ("2-D tail view", m["2:, 3:"]),
                ("2-D broadcast", np.broadcast_to(m["1"], new Shape(3, 6))),
                ("3-D transposed", a3.T),
                ("3-D stepped reversed", a3[":, ::2, ::-1"]),
                ("3-D broadcast", np.broadcast_to(a3["0"], new Shape(2, 3, 4))),
            };
            foreach (var (name, view) in views)
            {
                var list = (IList)Cast(ListOf(element, view.ndim), view);
                ListShape(list, view.ndim).Should().Equal(view.shape, name);
                ShouldBitEqual(FlattenList(list, view.ndim), Boxed(view.copy()), $"{name} {dtype}");
            }
        }

        /// <summary>
        ///     A 0-d array is a one-element flat list for every element type (and refused by every nested depth); a
        ///     zero-length axis at every position of every rank gives lists of the given lengths down to the empty level,
        ///     for numbers, strings and <c>tolist()</c> alike.
        /// </summary>
        /// <exception cref="AssertFailedException">A level has the wrong length, or a cast throws.</exception>
        [TestMethod]
        public void ZeroDAndEmptyAxes_GiveTheExactStructure()
        {
            ((List<int>)np.array(7)).Should().Equal(7);
            ((List<string>)np.array(7)).Should().Equal("7");
            ((List<double>)np.array(new[] { 1.5 })["0"]).Should().Equal(1.5);
            ((List<object>)np.array(7)).Should().Equal(7);
            ((List<int>)np.zeros(new Shape(0), typeof(int))).Should().BeEmpty();
            ((List<string>)np.zeros(new Shape(0), typeof(int))).Should().BeEmpty();
            ((List<object>)np.zeros(new Shape(0), typeof(int))).Should().BeEmpty();
            for (int rank = 2; rank <= MaxRank; rank++)
            {
                for (int zero = 0; zero < rank; zero++)
                {
                    long[] dims = DimsFor(rank);
                    dims[zero] = 0;
                    var source = np.zeros(new Shape(dims), typeof(int));
                    long[] expected = dims.Take(zero + 1).ToArray();   // the walk ends at the empty level
                    ListShape((IList)Cast(ListOf(typeof(int), rank), source), rank).Should().Equal(expected, $"{Tuple(dims)} as int lists");
                    ListShape((IList)Cast(ListOf(typeof(string), rank), source), rank).Should().Equal(expected, $"{Tuple(dims)} as string lists");
                    ListShape((List<object>)source, rank).Should().Equal(expected, $"{Tuple(dims)} as tolist()");
                }
            }
        }

        /// <summary>
        ///     The text families at every depth hold the array casts' values: <c>List&lt;string&gt;</c> from str, bytes,
        ///     StringDType, int32, char and decimal sources; <c>List&lt;char&gt;</c> from one-character str and StringDType;
        ///     text parsed into numbers as <c>astype</c> parses it, truthiness included.
        /// </summary>
        /// <exception cref="AssertFailedException">A text, a character or a parsed value differs from the array cast's.</exception>
        [TestMethod]
        public void TextFamilies_EveryDepth_HoldTheArrayCastsValues()
        {
            for (int depth = 1; depth <= MaxRank; depth++)
            {
                long[] dims = DimsFor(depth);
                int size = Size(dims);
                var shape = new Shape(dims);
                string[] texts = Enumerable.Range(0, size).Select(k => "s" + k.ToString(CultureInfo.InvariantCulture)).ToArray();
                string[] letters = Enumerable.Range(0, size).Select(k => ((char)('a' + k % 26)).ToString()).ToArray();
                var stringSources = new (string Name, NDArray Source)[]
                {
                    ("str", np.array(texts).reshape(shape)),
                    ("bytes", np.array(texts, "S3").reshape(shape)),
                    ("StringDType", np.array(texts.Cast<object>().ToArray(), np.dtypes.StringDType()).reshape(shape)),
                    ("int32", np.arange(size).astype(NPTypeCode.Int32).reshape(shape)),
                    ("char", np.arange(65, 65 + size).astype(NPTypeCode.Char).reshape(shape)),
                    ("decimal", np.array(Enumerable.Range(0, size).Select(k => k * 0.25m).ToArray()).reshape(shape)),
                };
                Type stringArray = depth == 1 ? typeof(string[]) : Jagged(typeof(string), depth);
                foreach (var (name, source) in stringSources)
                {
                    var list = (IList)Cast(ListOf(typeof(string), depth), source);
                    ListShape(list, depth).Should().Equal(dims, name);
                    FlattenList(list, depth).Should().Equal(Flatten((Array)Cast(stringArray, source)), $"{name} as {ListSpelling(typeof(string), depth)}");
                }

                Type charArray = depth == 1 ? typeof(char[]) : Jagged(typeof(char), depth);
                foreach (var source in new[] { np.array(letters).reshape(shape), np.array(letters.Cast<object>().ToArray(), np.dtypes.StringDType()).reshape(shape) })
                {
                    var chars = (IList)Cast(ListOf(typeof(char), depth), source);
                    FlattenList(chars, depth).Should().Equal(Flatten((Array)Cast(charArray, source)), $"characters at depth {depth}");
                }

                var digits = np.array(Enumerable.Range(0, size).Select(k => (k - 3).ToString(CultureInfo.InvariantCulture)).ToArray()).reshape(shape);
                foreach (var element in new[] { typeof(int), typeof(double), typeof(decimal), typeof(Complex), typeof(bool) })
                {
                    Type arrayTarget = depth == 1 ? element.MakeArrayType() : Jagged(element, depth);
                    ShouldBitEqual(FlattenList((IList)Cast(ListOf(element, depth), digits), depth), Flatten((Array)Cast(arrayTarget, digits)),
                        $"parsed digits as {ListSpelling(element, depth)}");
                }
            }
            ((List<bool>)np.array(new[] { "False", "", "0" })).Should().Equal(true, false, true);
            new Action(() => _ = (List<int>)np.array(new[] { "12", "abc" })).Should().Throw<ValueError>()
                .WithMessage("invalid literal for int() with base 10*abc*");
        }

        /// <summary>
        ///     Byte strings at every rank from 0 to 5 (depths 2 to 6): each element's bytes as a <c>List&lt;byte&gt;</c> one
        ///     level deeper than the rank (a 0-d array as one element; str and StringDType ASCII-encoded), the same bytes as
        ///     the jagged byte cast; every wrong depth, the flat <c>List&lt;byte&gt;</c> included, refused with the text that
        ///     names the list form that works.
        /// </summary>
        /// <exception cref="AssertFailedException">A byte string, a refusal or its text differs.</exception>
        [TestMethod]
        public void ByteStrings_EveryRank_AndEveryWrongDepthRefused()
        {
            for (int rank = 0; rank <= MaxRank - 1; rank++)
            {
                long[] dims = rank == 0 ? Array.Empty<long>() : DimsFor(rank);
                int size = Size(dims);
                string[] texts = Enumerable.Range(0, size).Select(k => "s" + k.ToString(CultureInfo.InvariantCulture)).ToArray();
                NDArray source = rank == 0 ? np.array("s0", "S2") : np.array(texts, "S3").reshape(new Shape(dims));
                int depth = System.Math.Max(rank, 1) + 1;   // System's: inside NumSharp.Tests, Math names a namespace
                var list = (IList)Cast(ListOf(typeof(byte), depth), source);
                var leaves = FlattenList(list, depth - 1).Cast<List<byte>>().Select(b => b.ToArray()).ToList();
                leaves.Select(b => Encoding.ASCII.GetString(b)).Should().Equal(texts, $"rank {rank} bytes");
                ByteStrings((Array)Cast(Jagged(typeof(byte), depth), source), depth).Should().BeEquivalentTo(leaves, o => o.WithStrictOrdering());

                string expectedForm = string.Concat(Enumerable.Repeat("List<", depth)) + "byte" + new string('>', depth);
                for (int wrong = 1; wrong <= MaxRank; wrong++)
                {
                    if (wrong == depth)
                        continue;
                    string spelling = ListSpelling(typeof(byte), wrong);
                    new Action(() => Cast(ListOf(typeof(byte), wrong), source)).Should().Throw<InvalidCastException>($"{spelling} of a {rank}-D bytes array")
                        .WithMessage($"Cannot convert a {rank}-D text array of shape {Tuple(dims)} to {spelling}: a text's bytes are one List<byte> per element, so this array's bytes are {expectedForm}; parse numbers with astype(np.uint8) instead.");
                }
            }
            var unicode = np.array(new[] { "ab", "c" });
            ((List<List<byte>>)unicode)[0].Should().Equal((byte)'a', (byte)'b');
            new Action(() => _ = (List<List<byte>>)np.array(new[] { "é" })).Should().Throw<UnicodeEncodeError>();
        }

        /// <summary>
        ///     StringDType missing values in every family: a non-string NA object (None, NaN) is null in a string list and in
        ///     a byte-string list, a string NA object reads as itself, a character list refuses a missing value, a parsing
        ///     list raises NumPy's missing-data error, and <c>List&lt;object&gt;</c> holds the NA object itself.
        /// </summary>
        /// <exception cref="AssertFailedException">A missing value reads differently.</exception>
        [TestMethod]
        public void MissingValues_EveryFamily()
        {
            var none = np.array(new object[] { "a", null }, np.dtypes.StringDType(na_object: null));
            ((List<string>)none).Should().Equal(new[] { "a", null });
            ((List<List<byte>>)none)[1].Should().BeNull();
            ((List<object>)none).Should().Equal(new object[] { "a", null });
            new Action(() => _ = (List<char>)none).Should().Throw<InvalidCastException>().WithMessage("*missing value (NA) at (1,)*");
            var digits = np.array(new object[] { "1", null }, np.dtypes.StringDType(na_object: null));
            new Action(() => _ = (List<int>)digits).Should().Throw<ValueError>()
                .WithMessage("Arrays with missing data cannot be converted to a non-nullable type");

            var named = np.array(new object[] { "a", "N/A" }, np.dtypes.StringDType(na_object: "N/A"));
            ((List<string>)named).Should().Equal("a", "N/A");
        }

        /// <summary>
        ///     <c>(List&lt;object&gt;)nd</c> IS <c>tolist()</c>: the same nested <c>List&lt;object&gt;</c> structure and elements
        ///     for numbers, text and missing values at every rank (a 0-d array as a one-element list), fresh per call.
        /// </summary>
        /// <exception cref="AssertFailedException">The structure or an element differs from <c>tolist()</c>.</exception>
        [TestMethod]
        public void ObjectList_IsToList_EveryRank()
        {
            for (int rank = 1; rank <= MaxRank; rank++)
            {
                long[] dims = DimsFor(rank);
                var sources = new[]
                {
                    np.arange(Size(dims)).reshape(new Shape(dims)),
                    np.resize(Specials(NPTypeCode.Double), new Shape(dims)),
                    np.resize(Specials(NPTypeCode.Complex), new Shape(dims)),
                    np.resize(np.array(new[] { "x", "yy" }), new Shape(dims)),
                    np.resize(np.array(new[] { "x", "yy" }, "S2"), new Shape(dims)),
                };
                foreach (var source in sources)
                {
                    var list = (List<object>)source;
                    var expected = (List<object>)source.tolist();
                    ListShape(list, rank).Should().Equal(dims);
                    ShouldBitEqual(FlattenList(list, rank), FlattenList(expected, rank), $"{source.dtype} rank {rank}");
                    list.Should().NotBeSameAs((List<object>)source, "each cast builds fresh lists");
                }
            }
            ((List<object>)np.array(new[] { "a" }, "S1"))[0].Should().BeOfType<byte[]>("a bytes element reads as tolist() reads it");
            ((List<object>)np.array(2.5))[0].Should().Be(2.5);
        }

        /// <summary>
        ///     An axis no list can hold is refused before any element is read on every list route; a total no single .NET
        ///     array holds - a broadcast whose two axes each fit an int - is refused before anything is allocated wherever
        ///     every element lands in ONE .NET array: a rectangular result (strings, characters, numbers). Every nested
        ///     result is written row by row straight from the buffer (2026-12-18/19: no flat copy, no staged element
        ///     objects) - the number lists, the parse lists, the string lists and jagged strings, and the character and
        ///     byte-string lists and jagged arrays - so it has no total limit, like the jagged number casts: each list or leaf
        ///     holds at most int.MaxValue elements. Those are not run here: 2^31 + 2 elements would really be built.
        /// </summary>
        /// <exception cref="AssertFailedException">A route reads, allocates or refuses differently.</exception>
        [TestMethod]
        public void Capacity_IsRefusedBeforeAnyElementIsRead()
        {
            var longAxis = np.broadcast_to(np.array(1), new Shape(1L << 31));
            foreach (var act in new Action[] { () => _ = (List<int>)longAxis, () => _ = (List<string>)longAxis, () => _ = (List<object>)longAxis })
                act.Should().Throw<InvalidOperationException>().WithMessage("Dimension 0 has length 2147483648*");
            var longText = np.broadcast_to(np.array(new[] { "a" }), new Shape(1L << 31));
            foreach (var act in new Action[] { () => _ = (List<char>)longText, () => _ = (List<List<byte>>)longText, () => _ = (List<int>)longText })
                act.Should().Throw<InvalidOperationException>().WithMessage("Dimension 0 has length 2147483648*");

            // Two axes that fit an int, 2^31 + 2 elements in all, over a one-element buffer.
            var shape = new Shape(2, (1L << 30) + 1);
            var numbers = np.broadcast_to(np.array(1), shape);
            var text = np.broadcast_to(np.array(new[] { "a" }), shape);
            string maxLength = "Array size 2147483650 exceeds Array.MaxLength (2147483591)*";
            foreach (var act in new Action[] { () => _ = (string[,])text, () => _ = (string[,])numbers, () => _ = (char[,])text })
                act.Should().Throw<InvalidOperationException>().WithMessage(maxLength);
        }

        /// <summary>
        ///     The total-size guard sits exactly at <see cref="Array.MaxLength"/>: an array of that many elements passes it,
        ///     one more is refused with the guard's text. Checked on the guard itself (it reads only the size), because past
        ///     the guard a cast of that many elements would really allocate them - the broadcasts here hold one element.
        /// </summary>
        /// <exception cref="AssertFailedException">The guard refuses Array.MaxLength or accepts one more.</exception>
        [TestMethod]
        public void TotalGuard_RefusesExactlyPastArrayMaxLength()
        {
            var guard = typeof(NDArray).GetMethod("ThrowIfMoreElementsThanAnArrayHolds", BindingFlags.NonPublic | BindingFlags.Static);
            guard.Should().NotBeNull("the total-size guard every flattening route calls");
            var atLimit = np.broadcast_to(np.array(1), new Shape(Array.MaxLength));
            new Action(() => guard.Invoke(null, new object[] { atLimit })).Should().NotThrow("Array.MaxLength elements fit one array");
            var pastLimit = np.broadcast_to(np.array(1), new Shape(Array.MaxLength + 1L));
            new Action(() => Invoke(guard, pastLimit)).Should().Throw<InvalidOperationException>()
                .WithMessage($"Array size {Array.MaxLength + 1L} exceeds Array.MaxLength ({Array.MaxLength}); this cast reads every element into one .NET array, which cannot hold it.");

            static void Invoke(MethodInfo method, NDArray nd)
            {
                try
                {
                    method.Invoke(null, new object[] { nd });
                }
                catch (TargetInvocationException e)
                {
                    // The guard's own exception, not reflection's wrapper.
                    System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(e.InnerException!).Throw();
                }
            }
        }

        /// <summary>
        ///     Every cast builds fresh lists at every level, none shared with the array, another cast or each other: writing
        ///     into a result changes neither the source nor the next cast's result.
        /// </summary>
        /// <exception cref="AssertFailedException">A list is shared, or a write leaks.</exception>
        [TestMethod]
        public void Results_AreFreshAndUnshared()
        {
            var source = np.arange(6).astype(NPTypeCode.Int32).reshape(2, 3);
            var first = (List<List<int>>)source;
            var second = (List<List<int>>)source;
            first.Should().NotBeSameAs(second);
            first[0].Should().NotBeSameAs(second[0]);
            first[0].Should().NotBeSameAs(first[1]);
            first[0][0] = 99;
            second[0][0].Should().Be(0);
            ((int)source[0, 0]).Should().Be(0);
            first[0].Capacity.Should().Be(3, "each row's list is sized to the row");

            var strings = (List<List<string>>)np.array(new[,] { { "a", "b" } });
            strings[0][0] = "z";
            ((List<List<string>>)np.array(new[,] { { "a", "b" } }))[0][0].Should().Be("a");
        }

        /// <summary>
        ///     Every way C# reaches the list operators - an <c>NDMatrix</c> and a typed <c>NDArray&lt;T&gt;</c> (subclasses
        ///     bind the base's operators), <c>dynamic</c> - and the documented limits: a cast to a class derived from
        ///     <c>List&lt;T&gt;</c> binds the <c>List&lt;T&gt;</c> operator plus a downcast that fails, and a cast to an
        ///     interface (<c>IList&lt;T&gt;</c>, <c>IEnumerable&lt;T&gt;</c>) can have no operator, so it stays the built-in
        ///     reference conversion, which always throws. A number source of a foreign storage defers to
        ///     <c>(Array)</c>'s failure.
        /// </summary>
        /// <exception cref="AssertFailedException">A route binds or behaves differently than documented.</exception>
        [TestMethod]
        public void EveryBindingRoute_BehavesAsDocumented()
        {
            var matrix = np.asmatrix(np.array(new double[,] { { 1, 2 }, { 3, 4 } }));
            ((List<List<double>>)matrix)[1].Should().Equal(3.0, 4.0);
            var typed = np.arange(3).astype(NPTypeCode.Int32).MakeGeneric<int>();
            ((List<long>)typed).Should().Equal(0L, 1L, 2L);
            dynamic viaDynamic = np.array(new[] { 1, 2 });
            List<int> fromDynamic = (List<int>)viaDynamic;
            fromDynamic.Should().Equal(1, 2);

            var vector = np.array(new[] { 1, 2 });
            new Action(() => _ = (DerivedList)vector).Should().Throw<InvalidCastException>()
                .WithMessage("*List`1[System.Int32]*DerivedList*", "a derived list binds List<int> and a downcast");
            new Action(() => _ = (IList<int>)vector).Should().Throw<InvalidCastException>()
                .WithMessage("*NumSharp.NDArray*IList`1*", "no operator can target an interface");
            new Action(() => _ = (IEnumerable<int>)vector).Should().Throw<InvalidCastException>();

            var foreign = new NDArray(new NumSharp.Backends.UnmanagedStorage(typeof(DateTime)));
            Exception reference = null;
            try { _ = (Array)foreign; } catch (Exception e) { reference = e; }
            reference.Should().NotBeNull();
            foreach (var element in Dtypes.Select(ElementType))
                for (int depth = 1; depth <= MaxRank; depth++)
                    new Action(() => Cast(ListOf(element, depth), foreign)).Should().Throw<Exception>()
                        .Which.Should().BeOfType(reference.GetType(), $"{ListSpelling(element, depth)} defers to (Array)");
        }

        /// <summary>A class derived from <c>List&lt;int&gt;</c>: no operator targets it.</summary>
        private sealed class DerivedList : List<int>
        {
        }
    }
}
