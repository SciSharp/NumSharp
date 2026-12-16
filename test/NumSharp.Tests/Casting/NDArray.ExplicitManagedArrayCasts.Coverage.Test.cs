using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using System.Reflection;
using static NumSharp.Tests.Casting.ExplicitManagedArrayCastSupport;

namespace NumSharp.Tests.Casting
{
    /// <summary>
    ///     Exhaustive coverage of NDArray's explicit casts into C# arrays, number side: every operator (15 dtypes and
    ///     string × vector, jagged 2-6, rectangular 2-6, plus <c>object[]</c>) against null, against every rank, against
    ///     every source dtype with special values (bit for bit against <c>astype</c>), against every memory layout, empty
    ///     axes at every position, 0-d arrays, axes past <see cref="int.MaxValue"/>, the freshness of the result, and every
    ///     route C# binds a cast through (subclasses, <c>dynamic</c>, generic type parameters).
    /// </summary>
    /// <remarks>
    ///     The text half (str / bytes / StringDType sources, char grids, byte strings, the string casts, missing values) is
    ///     <see cref="ExplicitManagedArrayTextCoverageTests"/>; what compiles and which operator a cast binds is
    ///     <see cref="ExplicitManagedArrayCastCompileTests"/>. Conversions are compared with <c>astype</c> because "numbers
    ///     convert exactly as astype does" is the contract; <c>astype</c> itself is held to NumPy by its own tests.
    /// </remarks>
    [TestClass]
    public class ExplicitManagedArrayCastCoverageTests
    {
        /// <summary>
        ///     All 177 array-returning conversions (15 dtypes and string in 11 shapes, plus <c>object[]</c>) turn a null
        ///     NDArray into null - C# calls a user-defined conversion even for a null source.
        /// </summary>
        /// <exception cref="AssertFailedException">An operator throws or returns non-null.</exception>
        [TestMethod]
        public void EveryOperator_ConvertsNullToNull()
        {
            var operators = typeof(NDArray).GetMethods(BindingFlags.Public | BindingFlags.Static)
                .Where(m => m.Name == "op_Explicit" && m.ReturnType.IsArray && m.GetParameters() is { Length: 1 } p
                            && p[0].ParameterType == typeof(NDArray))
                .ToArray();
            operators.Should().HaveCount(16 * 11 + 1);
            foreach (var op in operators)
                op.Invoke(null, new object[] { null }).Should().BeNull(op.ReturnType.ToString());
        }

        /// <summary>
        ///     Every operator accepts exactly its own rank (a vector also a 0-d array) and refuses every other rank from 0
        ///     to 7 with InvalidCastException naming the array's rank, its shape as a Python tuple, the target and the
        ///     target's rank - never padding, flattening or nesting differently.
        /// </summary>
        /// <exception cref="AssertFailedException">An operator accepts a wrong rank, refuses its own, or words a refusal
        ///     differently.</exception>
        [TestMethod]
        public void EveryOperator_RefusesEveryOtherRank_NamingTheShape()
        {
            foreach (var element in Dtypes.Select(ElementType).Append(typeof(string)))
            {
                foreach (var (kind, rank, target) in Targets(element))
                {
                    for (int sourceRank = 0; sourceRank <= MaxRank + 1; sourceRank++)
                    {
                        long[] dims = Enumerable.Repeat(2L, sourceRank).ToArray();
                        NDArray source = sourceRank == 0 ? np.array(0.0) : np.zeros(new Shape(dims), typeof(double));
                        bool accepted = kind == "vector" ? sourceRank <= 1 : sourceRank == rank;
                        if (accepted)
                        {
                            Cast(target, source).Should().BeAssignableTo(target, $"{target} of a {sourceRank}-D array");
                            continue;
                        }
                        string spelling = Spelling(element, kind, rank);
                        new Action(() => Cast(target, source)).Should().Throw<InvalidCastException>($"{spelling} of a {sourceRank}-D array")
                            .WithMessage($"Cannot convert a {sourceRank}-D array of shape {Tuple(dims)} to {spelling}, which has {rank} dimension{(rank == 1 ? "" : "s")}: use the cast whose rank equals the array's, or reshape the array first.");
                    }
                }
            }
        }

        /// <summary>
        ///     For every dtype, a same-dtype vector (0-d and 1-D) and rectangular cast (ranks 2-6) returns an array of the same
        ///     type and elements as the <c>(Array)</c> conversion - the result such a cast had before it had an operator.
        /// </summary>
        /// <param name="dtype">The dtype under test.</param>
        /// <exception cref="AssertFailedException">A type or an element differs from <c>(Array)nd</c>'s.</exception>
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
        public void SameDtype_VectorAndRectangular_EqualTheArrayConversion(NPTypeCode dtype)
        {
            foreach (var (kind, rank, target) in Targets(ElementType(dtype)).Where(t => t.Kind != "jagged"))
            {
                foreach (int sourceRank in kind == "vector" ? new[] { 0, 1 } : new[] { rank })
                {
                    NDArray source = sourceRank == 0
                        ? np.array(7).astype(dtype)
                        : np.arange(Size(DimsFor(sourceRank))).reshape(new Shape(DimsFor(sourceRank))).astype(dtype);
                    var viaArray = (Array)source;
                    var viaOperator = (Array)Cast(target, source);
                    viaOperator.GetType().Should().Be(viaArray.GetType(), $"{target} of a {sourceRank}-D {dtype}");
                    ShouldBitEqual(viaOperator.Cast<object>().ToList(), viaArray.Cast<object>().ToList(), $"{target} of a {sourceRank}-D {dtype}");
                }
            }
        }

        /// <summary>
        ///     Special values of one source dtype (signed zeros, halves, every integer width's edges, 2^53 + 1, NaN, the
        ///     infinities, float16's subnormal and its overflow, decimal's extremes, complex parts) cast into all 15 target
        ///     dtypes as a vector, a jagged and a rectangular array give exactly <c>astype</c>'s elements, bit for bit.
        /// </summary>
        /// <param name="sourceType">The source dtype.</param>
        /// <exception cref="AssertFailedException">An element differs from <c>astype</c>'s in any bit.</exception>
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
        public void OtherDtype_ConvertsExactlyAsAstype_BitForBit(NPTypeCode sourceType)
        {
            NDArray specials = Specials(sourceType);
            long n = specials.size;
            foreach (NPTypeCode targetType in Dtypes)
            {
                Type element = ElementType(targetType);
                object[] expected = Boxed(specials.astype(targetType));
                var shapes = new (string Kind, NDArray Source, Type Target)[]
                {
                    ("vector", specials, element.MakeArrayType()),
                    ("jagged", specials.reshape(2, n / 2), Jagged(element, 2)),
                    ("rect", specials.reshape(2, n / 2), element.MakeArrayType(2)),
                };
                foreach (var (kind, source, target) in shapes)
                    ShouldBitEqual(Flatten((Array)Cast(target, source)), expected, $"{sourceType} -> {targetType} as {kind}");
            }
        }

        /// <summary>
        ///     Every layout - C order, F order, transposed, stepped, reversed, a view that ends on its buffer's last element,
        ///     a broadcast (stride 0) - casts to the vector, jagged and rectangular targets of its rank (1, 2 and 3) as its
        ///     logical C-order elements, for every dtype.
        /// </summary>
        /// <param name="dtype">The dtype under test.</param>
        /// <exception cref="AssertFailedException">A layout's elements come back in another order or another value.</exception>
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
        public void EveryLayout_CastsItsLogicalElements(NPTypeCode dtype)
        {
            Type element = ElementType(dtype);
            var m = np.arange(24).reshape(4, 6).astype(dtype);
            var a3 = np.arange(24).reshape(2, 3, 4).astype(dtype);
            var views = new (string Name, NDArray View)[]
            {
                ("1-D stepped reverse", np.arange(10).astype(dtype)["::-3"]),
                ("1-D strided column", m[":, 2"]),
                ("1-D tail of a row", m["3, 2:"]),
                ("1-D broadcast", np.broadcast_to(np.array(5).astype(dtype), new Shape(4))),
                ("2-D C", m),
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
                object[] expected = Boxed(view.copy());
                var targets = view.ndim == 1
                    ? new[] { element.MakeArrayType() }
                    : new[] { Jagged(element, view.ndim), element.MakeArrayType(view.ndim) };
                foreach (var target in targets)
                    ShouldBitEqual(Flatten((Array)Cast(target, view)), expected, $"{name} {dtype} as {target}");
            }
        }

        /// <summary>
        ///     A zero-length axis at every position of every rank gives the exact structure: a jagged result has the given
        ///     length at each level down to the empty one, a rectangular result has every length, the string and
        ///     <c>object[]</c> casts nest the same way, and a 0-length vector is an empty array.
        /// </summary>
        /// <exception cref="AssertFailedException">A level has the wrong length, or a cast throws.</exception>
        [TestMethod]
        public void ZeroLengthAxis_AtEveryPosition_GivesTheExactStructure()
        {
            ((int[])np.zeros(new Shape(0), typeof(int))).Should().BeEmpty();
            ((string[])np.zeros(new Shape(0), typeof(int))).Should().BeEmpty();
            ((object[])np.zeros(new Shape(0), typeof(int))).Should().BeEmpty();
            for (int rank = 2; rank <= MaxRank; rank++)
            {
                for (int zero = 0; zero < rank; zero++)
                {
                    long[] dims = DimsFor(rank);
                    dims[zero] = 0;
                    var source = np.zeros(new Shape(dims), typeof(int));
                    string because = $"shape {Tuple(dims)}";

                    CheckLevels((Array)Cast(Jagged(typeof(int), rank), source), dims, 0, because);
                    CheckLevels((Array)Cast(Jagged(typeof(string), rank), source), dims, 0, because);
                    CheckLevels((Array)Cast(typeof(object[]), source), dims, 0, because);
                    var rect = (Array)Cast(typeof(int).MakeArrayType(rank), source);
                    for (int d = 0; d < rank; d++)
                        rect.GetLength(d).Should().Be((int)dims[d], because);
                }
            }

            static void CheckLevels(Array level, long[] dims, int axis, string because)
            {
                level.Length.Should().Be((int)dims[axis], $"{because}, axis {axis}");
                if (axis + 1 < dims.Length)
                    foreach (object child in level)
                        CheckLevels((Array)child, dims, axis + 1, because);
            }
        }

        /// <summary>
        ///     A 0-d array of every dtype casts to its vector (and to <c>string[]</c> and <c>object[]</c>) as one element,
        ///     and every jagged and rectangular operator refuses it as a 0-D array of shape <c>()</c>.
        /// </summary>
        /// <exception cref="AssertFailedException">A 0-d cast gives another length or element, or a refusal is missing.</exception>
        [TestMethod]
        public void ZeroD_IsAOneElementVector_AndRefusedByEveryOtherShape()
        {
            foreach (NPTypeCode dtype in Dtypes)
            {
                var scalar = np.array(7).astype(dtype);
                object element = Boxed(scalar)[0];
                foreach (var (kind, rank, target) in Targets(ElementType(dtype)))
                {
                    if (kind == "vector")
                    {
                        ShouldBitEqual(((Array)Cast(target, scalar)).Cast<object>().ToList(), new[] { element }, $"{dtype} 0-d as {target}");
                        continue;
                    }
                    new Action(() => Cast(target, scalar)).Should().Throw<InvalidCastException>()
                        .WithMessage($"Cannot convert a 0-D array of shape () to *, which has {rank} dimensions*");
                }
                ((string[])scalar).Should().ContainSingle();
                ((object[])scalar).Should().ContainSingle().Which.Should().Be(element);
            }
        }

        /// <summary>
        ///     A broadcast view with an axis longer than <see cref="int.MaxValue"/> (2^31 elements over one stored value) is
        ///     refused by every cast family with InvalidOperationException BEFORE a single element is read: the number
        ///     casts, the string, char and byte-string casts of text, and <c>object[]</c>.
        /// </summary>
        /// <exception cref="AssertFailedException">A cast does not refuse, or refuses with another exception (an
        ///     OutOfMemoryException would mean it started building the elements).</exception>
        [TestMethod]
        public void AxisPastIntMax_IsRefusedBeforeAnyElementIsRead()
        {
            long huge = 1L << 31;
            var ints1 = np.broadcast_to(np.array(1), new Shape(huge));
            var ints2 = np.broadcast_to(np.array(1), new Shape(2, huge));
            var text1 = np.broadcast_to(np.array("a"), new Shape(huge));
            var text2 = np.broadcast_to(np.array("a"), new Shape(2, huge));
            var refusals = new (string Name, Action Act)[]
            {
                ("(int[])", () => _ = (int[])ints1), ("(int[][])", () => _ = (int[][])ints2), ("(int[,])", () => _ = (int[,])ints2),
                ("(string[]) of text", () => _ = (string[])text1), ("(string[][]) of text", () => _ = (string[][])text2),
                ("(string[,]) of text", () => _ = (string[,])text2), ("(char[])", () => _ = (char[])text1),
                ("(char[][])", () => _ = (char[][])text2), ("(char[,])", () => _ = (char[,])text2),
                ("(byte[][]) of text", () => _ = (byte[][])text1), ("(byte[][][]) of text", () => _ = (byte[][][])text2),
                ("(object[]) of text", () => _ = (object[])text1), ("(object[]) of numbers", () => _ = (object[])ints2),
            };
            foreach (var (name, act) in refusals)
                act.Should().Throw<InvalidOperationException>(name).WithMessage("*exceeds int.MaxValue*");
        }

        /// <summary>
        ///     Every cast returns a fresh copy: writing the result leaves the source alone, writing the source leaves an
        ///     earlier result alone, two casts give two distinct arrays (every jagged row, byte string and nested object row
        ///     distinct too), and a broadcast's rows are distinct arrays even though they read one memory row.
        /// </summary>
        /// <exception cref="AssertFailedException">A result aliases its source or another result.</exception>
        [TestMethod]
        public void Results_AreFreshAndUnshared()
        {
            var source = np.arange(6).astype(NPTypeCode.Int32).reshape(2, 3);
            var jagged = (int[][])source;
            var again = (int[][])source;
            jagged[0][0] = 99;
            source.ToArray<int>()[0].Should().Be(0, "writing the result must not write the source");
            source[1, 1] = 77;
            jagged[1][1].Should().Be(4, "writing the source must not write an earlier result");
            again.Should().NotBeSameAs(jagged);
            again[0].Should().NotBeSameAs(jagged[0]);

            var vector = (int[])np.array(new[] { 1, 2 });
            ((int[])np.array(new[] { 1, 2 })).Should().NotBeSameAs(vector);
            var rect = (int[,])source;
            rect[0, 0] = -5;
            source.ToArray<int>()[0].Should().Be(0);

            var bytes = np.array(new[] { "ab", "c" }, "S2");
            var b1 = (byte[][])bytes;
            b1[0][0] = (byte)'Z';
            var b2 = (byte[][])bytes;
            b2[0][0].Should().Be((byte)'a', "each cast reads fresh byte strings");
            b2[0].Should().NotBeSameAs(b1[0]);

            var broadcast = (double[][])np.broadcast_to(np.array(new[] { 1.0, 2.0 }), new Shape(3, 2));
            Leaves(broadcast).Distinct(ReferenceEqualityComparer.Instance).Should().HaveCount(3);

            var nested = (object[])source;
            ((object[])nested[0])[0] = "x";
            ((object[])((object[])source)[0])[0].Should().Be(0);
            ((object[])source).Should().NotBeSameAs(nested);
        }

        /// <summary>
        ///     Every way C# reaches the operators: a typed <c>NDArray&lt;T&gt;</c> and an <c>NDMatrix</c> (subclasses bind
        ///     the base class's operators), <c>dynamic</c> (the runtime binder finds them by return type), and the documented
        ///     limits of a cast with no exact operator, which binds the most specific operator converting into its target
        ///     plus a downcast: <c>(object[])</c> (<c>tolist()</c>) for an array of reference elements - a jagged cast deeper
        ///     than 6, a generic <c>(T[][])</c>, a class-constrained generic <c>(T[])</c>, <c>(Exception[])</c> - whose nested
        ///     <c>object[]</c> never passes the downcast; <c>(Array)</c> otherwise - rank 7 and an unconstrained generic
        ///     <c>(T[])</c> - which passes for the array's own dtype and rank only. <c>(object)</c> stays the reference
        ///     conversion.
        /// </summary>
        /// <exception cref="AssertFailedException">A route binds differently than documented.</exception>
        [TestMethod]
        public void EveryBindingRoute_BehavesAsDocumented()
        {
            var matrix = np.asmatrix(np.array(new double[,] { { 1, 2 }, { 3, 4 } }));
            matrix.Should().BeAssignableTo<NDMatrix>();
            ((double[][])matrix)[1].Should().Equal(3.0, 4.0);
            ((double[,])matrix)[0, 1].Should().Be(2.0);
            new Action(() => _ = (double[])matrix).Should().Throw<InvalidCastException>();

            var typed = np.arange(4).astype(NPTypeCode.Int32).MakeGeneric<int>();
            ((long[])typed).Should().Equal(0L, 1L, 2L, 3L);

            dynamic viaDynamic = np.array(new[] { 1, 2, 3 });
            int[] fromDynamic = (int[])viaDynamic;
            fromDynamic.Should().Equal(1, 2, 3);
            dynamic grid = np.arange(6).astype(NPTypeCode.Int32).reshape(2, 3);
            int[][] jaggedFromDynamic = (int[][])grid;
            jaggedFromDynamic[1].Should().Equal(3, 4, 5);

            // The (Array) route: an unconstrained T[] and rank 7 pass for the array's own dtype and rank, nothing else. The
            // runtime's downcast message names the object the operator returned, which tells the two routes apart.
            GenericVector<int>(np.array(new[] { 1, 2 })).Should().Equal(1, 2);
            new Action(() => GenericVector<double>(np.array(new[] { 1, 2 }))).Should().Throw<InvalidCastException>()
                .WithMessage("*System.Int32[]*System.Double[]*");
            GenericVector<string>(np.array(new[] { "a", "b" })).Should().Equal(new[] { "a", "b" }, "(Array) of a str array is a string[]");
            var sevenD = np.arange(2).astype(NPTypeCode.Int32).reshape(1, 1, 1, 1, 1, 1, 2);
            var rank7 = (int[,,,,,,])sevenD;
            rank7[0, 0, 0, 0, 0, 0, 1].Should().Be(1, "rank 7 binds (Array), whose rectangular int32 form IS the target");
            new Action(() => _ = (long[,,,,,,])sevenD).Should().Throw<InvalidCastException>()
                .WithMessage("*System.Int32[,,,,,,]*System.Int64[,,,,,,]*", "(Array) never converts the dtype");

            // The (object[]) route: tolist() runs, then its nested object[] fails every downcast.
            new Action(() => GenericJagged<int>(np.arange(4).astype(NPTypeCode.Int32).reshape(2, 2))).Should().Throw<InvalidCastException>()
                .WithMessage("*System.Object[]*System.Int32[][]*");
            new Action(() => _ = (int[][][][][][][])sevenD).Should().Throw<InvalidCastException>()
                .WithMessage("*System.Object[]*System.Int32[][][][][][][]*", "depth 7 is past the operators: call ToJaggedArray<T>()");
            new Action(() => GenericClass<string>(np.array(new[] { "a", "b" }))).Should().Throw<InvalidCastException>()
                .WithMessage("*System.Object[]*System.String[]*", "a class-constrained T[] binds (object[]), not (string[])");
            new Action(() => _ = (Exception[])np.array(new[] { 1 })).Should().Throw<InvalidCastException>()
                .WithMessage("*System.Object[]*System.Exception[]*");

            var plain = np.array(new[] { 1 });
            ((object)plain).Should().BeSameAs(plain);
        }

        /// <summary>
        ///     An array whose type code is neither one of the 15 dtypes nor text - reachable only by hand-building a storage
        ///     of a foreign CLR type, which no NumSharp API allocates - has no <c>astype</c> route: every number operator
        ///     (all 15 element types, every shape) defers to the <c>(Array)</c> conversion and fails exactly as it fails,
        ///     the behavior such a cast had before the operators existed.
        /// </summary>
        /// <exception cref="AssertFailedException">An operator answers differently than <c>(Array)nd</c>.</exception>
        [TestMethod]
        public void ForeignStorage_EveryNumberOperator_DefersToTheArrayConversion()
        {
            var foreign = new NDArray(new NumSharp.Backends.UnmanagedStorage(typeof(DateTime)));
            foreign.typecode.Should().Be(NPTypeCode.Empty, "a CLR type outside NumSharp's element types has no dtype");

            Exception reference = Catch(() => _ = (Array)foreign);
            reference.Should().NotBeNull("(Array) of a storage that was never allocated has nothing to copy");
            foreach (var element in Dtypes.Select(ElementType))
            {
                foreach (var (kind, rank, target) in Targets(element))
                {
                    Exception thrown = Catch(() => Cast(target, foreign));
                    thrown.Should().NotBeNull($"{target} of a foreign storage");
                    thrown.GetType().Should().Be(reference.GetType(), $"{target} must defer to (Array)");
                    thrown.Message.Should().Be(reference.Message, $"{target} must defer to (Array)");
                }
            }

            static Exception Catch(Action act)
            {
                try
                {
                    act();
                    return null;
                }
                catch (Exception e)
                {
                    return e;
                }
            }
        }

        /// <summary>
        ///     Casts that build temporaries (text parsed through <c>astype</c>, numbers formatted through <c>astype(str)</c>,
        ///     char and decimal read for their text) leave the source intact and usable: it reads the same values afterwards,
        ///     so no route disposed or wrote the array it was given.
        /// </summary>
        /// <exception cref="AssertFailedException">A source changed or became unusable.</exception>
        [TestMethod]
        public void EveryRoute_LeavesItsSourceIntactAndUsable()
        {
            var text = np.array(new[] { "1", "2" });
            ((int[])text).Should().Equal(1, 2);
            ((int[])text).Should().Equal(1, 2);
            ((string[])text).Should().Equal("1", "2");

            var numbers = np.array(new[] { 1.5, 2.5 });
            ((string[])numbers).Should().Equal("1.5", "2.5");
            numbers.ToArray<double>().Should().Equal(1.5, 2.5);

            var chars = np.array(new[] { 'a', 'b' });
            ((string[])chars).Should().Equal("a", "b");
            chars.ToArray<char>().Should().Equal('a', 'b');

            var decimals = np.array(new[] { 1.25m, -0.5m });
            ((string[])decimals).Should().Equal("1.25", "-0.5");
            decimals.ToArray<decimal>().Should().Equal(1.25m, -0.5m);

            var grid = np.array(new[,] { { "#", "." } });
            ((char[][])grid)[0].Should().Equal('#', '.');
            ((byte[][][])grid)[0][1].Should().Equal((byte)'.');
            ((string[,])grid)[0, 0].Should().Be("#");
        }

        /// <summary>A generic vector cast: T is a type parameter, so C# binds <c>(Array)</c> plus a downcast.</summary>
        /// <typeparam name="T">The element type.</typeparam>
        /// <param name="a">The array.</param>
        /// <returns>The downcast result.</returns>
        /// <exception cref="InvalidCastException">The <c>(Array)</c> form is not a <typeparamref name="T"/>[].</exception>
        private static T[] GenericVector<T>(NDArray a) => (T[])a;

        /// <summary>
        ///     A generic jagged cast: <c>T[][]</c> is an array of arrays, so C# binds <c>(object[])</c> (<c>tolist()</c>) plus
        ///     a downcast, which its nested <c>object[]</c> never passes.
        /// </summary>
        /// <typeparam name="T">The element type.</typeparam>
        /// <param name="a">The array.</param>
        /// <returns>The downcast result (never reached: the downcast always fails).</returns>
        /// <exception cref="InvalidCastException">Always: an <c>object[]</c> is no <typeparamref name="T"/>[][].</exception>
        private static T[][] GenericJagged<T>(NDArray a) => (T[][])a;

        /// <summary>
        ///     A class-constrained generic vector cast: <c>T[]</c> of a reference type converts to <c>object[]</c>, so C#
        ///     binds <c>(object[])</c> (<c>tolist()</c>) plus a downcast - never the exact <c>(string[])</c> operator, even
        ///     when T is <see cref="string"/>.
        /// </summary>
        /// <typeparam name="T">The element type, a reference type.</typeparam>
        /// <param name="a">The array.</param>
        /// <returns>The downcast result (never reached: the downcast always fails).</returns>
        /// <exception cref="InvalidCastException">Always: an <c>object[]</c> is no <typeparamref name="T"/>[].</exception>
        private static T[] GenericClass<T>(NDArray a) where T : class => (T[])a;

        /// <summary>
        ///     Special values of a source dtype, an even count (so the same values reshape to 2 rows): from float64 specials
        ///     for the float dtypes, from int64 edges (which wrap into the narrower ones) for the integer dtypes and char, plus
        ///     own lists for bool, decimal and complex.
        /// </summary>
        /// <param name="dtype">The source dtype.</param>
        /// <returns>A 1-D array of the specials.</returns>
        private static NDArray Specials(NPTypeCode dtype)
        {
            double[] floats =
            {
                0.0, -0.0, 1, -1, 0.5, -0.5, 1.5, 2.5, -2.5, 127.9, 128, 255.5, 256, -129, 32767, 65535.9, 65536,
                2147483647.5, 2147483648, 4294967296, 9007199254740993, 9.3e18, 1.9e19, 1e30, -1e30, double.NaN,
                double.PositiveInfinity, double.NegativeInfinity, 1e-300, 6e-8, 65504, 70000,
            };
            long[] ints =
            {
                0, 1, -1, 2, 127, 128, -128, -129, 255, 256, 32767, 32768, -32768, -32769, 65535, 65536, int.MaxValue,
                (long)int.MaxValue + 1, int.MinValue, (long)int.MinValue - 1, uint.MaxValue, (long)uint.MaxValue + 1,
                long.MaxValue, long.MinValue, 9007199254740993, -9007199254740993, 1000000, -1000000, 42, -42, 7, -7,
            };
            return dtype switch
            {
                NPTypeCode.Boolean => np.array(new[] { true, false, true, true, false, false }),
                NPTypeCode.Half or NPTypeCode.Single or NPTypeCode.Double => np.array(floats).astype(dtype),
                NPTypeCode.Decimal => np.array(new[]
                {
                    0m, 1m, -1m, 1.5m, -2.5m, 0.1m, 127m, 128m, 255.5m, -129m, 65536m, 2147483648m, 9223372036854775808m,
                    18446744073709551616m, 1e20m, decimal.MaxValue, decimal.MinValue, 1e-28m, 79228162514264337593543950.335m,
                    0.0000001m,
                }),
                NPTypeCode.Complex => np.array(new[]
                {
                    new Complex(0, 0), new Complex(-0.0, -0.0), new Complex(1, 2), new Complex(-1.5, 0.5),
                    new Complex(double.NaN, 1), new Complex(1, double.NaN), new Complex(double.PositiveInfinity, 0),
                    new Complex(0, double.NegativeInfinity), new Complex(1e30, 1), new Complex(2.5, -2.5), new Complex(65504, 0),
                    new Complex(70000, 0), new Complex(-129, 7), new Complex(300, 0), new Complex(1e-300, 0), new Complex(6e-8, 0),
                }),
                _ => np.array(ints).astype(dtype),
            };
        }
    }
}
