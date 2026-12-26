using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using System.Reflection;

namespace NumSharp.Tests.Casting
{
    /// <summary>
    ///     Pins NDArray's explicit conversions into C# arrays of the 15 dtypes: the vector <c>(T[])nd</c>, the jagged
    ///     <c>(T[][])nd</c> … <c>(T[][][][][][])nd</c> and the rectangular <c>(T[,])nd</c> … <c>(T[,,,,,])nd</c>
    ///     (<c>NDArray.Explicit.ManagedArrays.cs</c>, written by <c>tools/gen_ndarray_array_casts.py</c>).
    /// </summary>
    /// <remarks>
    ///     <para>
    ///         Without an exact operator such a cast still compiles, through the <c>(Array)</c> conversion and a runtime
    ///         downcast of its rectangular, same-dtype result, so each jagged target and each other dtype would throw
    ///         <see cref="InvalidCastException"/>. The tests pin what the operators add for number arrays (the jagged
    ///         copies, astype conversion, rank refusals naming the shape, null pass-through) and what they must keep: a
    ///         same-dtype vector or rectangular cast returns what <c>(Array)nd</c> returns. Text arrays, the
    ///         <c>string</c> casts and <c>(object[])</c> are pinned by <see cref="ExplicitManagedArrayTextCastTests"/>.
    ///     </para>
    ///     <para>
    ///         The exhaustive matrix (15 dtypes × 11 target shapes) invokes the operators by reflection, because C#'s
    ///         cast syntax needs each target type spelled statically; the remaining tests use the cast syntax itself, so
    ///         C#'s binding (the exact target beating <c>(Array)</c>) is pinned too. Expected values are computed in plain
    ///         C# from the flat index, never through a NumSharp copy, and the conversion values are NumPy 2.4.2's
    ///         <c>astype</c> output.
    ///     </para>
    /// </remarks>
    [TestClass]
    public class ExplicitManagedArrayCastTests
    {
        /// <summary>The highest rank with an operator of its own (the generator's MAX_RANK).</summary>
        private const int MaxRank = 6;

        /// <summary>
        ///     The dimensions of the source array built for a target of rank <paramref name="rank"/>: five elements for a
        ///     vector, and lengths 2 and 3 mixed above it so that a transposed axis order would be visible (96 elements at
        ///     rank 6).
        /// </summary>
        /// <param name="rank">The target's rank, 1 to <see cref="MaxRank"/>.</param>
        /// <returns>A fresh dimension array.</returns>
        private static long[] DimsFor(int rank)
            => rank == 1 ? new long[] { 5 } : new long[] { 2, 3, 2, 2, 2, 2 }.Take(rank).ToArray();

        /// <summary>The CLR element type of a dtype.</summary>
        /// <param name="code">One of the 15 dtypes.</param>
        /// <returns>The element type (<see cref="char"/> for <see cref="NPTypeCode.Char"/>).</returns>
        /// <exception cref="ArgumentOutOfRangeException"><paramref name="code"/> is not one of the 15.</exception>
        private static Type ElementType(NPTypeCode code) => code switch
        {
            NPTypeCode.Boolean => typeof(bool), NPTypeCode.Byte => typeof(byte), NPTypeCode.SByte => typeof(sbyte),
            NPTypeCode.Int16 => typeof(short), NPTypeCode.UInt16 => typeof(ushort), NPTypeCode.Int32 => typeof(int),
            NPTypeCode.UInt32 => typeof(uint), NPTypeCode.Int64 => typeof(long), NPTypeCode.UInt64 => typeof(ulong),
            NPTypeCode.Char => typeof(char), NPTypeCode.Half => typeof(Half), NPTypeCode.Single => typeof(float),
            NPTypeCode.Double => typeof(double), NPTypeCode.Decimal => typeof(decimal), NPTypeCode.Complex => typeof(Complex),
            _ => throw new ArgumentOutOfRangeException(nameof(code), code, null),
        };

        /// <summary>
        ///     The value element <paramref name="k"/> of <c>np.arange(n)</c> holds after conversion to
        ///     <paramref name="code"/>, computed with plain C# conversions (every k used here is exact in every dtype).
        /// </summary>
        /// <param name="code">The dtype.</param>
        /// <param name="k">The flat index, 0 to 95.</param>
        /// <returns>The boxed expected element.</returns>
        /// <exception cref="ArgumentOutOfRangeException"><paramref name="code"/> is not one of the 15.</exception>
        private static object ExpectedElement(NPTypeCode code, int k) => code switch
        {
            NPTypeCode.Boolean => k != 0, NPTypeCode.Byte => (byte)k, NPTypeCode.SByte => (sbyte)k,
            NPTypeCode.Int16 => (short)k, NPTypeCode.UInt16 => (ushort)k, NPTypeCode.Int32 => k,
            NPTypeCode.UInt32 => (uint)k, NPTypeCode.Int64 => (long)k, NPTypeCode.UInt64 => (ulong)k,
            NPTypeCode.Char => (char)k, NPTypeCode.Half => (Half)k, NPTypeCode.Single => (float)k,
            NPTypeCode.Double => (double)k, NPTypeCode.Decimal => (decimal)k, NPTypeCode.Complex => new Complex(k, 0),
            _ => throw new ArgumentOutOfRangeException(nameof(code), code, null),
        };

        /// <summary>
        ///     The target types that get an operator, per element type: the vector, the jagged depths 2 to
        ///     <see cref="MaxRank"/> and the rectangular ranks 2 to <see cref="MaxRank"/>.
        /// </summary>
        /// <param name="element">The element type.</param>
        /// <returns>(shape kind, rank, target type) triples.</returns>
        private static IEnumerable<(string Kind, int Rank, Type Target)> Targets(Type element)
        {
            yield return ("vector", 1, element.MakeArrayType());
            var jagged = element.MakeArrayType();
            for (int depth = 2; depth <= MaxRank; depth++)
            {
                jagged = jagged.MakeArrayType();
                yield return ("jagged", depth, jagged);
            }
            for (int rank = 2; rank <= MaxRank; rank++)
                yield return ("rect", rank, element.MakeArrayType(rank));
        }

        /// <summary>The public <c>op_Explicit(NDArray)</c> overload that returns <paramref name="target"/>, if any.</summary>
        /// <param name="target">The conversion's target type.</param>
        /// <returns>The operator's method, or null when NDArray declares none.</returns>
        /// <exception cref="InvalidOperationException">More than one such overload (impossible in valid C#).</exception>
        private static MethodInfo ArrayOperator(Type target)
            => typeof(NDArray).GetMethods(BindingFlags.Public | BindingFlags.Static)
                .SingleOrDefault(m => m.Name == "op_Explicit" && m.ReturnType == target
                                      && m.GetParameters() is { Length: 1 } p && p[0].ParameterType == typeof(NDArray));

        /// <summary>
        ///     Flattens a C# array result in logical order: a jagged array level by level, a rectangular one row-major
        ///     (C#'s own enumeration order), and records every leaf array so that sharing can be detected.
        /// </summary>
        /// <param name="array">The result.</param>
        /// <param name="into">Receives the elements.</param>
        /// <param name="leaves">Receives every innermost array, by reference.</param>
        private static void Flatten(Array array, List<object> into, List<Array> leaves)
        {
            var elementType = array.GetType().GetElementType();
            if (elementType.IsArray)
            {
                foreach (Array child in array)
                    Flatten(child, into, leaves);
                return;
            }
            leaves.Add(array);
            foreach (var item in array)
                into.Add(item);
        }

        /// <summary>
        ///     Every dtype and <see cref="string"/> have exactly one operator per target shape up to rank 6 (vector,
        ///     jagged, rectangular), none at rank 7 (where a jagged cast falls back to <c>(object[])</c> and a rectangular
        ///     one to <c>(Array)</c>, each plus a downcast), and <c>object[]</c> has the one <c>tolist()</c> operator.
        /// </summary>
        /// <exception cref="AssertFailedException">An operator is missing, or one exists at rank 7.</exception>
        [TestMethod]
        public void EveryDtype_HasOneOperatorPerTargetShape_UpToRankSix()
        {
            int found = 0;
            foreach (var element in Dtypes.Select(ElementType).Append(typeof(string)))
            {
                foreach (var (kind, rank, target) in Targets(element))
                {
                    ArrayOperator(target).Should().NotBeNull($"{kind} rank {rank} of {element.Name} needs an operator");
                    found++;
                }

                Type jagged7 = element;
                for (int i = 0; i < 7; i++)
                    jagged7 = jagged7.MakeArrayType();
                ArrayOperator(jagged7).Should().BeNull("depth 7 is past MAX_RANK");
                ArrayOperator(element.MakeArrayType(7)).Should().BeNull("rank 7 is past MAX_RANK");
            }
            found.Should().Be(16 * 11);
            ArrayOperator(typeof(object[])).Should().NotBeNull("(object[])nd is tolist() as nested arrays");
        }

        /// <summary>The 15 dtypes, in NumSharp's canonical order.</summary>
        private static readonly NPTypeCode[] Dtypes =
        {
            NPTypeCode.Boolean, NPTypeCode.Byte, NPTypeCode.SByte, NPTypeCode.Int16, NPTypeCode.UInt16, NPTypeCode.Int32,
            NPTypeCode.UInt32, NPTypeCode.Int64, NPTypeCode.UInt64, NPTypeCode.Char, NPTypeCode.Half, NPTypeCode.Single,
            NPTypeCode.Double, NPTypeCode.Decimal, NPTypeCode.Complex,
        };

        /// <summary>
        ///     Each of a dtype's 11 operators, fed an array of that dtype and the target's rank, returns the EXACT target
        ///     type holding the logical elements in C order, with a distinct array per innermost row of a jagged result;
        ///     and the same source cast to every other dtype's target of that shape converts (int64 source).
        /// </summary>
        /// <param name="dtype">The source dtype, also the target element type of the same-dtype pass.</param>
        /// <exception cref="AssertFailedException">A wrong type, element, or a shared row.</exception>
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
        public void EveryOperator_CopiesTheLogicalElements_IntoTheExactType(NPTypeCode dtype)
        {
            var element = ElementType(dtype);
            foreach (var (kind, rank, target) in Targets(element))
            {
                var dims = DimsFor(rank);
                int size = (int)dims.Aggregate(1L, (a, b) => a * b);
                // Same dtype, and an integer source that the operator converts: both must give the same elements.
                foreach (var source in new[] { np.arange(size).reshape(new Shape(dims)).astype(dtype), np.arange(size).reshape(new Shape(dims)) })
                {
                    var result = (Array)ArrayOperator(target).Invoke(null, new object[] { source });

                    result.GetType().Should().Be(target, $"{kind} rank {rank} from {source.dtype}");
                    var elements = new List<object>();
                    var leaves = new List<Array>();
                    Flatten(result, elements, leaves);
                    elements.Should().Equal(Enumerable.Range(0, size).Select(k => ExpectedElement(dtype, k)),
                        $"{kind} rank {rank} from {source.dtype}");
                    leaves.Distinct(ReferenceEqualityComparer.Instance).Count().Should().Be(leaves.Count, "no two rows may alias");
                }
            }
        }

        /// <summary>
        ///     A different dtype converts as NumPy 2.4.2's <c>astype</c> does: floats truncate toward zero, an
        ///     out-of-range integer wraps, NaN and out-of-range floats give int32's minimum, NaN is true, complex keeps its
        ///     real part, float16 rounds and overflows to infinity — the unsafe cast, not the checked scalar casts.
        /// </summary>
        /// <exception cref="AssertFailedException">A converted value differs from NumPy's.</exception>
        [TestMethod]
        public void OtherDtype_ConvertsAsNumPyAstype()
        {
            // np.array([1.7, -1.7, 2.5]).astype(np.int32) -> [1, -1, 2]
            ((int[])np.array(new[] { 1.7, -1.7, 2.5 })).Should().Equal(1, -1, 2);
            // np.array([300, -1]).astype(np.uint8) -> [44, 255]; the scalar (byte) of 300 raises OverflowError instead.
            ((byte[])np.array(new long[] { 300, -1 })).Should().Equal(44, 255);
            // np.array([1e10, nan, inf]).astype(np.int32) -> [-2147483648] * 3
            ((int[])np.array(new[] { 1e10, double.NaN, double.PositiveInfinity })).Should().Equal(int.MinValue, int.MinValue, int.MinValue);
            // np.array([0.0, nan, -0.0, 0.5]).astype(bool) -> [False, True, False, True]
            ((bool[])np.array(new[] { 0.0, double.NaN, -0.0, 0.5 })).Should().Equal(false, true, false, true);
            // np.array([1, 2], np.int32).astype(np.complex128) -> [1+0j, 2+0j]
            ((Complex[])np.array(new[] { 1, 2 })).Should().Equal(new Complex(1, 0), new Complex(2, 0));
            // np.array([1+2j]).astype(np.float64) -> [1.0] (NumPy adds a ComplexWarning; NumSharp has no warnings)
            ((double[])np.array(new[] { new Complex(1, 2) })).Should().Equal(1.0);
            // np.array([1.5+2j, 1j, 0j]).astype(np.int32) -> [1, 0, 0]; .astype(bool) -> [True, True, False]
            var c = np.array(new[] { new Complex(1.5, 2), new Complex(0, 1), Complex.Zero });
            ((int[])c).Should().Equal(1, 0, 0);
            ((bool[])c).Should().Equal(true, true, false);
            // np.array([70000.0, 1/3]).astype(np.float16) -> [inf, 0.333251953125]
            ((Half[])np.array(new[] { 70000.0, 1.0 / 3 })).Should().Equal(Half.PositiveInfinity, (Half)0.333251953125);
            // np.arange(6.0).reshape(2, 3).astype(np.float32).tolist() -> [[0, 1, 2], [3, 4, 5]]
            var f = (float[][])np.arange(6).astype(NPTypeCode.Double).reshape(2, 3);
            f.Length.Should().Be(2);
            f[0].Should().Equal(0f, 1f, 2f);
            f[1].Should().Equal(3f, 4f, 5f);
            // Rectangular targets convert too.
            var r = (int[,])np.array(new[,] { { 1.9, -2.9 } });
            r[0, 0].Should().Be(1);
            r[0, 1].Should().Be(-2);
        }

        /// <summary>
        ///     A jagged cast reads any view in logical C order: transposed (F-ordered) and stepped slices, a reversed
        ///     vector, and a broadcast whose rows are one memory row yet come back as distinct arrays.
        /// </summary>
        /// <exception cref="AssertFailedException">A row in the wrong order, or two rows sharing one array.</exception>
        [TestMethod]
        public void JaggedCast_ReadsEveryLayout_InLogicalOrder()
        {
            var i23 = np.arange(6).astype(NPTypeCode.Int32).reshape(2, 3);
            // np.arange(6, dtype=np.int32).reshape(2, 3).T.tolist() -> [[0, 3], [1, 4], [2, 5]]
            var t = (int[][])i23.T;
            t.Length.Should().Be(3);
            t[0].Should().Equal(0, 3);
            t[1].Should().Equal(1, 4);
            t[2].Should().Equal(2, 5);

            // np.arange(12, dtype=np.int32).reshape(3, 4)[1:, ::2].tolist() -> [[4, 6], [8, 10]]
            var s = (int[][])np.arange(12).astype(NPTypeCode.Int32).reshape(3, 4)["1:, ::2"];
            s.Length.Should().Be(2);
            s[0].Should().Equal(4, 6);
            s[1].Should().Equal(8, 10);

            ((int[])np.array(new[] { 1, 2, 3 })["::-1"]).Should().Equal(3, 2, 1);

            var b = (double[][])np.broadcast_to(np.array(new[] { 1.0, 2.0 }), new Shape(3, 2));
            b.Should().HaveCount(3).And.AllSatisfy(row => row.Should().Equal(1.0, 2.0));
            b[0][0] = 99;
            b[1][0].Should().Be(1.0, "a broadcast row must still be its own array");
        }

        /// <summary>A zero-length dimension gives empty levels of the exact type, not an error.</summary>
        /// <exception cref="AssertFailedException">A wrong length or type.</exception>
        [TestMethod]
        public void ZeroLengthDimension_GivesEmptyLevels()
        {
            var rows0 = (int[][])np.zeros(new Shape(0, 3), typeof(int));
            rows0.Should().BeOfType<int[][]>().And.BeEmpty();

            var cols0 = (int[][])np.zeros(new Shape(2, 0), typeof(int));
            cols0.Should().HaveCount(2).And.AllSatisfy(row => row.Should().BeEmpty());

            ((double[,])np.zeros(new Shape(0, 4))).GetLength(1).Should().Be(4);
        }

        /// <summary>
        ///     A rank that differs from the target's is refused with <see cref="InvalidCastException"/> naming the array's
        ///     rank, shape and the target — never padded, flattened or nested to another depth.
        /// </summary>
        /// <exception cref="AssertFailedException">No exception, another type, or a message without the shape.</exception>
        [TestMethod]
        public void RankMismatch_ThrowsInvalidCastException_NamingTheShape()
        {
            var i23 = np.zeros(new Shape(2, 3), typeof(int));
            var i3 = np.zeros(new Shape(3), typeof(int));

            new Action(() => _ = (int[])i23).Should().Throw<InvalidCastException>()
                .WithMessage("Cannot convert a 2-D array of shape (2, 3) to int[], which has 1 dimension*");
            new Action(() => _ = (int[][])i3).Should().Throw<InvalidCastException>()
                .WithMessage("Cannot convert a 1-D array of shape (3,) to int[][], which has 2 dimensions*");
            new Action(() => _ = (int[][])NDArray.Scalar(5)).Should().Throw<InvalidCastException>()
                .WithMessage("Cannot convert a 0-D array of shape () to int[][]*");
            new Action(() => _ = (double[,,])i23).Should().Throw<InvalidCastException>()
                .WithMessage("*to double[,,], which has 3 dimensions*");
        }

        /// <summary>
        ///     A 0-d array cast to a vector is a one-element array — what <c>(Array)nd</c> returns for it — so the cast
        ///     keeps the result it had when it compiled through <c>(Array)</c> and a downcast.
        /// </summary>
        /// <exception cref="AssertFailedException">A different length or value.</exception>
        [TestMethod]
        public void ZeroD_ToVector_IsOneElement_AsTheArrayConversionGivesIt()
        {
            var scalar = NDArray.Scalar(5);
            ((int[])scalar).Should().Equal(5);
            ((int[])(Array)scalar).Should().Equal(5);
            ((double[])scalar).Should().Equal(5.0);
        }

        /// <summary>
        ///     A null NDArray converts to a null array for every shape kind, as the reverse <c>NDArray(Array)</c>
        ///     conversion passes null through (C# calls a user-defined conversion even for a null source).
        /// </summary>
        /// <exception cref="AssertFailedException">A non-null result or an exception.</exception>
        [TestMethod]
        public void NullArray_ConvertsToNull()
        {
            NDArray none = null;
            ((int[])none).Should().BeNull();
            ((int[][])none).Should().BeNull();
            ((Complex[][][][][][])none).Should().BeNull();
            ((int[,])none).Should().BeNull();
        }

        /// <summary>
        ///     A typed <c>NDArray&lt;T&gt;</c> source binds the same operators (they are declared on its base class),
        ///     including a jagged one that the <c>(Array)</c> route could never satisfy.
        /// </summary>
        /// <exception cref="AssertFailedException">A wrong result.</exception>
        [TestMethod]
        public void TypedSource_BindsTheSameOperators()
        {
            var typed = np.arange(6).astype(NPTypeCode.Double).reshape(2, 3).MakeGeneric<double>();
            var jagged = (double[][])typed;
            jagged[1].Should().Equal(3.0, 4.0, 5.0);
            ((float[,])typed)[1, 2].Should().Be(5f);
        }

        /// <summary>
        ///     <c>(Array)nd</c> itself is unchanged: still the rectangular array of the array's own dtype, and the exact
        ///     same-dtype rectangular cast returns an equal array.
        /// </summary>
        /// <exception cref="AssertFailedException">The (Array) form changed.</exception>
        [TestMethod]
        public void ArrayConversion_IsUnchanged()
        {
            var m = np.arange(6).astype(NPTypeCode.Double).reshape(2, 3);
            var viaArray = (Array)m;
            viaArray.Should().BeOfType<double[,]>();
            ((double[,])m).Cast<double>().Should().Equal(((double[,])viaArray).Cast<double>());
        }
    }
}
