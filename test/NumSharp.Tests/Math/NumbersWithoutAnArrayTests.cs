using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using AwesomeAssertions.Execution;

namespace NumSharp.Tests.Math
{
    /// <summary>
    ///     A ufunc over C# numbers and no array: NEP 50 with the C# types. <c>int</c>, <c>long</c>, <c>double</c> and
    ///     <see cref="Complex"/> are Python's numbers, whose dtypes are int64, float64 and complex128; a number of another type is
    ///     the NumPy scalar of that type, and Python's number beside it takes that dtype.
    /// </summary>
    /// <remarks>Every dtype, value and text was printed by NumPy 2.5.4, for <c>2.5f</c> as <c>np.float32(2.5)</c> and so on. A number
    ///     beside an array is another matter, held in <c>ComparisonWeakScalarTests</c> and the oracle's <c>weak_scalar</c> tier.</remarks>
    [TestClass]
    public class NumbersWithoutAnArrayTests
    {
        /// <summary>A number of every C# type NumPy has one for, as an argument of an np.* function receives it.</summary>
        private static readonly (string Type, Func<NDArray> Number)[] Numbers =
        {
            ("bool", () => true), ("sbyte", () => (sbyte)3), ("byte", () => (byte)3), ("short", () => (short)3), ("ushort", () => (ushort)3), ("int", () => 3), ("uint", () => 3u), ("long", () => 3L), ("ulong", () => 3UL),
            ("Half", () => (Half)2.5), ("float", () => 2.5f), ("double", () => 2.5), ("Complex", () => new Complex(1, 2)),
        };

        /// <summary>The dtype of <c>np.multiply</c> over each pair, a row for the first number and a column for the second. NumPy has
        ///     complex64 for a complex beside a float16 or a float32; NumSharp has one complex dtype.</summary>
        private static readonly Dictionary<string, string> PairDtypes = new()
        {
            ["bool"] = "bool int8 uint8 int16 uint16 int64 uint32 int64 uint64 float16 float32 float64 complex128",
            ["sbyte"] = "int8 int8 int16 int16 int32 int8 int64 int8 float64 float16 float32 float64 complex128",
            ["byte"] = "uint8 int16 uint8 int16 uint16 uint8 uint32 uint8 uint64 float16 float32 float64 complex128",
            ["short"] = "int16 int16 int16 int16 int32 int16 int64 int16 float64 float32 float32 float64 complex128",
            ["ushort"] = "uint16 int32 uint16 int32 uint16 uint16 uint32 uint16 uint64 float32 float32 float64 complex128",
            ["int"] = "int64 int8 uint8 int16 uint16 int64 uint32 int64 uint64 float16 float32 float64 complex128",
            ["uint"] = "uint32 int64 uint32 int64 uint32 uint32 uint32 uint32 uint64 float64 float64 float64 complex128",
            ["long"] = "int64 int8 uint8 int16 uint16 int64 uint32 int64 uint64 float16 float32 float64 complex128",
            ["ulong"] = "uint64 float64 uint64 float64 uint64 uint64 uint64 uint64 uint64 float64 float64 float64 complex128",
            ["Half"] = "float16 float16 float16 float32 float32 float16 float64 float16 float64 float16 float32 float16 complex128",
            ["float"] = "float32 float32 float32 float32 float32 float32 float64 float32 float64 float32 float32 float32 complex128",
            ["double"] = "float64 float64 float64 float64 float64 float64 float64 float64 float64 float16 float32 float64 complex128",
            ["Complex"] = "complex128 complex128 complex128 complex128 complex128 complex128 complex128 complex128 complex128 complex128 complex128 complex128 complex128",
        };

        /// <summary>The dtype of each ufunc over one number, in the order of <see cref="Numbers"/>; <c>-</c> where NumPy has no loop.</summary>
        private static readonly (string Name, Func<NDArray, NDArray> Function, string Dtypes)[] OneNumber =
        {
            ("negative", x => np.negative(x), "- int8 uint8 int16 uint16 int64 uint32 int64 uint64 float16 float32 float64 complex128"),
            ("absolute", x => np.absolute(x), "bool int8 uint8 int16 uint16 int64 uint32 int64 uint64 float16 float32 float64 float64"),
            ("square", x => np.square(x), "int8 int8 uint8 int16 uint16 int64 uint32 int64 uint64 float16 float32 float64 complex128"),
            ("sign", x => np.sign(x), "- int8 uint8 int16 uint16 int64 uint32 int64 uint64 float16 float32 float64 complex128"),
            ("positive", x => np.positive(x), "- int8 uint8 int16 uint16 int64 uint32 int64 uint64 float16 float32 float64 complex128"),
            ("reciprocal", x => np.reciprocal(x), "int8 int8 uint8 int16 uint16 int64 uint32 int64 uint64 float16 float32 float64 complex128"),
            ("floor", x => np.floor(x), "bool int8 uint8 int16 uint16 int64 uint32 int64 uint64 float16 float32 float64 -"),
            ("ceil", x => np.ceil(x), "bool int8 uint8 int16 uint16 int64 uint32 int64 uint64 float16 float32 float64 -"),
            ("trunc", x => np.trunc(x), "bool int8 uint8 int16 uint16 int64 uint32 int64 uint64 float16 float32 float64 -"),
            ("fix", x => np.fix(x), "bool int8 uint8 int16 uint16 int64 uint32 int64 uint64 float16 float32 float64 -"),
            ("invert", x => np.invert(x), "bool int8 uint8 int16 uint16 int64 uint32 int64 uint64 - - - -"),
            ("conjugate", x => np.conjugate(x), "int8 int8 uint8 int16 uint16 int64 uint32 int64 uint64 float16 float32 float64 complex128"),
            ("round", x => np.round(x), "float16 int8 uint8 int16 uint16 int64 uint32 int64 uint64 float16 float32 float64 complex128"),
            ("sqrt", x => np.sqrt(x), "float16 float16 float16 float32 float32 float64 float64 float64 float64 float16 float32 float64 complex128"),
            ("rint", x => np.rint(x), "float16 float16 float16 float32 float32 float64 float64 float64 float64 float16 float32 float64 complex128"),
        };

        /// <summary>The value of a 0-d result with its dtype, or what the call refuses.</summary>
        /// <param name="call">The call.</param>
        /// <returns>Such as <c>int64 9</c>.</returns>
        private static string Answer(Func<NDArray> call)
        {
            try
            {
                var r = call();
                return $"{r.dtype} {r}";
            }
            catch (Exception e)
            {
                return $"{e.GetType().Name}: {e.Message}";
            }
        }

        /// <summary>Every ufunc of one number that keeps an integer's dtype gives an <c>int</c> the int64 it is to Python, and any other
        ///     number the dtype of its type.</summary>
        /// <exception cref="Exception">The assertion framework's failure exception for the ufunc and the type that differ.</exception>
        [NDScoped]
        [TestMethod]
        public void OneNumber_HasItsOwnDtype()
        {
            using var scope = new AssertionScope();
            foreach (var (name, function, dtypes) in OneNumber)
            {
                var expected = dtypes.Split(' ');
                for (int i = 0; i < Numbers.Length; i++)
                {
                    var (type, number) = Numbers[i];
                    if (expected[i] == "-")
                        ((Action)(() => function(number()))).Should().Throw<Exception>("np.{0} of a {1}", name, type);
                    else
                        function(number()).dtype.ToString().Should().Be(expected[i], "np.{0} of a {1}", name, type);
                }
            }
        }

        /// <summary>Two numbers: Python's own takes the other's dtype, two of Python's meet at the default dtype of the higher kind, and two
        ///     others promote as arrays do. The operator and the function agree with what NumPy says of the pair.</summary>
        /// <exception cref="Exception">The assertion framework's failure exception for the pair that differs.</exception>
        [NDScoped]
        [TestMethod]
        public void TwoNumbers_PromoteByTheirTypes()
        {
            using var scope = new AssertionScope();
            foreach (var (first, x1) in Numbers)
            {
                var expected = PairDtypes[first].Split(' ');
                for (int i = 0; i < Numbers.Length; i++)
                {
                    var (second, x2) = Numbers[i];
                    np.multiply(x1(), x2()).dtype.ToString().Should().Be(expected[i], "{0} * {1}", first, second);
                    np.maximum(x1(), x2()).dtype.ToString().Should().Be(expected[i], "np.maximum of {0} and {1}", first, second);
                }
            }
        }

        /// <summary>The values and the refusals that the dtype decides: no int32 loop wraps, a number that does not fit the other's dtype is
        ///     Python's OverflowError, and two numbers of a narrow type wrap as its NumPy scalars do.</summary>
        /// <exception cref="Exception">The assertion framework's failure exception for an answer that is not NumPy's.</exception>
        [NDScoped]
        [TestMethod]
        public void ValuesAndRefusals_AreNumPys()
        {
            using var scope = new AssertionScope();
            foreach (var (statement, call, expected) in new (string, Func<NDArray>, string)[]
                     {
                         ("np.square(100000)", () => np.square(100000), "int64 10000000000"), ("np.negative(-2**31)", () => np.negative(int.MinValue), "int64 2147483648"), ("np.absolute(-2**31)", () => np.absolute(int.MinValue), "int64 2147483648"),
                         ("np.round(2**31 - 1, -1)", () => np.round(int.MaxValue, -1), "int64 2147483650"), ("np.reciprocal(2)", () => np.reciprocal(2), "int64 0"), ("np.clip(100000, 0, 5)", () => np.clip(100000, 0, 5), "int64 5"),
                         ("np.add(2**31 - 1, 1)", () => np.add(int.MaxValue, 1), "int64 2147483648"), ("np.left_shift(1, 40)", () => np.left_shift(1, 40), "int64 1099511627776"), ("np.power(2, 40)", () => np.power(2, 40), "int64 1099511627776"),
                         ("np.lcm(65537, 65539)", () => np.lcm(65537, 65539), "int64 4295229443"), ("np.mod(-7, 3)", () => np.mod(-7, 3), "int64 2"), ("np.remainder(7, 3)", () => np.remainder(7, 3), "int64 1"), ("np.add(True, 3)", () => np.add(true, 3), "int64 4"),
                         ("np.add(np.int8(3), 1000)", () => np.add((sbyte)3, 1000), "OverflowError: Python integer 1000 out of bounds for int8"), ("np.add(np.uint8(200), 300)", () => np.add((byte)200, 300), "OverflowError: Python integer 300 out of bounds for uint8"),
                         ("np.add(np.uint8(200), 100)", () => np.add((byte)200, 100), "uint8 44"), ("np.add(np.uint8(200), np.uint8(100))", () => np.add((byte)200, (byte)100), "uint8 44"), ("np.add(np.uint8(200), np.int16(100))", () => np.add((byte)200, (short)100), "int16 300"),
                         ("np.multiply(np.float32(2.5), 1e300)", () => np.multiply(2.5f, 1e300), "float32 inf"), ("np.add(np.uint64(2**64 - 1), 1)", () => np.add(ulong.MaxValue, 1), "uint64 0"), ("np.add(5, np.uint64(2**64 - 1))", () => np.add(5, ulong.MaxValue), "uint64 4"),
                         ("np.add(np.uint64(2**64 - 1), -1)", () => np.add(ulong.MaxValue, -1), "OverflowError: Python integer -1 out of bounds for uint64"), ("np.floor_divide(np.int8(100), 7)", () => np.floor_divide((sbyte)100, (NDArray)7), "int8 14"),
                         ("np.divide(np.int8(1), 3)", () => np.divide((sbyte)1, 3), "float64 0.3333333333333333"), ("np.arctan2(np.int8(1), 2)", () => np.arctan2((sbyte)1, 2), "float16 0.4636"), ("np.divide(np.float16(1), 3)", () => np.divide((Half)1, 3), "float16 0.3333"),
                         ("np.power(2, -1)", () => np.power(2, -1), "ValueError: Integers to negative integer powers are not allowed."), ("np.power(np.uint8(2), -1)", () => np.power((byte)2, -1), "OverflowError: Python integer -1 out of bounds for uint8"),
                     })
                Answer(call).Should().Be(expected, "{0}", statement);

            // np.float32(0) + (2**60 + 2**36 + 1): Python's int is rounded to a double before it is a float32, and is 2**60 then.
            np.add(0f, (1L << 60) + (1L << 36) + 1).ToArray<float>().Should().Equal(1L << 60);
            var into = np.zeros(new Shape(1), np.int32);
            np.square(5, @out: into).Should().BeSameAs(into);
            into.ToArray<int>().Should().Equal(new[] { 25 }, "an int64 loop casts into an int32 out= under same_kind");
            np.square(5, dtype: np.int32).dtype.Should().Be(np.int32, "dtype= names the loop");
        }

        /// <summary>A comparison packs Python's number into the other one's dtype: 0.1 is <c>np.float32(0.1)</c> beside 0.1f. An integer that
        ///     does not fit compares by its value.</summary>
        /// <exception cref="Exception">The assertion framework's failure exception.</exception>
        [NDScoped]
        [TestMethod]
        public void Comparisons_PackPythonsNumber()
        {
            using var scope = new AssertionScope();
            foreach (var (statement, r, expected) in new[]
                     {
                         ("np.equal(np.float32(0.1), 0.1)", np.equal(0.1f, 0.1), true), ("np.greater(np.float32(0.1), 0.1)", np.greater(0.1f, 0.1), false), ("np.less(0.1, np.float32(0.1))", np.less(0.1, 0.1f), false),
                         ("np.equal(np.float16(0.1), 0.1)", np.equal((Half)0.1, 0.1), true), ("np.equal(np.float32(0.1), np.float16(0.1))", np.equal(0.1f, (Half)0.1), false), ("np.equal(16777217, np.float32(16777216))", np.equal(16777217, 16777216f), true),
                         ("np.less(np.int8(3), 1000)", np.less((sbyte)3, 1000), true), ("np.greater(np.uint64(2**64 - 1), -1)", np.greater(ulong.MaxValue, -1), true), ("np.equal(3, 3.0)", np.equal(3, 3.0), true),
                     })
                r.ToArray<bool>().Should().Equal(new[] { expected }, "{0}", statement);
        }

        /// <summary>
        ///     An array decides as ever: a number beside one is Python's whatever its C# type, and so it is to np.where, np.select and
        ///     np.result_type, which promote with np.result_type. The array of a number has its C# type.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a dtype that moved.</exception>
        [NDScoped]
        [TestMethod]
        public void BesideAnArray_NothingChanges()
        {
            using var scope = new AssertionScope();
            NDArray i1 = np.array(new sbyte[] { 1, 2 }), i4 = np.array(new[] { 1, 2 }), f4 = np.array(new[] { 0.5f, 1.5f }), c = np.array(new[] { true, false });
            foreach (var (what, dtype, expected) in new[]
                     {
                         ("int8 + (short)3", (i1 + (short)3).dtype, "int8"), ("int32 * 2", (i4 * 2).dtype, "int32"), ("float32 * 2.5", (f4 * 2.5).dtype, "float32"), ("int8 * 2f", (i1 * 2f).dtype, "float32"), ("np.array(5)", np.array(5).dtype, "int32"),
                         ("np.negative(int32)", np.negative(i4).dtype, "int32"), ("np.negative(np.array(5))", np.negative(np.array(5)).dtype, "int32"), ("a 0-d int32 + 1", (i4[0] + 1).dtype, "int32"),
                         ("np.where(c, 2.5f, 1)", np.where(c, 2.5f, 1).dtype, "float64"), ("np.where(c, (byte)1, (byte)0)", np.where(c, (byte)1, (byte)0).dtype, "int64"), ("np.result_type(2.5f, 1)", np.result_type(2.5f, 1), "float64"),
                     })
                dtype.ToString().Should().Be(expected, "{0}", what);
        }

        /// <summary>np.mod and np.remainder take an integer as the integer it is. They had an overload for <c>float</c>, which C# prefers for
        ///     every number that converts to one: <c>np.mod(int64 [7, -7], 3)</c> was float64, and lost the last digit past 2**24.</summary>
        /// <exception cref="Exception">The assertion framework's failure exception.</exception>
        [NDScoped]
        [TestMethod]
        public void Mod_TakesAnInteger()
        {
            using var scope = new AssertionScope();
            foreach (var (name, mod) in new (string, Func<NDArray, NDArray, NDArray>)[] { ("mod", (a, b) => np.mod(a, b)), ("remainder", (a, b) => np.remainder(a, b)) })
                mod(np.array(new sbyte[] { 7, -7 }), 3).ToArray<sbyte>().Should().Equal(new sbyte[] { 1, 2 }, "np.{0}(int8, 3) is int8", name);
            np.mod(np.array(new long[] { 7, -7 }), 3).ToArray<long>().Should().Equal(1, 2);
            np.remainder(np.array(new long[] { 16777217, 33554435 }), 16777217).ToArray<long>().Should().Equal(0, 1);
            np.mod(np.array(new long[] { 5 }), 0).ToArray<long>().Should().Equal(new long[] { 0 }, "the integer loop's answer to a zero divisor");
            np.mod(np.array(new[] { 0.5f, 7.5f }), 2f).ToArray<float>().Should().Equal(0.5f, 1.5f);
            np.remainder(np.array(new[] { 7, -7 }), 2.5).ToArray<double>().Should().Equal(2, 0.5);
        }
    }
}
