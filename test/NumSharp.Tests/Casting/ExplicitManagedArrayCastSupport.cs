using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Numerics;
using System.Reflection;
using System.Runtime.ExceptionServices;

namespace NumSharp.Tests.Casting
{
    /// <summary>
    ///     The shared machinery of the explicit-cast coverage tests: the element table (the 15 dtypes and string), the
    ///     targets that have an operator, their C# spellings, invoking an operator by its target type (C#'s cast syntax needs
    ///     the type spelled statically, so the exhaustive loops go through reflection), and the readers that compare
    ///     results bit for bit.
    /// </summary>
    internal static class ExplicitManagedArrayCastSupport
    {
        /// <summary>The highest rank with an operator of its own (the generator's MAX_RANK).</summary>
        internal const int MaxRank = 6;

        /// <summary>The 15 dtypes, in NumSharp's canonical order.</summary>
        internal static readonly NPTypeCode[] Dtypes =
        {
            NPTypeCode.Boolean, NPTypeCode.Byte, NPTypeCode.SByte, NPTypeCode.Int16, NPTypeCode.UInt16, NPTypeCode.Int32,
            NPTypeCode.UInt32, NPTypeCode.Int64, NPTypeCode.UInt64, NPTypeCode.Char, NPTypeCode.Half, NPTypeCode.Single,
            NPTypeCode.Double, NPTypeCode.Decimal, NPTypeCode.Complex,
        };

        /// <summary>The CLR element type of a dtype.</summary>
        /// <param name="code">One of the 15 dtypes.</param>
        /// <returns>The element type.</returns>
        /// <exception cref="ArgumentOutOfRangeException"><paramref name="code"/> is not one of the 15.</exception>
        internal static Type ElementType(NPTypeCode code) => code switch
        {
            NPTypeCode.Boolean => typeof(bool), NPTypeCode.Byte => typeof(byte), NPTypeCode.SByte => typeof(sbyte),
            NPTypeCode.Int16 => typeof(short), NPTypeCode.UInt16 => typeof(ushort), NPTypeCode.Int32 => typeof(int),
            NPTypeCode.UInt32 => typeof(uint), NPTypeCode.Int64 => typeof(long), NPTypeCode.UInt64 => typeof(ulong),
            NPTypeCode.Char => typeof(char), NPTypeCode.Half => typeof(Half), NPTypeCode.Single => typeof(float),
            NPTypeCode.Double => typeof(double), NPTypeCode.Decimal => typeof(decimal), NPTypeCode.Complex => typeof(Complex),
            _ => throw new ArgumentOutOfRangeException(nameof(code), code, null),
        };

        /// <summary>The C# keyword (or type name) the generated operators spell an element type with.</summary>
        /// <param name="element">An element type of the table, or string.</param>
        /// <returns>The spelling (<c>int</c>, <c>Half</c>, <c>Complex</c>, <c>string</c>).</returns>
        /// <exception cref="ArgumentOutOfRangeException">An element type outside the table.</exception>
        internal static string Keyword(Type element)
        {
            if (element == typeof(bool)) return "bool";
            if (element == typeof(byte)) return "byte";
            if (element == typeof(sbyte)) return "sbyte";
            if (element == typeof(short)) return "short";
            if (element == typeof(ushort)) return "ushort";
            if (element == typeof(int)) return "int";
            if (element == typeof(uint)) return "uint";
            if (element == typeof(long)) return "long";
            if (element == typeof(ulong)) return "ulong";
            if (element == typeof(char)) return "char";
            if (element == typeof(Half)) return "Half";
            if (element == typeof(float)) return "float";
            if (element == typeof(double)) return "double";
            if (element == typeof(decimal)) return "decimal";
            if (element == typeof(Complex)) return "Complex";
            if (element == typeof(string)) return "string";
            throw new ArgumentOutOfRangeException(nameof(element), element, null);
        }

        /// <summary>
        ///     The target types that get an operator, per element type: the vector, the jagged depths 2 to
        ///     <see cref="MaxRank"/> and the rectangular ranks 2 to <see cref="MaxRank"/>.
        /// </summary>
        /// <param name="element">The element type.</param>
        /// <returns>(shape kind, rank, target type) triples; the kind is <c>vector</c>, <c>jagged</c> or <c>rect</c>.</returns>
        internal static IEnumerable<(string Kind, int Rank, Type Target)> Targets(Type element)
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

        /// <summary>The C# spelling of a target, as the generated operators and their refusal texts write it.</summary>
        /// <param name="element">The element type.</param>
        /// <param name="kind"><c>vector</c>, <c>jagged</c> or <c>rect</c>.</param>
        /// <param name="rank">The target's rank (1 for a vector).</param>
        /// <returns><c>int[]</c>, <c>int[][][]</c>, <c>int[,,]</c>, ...</returns>
        internal static string Spelling(Type element, string kind, int rank)
            => kind == "rect"
                ? Keyword(element) + "[" + new string(',', rank - 1) + "]"
                : Keyword(element) + string.Concat(Enumerable.Repeat("[]", rank));

        /// <summary>The jagged target type of a depth (<c>T[]</c> at depth 1, one more <c>[]</c> per level).</summary>
        /// <param name="element">The leaf element type.</param>
        /// <param name="depth">The nesting depth, 1 or more.</param>
        /// <returns>The type.</returns>
        internal static Type Jagged(Type element, int depth)
        {
            Type t = element;
            for (int i = 0; i < depth; i++)
                t = t.MakeArrayType();
            return t;
        }

        /// <summary>The public <c>op_Explicit(NDArray)</c> overload that returns <paramref name="target"/>, if any.</summary>
        /// <param name="target">The conversion's target type.</param>
        /// <returns>The operator's method, or null when NDArray declares none.</returns>
        internal static MethodInfo Operator(Type target)
            => typeof(NDArray).GetMethods(BindingFlags.Public | BindingFlags.Static)
                .SingleOrDefault(m => m.Name == "op_Explicit" && m.ReturnType == target
                                      && m.GetParameters() is { Length: 1 } p && p[0].ParameterType == typeof(NDArray));

        /// <summary>
        ///     Runs the explicit conversion to <paramref name="target"/> on <paramref name="nd"/>, rethrowing whatever the
        ///     operator throws as it is (not wrapped in TargetInvocationException), so tests assert its exact type and text.
        /// </summary>
        /// <param name="target">The target type (must have an operator).</param>
        /// <param name="nd">The source, or null.</param>
        /// <returns>The operator's result.</returns>
        /// <exception cref="InvalidOperationException">No operator converts to <paramref name="target"/>.</exception>
        internal static object Cast(Type target, NDArray nd)
        {
            var op = Operator(target) ?? throw new InvalidOperationException($"No explicit operator converts NDArray to {target}.");
            try
            {
                return op.Invoke(null, new object[] { nd });
            }
            catch (TargetInvocationException e) when (e.InnerException is not null)
            {
                // Unwrap with the original stack, so the test sees the operator's own exception.
                ExceptionDispatchInfo.Capture(e.InnerException).Throw();
                throw;
            }
        }

        /// <summary>
        ///     A result's elements in logical order: a jagged array level by level, a rectangular one row-major (C#'s own
        ///     enumeration order), down to the scalar elements (a <c>string</c> counts as a scalar).
        /// </summary>
        /// <param name="array">The result.</param>
        /// <returns>The elements.</returns>
        internal static List<object> Flatten(Array array)
        {
            var into = new List<object>();
            Walk(array);
            return into;

            void Walk(Array a)
            {
                if (a.GetType().GetElementType()!.IsArray)
                {
                    foreach (Array child in a)
                        Walk(child);
                    return;
                }
                foreach (var item in a)
                    into.Add(item);
            }
        }

        /// <summary>
        ///     The shape a result spells: a rectangular array's length per dimension, or a jagged array's length per level
        ///     with every level checked to be uniform. <see cref="Flatten"/> alone cannot see a result nested in the wrong
        ///     axis order - the same elements in the same order, in rows of other lengths - and this can.
        /// </summary>
        /// <param name="array">A vector, rectangular or jagged result; not a byte-string result, whose last level is
        ///     ragged by design.</param>
        /// <returns>The lengths, outermost first; a jagged level of length 0 ends the walk (nothing below it to measure).</returns>
        /// <exception cref="AssertFailedException">A jagged level is ragged (a row as long as no sibling).</exception>
        internal static long[] ShapeOf(Array array)
        {
            if (array.Rank > 1)
                return Enumerable.Range(0, array.Rank).Select(d => (long)array.GetLength(d)).ToArray();
            if (!array.GetType().GetElementType()!.IsArray || array.Length == 0)
                return new long[] { array.Length };
            // Every row must have the first row's shape: a jagged result of an array is never ragged.
            long[] inner = null;
            foreach (Array child in array)
            {
                long[] shape = ShapeOf(child);
                if (inner is null)
                    inner = shape;
                else
                    shape.Should().Equal(inner, "every row of a jagged level has the first row's shape");
            }
            return new long[] { array.Length }.Concat(inner!).ToArray();
        }

        /// <summary>
        ///     Special values of a source dtype, an even count (so the same values reshape to 2 rows): from float64 specials
        ///     for the float dtypes, from int64 edges (which wrap into the narrower ones) for the integer dtypes and char, plus
        ///     own lists for bool, decimal and complex.
        /// </summary>
        /// <param name="dtype">The source dtype.</param>
        /// <returns>A 1-D array of the specials.</returns>
        internal static NDArray Specials(NPTypeCode dtype)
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

        /// <summary>
        ///     A str, a bytes and a StringDType array of <paramref name="dims"/> whose every element is
        ///     <paramref name="text"/> (an empty <paramref name="dims"/> gives 0-d arrays).
        /// </summary>
        /// <param name="text">The element text, ASCII.</param>
        /// <param name="dims">The shape; empty for 0-d.</param>
        /// <returns>The three arrays, each named by its kind.</returns>
        internal static IEnumerable<(string Name, NDArray Source)> TextArrays(string text, long[] dims)
        {
            string[] texts = Enumerable.Repeat(text, Size(dims)).ToArray();
            // A 0-d array is element 0 of a one-element vector: one spelling for every kind, StringDType included.
            NDArray Shaped(NDArray vector) => dims.Length == 0 ? vector[0] : vector.reshape(new Shape(dims));
            yield return ("str", Shaped(np.array(texts)));
            yield return ("bytes", Shaped(np.array(texts, "S" + text.Length.ToString(CultureInfo.InvariantCulture))));
            yield return ("StringDType", Shaped(np.array(texts.Cast<object>().ToArray(), np.dtypes.StringDType())));
        }

        /// <summary>
        ///     A list result's elements in logical order, down <paramref name="depth"/> levels of lists (the elements may be
        ///     lists themselves below that, as a byte-string leaf's <c>List&lt;byte&gt;</c> is).
        /// </summary>
        /// <param name="list">A <c>List&lt;T&gt;</c> nested <paramref name="depth"/> deep.</param>
        /// <param name="depth">The levels to walk (1 for a flat list).</param>
        /// <returns>The elements.</returns>
        internal static List<object> FlattenList(IList list, int depth)
        {
            var into = new List<object>();
            Walk(list, depth);
            return into;

            void Walk(IList level, int d)
            {
                foreach (var item in level)
                {
                    if (d > 1)
                        Walk((IList)item, d - 1);
                    else
                        into.Add(item);
                }
            }
        }

        /// <summary>
        ///     The shape a list result spells, <paramref name="depth"/> levels deep, every level checked to be uniform: a
        ///     list nested in the wrong axis order has the same elements in the same order but rows of other lengths.
        /// </summary>
        /// <param name="list">A list nested <paramref name="depth"/> deep.</param>
        /// <param name="depth">The levels to measure.</param>
        /// <returns>The lengths, outermost first; an empty level ends the walk (nothing below it to measure).</returns>
        /// <exception cref="AssertFailedException">A level is ragged.</exception>
        internal static long[] ListShape(IList list, int depth)
        {
            if (depth == 1 || list.Count == 0)
                return new long[] { list.Count };
            long[] inner = null;
            foreach (IList child in list)
            {
                long[] shape = ListShape(child, depth - 1);
                if (inner is null)
                    inner = shape;
                else
                    shape.Should().Equal(inner, "every row of a list level has the first row's shape");
            }
            return new long[] { list.Count }.Concat(inner!).ToArray();
        }

        /// <summary>The list type nested <paramref name="depth"/> deep around <paramref name="element"/>.</summary>
        /// <param name="element">The innermost element type.</param>
        /// <param name="depth">1 for <c>List&lt;T&gt;</c>.</param>
        /// <returns>The constructed type.</returns>
        internal static Type ListOf(Type element, int depth)
        {
            Type t = element;
            for (int i = 0; i < depth; i++)
                t = typeof(List<>).MakeGenericType(t);
            return t;
        }

        /// <summary>The C# spelling of a nested list type (<c>List&lt;List&lt;int&gt;&gt;</c>), as the refusal texts print it.</summary>
        /// <param name="element">The innermost element type.</param>
        /// <param name="depth">The nesting depth.</param>
        /// <returns>The spelling.</returns>
        internal static string ListSpelling(Type element, int depth)
            => string.Concat(Enumerable.Repeat("List<", depth)) + Keyword(element) + new string('>', depth);

        /// <summary>A result's innermost arrays (the leaves), by reference, in logical order.</summary>
        /// <param name="array">A jagged result.</param>
        /// <returns>The leaves.</returns>
        internal static List<Array> Leaves(Array array)
        {
            var leaves = new List<Array>();
            Walk(array);
            return leaves;

            void Walk(Array a)
            {
                if (a.GetType().GetElementType()!.IsArray)
                {
                    foreach (Array child in a)
                        Walk(child);
                    return;
                }
                leaves.Add(a);
            }
        }

        /// <summary>
        ///     The byte strings of a byte-string result (a text array's bytes, one level deeper than its rank): the
        ///     <c>byte[]</c> items of its last level, in logical order.
        /// </summary>
        /// <param name="array">A <c>byte[][]</c>, <c>byte[][][]</c>, ... result.</param>
        /// <param name="depth">The result's nesting depth (2 for <c>byte[][]</c>).</param>
        /// <returns>The byte strings (null for a missing value).</returns>
        internal static List<byte[]> ByteStrings(Array array, int depth)
        {
            var into = new List<byte[]>();
            Walk(array, depth);
            return into;

            void Walk(Array a, int d)
            {
                if (d == 2)
                {
                    foreach (byte[] item in a)
                        into.Add(item);
                    return;
                }
                foreach (Array child in a)
                    Walk(child, d - 1);
            }
        }

        /// <summary>Integers as Python's tuple text - <c>()</c>, <c>(3,)</c>, <c>(2, 3)</c> - as the refusal texts print shapes.</summary>
        /// <param name="dims">The items.</param>
        /// <returns>The tuple text.</returns>
        internal static string Tuple(long[] dims)
            => dims.Length == 1 ? $"({dims[0]},)" : "(" + string.Join(", ", dims.Select(d => d.ToString(CultureInfo.InvariantCulture))) + ")";

        /// <summary>
        ///     The dimensions of the source array built for a target of rank <paramref name="rank"/>: five elements for a
        ///     vector, lengths 2 and 3 mixed above it (so a transposed axis order would be visible; 96 elements at rank 6).
        /// </summary>
        /// <param name="rank">The rank, 1 to <see cref="MaxRank"/>.</param>
        /// <returns>A fresh dimension array.</returns>
        internal static long[] DimsFor(int rank)
            => rank == 1 ? new long[] { 5 } : new long[] { 2, 3, 2, 2, 2, 2 }.Take(rank).ToArray();

        /// <summary>The element count of a shape (1 for a 0-d shape).</summary>
        /// <param name="dims">The dimensions.</param>
        /// <returns>The product.</returns>
        internal static int Size(long[] dims) => (int)dims.Aggregate(1L, (a, b) => a * b);

        /// <summary>
        ///     An array's elements in logical C order, boxed as their CLR type, read through <c>ToArray&lt;T&gt;()</c> (a
        ///     route independent of the cast operators).
        /// </summary>
        /// <param name="a">A numeric array.</param>
        /// <returns>The boxed elements.</returns>
        /// <exception cref="ArgumentOutOfRangeException">A dtype outside the 15.</exception>
        internal static object[] Boxed(NDArray a) => a.typecode switch
        {
            NPTypeCode.Boolean => a.ToArray<bool>().Cast<object>().ToArray(),
            NPTypeCode.Byte => a.ToArray<byte>().Cast<object>().ToArray(),
            NPTypeCode.SByte => a.ToArray<sbyte>().Cast<object>().ToArray(),
            NPTypeCode.Int16 => a.ToArray<short>().Cast<object>().ToArray(),
            NPTypeCode.UInt16 => a.ToArray<ushort>().Cast<object>().ToArray(),
            NPTypeCode.Int32 => a.ToArray<int>().Cast<object>().ToArray(),
            NPTypeCode.UInt32 => a.ToArray<uint>().Cast<object>().ToArray(),
            NPTypeCode.Int64 => a.ToArray<long>().Cast<object>().ToArray(),
            NPTypeCode.UInt64 => a.ToArray<ulong>().Cast<object>().ToArray(),
            NPTypeCode.Char => a.ToArray<char>().Cast<object>().ToArray(),
            NPTypeCode.Half => a.ToArray<Half>().Cast<object>().ToArray(),
            NPTypeCode.Single => a.ToArray<float>().Cast<object>().ToArray(),
            NPTypeCode.Double => a.ToArray<double>().Cast<object>().ToArray(),
            NPTypeCode.Decimal => a.ToArray<decimal>().Cast<object>().ToArray(),
            NPTypeCode.Complex => a.ToArray<Complex>().Cast<object>().ToArray(),
            _ => throw new ArgumentOutOfRangeException(nameof(a), a.typecode, null),
        };

        /// <summary>
        ///     Bit-for-bit equality of two boxed elements: the raw bits of a float, Half or complex (so NaN payloads, the
        ///     sign of zero and the sign of NaN count), the four ints of a decimal (scale and sign of zero count), the
        ///     contents of a byte string (two reads of a bytes element are two arrays), plain equality otherwise.
        /// </summary>
        /// <param name="a">One element.</param>
        /// <param name="b">The other.</param>
        /// <returns>True when the bits are the same.</returns>
        internal static bool BitEquals(object a, object b) => (a, b) switch
        {
            (byte[] x, byte[] y) => x.AsSpan().SequenceEqual(y),
            (double x, double y) => BitConverter.DoubleToInt64Bits(x) == BitConverter.DoubleToInt64Bits(y),
            (float x, float y) => BitConverter.SingleToInt32Bits(x) == BitConverter.SingleToInt32Bits(y),
            (Half x, Half y) => BitConverter.HalfToInt16Bits(x) == BitConverter.HalfToInt16Bits(y),
            (Complex x, Complex y) => BitConverter.DoubleToInt64Bits(x.Real) == BitConverter.DoubleToInt64Bits(y.Real)
                                      && BitConverter.DoubleToInt64Bits(x.Imaginary) == BitConverter.DoubleToInt64Bits(y.Imaginary),
            (decimal x, decimal y) => decimal.GetBits(x).SequenceEqual(decimal.GetBits(y)),
            _ => Equals(a, b),
        };

        /// <summary>Asserts two element sequences are equal bit for bit, naming the first difference.</summary>
        /// <param name="actual">The cast's elements.</param>
        /// <param name="expected">The expected elements.</param>
        /// <param name="because">The case.</param>
        /// <exception cref="AssertFailedException">A length or an element differs.</exception>
        internal static void ShouldBitEqual(IReadOnlyList<object> actual, IReadOnlyList<object> expected, string because)
        {
            actual.Count.Should().Be(expected.Count, because);
            for (int i = 0; i < actual.Count; i++)
                if (!BitEquals(actual[i], expected[i]))
                    Assert.Fail($"{because}: element {i} is {Describe(actual[i])}, expected {Describe(expected[i])}");

            static string Describe(object o) => o switch
            {
                double d => $"{d.ToString("R", CultureInfo.InvariantCulture)} (bits {BitConverter.DoubleToInt64Bits(d):X16})",
                float f => $"{f.ToString("R", CultureInfo.InvariantCulture)} (bits {BitConverter.SingleToInt32Bits(f):X8})",
                Half h => $"{(float)h} (bits {BitConverter.HalfToInt16Bits(h):X4})",
                null => "null",
                _ => $"{o} ({o.GetType().Name})",
            };
        }
    }
}
