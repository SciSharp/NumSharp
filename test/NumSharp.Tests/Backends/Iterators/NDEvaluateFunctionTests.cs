using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using AwesomeAssertions.Execution;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Kernels;

namespace NumSharp.Tests.Backends.Iterators
{
    /// <summary>
    ///     The functions of NumPy that other nodes compute (np.sinc, np.i0, np.nan_to_num, np.modf, ...) and np.isin, which runs as a
    ///     statement: as nodes of an expression they give what np's own functions give.
    /// </summary>
    /// <remarks>
    ///     np's functions are the reference: the oracle holds each of them to NumPy over these dtypes and layouts, and block C22 of
    ///     the evaluate corpus holds the nodes to it directly. What is compared is the dtype, the shape, the order in memory, every
    ///     bit, and the text of a refusal.
    /// </remarks>
    [TestClass]
    public class NDEvaluateFunctionTests
    {
        private static readonly NPTypeCode[] Dtypes =
        {
            NPTypeCode.Boolean, NPTypeCode.SByte, NPTypeCode.Byte, NPTypeCode.Int16, NPTypeCode.UInt16, NPTypeCode.Char, NPTypeCode.Int32, NPTypeCode.UInt32, NPTypeCode.Int64, NPTypeCode.UInt64,
            NPTypeCode.Half, NPTypeCode.Single, NPTypeCode.Double, NPTypeCode.Decimal, NPTypeCode.Complex,
        };

        /// <summary>The functions of one operand, as a node and as np's function.</summary>
        private static readonly (string Name, Func<NDExpr, NDExpr> Node, Func<NDArray, NDArray> Function)[] OfOne =
        {
            ("sinc", NDExpr.Sinc, x => np.sinc(x)), ("i0", NDExpr.I0, x => np.i0(x)), ("fix", NDExpr.Fix, x => np.fix(x)), ("isreal", NDExpr.IsReal, x => np.isreal(x)), ("iscomplex", NDExpr.IsComplex, x => np.iscomplex(x)),
            ("modf[0]", x => NDExpr.Modf(x).Fractional, x => np.modf(x).Fractional), ("modf[1]", x => NDExpr.Modf(x).Integral, x => np.modf(x).Integral),
            ("frexp[0]", x => NDExpr.Frexp(x).Mantissa, x => np.frexp(x).Mantissa), ("frexp[1]", x => NDExpr.Frexp(x).Exponent, x => np.frexp(x).Exponent),
            ("nan_to_num", x => NDExpr.NanToNum(x), x => np.nan_to_num(x)), ("nan_to_num with fills", x => NDExpr.NanToNum(x, 7, 1e3, -5), x => np.nan_to_num(x, nan: 7, posinf: 1e3, neginf: -5)),
            ("nan_to_num to an infinity", x => NDExpr.NanToNum(x, double.PositiveInfinity, neginf: 2.5), x => np.nan_to_num(x, nan: double.PositiveInfinity, neginf: 2.5)),
            ("nan_to_num of one kind", x => NDExpr.NanToNum(x, posinf: true), x => np.nan_to_num(x, posinf: true)),
        };

        /// <summary>Numbers where the functions change their ways: zeros of both signs, whole numbers, halves, the edges of i0's two
        ///     series, subnormals, infinities, NaN; what of it a dtype holds.</summary>
        /// <param name="type">The dtype.</param>
        /// <returns>A row-major matrix.</returns>
        private static NDArray Values(NPTypeCode type)
        {
            double[] v = { 0, -0.0, 1, -1, 0.5, -2.5, 3.75, 1e-3, 100.25, -7, double.NaN, double.PositiveInfinity, double.NegativeInfinity, 5e-324, 1e-310, 9, 8, 8.0001, 0.1, -0.3, 1e30, 12345.678, 0.9999999, 2 };
            if (type == NPTypeCode.Complex)
                return np.array(v.Select((re, i) => new Complex(re, v[(i * 7 + 3) % v.Length])).Concat(v.Select(re => new Complex(re, 0))).ToArray()).reshape(6, 8);
            if (type == NPTypeCode.Decimal)
                return np.array(new[] { 0m, 1, -1, 0.5m, -2.5m, 3.75m, 100.25m, -7, 9, 8, 8.1m, 0.10m }).reshape(3, 4);
            if (type is NPTypeCode.Half or NPTypeCode.Single or NPTypeCode.Double)
                return np.array(v).reshape(4, 6).astype(type);
            var whole = np.array(new[] { 0, 1, 2, 3, 5, 8, 9, 60, 7, 4, 1, 0 }).reshape(3, 4);
            return (type is NPTypeCode.SByte or NPTypeCode.Int16 or NPTypeCode.Int32 or NPTypeCode.Int64 ? -whole : whole).astype(type);
        }

        /// <summary>A call's answer as text, or its refusal: a <see cref="TypeError"/> under that name whatever class of it was
        ///     thrown.</summary>
        /// <param name="call">The call.</param>
        /// <returns>The dtype, the shape, the steps along the axes longer than one element, and the bytes.</returns>
        private static string Outcome(Func<NDArray> call)
        {
            NDArray r;
            try
            {
                r = call();
            }
            catch (Exception e)
            {
                return $"{(e is TypeError ? nameof(TypeError) : e.GetType().Name)}: {e.Message}";
            }

            using var copy = r.copy('C');
            return $"{r.dtype} ({string.Join(",", r.shape)}) ({string.Join(",", r.Shape.strides.Select((s, k) => r.shape[k] == 1 ? 0 : s))}) {(r.typecode == NPTypeCode.String ? r.ToString(false) : Convert.ToHexString(copy.tobytes()))}";
        }

        /// <summary>Each function of one operand, over every dtype and in every layout: alone, and between other nodes.</summary>
        [TestMethod]
        public void OfOneOperand_AnswerAsNp()
        {
            var layouts = new (string Name, Func<NDArray, NDArray> View)[]
            {
                ("row-major", a => a), ("column-major", a => np.asfortranarray(a)), ("reversed", a => a["::-1"]), ("stepped", a => a[":, ::2"]), ("transposed", a => a.T), ("repeated", a => np.broadcast_to(a["0"], a.Shape)),
                ("0-d", a => a["0, 1"]), ("empty", a => a[":0"]),
            };
            using var scope = new AssertionScope();
            foreach (var (name, node, function) in OfOne)
                foreach (var type in Dtypes)
                    foreach (var (layout, view) in layouts)
                    {
                        var x = view(Values(type));
                        Outcome(() => np.evaluate(node(x))).Should().Be(Outcome(() => function(x)), "np.{0} over {1}, {2}", name, type, layout);
                        Outcome(() => np.evaluate(node((NDExpr)x + x) + 1)).Should().Be(Outcome(() => function(x + x) + 1), "np.{0}(x + x) + 1 over {1}, {2}", name, type, layout);
                    }
        }

        /// <summary>np.float_power, np.ldexp, np.divmod and np.isin over every pair of dtypes.</summary>
        /// <remarks>What np.divmod refuses is refused as its two halves, <c>a // b</c> and <c>a % b</c>, whose names the text
        ///     has.</remarks>
        [TestMethod]
        public void OfTwoOperands_AnswerAsNp()
        {
            using var scope = new AssertionScope();
            foreach (var p in Dtypes)
                foreach (var q in Dtypes)
                {
                    NDArray a = Values(p).ravel(), b = Values(q).ravel();
                    string both = $":{System.Math.Min(a.size, b.size)}";
                    (a, b) = (a[both], b[both]);
                    Outcome(() => np.evaluate(NDExpr.FloatPower(a, b))).Should().Be(Outcome(() => np.float_power(a, b)), "float_power({0}, {1})", p, q);
                    Outcome(() => np.evaluate(NDExpr.Ldexp(a, b))).Should().Be(Outcome(() => np.ldexp(a, b)), "ldexp({0}, {1})", p, q);
                    Outcome(() => np.evaluate(NDExpr.IsIn(a, b[":4"]))).Should().Be(Outcome(() => np.isin(a, b[":4"])), "isin({0}, {1})", p, q);
                    Outcome(() => np.evaluate(NDExpr.Divmod(a, b).Quotient)).Should().Be(Outcome(() => np.divmod(a, b).Item1).Replace("'divmod'", "'floor_divide'"), "divmod({0}, {1})[0]", p, q);
                    Outcome(() => np.evaluate(NDExpr.Divmod(a, b).Remainder)).Should().Be(Outcome(() => np.divmod(a, b).Item2).Replace("'divmod'", "'remainder'"), "divmod({0}, {1})[1]", p, q);
                }
        }

        /// <summary>A C# number as an operand has its own dtype beside an array, and alone (<c>np.sinc(0.5f)</c> is a float32).</summary>
        [TestMethod]
        public void Numbers_AreOperands()
        {
            using var scope = new AssertionScope();
            foreach (var type in Dtypes)
            {
                var x = Values(type);
                foreach (var (what, node, function) in new (string, Func<NDExpr>, Func<NDArray>)[]
                         {
                             ("float_power(x, 2)", () => NDExpr.FloatPower(x, 2), () => np.float_power(x, 2)), ("float_power(x, 0.5)", () => NDExpr.FloatPower(x, 0.5), () => np.float_power(x, 0.5)), ("float_power(2, x)", () => NDExpr.FloatPower(2, x), () => np.float_power(2, x)),
                             ("ldexp(x, 3)", () => NDExpr.Ldexp(x, 3), () => np.ldexp(x, 3)), ("ldexp(x, -2000)", () => NDExpr.Ldexp(x, -2000L), () => np.ldexp(x, -2000L)), ("ldexp(x, 2.0), refused", () => NDExpr.Ldexp(x, 2.0), () => np.ldexp(x, 2.0)),
                             ("ldexp(1.5, x)", () => NDExpr.Ldexp(1.5, x), () => np.ldexp(1.5, x)), ("ldexp(1.5f, x)", () => NDExpr.Ldexp(1.5f, x), () => np.ldexp(1.5f, x)),
                         })
                    Outcome(() => np.evaluate(node())).Should().Be(Outcome(function), "{0} over {1}", what, type);
            }

            foreach (var (number, array) in new (NDExpr, NDArray)[] { (0.5, NDArray.Scalar(0.5)), (0.5f, NDArray.Scalar(0.5f)), ((Half)0.5, NDArray.Scalar((Half)0.5)), (3, NDArray.Scalar(3L)), ((short)3, NDArray.Scalar((short)3)), (true, NDArray.Scalar(true)), (new Complex(1, 2), NDArray.Scalar(new Complex(1, 2))) })
                foreach (var (name, node, function) in OfOne)
                    Outcome(() => np.evaluate(node(number))).Should().Be(Outcome(() => function(array)), "np.{0} of a {1} alone", name, array.dtype);
        }

        /// <summary>
        ///     np.nan_to_num decides by its operand alone what is replaced, and fills that are arrays go into it as np.copyto writes
        ///     them: they broadcast to the operand, and it never to them.
        /// </summary>
        /// <remarks>
        ///     NumPy 2.5.4: a NaN that becomes an infinity stays one. np's own function lost that where a fill was an array (fixed with
        ///     this test).
        /// </remarks>
        [TestMethod]
        public void NanToNum_FillsWithArrays()
        {
            using var x = np.array(new[] { double.NaN, double.PositiveInfinity, double.NegativeInfinity, 1.0 });
            using var infinities = np.full(new Shape(4), double.PositiveInfinity);
            using var fives = np.full(new Shape(4), 5.0);
            const double Max = double.MaxValue, Inf = double.PositiveInfinity;
            foreach (var (what, node, function, numPy) in new (string, NDExpr, Func<NDArray>, double[])[]
                     {
                         ("infinities for NaN", NDExpr.NanToNum(x, infinities), () => np.nan_to_num(x, nan: infinities), new[] { Inf, Max, -Max, 1 }), ("minus infinities for +inf", NDExpr.NanToNum(x, posinf: -infinities), () => np.nan_to_num(x, posinf: -infinities), new[] { 0, -Inf, -Max, 1 }),
                         ("an array and a number", NDExpr.NanToNum(x, fives, 2, -infinities), () => np.nan_to_num(x, nan: fives, posinf: 2, neginf: -infinities), new[] { 5, 2, -Inf, 1 }), ("a 0-d array", NDExpr.NanToNum(x, NDArray.Scalar(3.0)), () => np.nan_to_num(x, nan: NDArray.Scalar(3.0)), new[] { 3, Max, -Max, 1 }),
                         ("a computed fill", NDExpr.NanToNum(x, (NDExpr)fives * 2), () => np.nan_to_num(x, nan: fives * 2), new[] { 10, Max, -Max, 1 }),
                     })
            {
                np.evaluate(node).ToArray<double>().Should().Equal(numPy, "{0}", what);
                function().ToArray<double>().Should().Equal(numPy, "np.nan_to_num with {0}", what);
            }

            // One that is larger than x does not stretch it.
            using var many = np.ones(new Shape(3, 4));
            Outcome(() => np.evaluate(NDExpr.NanToNum(x, many))).Should().Be(Outcome(() => np.nan_to_num(x, nan: many))).And.Contain("could not broadcast");
            // A complex fill for a real number, as a number and as an array.
            Outcome(() => np.evaluate(NDExpr.NanToNum(x, new Complex(1, 1)))).Should().Contain("Cannot cast scalar from dtype('complex128') to dtype('float64') according to the rule 'same_kind'");
        }

        /// <summary>
        ///     <c>Complex(re, im)</c> puts two numbers together bit for bit, where <c>re + 1j*im</c> multiplies and gives a NaN for an
        ///     infinite part.
        /// </summary>
        [TestMethod]
        public void Complex_KeepsBothParts()
        {
            double[] parts = { 0, -0.0, 1.5, double.PositiveInfinity, double.NegativeInfinity, double.NaN, BitConverter.Int64BitsToDouble(0x7FF8000000001234), 5e-324 };
            using var re = np.array(parts);
            using var im = np.array(Enumerable.Reverse(parts).ToArray());
            using var z = np.evaluate(NDExpr.Complex(re, im));
            z.typecode.Should().Be(NPTypeCode.Complex);
            for (int i = 0; i < parts.Length; i++)
            {
                BitConverter.DoubleToInt64Bits(z.GetComplex(i).Real).Should().Be(BitConverter.DoubleToInt64Bits(parts[i]));
                BitConverter.DoubleToInt64Bits(z.GetComplex(i).Imaginary).Should().Be(BitConverter.DoubleToInt64Bits(parts[^(i + 1)]));
            }

            double.IsNaN(np.evaluate((NDExpr)np.ones(1) + new Complex(0, 1) * (NDExpr)np.full(new Shape(1), double.PositiveInfinity)).GetComplex(0).Real).Should().BeTrue("NumPy's idiom loses the real part");
            np.evaluate(NDExpr.Complex(np.ones(1), double.PositiveInfinity)).GetComplex(0).Should().Be(new Complex(1, double.PositiveInfinity));

            // Every real dtype is a part, numbers too; the parts broadcast; the parts of the result are the parts.
            foreach (var type in Dtypes.Where(t => t != NPTypeCode.Complex))
                np.evaluate(NDExpr.Imag(NDExpr.Complex(2, np.arange(3).astype(type)))).ToArray<double>().Should().Equal(new double[] { 0, 1, type == NPTypeCode.Boolean ? 1 : 2 }, "of {0}", type);
            np.evaluate(NDExpr.Complex(np.arange(3.0).reshape(3, 1), np.arange(2.0))).shape.Should().Equal(3, 2);
            ((Action)(() => np.evaluate(NDExpr.Complex(z, 1)))).Should().Throw<TypeError>().WithMessage("*takes a real and an imaginary part*");
            ((Action)(() => np.evaluate(NDExpr.Complex(np.array(new[] { "a" }), 1)))).Should().Throw<TypeError>().WithMessage("*two real numbers*");
        }

        /// <summary>
        ///     np.isin in an expression: its elements may be computed, what they are looked up in has its own shape, and the bools go
        ///     on in the kernel. Text is looked up too.
        /// </summary>
        [TestMethod]
        public void IsIn_IsAStatementOfTheExpression()
        {
            using var code = np.arange(12).reshape(3, 4);
            using var price = np.arange(12.0).reshape(3, 4) - 4;
            using var keys = np.array(new[,] { { 6, 2 }, { 20, 8 } });
            var node = NDExpr.IsIn((NDExpr)code * 2, keys) & ((NDExpr)price > 0);
            using var expected = np.isin(code * 2, keys) & (price > 0);
            using var scope = new AssertionScope();
            np.evaluate(node).ToArray<bool>().Should().Equal(expected.ToArray<bool>());
            np.evaluate(NDExpr.IsIn(NDExpr.Input(0) * 2, NDExpr.Input(2)) & (NDExpr.Input(1) > 0), new[] { code, price, keys }).ToArray<bool>().Should().Equal(expected.ToArray<bool>(), "by position");
            node.Compile().Evaluate().ToArray<bool>().Should().Equal(expected.ToArray<bool>(), "through a handle");
            np.evaluate(NDExpr.CountNonzero(node)).GetInt64(0).Should().Be((long)np.count_nonzero(expected), "under a reduction");
            np.evaluate(NDExpr.Sum((NDExpr)price, 0, where: NDExpr.IsIn(code, keys))).ToArray<double>().Should().Equal(np.sum(price, 0, where: np.isin(code, keys)).ToArray<double>(), "as a mask");

            foreach (var (unique, invert, kind) in new (bool, bool, string)[] { (false, true, null), (true, false, "sort"), (false, false, "table"), (false, true, "sort"), (false, false, "guess") })
                Outcome(() => np.evaluate(NDExpr.IsIn(code, keys, unique, invert, kind))).Should().Be(Outcome(() => np.isin(code, keys, unique, invert, kind)), "assume_unique={0}, invert={1}, kind={2}", unique, invert, kind);

            // The keywords of the call shape the result, a bare np.isin's too.
            var into = np.zeros(new Shape(3, 4));
            np.evaluate(NDExpr.IsIn(code, keys), @out: into, where: (NDArray)(code > 4)).Should().BeSameAs(into);
            into.ToArray<double>().Should().Equal(0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0);
            np.evaluate(NDExpr.IsIn(code, keys), dtype: np.int16).typecode.Should().Be(NPTypeCode.Int16);

            // An empty set, a 0-d element, a number for either.
            np.evaluate(NDExpr.IsIn(code, new NDArray(NPTypeCode.Int32, new Shape(0)))).ToArray<bool>().Should().OnlyContain(b => !b);
            np.evaluate(NDExpr.IsIn(NDArray.Scalar(6), keys)).Should().Match<NDArray>(r => r.ndim == 0 && r.GetBoolean());
            np.evaluate(NDExpr.IsIn(code, 6)).ToArray<bool>().Count(b => b).Should().Be(1);

            using var words = np.array(new[] { "a", "bc", "d", "bc" });
            using var some = np.array(new[] { "bc", "x" });
            np.evaluate(NDExpr.IsIn(words, some)).ToArray<bool>().Should().Equal(false, true, false, true);
            np.evaluate(NDExpr.IsIn(words, some) & ((NDExpr)np.arange(4) > 1)).ToArray<bool>().Should().Equal(false, false, false, true);
        }

        /// <summary>What does not fit a result of np.isin is refused as NumPy refuses it: the result has the shape of the elements,
        ///     whatever they were looked up in.</summary>
        [TestMethod]
        public void IsIn_HasTheShapeOfItsElements()
        {
            using var code = np.arange(3);
            using var keys = np.arange(5);
            using var other = np.arange(4);
            ((Action)(() => np.evaluate(NDExpr.IsIn(code, keys) + (NDExpr)other))).Should().Throw<IncorrectShapeException>()
                .WithMessage("operands could not be broadcast together with shapes (3,) (4,) ");
            np.evaluate(NDExpr.IsIn(code, keys) + (NDExpr)code).shape.Should().Equal(3);

            // np.isin reshapes a flat answer: its order in memory is the row-major one, whatever the elements' is.
            using var columns = np.asfortranarray(np.arange(6).reshape(2, 3));
            np.evaluate(NDExpr.IsIn(columns, keys)).strides.Should().Equal(3, 1);
            np.evaluate(NDExpr.IsIn((NDExpr)columns * 2, keys)).strides.Should().Equal(3, 1);
            np.evaluate(NDExpr.IsIn(columns, keys) | (NDExpr)columns > 1).strides.Should().Equal(np.bitwise_or(np.isin(columns, keys), columns > 1).strides, "and the next ufunc sees two orders");
        }

        /// <summary>Text under these functions: np's answer where it has one (np.i0 reads numbers out of it), its refusal where it has
        ///     none.</summary>
        [TestMethod]
        public void Text_IsNpsToAnswer()
        {
            using var words = np.array(new[] { "1.5", "2", "-3" });
            using var variable = words.astype(np.dtypes.StringDType());
            using var numbers = np.arange(3.0);
            using var scope = new AssertionScope();
            foreach (var text in new[] { words, variable })
            {
                foreach (var (name, node, function) in OfOne.Where(f => f.Name != "fix"))
                    Outcome(() => np.evaluate(node(text))).Should().Be(Outcome(() => function(text)), "np.{0} of {1}", name, text.dtype);
                Outcome(() => np.evaluate(NDExpr.FloatPower(text, numbers))).Should().Be(Outcome(() => np.float_power(text, numbers)), "float_power of {0}", text.dtype);
                Outcome(() => np.evaluate(NDExpr.Ldexp(numbers, text))).Should().Be(Outcome(() => np.ldexp(numbers, text)), "ldexp of {0}", text.dtype);
            }

            np.evaluate(NDExpr.I0(words) * 2).typecode.Should().Be(NPTypeCode.Double, "and goes on as a number");
        }

        /// <summary>
        ///     A function that several nodes read is computed once, equal ones share a program and a kernel, and the options of a
        ///     function are part of what it is.
        /// </summary>
        [TestMethod]
        [DoNotParallelize]
        public void Programs_AreSharedByWhatTheyCompute()
        {
            using var a = np.arange(8.0) - 3;
            using var b = np.arange(8.0) / 7;
            np.evaluate(NDExpr.NanToNum((NDExpr)a / b, 1.5) + b);
            int kernels = GeneratedDelegates.InnerLoopCount;
            np.evaluate(NDExpr.NanToNum((NDExpr)b / a, 2.5) + a);
            GeneratedDelegates.InnerLoopCount.Should().Be(kernels, "the same formula with another number and other arrays");
            np.evaluate(NDExpr.NanToNum((NDExpr)b / a, posinf: 2.5) + a);
            GeneratedDelegates.InnerLoopCount.Should().BeGreaterThan(kernels, "another keyword is another formula");

            using var x = np.array(new[] { 0.0, double.NaN, double.PositiveInfinity });
            np.evaluate(NDExpr.NanToNum(x, nan: 9)).ToArray<double>().Should().Equal(0, 9, double.MaxValue);
            np.evaluate(NDExpr.NanToNum(x, posinf: 9)).ToArray<double>().Should().Equal(0, 0, 9);
            np.evaluate(NDExpr.IsIn(np.arange(3), np.arange(2))).ToArray<bool>().Should().Equal(true, true, false);
            np.evaluate(NDExpr.IsIn(np.arange(3), np.arange(2), invert: true)).ToArray<bool>().Should().Equal(false, false, true);

            // Read twice, computed once: the difference of a value with itself, and a text that names it.
            var s = NDExpr.Sinc(a);
            np.evaluate(s - s).ToArray<double>().Should().OnlyContain(v => v == 0);
        }

        /// <summary>
        ///     The parts that have vectors stay vectorized: np.nan_to_num with numbers, and both parts of np.modf where the runtime has
        ///     a vector truncation.
        /// </summary>
        /// <remarks>Read off the expansion a compile makes, not off a clock.</remarks>
        [TestMethod]
        public void Vectors_AreKept()
        {
            bool hasVectors = System.Runtime.Intrinsics.Vector128.IsHardwareAccelerated, truncates = hasVectors && NDExpr.Truncate(NDExpr.Input(0)).SupportsSimdAt(NPTypeCode.Double);
            foreach (var (name, node, isExpected) in new (string, NDExpr, bool)[]
                     {
                         ("nan_to_num", NDExpr.NanToNum(NDExpr.Input(0) / NDExpr.Input(1)), hasVectors), ("nan_to_num with fills", NDExpr.NanToNum(NDExpr.Input(0), 1, 2, 3) * NDExpr.Input(1), hasVectors),
                         ("modf[0]", NDExpr.Modf(NDExpr.Input(0)).Fractional, truncates), ("modf[1]", NDExpr.Modf(NDExpr.Input(0)).Integral, truncates), ("i0", NDExpr.I0(NDExpr.Input(0)), false),
                     })
                foreach (var type in new[] { NPTypeCode.Single, NPTypeCode.Double })
                {
                    var types = new[] { type, type };
                    node.ResolveNumPyTypes(types, out var nodeTypes);
                    var expanded = SelectNode.Expand(node, nodeTypes);
                    // The numbers are computed before the loop, as the compile does it.
                    expanded.ResolveNumPyTypes(types, out nodeTypes);
                    var numbers = NDExprNumbers.Of(expanded, types, null, nodeTypes);
                    var (tree, treeTypes, isParam) = numbers is null ? (expanded, types, null) : (numbers.Tree, numbers.Types, numbers.IsParam);
                    tree.ResolveNumPyTypes(treeTypes, out nodeTypes);
                    NDExprVectorPlan.TryPlan(tree, treeTypes, nodeTypes, out _, out _, out _, isParam).Should().Be(isExpected, "of np.{0} over {1}", name, type);
                }
        }

        /// <summary>
        ///     A method of the library is no delegate of the caller's: a kernel may compute it for elements nobody asked for, or twice, so
        ///     it takes nothing from the plan that a caller's code would (a statement of its own for a value read once, elements one by
        ///     one under a mask).
        /// </summary>
        [TestMethod]
        public void LibraryMethods_AreNoDelegatesOfTheCaller()
        {
            var (x, y) = (NDExpr.Input(0), NDExpr.Input(1));
            using var scope = new AssertionScope();
            foreach (var node in new[] { NDExpr.I0(x), NDExpr.FloatPower(x, y), NDExpr.Ldexp(x, 2), NDExpr.Frexp(x).Mantissa, NDExpr.Frexp(x).Exponent, NDExpr.Complex(x, y), NDExpr.I0(x) + y })
            {
                var types = new[] { NPTypeCode.Double, NPTypeCode.Double };
                node.ResolveNumPyTypes(types, out var nodeTypes);
                SelectNode.Expand(node, nodeTypes).Holds(NDExprContent.Call).Should().BeFalse("{0} calls nothing of the caller's", node);
            }

            Func<double, double> f = System.Math.Sqrt;
            NDExpr.Call(f, x).Holds(NDExprContent.Call).Should().BeTrue("the control");
        }

        /// <summary>A mask leaves out elements that a function of the library may compute all the same, and a delegate may
        ///     not.</summary>
        [TestMethod]
        public void Masks_GoWithFunctions()
        {
            using var a = np.arange(3000.0) / 10;
            using var mask = np.arange(3000) % 7 == 0;
            foreach (var node in new[] { NDExpr.Sinc(a), NDExpr.FloatPower(a, 1.5), NDExpr.Modf(a).Fractional, NDExpr.Frexp(a).Exponent, NDExpr.NanToNum((NDExpr)a / a) })
            {
                using var whole = np.evaluate(node);
                var into = np.full(a.Shape, -1.0);
                np.evaluate(node, @out: into, where: mask);
                using var expected = np.where(mask, whole, -1.0);
                into.ToArray<double>().Should().Equal(expected.ToArray<double>(), "of {0}", node);
            }
        }

        /// <summary>A raw kernel (<see cref="NDExpr.Compile(NPTypeCode[], NPTypeCode, string)"/>) computes the element-wise functions at its
        ///     one dtype, and refuses np.isin, for which it has no arrays.</summary>
        [TestMethod]
        public unsafe void RawKernels_ComputeWhatIsElementwise()
        {
            double[] x = { 0, 0.5, -1.25, 3 }, y = new double[4];
            foreach (var (node, expected) in new (NDExpr, Func<double, double>)[]
                     {
                         (NDExpr.Sinc(NDExpr.Input(0)), v => np.sinc(NDArray.Scalar(v)).GetDouble()), (NDExpr.I0(NDExpr.Input(0)), v => np.i0(NDArray.Scalar(v)).GetDouble()), (NDExpr.FloatPower(NDExpr.Input(0), 3), v => System.Math.Pow(v, 3)),
                         (NDExpr.NanToNum(NDExpr.Input(0) / NDExpr.Input(0), 7), v => v == 0 ? 7 : 1), (NDExpr.Modf(NDExpr.Input(0)).Fractional, v => v - System.Math.Truncate(v)),
                     })
            {
                var kernel = node.Compile(new[] { NPTypeCode.Double }, NPTypeCode.Double, null);
                fixed (double* p = x, q = y)
                {
                    void** pointers = stackalloc void*[] { p, q };
                    long* strides = stackalloc long[] { 8, 8 };
                    kernel(pointers, strides, 4, null);
                }

                y.Should().Equal(x.Select(expected), "of {0}", node);
            }

            ((Action)(() => NDExpr.IsIn(NDExpr.Input(0), NDExpr.Input(1)).Compile(new[] { NPTypeCode.Double, NPTypeCode.Double }, NPTypeCode.Double, null))).Should().Throw<NotSupportedException>().WithMessage("*np.isin needs its operands whole*");
        }

        /// <summary>Over a matrix the functions give a matrix where NumPy's do; np.isin makes a plain array.</summary>
        [TestMethod]
        public void Matrices_KeepTheirClass()
        {
            using var matrix = np.asmatrix(np.arange(6.0).reshape(2, 3) - 2);
            using var scope = new AssertionScope();
            foreach (var (name, node, function) in OfOne)
                np.evaluate(node(matrix)).GetType().Should().Be(function(matrix).GetType(), "np.{0} of a matrix", name);

            // np.iscomplex makes new zeros of real numbers, whether they are the caller's or computed, and x.imag != 0 of complex ones.
            using var complex = np.asmatrix(np.arange(6.0).reshape(2, 3).astype(np.complex128));
            foreach (var (what, node, isMatrix) in new (string, NDExpr, bool)[]
                     {
                         ("a real matrix", NDExpr.IsComplex(matrix), false), ("a computed real one", NDExpr.IsComplex((NDExpr)matrix * 2), false), ("a complex one", NDExpr.IsComplex(complex), true),
                         ("a computed complex one", NDExpr.IsComplex((NDExpr)complex * 2), true), ("the size of a complex one", NDExpr.IsComplex(NDExpr.Abs(complex)), false), ("isreal of a computed one", NDExpr.IsReal((NDExpr)matrix * 2), true),
                     })
                np.evaluate(node).GetType().Should().Be(isMatrix ? typeof(NDMatrix) : typeof(NDArray), "of {0}", what);
            np.evaluate(NDExpr.IsComplex(NDExpr.Input(1) + 1), new NDArray[] { matrix, complex }).Should().BeOfType<NDMatrix>("by position");
            np.evaluate(NDExpr.IsComplex(NDExpr.Input(0) + 1), new NDArray[] { matrix, complex }).Should().NotBeOfType<NDMatrix>("by position");
            np.evaluate(NDExpr.FloatPower(matrix, 2)).Should().BeOfType<NDMatrix>();
            np.evaluate(NDExpr.IsIn(matrix, np.arange(2.0))).Should().BeOfType(np.isin(matrix, np.arange(2.0)).GetType());
        }
    }
}
