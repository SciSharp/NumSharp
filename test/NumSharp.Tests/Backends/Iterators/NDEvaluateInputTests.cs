using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using AwesomeAssertions.Execution;
using NumSharp.Backends.Iteration;

namespace NumSharp.Tests.Backends.Iterators
{
    /// <summary>
    ///     What an expression reads: arrays of its own, positions of an operand list, C# strings, or nothing at all. The answer
    ///     depends on what a leaf holds and never on how it is named, and an operand that no leaf names takes no part.
    /// </summary>
    /// <remarks>The oracle replays its whole evaluate corpus over positional operands too
    ///     (<c>FuzzCorpusTests.EvaluateOverPositionalOperands</c>); the corners it cannot reach are here.</remarks>
    [TestClass]
    public class NDEvaluateInputTests
    {
        /// <summary>Expressions of two operands that take every route of an evaluation: a kernel, one operation, the statements
        ///     NumPy runs on their own, steps, reductions streamed and not, two reduced trees, a leaf alone.</summary>
        private static readonly (string What, Func<NDExpr, NDExpr, NDExpr> Of)[] Expressions =
        {
            ("a * 2 + 1", (a, b) => a * 2 + 1), ("a + b", (a, b) => a + b), ("b - a * b", (a, b) => b - a * b), ("a", (a, b) => a), ("sqrt(b)", (a, b) => NDExpr.Sqrt(b)),
            ("fmax(a, b) + a", (a, b) => NDExpr.FMax(a, b) + a), ("power(a, 2) * b", (a, b) => NDExpr.Power(a, 2) * b), ("clip(a, b, 5)", (a, b) => NDExpr.Clip(a, b, 5.0)),
            ("where(a > b, a, b)", (a, b) => NDExpr.Where(a > b, a, b)), ("select([a > 2], [b], a)", (a, b) => NDExpr.Select(new[] { a > 2 }, new[] { b }, a)),
            ("cast(a, int32)", (a, b) => NDExpr.Cast(a, np.int32)), ("sum(a)", (a, b) => NDExpr.Sum(a)), ("mean(a * b, 0)", (a, b) => NDExpr.Mean(a * b, 0)),
            ("max(b)", (a, b) => NDExpr.Max(b)), ("argmin(b - a)", (a, b) => NDExpr.ArgMin(b - a)), ("sum(a, where: b > 1)", (a, b) => NDExpr.Sum(a, where: b > 1)),
            ("var(a, mean: 2)", (a, b) => NDExpr.Var(a, mean: 2.0)), ("average(a, weights: b)", (a, b) => NDExpr.Average(a, weights: b)),
        };

        /// <summary>An array's dtype, shape, strides and bytes, for an exact comparison.</summary>
        /// <param name="a">The array.</param>
        /// <returns>The text.</returns>
        private static string Exactly(NDArray a)
        {
            var strides = a.Shape.dimensions.Zip(a.Shape.strides, (d, s) => d == 1 ? 0 : s);
            return $"{a.dtype} ({string.Join(",", a.shape)}) strides ({string.Join(",", strides)}) {Convert.ToHexString(a.tobytes())}";
        }

        // ---------------------------------------------------------------------
        // Operands that no leaf names
        // ---------------------------------------------------------------------

        /// <summary>
        ///     An operand that the expression does not read changes nothing: not one that would stretch the shape, not one that
        ///     does not broadcast, not a dtype that would win the promotion, text, a number, an empty array or a column-major
        ///     one, wherever it stands in the list.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when a result differs from the one of the
        ///     expression over its own arrays.</exception>
        [NDScoped]
        [TestMethod]
        public void AnUnreadOperand_TakesNoPart()
        {
            NDArray a = np.array(new double[] { 1, 2, 3 }), b = np.array(new double[] { 4, 1, 2 });
            var unread = new (string What, NDArray Array)[]
            {
                ("a wider one", np.ones(new Shape(2, 3))), ("one that does not fit", np.ones(new Shape(5))), ("complex", np.ones(new Shape(3), np.complex128)), ("text", np.array(new[] { "x", "yy" })),
                ("a number", NDArray.Scalar(3UL)), ("an empty one", np.ones(new Shape(0, 7))), ("column-major", np.asfortranarray(np.ones(new Shape(4, 3)))), ("a mask", np.ones(new Shape(3), np.bool_)),
            };
            using var scope = new AssertionScope();
            foreach (var (what, of) in Expressions)
            {
                string expected = Exactly(np.evaluate(of(a, b)));
                foreach (var (kind, other) in unread)
                    foreach (var (place, operands, tree) in new[]
                             {
                                 ("first", new[] { other, a, b }, of(NDExpr.Input(1), NDExpr.Input(2))), ("between", new[] { a, other, b }, of(NDExpr.Input(0), NDExpr.Input(2))),
                                 ("last", new[] { a, b, other }, of(NDExpr.Input(0), NDExpr.Input(1))),
                             })
                    {
                        Exactly(np.evaluate(tree, operands)).Should().Be(expected, "{0} does not read {1} ({2})", what, kind, place);
                        Exactly(np.evaluate(tree, operands)).Should().Be(expected, "nor on the tree's second call ({0}, {1}, {2})", what, kind, place);
                        Exactly(tree.Compile(operands.Select(o => o.typecode).ToArray()).Evaluate(operands)).Should().Be(expected, "nor by a handle ({0}, {1}, {2})", what, kind, place);
                    }
            }

            NDArray target = np.zeros(new Shape(3)), wide = np.ones(new Shape(2, 3));
            np.evaluate(NDExpr.Input(1) * 2, new[] { wide, a }, @out: target, where: np.array(new[] { true, false, true }));
            target.ToArray<double>().Should().Equal(new double[] { 2, 0, 6 }, "out= and where= join the operands that are read");
        }

        /// <summary>
        ///     Random expressions over arrays of any layout, their operands listed in random order among others that are not read:
        ///     the result has the dtype, the shape, the strides and the bits it has over the same arrays embedded.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when a result differs.</exception>
        [NDScoped]
        [TestMethod]
        public void TheOrderOfTheList_DoesNotMatter()
        {
            var random = new System.Random(10);
            NDArray Operand(int columns)
            {
                var dtype = new[] { np.float64, np.float32, np.int32, np.uint8 }[random.Next(4)];
                NDArray x = (np.arange(12 * columns) % 23 + 1).astype(dtype);
                return random.Next(6) switch
                {
                    0 => x["0:12"].reshape(4, 3).T["::-1"]["0:3"], 1 => np.asfortranarray(x["0:12"].reshape(3, 4)), 2 => x["::" + columns].reshape(3, 4), 3 => x["0:4"], 4 => np.broadcast_to(x["0:4"], new Shape(3, 4)),
                    _ => x["0:12"].reshape(3, 4),
                };
            }

            NDExpr Tree(int size, Func<NDExpr> leaf)
            {
                if (size == 0)
                    return leaf();
                int left = random.Next(size);
                NDExpr x = Tree(left, leaf), y = Tree(size - 1 - left, leaf);
                return random.Next(8) switch
                {
                    0 => x + y, 1 => x * y, 2 => x - y * 2, 3 => NDExpr.Where(x > y, x, y), 4 => NDExpr.FMax(x, y), 5 => NDExpr.Clip(x, 2, null) + y, 6 => NDExpr.Sqrt(x) + y, _ => NDExpr.Maximum(x, y) + 1,
                };
            }

            using var scope = new AssertionScope();
            for (int i = 0; i < 300; i++)
            {
                var arrays = Enumerable.Range(0, 1 + random.Next(4)).Select(_ => Operand(1 + random.Next(3))).ToArray();
                // where each array stands in a list with up to three others
                var list = arrays.Concat(Enumerable.Range(0, random.Next(4)).Select(k => np.ones(new Shape(k + 5), np.complex128))).ToArray();
                var order = Enumerable.Range(0, list.Length).OrderBy(_ => random.Next()).ToArray();
                var operands = order.Select(k => list[k]).ToArray();

                // one random tree, written twice
                int seed = random.Next(), size = random.Next(1, 7), reduce = random.Next(4);
                NDExpr Written(Func<int, NDExpr> leaf)
                {
                    random = new System.Random(seed);
                    var tree = Tree(size, () => leaf(random.Next(arrays.Length)));
                    return reduce == 0 ? NDExpr.Sum(tree) : reduce == 1 ? NDExpr.Max(tree, 0) : tree;
                }

                var embedded = Written(k => arrays[k]);
                var positional = Written(k => NDExpr.Input(Array.IndexOf(order, k)));
                Exactly(np.evaluate(positional, operands)).Should().Be(Exactly(np.evaluate(embedded)), "expression {0}", i);
                random = new System.Random(seed + 1);
            }
        }

        /// <summary>
        ///     The leaves are numbered by their first visit, so every way to name the same operands is one program: a kernel is
        ///     compiled once for all of them. One operand read twice is another program than two operands.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when two spellings have two programs, or two
        ///     different expressions one.</exception>
        /// <remarks>Alone: another test may fill the process-wide program cache, which drops the first program.</remarks>
        [NDScoped]
        [TestMethod, DoNotParallelize]
        public void EverySpelling_IsOneProgram()
        {
            NDExprProgramCache.Clear();
            NDArray a = np.array(new double[] { 1, 2, 3 }), b = np.array(new double[] { 4, 5, 6 }), c = np.ones(new Shape(7), np.int8);
            var program = ((NDExpr)a * b).GetProgram(null, out var own, out _);
            own.Should().HaveCount(2);
            foreach (var (what, tree, operands, inputs) in new (string, NDExpr, NDArray[], NDArray[])[]
                     {
                         ("in order", NDExpr.Input(0) * NDExpr.Input(1), new[] { a, b }, new[] { a, b }), ("backwards", NDExpr.Input(1) * NDExpr.Input(0), new[] { b, a }, new[] { a, b }),
                         ("with another", NDExpr.Input(2) * NDExpr.Input(0), new[] { b, c, a }, new[] { a, b }), ("the last of many", NDExpr.Input(3) * NDExpr.Input(4), new[] { c, c, c, a, b }, new[] { a, b }),
                     })
            {
                tree.GetProgram(operands, out var read, out _).Should().BeSameAs(program, "{0}: the same expression over the same dtypes", what);
                read.Zip(inputs, ReferenceEquals).Should().OnlyContain(same => same, "{0}: its inputs in the order the leaves are met", what);
                read.Should().HaveCount(2);
            }

            var list = new[] { a, b };
            (NDExpr.Input(0) * NDExpr.Input(1)).GetProgram(list, out var given, out _);
            given.Should().BeSameAs(list, "a list that is the input list is not copied");
            var square = ((NDExpr)a * a).GetProgram(null);
            square.Should().NotBeSameAs(program);
            (NDExpr.Input(3) * NDExpr.Input(3)).GetProgram(new[] { c, c, c, a }).Should().BeSameAs(square, "one operand, read twice");
            (NDExpr.Input(0) * NDExpr.Input(1)).GetProgram(new[] { a, a }).Should().BeSameAs(program, "two positions, whatever stands there");
        }

        /// <summary>
        ///     A leaf past the operand list is refused, at the first call and when a tree that has computed is given a shorter
        ///     list; a handle is refused such a leaf when it is compiled.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when a call computes or says something
        ///     else.</exception>
        [NDScoped]
        [TestMethod]
        public void APositionPastTheList_IsRefused()
        {
            NDArray a = np.array(new double[] { 1, 2, 3 }), b = np.array(new double[] { 4, 5, 6 });
            var tree = NDExpr.Input(2) - NDExpr.Input(0);
            FluentActions.Invoking(() => np.evaluate(tree, new[] { a, b })).Should().Throw<InvalidOperationException>().WithMessage("Input(2) out of range; compile provided 2 inputs.");
            np.evaluate(tree, new[] { a, a, b }).ToArray<double>().Should().Equal(new double[] { 3, 3, 3 });
            FluentActions.Invoking(() => np.evaluate(tree, new[] { a })).Should().Throw<InvalidOperationException>().WithMessage("Input(2) out of range; compile provided 1 inputs.");
            np.evaluate(tree, new[] { b, a, a, b }).ToArray<double>().Should().Equal(new double[] { -3, -3, -3 }, "a longer list is another choice");
            FluentActions.Invoking(() => tree.Compile(NPTypeCode.Double, NPTypeCode.Double)).Should().Throw<InvalidOperationException>().WithMessage("Input(2) out of range; compile provided 2 inputs.");
            FluentActions.Invoking(() => NDExpr.Input(-1)).Should().Throw<ArgumentOutOfRangeException>();
        }

        /// <summary>
        ///     A handle keeps the signature it was compiled for, unread operands included: it says so, and refuses another dtype
        ///     anywhere in the list. A disposed operand is refused by its place in the caller's list, read or not.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when the handle forgets an operand or a
        ///     refusal counts differently.</exception>
        [NDScoped]
        [TestMethod]
        public void AHandle_KeepsItsWholeSignature()
        {
            NDArray a = np.array(new double[] { 1, 2, 3 }), n = np.array(new[] { 7, 8 }), b = np.array(new float[] { 4, 5, 6 });
            var handle = (NDExpr.Input(2) - NDExpr.Input(0)).Compile(NPTypeCode.Double, NPTypeCode.Int32, NPTypeCode.Single);
            handle.OperandCount.Should().Be(3);
            handle.InputTypes.Should().Equal(NPTypeCode.Double, NPTypeCode.Int32, NPTypeCode.Single);
            handle.IsPositional.Should().BeTrue();
            handle.ResultType.Should().Be(NPTypeCode.Double);
            handle.Evaluate(new[] { a, n, b }).ToArray<double>().Should().Equal(new double[] { 3, 3, 3 });
            FluentActions.Invoking(() => handle.Evaluate(new[] { a, a, b })).Should().Throw<TypeError>()
                .WithMessage("compiled expression expects operand dtypes (float64, int32, float32) but was called with (float64, float64, float32)*");
            FluentActions.Invoking(() => handle.Evaluate(new[] { a, n })).Should().Throw<TypeError>();

            var gone = b["0:3"];
            gone.Dispose();
            var operands = new[] { a, n, gone };
            FluentActions.Invoking(() => handle.Evaluate(operands)).Should().Throw<ObjectDisposedException>().WithMessage("*operand 2 (counted from 0*");
            FluentActions.Invoking(() => np.evaluate(NDExpr.Input(2) - NDExpr.Input(0), operands)).Should().Throw<ObjectDisposedException>().WithMessage("*operand 2 (counted from 0*");
            FluentActions.Invoking(() => np.evaluate(NDExpr.Input(1) - NDExpr.Input(0), operands)).Should().Throw<ObjectDisposedException>("an operand of the call, read or not");
        }

        // ---------------------------------------------------------------------
        // C# strings
        // ---------------------------------------------------------------------

        /// <summary>
        ///     A C# string stands in a positional tree as in one with arrays of its own: on either side of a comparison, several
        ///     of them, among numbers, as an argument of a string function, and in a handle, whose signature does not count it.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when a value differs from NumPy's.</exception>
        /// <remarks>NumPy 2.5.4 over names = ['paris', 'rome', 'oslo'] and x = [1, 2, 3].</remarks>
        [NDScoped]
        [TestMethod]
        public void Strings_StandInPositionalTrees()
        {
            NDArray names = np.array(new[] { "paris", "rome", "oslo" }), x = np.array(new double[] { 1, 2, 3 });
            NDExpr n = NDExpr.Input(0), v = NDExpr.Input(1);
            var operands = new[] { names, x };
            using var scope = new AssertionScope();
            foreach (var (what, tree, expected) in new (string, NDExpr, double[])[]
                     {
                         ("n == 'paris'", NDExpr.Equal(n, "paris"), new double[] { 1, 0, 0 }), ("n < 'p'", NDExpr.Less(n, "p"), new double[] { 0, 0, 1 }), ("'p' < n", NDExpr.Less("p", n), new double[] { 1, 1, 0 }),
                         ("(n == 'rome') | (n == 'oslo')", NDExpr.Equal(n, "rome") | NDExpr.Equal(n, "oslo"), new double[] { 0, 1, 1 }),
                         ("np.where(n == 'rome', x, 0)", NDExpr.Where(NDExpr.Equal(n, "rome"), v, 0), new double[] { 0, 2, 0 }), ("np.strings.find(n, 'o')", NDExpr.Find(n, "o"), new double[] { -1, 1, 0 }),
                         ("np.sum(x, where=n != 'rome')", NDExpr.Sum(v, where: NDExpr.NotEqual(n, "rome")), new double[] { 4 }), ("np.strings.str_len(n) * x", NDExpr.StrLen(n) * v, new double[] { 5, 8, 12 }),
                     })
            {
                np.evaluate(tree, operands).astype(np.float64).ToArray<double>().Should().Equal(expected, "NumPy's {0}", what);
                np.evaluate(tree, operands).astype(np.float64).ToArray<double>().Should().Equal(expected, "{0} on the tree's second call", what);
                var handle = tree.Compile(NPTypeCode.String, NPTypeCode.Double);
                handle.OperandCount.Should().Be(2, "{0}: the string is the tree's, not the caller's", what);
                handle.InputTypes.Should().Equal(NPTypeCode.String, NPTypeCode.Double);
                handle.Evaluate(operands).astype(np.float64).ToArray<double>().Should().Equal(expected, "{0} by a handle", what);
            }

            // an array of the tree's own still has no place beside an operand list, a 0-d text array included
            foreach (var own in new[] { x, np.array("rome"), NDArray.Scalar(2.0) })
                FluentActions.Invoking(() => np.evaluate(NDExpr.Equal(n, NDExpr.Arr(own)), operands)).Should().Throw<ArgumentException>()
                    .WithMessage("*mixes embedded array leaves with a positional operand list*");
        }

        /// <summary>
        ///     A string is an input, not part of the program: a tree that is built anew with another string in every call, or
        ///     given other operands, finds the one program.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when a call builds a program.</exception>
        /// <remarks>Alone: it counts the lookups in the process-wide program cache.</remarks>
        [NDScoped]
        [TestMethod, DoNotParallelize]
        public void AnotherString_IsTheSameProgram()
        {
            NDArray names = np.array(new[] { "paris", "rome", "oslo" }), x = np.array(new double[] { 1, 2, 3 });
            NDArray Chosen(string city) => np.evaluate(NDExpr.Where(NDExpr.Equal(NDExpr.Input(1), city), NDExpr.Input(0), 0.0), new[] { x, names });
            Chosen("paris").ToArray<double>().Should().Equal(new double[] { 1, 0, 0 });
            Chosen("paris").Dispose();   // the remainder over the comparison's result has a program too
            long misses = NDExprProgramCache.Misses;
            foreach (var (city, expected) in new[] { ("rome", new double[] { 0, 2, 0 }), ("oslo", new double[] { 0, 0, 3 }), ("a city with a longer name", new double[3]), ("", new double[3]) })
                Chosen(city).ToArray<double>().Should().Equal(expected, "x where the name is '{0}'", city);
            NDExprProgramCache.Misses.Should().Be(misses, "the text is an input");
        }

        // ---------------------------------------------------------------------
        // Literals alone
        // ---------------------------------------------------------------------

        /// <summary>
        ///     An expression that reads no array is NumPy's function of Python numbers: a 0-d array of the dtype NumPy gives it,
        ///     also when an operand list is there that no leaf names, in a handle, and into <c>out=</c>. It was refused, and with
        ///     an operand list it took that list's shape.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when a dtype, a shape or a value
        ///     differs.</exception>
        /// <remarks>Dtypes and values are NumPy 2.5.4's.</remarks>
        [NDScoped]
        [TestMethod]
        public void LiteralsAlone_AreNumPysNumbers()
        {
            NDExpr two = 2, three = 3, half = 0.5;
            NDArray unread = np.ones(new Shape(2, 3), np.complex128);
            using var scope = new AssertionScope();
            foreach (var (what, tree, dtype, value) in new (string, NDExpr, NPTypeCode, Complex)[]
                     {
                         ("2", two, NPTypeCode.Int64, 2), ("0.5", half, NPTypeCode.Double, 0.5), ("np.add(2, 3)", two + three, NPTypeCode.Int64, 5), ("np.true_divide(7, 2)", NDExpr.Divide(7, 2), NPTypeCode.Double, 3.5),
                         ("np.floor_divide(7, 2)", NDExpr.FloorDivide(7, 2), NPTypeCode.Int64, 3), ("np.power(2, 10)", NDExpr.Power(2, 10), NPTypeCode.Int64, 1024), ("np.sqrt(2)", NDExpr.Sqrt(2), NPTypeCode.Double, 1.4142135623730951),
                         ("np.add(True, True)", NDExpr.Add(true, true), NPTypeCode.Boolean, 1), ("np.where(3 > 2, 1.5, 0)", NDExpr.Where(three > two, 1.5, 0), NPTypeCode.Double, 1.5), ("np.maximum(3, 4.5)", NDExpr.Maximum(3, 4.5), NPTypeCode.Double, 4.5),
                         ("np.multiply(1j, 2)", NDExpr.Multiply(new Complex(0, 1), 2), NPTypeCode.Complex, new Complex(0, 2)), ("np.clip(7, 0, 5)", NDExpr.Clip(7, 0, 5), NPTypeCode.Int64, 5), ("np.fmax(2.5, 1)", NDExpr.FMax(2.5, 1), NPTypeCode.Double, 2.5),
                         ("np.sum(3)", NDExpr.Sum(three), NPTypeCode.Int64, 3), ("np.mean(3)", NDExpr.Mean(three), NPTypeCode.Double, 3), ("np.sum(np.multiply(2, 3))", NDExpr.Sum(two * three), NPTypeCode.Int64, 6), ("np.max(2.5)", NDExpr.Max(NDExpr.Const(2.5)), NPTypeCode.Double, 2.5),
                     })
                foreach (var (route, result) in new (string, NDArray)[]
                         {
                             ("tree", np.evaluate(tree)), ("second call", np.evaluate(tree)), ("operand list", np.evaluate(tree, new[] { unread })), ("handle", tree.Compile().Evaluate()),
                             ("positional handle", tree.Compile(NPTypeCode.Complex).Evaluate(new[] { unread })),
                         })
                {
                    result.ndim.Should().Be(0, "{0} is a number ({1})", what, route);
                    result.typecode.Should().Be(dtype, "NumPy's dtype of {0} ({1})", what, route);
                    result.astype(np.complex128).GetComplex().Should().Be(value, "{0} ({1})", what, route);
                }

            NDArray filled = np.ones(new Shape(3)), some = np.zeros(new Shape(3));
            np.evaluate(two + three, @out: filled).ToArray<double>().Should().Equal(new double[] { 5, 5, 5 }, "np.add(2, 3, out=o) fills o");
            np.evaluate(two + three, @out: some, where: np.array(new[] { true, false, true })).ToArray<double>().Should().Equal(new double[] { 5, 0, 5 }, "np.add(2, 3, out=o, where=m)");
            np.evaluate(two + three, dtype: np.float32).typecode.Should().Be(NPTypeCode.Single, "np.add(2, 3).astype('f4')");
            np.evaluate(NDExpr.Cast(two + three, np.dtype("U5"))).ToString().Should().Contain("5", "the text of the number");
            (two + three).Compile().OperandCount.Should().Be(0);
            (two + three).Compile().InputTypes.Should().BeEmpty();

            FluentActions.Invoking(() => np.evaluate(NDExpr.Input(0) + 2)).Should().Throw<ArgumentException>("the position has no list").WithMessage("expression references no arrays*");
            FluentActions.Invoking(() => (NDExpr.Input(0) + 2).Compile()).Should().Throw<InvalidOperationException>("a handle over positions needs their dtypes");
        }
    }
}
