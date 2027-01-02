using System;
using System.Collections.Generic;
using System.Linq;
using AwesomeAssertions.Execution;
using NumSharp.Backends;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Kernels;

namespace NumSharp.Tests.Backends.Iterators
{
    /// <summary>
    ///     A reduction inside an expression, <c>(x - mean(x)) / std(x)</c>: a statement of its own
    ///     (<see cref="NDExprStatementPlan"/>), whose value is an operand of the loop that reads it.
    /// </summary>
    /// <remarks>
    ///     Here every formula is compared with the same statements written with np.*, which have parity tests of their own; block S2 of
    ///     the oracle's <c>evaluate_statements.jsonl</c> compares these formulas, and random expressions, with NumPy.
    /// </remarks>
    [TestClass]
    public class NDEvaluateInnerReductionTests
    {
        /// <summary>The formulas: a name, the expression over x, and the np.* statements it stands for.</summary>
        private static readonly (string Name, Func<NDExpr, NDExpr> Expression, Func<NDArray, NDArray> Statements)[] Formulas =
        {
            ("standardize", x => (x - NDExpr.Mean(x)) / NDExpr.Std(x), x => np.divide(np.subtract(x, np.mean(x)), np.std(x))),
            ("normalize", x => x / NDExpr.Sum(x), x => np.divide(x, np.sum(x))),
            ("norm", x => NDExpr.Sqrt(NDExpr.Sum(NDExpr.Square(x))), x => np.sqrt(np.sum(np.square(x)))),
            ("above the mean", x => NDExpr.Where(x > NDExpr.Mean(x), x, 0), x => np.where(np.greater(x, np.mean(x)), x, 0)),
            ("center the rows", x => x - NDExpr.Mean(x, 1, keepdims: true), x => np.subtract(x, np.mean(x, 1, keepdims: true))),
            ("center the columns", x => x - NDExpr.Mean(x, 0), x => np.subtract(x, np.mean(x, 0))),
            ("scale", x => (x - NDExpr.Min(x, 0)) / NDExpr.Ptp(x, 0), x => np.divide(np.subtract(x, np.min(x, 0)), np.ptp(x, 0))),
            ("softmax", x => { var e = NDExpr.Exp(x - NDExpr.Max(x, 1, keepdims: true)); return e / NDExpr.Sum(e, 1, keepdims: true); },
                x => { var e = np.exp(np.subtract(x, np.max(x, 1, keepdims: true))); return np.divide(e, np.sum(e, 1, keepdims: true)); }),
            ("layer norm", x => { var mu = NDExpr.Mean(x, -1, keepdims: true); return (x - mu) / NDExpr.Sqrt(NDExpr.Var(x, -1, keepdims: true) + 1e-5); },
                x => np.divide(np.subtract(x, np.mean(x, -1, keepdims: true)), np.sqrt(np.add(np.var(x, -1, keepdims: true), 1e-5)))),
            ("the largest row", x => NDExpr.Max(NDExpr.Sum(x * x, 1)), x => np.max(np.sum(np.multiply(x, x), 1))),
            ("total variation", x => NDExpr.Sum(NDExpr.Abs(x - NDExpr.Mean(x, 0)), 1), x => np.sum(np.abs(np.subtract(x, np.mean(x, 0))), 1)),
            ("a mask that reduces", x => NDExpr.Sum(x, 0, where: x > NDExpr.Mean(x)), x => np.sum(x, 0, where: np.greater(x, np.mean(x)))),
            ("a mean given", x => NDExpr.Var(x, 1, mean: NDExpr.Mean(x, 1, keepdims: true)), x => np.var(x, 1, mean: np.mean(x, 1, keepdims: true))),
            ("counts", x => NDExpr.CountNonzero(x > 2, 0) / NDExpr.CountNonzero(x), x => np.divide(np.count_nonzero(np.greater(x, 2), 0), np.count_nonzero(x))),
            ("where the maximum is", x => NDExpr.Equal(x, NDExpr.Max(x, 1, keepdims: true)), x => np.equal(x, np.max(x, 1, keepdims: true))),
            ("an average", x => x - NDExpr.Average(x, 1, NDExpr.Abs(x) + 1, keepdims: true), x => np.subtract(x, np.average(x, 1, np.add(np.abs(x), 1), keepdims: true))),
            ("a number for its operand", x => x + NDExpr.Sum(3), x => np.add(x, np.sum(3))),
        };

        /// <summary>A matrix of numbers of both signs, its rows of different sizes.</summary>
        /// <param name="type">The dtype.</param>
        /// <returns>A row-major (5, 7) array.</returns>
        private static NDArray Matrix(NPTypeCode type) => (np.arange(35) * 37 % 11 - (type is NPTypeCode.Boolean ? 0 : type.IsUnsigned() ? 0 : 4)).reshape(5, 7).astype(type);

        /// <summary>Runs a statement and says what came of it: dtype, shape, strides and bytes, or the error.</summary>
        /// <param name="statement">The statement.</param>
        /// <returns>The text.</returns>
        private static string Outcome(Func<NDArray> statement)
        {
            NDArray r;
            try
            {
                r = statement();
            }
            catch (Exception e)
            {
                return $"{(e is TypeError ? nameof(TypeError) : e.GetType().Name)}: {e.Message}";
            }

            using var dense = r.copy('C');
            return $"{r.dtype} ({string.Join(",", r.shape)}) [{string.Join(",", r.shape.Select((d, i) => d == 1 ? 0 : r.strides[i]))}] {Convert.ToHexString(dense.tobytes())}";
        }

        /// <summary>Every formula over every dtype in six layouts: the statements' dtype, shape, memory order and bytes, or their
        ///     refusal.</summary>
        [NDScoped]
        [TestMethod]
        public void Formulas_AreTheirStatements()
        {
            int compared = 0;
            using var scope = new AssertionScope();
            foreach (var type in new[]
                     {
                         NPTypeCode.Boolean, NPTypeCode.SByte, NPTypeCode.Byte, NPTypeCode.Int16, NPTypeCode.UInt16, NPTypeCode.Int32, NPTypeCode.UInt32, NPTypeCode.Int64, NPTypeCode.UInt64, NPTypeCode.Char, NPTypeCode.Half,
                         NPTypeCode.Single, NPTypeCode.Double, NPTypeCode.Decimal, NPTypeCode.Complex,
                     })
            {
                var c = Matrix(type);
                foreach (var (layout, x) in new[] { ("C", c), ("F", c.copy('F')), ("reversed", c["::-1, ::-1"]), ("every other", c[":, ::2"]), ("transposed", c.T), ("repeated", np.broadcast_to(c["0"], new Shape(5, 7))) })
                    foreach (var (name, expression, statements) in Formulas)
                    {
                        Outcome(() => np.evaluate(expression(x))).Should().Be(Outcome(() => statements(x)), "of {0} over {1}, {2}", name, type, layout);
                        compared++;
                    }
            }

            compared.Should().Be(15 * 6 * Formulas.Length);
        }

        /// <summary>
        ///     What the engine runs for a formula: a statement per reduction and one kernel for what is left, however often a reduction
        ///     is written. A mean that a where reads in both branches is one mean.
        /// </summary>
        [TestMethod]
        public void AReduction_IsOneStatement()
        {
            var x = NDExpr.Input(0);
            var types = new[] { NPTypeCode.Double };
            using var scope = new AssertionScope();
            foreach (var (what, expression, statements) in new (string, NDExpr, int)[]
                     {
                         ("standardize", (x - NDExpr.Mean(x)) / NDExpr.Std(x), 2), ("a mean written twice", (x - NDExpr.Mean(x)) * (x + NDExpr.Mean(x)), 1),
                         ("in both branches", NDExpr.Where(x > 0, x - NDExpr.Mean(x), x + NDExpr.Mean(x)), 1), ("of two axes", NDExpr.Mean(x, 0) + NDExpr.Mean(x, 1), 2),
                         ("with and without keepdims", NDExpr.Mean(x, 0) + NDExpr.Mean(x, 0, keepdims: true), 2), ("with another dtype", NDExpr.Sum(x) + NDExpr.Sum(x, dtype: np.float32), 2),
                         ("a count and a sum of tests", NDExpr.CountNonzero(x) + NDExpr.Sum(NDExpr.NotEqual(x, 0)), 2), ("two counts", NDExpr.CountNonzero(x) + NDExpr.CountNonzero(x), 1), ("any, twice", NDExpr.Any(x) & NDExpr.Any(x), 1),
                         ("np.nansum and its statements", NDExpr.NanSum(x) + NDExpr.Sum(NDExpr.Where(NDExpr.IsNaN(x), 0, x)), 2), ("of a reduction", x - NDExpr.Max(NDExpr.Sum(x, 0)), 2),
                         ("an argument", NDExpr.Sum(x, 0, where: x > NDExpr.Mean(x)) + 1, 2), ("averages", NDExpr.Average(x, 0, x) - NDExpr.Average(x, 0, x), 1), ("an average and a mean", NDExpr.Average(x, 0) - NDExpr.Mean(x, 0), 2),
                         ("under a reduction, which streams", NDExpr.Sum(NDExpr.Abs(x - NDExpr.Mean(x))), 1), ("an argument of the root", NDExpr.Var(x, 1, mean: NDExpr.Mean(x, 1, keepdims: true)), 1),
                     })
                NDExprProgram.Build(expression, types).StatementPlan.Statements.Length.Should().Be(statements, "of {0}", what);

            NDExprProgram.Build(NDExpr.Sum(x * x), types).StatementPlan.Should().BeNull("a reduction at the root is the evaluation itself");
        }

        /// <summary>
        ///     A value that a reduction and the rest both read is evaluated first where computing it again would cost more than an array of
        ///     it: an exponential over a thousand elements, not over ten, and never a sum of two arrays. It is the call that decides,
        ///     and the answers are the same.
        /// </summary>
        [NDScoped]
        [TestMethod]
        public void SharedValues_AreEvaluatedFirstWhereItPays()
        {
            var x = NDExpr.Input(0);
            var e = NDExpr.Exp(x - NDExpr.Max(x, 1, keepdims: true));
            var cheap = x * x + 1;
            var program = NDExprProgram.Build(e / NDExpr.Sum(e, 1, keepdims: true), new[] { NPTypeCode.Double });
            int Statements(NDExprProgram p, long rows, long columns) => p.StatementPlanFor(new[] { np.zeros(new Shape(rows, columns)) }).Statements.Length;

            using var scope = new AssertionScope();
            Statements(program, 2, 5).Should().Be(2, "the maximum and the sum");
            Statements(program, 50, 20).Should().Be(3, "and the exponentials");
            Statements(program, 0, 20).Should().Be(2);
            Statements(program, 50, 20).Should().Be(3);
            program.StatementPlanFor(new[] { np.zeros(new Shape(50, 20)) }).Should().BeSameAs(program.StatementPlanFor(new[] { np.zeros(new Shape(20, 50)) }), "one plan for every call that asks for it");
            Statements(NDExprProgram.Build(cheap / NDExpr.Sum(cheap), new[] { NPTypeCode.Double }), 1000, 1000).Should().Be(1, "two instructions are cheaper than an array");
            // np.std computes its operand into an array in any case.
            Statements(NDExprProgram.Build((cheap - NDExpr.Mean(cheap)) / NDExpr.Std(cheap), new[] { NPTypeCode.Double }), 1000, 1000).Should().Be(3);
            // The mean of each reads it once, and nothing else does.
            var apart = NDExprProgram.Build(NDExpr.Mean(NDExpr.Exp(x), 0) + NDExpr.Mean(NDExpr.Log(x), 0), new[] { NPTypeCode.Double });
            Statements(apart, 1000, 1000).Should().Be(2);
            // What is dear is the mean's operand; the difference that two loops compute reads the mean.
            var difference = x - NDExpr.Mean(NDExpr.Exp(x));
            Statements(NDExprProgram.Build(difference / NDExpr.Sum(difference), new[] { NPTypeCode.Double }), 1000, 1000).Should().Be(2);
            // A number that two statements read is a number to each of them.
            var half = NDExpr.Sqrt(0.25f);
            Statements(NDExprProgram.Build(x * half / NDExpr.Sum(x * half), new[] { NPTypeCode.Double }), 1000, 1000).Should().Be(1);

            foreach (long limit in new[] { NDExprRepeats.WorthAnEvaluation, 0, long.MaxValue })
                foreach (var type in new[] { NPTypeCode.Single, NPTypeCode.Double, NPTypeCode.Half, NPTypeCode.Complex })
                {
                    var data = Matrix(type);
                    var expected = Outcome(() => { var t = np.exp(np.subtract(data, np.max(data, 1, keepdims: true))); return np.divide(t, np.sum(t, 1, keepdims: true)); });
                    long before = NDExprRepeats.WorthAnEvaluation;
                    NDExprRepeats.WorthAnEvaluation = limit;
                    try
                    {
                        Statements(apart, 7, 5).Should().Be(2, "whatever the limit is, a value that one loop reads stays in it");
                        if (limit == 0)
                            Statements(program, 5, 7).Should().Be(3, "the difference below the exponential too");
                        Outcome(() => np.evaluate(NDExpr.Exp((NDExpr)data - NDExpr.Max(data, 1, keepdims: true)) / NDExpr.Sum(NDExpr.Exp((NDExpr)data - NDExpr.Max(data, 1, keepdims: true)), 1, keepdims: true)))
                            .Should().Be(expected, "of {0}, limit {1}", type, limit);
                    }
                    finally
                    {
                        NDExprRepeats.WorthAnEvaluation = before;
                    }
                }
        }

        /// <summary>
        ///     An operand that calls a delegate is computed once, for the reduction and for the rest: <c>v = f(x); v - mean(v)</c>. A
        ///     reduced value that a delegate gets is one number, for which it is called once.
        /// </summary>
        [TestMethod]
        public void Delegates_AreCalledAsInTheStatements()
        {
            using var x = np.arange(12.0).reshape(3, 4);
            int calls = 0;
            double Next(double v) => v * 10 + ++calls;
            var value = NDExpr.Call<double, double>(Next, x);
            using var centered = np.evaluate(value - NDExpr.Mean(value));
            calls.Should().Be(12);
            using var once = x * 10 + np.arange(1.0, 13.0).reshape(3, 4);
            centered.ToArray<double>().Should().Equal((once - np.mean(once)).ToArray<double>());

            calls = 0;
            using var shifted = np.evaluate((NDExpr)x + NDExpr.Call<double, double>(Next, NDExpr.Sum(x)));
            calls.Should().Be(1, "f(np.sum(x)) is one call");
            shifted.ToArray<double>().Should().Equal(x.ToArray<double>().Select(v => v + 661));

            calls = 0;
            using var inside = np.evaluate(NDExpr.Sum((NDExpr)x * NDExpr.Call<double, double>(Next, NDExpr.Max(x))) + 1);
            calls.Should().Be(1);
            inside.GetDouble().Should().Be(66 * 111 + 1);
        }

        /// <summary>
        ///     A statement that is refused is the one NumPy comes to first: operands that do not fit before a reduction over an axis
        ///     that is not there, and the reduction when it stands before them.
        /// </summary>
        /// <remarks>Texts printed by NumPy 2.5.4.</remarks>
        [NDScoped]
        [TestMethod]
        public void TheFirstRefusal_IsNumPys()
        {
            NDExpr a = np.arange(3.0), b = np.arange(4.0), c = np.arange(6.0).reshape(2, 3), none = np.zeros(new Shape(0, 3));
            using var scope = new AssertionScope();
            foreach (var (expression, type, text) in new (NDExpr, Type, string)[]
                     {
                         ((a + b) * NDExpr.Mean(c, 5), typeof(IncorrectShapeException), "operands could not be broadcast together with shapes (3,) (4,) "),
                         (NDExpr.Mean(c, 5) * (a + b), typeof(AxisError), "axis 5 is out of bounds for array of dimension 2"),
                         (c - NDExpr.Mean(c, 1), typeof(IncorrectShapeException), "operands could not be broadcast together with shapes (2,3) (2,) "),
                         (c - NDExpr.Mean(c, 1) + NDExpr.Mean(c, 7), typeof(IncorrectShapeException), "operands could not be broadcast together with shapes (2,3) (2,) "),
                         (c * 2 - NDExpr.Max(none), typeof(ValueError), "zero-size array to reduction operation maximum which has no identity"),
                         ((a - b) - NDExpr.Max(none), typeof(IncorrectShapeException), "operands could not be broadcast together with shapes (3,) (4,) "),
                         (NDExpr.Sum(a + b) + NDExpr.Mean(c, 5), typeof(IncorrectShapeException), "operands could not be broadcast together with shapes (3,) (4,) "),
                         (NDExpr.Sum(c, 0) + NDExpr.Sum(c, 1), typeof(IncorrectShapeException), "operands could not be broadcast together with shapes (3,) (2,) "),
                         (c + NDExpr.Average(c, 0, np.zeros(2)) + b, typeof(ZeroDivisionError), "Weights sum to zero, can't be normalized"),
                         (c + b + NDExpr.Average(c, 0, np.zeros(2)), typeof(IncorrectShapeException), "operands could not be broadcast together with shapes (2,3) (4,) "),
                         // a mask larger than what it masks comes before the np.where that reads the mean, and one that fits does not
                         (NDExpr.Where(c > 0, b, NDExpr.Mean(np.arange(3.0).reshape(1, 3), keepdims: true, where: c > 0)), typeof(IncorrectShapeException),
                             "operands could not be broadcast together with remapped shapes [original->remapped]: (2,3)  and requested shape (1,3)"),
                         (NDExpr.Where(c > 0, b, NDExpr.Mean(c, keepdims: true, where: c > 0)), typeof(IncorrectShapeException), "operands could not be broadcast together with shapes (2,3) (4,) (1,1) "),
                         // np.average without weights is a mean with refusals of its own
                         (c + NDExpr.Average(c, 5), typeof(AxisError), "axis: axis 5 is out of bounds for array of dimension 2"), (NDExpr.Average(c, 5), typeof(AxisError), "axis: axis 5 is out of bounds for array of dimension 2"),
                         (NDExpr.Average(none, 1) + 1, typeof(ZeroDivisionError), "division by zero"),
                     })
            {
                var act = () => np.evaluate(expression);
                act.Should().Throw<Exception>("of {0}", expression).Where(e => e.GetType() == type && e.Message.StartsWith(text), "{0}: {1}", type.Name, text);
            }

            np.evaluate(c - NDExpr.Sum(none, 0)).shape.Should().Equal(new long[] { 2, 3 }, "an empty sum is a row of zeros");
            np.evaluate(NDExpr.Mean(none, 1) + 1).size.Should().Be(0, "a mean of nothing for nobody is no error, unlike the average");
        }

        /// <summary>The keywords of the evaluation are the last statement's: <c>out=</c> may be an operand of a reduction, a mask leaves
        ///     elements alone, and <c>order='A'</c> asks what the last statement reads.</summary>
        [NDScoped]
        [TestMethod]
        public void Keywords_AreTheLastStatements()
        {
            var x = np.arange(12.0).reshape(3, 4);
            var expected = np.subtract(x, np.mean(x)).ToArray<double>();
            var into = x.copy('C');
            np.evaluate((NDExpr)into - NDExpr.Mean(into), @out: into).Should().BeSameAs(into);
            into.ToArray<double>().Should().Equal(expected, "the mean is there before anything is written");

            var mask = np.arange(12).reshape(3, 4) % 2 == 0;
            into = np.full(new Shape(3, 4), -1.0);
            np.evaluate((NDExpr)x - NDExpr.Mean(x), @out: into, where: mask);
            into.ToArray<double>().Should().Equal(expected.Select((v, i) => i % 2 == 0 ? v : -1.0));
            np.evaluate((NDExpr)x - NDExpr.Mean(x), dtype: np.float32).typecode.Should().Be(NPTypeCode.Single);

            // np.add(f, np.sum(f, 0, keepdims=True), order='A'): a column-major array and a row that is both.
            var f = x.copy('F');
            np.evaluate((NDExpr)f + NDExpr.Sum(f, 0, keepdims: true), order: 'A').strides.Should().Equal(8, 24);
            np.evaluate((NDExpr)f + NDExpr.Sum(f, 0), order: 'A').strides.Should().Equal(new long[] { 8, 24 }, "a row of one axis is F-contiguous too");
            np.evaluate((NDExpr)x + NDExpr.Sum(x, 0), order: 'A').strides.Should().Equal(32, 8);
            np.evaluate((NDExpr)f + NDExpr.Sum(f, 0), order: 'C').strides.Should().Equal(32, 8);
            np.evaluate((NDExpr)x + NDExpr.Sum(x, 0), order: 'F').strides.Should().Equal(8, 24);

            // Operands of a statement that do not broadcast with the rest have no say in it either.
            var keys = np.array(new[] { 1.0, 5, 7, 9, 11 });
            np.evaluate(NDExpr.IsIn(f, keys) & ((NDExpr)f > 2), order: 'A').strides.Should().Equal(new long[] { 4, 1 }, "np.isin's answer is row-major");
            np.evaluate(((NDExpr)f > 2) & ((NDExpr)f < 9) & (NDExpr.Max(keys) > 2), order: 'A').strides.Should().Equal(1, 3);

            Action reduces = () => np.evaluate(NDExpr.Sum((NDExpr)x - NDExpr.Mean(x)), dtype: np.float32);
            reduces.Should().Throw<NotSupportedException>("dtype= is refused for a reduction at the root, whatever is inside");
        }

        /// <summary>By position and compiled ahead, over arrays that change: the value of a reduction is each call's own, and one program
        ///     serves all shapes.</summary>
        [NDScoped]
        [TestMethod]
        public void Handles_ReduceTheOperandsOfTheCall()
        {
            var (x, w) = (NDExpr.Input(0), NDExpr.Input(1));
            var expression = (x - NDExpr.Average(x, 0, w)) / NDExpr.Max(NDExpr.Abs(x));
            var handle = expression.Compile(np.float64, np.float64);
            handle.IsReduction.Should().BeFalse();
            for (int n = 2; n < 6; n++)
            {
                NDArray a = np.arange(3.0 * n).reshape(n, 3) - n, weights = np.arange(1.0, n + 1);
                var expected = np.divide(np.subtract(a, np.average(a, 0, weights)), np.max(np.abs(a)));
                handle.Evaluate(new[] { a, weights }).ToArray<double>().Should().Equal(expected.ToArray<double>(), "of {0} rows", n);
                np.evaluate(expression, new[] { a, weights }).ToArray<double>().Should().Equal(expected.ToArray<double>());
            }

            // The arrays a tree embeds are read when it is evaluated.
            var data = np.arange(4.0);
            var embedded = ((NDExpr)data / NDExpr.Sum(data)).Compile();
            embedded.Evaluate().ToArray<double>().Should().Equal(0, 1 / 6.0, 2 / 6.0, 3 / 6.0);
            data[0] = 4.0;
            embedded.Evaluate().ToArray<double>().Should().Equal(0.4, 0.1, 0.2, 0.3);
        }

        /// <summary>Text on either side of a reduction: a length less the mean length, the largest text looked up, numbers printed.</summary>
        [NDScoped]
        [TestMethod]
        public void Text_IsReducedInsideAsWell()
        {
            var words = np.array(new[] { "ab", "cde", "", "xyzzy" });
            var variable = words.astype(np.dtypes.StringDType());
            NDExpr w = words, length = NDExpr.StrLen(words);
            using var scope = new AssertionScope();
            np.evaluate(length - NDExpr.Mean(length)).ToArray<double>().Should().Equal(-0.5, 0.5, -2.5, 2.5);
            np.evaluate(NDExpr.Equal(variable, NDExpr.Max(variable))).ToArray<bool>().Should().Equal(false, false, false, true);
            np.evaluate(NDExpr.ArgMax(words) + 10).GetInt64().Should().Be(13);
            np.evaluate(NDExpr.Where(NDExpr.Any(w), length, -1)).ToArray<long>().Should().Equal(2, 3, 0, 5);
            np.evaluate(length * NDExpr.CountNonzero(w)).ToArray<long>().Should().Equal(6, 9, 0, 15);
            var x = np.array(new[] { 1.0, 2, 6 });
            np.array_equal(np.evaluate(NDExpr.Cast((NDExpr)x - NDExpr.Mean(x), "U4")), np.array(new[] { "-2.0", "-1.0", "3.0" })).Should().BeTrue();
            np.evaluate(NDExpr.StrLen(NDExpr.Cast((NDExpr)x - NDExpr.Sum(np.arange(5)), "U6"))).ToArray<long>().Should().Equal(4, 4, 4);
            np.evaluate(NDExpr.StrLen(NDExpr.Cast(NDExpr.IsIn(x, np.arange(5)), "U5"))).ToArray<long>().Should().Equal(4, 4, 5);

            // A number that is reduced and asked for as text goes into an output of a reduction's shape.
            var into = np.array("......").astype(np.dtype("U6"));
            np.evaluate(NDExpr.Sum((NDExpr)x * 2 - NDExpr.Max(x)), @out: into, casting: "unsafe").Should().BeSameAs(into);
            np.array_equal(into, np.array("0.0")).Should().BeTrue();
            ((Action)(() => np.evaluate(NDExpr.Sum((NDExpr)x - NDExpr.Max(x)), @out: np.array(new[] { "......", "......" }), casting: "unsafe"))).Should().Throw<ValueError>()
                .WithMessage("output parameter for reduction operation add has *");

            // np.max of fixed-width text has no loop, inside as well.
            Outcome(() => np.evaluate(NDExpr.Equal(w, NDExpr.Max(w)))).Should().Be(Outcome(() => np.max(words)));
        }

        /// <summary>
        ///     Over a matrix a reduction is the matrix's method, and its shape decides the rest: the mean of a row is subtracted from that
        ///     row, where over a plain array the means line up with the columns.
        /// </summary>
        /// <remarks>Checked by hand against NumPy 2.5.4: <c>m - np.mean(m, 1)</c> of a square matrix.</remarks>
        [NDScoped]
        [TestMethod]
        public void Matrices_AreReducedByTheirMethods()
        {
            var plain = np.arange(9.0).reshape(3, 3) * np.arange(1.0, 4.0);
            var m = np.asmatrix(plain);
            using var scope = new AssertionScope();
            foreach (var (what, expression, statements) in new (string, Func<NDExpr, NDExpr>, Func<NDArray, NDArray>)[]
                     {
                         ("m - mean(m, 1)", x => x - NDExpr.Mean(x, 1), x => np.subtract(x, np.mean(x, 1))), ("m / sum(m)", x => x / NDExpr.Sum(x), x => np.divide(x, np.sum(x))),
                         ("(m - mean(m, 0)) / std(m, 0)", x => (x - NDExpr.Mean(x, 0)) / NDExpr.Std(x, 0), x => np.divide(np.subtract(x, np.mean(x, 0)), np.std(x, 0))),
                         ("sum(m - max(m, 1), 0)", x => NDExpr.Sum(x - NDExpr.Max(x, 1), 0), x => np.sum(np.subtract(x, np.max(x, 1)), 0)),
                         ("where(m > mean(m), m, 0) - sum(where(...), 1)", x => { var t = NDExpr.Where(x > NDExpr.Mean(x), x, 0); return t - NDExpr.Sum(t, 1); },
                             x => { var t = np.where(np.greater(x, np.mean(x)), x, 0); return np.subtract(t, np.sum(t, 1)); }),
                         ("m - mean(m, keepdims=True)", x => x - NDExpr.Mean(x, keepdims: true), x => np.subtract(x, np.mean(x, keepdims: true))),
                     })
            {
                string expected = Outcome(() => statements(m));
                Outcome(() => np.evaluate(expression(m))).Should().Be(expected, "of {0}", what);
                Outcome(() => np.evaluate(expression(NDExpr.Input(0)), new NDArray[] { m })).Should().Be(expected, "of {0} by position", what);
                if (!expected.StartsWith("TypeError"))
                    np.evaluate(expression(m)).GetType().Should().Be(statements(m).GetType(), "of {0}", what);
            }

            np.evaluate((NDExpr)m - NDExpr.Mean(m, 1)).ToArray<double>().Should().NotEqual(np.evaluate((NDExpr)plain - NDExpr.Mean(plain, 1)).ToArray<double>());

            // A delegate below two readers is called once here too.
            int calls = 0;
            var value = NDExpr.Call<double, double>(v => { calls++; return v; }, m);
            np.evaluate(value - NDExpr.Mean(value, 1)).Should().BeOfType<NDMatrix>();
            calls.Should().Be(9);
            double scale = 10;
            var scaled = NDExpr.Call<double, double>(v => v * scale, (NDExpr)m - NDExpr.Mean(m, 1));
            np.evaluate(scaled).ToArray<double>().Should().Equal((np.subtract(m, np.mean(m, 1)) * 10).ToArray<double>(), "over a reduction, with what the delegate captured");
        }

        /// <summary>A long chain of statements with a reduction in the middle and one at the end: the passes find room for it.</summary>
        [NDScoped]
        [TestMethod]
        public void DeepExpressions_ReduceInside()
        {
            var x = np.arange(5.0);
            NDExpr t = x;
            for (int i = 0; i < 3000; i++)
                t = t + 1;
            t = t - NDExpr.Mean(t);
            for (int i = 0; i < 3000; i++)
                t = t + 1;
            np.evaluate(t).ToArray<double>().Should().Equal(2998, 2999, 3000, 3001, 3002);
            np.evaluate(NDExpr.Sum(t) + 1).GetDouble().Should().Be(15001);
        }

        /// <summary>One program serves a formula that is built anew for every call, and its reductions compile nothing more.</summary>
        /// <remarks>Not beside other tests: it counts the process's kernels.</remarks>
        [NDScoped]
        [TestMethod]
        [DoNotParallelize]
        public void Programs_AreShared()
        {
            NDArray Standardized(NDArray a) => np.evaluate(((NDExpr)a * 3 - NDExpr.Mean((NDExpr)a * 3, 0)) / (NDExpr.Std(a, 0) + 7));
            Standardized(np.arange(12.0).reshape(3, 4)).Dispose();
            int kernels = GeneratedDelegates.InnerLoopCount;
            for (int n = 2; n < 8; n++)
                Standardized(np.arange(4.0 * n).reshape(n, 4)).Dispose();
            GeneratedDelegates.InnerLoopCount.Should().Be(kernels);
        }

        /// <summary>A raw kernel has no arrays to reduce, and says where the expression can be evaluated.</summary>
        [TestMethod]
        public void RawKernels_RefuseAReduction()
        {
            Action compile = () => (NDExpr.Input(0) - NDExpr.Mean(NDExpr.Input(0))).Compile(new[] { NPTypeCode.Double }, NPTypeCode.Double, null);
            compile.Should().Throw<InvalidOperationException>().WithMessage("*Mean needs its operand whole*np.evaluate*");
        }
    }
}
