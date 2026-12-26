using System;
using System.Linq;
using System.Numerics;
using AwesomeAssertions.Execution;
using NumSharp.Backends.Iteration;

namespace NumSharp.Tests.Backends.Iterators
{
    /// <summary>
    ///     Where the elements of an np.evaluate result lie in memory. NumPy lays out the result of every statement by that
    ///     statement's operands, so an expression's result depends on the arrays it never makes; and a sum over it adds in the
    ///     order they would have had.
    /// </summary>
    /// <remarks>The strides are what NumPy 2.5.4 printed. Block C18 of the <c>evaluate.jsonl</c> corpus holds 420 random
    ///     expressions to NumPy's strides and sums; 23,000 were compared when the rules were written.</remarks>
    [TestClass]
    public class NDEvaluateStatementLayoutTests
    {
        /// <summary>A (3, 4) row-major array, 0 to 11.</summary>
        private readonly NDArray _c = np.arange(12.0).reshape(3, 4);

        /// <summary>The same values, column-major.</summary>
        private readonly NDArray _f = np.asfortranarray(np.arange(12.0).reshape(3, 4));

        /// <summary>Four values: a row.</summary>
        private readonly NDArray _row = np.arange(4.0);

        /// <summary>A (3, 4, 2) array whose axes lie in the order 1, 0, 2 from the inside: strides (4, 1, 12).</summary>
        private readonly NDArray _permuted = np.arange(24.0).reshape(2, 3, 4).transpose(new[] { 1, 2, 0 });

        /// <summary>A (3, 4) view that repeats the row: strides (0, 1).</summary>
        private NDArray Repeated => np.broadcast_to(_row, new Shape(3, 4));

        /// <summary>The strides of a fresh result, in elements.</summary>
        /// <param name="expression">The expression.</param>
        /// <param name="where">The call's mask, or null.</param>
        /// <returns>The strides, comma-separated.</returns>
        private static string Strides(NDExpr expression, NDArray where = null)
        {
            var r = np.evaluate(expression, where: where);
            return string.Join(",", r.strides.Select(s => s / r.dtypesize));
        }

        // ---------------------------------------------------------------------
        // The result's strides
        // ---------------------------------------------------------------------

        /// <summary>
        ///     A result lies as the last of NumPy's statements leaves it: by its operands' order, where a repeated one has no say
        ///     and row-major wins a disagreement, the array computed from a repeated one included.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for other strides.</exception>
        [NDScoped]
        [TestMethod]
        public void Result_LiesAsTheStatementsLeaveIt()
        {
            NDExpr c = _c, f = _f, row = _row, repeated = Repeated, p = _permuted;
            // three axis orders: (A + B) + D and A + (B + D) are row-major, A + B is not
            NDExpr a = np.arange(24.0).reshape(2, 3, 4).transpose(new[] { 0, 2, 1 }), b = np.asfortranarray(np.zeros(new Shape(2, 4, 3))), d = np.zeros(new Shape(2, 4, 3));
            using var scope = new AssertionScope();
            foreach (var (what, expression, strides) in new[]
                     {
                         ("F + 1", f + 1, "1,3"), ("F + C", f + c, "4,1"), ("F + row", f + row, "1,3"), ("F + R", f + repeated, "1,3"),
                         ("(R * 1) + F", repeated * 1 + f, "4,1"), ("(row * 1) + F", row * 1 + f, "1,3"), ("F + (R * 1)", f + repeated * 1, "4,1"), ("R + 0", repeated + 0, "4,1"),
                         ("(F + C) * F", (f + c) * f, "4,1"), ("(F + row) * F", (f + row) * f, "1,3"), ("sqrt(R) * F", NDExpr.Sqrt(repeated) * f, "4,1"),
                         ("np.where(F > 2, F, 0.)", NDExpr.Where(f > 2, f, 0.0), "1,3"), ("np.where(C > 2, F, F)", NDExpr.Where(c > 2, f, f), "4,1"),
                         ("np.clip(F, row, 5)", NDExpr.Clip(f, row, 5), "1,3"), ("np.round(F, 1)", NDExpr.Round(f, 1), "1,3"), ("np.fmax(F, row)", NDExpr.FMax(f, row), "1,3"),
                         ("P + 1", p + 1, "4,1,12"), ("P + P.copy('C')", p + _permuted.copy('C'), "8,2,1"), ("P * two", p * np.arange(2.0), "4,1,12"),
                         ("A + B", a + b, "12,1,4"), ("(A + B) + D", a + b + d, "12,3,1"), ("A + (B + D)", a + (b + d), "12,3,1"),
                     })
                Strides(expression).Should().Be(strides, "{0}", what);
        }

        /// <summary>
        ///     The functions with a rule of their own: np.select is row-major whatever it reads, astype puts a repeated axis
        ///     innermost, np.real and np.imag of complex numbers are views, and np.imag of real numbers is a new array.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for other strides.</exception>
        [NDScoped]
        [TestMethod]
        public void FunctionsWithARuleOfTheirOwn()
        {
            NDExpr f = _f, repeated = Repeated, p = _permuted;
            NDExpr z = np.asfortranarray(_c + new Complex(0, 1)), repeatedComplex = np.broadcast_to(_row + new Complex(0, 1), new Shape(3, 4));
            NDExpr halfOfF = _f["::2"];
            using var scope = new AssertionScope();
            foreach (var (what, expression, strides) in new[]
                     {
                         ("np.select([F > 2], [F], 0)", NDExpr.Select(new[] { f > 2 }, new[] { f }, 0), "4,1"), ("np.select([F > 2], [F], 0) + F", NDExpr.Select(new[] { f > 2 }, new[] { f }, 0) + f, "4,1"),
                         ("F.astype(f4)", NDExpr.Cast(f, np.float32), "1,3"), ("R.astype(f4)", NDExpr.Cast(repeated, np.float32), "1,3"), ("R.astype(f8)", NDExpr.Cast(repeated, np.float64), "1,3"),
                         ("R.astype(f4) + C", NDExpr.Cast(repeated, np.float32) + _c, "4,1"), ("R.astype(f4) + F", NDExpr.Cast(repeated, np.float32) + f, "1,3"),
                         ("P.astype(f4)", NDExpr.Cast(p, np.float32), "4,1,12"), ("F[::2].astype(f4)", NDExpr.Cast(halfOfF, np.float32), "1,2"),
                         ("np.real(Z) + 0", NDExpr.Real(z) + 0, "1,3"), ("np.imag(Z) + 0", NDExpr.Imag(z) + 0, "1,3"), ("np.angle(Z)", NDExpr.Angle(z), "1,3"),
                         ("np.real(RZ) + F", NDExpr.Real(repeatedComplex) + f, "1,3"), ("np.imag(RZ) + F", NDExpr.Imag(repeatedComplex) + f, "1,3"), ("np.angle(RZ)", NDExpr.Angle(repeatedComplex), "4,1"),
                         ("np.imag(F)", NDExpr.Imag(f), "1,3"), ("np.imag(P)", NDExpr.Imag(p), "8,2,1"), ("np.imag(F[::2])", NDExpr.Imag(halfOfF), "4,1"), ("np.imag(R) + F", NDExpr.Imag(repeated) + f, "4,1"),
                         ("np.real(P) + 0", NDExpr.Real(p) + 0, "4,1,12"),
                     })
                Strides(expression).Should().Be(strides, "{0}", what);
        }

        /// <summary>
        ///     <c>where=</c> is an operand of the last statement and has a say in its order: a row-major mask makes a result of
        ///     column-major operands row-major.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for other strides.</exception>
        [NDScoped]
        [TestMethod]
        public void Where_HasASay()
        {
            NDArray mask = np.ones(new Shape(3, 4), np.bool_), columnMajor = np.asfortranarray(np.ones(new Shape(3, 4), np.bool_));
            using var scope = new AssertionScope();
            // np.add(F, F, where=mask), where=mask in column-major order, and np.add(C, C, where=...)
            Strides((NDExpr)_f + _f, mask).Should().Be("4,1");
            Strides((NDExpr)_f + _f, columnMajor).Should().Be("1,3");
            Strides((NDExpr)_c + _c, columnMajor).Should().Be("4,1");
            Strides((NDExpr)_f + _f, np.array(new[] { true, false, true, true })).Should().Be("1,3", "a row of flags has no say");
            // An array itself, and a number, which has none.
            Strides(_f, mask).Should().Be("4,1");
            Strides(_f, columnMajor).Should().Be("1,3");
            var number = np.evaluate(NDExpr.Const(2) + NDExpr.Const(3), new[] { _f }, where: columnMajor);
            string.Join(",", number.strides.Select(s => s / number.dtypesize)).Should().Be("1,3");
        }

        /// <summary>An explicit <c>order=</c> decides alone, and <c>out=</c> keeps the caller's array as it is.</summary>
        /// <exception cref="Exception">The assertion framework's failure exception for other strides.</exception>
        [NDScoped]
        [TestMethod]
        public void OrderAndOut_AreTheCallers()
        {
            var tree = (NDExpr)Repeated * 1 + _f;
            var expected = Repeated * 1.0 + _f;
            using var scope = new AssertionScope();
            foreach (var (order, contiguous, fortran) in new[] { ('C', true, false), ('F', false, true), ('K', true, false) })
            {
                var r = np.evaluate(tree, order: order);
                (r.Shape.IsContiguous, r.Shape.IsFContiguous).Should().Be((contiguous, fortran), "order='{0}'", order);
                np.array_equal(r, expected).Should().BeTrue();
            }

            var @out = np.asfortranarray(np.zeros(new Shape(3, 4)));
            np.evaluate(tree, @out: @out).Should().BeSameAs(@out);
            np.array_equal(@out, expected).Should().BeTrue();
        }

        // ---------------------------------------------------------------------
        // What follows from the order
        // ---------------------------------------------------------------------

        /// <summary>
        ///     A reduction adds in the order of the array NumPy would have made: its bits are those of the statements, whose
        ///     arrays are made here.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for other bits.</exception>
        [NDScoped]
        [TestMethod]
        public void Reductions_FollowTheOrder()
        {
            var random = new System.Random(18);
            // Values of very different size: another grouping of the additions has other last bits.
            NDArray Values(params int[] dims) => np.array(Enumerable.Range(0, dims.Aggregate(1, (x, y) => x * y)).Select(_ => random.NextDouble() * System.Math.Pow(10, random.Next(12))).ToArray()).reshape(dims);
            NDArray c = Values(37, 53), f = np.asfortranarray(Values(37, 53)), row = Values(53), wide = np.broadcast_to(row, new Shape(37, 53)), p = Values(5, 7, 11).transpose(new[] { 1, 2, 0 });
            using var scope = new AssertionScope();
            foreach (var (what, tree, statements) in new (string, NDExpr, Func<NDArray>)[]
                     {
                         ("(R * 2) + F", (NDExpr)wide * 2 + f, () => wide * 2.0 + f), ("(F + C) * F", ((NDExpr)f + c) * f, () => (f + c) * f), ("(F + row) * F", ((NDExpr)f + row) * f, () => (f + row) * f),
                         ("select over F", NDExpr.Select(new[] { (NDExpr)f > 5 }, new NDExpr[] { f }, 1), () => np.select(new[] { f > 5.0 }, new object[] { f }, 1)),
                         ("select over F, times F", NDExpr.Select(new[] { (NDExpr)f > 5 }, new NDExpr[] { f }, 1) * f, () => np.select(new[] { f > 5.0 }, new object[] { f }, 1) * f),
                         ("P * 3 + imag(P)", (NDExpr)p * 3 + NDExpr.Imag(p), () => p * 3.0 + np.imag(p)),
                         ("fmax(F, row) * F", NDExpr.FMax(f, row) * f, () => np.fmax(f, row) * f),
                     })
            {
                var made = statements();
                foreach (int? axis in new int?[] { null, 0, 1 })
                    foreach (var (name, fused, eager) in new (string, NDExpr, Func<NDArray>)[]
                             {
                                 ("sum", axis is int i ? NDExpr.Sum(tree, i) : NDExpr.Sum(tree), () => axis is int k ? np.sum(made, k) : np.sum(made)),
                                 ("mean", axis is int i1 ? NDExpr.Mean(tree, i1) : NDExpr.Mean(tree), () => axis is int k ? np.mean(made, k) : np.mean(made)),
                                 ("var", axis is int i2 ? NDExpr.Var(tree, i2) : NDExpr.Var(tree), () => axis is int k ? np.var(made, k) : np.var(made)),
                                 ("prod", axis is int i3 ? NDExpr.Prod(tree * 1e-6, i3) : NDExpr.Prod(tree * 1e-6), () => axis is int k ? np.prod(made * 1e-6, k) : np.prod(made * 1e-6)),
                                 ("argmax", axis is int i4 ? NDExpr.ArgMax(tree, i4) : NDExpr.ArgMax(tree), () => axis is int k ? np.argmax(made, k) : np.argmax(made)),
                             })
                        NDEvaluateSharedNodeTests.Text(np.evaluate(fused)).Should().Be(NDEvaluateSharedNodeTests.Text(eager()), "{0} of {1} along {2}", name, what, axis);
            }
        }

        /// <summary>
        ///     The order of a computed exponent decides NumPy's power loop: in a (4200, 2) result an exponent of two columns stands
        ///     still inside the loop over the rows only when its statements left it column-major.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for the other loop's values.</exception>
        [NDScoped]
        [TestMethod]
        public void PowerLoop_FollowsTheOrderOfComputedOperands()
        {
            double[] bases = { 948.7720307338383, 729.8301278994721, 579.4075742763787, 757.7617475757002, 318.6221618652344, 211.95111083984375 };
            var x = np.array(Enumerable.Range(0, 8400).Select(i => (float)bases[i % bases.Length]).ToArray()).reshape(4200, 2);
            NDArray f = np.asfortranarray(x), exponents = np.array(new[] { 0.5f, 2f }), wide = np.broadcast_to(exponents, new Shape(4200, 2));
            using var scope = new AssertionScope();
            foreach (var (what, tree, statements) in new (string, NDExpr, Func<NDArray>)[]
                     {
                         ("(F * 1) ** row", NDExpr.Power((NDExpr)f * 1, exponents), () => np.power(f * 1f, exponents)),
                         ("(F + (R * 0)) ** row", NDExpr.Power((NDExpr)f + (NDExpr)wide * 0, exponents), () => np.power(f + wide * 0f, exponents)),
                         ("select(F) ** row", NDExpr.Power(NDExpr.Select(new[] { (NDExpr)f > 0 }, new NDExpr[] { f }, f), exponents), () => np.power(np.select(new[] { f > 0f }, new object[] { f }, f), exponents)),
                         ("F ** (R * 1)", NDExpr.Power(f, (NDExpr)wide * 1), () => np.power(f, wide * 1f)),
                     })
                NDEvaluateSharedNodeTests.Text(np.evaluate(tree)).Should().Be(NDEvaluateSharedNodeTests.Text(statements()), "{0}", what);
        }

        /// <summary>
        ///     An expression that is one float fmax gives the array np.fmax made: no copy into another layout.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for other strides or a second
        ///     buffer.</exception>
        [NDScoped]
        [DoNotParallelize]
        [TestMethod]
        public void RootStatement_IsNotCopied()
        {
            NDArray f = np.asfortranarray(np.arange(301.0 * 47).reshape(301, 47)), row = np.arange(47.0), p = np.arange(7.0 * 31 * 47).reshape(7, 31, 47).transpose(new[] { 1, 2, 0 });
            using var scope = new AssertionScope();
            foreach (var (what, tree, statement) in new (string, NDExpr, Func<NDArray>)[]
                     {
                         ("fmax(F, row)", NDExpr.FMax(f, row), () => np.fmax(f, row)), ("fmin(P, P)", NDExpr.FMin(p, p), () => np.fmin(p, p)), ("fmax(row, F)", NDExpr.FMax(row, f), () => np.fmax(row, f)),
                     })
            {
                NDArray fused = np.evaluate(tree), eager = statement();
                fused.strides.Should().Equal(eager.strides, "{0}", what);
                NDEvaluateSharedNodeTests.Text(fused).Should().Be(NDEvaluateSharedNodeTests.Text(eager), "{0}", what);
                long taken = OpenBugsNDExprTests.BuffersTakenBy(() => np.evaluate(tree).Dispose());
                taken.Should().Be(OpenBugsNDExprTests.BuffersTakenBy(() => statement().Dispose()), "{0} is the one array np.fmax makes", what);
            }
        }
    }
}
