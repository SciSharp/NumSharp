using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using AwesomeAssertions.Execution;
using NumSharp.Backends.Iteration;

namespace NumSharp.Tests.Backends.Iterators
{
    /// <summary>
    ///     What NumPy refuses, <c>np.evaluate</c> refuses in NumPy's words: operands that do not broadcast name the first
    ///     statement that fails, and an operand without a loop names the ufunc.
    /// </summary>
    /// <remarks>Every text is printed by NumPy 2.5.4. The class of a shape error is NumSharp's own
    ///     (<see cref="IncorrectShapeException"/>, <see cref="ArgumentException"/> for <c>out=</c> and <c>where=</c>), as in the
    ///     functions without an expression.</remarks>
    [TestClass]
    public class NDEvaluateRefusalTests
    {
        /// <summary>How a ufunc's shape error begins; the operands' shapes follow, each with a space after it.</summary>
        private const string Ufunc = "operands could not be broadcast together with shapes ";

        /// <summary>How np.broadcast_arrays' error begins, which is np.select's.</summary>
        private const string Arrays = "shape mismatch: objects cannot be broadcast to a single shape.  Mismatch is between arg ";

        /// <summary>
        ///     A power of integers by a negative one is refused by the kernel that computes it, which runs behind the statements of the
        ///     expression and not at all where shapes do not fit. NumPy comes to whichever stands first.
        /// </summary>
        /// <remarks>A delegate that stands before the refusal is not called to find that out.</remarks>
        [NDScoped]
        [TestMethod]
        public void IntegerPowers_AreRefusedAtTheirPlace()
        {
            const string negative = "Integers to negative integer powers are not allowed.", empty = "zero-size array to reduction operation maximum which has no identity";
            NDArray twos = np.array(new[] { 2, 2 }), minus = np.array(new[] { 1, -1 }), five = np.arange(5), nothing = np.zeros(0);
            NDExpr power = NDExpr.Power((NDExpr)twos, minus), T = twos, none = NDExpr.Max(nothing);
            int calls = 0;
            var called = NDExpr.Call((Func<int, int>)(v =>
            {
                calls++;
                return v;
            }), twos);
            using var scope = new AssertionScope();
            foreach (var (text, expr) in new (string, NDExpr)[]
                     {
                         (negative, power + none), (empty, none + power), (negative, power + five), (negative, power * 2 + 1 + five), (Ufunc + "(2,) (5,) ", (T + five) * power), (negative, NDExpr.Sqrt(power) * none),
                         (empty, T * T + none), (negative, NDExpr.Sum(power) / none), (negative, (T + 1) * power + (T + five)), (Ufunc + "(2,) (5,) ", T * 3 - NDExpr.Sum(T + five) + power), (negative, NDExpr.CumSum(power) - none),
                         (empty, called + none), (negative, called * power + none), (negative, NDExpr.FMax(power * 0.5, five)),
                     })
                ((Action)(() => np.evaluate(expr))).Should().Throw<Exception>("of {0}", expr).Which.Message.Should().Be(text, "of {0}", expr);
            calls.Should().Be(0);

            // Neither changes the out=, and a mask goes with the last statement alone.
            NDArray into = np.full(2, 9.0), mask = np.array(new[] { true, false });
            ((Action)(() => np.evaluate(power + none, @out: into))).Should().Throw<ValueError>().WithMessage(negative);
            ((Action)(() => np.evaluate(power * 2.0 + five, @out: into, where: mask))).Should().Throw<ValueError>().WithMessage(negative);
            into.ToArray<double>().Should().Equal(9, 9);
        }

        /// <summary>
        ///     Expressions whose operands do not fit, with NumPy's text. The operands: <c>a</c> (3,), <c>b</c> (4,), <c>c</c>
        ///     (2, 3), <c>d</c> (5,), <c>z</c> 0-d, the masks <c>m</c> (3,) and <c>w</c> (4,), <c>col</c> (3, 1).
        /// </summary>
        private static readonly (string What, string Text, Func<Func<string, NDExpr>, NDExpr> Of)[] Misfits =
        {
            // the first statement that fails, in the order NumPy runs them
            ("a * b + c", Ufunc + "(3,) (4,) ", o => o("a") * o("b") + o("c")),
            ("c * a + b", Ufunc + "(2,3) (4,) ", o => o("c") * o("a") + o("b")),
            ("c + a * b", Ufunc + "(3,) (4,) ", o => o("c") + o("a") * o("b")),
            ("(a + b) + (c + d)", Ufunc + "(3,) (4,) ", o => o("a") + o("b") + (o("c") + o("d"))),
            ("(c + a) * (a - b)", Ufunc + "(3,) (4,) ", o => (o("c") + o("a")) * (o("a") - o("b"))),
            ("(a + 1) * b", Ufunc + "(3,) (4,) ", o => (o("a") + 1) * o("b")),
            ("(a * z) * b", Ufunc + "(3,) (4,) ", o => o("a") * o("z") * o("b")),
            ("sqrt(a + b)", Ufunc + "(3,) (4,) ", o => NDExpr.Sqrt(o("a") + o("b"))),
            ("(col + a) * b", Ufunc + "(3,3) (4,) ", o => (o("col") + o("a")) * o("b")),
            ("(col * a) + c", Ufunc + "(3,3) (2,3) ", o => o("col") * o("a") + o("c")),
            ("round(a + b, 1)", Ufunc + "(3,) (4,) ", o => NDExpr.Round(o("a") + o("b"), 1)),
            ("a > b", Ufunc + "(3,) (4,) ", o => o("a") > o("b")),
            ("arctan2(a, b)", Ufunc + "(3,) (4,) ", o => NDExpr.ATan2(o("a"), o("b"))),
            ("fmax(a, b)", Ufunc + "(3,) (4,) ", o => NDExpr.FMax(o("a"), o("b"))),
            ("fmax(a * 2, b) + d", Ufunc + "(3,) (4,) ", o => NDExpr.FMax(o("a") * 2, o("b")) + o("d")),
            ("power(a, b)", Ufunc + "(3,) (4,) ", o => NDExpr.Power(o("a"), o("b"))),
            ("logical_and(a, b)", Ufunc + "(3,) (4,) ", o => NDExpr.LogicalAnd(o("a"), o("b"))),
            // np.where lists its three operands
            ("where(m, b, 1)", Ufunc + "(3,) (4,) () ", o => NDExpr.Where(o("m"), o("b"), 1.0)),
            ("where(m, a, b)", Ufunc + "(3,) (3,) (4,) ", o => NDExpr.Where(o("m"), o("a"), o("b"))),
            ("where(w, a, c)", Ufunc + "(4,) (3,) (2,3) ", o => NDExpr.Where(o("w"), o("a"), o("c"))),
            ("where(m, z, b)", Ufunc + "(3,) () (4,) ", o => NDExpr.Where(o("m"), o("z"), o("b"))),
            ("where(a > 0, a, a + b)", Ufunc + "(3,) (4,) ", o => NDExpr.Where(o("a") > 0, o("a"), o("a") + o("b"))),
            // np.clip the bounds it was given
            ("clip(a, b, 5)", Ufunc + "(3,) (4,) () ", o => NDExpr.Clip(o("a"), o("b"), 5.0)),
            ("clip(a, 0, b)", Ufunc + "(3,) () (4,) ", o => NDExpr.Clip(o("a"), 0.0, o("b"))),
            ("clip(a, b, None)", Ufunc + "(3,) (4,) ", o => NDExpr.Clip(o("a"), o("b"), null)),
            ("clip(a, None, b)", Ufunc + "(3,) (4,) ", o => NDExpr.Clip(o("a"), null, o("b"))),
            ("clip(a, z, b)", Ufunc + "(3,) () (4,) ", o => NDExpr.Clip(o("a"), o("z"), o("b"))),
            ("clip(a, b, d)", Ufunc + "(3,) (4,) (5,) ", o => NDExpr.Clip(o("a"), o("b"), o("d"))),
            ("clip(a + 1, b, d)", Ufunc + "(3,) (4,) (5,) ", o => NDExpr.Clip(o("a") + 1, o("b"), o("d"))),
            // np.select broadcasts the conditions, then the choices with the default, then the two
            ("select([m], [b], 0)", Arrays + "0 with shape (3,) and arg 1 with shape (4,).", o => NDExpr.Select(new[] { o("m") }, new[] { o("b") })),
            ("select([m, w], [a, a])", Arrays + "0 with shape (3,) and arg 1 with shape (4,).",
                o => NDExpr.Select(new[] { o("m"), o("w") }, new[] { o("a"), o("a") })),
            ("select([m], [a], b)", Arrays + "0 with shape (3,) and arg 1 with shape (4,).", o => NDExpr.Select(new[] { o("m") }, new[] { o("a") }, o("b"))),
            ("select([m, m], [a, b], d)", Arrays + "0 with shape (3,) and arg 1 with shape (4,).",
                o => NDExpr.Select(new[] { o("m"), o("m") }, new[] { o("a"), o("b") }, o("d"))),
            ("select([m], [z], b)", Arrays + "0 with shape (3,) and arg 1 with shape (4,).", o => NDExpr.Select(new[] { o("m") }, new[] { o("z") }, o("b"))),
            ("select([m, m], [c, a], b)", Arrays + "0 with shape (2, 3) and arg 2 with shape (4,).",
                o => NDExpr.Select(new[] { o("m"), o("m") }, new[] { o("c"), o("a") }, o("b"))),
            ("select([a > 0], [a + b], c)", Ufunc + "(3,) (4,) ", o => NDExpr.Select(new[] { o("a") > 0 }, new[] { o("a") + o("b") }, o("c"))),
            // what a reduction reduces, and its own arguments
            ("sum(a * b)", Ufunc + "(3,) (4,) ", o => NDExpr.Sum(o("a") * o("b"))),
            ("mean(c * a + b)", Ufunc + "(2,3) (4,) ", o => NDExpr.Mean(o("c") * o("a") + o("b"))),
            ("max(c + b, 0)", Ufunc + "(2,3) (4,) ", o => NDExpr.Max(o("c") + o("b"), 0)),
            ("argmin(a * b + c)", Ufunc + "(3,) (4,) ", o => NDExpr.ArgMin(o("a") * o("b") + o("c"))),
            ("var(a - b)", Ufunc + "(3,) (4,) ", o => NDExpr.Var(o("a") - o("b"))),
            ("var(a, mean: b)", Ufunc + "(3,) (4,) ", o => NDExpr.Var(o("a"), mean: o("b"))),
            ("average(a + b)", Ufunc + "(3,) (4,) ", o => NDExpr.Average(o("a") + o("b"))),
            ("average(a, weights: a * b)", Ufunc + "(3,) (4,) ", o => NDExpr.Average(o("a"), weights: o("a") * o("b"))),
            ("sum(a, where: w)", "operands could not be broadcast together with remapped shapes [original->remapped]: (3,) (4,) ",
                o => NDExpr.Sum(o("a"), where: o("w"))),
            ("sum(a * 2, where: a > b)", Ufunc + "(3,) (4,) ", o => NDExpr.Sum(o("a") * 2, where: o("a") > o("b"))),
            ("std(fmax(a, b))", Ufunc + "(3,) (4,) ", o => NDExpr.Std(NDExpr.FMax(o("a"), o("b")))),
        };

        /// <summary>The operands of <see cref="Misfits"/>, new for each test.</summary>
        /// <returns>The arrays by name.</returns>
        private static Dictionary<string, NDArray> Operands() => new()
        {
            ["a"] = np.ones(new Shape(3)), ["b"] = np.ones(new Shape(4)), ["c"] = np.ones(new Shape(2, 3)), ["d"] = np.ones(new Shape(5)), ["z"] = NDArray.Scalar(2.0),
            ["m"] = np.array(new[] { true, false, true }), ["w"] = np.ones(new Shape(4), np.bool_), ["col"] = np.ones(new Shape(3, 1)),
        };

        /// <summary>Runs a call that has to be refused.</summary>
        /// <param name="call">The call.</param>
        /// <returns>The exception; null when the call computed something, which is disposed.</returns>
        private static Exception RaisedBy(Func<NDArray> call)
        {
            try
            {
                call().Dispose();
                return null;
            }
            catch (Exception e)
            {
                return e;
            }
        }

        /// <summary>The text of the refusal of a call.</summary>
        /// <param name="call">The call.</param>
        /// <returns>The exception's message; a text no exception has when the call computed something.</returns>
        private static string TextOf(Func<NDArray> call) => RaisedBy(call)?.Message ?? "it computed something";

        // ---------------------------------------------------------------------
        // Operands that do not fit together
        // ---------------------------------------------------------------------

        /// <summary>
        ///     A shape error names the operands of the statement NumPy fails in, however the expression is evaluated: as a tree,
        ///     as a handle, over positional operands. The one pass broadcasts all the arrays at once, so it named them all.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when a text is another one.</exception>
        [NDScoped]
        [TestMethod]
        public void ShapesThatDoNotFit_NameNumPysFirstFailingStatement()
        {
            var arrays = Operands();
            using var scope = new AssertionScope();
            foreach (var (what, text, of) in Misfits)
            {
                // the operands in the order the expression reads them, for the positional spelling
                var read = new List<string>();
                var positional = of(name =>
                {
                    if (!read.Contains(name))
                        read.Add(name);
                    return NDExpr.Input(read.IndexOf(name));
                });
                foreach (var (route, call) in new (string, Func<NDArray>)[]
                         {
                             ("tree", () => np.evaluate(of(name => arrays[name]))), ("handle", () => of(name => arrays[name]).Compile().Evaluate()),
                             ("operands", () => np.evaluate(positional, read.Select(name => arrays[name]).ToArray())),
                         })
                    TextOf(call).Should().Be(text, "NumPy says so of {0} ({1})", what, route);
            }
        }

        /// <summary>
        ///     <c>out=</c> and <c>where=</c> are operands of the last statement: they stand at the end of its list, and an earlier
        ///     statement that fails does not name them. An <c>out=</c> that would have to be stretched has NumPy's other text.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when a text is another one.</exception>
        [NDScoped]
        [TestMethod]
        public void OutAndWhere_StandAtTheEndOfTheLastStatementsList()
        {
            var o = Operands();
            NDExpr a = o["a"], b = o["b"], c = o["c"];
            NDArray m = o["m"], w = o["w"];
            static NDArray Ones(params long[] shape) => np.ones(new Shape(shape));
            using var scope = new AssertionScope();
            foreach (var (what, text, call) in new (string, string, Func<NDArray>)[]
                     {
                         ("a, out 4", Ufunc + "(3,) (4,) ", () => np.evaluate(a, @out: Ones(4))),
                         ("a, out 4, where m", Ufunc + "(3,) (4,) (3,) ", () => np.evaluate(a, @out: Ones(4), where: m)),
                         ("a, where w", Ufunc + "(3,) (3,) (4,) ", () => np.evaluate(a, @out: Ones(3), where: w)),
                         ("a + a, out 4", Ufunc + "(3,) (3,) (4,) ", () => np.evaluate(a + a, @out: Ones(4))),
                         ("a + a, where w", Ufunc + "(3,) (3,) (3,) (4,) ", () => np.evaluate(a + a, @out: Ones(3), where: w)),
                         ("a + b, out 3", Ufunc + "(3,) (4,) (3,) ", () => np.evaluate(a + b, @out: Ones(3))),
                         ("a + b, out 3, where m", Ufunc + "(3,) (4,) (3,) (3,) ", () => np.evaluate(a + b, @out: Ones(3), where: m)),
                         ("a * 2 + c, out 4", Ufunc + "(3,) (2,3) (4,) ", () => np.evaluate(a * 2 + c, @out: Ones(4))),
                         ("a * 2 + c, where w", Ufunc + "(3,) (2,3) (2,3) (4,) ", () => np.evaluate(a * 2 + c, @out: Ones(2, 3), where: w)),
                         ("a * b + c, out 3", Ufunc + "(3,) (4,) ", () => np.evaluate(a * b + c, @out: Ones(3))),
                         ("sqrt(a + 1), out 4", Ufunc + "(3,) (4,) ", () => np.evaluate(NDExpr.Sqrt(a + 1), @out: Ones(4))),
                         ("clip(a, 0, 1), out 4", Ufunc + "(3,) () () (4,) ", () => np.evaluate(NDExpr.Clip(a, 0.0, 1.0), @out: Ones(4))),
                         ("a + a, out 2 1", "non-broadcastable output operand with shape (2,1) doesn't match the broadcast shape (2,3)",
                             () => np.evaluate(a + a, @out: Ones(2, 1))),
                         ("a + a, out 1", "non-broadcastable output operand with shape (1,) doesn't match the broadcast shape (3,)", () => np.evaluate(a + a, @out: Ones(1))),
                         ("c + a, out 3", "non-broadcastable output operand with shape (3,) doesn't match the broadcast shape (2,3)", () => np.evaluate(c + a, @out: Ones(3))),
                         ("a + a, out 3, where 2 3", "non-broadcastable output operand with shape (3,) doesn't match the broadcast shape (2,3)",
                             () => np.evaluate(a + a, @out: Ones(3), where: np.ones(new Shape(2, 3), np.bool_))),
                     })
                TextOf(call).Should().Be(text, "NumPy says so of {0}", what);
        }

        /// <summary>
        ///     A part that several others read is one statement and fails once, at its place in the order; so does the bottom of an
        ///     expression too deep for a pass that calls itself.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when another statement is named.</exception>
        [NDScoped]
        [TestMethod]
        public void SharedPartsAndDeepExpressions_FailAtTheirPlace()
        {
            var o = Operands();
            NDExpr shared = NDExpr.Arr(o["c"]) + o["b"];
            var both = (o["a"] * NDExpr.Arr(o["d"]) + shared) * shared;
            TextOf(() => np.evaluate(both)).Should().Be(Ufunc + "(3,) (5,) ", "a * d comes before the shared c + b");
            TextOf(() => np.evaluate(shared * shared + o["a"] * NDExpr.Arr(o["d"]))).Should().Be(Ufunc + "(2,3) (4,) ", "here c + b comes first");

            var deep = Enumerable.Range(0, 30_000).Aggregate(NDExpr.Arr(o["a"]) - o["b"], (tree, i) => tree + 1);
            TextOf(() => np.evaluate(deep)).Should().Be(Ufunc + "(3,) (4,) ", "the first of 30,001 statements fails");
            TextOf(() => np.evaluate(NDExpr.Mean(deep))).Should().Be(Ufunc + "(3,) (4,) ", "and so does the mean of them");
            var top = Enumerable.Range(0, 30_000).Aggregate((NDExpr)o["c"], (tree, i) => tree + 1) * o["b"];
            TextOf(() => np.evaluate(top)).Should().Be(Ufunc + "(2,3) (4,) ", "the last of 30,001 statements fails");
        }

        /// <summary>
        ///     An expression with text runs its text statements first, whatever their place, and still names the statement NumPy
        ///     fails in: the numbers before the text, the text, or what joins the two.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when a text is another one.</exception>
        /// <remarks>NumPy 2.5.4, for names = ['a', 'b', 'a'] and the operands of the other tests.</remarks>
        [NDScoped]
        [TestMethod]
        public void ExpressionsWithText_NameTheSameStatement()
        {
            var o = Operands();
            NDArray names = np.array(new[] { "a", "b", "a" }), four = np.array(new[] { "a", "b", "c", "d" });
            NDExpr a = o["a"], b = o["b"], c = o["c"], d = o["d"], isA = NDExpr.Equal(names, "a");
            using var scope = new AssertionScope();
            foreach (var (what, text, tree) in new (string, string, NDExpr)[]
                     {
                         ("np.where(names == 'a', np.clip(a, b, d), a)", Ufunc + "(3,) (4,) (5,) ", NDExpr.Where(isA, NDExpr.Clip(a, b, d), a)),
                         ("np.where(names == 'a', a, b)", Ufunc + "(3,) (3,) (4,) ", NDExpr.Where(isA, a, b)),
                         ("(a * b) * (names == four)", Ufunc + "(3,) (4,) ", a * b * NDExpr.Equal(names, four)),
                         ("(names == four) * (c * b)", Ufunc + "(3,) (4,) ", NDExpr.Equal(names, four) * (c * b)),
                         ("(c * b) * (names == four)", Ufunc + "(2,3) (4,) ", c * b * NDExpr.Equal(names, four)),
                         ("(names == 'a') + d", Ufunc + "(3,) (5,) ", isA + d),
                         ("np.sum((names == 'a') * (b + d))", Ufunc + "(4,) (5,) ", NDExpr.Sum(isA * (b + d))),
                     })
                TextOf(() => np.evaluate(tree)).Should().Be(text, "NumPy says so of {0}", what);
        }

        /// <summary>
        ///     A refusal leaves nothing behind: the arrays an evaluation had made by then are back, <c>out=</c> is untouched, and
        ///     the same tree over arrays that fit computes.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when a byte of <c>out=</c> changed or the tree
        ///     does not recover.</exception>
        [NDScoped]
        [TestMethod]
        public void ARefusal_ChangesNothing()
        {
            var arrays = Operands();
            var tree = NDExpr.FMax(NDExpr.Input(0) * 2, NDExpr.Input(1)) + NDExpr.Input(2);
            NDArray target = np.arange(3.0), a = arrays["a"], a2 = np.array(new double[] { 5, 1, 7 });
            RaisedBy(() => np.evaluate(tree, new[] { a, arrays["b"], a }, @out: target)).Should().BeOfType<IncorrectShapeException>();
            RaisedBy(() => np.evaluate(tree, new[] { a, a2, arrays["d"] }, @out: target)).Should().BeOfType<IncorrectShapeException>();
            target.ToArray<double>().Should().Equal(new double[] { 0, 1, 2 }, "out= is written by an evaluation that runs");
            np.evaluate(tree, new[] { a, a2, a }, @out: target).ToArray<double>().Should().Equal(new double[] { 6, 3, 8 }, "fmax([2, 2, 2], [5, 1, 7]) + 1");
        }

        // ---------------------------------------------------------------------
        // Operands without a loop
        // ---------------------------------------------------------------------

        /// <summary>
        ///     A complex operand of a function without a complex loop is refused when the expression is typed, so also when it has
        ///     no elements, is a 0-d array, or comes out of another part of the expression.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when a call computes or says something
        ///     else.</exception>
        [NDScoped]
        [TestMethod]
        public void ComplexOperands_WhereNumPyHasNoLoop()
        {
            using var scope = new AssertionScope();
            NDArray real = np.ones(new Shape(3)), number = NDArray.Scalar(2f);
            foreach (var (shape, z) in new[]
                     {
                         ("three elements", np.ones(new Shape(3), np.complex128)), ("no element", np.ones(new Shape(0), np.complex128)), ("0-d", NDArray.Scalar(new Complex(1, 2))),
                     })
                foreach (var (ufunc, tree) in new (string, NDExpr)[]
                         {
                             ("floor", NDExpr.Floor(z)), ("ceil", NDExpr.Ceil(z)), ("trunc", NDExpr.Truncate(z)), ("cbrt", NDExpr.Cbrt(z)), ("deg2rad", NDExpr.Deg2Rad(z)),
                             ("rad2deg", NDExpr.Rad2Deg(z)), ("fabs", NDExpr.Fabs(z)), ("spacing", NDExpr.Spacing(z)), ("signbit", NDExpr.SignBit(z)),
                             ("arctan2", NDExpr.ATan2(z, z)), ("arctan2", NDExpr.ATan2(z, number)), ("arctan2", NDExpr.ATan2(2.0, z)), ("arctan2", NDExpr.ATan2(1, NDExpr.Sqrt(z))),
                             ("floor_divide", NDExpr.FloorDivide(z, 2)), ("remainder", NDExpr.Mod(z, z)), ("fmod", NDExpr.Fmod(z, z)), ("hypot", NDExpr.Hypot(z, z)),
                             ("copysign", NDExpr.CopySign(z, z)), ("nextafter", NDExpr.NextAfter(z, z)), ("heaviside", NDExpr.Heaviside(z, z)), ("logaddexp", NDExpr.LogAddExp(z, z)),
                             ("cbrt", NDExpr.Sum(NDExpr.Cbrt(z * 2))), ("arctan2", NDExpr.ATan2(NDExpr.Real(z), z + 1)),
                         })
                {
                    var raised = RaisedBy(() => np.evaluate(tree));
                    raised.Should().BeAssignableTo<TypeError>("np.{0} has no complex loop ({1})", ufunc, shape);
                    raised?.Message.Should().Be($"ufunc '{ufunc}' not supported for the input types, and the inputs could not be safely coerced to any supported " +
                                                "types according to the casting rule ''safe''", "NumPy says so ({0})", shape);
                }

            // the angle of a complex number has its function; the arctan2 of its halves computes
            NDArray w = np.array(new[] { new Complex(1, 1), new Complex(0, -2) });
            np.evaluate(NDExpr.ATan2(NDExpr.Imag(w), NDExpr.Real(w))).ToArray<double>().Should().Equal(new[] { System.Math.PI / 4, -System.Math.PI / 2 }, "np.arctan2(w.imag, w.real)");
        }

        // ---------------------------------------------------------------------
        // char, the 16-bit unsigned integer that NumPy does not have
        // ---------------------------------------------------------------------

        /// <summary>
        ///     floor, ceil, trunc and fix of an integer array are the identity and keep its dtype, char included: whatever the
        ///     array's layout, into <c>out=</c>, under <c>where=</c>, and in an expression. The functions gave float64.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when a dtype or a value changes.</exception>
        [NDScoped]
        [TestMethod]
        public void RoundingChars_IsTheIdentity()
        {
            var values = Enumerable.Range(0, 40).Select(i => (char)(i * 1637)).ToArray();
            NDArray flat = np.array(values), mask = np.arange(40).astype(np.int64) % 3 == 0;
            using var scope = new AssertionScope();
            foreach (var (layout, x) in new[]
                     {
                         ("flat", flat), ("reversed", flat["::-1"]), ("every third", flat["::3"]), ("a column-major table", flat.reshape(5, 8).T),
                         ("a repeated row", np.broadcast_to(flat["0:4"], new Shape(3, 4))), ("0-d", NDArray.Scalar('x')), ("empty", flat["0:0"]),
                     })
                foreach (var (name, eager, node) in new (string, Func<NDArray, NDArray>, Func<NDExpr, NDExpr>)[]
                         {
                             ("floor", v => np.floor(v), NDExpr.Floor), ("ceil", v => np.ceil(v), NDExpr.Ceil), ("trunc", v => np.trunc(v), NDExpr.Truncate),
                             ("fix", v => np.fix(v), NDExpr.Truncate), ("rounding twice", v => np.floor(np.ceil(v)), v => NDExpr.Floor(NDExpr.Ceil(v))),
                         })
                    foreach (var (route, result) in new[] { ("np", eager(x)), ("np.evaluate", np.evaluate(node(x))) })
                    {
                        result.typecode.Should().Be(NPTypeCode.Char, "{0} of {1} chars keeps the dtype ({2})", name, layout, route);
                        result.shape.Should().Equal(x.shape, "{0} of {1} ({2})", name, layout, route);
                        result.flatten().ToArray<char>().Should().Equal(x.flatten().ToArray<char>(), "{0} of {1} ({2})", name, layout, route);
                    }

            // out= of the dtype and of a wider one, and a mask that leaves the other elements alone
            NDArray same = np.full(new Shape(40), '?'), wide = np.zeros(new Shape(40), np.float64), some = np.full(new Shape(40), '?');
            np.floor(flat, @out: same).ToArray<char>().Should().Equal(values, "out= of the dtype");
            np.ceil(flat, @out: wide).ToArray<double>().Should().Equal(values.Select(v => (double)v), "a float64 out=");
            np.trunc(flat, @out: some, where: mask).ToArray<char>().Should().Equal(values.Select((v, i) => i % 3 == 0 ? v : '?'), "where=");
            np.floor(flat, dtype: np.float32).typecode.Should().Be(NPTypeCode.Single, "dtype= still picks the loop");
        }
    }
}
