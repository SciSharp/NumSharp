using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AwesomeAssertions.Execution;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Kernels;
using NumSharp.Backends.Unmanaged.Pooling;

namespace NumSharp.Tests.Backends.Iterators
{
    /// <summary>
    ///     A part of an expression is computed as often as NumPy's statement for it computes it: once where it is written twice,
    ///     once per call where it is a formula of numbers, once per element of its own operands where the call repeats those.
    /// </summary>
    /// <remarks>
    ///     The savings are held by what is compiled and planned, not by a clock; that the answers do not depend on them, by the
    ///     statements themselves and by the oracle, which replays its evaluate corpus with every repeated part evaluated first
    ///     (<c>FuzzCorpusTests.EvaluateInParts</c>). Tests that move <see cref="NDExprRepeats.WorthAnEvaluation"/> or count plans
    ///     run alone.
    /// </remarks>
    [TestClass]
    public class NDEvaluateRepeatedWorkTests
    {
        /// <summary>A delegate that returns the number of its call.</summary>
        private sealed class Counter
        {
            /// <summary>The calls made so far.</summary>
            internal int Calls;

            /// <summary>The delegate.</summary>
            /// <param name="x">The element, ignored.</param>
            /// <returns>1 for the first call, 2 for the second, ...</returns>
            internal double Next(double x) => ++Calls;
        }

        /// <summary>The distinct nodes of a bound expression that pass a test.</summary>
        /// <param name="bound">The expression.</param>
        /// <param name="test">The test; every node but the leaves by default.</param>
        /// <returns>Their number.</returns>
        private static int Nodes(NDExpr bound, Func<NDExpr, bool> test = null)
            => NDExprSharedNodes.OperandsFirst(bound, out _).Count(test ?? (_ => true));

        /// <summary>An expression after its program was built.</summary>
        /// <param name="tree">The expression, over its own arrays.</param>
        /// <returns>The bound tree.</returns>
        private static NDExpr Bound(NDExpr tree) => tree.GetProgram(null).Bound;

        /// <summary>Whether a node computes a certain function of one operand.</summary>
        /// <param name="op">The function.</param>
        /// <returns>The test.</returns>
        private static Func<NDExpr, bool> Is(UnaryOp op) => node => node is UnaryNode unary && unary.Op == op;

        /// <summary>The values an evaluation computes before the rest of an expression, by the number of their inputs.</summary>
        /// <param name="tree">The expression, over its own arrays.</param>
        /// <returns>The plan's statements; -1 when the call has no such plan.</returns>
        private static int EvaluatedFirst(NDExpr tree)
        {
            var program = tree.GetProgram(null, out var inputs, out _);
            var streamed = program.IteratorOperands(inputs);
            var joint = Enumerable.Reverse(np.broadcast_shapes(streamed.Select(a => a.Shape).ToArray()).dimensions).ToArray();
            return program.Repeats?.PlanFor(program, inputs, joint)?.Statements.Length ?? -1;
        }

        /// <summary>Numbers between 0.1 and 1 without a pattern, of a shape.</summary>
        /// <param name="dtype">The dtype.</param>
        /// <param name="shape">The shape.</param>
        /// <returns>A new array.</returns>
        private static NDArray Of(DType dtype, params long[] shape)
            => (np.arange(shape.Aggregate(1L, (x, y) => x * y)) * 37 % 101 / 112.0 + 0.1).reshape(shape).astype(dtype);

        /// <summary>A result as dtype, shape, strides and bytes.</summary>
        /// <param name="a">The array.</param>
        /// <returns>The text.</returns>
        private static string Exactly(NDArray a)
            => $"{NDEvaluateSharedNodeTests.Text(a)} {string.Join(",", a.Shape.dimensions.Zip(a.Shape.strides, (d, s) => d == 1 ? 0 : s))}";

        // ---------------------------------------------------------------------
        // A part that is written twice
        // ---------------------------------------------------------------------

        /// <summary>
        ///     Equal parts of an expression are one node of its program, whoever wrote them: the caller, a factory, two functions
        ///     that build (a - b) each. A part differs from another by any setting, a literal's value or kind, or the order of its
        ///     operands.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when a part is computed twice, or two parts are
        ///     taken for one.</exception>
        [NDScoped]
        [TestMethod]
        public void EqualParts_AreOneNode()
        {
            NDArray a = Of(np.float64, 6), b = Of(np.float64, 6) + 1.0, n = np.array(new[] { "ab", "c" });
            NDExpr x = a, y = b;
            using var scope = new AssertionScope();
            foreach (var (what, tree, nodes) in new (string, NDExpr, int)[]
                     {
                         ("exp(x) / (1 + exp(x))", NDExpr.Exp(a) / (1 + NDExpr.Exp(a)), 3), ("(x - y) * (x - y)", (x - y) * (x - y), 2), ("the same over the arrays again", ((NDExpr)a - b) * ((NDExpr)a - b), 2),
                         ("(x - y) * (y - x)", (x - y) * (y - x), 3), ("l + l*l + l*l*l", NDExpr.Log(a) + NDExpr.Log(a) * NDExpr.Log(a) + NDExpr.Log(a) * NDExpr.Log(a) * NDExpr.Log(a), 5),
                         ("round(x, 1) + round(x, 2)", NDExpr.Round(x, 1) + NDExpr.Round(x, 2), 3), ("round(x, 1) + round(x, 1)", NDExpr.Round(x, 1) + NDExpr.Round(x, 1), 2),
                         ("x.astype(f4) + x.astype(f8)", NDExpr.Cast(x, np.float32) + NDExpr.Cast(x, np.float64), 3), ("(x + 2) * (x + 2.0)", (x + 2) * (x + 2.0), 3), ("(x + 2) * (x + 2)", (x + 2) * (x + 2), 2),
                         ("(x + 0.0) * (x + -0.0)", (x + 0.0) * (x + -0.0), 3), ("clip twice", NDExpr.Clip(x, 0.2, 0.8) - NDExpr.Clip(x, 0.2, 0.8), 2), ("clip and its lower half", NDExpr.Clip(x, 0.2, 0.8) - NDExpr.Clip(x, 0.2, null), 3),
                         ("minimum and maximum", NDExpr.Minimum(x, y) + NDExpr.Maximum(x, y), 3), ("select twice", NDExpr.Select(new[] { x > 0.5 }, new[] { x * y }, y) + NDExpr.Select(new[] { x > 0.5 }, new[] { x * y }, y), 4),
                         ("sum((x - y) * (x - y))", NDExpr.Sum((x - y) * (x - y)), 3), ("sum(x - y, where: x - y > 0)", NDExpr.Sum(x - y, where: x - y > 0), 3),
                     })
                Nodes(Bound(tree)).Should().Be(nodes, "{0}", what);

            // the statements NumPy runs apart, and the text functions, run once too
            (NDExpr.FMax(x, y) * NDExpr.FMax(x, y)).GetProgram(null).StatementPlan.Statements.Should().ContainSingle("np.fmax(x, y) is one array");
            (NDExpr.StrLen(n) * NDExpr.StrLen(n)).GetProgram(null).TextPlan.Stages.Should().ContainSingle("np.strings.str_len(n) is one array");
        }

        /// <summary>
        ///     Parts that call a delegate are never merged: <c>f(x) - f(x)</c> calls f twice per element, as the two statements do.
        ///     Neither are parts that only different branches of a where compute, because an element takes one of them; an equal
        ///     part that is computed anyway serves the branches.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when a call or a branch is lost.</exception>
        [NDScoped]
        [TestMethod]
        public void DelegatesAndBranches_AreNotMerged()
        {
            NDArray a = Of(np.float64, 6), flags = np.array(new[] { true, false, true, true, false, false });
            var counter = new Counter();
            np.evaluate(NDExpr.Call(counter.Next, a) - NDExpr.Call(counter.Next, a)).ToArray<double>().Should().OnlyContain(d => d != 0);
            counter.Calls.Should().Be(12, "np.vectorize(f)(x) - np.vectorize(f)(x) calls f twice per element");

            NDExpr Exp() => NDExpr.Exp(a);
            using var scope = new AssertionScope();
            foreach (var (what, tree, exponentials) in new (string, NDExpr, int)[]
                     {
                         ("one branch each", NDExpr.Where(flags, Exp(), 0) + NDExpr.Where(!(NDExpr)flags, Exp(), 1), 2), ("both branches", NDExpr.Where(flags, Exp() * 2, Exp() * 3), 2),
                         ("twice in one branch", NDExpr.Where(flags, Exp() / (1 + Exp()), 0), 1), ("in the condition too", NDExpr.Where(Exp() > 1.5, Exp(), 0), 1), ("outside too", Exp() + NDExpr.Where(flags, Exp(), Exp() * 2), 1),
                         ("a branch inside a branch", NDExpr.Where(flags, Exp() + NDExpr.Where((NDExpr)a > 0.5, Exp(), 0), 0), 1), ("a select's choices", NDExpr.Select(new NDExpr[] { flags, (NDExpr)a > 0.5 }, new[] { Exp(), Exp() * 2 }, 0), 2),
                         ("a select's first condition", NDExpr.Select(new[] { Exp() > 1.5, (NDExpr)a > 0.5 }, new[] { Exp(), Exp() * 2 }, Exp()), 1),
                     })
            {
                Nodes(Bound(tree), Is(UnaryOp.Exp)).Should().Be(exponentials, "{0}", what);
                NDExpr.ForceScalar = true;
                string scalar;
                try
                {
                    scalar = Exactly(np.evaluate(tree));
                }
                finally
                {
                    NDExpr.ForceScalar = false;
                }

                Exactly(np.evaluate(tree)).Should().Be(scalar, "{0}: the vector body and the element-by-element one", what);
            }
        }

        /// <summary>
        ///     Random expressions of few parts, which therefore repeat them, give their statements' values: merging changes neither
        ///     a bit nor a dtype, in a kernel, divided over several, and in a reduction.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when a value differs.</exception>
        [NDScoped]
        [TestMethod]
        public void RandomRepetitions_GiveTheirStatementsValues()
        {
            var random = new System.Random(11);
            NDArray d = Of(np.float64, 37), f = Of(np.float32, 37), i = (np.arange(37) % 7 - 3).astype(np.int32);
            // An expression and its statements, built side by side from one stream of choices. Tree makes new nodes each time it
            // is asked, so a part taken again from the ones before it is written again.
            var before = new List<(Func<NDExpr> Tree, Func<NDArray> Run)>();
            (Func<NDExpr> Tree, Func<NDArray> Run) Part(int size)
            {
                if (size == 0)
                {
                    var leaf = new[] { d, f, i }[random.Next(3)];
                    return (() => leaf, () => leaf);
                }

                if (before.Count > 0 && random.Next(3) == 0)
                    return before[random.Next(before.Count)];
                int left = random.Next(size), op = random.Next(7);
                var x = Part(left);
                var y = Part(size - 1 - left);
                (Func<NDExpr>, Func<NDArray>) made = op switch
                {
                    0 => (() => NDExpr.Sqrt(NDExpr.Abs(x.Tree())), () => np.sqrt(np.abs(x.Run()))), 1 => (() => x.Tree() * 2 - 1, () => np.subtract(np.multiply(x.Run(), 2), 1)),
                    2 => (() => NDExpr.Where(x.Tree() > y.Tree(), x.Tree(), y.Tree()), () => np.where(np.greater(x.Run(), y.Run()), x.Run(), y.Run())),
                    3 => (() => x.Tree() - y.Tree(), () => np.subtract(x.Run(), y.Run())), 4 => (() => NDExpr.Maximum(x.Tree(), y.Tree()), () => np.maximum(x.Run(), y.Run())),
                    5 => (() => NDExpr.FMin(x.Tree(), y.Tree()), () => np.fmin(x.Run(), y.Run())), _ => (() => x.Tree() * y.Tree(), () => np.multiply(x.Run(), y.Run())),
                };
                if (size < 6)
                    before.Add(made);
                return made;
            }

            int merged = 0;
            using var scope = new AssertionScope();
            for (int k = 0; k < 250; k++)
            {
                before.Clear();
                var (make, run) = Part(random.Next(3, 22));
                var tree = make();
                var expected = run();
                NDEvaluateSharedNodeTests.Text(np.evaluate(tree), anyNaN: true).Should().Be(NDEvaluateSharedNodeTests.Text(expected, anyNaN: true), "expression {0}", k);
                NDEvaluateSharedNodeTests.Text(np.evaluate(NDExpr.Sum(tree)), anyNaN: true).Should().Be(NDEvaluateSharedNodeTests.Text(np.sum(expected), anyNaN: true), "the sum of expression {0}", k);
                int written = Nodes(tree);
                merged += Nodes(Bound(tree)) < written ? 1 : 0;
            }

            merged.Should().BeGreaterThan(100, "most of these expressions repeat something");
        }

        // ---------------------------------------------------------------------
        // A formula of numbers
        // ---------------------------------------------------------------------

        /// <summary>
        ///     What is computed from 0-d operands and literals alone is taken out of the loop: each largest formula becomes one
        ///     number that the kernel computes before its first element, and a formula inside another is not computed again.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when a formula stays in the loop, or something
        ///     that must run per element leaves it.</exception>
        [NDScoped]
        [TestMethod]
        public void FormulasOfNumbers_LeaveTheLoop()
        {
            NDArray x = Of(np.float64, 9), k = NDArray.Scalar(1.5), j = NDArray.Scalar(6), l = NDArray.Scalar(4);
            using var scope = new AssertionScope();
            foreach (var (what, tree, formulas) in new (string, NDExpr, int)[]
                     {
                         ("x * k", (NDExpr)x * k, 0), ("x * exp(k)", (NDExpr)x * NDExpr.Exp(k), 1), ("x / sqrt(2 * k * k)", (NDExpr)x / NDExpr.Sqrt(2 * (NDExpr)k * k), 1), ("x * (1 / 3)", (NDExpr)x * NDExpr.Divide(1, 3), 1),
                         ("x * exp(k) + sqrt(exp(k))", (NDExpr)x * NDExpr.Exp(k) + NDExpr.Sqrt(NDExpr.Exp(k)), 2), ("(x + k) * k", ((NDExpr)x + k) * k, 0), ("where(k > 1, x, -x)", NDExpr.Where((NDExpr)k > 1, x, -(NDExpr)x), 1),
                         ("f(k) * x", NDExpr.Call(Math2.Twice, k) * x, 0), ("x * lcm(j, l)", (NDExpr)x * NDExpr.Lcm(j, l), 1), ("sum(x * (k + 1))", NDExpr.Sum((NDExpr)x * ((NDExpr)k + 1)), 1),
                     })
            {
                var program = tree.GetProgram(null, out _, out _);
                var bound = program.Bound is ReduceNode sum ? sum.Child : program.Bound;
                bound.ResolveNumPyTypes(program.InputTypes, out var types, program.IsParam);
                var numbers = NDExprNumbers.Of(bound, program.InputTypes, program.IsParam, types);
                ((numbers?.Types.Length ?? program.InputTypes.Length) - program.InputTypes.Length).Should().Be(formulas, "{0}", what);
            }

            // a formula without a vector body does not cost the loop its own
            var product = ((NDExpr)x * NDExpr.ATan2(k, 2.0)).GetProgram(null);
            product.Bound.ResolveNumPyTypes(product.InputTypes, out var all, product.IsParam);
            NDExprVectorPlan.TryPlan(product.Bound, product.InputTypes, all, out _, out _, out _, product.IsParam).Should().BeFalse("np.arctan2 runs element by element");
            var apart = NDExprNumbers.Of(product.Bound, product.InputTypes, product.IsParam, all);
            apart.Tree.ResolveNumPyTypes(apart.Types, out all, apart.IsParam);
            NDExprVectorPlan.TryPlan(apart.Tree, apart.Types, all, out var lane, out _, out _, apart.IsParam).Should().Be(DirectILKernelGenerator.VectorBits > 0, "what is left is a product of doubles and a number");
        }

        /// <summary>A static method, which an expression calls directly.</summary>
        private static class Math2
        {
            /// <summary>Twice its argument.</summary>
            internal static readonly Func<double, double> Twice = v => v * 2;
        }

        /// <summary>
        ///     Formulas of numbers beside arrays of every dtype give their statements' values: arithmetic, comparisons that choose a
        ///     branch, exponents and bounds, which select NumPy's scalar loops, in small trees, in one that is divided over several
        ///     kernels, and in reductions.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when a value or a dtype differs.</exception>
        [NDScoped]
        [TestMethod]
        public void FormulasOfNumbers_HaveTheirStatementsValues()
        {
            var dtypes = new[]
            {
                NPTypeCode.Boolean, NPTypeCode.Byte, NPTypeCode.Int16, NPTypeCode.Int32, NPTypeCode.UInt32, NPTypeCode.Int64, NPTypeCode.UInt64, NPTypeCode.Half, NPTypeCode.Single, NPTypeCode.Double,
                NPTypeCode.Decimal, NPTypeCode.Complex,
            };
            using var scope = new AssertionScope();
            foreach (var s in dtypes)
                foreach (var t in dtypes)
                {
                    NDArray x = (np.arange(1.0, 20.0) % 5).astype((DType)s), k = NDArray.Scalar(3).astype((DType)t);
                    bool ordered = s != NPTypeCode.Complex && t != NPTypeCode.Complex;
                    foreach (var (what, tree, run) in new (string, NDExpr, Func<NDArray>)[]
                             {
                                 ("x * (k * k + 1)", (NDExpr)x * ((NDExpr)k * k + 1), () => np.multiply(x, np.add(np.multiply(k, k), 1))),
                                 ("np.where(k > 1, x, k)", ordered ? NDExpr.Where((NDExpr)k > 1, x, k) : null, () => np.where(np.greater(k, 1), x, k)),
                                 ("x + (k > 1)", (NDExpr)x + ((NDExpr)k > 1), () => np.add(x, np.greater(k, 1))),
                                 ("np.clip(x, k - 2, k + 1)", ordered && t != NPTypeCode.Boolean && s != NPTypeCode.Boolean ? NDExpr.Clip(x, (NDExpr)k - 2, (NDExpr)k + 1) : null, () => np.clip(x, np.subtract(k, 2), np.add(k, 1))),
                                 ("np.power(x, k * 1)", NDExpr.Power(x, (NDExpr)k * 1), () => np.power(x, np.multiply(k, 1))),
                                 ("np.sum(x * (k + 1), 0)", NDExpr.Sum((NDExpr)x * ((NDExpr)k + 1), 0), () => np.sum(np.multiply(x, np.add(k, 1)), 0)),
                             })
                    {
                        if (tree is null)
                            continue;
                        Outcome(() => np.evaluate(tree)).Should().Be(Outcome(run), "{0} over {1} and a 0-d {2}", what, s, t);
                    }
                }

            // forty operations, several kernels: each computes the formulas it reads
            NDArray many = Of(np.float64, 3000), rate = NDArray.Scalar(0.37);
            NDExpr chain = many;
            NDArray expected = many;
            for (int i = 0; i < 40; i++)
            {
                chain = chain * NDExpr.Sqrt((NDExpr)rate * (i % 4 + 1)) + NDExpr.Exp(-(NDExpr)rate);
                expected = np.add(np.multiply(expected, np.sqrt(np.multiply(rate, i % 4 + 1))), np.exp(np.negative(rate)));
            }

            Exactly(np.evaluate(chain)).Should().Be(Exactly(expected), "a chain of 40 steps");

            static string Outcome(Func<NDArray> call)
            {
                try
                {
                    return NDEvaluateSharedNodeTests.Text(call(), anyNaN: true);
                }
                catch (Exception e) when (e is TypeError or OverflowError or ValueError)
                {
                    return e.Message;
                }
            }
        }

        /// <summary>
        ///     A formula of numbers that NumPy refuses is refused, whether or not an element takes the branch that reads it: the
        ///     statement for it runs before np.where does.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when the call computes something.</exception>
        /// <remarks>NumPy 2.5.4: <c>np.where(a &gt; 0, a, np.power(np.int64(3), -1))</c> raises <c>ValueError: Integers to negative
        ///     integer powers are not allowed.</c> for a = [1, 2, 3].</remarks>
        [NDScoped]
        [TestMethod]
        public void AFormulaThatIsRefused_IsRefusedInABranchToo()
        {
            NDArray a = np.array(new long[] { 1, 2, 3 }), k = NDArray.Scalar(3L), minus = NDArray.Scalar(-1L);
            FluentActions.Invoking(() => np.evaluate(NDExpr.Where((NDExpr)a > 0, a, NDExpr.Power(k, minus)))).Should().Throw<ValueError>()
                .WithMessage("Integers to negative integer powers are not allowed.");
        }

        /// <summary>
        ///     A bool number beside a float16 array counts as 1 or 0: as an operand, as a formula, among other nodes.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when a value differs or the kernel does not
        ///     compile.</exception>
        /// <remarks>The vector loop of a float16 tree took every number for a float16, so <c>np.evaluate(f2 * np.array(True))</c>
        ///     raised <see cref="InvalidProgramException"/>. NumPy 2.5.4: [1, 2, 3], [0, 0, 0] and [2, 3, 4], all float16.</remarks>
        [NDScoped]
        [TestMethod]
        public void ABoolBesideFloat16_IsOneOrZero()
        {
            NDArray x = np.array(new[] { (Half)1, (Half)2, (Half)3 }), yes = NDArray.Scalar(true), no = NDArray.Scalar(false), flags = np.array(new[] { true, false, true }), k = NDArray.Scalar((Half)1.5f);
            using var scope = new AssertionScope();
            foreach (var (what, tree, expected) in new (string, NDExpr, double[])[]
                     {
                         ("x * True", (NDExpr)x * yes, new double[] { 1, 2, 3 }), ("x * False", (NDExpr)x * no, new double[] { 0, 0, 0 }), ("x + True", (NDExpr)x + yes, new double[] { 2, 3, 4 }),
                         ("x * (k > 1)", (NDExpr)x * ((NDExpr)k > 1), new double[] { 1, 2, 3 }), ("x * flags + x", (NDExpr)x * flags + x, new double[] { 2, 2, 6 }), ("x - flags * True", (NDExpr)x - (NDExpr)flags * yes, new double[] { 0, 2, 2 }),
                         ("x / (flags | True)", (NDExpr)x / ((NDExpr)flags | yes), new double[] { 1, 2, 3 }),
                     })
            {
                var result = np.evaluate(tree);
                result.typecode.Should().Be(NPTypeCode.Half, "{0}", what);
                result.astype(np.float64).ToArray<double>().Should().Equal(expected, "NumPy's {0}", what);
            }

            NDArray many = (np.arange(100) % 13).astype(np.float16);
            Exactly(np.evaluate((NDExpr)many * yes + many)).Should().Be(Exactly(np.add(np.multiply(many, yes), many)), "past the vector loop's first turns");
        }

        // ---------------------------------------------------------------------
        // A part over an operand that the call repeats
        // ---------------------------------------------------------------------

        /// <summary>
        ///     A delegate runs once per element of its own operand, however often the call repeats it, and its results are repeated
        ///     with the operand.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when a delegate runs more often or the values
        ///     differ.</exception>
        /// <remarks>The values are NumPy 2.5.4's for <c>np.vectorize</c> of a counter with <c>otypes=[float]</c>.</remarks>
        [NDScoped]
        [TestMethod]
        public void ADelegate_RunsOncePerElementOfItsOperand()
        {
            using var scope = new AssertionScope();
            foreach (var (what, whole, own, expected) in new (string, long[], long[], double[])[]
                     {
                         ("a row", new long[] { 3, 4 }, new long[] { 4 }, new double[] { 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4 }), ("a column", new long[] { 3, 4 }, new long[] { 3, 1 }, new double[] { 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3 }),
                         ("one element", new long[] { 3, 4 }, new long[] { 1 }, new double[] { 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1 }), ("a middle axis", new long[] { 2, 3, 2 }, new long[] { 3, 1 }, new double[] { 1, 1, 2, 2, 3, 3, 1, 1, 2, 2, 3, 3 }),
                         ("the whole", new long[] { 2, 3 }, new long[] { 2, 3 }, new double[] { 1, 2, 3, 4, 5, 6 }),
                     })
                foreach (bool built in new[] { true, false })
                {
                    var counter = new Counter();
                    NDArray m = np.zeros(new Shape(whole)), x = np.ones(new Shape(own));
                    var tree = built ? (NDExpr)m + NDExpr.Call(counter.Next, x) : NDExpr.Input(1) + NDExpr.Call(counter.Next, NDExpr.Input(0));
                    np.evaluate(tree, built ? null : new[] { x, m }).ToArray<double>().Should().Equal(expected, "m + f({0})", what);
                    counter.Calls.Should().Be((int)own.Aggregate((p, q) => p * q), "f({0})", what);
                }

            var row = new Counter();
            var column = new Counter();
            np.evaluate(NDExpr.Call(row.Next, np.ones(new Shape(4))) * NDExpr.Call(column.Next, np.ones(new Shape(3, 1)))).ToArray<double>().Should().Equal(new double[] { 1, 2, 3, 4, 2, 4, 6, 8, 3, 6, 9, 12 }, "f(row) * g(column)");
            (row.Calls, column.Calls).Should().Be((4, 3));

            var weighted = new Counter();
            np.evaluate(NDExpr.Sum((NDExpr)np.ones(new Shape(3, 4)) * NDExpr.Call(weighted.Next, np.ones(new Shape(4))), 0)).ToArray<double>().Should().Equal(new double[] { 3, 6, 9, 12 }, "np.sum(m * f(row), axis=0)");
            weighted.Calls.Should().Be(4);
        }

        /// <summary>
        ///     The parts a call evaluates first are the largest ones over repeated operands, when they save more than an evaluation
        ///     costs: none over small or equal shapes, none that only reads numbers, one for a formula of a row.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when a call is divided another way.</exception>
        [NDScoped]
        [TestMethod, DoNotParallelize]
        public void WhatACallRepeats_IsEvaluatedFirst()
        {
            NDArray m = Of(np.float64, 256, 256), row = Of(np.float64, 256), column = Of(np.float64, 256, 1), one = Of(np.float64, 1), k = NDArray.Scalar(1.5), cube = Of(np.float64, 8, 32, 32), page = Of(np.float64, 32, 32);
            NDArray small = Of(np.float64, 3, 4), few = Of(np.float64, 4);
            using var scope = new AssertionScope();
            foreach (var (what, tree, parts) in new (string, NDExpr, int)[]
                     {
                         ("m * exp(row)", (NDExpr)m * NDExpr.Exp(row), 1), ("sin(row) * cos(column)", NDExpr.Sin(row) * NDExpr.Cos(column), 2), ("(m - row) / sqrt(column + eps)", ((NDExpr)m - row) / NDExpr.Sqrt((NDExpr)column + 1e-5), 1),
                         ("sum(m * exp(row))", NDExpr.Sum((NDExpr)m * NDExpr.Exp(row)), 1), ("m * (row * 2 + 1)", (NDExpr)m * ((NDExpr)row * 2 + 1), 1), ("m * exp(one)", (NDExpr)m * NDExpr.Exp(one), 1),
                         ("exp(row) + sqrt(exp(row)) * m", NDExpr.Exp(row) + NDExpr.Sqrt(NDExpr.Exp(row)) * m, 2), ("exp(row + column)", NDExpr.Exp((NDExpr)row + column), -1), ("m * exp(row + column)", (NDExpr)m * NDExpr.Exp((NDExpr)row + column), -1),
                         ("cube * exp(page + row's)", (NDExpr)cube * NDExpr.Exp((NDExpr)page + few["0:1"]), 1), ("m * exp(m)", (NDExpr)m * NDExpr.Exp(m), -1), ("m * exp(k) + row", (NDExpr)m * NDExpr.Exp(k) + row, -1),
                         ("small * exp(few)", (NDExpr)small * NDExpr.Exp(few), -1), ("small + f(few)", (NDExpr)small + NDExpr.Call(Math2.Twice, few), 1), ("average(m, weights: m * exp(row))", NDExpr.Average(m, weights: (NDExpr)m * NDExpr.Exp(row)), 1),
                         ("m * row", (NDExpr)m * row, -1),
                     })
                EvaluatedFirst(tree).Should().Be(parts, "{0}", what);

            // the limit decides nothing but this
            long limit = NDExprRepeats.WorthAnEvaluation;
            try
            {
                NDExprRepeats.WorthAnEvaluation = 0;
                EvaluatedFirst((NDExpr)small * NDExpr.Exp(few)).Should().Be(1, "without a limit");
                NDExprRepeats.WorthAnEvaluation = long.MaxValue;
                EvaluatedFirst((NDExpr)m * NDExpr.Exp(row)).Should().Be(-1, "with one that nothing reaches");
                EvaluatedFirst((NDExpr)small + NDExpr.Call(Math2.Twice, few)).Should().Be(1, "a delegate's calls are visible");
            }
            finally
            {
                NDExprRepeats.WorthAnEvaluation = limit;
            }
        }

        /// <summary>
        ///     np.real of real numbers is the operand itself. Where the operand is repeated, that part is evaluated first, and its value
        ///     is the caller's array: the evaluation reads it and leaves it alone.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for another value than the statements', or for an
        ///     operand that was released.</exception>
        [NDScoped]
        [TestMethod]
        public void APartThatIsAnOperand_StaysTheCallers()
        {
            var big = (np.arange(7 * 1041) % 11 - 5).astype(np.float64).reshape(7, 1041);
            using (new AssertionScope())
                foreach (var dtype in new[] { NPTypeCode.Boolean, NPTypeCode.Half, NPTypeCode.Double, NPTypeCode.Complex })
                    foreach (var shape in new[] { new Shape(1, 1), new Shape(1), new Shape(7, 1), new Shape(1041) })
                    {
                        NDArray small = (np.arange(shape.size) % 3).astype(dtype).reshape(shape);
                        var part = NDExpr.Real(small);
                        for (int round = 0; round < 3; round++)
                        {
                            np.array_equal(np.evaluate(NDExpr.Where((NDExpr)big > 0, part, NDExpr.Exp(part) * 2.0)), np.where(np.greater(big, 0), np.real(small), np.multiply(np.exp(np.real(small)), 2.0)))
                                .Should().BeTrue("{0} {1}, a branch, round {2}", dtype, shape, round);
                            np.array_equal(np.evaluate(NDExpr.Sum((NDExpr)big * part, 1)), np.sum(np.multiply(big, np.real(small)), 1)).Should().BeTrue("{0} {1}, a factor, round {2}", dtype, shape, round);
                            np.array_equal(np.evaluate(NDExpr.FMax(part, big)), np.fmax(np.real(small), big)).Should().BeTrue("{0} {1}, np.fmax, round {2}", dtype, shape, round);
                            np.array_equal(np.evaluate(NDExpr.Var(part)), np.var(np.real(small))).Should().BeTrue("{0} {1}, np.var, round {2}", dtype, shape, round);
                            small.IsDisposed.Should().BeFalse("{0} {1} is the caller's", dtype, shape);
                        }
                    }
        }

        /// <summary>
        ///     Random expressions over a block, a page, rows, columns and numbers have one answer, divided or not: the statements'
        ///     values, dtype and memory order, also with <c>out=</c> over an operand, <c>where=</c>, a requested order, and in
        ///     reductions along any axis.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when a result depends on the
        ///     division.</exception>
        [NDScoped]
        [TestMethod, DoNotParallelize]
        public void DividingACall_NeverShows()
        {
            var random = new System.Random(12);
            NDArray block = Of(np.float64, 6, 30, 40), page = Of(np.float32, 30, 40), row = Of(np.float64, 40), column = Of(np.float64, 30, 1), one = Of(np.float64, 1), k = NDArray.Scalar(0.3), fortran = np.asfortranarray(Of(np.float64, 30, 40)),
                depth = Of(np.float32, 6, 1, 1), mask = np.arange(40) % 3 != 0;
            var leaves = new[] { block, page, row, column, one, k, fortran, depth, row, column };
            (NDExpr Tree, Func<NDArray> Run) Part(int size)
            {
                if (size == 0)
                {
                    var leaf = leaves[random.Next(leaves.Length)];
                    return (leaf, () => leaf);
                }

                int left = random.Next(size), op = random.Next(8);
                var x = Part(left);
                if (op == 0)
                    return (NDExpr.Exp(x.Tree * 0.25), () => np.exp(np.multiply(x.Run(), 0.25)));
                if (op == 1)
                    return (NDExpr.Sqrt(NDExpr.Abs(x.Tree)), () => np.sqrt(np.abs(x.Run())));
                if (op == 2)
                    return (NDExpr.Power(NDExpr.Abs(x.Tree), 1.5), () => np.power(np.abs(x.Run()), 1.5));
                var y = Part(size - 1 - left);
                return op switch
                {
                    3 => (NDExpr.Where(x.Tree > 0.5, x.Tree, y.Tree), () => np.where(np.greater(x.Run(), 0.5), x.Run(), y.Run())),
                    4 => (x.Tree - y.Tree, () => np.subtract(x.Run(), y.Run())),
                    5 => (NDExpr.FMax(x.Tree, y.Tree), () => np.fmax(x.Run(), y.Run())),
                    6 => (x.Tree + y.Tree, () => np.add(x.Run(), y.Run())),
                    _ => (x.Tree * y.Tree, () => np.multiply(x.Run(), y.Run())),
                };
            }

            long limit = NDExprRepeats.WorthAnEvaluation;
            int divided = 0;
            using var scope = new AssertionScope();
            try
            {
                for (int i = 0; i < 160; i++)
                {
                    var (tree, run) = Part(random.Next(1, 9));
                    var expected = run();
                    int axis = random.Next(3);
                    foreach (long worth in new[] { 0, limit, long.MaxValue })
                    {
                        NDExprRepeats.WorthAnEvaluation = worth;
                        Exactly(np.evaluate(tree)).Should().Be(Exactly(expected), "expression {0} at limit {1}", i, worth);
                        NDEvaluateSharedNodeTests.Text(np.evaluate(NDExpr.Sum(tree))).Should().Be(NDEvaluateSharedNodeTests.Text(np.sum(expected)), "the sum of expression {0} at limit {1}", i, worth);
                        if (axis < expected.ndim)
                            NDEvaluateSharedNodeTests.Text(np.evaluate(NDExpr.Mean(tree, axis))).Should().Be(NDEvaluateSharedNodeTests.Text(np.mean(expected, axis)), "the mean of expression {0} along {1} at limit {2}", i, axis, worth);
                    }

                    NDExprRepeats.WorthAnEvaluation = limit;
                    if (tree.GetProgram(null) is { StatementPlan: null, IsParam: var numbers } && numbers?.All(p => p) != true && EvaluatedFirst(tree) > 0)
                        divided++;
                }

                divided.Should().BeGreaterThan(30, "these expressions repeat rows and columns");

                // keywords: they belong to the last statement, and an operand that is written is read before
                NDArray target = Of(np.float64, 256, 256), again = target.copy(), line = target["3"], lines = again["3"];
                np.evaluate((NDExpr)target * NDExpr.Exp(line), @out: target);
                Exactly(target).Should().Be(Exactly(np.multiply(again, np.exp(lines))), "out= over both operands");
                NDArray some = np.zeros(new Shape(30, 40)), plain = np.zeros(new Shape(30, 40));
                np.evaluate((NDExpr)page * NDExpr.Exp(row), @out: some, where: mask);
                np.multiply(page, np.exp(row), @out: plain, where: mask);
                Exactly(some).Should().Be(Exactly(plain), "where= of the last statement");
                np.evaluate((NDExpr)page * NDExpr.Exp(row), order: 'F').Shape.IsFContiguous.Should().BeTrue("order=");
                np.evaluate((NDExpr)page * NDExpr.Exp(row), dtype: np.float32).typecode.Should().Be(NPTypeCode.Single, "dtype=");
            }
            finally
            {
                NDExprRepeats.WorthAnEvaluation = limit;
            }
        }

        /// <summary>
        ///     A call allocates for itself and not for its rows, whatever their memory pattern: 512 rows take as many bytes as 32.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when the rows allocate.</exception>
        /// <remarks>A row beside a repeated element took 40 bytes, the captures of a lambda that only a new pattern
        ///     needs.</remarks>
        [NDScoped]
        [TestMethod, DoNotParallelize]
        public void TheRowsOfACall_AllocateNothing()
        {
            long Bytes(long rows, Func<NDExpr, NDExpr, NDExpr, NDExpr, NDExpr> of)
            {
                NDArray m = Of(np.float64, rows, 24), row = Of(np.float64, 24), column = Of(np.float64, rows, 1), strided = Of(np.float64, rows, 48)[":, ::2"];
                var tree = of(m, row, column, strided);
                np.evaluate(tree).Dispose();
                long least = long.MaxValue;
                for (int i = 0; i < 5; i++)
                {
                    long before = GC.GetAllocatedBytesForCurrentThread();
                    np.evaluate(tree).Dispose();
                    least = System.Math.Min(least, GC.GetAllocatedBytesForCurrentThread() - before);
                }

                return least;
            }

            using var scope = new AssertionScope();
            foreach (var (what, of) in new (string, Func<NDExpr, NDExpr, NDExpr, NDExpr, NDExpr>)[]
                     {
                         ("(m - row) * column", (m, row, column, _) => (m - row) * column), ("m * column + m", (m, _, column, _) => m * column + m), ("strided * column - m", (m, _, column, strided) => strided * column - m),
                         ("m[::-1] beside a row", (m, row, _, _) => m * row + m * m), ("sum((m - row) * column, 1)", (m, row, column, _) => NDExpr.Sum((m - row) * column, 1)), ("max(m * column + m)", (m, _, column, _) => NDExpr.Max(m * column + m)),
                     })
                Bytes(512, of).Should().BeLessThan(Bytes(32, of) + 1024, "{0}: 480 rows more", what);
        }

        /// <summary>
        ///     One kept expression over arrays whose shapes change from call to call, on many threads: each call is divided for its
        ///     own shapes, and a program keeps a bounded number of divisions.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when a call gets another's division.</exception>
        [NDScoped]
        [TestMethod]
        public void OneExpression_OverManyShapes()
        {
            // six factors: which of them are short changes with every call, 63 ways to divide it
            var positions = Enumerable.Range(0, 6).Select(NDExpr.Input).ToArray();
            var tree = positions.Select(p => NDExpr.Exp(p * 0.5)).Aggregate((x, y) => x * y);
            NDArray whole = Of(np.float64, 24, 48), line = Of(np.float64, 48), one = Of(np.float64, 24, 1);
            Parallel.For(0, 63, call =>
            {
                using var scope = NDScope.Open();
                var operands = Enumerable.Range(0, 6).Select(i => (call >> i & 1) == 0 ? whole : i % 2 == 0 ? line : one).ToArray();
                var expected = operands.Select(o => np.exp(np.multiply(o, 0.5))).Aggregate((x, y) => np.multiply(x, y));
                for (int again = 0; again < 3; again++)
                    Exactly(np.evaluate(tree, operands)).Should().Be(Exactly(expected), "short operands {0:X}", call);
            });
        }

        // ---------------------------------------------------------------------
        // Long graphs
        // ---------------------------------------------------------------------

        /// <summary>
        ///     A value that two loops read is evaluated once, in a long graph like in a short one. The planner told 64 loops apart, and
        ///     whatever stood behind them was computed again by every loop that read it.
        /// </summary>
        /// <param name="layers">The length: every layer has two loops, the running total's operand and the layer's result.</param>
        /// <exception cref="Exception">The assertion framework's failure exception when a value is computed twice, or changes.</exception>
        [NDScoped]
        [TestMethod]
        [DataRow(10)]
        [DataRow(150)]
        public void TheValuesOfALongGraph_AreComputedOnce(int layers)
        {
            NDArray x = Of(np.float64, 8, 128), w = Of(np.float64, 8, 128);
            NDExpr h = x;
            var exprs = new NDExpr[layers];
            for (int i = 0; i < layers; i++)
            {
                h = NDExpr.Tanh(NDExpr.CumSum(h, 1) * w);
                exprs[i] = h * h;
            }

            var program = new TupleNode(exprs).GetProgram(null, out var inputs, out _);
            var plan = program.StatementPlanFor(inputs);
            using var scope = new AssertionScope();
            plan.Nodes.Count(Is(UnaryOp.Tanh)).Should().Be(layers - 1, "only its result reads the last layer");
            plan.Nodes.Length.Should().Be(2 * layers - 1, "each running total is a statement, and nothing else is stored");
            var operand = plan.Statements[1].Operands[0];
            operand.IsComputed.Should().BeTrue("it is tanh(total * w)");
            operand.Part.Should().BeSameAs(operand.Part, "the next call finds the operand compiled");

            var results = np.evaluate(exprs);
            NDArray value = x;
            for (int i = 0; i < layers; i++)
            {
                value = np.tanh(np.multiply(np.cumsum(value, axis: 1), w));
                Exactly(results[i]).Should().Be(Exactly(np.multiply(value, value)), "layer {0}", i);
            }
        }

        /// <summary>Twice an array, as a function over the whole of it that notes where its results lie.</summary>
        private sealed class Doubled : NDExprArrayFunction
        {
            private readonly List<long> _places;

            /// <summary>Makes the function.</summary>
            /// <param name="places">Receives the address of every result.</param>
            /// <param name="key">What tells it from another one's: programs keep the first function they meet.</param>
            internal Doubled(List<long> places, string key) : base("doubled", key) => _places = places;

            /// <inheritdoc/>
            internal override NPTypeCode TypeOf(NDExprTypeInfo[] operands) => operands[0].Own;

            /// <inheritdoc/>
            internal override bool TryShapeOver(Shape[] operands, out Shape result)
            {
                result = operands[0];
                return true;
            }

            /// <inheritdoc/>
            internal override unsafe NDArray Run(TensorEngine engine, NDArray[] operands, NDArray @out)
            {
                var result = np.multiply(operands[0], 2);
                _places.Add((long)result.Address);
                return result;
            }

            /// <inheritdoc/>
            internal override void Write(NDExprFormula formula, NDExpr[] operands) => formula.Write("doubled(x)");
        }

        /// <summary>
        ///     The memory of a statement's result serves the next ones as soon as nothing reads the result any more, in one expression and
        ///     among several. Kept to the end of the call, the values between the layers of a network each lay in new memory, which the
        ///     system has to clear and the processor to fetch.
        /// </summary>
        /// <param name="several">Whether another expression reads one of the values in the middle, which therefore stays.</param>
        /// <exception cref="Exception">The assertion framework's failure exception when the results pile up, or change.</exception>
        [NDScoped]
        [TestMethod, DoNotParallelize]
        [DataRow(false)]
        [DataRow(true)]
        public void AResult_IsGivenBackAfterItsLastReader(bool several)
        {
            var places = new List<long>();
            NDArray x = Of(np.float64, 16, 128);
            NDExpr h = x, middle = null;
            for (int i = 0; i < 40; i++)
            {
                h = new ArrayFunctionNode(new Doubled(places, several.ToString()), h * 0.5);
                if (i == 20)
                    middle = h;
            }

            var results = several ? np.evaluate(new[] { h + 1, middle * 3 }) : new[] { np.evaluate(h + 1) };
            using var scope = new AssertionScope();
            places.Should().HaveCount(40);
            // With guard pages every buffer is new memory from the system, which alone decides whether an address comes back.
            if (!SizeBucketedBufferPool.GuardPagesEnabled)
                places.Distinct().Count().Should().BeLessThan(8, "each layer reads the one before it and no other");
            Exactly(results[0]).Should().Be(Exactly(np.add(x, 1)));
            if (several)
                Exactly(results[1]).Should().Be(Exactly(np.multiply(x, 3)));
        }

        /// <summary>
        ///     The plan of a graph takes work in proportion to the graph: four times the layers, four times the work. A copy was made of
        ///     everything below each operand of a statement, and everything below each result was walked again, so that the first evaluation
        ///     of a graph of 14,000 nodes took eight seconds.
        /// </summary>
        /// <param name="stored">Whether every layer has a statement of its own, so that an operand holds one layer and a result all of
        ///     them; else the operand of each statement holds all layers below it.</param>
        /// <exception cref="Exception">The assertion framework's failure exception when the work grows faster than the graph.</exception>
        /// <remarks>Counted in allocated bytes, which a busy machine does not change. On a large stack of its own: the passes over a deep
        ///     graph would move to one in the middle, where this thread does not count.</remarks>
        [NDScoped]
        [TestMethod]
        [DataRow(true)]
        [DataRow(false)]
        public void ThePlanOfALongGraph_TakesWorkInProportion(bool stored)
        {
            NDArray x = Of(np.float64, 8, 128), w = Of(np.float64, 8, 128);
            long Bytes(int layers)
            {
                NDExpr h = x;
                var exprs = new NDExpr[layers];
                for (int i = 0; i < layers; i++)
                {
                    h = NDExpr.Tanh((stored ? NDExpr.CumSum(h, 1) : h) * w);
                    exprs[i] = stored ? h * h : NDExpr.CumSum(h, 1) + 1;
                }

                return NDExprStack.OnLargeStack(() =>
                {
                    long before = GC.GetAllocatedBytesForCurrentThread();
                    var program = new TupleNode(exprs).GetProgram(null, out var inputs, out _);
                    program.StatementPlanFor(inputs);
                    return GC.GetAllocatedBytesForCurrentThread() - before;
                });
            }

            Bytes(20);   // what a first call sets up for all others
            long some = Bytes(100);
            Bytes(400).Should().BeLessThan(6 * some, "of {0:N0} bytes for a quarter of the layers", some);
        }
    }
}
