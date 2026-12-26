using System;
using System.Collections.Generic;
using System.Linq;
using AwesomeAssertions.Execution;
using NumSharp.Backends.Iteration;

namespace NumSharp.Tests.Backends.Iterators
{
    /// <summary>
    ///     What an expression computes of a value that is not chosen. NumPy computes both arguments of <c>np.where</c>, every choice of
    ///     <c>np.select</c> and every statement before a masked one for all elements, so an exception or a call in a branch that an
    ///     element does not take happens in the expression as well.
    /// </summary>
    /// <remarks>The answers were printed by NumPy 2.5.4 over <c>b = np.array([2, 3, 4])</c>, <c>e = np.array([1, -1, 2])</c> and
    ///     <c>a = np.array([1., 2., 3.])</c>. The random expressions are held to NumSharp's own statements, which the oracle holds to
    ///     NumPy.</remarks>
    [TestClass]
    public class NDEvaluateBranchTests
    {
        /// <summary>NumPy's refusal of an integer power, which it raises for one element of a whole array.</summary>
        private const string NegativePower = "ValueError: Integers to negative integer powers are not allowed.";

        /// <summary>The plan's own kernels, one that computes element by element, and one kernel for each way the nodes go.</summary>
        private static readonly NDExprKernels[] EveryWay = { NDExprKernels.Planned, NDExprKernels.ByElement, NDExprKernels.Divided };

        /// <summary>A result as one line: dtype, shape and bytes.</summary>
        /// <param name="r">The array.</param>
        /// <returns>The line.</returns>
        private static string Text(NDArray r) => NDEvaluateSharedNodeTests.Text(r);

        /// <summary>A call's answer: its result as <see cref="Text"/>, or its error.</summary>
        /// <param name="call">The call.</param>
        /// <returns>The line.</returns>
        private static string Outcome(Func<NDArray> call)
        {
            try
            {
                return Text(call());
            }
            catch (Exception e)
            {
                return $"{e.GetType().Name}: {e.Message}";
            }
        }

        // ---------------------------------------------------------------------
        // A value that raises
        // ---------------------------------------------------------------------

        /// <summary>
        ///     An integer to a negative power raises in a branch that its element does not take: under np.where, np.select and every
        ///     other name of np.where, nested, inside a reduction, among 0-d operands, which are computed before the loop, and in a
        ///     tree of several kernels. An exponent that is chosen before the power keeps it from raising.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a refusal that is not NumPy's, or that is
        ///     missing.</exception>
        [NDScoped]
        [TestMethod]
        public void AValueThatIsNotChosen_RaisesAllTheSame()
        {
            NDArray b = np.array(new[] { 2L, 3L, 4L }), e = np.array(new[] { 1L, -1L, 2L }), some = np.array(new[] { true, false, true });
            NDArray all = np.array(new[] { true, true, true }), none = np.array(new[] { false, false, false }), five = np.array(5L), two = np.array(2L);
            NDExpr Power() => NDExpr.Power(b, e);
            NDExpr Long(NDExpr branch)
            {
                for (int i = 0; i < 150; i++)
                    branch = branch + b;
                return branch;
            }

            using var scope = new AssertionScope();
            foreach (var kernels in EveryWay)
                foreach (var (formula, tree, expected) in new (string, Func<NDExpr>, NDArray)[]
                         {
                             ("where(T, b, b ** e)", () => NDExpr.Where(all, b, Power()), null),
                             ("where(c, b ** e, b)", () => NDExpr.Where(some, Power(), b), null),
                             ("where(e >= 0, b ** 2, 0)", () => NDExpr.Where((NDExpr)e >= 0, NDExpr.Power(b, 2), 0), np.array(new[] { 4L, 0, 16 })),
                             ("where(e >= 0, b ** where(e >= 0, e, 0), 0)", () => NDExpr.Where((NDExpr)e >= 0, NDExpr.Power(b, NDExpr.Where((NDExpr)e >= 0, e, 0)), 0), np.array(new[] { 2L, 0, 16 })),
                             ("1 + where(T, b, b ** e * 2)", () => 1 + NDExpr.Where(all, b, Power() * 2), null),
                             ("where(T, b, where(N, b ** e, b))", () => NDExpr.Where(all, b, NDExpr.Where(none, Power(), b)), null),
                             ("select([e < 0, e >= 0], [0, b ** e], 0)", () => NDExpr.Select(new[] { (NDExpr)e < 0, (NDExpr)e >= 0 }, new[] { 0, Power() }, 0), null),
                             ("select([e < 0, e >= 0], [0, b ** |e|], 0)", () => NDExpr.Select(new[] { (NDExpr)e < 0, (NDExpr)e >= 0 }, new[] { 0, NDExpr.Power(b, NDExpr.Abs(e)) }, 0), np.array(new[] { 2L, 0, 16 })),
                             ("sum(where(e >= 0, b ** e, 0))", () => NDExpr.Sum(NDExpr.Where((NDExpr)e >= 0, Power(), 0)), null),
                             ("b + where(5 > 9, 2 ** -1, 3)", () => b + NDExpr.Where((NDExpr)five > 9, NDExpr.Power(two, np.array(-1L)), 3), null),
                             ("b + where(5 > 9, 2 ** 4, 3)", () => b + NDExpr.Where((NDExpr)five > 9, NDExpr.Power(two, np.array(4L)), 3), np.array(new[] { 5L, 6, 7 })),
                             ("If", () => NDExpr.If((NDExpr)e >= 0, Power(), 0), null),
                             ("IfNot", () => NDExpr.IfNot((NDExpr)e < 0, Power(), 0), null),
                             ("When", () => NDExpr.When((NDExpr)e >= 0, Power()), null),
                             ("Unless", () => NDExpr.Unless((NDExpr)e < 0, Power()), null),
                             ("Switch", () => NDExpr.Switch(0, ((NDExpr)e < 0, 1), ((NDExpr)e >= 0, Power())), null),
                             ("Mux", () => NDExpr.Mux((NDExpr)e + 1, b, Power(), 7), null),
                             ("where(c, b ** e + b + ..., b)", () => NDExpr.Where(some, Long(Power()), b), null),
                             ("where(c, b ** |e| + b + ..., b)", () => NDExpr.Where(some, Long(NDExpr.Power(b, NDExpr.Abs(e))), b), np.array(new[] { 302L, 3, 616 })),
                         })
                    NDEvaluateRouteTests.With(kernels, () => Outcome(() => np.evaluate(tree()))).Should().Be(expected is null ? NegativePower : Text(expected), "{0}, {1}", formula, kernels);
        }

        /// <summary>
        ///     Several expressions in one call: the one with a power that raises in a branch refuses the call, after the ones before it, and
        ///     a bound that np.clip drops for the dtype of its values does not stand in the way of the question.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for another result or refusal.</exception>
        /// <remarks>Such a bound has no dtype. Whether an expression may raise was asked of it all the same, which ended the call with a
        ///     <see cref="KeyNotFoundException"/> that named the bound.</remarks>
        [NDScoped]
        [TestMethod]
        public void SeveralExpressions_WithABranchThatRaises_OrABoundThatIsDropped()
        {
            NDArray b = np.array(new[] { 2L, 3L, 4L }), e = np.array(new[] { 1L, -1L, 2L }), bytes = np.array(new byte[] { 7, 50, 200 });
            using var scope = new AssertionScope();
            Outcome(() => np.stack(np.evaluate(new[] { (NDExpr)b * 2, NDExpr.Where((NDExpr)e >= 0, NDExpr.Power(b, e), 0) }))).Should().Be(NegativePower);
            Outcome(() => np.stack(np.evaluate(new[] { (NDExpr)b * 2, NDExpr.Where((NDExpr)e >= 0, NDExpr.Power(b, 2), 0) }))).Should().Be(Text(np.array(new[,] { { 4L, 6, 8 }, { 4, 0, 16 } })));

            // np.clip(u8, -300, 40): -300 is below every byte, so it cannot clip one.
            foreach (var (what, lower, upper, clipped) in new (string, NDExpr, NDExpr, byte[])[]
                     {
                         ("a lower bound", -300, 40, new byte[] { 7, 40, 40 }), ("an upper bound", 10, 1000, new byte[] { 10, 50, 200 }), ("both", -300, 1000, new byte[] { 7, 50, 200 }),
                     })
            {
                var results = np.evaluate(new[] { NDExpr.Clip(bytes, lower, upper), (NDExpr)bytes + 1, NDExpr.Where((NDExpr)bytes > 9, NDExpr.Clip(bytes, lower, upper), 0) });
                Text(results[0]).Should().Be(Text(np.array(clipped)), "{0} is dropped", what);
                Text(results[1]).Should().Be(Text(np.array(new byte[] { 8, 51, 201 })), "beside {0}", what);
                Text(results[2]).Should().Be(Text(np.array(clipped.Select((v, i) => i == 0 ? (byte)0 : v).ToArray())), "{0} is dropped in a branch", what);
            }
        }

        // ---------------------------------------------------------------------
        // A function of the caller
        // ---------------------------------------------------------------------

        /// <summary>
        ///     A function in a branch, in a choice or in the condition is called for every element, whatever is chosen, and for one element
        ///     in the order of NumPy's statements.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for another value or other calls.</exception>
        [NDScoped]
        [TestMethod]
        public void AFunctionInABranch_IsCalledForEveryElement()
        {
            var seen = new List<double>();
            Func<double, double> tenfold = v => { seen.Add(v); return v * 10; }, hundredfold = v => { seen.Add(-v); return v * 100; };
            NDExpr F(NDExpr x) => NDExpr.Call(tenfold, x);
            NDExpr G(NDExpr x) => NDExpr.Call(hundredfold, x);
            NDArray a = np.array(new[] { 1.0, 2, 3 });
            double[] once = { 1, 2, 3 }, both = { -3, -2, -1, 1, 2, 3 };

            using var scope = new AssertionScope();
            foreach (var kernels in EveryWay)
            {
                foreach (var (formula, tree, values, calls) in new (string, Func<NDExpr>, double[], double[])[]
                         {
                             ("where(a > 1, f(a), a)", () => NDExpr.Where((NDExpr)a > 1, F(a), a), new double[] { 1, 20, 30 }, once),
                             ("where(a > 1, a, f(a))", () => NDExpr.Where((NDExpr)a > 1, a, F(a)), new double[] { 10, 2, 3 }, once),
                             ("where(a > 1, f(a), g(a))", () => NDExpr.Where((NDExpr)a > 1, F(a), G(a)), new double[] { 100, 20, 30 }, both),
                             ("where(a > 1, where(a > 2, f(a), a), a)", () => NDExpr.Where((NDExpr)a > 1, NDExpr.Where((NDExpr)a > 2, F(a), a), a), new double[] { 1, 2, 30 }, once),
                             ("where(f(a) > 15, g(a), a)", () => NDExpr.Where(F(a) > 15, G(a), a), new double[] { 1, 200, 300 }, both),
                             ("select([a < 2, a < 3], [f(a), g(a)], 0)", () => NDExpr.Select(new[] { (NDExpr)a < 2, (NDExpr)a < 3 }, new[] { F(a), G(a) }, 0), new double[] { 10, 200, 0 }, both),
                             ("sum(where(a > 1, f(a), 0))", () => NDExpr.Sum(NDExpr.Where((NDExpr)a > 1, F(a), 0)), new double[] { 50 }, once),
                             ("If(a > 1, f(a), g(a))", () => NDExpr.If((NDExpr)a > 1, F(a), G(a)), new double[] { 100, 20, 30 }, both),
                             ("NanTo(a, f(a))", () => NDExpr.NanTo(a, F(a)), new double[] { 1, 2, 3 }, once),
                             ("Coalesce(a, f(a))", () => NDExpr.Coalesce(a, F(a)), new double[] { 1, 2, 3 }, once),
                             ("Threshold(a, 2, f(a))", () => NDExpr.Threshold(a, 2.0, F(a)), new double[] { 10, 20, 3 }, once),
                         })
                {
                    seen.Clear();
                    NDEvaluateRouteTests.With(kernels, () => np.evaluate(tree())).ToArray<double>().Should().Equal(values, "{0}, {1}", formula, kernels);
                    seen.OrderBy(v => v).Should().Equal(calls, "{0}, {1}", formula, kernels);
                }

                seen.Clear();
                NDExpr one = np.array(new[] { 1.0 }), other = np.array(new[] { 2.0 }), third = np.array(new[] { 3.0 });
                NDEvaluateRouteTests.With(kernels, () => np.evaluate(NDExpr.Where(F(one) > 0, G(other), F(third)))).ToArray<double>().Should().Equal(200);
                seen.Should().Equal(new double[] { 1, -2, 3 }, "the condition, the first value, the second, {0}", kernels);
            }
        }

        // ---------------------------------------------------------------------
        // where= of the call
        // ---------------------------------------------------------------------

        /// <summary>
        ///     The mask of a call belongs to the last operation: <c>np.add(np.power(b, e), 1, where=c)</c>. The power before it raises for an
        ///     element that is not selected and a function before it is called for one; the last operation computes the selected
        ///     elements and no other.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for another value, refusal or call.</exception>
        [NDScoped]
        [TestMethod]
        public void AMask_IsTheLastOperationsAlone()
        {
            var seen = new List<double>();
            Func<double, double> tenfold = v => { seen.Add(v); return v * 10; }, hundredfold = v => { seen.Add(-v); return v * 100; };
            NDExpr F(NDExpr x) => NDExpr.Call(tenfold, x);
            NDExpr G(NDExpr x) => NDExpr.Call(hundredfold, x);
            NDArray b = np.array(new[] { 2L, 3L, 4L }), e = np.array(new[] { 1L, -1L, 2L }), a = np.array(new[] { 1.0, 2, 3 }), c = np.array(new[] { true, false, true });
            NDArray Masked(NDExpr tree, NDArray target)
            {
                seen.Clear();
                return np.evaluate(tree, @out: target, where: c);
            }

            NDArray Nines() => np.full(new Shape(3), 9L);
            NDArray Sevens() => np.full(new Shape(3), -7.0);
            using var scope = new AssertionScope();
            Outcome(() => Masked(NDExpr.Power(b, e), Nines())).Should().Be(Text(np.array(new[] { 2L, 9, 16 })), "the power is the last operation");
            Outcome(() => Masked(NDExpr.Power(b, e) + 1, Nines())).Should().Be(NegativePower);
            Outcome(() => Masked(NDExpr.Power(b, NDExpr.Abs(e)) + 1, Nines())).Should().Be(Text(np.array(new[] { 3L, 9, 17 })));
            Outcome(() => Masked(NDExpr.Where((NDExpr)e >= 0, NDExpr.Power(b, e), 0) + 1, Nines())).Should().Be(NegativePower);

            Outcome(() => Masked(F(a) + 1, Sevens())).Should().Be(Text(np.array(new[] { 11.0, -7, 31 })));
            seen.Should().Equal(1, 2, 3);
            Outcome(() => Masked(NDExpr.Sqrt(NDExpr.Sqrt(F(a)) + G(a)), Sevens())).Should().Be(Text(np.where(c, np.sqrt(np.sqrt(a * 10) + a * 100), -7.0)));
            seen.OrderBy(v => v).Should().Equal(-3, -2, -1, 1, 2, 3);
            Outcome(() => Masked(F(a), Sevens())).Should().Be(Text(np.array(new[] { 10.0, -7, 30 })), "the call is the last operation");
            seen.Should().Equal(1, 3);
        }

        // ---------------------------------------------------------------------
        // Any expression
        // ---------------------------------------------------------------------

        /// <summary>One operation of a random expression over int64: what it does, and which earlier values it reads.</summary>
        /// <param name="Kind">The operation, below <see cref="Kinds"/>.</param>
        /// <param name="A">A value's number.</param>
        /// <param name="B">Another's.</param>
        /// <param name="C">A third's.</param>
        private readonly record struct Step(int Kind, int A, int B, int C);

        /// <summary>How many kinds of <see cref="Step"/> there are.</summary>
        private const int Kinds = 12;

        /// <summary>
        ///     Random expressions full of choices, of powers of which some raise and of calls, some of them shared: the bytes or the
        ///     refusal of their statements, and one call per element for each call that is written, however the kernels are cut.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for another result, refusal or number of
        ///     calls.</exception>
        [NDScoped]
        [TestMethod]
        public void RandomExpressions_RaiseAndCallAsTheirStatements()
        {
            var rng = new System.Random(254);
            int refused = 0, computed = 0, calls = 0;
            long Called(long v) { calls++; return v ^ 5; }
            using var scope = new AssertionScope();
            for (int round = 0; round < 300; round++)
            {
                int n = rng.Next(4) switch { 0 => 1, 1 => 7, 2 => 40, _ => 300 };
                bool mayRaise = rng.Next(3) > 0;
                NDArray Leaf(int low, int high) => np.array(Enumerable.Range(0, 2 * n).Select(_ => (long)rng.Next(low, high)).ToArray());
                NDArray Placed(NDArray v) => rng.Next(3) switch { 0 => v[$":{n}"], 1 => v["::2"], _ => v[$"{n - 1}::-1"] };
                // The third holds the exponents: a negative one in a few expressions.
                var leaves = new[] { Placed(Leaf(-6, 7)), Placed(Leaf(-3, 9)), Placed(Leaf(mayRaise && rng.Next(4) == 0 ? -1 : 0, 4)) };
                var steps = new Step[rng.Next(4, 26)];
                for (int i = 0; i < steps.Length; i++)
                {
                    int Any() => rng.Next(3) == 0 ? rng.Next(leaves.Length + i) : System.Math.Max(0, leaves.Length + i - 1 - rng.Next(4));
                    steps[i] = new Step(rng.Next(Kinds), Any(), Any(), Any());
                }

                calls = 0;
                string expected = Outcome(() => Statements(leaves, steps, Called));
                int statementCalls = calls;
                bool isRefused = expected == NegativePower;
                refused += isRefused ? 1 : 0;
                computed += isRefused ? 0 : 1;
                foreach (var kernels in EveryWay)
                {
                    calls = 0;
                    NDEvaluateRouteTests.With(kernels, () => Outcome(() => np.evaluate(Fused(leaves, steps, Called)))).Should().Be(expected, "round {0}, {1} elements, {2}", round, n, kernels);
                    if (!isRefused)
                        calls.Should().Be(statementCalls, "round {0}, {1} elements, {2}", round, n, kernels);
                }
            }

            refused.Should().BeGreaterThan(30, "some expressions raise");
            computed.Should().BeGreaterThan(150, "most do not");
        }

        /// <summary>A random expression as a tree.</summary>
        /// <param name="leaves">Its arrays.</param>
        /// <param name="steps">Its operations; the last one is the root.</param>
        /// <param name="called">The function of its calls.</param>
        /// <returns>The tree, new: one that was evaluated keeps its kernels.</returns>
        private static NDExpr Fused(NDArray[] leaves, Step[] steps, Func<long, long> called)
        {
            var made = leaves.Select(leaf => (NDExpr)leaf).ToList();
            NDExpr exponents = leaves[2];
            foreach (var (kind, first, second, third) in steps)
            {
                NDExpr a = made[first], b = made[second], c = made[third];
                made.Add(kind switch
                {
                    0 => a + b,
                    1 => a * b,
                    2 => a - c,
                    3 => NDExpr.Max(a, b),
                    4 or 5 => NDExpr.Where(a > b, c, a),
                    6 => NDExpr.Where(a > b, NDExpr.Power(a, 2), c),
                    7 => NDExpr.Power(a, exponents),
                    8 => NDExpr.Where(a > b, c, NDExpr.Power(b, exponents)),
                    9 => NDExpr.Call(called, a),
                    10 => NDExpr.Where(a > c, NDExpr.Call(called, b), a),
                    _ => NDExpr.Select(new[] { a > b, b > c }, new[] { c, NDExpr.Power(a, exponents) }, b),
                });
            }

            return made[^1];
        }

        /// <summary>The same expression as NumPy's statements: every value that the last one reads, however far down, for every element,
        ///     once.</summary>
        /// <param name="leaves">Its arrays.</param>
        /// <param name="steps">Its operations.</param>
        /// <param name="called">The function of its calls.</param>
        /// <returns>The last one's value.</returns>
        /// <exception cref="ValueError">An exponent is negative.</exception>
        private static NDArray Statements(NDArray[] leaves, Step[] steps, Func<long, long> called)
        {
            var values = leaves.Select(leaf => new Lazy<NDArray>(() => leaf)).ToList();
            NDArray exponents = leaves[2];
            NDArray Call(NDArray x) => np.array(x.ToArray<long>().Select(called).ToArray());
            foreach (var (kind, first, second, third) in steps)
            {
                Lazy<NDArray> a = values[first], b = values[second], c = values[third];
                values.Add(new Lazy<NDArray>(() => kind switch
                {
                    0 => np.add(a.Value, b.Value),
                    1 => np.multiply(a.Value, b.Value),
                    2 => np.subtract(a.Value, c.Value),
                    3 => np.maximum(a.Value, b.Value),
                    4 or 5 => np.where(np.greater(a.Value, b.Value), c.Value, a.Value),
                    6 => np.where(np.greater(a.Value, b.Value), np.power(a.Value, 2), c.Value),
                    7 => np.power(a.Value, exponents),
                    8 => np.where(np.greater(a.Value, b.Value), c.Value, np.power(b.Value, exponents)),
                    9 => Call(a.Value),
                    10 => np.where(np.greater(a.Value, c.Value), Call(b.Value), a.Value),
                    _ => np.select(new[] { np.greater(a.Value, b.Value), np.greater(b.Value, c.Value) }, new object[] { c.Value, np.power(a.Value, exponents) }, b.Value),
                }));
            }

            return values[^1].Value;
        }
    }
}
