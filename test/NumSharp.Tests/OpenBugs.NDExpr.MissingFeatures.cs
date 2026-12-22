using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using AwesomeAssertions.Execution;
using Microsoft.CSharp.RuntimeBinder;
using NumSharp.Backends.Iteration;

namespace NumSharp.Tests
{
    public partial class OpenBugsNDExprTests
    {
        // ============================================================================
        //  FINDING 16: what np.evaluate cannot express yet.
        //
        //  Compared by machine, not from memory: NumPy 2.5.4's 106 ufuncs, its other elementwise functions and its reductions
        //  against the NDExpr factories, and every reduction's parameters against its np.* function's.
        //    - A reduction is legal at the root only (plan C2). Standardizing, normalizing, a norm, `where(x > mean(x), ...)`
        //      take two calls and a named temporary.
        //    - Reductions take one axis; np.* take several since NDAxis. None takes dtype, initial, where, mean or correction.
        //    - No node: float_power, ldexp, divmod, modf, frexp (the last three need several outputs, plan C1); nan_to_num,
        //      isreal, iscomplex, isin, sinc, i0, fix; nanvar, nanstd, nanargmax / nanargmin, the median and quantile family;
        //      cumsum, cumprod, diff and shifts (plan C3), take (C4), Complex(re, im) (C7).
        //    - A tree cannot be written with np.* (plan C8), has no << and >>, a compiled handle takes no keyword but out, and
        //      ToString prints the class name (plan C13).
        //  Every function named here exists eagerly in NumSharp, which each test checks first: the gap is the node.
        //  Not pinned: a string front end, threading and a vector twin for a delegate (plan C5), which no NumPy or NumSharp
        //  behaviour defines, and folding of sub-trees that hold only literals, which the JIT already does for the most part
        //  (x * Sin(2.0) takes 1.6 times x * 0.909..., x * Sqrt(2.0) 1.2).
        //  The plan is docs/plans/ndexpr-capabilities.md. The missing warnings are pinned in
        //  test/NumSharp.Tests.Build.Analyzer/NDExprOpenBugsTests.cs.
        // ============================================================================

        /// <summary>
        ///     A reduction can be part of an expression: standardizing an array, dividing by its maximum, its norm, selecting
        ///     what exceeds the mean and centering the rows of a matrix are one call each. Today each raises
        ///     <see cref="NotSupportedException"/> ("needs two np.evaluate calls").
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception while a reduction is refused below the
        ///     root.</exception>
        /// <remarks>Expected values printed by NumPy 2.5.4 for the same formulas; <c>Std</c> and <c>Mean</c> of the first
        ///     are over [1, 2, 3, 4, 5, 9].</remarks>
        [TestMethod, OpenBugs(IssueUrl = "ndexpr-weakspots-2026-12-22-reduction-inside-tree")]
        public void ReductionInsideATree_IsEvaluated()
        {
            using var a = np.array(new double[] { 1, 2, 3, 4, 5, 9 });
            using var b = np.array(new double[,] { { 1, 2, 3 }, { 4, 5, 9 } });
            NDExpr x = a, m = b;
            using (new AssertionScope())
            {
                foreach (var (formula, tree, numPy) in new (string, Func<NDExpr>, double[])[]
                         {
                             ("(x - mean(x)) / std(x)", () => (x - NDExpr.Mean(x)) / NDExpr.Std(x),
                                 new[] { -1.161895003862225, -0.7745966692414834, -0.3872983346207417, 0.0, 0.3872983346207417, 1.9364916731037085 }),
                             ("x / max(x)", () => x / NDExpr.Max(x),
                                 new[] { 0.1111111111111111, 0.2222222222222222, 0.3333333333333333, 0.4444444444444444, 0.5555555555555556, 1.0 }),
                             ("sqrt(sum(square(x)))", () => NDExpr.Sqrt(NDExpr.Sum(NDExpr.Square(x))), new[] { 11.661903789690601 }),
                             ("where(x > mean(x), x, 0)", () => NDExpr.Where(x > NDExpr.Mean(x), x, 0), new double[] { 0, 0, 0, 0, 5, 9 }),
                             ("m - mean(m, axis=1, keepdims=True)", () => m - NDExpr.Mean(m, 1, keepdims: true), new double[] { -1, 0, 1, -2, -1, 3 }),
                         })
                {
                    double[] values = null;
                    Action act = () =>
                    {
                        using var r = np.evaluate(tree());
                        values = r.ToArray<double>();
                    };
                    act.Should().NotThrow("{0} is one expression", formula);
                    values.Should().Equal(numPy, "{0}", formula);
                }
            }
        }

        /// <summary>
        ///     A reduction takes several axes, as np.sum, np.mean and np.max do: <c>Sum(x, { 0, 2 })</c> of a (2, 3, 2) array
        ///     is [14, 22, 30]. Today only one <c>int</c> is accepted, and the comments that call every NumSharp reduction
        ///     single-axis predate <see cref="NDAxis"/>.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception while no overload takes the axes.</exception>
        /// <remarks>The axes are passed as <c>dynamic</c>, so the call compiles today and binds to whatever parameter type the
        ///     feature takes (an <c>int[]</c>, or an <see cref="NDAxis"/> through its conversion). NumPy 2.5.4's
        ///     values.</remarks>
        [TestMethod, OpenBugs(IssueUrl = "ndexpr-weakspots-2026-12-22-several-axes")]
        public void Reduction_TakesSeveralAxes()
        {
            using var flat = np.arange(12.0);
            using var a = flat.reshape(2, 3, 2);
            dynamic outer = new[] { 0, 2 }, leading = new[] { 0, 1 }, trailing = new[] { 1, 2 };
            using (new AssertionScope())
            {
                foreach (var (call, tree, shape, numPy) in new (string, Func<NDExpr>, long[], double[])[]
                         {
                             ("sum(x, axis=(0, 2))", () => NDExpr.Sum(NDExpr.Arr(a), outer), new long[] { 3 }, new double[] { 14, 22, 30 }),
                             ("mean(x, axis=(0, 1))", () => NDExpr.Mean(NDExpr.Arr(a), leading), new long[] { 2 }, new double[] { 5, 6 }),
                             ("max(x, axis=(1, 2), keepdims=True)", () => NDExpr.Max(NDExpr.Arr(a), trailing, true), new long[] { 2, 1, 1 }, new double[] { 5, 11 }),
                         })
                {
                    NDExpr bound = null;
                    try
                    {
                        bound = tree();
                    }
                    catch (RuntimeBinderException e)
                    {
                        e.Message.Split('\n')[0].Should().BeNull("{0} needs an overload that takes the axes", call);
                    }
                    if (bound is null)
                        continue;
                    using var r = np.evaluate(bound);
                    r.shape.Should().Equal(shape, "{0}", call);
                    r.ToArray<double>().Should().Equal(numPy, "{0}", call);
                }
            }
        }

        /// <summary>
        ///     A reduction node takes the keywords of the np.* function it stands for. Today none takes <c>dtype</c>,
        ///     <c>initial</c>, <c>where</c>, <c>mean</c> or <c>correction</c>.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception listing, per function, the keywords its node
        ///     lacks.</exception>
        /// <remarks>The reference is NumSharp's own np.* signature, read by reflection, so the pin follows it. <c>out</c> is
        ///     np.evaluate's own argument, and np.average's <c>returned</c> asks for a second output.</remarks>
        [TestMethod, OpenBugs(IssueUrl = "ndexpr-weakspots-2026-12-22-reduction-keywords")]
        public void ReductionNode_TakesTheKeywordsOfItsFunction()
        {
            static HashSet<string> Parameters(Type type, string name)
                => type.GetMethods(BindingFlags.Public | BindingFlags.Static).Where(m => m.Name == name)
                    .SelectMany(m => m.GetParameters()).Select(p => p.Name).ToHashSet();

            var lacking = new List<string>();
            foreach (var (function, factory) in new[]
                     {
                         ("sum", "Sum"), ("prod", "Prod"), ("min", "Min"), ("max", "Max"), ("mean", "Mean"), ("var", "Var"), ("std", "Std"),
                         ("ptp", "Ptp"), ("any", "Any"), ("all", "All"), ("count_nonzero", "CountNonzero"), ("argmax", "ArgMax"),
                         ("nansum", "NanSum"), ("nanprod", "NanProd"), ("nanmean", "NanMean"), ("nanmin", "NanMin"), ("nanmax", "NanMax"),
                     })
            {
                var node = Parameters(typeof(NDExpr), factory);
                node.Should().Contain("axis", "the control: NDExpr.{0} is found", factory);
                var missing = Parameters(typeof(np), function).Except(node).Except(new[] { "a", "x", "out" }).ToArray();
                if (missing.Length > 0)
                    lacking.Add($"{factory}: {string.Join(", ", missing)}");
            }
            string.Join("; ", lacking).Should().BeEmpty("each node should take what its np.* function takes");
        }

        /// <summary>
        ///     Every elementwise function NumSharp has can be a node. Missing today: float_power, ldexp, divmod, modf, frexp,
        ///     nan_to_num, isreal, iscomplex, isin, sinc, i0 and fix.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception listing the functions without a
        ///     node.</exception>
        /// <remarks>
        ///     NumPy 2.5.4 has 106 ufuncs; the others without a node are the linear-algebra gufuncs and isnat. A factory counts
        ///     when its name is the function's without underscores, whatever its case; the plan's name for divmod's pair of
        ///     roots, <c>DivmodRoots</c>, counts too.
        /// </remarks>
        [TestMethod, OpenBugs(IssueUrl = "ndexpr-weakspots-2026-12-22-missing-elementwise-nodes")]
        public void EveryElementwiseFunction_HasANode()
            => FunctionsWithoutANode("exp2", "float_power", "ldexp", "divmod", "modf", "frexp", "nan_to_num", "isreal", "iscomplex", "isin",
                "sinc", "i0", "fix").Should().BeEmpty("a formula that uses one of these cannot be fused");

        /// <summary>
        ///     Every reduction and running total NumSharp has can be a node. Missing today: nanvar, nanstd, nanargmax,
        ///     nanargmin, the median and quantile family, cumsum, cumprod, diff and take.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception listing the functions without a
        ///     node.</exception>
        /// <remarks><c>nansum</c> is the control. The running totals carry state along an axis (plan C3) and take gathers from a
        ///     table (C4): each needs an engine part of its own, not only a factory.</remarks>
        [TestMethod, OpenBugs(IssueUrl = "ndexpr-weakspots-2026-12-22-missing-reduction-nodes")]
        public void EveryReductionAndScan_HasANode()
            => FunctionsWithoutANode("nansum", "nanvar", "nanstd", "nanargmax", "nanargmin", "median", "nanmedian", "percentile",
                "nanpercentile", "quantile", "nanquantile", "cumsum", "cumprod", "diff", "take").Should().BeEmpty(
                "the expression under one of these is computed into a temporary first");

        /// <summary>
        ///     One call can evaluate several expressions in one pass: <c>np.evaluate(NDExpr[] roots, NDArray[] outs)</c>, the
        ///     planned form. Today an optimizer step that updates two moments and the weights is three passes over the same
        ///     arrays, and divmod, modf and frexp cannot be nodes at all.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception while no overload takes several
        ///     roots.</exception>
        /// <remarks>Plan item C1 (docs/plans/ndexpr-capabilities.md, section 2), which measured 1.6 to 1.7 times for an AdamW
        ///     step. The tuple sugar would satisfy this pin too: it asks for any overload whose first two parameters are
        ///     trees, or whose first is an array of trees.</remarks>
        [TestMethod, OpenBugs(IssueUrl = "ndexpr-weakspots-2026-12-22-several-roots")]
        public void SeveralExpressions_AreEvaluatedInOneCall()
        {
            typeof(np).GetMethods(BindingFlags.Public | BindingFlags.Static).Where(m => m.Name == "evaluate").Any(m =>
            {
                var types = m.GetParameters().Select(p => p.ParameterType).ToArray();
                return types[0] == typeof(NDExpr[]) || types.Length > 1 && types[0] == typeof(NDExpr) && types[1] == typeof(NDExpr);
            }).Should().BeTrue("np.evaluate should take several roots");
        }

        /// <summary>
        ///     A tree can be written with NumPy's names: <c>np.sqrt(np.square(x) + np.square(y))</c> over an expression
        ///     builds the expression. Today np.* take arrays only, and a formula has to be respelled with the factories.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception while np.* do not take an
        ///     expression.</exception>
        /// <remarks>Plan item C8. The operand is <c>dynamic</c>, so the test compiles today; the runtime binder reports the
        ///     missing overload. The hypotenuses of (3, 4) and (6, 8) are 5 and 10.</remarks>
        [TestMethod, OpenBugs(IssueUrl = "ndexpr-weakspots-2026-12-22-np-functions-over-expressions")]
        public void NpFunctions_BuildATreeFromAnExpression()
        {
            using var a = np.array(new double[] { 3, 6 });
            using var b = np.array(new double[] { 4, 8 });
            dynamic x = (NDExpr)a, y = (NDExpr)b;
            BoundValues<double>("np.sqrt(np.square(x) + np.square(y))", () => np.sqrt(np.square(x) + np.square(y)))
                .Should().Equal(new double[] { 5, 10 }, "the formula is NumPy's, only x and y are expressions");
        }

        /// <summary>
        ///     <c>x &lt;&lt; 2</c> and <c>x &gt;&gt; 1</c> build shift nodes, as in NumPy. Today neither operator exists, on an
        ///     expression or on an array (only on <see cref="NDMatrix"/>), so <c>NDExpr.LeftShift</c> has to be spelled.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception while the operators are missing.</exception>
        /// <remarks>C# 11 lifted the rule that a shift's right operand is an <c>int</c>, so both operands can be
        ///     expressions. NumPy 2.5.4: <c>np.array([1, 2, 12]) &lt;&lt; 2</c> is [4, 8, 48].</remarks>
        [TestMethod, OpenBugs(IssueUrl = "ndexpr-weakspots-2026-12-22-shift-operators")]
        public void ShiftOperators_BuildShiftNodes()
        {
            using var a = np.array(new[] { 1, 2, 12 });
            dynamic x = (NDExpr)a;
            using (new AssertionScope())
            {
                BoundValues<int>("NDExpr.LeftShift(x, 2), the control", () => NDExpr.LeftShift(a, 2)).Should().Equal(new[] { 4, 8, 48 }, "np.left_shift(a, 2)");
                BoundValues<int>("x << 2", () => x << 2).Should().Equal(new[] { 4, 8, 48 }, "a << 2");
                BoundValues<int>("x >> 1", () => x >> 1).Should().Equal(new[] { 0, 1, 6 }, "a >> 1");
            }
        }

        /// <summary>
        ///     The nodes the plan designs beyond NumPy's vocabulary exist: <c>Complex(re, im)</c>, <c>Shift</c> (a neighbour
        ///     element, for stencils) and <c>Scan</c> (a recurrence such as a running average).
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception listing the missing factories.</exception>
        /// <remarks>docs/plans/ndexpr-capabilities.md, items C7 and C3, which give their signatures and semantics. Asked by
        ///     name only: the test records that they are open, the plan says what they must do.</remarks>
        [TestMethod, OpenBugs(IssueUrl = "ndexpr-weakspots-2026-12-22-planned-nodes")]
        public void PlannedNodes_Exist()
        {
            var factories = typeof(NDExpr).GetMethods(BindingFlags.Public | BindingFlags.Static).Select(m => m.Name).ToHashSet();
            factories.Should().Contain("Where", "the control");
            string.Join(", ", new[] { "Complex", "Shift", "Scan" }.Where(name => !factories.Contains(name))).Should().BeEmpty(
                "the plan's factories are not there yet");
        }

        /// <summary>
        ///     A compiled handle takes np.evaluate's keywords: <c>where</c>, <c>dtype</c>, <c>casting</c> and <c>order</c>.
        ///     Today its two <c>Evaluate</c> overloads take the operands and <c>out</c>, so a masked update cannot use the form
        ///     the docs recommend for a hot loop.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception listing the keywords the handle
        ///     lacks.</exception>
        /// <remarks>Read by reflection from np.evaluate's own signature, so the pin follows it.</remarks>
        [TestMethod, OpenBugs(IssueUrl = "ndexpr-weakspots-2026-12-22-handle-keywords")]
        public void CompiledHandle_TakesTheKeywordsOfEvaluate()
        {
            var handle = typeof(CompiledExpression).GetMethods().Where(m => m.Name == "Evaluate").SelectMany(m => m.GetParameters()).Select(p => p.Name).ToHashSet();
            var evaluate = typeof(np).GetMethods().Where(m => m.Name == "evaluate").SelectMany(m => m.GetParameters()).Select(p => p.Name).Distinct();
            handle.Should().Contain("out", "the control");
            string.Join(", ", evaluate.Except(handle).Except(new[] { "expr", "operands" })).Should().BeEmpty(
                "a handle evaluates the same expression with the same options");
        }

        /// <summary>
        ///     An expression prints its formula, so a debugger, a log line and an exception can show what was built. Today
        ///     <c>ToString</c> is the class name, "NumSharp.Backends.Iteration.BinaryNode".
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception while the text is the class name.</exception>
        /// <remarks>The plan's rendering is <c>(in0 * in1) + 2.5</c> and <c>Sum(exp(in0 - ...), axis=1)</c>; the test asks only
        ///     for the operator, the literal and the function's name, not for a layout.</remarks>
        [TestMethod, OpenBugs(IssueUrl = "ndexpr-weakspots-2026-12-22-tostring")]
        public void Expression_PrintsItsFormula()
        {
            using var a = np.array(new double[] { 1, 2 });
            using var b = np.array(new double[] { 3, 4 });
            string formula = ((NDExpr)a * b + 2.5).ToString(), reduction = NDExpr.Sum(NDExpr.Exp(a), 0).ToString();
            using (new AssertionScope())
            {
                formula.Should().NotStartWith("NumSharp.", "a class name says nothing about the formula");
                formula.Should().Contain("2.5", "the literal is part of it").And.Contain("*", "and so is the operator");
                reduction.ToLowerInvariant().Should().Contain("sum", "a reduction names itself").And.Contain("exp", "and what it reduces");
            }
        }

        /// <summary>
        ///     The functions of a list that NumSharp has and NDExpr has no factory for.
        /// </summary>
        /// <param name="control">A function whose node exists: proof that the comparison finds factories.</param>
        /// <param name="functions">np.* names.</param>
        /// <returns>The names without a node, separated by commas; empty when there is none.</returns>
        /// <remarks>Asserts that np.* itself has every name, so a typing error cannot read as a gap.</remarks>
        private static string FunctionsWithoutANode(string control, params string[] functions)
        {
            var np_ = typeof(np).GetMethods(BindingFlags.Public | BindingFlags.Static).Select(m => m.Name).ToHashSet();
            var factories = typeof(NDExpr).GetMethods(BindingFlags.Public | BindingFlags.Static).Select(m => m.Name).Distinct().ToArray();
            bool HasNode(string function)
            {
                // Whole names only: "isin" is not IsInf, and "median" is not Median3.
                string name = function.Replace("_", "");
                return factories.Any(f => f.Equals(name, StringComparison.OrdinalIgnoreCase)
                                          || f.Equals(name + "Roots", StringComparison.OrdinalIgnoreCase));
            }

            HasNode(control).Should().BeTrue("the control: np.{0} has a node", control);
            functions.Where(f => !np_.Contains(f)).Should().BeEmpty("every function listed exists eagerly");
            return string.Join(", ", functions.Where(f => !HasNode(f)));
        }
    }
}
