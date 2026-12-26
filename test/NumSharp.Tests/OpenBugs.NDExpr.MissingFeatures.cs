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
        //    - FIXED 2026-12-23: a reduction was legal at the root only (plan C2), so standardizing, normalizing, a norm,
        //      `where(x > mean(x), ...)` took two calls and a named temporary (NDExpr.Statements.cs, NDEvaluateInnerReductionTests).
        //    - FIXED 2026-12-22: reductions took one axis, and none of dtype, initial, where, mean and correction. Every factory
        //      has its function's whole signature now, less out= (NDExpr.Reductions.cs, NDEvaluateReductionKeywordTests).
        //    - FIXED 2026-12-23: no node had nanvar, nanstd, nanargmax / nanargmin, the median and quantile family, cumsum, cumprod,
        //      diff and take (NDExpr.Reductions.cs, NDExpr.Scans.cs, NDExpr.Quantiles.cs, NDExpr.ArrayFunctions.cs,
        //      NDEvaluateArrayFunctionTests).
        //    - FIXED 2026-12-23: nothing could read a neighbour or the result before (plan C3), so a stencil was slices worked out by
        //      hand and a running average a loop in C# (NDExpr.Shifts.cs, NDExpr.Recurrences.cs, NDEvaluateShiftTests,
        //      NDEvaluateRecurrenceTests).
        //    - FIXED 2026-12-23: nor had float_power, ldexp, divmod, modf, frexp, nan_to_num, isreal, iscomplex, isin, sinc, i0, fix
        //      and the plan's Complex(re, im) (C7) (NDExpr.Functions.cs, NDExpr.ArrayFunctions.cs, NDEvaluateFunctionTests).
        //    - FIXED 2026-12-23: one call took one expression (plan C1), so an optimizer step was three passes over its arrays
        //      (NDExpr.Tuple.cs, NDEvaluateTupleTests).
        //    - FIXED 2026-12-23: a tree could not be written with np.* (plan C8). Every function that has a node takes an expression
        //      (APIs/np.expressions.cs, NDExprNpFunctionTests).
        //    - FIXED 2026-12-22/23: there was no << and >>, ToString printed the class name (NDExpr.Formula.cs), and a compiled
        //      handle took no keyword but out.
        //  Every function named here exists eagerly in NumSharp, which each test checks first: the gap is the node.
        //  Not pinned: a string front end, threading and a vector twin for a delegate (plan C5), which no NumPy or NumSharp
        //  behaviour defines, and folding of sub-trees that hold only literals, which the JIT already does for the most part
        //  (x * Sin(2.0) takes 1.6 times x * 0.909..., x * Sqrt(2.0) 1.2).
        //  The plan is docs/plans/ndexpr-capabilities.md. The missing warning about a forgotten cast is NDW032 since 2026-12-23
        //  (test/NumSharp.Tests.Build.Analyzer/NDExprOpenBugsTests.cs, EagerOperandTests).
        // ============================================================================

        /// <summary>
        ///     Regression pin (fixed 2026-12-23): a reduction can be part of an expression: standardizing an array, dividing by its
        ///     maximum, its norm, selecting what exceeds the mean and centering the rows of a matrix are one call each. Each raised
        ///     <see cref="NotSupportedException"/> ("needs two np.evaluate calls").
        /// </summary>
        /// <remarks>Expected values printed by NumPy 2.5.4 for the same formulas; <c>Std</c> and <c>Mean</c> of the first
        ///     are over [1, 2, 3, 4, 5, 9]. Every dtype and layout: <c>NDEvaluateInnerReductionTests</c>; random expressions against
        ///     NumPy: the oracle's <c>evaluate_statements.jsonl</c>, block S2.</remarks>
        [TestMethod]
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
        ///     Regression pin (fixed 2026-12-22): a reduction takes several axes, as np.sum, np.mean and np.max do:
        ///     <c>Sum(x, { 0, 2 })</c> of a (2, 3, 2) array is [14, 22, 30]. Only one <c>int</c> was accepted.
        /// </summary>
        /// <remarks>The axes are passed as <c>dynamic</c>: the runtime binder repeats the compiler's overload resolution over the
        ///     <c>int[]</c> and <see cref="NDAxis"/> forms. NumPy 2.5.4's values.</remarks>
        [TestMethod]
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
        ///     Regression pin (fixed 2026-12-22): a reduction node takes the keywords of the np.* function it stands for. None took
        ///     <c>dtype</c>, <c>initial</c>, <c>where</c>, <c>mean</c> or <c>correction</c>.
        /// </summary>
        /// <remarks>The reference is NumSharp's own np.* signature, read by reflection, so the pin follows it. <c>out</c> is
        ///     np.evaluate's own argument. Order, defaults and overloads:
        ///     <c>NDEvaluateReductionKeywordTests.EveryFactory_HasItsFunctionsSignature</c>.</remarks>
        [TestMethod]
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
        ///     Regression pin (fixed 2026-12-23): every elementwise function NumSharp has can be a node. Missing were float_power,
        ///     ldexp, divmod, modf, frexp, nan_to_num, isreal, iscomplex, isin, sinc, i0 and fix.
        /// </summary>
        /// <remarks>
        ///     NumPy 2.5.4 has 106 ufuncs; the others without a node are the linear-algebra gufuncs and isnat. A factory counts
        ///     when its name is the function's without underscores, whatever its case. What the nodes compute, against NumSharp's
        ///     functions over every dtype and layout: <c>NDEvaluateFunctionTests</c>; against NumPy: the oracle's
        ///     <c>evaluate_statements.jsonl</c>, block S1.
        /// </remarks>
        [TestMethod]
        public void EveryElementwiseFunction_HasANode()
            => FunctionsWithoutANode("exp2", "float_power", "ldexp", "divmod", "modf", "frexp", "nan_to_num", "isreal", "iscomplex", "isin",
                "sinc", "i0", "fix").Should().BeEmpty("a formula that uses one of these cannot be fused");

        /// <summary>
        ///     Regression pin (fixed 2026-12-23): every reduction, running total and difference NumSharp has can be a node, and np.take.
        ///     Missing were nanvar, nanstd, nanargmax, nanargmin, the median and quantile family, cumsum, cumprod, diff and take; with
        ///     them came nancumsum, nancumprod, cumulative_sum, cumulative_prod, ediff1d, trapezoid and unwrap.
        /// </summary>
        /// <remarks><c>nansum</c> is the control. Each is NumPy's function over the computed operand, a statement of the expression:
        ///     what they give, against np.* over every dtype, is held by <c>NDEvaluateArrayFunctionTests</c> and
        ///     <c>NDEvaluateReductionKeywordTests</c>, and against NumPy by the oracle's <c>evaluate_statements.jsonl</c>, block
        ///     S3.</remarks>
        [TestMethod]
        public void EveryReductionAndScan_HasANode()
            => FunctionsWithoutANode("nansum", "nanvar", "nanstd", "nanargmax", "nanargmin", "median", "nanmedian", "percentile",
                "nanpercentile", "quantile", "nanquantile", "cumsum", "cumprod", "nancumsum", "nancumprod", "cumulative_sum", "cumulative_prod",
                "diff", "ediff1d", "trapezoid", "unwrap", "take").Should().BeEmpty("a formula that uses one of these is one expression");

        /// <summary>
        ///     Regression pin (fixed 2026-12-23): one call evaluates several expressions in one pass over their arrays, and in the
        ///     memory of these where that is asked for. An optimizer step that updates two moments and the weights was three passes
        ///     over the same arrays.
        /// </summary>
        /// <remarks>The passes are counted, not timed (<c>NDExpr.TuplePasses</c>). What the results are, against one evaluation
        ///     each, is held by <c>NDEvaluateTupleTests</c>, and against NumPy by the oracle's <c>evaluate_statements.jsonl</c>,
        ///     block S4.</remarks>
        [NDScoped]
        [TestMethod]
        public void SeveralExpressions_AreEvaluatedInOneCall()
        {
            NDArray g = np.array(new[] { 1.0, -2.0, 4.0 }), m = np.array(new[] { 2.0, 0.0, -4.0 }), p = np.array(new[] { 1.0, 1.0, 1.0 });
            int before = NDExpr.TuplePasses;
            var moment = (NDExpr)m * 0.5 + (NDExpr)g * 0.5;
            var results = np.evaluate(new[] { moment, (NDExpr)p - moment * 2.0 }, @out: new[] { m, p });
            (NDExpr.TuplePasses - before).Should().Be(1);
            results.Should().HaveCount(2);
            m.ToArray<double>().Should().Equal(1.5, -1, 0);
            p.ToArray<double>().Should().Equal(-2, 3, 1);
        }

        /// <summary>
        ///     Regression pin (fixed 2026-12-23): a tree can be written with NumPy's names: <c>np.sqrt(np.square(x) + np.square(y))</c>
        ///     over an expression builds the expression. np.* took arrays only, and a formula had to be respelled with the factories.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when np.* do not take an
        ///     expression.</exception>
        /// <remarks>Plan item C8. The operand is <c>dynamic</c>, so the runtime binder chooses the overload here; what the compiler
        ///     chooses is in <c>NDExprNpFunctionTests</c> and <c>NpExpressionResolutionTests</c>. The hypotenuses of (3, 4) and (6, 8)
        ///     are 5 and 10.</remarks>
        [TestMethod]
        public void NpFunctions_BuildATreeFromAnExpression()
        {
            using var a = np.array(new double[] { 3, 6 });
            using var b = np.array(new double[] { 4, 8 });
            dynamic x = (NDExpr)a, y = (NDExpr)b;
            BoundValues<double>("np.sqrt(np.square(x) + np.square(y))", () => np.sqrt(np.square(x) + np.square(y)))
                .Should().Equal(new double[] { 5, 10 }, "the formula is NumPy's, only x and y are expressions");
        }

        /// <summary>
        ///     Regression pin (fixed 2026-12-22): <c>x &lt;&lt; 2</c> and <c>x &gt;&gt; 1</c> build shift nodes, as in NumPy.
        ///     Expressions had neither operator, so <c>NDExpr.LeftShift</c> had to be spelled.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when the operators are missing.</exception>
        /// <remarks>C# 11 lifted the rule that a shift's right operand is an <c>int</c>, so both operands can be
        ///     expressions. NumPy 2.5.4: <c>np.array([1, 2, 12]) &lt;&lt; 2</c> is [4, 8, 48].</remarks>
        [TestMethod]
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
        ///     Regression pin (fixed 2026-12-23): the nodes the plan designs beyond NumPy's vocabulary exist: <c>Complex(re, im)</c>,
        ///     <c>Shift</c> (a neighbour element, for stencils) and <c>Scan</c> (a recurrence such as a running average).
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception listing the missing factories, or a wrong
        ///     answer.</exception>
        /// <remarks>docs/plans/ndexpr-capabilities.md, items C7 and C3. What they do is tested by <c>NDEvaluateFunctionTests</c>,
        ///     <c>NDEvaluateShiftTests</c> and <c>NDEvaluateRecurrenceTests</c>; one formula of each is here.</remarks>
        [TestMethod]
        public void PlannedNodes_Exist()
        {
            var factories = typeof(NDExpr).GetMethods(BindingFlags.Public | BindingFlags.Static).Select(m => m.Name).ToHashSet();
            factories.Should().Contain("Where", "the control");
            string.Join(", ", new[] { "Complex", "Shift", "Scan" }.Where(name => !factories.Contains(name))).Should().BeEmpty(
                "the plan has them");

            using var x = np.array(new double[] { 1, 4, 9, 16 });
            BoundValues<double>("x - Shift(x, 1)", () => (NDExpr)x - NDExpr.Shift(x, 1)).Should().Equal(new double[] { 3, 5, 7 }, "np.diff(x)");
            BoundValues<double>("a running average", () => NDExpr.Scan(0.5 * NDExpr.Prev + 0.5 * (NDExpr)x, 1)).Should().Equal(new[] { 1, 2.5, 5.75, 10.875 }, "prev = y[i] = 0.5 * prev + 0.5 * x[i]");
            BoundValues<double>("|3 + 4j|", () => NDExpr.Abs(NDExpr.Complex(3.0, x))).First().Should().Be(System.Math.Sqrt(10));
        }

        /// <summary>
        ///     Regression pin (fixed 2026-12-23): a compiled handle takes np.evaluate's keywords: <c>where</c>, <c>dtype</c>,
        ///     <c>casting</c> and <c>order</c>. Its two <c>Evaluate</c> overloads took the operands and <c>out</c>, so a masked
        ///     update could not use the form the docs recommend for a hot loop.
        /// </summary>
        /// <remarks>Read by reflection from np.evaluate's own signature, so the pin follows it. What the keywords do, and that
        ///     they have the same order and defaults: <c>NDEvaluateHandleTests</c>.</remarks>
        [TestMethod]
        public void CompiledHandle_TakesTheKeywordsOfEvaluate()
        {
            var handle = typeof(CompiledExpression).GetMethods().Where(m => m.Name == "Evaluate").SelectMany(m => m.GetParameters()).Select(p => p.Name).ToHashSet();
            var evaluate = typeof(np).GetMethods().Single(m => m.Name == "evaluate" && m.GetParameters()[0].ParameterType == typeof(NDExpr)).GetParameters().Select(p => p.Name);
            handle.Should().Contain("out", "the control");
            string.Join(", ", evaluate.Except(handle).Except(new[] { "expr", "operands" })).Should().BeEmpty(
                "a handle evaluates the same expression with the same options");
        }

        /// <summary>
        ///     Regression pin (fixed 2026-12-23): an expression prints its formula, so a debugger, a log line and an exception can
        ///     show what was built. <c>ToString</c> was the class name, "NumSharp.Backends.Iteration.BinaryNode".
        /// </summary>
        /// <remarks>The text is the NumPy statement the expression stands for: <c>NDExprFormulaTests</c> has its rules, and the
        ///     pythonnet suite runs it (<c>EvaluateFormulaLiveParityTests</c>).</remarks>
        [TestMethod]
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
                return factories.Any(f => f.Equals(name, StringComparison.OrdinalIgnoreCase));
            }

            HasNode(control).Should().BeTrue("the control: np.{0} has a node", control);
            functions.Where(f => !np_.Contains(f)).Should().BeEmpty("every function listed exists eagerly");
            return string.Join(", ", functions.Where(f => !HasNode(f)));
        }
    }
}
