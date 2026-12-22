using System;
using System.Diagnostics;
using AwesomeAssertions.Execution;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Kernels;

namespace NumSharp.Tests
{
    public partial class OpenBugsNDExprTests
    {
        // ============================================================================
        //  FINDING 10: a C# number is compiled into the kernel, so every new value of it is a new kernel, kept forever.
        //
        //  A Const node is part of a tree's structure and of the kernel's cache key. In a loop whose coefficient changes
        //  (a step size, a threshold, a time, an index) each iteration types the tree, emits IL and runs the JIT: 1 to 4 ms
        //  where the same call with the number in a 0-d array takes 2 us. Each value leaves one program (the program cache is
        //  cleared at 4,096) and one DynamicMethod of 50 to 80 KB in _innerLoopCache, which has no limit and which
        //  NDExprProgramCache.Clear() does not touch.
        //
        //  Measured per new value (1,000 float64 elements): x * v + 1, i + k, Where(x > v, x, 0), Clip(x, v, 0.9), Sum(x * v),
        //  Bucketize, IsClose: one kernel each, 1.0 to 2.0 ms. An Adam step, whose bias corrections 1 - b1^t and 1 - b2^t are
        //  numbers that change every iteration: 3.6 ms a step.
        //
        //  Neighbour: NumSharp's own functions fall into it. np.trapezoid(y, dx: v) compiles a kernel for every new dx
        //  (2.2 ms) and np.unwrap(x, discont, period) for every new period or discont (0.6 ms). The other 15 np.* functions with a
        //  number for a parameter that were counted (clip, power, gradient, kaiser, norm with an ord, percentile,
        //  nan_to_num, isclose, ...) leave none, and neither does a text literal, which is an operand of its stage.
        //
        //  The fix: give a literal the same treatment as a 0-d operand, a value loaded from the parameter block, keeping its
        //  weak dtype; and bound the kernel cache together with the program cache.
        // ============================================================================

        /// <summary>
        ///     Evaluating one formula with ten different numbers compiles at most one kernel beyond the first. Today it
        ///     compiles ten, for a scale factor, an index, a threshold, a reduction's coefficient and an optimizer's step.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception while a number's value is part of the
        ///     kernel.</exception>
        /// <remarks>
        ///     <see cref="GeneratedDelegates.InnerLoopCount"/> is process-wide, so the test runs alone. The same loop with the
        ///     number in a 0-d array is the control and adds none; it changes the literal's NEP 50 strength, which is why it
        ///     is a workaround and not an equivalent spelling.
        /// </remarks>
        [TestMethod, DoNotParallelize, OpenBugs(IssueUrl = "ndexpr-weakspots-2026-12-22-kernel-per-number")]
        public void NewNumber_DoesNotCompileANewKernel()
        {
            using var x = Spread(1000, 0.1, 0.9, NPTypeCode.Double, 1);
            using var g = Spread(1000, 0.1, 0.9, NPTypeCode.Double, 2);
            using var i = Spread(1000, 1, 60, NPTypeCode.Int32, 3);
            using (new AssertionScope())
            {
                foreach (var (formula, evaluate) in new (string, Action<int>)[]
                         {
                             ("x * s + 1 with s a 0-d array, the control", k =>
                             {
                                 using NDArray s = 0.71234 + k * 0.001;
                                 np.evaluate((NDExpr)x * s + 1).Dispose();
                             }),
                             ("x * v + 1", k => np.evaluate((NDExpr)x * (0.71234 + k * 0.001) + 1).Dispose()),
                             ("i + k", k => np.evaluate((NDExpr)i + (71234 + k) - 1).Dispose()),
                             ("where(x > v, x, 0)", k => np.evaluate(NDExpr.Where((NDExpr)x > 0.61234 + k * 0.001, x, 0)).Dispose()),
                             ("sum(x * v)", k => np.evaluate(NDExpr.Sum((NDExpr)x * (0.51234 + k * 0.001))).Dispose()),
                             ("an Adam step", k => AdamStep(x, g, 100 + k).Dispose()),
                         })
                {
                    evaluate(0);
                    int before = GeneratedDelegates.InnerLoopCount;
                    for (int k = 1; k <= 10; k++)
                        evaluate(k);
                    (GeneratedDelegates.InnerLoopCount - before).Should().BeLessThanOrEqualTo(1,
                        "ten more values of {0} are the same formula", formula);
                }
            }
        }

        /// <summary>
        ///     An optimizer's step costs what its arithmetic costs, whatever the iteration number. Today a step whose bias
        ///     corrections changed takes hundreds of times as long as a repeated one, because it is compiled first.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception while a new number costs more than ten
        ///     repeated evaluations.</exception>
        /// <remarks>Each route keeps its fastest of ten calls: a new iteration number per call against the same one. Only a
        ///     compile is that far from the arithmetic (3.6 ms against some 5 us), so the limit of 10 needs no quiet
        ///     machine.</remarks>
        [TestMethod, DoNotParallelize, OpenBugs(IssueUrl = "ndexpr-weakspots-2026-12-22-adam-step-compiles")]
        public void OptimizerStep_CostsTheSameAtEveryIteration()
        {
            using var w = Spread(1000, 0.1, 0.9, NPTypeCode.Double, 1);
            using var g = Spread(1000, 0.1, 0.9, NPTypeCode.Double, 2);
            double Fastest(Func<int, int> iteration)
            {
                double best = double.MaxValue;
                for (int k = 0; k < 10; k++)
                {
                    var watch = Stopwatch.StartNew();
                    AdamStep(w, g, iteration(k)).Dispose();
                    best = System.Math.Min(best, watch.Elapsed.TotalMilliseconds);
                }
                return best;
            }

            AdamStep(w, g, 200).Dispose();
            double repeated = Fastest(_ => 200), changing = Fastest(k => 201 + k);
            (changing / repeated).Should().BeLessThan(10,
                $"a step at a new iteration took {changing * 1000:F0} us, a repeated one {repeated * 1000:F0} us");
        }

        /// <summary>
        ///     np.trapezoid and np.unwrap do not compile a kernel per value of a numeric argument. Today each new
        ///     <c>dx</c>, <c>period</c> or <c>discont</c> does, because their fused bodies hold the number as a literal.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception while ten new arguments add more than one
        ///     kernel.</exception>
        /// <remarks><c>np.gradient(y, h)</c> is the control: it passes its spacing as an operand and adds none.</remarks>
        [TestMethod, DoNotParallelize, OpenBugs(IssueUrl = "ndexpr-weakspots-2026-12-22-trapezoid-unwrap-kernels")]
        public void NumericArgument_OfAnEagerFunction_DoesNotCompileANewKernel()
        {
            using var y = Spread(1000, 0.1, 0.9, NPTypeCode.Double, 1);
            using (new AssertionScope())
            {
                foreach (var (call, run) in new (string, Action<double>)[]
                         {
                             ("np.gradient(y, h), the control", v => _ = np.gradient(y, v)),
                             ("np.trapezoid(y, dx: h)", v => np.trapezoid(y, dx: v).Dispose()),
                             ("np.unwrap(y, period: p)", v => np.unwrap(y, period: 5 + v).Dispose()),
                             ("np.unwrap(y, discont: d)", v => np.unwrap(y, discont: 4 + v).Dispose()),
                         })
                {
                    run(0.41234);
                    int before = GeneratedDelegates.InnerLoopCount;
                    for (int k = 1; k <= 10; k++)
                        run(0.41234 + k * 0.001);
                    (GeneratedDelegates.InnerLoopCount - before).Should().BeLessThanOrEqualTo(1,
                        "ten more values of {0}'s argument need no new code", call);
                }
            }
        }

        /// <summary>
        ///     The kernel cache is bounded like the program cache above it. Today a program that is evicted leaves its kernel
        ///     behind, so a process that keeps building new formulas grows by 50 to 80 KB for each.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception while evicted programs keep their
        ///     kernels.</exception>
        /// <remarks>
        ///     Forty different STRUCTURES (no literals: four operators chosen from three) run with the program cache's
        ///     capacity lowered to eight; twice the capacity is allowed, for a cache that clears itself wholesale. The
        ///     capacity is process-wide and settable for tests, so the test runs alone and restores it.
        /// </remarks>
        [TestMethod, DoNotParallelize, OpenBugs(IssueUrl = "ndexpr-weakspots-2026-12-22-kernel-cache-unbounded")]
        public void EvictedProgram_DoesNotKeepItsKernel()
        {
            using var a = Spread(16, 0.1, 0.9, NPTypeCode.Double, 1);
            using var b = Spread(16, 0.1, 0.9, NPTypeCode.Double, 2);
            NDExpr Formula(int number)
            {
                // The base-3 digits of the number pick the operators, so 81 numbers are 81 structures.
                NDExpr t = a;
                for (int digit = 0; digit < 4; digit++, number /= 3)
                    t = (number % 3) switch { 0 => NDExpr.Hypot(t, b), 1 => t - b, _ => b / t };
                return t;
            }

            int capacity = NDExprProgramCache.Capacity;
            try
            {
                NDExprProgramCache.Capacity = 8;
                int before = GeneratedDelegates.InnerLoopCount;
                for (int n = 0; n < 40; n++)
                    np.evaluate(Formula(n)).Dispose();
                using (new AssertionScope())
                {
                    NDExprProgramCache.Count.Should().BeLessThanOrEqualTo(8, "the program cache keeps its capacity");
                    (GeneratedDelegates.InnerLoopCount - before).Should().BeLessThanOrEqualTo(16,
                        "a kernel nobody can reach any more should go with its program");
                }
            }
            finally
            {
                NDExprProgramCache.Capacity = capacity;
            }
        }

        /// <summary>
        ///     One Adam update of a weight array, its bias corrections computed for the iteration, as the paper and every
        ///     framework write it. The moment arrays are the gradient itself: the arithmetic is what matters here.
        /// </summary>
        /// <param name="w">The weights.</param>
        /// <param name="g">Stands for both moments; positive.</param>
        /// <param name="t">The iteration, from 1.</param>
        /// <returns>The updated weights, a fresh array.</returns>
        private static NDArray AdamStep(NDArray w, NDArray g, int t)
        {
            double correct1 = 1 - System.Math.Pow(0.9, t), correct2 = 1 - System.Math.Pow(0.999, t);
            return np.evaluate((NDExpr)w - 0.001 * ((NDExpr)g / correct1) / (NDExpr.Sqrt((NDExpr)g / correct2) + 1e-8));
        }
    }
}
