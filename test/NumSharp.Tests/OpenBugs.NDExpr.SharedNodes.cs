using System;
using System.Diagnostics;
using AwesomeAssertions.Execution;
using NumSharp.Backends.Iteration;

namespace NumSharp.Tests
{
    public partial class OpenBugsNDExprTests
    {
        // ============================================================================
        //  FINDING 1: a node used at two places of a tree is processed once per USE, not once per node.
        //
        //  `var t = a * b; np.evaluate(t + t * c)` holds one multiply node twice. In the NumPy statements it stands for
        //  (t = a * b; t + t * c) the multiply runs once. NDExpr expands it at every reference: HashStructure,
        //  BindArrays (which also rebuilds a node per reference, so the bound tree has lost the sharing), InferType,
        //  AppendSignature, CanEmitVector* and both emitters all recurse through each parent. Four consequences, found by
        //  reproducing the first:
        //
        //    1. The emitted kernel doubles with every level that uses the previous one twice. The recurrence
        //       t = 0.5 * t * t + x needs 3k + 1 nodes for k steps and emits 2^(k+1) - 1 leaves; its frame is 545 KB at
        //       k = 6, 1.1 MB at k = 7, and k = 8 (25 nodes) is a stack overflow on the default 1.5 MB stack: the process
        //       ends, nothing can catch it (k = 10 on a larger stack: InvalidProgramException). The user need not share
        //       anything: 21 of the library's own factories read an argument more than once (Gelu five times, IsClose
        //       four, Elu and LeakyRelu three; Swish, Softplus, NanTo, Coalesce, Threshold, StepToward, Lerp and others
        //       two), so THREE layers of NDExpr.Gelu(w * h + b) over float32 write 1.6 MB of stack and end the process
        //       too. The pin
        //       FusedKernel_StackFrame_DoesNotGrowWithTheTree (OpenBugsNDExprReviewTests) covers the frame's growth with
        //       the operand and node count; this one is about reaching those counts with a handful of nodes.
        //    2. The walks double as well, on every call and before any kernel exists: one hash walk over 24 levels of
        //       t = t + t takes 136 ms, so some 40 levels (41 nodes) never return.
        //    3. WRONG VALUES where a node's value depends on the call: a delegate node used twice runs twice per element,
        //       so r - r is not 0. This needs no sharing by the user either: NanSum / NanProd rewrite x into
        //       Where(IsNaN(x), 0, x), and Average reads its weights for both sums, so each calls the caller's delegate
        //       twice per element. NanSum can even return NaN (it tests one value and adds another).
        //    4. A staged node (a float fmax / fmin, a text comparison) is staged once per reference: two np.fmax calls,
        //       two string comparisons, for one node.
        //
        //  The fix: identify a node by reference, compute it once per element into a local (both bodies), and memoize the
        //  walks the same way. Two DIFFERENT Call nodes over one delegate must stay two calls, as f(x) - f(x) is two
        //  calls in NumPy: merging structurally equal nodes (finding 7) must leave Call nodes alone.
        // ============================================================================

        /// <summary>
        ///     Reusing a sub-expression must not multiply the kernel: the 25-node recurrence <c>t = 0.5*t*t + x</c> (8 steps)
        ///     and three layers of the library's own <c>NDExpr.Gelu</c> run in a small frame, as their statement sequences do
        ///     in NumPy. Today each writes well over a megabyte of stack, and on a thread with the default 1.5 MB stack each
        ///     is a stack overflow that ends the process.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception while a shared node is emitted once per
        ///     reference.</exception>
        /// <remarks>Measured on a 64 MB thread (<see cref="OpenBugsNDExprReviewTests.StackBytesWrittenBy"/>), so the pin
        ///     itself never overflows. The 128 KB limit is the 2026-11-21 frame pin's.</remarks>
        [TestMethod, OpenBugs(IssueUrl = "ndexpr-weakspots-2026-12-22-shared-node-frame")]
        public void SharedNode_DoesNotMultiplyTheKernel()
        {
            using var x = Spread(64, 0.1, 0.9, NPTypeCode.Double, seed: 1);
            using var w = Spread(64, -1, 1, NPTypeCode.Single, seed: 2);

            NDExpr recurrence = NDExpr.Arr(x);
            for (int step = 0; step < 8; step++)
                recurrence = 0.5 * recurrence * recurrence + NDExpr.Arr(x);

            NDExpr network = NDExpr.Arr(w);
            for (int layer = 0; layer < 3; layer++)
                network = NDExpr.Gelu(1.5f * network + 0.25f);

            using (new AssertionScope())
            {
                OpenBugsNDExprReviewTests.StackBytesWrittenBy(() => np.evaluate(recurrence).Dispose())
                    .Should().BeLessThan(128 * 1024, "eight steps of t = 0.5*t*t + x are 25 nodes");
                OpenBugsNDExprReviewTests.StackBytesWrittenBy(() => np.evaluate(network).Dispose())
                    .Should().BeLessThan(128 * 1024, "three layers of Gelu(1.5*h + 0.25) are about 40 nodes");
            }
        }

        /// <summary>
        ///     The walks over a tree must grow with its nodes, not with its paths: preparing 18 levels of <c>t = t + t</c>
        ///     (19 nodes) costs about what 10 levels (11 nodes) cost. Today it costs 256 times as much, in time and in
        ///     allocated bytes, so a tree of about 40 such levels never returns.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception while a walk visits a shared node once
        ///     per reference.</exception>
        /// <remarks>
        ///     The trees end in the invert of a float, which np.evaluate refuses (NumPy's <c>TypeError</c>) after the
        ///     hashing, binding and typing walks and before anything is compiled, so only the walks are measured. The byte
        ///     count is exact and per thread; the time covers the walks that allocate nothing (the hash). Both are 256 today
        ///     (2^18 / 2^10) and near 1 for a walk that visits each node once; the limit of 16 is far from either.
        /// </remarks>
        [TestMethod, OpenBugs(IssueUrl = "ndexpr-weakspots-2026-12-22-shared-node-walks")]
        public void SharedNode_IsWalkedOnce()
        {
            using var x = np.array(new double[] { 1, 2, 3 });

            // Bytes allocated and the fastest time of refusing `~t` after `levels` doublings of t.
            (long Bytes, double Milliseconds) Refuse(int levels)
            {
                NDExpr t = NDExpr.Arr(x);
                for (int i = 0; i < levels; i++)
                    t = t + t;
                NDExpr refused = ~t;
                long bytes = long.MaxValue;
                double fastest = double.MaxValue;
                for (int run = 0; run < 3; run++)
                {
                    long before = GC.GetAllocatedBytesForCurrentThread();
                    var watch = Stopwatch.StartNew();
                    Action evaluate = () => np.evaluate(refused).Dispose();
                    evaluate.Should().Throw<TypeError>("np.invert has no float loop");
                    fastest = System.Math.Min(fastest, watch.Elapsed.TotalMilliseconds);
                    bytes = System.Math.Min(bytes, GC.GetAllocatedBytesForCurrentThread() - before);
                }
                return (bytes, fastest);
            }

            var shallow = Refuse(10);
            var deep = Refuse(18);
            using (new AssertionScope())
            {
                ((double)deep.Bytes / shallow.Bytes).Should().BeLessThan(16,
                    "19 nodes should allocate about what 11 do; they took {0:N0} and {1:N0} bytes", deep.Bytes, shallow.Bytes);
                (deep.Milliseconds / shallow.Milliseconds).Should().BeLessThan(16,
                    "19 nodes should take about what 11 do; they took {0:F2} and {1:F3} ms", deep.Milliseconds, shallow.Milliseconds);
            }
        }

        /// <summary>
        ///     A delegate node used twice is one value: <c>v = f(x); v - v</c> is 0 and <c>v == v</c> is true in NumPy
        ///     (np.vectorize calls f once per element). Today the kernel calls the delegate once per use, 12 times for 6
        ///     elements, and gives -1 and False.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception while a shared Call node runs once per
        ///     reference.</exception>
        [TestMethod, OpenBugs(IssueUrl = "ndexpr-weakspots-2026-12-22-shared-delegate-node")]
        public void SharedDelegateNode_IsOneValue()
        {
            using var x = np.arange(6).astype(NPTypeCode.Double);
            using (new AssertionScope())
            {
                var draw = new CallCounter();
                var v = NDExpr.Call<double, double>(draw.Next, NDExpr.Arr(x));
                using var difference = np.evaluate(v - v);
                difference.ToArray<double>().Should().Equal(new double[] { 0, 0, 0, 0, 0, 0 }, "v = f(x); v - v");
                draw.Calls.Should().Be(6, "v is computed once per element");

                var again = new CallCounter();
                var u = NDExpr.Call<double, double>(again.Next, NDExpr.Arr(x));
                using var equal = np.evaluate(NDExpr.Equal(u, u));
                equal.ToArray<bool>().Should().Equal(new[] { true, true, true, true, true, true }, "u = f(x); u == u");
            }
        }

        /// <summary>
        ///     The factories that read their argument twice call the caller's delegate once per element, as
        ///     <c>np.nansum(f(x))</c>, <c>np.nanprod(f(x))</c>, <c>np.average(x, weights=f(x))</c> and
        ///     <c>np.where(np.isfinite(v), v, -1)</c> do. Today each calls it twice: NanSum of 1..6 is 42 instead of 21,
        ///     and over a function that is NaN on every second call it returns NaN instead of 3.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception while a factory's rewrite duplicates its
        ///     argument.</exception>
        /// <remarks>NumPy 2.5.4, over <c>np.vectorize</c> of the same counters: 21.0, 720.0, 3.3333333333333335, 3.0 and
        ///     [1, -1, 1, -1, 1, -1].</remarks>
        [TestMethod, OpenBugs(IssueUrl = "ndexpr-weakspots-2026-12-22-factories-duplicate-argument")]
        public void FactoriesThatReadTheirArgumentTwice_CallItOnce()
        {
            using var x = np.arange(6).astype(NPTypeCode.Double);
            NDExpr Next() => NDExpr.Call<double, double>(new CallCounter().Next, NDExpr.Arr(x));
            NDExpr NextOrNaN() => NDExpr.Call<double, double>(new CallCounter().NextOrNaN, NDExpr.Arr(x));

            using (new AssertionScope())
            {
                using var sum = np.evaluate(NDExpr.NanSum(Next()));
                sum.ToArray<double>().Should().Equal(new[] { 21.0 }, "np.nansum(f(x)) of 1..6");
                using var product = np.evaluate(NDExpr.NanProd(Next()));
                product.ToArray<double>().Should().Equal(new[] { 720.0 }, "np.nanprod(f(x)) of 1..6");
                using var average = np.evaluate(NDExpr.Average(NDExpr.Arr(x) * 1.0, weights: Next()));
                OpenBugsNDExprReviewTests.BitsShouldBe(average, "abaaaaaaaaaa0a40", "np.average(x, weights=f(x)) with weights 1..6");
                using var skipped = np.evaluate(NDExpr.NanSum(NextOrNaN()));
                skipped.ToArray<double>().Should().Equal(new[] { 3.0 }, "np.nansum of [1, nan, 1, nan, 1, nan]");
                using var coalesced = np.evaluate(NDExpr.Coalesce(NextOrNaN(), -1.0));
                coalesced.ToArray<double>().Should().Equal(new double[] { 1, -1, 1, -1, 1, -1 }, "np.where(np.isfinite(v), v, -1)");
            }
        }

        /// <summary>
        ///     A staged node used twice is one stage: <c>m = np.fmax(a, b); m * m</c> is one np.fmax call and
        ///     <c>e = names == "paris"; e &amp; ~e</c> one string comparison. Today each reference stages its own copy, so
        ///     the values are right and the work is done twice.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception while a shared node is staged per
        ///     reference.</exception>
        [TestMethod, OpenBugs(IssueUrl = "ndexpr-weakspots-2026-12-22-shared-staged-node")]
        public void SharedStagedNode_IsOneStage()
        {
            using var a = np.array(new double[] { 1, double.NaN, 3 });
            using var b = np.array(new double[] { 2, 2, 2 });
            using var names = np.array(new[] { "paris", "rome" });
            var larger = NDExpr.FMax(NDExpr.Arr(a), NDExpr.Arr(b));
            var isParis = NDExpr.Equal(NDExpr.Arr(names), "paris");

            using (new AssertionScope())
            {
                (larger * larger).GetProgram(null).FMaxPlan.Stages.Length.Should().Be(1, "m = np.fmax(a, b) is one call");
                (isParis & !isParis).GetProgram(null).TextPlan.Stages.Length.Should().Be(1, "e = names == 'paris' is one comparison");
            }
        }
    }
}
