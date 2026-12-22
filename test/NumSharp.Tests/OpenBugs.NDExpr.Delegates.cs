using System;
using System.Collections;
using System.Reflection;
using System.Runtime.CompilerServices;
using AwesomeAssertions.Execution;
using NumSharp.Backends.Iteration;

namespace NumSharp.Tests
{
    public partial class OpenBugsNDExprTests
    {
        // ============================================================================
        //  FINDING 12: a C# lambda takes the slow Call route, and the route keeps everything it ever saw.
        //
        //  CallNode compiles a static method group to a direct `call` (0.33 ns per element). Everything else goes through
        //  DelegateSlots, a process-wide dictionary of strong references: the kernel holds the slot's number and looks the
        //  delegate up PER ELEMENT. A lambda that captures nothing is no exception, because the C# compiler gives it a target
        //  (its closure singleton). Per element, net10.0 / net8.0: lambda 3.35 / 4.28 ns, np.vectorize(lambda) 3.43 / 4.48, a
        //  C# loop calling the same lambda 0.43 / 0.47.
        //
        //  Neighbours:
        //    - Slots are never released. A closure created per call (np.vectorize(v => v * k) inside a method) leaves its
        //      delegate, what it captured (arrays included) and one compiled kernel behind, every time.
        //    - A static method group is called through its MethodInfo, so a MULTICAST delegate of static methods runs its
        //      last handler only, where invoking it runs all of them.
        //    - np.vectorize with a tuple-returning function runs one fused pass per output and calls the function in each:
        //      NumPy calls it once per element. The class remarks say so and call it identical for a pure function; for a
        //      generator, a counter or a random draw the outputs do not belong together.
        //  Not problems (checked): a delegate that throws (the exception arrives, the tree still works), one that calls
        //  np.evaluate, even on the tree it is in. Different by design of a fused pass: Where(cond, Call, x) calls the
        //  delegate for the chosen elements only, and two delegates of one tree are called alternately.
        //
        //  The fix: load the delegates once in the kernel's prologue, from the parameter block of the call, not from a static
        //  table; then nothing global keeps them. Take the direct route only for a single-cast delegate.
        // ============================================================================

        /// <summary>
        ///     The kernel loads a delegate once per call, so what happens to its slot afterwards does not matter. Today it
        ///     looks the slot up for every element: when the first call removes the slot, the second element raises
        ///     <see cref="System.Collections.Generic.KeyNotFoundException"/>.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception while the lookup happens per
        ///     element.</exception>
        /// <remarks>
        ///     The delegate removes ITS OWN slot, through the private table, during its first call: an exact, clock-free sign
        ///     of when the lookup happens, that touches no other test's delegates. A fix that drops the table makes the field
        ///     null here and passes.
        /// </remarks>
        [TestMethod, OpenBugs(IssueUrl = "ndexpr-weakspots-2026-12-22-delegate-lookup-per-element")]
        public void DelegateNode_LoadsItsDelegateOncePerCall()
        {
            using var x = np.array(new double[] { 1, 2, 3, 4 });
            var table = typeof(DelegateSlots).GetField("_delegates", BindingFlags.NonPublic | BindingFlags.Static)?.GetValue(null) as IDictionary;
            int slot = -1, calls = 0;
            Func<double, double> removesItsSlot = v =>
            {
                if (calls++ == 0)
                    table?.Remove(slot);
                return v;
            };
            slot = DelegateSlots.RegisterDelegate(removesItsSlot);

            double[] values = null;
            Action act = () =>
            {
                using var r = np.evaluate(NDExpr.Call(removesItsSlot, x));
                values = r.ToArray<double>();
            };
            using (new AssertionScope())
            {
                act.Should().NotThrow("one evaluation needs one lookup");
                values.Should().Equal(new double[] { 1, 2, 3, 4 }, "the delegate returns its argument");
            }
        }

        /// <summary>
        ///     A lambda in a tree costs a delegate call per element, a few times a static method that is called directly. Today
        ///     it costs 13 to 41 times as much, in np.evaluate and in np.vectorize alike: a dictionary lookup, a cast and the
        ///     call.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception while the lambda costs more than eight
        ///     direct calls.</exception>
        /// <remarks>
        ///     Both routes are the same fused kernel over 16,384 elements, compiled once and fully optimized, so the ratio does
        ///     not depend on how far the JIT got with a C# loop (one over the same lambda takes 0.43 ns per element where the
        ///     JIT inlines it, 1.5 where it does not). Holding the delegate in a local would leave 3 to 5 times.
        /// </remarks>
        [TestMethod, DoNotParallelize, OpenBugs(IssueUrl = "ndexpr-weakspots-2026-12-22-lambda-cost")]
        public void LambdaNode_CostsAFewDirectCalls()
        {
            using var x = Spread(16384, 0.1, 0.9, NPTypeCode.Double, 1);
            Func<double, double> lambda = v => v * 2 + 1;
            var vectorized = np.vectorize(lambda);
            NDExpr throughLambda = NDExpr.Call(lambda, x), direct = NDExpr.Call((Func<double, double>)Affine, x);
            using (new AssertionScope())
            {
                foreach (var (route, call) in new (string, Action)[]
                         {
                             ("np.evaluate(NDExpr.Call(lambda, x))", () => np.evaluate(throughLambda).Dispose()),
                             ("np.vectorize(lambda)(x)", () => vectorized(x).Dispose()),
                         })
                {
                    var (slow, fast) = OpenBugsOptunaSharpConsumerTests.BestOfAlternatingBatches(call, () => np.evaluate(direct).Dispose());
                    (slow / fast).Should().BeLessThan(8,
                        "{0} took {1:F1} us, the same function as a static method {2:F1} us", route, slow * 1000, fast * 1000);
                }
            }
        }

        /// <summary>
        ///     A closure can be collected once its tree is gone, with everything it captured. Today the slot table roots it
        ///     for the life of the process, through np.vectorize as well.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception while the captured object survives a full
        ///     collection.</exception>
        /// <remarks>The arrays a closure captures survive with it, so a method that builds
        ///     <c>np.vectorize(v =&gt; table[(int)v])</c> per call leaks its table per call. The closures are created in
        ///     methods of their own that are not inlined, so no local of this one keeps them.</remarks>
        [TestMethod, OpenBugs(IssueUrl = "ndexpr-weakspots-2026-12-22-closures-never-collected")]
        public void Closure_IsCollectedAfterItsEvaluation()
        {
            using var x = np.array(new double[] { 1, 2, 3 });
            WeakReference evaluated = CapturedByAnEvaluatedClosure(x), vectorized = CapturedByAVectorizedClosure(x);
            for (int i = 0; i < 3; i++)
            {
                GC.Collect();
                GC.WaitForPendingFinalizers();
            }
            using (new AssertionScope())
            {
                evaluated.IsAlive.Should().BeFalse("nothing references the closure of the np.evaluate call any more");
                vectorized.IsAlive.Should().BeFalse("nothing references the vectorized closure any more");
            }
        }

        /// <summary>
        ///     A multicast delegate runs all its handlers, as invoking it does. Today, when the last handler is a static
        ///     method, only that one runs.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception while a handler is skipped.</exception>
        /// <remarks>The result is the last handler's in both cases, so the loss is silent: a logging or counting handler
        ///     added with <c>+=</c> never sees an element.</remarks>
        [TestMethod, OpenBugs(IssueUrl = "ndexpr-weakspots-2026-12-22-multicast-delegate")]
        public void MulticastDelegate_RunsEveryHandler()
        {
            using var x = np.array(new double[] { 1, 2, 3 });
            s_firstHandlerCalls = s_lastHandlerCalls = 0;
            Func<double, double> both = CountFirst;
            both += CountLast;
            using var r = np.evaluate(NDExpr.Call(both, x));
            using (new AssertionScope())
            {
                r.ToArray<double>().Should().Equal(new double[] { 3, 4, 5 }, "a multicast call returns the last handler's result");
                s_lastHandlerCalls.Should().Be(3, "the last handler runs per element");
                s_firstHandlerCalls.Should().Be(3, "and so does the first");
            }
        }

        /// <summary>
        ///     np.vectorize calls a two-output function once per element and splits its result: a counting function gives
        ///     [1, 2, 3, 4] and [10, 20, 30, 40]. Today every output is a pass of its own: 8 calls, and the second output is
        ///     [50, 60, 70, 80].
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception while the function runs once per
        ///     output.</exception>
        /// <remarks>NumPy 2.5.4: <c>np.vectorize(f, otypes=[int, int])(x)</c>. Several outputs of one pass is the missing
        ///     feature behind it (plan item C1), which divmod, modf and frexp need too.</remarks>
        [TestMethod, OpenBugs(IssueUrl = "ndexpr-weakspots-2026-12-22-vectorize-two-outputs")]
        public void VectorizeWithTwoOutputs_CallsTheFunctionOncePerElement()
        {
            using var x = np.array(new double[] { 1, 2, 3, 4 });
            int calls = 0;
            Func<double, (int, int)> pair = _ =>
            {
                calls++;
                return (calls, calls * 10);
            };
            var outputs = np.vectorize(pair).CallMany(x);
            using var first = outputs[0];
            using var second = outputs[1];
            using (new AssertionScope())
            {
                calls.Should().Be(4, "x has four elements");
                first.ToArray<int>().Should().Equal(new[] { 1, 2, 3, 4 }, "the first output");
                second.ToArray<int>().Should().Equal(new[] { 10, 20, 30, 40 }, "the second output of the same calls");
            }
        }

        /// <summary>2v + 1 as a static method, which a fused kernel calls directly.</summary>
        /// <param name="v">The element.</param>
        /// <returns><c>v * 2 + 1</c>.</returns>
        private static double Affine(double v) => v * 2 + 1;

        private static int s_firstHandlerCalls, s_lastHandlerCalls;

        /// <summary>The first handler of <see cref="MulticastDelegate_RunsEveryHandler"/>: counts its call.</summary>
        /// <param name="v">The element.</param>
        /// <returns>The element plus one, which a multicast call discards.</returns>
        private static double CountFirst(double v)
        {
            s_firstHandlerCalls++;
            return v + 1;
        }

        /// <summary>The last handler of <see cref="MulticastDelegate_RunsEveryHandler"/>: counts its call.</summary>
        /// <param name="v">The element.</param>
        /// <returns>The element plus two, the multicast call's result.</returns>
        private static double CountLast(double v)
        {
            s_lastHandlerCalls++;
            return v + 2;
        }

        /// <summary>Evaluates a tree over a closure that captures a fresh object.</summary>
        /// <param name="x">The operand.</param>
        /// <returns>A weak reference to the captured object; nothing else of this call survives it.</returns>
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static WeakReference CapturedByAnEvaluatedClosure(NDArray x)
        {
            var captured = new double[8];
            np.evaluate(NDExpr.Call((double v) => v + captured[0], x)).Dispose();
            return new WeakReference(captured);
        }

        /// <summary>Applies np.vectorize to a closure that captures a fresh object.</summary>
        /// <param name="x">The operand.</param>
        /// <returns>A weak reference to the captured object; nothing else of this call survives it.</returns>
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static WeakReference CapturedByAVectorizedClosure(NDArray x)
        {
            var captured = new double[8];
            Func<double, double> closure = v => v + captured[0];
            np.vectorize(closure)(x).Dispose();
            return new WeakReference(captured);
        }
    }
}
