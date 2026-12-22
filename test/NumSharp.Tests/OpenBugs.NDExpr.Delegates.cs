using System;
using System.Runtime.CompilerServices;
using AwesomeAssertions.Execution;
using NumSharp.Backends.Iteration;

namespace NumSharp.Tests
{
    public partial class OpenBugsNDExprTests
    {
        // ============================================================================
        //  FINDING 12, FIXED 2026-12-22: a C# lambda took the slow Call route, and the route kept everything it ever saw.
        //
        //  CallNode compiled a static method group to a direct `call`. Everything else went through DelegateSlots, a
        //  process-wide dictionary of strong references: the kernel held the slot's number and looked the delegate up PER
        //  ELEMENT, a lambda that captures nothing included, because the C# compiler gives it a target (its closure singleton).
        //
        //  The object a call needs is an input of the evaluation now (NDExpr.Callees.cs): numbered like an array, published for
        //  the thread while the evaluation runs, and loaded once by the kernel's prologue. A delegate to one instance method,
        //  which is what a lambda is, is called as that method. Net10.0:
        //                                                    before     now
        //        a lambda, per element                       3.1 ns     0.23 (a static method: 0.23)
        //        np.vectorize(closure), per element          3.1        0.31
        //        Expression.Compile()'s delegate             2.7        0.84
        //        a new closure per call, 8 elements        169 us       0.49
        //
        //  Neighbours, fixed with it:
        //    - Slots were never released. A closure created per call left its delegate, what it captured (arrays included) and
        //      one compiled kernel behind, every time. Nothing global holds one now, and closures of one lambda share a kernel.
        //    - A static method group is called through its MethodInfo, so a MULTICAST delegate of static methods ran its
        //      last handler only, where invoking it runs all of them. Such a delegate is invoked.
        //    - np.vectorize with a tuple-returning function ran one fused pass per output and called the function in each.
        //      It is one pass, whose further components are put aside as the function returns them.
        //  Not problems (checked): a delegate that throws (the exception arrives, the tree still works), one that calls
        //  np.evaluate, even on the tree it is in. Different by design of a fused pass: Where(cond, Call, x) calls the
        //  delegate for the chosen elements only, and two delegates of one tree are called alternately.
        //
        //  The wider coverage is NDExprCalleeTests and np.vectorize.Test.
        // ============================================================================

        /// <summary>
        ///     Regression pin (fixed 2026-12-22): the kernel loads the object it calls once per inner loop, so what happens to the
        ///     evaluation's list afterwards does not matter. It looked a delegate up for every element.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when the lookup happens per element
        ///     again.</exception>
        /// <remarks>The delegate withdraws the list during its first call: an exact, clock-free sign of when it is read. A kernel
        ///     that asked again at the second element would find nothing.</remarks>
        [TestMethod]
        public void DelegateNode_LoadsItsDelegateOncePerCall()
        {
            using var x = np.array(new double[] { 1, 2, 3, 4 });
            int calls = 0;
            Func<double, double> withdraws = v =>
            {
                if (calls++ == 0)
                    NDExprCallees.Enter(null);
                return v + calls;
            };
            using var r = np.evaluate(NDExpr.Call(withdraws, x));
            r.ToArray<double>().Should().Equal(new double[] { 2, 4, 6, 8 }, "one inner loop needs one lookup");
        }

        /// <summary>
        ///     Regression pin (fixed 2026-12-22): a closure can be collected once its tree is gone, with everything it captured.
        ///     The slot table rooted it for the life of the process, through np.vectorize as well.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when the captured object survives a full
        ///     collection again.</exception>
        /// <remarks>The arrays a closure captures survive with it, so a method that builds
        ///     <c>np.vectorize(v =&gt; table[(int)v])</c> per call leaks its table per call. The closures are created in
        ///     methods of their own that are not inlined, so no local of this one keeps them.</remarks>
        [TestMethod]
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
        ///     Regression pin (fixed 2026-12-22): a multicast delegate runs all its handlers, as invoking it does. When the last
        ///     handler was a static method, only that one ran.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when a handler is skipped again.</exception>
        /// <remarks>The result is the last handler's in both cases, so the loss was silent: a logging or counting handler
        ///     added with <c>+=</c> never saw an element.</remarks>
        [TestMethod]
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
        ///     Regression pin (fixed 2026-12-22): np.vectorize calls a two-output function once per element and splits its result:
        ///     a counting function gives [1, 2, 3, 4] and [10, 20, 30, 40]. Every output was a pass of its own: 8 calls, and the
        ///     second output was [50, 60, 70, 80].
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when the function runs once per
        ///     output again.</exception>
        /// <remarks>NumPy 2.5.4: <c>np.vectorize(f, otypes=[int, int])(x)</c>.</remarks>
        [TestMethod]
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
