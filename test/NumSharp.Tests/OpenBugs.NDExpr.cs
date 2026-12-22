using System;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Unmanaged.Pooling;

namespace NumSharp.Tests
{
    /// <summary>
    ///     The findings of the 2026-12-22 review of <c>NDExpr</c> / <c>np.evaluate</c> on journey5 <c>a8fc6f2f</c>, each
    ///     reproduced, with the neighbouring problems found while reproducing it. One file per finding
    ///     (<c>OpenBugs.NDExpr.*.cs</c>), every test tagged <c>[OpenBugs]</c> and seen to fail before it was committed.
    /// </summary>
    /// <remarks>
    ///     <para>
    ///     Expected values, dtypes and texts were printed by NumPy 2.5.4 (the oracle pin) for the unfused statement
    ///     sequence, which is np.evaluate's contract. The 2026-11-21 review's pins stay in
    ///     <c>OpenBugs.NDExprReview.cs</c>; a finding that shares a root cause with one of them says so.
    ///     </para>
    ///     <para>
    ///     How a cost is pinned: by something exact wherever one exists (calls made to a delegate, bytes of stack written,
    ///     whether the planner finds a vector body, entries added to a cache), and only otherwise by the ratio of two
    ///     routes timed in one process with their batches alternating
    ///     (<see cref="OpenBugsOptunaSharpConsumerTests.BestOfAlternatingBatches"/>), with a limit far from both today's
    ///     ratio and the fixed one. Those tests run alone (<c>[DoNotParallelize]</c>) and are calibrated in Release.
    ///     </para>
    ///     <para>
    ///     A fixed finding keeps its test as a regression pin, without the <c>[OpenBugs]</c> attribute; its documentation
    ///     starts with <c>Regression pin (fixed ...)</c>. CI runs those, so a fixed COST is held by an exact count (buffers
    ///     taken, whether the stream ran), not by a clock: the measured ratio goes into the comment.
    ///     </para>
    /// </remarks>
    [TestClass]
    public partial class OpenBugsNDExprTests : TestClass
    {
        /// <summary>
        ///     <paramref name="count"/> reproducible values spread evenly over [<paramref name="low"/>,
        ///     <paramref name="high"/>) in a scrambled order, at a dtype: ordinary finite operands for a cost test.
        /// </summary>
        /// <param name="count">How many values.</param>
        /// <param name="low">The smallest value.</param>
        /// <param name="high">The bound no value reaches.</param>
        /// <param name="dtype">The array's dtype; an integer dtype truncates the values.</param>
        /// <param name="seed">Picks the order, so two operands of one test pair different values.</param>
        /// <returns>A fresh 1-D array the caller disposes.</returns>
        /// <remarks>System.Random is spelled out because NumSharp.Tests has a Random namespace of its own.</remarks>
        private static NDArray Spread(int count, double low, double high, NPTypeCode dtype, int seed)
        {
            var random = new System.Random(seed);
            var values = new double[count];
            for (int i = 0; i < count; i++)
                values[i] = low + random.NextDouble() * (high - low);
            using var doubles = np.array(values);
            return doubles.astype(DType.From(dtype));
        }

        /// <summary>
        ///     Checks that a call raises an exception class with a text, as two assertions of the open scope, so one wrong row
        ///     of a table does not hide the rows after it (a failed <c>Throw(...).WithMessage(...)</c> chain ends the scope).
        /// </summary>
        /// <typeparam name="T">The expected class; a derived one passes, as it would in a catch clause.</typeparam>
        /// <param name="call">The call that must refuse.</param>
        /// <param name="text">The whole expected message.</param>
        /// <param name="what">The call, spelled for the failure message.</param>
        private static void ShouldRaise<T>(Action call, string text, string what) where T : Exception
        {
            Exception raised = null;
            try
            {
                call();
            }
            catch (Exception e)
            {
                raised = e;
            }
            raised.Should().BeAssignableTo<T>("{0} is refused so", what);
            raised?.Message.Should().Be(text, "{0} says so", what);
        }

        /// <summary>
        ///     Checks that a fused expression costs at most <paramref name="limit"/> times the statements it stands for, timed
        ///     in one process with the batches of the two routes alternating. Fusing exists to be faster, so a limit of 1 is
        ///     generous.
        /// </summary>
        /// <param name="limit">The largest accepted ratio of the fused time to the statements' time.</param>
        /// <param name="formula">The expression, spelled for the failure message.</param>
        /// <param name="tree">The expression, built once: rebuilding it is not what is measured.</param>
        /// <param name="statements">The same computation through np.*, disposing every temporary.</param>
        /// <remarks>Only the ratio means anything on a busy machine; a caller runs under <c>[DoNotParallelize]</c> and is
        ///     calibrated in Release (<see cref="OpenBugsOptunaSharpConsumerTests.BestOfAlternatingBatches"/>).</remarks>
        private static void ShouldCostAtMost(double limit, string formula, NDExpr tree, Action statements)
        {
            var (fused, unfused) = OpenBugsOptunaSharpConsumerTests.BestOfAlternatingBatches(
                () => np.evaluate(tree).Dispose(), statements);
            (fused / unfused).Should().BeLessThan(limit,
                "{0} took {1:F1} us fused and {2:F1} us as statements", formula, fused * 1000, unfused * 1000);
        }

        /// <summary>
        ///     The buffers a warmed-up call takes from the pool (its results and its temporaries): an exact cost that no other
        ///     load of the machine moves. Buffers below the pool's smallest size are not counted.
        /// </summary>
        /// <param name="call">The call; it must dispose everything it makes.</param>
        /// <returns>The number of buffers.</returns>
        /// <remarks>The counters are the process's, so a caller runs under <c>[DoNotParallelize]</c>.</remarks>
        internal static long BuffersTakenBy(Action call)
        {
            call();   // compile, and fill any first-use cache
            call();
            long before = SizeBucketedBufferPool.Hits + SizeBucketedBufferPool.Misses + SizeBucketedBufferPool.ZeroedAllocs;
            call();
            return SizeBucketedBufferPool.Hits + SizeBucketedBufferPool.Misses + SizeBucketedBufferPool.ZeroedAllocs - before;
        }

        /// <summary>
        ///     A delegate that returns how many times it has been called: 1, 2, 3, ... Its result depends on the CALL, not on
        ///     the element, as a random draw's, a file cursor's or a cache's does, so a kernel that calls it more than once
        ///     per element gives values no statement sequence gives.
        /// </summary>
        private sealed class CallCounter
        {
            /// <summary>The calls made so far.</summary>
            public int Calls;

            /// <summary>Counts the call and returns its number.</summary>
            /// <param name="x">The element (ignored).</param>
            /// <returns>1 for the first call, 2 for the second, ...</returns>
            public double Next(double x) => ++Calls;

            /// <summary>Counts the call; every second one is NaN.</summary>
            /// <param name="x">The element (ignored).</param>
            /// <returns>1.0 for an odd call, NaN for an even one.</returns>
            public double NextOrNaN(double x) => ++Calls % 2 == 0 ? double.NaN : 1.0;
        }
    }
}
