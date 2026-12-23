using System;
using System.Runtime.CompilerServices;
using AwesomeAssertions.Execution;
using NumSharp.Backends.Iteration;

namespace NumSharp.Tests
{
    public partial class OpenBugsNDExprTests
    {
        // ============================================================================
        //  FINDING 15 (fixed 2026-12-23): an array was TWO finalizable objects and a view was one, so eight threads that made
        //  arrays or views made fewer in all than one thread did.
        //
        //  NumSharp-wide, not np.evaluate's: np.add behaved the same. .NET registers a finalizable object under a lock of its
        //  heap, one per process with the workstation GC every console and desktop application gets: an EMPTY class with a
        //  finalizer is made 16,385 times a millisecond by one thread and 4,041 times by eight together. The finalizer of
        //  NDArray is gone, the one of the buffer's owner is left (UnmanagedMemoryBlock`1.cs, OwningDisposer): one per buffer,
        //  none per view. Calls per millisecond in all, each thread with its own arrays (net10.0, a P-core each of an i9-13900K):
        //                                         workstation GC, before / now         server GC, 8 heaps, before / now
        //                                          1 thread        8 threads           1 thread        8 threads
        //    x * x + 1 over 1,024, disposed      3,100 / 3,450   2,190 /  3,750      3,460 /  3,450   4,090 /  4,080
        //    x * x + 1 over 1,024, dropped       1,290 / 2,010     870 /  2,040        320 /    440   1,000 /  2,160
        //    x * x + 1 over 1,024, out=          7,240 / 7,590  45,790 / 45,870      7,580 /  6,950  46,790 / 43,250
        //    np.empty(8), disposed               5,150 / 6,240   2,120 /  4,610      5,550 /  6,510   4,540 /  5,660
        //    a[2:5], dropped                     1,810 / 5,030   1,360 / 26,330      2,580 /  4,840   5,350 / 30,710
        //    a.T, dropped                        2,980 / 13,100  1,870 / 61,650      4,850 / 12,480  11,650 / 70,300
        //  A view costs the collector nothing and scales. Fresh arrays no longer lose to one thread, but eight threads make about as
        //  many as one: the owner's registration is one lock, the buffer pool's shared counters come next. out= is the way to
        //  scale, and the guide says so.
        //
        //  What it changed: nothing gives a dropped array's reference back, so the count of a buffer is an upper bound of the arrays
        //  alive. A buffer goes with the last Dispose when every array over it was disposed, else with the collection that finds it
        //  unreachable (DroppedArrayTests, which also counts the objects of 24 kinds of arrays). So a function that forgot a view of
        //  its caller's array kept the caller's Dispose from freeing it: 20 such places were found by probing 39,000 calls and by the
        //  oracle's ownership gate, which judges them now, and release their views.
        //
        //  A scaling test was tried and dropped: this test host runs the server GC, where the ratio of the two scalings came
        //  out between 0.42 and 0.55 on a busy machine. The number of finalizable objects is exact.
        // ============================================================================

        /// <summary>
        ///     Regression pin (fixed 2026-12-23): an array is one object to the garbage collector's finalizer queue, not two. A
        ///     thousand results dropped without <c>Dispose</c> left two thousand objects to finalize, and each of the two took the
        ///     process-wide registration lock when it was created, disposed properly or not.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception while an array registers more than one
        ///     finalizable object.</exception>
        /// <remarks>
        ///     Counted by the runtime itself: <see cref="GCMemoryInfo.FinalizationPendingCount"/> of a full collection after a
        ///     thousand arrays were dropped. The process is quiet (the test runs alone and collects first), and the slack of
        ///     200 is for whatever else dies in between. The eager function is counted beside np.evaluate, since the cause
        ///     is the array, not the expression.
        /// </remarks>
        [TestMethod, DoNotParallelize]
        public void FreshArray_IsOneFinalizableObject()
        {
            using var x = np.array(new double[] { 1, 2, 3, 4 });
            NDExpr tree = (NDExpr)x * x + 1;
            using (new AssertionScope())
            {
                foreach (var (route, call) in new (string, Func<NDArray>)[]
                         {
                             ("np.evaluate(x * x + 1)", () => np.evaluate(tree)),
                             ("np.add(x, x)", () => np.add(x, x)),
                         })
                {
                    call().Dispose();
                    for (int i = 0; i < 3; i++)
                    {
                        GC.Collect();
                        GC.WaitForPendingFinalizers();
                    }
                    Drop(call, 1000);
                    GC.Collect(GC.MaxGeneration, GCCollectionMode.Forced, blocking: true);
                    long pending = GC.GetGCMemoryInfo(GCKind.FullBlocking).FinalizationPendingCount;
                    GC.WaitForPendingFinalizers();
                    pending.Should().BeInRange(1, 1200, "a thousand results of {0} are a thousand arrays", route);
                }
            }
        }

        /// <summary>Makes arrays and drops them undisposed, in a frame of its own so that no local keeps the last one.</summary>
        /// <param name="call">Makes one array.</param>
        /// <param name="count">How many.</param>
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static void Drop(Func<NDArray> call, int count)
        {
            for (int i = 0; i < count; i++)
                _ = call();
        }
    }
}
