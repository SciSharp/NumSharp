using System;
using System.Runtime.CompilerServices;
using AwesomeAssertions.Execution;
using NumSharp.Backends.Iteration;

namespace NumSharp.Tests
{
    public partial class OpenBugsNDExprTests
    {
        // ============================================================================
        //  FINDING 15: calls that return a fresh array barely scale over threads; the same calls into out= scale fully.
        //
        //  NumSharp-wide, not np.evaluate's: np.add behaves the same. Every array is TWO finalizable objects, the NDArray and
        //  its buffer's Disposer (UnmanagedMemoryBlock`1.cs), and .NET registers a finalizable object under a lock of its
        //  heap, one per process with the workstation GC every console and desktop application gets. Eight threads, each with
        //  its own arrays, calls per millisecond in all (net10.0, i9-13900K):
        //                                            workstation GC          server GC, 8 heaps
        //                                          1 thread   8 threads     1 thread   8 threads
        //    x * x + 1 over 1,024, fresh             1,640       2,059        2,851       3,796
        //    x * x + 1 over 1,024, out=              3,924      26,133        5,797      27,186
        //    x * x + 1 over 16,384, fresh              311       1,119          297       1,147
        //    x * x + 1 over 16,384, out=               327       1,885          288       1,947
        //    one EMPTY finalizable object           16,385       4,041       21,226      51,777
        //    one plain object                      106,106     673,015
        //  An empty class with a finalizer already runs four times SLOWER on eight threads than on one, and two of them per
        //  call is the ceiling the first row meets: some two million fresh arrays a second for the whole process. Views and
        //  0-d results pay the same. out= calls allocate nothing and are not affected.
        //
        //  A scaling test was tried and dropped: this test host runs the server GC, where the ratio of the two scalings came
        //  out between 0.42 and 0.55 on a busy machine. The number of finalizable objects is exact.
        //
        //  The fix: one finalizable object per array at most (the NDArray's finalizer can release the counted buffer; a
        //  Disposer that travels with its pooled buffer needs no registration of its own). The docs should name out= as the
        //  way to scale meanwhile.
        // ============================================================================

        /// <summary>
        ///     An array is one object to the garbage collector's finalizer queue, not two. Today a thousand results dropped
        ///     without <c>Dispose</c> leave two thousand objects to finalize, and each of the two takes the process-wide
        ///     registration lock when it is created, disposed properly or not.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception while an array registers more than one
        ///     finalizable object.</exception>
        /// <remarks>
        ///     Counted by the runtime itself: <see cref="GCMemoryInfo.FinalizationPendingCount"/> of a full collection after a
        ///     thousand arrays were dropped. The process is quiet (the test runs alone and collects first), and the slack of
        ///     200 is for whatever else dies in between. The eager function is counted beside np.evaluate, since the cause
        ///     is the array, not the expression.
        /// </remarks>
        [TestMethod, DoNotParallelize, OpenBugs(IssueUrl = "ndexpr-weakspots-2026-12-22-two-finalizable-objects")]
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
