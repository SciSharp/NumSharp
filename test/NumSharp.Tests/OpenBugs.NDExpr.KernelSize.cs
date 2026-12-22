using System;
using System.Linq;
using AwesomeAssertions.Execution;
using NumSharp.Backends.Iteration;

namespace NumSharp.Tests
{
    public partial class OpenBugsNDExprTests
    {
        // ============================================================================
        //  FINDING 6: a tree of 7 arrays, or of some 14 nodes, runs 4 to 9 times slower per element than a smaller one.
        //
        //  RyuJIT tracks at most 1,024 local variables of a method (JitMaxLocalsToTrack); past that, untracked ones live on
        //  the stack and every vector of the inner loop is stored and loaded again around each operation.
        //  GenerateFusedInnerLoop (DirectILKernelGenerator.InnerLoop.Fused.cs) puts five loops (contiguous, broadcast
        //  pattern, two gathers, strided) with four or five copies of the tree each into ONE DynamicMethod, so an ordinary
        //  formula fills the table. 4,096 float64 elements:
        //
        //                                          .NET 10    same, limit raised    kernel's stack     .NET 8
        //    sum of 6 arrays                        1.8 us          1.7 us               3.6 KB        2.0 us
        //    sum of 7 arrays                        8.7 us          1.8 us               9.0 KB        2.0 us
        //    sum of 9 arrays                       12.3 us          2.3 us              12.6 KB        2.6 us
        //    sum of 32 arrays                       116 us           -                   294 KB         43 us (236 KB)
        //    chain of 32 nodes, 2 arrays            101 us           -                    29 KB         11 us
        //    chain of 48 nodes, 2 arrays            157 us           -                   137 KB         40 us (47 KB)
        //    blend of four images, 8 arrays        10.7 us          2.0 us              11.9 KB
        //    bilinear interpolation, 6 arrays      16.2 us          2.7 us              15.8 KB
        //    two nested Lerps, 6 arrays            13.0 us          2.0 us              12.1 KB
        //    a degree-8 polynomial of ONE array    25.6 us          2.9 us              13.9 KB
        //
        //  So the cliff is mostly .NET 10's: its JIT makes more locals of the same IL, and the limit that .NET 8 meets at 11
        //  arrays or some 40 nodes, and pays less for, arrives at 7 arrays or 14 nodes. Moving an application from .NET 8 to
        //  .NET 10 makes these trees 5 to 9 times slower. (Limit raised = DOTNET_JitMaxLocalsToTrack=4000, hexadecimal.)
        //
        //  float32 behaves the same. The neighbours: a reduction over such a tree (the same kernel feeds the fold), and
        //  short rows, where the kernel's prologue also zeroes the frame on every call (12 arrays, rows of 4: 77 ns per row
        //  against 21). Not affected: the scalar body (measured to 128 nodes), and 247 eager np.* calls run with and without
        //  the raised limit. Past the cliff, the same frame growth ends the process at some 85 arrays
        //  (OpenBugsNDExprReviewTests.FusedKernel_StackFrame_DoesNotGrowWithTheTree).
        //
        //  The fix: emit each dispatch path as its own method. A scratch build with the contiguous path alone moved the limit
        //  from 7 to about 25 arrays and from about 14 to about 48 nodes; reusing equal sub-expressions, and cutting taller
        //  trees into stages, moves it further.
        // ============================================================================

        /// <summary>
        ///     The kernel of an everyday formula keeps its vectors in registers, so its call writes about the same few
        ///     kilobytes of stack as a small tree's. Today it writes 5 to 50 KB more, because the JIT spills every temporary.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception while a formula's kernel is past the
        ///     JIT's limit.</exception>
        /// <remarks>
        ///     The bytes written below the caller are exact and do not depend on the machine's load: within a few hundred
        ///     bytes for every kernel whose locals the JIT tracks (most of it the managed calls above the kernel), and a jump
        ///     of 5 KB for the first that has too many. Each formula is compared with a small tree of its own form, since a
        ///     streamed reduction stacks its block buffers too. On .NET 10 every formula but the
        ///     first fails; on .NET 8 the sum of sixteen arrays does.
        /// </remarks>
        [TestMethod, OpenBugs(IssueUrl = "ndexpr-weakspots-2026-12-22-jit-tracked-locals")]
        public void EverydayFormula_KeepsItsVectorsInRegisters()
        {
            const int Slack = 2560;
            var arrays = Enumerable.Range(0, 16).Select(i => Spread(64, 0.5, 0.9, NPTypeCode.Double, i)).ToArray();
            try
            {
                NDExpr[] v = arrays.Select(a => NDExpr.Arr(a)).ToArray();
                NDExpr SumOf(int count) => v.Take(count).Aggregate((x, y) => x + y);
                NDExpr blend = v[0] * v[1] + v[2] * v[3] + v[4] * v[5] + v[6] * v[7];
                long Stack(NDExpr tree) => OpenBugsNDExprReviewTests.StackBytesWrittenBy(() => np.evaluate(tree).Dispose());

                long small = Stack(SumOf(3)), smallMean = Stack(NDExpr.Mean(v[0] * v[1]));
                using (new AssertionScope())
                {
                    foreach (var (formula, tree, control) in new (string, NDExpr, long)[]
                             {
                                 ("a sum of six arrays, which passes", SumOf(6), small),
                                 ("a sum of seven arrays", SumOf(7), small),
                                 ("four images blended by four masks", blend, small),
                                 ("the mean of that blend", NDExpr.Mean(blend), smallMean),
                                 ("bilinear interpolation", Bilinear(v), small),
                                 ("a Lerp of two Lerps", NDExpr.Lerp(NDExpr.Lerp(v[0], v[1], v[4]), NDExpr.Lerp(v[2], v[3], v[4]), v[5]), small),
                                 ("a degree-8 polynomial of one array", Horner(v[0], 8), small),
                                 ("a sum of sixteen arrays", SumOf(16), small),
                                 ("a degree-24 polynomial of one array", Horner(v[0], 24), small),
                             })
                        Stack(tree).Should().BeLessThan(control + Slack,
                            "{0} should compile to a kernel whose vectors stay in registers", formula);
                }
            }
            finally
            {
                foreach (var a in arrays)
                    a.Dispose();
            }
        }

        /// <summary>
        ///     The seventh array costs what the sixth did: the time of a fused sum is proportional to its additions. Today an
        ///     addition of a nine-array sum costs 4 to 5 times one of a six-array sum on .NET 10, and one of a 32-array sum
        ///     about nine times (2 to 4 times on .NET 8).
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception while an addition costs more than twice
        ///     as much in a larger tree.</exception>
        /// <remarks>
        ///     Two trees at a time run in one process with their batches alternating
        ///     (<see cref="OpenBugsOptunaSharpConsumerTests.BestOfAlternatingBatches"/>), over 2,048 elements, so that 32
        ///     operands still fit the second-level cache. With the JIT's limit raised the ratio is about 1, as NumPy's is.
        ///     Calibrated in Release; the test runs alone.
        /// </remarks>
        [TestMethod, DoNotParallelize, OpenBugs(IssueUrl = "ndexpr-weakspots-2026-12-22-seventh-array-cost")]
        public void SumOfManyArrays_CostsPerAdditionWhatASumOfSixDoes()
        {
            var arrays = Enumerable.Range(0, 32).Select(i => Spread(2048, 0.5, 0.9, NPTypeCode.Double, i)).ToArray();
            try
            {
                NDExpr SumOf(int count) => arrays.Take(count).Select(a => NDExpr.Arr(a)).Aggregate((x, y) => x + y);
                NDExpr six = SumOf(6);
                using (new AssertionScope())
                {
                    foreach (int count in new[] { 9, 32 })
                    {
                        NDExpr larger = SumOf(count);
                        var (ofSix, ofMore) = OpenBugsOptunaSharpConsumerTests.BestOfAlternatingBatches(
                            () => np.evaluate(six).Dispose(), () => np.evaluate(larger).Dispose());
                        (ofMore / (count - 1) / (ofSix / 5)).Should().BeLessThan(2.0,
                            $"{count - 1} additions took {ofMore * 1000:F1} us where five took {ofSix * 1000:F1} us");
                    }
                }
            }
            finally
            {
                foreach (var a in arrays)
                    a.Dispose();
            }
        }

        /// <summary>
        ///     Fusing a formula is faster than running its statements: that is what np.evaluate is for. Today a bilinear
        ///     interpolation costs about the same either way on .NET 10, and a degree-24 polynomial nearly twice its 48
        ///     statements: what fusing saves in memory traffic is spent on spills.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception while a fused formula costs more than half
        ///     its statements.</exception>
        /// <remarks>
        ///     The interpolation's statements reuse the weights as a person would write them; both forms dispose every
        ///     temporary. 4,096 float64 elements. With the JIT's limit raised the fused interpolation takes a fifth of its
        ///     statements' time. .NET 8 passes this test: there both formulas are below the limit or barely past it.
        /// </remarks>
        [TestMethod, DoNotParallelize, OpenBugs(IssueUrl = "ndexpr-weakspots-2026-12-22-slower-fused-than-statements")]
        public void EverydayFormula_IsFasterFusedThanAsStatements()
        {
            var a = Enumerable.Range(0, 6).Select(i => Spread(4096, 0.5, 0.9, NPTypeCode.Double, i)).ToArray();
            void BilinearStatements()
            {
                using var ix = np.subtract(1, a[0]);
                using var iy = np.subtract(1, a[1]);
                using var w00 = np.multiply(ix, iy);
                using var w10 = np.multiply(a[0], iy);
                using var w01 = np.multiply(ix, a[1]);
                using var w11 = np.multiply(a[0], a[1]);
                using var p00 = np.multiply(w00, a[2]);
                using var p10 = np.multiply(w10, a[3]);
                using var p01 = np.multiply(w01, a[4]);
                using var p11 = np.multiply(w11, a[5]);
                using var top = np.add(p00, p10);
                using var both = np.add(top, p01);
                using var r = np.add(both, p11);
            }
            void HornerStatements()
            {
                NDArray t = np.multiply(a[0], 0.0137);
                for (int i = 0; i < 24; i++)
                {
                    using var sum = np.add(t, 0.25);
                    t.Dispose();
                    t = np.multiply(sum, a[0]);
                }
                t.Dispose();
            }

            try
            {
                using (new AssertionScope())
                {
                    foreach (var (formula, tree, statements) in new (string, NDExpr, Action)[]
                             {
                                 ("a bilinear interpolation", Bilinear(a.Select(x => NDExpr.Arr(x)).ToArray()), BilinearStatements),
                                 ("a degree-24 polynomial", Horner(a[0], 24), HornerStatements),
                             })
                    {
                        var (fused, unfused) = OpenBugsOptunaSharpConsumerTests.BestOfAlternatingBatches(
                            () => np.evaluate(tree).Dispose(), statements);
                        (fused / unfused).Should().BeLessThan(0.5,
                            $"{formula} took {fused * 1000:F1} us fused and {unfused * 1000:F1} us as statements");
                    }
                }
            }
            finally
            {
                foreach (var x in a)
                    x.Dispose();
            }
        }

        /// <summary>The bilinear interpolation of four corner images by two fraction images, as one tree of 15 nodes.</summary>
        /// <param name="v">fx, fy, p00, p10, p01, p11.</param>
        /// <returns><c>(1-fx)(1-fy) p00 + fx(1-fy) p10 + (1-fx)fy p01 + fx fy p11</c>.</returns>
        private static NDExpr Bilinear(NDExpr[] v)
            => (1 - v[0]) * (1 - v[1]) * v[2] + v[0] * (1 - v[1]) * v[3] + (1 - v[0]) * v[1] * v[4] + v[0] * v[1] * v[5];

        /// <summary>A polynomial by Horner's rule, the usual way to write a fitted curve or a series.</summary>
        /// <param name="x">The variable.</param>
        /// <param name="degree">The degree; the tree has one product and one sum per power.</param>
        /// <returns>The nested products and sums, with coefficients no other test uses.</returns>
        private static NDExpr Horner(NDExpr x, int degree)
        {
            NDExpr t = 0.0137 * x + 0.25;
            for (int i = 1; i < degree; i++)
                t = t * x + (0.1037 + 0.05 * i);
            return t;
        }
    }
}
