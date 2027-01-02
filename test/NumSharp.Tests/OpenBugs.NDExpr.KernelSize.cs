using System;
using System.Linq;
using AwesomeAssertions.Execution;
using NumSharp.Backends.Iteration;

namespace NumSharp.Tests
{
    public partial class OpenBugsNDExprTests
    {
        // ============================================================================
        //  FINDING 6: a tree of 7 arrays, or of some 14 nodes, ran 4 to 9 times slower per element than a smaller one.
        //  FIXED 2026-12-22.
        //
        //  RyuJIT tracks at most 1,024 local variables of a method (JitMaxLocalsToTrack); past that, untracked ones live on
        //  the stack and every vector of the inner loop is stored and loaded again around each operation. ONE DynamicMethod
        //  held five loops (contiguous, broadcast pattern, two gathers, strided) with four or five copies of the tree each,
        //  so an ordinary formula filled the table. The cliff was mostly .NET 10's: its JIT makes more locals of the same IL,
        //  and the limit that .NET 8 met at 11 arrays or some 40 nodes arrived at 7 arrays or 14 nodes. Past it, the frame
        //  grew with the square of the operands and ended the process at some 90 arrays
        //  (OpenBugsNDExprReviewTests.FusedKernel_StackFrame_DoesNotGrowWithTheTree).
        //
        //  Now each memory pattern has a method of its own, compiled when a call needs it (DirectILKernelGenerator.FusedLoop.cs),
        //  and a tree of more than some twenty operations runs as several kernels over blocks of elements (NDExpr.Blocks.cs).
        //  4,096 float64 elements, microseconds per call:
        //
        //                                          .NET 10 before    now     .NET 8 before    now
        //    sum of 6 arrays                             1.8          1.8          2.1          2.0
        //    sum of 7 arrays                            13            1.8          1.8          1.8
        //    sum of 32 arrays                          138           10           41           11
        //    sum of 64 arrays                          417           42          134           47    (out of the L1 cache)
        //    a degree-8 polynomial of ONE array         37            2.9          4.4          2.9
        //    a degree-24 polynomial                    134            8.7         20            8.4
        //    a degree-128 polynomial                  1092           48          308           46
        //    blend of four images, 8 arrays             13            2.0          2.0          2.0
        //    bilinear interpolation, 6 arrays           20            2.8          2.8          2.7
        //    three Gelu layers, float32                 73           14           34           13
        //    eight Exp in a row, float32                94           21           59           17
        //
        //  The first evaluation of a new tree became cheaper by more than that, because it compiles one loop and not five:
        //  a*b + c from 2.1 to 0.4 ms, a sum of 64 arrays from 55 to 1.2.
        //
        //  Two more pins held the same finding by the clock (an addition of a 9- or 32-array sum costs what one of a 6-array sum
        //  does; the interpolation and the degree-24 polynomial are faster fused than as statements). What they measured
        //  follows from the frames asserted here and from the number of kernels in NDEvaluateLargeTreeTests, which do not
        //  depend on how busy the machine is.
        // ============================================================================

        /// <summary>
        ///     Regression pin (fixed 2026-12-22): a kernel keeps its vectors in registers whatever the size of its formula, so that
        ///     every call writes the same few kilobytes of stack as a small tree's. A formula past the JIT's limit wrote 5 to
        ///     50 KB more, and a sum of 32 arrays 294 KB.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when a formula's vectors go to the
        ///     stack.</exception>
        /// <remarks>
        ///     A call writes some 3.5 KB for every formula, most of it the managed calls above the kernel. The loop over the parts of a
        ///     large formula, while the JIT has not optimized it, calls into the runtime now and then, which saves all registers: 7 KB
        ///     more. The JIT puts that off as long as other tests compile new methods and has their methods to optimize before, so the
        ///     test runs alone, evaluates often enough first, and gives a formula that is still above its limit up to five seconds
        ///     more. A garbage collection or a refill of the buffer pool on the measuring thread writes deeper, never less deep, so
        ///     the smallest of a few measurements is the call's own. Each formula is compared with a small tree of its own form, since
        ///     a streamed reduction stacks its block buffers too, and the numbers of its literals, 16 bytes each and written once, are
        ///     not the kernel's. The arrays are long enough for the blocks of a divided formula to come from the buffer pool: those of
        ///     short rows are on the stack on purpose.
        /// </remarks>
        [TestMethod, DoNotParallelize]
        public void EverydayFormula_KeepsItsVectorsInRegisters()
        {
            const int Slack = 1536;   // the buffer pool's calls among it: spilled vectors take 5 KB and more
            var arrays = Enumerable.Range(0, 200).Select(i => Spread(640, 0.5, 0.9, NPTypeCode.Double, i)).ToArray();
            var singles = arrays.Take(2).Select(a => a.astype(NPTypeCode.Single)).ToArray();
            try
            {
                NDExpr[] v = arrays.Select(a => NDExpr.Arr(a)).ToArray();
                NDExpr SumOf(int count) => v.Take(count).Aggregate((x, y) => x + y);
                NDExpr blend = v[0] * v[1] + v[2] * v[3] + v[4] * v[5] + v[6] * v[7];
                NDExpr layers = singles[0];
                for (int i = 0; i < 3; i++)
                    layers = NDExpr.Gelu(layers * singles[1] + 0.5f);
                long Stack(NDExpr tree, long enough = 0)
                {
                    const int Some = 6, More = 40;
                    long least = long.MaxValue;
                    for (int i = 0; i < (enough == 0 ? Some : More) && least > enough; i++)
                    {
                        if (i >= Some)
                        {
                            // Not enough yet: code that is still to be optimized, or vectors on the stack, which no waiting changes.
                            for (int k = 0; k < 30; k++)
                                np.evaluate(tree).Dispose();
                            System.Threading.Thread.Sleep(120);
                        }

                        least = System.Math.Min(least, OpenBugsNDExprReviewTests.StackBytesWrittenBy(() => np.evaluate(tree).Dispose()));
                    }

                    return least;
                }

                // A method is optimized after 30 calls, 30 more that count its branches, and each time 100 ms without a new method.
                for (int turn = 0; turn < 4; turn++)
                {
                    foreach (var tree in new[] { SumOf(3), SumOf(32), NDExpr.Mean(v[0] * v[1]) })
                        for (int i = 0; i < 40; i++)
                            np.evaluate(tree).Dispose();
                    System.Threading.Thread.Sleep(150);
                }

                long small = Stack(SumOf(3)), smallMean = Stack(NDExpr.Mean(v[0] * v[1])), smallFloat = Stack(NDExpr.Exp(singles[0]));
                using (new AssertionScope())
                {
                    foreach (var (formula, tree, control) in new (string, NDExpr, long)[]
                             {
                                 ("a sum of six arrays, which always passed", SumOf(6), small),
                                 ("a sum of seven arrays", SumOf(7), small),
                                 ("a sum of sixteen arrays", SumOf(16), small),
                                 ("a sum of twenty-one arrays, the most in one kernel", SumOf(21), small),
                                 ("a sum of thirty-two arrays", SumOf(32), small),
                                 ("a sum of two hundred arrays", SumOf(200), small),
                                 ("four images blended by four masks", blend, small),
                                 ("the mean of that blend", NDExpr.Mean(blend), smallMean),
                                 ("bilinear interpolation", Bilinear(v), small),
                                 ("a Lerp of two Lerps", NDExpr.Lerp(NDExpr.Lerp(v[0], v[1], v[4]), NDExpr.Lerp(v[2], v[3], v[4]), v[5]), small),
                                 ("a degree-8 polynomial of one array", Horner(v[0], 8), small),
                                 ("a degree-24 polynomial of one array", Horner(v[0], 24), small),
                                 ("a degree-500 polynomial of one array", Horner(v[0], 500), small),
                                 ("three Gelu layers", layers, smallFloat),
                             })
                    {
                        long limit = control + Slack + tree.GetProgram(null).AuxSlots * NDExprParamPlan.SlotBytes;
                        Stack(tree, limit - 1).Should().BeLessThan(limit, "{0} should compile to kernels whose vectors stay in registers", formula);
                    }
                }
            }
            finally
            {
                foreach (var a in arrays.Concat(singles))
                    a.Dispose();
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
