using AwesomeAssertions.Execution;
using NumSharp.Backends.Iteration;
using NumSharp.Tests.Backends.Iterators;

namespace NumSharp.Tests
{
    public partial class OpenBugsNDExprTests
    {
        // ============================================================================
        //  FINDING 7 (fixed 2026-12-23): over short rows the fused kernel was called once per row, and np.evaluate lost to its
        //  own statements.
        //
        //  When the operands do not form one run (a row or a column broadcast over a matrix, some columns of a wider array, a
        //  reversed axis), the iterator hands out a row at a time: a call, its prologue and its stride tests for three elements
        //  that never fill a vector. The most common shapes of image and geometry code ran 4 to 9 times slower fused than unfused.
        //
        //  The rows are a few long runs now (NDIter.Execution.Runs.cs): a row that repeats is read from a pattern written once, one
        //  that lies apart is copied into a block of the first-level cache together with the others, and the kernel runs over
        //  some thousand adjacent elements at a time. Microseconds, net10.0:
        //
        //                                                       fused was   fused is   as statements
        //    (img - mean) / std, float32 (224, 224, 3)              510         18          69
        //    rgba * gain + 1, float32 (224, 224, 4)                 479         12          42
        //    x * row + row2, float64 (16000, 3)                     173        6.3          18
        //    (x - row) / column, float64 (16000, 3)                 176         27          32
        //    three columns of six: y * 2 + 1                        126        9.5          14
        //    reversed columns * 2 + x, (16000, 3)                   163         11          15
        //    a transposed matrix * 2 + x, (16000, 3)                192         17         151
        //    pairwise (n, 1, 3) - (1, m, 3), squared                145         11          14
        //    three columns of six as the result                     155        8.2          18
        //    sum((p - c)^2) over (16000, 3)                         144        9.2          17
        //    sum((p - c)^2, axis=1), and axis=0                263, 245   127, 106    131, 120
        //    control: (3, 16000) * column + column                  5.7        5.6          11
        //
        //  From 5 (float64) to 20 (one-byte dtypes) times faster at three elements a row, the two ways meet near 768 copied bytes a
        //  row; beyond, there is a call per row as before. The pins hold what the numbers follow from, the number of kernel calls.
        //  Every layout, dtype and limit is in NDEvaluateShortRowTests.
        // ============================================================================

        /// <summary>
        ///     Asserts that an expression over many short rows takes a given number of kernel calls over long runs, and that it is its
        ///     statements' value.
        /// </summary>
        /// <param name="runs">The calls: the elements by the length of a run, 8 KB of the largest dtype in whole rows and, where they
        ///     fit, whole turns of 64.</param>
        /// <param name="formula">What to call it in a failure.</param>
        /// <param name="tree">The expression.</param>
        /// <param name="statements">The same as np.* calls.</param>
        /// <exception cref="System.Exception">The assertion framework's failure exception for another number of calls (0: a call per
        ///     row) or another value.</exception>
        private static void ShouldTakeRuns(long runs, string formula, NDExpr tree, System.Func<NDArray> statements)
        {
            long before = NDIterRef.RunCalls;
            using var fused = np.evaluate(tree);
            (NDIterRef.RunCalls - before).Should().Be(runs, "{0}", formula);
            using var unfused = statements();
            NDEvaluateSharedNodeTests.Text(fused).Should().Be(NDEvaluateSharedNodeTests.Text(unfused), "{0}", formula);
        }

        /// <summary>
        ///     Regression pin (fixed 2026-12-23): normalizing a channel-last image, <c>(img - mean) / std</c>, the first line of most
        ///     vision code, takes a kernel call per 640 pixels. It took one per pixel, and six times as long as its two statements.
        /// </summary>
        /// <exception cref="System.Exception">The assertion framework's failure exception when the pixels are computed one by one, or
        ///     for a wrong value.</exception>
        /// <remarks>The four-channel gain is the same shape with a row that fills one vector.</remarks>
        [NDScoped]
        [TestMethod]
        public void ChannelLastImage_IsNotSlowerFusedThanAsStatements()
        {
            NDArray image = Spread(100 * 64 * 3, 0, 1, NPTypeCode.Single, 1).reshape(100, 64, 3), rgba = Spread(100 * 64 * 4, 0, 1, NPTypeCode.Single, 4).reshape(100, 64, 4);
            NDArray mean = Spread(3, 0.4, 0.5, NPTypeCode.Single, 2), std = Spread(3, 0.2, 0.3, NPTypeCode.Single, 3), gain = Spread(4, 0.9, 1.1, NPTypeCode.Single, 5);
            using (new AssertionScope())
            {
                ShouldTakeRuns(10, "(img - mean) / std", ((NDExpr)image - mean) / std, () => np.divide(np.subtract(image, mean), std));
                ShouldTakeRuns(13, "rgba * gain + 1", (NDExpr)rgba * gain + 1f, () => np.add(np.multiply(rgba, gain), 1f));
            }
        }

        /// <summary>
        ///     Regression pin (fixed 2026-12-23): a matrix of three columns with a row, a column, a slice or a reversed axis is computed
        ///     in runs of 320 rows. Each of these forms was computed row by row, for a reason of its own, and took 4 to 9 times as long
        ///     as its statements.
        /// </summary>
        /// <exception cref="System.Exception">The assertion framework's failure exception when a form is computed row by row, or for a
        ///     wrong value.</exception>
        /// <remarks>The control, the same rows laid out the long way, is three calls of the kernel and stays so.</remarks>
        [NDScoped]
        [TestMethod]
        public void RowsOfThree_AreNotSlowerFusedThanAsStatements()
        {
            NDArray x = Spread(4800, 0.5, 0.9, NPTypeCode.Double, 1).reshape(1600, 3), row = Spread(3, 0.5, 0.9, NPTypeCode.Double, 2), row2 = Spread(3, 0.5, 0.9, NPTypeCode.Double, 3);
            NDArray column = Spread(1600, 0.5, 0.9, NPTypeCode.Double, 4).reshape(1600, 1), three = Spread(9600, 0.5, 0.9, NPTypeCode.Double, 5).reshape(1600, 6)["..., :3"], reversed = x["..., ::-1"];
            NDArray left = Spread(40 * 3, 0.5, 0.9, NPTypeCode.Double, 6).reshape(40, 1, 3), right = Spread(40 * 3, 0.5, 0.9, NPTypeCode.Double, 7).reshape(1, 40, 3);
            using (new AssertionScope())
            {
                ShouldTakeRuns(5, "x * row + row2", (NDExpr)x * row + row2, () => np.add(np.multiply(x, row), row2));
                ShouldTakeRuns(5, "(x - row) / column", ((NDExpr)x - row) / column, () => np.divide(np.subtract(x, row), column));
                ShouldTakeRuns(5, "three columns of six, y * 2 + 1", (NDExpr)three * 2.0 + 1.0, () => np.add(np.multiply(three, 2.0), 1.0));
                ShouldTakeRuns(5, "reversed columns * 2 + x", (NDExpr)reversed * 2.0 + x, () => np.add(np.multiply(reversed, 2.0), x));
                ShouldTakeRuns(5, "pairwise differences squared", NDExpr.Square((NDExpr)left - right), () => np.square(np.subtract(left, right)));
                NDArray turned = Spread(4800, 0.5, 0.9, NPTypeCode.Double, 1).reshape(3, 1600), ofThree = row.reshape(3, 1);
                ShouldTakeRuns(0, "the control, three rows of 1600", (NDExpr)turned * ofThree + ofThree, () => np.add(np.multiply(turned, ofThree), ofThree));
            }
        }

        /// <summary>
        ///     Regression pin (fixed 2026-12-23): the squared distances that a sum adds up, over everything, per point or per
        ///     coordinate, are added while they are in the cache and never written. They were computed point by point into an array
        ///     first, and the full sum took seven times as long as its statements, the two axis sums twice.
        /// </summary>
        /// <exception cref="System.Exception">The assertion framework's failure exception when the squares are written, or for a wrong
        ///     value.</exception>
        [NDScoped]
        [TestMethod]
        public void DistancesOfPoints_AreNotSlowerFusedThanAsStatements()
        {
            NDArray points = Spread(4800, 0.5, 0.9, NPTypeCode.Double, 1).reshape(1600, 3), center = Spread(3, 0.5, 0.9, NPTypeCode.Double, 2);
            NDExpr squares = NDExpr.Square((NDExpr)points - center);
            using (new AssertionScope())
            {
                foreach (var (formula, tree, statements) in new (string, NDExpr, System.Func<NDArray>)[]
                         {
                             ("sum((p - c)^2)", NDExpr.Sum(squares), () => np.sum(np.square(np.subtract(points, center)))),
                             ("sum((p - c)^2, axis=1)", NDExpr.Sum(squares, 1), () => np.sum(np.square(np.subtract(points, center)), 1)),
                             ("sum((p - c)^2, axis=0)", NDExpr.Sum(squares, 0), () => np.sum(np.square(np.subtract(points, center)), 0)),
                         })
                {
                    int streams = NDExpr.StreamingReductions;
                    ShouldTakeRuns(0, formula, tree, statements);
                    NDExpr.StreamingReductions.Should().Be(streams + 1, "{0} is streamed", formula);
                }
            }
        }
    }
}
