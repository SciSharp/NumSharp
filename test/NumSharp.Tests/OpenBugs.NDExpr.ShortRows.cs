using AwesomeAssertions.Execution;
using NumSharp.Backends.Iteration;

namespace NumSharp.Tests
{
    public partial class OpenBugsNDExprTests
    {
        // ============================================================================
        //  FINDING 7: over short rows the fused kernel is called once per row, and np.evaluate loses to its own statements.
        //
        //  When the operands do not coalesce into one run (a row or a column broadcast over a matrix, some columns of a
        //  wider array, a reversed axis) EvaluateCore drives `iter.ForEach(kernel)`: one delegate call per innermost row, each
        //  with its prologue, its stride tests and a vector loop that a row of 3 never enters. The engine's own ufuncs have a
        //  2-D block kernel for this (NDIterRef.ForEachRows, DirectILKernelGenerator.InnerLoop2D): one call for the whole
        //  block, with patterns for a repeated row and a repeated value. The fused emitter never got one. Microseconds,
        //  net10.0, eager = the same statements through np.*:
        //
        //                                                       fused      eager      NumPy 2.5.4
        //    (img - mean) / std, float32 (224, 224, 3)            495         84          546
        //    rgba * gain + 1, float32 (224, 224, 4)               483         57          497
        //    x * row + row2, float64 (16000, 3)                   159         20          100
        //    (x - row) / column, float64 (16000, 3)               165         37          197
        //    three columns of six: y * 2 + 1                      112         16           53
        //    pairwise (n, 1, 3) - (1, m, 3), squared              139         17           96
        //    reversed columns * 2 + x, (16000, 3)                 156         17           66
        //    sum((p - c)^2) over (16000, 3), streamed             140         19           64
        //    sum((p - c)^2, axis=1), and axis=0                   280, 256   154, 132     156, 152
        //    control: (3, 16000) * column + column                6.7         13           15
        //
        //  So the most common shapes of image and geometry code, three or four values per row, are 4 to 9 times slower fused
        //  than unfused, and mostly slower than NumPy. At 32 values per row the two are about even. The fix: a 2-D form of
        //  GenerateFusedInnerLoop driven through ForEachRows, as the binary ufuncs have.
        // ============================================================================

        /// <summary>
        ///     Normalizing a channel-last image, <c>(img - mean) / std</c>, the first line of most vision code, is not slower
        ///     fused than as its two statements. Today it takes six times as long.
        /// </summary>
        /// <exception cref="System.Exception">The assertion framework's failure exception while the fused call is the slower
        ///     one.</exception>
        /// <remarks>float32, (224, 224, 3) with (3,), the usual sizes; the four-channel gain is the same shape with a row that
        ///     fills one vector.</remarks>
        [TestMethod, DoNotParallelize, OpenBugs(IssueUrl = "ndexpr-weakspots-2026-12-22-channel-last-image")]
        public void ChannelLastImage_IsNotSlowerFusedThanAsStatements()
        {
            using var pixels = Spread(224 * 224 * 3, 0, 1, NPTypeCode.Single, 1);
            using var image = pixels.reshape(224, 224, 3);
            using var mean = Spread(3, 0.4, 0.5, NPTypeCode.Single, 2);
            using var std = Spread(3, 0.2, 0.3, NPTypeCode.Single, 3);
            using var rgbaPixels = Spread(224 * 224 * 4, 0, 1, NPTypeCode.Single, 4);
            using var rgba = rgbaPixels.reshape(224, 224, 4);
            using var gain = Spread(4, 0.9, 1.1, NPTypeCode.Single, 5);
            using (new AssertionScope())
            {
                ShouldCostAtMost(1.0, "(img - mean) / std", ((NDExpr)image - mean) / std, () =>
                {
                    using var centered = np.subtract(image, mean);
                    np.divide(centered, std).Dispose();
                });
                ShouldCostAtMost(1.0, "rgba * gain + 1", (NDExpr)rgba * gain + 1f, () =>
                {
                    using var scaled = np.multiply(rgba, gain);
                    np.add(scaled, 1f).Dispose();
                });
            }
        }

        /// <summary>
        ///     A matrix of three columns with a row, a column, a slice or a reversed axis is not slower fused than as
        ///     statements. Today each of these forms takes 4 to 9 times as long.
        /// </summary>
        /// <exception cref="System.Exception">The assertion framework's failure exception while a fused form is the slower
        ///     one.</exception>
        /// <remarks>48,000 float64 values in rows of three. Each form reaches the row-at-a-time driver for another reason, so
        ///     all five are asked. The control, the same rows laid out the long way, is in the file's table: fused, it is
        ///     twice as fast as its statements.</remarks>
        [TestMethod, DoNotParallelize, OpenBugs(IssueUrl = "ndexpr-weakspots-2026-12-22-short-rows")]
        public void RowsOfThree_AreNotSlowerFusedThanAsStatements()
        {
            using var flat = Spread(48000, 0.5, 0.9, NPTypeCode.Double, 1);
            using var x = flat.reshape(16000, 3);
            using var row = Spread(3, 0.5, 0.9, NPTypeCode.Double, 2);
            using var row2 = Spread(3, 0.5, 0.9, NPTypeCode.Double, 3);
            using var column = Spread(16000, 0.5, 0.9, NPTypeCode.Double, 4).reshape(16000, 1);
            using var wide = Spread(96000, 0.5, 0.9, NPTypeCode.Double, 5).reshape(16000, 6);
            using var three = wide["..., :3"];
            using var reversed = x["..., ::-1"];
            using var left = Spread(126 * 3, 0.5, 0.9, NPTypeCode.Double, 6).reshape(126, 1, 3);
            using var right = Spread(127 * 3, 0.5, 0.9, NPTypeCode.Double, 7).reshape(1, 127, 3);
            using (new AssertionScope())
            {
                ShouldCostAtMost(1.0, "x * row + row2", (NDExpr)x * row + row2, () =>
                {
                    using var t = np.multiply(x, row);
                    np.add(t, row2).Dispose();
                });
                ShouldCostAtMost(1.0, "(x - row) / column", ((NDExpr)x - row) / column, () =>
                {
                    using var t = np.subtract(x, row);
                    np.divide(t, column).Dispose();
                });
                ShouldCostAtMost(1.0, "three columns of six, y * 2 + 1", (NDExpr)three * 2.0 + 1.0, () =>
                {
                    using var t = np.multiply(three, 2.0);
                    np.add(t, 1.0).Dispose();
                });
                ShouldCostAtMost(1.0, "reversed columns * 2 + x", (NDExpr)reversed * 2.0 + x, () =>
                {
                    using var t = np.multiply(reversed, 2.0);
                    np.add(t, x).Dispose();
                });
                ShouldCostAtMost(1.0, "pairwise differences squared", NDExpr.Square((NDExpr)left - right), () =>
                {
                    using var t = np.subtract(left, right);
                    np.square(t).Dispose();
                });
            }
        }

        /// <summary>
        ///     Squared distances of 3-D points are not slower fused than as statements, whether summed over everything, per
        ///     point or per coordinate. Today the full sum takes seven times as long and the two axis sums about twice.
        /// </summary>
        /// <exception cref="System.Exception">The assertion framework's failure exception while a fused reduction is the
        ///     slower one.</exception>
        /// <remarks>A streamed reduction runs the same fused kernel over blocks, so it inherits the row-at-a-time driver;
        ///     the row broadcast is what keeps the operands from coalescing.</remarks>
        [TestMethod, DoNotParallelize, OpenBugs(IssueUrl = "ndexpr-weakspots-2026-12-22-short-row-reductions")]
        public void DistancesOfPoints_AreNotSlowerFusedThanAsStatements()
        {
            using var flat = Spread(48000, 0.5, 0.9, NPTypeCode.Double, 1);
            using var points = flat.reshape(16000, 3);
            using var center = Spread(3, 0.5, 0.9, NPTypeCode.Double, 2);
            NDExpr squares = NDExpr.Square((NDExpr)points - center);
            using (new AssertionScope())
            {
                ShouldCostAtMost(1.0, "sum((p - c)^2)", NDExpr.Sum(squares), () =>
                {
                    using var d = np.subtract(points, center);
                    using var s = np.square(d);
                    np.sum(s).Dispose();
                });
                ShouldCostAtMost(1.0, "sum((p - c)^2, axis=1)", NDExpr.Sum(squares, 1), () =>
                {
                    using var d = np.subtract(points, center);
                    using var s = np.square(d);
                    np.sum(s, 1).Dispose();
                });
                ShouldCostAtMost(1.0, "sum((p - c)^2, axis=0)", NDExpr.Sum(squares, 0), () =>
                {
                    using var d = np.subtract(points, center);
                    using var s = np.square(d);
                    np.sum(s, 0).Dispose();
                });
            }
        }
    }
}
