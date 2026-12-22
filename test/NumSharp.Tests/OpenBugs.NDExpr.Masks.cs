using System;
using System.Linq;
using AwesomeAssertions.Execution;
using NumSharp.Backends.Iteration;

namespace NumSharp.Tests
{
    public partial class OpenBugsNDExprTests
    {
        // ============================================================================
        //  FINDING 14: where= calls the kernel once per run of true elements, so a scattered mask costs a call per element or two.
        //
        //  16,384 float64, `a + b` into out, microseconds (net10.0); NumPy 2.5.4's np.add(where=) in the last column:
        //    mask              evaluate(where=)   Where(mask, a + b, out)   np.add(where=)    NumPy
        //    half, random            36.5                  3.0                   38.1            63
        //    alternating             46.5                  3.1                   46.6            61
        //    1 in 10, random         10.5                  3.0                   10.8            15
        //    runs of 256              1.9                  3.0                    1.8             5
        //  The masked driver is NumPy's own scheme, and NumSharp runs it faster than NumPy does, eager and fused alike. But a
        //  fused kernel can blend: the same formula spelled as a Where node into the same array takes a twelfth of the time
        //  (a fortieth to a seventieth for float32 / uint8 lanes: 40 us against 1.6 and 0.6), and gives the same bits for any
        //  tree of numbers. Only a tree that holds a delegate needs the skipping driver, because there "not computed" shows.
        //
        //  Neighbour: over short rows np.evaluate(where=) loses to the eager call too. np.multiply over (5000, 3) with a
        //  (5000, 1) mask runs the masked 2-D block kernel (5 to 17 us); the fused kernel is called row by row (60 us). It is
        //  finding 7 under a mask. A mask with a value per element costs both routes the same.
        // ============================================================================

        /// <summary>
        ///     <c>np.evaluate(tree, @out: o, where: mask)</c> with a scattered mask costs about what
        ///     <c>np.evaluate(Where(mask, tree, o), @out: o)</c> does: they write the same bits. Today it takes 12 times as
        ///     long for float64 and up to 70 times for uint8.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception while the keyword costs more than three
        ///     blends.</exception>
        /// <remarks>Both routes are asserted to leave the same array first. A mask of long runs is where the skipping driver
        ///     wins (runs of 256: 1.9 us against 3.0), so a fix would choose by the mask's runs.</remarks>
        [TestMethod, DoNotParallelize, OpenBugs(IssueUrl = "ndexpr-weakspots-2026-12-22-where-keyword-scattered")]
        public void WhereKeyword_WithAScatteredMask_CostsAFewBlends()
        {
            using var draws = Spread(16384, 0, 1, NPTypeCode.Double, 9);
            using var mask = np.less(draws, 0.5);
            using (new AssertionScope())
            {
                foreach (var dtype in new[] { NPTypeCode.Double, NPTypeCode.Byte })
                {
                    using var a = Spread(16384, 1, 9, dtype, 1);
                    using var b = Spread(16384, 1, 9, dtype, 2);
                    using var skipped = np.zeros(new Shape(16384), DType.From(dtype));
                    using var blended = np.zeros(new Shape(16384), DType.From(dtype));
                    NDExpr sum = (NDExpr)a + b, blend = NDExpr.Where(mask, sum, blended);
                    np.evaluate(sum, @out: skipped, where: mask);
                    np.evaluate(blend, @out: blended);
                    np.array_equal(skipped, blended).Should().BeTrue("the two spellings write the same {0} elements", a.dtype);

                    var (keyword, node) = OpenBugsOptunaSharpConsumerTests.BestOfAlternatingBatches(
                        () => np.evaluate(sum, @out: skipped, where: mask), () => np.evaluate(blend, @out: blended));
                    (keyword / node).Should().BeLessThan(3,
                        "{0}: where= took {1:F1} us, the same formula as a Where node {2:F1} us", a.dtype, keyword * 1000, node * 1000);
                }
            }
        }

        /// <summary>
        ///     A masked update of rows of three is not slower through np.evaluate than through the ufunc's own
        ///     <c>where=</c>. Today it takes 4 to 12 times as long: the kernel is called for every selected row.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception while the fused call is the slower
        ///     one.</exception>
        /// <remarks>5,000 points, half of them selected by a (5000, 1) mask. The same with a mask per coordinate is the
        ///     control: there both routes skip element by element and cost the same. Both are checked to write what
        ///     np.multiply writes.</remarks>
        [TestMethod, DoNotParallelize, OpenBugs(IssueUrl = "ndexpr-weakspots-2026-12-22-where-keyword-short-rows")]
        public void WhereKeyword_OverShortRows_IsNotSlowerThanTheUfunc()
        {
            using var flat = Spread(15000, 0.1, 0.9, NPTypeCode.Double, 1);
            using var points = flat.reshape(5000, 3);
            using var rowDraws = Spread(5000, 0, 1, NPTypeCode.Double, 2);
            using var rowMask = np.less(rowDraws, 0.5).reshape(5000, 1);
            using var draws = Spread(15000, 0, 1, NPTypeCode.Double, 3);
            using var fullMask = np.less(draws, 0.5).reshape(5000, 3);
            using var fused = np.zeros(new Shape(5000, 3), np.float64);
            using var eager = np.zeros(new Shape(5000, 3), np.float64);
            using NDArray two = 2.0;
            NDExpr doubled = (NDExpr)points * 2.0;
            using (new AssertionScope())
            {
                foreach (var (what, mask) in new[] { ("a mask per row", rowMask), ("a mask per element, the control", fullMask) })
                {
                    np.evaluate(doubled, @out: fused, where: mask);
                    np.multiply(points, two, @out: eager, where: mask);
                    fused.ToArray<double>().SequenceEqual(eager.ToArray<double>()).Should().BeTrue("{0}: both write the same elements", what);

                    var (evaluate, ufunc) = OpenBugsOptunaSharpConsumerTests.BestOfAlternatingBatches(
                        () => np.evaluate(doubled, @out: fused, where: mask),
                        () => np.multiply(points, two, @out: eager, where: mask));
                    (evaluate / ufunc).Should().BeLessThan(1.5,
                        "{0}: np.evaluate(where=) took {1:F1} us, np.multiply(where=) {2:F1} us", what, evaluate * 1000, ufunc * 1000);
                }
            }
        }
    }
}
