using System;
using System.Linq;
using AwesomeAssertions.Execution;
using NumSharp.Backends.Iteration;

namespace NumSharp.Tests
{
    public partial class OpenBugsNDExprTests
    {
        // ============================================================================
        //  FINDING 14 (fixed 2026-12-23): where= called the kernel once per run of true elements, so a scattered mask cost a call per
        //  element or two.
        //
        //  16,384 float64, `a + b` into out, microseconds (net10.0); NumPy 2.5.4's np.add(where=) in the last column:
        //    mask              before    now    Where(mask, a + b, out)   np.add(where=)    NumPy
        //    half, random       36.5     5.6             2.7                   32             54
        //    alternating        46.5     5.6             2.7                   45             56
        //    1 in 10, random    10.5     5.5             2.5                   10             14
        //    runs of 256         1.9     2.3             2.5                    1.4            4.5
        //  Half of them at random, float32: 40 before, 3.4 now, 1.3 as a node; uint8: 40, 4.6 and 0.6.
        //
        //  A block that lies in the first-level cache is computed in the way that suits its mask (NDIter.Execution.MaskedRuns.cs): run
        //  by run, or the selected elements taken together, or all of it and the selected ones stored. A node that selects writes every
        //  element of its result, the masked one never touches an element that is not selected, because another thread may be writing it:
        //  that is the rest of the difference, and the largest for bytes, for which AVX2 has no store that skips lanes.
        //  The eager functions keep NumPy's loop, a call per run: which NaN comes out depends on where in a run its element stands.
        //
        //  Neighbour: over short rows np.evaluate(where=) lost to the eager call as well. np.multiply over (5000, 3) with a (5000, 1)
        //  mask runs a kernel with a loop for the rows inside (4 us); the fused kernel was called row by row (60 to 70 us) and is
        //  called for blocks of 320 rows now (5 us). More tests: NDEvaluateMaskTests, SelectedElementsTests.
        // ============================================================================

        /// <summary>
        ///     Regression pin (fixed 2026-12-23): <c>np.evaluate(tree, @out: o, where: mask)</c> with a scattered mask calls the kernel
        ///     once per block of 8 KB. It called it once per run of selected elements: some 4,000 times here, which took 12 times as
        ///     long as <c>Where(mask, tree, o)</c> for float64 and up to 70 times for uint8.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when the calls grow with the mask's runs
        ///     again, or the two spellings leave different arrays.</exception>
        [TestMethod]
        public void WhereKeyword_WithAScatteredMask_CostsAFewBlends()
        {
            using var draws = Spread(16384, 0, 1, NPTypeCode.Double, 9);
            using var mask = np.less(draws, 0.5);
            bool[] chosen = mask.ToArray<bool>();
            chosen.Where((selected, i) => selected && (i == 0 || !chosen[i - 1])).Count().Should().BeGreaterThan(3500, "the mask is scattered");
            using (new AssertionScope())
            {
                foreach (var (dtype, blocks) in new[] { (NPTypeCode.Double, 16), (NPTypeCode.Single, 8), (NPTypeCode.Byte, 2) })
                {
                    using var a = Spread(16384, 1, 9, dtype, 1);
                    using var b = Spread(16384, 1, 9, dtype, 2);
                    using var skipped = np.zeros(new Shape(16384), DType.From(dtype));
                    using var blended = np.zeros(new Shape(16384), DType.From(dtype));
                    NDExpr sum = (NDExpr)a + b;
                    long before = NDIterRef.RunCalls;
                    np.evaluate(sum, @out: skipped, where: mask);
                    (NDIterRef.RunCalls - before).Should().Be(blocks, "{0}: 16,384 elements in blocks of 8 KB", dtype);
                    np.evaluate(NDExpr.Where(mask, sum, blended), @out: blended);
                    np.array_equal(skipped, blended).Should().BeTrue("the two spellings write the same {0} elements", dtype);
                }
            }
        }

        /// <summary>
        ///     Regression pin (fixed 2026-12-23): a masked update of rows of three calls the kernel once per block of rows, under a mask
        ///     per row and under one per element. It called it for every selected row, or for every run within a row, which took 4 to
        ///     12 times as long as the ufunc's own <c>where=</c>.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when the calls grow with the rows again, or the
        ///     elements are not those np.multiply writes.</exception>
        /// <remarks>5,000 points, half of them selected. With a mask per row a block is a whole number of rows and of vectors: 320 rows,
        ///     960 doubles. With one per element all the arrays are one run, cut into 15 even pieces.</remarks>
        [TestMethod]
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
                foreach (var (what, mask, blocks) in new[] { ("a mask per row", rowMask, 16), ("a mask per element", fullMask, 15) })
                {
                    long before = NDIterRef.RunCalls;
                    np.evaluate(doubled, @out: fused, where: mask);
                    (NDIterRef.RunCalls - before).Should().Be(blocks, "{0}: 15,000 elements in blocks of 8 KB", what);
                    np.multiply(points, two, @out: eager, where: mask);
                    fused.ToArray<double>().SequenceEqual(eager.ToArray<double>()).Should().BeTrue("{0}: both write the same elements", what);
                }
            }
        }
    }
}
