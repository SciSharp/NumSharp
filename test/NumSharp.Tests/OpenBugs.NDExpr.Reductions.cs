using System;
using AwesomeAssertions.Execution;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Unmanaged.Pooling;

namespace NumSharp.Tests
{
    public partial class OpenBugsNDExprTests
    {
        // ============================================================================
        //  FINDING 13: fused reductions keep two promises for one layout and two dtypes only.
        //
        //  "One pass, no temporary" (evaluate.md, the class docs) holds when every operand is dense in ONE memory order
        //  (CanStreamChild). A row or column broadcast over a matrix, some columns of a wider array, a stride, a reversed
        //  axis, a C array beside an F one: the child is materialized, a temporary of the operands' size, and the call gains
        //  nothing over its statements (0.8 to 1.5 times their time, reversed axes the slowest).
        //
        //  15 reductions over a computed child, flat / axis 0 / axis 1, 9 dtypes, 32,768 elements: fused time over statements':
        //    - float64 / float32 are faster fused, except NanMean (2.1 to 3.6 times SLOWER), Var and Std (1.1 to 1.4) and
        //      Prod along the last axis (2.1). Var / Std / NanMean run scalar loops written before np.var and np.nanmean
        //      became statement-for-statement ports; the comment "These CANNOT delegate" describes the old functions.
        //    - integers: Sum and Mean along an axis 1.4 to 6 times slower, Var 1.8 to 6, NanMean up to 14 (a scalar fold).
        //    - bool: Mean 6 to 14 times (the fraction of a mask), Min / Max / NanSum up to 20.
        //    - float16: Sum, Mean, NanSum, Prod 3 to 7 times, Min / Max along an axis 6.
        //    - Ptp, ArgMax, NanMax, Any, All, CountNonzero hold their own.
        //  A reduction of a PLAIN array is not handed to its function, as a single elementwise node is (NDExpr.DirectOp.cs):
        //  np.evaluate(Sum(x)) takes 2.4 times np.sum(x), Var 2, Any 3, NanMean 3.5 to 12, float16 Max along an axis 50.
        //  Var, Std, NanMean and the weighted Average refuse float16 and decimal, which np.* compute.
        //
        //  The fix: hand Var / Std / NanMean / integer and bool folds to the engine's functions over the streamed blocks, and
        //  feed the stream from the 2-D block driver when the operands do not form one run.
        // ============================================================================

        /// <summary>
        ///     A flat <c>Sum</c> of a computed expression takes no buffer of the operands' size, whatever their layout. Today
        ///     only operands dense in one common order are streamed; the others allocate a temporary, as the statements do.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception while a layout allocates more buffers
        ///     than the dense case.</exception>
        /// <remarks>
        ///     Counted exactly: the pool's buffer takes of one warmed-up call, compared with the dense call's (the result's own
        ///     buffer). The counters are process-wide, so the test runs alone.
        /// </remarks>
        [TestMethod, DoNotParallelize, OpenBugs(IssueUrl = "ndexpr-weakspots-2026-12-22-reduction-materializes")]
        public void SumOfAnExpression_NeedsNoTemporary_OnAnyLayout()
        {
            using var m = Spread(4096, 0.1, 0.9, NPTypeCode.Double, 1).reshape(64, 64);
            using var m2 = Spread(4096, 0.1, 0.9, NPTypeCode.Double, 2).reshape(64, 64);
            using var row = Spread(64, 0.1, 0.9, NPTypeCode.Double, 3);
            using var column = Spread(64, 0.1, 0.9, NPTypeCode.Double, 4).reshape(64, 1);
            using var wide = Spread(6400, 0.1, 0.9, NPTypeCode.Double, 5).reshape(64, 100);
            using var part = wide["..., :64"];
            using var flat = Spread(8192, 0.1, 0.9, NPTypeCode.Double, 6);
            using var everySecond = flat["::2"];
            using var transposed = m2.T;

            long Takes(NDExpr tree)
            {
                np.evaluate(tree).Dispose();   // compile, and fill any first-use cache
                np.evaluate(tree).Dispose();
                long before = SizeBucketedBufferPool.Hits + SizeBucketedBufferPool.Misses + SizeBucketedBufferPool.ZeroedAllocs;
                np.evaluate(tree).Dispose();
                return SizeBucketedBufferPool.Hits + SizeBucketedBufferPool.Misses + SizeBucketedBufferPool.ZeroedAllocs - before;
            }

            long dense = Takes(NDExpr.Sum((NDExpr)m * m2));
            using (new AssertionScope())
            {
                foreach (var (layout, child) in new (string, NDExpr)[]
                         {
                             ("a matrix and a broadcast row", (NDExpr)m * row),
                             ("a matrix and a broadcast column", (NDExpr)m * column),
                             ("64 columns of 100", NDExpr.Square(part)),
                             ("every second element", (NDExpr)everySecond * 2.0),
                             ("a C matrix and a transposed one", (NDExpr)m * transposed),
                         })
                {
                    long takes = Takes(NDExpr.Sum(child));
                    takes.Should().BeLessThanOrEqualTo(dense, "the sum of {0} is one pass too, with no buffer but the result's", layout);
                }
            }
        }

        /// <summary>
        ///     Var, Std, NanMean and the weighted Average compute float16, at float16, as NumPy does. Today each raises
        ///     <see cref="NotSupportedException"/> and sends the caller to the eager function, which has computed it since
        ///     the port of NumPy's half loops.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception while a reduction refuses
        ///     float16.</exception>
        /// <remarks>NumPy 2.5.4 for [1, 2, 4, 9]: var 9.5, std 3.08203125, average with weights [1, 2, 3, 4] 5.30078125;
        ///     nanmean of [1, nan, 4] 2.5. Decimal, NumSharp's own dtype, is refused too; np.var of a decimal array is the
        ///     reference there.</remarks>
        [TestMethod, OpenBugs(IssueUrl = "ndexpr-weakspots-2026-12-22-half-statistics-refused")]
        public void HalfStatistics_AreComputed()
        {
            using var h = np.array(new double[] { 1, 2, 4, 9 }).astype(np.float16);
            using var weights = np.array(new double[] { 1, 2, 3, 4 }).astype(np.float16);
            using var gap = np.array(new[] { 1, double.NaN, 4 }).astype(np.float16);
            using var money = np.array(new decimal[] { 1, 2, 4, 9 });
            using (new AssertionScope())
            {
                foreach (var (what, tree, eager, numPy) in new (string, NDExpr, Func<NDArray>, double)[]
                         {
                             ("var(float16)", NDExpr.Var(h), () => np.var(h), 9.5),
                             ("std(float16)", NDExpr.Std(h), () => np.std(h), 3.08203125),
                             ("nanmean(float16)", NDExpr.NanMean(gap), () => np.nanmean(gap), 2.5),
                             ("average(float16)", NDExpr.Average(h, weights), () => np.average(h, weights: weights), 5.30078125),
                             ("var(decimal)", NDExpr.Var(money), () => np.var(money), 9.5),
                         })
                {
                    using (var reference = eager())
                        ((double)reference).Should().Be(numPy, "the control: np.{0}", what);
                    double value = double.NaN;
                    Action act = () =>
                    {
                        using var r = np.evaluate(tree);
                        r.typecode.Should().Be(what.Contains("decimal") ? NPTypeCode.Decimal : NPTypeCode.Half, "{0} keeps the dtype", what);
                        value = (double)r;
                    };
                    act.Should().NotThrow("np.{0} is computed", what);
                    value.Should().Be(numPy, "np.{0}", what);
                }
            }
        }

        /// <summary>
        ///     The NaN-aware mean of a float expression is not slower fused than as statements. Today it takes 1.3 to 3.5 times
        ///     as long.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception while a fused statistic is the slower
        ///     one.</exception>
        /// <remarks><c>Mean</c> of the same product is the control: it is a third faster than its statements. The limit of
        ///     1.1 asks only that fusing not cost.</remarks>
        [TestMethod, DoNotParallelize, OpenBugs(IssueUrl = "ndexpr-weakspots-2026-12-22-float-statistics-cost")]
        public void NaNAwareMeanOfAnExpression_IsNotSlowerFusedThanAsStatements()
        {
            using var x8 = Spread(32768, 0.1, 0.9, NPTypeCode.Double, 1);
            using var y8 = Spread(32768, 0.1, 0.9, NPTypeCode.Double, 2);
            using var x4 = Spread(32768, 0.1, 0.9, NPTypeCode.Single, 1);
            using var y4 = Spread(32768, 0.1, 0.9, NPTypeCode.Single, 2);
            using (new AssertionScope())
            {
                foreach (var (formula, tree, x, y, reduce) in new (string, NDExpr, NDArray, NDArray, Func<NDArray, NDArray>)[]
                         {
                             ("mean(x * y), float64, the control", NDExpr.Mean((NDExpr)x8 * y8), x8, y8, p => np.mean(p)),
                             ("nanmean(x * y), float64", NDExpr.NanMean((NDExpr)x8 * y8), x8, y8, p => np.nanmean(p)),
                             ("nanmean(x * y), float32", NDExpr.NanMean((NDExpr)x4 * y4), x4, y4, p => np.nanmean(p)),
                         })
                    ShouldCostAtMost(1.1, formula, tree, () =>
                    {
                        using var product = np.multiply(x, y);
                        reduce(product).Dispose();
                    });
            }
        }

        /// <summary>
        ///     <c>np.evaluate(NDExpr.Sum(x))</c> costs what <c>np.sum(x)</c> does: there is nothing to fuse in a plain array.
        ///     Today it takes 2 to 50 times as long, depending on the reduction and the dtype.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception while a reduction of a plain array costs
        ///     more than 1.3 of the function's calls.</exception>
        /// <remarks>A formula is often built from parts, and a part can be a bare array (<c>Var(residuals)</c>). A single
        ///     elementwise node over arrays has been handed to the engine's kernel since phase 6.3; the reductions never
        ///     were.</remarks>
        [TestMethod, DoNotParallelize, OpenBugs(IssueUrl = "ndexpr-weakspots-2026-12-22-plain-array-reduction")]
        public void ReductionOfAPlainArray_CostsWhatItsFunctionCosts()
        {
            using var x8 = Spread(32768, 0.1, 0.9, NPTypeCode.Double, 1);
            using var x4 = Spread(32768, 0.1, 0.9, NPTypeCode.Single, 1);
            using var i32 = Spread(32768, 0, 9, NPTypeCode.Int32, 1);
            using var halves = Spread(32768, 0.1, 0.9, NPTypeCode.Half, 1);
            using var h = halves.reshape(256, 128);
            using (new AssertionScope())
            {
                foreach (var (formula, tree, function) in new (string, NDExpr, Func<NDArray>)[]
                         {
                             ("sum(float64)", NDExpr.Sum(x8), () => np.sum(x8)),
                             ("var(float64)", NDExpr.Var(x8), () => np.var(x8)),
                             ("nanmean(float32)", NDExpr.NanMean(x4), () => np.nanmean(x4)),
                             ("nanmean(int32)", NDExpr.NanMean(i32), () => np.nanmean(i32)),
                             ("max(float16, axis=1)", NDExpr.Max(h, 1), () => np.max(h, 1)),
                         })
                    ShouldCostAtMost(1.3, formula, tree, () => function().Dispose());
            }
        }

        /// <summary>
        ///     Reductions of integers, masks and float16 are not slower fused than as statements. Today the fraction of a
        ///     mask, <c>Mean(x &gt; t)</c>, takes several times as long, and so do axis sums of integers and everything of
        ///     float16: their folds are scalar loops where the engine's are vector ones.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception while a fused reduction is the slower
        ///     one.</exception>
        /// <remarks>256 x 128 elements; each row names the reduction the statements run over the computed array.</remarks>
        [TestMethod, DoNotParallelize, OpenBugs(IssueUrl = "ndexpr-weakspots-2026-12-22-scalar-folds")]
        public void ReductionOfIntegersAndMasks_IsNotSlowerFusedThanAsStatements()
        {
            NDArray Matrix(NPTypeCode dtype, double high, int seed)
            {
                using var flat = Spread(32768, dtype == NPTypeCode.Half ? 0.1 : 0, high, dtype, seed);
                return flat.reshape(256, 128);
            }

            using var x = Matrix(NPTypeCode.Double, 1, 1);
            using var i16 = Matrix(NPTypeCode.Int16, 9, 1);
            using var j16 = Matrix(NPTypeCode.Int16, 9, 2);
            using var i32 = Matrix(NPTypeCode.Int32, 9, 1);
            using var j32 = Matrix(NPTypeCode.Int32, 9, 2);
            using var h = Matrix(NPTypeCode.Half, 0.9, 1);
            using var k = Matrix(NPTypeCode.Half, 0.9, 2);
            using (new AssertionScope())
            {
                ShouldCostAtMost(1.1, "mean(x > 0.5, axis=0)", NDExpr.Mean((NDExpr)x > 0.5, 0), () =>
                {
                    using var mask = np.greater(x, 0.5);
                    np.mean(mask, 0).Dispose();
                });
                foreach (var (formula, tree, a, b, reduce) in new (string, NDExpr, NDArray, NDArray, Func<NDArray, NDArray>)[]
                         {
                             ("sum(int16 * int16, axis=0)", NDExpr.Sum((NDExpr)i16 * j16, 0), i16, j16, p => np.sum(p, 0)),
                             ("mean(int32 * int32, axis=1)", NDExpr.Mean((NDExpr)i32 * j32, 1), i32, j32, p => np.mean(p, 1)),
                             ("var(int32 * int32)", NDExpr.Var((NDExpr)i32 * j32), i32, j32, p => np.var(p)),
                             ("nanmean(int32 * int32)", NDExpr.NanMean((NDExpr)i32 * j32), i32, j32, p => np.nanmean(p)),
                             ("sum(float16 * float16)", NDExpr.Sum((NDExpr)h * k), h, k, p => np.sum(p)),
                             ("max(float16 * float16, axis=1)", NDExpr.Max((NDExpr)h * k, 1), h, k, p => np.max(p, 1)),
                         })
                    ShouldCostAtMost(1.1, formula, tree, () =>
                    {
                        using var product = np.multiply(a, b);
                        reduce(product).Dispose();
                    });
            }
        }
    }
}
