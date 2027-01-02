using System;
using AwesomeAssertions.Execution;
using NumSharp.Backends.Iteration;

namespace NumSharp.Tests
{
    public partial class OpenBugsNDExprTests
    {
        // ============================================================================
        //  FINDING 13: fused reductions kept two promises for one layout and two dtypes only.
        //
        //  FIXED 2026-12-23 (DefaultEngine.Evaluate.Stream.Child.cs): "one pass, no temporary" held when every operand was
        //  dense in ONE memory order. A row or column broadcast over a matrix, some columns of a wider array, a stride, a
        //  reversed axis, a C array beside an F one: the child was written out, a temporary of the operands' size, and the call
        //  gained nothing over its statements (0.8 to 1.5 times their time, reversed axes the slowest). What a reduction adds
        //  to what follows from the array NumPy's statements would leave, its dimensions and the order of its axes in memory,
        //  and not from where the operands lie: so that array is described and computed run by run in its own order, each
        //  operand handing out its elements in it (the runs of NDIter.Execution.Runs.cs). The squared distances of 16,000
        //  points to a center take 24 us (140 before, 144 for the statements).
        //
        //  FIXED 2026-12-22 (DefaultEngine.Evaluate.Reduce.cs): what does not stream is NumPy's function over the reduced
        //  array, and a plain array is that function itself. Before, 15 reductions over a computed child (flat / axis 0 /
        //  axis 1, 9 dtypes, 32,768 elements) ran scalar folds and copies of _var / nanmean kept beside np.evaluate: 174 of 405
        //  cells were slower than their statements by more than a tenth, now about 25, all within a third. NanMean of floats
        //  took 2.1 to 3.6 times as long, integer sums along an axis 1.4 to 6, the mean of a mask 6 to 14, float16 3 to 7;
        //  np.evaluate(Sum(x)) of a plain array 2.4 times np.sum(x), float16 Max along an axis 50. Var, Std, NanMean and the
        //  weighted Average refused float16 and decimal.
        // ============================================================================

        /// <summary>
        ///     Regression pin (fixed 2026-12-23): a reduction of a computed expression takes no buffer of the operands' size,
        ///     whatever their layout. Only operands dense in one common order were streamed; for the others the call allocated a
        ///     temporary, as the statements do.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception while a layout allocates more buffers
        ///     than the dense case.</exception>
        /// <remarks>
        ///     Counted exactly: the pool's buffer takes of one warmed-up call, compared with the dense call's (the result's own
        ///     buffer). The counters are process-wide, so the test runs alone. The values, over every reduction, dtype and pair of
        ///     layouts: <c>NDEvaluateReductionTests.AnyTwoLayouts_AreReducedAsTheirProduct_WithoutWritingIt</c>.
        /// </remarks>
        [TestMethod, DoNotParallelize]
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

            long Takes(NDExpr tree) => BuffersTakenBy(() => np.evaluate(tree).Dispose());

            var reductions = new (string Name, Func<NDExpr, NDExpr> Of)[]
            {
                ("sum", e => NDExpr.Sum(e)), ("sum of each row", e => NDExpr.Sum(e, -1)), ("sum of each column", e => NDExpr.Sum(e, 0)), ("mean", e => NDExpr.Mean(e)),
                ("largest", e => NDExpr.Max(e)), ("largest of each column", e => NDExpr.Max(e, 0)), ("count", e => NDExpr.CountNonzero(e)),
            };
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
                    foreach (var (name, of) in reductions)
                    {
                        long dense = Takes(of((NDExpr)m * m2)), takes = Takes(of(child));
                        takes.Should().BeLessThanOrEqualTo(dense, "the {0} of {1} is one pass too, with no buffer but the result's", name, layout);
                    }
                }
            }
        }

        /// <summary>
        ///     Regression pin (fixed 2026-12-22): Var, Std, NanMean and the weighted Average compute float16, at float16, as
        ///     NumPy does, and decimal. Each raised <see cref="NotSupportedException"/> and sent the caller to the eager
        ///     function, which had computed it since the port of NumPy's half loops.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception while a reduction refuses
        ///     float16.</exception>
        /// <remarks>NumPy 2.5.4 for [1, 2, 4, 9]: var 9.5, std 3.08203125, average with weights [1, 2, 3, 4] 5.30078125;
        ///     nanmean of [1, nan, 4] 2.5. Decimal is NumSharp's own dtype; np.var of a decimal array is the reference there.
        ///     Every reduction, dtype, layout and axis: <c>NDEvaluateReductionTests</c>.</remarks>
        [TestMethod]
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
                             ("average(float16)", NDExpr.Average(h, weights: weights), () => np.average(h, weights: weights), 5.30078125),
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
        ///     Regression pin (fixed 2026-12-22): the NaN-aware mean of a float expression is np.nanmean over the expression's
        ///     values, with the statements' own temporaries and no more. It ran a scalar copy of the function and took 1.3 to 3.5
        ///     times as long as the statements; it now measures 0.9 to 1.0 of them.
        /// </summary>
        /// <remarks><c>Mean</c> of the same product is the control: it streams, so it takes the result's buffer alone.</remarks>
        [TestMethod, DoNotParallelize]
        public void NaNAwareMeanOfAnExpression_TakesNoMoreBuffersThanItsStatements()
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
                {
                    int streamed = NDExpr.StreamingReductions;
                    long fused = BuffersTakenBy(() => np.evaluate(tree).Dispose());
                    long statements = BuffersTakenBy(() =>
                    {
                        using var product = np.multiply(x, y);
                        reduce(product).Dispose();
                    });
                    fused.Should().BeLessThanOrEqualTo(statements, "{0}: a fused reduction never holds more than its statements", formula);
                    if (formula.EndsWith("control"))
                    {
                        NDExpr.StreamingReductions.Should().BeGreaterThan(streamed, "the control streams");
                        fused.Should().BeLessThan(statements, "and never writes the product");
                    }
                }
            }
        }

        /// <summary>
        ///     Regression pin (fixed 2026-12-22): <c>np.evaluate(NDExpr.Sum(x))</c> IS <c>np.sum(x)</c>, there is nothing to fuse
        ///     in a plain array: the same buffers, the same inner streams. It ran the reduction's own fold and took 2 to 50 times
        ///     as long, depending on the reduction and the dtype; it now measures 1.0 to 1.1 of the function.
        /// </summary>
        /// <remarks>A formula is often built from parts, and a part can be a bare array (<c>Var(residuals)</c>). A single
        ///     elementwise node over arrays has been handed to the engine's kernel since phase 6.3.</remarks>
        [TestMethod, DoNotParallelize]
        public void ReductionOfAPlainArray_IsItsFunction()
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
                {
                    // np.var and np.nanmean stream sums of their own, so what must agree is the count, not its being 0.
                    (long Buffers, int Streams) Cost(Action call)
                    {
                        int streams = NDExpr.StreamingReductions;
                        long buffers = BuffersTakenBy(call);
                        return (buffers, NDExpr.StreamingReductions - streams);
                    }

                    Cost(() => np.evaluate(tree).Dispose()).Should().Be(Cost(() => function().Dispose()), "{0} is the function's call", formula);
                }
            }
        }

        /// <summary>
        ///     Regression pin (fixed 2026-12-22): reductions of integers, masks and float16 run the engine's vector loops, over
        ///     the streamed elements or over the statements' own array. The mean of a mask, <c>Mean(x &gt; t)</c>, counts it and
        ///     writes nothing out. They were scalar folds, several times slower than the statements (the mean of a mask 6 to 14
        ///     times, axis sums of integers up to 6, float16 3 to 7); each row now measures 0.6 to 1.1 of its statements.
        /// </summary>
        /// <remarks>256 x 128 elements; each row names the reduction the statements run over the computed array.</remarks>
        [TestMethod, DoNotParallelize]
        public void ReductionOfIntegersAndMasks_TakesNoMoreBuffersThanItsStatements()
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
                foreach (int? axis in new int?[] { null, 0, 1 })
                {
                    NDExpr fraction = axis is int a ? NDExpr.Mean((NDExpr)x > 0.5, a) : NDExpr.Mean((NDExpr)x > 0.5);
                    int streamed = NDExpr.StreamingReductions;
                    long fused = BuffersTakenBy(() => np.evaluate(fraction).Dispose());
                    NDExpr.StreamingReductions.Should().Be(streamed + 3, "the mean of a mask along {0} is a count of its produced blocks", axis);
                    fused.Should().BeLessThan(BuffersTakenBy(() =>
                    {
                        using var mask = np.greater(x, 0.5);
                        np.mean(mask, NDAxis.FromNullable(axis)).Dispose();
                    }), "the mask along {0} is never written", axis);
                }
                foreach (var (formula, tree, a, b, reduce) in new (string, NDExpr, NDArray, NDArray, Func<NDArray, NDArray>)[]
                         {
                             ("sum(int16 * int16, axis=0)", NDExpr.Sum((NDExpr)i16 * j16, 0), i16, j16, p => np.sum(p, 0)),
                             ("mean(int32 * int32, axis=1)", NDExpr.Mean((NDExpr)i32 * j32, 1), i32, j32, p => np.mean(p, 1)),
                             ("var(int32 * int32)", NDExpr.Var((NDExpr)i32 * j32), i32, j32, p => np.var(p)),
                             ("nanmean(int32 * int32)", NDExpr.NanMean((NDExpr)i32 * j32), i32, j32, p => np.nanmean(p)),
                             ("sum(float16 * float16)", NDExpr.Sum((NDExpr)h * k), h, k, p => np.sum(p)),
                             ("max(float16 * float16, axis=1)", NDExpr.Max((NDExpr)h * k, 1), h, k, p => np.max(p, 1)),
                         })
                    BuffersTakenBy(() => np.evaluate(tree).Dispose()).Should().BeLessThanOrEqualTo(BuffersTakenBy(() =>
                    {
                        using var product = np.multiply(a, b);
                        reduce(product).Dispose();
                    }), "{0}: a fused reduction never holds more than its statements", formula);
            }
        }
    }
}
