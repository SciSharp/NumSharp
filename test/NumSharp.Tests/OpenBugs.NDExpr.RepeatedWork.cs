using AwesomeAssertions.Execution;
using NumSharp.Backends.Iteration;

namespace NumSharp.Tests
{
    public partial class OpenBugsNDExprTests
    {
        // ============================================================================
        //  FINDING 11: the kernel computes every node once per element of the RESULT and once per place it is written.
        //
        //  A statement sequence computes each part once, over that part's own elements. The fused kernel has no such notion:
        //    - A part that depends only on a broadcast operand is computed again for every repetition. np.exp(row) is 256
        //      exponentials; inside `m * Exp(row)` over a (256, 256) m it is 65,536. The loss grows with the matrix:
        //        m * Exp(row)                 float64  204 us fused, 9.3 us with Exp(row) evaluated first    22 times
        //        m * Exp(column)                       214            9.9                                    22
        //        Sin(row) * Cos(column)                325            9.9                                    33
        //        Sum(m * Exp(row))                     221           15                                      15
        //        (m - row) / Sqrt(column + eps)         63           27                                      2.4 (batch norm)
        //      Same for a part that depends only on a 0-d operand: x * Exp(k) takes 2.7 times (float64) and 3.3 times
        //      (float32) as long as with exp(k) computed once.
        //    - An equal part written twice, or one node used twice, is computed twice (float32: l + l*l + l*l*l with
        //      l = Log(x) 6.6 times, s * (1 - s) with s = Sigmoid(x) 2.2, exp / (1 + exp) 1.9).
        //  For a pure function this costs time. For a delegate node it changes the VALUES, because np.vectorize(f)(row) calls
        //  f once per element of the row: the first two tests need no clock. The same node used twice, a shared delegate, is
        //  pinned in OpenBugs.NDExpr.SharedNodes.cs. Not affected: Ptp, Var and NanMean evaluate their operand once.
        //
        //  The fix: evaluate a maximal sub-tree whose operands have fewer axes than the result into a temporary of its own
        //  shape first (a 0-d one in the kernel's prologue), and number equal pure sub-trees so that each is emitted once.
        // ============================================================================

        /// <summary>
        ///     A delegate applied to a broadcast row runs once per element of the ROW, and every line of the matrix sees the
        ///     same results: <c>m + f(row)</c> is [[1, 2, 3, 4]] * 3 for a counting <c>f</c>. Today it runs for all twelve
        ///     elements and gives 1 to 12.
        /// </summary>
        /// <exception cref="System.Exception">The assertion framework's failure exception while the delegate runs once per
        ///     element of the result.</exception>
        /// <remarks>NumPy: <c>np.zeros((3, 4)) + np.vectorize(counter)(row)</c>. A counter stands for anything whose result is
        ///     not a function of the element alone: a random draw, a cache, a file.</remarks>
        [TestMethod, OpenBugs(IssueUrl = "ndexpr-weakspots-2026-12-22-delegate-over-broadcast-row")]
        public void DelegateOverABroadcastRow_IsCalledOncePerElementOfTheRow()
        {
            using var m = np.zeros(new Shape(3, 4), np.float64);
            using var row = np.array(new double[] { 10, 20, 30, 40 });
            var counter = new CallCounter();
            using var r = np.evaluate((NDExpr)m + NDExpr.Call(counter.Next, row));
            using (new AssertionScope())
            {
                counter.Calls.Should().Be(4, "the row has four elements");
                r.ToArray<double>().Should().Equal(new double[] { 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4 }, "each line adds the same row");
            }
        }

        /// <summary>
        ///     Regression pin (fixed 2026-12-22): a delegate applied to a 0-d array runs once and its result is one number:
        ///     <c>x + f(k)</c> adds the same value to every element. It ran per element of <c>x</c>, so <c>x + draw(sigma)</c>
        ///     added a different draw to each. The wider coverage is <c>NDEvaluateStepTests</c>.
        /// </summary>
        /// <exception cref="System.Exception">The assertion framework's failure exception when the delegate runs once per
        ///     element of the result again.</exception>
        /// <remarks>NumPy: <c>x + np.vectorize(counter)(k)</c>, where the call returns a 0-d array (np.vectorize's extra
        ///     probing call aside, which <c>otypes=</c> removes).</remarks>
        [TestMethod]
        public void DelegateOverAScalar_IsCalledOnce()
        {
            using var x = np.zeros(new Shape(5), np.float64);
            using var k = NDArray.Scalar(0.5);
            var counter = new CallCounter();
            using var r = np.evaluate((NDExpr)x + NDExpr.Call(counter.Next, k));
            using (new AssertionScope())
            {
                counter.Calls.Should().Be(1, "a 0-d operand has one element");
                r.ToArray<double>().Should().Equal(new double[] { 1, 1, 1, 1, 1 }, "every element adds that one result");
            }
        }

        /// <summary>
        ///     A function of a broadcast row or column costs its own elements, so fusing it is not slower than the statements
        ///     that compute it first. Today <c>m * Exp(row)</c> takes over ten times as long, and more for a larger matrix.
        /// </summary>
        /// <exception cref="System.Exception">The assertion framework's failure exception while a fused form is the slower
        ///     one.</exception>
        /// <remarks>float64, a (256, 256) matrix. The last row is the one that batch normalization and weighted sums of
        ///     every kind write.</remarks>
        [TestMethod, DoNotParallelize, OpenBugs(IssueUrl = "ndexpr-weakspots-2026-12-22-broadcast-subexpression")]
        public void FunctionOfABroadcastOperand_IsNotSlowerFusedThanAsStatements()
        {
            using var flat = Spread(65536, 0.1, 0.9, NPTypeCode.Double, 1);
            using var m = flat.reshape(256, 256);
            using var row = Spread(256, 0.1, 0.9, NPTypeCode.Double, 2);
            using var line = Spread(256, 0.1, 0.9, NPTypeCode.Double, 3);
            using var column = line.reshape(256, 1);
            using (new AssertionScope())
            {
                ShouldCostAtMost(1.0, "m * exp(row)", (NDExpr)m * NDExpr.Exp(row), () =>
                {
                    using var e = np.exp(row);
                    np.multiply(m, e).Dispose();
                });
                ShouldCostAtMost(1.0, "sin(row) * cos(column)", NDExpr.Sin(row) * NDExpr.Cos(column), () =>
                {
                    using var s = np.sin(row);
                    using var c = np.cos(column);
                    np.multiply(s, c).Dispose();
                });
                ShouldCostAtMost(1.0, "sum(m * exp(row))", NDExpr.Sum((NDExpr)m * NDExpr.Exp(row)), () =>
                {
                    using var e = np.exp(row);
                    using var p = np.multiply(m, e);
                    np.sum(p).Dispose();
                });
                ShouldCostAtMost(1.0, "(m - row) / sqrt(column + eps)", ((NDExpr)m - row) / NDExpr.Sqrt((NDExpr)column + 1e-5), () =>
                {
                    using var centered = np.subtract(m, row);
                    using var shifted = np.add(column, 1e-5);
                    using var scale = np.sqrt(shifted);
                    np.divide(centered, scale).Dispose();
                });
            }
        }

        /// <summary>
        ///     A sub-expression that appears more than once costs about as much as one: evaluating it first into a temporary
        ///     should gain nothing. Today that rewrite is 2 to 7 times faster than the fused formula.
        /// </summary>
        /// <exception cref="System.Exception">The assertion framework's failure exception while a repeated part is computed
        ///     again at every place.</exception>
        /// <remarks>
        ///     float32, 16,384 elements, against np.evaluate itself with the repeated part evaluated first (a hybrid a user
        ///     has to discover). The first formula writes the part twice, the other two use one node several times: there is
        ///     no spelling today that computes it once inside the pass.
        /// </remarks>
        [TestMethod, DoNotParallelize, OpenBugs(IssueUrl = "ndexpr-weakspots-2026-12-22-common-subexpression")]
        public void RepeatedSubexpression_CostsAboutOneEvaluation()
        {
            using var x = Spread(16384, 0.1, 0.9, NPTypeCode.Single, 1);
            NDExpr log = NDExpr.Log(x), sigmoid = NDExpr.Sigmoid(x);
            using (new AssertionScope())
            {
                ShouldCostAtMost(1.4, "exp(x) / (1 + exp(x))", NDExpr.Exp(x) / (1 + NDExpr.Exp(x)), () =>
                {
                    using var e = np.exp(x);
                    np.evaluate((NDExpr)e / (1 + (NDExpr)e)).Dispose();
                });
                ShouldCostAtMost(1.4, "s * (1 - s), s = sigmoid(x)", sigmoid * (1 - sigmoid), () =>
                {
                    using var s = np.evaluate(NDExpr.Sigmoid(x));
                    np.evaluate((NDExpr)s * (1 - (NDExpr)s)).Dispose();
                });
                ShouldCostAtMost(1.4, "l + l*l + l*l*l, l = log(x)", log + log * log + log * log * log, () =>
                {
                    using var l = np.log(x);
                    np.evaluate((NDExpr)l + (NDExpr)l * l + (NDExpr)l * l * l).Dispose();
                });
            }
        }

        /// <summary>
        ///     A function of a 0-d operand is computed once, before the loop: <c>x * Exp(k)</c> costs about what
        ///     <c>x * e</c> does. Today the exponential runs per vector of <c>x</c> and the call takes 3 times as long.
        /// </summary>
        /// <exception cref="System.Exception">The assertion framework's failure exception while the scalar part is computed
        ///     in the loop.</exception>
        /// <remarks>0-d operands are the recommended spelling of a changing coefficient (they are read into the kernel's
        ///     parameter block), so formulas of them (<c>1 / Sqrt(2 * pi * sigma^2)</c>) belong in the same prologue.</remarks>
        [TestMethod, DoNotParallelize, OpenBugs(IssueUrl = "ndexpr-weakspots-2026-12-22-scalar-subexpression")]
        public void FunctionOfAScalarOperand_IsComputedOnce()
        {
            using (new AssertionScope())
            {
                foreach (var dtype in new[] { NPTypeCode.Double, NPTypeCode.Single })
                {
                    using var x = Spread(16384, 0.1, 0.9, dtype, 1);
                    using var one = Spread(1, 1.7, 1.7, dtype, 2);
                    using var k = one.reshape(new Shape());
                    ShouldCostAtMost(1.6, $"{x.dtype} x * exp(k)", (NDExpr)x * NDExpr.Exp(k), () =>
                    {
                        using var e = np.exp(k);
                        np.multiply(x, e).Dispose();
                    });
                }
            }
        }
    }
}
