using AwesomeAssertions.Execution;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Kernels;

namespace NumSharp.Tests
{
    public partial class OpenBugsNDExprTests
    {
        // ============================================================================
        //  FINDING 11, FIXED 2026-12-22: the kernel computed every node once per element of the RESULT and once per place it is
        //  written.
        //
        //  A statement sequence computes each part once, over that part's own elements. The fused kernel had no such notion:
        //    - A part that depends only on a broadcast operand was computed again for every repetition. np.exp(row) is 256
        //      exponentials; inside `m * Exp(row)` over a (256, 256) m it was 65,536. Now a call whose operands differ in shape
        //      evaluates the largest such parts first (NDExpr.Repeats.cs). Microseconds, float64:
        //                                         before    now    as statements
        //        m * Exp(row)                        204     10       9.7
        //        m * Exp(column)                     214     13      11
        //        Sin(row) * Cos(column)              325      9.5     8.7
        //        Sum(m * Exp(row))                   221     15      14
        //        (m - column) / Sqrt(row + eps)       69     30      40 (batch norm)
        //    - A part that depends only on a 0-d operand was in the loop too: x * Exp(k) took 2.7 times (float64) and 3.3 times
        //      (float32) as long as with exp(k) computed once. It is in the kernel's prologue now (NDExpr.Numbers.cs), and x *
        //      Exp(k) costs what x * k does.
        //    - An equal part written twice was computed twice (float32: l + l*l + l*l*l with l = Log(x) 58 us, Log alone 11).
        //      Binding makes one node of equal parts (NDExpr.EqualNodes.cs): 12 us.
        //  For a pure function this cost time. For a delegate node it changed the VALUES, because np.vectorize(f)(row) calls
        //  f once per element of the row. The same node used twice, a shared delegate, is pinned in
        //  OpenBugs.NDExpr.SharedNodes.cs.
        //
        //  The costs are held by what is compiled and planned, not by a clock. The wider coverage is
        //  NDEvaluateRepeatedWorkTests and the oracle's replay of its corpus with every repeated part evaluated first.
        // ============================================================================

        /// <summary>
        ///     Regression pin (fixed 2026-12-22): a delegate applied to a broadcast row runs once per element of the ROW, and every
        ///     line of the matrix sees the same results: <c>m + f(row)</c> is [[1, 2, 3, 4]] * 3 for a counting <c>f</c>. It ran
        ///     for all twelve elements and gave 1 to 12.
        /// </summary>
        /// <exception cref="System.Exception">The assertion framework's failure exception when the delegate runs once per
        ///     element of the result again.</exception>
        /// <remarks>NumPy: <c>np.zeros((3, 4)) + np.vectorize(counter)(row)</c>. A counter stands for anything whose result is
        ///     not a function of the element alone: a random draw, a cache, a file.</remarks>
        [TestMethod]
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
        ///     Regression pin (fixed 2026-12-22): a function of a broadcast row or column is computed over its own 256 elements and
        ///     not over the 65,536 of the matrix beside it. <c>m * Exp(row)</c> took over ten times as long as its statements.
        /// </summary>
        /// <exception cref="System.Exception">The assertion framework's failure exception when a call repeats such a function
        ///     again.</exception>
        [TestMethod]
        public void FunctionOfABroadcastOperand_IsComputedOverItsOwnElements()
        {
            using var flat = Spread(65536, 0.1, 0.9, NPTypeCode.Double, 1);
            using var m = flat.reshape(256, 256);
            using var row = Spread(256, 0.1, 0.9, NPTypeCode.Double, 2);
            using var line = Spread(256, 0.1, 0.9, NPTypeCode.Double, 3);
            using var column = line.reshape(256, 1);
            using (new AssertionScope())
            {
                foreach (var (formula, tree, functions) in new (string, NDExpr, int)[]
                         {
                             ("m * exp(row)", (NDExpr)m * NDExpr.Exp(row), 1), ("sin(row) * cos(column)", NDExpr.Sin(row) * NDExpr.Cos(column), 2),
                             ("sum(m * exp(row))", NDExpr.Sum((NDExpr)m * NDExpr.Exp(row)), 1),
                             ("(m - row) / sqrt(column + eps)", ((NDExpr)m - row) / NDExpr.Sqrt((NDExpr)column + 1e-5), 1),
                         })
                {
                    var program = tree.GetProgram(null, out var inputs, out _);
                    var first = program.Repeats.PlanFor(program, inputs, new long[] { 256, 256 });
                    first.Should().NotBeNull("{0} repeats a row or a column", formula);
                    first?.Statements.Should().HaveCount(functions, "{0}", formula);
                    foreach (var statement in first?.Statements ?? System.Array.Empty<NDExprStatement>())
                        foreach (int read in statement.Operands[0].Part.Inputs)
                            inputs[read].size.Should().Be(256, "{0}: what is evaluated first reads the row or the column alone", formula);
                }
            }
        }

        /// <summary>
        ///     Regression pin (fixed 2026-12-22): a part that appears several times is computed once, whether it is one node or
        ///     written again. Evaluating it first into a temporary was 2 to 7 times faster than the fused formula.
        /// </summary>
        /// <exception cref="System.Exception">The assertion framework's failure exception when a repeated part has several nodes
        ///     again.</exception>
        [TestMethod]
        public void RepeatedSubexpression_IsComputedOnce()
        {
            using var x = Spread(16, 0.1, 0.9, NPTypeCode.Single, 1);
            NDExpr Log() => NDExpr.Log(x);
            using (new AssertionScope())
            {
                foreach (var (formula, tree, function) in new (string, NDExpr, UnaryOp)[]
                         {
                             ("exp(x) / (1 + exp(x))", NDExpr.Exp(x) / (1 + NDExpr.Exp(x)), UnaryOp.Exp),
                             ("s * (1 - s), s = sigmoid(x)", NDExpr.Sigmoid(x) * (1 - NDExpr.Sigmoid(x)), UnaryOp.Exp),
                             ("l + l*l + l*l*l, l = log(x)", Log() + Log() * Log() + Log() * Log() * Log(), UnaryOp.Log),
                         })
                    NDExprSharedNodes.OperandsFirst(tree.GetProgram(null).Bound, out _).FindAll(node => node is UnaryNode unary && unary.Op == function)
                        .Should().ContainSingle("{0} needs one {1} per element", formula, function);
            }
        }

        /// <summary>
        ///     Regression pin (fixed 2026-12-22): a function of a 0-d operand is computed once, before the loop, which reads the
        ///     number like the operand itself. The exponential of <c>x * Exp(k)</c> ran per vector of <c>x</c> and the call took 3
        ///     times as long as <c>x * e</c>.
        /// </summary>
        /// <exception cref="System.Exception">The assertion framework's failure exception when the scalar part is computed
        ///     in the loop again.</exception>
        /// <remarks>0-d operands are the recommended spelling of a changing coefficient (they are read into the kernel's
        ///     parameter block), so formulas of them (<c>1 / Sqrt(2 * pi * sigma^2)</c>) belong in the same prologue.</remarks>
        [TestMethod]
        public void FunctionOfAScalarOperand_IsComputedOnce()
        {
            using (new AssertionScope())
            {
                foreach (var dtype in new[] { NPTypeCode.Double, NPTypeCode.Single })
                {
                    using var x = Spread(16, 0.1, 0.9, dtype, 1);
                    using var one = Spread(1, 1.7, 1.7, dtype, 2);
                    using var k = one.reshape(new Shape());
                    var program = ((NDExpr)x * NDExpr.Exp(k)).GetProgram(null);
                    var loop = NDExprNumbers.Of(program.Bound, program.InputTypes, program.IsParam, program.NodeTypes());
                    loop.Should().NotBeNull("exp(k) is a number");
                    NDExprSharedNodes.OperandsFirst(loop.Tree, out _).Should().ContainSingle("the loop over {0} is a product", x.dtype);
                }
            }
        }
    }
}
