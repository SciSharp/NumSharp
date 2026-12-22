using System;
using AwesomeAssertions.Execution;
using NumSharp.Backends.Iteration;

namespace NumSharp.Tests
{
    public partial class OpenBugsNDExprTests
    {
        // ============================================================================
        //  FINDING 8: a fused node computes with its own body, not with the engine's kernel, and the engine's got faster.
        //
        //  Some 60 engine commits since 2026-11 vectorized or tabulated np.* functions; one touched NDExpr. Every factory with
        //  an np.* twin was timed over 13 dtypes as `Op(a) + c` (or `Where(Op(a), a, c)` for a predicate), 16,384 elements,
        //  against its statements, and asked whether the planner finds a vector body (991 cases, net10.0):
        //    - 334 trees have one: none is below half the statements' speed, 6 are below 0.8.
        //    - 657 do not: 296 are below half, 360 below 0.8.
        //  Statements' time / fused time, by group (1 = even, below 1 = fusing loses):
        //    float32   sign .14  hypot .14  spacing .12  heaviside .15  sinh, cosh .17  log2 .29  signbit .41  exp2 .51
        //              log .56 although its body is a vector one, angle .05, imag .29, isposinf / isneginf .37
        //    float64   hypot .14  sign .25  spacing .22  exp2 .27  heaviside .28  arctan2 .31  tanh .71  angle .11
        //    float16   every function .05 to .15 (the engine reads a table), logical_* and maximum / fmax .13, sqrt .11
        //    integers  every float function of a small range .01 to .15 (exp, log, sin, tanh of counts, labels, bytes: the
        //              engine computes a table of the range), about even over a wide range except tanh and reciprocal;
        //              fmax / fmin .12 to .6, bitwise_count .15 to .6, sign .08 to .75, int32 shifts .5
        //
        //  The fix: run such a node through the engine's kernel over the block, as float FMax / FMin already are
        //  (NDExpr.Statements.cs), instead of keeping a second implementation of every function in the emitter.
        // ============================================================================

        /// <summary>
        ///     A float function followed by an addition is not slower fused than as its two statements. Today sign, hypot,
        ///     sinh, log2, exp2 and arctan2 take three to seven times as long.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception while a fused function is the slower
        ///     one.</exception>
        /// <remarks>The limit of 1.25 leaves room for a fix that runs the engine's kernel from inside the fused pass.</remarks>
        [TestMethod, DoNotParallelize, OpenBugs(IssueUrl = "ndexpr-weakspots-2026-12-22-engine-kernels-float")]
        public void FloatFunction_IsNotSlowerFusedThanAsStatements()
        {
            using var x4 = Spread(16384, 0.1, 0.9, NPTypeCode.Single, 1);
            using var y4 = Spread(16384, 0.1, 0.9, NPTypeCode.Single, 2);
            using var x8 = Spread(16384, 0.1, 0.9, NPTypeCode.Double, 1);
            using var y8 = Spread(16384, 0.1, 0.9, NPTypeCode.Double, 2);
            using (new AssertionScope())
            {
                foreach (var (formula, tree, eager, c) in new (string, NDExpr, Func<NDArray>, NDArray)[]
                         {
                             ("float32 sign(x) + y", NDExpr.Sign(x4) + y4, () => np.sign(x4), y4),
                             ("float32 hypot(x, y) + y", NDExpr.Hypot(x4, y4) + y4, () => np.hypot(x4, y4), y4),
                             ("float32 sinh(x) + y", NDExpr.Sinh(x4) + y4, () => np.sinh(x4), y4),
                             ("float32 log2(x) + y", NDExpr.Log2(x4) + y4, () => np.log2(x4), y4),
                             ("float64 hypot(x, y) + y", NDExpr.Hypot(x8, y8) + y8, () => np.hypot(x8, y8), y8),
                             ("float64 exp2(x) + y", NDExpr.Exp2(x8) + y8, () => np.exp2(x8), y8),
                             ("float64 arctan2(x, y) + y", NDExpr.ATan2(x8, y8) + y8, () => np.arctan2(x8, y8), y8),
                         })
                    ShouldCostAtMost(1.25, formula, tree, () =>
                    {
                        using var t = eager();
                        np.add(t, c).Dispose();
                    });
            }
        }

        /// <summary>
        ///     A float16 function is not slower fused than as statements. Today every one is, 7 to 20 times: the engine reads
        ///     a table of the 65,536 values, the fused body widens, calls the C library and narrows per element.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception while a fused function is the slower
        ///     one.</exception>
        [TestMethod, DoNotParallelize, OpenBugs(IssueUrl = "ndexpr-weakspots-2026-12-22-engine-kernels-half")]
        public void HalfFunction_IsNotSlowerFusedThanAsStatements()
        {
            using var x = Spread(16384, 0.1, 0.9, NPTypeCode.Half, 1);
            using var y = Spread(16384, 0.1, 0.9, NPTypeCode.Half, 2);
            using (new AssertionScope())
            {
                foreach (var (formula, tree, eager) in new (string, NDExpr, Func<NDArray>)[]
                         {
                             ("float16 exp(x) + y", NDExpr.Exp(x) + y, () => np.exp(x)),
                             ("float16 sqrt(x) + y", NDExpr.Sqrt(x) + y, () => np.sqrt(x)),
                             ("float16 floor(x) + y", NDExpr.Floor(x) + y, () => np.floor(x)),
                             ("float16 maximum(x, y) + y", NDExpr.Maximum(x, y) + y, () => np.maximum(x, y)),
                         })
                    ShouldCostAtMost(1.25, formula, tree, () =>
                    {
                        using var t = eager();
                        np.add(t, y).Dispose();
                    });
            }
        }

        /// <summary>
        ///     A float function of small integers (counts, labels, pixels) is not slower fused than as statements. Today it
        ///     takes 7 to 20 times as long: the engine computes the function once per distinct value of the range, the fused
        ///     body once per element.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception while a fused function is the slower
        ///     one.</exception>
        /// <remarks>Values from 1 to 59; over a range of a billion the two routes are about even (measured, not pinned).</remarks>
        [TestMethod, DoNotParallelize, OpenBugs(IssueUrl = "ndexpr-weakspots-2026-12-22-engine-kernels-integer-input")]
        public void FloatFunctionOfSmallIntegers_IsNotSlowerFusedThanAsStatements()
        {
            using var counts = Spread(16384, 1, 60, NPTypeCode.Int32, 1);
            using var pixels = Spread(16384, 1, 60, NPTypeCode.Byte, 1);
            using var shorts = Spread(16384, 1, 60, NPTypeCode.Int16, 1);
            using var c8 = Spread(16384, 1, 3, NPTypeCode.Double, 2);
            using var c4 = Spread(16384, 1, 3, NPTypeCode.Single, 2);
            using var c2 = Spread(16384, 1, 3, NPTypeCode.Half, 2);
            using (new AssertionScope())
            {
                foreach (var (formula, tree, eager, c) in new (string, NDExpr, Func<NDArray>, NDArray)[]
                         {
                             ("log(int32) + c", NDExpr.Log(counts) + c8, () => np.log(counts), c8),
                             ("tanh(int32) + c", NDExpr.Tanh(counts) + c8, () => np.tanh(counts), c8),
                             ("sin(int16) + c", NDExpr.Sin(shorts) + c4, () => np.sin(shorts), c4),
                             ("exp(uint8) + c", NDExpr.Exp(pixels) + c2, () => np.exp(pixels), c2),
                         })
                    ShouldCostAtMost(1.25, formula, tree, () =>
                    {
                        using var t = eager();
                        np.add(t, c).Dispose();
                    });
            }
        }

        /// <summary>
        ///     An integer function is not slower fused than as statements. Today fmax takes 20 times as long, sign 4 to 7,
        ///     reciprocal 2.5, bitwise_count and the int32 shifts 1.4 to 2, because their nodes have no vector body and the
        ///     engine's functions do.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception while a fused function is the slower
        ///     one.</exception>
        /// <remarks><c>NDExpr.Maximum</c> over the same integers has a vector body, and fmax is maximum where there is no
        ///     NaN.</remarks>
        [TestMethod, DoNotParallelize, OpenBugs(IssueUrl = "ndexpr-weakspots-2026-12-22-engine-kernels-integer")]
        public void IntegerFunction_IsNotSlowerFusedThanAsStatements()
        {
            using var i16 = Spread(16384, 1, 60, NPTypeCode.Int16, 1);
            using var j16 = Spread(16384, 1, 60, NPTypeCode.Int16, 2);
            using var u8 = Spread(16384, 1, 60, NPTypeCode.Byte, 1);
            using var v8 = Spread(16384, 1, 60, NPTypeCode.Byte, 2);
            using var i32 = Spread(16384, 1, 60, NPTypeCode.Int32, 1);
            using var j32 = Spread(16384, 1, 6, NPTypeCode.Int32, 2);
            using (new AssertionScope())
            {
                foreach (var (formula, tree, eager, c) in new (string, NDExpr, Func<NDArray>, NDArray)[]
                         {
                             ("int16 fmax(x, y) + y", NDExpr.FMax(i16, j16) + j16, () => np.fmax(i16, j16), j16),
                             ("int16 sign(x) + y", NDExpr.Sign(i16) + j16, () => np.sign(i16), j16),
                             ("uint8 bitwise_count(x) + y", NDExpr.BitwiseCount(u8) + v8, () => np.bitwise_count(u8), v8),
                             ("int32 reciprocal(x) + y", NDExpr.Reciprocal(i32) + j32, () => np.reciprocal(i32), j32),
                             ("int32 left_shift(x, y) + y", NDExpr.LeftShift(i32, j32) + j32, () => np.left_shift(i32, j32), j32),
                         })
                    ShouldCostAtMost(1.25, formula, tree, () =>
                    {
                        using var t = eager();
                        np.add(t, c).Dispose();
                    });
            }
        }
    }
}
