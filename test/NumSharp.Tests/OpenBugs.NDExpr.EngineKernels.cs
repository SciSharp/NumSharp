using System;
using AwesomeAssertions.Execution;
using NumSharp.Backends.Iteration;

namespace NumSharp.Tests
{
    public partial class OpenBugsNDExprTests
    {
        // ============================================================================
        //  FINDING 8 (fixed 2026-12-23): a fused node computed with its own body, not with the engine's kernel, and the engine's
        //  got faster.
        //
        //  Some 60 engine commits since 2026-11 vectorized or tabulated np.* functions; one touched NDExpr. Every factory with
        //  an np.* twin was timed over 13 dtypes as `Op(a) + c` (or `Where(Op(a), a, c)` for a predicate), 16,384 elements,
        //  against its statements: of 1,917 trees 669 ran below 0.8 of the statements' speed and 480 below half, a table of a
        //  few integers or of the 65,536 float16 values at 0.01 to 0.15.
        //
        //  A node whose function has a loop of the engine calls that loop now, block by block (DefaultEngine.InnerLoops.cs): 17 of
        //  the trees are below 0.8 and 5 below half, all of them functions the engine has no loop for either (char and
        //  complex128 arithmetic, shifts of bools). Microseconds, net10.0:
        //
        //                       fused was  fused is  as statements                     fused was  fused is  as statements
        //    float32 sign          19.9       2.2        2.6     float16 exp             188.6      15.4       15.9
        //    float32 hypot         82.0      12.0       12.6     float16 maximum         135.5      14.9       14.6
        //    float32 sinh          54.4       9.0        9.3     log(int32)               47.9       4.7        5.3
        //    float32 log2          34.7      10.1       10.4     tanh(int32)              91.8       4.2        4.8
        //    float64 exp2         135.4      37.0       37.3     sin(int16)              142.7       8.1        8.9
        //    float64 arctan2      180.8      38.4       38.8     exp(uint8)              293.6      16.2       15.9
        //    int16 fmax            30.9       0.8        1.5     uint8 bitwise_count       3.9       0.8        1.0
        //    int16 sign            12.1       1.1        1.4     int32 reciprocal         18.1       2.1        2.5
        //
        //  The pins hold what these numbers follow from; every other function and dtype is in
        //  NDEvaluateRouteTests.EveryFunction_HasAWayOfItsOwn. (By the clock they would measure a process's first 200 ms, in which
        //  the engine's C# loops, unlike the compiled kernels, are not optimized yet.)
        // ============================================================================

        /// <summary>
        ///     Regression pin (fixed 2026-12-23): a float function followed by an addition runs in the engine's loop, whose results a
        ///     vector kernel adds. sign, hypot, sinh, log2, exp2 and arctan2 took three to seven times as long as their two
        ///     statements.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when a function is computed one element after
        ///     another, or for a wrong value.</exception>
        [NDScoped]
        [TestMethod]
        public void FloatFunction_IsNotSlowerFusedThanAsStatements()
        {
            NDArray x4 = Spread(1000, 0.1, 0.9, NPTypeCode.Single, 1), y4 = Spread(1000, 0.1, 0.9, NPTypeCode.Single, 2), x8 = Spread(1000, 0.1, 0.9, NPTypeCode.Double, 1), y8 = Spread(1000, 0.1, 0.9, NPTypeCode.Double, 2);
            using (new AssertionScope())
            {
                ShouldRunAs("EV", "float32 sign(x) + y", NDExpr.Sign(x4) + y4, () => np.add(np.sign(x4), y4));
                ShouldRunAs("EV", "float32 hypot(x, y) + y", NDExpr.Hypot(x4, y4) + y4, () => np.add(np.hypot(x4, y4), y4));
                // AVX2 alone is insufficient. The scalar library must also pass the sinhf/coshf rounding probes.
                ShouldRunAs(NumSharp.Backends.Kernels.SingleHyperbolic.Supported ? "EV" : "s",
                    "float32 sinh(x) + y", NDExpr.Sinh(x4) + y4, () => np.add(np.sinh(x4), y4));
                ShouldRunAs("EV", "float64 hypot(x, y) + y", NDExpr.Hypot(x8, y8) + y8, () => np.add(np.hypot(x8, y8), y8));
                if (!OperatingSystem.IsWindows())
                    return;   // the vector forms of these are of the Windows C library's functions
                ShouldRunAs("EV", "float32 log2(x) + y", NDExpr.Log2(x4) + y4, () => np.add(np.log2(x4), y4));
                ShouldRunAs("EV", "float64 exp2(x) + y", NDExpr.Exp2(x8) + y8, () => np.add(np.exp2(x8), y8));
                ShouldRunAs("EV", "float64 arctan2(x, y) + y", NDExpr.ATan2(x8, y8) + y8, () => np.add(np.arctan2(x8, y8), y8));
            }
        }

        /// <summary>
        ///     Regression pin (fixed 2026-12-23): a float16 function reads the engine's table of the 65,536 values, or runs its bit
        ///     kernel. The fused body widened, called the C library and narrowed per element: 7 to 20 times the statements' time.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when a function is computed one element after
        ///     another, or for a wrong value.</exception>
        [NDScoped]
        [TestMethod]
        public void HalfFunction_IsNotSlowerFusedThanAsStatements()
        {
            NDArray x = Spread(1000, 0.1, 0.9, NPTypeCode.Half, 1), y = Spread(1000, 0.1, 0.9, NPTypeCode.Half, 2);
            using (new AssertionScope())
            {
                ShouldRunAs("EV", "float16 exp(x) + y", NDExpr.Exp(x) + y, () => np.add(np.exp(x), y));
                ShouldRunAs("EV", "float16 sqrt(x) + y", NDExpr.Sqrt(x) + y, () => np.add(np.sqrt(x), y));
                ShouldRunAs("EV", "float16 floor(x) + y", NDExpr.Floor(x) + y, () => np.add(np.floor(x), y));
                ShouldRunAs("EV", "float16 maximum(x, y) + y", NDExpr.Maximum(x, y) + y, () => np.add(np.maximum(x, y), y));
            }
        }

        /// <summary>
        ///     Regression pin (fixed 2026-12-23): a float function of small integers (counts, labels, pixels) is computed once per
        ///     distinct value of their range, by the engine's table. The fused body computed it once per element, 7 to 20 times the
        ///     statements' time.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when a function is computed one element after
        ///     another, or for a wrong value.</exception>
        /// <remarks>Values from 1 to 59. The loop is told how many elements the whole call has, which is what decides whether a table
        ///     pays: a block of 1,000 would not be enough for every one of them.</remarks>
        [NDScoped]
        [TestMethod]
        public void FloatFunctionOfSmallIntegers_IsNotSlowerFusedThanAsStatements()
        {
            NDArray counts = Spread(5000, 1, 60, NPTypeCode.Int32, 1), pixels = Spread(5000, 1, 60, NPTypeCode.Byte, 1), shorts = Spread(5000, 1, 60, NPTypeCode.Int16, 1);
            NDArray c8 = Spread(5000, 1, 3, NPTypeCode.Double, 2), c4 = Spread(5000, 1, 3, NPTypeCode.Single, 2), c2 = Spread(5000, 1, 3, NPTypeCode.Half, 2);
            using (new AssertionScope())
            {
                ShouldRunAs("EV", "log(int32) + c", NDExpr.Log(counts) + c8, () => np.add(np.log(counts), c8));
                ShouldRunAs("EV", "tanh(int32) + c", NDExpr.Tanh(counts) + c8, () => np.add(np.tanh(counts), c8));
                ShouldRunAs("EV", "sin(int16) + c", NDExpr.Sin(shorts) + c4, () => np.add(np.sin(shorts), c4));
                ShouldRunAs("EV", "exp(uint8) + c", NDExpr.Exp(pixels) + c2, () => np.add(np.exp(pixels), c2));
            }
        }

        /// <summary>
        ///     Regression pin (fixed 2026-12-23): fmax of integers, which have no NaN, is their maximum, and an int32 shift has an
        ///     instruction: one vector kernel holds either with its addition. sign, reciprocal and bitwise_count are the engine's
        ///     loops. They took 1.4 to 20 times as long as their statements.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when a function is computed one element after
        ///     another, or for a wrong value.</exception>
        [NDScoped]
        [TestMethod]
        public void IntegerFunction_IsNotSlowerFusedThanAsStatements()
        {
            NDArray i16 = Spread(1000, 1, 60, NPTypeCode.Int16, 1), j16 = Spread(1000, 1, 60, NPTypeCode.Int16, 2), u8 = Spread(1000, 1, 60, NPTypeCode.Byte, 1), v8 = Spread(1000, 1, 60, NPTypeCode.Byte, 2);
            NDArray i32 = Spread(1000, 1, 60, NPTypeCode.Int32, 1), j32 = Spread(1000, 1, 6, NPTypeCode.Int32, 2);
            using (new AssertionScope())
            {
                ShouldRunAs("V", "int16 fmax(x, y) + y", NDExpr.FMax(i16, j16) + j16, () => np.add(np.fmax(i16, j16), j16));
                ShouldRunAs("EV", "int16 sign(x) + y", NDExpr.Sign(i16) + j16, () => np.add(np.sign(i16), j16));
                ShouldRunAs("EV", "uint8 bitwise_count(x) + y", NDExpr.BitwiseCount(u8) + v8, () => np.add(np.bitwise_count(u8), v8));
                ShouldRunAs("EV", "int32 reciprocal(x) + y", NDExpr.Reciprocal(i32) + j32, () => np.add(np.reciprocal(i32), j32));
                ShouldRunAs("V", "int32 left_shift(x, y) + y", NDExpr.LeftShift(i32, j32) + j32, () => np.add(np.left_shift(i32, j32), j32));
            }
        }
    }
}
