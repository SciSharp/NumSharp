using System;
using AwesomeAssertions.Execution;
using NumSharp.Backends.Iteration;

namespace NumSharp.Tests
{
    public partial class OpenBugsNDExprTests
    {
        // ============================================================================
        //  FINDING 9: the vector plan is all or nothing, so one node or one dtype edge without a vector body makes the
        //  whole tree run element by element.
        //
        //  NDExprVectorPlan.TryPlan asks every node; one refusal sends the tree to the scalar body. It knows one lane dtype,
        //  2:1 widenings under + - * / & | ^ only, and masks between dtypes of ONE size. 16,384 elements, net10.0:
        //    - One node drags the rest: a 9-node float32 tree takes 3.7 us; with one Sign in it 102 us, where np.sign first
        //      and the rest fused take 5.9 us together. With one Hypot 139 against 18 us.
        //    - A comparison or a Where across widths is the worst case, because the scalar Where branches per element and a
        //      random mask mispredicts half of them. Fused / statements: Where(uint8 > 128, 255, 0) 9.2, Where(int32 >= 0,
        //      float64, 0) 9.7, Where(float64 >= 0, float32, 0) 12.7, Where(int32 > 2.5, int32, 0) 15.5, int64 < uint64 13.5
        //      (each pair goes through decimal). Of the 144 dtype pairs, `Where(a > b, a, 0)` loses to its statements in 114,
        //      by 2 to 17 times in 93; the 24 with a vector body are equal dtypes and some with bool.
        //    - A Cast is scalar whatever its dtypes: Cast(float64 * 100, int32) 3.1, the usual end of an image pipeline
        //      Cast(Clip(float32 * 255, 0, 255), uint8) 6.0.
        //    - Arithmetic alone survives: 72 of the 144 pairs of `a * b + b` are scalar too, 18 of them slower than their
        //      statements, none by more than 1.5 times.
        //
        //  The fix: split the nodes the plan refuses into stages computed by the engine over the block, the way FMax is, and
        //  give the comparison mask a width change (sign extension / packing) so that Where can cross dtypes. A scalar
        //  Where should select without a branch in any case.
        // ============================================================================

        /// <summary>
        ///     One node without a vector body costs its own time, not the tree's: the whole tree is about as fast as computing
        ///     that node with np.* and fusing the rest. Today a single Sign makes a 9-node tree 17 times slower than that.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception while the whole tree runs at scalar
        ///     speed.</exception>
        /// <remarks>The limit of 1.5 covers a fix that stages the node inside the pass.</remarks>
        [TestMethod, DoNotParallelize, OpenBugs(IssueUrl = "ndexpr-weakspots-2026-12-22-one-scalar-node")]
        public void OneScalarNode_DoesNotSlowTheRestOfTheTree()
        {
            using var x4 = Spread(16384, 0.1, 0.9, NPTypeCode.Single, 1);
            using var y4 = Spread(16384, -0.9, 0.9, NPTypeCode.Single, 2);
            using var x8 = Spread(16384, 0.1, 0.9, NPTypeCode.Double, 1);
            using var y8 = Spread(16384, -0.9, 0.9, NPTypeCode.Double, 2);
            NDExpr Around(NDArray x, NDArray y, NDExpr node) => (((0.21 * (NDExpr)x + 0.3) * x + 0.4) * x + 0.5) * x * y + node;
            using (new AssertionScope())
            {
                ShouldCostAtMost(1.5, "a float32 polynomial plus sign(y)", Around(x4, y4, NDExpr.Sign(y4)), () =>
                {
                    using var s = np.sign(y4);
                    np.evaluate(Around(x4, y4, s)).Dispose();
                });
                ShouldCostAtMost(1.5, "a float32 polynomial plus hypot(x, y)", Around(x4, y4, NDExpr.Hypot(x4, y4)), () =>
                {
                    using var h = np.hypot(x4, y4);
                    np.evaluate(Around(x4, y4, h)).Dispose();
                });
                ShouldCostAtMost(1.5, "a float64 polynomial plus sign(y)", Around(x8, y8, NDExpr.Sign(y8)), () =>
                {
                    using var s = np.sign(y8);
                    np.evaluate(Around(x8, y8, s)).Dispose();
                });
            }
        }

        /// <summary>
        ///     Choosing by a condition of another dtype is not slower fused than np.where over the comparison. Today it takes
        ///     4 to 15 times as long: thresholding a byte image, masking floats by an integer column, comparing integers with
        ///     a fraction, a signed column with an unsigned one.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception while a fused selection is the slower
        ///     one.</exception>
        /// <remarks>The same selections with both sides at one dtype are three to six times FASTER fused, which is what the
        ///     first row, the control, shows.</remarks>
        [TestMethod, DoNotParallelize, OpenBugs(IssueUrl = "ndexpr-weakspots-2026-12-22-mixed-dtype-selection")]
        public void SelectionAcrossDtypes_IsNotSlowerFusedThanAsStatements()
        {
            using var u8 = Spread(16384, 0, 256, NPTypeCode.Byte, 1);
            using var i32 = Spread(16384, -60, 60, NPTypeCode.Int32, 1);
            using var i64 = Spread(16384, -60, 60, NPTypeCode.Int64, 1);
            using var u64 = Spread(16384, 0, 60, NPTypeCode.UInt64, 2);
            using var f4 = Spread(16384, -1, 1, NPTypeCode.Single, 1);
            using var f8 = Spread(16384, -1, 1, NPTypeCode.Double, 2);
            using var g8 = Spread(16384, -1, 1, NPTypeCode.Double, 3);
            using var h = Spread(16384, -1, 1, NPTypeCode.Half, 1);
            using var k = Spread(16384, -1, 1, NPTypeCode.Half, 2);
            using (new AssertionScope())
            {
                foreach (var (formula, tree, condition, yes) in new (string, NDExpr, Func<NDArray>, NDArray)[]
                         {
                             ("the control: where(float64 >= 0, float64, 0)", NDExpr.Where((NDExpr)f8 >= 0, g8, 0), () => np.greater_equal(f8, 0), g8),
                             ("where(uint8 > 128, 255, 0)", NDExpr.Where((NDExpr)u8 > 128, 255, 0), () => np.greater(u8, 128), null),
                             ("where(int32 >= 0, float64, 0)", NDExpr.Where((NDExpr)i32 >= 0, f8, 0), () => np.greater_equal(i32, 0), f8),
                             ("where(float64 >= 0, float32, 0)", NDExpr.Where((NDExpr)f8 >= 0, f4, 0), () => np.greater_equal(f8, 0), f4),
                             ("where(int32 > 2.5, int32, 0)", NDExpr.Where((NDExpr)i32 > 2.5, i32, 0), () => np.greater(i32, 2.5), i32),
                             ("where(int64 < uint64, int64, 0)", NDExpr.Where((NDExpr)i64 < (NDExpr)u64, i64, 0), () => np.less(i64, u64), i64),
                             ("where(float16 > float16, float16, 0)", NDExpr.Where((NDExpr)h > (NDExpr)k, h, 0), () => np.greater(h, k), h),
                         })
                    ShouldCostAtMost(1.0, formula, tree, () =>
                    {
                        using var mask = condition();
                        // A null branch is the image threshold's literal 255.
                        (yes is null ? np.where(mask, 255, 0) : np.where(mask, yes, 0)).Dispose();
                    });
            }
        }

        /// <summary>
        ///     A conversion inside a tree is not slower than astype after it. Today a Cast node is scalar for every pair of
        ///     dtypes and takes the arithmetic around it along: 3 times the statements for float64 to int32, 6 times for the
        ///     clip-and-convert that ends an image pipeline.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception while a fused conversion is the slower
        ///     one.</exception>
        /// <remarks>The last row converts implicitly: int16 times a float32 literal, a 2:1 widening the plan has for
        ///     arithmetic and refuses under Clip.</remarks>
        [TestMethod, DoNotParallelize, OpenBugs(IssueUrl = "ndexpr-weakspots-2026-12-22-cast-node-scalar")]
        public void ConversionInATree_IsNotSlowerFusedThanAsStatements()
        {
            using var f8 = Spread(16384, -1, 1, NPTypeCode.Double, 1);
            using var f4 = Spread(16384, 0, 1, NPTypeCode.Single, 2);
            using var i16 = Spread(16384, -400, 400, NPTypeCode.Int16, 1);
            using (new AssertionScope())
            {
                ShouldCostAtMost(1.0, "(float64 * 100).astype(int32)", NDExpr.Cast((NDExpr)f8 * 100, np.int32), () =>
                {
                    using var t = np.multiply(f8, 100);
                    t.astype(np.int32).Dispose();
                });
                ShouldCostAtMost(1.0, "clip(float32 * 255, 0, 255).astype(uint8)",
                    NDExpr.Cast(NDExpr.Clip((NDExpr)f4 * 255f, 0, 255), np.uint8), () =>
                    {
                        using var t = np.multiply(f4, 255f);
                        using var c = np.clip(t, 0, 255);
                        c.astype(np.uint8).Dispose();
                    });
                ShouldCostAtMost(1.0, "clip(int16 * 0.5f, -100, 100)", NDExpr.Clip((NDExpr)i16 * 0.5f, -100f, 100f), () =>
                {
                    using var t = np.multiply(i16, 0.5f);
                    np.clip(t, -100f, 100f).Dispose();
                });
            }
        }
    }
}
