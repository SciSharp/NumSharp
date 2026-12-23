using System;
using System.Runtime.Intrinsics.X86;
using AwesomeAssertions.Execution;
using NumSharp.Backends.Iteration;
using NumSharp.Tests.Backends.Iterators;

namespace NumSharp.Tests
{
    public partial class OpenBugsNDExprTests
    {
        // ============================================================================
        //  FINDING 9 (fixed 2026-12-23): the vector plan was all or nothing, so one node or one dtype edge without a vector
        //  body made the whole tree run element by element.
        //
        //  NDExprVectorPlan.TryPlan asks every node; one refusal sent the tree to the scalar body. It knows one lane dtype,
        //  2:1 widenings under + - * / & | ^ only, and masks between dtypes of ONE size. Of the 144 dtype pairs,
        //  `Where(a > b, a, 0)` lost to its statements in 114, by 2 to 17 times in 93.
        //
        //  Such an expression is divided now by the way that suits each node (NDExpr.Routes.cs): vector kernels, loops of the
        //  engine and element kernels run one after another over blocks of a first-level cache. 16,384 elements, net10.0,
        //  microseconds:
        //                                       fused was   fused is   as statements
        //    a float32 polynomial + sign           77.6        4.0          4.4
        //    a float32 polynomial + hypot         112.6       13.9         14.7
        //    a float64 polynomial + sign           75.6        7.7          8.0
        //    where(uint8 > 128, 255, 0)            29.9        1.9          3.8
        //    where(int32 >= 0, float64, 0)         32.5        2.6          3.8
        //    where(float64 >= 0, float32, 0)       33.0        2.1          3.1
        //    where(int32 > 2.5, int32, 0)          38.5        1.3          2.5
        //    where(int64 < uint64, int64, 0)       63.1        4.1          5.3
        //    where(float16 > float16, float16, 0)  91.0        2.3         35.4
        //    (float64 * 100).astype(int32)         12.2        2.2          3.7
        //    clip(float32 * 255).astype(uint8)     23.3        1.5          3.7
        //    clip(int16 * 0.5f, -100, 100)         49.5        1.4          9.3
        //
        //  The pins hold what these numbers follow from: which part is computed by what. Values, lengths and layouts are in
        //  NDEvaluateRouteTests, every function and dtype too.
        // ============================================================================

        /// <summary>
        ///     Asserts how an expression is computed, on a host with AVX2, and that its values are the statements' on any.
        /// </summary>
        /// <param name="ways">A letter per part in the order they run: <c>E</c> a loop of the engine, <c>V</c> a vector kernel
        ///     (<see cref="NDEvaluateRouteTests.WaysOf"/>). An <c>s</c>, a kernel that computes one element after another, is what the
        ///     finding was about.</param>
        /// <param name="formula">What to call it in a failure.</param>
        /// <param name="tree">The expression.</param>
        /// <param name="statements">The same as np.* calls.</param>
        /// <exception cref="Exception">The assertion framework's failure exception for another way or another value.</exception>
        private static void ShouldRunAs(string ways, string formula, NDExpr tree, Func<NDArray> statements)
        {
            if (Avx2.IsSupported)
                NDEvaluateRouteTests.WaysOf(tree).Should().Be(ways, "{0}", formula);
            NDEvaluateSharedNodeTests.Text(np.evaluate(tree), anyNaN: true).Should().Be(NDEvaluateSharedNodeTests.Text(statements(), anyNaN: true), "{0}", formula);
        }

        /// <summary>
        ///     Regression pin (fixed 2026-12-23): one node without a vector body costs its own time, not the tree's. It is computed by
        ///     the engine's loop for the function, and the nine operations around it stay in one vector kernel. A single Sign made the
        ///     tree 17 times slower than computing it with np.sign and fusing the rest.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when the rest of the tree is not computed in
        ///     vectors, or for a wrong value.</exception>
        [NDScoped]
        [TestMethod]
        public void OneScalarNode_DoesNotSlowTheRestOfTheTree()
        {
            NDArray x4 = Spread(1000, 0.1, 0.9, NPTypeCode.Single, 1), y4 = Spread(1000, -0.9, 0.9, NPTypeCode.Single, 2);
            NDArray x8 = Spread(1000, 0.1, 0.9, NPTypeCode.Double, 1), y8 = Spread(1000, -0.9, 0.9, NPTypeCode.Double, 2);
            NDExpr Around(NDArray x, NDArray y, NDExpr node) => (((0.21 * (NDExpr)x + 0.3) * x + 0.4) * x + 0.5) * x * y + node;
            NDArray Value(NDArray x, NDArray y, NDArray node) => np.add(np.evaluate((((0.21 * (NDExpr)x + 0.3) * x + 0.4) * x + 0.5) * x * y), node);
            using (new AssertionScope())
            {
                ShouldRunAs("EV", "a float32 polynomial plus sign(y)", Around(x4, y4, NDExpr.Sign(y4)), () => Value(x4, y4, np.sign(y4)));
                ShouldRunAs("EV", "a float32 polynomial plus hypot(x, y)", Around(x4, y4, NDExpr.Hypot(x4, y4)), () => Value(x4, y4, np.hypot(x4, y4)));
                ShouldRunAs("EV", "a float64 polynomial plus sign(y)", Around(x8, y8, NDExpr.Sign(y8)), () => Value(x8, y8, np.sign(y8)));
            }
        }

        /// <summary>
        ///     Regression pin (fixed 2026-12-23): choosing by a condition of another dtype is computed in vectors: the condition becomes
        ///     bools in a kernel or an engine loop of its own lanes, and the selection reads these. It took 4 to 15 times as long as
        ///     np.where over the comparison: thresholding a byte image, masking floats by an integer column, comparing integers with
        ///     a fraction, a signed column with an unsigned one.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when a selection goes element by element, or for
        ///     a wrong value.</exception>
        /// <remarks>Where both sides have one size, a single kernel holds the whole, which is what the first row, the control,
        ///     shows. A comparison of two dtypes is the engine's, which has one for int32 against 2.5 that needs no float64, and one
        ///     for int64 against uint64.</remarks>
        [NDScoped]
        [TestMethod]
        public void SelectionAcrossDtypes_IsNotSlowerFusedThanAsStatements()
        {
            NDArray u8 = Spread(1000, 0, 256, NPTypeCode.Byte, 1), i32 = Spread(1000, -60, 60, NPTypeCode.Int32, 1), i64 = Spread(1000, -60, 60, NPTypeCode.Int64, 1), u64 = Spread(1000, 0, 60, NPTypeCode.UInt64, 2);
            NDArray f4 = Spread(1000, -1, 1, NPTypeCode.Single, 1), f8 = Spread(1000, -1, 1, NPTypeCode.Double, 2), g8 = Spread(1000, -1, 1, NPTypeCode.Double, 3);
            NDArray h = Spread(1000, -1, 1, NPTypeCode.Half, 1), k = Spread(1000, -1, 1, NPTypeCode.Half, 2);
            using (new AssertionScope())
            {
                ShouldRunAs("V", "the control: where(float64 >= 0, float64, 0)", NDExpr.Where((NDExpr)f8 >= 0, g8, 0), () => np.where(np.greater_equal(f8, 0), g8, 0));
                ShouldRunAs("VV", "where(uint8 > 128, 255, 0)", NDExpr.Where((NDExpr)u8 > 128, 255, 0), () => np.where(np.greater(u8, 128), 255, 0));
                ShouldRunAs("VV", "where(int32 >= 0, float64, 0)", NDExpr.Where((NDExpr)i32 >= 0, f8, 0), () => np.where(np.greater_equal(i32, 0), f8, 0));
                ShouldRunAs("VV", "where(float64 >= 0, float32, 0)", NDExpr.Where((NDExpr)f8 >= 0, f4, 0), () => np.where(np.greater_equal(f8, 0), f4, 0));
                ShouldRunAs("EV", "where(int32 > 2.5, int32, 0)", NDExpr.Where((NDExpr)i32 > 2.5, i32, 0), () => np.where(np.greater(i32, 2.5), i32, 0));
                ShouldRunAs("EV", "where(int64 < uint64, int64, 0)", NDExpr.Where((NDExpr)i64 < (NDExpr)u64, i64, 0), () => np.where(np.less(i64, u64), i64, 0));
                ShouldRunAs("EE", "where(float16 > float16, float16, 0)", NDExpr.Where((NDExpr)h > (NDExpr)k, h, 0), () => np.where(np.greater(h, k), h, 0));
            }
        }

        /// <summary>
        ///     Regression pin (fixed 2026-12-23): a conversion inside a tree is the loop of astype, and the arithmetic around it stays in
        ///     vectors. A Cast node was scalar for every pair of dtypes and took its neighbours along: 3 times the statements for
        ///     float64 to int32, 6 times for the clip-and-convert that ends an image pipeline.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when a tree with a conversion goes element by
        ///     element, or for a wrong value.</exception>
        /// <remarks>The last row converts implicitly: int16 times a float32 literal.</remarks>
        [NDScoped]
        [TestMethod]
        public void ConversionInATree_IsNotSlowerFusedThanAsStatements()
        {
            NDArray f8 = Spread(1000, -1, 1, NPTypeCode.Double, 1), f4 = Spread(1000, 0, 1, NPTypeCode.Single, 2), i16 = Spread(1000, -400, 400, NPTypeCode.Int16, 1);
            using (new AssertionScope())
            {
                ShouldRunAs("VE", "(float64 * 100).astype(int32)", NDExpr.Cast((NDExpr)f8 * 100, np.int32), () => np.multiply(f8, 100).astype(np.int32));
                ShouldRunAs("VE", "clip(float32 * 255, 0, 255).astype(uint8)", NDExpr.Cast(NDExpr.Clip((NDExpr)f4 * 255f, 0, 255), np.uint8),
                    () => np.clip(np.multiply(f4, 255f), 0, 255).astype(np.uint8));
                ShouldRunAs("EV", "clip(int16 * 0.5f, -100, 100)", NDExpr.Clip((NDExpr)i16 * 0.5f, -100f, 100f), () => np.clip(np.multiply(i16, 0.5f), -100f, 100f));
            }
        }
    }
}
