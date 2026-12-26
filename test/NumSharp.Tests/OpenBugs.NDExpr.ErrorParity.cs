using System;
using AwesomeAssertions.Execution;
using NumSharp.Backends.Iteration;

namespace NumSharp.Tests
{
    public partial class OpenBugsNDExprTests
    {
        // ============================================================================
        //  FINDING 5, fixed 2026-12-22: some nodes refused with a .NET exception, and some did not refuse at all. The wider
        //  coverage is NDEvaluateRefusalTests and the oracle's block C19.
        //
        //  The error side of every factory was compared with NumPy 2.5.4 (class, then text):
        //    - 67 one-operand and 35 two-operand factories over 16 dtypes and all 256 dtype pairs, 10,032 calls: the class
        //      differed only for complex Cbrt / Deg2Rad / Rad2Deg / ATan2, which reached the IL emitter's
        //      NotSupportedException because their loop check was missing (NDExpr.Typing.cs refused the others first).
        //    - 2,477 calls whose error depends on a shape, an axis, an empty operand, a literal out of range, out= or
        //      where=. np.average, np.select and np.power were right in NumSharp; their nodes were not:
        //        * Average(x, w, axis) BROADCAST the weights. NumPy aligns one-dimensional weights with the axis, so for a
        //          square x and axis 0 the node weighted the wrong axis without an error: [4, 5, 6.33] for [5.29, 6.29, 7.86].
        //        * Select nonzero-tested a condition np.select refuses, and refused a default np.select wraps (it is
        //          np.select now, one node, NDExpr.Select.cs).
        //        * Power(uint8, -1) named integer powers where NumPy names the literal that does not fit.
        //        * operands that do not broadcast were listed all together; NumPy names those of the statement that fails.
        //    - 22,485 calls of every factory over 15 dtypes: no other exception that is not NumPy's.
        //  Two differences are NumSharp-wide, not the node's: a shape mismatch is an IncorrectShapeException (no ValueError)
        //  and a refused out= / where= an ArgumentException. They are not pinned here.
        //  The float16 / decimal refusals of Var, Std, NanMean and Average are pinned with the reductions.
        // ============================================================================

        /// <summary>
        ///     Regression pin (fixed 2026-12-22): a complex operand of a function NumPy has no complex loop for raises NumPy's
        ///     <see cref="TypeError"/> and text. Four nodes raised <see cref="NotSupportedException"/> ("Unary operation Cbrt not
        ///     supported for Complex"), so a <c>catch (TypeError)</c> that guards np.cbrt did not guard the fused call.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when a node raises another
        ///     class again.</exception>
        /// <remarks><c>NDExpr.Fabs</c> is the control: its loop check always existed.</remarks>
        [TestMethod]
        public void ComplexOperandWithoutALoop_RaisesNumPysTypeError()
        {
            using var c = np.array(new System.Numerics.Complex[] { 1, 2 });
            using var d = np.array(new double[] { 1, 2 });
            using (new AssertionScope())
            {
                foreach (var (ufunc, tree) in new (string, Func<NDExpr>)[]
                         {
                             ("fabs", () => NDExpr.Fabs(c)),
                             ("cbrt", () => NDExpr.Cbrt(c)),
                             ("deg2rad", () => NDExpr.Deg2Rad(c)),
                             ("rad2deg", () => NDExpr.Rad2Deg(c)),
                             ("arctan2", () => NDExpr.ATan2(c, c)),
                             ("arctan2", () => NDExpr.ATan2(c, d)),
                             ("arctan2", () => NDExpr.ATan2(d, c)),
                         })
                {
                    ShouldRaise<TypeError>(() => np.evaluate(tree()).Dispose(),
                        $"ufunc '{ufunc}' not supported for the input types, and the inputs could not be safely coerced to any " +
                        "supported types according to the casting rule ''safe''", $"np.{ufunc} of a complex operand");
                }
            }
        }

        /// <summary>
        ///     Regression pin (fixed 2026-12-22): <c>NDExpr.Average(x, axis, weights)</c> applies one-dimensional weights along
        ///     <c>axis</c>, as <c>np.average(x, axis, weights)</c> does. They broadcast against the LAST axis: a square matrix
        ///     averaged over its rows gave another average without an error, and any other shape an
        ///     <see cref="IncorrectShapeException"/>. The wider coverage is <c>NDEvaluateAverageTests</c>.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when the weights follow the wrong
        ///     axis again.</exception>
        /// <remarks>
        ///     NumPy 2.5.4 for x = [[1, 2, 3], [4, 5, 6], [7, 8, 10]] and w = [1, 2, 4]: axis 0 [5.285714285714286,
        ///     6.285714285714286, 7.857142857142857]. np.average reshapes such weights to stand along the axis
        ///     (_function_base_impl.average). Axis 1 is the control: there the last axis is the right one.
        /// </remarks>
        [TestMethod]
        public void Average_OneDimensionalWeights_StandAlongTheAxis()
        {
            using var square = np.array(new double[,] { { 1, 2, 3 }, { 4, 5, 6 }, { 7, 8, 10 } });
            using var wide = np.array(new double[,] { { 1, 2, 3 }, { 4, 5, 6 } });
            using var w3 = np.array(new double[] { 1, 2, 4 });
            using var w2 = np.array(new double[] { 1, 3 });

            double[] Fused(NDArray x, NDArray w, int axis)
            {
                using var r = np.evaluate(NDExpr.Average(x, axis, w));
                return r.ToArray<double>();
            }

            using (new AssertionScope())
            {
                Fused(square, w3, 1).Should().Equal(new[] { 2.4285714285714284, 5.428571428571429, 9 }, "the control: the last axis");
                Fused(square, w3, 0).Should().Equal(new[] { 5.285714285714286, 6.285714285714286, 7.857142857142857 },
                    "np.average(x, 0, w): the weights belong to the rows");
                double[] rows = null;
                Action act = () => rows = Fused(wide, w2, 0);
                act.Should().NotThrow("two weights fit the two rows of a (2, 3) array");
                rows.Should().Equal(new[] { 3.25, 4.25, 5.25 }, "np.average(x, 0, [1, 3])");
            }
        }

        /// <summary>
        ///     Regression pin (fixed 2026-12-22): weights of another shape need an axis: <c>np.average(x, weights: w)</c> over
        ///     a matrix and three weights raises <c>TypeError: Axis must be specified when shapes of a and weights
        ///     differ.</c> The node broadcast them and returned 5.619047619047619.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when the node computes a value NumPy
        ///     refuses to define again.</exception>
        [TestMethod]
        public void Average_WeightsOfAnotherShape_NeedAnAxis()
        {
            using var x = np.array(new double[,] { { 1, 2, 3 }, { 4, 5, 6 }, { 7, 8, 10 } });
            using var w = np.array(new double[] { 1, 2, 4 });
            using var single = np.array(new double[] { 2 });
            using (new AssertionScope())
            {
                foreach (var (what, call) in new (string, Action)[]
                         {
                             ("np.average itself, the control", () => np.average(x, weights: w).Dispose()),
                             ("three weights for nine values", () => np.evaluate(NDExpr.Average(x, weights: w)).Dispose()),
                             ("one weight for nine values", () => np.evaluate(NDExpr.Average(x, weights: single)).Dispose()),
                         })
                    ShouldRaise<TypeError>(call, "Axis must be specified when shapes of a and weights differ.", what);
            }
        }

        /// <summary>
        ///     Regression pin (fixed 2026-12-22): <c>NDExpr.Select</c> has np.select's one dtype over all its choices and the
        ///     default. It was a chain of np.where's, whose two-operand promotions give (float16, int16, uint16) float64 where
        ///     NumPy's is float32.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when the dtype is promoted two at a
        ///     time.</exception>
        /// <remarks>NumPy 2.5.4: <c>np.result_type(*choicelist, default)</c>. The clip half of this 2026-11-21 pin is
        ///     <see cref="OpenBugsNDExprReviewTests.Clip_IsOneThreeInputUfunc"/>. More in <c>NDEvaluateSelectTests</c>.</remarks>
        [TestMethod]
        public void Select_HasOneDtypeOverAllItsChoices()
        {
            using var first = np.array(new[] { true, false, false });
            using var second = np.array(new[] { false, true, false });
            using var halves = np.array(new[] { (Half)2, (Half)2, (Half)2 });
            using var shorts = np.array(new short[] { -5, 0, 5 });
            using var ushorts = np.array(new ushort[] { 1, 1, 1 });
            using var selected = np.evaluate(NDExpr.Select(new NDExpr[] { first, second }, new NDExpr[] { halves, shorts }, ushorts));
            selected.typecode.Should().Be(NPTypeCode.Single, "np.select([..], [float16, int16], uint16) is float32");
        }

        /// <summary>
        ///     Regression pin (fixed 2026-12-22): <c>NDExpr.Select</c> refuses a condition that is not boolean with np.select's
        ///     <c>TypeError</c>. It took the truth of numbers (and of text), so the common slip of passing the values instead
        ///     of the comparison (<c>Select({ x }, ...)</c> for <c>Select({ x &gt; 0 }, ...)</c>) computed something.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when a non-boolean condition is
        ///     accepted.</exception>
        /// <remarks>NumPy 2.5.4: <c>invalid entry 0 in condlist: should be boolean ndarray</c>. <c>NDExpr.Where</c>'s
        ///     condition is another matter: np.where does nonzero-test it.</remarks>
        [TestMethod]
        public void Select_RefusesAConditionThatIsNotBoolean()
        {
            using var x = np.array(new double[] { 1, 0, 3 });
            using var flags = np.array(new[] { true, false, true });
            using (new AssertionScope())
            {
                ShouldRaise<TypeError>(() => np.evaluate(NDExpr.Select(new NDExpr[] { x }, new NDExpr[] { x }, 0)).Dispose(),
                    "invalid entry 0 in condlist: should be boolean ndarray", "np.select([x], [x], 0)");
                ShouldRaise<TypeError>(() => np.evaluate(NDExpr.Select(new NDExpr[] { flags, x }, new NDExpr[] { x, x }, 0)).Dispose(),
                    "invalid entry 1 in condlist: should be boolean ndarray", "np.select([flags, x], [x, x], 0)");
            }
        }

        /// <summary>
        ///     Regression pin (fixed 2026-12-22): a Python-int choice or default beside a small integer array takes that array's
        ///     dtype and WRAPS, as np.select casts it: <c>np.select([flags], [uint8], 300)</c> is [1, 44, 3]. The node raised
        ///     <see cref="OverflowError"/>, np.where's answer.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when the node refuses the
        ///     literal.</exception>
        /// <remarks>np.select computes <c>result_type(*choices, default)</c> with the literal weak, then fills the result
        ///     through an unsafe cast; np.where goes through the scalar conversion that checks the range. NumSharp's np.select
        ///     follows NumPy and is the control.</remarks>
        [TestMethod]
        public void Select_LiteralOutsideTheDtype_Wraps()
        {
            using var flags = np.array(new[] { true, false, true });
            using var u8 = np.array(new byte[] { 1, 2, 3 });
            using (new AssertionScope())
            {
                using (var eager = np.select(new[] { flags }, new[] { u8 }, 300))
                    eager.ToArray<byte>().Should().Equal(new byte[] { 1, 44, 3 }, "the control: np.select([flags], [u8], 300)");
                byte[] fused = null;
                Action act = () =>
                {
                    using var r = np.evaluate(NDExpr.Select(new NDExpr[] { flags }, new NDExpr[] { u8 }, 300));
                    fused = r.ToArray<byte>();
                };
                act.Should().NotThrow("np.select casts its default, it does not check it");
                fused.Should().Equal(new byte[] { 1, 44, 3 }, "np.select([flags], [u8], 300)");
            }
        }

        /// <summary>
        ///     Regression pin (fixed 2026-12-22): a negative literal exponent that does not fit the array's dtype is that
        ///     literal's <see cref="OverflowError"/>: <c>np.power(uint8, -1)</c> says "Python integer -1 out of bounds for uint8".
        ///     The node raised "Integers to negative integer powers are not allowed." for every integer dtype.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when the other error is raised
        ///     again.</exception>
        /// <remarks>
        ///     NumPy converts the literal to the operand's dtype before any loop runs, so an unsigned array never reaches the
        ///     negative-power check; NumSharp's np.power has the same order. Where the literal fits (int64, -1) NumPy raises
        ///     that check as a ValueError: <see cref="NegativeIntegerPower_IsNumPysValueError"/>.
        /// </remarks>
        [TestMethod]
        public void Power_NegativeLiteralOutsideTheDtype_IsAnOverflowError()
        {
            using (new AssertionScope())
            {
                foreach (var (dtype, exponent) in new[]
                         {
                             (NPTypeCode.Byte, -1), (NPTypeCode.UInt16, -1), (NPTypeCode.UInt32, -1), (NPTypeCode.UInt64, -1),
                             (NPTypeCode.SByte, -300),
                         })
                {
                    using var x = np.ones(new Shape(3), DType.From(dtype));
                    ShouldRaise<OverflowError>(() => np.evaluate(NDExpr.Power(x, exponent)).Dispose(),
                        $"Python integer {exponent} out of bounds for {x.dtype}", $"np.power({x.dtype}, {exponent})");
                }
            }
        }

        /// <summary>
        ///     Regression pin (fixed 2026-12-22): floor, ceil and trunc of a char array have one dtype in both spellings. The node
        ///     kept char, as every integer dtype keeps its own (NumPy's integer loops of the three are the identity); np.floor
        ///     returned float64.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when the two spellings disagree
        ///     again.</exception>
        /// <remarks>char is NumSharp's own dtype and has no NumPy answer; uint16, its NumPy twin, is the control and keeps its
        ///     dtype in both.</remarks>
        [TestMethod]
        public void RoundingAChar_HasOneDtypeInBothSpellings()
        {
            using (new AssertionScope())
            {
                foreach (var dtype in new[] { NPTypeCode.UInt16, NPTypeCode.Char })
                {
                    using var x = np.ones(new Shape(3), DType.From(dtype));
                    foreach (var (name, eager, node) in new (string, Func<NDArray>, Func<NDExpr>)[]
                             {
                                 ("floor", () => np.floor(x), () => NDExpr.Floor(x)),
                                 ("ceil", () => np.ceil(x), () => NDExpr.Ceil(x)),
                                 ("trunc", () => np.trunc(x), () => NDExpr.Truncate(x)),
                             })
                    {
                        using var plain = eager();
                        using var fused = np.evaluate(node());
                        plain.typecode.Should().Be(fused.typecode, "np.{0} of {1} and its node compute the same thing", name, x.dtype);
                    }
                }
            }
        }
    }
}
