using System;
using System.Globalization;
using System.Linq;
using AwesomeAssertions.Execution;
using NumSharp.Backends.Iteration;

namespace NumSharp.Tests
{
    public partial class OpenBugsNDExprTests
    {
        // ============================================================================
        //  FINDING 2: the fused nodes ran NumPy's array loop where NumPy runs its scalar-operand loop.
        //  FIXED 2026-12-22.
        //
        //  Two of NumPy's ufuncs compute something else when an operand's step is 0, and np.evaluate knew neither:
        //    - np.power over float32 / float64 (DOUBLE_power / FLOAT_power, loops_umath_fp.dispatch.c.src) reads the
        //      exponent once and, for -1, 0, 0.5, 1 or 2, writes 1.0/x, 1.0, sqrt(x), x or x*x instead of calling pow.
        //      Not only the last bit: (-inf) ** 0.5 is nan (sqrt), pow gives +inf; (-0.0) ** 0.5 is -0.0, pow gives +0.0.
        //      In 2 million uniform values below 1000, about 1,000 differ for each of 2, 0.5 and -1 at float64.
        //    - np.clip with two scalar bounds keeps the element on a tie, so np.clip(-0.0, 0.0, 1.0) is -0.0, where the
        //      array-bound loop (min(max(x, lo), hi)) gives +0.0.
        //  np.power and np.clip follow both (Default.Power.StrideZero.cs, Default.ClipNDArray.ConstLoop.cs); BinaryNode
        //  and MinMaxNode emitted the array loop for every operand. The step is 0 for more than a literal: a 0-d array, a 0-d
        //  subtree (k * 2), a one-element exponent, and a column exponent against rows longer than half the buffer.
        //  One library function inherited the values: np.kaiser evaluates ((n - alpha) / alpha) ** 2.0 through the node and
        //  differed from NumPy in the last bits of 146 of 4,796 windows. (Clamp / Saturate are documented as
        //  np.minimum(np.maximum(x, lo), hi), whose answer is +0.0 in NumPy too: they are not part of this.)
        //
        //  Now a literal exponent is its short form in the kernel, a 0-d one is compared with the five once per vector, and
        //  np.clip is a node of its own with both of NumPy's loops. A call that repeats an exponent or a bound along some axis
        //  asks the engine's port of NumPy's decision which loop it is (NDExpr.Steps.cs). x ** 2, the most common power there
        //  is, went through pow, and took the tree's vectors with it. 4,096 elements, microseconds per call:
        //
        //                                 .NET 10 before    now     .NET 8 before    now    as statements
        //    x ** 2 * y                        37            1.5          37          1.5        3.0
        //    x ** 2 + y ** 2                   72            1.2          69          1.3        5.0
        //    x ** 0.5 * y                      36            3.2          36          3.1        5.6
        //    x ** k * y, k = 2 (0-d)           37            2.4          36          2.2        2.9
        //    exp(-x ** 2), float32             39            2.8          35          2.5        5.8
        //    exp(-x ** 1.7), float32           40           23            35         28         25     (pow itself is 21)
        //    x ** 2 - y, int32                  3.3          0.8           3.2        0.8        3.3
        //    x ** 2 + f64, x float32           22            0.9          21          0.9        5.5
        //    sum(x ** 2)                       37            1.0          34          1.3        2.6
        //    clip(x, 1, 2) * y                  1.3          0.9           1.2        1.0        3.5
        //
        //  The wider coverage is NDEvaluateStepTests and block C16 of evaluate.jsonl.
        // ============================================================================

        /// <summary>
        ///     Regression pin (fixed 2026-12-22): <c>NDExpr.Power(x, e)</c> with the scalar exponents 2, 0.5 and -1 is
        ///     <c>np.power(x, e)</c> bit for bit at float64 and float32, for a C# literal and for a 0-d array: x*x, sqrt(x) and
        ///     1/x, so <c>(-inf) ** 0.5</c> is nan and <c>(-0.0) ** 0.5</c> is -0.0. The node called pow: +inf, +0.0 and other
        ///     last bits.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when the node calls pow for a scalar
        ///     exponent again.</exception>
        /// <remarks>The three finite bases of each dtype are values whose pow differs from the short form in NumPy 2.5.4,
        ///     one per exponent.</remarks>
        [TestMethod]
        public void Power_ScalarExponent_IsNumPysShortForm()
        {
            using var f64 = np.array(new[] { double.NegativeInfinity, -0.0, 948.7720307338383, 729.8301278994721, 579.4075742763787 });
            using var f32 = np.array(new[] { float.NegativeInfinity, -0f, 318.6221618652344f, 211.95111083984375f, 216.64300537109375f });

            using (new AssertionScope())
            {
                foreach (var (x, exponent, numPyHex) in new[]
                         {
                             (f64, 2.0, "000000000000f07f0000000000000000c70a8cbb90782b418961fb07584120417e806b8c847d1441"),
                             (f64, 0.5, HostCpu.DefaultNaN64Hex + "0000000000000080c5bb184359cd3e40fb4a612eef033b406987359d25123840"),
                             (f64, -1.0, "0000000000000080000000000000f0ffa3c99b68c544513fd5e80191f572563f49b568e1f3465c3f"),
                             (f32, 2.0, "0000807f000000000b48c647467b2f4731563747"),
                             (f32, 0.5, HostCpu.DefaultNaN32Hex + "00000080c8cc8e41c9ef684132806b41"),
                             (f32, -1.0, "00000080000080ff85af4d3b089a9a3be240973b"),
                         })
                {
                    string call = string.Create(CultureInfo.InvariantCulture, $"np.power({x.dtype}, {exponent})");
                    using var literal = np.evaluate(NDExpr.Power(x, exponent));
                    OpenBugsNDExprReviewTests.BitsShouldBe(literal, numPyHex, call);

                    using var k = NDArray.Scalar(exponent).astype(x.dtype);
                    using var parameter = np.evaluate(NDExpr.Power(x, k));
                    OpenBugsNDExprReviewTests.BitsShouldBe(parameter, numPyHex, call + " with a 0-d exponent");
                }
            }
        }

        /// <summary>
        ///     Regression pin (fixed 2026-12-22): the other operands NumPy's power loop sees with step 0 take the same short form:
        ///     a 0-d subtree, a one-element exponent, a column exponent against rows of 5,000, a <c>where=</c> call, and the power
        ///     inside a reduction, whose sum over a -inf base is nan. Every one was pow's answer (+inf).
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when any of them calls pow again.</exception>
        /// <remarks>A column exponent against SHORT rows is buffered by NpyIter and calls pow in NumPy too, so the rows are
        ///     longer than half of <c>np.getbufsize()</c>; the engine's np.power models that rule.</remarks>
        [TestMethod]
        public void Power_EveryStepZeroExponent_IsNumPysShortForm()
        {
            string roots = HostCpu.DefaultNaN64Hex + "0000000000000080c5bb184359cd3e40fb4a612eef033b406987359d25123840";
            using var x = np.array(new[] { double.NegativeInfinity, -0.0, 948.7720307338383, 729.8301278994721, 579.4075742763787 });
            using var quarter = NDArray.Scalar(0.25);
            using var oneElement = np.array(new[] { 0.5 });
            using var rows = np.full(new Shape(2, 5000), double.NegativeInfinity);
            using var column = np.array(new double[,] { { 0.5 }, { 0.5 } });
            using var target = np.full(new Shape(5), 7.0);
            using var mask = np.array(new[] { true, false, true, false, true });

            using (new AssertionScope())
            {
                using var computed = np.evaluate(NDExpr.Power(x, NDExpr.Arr(quarter) * 2));
                OpenBugsNDExprReviewTests.BitsShouldBe(computed, roots, "np.power(x, np.array(0.25) * 2)");
                using var stretched = np.evaluate(NDExpr.Power(x, oneElement));
                OpenBugsNDExprReviewTests.BitsShouldBe(stretched, roots, "np.power(x, np.array([0.5]))");
                using var wide = np.evaluate(NDExpr.Power(rows, column));
                double.IsNaN((double)wide.GetAtIndex(0)).Should().BeTrue("np.power(np.full((2, 5000), -inf), np.full((2, 1), 0.5)) is all nan");
                np.evaluate(NDExpr.Power(x, 0.5), @out: target, where: mask);
                OpenBugsNDExprReviewTests.BitsShouldBe(target,
                    HostCpu.DefaultNaN64Hex + "0000000000001c40c5bb184359cd3e400000000000001c406987359d25123840", "np.power(x, 0.5, out=o, where=mask)");
                using var sum = np.evaluate(NDExpr.Sum(NDExpr.Power(x, 0.5)));
                double.IsNaN((double)sum.GetAtIndex(0)).Should().BeTrue("np.sum(np.power(x, 0.5)) with a -inf base is nan");
            }
        }

        /// <summary>
        ///     Regression pin (fixed 2026-12-22): <c>np.kaiser(272, 5.0)</c> has NumPy's bits: element 13 and its mirror are
        ///     0x3fb79bb596a301c3. Both ended in ...c5, because the window squares through <c>NDExpr.Power(inner, 2.0)</c>, which
        ///     called pow.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when the window squares through pow
        ///     again.</exception>
        [TestMethod]
        public void Kaiser_SquaresAsNumPyDoes()
        {
            using var window = np.kaiser(272, 5.0);
            using (new AssertionScope())
                foreach (int i in new[] { 13, 258 })
                    BitConverter.DoubleToInt64Bits((double)window.GetAtIndex(i)).Should().Be(0x3fb79bb596a301c3,
                        "np.kaiser(272, 5.0)[{0}] in NumPy 2.5.4", i);
        }

        /// <summary>
        ///     Regression pin (fixed 2026-12-22): <c>NDExpr.Clip(x, lo, hi)</c> with two scalar bounds keeps an element equal to a
        ///     bound, sign of zero included: <c>np.clip(-0.0, 0.0, 1.0)</c> is -0.0 and <c>np.clip(0.0, -1.0, 0.0)</c> 0.0, for
        ///     literals and 0-d arrays, at float64 and float32. The bound won the tie, which is NumPy's answer for ARRAY bounds
        ///     only.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when scalar bounds run the array-bound loop
        ///     again.</exception>
        /// <remarks>The array-bound case is checked beside it: there the bound wins.</remarks>
        [TestMethod]
        public void Clip_ScalarBounds_KeepATiedElement()
        {
            using var f64 = np.array(new[] { -0.0, 0.0, 1.0, -2.0 });
            using var f32 = np.array(new[] { -0f, 0f, 1f, -2f });

            using (new AssertionScope())
            {
                foreach (var (x, lo, hi, numPyHex) in new[]
                         {
                             (f64, 0.0, 1.0, "00000000000000800000000000000000000000000000f03f0000000000000000"),
                             (f64, -1.0, 0.0, "000000000000008000000000000000000000000000000000000000000000f0bf"),
                             (f32, 0.0, 1.0, "00000080000000000000803f00000000"),
                             (f32, -1.0, 0.0, "000000800000000000000000000080bf"),
                         })
                {
                    string call = string.Create(CultureInfo.InvariantCulture, $"np.clip({x.dtype}[-0, 0, 1, -2], {lo}, {hi})");
                    using var literals = np.evaluate(NDExpr.Clip(x, lo, hi));
                    OpenBugsNDExprReviewTests.BitsShouldBe(literals, numPyHex, call);

                    using var low = NDArray.Scalar(lo).astype(x.dtype);
                    using var high = NDArray.Scalar(hi).astype(x.dtype);
                    using var parameters = np.evaluate(NDExpr.Clip(x, low, high));
                    OpenBugsNDExprReviewTests.BitsShouldBe(parameters, numPyHex, call + " with 0-d bounds");
                }

                using var lows = np.zeros(new Shape(4), NPTypeCode.Double);
                using var highs = np.ones(new Shape(4), NPTypeCode.Double);
                using var arrays = np.evaluate(NDExpr.Clip(f64, lows, highs));
                OpenBugsNDExprReviewTests.BitsShouldBe(arrays, "00000000000000000000000000000000000000000000f03f0000000000000000",
                    "np.clip with array bounds (the bound wins the tie)");
            }
        }

        /// <summary>
        ///     Regression pin (fixed 2026-12-22): squaring through a fused <c>Power</c> is a product in a vector kernel: the tree
        ///     has a vector plan, and its bits are x*x*y's on values whose pow is another number. It cost 11 to 45 times as much as
        ///     <c>np.power(x, 2) * y</c>, a pow per element and an element-by-element kernel for the multiply too.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when the square calls pow, or keeps the tree
        ///     out of vector code, again.</exception>
        [TestMethod]
        public void Power_BySquare_IsAProduct()
        {
            using var x = np.array(Enumerable.Repeat(new[] { 948.7720307338383, 757.7617475757002, 318.6221618652344 }, 11).SelectMany(v => v).ToArray());
            using var y = np.ones(x.Shape, NPTypeCode.Double);
            NDExpr tree = NDExpr.Power(NDExpr.Input(0), 2) * NDExpr.Input(1);
            var types = new[] { NPTypeCode.Double, NPTypeCode.Double };
            tree.ResolveNumPyTypes(types, out var nodeTypes);
            using var fused = np.evaluate(NDExpr.Power(x, 2) * NDExpr.Arr(y));
            using var product = np.evaluate(NDExpr.Arr(x) * x * NDExpr.Arr(y));
            using (new AssertionScope())
            {
                NDExprVectorPlan.TryPlan(tree, types, nodeTypes, out _, out _, out _).Should().Be(
                    System.Runtime.Intrinsics.Vector128.IsHardwareAccelerated, "x ** 2 * y runs in vectors");
                fused.ToArray<double>().Should().Equal(product.ToArray<double>(), "x ** 2 is x * x");
                // This witness distinguishes pow from multiplication on UCRT. Darwin's pow can itself square exactly.
                if (OperatingSystem.IsWindows())
                    System.Math.Pow(757.7617475757002, 2).Should().NotBe(757.7617475757002 * 757.7617475757002, "the values tell the two apart");
            }
        }

        /// <summary>
        ///     Regression pin (fixed 2026-12-22): a literal negative integer exponent is refused where NumPy refuses it, per
        ///     element and after the literal has been packed into the loop's dtype. The node refused it when the tree was typed,
        ///     before any size, mask or dtype was known: an empty base raised, a call whose mask skips every element raised, and
        ///     <c>uint8 ** -1</c> raised the integer-power error instead of the out-of-bounds one.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when the node decides at typing time
        ///     again.</exception>
        /// <remarks>NumPy 2.5.4: <c>np.power(np.array([], np.int64), -1)</c> is <c>array([], dtype=int64)</c>;
        ///     <c>np.power(i, -1, out=o, where=[False, False])</c> leaves <c>o</c>;
        ///     <c>np.power(np.uint8([1]), -1)</c> is <c>OverflowError: Python integer -1 out of bounds for uint8</c>.</remarks>
        [TestMethod]
        public void Power_NegativeLiteralExponent_IsRefusedPerElement()
        {
            using var empty = np.array(new long[0]);
            using var values = np.array(new long[] { 2, 3 });
            using var target = np.zeros(new Shape(2), NPTypeCode.Int64);
            using var none = np.array(new[] { false, false });
            using var bytes = np.array(new byte[] { 1 });

            using (new AssertionScope())
            {
                Action ofEmpty = () => np.evaluate(NDExpr.Power(empty, -1)).Dispose();
                ofEmpty.Should().NotThrow("an empty base has no element to refuse");
                Action masked = () => np.evaluate(NDExpr.Power(values, -1), @out: target, where: none);
                masked.Should().NotThrow("the mask skips every element");
                Action ofBytes = () => np.evaluate(NDExpr.Power(bytes, -1)).Dispose();
                ofBytes.Should().Throw<OverflowError>("the Python int is packed into uint8 first")
                    .WithMessage("Python integer -1 out of bounds for uint8");
            }
        }

        /// <summary>
        ///     Regression pin (fixed 2026-12-22): an integer to a negative integer power is NumPy's <see cref="ValueError"/> on
        ///     both routes, and <c>np.power</c> of an empty integer array returns the empty array. Both raised a bare
        ///     <see cref="ArgumentException"/>, and np.power refused the empty array too.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when the class is not NumPy's or the empty
        ///     call raises again.</exception>
        /// <remarks>The library half of the finding above. NumPy 2.5.4: <c>ValueError: Integers to negative integer powers are not
        ///     allowed.</c></remarks>
        [TestMethod]
        public void NegativeIntegerPower_IsNumPysValueError()
        {
            const string Text = "Integers to negative integer powers are not allowed.";
            using var empty = np.array(new long[0]);
            using var values = np.array(new long[] { 2, 3 });
            using var exponents = np.array(new long[] { 1, -1 });

            using (new AssertionScope())
            {
                Action fused = () => np.evaluate(NDExpr.Power(values, exponents)).Dispose();
                fused.Should().Throw<ValueError>("np.evaluate raises NumPy's class").WithMessage(Text);
                Action eager = () => np.power(values, exponents).Dispose();
                eager.Should().Throw<ValueError>("np.power raises NumPy's class").WithMessage(Text);
                Action ofEmpty = () => np.power(empty, -1).Dispose();
                ofEmpty.Should().NotThrow("np.power of an empty array has no element to refuse");
            }
        }
    }
}
