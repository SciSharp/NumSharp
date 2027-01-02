using System;
using System.Linq;
using System.Numerics;
using NumSharp.Tests.Utilities;

namespace NumSharp.Tests.LinearAlgebra
{
    /// <summary>
    ///     <c>np.cross</c> (main namespace) — every expectation probed against NumPy 2.5.4. Its
    ///     Array-API twin <c>np.linalg.cross</c> is this function with one <c>axis</c>; both take
    ///     3-vectors only since NumPy 2.5 (the 2-vector forms deprecated in 2.0 now raise).
    /// </summary>
    [TestClass]
    public class np_cross_test
    {
        private static NDArray Ints(params int[] v) => np.array(v);

        [TestMethod]
        public void Cross_ThreeByThree()
        {
            np.cross(Ints(1, 2, 3), Ints(4, 5, 6)).Should().BeOfValues(-3, 6, -3).And.BeShaped(3);
        }

        /// <summary>
        ///     NumPy 2.5 expired the 2-vector forms (a missing third component read as zero, a scalar z-component for two
        ///     2-vectors): any vector length but 3 raises, the lengths read after the axis move. NumPy 2.4 computed
        ///     <c>[12, -6, -3]</c>, <c>[-15, 12, -3]</c> and <c>-3</c> for these three calls.
        /// </summary>
        [TestMethod]
        public void Cross_TwoComponentVectors_RaiseSinceNumPy25()
        {
            new Action(() => np.cross(Ints(1, 2), Ints(4, 5, 6))).Should().Throw<ValueError>().WithMessage(
                "Both input arrays must be (arrays of) 3-dimensional vectors, but they are 2 and 3 dimensional instead.");
            new Action(() => np.cross(Ints(1, 2, 3), Ints(4, 5))).Should().Throw<ValueError>().WithMessage(
                "Both input arrays must be (arrays of) 3-dimensional vectors, but they are 3 and 2 dimensional instead.");
            new Action(() => np.cross(Ints(1, 2), Ints(4, 5))).Should().Throw<ValueError>().WithMessage(
                "Both input arrays must be (arrays of) 3-dimensional vectors, but they are 2 and 2 dimensional instead.");
        }

        [TestMethod]
        public void Cross_DtypePromotion_IntTimesFloatIsFloat()
        {
            var r = np.cross(np.array(new int[] {1, 2, 3}), np.array(new double[] {4, 5, 6}));
            r.Should().BeOfValues(-3, 6, -3).And.BeShaped(3);
            r.typecode.Should().Be(NPTypeCode.Double);
        }

        [TestMethod]
        public void Cross_UnsignedResultWraps_LikeNumPy()
        {
            // cross([1,2,3],[4,5,6]) has z = 1*5-2*4 = -3, which wraps to 253 in uint8.
            var r = np.cross(np.array(new int[] {1, 2, 3}).astype(NPTypeCode.Byte),
                np.array(new int[] {4, 5, 6}).astype(NPTypeCode.Byte));
            r.Should().BeOfValues(253, 6, 253).And.BeShaped(3);
            r.typecode.Should().Be(NPTypeCode.Byte);
        }

        [TestMethod]
        public void Cross_Axisc_PlacesComponentAxis()
        {
            var a = np.array(new int[,] {{1, 2, 3}, {4, 5, 6}});
            var b = np.array(new int[,] {{4, 5, 6}, {1, 2, 3}});
            np.cross(a, b, axisc: 0).Should().BeOfValues(-3, 3, 6, -6, -3, 3).And.BeShaped(3, 2);
        }

        [TestMethod]
        public void Cross_AxisaAxisb_DefineVectorsAlongFirstAxis()
        {
            var a = np.array(new int[,] {{1, 2, 3}, {4, 5, 6}, {7, 8, 9}});
            var b = np.array(new int[,] {{7, 8, 9}, {4, 5, 6}, {1, 2, 3}});
            np.cross(a, b, axisa: 0, axisb: 0)
                .Should().BeOfValues(-24, 48, -24, -30, 60, -30, -36, 72, -36).And.BeShaped(3, 3);
        }

        [TestMethod]
        public void Cross_Axis_OverridesAllThree()
        {
            var a = np.array(new int[,] {{1, 2, 3}, {4, 5, 6}, {7, 8, 9}});
            var b = np.array(new int[,] {{7, 8, 9}, {4, 5, 6}, {1, 2, 3}});
            np.cross(a, b, axis: 0)
                .Should().BeOfValues(-24, -30, -36, 48, 60, 72, -24, -30, -36).And.BeShaped(3, 3);
        }

        [TestMethod]
        public void Cross_BroadcastsLeadingAxes()
        {
            var a = np.array(new int[,] {{1, 2, 3}});
            var b = np.array(new int[,] {{4, 5, 6}, {7, 8, 9}});
            np.cross(a, b).Should().BeOfValues(-3, 6, -3, -6, 12, -6).And.BeShaped(2, 3);
        }

        [TestMethod]
        public void Cross_ReadsThroughNonContiguousLayouts()
        {
            var a = np.arange(1, 7).reshape(2, 3);
            var b = np.arange(7, 13).reshape(2, 3);
            // F-contiguous inputs read identically to C.
            np.cross(np.asfortranarray(a), np.asfortranarray(b))
                .Should().BeOfValues(-6, 12, -6, -6, 12, -6).And.BeShaped(2, 3);
            // reversed-row view.
            np.cross(a["::-1"], b).Should().BeOfValues(-3, 6, -3, -9, 18, -9).And.BeShaped(2, 3);
        }

        [TestMethod]
        public void Cross_ZeroDimensionInput_Raises()
        {
            new Action(() => np.cross(np.array(5), Ints(1, 2, 3)))
                .Should().Throw<ValueError>().WithMessage("At least one array has zero dimension");
        }

        [TestMethod]
        public void Cross_BadVectorLength_Raises()
        {
            new Action(() => np.cross(Ints(1, 2, 3, 4), Ints(1, 2, 3))).Should().Throw<ValueError>().WithMessage(
                "Both input arrays must be (arrays of) 3-dimensional vectors, but they are 4 and 3 dimensional instead.");
        }

        /// <summary>
        ///     The cross product of complex vectors is NumPy's to the last bit: it consists of calls of <c>np.multiply</c>, whose complex
        ///     product is fused, so the plain formula is another number in every second component. Two rows of NumPy's own values, and random
        ///     vectors against the statements of NumPy's function, dense, stepped, against one vector and stacked.
        /// </summary>
        /// <remarks>Regression pin (fixed 2026-12-24): 651 of 1,500 components of random vectors had another last bit.</remarks>
        [NDScoped]
        [TestMethod]
        public void Cross_OfComplexVectors_IsNumPysToTheLastBit()
        {
            NDArray a = np.array(new[,] { { new Complex(-0.652, -0.623), new Complex(-0.175, 0.149), new Complex(1.664, -1.608) }, { new Complex(0.659, 0.242), new Complex(-1.641, 0.235), new Complex(-0.005, 1.576) } });
            NDArray b = np.array(new[,] { { new Complex(0.317, -0.33), new Complex(0.511, -0.881), new Complex(-1.493, -0.656) }, { new Complex(2.253, -0.672), new Complex(-1.916, 0.38), new Complex(1.102, -0.11) } });
            // NumPy 2.5.4: np.cross(a, b), the bits of both parts of each component.
            Bits(np.cross(a, b)).Should().Equal(
                0x3fed9c92ddbdb5da, 0x400170abb44e50c6, 0xbfe22c3c9eecbfb4, 0xc003556a7ac81d3b, 0xbfec05faebc408d9, 0x3fc35675579af18a,
                0xbff3177a7008a698, 0x400bb01eabbcb1cd, 0x3fd2e0c5a8155d5c, 0x400ae1101b003687, 0x40017a294141e9b0, 0xbffd87000431bde9);

            var rng = new System.Random(8);
            NDArray Vectors(params int[] shape) => np.array(Enumerable.Range(0, shape.Aggregate(1, (n, d) => n * d)).Select(_ => new Complex(rng.NextDouble() - 0.5, rng.NextDouble() - 0.5)).ToArray()).reshape(shape);
            NDArray x = Vectors(60, 3), y = Vectors(60, 3), stack = Vectors(4, 15, 3);
            foreach (var (left, right, how) in new[]
                     {
                         (x, y, "dense rows"), (x["::2"], y["::-2"], "stepped rows"), (x, y[7], "one vector on the right"), (x[3], y, "one vector on the left"),
                         (stack, y.reshape(4, 15, 3), "a stack"), (stack, y[":15"], "a stack against one matrix"), (x[":, ::-1"], y[":, ::-1"], "reversed components"),
                     })
            {
                NDArray x0 = left["..., 0"], x1 = left["..., 1"], x2 = left["..., 2"], y0 = right["..., 0"], y1 = right["..., 1"], y2 = right["..., 2"];
                NDArray expected = np.stack(new[]
                {
                    np.multiply(x1, y2) - np.multiply(x2, y1), np.multiply(x2, y0) - np.multiply(x0, y2), np.multiply(x0, y1) - np.multiply(x1, y0),
                }, axis: -1);
                Bits(np.cross(left, right)).Should().Equal(Bits(expected), how);
            }

            static ulong[] Bits(NDArray r) => np.ascontiguousarray(r).ToArray<Complex>().SelectMany(c => new[] { BitConverter.DoubleToUInt64Bits(c.Real), BitConverter.DoubleToUInt64Bits(c.Imaginary) }).ToArray();
        }

        /// <summary>
        ///     <c>axisc</c> is checked against the broadcast leading shape plus the vector axis for every call now (NumPy 2.4
        ///     skipped it for two 2-vectors, whose result had no vector axis).
        /// </summary>
        [TestMethod]
        public void Cross_AxiscOutOfBounds_RaisesWithPrefix()
        {
            new Action(() => np.cross(np.ones(new Shape(2, 3)), np.ones(new Shape(2, 3)), axisc: 3))
                .Should().Throw<AxisError>().WithMessage("axisc: axis 3 is out of bounds for array of dimension 2*");
        }

        [TestMethod]
        public void Cross_AxisOutOfBounds_RaisesWithPrefix()
        {
            var a = np.array(new int[,] {{1, 2, 3}});
            new Action(() => np.cross(a, a, axisa: 5))
                .Should().Throw<AxisError>().WithMessage("axisa: axis 5 is out of bounds for array of dimension 2*");
        }
    }
}
