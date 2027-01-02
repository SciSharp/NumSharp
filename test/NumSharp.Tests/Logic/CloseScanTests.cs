using System;
using System.Linq;
using AwesomeAssertions;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using NumSharp.Backends;

namespace NumSharp.Tests.Logic
{
    /// <summary>NumPy 2.5.4 isclose, allclose and array_equal at the boundaries of dense scans.</summary>
    [TestClass]
    public class CloseScanTests
    {
        [TestMethod]
        public void SlicesEndingAtTheBufferBoundary_PackOnlyValidLanes()
        {
            foreach (int n in new[] { 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 65, 257 })
            {
                // Both views finish at the last element. Different offsets catch an unadjusted base pointer.
                int[] x = Enumerable.Range(-1, n + 1).ToArray();
                int[] y = Enumerable.Range(-2, n + 2).ToArray();
                for (int i = 0; i < n; i++)
                    if (i % 3 == 0 || i == n - 1) y[i + 2]++;
                byte[] expected = Enumerable.Range(0, n).Select(i =>
                    (byte)(i % 3 == 0 || i == n - 1 ? 0 : 1)).ToArray();
                foreach (var type in new[] { NPTypeCode.Double, NPTypeCode.Single, NPTypeCode.Int32, NPTypeCode.Half })
                {
                    using var left = np.array(x);
                    using var right = np.array(y);
                    using var ax = left.astype(type);
                    using var by = right.astype(type);
                    using var a = ax["1:"];
                    using var b = by["2:"];
                    using var close = np.isclose(a, b);
                    close.typecode.Should().Be(NPTypeCode.Boolean);
                    close.tobytes().Should().Equal(expected);
                    np.allclose(a, b).Should().BeFalse();
                    np.allclose(a, a).Should().BeTrue();
                }
            }
        }

        [TestMethod]
        public void Half_DefaultAndLastExactTolerance_RejectEveryDistinctNeighbor()
        {
            // NumPy 2.5.4: nextafter(y, ±inf) is close only at the infinity it points at.
            var values = Enumerable.Range(0, 65536).Select(i => BitConverter.UInt16BitsToHalf((ushort)i)).ToArray();
            using var y = np.array(values);
            foreach (bool up in new[] { true, false })
            {
                using var x = np.array(values.Select(v => up ? Half.BitIncrement(v) : Half.BitDecrement(v)).ToArray());
                var expected = new byte[65536];
                expected[up ? 0x7c00 : 0xfc00] = 1;
                using var defaults = np.isclose(x, y);
                using var limit = np.isclose(x, y, 1.0 / 4096, 0);
                CollectionAssert.AreEqual(expected, defaults.tobytes());
                CollectionAssert.AreEqual(expected, limit.tobytes());
            }
        }

        [TestMethod]
        public void Half_NextRelativeToleranceAndFirstSubnormal_AcceptDistinctValues()
        {
            const double lastExact = 1.0 / 4096;
            double above = (double)Half.BitIncrement((Half)lastExact);
            Half reference = (Half)(1.0 / 8192);
            using var left = np.array(Enumerable.Repeat(Half.BitDecrement(reference), 35).ToArray());
            using var right = np.array(Enumerable.Repeat(reference, 34).ToArray());
            using var x = left["2:"];
            using var y = right["1:"];
            using var before = np.isclose(x, y, lastExact, 0);
            using var after = np.isclose(x, y, above, 0);
            before.ToArray<bool>().Should().OnlyContain(b => !b);
            after.ToArray<bool>().Should().OnlyContain(b => b);
            np.allclose(x, y, above, 0).Should().BeTrue();
            double midpoint = 1.0 / 33554432;
            np.allclose(x, y, 0, midpoint).Should().BeFalse();
            np.allclose(x, y, 0, System.Math.BitIncrement(midpoint)).Should().BeTrue();
        }

        [TestMethod]
        public void Half_EqualityAcrossBlocks_HandlesZeroSignsAndDifferentNaNs()
        {
            var data = Enumerable.Repeat((Half)1, 65).ToArray();
            data[0] = (Half)0;
            using var a = np.array(data);
            using var b = a.copy();
            b.SetAtIndex(BitConverter.UInt16BitsToHalf(0x8000), 0);
            np.array_equal(a, b).Should().BeTrue();
            np.array_equiv(a, b).Should().BeTrue();
            foreach (int index in new[] { 1, 15, 16, 31, 32, 63, 64 })
            {
                a.SetAtIndex(BitConverter.UInt16BitsToHalf(0x7c01), index);
                b.SetAtIndex(BitConverter.UInt16BitsToHalf(0xfe23), index);
                np.array_equiv(a, b).Should().BeFalse();
                np.array_equal(a, b).Should().BeFalse();
                np.allclose(a, b).Should().BeFalse();
                np.array_equal(a, b, equal_nan: true).Should().BeTrue();
                np.allclose(a, b, equal_nan: true).Should().BeTrue();
                b.SetAtIndex((Half)1, index);
                np.array_equal(a, b, equal_nan: true).Should().BeFalse();
                np.allclose(a, b, equal_nan: true).Should().BeFalse();
                a.SetAtIndex((Half)1, index);
            }
        }

        [TestMethod]
        public void Half_ReferenceScalar_IsAsymmetricAndKeepsFortranOrder()
        {
            Half[] row = { (Half)90, (Half)100, (Half)111, Half.PositiveInfinity, Half.NaN };
            using var raw = np.array(Enumerable.Repeat(row, 7).SelectMany(r => r).ToArray());
            using var matrix = raw.reshape(7, 5);
            using var values = matrix.T;
            using var scalar = NDArray.Scalar((Half)100);
            using var right = np.isclose(values, scalar, 0.1, 0);
            using var left = np.isclose(scalar, values, 0.1, 0);
            right.Shape.Strides.Should().Equal(1L, 5L);
            left.Shape.Strides.Should().Equal(1L, 5L);
            right.ToArray<bool>().Should().Equal(Enumerable.Range(0, 35).Select(i => i < 14));
            left.ToArray<bool>().Should().Equal(Enumerable.Range(0, 35).Select(i => i >= 7 && i < 21));
        }

        [TestMethod]
        public void Half_NonfiniteAndNegativeTolerances_KeepReferenceAndEqualityRules()
        {
            double[] x = { double.PositiveInfinity, 65504, double.NegativeInfinity, double.NaN, double.NaN,
                           1, 0, -0.0, 1, 3, -65504 };
            double[] y = { 1, -65504, double.PositiveInfinity, double.NaN, 0,
                           double.PositiveInfinity, -0.0, 0, 0, -3, double.PositiveInfinity };
            using var a = np.array(x.Select(v => (Half)v).ToArray());
            using var b = np.array(y.Select(v => (Half)v).ToArray());
            using var absolute = np.isclose(a, b, 0, double.PositiveInfinity, true);
            using var relative = np.isclose(a, b, double.PositiveInfinity, 1, true);
            using var negative = np.isclose(a, b, 1.5, -2, true);
            absolute.tobytes().Should().Equal(new byte[] { 1, 1, 0, 1, 0, 0, 1, 1, 1, 1, 0 });
            relative.tobytes().Should().Equal(new byte[] { 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0 });
            negative.tobytes().Should().Equal(new byte[] { 0, 1, 0, 1, 0, 0, 1, 1, 0, 0, 0 });
        }

        [TestMethod]
        public void FortranOrder_PreservesStridesAndWritableIndependentResult()
        {
            using var left = np.array(new double[,] { { 1, 2, 3 }, { 4, 5, 6 }, { 7, 8, 9 } });
            using var right = np.array(new double[,] { { 1, 2, 3 }, { 0, 5, 6 }, { 7, 0, 9 } });
            using var a = left.T;
            using var b = right.T;
            using var mask = np.isclose(a, b);
            mask.Shape.Strides.Should().Equal(1L, 3L);
            mask.flags.owndata.Should().BeFalse();
            mask.Shape.IsWriteable.Should().BeTrue();
            mask.ToArray<bool>().Should().Equal(true, false, true, true, true, false, true, true, true);
            mask.SetAtIndex(false, 0);
            np.allclose(a, a).Should().BeTrue();
            left.GetAtIndex<double>(0).Should().Be(1);
            using var crossed = np.isclose(left, b);
            crossed.Shape.Strides.Should().Equal(3L, 1L);
            crossed.ToArray<bool>().Should().Equal(true, false, false, false, true, false, false, false, true);
        }

        [TestMethod]
        public void ReferenceScalar_AndLeftScalar_AreAsymmetric()
        {
            using var values = np.array(new[] { 90.0, 100.0, 111.0, double.PositiveInfinity, double.NaN });
            using var scalar = NDArray.Scalar(100.0);
            using var a = np.isclose(values, scalar, 0.1, 0);
            using var b = np.isclose(scalar, values, 0.1, 0);
            a.ToArray<bool>().Should().Equal(true, true, false, false, false);
            b.ToArray<bool>().Should().Equal(false, true, true, false, false);
            using var pair = values[":2"];
            np.allclose(pair, 100.0, 0.1, 0).Should().BeTrue();
            np.allclose(100.0, pair, 0.1, 0).Should().BeFalse();
        }

        [TestMethod]
        public void NonFiniteTolerance_OnlyTheReferenceNeedsToBeFinite()
        {
            using var a = np.array(new[] { double.MaxValue, double.PositiveInfinity, 1.0, double.NaN,
                                           -0.0, double.NegativeInfinity, 2.0, double.NaN, double.PositiveInfinity });
            using var b = np.array(new[] { -double.MaxValue, 1.0, double.PositiveInfinity, double.NaN,
                                           0.0, double.NegativeInfinity, 2.0, 1.0, 1.0 });
            using var close = np.isclose(a, b, 0, double.PositiveInfinity, equal_nan: true);
            close.ToArray<bool>().Should().Equal(true, true, false, true, true, true, true, false, true);
            using var negative = np.isclose(a, b, -1, -1);
            negative.ToArray<bool>().Should().Equal(false, false, false, false, true, true, true, false, false);
            using var invalid = np.isclose(a, b, double.NaN, 1, equal_nan: true);
            invalid.ToArray<bool>().Should().Equal(false, false, false, true, true, true, true, false, false);
        }

        [TestMethod]
        public void FirstMiddleAndLastMismatch_ControlBothReductions()
        {
            foreach (var type in new[] { NPTypeCode.Single, NPTypeCode.Double })
            foreach (int index in new[] { 0, 7, 8, 16, 32 })
            {
                var x = Enumerable.Repeat(1.0, 33).ToArray();
                x[index] = double.NaN;
                x[(index + 1) % 33] = -0.0;
                var y = (double[])x.Clone();
                y[(index + 1) % 33] = 0.0;
                using var left = np.array(x);
                using var right = np.array(y);
                using var a = left.astype(type);
                using var b = right.astype(type);
                np.allclose(a, b).Should().BeFalse();
                np.allclose(a, b, equal_nan: true).Should().BeTrue();
                np.array_equal(a, b, equal_nan: true).Should().BeTrue();
                if (type == NPTypeCode.Single) b.SetAtIndex(1.0f, index);
                else b.SetAtIndex(1.0, index);
                np.allclose(a, b, equal_nan: true).Should().BeFalse();
                np.array_equal(a, b, equal_nan: true).Should().BeFalse();
            }
        }

        [TestMethod]
        public void EmptyAndIncompatibleShapes_KeepTheBroadcastRules()
        {
            using var x = np.arange(8, dtype: NPTypeCode.Double);
            using var y = np.arange(9, dtype: NPTypeCode.Double);
            using var empty = x[":0"];
            using var mask = np.isclose(empty, empty);
            mask.size.Should().Be(0);
            np.allclose(empty, empty).Should().BeTrue();
            Assert.ThrowsException<IncorrectShapeException>(() => np.isclose(x, y));
            Assert.ThrowsException<IncorrectShapeException>(() => np.allclose(x, y));
        }

        private sealed class CountingEngine : DefaultEngine
        {
            public int Calls;
            public override NumSharp.Generic.NDArray<bool> IsClose(NDArray a, NDArray b, double rtol, double atol, bool equal_nan)
            {
                Calls++;
                return base.IsClose(a, b, rtol, atol, equal_nan);
            }
        }

        [TestMethod]
        public void DerivedEngine_AllCloseStillHonorsIsCloseOverride()
        {
            var engine = new CountingEngine();
            using var a = np.arange(12, dtype: NPTypeCode.Double);
            a.TensorEngine = engine;
            np.allclose(a, a).Should().BeTrue();
            engine.Calls.Should().Be(1);
        }
    }
}
