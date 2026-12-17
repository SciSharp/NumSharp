using System;
using System.Linq;
using System.Numerics;
using System.Security.Cryptography;

namespace NumSharp.Tests.Logic
{
    /// <summary>Complex close decisions from NumPy 2.5.4, also checked with 2.4.2.</summary>
    [TestClass]
    public class ComplexCloseTests
    {
        [TestMethod]
        public void CartesianProduct_HandlesNaNsAndInfinitiesByWholeElement()
        {
            // z = (v[:,None] + 1j*v) with the two components assigned separately to preserve infinities.
            // Hash np.isclose(np.repeat(z, z.size), np.tile(z.ravel(), z.size), ...).tobytes().
            double[] v = [0, -0d, 1, -2, double.Epsilon, 1e-300, 1e300, double.MaxValue,
                double.PositiveInfinity, double.NegativeInfinity, double.NaN, -double.NaN];
            var z = (from re in v from im in v select new Complex(re, im)).ToArray();
            using var a = np.array(z.SelectMany(x => Enumerable.Repeat(x, z.Length)).ToArray());
            using var b = np.array(Enumerable.Range(0, z.Length).SelectMany(_ => z).ToArray());

            void Check(double rtol, double atol, bool equalNan, string digest)
            {
                using var mask = np.isclose(a, b, rtol, atol, equalNan);
                Assert.AreEqual(digest, Convert.ToHexString(SHA256.HashData(mask.tobytes())).ToLowerInvariant());
                Assert.IsFalse(np.allclose(a, b, rtol, atol, equalNan));
            }

            Check(1e-5, 1e-8, false, "8b4bdc0f7fc385a9c2aa12006219ce1e6c4f32461e9a682d3a2f3dc7b4815a54");
            Check(1e-5, 1e-8, true, "e83dbfeb63b77f92221746734b2525edafc948a2aed5a3025468c243fa938201");
            Check(0, double.PositiveInfinity, false, "ff08a5996bf9cc0d4ec422eedc31d32a7765b8c71910f4abc3e467527247d274");
            Check(0, double.PositiveInfinity, true, "f01c66479235cc306961de1dfeae4d6a4054dccd315786209cadb371ca61bb26");
            Check(1, 0, false, "c4cb3bce6fd3d75ca5f61a5c090042ea53469af0b6ae8a1e18d481bf729d3e08");
            Check(-1, -1, true, "d38e91ab90e774da2a37fd78479cd7c7243167455fd7e31e49f7f7c8be3d3b8e");
        }

        [TestMethod]
        public void MagnitudeUsesFma_ToleranceRoundsTwice()
        {
            // The first pair's norm rounds one ULP lower without FMA. The second pair's
            // tolerance rounds one ULP higher if rtol * abs(b) and the addition contract.
            void Check(Complex x, Complex y, double rtol, double atol, bool expected)
            {
                using var a = np.array(Enumerable.Repeat(x, 9).ToArray());
                using var b = np.array(Enumerable.Repeat(y, 9).ToArray());
                using var mask = np.isclose(a, b, rtol, atol);
                CollectionAssert.AreEqual(Enumerable.Repeat(expected, 9).ToArray(), mask.ToArray<bool>());
                Assert.AreEqual(expected, np.allclose(a, b, rtol, atol));
            }

            var z = new Complex(0.320750320879281, 0.3247785819100204);
            Check(z, Complex.Zero, 0, 0.45646675192356073, false);
            Check(z, Complex.Zero, 0, 0.4564667519235608, true);
            const double re = 0.6510612978616852;
            Check(new Complex(re, 1.1037073093089174), re, 0.4840923829699646, 0.7885334941675362, false);
            Check(new Complex(re, 1.1037073093089171), re, 0.4840923829699646, 0.7885334941675362, true);
            Check(1, 2, .5, 0, true);
            Check(2, 1, .5, 0, false);
            Check(Complex.One, Complex.One, double.NaN, -1, true);
        }

        [TestMethod]
        public void SlicesEndAtBufferBoundary_EachLaneCanRejectAllClose()
        {
            foreach (int n in new[] { 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33, 65 })
            {
                var z = new Complex(2, -3);
                using var left = np.array(Enumerable.Repeat(z, n + 1).ToArray());
                using var right = np.array(Enumerable.Repeat(z + 1e-8, n + 2).ToArray());
                using var a = left["1:"];
                using var b = right["2:"];
                Assert.IsTrue(np.allclose(a, b));
                for (int j = 0; j < n; j++)
                {
                    right.SetAtIndex(Complex.ImaginaryOne, j + 2);
                    using var mask = np.isclose(a, b);
                    var expected = Enumerable.Repeat((byte)1, n).ToArray();
                    expected[j] = 0;
                    CollectionAssert.AreEqual(expected, mask.tobytes());
                    Assert.IsFalse(np.allclose(a, b));
                    right.SetAtIndex(z + 1e-8, j + 2);
                }
            }
        }

        [TestMethod]
        public void EqualNan_MatchesAcrossComponents_InColumnsAndBroadcasts()
        {
            Complex x = new(double.NaN, 1), y = new(double.PositiveInfinity, double.NaN);
            using var a = np.array(new[] { x, 1, 2, 3, x, 4, 5, x });
            using var b = np.array(new[] { y, 1, 2, 3, y, 4, 5, y });
            using var m1 = a.reshape(2, 4);
            using var m2 = b.reshape(2, 4);
            using var left = m1.T;
            using var right = m2.T;
            using var mask = np.isclose(left, right);
            CollectionAssert.AreEqual(new byte[] { 0, 0, 1, 1, 1, 1, 1, 0 }, mask.tobytes());
            CollectionAssert.AreEqual(new long[] { 1, 4 }, mask.Shape.Strides);
            Assert.IsFalse(mask.flags.owndata);
            Assert.IsTrue(mask.Shape.IsWriteable);
            Assert.IsFalse(np.allclose(left, left));
            Assert.IsTrue(np.allclose(left, right, equal_nan: true));
            using var row = right["0"];
            using var expanded = np.isclose(left, row, equal_nan: true);
            CollectionAssert.AreEqual(new byte[] { 1, 1, 0, 0, 0, 0, 0, 1 }, expanded.tobytes());
        }

        [TestMethod]
        public void TwoScalars_OwnAnImmutableBoolean()
        {
            using var a = np.array(new Complex(0, double.NaN));
            using var b = np.array(new Complex(double.NaN, 3));
            using var equal = np.isclose(a, b, equal_nan: true);
            using var different = np.isclose(a, b);
            Assert.IsTrue(equal.GetBoolean());
            Assert.IsFalse(different.GetBoolean());
            foreach (var scalar in new[] { equal, different })
            {
                Assert.AreEqual(0, scalar.ndim);
                Assert.IsTrue(scalar.flags.owndata);
                Assert.IsFalse(scalar.Shape.IsWriteable);
            }
        }
    }
}
