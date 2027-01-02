using System;
using System.Linq;
using System.Numerics;

namespace NumSharp.Tests.Logic
{
    /// <summary>NumPy 2.4.2 and 2.5.4 agree on the masks, layouts and reductions below.</summary>
    [TestClass]
    public class ComplexCloseViewTests
    {
        private static void Check(NDArray a, NDArray b, byte[] expected, double rtol = 1e-5, double atol = 1e-8,
                                  bool equalNan = false, long[] strides = null)
        {
            using var result = np.isclose(a, b, rtol, atol, equalNan);
            Assert.AreEqual(NPTypeCode.Boolean, result.typecode);
            CollectionAssert.AreEqual(expected, result.tobytes());
            Assert.AreEqual(expected.All(x => x != 0), np.allclose(a, b, rtol, atol, equalNan));
            Assert.AreEqual(result.ndim == 0, result.flags.owndata);
            Assert.AreEqual(result.ndim != 0, result.Shape.IsWriteable);
            if (strides != null) CollectionAssert.AreEqual(strides, result.Shape.Strides);
        }

        [TestMethod]
        public void SignedSteps_EndAtLastElement_AndRejectEachBlockOrTail()
        {
            foreach (int n in new[] { 1, 3, 4, 5, 127, 128, 129, 257 })
            {
                var z = new Complex(1, 2);
                var data = Enumerable.Range(0, 2 * n).Select(i => i % 2 == 0 ? Complex.Zero : z).ToArray();
                using var left = np.array(data);
                using var right = np.array(data);
                using var x = left["1::2"];
                using var y = right["::-2"];
                var expected = Enumerable.Repeat((byte)1, n).ToArray();
                Check(x, y, expected);
                for (int i = 0; i < n; i++)
                {
                    left.SetAtIndex(Complex.One, 2 * i + 1);
                    expected[i] = 0;
                    Check(x, y, expected);
                    left.SetAtIndex(z, 2 * i + 1);
                    expected[i] = 1;
                }
            }
        }

        [TestMethod]
        public void BroadcastReference_CanChangeTheFinalOrder()
        {
            using var numbers = np.arange(24, dtype: NPTypeCode.Double);
            using var values = numbers.astype(NPTypeCode.Complex);
            using var cube = values.reshape(2, 4, 3);
            using var x = cube.transpose(0, 2, 1);
            using var r = np.array(new[] { 0d, 3, 6, 9 });
            using var y = np.broadcast_to(r, new Shape(2, 3, 4));
            using var dense = y.copy('C');
            var expected = new byte[24];
            Array.Fill(expected, (byte)1, 0, 4);
            Check(x, y, expected, strides: [12, 4, 1]);
            Check(x, dense, expected, strides: [12, 4, 1]);
            Check(x, r, expected, strides: [12, 1, 3]);
            Assert.IsFalse(y.Shape.IsWriteable);
        }

        [TestMethod]
        public void OuterBroadcast_UsesBothOffsets_AndKeepsNaNsByElement()
        {
            using var left = np.array(new[] { Complex.Zero, Complex.One, new Complex(double.NaN, double.PositiveInfinity) });
            using var right = np.array(new[] { 22d, 1d, 2d, double.NaN });
            using var x = left["1:"];
            using var column = x.reshape(2, 1);
            using var row = right["1:"];
            Check(column, row, [1, 0, 0, 0, 0, 0], strides: [3, 1]);
            Check(column, row, [1, 0, 0, 0, 0, 1], equalNan: true);
            Check(row, column, [1, 0, 0, 0, 0, 1], equalNan: true);
        }

        [TestMethod]
        public void MixedPairs_AllRealDtypes_KeepTheImaginaryPart()
        {
            using var bits = np.array(new[] { 0, 1, 1, 0, 1 });
            using var z = np.array(new[] { Complex.Zero, Complex.One, Complex.ImaginaryOne,
                                            new Complex(0, 1e-9), new Complex(1, 1e-4) });
            foreach (var dtype in new[] { NPTypeCode.Boolean, NPTypeCode.Byte, NPTypeCode.SByte, NPTypeCode.Int16,
                         NPTypeCode.UInt16, NPTypeCode.Int32, NPTypeCode.UInt32, NPTypeCode.Int64, NPTypeCode.UInt64,
                         NPTypeCode.Char, NPTypeCode.Decimal, NPTypeCode.Half, NPTypeCode.Single, NPTypeCode.Double })
            {
                using var real = bits.astype(dtype);
                Check(real, z, [1, 1, 0, 1, 0]);
                Check(z, real, [1, 1, 0, (byte)(dtype == NPTypeCode.Half ? 0 : 1), 0]);
            }
            using var max = np.array(new[] { ulong.MaxValue, (1UL << 53) + 3 });
            using var rounded = np.array(new[] { new Complex(18446744073709551616d, 0), new Complex(9007199254740996d, 0) });
            Check(max, rounded, [1, 1], 0, 0);
            Check(rounded, max, [1, 1], 0, 0);
        }

        [TestMethod]
        public void WeakComplex_UsesComplex64BesideHalfOrSingle_ButToleranceDependsOnReference()
        {
            using var z = np.array(new[] { new Complex(1, 1e-9), new Complex(0, 1e-9), new Complex(1.000000001, 0) });
            using var strong = np.array(z.GetComplex(0));
            using NDArray weak = z.GetComplex(0);
            using NDArray rounded = z.GetComplex(2);
            using var one = np.array(new[] { 1f, 0f, 1f });
            foreach (var dtype in new[] { NPTypeCode.Half, NPTypeCode.Single })
            {
                using var real = one.astype(dtype);
                Check(real, z, [1, 1, 0], 0, 1e-9);
                Check(z, real, [0, 0, 0], 0, 1e-9);
                Check(weak, real, dtype == NPTypeCode.Half ? [0, 0, 0] : [1, 0, 1], 0, 1e-9);
                Check(strong, real, [0, 0, 0], 0, 1e-9);
                Check(real, weak, [1, 0, 1], 0, 1e-9);
                Check(real, rounded, [1, 0, 1], 0, 0);
                Check(rounded, real, [1, 0, 1], 0, 0);
                using var specials = np.array(new[] { 1f, float.NaN, float.PositiveInfinity, float.NegativeInfinity });
                using var s = specials.astype(dtype);
                using NDArray both = new Complex(double.PositiveInfinity, double.NaN);
                Check(both, s, [0, 1, 0, 0], equalNan: true);
                Check(s, both, [0, 1, 0, 0], equalNan: true);
            }
        }

        [TestMethod]
        public void NarrowReference_TwoVectorBlocksAndTail_RoundEachOperation()
        {
            using var numbers = np.arange(1, 18);
            using var z = np.array(Enumerable.Range(1, 17).Select(i => new Complex(i, 0.001 * i + 0.0001)).ToArray());
            using var half = numbers.astype(NPTypeCode.Half);
            using var single = numbers.astype(NPTypeCode.Single);
            Check(z, half,   [1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], .001, .0001);
            Check(z, single, [0, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1], .001, .0001);
            using NDArray literal = new Complex(9.0000001, 0.00001);
            foreach (var real in new[] { half, single })
            {
                Check(real, literal, [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0], 0, 4);
                Check(literal, real, [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], .5, .0001);
                using var reverse = real["::-1"];
                Check(literal, reverse, [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0], .5, .0001);
            }
        }

        [TestMethod]
        public void BroadcastColumn_RoundsOneTolerancePerRow_IncludingTheTail()
        {
            var pattern = new[] { new Complex(1, 1e-9), new Complex(2, 0), new Complex(3, 1e-9), new Complex(4, 2) };
            using var row = np.array(Enumerable.Range(0, 17).Select(i => pattern[i % 4]).ToArray());
            using var references = np.array(new float[,] { { 1 }, { 2 }, { 3 } });
            using var half = references.astype(NPTypeCode.Half);
            var expected = new byte[3 * 17];
            for (int i = 1; i < 17; i += 4) expected[17 + i] = 1;
            Check(row, half, expected, 0, 1.1e-9, strides: [17, 1]);
            Check(row, references, expected, 0, 1e-9, strides: [17, 1]);
            for (int i = 0; i < 17; i += 4) expected[i] = 1;
            for (int i = 2; i < 17; i += 4) expected[34 + i] = 1;
            Check(row, references, expected, 0, 1.1e-9, strides: [17, 1]);
        }

        [TestMethod]
        public void EmptyAndIncompatibleShapes_KeepTheBroadcastRules()
        {
            using var a = np.array(new[] { Complex.One, Complex.Zero });
            using var b = np.array(new[] { 1f, 0f, 0f });
            using var empty = a[":0"];
            using var scalar = np.array(Complex.One);
            Check(empty, scalar, []);
            Check(scalar, empty, []);
            Assert.ThrowsException<IncorrectShapeException>(() => np.isclose(a, b));
            Assert.ThrowsException<IncorrectShapeException>(() => np.allclose(b, a));
        }

        [TestMethod]
        public void PythonMagnitude_AndArrayMagnitude_CanDifferByOneUlp()
        {
            var y = new Complex(0.6823518632481435, 0.053821018802222675);
            var x = new Complex(y.Real, 0.7382921776855772);
            using var a = np.array(Enumerable.Repeat(x, 9).ToArray());
            using var strong = np.array(y);
            using NDArray weak = y;
            Check(a, weak, Enumerable.Repeat((byte)1, 9).ToArray(), 1, 0);
            Check(a, strong, new byte[9], 1, 0);
            using NDArray huge = new Complex(double.MaxValue, double.MaxValue);
            Assert.AreEqual("absolute value too large", Assert.ThrowsException<OverflowError>(() => np.isclose(a, huge)).Message);
            Assert.ThrowsException<OverflowError>(() => np.allclose(a, huge));
        }
    }
}
