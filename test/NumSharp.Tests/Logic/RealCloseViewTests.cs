using System;
using System.Linq;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Logic
{
    /// <summary>Real isclose and allclose, checked with NumPy 2.4.2 and 2.5.4.</summary>
    [TestClass]
    public class RealCloseViewTests
    {
        private static readonly NPTypeCode[] RealTypes =
        [
            NPTypeCode.Boolean, NPTypeCode.Byte, NPTypeCode.SByte, NPTypeCode.Int16, NPTypeCode.UInt16,
            NPTypeCode.Int32, NPTypeCode.UInt32, NPTypeCode.Int64, NPTypeCode.UInt64, NPTypeCode.Char,
            NPTypeCode.Half, NPTypeCode.Single, NPTypeCode.Double, NPTypeCode.Decimal
        ];

        private static void Check(NDArray a, NDArray b, byte[] expected, double rtol = 1e-5, double atol = 1e-8,
                                  bool equalNan = false, long[] strides = null)
        {
            using var result = np.isclose(a, b, rtol, atol, equalNan);
            Assert.AreEqual(NPTypeCode.Boolean, result.typecode);
            CollectionAssert.AreEqual(expected, result.tobytes(), $"{a.typecode} against {b.typecode}");
            Assert.AreEqual(expected.All(x => x != 0), np.allclose(a, b, rtol, atol, equalNan));
            Assert.AreEqual(result.ndim == 0, result.flags.owndata);
            Assert.AreEqual(result.ndim != 0, result.Shape.IsWriteable);
            if (strides != null) CollectionAssert.AreEqual(strides, result.Shape.Strides);
        }

        [TestMethod]
        public void EveryOrderedRealPair_IndependentOffsetsAndFinalElement()
        {
            // 257 lanes cross the gather boundary. The last read touches the guard page boundary.
            using var left = np.array(Enumerable.Range(0, 514).Select(i => i / 2 % 2).ToArray());
            using var right = np.array(Enumerable.Range(0, 513).Select(i => i == 512 ? 1 : i / 2 % 2).ToArray());
            var expected = Enumerable.Repeat((byte)1, 257).ToArray();
            expected[256] = 0;
            foreach (var x in RealTypes)
            {
                using var a = left.astype(x);
                using var u = a["1::2"];
                foreach (var y in RealTypes)
                {
                    using var b = right.astype(y);
                    using var v = b["::2"];
                    Check(u, v, expected, strides: [1]);
                    using var backward = v["::-1"];
                    Check(u, backward, expected.AsEnumerable().Reverse().ToArray());
                }
            }
        }

        [TestMethod]
        public void NoncanonicalBooleanBytes_AreNormalizedInVectorsAndTail()
        {
            byte[] storage = [0, 1, 2, 3, 255, 0, 127, 128, 255];
            using var flags = np.frombuffer(storage, NPTypeCode.Boolean);
            using var values = np.array(new[] { 0, 1, 1, 1, 1, 1, 1, 0, 1 });
            Check(flags, values, [1, 1, 1, 1, 1, 0, 1, 0, 1]);
            Check(values, flags, [1, 1, 1, 1, 1, 0, 1, 0, 1]);
            CollectionAssert.AreEqual(new byte[] { 0, 1, 2, 3, 255, 0, 127, 128, 255 }, storage);
        }

        [TestMethod]
        public void DecimalOuterBroadcast_PreservesTheSlicedColumn()
        {
            using var values = np.array(new decimal[,] { { 90, 1 }, { 91, 2 }, { 92, 3 } });
            using var column = values[":,1:"];
            using var row = np.array(new decimal[] { 1, 3, 2, 4 });
            Check(column, row, [1, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0], strides: [4, 1]);
            Check(row, column, [1, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0], strides: [4, 1]);
        }

        [TestMethod]
        public void ReferencePrecision_RoundsProductAndSumBeforeTheComparison()
        {
            using var a = np.array(Enumerable.Range(1, 17).Select(i => i * 1.001 + .0001).ToArray());
            using var values = np.arange(1, 18);
            using var half = values.astype(NPTypeCode.Half);
            using var single = values.astype(NPTypeCode.Single);
            using var wide = values.astype(NPTypeCode.Double);
            Check(a, half,   [1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], .001, .0001);
            Check(a, single, [0, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1], .001, .0001);
            Check(a, wide, Enumerable.Repeat((byte)1, 17).ToArray(), .001, .0001);
        }

        [TestMethod]
        public void IntegerOnLeft_DifferenceFollowsPromotionWithTheInexactReference()
        {
            using var bytes = np.array(Enumerable.Repeat((byte)67, 17).ToArray());
            using var shorts = bytes.astype(NPTypeCode.Int16);
            using var half = np.array(Enumerable.Repeat((Half)26.359375, 17).ToArray());
            // The difference 40.640625 rounds to 40.625 in float16 and stays exact in float32.
            Check(bytes, half, Enumerable.Repeat((byte)1, 17).ToArray(), 0, 40.625);
            Check(shorts, half, new byte[17], 0, 40.625);

            using var x = np.array(Enumerable.Repeat((short)90, 17).ToArray());
            using var y = np.array(Enumerable.Repeat(23.387052536010742f, 17).ToArray());
            Check(x, y, Enumerable.Repeat((byte)1, 17).ToArray(), 0, 66.61294555664062);
            Check(y, x, new byte[17], 0, 66.61294555664062);
        }

        [TestMethod]
        public void IntegerShortcut_OneUnitAndThePrecedingTolerance()
        {
            using var a = np.array(Enumerable.Repeat(65534, 9).ToArray());
            using var b = np.array(Enumerable.Repeat(ushort.MaxValue, 9).ToArray());
            double boundary = 1.0 / ushort.MaxValue;
            Check(a, b, new byte[9], System.Math.BitDecrement(boundary), 0);
            Check(a, b, Enumerable.Repeat((byte)1, 9).ToArray(), boundary, 0);
        }

        [TestMethod]
        public void LargeIntegers_ConvertOnce_AndPythonEqualityKeepsTheInteger()
        {
            using var values = np.array(new ulong[] { 0, 1, (1UL << 53) + 3, (1UL << 63) + 1025, ulong.MaxValue });
            using var rounded = np.array(new[] { 0d, 1, 9007199254740996d, 9223372036854777856d, 18446744073709551616d });
            Check(values, rounded, [1, 1, 1, 1, 1], 0, 0);
            Check(rounded, values, [1, 1, 1, 1, 1], 0, 0);
            using NDArray signed = long.MaxValue;
            using NDArray unsigned = ulong.MaxValue;
            Check(signed, signed, [0], -1, 0);
            Check(unsigned, unsigned, [0], double.NaN, 0);
            Check(unsigned, unsigned, [1]);
        }

        [TestMethod]
        public void PythonReference_RoundsOnlyTheFinalTolerance_AndTestsOriginalFiniteness()
        {
            using var values = np.array(new[] { 1d, 0d, -0d, double.PositiveInfinity, double.NegativeInfinity, double.NaN });
            using NDArray literal = 1.000000001;
            using var strong = np.array(1.000000001);
            using NDArray huge = 1e100;
            foreach (var type in new[] { NPTypeCode.Half, NPTypeCode.Single })
            {
                using var a = values.astype(type);
                Check(a, literal, [1, 0, 0, 0, 0, 0], 0, 0);
                Check(a, strong, [0, 0, 0, 0, 0, 0], 0, 0);
                Check(a, huge, [1, 1, 1, 1, 1, 0]);
                Check(huge, a, [0, 0, 0, 1, 0, 0]);
            }
        }

        [TestMethod]
        public void BroadcastOrder_DependsOnMaterializingTheIntegerReference()
        {
            using var data = np.arange(24);
            using var cube = data.reshape(2, 4, 3);
            using var a = cube.transpose(0, 2, 1);
            using var row = np.array(new[] { 0, 3, 6, 9 });
            using var realRow = row.astype(NPTypeCode.Double);
            using var ints = np.broadcast_to(row, new Shape(2, 3, 4));
            using var doubles = np.broadcast_to(realRow, new Shape(2, 3, 4));
            var expected = new byte[24];
            Array.Fill(expected, (byte)1, 0, 4);
            Check(a, ints, expected, strides: [12, 1, 3]);
            Check(a, doubles, expected, strides: [12, 4, 1]);
            Check(a, realRow, expected, strides: [12, 1, 3]);
            Assert.IsFalse(ints.Shape.IsWriteable);
            Assert.IsFalse(doubles.Shape.IsWriteable);
        }

        [TestMethod]
        public void ReversedRows_EarlyExitWorksAtEveryPosition()
        {
            using var a = np.ones(27, dtype: NPTypeCode.Double);
            using var b = np.ones(27, dtype: NPTypeCode.Single);
            using var matrix = a.reshape(3, 9);
            using var x = matrix["::-1,::-1"];
            using var y = b.reshape(3, 9);
            var expected = Enumerable.Repeat((byte)1, 27).ToArray();
            Check(x, y, expected);
            for (int i = 0; i < 27; i++)
            {
                b.SetAtIndex(float.NaN, i);
                expected[i] = 0;
                Check(x, y, expected);
                b.SetAtIndex(1f, i);
                expected[i] = 1;
            }
        }
    }
}
