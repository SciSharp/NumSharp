using System;
using System.Linq;
using System.Numerics;
using System.Runtime.InteropServices;
using AwesomeAssertions;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Casting
{
    /// <summary>NumPy 2.5.4 broadcast_to(...).astype(...). Strides below are in elements.</summary>
    [TestClass]
    public class BroadcastCastTests
    {
        [TestMethod]
        public void SameDtypeCopy_PreservesRawBitsAndOwnsIndependentStorage()
        {
            // np.copy on a nonzero-offset view ending at the last element of the buffer.
            // Include a negative signaling NaN, negative zero and a quiet NaN with a payload.
            ulong[] bits = { 0, 0xfff0000000000003, 0, 0x8000000000000000, 0, 0x7ff8000000000042 };
            using var source = np.frombuffer(MemoryMarshal.AsBytes(bits.AsSpan()).ToArray(), NPTypeCode.Double);
            using var row = source["1::2"];
            using var a = np.broadcast_to(row, new Shape(65, 3));
            a.astype(NPTypeCode.Double, copy: false).Should().BeSameAs(a);
            ulong[] expected = { bits[1], bits[3], bits[5] };
            foreach (char order in "KCFA")
            {
                using var b = np.copy(a, order);
                b.typecode.Should().Be(NPTypeCode.Double);
                b.shape.Should().Equal(65L, 3L);
                b.Shape.Strides.Should().Equal(order is 'K' or 'F' ? new long[] { 1, 65 } : new long[] { 3, 1 });
                b.flags.owndata.Should().BeTrue();
                b.Shape.IsWriteable.Should().BeTrue();
                b.Shape.IsBroadcasted.Should().BeFalse();
                MemoryMarshal.Cast<byte, ulong>(b.tobytes()).ToArray().Should()
                    .Equal(Enumerable.Repeat(expected, 65).SelectMany(r => r));
                b.SetAtIndex(42.0, 0);
                MemoryMarshal.Cast<byte, ulong>(b.tobytes())[3].Should().Be(bits[1]);
            }
            a.Shape.IsWriteable.Should().BeFalse();
            MemoryMarshal.Cast<byte, ulong>(source.tobytes()).ToArray().Should().Equal(bits);
        }

        [TestMethod]
        public void SameDtypeCopy_MultipleBroadcastAxesPreserveNoncanonicalBoolBytes()
        {
            using var source = np.frombuffer(new byte[] { 0, 1, 2, 127, 128, 255 }, NPTypeCode.Boolean);
            using var reversed = source["::-1"];
            using var view = reversed.reshape(1, 2, 1, 3);
            using var a = np.broadcast_to(view, new Shape(9, 2, 8, 3));
            using var copy = a.copy('K');
            copy.Shape.Strides.Should().Equal(8L, 216L, 1L, 72L);
            byte[][] rows = { new byte[] { 255, 128, 127 }, new byte[] { 2, 1, 0 } };
            copy.tobytes().Should().Equal(from i in Enumerable.Range(0, 9)
                                          from row in rows
                                          from j in Enumerable.Range(0, 8)
                                          from x in row select x);
        }

        [TestMethod]
        public void SameDtypeCopy_TransposedDecimalKeepsSignAndScale()
        {
            decimal[] values = { new decimal(0, 0, 0, true, 7), 1.0000m, decimal.MinValue };
            using var row = np.array(values);
            using var a = np.broadcast_to(row, new Shape(67, 3));
            using var column = a.T;
            using var copy = column.astype(NPTypeCode.Decimal);
            copy.Shape.Strides.Should().Equal(67L, 1L);
            var expected = values.SelectMany(x => Enumerable.Repeat(x, 67)).ToArray();
            copy.tobytes().Should().Equal(MemoryMarshal.AsBytes(expected.AsSpan()).ToArray());
        }

        [TestMethod]
        public void RepeatedRow_AcrossRunCutoff_PreservesOrderAndOwnsEveryCopy()
        {
            using var source = np.array(new[] { 0, int.MinValue, 0, 5, 0, int.MaxValue });
            using var row = source["1::2"]; // The last value ends at the buffer boundary.
            double[] expected = { int.MinValue, 5, int.MaxValue };
            foreach (int rows in new[] { 63, 64, 65, 1024 })
            {
                using var a = np.broadcast_to(row, new Shape(rows, 3));
                a.astype(NPTypeCode.Int32, copy: false).Should().BeSameAs(a);
                foreach (char order in "KCFA")
                {
                    using var b = a.astype(NPTypeCode.Double, order, copy: false);
                    b.typecode.Should().Be(NPTypeCode.Double);
                    b.shape.Should().Equal(rows, 3L);
                    if (order is 'K' or 'F')
                        b.Shape.Strides.Should().Equal(1L, rows);
                    else
                        b.Shape.Strides.Should().Equal(3L, 1L);
                    b.flags.owndata.Should().BeTrue();
                    b.Shape.IsWriteable.Should().BeTrue();
                    b.Shape.IsBroadcasted.Should().BeFalse();
                    b.ToArray<double>().Should().Equal(Enumerable.Repeat(expected, rows).SelectMany(r => r));
                    b.SetAtIndex(42.0, 0);
                    b.ToArray<double>()[3].Should().Be(int.MinValue);
                }
                a.Shape.IsWriteable.Should().BeFalse();
                row.ToArray<int>().Should().Equal(int.MinValue, 5, int.MaxValue);
            }
        }

        [TestMethod]
        public void TransposedBroadcast_PreservesUInt64LowBitsAndWraps()
        {
            using var row = np.array(new[] { (1UL << 63) + 3, ulong.MaxValue, (1UL << 53) + 5, 0UL });
            using var a = np.broadcast_to(row, new Shape(65, 4));
            using var column = a.T;
            using var b = column.astype(NPTypeCode.Int64);
            b.Shape.Strides.Should().Equal(65L, 1L);
            long[] expected = { long.MinValue + 3, -1, 9007199254740997, 0 };
            b.ToArray<long>().Should().Equal(expected.SelectMany(x => Enumerable.Repeat(x, 65)));
        }

        [TestMethod]
        public void TwoBroadcastAxes_UseTheReversedSliceOffsetInEveryBlock()
        {
            using var source = np.arange(1, 13);
            using var reversed = source["::-2"];
            using var view = reversed.reshape(1, 2, 1, 3);
            using var a = np.broadcast_to(view, new Shape(9, 2, 8, 3));
            using var b = a.astype(NPTypeCode.Int16);
            b.Shape.Strides.Should().Equal(8L, 216L, 1L, 72L);
            short[][] rows = { new short[] { 12, 10, 8 }, new short[] { 6, 4, 2 } };
            b.ToArray<short>().Should().Equal(from i in Enumerable.Range(0, 9)
                                             from row in rows
                                             from j in Enumerable.Range(0, 8)
                                             from x in row select x);
        }

        [TestMethod]
        public void Float64ToInt64_ChecksCastingRuleThenTruncatesOrWritesSentinel()
        {
            using var row = np.array(new[] { double.NaN, double.PositiveInfinity, double.NegativeInfinity,
                                             -1.999, 4.87, 9223372036854775808.0, 0.0 });
            using var a = np.broadcast_to(row, new Shape(75, 7));
            new Action(() => a.astype(NPTypeCode.Int64, casting: "safe"))
                .Should().Throw<InvalidCastException>()
                .WithMessage("Cannot cast array data from dtype('float64') to dtype('int64') according to the rule 'safe'");
            using var b = a.astype(NPTypeCode.Int64);
            long[] expected = { long.MinValue, long.MinValue, long.MinValue, -1, 4, long.MinValue, 0 };
            b.ToArray<long>().Should().Equal(Enumerable.Repeat(expected, 75).SelectMany(r => r));
        }

        [TestMethod]
        public void HalfToSingle_PreservesSignallingNaNPayloadSignedZeroAndSubnormal()
        {
            ushort[] bits = { 0xfd03, 0x7ec1, 0x8000, 0x0001 };
            using var row = np.array(bits.Select(BitConverter.UInt16BitsToHalf).ToArray());
            using var a = np.broadcast_to(row, new Shape(65, 4));
            using var b = a.astype(NPTypeCode.Single);
            uint[] expected = { 0xffa06000, 0x7fd82000, 0x80000000, 0x33800000 };
            b.ToArray<float>().Select(BitConverter.SingleToUInt32Bits).Should()
                .Equal(Enumerable.Repeat(expected, 65).SelectMany(r => r));
        }

        [TestMethod]
        public void RawBooleanBytes_NormalizeBeforeFillingHalf()
        {
            using var row = np.frombuffer(new byte[] { 0, 128, 1, 255 }, NPTypeCode.Boolean);
            using var a = np.broadcast_to(row, new Shape(64, 4));
            using var b = a.astype(NPTypeCode.Half);
            Half[] expected = { (Half)0, (Half)1, (Half)1, (Half)1 };
            b.ToArray<Half>().Should().Equal(Enumerable.Repeat(expected, 64).SelectMany(r => r));
        }

        [TestMethod]
        public void ComplexDestination_FillsBothLanesIncludingTheTail()
        {
            using var row = np.array(new[] { 0, 1, -1 });
            using var a = np.broadcast_to(row, new Shape(67, 3));
            using var b = a.astype(NPTypeCode.Complex);
            Complex[] expected = { Complex.Zero, Complex.One, -Complex.One };
            b.ToArray<Complex>().Should().Equal(Enumerable.Repeat(expected, 67).SelectMany(r => r));
        }

        [TestMethod]
        public void EmptyAndScalarBroadcasts_PreserveShapeAndValues()
        {
            using var row = np.array(new[] { 7 });
            using var empty = row[":0"];
            using var a = np.broadcast_to(empty, new Shape(65, 0));
            using var b = a.astype(NPTypeCode.Double);
            b.shape.Should().Equal(65L, 0L);
            b.typecode.Should().Be(NPTypeCode.Double);
            using var scalar = np.broadcast_to(row, new Shape(65, 3));
            using var c = scalar.astype(NPTypeCode.Double);
            c.ToArray<double>().Should().Equal(Enumerable.Repeat(7.0, 195));
        }
    }
}
