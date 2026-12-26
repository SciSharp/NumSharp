using System;
using System.Linq;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Math
{
    [TestClass]
    public class StridedFloatTierTests
    {
        [TestMethod]
        public void DenseIntegerAnglesMatchEveryCoordinatePairAndFullWidthMisses()
        {
            Check<bool>(i => (i & 1) != 0, false);
            Check<sbyte>(i => (sbyte)(i - 8), sbyte.MinValue);
            Check<byte>(i => (byte)(i % 8), byte.MaxValue);
            Check<short>(i => (short)(i - 8), short.MinValue);
            Check<ushort>(i => (ushort)(i % 8), ushort.MaxValue);
            Check<char>(i => (char)(i % 8), char.MaxValue);
            Check<int>(i => i - 8, int.MinValue);
            Check<uint>(i => (uint)(i % 8), uint.MaxValue);
            Check<long>(i => i - 8, 1L << 32);
            Check<ulong>(i => (ulong)(i % 8), ulong.MaxValue);

            static void Check<T>(Func<int, T> value, T outside) where T : unmanaged
            {
                foreach (int length in new[] { 511, 512, 513, 8193 })
                {
                    var a = new T[length + 1];
                    var b = new T[length + 1];
                    for (int i = 0; i < length; i++)
                    {
                        a[i + 1] = value(i / 16 % 16);
                        b[i + 1] = value(i % 16);
                    }
                    Compare(a, b);
                    a[^1] = outside;
                    Compare(a, b);
                    Compare(b, a);
                    b[length / 2] = outside;
                    Compare(a, b);
                    Compare(b, a);
                    b[1] = outside;
                    Compare(a, b);
                }
            }

            static void Compare<T>(T[] a, T[] b) where T : unmanaged
            {
                // Offset dense views reach the end of both parents. The opposite
                // layout uses the ordinary mixed kernel with a signed inner stride.
                using var yOwner = np.array(a);
                using var xOwner = np.array(b);
                using var y = yOwner["1:"];
                using var x = xOwner["1:"];
                using var backwards = np.array(b.Skip(1).Reverse().ToArray());
                using var referenceX = backwards["::-1"];
                using var expected = np.arctan2(y, referenceX);
                using var actual = np.arctan2(y, x);
                Assert.AreEqual(expected.typecode, actual.typecode);
                Assert.IsTrue(expected.tobytes().AsSpan().SequenceEqual(actual.tobytes()), typeof(T).Name);
            }
        }

        [TestMethod]
        public void IntegerAnglesHonorExplicitWideningAndDoNotTruncateLargeInputs()
        {
            using var y = np.array(Enumerable.Repeat((short)1, 1025).ToArray());
            using var x = np.array(Enumerable.Repeat((short)(-1), 1025).ToArray());
            using var widened = np.arctan2(y, x, dtype: np.float64);
            Assert.AreEqual(NPTypeCode.Double, widened.typecode);
            // np.arctan2(np.int16(1), np.int16(-1), dtype='float64').
            CollectionAssert.AreEqual(Enumerable.Repeat(2.356194490192345, 1025).ToArray(), widened.ToArray<double>());
        }

        // NumPy 2.5.4 arctan2 loop resolution, with Char following uint16.
        [TestMethod]
        public void SignedStepsPreserveLoopDtypeAndReachTheEndOfTheBuffer()
        {
            foreach (var type in new[] { NPTypeCode.Boolean, NPTypeCode.SByte, NPTypeCode.Byte,
                NPTypeCode.Int16, NPTypeCode.UInt16, NPTypeCode.Char, NPTypeCode.Int32, NPTypeCode.UInt32,
                NPTypeCode.Int64, NPTypeCode.UInt64, NPTypeCode.Half, NPTypeCode.Single,
                NPTypeCode.Double, NPTypeCode.Decimal })
            {
                var expectedType = type switch
                {
                    NPTypeCode.Boolean or NPTypeCode.SByte or NPTypeCode.Byte or NPTypeCode.Half => NPTypeCode.Half,
                    NPTypeCode.Int16 or NPTypeCode.UInt16 or NPTypeCode.Char or NPTypeCode.Single => NPTypeCode.Single,
                    NPTypeCode.Decimal => NPTypeCode.Decimal,
                    _ => NPTypeCode.Double
                };
                using var seed = np.array(Enumerable.Range(0, 7 * 3 * 515).Select(i => (i * 13 % 31) + 1).ToArray());
                using var owner = seed.astype(type);
                using var parent = owner.reshape(7, 3, 515);
                using var y = parent["::-1,:,2::2"];
                using var x = parent[":,::-1,514:1:-2"];
                using var row = x["0:1,:,:"];
                using var column = y[":,:,:1"];
                using var scalar = x["0:1,0:1,0:1"];
                using var denseY = y.copy();
                using var denseX = x.copy();
                using var denseRow = row.copy();
                byte[] original = owner.tobytes();

                Check(y, x, denseY, denseX);
                Check(y, denseX, denseY, denseX);
                Check(denseY, x, denseY, denseX);
                Check(y, row, denseY, denseRow);
                Check(column, x, column, denseX);
                Check(scalar, x, scalar, denseX);
                using var reversedFlat = owner["::-3"];
                using var forwardFlat = owner["::3"];
                using var forwardCopy = forwardFlat.copy();
                using var reverseCopy = reversedFlat.copy();
                Check(reversedFlat, forwardFlat, reverseCopy, forwardCopy);
                Assert.IsTrue(original.AsSpan().SequenceEqual(owner.tobytes()));

                void Check(NDArray a, NDArray b, NDArray denseA, NDArray denseB)
                {
                    using var result = np.arctan2(a, b);
                    using var reference = np.arctan2(denseA, denseB);
                    Assert.AreEqual(expectedType, result.typecode, type.ToString());
                    CollectionAssert.AreEqual(reference.shape, result.shape);
                    Assert.IsTrue(reference.tobytes().AsSpan().SequenceEqual(result.tobytes()), type.ToString());
                    Assert.IsTrue(result.flags.owndata && result.flags.writeable);
                }
            }
        }

        [TestMethod]
        public void Atan2SignedZerosQuadrantsAndInfinity()
        {
            using var y0 = np.array(new[] { 9f, 0f, 9f, -0f, 9f, 0f, 9f, -0f, 9f, 1f, 9f, -1f, 9f, float.PositiveInfinity, 9f, float.NaN });
            using var y = y0["1::2"];
            using var x = np.array(new[] { 1f, 1f, -1f, -1f, 0f, 0f, float.NegativeInfinity, 0f });
            using var result = np.arctan2(y, x);
            var values = result.ToArray<float>();
            // np.arctan2(y, x).view('uint32') for finite outputs. Apple's atan2f
            // rounds pi one bit lower. Check its exact scalar results for these quadrants.
            uint[] expected = OperatingSystem.IsMacOS()
                ? new[] { 0u, 0x80000000u, Bits(0f, -1f), Bits(-0f, -1f), Bits(1f, 0f), Bits(-1f, 0f), Bits(float.PositiveInfinity, float.NegativeInfinity) }
                : new uint[] { 0, 0x80000000, 0x40490fdb, 0xc0490fdb, 0x3fc90fdb, 0xbfc90fdb, 0x4016cbe4 };
            CollectionAssert.AreEqual(expected, values.Take(7).Select(BitConverter.SingleToUInt32Bits).ToArray());
            Assert.IsTrue(float.IsNaN(values[7]));

            static uint Bits(float y, float x) => BitConverter.SingleToUInt32Bits(MathF.Atan2(y, x));
        }

        [TestMethod]
        public void SharedBinaryLoopsRespectMixedDtypesAndOpposingStrides()
        {
            using var seed = np.arange(-257, 258);
            using var y = seed["::2"];
            using var second = np.array(Enumerable.Range(0, 515).Select(i => (i - 257) / 100.0).ToArray());
            using var x = second["::-2"];
            using var a = y.copy();
            using var b = x.copy();
            foreach (var fn in new Func<NDArray, NDArray, NDArray>[]
            {
                (l, r) => np.arctan2(l, r), (l, r) => np.logaddexp(l, r),
                (l, r) => np.logaddexp2(l, r), (l, r) => np.hypot(l, r),
                (l, r) => np.heaviside(l, r), (l, r) => np.copysign(l, r),
                (l, r) => np.nextafter(l, r)
            })
            {
                using var actual = fn(y, x);
                using var expected = fn(a, b);
                Assert.AreEqual(NPTypeCode.Double, actual.typecode);
                Assert.IsTrue(expected.tobytes().AsSpan().SequenceEqual(actual.tobytes()));
            }
        }
    }
}
