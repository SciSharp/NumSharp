using System;
using System.Collections.Generic;
using System.Numerics;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.UnitTest
{
    [TestClass]
    public class NumericProtocolTests
    {
        [TestMethod]
        public void IndexReadsUnalignedBigEndianUInt64WithoutNarrowing()
        {
            byte[] bytes = [0, 0xfe, 0xed, 0xdc, 0xcb, 0xba, 0xa9, 0x98, 0x87];
            using NDArray buffer = np.frombuffer(bytes, np.dtype(">u8"), count: 1, offset: 1);
            using NDArray zeroDimensional = buffer.reshape(Array.Empty<int>());
            Assert.AreEqual(new BigInteger(0xfeed_dccb_baa9_9887UL), zeroDimensional.__index__());
        }

        [TestMethod]
        public void DivmodReportsTheCompleteStatusOncePerCategory()
        {
            List<(string Kind, int Flags)> events = new();
            using IDisposable errors = np.errstate((kind, flags) => events.Add((kind, flags)), all: "call");
            using NDArray receiver = np.float32(1);
            (NDArray quotient, NDArray remainder) = receiver.__divmod__(0).Value;
            using (quotient)
            using (remainder)
            {
                Assert.AreEqual(float.PositiveInfinity, quotient.GetAtIndex<float>(0));
                Assert.IsTrue(float.IsNaN(remainder.GetAtIndex<float>(0)));
            }
            CollectionAssert.AreEqual(new[] { ("divide by zero", 9), ("invalid value", 9) }, events);
        }

        [TestMethod]
        public void ScalarPowerReturnsOwnCTypeAndDefersToWiderScalar()
        {
            using NDArray smaller = np.intc(2);
            using NDArray wider = np.longlong(2);
            using NDArray result = smaller.__pow__(2);
            Assert.AreEqual(smaller.dtype.num, result.dtype.num);
            Assert.IsNull(smaller.__pow__(wider));

            using NDArray sameWidth = DTypeRegistry.CLongIs32Bit ? np.@long(2) : np.int32(2);
            using NDArray reflected = smaller.__rpow__(sameWidth);
            Assert.AreEqual(smaller.dtype.num, reflected.dtype.num);
        }

        [TestMethod]
        public void ProtocolsRefuseDisposedScalarStorage()
        {
            NDArray disposed = np.float32(2);
            disposed.Dispose();
            using NDArray scalar = np.float32(1);
            Assert.ThrowsExactly<ObjectDisposedException>(() => disposed.__pow__(2));
            Assert.ThrowsExactly<ObjectDisposedException>(() => scalar.__pow__(disposed));
            Assert.ThrowsExactly<ObjectDisposedException>(() => scalar.__round__(disposed));
        }

        [TestMethod]
        public void HalfChecksWeakLiteralCastBeforeComputing()
        {
            using NDArray half = np.float16(2);
            using IDisposable errors = np.errstate(all: "raise");
            Assert.AreEqual("overflow encountered in cast",
                Assert.ThrowsExactly<FloatingPointError>(() => half.__pow__(100_000)).Message);
            Assert.AreEqual("overflow encountered in cast",
                Assert.ThrowsExactly<FloatingPointError>(() => half.__floordiv__(100_000)).Message);
            Assert.AreEqual("overflow encountered in cast",
                Assert.ThrowsExactly<FloatingPointError>(() => half.__divmod__(1e100)).Message);
        }

        [TestMethod]
        public void WideUnsignedLiteralChecksTheHostCLongBeforeTheInt8Range()
        {
            using NDArray scalar = np.int8(2);
            string expected = DTypeRegistry.CLongIs32Bit
                ? "Python int too large to convert to C long" : "Python integer 4294967295 out of bounds for int8";
            Assert.AreEqual(expected, Assert.ThrowsExactly<OverflowError>(() => scalar.__pow__(uint.MaxValue)).Message);
        }

        [TestMethod]
        public void ScalarRoundChecksTheSignedCastWithoutChangingNarrowWrap()
        {
            using NDArray i32 = np.int32(int.MaxValue);
            using NDArray i64 = np.int64(long.MaxValue);
            using NDArray u32 = np.uint32(uint.MaxValue);
            using IDisposable errors = np.errstate(invalid: "raise");
            Assert.AreEqual("invalid value encountered in cast",
                Assert.ThrowsExactly<FloatingPointError>(() => i32.__round__(-1)).Message);
            Assert.AreEqual("invalid value encountered in cast",
                Assert.ThrowsExactly<FloatingPointError>(() => i64.__round__(-1)).Message);
            using NDArray rounded = (NDArray)u32.__round__(-1);
            Assert.AreEqual(4u, rounded.GetAtIndex<uint>(0));
        }

        [TestMethod]
        public void WindowsScalarPowerPreservesUnderflowBeforeTheUcrtCutoff()
        {
            if (!OperatingSystem.IsWindows())
                return;
            using NDArray scalar = np.float64(0.5);
            using IDisposable errors = np.errstate(all: "raise");
            Assert.AreEqual("underflow encountered in scalar power",
                Assert.ThrowsExactly<FloatingPointError>(() => scalar.__pow__(1075)).Message);
            using NDArray result = scalar.__pow__(1500);
            Assert.AreEqual(0d, result.GetAtIndex<double>(0));
        }

        [TestMethod]
        public void ComplexUnaryPowerLeavesOverlappingOutputIntactOnError()
        {
            Complex64 maximum = new(float.MaxValue, float.MaxValue);
            Complex64 other = new(2, 1);
            using NDArray array = np.array(new[] { maximum, other });
            using NDArray reverse = array["::-1"];
            using IDisposable errors = np.errstate(all: "raise");
            Assert.AreEqual("overflow encountered in square",
                Assert.ThrowsExactly<FloatingPointError>(() => np.square(array, @out: reverse)).Message);
            Assert.AreEqual(maximum, array.GetAtIndex<Complex64>(0));
            Assert.AreEqual(other, array.GetAtIndex<Complex64>(1));
            using NDArray signalingNaN = np.array(new[] { new Complex64(BitConverter.UInt32BitsToSingle(0x7f80_0001), 0) });
            Assert.AreEqual("invalid value encountered in sqrt",
                Assert.ThrowsExactly<FloatingPointError>(() => signalingNaN.__pow__(0.5)).Message);
            using NDArray quietNaN = np.array(new[] { new Complex64(float.NaN, float.PositiveInfinity) });
            using NDArray squareRoot = quietNaN.__pow__(0.5);
            Assert.AreEqual(new Complex64(float.PositiveInfinity, float.PositiveInfinity), squareRoot.GetAtIndex<Complex64>(0));

            if (OperatingSystem.IsWindows())
                Assert.AreEqual("invalid value encountered in reciprocal",
                    Assert.ThrowsExactly<FloatingPointError>(() => quietNaN.__pow__(-1)).Message);

            using NDArray scalar = NDArray.Scalar(new Complex64(1, 2));
            Assert.AreEqual("overflow encountered in cast",
                Assert.ThrowsExactly<FloatingPointError>(() => scalar.__pow__(new Complex(1e100, 1))).Message);
        }
    }
}
