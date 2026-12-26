using System;
using System.Linq;
using AwesomeAssertions;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using NumSharp.Backends.Kernels;

namespace NumSharp.Tests.Casting
{
    /// <summary>NumPy 2.5.4 np.frombuffer(raw, '?').astype('f2').view('u2').</summary>
    [TestClass]
    public class BooleanToHalfCastTests
    {
        private static ushort Expected(byte value) => value == 0 ? (ushort)0 : (ushort)0x3c00;

        private static void Check(NDArray input, byte[] expectedBytes, char order = 'K')
        {
            using var output = input.astype(NPTypeCode.Half, order, casting: "safe", copy: false);
            output.typecode.Should().Be(NPTypeCode.Half);
            output.shape.Should().Equal(input.shape);
            output.flags.owndata.Should().BeTrue();
            output.Shape.IsWriteable.Should().BeTrue();
            output.ToArray<Half>().Select(BitConverter.HalfToUInt16Bits).Should().Equal(expectedBytes.Select(Expected));
        }

        [TestMethod]
        public void AllStorageBytes_NormalizeInBothVectorBodyAndTail()
        {
            // An odd multiplier permutes all 256 bytes. Interspersed zeros make lane ordering observable.
            byte[] raw = Enumerable.Repeat((byte)0, 64).Concat(
                Enumerable.Range(0, 256).SelectMany(i => new byte[] { (byte)(i * 37), 0, 128 })).ToArray();
            // frombuffer shares its input. Keep the reference bytes independent of the cast.
            using var source = np.frombuffer(raw.ToArray(), NPTypeCode.Boolean);
            Check(source, raw);
            // Each possible byte is also the last scalar of a 65-element slice.
            for (int i = 0; i < 256; i++)
            {
                int start = 3 * i;
                int end = start + 65;
                using var view = source[$"{start}:{end}"];
                Check(view, raw[start..end]);
            }
            source.tobytes().Should().Equal(raw);
        }

        [TestMethod]
        public void VectorAndStagingBoundaries_ContiguousSteppedAndReversed()
        {
            foreach (int n in new[] { 0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 4095, 4096, 4097 })
            {
                byte[] raw = Enumerable.Range(0, 2 * n).Select(i => i % 5 == 1 ? (byte)0 : (byte)(i * 31)).ToArray();
                using var source = np.frombuffer(raw.ToArray(), NPTypeCode.Boolean);
                using var offset = source[$"{n}:"];
                using var stepped = source["1::2"];
                using var reversed = source["::-2"];
                Check(offset, raw[n..]);
                byte[] odds = raw.Where((_, i) => (i & 1) != 0).ToArray();
                Check(stepped, odds);
                Check(reversed, Enumerable.Reverse(odds).ToArray());
            }
        }

        [TestMethod]
        public void TransposeAndBroadcast_KeepLogicalOrder()
        {
            byte[] raw = Enumerable.Range(0, 3 * 33).Select(i => i % 7 == 0 ? (byte)0 : (byte)(i + 128)).ToArray();
            using var source = np.frombuffer(raw.ToArray(), NPTypeCode.Boolean);
            using var matrix = source.reshape(3, 33);
            using var transpose = matrix.T;
            using var row = matrix[1];
            using var broadcast = np.broadcast_to(row, new Shape(7, 33));
            byte[] columns = Enumerable.Range(0, raw.Length).Select(i => raw[i % 3 * 33 + i / 3]).ToArray();
            byte[] rows = Enumerable.Range(0, 7 * 33).Select(i => raw[33 + i % 33]).ToArray();
            foreach (char order in "KCFA")
            {
                Check(transpose, columns, order);
                Check(broadcast, rows, order);
            }
            broadcast.Shape.IsWriteable.Should().BeFalse();
        }

        [TestMethod]
        public void CopyTo_ReversedDestination_PreservesUntouchedHalfWords()
        {
            byte[] raw = Enumerable.Range(0, 67).Select(i => i % 5 == 0 ? (byte)0 : (byte)i).ToArray();
            using var source = np.frombuffer(raw.ToArray(), NPTypeCode.Boolean);
            using var backing = np.array(Enumerable.Repeat((Half)(-2), 134).ToArray());
            using var target = backing["::-2"];
            np.copyto(target, source, casting: "safe");
            backing.ToArray<Half>().Select(BitConverter.HalfToUInt16Bits).Should().Equal(
                Enumerable.Range(0, 134).Select(i => i % 2 == 0 ? (ushort)0xc000 : Expected(raw[66 - i / 2])));
        }

        [TestMethod]
        public void Dispatch_UsesDedicatedBooleanKernels()
        {
            if (!DirectILKernelGenerator.Enabled) return;
            DirectILKernelGenerator.TryGetCastKernel(NPTypeCode.Boolean, NPTypeCode.Half).Should().NotBeNull();
            DirectILKernelGenerator.TryGetStridedCastKernel(NPTypeCode.Boolean, NPTypeCode.Half).Should().NotBeNull();
            // Byte still uses its numeric value and must never be normalized as a Boolean.
            using var bytes = np.array(new byte[] { 0, 1, 2, 128, 255 });
            using var numbers = bytes.astype(NPTypeCode.Half);
            numbers.ToArray<Half>().Should().Equal((Half)0, (Half)1, (Half)2, (Half)128, (Half)255);
        }
    }
}
