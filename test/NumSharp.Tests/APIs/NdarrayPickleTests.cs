using System;
using System.IO;

namespace NumSharp.Tests.APIs
{
    [TestClass]
    public class NdarrayPickleTests
    {
        [TestMethod]
        public void SetStateValidatesBeforeReplacingStorageAndKeepsExistingViewsAlive()
        {
            using NDArray array = np.array(new short[] { 1, 2, 3 });
            using np.MemoryView old = array.data;
            NDArrayPickleState invalid = new(1, [2], DType.Int16, false, new byte[3]);
            Assert.AreEqual("buffer size does not match array size",
                Assert.ThrowsException<ValueError>(() => array.__setstate__(invalid)).Message);
            CollectionAssert.AreEqual(new short[] { 1, 2, 3 }, array.ToArray<short>());

            NDArrayPickleState valid = new(1, [2], DType.From(">i2"), false, new byte[] { 0, 8, 0, 9 });
            array.__setstate__(valid);
            Assert.IsTrue(array.dtype.isnative);
            CollectionAssert.AreEqual(new short[] { 8, 9 }, array.ToArray<short>());
            Assert.AreEqual("010002000300", old.hex());
        }

        [TestMethod]
        public void ProtocolFiveKeepsThePhysicalBytesAliveAfterTheArrayIsDisposed()
        {
            using NDArray root = np.arange(24, dtype: DType.Int16);
            using NDArray shaped = root.reshape(2, 3, 4);
            using NDArray permuted = shaped.transpose(1, 0, 2);
            using NDArrayPickleReduction result = permuted.__reduce_ex__(5);
            Assert.AreEqual('K', result.Order);
            CollectionAssert.AreEqual(new int[] { 1, 0, 2 }, result.InversePermutation.ToArray());
            Assert.IsNull(result.State);

            root.Dispose();
            shaped.Dispose();
            permuted.Dispose();
            using NDArray recovered = np.frombuffer(result.Buffer, DType.Int16);
            Assert.AreEqual((short)23, recovered.GetAtIndex<short>(23));
            result.Dispose();
            Assert.AreEqual((short)23, recovered.GetAtIndex<short>(23));
        }

        [TestMethod]
        public void SetStateRestoresEmptyStridesAndRefusesAnUnsupportedStringWidth()
        {
            using NDArray array = np.arange(2, dtype: DType.Int16);
            foreach (string code in new[] { "S0", "U0" })
            {
                NDArrayPickleState invalid = new(1, [2], np.dtype(code), false, new byte[0]);
                Assert.ThrowsException<NotSupportedException>(() => array.__setstate__(invalid));
                CollectionAssert.AreEqual(new short[] { 0, 1 }, array.ToArray<short>());
            }

            array.__setstate__(new NDArrayPickleState(1, [2, 0, 3], DType.Int16, false, Array.Empty<byte>()));
            CollectionAssert.AreEqual(new long[] { 6, 6, 2 }, array.strides);
            array.__setstate__(new NDArrayPickleState(1, [2, 0, 3], DType.Int16, true, Array.Empty<byte>()));
            CollectionAssert.AreEqual(new long[] { 2, 4, 4 }, array.strides);
            Assert.IsTrue(array.flags.c_contiguous);
            Assert.IsTrue(array.flags.f_contiguous);
        }

        [TestMethod]
        [DataRow(false)]
        [DataRow(true)]
        public void DumpRetainsItsLayoutAndPayloadThroughTheFirstStreamCallback(bool stringDType)
        {
            using NDArray array = stringDType
                ? np.array(new[] { "alpha that requires an external string allocation", "β" }, dtype: np.dtypes.StringDType())
                : np.array(new short[] { 1, 2 });
            byte[] expected = array.dumps();
            using CallbackBuffer target = new(() =>
            {
                array.__setstate__(new NDArrayPickleState(1, [1], DType.Byte, false, new byte[] { 255 }));
                array.Dispose();
            });
            array.dump(target);
            CollectionAssert.AreEqual(expected, target.ToArray());
        }

        [TestMethod]
        public void DumpBoundsWritesToAStreamUsingTheDefaultSpanAdapter()
        {
            using NDArray source = np.zeros(1_048_576, DType.Byte);
            using LegacyWriteStream output = new();
            source.dump(output);
            Assert.IsTrue(output.Written > source.size);
            Assert.IsTrue(output.Largest <= 4096, $"Write size was {output.Largest}.");
        }

        private sealed class CallbackBuffer(Action callback) : MemoryStream
        {
            private Action _callback = callback;

            public override void Write(ReadOnlySpan<byte> buffer)
            {
                Action pending = _callback;
                _callback = null;
                pending?.Invoke();
                base.Write(buffer);
            }
        }

        private sealed class LegacyWriteStream : Stream
        {
            internal long Written { get; private set; }
            internal int Largest { get; private set; }

            public override bool CanRead => false;
            public override bool CanSeek => false;
            public override bool CanWrite => true;
            public override long Length => Written;
            public override long Position { get => Written; set => throw new NotSupportedException(); }
            public override void Flush() { }
            public override int Read(byte[] buffer, int offset, int count) => throw new NotSupportedException();
            public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();
            public override void SetLength(long value) => throw new NotSupportedException();

            public override void Write(byte[] buffer, int offset, int count)
            {
                Largest = System.Math.Max(Largest, count);
                Written += count;
            }
        }
    }
}
