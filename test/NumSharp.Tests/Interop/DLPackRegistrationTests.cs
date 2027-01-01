using System;
using NumSharp.Interop;

namespace NumSharp.Tests.Interop
{
    [TestClass]
    public sealed class DLPackRegistrationTests
    {
        [TestMethod]
        public void RegistrationChecksTheKeyAndRequiresADescriptorInstance()
        {
            DType dtype = np.dtype("S2");
            Assert.ThrowsExactly<ValueError>(() => np.dtypes.register_dlpack_dtype((-1, 16), dtype));
            Assert.ThrowsExactly<ValueError>(() => np.dtypes.register_dlpack_dtype((256, 16), dtype));
            Assert.ThrowsExactly<ValueError>(() => np.dtypes.register_dlpack_dtype((255, 15), dtype));
            Assert.ThrowsExactly<ValueError>(() => np.dtypes.register_dlpack_dtype((255, 256), np.dtype("V32")));
            Assert.AreEqual("register_dlpack_dtype() argument 2 must be numpy.dtype, not str",
                Assert.ThrowsExactly<TypeError>(() => np.dtypes.register_dlpack_dtype((255, 16), "S2")).Message);
            Assert.AreEqual("register_dlpack_dtype() argument 1 must be tuple of length 2, not 1",
                Assert.ThrowsExactly<TypeError>(() => np.dtypes.register_dlpack_dtype(ValueTuple.Create(255), dtype)).Message);
            Assert.AreEqual("'float' object cannot be interpreted as an integer",
                Assert.ThrowsExactly<TypeError>(() => np.dtypes.register_dlpack_dtype((255.0, 16), dtype)).Message);
        }

        [TestMethod]
        public void FixedBytesKeepTheRegisteredDTypeAndTheLastStridedViewAlive()
        {
            DType dtype = np.dtype("S5");
            np.dtypes.register_dlpack_dtype(new[] { 255, 40 }, dtype);
            np.dtypes.register_dlpack_dtype((255, 40), dtype);
            using NDArray source = np.array(new[] { "zero", "one", "two", "three", "four" }, dtype);
            using NDArray reverse = source["::-2"];
            using NDArray imported = np.from_dlpack(reverse, copy: false);
            Assert.AreSame(dtype, imported.dtype);
            Assert.IsTrue(np.shares_memory(reverse, imported));
            Assert.IsTrue(imported.flags.writeable);
            CollectionAssert.AreEqual(new long[] { -10 }, imported.strides);
            CollectionAssert.AreEqual("four\0two\0\0zero\0"u8.ToArray(), imported.tobytes());
            using NDArray empty = source["0:0"];
            using NDArray importedEmpty = np.from_dlpack(empty, copy: false);
            Assert.AreSame(dtype, importedEmpty.dtype);
            Assert.AreEqual(0L, importedEmpty.size);
            using NDArray last = imported["-1:"];
            imported.Dispose();
            reverse.Dispose();
            source.Dispose();
            CollectionAssert.AreEqual("zero"u8.ToArray(), (byte[])last.item(0));
        }
        [TestMethod]
        public void FailedImportRegistrationStillEstablishesExportAndBuiltinsWin()
        {
            DType dtype = np.dtype("V2");
            np.dtypes.register_dlpack_dtype((247, 16), dtype);
            Assert.AreEqual("register_dlpack_dtype: this NumPy dtype is already exported with a different DLPack (code, bits).",
                Assert.ThrowsExactly<ValueError>(() => np.dtypes.register_dlpack_dtype((248, 16), dtype)).Message);
            Assert.AreEqual("register_dlpack_dtype: the same (code, bits) already maps to a dtype('V2') " +
                "which is not identical (it may be equal). The dtype->(code, bits) was, however, established.",
                Assert.ThrowsExactly<ValueError>(() => np.dtypes.register_dlpack_dtype((247, 16), dtype.Copy())).Message);

            DType bytes = np.dtype("S2");
            Assert.ThrowsExactly<ValueError>(() => np.dtypes.register_dlpack_dtype((247, 16), bytes));
            using NDArray source = np.array(new[] { "12", "34" }, bytes);
            using NDArray imported = np.from_dlpack(source);
            Assert.AreSame(dtype, imported.dtype);
            Assert.IsTrue(np.shares_memory(source, imported));

            DType other = np.dtype("S4");
            np.dtypes.register_dlpack_dtype((0, 32), other);
            np.dtypes.register_dlpack_dtype((248, 32), np.int32);
            using NDArray sourceWithBuiltInKey = np.array(new[] { "1234", "5678" }, other);
            using NDArray result = np.from_dlpack(sourceWithBuiltInKey);
            Assert.AreSame(np.int32, result.dtype);
            Assert.IsTrue(np.shares_memory(sourceWithBuiltInKey, result));
            using NDArray numbers = np.array(new[] { 1, 5 });
            using DLPackCapsule builtin = numbers.__dlpack__();
            using NDArray native = np.from_dlpack(builtin);
            Assert.AreSame(np.int32, native.dtype);
        }

        [TestMethod]
        public void RegisteredRecordViewsPreserveOffsetsAndReadOnlyAndCopyFlags()
        {
            DType dtype = np.dtype([new DTypeField("tag", np.uint8, 0), new DTypeField("value", np.int16, 3)], itemsize: 8);
            np.dtypes.register_dlpack_dtype((249, 64), dtype);
            using NDArray source = np.zeros(3, dtype);
            using NDArray field = source["value"];
            field.SetAtIndex((short)92, 2);
            using NDArray tail = source["2:"];
            tail.setflags(write: false);
            using NDArray imported = np.from_dlpack(tail, copy: false);
            using NDArray copy = np.from_dlpack(tail, copy: true);
            using NDArray view = imported["value"];
            using NDArray copyView = copy["value"];
            Assert.AreSame(dtype, imported.dtype);
            Assert.AreEqual(3, imported.dtype.fields["value"].Item2);
            Assert.IsTrue(np.shares_memory(tail, imported));
            Assert.IsFalse(imported.flags.writeable);
            Assert.IsFalse(np.shares_memory(tail, copy));
            Assert.IsTrue(copy.flags.writeable);
            Assert.AreEqual((short)92, view.GetAtIndex<short>(0));
            Assert.AreEqual((short)92, copyView.GetAtIndex<short>(0));
        }

        [TestMethod]
        public void ByteSwappedAndReferenceDescriptorsAreNotRawTensorData()
        {
            // NumSharp decodes nonnative constructor requests, so test the registered import route using a native source.
            DType swappedWide = np.dtype(BitConverter.IsLittleEndian ? ">f8" : "<f8");
            np.dtypes.register_dlpack_dtype((251, 64), swappedWide);
            DType rawWide = np.dtype("S8");
            Assert.ThrowsExactly<ValueError>(() => np.dtypes.register_dlpack_dtype((251, 64), rawWide));
            using NDArray source = np.zeros(2, rawWide);
            Assert.AreEqual("DLPack only supports native byte order.",
                Assert.ThrowsExactly<BufferError>(() => np.from_dlpack(source)).Message);

            DType reference = np.dtypes.StringDType();
            np.dtypes.register_dlpack_dtype((252, reference.itemsize * 8), reference);
            using NDArray strings = np.empty(2, reference);
            Assert.ThrowsExactly<BufferError>(() => strings.__dlpack__());

            DType zeroWidth = np.dtype("V0");
            np.dtypes.register_dlpack_dtype((253, 0), zeroWidth);
            using NDArray zero = np.empty(2, zeroWidth);
            Assert.ThrowsExactly<BufferError>(() => zero.__dlpack__());
        }

    }
}
