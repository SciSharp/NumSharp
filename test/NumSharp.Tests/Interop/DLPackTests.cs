using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Threading;
using NumSharp.Interop;

namespace NumSharp.Tests.Interop
{
    [TestClass]
    public class DLPackTests
    {
        [TestMethod]
        public void ImportsNegativeStridesWithoutCopyingAndKeepsTheArrayAlive()
        {
            using NDArray baseArray = np.arange(7, dtype: np.int32);
            using NDArray reversed = baseArray["::-2"];
            using NDArray imported = np.from_dlpack(reversed, copy: false);
            Assert.AreEqual((1, 0), imported.__dlpack_device__());
            CollectionAssert.AreEqual(new int[] { 6, 4, 2, 0 }, imported.ToArray<int>());
            CollectionAssert.AreEqual(new long[] { -8 }, imported.strides);
            Assert.IsTrue(np.shares_memory(reversed, imported));
            Assert.IsTrue(imported.flags.writeable);
            Assert.IsFalse(imported.flags.owndata);
            imported[0] = 99;
            Assert.AreEqual(99, baseArray.item(6));
            imported.setflags(write: false);
            Assert.ThrowsExactly<ValueError>(() => imported.setflags(write: true));

            baseArray.Dispose();
            reversed.Dispose();
            CollectionAssert.AreEqual(new[] { 99, 4, 2, 0 }, imported.ToArray<int>());
        }

        [TestMethod]
        public void Complex64ExchangesNativeWidthAcrossReversedCpuViews()
        {
            using NDArray source = np.array(new[] { new Complex64(1, 2), new Complex64(3, 4) });
            using NDArray reverse = source["::-1"];
            using NDArray imported = np.from_dlpack(reverse, copy: false);
            Assert.AreSame(DType.Complex64, imported.dtype);
            Assert.IsTrue(np.shares_memory(reverse, imported));
            CollectionAssert.AreEqual(new long[] { -8 }, imported.strides);
            imported.SetAtIndex(new Complex64(5, 6), 0);
            Assert.AreEqual(new Complex64(5, 6), source.GetAtIndex<Complex64>(1));
        }

        [TestMethod]
        public void VersionedExportCarriesReadOnlyAndCopyFlags()
        {
            using NDArray scalar = np.array(2.0);
            using NDArray view = np.broadcast_to(scalar, (2, 3));
            Assert.ThrowsExactly<BufferError>(() => view.__dlpack__());
            using NDArray borrowed = np.from_dlpack(view);
            Assert.IsTrue(np.shares_memory(view, borrowed));
            Assert.IsFalse(borrowed.flags.writeable);
            Assert.ThrowsExactly<ValueError>(() => borrowed.setflags(write: true));
            using NDArray copied = np.from_dlpack(view, device: "cpu", copy: true);
            Assert.IsFalse(np.shares_memory(view, copied));
            Assert.IsTrue(copied.flags.writeable);
            CollectionAssert.AreEqual(new long[] { 24, 8 }, copied.strides);
            CollectionAssert.AreEqual(new[] { 2d, 2d, 2d, 2d, 2d, 2d }, copied.ToArray<double>());
        }

        [TestMethod]
        public void ImportsLegacyAndHandlesScalarsAndEmptyArrays()
        {
            using NDArray scalar = np.array(1);
            using DLPackCapsule legacy = scalar.__dlpack__();
            using NDArray imported = np.from_dlpack(legacy);
            Assert.IsFalse(imported.flags.writeable);
            Assert.AreEqual(0, imported.ndim);
            Assert.IsFalse(np.isscalar(imported));
            Assert.AreEqual(1, imported.item());
            Assert.ThrowsExactly<ValueError>(() => np.from_dlpack(legacy));

            using DLPackCapsule legacyCopy = scalar.__dlpack__();
            using NDArray copied = np.from_dlpack(legacyCopy, copy: true);
            Assert.IsFalse(np.isscalar(copied));
            Assert.IsTrue(copied.flags.owndata);

            using NDArray empty = np.empty(new Shape(0, 2), np.float32);
            using NDArray zero = np.from_dlpack(empty);
            CollectionAssert.AreEqual(new long[] { 0, 2 }, zero.shape);
            Assert.AreEqual(np.float32, zero.dtype);
            Assert.AreEqual(0L, zero.size);
        }

        [TestMethod]
        public void ValidatesDtypeAndDevice()
        {
            using NDArray text = np.array(new[] { "a" });
            Assert.ThrowsExactly<BufferError>(() => text.__dlpack__());
            using NDArray native = np.array(new[] { 1 });
            Assert.ThrowsExactly<ValueError>(() => native.__dlpack__(stream: 1));
            Assert.ThrowsExactly<BufferError>(() => native.__dlpack__(dl_device: (2, 0)));
            Assert.AreEqual("'NoneType' object has no attribute '__dlpack__'",
                Assert.ThrowsExactly<AttributeError>(() => np.from_dlpack(null)).Message);
            Assert.AreEqual("'int' object has no attribute '__dlpack__'",
                Assert.ThrowsExactly<AttributeError>(() => np.from_dlpack(7)).Message);
            Assert.ThrowsExactly<ValueError>(() => np.from_dlpack(null, device: "cuda"));
        }

        [TestMethod]
        public void DisposedArrayCannotBeExportedEvenWhenItsViewRetainsTheBuffer()
        {
            using NDArray array = np.arange(8);
            using NDArray view = array["::2"];
            array.Dispose();
            Assert.ThrowsExactly<ObjectDisposedException>(() => array.__dlpack__(copy: false));
            Assert.ThrowsExactly<ObjectDisposedException>(() => array.__dlpack__(copy: true));
            using NDArray imported = np.from_dlpack(view);
            Assert.AreEqual(4L, imported.size);
        }

        [TestMethod]
        public unsafe void ExportDeleterContainsExceptionsFromExternalCleanup()
        {
            nint address = (nint)NativeMemory.Alloc((nuint)sizeof(int));
            int released = 0;
            using NDArray source = np.frombuffer(address, sizeof(int), np.int32, dispose: () =>
            {
                released++;
                NativeMemory.Free((void*)address);
                throw new InvalidOperationException("Expected foreign cleanup error.");
            });
            using DLPackCapsule capsule = source.__dlpack__();

            source.Dispose();
            Assert.AreEqual(0, released);
            capsule.Dispose();
            Assert.AreEqual(1, released);
        }

        [TestMethod]
        public unsafe void NativeDeleterRunsOnceAfterTheLastViewIsReleased()
        {
            ReleaseCounter counter = new();
            using DLPackCapsule capsule = MakeExternalTensor(counter);
            using NDArray tensor = np.from_dlpack(capsule);
            using NDArray slice = tensor["1:"];
            CollectionAssert.AreEqual(new[] { 20, 30 }, slice.ToArray<int>());
            capsule.Dispose();
            tensor.Dispose();
            Assert.AreEqual(0, counter.Calls);
            Assert.AreEqual(20, slice.item(0));
            slice.Dispose();
            Assert.AreEqual(1, counter.Calls);
        }

        [TestMethod]
        public unsafe void RejectedNativeCapsuleAlsoReleasesItsTensor()
        {
            ReleaseCounter counter = new();
            using DLPackCapsule capsule = MakeExternalTensor(counter, lanes: 2);
            Assert.ThrowsExactly<BufferError>(() => np.from_dlpack(capsule));
            capsule.Dispose();
            Assert.AreEqual(1, counter.Calls);
        }

        [TestMethod]
        public unsafe void InvalidVersionAndByteBoundsAreRejectedBeforeWrapping()
        {
            ReleaseCounter counter = new();
            using DLPackCapsule hugeStride = MakeExternalTensor(counter, stride: long.MaxValue, length: 1);
            using DLPackCapsule nullExtent = MakeExternalTensor(counter, stride: -1, length: 2, artificialAddress: true);
            using DLPackCapsule unknownVersion = MakeExternalTensor(counter, major: 0);
            Assert.ThrowsExactly<BufferError>(() => np.from_dlpack(hugeStride));
            Assert.ThrowsExactly<BufferError>(() => np.from_dlpack(nullExtent));
            Assert.ThrowsExactly<BufferError>(() => np.from_dlpack(unknownVersion));
            Assert.AreEqual(3, counter.Calls);
        }

        private sealed class ReleaseCounter
        {
            internal int Calls;
        }

        private static unsafe DLPackCapsule MakeExternalTensor(ReleaseCounter counter, ushort lanes = 1,
            long? stride = null, long length = 3, bool artificialAddress = false, uint major = 1)
        {
            DLManagedTensorVersioned* managed = (DLManagedTensorVersioned*)NativeMemory.Alloc(
                (nuint)(sizeof(DLManagedTensorVersioned) + sizeof(long) * 2 + sizeof(int) * 4));
            long* shape = (long*)(managed + 1);
            long* step = shape + 1;
            *shape = length;
            *step = stride.GetValueOrDefault();
            int* data = (int*)(step + 1);
            data[0] = -1;
            data[1] = 10;
            data[2] = 20;
            data[3] = 30;
            *managed = new DLManagedTensorVersioned
            {
                Major = major,
                Context = GCHandle.ToIntPtr(GCHandle.Alloc(counter)),
                Deleter = &ReleaseExternal,
                Tensor = new DLTensor
                {
                    Data = artificialAddress ? (void*)sizeof(int) : data,
                    Device = new DLDevice { Type = 1 }, NDim = 1,
                    Shape = shape, ByteOffset = artificialAddress ? 0UL : sizeof(int),
                    Strides = stride.HasValue ? step : null,
                    DType = new DLDataType { Code = 0, Bits = 32, Lanes = lanes },
                },
            };
            return DLPackCapsule.TakeOwnership((nint)managed, versioned: true);
        }

        [UnmanagedCallersOnly(CallConvs = [typeof(CallConvCdecl)])]
        private static unsafe void ReleaseExternal(DLManagedTensorVersioned* managed)
        {
            GCHandle context = GCHandle.FromIntPtr(managed->Context);
            Interlocked.Increment(ref ((ReleaseCounter)context.Target).Calls);
            context.Free();
            NativeMemory.Free(managed);
        }
    }
}
