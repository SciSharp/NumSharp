using System;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using NumSharp.Interop;

namespace NumSharp.Tests.Fuzz
{
    public partial class FuzzCorpusTests
    {
        [TestMethod, TestCategory("FuzzMatrix")]
        public void ArrayCtypes() => RunCorpus("array_ctypes.jsonl", minimumSelected: 23);

        [TestMethod, TestCategory("FuzzMatrix")]
        public unsafe void ArrayCtypesPointerOwnsTheBufferIndependently()
        {
            using NDArray array = np.array(new[] { 19, 24, 360 });
            using NDArray reversed = array["::-1"];
            using NDArrayCtypes layout = reversed.ctypes;
            using NDArrayPointer<int> pointer = layout.data_as<int>();

            Assert.AreEqual((nint)(-sizeof(int)), layout.strides[0]);
            Assert.AreEqual(360, *pointer.pointer);
            *pointer.pointer = 128;
            Assert.AreEqual(128, array.GetAtIndex<int>(2));

            layout.Dispose();
            reversed.Dispose();
            array.Dispose();
            Assert.ThrowsExactly<ObjectDisposedException>(() => _ = layout.data);
            Assert.AreEqual(128, *pointer.pointer);
            pointer.Dispose();
            Assert.ThrowsExactly<ObjectDisposedException>(() => _ = pointer.address);
        }
    }
}
