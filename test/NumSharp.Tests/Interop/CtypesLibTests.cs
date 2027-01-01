using System;
using System.IO;
using System.Runtime.InteropServices;
using NumSharp.Interop;

namespace NumSharp.Tests.Interop
{
    [TestClass]
    public sealed class CtypesLibTests
    {
        [TestMethod]
        public void LoadsFromTheRequestedDirectoryWithAnExplicitOrPlatformSuffix()
        {
            string directory = RuntimeEnvironment.GetRuntimeDirectory();
            string name = OperatingSystem.IsWindows() ? "coreclr" : "libcoreclr";
            string extension = OperatingSystem.IsWindows() ? ".dll" : OperatingSystem.IsMacOS() ? ".dylib" : ".so";
            using CtypesLibrary implicitExtension = np.ctypeslib.load_library(name, directory);
            using CtypesLibrary explicitExtension = np.ctypeslib.load_library(name + extension, Path.Combine(directory, "loader.cs"));
            Assert.AreNotEqual(0, implicitExtension.GetExport("coreclr_initialize"));
            Assert.AreEqual(implicitExtension.GetExport("coreclr_initialize"), explicitExtension.GetExport("coreclr_initialize"));
            explicitExtension.Dispose();
            Assert.ThrowsExactly<ObjectDisposedException>(() => explicitExtension.GetExport("coreclr_initialize"));
            Assert.AreEqual("no file with expected extension",
                Assert.ThrowsExactly<OSError>(() => np.ctypeslib.load_library("numsharp_no_such_test_library", directory)).Message);
        }

        [TestMethod]
        public void ManagedBuffersKeepTheirDeclaredShapeAndShareWrites()
        {
            short[] vector = [2, 4, 6, 8];
            using NDArray view = np.ctypeslib.as_array(vector, shape: new Shape(2, 2));
            CollectionAssert.AreEqual(new long[] { 4 }, view.shape);
            Assert.IsFalse(view.flags.owndata);
            view.SetAtIndex((short)33, 3);
            Assert.AreEqual((short)33, vector[3]);
            short[,] matrix = new short[,] { { 2, 4 }, { 6, 8 } };
            using NDArray rectangular = np.ctypeslib.as_array(matrix, shape: new Shape(1));
            CollectionAssert.AreEqual(new long[] { 2, 2 }, rectangular.shape);
            matrix[0, 1] = 44;
            Assert.AreEqual((short)44, rectangular.GetAtIndex<short>(1));
            rectangular.SetAtIndex((short)77, 3);
            Assert.AreEqual((short)77, matrix[1, 1]);
        }

        [TestMethod]
        public unsafe void RawPointerUsesTheSuppliedShapeAndRejectsNullOrMissingShape()
        {
            short* address = stackalloc short[] { 2, 4, 6, 8 };
            using NDArray view = np.ctypeslib.as_array(address, shape: new Shape(2, 2));
            CollectionAssert.AreEqual(new long[] { 2, 2 }, view.shape);
            CollectionAssert.AreEqual(new short[] { 2, 4, 6, 8 }, view.ToArray<short>());
            view.SetAtIndex((short)86, 3);
            Assert.AreEqual((short)86, address[3]);
            Assert.AreEqual("as_array() requires a shape argument when called on a pointer",
                Assert.ThrowsExactly<TypeError>(() => np.ctypeslib.as_array((nint)address, np.int16)).Message);
            Assert.AreEqual("NULL pointer access",
                Assert.ThrowsExactly<ValueError>(() => np.ctypeslib.as_array((short*)null, shape: new Shape(0))).Message);
        }

        [TestMethod]
        public void LeasedArraysKeepTheForeignBufferAliveAndCheckItsRemainingExtent()
        {
            using NDArray source = np.array(new short[] { 1, 2, 3, 4 });
            using NDArray end = source["2:"];
            using NDArrayCtypes native = np.ctypeslib.as_ctypes(end);
            Assert.AreSame(np.int16, native.dtype);
            using NDArrayPointer<short> pointer = native.data_as<short>();
            Assert.ThrowsExactly<ValueError>(() => np.ctypeslib.as_array(pointer, shape: new Shape(3)));
            using NDArray view = np.ctypeslib.as_array(pointer, shape: new Shape(1, 2));
            source.Dispose();
            end.Dispose();
            native.Dispose();
            pointer.Dispose();
            CollectionAssert.AreEqual(new short[] { 3, 4 }, view.ToArray<short>());
            view.SetAtIndex((short)90, 1);
            Assert.AreEqual((short)90, view.GetAtIndex<short>(1));
        }

        [TestMethod]
        public void AsCtypesValidatesTheLayoutAndLeasedImportRetainsReadOnly()
        {
            using NDArray source = np.arange(5, dtype: np.int16);
            using NDArray everyOther = source["::2"];
            everyOther.flags.writeable = false;
            Assert.AreEqual("strided arrays not supported",
                Assert.ThrowsExactly<TypeError>(() => np.ctypeslib.as_ctypes(everyOther)).Message);
            source.flags.writeable = false;
            Assert.AreEqual("readonly arrays unsupported",
                Assert.ThrowsExactly<TypeError>(() => np.ctypeslib.as_ctypes(source)).Message);
            using NDArrayCtypes native = source.ctypes;
            using NDArrayPointer<short> pointer = native.data_as<short>();
            using NDArray view = np.ctypeslib.as_array(pointer, shape: new Shape(5));
            Assert.IsFalse(view.flags.writeable);
            Assert.ThrowsExactly<ValueError>(() => view.setflags(write: true));
            using NDArray complex = np.zeros(1, DType.Complex64);
            Assert.AreEqual("Converting dtype('complex64') to a ctypes type",
                Assert.ThrowsExactly<NotImplementedError>(() => np.ctypeslib.as_ctypes(complex)).Message);
        }

        [TestMethod]
        public void ManagedLeasesCannotReinterpretReferenceBackedStringCells()
        {
            using NDArray source = np.array(new[] { "a long string owned by the descriptor's allocator" }, np.dtypes.StringDType());
            using NDArrayCtypes native = source.ctypes;
            using NDArrayPointer<byte> pointer = native.data_as<byte>();
            Assert.ThrowsExactly<NotSupportedException>(() => np.ctypeslib.as_array(pointer, shape: new Shape(source.itemsize)));
            Assert.AreEqual("a long string owned by the descriptor's allocator", source.GetAtIndex(0));
        }
    }
}
