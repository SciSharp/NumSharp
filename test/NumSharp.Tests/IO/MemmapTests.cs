using System;
using System.IO;

namespace NumSharp.Tests.IO
{
    [TestClass]
    public class MemmapTests
    {
        private DirectoryInfo _directory;

        [TestInitialize]
        public void CreateDirectory() => _directory = Directory.CreateTempSubdirectory("numsharp-memmap-");

        [TestCleanup]
        public void Cleanup() => MappedFileCleanup.DeleteDirectory(_directory.FullName);

        [TestMethod]
        public void RawMap_InfersShapeAndRetainsWritesThroughAnUnalignedSlice()
        {
            string path = Path.Combine(_directory.FullName, "weights.bin");
            using (BinaryWriter writer = new BinaryWriter(File.Create(path)))
            {
                writer.Write((byte)7);
                writer.Write(123);
                writer.Write(456);
            }

            NDMemmap slice;
            using (NDMemmap mapped = np.memmap(path, "i4", "readwrite", offset: 1))
            {
                Assert.AreEqual(path, mapped.filename);
                Assert.AreEqual("r+", mapped.mode);
                Assert.AreEqual(1L, mapped.offset);
                Assert.IsFalse(mapped.flags.aligned);
                Assert.IsFalse(mapped.flags.owndata);
                CollectionAssert.AreEqual(new long[] { 2 }, mapped.shape);
                slice = (NDMemmap)mapped["1:"];
            }

            using (slice)
            {
                Assert.AreEqual(456, slice.GetInt32(0));
                Assert.IsFalse(slice.flags.aligned);
                Assert.ThrowsException<ValueError>(() => slice.setflags(align: true));
                slice[0] = 999;
                slice.flush();
            }

            using BinaryReader reader = new BinaryReader(File.OpenRead(path));
            Assert.AreEqual((byte)7, reader.ReadByte());
            Assert.AreEqual(123, reader.ReadInt32());
            Assert.AreEqual(999, reader.ReadInt32());
        }

        [TestMethod]
        public void OpenMemmap_CreatesRecordsWithTemporalFields()
        {
            string path = Path.Combine(_directory.FullName, "records.npy");
            DType days = np.dtype("M8[D]");
            DType record = np.dtype(new DTypeField[] { new("id", "i4"), new("date", days) }, align: true);
            using (NDMemmap mapped = np.lib.format.open_memmap(path, "w+", record, new Shape(2)))
            {
                Assert.AreSame(record, mapped.dtype);
                using NDArray ids = mapped["id"];
                using NDArray dates = mapped["date"];
                ids.SetAtIndex(7, 1);
                dates.SetAtIndex(new DateTime64Value(5), 0);
                dates.SetAtIndex(DateTime64Value.NaT, 1);
                mapped.flush();
            }

            using NDMemmap loaded = (NDMemmap)np.load(path, mmap_mode: "r");
            using NDArray loadedIds = loaded["id"];
            using NDArray loadedDates = loaded["date"];
            Assert.AreEqual(days, loadedDates.dtype);
            Assert.AreEqual(5L, loadedDates.GetAtIndex<DateTime64Value>(0).Ticks);
            Assert.IsTrue(loadedDates.GetAtIndex<DateTime64Value>(1).IsNaT);
            Assert.AreEqual(7, loadedIds.GetInt32(1));
        }

        [TestMethod]
        public void RawMap_CanUseOutOfOrderFieldsWithoutSerializingAnNpyHeader()
        {
            string path = Path.Combine(_directory.FullName, "out-of-order.bin");
            DType record = np.dtype(new DTypeField[] { new("second", "i4", 4), new("first", "i4", 0) });
            using (NDMemmap mapped = np.memmap(path, record, "w+", shape: new Shape(1)))
            {
                Assert.AreSame(record, mapped.dtype);
                using NDArray first = mapped["first"];
                using NDArray second = mapped["second"];
                first.SetAtIndex(7, 0);
                second.SetAtIndex(9, 0);
                mapped.flush();
            }
            CollectionAssert.AreEqual(Convert.FromHexString("0700000009000000"), File.ReadAllBytes(path));
        }

        [TestMethod]
        public void ZeroWidthVoidUsesTheExplicitElementCount()
        {
            string rawPath = Path.Combine(_directory.FullName, "zero.bin");
            using (NDMemmap raw = np.memmap(rawPath, "V0", "w+", shape: new Shape(3)))
            {
                Assert.AreEqual(3L, raw.size);
                Assert.AreEqual(0L, raw.nbytes);
            }
            Assert.ThrowsExactly<ZeroDivisionError>(() => np.memmap(rawPath, "V0", "r"));

            string npyPath = Path.Combine(_directory.FullName, "zero.npy");
            using (NDMemmap npy = np.lib.format.open_memmap(npyPath, "w+", "V0", new Shape(3)))
                Assert.AreEqual(3L, npy.size);
            using NDMemmap loaded = (NDMemmap)np.load(npyPath, mmap_mode: "r");
            Assert.AreEqual(np.dtype("V0"), loaded.dtype);
            Assert.AreEqual(3L, loaded.size);
            Assert.AreEqual(0L, loaded.nbytes);
        }

        [TestMethod]
        public void RawMap_CopyOnWriteFlushKeepsTheFileUnchanged()
        {
            string path = Path.Combine(_directory.FullName, "copy.bin");
            File.WriteAllBytes(path, new byte[] { 1, 2, 3 });
            using (NDMemmap mapped = np.memmap(path, mode: "copyonwrite"))
            {
                Assert.AreEqual("c", mapped.mode);
                mapped[1] = 7;
                mapped.flush();
                Assert.AreEqual((byte)7, mapped.GetAtIndex<byte>(1));
            }
            CollectionAssert.AreEqual(new byte[] { 1, 2, 3 }, File.ReadAllBytes(path));
        }

        [TestMethod]
        public void RawMap_CreateAndEmptyModesFollowNumPy()
        {
            string path = Path.Combine(_directory.FullName, "empty.bin");
            Assert.ThrowsException<ValueError>(() => np.memmap(path, mode: "w+"));
            Assert.IsFalse(File.Exists(path));

            using (NDMemmap mapped = np.memmap(path, mode: "write", shape: new Shape(0, 2), order: 'F'))
            {
                Assert.AreEqual("w+", mapped.mode);
                Assert.AreEqual(0L, mapped.size);
                CollectionAssert.AreEqual(new long[] { 1, 1 }, mapped.strides);
                mapped.flush();
            }
            Assert.AreEqual(1L, new FileInfo(path).Length);

            using NDMemmap readOnly = np.memmap(path, mode: "readonly", offset: 1);
            Assert.IsFalse(readOnly.flags.writeable);
            Assert.AreEqual(0L, readOnly.size);
        }

        [TestMethod]
        public void OpenMemmap_CreatesFortranVersionTwoAndLoadsThroughTheUsualEntryPoint()
        {
            string path = Path.Combine(_directory.FullName, "array.npy");
            using (NDMemmap mapped = np.lib.format.open_memmap(path, "w+", "i2", new Shape(2, 3),
                       fortran_order: true, version: (2, 0)))
            {
                Assert.AreEqual("r+", mapped.mode);
                Assert.AreEqual(128L, mapped.offset);
                Assert.IsTrue(mapped.flags.f_contiguous);
                CollectionAssert.AreEqual(new long[] { 2, 4 }, mapped.strides);
                mapped[1, 2] = 99;
                mapped.flush();
            }

            using (FileStream file = File.OpenRead(path))
                Assert.AreEqual((2, 0), np.lib.format.read_magic(file));
            using NDMemmap loaded = (NDMemmap)np.load(path, mmap_mode: "r");
            Assert.IsFalse(loaded.flags.writeable);
            Assert.AreEqual((short)99, loaded.GetValue<short>(1, 2));
            Assert.AreEqual((short)0, loaded.GetValue<short>(0, 2));
        }

        [TestMethod]
        [DataRow("i4")]
        [DataRow("U3")]
        public void NonNativeDtype_IsRefusedBeforeOpeningTheFile(string spelling)
        {
            string path = Path.Combine(_directory.FullName, "existing.bin");
            byte[] bytes = { 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 };
            File.WriteAllBytes(path, bytes);
            DType dtype = np.dtype(spelling).newbyteorder("swap");

            Assert.ThrowsException<NotSupportedException>(() =>
            {
                using NDMemmap mapped = np.memmap(path, dtype, mode: "r");
            });
            Assert.ThrowsException<NotSupportedException>(() =>
            {
                using NDMemmap mapped = np.memmap(path, dtype, mode: "w+", shape: new Shape(1));
            });
            Assert.ThrowsException<NotSupportedException>(() =>
            {
                using NDMemmap mapped = np.lib.format.open_memmap(path, "w+", dtype, new Shape(1));
            });
            CollectionAssert.AreEqual(bytes, File.ReadAllBytes(path));
        }

        [TestMethod]
        public void OpenMemmap_RefusesClrCharWithoutTruncatingTheFile()
        {
            string path = Path.Combine(_directory.FullName, "existing.npy");
            byte[] bytes = { 1, 2, 3, 4 };
            File.WriteAllBytes(path, bytes);

            Assert.ThrowsException<NotSupportedException>(() =>
            {
                using NDMemmap mapped = np.lib.format.open_memmap(path, "w+", np.dtype(typeof(char)), new Shape(1));
            });
            CollectionAssert.AreEqual(bytes, File.ReadAllBytes(path));
        }

        [TestMethod]
        public void OpenMemmap_CreateKeepsTheRequestedLaneSharingDtype()
        {
            string path = Path.Combine(_directory.FullName, "longdouble.npy");
            DType dtype = np.dtype("g");
            using NDMemmap mapped = np.lib.format.open_memmap(path, "w+", dtype, new Shape(1));

            Assert.AreEqual(dtype.@char, mapped.dtype.@char);
        }

        [TestMethod]
        public void Memmap_SharingOperationsKeepTheMapAndCoercionsSelectTheArrayType()
        {
            string path = Path.Combine(_directory.FullName, "views.bin");
            using NDMemmap mapped = np.memmap(path, "i4", "w+", shape: new Shape(2, 3), order: 'F');
            using NDMemmap transpose = (NDMemmap)mapped.T;
            using NDMemmap reshape = (NDMemmap)mapped.reshape(6, order: 'F');
            using NDMemmap ravel = (NDMemmap)np.ravel(mapped, order: 'F');
            using NDMemmap view = (NDMemmap)mapped.view();
            using NDMemmap detached = (NDMemmap)mapped.reshape(6);
            using NDArray detachedSlice = detached[":1"];
            using NDArray fancy = mapped[new[] { 1, 0 }];
            using NDArray empty = mapped[":0"];
            using NDArray plain = np.asarray(mapped);
            using NDArray plainView = mapped.view(typeof(NDArray));
            using NDMemmap copy = (NDMemmap)np.asanyarray(mapped, copy: true);

            transpose[2, 1] = 6;
            Assert.AreEqual(6, reshape.GetInt32(5));
            Assert.AreEqual(6, ravel.GetInt32(5));
            Assert.AreEqual(6, view.GetInt32(1, 2));
            Assert.AreEqual(path, ravel.filename);
            Assert.IsNull(detached.filename);
            Assert.IsNull(detached.offset);
            Assert.IsFalse(detachedSlice is NDMemmap);
            Assert.IsFalse(fancy is NDMemmap);
            Assert.IsFalse(np.shares_memory(mapped, fancy));
            Assert.AreEqual(typeof(NDArray), empty.GetType());
            Assert.AreEqual(typeof(NDArray), plain.GetType());
            Assert.AreEqual(typeof(NDArray), plainView.GetType());
            Assert.IsTrue(np.shares_memory(mapped, plain));
            Assert.AreSame(mapped, np.asanyarray(mapped));
            Assert.IsNull(copy.filename);
            Assert.AreEqual(0, copy.GetValue<int>(1, 2));
            ravel.flush();
        }

        [TestMethod]
        public void DisposedMap_RejectsNewViewsWhileAnExistingViewRemainsUsable()
        {
            string path = Path.Combine(_directory.FullName, "disposed.bin");
            using NDMemmap mapped = np.memmap(path, "i4", "w+", shape: new Shape(2, 3), order: 'F');
            mapped[0, 0] = 17;
            using NDMemmap live = (NDMemmap)mapped.view();
            mapped.Dispose();

            Assert.ThrowsException<ObjectDisposedException>(() =>
            {
                using NDArray view = mapped.view();
            });
            Assert.ThrowsException<ObjectDisposedException>(() =>
            {
                using NDArray view = np.asarray(mapped);
            });
            Assert.ThrowsException<ObjectDisposedException>(() =>
            {
                using NDArray view = np.asanyarray(mapped);
            });
            Assert.ThrowsException<ObjectDisposedException>(() =>
            {
                using NDArray view = mapped.reshape(6);
            });
            Assert.ThrowsException<ObjectDisposedException>(() =>
            {
                using NDArray view = np.ravel(mapped);
            });
            Assert.AreEqual(17, live.GetValue<int>(0, 0));
        }

        [TestMethod]
        public void RawMap_PlainViewOfReadOnlyZeroDimensionalMapRemainsAnArray()
        {
            string path = Path.Combine(_directory.FullName, "scalar.bin");
            File.WriteAllBytes(path, new byte[] { 19 });
            using NDMemmap mapped = np.memmap(path, mode: "r", shape: Shape.Scalar);
            using NDArray view = mapped.view(typeof(NDArray));

            Assert.IsFalse(np.isscalar(view));
            Assert.IsFalse(view.flags.writeable);
            Assert.IsTrue(np.shares_memory(mapped, view));
            Assert.AreEqual((byte)19, view.GetAtIndex<byte>(0));
        }
    }
}
