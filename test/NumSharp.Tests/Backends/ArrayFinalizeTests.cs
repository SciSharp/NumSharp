using System;
using System.IO;
using NumSharp.Backends;

namespace NumSharp.Tests.Backends
{
    [TestClass]
    public sealed class ArrayFinalizeTests
    {
        [TestMethod]
        public void FinalizePreservesTheMaskedSingleton()
        {
            NDMaskedConstant receiver = np.ma.masked;
            NDArray mask = receiver._mask;
            NDArray fill = receiver._fill_value;
            bool shared = receiver.sharedmask;
            bool hard = receiver.hardmask;
            using NDScope scope = NDScope.Open();
            NDMaskedArray template = np.ma.array(8d, mask: false, fill_value: -4d, hard_mask: true);

            receiver.__array_finalize__(null);
            receiver.__array_finalize__(template);

            Assert.AreSame(mask, receiver._mask);
            Assert.AreSame(fill, receiver._fill_value);
            Assert.AreEqual(shared, receiver.sharedmask);
            Assert.AreEqual(hard, receiver.hardmask);
        }

        [TestMethod]
        public void MaskedFinalizeRetainsMaskViewAcrossScopeAndCopiesTheFill()
        {
            using NDArray data = np.arange(4, dtype: DType.Int16);
            NDMaskedArray receiver = np.ma.array(data);
            using (NDScope inner = NDScope.Open())
            {
                NDArray mask = np.array(new[] { true, false, false, true });
                NDMaskedArray source = np.ma.array(data, mask: mask, fill_value: -8, hard_mask: true);
                receiver.__array_finalize__(source);
                Assert.IsTrue(np.shares_memory(source._mask, receiver._mask));
                Assert.AreNotSame(source._mask, receiver._mask);
                Assert.IsFalse(np.shares_memory(source._fill_value, receiver._fill_value));
            }

            using NDArray storedMask = receiver._mask;
            using NDArray storedFill = receiver._fill_value;
            using NDArray alias = receiver.mask;
            Assert.IsTrue(alias.GetAtIndex<bool>(0));
            Assert.IsFalse(alias.GetAtIndex<bool>(2));
            Assert.AreEqual((short)-8, storedFill.GetAtIndex<short>(0));
            Assert.IsTrue(receiver.hardmask);
        }

        [TestMethod]
        public void MaskedRecordFinalizeRetainsSeparateMaskAndFillOwners()
        {
            using NDScope outer = NDScope.Open();
            NDMaskedRecords receiver = np.ma.mrecords.fromarrays([new[] { 1, 2 }, new[] { 3, 4 }], names: "x,y");
            using (NDScope inner = NDScope.Open())
            {
                NDMaskedArray x = np.ma.array(new[] { 5, 6 }, mask: new[] { false, true });
                NDMaskedRecords source = np.ma.mrecords.fromarrays([x, new[] { 7, 8 }], names: "x,y", fill_value: (11, 12));
                receiver.__array_finalize__(source);
                Assert.AreNotSame(source._mask, receiver._mask);
                Assert.AreNotSame(source._fill_value, receiver._fill_value);
                Assert.IsTrue(np.shares_memory(source._mask, receiver._mask));
                Assert.IsTrue(np.shares_memory(source._fill_value, receiver._fill_value));
            }

            using NDArray storedMask = receiver._mask;
            using NDArray storedFill = receiver._fill_value;
            NDMaskedArray column = (NDMaskedArray)receiver["x"];
            Assert.IsTrue(column._mask.GetAtIndex<bool>(1));
            using NDArray firstFill = storedFill["x"];
            Assert.AreEqual(11, firstFill.GetAtIndex<int>(0));
        }

        [TestMethod]
        public void MaskedRecordFieldIndexKeepsNumpyOrderWithInheritedPlainMasks()
        {
            using NDScope scope = NDScope.Open();
            NDMaskedRecords receiver = np.ma.mrecords.fromarrays([new[] { 1, 2 }, new[] { 3, 4 }], names: "x,y");
            receiver.__array_finalize__(np.ma.array(new[] { 5, 6 }));
            IndexError noMask = Assert.ThrowsException<IndexError>(() => _ = receiver["x"]);
            Assert.AreEqual("invalid index to scalar variable.", noMask.Message);
            receiver["x"] = 9;
            using NDArray x = receiver._data["x"];
            CollectionAssert.AreEqual(new[] { 9, 9 }, x.ToArray<int>());
            IndexError bounds = Assert.ThrowsException<IndexError>(() => _ = receiver[3]);
            StringAssert.Contains(bounds.Message, "out of bounds");

            receiver["x"] = np.ma.array(new[] { 9, 8 }, mask: new[] { true, false });
            using NDArray allocated = receiver._mask;
            using NDArray flag = allocated["x"];
            CollectionAssert.AreEqual(new[] { true, false }, flag.ToArray<bool>());

            receiver.__array_finalize__(np.ma.array(new[] { 5, 6 }));
            receiver[0] = np.ma.masked;
            using NDArray rowMask = receiver._mask;
            using NDArray yMask = rowMask["y"];
            CollectionAssert.AreEqual(new[] { true, false }, yMask.ToArray<bool>());
            CollectionAssert.AreEqual(new[] { 9, 8 }, x.ToArray<int>());

            receiver.__array_finalize__(np.ma.array(new[] { 5, 6 }, mask: new[] { true, false }));
            using NDArray borrowedMask = receiver._mask;
            IndexError get = Assert.ThrowsException<IndexError>(() => _ = receiver["x"]);
            IndexError set = Assert.ThrowsException<IndexError>(() => receiver["x"] = 17);
            Assert.AreEqual(get.Message, set.Message);
            CollectionAssert.AreEqual(new[] { 17, 17 }, x.ToArray<int>());
        }

        [TestMethod]
        public void MaskedRecordFinalizeFollowsAnAliasedIndexWhenMaterializingTheFirstMask()
        {
            using NDScope scope = NDScope.Open();
            NDMaskedRecords receiver = np.ma.mrecords.fromarrays([new[] { 1, 0, 2 }, new[] { 10, 11, 12 }], names: "x,y");
            receiver.__array_finalize__(np.ma.array(new[] { 0, 0, 0 }));
            NDArray x = receiver._data["x"];
            NDArray indices = x[":2"];
            NDArray data = np.rec.fromrecords(new[] { (2, 7), (0, 8) }, receiver.dtype);
            NDArray mask = np.rec.fromrecords(new[] { (true, false), (false, true) }, NDRecordMask.MaskRecordType(receiver.dtype));
            receiver[indices] = new NDMaskedArray(data, mask);

            using NDArray flags = receiver._mask;
            using NDArray xMask = flags["x"];
            using NDArray yMask = flags["y"];
            CollectionAssert.AreEqual(new[] { 0, 2, 2 }, x.ToArray<int>());
            CollectionAssert.AreEqual(new[] { true, false, false }, xMask.ToArray<bool>());
            CollectionAssert.AreEqual(new[] { false, false, true }, yMask.ToArray<bool>());
        }

        [TestMethod]
        public void FinalizeRefusesAReleasedMaskOwnerBeforeReadingIt()
        {
            using NDScope scope = NDScope.Open();
            NDArray values = np.array(new[] { 1, 2 });
            NDArray mask = np.array(new[] { true, false });
            NDMaskedArray source = new NDMaskedArray(values, mask);
            NDMaskedArray receiver = np.ma.array(values);
            mask.Dispose();
            Assert.ThrowsException<ObjectDisposedException>(() => receiver.__array_finalize__(source));
        }

        [TestMethod]
        public void MemmapFinalizeClearsMetadataWhileKeepingTheRootMapping()
        {
            string file = Path.GetTempFileName();
            try
            {
                File.WriteAllBytes(file, new byte[6]);
                using NDMemmap mapped = np.memmap(file, DType.Int16, mode: "r+", offset: 2, shape: new Shape(2));
                object backing = mapped.@base;
                mapped.__array_finalize__(obj: null);
                Assert.IsNull(mapped.filename);
                Assert.IsNull(mapped.mode);
                Assert.IsNull(mapped.offset);
                Assert.AreSame(backing, mapped.@base);

                using NDMemmap child = (NDMemmap)mapped.transpose();
                Assert.IsNull(child.filename);
                mapped.Dispose();
                child.SetAtIndex((short)93, 1);
                child.flush();
                Assert.AreEqual((short)93, child.GetAtIndex<short>(1));
                using FileStream reader = File.Open(file, FileMode.Open, FileAccess.Read, FileShare.ReadWrite);
                reader.Seek(4, SeekOrigin.Begin);
                Assert.AreEqual(93, reader.ReadByte());
                Assert.AreEqual(0, reader.ReadByte());
            }
            finally
            {
                File.Delete(file);
            }
        }
    }
}
