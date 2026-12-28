using System;
using System.IO;

namespace NumSharp.Tests.DTypes
{
    [TestClass]
    public sealed class StructuredDTypeTests
    {
        [TestMethod]
        public void PackedAndAlignedRecordDescriptorsKeepTheFieldLayout()
        {
            DTypeField[] fields = { new("id", "i4", title: "identifier"), new("score", ">f8") };
            DType packed = np.dtype(fields);
            DType aligned = np.dtype(fields, align: true);
            Assert.AreSame(np.dtypes.VoidDType, packed.Meta);
            Assert.AreEqual("|V12", packed.str);
            Assert.AreEqual("|V16", aligned.str);
            Assert.AreEqual(1, packed.alignment);
            Assert.AreEqual(8, aligned.alignment);
            Assert.AreEqual(16, packed.flags);
            Assert.AreEqual(144, aligned.flags);
            Assert.AreEqual(4, packed.fields["score"].Item2);
            Assert.AreEqual(8, aligned.fields["score"].Item2);
            CollectionAssert.AreEqual(new[] { "id", "score" }, aligned.names);
            Assert.AreEqual(DType.Int32, aligned.__getitem__("identifier"));
            Assert.AreEqual(np.dtype(">f8"), aligned.__getitem__(-1));
            Assert.IsFalse(aligned.isnative);
            Assert.IsTrue(aligned.newbyteorder("=").isnative);
            DType joined = np.dtype("i4,f8");
            Assert.AreEqual("dtype([('f0', '<i4'), ('f1', '<f8')])", joined.ToString(true));
            Assert.AreEqual(("", "|V4"), aligned.descr[1]);
        }

        [TestMethod]
        public void ExplicitOffsetsAndOutOfOrderLayoutsDoNotLoseMetadata()
        {
            DType dtype = np.dtype(new DTypeField[] { new("a", "i4", 6), new("b", "i2", 0) }, itemsize: 12);
            Assert.AreEqual(272, dtype.flags);
            Assert.AreEqual("{'names': ['a', 'b'], 'formats': ['<i4', '<i2'], 'offsets': [6, 0], 'itemsize': 12}", dtype.ToString());
            Assert.ThrowsExactly<ValueError>(() => _ = dtype.descr);
            DType subset = dtype.__getitem__(new[] { "b" });
            Assert.AreEqual(12, subset.itemsize);
            Assert.AreEqual(0, subset.fields["b"].Item2);
            Assert.AreEqual(dtype, np.dtype(dtype, copy: true));
            Assert.AreEqual(dtype.GetHashCode(), np.dtype(dtype, copy: true).GetHashCode());
        }

        [TestMethod]
        public void PackedRecordStorageKeepsValuesWhenCopiedFromAReversedView()
        {
            DType dtype = np.dtype(new DTypeField[] { new("n", "i4"), new("x", ">f8") });
            using NDArray data = np.zeros(3, dtype);
            data.SetAtIndex((1, 1.25), 0);
            data.SetAtIndex((-2, 4.5), 1);
            data.SetAtIndex((9, -3.0), 2);
            using NDArray view = data["::-2"];
            using NDArray copy = view.copy();
            Assert.AreEqual(dtype, copy.dtype);
            CollectionAssert.AreEqual(new object[] { 9, -3.0 }, (object[])copy.GetAtIndex(0));
            CollectionAssert.AreEqual(new object[] { 1, 1.25 }, (object[])copy.GetAtIndex(1));
            data.SetAtIndex((0, 0.0), 2);
            CollectionAssert.AreEqual(new object[] { 9, -3.0 }, (object[])copy.GetAtIndex(0));
        }

        [TestMethod]
        public void IntegerIndexingKeepsRecordAndOpaqueWidths()
        {
            DType dtype = np.dtype(new DTypeField[] { new("n", "i4"), new("x", ">f8") });
            using NDArray records = np.zeros(2, dtype);
            records.SetAtIndex((7, 4.0), 0);
            using NDArray record = records[0];
            Assert.AreEqual(dtype, record.dtype);
            CollectionAssert.AreEqual(new object[] { 7, 4.0 }, (object[])record.GetAtIndex(0));
            records.SetAtIndex((-2, 3.5), 0);
            CollectionAssert.AreEqual(new object[] { -2, 3.5 }, (object[])record.GetAtIndex(0));

            using NDArray opaque = np.zeros(2, np.dtype("V3"));
            opaque.SetAtIndex(new byte[] { 3, 5, 7 }, 0);
            using NDArray item = opaque[0];
            Assert.AreEqual(3, item.itemsize);
            opaque.SetAtIndex(new byte[] { 9, 11, 13 }, 0);
            CollectionAssert.AreEqual(new byte[] { 3, 5, 7 }, (byte[])item.GetAtIndex(0));
        }

        [TestMethod]
        public void EmptyViewsAndReversedFlattenPreserveTheDescriptor()
        {
            DType dtype = np.dtype(new DTypeField[] { new("n", "i4"), new("x", "f8") });
            using NDArray data = np.zeros(2, dtype);
            data.SetAtIndex((6, 4.5), 1);
            using NDArray empty = data["1:1"];
            Assert.AreEqual(dtype, empty.dtype);
            Assert.AreEqual(0L, empty.size);
            using NDArray reverse = data["::-1"];
            using NDArray flat = reverse.flatten();
            Assert.AreEqual(dtype, flat.dtype);
            CollectionAssert.AreEqual(new object[] { 6, 4.5 }, (object[])flat.GetAtIndex(0));
            using NDArray words = data.view(np.dtype("V4"));
            Assert.AreEqual(np.dtype("V4"), words.dtype);
            Assert.AreEqual(6L, words.size);
            using NDArray opaque = data.view(np.dtype("V"));
            Assert.AreEqual(np.dtype("V12"), opaque.dtype);
            Assert.AreEqual(2L, opaque.size);
            Assert.ThrowsExactly<ValueError>(() => data.view(np.dtype(Array.Empty<DTypeField>())));
            Assert.ThrowsExactly<NotSupportedException>(() => data.getfield(np.dtype("V"), offset: 1));
            DType renamed = np.dtype(new DTypeField[] { new("a", "i4"), new("b", "f8") });
            using NDArray alias = data.view(renamed);
            CollectionAssert.AreEqual(new[] { "a", "b" }, alias.dtype.names);
            alias.SetAtIndex((12, 3.5), 0);
            CollectionAssert.AreEqual(new object[] { 12, 3.5 }, (object[])data.GetAtIndex(0));
        }

        [TestMethod]
        public void IdentityCastsRespectCopyAndOrderWithStructuredDtypes()
        {
            DType dtype = np.dtype(new DTypeField[] { new("x", "i4"), new("y", ">f8") });
            DType equal = np.dtype(dtype, copy: true);
            using NDArray records = np.zeros(new Shape(2, 3), dtype);
            records.SetAtIndex((34, -1.25), 5);
            Assert.IsTrue(np.can_cast(dtype, equal, "no"));
            Assert.AreSame(records, records.astype(equal, copy: false));
            using NDArray c = records.astype(equal);
            using NDArray f = records.astype(equal, order: 'F', copy: false);
            Assert.AreNotSame(records, c);
            Assert.IsTrue(f.Shape.IsFContiguous);
            CollectionAssert.AreEqual(new object[] { 34, -1.25 }, (object[])f.GetAtIndex(5));
        }

        [TestMethod]
        public void MaskedCopiesRespectTheRecordDescriptorAndBufferWidth()
        {
            DType dtype = np.dtype(new DTypeField[] { new("n", "i4"), new("x", "f8") });
            using NDArray target = np.zeros(2, dtype);
            using NDArray source = np.zeros(2, dtype);
            source.SetAtIndex((7, 4.0), 0);
            source.SetAtIndex((9, 5.0), 1);
            using NDArray mask = np.array(new[] { false, true });
            np.copyto(target, source, where: mask);
            CollectionAssert.AreEqual(new object[] { 0, 0.0 }, (object[])target.GetAtIndex(0));
            CollectionAssert.AreEqual(new object[] { 9, 5.0 }, (object[])target.GetAtIndex(1));
            using NDArray narrower = np.zeros(2, np.dtype("V1"));
            Assert.ThrowsExactly<InvalidCastException>(() => np.copyto(target, narrower, where: mask));
            using NDArray scalar = source[0];
            np.copyto(target, scalar, where: mask);
            CollectionAssert.AreEqual(new object[] { 7, 4.0 }, (object[])target.GetAtIndex(1));
        }

        [TestMethod]
        public void NestedOverlappingLayoutsHaveARepresentation()
        {
            DType inner = np.dtype(new DTypeField[] { new("a", "i4", 0), new("b", "i2", 1) });
            DType outer = np.dtype(new DTypeField[] { new("outer", inner) });
            Assert.AreEqual("dtype([('outer', {'names': ['a', 'b'], 'formats': ['<i4', '<i2'], 'offsets': [0, 1], 'itemsize': 4})])",
                outer.ToString(true));
            Assert.ThrowsExactly<ValueError>(() => np.lib.format.dtype_to_descr(outer));
        }

        [TestMethod]
        public void AlignedMixedEndianFortranNpyMatchesNumPyBytes()
        {
            byte[] reference = Convert.FromBase64String(
                "k05VTVBZAQC2AHsnZGVzY3InOiBbKCdpZCcsICc8aTQnKSwgKCcnLCAnfFY0JyksICgnc2NvcmUnLCAnPmY4JyldLCAnZm9ydHJhbl9vcmRlcic6IFRydWUsICdzaGFwZSc6ICgyLCAyKSwgfSAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAKAQAAAAAAAAA/4AAAAAAAAAMAAAAAAAAAP/gAAAAAAAD+////AAAAAMAKAAAAAAAAAAAAAAAAAABAJAAAAAAAAA==");
            using MemoryStream input = new(reference);
            using NDArray data = np.load_npy(input);
            Assert.IsTrue(data.Shape.IsFContiguous);
            Assert.IsFalse(data.flags.owndata);
            Assert.AreEqual(8, data.dtype.fields["score"].Item2);
            CollectionAssert.AreEqual(new object[] { -2, -3.25 }, (object[])data.GetAtIndex(1));
            CollectionAssert.AreEqual(new object[] { 3, 1.5 }, (object[])data.GetAtIndex(2));
            using MemoryStream output = new();
            np.save(output, data);
            CollectionAssert.AreEqual(reference, output.ToArray());
            Assert.AreEqual(16, data.itemsize);
        }

        [TestMethod]
        public void CreatedMemmapKeepsTheRequestedLayoutAndReopenedMapKeepsItsFields()
        {
            DType dtype = np.dtype(new DTypeField[] { new("n", "i4"), new("x", "f8") }, align: true);
            string path = Path.GetTempFileName();
            try
            {
                using (NDMemmap mapping = np.lib.format.open_memmap(path, mode: "w+", dtype: dtype, shape: 2))
                {
                    Assert.IsTrue(mapping.dtype.isalignedstruct);
                    mapping.SetAtIndex((17, -4.0), 1);
                    mapping.flush();
                }
                using NDMemmap mapped = np.lib.format.open_memmap(path, mode: "r");
                Assert.IsFalse(mapped.dtype.isalignedstruct);
                Assert.AreEqual(8, mapped.dtype.fields["x"].Item2);
                CollectionAssert.AreEqual(new object[] { 17, -4.0 }, (object[])mapped.GetAtIndex(1));
            }
            finally
            {
                File.Delete(path);
            }
        }

        [TestMethod]
        public void ZeroWidthRecordsKeepElementCountWithoutPayload()
        {
            using NDArray records = np.empty(3, np.dtype(Array.Empty<DTypeField>()));
            Assert.AreEqual(3L, records.size);
            Assert.AreEqual(0L, records.nbytes);
            CollectionAssert.AreEqual(Array.Empty<object>(), (object[])records.GetAtIndex(2));
            using MemoryStream buffer = new();
            np.save(buffer, records);
            buffer.Position = 0;
            using NDArray replay = np.load_npy(buffer);
            Assert.AreEqual(records.dtype, replay.dtype);
            Assert.AreEqual(records.size, replay.size);
        }
    }
}
