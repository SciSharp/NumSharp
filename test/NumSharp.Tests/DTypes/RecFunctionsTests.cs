using System;
using System.Collections.Generic;
using Rfn = NumSharp.np.lib.recfunctions;

namespace NumSharp.Tests.DTypes
{
    [TestClass]
    public sealed class RecFunctionsTests
    {
        [TestMethod]
        public void StructuredToUnstructuredUsesSignedUniformStrideAndKeepsTheBufferAlive()
        {
            DType dtype = np.dtype(new DTypeField[] { new("x", "i2", 8), new("y", "i2", 4), new("z", "i2", 0) }, itemsize: 12);
            using NDArray records = np.zeros(2, dtype);
            records.SetAtIndex((1, 2, 3), 0);
            records.SetAtIndex((4, 5, 6), 1);
            using NDArray reverse = records["::-1"];
            using NDArray matrix = Rfn.structured_to_unstructured(reverse);
            CollectionAssert.AreEqual(new long[] { -12, -4 }, matrix.strides);
            CollectionAssert.AreEqual(new short[] { 4, 5, 6, 1, 2, 3 }, matrix.ToArray<short>());
            matrix.SetAtIndex((short)9, 1);
            Assert.AreEqual((short)9, ((object[])records.GetAtIndex(1))[1]);
            reverse.Dispose();
            records.Dispose();
            Assert.AreEqual((short)9, matrix.GetAtIndex<short>(1));
        }

        [TestMethod]
        public void RequireFieldsBroadcastsExpandedSubarraysBeforeWriting()
        {
            DType scalar = np.dtype(new DTypeField[] { new("x", DType.Int32) });
            DType vector = np.dtype(new DTypeField[] { new("x", np.dtype(DType.Int32, [2])) });
            DType matrix = np.dtype(new DTypeField[] { new("x", np.dtype(DType.Int32, [2, 2])) });
            using NDArray scalars = np.zeros(3, scalar);
            ValueError mismatch = Assert.ThrowsExactly<ValueError>(() => Rfn.require_fields(scalars, vector));
            Assert.AreEqual("could not broadcast input array from shape (3,) into shape (3,2)", mismatch.Message);

            using NDArray vectors = np.zeros(2, vector);
            vectors.SetAtIndex(new object[] { new[] { 1, 2 } }, 0);
            vectors.SetAtIndex(new object[] { new[] { 3, 4 } }, 1);
            using NDArray expanded = Rfn.require_fields(vectors, matrix);
            using NDArray values = expanded["x"];
            CollectionAssert.AreEqual(new long[] { 2, 2, 2 }, values.shape);
            CollectionAssert.AreEqual(new[] { 1, 2, 3, 4, 1, 2, 3, 4 }, values.ToArray<int>());

            DType packedVector = np.dtype(new DTypeField[] { new("id", DType.Byte), new("x", np.dtype(np.dtype(">i4"), [2])) });
            DType packedMatrix = np.dtype(new DTypeField[] { new("id", DType.Byte), new("x", np.dtype(DType.Int32, [2, 2])) });
            using NDArray packed = np.zeros(2, packedVector);
            packed.SetAtIndex(((byte)7, new[] { 1, 2 }), 0);
            packed.SetAtIndex(((byte)8, new[] { 3, 4 }), 1);
            using NDArray converted = Rfn.require_fields(packed, packedMatrix);
            using NDArray dense = Rfn.structured_to_unstructured(converted);
            CollectionAssert.AreEqual(new[] { 7, 1, 2, 3, 4, 8, 1, 2, 3, 4 }, dense.ToArray<int>());
        }

        [TestMethod]
        public void RequireFieldsChecksTheExpandedExtentEvenForZeroWidthFields()
        {
            DType empty = np.dtype(Array.Empty<DTypeField>());
            DType vector = np.dtype(new DTypeField[] { new("x", np.dtype(empty, [2])) });
            DType matrix = np.dtype(new DTypeField[] { new("x", np.dtype(empty, [2, 2])) });
            using NDArray records = np.zeros(2, vector);
            using NDArray result = Rfn.require_fields(records, matrix);
            Assert.AreEqual(matrix, result.dtype);
            CollectionAssert.AreEqual(new long[] { 2 }, result.shape);

            DType member = np.dtype(new DTypeField[] { new("z", DType.Int32) });
            DType filledMatrix = np.dtype(new DTypeField[] { new("x", np.dtype(member, [2, 2])) });
            using NDArray filled = Rfn.require_fields(records, filledMatrix);
            using NDArray filledItems = filled["x"];
            using NDArray filledValues = filledItems["z"];
            CollectionAssert.AreEqual(new int[8], filledValues.ToArray<int>());

            DType populated = np.dtype(new DTypeField[] { new("z", np.dtype(DType.Int32, [2])) });
            DType zeroWidth = np.dtype(new DTypeField[] { new("z", np.dtype(DType.Int32, [0])) });
            using NDArray structured = np.zeros(2, np.dtype(new DTypeField[] { new("x", np.dtype(populated, [2])) }));
            using NDArray nested = structured["x"];
            using NDArray nestedField = nested["z"];
            using NDArray sequence = np.arange(1, 9);
            using NDArray plane = sequence.reshape(2, 2, 2);
            np.copyto(nestedField, plane, casting: "unsafe");
            using NDArray reassigned = Rfn.require_fields(structured, filledMatrix);
            using NDArray reassignedItems = reassigned["x"];
            using NDArray reassignedValues = reassignedItems["z"];
            CollectionAssert.AreEqual(new[] { 1, 2, 3, 4, 5, 6, 7, 8 }, reassignedValues.ToArray<int>());

            DType invalidMatrix = np.dtype(new DTypeField[] { new("x", np.dtype(zeroWidth, [2, 2])) });
            ValueError mismatch = Assert.ThrowsExactly<ValueError>(() => Rfn.require_fields(structured, invalidMatrix));
            Assert.AreEqual("could not broadcast input array from shape (2,2,2) into shape (2,2,2,0)", mismatch.Message);

            using NDArray scalars = np.zeros(1, np.dtype(new DTypeField[] { new("x", DType.Int32) }));
            DType tooLarge = np.dtype(new DTypeField[] { new("x", np.dtype(DType.Int32, [int.MaxValue, 0, int.MaxValue])) });
            ValueError error = Assert.ThrowsExactly<ValueError>(() => Rfn.require_fields(scalars, tooLarge));
            StringAssert.Contains(error.Message, "array is too big");
        }

        [TestMethod]
        public void RequireFieldsRefusesIntegerZeroForAMissingOpaqueField()
        {
            using NDArray source = np.zeros(0, np.dtype(new DTypeField[] { new("x", DType.Int32) }));
            DType output = np.dtype(new DTypeField[] { new("x", DType.Int32), new("raw", np.dtype("V4")) });
            TypeError error = Assert.ThrowsExactly<TypeError>(() => Rfn.require_fields(source, output));
            Assert.AreEqual("a bytes-like object is required, not 'int'", error.Message);
        }

        [TestMethod]
        public void StructuredToUnstructuredExpandsExplicitSubarrayResultTypes()
        {
            DType dtype = np.dtype(new DTypeField[] { new("x", DType.Int32), new("y", DType.Int32) });
            using NDArray source = np.zeros(new Shape(2, 2), dtype, order: 'F');
            using NDArray x = source["x"];
            using NDArray y = source["y"];
            using NDArray xValues = np.array(new[,] { { 2, 3 }, { 4, 5 } });
            using NDArray yValues = np.array(new[,] { { 7, 8 }, { 9, 10 } });
            np.copyto(x, xValues);
            np.copyto(y, yValues);
            DType vector = np.dtype(DType.Int32, [2]);
            using NDArray vectors = Rfn.structured_to_unstructured(source, vector, casting: "safe");
            Assert.AreEqual(DType.Int32, vectors.dtype);
            CollectionAssert.AreEqual(new long[] { 2, 2, 2, 2 }, vectors.shape);
            CollectionAssert.AreEqual(new long[] { 16, 32, 8, 4 }, vectors.strides);
            CollectionAssert.AreEqual(new[] { 2, 2, 7, 7, 3, 3, 8, 8, 4, 4, 9, 9, 5, 5, 10, 10 }, vectors.ToArray<int>());
            Assert.ThrowsExactly<TypeError>(() => Rfn.structured_to_unstructured(source, vector, casting: "equiv"));
        }

        [TestMethod]
        public void StructuredToUnstructuredCastsNestedAndByteSwappedFieldsWithoutOpeningAFieldView()
        {
            DType pair = np.dtype(new DTypeField[] { new("p", ">i2"), new("q", "f4") });
            DType dtype = np.dtype(new DTypeField[] { new("tag", "u1"), new("pair", pair) });
            using NDArray records = np.zeros(2, dtype);
            records.SetAtIndex((1, (-2, 3.5f)), 0);
            records.SetAtIndex((2, (4, -2.5f)), 1);
            using NDArray matrix = Rfn.structured_to_unstructured(records);
            Assert.AreEqual(DType.Single, matrix.dtype);
            CollectionAssert.AreEqual(new float[] { 1, -2, 3.5f, 2, 4, -2.5f }, matrix.ToArray<float>());
            matrix.SetAtIndex(-11f, 0);
            Assert.AreEqual((byte)1, ((object[])records.GetAtIndex(0))[0]);
            Assert.ThrowsExactly<TypeError>(() => Rfn.structured_to_unstructured(records, DType.Int16, casting: "safe"));
        }

        [TestMethod]
        public void UnstructuredToStructuredSharesCLayoutAndCopiesReversedInput()
        {
            using NDArray matrix = np.zeros(new Shape(2, 3), DType.Int32);
            for (int i = 0; i < 6; i++)
                matrix.SetAtIndex(i, i);
            using NDArray records = Rfn.unstructured_to_structured(matrix, names: new[] { "a", "b", "c" });
            records.SetAtIndex((11, 12, 13), 0);
            CollectionAssert.AreEqual(new[] { 11, 12, 13, 3, 4, 5 }, matrix.ToArray<int>());
            using NDArray reverse = matrix[":, ::-1"];
            using NDArray copied = Rfn.unstructured_to_structured(reverse);
            CollectionAssert.AreEqual(new object[] { 13, 12, 11 }, (object[])copied.GetAtIndex(0));
            copied.SetAtIndex((0, 0, 0), 0);
            Assert.AreEqual(13, matrix.GetAtIndex<int>(2));
        }

        [TestMethod]
        public void UnstructuredToStructuredPopulatesPaddedNestedFields()
        {
            DType inner = np.dtype(new DTypeField[] { new("u", "i2"), new("v", ">f4") }, align: true);
            DType dtype = np.dtype(new DTypeField[] { new("x", "u1"), new("inner", inner) }, align: true);
            using NDArray matrix = np.zeros(new Shape(2, 3), DType.Int16);
            for (int i = 0; i < 6; i++)
                matrix.SetAtIndex((short)(i + 1), i);
            using NDArray records = Rfn.unstructured_to_structured(matrix, dtype, align: true, casting: "unsafe");
            Assert.AreEqual(dtype, records.dtype);
            object[] first = (object[])records.GetAtIndex(0);
            Assert.AreEqual((byte)1, first[0]);
            CollectionAssert.AreEqual(new object[] { (short)2, 3f }, (object[])first[1]);
        }

        [TestMethod]
        public void RepackCastsInFieldOrderAndPreservesTitles()
        {
            DType dtype = np.dtype(new DTypeField[] { new("score", "i4", 8), new("id", "i2", 0, "identifier") }, itemsize: 16);
            using NDArray records = np.zeros(2, dtype);
            records.SetAtIndex((17, 5), 1);
            DType descriptor = Rfn.repack_fields(dtype);
            Assert.AreEqual(6, descriptor.itemsize);
            Assert.AreEqual(4, descriptor.fields["identifier"].Item2);
            using NDArray repacked = Rfn.repack_fields(records);
            Assert.AreEqual(descriptor, repacked.dtype);
            CollectionAssert.AreEqual(new object[] { 17, (short)5 }, (object[])repacked.GetAtIndex(1));
            Assert.AreSame(repacked, Rfn.repack_fields(repacked));
        }

        [TestMethod]
        public void RenameViewsPackedFieldsAndRejectsAnIncompatiblePaddedWidth()
        {
            DType packed = np.dtype(new DTypeField[] { new("old", "i2", title: "discarded"), new("b", "i4") });
            using NDArray records = np.zeros(2, packed);
            Dictionary<string, string> mapper = new() { ["old"] = "new" };
            using NDArray renamed = Rfn.rename_fields(records, mapper);
            CollectionAssert.AreEqual(new[] { "new", "b" }, renamed.dtype.names);
            Assert.IsFalse(renamed.dtype.fields.ContainsKey("discarded"));
            renamed.SetAtIndex((9, 8), 1);
            CollectionAssert.AreEqual(new object[] { (short)9, 8 }, (object[])records.GetAtIndex(1));
            using NDArray padded = np.zeros(2, np.dtype(new DTypeField[] { new("old", "i2"), new("b", "i4") }, align: true));
            Assert.ThrowsExactly<ValueError>(() => Rfn.rename_fields(padded, mapper));
        }

        [TestMethod]
        public void DropAndRequireRecurseAndFillMissingTextWithTheNumericZero()
        {
            DType inner = np.dtype(new DTypeField[] { new("a", "i2"), new("b", "i2") });
            using NDArray records = np.zeros(2, np.dtype(new DTypeField[] { new("x", "i4"), new("pair", inner) }));
            records.SetAtIndex((1, (2, 3)), 0);
            using NDArray dropped = Rfn.drop_fields(records, "a", asrecarray: true);
            Assert.IsInstanceOfType<NDRecArray>(dropped);
            object[] first = (object[])dropped.GetAtIndex(0);
            CollectionAssert.AreEqual(new object[] { (short)3 }, (object[])first[1]);
            DType required = np.dtype(new DTypeField[] { new("pair", np.dtype(new DTypeField[] { new("b", "f4"), new("extra", "U3") })) });
            using NDArray subset = Rfn.require_fields(records, required);
            CollectionAssert.AreEqual(new object[] { 3f, "0" }, (object[])((object[])subset.GetAtIndex(0))[0]);
        }

        [TestMethod]
        public void AppendKeepsAnIndependentBoolForEachField()
        {
            DType dtype = np.dtype(new DTypeField[] { new("id", "i2") });
            using NDArray records = np.zeros(2, dtype);
            records.SetAtIndex(new object[] { (short)19 }, 0);
            using NDArray column = np.array(new[] { 7, 8, 9 });
            NDMaskedArray appended = (NDMaskedArray)Rfn.append_fields(records, "code", column);
            using NDArray mask = appended.mask;
            CollectionAssert.AreEqual(new object[] { true, false }, (object[])mask.GetAtIndex(2));
            CollectionAssert.AreEqual(new object[] { null, 9 }, (object[])((object[])appended.tolist())[2]);
            using NDArray filled = appended.filled();
            CollectionAssert.AreEqual(new object[] { (short)16959, 9 }, (object[])filled.GetAtIndex(2));
            using NDArray custom = appended.filled(((short)12, 17));
            CollectionAssert.AreEqual(new object[] { (short)12, 9 }, (object[])custom.GetAtIndex(2));
            using NDArray unmasked = (NDArray)Rfn.append_fields(records, "code", column, usemask: false);
            CollectionAssert.AreEqual(new object[] { (short)16959, 9 }, (object[])unmasked.GetAtIndex(2));
        }

        [TestMethod]
        public void AppendUsesActualOffsetsWithinPaddedNestedMasks()
        {
            DType pair = np.dtype(new DTypeField[] { new("left", "i2"), new("right", "i2") });
            DType dataType = np.dtype(new DTypeField[] { new("id", "i2"), new("nested", pair) });
            DType paddedPair = np.dtype(new DTypeField[] { new("left", "?", 1), new("right", "?", 4) }, itemsize: 6);
            DType maskType = np.dtype(new DTypeField[] { new("id", "?", 1), new("nested", paddedPair, 4) }, itemsize: 12);
            using NDArray data = np.zeros(2, dataType);
            data.SetAtIndex((10, (20, 30)), 0);
            data.SetAtIndex((11, (21, 31)), 1);
            using NDArray mask = np.zeros(2, maskType);
            mask.SetAtIndex((false, (false, true)), 0);
            mask.SetAtIndex((true, (true, false)), 1);
            NDMaskedArray source = new(data, mask);
            using NDScope scope = NDScope.Open();
            using NDArray numbers = np.array(new[] { 50, 51, 52 });
            NDMaskedArray appended = (NDMaskedArray)Rfn.append_fields(source, "extra", numbers);
            NDMaskedArray flat = Rfn.structured_to_unstructured(appended);
            object[] rows = (object[])flat.tolist();
            CollectionAssert.AreEqual(new object[] { 10, 20, null, 50 }, (object[])rows[0]);
            CollectionAssert.AreEqual(new object[] { null, null, 31, 51 }, (object[])rows[1]);
            CollectionAssert.AreEqual(new object[] { null, null, null, 52 }, (object[])rows[2]);

            using NDArray prefix = np.array(new short[] { 2, 3 });
            using NDArray filled = (NDArray)Rfn.append_fields(prefix, "extra", source, usemask: false);
            using NDArray values = Rfn.structured_to_unstructured(filled);
            CollectionAssert.AreEqual(new short[] { 2, 10, 20, 16959, 3, 16959, 16959, 31 }, values.ToArray<short>());
        }

        [TestMethod]
        public void ToListRejectsNestedMaskIndicesButAllowsAnExplicitFill()
        {
            DType pair = np.dtype(new DTypeField[] { new("left", "i2"), new("right", "i2") });
            DType pairMask = np.dtype(new DTypeField[] { new("left", "?"), new("right", "?") });
            DType dataType = np.dtype(new DTypeField[] { new("nested", pair) });
            DType maskType = np.dtype(new DTypeField[] { new("nested", pairMask) });
            using NDArray data = np.zeros(1, dataType);
            data.SetAtIndex(new object[] { (11, 12) }, 0);
            using NDArray mask = np.zeros(1, maskType);
            mask.SetAtIndex(new object[] { (false, true) }, 0);
            NDMaskedArray masked = new(data, mask);
            Assert.AreEqual("arrays used as indices must be of integer (or boolean) type",
                Assert.ThrowsExactly<IndexError>(() => masked.tolist()).Message);
            object[] rows = (object[])masked.tolist(5);
            CollectionAssert.AreEqual(new object[] { (short)11, (short)5 }, (object[])((object[])rows[0])[0]);

            DType records = np.dtype(new DTypeField[] { new("nested", np.dtype(pair, [2])) });
            DType recordMask = np.dtype(new DTypeField[] { new("nested", np.dtype(pairMask, [2])) });
            using NDArray emptyData = np.zeros(0, records);
            using NDArray emptyMask = np.zeros(0, recordMask);
            NDMaskedArray empty = new(emptyData, emptyMask);
            Assert.AreEqual("arrays used as indices must be of integer (or boolean) type",
                Assert.ThrowsExactly<IndexError>(() => empty.tolist()).Message);
        }

        [TestMethod]
        public void AppendDistinguishesDefaultPaddingFromExplicitNoneAndChecksIntegerBounds()
        {
            using NDArray records = np.array(new[] { 1, 2, 3 });
            using NDArray prefix = np.array(new byte[] { 7 });
            using NDArray suffix = np.array(new[] { 8, 9, 10 });
            string[] names = { "prefix", "suffix" };
            NDArray[] data = { prefix, suffix };
            Assert.AreEqual("Python integer -1 out of bounds for uint8",
                Assert.ThrowsExactly<OverflowError>(() => Rfn.append_fields(records, names, data, usemask: false)).Message);
            using NDArray filled = (NDArray)Rfn.append_fields(records, names, data, fill_value: null, usemask: false);
            CollectionAssert.AreEqual(new object[] { 2, (byte)63, 9 }, (object[])filled.GetAtIndex(1));
        }

        [TestMethod]
        public void FlatteningRepeatedOffsetsKeepsNumPysWritableZeroStride()
        {
            DType dtype = np.dtype(new DTypeField[] { new("front", "i2", 0), new("back", "i2", 0) }, itemsize: 2);
            using NDArray records = np.zeros(2, dtype);
            using NDArray matrix = Rfn.structured_to_unstructured(records);
            CollectionAssert.AreEqual(new long[] { 2, 0 }, matrix.strides);
            Assert.IsTrue(matrix.flags.writeable);
            matrix.SetAtIndex((short)11, 1);
            CollectionAssert.AreEqual(new object[] { (short)11, (short)11 }, (object[])records.GetAtIndex(0));
        }

        [TestMethod]
        public void ExplicitStructuredAndOpaqueTargetsCastEachSourceField()
        {
            DType pair = np.dtype(new DTypeField[] { new("a", ">i2"), new("b", "i2") });
            using NDArray records = np.zeros(1, pair);
            records.SetAtIndex((513, 12), 0);
            DType dest = np.dtype(new DTypeField[] { new("i", "i4"), new("j", "f4") });
            using NDArray nested = Rfn.structured_to_unstructured(records, dest);
            CollectionAssert.AreEqual(new long[] { 1, 2 }, nested.shape);
            CollectionAssert.AreEqual(new object[] { 513, 513f }, (object[])nested.GetAtIndex(0));
            using NDArray opaque = Rfn.structured_to_unstructured(records, np.dtype("V3"), casting: "safe");
            CollectionAssert.AreEqual(new byte[] { 1, 2, 0, 12, 0, 0 }, opaque.tobytes());
        }

        [TestMethod]
        public void PackedSubarraysRoundTripAsWritableViewsInCOrder()
        {
            DType dtype = np.dtype(new DTypeField[]
            {
                new("a", DTypeRegistry.Void.Subarray(DType.Int16, [2])),
                new("b", DTypeRegistry.Void.Subarray(DType.Int16, [2, 2])),
            });
            using NDArray linear = np.arange(12, dtype: DType.Int16);
            using NDArray source = linear.reshape(2, 6);
            using NDArray records = Rfn.unstructured_to_structured(source, dtype);
            using NDArray reverse = records["::-1"];
            using NDArray restored = Rfn.structured_to_unstructured(reverse);
            Assert.IsTrue(np.shares_memory(records, source));
            Assert.IsTrue(np.shares_memory(restored, records));
            CollectionAssert.AreEqual(new long[] { -12, 2 }, restored.strides);
            CollectionAssert.AreEqual(new short[] { 6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5 }, restored.ToArray<short>());
            restored.SetAtIndex((short)88, 3);
            Assert.AreEqual((short)88, source.GetAtIndex<short>(9));
        }

        [TestMethod]
        public void NestedRecordSubarraysPromoteInRecordThenFieldOrder()
        {
            DType cell = np.dtype(new DTypeField[] { new("id", ">i2"), new("weight", "f4") });
            DType dtype = np.dtype(new DTypeField[]
            {
                new("pairs", DTypeRegistry.Void.Subarray(cell, [2])),
                new("stamp", "f4"),
            });
            using NDArray linear = np.arange(10, dtype: DType.Single);
            using NDArray source = linear.reshape(2, 5);
            using NDArray records = Rfn.unstructured_to_structured(source, dtype);
            using NDArray reversed = records["::-1"];
            using NDArray restored = Rfn.structured_to_unstructured(reversed);
            Assert.IsFalse(np.shares_memory(records, source));
            Assert.AreEqual(DType.Single, restored.dtype);
            CollectionAssert.AreEqual(new float[] { 5, 6, 7, 8, 9, 0, 1, 2, 3, 4 }, restored.ToArray<float>());
        }

        [TestMethod]
        public void EmptySubarraysContributeDtypeWithoutAddingAnElement()
        {
            DType empty = DTypeRegistry.Void.Subarray(DType.Single, [2, 0]);
            DType mixed = np.dtype(new DTypeField[] { new("empty", empty), new("id", "i2") });
            using NDArray records = np.zeros(2, mixed);
            using NDArray flat = Rfn.structured_to_unstructured(records);
            Assert.AreEqual(DType.Single, flat.dtype);
            CollectionAssert.AreEqual(new long[] { 2, 1 }, flat.shape);
            using NDArray reverse = Rfn.unstructured_to_structured(flat, mixed);
            using NDArray emptyField = reverse["empty"];
            CollectionAssert.AreEqual(new long[] { 2, 2, 0 }, emptyField.shape);
            using NDArray onlyEmpty = np.zeros(2, np.dtype(new DTypeField[] { new("empty", empty) }));
            using NDArray zeroColumns = Rfn.structured_to_unstructured(onlyEmpty);
            Assert.AreEqual(DType.Single, zeroColumns.dtype);
            CollectionAssert.AreEqual(new long[] { 2, 0 }, zeroColumns.shape);
        }

        [TestMethod]
        public void StructuredMasksKeepOneFlagPerSubarrayComponent()
        {
            DType vector = DTypeRegistry.Void.Subarray(DType.Int16, [2]);
            DType maskVector = DTypeRegistry.Void.Subarray(DType.Boolean, [2]);
            using NDArray data = np.zeros(2, np.dtype(new DTypeField[] { new("tag", "i2"), new("vec", vector) }));
            data.SetAtIndex((7, new short[] { 1, 2 }), 0);
            data.SetAtIndex((9, new short[] { 3, 4 }), 1);
            using NDArray mask = np.zeros(2, np.dtype(new DTypeField[] { new("tag", "?"), new("vec", maskVector) }));
            mask.SetAtIndex((false, new bool[] { false, true }), 0);
            NDMaskedArray masked = new(data, mask);
            using NDScope scope = NDScope.Open();
            NDMaskedArray flattened = Rfn.structured_to_unstructured(masked);
            CollectionAssert.AreEqual(new object[] { (short)7, (short)1, null }, (object[])((object[])flattened.tolist())[0]);
            using NDArray column = np.arange(3, dtype: DType.Int32);
            NDMaskedArray appended = (NDMaskedArray)Rfn.append_fields(masked, "code", column);
            Assert.AreEqual("too many indices for array: array is 1-dimensional, but 2 were indexed",
                Assert.ThrowsExactly<IndexError>(() => appended.tolist()).Message);
            NDMaskedArray appendFlat = Rfn.structured_to_unstructured(appended);
            CollectionAssert.AreEqual(new object[] { null, null, null, 2 }, (object[])((object[])appendFlat.tolist())[2]);
            using NDArray filled = appended.filled();
            using NDArray values = filled["vec"];
            CollectionAssert.AreEqual(new short[] { 1, 16959, 3, 4, 16959, 16959 }, values.ToArray<short>());

            NDMaskedArray renamed = Rfn.rename_fields(masked, new Dictionary<string, string> { ["vec"] = "coordinates" });
            NDMaskedArray renameFlat = Rfn.structured_to_unstructured(renamed);
            CollectionAssert.AreEqual(new object[] { (short)7, (short)1, null }, (object[])((object[])renameFlat.tolist())[0]);
        }
    }
}
