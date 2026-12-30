using System;
using System.Collections.Generic;
using System.IO;
using NumSharp.IO;

namespace NumSharp.Tests.DTypes
{
    [TestClass]
    public sealed class StructuredSubarrayTests
    {
        [TestMethod]
        public void DescriptorKeepsItsBaseShapeAlignmentAndFieldOffsets()
        {
            DType vector = np.dtype(DType.Single, [3]);
            DType matrix = np.dtype(DType.Int16, [2, 2]);
            DType descriptor = np.dtype(new DTypeField[] { new("p", vector), new("k", matrix) });
            Assert.AreEqual(20, descriptor.itemsize);
            Assert.AreEqual((matrix, 12), descriptor.fields["k"]);
            Assert.AreEqual("dtype([('p', '<f4', (3,)), ('k', '<i2', (2, 2))])", descriptor.ToString(true));
            Assert.AreEqual("[('p', '<f4', (3,)), ('k', '<i2', (2, 2))]",
                PyLiteral.Repr(np.lib.format.dtype_to_descr(descriptor)));
            Assert.AreEqual("|V12", vector.str);
            Assert.AreEqual(DType.Single, vector.@base);
            Assert.AreEqual(4, vector.alignment);
            Assert.AreEqual(1, vector.ndim);
            Assert.AreEqual(vector, np.dtype("3f4"));
            Assert.AreNotEqual(vector, np.dtype("V12"));
            Assert.AreNotEqual(matrix, np.dtype(DType.Int16, [4]));
            Assert.AreEqual(vector.GetHashCode(), vector.Copy().GetHashCode());
            CollectionAssert.AreEqual(new[] { 2, 2 }, matrix.subdtype.GetValueOrDefault().Item2);
            matrix.shape[0] = 8;
            CollectionAssert.AreEqual(new[] { 2, 2 }, matrix.shape);
            Assert.AreEqual(">f4", vector.newbyteorder(">").@base.str);
            Assert.AreSame(DType.Single, np.dtype(DType.Single, []));
            Assert.ThrowsExactly<ValueError>(() => np.dtype(DType.Single, [int.MaxValue, 2]));
            Assert.ThrowsExactly<ValueError>(() => np.dtype(DType.Int16, [-1]));
        }

        [TestMethod]
        public void TupleShapeRefusesUnsizedDTypesAndKeepsZeroWidthRecords()
        {
            foreach (DType unsized in new[] { np.dtype("V0"), np.dtype("U0"), np.dtype("S0"), np.dtype(DType.Int16, [0]) })
            {
                ValueError error = Assert.ThrowsExactly<ValueError>(() => np.dtype(unsized, [2]));
                Assert.AreEqual("invalid itemsize in generic type tuple", error.Message);
                Assert.ThrowsExactly<ValueError>(() => np.dtype(unsized, []));
            }

            DType zeroWidthRecord = np.dtype(new DTypeField[] { new("z", np.dtype(DType.Int32, [0])) });
            DType subarray = np.dtype(zeroWidthRecord, [2]);
            Assert.AreEqual(zeroWidthRecord, subarray.@base);
            Assert.AreEqual(0, subarray.itemsize);
        }

        [TestMethod]
        public void StandaloneBufferAndSequencePathsRequireAnExpandedElementDType()
        {
            DType pair = np.dtype(DType.Int32, [2]);
            Assert.ThrowsExactly<NotSupportedException>(() => np.array(new object[] { 11, 22 }, dtype: pair));
            Assert.ThrowsExactly<NotSupportedException>(() => np.array((Array)new[] { 11, 22 }, dtype: pair));
            Assert.ThrowsExactly<NotSupportedException>(() => np.ndarray(new Shape(2), pair, buffer: new byte[16]));
            Assert.ThrowsExactly<NotSupportedException>(() => np.frombuffer(new byte[16], pair));
            using NDArray scalars = np.zeros(4, DType.Int32);
            Assert.ThrowsExactly<NotSupportedException>(() => scalars.view(pair));
            using NDArray expanded = np.full(2, 11, pair);
            CollectionAssert.AreEqual(new long[] { 2, 2 }, expanded.shape);
            CollectionAssert.AreEqual(new[] { 11, 11, 11, 11 }, expanded.ToArray<int>());
            Assert.ThrowsExactly<NotSupportedException>(() => np.empty(2, np.dtype(DType.Int32, [2, 0])));
        }

        [TestMethod]
        public void EmptyFieldHasNumPyStridesAndChecksTheMaximumSpan()
        {
            DType descriptor = np.dtype(new DTypeField[]
            {
                new("empty", np.dtype(DType.Int32, [2, 0, 3])),
                new("too_big", np.dtype(DType.Int32, [0, int.MaxValue, int.MaxValue])),
                new("tail", DType.Int32),
            });
            using NDArray records = np.empty(2, descriptor);
            using NDArray field = records["empty"];
            CollectionAssert.AreEqual(new long[] { 2, 2, 0, 3 }, field.shape);
            CollectionAssert.AreEqual(new long[] { 4, 12, 12, 4 }, field.strides);
            ValueError error = Assert.ThrowsExactly<ValueError>(() => _ = records["too_big"]);
            Assert.AreEqual("array is too big; `arr.size * arr.dtype.itemsize` is larger than the maximum possible size.", error.Message);
        }

        [TestMethod]
        public void CAndFortranViewsKeepOuterStridesAndAppendCOrderAxes()
        {
            DType descriptor = np.dtype(new DTypeField[] { new("p", np.dtype(DType.Single, [3])), new("k", np.dtype(DType.Int16, [2, 2])) });
            using NDArray records = np.zeros(new Shape(2, 4), descriptor, order: 'F');
            using NDArray reversed = records["::-1, ::2"];
            using NDArray p = reversed["p"];
            using NDArray k = reversed["k"];
            CollectionAssert.AreEqual(new long[] { 2, 2, 3 }, p.shape);
            CollectionAssert.AreEqual(new long[] { -20, 80, 4 }, p.strides);
            CollectionAssert.AreEqual(new long[] { -20, 80, 4, 2 }, k.strides);
            Assert.IsFalse(p.flags.owndata);
            Assert.IsTrue(p.flags.writeable);
            Assert.AreEqual(DType.Single, p.dtype);
            Assert.AreEqual(DType.Int16, k.dtype);
            p[0, 1, 2] = 42f;
            using NDArray original = records["p"];
            using NDArray scalarRecord = records[1, 2];
            using NDArray scalarField = scalarRecord["p"];
            Assert.AreEqual(42f, original.GetAtIndex<float>(20));
            Assert.AreEqual(42f, scalarField.GetAtIndex<float>(2));
            scalarField[0] = -5f;
            CollectionAssert.AreEqual(new[] { -5f, 0f, 42f }, scalarField.ToArray<float>());
            records.__setitem__("k", new short[,] { { 1, 2 }, { 3, 4 } });
            CollectionAssert.AreEqual(new short[] { 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4 }, k.ToArray<short>());
            using NDArray finalRecord = records[1, 3];
            using NDArray finalField = finalRecord["k"];
            finalField[1, 1] = (short)-9;
            Assert.AreEqual((short)-9, finalField.GetAtIndex<short>(3));
        }

        [TestMethod]
        public void AlignableStridesPermitUnalignedBasesAndNestedOrEmptyShapes()
        {
            DType inner = np.dtype(DType.Single, [2]);
            DType nested = np.dtype(inner, [3]);
            DType empty = np.dtype(DType.Single, [0, 2]);
            DType descriptor = np.dtype(new DTypeField[] { new("a", nested, 1), new("z", empty, 25) }, itemsize: 28);
            Assert.AreEqual(descriptor, np.lib.format.descr_to_dtype(np.lib.format.dtype_to_descr(descriptor)));
            using NDArray records = np.zeros(3, descriptor);
            using NDArray field = records["a"];
            using NDArray zeroField = records["z"];
            CollectionAssert.AreEqual(new long[] { 3, 3, 2 }, field.shape);
            CollectionAssert.AreEqual(new long[] { 28, 8, 4 }, field.strides);
            Assert.IsFalse(field.flags.aligned);
            Assert.IsTrue(field.flags.writeable);
            field[2, 2, 1] = 7f;
            using NDArray record = records[2];
            using NDArray last = record["a"];
            Assert.AreEqual(7f, last.GetAtIndex<float>(5));
            CollectionAssert.AreEqual(new long[] { 3, 0, 2 }, zeroField.shape);
            Assert.IsFalse(zeroField.flags.owndata);
            DType packedType = np.dtype(new DTypeField[] { new("a", inner), new("tail", DType.Byte) });
            using NDArray packed = np.empty(2, packedType);
            using NDArray packedView = packed["a"];
            CollectionAssert.AreEqual(new long[] { 2, 2 }, packedView.shape);
            CollectionAssert.AreEqual(new long[] { 9, 4 }, packedView.strides);
            Assert.IsFalse(packedView.flags.aligned);
            Assert.IsTrue(np.shares_memory(packedView, packed));
            packed.SetAtIndex((new[] { 4.5f, -1f }, (byte)7), 1);
            Assert.AreEqual(-1f, packedView.GetAtIndex<float>(3));
            packedView[1, 1] = 3.5f;
            object[] packedRow = (object[])packed.GetAtIndex(1);
            using NDArray packedField = (NDArray)packedRow[0];
            CollectionAssert.AreEqual(new[] { 4.5f, 3.5f }, packedField.ToArray<float>());
            Assert.AreEqual((byte)7, packedRow[1]);

            using NDArray standalone = np.zeros(2, nested, order: 'F');
            CollectionAssert.AreEqual(new long[] { 2, 3, 2 }, standalone.shape);
            CollectionAssert.AreEqual(new long[] { 4, 8, 24 }, standalone.strides);
            Assert.AreEqual(DType.Single, standalone.dtype);
        }

        [TestMethod]
        public void BoxedRecordAssignmentBroadcastsSubarrayFieldsAndKeepsByteOrder()
        {
            DType descriptor = np.dtype(new DTypeField[]
            {
                new("k", np.dtype(DType.Int16, [2, 2])),
                new("foreign", np.dtype(np.dtype(">i2"), [2])),
            });
            using NDArray records = np.zeros(1, descriptor);
            records.SetAtIndex((new short[] { 4, -8 }, new short[] { 0x1234, 0x5678 }), 0);
            object[] row = (object[])records.GetAtIndex(0);
            using NDArray k = (NDArray)row[0];
            using NDArray foreign = (NDArray)row[1];
            CollectionAssert.AreEqual(new short[] { 4, -8, 4, -8 }, k.ToArray<short>());
            CollectionAssert.AreEqual(new short[] { 0x1234, 0x5678 }, foreign.ToArray<short>());
            CollectionAssert.AreEqual(new byte[] { 0x12, 0x34, 0x56, 0x78 }, records.tobytes()[8..]);
        }

        [TestMethod]
        public void BoxedTemporalSubarrayAssignmentKeepsTheFieldUnit()
        {
            DType day = np.dtype("M8[D]");
            DType descriptor = np.dtype(new DTypeField[] { new("days", np.dtype(day, [2])) });
            using NDArray records = np.empty(1, descriptor);
            using NDArray hours = np.array(new DateTime64Value[] { new(24), new(48) }, np.dtype("M8[h]"));
            records.SetAtIndex(new object[] { hours }, 0);
            using NDArray field = records["days"];
            Assert.AreEqual(day, field.dtype);
            Assert.AreEqual(1L, field.GetAtIndex<DateTime64Value>(0).Ticks);
            Assert.AreEqual(2L, field.GetAtIndex<DateTime64Value>(1).Ticks);
        }

        // NumPy 2.5.4 generated these files from a 2x2 Fortran-order array with fields
        // [(('position','p'), '<f4', (3,)), ('k','<i2',(2,2)), ('flag','u1')], align=True.
        private const string NumpyNpy =
            "k05VTVBZAQC2AHsnZGVzY3InOiBbKCgncG9zaXRpb24nLCAncCcpLCAnPGY0JywgKDMsKSksICgnaycsICc8aTInLCAoMiwgMikpLCAoJ2ZsYWcnLCAnfHUxJyksICgnJywgJ3xWMycpXSwgJ2ZvcnRyYW5fb3JkZXInOiBUcnVlLCAnc2hhcGUnOiAoMiwgMiksIH0gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAKAAAAPwAAwD8AACBAAAD///7//f8CAAAAAADQQAAA8EAAAAhB+P/3//b/9f8FAAAAAABgQAAAkEAAALBA/P/7//r/+f8DAAAAAAAYQQAAKEEAADhB9P/z//L/8f8HAAAA";
        private const string NumpyNpz =
            "UEsDBC0AAAAIAAAAIQAyhcE3//////////8KABQAc2FtcGxlLm5weQEAEAAgAQAAAAAAAM8AAAAAAAAAm+wX6hsQyciwjaFaPSW1OLlI3UohWkNDvSC/OLMkMz9PXUdBvUBdE0japJkAORrGOppAnoZ6NkjGJtMIJGako2AEEU3LSUwHSdSUGqqDBcCcMGN1zVggIy2/qKQoMS8+vyglFWRRSFFpKlC4OCOxIBXIhZijo1CrQDTgYmBgsGdgOADECg4MDP////v/9z8TAwhcAPI/ADGH44//3/9/+//1PytYPAEoNgGINzj8+f/7/6//P/8zg8UlHBkYNIDYwvHL/8//P/3/+J8dKAoAUEsBAi0ALQAAAAgAAAAhADKFwTfPAAAAIAEAAAoAAAAAAAAAAAAAAIABAAAAAHNhbXBsZS5ucHlQSwUGAAAAAAEAAQA4AAAACwEAAAAA";

        [TestMethod]
        [TestCategory("NpyOracle")]
        public void NpyAndCompressedNpzMatchNumpyFieldsAndNpyBytes()
        {
            byte[] reference = Convert.FromBase64String(NumpyNpy);
            using MemoryStream input = new(reference);
            using NDArray records = np.load_npy(input);
            AssertOracleFields(records);
            using MemoryStream output = new();
            np.save(output, records);
            CollectionAssert.AreEqual(reference, output.ToArray());

            using MemoryStream archive = new(Convert.FromBase64String(NumpyNpz));
            using NpzFile opened = np.load_npz(archive);
            using NDArray member = opened["sample"];
            AssertOracleFields(member);
            using MemoryStream saved = new();
            np.savez_compressed(saved, new Dictionary<string, NDArray> { ["sample"] = member });
            saved.Position = 0;
            using NpzFile replay = np.load_npz(saved);
            using NDArray restored = replay["sample"];
            AssertOracleFields(restored);
        }

        private static void AssertOracleFields(NDArray records)
        {
            Assert.IsTrue(records.flags.f_contiguous);
            Assert.AreEqual(24, records.itemsize);
            using NDArray p = records["position"];
            using NDArray k = records["k"];
            CollectionAssert.AreEqual(new long[] { 24, 48, 4 }, p.strides);
            CollectionAssert.AreEqual(new long[] { 24, 48, 4, 2 }, k.strides);
            CollectionAssert.AreEqual(new[] { 0.5f, 1.5f, 2.5f, 3.5f, 4.5f, 5.5f, 6.5f, 7.5f, 8.5f, 9.5f, 10.5f, 11.5f }, p.ToArray<float>());
            CollectionAssert.AreEqual(new short[] { 0, -1, -2, -3, -4, -5, -6, -7, -8, -9, -10, -11, -12, -13, -14, -15 }, k.ToArray<short>());
        }

        [TestMethod]
        [TestCategory("NpyOracle")]
        public void MappedFieldRetainsBackingStorageAndReadOnlyMode()
        {
            string path = Path.Combine(Path.GetTempPath(), $"numsharp-subarray-{Guid.NewGuid():N}.npy");
            try
            {
                File.WriteAllBytes(path, Convert.FromBase64String(NumpyNpy));
                using (NDArray mapped = (NDArray)np.load(path, mmap_mode: "r+"))
                using (NDArray independent = mapped["p"])
                {
                    Assert.IsInstanceOfType(independent, typeof(NDMemmap));
                    mapped.Dispose();
                    independent[1, 1, 2] = -28f;
                    ((NDMemmap)independent).flush();
                    using NDArray tail = independent["1, 1, :"];
                    CollectionAssert.AreEqual(new float[] { 9.5f, 10.5f, -28f }, tail.ToArray<float>());
                }
                using NDArray reopened = (NDArray)np.load(path, mmap_mode: "r");
                using NDArray readonlyField = reopened["p"];
                Assert.IsFalse(readonlyField.flags.writeable);
                Assert.AreEqual(-28f, readonlyField.GetAtIndex<float>(11));
                Assert.ThrowsExactly<ValueError>(() => readonlyField[1, 1, 2] = 9f);
            }
            finally
            {
                File.Delete(path);
            }
        }
    }
}
