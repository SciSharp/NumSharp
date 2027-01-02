using System;
using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;
using NumSharp.Interop;

namespace NumSharp.Tests
{
    [TestClass]
    public sealed class ArrayExchangeTests
    {
        [TestMethod]
        public void NamespaceResolvesTheStaticFacade()
        {
            using NDArray input = np.zeros(new Shape(2, 3));
            Type facade = input.__array_namespace__(api_version: "2024.12");
            Assert.AreSame(typeof(np), facade);
            MethodInfo ndim = facade.GetMethod(nameof(np.ndim), [typeof(NDArray)]);
            Assert.IsNotNull(ndim);
            Assert.AreEqual(2, ndim.Invoke(null, [input]));
        }

        [TestMethod]
        public void ReversedPackedFieldKeepsStorageAndReportsExactByteStrides()
        {
            DType dtype = np.dtype([new DTypeField("tag", DType.Byte), new DTypeField("value", DType.Int32)]);
            using NDArray records = np.zeros(3, dtype);
            using NDArray field = records["value"];
            field[2] = 87;
            using NDArray reverse = field["::-1"];
            using NDArrayInterface contract = reverse.__array_interface__;
            using NDArrayStruct structure = reverse.__array_struct__;
            records.Dispose();
            field.Dispose();
            reverse.Dispose();

            CollectionAssert.AreEqual(new long[] { 3 }, contract.shape);
            CollectionAssert.AreEqual(new long[] { -5 }, contract.strides);
            Assert.AreEqual(0x600, structure.flags);
            Assert.AreEqual(87, Marshal.ReadInt32(contract.data.pointer));
            Assert.AreEqual(contract.data.pointer, structure.data);
            contract.Dispose();
            Assert.ThrowsExactly<ObjectDisposedException>(() => _ = contract.data);
            Assert.AreEqual(87, Marshal.ReadInt32(structure.data));
        }

        [TestMethod]
        public void PackedStructuredTruthUsesTheLogicalDataAddress()
        {
            DType nested = np.dtype([new DTypeField("value", DType.Int16)]);
            DType dtype = np.dtype([new DTypeField("tag", DType.Byte), new DTypeField("nested", nested)]);
            using NDArray records = np.zeros(2, dtype);
            using NDArray field = records["nested"];
            using NDArray first = field[":1"];
            using NDArray tail = field["1:"];
            using NDArray value = field["value"];
            value.SetAtIndex((short)8, 1);

            Assert.IsTrue(field.Storage.UsesByteStrides);
            Assert.IsFalse((bool)first);
            Assert.IsTrue((bool)tail);
        }

        [TestMethod]
        public void StructuredScalarSetItemDoesNotOverwritePadding()
        {
            DType dtype = np.dtype([new DTypeField("x", DType.Byte, 0), new DTypeField("y", DType.Byte, 2)], itemsize: 4);
            using NDArray rows = np.ndarray(Shape.Vector(2), dtype, new byte[] { 90, 90, 90, 90, 90, 90, 90, 90 });
            using NDArray records = np.rec.array(rows, copy: false);
            Assert.IsTrue(np.shares_memory(rows, records));

            rows.__setitem__(0, 7);
            records.__setitem__(1, (8, 9));

            Assert.AreEqual("075A075A085A095A", Convert.ToHexString(rows.tobytes()));
        }

        [TestMethod]
        public void ReadOnlyMappedExportSurvivesDisposalOfTheOriginalWrapper()
        {
            string path = Path.GetTempFileName();
            try
            {
                using (NDArray cells = np.array(new[] { 4, 9, 16 }))
                    File.WriteAllBytes(path, cells.tobytes());
                using NDMemmap mapping = np.memmap(path, DType.Int32, mode: "r", shape: Shape.Vector(3));
                using NDArrayStruct structure = mapping.__array_struct__;
                mapping.Dispose();
                Assert.AreEqual(0x303, structure.flags);
                Assert.AreEqual(16, Marshal.ReadInt32(structure.data, 8));
            }
            finally
            {
                File.Delete(path);
            }
        }
    }
}
