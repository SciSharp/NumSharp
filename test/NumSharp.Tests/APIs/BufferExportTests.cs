using System;
using System.Runtime.CompilerServices;

namespace NumSharp.Tests.APIs
{
    [TestClass]
    public class BufferExportTests
    {
        [TestMethod]
        public void Data_KeepsItsLayoutAndAllocationAfterExporterDisposal()
        {
            using NDArray source = np.arange(6, dtype: DType.Int16).reshape(2, 3);
            using np.MemoryView view = source.data;
            source.shape = [6];
            CollectionAssert.AreEqual(new long[] { 2, 3 }, view.shape);
            CollectionAssert.AreEqual(new long[] { 6, 2 }, view.strides);
            source.Dispose();

            using NDArray array = np.asarray(view);
            using NDArray flat = np.frombuffer(view, DType.Int16);
            Assert.AreEqual("000001000200030004000500", view.hex());
            view.Dispose();
            Assert.AreEqual("operation forbidden on released memoryview object",
                Assert.ThrowsException<ValueError>(() => _ = view.Address).Message);

            array.SetValue((short)88, 1, 2);
            Assert.AreEqual((short)88, flat.GetAtIndex<short>(5));
        }

        [TestMethod]
        public void SwappedAndUnalignedExportsCopyOnlyTheSelectedBytes()
        {
            using NDArray packed = np.ndarray(new Shape(2), DType.Int16, buffer: new byte[] { 0, 1, 2, 3, 4 },
                offset: 1, strides: [2]);
            using np.MemoryView native = packed.__buffer__(BufferFlags.FullReadOnly);
            Assert.AreEqual("=h", native.format);
            Assert.AreEqual("01020304", native.hex());

            DType dtype = np.dtype([new DTypeField("value", np.dtype(">i2"))]);
            using NDArray records = np.zeros(4, dtype);
            using NDArray swapped = records["value"];
            for (short value = 1; value <= 4; value++)
                swapped.SetAtIndex(value, value - 1);
            using NDArray reversed = swapped["::-2"];
            using np.MemoryView view = reversed.data;
            Assert.AreEqual(">h", view.format);
            Assert.AreEqual("00040002", view.hex());
            Assert.AreEqual("memoryview: unsupported format >h",
                Assert.ThrowsException<NotImplementedError>(() => _ = view[0]).Message);
        }

        [TestMethod]
        public void StringDTypeRefusesRawAndFormattedRequests()
        {
            using NDArray text = np.array(new[] { "reference-backed string" }, dtype: np.dtypes.StringDType());
            foreach (BufferFlags flag in new[] { BufferFlags.Simple, BufferFlags.FullReadOnly })
                Assert.AreEqual("cannot include dtype 'numpy.dtypes.StringDType' in a buffer",
                    Assert.ThrowsException<ValueError>(() => text.__buffer__(flag)).Message);
        }

        [TestMethod]
        public void CastAndSliceOwnAViewAfterTheirParentsRelease()
        {
            using NDArray bytes = np.arange(8, dtype: DType.Byte);
            using np.MemoryView parent = bytes.data;
            using np.MemoryView words = parent.cast("@h", [2, 2]);
            using np.MemoryView child = words.slice("1:");
            parent.release();
            words.release();
            Assert.AreEqual("04050607", child.hex());
            child[0, 1] = (short)0x1234;
            Assert.AreEqual((byte)0x34, bytes.GetAtIndex<byte>(6));
            Assert.AreEqual((byte)0x12, bytes.GetAtIndex<byte>(7));

            using np.MemoryView raw = bytes.data;
            using np.MemoryView chars = raw.cast("c");
            CollectionAssert.AreEqual(new byte[] { 0 }, (byte[])chars[0]);
            chars[0] = new byte[] { 123 };
            Assert.AreEqual((byte)123, bytes.GetAtIndex<byte>(0));
        }

        [TestMethod]
        public void DerivedViewSurvivesADiscardedParentAndDisposedExporter()
        {
            using NDArray source = np.arange(4, dtype: DType.Int16);
            using np.MemoryView child = ViewWithoutParent(source);
            source.Dispose();
            GC.Collect();
            GC.WaitForPendingFinalizers();
            Assert.AreEqual("010002000300", child.hex());
        }

        [TestMethod]
        public void IndexedStoresValidatePythonScalarTypesAndRangesBeforeWriting()
        {
            using NDArray narrow = np.zeros(3, DType.SByte);
            using np.MemoryView signed = narrow.data;
            Assert.AreEqual("memoryview: invalid value for format 'b'",
                Assert.ThrowsException<ValueError>(() => signed[0] = 128).Message);
            Assert.AreEqual("memoryview: invalid type for format 'b'",
                Assert.ThrowsException<TypeError>(() => signed[1] = 1.25).Message);
            Assert.ThrowsException<TypeError>(() => signed[2] = "3");
            CollectionAssert.AreEqual(new sbyte[] { 0, 0, 0 }, narrow.ToArray<sbyte>());
            signed[0] = -128;
            Assert.AreEqual((sbyte)-128, narrow.GetAtIndex<sbyte>(0));

            using NDArray bytes = np.zeros(1, DType.Byte);
            using np.MemoryView unsigned = bytes.data;
            using np.MemoryView raw = bytes.__buffer__(BufferFlags.Strides);
            Assert.ThrowsException<ValueError>(() => unsigned[0] = -1);
            Assert.ThrowsException<TypeError>(() => raw[0] = "3");
            Assert.AreEqual((byte)0, bytes.GetAtIndex<byte>(0));
            raw[0] = 255;
            Assert.AreEqual((byte)255, bytes.GetAtIndex<byte>(0));

            using NDArray real = np.zeros(1, DType.Single);
            using np.MemoryView floats = real.data;
            Assert.ThrowsException<TypeError>(() => floats[0] = "3");
            floats[0] = 1e40;
            Assert.AreEqual(float.PositiveInfinity, real.GetAtIndex<float>(0));

            using NDArray truth = np.zeros(1, DType.Boolean);
            using np.MemoryView booleans = truth.data;
            booleans[0] = "x";
            Assert.IsTrue(truth.GetAtIndex<bool>(0));
            booleans[0] = null;
            Assert.IsFalse(truth.GetAtIndex<bool>(0));
            booleans[0] = default(Complex64);
            Assert.IsFalse(truth.GetAtIndex<bool>(0));
            floats[0] = new Complex64(2, 1);
            Assert.AreEqual(2f, real.GetAtIndex<float>(0));
            using NDArray explicitComplex = np.array(new System.Numerics.Complex(2, 1));
            Assert.ThrowsException<TypeError>(() => floats[0] = explicitComplex);

            using np.MemoryView characters = bytes.data.cast("c");
            Assert.AreEqual("memoryview: invalid value for format 'c'",
                Assert.ThrowsException<ValueError>(() => characters[0] = new byte[2]).Message);
            Assert.ThrowsException<IndexOutOfRangeException>(() => characters[2] = new byte[2]);
            Assert.ThrowsException<IndexOutOfRangeException>(() => raw[2] = "3");

            using NDArray pointerBytes = np.zeros(IntPtr.Size, DType.Byte);
            using np.MemoryView pointer = pointerBytes.data.cast("P");
            pointer[0] = -1;
            Assert.AreEqual(new string('f', 2 * IntPtr.Size), pointer.hex());
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        private static np.MemoryView ViewWithoutParent(NDArray source) => source.data.slice("1:");

        [TestMethod]
        public void ListsAnEmptySimpleExportAndACharacterView()
        {
            using NDArray empty = np.zeros(0, DType.Int16);
            using np.MemoryView simple = empty.__buffer__(BufferFlags.Simple);
            Assert.AreEqual((byte)0, simple.tolist());

            using NDArray bytes = np.array(new byte[] { 97, 98 });
            using np.MemoryView root = bytes.data;
            using np.MemoryView characters = root.cast("c");
            object[] values = (object[])characters.tolist();
            CollectionAssert.AreEqual(new byte[] { 97 }, (byte[])values[0]);
            CollectionAssert.AreEqual(new byte[] { 98 }, (byte[])values[1]);
            using System.Collections.Generic.IEnumerator<object> iterator = characters.GetEnumerator();
            Assert.IsTrue(iterator.MoveNext());
            CollectionAssert.AreEqual(new byte[] { 97 }, (byte[])iterator.Current);
        }

        [TestMethod]
        public void ReadonlyProjectionListsAndIteratesWithoutDependingOnItsParent()
        {
            using NDArray source = np.array(new short[,] { { 1, 2 }, { 3, 4 } });
            using NDArray reverse = source.T["::-1"];
            using np.MemoryView parent = reverse.data;
            using np.MemoryView readonlyView = parent.toreadonly();
            parent.release();
            reverse.Dispose();
            source.SetValue((short)8, 1, 1);
            object[] rows = (object[])readonlyView.tolist();
            CollectionAssert.AreEqual(new object[] { (short)2, (short)8 }, (object[])rows[0]);
            CollectionAssert.AreEqual(new object[] { (short)1, (short)3 }, (object[])rows[1]);
            Assert.ThrowsException<NotImplementedError>(() => readonlyView.GetEnumerator());
            Assert.ThrowsException<InvalidOperationException>(() => readonlyView[0, 0] = (short)6);

            using NDArray words = np.arange(3, dtype: DType.Int16);
            using np.MemoryView root = words.data;
            using np.MemoryView descending = root.slice("::-1");
            using System.Collections.Generic.IEnumerator<object> iterator = descending.GetEnumerator();
            for (short expected = 2; expected >= 0; expected--)
            {
                Assert.IsTrue(iterator.MoveNext());
                Assert.AreEqual(expected, iterator.Current);
            }
            Assert.IsFalse(iterator.MoveNext());
        }
    }
}
