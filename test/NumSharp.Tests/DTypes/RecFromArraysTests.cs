using System;

namespace NumSharp.Tests.DTypes
{
    [TestClass]
    public sealed class RecFromArraysTests
    {
        [TestMethod]
        public void MixedColumnsPreserveViewsAndNamesButOwnTheResult()
        {
            using NDArray values = np.array(new int[,] { { 1, 2 }, { 3, 4 } });
            using NDArray numbers = values.T;
            using NDArray strings = np.array(new string[,] { { "ab", "é" }, { "xy", "z" } }, np.dtype("U2"));
            using NDRecArray records = np.rec.fromarrays(new object[] { numbers, strings }, names: " n, word ",
                titles: new[] { "id" }, aligned: true);
            CollectionAssert.AreEqual(new[] { "n", "word" }, records.dtype.names);
            Assert.IsFalse(records.dtype.isalignedstruct);
            Assert.AreEqual(0, records.dtype.fields["id"].Item2);
            CollectionAssert.AreEqual(new object[] { 3, "é" }, (object[])records.GetAtIndex(1));
            CollectionAssert.AreEqual(new object[] { 2, "xy" }, (object[])records.GetAtIndex(2));
            values.SetAtIndex(111, 2);
            CollectionAssert.AreEqual(new object[] { 3, "é" }, (object[])records.GetAtIndex(1));
            using NDArray ids = records.field("id");
            Assert.AreEqual(2, ids.GetAtIndex(2));
        }

        [TestMethod]
        public void FormatsRenameAndCastColumnsIntoTheRequestedByteOrder()
        {
            using NDArray decimals = np.array(new[] { 12.7, -2.9 });
            using NDRecArray records = np.rec.fromarrays(new object[] { decimals, new[] { 2, 3 } },
                formats: new[] { "i4", "f8" }, names: new[] { "left" }, aligned: true, byteorder: "big");
            Assert.AreEqual(np.dtype(">i4"), records.dtype.__getitem__("left"));
            Assert.AreEqual(np.dtype(">f8"), records.dtype.__getitem__("f1"));
            Assert.AreEqual(8, records.dtype.fields["f1"].Item2);
            CollectionAssert.AreEqual(new object[] { 12, 2.0 }, (object[])records.GetAtIndex(0));
            CollectionAssert.AreEqual(new object[] { -2, 3.0 }, (object[])records.GetAtIndex(1));
        }

        [TestMethod]
        public void ColumnShapesMustAgreeExactly()
        {
            ValueError error = Assert.ThrowsExactly<ValueError>(() => np.rec.fromarrays(new object[] { new[] { 1, 2 }, new[] { 3 } }));
            Assert.AreEqual("array-shape mismatch in array 1 (\"f1\")", error.Message);
            Assert.ThrowsExactly<IndexError>(() => np.rec.fromarrays(Array.Empty<object>()));
        }
    }
}
