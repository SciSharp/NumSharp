using System;
using System.Collections.Generic;
using NumSharp.Backends;

namespace NumSharp.Tests.IO
{
    [TestClass]
    public sealed class GenFromTxtRecordTests
    {
        [TestMethod]
        public void CommentedHeaderInfersMixedFieldsAndKeepsTheFieldMask()
        {
            using NDScope scope = NDScope.Open();
            NDMaskedArray records = (NDMaskedArray)np.genfromtxt(
                new[] { "# A Name,Values,flag\n", "12,1.5,True\n", "9,,False\n" }, dtype: null,
                delimiter: ",", names: true, usemask: true);
            NDArray data = records.data;
            NDArray mask = records.mask;
            CollectionAssert.AreEqual(new[] { "A_Name", "Values", "flag" }, data.dtype.names);
            Assert.AreEqual(np.dtype("i8"), data.dtype.__getitem__("A_Name"));
            Assert.AreEqual(np.dtype("f8"), data.dtype.__getitem__("Values"));
            Assert.AreEqual(np.dtype("?"), data.dtype.__getitem__("flag"));
            CollectionAssert.AreEqual(new object[] { false, true, false }, (object[])mask.GetAtIndex(1));
            object[] rows = (object[])records.tolist();
            CollectionAssert.AreEqual(new object[] { 12L, 1.5, true }, (object[])rows[0]);
            CollectionAssert.AreEqual(new object[] { 9L, null, false }, (object[])rows[1]);
        }

        [TestMethod]
        public void SelectedColumnNamesDriveTypedFillsAndFieldOrder()
        {
            using NDScope scope = NDScope.Open();
            NDMaskedArray records = (NDMaskedArray)np.genfromtxt(
                new[] { "id,cost,name\n", "12,1.5,abc\n", "9,,aa\n" }, dtype: null, delimiter: ",",
                names: true, usecols: new[] { "name", "cost" }, filling_values: new Dictionary<string, object> { ["cost"] = -1 }, usemask: true);
            NDArray data = records.data;
            CollectionAssert.AreEqual(new[] { "name", "cost" }, data.dtype.names);
            Assert.AreEqual(np.dtype("U3"), data.dtype.__getitem__("name"));
            CollectionAssert.AreEqual(new object[] { "aa", -1d }, (object[])data.GetAtIndex(1));
            CollectionAssert.AreEqual(new object[] { false, true }, (object[])records.mask.GetAtIndex(1));
        }

        [TestMethod]
        public void ExplicitComplex64ColumnsRetainBothComponents()
        {
            using NDArray values = (NDArray)np.genfromtxt(new[] { "1+2j", "3+4j" }, dtype: "c8", loose: false);
            Assert.AreSame(DType.Complex64, values.dtype);
            CollectionAssert.AreEqual(Convert.FromHexString("0000803F000000400000404000008040"), values.tobytes());

            using NDArray records = (NDArray)np.genfromtxt(new[] { "1,1+2j", "2,3+4j" },
                dtype: "i4,c8", delimiter: ",", loose: false);
            Assert.AreSame(DType.Complex64, records.dtype.fields["f1"].Item1);
            CollectionAssert.AreEqual(Convert.FromHexString("010000000000803F00000040020000000000404000008040"), records.tobytes());
        }

        [TestMethod]
        public void HeterogeneousInferenceWithoutNamesUsesNumPyDefaultNames()
        {
            using NDArray result = (NDArray)np.genfromtxt(new[] { "3,4.3,a\n", "-2,-0.2,abc\n" }, dtype: null, delimiter: ",");
            CollectionAssert.AreEqual(new[] { "f0", "f1", "f2" }, result.dtype.names);
            CollectionAssert.AreEqual(new object[] { -2L, -0.2, "abc" }, (object[])result.GetAtIndex(1));
        }

        [TestMethod]
        public void ValidatesExistingFieldNamesWithoutMutatingTheSuppliedDescriptor()
        {
            DType original = np.dtype(new DTypeField[] { new("first name", "i4"), new("file", "f8") });
            using NDArray records = (NDArray)np.genfromtxt(new[] { "1,2" }, dtype: original, delimiter: ",");
            CollectionAssert.AreEqual(new[] { "first_name", "file_" }, records.dtype.names);
            CollectionAssert.AreEqual(new[] { "first name", "file" }, original.names);
        }

        [TestMethod]
        public void StructuredUnpackSelectsAndReturnsTheColumnsAtTheRequestedRank()
        {
            using NDScope scope = NDScope.Open();
            DType dtype = np.dtype(new DTypeField[] { new("a", "i1"), new("b", "f8"), new("c", "U1") });
            NDArray[] fields = (NDArray[])np.genfromtxt(new[] { "1,2,3\n", "4,5,6\n" }, dtype, delimiter: ",",
                usecols: new[] { "c", "a" }, names: "a,b,c", unpack: true);
            CollectionAssert.AreEqual(new object[] { "3", "6" }, (List<object>)fields[0].tolist());
            CollectionAssert.AreEqual(new sbyte[] { 1, 4 }, fields[1].ToArray<sbyte>());
            DType simple = np.dtype(new DTypeField[] { new("a", "i1"), new("b", ">f8") });
            NDArray single = (NDArray)np.genfromtxt(new[] { "1,2.5\n" }, simple, delimiter: ",", ndmin: 2);
            CollectionAssert.AreEqual(new long[] { 1, 1 }, single.shape);
            Assert.AreEqual(simple, single.dtype);
            CollectionAssert.AreEqual(new object[] { (sbyte)1, 2.5 }, (object[])single.GetAtIndex(0));
        }

        [TestMethod]
        public void NamedConvertersPreserveTheirColumnOrderAndUnsizedTextWidth()
        {
            List<string> calls = new();
            Dictionary<string, Func<string, object>> converters = new()
            {
                ["label"] = text => { calls.Add(text); return text + "-ok"; },
            };
            using NDArray records = (NDArray)np.genfromtxt(new[] { "2,a", "4,abcd" }, dtype: null, delimiter: ",",
                converters: converters, names: "id,label");
            Assert.AreEqual(np.dtype("U7"), records.dtype.__getitem__("label"));
            CollectionAssert.AreEqual(new object[] { 4L, "abcd-ok" }, (object[])records.GetAtIndex(1));
            CollectionAssert.AreEqual(new[] { "a", "a", "abcd", "a", "abcd" }, calls);

            calls.Clear();
            using NDArray headerRecords = (NDArray)np.genfromtxt(new[] { "id,label", "2,a", "4,abcd" }, dtype: null,
                delimiter: ",", converters: converters, names: true);
            Assert.AreEqual(np.dtype("U7"), headerRecords.dtype.__getitem__("label"));
            CollectionAssert.AreEqual(new[] { "1", "a", "abcd", "a", "abcd" }, calls);
        }
    }
}
