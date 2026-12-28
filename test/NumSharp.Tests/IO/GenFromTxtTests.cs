using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text;
using NumSharp.Backends;

namespace NumSharp.Tests.IO
{
    [TestClass]
    public class GenFromTxtTests
    {
        [TestMethod]
        public void ConverterProbeAndConversionsFollowNumPyOrder()
        {
            using StringReader reader = new StringReader("1,2\n3,4\n5,6");
            List<string> calls = new List<string>();
            Dictionary<int, Func<string, object>> converters = new Dictionary<int, Func<string, object>>
            {
                [1] = text => Convert("b", text),
                [0] = text => Convert("a", text)
            };
            using NDArray result = (NDArray)np.genfromtxt(reader, delimiter: ",", converters: converters, skip_footer: 1);
            CollectionAssert.AreEqual(new[] { "b:2", "a:1", "a:1", "a:3", "b:2", "b:4" }, calls);
            CollectionAssert.AreEqual(new[] { 1d, 2d, 3d, 4d }, result.ToArray<double>());
            Assert.AreEqual(-1, reader.Read());

            object Convert(string name, string text)
            {
                calls.Add(name + ":" + text);
                return double.Parse(text, CultureInfo.InvariantCulture);
            }
        }

        [TestMethod]
        public void FixedWidthsCountCodePointsAndKeepMaskedText()
        {
            using NDScope scope = NDScope.Open();
            string[] text = { "ä  🤍", "b  éé" };
            foreach (string dtype in new[] { "U", "T" })
            {
                NDMaskedArray result = (NDMaskedArray)np.genfromtxt(text, dtype, delimiter: new[] { 1, 2, 1 }, usemask: true);
                NDArray data = result.data;
                Assert.AreEqual("🤍", (string)data.GetAtIndex(2));
                Assert.AreEqual("  ", (string)data.GetAtIndex(1));
                Assert.AreEqual("é", (string)data.GetAtIndex(5));
                CollectionAssert.AreEqual(new[] { false, true, false, false, true, false }, result.mask.ToArray<bool>());
                Assert.IsFalse(result.sharedmask);
                if (dtype == "U")
                    Assert.AreEqual(8, data.itemsize);
            }
            NDArray bytes = (NDArray)np.genfromtxt(text, dtype: "S3", delimiter: new[] { 1, 2, 1 });
            CollectionAssert.AreEqual(new byte[] { 228 }, (byte[])bytes.GetAtIndex(0));
            CollectionAssert.AreEqual(new byte[] { 63, 63, 63 }, (byte[])bytes.GetAtIndex(2));
            Assert.AreEqual("Cannot convert string '🤍'", Assert.ThrowsExactly<ValueError>(() =>
                np.genfromtxt(text, dtype: "S3", delimiter: new[] { 1, 2, 1 }, loose: false)).Message);
        }

        [TestMethod]
        public void InferenceRechecksPreviouslyAcceptedFieldsAfterUpgrade()
        {
            using NDArray result = (NDArray)np.genfromtxt(new[] { "True,False", "1,0" }, dtype: null, delimiter: ",");
            Assert.AreEqual("<U5", result.dtype.str);
            Assert.AreEqual("True", (string)result.GetAtIndex(0));
            Assert.AreEqual("False", (string)result.GetAtIndex(1));
            Assert.AreEqual("1", (string)result.GetAtIndex(2));
            Assert.AreEqual("0", (string)result.GetAtIndex(3));
        }

        [TestMethod]
        public void BytesEncodingNarrowsInferredUnicodeOnlyWhenAllFieldsFit()
        {
            using NDArray latin = (NDArray)np.genfromtxt(new[] { "é ä", "a b" }, dtype: null, encoding: "bytes");
            Assert.AreEqual("|S1", latin.dtype.str);
            CollectionAssert.AreEqual(new byte[] { 233 }, (byte[])latin.GetAtIndex(0));
            using NDArray unicode = (NDArray)np.genfromtxt(new[] { "é 甲", "a b" }, dtype: null, encoding: "bytes");
            Assert.AreEqual("<U1", unicode.dtype.str);
            Assert.AreEqual("甲", (string)unicode.GetAtIndex(1));
            using NDArray missing = (NDArray)np.genfromtxt(new[] { "NA,a", "NA,b" }, dtype: null, encoding: "bytes",
                delimiter: ",", missing_values: "NA");
            Assert.AreEqual("|S5", missing.dtype.str);
            CollectionAssert.AreEqual(Encoding.ASCII.GetBytes("False"), (byte[])missing.GetAtIndex(0));
            Assert.AreEqual("max() iterable argument is empty", Assert.ThrowsExactly<ValueError>(() =>
                np.genfromtxt(new[] { "a" }, dtype: null, skip_footer: 1)).Message);
        }

        [TestMethod]
        public void LockedInferenceReplaysTheFailingConverterColumn()
        {
            List<string> calls = new List<string>();
            Dictionary<int, Func<string, object>> converters = new Dictionary<int, Func<string, object>>
            {
                [0] = text =>
                {
                    calls.Add(text);
                    return long.Parse(text, CultureInfo.InvariantCulture);
                }
            };
            ConverterError error = Assert.ThrowsExactly<ConverterError>(() =>
                np.genfromtxt(new[] { "1", "bad", "2" }, dtype: null, converters: converters));
            Assert.AreEqual("Converter #0 is locked and cannot be upgraded: (occurred line #2 for value 'bad')", error.Message);
            CollectionAssert.AreEqual(new[] { "1", "1", "bad", "1", "bad" }, calls);
        }

        [TestMethod]
        public void ChangedConverterTypeRemainsHomogeneousForOneColumn()
        {
            Dictionary<int, Func<string, object>> converters = new Dictionary<int, Func<string, object>>
            {
                [0] = text => double.Parse(text, CultureInfo.InvariantCulture) + 0.5,
                [1] = text => double.Parse(text, CultureInfo.InvariantCulture) + 0.5
            };
            Assert.ThrowsExactly<NotSupportedException>(() =>
                np.genfromtxt(new[] { "1,2", "3,4" }, dtype: "int64", delimiter: ",", converters: converters));
            converters.Remove(1);
            using NDArray values = (NDArray)np.genfromtxt(new[] { "1", "3" }, dtype: "int64", converters: converters);
            Assert.AreEqual(NPTypeCode.Double, values.typecode);
            CollectionAssert.AreEqual(new[] { 1.5, 3.5 }, values.ToArray<double>());
        }

        [TestMethod]
        public void ImportsCompressedPathsAndLeavesOpenStreamsOwnedByCaller()
        {
            string path = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N") + ".gz");
            try
            {
                using (FileStream file = File.Create(path))
                using (System.IO.Compression.GZipStream gzip = new System.IO.Compression.GZipStream(file, System.IO.Compression.CompressionMode.Compress))
                using (StreamWriter writer = new StreamWriter(gzip))
                    writer.Write("1;2\n;3\n");
                using NDArray fromPath = (NDArray)np.genfromtxt(new FileInfo(path), delimiter: ";", filling_values: 5);
                using MemoryStream source = new MemoryStream(Encoding.ASCII.GetBytes("ignore\n1;2\n;3\n"));
                using NDArray fromStream = (NDArray)np.genfromtxt(source, delimiter: ";", filling_values: 5, skip_header: 1);
                Assert.IsTrue(source.CanRead);
                CollectionAssert.AreEqual(new[] { 1d, 2d, 5d, 3d }, fromPath.ToArray<double>());
                CollectionAssert.AreEqual(fromPath.ToArray<double>(), fromStream.ToArray<double>());
            }
            finally
            {
                File.Delete(path);
            }
        }
    }
}
