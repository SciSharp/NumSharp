using System;
using System.IO;
using NumSharp.IO;

namespace NumSharp.Tests.IO
{
    /// <summary>
    /// Tests for .npy format version handling (v1.0, v2.0, v3.0).
    /// </summary>
    [TestClass]
    public class NpyFormatVersionTests
    {
        private const string TestDir = "test_compat";

        [TestMethod]
        public void ParseVersion2_LargeHeader()
        {
            string path = Path.Combine(TestDir, "version2_large_header.npy");
            Assert.IsTrue(File.Exists(path), $"Missing NumPy fixture at {Path.GetFullPath(path)}.");

            using FileStream stream = File.OpenRead(path);
            NpyFormat.FormatVersion version = NpyFormat.ReadMagic(stream);
            Assert.AreEqual(2, version.Major);
            Assert.AreEqual(0, version.Minor);

            NpyFormat.HeaderData header = NpyFormat.ReadArrayHeader(stream, version, maxHeaderSize: 100000);
            CollectionAssert.AreEqual(new long[] { 1 }, header.Shape);
            Assert.IsFalse(header.FortranOrder);
            Assert.AreEqual(32000, header.Dtype.FileItemSize);
            string[] names = header.Dtype.Descr.names;
            Assert.AreEqual(4000, names.Length);
            Assert.AreEqual("field_0000", names[0]);
            Assert.AreEqual("field_3999", names[^1]);
        }

        [TestMethod]
        public void ParseVersion3_UnicodeFieldNames()
        {
            string path = Path.Combine(TestDir, "version3_unicode.npy");
            Assert.IsTrue(File.Exists(path), $"Missing NumPy fixture at {Path.GetFullPath(path)}.");

            using FileStream stream = File.OpenRead(path);
            NpyFormat.FormatVersion version = NpyFormat.ReadMagic(stream);
            Assert.AreEqual(3, version.Major);
            Assert.AreEqual(0, version.Minor);

            NpyFormat.HeaderData header = NpyFormat.ReadArrayHeader(stream, version, maxHeaderSize: 10000);
            CollectionAssert.AreEqual(new long[] { 1 }, header.Shape);
            Assert.IsFalse(header.FortranOrder);
            Assert.AreEqual(32, header.Dtype.FileItemSize);
            CollectionAssert.AreEqual(new[] { "données", "数据", "данные", "δεδομένα" }, header.Dtype.Descr.names);
        }

        [TestMethod]
        public void Version1_SimpleArray_RoundTrip()
        {
            // Verify we write version 1.0 by default for simple arrays
            var arr = np.arange(100);

            using var ms = new MemoryStream();
            np.save(ms, arr);

            ms.Position = 0;
            var version = NpyFormat.ReadMagic(ms);

            Assert.AreEqual(1, version.Major, "Simple arrays should use version 1.0");
            Assert.AreEqual(0, version.Minor);

            // Verify round-trip
            ms.Position = 0;
            var loaded = np.load_npy(ms);
            Assert.IsTrue(np.array_equal(arr, loaded));
        }

        [TestMethod]
        public void HeaderAlignment_Is64Bytes()
        {
            var arr = np.arange(10);

            using var ms = new MemoryStream();
            np.save(ms, arr);

            // Data should start at a 64-byte aligned offset
            var bytes = ms.ToArray();

            // Find where the header ends (newline before data)
            int headerEnd = Array.LastIndexOf(bytes, (byte)'\n', bytes.Length - (int)(arr.size * arr.dtypesize) - 1);
            int dataStart = headerEnd + 1;

            Console.WriteLine($"Header ends at byte {headerEnd}, data starts at byte {dataStart}");
            Assert.AreEqual(0, dataStart % 64, $"Data should start at 64-byte aligned offset, but starts at {dataStart}");
        }
    }
}
