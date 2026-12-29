using System.IO;
using System.Text.RegularExpressions;

namespace NumSharp.Tests.IO
{
    [TestClass]
    public sealed class FromRegexTests
    {
        [TestMethod]
        public void FindsMixedEndianRecordsAndLeavesTheReaderOpen()
        {
            DType dtype = np.dtype(new DTypeField[] { new("n", "i4"), new("x", ">f8") });
            using StringReader reader = new("bad\n10 2.25\n-5 -1.5\n");
            using NDArray records = np.fromregex(reader, new Regex(@"(-?\d+)\s+(-?\d+\.\d+)"), dtype);
            Assert.AreEqual(dtype, records.dtype);
            CollectionAssert.AreEqual(new object[] { 10, 2.25 }, (object[])records.GetAtIndex(0));
            CollectionAssert.AreEqual(new object[] { -5, -1.5 }, (object[])records.GetAtIndex(1));
            Assert.AreEqual(-1, reader.Peek());
        }

        [TestMethod]
        public void SingleCaptureReinterpretsTheFirstFieldAndKeepsItsByteOrder()
        {
            DType dtype = np.dtype(new DTypeField[] { new("n", ">i4") });
            using StringReader reader = new("abc 18def 42");
            using NDArray records = np.fromregex(reader, @"(\d+)", dtype);
            Assert.IsFalse(records.flags.owndata);
            CollectionAssert.AreEqual(new object[] { 18 }, (object[])records.GetAtIndex(0));
            CollectionAssert.AreEqual(new object[] { 42 }, (object[])records.GetAtIndex(1));
        }

        [TestMethod]
        public void BytesInputPreservesHighBytesAndStreamOwnership()
        {
            DType dtype = np.dtype(new DTypeField[] { new("n", "i2"), new("s", "S1") });
            using MemoryStream stream = new(new byte[] { 57, 32, 0xe9 });
            using NDArray records = np.fromregex(stream, @"(\d+) (.)", dtype);
            object[] row = (object[])records.GetAtIndex(0);
            Assert.AreEqual((short)9, row[0]);
            CollectionAssert.AreEqual(new byte[] { 0xe9 }, (byte[])row[1]);
            Assert.IsTrue(stream.CanRead);
        }

        [TestMethod]
        public void BytePatternsTreatWordCharactersAsAscii()
        {
            DType dtype = np.dtype("S1,");
            byte[] contents = { 0xe9, (byte)'A' };
            using MemoryStream wordInput = new(contents);
            using NDArray words = np.fromregex(wordInput, @"(\w)", dtype);
            CollectionAssert.AreEqual(new byte[] { (byte)'A' }, words.tobytes());
            using MemoryStream anyInput = new(contents);
            using NDArray any = np.fromregex(anyInput, new byte[] { (byte)'(', (byte)'.', (byte)')' }, dtype);
            CollectionAssert.AreEqual(contents, any.tobytes());
        }

        [TestMethod]
        public void SingleCaptureDiscoversTheWidthOfAnUnsizedTextFieldBeforeReinterpretation()
        {
            using StringReader reader = new("a b");
            using NDArray records = np.fromregex(reader, @"(\w)", np.dtype("U0,i4"));
            CollectionAssert.AreEqual(new object[] { "", 97 }, (object[])records.GetAtIndex(0));
            CollectionAssert.AreEqual(new object[] { "", 98 }, (object[])records.GetAtIndex(1));
        }

        [TestMethod]
        public void EmptyMatchAndInvalidFieldCountsFollowNumPy()
        {
            DType dtype = np.dtype(new DTypeField[] { new("x", "i4") });
            using StringReader emptyInput = new("not a row");
            using NDArray records = np.fromregex(emptyInput, @"(\d+) (\d+)", dtype);
            Assert.AreEqual(0L, records.size);
            using StringReader invalid = new("1 2");
            Assert.AreEqual("could not assign tuple of length 2 to structure with 1 fields.",
                Assert.ThrowsExactly<ValueError>(() => np.fromregex(invalid, @"(\d+) (\d+)", dtype)).Message);
        }
    }
}
