using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Backends.Strings
{
    [TestClass]
    public class IndexedTextUfuncTests
    {
        [TestMethod]
        public void RepeatedVisitsWriteBackThroughUnalignedUnicodeStorage()
        {
            byte[] bytes = new byte[1 + 2 * 8];
            using NDArray array = np.ndarray(new Shape(2), np.dtype("U2"), buffer: bytes, offset: 1);
            array.SetAtIndex((object)"Σa", 0);
            array.SetAtIndex((object)"1", 1);

            np.ufunc.strings.str_len.at(array, new int[] { 0, 0 });
            np.ufunc.strings.isdigit.at(array, new int[] { 1, 1 });

            Assert.AreEqual("1", array.GetAtIndex(0));
            Assert.AreEqual("Fa", array.GetAtIndex(1));
        }

        [TestMethod]
        public void IndexedTextMethodsProtectReadOnlyStorage()
        {
            using NDArray owner = np.array(new string[] { "alpha" });
            using NDArray view = np.broadcast_to(owner, new Shape(2));
            Assert.AreEqual("operand array with iterator write flag set is read-only",
                Assert.ThrowsExactly<ValueError>(() => np.ufunc.strings.isalpha.at(view, new int[] { 0 })).Message);
            Assert.AreEqual("alpha", owner.GetAtIndex(0));
        }

        [TestMethod]
        public void StringLengthReportsMissingDataAfterWritingValidSelections()
        {
            using NDArray array = np.array(new object[] { "12", null, "a", "1234" }, np.dtypes.StringDType(na_object: null));
            Assert.AreEqual("The length of a null string is undefined",
                Assert.ThrowsExactly<ValueError>(() => np.ufunc.strings.str_len.at(array, new int[] { 0, 1, 2, 3 })).Message);
            Assert.AreEqual("2", array.GetAtIndex(0));
            Assert.IsNull(array.GetAtIndex(1));
            Assert.AreEqual("1", array.GetAtIndex(2));
            Assert.AreEqual("4", array.GetAtIndex(3));
        }
    }
}
