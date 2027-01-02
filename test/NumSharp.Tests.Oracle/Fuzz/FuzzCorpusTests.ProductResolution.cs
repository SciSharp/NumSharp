using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Fuzz
{
    public partial class FuzzCorpusTests
    {
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void ProductDTypeResolution() => RunCorpus("product_dtype_resolution.jsonl");

        [TestMethod, TestCategory("FuzzMatrix")]
        public void TextUfuncDTypeResolution() => RunCorpus("text_ufunc_resolution.jsonl");
    }
}
