using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Fuzz
{
    public partial class FuzzCorpusTests
    {
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void UfuncOrderedFolds() => RunCorpus("ufunc_ordered_folds.jsonl");

        [TestMethod, TestCategory("FuzzMatrix")]
        public void LdexpProtocol() => RunCorpus("ldexp_protocol.jsonl");
    }
}
