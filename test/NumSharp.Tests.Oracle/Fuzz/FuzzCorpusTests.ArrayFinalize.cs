using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Fuzz
{
    public partial class FuzzCorpusTests
    {
        [TestMethod, TestCategory("FuzzMatrix")]
        public void ArrayFinalizeProtocols() => RunCorpus("array_finalize.jsonl", minimumSelected: 44);
    }
}
