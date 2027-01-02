using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Fuzz
{
    public partial class FuzzCorpusTests
    {
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void ArrayDispatchProtocols() => RunCorpus("array_dispatch.jsonl", minimumSelected: 51);
    }
}
