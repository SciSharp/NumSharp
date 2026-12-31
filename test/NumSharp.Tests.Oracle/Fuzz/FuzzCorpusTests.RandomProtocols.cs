using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Fuzz
{
    public partial class FuzzCorpusTests
    {
        [TestMethod, TestCategory("FuzzMatrix")]
        public void RandomObjectProtocols() => RunCorpus("random_protocols.jsonl", minimumSelected: 120);
    }
}
