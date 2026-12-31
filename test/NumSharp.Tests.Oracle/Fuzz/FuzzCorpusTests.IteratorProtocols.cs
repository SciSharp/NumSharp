using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Fuzz
{
    public partial class FuzzCorpusTests
    {
        [TestMethod, TestCategory("FuzzMatrix"), DoNotParallelize]
        public void IteratorProtocols() => RunCorpus("iterator_protocols.jsonl", minimumSelected: 150);
    }
}
