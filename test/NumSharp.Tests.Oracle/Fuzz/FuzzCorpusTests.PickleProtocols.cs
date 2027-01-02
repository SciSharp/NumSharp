using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Fuzz
{
    public partial class FuzzCorpusTests
    {
        [TestMethod, TestCategory("FuzzMatrix")]
        public void PickleProtocols() => RunCorpus("pickle_protocols.jsonl", minimumSelected: 27);
    }
}
