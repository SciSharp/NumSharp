using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Fuzz
{
    public partial class FuzzCorpusTests
    {
        [TestMethod, TestCategory("FuzzMatrix")]
        public void Poly1dProtocols() => RunCorpus("poly1d_protocols.jsonl", minimumSelected: 290);
    }
}
