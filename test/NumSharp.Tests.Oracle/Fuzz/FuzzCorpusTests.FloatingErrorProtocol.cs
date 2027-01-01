using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Fuzz
{
    public partial class FuzzCorpusTests
    {
        [TestMethod, TestCategory("FuzzMatrix")]
        public void FloatingErrorProtocols()
            => RunCorpus("floating_error_protocols.jsonl", minimumSelected: 11);
    }
}
