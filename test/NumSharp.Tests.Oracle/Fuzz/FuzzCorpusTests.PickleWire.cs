using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Fuzz
{
    public partial class FuzzCorpusTests
    {
        [TestMethod, TestCategory("FuzzMatrix")]
        public void PickleWire() => RunCorpus("pickle_wire.jsonl", minimumSelected: 36);
    }
}
