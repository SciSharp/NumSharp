using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Fuzz
{
    public partial class FuzzCorpusTests
    {
        [TestMethod, TestCategory("FuzzMatrix")]
        public void ExistingArrayProtocols() => RunCorpus("existing_array_protocols.jsonl", minimumSelected: 153);
    }
}
