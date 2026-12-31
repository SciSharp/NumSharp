using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Fuzz
{
    public partial class FuzzCorpusTests
    {
        [TestMethod, TestCategory("FuzzMatrix")]
        public void RuntimeMetadata() => RunCorpus("runtime_metadata.jsonl", minimumSelected: 35);
    }
}
