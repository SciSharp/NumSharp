using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Fuzz
{
    public partial class FuzzCorpusTests
    {
        [TestMethod, TestCategory("FuzzMatrix")]
        public void ArrayLifecycleProtocols() => RunCorpus("array_protocols.jsonl", minimumSelected: 65);

        [TestMethod, TestCategory("FuzzMatrix")]
        public void ArrayMetadata() => RunCorpus("array_metadata.jsonl", minimumSelected: 75);

        [TestMethod, TestCategory("FuzzMatrix")]
        public void ArrayMutations() => RunCorpus("array_mutations.jsonl", minimumSelected: 110);
    }
}
