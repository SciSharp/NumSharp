using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Fuzz
{
    public partial class FuzzCorpusTests
    {
        [TestMethod, TestCategory("FuzzMatrix")]
        public void ArrayNamespaceAndExchange() => RunCorpus("array_exchange.jsonl", minimumSelected: 100);

        [TestMethod, TestCategory("FuzzMatrix")]
        public void ExistingRecordMetadata() => RunCorpus("record_metadata.jsonl", minimumSelected: 60);
    }
}
