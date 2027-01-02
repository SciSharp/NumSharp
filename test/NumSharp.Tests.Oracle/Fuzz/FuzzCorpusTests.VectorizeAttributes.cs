using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Fuzz
{
    public partial class FuzzCorpusTests
    {
        [TestMethod, TestCategory("FuzzMatrix")]
        public void VectorizeAttributes() => RunCorpus("vectorize_attributes.jsonl", minimumSelected: 18);
    }
}
