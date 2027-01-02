using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Fuzz
{
    public partial class FuzzCorpusTests
    {
        [TestMethod, TestCategory("FuzzMatrix")]
        public void IsBusinessDay() => RunCorpus("is_busday.jsonl", minimumSelected: 35);
    }
}
