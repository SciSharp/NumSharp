using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Fuzz
{
    public partial class FuzzCorpusTests
    {
        [TestMethod, TestCategory("FuzzMatrix")]
        public void NumpyVersion() => RunCorpus("numpy_version.jsonl", minimumSelected: 120);
    }
}
