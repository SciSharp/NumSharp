using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Fuzz
{
    public partial class FuzzCorpusTests
    {
        [TestMethod, TestCategory("FuzzMatrix")]
        public void NdarrayPickle() => RunCorpus("ndarray_pickle.jsonl", minimumSelected: 130);
    }
}
