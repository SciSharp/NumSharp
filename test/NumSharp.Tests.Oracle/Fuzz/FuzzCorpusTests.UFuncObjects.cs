using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Fuzz
{
    public partial class FuzzCorpusTests
    {
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void UFuncObjects() => RunCorpus("ufunc_objects.jsonl", minimumSelected: 140);
    }
}
