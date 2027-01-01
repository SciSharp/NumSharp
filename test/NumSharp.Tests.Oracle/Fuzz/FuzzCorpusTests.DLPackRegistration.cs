using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Fuzz
{
    public partial class FuzzCorpusTests
    {
        [TestMethod, TestCategory("FuzzMatrix")]
        public void DLPackDTypeRegistration() => RunCorpus("dlpack_registration.jsonl", minimumSelected: 12);
    }
}
