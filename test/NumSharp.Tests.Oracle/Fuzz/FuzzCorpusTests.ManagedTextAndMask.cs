using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Fuzz
{
    public partial class FuzzCorpusTests
    {
        [TestMethod, TestCategory("FuzzMatrix")]
        public void MaskedRecordValueMethods() => RunCorpus("masked_record_value_methods.jsonl", minimumSelected: 20);
    }
}
