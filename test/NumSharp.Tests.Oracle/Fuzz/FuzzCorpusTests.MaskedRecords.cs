using System;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Fuzz
{
    public partial class FuzzCorpusTests
    {
        [TestMethod, TestCategory("FuzzMatrix")]
        public void MaskedRecordProtocols() => RunCorpus("masked_records.jsonl", minimumSelected: 36);

        [TestMethod, TestCategory("FuzzMatrix")]
        public void MaskedRecordsModule() => RunCorpus("mrecords.jsonl", minimumSelected: 18);

        [TestMethod]
        public void FromFlexRejectsUnrepresentablePackedStride()
        {
            using NDArray values = np.array(new[] { 5, 7 });
            using NDArray packed = np.ma.array(values).toflex();
            NotSupportedException error = Assert.ThrowsExactly<NotSupportedException>(() => np.ma.fromflex(packed));
            StringAssert.Contains(error.Message, "the byte stride 5 of axis 0 is not a multiple of the field size 4");
        }
    }
}
