using System;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using NumSharp.Backends;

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

        [TestMethod, TestCategory("FuzzMatrix")]
        public void FromFlexPreservesEmptyFieldStrides()
        {
            using NDScope scope = NDScope.Open();
            // NumPy 2.5.4: a uint8/bool pair takes 2 bytes, even when its leading axis is empty.
            NDArray values = np.arange(6, dtype: DType.Byte).reshape(2, 3);
            NDArray packed = np.ma.array(values).toflex();
            NDArray empty = packed["::-1"][":0"];
            empty.flags.writeable = false;

            NDMaskedArray rebuilt = np.ma.fromflex(empty);
            using NDArray data = rebuilt.data;
            using NDArray mask = rebuilt.mask;
            CollectionAssert.AreEqual(new long[] { 0, 3 }, data.shape);
            CollectionAssert.AreEqual(new long[] { -6, 2 }, data.strides);
            CollectionAssert.AreEqual(new long[] { -6, 2 }, mask.strides);
            Assert.IsFalse(data.flags.owndata);
            Assert.IsFalse(data.flags.writeable);
            Assert.IsFalse(mask.flags.writeable);
        }

        [TestMethod, TestCategory("FuzzMatrix")]
        public void NumericGetFieldPreservesEmptyViewStrides()
        {
            using NDScope scope = NDScope.Open();
            NDArray numeric = np.arange(6, dtype: DType.Int32).reshape(2, 3);
            NDArray empty = numeric["::-1"][":0"];
            NDArray view = empty.getfield(DType.Int16, offset: 1);

            CollectionAssert.AreEqual(new long[] { 0, 3 }, view.shape);
            CollectionAssert.AreEqual(new long[] { -12, 4 }, view.strides);
            Assert.IsFalse(view.flags.owndata);
        }
    }
}
