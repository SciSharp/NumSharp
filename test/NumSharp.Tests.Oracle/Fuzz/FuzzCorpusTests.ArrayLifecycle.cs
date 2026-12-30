using Microsoft.VisualStudio.TestTools.UnitTesting;
using NumSharp.Backends;

namespace NumSharp.Tests.Fuzz
{
    public partial class FuzzCorpusTests
    {
        [TestMethod, TestCategory("FuzzMatrix")]
        public void ArrayLifecycleProtocols() => RunCorpus("array_protocols.jsonl", minimumSelected: 65);

        [TestMethod, TestCategory("FuzzMatrix")]
        public void MaskedArrayWrapContext() => RunCorpus("masked_array_wrap.jsonl", minimumSelected: 33);

        [TestMethod, TestCategory("FuzzMatrix")]
        public void MaskedArrayWrapRetainsBorrowedMaskBuffer()
        {
            using NDScope scope = NDScope.Open();
            using NDArray mask = np.array(new[] { true, false });
            NDMaskedArray input = np.ma.array(np.array(new[] { 1, 2 }), mask: mask);
            NDMaskedArray target = np.ma.array(np.array(new[] { 8, 9 }));
            using (NDScope inner = NDScope.Open())
            {
                NDMaskedArray wrapped = target.__array_wrap__(target, ((nameof(np.negative), 1), new object[] { input }, 0));
                Assert.AreSame(target, wrapped);
                Assert.IsTrue(np.shares_memory(mask, target._mask));
            }
            mask.Dispose();
            using NDArray retained = target.mask;
            Assert.IsTrue(retained.GetAtIndex<bool>(0));
            Assert.IsFalse(retained.GetAtIndex<bool>(1));
            target._mask.Dispose();
        }

        [TestMethod, TestCategory("FuzzMatrix")]
        public void ArrayMetadata() => RunCorpus("array_metadata.jsonl", minimumSelected: 75);

        [TestMethod, TestCategory("FuzzMatrix")]
        public void ArrayMutations() => RunCorpus("array_mutations.jsonl", minimumSelected: 110);
    }
}
