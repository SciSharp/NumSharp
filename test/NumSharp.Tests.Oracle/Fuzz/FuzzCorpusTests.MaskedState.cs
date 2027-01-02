using Microsoft.VisualStudio.TestTools.UnitTesting;
using NumSharp.Backends;

namespace NumSharp.Tests.Fuzz
{
    public partial class FuzzCorpusTests
    {
        [TestMethod, TestCategory("FuzzMatrix")]
        public void MaskedPickleState() => RunCorpus("masked_pickle_state.jsonl", minimumSelected: 70);

        [TestMethod, TestCategory("FuzzMatrix")]
        public void MaskedPickleStateLeavesTheTargetIntactOnInvalidMask()
        {
            using NDScope scope = NDScope.Open();
            NDMaskedArray target = np.ma.array(np.array(new[] { 17 }), mask: new[] { true }, fill_value: 42, hard_mask: true);
            NDMaskedArray input = np.ma.array(np.array(new short[] { 5, 7 }), mask: new[] { true, true });
            NDMaskedArrayState state = input.__getstate__();
            using NDArray alias = target.data;
            ValueError error = Assert.ThrowsExactly<ValueError>(() => target.__setstate__(state with { Mask = state.Mask[..1] }));
            Assert.AreEqual("buffer size does not match array size", error.Message);
            Assert.AreEqual(17, alias.GetAtIndex<int>(0));
            Assert.AreEqual(17, target._data.GetAtIndex<int>(0));
            Assert.AreEqual(42, target.GetFillValue());
            Assert.IsTrue(target.hardmask);
            Assert.IsTrue(target._mask.GetAtIndex<bool>(0));
        }

        [TestMethod, TestCategory("FuzzMatrix")]
        public void MaskedPickleStateShapesDoNotAliasTheSourceOrReconstruction()
        {
            using NDScope scope = NDScope.Open();
            NDMaskedArray input = np.ma.array(np.array(new short[] { 5, 7 }), mask: new[] { true, true });
            NDMaskedArrayState state = input.__getstate__();
            state.Data.Shape.dimensions[0] = 1;
            Assert.AreEqual(2L, input.shape[0]);

            NDMaskedArrayReduction reduction = input.__reduce__();
            NDMaskedArray output = reduction.Reconstruct();
            reduction.State.Data.Shape.dimensions[0] = 1;
            Assert.AreEqual(2L, output.shape[0]);
            Assert.AreEqual((short)7, output._data.GetAtIndex<short>(1));
        }
    }
}
