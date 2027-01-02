namespace NumSharp.Tests.Ma
{
    [TestClass]
    public sealed class MaskedUfuncExtensionTests
    {
        [TestMethod]
        public void BitwiseAndUsesZeroAsItsMaskedFillAndPassesDtypeOnlyForAnExplicitMask()
        {
            using NDScope scope = NDScope.Open();
            NDArray values = np.array(new short[] { 3, 2, 1 });
            NDMaskedArray masked = np.ma.array(values, mask: new[] { false, true, false }, hard_mask: true, fill_value: (short)7);
            NDMaskedArray scan = np.ufunc.ma.bitwise_and.accumulate(masked);
            CollectionAssert.AreEqual(new short[] { 3, 0, 0 }, scan._data.ToArray<short>());
            Assert.IsNull(scan._mask);
            Assert.IsFalse(scan.hardmask);
            Assert.IsNull(scan._fill_value);

            NDMaskedArray nomask = np.ma.array(values);
            NDMaskedArray explicitMask = np.ma.array(values, mask: new[] { false, false, false });
            Assert.AreEqual(DType.Int16, np.ufunc.ma.bitwise_and.reduce(nomask, dtype: DType.Single).dtype);
            Assert.AreEqual(DType.Int32, np.ufunc.ma.bitwise_and.reduce(explicitMask, dtype: DType.Int32).dtype);
            TypeError error = Assert.ThrowsExactly<TypeError>(() => np.ufunc.ma.bitwise_and.reduce(explicitMask, dtype: DType.Single));
            Assert.AreEqual("No loop matching the specified signature and casting was found for ufunc bitwise_and", error.Message);
        }

        [TestMethod]
        public void Arctan2FillsWithOneAndRetainsAWholeSliceMaskOnlyOnReduce()
        {
            using NDScope scope = NDScope.Open();
            NDMaskedArray source = np.ma.array(np.array(new short[,] { { 3, 2 }, { 3, 2 } }),
                mask: new[,] { { false, false }, { true, true } });
            NDMaskedArray scan = np.ufunc.ma.arctan2.accumulate(source, axis: 1);
            NDMaskedArray reduced = np.ufunc.ma.arctan2.reduce(source, axis: 1);
            Assert.AreEqual(DType.Single, scan.dtype);
            Assert.IsNull(scan._mask);
            Assert.AreEqual(1f, scan._data.GetAtIndex<float>(2));
            Assert.AreEqual(0.7853982f, scan._data.GetAtIndex<float>(3), 1e-7f);
            Assert.AreEqual(0.98279375f, reduced._data.GetAtIndex<float>(0), 1e-7f);
            Assert.AreEqual(0.7853982f, reduced._data.GetAtIndex<float>(1), 1e-7f);
            CollectionAssert.AreEqual(new[] { false, true }, reduced._mask.ToArray<bool>());
        }

        [TestMethod]
        public void ComparisonScanAndOuterFollowDifferentMaskProtocols()
        {
            using NDScope scope = NDScope.Open();
            NDArray data = np.array(new[] { false, true, true });
            NDMaskedArray source = np.ma.array(data, mask: new[] { false, true, false });
            NDMaskedArray scan = np.ufunc.ma.equal.accumulate(source);
            NDMaskedArray result = np.ufunc.ma.equal.outer(source, data);
            Assert.IsNull(scan._mask);
            CollectionAssert.AreEqual(new[] { false, true, true }, scan._data.ToArray<bool>());
            CollectionAssert.AreEqual(new[] { true, false, false, false, true, true, false, true, true }, result._data.ToArray<bool>());
            CollectionAssert.AreEqual(new[] { false, false, false, true, true, true, false, false, false }, result._mask.ToArray<bool>());
            NDMaskedArray fullyMaskedScalar = np.ma.array(1, mask: true);
            Assert.AreSame(np.ma.NDMasked, np.ufunc.ma.less.outer(fullyMaskedScalar, 2));
        }

        [TestMethod]
        public void ComparisonOuterChecksTheCopyBackCastEvenForAnExplicitAllFalseMask()
        {
            using NDScope scope = NDScope.Open();
            NDArray data = np.array(new short[] { 1, 2 });
            NDMaskedArray explicitMask = np.ma.array(data, mask: new[] { false, false });
            Assert.IsNull(np.ufunc.ma.less.outer(data, data)._mask);
            TypeError error = Assert.ThrowsExactly<TypeError>(() => np.ufunc.ma.less.outer(explicitMask, data));
            Assert.AreEqual("Cannot cast array data from dtype('int16') to dtype('bool') according to the rule 'same_kind'", error.Message);

            NDArray scalar = np.array(1);
            TypeError scalarError = Assert.ThrowsExactly<TypeError>(() => np.ufunc.ma.less.accumulate(scalar));
            Assert.AreEqual("cannot accumulate on a scalar", scalarError.Message);
        }

        [TestMethod]
        public void ComparisonOuterRestoresStringDTypeTruthAndRejectsFixedWidthTextCopyBack()
        {
            using NDScope scope = NDScope.Open();
            NDArray variable = np.array(new[] { "", "a" }, dtype: np.dtype("T"));
            NDMaskedArray source = np.ma.array(variable, mask: new[] { true, false });
            NDMaskedArray result = np.ufunc.ma.equal.outer(source, variable);
            CollectionAssert.AreEqual(new[] { false, true, false, true }, result._data.ToArray<bool>());
            CollectionAssert.AreEqual(new[] { true, true, false, false }, result._mask.ToArray<bool>());

            NDArray fixedWidth = np.array(new[] { "", "a" }, dtype: np.dtype("U1"));
            NDMaskedArray fixedMask = np.ma.array(fixedWidth, mask: new[] { true, false });
            TypeError error = Assert.ThrowsExactly<TypeError>(() => np.ufunc.ma.equal.outer(fixedMask, fixedWidth));
            Assert.AreEqual("Cannot cast array data from dtype('<U1') to dtype('bool') according to the rule 'same_kind'", error.Message);
        }

        [TestMethod]
        public void ReductionOnAPlainMatrixKeepsItsRowAndOuterRejectsTheMatrix()
        {
            using NDScope scope = NDScope.Open();
            NDMatrix source = np.asmatrix(np.array(new short[,] { { 3, 2 }, { 4, 1 } }));
            NDMaskedArray result = np.ufunc.ma.subtract.reduce(source, axis: 1);
            CollectionAssert.AreEqual(new long[] { 1, 2 }, result.shape);
            CollectionAssert.AreEqual(new short[] { 1, 3 }, result._data.ToArray<short>());
            TypeError error = Assert.ThrowsExactly<TypeError>(() => np.ufunc.ma.subtract.outer(source, new short[] { 1, 2 }));
            Assert.AreEqual("subtract.outer() was passed a numpy matrix as first argument. Special handling of matrix is removed. Convert to a ndarray via 'matrix.A' ", error.Message);
        }
    }
}
