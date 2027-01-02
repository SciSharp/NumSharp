using System;

namespace NumSharp.Tests.Math
{
    [TestClass]
    public class UfuncBitReductionTests
    {
        [TestMethod]
        public void IntegerBitwiseOperationsPreserveWidthAcrossEachTraversal()
        {
            using NDArray input = np.array(new byte[,] { { 15, 3, 12 }, { 6, 5, 3 } });
            using NDArray and = np.ufunc.bitwise_and.reduce(input);
            using NDArray reversed = input[":", "::-1"];
            using NDArray or = np.ufunc.bitwise_or.accumulate(reversed, axis: -1);
            using NDArray xor = np.ufunc.bitwise_xor.reduceat(input, new[] { 1, 1, 0 }, axis: new[] { 1 });

            Assert.AreEqual(np.uint8, and.dtype);
            CollectionAssert.AreEqual(new byte[] { 6, 1, 0 }, and.ToArray<byte>());
            CollectionAssert.AreEqual(new byte[] { 12, 15, 15, 3, 7, 7 }, or.ToArray<byte>());
            CollectionAssert.AreEqual(new byte[] { 3, 3, 0, 5, 5, 0 }, xor.ToArray<byte>());
        }

        [TestMethod]
        public void BoolReductionUsesNumericTruthAndKeepsEmptyIdentities()
        {
            using NDArray input = np.array(new[] { 0.0, double.NaN, -3.0, 0.0, 4.0 });
            using NDArray result = np.ufunc.logical_xor.accumulate(input);
            Assert.AreEqual(np.bool_, result.dtype);
            CollectionAssert.AreEqual(new[] { false, true, false, false, true }, result.ToArray<bool>());

            using NDArray empty = np.empty(new Shape(0), np.uint64);
            using NDArray allBits = np.ufunc.bitwise_and.reduce(empty);
            using NDArray truth = np.ufunc.logical_and.reduce(empty);
            Assert.AreEqual(ulong.MaxValue, allBits.GetAtIndex<ulong>(0));
            Assert.IsTrue(truth.GetAtIndex<bool>(0));
            Assert.ThrowsExactly<ValueError>(() => np.ufunc.bitwise_and.reduce(empty, initial: null));
            Assert.ThrowsExactly<TypeError>(() => np.ufunc.logical_or.reduce(input, dtype: np.int32));
        }

        [TestMethod]
        public void BooleanStorageUsesNonZeroBytesForTruth()
        {
            using NDArray raw = np.array(new byte[] { 2, 1, 4 });
            using NDArray input = raw.view(np.bool_);
            using NDArray and = np.ufunc.logical_and.accumulate(input);
            using NDArray xor = np.ufunc.bitwise_xor.accumulate(input);
            using NDArray segment = np.ufunc.logical_and.reduceat(input, new[] { 0 });
            using NDArray rawAnd = and.view(np.uint8);
            using NDArray rawXor = xor.view(np.uint8);
            using NDArray rawSegment = segment.view(np.uint8);
            CollectionAssert.AreEqual(new byte[] { 2, 1, 1 }, rawAnd.ToArray<byte>());
            CollectionAssert.AreEqual(new byte[] { 2, 0, 1 }, rawXor.ToArray<byte>());
            CollectionAssert.AreEqual(new byte[] { 1 }, rawSegment.ToArray<byte>());
        }

        [TestMethod]
        public void TruthReductionHandlesTemporalAndVariableWidthStrings()
        {
            DType dtype = np.dtype("timedelta64[D]");
            using NDArray ticks = np.array(new[] { -2L, 0L, 1L });
            using NDArray input = ticks.astype(dtype);
            using NDArray scan = np.ufunc.logical_and.accumulate(input);
            using NDArray result = np.ufunc.logical_and.reduce(input);
            CollectionAssert.AreEqual(new[] { true, false, false }, scan.ToArray<bool>());
            Assert.IsFalse(result.GetAtIndex<bool>(0));
            using NDArray text = np.array(new[] { "b", "", "a" }, np.dtypes.StringDType());
            using NDArray segments = np.ufunc.logical_and.reduceat(text, new[] { 0, 1 });
            CollectionAssert.AreEqual(new[] { true, false }, segments.ToArray<bool>());
        }

        [TestMethod]
        public void IndexedBoundsAreCheckedBeforeTheLoopIsResolved()
        {
            using NDArray values = np.array(new[] { 1.0, 2.0 });
            IndexError error = Assert.ThrowsExactly<IndexError>(() => np.ufunc.bitwise_and.reduceat(values, new[] { 99 }));
            Assert.AreEqual("index 99 out-of-bounds in bitwise_and.reduceat [0, 2)", error.Message);
        }

        [TestMethod]
        public void OutKeepsItsIdentityAndOverlappingSourceValues()
        {
            using NDArray input = np.array(new byte[] { 2, 3, 4, 5 });
            using NDArray source = input[":3"];
            using NDArray output = input["1:"];
            Assert.AreSame(output, np.ufunc.bitwise_xor.accumulate(source, @out: output));
            CollectionAssert.AreEqual(new byte[] { 2, 2, 1, 5 }, input.ToArray<byte>());

            using NDArray nums = np.array(new[] { 1, 0, 3, 0 });
            using NDArray mask = np.array(new[] { true, false, false, false });
            using NDArray scalar = np.empty(Shape.Scalar, np.int32);
            Assert.AreSame(scalar, np.ufunc.logical_and.reduce(nums, @out: scalar, @where: mask));
            Assert.AreEqual(1, scalar.GetAtIndex<int>(0));

            using NDArray indice = np.array(new long[] { 0, 2 });
            using NDArray data = np.array(new long[] { 1, 2, 3, 4 });
            Assert.AreSame(indice, np.ufunc.bitwise_or.reduceat(data, indice, @out: indice));
            CollectionAssert.AreEqual(new long[] { 3, 7 }, indice.ToArray<long>());
        }
    }
}
