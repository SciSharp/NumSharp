using System;

namespace NumSharp.Tests.Math
{
    [TestClass]
    public class UfuncAtTests
    {
        [TestMethod]
        public void EachVisitUsesTheValueStoredByThePreviousCast()
        {
            using NDArray sum = np.array(new byte[] { 1, 2, 3 });
            np.ufunc.add.at(sum, new[] { 0, 0, 2 }, 300L);
            CollectionAssert.AreEqual(new byte[] { 89, 2, 47 }, sum.ToArray<byte>());

            using NDArray maximum = np.array(new byte[] { 1, 2, 3 });
            using NDArray values = np.array(new long[] { 300, 100, 300 });
            np.ufunc.maximum.at(maximum, new[] { 0, 0, 2 }, values);
            CollectionAssert.AreEqual(new byte[] { 100, 2, 44 }, maximum.ToArray<byte>());
        }

        [TestMethod]
        public void TakesOriginalIndicesAndInputValuesWhenTheyOverlapTheTarget()
        {
            using NDArray data = np.array(new long[] { 1, 2, 3, 4 });
            using NDArray values = data[":-1"];
            np.ufunc.add.at(data, new[] { 1, 2, 3 }, values);
            CollectionAssert.AreEqual(new long[] { 1, 3, 5, 7 }, data.ToArray<long>());

            using NDArray keys = np.array(new long[] { 2, 1, 0, -1 });
            np.ufunc.add.at(keys, keys, 10);
            CollectionAssert.AreEqual(new long[] { 12, 11, 10, 9 }, keys.ToArray<long>());
        }

        [TestMethod]
        public void BroadcastsInIndexAxisOrderAndWritesThroughAStridedView()
        {
            using NDArray baseArray = np.arange(24L);
            using NDArray data = baseArray.reshape(3, 4, 2);
            using NDArray view = data["::-1, :, ::-1"];
            using NDArray values = np.array(new[,] { { 1, 2 }, { 4, 8 }, { 16, 32 } }).reshape(3, 2, 1);
            np.ufunc.add.at(view, (":", new[] { 3, 3 }, ":"), values);
            CollectionAssert.AreEqual(new long[]
            {
                0, 1, 2, 3, 4, 5, 54, 55,
                8, 9, 10, 11, 12, 13, 26, 27,
                16, 17, 18, 19, 20, 21, 25, 26
            }, data.ToArray<long>());
        }

        [TestMethod]
        public void RejectsInvalidIndicesAndShapesBeforeWriting()
        {
            using NDArray data = np.arange(4L);
            Assert.AreEqual("index 8 is out of bounds for axis 0 with size 4", Assert.ThrowsExactly<IndexError>(
                () => np.ufunc.add.at(data, new[] { 0, 8 }, 2)).Message);
            using NDArray rhs = np.zeros(new Shape(1, 2));
            Assert.AreEqual("array is not broadcastable to correct shape", Assert.ThrowsExactly<ValueError>(
                () => np.ufunc.add.at(data, new[] { 0, 1 }, rhs)).Message);
            CollectionAssert.AreEqual(new long[] { 0, 1, 2, 3 }, data.ToArray<long>());
        }

        [TestMethod]
        public void ChecksAllNoncontiguousIndexSlotsBeforeUpdating()
        {
            using NDArray data = np.arange(4L);
            using NDArray baseIndices = np.array(new int[,] { { 0, 0, 2, 0 }, { 1, 0, 9, 0 } });
            using NDArray indices = baseIndices[":, ::2"];
            Assert.AreEqual("index 9 is out of bounds for axis 0 with size 4", Assert.ThrowsExactly<IndexError>(
                () => np.ufunc.add.at(data, indices, 5L)).Message);
            CollectionAssert.AreEqual(new long[] { 0, 1, 2, 3 }, data.ToArray<long>());
            baseIndices[1, 2] = 3;
            np.ufunc.add.at(data, indices, 5L);
            CollectionAssert.AreEqual(new long[] { 5, 6, 7, 8 }, data.ToArray<long>());
        }

        [TestMethod]
        public void ASequenceInsideTheIndexTupleSelectsAnAdvancedAxis()
        {
            using NDArray data = np.arange(4L);
            np.ufunc.add.at(data, ValueTuple.Create((0, 2)), 10L);
            CollectionAssert.AreEqual(new long[] { 10, 1, 12, 3 }, data.ToArray<long>());
        }

        [TestMethod]
        public void UpdatesFixedAndVariableTextWithTheDestinationWidth()
        {
            using NDArray fixedText = np.array(new[] { "a", "b" }, dtype: "U2");
            using NDArray fixedValues = np.array(new[] { "x", "y" });
            np.ufunc.add.at(fixedText, new[] { 0, 0 }, fixedValues);
            Assert.AreEqual("ax", fixedText.GetAtIndex(0));

            using NDArray variable = np.array(new[] { "a", "b" }, dtype: np.dtypes.StringDType());
            np.ufunc.add.at(variable, new[] { 0, 0 }, fixedValues);
            Assert.AreEqual("axy", variable.GetAtIndex(0));
            using NDArray variableValues = np.array(new[] { "b", "cat" }, dtype: np.dtypes.StringDType());
            np.ufunc.maximum.at(variable, new[] { 0, 0 }, variableValues);
            Assert.AreEqual("cat", variable.GetAtIndex(0));

            using NDArray mixedTarget = np.array(new[] { "1", "2" }, dtype: "U2");
            np.ufunc.add.at(mixedTarget, new[] { 0, 0 }, variableValues);
            Assert.AreEqual("1b", mixedTarget.GetAtIndex(0));
        }

        [TestMethod]
        public void StringDTypePreservesTheStoredMissingCellAcrossVisits()
        {
            using NDArray data = np.array(new[] { "a", "b" }, dtype: np.dtypes.StringDType());
            using NDArray values = np.array(new object[] { double.NaN, "z" }, dtype: np.dtypes.StringDType(na_object: double.NaN));
            np.ufunc.add.at(data, new[] { 0, 0 }, values);
            Assert.AreEqual("", data.GetAtIndex(0));

            using NDArray source = np.array(new object[] { "a", null, "c" }, dtype: np.dtypes.StringDType(na_object: null));
            using NDArray overlap = source[":2"];
            Assert.AreEqual("Cannot add null that is not a nan-like value", Assert.ThrowsExactly<ValueError>(
                () => np.ufunc.add.at(source, new[] { 2, 2 }, overlap)).Message);
            Assert.AreEqual("c", source.GetAtIndex(2));
        }
    }
}
