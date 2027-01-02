using System;

namespace NumSharp.Tests.Math
{
    [TestClass]
    public class UfuncReduceAtTests
    {
        [TestMethod]
        public void IndexedExtremaUseAnExplicitNumericLoopOverFixedWidthText()
        {
            using NDArray input = np.array(new[] { "3", "2", "1" }, np.dtype("U2"));
            using NDArray actual = np.ufunc.minimum.reduceat(input, new[] { 0, 2 }, dtype: np.int32);
            CollectionAssert.AreEqual(new[] { 2, 1 }, actual.ToArray<int>());

            using NDArray variable = np.array(new[] { "3", "2", "1" }, np.dtypes.StringDType());
            Assert.AreEqual("reduceat currently only supports `object` dtype with references",
                Assert.ThrowsExactly<TypeError>(() => np.ufunc.maximum.reduceat(variable, new[] { 0, 2 })).Message);
        }

        [TestMethod]
        public void ProductAndExtremaShareTheIndexedTraversal()
        {
            using NDArray source = np.array(new sbyte[,] { { 2, 3 }, { 4, 5 } });
            int[] starts = [1, 1, 0];
            using NDArray products = np.ufunc.multiply.reduceat(source, starts, axis: 1);
            using NDArray maxima = np.ufunc.maximum.reduceat(source, starts, axis: -1);
            using NDArray minima = np.ufunc.minimum.reduceat(source, starts, axis: new[] { 1 });
            Assert.AreEqual(np.int64, products.dtype);
            Assert.AreEqual(np.int8, maxima.dtype);
            Assert.AreEqual(np.int8, minima.dtype);
            CollectionAssert.AreEqual(new long[] { 3, 3, 6, 5, 5, 20 }, products.ToArray<long>());
            CollectionAssert.AreEqual(new sbyte[] { 3, 3, 3, 5, 5, 5 }, maxima.ToArray<sbyte>());
            CollectionAssert.AreEqual(new sbyte[] { 3, 3, 2, 5, 5, 4 }, minima.ToArray<sbyte>());

            Assert.AreEqual("index 2 out-of-bounds in minimum.reduceat [0, 2)",
                Assert.ThrowsExactly<IndexError>(() => np.ufunc.minimum.reduceat(source, new[] { 2 })).Message);
        }

        [TestMethod]
        public void IndexedExtremaHandleNaNAndWriteToTheIndicesWhenTheyAreOut()
        {
            using NDArray input = np.array(new long[] { 5, 6, 7, 8, 9, 10 });
            using NDArray indices = np.array(new long[] { 0, 2, 4 });
            Assert.AreSame(indices, np.ufunc.maximum.reduceat(input, indices, @out: indices));
            CollectionAssert.AreEqual(new long[] { 6, 8, 10 }, indices.ToArray<long>());

            using NDArray numbers = np.array(new[] { 1.0, double.NaN, -3.0, 4.0 });
            using NDArray result = np.ufunc.minimum.reduceat(numbers, new[] { 0, 2, 3 });
            double[] values = result.ToArray<double>();
            Assert.IsTrue(double.IsNaN(values[0]));
            Assert.AreEqual(-3.0, values[1]);
            Assert.AreEqual(4.0, values[2]);
        }

        [TestMethod]
        public void RepeatedAndDecreasingIndicesSelectOneElement()
        {
            using NDArray source = np.array(new sbyte[] { 1, 2, 3, 4 });
            using NDArray actual = np.ufunc.add.reduceat(source, new[] { 0, 2, 2, 1 });
            Assert.AreEqual(np.int64, actual.dtype);
            CollectionAssert.AreEqual(new long[] { 3, 3, 3, 9 }, actual.ToArray<long>());
        }

        [TestMethod]
        public void CastsListsAndRequiresSafeCastsForArrays()
        {
            using NDArray source = np.array(new sbyte[] { 1, 2, 3, 4 });
            using NDArray result = np.ufunc.add.reduceat(source, new object[] { 0d, "2" });
            CollectionAssert.AreEqual(new long[] { 3, 7 }, result.ToArray<long>());
            using NDArray tuple = np.ufunc.add.reduceat(source, (0, 2));
            CollectionAssert.AreEqual(new long[] { 3, 7 }, tuple.ToArray<long>());
            using NDArray truncated = np.ufunc.add.reduceat(source, new[] { 0.9, 2.1 });
            CollectionAssert.AreEqual(new long[] { 3, 7 }, truncated.ToArray<long>());
            Assert.AreEqual("cannot convert float NaN to integer", Assert.ThrowsExactly<ValueError>(
                () => np.ufunc.add.reduceat(source, new[] { double.NaN })).Message);
            Assert.AreEqual("cannot convert float infinity to integer", Assert.ThrowsExactly<OverflowError>(
                () => np.ufunc.add.reduceat(source, new[] { double.PositiveInfinity })).Message);
            Assert.ThrowsExactly<OverflowError>(() => np.ufunc.add.reduceat(source, new[] { 1UL << 63 }));
            string overflow = OperatingSystem.IsWindows() ? "int too big to convert" : "Python int too large to convert to C long";
            Assert.AreEqual(overflow, Assert.ThrowsExactly<OverflowError>(
                () => np.ufunc.add.reduceat(source, new[] { "9223372036854775808" })).Message);
            using NDArray bytes = np.ufunc.add.reduceat(source, new object[] { new byte[] { (byte)'2' } });
            CollectionAssert.AreEqual(new long[] { 7 }, bytes.ToArray<long>());
            Assert.AreEqual("setting an array element with a sequence. The requested array would exceed the maximum number of dimension of 1.",
                Assert.ThrowsExactly<ValueError>(() => np.ufunc.add.reduceat(source, new object[] { new sbyte[] { 2 } })).Message);
            Assert.AreEqual("object too deep for desired array", Assert.ThrowsExactly<ValueError>(
                () => np.ufunc.add.reduceat(source, new int[0, 2])).Message);

            using NDArray floats = np.array(new[] { 0.0, 2.0 });
            Assert.AreEqual("Cannot cast array data from dtype('float64') to dtype('int64') according to the rule 'safe'",
                Assert.ThrowsExactly<TypeError>(() => np.ufunc.add.reduceat(source, floats)).Message);
            Assert.AreEqual("index -1 out-of-bounds in add.reduceat [0, 4)",
                Assert.ThrowsExactly<IndexError>(() => np.ufunc.add.reduceat(source, new[] { -1 })).Message);
        }

        [TestMethod]
        public void UsesOnePairwiseCallAfterTheSeed()
        {
            using NDArray data = np.array(new[] { 1e30, -1e30, 1d, -0d, 7d, 0d });
            using NDArray actual = np.ufunc.add.reduceat(data, new[] { 0, 3, 4, 5 });
            double[] values = actual.ToArray<double>();
            CollectionAssert.AreEqual(new[] { 0d, -0d, 7d, 0d }, values);
            Assert.AreEqual(long.MinValue, BitConverter.DoubleToInt64Bits(values[1]));
        }

        [TestMethod]
        public void RemapsTheReducedAxisBeforeVotingOnOutputLayout()
        {
            using NDArray input = np.array(new[,] { { 2, 1, 4 }, { 10, 20, 5 } });
            using NDArray fortran = np.asfortranarray(input);
            using NDArray result = np.ufunc.add.reduceat(fortran, new[] { 0, 2 }, axis: 1);
            CollectionAssert.AreEqual(new long[] { 3, 4, 30, 5 }, result.ToArray<long>());
            CollectionAssert.AreEqual(new long[] { 16, 8 }, result.strides);

            using NDArray flat = np.arange(24, dtype: np.int64);
            using NDArray shaped = flat.reshape(2, 3, 4);
            using NDArray f3 = np.asfortranarray(shaped);
            using NDArray r3 = np.ufunc.add.reduceat(f3, new[] { 0, 1 }, axis: 1);
            CollectionAssert.AreEqual(new long[] { 8, 64, 16 }, r3.strides);
        }

        [TestMethod]
        public void WritesOnlyTheRemappedOutputSlots()
        {
            using NDArray a = np.array(new long[] { 1, 2, 3, 4 });
            using NDArray output = np.array(new long[,] { { -1, -1 }, { -1, -1 } });
            Assert.AreSame(output, np.ufunc.add.reduceat(a, new[] { 0, 2 }, @out: output));
            CollectionAssert.AreEqual(new long[] { 3, -1, 7, -1 }, output.ToArray<long>());

            using NDArray overlapping = a[":2"];
            Assert.AreSame(overlapping, np.ufunc.add.reduceat(a, new[] { 2, 0 }, @out: overlapping));
            CollectionAssert.AreEqual(new long[] { 3, 10, 3, 4 }, a.ToArray<long>());

            using NDArray source = np.array(new long[] { 4, 1, 7, 2 });
            using NDArray indices = np.array(new long[] { 2, 0 });
            using NDArray reversedIndices = indices["::-1"];
            Assert.AreSame(reversedIndices, np.ufunc.add.reduceat(source, indices, @out: reversedIndices));
            CollectionAssert.AreEqual(new long[] { 14, 7 }, indices.ToArray<long>());
        }

        [TestMethod]
        public void RefusesTextLoopsBeforeWritingAnOutput()
        {
            using NDArray text = np.array(new[] { "2", "3", "4" }, np.dtype("U3"));
            Assert.AreEqual("the resolved dtypes are not compatible with add.reduceat. Resolved (dtype('<U3'), dtype('<U3'), dtype('<U6'))",
                Assert.ThrowsExactly<TypeError>(() => np.ufunc.add.reduceat(text, new[] { 0, 2 })).Message);
            using NDArray variable = np.array(new[] { "a", "b", "c" }, np.dtypes.StringDType());
            Assert.AreEqual("reduceat currently only supports `object` dtype with references",
                Assert.ThrowsExactly<TypeError>(() => np.ufunc.add.reduceat(variable, new[] { 0, 2 })).Message);
        }
    }
}
