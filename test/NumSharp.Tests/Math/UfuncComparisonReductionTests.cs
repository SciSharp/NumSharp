using System;
using System.Text;

namespace NumSharp.Tests.Math
{
    [TestClass]
    public sealed class UfuncComparisonReductionTests
    {
        [TestMethod]
        public void AccumulateReadsTheOriginalValuesWhenOutputOverlaps()
        {
            using NDArray array = np.array(new[] { true, false, true, true, false, true });
            using NDArray source = array["1:"];
            using NDArray output = array[":-1"];

            Assert.AreSame(output, np.ufunc.equal.accumulate(source, @out: output));
            CollectionAssert.AreEqual(new[] { false, false, false, true, true, true }, array.ToArray<bool>());
        }

        [TestMethod]
        public void ScalarBooleanOutputDoesNotReplaceAValueBeforeItIsRead()
        {
            using NDArray input = np.array(new[] { true, false, true, true });
            using NDArray last = input["-1:"];
            using NDArray aliased = last.reshape(Shape.Scalar);

            Assert.AreSame(aliased, np.ufunc.equal.reduce(input, @out: aliased, initial: 0));
            Assert.IsTrue(aliased.GetAtIndex<bool>(0));
        }

        [TestMethod]
        public void ReductionWithAnAliasedCastOutputUsesTheLoopDescriptor()
        {
            using NDArray input = np.array(new short[] { 256, 0 });
            using NDArray disjoint = np.empty(Shape.Scalar, np.int8);
            Assert.AreSame(disjoint, np.ufunc.equal.reduce(input, dtype: np.bool_, @out: disjoint));
            Assert.AreEqual((sbyte)1, disjoint.GetAtIndex<sbyte>(0));

            using NDArray bytes = input.view(np.int8);
            using NDArray firstByte = bytes[":1"];
            using NDArray aliased = firstByte.reshape(Shape.Scalar);
            Assert.AreSame(aliased, np.ufunc.equal.reduce(input, dtype: np.bool_, @out: aliased));
            Assert.AreEqual((sbyte)0, aliased.GetAtIndex<sbyte>(0));
        }

        [TestMethod]
        public void ReduceAtHandlesNegativeStrideStartingAtTheLastElement()
        {
            using NDArray array = np.array(new[] { true, false, false, true, false, false, true, false, false, true });
            using NDArray source = array["::-2"];
            using NDArray owner = np.ones(new Shape(5), np.int64);
            using NDArray output = owner["1:"];

            Assert.AreSame(output, np.ufunc.greater_equal.reduceat(source, new[] { 0, 1, 1, 3 }, @out: output));
            CollectionAssert.AreEqual(new long[] { 1, 1, 0, 1, 1 }, owner.ToArray<long>());
        }

        [TestMethod]
        public void TextOutputRoundTripsThroughItsDescriptorAtEachFill()
        {
            using NDArray input = np.zeros(new Shape(17), np.bool_);
            input.SetAtIndex(true, 0);
            using NDArray output = np.empty(Shape.Scalar, np.dtype("U5"));
            long previous = np.setbufsize(16);
            try
            {
                Assert.AreSame(output, np.ufunc.equal.reduce(input, dtype: np.bool_, @out: output));
                CollectionAssert.AreEqual(Encoding.UTF32.GetBytes("False"), output.tobytes());

                np.setbufsize(64);
                Assert.AreSame(output, np.ufunc.equal.reduce(input, dtype: np.bool_, @out: output));
                CollectionAssert.AreEqual(Encoding.UTF32.GetBytes("True\0"), output.tobytes());
            }
            finally
            {
                np.setbufsize(previous);
            }
        }

        [TestMethod]
        public void VoidTruthReadsAllBytesAndWritesTheWholeDestinationCell()
        {
            using NDArray bytes = np.array(new byte[] { 0, 0, 0, 1, 0, 0 });
            using NDArray opaque = bytes.view(np.dtype("V2"));
            using NDArray output = np.empty(new Shape(3), np.dtype("V3"));
            Assert.AreSame(output, np.ufunc.not_equal.accumulate(opaque, dtype: np.bool_, @out: output));
            CollectionAssert.AreEqual(new byte[] { 0, 0, 0, 1, 0, 0, 1, 0, 0 }, output.tobytes());
        }

        [TestMethod]
        public void ARecordWithOneFieldCanUseAByteSwappedTruthCast()
        {
            DType record = np.dtype(new DTypeField[] { new("flag", ">i2", 1) }, itemsize: 5);
            using NDArray bytes = np.array(Convert.FromHexString("0000010000000000000000FFFE0000"));
            using NDArray source = bytes.view(record);
            using NDArray output = np.zeros(new Shape(3), record);

            Assert.AreSame(output, np.ufunc.equal.accumulate(source, dtype: np.bool_, @out: output));
            CollectionAssert.AreEqual(Convert.FromHexString("000001000000000000000000000000"), output.tobytes());

            using NDArray segments = np.ufunc.less.reduceat(source, new[] { 0, 1 }, dtype: np.bool_);
            CollectionAssert.AreEqual(new[] { true, true }, segments.ToArray<bool>());
        }

        [TestMethod]
        public void BooleanCastCanWriteTemporalCounts()
        {
            using NDArray source = np.array(new[] { true, false, true });
            using NDArray output = np.empty(new Shape(3), np.dtype("timedelta64[D]"));
            Assert.AreSame(output, np.ufunc.equal.accumulate(source, @out: output));
            using NDArray counts = output.view(np.int64);
            CollectionAssert.AreEqual(new long[] { 1, 0, 0 }, counts.ToArray<long>());
        }

        [TestMethod]
        public void StringDTypeInputRejectsTheBoolSignature()
        {
            using NDArray source = np.array(new[] { "", "text" }, np.dtypes.StringDType());
            UFuncNoLoopError error = Assert.ThrowsExactly<UFuncNoLoopError>(() => np.ufunc.equal.reduce(source, dtype: np.bool_));
            Assert.AreEqual("ufunc 'equal' did not contain a loop with signature matching types " +
                "(<class 'numpy.dtypes.BoolDType'>, <class 'numpy.dtypes.StringDType'>) -> <class 'numpy.dtypes.BoolDType'>", error.Message);
        }

        [TestMethod]
        public void ARecordSubarrayReadsItsFirstComponentAndBroadcastsBooleanResults()
        {
            DType subarray = DTypeRegistry.Void.Subarray(DType.Int16, [2]);
            DType record = np.dtype(new DTypeField[] { new("a", subarray, 0) });
            using NDArray values = np.array(new short[] { 0, 2, 0, 0, 3, 0, 0, 4 });
            using NDArray input = values.view(record);
            using NDArray scan = np.ufunc.equal.accumulate(input, dtype: DType.Boolean);
            CollectionAssert.AreEqual(new bool[] { false, true, true, false }, scan.ToArray<bool>());

            using NDArray flags = np.array(new bool[] { true, false, true });
            using NDArray output = np.empty(3, record);
            using NDArray cells = output.view(DType.Int16);
            Assert.AreSame(output, np.ufunc.equal.accumulate(flags, dtype: DType.Boolean, @out: output));
            CollectionAssert.AreEqual(new short[] { 1, 1, 0, 0, 0, 0 }, cells.ToArray<short>());
        }

        [TestMethod]
        public void ReduceCastsTheInitialValueBetweenTemporalAndFixedTextDtypes()
        {
            using NDArray values = np.array(new long[] { 0, 1, 0, 2 });
            using NDArray deltas = values.view(np.dtype("m8[D]"));
            using NDArray dates = values.view(np.dtype("M8[D]"));
            using NDArray narrow = np.zeros(Shape.Scalar, np.dtype("S3"));
            using NDArray wide = np.zeros(Shape.Scalar, np.dtype("S10"));

            Assert.AreSame(narrow, np.ufunc.equal.reduce(deltas, dtype: DType.Boolean, @out: narrow));
            CollectionAssert.AreEqual(Encoding.ASCII.GetBytes("Fal"), narrow.tobytes());
            Assert.AreSame(wide, np.ufunc.equal.reduce(dates, dtype: DType.Boolean, @out: wide));
            CollectionAssert.AreEqual(Encoding.ASCII.GetBytes("False\0\0\0\0\0"), wide.tobytes());

            using NDArray text = np.array(new string[] { "0", "1", "0", "2" }, np.dtype("S3"));
            using NDArray duration = np.zeros(Shape.Scalar, np.dtype("m8[D]"));
            using NDArray ticks = duration.view(DType.Int64);
            Assert.AreSame(duration, np.ufunc.equal.reduce(text, dtype: DType.Boolean, @out: duration));
            Assert.AreEqual(0L, ticks.GetAtIndex<long>(0));
        }
    }
}
