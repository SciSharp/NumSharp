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

        [TestMethod]
        public void NewAtMethodsWriteThroughStridesAndPreserveOverlappingInputs()
        {
            using NDArray data = np.arange(1L, 7L);
            using NDArray input = data[":-1:2"];
            using NDArray target = data["::-1"];
            np.ufunc.multiply.at(target, new[] { 3, 1, 1 }, input);
            CollectionAssert.AreEqual(new long[] { 1, 2, 3, 4, 75, 6 }, data.ToArray<long>());

            using NDArray indices = np.array(new long[] { 2, 1, 0, -1 });
            np.ufunc.negative.at(indices, indices);
            CollectionAssert.AreEqual(new long[] { -2, -1, 0, 1 }, indices.ToArray<long>());

            using NDArray integers = np.array(new sbyte[] { 3, -4, 8 });
            np.ufunc.true_divide.at(integers, new[] { 0, 0, -1 }, 2.0);
            CollectionAssert.AreEqual(new sbyte[] { 0, -4, 4 }, integers.ToArray<sbyte>());
        }

        [TestMethod]
        public void TextLoopsCastAndWriteEachSelectedElement()
        {
            using NDArray fixedText = np.array(new[] { "ab", "c", "df" }, dtype: "U5");
            using NDArray repeat = np.array(new[] { 2, 2, -1 });
            np.ufunc.multiply.at(fixedText, new[] { 0, 0, -1 }, repeat);
            Assert.AreEqual("ababa", fixedText.GetAtIndex(0));
            Assert.AreEqual("", fixedText.GetAtIndex(2));
            np.ufunc.logical_and.at(fixedText, new[] { 1, 2 }, true);
            Assert.AreEqual("True", fixedText.GetAtIndex(1));
            Assert.AreEqual("False", fixedText.GetAtIndex(2));

            using NDArray variable = np.array(new[] { "a", "bb" }, dtype: np.dtypes.StringDType());
            np.ufunc.multiply.at(variable, new[] { 0, 0, 1 }, 3UL);
            Assert.AreEqual("aaaaaaaaa", variable.GetAtIndex(0));
            Assert.AreEqual("bbbbbb", variable.GetAtIndex(1));

            using NDArray values = np.array(new[] { "aaa", "a", "cat" }, dtype: np.dtypes.StringDType());
            np.ufunc.minimum.at(variable, new[] { 0, 0, 1 }, values);
            Assert.AreEqual("a", variable.GetAtIndex(0));
            Assert.AreEqual("bbbbbb", variable.GetAtIndex(1));

            using NDArray counts = np.array(new long[] { 3, 1 });
            using NDArray digits = np.array(new[] { "4", "7" }, dtype: "U1");
            np.ufunc.multiply.at(counts, new[] { 0, 1 }, digits);
            CollectionAssert.AreEqual(new long[] { 444, 7 }, counts.ToArray<long>());
        }

        [TestMethod]
        public void TemporalLoopsRespectUnitsNatAndPerVisitTruncation()
        {
            using NDArray ticks = np.array(new long[] { 2, long.MinValue, -2 });
            using NDArray days = ticks.view(np.dtype("m8[D]"));
            using NDArray hoursRaw = np.array(new long[] { 23, 36, -23 });
            using NDArray hours = hoursRaw.view(np.dtype("m8[h]"));
            np.ufunc.fmin.at(days, new[] { 0, 1, 2 }, hours);
            CollectionAssert.AreEqual(new long[] { 0, 1, -2 }, ticks.ToArray<long>());

            np.ufunc.subtract.at(days, new[] { 0, 0, 2 }, hours);
            CollectionAssert.AreEqual(new long[] { -3, 1, -2 }, ticks.ToArray<long>());

            np.ufunc.multiply.at(days, new[] { 0, 1, 2 }, 2);
            np.ufunc.true_divide.at(days, new[] { 0, 0, 2 }, 2.0);
            CollectionAssert.AreEqual(new long[] { -1, 2, -2 }, ticks.ToArray<long>());

            np.ufunc.remainder.at(days, new[] { 0, 1, 2 }, hours);
            CollectionAssert.AreEqual(new long[] { 0, 0, -1 }, ticks.ToArray<long>());
        }

        [TestMethod]
        public void AtNeverWritesIntoReadOnlyStorage()
        {
            using NDArray data = np.arange(4L);
            data.flags.writeable = false;
            Assert.ThrowsExactly<ValueError>(() => np.ufunc.subtract.at(data, new[] { 0, 0 }, 2L));
            Assert.ThrowsExactly<ValueError>(() => np.ufunc.square.at(data, new[] { 2, 2 }));
            CollectionAssert.AreEqual(new long[] { 0, 1, 2, 3 }, data.ToArray<long>());
        }

        [TestMethod]
        public void IndexedDivisionAndSquareReportFloatingPointStatusAfterWriting()
        {
            using NDArray data = np.array(new[] { 1.0, 2.0, 3.0 });
            using (np.errstate(divide: "raise"))
            {
                FloatingPointError error = Assert.ThrowsExactly<FloatingPointError>(
                    () => np.ufunc.true_divide.at(data, new[] { 0, 1 }, 0.0));
                Assert.AreEqual("divide by zero encountered in divide", error.Message);
            }
            CollectionAssert.AreEqual(new[] { double.PositiveInfinity, double.PositiveInfinity, 3.0 }, data.ToArray<double>());

            using NDArray floats = np.array(new[] { 1e25f, 2f });
            using (np.errstate(over: "raise"))
            {
                FloatingPointError error = Assert.ThrowsExactly<FloatingPointError>(
                    () => np.ufunc.square.at(floats, new[] { 0, 1 }));
                Assert.AreEqual("overflow encountered in at", error.Message);
            }
            CollectionAssert.AreEqual(new[] { float.PositiveInfinity, 4f }, floats.ToArray<float>());
        }

        [TestMethod]
        public void IndexedExtremaUseScalarNanPayloadsAndMixedTemporalUnits()
        {
            long firstBits = 0x7ff8000000000012L, secondBits = 0x7ff8000000000034L;
            using NDArray left = np.array(new[] { BitConverter.Int64BitsToDouble(firstBits) });
            using NDArray right = np.array(new[] { BitConverter.Int64BitsToDouble(secondBits) });
            np.ufunc.fmax.at(left, new[] { 0 }, right);
            Assert.AreEqual(secondBits, BitConverter.DoubleToInt64Bits(left.GetAtIndex<double>(0)));
            left.SetAtIndex(BitConverter.Int64BitsToDouble(firstBits), 0);
            np.ufunc.fmin.at(left, new[] { 0 }, right);
            Assert.AreEqual(secondBits, BitConverter.DoubleToInt64Bits(left.GetAtIndex<double>(0)));

            using NDArray dayTicks = np.array(new long[] { 4, 4 });
            using NDArray days = dayTicks.view(np.dtype("M8[D]"));
            using NDArray hourTicks = np.array(new long[] { 2, -2 });
            using NDArray durations = hourTicks.view(np.dtype("m8[h]"));
            np.ufunc.minimum.at(days, new[] { 0, 1 }, durations);
            CollectionAssert.AreEqual(new long[] { 0, -1 }, dayTicks.ToArray<long>());

            using NDArray hourDates = hourTicks.view(np.dtype("M8[h]"));
            using NDArray dayDurations = dayTicks.view(np.dtype("m8[D]"));
            np.ufunc.fmin.at(dayDurations, new[] { 0, 1 }, hourDates);
            CollectionAssert.AreEqual(new long[] { 0, -2 }, dayTicks.ToArray<long>());
        }

        [TestMethod]
        public void IndexedIteratorReportsAtAndIntegerNarrowingCanWrap()
        {
            using NDArray values = np.array(new[] { 1.0, 2.0 });
            using (np.errstate(divide: "raise"))
            {
                FloatingPointError error = Assert.ThrowsExactly<FloatingPointError>(
                    () => np.ufunc.true_divide.at(values, ":", 0.0));
                Assert.AreEqual("divide by zero encountered in at", error.Message);
                using NDArray one = np.array(new[] { 1.0 });
                FloatingPointError singleValueError = Assert.ThrowsExactly<FloatingPointError>(
                    () => np.ufunc.true_divide.at(one, ":", 0.0));
                Assert.AreEqual("divide by zero encountered in divide", singleValueError.Message);
            }
            using NDArray narrow = np.array(new sbyte[] { 1 });
            using (np.errstate(invalid: "raise"))
                np.ufunc.multiply.at(narrow, new[] { 0 }, 130.0);
            Assert.AreEqual((sbyte)-126, narrow.GetAtIndex<sbyte>(0));
        }

        [TestMethod]
        public void IndexedMultiplyQuietsAndKeepsTheFirstNan()
        {
            using NDArray doubles = np.array(new[] { 0x7ff0000000000012L });
            using NDArray a = doubles.view(np.dtype("f8"));
            using NDArray b = np.array(new[] { BitConverter.Int64BitsToDouble(0x7ff8000000000034L) });
            np.ufunc.multiply.at(a, new[] { 0 }, b);
            Assert.AreEqual(0x7ff8000000000012L, doubles.GetAtIndex<long>(0));
        }

        [TestMethod]
        public void LogicalAtCastsASingleRecordFieldAndKeepsItsPadding()
        {
            using NDArray bytes = np.array(new byte[] { 3, 5, 0, 0, 6, 6, 5, 4 });
            DType dtype = np.dtype(new DTypeField[] { new("value", "i2", 2) }, itemsize: 8);
            using NDArray record = bytes.view(dtype);
            np.ufunc.logical_or.at(record, new[] { 0 }, true);
            CollectionAssert.AreEqual(new byte[] { 3, 5, 1, 0, 6, 6, 5, 4 }, bytes.ToArray<byte>());
            np.ufunc.logical_xor.at(record, new[] { 0 }, record);
            CollectionAssert.AreEqual(new byte[] { 3, 5, 0, 0, 6, 6, 5, 4 }, bytes.ToArray<byte>());
        }

        [TestMethod]
        public void LogicalAtReadsAndStoresSwappedRecordFieldsInTheirByteOrder()
        {
            using NDArray raw = np.array(new byte[] { 0x80, 0, 0, 0 });
            using NDArray swappedFloat = raw.view(np.dtype(new DTypeField[] { new("x", ">f4") }));
            np.ufunc.logical_xor.at(swappedFloat, new[] { 0 }, true);
            CollectionAssert.AreEqual(new byte[] { 0x3f, 0x80, 0, 0 }, raw.ToArray<byte>());

            using NDArray dateBytes = np.zeros(new Shape(8), np.uint8);
            using NDArray swappedDate = dateBytes.view(np.dtype(new DTypeField[] { new("x", ">M8[D]") }));
            np.ufunc.logical_or.at(swappedDate, new[] { 0 }, true);
            CollectionAssert.AreEqual(new byte[] { 0, 0, 0, 0, 0, 0, 0, 1 }, dateBytes.ToArray<byte>());
            np.ufunc.logical_xor.at(swappedDate, new[] { 0 }, true);
            CollectionAssert.AreEqual(new byte[8], dateBytes.ToArray<byte>());
        }
    }
}
