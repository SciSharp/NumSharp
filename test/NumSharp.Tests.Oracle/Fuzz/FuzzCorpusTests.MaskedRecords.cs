using System;
using System.IO;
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

        [TestMethod, TestCategory("FuzzMatrix")]
        [DataRow("<M8[D]", false)]
        [DataRow(">M8[D]", false)]
        [DataRow("<m8[h]", true)]
        [DataRow(">m8[h]", true)]
        public void FromFlexCopiesPackedTemporalTicksInTheOriginalUnit(string format, bool duration)
        {
            using NDScope scope = NDScope.Open();
            DType dtype = np.dtype(format);
            DType layout = np.dtype([new DTypeField("_data", dtype), new DTypeField("_mask", DType.Boolean)]);
            NDArray records = np.zeros(3, layout);
            NDArray values = duration
                ? np.array(new TimeDelta64Value[] { new(1), TimeDelta64Value.NaT, new(5) }, np.dtype("m8[h]"))
                : np.array(new DateTime64Value[] { new(1), DateTime64Value.NaT, new(5) }, np.dtype("M8[D]"));
            np.copyto(records["_data"], values);
            NDArray field = np.ma.fromflex(records["::-1"]).data;
            Assert.AreEqual(dtype, field.dtype);
            CollectionAssert.AreEqual(new long[] { -9 }, field.strides);
            if (duration)
                CollectionAssert.AreEqual(new TimeDelta64Value[] { new(5), TimeDelta64Value.NaT, new(1) }, field.ToArray<TimeDelta64Value>());
            else
                CollectionAssert.AreEqual(new DateTime64Value[] { new(5), DateTime64Value.NaT, new(1) }, field.ToArray<DateTime64Value>());
        }

        [TestMethod, TestCategory("FuzzMatrix")]
        [DataRow("<i4")]
        [DataRow(">i4")]
        public void FromFlexReducesAndWritesBackThroughPackedFields(string format)
        {
            using NDScope scope = NDScope.Open();
            DType layout = np.dtype([new DTypeField("tag", DType.Byte), new DTypeField("_data", np.dtype(format)),
                new DTypeField("_mask", DType.Boolean)]);
            NDArray records = np.zeros(new Shape(3, 4), layout);
            records["tag"].fill((byte)99);
            NDArray data = records["_data"];
            np.copyto(data, np.arange(1, 13, dtype: DType.Int32).reshape(3, 4));
            records["_mask"][1, 2] = true;
            NDMaskedArray masked = np.ma.fromflex(records.T["::-1"]);
            NDArray values = masked.data;
            NDArray selected = np.logical_not(masked.mask);

            // NumPy 2.5.4: (-6, 24) views reduce to a native int64 line and keep their record tags.
            NDArray sum = np.sum(values, axis: 0, where: selected, initial: 2, keepdims: true);
            Assert.AreEqual(DType.Int64, sum.dtype);
            CollectionAssert.AreEqual(new long[] { 12, 21, 44 }, sum.ToArray<long>());
            CollectionAssert.AreEqual(new long[] { 8, 8 }, sum.strides);
            Assert.AreEqual(71L, masked.sum().data.GetAtIndex<long>(0));
            Assert.AreEqual(42L, np.prod(values["1:3, 1"]).GetAtIndex<long>(0));

            NDArray output = data[1];
            NDArray rest = data["1:3, :"];
            NDArray where = np.logical_not(records["_mask"]["1:3, :"]);
            Assert.AreSame(output, np.sum(rest, axis: 0, @out: output, initial: 2, where: where));
            Assert.AreEqual(np.dtype(format), output.dtype);
            CollectionAssert.AreEqual(new[] { 16, 18, 13, 22 }, output.ToArray<int>());
            Assert.AreEqual(1188UL, np.sum(records["tag"]).GetAtIndex<ulong>(0));
            output.flags.writeable = false;
            ValueError error = Assert.ThrowsExactly<ValueError>(() => np.sum(rest, axis: 0, @out: output));
            Assert.AreEqual("output array is read-only", error.Message);
        }

        [TestMethod, TestCategory("FuzzMatrix")]
        [DataRow("<i4")]
        [DataRow(">i4")]
        public void FromFlexElementwiseKeepsLayoutAndWritesPackedAliases(string format)
        {
            using NDScope scope = NDScope.Open();
            DType dtype = np.dtype(format);
            DType layout = np.dtype([new DTypeField("tag", DType.Byte), new DTypeField("_data", dtype),
                new DTypeField("_mask", DType.Boolean)]);
            NDArray records = np.zeros(new Shape(3, 4), layout);
            records["tag"].fill((byte)99);
            NDArray field = records["_data"];
            np.copyto(field, np.arange(12, dtype: DType.Int32).reshape(3, 4));
            records["_mask"][1, 2] = true;

            NDMaskedArray masked = np.ma.fromflex(records.T);
            NDArray data = masked.data;
            NDArray added = np.add(data, 2);
            NDArray negated = np.negative(data);
            NDArray equal = np.equal(data, 0);
            // NumPy 2.5.4 returns native loop dtypes and follows the transposed field's axis order.
            Assert.AreEqual(DType.Int32, added.dtype);
            Assert.AreEqual(DType.Int32, negated.dtype);
            CollectionAssert.AreEqual(new long[] { 4, 16 }, added.strides);
            CollectionAssert.AreEqual(new long[] { 4, 16 }, negated.strides);
            CollectionAssert.AreEqual(new long[] { 1, 4 }, equal.strides);
            CollectionAssert.AreEqual(new[] { 2, 6, 10, 3, 7, 11, 4, 8, 12, 5, 9, 13 }, added.ToArray<int>());
            CollectionAssert.AreEqual(new[] { 0, -4, -8, -1, -5, -9, -2, -6, -10, -3, -7, -11 }, negated.ToArray<int>());
            CollectionAssert.AreEqual(new[] { true, false, false, false, false, false, false, false, false, false,
                false, false }, equal.ToArray<bool>());

            NDArray reversed = data["::-1"];
            NDArray where = np.logical_not(masked.mask["::-1"]);
            Assert.AreSame(reversed, np.add(reversed, 2, @out: reversed, where: where));
            CollectionAssert.AreEqual(new[] { 2, 3, 4, 5, 6, 7, 6, 9, 10, 11, 12, 13 }, field.ToArray<int>());
            NDArray shifted = data["1:"];
            Assert.AreSame(shifted, np.add(data[":-1"], 5, @out: shifted));
            CollectionAssert.AreEqual(new[] { 2, 7, 8, 9, 6, 11, 12, 11, 10, 15, 16, 17 }, field.ToArray<int>());
            Assert.AreEqual(dtype, shifted.dtype);
            Assert.AreEqual(1188UL, np.sum(records["tag"]).GetAtIndex<ulong>(0));
        }

        [TestMethod, TestCategory("FuzzMatrix")]
        [DataRow("<i4")]
        [DataRow(">i4")]
        public void FromFlexElementwiseFlushesSelectedItemsAcrossBufferFills(string format)
        {
            using NDScope scope = NDScope.Open();
            DType layout = np.dtype([new DTypeField("tag", DType.Byte), new DTypeField("_data", np.dtype(format)),
                new DTypeField("_mask", DType.Boolean)]);
            NDArray records = np.zeros(43, layout);
            records["tag"].fill((byte)99);
            records["_mask"]["::3"].fill(true);
            NDArray field = records["_data"];
            np.copyto(field, np.arange(43, dtype: DType.Int32));
            NDMaskedArray masked = np.ma.fromflex(records["::-1"]);
            NDArray data = masked.data;
            long previousSize = np.setbufsize(16);
            try
            {
                Assert.AreSame(data, np.negative(data, @out: data, where: masked.mask));
            }
            finally
            {
                np.setbufsize(previousSize);
            }

            // NumPy 2.5.4: only the selected reverse-run items change, including the last record.
            int[] actual = field.ToArray<int>();
            for (int i = 0; i < actual.Length; i++)
                Assert.AreEqual(i % 3 == 0 ? -i : i, actual[i], $"field item {i}");
            Assert.AreEqual(4257UL, np.sum(records["tag"]).GetAtIndex<ulong>(0));
        }

        [TestMethod, TestCategory("FuzzMatrix")]
        public void FromFlexNativeComplex64ScalarUsesTheComplex64Loop()
        {
            using NDScope scope = NDScope.Open();
            DType layout = np.dtype([new DTypeField("_data", DType.Complex64), new DTypeField("_mask", DType.Boolean)]);
            NDArray records = np.zeros(Shape.Scalar, layout);
            records["_data"].SetAtIndex(new Complex64(3f, 4f), 0);
            NDArray data = np.ma.fromflex(records).data;

            // NumPy 2.5.4 returns a complex64 scalar and compares it to a weak Python integer.
            NDArray negative = np.negative(data);
            Assert.AreEqual(DType.Complex64, negative.dtype);
            Assert.AreEqual(new Complex64(-3f, -4f), negative.GetAtIndex<Complex64>(0));
            Assert.IsFalse(np.equal(data, 3).GetAtIndex<bool>(0));
            Assert.IsTrue(np.equal(-data, negative).GetAtIndex<bool>(0));
        }

        [TestMethod, TestCategory("FuzzMatrix")]
        public void FromFlexPackedExtremaKeepsSelectedBytesAndTheOutputError()
        {
            using NDScope scope = NDScope.Open();
            DType layout = np.dtype([new DTypeField("tag", DType.Byte), new DTypeField("_data", np.dtype(">f4")),
                new DTypeField("_mask", DType.Boolean), new DTypeField("invalid", np.dtype(">i2"))]);
            NDArray records = np.zeros(9, layout);
            records["tag"].fill((byte)99);
            NDArray field = records["_data"];
            float nan = BitConverter.UInt32BitsToSingle(0x7fc00000);
            float negativeNan = BitConverter.UInt32BitsToSingle(0xffc00000);
            np.copyto(field, np.array(new[] { 0f, -0f, nan, negativeNan, 3f, -2f, -0f, 0f, -4f }));
            NDArray other = np.array(new[] { -0f, 0f, 3f, nan, nan, -5f, 0f, -0f, -3f });
            NDArray input = np.ma.fromflex(records).data;
            NDArray where = np.array(new[] { false, true, true, false, true, true, false, true, true });

            // NumPy 2.5.4: masked writes preserve the original packed bytes and their byte order.
            NDArray maximum = np.fmax(input, other);
            Assert.AreEqual(DType.Single, maximum.dtype);
            Assert.AreEqual(3f, maximum.GetAtIndex<float>(2));
            Assert.AreSame(input, np.fmin(input, other, @out: input, where: where));
            Assert.AreEqual("000000008000000040400000FFC0000040400000C0A000008000000080000000C0800000",
                Convert.ToHexString(field.tobytes()));
            Assert.AreEqual(891UL, np.sum(records["tag"]).GetAtIndex<ulong>(0));
            UFuncOutputCastingError error = Assert.ThrowsExactly<UFuncOutputCastingError>(
                () => np.add(input, input, @out: records["invalid"]));
            Assert.AreEqual("Cannot cast ufunc 'add' output from dtype('float32') to dtype('>i2') with casting rule 'same_kind'",
                error.Message);
        }

        [TestMethod, TestCategory("FuzzMatrix")]
        public void FromFlexPackedIntegerReciprocalUsesTheOriginalLoop()
        {
            using NDScope scope = NDScope.Open();
            DType layout = np.dtype([new DTypeField("tag", DType.Byte), new DTypeField("_data", np.dtype(">i4")),
                new DTypeField("_mask", DType.Boolean)]);
            NDArray records = np.zeros(5, layout);
            np.copyto(records["_data"], np.array(new[] { -3, -1, 0, 1, 5 }));
            NDArray values = np.ma.fromflex(records["::-1"]).data;
            NDArray result = np.reciprocal(values);
            Assert.AreEqual(DType.Int32, result.dtype);
            // NumPy 2.5.4 preserves the int32 division-by-zero value.
            CollectionAssert.AreEqual(new[] { 0, 1, int.MinValue, -1, 0 }, result.ToArray<int>());
        }

        [TestMethod, TestCategory("FuzzMatrix")]
        public void AlignedPackedComplex64KeepsTheNativeStrideNaNOrder()
        {
            using NDScope scope = NDScope.Open();
            DType layout = np.dtype([new DTypeField("x", DType.Complex64), new DTypeField("y", DType.Complex64),
                new DTypeField("tag", DType.Byte)]);
            NDArray records = np.zeros(37 * 8, layout);
            NDArray x = records["x"]["::8"], y = records["y"]["::8"];
            x.fill(new Complex64(BitConverter.UInt32BitsToSingle(0x7fc00011), BitConverter.UInt32BitsToSingle(0x7fc00033)));
            y.fill(new Complex64(BitConverter.UInt32BitsToSingle(0x7fc00022), BitConverter.UInt32BitsToSingle(0x7fc00044)));
            Assert.IsTrue(x.flags.aligned);
            CollectionAssert.AreEqual(new long[] { 136 }, x.strides);
            NDArray added = np.add(x, y);
            NDArray multiplied = np.multiply(x["::-1"], y);
            // NumPy's native strided loop chooses the left real-component payload.
            Assert.AreEqual(0x7fc00011u, BitConverter.SingleToUInt32Bits(added.GetAtIndex<Complex64>(0).Real));
            Assert.AreEqual("2200C07F2200C07F", Convert.ToHexString(multiplied[0].tobytes()));
        }

        [TestMethod, TestCategory("FuzzMatrix")]
        [DataRow("S3")]
        [DataRow("U2")]
        [DataRow(">U2")]
        public void FromFlexConvertsPackedFixedTextMasks(string format)
        {
            using NDScope scope = NDScope.Open();
            DType maskType = np.dtype(format);
            DType layout = np.dtype([new DTypeField("tag", DType.Byte), new DTypeField("_data", np.dtype(">i4")),
                new DTypeField("_mask", maskType)]);
            NDArray records = np.zeros(new Shape(2, 2), layout);
            np.copyto(records["_mask"], np.array(new[] { "x", "", "", "y" }, dtype: maskType).reshape(2, 2));
            NDMaskedArray masked = np.ma.fromflex(records.T["::-1"]);
            // NumPy 2.5.4: the numeric field shares its storage, while a text mask is converted to a Boolean array.
            Assert.IsTrue(np.shares_memory(records, masked.data));
            Assert.IsFalse(np.shares_memory(records, masked.mask));
            CollectionAssert.AreEqual(new long[] { 1, 2 }, masked.mask.strides);
            CollectionAssert.AreEqual(new[] { false, true, true, false }, masked.mask.ToArray<bool>());
        }

        [TestMethod, TestCategory("FuzzMatrix")]
        [DataRow("<f4", 10006534f)]
        [DataRow(">f4", 10006011f)]
        public void FromFlexReductionKeepsNumPyBufferBoundaries(string format, float expectedMasked)
        {
            using NDScope scope = NDScope.Open();
            DType layout = np.dtype([new DTypeField("tag", DType.Byte), new DTypeField("_data", np.dtype(format)),
                new DTypeField("_mask", DType.Boolean)]);
            NDArray records = np.zeros(21425, layout);
            NDArray values = records["_data"];
            values["::3"].fill(10_000_000f);
            values["1::3"].fill(1f);
            values["2::3"].fill(-10_000_000f);
            records["_mask"]["7::13"].fill(true);
            NDMaskedArray masked = np.ma.fromflex(records["::-1"]);
            NDArray data = masked.data;

            long previousSize = np.setbufsize(8192);
            try
            {
                // The NumPy 2.5.4 float32 sum is sensitive to the iterator's fill sizes.
                Assert.AreEqual(10007142f, np.sum(data, dtype: DType.Single).GetAtIndex<float>(0));
                Assert.AreEqual(expectedMasked, masked.sum(dtype: DType.Single).data.GetAtIndex<float>(0));
                Assert.AreEqual(10006589d, np.sum(data, where: np.logical_not(masked.mask), initial: -3,
                    dtype: DType.Double).GetAtIndex<double>(0));
            }
            finally
            {
                np.setbufsize(previousSize);
            }
        }

        [TestMethod, TestCategory("FuzzMatrix")]
        public void FromFlexReductionKeepsTheAlignedSliceUnbuffered()
        {
            using NDScope scope = NDScope.Open();
            DType layout = np.dtype([new DTypeField("_data", DType.Single), new DTypeField("_mask", DType.Boolean)]);
            NDArray records = np.zeros(4 * 21425, layout);
            NDArray field = np.ma.fromflex(records).data["::4"];
            Assert.IsTrue(field.flags.aligned);
            CollectionAssert.AreEqual(new long[] { 20 }, field.strides);
            float[] inputs = new float[21425];
            float[] sample = [-1e20f, -1e9f, 0.5f, 1e9f, 1e20f];
            uint state = 114;
            for (int i = 0; i < inputs.Length; i++)
            {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                inputs[i] = sample[state % 5];
            }
            np.copyto(field, np.array(inputs));

            long previousSize = np.setbufsize(16);
            try
            {
                // NumPy 2.5.4 calls the pairwise loop once when the native 20-byte step is aligned.
                Assert.AreEqual(-493368884, BitConverter.SingleToInt32Bits(np.sum(field).GetAtIndex<float>(0)));
                NDArray output = field[":3"];
                NDArray rows = np.array(new float[,] { { 1, 2, 3 }, { 10, 20, 30 } });
                Assert.AreSame(output, np.sum(rows, axis: 0, @out: output));
                CollectionAssert.AreEqual(new[] { 11f, 22f, 33f }, output.ToArray<float>());
                Assert.AreEqual(0f, records["_data"].GetAtIndex<float>(1));

                DType doublesLayout = np.dtype([new DTypeField("tag", DType.Byte), new DTypeField("value", DType.Double)]);
                NDArray doubles = np.zeros(512, doublesLayout)["value"]["7::8"];
                Assert.IsTrue(doubles.flags.aligned);
                CollectionAssert.AreEqual(new long[] { 72 }, doubles.strides);
                double[] pattern = [-1e16, -1, 1e16, 1, 1];
                for (int i = 0; i < 64; i++)
                    doubles.SetAtIndex(pattern[i % pattern.Length], i);
                Assert.AreEqual(2d, np.sum(doubles).GetAtIndex<double>(0));
            }
            finally
            {
                np.setbufsize(previousSize);
            }
        }

        [TestMethod, TestCategory("FuzzMatrix")]
        public void ProductKeepsTheTextLoopForAPackedOutput()
        {
            using NDScope scope = NDScope.Open();
            DType layout = np.dtype([new DTypeField("tag", DType.Byte), new DTypeField("value", np.dtype(">U3"))]);
            NDArray records = np.zeros(2, layout);
            records["tag"].fill((byte)99);
            NDArray output = records["value"];
            NDArray input = np.array(new[,] { { 1, 2 }, { 3, 4 } });
            Assert.AreSame(output, np.prod(input, axis: 0, @out: output));
            Assert.AreEqual("000000310000003100000031000000320000003200000032", Convert.ToHexString(output.tobytes()).ToLowerInvariant());
            CollectionAssert.AreEqual(new byte[] { 99, 99 }, records["tag"].ToArray<byte>());
        }

        [TestMethod]
        public void FromFlexPackedFieldsAliasTheRecordBuffer()
        {
            using NDScope scope = NDScope.Open();
            NDArray values = np.array(new[] { 5, 7 });
            NDArray packed = np.ma.array(values, mask: new[] { false, true }).toflex();
            NDMaskedArray rebuilt = np.ma.fromflex(packed);
            using NDArray data = rebuilt.data;
            using NDArray mask = rebuilt.mask;
            using NDArray dataField = packed["_data"];
            using NDArray maskField = packed["_mask"];

            CollectionAssert.AreEqual(new long[] { 5 }, data.strides);
            CollectionAssert.AreEqual(new long[] { 5 }, mask.strides);
            Assert.IsTrue(np.shares_memory(data, packed));
            Assert.IsTrue(np.shares_memory(mask, packed));
            Assert.IsFalse(np.shares_memory(data, mask));
            Assert.IsFalse(data.flags.aligned);
            Assert.IsTrue(mask.flags.aligned);
            BufferError dlpack = Assert.ThrowsExactly<BufferError>(() => data.__dlpack__());
            Assert.AreEqual("DLPack only supports strides which are a multiple of itemsize.", dlpack.Message);
            data.SetAtIndex(19, 1);
            mask[1] = false;
            Assert.AreEqual(19, dataField.GetAtIndex<int>(1));
            Assert.IsFalse(maskField.GetAtIndex<bool>(1));
            data[0] = 11;
            Assert.AreEqual(11, dataField.GetAtIndex<int>(0));

            using NDArray reversed = data["::-1"];
            using NDArray copied = reversed.copy();
            CollectionAssert.AreEqual(new long[] { -5 }, reversed.strides);
            Assert.IsFalse(np.shares_memory(copied, data));
            CollectionAssert.AreEqual(new[] { 19, 11 }, copied.ToArray<int>());
            using NumSharp.Interop.DLPackCapsule capsule = reversed.__dlpack__(max_version: (1, 0), copy: true);
            using NDArray exported = np.from_dlpack(capsule);
            CollectionAssert.AreEqual(new[] { 19, 11 }, exported.ToArray<int>());
            packed.Dispose();
            Assert.AreEqual(19, reversed.GetAtIndex<int>(0));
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
        [DataRow(2, 2, "010101010000000001010000")]
        [DataRow(1, 3, "010101010101000000000000010101010101")]
        [DataRow(3, 2, "010101010000000001010000")]
        public void FromFlexCastsNamedFieldsInsideSubarrayRuns(int inputCount, int outputCount, string expected)
        {
            using NDScope scope = NDScope.Open();
            DType inputValue = np.dtype([new DTypeField("x", np.dtype(">f4"))]);
            DType outputValue = np.dtype([new DTypeField("x", DType.Int32), new DTypeField("y", DType.Int32)]);
            DType input = np.dtype([new DTypeField("l", np.dtype(inputValue, [1L]))]);
            DType output = np.dtype([new DTypeField("l", outputValue)]);
            DType data = np.dtype([new DTypeField("a", np.dtype(output, [(long)outputCount]))]);
            DType mask = np.dtype([new DTypeField("m", np.dtype(input, [(long)inputCount]))]);
            DType layout = np.dtype([new DTypeField("_data", data), new DTypeField("_mask", mask)]);
            NDArray records = np.zeros(3, layout);
            NDArray values = records["_mask"]["m"]["l"]["x"];
            values[0].fill(2f);
            values[2, 0].fill(3f);
            NDMaskedArray masked = np.ma.fromflex(records);
            Assert.AreEqual(expected, Convert.ToHexString(masked.mask.tobytes()));
        }

        [TestMethod, TestCategory("FuzzMatrix")]
        public void FromFlexReshapesAnEmptyMaskAroundTheZeroExtent()
        {
            using NDScope scope = NDScope.Open();
            DType layout = np.dtype([new DTypeField("_data", np.dtype(DType.Int32, [2L])),
                new DTypeField("_mask", DType.Boolean)]);
            NDMaskedArray masked = np.ma.fromflex(np.zeros(new Shape(2, 0), layout));
            CollectionAssert.AreEqual(new long[] { 2, 0, 2 }, masked.mask.shape);
            // NumPy 2.5.4's mask reshape does not multiply the leading stride by the zero extent.
            CollectionAssert.AreEqual(new long[] { 2, 2, 1 }, masked.mask.strides);
        }

        [TestMethod, TestCategory("FuzzMatrix")]
        public void ZeroWidthRecordFieldRetainsReadOnlyByteGeometry()
        {
            using NDScope scope = NDScope.Open();
            DType empty = np.dtype(Array.Empty<DTypeField>());
            DType layout = np.dtype([new DTypeField("value", DType.Int32), new DTypeField("empty", empty)]);
            NDArray records = np.zeros(4, layout);
            records.flags.writeable = false;
            NDArray field = records["::-1"]["empty"];
            // NumPy 2.5.4 retains the negative record stride even though each field occupies zero bytes.
            Assert.AreEqual(empty, field.dtype);
            CollectionAssert.AreEqual(new long[] { 4 }, field.shape);
            CollectionAssert.AreEqual(new long[] { -4 }, field.strides);
            Assert.IsFalse(field.flags.owndata);
            Assert.IsFalse(field.flags.writeable);
            Assert.IsTrue(np.shares_memory(field, records));
            CollectionAssert.AreEqual(new long[] { 0 }, field.copy().strides);
            records.Dispose();
            Assert.AreEqual(0, field.tobytes().Length);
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

        [TestMethod, TestCategory("FuzzMatrix")]
        public void FromFlexStridedDLPackRetainsOriginalBuffer()
        {
            using NDScope scope = NDScope.Open();
            NDArray packed = np.ma.array(np.arange(10, dtype: DType.Int32)).toflex();
            NDMaskedArray rebuilt = np.ma.fromflex(packed);
            using (NDArray field = rebuilt._data)
            {
                using NDArray everyFourth = field["::4"];
                using NumSharp.Interop.DLPackCapsule capsule = everyFourth.__dlpack__(max_version: (1, 0), copy: false);
                everyFourth.Dispose();
                field.Dispose();
                rebuilt._mask.Dispose();
                packed.Dispose();
                using NDArray imported = np.from_dlpack(capsule);
                CollectionAssert.AreEqual(new long[] { 20 }, imported.strides);
                CollectionAssert.AreEqual(new[] { 0, 4, 8 }, imported.ToArray<int>());
                imported.SetAtIndex(9, 2);
                Assert.AreEqual(9, imported.GetAtIndex<int>(2));
            }
        }

        [TestMethod, TestCategory("FuzzMatrix")]
        public void SwappedFieldsKeepByteOrderDuringRavelFlattenAndResize()
        {
            using NDScope scope = NDScope.Open();
            NDArray owner = np.arange(1, 7, dtype: DType.Int32).reshape(3, 2).T.copy('F');
            NDArray field = owner.getfield(np.dtype(">i4"));
            using NDArray raveled = field.ravel('F');
            using NDArray flattened = field.flatten('K');
            int[] expected = [16777216, 33554432, 50331648, 67108864, 83886080, 100663296];
            // The source is the transpose of a C-order 3x2 array, hence its F-order byte stream is the original order.
            CollectionAssert.AreEqual(expected, raveled.ToArray<int>());
            CollectionAssert.AreEqual(expected, flattened.ToArray<int>());
            CollectionAssert.AreEqual(new long[] { 4 }, raveled.strides);
            Assert.IsTrue(np.shares_memory(raveled, owner));
            Assert.IsFalse(np.shares_memory(flattened, owner));
            Assert.AreEqual(field.dtype, flattened.dtype);
            field.resize(new Shape(1, 6));
            CollectionAssert.AreEqual(new long[] { 4, 4 }, field.strides);
            field.fill(9);
            Assert.AreEqual(150994944, owner.GetInt32(1, 2));
            flattened.resize(new Shape(7), refcheck: false);
            Assert.AreEqual(field.dtype, flattened.dtype);
            Assert.AreEqual(100663296, flattened.GetAtIndex<int>(5));
            Assert.AreEqual(0, flattened.GetAtIndex<int>(6));
            flattened.flags.writeable = false;
            flattened.resize(new Shape(8), refcheck: false);
            Assert.IsFalse(flattened.flags.writeable);
            Assert.AreEqual(100663296, flattened.GetAtIndex<int>(5));
            Assert.ThrowsExactly<ValueError>(() => flattened.SetAtIndex(0, 0));
        }

        [TestMethod, TestCategory("FuzzMatrix")]
        public void SameSizeResizeKeepsSwappedMappingReadOnly()
        {
            string path = Path.GetTempFileName();
            try
            {
                using NDArray bytes = np.arange(3, dtype: DType.Int32);
                File.WriteAllBytes(path, bytes.tobytes());
                using NDArray mapping = np.memmap(path, dtype: DType.Int32, mode: "r", shape: new Shape(3));
                using NDArray field = mapping.getfield(np.dtype(">i4"));
                field.resize(new Shape(1, 3));
                CollectionAssert.AreEqual(new long[] { 12, 4 }, field.strides);
                Assert.IsFalse(field.flags.writeable);
                Assert.ThrowsExactly<ValueError>(() => field.SetAtIndex(1, 1));
            }
            finally
            {
                File.Delete(path);
            }
        }

        [TestMethod, TestCategory("FuzzMatrix")]
        public void CopyToPackedRecordFieldLeavesTheDestinationPaddingUntouched()
        {
            using NDScope scope = NDScope.Open();
            DType inner = np.dtype([new DTypeField("a", DType.Int16, offset: 0),
                new DTypeField("b", DType.Int32, offset: 4)], itemsize: 12);
            DType outer = np.dtype([new DTypeField("inner", inner), new DTypeField("tag", DType.Byte)]);
            NDArray records = np.zeros(Shape.Vector(2), outer);
            records.view(DType.Byte).fill((byte)0x5a);
            NDArray source = np.zeros(Shape.Vector(2), inner);
            source.view(DType.Byte).fill((byte)0xbc);
            using NDArray field = records["inner"];
            np.copyto(field, source);

            byte[] cell = [0xbc, 0xbc, 0x5a, 0x5a, 0xbc, 0xbc, 0xbc, 0xbc, 0x5a, 0x5a, 0x5a, 0x5a, 0x5a];
            byte[] expected = [..cell, ..cell];
            CollectionAssert.AreEqual(new long[] { 13 }, field.strides);
            CollectionAssert.AreEqual(expected, records.tobytes());
        }
    }
}
