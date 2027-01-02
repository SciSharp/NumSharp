using Microsoft.VisualStudio.TestTools.UnitTesting;
using NumSharp.Backends;

namespace NumSharp.Tests.Fuzz
{
    public partial class FuzzCorpusTests
    {
        [TestMethod, TestCategory("FuzzMatrix")]
        public void MaskedRecordSlots() => RunCorpus("masked_record_slots.jsonl", minimumSelected: 399);

        [TestMethod, TestCategory("FuzzMatrix")]
        public void MaskedRecordEqualitySeparatesAnInheritedBooleanMask()
        {
            using NDScope scope = NDScope.Open();
            NDMaskedRecords source = np.ma.mrecords.fromarrays([new[] { 1, 2 }], names: "x");
            source.__array_finalize__(np.ma.array(new[] { 0, 0 }, mask: new[] { true, false }));
            using NDArray initial = source._mask;
            NDMaskedArray result = (NDMaskedArray)source.__eq__(source);

            CollectionAssert.AreEqual(new[] { true, false }, result._mask.ToArray<bool>());
            Assert.IsFalse(np.shares_memory(initial, result._mask));
            initial.SetAtIndex(false, 0);
            Assert.IsTrue(result._mask.GetAtIndex<bool>(0));

            NDMaskedArray clear = (NDMaskedArray)source.__eq__(source);
            Assert.IsNull(clear._mask);
        }

        [TestMethod, TestCategory("FuzzMatrix")]
        public void MaskedRecordInPlaceFailureKeepsTheUpdatedBooleanMask()
        {
            using NDScope scope = NDScope.Open();
            NDMaskedRecords target = np.ma.mrecords.fromarrays([new[] { 1, 2 }, new[] { 3, 4 }], names: "x,y");
            target.__array_finalize__(np.ma.array(new[] { 0, 0 }, mask: new[] { false, true }));
            using NDArray flags = target._mask;
            NDMaskedArray other = np.ma.array(new[] { 3, 4 }, mask: new[] { true, true });

            UFuncNoLoopError error = Assert.ThrowsExactly<UFuncNoLoopError>(() => target.__iadd__(other));
            StringAssert.Contains(error.Message, "numpy.record");
            CollectionAssert.AreEqual(new[] { true, true }, flags.ToArray<bool>());
        }

        [TestMethod, TestCategory("FuzzMatrix")]
        public void MaskedRecordComparisonFillsFromAPackedSubarrayView()
        {
            using NDScope scope = NDScope.Open();
            DType subarray = np.dtype(DType.Int16, [2]);
            DType recordType = np.dtype([new DTypeField("x", subarray)]);
            NDArray plain = np.zeros(2, recordType);
            np.copyto(plain["x"], np.array(new short[,] { { 1, 2 }, { 3, 4 } }));
            NDMaskedRecords source = np.ma.mrecords.fromrecords(plain);
            DType packedType = np.dtype([new DTypeField("tag", DType.Byte), new DTypeField("record", recordType)]);
            NDArray packed = np.zeros(2, packedType)["record"];
            np.copyto(packed, plain);

            NDMaskedArray result = (NDMaskedArray)source.__eq__(packed);
            CollectionAssert.AreEqual(new[] { true, true }, result._data.ToArray<bool>());
            CollectionAssert.AreEqual(new[] { false, false }, result._mask.ToArray<bool>());
        }

        [TestMethod, TestCategory("FuzzMatrix")]
        public void MaskedRecordTypedOperatorsPreserveReflectedSlotOrder()
        {
            using NDScope scope = NDScope.Open();
            NDMaskedRecords records = np.ma.mrecords.fromarrays([np.array(new[] { 1, 2 })], names: "x");
            NDArray floats = np.array(new[] { 1.0, 2.0 });
            const string record = "dtype((numpy.record, [('x', '<i4')]))";
            const string noSubtract = "ufunc 'subtract' did not contain a loop with signature matching types";

            Assert.AreEqual($"{noSubtract} ({record}, dtype('float64')) -> None",
                Assert.ThrowsExactly<UFuncNoLoopError>(() => _ = records - floats).Message);
            Assert.AreEqual($"{noSubtract} (dtype('float64'), {record}) -> None",
                Assert.ThrowsExactly<UFuncNoLoopError>(() => _ = floats - records).Message);
            Assert.AreEqual($"{noSubtract} (dtype('int64'), {record}) -> None",
                Assert.ThrowsExactly<UFuncNoLoopError>(() => _ = 1 - records).Message);
            Assert.AreEqual("'<' not supported between instances of 'MaskedRecords' and 'MaskedRecords'",
                Assert.ThrowsExactly<TypeError>(() => _ = records < records).Message);
        }
    }
}
