using System;
using System.IO;
using System.Numerics;

namespace NumSharp.Tests.DTypes
{
    [TestClass]
    public class TemporalStorageTests
    {
        [DataRow("M8[Y]")]
        [DataRow("M8[2D]")]
        [DataRow("m8[s]")]
        [DataRow("m8[7h]")]
        [TestMethod]
        public void TypedCountsAndReverseViewsKeepTheDescriptor(string spelling)
        {
            DType dtype = np.dtype(spelling);
            long[] counts = { 0, -1, long.MinValue, 13 };
            using NDArray input = np.array(counts, dtype);
            Assert.AreEqual(dtype, input.dtype);
            Assert.AreEqual(32L, input.nbytes);
            using NDArray reversed = input["::-1"];
            using NDArray copy = reversed.copy();
            using NDArray raw = copy.view(DType.Int64);
            Assert.AreEqual(dtype, reversed.dtype);
            Assert.AreEqual(dtype, copy.dtype);
            CollectionAssert.AreEqual(new long[] { 13, long.MinValue, -1, 0 }, raw.ToArray<long>());

            using NDArray otherUnits = reversed.view(dtype.kind == 'M' ? "M8[10s]" : "m8[10s]");
            Assert.AreEqual(("s", 10), np.datetime_data(otherUnits.dtype));
            Assert.AreEqual(dtype, reversed.dtype);
        }

        [TestMethod]
        public void TypedTemporalPayloadsAndNaTStayInline()
        {
            using NDArray array = np.array(new[] { new DateTime64Value(1), DateTime64Value.NaT }, np.dtype("M8[ns]"));
            Assert.AreEqual(("ns", 1), np.datetime_data(array.dtype));
            Assert.AreEqual(1L, array.GetAtIndex<DateTime64Value>(0).Ticks);
            Assert.IsTrue(array.GetAtIndex<DateTime64Value>(1).IsNaT);
            using NDArray duration = array.astype("m8[5D]");
            Assert.AreEqual(("D", 5), np.datetime_data(duration.dtype));
            Assert.IsTrue(duration.ToArray<TimeDelta64Value>()[1].IsNaT);
            Assert.AreEqual(1L, duration.GetAtIndex<TimeDelta64Value>(0).Ticks);

            Array erased = new[,] { { new DateTime64Value(1), DateTime64Value.NaT } };
            using NDArray generic = erased;
            using NDArray calendar = np.array(erased, np.dtype("M8[Y]"));
            Assert.AreEqual(("generic", 1), np.datetime_data(generic.dtype));
            Assert.AreEqual(("Y", 1), np.datetime_data(calendar.dtype));
            CheckCounts(calendar, 1, long.MinValue);
        }

        [TestMethod]
        public void FullAndFullLikePackTemporalScalarsOnceAndKeepTheLayout()
        {
            DType days = np.dtype("M8[D]");
            using NDArray dates = np.full((2, 3), "1970-01-06", days, order: 'F');
            Assert.AreEqual(days, dates.dtype);
            Assert.IsTrue(dates.flags.f_contiguous);
            CheckCounts(dates, 5, 5, 5, 5, 5, 5);

            using NDArray hours = np.array("1970-01-06T18", np.dtype("M8[h]"));
            using NDArray converted = np.full_like(dates, hours);
            Assert.IsTrue(converted.flags.f_contiguous);
            CheckCounts(converted, 5, 5, 5, 5, 5, 5);

            using NDArray duration = np.full(2, null, np.dtype("m8[h]"));
            CheckCounts(duration, long.MinValue, long.MinValue);
            using NDArray nanDuration = np.full(2, double.NaN, np.dtype("m8[h]"));
            CheckCounts(nanDuration, long.MinValue, long.MinValue);
            using NDArray counts = np.full(2, 1.5, days);
            CheckCounts(counts, 1, 1);
            using NDArray empty = np.full(0, "not a date", days);
            Assert.AreEqual(days, empty.dtype);
            Assert.AreEqual(0L, empty.size);
            Assert.ThrowsExactly<ValueError>(() => np.full(0, 1.5, np.dtype("m8[h]")));
            Assert.ThrowsExactly<ValueError>(() => np.full(0, Complex.ImaginaryOne, np.dtype("m8[h]")));
            Assert.ThrowsExactly<OverflowError>(() => np.full(0, BigInteger.One << 63, np.dtype("m8[h]")));
            Assert.ThrowsExactly<OverflowError>(() => np.full(0, 1UL << 63, np.dtype("m8[h]")));
            Assert.AreEqual("Cannot convert from specific units to generic units in NumPy datetimes or timedeltas",
                Assert.ThrowsExactly<ValueError>(() => np.full(0, hours, np.dtype("M8"))).Message);
        }

        [TestMethod]
        public void GenFromTxtParsesDateFieldsAndRetainsTheirUnits()
        {
            using NDArray dates = (NDArray)np.genfromtxt(new[] { "1970-01-06", "NaT" }, dtype: "M8[D]");
            CheckCounts(dates, 5, long.MinValue);
            using NDArray inferred = (NDArray)np.genfromtxt(new[] { "1970-01-06", "NaT" }, dtype: "M8");
            Assert.AreEqual(np.dtype("M8[D]"), inferred.dtype);
            CheckCounts(inferred, 5, long.MinValue);
            Assert.AreEqual("Cannot create a NumPy datetime other than NaT with generic units",
                Assert.ThrowsExactly<ValueError>(() => np.genfromtxt(new[] { "bad", "NaT" }, dtype: "M8")).Message);
            Assert.AreEqual("Error parsing datetime string \"bad\" at position 0",
                Assert.ThrowsExactly<ValueError>(() => np.genfromtxt(new[] { "bad", "1970-01-06" }, dtype: "M8")).Message);
            using NDArray records = (NDArray)np.genfromtxt(new[] { "2,1970-01-06", "3," },
                dtype: "i4,>M8[D]", delimiter: ",");
            CollectionAssert.AreEqual(Convert.FromHexString("020000000000000000000005030000008000000000000000"), records.tobytes());
            Assert.AreEqual(">M8[D]", records.dtype.fields["f1"].Item1.str);
        }

        [TestMethod]
        public void CalendarCastsUseCivilMonthsAndTimedeltasAverageTheLeapCycle()
        {
            using NDArray dates = np.array(new long[] { -1, 0, 31, 365, 10957, 11016, 11017, long.MinValue }, np.dtype("M8[D]"));
            using NDArray months = dates.astype("M8[M]");
            using NDArray years = dates.astype("M8[2Y]");
            using NDArray monthsAsDays = months.astype("M8[D]");
            CheckCounts(months, -1, 0, 1, 12, 360, 361, 362, long.MinValue);
            CheckCounts(years, -1, 0, 0, 0, 15, 15, 15, long.MinValue);
            CheckCounts(monthsAsDays, -31, 0, 31, 365, 10957, 10988, 11017, long.MinValue);

            using NDArray durations = np.array(new long[] { -401, -1, 0, 1, 400, long.MinValue }, np.dtype("m8[Y]"));
            using NDArray days = durations.astype("m8[D]");
            CheckCounts(days, -146463, -366, 0, 365, 146097, long.MinValue);
            Assert.ThrowsExactly<InvalidCastException>(() => durations.astype("m8[D]", casting: "safe"));
        }

        [TestMethod]
        public void LinearCastsFloorNegativesRejectOverflowAndKeepStridedLayout()
        {
            using NDArray input = np.array(new long[,] { { 0, -60001, 120000 }, { 300000, long.MinValue, -1 } }, np.dtype("M8[ms]"));
            using NDArray transposed = input.T;
            using NDArray reversed = transposed["::-1, :"];
            using NDArray minutes = reversed.astype("M8[m]");
            Assert.IsTrue(minutes.Shape.IsFContiguous);
            CheckCounts(minutes, 2, -1, -2, long.MinValue, 0, 5);
            Assert.AreSame(minutes, minutes.astype("M8", copy: false));
            using NDArray seconds = np.array(new[] { long.MaxValue }, np.dtype("M8[s]"));
            Assert.ThrowsExactly<OverflowError>(() => seconds.astype("M8[ns]"));
        }

        [TestMethod]
        public void AsArrayResolvesUnitChangesEvenWhenTheStorageTypeMatches()
        {
            using NDArray input = np.array(new long[] { 1, -1, long.MinValue }, np.dtype("M8[s]"));
            using NDArray milliseconds = np.asarray(input, dtype: "M8[ms]");
            Assert.AreEqual(("ms", 1), np.datetime_data(milliseconds.dtype));
            CheckCounts(milliseconds, 1000, -1000, long.MinValue);
            Assert.ThrowsExactly<ArgumentException>(() => np.asarray(input, dtype: "M8[ms]", copy: false));
        }

        [TestMethod]
        public void NumericNdarrayCastsCanUseGenericDatetimeUnits()
        {
            using NDArray counts = np.array(new long[] { 1, -1, long.MinValue });
            using NDArray cast = counts.astype("M8");
            using NDArray converted = np.asarray(counts, dtype: "M8");
            Assert.AreEqual(("generic", 1), np.datetime_data(cast.dtype));
            CheckCounts(cast, 1, -1, long.MinValue);
            CheckCounts(converted, 1, -1, long.MinValue);
        }

        [TestMethod]
        public void IsoDatesInferPrecisionAndHandleOffsetsAndMissingValues()
        {
            using NDArray dates = np.array(new[] { "1969-12-31T23:59:59.999999", "2024-03", "NaT", null }, np.dtype("M8"));
            Assert.AreEqual(("us", 1), np.datetime_data(dates.dtype));
            CheckCounts(dates, -1, 1709251200000000, long.MinValue, long.MinValue);
            using NDArray offset = np.array("1970-01-01T00:01:00+01:00", np.dtype("M8[m]"));
            CheckCounts(offset, -59);
            using NDArray durations = np.array(new[] { "-7", "NaT", null }, np.dtype("m8[2D]"));
            CheckCounts(durations, -7, long.MinValue, long.MinValue);
            Assert.ThrowsExactly<ValueError>(() => np.array("1900-02-29", np.dtype("M8[D]")));
            Assert.ThrowsExactly<ValueError>(() => np.array(new object[] { 1, -1, null }, np.dtype("M8")));
        }

        [TestMethod]
        public void MaskedAssignmentConvertsOnlySelectedCellsAndReportsOverflowInOrder()
        {
            using NDArray input = np.array(new long[] { 1, long.MaxValue, 2 }, np.dtype("M8[s]"));
            using NDArray output = np.array(new long[] { -7, -7, -7 }, np.dtype("M8[ns]"));
            using NDArray mask = np.array(new[] { true, false, true });
            np.copyto(output, input, where: mask);
            CheckCounts(output, 1_000_000_000, -7, 2_000_000_000);

            using NDArray partial = np.array(new long[] { -7, -7, -7 }, np.dtype("M8[ns]"));
            using NDArray all = np.array(new[] { true, true, true });
            Assert.ThrowsExactly<OverflowError>(() => np.copyto(partial, input, where: all));
            CheckCounts(partial, 1_000_000_000, -7, -7);

            using NDArray seconds = np.array(new long[] { 1, -1 }, np.dtype("M8[s]"));
            output["1:"] = seconds;
            CheckCounts(output, 1_000_000_000, 1_000_000_000, -1_000_000_000);
        }

        [TestMethod]
        public void BasicAssignmentPacksLiteralsAndUsesCastsForZeroDimensionalArrays()
        {
            using NDArray dates = np.zeros(3, np.dtype("M8[D]"));
            dates[0] = "1970-01-03";
            dates["1:"] = (NDArray)null;
            CheckCounts(dates, 2, long.MinValue, long.MinValue);
            Assert.ThrowsExactly<ValueError>(() => dates[0] = 1.25);
            Assert.ThrowsExactly<ValueError>(() => dates["1:"] = 1.25);
            using NDArray scalarArray = np.array(1.25);
            dates[0] = scalarArray;
            dates["1:"] = "1969-12-30";
            CheckCounts(dates, 1, -2, -2);
            using NDArray numpyScalar = NDArray.Scalar(2.75f);
            dates[1] = numpyScalar;
            CheckCounts(dates, 1, 2, -2);
        }

        [TestMethod]
        public void NumPyBigEndianFortranFileAndNativeMappedFileRoundTrip()
        {
            const string fileBytes = "k05VTVBZAQB2AHsnZGVzY3InOiAnPk04WzVtXScsICdmb3J0cmFuX29yZGVyJzogVHJ1ZSwgJ3NoYXBlJzogKDIsIDMpLCB9ICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAoAAAAAAAAAAAAAAAAAAAAB//////////8AAAAAAAAAA4AAAAAAAAAA//////////s=";
            using MemoryStream file = new(Convert.FromBase64String(fileBytes));
            using NDArray imported = (NDArray)np.load(file);
            Assert.AreEqual(("m", 5), np.datetime_data(imported.dtype));
            Assert.IsTrue(imported.Shape.IsFContiguous);
            CheckCounts(imported, 0, -1, long.MinValue, 1, 3, -5);

            string path = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N") + ".npy");
            try
            {
                np.save(path, imported);
                using (NDMemmap mapped = (NDMemmap)np.load(path, mmap_mode: "r+"))
                {
                    Assert.AreEqual(imported.dtype, mapped.dtype);
                    using NDArray payload = mapped.view(DType.Int64);
                    payload.SetAtIndex(15L, 0);
                    mapped.flush();
                }
                using NDArray loaded = (NDArray)np.load(path);
                Assert.AreEqual(imported.dtype, loaded.dtype);
                Assert.IsTrue(loaded.Shape.IsFContiguous);
                CheckCounts(loaded, 15, -1, long.MinValue, 1, 3, -5);
            }
            finally
            {
                File.Delete(path);
            }
        }

        private static void CheckCounts(NDArray temporal, params long[] expected)
        {
            using NDArray raw = temporal.view(DType.Int64);
            CollectionAssert.AreEqual(expected, raw.ToArray<long>());
        }
    }
}
