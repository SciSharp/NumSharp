using System;

namespace NumSharp.Tests.DTypes
{
    [TestClass]
    public class BusinessDayTests
    {
        [TestMethod]
        public void CountBroadcastsAndPreservesTheDirectionalEndpointRule()
        {
            using NDArray leftValues = np.array(new[] { "2024-03-29", "2024-04-08", "2024-04-01" }, np.dtype("M8[D]"));
            using NDArray left = leftValues.reshape(3, 1);
            string[] right = { "2024-04-03", "2024-04-02", "2024-03-29" };
            using NDArray holidays = np.array(new[] { "2024-04-01", "NaT", "2024-03-30", "2024-04-01" }, np.dtype("M8[D]"));
            NDBusinessDayCalendar calendar = np.busdaycalendar(holidays: holidays);
            using NDArray counts = np.busday_count(left, right, busdaycal: calendar);
            CollectionAssert.AreEqual(new long[] { 2, 1, 0, -3, -4, -5, 1, 0, 0 }, counts.ToArray<long>());
            using NDArray normalized = calendar.holidays;
            using NDArray normalizedText = np.datetime_as_string(normalized);
            Assert.AreEqual(1L, normalized.size);
            Assert.AreEqual("2024-04-01", normalizedText.GetAtIndex(0));
            Assert.AreEqual(4L, holidays.size);
        }

        [DataRow("forward", "2024-04-04", "2024-03-28", "2024-04-03")]
        [DataRow("backward", "2024-04-03", "2024-03-27", "2024-04-02")]
        [DataRow("modifiedfollowing", "2024-04-03", "2024-03-27", "2024-04-03")]
        [DataRow("modifiedpreceding", "2024-04-03", "2024-03-27", "2024-04-03")]
        [DataRow("nat", "NaT", "NaT", "NaT")]
        [TestMethod]
        public void OffsetRollsBeforeSkippingWholeWeeksAndHolidays(string roll, string a, string b, string c)
        {
            using NDArray input = np.array(new[] { "2024-03-30", "2024-03-31", "2024-04-01" }, np.dtype("M8[D]"));
            using NDArray offsets = np.array(new[] { 2, -2, 1 });
            using NDArray shifted = np.busday_offset(input, offsets, roll, holidays: new[] { "2024-04-01" });
            using NDArray text = np.datetime_as_string(shifted);
            Assert.AreEqual(np.dtype("M8[D]"), shifted.dtype);
            Assert.AreEqual(a, text.GetAtIndex(0));
            Assert.AreEqual(b, text.GetAtIndex(1));
            Assert.AreEqual(c, text.GetAtIndex(2));
        }

        [TestMethod]
        public void CountAndOffsetWriteToCompatibleStridedOutputs()
        {
            using NDArray starts = np.array(new[] { "2024-03-29", "2024-03-30", "2024-03-31" }, np.dtype("M8[D]"));
            using NDArray counts = np.full(6, -1.0);
            using NDArray spacedCounts = counts["::2"];
            using NDArray finishes = np.array(new[] { "2024-04-02", "2024-04-03", "2024-04-04" }, np.dtype("M8[D]"));
            Assert.AreSame(spacedCounts, np.busday_count(starts, finishes, @out: spacedCounts));
            CollectionAssert.AreEqual(new double[] { 2, -1, 2, -1, 3, -1 }, counts.ToArray<double>());
            using NDArray offsets = np.array(new[] { 1, 1, 1 });
            using NDArray rawDates = np.full(6, -1L);
            using NDArray allDates = rawDates.view(np.dtype("M8[h]"));
            using NDArray spacedDates = allDates["5:0:-2"];
            Assert.AreSame(spacedDates, np.busday_offset(starts, offsets, "following", @out: spacedDates));
            using NDArray text = np.datetime_as_string(spacedDates);
            Assert.AreEqual("2024-04-01T00", text.GetAtIndex(0));
            Assert.AreEqual("2024-04-02T00", text.GetAtIndex(1));
            Assert.AreEqual("2024-04-02T00", text.GetAtIndex(2));
            Assert.AreEqual(-1L, rawDates.GetAtIndex(4));
        }

        [TestMethod]
        public void WeekmasksAcceptNumericSequencesAndUtf8Bytes()
        {
            NDBusinessDayCalendar numeric = np.busdaycalendar(new[] { 2, 0, 0, 0, 0, 0, 1 });
            NDBusinessDayCalendar encoded = np.busdaycalendar(new byte[] { 77, 111, 110, 83, 117, 110 });
            using NDArray actualNumeric = numeric.weekmask;
            using NDArray actualEncoded = encoded.weekmask;
            bool[] expected = { true, false, false, false, false, false, true };
            CollectionAssert.AreEqual(expected, actualNumeric.ToArray<bool>());
            CollectionAssert.AreEqual(expected, actualEncoded.ToArray<bool>());
            using NDArray invalidHolidays = np.empty(new Shape(0, 2), np.dtype("M8[D]"));
            Assert.AreEqual("holidays must be a provided as a one-dimensional array",
                Assert.ThrowsExactly<ValueError>(() => np.busdaycalendar(holidays: invalidHolidays)).Message);
        }

        [TestMethod]
        public void DateArrayAndOffsetArrayArgumentsUseSafeCasting()
        {
            using NDArray text = np.array(new[] { "2024-04-01" });
            using NDArray invalidHolidays = np.empty(new Shape(0, 2), np.dtype("M8[h]"));
            using NDArray invalidOffsets = np.array(new[] { 1.0 });
            Assert.AreEqual("Iterator operand 0 dtype could not be cast from dtype('<U10') to dtype('<M8[D]') according to the rule 'safe'",
                Assert.ThrowsExactly<TypeError>(() => np.busday_offset(text, 1)).Message);
            Assert.AreEqual("Iterator operand 1 dtype could not be cast from dtype('<M8[m]') to dtype('<M8[D]') according to the rule 'safe'",
                Assert.ThrowsExactly<TypeError>(() => np.busday_count("2024-04-01", new[] { "2024-04-01T00:00" })).Message);
            Assert.AreEqual("Cannot safely convert provided holidays input into an array of dates",
                Assert.ThrowsExactly<ValueError>(() => np.busdaycalendar(holidays: invalidHolidays)).Message);
            Assert.AreEqual("Cannot cast array data from dtype('float64') to dtype('int64') according to the rule 'safe'",
                Assert.ThrowsExactly<TypeError>(() => np.busday_offset("2024-04-01", invalidOffsets)).Message);
            Assert.AreEqual("the business day weekmask must have at least one valid business day",
                Assert.ThrowsExactly<ValueError>(() => np.busday_count("2024-04-01", "2024-04-02", "0000000")).Message);
            using NDArray offset = np.busday_offset("2024-04-01", new[] { 1.0 });
            using NDArray formatted = np.datetime_as_string(offset);
            Assert.AreEqual("2024-04-02", formatted.GetAtIndex(0));
        }

        [TestMethod]
        public void OffsetAdvancesOverlappingDateViewsInIterationOrder()
        {
            using NDArray dates = np.array(new[] { "2024-04-01", "2024-04-07", "2024-04-01" }, np.dtype("M8[D]"));
            using NDArray input = dates[":-1"];
            using NDArray output = dates["1:"];
            Assert.AreSame(output, np.busday_offset(input, 1, @out: output));
            using NDArray formatted = np.datetime_as_string(output);
            Assert.AreEqual("2024-04-02", formatted.GetAtIndex(0));
            Assert.AreEqual("2024-04-03", formatted.GetAtIndex(1));
        }

        [TestMethod]
        public void CountWritesUntimedIntegerCountsIntoTimedeltaOutput()
        {
            using NDArray durations = np.empty(2, np.dtype("m8[h]"));
            Assert.AreSame(durations, np.busday_count("2024-04-01", new[] { "2024-04-02", "2024-04-05" }, @out: durations));
            using NDArray counts = durations.view(DType.Int64);
            CollectionAssert.AreEqual(new long[] { 1, 4 }, counts.ToArray<long>());
        }

        [TestMethod]
        public void InvalidDaysAndCalendarsRaiseThePinnedErrors()
        {
            using NDArray missing = np.array("NaT", np.dtype("M8[D]"));
            using NDArray start = np.array("2024-04-01", np.dtype("M8[D]"));
            using NDArray offset = np.array(1);
            Assert.AreEqual("NaT input in busday_offset",
                Assert.ThrowsExactly<ValueError>(() => np.busday_offset(missing, offset)).Message);
            Assert.AreEqual("Cannot compute a business day count with a NaT (not-a-time) date",
                Assert.ThrowsExactly<ValueError>(() => np.busday_count(start, missing)).Message);
            Assert.ThrowsExactly<ValueError>(() => np.busdaycalendar("0000000"));
        }
    }
}
