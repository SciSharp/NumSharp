using System;

namespace NumSharp.Tests.DTypes
{
    [TestClass]
    public class TemporalUfuncTests
    {
        [DataRow("M8[D]")]
        [DataRow("m8[5s]")]
        [TestMethod]
        public void IsNatHonorsLayoutsAndMaskedOut(string spelling)
        {
            using NDArray input = np.array(new long[,] { { -1, long.MinValue }, { long.MinValue, 1 } }, np.dtype(spelling));
            using NDArray transposed = input.T;
            using NDArray result = np.isnat(transposed);
            Assert.IsTrue(result.Shape.IsFContiguous);
            CollectionAssert.AreEqual(new[] { false, true, true, false }, result.ToArray<bool>());
            using NDArray reversed = transposed["::-1, :"];
            using NDArray output = np.full(new Shape(2, 2), 7, dtype: DType.Int32);
            using NDArray mask = np.array(new bool[,] { { true, false }, { false, true } });
            Assert.AreSame(output, np.isnat(reversed, @out: output, where: mask));
            CollectionAssert.AreEqual(new[] { 1, 7, 7, 1 }, output.ToArray<int>());
        }

        [TestMethod]
        public void IsNatRejectsNonTemporalInputs()
        {
            using NDArray input = np.array(new[] { 1, 2 });
            TypeError error = Assert.ThrowsExactly<TypeError>(() => np.isnat(input));
            Assert.AreEqual("ufunc 'isnat' is only defined for np.datetime64 and np.timedelta64.", error.Message);
        }

        [TestMethod]
        public void SubtractingDatesReturnsDurationsInTheCommonCalendarUnit()
        {
            using NDArray days = np.array(new[] { "1969-12-31", "1970-03-02", "NaT" }, np.dtype("M8[D]"));
            using NDArray months = np.array(new[] { "1970-01", "1970-02" }, np.dtype("M8[M]"));
            using NDArray left = days.reshape(3, 1);
            using NDArray duration = np.subtract(left, months);
            Assert.AreEqual(np.dtype("m8[D]"), duration.dtype);
            using NDArray counts = duration.view(DType.Int64);
            CollectionAssert.AreEqual(new long[] { -1, -32, 60, 29, long.MinValue, long.MinValue }, counts.ToArray<long>());
        }

        [TestMethod]
        public void MaskedTemporalArithmeticConvertsOutputUnitsWithoutWritingUnselectedCells()
        {
            using NDArray times = np.array(new long[] { 7, 8, 9 }, np.dtype("M8[2s]"));
            using NDArray durations = np.array(new long[] { 2, 1, -3 }, np.dtype("m8[s]"));
            using NDArray buffer = np.full(6, -1L);
            using NDArray temporal = buffer.view(np.dtype("M8[ms]"));
            using NDArray output = temporal["5:0:-2"];
            using NDArray mask = np.array(new[] { true, false, true });
            Assert.AreSame(output, np.add(times, durations, @out: output, where: mask));
            CollectionAssert.AreEqual(new long[] { -1, 15000, -1, -1, -1, 16000 }, buffer.ToArray<long>());
        }

        [TestMethod]
        public void IntegerOffsetsCountInDateUnitsAndNonlinearDurationsAreRejected()
        {
            using NDArray dates = np.array(new long[] { 2, -2, long.MinValue }, np.dtype("M8[7D]"));
            using NDArray offsets = np.array(new short[] { 1, -1, 1 });
            using NDArray shifted = np.subtract(dates, offsets);
            Assert.AreEqual(np.dtype("M8[7D]"), shifted.dtype);
            using NDArray counts = shifted.view(DType.Int64);
            CollectionAssert.AreEqual(new long[] { 1, -1, long.MinValue }, counts.ToArray<long>());
            using NDArray calendarDurations = np.array(new[] { 1 }, np.dtype("m8[Y]"));
            Assert.ThrowsExactly<UFuncInputCastingError>(() => np.add(dates, calendarDurations));
        }

        [TestMethod]
        public void DatetimeAsStringUsesFixedWidthUnicodeAndAutoPrecision()
        {
            using NDArray input = np.array(new[] { "1970-01-01", "1969-12-31T23:59:59.123", "NaT", "1970-01-01T01:00" },
                np.dtype("M8[ms]"));
            using NDArray exact = np.datetime_as_string(input);
            using NDArray automatic = np.datetime_as_string(input, unit: "auto");
            using NDArray utc = np.datetime_as_string(input, unit: "s", timezone: "UTC");
            Assert.AreEqual(np.dtype("U42"), exact.dtype);
            Assert.AreEqual(np.dtype("U62"), automatic.dtype);
            Assert.AreEqual(np.dtype("U38"), utc.dtype);
            Assert.AreEqual("1970-01-01T00:00:00.000", exact.GetAtIndex(0));
            Assert.AreEqual("1969-12-31T23:59:59.123", exact.GetAtIndex(1));
            Assert.AreEqual("NaT", automatic.GetAtIndex(2));
            Assert.AreEqual("1970-01-01", automatic.GetAtIndex(0));
            Assert.AreEqual("1970-01-01T01:00", automatic.GetAtIndex(3));
            Assert.AreEqual("1969-12-31T23:59:59Z", utc.GetAtIndex(1));
            Assert.ThrowsExactly<TypeError>(() => np.datetime_as_string(input, unit: "s", casting: "safe"));
        }

        [TestMethod]
        public void DatetimeAsStringHandlesOffsetsAndAttosecondDigits()
        {
            using NDArray dates = np.array(new[] { "1969-12-31T23:59:59.123456789123456789", "1970-01-01T00:00:01" },
                np.dtype("M8[as]"));
            TimeZoneInfo offset = TimeZoneInfo.CreateCustomTimeZone("UTC+05:30", TimeSpan.FromMinutes(330), "UTC+05:30", "UTC+05:30");
            using NDArray strings = np.datetime_as_string(dates, timezone: offset);
            Assert.AreEqual(np.dtype("U61"), strings.dtype);
            Assert.AreEqual("1970-01-01T05:29:59.123456789123456789+0530", strings.GetAtIndex(0));
            Assert.AreEqual("1970-01-01T05:30:01.000000000000000000+0530", strings.GetAtIndex(1));
        }

        [TestMethod]
        public void DatetimeAsStringPreservesMatrixSubtype()
        {
            using NDArray dates = np.array(new[] { "1970-01-01", "NaT" }, np.dtype("M8[D]"));
            using NDMatrix matrix = np.asmatrix(dates);
            using NDArray formatted = np.datetime_as_string(matrix);
            Assert.IsInstanceOfType<NDMatrix>(formatted);
            CollectionAssert.AreEqual(new long[] { 1, 2 }, formatted.shape);
            Assert.AreEqual("1970-01-01", formatted.GetAtIndex(0));
            Assert.AreEqual("NaT", formatted.GetAtIndex(1));
        }

        [TestMethod]
        public void TemporalInputCastFailsBeforeTheMaskedLoopWrites()
        {
            using NDArray times = np.zeros(2, np.dtype("M8[ns]"));
            using NDArray delays = np.array(new long[] { 1, long.MaxValue }, np.dtype("m8[s]"));
            using NDArray storage = np.array(new long[] { -7, -7 });
            using NDArray output = storage.view(np.dtype("M8[ns]"));
            using NDArray mask = np.array(new[] { true, false });
            Assert.ThrowsExactly<OverflowError>(() => np.add(times, delays, @out: output, where: mask));
            CollectionAssert.AreEqual(new long[] { -7, -7 }, storage.ToArray<long>());
        }

        [TestMethod]
        public void TemporalResolverHonorsOnlyGeneralDTypeValidation()
        {
            using NDArray time = np.array(new long[] { 0, 1 }, np.dtype("M8[D]"));
            using NDArray first = np.add(time, NDArray.Scalar(1), dtype: DType.Single);
            using NDArray second = np.subtract(time, time, dtype: np.dtype("M8"));
            Assert.AreEqual(np.dtype("M8[D]"), first.dtype);
            Assert.AreEqual(np.dtype("m8[D]"), second.dtype);
            Assert.ThrowsExactly<TypeError>(() => np.add(time, time, dtype: np.dtype("M8[D]")));
        }

        [TestMethod]
        public void TemporalExtremaOuterPromotesUnitsAndFollowsTheNaTRule()
        {
            using NDScope scope = NDScope.Open();
            const long nat = long.MinValue;
            using NDArray days = np.array(new[] { nat, 2L, 7L }, np.dtype("M8[D]"));
            using NDArray reversed = days["::-1"];
            using NDArray hours = np.array(new[] { 48L, nat, 120L }, np.dtype("M8[h]"));
            using NDArray maximum = np.ufunc.maximum.outer(reversed, hours);
            using NDArray minimum = np.ufunc.minimum.outer(reversed, hours);
            using NDArray fmax = np.ufunc.fmax.outer(reversed, hours);
            using NDArray fmin = np.ufunc.fmin.outer(reversed, hours);
            Assert.AreEqual(np.dtype("M8[h]"), maximum.dtype);
            CollectionAssert.AreEqual(new long[] { 168, nat, 168, 48, nat, 120, nat, nat, nat }, maximum.view(DType.Int64).ToArray<long>());
            CollectionAssert.AreEqual(new long[] { 48, nat, 120, 48, nat, 48, nat, nat, nat }, minimum.view(DType.Int64).ToArray<long>());
            CollectionAssert.AreEqual(new long[] { 168, 168, 168, 48, 48, 120, 48, nat, 120 }, fmax.view(DType.Int64).ToArray<long>());
            CollectionAssert.AreEqual(new long[] { 48, 168, 120, 48, 48, 48, 48, nat, 120 }, fmin.view(DType.Int64).ToArray<long>());
        }

        [TestMethod]
        public void TemporalExtremaConvertUnitsAndWriteOnlySelectedCellsToStridedOut()
        {
            using NDScope scope = NDScope.Open();
            using NDArray days = np.array(new long[] { 7, 2, long.MinValue }, np.dtype("M8[D]"));
            using NDArray hours = np.array(new long[] { 48, long.MinValue, 120 }, np.dtype("M8[h]"));
            using NDArray buffer = np.array(new long[] { 7, 7, 7, 7, 7, 7 }, np.dtype("M8[3h]"));
            using NDArray output = buffer["5:0:-2"];
            using NDArray selection = np.array(new[] { true, false, true });
            Assert.AreSame(output, np.fmin(days, hours, @out: output, where: selection));
            CollectionAssert.AreEqual(new long[] { 7, 40, 7, 7, 7, 16 }, buffer.view(DType.Int64).ToArray<long>());
        }

        [TestMethod]
        public void TemporalExtremaValidateCastingAndUseTheDeltaUnitForIntegers()
        {
            using NDScope scope = NDScope.Open();
            DType duration = np.dtype("m8[3h]");
            using NDArray deltas = np.array(new long[] { 1, 3 }, duration);
            using NDArray offsets = np.array(new short[] { 2, 4 });
            using NDArray maximum = np.maximum(deltas, offsets);
            Assert.AreEqual(duration, maximum.dtype);
            CollectionAssert.AreEqual(new long[] { 2, 4 }, maximum.view(DType.Int64).ToArray<long>());

            using NDArray dates = np.array(new long[] { 1, 3 }, np.dtype("M8[D]"));
            UFuncInputCastingError error = Assert.ThrowsExactly<UFuncInputCastingError>(() => np.minimum(dates, deltas));
            Assert.AreEqual(1, error.in_i);
            Assert.AreEqual($"Cannot cast ufunc 'minimum' input 1 from {duration.ToString(true)} to {np.dtype("M8[3h]").ToString(true)} with casting rule 'same_kind'",
                error.Message);
            Assert.ThrowsExactly<TypeError>(() => np.maximum(dates, dates, dtype: np.dtype("M8[D]")));
        }

        [TestMethod]
        public void DatetimeAsStringReturnsSizedScalarAndValidatesCastingAndTimeZone()
        {
            using NDArray single = np.array("1970-01-02", np.dtype("M8[D]"));
            using NDArray formatted = np.datetime_as_string(single, unit: "auto");
            Assert.AreEqual(np.dtype("U10"), formatted.dtype);
            Assert.AreEqual("1970-01-02", formatted.GetAtIndex(0));
            Assert.ThrowsExactly<ValueError>(() => np.datetime_as_string(single, casting: "same_value"));
            Assert.ThrowsExactly<TypeError>(() => np.datetime_as_string(single, casting: null));
            using NDArray missing = np.array(new[] { "NaT" }, np.dtype("M8[m]"));
            Assert.ThrowsExactly<ValueError>(() => np.datetime_as_string(missing, timezone: TimeZoneInfo.Utc));
        }
    }
}
