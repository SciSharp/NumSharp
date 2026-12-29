using System;
using System.Numerics;

namespace NumSharp.Tests.Ma
{
    [TestClass]
    public sealed class MaskedUfuncMethodTests
    {
        [TestMethod]
        public void AccumulateAndBinaryOuterStartWithDefaultMetadata()
        {
            using NDScope scope = NDScope.Open();
            NDMaskedArray a = np.ma.array(new long[] { 2, 3 }, mask: new[] { true, false }, fill_value: -5L, hard_mask: true);
            NDMaskedArray accumulated = np.ufunc.ma.add.accumulate(a);
            NDMaskedArray outer = np.ufunc.ma.multiply.outer(a, new long[] { 5, 6 });

            Assert.IsNull(accumulated._mask);
            Assert.IsFalse(accumulated.hardmask);
            Assert.IsNull(accumulated._fill_value);
            CollectionAssert.AreEqual(new long[] { 0, 3 }, accumulated._data.ToArray<long>());
            Assert.IsFalse(outer.hardmask);
            Assert.IsNull(outer._fill_value);
            CollectionAssert.AreEqual(new[] { true, true, false, false }, outer._mask.ToArray<bool>());
            CollectionAssert.AreEqual(new long[] { 2, 3, 15, 18 }, outer._data.ToArray<long>());
        }

        [TestMethod]
        public void ExtremaReduceInheritedOrDefaultMetadataDependsOnTheInputMask()
        {
            using NDScope scope = NDScope.Open();
            NDMaskedArray nomask = np.ma.array(new long[] { 2, 3 }, fill_value: -5L, hard_mask: true);
            NDMaskedArray allMasked = np.ma.array(new long[] { 2, 3 }, mask: new[] { true, true }, fill_value: -5L, hard_mask: true);
            NDMaskedArray max = np.ufunc.ma.maximum.reduce(nomask);
            NDMaskedArray min = np.ufunc.ma.minimum.reduce(allMasked);

            Assert.IsTrue(max.hardmask);
            Assert.AreSame(nomask._fill_value, max._fill_value);
            Assert.AreEqual(3L, max._data.GetAtIndex<long>(0));
            Assert.IsFalse(min.hardmask);
            Assert.IsNull(min._fill_value);
            Assert.AreNotSame(np.ma.NDMasked, min);
            Assert.IsTrue(min._mask.GetBoolean());
            Assert.AreEqual(long.MaxValue, min._data.GetAtIndex<long>(0));
        }

        [TestMethod]
        public void ExtremumOuterReadsOperandFillsAndCombinesTheMasks()
        {
            using NDScope scope = NDScope.Open();
            NDMaskedArray a = np.ma.array(new long[] { 2, 3 }, mask: new[] { true, false }, fill_value: -5L);
            NDMaskedArray b = np.ma.array(new long[] { 5, 6 }, mask: new[] { false, true }, fill_value: -6L);
            NDMaskedArray result = np.ufunc.ma.maximum.outer(a, b);

            CollectionAssert.AreEqual(new[] { true, true, false, true }, result._mask.ToArray<bool>());
            CollectionAssert.AreEqual(new long[] { 5, -5, 5, 3 }, result._data.ToArray<long>());
            Assert.IsNull(result._fill_value);
            AttributeError error = Assert.ThrowsExactly<AttributeError>(() => np.ufunc.ma.maximum.outer(2L, 5L));
            Assert.AreEqual("'numpy.int64' object has no attribute '_mask' and no __dict__ for setting new attributes", error.Message);
        }

        [TestMethod]
        [DataRow("i", "intc", "int32")]
        [DataRow("I", "uintc", "uint32")]
        [DataRow("g", "longdouble", "longdouble")]
        [DataRow("G", "clongdouble", "clongdouble")]
        public void ExtremumOuterScalarErrorUsesItsDTypeClass(string spelling, string windows, string unix)
        {
            DType descriptor = np.dtype(spelling);
            using NDArray value = np.ones(Shape.Scalar, descriptor);
            Assert.AreSame(descriptor.Meta, value.dtype.Meta);
            string expected = OperatingSystem.IsWindows() ? windows : unix;
            AttributeError error = Assert.ThrowsExactly<AttributeError>(() => np.ufunc.ma.maximum.outer(value, value));
            Assert.AreEqual($"'numpy.{expected}' object has no attribute '_mask' and no __dict__ for setting new attributes", error.Message);
        }

        [TestMethod]
        public void OuterCoercesRawPythonNumbersBeforeResolvingTheLoop()
        {
            using NDScope scope = NDScope.Open();
            NDArray input = np.array(new short[] { 2, 5 });
            NDMaskedArray add = np.ufunc.ma.add.outer(input, 3);
            NDMaskedArray multiply = np.ufunc.ma.multiply.outer(3, input);
            Assert.AreEqual(DType.Int64, add.dtype);
            Assert.AreEqual(DType.Int64, multiply.dtype);
            CollectionAssert.AreEqual(new long[] { 5, 8 }, add._data.ToArray<long>());
            CollectionAssert.AreEqual(new long[] { 6, 15 }, multiply._data.ToArray<long>());
        }

        [TestMethod]
        [DataRow("M8[h]")]
        [DataRow("m8[h]")]
        public void LogicalOuterUsesTemporalTruthAndRestoresFromTheOriginalDType(string spelling)
        {
            using NDScope scope = NDScope.Open();
            NDArray left = np.array(new long[] { 0, 1, long.MinValue }, np.dtype(spelling));
            NDArray right = np.array(new[] { false, true });
            CollectionAssert.AreEqual(new[] { false, false, false, true, false, true },
                np.ufunc.ma.logical_and.outer(left, right)._data.ToArray<bool>());
            CollectionAssert.AreEqual(new[] { false, true, true, true, true, true },
                np.ufunc.ma.logical_or.outer(left, right)._data.ToArray<bool>());
            CollectionAssert.AreEqual(new[] { false, true, true, false, true, false },
                np.ufunc.ma.logical_xor.outer(left, right)._data.ToArray<bool>());
            NDMaskedArray masked = np.ma.array(left, mask: new[] { true, false, false });
            TypeError cast = Assert.ThrowsExactly<TypeError>(() => np.ufunc.ma.logical_and.outer(masked, right));
            Assert.AreEqual($"Cannot cast array data from dtype('<{spelling}') to dtype('bool') according to the rule 'same_kind'", cast.Message);
            UFuncBinaryResolutionError reduce = Assert.ThrowsExactly<UFuncBinaryResolutionError>(() => np.ufunc.ma.multiply.reduce(masked));
            Assert.AreEqual($"ufunc 'multiply' cannot use operands with types dtype('<{spelling}') and dtype('<{spelling}')", reduce.Message);
        }

        [TestMethod]
        public void TemporalExtremaOuterUsesTheDefaultFillForTheExactUnit()
        {
            using NDScope scope = NDScope.Open();
            DType scaled = np.dtype("M8[3h]");
            Assert.AreEqual("?", np.ma.default_fill_value(scaled));
            Assert.AreEqual("?", np.ma.default_fill_value(np.dtype("m8")));
            NDArray values = np.array(new long[] { 0, 1 }, scaled);
            NDMaskedArray masked = np.ma.array(values, mask: new[] { true, false });
            Assert.AreEqual("?", masked.fill_value);
            Assert.ThrowsExactly<NotSupportedException>(() => np.ufunc.ma.maximum.outer(masked, values));
            NDMaskedArray explicitFill = np.ma.array(values, mask: new[] { true, false }, fill_value: new DateTime64Value(0));
            Assert.AreEqual(scaled, np.ufunc.ma.maximum.outer(explicitFill, values).dtype);
        }

        [TestMethod]
        public void MaskedMultiplyOuterPreservesTimedeltaUnitsForNumericFactors()
        {
            using NDScope scope = NDScope.Open();
            DType hours = np.dtype("m8[h]");
            NDArray durations = np.array(new long[] { 1, 2, long.MinValue }, hours);
            NDArray integers = np.array(new short[] { 0, 2 });
            NDArray floats = np.array(new[] { -1.5f, float.PositiveInfinity });
            NDMaskedArray scaled = np.ufunc.ma.multiply.outer(durations, integers);
            NDMaskedArray reversed = np.ufunc.ma.multiply.outer(floats, durations);
            Assert.AreEqual(hours, scaled.dtype);
            Assert.AreEqual(hours, reversed.dtype);
            using NDArray scaledTicks = scaled._data.view(DType.Int64);
            using NDArray reversedTicks = reversed._data.view(DType.Int64);
            CollectionAssert.AreEqual(new long[] { 0, 2, 0, 4, long.MinValue, long.MinValue }, scaledTicks.ToArray<long>());
            CollectionAssert.AreEqual(new long[] { -1, -3, long.MinValue, long.MinValue, long.MinValue, long.MinValue }, reversedTicks.ToArray<long>());

            NDArray tooLarge = np.array(new long[] { long.MaxValue }, hours);
            OverflowError overflow = Assert.ThrowsExactly<OverflowError>(() => np.ufunc.ma.multiply.outer(tooLarge, integers));
            Assert.AreEqual("Overflow in timedelta64 * int64 multiplication", overflow.Message);
        }

        [TestMethod]
        public void TimedeltaMultiplyContinuesSelectedRunsAfterAnOverflow()
        {
            using NDScope scope = NDScope.Open();
            DType hours = np.dtype("m8[h]");
            NDArray input = np.array(new long[] { long.MaxValue, 2, 3 }, hours);
            NDArray factors = np.full(3, 2L, DType.Int64);
            NDArray output = np.full(3, -7L, hours);
            NDArray where = np.array(new[] { true, false, true });
            Assert.ThrowsExactly<OverflowError>(() => np.multiply(input, factors, @out: output, where: where));
            using NDArray ticks = output.view(DType.Int64);
            CollectionAssert.AreEqual(new long[] { -7, -7, 6 }, ticks.ToArray<long>());
        }

        [TestMethod]
        public void StringDTypeLogicalOuterRestoresTheTruthOfMaskedLeftValues()
        {
            using NDScope scope = NDScope.Open();
            NDArray texts = np.array(new[] { "", "1" }, dtype: np.dtype("T"));
            NDMaskedArray a = np.ma.array(texts, mask: new[] { true, false });
            NDMaskedArray b = np.ma.array(texts, mask: new[] { true, false });
            NDMaskedArray result = np.ufunc.ma.logical_and.outer(a, b);

            CollectionAssert.AreEqual(new[] { true, true, true, false }, result._mask.ToArray<bool>());
            CollectionAssert.AreEqual(new[] { false, true, false, true }, result._data.ToArray<bool>());
            NDMaskedArray accumulated = np.ufunc.ma.add.accumulate(a);
            Assert.IsNull(accumulated._mask);
            Assert.AreEqual("0", accumulated._data.GetAtIndex(0));
            Assert.AreEqual("01", accumulated._data.GetAtIndex(1));
        }

        [TestMethod]
        public void StringDTypeScalarOuterChecksTheMaskBeforeReadingTheResultShape()
        {
            using NDScope scope = NDScope.Open();
            NDArray text = np.array("a", dtype: np.dtype("T"));
            NDMaskedArray unmasked = np.ma.array(text, mask: false);
            NDMaskedArray masked = np.ma.array(text, mask: true);
            AttributeError error = Assert.ThrowsExactly<AttributeError>(() => np.ufunc.ma.add.outer(unmasked, unmasked));
            Assert.AreEqual("'str' object has no attribute 'shape'", error.Message);
            Assert.AreSame(np.ma.NDMasked, np.ufunc.ma.add.outer(masked, unmasked));
        }

        [TestMethod]
        public void TemporalMasksUseNaTInTheirOriginalUnit()
        {
            using NDScope scope = NDScope.Open();
            DType days = np.dtype("M8[D]");
            NDArray dates = np.array(new DateTime64Value[] { new(1), new(2) }, dtype: days);
            NDMaskedArray a = np.ma.array(dates, mask: new[] { true, false });
            Assert.AreEqual(DateTime64Value.NaT, a.fill_value);
            using NDArray stored = a._fill_value;
            Assert.AreEqual(days, stored.dtype);
            using NDArray filled = a.filled();
            Assert.AreEqual(DateTime64Value.NaT, filled.GetAtIndex<DateTime64Value>(0));
            using NDArray filledWithExplicit = a.filled(7L);
            Assert.AreEqual(new DateTime64Value(7), filledWithExplicit.GetAtIndex<DateTime64Value>(0));
        }

        [TestMethod]
        public void TemporalExtremumOuterUsesItsOperandFillAndKeepsTheUnit()
        {
            using NDScope scope = NDScope.Open();
            DType days = np.dtype("M8[D]");
            NDArray dates = np.array(new DateTime64Value[] { new(1), new(2) }, dtype: days);
            NDMaskedArray a = np.ma.array(dates, mask: new[] { true, false });
            NDMaskedArray result = np.ufunc.ma.maximum.outer(a, dates);
            Assert.AreEqual(days, result.dtype);
            Assert.AreEqual(DateTime64Value.NaT, result._data.GetAtIndex<DateTime64Value>(0));
            Assert.AreEqual(new DateTime64Value(2), result._data.GetAtIndex<DateTime64Value>(3));
            Assert.AreEqual(DateTime64Value.NaT, result.fill_value);
            Assert.AreEqual(days, result._fill_value.dtype);
            // The materialized defaults belong to the masked arrays, so dispose them explicitly.
            using NDArray leftFill = a._fill_value;
            using NDArray resultFill = result._fill_value;
        }

        [TestMethod]
        public void Complex64ResultsHaveTheComplex128DefaultFill()
        {
            using NDScope scope = NDScope.Open();
            NDArray samples = np.array(new Complex64[] { new(1, 2), new(2, 3) });
            NDMaskedArray products = np.ufunc.ma.multiply.outer(samples, samples);
            Assert.AreEqual(DType.Complex64, products.dtype);
            Assert.AreEqual(new Complex(1e20, 0), products.fill_value);
            using NDArray complexFill = products._fill_value;
            Assert.AreEqual(DType.Complex, complexFill.dtype);
        }

        [TestMethod]
        public void Complex64ReductionIntegrationPreservesPrecisionAndComplexFills()
        {
            using NDScope scope = NDScope.Open();
            NDArray data = np.array(new Complex64[,] { { new(1, 2), new(2, 1) }, { new(1, -1), new(2, 3) } });
            NDMaskedArray masked = np.ma.array(data, mask: new[,] { { true, false }, { false, true } });
            NDMaskedArray maximum = np.ufunc.ma.maximum.reduce(masked, axis: -1);
            NDMaskedArray product = np.ufunc.ma.multiply.reduce(masked, axis: -1);

            Complex64[] expected = { new(2, 1), new(1, -1) };
            Assert.AreEqual(DType.Complex64, maximum.dtype);
            Assert.AreEqual(DType.Complex64, product.dtype);
            CollectionAssert.AreEqual(expected, maximum._data.ToArray<Complex64>());
            CollectionAssert.AreEqual(expected, product._data.ToArray<Complex64>());
            CollectionAssert.AreEqual(new[] { false, false }, product._mask.ToArray<bool>());
        }

        [TestMethod]
        public void TemporalReductionIntegrationKeepsUnitsAndFillsAnEntireMaskedSlice()
        {
            using NDScope scope = NDScope.Open();
            DType datesByThreeHours = np.dtype("M8[3h]");
            NDArray data = np.array(new DateTime64Value[,] { { new(1), new(2) }, { new(3), new(4) } },
                dtype: datesByThreeHours);
            NDMaskedArray masked = np.ma.array(data, mask: new[,] { { true, false }, { true, true } });
            NDMaskedArray maximum = np.ufunc.ma.maximum.reduce(masked, axis: -1);
            NDMaskedArray minimum = np.ufunc.ma.minimum.reduce(masked, axis: -1);
            Assert.AreEqual(datesByThreeHours, maximum.dtype);
            Assert.AreEqual(datesByThreeHours, minimum.dtype);
            CollectionAssert.AreEqual(new[] { false, true }, maximum._mask.ToArray<bool>());
            CollectionAssert.AreEqual(new DateTime64Value[] { new(2), new(long.MinValue + 1) }, maximum._data.ToArray<DateTime64Value>());
            CollectionAssert.AreEqual(new DateTime64Value[] { new(2), new(long.MaxValue) }, minimum._data.ToArray<DateTime64Value>());

            DType durationByThreeHours = np.dtype("m8[3h]");
            NDArray durations = np.array(new TimeDelta64Value[] { new(1), new(2), new(3) }, dtype: durationByThreeHours);
            NDMaskedArray maskedDurations = np.ma.array(durations, mask: new[] { true, false, false });
            NDMaskedArray prefix = np.ufunc.ma.add.accumulate(maskedDurations);
            Assert.AreEqual(durationByThreeHours, prefix.dtype);
            Assert.IsNull(prefix._mask);
            CollectionAssert.AreEqual(new TimeDelta64Value[] { new(0), new(2), new(5) }, prefix._data.ToArray<TimeDelta64Value>());
        }
    }
}
