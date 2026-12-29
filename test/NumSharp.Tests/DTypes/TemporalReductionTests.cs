namespace NumSharp.Tests.DTypes
{
    [TestClass]
    public sealed class TemporalReductionTests
    {
        [TestMethod]
        public void TimedeltaAddBuffersOutputUnitConversionsBetweenFills()
        {
            long previous = np.setbufsize(16);
            try
            {
                long[] ticks = new long[37];
                bool[] selected = new bool[37];
                for (int i = 0; i < ticks.Length; i++)
                {
                    ticks[i] = 19;
                    selected[i] = i % 5 != 1;
                }
                using NDArray array = np.array(ticks, np.dtype("m8[h]"));
                using NDArray mask = np.array(selected);
                using NDArray output = np.empty(Shape.Scalar, np.dtype("m8[D]"));
                Assert.AreSame(output, np.ufunc.add.reduce(array, @out: output, @where: mask));
                Assert.AreEqual(22L, output.GetAtIndex<TimeDelta64Value>(0).Ticks);
            }
            finally
            {
                np.setbufsize(previous);
            }
        }

        [TestMethod]
        public void AccumulateAndReduceAtHandleOverlappingTemporalOutput()
        {
            using NDArray owner = np.array(new long[] { 2, 9, long.MinValue, 5, -42 }, np.dtype("M8[3h]"));
            using NDArray input = owner[":4"];
            using NDArray output = owner["1:"];
            Assert.AreSame(output, np.ufunc.fmax.accumulate(input, @out: output));
            using NDArray ownerTicks = owner.view(DType.Int64);
            CollectionAssert.AreEqual(new long[] { 2, 2, 9, 9, 9 }, ownerTicks.ToArray<long>());

            using NDArray durations = np.array(new long[] { 2, 5, 8, 10 }, np.dtype("m8[D]"));
            using NDArray indexed = durations["2:"];
            Assert.AreSame(indexed, np.ufunc.add.reduceat(durations, new[] { 0, 2 }, @out: indexed));
            using NDArray durationTicks = durations.view(DType.Int64);
            CollectionAssert.AreEqual(new long[] { 2, 5, 7, 18 }, durationTicks.ToArray<long>());
        }

        [TestMethod]
        public void TemporalAccumulateVisitsSelfOverlappingOutInKeepOrder()
        {
            DType hours = np.dtype("m8[h]");
            using NDArray sequence = np.arange(12);
            using NDArray reshaped = sequence.reshape(3, 2, 2);
            using NDArray durations = reshaped.astype(hours, order: 'F');
            using NDArray owner = np.zeros(10, hours);
            using NDArray output = np.lib.stride_tricks.as_strided(owner, new Shape(3, 2, 2), new long[] { 16, 32, 8 });
            using NDArray ticks = owner.view(DType.Int64);
            Assert.AreSame(output, np.ufunc.maximum.accumulate(durations, axis: 2, @out: output));
            CollectionAssert.AreEqual(new long[] { 0, 1, 4, 5, 2, 3, 6, 7, 10, 11 }, ticks.ToArray<long>());
            Assert.AreSame(output, np.ufunc.add.accumulate(durations, axis: 2, @out: output));
            CollectionAssert.AreEqual(new long[] { 0, 1, 4, 9, 2, 5, 6, 13, 10, 21 }, ticks.ToArray<long>());
        }

        [TestMethod]
        public void TemporalReductionPreservesScalarAndFirstElementSemantics()
        {
            using NDArray baseArray = np.array(new long[] { 0, 2, long.MinValue, 9, -2 }, np.dtype("M8[M]"));
            using NDArray slice = baseArray["1:"];
            using NDArray max = np.ufunc.fmax.reduce(slice);
            using NDArray min = np.ufunc.minimum.reduce(slice);
            Assert.AreEqual(np.dtype("M8[M]"), max.dtype);
            Assert.AreEqual(9L, max.GetAtIndex<DateTime64Value>(0).Ticks);
            Assert.IsTrue(min.GetAtIndex<DateTime64Value>(0).IsNaT);

            using NDArray empty = np.empty(0, np.dtype("M8[D]"));
            using NDArray initial = np.array("1970-01-03T12", np.dtype("M8[h]"));
            using NDArray seeded = np.ufunc.fmin.reduce(empty, initial: initial);
            Assert.AreEqual(2L, seeded.GetAtIndex<DateTime64Value>(0).Ticks);
        }

        [TestMethod]
        public void TemporalCastAndOverflowErrorsFollowNumPy()
        {
            using NDArray durations = np.array(new long[] { long.MaxValue, 1 }, np.dtype("m8[h]"));
            const string message = "Overflow in timedelta64 + timedelta64 addition";
            Assert.AreEqual(message, Assert.ThrowsExactly<OverflowError>(() => np.ufunc.add.reduce(durations)).Message);
            Assert.AreEqual(message, Assert.ThrowsExactly<OverflowError>(() => np.ufunc.add.accumulate(durations)).Message);
            Assert.AreEqual(message, Assert.ThrowsExactly<OverflowError>(() => np.ufunc.add.reduceat(durations, new[] { 0 })).Message);
            Assert.ThrowsExactly<TypeError>(() => np.ufunc.fmin.reduce(durations, dtype: np.dtype("m8[D]")));

            using NDArray output = np.empty(2, np.dtype("M8[h]"));
            TypeError error = Assert.ThrowsExactly<TypeError>(() => np.ufunc.add.accumulate(durations, @out: output));
            Assert.AreEqual("the resolved dtypes are not compatible with add.accumulate. Resolved (dtype('<M8[h]'), dtype('<m8[h]'), dtype('<M8[h]'))",
                error.Message);
        }

        [TestMethod]
        [DataRow("g")]
        [DataRow("l")]
        public void ExplicitNumericLoopPreservesItsDTypeClass(string spelling)
        {
            DType requested = np.dtype(spelling);
            using NDArray dates = np.array(new long[] { 1, 2 }, np.dtype("M8[D]"));
            using NDArray reduced = np.ufunc.maximum.reduce(dates, dtype: requested);
            using NDArray accumulated = np.ufunc.maximum.accumulate(dates, dtype: requested);
            using NDArray indexed = np.ufunc.maximum.reduceat(dates, new[] { 0 }, dtype: requested);
            Assert.AreSame(requested.Meta, reduced.dtype.Meta);
            Assert.AreSame(requested.Meta, accumulated.dtype.Meta);
            Assert.AreSame(requested.Meta, indexed.dtype.Meta);
        }

        [TestMethod]
        public void ExplicitNumericReductionSeedsAnOverlappingOutInTheLoopDType()
        {
            using NDArray dates = np.array(new long[,] { { 2, 5 }, { 7, 9 } }, np.dtype("M8[D]"));
            using NDArray flat = dates.reshape(-1);
            using NDArray selection = flat["2::-2"];
            using NDArray output = selection.view(np.dtype("M8[2h]"));
            Assert.AreSame(output, np.ufunc.maximum.reduce(dates, axis: 1, dtype: DType.Int16, @out: output));
            using NDArray ticks = output.view(DType.Int64);
            CollectionAssert.AreEqual(new long[] { 5, 9 }, ticks.ToArray<long>());
        }

        [TestMethod]
        public void ExplicitNumericReductionConvertsSeedForDisjointInterleavedOut()
        {
            using NDArray owner = np.array(new long[] { 2, 77, 5, 88, 6, 9, 4, 66, 7 }, np.dtype("M8[D]"));
            using NDArray input = owner["::2"];
            using NDArray selection = owner["1:2"];
            using NDArray reinterpreted = selection.view(np.dtype("M8[2h]"));
            using NDArray output = reinterpreted.reshape(Shape.Scalar);
            Assert.AreSame(output, np.ufunc.maximum.reduce(input, dtype: DType.Int16, @out: output));
            Assert.AreEqual(24L, output.GetAtIndex<DateTime64Value>(0).Ticks);
        }

        [TestMethod]
        public void TimedeltaOverflowWritesBackCompletedValuesToAlignedOut()
        {
            DType hours = np.dtype("m8[h]");
            using NDArray durations = np.array(new long[] { long.MaxValue, 1, 2 }, hours);
            using NDArray direct = np.empty(Shape.Scalar, hours);
            using NDArray cast = np.empty(Shape.Scalar, np.dtype("m8[D]"));
            Assert.ThrowsExactly<OverflowError>(() => np.ufunc.add.reduce(durations, @out: direct));
            Assert.ThrowsExactly<OverflowError>(() => np.ufunc.add.reduce(durations, @out: cast));
            Assert.AreEqual(long.MaxValue, direct.GetAtIndex<TimeDelta64Value>(0).Ticks);
            Assert.AreEqual(384307168202282325L, cast.GetAtIndex<TimeDelta64Value>(0).Ticks);

            using NDArray indexed = np.full(2, -7L, hours);
            Assert.ThrowsExactly<OverflowError>(() => np.ufunc.add.reduceat(durations, new[] { 0, 2 }, @out: indexed));
            using NDArray indexedTicks = indexed.view(DType.Int64);
            CollectionAssert.AreEqual(new long[] { long.MaxValue, 2 }, indexedTicks.ToArray<long>());
        }

        [TestMethod]
        public void TimedeltaReduceWritesOverlappingOutOnlyAfterSuccess()
        {
            DType hours = np.dtype("m8[h]");
            DType days = np.dtype("m8[D]");
            using NDArray overflow = np.array(new long[] { long.MaxValue, 1, 2, 3 }, hours);
            using NDArray selected = overflow["2:3"];
            using NDArray scalar = selected.reshape(Shape.Scalar);
            using NDArray castScalar = scalar.view(days);
            using NDArray numericScalar = scalar.view(DType.Int64);
            using NDArray genericScalar = scalar.view(np.dtype("m8"));
            Assert.ThrowsExactly<OverflowError>(() => np.ufunc.add.reduce(overflow, @out: scalar));
            Assert.ThrowsExactly<OverflowError>(() => np.ufunc.add.reduce(overflow, @out: castScalar));
            Assert.ThrowsExactly<OverflowError>(() => np.ufunc.add.reduce(overflow, @out: numericScalar));
            Assert.ThrowsExactly<OverflowError>(() => np.ufunc.add.reduce(overflow, @out: genericScalar));
            Assert.AreEqual(2L, numericScalar.GetAtIndex<long>(0));
            using NDArray first = overflow["0:1"];
            first[0] = 7L;
            Assert.ThrowsExactly<ValueError>(() => np.ufunc.add.reduce(overflow, @out: genericScalar));
            Assert.AreEqual(2L, numericScalar.GetAtIndex<long>(0));

            using NDArray input = np.full(37, 19L, hours);
            using NDArray second = input["1:2"];
            using NDArray scalarHours = second.reshape(Shape.Scalar);
            using NDArray output = scalarHours.view(days);
            long previous = np.setbufsize(16);
            try
            {
                Assert.AreSame(output, np.ufunc.add.reduce(input, @out: output));
                Assert.AreEqual(29L, output.GetAtIndex<TimeDelta64Value>(0).Ticks);
            }
            finally
            {
                np.setbufsize(previous);
            }
        }

        [TestMethod]
        public void TimedeltaReduceBuffersUnalignedInputEvenWhenDTypeMatches()
        {
            DType hours = np.dtype("m8[h]");
            DType record = np.dtype(new DTypeField[] { new("delta", hours, 1) }, itemsize: 16);
            long[] ticks = new long[37];
            ticks[0] = long.MaxValue;
            ticks[1] = 1;
            ticks[16] = -4;

            using NDArray source = np.array(ticks, hours);
            using NDArray records = np.empty(ticks.Length, record);
            using NDArray input = records["delta"];
            using NDArray output = np.empty(Shape.Scalar, hours);
            Assert.IsFalse(input.flags.aligned);
            np.copyto(input, source);

            long previous = np.setbufsize(16);
            try
            {
                Assert.ThrowsExactly<OverflowError>(() => np.ufunc.add.reduce(input, @out: output));
                Assert.AreEqual(long.MaxValue - 4, output.GetAtIndex<TimeDelta64Value>(0).Ticks);
            }
            finally
            {
                np.setbufsize(previous);
            }
        }

        [TestMethod]
        public void TimedeltaOverflowStillVisitsOtherOutputLines()
        {
            DType hours = np.dtype("m8[h]");
            using NDArray durations = np.array(new long[,] { { long.MaxValue, 1, 2, 3 }, { 1, 2, 3, 4 } }, hours);
            using NDArray reduced = np.full(2, -7L, hours);
            using NDArray scanned = np.full(new Shape(2, 4), -7L, hours);
            using NDArray indexed = np.full(new Shape(2, 2), -7L, hours);
            Assert.ThrowsExactly<OverflowError>(() => np.ufunc.add.reduce(durations, axis: 1, @out: reduced));
            Assert.ThrowsExactly<OverflowError>(() => np.ufunc.add.accumulate(durations, axis: 1, @out: scanned));
            Assert.ThrowsExactly<OverflowError>(() => np.ufunc.add.reduceat(durations, new[] { 0, 2 }, axis: 1, @out: indexed));
            using NDArray reducedTicks = reduced.view(DType.Int64);
            using NDArray scannedTicks = scanned.view(DType.Int64);
            using NDArray indexedTicks = indexed.view(DType.Int64);
            CollectionAssert.AreEqual(new long[] { long.MaxValue, 10 }, reducedTicks.ToArray<long>());
            CollectionAssert.AreEqual(new long[] { long.MaxValue, -7, -7, -7, 1, 3, 6, 10 }, scannedTicks.ToArray<long>());
            CollectionAssert.AreEqual(new long[] { long.MaxValue, 5, 3, 7 }, indexedTicks.ToArray<long>());
        }
    }
}
