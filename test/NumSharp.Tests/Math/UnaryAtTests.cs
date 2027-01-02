using System;

namespace NumSharp.Tests
{
    [TestClass]
    public sealed class UnaryAtTests
    {
        [TestMethod]
        public void CastsEachVisitBackBeforeReadingRepeatedIndices()
        {
            using NDArray data = np.array(new sbyte[] { 1, 0, 3, 6 });
            using NDArray reverse = data["::-1"];
            np.ufunc.exp.at(reverse, new[] { -1, -1 });
            CollectionAssert.AreEqual(new sbyte[] { 7, 0, 3, 6 }, data.ToArray<sbyte>());
            np.ufunc.invert.at(reverse, new[] { 0, 0, 1 });
            CollectionAssert.AreEqual(new sbyte[] { 7, 0, -4, 6 }, data.ToArray<sbyte>());

            using NDArray floating = np.array(new[] { float.NaN, float.PositiveInfinity, -0f });
            np.ufunc.isfinite.at(floating, new[] { 0, 0, 1, -1 });
            CollectionAssert.AreEqual(new[] { 1f, 0f, 1f }, floating.ToArray<float>());
        }

        [TestMethod]
        public void UsesTheDestinationDescriptorForPredicateWriteback()
        {
            using NDArray ticks = np.array(new long[] { long.MinValue, 7, -9 });
            using NDArray days = ticks.view(np.dtype("m8[D]"));
            np.ufunc.sign.at(days, new[] { 1, 2 });
            CollectionAssert.AreEqual(new long[] { long.MinValue, 1, -1 }, ticks.ToArray<long>());
            np.ufunc.isnan.at(days, new[] { 0, 0, 2 });
            CollectionAssert.AreEqual(new long[] { 0, 1, 0 }, ticks.ToArray<long>());
            using NDArray timestamps = ticks.view(np.dtype("M8[D]"));
            np.ufunc.isinf.at(timestamps, new[] { 1 });
            CollectionAssert.AreEqual(new long[] { 0, 0, 0 }, ticks.ToArray<long>());

            using NDArray text = np.array(new object[] { double.NaN, "data", double.NaN },
                dtype: np.dtypes.StringDType(na_object: double.NaN));
            np.ufunc.isnan.at(text, new[] { 0, 1, 1, 2, 2 });
            Assert.AreEqual("True", text.GetAtIndex(0));
            Assert.AreEqual("False", text.GetAtIndex(1));
            Assert.AreEqual("False", text.GetAtIndex(2));
        }

        [TestMethod]
        public void ComplexReciprocalRoundsAndWritesInItsNativeLane()
        {
            using NDArray z = np.array(new[] { new Complex64(1, 1), new Complex64(-1, 1), new Complex64(0, 0) });
            np.ufunc.reciprocal.at(z, new[] { 0, 0, 1, 2 });
            Assert.AreEqual(DType.Complex64, z.dtype);
            Assert.AreEqual(new Complex64(1, 1), z.GetAtIndex<Complex64>(0));
            Assert.AreEqual(new Complex64(-0.5f, -0.5f), z.GetAtIndex<Complex64>(1));
            Assert.IsTrue(float.IsNaN(z.GetAtIndex<Complex64>(2).Real));
            Assert.IsTrue(float.IsNaN(z.GetAtIndex<Complex64>(2).Imaginary));
            np.ufunc.logical_not.at(z, new[] { 1, 1 });
            Assert.AreEqual(new Complex64(1, 0), z.GetAtIndex<Complex64>(1));
        }

        [TestMethod]
        public void ComplexHyperbolicThresholdsMatchTheWindowsOracle()
        {
            if (!OperatingSystem.IsWindows())
                Assert.Inconclusive("NumPy's Windows complex scalar loops determine these thresholds.");

            using NDArray values = np.array(new[] { new Complex64(89, 0), new Complex64(89, 0.25f) });
            using (np.errstate(all: "raise"))
            {
                FloatingPointError error = Assert.ThrowsExactly<FloatingPointError>(() => np.ufunc.sinh.at(values, Slice.All));
                Assert.AreEqual("overflow encountered in at", error.Message);
            }
            Assert.AreEqual(new Complex64(float.PositiveInfinity, 0), values.GetAtIndex<Complex64>(0));
            Assert.AreEqual(new Complex64(float.PositiveInfinity, float.PositiveInfinity), values.GetAtIndex<Complex64>(1));

            using NDArray tail = np.array(new[] { new Complex64(45, 0.25f), new Complex64(45, -1) });
            using (np.errstate(all: "raise"))
            {
                FloatingPointError error = Assert.ThrowsExactly<FloatingPointError>(() => np.ufunc.tanh.at(tail, Slice.All));
                Assert.AreEqual("overflow encountered in at", error.Message);
            }
            Assert.AreEqual(new Complex64(1, 7.8568423e-40f), tail.GetAtIndex<Complex64>(0));
            Assert.AreEqual(int.MinValue, BitConverter.SingleToInt32Bits(tail.GetAtIndex<Complex64>(1).Imaginary));

            using NDArray invalid = np.array(new[] { new Complex64(0, float.NaN) });
            using (np.errstate(all: "raise"))
            {
                FloatingPointError error = Assert.ThrowsExactly<FloatingPointError>(() => np.ufunc.arcsinh.at(invalid, 0));
                Assert.AreEqual("invalid value encountered in at", error.Message);
            }
        }

        [TestMethod]
        public void ReportsStatusAfterWritingTheWholeSelection()
        {
            using NDArray data = np.array(new[] { -1.0, 16.0 });
            using (np.errstate(all: "raise"))
            {
                FloatingPointError domain = Assert.ThrowsExactly<FloatingPointError>(() =>
                    np.ufunc.sqrt.at(data, new[] { 0, 1 }));
                Assert.AreEqual("invalid value encountered in at", domain.Message);
            }
            Assert.IsTrue(double.IsNaN(data.GetAtIndex<double>(0)));
            Assert.AreEqual(4.0, data.GetAtIndex<double>(1));

            using NDArray integers = np.array(new[] { 0, 1, 3 });
            using (np.errstate(all: "ignore", invalid: "raise"))
            {
                FloatingPointError cast = Assert.ThrowsExactly<FloatingPointError>(() =>
                    np.ufunc.reciprocal.at(integers, new[] { 0, 1, 2 }));
                Assert.AreEqual("invalid value encountered in at", cast.Message);
            }
            CollectionAssert.AreEqual(new[] { int.MinValue, 1, 0 }, integers.ToArray<int>());
        }

        [TestMethod]
        public void ValidatesBoundsOverlapWriteabilityAndNoLoopBeforeAnyWrite()
        {
            using NDArray reference = np.array(new long[] { 2, 1, 0, -1 });
            using NDArray indices = reference[":2"];
            np.ufunc.invert.at(reference, indices);
            CollectionAssert.AreEqual(new long[] { 2, -2, -1, -1 }, reference.ToArray<long>());
            Assert.ThrowsExactly<IndexError>(() => np.ufunc.sign.at(reference, new[] { 1, 6 }));
            CollectionAssert.AreEqual(new long[] { 2, -2, -1, -1 }, reference.ToArray<long>());
            reference.flags.writeable = false;
            Assert.AreEqual("operand array with iterator write flag set is read-only", Assert.ThrowsExactly<ValueError>(
                () => np.ufunc.positive.at(reference, 0)).Message);

            using NDArray booleans = np.array(new[] { true });
            Assert.ThrowsExactly<UFuncNoLoopError>(() => np.ufunc.sign.at(booleans, Array.Empty<int>()));
            using NDArray complex = np.zeros(1, DType.Complex64);
            Assert.ThrowsExactly<TypeError>(() => np.ufunc.cbrt.at(complex, Array.Empty<int>()));
        }
    }
}
