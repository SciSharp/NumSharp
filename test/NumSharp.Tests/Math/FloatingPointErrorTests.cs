using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Threading.Tasks;

namespace NumSharp.Tests.Math
{
    [TestClass]
    public class FloatingPointErrorTests
    {
        [TestMethod]
        public void ReportsAndRestoresModesAcrossNestedScopes()
        {
            using System.IDisposable restore = np.errstate();
            Dictionary<string, string> defaults = np.seterr(all: "ignore", divide: "raise");
            Assert.AreEqual("warn", defaults["divide"]);
            Assert.AreEqual("ignore", defaults["under"]);
            Assert.AreEqual("ignore", np.geterr()["invalid"]);
            using NDArray numerator = np.array(new[] { 1d, 0d });
            using NDArray zero = NDArray.Scalar(0d);
            Assert.AreEqual("divide by zero encountered in divide",
                Assert.ThrowsExactly<FloatingPointError>(() => np.divide(numerator, zero)).Message);
            using (np.errstate(divide: "ignore", invalid: "raise"))
                Assert.AreEqual("invalid value encountered in divide",
                    Assert.ThrowsExactly<FloatingPointError>(() => np.true_divide(numerator, zero)).Message);
            Assert.AreEqual("raise", np.geterr()["divide"]);
            Assert.AreEqual("ignore", np.geterr()["invalid"]);
            Assert.AreEqual("invalid error mode 'Raise'", Assert.ThrowsExactly<ValueError>(() => np.seterr(invalid: "Raise")).Message);
            Assert.AreEqual("ignore", np.geterr()["invalid"]);
        }

        [TestMethod]
        public void CallReceivesTheWholeStatusAndLogReceivesOrderedMessages()
        {
            using System.IDisposable restore = np.errstate(all: "ignore");
            using NDArray numerator = np.array(new[] { 1d, 0d });
            using NDArray zero = NDArray.Scalar(0d);
            List<(string, int)> events = new List<(string, int)>();
            System.Action<string, int> handler = (kind, flags) => events.Add((kind, flags));
            Assert.IsNull(np.seterrcall(handler));
            Assert.AreSame(handler, np.geterrcall());
            using (np.errstate(divide: "call"))
            using (np.divide(numerator, zero)) { }
            CollectionAssert.AreEqual(new[] { ("divide by zero", 9) }, events);

            using StringWriter writer = new StringWriter(CultureInfo.InvariantCulture);
            using (np.errstate(call: writer, all: "log"))
            using (np.divide(numerator, zero)) { }
            Assert.AreEqual("Warning: divide by zero encountered in divide\nWarning: invalid value encountered in divide\n", writer.ToString());
            Assert.AreSame(handler, np.geterrcall());
            using (np.errstate(call: null, divide: "call"))
                Assert.AreEqual("python callback specified for divide by zero (in  divide) but no function found.",
                    Assert.ThrowsExactly<NameError>(() => np.divide(numerator, zero)).Message);
        }

        [TestMethod]
        public void DoesNotRaiseForExactSubnormalDivision()
        {
            using System.IDisposable errors = np.errstate(all: "raise");
            using NDArray minimumNormal = NDArray.Scalar(double.ScaleB(1.0, -1022));
            using NDArray minimumSubnormal = NDArray.Scalar(double.Epsilon);
            using NDArray two = NDArray.Scalar(2d);
            using NDArray exact = np.divide(minimumNormal, two);
            Assert.AreEqual(double.ScaleB(1.0, -1023), exact.GetDouble());
            Assert.AreEqual("underflow encountered in divide",
                Assert.ThrowsExactly<FloatingPointError>(() => np.divide(minimumSubnormal, two)).Message);
            using NDArray halfNormal = NDArray.Scalar((System.Half)0.00006103515625);
            using NDArray halfTwo = NDArray.Scalar((System.Half)2);
            using NDArray halfExact = np.divide(halfNormal, halfTwo);
            Assert.AreEqual((System.Half)0.000030517578125, halfExact.GetHalf());
        }

        [TestMethod]
        public void OnlySelectedPositionsCountAndOutIsWrittenBeforeReporting()
        {
            using System.IDisposable errors = np.errstate(all: "raise");
            using NDArray data = np.array(new[] { -4d, 9d });
            using NDArray where = np.array(new[] { false, true });
            Assert.AreSame(data, np.sqrt(data, @out: data, where: where));
            CollectionAssert.AreEqual(new[] { -4d, 3d }, data.ToArray<double>());
            Assert.AreEqual("invalid value encountered in sqrt",
                Assert.ThrowsExactly<FloatingPointError>(() => np.sqrt(data, @out: data)).Message);
            Assert.IsTrue(double.IsNaN(data.GetDouble(0)));
            Assert.AreEqual(System.Math.Sqrt(3), data.GetDouble(1));
            using NDArray exponents = np.array(new[] { 1000d, -1000d });
            Assert.AreEqual("overflow encountered in exp", Assert.ThrowsExactly<FloatingPointError>(() => np.exp(exponents)).Message);
            using (np.errstate(over: "ignore"))
                Assert.AreEqual("underflow encountered in exp", Assert.ThrowsExactly<FloatingPointError>(() => np.exp(exponents)).Message);
        }

        [TestMethod]
        public async Task ErrorModesAreIsolatedInAsyncExecutionContexts()
        {
            using System.IDisposable errors = np.errstate(all: "ignore", invalid: "raise");
            await Task.Run(async () =>
            {
                Assert.AreEqual("raise", np.geterr()["invalid"]);
                using System.IDisposable child = np.errstate(invalid: "call");
                await Task.Yield();
                Assert.AreEqual("call", np.geterr()["invalid"]);
            });
            Assert.AreEqual("raise", np.geterr()["invalid"]);
        }

        [TestMethod]
        public void ErrorScopeRestoresTheUfuncBufferSizeAfterAnException()
        {
            using IDisposable restore = np.errstate();
            np.setbufsize(4096);
            using (np.errstate())
            {
                np.setbufsize(2048);
                Assert.ThrowsExactly<InvalidOperationException>(() =>
                {
                    using IDisposable inner = np.errstate();
                    np.setbufsize(1024);
                    Assert.AreEqual(1024L, np.getbufsize());
                    throw new InvalidOperationException();
                });
                Assert.AreEqual(2048L, np.getbufsize());
            }
            Assert.AreEqual(4096L, np.getbufsize());
        }

        [TestMethod]
        public void DedicatedThreadStartsWithDefaultErrorModes()
        {
            using IDisposable errors = np.errstate(all: "ignore", invalid: "raise");
            string childMode = null;
            System.Threading.Thread thread = new(() => childMode = np.geterr()["invalid"]);
            thread.Start();
            thread.Join();
            Assert.AreEqual("warn", childMode);
            Assert.AreEqual("raise", np.geterr()["invalid"]);
        }

        [TestMethod]
        public void MaskedDivideSuppressesUnderflowOnlyInItsDomainCheck()
        {
            using IDisposable errors = np.errstate(all: "raise");
            using NDArray numerator = NDArray.Scalar(0.1d);
            using NDArray denominator = NDArray.Scalar(1d);
            using NDScope lifetime = NDScope.Open();
            NDMaskedArray quotient = np.ma.divide(numerator, denominator);
            Assert.AreEqual(0.1d, quotient._data.GetDouble());
            Assert.IsNull(quotient._mask);
            using NDArray values = np.array(new[] { 0.1d, 0.2d });
            Assert.AreEqual(0.15000000000000002d, np.ma.mean(values)._data.GetDouble());
            Assert.AreEqual(0.0025000000000000005d, np.ma.var(values)._data.GetDouble());
            using NDArray matrix = np.array(new double[,] { { 1d, 2d }, { 3d, 4d } });
            using NDArray mask = np.array(new bool[,] { { false, false }, { true, false } });
            NDMaskedArray masked = np.ma.array(matrix, mask: mask);
            NDMaskedArray variance = np.ma.var(masked, axis: 1, ddof: 2);
            CollectionAssert.AreEqual(new[] { true, true }, variance._mask.ToArray<bool>());
            using NDArray tiny = NDArray.Scalar(double.Epsilon);
            using NDArray two = NDArray.Scalar(2d);
            Assert.AreEqual("underflow encountered in divide",
                Assert.ThrowsExactly<FloatingPointError>(() => np.ma.divide(tiny, two)).Message);
        }

        [TestMethod]
        public void ArithmeticFlagsAndMaskedDomainsFollowTheActivePolicy()
        {
            using System.IDisposable errors = np.errstate(all: "raise");
            using NDArray maximum = NDArray.Scalar(float.MaxValue);
            using NDArray infinity = NDArray.Scalar(float.PositiveInfinity);
            using NDArray tiny = NDArray.Scalar(float.Epsilon);
            using NDArray half = NDArray.Scalar(0.5f);
            Assert.AreEqual("overflow encountered in add", Assert.ThrowsExactly<FloatingPointError>(() => np.add(maximum, maximum)).Message);
            Assert.AreEqual("invalid value encountered in subtract", Assert.ThrowsExactly<FloatingPointError>(() => np.subtract(infinity, infinity)).Message);
            Assert.AreEqual("underflow encountered in multiply", Assert.ThrowsExactly<FloatingPointError>(() => np.multiply(tiny, half)).Message);

            using NDScope scope = NDScope.Open();
            NDArray values = np.array(new[] { -1d, 4d });
            NDMaskedArray masked = np.ma.sqrt(values);
            CollectionAssert.AreEqual(new[] { true, false }, np.ma.getmaskarray(masked).ToArray<bool>());
        }

        [TestMethod]
        public void LogarithmsAndAtanhReportPolesSeparatelyFromInvalidArguments()
        {
            List<(string, int)> events = new();
            using IDisposable errors = np.errstate((message, flags) => events.Add((message, flags)), all: "call");
            using NDArray logInput = np.array(new[] { -1d, -0d, 1d });
            using NDArray hyperbolicInput = np.array(new[] { 2d, -1d, 0d });
            foreach (Func<NDArray, NDArray> operation in new Func<NDArray, NDArray>[]
                     { value => np.log(value), value => np.log2(value), value => np.log10(value) })
            {
                events.Clear();
                using NDArray result = operation(logInput);
                CollectionAssert.AreEqual(new[] { ("divide by zero", 9), ("invalid value", 9) }, events);
            }
            events.Clear();
            using NDArray hyperbolic = np.arctanh(hyperbolicInput);
            CollectionAssert.AreEqual(new[] { ("divide by zero", 9), ("invalid value", 9) }, events);
        }

        [TestMethod]
        public void Log1pDistinguishesHalfValuesAtBothSidesOfTheNormalBoundary()
        {
            using IDisposable errors = np.errstate(all: "raise");
            using NDArray positive = NDArray.Scalar(BitConverter.UInt16BitsToHalf(0x0400));
            using NDArray negative = NDArray.Scalar(BitConverter.UInt16BitsToHalf(0x8400));
            using NDArray tiny = NDArray.Scalar(Half.Epsilon);
            Assert.AreEqual("underflow encountered in log1p",
                Assert.ThrowsExactly<FloatingPointError>(() => np.log1p(positive)).Message);
            using NDArray exact = np.log1p(tiny);
            using NDArray normal = np.log1p(negative);
            Assert.AreEqual(Half.Epsilon, exact.GetHalf());
            Assert.AreEqual(negative.GetHalf(), normal.GetHalf());
        }

        [TestMethod]
        public void ReciprocalAndSquareReportRangeErrors()
        {
            using IDisposable errors = np.errstate(all: "raise");
            using NDArray tiny = NDArray.Scalar(double.Epsilon);
            using NDArray maximum = NDArray.Scalar(double.MaxValue);
            Assert.AreEqual("overflow encountered in reciprocal",
                Assert.ThrowsExactly<FloatingPointError>(() => np.reciprocal(tiny)).Message);
            Assert.AreEqual("underflow encountered in reciprocal",
                Assert.ThrowsExactly<FloatingPointError>(() => np.reciprocal(maximum)).Message);
            Assert.AreEqual("overflow encountered in square",
                Assert.ThrowsExactly<FloatingPointError>(() => np.square(maximum)).Message);
            Assert.AreEqual("underflow encountered in square",
                Assert.ThrowsExactly<FloatingPointError>(() => np.square(tiny)).Message);
        }
    }
}
