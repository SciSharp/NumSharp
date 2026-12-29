using System;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Text;

namespace NumSharp.Tests.Math
{
    [TestClass]
    public class BinaryAtTests
    {
        [TestMethod]
        public void PowerReportsNegativeIntegerExponentAfterVisitingOtherIndices()
        {
            using NDArray target = np.array(new[] { 2, 2, 2 });
            using NDArray powers = np.array(new[] { 2, -1, 3 });
            Assert.AreEqual("Integers to negative integer powers are not allowed.", Assert.ThrowsExactly<ValueError>(
                () => np.ufunc.power.at(target, new[] { 0, 1, 2 }, powers)).Message);
            CollectionAssert.AreEqual(new[] { 4, 2, 8 }, target.ToArray<int>());
        }

        [TestMethod]
        public void ComplexPowerUsesNativeWidthAndPositiveNaNs()
        {
            using NDArray target = np.array(new[] { default(Complex64), new Complex64(2f, 3f) });
            using NDArray powers = np.array(new[] { new Complex64(-1f, 0f), new Complex64(.5f, .2f) });
            np.ufunc.power.at(target, new[] { 0, 1 }, powers);
            Assert.AreSame(DType.Complex64, target.dtype);
            Complex64 invalid = target.GetAtIndex<Complex64>(0);
            Assert.AreEqual(0x7fc00000u, BitConverter.SingleToUInt32Bits(invalid.Real));
            Assert.AreEqual(0x7fc00000u, BitConverter.SingleToUInt32Bits(invalid.Imaginary));
            Complex64 finite = target.GetAtIndex<Complex64>(1);
            if (OperatingSystem.IsWindows() && RuntimeInformation.ProcessArchitecture == Architecture.X64)
            {
                // NumPy 2.5.4's UCRT cpowf path for this nonintegral exponent.
                Assert.AreEqual(0x3f9263a2u, BitConverter.SingleToUInt32Bits(finite.Real));
                Assert.AreEqual(0x3f87cce3u, BitConverter.SingleToUInt32Bits(finite.Imaginary));
            }
            else
            {
                Assert.AreEqual(1.1436656f, finite.Real, 5e-7f);
                Assert.AreEqual(1.0609401f, finite.Imaginary, 5e-7f);
            }
        }

        [TestMethod]
        public void ComparisonRecastsBooleansBetweenVisitsToWideFixedAndVariableText()
        {
            foreach ((string lhs, string rhs) in new[] { ("U30", "T"), ("T", "U30"), ("T", "T") })
            {
                using NDArray target = np.array(new[] { "alpha-long-string-thats-wide", "False" }, dtype: lhs);
                using NDArray values = np.array(new[] { "z", "False", "False" }, dtype: rhs);
                np.ufunc.equal.at(target, new[] { 0, 0, 1 }, values);
                Assert.AreEqual("True", target.GetAtIndex(0));
                Assert.AreEqual("True", target.GetAtIndex(1));
            }

            using NDArray bytes = np.array(new[] { "alpha-long-string-thats-wide", "False" }, dtype: "S30");
            using NDArray byteValues = np.array(new[] { "z", "False", "False" }, dtype: "S4");
            np.ufunc.equal.at(bytes, new[] { 0, 0, 1 }, byteValues);
            CollectionAssert.AreEqual(Encoding.ASCII.GetBytes("False"), (byte[])bytes.GetAtIndex(0));
            CollectionAssert.AreEqual(Encoding.ASCII.GetBytes("False"), (byte[])bytes.GetAtIndex(1));
        }

        [TestMethod]
        public void FloorDivideReportsTrivialAndBufferedStatusNames()
        {
            using IDisposable errors = np.errstate(all: "raise");
            using NDArray target = np.array(new[] { 1 });
            using NDArray zeros = np.array(new[] { 0 });
            Assert.AreEqual("divide by zero encountered in floor_divide", Assert.ThrowsExactly<FloatingPointError>(
                () => np.ufunc.floor_divide.at(target, Slice.All, zeros)).Message);
            using NDArray two = np.array(new[] { 1, 2 });
            using NDArray zero = NDArray.Scalar(0);
            Assert.AreEqual("divide by zero encountered in at", Assert.ThrowsExactly<FloatingPointError>(
                () => np.ufunc.floor_divide.at(two, Slice.All, zero)).Message);
            CollectionAssert.AreEqual(new int[] { 0, 0 }, two.ToArray<int>());
            using NDArray indexed = np.array(new[] { 1, 2 });
            Assert.AreEqual("divide by zero encountered in floor_divide", Assert.ThrowsExactly<FloatingPointError>(
                () => np.ufunc.floor_divide.at(indexed, new[] { 0 }, zero)).Message);
            CollectionAssert.AreEqual(new int[] { 0, 2 }, indexed.ToArray<int>());
            using NDArray matrix = np.array(new[,] { { 1, 1 } });
            using NDArray matrixZeros = np.array(new[,] { { 0, 0 } });
            Assert.AreEqual(2, matrix.ndim);
            Assert.AreEqual("divide by zero encountered in at", Assert.ThrowsExactly<FloatingPointError>(
                () => np.ufunc.floor_divide.at(matrix, Slice.All, matrixZeros)).Message);
        }

        [TestMethod]
        [WindowsOnly]
        public void ComplexPowerUsesTheRealLoopForPositiveRealBasesAndRealExponents()
        {
            using NDArray values = np.array(new Complex64[] { new(1, 0), new(0.5f, 0), new(1e35f, 0) });
            using NDArray exponents = np.array(new Complex64[] { new(float.NaN, 0), new(float.NegativeInfinity, 0), new(1e35f, 0) });
            np.ufunc.power.at(values, new[] { 0, 1, 2 }, exponents);
            CollectionAssert.AreEqual(new Complex64[] { new(1, 0), new(float.PositiveInfinity, 0),
                new(float.PositiveInfinity, 0) }, values.ToArray<Complex64>());

            using NDArray widened = np.array(new Complex[] { Complex.One, new(0.5, 0) });
            using NDArray nan = NDArray.Scalar(new Complex(double.NaN, 0));
            np.ufunc.float_power.at(widened, new[] { 0, 1 }, nan);
            Assert.AreEqual(Complex.One, widened.GetAtIndex<Complex>(0));
            Complex result = widened.GetAtIndex<Complex>(1);
            Assert.IsTrue(double.IsNaN(result.Real));
            Assert.AreEqual(0.0, result.Imaginary);
        }
    }
}
