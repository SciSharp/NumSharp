using System;

namespace NumSharp.Tests.Math
{
    /// <summary>
    ///     Tests for np.sign dtype preservation.
    /// </summary>
    [TestClass]
    public class SignDtypeTests
    {
        /// <summary>
        ///     BUG 64 FIX: np.sign preserves input dtype for integer types.
        ///
        ///     NumPy:    np.sign(int32[]).dtype = int32
        ///     Fixed:    Returns int32
        ///     Was:      Returns Double
        /// </summary>
        [TestMethod]
        public void Sign_Int32_PreservesDtype()
        {
            var a = np.array(new int[] { -3, 0, 5 });
            var result = np.sign(a);

            result.dtype.Should().Be(typeof(int), "np.sign preserves input dtype");
            result.GetInt32(0).Should().Be(-1, "sign(-3) = -1");
            result.GetInt32(1).Should().Be(0, "sign(0) = 0");
            result.GetInt32(2).Should().Be(1, "sign(5) = 1");
        }

        /// <summary>
        ///     Test np.sign preserves dtype for other integer types.
        /// </summary>
        [TestMethod]
        public void Sign_Int64_PreservesDtype()
        {
            var a = np.array(new long[] { -100L, 0L, 100L });
            var result = np.sign(a);

            result.dtype.Should().Be(typeof(long), "np.sign preserves int64 dtype");
            result.GetInt64(0).Should().Be(-1L);
            result.GetInt64(1).Should().Be(0L);
            result.GetInt64(2).Should().Be(1L);
        }

        /// <summary>
        ///     Test np.sign preserves dtype for float types.
        /// </summary>
        [TestMethod]
        public void Sign_Double_PreservesDtype()
        {
            var a = np.array(new double[] { -2.5, 0.0, 3.7 });
            var result = np.sign(a);

            result.dtype.Should().Be(typeof(double), "np.sign preserves double dtype");
            result.GetDouble(0).Should().Be(-1.0);
            result.GetDouble(1).Should().Be(0.0);
            result.GetDouble(2).Should().Be(1.0);
        }

        /// <summary>
        ///     Test np.sign with byte type.
        /// </summary>
        [TestMethod]
        public void Sign_Byte_PreservesDtype()
        {
            // Byte is unsigned, so sign is always 0 or 1
            var a = np.array(new byte[] { 0, 1, 255 });
            var result = np.sign(a);

            result.dtype.Should().Be(typeof(byte), "np.sign preserves byte dtype");
            result.GetByte(0).Should().Be(0, "sign(0) = 0");
            result.GetByte(1).Should().Be(1, "sign(1) = 1");
            result.GetByte(2).Should().Be(1, "sign(255) = 1");
        }

        /// <summary>
        ///     The magnitude that the sign of a complex number is divided by is NumPy's <c>npy_hypot</c>, not <c>np.abs</c>: the two differ in
        ///     the last bit for a quarter of all numbers. Checked against NumPy's own values, and over random numbers of every size against
        ///     the quotient by <c>np.hypot</c>, through the function and through np.evaluate.
        /// </summary>
        [NDScoped]
        [TestMethod]
        public void Sign_Complex_DividesByTheHypot()
        {
            // NumPy 2.5.4's np.sign, bits. The last magnitude overflows although both parts are finite: NumPy answers for the imaginary axis.
            foreach (var (real, imaginary, signReal, signImaginary) in new[]
                     {
                         (-3.0, -3.0, 0xbfe6a09e667f3bcdUL, 0xbfe6a09e667f3bcdUL), (0.2987455375084699, 0.3024274856995324, 0x3fe67d08842a9eaeUL, 0x3fe6c3fca92fc760UL),
                         (-0.8905918387572742, 0.8778433005938148, 0xbfe6ca39ccbf59f8UL, 0x3fe676b5f05d67ecUL), (0.1, 0.1, 0x3fe6a09e667f3bccUL, 0x3fe6a09e667f3bccUL),
                         (3e-151, 4e-151, 0x3fe3333333333334UL, 0x3fe999999999999aUL), (1e150, -1e150, 0x3fe6a09e667f3bcdUL, 0xbfe6a09e667f3bcdUL),
                         (5e-324, 5e-324, 0x3ff0000000000000UL, 0x3ff0000000000000UL), (1.5e308, 1.7e308, 0UL, 0x3ff0000000000000UL),
                     })
            {
                var sign = np.sign(np.array(new[] { new System.Numerics.Complex(real, imaginary) })).GetComplex(0);
                (BitConverter.DoubleToUInt64Bits(sign.Real), BitConverter.DoubleToUInt64Bits(sign.Imaginary)).Should().Be((signReal, signImaginary), $"NumPy's sign of ({real:R}, {imaginary:R})");
            }

            // Sizes from 2^-1000 to 2^1000: the root of the squares serves most of them, a rescaled one the ends.
            var rng = new System.Random(12);
            double Part() => System.Math.ScaleB(rng.NextDouble() - 0.5, rng.Next(4) == 0 ? rng.Next(-1000, 1000) : rng.Next(-3, 3));
            var z = new System.Numerics.Complex[20_000];
            for (var i = 0; i < z.Length; i++)
                z[i] = new System.Numerics.Complex(Part(), Part());
            NDArray a = np.array(z), magnitude = np.hypot(np.real(a), np.imag(a));
            double[] signReals = (np.real(a) / magnitude).ToArray<double>(), signImaginaries = (np.imag(a) / magnitude).ToArray<double>();
            foreach (var (result, how) in new[] { (np.sign(a), "np.sign"), (np.evaluate(np.sign((NumSharp.Backends.Iteration.NDExpr)a)), "np.evaluate") })
            {
                np.real(result).ToArray<double>().Should().Equal(signReals, how);
                np.imag(result).ToArray<double>().Should().Equal(signImaginaries, how);
            }
        }

        /// <summary>
        ///     The sign of a complex number is <c>z / |z|</c> part by part, so a part of -0.0 stays -0.0. The runtime's own
        ///     <c>Complex / double</c> keeps that sign up to .NET 10 and loses it since .NET 11, which this test notices when it runs
        ///     there. A zero, an infinity and a NaN take NumPy's fixed answers, whose zeros are positive and whose NaN is 0x7ff8….
        /// </summary>
        /// <param name="real">The number's real part.</param>
        /// <param name="imaginary">The number's imaginary part.</param>
        /// <param name="signReal">The bits of the real part of NumPy 2.5.4's <c>np.sign</c>.</param>
        /// <param name="signImaginary">The bits of the imaginary part of NumPy 2.5.4's <c>np.sign</c>.</param>
        [TestMethod]
        [DataRow(-1.0, -0.0, 0xbff0000000000000UL, 0x8000000000000000UL)]
        [DataRow(-0.0, 1.0, 0x8000000000000000UL, 0x3ff0000000000000UL)]
        [DataRow(3.0, -0.0, 0x3ff0000000000000UL, 0x8000000000000000UL)]
        [DataRow(-0.0, -2.0, 0x8000000000000000UL, 0xbff0000000000000UL)]
        [DataRow(0.0, -0.0, 0UL, 0UL)]
        [DataRow(-0.0, 0.0, 0UL, 0UL)]
        [DataRow(-0.0, -0.0, 0UL, 0UL)]
        [DataRow(-3.0, 4.0, 0xbfe3333333333333UL, 0x3fe999999999999aUL)]
        [DataRow(1e-320, -0.0, 0x3ff0000000000000UL, 0x8000000000000000UL)]
        [DataRow(-0.0, 5e-324, 0x8000000000000000UL, 0x3ff0000000000000UL)]
        [DataRow(1e200, -1e200, 0x3fe6a09e667f3bccUL, 0xbfe6a09e667f3bccUL)]
        [DataRow(1e308, 1e308, 0x3fe6a09e667f3bccUL, 0x3fe6a09e667f3bccUL)]
        [DataRow(double.PositiveInfinity, -0.0, 0x3ff0000000000000UL, 0UL)]
        [DataRow(double.NegativeInfinity, 5.0, 0xbff0000000000000UL, 0UL)]
        [DataRow(-0.0, double.NegativeInfinity, 0UL, 0xbff0000000000000UL)]
        [DataRow(double.PositiveInfinity, double.PositiveInfinity, 0x7ff8000000000000UL, 0x7ff8000000000000UL)]
        [DataRow(double.PositiveInfinity, double.NaN, 0x3ff0000000000000UL, 0UL)]
        [DataRow(double.NaN, -0.0, 0x7ff8000000000000UL, 0x7ff8000000000000UL)]
        public void Sign_Complex_DividesEachPart_AndKeepsTheSignOfAZeroPart(double real, double imaginary, ulong signReal, ulong signImaginary)
        {
            // Five copies and their reversed view: the kernel's contiguous loop and its strided one.
            var z = new System.Numerics.Complex(real, imaginary);
            var a = np.array(new[] { z, z, z, z, z });

            foreach (var result in new[] { np.sign(a), np.sign(a["::-1"]) })
            {
                result.typecode.Should().Be(NPTypeCode.Complex, "np.sign preserves complex128");
                for (var i = 0; i < 5; i++)
                {
                    var sign = result.GetComplex(i);
                    BitConverter.DoubleToUInt64Bits(sign.Real).Should().Be(signReal, $"of the real part of sign(({real:R}, {imaginary:R}))");
                    BitConverter.DoubleToUInt64Bits(sign.Imaginary).Should().Be(signImaginary, $"of the imaginary part of sign(({real:R}, {imaginary:R}))");
                }
            }
        }
    }
}
