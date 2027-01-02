using System;
using System.Security.Cryptography;
using NumSharp.Backends;

namespace NumSharp.Tests.Creation
{
    /// <summary>
    ///     <c>np.linspace</c>'s ramp in vectors against NumPy's statements in scalars, <c>y = arange(0, num) * step; y += start; y[-1] = stop</c>
    ///     (<c>numpy/_core/function_base.py</c>), and fills of more elements than 32 bits count.
    /// </summary>
    [TestClass]
    public class LinspaceRampTests
    {
        // NumPy 2.5.4, in the loop order below:
        // h.update(np.linspace(start, stop, n, endpoint=end, dtype=dt).tobytes())
        [TestMethod]
        [DataRow(NPTypeCode.Single, "E6AC5675E81622C04819E8014362B6764D4CAC80A1356EDB087DE4E69FBE7B74")]
        [DataRow(NPTypeCode.Double, "CFF6F4FE6EA046C4CFAA7F3087CB73D254AE699180A370D99A39C7F92D5006DD")]
        public void RampBytesAcrossVectorBoundaries(NPTypeCode type, string expected)
        {
            using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
            var bounds = new[] { (-1.3, 8.47), (1.0, -0.0), (9.0, -19.37), (0.0, double.Epsilon), (1e-313, 6e-313) };
            foreach (int n in new[] { 0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 129 })
                foreach (bool end in new[] { false, true })
                    foreach (var (start, stop) in bounds)
                    {
                        using var samples = np.linspace(start, stop, n, end, type);
                        Assert.AreEqual(type, samples.typecode);
                        hash.AppendData(samples.tobytes());
                    }
            Assert.AreEqual(expected, Convert.ToHexString(hash.GetHashAndReset()));
        }

        /// <summary>Every length around the vector loop's step, with ends whose samples need both roundings, as float64 and as float32.</summary>
        [TestMethod]
        public void EveryLength_IsNumPysTwoRoundings()
        {
            var draw = new System.Random(5);
            for (int num = 1; num <= 80; num++)
                for (int round = 0; round < 12; round++)
                {
                    double start = (draw.NextDouble() - 0.5) * System.Math.Pow(10, draw.Next(-6, 7)), stop = (draw.NextDouble() - 0.5) * System.Math.Pow(10, draw.Next(-6, 7));
                    Same(start, stop, num);
                }

            Same(0, 1, 100_003);
            Same(-3.7, 1e300, 1001);
            Same(1e-320, 3e-320, 50);   // the step is a denormal number that stays above zero
            Same(0, 5e-324, 20);        // and here it underflows to zero, where NumPy divides first (gh-5437)
            Same(1e-323, 4e-323, 100);
        }

        /// <summary>Ends that are infinite or no number: every sample is what the scalar statements make, the sign and the payload of a NaN
        ///     included.</summary>
        [TestMethod]
        public void EndsThatAreNoNumbers()
        {
            double[] ends = { 0, 1, -0.0, double.PositiveInfinity, double.NegativeInfinity, double.NaN, BitConverter.Int64BitsToDouble(0x7ff8000000000123), double.MaxValue, -double.MaxValue };
            foreach (double start in ends)
                foreach (double stop in ends)
                    foreach (int num in new[] { 2, 9, 30 })
                        if (stop - start != 0)
                            Same(start, stop, num);
        }

        /// <summary>A fill of more than 2^32 elements reaches the last one: the loop once counted them in 32 bits.</summary>
        [TestMethod, HighMemory]
        public void FillsBeyond32Bits()
        {
            long count = (1L << 32) + 1000;
            using NDArray a = np.full(new Shape(count), (short)7);
            foreach (long at in new[] { 0, 999, 1000, count / 2, count - 1 })
                a.GetInt16(at).Should().Be(7, $"element {at} of {count}");
        }

        /// <summary>Compares the samples with the scalar statements, with the last sample at the other end and without.</summary>
        /// <param name="start">The first end.</param>
        /// <param name="stop">The other end.</param>
        /// <param name="num">The number of samples.</param>
        private static void Same(double start, double stop, int num)
        {
            foreach (bool endpoint in new[] { true, false })
            {
                double div = endpoint ? num - 1 : num, step = (stop - start) / div;
                if (div == 0)
                    continue;   // one sample: NumPy's third formula, which no loop over samples serves
                double[] samples = np.linspace(start, stop, num, endpoint).ToArray<double>();
                float[] rounded = np.linspace(start, stop, num, endpoint, np.float32).ToArray<float>();
                for (int i = 0; i < num; i++)
                {
                    double sample = endpoint && num > 1 && i == num - 1 ? stop : step == 0 ? i / div * (stop - start) + start : i * step + start;
                    if (BitConverter.DoubleToInt64Bits(samples[i]) != BitConverter.DoubleToInt64Bits(sample) && !(double.IsNaN(sample) && double.IsNaN(samples[i])))
                        Assert.Fail($"linspace({start:R}, {stop:R}, {num}, endpoint={endpoint})[{i}] is {samples[i]:R}, not {sample:R}");
                    if (BitConverter.SingleToInt32Bits(rounded[i]) != BitConverter.SingleToInt32Bits((float)sample) && !(double.IsNaN(sample) && float.IsNaN(rounded[i])))
                        Assert.Fail($"linspace({start:R}, {stop:R}, {num}, endpoint={endpoint}, float32)[{i}] is {rounded[i]:R}, not {(float)sample:R}");
                }
            }
        }
    }
}
