using System;
using System.Linq;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Fuzz;

[TestClass]
[TestCategory("FuzzMatrix")]
public class ExponentialOracleTests
{
    // NumPy 2.5.4 win-amd64. Reference values are np.<op>(np.resize(
    // np.array(points, dtype), 8193)). The unit tests separately check
    // the original host's scalar results, including the last bit.
    private static readonly double[] Points =
    [
        -10.0, -2.0, -1.0, -0.75,
        -0.5, -0.25, -2.3283064365386963e-10, -0.0,
        0.0, 2.3283064365386963e-10, 0.25, 0.5,
        1.0, 2.0, 3.0, 4.0,
        4.521515012961586, 6.292837139355409, 7.600753878988677, 9.999999999999998,
        10.0, 16.0, 32.0, 64.0,
    ];

    [TestMethod]
    public void ExponentialSinglePowersAndInterior()
    {
        var data = Enumerable.Range(0, 8193).Select(i => (float)Points[i % Points.Length]).ToArray();
        using var input = np.array(data);
        Check(np.exp(input),
        [
            4.539992369245738e-05f, 0.1353352814912796f, 0.3678794205188751f, 0.4723665416240692f,
            0.6065306663513184f, 0.7788007259368896f, 1.0f, 1.0f,
            1.0f, 1.0f, 1.2840255498886108f, 1.6487212181091309f,
            2.7182819843292236f, 7.3890557289123535f, 20.08553695678711f, 54.598148345947266f,
            91.97482299804688f, 540.6851806640625f, 1999.7025146484375f, 22026.466796875f,
            22026.466796875f, 8886111.0f, 78962956959744.0f, 6.23514943204966e+27f,
        ], 1);
        Check(np.exp2(input),
        [
            0.0009765625f, 0.25f, 0.5f, 0.5946035385131836f,
            0.7071067690849304f, 0.8408964276313782f, 1.0f, 1.0f,
            1.0f, 1.0f, 1.1892070770263672f, 1.4142135381698608f,
            2.0f, 4.0f, 8.0f, 16.0f,
            22.967388153076172f, 78.40300750732422f, 194.1131134033203f, 1024.0f,
            1024.0f, 65536.0f, 4294967296.0f, 1.8446744073709552e+19f,
        ], 1);
        Check(np.expm1(input),
        [
            -0.9999545812606812f, -0.8646647334098816f, -0.6321205496788025f, -0.5276334285736084f,
            -0.39346933364868164f, -0.22119921445846558f, -2.3283064365386963e-10f, -0.0f,
            0.0f, 2.3283064365386963e-10f, 0.2840254306793213f, 0.6487212181091309f,
            1.7182817459106445f, 6.389056205749512f, 19.08553695678711f, 53.598148345947266f,
            90.97482299804688f, 539.6851806640625f, 1998.70263671875f, 22025.46484375f,
            22025.46484375f, 8886110.0f, 78962956959744.0f, 6.235148841753849e+27f,
        ], 3);

        static void Check(NDArray result, float[] expected, int maxUlp)
        {
            using (result)
            {
                Assert.AreEqual(NPTypeCode.Single, result.typecode);
                var values = result.ToArray<float>();
                Assert.AreEqual(8193, values.Length);
                for (int i = 0; i < values.Length; i++)
                {
                    var reference = expected[i % expected.Length];
                    long want = BitConverter.SingleToInt32Bits(reference);
                    long got = BitConverter.SingleToInt32Bits(values[i]);
                    if (reference == 0)
                        Assert.AreEqual(want, got);
                    else if (got < want - maxUlp || got > want + maxUlp)
                        Assert.Fail($"Lane {i} returned {values[i]:R} for {reference:R}");
                }
            }
        }
    }

    [TestMethod]
    public void ExponentialDoublePowersAndInterior()
    {
        var data = Enumerable.Range(0, 8193).Select(i => (double)Points[i % Points.Length]).ToArray();
        using var input = np.array(data);
        Check(np.exp(input),
        [
            4.5399929762484854e-05, 0.1353352832366127, 0.36787944117144233, 0.4723665527410147,
            0.6065306597126334, 0.7788007830714049, 0.9999999997671694, 1.0,
            1.0, 1.0000000002328306, 1.2840254166877414, 1.6487212707001282,
            2.718281828459045, 7.38905609893065, 20.085536923187668, 54.598150033144236,
            91.97483554615661, 540.6851541863118, 1999.7028609682761, 22026.465794806678,
            22026.465794806718, 8886110.520507872, 78962960182680.69, 6.235149080811617e+27,
        ], 1);
        Check(np.exp2(input),
        [
            0.0009765625, 0.25, 0.5, 0.5946035575013605,
            0.7071067811865476, 0.8408964152537145, 0.9999999998386141, 1.0,
            1.0, 1.0000000001613858, 1.189207115002721, 1.4142135623730951,
            2.0, 4.0, 8.0, 16.0,
            22.967389984337743, 78.40301010902682, 194.11312765519622, 1023.9999999999987,
            1024.0, 65536.0, 4294967296.0, 1.8446744073709552e+19,
        ], 1);
        Check(np.expm1(input),
        [
            -0.9999546000702375, -0.8646647167633873, -0.6321205588285577, -0.5276334472589853,
            -0.39346934028736663, -0.22119921692859512, -2.3283064362676457e-10, -0.0,
            0.0, 2.328306436809747e-10, 0.2840254166877415, 0.6487212707001282,
            1.718281828459045, 6.38905609893065, 19.085536923187668, 53.598150033144236,
            90.97483554615661, 539.6851541863118, 1998.7028609682761, 22025.465794806678,
            22025.465794806718, 8886109.520507872, 78962960182679.69, 6.235149080811617e+27,
        ], 3);

        static void Check(NDArray result, double[] expected, int maxUlp)
        {
            using (result)
            {
                Assert.AreEqual(NPTypeCode.Double, result.typecode);
                var values = result.ToArray<double>();
                Assert.AreEqual(8193, values.Length);
                for (int i = 0; i < values.Length; i++)
                {
                    var reference = expected[i % expected.Length];
                    long want = BitConverter.DoubleToInt64Bits(reference);
                    long got = BitConverter.DoubleToInt64Bits(values[i]);
                    if (reference == 0)
                        Assert.AreEqual(want, got);
                    else if (got < want - maxUlp || got > want + maxUlp)
                        Assert.Fail($"Lane {i} returned {values[i]:R} for {reference:R}");
                }
            }
        }
    }
}
