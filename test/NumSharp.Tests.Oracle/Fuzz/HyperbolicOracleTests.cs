using System;
using System.Linq;
using System.Security.Cryptography;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Fuzz;

[TestClass]
[TestCategory("FuzzMatrix")]
public class HyperbolicOracleTests
{
    // NumPy 2.5.4. The first two nonzero inputs are float32's smallest
    // subnormal and negative smallest normal, exactly representable in double.
    private static readonly double[] Points =
    [
        0, -0.0, float.Epsilon, -1.1754943508222875e-38, 0.125, -0.25, 0.375, -0.5,
        0.75, -0.875, 0.999, -0.99999994, 0.76807785, 0.21690823, 1, -1
    ];

    [TestMethod]
    public void HyperbolicSingleReversedStep()
    {
        // x = np.resize(np.array(points, 'f'), (17, 513))
        // base = np.empty((17, 1025), 'f')
        // base[:, ::-2] = x
        // np.sinh(base[:, ::-2]), np.cosh(base[:, ::-2])
        float[] sinh = [0, -0.0f, float.Epsilon, -1.17549435e-38f, 0.12532577f, -0.25261232f,
            0.38385108f, -0.5210953f, 0.8223167f, -0.9910066f, 1.1736587f, -1.17520106f,
            0.84585744f, 0.21861313f, 1.1752012f, -1.1752012f];
        float[] cosh = [1, 1, 1, 1, 1.00782263f, 1.03141308f, 1.07114029f, 1.12762594f,
            1.29468334f, 1.40786862f, 1.54190624f, 1.54308057f, 1.3097614f, 1.02361703f,
            1.54308069f, 1.54308069f];
        var data = new float[17 * 1025];
        for (int i = 0; i < 17 * 513; i++)
            data[i / 513 * 1025 + 1024 - 2 * (i % 513)] = (float)Points[i % Points.Length];
        using var parent = np.array(data);
        using var matrix = parent.reshape(17, 1025);
        using var view = matrix[":,::-2"];
        using var s = np.sinh(view);
        using var c = np.cosh(view);
        Check(s, sinh);
        Check(c, cosh);

        static void Check(NDArray result, float[] expected)
        {
            Assert.AreEqual(NPTypeCode.Single, result.typecode);
            CollectionAssert.AreEqual(new long[] { 17, 513 }, result.shape);
            var values = result.ToArray<float>();
            for (int i = 0; i < values.Length; i++)
            {
                float value = expected[i % expected.Length];
                if (value == 0 || OperatingSystem.IsWindows())
                    Assert.AreEqual(BitConverter.SingleToInt32Bits(value), BitConverter.SingleToInt32Bits(values[i]));
                else
                    Assert.IsTrue(values[i] >= MathF.BitDecrement(value) && values[i] <= MathF.BitIncrement(value));
            }
        }
    }

    [TestMethod]
    public void HyperbolicTanhBothPrecisions()
    {
        // hashlib.sha256(np.tanh(np.resize(np.array(points, dtype), 17*513)).tobytes()).hexdigest()
        double[] data = Enumerable.Range(0, 17 * 513).Select(i => Points[i % Points.Length]).ToArray();
        using var f = np.array(data.Select(x => (float)x).ToArray());
        using var d = np.array(data);
        using var sf = np.tanh(f);
        using var sd = np.tanh(d);
        Assert.AreEqual(NPTypeCode.Single, sf.typecode);
        Assert.AreEqual(NPTypeCode.Double, sd.typecode);
        Assert.AreEqual("0e30af7841beb3fd5a8e7404d7da3adbc20e4aa1f31af8ccd301b14e2bd93607",
            Convert.ToHexString(SHA256.HashData(sf.tobytes())).ToLowerInvariant());
        Assert.AreEqual("6a236c426cf992240f832fd4f1b1fbd89b51d118344724ea06dd8f71c7b7db00",
            Convert.ToHexString(SHA256.HashData(sd.tobytes())).ToLowerInvariant());
    }
}
