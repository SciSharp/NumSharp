using System;
using System.Linq;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Fuzz;

[TestClass]
[TestCategory("FuzzMatrix")]
public class SingleAnglesOracleTests
{
    // NumPy 2.4.2 and 2.5.4 win-amd64, with arr = np.resize(points, 2051).
    // Windows has identical reference bits. libm roundings on Linux
    // can differ at the last bit. The unit tests also compare the raw
    // scalar result on each host, including all exceptional encodings.
    private static void Check(NDArray result, float[] reference)
    {
        Assert.AreEqual(NPTypeCode.Single, result.typecode);
        var actual = result.ToArray<float>();
        Assert.AreEqual(2051, actual.Length);
        for (int i = 0; i < actual.Length; i++)
        {
            var expected = reference[i % reference.Length];
            if (OperatingSystem.IsWindows() || expected == 0)
                Assert.AreEqual(BitConverter.SingleToInt32Bits(expected), BitConverter.SingleToInt32Bits(actual[i]));
            else if (!(actual[i] >= MathF.BitDecrement(expected) && actual[i] <= MathF.BitIncrement(expected)))
                Assert.Fail($"Lane {i} expected {expected:R}, got {actual[i]:R}");
        }
    }

    private static NDArray Input(float[] points)
        => np.array(Enumerable.Range(0, 2051).Select(i => points[i % points.Length]).ToArray());

    [TestMethod]
    public void SingleAnglesAcrossQuadrantsAndCutovers()
    {
        using var angles = Input([-8, 8, -5.5501614f, 6.2831855f, MathF.PI / 2, -MathF.PI / 2,
            1.57079625f, 2.4142137f, 2.9317765f, 0.000244140625f, 1, -1]);
        using var unit = Input([-0f, 0f, 0.34155107f, -0.41421357f, 0.41524503f, 0.46152827f,
            -0.49999997f, 0.5f, 0.73431623f, 0.76807785f, -0.99609375f, 0.99999994f]);
        using (var result = np.sin(angles))
            Check(result, [-0.98935825f, 0.98935825f, 0.66911995f, 1.7484555e-07f, 1.0f, -1.0f,
                1.0f, 0.66491425f, 0.20828006f, 0.00024414062f, 0.841471f, -0.841471f]);
        using (var result = np.cos(angles))
            Check(result, [-0.14550003f, -0.14550003f, 0.74315447f, 1.0f, -4.371139e-08f, -4.371139e-08f,
                7.54979e-08f, -0.7469197f, -0.97806925f, 1.0f, 0.5403023f, 0.5403023f]);
        using (var result = np.tan(angles))
            Check(result, [6.799711f, -6.799711f, 0.9003781f, 1.7484555e-07f, -2.2877332e+07f, 2.2877332e+07f,
                1.3245402e+07f, -0.8902085f, -0.21295023f, 0.00024414062f, 1.5574077f, -1.5574077f]);
        using (var result = np.arctan(angles))
            Check(result, [-1.4464413f, 1.4464413f, -1.3925339f, 1.4129652f, 1.0038848f, -1.0038848f,
                1.0038848f, 1.1780972f, 1.242081f, 0.00024414062f, 0.7853982f, -0.7853982f]);
        using (var result = np.arcsin(unit))
            Check(result, [-0.0f, 0.0f, 0.3485667f, -0.4270786f, 0.42821214f, 0.47971714f,
                -0.52359873f, 0.5235988f, 0.8246588f, 0.87583405f, -1.4823792f, 1.570451f]);
        using (var result = np.arccos(unit))
            Check(result, [1.5707964f, 1.5707964f, 1.2222296f, 1.997875f, 1.1425842f, 1.0910792f,
                2.0943952f, 1.0471976f, 0.7461375f, 0.69496226f, 3.0531754f, 0.00034526698f]);
        using (var result = np.arctan2(angles, unit))
            Check(result, [-1.5707964f, 1.5707964f, -1.5093349f, 1.6366252f, 1.312355f, -1.2850207f,
                1.8789654f, 1.3665768f, 1.3253772f, 0.0003178592f, 2.3542376f, -0.7853982f]);
    }

    [TestMethod]
    public void SingleHyperbolicInversesAndTheirDomainBoundaries()
    {
        float[] points = [-8, 8, -5.5501614f, 6.2831855f, MathF.PI / 2, -MathF.PI / 2,
            1.57079625f, 2.4142137f, 2.9317765f, 0.000244140625f, 1, -1];
        using var angles = Input(points);
        using var positive = Input(points.Select(a => 1f + MathF.Abs(a)).ToArray());
        using var unit = Input([-0f, 0f, 0.34155107f, -0.41421357f, 0.41524503f, 0.46152827f,
            -0.49999997f, 0.5f, 0.73431623f, 0.76807785f, -0.99609375f, 0.99999994f]);
        using (var result = np.arcsinh(angles))
            Check(result, [-2.7764723f, 2.7764723f, -2.4149928f, 2.5372975f, 1.2334032f, -1.2334032f,
                1.2334031f, 1.614891f, 1.7966486f, 0.00024414062f, 0.8813736f, -0.8813736f]);
        using (var result = np.arccosh(positive))
            Check(result, [2.887271f, 2.887271f, 2.5667584f, 2.6739688f, 1.5971888f, 1.5971888f,
                1.5971888f, 1.898923f, 2.0456595f, 0.022096638f, 1.316958f, 1.316958f]);
        using (var result = np.arctanh(unit))
            Check(result, [-0.0f, 0.0f, 0.3558474f, -0.4406868f, 0.44193256f, 0.49925148f,
                -0.54930615f, 0.54930615f, 0.9380309f, 1.0156232f, -3.1181848f, 8.66434f]);
    }
}
