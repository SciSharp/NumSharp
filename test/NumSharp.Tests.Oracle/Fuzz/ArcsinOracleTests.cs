using System;
using System.Linq;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Fuzz;

[TestClass]
[TestCategory("FuzzMatrix")]
public class ArcsinOracleTests
{
    // NumPy 2.5.4 on Windows. The Linux ufunc can differ from scalar libm
    // by a final bit. The unit tests separately require exact scalar parity.
    private static void Check(double expected, double actual, int i)
    {
        if (OperatingSystem.IsWindows() || expected == 0)
            Assert.AreEqual(BitConverter.DoubleToInt64Bits(expected), BitConverter.DoubleToInt64Bits(actual));
        else if (!(actual >= Math.BitDecrement(expected) && actual <= Math.BitIncrement(expected)))
            Assert.Fail($"arcsin at {i} expected {expected:R}, got {actual:R}");
    }

    [TestMethod]
    public void ArcsinUnitIntervalAndEndpoints()
    {
        // np.arcsin(np.resize(points, 8193))
        double[] points = { -1, -0.984375, 0.3359375, 0.421875, 0.5390625, 0.765625, -0.0, 0.0,
            0.5, 0.75, 1, Math.BitDecrement(1), -0.5619047235520113, 0.5105209170889673,
            0.6052182000154714, double.Epsilon };
        double[] expected = { -1.5707963267948966, -1.3937886405068656, 0.3426003988559651,
            0.4355123710644338, 0.5693236433207793, 0.8720123418271584, -0.0, 0.0, 0.5235987755982989,
            0.848062078981481, 1.5707963267948966, 1.5707963118937354, -0.5966866141129072,
            0.5357904938094888, 0.6500399389639269, double.Epsilon };
        using var a = np.array(Enumerable.Range(0, 8193).Select(i => points[i % points.Length]).ToArray());
        using var y = np.arcsin(a);
        Assert.AreEqual(NPTypeCode.Double, y.typecode);
        var values = y.ToArray<double>();
        Assert.AreEqual(8193, values.Length);
        for (int i = 0; i < values.Length; ++i)
            Check(expected[i % expected.Length], values[i], i);
    }

    [TestMethod]
    public void ArcsinReversedStepAndOddRow()
    {
        // x = np.resize(points, 19 * 257).reshape(19, 257)
        // parent = np.empty((19,513))
        // parent[:,::-2] = x
        // np.arcsin(parent[:,::-2])
        double[] points = { -1, -0.875, -0.5, -0.375, -0.125, -0.0, 0, 0.125, 0.25, 0.5, 0.625, 0.75, 0.875, 1 };
        double[] expected = { -1.5707963267948966, -1.0654358165107394, -0.5235987755982989,
            -0.3843967744956391, -0.1253278311680654, -0.0, 0, 0.1253278311680654, 0.25268025514207865,
            0.5235987755982989, 0.6751315329370317, 0.848062078981481, 1.0654358165107394, 1.5707963267948966 };
        var data = Enumerable.Repeat(3.0, 19 * 513).ToArray();
        for (int i = 0; i < 19 * 257; i++)
            data[i / 257 * 513 + 512 - 2 * (i % 257)] = points[i % points.Length];
        using var parent = np.array(data);
        using var matrix = parent.reshape(19, 513);
        using var view = matrix[":,::-2"];
        using var y = np.arcsin(view);
        var values = y.ToArray<double>();
        Assert.AreEqual(19 * 257, values.Length);
        for (int i = 0; i < values.Length; ++i)
            Check(expected[i % expected.Length], values[i], i);
    }
}
