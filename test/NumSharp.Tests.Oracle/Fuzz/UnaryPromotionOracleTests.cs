using System;
using System.Linq;
using System.Numerics;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Fuzz;

[TestClass]
[TestCategory("FuzzMatrix")]
public class UnaryPromotionOracleTests
{
    // NumPy 2.5.4 on Windows x64 and Linux x64. Each array is resized
    // to cross the dense threshold, with the last element in a scalar tail.
    [TestMethod]
    public void Log10UInt16AtLookupBoundaries()
    {
        ushort[] points = [1, 2, 3, 127, 128, 255, 511, 512, 1023, 1024, 1025, 1999, 2047, 2048, 32767, 65535];
        float[] reference = [0f, 0.30103001f, 0.47712126f, 2.1038036f, 2.10721f, 2.4065402f, 2.708421f,
            2.70927f, 3.0098755f, 3.0103f, 3.0107238f, 3.3008127f, 3.311118f, 3.3113298f, 4.5154366f, 4.8164735f];
        using var a = np.array(Enumerable.Range(0, 8193).Select(i => points[i % points.Length]).ToArray());
        using var y = np.log10(a);
        CheckSingles(reference, y, 1);
    }

    [TestMethod]
    public void CbrtUInt64IncludesTheLastKeyAndOutliers()
    {
        ulong[] points = [0, 1, 2, 7, 8, 27, 127, 128, 511, 512, 1023, 1024, 1999, 2047, 2048, ulong.MaxValue];
        double[] reference = [0, 1, 1.259921049894873, 1.9129311827723892, 2, 3, 5.026525695313479,
            5.039684199579492, 7.994788272140556, 8, 10.076086286130078, 10.079368399158984,
            12.597110280456922, 12.697141150787088, 12.699208415745595, 2642245.9496291326];
        using var a = np.array(Enumerable.Range(0, 8193).Select(i => points[i % points.Length]).ToArray());
        using var y = np.cbrt(a);
        Assert.AreEqual(NPTypeCode.Double, y.typecode);
        var actual = y.ToArray<double>();
        Assert.AreEqual(8193, actual.Length);
        for (int i = 0; i < actual.Length; ++i)
        {
            long want = BitConverter.DoubleToInt64Bits(reference[i % reference.Length]);
            long got = BitConverter.DoubleToInt64Bits(actual[i]);
            Assert.IsTrue(want == 0 ? got == 0 : got >= want - 3 && got <= want + 3, $"Lane {i}");
        }
    }

    [TestMethod]
    public void Expm1SingleMixedRoundingIntervals()
    {
        float[] points = [-1, -0.5f, -0.125f, -0f, 0, 0.03125f, 0.125f, 0.375f, 0.5f, 1, 2, 9.5f, 10, 16, 32.564632f, 85];
        float[] reference = [-0.63212055f, -0.39346933f, -0.1175031f, -0f, 0, 0.031743407f, 0.13314845f,
            0.4549914f, 0.6487212f, 1.7182817f, 6.389056f, 13358.727f, 22025.465f, 8886110f,
            138880141492224f, 8.223013026843582e36f];
        using var a = np.array(Enumerable.Range(0, 8193).Select(i => points[i % points.Length]).ToArray());
        using var y = np.expm1(a);
        CheckSingles(reference, y, 3);
    }

    private static void CheckSingles(float[] reference, NDArray result, int ulps)
    {
        Assert.AreEqual(NPTypeCode.Single, result.typecode);
        var actual = result.ToArray<float>();
        Assert.AreEqual(8193, actual.Length);
        for (int i = 0; i < actual.Length; ++i)
        {
            float x = reference[i % reference.Length];
            long want = BitConverter.SingleToInt32Bits(x), got = BitConverter.SingleToInt32Bits(actual[i]);
            Assert.IsTrue(x == 0 ? got == want : got >= want - ulps && got <= want + ulps, $"Lane {i}");
        }
    }

    [TestMethod]
    public void Expm1ComplexMiddleExponents()
    {
        // np.expm1(np.array([1.5, 2, 3, 5, 8, 12, 13.5, 14.5]) + .5j)
        double[] x = [1.5, 2, 3, 5, 8, 12, 13.5, 14.5];
        double[] expected = [2.9330521759433617, 5.484506781251244, 16.62671694999471, 129.24480038348267,
            2615.0367471556488, 142829.76681342273, 640122.0865357213, 1740033.9541071684];
        using var a = np.array(x.Select(v => new Complex(v, 0.5)).ToArray());
        using var y = np.expm1(a);
        var result = y.ToArray<Complex>();
        for (int i = 0; i < x.Length; i++)
        {
            long want = BitConverter.DoubleToInt64Bits(expected[i]);
            long got = BitConverter.DoubleToInt64Bits(result[i].Real);
            Assert.IsTrue(got >= want - 3 && got <= want + 3, $"Lane {i} returned {result[i]}");
        }
    }

    [TestMethod]
    public void Expm1ComplexCancellation()
    {
        if (!OperatingSystem.IsWindows() && !OperatingSystem.IsLinux() ||
            System.Runtime.InteropServices.RuntimeInformation.ProcessArchitecture != System.Runtime.InteropServices.Architecture.X64)
            Assert.Inconclusive("Reference bytes recorded on Windows x64 and Linux x64.");
        // np.expm1([.03125-.25j, .03125+.25j, .1875+.59375j])
        using var a = np.array(new[] { new Complex(.03125, -.25), new Complex(.03125, .25), new Complex(.1875, .59375) });
        using var y = np.expm1(a);
        var result = y.ToArray<Complex>();
        Assert.AreEqual(new Complex(-0.0003309964560518075, -0.25525740395003066), result[0]);
        Assert.AreEqual(Complex.Conjugate(result[0]), result[1]);
        double real = OperatingSystem.IsWindows() ? -0.00021788205880035605 : -0.0002178820588003838;
        Assert.AreEqual(new Complex(real, 0.6748534146488484), result[2]);
    }
}
