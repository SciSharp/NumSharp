using System;
using System.Linq;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Math;

[TestClass]
public class DoubleInverseTests
{
    private static void Check(NDArray result, double[] values, Func<double, double> scalar)
    {
        using (result)
        {
            Assert.AreEqual(NPTypeCode.Double, result.typecode);
            var actual = result.ToArray<double>();
            Assert.AreEqual(values.Length, actual.Length);
            for (int i = 0; i < values.Length; i++)
            {
                double expected = scalar(values[i]);
                if (BitConverter.DoubleToInt64Bits(expected) != BitConverter.DoubleToInt64Bits(actual[i]))
                    Assert.Fail($"Lane {i} at {values[i]:R} expected {expected:R}, got {actual[i]:R}");
            }
        }
    }

    [TestMethod]
    public void DenseAndStridedInverseFunctionsPreserveScalarBits()
    {
        double[] cuts = [0d, -0d, -1d, 1d, 2d, 2.000001907259054, 2.000001907348633, 0.4142136573791504,
            0.5, 0.03125, 3.725290298461914e-9, 1.9073486328125e-6, 268435456d, double.Epsilon,
            -double.Epsilon, double.MinValue, double.MaxValue, double.NegativeInfinity, double.PositiveInfinity,
            BitConverter.UInt64BitsToDouble(0xfff8000123456789), BitConverter.UInt64BitsToDouble(0x7ff0000000000012)];
        var rng = new System.Random(531028);
        foreach (int n in new[] { 511, 512, 513, 519, 1024, 4095, 4097, 65539 })
        {
            double[] unit = Enumerable.Range(0, n).Select(_ => 2 * rng.NextDouble() - 1).ToArray();
            double[] wide = unit.Select(x => 5 + 4 * x).ToArray();
            for (int i = 65; i < n; i += 4)
            {
                double a = cuts[i / 4 % cuts.Length];
                unit[i] = wide[i] = i % 3 == 0 ? System.Math.BitIncrement(a) : i % 3 == 1 ? System.Math.BitDecrement(a) : a;
            }
            foreach (int stride in new[] { 1, 2 })
            {
                double[] x = new double[n * stride + 1], y = new double[x.Length];
                for (int j = 0; j < n; j++) { x[(j + 1) * stride] = unit[j]; y[(j + 1) * stride] = wide[j]; }
                using var left = np.array((double[])x.Clone());
                using var right = np.array((double[])y.Clone());
                using var u = left[$"{stride}::{stride}"];
                using var w = right[$"{stride}::{stride}"];
                u.setflags(write: false);
                Check(np.arccos(u), unit, System.Math.Acos);
                Check(np.arctan(w), wide, System.Math.Atan);
                Check(np.arcsinh(u), unit, System.Math.Asinh);
                Check(np.arcsinh(w), wide, System.Math.Asinh);
                Check(np.arccosh(w), wide, System.Math.Acosh);
                Check(np.arctanh(u), unit, System.Math.Atanh);
                using var reverse = w["::-1"];
                Check(np.arccosh(reverse), Enumerable.Reverse(wide).ToArray(), System.Math.Acosh);
                CollectionAssert.AreEqual(x, left.ToArray<double>());
                CollectionAssert.AreEqual(y, right.ToArray<double>());
            }
        }
    }
}
