using System;
using System.Linq;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using NumSharp.Backends.Kernels;

namespace NumSharp.Tests.Math;

[TestClass]
public class DenseHyperbolicTests
{
    private static void Check(double[] data)
    {
        using var parent = np.array(new[] { 3.0 }.Concat(data).ToArray());
        using var x = parent["1:"];
        x.setflags(write: false);
        using var s = np.sinh(x);
        using var c = np.cosh(x);
        Assert.IsTrue(s.flags.owndata && c.flags.owndata);
        Assert.IsFalse(x.flags.writeable);
        Bits(s, data, System.Math.Sinh);
        Bits(c, data, System.Math.Cosh);
    }

    private static void Bits(NDArray result, double[] input, Func<double, double> scalar)
    {
        Assert.AreEqual(NPTypeCode.Double, result.typecode);
        var values = result.ToArray<double>();
        Assert.AreEqual(input.Length, values.Length);
        for (int i = 0; i < values.Length; ++i)
        {
            long expected = BitConverter.DoubleToInt64Bits(scalar(input[i]));
            long actual = BitConverter.DoubleToInt64Bits(values[i]);
            if (expected != actual)
                Assert.Fail($"{scalar.Method.Name}({input[i]:R}) at {i} expected {expected:X16}, got {actual:X16}");
        }
    }

    [TestMethod]
    public void DenseValuesAndScalarTailsMatchHostBits()
    {
        var rng = new System.Random(11471);
        foreach (int n in new[] { 511, 512, 4095, 4096, 4097, 65539 })
            Check(Enumerable.Range(0, n).Select(_ => 2 * rng.NextDouble() - 1).ToArray());
    }

    [TestMethod]
    public void ReductionBoundariesAndFallbackKeepTheCompletedPrefix()
    {
        // The argument reduction uses the high word. Include both neighbors of
        // the cut, the scaled reconstruction change and the tiny-input boundary.
        long[] bits =
        {
            0x3e30000000000000L, 0x3fd62e4200000000L, 0x3fd62e4300000000L,
            BitConverter.DoubleToInt64Bits(System.Math.Log(2) - 0.25), 0x3feffffffffff000L
        };
        var data = new double[8195];
        for (int i = 0; i < data.Length; i++)
            data[i] = BitConverter.Int64BitsToDouble(bits[i % bits.Length] + i / 5 - 820) * (i % 2 == 0 ? 1 : -1);
        Check(data);
        double[] cases = { 0, -0.0, double.Epsilon, -double.Epsilon, 1, -1, 720, -720,
            double.PositiveInfinity, double.NegativeInfinity, BitConverter.UInt64BitsToDouble(0xfff8000000004567) };
        Array.Copy(cases, 0, data, 8011, cases.Length);
        Check(data);
        Array.Copy(cases, data, cases.Length);
        Check(data);
    }

    [TestMethod]
    public void EveryExponentialTableBinAndItsNeighborsMatchScalar()
    {
        // Exercise both sides of the nearest-index transition and the carry
        // into the next exponent. Include mixed groups and an odd tail.
        var data = new double[16387];
        for (int i = 0; i < data.Length; i++)
        {
            int index = i % 242;
            double center = (128 + index) * (System.Math.Log(2) / 256);
            long bits = BitConverter.DoubleToInt64Bits(center);
            double value = BitConverter.Int64BitsToDouble(bits + i / 242 - 34);
            data[i] = i % 7 == 0 ? -0.125 : i % 2 == 0 ? value : -value;
        }
        Check(data);
    }

    [TestMethod]
    public void MaskedOutputPreservesAliasedAndStridedDestinations()
    {
        // np.sinh / np.cosh(a, out=base[1::2], where=mask) leaves the
        // even lanes and the false positions in the selected view untouched.
        const int n = 8193;
        var a = Enumerable.Range(0, n).Select(i => (i % 16 - 8) / 8.0).ToArray();
        var where = Enumerable.Range(0, n).Select(i => i % 3 != 0).ToArray();
        using var mask = np.array(where);
        foreach (bool cosh in new[] { false, true })
        {
            using var x = np.array((double[])a.Clone());
            using var parent = np.array(Enumerable.Repeat(-3.0, 2 * n).ToArray());
            using var dst = parent["1::2"];
            Assert.AreSame(dst, cosh ? np.cosh(x, dst, mask) : np.sinh(x, dst, mask));
            Assert.AreSame(x, cosh ? np.cosh(x, x, mask) : np.sinh(x, x, mask));
            var buffer = parent.ToArray<double>();
            var alias = x.ToArray<double>();
            for (int i = 0; i < n; i++)
            {
                double y = cosh ? System.Math.Cosh(a[i]) : System.Math.Sinh(a[i]);
                Assert.AreEqual(-3.0, buffer[2 * i]);
                Assert.AreEqual(where[i] ? y : -3.0, buffer[2 * i + 1]);
                Assert.AreEqual(where[i] ? y : a[i], alias[i]);
            }
        }
    }

    [TestMethod]
    public unsafe void PrefixNeverOverwritesTheFirstRejectedVector()
    {
        if (!DoubleHyperbolic.Supported) return;
        double[] values = { -0.0, 0.125, 0.25, -0.75, 0.1, 0.2, 1, -0.9, 0.8 };
        var buffer = new double[values.Length];
        fixed (double* src = values, dst = buffer)
        {
            foreach (bool cosh in new[] { false, true })
            {
                Array.Fill(buffer, -3);
                Assert.AreEqual(4L, DoubleHyperbolic.Prefix(src, dst, values.Length, cosh));
                for (int i = 0; i < values.Length; ++i)
                {
                    double expected = i >= 4 ? -3 : cosh ? System.Math.Cosh(values[i]) : System.Math.Sinh(values[i]);
                    Assert.AreEqual(BitConverter.DoubleToInt64Bits(expected), BitConverter.DoubleToInt64Bits(buffer[i]));
                }
            }
        }
    }
}
