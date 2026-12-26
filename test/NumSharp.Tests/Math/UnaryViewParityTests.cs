using System;
using System.Linq;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Math;

[TestClass]
public class UnaryViewParityTests
{
    [TestMethod]
    public void DoubleExp2PreservesScalarPowBitsInEveryLaneAndTail()
    {
        double[] edges = { -1075, -1074, -1022, -1021, -527.1130540441317, -0.17609885445446216,
            -0.0, +0.0, 8.98764655753566, 1021, 1023, 1024, double.PositiveInfinity, double.NegativeInfinity,
            BitConverter.Int64BitsToDouble(0x7ff8000000001234), double.NaN };
        var rng = new System.Random(432);
        foreach (int n in new[] { 511, 512, 513, 543, 4095, 4096, 4097, 65537 })
        {
            var samples = new double[n];
            for (int i = 0; i < n; i++)
            {
                double x = edges[i / 37 % edges.Length];
                samples[i] = (i % 37) switch
                {
                    0 => x, 1 => System.Math.BitDecrement(x), 2 => System.Math.BitIncrement(x),
                    3 => (i % 513 - 256) / 256.0,
                    _ => 2042 * rng.NextDouble() - 1021
                };
            }
            using var owner = np.array(samples);
            using var padded = np.array(samples.SelectMany(x => new[] { -99.0, x }).ToArray());
            using var view = padded["1::2"];
            using var reverse = view["::-1"];
            using var a = np.exp2(owner);
            using var b = np.exp2(view);
            using var c = np.exp2(reverse);
            var expected = samples.Select(x => BitConverter.DoubleToInt64Bits(System.Math.Pow(2.0, x))).ToArray();
            CollectionAssert.AreEqual(expected, a.ToArray<double>().Select(BitConverter.DoubleToInt64Bits).ToArray());
            CollectionAssert.AreEqual(a.tobytes(), b.tobytes());
            CollectionAssert.AreEqual(Enumerable.Reverse(expected).ToArray(), c.ToArray<double>().Select(BitConverter.DoubleToInt64Bits).ToArray());
        }
    }

    [TestMethod]
    public void MaskedInPlaceExp2KeepsTheUnselectedValues()
    {
        var values = Enumerable.Range(0, 1025).Select(i => (double)(i % 31 - 15)).ToArray();
        using var a = np.array(values);
        using var mask = np.array(values.Select(x => x >= 0).ToArray());
        using var result = np.exp2(a, @out: a, where: mask);
        CollectionAssert.AreEqual(values.Select(x => x < 0 ? x : System.Math.Pow(2, x)).ToArray(), result.ToArray<double>());
    }

    [TestMethod]
    public void PromotingTablesHonorBothStridesAndInternalMisses()
    {
        foreach (int miss in new[] { -1, 0, 3, 2061, 4096 })
        {
            var input = Enumerable.Range(0, 4097).Select(i => i == miss ? ulong.MaxValue : (ulong)(i % 8)).ToArray();
            using var parent = np.array(input.SelectMany(x => new[] { 123UL, x }).ToArray());
            using var y = parent["1::2"];
            using var x = y["::-1"];
            using var angle = np.arctan2(y, x);
            using var roots = np.cbrt(y);
            using var dense = np.array(input);
            using var denseRoots = np.cbrt(dense);
            CollectionAssert.AreEqual(denseRoots.tobytes(), roots.tobytes());
            CollectionAssert.AreEqual(input.Select((z, i) => System.Math.Atan2(z, input[4096 - i])).ToArray(),
                angle.ToArray<double>());
            CollectionAssert.AreEqual(input.Select(z => System.Math.Cbrt(z)).ToArray(), roots.ToArray<double>());
        }
    }

    [TestMethod]
    public void HalfViewsReadEveryEncodingIncludingBothEndsOfTheTable()
    {
        var bits = Enumerable.Range(0, 65536).Select(i => BitConverter.UInt16BitsToHalf((ushort)i)).ToArray();
        using var owner = np.array(bits.SelectMany(x => new[] { x, x, x, x }).ToArray());
        using var backwards = owner["::-1"];
        using var dense = backwards.copy();
        using var expected = np.sin(dense);
        using var actual = np.sin(backwards);
        CollectionAssert.AreEqual(expected.tobytes(), actual.tobytes());
    }
}
