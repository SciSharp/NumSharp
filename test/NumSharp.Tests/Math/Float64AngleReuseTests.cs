using System;
using System.Linq;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Math;

[TestClass]
public class Float64AngleReuseTests
{
    [TestMethod]
    public void DiagonalStopsBeforeMixedLanesWithoutLosingQuadrants()
    {
        double[] magnitudes = [double.Epsilon, 1.0, double.MaxValue, double.PositiveInfinity];
        foreach (int stop in new[] { 0, 1, 2, 3, 28, 31, 32, 33, 126, 127, 128, 511 })
        {
            var y = new double[521];
            var x = new double[y.Length];
            for (int i = 0; i < y.Length; i++)
            {
                double a = magnitudes[i / 4 % magnitudes.Length];
                y[i] = (i & 1) == 0 ? a : -a;
                x[i] = (i & 2) == 0 ? a : -a;
            }
            x[stop] = -0.0;
            y[stop] = -0.0;
            y[stop + 1] = BitConverter.UInt64BitsToDouble(0x7ff8000000001234);
            x[stop + 2] = -0.75;
            using var a1 = np.array(y);
            using var a2 = np.array(x);
            using var result = np.arctan2(a1, a2);
            Check(y.Zip(x, System.Math.Atan2).ToArray(), result);
        }
    }

    [TestMethod]
    public void NarrowRunsReachTheLastElementInBothDirections()
    {
        foreach (int width in new[] { 31, 32, 33, 63, 64, 65, 95, 96, 97, 127 })
        {
            const int rows = 19;
            var rng = new System.Random(123);
            var values = Enumerable.Range(0, rows * width * 2).Select(_ => rng.NextDouble() - 0.5).ToArray();
            var expected = Enumerable.Range(0, rows * width).Select(i => System.Math.Atan2(
                values[2 * i + 1], values[2 * (i / width * width + width - 1 - i % width) + 1])).ToArray();
            using var owner = np.array(values);
            using var matrix = owner.reshape(rows, 2 * width);
            using var y = matrix[":, 1::2"];
            using var x = matrix[":, ::-2"];
            using var result = np.arctan2(y, x);
            Check(expected, result);
        }
    }

    [TestMethod]
    public void RepeatedInputsPreserveSignedZerosPayloadsAndLateChanges()
    {
        double[] motif = [0.0, -0.0, 0.5, -0.25, 0.875, -1.0, 1.0, 1.25, double.PositiveInfinity,
            double.NegativeInfinity, BitConverter.UInt64BitsToDouble(0x7ff800000000abcd),
            BitConverter.UInt64BitsToDouble(0xfff8000000004567), 0.3359375, -3.011162777389114];
        foreach (string distribution in new[] { "period", "mixed", "late", "changed-middle" })
        {
            var random = new System.Random(7561);
            var values = Enumerable.Range(0, 16399).Select(i => distribution switch
            {
                "mixed" => motif[random.Next(motif.Length)],
                "late" when i >= 8192 => random.NextDouble(),
                "changed-middle" when i is >= 4096 and < 8192 => random.NextDouble(),
                _ => motif[i % motif.Length]
            }).ToArray();
            using var a = np.array(values);
            a.setflags(write: false);
            foreach (var op in new Func<NDArray, NDArray>[] {
                         x => np.arcsin(x), x => np.arccos(x), x => np.arctan(x), x => np.tan(x),
                         x => np.arcsinh(x), x => np.arccosh(x), x => np.arctanh(x),
                         x => np.sinh(x), x => np.cosh(x) })
            {
                // Short independently computed slices cannot enter either reuse route.
                double[] expected = new double[values.Length];
                for (int i = 0; i < values.Length; i += 97)
                {
                    using var part = np.array(values[i..System.Math.Min(i + 97, values.Length)]);
                    using var actual = op(part);
                    actual.ToArray<double>().CopyTo(expected, i);
                }
                using var answer = op(a);
                Check(expected, answer);
                Assert.IsFalse(a.Shape.IsWriteable);
            }
        }
    }

    [TestMethod]
    public void ReuseProbeWithMiddleMissesKeepsMaskedAndInPlaceOperands()
    {
        var data = Enumerable.Range(0, 16385)
            .Select(i => i is >= 4096 and < 8192 ? i / 8192.0 : (i % 23 - 11) / 16.0).ToArray();
        var selected = Enumerable.Range(0, data.Length).Select(i => i % 17 != 0).ToArray();
        using var original = np.array(data);
        using var masked = np.array(data);
        using var mask = np.array(selected);
        var expected = data.Select(System.Math.Asin).ToArray();
        Assert.AreSame(original, np.arcsin(original, @out: original));
        Check(expected, original);
        Assert.AreSame(masked, np.arcsin(masked, @out: masked, where: mask));
        Check(expected.Select((v, i) => selected[i] ? v : data[i]).ToArray(), masked);
    }

    private static void Check(double[] expected, NDArray actual)
    {
        Assert.AreEqual(NPTypeCode.Double, actual.typecode);
        Assert.IsTrue(actual.flags.owndata && actual.Shape.IsWriteable);
        CollectionAssert.AreEqual(expected.Select(BitConverter.DoubleToInt64Bits).ToArray(),
            actual.ToArray<double>().Select(BitConverter.DoubleToInt64Bits).ToArray());
    }
}
