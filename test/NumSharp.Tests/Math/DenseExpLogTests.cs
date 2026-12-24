using System;
using System.Linq;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using NumSharp.Utilities;

namespace NumSharp.Tests.Math;

[TestClass]
public class DenseExpLogTests
{
    private static double Scalar(string op, double x) => op switch
    {
        "exp2" => System.Math.Pow(2, x),
        "log2" => System.Math.Log2(x),
        "log10" => System.Math.Log10(x),
        "log1p" => NDLog1pExpm1Math.Log1p(x),
        "exp" => System.Math.Exp(x),
        "expm1" => NDLog1pExpm1Math.Expm1(x),
        "log" => System.Math.Log(x),
        _ => throw new ArgumentOutOfRangeException(nameof(op))
    };

    private static NDArray Call(string op, NDArray x, NDArray dst = null, NDArray mask = null)
        => op switch
        {
            "exp2" => np.exp2(x, @out: dst, where: mask),
            "log2" => np.log2(x, @out: dst, where: mask),
            "log10" => np.log10(x, @out: dst, where: mask),
            "log1p" => np.log1p(x, @out: dst, where: mask),
            "exp" => np.exp(x, @out: dst, where: mask),
            "expm1" => np.expm1(x, @out: dst, where: mask),
            "log" => np.log(x, @out: dst, where: mask),
            _ => throw new ArgumentOutOfRangeException(nameof(op))
        };

    private static void Check(double expected, double actual, int index)
    {
        if (BitConverter.DoubleToUInt64Bits(expected) != BitConverter.DoubleToUInt64Bits(actual))
            Assert.Fail($"Element {index} expected {expected:R} ({BitConverter.DoubleToUInt64Bits(expected):X16}), " +
                        $"got {actual:R} ({BitConverter.DoubleToUInt64Bits(actual):X16})");
    }

    [TestMethod]
    [DataRow("exp")]
    [DataRow("expm1")]
    [DataRow("log")]
    [DataRow("log2")]
    [DataRow("log10")]
    [DataRow("log1p")]
    [DataRow("exp2")]
    public void ReductionBoundariesMatchScalarBits(string op)
    {
        double[] boundaries =
        [
            1.0844338103590692, 1.071301031890931, 7.985422273625351, 73.07584016587391,
            1.837949092424451, 7.7455318755216584, 2.5223067042056035, .8171283643772492,
            -1075, -1022, -1021, -736, 736, 1021, 1024, -1, .5, 2, 10, 100,
            double.Epsilon, -double.Epsilon, -0.0, 0.0, 1, 2.2250738585072014e-308,
            1.4901161193847656e-8, -1.4901161193847656e-8, -.3465735912322998, .3465735912322998,
            -.6931471805599453, .4054651081081644, .6875, .9375, 1.0625, .934, 1.066,
            512, -512, 656, -656, -699.066007656446, -698.1291759202255, .4054651081079838,
            709.782712893384, -745.1332191019411, double.MaxValue,
            double.NegativeInfinity, double.PositiveInfinity, BitConverter.UInt64BitsToDouble(0x7ff0000000001234),
            BitConverter.UInt64BitsToDouble(0xfff8000000004321)
        ];
        // Both kinds of reduction grid, including odd exponents below one.
        double[] values = new double[65539];
        for (int i = 0; i < values.Length; i++)
        {
            int k = i / 3;
            double v = op switch
            {
                "log" or "log2" or "log10" => System.Math.ScaleB(1 + (k % 256 + .5) / 256, k % 41 - 20),
                "log1p" => System.Math.ScaleB(1 + (k % 256 + .5) / 256, k % 41 - 20) - 1,
                "exp2" => (k - 10922 + (k % 2 == 0 ? 0 : .5)) / 128,
                _ => (k - 10922 + (k % 2 == 0 ? 0 : .5)) * System.Math.Log(2) / 128
            };
            if (k % 43 == 11) v = boundaries[k / 43 % boundaries.Length];
            values[i] = (i % 3) switch
            {
                0 => v,
                1 => System.Math.BitDecrement(v),
                _ => System.Math.BitIncrement(v)
            };
        }
        using var owner = np.array(new[] { -5000.0 }.Concat(values).ToArray());
        using var input = owner["1:"];
        input.setflags(write: false);
        using var y = Call(op, input);
        Assert.AreEqual(NPTypeCode.Double, y.typecode);
        Assert.IsFalse(input.flags.writeable);
        Assert.IsTrue(y.flags.owndata && y.flags.writeable);
        var result = y.ToArray<double>();
        for (int i = 0; i < result.Length; ++i)
            Check(Scalar(op, values[i]), result[i], i);
    }

    [TestMethod]
    [DataRow("exp")]
    [DataRow("expm1")]
    [DataRow("log")]
    [DataRow("log2")]
    [DataRow("log10")]
    [DataRow("log1p")]
    [DataRow("exp2")]
    public void LaterRowsMayLeaveTheReductionInterval(string op)
    {
        const int rows = 19;
        foreach (int width in new[] { 63, 64, 65, 511, 512, 513, 1025 })
        {
            int stride = 2 * width - 1;
            var rng = new System.Random(73256);
            var data = Enumerable.Range(0, rows * stride).Select(_ => 2 + 7 * rng.NextDouble()).ToArray();
            bool log = op is "log" or "log2" or "log10" or "log1p";
            Array.Fill(data, log ? -1.125 : 1100, stride, stride);
            for (int j = 2 * stride; j < 3 * stride; j++)
                data[j] = log && op != "log1p" ? .94 + .12 * rng.NextDouble() : -.69 + 1.09 * rng.NextDouble();
            data[^1] = -0.0;
            using var a = np.array(data);
            using var matrix = a.reshape(rows, stride);
            foreach (bool reverse in new[] { false, true })
            {
                using var input = matrix[reverse ? ":,::-2" : ":,::2"];
                using var y = Call(op, input);
                var result = y.ToArray<double>();
                Assert.AreEqual(width * rows, result.Length);
                for (int i = 0; i < result.Length; i++)
                {
                    int col = reverse ? width - 1 - i % width : i % width;
                    Check(Scalar(op, data[i / width * stride + 2 * col]), result[i], i);
                }
            }
        }
    }

    [TestMethod]
    [DataRow("exp")]
    [DataRow("expm1")]
    [DataRow("log")]
    [DataRow("log2")]
    [DataRow("log10")]
    [DataRow("log1p")]
    [DataRow("exp2")]
    public void MaskedOutputPreservesAliasedValuesAndStridedGaps(string op)
    {
        const int n = 4097;
        var values = Enumerable.Range(0, n).Select(i => (i * 53 % 512 - 128) / 128d).ToArray();
        var take = Enumerable.Range(0, n).Select(i => i % 3 != 0).ToArray();
        using var mask = np.array(take);
        using var x = np.array((double[])values.Clone());
        using var owner = np.array(Enumerable.Repeat(-9d, n * 2).ToArray());
        using var dst = owner["::-2"];
        Assert.AreSame(dst, Call(op, x, dst, mask));
        Assert.AreSame(x, Call(op, x, x, mask));
        var strided = owner.ToArray<double>();
        var alias = x.ToArray<double>();
        for (int i = 0; i < n; ++i)
        {
            double f = Scalar(op, values[i]);
            Check(-9d, strided[2 * i], i);
            Check(take[i] ? f : -9d, strided[2 * (n - i) - 1], i);
            Check(take[i] ? f : values[i], alias[i], i);
        }
    }
}
