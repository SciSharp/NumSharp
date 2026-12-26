using System;
using System.Linq;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using NumSharp.Backends.Kernels;

namespace NumSharp.Tests.Math;

[TestClass]
public class DoubleAsinTests
{
    private static double Scalar(string name, double a) => name switch
    {
        "arcsin" => System.Math.Asin(a),
        "arccos" => System.Math.Acos(a),
        "sin" => System.Math.Sin(a),
        "cos" => System.Math.Cos(a),
        "arctan" => System.Math.Atan(a),
        "tan" => System.Math.Tan(a),
        _ => throw new ArgumentOutOfRangeException(nameof(name))
    };

    private static NDArray Apply(string name, NDArray x, NDArray dst = null, NDArray mask = null, DType dtype = null)
        => name switch
        {
            "arcsin" => np.arcsin(x, dst, mask, dtype),
            "arccos" => np.arccos(x, dst, mask, dtype),
            "sin" => np.sin(x, dst, mask, dtype),
            "cos" => np.cos(x, dst, mask, dtype),
            "arctan" => np.arctan(x, dst, mask, dtype),
            "tan" => np.tan(x, dst, mask, dtype),
            _ => throw new ArgumentOutOfRangeException(nameof(name))
        };

    private static void SameBits(double expected, double actual, int i)
    {
        if (BitConverter.DoubleToUInt64Bits(expected) != BitConverter.DoubleToUInt64Bits(actual))
            Assert.Fail($"Index {i} expected {expected:R} ({BitConverter.DoubleToUInt64Bits(expected):X16}), " +
                        $"got {actual:R} ({BitConverter.DoubleToUInt64Bits(actual):X16})");
    }

    [TestMethod]
    public unsafe void VectorEntryAndScalarBailoutRespectBufferEnds()
    {
        if (!DoubleAsin.Supported) return;
        var a = new double[546];
        var y = new double[a.Length];
        fixed (double* src = a, dst = y)
        {
            Array.Fill(y, -3.0);
            Array.Fill(a, 0.125);
            Assert.IsFalse(DoubleAsin.TryApply(src + 1, dst + 1, a.Length - 1));
            Assert.IsTrue(y.All(z => z == -3));
            for (int i = 2; i < a.Length; i += 2)
                a[i] = -0.75;
            // The first block enters the vector loop. The next exceptional
            // block has to fall back without disturbing the completed prefix.
            Array.Fill(a, 1.5, 65, 32);
            Assert.IsTrue(DoubleAsin.TryApply(src + 1, dst + 1, a.Length - 1));
            Assert.AreEqual(-3.0, y[0]);
            for (int i = 1; i < a.Length; i++)
                SameBits(System.Math.Asin(a[i]), y[i], i);
        }
    }

    [TestMethod]
    [DataRow("arcsin")]
    [DataRow("arccos")]
    [DataRow("tan")]
    [DataRow("sin")]
    [DataRow("cos")]
    [DataRow("arctan")]
    public void MixedDomainAndOddTailsMatchTheHostFunction(string name)
    {
        double[] points = { -0.0, 0, 1, -1, 2, -2, double.Epsilon, -double.Epsilon,
            double.PositiveInfinity, double.NegativeInfinity, 0.125, -0.25, 0.5, -0.5, 0.75, 0.921875,
            BitConverter.UInt64BitsToDouble(0xfff8000000001234), BitConverter.UInt64BitsToDouble(0x7ff0000000004567),
            1e-30, 1e-8, 0.000244140625, 0.625, 0.68, System.Math.PI / 4, System.Math.PI / 2,
            System.Math.PI / 2 - 0.68, -System.Math.PI, 3 * System.Math.PI / 2, -8, 8, double.MaxValue,
            6.2791226432314335, .7228317585521314, -.3749129233765012, 2.6551887535747087,
            1e-7, .00048828125, 7d / 16, 11d / 16, 19d / 16, 39d / 16, 1e15,
            0.5619047235520113, 0.5105209170889673, -0.6052182000154714, 0.3359375, -0.984375 };
        var rng = new System.Random(82913);
        foreach (int n in new[] { 511, 512, 513, 543, 544, 545, 4095, 4096, 4097, 65537 })
        {
            var values = Enumerable.Range(0, n).Select(_ => (name is "arcsin" or "arccos" ? 1 : 8) * (2 * rng.NextDouble() - 1)).ToArray();
            for (int i = 32; i + 2 < n; i += 11)
            {
                double a = points[(i / 11) % points.Length];
                values[i] = a;
                values[i + 1] = System.Math.BitDecrement(a);
                values[i + 2] = System.Math.BitIncrement(a);
            }
            using var owner = np.array(new double[] { 99 }.Concat(values).ToArray());
            using var x = owner["1:"];
            x.setflags(write: false);
            using var y = Apply(name, x);
            Assert.IsFalse(x.flags.writeable);
            Assert.IsTrue(y.flags.owndata && y.flags.writeable);
            var result = y.ToArray<double>();
            for (int i = 0; i < n; i++)
                SameBits(Scalar(name, values[i]), result[i], i);
        }
    }

    [TestMethod]
    [DataRow("arcsin")]
    [DataRow("arccos")]
    [DataRow("tan")]
    [DataRow("sin")]
    [DataRow("cos")]
    [DataRow("arctan")]
    public void GatherTilesAndSecondRowBailoutMatchLogicalOrder(string name)
    {
        foreach (int width in new[] { 63, 64, 65, 511, 512, 513, 1031 })
        {
            const int rows = 17;
            int stride = width * 2 - 1;
            var values = Enumerable.Range(0, rows * stride).Select(i => (i * 293 % 2048 - 1024) / 1024.0).ToArray();
            Array.Fill(values, -9.0, stride, stride);
            using var owner = np.array(values);
            using var matrix = owner.reshape(rows, stride);
            foreach (bool reverse in new[] { false, true })
            {
                using var x = matrix[reverse ? ":,::-2" : ":,::2"];
                using var y = Apply(name, x);
                var result = y.ToArray<double>();
                Assert.AreEqual(width * rows, result.Length);
                for (int i = 0; i < result.Length; i++)
                {
                    int column = reverse ? width - 1 - i % width : i % width;
                    double a = values[i / width * stride + 2 * column];
                    SameBits(Scalar(name, a), result[i], i);
                }
            }
        }
    }

    [TestMethod]
    [DataRow("arcsin")]
    [DataRow("arccos")]
    [DataRow("tan")]
    [DataRow("sin")]
    [DataRow("cos")]
    [DataRow("arctan")]
    public void MasksPreserveAliasedAndStridedOutput(string name)
    {
        const int n = 8193;
        var values = Enumerable.Range(0, n).Select(i => (i * 53 % 256 - 128) / 128.0).ToArray();
        var take = Enumerable.Range(0, n).Select(i => i % 3 != 0).ToArray();
        using var mask = np.array(take);
        using var x = np.array((double[])values.Clone());
        using var parent = np.array(Enumerable.Repeat(-4.0, n * 2).ToArray());
        using var dst = parent["::-2"];
        Assert.AreSame(dst, Apply(name, x, dst, mask));
        Assert.AreSame(x, Apply(name, x, x, mask));
        var buffer = parent.ToArray<double>();
        var alias = x.ToArray<double>();
        for (int i = 0; i < n; ++i)
        {
            double y = Scalar(name, values[i]);
            SameBits(-4.0, buffer[2 * i], i);
            SameBits(take[i] ? y : -4.0, buffer[2 * (n - i) - 1], i);
            SameBits(take[i] ? y : values[i], alias[i], i);
        }
    }

    [TestMethod]
    [DataRow("sin")]
    [DataRow("cos")]
    [DataRow("arctan")]
    public void ReductionAndGridBoundariesMatchHostBits(string name)
    {
        // Neighbors of every half-bin. Start with a mixed interval to
        // exercise the vector kernels even if a whole tiny run is declined.
        var values = new double[8193];
        for (int i = 0; i < 32; i++) values[i] = (i - 16) * .375;
        for (int i = 32; i < values.Length; i++)
        {
            int j = (i - 32) / 6;
            double x = name == "arctan"
                ? ((j % 256) + .5) / 32
                : ((j % 201) + .5) / 128 + (j / 201 - 3) * (System.Math.PI / 2);
            if (i % 2 == 0) x = -x;
            values[i] = (i % 3) switch
            {
                0 => x,
                1 => System.Math.BitIncrement(x),
                _ => System.Math.BitDecrement(x)
            };
        }
        // Cases that have to bypass a grid or repair a low remainder.
        values[63] = -0.0;
        values[511] = double.MaxValue;
        values[512] = double.NaN;
        values[513] = 6.2791226432314335;
        values[8192] = double.NegativeInfinity;
        using var xArray = np.array(values);
        using var y = Apply(name, xArray);
        var result = y.ToArray<double>();
        Assert.AreEqual(values.Length, result.Length);
        for (int i = 0; i < result.Length; i++)
            SameBits(Scalar(name, values[i]), result[i], i);
    }

    [TestMethod]
    [DataRow("sin")]
    [DataRow("cos")]
    public void DirectIntervalCanEndInTheMiddleOfATile(string name)
    {
        var random = new System.Random(8391);
        foreach (int transition in new[] { 13, 511, 512, 513, 8193 })
        {
            var input = Enumerable.Range(0, 8193)
                .Select(i => (i < transition ? .625 : 7.9) * (2 * random.NextDouble() - 1)).ToArray();
            input[9] = -0.0;
            input[10] = double.Epsilon;
            input[11] = .00048828125;
            if (transition < input.Length) input[transition] = -System.Math.PI;
            using var owner = np.array(new[] { 20.0 }.Concat(input).ToArray());
            using var x = owner["1:"];
            using var output = Apply(name, x);
            var result = output.ToArray<double>();
            for (int i = 0; i < input.Length; ++i)
                SameBits(Scalar(name, input[i]), result[i], i);
        }
    }

    [TestMethod]
    public void OddAddressDecimalViewRetainsTheDecimalExtension()
    {
        // Decimal has no native NumPy dtype. Compare its encoding against
        // an independent aligned owner and the rounded float64 reference.
        var samples = Enumerable.Range(0, 1031).Select(i => (i % 63 - 31) / 32m).ToArray();
        using var owner = np.array(samples);
        using var odd = np.frombuffer(new byte[] { 0 }.Concat(owner.tobytes()).ToArray(),
            NPTypeCode.Decimal, offset: 1);
        using var reference = np.arcsin(owner);
        using var result = np.arcsin(odd);
        Assert.IsFalse(odd.flags.aligned);
        Assert.AreEqual(NPTypeCode.Decimal, result.typecode);
        CollectionAssert.AreEqual(reference.tobytes(), result.tobytes());
        var values = result.ToArray<decimal>();
        for (int i = 0; i < samples.Length; ++i)
            Assert.AreEqual(System.Math.Asin((double)samples[i]), (double)values[i], 1e-14);
    }

    [TestMethod]
    [DataRow("arcsin")]
    [DataRow("arccos")]
    [DataRow("tan")]
    [DataRow("sin")]
    [DataRow("cos")]
    [DataRow("arctan")]
    public void ResultDtypesFollowTheSelectedLoop(string name)
    {
        // getattr(np, name)(np.resize(np.array([0,1], dtype=t), 4097)).dtype
        using var data = np.array(Enumerable.Range(0, 4097).Select(i => i % 2).ToArray());
        foreach (var code in new[] { NPTypeCode.Boolean, NPTypeCode.SByte, NPTypeCode.Byte, NPTypeCode.Int16,
            NPTypeCode.UInt16, NPTypeCode.Char, NPTypeCode.Int32, NPTypeCode.UInt32, NPTypeCode.Int64,
            NPTypeCode.UInt64, NPTypeCode.Half, NPTypeCode.Single, NPTypeCode.Double, NPTypeCode.Complex, NPTypeCode.Decimal })
        {
            using var x = data.astype(code);
            using var y = Apply(name, x);
            var expected = code switch
            {
                NPTypeCode.Boolean or NPTypeCode.SByte or NPTypeCode.Byte or NPTypeCode.Half => NPTypeCode.Half,
                NPTypeCode.Int16 or NPTypeCode.UInt16 or NPTypeCode.Char or NPTypeCode.Single => NPTypeCode.Single,
                NPTypeCode.Complex or NPTypeCode.Decimal => code,
                _ => NPTypeCode.Double
            };
            Assert.AreEqual(expected, y.typecode, code.ToString());
            Assert.AreEqual(4097L, y.size);
        }
        using var bytes = data.astype(NPTypeCode.Byte);
        using var promoted = Apply(name, bytes, dtype: NPTypeCode.Double);
        Assert.AreEqual(NPTypeCode.Double, promoted.typecode);
        SameBits(Scalar(name, 1), promoted.ToArray<double>()[1], 1);
    }
}
