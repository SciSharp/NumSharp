using System;
using System.Linq;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using NumSharp.Utilities;
using Pool = NumSharp.Backends.Unmanaged.Pooling.SizeBucketedBufferPool;

namespace NumSharp.Tests.Math;

[TestClass]
public class ExponentialVectorTests
{
    private static NDArray Apply(int op, NDArray x, NDArray dst = null, NDArray where = null) => op switch
    {
        0 => np.exp(x, dst, where),
        1 => np.exp2(x, dst, where),
        _ => np.expm1(x, dst, where)
    };

    private static double Scalar(int op, double x) => op switch
    {
        0 => System.Math.Exp(x), 1 => System.Math.Pow(2, x), _ => NDLog1pExpm1Math.Expm1(x)
    };

    private static float Scalar(int op, float x) => op switch
    {
        0 => NDFloatMath.Exp(x), 1 => NDFloatMath.Exp2(x), _ => NDLog1pExpm1Math.Expm1F(x)
    };

    [TestMethod]
    public void PowersAtReductionMidpointsAndSpecialValues()
    {
        // Points on both sides of the half-step catch a rounded product
        // substituted for the fused reduction, especially in pow(2, x).
        double[] edges = [-1075, -1074, -1024, -745.1332191019411, -736, -512,
            -0.6931471805599453, -0.3465735912322998, -0.0, 0.0, double.Epsilon,
            0.3465735912322998, 0.4054651081081644, 512, 709.782712893384, 736, 1024,
            double.NegativeInfinity, double.PositiveInfinity, BitConverter.UInt64BitsToDouble(0xfff8000000001234),
            BitConverter.UInt64BitsToDouble(0x7ff0000000001234)];
        const int n = 65539;
        double[] data = new double[n + 1];
        for (int i = 0; i < n; i++)
        {
            double u = ((i * 293L % 127997) - 63998.5) / 128;
            if ((i & 1) != 0) u *= System.Math.Log(2);
            data[i + 1] = BitConverter.Int64BitsToDouble(BitConverter.DoubleToInt64Bits(u) + i % 7 - 3);
        }
        for (int j = 0; j < edges.Length; j++) data[81 + 157 * j] = edges[j];
        data[^1] = -0.0;
        using var owner = np.array(data);
        using var input = owner["1:"];
        input.setflags(write: false);
        for (int op = 0; op < 3; op++)
        {
            using var y = Apply(op, input);
            Assert.AreEqual(NPTypeCode.Double, y.typecode);
            var actual = y.ToArray<double>();
            for (int i = 0; i < n; i++)
                if (BitConverter.DoubleToInt64Bits(Scalar(op, data[i + 1])) != BitConverter.DoubleToInt64Bits(actual[i]))
                    Assert.Fail($"Operation {op}, double input {data[i + 1]:R} at {i}");
        }
    }

    [TestMethod]
    public void SingleStridedTailAndBandBoundaries()
    {
        float[] points = [-150, -149, -103.972084f, -86, -16, -0.6931472f, -0.3465736f, -0f, 0f,
            float.Epsilon, 0.3465736f, 0.4054651f, 16, 86, 88.72284f, 128, float.NegativeInfinity,
            float.PositiveInfinity, BitConverter.UInt32BitsToSingle(0xffc01234),
            BitConverter.UInt32BitsToSingle(0x7f801234)];
        foreach (int n in new[] { 511, 512, 513, 4095, 4096, 4097 })
        {
            float[] data = new float[2 * n - 1];
            for (int i = 0; i < n; i++) data[2 * i] = ((i * 71) % 2001 - 1000) / 100.0f;
            for (int j = 0; j < points.Length; j++)
            {
                data[2 * (8 * j + 1)] = MathF.BitDecrement(points[j]);
                data[2 * (8 * j + 2)] = points[j];
                data[2 * (8 * j + 3)] = MathF.BitIncrement(points[j]);
            }
            data[^1] = -0f;
            using var owner = np.array(data);
            foreach (bool reverse in new[] { false, true })
            {
                using var input = owner[reverse ? "::-2" : "::2"];
                for (int op = 0; op < 3; op++)
                {
                    using var y = Apply(op, input);
                    Assert.AreEqual(NPTypeCode.Single, y.typecode);
                    var actual = y.ToArray<float>();
                    for (int i = 0; i < n; i++)
                    {
                        float x = data[2 * (reverse ? n - 1 - i : i)];
                        if (BitConverter.SingleToInt32Bits(Scalar(op, x)) != BitConverter.SingleToInt32Bits(actual[i]))
                            Assert.Fail($"Operation {op}, single input {x:R} at {i}");
                    }
                }
            }
        }
    }

    [TestMethod]
    public void TinyAndCentralExpm1KeepSignAndRounding()
    {
        double[] band = [-0.0, 0.0, double.Epsilon, -double.Epsilon, -float.Epsilon, float.Epsilon,
            -0.25, 0.25, -1e-22, 1e-19, -0.34657, 0.34657];
        double[] values = Enumerable.Range(0, 8193).Select(i => band[i % band.Length]).ToArray();
        using var doubles = np.array(values);
        using var singles = np.array(values.Select(x => (float)x).ToArray());
        using var yd = np.expm1(doubles);
        using var ys = np.expm1(singles);
        var d = yd.ToArray<double>();
        var f = ys.ToArray<float>();
        for (int i = 0; i < values.Length; i++)
        {
            Assert.AreEqual(BitConverter.DoubleToInt64Bits(Scalar(2, values[i])), BitConverter.DoubleToInt64Bits(d[i]));
            Assert.AreEqual(BitConverter.SingleToInt32Bits(Scalar(2, (float)values[i])), BitConverter.SingleToInt32Bits(f[i]));
        }
    }

    [TestMethod]
    public void IntegerSaturationIncludesEveryRepresentablePowerOfTwo()
    {
        Check<short>([short.MinValue, -151, -150, -149, -128, -127, 0, 1, 88, 89, 127, 128, short.MaxValue]);
        Check<ushort>([0, 1, 88, 89, 127, 128, 255, 256, ushort.MaxValue]);
        Check<int>([int.MinValue, -1089, -1075, -1074, -1025, -1024, -745, -744, 0, 1, 709, 710, 1023, 1024, int.MaxValue]);
        Check<uint>([0, 1, 709, 710, 1023, 1024, uint.MaxValue]);
        Check<long>([long.MinValue, -1075, -1074, -1025, -1024, -745, -744, 0, 1, 709, 710, 1023, 1024, long.MaxValue]);
        Check<ulong>([0, 1, 709, 710, 1023, 1024, 1UL << 63, ulong.MaxValue]);

        static void Check<T>(T[] points) where T : unmanaged
        {
            var data = Enumerable.Range(0, 8193).Select(i => points[i % points.Length]).ToArray();
            using var input = np.array(data);
            using var view = input["::-2"];
            for (int op = 0; op < 3; op++)
                foreach (NDArray x in new[] { input, view })
                {
                    using var y = Apply(op, x);
                    bool small = typeof(T) == typeof(short) || typeof(T) == typeof(ushort);
                    Assert.AreEqual(small ? NPTypeCode.Single : NPTypeCode.Double, y.typecode);
                    for (int i = 0; i < y.size; i++)
                    {
                        double v = Convert.ToDouble(data[ReferenceEquals(x, input) ? i : data.Length - 1 - 2 * i]);
                        if (small) Assert.AreEqual(Scalar(op, (float)v), y.GetAtIndex<float>(i));
                        else Assert.AreEqual(Scalar(op, v), y.GetAtIndex<double>(i));
                    }
                }
        }
    }

    [TestMethod]
    public void MaskedAliasedOutputLeavesInactiveValuesAlone()
    {
        var data = Enumerable.Range(0, 4097).Select(i => (i % 251 - 125) / 32.0).ToArray();
        var active = data.Select((_, i) => i % 3 != 1).ToArray();
        using var mask = np.array(active);
        for (int op = 0; op < 3; op++)
        {
            using var parent = np.array((double[])data.Clone());
            using var a = parent["::-1"];
            var result = Apply(op, a, a, mask);
            Assert.AreSame(a, result);
            var actual = a.ToArray<double>();
            for (int i = 0; i < data.Length; i++)
            {
                double x = data[data.Length - 1 - i];
                Assert.AreEqual(active[i] ? Scalar(op, x) : x, actual[i]);
            }
        }
    }

    [TestMethod]
    [DoNotParallelize]
    public unsafe void LargeResultsOverwriteDirtyStorageAndRetainLiveViews()
    {
        int n = (int)(Pool.MaxPoolableBytes / sizeof(double));
        using var input = np.full(n, 2);
        Pool.Clear();
        try
        {
            using (var dirty = np.exp(input))
                new Span<double>(dirty.Address, n).Fill(-77.0);
            NDArray view;
            using (var y = np.exp2(input))
            {
                Assert.IsTrue(y.flags.owndata);
                Assert.AreSame(input.TensorEngine, y.TensorEngine);
                Assert.IsTrue(new ReadOnlySpan<double>(y.Address, n).IndexOfAnyExcept(4.0) < 0);
                view = y["-1:"];
            }
            using (view)
            using (var z = np.expm1(input))
            {
                Assert.AreEqual(4.0, view.GetAtIndex<double>(0));
                Assert.IsTrue(new ReadOnlySpan<double>(z.Address, n).IndexOfAnyExcept(Scalar(2, 2.0)) < 0);
            }
        }
        finally
        {
            Pool.Clear();
        }
    }
}
