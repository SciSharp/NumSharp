using System;
using System.Linq;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using NumSharp.Backends.Kernels;
using NumSharp.Utilities;
using Pool = NumSharp.Backends.Unmanaged.Pooling.SizeBucketedBufferPool;

namespace NumSharp.Tests.Math;

[TestClass]
public class LogarithmVectorTests
{
    private static NDArray Call(int op, NDArray x) => op switch
    {
        0 => np.log(x), 1 => np.log2(x), 2 => np.log10(x), _ => np.log1p(x)
    };

    private static float Scalar(int op, float x) => op switch
    {
        0 => NDFloatMath.Log(x), 1 => MathF.Log2(x), 2 => MathF.Log10(x), _ => NDLog1pExpm1Math.Log1pF(x)
    };

    private static double Scalar(int op, double x) => op switch
    {
        0 => System.Math.Log(x), 1 => System.Math.Log2(x), 2 => System.Math.Log10(x), _ => NDLog1pExpm1Math.Log1p(x)
    };

    [TestMethod]
    public void SingleMidpointsAndExceptionalLanesMatchScalar()
    {
        var rng = new System.Random(7419);
        float[] points = [1.0000019f, 1.0003263f, 1.0004929f, 1.0654571f, 0.5f, 1, 2, 3, 4, 10, 100, 127, 128];
        float[] special = [0f, -0f, float.Epsilon, -float.Epsilon, -1, MathF.BitDecrement(-1), MathF.BitIncrement(-1),
            float.NegativeInfinity, float.PositiveInfinity, BitConverter.UInt32BitsToSingle(0xffc01234),
            BitConverter.UInt32BitsToSingle(0x7f801234)];
        foreach (int n in new[] { 511, 512, 513, 4095, 4096, 4097, 65539 })
        {
            var values = Enumerable.Range(0, n).Select(_ => (float)(1 + rng.NextDouble() * 100)).ToArray();
            for (int i = 17; i < n; i += 13)
                values[i] = BitConverter.Int32BitsToSingle(BitConverter.SingleToInt32Bits(points[i / 13 % points.Length]) + i % 3 - 1);
            for (int j = 0; j < special.Length; j++) values[64 + j * 19] = special[j];
            values[^1] = -0f;
            using var owner = np.array(new[] { -19f }.Concat(values).ToArray());
            using var input = owner["1:"];
            input.setflags(write: false);
            for (int op = 0; op < 4; op++)
            {
                using var y = Call(op, input);
                Assert.AreEqual(NPTypeCode.Single, y.typecode);
                var a = y.ToArray<float>();
                for (int i = 0; i < n; i++)
                    if (BitConverter.SingleToInt32Bits(Scalar(op, values[i])) != BitConverter.SingleToInt32Bits(a[i]))
                        Assert.Fail($"Single operation {op}, input {values[i]:R} at {i}");
            }
        }
    }

    [TestMethod]
    public void DoubleReductionBinsAndNeighborsEndAtBufferBoundary()
    {
        const int n = 65539;
        double[] pivots = [0.6875, 0.9375, 1, 1.064697265625, 2, 10, 128, 1024];
        var data = new double[2 * n - 1];
        for (int i = 0; i < n; i++)
        {
            long bits = 0x3fe6000000000000L + ((long)(i % 128) << 45) + (i / 128 - 256);
            if (i % 7 == 0) bits = BitConverter.DoubleToInt64Bits(pivots[i % pivots.Length]) + i % 5 - 2;
            data[2 * i] = double.ScaleB(BitConverter.Int64BitsToDouble(bits), (i % 11) switch
            {
                1 => -1022, 2 => 1003, 3 => -7, 4 => 7, _ => 0
            });
        }
        double[] special = [0, -0.0, 1, double.Epsilon, -double.Epsilon, -1, -2, double.PositiveInfinity,
            double.NegativeInfinity, BitConverter.UInt64BitsToDouble(0xfff8000000001234),
            BitConverter.UInt64BitsToDouble(0x7ff0000000001234)];
        for (int j = 0; j < special.Length; j++) data[2 * (4096 + 33 * j)] = special[j];
        using var owner = np.array(data);
        foreach (bool reversed in new[] { false, true })
        {
            using var view = owner[reversed ? "::-2" : "::2"];
            for (int op = 0; op < 4; op++)
            {
                using var y = Call(op, view);
                var a = y.ToArray<double>();
                for (int i = 0; i < n; i++)
                {
                    double x = data[2 * (reversed ? n - 1 - i : i)];
                    if (BitConverter.DoubleToInt64Bits(Scalar(op, x)) != BitConverter.DoubleToInt64Bits(a[i]))
                        Assert.Fail($"Double operation {op}, input {x:R} at {i}");
                }
            }
        }
    }

    [TestMethod]
    public unsafe void SampleBothEndsOfStridedAndReversedRowsBeforeGathering()
    {
        const int rows = 17, cols = 257, stride = 2 * cols;
        float[] data = new float[rows * stride - 1];
        for (int i = 0; i < data.Length; i += 2)
            data[i] = i < stride * 9 ? 8f : -2f;
        fixed (float* p = data)
        {
            Assert.IsFalse(Logarithms.Worthwhile(p, cols, 2, UnaryOp.Log2, rows, stride));
            Assert.IsFalse(Logarithms.Worthwhile(p + data.Length - 1, cols, -2, UnaryOp.Log2, rows, -stride));
            Assert.IsFalse(Logarithms.Worthwhile(p, rows * cols, 2, UnaryOp.Log2));
            Assert.IsTrue(Logarithms.Worthwhile(p, cols, 2, UnaryOp.Log2, 9, stride));
        }
        using var owner = np.array(data);
        using var selected = owner["::2"];
        using var matrix = selected.reshape(rows, cols);
        using var reversed = matrix["::-1, ::-1"];
        using var result = np.log2(reversed);
        float[] actual = result.ToArray<float>();
        for (int i = 0; i < actual.Length; i++)
            Assert.AreEqual(BitConverter.SingleToInt32Bits(MathF.Log2(data[data.Length - 1 - 2 * i])),
                BitConverter.SingleToInt32Bits(actual[i]));
    }

    [TestMethod]
    public void IntegerGatherRejectsOverflowAndResumesAtTheRightLane()
    {
        Check(new[] { -1025, -1024, -1, 0, 1, 1023, 1024, int.MinValue, int.MaxValue });
        Check(new[] { 0U, 1023U, 1024U, uint.MaxValue, uint.MaxValue - 1023 });
        Check(new[] { long.MinValue, -1025L, -1024L, 0L, 1L, 1023L, 1024L, long.MaxValue });
        Check(new[] { 0UL, 1023UL, 1024UL, 1UL << 63, ulong.MaxValue - 1023, ulong.MaxValue });

        static void Check<T>(T[] exceptions) where T : unmanaged
        {
            foreach (int lane in new[] { 0, 1, 2, 3 })
            {
                var values = Enumerable.Range(0, 4103).Select(i => (T)Convert.ChangeType(i % 101, typeof(T))).ToArray();
                Array.Copy(exceptions, 0, values, 2048 + lane, exceptions.Length);
                values[^1] = exceptions[^1];
                using var a = np.array(values);
                for (int op = 0; op < 4; op++)
                {
                    using var y = Call(op, a);
                    Assert.AreEqual(NPTypeCode.Double, y.typecode);
                    var result = y.ToArray<double>();
                    for (int i = 0; i < result.Length; i++)
                    {
                        double x = Convert.ToDouble(values[i]);
                        Assert.AreEqual(BitConverter.DoubleToInt64Bits(Scalar(op, x)), BitConverter.DoubleToInt64Bits(result[i]));
                    }
                }
            }
        }
    }

    [TestMethod]
    public void AliasedMaskKeepsFalsePositions()
    {
        const int n = 8193;
        var data = Enumerable.Range(0, n).Select(i => (float)(i % 127 + 1)).ToArray();
        var active = Enumerable.Range(0, n).Select(i => i % 3 != 1).ToArray();
        using var where = np.array(active);
        for (int op = 0; op < 4; op++)
        {
            using var parent = np.array((float[])data.Clone());
            using var a = parent["::-1"];
            var y = op switch
            {
                0 => np.log(a, a, where), 1 => np.log2(a, a, where),
                2 => np.log10(a, a, where), _ => np.log1p(a, a, where)
            };
            Assert.AreSame(a, y);
            var result = a.ToArray<float>();
            for (int i = 0; i < n; i++)
            {
                float x = data[n - 1 - i];
                Assert.AreEqual(active[i] ? Scalar(op, x) : x, result[i]);
            }
        }
    }

    [TestMethod]
    [DoNotParallelize]
    public unsafe void LargeOutputsOverwriteDirtyBuffersAndKeepLiveViews()
    {
        int count = (int)(Pool.MaxPoolableBytes / sizeof(double));
        using var input = np.full(count, 2);
        Pool.Clear();
        try
        {
            using (np.log(input)) { }
            using (var dirty = np.log10(input))
                new Span<double>(dirty.Address, count).Fill(-77.0);
            long hits = Pool.Hits;
            NDArray view;
            using (var y = np.log2(input))
            {
                Assert.AreSame(input.TensorEngine, y.TensorEngine);
                Assert.IsTrue(y.flags.owndata);
                Assert.IsTrue(new ReadOnlySpan<double>(y.Address, count).IndexOfAnyExcept(1.0) < 0);
                view = y["-1:"];
            }
            if (Pool.GuardPagesEnabled || Pool.MaxFilledBytes < Pool.MaxPoolableBytes)
                Assert.AreEqual(hits, Pool.Hits);
            using (view)
            using (var z = np.log1p(input))
            {
                Assert.AreEqual(1.0, view.GetAtIndex<double>(0));
                Assert.IsTrue(new ReadOnlySpan<double>(z.Address, count).IndexOfAnyExcept(Scalar(3, 2.0)) < 0);
            }
        }
        finally
        {
            Pool.Clear();
        }
    }
}
