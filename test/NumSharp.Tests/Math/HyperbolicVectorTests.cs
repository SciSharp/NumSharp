using System;
using System.Linq;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using NumSharp.Utilities;

namespace NumSharp.Tests.Math;

[TestClass]
public class HyperbolicVectorTests
{
    private static void Equal(float expected, float actual, int i)
    {
        if (BitConverter.SingleToInt32Bits(expected) != BitConverter.SingleToInt32Bits(actual))
            Assert.Fail($"Lane {i} expected {expected:R}, got {actual:R}");
    }

    [TestMethod]
    public void SingleRoundingsAndSparseExceptionsMatchScalarBits()
    {
        var rng = new System.Random(77891);
        float[] pivots = [0.000244140625f, 0.27304873f, 0.76807785f, 0.21690823f, 0.9442396f, 1f];
        foreach (int n in new[] { 511, 512, 513, 4095, 4096, 4097, 65539 })
        {
            var data = Enumerable.Range(0, n).Select(_ => (float)(2 * rng.NextDouble() - 1)).ToArray();
            float[] special = [-0f, 0f, float.Epsilon, -float.Epsilon, 1, -1, 2, -90,
                float.NegativeInfinity, float.PositiveInfinity, BitConverter.UInt32BitsToSingle(0xffc01234)];
            for (int i = 0; i < special.Length; i++) data[(i + 1) * 37] = special[i];
            for (int i = 450; i < n; i += 5)
            {
                int bits = BitConverter.SingleToInt32Bits(pivots[i % pivots.Length]);
                data[i] = BitConverter.Int32BitsToSingle(bits - (i % 17));
            }
            data[^1] = -0f;
            using var parent = np.array(new[] { 42f }.Concat(data).ToArray());
            using var view = parent["1:"];
            view.setflags(write: false);
            using var s = np.sinh(view);
            using var c = np.cosh(view);
            using var t = np.tanh(view);
            var sv = s.ToArray<float>();
            var cv = c.ToArray<float>();
            var tv = t.ToArray<float>();
            for (int i = 0; i < n; i++)
            {
                Equal(MathF.Sinh(data[i]), sv[i], i);
                Equal(MathF.Cosh(data[i]), cv[i], i);
                Equal(NDFloatMath.Tanh(data[i]), tv[i], i);
            }
        }
    }

    [TestMethod]
    public void TanhTablesMatchEveryIntervalAndBothSigns()
    {
        // Sweep every combination of index bits including both saturated tails.
        const int n = 16387;
        var a = new float[n];
        var b = new double[n];
        for (int i = 0; i < n; i++)
        {
            a[i] = BitConverter.UInt32BitsToSingle(((uint)i << 21) | (uint)(i * 719 % 2097152));
            b[i] = BitConverter.UInt64BitsToDouble(((ulong)i << 51) | ((ulong)i * 719));
        }
        using var f = np.array(a);
        using var d = np.array(b);
        using var tf = np.tanh(f);
        using var td = np.tanh(d);
        var vf = tf.ToArray<float>();
        var vd = td.ToArray<double>();
        for (int i = 0; i < n; i++)
        {
            Equal(NDFloatMath.Tanh(a[i]), vf[i], i);
            Assert.AreEqual(BitConverter.DoubleToInt64Bits(NDFloatMath.Tanh(b[i])), BitConverter.DoubleToInt64Bits(vd[i]));
        }
    }

    [TestMethod]
    public void IntegerSaturationAndConstantPrefixesResumeAtFirstChange()
    {
        // Include the last finite integer (710) and first overflow (711)
        // on each side, and a uint64 which cannot convert to long.
        Check(new[] { int.MinValue, -1024, -711, -710, -1, 0, 1, 710, 711, 1024, int.MaxValue });
        Check(new[] { uint.MaxValue, 0U, 710U, 711U });
        Check(new[] { long.MinValue, -710L, 0L, 710L, long.MaxValue });
        Check(new[] { ulong.MaxValue, 0UL, 710UL, 711UL, 1UL << 63 });

        static void Check<T>(T[] values) where T : unmanaged
        {
            const int n = 8197;
            foreach (int count in new[] { 0, 16, 512, n - 1, n })
            {
                var data = Enumerable.Range(0, n).Select(i => i < count ? values[0] : values[1 + i % (values.Length - 1)]).ToArray();
                using var x = np.array(data);
                using var s = np.sinh(x);
                using var c = np.cosh(x);
                using var t = np.tanh(x);
                var sv = s.ToArray<double>();
                var cv = c.ToArray<double>();
                var tv = t.ToArray<double>();
                for (int i = 0; i < n; i++)
                {
                    double v = Convert.ToDouble(data[i]);
                    Assert.AreEqual(System.Math.Sinh(v), sv[i]);
                    Assert.AreEqual(System.Math.Cosh(v), cv[i]);
                    Assert.AreEqual(NDFloatMath.Tanh(v), tv[i]);
                }
            }
        }
    }

    [TestMethod]
    public void StreamingLookupAndPrefixFillAgreeAtTheScanCutoff()
    {
        foreach (int n in new[] { 262143, 262144, 262145 })
        {
            var data = new int[n];
            data[^1] = -711;
            using var x = np.array(data);
            using var s = np.sinh(x);
            using var c = np.cosh(x);
            using var t = np.tanh(x);
            Check(s, 0, double.NegativeInfinity);
            Check(c, 1, double.PositiveInfinity);
            Check(t, 0, -1);

            void Check(NDArray result, double fill, double last)
            {
                var values = result.ToArray<double>();
                Assert.AreEqual(n, values.Length);
                Assert.IsTrue(values.AsSpan(0, n - 1).IndexOfAnyExcept(fill) < 0);
                Assert.AreEqual(last, values[^1]);
            }
        }
    }

    [TestMethod]
    public void MaskedAndAliasedSingleViewsDoNotUseFreshResultKernels()
    {
        var data = Enumerable.Range(0, 8195).Select(i => (i % 257 - 128) / 128f).ToArray();
        var active = data.Select((_, i) => i % 3 != 2).ToArray();
        using var mask = np.array(active);
        for (int op = 0; op < 3; op++)
        {
            using var parent = np.array((float[])data.Clone());
            using var x = parent["::-1"];
            Assert.AreSame(x, op == 0 ? np.sinh(x, x, mask) : op == 1 ? np.cosh(x, x, mask) : np.tanh(x, x, mask));
            var output = x.ToArray<float>();
            for (int i = 0; i < output.Length; i++)
            {
                float v = data[^(i + 1)];
                Equal(!active[i] ? v : op == 0 ? MathF.Sinh(v) : op == 1 ? MathF.Cosh(v) : NDFloatMath.Tanh(v), output[i], i);
            }
        }
    }
}
