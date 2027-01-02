using System;
using System.Linq;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using NumSharp.Utilities;

namespace NumSharp.Tests.Math;

[TestClass]
public class SingleAnglesTests
{
    private static void Equal(float expected, float actual, int index)
    {
        if (BitConverter.SingleToInt32Bits(expected) != BitConverter.SingleToInt32Bits(actual))
            Assert.Fail($"Lane {index} expected {expected:R}, got {actual:R}");
    }

    [TestMethod]
    public void InverseHyperbolicTilesKeepTheirIntermediateRoundings()
    {
        float[] cuts = [0f, -0f, float.Epsilon, -float.Epsilon, 0.029646989f, 0.113729626f, 0.13883333f,
            0.46152827f, -0.76807785f, MathF.BitDecrement(1f), 1f, MathF.BitIncrement(1f), 16f,
            MathF.BitIncrement(16f), -16f, float.NegativeInfinity, BitConverter.Int32BitsToSingle(0x7fc01234)];
        foreach (int n in new[] { 63, 64, 65, 511, 512, 513, 1031 })
        {
            var data = Enumerable.Range(0, n).Select(i => (i % 17 - 8) / 9f).ToArray();
            for (int j = 0; j < n; j += 61) data[j] = cuts[j / 61];
            using var owner = np.array(new[] { 3f }.Concat(data).ToArray());
            using var x = owner["1:"];
            using var a = np.arcsinh(x);
            using var b = np.arctanh(x);
            var domain = data.Select(v => 1f + MathF.Abs(v) * 8f).ToArray();
            using var cosh = np.array(domain);
            using var c = np.arccosh(cosh);
            var sinhValues = a.ToArray<float>();
            var tanhValues = b.ToArray<float>();
            var coshValues = c.ToArray<float>();
            for (int i = 0; i < n; i++)
            {
                Equal(MathF.Asinh(data[i]), sinhValues[i], i);
                Equal(MathF.Atanh(data[i]), tanhValues[i], i);
                Equal(MathF.Acosh(domain[i]), coshValues[i], i);
            }
        }
    }

    private static void Check(NDArray view, float[] input)
    {
        void Run(NDArray result, Func<float, float> scalar)
        {
            using (result)
            {
                Assert.AreEqual(NPTypeCode.Single, result.typecode);
                float[] values = result.ToArray<float>();
                Assert.AreEqual(input.Length, values.Length);
                for (int i = 0; i < values.Length; i++) Equal(scalar(input[i]), values[i], i);
            }
        }
        Run(np.sin(view), NDFloatMath.Sin);
        Run(np.cos(view), NDFloatMath.Cos);
        Run(np.tan(view), MathF.Tan);
        Run(np.arctan(view), MathF.Atan);
        Run(np.arcsin(view), MathF.Asin);
        Run(np.arccos(view), MathF.Acos);
        Run(np.arcsinh(view), MathF.Asinh);
        Run(np.arccosh(view), MathF.Acosh);
        Run(np.arctanh(view), MathF.Atanh);
    }

    [TestMethod]
    public void SingleMathThresholdsAndLateSpecials()
    {
        float[] cuts = [0f, -0f, float.Epsilon, -float.Epsilon, 0.000244140625f,
            0.41421357f, 0.5f, 0.73431623f, 1f, 2.4142137f, 5.5501614f, 8f, 71476.0625f,
            117435.992f, float.MaxValue, float.NegativeInfinity, float.PositiveInfinity,
            BitConverter.UInt32BitsToSingle(0xffc12345), BitConverter.UInt32BitsToSingle(0x7f800031)];
        var rng = new System.Random(4279);
        foreach (int n in new[] { 511, 512, 513, 519, 527, 4095, 4096, 4097, 65539 })
        {
            var data = Enumerable.Range(0, n).Select(_ => (float)(2 * rng.NextDouble() - 1)).ToArray();
            for (int i = 23; i < n; i += 5)
            {
                float x = cuts[(i / 5) % cuts.Length];
                data[i] = i % 3 == 0 ? MathF.BitIncrement(x) : i % 3 == 1 ? MathF.BitDecrement(x) : x;
            }
            data[^1] = -0f;
            using var parent = np.array(new[] { 3f }.Concat(data).ToArray());
            using var view = parent["1:"];
            view.setflags(write: false);
            Check(view, data);
        }
    }

    [TestMethod]
    public void StridedTileTailsInBothDirections()
    {
        foreach (int width in new[] { 512, 513, 515, 519, 521 })
        {
            float[] data = Enumerable.Range(0, 5 * width).Select(i => 1f + (i * 83 % 529) / 128f).ToArray();
            var storage = Enumerable.Repeat(-17f, 2 * data.Length).ToArray();
            for (int i = 0; i < data.Length; i++) storage[2 * i + 1] = data[i];
            using var root = np.array((float[])storage.Clone());
            using var matrix = root.reshape(5, 2 * width);
            using var view = matrix[":,1::2"];
            using var reverse = matrix["::-1,::-2"];
            Check(view, data);
            Check(reverse, Enumerable.Reverse(data).ToArray());
            CollectionAssert.AreEqual(storage, root.ToArray<float>());
        }
    }

    [TestMethod]
    public void Atan2AxesExtremeRatiosAndOverlappingOutput()
    {
        var rng = new System.Random(699);
        const int n = 8195;
        float[] a = new float[n], b = new float[n];
        float[] special = [-0f, 0f, -1f, 1f, -float.Epsilon, float.Epsilon, float.MaxValue, -float.MaxValue,
            float.PositiveInfinity, float.NegativeInfinity, BitConverter.UInt32BitsToSingle(0xffc12345)];
        for (int i = 0; i < n; i++)
        {
            a[i] = i % 3 != 0 ? (float)(8 * rng.NextDouble() - 4) : special[i % special.Length];
            b[i] = i % 3 != 0 ? (float)(8 * rng.NextDouble() - 4) : special[i / special.Length % special.Length];
        }
        using var y = np.array((float[])a.Clone());
        using var x = np.array((float[])b.Clone());
        using var fresh = np.arctan2(y, x);
        var expected = Enumerable.Range(0, n).Select(i => MathF.Atan2(a[i], b[i])).ToArray();
        var values = fresh.ToArray<float>();
        for (int i = 0; i < n; i++) Equal(expected[i], values[i], i);
        Assert.AreSame(y, np.arctan2(y, x, @out: y));
        values = y.ToArray<float>();
        for (int i = 0; i < n; i++) Equal(expected[i], values[i], i);
        CollectionAssert.AreEqual(b, x.ToArray<float>());
    }

    [TestMethod]
    public void IntegerLookupStopsBeforeAnOutOfRangeIndex()
    {
        foreach (int n in new[] { 511, 512, 1023, 1024, 4097 })
        {
            ulong[] data = Enumerable.Range(0, n).Select(i => (ulong)(i % 13)).ToArray();
            data[n - 6] = 1024;
            data[n - 2] = 1UL << 63;
            data[^1] = ulong.MaxValue;
            using var x = np.array((ulong[])data.Clone());
            using var a = np.arctan(x);
            using var b = np.arcsinh(x);
            using var c = np.sin(x);
            var av = a.ToArray<double>();
            var bv = b.ToArray<double>();
            var cv = c.ToArray<double>();
            for (int i = 0; i < n; i++)
            {
                Assert.AreEqual(System.Math.Atan(data[i]), av[i]);
                Assert.AreEqual(System.Math.Asinh(data[i]), bv[i]);
                Assert.AreEqual(System.Math.Sin(data[i]), cv[i]);
            }
        }
    }
}
