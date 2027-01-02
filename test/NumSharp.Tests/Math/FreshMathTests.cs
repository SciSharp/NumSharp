using System;
using System.Linq;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using NumSharp.Backends.Kernels;
using NumSharp.Utilities;

namespace NumSharp.Tests.Math;

[TestClass]
public class FreshMathTests
{
    [TestMethod]
    public void SingleExponentialsRetainHalfwayReductionAndTheExceptionalLanes()
    {
        float[] cuts = [-150, -126, -124, -86, -0f, 0f, 86, 124, 128,
            float.Epsilon, -float.Epsilon, float.PositiveInfinity, float.NegativeInfinity, float.NaN];
        var values = Enumerable.Range(0, 4099).Select(i => i % 251 - 125.5f).ToArray();
        for (int i = 0; i < values.Length; i++)
        {
            if (i % 33 == 0) values[i] = cuts[(i / 33) % cuts.Length];
            if (i % 3 == 1) values[i] = MathF.BitIncrement(values[i]);
            if (i % 3 == 2) values[i] = MathF.BitDecrement(values[i]);
        }
        using var x = np.array(values);
        using var y = np.exp(x);
        using var z = np.exp2(x);
        var e = y.ToArray<float>();
        var two = z.ToArray<float>();
        for (int i = 0; i < values.Length; i++)
        {
            Assert.AreEqual(BitConverter.SingleToUInt32Bits(NDFloatMath.Exp(values[i])),
                BitConverter.SingleToUInt32Bits(e[i]));
            Assert.AreEqual(BitConverter.SingleToUInt32Bits(NDFloatMath.Exp2(values[i])),
                BitConverter.SingleToUInt32Bits(two[i]));
        }
    }

    [TestMethod]
    public void NaturalLogReducesBothSidesOfEveryNormalExponentBoundary()
    {
        var data = new float[254 * 9 + 7];
        int i = 0;
        for (int exponent = 1; exponent <= 254; exponent++)
        {
            foreach (int fraction in new[] { 0, 1, 0x3504f1, 0x3504f2, 0x3504f3, 0x3504f4, 0x3504f5, 0x7ffffe, 0x7fffff })
                data[i++] = BitConverter.Int32BitsToSingle((exponent << 23) | fraction);
        }
        foreach (float value in new[] { -0f, 0f, -1f, float.Epsilon, float.PositiveInfinity, float.NegativeInfinity, float.NaN })
            data[i++] = value;
        var interleaved = new float[2 * data.Length];
        for (i = 0; i < data.Length; i++) interleaved[2 * i + 1] = data[i];
        using var parent = np.array(interleaved);
        using var view = parent["1::2"];
        using var dense = view.copy();
        using var a = np.log(view);
        using var b = np.log(dense);
        var expected = data.Select(x => BitConverter.SingleToInt32Bits(NDFloatMath.Log(x))).ToArray();
        CollectionAssert.AreEqual(expected, a.ToArray<float>().Select(BitConverter.SingleToInt32Bits).ToArray());
        CollectionAssert.AreEqual(expected, b.ToArray<float>().Select(BitConverter.SingleToInt32Bits).ToArray());
    }

    [TestMethod]
    public void Expm1MixedIntervalsHaveTheSameRoundingAtEveryPosition()
    {
        float[] cuts = [-0f, 0f, float.Epsilon, -float.Epsilon, -0.6931472f, 0.4054651f, 0.3465736f,
            -0.3465736f, 32.564632f, 86f, -86f, float.PositiveInfinity, float.NegativeInfinity, float.NaN];
        var random = new System.Random(97);
        foreach (int n in new[] { 511, 512, 519, 1025, 4097, 65539 })
        {
            var data = Enumerable.Range(0, n).Select(i => i % 3 == 0 ? random.NextDouble() * 12 - 1 :
                random.NextDouble() - .65).ToArray();
            for (int i = 32; i < n; i += 9) data[i] = cuts[i % cuts.Length];
            data[5] = data[^1] = 32.564632f;
            using var x = np.array(data);
            var floats = data.Select(y => (float)y).ToArray();
            using var y = np.array(floats);
            using var dbl = np.expm1(x);
            using var sgl = np.expm1(y);
            using var exponential = np.exp(y);
            var a = dbl.ToArray<double>();
            var b = sgl.ToArray<float>();
            var c = exponential.ToArray<float>();
            for (int i = 0; i < n; i++)
            {
                Assert.AreEqual(BitConverter.DoubleToInt64Bits(NDLog1pExpm1Math.Expm1(data[i])), BitConverter.DoubleToInt64Bits(a[i]));
                Assert.AreEqual(BitConverter.SingleToInt32Bits(NDLog1pExpm1Math.Expm1F(floats[i])), BitConverter.SingleToInt32Bits(b[i]));
                Assert.AreEqual(BitConverter.SingleToInt32Bits(NDFloatMath.Exp(floats[i])), BitConverter.SingleToInt32Bits(c[i]));
            }
        }
    }

    [TestMethod]
    public void ShortExpm1RepairsInteriorExceptionsAndReadsTheLastLane()
    {
        double[] values = [0, -0d, double.Epsilon, -double.Epsilon, -0.6931471805599453,
            0.4054651081081644, .125, -.125, 512, -512, double.PositiveInfinity,
            double.NegativeInfinity, BitConverter.Int64BitsToDouble(0x7ff0000000000042L)];
        foreach (int n in new[] { 511, 512, 519, 1000, 1025, 2047, 2048, 2049 })
        {
            var data = Enumerable.Range(0, n + 1).Select(i => 1d + (i % 103) * .0625).ToArray();
            // The sample sees sparse inputs even when the middle
            // vectors need every result recomputed.
            values.CopyTo(data, 33);
            data[^1] = -0d;
            using var parent = np.array(data);
            using var view = parent["1:"];
            using var result = np.expm1(view);
            var actual = result.ToArray<double>();
            for (int i = 0; i < n; i++)
                Assert.AreEqual(BitConverter.DoubleToInt64Bits(NDLog1pExpm1Math.Expm1(data[i + 1])),
                    BitConverter.DoubleToInt64Bits(actual[i]));
        }
    }

    [TestMethod]
    public void HalfAtan2PreservesTheIntermediateSingleRounding()
    {
        Half[] first = new Half[65539], second = new Half[first.Length];
        for (int i = 0; i < first.Length; i++)
        {
            first[i] = BitConverter.UInt16BitsToHalf(unchecked((ushort)i));
            second[i] = BitConverter.UInt16BitsToHalf(unchecked((ushort)(i * 137 + 97)));
        }
        first[6] = (Half)26.17;
        second[6] = (Half)(-0.00011706);
        using var y = np.array(first);
        using var x = np.array(second);
        using var actual = np.arctan2(y, x);
        var answers = actual.ToArray<Half>();
        for (int i = 0; i < first.Length; i++)
            Assert.AreEqual(BitConverter.HalfToUInt16Bits(DirectILKernelGenerator.ATan2HalfNumPy(first[i], second[i])),
                BitConverter.HalfToUInt16Bits(answers[i]));
    }

    [TestMethod]
    public void CompactIntegerTablesAcceptLateOutliersAndBothUnsignedEnds()
    {
        Check<int>(i => (i & 15) - 8, int.MinValue, int.MaxValue);
        Check<long>(i => (i & 15) - 8, long.MinValue, long.MaxValue);
        Check<uint>(i => (uint)(i & 15), uint.MaxValue, uint.MaxValue - 1);
        Check<ulong>(i => (ulong)(i & 15), ulong.MaxValue, ulong.MaxValue - 1);

        static void Check<T>(Func<int, T> convert, T lo, T hi) where T : unmanaged, System.Numerics.INumberBase<T>
        {
            T[] data = Enumerable.Range(0, 4109).Select(convert).ToArray();
            T[] other = Enumerable.Range(0, 4109).Select(i => convert(i * 13)).ToArray();
            data[^31] = lo;
            data[^3] = hi;
            other[^21] = hi;
            using var a = np.array(data);
            using var b = np.array(other);
            using var one = np.arctan(a);
            using var two = np.arctan2(a, b);
            var x = one.ToArray<double>();
            var y = two.ToArray<double>();
            for (int i = 0; i < x.Length; i++)
            {
                double v = double.CreateChecked(data[i]);
                double w = double.CreateChecked(other[i]);
                Assert.AreEqual(System.Math.Atan(v), x[i]);
                Assert.AreEqual(System.Math.Atan2(v, w), y[i]);
            }
        }
    }
}
