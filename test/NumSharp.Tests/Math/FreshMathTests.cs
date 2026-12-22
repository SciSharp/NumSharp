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
