using System;
using System.Linq;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using NumSharp.Backends.Kernels;

namespace NumSharp.Tests.Math;

[TestClass]
public class DenseAtan2Tests
{
    private static void SameBits(double[] expected, NDArray actual)
    {
        Assert.AreEqual(NPTypeCode.Double, actual.typecode);
        var values = actual.ToArray<double>();
        Assert.AreEqual(expected.Length, values.Length);
        for (int i = 0; i < values.Length; i++)
        {
            long e = BitConverter.DoubleToInt64Bits(expected[i]);
            long a = BitConverter.DoubleToInt64Bits(values[i]);
            if (e != a)
                Assert.Fail($"Lane {i} expected {e:X16}, got {a:X16}");
        }
    }

    [TestMethod]
    public void BothOffsetsReachBufferEndAtThresholdsAndTails()
    {
        var rng = new System.Random(433);
        foreach (int n in new[] { 31, 32, 33, 127, 128, 129, 159, 160, 161, 4097, 65537 })
        {
            var a = Enumerable.Range(0, n + 1).Select(_ => rng.NextDouble() * 8 - 4).ToArray();
            var b = Enumerable.Range(0, n + 3).Select(_ => rng.NextDouble() * 8 - 4).ToArray();
            using var ya = np.array(a);
            using var xb = np.array(b);
            using var y = ya["1:"];
            using var x = xb["3:"];
            y.setflags(write: false);
            x.setflags(align: false);
            using var actual = np.arctan2(y, x, dtype: np.float64);
            SameBits(a.Skip(1).Zip(b.Skip(3), System.Math.Atan2).ToArray(), actual);
            Assert.IsTrue(actual.flags.writeable && actual.flags.owndata);
            Assert.IsFalse(y.flags.writeable);
            Assert.IsFalse(x.flags.aligned);
        }
    }

    [TestMethod]
    public void BroadcastOuterAxesAndSteppedCoresKeepTheHostRounding()
    {
        // np.arctan2(y[::-1,...,::2], x) with (2,1,3,2*w-1)
        // and (1,4,1,1) gives a fresh (2,4,3,w) array.
        foreach (int width in new[] { 127, 128, 129, 255, 256, 257, 383, 384, 511, 512, 521 })
        {
            int pitch = 2 * width - 1;
            double[] first = Enumerable.Range(0, 6 * pitch).Select(i => (i % 257 - 128) / 64d).ToArray();
            first[^1] = -0.0;
            first[2] = double.NaN;
            first[4] = double.NegativeInfinity;
            double[] second = [0, -0.0, -1.125, double.PositiveInfinity];
            Check(x => x, System.Math.Atan2, BitConverter.DoubleToInt64Bits);
            Check(x => (float)x, MathF.Atan2, x => BitConverter.SingleToInt32Bits(x));
            Check(x => (Half)x, DirectILKernelGenerator.ATan2HalfNumPy, x => BitConverter.HalfToUInt16Bits(x));

            void Check<T>(Func<double, T> convert, Func<T, T, T> angle, Func<T, long> bits) where T : unmanaged
            {
                T[] a = first.Select(convert).ToArray(), b = second.Select(convert).ToArray();
                using var left = np.array(a);
                using var right = np.array(b);
                using var batch = left.reshape(2, 1, 3, pitch);
                using var y = batch["::-1,...,::2"];
                using var x = right.reshape(1, 4, 1, 1);
                y.setflags(write: false);
                using var result = np.arctan2(y, x);
                CollectionAssert.AreEqual(new long[] { 2, 4, 3, width }, result.shape);
                Assert.IsTrue(result.flags.c_contiguous && result.flags.owndata && result.flags.writeable);
                var actual = result.ToArray<T>();
                int index = 0;
                for (int i = 0; i < 2; i++)
                for (int j = 0; j < 4; j++)
                for (int k = 0; k < 3; k++)
                for (int m = 0; m < width; m++)
                {
                    var value = angle(a[((1 - i) * 3 + k) * pitch + 2 * m], b[j]);
                    Assert.AreEqual(bits(value), bits(actual[index++]));
                }
            }
        }
    }

    [TestMethod]
    public void ReductionBinsHalfStepsAndAdjacentRatiosInAllQuadrants()
    {
        var a = new double[513 * 3 * 8];
        var b = new double[a.Length];
        int i = 0;
        for (int k = 0; k <= 512; ++k)
        {
            double r = k / 512.0;
            foreach (double t in new[] { System.Math.BitDecrement(r), r, System.Math.BitIncrement(r) })
            for (int quadrant = 0; quadrant < 8; quadrant++)
            {
                double scale = System.Math.ScaleB(1.0, k % 3 == 0 ? -491 : k % 3 == 1 ? 491 : 0);
                a[i] = ((quadrant & 1) == 0 ? t : 1) * ((quadrant & 2) == 0 ? scale : -scale);
                b[i] = ((quadrant & 1) == 0 ? 1 : t) * ((quadrant & 4) == 0 ? scale : -scale);
                i++;
            }
        }
        using var y = np.array(a);
        using var x = np.array(b);
        using var actual = np.arctan2(y, x);
        SameBits(a.Zip(b, System.Math.Atan2).ToArray(), actual);
    }

    [TestMethod]
    public void ExceptionalLanesAndDenseRestartPreserveThePrefix()
    {
        double[] specials =
        {
            0.0, -0.0, double.Epsilon, -double.Epsilon, double.MaxValue, double.MinValue,
            double.PositiveInfinity, double.NegativeInfinity, BitConverter.UInt64BitsToDouble(0xfff8000000001234),
            BitConverter.UInt64BitsToDouble(0x7ff0000000005432), 1e-150, 1e150
        };
        var a = Enumerable.Range(1, 2049).Select(i => (i % 71 - 34.5) / 32).ToArray();
        var b = Enumerable.Range(1, a.Length).Select(i => (i % 83 - 45.5) / 64).ToArray();
        for (int k = 0; k < specials.Length * specials.Length; k++)
        {
            a[k * 5] = specials[k % specials.Length];
            b[k * 5] = specials[k / specials.Length];
        }
        // A NaN on only the left would be lost by x86 min/max alone.
        a[799] = specials[8];
        b[961] = specials[9];
        Array.Fill(a, -0.0, 1024, 32);
        using var ya = np.array(a);
        using var xb = np.array(b);
        using var y = ya.reshape(3, 683);
        using var x = xb.reshape(3, 683);
        using var actual = np.arctan2(y, x);
        SameBits(a.Zip(b, System.Math.Atan2).ToArray(), actual);
        using var yt = y.T;
        using var xt = x.T;
        using var transposed = np.arctan2(yt, xt);
        Assert.IsTrue(transposed.flags.f_contiguous);
        using var restored = transposed.T;
        SameBits(a.Zip(b, System.Math.Atan2).ToArray(), restored);
    }

    [TestMethod]
    public unsafe void PrefixStopsAtFirstExceptionalBlock()
    {
        if (!DoubleAtan2.Supported)
            return;
        var y = Enumerable.Repeat(1.0, 257).ToArray();
        var x = Enumerable.Repeat(-1.0, 257).ToArray();
        var dst = new double[y.Length];
        fixed (double* py = y, px = x, pd = dst)
        {
            Assert.AreEqual(256L, DoubleAtan2.WritePrefix(py, px, pd, 257));
            Assert.IsTrue(dst.Take(256).All(v => v == 2.356194490192345));
            Assert.AreEqual(0.0, dst[256]);
            Array.Fill(y, 0.0, 128, 32);
            y[159] = -0.0;
            Assert.AreEqual(160L, DoubleAtan2.WritePrefix(py, px, pd, 257));
            Assert.AreEqual(System.Math.PI, dst[158]);
            Assert.AreEqual(-System.Math.PI, dst[159]);
            Array.Fill(x, double.NaN, 0, 32);
            Assert.AreEqual(0L, DoubleAtan2.WritePrefix(py, px, pd, 257));
        }
    }

    [TestMethod]
    public void AxisRunsPreserveBothZeroSignsAndStopAtNaNs()
    {
        double[] special = { 0.0, -0.0, 1.0, -1.0, double.PositiveInfinity, double.NegativeInfinity };
        var a = new double[521];
        var b = new double[a.Length];
        for (int i = 0; i < a.Length; ++i)
        {
            a[i] = (i & 1) == 0 ? special[i / 2 % 6] : special[i / 12 % 2];
            b[i] = (i & 1) == 0 ? special[i / 12 % 2] : special[i / 2 % 6];
        }
        for (int pass = 0; pass < 3; pass++)
        {
            if (pass == 1)
                a[384] = BitConverter.UInt64BitsToDouble(0xfff8000000001234);
            if (pass == 2)
                b[259] = BitConverter.UInt64BitsToDouble(0x7ff8000000005678);
            using var y = np.array(a);
            using var x = np.array(b);
            using var result = np.arctan2(y, x);
            SameBits(a.Zip(b, System.Math.Atan2).ToArray(), result);
        }
    }

    [TestMethod]
    public unsafe void CachedDoubleLoopPreservesInPlaceOperands()
    {
        var key = new MixedTypeKernelKey(NPTypeCode.Double, NPTypeCode.Double, NPTypeCode.Double,
            BinaryOp.ATan2, ExecutionPath.SimdFull);
        var loop = DirectILKernelGenerator.GetMixedTypeKernel(key);
        Assert.AreEqual(DoubleAtan2.Supported, loop.Method.DeclaringType == typeof(DoubleAtan2));
        Assert.AreEqual(DoubleAtan2.Supported, DirectILKernelGenerator.IsVectorizedSameTypeBinary(key.Op, key.ResultType));
        foreach (bool intoX in new[] { false, true })
        {
            // Signed zero and tiny angles require the original pair on repair.
            var y = Enumerable.Range(0, 259).Select(i => i % 5 == 0 ? -0.0 : (i - 80) / 128.0).ToArray();
            var x = Enumerable.Range(0, 259).Select(i => i % 7 == 0 ? 1e120 : (i - 177) / 128.0).ToArray();
            var expected = y.Zip(x, System.Math.Atan2).Select(BitConverter.DoubleToInt64Bits).ToArray();
            fixed (double* py = y, px = x)
            {
                long stride = 1, count = y.Length;
                loop(py, px, intoX ? px : py, &stride, &stride, &count, 1, count);
            }
            CollectionAssert.AreEqual(expected, (intoX ? x : y).Select(BitConverter.DoubleToInt64Bits).ToArray());
        }
    }

    [TestMethod]
    public void MaskAliasingAndExplicitNarrowingStayOnTheRequestedLoop()
    {
        var a = Enumerable.Range(0, 515).Select(i => (i % 71 - 34.5) / 32).ToArray();
        var b = Enumerable.Range(0, a.Length).Select(i => (i % 83 - 45.5) / 64).ToArray();
        var mask = Enumerable.Range(0, a.Length).Select(i => i % 3 != 0).ToArray();
        using var y = np.array(a);
        using var x = np.array(b);
        using var where = np.array(mask);
        using var single = np.arctan2(y, x, dtype: np.float32);
        Assert.AreEqual(NPTypeCode.Single, single.typecode);
        CollectionAssert.AreEqual(a.Zip(b, (u, v) => MathF.Atan2((float)u, (float)v)).ToArray(), single.ToArray<float>());
        Assert.AreSame(x, np.arctan2(y, x, @out: x, where: where));
        SameBits(a.Select((u, i) => mask[i] ? System.Math.Atan2(u, b[i]) : b[i]).ToArray(), x);
    }

    [TestMethod]
    public void AllOrderedDtypePairsKeepTheNumPyLoop()
    {
        // np.arctan2(np.ones(513, a), np.ones(513, b)) selects the first
        // common float loop. Char follows uint16. Decimal is an extension.
        NPTypeCode[][] tiers =
        {
            new[] { NPTypeCode.Boolean, NPTypeCode.SByte, NPTypeCode.Byte, NPTypeCode.Half },
            new[] { NPTypeCode.Int16, NPTypeCode.UInt16, NPTypeCode.Char, NPTypeCode.Single },
            new[] { NPTypeCode.Int32, NPTypeCode.UInt32, NPTypeCode.Int64, NPTypeCode.UInt64, NPTypeCode.Double },
            new[] { NPTypeCode.Decimal },
            new[] { NPTypeCode.Complex }
        };
        using var ones = np.array(Enumerable.Repeat(1, 513).ToArray());
        for (int i = 0; i < tiers.Length; i++)
        foreach (var left in tiers[i])
        for (int j = 0; j < tiers.Length; j++)
        foreach (var right in tiers[j])
        {
            using var y = ones.astype(left);
            using var x = ones.astype(right);
            if (left == NPTypeCode.Complex || right == NPTypeCode.Complex)
            {
                Assert.ThrowsExactly<IncorrectTypeException>(() => np.arctan2(y, x));
                continue;
            }
            var expected = tiers[System.Math.Max(i, j)][^1];
            using var actual = np.arctan2(y, x);
            Assert.AreEqual(expected, actual.typecode, $"{left}, {right}");
            Assert.AreEqual(513L, actual.size);
            using var values = actual.astype(NPTypeCode.Double);
            double angle = expected switch
            {
                NPTypeCode.Half => 0.78515625,
                NPTypeCode.Single => 0.7853981852531433,
                _ => 0.7853981633974483
            };
            double tolerance = expected == NPTypeCode.Decimal ? 1e-15 : 0;
            Assert.IsTrue(values.ToArray<double>().All(v => System.Math.Abs(v - angle) <= tolerance),
                $"{left}, {right}");
        }
    }

    [TestMethod]
    public void OddByteDecimalViewMatchesAlignedExtension()
    {
        using var a = np.array(Enumerable.Range(0, 257).Select(i => (i - 123.5m) / 16).ToArray());
        using var b = np.array(Enumerable.Range(0, 257).Select(i => (i - 55.5m) / 4).ToArray());
        using var y = np.frombuffer(new byte[] { 0 }.Concat(a.tobytes()).ToArray(), NPTypeCode.Decimal, offset: 1);
        using var reference = np.arctan2(a, b);
        using var result = np.arctan2(y, b);
        Assert.IsFalse(y.flags.aligned);
        Assert.AreEqual(NPTypeCode.Decimal, result.typecode);
        CollectionAssert.AreEqual(reference.tobytes(), result.tobytes());
    }
}
