using System;
using System.Linq;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Math;

[TestClass]
public class UnaryResultTests
{
    [TestMethod]
    public void WideIntegersWrapAndRoundAtTheLoopPrecision()
    {
        // NumPy 2.5.4, including the two midpoints immediately above 2^53.
        ulong[] u = [0, ulong.MaxValue, ulong.MaxValue - 1, 0, 1, 9007199254740993, 9007199254740995];
        ulong[] negU = [0, 1, 2, 0, ulong.MaxValue, 18437736874454810623, 18437736874454810621];
        long[] s = [long.MinValue, long.MaxValue, -1, 0, 1, 9007199254740993, 9007199254740995];
        long[] negS = [long.MinValue, -long.MaxValue, 1, 0, -1, -9007199254740993, -9007199254740995];
        double[] rintU = [0, 18446744073709551616d, 18446744073709551616d, 0, 1, 9007199254740992d, 9007199254740996d];
        double[] rintS = [-9223372036854775808d, 9223372036854775808d, -1, 0, 1, 9007199254740992d, 9007199254740996d];
        static T[] Repeat<T>(T[] values) => Enumerable.Range(0, 257).Select(i => values[i % 7]).ToArray();
        using var unsigned = np.array(Repeat(u));
        using var signed = np.array(Repeat(s));
        using var x = np.negative(unsigned);
        using var y = np.negative(signed);
        using var z = np.rint(unsigned);
        using var w = np.rint(signed);
        CollectionAssert.AreEqual(Repeat(negU), x.ToArray<ulong>());
        CollectionAssert.AreEqual(Repeat(negS), y.ToArray<long>());
        CollectionAssert.AreEqual(Repeat(rintU), z.ToArray<double>());
        CollectionAssert.AreEqual(Repeat(rintS), w.ToArray<double>());
    }

    [TestMethod]
    public void PermutedReadOnlyNegativeStrideKeepsIndependentOutput()
    {
        // NumPy reference: arange(408, dtype='i4').reshape(2,3,4,17).transpose(2,0,3,1)[...,::-1].
        using var owner = np.arange(408, dtype: np.int32);
        using var shaped = owner.reshape(2, 3, 4, 17);
        using var transposed = shaped.transpose(new[] { 2, 0, 3, 1 });
        using var input = transposed["...,::-1"];
        input.setflags(write: false);
        using var lo = NDArray.Scalar(2);
        using var hi = NDArray.Scalar(330);
        using var clipped = np.clip(input, lo, hi);
        using var conjugate = np.conj(input);
        using var negative = np.negative(input);
        using var rounded = np.rint(input);
        Assert.AreEqual(NPTypeCode.Int32, clipped.typecode);
        Assert.AreEqual(NPTypeCode.Int32, conjugate.typecode);
        Assert.AreEqual(NPTypeCode.Int32, negative.typecode);
        Assert.AreEqual(NPTypeCode.Double, rounded.typecode);
        foreach (var output in new[] { clipped, conjugate, negative, rounded })
        {
            Assert.IsTrue(output.flags.owndata && output.flags.writeable && output.flags.aligned);
            Assert.IsFalse(output.flags.c_contiguous || output.flags.f_contiguous);
            CollectionAssert.AreEqual(new long[] { 4, 2, 17, 3 }, output.shape);
            CollectionAssert.AreEqual(output.typecode == NPTypeCode.Double
                ? new long[] { 136, 1632, 8, 544 }
                : new long[] { 68, 816, 4, 272 }, output.strides);
        }
        var expected = (from k in Enumerable.Range(0, 4)
                        from i in Enumerable.Range(0, 2)
                        from l in Enumerable.Range(0, 17)
                        from j in Enumerable.Range(0, 3)
                        select ((i * 3 + 2 - j) * 4 + k) * 17 + l).ToArray();
        CollectionAssert.AreEqual(expected, conjugate.ToArray<int>());
        CollectionAssert.AreEqual(expected.Select(v => -v).ToArray(), negative.ToArray<int>());
        CollectionAssert.AreEqual(expected.Select(v => (double)v).ToArray(), rounded.ToArray<double>());
        CollectionAssert.AreEqual(expected.Select(v => System.Math.Clamp(v, 2, 330)).ToArray(), clipped.ToArray<int>());
        conjugate.fill(-999);
        CollectionAssert.AreEqual(Enumerable.Range(0, 408).ToArray(), owner.ToArray<int>());
    }

    [TestMethod]
    public void ClipSingletonArrayBoundsKeepFortranOrderAndOffsetValues()
    {
        // np.clip(a.T, lo[1:], hi[1:]) uses zero bound strides. The sign of -0.0
        // distinguishes NumPy's const loop from max followed by min.
        using var x = np.array(new double[,] {
            { -0.0, 0.0, 2.5 }, { -1.0, double.NaN, 0.75 }, { double.PositiveInfinity, double.NegativeInfinity, 0.25 }
        });
        using var a = x.T;
        using var left = np.array(new[] { 9.0, 0.0 });
        using var right = np.array(new[] { 9.0, 1.0 });
        using var lo = left["1:"];
        using var hi = right["1:"];
        using var result = np.clip(a, lo, hi);
        Assert.IsTrue(result.flags.f_contiguous && result.flags.owndata);
        CollectionAssert.AreEqual(new long[] { 8, 24 }, result.strides);
        double[] expected = [-0.0, 0.0, 1.0, 0.0, double.NaN, 0.0, 1.0, 0.75, 0.25];
        CollectionAssert.AreEqual(expected.Select(BitConverter.DoubleToInt64Bits).ToArray(),
            result.ToArray<double>().Select(BitConverter.DoubleToInt64Bits).ToArray());

        using var source = np.arange(-9, 9, dtype: np.int8);
        using var matrix = source.reshape(3, 6);
        using var view = matrix.T;
        using var limits = np.array(new sbyte[] { 42, -3, 2 });
        using var low = limits["1:2"];
        using var high = limits["2:"];
        using var clipped = np.clip(view, low, high);
        CollectionAssert.AreEqual(new long[] { 1, 6 }, clipped.strides);
        CollectionAssert.AreEqual(new sbyte[] { -3, -3, 2, -3, -2, 2, -3, -1, 2, -3, 0, 2, -3, 1, 2, -3, 2, 2 },
            clipped.ToArray<sbyte>());
    }

    [TestMethod]
    public void CharUsesUnsignedLanesEvenAboveSignedMaximum()
    {
        char[] data = [char.MinValue, (char)1, (char)32767, (char)32768, (char)65534, char.MaxValue];
        using var a = np.array(Enumerable.Range(0, 259).Select(i => data[i % data.Length]).ToArray());
        using var lo = NDArray.Scalar((char)100);
        using var hi = NDArray.Scalar((char)60000);
        using var clipped = np.clip(a, lo, hi);
        using var negative = np.negative(a);
        using var conjugate = np.conj(a);
        using var rounded = np.rint(a);
        var input = a.ToArray<char>();
        CollectionAssert.AreEqual(input.Select(v => (char)System.Math.Clamp((int)v, 100, 60000)).ToArray(), clipped.ToArray<char>());
        CollectionAssert.AreEqual(input.Select(v => unchecked((char)(-v))).ToArray(), negative.ToArray<char>());
        CollectionAssert.AreEqual(input, conjugate.ToArray<char>());
        CollectionAssert.AreEqual(input.Select(v => (float)v).ToArray(), rounded.ToArray<float>());
    }

    [TestMethod]
    public void ByteRintReadsOnlyTheRequestedOffsetAndTail()
    {
        foreach (int n in new[] { 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 257 })
        {
            var data = Enumerable.Range(0, n + 1).Select(i => unchecked((byte)(i * 113))).ToArray();
            using var a = np.array(data);
            using var u = a["1:"];
            using var s = u.view(np.int8);
            using var roundedUnsigned = np.rint(u);
            using var roundedSigned = np.rint(s);
            CollectionAssert.AreEqual(data.Skip(1).Select(x => (Half)x).ToArray(), roundedUnsigned.ToArray<Half>());
            CollectionAssert.AreEqual(data.Skip(1).Select(x => (Half)unchecked((sbyte)x)).ToArray(), roundedSigned.ToArray<Half>());
        }
    }
}
