using System;
using System.Linq;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using Pool = NumSharp.Backends.Unmanaged.Pooling.SizeBucketedBufferPool;

namespace NumSharp.Tests.Math;

[TestClass]
public class PriorityGapTests
{
    [TestMethod]
    public void ReciprocalOffsetTailsAndNegativeSteps()
    {
        // np.reciprocal(np.array([0,1,-1,2,-2,INT_MIN,INT_MAX], dtype='i4')).
        int[] values = { 0, 1, -1, 2, -2, int.MinValue, int.MaxValue };
        int[] expected = { int.MinValue, 1, -1, 0, 0, 0, 0 };
        for (int length = 1; length <= 67; length++)
        {
            using var parent = np.array(Enumerable.Range(0, length * 3 + 1).Select(i => values[i % 7]).ToArray());
            using var tail = parent["1:"];
            using var rows = tail.reshape(3, length);
            using var flipped = rows["::-1, ::-1"];
            using var sparse = parent["3::3"];
            using var denseResult = np.reciprocal(rows);
            using var flippedResult = np.reciprocal(flipped);
            using var sparseResult = np.reciprocal(sparse);
            var answer = Enumerable.Range(1, 3 * length).Select(i => expected[i % 7]).ToArray();
            CollectionAssert.AreEqual(answer, denseResult.ToArray<int>());
            CollectionAssert.AreEqual(Enumerable.Reverse(answer).ToArray(), flippedResult.ToArray<int>());
            CollectionAssert.AreEqual(Enumerable.Range(1, length).Select(i => expected[(3 * i) % 7]).ToArray(),
                sparseResult.ToArray<int>());
        }
    }

    [TestMethod]
    public void ReciprocalRetainsUfuncOrderAndHandlesBroadcast()
    {
        using var parent = np.array(new int[] { 1, 2, -1, 0, 3, int.MinValue });
        using var rows = parent.reshape(2, 3);
        using var t = rows.T;
        using var flip = t["::-1, :"];
        using var inv = np.reciprocal(t);
        using var other = np.reciprocal(flip);
        Assert.IsTrue(inv.flags.f_contiguous);
        Assert.IsTrue(other.flags.f_contiguous);
        Assert.IsTrue(inv.flags.owndata);
        CollectionAssert.AreEqual(new[] { 1, int.MinValue, 0, 0, -1, 0 }, inv.ToArray<int>());
        CollectionAssert.AreEqual(new[] { -1, 0, 0, 0, 1, int.MinValue }, other.ToArray<int>());

        using var column = rows[":, :1"];
        using var broadcast = np.broadcast_to(column, new Shape(2, 129));
        using var result = np.reciprocal(broadcast);
        CollectionAssert.AreEqual(Enumerable.Repeat(1, 129).Concat(Enumerable.Repeat(int.MinValue, 129)).ToArray(),
            result.ToArray<int>());
        using var flags = np.array(new[] { true, false, true });
        using var repeated = np.broadcast_to(flags, new Shape(9, 3));
        using var converted = np.reciprocal(repeated);
        Assert.AreEqual(NPTypeCode.SByte, converted.typecode);
        Assert.IsTrue(converted.flags.c_contiguous);
        CollectionAssert.AreEqual(Enumerable.Range(0, 27).Select(i => (sbyte)(i % 3 == 1 ? 0 : 1)).ToArray(),
            converted.ToArray<sbyte>());
    }

    [TestMethod]
    public void BooleanReciprocalNormalizesBytesInEveryRun()
    {
        // np.reciprocal(np.arange(256, dtype='u1').view('?')) is 0 followed by 255 ones.
        var data = Enumerable.Range(0, 1024).Select(i => (byte)(i % 256)).ToArray();
        using var storage = np.array(data);
        using var a = storage.view(np.bool_);
        using var rows = a.reshape(4, 256);
        using var step = rows[":, 1::2"];
        using var reverse = rows[":, ::-1"];
        using var first = a["0:4"];
        using var col = first.reshape(4, 1);
        using var repeated = np.broadcast_to(col, new Shape(4, 317));
        using var dense = np.reciprocal(rows);
        using var s = np.reciprocal(step);
        using var r = np.reciprocal(reverse);
        using var b = np.reciprocal(repeated);
        Assert.AreEqual(NPTypeCode.SByte, b.typecode);
        CollectionAssert.AreEqual(data.Select(x => (sbyte)(x == 0 ? 0 : 1)).ToArray(), dense.ToArray<sbyte>());
        CollectionAssert.AreEqual(Enumerable.Repeat((sbyte)1, 512).ToArray(), s.ToArray<sbyte>());
        CollectionAssert.AreEqual(Enumerable.Range(0, 1024).Select(i => (sbyte)(i % 256 == 255 ? 0 : 1)).ToArray(),
            r.ToArray<sbyte>());
        CollectionAssert.AreEqual(Enumerable.Range(0, 1268).Select(i => (sbyte)(i < 317 ? 0 : 1)).ToArray(),
            b.ToArray<sbyte>());
        CollectionAssert.AreEqual(Enumerable.Range(0, 1024).Select(i => (byte)(i % 256)).ToArray(),
            storage.ToArray<byte>());
    }

    [TestMethod]
    public void ReciprocalMaskedOverlapAndCast()
    {
        using var scalar = NDArray.Scalar(-1);
        using var reciprocal = np.reciprocal(scalar);
        Assert.AreEqual(-1, reciprocal.GetAtIndex<int>(0));
        Assert.IsFalse(reciprocal.flags.writeable);
        using var provided = np.zeros(new Shape(1), np.int32);
        Assert.AreSame(provided, np.reciprocal(scalar, provided));
        Assert.IsTrue(provided.flags.writeable);
        Assert.AreEqual(-1, provided.GetAtIndex<int>(0));
        using var a = np.array(new[] { 2, 1, 0, 7, -1, 2 });
        using var reverse = a["::-1"];
        using var mask = np.array(new[] { true, true, true, false, true, false });
        Assert.AreSame(reverse, np.reciprocal(a, reverse, mask));
        CollectionAssert.AreEqual(new[] { 2, -1, 0, int.MinValue, 1, 0 }, a.ToArray<int>());
        using var b = np.array(new[] { 2, -1, 0, 1 });
        using var promoted = np.reciprocal(b, dtype: np.float64);
        CollectionAssert.AreEqual(new[] { 0.5, -1, double.PositiveInfinity, 1 }, promoted.ToArray<double>());
    }

    [TestMethod]
    public void IntegerCubeRootTableBounds()
    {
        foreach (int n in new[] { 511, 512, 513, 4095, 4096, 4097 })
        {
            int[] data = Enumerable.Range(0, n).Select(i => i % 2 == 0 ? -1024 : 1023).ToArray();
            data[^3] = int.MinValue;
            data[^2] = 1024;
            data[^1] = int.MaxValue;
            using var x = np.array(data);
            using var y = np.cbrt(x);
            CollectionAssert.AreEqual(data.Select(v => System.Math.Cbrt(v)).ToArray(), y.ToArray<double>());
            using var u = np.array(data.Select(v => (ulong)(uint)v).ToArray());
            using var z = np.cbrt(u);
            CollectionAssert.AreEqual(data.Select(v => System.Math.Cbrt((uint)v)).ToArray(), z.ToArray<double>());
        }
    }

    [TestMethod]
    public void CubeRootsMatchLocalLibmIncludingSignsAndVectorTails()
    {
        const int n = 8195;
        var rng = new System.Random(221);
        var doubles = new double[n];
        var singles = new float[n];
        rng.NextBytes(System.Runtime.InteropServices.MemoryMarshal.AsBytes(doubles.AsSpan()));
        rng.NextBytes(System.Runtime.InteropServices.MemoryMarshal.AsBytes(singles.AsSpan()));
        double[] special = { -0.0, 0.0, double.Epsilon, -double.Epsilon, double.MaxValue,
            double.MinValue, double.NegativeInfinity, double.PositiveInfinity, double.NaN,
            System.Math.BitIncrement(1), System.Math.BitDecrement(-1), 27 };
        special.CopyTo(doubles, 8);
        // Both signs at every subnormal binade boundary. Include signaling
        // and quiet NaNs with arbitrary payloads in mixed vectors.
        for (int exponent = 0; exponent < 52; exponent++)
        {
            long bit = 1L << exponent;
            doubles[24 + 4 * exponent] = BitConverter.Int64BitsToDouble(bit);
            doubles[25 + 4 * exponent] = -BitConverter.Int64BitsToDouble(bit);
            doubles[26 + 4 * exponent] = BitConverter.Int64BitsToDouble(2 * bit - 1);
            doubles[27 + 4 * exponent] = -BitConverter.Int64BitsToDouble(2 * bit - 1);
        }
        doubles[232] = BitConverter.UInt64BitsToDouble(0xfff0000000001234UL);
        doubles[233] = BitConverter.UInt64BitsToDouble(0x7ff8000000001234UL);
        float[] specialF = { -0.0f, 0.0f, float.Epsilon, -float.Epsilon, float.MaxValue, float.MinValue,
            float.NegativeInfinity, float.PositiveInfinity, float.NaN, 27 };
        specialF.CopyTo(singles, 8);
        using var a = np.array(doubles);
        using var b = np.array(singles);
        foreach (string slice in new[] { "1:", "2::2", "::-1" })
        {
            using var x = a[slice];
            using var y = b[slice];
            using var dx = np.cbrt(x);
            using var fy = np.cbrt(y);
            int start = slice == "1:" ? 1 : slice == "2::2" ? 2 : n - 1;
            int step = slice == "1:" ? 1 : slice == "2::2" ? 2 : -1;
            var dd = dx.ToArray<double>();
            var ff = fy.ToArray<float>();
            for (int i = 0; i < dd.Length; i++)
            {
                int j = start + i * step;
                Assert.AreEqual(BitConverter.DoubleToInt64Bits(System.Math.Cbrt(doubles[j])),
                    BitConverter.DoubleToInt64Bits(dd[i]));
                Assert.AreEqual(BitConverter.SingleToInt32Bits(MathF.Cbrt(singles[j])),
                    BitConverter.SingleToInt32Bits(ff[i]));
            }
        }
    }

    [TestMethod]
    [DoNotParallelize]
    public unsafe void PowersAndRootsOwnTheirEntireResult()
    {
        int n = (int)(Pool.MaxPoolableBytes / sizeof(double));
        using var a = np.full(n, 4.0);
        Pool.Clear();
        try
        {
            using (var dirty = np.square(a))
                new Span<double>(dirty.Address, n).Fill(-31);
            NDArray view;
            using (var y = np.sqrt(a))
            {
                Assert.IsTrue(y.flags.owndata);
                Assert.AreSame(a.TensorEngine, y.TensorEngine);
                Assert.IsTrue(new ReadOnlySpan<double>(y.Address, n).IndexOfAnyExcept(2.0) < 0);
                view = y["-1:"];
            }
            using (view)
            using (var z = np.reciprocal(a))
            {
                Assert.IsTrue(new ReadOnlySpan<double>(z.Address, n).IndexOfAnyExcept(0.25) < 0);
                Assert.AreEqual(2.0, view.GetAtIndex<double>(0));
            }
        }
        finally
        {
            Pool.Clear();
        }
    }
}
