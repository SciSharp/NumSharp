using System;
using System.Linq;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Fuzz;

[TestClass]
[TestCategory("FuzzMatrix")]
public class FreshPriorityOracleTests
{
    [TestMethod]
    public void UInt64ProductsOnBothSidesOfTheWordBoundary()
    {
        // NumPy 2.5.4, a = np.resize(z, (5, 259)). The reversed
        // and repeated operands both exercise a non-vector tail.
        ulong[] bits = [0, 1, uint.MaxValue, 1UL << 32, (1UL << 32) + 1,
            long.MaxValue, 1UL << 63, ulong.MaxValue];
        using var input = np.array(Enumerable.Range(0, 5 * 259).Select(i => bits[i % 8]).ToArray());
        using var factor = NDArray.Scalar(0x80000001ffffffffUL);
        using var product = np.multiply(input, factor);
        ulong[] scaled = [0, 9223372045444710399, 9223372023969873921, 18446744069414584320,
            9223372041149743103, 18446744065119617025, 9223372036854775808, 9223372028264841217];
        CollectionAssert.AreEqual(Enumerable.Range(0, 5 * 259).Select(i => scaled[i % 8]).ToArray(),
            product.ToArray<ulong>());
        using var a = input.reshape(5, 259);
        using var reverse = a[":,::-1"];
        using var column = a[":,:1"];
        using var repeated = np.broadcast_to(column, new Shape(5, 259));
        using var backward = np.vecdot(reverse, a);
        using var broadcast = np.vecdot(repeated, a);
        CollectionAssert.AreEqual(new ulong[] { 18446743798831644737, 18446744073709551585,
            18446744073709551521, 97, 18446743798831644737 }, backward.ToArray<ulong>());
        CollectionAssert.AreEqual(new ulong[] { 0, 18446743936270598144, 9223372036854775808,
            420906794976, 279172874208 }, broadcast.ToArray<ulong>());
    }

    [TestMethod]
    public void ReversedBooleanBatchesWithPartialMatches()
    {
        using var first = np.array(Enumerable.Range(0, 2 * 5 * 129).Select(i => i % 13 == 0).ToArray());
        using var second = np.array(Enumerable.Range(0, 129 * 17).Select(i => i % 19 == 0).ToArray());
        using var x = first.reshape(2, 5, 129);
        using var a = x["...,::-1"];
        using var b = second.reshape(129, 17);
        using var product = np.matmul(a, b);
        // np.packbits(a @ b, axis=-1).ravel() on NumPy 2.5.4
        byte[] packed = [181, 106, 0, 213, 169, 0, 86, 165, 0, 90, 149, 128, 106, 86, 128,
            169, 90, 128, 165, 106, 128, 149, 171, 0, 86, 173, 0, 90, 181, 0];
        var values = product.ToArray<bool>();
        Assert.AreEqual(170, values.Length);
        for (int i = 0; i < values.Length; i++)
        {
            int col = i % 17;
            Assert.AreEqual((packed[3 * (i / 17) + col / 8] & (128 >> (col % 8))) != 0, values[i]);
        }
        using var vector = np.array(Enumerable.Range(0, 129).Select(i => i % 17 == 0).ToArray());
        using var dot = np.vecdot(a, vector);
        CollectionAssert.AreEqual(new[] { true, false, false, true, true, false, false, true, true, true },
            dot.ToArray<bool>());
    }

    [TestMethod]
    public void FreshVectorStridesAndScalarOwnership()
    {
        // np.empty((0, 3), dtype=np.int64), NumPy 2.4.2 and 2.5.4.
        using var a = np.empty(new Shape(0, 3), np.int64);
        using var flat = a.flatten();
        using var unique = np.unique_values(a);
        Assert.AreEqual(0L, flat.strides[0]);
        Assert.AreEqual(0L, unique.strides[0]);

        using var v = np.arange(8L);
        using var result = np.einsum("i,i->", v, v);
        Assert.AreEqual(140L, (long)result);
        Assert.IsTrue(result.ndim == 0 && result.flags.owndata && !result.flags.writeable);

        // np.cross(x.T.copy().T, [2,0,-1]) for 222 int32 vectors.
        using var data = np.array(Enumerable.Range(0, 666).ToArray());
        using var x = data.reshape(3, 2, 37, 3);
        using var transposed = x.T;
        using var copy = transposed.copy('C');
        using var view = copy.T;
        using var vector = np.array(new[] { 2, 0, -1 });
        using var product = np.cross(view, vector);
        CollectionAssert.AreEqual(new long[] { 888, 444, 12, 4 }, product.strides);
        Assert.IsTrue(product.flags.c_contiguous && product.flags.writeable && !product.flags.owndata);
        CollectionAssert.AreEqual(new[] { -1, 4, -2, -4, 13, -8 }, product.ToArray<int>().Take(6).ToArray());
    }

    [TestMethod]
    public void DivmodRoundoffAndTheDivisorSignOfZero()
    {
        // NumPy 2.5.4 floor_divide and remainder on np.resize(..., 1025).
        double[] a = [1, -1, 2, -2, -0d, -0d, 7, -7, 0];
        double[] b = [.1, .1, .1, .1, 1, -1, -3, 3, -1];
        double[] q = [9, -10, 19, -20, -0d, 0, -3, -3, -0d];
        Check<double>(q, [0.09999999999999995, 5.551115123125783e-17, 0.0999999999999999,
            1.1102230246251565e-16, 0, -0d, -2, 2, -0d]);
        Check<float>(q, [0.09999998658895493, 1.4901161193847656e-08, 0.09999997168779373,
            2.9802322387695312e-08, 0, -0d, -2, 2, -0d]);
        Check<Half>([10, -11, 20, -21, -0d, 0, -3, -3, -0d],
            [0.000244140625, 0.0997314453125, 0.00048828125, 0.0994873046875, 0, -0d, -2, 2, -0d]);

        void Check<T>(double[] quotient, double[] remainder) where T : unmanaged, System.Numerics.IFloatingPointIeee754<T>
        {
            using var x = np.array(Enumerable.Range(0, 1025).Select(i => T.CreateTruncating(a[i % 9])).ToArray());
            using var y = np.array(Enumerable.Range(0, 1025).Select(i => T.CreateTruncating(b[i % 9])).ToArray());
            using var div = np.floor_divide(x, y);
            using var mod = np.mod(x, y);
            var dv = div.ToArray<T>();
            var mv = mod.ToArray<T>();
            for (int i = 0; i < 1025; i++)
            {
                Assert.AreEqual(BitConverter.DoubleToInt64Bits(quotient[i % 9]),
                    BitConverter.DoubleToInt64Bits(double.CreateTruncating(dv[i])));
                Assert.AreEqual(BitConverter.DoubleToInt64Bits(remainder[i % 9]),
                    BitConverter.DoubleToInt64Bits(double.CreateTruncating(mv[i])));
            }
        }
    }

    [TestMethod]
    public void Float32NaturalLogAtTheReductionBoundary()
    {
        // np.log(np.resize(bits.view(np.float32), 1025)).view(np.uint32)
        // NumPy 2.4.2 and 2.5.4 gave the same result at every position.
        uint[] bits = [0x00800000, 0x3f3504f3, 0x3f3504f4, 0x3fb504f3,
            0x3fb504f4, 0x3f800000, 0x40000000, 0x7f7fffff];
        uint[] expected = [3266227280, 3199300120, 3199300117, 1051816472,
            1051816475, 0, 1060205080, 1118925336];
        using var x = np.array(Enumerable.Range(0, 1025).Select(i =>
            BitConverter.UInt32BitsToSingle(bits[i % 8])).ToArray());
        using var result = np.log(x);
        var values = result.ToArray<float>();
        Assert.AreEqual(1025, values.Length);
        for (int i = 0; i < values.Length; i++)
            Assert.AreEqual(expected[i % 8], BitConverter.SingleToUInt32Bits(values[i]));
    }

    [TestMethod]
    public void ReversedVectorContractionsKeepInt16Wraparound()
    {
        // NumPy 2.4.2 and 2.5.4, vecdot(a, v) and matvec(a, v).
        using var x = np.array(Enumerable.Range(1, 1295).Select(i => (short)i).ToArray());
        using var y = np.array(Enumerable.Range(0, 258).Select(i => (short)i).ToArray());
        using var matrix = x.reshape(5, 259);
        using var a = matrix["::-1,1:"];
        using var v = y["::-1"];
        using var row = np.vecdot(a, v);
        using var product = np.matvec(a, v);
        short[] expected = [17422, 16011, 14600, 13189, 11778];
        CollectionAssert.AreEqual(expected, row.ToArray<short>());
        CollectionAssert.AreEqual(expected, product.ToArray<short>());
    }

    [TestMethod]
    public void InverseReductionsAroundTheLogarithmSwitch()
    {
        // NumPy 2.4.2 on np.resize(points, 1025). Allow the scalar
        // library's last-bit difference on a different host.
        using var unit = Input([-0d, 0d, -.5, .5, .9999999, -.75, .87, -.9545]);
        using var wide = Input([1d, 1.0000000000000002, 1.12, 2d, 2.000001907259054, 2.000001907348633, 3.5, 4.125]);
        using var angles = Input([.5, 4.776298558612493, -1.57079623, System.Math.PI / 2,
            -System.Math.PI / 8, 7.9, -0d, 2.799]);
        Check(np.tan(angles), [0.5463024898437905, -15.62579786567421, -10331123.17991592,
            1.633123935319537e+16, -0.41421356237309503, -21.71511268125451, -0d, -0.3566566340998556]);
        Check(np.arccos(unit), [1.5707963267948966, 1.5707963267948966, 2.0943951023931957, 1.0471975511965979,
            0.00044721359910904126, 2.4188584057763776, 0.5155940062460905, 2.8387749182842867]);
        Check(np.arctan(unit), [-0d, 0d, -0.4636476090008061, 0.4636476090008061, 0.7853981133974458,
            -0.6435011087932844, 0.7159911144163003, -0.7621227562632377]);
        Check(np.arctanh(unit), [-0d, 0d, -0.5493061443340549, 0.5493061443340549, 8.40562139102231,
            -0.9729550745276566, 1.3330796296965248, -1.8800886796380525]);
        Check(np.arccosh(wide), [0d, 2.1073424255447017e-08, 0.4851267022543902, 1.3169578969248166,
            1.3169589980806446, 1.3169589981323633, 1.9248473002384139, 2.0951860252985175]);
        Check(np.arcsinh(wide), [0.881373587019543, 0.8813735870195432, 0.9637336843250321, 1.4436354751788103,
            1.4436363281306641, 1.443636328170725, 1.9657204716496515, 2.124591960432087]);

        static NDArray Input(double[] points) => np.array(Enumerable.Range(0, 1025).Select(i => points[i % 8]).ToArray());
        static void Check(NDArray a, double[] reference)
        {
            using (a)
            {
                Assert.AreEqual(NPTypeCode.Double, a.typecode);
                var actual = a.ToArray<double>();
                Assert.AreEqual(1025, actual.Length);
                for (int i = 0; i < actual.Length; i++)
                {
                    double x = reference[i % 8];
                    if (x == 0)
                        Assert.AreEqual(BitConverter.DoubleToInt64Bits(x), BitConverter.DoubleToInt64Bits(actual[i]));
                    else if (!(actual[i] >= System.Math.BitDecrement(x) && actual[i] <= System.Math.BitIncrement(x)))
                        Assert.Fail($"Lane {i} expected {x:R}, got {actual[i]:R}");
                }
            }
        }
    }

    [TestMethod]
    public void SignedSetSpansBothEndsOfTheDtype()
    {
        Check<sbyte>([sbyte.MinValue, -127, -1, 0, 1, 126, sbyte.MaxValue]);
        Check<short>([short.MinValue, -32767, -1, 0, 1, 32766, short.MaxValue]);
        Check<int>([int.MinValue, int.MinValue + 1, -1, 0, 1, int.MaxValue - 1, int.MaxValue]);
        Check<long>([long.MinValue, long.MinValue + 1, -1, 0, 1, long.MaxValue - 1, long.MaxValue]);

        static void Check<T>(T[] points) where T : unmanaged
        {
            // np.isin(np.resize(points, 16384), np.resize(points[[0,2,6]], 257))
            bool[] mask = [true, false, true, false, false, false, true];
            T[] keys = [points[0], points[2], points[6]];
            T[] data = new T[32768];
            for (int i = 0; i < 16384; i++) data[2 * i + 1] = points[i % 7];
            using var root = np.array(data);
            using var a = root["1::2"];
            using var b = np.array(Enumerable.Range(0, 257).Select(i => keys[i % 3]).ToArray());
            foreach (var kind in new[] { null, "sort" })
            foreach (bool invert in new[] { false, true })
            {
                using var result = np.isin(a, b, kind: kind, invert: invert);
                Assert.AreEqual(NPTypeCode.Boolean, result.typecode);
                CollectionAssert.AreEqual(Enumerable.Range(0, 16384).Select(i => mask[i % 7] ^ invert).ToArray(),
                    result.ToArray<bool>());
            }
        }
    }

    [TestMethod]
    public void CompactCountsAndStablePermutationOnReversedInput()
    {
        // a = np.resize(np.array([-5,3,3,1,-1,0,5], 'i4'), 1031)[::-1]
        // np.unique_counts(a), np.argsort(a, stable=True), np.column_stack((a, a[::-1]))
        int[] points = [-5, 3, 3, 1, -1, 0, 5];
        using var flat = np.array(Enumerable.Range(0, 1031).Select(i => points[i % 7]).ToArray());
        using var a = flat["::-1"];
        var result = np.unique_counts(a);
        using var values = result.values;
        using var counts = result.counts;
        CollectionAssert.AreEqual(new[] { -5, -1, 0, 1, 3, 5 }, values.ToArray<int>());
        CollectionAssert.AreEqual(new long[] { 148, 147, 147, 147, 295, 147 }, counts.ToArray<long>());
        using var indices = np.argsort(a, stable: true);
        var sorted = indices.ToArray<long>();
        int[] sample = [0, 1, 146, 147, 148, 513, 1029, 1030];
        CollectionAssert.AreEqual(new long[] { 1, 8, 1023, 1030, 4, 502, 1017, 1024 },
            sample.Select(i => sorted[i]).ToArray());
        using var dense = a.copy();
        using var joined = np.column_stack(dense, flat);
        var data = joined.ToArray<int>();
        CollectionAssert.AreEqual(new[] { 3, -5, -5, 3, 5, 3, -5, 3 }, data.Take(6).Concat(data.TakeLast(2)).ToArray());
    }

    [TestMethod]
    public void StableFloatSortWithManyEqualPrefixes()
    {
        // a = np.resize(np.array([2.,3.,1.,1.+2**-52,-0.,0.,np.nan]), 2053)
        // np.argsort(a, stable=True), np.unique_counts(a).counts[:6]
        double[] points = [2, 3, 1, Math.BitIncrement(1), -0d, 0d, double.NaN];
        using var a = np.array(Enumerable.Range(0, 2053).Select(i => points[i % 7]).ToArray());
        using var indices = np.argsort(a, stable: true);
        var order = indices.ToArray<long>();
        int[] sample = [0, 1, 584, 586, 587, 1200, 2051, 2052];
        CollectionAssert.AreEqual(new long[] { 4, 5, 2048, 2, 9, 196, 2043, 2050 },
            sample.Select(i => order[i]).ToArray());
        var result = np.unique_counts(a);
        using var values = result.values;
        using var counts = result.counts;
        CollectionAssert.AreEqual(new long[] { 586, 293, 293, 294, 294, 1 }, counts.ToArray<long>().Take(6).ToArray());
    }
}
