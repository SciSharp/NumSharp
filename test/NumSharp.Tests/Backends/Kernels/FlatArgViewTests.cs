using System;
using System.Linq;
using System.Numerics;
using NumSharp.Backends;

namespace NumSharp.Tests.Backends.Kernels;

[TestClass]
public class FlatArgViewTests
{
    private static readonly NPTypeCode[] Types =
    {
        NPTypeCode.Boolean, NPTypeCode.Byte, NPTypeCode.SByte, NPTypeCode.Int16, NPTypeCode.UInt16,
        NPTypeCode.Int32, NPTypeCode.UInt32, NPTypeCode.Int64, NPTypeCode.UInt64, NPTypeCode.Char,
        NPTypeCode.Half, NPTypeCode.Single, NPTypeCode.Double, NPTypeCode.Decimal, NPTypeCode.Complex
    };

    private static void Check(NDArray a, long max, long min, bool compareOld = true)
    {
        Assert.IsFalse(a.Shape.IsContiguous);
        long before = DefaultEngine.FlatArgViewRuns;
        Assert.AreEqual(max, np.argmax(a), $"argmax {a.typecode}");
        Assert.AreEqual(min, np.argmin(a), $"argmin {a.typecode}");
        bool incremental = a.typecode == NPTypeCode.Decimal && a.size >= 512 && !a.Shape.IsBroadcasted;
        long expectedRuns = before + (incremental ? 0 : 2);
        Assert.AreEqual(expectedRuns, DefaultEngine.FlatArgViewRuns, $"view dispatch {a.typecode}");
        if (!compareOld) return;
        try
        {
            DefaultEngine.DisableFlatArgView = true;
            Assert.AreEqual(max, np.argmax(a), $"old argmax {a.typecode}");
            Assert.AreEqual(min, np.argmin(a), $"old argmin {a.typecode}");
        }
        finally { DefaultEngine.DisableFlatArgView = false; }
        Assert.AreEqual(expectedRuns, DefaultEngine.FlatArgViewRuns);
    }

    [TestMethod]
    public void FirstInLogicalCOrderAcrossAllStorageTypes()
    {
        // NumPy 2.5.4. Boolean casting collapses every positive value to True.
        using var source = np.array(new[,] { { 1, 0, 0, 3 }, { 3, 2, 1, 1 }, { 1, 0, 3, 1 } });
        foreach (var type in Types)
        {
            using var a = source.astype(type);
            var bytes = a.tobytes();
            a.setflags(write: false);
            using var t = a.T;
            using var rev = a[":,::-1"];
            using var step = a["::-1,::2"];
            using var first = a[":,:1"];
            using var column = np.broadcast_to(first, new Shape(3, 4097));
            using var top = a[":1,:"];
            using var row = np.broadcast_to(top, new Shape(31, 4));
            bool boolean = type == NPTypeCode.Boolean;
            Check(t, boolean ? 0 : 1, 3);
            Check(rev, 0, 1);
            Check(step, boolean ? 0 : 1, 5);
            Check(column, boolean ? 0 : 4097, 0);
            Check(row, boolean ? 0 : 3, 1);
            CollectionAssert.AreEqual(bytes, a.tobytes());
            Assert.IsFalse(a.Shape.IsWriteable);
        }
    }

    [TestMethod]
    public void SteppedRowsEndAtTheAllocationBoundary()
    {
        // Every 2nd sample. The unused slots hold larger values, so over-reading a gap is observable.
        foreach (var type in Types)
        {
            int tile = 16384 / type.SizeOf();
            foreach (int n in new[] { 2, 15, 31, 32, 33, 63, 64, 65, tile - 1, tile, tile + 1, tile * 2 + 3 })
            {
                var data = new byte[2 * n - 1];
                for (int i = 1; i < data.Length; i += 2) data[i] = 7;
                data[^1] = 1;
                using var raw = np.array(data);
                using var a = raw.astype(type);
                using var stepped = a["::2"];
                using var backwards = a["::-2"];
                Check(stepped, n - 1, 0);
                Check(backwards, 0, 1);
            }
        }
    }

    [TestMethod]
    public void BroadcastAxesKeepTheirOriginalIndexMultipliers()
    {
        using var data = np.array(new[] { 3, 1, 3, 5, 0, 4 });
        using var parent = data.reshape(2, 1, 3);
        using var a = np.broadcast_to(parent, new Shape(2, 33, 3));
        using var reverse = a["::-1,:,::-1"];
        using var permuted = np.transpose(a, new[] { 1, 2, 0 });
        Check(a, 99, 100);
        Check(reverse, 2, 1);
        Check(permuted, 1, 3);
        using var result = np.argmax(a, keepdims: true);
        CollectionAssert.AreEqual(new long[] { 1, 1, 1 }, result.shape);
        Assert.AreEqual(NPTypeCode.Int64, result.typecode);
        Assert.AreEqual(99L, result.GetAtIndex<long>(0));
        // NumPy ravel_multi_index((1,0,k), (2,2147483651,3)). Six stored elements.
        using var huge = np.broadcast_to(parent, new Shape(2L, 2147483651L, 3L));
        Check(huge, 6442450953L, 6442450954L, compareOld: false);
        using var scalar = NDArray.Scalar(4);
        using var all = np.broadcast_to(scalar, new Shape(65537, 65537));
        Check(all, 0, 0, compareOld: false);
    }

    [TestMethod]
    public void CrossTileNaNsAndSignedZerosPreserveFirstPosition()
    {
        foreach (var type in new[] { NPTypeCode.Half, NPTypeCode.Single, NPTypeCode.Double })
        {
            int tile = 16384 / type.SizeOf();
            var data = new double[2 * (tile + 3) - 1];
            data[0] = -0.0;
            using var zeros = np.array(data);
            using var cast = zeros.astype(type);
            using var step = cast["::2"];
            Check(step, 0, 0);
            data[0] = double.PositiveInfinity;
            data[2] = double.NegativeInfinity;
            data[2 * tile] = data[2 * tile + 2] = double.NaN;
            using var raw = np.array(data);
            using var a = raw.astype(type);
            using var view = a["::2"];
            Check(view, tile, tile);
        }
    }

    [TestMethod]
    public void RawBooleanBytesAndUnsignedExtremes()
    {
        using var bits = np.array(new byte[] { 0, 2, 128, 0, 255 });
        using var flags = bits.view(np.bool_);
        using var reversed = flags["::-1"];
        // 0xff is already true. A larger raw byte must never displace the first nonzero byte.
        Check(reversed, 0, 1, compareOld: false);
        using var raw = np.array(new ulong[,] { { ulong.MaxValue - 1, 0, ulong.MaxValue, 0 },
                                                { ulong.MaxValue, 4, ulong.MaxValue - 2, 4 } });
        using var view = raw[":,::-1"];
        Check(view, 1, 0);
        using var line = raw["0,::-1"];
        Check(line, 1, 0);
    }

    [TestMethod]
    public void Int32ColumnMaxIgnoresPaddingAndOverlappingRows()
    {
        // Physical columns start with a poison value. The last logical sample
        // is also the last element of the allocation, including partial blocks.
        foreach (int rows in new[] { 15, 16, 17, 23, 24, 25, 31, 32, 33, 65 })
        foreach (int n in new[] { 15, 16, 17, 31, 32, 33, 127, 256, 257, 1023, 1024, 1025 })
        {
            int pitch = rows + 1;
            var values = Enumerable.Repeat(int.MinValue, pitch * n).ToArray();
            for (int i = 0; i < values.Length; i += pitch) values[i] = int.MaxValue;
            using var storage = np.array(values);
            using var padded = storage.reshape(n, pitch);
            using var columns = padded[":,1:"];
            using var a = columns.T;
            Check(a, 0, 0);
            storage.SetAtIndex(7, values.Length - 1);
            Check(a, rows * n - 1, 0);
            storage.SetAtIndex(int.MinValue, values.Length - 1);
            a.setflags(write: false);
            using var outer = a["::-1,:"];
            using var inner = a[":,::-1"];
            using var both = a["::-1,::-1"];
            foreach (int high in new[] { 7, int.MaxValue })
            {
                // a[1,-1] = a[2,0] = a[-2,1] = a[-3,-1] = high
                storage.SetAtIndex(high, (n - 1) * pitch + 2);
                storage.SetAtIndex(high, 3);
                storage.SetAtIndex(high, pitch + rows - 1);
                storage.SetAtIndex(high, (n - 1) * pitch + rows - 2);
                Check(a, 2 * n - 1, 0);
                Check(outer, n + 1, 0);
                Check(inner, n, 0);
                Check(both, 2 * n - 2, 0);
            }
        }
    }

    [TestMethod]
    public void UInt32ZeroSearchIgnoresRowPadding()
    {
        // NumPy 2.5.4. p[:, 1:] ends at the last element of p.
        foreach (int n in new[] { 31, 32, 33, 63, 64, 65, 127, 256, 257, 1024, 1025 })
        {
            const int rows = 9;
            int pitch = n + 1;
            var values = Enumerable.Repeat(uint.MaxValue, rows * pitch).ToArray();
            for (int i = 0; i < values.Length; i += pitch) values[i] = 0;
            using var raw = np.array(values);
            using var padded = raw.reshape(rows, pitch);
            using var a = padded[":,1:"];
            raw.SetAtIndex(1u, 1);
            Check(a, 1, 0);
            raw.SetAtIndex(uint.MaxValue, 1);
            raw.SetAtIndex(0u, values.Length - 1);
            Check(a, 0, rows * n - 1);
            raw.SetAtIndex(0u, 3 * pitch - 1);
            raw.SetAtIndex(0u, 3 * pitch + 1);
            a.setflags(write: false);
            using var backward = a["::-1,:"];
            Check(a, 0, 3 * n - 1);
            Check(backward, 0, n - 1);
        }
    }

    [TestMethod]
    public void Int8ColumnBlocksResolveTiesInLogicalOrder()
    {
        // Exercise the overlapping last block and both signs of the row stride.
        foreach (int rows in new[] { 63, 64, 65, 95, 96, 97, 127, 129, 546 })
        foreach (int n in new[] { 2, 3, 4, 15, 31, 33, 65 })
        {
            using var storage = np.array(Enumerable.Repeat((sbyte)37, rows * n).ToArray());
            using var columns = storage.reshape(n, rows);
            using var f = columns.T;
            storage.SetAtIndex(sbyte.MinValue, rows * n - 1);
            Check(f, 0, rows * n - 1);
            storage.SetAtIndex((sbyte)37, rows * n - 1);
            using var outer = f["::-1,:"];
            using var both = f["::-1,::-1"];
            foreach (sbyte value in new sbyte[] { -127, -128 })
            {
                storage.SetAtIndex(value, (n - 1) * rows + 1);
                storage.SetAtIndex(value, 2);
                Check(f, 0, 2 * n - 1);
                Check(outer, 0, (rows - 3) * n);
                Check(both, 0, (rows - 2) * n - 1);
            }
        }
    }

    [TestMethod]
    public void IntegerMatrixBlocksEndAtTheAllocationBoundary()
    {
        // NumPy 2.5.4. Unused slots beat the actual maxima. A gap
        // must never win, even when the last vector overlaps the first.
        const int rows = 67;
        foreach (var type in Types.Where(t => t is not (NPTypeCode.Boolean or NPTypeCode.Half
                     or NPTypeCode.Single or NPTypeCode.Double or NPTypeCode.Decimal or NPTypeCode.Complex)))
        {
            int lanes = 32 / type.SizeOf();
            foreach (int n in new[] { 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, lanes - 1, lanes, lanes + 1,
                                      2 * lanes - 1, 2 * lanes, 2 * lanes + 1, 63, 64, 65, 511, 512, 513,
                                      1023, 1024, 1025 }.Distinct())
            foreach (int step in new[] { 2, 3 })
            {
                int pitch = step * (n - 1) + 1;
                var values = new byte[rows * pitch];
                for (int i = 0; i < values.Length; i++)
                    values[i] = i % pitch % step == 0 ? (byte)3 : (byte)11;
                values[2 * pitch - 1] = values[2 * pitch] = 9;
                values[4 * pitch - 1] = values[4 * pitch] = 0;
                using var raw = np.array(values);
                using var typed = raw.astype(type);
                using var matrix = typed.reshape(rows, pitch);
                using var forward = matrix[$":,::{step}"];
                using var backward = matrix[$":,::-{step}"];
                Check(forward, 2 * n - 1, 4 * n - 1);
                Check(backward, n, 3 * n);
            }
        }
    }

    [TestMethod]
    public void IntegerMatrixCornerBoundsKeepTheEarlierTie()
    {
        Test<sbyte>();
        Test<byte>();
        Test<short>();
        Test<ushort>();
        Test<int>();
        Test<uint>();
        Test<long>();
        Test<ulong>();

        static void Test<T>() where T : unmanaged, IBinaryInteger<T>, IMinMaxValue<T>
        {
            const int rows = 67, n = 33, pitch = 2 * n - 1;
            var values = Enumerable.Repeat(T.CreateChecked(3), rows * pitch).ToArray();
            values[pitch - 1] = values[^1] = T.MaxValue;
            values[2 * pitch - 1] = values[^pitch] = T.MinValue;
            using var raw = np.array(values);
            using var matrix = raw.reshape(rows, pitch);
            using var step = matrix[":,::2"];
            using var back = matrix[":,::-2"];
            Check(step, n - 1, 2 * n - 1);
            Check(back, 0, n);
        }
    }

    [TestMethod]
    public void IntegerBlocksIgnoreGapsAndKeepEarlierEndpointTies()
    {
        foreach (int n in new[] { 16, 17, 18, 19, 32, 33, 34, 35, 63, 64, 65, 66, 67, 129, 4099 })
        {
            Test<long>(n);
            Test<ulong>(n);
        }

        static void Test<T>(int n) where T : unmanaged, IBinaryInteger<T>, IMinMaxValue<T>
        {
            var data = new T[2 * n - 1];
            for (int i = 0; i < data.Length; i++)
                data[i] = i % 2 == 0 ? T.CreateChecked(2) : i % 4 == 1 ? T.MaxValue : T.MinValue;
            data[0] = T.CreateChecked(3);
            data[6] = data[^1] = T.MaxValue;
            data[2] = data[^3] = T.MinValue;
            using (var a = np.array(data))
            {
                using var step = a["::2"];
                using var back = a["::-2"];
                Check(step, 3, 1);
                Check(back, 0, 1);
            }
            // The penultimate representable value must not displace the true final maximum.
            data[6] = T.MaxValue - T.One;
            using (var a = np.array(data))
            {
                using var step = a["::2"];
                Check(step, n - 1, 1);
            }
            data[^3] = T.MinValue + T.One;
            data[^1] = T.MinValue;
            using (var a = np.array(data))
            {
                using var step = a["::2"];
                Check(step, 3, 1);
            }
        }
    }

    [TestMethod]
    public void ComplexPairsPreserveImaginaryTiesAndTailNaNs()
    {
        foreach (int n in new[] { 2, 3, 7, 15, 31, 32, 33, 48, 63, 64 })
        {
            var values = Enumerable.Repeat(Complex.One, 17 * (2 * n - 1)).ToArray();
            values[0] = new Complex(-0.0, 0);
            values[^1] = new Complex(9, -1);
            values[2 * n + 1] = new Complex(9, 2);
            using (var a = np.array(values))
            using (var m = a.reshape(17, 2 * n - 1))
            using (var x = m[":,::2"])
                Check(x, n + 1, 0);

            // A strictly losing real part cannot hide an imaginary NaN, including
            // in the unpaired final sample of an odd row.
            values[4 * (2 * n - 1) - 1] = new Complex(double.NegativeInfinity, double.NaN);
            using var raw = np.array(values);
            using var matrix = raw.reshape(17, 2 * n - 1);
            using var view = matrix[":,::2"];
            Check(view, 4 * n - 1, 4 * n - 1);
        }
    }

    [TestMethod]
    public void ComplexLexicographicOrderAndEitherNaNComponent()
    {
        using var z = np.array(new[,] { { new Complex(4, 0), new Complex(1, 2), new Complex(1, 5) },
                                        { Complex.Zero, new Complex(4, 6), new Complex(4, 5) } });
        using var rev = z[":,::-1"];
        Check(rev, 4, 5);
        var values = new Complex[2 * (1024 + 5) - 1];
        values[0] = new Complex(4, 0);
        values[2048] = new Complex(double.PositiveInfinity, double.NaN);
        values[2050] = new Complex(double.NaN, 9);
        using var raw = np.array(values);
        using var step = raw["::2"];
        Check(step, 1024, 1024);
    }

    [TestMethod]
    public void ConstantComplexRowsAndAnOddTail()
    {
        var values = Enumerable.Repeat(new Complex(2, 3), 2 * 258).ToArray();
        foreach (bool nan in new[] { false, true })
        {
            values[^1] = new Complex(2, nan ? double.NaN : 4);
            using var a = np.array(values);
            using var matrix = a.reshape(2, 258);
            using var view = matrix[":,1:"];
            Check(view, 513, nan ? 513 : 0);
        }
    }

    [TestMethod]
    public void DecimalScaleAndNegativeValues()
    {
        var values = Enumerable.Repeat(-2m, 3 * 129).ToArray();
        values[128] = values[130] = -1.00m;
        values[^1] = decimal.MinValue;
        using var a = np.array(values);
        using var matrix = a.reshape(3, 129);
        using var view = matrix[":,1:"];
        Check(view, 127, 383);
        using var range = np.arange(3 * 513);
        using var decimals = range.astype(NPTypeCode.Decimal);
        using var big = decimals.reshape(3, 513);
        using var step = big[":,::2"];
        Check(step, 770, 0);
    }

    [TestMethod]
    public void OutputShapeNarrowingAndRejectedDestinations()
    {
        using var a = np.arange(600);
        using var matrix = a.reshape(2, 300);
        using var rev = matrix[":,::-1"];
        using var storage = np.zeros(new Shape(1, 3), NPTypeCode.SByte);
        using var target = storage[":,1:2"];
        Assert.AreSame(target, np.argmax(rev, @out: target, keepdims: true));
        CollectionAssert.AreEqual(new sbyte[] { 0, 44, 0 }, storage.ToArray<sbyte>());
        using var wrong = np.zeros(new Shape(1), NPTypeCode.Int64);
        var error = Assert.ThrowsException<ValueError>(() => np.argmin(rev, @out: wrong));
        Assert.AreEqual("output array does not match result of np.argmin.", error.Message);
        Assert.AreEqual(299L, np.argmin(rev));
    }

    [TestMethod]
    public void RankLimitAndZeroStrideRankOne()
    {
        using var a = np.array(new[] { 2, 0, 5, 4 });
        foreach (int rank in new[] { 64, 65 })
        {
            long[] shape = Enumerable.Repeat(1L, rank).ToArray();
            shape[0] = 3;
            shape[^1] = 4;
            using var view = np.broadcast_to(a, new Shape(shape));
            long start = DefaultEngine.FlatArgViewRuns;
            Assert.AreEqual(2L, np.argmax(view));
            Assert.AreEqual(1L, np.argmin(view));
            Assert.AreEqual(start + (rank == 64 ? 2 : 0), DefaultEngine.FlatArgViewRuns);
        }
        using var constant = NDArray.Scalar(1L);
        using var v = np.broadcast_to(constant, new Shape(2147483651L));
        Check(v, 0, 0, compareOld: false);
    }

    [TestMethod]
    public void ContiguousAndExplicitAxisKeepTheirOwnDispatch()
    {
        using var a = np.arange(91);
        using var matrix = a.reshape(7, 13);
        using var view = matrix["::-1,::-3"];
        Check(view, 0, 34);
        long before = DefaultEngine.FlatArgViewRuns;
        Assert.AreEqual(90L, np.argmax(matrix));
        using var byAxis = np.argmin(view, axis: 1);
        CollectionAssert.AreEqual(Enumerable.Repeat(4L, 7).ToArray(), byAxis.ToArray<long>());
        Assert.AreEqual(before, DefaultEngine.FlatArgViewRuns);
    }
}
