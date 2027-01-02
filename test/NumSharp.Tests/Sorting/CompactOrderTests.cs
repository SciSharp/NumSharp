using System;
using System.Linq;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Sorting;

[TestClass]
public class CompactOrderTests
{
    [TestMethod]
    public void CountsFoldRepeatedAxesAndReadSteppedHigherRankViews()
    {
        // np.unique_counts on the views of (np.arange(4*3*2*257) % 57 - 49).reshape(4,3,2,257)
        var data = Enumerable.Range(0, 4 * 3 * 2 * 257).Select(i => i % 57 - 49).ToArray();
        using var root = np.array(data);
        using var x = root.reshape(4, 3, 2, 257);
        using var slice = x["1:2,:,:,:1"];
        using var repeated = np.broadcast_to(slice, new Shape(5, 3, 2, 129));
        var (keys, counts) = np.unique_counts(repeated);
        using (keys)
        using (counts)
        {
            CollectionAssert.AreEqual(new[] { -46, -45, -44, -17, -16, -15 }, keys.ToArray<int>());
            CollectionAssert.AreEqual(Enumerable.Repeat(645L, 6).ToArray(), counts.ToArray<long>());
        }

        using var reversed = x["::-1,:,1:,::2"];
        var (unique, freq) = np.unique_counts(reversed);
        using (unique)
        using (freq)
        {
            CollectionAssert.AreEqual(Enumerable.Range(-49, 57).ToArray(), unique.ToArray<int>());
            var expected = new long[57];
            for (int row = 1; row < 24; row += 2)
            for (int j = 0; j < 257; j += 2) expected[(row * 257 + j) % 57]++;
            CollectionAssert.AreEqual(expected, freq.ToArray<long>());
        }
    }

    private static void Check<T>(T[] data) where T : unmanaged, IComparable<T>
    {
        // The view ends at the last item of its allocation. Values between
        // adjacent view elements must never enter the histogram.
        var storage = new T[2 * data.Length];
        for (int i = 0; i < data.Length; i++) storage[i * 2 + 1] = data[i];
        using var root = np.array((T[])storage.Clone());
        using var view = root["1::2"];
        view.setflags(write: false);
        using var order = np.argsort(view, stable: true);
        var sorted = Enumerable.Range(0, data.Length).OrderBy(i => data[i]).Select(i => (long)i).ToArray();
        CollectionAssert.AreEqual(sorted, order.ToArray<long>());
        var groups = data.GroupBy(x => x).OrderBy(g => g.Key).ToArray();
        var result = np.unique_counts(view);
        using var values = result.values;
        using var counts = result.counts;
        Assert.AreEqual(view.typecode, values.typecode);
        Assert.AreEqual(NPTypeCode.Int64, counts.typecode);
        CollectionAssert.AreEqual(groups.Select(g => g.Key).ToArray(), values.ToArray<T>());
        CollectionAssert.AreEqual(groups.Select(g => g.LongCount()).ToArray(), counts.ToArray<long>());
        using var reverse = view["::-1"];
        using var flat = np.argsort(reverse, axis: null, stable: true);
        var reversed = Enumerable.Reverse(data).ToArray();
        CollectionAssert.AreEqual(Enumerable.Range(0, data.Length).OrderBy(i => reversed[i])
            .Select(i => (long)i).ToArray(), flat.ToArray<long>());
        CollectionAssert.AreEqual(storage, root.ToArray<T>());
    }

    [TestMethod]
    public void DirectCountsAtIntegerBoundariesAndWithALateMiss()
    {
        foreach (int n in new[] { 255, 256, 257, 511, 512, 513, 1031 })
        {
            int[] a = Enumerable.Range(0, n).Select(i => (i * 257 % 103) - 51).ToArray();
            Check(a.Select(x => (byte)(x + 55)).ToArray());
            Check(a.Select(x => (sbyte)x).ToArray());
            Check(a.Select(x => (short)(short.MinValue + x + 51)).ToArray());
            Check(a.Select(x => (ushort)(ushort.MaxValue + x - 51)).ToArray());
            Check(a);
            Check(a.Select(x => (uint)(x + 51)).ToArray());
            Check(a.Select(x => long.MinValue + (x + 51L)).ToArray());
            Check(a.Select(x => ulong.MaxValue - (ulong)(51 - x)).ToArray());
            var tail = a.Select(x => (long)x).ToArray();
            tail[^1] = long.MinValue;
            Check(tail);
        }
    }

    [TestMethod]
    public void WideIntegerValuedFloatsFractionsAndDenseTies()
    {
        double[] input = Enumerable.Range(0, 8193).Select(i => (double)(i * 29 % 4099)).ToArray();
        Check(input);
        Check(input.Select(x => (float)x).ToArray());
        input[^1] = 0.125;
        Check(input);
        input[^1] = 2147483648d;
        Check(input);
        input[^1] = -2147483648d;
        Check(input);
        // The first three high words are distinct. Later ties span an
        // entire prefix, including lengths just above the repair limit.
        for (int n = 23; n <= 25; n++)
        {
            for (int j = 0; j < n; j++)
                input[j + 100] = BitConverter.Int64BitsToDouble(0x3ff0000000000000 + (n - j) % 7);
            Check(input);
        }
    }

    [TestMethod]
    public void PackedFloatIndicesKeepZeroAndNaNTiesInInputOrder()
    {
        var x = Enumerable.Range(0, 4099).Select(i => (double)(i * 2027 % 4099)).ToArray();
        x[19] = -0.0;
        x[24] = double.NaN;
        x[128] = BitConverter.Int64BitsToDouble(0x7ff8000000001234);
        x[^1] = double.NegativeInfinity;
        var expected = Enumerable.Range(0, x.Length).OrderBy(i => double.IsNaN(x[i]))
            .ThenBy(i => x[i]).Select(i => (long)i).ToArray();
        using var a = np.array((double[])x.Clone());
        using var b = np.array(x.Select(t => (float)t).ToArray());
        using var da = np.argsort(a, stable: true);
        using var db = np.argsort(b, stable: true);
        CollectionAssert.AreEqual(expected, da.ToArray<long>());
        CollectionAssert.AreEqual(expected, db.ToArray<long>());
        using var unique = np.unique_values(a);
        var u = unique.ToArray<double>();
        Assert.AreEqual(long.MinValue, BitConverter.DoubleToInt64Bits(u[1]));
        Assert.IsTrue(double.IsNaN(u[^1]) && double.IsNaN(u[^2]));
    }

    [TestMethod]
    public void ReversedColumnsAndBroadcastCounts()
    {
        const int n = 2051;
        int[] x = Enumerable.Range(0, n * 3).Select(i => i * 79 % 257).ToArray();
        using var a = np.array((int[])x.Clone());
        using var matrix = a.reshape(n, 3);
        using var rev = matrix["::-1,::-1"];
        using var order = np.argsort(rev, axis: 0, stable: true);
        var ids = order.ToArray<long>();
        for (int j = 0; j < 3; j++)
        {
            var expected = Enumerable.Range(0, n).OrderBy(i => x[x.Length - 1 - i * 3 - j]).ToArray();
            for (int i = 0; i < n; i++) Assert.AreEqual((long)expected[i], ids[3 * i + j]);
        }
        using var line = rev[":,1:2"];
        using var repeated = np.broadcast_to(line, new Shape(n, 7));
        var result = np.unique_counts(repeated);
        using var values = result.values;
        using var counts = result.counts;
        var groups = Enumerable.Range(0, n).GroupBy(i => x[i * 3 + 1]).OrderBy(g => g.Key).ToArray();
        CollectionAssert.AreEqual(groups.Select(g => g.Key).ToArray(), values.ToArray<int>());
        CollectionAssert.AreEqual(groups.Select(g => g.LongCount() * 7).ToArray(), counts.ToArray<long>());
    }
}
