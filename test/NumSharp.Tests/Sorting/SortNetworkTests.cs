using System;
using System.Linq;
using System.Runtime.InteropServices;

namespace NumSharp.Tests.Sorting;

[TestClass]
public class SortNetworkTests
{
    private static void Check<T>(T[] source) where T : unmanaged
    {
        // Independent ascending order. Inputs to this helper have no NaNs.
        var expected = source.OrderBy(v => v).ToArray();
        using var owner = np.array(source);
        using var sorted = np.sort(owner);
        using var descending = np.sort(owner, descending: true);
        CollectionAssert.AreEqual(MemoryMarshal.AsBytes(expected.AsSpan()).ToArray(), sorted.tobytes());
        CollectionAssert.AreEqual(Enumerable.Reverse(expected).ToArray(), descending.ToArray<T>());
        CollectionAssert.AreEqual(source, owner.ToArray<T>());
        owner.sort(stable: true);
        CollectionAssert.AreEqual(MemoryMarshal.AsBytes(expected.AsSpan()).ToArray(), owner.tobytes());
    }

    [TestMethod]
    public void RandomRowsAndSentinelsAtTheLastElement()
    {
        var random = new System.Random(426);
        for (int n = 7; n <= 65; n++)
        {
            int[] a = Enumerable.Range(0, n).Select(i => random.Next(-31000, 31000)).ToArray();
            a[1] = int.MinValue;
            a[n - 1] = int.MaxValue;
            Check(a);
            Check(a.Select(v => unchecked((ushort)v)).ToArray());
            Check(a.Select(v => unchecked((uint)v)).ToArray());
            Check(a.Select(v => (float)v).ToArray());
            double[] values = a.Select(v => (double)v).ToArray();
            values[n / 2] = double.PositiveInfinity;
            values[n - 1] = double.NegativeInfinity;
            Check(values);
            using var buffer = np.array(new[] { -123.75 }.Concat(values).ToArray());
            using var tail = buffer["1:"];
            tail.sort();
            CollectionAssert.AreEqual(new[] { -123.75 }.Concat(values.OrderBy(v => v)).ToArray(),
                buffer.ToArray<double>());
        }
    }

    [TestMethod]
    public void StableZerosAndNaNsAreNeverNetworkPadding()
    {
        foreach (int n in new[] { 8, 9, 16, 31, 32, 33, 63, 64 })
        {
            ulong[] words = [0x8000000000000000, 0x7ff8000000000142, 0, 0xfff8000000000405,
                0xfff0000000000000, 0x7ff0000000000000, 0, 0x8000000000000000];
            var data = Enumerable.Range(0, n).Select(i => words[i % 8]).ToArray();
            using var raw = np.array(data);
            using var a = raw.view(np.float64);
            using var sorted = np.sort(a, stable: true);
            using var bits = sorted.view(np.uint64);
            var expected = data.OrderBy(v => v == words[4] ? 0 : (v << 1) == 0 ? 1 : v == words[5] ? 2 : 3);
            CollectionAssert.AreEqual(expected.ToArray(), bits.ToArray<ulong>());
            CollectionAssert.AreEqual(data, raw.ToArray<ulong>());
        }
    }

    [TestMethod]
    public void RetryWithWideKeysAfterLateRangeMiss()
    {
        foreach (int n in new[] { 4095, 4096, 4097, 8192, 65537 })
        {
            var data = Enumerable.Range(0, n).Select(i => (i * 97) % 2000 - 1000).ToArray();
            Check(data.Select(v => (short)v).ToArray());
            Check(data.Select(v => unchecked((ulong)(v + 1000)) + (ulong.MaxValue - 1999)).ToArray());
            Check(data.Select(v => long.MinValue + v + 1000).ToArray());
            data[n - 1] = int.MinValue;
            Check(data);
            data[n - 1] = int.MaxValue;
            Check(data);
        }
    }

    [TestMethod]
    public void EqualLeadingBitsAndExponentOutliersKeepAllSignificandBits()
    {
        foreach (int n in new[] { 511, 512, 513, 1000, 4095, 4096, 4097, 16384 })
        {
            var data = Enumerable.Range(0, n).Select(i => (i % 2 == 0 ? 1.0 : -1.0)
                * (1 + (i * 73) % 251) + ((i * 17) % 149) / 1073741824.0).ToArray();
            Check(data);
            Check(data.Select(v => (float)v).ToArray());
            data[n - 1] = double.Epsilon;
            Check(data);
            data[n - 1] = double.MaxValue;
            Check(data);
        }
    }
}
