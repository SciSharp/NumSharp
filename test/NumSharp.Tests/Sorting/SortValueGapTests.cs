using System;
using System.Linq;
using System.Numerics;
using System.Runtime.InteropServices;

namespace NumSharp.Tests.Sorting;

[TestClass]
public class SortValueGapTests
{
    // Keep an independent expected byte sequence, including any signed
    // zeros and NaN payloads that equality by value would ignore.
    private static void Check<T>(T[] data, T[] expected) where T : unmanaged
    {
        var original = MemoryMarshal.AsBytes(data.AsSpan()).ToArray();
        var bytes = MemoryMarshal.AsBytes(expected.AsSpan()).ToArray();
        using var input = np.array(data);
        using var sorted = np.sort(input, stable: true);
        CollectionAssert.AreEqual(bytes, sorted.tobytes());
        CollectionAssert.AreEqual(original, input.tobytes());
        input.sort(stable: true);
        CollectionAssert.AreEqual(bytes, input.tobytes());
    }

    [TestMethod]
    public void PackedRowAtBufferEndPreservesGaps()
    {
        foreach (int n in new[] { 32, 33, 40, 64, 96, 128, 129, 256, 260, 512, 513, 896, 1000, 1024 })
        foreach (int last in new[] { short.MinValue, short.MaxValue, int.MinValue, int.MaxValue })
        {
            var data = Enumerable.Range(0, n * 2).Select(i => (i & 1) == 0 ? 73017 : i * 271 % 65536 - 32768).ToArray();
            data[^1] = last;
            var ordered = data.Where((_, i) => (i & 1) != 0).OrderBy(x => x).ToArray();
            using var owner = np.array(data);
            using var view = owner["1::2"];
            view.sort();
            for (int i = 0; i < n; ++i) data[2 * i + 1] = ordered[i];
            CollectionAssert.AreEqual(data, owner.ToArray<int>());
        }
    }

    [TestMethod]
    public void MergingPackedColumnsCoversEveryBinarySplit()
    {
        // The two halves each have 64 lanes. Every possible pair of
        // zero counts must merge to one prefix, including all ties.
        const int half = 64;
        var data = new int[(half + 1) * (half + 1), half * 2];
        var expected = new int[data.Length];
        int row = 0;
        for (int left = 0; left <= half; ++left)
        for (int right = 0; right <= half; ++right, ++row)
        {
            for (int i = 0; i < half; ++i)
            {
                int lane = i / 8 * 16 + i % 4 + (i % 8 >= 4 ? 8 : 0);
                data[row, lane] = i < left ? 0 : 1;
                data[row, lane + 4] = i < right ? 0 : 1;
            }
            Array.Fill(expected, 1, row * 128 + left + right, 128 - left - right);
        }
        using var input = np.array(data);
        using var sorted = np.sort(input);
        CollectionAssert.AreEqual(MemoryMarshal.AsBytes(expected.AsSpan()).ToArray(), sorted.tobytes());
    }

    [TestMethod]
    public void RangeMissAndPartitionTails()
    {
        foreach (int n in new[] { 4095, 4096, 4097, 8192, 32768, 32769, 100003, 131072 })
        {
            var a = Enumerable.Range(0, n).Select(i => int.MaxValue - (i * 7 % 113)).ToArray();
            a[^3] = int.MinValue;
            Check(a, a.OrderBy(x => x).ToArray());
            var u = a.Select(v => unchecked((uint)v + 2147483648u)).ToArray();
            Check(u, u.OrderBy(x => x).ToArray());
            var crossing = Enumerable.Range(0, n).Select(i => (i * 7 % 113) - 55).ToArray();
            crossing[^2] = 456;
            Check(crossing, crossing.OrderBy(x => x).ToArray());
            // Many repeated pivots, plus dispersed high digits whose low
            // bits descend within a bucket. Exhaust the insertion budget.
            var keys = Enumerable.Range(0, n).Select(i => (uint)(i % 32) << 23 | (uint)(n - i) % 8192).ToArray();
            Check(keys, keys.OrderBy(x => x).ToArray());
        }
    }

    [TestMethod]
    public void LateMissOnExactFractionGridAndReverseTies()
    {
        foreach (int n in new[] { 64, 1024, 4095, 4096, 4097, 8192 })
        {
            var a = Enumerable.Range(0, n).Select(i => (i * 37 % 59 - 29) / 32.0).ToArray();
            foreach (double tail in new[] { 0.5, -0.0, double.Epsilon, 1.0 / 128, double.PositiveInfinity,
                         BitConverter.Int64BitsToDouble(0x7ff8000000000017) })
            {
                a[^1] = tail;
                var expected = a.OrderBy(x => double.IsNaN(x)).ThenBy(x => x).ToArray();
                Check(a, expected);
                Check(a.Select(v => (float)v).ToArray(), expected.Select(v => (float)v).ToArray());
            }
            var b = Enumerable.Range(0, n).Select(i => (double)((n - i) / 4)).ToArray();
            b[^2] = -0.0;
            Check(b, b.OrderBy(x => x).ToArray());
        }
    }

    [TestMethod]
    public void OrderedComplexChecksLastImaginaryTie()
    {
        var a = Enumerable.Range(0, 512).Select(i => new Complex(i / 4, i % 4)).ToArray();
        a[^1] = new Complex(127, -1);
        Check(a, a.OrderBy(x => x.Real).ThenBy(x => x.Imaginary).ToArray());
    }

    [TestMethod]
    public void RawBooleanBytesKeepNumericOrder()
    {
        // np.sort(np.array([2,1,0,255,0,2,1], 'u1').view('?')).view('u1')
        byte[] data = [2, 1, 0, 255, 0, 2, 1];
        using var input = np.array(data);
        using var boolean = input.view(typeof(bool));
        boolean.sort();
        CollectionAssert.AreEqual(new byte[] { 0, 0, 1, 1, 2, 2, 255 }, input.tobytes());
    }
}
