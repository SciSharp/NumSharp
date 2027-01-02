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
    public void FlatDoubleOverflowPreservesOffsetSourceAndAllKeys()
    {
        foreach (var (rows, cols) in new[] { (16, 256), (17, 241), (2, 2049), (3, 1369), (33, 257), (128, 256) })
        {
            int n = rows * cols;
            int capacity = NumSharp.Backends.Sorting.AxisSort.DoubleRunCapacity(n);
            foreach (int extra in new[] { -1, 0, 1, 2, 3 })
            {
                var values = new double[n + 1];
                values[0] = -999;
                // After the offset, the last run reaches the exact buffer end.
                for (int i = 0; i < n; i++)
                {
                    int low = i >= n - capacity - extra ? 255 : i * 83 % 255;
                    int key = (1 + i * 37 % 510) * 256 + low;
                    values[i + 1] = (key - 65536) / 1024.0 + System.Math.ScaleB(n - i, -42);
                }
                using var owner = np.array((double[])values.Clone());
                using var slice = owner["1:"];
                using var matrix = slice.reshape(cols, rows);
                using var view = matrix.T;
                view.setflags(write: false);
                using var result = np.sort(view, axis: null, stable: true);
                Assert.IsTrue(result.flags.owndata && result.Shape.IsWriteable);
                CollectionAssert.AreEqual(values.Skip(1).Order().ToArray(), result.ToArray<double>());
                CollectionAssert.AreEqual(values, owner.ToArray<double>());
            }
        }
    }

    [TestMethod]
    public void FlatDoubleCollisionSortOnHigherRankFortranView()
    {
        const int n = 3 * 13 * 257;
        var values = new double[n];
        // Keep each low bucket within capacity but reverse its exact keys.
        for (int i = 0; i < n; i++)
            values[i] = (i % 256 * 513 - 65536) / 1024.0 + System.Math.ScaleB(n - i, -42);
        using var owner = np.array((double[])values.Clone());
        using var cube = owner.reshape(3, 13, 257);
        using var view = cube.T;
        Assert.IsTrue(view.Shape.IsFContiguous && !view.Shape.IsContiguous);
        using var result = np.sort(view, axis: null);
        CollectionAssert.AreEqual(values.Order().ToArray(), result.ToArray<double>());
        CollectionAssert.AreEqual(values, owner.ToArray<double>());
    }

    [TestMethod]
    public void AdjacentRowNetworkPreservesPaddingAndReversedViews()
    {
        foreach (int width in new[] { 3, 4, 5, 7, 8, 9, 15, 16, 17, 129 })
        foreach (int n in new[] { 8, 16, 32 })
        {
            int pitch = width + 3;
            var data = Enumerable.Repeat(0xDEADBEEFu, pitch * n).ToArray();
            for (int col = 0; col < width; col++)
            for (int row = 0; row < n; row++)
                data[row * pitch + 3 + col] = unchecked((uint)(row + col * 11) * 2654435761u);

            using var owner = np.array((uint[])data.Clone());
            using var source = owner.reshape(n, pitch);
            using var region = source["::-1,:2:-1"];
            using var lines = region.T;
            lines.sort(descending: true);

            var expected = (uint[])data.Clone();
            for (int col = 3; col < pitch; col++)
            {
                var values = Enumerable.Range(0, n).Select(row => data[row * pitch + col]).Order().ToArray();
                for (int row = 0; row < n; row++)
                    expected[row * pitch + col] = values[row];
            }
            CollectionAssert.AreEqual(expected, owner.ToArray<uint>());
        }
    }

    [TestMethod]
    public void FlatDoubleSortChecksFullPrecisionWhenPrefixesTie()
    {
        // Reverse the order inside each group of nearly identical values.
        // Adjacent groups are an exact power of two apart.
        foreach (var (rows, cols) in new[] { (16, 256), (17, 241), (2, 2049), (3, 1369), (33, 257) })
        {
            int n = rows * cols;
            var data = new double[n];
            for (int i = 0; i < n; i++)
                data[i] = 32 + (i * 37 % 128) / 8.0 + System.Math.ScaleB(n - i, -45);
            using var owner = np.array((double[])data.Clone());
            using var matrix = owner.reshape(cols, rows);
            using var view = matrix.T;
            using var actual = np.sort(view, axis: null, stable: true);
            CollectionAssert.AreEqual(data.Order().ToArray(), actual.ToArray<double>());
            CollectionAssert.AreEqual(data, owner.ToArray<double>());
        }
    }

    [TestMethod]
    public void PackedWordsAndLongsKeepBoundaryValues()
    {
        foreach (int n in new[] { 8, 16, 29, 30, 31, 32 })
        {
            var words = new ushort[n];
            for (int i = 0; i < n; i++)
                words[i] = (i % 5) switch { 0 => 65535, 1 => 0, 2 => 32768, 3 => 32767, _ => (ushort)(i * 127) };
            var signed = Array.ConvertAll(words, v => (short)(v - 32768));
            Check(words, words.OrderBy(v => v).ToArray());
            Check(signed, signed.OrderBy(v => v).ToArray());
            var longs = Array.ConvertAll(signed, v => (long)v);
            var unsigned = Array.ConvertAll(words, v => (ulong)v);
            Check(longs, longs.OrderBy(v => v).ToArray());
            Check(unsigned, unsigned.OrderBy(v => v).ToArray());
            longs[^1] = -32769;
            unsigned[^1] = 65536;
            Check(longs, longs.OrderBy(v => v).ToArray());
            Check(unsigned, unsigned.OrderBy(v => v).ToArray());
        }
    }

    [TestMethod]
    public void GatheredSinglesSortBackwardsToTheLastElement()
    {
        foreach (int n in new[] { 128, 129, 255, 256, 257, 511, 512, 1024 })
        {
            var storage = new float[n * 3];
            for (int i = 0; i < storage.Length; i++)
                storage[i] = i % 3 == 2 ? (i * 113 % 503 - 251) / 64f : -105.25f;
            var expected = storage.Where((_, i) => i % 3 == 2).OrderBy(v => v).ToArray();
            using var owner = np.array((float[])storage.Clone());
            using var view = owner["::-3"];
            view.sort();
            for (int i = 0; i < n; i++) storage[storage.Length - 1 - i * 3] = expected[i];
            CollectionAssert.AreEqual(storage, owner.ToArray<float>());
        }
    }

    [TestMethod]
    public void FlatDoubleSortRespectsTheReadOnlyOffsetAndLateOutlier()
    {
        const int n = 33 * 257;
        foreach (double last in new[] { 0.25, double.MaxValue, double.NegativeInfinity })
        {
            var data = new double[n + 1];
            data[0] = -8192.25;
            for (int i = 0; i < n; ++i) data[i + 1] = (i * 19717 % n - n / 2) / 128.0;
            data[^1] = last;
            using var owner = np.array((double[])data.Clone());
            using var offset = owner["1:"];
            using var matrix = offset.reshape(257, 33);
            using var view = matrix.T;
            view.setflags(write: false);
            using var result = np.sort(view, axis: null);
            Assert.IsTrue(result.flags.owndata && result.Shape.IsWriteable);
            CollectionAssert.AreEqual(data.Skip(1).OrderBy(x => x).ToArray(), result.ToArray<double>());
            CollectionAssert.AreEqual(data, owner.ToArray<double>());
        }
    }

    [TestMethod]
    public void LongCopyChecksEveryLaneBeforeSkippingSort()
    {
        foreach (int n in new[] { 511, 512, 513, 527, 528, 16384, 16385 })
        foreach (int miss in new[] { -1, 2, 7, 8, 15, 16, n - 2 })
        {
            var raw = new ulong[n + 1];
            Array.Fill(raw, ulong.MaxValue);
            raw[0] = 73;
            if (miss >= 0) raw[1 + miss] = 0;
            Verify(raw);
            Verify(Array.ConvertAll(raw, x => unchecked((long)(x ^ (1UL << 63)))));
        }

        static void Verify<T>(T[] values) where T : unmanaged
        {
            var expected = values.Skip(1).OrderBy(x => x).ToArray();
            using var owner = np.array((T[])values.Clone());
            using var view = owner["1:"];
            view.setflags(write: false);
            using var sorted = np.sort(view, stable: true);
            Assert.IsTrue(sorted.flags.owndata && sorted.Shape.IsWriteable);
            CollectionAssert.AreEqual(expected, sorted.ToArray<T>());
            CollectionAssert.AreEqual(values, owner.ToArray<T>());
        }
    }

    [TestMethod]
    public void InPlaceFloatBucketsUseTheViewAndKeepNeighbouringValues()
    {
        // Odd multiplication permutes a power-of-two range. This covers
        // positive and negative buckets with one exactly representable key
        // of each value. Reverse the second line to exercise the ordered path.
        const int n = 1 << 19;
        var data = new float[2 * n + 2];
        data[0] = -1.25f;
        data[^1] = 6.75f;
        for (int i = 0; i < n; i++)
        {
            data[1 + i] = (int)(unchecked((uint)i * 2654435761u) & (n - 1)) - n / 2;
            data[n + 1 + i] = n / 2 - 1 - i;
        }
        using var owner = np.array((float[])data.Clone());
        using var view = owner["1:-1"];
        using var rows = view.reshape(2, n);
        rows.sort();
        for (int i = 0; i < n; i++)
            data[1 + i] = data[1 + n + i] = i - n / 2;
        Assert.IsTrue(owner.ToArray<float>().AsSpan().SequenceEqual(data));
    }

    [TestMethod]
    public void WideBucketsAtLeafAndCapacityLimits()
    {
        // n=4096 uses 40 ranges. Fill ranges 1..39 evenly and put
        // the entire first range at the end, including a late overflow.
        const int n = 4096;
        foreach (int count in new[] { 1, 7, 8, 16, 31, 32, 33, 64, 65, 127, 128, 129, 144, 145 })
        {
            var data = new uint[n];
            for (int i = 0; i < n; i++)
                data[i] = i >= n - count ? (uint)(n - i)
                    : (uint)((((long)(i * 17 % 39 + 1) << 32) / 40) + i + 1);
            Check(data, data.OrderBy(x => x).ToArray());
            var signed = Array.ConvertAll(data, x => unchecked((int)(x ^ 0x80000000u)));
            Check(signed, signed.OrderBy(x => x).ToArray());
        }
    }

    [TestMethod]
    public void ComplexCountsPreserveBothCoordinatesAndOrder()
    {
        foreach (int n in new[] { 8191, 8192, 8193 })
        {
            var z = new Complex[n];
            for (int i = 0; i < n; i++)
                z[i] = new Complex((i % 64 - 32) / 32.0, (i * 37 % 64 - 32) / 32.0);
            var sorted = z.OrderBy(x => x.Real).ThenBy(x => x.Imaginary).ToArray();
            using var input = np.array(z);
            using var down = np.sort(input, descending: true);
            CollectionAssert.AreEqual(Enumerable.Reverse(sorted).ToArray(), down.ToArray<Complex>());
            Check(z, sorted);
        }
    }

    [TestMethod]
    public void LargeOffsetVectorPreservesZerosAndLateExceptions()
    {
        const int n = 1 << 22;
        var data = new double[n + 1];
        data[0] = -123.5;
        for (int i = 0; i < n; ++i) data[i + 1] = (i * 17 % 128) - 64;
        data[1] = -0.0;
        data[2] = 0.0;
        data[^3] = double.NegativeInfinity;
        data[^2] = double.PositiveInfinity;
        data[^1] = BitConverter.UInt64BitsToDouble(0x7ff8000000000042);
        using var owner = np.array(data);
        using var view = owner["1:"];
        using var sorted = np.sort(view, stable: true);
        var result = sorted.ToArray<double>();
        Assert.AreEqual(n, result.Length);
        Assert.AreEqual(double.NegativeInfinity, result[0]);
        Assert.AreEqual(-64d, result[1]);
        Assert.AreEqual(63d, result[^3]);
        Assert.AreEqual(double.PositiveInfinity, result[^2]);
        Assert.AreEqual(0x7ff8000000000042UL, BitConverter.DoubleToUInt64Bits(result[^1]));
        int first = Array.IndexOf(result, 0d);
        Assert.AreEqual(long.MinValue, BitConverter.DoubleToInt64Bits(result[first]));
        Assert.AreEqual(0L, BitConverter.DoubleToInt64Bits(result[first + 1]));
        Assert.IsTrue(owner.tobytes().AsSpan().SequenceEqual(MemoryMarshal.AsBytes(data.AsSpan())));
    }

    [TestMethod]
    public void PackedRowAtBufferEndPreservesGaps()
    {
        foreach (int n in new[] { 25, 26, 27, 28, 29, 30, 31, 32, 33, 40, 64, 96, 128, 129, 256, 260, 512, 513, 896, 1000, 1024 })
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
    public void EightBinsAtSignedAndUnsignedExtremesAndLateOutlier()
    {
        foreach (int n in Enumerable.Range(4096, 8))
        foreach (uint origin in new[] { 0u, 808u, 0x7ffffff8u, 0x80000000u, 0xfffffff8u })
        {
            var data = Enumerable.Range(0, n).Select(i => origin + (uint)((i * 7) & 7)).ToArray();
            foreach (bool miss in new[] { false, true })
            {
                if (miss) data[^2] ^= 0x80000000;
                Check(data, data.OrderBy(x => x).ToArray());
                var signed = data.Select(x => unchecked((int)x)).ToArray();
                Check(signed, signed.OrderBy(x => x).ToArray());
            }
        }
    }

    [TestMethod]
    public void WideIntegerCopyKeepsItsOffsetSourceAndHandlesAnExtremePivot()
    {
        foreach (int n in new[] { 4096, 4097, 4103, 16384, 32769, 131073 })
        {
            int[] values = Enumerable.Range(0, n).Select(i => (i % 7 - 3) * 910001).ToArray();
            // Every sample of the initial pivot is the maximum. A partial
            // vector must still contribute every lane exactly once.
            foreach (int index in new[] { 0, n / 2, n - 4 })
                Array.Fill(values, int.MaxValue, index, 4);
            values[6] = int.MinValue;
            var physical = new[] { -123 }.Concat(values).ToArray();
            using var owner = np.array(physical);
            using var tail = owner["1:"];
            using var sorted = np.sort(tail);
            CollectionAssert.AreEqual(values.OrderBy(x => x).ToArray(), sorted.ToArray<int>());
            CollectionAssert.AreEqual(physical, owner.ToArray<int>());
            var unsigned = values.Select(x => unchecked((uint)x)).ToArray();
            Check(unsigned, unsigned.OrderBy(x => x).ToArray());
        }
    }

    [TestMethod]
    public void DoublePartitionRejectsLateZeroSignAndNaNPayload()
    {
        foreach (int n in new[] { 4096, 4097, 8191, 32768, 32769 })
        {
            var a = Enumerable.Range(0, n).Select(i => (i * 8371 % 7919 - 3911) / 31.0).ToArray();
            a[10] = 0;
            a[24] = double.NegativeInfinity;
            a[n - 9] = double.PositiveInfinity;
            Check(a, a.OrderBy(x => x).ToArray());
            a[^1] = -0.0;
            Check(a, a.OrderBy(x => x).ToArray());
            a[^1] = BitConverter.UInt64BitsToDouble(0xfff8000000000055);
            a[^3] = BitConverter.UInt64BitsToDouble(0x7ff8000000000077);
            Check(a, a.OrderBy(x => double.IsNaN(x)).ThenBy(x => x).ToArray());
        }
    }

    [TestMethod]
    public void LargePrefixCollisionExhaustsTheInsertionBudget()
    {
        // The leading words are distinct at the beginning. Most of the
        // row then shares a high word with a descending low word.
        const int n = 131079;
        var data = Enumerable.Range(0, n).Select(i => 0x1234567800000000UL + (uint)(n - i)).ToArray();
        data[0] = 0;
        data[1] = ulong.MaxValue;
        data[2] = 1UL << 32;
        Check(data, data.OrderBy(x => x).ToArray());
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
