using System;
using System.Linq;
using System.Runtime.InteropServices;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Sorting;

[TestClass]
public class PartitionPackedTests
{
    [TestMethod]
    public void SplitEndsAtBufferBoundaryAndCarriesEveryIndex()
    {
        var rng = new System.Random(357);
        foreach (int n in new[] { 511, 512, 513, 514, 515, 516, 517, 518, 519, 575, 576, 577, 16383, 16384, 16385 })
        {
            int[] data = Enumerable.Range(0, n).Select(_ => rng.Next(-40, 40)).ToArray();
            Check(data, n / 2);
            Check(data.Select(x => (Half)(x / 8.0)).ToArray(), n / 2);
            Check(data.Select(x => unchecked((ulong)(x * 0x101010101L))).ToArray(), n - 65);
            Check(data.Select(x => (sbyte)x).ToArray(), 64);
        }
    }

    [TestMethod]
    public void ARegularSampleDoesNotProveTheLineIsOrdered()
    {
        const int n = 8195;
        var sorted = Enumerable.Range(0, n).ToArray();
        var nearly = (int[])sorted.Clone();
        (nearly[0], nearly[^1]) = (nearly[^1], nearly[0]);
        Check(nearly, n / 2);
        Check(sorted, n / 3);
        var rotated = sorted.Skip(2919).Concat(sorted.Take(2919)).ToArray();
        Check(rotated, n / 3);
        Array.Reverse(rotated);
        Check(rotated, n / 3);
        // Two ordered runs with overlapping ranges cannot be rotated into order.
        Check(sorted.Select(i => i % 4801).ToArray(), n / 3);
        Array.Reverse(sorted);
        Check(sorted, n / 3);
        foreach (int k in new[] { 65, n / 8 - 1, n / 8, n - n / 8 - 1, n - n / 8 })
            Check(Enumerable.Range(0, n).Select(i => (long)(i * 719 % 97)).ToArray(), k);
        var sparse = new int[n];
        sparse[1] = -1;
        sparse[^2] = 1;
        Check(sparse, n / 2);
        Check(Enumerable.Range(0, n).Select(i => (byte)(i % 3)).ToArray(), n / 2);
        Check(Enumerable.Range(0, n).Select(i => (i % 3) != 0).ToArray(), n / 2);
    }

    [TestMethod]
    public void DecimalKeysRetainScaleAndSignAndDeclineOnALargeCoefficient()
    {
        decimal[] values = { 0.0m, new decimal(0, 0, 0, true, 6), -1.0m, -1.00m, 2.3m, 0.0001m };
        var data = Enumerable.Range(0, 4099).Select(i => values[(i * 497 % 1021) % values.Length]).ToArray();
        Check(data, 2051);
        data[^1] = decimal.MinValue;
        Check(data, 2051);
    }

    [TestMethod]
    public void SingleRankNaNTailKeepsEncounterOrderInStridedIndexColumns()
    {
        const int n = 2051;
        float[] input = new float[3 * n];
        for (int i = 0; i < n; i++)
        {
            input[3 * i] = float.NaN;
            input[3 * i + 1] = i % 2 == 0 ? float.NaN : i % 31;
            input[3 * i + 2] = i == 0 ? 3 : float.NaN;
        }
        using var flat = np.array((float[])input.Clone());
        using var matrix = flat.reshape(n, 3);
        using var backwards = matrix["::-1,:"];
        using var result = np.argpartition(backwards, 1025, axis: 0);
        long[] ids = result.ToArray<long>();
        for (int col = 0; col < 3; col++)
        {
            var expected = Enumerable.Range(0, n).Where(i => float.IsNaN(input[3 * (n - 1 - i) + col])).ToArray();
            for (int i = 0; i < expected.Length; i++)
                Assert.AreEqual((long)expected[i], ids[3 * (n - expected.Length + i) + col]);
        }
    }

    [TestMethod]
    public void ReversedColumnsAndFlatSelectionRespectViewOffsets()
    {
        const int rows = 1031, cols = 5;
        int[] data = Enumerable.Range(0, rows * 2 * cols).Select(i => (i * 719) % 887).ToArray();
        using var root = np.array((int[])data.Clone());
        using var matrix = root.reshape(rows, 2 * cols);
        using var a = matrix["::-1,1::2"];
        using var p = np.partition(a, 511, axis: 0);
        using var j = np.argpartition(a, 511, axis: 0);
        using var flat = np.partition(a, 1017, axis: null);
        using var idx = a.argpartition(1017, axis: null);
        var source = Enumerable.Range(0, rows * cols)
            .Select(i => data[2 * ((rows - 1 - i / cols) * cols + i % cols) + 1]).ToArray();
        int[] expected = source.OrderBy(x => x).ToArray();
        var got = flat.ToArray<int>();
        Assert.AreEqual(expected[1017], got[1017]);
        CollectionAssert.AreEqual(got, idx.ToArray<long>().Select(i => source[i]).ToArray());
        int[] partition = p.ToArray<int>();
        long[] indices = j.ToArray<long>();
        for (int col = 0; col < cols; col++)
        {
            var line = Enumerable.Range(0, rows).Select(r => source[r * cols + col]).ToArray();
            Assert.AreEqual(line.OrderBy(x => x).ElementAt(511), partition[511 * cols + col]);
            for (int row = 0; row < rows; row++)
            {
                int i = row * cols + col;
                Assert.AreEqual(line[indices[i]], partition[i]);
            }
        }
        CollectionAssert.AreEqual(data, root.ToArray<int>());
    }

    // NumPy's single-rank invariant. Verify the complete raw permutation
    // against the independent source, including gaps in the in-place view.
    private static void Check<T>(T[] data, int k) where T : unmanaged, IComparable<T>
    {
        var storage = new T[data.Length * 2];
        for (int i = 0; i < data.Length; i++)
        {
            storage[2 * i] = data[0];
            storage[2 * i + 1] = data[i];
        }
        using var owner = np.array((T[])storage.Clone());
        using var view = owner["1::2"];
        using var p = np.partition(view, k);
        using var j = np.argpartition(view, k - data.Length);
        var indices = j.ToArray<long>();
        var pivot = data.OrderBy(x => x).ElementAt(k);
        var expected = new T[data.Length];
        var seen = new bool[data.Length];
        for (int i = 0; i < indices.Length; i++)
        {
            long index = indices[i];
            Assert.IsTrue((ulong)index < (ulong)data.Length && !seen[index]);
            seen[index] = true;
            T value = expected[i] = storage[2 * i + 1] = data[index];
            int order = value.CompareTo(pivot);
            Assert.IsTrue(i == k ? order == 0 : i < k ? order <= 0 : order >= 0);
        }
        Assert.IsTrue(MemoryMarshal.AsBytes(expected.AsSpan()).SequenceEqual(p.tobytes()));
        view.partition(k);
        Assert.IsTrue(MemoryMarshal.AsBytes(storage.AsSpan()).SequenceEqual(owner.tobytes()));
    }
}
