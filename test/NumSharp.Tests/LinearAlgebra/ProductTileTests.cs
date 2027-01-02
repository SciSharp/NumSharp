using System;
using System.Linq;
using System.Runtime.Intrinsics.X86;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using Pool = NumSharp.Backends.Unmanaged.Pooling.SizeBucketedBufferPool;

namespace NumSharp.Tests.LinearAlgebra;

[TestClass]
public class ProductTileTests
{
    [TestMethod]
    public void IntegerRowsEndAtTheLastElementAndWrapInTheirOwnDtype()
    {
        foreach (int n in new[] { 7, 8, 9, 15, 16, 17, 31, 32, 33, 65 })
        {
            const int m = 5, k = 37;
            int[] left = Enumerable.Range(0, 2 * m * k).Select(i => unchecked(int.MaxValue - i * 7919)).ToArray();
            int[] right = Enumerable.Range(0, n * k + 1).Select(i => int.MinValue + i * 739).ToArray();
            using var aStorage = np.array(left);
            using var bStorage = np.array(right);
            using var interleaved = aStorage["1::2"];
            using var offset = bStorage["1:"];
            using var a = interleaved.reshape(m, k);
            using var b = offset.reshape(k, n);
            using var reversed = b["::-1, :"];
            using var output = np.matmul(a, reversed);
            var expected = new int[m * n];
            for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
            for (int l = 0; l < k; l++)
                expected[i * n + j] = unchecked(expected[i * n + j] +
                    left[2 * (i * k + l) + 1] * right[1 + (k - 1 - l) * n + j]);
            CollectionAssert.AreEqual(expected, output.ToArray<int>());
        }
    }

    [TestMethod]
    public void PackedTilesKeepEveryFmaAndTheFinalShortPanel()
    {
        if (!Fma.IsSupported) return;
        foreach (var (m, k, n) in new[] { (32, 128, 64), (64, 127, 72), (128, 128, 128), (33, 257, 64) })
        {
            var a = Enumerable.Range(0, m * k).Select(i => (i % 73 - 36) / 87.0).ToArray();
            var b = Enumerable.Range(0, n * k).Select(i => (i % 59 - 29) / 61.0).ToArray();
            using var aa = np.array(a);
            using var bb = np.array(b);
            using var x = aa.reshape(m, k);
            using var y = bb.reshape(k, n);
            using var z = np.matmul(x, y);
            var output = z.ToArray<double>();
            // A full tile has one FMA per k. The partial-tile kernel keeps
            // its existing scalar rules and is checked separately by replay.
            for (int i = 0; i < m / 8 * 8; ++i)
            for (int j = 0; j < n; ++j)
            {
                double expected = 0;
                for (int l = 0; l < k; ++l)
                    expected = System.Math.FusedMultiplyAdd(a[i * k + l], b[l * n + j], expected);
                Assert.AreEqual(BitConverter.DoubleToInt64Bits(expected),
                    BitConverter.DoubleToInt64Bits(output[i * n + j]));
            }
        }
    }

    [TestMethod]
    public void ProductSupportsBroadcastRowsAndStridedOutput()
    {
        using var seed = np.array(new[] { 1, 2, 3 });
        using var repeated = np.broadcast_to(seed, new Shape(7, 3));
        using var sequence = np.arange(99);
        using var values = sequence.astype(np.int32);
        using var matrix = values.reshape(3, 33);
        using var parent = np.full(new Shape(7, 66), -7, np.int32);
        using var view = parent[":, 1::2"];
        Assert.AreSame(view, np.matmul(repeated, matrix, view));
        var output = parent.ToArray<int>();
        for (int i = 0; i < output.Length; i++)
        {
            int j = i % 66 / 2;
            Assert.AreEqual((i & 1) == 0 ? -7 : 6 * j + 264, output[i]);
        }
    }

    [TestMethod]
    [DoNotParallelize]
    public unsafe void BroadcastOverwritesDirtyStorageAndDoesNotReuseLiveViews()
    {
        const int n = 4096;
        int rows = (int)(Pool.MaxPoolableBytes / sizeof(double) / n);
        Pool.Clear();
        try
        {
            using var x = np.full(new Shape(rows, n), 2.0);
            using var row = np.full(n, 3.0);
            using var column = np.full(new Shape(rows, 1), 4.0);
            using var scalar = NDArray.Scalar(-2.0);
            using (var dirty = np.add(x, scalar))
                new Span<double>(dirty.Address, (int)dirty.size).Fill(double.NaN);
            NDArray live;
            using (var y = np.add(x, row))
            {
                Assert.IsTrue(y.flags.owndata);
                Assert.AreSame(x.TensorEngine, y.TensorEngine);
                Assert.IsTrue(new ReadOnlySpan<double>(y.Address, (int)y.size).IndexOfAnyExcept(5.0) < 0);
                live = y["-1:, -1:"];
            }
            using (live)
            using (var z = np.multiply(x, column))
            {
                Assert.AreEqual(5.0, live.GetAtIndex<double>(0));
                Assert.IsTrue(new ReadOnlySpan<double>(z.Address, (int)z.size).IndexOfAnyExcept(8.0) < 0);
            }
            using var product = x * scalar;
            Assert.IsTrue(new ReadOnlySpan<double>(product.Address, (int)product.size).IndexOfAnyExcept(-4.0) < 0);
        }
        finally
        {
            Pool.Clear();
        }
    }
}
