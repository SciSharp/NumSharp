using System;
using System.Linq;
using System.Numerics;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Creation;

[TestClass]
public class MatrixCopyTests
{
    [TestMethod]
    public void OppositeOrderAndPairedViewsEndAtTheLastElement()
    {
        Check(x => (x & 2) != 0);
        Check(x => unchecked((sbyte)x));
        Check(x => unchecked((byte)x));
        Check(x => unchecked((short)x));
        Check(x => unchecked((ushort)x));
        Check(x => (char)x);
        Check(x => -x);
        Check(x => (uint)x);
        Check(x => -(long)x);
        Check(x => (ulong)x);
        Check(x => (Half)(x / 8.0));
        Check(x => x / 8f);
        Check(x => x / 8d);
        Check(x => x / 8m);
        Check(x => new Complex(-x, x + 1));
    }

    [TestMethod]
    public void DenseEightByteTransposesPreserveBitsAtCopyBoundaries()
    {
        foreach (var (rows, cols) in new[] { (31, 132), (32, 128), (17, 521), (48, 1023), (48, 1024),
            (128, 2048), (129, 2048) })
        {
            int n = rows * cols;
            var data = Enumerable.Range(0, n + 1).Select(i =>
                unchecked((long)0xfff8000000000000UL + 0x4000000000L * i)).ToArray();
            Verify(data);
            Verify(data.Select(x => unchecked((ulong)x)).ToArray());
            Verify(data.Select(BitConverter.Int64BitsToDouble).ToArray());

            void Verify<T>(T[] values) where T : unmanaged
            {
                using var parent = np.array(values);
                using var view = parent["1:"];
                using var matrix = view.reshape(cols, rows);
                using var transpose = matrix.T;
                transpose.setflags(write: false);
                using var copied = np.ascontiguousarray(transpose);
                var actual = copied.ToArray<T>();
                var expected = new T[n];
                for (int j = 0; j < cols; j++)
                for (int i = 0; i < rows; i++)
                    expected[i * cols + j] = values[1 + j * rows + i];
                Assert.IsTrue(copied.flags.owndata && copied.flags.c_contiguous && copied.flags.writeable);
                Assert.IsTrue(System.Runtime.InteropServices.MemoryMarshal.AsBytes(actual.AsSpan())
                    .SequenceEqual(System.Runtime.InteropServices.MemoryMarshal.AsBytes(expected.AsSpan())));
            }
        }
    }

    private static void Check<T>(Func<int, T> convert) where T : unmanaged
    {
        const int rows = 35, cols = 67;
        T[] data = Enumerable.Range(0, rows * (cols * 2) + 1).Select(convert).ToArray();
        using var root = np.array((T[])data.Clone());
        using var offset = root["1:"];
        using var matrix = offset.reshape(rows, 2 * cols);
        using var odds = matrix[":,1::2"];
        using var back = matrix["::-1,::-2"];
        using var reverse = matrix[":,::-1"];
        using var column = odds[":,:1"];
        using var repeat = np.broadcast_to(column, new Shape(rows, cols));
        using var row = odds[":1,:"];
        using var tiled = np.broadcast_to(row, new Shape(rows, cols));
        using var packed = odds.copy('C');
        using var transposed = odds.T;
        using var packedF = transposed.copy('F');
        using var reversed = reverse.copy('C');
        using var f = reverse.copy('F');
        using var c = f.copy('C');
        Assert.IsTrue(f.Shape.IsFContiguous);
        Assert.IsTrue(c.Shape.IsContiguous);
        T[] rev = new T[rows * 2 * cols];
        for (int i = 0; i < rev.Length; i++) rev[i] = data[(i / (cols * 2) + 1) * (cols * 2) - i % (cols * 2)];
        CollectionAssert.AreEqual(rev, c.ToArray<T>());
        CollectionAssert.AreEqual(rev, reversed.ToArray<T>());
        var expected = Enumerable.Range(0, rows * cols).Select(i => data[2 * i + 2]).ToArray();
        CollectionAssert.AreEqual(expected, packed.ToArray<T>());
        var permuted = Enumerable.Range(0, rows * cols).Select(i => expected[(i % rows) * cols + i / rows]).ToArray();
        CollectionAssert.AreEqual(permuted, packedF.ToArray<T>());
        Assert.IsTrue(packedF.flags.f_contiguous && packedF.flags.owndata && packed.flags.owndata);

        using var d = np.dstack(odds, back);
        using var horizontal = np.column_stack(tiled, repeat);
        using var joined = np.stack(new[] { back, repeat }, axis: 1);
        T[] pairs = new T[rev.Length], grid = new T[rev.Length], columns = new T[rev.Length];
        for (int i = 0; i < rows; i++)
        for (int j = 0; j < cols; j++)
        {
            int n = i * cols + j;
            pairs[2 * n] = data[2 * n + 2];
            pairs[2 * n + 1] = data[rev.Length - 2 * n];
            grid[2 * i * cols + j] = data[2 * j + 2];
            grid[2 * i * cols + cols + j] = data[2 * i * cols + 2];
            columns[2 * i * cols + j] = pairs[2 * n + 1];
            columns[2 * i * cols + cols + j] = data[2 * i * cols + 2];
        }
        CollectionAssert.AreEqual(pairs, d.ToArray<T>());
        CollectionAssert.AreEqual(grid, horizontal.ToArray<T>());
        CollectionAssert.AreEqual(columns, joined.ToArray<T>());
        CollectionAssert.AreEqual(data, root.ToArray<T>());
    }

    [TestMethod]
    public void UnitFloatRangesKeepExactIndicesAndTheFirstTwoDescriptorValues()
    {
        foreach (int n in new[] { 63, 64, 65, 79, 95, 96, 127, 128, 129, 100003 })
        {
            using var array = np.arange(n, np.float32);
            var data = array.ToArray<float>();
            Assert.AreEqual(n, data.Length);
            for (int i = 0; i < n; i++) Assert.AreEqual((float)i, data[i]);
        }
        foreach (int n in new[] { (1 << 20) - 1, 1 << 20, (1 << 20) + 1, (1 << 20) + 33 })
        {
            using var range = np.arange(n, np.float32);
            var data = range.ToArray<float>();
            for (int i = 0; i < n; i++)
                if (data[i] != i) Assert.Fail($"arange({n})[{i}] was {data[i]}");
        }
        using var negative = np.arange(-0.0, 129.0, 1.0, np.float32);
        Assert.AreEqual(int.MinValue, BitConverter.SingleToInt32Bits(negative.ToArray<float>()[0]));
    }

    [TestMethod]
    public void CopiedMeshHasIndependentWritableCoordinates()
    {
        using var source = np.array(Enumerable.Range(0, 258).ToArray());
        using var odd = source["1::2"];
        using var rev = source["::-2"];
        source.setflags(write: false);
        var (x, y) = np.meshgrid(odd, rev);
        using (x)
        using (y)
        {
            var a = x.ToArray<int>();
            var b = y.ToArray<int>();
            for (int i = 0; i < 129 * 129; i++)
            {
                Assert.AreEqual(i % 129 * 2 + 1, a[i]);
                Assert.AreEqual(257 - i / 129 * 2, b[i]);
            }
            Assert.IsTrue(x.Shape.IsWriteable && y.Shape.IsWriteable);
            x[0, 0] = 917;
            Assert.AreEqual(1, source.GetAtIndex<int>(1));
            Assert.AreEqual(257, y.GetAtIndex<int>(0));
        }
    }
}
