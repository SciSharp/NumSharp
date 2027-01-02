using System;
using System.Linq;
using System.Numerics;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Creation;

[TestClass]
public class PairedStackTests
{
    private static void Check<T>(int n, Func<int, T> convert) where T : unmanaged
    {
        var x = Enumerable.Range(0, n).Select(convert).ToArray();
        var y = Enumerable.Range(n, n).Select(convert).ToArray();
        using var first = np.array(new[] { default(T) }.Concat(x).ToArray());
        using var second = np.array((T[])y.Clone());
        using var a = first["1:"];
        a.setflags(write: false);
        using var c = np.column_stack(a, second);
        using var s = np.stack(new[] { a, second }, axis: 1);
        using var d = np.dstack(a, second);
        var expected = new T[2 * n];
        for (int i = 0; i < n; i++)
        {
            expected[2 * i] = x[i];
            expected[2 * i + 1] = y[i];
        }
        CollectionAssert.AreEqual(expected, c.ToArray<T>());
        CollectionAssert.AreEqual(expected, s.ToArray<T>());
        CollectionAssert.AreEqual(expected, d.ToArray<T>());
        CollectionAssert.AreEqual(x, a.ToArray<T>());
        CollectionAssert.AreEqual(y, second.ToArray<T>());
    }

    [TestMethod]
    public void AllSlabSizesAndVectorTails()
    {
        foreach (int n in new[] { 31, 32, 33, 47, 63, 64, 65, 129, 515 })
        {
            Check(n, i => i % 7 == 0);
            Check(n, i => unchecked((sbyte)i));
            Check(n, i => unchecked((byte)i));
            Check(n, i => (short)(-i));
            Check(n, i => (ushort)i);
            Check(n, i => (char)i);
            Check(n, i => i);
            Check(n, i => (uint)i);
            Check(n, i => (long)-i);
            Check(n, i => (ulong)i);
            Check(n, i => (Half)(i / 4f));
            Check(n, i => i / 4f);
            Check(n, i => i / 4d);
            Check(n, i => i / 4m);
            Check(n, i => new Complex(-i, i));
        }
    }

    [TestMethod]
    public void UnequalSlabsRespectInputAndOutputOffsetsAndPreserveTheDescriptor()
    {
        using var left = np.array(Enumerable.Range(0, 10).ToArray());
        using var right = np.array(Enumerable.Range(0, 16).ToArray());
        using var s = left["1:"];
        using var t = right["1:"];
        using var a = s.reshape(3, 3);
        using var b = t.reshape(3, 5);
        using var storage = np.array(Enumerable.Repeat(-1, 26).ToArray());
        using var slice = storage["1:-1"];
        using var target = slice.reshape(3, 8);
        var actual = np.concatenate(new[] { a, b }, axis: -1, @out: target);
        Assert.AreSame(target, actual);
        CollectionAssert.AreEqual(new[] { -1, 1, 2, 3, 1, 2, 3, 4, 5, 4, 5, 6, 6, 7, 8, 9, 10,
            7, 8, 9, 11, 12, 13, 14, 15, -1 }, storage.ToArray<int>());

        using var empty = a[":,:0"];
        using var onlyA = np.concatenate(new[] { empty, a }, axis: 1);
        using var onlyB = np.concatenate(new[] { b, empty }, axis: 1);
        CollectionAssert.AreEqual(a.ToArray<int>(), onlyA.ToArray<int>());
        CollectionAssert.AreEqual(b.ToArray<int>(), onlyB.ToArray<int>());
        foreach (var dtype in new[] { np.intc, np.longlong, np.longdouble })
        {
            using var x = a.astype(dtype);
            using var y = b.astype(dtype);
            using var result = np.concatenate(new[] { x, y }, axis: 1);
            Assert.AreSame(dtype, result.dtype);
        }
    }

    [TestMethod]
    public void NewEmptyVectorsHaveZeroByteStrides()
    {
        foreach (var type in new[] { np.bool_, np.int8, np.uint16, np.int64, np.float16,
                                     np.float32, np.float64, np.complex128 })
        {
            using var data = np.empty(new Shape(0, 3), type);
            foreach (char order in "CFAK")
            {
                using var vector = data.flatten(order);
                Assert.AreEqual(0L, vector.strides[0]);
            }
            using var distinct = np.unique_values(data);
            var pair = np.unique_counts(data);
            using var values = pair.values;
            using var counts = pair.counts;
            Assert.AreEqual(0L, distinct.strides[0]);
            Assert.AreEqual(0L, values.strides[0]);
            Assert.AreEqual(0L, counts.strides[0]);
        }
    }

    [TestMethod]
    public void IndexGridMatchesRowsAndColumns()
    {
        foreach (int width in new[] { 0, 1, 31, 32, 33, 511, 512, 513 })
        {
            using NDArray grid = np.indices(new Shape(37, width));
            Assert.AreEqual(NPTypeCode.Int64, grid.typecode);
            var items = grid.ToArray<long>();
            Assert.AreEqual(2 * 37 * width, items.Length);
            for (int i = 0; i < 37 * width; i++)
            {
                Assert.AreEqual((long)(i / width), items[i]);
                Assert.AreEqual((long)(i % width), items[37 * width + i]);
            }
        }
    }
}
