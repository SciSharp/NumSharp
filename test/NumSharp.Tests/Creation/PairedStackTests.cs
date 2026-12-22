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
