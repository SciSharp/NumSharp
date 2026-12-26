using System;
using System.Linq;
using System.Numerics;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Math;

[TestClass]
public class ArithmeticScalarTests
{
    [TestMethod]
    public void LiteralsOnEitherSideRetainTheArrayTypeAndOrder()
    {
        Check<sbyte>(); Check<byte>(); Check<short>(); Check<ushort>();
        Check<int>(); Check<uint>(); Check<long>(); Check<ulong>();
        Check<Half>(); Check<float>(); Check<double>(); Check<Complex>();
    }

    private static void Check<T>() where T : unmanaged, INumberBase<T>
    {
        // NumPy 2.4.2, np.asfortranarray(np.resize([1,8,12,2,11,4], (43,39))).
        int[] cycle = [1, 8, 12, 2, 11, 4];
        int[] raw = Enumerable.Range(0, 43 * 39).Select(i => cycle[i % cycle.Length]).ToArray();
        using var root = np.array(raw.Select(T.CreateChecked).ToArray());
        using var c = root.reshape(43, 39);
        using var f = np.asfortranarray(c);
        foreach (var source in new[] { c, f })
        {
            source.setflags(write: false);
            using var sum = source + 5;
            using var diff = 5 - source;
            using var product = source * 2;
            Assert.AreEqual(source.typecode, sum.typecode);
            Assert.AreEqual(source.typecode, diff.typecode);
            Assert.AreEqual(source.typecode, product.typecode);
            Assert.AreEqual(source.Shape.IsFContiguous, product.Shape.IsFContiguous);
            CollectionAssert.AreEqual(raw.Select(i => T.CreateChecked(i + 5)).ToArray(), sum.ToArray<T>());
            CollectionAssert.AreEqual(raw.Select(i => T.CreateTruncating(5 - i)).ToArray(), diff.ToArray<T>());
            CollectionAssert.AreEqual(raw.Select(i => T.CreateChecked(2 * i)).ToArray(), product.ToArray<T>());
        }
    }

    [TestMethod]
    public void CheckIntegerBoundsBeforeNarrowing()
    {
        using var x = np.array(new byte[] { 1, 17, 255 });
        Assert.ThrowsException<OverflowError>(() => { using var ignored = x + 256; });
        Assert.ThrowsException<OverflowError>(() => { using var ignored = -1 - x; });
        CollectionAssert.AreEqual(new byte[] { 1, 17, 255 }, x.ToArray<byte>());
    }

    [TestMethod]
    public void AStrongScalarWithAnOffsetUsesItsOwnValue()
    {
        using var root = np.array(new[] { 15, 5, 32 });
        using var scalar = root[1];
        using var a = np.array(new[] { 2L, 6L, 17L });
        using var right = np.multiply(a, scalar);
        using var left = np.subtract(scalar, a);
        CollectionAssert.AreEqual(new long[] { 10, 30, 85 }, right.ToArray<long>());
        CollectionAssert.AreEqual(new long[] { 3, -1, -12 }, left.ToArray<long>());
    }
}
