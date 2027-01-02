using System;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Creation;

[TestClass]
public class DiagonalAllocationTests
{
    [TestMethod]
    public void NumericDiagonalsReplaceAllBytesInDirtyStorage()
    {
        foreach (var type in new[] { NPTypeCode.Boolean, NPTypeCode.SByte, NPTypeCode.Byte,
            NPTypeCode.Int16, NPTypeCode.UInt16, NPTypeCode.Char, NPTypeCode.Int32, NPTypeCode.UInt32,
            NPTypeCode.Int64, NPTypeCode.UInt64, NPTypeCode.Half, NPTypeCode.Single,
            NPTypeCode.Double, NPTypeCode.Decimal, NPTypeCode.Complex })
        {
            // Every width from 1 to 16 bytes falls inside the allocation window.
            int side = type is NPTypeCode.Boolean or NPTypeCode.Byte or NPTypeCode.SByte ? 367 : 317;
            using var ones = np.ones(new Shape(2 * side - 3), type);
            using var v = ones["::-2"];
            byte[] one = ones.tobytes().AsSpan(0, ones.itemsize).ToArray();
            foreach (int offset in new[] { -1, 1 })
            {
                Poison(type, side, side);
                using (var a = np.diag(v, offset))
                    Check(a, type, side, side, offset, one, 'C');
                Poison(type, side, side);
                using (var a = np.diagflat(v, offset))
                    Check(a, type, side, side, offset, one, 'C');
                foreach (char order in "CF")
                {
                    Poison(type, side, side + 2);
                    using var eye = np.eye(side, side + 2, offset, type, order);
                    Check(eye, type, side, side + 2, offset, one, order);
                }
            }
        }
    }

    [TestMethod]
    public void CutoffsEmptyAndOutOfRangeDiagonals()
    {
        foreach (int n in new[] { 127, 128, 129, 511, 512, 513 })
        {
            Poison(NPTypeCode.Double, n, n);
            using var identity = np.identity(n);
            Check(identity, NPTypeCode.Double, n, n, 0, BitConverter.GetBytes(1d), 'C');
            Poison(NPTypeCode.Double, n, n);
            using var allZeros = np.eye(n, k: n);
            Assert.IsTrue(allZeros.tobytes().AsSpan().IndexOfAnyExcept((byte)0) < 0);
        }
        using var empty = np.empty(new Shape(0), NPTypeCode.Int32);
        using var square = np.diag(empty, k: -317);
        Assert.IsTrue(square.tobytes().AsSpan().IndexOfAnyExcept((byte)0) < 0);
    }

    private static unsafe void Poison(NPTypeCode dtype, int m, int n)
    {
        using var dirty = np.empty(new Shape(m, n), dtype);
        new Span<byte>(dirty.Unsafe.Address, checked(m * n * dirty.itemsize)).Fill(0xff);
    }

    private static void Check(NDArray result, NPTypeCode type, int m, int n, int offset, byte[] one, char order)
    {
        Assert.AreEqual(type, result.typecode);
        CollectionAssert.AreEqual(new long[] { m, n }, result.shape);
        Assert.IsTrue(result.flags.writeable && result.flags.owndata);
        Assert.AreEqual(order == 'F', result.flags.f_contiguous);
        Assert.AreEqual(order == 'C', result.flags.c_contiguous);
        var expected = new byte[m * n * one.Length];
        for (int row = 0; row < m; row++)
        {
            int col = row + offset;
            if (col >= 0 && col < n)
                one.CopyTo(expected, (row * n + col) * one.Length);
        }
        Assert.IsTrue(result.tobytes().AsSpan().SequenceEqual(expected), $"{type}, k={offset}, {order}");
    }
}
