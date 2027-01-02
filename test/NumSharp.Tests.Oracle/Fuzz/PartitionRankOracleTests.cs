using System;
using System.Linq;
using System.Numerics;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Fuzz;

[TestClass]
[TestCategory("FuzzMatrix")]
public class PartitionRankOracleTests
{
    // NumPy 2.4.2 and 2.5.4, little-endian inputs:
    // u = (np.arange(1, 3*4099+1, dtype='u8') * np.uint64(0x9e3779b97f4a7c15)).reshape(3, 4099)
    // a = u.astype(dtype) for integer dtypes
    // np.partition(a, 1373)[:, 1373]
    // np.take_along_axis(a, np.argpartition(a, 1373), -1)[:, 1373]
    [TestMethod]
    public void SingleRankAcrossWordsAndFullWidthIntegers()
    {
        Check(x => x % 2 != 0, false, false, false);
        Check(x => unchecked((sbyte)x), (sbyte)-43, (sbyte)-43, (sbyte)-43);
        Check(x => unchecked((byte)x), (byte)85, (byte)85, (byte)85);
        Check(x => unchecked((short)x), (short)-10783, (short)-10874, (short)-10765);
        Check(x => unchecked((ushort)x), (ushort)21995, (ushort)21893, (ushort)21982);
        Check(x => unchecked((char)x), (char)21995, (char)21893, (char)21982);
        Check(x => unchecked((int)x), -698910488, -699858775, -719893124);
        Check(x => unchecked((uint)x), 1446808593U, 1448213062U, 1428178713U);
        Check(x => unchecked((long)x), -3038267738115625193L, -3049818611954251770L, -3034321488492645111L);
        Check(x => x, 6181534882423137818UL, 6183508007234627859UL, 6177122841216536835UL);
        // Decimal preserves the signed int32 order after exact scaling.
        Check(x => unchecked((int)x) / 1000m, -698910.488m, -699858.775m, -719893.124m);
    }

    [TestMethod]
    public void SingleRankWithTies()
    {
        // ((u % 1024).astype('i8') - 512) / 8
        static double Real(ulong x) => ((int)(x % 1024) - 512) / 8.0;
        Check(x => (Half)Real(x), (Half)(-21.25), (Half)(-21.25), (Half)(-21.25));
        Check(x => (float)Real(x), -21.25f, -21.25f, -21.25f);
        Check(Real, -21.25, -21.25, -21.25);
        // (u % 101).astype('i8') - 50 + 1j * ((u >> 19) % 53)
        Check(x => new Complex((int)(x % 101) - 50, (x >> 19) % 53),
              new Complex(-17, 41), new Complex(-17, 50), new Complex(-17, 38));
    }

    private static void Check<T>(Func<ulong, T> convert, params T[] expected) where T : unmanaged
    {
        const int n = 4099, k = 1373;
        var input = Enumerable.Range(1, 3 * n).Select(i => convert(unchecked((ulong)i * 0x9e3779b97f4a7c15UL))).ToArray();
        using var flat = np.array((T[])input.Clone());
        using var matrix = flat.reshape(3, n);
        using var view = matrix.T;
        using var values = np.partition(view, k - n, axis: 0);
        using var positions = np.argpartition(view, k, axis: 0);
        Assert.AreEqual(NPTypeCode.Int64, positions.typecode);
        Assert.AreEqual(view.typecode, values.typecode);
        var actual = values.ToArray<T>();
        var indices = positions.ToArray<long>();
        for (int col = 0; col < 3; col++)
        {
            var index = indices[3 * k + col];
            Assert.IsTrue((ulong)index < n);
            Assert.AreEqual(expected[col], input[col * n + index]);
            Assert.AreEqual(expected[col], actual[3 * k + col]);
        }
    }
}
