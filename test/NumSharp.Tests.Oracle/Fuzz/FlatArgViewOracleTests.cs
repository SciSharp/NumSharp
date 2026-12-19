using System;
using System.Linq;
using System.Numerics;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Fuzz;

[TestClass]
public class FlatArgViewOracleTests
{
    private static void Check(NDArray a, long max, long min)
    {
        using var high = np.argmax(a, axis: (NDAxis?)null);
        using var low = np.argmin(a, keepdims: true);
        Assert.AreEqual(NPTypeCode.Int64, high.typecode);
        Assert.AreEqual(NPTypeCode.Int64, low.typecode);
        Assert.AreEqual(0, high.ndim);
        CollectionAssert.AreEqual(Enumerable.Repeat(1L, a.ndim).ToArray(), low.shape);
        Assert.AreEqual(max, high.GetAtIndex<long>(0), $"argmax {a.typecode}");
        Assert.AreEqual(min, low.GetAtIndex<long>(0), $"argmin {a.typecode}");
    }

    [TestMethod]
    [TestCategory("FuzzMatrix")]
    public void RavelAxisIndexInLogicalOrder()
    {
        // NumPy 2.5.4: x = ((np.arange(37*1025)*37+1)%113).reshape(37,1025).astype(dt)
        // All values fit int8. Char follows uint16 and the Decimal values are exact integers.
        using var source = np.array(Enumerable.Range(0, 37 * 1025).Select(i => (i * 37 + 1) % 113).ToArray());
        using var matrix = source.reshape(37, 1025);
        foreach (var type in new[] {
            NPTypeCode.Boolean, NPTypeCode.Byte, NPTypeCode.SByte, NPTypeCode.Int16, NPTypeCode.UInt16,
            NPTypeCode.Int32, NPTypeCode.UInt32, NPTypeCode.Int64, NPTypeCode.UInt64, NPTypeCode.Char,
            NPTypeCode.Half, NPTypeCode.Single, NPTypeCode.Double, NPTypeCode.Decimal, NPTypeCode.Complex })
        {
            using var x = matrix.astype(type);
            bool boolean = type == NPTypeCode.Boolean;
            using var step = x[":,::2"];
            using var rev = x["::-1,::-3"];
            using var t = x.T;
            using var offset = x[":,1:"];
            using var firstColumn = x[":,:1"];
            using var column = np.broadcast_to(firstColumn, new Shape(37, 129));
            using var top = x["0,::2"];
            using var row = np.broadcast_to(top, new Shape(9, 513));
            using var odd = x[":,1::2"];
            using var sliced = np.expand_dims(odd, 1);
            using var middle = np.broadcast_to(sliced, new Shape(37, 7, 512));
            Check(step, boolean ? 0 : 58, 29);
            Check(rev, boolean ? 0 : 22, 79);
            Check(t, boolean ? 0 : 111, 81);
            Check(offset, boolean ? 0 : 2, 57);
            Check(column, boolean ? 0 : 3741, 0);
            Check(row, boolean ? 0 : 58, 29);
            Check(middle, boolean ? 0 : 1, 85);
        }
    }

    [TestMethod]
    [TestCategory("FuzzMatrix")]
    public void AllHalfEncodingsAndComplexNaNComponents()
    {
        // x = ((np.arange(65536,dtype='u4')*40503+12345)&65535).astype('u2').view('f2').reshape(128,512)
        // Evaluate both x and np.nan_to_num(x), including finite ties after replacing infinities.
        var words = new ushort[65536];
        foreach (bool finite in new[] { false, true })
        {
            for (int i = 0; i < words.Length; i++)
            {
                ushort bits = unchecked((ushort)(i * 40503 + 12345));
                if (finite && (bits & 0x7fff) >= 0x7c00)
                    bits = (bits & 0x7fff) == 0x7c00 ? (ushort)((bits & 0x8000) | 0x7bff) : (ushort)0;
                words[i] = bits;
            }
            using var raw = np.array(words);
            using var flat = raw.view(np.float16);
            using var a = flat.reshape(128, 512);
            using var reversed = a["::-1,::-1"];
            using var step = a[":,1::2"];
            using var t = a.T;
            using var line = flat["::-1"];
            Check(reversed, finite ? 149 : 43, finite ? 2318 : 43);
            Check(step, finite ? 15224 : 5, finite ? 31608 : 5);
            Check(t, finite ? 30907 : 10, finite ? 30971 : 10);
            Check(line, finite ? 149 : 43, finite ? 2318 : 43);
        }
        using var z = np.array(new Complex[,] {
            { 2, new Complex(1, double.NaN), 3 },
            { new Complex(double.NaN, 2), new Complex(5, 2), new Complex(6, 3) } });
        using var transposed = z.T;
        using var backwards = z["::-1,::-1"];
        Check(transposed, 1, 1);
        Check(backwards, 2, 2);
    }
}
