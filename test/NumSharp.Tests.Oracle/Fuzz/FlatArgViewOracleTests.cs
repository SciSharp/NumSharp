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
    public void TransposedInt32FirstMaximum()
    {
        // NumPy 2.5.4. a = np.full((33,257), -7, dtype=np.int32)
        // a[0,76] = a[0,241] = a[8,0] = a[32,50] = a[32,231] = 7
        // The physical maximum in column zero loses to a[0,76] in C order.
        const int rows = 33, cols = 257;
        var data = Enumerable.Repeat(-7, rows * cols).ToArray();
        data[76 * rows] = data[241 * rows] = data[8] = data[50 * rows + 32] = data[231 * rows + 32] = 7;
        using var raw = np.array(data);
        using var columns = raw.reshape(cols, rows);
        using var a = columns.T;
        a.setflags(write: false);
        using var outer = a["::-1,:"];
        using var inner = a[":,::-1"];
        using var both = a["::-1,::-1"];
        Check(a, 76, 0);
        Check(outer, 50, 0);
        Check(inner, 15, 0);
        Check(both, 25, 0);
    }

    [TestMethod]
    [TestCategory("FuzzMatrix")]
    public void OffsetUInt32AndFortranInt8Minima()
    {
        // NumPy 2.5.4. The zero padding must not win over the last logical zero.
        const int pitch = 258;
        var words = Enumerable.Repeat(1u, 33 * pitch).ToArray();
        for (int i = 0; i < words.Length; i += pitch) words[i] = 0;
        words[^1] = 0;
        using var data = np.array(words);
        using var matrix = data.reshape(33, pitch);
        using var offset = matrix[":,1:"];
        Check(offset, 0, 8480);

        // f = np.full((546, 15), -106, dtype='i1', order='F')
        // f[26, 8] = f[26, 13] = f[27, 0] = -128
        var bytes = Enumerable.Repeat((sbyte)-106, 546 * 15).ToArray();
        bytes[26 * 15 + 8] = bytes[26 * 15 + 13] = bytes[27 * 15] = sbyte.MinValue;
        using var raw = np.array(bytes);
        using var c = raw.reshape(546, 15);
        using var f = c.copy('F');
        f.setflags(write: false);
        using var outer = f["::-1,:"];
        using var inner = f[":,::-1"];
        using var both = f["::-1,::-1"];
        Check(f, 0, 398);
        Check(outer, 0, 7770);
        Check(inner, 0, 391);
        Check(both, 0, 7784);
    }

    [TestMethod]
    [TestCategory("FuzzMatrix")]
    public void IntegerMatricesInPhysicalAndLogicalOrder()
    {
        // NumPy 2.5.4. x = np.full((67,n),3,dtype=dt), x[1,-1] = x[2,0] = 9,
        // x[3,-1] = x[4,0] = 0. A Fortran walk meets the wrong ties first.
        const int rows = 67;
        foreach (int n in new[] { 2, 3, 7, 15, 31, 32, 33, 65, 127, 256, 512, 513 })
        {
            var data = Enumerable.Repeat(3, rows * n).ToArray();
            data[2 * n - 1] = data[2 * n] = 9;
            data[4 * n - 1] = data[4 * n] = 0;
            using var original = np.array(data);
            using var matrix = original.reshape(rows, n);
            foreach (var code in new[] { NPTypeCode.Boolean, NPTypeCode.Byte, NPTypeCode.SByte,
                NPTypeCode.Int16, NPTypeCode.UInt16, NPTypeCode.Char, NPTypeCode.Int32,
                NPTypeCode.UInt32, NPTypeCode.Int64, NPTypeCode.UInt64 })
            {
                bool boolean = code == NPTypeCode.Boolean;
                using var typed = matrix.astype(code);
                using var f = typed.copy('F');
                f.setflags(write: false);
                using var outer = f["::-1,:"];
                using var inner = f[":,::-1"];
                using var both = f["::-1,::-1"];
                Check(f, boolean ? 0 : 2 * n - 1, 4 * n - 1);
                Check(outer, boolean ? 0 : (rows - 3) * n, (rows - 5) * n);
                Check(inner, boolean ? 0 : n, 3 * n);
                Check(both, boolean ? 0 : (rows - 2) * n - 1, (rows - 4) * n - 1);
            }
        }
    }

    [TestMethod]
    [TestCategory("FuzzMatrix")]
    public void FullWidthIntegerStrides()
    {
        // NumPy 2.5.4. Multiplication and addition in uint64 wrap before the signed view.
        // bits = np.arange(8197, dtype='u8') * np.uint64(0xd1342543de82ef95) + np.uint64(0x873ac472ba9a01ed)
        var bits = new ulong[8197];
        for (int i = 0; i < bits.Length; i++)
            bits[i] = unchecked((ulong)i * 0xd1342543de82ef95UL + 0x873ac472ba9a01edUL);
        using var unsigned = np.array(bits);
        using var signed = unsigned.view(np.int64);
        foreach (var (slice, imax, imin, umax, umin) in new[]
        {
            ("::2", 1499, 3679, 316, 2496), ("::-1", 5291, 838, 7564, 3111),
            ("::-2", 2599, 419, 3782, 1602), ("::3", 11, 2728, 1726, 1695),
            ("::-3", 2721, 4, 1006, 1037), ("::7", 415, 998, 753, 77),
            ("::-7", 716, 133, 1054, 471)
        })
        {
            using var a = signed[slice];
            using var b = unsigned[slice];
            Check(a, imax, imin);
            Check(b, umax, umin);
        }
    }

    [TestMethod]
    [TestCategory("FuzzMatrix")]
    public void ShortComplexRowsInBothDirections()
    {
        // np.full((17, 2*n-1), 4+0j)[:, ::2]. Flip axes after assigning the extrema.
        foreach (int n in new[] { 2, 3, 7, 15, 31, 32, 33, 48, 63, 64 })
        {
            int width = 2 * n - 1;
            var values = Enumerable.Repeat(new Complex(4, 0), 17 * width).ToArray();
            values[3 * width - 1] = new Complex(4, 2);
            values[5 * width] = new Complex(4, -5);
            using (var a = np.array(values))
            using (var matrix = a.reshape(17, width))
            using (var x = matrix[":,::2"])
            using (var back = x[":,::-1"])
            {
                Check(x, 3 * n - 1, 5 * n);
                Check(back, 2 * n, 6 * n - 1);
            }
            values[6 * width + 2] = new Complex(-100, double.NaN);
            values[8 * width] = new Complex(double.NaN, 3);
            using var raw = np.array(values);
            using var m = raw.reshape(17, width);
            using var step = m[":,::2"];
            using var reverse = step[":,::-1"];
            using var both = step["::-1,::-1"];
            Check(step, 6 * n + 1, 6 * n + 1);
            Check(reverse, 7 * n - 2, 7 * n - 2);
            Check(both, 9 * n - 1, 9 * n - 1);
        }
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
