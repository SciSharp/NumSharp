using System;
using System.Linq;
using System.Numerics;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Fuzz;

[TestClass]
[TestCategory("FuzzMatrix")]
public class TangentOracleTests
{
    // NumPy 2.5.4 on win-x64 and linux-x64.
    [TestMethod]
    public void ByteToHalfResults()
    {
        byte[] points = [0, 1, 2, 7, 127, 128, 255];
        ushort[] a = [0, 14920, 15470, 15799, 15936, 15936, 15940];
        ushort[] t = [0, 15931, 49247, 15097, 17456, 48170, 14515];
        using var x = np.array(Enumerable.Range(0, 8195).Select(i => points[i % points.Length]).ToArray());
        using var atan = np.arctan(x);
        using var tan = np.tan(x);
        Assert.AreEqual(NPTypeCode.Half, atan.typecode);
        Assert.AreEqual(NPTypeCode.Half, tan.typecode);
        var aa = atan.ToArray<Half>();
        var tt = tan.ToArray<Half>();
        for (int i = 0; i < 8195; ++i)
        {
            Assert.AreEqual(a[i % a.Length], BitConverter.HalfToUInt16Bits(aa[i]));
            Assert.AreEqual(t[i % t.Length], BitConverter.HalfToUInt16Bits(tt[i]));
        }
    }

    [TestMethod]
    public void Int16ToSingleIncludingTableMisses()
    {
        short[] points = [-2049, -2048, -1025, -128, 0, 127, 1024, 2047, 2048, 32767];
        float[] a = [-1.57030833f, -1.57030809f, -1.56982076f, -1.56298399f, 0, 1.56292248f,
            1.56981981f, 1.57030785f, 1.57030809f, 1.57076585f];
        float[] t = [-0.811294258f, 0.329625875f, -1.11741829f, 1.04061484f, 0, 4.18589163f,
            -0.160563931f, -3.87769389f, -0.329625875f, 0.190892339f];
        using var x = np.array(Enumerable.Range(0, 65539).Select(i => points[i % points.Length]).ToArray());
        using var atan = np.arctan(x);
        using var tan = np.tan(x);
        Assert.AreEqual(NPTypeCode.Single, atan.typecode);
        Assert.AreEqual(NPTypeCode.Single, tan.typecode);
        var aa = atan.ToArray<float>();
        var tt = tan.ToArray<float>();
        for (int i = 0; i < 65539; ++i)
        {
            int k = i % points.Length;
            Assert.IsTrue(aa[i] >= MathF.BitDecrement(a[k]) && aa[i] <= MathF.BitIncrement(a[k]));
            Assert.IsTrue(tt[i] >= MathF.BitDecrement(t[k]) && tt[i] <= MathF.BitIncrement(t[k]));
        }
    }

    [TestMethod]
    public void LargeIntegersRoundToSignedHalfPi()
    {
        const long cut = 1L << 55;
        long[] signed = [cut, -cut, cut + 1, -cut - 1, long.MinValue, long.MaxValue];
        ulong[] unsigned = [(ulong)cut, 1UL << 63, ulong.MaxValue];
        using var x = np.array(Enumerable.Range(0, 8195).Select(i => signed[i % signed.Length]).ToArray());
        using var y = np.array(Enumerable.Range(0, 8195).Select(i => unsigned[i % unsigned.Length]).ToArray());
        using var a = np.arctan(x);
        using var b = np.arctan(y);
        var left = a.ToArray<double>();
        var right = b.ToArray<double>();
        for (int i = 0; i < 8195; i++)
        {
            const ulong positive = 4609753056924675352, negative = 13833125093779451160;
            Assert.AreEqual(signed[i % signed.Length] < 0 ? negative : positive, BitConverter.DoubleToUInt64Bits(left[i]));
            Assert.AreEqual(positive, BitConverter.DoubleToUInt64Bits(right[i]));
        }
    }

    [TestMethod]
    public void ComplexBranchCutsAndSignedZero()
    {
        Complex[] z = [new(1, 0), new(-1, -0d), new(.25, .875), new(.25, -1.25),
            new(-0d, 1), new(-0d, -1), new(double.PositiveInfinity, -0d)];
        using var x = np.array(z);
        using var a = np.arctan(x);
        using var t = np.tan(x);
        var aa = a.ToArray<Complex>();
        var tt = t.ToArray<Complex>();
        Assert.AreEqual(-0d, aa[1].Imaginary);
        Assert.IsTrue(double.IsNegative(aa[1].Imaginary) && double.IsNegative(tt[1].Imaginary));
        Assert.AreEqual(0.6198501250453823, aa[2].Real, 3e-16);
        Assert.AreEqual(0.9560710227800349, aa[2].Imaginary, 4e-16);
        Assert.AreEqual(0.12479285064760531, tt[2].Real, 1e-16);
        Assert.AreEqual(0.7263354477728385, tt[2].Imaginary, 5e-16);
        Assert.AreEqual(0.06839290870963123, tt[3].Real, 6e-17);
        Assert.AreEqual(-0.8630977063738932, tt[3].Imaginary, 5e-16);
        Assert.AreEqual(double.PositiveInfinity, aa[4].Imaginary);
        Assert.AreEqual(double.NegativeInfinity, aa[5].Imaginary);
        Assert.IsTrue(double.IsNegative(aa[4].Real) && double.IsNegative(aa[5].Real));
        Assert.IsTrue(double.IsNaN(tt[6].Real));
        if (System.Runtime.InteropServices.RuntimeInformation.RuntimeIdentifier == "linux-x64")
        {
            Assert.AreEqual(1.557407724654902, tt[0].Real);
            Assert.AreEqual(long.MinValue, BitConverter.DoubleToInt64Bits(tt[6].Imaginary));
            // Off both axes glibc returns two +NaNs, including for
            // a negative input NaN. On the imaginary axis it preserves y.
            double negativeNaN = BitConverter.UInt64BitsToDouble(0xfff8000000000034);
            using var specials = np.array(new Complex[] { new(negativeNaN, 1), new(-0d, negativeNaN),
                new(-1, double.PositiveInfinity), new(1, negativeNaN) });
            using var specialTan = np.tan(specials);
            var arr = specialTan.ToArray<Complex>();
            foreach (int i in new[] { 0, 3 })
            {
                Assert.AreEqual(0x7ff8000000000000UL, BitConverter.DoubleToUInt64Bits(arr[i].Real));
                Assert.AreEqual(0x7ff8000000000000UL, BitConverter.DoubleToUInt64Bits(arr[i].Imaginary));
            }
            Assert.AreEqual(long.MinValue, BitConverter.DoubleToInt64Bits(arr[1].Real));
            Assert.AreEqual(0xfff8000000000034UL, BitConverter.DoubleToUInt64Bits(arr[1].Imaginary));
            Assert.AreEqual(long.MinValue, BitConverter.DoubleToInt64Bits(arr[2].Real));
            Assert.AreEqual(1d, arr[2].Imaginary);
        }
        else if (OperatingSystem.IsWindows())
        {
            Assert.AreEqual(1.5574077246549023, tt[0].Real);
            Assert.IsTrue(double.IsNaN(tt[6].Imaginary));
        }
    }
}
