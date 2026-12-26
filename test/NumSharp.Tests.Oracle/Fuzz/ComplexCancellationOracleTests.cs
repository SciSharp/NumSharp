using System;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Fuzz;

[TestClass]
[TestCategory("FuzzMatrix")]
public class ComplexCancellationOracleTests
{
    // NumPy 2.5.4 win-amd64. np.expm1(np.arange(-65536,49153,dtype=t) * t(2**-17)).
    // The odd length exercises the scalar tail as well as complete vector blocks.
    [TestMethod]
    public void WindowsExpm1Band()
    {
        if (RuntimeInformation.RuntimeIdentifier != "win-x64") return;
        var doubles = new double[114689];
        var singles = new float[doubles.Length];
        for (int i = 0; i < doubles.Length; ++i)
            doubles[i] = singles[i] = (i - 65536) / 131072f;
        using var x = np.array(doubles);
        using var y = np.array(singles);
        using var d = np.expm1(x);
        using var f = np.expm1(y);
        Assert.AreEqual("ABBD9257A93F80F7154FC1D66D0D71471EB63AEE1608BE48B62EB532E9DBC4D3",
            Convert.ToHexString(SHA256.HashData(d.tobytes())));
        Assert.AreEqual("3F732BCC5A9F5C820865842F4BC51C3AC5BEF414EB837489EF96387A5786D4A9",
            Convert.ToHexString(SHA256.HashData(f.tobytes())));
    }

    // np.arcsin, arccos, arcsinh and arccosh at the branch points.
    // NumPy 2.5.4 on win-amd64 and glibc x86-64 gives sqrt(2**-1074) = 2**-537.
    [TestMethod]
    public void ComplexBranchPointSubnormals()
    {
        double t = System.Math.ScaleB(1.0, -537);
        using var z = np.array(new Complex[] { new(1, -double.Epsilon), new(-1, double.Epsilon) });
        using var swap = np.array(new Complex[] { new(-double.Epsilon, 1), new(double.Epsilon, -1) });
        using var asin = np.arcsin(z);
        using var acos = np.arccos(z);
        using var asinh = np.arcsinh(swap);
        using var acosh = np.arccosh(z);
        CollectionAssert.AreEqual(new Complex[] { new(System.Math.PI / 2, -t), new(-System.Math.PI / 2, t) }, asin.ToArray<Complex>());
        CollectionAssert.AreEqual(new Complex[] { new(t, t), new(System.Math.PI, -t) }, acos.ToArray<Complex>());
        CollectionAssert.AreEqual(new Complex[] { new(-t, System.Math.PI / 2), new(t, -System.Math.PI / 2) }, asinh.ToArray<Complex>());
        CollectionAssert.AreEqual(new Complex[] { new(t, -t), new(t, System.Math.PI) }, acosh.ToArray<Complex>());
    }

    [TestMethod]
    public void ComplexAccumulateFirstValue()
    {
        // A product with the identity would corrupt the real part of the first element.
        var start = new Complex(-System.Math.ScaleB(1.0, -1022), double.PositiveInfinity);
        using var row = np.array(new Complex[] { start, new(double.Epsilon, -1) });
        using var repeated = np.broadcast_to(row, new Shape(3, 2));
        using var columns = repeated.T;
        using var flat = np.cumprod(row);
        using var last = np.cumprod(repeated, axis: -1);
        using var first = np.cumprod(columns, axis: 0);
        var product = new Complex(double.PositiveInfinity, double.PositiveInfinity);
        CollectionAssert.AreEqual(new[] { start, product }, flat.ToArray<Complex>());
        CollectionAssert.AreEqual(new[] { start, product, start, product, start, product }, last.ToArray<Complex>());
        CollectionAssert.AreEqual(new[] { start, start, start, product, product, product }, first.ToArray<Complex>());
    }

    [TestMethod]
    public void ComplexPowerScaleOverflow()
    {
        // np.power(z,z) with a scale that cannot be split into separate exp and pow factors.
        using var z = np.array(new Complex[] { new(0, -double.MaxValue), new(-0.0, double.MaxValue),
            new(-double.MaxValue, 0), new(double.MaxValue, -0.0) });
        using var power = np.power(z, z);
        var a = power.ToArray<Complex>();
        CollectionAssert.AreEqual(new Complex[] { 0, 0, 0, new(double.PositiveInfinity, 0) }, a);
        Assert.AreEqual(1UL << 63, BitConverter.DoubleToUInt64Bits(a[0].Imaginary));
        Assert.AreEqual(1UL << 63, BitConverter.DoubleToUInt64Bits(a[2].Imaginary));
    }

    [TestMethod]
    public void LinuxComplexOverflowComponents()
    {
        if (RuntimeInformation.RuntimeIdentifier != "linux-x64") return;
        double inf = double.PositiveInfinity;
        using var z = np.array(new Complex[] { new(double.MaxValue, -0.0), new(0, -double.MaxValue),
            new(-inf, .5), new(.5, inf) });
        using var exponent = np.exp(z);
        using var exponent2 = np.exp2(z);
        using var root = np.sqrt(z);
        using var hyperbolic = np.cosh(z);
        using var cosine = np.cos(z);
        foreach (var result in new[] { exponent, exponent2 })
        {
            var first = result.ToArray<Complex>()[0];
            Assert.AreEqual(inf, first.Real);
            Assert.AreEqual(1UL << 63, BitConverter.DoubleToUInt64Bits(first.Imaginary));
        }
        var squareRoot = root.ToArray<Complex>()[1];
        Assert.AreEqual(9.480751908109176e153, squareRoot.Real, 2e138);
        Assert.AreEqual(-9.480751908109176e153, squareRoot.Imaginary, 2e138);
        Assert.AreEqual(new Complex(inf, -inf), hyperbolic.ToArray<Complex>()[2]);
        Assert.AreEqual(new Complex(inf, -inf), cosine.ToArray<Complex>()[3]);
    }

    // np.expm1(z).view(np.uint64) on win-amd64. The subtraction in the
    // real component magnifies an error in the real expm1 by up to 1024 ULP.
    [TestMethod]
    public void WindowsComplexExpm1()
    {
        if (RuntimeInformation.RuntimeIdentifier != "win-x64") return;
        using var z = np.array(new Complex[]
        {
            new(.1875, .59375), new(.03125, .25), new(.09375, .4375), new(.25, .625),
            new(-0.0, -0.0), new(-.5, .5), new(.4054651081079838, .625)
        });
        using var result = np.expm1(z);
        Assert.AreEqual(NPTypeCode.Complex, result.typecode);
        CollectionAssert.AreEqual(new ulong[]
        {
            0xBF2C8EE8A2450000, 0x3FE59866303057E9, 0xBF35B132F42E7E00, 0x3FD056232681BE59,
            0xBF7520DC5C008710, 0x3FDDC7C25ECD0851, 0x3FA524EA043F72E0, 0x3FE80A7BDF1EE959,
            0x8000000000000000, 0x8000000000000000, 0xBFDDEF1CCDDBB149, 0x3FD29C3E177FEB63,
            0x3FCBB4759166FE37, 0x3FEC15ACDFCC5D99
        }, MemoryMarshal.Cast<byte, ulong>(result.tobytes().AsSpan()).ToArray());
    }

    // np.log10(z).view(np.uint64), NumPy 2.5.4 on glibc x86-64.
    [TestMethod]
    public void LinuxLog10NearUnitCircle()
    {
        if (RuntimeInformation.RuntimeIdentifier != "linux-x64") return;
        using var z = np.array(new Complex[]
        {
            new(.5945196104305186, -.8163277864503184), new(.7037019492481562, -.7175465528902594),
            new(.991534508510755, -.13425991461645026)
        });
        using var result = np.log10(z);
        Assert.AreEqual(NPTypeCode.Complex, result.typecode);
        ulong[] expected = { 0x3F717A47723253C2, 0xBFDA2A12939C8A18, 0x3F61D29E7B28A381,
            0xBFD619CBDE6F49AD, 0x3F3096E386DA2E4C, 0xBFADED3EE0062013 };
        var actual = MemoryMarshal.Cast<byte, ulong>(result.tobytes().AsSpan());
        Assert.AreEqual(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; ++i)
            Assert.IsTrue(actual[i] >= expected[i] - 4 && actual[i] <= expected[i] + 4,
                $"word {i} expected {expected[i]:X16}, got {actual[i]:X16}");
    }
}
