using System;
using System.Linq;
using System.Security.Cryptography;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Fuzz;

[TestClass]
[TestCategory("FuzzMatrix")]
public class GroupOptimizationOracleTests
{
    // NumPy 2.4.2 and 2.5.4. hashlib.sha256(a.tobytes(order="C")).hexdigest()
    private static void Check(NDArray value, string digest)
    {
        using (value)
            Assert.AreEqual(digest, Convert.ToHexString(SHA256.HashData(value.tobytes())).ToLowerInvariant());
    }

    [TestMethod]
    public void HalfLogIncludesEveryNegativeNumberAndAllNaNPayloads()
    {
        // np.log(np.arange(65536, dtype="u2").view("f2")) and
        // np.log(np.arange(-128, 128, dtype="i1")), same digests on Linux and Windows.
        var bits = Enumerable.Range(0, 65536).Select(i => BitConverter.UInt16BitsToHalf((ushort)i)).ToArray();
        using var half = np.array(bits);
        using var signed = np.array(Enumerable.Range(-128, 256).Select(i => (sbyte)i).ToArray());
        Check(np.log(half), "318f574e6b28152fbca7189ebf134e91b2b4be3c14fdcac1a11a41a53b420d9d");
        Check(np.log(signed), "2eeaaa47e558cca4cc2b243f6b003c8f26fafb1f9342bed78b507fd11b9df2b6");
    }

    [TestMethod]
    public void DoubleExp2AtEveryIntegerPowerIncludingUnderflowAndOverflow()
    {
        // np.exp2(np.arange(-1075, 1025, dtype="f8"))
        const string expected = "22312136d80673deaf7a77f13bf34094ec6396938ea029fbb7c42df8a5793541";
        var values = Enumerable.Range(-1075, 2100).Select(i => (double)i).ToArray();
        using var input = np.array(values);
        using var padded = np.array(values.SelectMany(x => new[] { 2.0, x }).ToArray());
        using var step = padded["1::2"];
        Check(np.exp2(input), expected);
        Check(np.exp2(step), expected);
    }

    [TestMethod]
    public void DoubleAtan2SignedAxesAndInfinity()
    {
        // a = np.array([0., -0., 1., -1., np.inf, -np.inf])
        // i = np.arange(519). Hash np.arctan2(a[i%6], a[(i//6)%6]).
        double[] a = { 0.0, -0.0, 1.0, -1.0, double.PositiveInfinity, double.NegativeInfinity };
        using var y = np.array(Enumerable.Range(0, 519).Select(i => a[i % 6]).ToArray());
        using var x = np.array(Enumerable.Range(0, 519).Select(i => a[i / 6 % 6]).ToArray());
        Check(np.arctan2(y, x), "a97aeabe073c6af84c97182d84b08a4299be64209e7ad21e7a924d9d61c73ab4");
    }

    [TestMethod]
    public void DoubleAtan2AllQuadrantsAndOddTail()
    {
        // i = np.arange(32)
        // np.arctan2((73*i+11)%257-128., (61*i+5)%263-131.) on Windows.
        // Linux SVML and the host scalar libm may differ in the last bit.
        double[] expected =
        {
            -2.393214606066275, -2.546523029884252, 1.7078625011050843, 1.0612040619859708,
            -0.6073052251662507, -3.0348569809406576, 1.9157985040020018, -1.264120007393214,
            -0.44324227831426805, 2.894330889407033, 1.9720251257997454, -1.3508820515522728,
            -0.14888994760949725, 2.677945044588987, -2.031186618325697, -1.5707963267948966,
            0.3605660004781059, 0.6666928262542713, -2.3086113869153615, -2.473303234759209,
            0.9440534255838497, -0.8854991548154129, -2.6500638252248128, 2.65711472455277,
            1.3283493038290413, -0.8253768505207384, -2.990217209855767, 2.3740497353318974,
            1.5395564933646284, -0.711154711745867, 0.13411078259227596, 2.272056249661174,
        };
        var indices = Enumerable.Range(0, 519).Select(i => i % 32).ToArray();
        using var y = np.array(indices.Select(i => (73 * i + 11) % 257 - 128.0).ToArray());
        using var x = np.array(indices.Select(i => (61 * i + 5) % 263 - 131.0).ToArray());
        using var actual = np.arctan2(y, x);
        Assert.AreEqual(NPTypeCode.Double, actual.typecode);
        var angles = actual.ToArray<double>();
        Assert.AreEqual(indices.Length, angles.Length);
        for (int i = 0; i < angles.Length; ++i)
        {
            double angle = expected[indices[i]];
            if (OperatingSystem.IsWindows())
                Assert.AreEqual(angle, angles[i]);
            else
                Assert.IsTrue(angles[i] >= Math.BitDecrement(angle) && angles[i] <= Math.BitIncrement(angle));
        }
    }

    [TestMethod]
    public void VectorRangesMatchNumpyAfterWrapAndAtOddTails()
    {
        // np.arange(100003, dtype=d) for the four modular widths.
        foreach (var (type, digest) in new[]
        {
            (NPTypeCode.Byte, "cec3a8fe244db4929c2213d28d360391c86c847e5083efa2000597fb8671dc74"),
            (NPTypeCode.UInt16, "7dad6df3e6f2d920a08567545f4b16eed1536fb52adb61e55688dbaa83e6ddbb"),
            (NPTypeCode.Int32, "536c6062fa46f6c1bc3751fd022d6fd684e42436ec5ac315992210da709f32e4"),
            (NPTypeCode.Int64, "2a53948215c88d37d4b27efa32af4d619d82bb655b9b0e66deca4f21999eb4c8")
        })
            Check(np.arange(100003, dtype: type), digest);
        Check(np.arange(0.1, 22.0, 0.03, np.float32), "dce69dd25a8ebe7cb85dedae64698ec622ba681dac88149d6cff2732e2a0b858");
        Check(np.arange(38.8, -287.2, -0.35, np.float64), "31e4fc4eeeddd56d142ca49d69448fafa0d747a280154f95bbb1d28e0833bf37");
    }
}
