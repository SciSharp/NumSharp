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
