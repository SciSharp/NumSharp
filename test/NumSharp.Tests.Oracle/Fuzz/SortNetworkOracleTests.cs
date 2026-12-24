using System;
using System.Linq;
using System.Security.Cryptography;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Fuzz;

[TestClass]
[TestCategory("FuzzMatrix")]
public class SortNetworkOracleTests
{
    // NumPy 2.5.4, little endian. These digests include every result byte.
    private static string Digest(NDArray a) => Convert.ToHexString(SHA256.HashData(a.tobytes()));

    [TestMethod]
    public void ShortRowsAndEveryPaddedTail()
    {
        // Hash the concatenation of np.sort(x.astype(dtype)).tobytes(), n = 8..64.
        static string Check(NPTypeCode type)
        {
            using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
            for (int n = 8; n <= 64; n++)
            {
                using var raw = np.array(Enumerable.Range(0, n)
                    .Select(i => (i * i * 11 + 17 * i + 37 * n) % 31 - 15).ToArray());
                using var a = raw.astype(type);
                using var sorted = np.sort(a);
                Assert.AreEqual(type, sorted.typecode);
                hash.AppendData(sorted.tobytes());
                a.sort(stable: true);
                CollectionAssert.AreEqual(sorted.tobytes(), a.tobytes());
            }
            return Convert.ToHexString(hash.GetHashAndReset());
        }

        Assert.AreEqual("8B8269989F77A263150CA299784CE1EAABA2DCDB41ACDFDF981266AD3C34A0E6", Check(NPTypeCode.Int32));
        Assert.AreEqual("8BDDA38A3AF65246F4BFDBD07CCBEE63C320A23A5C7B5D4DC35863F88272F496", Check(NPTypeCode.UInt32));
        Assert.AreEqual("8F72FBCE07E995A5867C204082F281F9E8DDBC0C863A5D01729B0E95E30111B3", Check(NPTypeCode.Half));
        Assert.AreEqual("7BD97D233EB3C84B22C19D2F21312EB9CE59C5188AC4F8EABC8AE280FE1AC201", Check(NPTypeCode.Single));
        Assert.AreEqual("C84982BC613FA16B4B5738853FCF46EE9BC18EF39943E03312147DD16D8607F1", Check(NPTypeCode.Double));
    }

    [TestMethod]
    public void StableHalfSortPreservesAllEncodings()
    {
        // ((arange(65536, dtype='u4') * 40503 + 17) & 65535).astype('u2').view('f2')
        using var raw = np.array(Enumerable.Range(0, 65536).Select(i => unchecked((ushort)(i * 40503 + 17))).ToArray());
        using var input = raw.view(np.float16);
        using var sorted = np.sort(input, stable: true);
        Assert.AreEqual("C72A452DC6FABE532AB7B641B0FA6DB9CE45CAA627C86E7E7C6831E7E1932401", Digest(sorted));
    }

    [TestMethod]
    public void BooleanNoncanonicalBytesSurvive()
    {
        // np.arange(256, dtype='u1')[::-1].copy().view('?')
        using var bytes = np.array(Enumerable.Range(0, 256).Select(i => (byte)(255 - i)).ToArray());
        using var input = bytes.view(np.bool_);
        using var sorted = np.sort(input);
        Assert.AreEqual("40AFF2E9D2D8922E47AFD4648E6967497158785FBD1DA870E7110266BF944880", Digest(sorted));
        input.sort(stable: true);
        Assert.AreEqual(Digest(sorted), Digest(input));
    }
}
