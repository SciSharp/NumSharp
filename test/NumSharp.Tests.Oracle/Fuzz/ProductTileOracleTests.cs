using System;
using System.Linq;
using System.Security.Cryptography;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Fuzz;

[TestClass]
[TestCategory("FuzzMatrix")]
public class ProductTileOracleTests
{
    [TestMethod]
    public void OverflowAndPartialColumns()
    {
        // a = (np.arange(33*65) % 19 - 9).astype(dtype).reshape(33,65)
        // b = (np.arange(65*37) % 11 - 5).astype(dtype).reshape(65,37)
        // a[:,2] = b[2,:] = np.iinfo(dtype).max
        // hashlib.sha256((a @ b).tobytes()).hexdigest()
        const string hash16 = "dbb5acfa1a8f33430e4a915491e2e9f29d5570221169f83d73fe0195f0969631";
        const string hash32 = "f1c99db02fa173ba0bda7eb74c168fe7e696932072b4b7ba9514f11c2a42ce42";
        Check(i => unchecked((short)i), short.MaxValue, hash16);
        Check(i => unchecked((ushort)i), ushort.MaxValue, hash16);
        Check(i => i, int.MaxValue, hash32);
        Check(i => unchecked((uint)i), uint.MaxValue, hash32);

        static void Check<T>(Func<int, T> convert, T max, string expected) where T : unmanaged
        {
            using var left = np.array(Enumerable.Range(0, 33 * 65)
                .Select(i => i % 65 == 2 ? max : convert(i % 19 - 9)).ToArray());
            using var right = np.array(Enumerable.Range(0, 65 * 37)
                .Select(i => i / 37 == 2 ? max : convert(i % 11 - 5)).ToArray());
            using var a = left.reshape(33, 65);
            using var b = right.reshape(65, 37);
            using var result = np.matmul(a, b);
            Assert.AreEqual(a.typecode, result.typecode);
            Assert.AreEqual(expected, Convert.ToHexString(SHA256.HashData(result.tobytes())).ToLowerInvariant());
        }
    }
}
