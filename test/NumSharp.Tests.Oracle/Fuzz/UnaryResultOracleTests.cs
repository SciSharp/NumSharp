using System;
using System.Linq;
using System.Numerics;
using System.Security.Cryptography;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Fuzz;

[TestClass]
[TestCategory("FuzzMatrix")]
public class UnaryResultOracleTests
{
    // NumPy 2.5.4 on Windows and Linux x64. Hash the entire output so that signed
    // zeros, noncanonical Boolean bytes and every NaN payload participate.
    private static void Check(NDArray result, NPTypeCode dtype, string digest)
    {
        using (result)
        {
            Assert.AreEqual(dtype, result.typecode);
            Assert.AreEqual(digest, Convert.ToHexString(SHA256.HashData(result.tobytes())));
        }
    }

    [TestMethod]
    public void AllHalfEncodings()
    {
        // x = np.arange(65536, dtype='u2').view('f2')
        var words = Enumerable.Range(0, 65536).Select(i => (ushort)i).ToArray();
        using var raw = np.array(words);
        using var x = raw.view(np.float16);
        const NPTypeCode half = NPTypeCode.Half;
        Check(np.conj(x), half, "68E419472D25E0B85E9917CCF692FD58245C5E95E9A46F07D1DF81D2E9DA246B");
        Check(np.negative(x), half, "697DF5E3231FD569F25E5826E4AAB08FE4526BB6730A7489AABEB4708E6EFE5D");
        Check(np.rint(x), half, "53F5D074EA0CD62C1AEE20148B11915E989DB46029CF51B06BA1C6A3353E41E8");
        using var lo = NDArray.Scalar((Half)(-1));
        using var hi = NDArray.Scalar((Half)1);
        Check(np.clip(x, lo, hi), half, "83003095AC2B691CA5FCA60271CEB7FAF8CE03F5D8A9ADFF84BFE5877D77E189");
        CollectionAssert.AreEqual(words, raw.ToArray<ushort>());
    }

    [TestMethod]
    public void EveryByteAsSignedUnsignedAndBoolean()
    {
        // x = np.arange(256, dtype='u1').view(dtype)
        var bytes = Enumerable.Range(0, 256).Select(i => (byte)i).ToArray();
        using var u = np.array(bytes);
        using var s = u.view(np.int8);
        using var b = u.view(np.bool_);
        Check(np.rint(u), NPTypeCode.Half, "5801ECEBD1251124BE4DA2176E5B6EE9351D7FF1C6BE155044883752F91A4378");
        Check(np.rint(s), NPTypeCode.Half, "78DB788268389AD48F27C7A0876295F8A62A9B6CEA3527090F0F91B10C4A98E9");
        Check(np.rint(b), NPTypeCode.Half, "14734483B01ED30C4E87309D8022D342956BED2DB6A7DDB3643B59E4C0AE1046");
        Check(np.conj(b), NPTypeCode.SByte, "FDC51F3E7FFA182733147CF90B0EB8BFBAF4395419A46F3BDA5A68198E4C2E44");
        // Noncanonical bounds are compared as unsigned bytes by BOOL_clip.
        using var lower = b["2:3"];
        using var upper = b["3:4"];
        using var clipped = np.clip(b, lower, upper);
        Assert.AreEqual(NPTypeCode.Boolean, clipped.typecode);
        CollectionAssert.AreEqual(bytes.Select(v => (byte)(v < 3 ? 2 : 3)).ToArray(), clipped.tobytes());
        CollectionAssert.AreEqual(bytes, u.tobytes());
    }

    [TestMethod]
    public void ComplexPairTailsKeepTheOtherComponent()
    {
        ulong[] bits = [0, 0x8000000000000000, 0xbfe0000000000000, 0x4004000000000000,
            0x7ff80000000000ff, 0xfff80000000000aa, 0xba, 0xfff0000000000000];
        ulong[] rounded = [0, 0x8000000000000000, 0x8000000000000000, 0x4000000000000000,
            0x7ff80000000000ff, 0xfff80000000000aa, 0, 0xfff0000000000000];
        foreach (int n in new[] { 1, 2, 3, 4, 5, 15, 16, 17, 257 })
        {
            var input = Enumerable.Range(0, n * 2).Select(i => bits[i % bits.Length]).ToArray();
            using var raw = np.array(new ulong[] { 13, 17 }.Concat(input).ToArray());
            using var all = raw.view(np.complex128);
            using var view = all["1:"];
            using var c = np.conjugate(view);
            using var neg = np.negative(view);
            using var r = np.rint(view);
            Assert.AreEqual(typeof(Complex), c.dtype.type);
            CollectionAssert.AreEqual(input.Select((v, i) => i % 2 == 0 ? v : v ^ (1UL << 63)).ToArray(),
                Words(c));
            CollectionAssert.AreEqual(input.Select(v => v ^ (1UL << 63)).ToArray(), Words(neg));
            CollectionAssert.AreEqual(input.Select((_, i) => rounded[i % 8]).ToArray(), Words(r));
            CollectionAssert.AreEqual(input, Words(view));
        }

        static ulong[] Words(NDArray x)
        {
            using var words = x.view(np.uint64);
            return words.ToArray<ulong>();
        }
    }

    [TestMethod]
    public void ShiftedMaskedWriteKeepsOriginalInputs()
    {
        using var mask = np.array(new[] { true, false, true, true, true });
        foreach (string op in new[] { "conjugate", "negative", "rint", "clip" })
        {
            using var a = np.array(new[] { -3.5, 0.0, -0.0, 3.5, 2.5, 7.5 });
            using var x = a[":-1"];
            using var y = a["1:"];
            using var lo = NDArray.Scalar(-1.0);
            using var hi = NDArray.Scalar(1.0);
            var actual = op switch
            {
                "conjugate" => np.conj(x, y, mask),
                "negative" => np.negative(x, y, mask),
                "rint" => np.rint(x, y, mask),
                _ => np.clip(x, lo, hi, y, where: mask)
            };
            Assert.AreSame(y, actual);
            double[] expected = op switch
            {
                "conjugate" => [-3.5, -3.5, -0.0, -0.0, 3.5, 2.5],
                "negative" => [-3.5, 3.5, -0.0, 0.0, -3.5, -2.5],
                "rint" => [-3.5, -4.0, -0.0, -0.0, 4.0, 2.0],
                _ => [-3.5, -1.0, -0.0, -0.0, 1.0, 1.0]
            };
            CollectionAssert.AreEqual(expected.Select(BitConverter.DoubleToInt64Bits).ToArray(),
                a.ToArray<double>().Select(BitConverter.DoubleToInt64Bits).ToArray(), op);
        }
    }
}
