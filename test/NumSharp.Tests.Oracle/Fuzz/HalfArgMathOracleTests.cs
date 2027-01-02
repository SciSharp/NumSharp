using System;
using System.Security.Cryptography;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Fuzz
{
    /// <summary>NumPy 2.5.4 reference bytes for runs longer than the ordinary corpus rows.</summary>
    [TestClass]
    public class HalfArgMathOracleTests
    {
        private static string Digest(NDArray result)
            => Convert.ToHexString(SHA256.HashData(result.tobytes())).ToLowerInvariant();

        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void HalfExpSin_AllEncodings()
        {
            // x = np.tile(np.arange(65536, dtype='u2'), 4).view('f2')
            // hashlib.sha256(op(x).tobytes()).hexdigest(), including signed and signaling NaNs.
            var words = new ushort[4 * 65536];
            for (int i = 0; i < words.Length; i++) words[i] = unchecked((ushort)i);
            using var raw = np.array(words);
            using var x = raw.view(np.float16);
            using var exp = np.exp(x);
            using var sin = np.sin(x);
            Assert.AreEqual(NPTypeCode.Half, exp.typecode);
            Assert.AreEqual(NPTypeCode.Half, sin.typecode);
            CollectionAssert.AreEqual(x.shape, exp.shape);
            CollectionAssert.AreEqual(x.shape, sin.shape);
            // NumPy's scalar libm bits are host-specific. These two hosts produced identical digests.
            if (System.Runtime.InteropServices.RuntimeInformation.ProcessArchitecture ==
                System.Runtime.InteropServices.Architecture.X64 && (OperatingSystem.IsWindows() || OperatingSystem.IsLinux()))
            {
                Assert.AreEqual("f02afb7e5c65e1e9928912a0a71b68ffed1b941946677a375cde22a8b5e119d1", Digest(exp));
                Assert.AreEqual("94b37fb2da5d36617004e654df7500d2b41a4d8f198b77dbb86e9288fb30a75e", Digest(sin));
            }
        }

        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void HalfArgExtreme_MixedAndFiniteRows()
        {
            // x = (np.arange(1024*127, dtype='u4')*40503+12345).astype('u2').view('f2').reshape(1024,127)
            // x[1::2] = np.nan_to_num(x[1::2])
            // SHA-256 of np.argmax / np.argmin(x, axis=1).tobytes()
            var words = new ushort[1024 * 127];
            for (int i = 0; i < words.Length; i++)
            {
                ushort bits = unchecked((ushort)(i * 40503 + 12345));
                if ((i / 127 & 1) != 0 && (bits & 0x7fff) >= 0x7c00)
                    bits = (bits & 0x7fff) == 0x7c00 ? (ushort)((bits & 0x8000) | 0x7bff) : (ushort)0;
                words[i] = bits;
            }
            using var raw = np.array(words);
            using var values = raw.view(np.float16);
            using var x = values.reshape(1024, 127);
            using var max = np.argmax(x, axis: -1);
            using var min = np.argmin(x, axis: -1);
            Assert.AreEqual(NPTypeCode.Int64, max.typecode);
            Assert.AreEqual(NPTypeCode.Int64, min.typecode);
            Assert.AreEqual("0b4be0ad871cb3a1c610120c3a036569b4d818c133a5910ae318cf3f79c99c7b", Digest(max));
            Assert.AreEqual("2b1bf85c209c1acfc953989439cca312148dc478682d6243af77404c011fd056", Digest(min));
        }
    }
}
