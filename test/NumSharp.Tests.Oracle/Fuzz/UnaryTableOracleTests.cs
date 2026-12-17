using System;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Fuzz
{
    [TestClass]
    public class UnaryTableOracleTests
    {
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void HalfDenseSpecialValues()
        {
            // NumPy 2.5.4: f(np.array([0., -0., 1., .25], 'f2')).view('u2').
            // Check the end of a large, offset view even on hosts with a different libm.
            var data = new Half[262145];
            data[^4] = Half.Zero;
            data[^3] = Half.NegativeZero;
            data[^2] = Half.One;
            data[^1] = (Half)0.25;
            using var owner = np.array(data);
            using var x = owner["1:"];
            Check(np.exp2(x), 15360, 15360, 16384, 15554);
            Check(np.cosh(x), 15360, 15360, 15916, 15392);
            Check(np.sinh(x), 0, 32768, 15539, 13323);
            Check(np.log10(x), 64512, 64512, 0, 47313);
            Check(np.tan(x), 0, 32768, 15931, 13334);
            Check(np.arctan(x), 0, 32768, 14920, 13271);

            static void Check(NDArray result, params ushort[] expected)
            {
                using (result)
                {
                    Assert.AreEqual(NPTypeCode.Half, result.typecode);
                    Assert.AreEqual(262144L, result.size);
                    for (int i = 0; i < expected.Length; i++)
                        Assert.AreEqual(expected[i], BitConverter.HalfToUInt16Bits(result.GetAtIndex<Half>(262140 + i)));
                }
            }
        }

        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void CompleteHalfAndPromotedIntegerDomains()
        {
            // Pinned NumPy 2.5.4 win-amd64. The platform libm changes some result bits on Linux.
            // x = np.arange(n, dtype='u'+str(np.dtype(dt).itemsize)).view(dt)
            // hashlib.sha256(b''.join(getattr(np, op)(x).tobytes() for op in
            //     'exp2 cosh sinh log10 tan arctan'.split())).hexdigest()
            if (!OperatingSystem.IsWindows() || RuntimeInformation.ProcessArchitecture != Architecture.X64)
                return;
            var bytes = new byte[65536];
            var words = new ushort[262144];
            for (int i = 0; i < bytes.Length; i++) bytes[i] = unchecked((byte)i);
            for (int i = 0; i < words.Length; i++) words[i] = unchecked((ushort)i);
            using var b = np.array(bytes);
            using var w = np.array(words);
            Check(w.view(np.float16), NPTypeCode.Half, "069b56d27c479412bb467233f7a776e674503cde5ad540715e1c024e05ac2ecc");
            Check(b.view(NPTypeCode.Boolean), NPTypeCode.Half, "9a7823c60534794f41084d4f94643675d54f00564f8d7ead344ec414ad08abf1");
            Check(b.view(NPTypeCode.Byte), NPTypeCode.Half, "54abf8ac0e7d42698d3edb68fdcec4546bd618a19c17d2711b1c509fa63301d3");
            Check(b.view(NPTypeCode.SByte), NPTypeCode.Half, "3dbb238557cdf39534d65763af90f5e29e201020a2e04700ef7ec964c272a02c");
            Check(w.view(NPTypeCode.Int16), NPTypeCode.Single, "ca503ca7e2517c641ee7c18ee793ad242c3cd78000e5395d5e5b25de5ea294cb");
            const string unsigned = "e87a03e0c5d23bd18e52ead8532b9e8f27deb277e2635eedd11f60518cc4573a";
            Check(w.view(NPTypeCode.UInt16), NPTypeCode.Single, unsigned);
            Check(w.view(NPTypeCode.Char), NPTypeCode.Single, unsigned);

            static void Check(NDArray x, NPTypeCode dtype, string expected)
            {
                using (x)
                using (var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256))
                {
                    void Append(NDArray result)
                    {
                        using (result)
                        {
                            Assert.AreEqual(dtype, result.typecode);
                            CollectionAssert.AreEqual(x.shape, result.shape);
                            hash.AppendData(result.tobytes());
                        }
                    }
                    Append(np.exp2(x));
                    Append(np.cosh(x));
                    Append(np.sinh(x));
                    Append(np.log10(x));
                    Append(np.tan(x));
                    Append(np.arctan(x));
                    Assert.AreEqual(expected, Convert.ToHexString(hash.GetHashAndReset()).ToLowerInvariant(), x.typecode.ToString());
                }
            }
        }
    }
}
