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
        public void HalfUnaryFunctionsMatchWindowsNumPy()
        {
            // NumPy 2.5.4 win-amd64, also checked against 2.4.2. The libm and SVML
            // loops on other platforms have different last bits.
            if (!OperatingSystem.IsWindows() || RuntimeInformation.ProcessArchitecture != Architecture.X64)
                return;

            // w = np.tile(np.arange(65536, dtype='u2'), 4)
            // hashlib.sha256(f(w.view('f2')).tobytes()).hexdigest()
            var words = new ushort[4 * 65536];
            for (int i = 0; i < words.Length; i++) words[i] = unchecked((ushort)i);
            using var storage = np.array(words);
            using var x = storage.view(np.float16);
            Check(np.expm1(x), "39d9739ff57da461d6c637615116221a9743e19fa033348d57b20dee2c5c7a3b");
            Check(np.log2(x), "8bc4f2e184e512499dcc78f606d01ad7a431de168d8ff76271a0f3cc2dd8bea6");
            Check(np.log(x), "3875408145ab0927bdb3dcd7d480d0a0809efa75b66bb164ae64a8ed7775dc36");
            Check(np.cos(x), "5f252626dd0fbe3020cdd935650c7abcb2c367d10b32dd28d967958a231ca157");
            Check(np.arcsin(x), "e16d424907e086385d2466ba8687bf5b1ff672d45abbc0c8b563211301f6b504");
            Check(np.arccos(x), "02ec56ffa141ee62a02dbe51e80bb4025f1daa2662c50c0057bf9b3bbc4799c8");
            Check(np.tanh(x), "3583ef7c43f89900eef13baa6b6971d90664b2ef7459b7d0d6610d5fba36b045");
            Check(np.log1p(x), "bf49074200939c5883f187bfc79f93cd254b97829b40d1c638b44edb2afbbfba");
            Check(np.deg2rad(x), "3d28783ed4c7b7ba79f1517c20e8047cde3f1d7a8876e70d4f8c3f2076dafbb0");
            Check(np.rad2deg(x), "6c96aa1c60aed6946bd7e2a57264c90da25e1f78afa2f3b5b4464b474357402b");
            Check(np.square(x), "bdd25d650a34a2d449012ece3dd7cd6d3d21269c47af5cc8fce4eccd1765db11");
            Check(np.sqrt(x), "506b8e444758a259c07524aab9be357da3c7335961deb577072ea93147ebfb96");
            Check(np.abs(x), "164092c58aab2e780e51550c1921baa0aa0c1c1f728e7ddf33a449fa992edef1");
            Check(np.conjugate(x), "8674ce8cc2d655c3ec963798b78be4a0e90e17f3d28cb90a6e22266cb9cbc407");

            // For these four UCRT functions, NumPy preserves signaling NaNs while
            // NumSharp's existing float conversion quiets them. Pin the other
            // 64,514 inputs here. The ordinary-loop test includes all 65,536.
            // k = w & 0x7fff; w[(k > 0x7c00) & (k < 0x7e00)] = 0
            for (int i = 0; i < words.Length; i++)
                if ((words[i] & 0x7fff) is > 0x7c00 and < 0x7e00) words[i] = 0;
            using var filtered = np.array(words);
            using var y = filtered.view(np.float16);
            Check(np.cbrt(y), "23d2dc119ba75d473e7a215dee1c46336cc163d015ecc21d625e87be4fe6aaa7");
            Check(np.arctanh(y), "8a1d697614651c634387e296140797b424d25f7a4d550528abade17af87f8c23");
            Check(np.arccosh(y), "c6d7fd0c649495de84a474bb63e3320f08909481b5ecfebfa4ab42aee28dddd7");
            Check(np.arcsinh(y), "e04ff0bbb860db9e450faefe3e2f11227080da2783a0ac6264c59e9ecc88f164");

            static void Check(NDArray result, string hash)
            {
                using (result)
                {
                    Assert.AreEqual(NPTypeCode.Half, result.typecode);
                    Assert.AreEqual(262144L, result.size);
                    Assert.AreEqual(hash, Convert.ToHexString(SHA256.HashData(result.tobytes())).ToLowerInvariant());
                }
            }
        }

        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void RealImagAndIscomplexKeepNumPyLayoutAndOwnership()
        {
            // np.imag returns fresh, read-only zeros, in F order only on strictly
            // F inputs. np.iscomplex returns zeros(shape, bool)[()] in C order.
            foreach (var dtype in new[] { NPTypeCode.Boolean, NPTypeCode.Byte, NPTypeCode.SByte,
                NPTypeCode.Int16, NPTypeCode.UInt16, NPTypeCode.Char, NPTypeCode.Int32, NPTypeCode.UInt32,
                NPTypeCode.Int64, NPTypeCode.UInt64, NPTypeCode.Half, NPTypeCode.Single, NPTypeCode.Double,
                NPTypeCode.Decimal })
            {
                using var a = np.zeros((3, 4), dtype);
                using var f = a.T;
                using var offset = a["1:,::-1"];
                using var empty = a[":0"];
                using var row = a["0"];
                using var broadcast = np.broadcast_to(row, (3, 4));
                a.setflags(write: false, align: false);
                foreach (var source in new[] { a, f, offset, empty, broadcast })
                {
                    using var imag = np.imag(source);
                    Assert.AreEqual(dtype, imag.typecode);
                    CollectionAssert.AreEqual(source.shape, imag.shape);
                    Assert.IsTrue(imag.flags.owndata && !imag.flags.writeable && imag.flags.aligned);
                    Assert.IsTrue(imag.tobytes().AsSpan().IndexOfAnyExcept((byte)0) < 0);
                    CollectionAssert.AreEqual(ReferenceEquals(source, f) ? new long[] { 1, 4 }
                        : source.size == 0 ? new long[] { 0, 0 } : new long[] { 4, 1 }, imag.Shape.Strides);
                    using var mask = np.iscomplex(source);
                    Assert.AreEqual(NPTypeCode.Boolean, mask.typecode);
                    CollectionAssert.AreEqual(source.shape, mask.shape);
                    Assert.IsTrue(mask.Shape.IsContiguous && mask.flags.writeable && !mask.flags.owndata && mask.flags.aligned);
                    Assert.IsTrue(mask.tobytes().AsSpan().IndexOfAnyExcept((byte)0) < 0);
                    using var owner = mask.@base;
                    Assert.IsNotNull(owner);
                    Assert.IsTrue(owner.flags.owndata);
                    if (mask.size != 0)
                    {
                        mask.SetAtIndex(true, 0);
                        mask.Dispose();
                        Assert.IsTrue(owner.GetAtIndex<bool>(0));
                    }
                }
            }
        }

        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void RepeatedHalfImagAndIscomplexStartWithIndependentZeros()
        {
            // NumPy 2.5.4, x = np.ones(1000, dtype='f2'). The last mask
            // element is visible in mask.base even after dropping the view.
            using var x = np.ones(1000, np.float16);
            using var first = np.imag(x);
            using var mask = np.iscomplex(x);
            using var owner = mask.@base;
            Assert.IsTrue(first.flags.owndata && !first.flags.writeable);
            Assert.IsTrue(!mask.flags.owndata && mask.flags.writeable && owner.flags.owndata);
            first.setflags(write: true);
            first.SetAtIndex((Half)42, 999);
            mask.SetAtIndex(true, 999);
            mask.Dispose();
            using var next = np.imag(x);
            using var fresh = np.iscomplex(x);
            Assert.AreEqual(Half.One, x.GetAtIndex<Half>(999));
            Assert.AreEqual((Half)42, first.GetAtIndex<Half>(999));
            Assert.IsTrue(owner.GetAtIndex<bool>(999));
            CollectionAssert.AreEqual(new byte[2000], next.tobytes());
            CollectionAssert.AreEqual(new byte[1000], fresh.tobytes());
        }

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
