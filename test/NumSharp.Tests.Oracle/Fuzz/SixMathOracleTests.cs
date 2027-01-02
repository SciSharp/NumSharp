using System;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Fuzz
{
    [TestClass]
    [TestCategory("FuzzMatrix")]
    public class SixMathOracleTests
    {
        // NumPy 2.4.2 and 2.5.4 on Windows x64. SHA256 over the concatenated
        // C-order bytes in Check's order. Integer promotion runs the host libm.
        private static bool WindowsLibm => OperatingSystem.IsWindows() &&
            RuntimeInformation.ProcessArchitecture == Architecture.X64;

        [TestMethod]
        public void ByteAndWordDomains()
        {
            if (!WindowsLibm) return;
            var words = new ushort[65536];
            var bytes = new byte[65536];
            var mask = new bool[65536];
            for (int i = 0; i < words.Length; i++)
            {
                words[i] = (ushort)i;
                bytes[i] = unchecked((byte)i);
                mask[i] = (i & 1) != 0;
            }
            using var b = np.array(bytes);
            using var w = np.array(words);
            Check(np.array(mask), "aed384a73e9ccc82325176956d27965efd0ab4fc39a108252b4e006ae647138c");
            Check(b.view(NPTypeCode.Byte), "68fe15c99797dddeffb711c5a1e26e5e1f1dce48ca37b78dad460e5484243311");
            Check(b.view(NPTypeCode.SByte), "587db32a93eefea2dfd2282fb3e1cf46ec512bb093c0917bdbe72b5bc3c44ccf");
            Check(w.view(NPTypeCode.Int16), "e5c8acfc451865a653958cfd3146caab8e4dbfbb312ea1e72d4ac1ce8e0e3c91");
            const string unsigned = "20f60863218e0d89498f5c2467fc8a3a4d31d6eae07892d596b8daa9e9a905c4";
            Check(w.view(NPTypeCode.UInt16), unsigned);
            Check(w.view(NPTypeCode.Char), unsigned);
            Check(w.view(NPTypeCode.Half), "e7fd7472dff0748b96878f56a4e1b13e1185211891767136e30f82ab75f0949f");
        }

        [TestMethod]
        public void WideInputsAtBothTableEdgesAndAcrossTheWholeTable()
        {
            if (!WindowsLibm) return;
            Check(Tile(new int[] { int.MinValue, int.MaxValue, -1025, -1024, -1023, -129, -128, -127,
                    -2, -1, 0, 1, 2, 126, 127, 128, 1023, 1024, 1025 }),
                "fa3a4e3297880f68fffde8f0f3cf3a40fc2f46374e6e0363e004343f8c95857c");
            Check(Tile(new long[] { long.MinValue, long.MaxValue, -1025, -1024, -1023, -129, -128, -127,
                    -2, -1, 0, 1, 2, 126, 127, 128, 1023, 1024, 1025 }),
                "bfcec59a81d9b9842f4de93660caaee67b979b16d97441ec98fc0feaeb86c853");
            Check(Tile(new uint[] { 0, 1, 2, 126, 127, 128, 1023, 1024, 1025, 1U << 31, uint.MaxValue }),
                "5b63e92d95fe7620e5e566ec8e9336a88015b08caa84be75c5ef896eaf67e896");
            Check(Tile(new ulong[] { 0, 1, 2, 126, 127, 128, 1023, 1024, 1025, 1UL << 63, ulong.MaxValue }),
                "a542edba198d337d6eb24908a70765ad5f00c9242c71c3c3ead6dc710df9d864");

            var signed = new int[2048];
            var positive = new uint[1024];
            for (int i = 0; i < signed.Length; i++) signed[i] = i - 1024;
            for (int i = 0; i < positive.Length; i++) positive[i] = (uint)i;
            Check(Tile(signed), "525c0ef7c9e86146f826180a967c8d49172e30279fa7a47de6689da7b7216264");
            Check(Tile(Array.ConvertAll(signed, i => (long)i)), "525c0ef7c9e86146f826180a967c8d49172e30279fa7a47de6689da7b7216264");
            Check(Tile(positive), "d273f23e131fadf6461faa5a0b382b23144faf5087834519d6198d2654b2ead7");
            Check(Tile(Array.ConvertAll(positive, i => (ulong)i)), "d273f23e131fadf6461faa5a0b382b23144faf5087834519d6198d2654b2ead7");
        }

        private static NDArray Tile<T>(T[] samples) where T : unmanaged
        {
            var data = new T[65536];
            for (int i = 0; i < data.Length; i++) data[i] = samples[i % samples.Length];
            return np.array(data);
        }

        private static void Check(NDArray x, string expected)
        {
            using (x)
            using (var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256))
            {
                void Append(NDArray y)
                {
                    using (y)
                    {
                        byte[] bytes = y.tobytes();
                        if (x.typecode == NPTypeCode.Half)
                        {
                            // The existing widening loop can change a NaN payload.
                            // The NumPy digest normalizes only NaN outputs the same way.
                            var bits = MemoryMarshal.Cast<byte, ushort>(bytes.AsSpan());
                            for (int i = 0; i < bits.Length; i++)
                                if ((bits[i] & 0x7fff) > 0x7c00) bits[i] = 0x7e00;
                        }
                        hash.AppendData(bytes);
                    }
                }
                Append(np.arcsinh(x));
                Append(np.arccosh(x));
                Append(np.arctanh(x));
                Append(np.tanh(x));
                Append(np.log1p(x));
                Append(np.log2(x));
                Assert.AreEqual(expected, Convert.ToHexString(hash.GetHashAndReset()).ToLowerInvariant(), x.typecode.ToString());
            }
        }

        [TestMethod]
        public void DoubleTanhEveryIntervalIndexAndMixedMantissas()
        {
            // NumPy SHA256(tanh(bits.view('f8')).tobytes()). All 4096
            // exponent / top-mantissa combinations, with a three-lane tail.
            var bits = new ulong[65539];
            for (ulong i = 0; i < (ulong)bits.Length; i++)
                bits[i] = ((i * 547 % 4096) << 51) | (unchecked(i * 0x9e3779b97f4a7c15UL) & 0x8007ffffffffffffUL);
            using var raw = np.array(bits);
            using var x = raw.view(NPTypeCode.Double);
            using var y = np.tanh(x);
            Assert.AreEqual("85b4c0c51cdc2662ece8358fe869726cfa8cf43836223d9f5654e5096b778eb3",
                Convert.ToHexString(SHA256.HashData(y.tobytes())).ToLowerInvariant());
        }
    }
}
