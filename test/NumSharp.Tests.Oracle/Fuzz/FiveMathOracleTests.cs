using System;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Fuzz
{
    [TestClass]
    [TestCategory("FuzzMatrix")]
    public class FiveMathOracleTests
    {
        // NumPy 2.5.4 win-amd64. SHA256 of the concatenated C-order results in
        // each group. Input is np.arange(65536, dtype='u2').astype('u1' or 'u2')
        // viewed as the input dtype, or np.resize(the endpoint list, 65536).
        [TestMethod]
        public void CompleteByteWordAndHalfDomains()
        {
            byte[] bytes = new byte[65536];
            ushort[] words = new ushort[65536];
            for (int i = 0; i < bytes.Length; i++)
            {
                bytes[i] = unchecked((byte)i);
                words[i] = (ushort)i;
            }
            using var b = np.array(bytes);
            using var w = np.array(words);
            Check(b.view(NPTypeCode.SByte),
                "b348844f10113ce3129d1f137d2c81c229611f8fb99e2ae7bab31aa42c240ce5",
                "9b6d64dccddbe64980a433a26194e6398d3282b7ecfecacb1e48fdfd6be1d8a2");
            Check(b.view(NPTypeCode.Byte),
                "fa8088502c1e7f5b746e02d215bd29a30805a343b23ce265210ab832a9749d26",
                "0cbf9fbfe586c98beea7c6f55db4217baa6f6748e5d34be2fef53ac965f75c37");
            Check(w.view(NPTypeCode.Int16),
                "9986e7018e3ac47a6c7e7dcc8bbc1dab8de558b691ab5c8b35f651bceb360d36",
                "27fda547cb64eeaa7642855ee7019da8e8548caf7473607d3d957c4c861dd869");
            Check(w.view(NPTypeCode.UInt16),
                "a9ff5ca6a090b71719a27957d878da8cadb6abc2346e816fa068e14bad4c7964",
                "686538fb5b67d18794d15ebdd83fd598da8c42f39dd3b9c015258809d339049d");
            Check(w.view(NPTypeCode.Char),
                "a9ff5ca6a090b71719a27957d878da8cadb6abc2346e816fa068e14bad4c7964",
                "686538fb5b67d18794d15ebdd83fd598da8c42f39dd3b9c015258809d339049d");
            Check(w.view(NPTypeCode.Half),
                "10131daf7e44a009da70e4c6b4101b82c572e91f20a07a629411b9fdf4515e8d",
                "f7a2c3e8a6bb3a783e8c1fd6059c74111db09f120543fe259bb0e24662c92d5d");
        }

        [TestMethod]
        public void SaturatingIndicesKeepTheUnsignedHighBitAndBothEndpoints()
        {
            Check(Repeat(new int[] { int.MinValue, int.MaxValue, -1025, -1024, -1023, -2, -1,
                    0, 1, 2, 709, 710, 1023, 1024, 1025 }),
                "1dfd1c5746c1447accf434c509a59eb1773dc673c27afa1c99618794beafe5f6",
                "0a8180bb84759e6b0e05f6b58c8a032a553d786210a5fc8422ac390837473d62");
            Check(Repeat(new uint[] { 0, 1, 2, 709, 710, 1023, 1024, 1025, uint.MaxValue / 2 + 1, uint.MaxValue }),
                "39c40d96c409dcedf3ce8e7886f3e4a61a1c5b66d4a5029881aba9caf3af330f",
                "f72fd770cbc95fcff155a5c35c093613de1fd4671418c9d1aa304d2bb78f62da");
            Check(Repeat(new long[] { long.MinValue, long.MaxValue, -1025, -1024, -1023, -2, -1,
                    0, 1, 2, 709, 710, 1023, 1024, 1025 }),
                "76d9336fe409ed3d252674dee403c8599567c49f96ea6c0943e0623fbf73782f",
                "0a8180bb84759e6b0e05f6b58c8a032a553d786210a5fc8422ac390837473d62");
            Check(Repeat(new ulong[] { 0, 1, 2, 709, 710, 1023, 1024, 1025, ulong.MaxValue / 2 + 1, ulong.MaxValue }),
                "f876c12bdcb8c738ddd848952701311beb8019bcb23e941f2aaf3a7e697ea1b5",
                "f72fd770cbc95fcff155a5c35c093613de1fd4671418c9d1aa304d2bb78f62da");

            static NDArray Repeat<T>(T[] values) where T : unmanaged
            {
                var data = new T[65536];
                for (int i = 0; i < data.Length; i++) data[i] = values[i % values.Length];
                return np.array(data);
            }
        }

        private static void Check(NDArray x, string signs, string math)
        {
            using (x)
            using (var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256))
            {
                void Append(NDArray result)
                {
                    using (result) hash.AppendData(result.tobytes());
                }

                Append(np.angle(x));
                Append(np.angle(x, deg: true));
                Append(np.sign(x));
                Assert.AreEqual(signs, Convert.ToHexString(hash.GetHashAndReset()).ToLowerInvariant(), x.typecode.ToString());

                // NaN signs for invalid inverse trig inputs and the last bit
                // of libm functions depend on the host library.
                if (!OperatingSystem.IsWindows() || RuntimeInformation.ProcessArchitecture != Architecture.X64) return;
                Append(np.arcsin(x));
                Append(np.arccos(x));
                Append(np.expm1(x));
                Assert.AreEqual(math, Convert.ToHexString(hash.GetHashAndReset()).ToLowerInvariant(), x.typecode.ToString());
            }
        }
    }
}
