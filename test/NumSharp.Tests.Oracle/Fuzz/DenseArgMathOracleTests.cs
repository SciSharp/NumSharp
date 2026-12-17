using System;
using System.Linq;
using System.Numerics;
using System.Security.Cryptography;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Fuzz
{
    [TestClass]
    public class DenseArgMathOracleTests
    {
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void PromotedIntegerExpSin()
        {
            // NumPy 2.5.4 on the complete byte and short domains in raw-bit order,
            // repeated to the lookup thresholds. The wide cases use the table's
            // endpoints and unsigned values outside it. Hash op(a).tobytes().
            var bytes = Enumerable.Range(0, 4096).Select(i => unchecked((byte)i)).ToArray();
            var words = Enumerable.Range(0, 262144).Select(i => unchecked((ushort)i)).ToArray();
            var raw = System.Runtime.InteropServices.MemoryMarshal.AsBytes(words.AsSpan()).ToArray();
            Check(bytes, NPTypeCode.Boolean, NPTypeCode.Half,
                "75b6c2a6b9cb4e3f9699692e8c9661b800c079b6553e13eaac31417e4725de73",
                "7b5687beb30893d37375cb199f5150dbca2189b8ce58d841764a5d98e4d5a929");
            Check(bytes, NPTypeCode.Byte, NPTypeCode.Half,
                "65233667d0a261e8addecd372ad58175a6a878bfd9c57198e2d82c4fea1073f5",
                "0674cfa737751b81d4fdf660e09fb94ef27f4e172ce371ae039765692589d01f");
            Check(bytes, NPTypeCode.SByte, NPTypeCode.Half,
                "351edbbaf14a55a98f29c4c5ba00e81b1a08c7f7528ad48a78b7113fc7fab088",
                "b9ac6b8904d5bfc02ef1f8c704ea9c435228f0e1c1dbdff355ad1af55a762c47");
            Check(raw, NPTypeCode.Int16, NPTypeCode.Single,
                "fe9046715d3d25185deb0a0da04546a74e78b1174e6ec14df8899ec8da849aea",
                "76d69f38e5032cbe7869cc833b398e857253104b2af1e526faa9983d9d634093");
            Check(raw, NPTypeCode.UInt16, NPTypeCode.Single,
                "e53d9939aba4608ed98bd41e832016a638bb4e0f54bdcc720c043e804d986a7a",
                "689ccac2c709bce318eb7e8add8221f42ae56d1f74fb8bc8a4f3ec2c129fcfc3");
            Check(raw, NPTypeCode.Char, NPTypeCode.Single,
                "e53d9939aba4608ed98bd41e832016a638bb4e0f54bdcc720c043e804d986a7a",
                "689ccac2c709bce318eb7e8add8221f42ae56d1f74fb8bc8a4f3ec2c129fcfc3");

            // The pinned double transcendental functions use the Windows CRT.
            if (!OperatingSystem.IsWindows()) return;
            foreach (var type in new[] { NPTypeCode.Int32, NPTypeCode.Int64, NPTypeCode.UInt32, NPTypeCode.UInt64 })
            {
                bool signed = type == NPTypeCode.Int32 || type == NPTypeCode.Int64;
                var data = Enumerable.Range(0, 4096).Select(i => i % 2048 - (signed ? 1024 : 0)).ToArray();
                var wide = data.Select(i => (long)i).ToArray();
                var input = type == NPTypeCode.Int32 || type == NPTypeCode.UInt32
                    ? System.Runtime.InteropServices.MemoryMarshal.AsBytes(data.AsSpan()).ToArray()
                    : System.Runtime.InteropServices.MemoryMarshal.AsBytes(wide.AsSpan()).ToArray();
                Check(input, type, NPTypeCode.Double,
                    signed ? "bd4469a8f93144cae64577681d8ad6d9f96354471f736e578340563fb9251218"
                           : "aff571dcb6429fa55b4cc383f9a7d619ffd50703154da29cc9707eb71f10c22e",
                    signed ? "dc5dae81638454a6b37ad5a3b8c1d79606e51e1745659476abe53684211b97c8"
                           : "07f78e7e597e2aea78ac70f9d95ae4f47f008b0d03f5898f9d25deae150bda74");
            }

            static void Check(byte[] data, NPTypeCode input, NPTypeCode output, string exp, string sin)
            {
                using var x = np.frombuffer(data, input);
                using var y = np.exp(x);
                using var z = np.sin(x);
                Assert.AreEqual(output, y.typecode);
                Assert.AreEqual(output, z.typecode);
                Assert.AreEqual(exp, Convert.ToHexString(SHA256.HashData(y.tobytes())).ToLowerInvariant(), input.ToString());
                Assert.AreEqual(sin, Convert.ToHexString(SHA256.HashData(z.tobytes())).ToLowerInvariant(), input.ToString());
            }
        }

        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void DenseArgReductions()
        {
            // a = ((np.arange(5*16411)*7919 % 65521)-32760).astype(dt).reshape(5,-1)
            // Compare flat and axis=1. Complex uses np.trunc(a.real/5000) + 0j.
            // Decimal uses the int32 reference, Char uses the uint16 reference.
            var x = Enumerable.Range(0, 5 * 16411).Select(i => i * 7919 % 65521 - 32760).ToArray();
            long[] signedMax = [4501, 12498, 8291, 4084, 4378], signedMin = [0, 7997, 3790, 16288, 12081];
            long[] unsignedMax = [10603, 6396, 14393, 14687, 10480], unsignedMin = [6102, 1895, 9892, 10186, 5979];
            Check(np.array(x.Select(v => v != 0).ToArray()), 0, 59419, [0,0,0,0,0], [0,0,0,10186,0]);
            Check(np.array(x.Select(v => unchecked((byte)v)).ToArray()), 51, 236, [51,142,318,38,214], [236,41,132,22,113]);
            Check(np.array(x.Select(v => unchecked((sbyte)v)).ToArray()), 194, 8, [194,285,90,266,71], [8,184,360,165,256]);
            Check(np.array(x.Select(v => (short)v).ToArray()), 53317, 0, signedMax, signedMin);
            Check(np.array(x.Select(v => unchecked((ushort)v)).ToArray()), 47215, 59419, unsignedMax, unsignedMin);
            Check(np.array(x.Select(v => unchecked((char)v)).ToArray()), 47215, 59419, unsignedMax, unsignedMin);
            Check(np.array(x), 53317, 0, signedMax, signedMin);
            Check(np.array(x.Select(v => unchecked((uint)v)).ToArray()), 47215, 59419, unsignedMax, unsignedMin);
            Check(np.array(x.Select(v => (long)v).ToArray()), 53317, 0, signedMax, signedMin);
            Check(np.array(x.Select(v => unchecked((ulong)v)).ToArray()), 47215, 59419, unsignedMax, unsignedMin);
            Check(np.array(x.Select(v => (Half)v).ToArray()), 53317, 0, [1299,294,588,4084,1176], [0,3496,3790,16288,3079]);
            Check(np.array(x.Select(v => (float)v).ToArray()), 53317, 0, signedMax, signedMin);
            Check(np.array(x.Select(v => (double)v).ToArray()), 53317, 0, signedMax, signedMin);
            Check(np.array(x.Select(v => (decimal)v).ToArray()), 53317, 0, signedMax, signedMin);
            Check(np.array(x.Select(v => new Complex(v / 5000, 0)).ToArray()), 8, 0, [8,29,17,13,1], [0,13,9,5,18]);

            static void Check(NDArray data, long max, long min, long[] rowMax, long[] rowMin)
            {
                using var owner = data;
                using var a = data.reshape(5, 16411);
                using var maxima = np.argmax(a, axis: 1);
                using var minima = np.argmin(a, axis: 1);
                Assert.AreEqual(max, np.argmax(a), a.typecode.ToString());
                Assert.AreEqual(min, np.argmin(a), a.typecode.ToString());
                CollectionAssert.AreEqual(rowMax, maxima.ToArray<long>());
                CollectionAssert.AreEqual(rowMin, minima.ToArray<long>());
            }
        }
    }
}
