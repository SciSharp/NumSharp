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
            var bytes = Enumerable.Range(0, 65536).Select(i => unchecked((byte)i)).ToArray();
            var words = Enumerable.Range(0, 262144).Select(i => unchecked((ushort)i)).ToArray();
            var raw = System.Runtime.InteropServices.MemoryMarshal.AsBytes(words.AsSpan()).ToArray();
            Check(bytes, NPTypeCode.Boolean, NPTypeCode.Half,
                "bd1d4cd30e468eec5ac01adc94a40c1866af367bb24d1b1f89e4f0b10f736385",
                "c1e660cf6a86f1ee6127b08b5f6a21f9c9d3b6338a8b9453189ccea5fa24fa88");
            Check(bytes, NPTypeCode.Byte, NPTypeCode.Half,
                "007d06dab661a2b354b4273ba98f6e55db8e100db0c82aab02dbfa43d7fd07e0",
                "95d4daed16677083dacfd6b3d5ed7c7a5c5918f3248bcc825dc40152978296b1");
            Check(bytes, NPTypeCode.SByte, NPTypeCode.Half,
                "c210db9de4ac5bab0e6a151b63ad0af103aae6299212c18721443f56a770808d",
                "f19d0ccca5eea426608b412fe52df4e3f7e3b1c9ff3aed940f0b96374c1f8824");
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
                var data = Enumerable.Range(0, 524288).Select(i => i % 2048 - (signed ? 1024 : 0)).ToArray();
                var wide = data.Select(i => (long)i).ToArray();
                var input = type == NPTypeCode.Int32 || type == NPTypeCode.UInt32
                    ? System.Runtime.InteropServices.MemoryMarshal.AsBytes(data.AsSpan()).ToArray()
                    : System.Runtime.InteropServices.MemoryMarshal.AsBytes(wide.AsSpan()).ToArray();
                Check(input, type, NPTypeCode.Double,
                    signed ? "200a097f0e1f95aade0487831fc987c50cb7be481d56844c09978d0fa49fd42f"
                           : "cbccc175421dd6e0b858a8165beaa207a96232ea0c52c8ac26d448e41311983f",
                    signed ? "f451040bc22497cd0abe91846f59ba88b65ff2587ac772dd416221c31fdeb90a"
                           : "872f3eed60fcbe6d467c2513981a4c2659cff109e92d267d65f1b315d6184fa3");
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
