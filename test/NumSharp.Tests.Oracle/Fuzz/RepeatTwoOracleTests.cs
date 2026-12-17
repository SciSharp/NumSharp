using System;
using System.Linq;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Fuzz
{
    /// <summary>NumPy 2.5.4 repeat on raw storage, including noncanonical Boolean bytes.</summary>
    [TestClass]
    public class RepeatTwoOracleTests
    {
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void RepeatTwo_NumPy()
        {
            // i = np.arange(265 * np.dtype(dt).itemsize, dtype='u4')
            // x = (i*73 + i//19 + 17).astype('u1').view(dt).reshape(5,53)
            // hashlib.sha256(np.repeat(x, 2, axis=axis).tobytes()).hexdigest()
            // The inner-axis and flat digests coincide. Char uses NumPy uint16.
            Check(1, [NPTypeCode.Boolean, NPTypeCode.Byte, NPTypeCode.SByte],
                "79d168542bd849b4aa3a6f9d3a9119ed2090fc2a765cecab2255e6e067d04d47",
                "032f8e2382ba2e200fd73f50e0f8dbf51322a95c870ec6c4ba0b828f1c3aba57");
            Check(2, [NPTypeCode.Int16, NPTypeCode.UInt16, NPTypeCode.Char, NPTypeCode.Half],
                "cec4b4d0296ca49f94836a23993d9538f4027911dcb82b19613531b069eced59",
                "ef478168074979510b2940d3c22e7a86a89fcc178bd4a03ddc9f7f7baebe1a3d");
            Check(4, [NPTypeCode.Int32, NPTypeCode.UInt32, NPTypeCode.Single],
                "fbcc7ea15a695956fa2129cc09488e2a14a7c7815c3ebd1dcbe3c22f2359107d",
                "75a36619484c57d1ef686d031ac6f783c4a5b55452ce79af3e42103512d37894");
            Check(8, [NPTypeCode.Int64, NPTypeCode.UInt64, NPTypeCode.Double],
                "cd83def519b385423bde078400c1570a74027bb1309cf89d889c4dbf26604a44",
                "1d8135af8e3c371846877d7c262417c5cfef8c98bd0e992333858509828914e4");
            Check(16, [NPTypeCode.Complex],
                "13791b01c285f4689ec38287f6e37cf0b04d35d74b7ab511d2a32db2d1241499",
                "0d31f7dca397e8d2fe7e3597d139a35db6de5ef8c898cbce2b08ae49c60fdc6c");
        }

        private static void Check(int width, NPTypeCode[] types, string inner, string outer)
        {
            var bytes = new byte[265 * width];
            for (int i = 0; i < bytes.Length; i++)
                bytes[i] = unchecked((byte)(i * 73 + i / 19 + 17));

            using var two = NDArray.Scalar(2);
            using var singleton = np.array(new short[] { 2 });
            foreach (var type in types)
            {
                using var storage = np.frombuffer(bytes, type);
                using var x = storage.reshape(5, 53);
                using var a = np.repeat(x, two);
                using var b = np.repeat(x, singleton, axis: -1);
                using var c = x.repeat(two, axis: 0);
                Validate(a, type, [530], inner);
                Validate(b, type, [5, 106], inner);
                Validate(c, type, [10, 53], outer);
            }
        }

        private static void Validate(NDArray a, NPTypeCode type, long[] shape, string digest)
        {
            Assert.AreEqual(type, a.typecode);
            CollectionAssert.AreEqual(shape, a.shape);
            Assert.IsTrue(a.Shape.IsContiguous && a.flags.owndata && a.Shape.IsWriteable);
            Assert.AreEqual(digest, Convert.ToHexString(SHA256.HashData(a.tobytes())).ToLowerInvariant(), type.ToString());
        }

        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void RepeatTwo_Decimal()
        {
            // NumPy has no decimal dtype. Build the exact CLR reference without any NumSharp operations.
            decimal[] values = [decimal.MinValue, new decimal(0, 0, 0, true, 7), 0m, 1.0000m, decimal.MaxValue, -0.03m];
            using var source = np.array(values);
            using var matrix = source.reshape(2, 3);
            using var flat = np.repeat(matrix, 2);
            using var rows = np.repeat(matrix, 2, axis: 0);
            var expected = values.SelectMany(v => new[] { v, v }).ToArray();
            var slabs = new[] { 0, 1, 2, 0, 1, 2, 3, 4, 5, 3, 4, 5 }.Select(i => values[i]).ToArray();
            Assert.AreEqual(NPTypeCode.Decimal, flat.typecode);
            Assert.AreEqual(NPTypeCode.Decimal, rows.typecode);
            CollectionAssert.AreEqual(MemoryMarshal.AsBytes(expected.AsSpan()).ToArray(), flat.tobytes());
            CollectionAssert.AreEqual(MemoryMarshal.AsBytes(slabs.AsSpan()).ToArray(), rows.tobytes());
        }
    }
}
