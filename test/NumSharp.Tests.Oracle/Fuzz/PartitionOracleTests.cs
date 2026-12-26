using System;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Fuzz
{
    [TestClass]
    [TestCategory("FuzzMatrix")]
    public class PartitionOracleTests
    {
        // NumPy 2.4.2 and 2.5.4, SHA256(np.argpartition(a, ks, axis=0).astype('<i8').tobytes()).
        // Both versions give the identical permutation for the ndarray method and the
        // identical partition bytes for take_along_axis(a, indices, axis=0) and both value APIs.
        // The even column spans the dtype. The odd column repeats seven values.
        private const int Rows = 1031;
        private static ulong Bits(int i) => unchecked((ulong)i * 0x9E3779B97F4A7C15UL);
        private static ulong Value(int i) => i % 2 == 0 ? Bits(i) : unchecked((Bits(i) >> 32) % 7 - 3);

        [TestMethod]
        public void IntegerAndDecimalColumns()
        {
            const string u16 = "0dc985f717f52675817c7a94103d0d09606b5c6b52fc907c73113c4c705a1ebd";
            const string i32 = "ffd3ee9317c515c25bfc4d040743a3bcc2f00d031f7f20b2fc7e0bfe96ed5f31";
            Check(i => Bits(i) >> 63 != 0, "e616e62c942f23b77acf540a0971b39ea9ecde0ca608419b05087e851e417fb4");
            Check(i => unchecked((sbyte)Value(i)), "b38dbf9da4ff232bcb2a8abdf34d772412e35bc97c2a5f1feaf7e415dc2d7182");
            Check(i => unchecked((byte)Value(i)), "36fa7a459b84b6dc1ed820f41253143cc91aa311c66ef4d89545064b3f93f6a0");
            Check(i => unchecked((short)Value(i)), "c1cf17899b4fdfb4fdb4065920e057106cdd767d6d098a3b531a8f52da098a23");
            Check(i => unchecked((ushort)Value(i)), u16);
            Check(i => unchecked((char)Value(i)), u16);
            Check(i => unchecked((int)Value(i)), i32);
            Check(i => unchecked((uint)Value(i)), "097c5ab66eb56e35d5e8dcf63a687a9868604aec14edfb9febc25af50cbf28d4");
            Check(i => unchecked((long)Value(i)), "a3f359310424a1f4cb7c55d9c47408745f3f8e82ddabfa97e6d9d43e2b252299");
            Check(Value, "cc036c9c7690aa5d76841bc8a3f2a10ce68cef70dc49569ed4fa143feaf5f1e4");
            // Decimal has no native NumPy dtype. Scaling int32 by 1/1000 preserves every tie.
            Check(i => unchecked((int)Value(i)) / 1000m, i32);
        }

        [TestMethod]
        public void FloatingAndComplexColumns()
        {
            const string floats = "421471d82d51e59d69f8fe3a7b3c45e6531f34a24dc24f3b325bccf795bb28a8";
            Check(i => (Half)Real(i), floats);
            Check(i => (float)Real(i), floats);
            Check(Real, floats);
            Check(i => new Complex(i % 269 == 5 ? double.NaN : Value(i) % 19,
                                   i % 171 == 5 ? double.NaN : (Bits(i) >> 19) % 7),
                "5a73965db754bca1fe745b962e8e08c5f64ffe15ce9ee80ca788bb8a8e472ac4");
        }

        private static double Real(int i)
        {
            if (i % 155 == 61) return double.PositiveInfinity;
            if (i % 177 == 15) return double.NegativeInfinity;
            if (i % 103 == 55) return -0.0;
            if (i % 101 == 7) return double.NaN;
            return i % 2 == 0 ? (int)(Value(i) % 4096) - 2048 : unchecked((int)Value(i));
        }

        private static void Check<T>(Func<int, T> value, string hash) where T : unmanaged
        {
            int[] ks = { 515, 3, 258, -2, 3, -12 };
            T[] input = new T[Rows * 2];
            for (int i = 0; i < input.Length; i++) input[i] = value(i);
            using var flat = np.array((T[])input.Clone());
            using var a = flat.reshape(Rows, 2);
            using var positions = np.array(ks);
            using var indices = np.argpartition(a, ks, axis: 0);
            using var method = a.argpartition(positions, axis: 0);
            Assert.AreEqual(NPTypeCode.Int64, indices.typecode);
            long[] ids = indices.ToArray<long>();
            Assert.AreEqual(hash, Convert.ToHexString(SHA256.HashData(MemoryMarshal.AsBytes(ids.AsSpan()))).ToLowerInvariant(), typeof(T).Name);
            CollectionAssert.AreEqual(ids, method.ToArray<long>());

            var expected = new T[input.Length];
            for (int i = 0; i < ids.Length; i++) expected[i] = input[2 * ids[i] + i % 2];
            using var result = np.partition(a, positions, axis: 0);
            Assert.AreEqual(a.typecode, result.typecode);
            EqualBits(input, a);
            EqualBits(expected, result);
            a.partition(ks, axis: 0);
            EqualBits(expected, a);
        }

        private static void EqualBits<T>(T[] expected, NDArray actual) where T : unmanaged
        {
            Assert.IsTrue(MemoryMarshal.AsBytes(expected.AsSpan()).SequenceEqual(
                MemoryMarshal.AsBytes(actual.ToArray<T>().AsSpan())), typeof(T).Name);
        }
    }
}
