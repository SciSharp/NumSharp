using System;
using System.Linq;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Math
{
    [TestClass]
    public class IntegerUnaryLookupTests
    {
        private static readonly Func<NDArray, NDArray>[] Ops =
        {
            x => np.cos(x), x => np.log(x), x => np.exp(x), x => np.sin(x),
            x => np.exp2(x), x => np.cosh(x), x => np.sinh(x), x => np.log10(x),
            x => np.tan(x), x => np.arctan(x)
        };

        [TestMethod]
        public void CosAndLogHalfBitsMatchNumPy()
        {
            // NumPy 2.5.4 on np.int8([-1, 0, 1, 2, 7]), viewed as uint16.
            using var a = np.array(Enumerable.Repeat(new sbyte[] { -1, 0, 1, 2, 7 }, 128).SelectMany(x => x).ToArray());
            using var cos = np.cos(a);
            using var log = np.log(a);
            Assert.AreEqual(NPTypeCode.Half, cos.typecode);
            Assert.AreEqual(NPTypeCode.Half, log.typecode);
            CollectionAssert.AreEqual(new ushort[] { 14419, 15360, 14419, 46761, 14856 },
                cos.ToArray<Half>().Take(5).Select(BitConverter.HalfToUInt16Bits).ToArray());
            CollectionAssert.AreEqual(new ushort[] { 65024, 64512, 0, 14732, 16329 },
                log.ToArray<Half>().Take(5).Select(BitConverter.HalfToUInt16Bits).ToArray());
        }

        [TestMethod]
        public void CheckEverySmallIntegerAndResumeInsideARowAfterAMiss()
        {
            Check(false, true, true, NPTypeCode.Half);
            Check(sbyte.MinValue, sbyte.MaxValue, (sbyte)0, NPTypeCode.Half);
            Check(byte.MinValue, byte.MaxValue, (byte)0, NPTypeCode.Half);
            Check((short)-128, (short)127, short.MinValue, NPTypeCode.Single);
            Check((ushort)0, (ushort)127, ushort.MaxValue, NPTypeCode.Single);
            Check((char)0, (char)127, char.MaxValue, NPTypeCode.Single);
            Check(-1024, 1023, int.MinValue, NPTypeCode.Double);
            Check(0U, 1023U, uint.MaxValue, NPTypeCode.Double);
            Check(-1024L, 1023L, 1L << 32, NPTypeCode.Double);
            Check(0UL, 1023UL, ulong.MaxValue, NPTypeCode.Double);

            static void Check<T>(T lo, T hi, T miss, NPTypeCode resultType) where T : unmanaged
            {
                int low = Convert.ToInt32(lo), width = Convert.ToInt32(hi) - low + 1;
                var data = Enumerable.Range(0, 64 * 129)
                    .Select(i => (T)Convert.ChangeType(i % width + low, typeof(T))).ToArray();
                foreach (int pos in new[] { -1, 4133, data.Length - 1, 0 })
                {
                    var values = (T[])data.Clone();
                    if (pos >= 0) values[pos] = miss;
                    using var owner = np.array(values.Prepend(default).ToArray());
                    using var a = owner["1:"];
                    using var matrix = a.reshape(64, 129);
                    using var view = matrix.T;
                    Compare(a, values, resultType);
                    Compare(view, values, resultType);
                }
            }
        }

        [TestMethod]
        public void EveryWordOfBothFullTablesUsesThePromotingLoop()
        {
            Check(i => (short)i);
            Check(i => (ushort)i);
            Check(i => (char)i);

            static void Check<T>(Func<int, T> word) where T : unmanaged
            {
                var values = Enumerable.Range(0, 262145).Select(word).ToArray();
                using var x = np.array(values);
                using var reversed = x["::-1"];
                foreach (var op in Ops.Take(2))
                {
                    using var expected = op(reversed);
                    using var result = op(x);
                    using var forward = expected["::-1"];
                    Assert.IsTrue(forward.tobytes().AsSpan().SequenceEqual(result.tobytes()), typeof(T).Name);
                }
            }
        }

        private static void Compare<T>(NDArray x, T[] values, NPTypeCode resultType) where T : unmanaged
        {
            // Use a non-dense operand ending at the last physical element to
            // force the ordinary loop even when the complete table is warm.
            var data = new T[values.Length * 2];
            for (int i = 0; i < values.Length; i++) data[2 * i + 1] = values[i];
            using var owner = np.array(data);
            using var control = owner["1::2"];
            foreach (var op in Ops)
            {
                using var reference = op(control);
                using var result = op(x);
                using var transposed = x.ndim == 2 ? result.T : null;
                Assert.AreEqual(resultType, result.typecode);
                Assert.IsTrue(result.flags.owndata && result.flags.writeable);
                Assert.AreEqual(x.flags.f_contiguous, result.flags.f_contiguous);
                Assert.IsTrue(reference.tobytes().AsSpan().SequenceEqual((transposed ?? result).tobytes()),
                    $"{op.Method.Name} {typeof(T).Name}");
            }
        }
    }
}
