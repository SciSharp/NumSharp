using System;
using System.Linq;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using NumSharp.Backends.Iteration;

namespace NumSharp.Tests.Backends.Kernels
{
    [TestClass]
    public class SignAngleKernelTests
    {
        // The source ends at the allocation boundary. An odd period puts different
        // signs in the lower and upper halves of every widening group.
        private static readonly int[] Lengths = { 1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257 };

        [TestMethod]
        public void SignedAngleWidensInLaneOrder()
        {
            // NumPy angle([min, 0, 1, max, 0, min, 1]) in each integer dtype.
            CheckAngles(new sbyte[] { sbyte.MinValue, 0, 1, sbyte.MaxValue, 0, sbyte.MinValue, 1 },
                NPTypeCode.Half, (Half)3.140625);
            CheckAngles(new short[] { short.MinValue, 0, 1, short.MaxValue, 0, short.MinValue, 1 },
                NPTypeCode.Single, 3.1415927410125732f);
            CheckAngles(new[] { int.MinValue, 0, 1, int.MaxValue, 0, int.MinValue, 1 },
                NPTypeCode.Double, 3.141592653589793);
            CheckAngles(new[] { long.MinValue, 0, 1, long.MaxValue, 0, long.MinValue, 1 },
                NPTypeCode.Double, 3.141592653589793);
        }

        private static void CheckAngles<T, TResult>(T[] values, NPTypeCode dtype, TResult pi)
            where T : unmanaged where TResult : unmanaged
        {
            TResult[] expected = { pi, default, default, default, default, pi, default };
            var data = Enumerable.Range(0, 259).Select(i => values[i % values.Length]).ToArray();
            using var source = np.array(data);
            foreach (int n in Lengths)
            {
                int start = data.Length - n;
                using var view = source[$"{start}:"];
                using var actual = np.angle(view);
                Assert.AreEqual(dtype, actual.typecode);
                CollectionAssert.AreEqual(Enumerable.Range(start, n).Select(i => expected[i % expected.Length]).ToArray(),
                    actual.ToArray<TResult>(), $"{typeof(T).Name}[{n}]");
            }
            CollectionAssert.AreEqual(data, source.ToArray<T>());
        }

        [TestMethod]
        public void Int64SignHandlesTheMinimumAndAHighBitOnlyMagnitude()
        {
            long[] values = { long.MinValue, -1L << 32, 0, 1L << 32, long.MaxValue, 1, -1 };
            long[] signs = { -1, -1, 0, 1, 1, 1, -1 };
            using var source = np.array(Enumerable.Range(0, 259).Select(i => values[i % values.Length]).ToArray());
            using var reverse = source["::-1"];
            using var stepped = source["::-2"];
            using var a = np.sign(reverse);
            using var b = np.sign(stepped);
            CollectionAssert.AreEqual(Enumerable.Range(0, 259).Select(i => signs[(258 - i) % signs.Length]).ToArray(),
                a.ToArray<long>());
            CollectionAssert.AreEqual(Enumerable.Range(0, 130).Select(i => signs[(258 - 2 * i) % signs.Length]).ToArray(),
                b.ToArray<long>());
        }

        [TestMethod]
        public void UInt64SignTestsAllBitsInTheLastScalarLane()
        {
            ulong[] values = { 0, 1UL << 63, 1, ulong.MaxValue, 0, 0xffffffff00000000UL, 0 };
            ulong[] signs = { 0, 1, 1, 1, 0, 1, 0 };
            foreach (int n in Lengths)
            {
                var data = Enumerable.Range(0, n).Select(i => values[i % values.Length]).ToArray();
                var expected = Enumerable.Range(0, n).Select(i => signs[i % signs.Length]).ToArray();
                data[^1] = 1UL << 63;
                expected[^1] = 1;
                using var x = np.array(data);
                using var actual = np.sign(x);
                CollectionAssert.AreEqual(expected, actual.ToArray<ulong>());
            }
        }

        [TestMethod]
        public void SignKeepsReversedMaskedOutputAndFusedIntegerArithmetic()
        {
            int[] values = { int.MinValue, -3, 0, 4, 1, 0, -1, 3, -100, 1, 17 };
            int[] signed = { -1, -1, 0, 1, 1, 0, -1, 1, -1, 1, 1 };
            int[] summed = { int.MaxValue, -4, 0, 5, 2, 0, -2, 4, -101, 2, 18 };
            const int n = 259;
            var data = Enumerable.Range(0, n).Select(i => values[i % values.Length]).ToArray();
            using var x = np.array(data);
            using var reversed = x["::-1"];
            using var dst = np.array(Enumerable.Repeat(7, n).ToArray());
            using var target = dst["::-1"];
            using var where = np.array(Enumerable.Range(0, n).Select(i => i % 3 != 0).ToArray());
            Assert.AreSame(target, np.sign(reversed, @out: target, where: where));
            CollectionAssert.AreEqual(Enumerable.Range(0, n).Select(i =>
                (n - 1 - i) % 3 == 0 ? 7 : signed[i % signed.Length]).ToArray(), dst.ToArray<int>());
            using var fused = np.evaluate(NDExpr.Sign(x) + (NDExpr)x);
            CollectionAssert.AreEqual(Enumerable.Range(0, n).Select(i => summed[i % summed.Length]).ToArray(),
                fused.ToArray<int>());
            using var stepped = x["::2"];
            using var result = np.sign(stepped);
            CollectionAssert.AreEqual(Enumerable.Range(0, (n + 1) / 2).Select(i => signed[2 * i % signed.Length]).ToArray(),
                result.ToArray<int>());
            CollectionAssert.AreEqual(data, x.ToArray<int>());
        }
    }
}
