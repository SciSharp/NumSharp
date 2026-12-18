using System;
using System.Linq;
using System.Numerics;
using AwesomeAssertions;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Math
{
    [TestClass]
    public class StridedIntegerReductionTests
    {
        [TestMethod]
        public void OffsetRows_PreservePromotionAndModularArithmetic()
        {
            // NumPy 2.5.4, sum/prod with default accumulator and then with dtype=t.
            // x = (2 * (np.arange(190) % 4) + 1).astype(t).reshape(5, 38)
            // x[:, 3] = np.iinfo(t).max
            // v = x[:, 3:]
            Check<sbyte, long>(1311, 996342270108512397, 31, -115);
            Check<byte, ulong>(1951, 14434440304240955405UL, 159, 13);
            Check<short, long>(164511, -254581954961223411, -32097, -12019);
            Check<ushort, ulong>(328351, 8636927273463664909, 671, 20749);
            Check<char, ulong>(328351, 8636927273463664909, (char)671, (char)20749);
            Check<int, long>(10737418911, 2632874220227416333, -2147482977, 1525698829);
            Check<uint, ulong>(21474837151, 85865840258339085, 671, 3673182477);
            Check<long, long>(-9223372036854775137, -4043489436658282227, -9223372036854775137, -4043489436658282227);
            Check<ulong, ulong>(671, 5179882600196493581, 671, 5179882600196493581);
        }

        private static void Check<T, TAcc>(TAcc sum, TAcc product, T narrowSum, T narrowProduct)
            where T : unmanaged, IBinaryInteger<T>, IMinMaxValue<T> where TAcc : unmanaged
        {
            var values = Enumerable.Range(0, 190).Select(i => i % 38 == 3 ? T.MaxValue : T.CreateChecked(2 * (i % 4) + 1)).ToArray();
            using var source = np.array(values);
            using var matrix = source.reshape(5, 38);
            using var v = matrix[":,3:"];
            using var transposed = v.T;
            using var reversed = v["::-1,::-1"];
            foreach (var a in new[] { v, transposed, reversed })
            {
                using var s = np.sum(a, keepdims: true);
                using var p = np.prod(a);
                s.shape.Should().Equal(1L, 1L);
                p.ndim.Should().Be(0);
                s.dtype.type.Should().Be(typeof(TAcc));
                p.dtype.type.Should().Be(typeof(TAcc));
                s.GetAtIndex<TAcc>(0).Should().Be(sum);
                p.GetAtIndex<TAcc>(0).Should().Be(product);

                using var ns = np.sum(a, dtype: typeof(T));
                using var npd = np.prod(a, dtype: typeof(T));
                ns.dtype.type.Should().Be(typeof(T));
                npd.dtype.type.Should().Be(typeof(T));
                ns.GetAtIndex<T>(0).Should().Be(narrowSum);
                npd.GetAtIndex<T>(0).Should().Be(narrowProduct);
            }
        }

        [TestMethod]
        public void NonUnitInnerStride_LastElementAndBroadcastMultiplicity()
        {
            // x = (2 * (np.arange(684) % 4) + 1).astype(np.int32).reshape(2, 9, 38)
            using var source = np.array(Enumerable.Range(0, 684).Select(i => 2 * (i % 4) + 1).ToArray());
            using var x = source.reshape(2, 9, 38);
            using var stepped = x[":,::2,1::2"];
            using var reversed = x["::-1,::-2,::-2"];
            using var columns = x[":,1::3,2::3"];
            using var repeated = np.broadcast_to(stepped, new Shape(3, 2, 5, 19));
            AssertPair(stepped, 950L, -3552703267422115395L);
            AssertPair(reversed, 950L, -3552703267422115395L);
            AssertPair(columns, 288L, 2127927759853217681L);
            AssertPair(repeated, 2850L, 2281283987596154661L);
        }

        [TestMethod]
        public void BooleanRows_CountNonzeroBytesAcrossEveryVectorTail()
        {
            // np.frombuffer(raw, '?').reshape(7, n+3)[:, 3:] ends at the last byte.
            // Noncanonical bytes are True, even on an unaligned or reversed view.
            for (int n = 1; n <= 96; n++)
            {
                var bytes = Enumerable.Range(0, 7 * (n + 3)).Select(i => (byte)(i % 5 == 0 ? (i % 2 == 0 ? 128 : 255) : 0)).ToArray();
                using var source = np.frombuffer(bytes, NPTypeCode.Boolean);
                using var matrix = source.reshape(7, n + 3);
                using var a = matrix[":,3:"];
                using var rev = a["::-1,::-1"];
                long expected = Enumerable.Range(0, 7).Sum(i => Enumerable.Range(3, n).Count(j => (i * (n + 3) + j) % 5 == 0));
                AssertPair(a, expected, 0L);
                AssertPair(rev, expected, 0L);
            }

            using var raw = np.frombuffer(Enumerable.Repeat((byte)2, 7 * 93).ToArray(), NPTypeCode.Boolean);
            using var all = raw.reshape(7, 93);
            using var tail = all[":,3:"];
            AssertPair(tail, 630L, 1L);
        }

        [TestMethod]
        public void InexactInputs_KeepTheirOwnLoops()
        {
            // np.ones((3,9), dtype=t), with x[:,0]=99, x[0,1]=2 and x[2,-1]=-3.
            using var source = np.array(Enumerable.Range(0, 27).Select(i => i % 9 == 0 ? 99 : i == 1 ? 2 : i == 26 ? -3 : 1).ToArray());
            using var x = source.reshape(3, 9);
            CheckInexact(x, (Half)21, (Half)(-6));
            CheckInexact(x, 21f, -6f);
            CheckInexact(x, 21d, -6d);
            CheckInexact(x, 21m, -6m);
            CheckInexact(x, new Complex(21, 0), new Complex(-6, 0));
        }

        private static void CheckInexact<T>(NDArray values, T sum, T product) where T : unmanaged
        {
            using var converted = values.astype(typeof(T));
            using var v = converted[":,1:"];
            AssertPair(v, sum, product);
        }

        private static void AssertPair<T>(NDArray a, T sum, T product) where T : unmanaged
        {
            using var s = np.sum(a);
            using var p = np.prod(a);
            s.dtype.type.Should().Be(typeof(T));
            p.dtype.type.Should().Be(typeof(T));
            s.GetAtIndex<T>(0).Should().Be(sum);
            p.GetAtIndex<T>(0).Should().Be(product);
        }
    }
}
