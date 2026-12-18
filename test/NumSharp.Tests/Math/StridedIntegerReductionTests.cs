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
        public void ReversedRows_LogicalOrderSurvivesTransposeAndKeepDims()
        {
            // NumPy 2.5.4, v = x[::-1, :2:-1] on the same pattern as above, with
            // the first retained column replaced by a distinct value in each row.
            CheckRows<int, long>([int.MaxValue, 7, 1, 5, 3],
                [135, 145, 133, 147, 2147483779],
                [132970989941015625, 2585547026630859375, 44323663313671875, 3619765837283203125, -8728869712612857539]);
            CheckRows<uint, ulong>([uint.MaxValue, 7, 1, 5, 3],
                [135, 145, 133, 147, 4294967427],
                [132970989941015625, 2585547026630859375, 44323663313671875, 3619765837283203125, 1033328311797508413]);
            CheckRows<bool, long>([false, true, true, false, true], [35, 34, 35, 35, 34], [1, 0, 1, 1, 0]);
        }

        private static void CheckRows<T, TAcc>(T[] first, TAcc[] sums, TAcc[] products)
            where T : unmanaged where TAcc : unmanaged
        {
            using var values = np.array(Enumerable.Range(0, 190).Select(i => 2 * (i % 4) + 1).ToArray());
            using var typed = values.astype(typeof(T));
            for (int i = 0; i < first.Length; i++)
                typed.SetAtIndex(first[i], 38 * i + 3);

            using var matrix = typed.reshape(5, 38);
            using var v = matrix["::-1,:2:-1"];
            using var transpose = v.T;
            using var s = np.sum(v, axis: -1);
            using var p = np.prod(v, axis: -1);
            using var st = np.sum(transpose, axis: 0, keepdims: true);
            using var pt = np.prod(transpose, axis: 0, keepdims: true);
            s.ToArray<TAcc>().Should().Equal(sums);
            p.ToArray<TAcc>().Should().Equal(products);
            st.ToArray<TAcc>().Should().Equal(sums);
            pt.ToArray<TAcc>().Should().Equal(products);
            st.shape.Should().Equal(1L, 5L);
            pt.Shape.Strides.Should().Equal(1L, 1L);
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
        public unsafe void BooleanRows_PartialVectorStaysBetweenGuardPages()
        {
            if (!FencedMemory.IsSupported)
                Assert.Inconclusive("Fenced memory needs VirtualAlloc (Windows).");

            using var fence = new FencedMemory(pages: 1);
            foreach (bool atEnd in new[] { false, true })
            for (int width = 2; width <= 65; width++)
            {
                // Three rows, one byte of padding on the side away from the fence.
                int bytes = 3 * (width + 1);
                byte* p = fence.Place(bytes, atEnd);
                new Span<byte>(p, bytes).Fill(0x80);
                for (int row = 0; row < 3; row++)
                    p[row * (width + 1) + (atEnd ? 0 : width)] = 0;

                using var source = np.frombuffer((IntPtr)p, bytes, NPTypeCode.Boolean);
                using var matrix = source.reshape(3, width + 1);
                using var v = matrix[atEnd ? ":,1:" : ":,:-1"];
                AssertPair(v, 3L * width, 1L);
            }
        }

        [TestMethod]
        public void ColumnSlice_OffsetMaskAxisAndEmptyIdentities()
        {
            // x = (np.arange(651).reshape(7,93) % 3 + 1).astype('i4')[:, 3:]
            using var values = np.array(Enumerable.Range(0, 651).Select(i => i % 93 < 3 ? 8 : i % 3 + 1).ToArray());
            using var matrix = values.reshape(7, 93);
            using var a = matrix[":,3:"];
            using var sum = np.sum(a);
            using var byRow = np.sum(a, axis: -1);
            using var mask = a != 2;
            using var output = np.zeros(new Shape(1, 1), np.int64);
            np.sum(a, keepdims: true, @out: output, initial: 77, where: mask).Should().BeSameAs(output);
            sum.GetAtIndex<long>(0).Should().Be(1260);
            byRow.ToArray<long>().Should().Equal(Enumerable.Repeat(180L, 7));
            output.GetAtIndex<long>(0).Should().Be(917);
            using var empty = a[":,:0"];
            AssertPair(empty, 0L, 1L);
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
