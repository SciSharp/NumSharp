using System.Linq;
using AwesomeAssertions;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Math
{
    /// <summary>NumPy 2.5.4 sum and prod over a broadcast operand. Only the retained axes decide
    /// whether two outputs see the same row.</summary>
    [TestClass]
    public class RepeatedIntegerRowTests
    {
        [TestMethod]
        public void DefaultAndExplicitLoops_PreservePromotionAndModularOverflow()
        {
            Check<bool, long>([true, false, true], 2, 0, true, false);
            // Char follows NumPy's uint16 convention, including wraparound in an explicit Char loop.
            Check<char, ulong>([char.MaxValue, (char)3, (char)5], 65543, 983025, (char)7, (char)65521);

            // np.broadcast_to(np.array([np.iinfo(t).max, 3, 5], t), (13, 3))
            // Reduce axis 1 first with the default accumulator, then with dtype=t.
            Check<sbyte, long>([sbyte.MaxValue, 3, 5], 135, 1905, -121, 113);
            Check<byte, ulong>([byte.MaxValue, 3, 5], 263, 3825, 7, 241);
            Check<short, long>([short.MaxValue, 3, 5], 32775, 491505, -32761, 32753);
            Check<ushort, ulong>([ushort.MaxValue, 3, 5], 65543, 983025, 7, 65521);
            Check<int, long>([int.MaxValue, 3, 5], 2147483655, 32212254705, -2147483641, 2147483633);
            Check<uint, ulong>([uint.MaxValue, 3, 5], 4294967303, 64424509425, 7, 4294967281);
            Check<long, long>([long.MaxValue, 3, 5], long.MinValue + 7, long.MaxValue - 14, long.MinValue + 7, long.MaxValue - 14);
            Check<ulong, ulong>([ulong.MaxValue, 3, 5], 7, ulong.MaxValue - 14, 7, ulong.MaxValue - 14);
        }

        [TestMethod]
        public void Boolean_RawBytesInReversedRow_UseTruthValues()
        {
            // np.frombuffer(bytes([0, 128, 0, 255, 0, 2]), dtype='?')[::-2]
            using var source = np.frombuffer(new byte[] { 0, 128, 0, 255, 0, 2 }, NPTypeCode.Boolean);
            using var row = source["::-2"];
            using var rows = np.broadcast_to(row, new Shape(13, 3));
            using var a = rows.T;
            using var sum = np.sum(a, -2, keepdims: true);
            using var product = np.prod(a, 0, dtype: np.int64);
            sum.shape.Should().Equal(1L, 13L);
            sum.Shape.Strides.Should().Equal(13L, 1L);
            sum.ToArray<long>().Should().Equal(Enumerable.Repeat(3L, 13));
            product.ToArray<long>().Should().Equal(Enumerable.Repeat(1L, 13));
            sum.SetAtIndex(0L, 0);
            sum.GetAtIndex<long>(1).Should().Be(3L);
        }

        [TestMethod]
        public void Char_BroadcastOnBothSides_WrapsInUInt64AndCopiesToStridedOutput()
        {
            // np.broadcast_to(np.array([...], np.uint16).reshape(1, 6, 1), (3, 6, 3))
            using var source = np.array(new char[] { (char)65535, (char)7, (char)32769, (char)5, (char)65533, (char)65531 });
            using var row = source.reshape(1, 6, 1);
            using var a = np.broadcast_to(row, new Shape(3, 6, 3));
            using var sum = np.sum(a, 1);
            using var product = np.prod(a, -2, keepdims: true);
            sum.ToArray<ulong>().Should().Equal(Enumerable.Repeat(229380UL, 9));
            product.shape.Should().Equal(3L, 1L, 3L);
            product.ToArray<ulong>().Should().Equal(Enumerable.Repeat(9188891728052911603UL, 9));

            using var backing = np.full(new Shape(3, 6), 42UL);
            using var target = backing[":,1::2"];
            np.prod(a, 1, @out: target).Should().BeSameAs(target);
            backing.ToArray<ulong>().Should().Equal(Enumerable.Range(0, 18).Select(i => i % 2 == 0 ? 42UL : 9188891728052911603UL));
        }

        [TestMethod]
        public void InexactLoops_KeepNumPyReductionOrder()
        {
            // The same row sums to 4 using pairwise addition, but to 5 in the transposed iterator.
            using var row = np.array(new float[] { 1e8f, 1, -1e8f, 1, 1, 1, 1, 1 });
            using var rows = np.broadcast_to(row, new Shape(5, 8));
            using var columns = rows.T;
            using var pairwise = np.sum(rows, 1);
            using var sequential = np.sum(columns, 0);
            pairwise.ToArray<float>().Should().Equal(4f, 4f, 4f, 4f, 4f);
            sequential.ToArray<float>().Should().Equal(5f, 5f, 5f, 5f, 5f);
        }

        private static void Check<T, TAcc>(T[] values, TAcc sum, TAcc product, T narrowSum, T narrowProduct)
            where T : unmanaged where TAcc : unmanaged
        {
            using var row = np.array(values);
            using var a = np.broadcast_to(row, new Shape(13, 3));
            using var s = np.sum(a, -1);
            using var p = np.prod(a, 1);
            s.dtype.type.Should().Be(typeof(TAcc));
            p.dtype.type.Should().Be(typeof(TAcc));
            s.ToArray<TAcc>().Should().Equal(Enumerable.Repeat(sum, 13));
            p.ToArray<TAcc>().Should().Equal(Enumerable.Repeat(product, 13));

            using var ns = a.sum(1, dtype: typeof(T));
            using var npd = a.prod(-1, dtype: typeof(T));
            ns.typecode.Should().Be(row.typecode);
            npd.typecode.Should().Be(row.typecode);
            ns.ToArray<T>().Should().Equal(Enumerable.Repeat(narrowSum, 13));
            npd.ToArray<T>().Should().Equal(Enumerable.Repeat(narrowProduct, 13));
        }

        [TestMethod]
        [LongIndexing]
        public void WideInt32Row_WithVectorTail_LogicalSizeExceedsUInt32()
        {
            // np.broadcast_to(np.arange(65537, dtype='i4'), (65537, 65537)).sum(1)
            // Only the row and result need storage, together less than one MiB.
            const int width = 65537;
            using var row = np.array(Enumerable.Range(0, width).ToArray());
            using var a = np.broadcast_to(row, new Shape(width, width));
            using var sums = np.sum(a, 1);
            sums.typecode.Should().Be(NPTypeCode.Int64);
            sums.ToArray<long>().Should().Equal(Enumerable.Repeat(2147516416L, width));
        }

        [TestMethod]
        [DataRow("1::2")]
        [DataRow("::-2")]
        public void OffsetRowEndingAtBufferBoundary_Transposed_Keepdims(string slice)
        {
            using var source = np.array(new[] { 0, 2, 0, -3, 0, 5, 0, 7 });
            using var row = source[slice];
            using var rows = np.broadcast_to(row, new Shape(11, 4));
            using var columns = rows.T;
            using var sum = np.sum(columns, new[] { -2 }, keepdims: true);
            using var product = np.prod(columns, 0, keepdims: true);
            sum.shape.Should().Equal(1L, 11L);
            sum.Shape.Strides.Should().Equal(11L, 1L);
            product.Shape.Strides.Should().Equal(11L, 1L);
            sum.ToArray<long>().Should().Equal(Enumerable.Repeat(11L, 11));
            product.ToArray<long>().Should().Equal(Enumerable.Repeat(-210L, 11));
            sum.flags.owndata.Should().BeTrue();
            sum.Shape.IsWriteable.Should().BeTrue();
            sum.SetAtIndex(99L, 0);
            sum.GetAtIndex<long>(1).Should().Be(11);
            source.ToArray<int>().Should().Equal(0, 2, 0, -3, 0, 5, 0, 7);
        }

        [TestMethod]
        public void RepeatedAxesOnBothSides_KeepOutputLayout()
        {
            using var row = np.array(new[] { 2, -3, 5, 7 });
            using var column = row.reshape(1, 4, 1);
            using var a = np.broadcast_to(column, new Shape(2, 4, 5));
            using var sum = np.sum(a, 1, keepdims: true);
            using var product = np.prod(a, 1);
            sum.shape.Should().Equal(2L, 1L, 5L);
            sum.Shape.Strides.Should().Equal(5L, 5L, 1L);
            sum.ToArray<long>().Should().Equal(Enumerable.Repeat(11L, 10));
            product.shape.Should().Equal(2L, 5L);
            product.ToArray<long>().Should().Equal(Enumerable.Repeat(-210L, 10));
        }

        [TestMethod]
        public void ReducedZeroStride_StillCountsEveryCopy()
        {
            using var scalar = np.array(3);
            using var all = np.broadcast_to(scalar, new Shape(9, 4));
            using var s = np.sum(all, 1);
            using var p = np.prod(all, 1);
            s.ToArray<long>().Should().Equal(Enumerable.Repeat(12L, 9));
            p.ToArray<long>().Should().Equal(Enumerable.Repeat(81L, 9));

            using var row = np.array(new[] { 2, -3, 5, 7 });
            using var a = np.broadcast_to(row, new Shape(11, 4));
            using var sums = np.sum(a, 0);
            using var products = np.prod(a, 0);
            sums.ToArray<long>().Should().Equal(22L, -33L, 55L, 77L);
            products.ToArray<long>().Should().Equal(2048L, -177147L, 48828125L, 1977326743L);
        }

        [TestMethod]
        public void OneVaryingRetainedAxis_RequiresDistinctResults()
        {
            using var values = np.array(new[] { 2, -3, 5, 7 });
            using var pairs = values.reshape(2, 1, 2);
            using var a = np.broadcast_to(pairs, new Shape(2, 9, 2));
            using var s = np.sum(a, 2);
            using var p = np.prod(a, 2);
            s.ToArray<long>().Should().Equal(Enumerable.Repeat(-1L, 9).Concat(Enumerable.Repeat(12L, 9)));
            p.ToArray<long>().Should().Equal(Enumerable.Repeat(-6L, 9).Concat(Enumerable.Repeat(35L, 9)));
        }

        [TestMethod]
        public void DifferentMasksAndStridedOut_PreserveTheKeywordRoutes()
        {
            using var row = np.array(new[] { 2, -3, 5, 7 });
            using var a = np.broadcast_to(row, new Shape(3, 4));
            using var mask = np.array(new[,] {
                { true, false, false, true }, { false, true, true, false }, { false, false, false, false }
            });
            using var s = np.sum(a, 1, initial: 11, where: mask);
            using var p = np.prod(a, 1, initial: 2, where: mask);
            s.ToArray<long>().Should().Equal(20L, 13L, 11L);
            p.ToArray<long>().Should().Equal(28L, -30L, 2L);

            using var backing = np.full(new Shape(6), -1L);
            using var target = backing["1::2"];
            np.sum(a, 1, @out: target).Should().BeSameAs(target);
            backing.ToArray<long>().Should().Equal(-1L, 11L, -1L, 11L, -1L, 11L);
        }
    }
}
