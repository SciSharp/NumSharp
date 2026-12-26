using System;
using System.Numerics;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using Pool = NumSharp.Backends.Unmanaged.Pooling.SizeBucketedBufferPool;

namespace NumSharp.Tests.Creation;

[TestClass]
[DoNotParallelize]
public class NumericOverwriteTests
{
    [TestMethod]
    public unsafe void UnaryResultReusesDirtyPagesAtTheLimitAndKeepsFortranOrder()
    {
        const int n = (int)(Pool.MaxPoolableBytes / sizeof(double));
        using var input = np.full((n / 1024, 1024), 3.25, order: 'F');
        input.setflags(write: false);
        GcQuiescence.CollectFull();
        Pool.Clear();
        try
        {
            // A different dtype primes the same byte size. The first return only records it.
            using (var first = np.full(n, long.MaxValue)) { }
            long returns = Pool.Returns;
            nint address;
            using (var dirty = np.full(n, long.MaxValue))
                address = (nint)dirty.Address;
            bool retained = Pool.Returns != returns;
            long hits = Pool.Hits;
            NDArray tail;
            using (var result = np.negative(input))
            {
                if (retained)
                {
                    Assert.IsTrue(Pool.Hits > hits);
                    Assert.AreEqual(address, (nint)result.Address);
                }
                Assert.IsTrue(result.flags.owndata && result.Shape.IsFContiguous && result.Shape.IsWriteable);
                Assert.IsFalse(result.Shape.IsContiguous);
                Assert.AreEqual(-1, new ReadOnlySpan<double>(result.Address, n).IndexOfAnyExcept(-3.25));
                tail = result["-3:, -1"];
            }
            using (tail)
            {
                using (var other = np.positive(input))
                    Assert.AreEqual(-1, new ReadOnlySpan<double>(other.Address, n).IndexOfAnyExcept(3.25));
                using (var zero = np.zeros(n, np.int64)) AssertValue(zero, 0L);
                CollectionAssert.AreEqual(new[] { -3.25, -3.25, -3.25 }, tail.ToArray<double>());
            }
            Assert.IsFalse(input.Shape.IsWriteable);
        }
        finally
        {
            Pool.Clear();
        }
    }

    [TestMethod]
    public unsafe void FlatScansOverwriteEveryDirtyElementIncludingTheOddTail()
    {
        const int n = (int)(Pool.MaxPoolableBytes / sizeof(double)) + 1;
        using var ones = np.full(n, 1.0);
        using var reverse = ones["::-1"];
        using var minusOne = NDArray.Scalar(-1.0);
        using var repeated = np.broadcast_to(minusOne, new Shape(n));
        GcQuiescence.CollectFull();
        Pool.Clear();
        try
        {
            for (int i = 0; i < 2; i++)
            {
                using var poison = np.full(n, double.NaN);
            }
            long zeroed = Pool.ZeroedAllocs;
            using (var sum = np.cumsum(reverse))
            {
                Assert.AreEqual(n, sum.size);
                Assert.AreEqual(NPTypeCode.Double, sum.typecode);
                var p = (double*)sum.Address;
                for (int i = 0; i < n; i++)
                    if (p[i] != i + 1.0) Assert.Fail($"cumsum[{i}] = {p[i]}");
            }
            using (var prod = np.cumprod(repeated))
            {
                Assert.AreEqual(n, prod.size);
                Assert.AreEqual(NPTypeCode.Double, prod.typecode);
                var p = (double*)prod.Address;
                for (int i = 0; i < n; i++)
                    if (p[i] != ((i & 1) == 0 ? -1.0 : 1.0)) Assert.Fail($"cumprod[{i}] = {p[i]}");
            }
            Assert.AreEqual(zeroed, Pool.ZeroedAllocs);
        }
        finally
        {
            Pool.Clear();
        }
    }

    [TestMethod]
    public unsafe void DirtyArithmeticSlotsAreSharedOnlyAfterTheLastViewIsGone()
    {
        const int n = (int)(Pool.MaxPoolableBytes / sizeof(long));
        using var input = np.full(n, 11L);
        using var scalar = NDArray.Scalar(7L);
        using var complex = NDArray.Scalar(new Complex(7, -3));
        using var broadcast = np.broadcast_to(complex, new Shape(n / 2));
        GcQuiescence.CollectFull();
        Pool.Clear();
        try
        {
            for (int i = 0; i < 2; i++)
            {
                using var warm = np.add(input, scalar);
                AssertValue(warm, 18L);
            }
            long hits = Pool.Hits;
            NDArray tail;
            using (var product = np.multiply(input, input))
            {
                AssertValue(product, 121L);
                tail = product["-3:"];
            }
            using (tail)
            {
                if (!Pool.GuardPagesEnabled && Pool.MaxFilledBytes >= Pool.MaxPoolableBytes)
                {
                    var memory = GC.GetGCMemoryInfo();
                    if (memory.MemoryLoadBytes < memory.HighMemoryLoadThresholdBytes)
                        Assert.IsTrue(Pool.Hits > hits);
                }
                using (var difference = np.subtract(input, scalar)) AssertValue(difference, 4L);
                // The three bitwise ufuncs may all receive the previous dirty
                // buffer. Hold a view of the product throughout every return.
                using (var and = np.bitwise_and(input, scalar)) AssertValue(and, 3L);
                using (var or = np.bitwise_or(input, scalar)) AssertValue(or, 15L);
                using (var xor = np.bitwise_xor(input, scalar)) AssertValue(xor, 12L);
                using (var sum = np.add(broadcast, broadcast)) AssertValue(sum, new Complex(14, -6));
                using (var cleared = np.zeros(n, np.int64)) AssertValue(cleared, 0L);
                CollectionAssert.AreEqual(new long[] { 121, 121, 121 }, tail.ToArray<long>());
            }
            AssertValue(input, 11L);
        }
        finally
        {
            Pool.Clear();
        }
    }

    private static unsafe void AssertValue<T>(NDArray a, T expected) where T : unmanaged, IEquatable<T>
    {
        Assert.AreEqual(typeof(T), a.dtype.type);
        Assert.IsTrue(a.Shape.IsContiguous && a.Shape.IsWriteable);
        var values = new ReadOnlySpan<T>(a.Address, checked((int)a.size));
        Assert.AreEqual(-1, values.IndexOfAnyExcept(expected));
        GC.KeepAlive(a);
    }
}
