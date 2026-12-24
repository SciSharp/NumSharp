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
