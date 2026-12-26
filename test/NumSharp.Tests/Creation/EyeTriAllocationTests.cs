using System;
using Pool = NumSharp.Backends.Unmanaged.Pooling.SizeBucketedBufferPool;

namespace NumSharp.Tests.Creation
{
    [TestClass]
    [DoNotParallelize]
    public class EyeTriAllocationTests
    {
        [TestMethod]
        public void FortranEyeAllocatesOnlyItsResult()
        {
            // Small matrices take the pool's zeroed route on every OS. The old F copy
            // took an additional dirty buffer, even for diagonals outside the matrix.
            using (np.eye(1, dtype: np.float64, order: 'F')) { }
            foreach (int k in new[] { -1, 0, 1, 7, int.MinValue })
            {
                long zeroed = Pool.ZeroedAllocs;
                long rents = Pool.Hits + Pool.Misses;
                using var a = np.eye(5, 7, k, np.float64, 'F');
                Assert.AreEqual(zeroed + 1, Pool.ZeroedAllocs);
                // TakeGuarded also counts the zeroed result itself as a miss.
                Assert.AreEqual(rents + (Pool.GuardPagesEnabled ? 1 : 0), Pool.Hits + Pool.Misses);
                Assert.IsTrue(a.flags.owndata && a.Shape.IsWriteable && a.Shape.IsFContiguous);
                Assert.IsFalse(a.Shape.IsContiguous);
            }
        }

        [TestMethod]
        public void DiagonalCanEndAtTheVeryLastElement()
        {
            // For an F-ordered 65 x 257 the first one is in the middle of the
            // buffer and the last one occupies the final 16 bytes before a guard page.
            using var a = np.eye(65, 257, 192, NPTypeCode.Complex, 'F');
            Assert.AreEqual(System.Numerics.Complex.One, a.item(192));
            Assert.AreEqual(System.Numerics.Complex.One, a.item(a.size - 1));
            Assert.AreEqual(System.Numerics.Complex.Zero, a.item(a.size - 2));
            using var b = np.eye(257, 65, -192, NPTypeCode.Complex, 'F');
            Assert.AreEqual(System.Numerics.Complex.One, b.item(b.size - 1));
            Assert.AreEqual(System.Numerics.Complex.Zero, b.item(b.size - 2));
        }

        [TestMethod]
        public void RentTrianglePrefixBeforeTheLargeOutput()
        {
            GcQuiescence.CollectFull();
            // Start a fresh pacing window before counting collections.
            Pool.BookForeign(Pool.PaceThresholdBytes);
            Pool.ReturnForeign(Pool.PaceThresholdBytes);
            long before = Pool.PacedCollections;
            for (int i = 0; i < 12; i++)
            {
                using var t = np.tri(2048, 2048, dtype: np.int32);
                Assert.AreEqual(1, t.GetAtIndex<int>(0));
                Assert.AreEqual(0, t.GetAtIndex<int>(2047));
                Assert.AreEqual(1, t.GetAtIndex<int>(t.size - 1));
            }
            // A one-row triangle needs only one source element. Even preallocating
            // a full source row here would put 16 MiB in the pacing window.
            using (var wide = np.tri(1, 1 << 22, dtype: np.int32))
            {
                Assert.AreEqual(1, wide.GetAtIndex<int>(0));
                Assert.AreEqual(0, wide.GetAtIndex<int>(wide.size - 1));
            }
            Assert.AreEqual(before, Pool.PacedCollections);
        }

        [TestMethod]
        public void ValidateTriangleSizeBeforeRentingAnyPrefix()
        {
            long allocations = Pool.Hits + Pool.Misses + Pool.ZeroedAllocs;
            var ex = Assert.ThrowsExactly<ValueError>(() => np.tri(int.MaxValue, int.MaxValue, dtype: np.float64));
            Assert.IsTrue(ex.Message.StartsWith("array is too big", StringComparison.Ordinal));
            Assert.AreEqual(allocations, Pool.Hits + Pool.Misses + Pool.ZeroedAllocs);
        }

        [TestMethod]
        public void NumericDescriptorsSurviveTheConstantAndPartialPaths()
        {
            foreach (var dtype in new[] { np.intc, np.longlong, np.longdouble })
            {
                using var eye = np.eye(3, 4, 1, dtype, 'F');
                Assert.AreSame(dtype, eye.dtype);
                foreach (int k in new[] { -3, 0, 3 })
                {
                    using var a = np.tri(3, 4, k, dtype);
                    Assert.AreSame(dtype, a.dtype);
                }
            }
        }
    }
}
