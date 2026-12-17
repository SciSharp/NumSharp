using System;
using System.Threading.Tasks;
using NumSharp.Tests.Collections;
using Pool = NumSharp.Backends.Unmanaged.Pooling.SizeBucketedBufferPool;

namespace NumSharp.Tests.Backends.Unmanaged
{
    // The pool counters are process-wide. Do not measure them alongside other tests.
    [TestClass]
    [DoNotParallelize]
    public class PoolPacingTests : TestClass
    {
        private static long BeginWindow()
        {
            GcQuiescence.CollectFull();
            // A foreign pace also starts a fresh native window. Balance the booking.
            Pool.BookForeign(Pool.PaceThresholdBytes);
            Pool.ReturnForeign(Pool.PaceThresholdBytes);
            return Pool.PacedCollections;
        }

        [TestMethod]
        public void DisposedEmptyAndEmptyLikeDoNotForceCollections()
        {
            using var prototype = np.empty((32, 128), NPTypeCode.Single, order: 'F');
            long before = BeginWindow();
            foreach (int bytes in new[] { 16 << 20, 40_000_000, (int)Pool.MaxPoolableBytes, 80_000_000 })
            {
                for (int i = 0; i < 4; i++)
                {
                    using (var empty = np.empty(bytes, NPTypeCode.Byte))
                        Assert.AreEqual((long)bytes, empty.size);
                    using (var like = np.empty_like(prototype, shape: new Shape(bytes / 4)))
                        Assert.AreEqual((long)bytes / 4, like.size);
                }
            }
            Assert.AreEqual(before, Pool.PacedCollections);
        }

        [TestMethod]
        public void ZeroedAndDirtyBuffersShareOneGrowthWindow()
        {
            long before = BeginWindow();
            for (int i = 0; i < 8; i++)
            {
                const int size = 3 << 20;
                IntPtr p = i % 2 == 0 ? Pool.TakeZeroed(size) : Pool.Take(size);
                Pool.Return(p, size);
            }
            Assert.AreEqual(before, Pool.PacedCollections);
        }

        [TestMethod]
        public void AViewStillHoldingItsOwnerTriggersTheNextMiss()
        {
            // The view covers just the last element but keeps the entire allocation alive.
            // Avoid allocating a user-configured window of hundreds of MiB in a unit test.
            if (Pool.PaceThresholdBytes > (64L << 20)) return;
            long before = BeginWindow();
            NDArray view;
            using (var owner = np.empty(new Shape(Pool.PaceThresholdBytes), NPTypeCode.Byte))
            {
                owner.SetAtIndex((byte)73, owner.size - 1);
                view = owner["-1:"];
            }
            using (view)
            {
                Assert.AreEqual(before, Pool.PacedCollections);
                ForceMiss();
                Assert.AreEqual((byte)73, view.GetAtIndex<byte>(0));
                Assert.AreEqual(before + (Pool.GcPacingEnabled && !Pool.GuardPagesEnabled ? 1 : 0), Pool.PacedCollections);
                ForceMiss();
            }
            // The view returned a buffer from a previous window. It must not
            // suppress a new window's pace by leaving a negative balance.
            before = Pool.PacedCollections;
            Pool.AccountForeignAllocation(Pool.PaceThresholdBytes);
            try
            {
                ForceMiss();
                Assert.AreEqual(before + (Pool.GcPacingEnabled && !Pool.GuardPagesEnabled ? 1 : 0), Pool.PacedCollections);
            }
            finally { Pool.AccountForeignRelease(Pool.PaceThresholdBytes); }
        }

        private static void ForceMiss()
        {
            // Below one page TakeZeroed goes to the allocator even if its bucket is warm.
            var ptr = Pool.TakeZeroed(64);
            Pool.Return(ptr, 64);
        }

        [TestMethod]
        public void BridgeReturnsCannotCancelPoolGrowth()
        {
            long before = BeginWindow();
            Pool.AccountForeignAllocation(Pool.PaceThresholdBytes);
            try
            {
                // A bridge reservation has a separate window from native string arenas.
                Pool.BookForeign(4096);
                Pool.ReturnForeign(4096);
                ForceMiss();
                Assert.AreEqual(before + (Pool.GcPacingEnabled && !Pool.GuardPagesEnabled ? 1 : 0), Pool.PacedCollections);
            }
            finally { Pool.AccountForeignRelease(Pool.PaceThresholdBytes); }
        }

        [TestMethod]
        public void ConcurrentTakesAndReturnsBalance()
        {
            long before = BeginWindow();
            const int bytes = 32768;
            int loops = StressBudget.Pick(full: 4096, ci: 256);
            Parallel.For(0, 8, new ParallelOptions { MaxDegreeOfParallelism = 8 }, i =>
            {
                for (int j = 0; j < loops; j++)
                {
                    var ptr = Pool.Take(bytes);
                    Pool.Return(ptr, bytes);
                }
            });
            ForceMiss();
            Assert.AreEqual(before, Pool.PacedCollections);
        }
    }
}
