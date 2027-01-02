using System;
using System.Numerics;
using System.Runtime.InteropServices;
using NumSharp.Backends.Unmanaged;
using Pool = NumSharp.Backends.Unmanaged.Pooling.SizeBucketedBufferPool;

namespace NumSharp.Tests.Creation
{
    [TestClass]
    [DoNotParallelize]
    public class ScalarFillTests
    {
        // One complete pass verifies the exact representation at every offset, including vector tails.
        // The first slot must match the independent scalar, and each following slot must match its predecessor.
        private static unsafe void Check<T>(NDArray a, T expected) where T : unmanaged
        {
            Assert.AreEqual(typeof(T), a.dtype.type);
            var bytes = new ReadOnlySpan<byte>(a.Address, checked((int)(a.size * sizeof(T))));
            Assert.IsTrue(bytes[..sizeof(T)].SequenceEqual(new ReadOnlySpan<byte>(&expected, sizeof(T))), typeof(T).Name);
            Assert.IsTrue(bytes[sizeof(T)..].SequenceEqual(bytes[..^sizeof(T)]), typeof(T).Name);
            GC.KeepAlive(a);
        }

        [TestMethod]
        public void EveryLaneFillsTheLastPartialCacheLine()
        {
            Exercise(true, true);
            Exercise((byte)1, (byte)231);
            Exercise((sbyte)1, (sbyte)-101);
            Exercise((short)1, (short)-1234);
            Exercise((ushort)1, (ushort)54321);
            Exercise((char)1, '\uabcd');
            Exercise(1, int.MinValue + 17);
            Exercise(1u, 0xabcde123u);
            Exercise(1L, long.MinValue + 49);
            Exercise(1UL, 0xfedcba9876543210UL);
            Exercise((Half)1, BitConverter.UInt16BitsToHalf(0xfe57));
            Exercise(1f, BitConverter.UInt32BitsToSingle(0xffc12345));
            Exercise(1d, BitConverter.UInt64BitsToDouble(0x7ff8000123456789));
            Exercise(1m, -123456.78900m);
            Exercise(Complex.One, new Complex(-0.0, BitConverter.UInt64BitsToDouble(0xfff8000123456789)));

            static unsafe void Exercise<T>(T one, T value) where T : unmanaged
            {
                int n = (32 << 20) / sizeof(T) + 3;
                using var prototype = np.empty(n, typeof(T));
                using (var a = np.ones(n, typeof(T))) Check(a, one);
                using (var a = np.ones_like(prototype)) Check(a, one);
                using (var a = np.full(n, value, typeof(T))) Check(a, value);
                using (var a = np.full_like(prototype, value)) Check(a, value);
                using (var a = np.full_like(prototype, 0)) Check(a, default(T));
            }
        }

        [TestMethod]
        public void TheZeroShortcutTestsStorageAfterConversion()
        {
            const int bytes = (int)Pool.MaxPoolableBytes;
            using (var negative = np.full(bytes / 2, -0.0, NPTypeCode.Half))
                Check(negative, BitConverter.UInt16BitsToHalf(0x8000));
            using (var negative = np.full(bytes / 4 + 1, -0.0, NPTypeCode.Single))
                Check(negative, -0.0f);
            using (var negative = np.full(bytes / 8, -0.0))
                Check(negative, -0.0);
            using (var negative = np.full(bytes / 16, new Complex(0.0, -0.0)))
                Check(negative, new Complex(0.0, -0.0));
            var scaledZero = new decimal(0, 0, 0, true, 5);
            using (var scaled = np.full(bytes / 16, scaledZero))
                Check(scaled, scaledZero);
            using (var prototype = np.empty(bytes / 4 + 1, NPTypeCode.Int32))
            using (var zero = np.full_like(prototype, 0.75))
                Check(zero, 0);
            using (var zero = np.full(bytes / 8, 0, NPTypeCode.Double))
                Check(zero, 0d);
        }

        [TestMethod]
        public void LargeFillReuseRespectsOwnersSizesAndClear()
        {
            const int n = (int)Pool.MaxPoolableBytes / sizeof(int);
            // Drain finalizers from earlier tests before reading the process-wide pool counters.
            GcQuiescence.CollectFull();
            Pool.Clear();
            try
            {
                long hits = Pool.Hits;
                long returns = Pool.Returns;
                using (var first = np.full(n, 17)) Check(first, 17);
                Assert.AreEqual(returns, Pool.Returns, "A one-off large result must be released.");
                using (var second = np.full(n, 23)) Check(second, 23);
                Assert.AreEqual(hits, Pool.Hits);

                // Low-memory and guard-page configurations deliberately decline retention.
                bool cached = Pool.Returns != returns;
                var memory = GC.GetGCMemoryInfo();
                if (Pool.GuardPagesEnabled || Pool.MaxFilledBytes < Pool.MaxPoolableBytes)
                    Assert.IsFalse(cached);
                else if (memory.MemoryLoadBytes < memory.HighMemoryLoadThresholdBytes)
                    Assert.IsTrue(cached);

                NDArray view;
                using (var owner = np.full(n, 73))
                {
                    Check(owner, 73);
                    view = owner["-1:"];
                }
                Assert.AreEqual(hits + (cached ? 1 : 0), Pool.Hits);
                using (view)
                using (var other = np.full(n, -19))
                {
                    Assert.AreEqual(73, view.GetAtIndex<int>(0));
                    Check(other, -19);
                    Assert.AreEqual(hits + (cached ? 1 : 0), Pool.Hits);
                }

                // A dirty buffer cannot satisfy a zero request. A different size must miss.
                hits = Pool.Hits;
                using (var zero = np.full(n, 0)) Check(zero, 0);
                using (var larger = np.full(n + 1, 99)) Check(larger, 99);
                Assert.AreEqual(hits, Pool.Hits);
                using (var same = np.full(n + 1, 87)) Check(same, 87);
                Pool.Clear();
                hits = Pool.Hits;
                using (var fresh = np.full(n + 1, 11)) Check(fresh, 11);
                Assert.AreEqual(hits, Pool.Hits);
            }
            finally
            {
                Pool.Clear();
            }
        }

        [TestMethod]
        public unsafe void SmallAndOddSizedUnmanagedBlocks()
        {
            foreach (int n in new[] { 0, 1, 2, 7, 15, 16, 17, 63, 64, 65, 4095, 4096, 4097 })
            {
                var block = new UnmanagedMemoryBlock<Triple>(n, new Triple { X = 1, Y = 23, Z = 204 });
                try
                {
                    for (int i = 0; i < n; i++)
                    {
                        Assert.AreEqual((byte)1, block.Address[i].X);
                        Assert.AreEqual((byte)23, block.Address[i].Y);
                        Assert.AreEqual((byte)204, block.Address[i].Z);
                    }
                }
                finally
                {
                    block.Free();
                }
            }
        }

        [StructLayout(LayoutKind.Sequential, Pack = 1)]
        private struct Triple { public byte X, Y, Z; }
    }
}
