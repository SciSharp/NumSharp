using System;
using System.Numerics;
using System.Runtime.InteropServices;
using NumSharp.Backends.Kernels;
using Pool = NumSharp.Backends.Unmanaged.Pooling.SizeBucketedBufferPool;

namespace NumSharp.Tests.Creation
{
    [TestClass]
    [DoNotParallelize]
    public unsafe class SquareMatrixTests
    {
        [TestMethod]
        public void AllRunLengthsAndRowAlignments()
        {
            // Odd sides give every boundary residue, including a final empty zero run.
            // Use a non-symmetric pattern so a misplaced byte of a wide lane is visible.
            Check((byte)0xab);
            Check((ushort)0xabcd);
            Check(0x12345678u);
            Check(0x123456789abcdef0ul);
            Check(new Complex(-2.75, 1.25));

            static void Check<T>(T value) where T : unmanaged
            {
                for (int n = 2; n <= 69; n++)
                {
                    int count = n * n;
                    using var storage = np.empty(count + 1, typeof(T));
                    var bytes = new Span<byte>(storage.Address, (count + 1) * sizeof(T));
                    // Also exercise a base address with less alignment than one element.
                    for (int skip = sizeof(T); skip >= 1; skip /= 2)
                    {
                        T* start = (T*)((byte*)storage.Address + skip);
                        bytes.Fill(0xcd);
                        SquareMatrixFill.Triangle(start, n, value, zeroed: false);
                        Assert.IsTrue(bytes[..skip].IndexOfAnyExcept((byte)0xcd) < 0);
                        Assert.IsTrue(bytes[(skip + count * sizeof(T))..].IndexOfAnyExcept((byte)0xcd) < 0);
                        VerifyTriangle(start, n, value);
                    }
                    GC.KeepAlive(storage);
                }
            }
        }

        private static void VerifyTriangle<T>(T* p, int n, T one) where T : unmanaged
        {
            T[] ones = new T[n];
            ones.AsSpan().Fill(one);
            var prefix = MemoryMarshal.AsBytes(ones.AsSpan());
            for (int i = 1; i <= n; i++, p += n)
            {
                var row = new ReadOnlySpan<byte>(p, n * sizeof(T));
                int bytes = i * sizeof(T);
                Assert.IsTrue(row[..bytes].SequenceEqual(prefix[..bytes]), $"Prefix {i} of {n}");
                Assert.IsTrue(row[bytes..].IndexOfAnyExcept((byte)0) < 0, $"Suffix {i} of {n}");
            }
        }

        [TestMethod]
        public void StreamingEdgesAndLastElement()
        {
            // Just over 16 MiB for each width. The guard-page run forces the streaming
            // threshold down to exercise the same tails as the cached default.
            Check(4097, (byte)1);
            Check(2897, (Half)1);
            Check(2049, 1f);
            Check(1449, 1L);
            Check(1025, 1m);

            static void Check<T>(int n, T one) where T : unmanaged
            {
                using var t = np.tri(n, dtype: typeof(T));
                VerifyTriangle((T*)t.Address, n, one);
            }
        }

        [TestMethod]
        public void DirtyEyeMustReplaceEveryByte()
        {
            // Poison with another dtype, then mutate both a diagonal entry and the
            // last off-diagonal before changing order. Neither case can trust a hit.
            foreach (int n in new[] { 32, 33, 257, 1025, 2897 })
            {
                using (var dirty = np.empty(n * n, np.int32))
                    new Span<byte>(dirty.Address, n * n * sizeof(float)).Fill(0xff);
                // The large slot only retains a block after the second matching return.
                foreach (char order in "CFCF")
                {
                    using var a = np.eye(n, dtype: np.float32, order: order);
                    var bits = new Span<int>(a.Address, n * n);
                    for (int i = 0; i < n; i++)
                    {
                        var row = bits.Slice(i * n, n);
                        Assert.IsTrue(row[..i].IndexOfAnyExcept(0) < 0);
                        Assert.AreEqual(0x3f800000, row[i]);
                        Assert.IsTrue(row[(i + 1)..].IndexOfAnyExcept(0) < 0);
                    }
                    bits[0] = 0;
                    bits[1] = int.MinValue;
                    bits[^2] = 0x7fc12345;
                    bits[^1] = -1;
                }
            }
        }

        [TestMethod]
        public void EyeClearHandlesArbitraryDirtyBlocksAndTail()
        {
            foreach (int count in new[] { 4096, 4097, 4351, 4352, (1 << 20) + 63 })
            {
                using var storage = np.empty(count + 1, np.uint8);
                var bytes = new Span<byte>(storage.Address, count + 1);
                bytes.Clear();
                bytes[0] = 0xd7;
                bytes[1] = 1;
                bytes[256] = 0x80;
                bytes[1025] = 0x40;
                bytes[^1] = 0xff;
                SquareMatrixFill.ClearEye((byte*)storage.Address + 1, count);
                Assert.AreEqual((byte)0xd7, bytes[0]);
                Assert.IsTrue(bytes[1..].IndexOfAnyExcept((byte)0) < 0);
            }
        }

        [TestMethod]
        public void SingleEyeSlotIsBoundedAndDoesNotOwnLiveViews()
        {
            const int side = 317;
            // When disabled the regular zeros allocator applies (including its
            // independent Linux bucket for requests below 1 MiB).
            if (Pool.MaxFilledBytes < side * side * sizeof(float) || Pool.GuardPagesEnabled)
                return;
            GcQuiescence.CollectFull();
            Pool.Clear();
            try
            {
                long returns = Pool.Returns;
                using (np.eye(side, dtype: np.float32)) { }
                Assert.AreEqual(returns, Pool.Returns);
                using (var dirty = np.eye(side, dtype: np.float32))
                    dirty.SetAtIndex(-35f, 1);
                bool cached = Pool.Returns != returns;
                long hits = Pool.Hits;
                NDArray view;
                using (var a = np.eye(side, dtype: np.float32, order: 'F'))
                {
                    Assert.AreEqual(hits + (cached ? 1 : 0), Pool.Hits);
                    Assert.AreEqual(0f, a.item(1));
                    a.SetAtIndex(37f, a.size - 1);
                    view = a["-1:, -1:"];
                }
                using (view)
                {
                    using var another = np.eye(side, dtype: np.float32);
                    Assert.AreEqual(37f, view.item(0));
                    Assert.AreEqual(1f, another.item(another.size - 1));
                }

                // A different side evicts this slot. It must not spill into
                // a regular size bucket, even when an additional owner returns.
                using (np.eye(side + 1, dtype: np.float32)) { }
                hits = Pool.Hits;
                using (np.empty((side, side), np.float32)) { }
                Assert.AreEqual(hits, Pool.Hits);
            }
            finally
            {
                Pool.Clear();
            }
        }

        [TestMethod]
        public void MatrixAndScalarFillShareOnlyReleasedStorage()
        {
            // 2049 squared complex128 cells are just outside the ordinary pool.
            // Reuse across classes must not reinterpret an earlier owner's values.
            const int n = 2049;
            GcQuiescence.CollectFull();
            Pool.Clear();
            try
            {
                using (np.full(n * n, -17m)) { }
                long returns = Pool.Returns;
                using (np.full(n * n, -18m)) { }
                bool cached = Pool.Returns != returns;
                long hits = Pool.Hits;
                NDArray view;
                using (var t = np.tri(n, dtype: NPTypeCode.Complex))
                {
                    VerifyTriangle((Complex*)t.Address, n, Complex.One);
                    Assert.AreEqual(hits + (cached ? 1 : 0), Pool.Hits);
                    view = t["-1:, -1:"];
                }
                using (view)
                using (var other = np.tri(n, dtype: NPTypeCode.Decimal))
                {
                    VerifyTriangle((decimal*)other.Address, n, 1m);
                    Assert.AreEqual(Complex.One, view.item(0));
                }
                using var scalar = np.full(n * n, -19m);
                Assert.AreEqual(-19m, scalar.item(n * n - 1));
            }
            finally
            {
                Pool.Clear();
            }
        }
    }
}
