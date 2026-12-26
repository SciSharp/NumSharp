using System;
using System.Linq;

namespace NumSharp.Tests.RandomSampling
{
    /// <summary>
    ///     The Fisher-Yates shuffle that draws its words ahead (<c>BoundedIntegers.ShuffleRaw</c>) against NumPy's <c>_shuffle_raw</c>, one draw at
    ///     a time: the same order, and the generator left at the same place of its stream.
    /// </summary>
    [TestClass]
    public class ShuffleStreamTests
    {
        /// <summary>Every width, lengths around the read-ahead and the powers of two, steps in both directions, both engines, and a stream that begins
        ///     with a buffered half word.</summary>
        [TestMethod]
        public unsafe void TheOrderAndTheStream_AreNumPys()
        {
            foreach (bool legacy in new[] { false, true })
                foreach (int size in new[] { 1, 2, 4, 8, 16 })
                    foreach (int n in new[] { 0, 1, 2, 3, 4, 5, 8, 9, 100, 511, 512, 513, 514, 1023, 1025, 5000 })
                        foreach (int step in new[] { 1, 3, -1 })
                            foreach (bool half in new[] { false, true })
                            {
                                string what = $"{n} elements of {size} bytes, step {step}, {(legacy ? "MT19937" : "PCG64")}{(half ? " with a half word" : "")}";
                                BitGenerator one = Engine(legacy, n + size), two = Engine(legacy, n + size);
                                if (half)
                                {
                                    one.NextUInt32();
                                    two.NextUInt32();
                                }

                                int bytes = System.Math.Max(1, n * size * System.Math.Abs(step));
                                byte[] a = new byte[bytes], b = new byte[bytes];
                                new System.Random(n).NextBytes(a);
                                a.CopyTo(b, 0);
                                fixed (byte* p = a)
                                fixed (byte* q = b)
                                {
                                    long first = step < 0 ? (n - 1) * (long)size : 0;
                                    BoundedIntegers.ShuffleRaw(one, p + first, n, step * size, size);
                                    OneAtATime(two, q + first, n, step * size, size);
                                }

                                if (!a.SequenceEqual(b))
                                    Assert.Fail($"{what}: another order");
                                if (one.NextUInt32() != two.NextUInt32() || one.NextUInt64() != two.NextUInt64())
                                    Assert.Fail($"{what}: the stream goes on at another place");
                            }
        }

        /// <summary>The order of rows, which the same draws give.</summary>
        [TestMethod]
        public void TheOrderOfRows()
        {
            foreach (int m in new[] { 1, 2, 7, 600 })
            {
                BitGenerator one = Engine(false, m), two = Engine(false, m);
                long[] now = BoundedIntegers.FisherYatesIndices(one, m), expected = Enumerable.Range(0, m).Select(k => (long)k).ToArray();
                for (long i = m - 1; i >= 1; i--)
                {
                    long j = (long)BoundedIntegers.RandomInterval(two, (ulong)i);
                    (expected[i], expected[j]) = (expected[j], expected[i]);
                }

                now.Should().Equal(expected);
                one.NextUInt64().Should().Be(two.NextUInt64());
            }
        }

        /// <summary>A bit generator.</summary>
        /// <param name="legacy">The Mersenne Twister of <c>np.random.seed</c>; otherwise <c>default_rng</c>'s PCG64.</param>
        /// <param name="seed">The seed.</param>
        /// <returns>The generator.</returns>
        private static BitGenerator Engine(bool legacy, int seed) => legacy ? new MT19937(seed) : new PCG64(seed);

        /// <summary>NumPy's <c>_shuffle_raw</c>.</summary>
        /// <param name="bg">The generator.</param>
        /// <param name="first">Element 0.</param>
        /// <param name="n">The elements.</param>
        /// <param name="step">Bytes from one to the next.</param>
        /// <param name="size">An element's bytes.</param>
        private static unsafe void OneAtATime(BitGenerator bg, byte* first, long n, long step, int size)
        {
            byte* room = stackalloc byte[16];
            for (long i = n - 1; i >= 1; i--)
            {
                long j = (long)BoundedIntegers.RandomInterval(bg, (ulong)i);
                if (i == j)
                    continue;
                Buffer.MemoryCopy(first + j * step, room, 16, size);
                Buffer.MemoryCopy(first + i * step, first + j * step, size, size);
                Buffer.MemoryCopy(room, first + i * step, size, size);
            }
        }
    }
}
