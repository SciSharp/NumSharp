using System;
using System.Collections.Generic;
using System.Linq;

namespace NumSharp.Tests.RandomSampling
{
    /// <summary>
    ///     Random integers whose words are drawn ahead and cut in registers (<c>BoundedIntegers.Fill</c>) against NumPy's loops, one piece and one
    ///     word at a time: the same values, nothing written beside them, and the generator left at the same place of its stream.
    /// </summary>
    [TestClass]
    public class BoundedIntegerPiecesTests
    {
        /// <summary>Leaves the hook as other tests of this thread expect it, also after a failure.</summary>
        [TestCleanup]
        public void ResetHook() => BoundedIntegers.OnePieceAtATime = false;

        /// <summary>Lengths around a word, a vector of pieces and the words that are drawn at once.</summary>
        private static readonly int[] Counts = { 1, 2, 3, 4, 5, 7, 8, 9, 31, 32, 33, 63, 64, 65, 100, 511, 512, 513, 1023, 1025, 2047, 2048, 2049, 5000 };

        /// <summary>Bytes, halves and bools, every kind of range, both rules, both engines, and a stream that begins with a buffered half word.</summary>
        [TestMethod]
        public void NarrowValuesAndTheStream_AreNumPys()
        {
            var ranges = new Dictionary<int, ulong[]>
            {
                [1] = new ulong[] { 0, 1 },
                [8] = new ulong[] { 0, 1, 2, 3, 6, 63, 64, 99, 126, 127, 128, 129, 199, 253, 254, 255 },
                [16] = new ulong[] { 0, 1, 2, 99, 255, 256, 999, 32766, 32767, 32768, 32769, 50000, 65533, 65534, 65535 }
            };
            foreach (var (width, some) in ranges)
                foreach (ulong range in some)
                    foreach (ulong low in new ulong[] { 0, 5, width == 1 ? 1 : width == 8 ? 0xCEul : 0xFF9Cul })
                        foreach (bool masked in new[] { false, true })
                            foreach (bool legacy in new[] { false, true })
                                foreach (int count in Counts)
                                    Compare(width, low, range, masked, legacy, count, count % 2 == 1, one =>
                                    {
                                        BoundedIntegers.OnePieceAtATime = one;
                                        return BoundedIntegers.Fill;
                                    });
        }

        /// <summary>32-bit words for 4- and 8-byte integers: ranges of which none, some and nearly half of the words are refused.</summary>
        [TestMethod]
        public void WordValuesAndTheStream_AreNumPys()
        {
            foreach (int width in new[] { 32, 64 })
                foreach (ulong range in new ulong[] { 1, 2, 99, 127, 999, 65535, 1_000_000_006, 0x7FFFFFFE, 0x7FFFFFFF, 0x80000000, 0x80000001, 0xC0000000, 0xFFFFFFFD, 0xFFFFFFFE, 0xFFFFFFFF })
                    foreach (ulong low in new ulong[] { 0, 5, width == 32 ? 0xFFFFFFCEul : 0xFFFFFFFFFFFFFFCEul })
                        foreach (bool masked in new[] { false, true })
                            foreach (bool legacy in new[] { false, true })
                                foreach (int count in Counts)
                                    Compare(width, low, range, masked, legacy, count, count % 2 == 1, one => one ? WordByWord : BoundedIntegers.Fill);
        }

        /// <summary>64-bit words, whose low bound is added in vectors.</summary>
        [TestMethod]
        public void LongValuesAndTheStream_AreNumPys()
        {
            foreach (ulong range in new ulong[] { 1UL << 32, (1UL << 40) - 1, (1UL << 63) + 1, ulong.MaxValue - 1, ulong.MaxValue })
                foreach (ulong low in new ulong[] { 0, 5, 1UL << 63 })
                    foreach (bool masked in new[] { false, true })
                        foreach (int count in Counts)
                            Compare(64, low, range, masked, legacy: false, count, half: false, one => one ? WordByWord : BoundedIntegers.Fill);
        }

        /// <summary>A fill of an array.</summary>
        /// <param name="bg">The generator.</param>
        /// <param name="nd">The array.</param>
        /// <param name="count">Its values.</param>
        /// <param name="width">1 for bools, 8, 16, 32 or 64.</param>
        /// <param name="low">The low bound's bits.</param>
        /// <param name="range">The closed interval's length.</param>
        /// <param name="masked">The legacy generator's rule.</param>
        private delegate void Filling(BitGenerator bg, NDArray nd, long count, int width, ulong low, ulong range, bool masked);

        /// <summary>Fills an array in both ways, from generators at the same place, and compares the values, what lies behind them and the next draws.</summary>
        /// <param name="width">The width.</param>
        /// <param name="low">The low bound's bits.</param>
        /// <param name="range">The closed interval's length.</param>
        /// <param name="masked">The legacy generator's rule.</param>
        /// <param name="legacy">The Mersenne Twister instead of PCG64.</param>
        /// <param name="count">The values.</param>
        /// <param name="half">Whether a 32-bit word is drawn first, so that PCG64 begins with the other half of its word.</param>
        /// <param name="way">Gives the fill for NumPy's way (true) and for the one under test.</param>
        private static void Compare(int width, ulong low, ulong range, bool masked, bool legacy, int count, bool half, Func<bool, Filling> way)
        {
            NPTypeCode type = width switch { 1 => NPTypeCode.Boolean, 8 => NPTypeCode.Byte, 16 => NPTypeCode.UInt16, 32 => NPTypeCode.UInt32, _ => NPTypeCode.UInt64 };
            var bytes = new byte[2][];
            var next = new (uint, ulong)[2];
            for (int k = 0; k < 2; k++)
            {
                BitGenerator bg = legacy ? new MT19937(count) : new PCG64(count);
                if (half)
                    bg.NextUInt32();
                using NDArray all = np.zeros(new Shape(count + 40), type), some = all[$":{count}"];
                way(k == 1)(bg, some, count, width, low, range, masked);
                bytes[k] = all.tobytes();
                next[k] = (bg.NextUInt32(), bg.NextUInt64());
            }

            string what = $"{count} values of {width} bits in [{low}, +{range}], {(masked ? "masked" : "Lemire")}, {(legacy ? "MT19937" : "PCG64")}{(half ? ", from a half word on" : "")}";
            int same = bytes[0].AsSpan().CommonPrefixLength(bytes[1]);
            if (same != bytes[0].Length)
                Assert.Fail($"{what}: byte {same} is {bytes[0][same]}, not {bytes[1][same]}");
            if (next[0] != next[1])
                Assert.Fail($"{what}: the stream goes on at another place");
        }

        /// <summary>NumPy's <c>random_bounded_uint32_fill</c> and <c>random_bounded_uint64_fill</c>, one word at a time.</summary>
        /// <param name="bg">The generator.</param>
        /// <param name="nd">The array.</param>
        /// <param name="count">Its values.</param>
        /// <param name="width">32 or 64.</param>
        /// <param name="low">The low bound's bits.</param>
        /// <param name="range">The closed interval's length.</param>
        /// <param name="masked">The legacy generator's rule.</param>
        private static unsafe void WordByWord(BitGenerator bg, NDArray nd, long count, int width, ulong low, ulong range, bool masked)
        {
            ulong mask = BoundedIntegers.GenMask(range);
            for (long k = 0; k < count; k++)
            {
                ulong value = BoundedIntegers.RandomBoundedUInt64(bg, 0, range, mask, masked) + low;
                if (width == 32)
                    ((uint*)nd.Address)[nd.Shape.offset + k] = (uint)value;
                else
                    ((ulong*)nd.Address)[nd.Shape.offset + k] = value;
            }
        }
    }
}
