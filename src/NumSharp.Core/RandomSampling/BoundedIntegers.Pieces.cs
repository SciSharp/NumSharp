using System;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

// =============================================================================
// BoundedIntegers.Pieces.cs — random integers of 1 and 2 bytes, and bools, from words that are drawn ahead and cut in registers
// =============================================================================
//
// NumPy's narrow fills cut every 32-bit word into pieces, the lowest first: four bytes, two halves or 32 bits. A value takes pieces from the
// stream until its rule accepts one, and what is left of the last word at the end of a fill is dropped. One piece at a time, that is a virtual
// call a word and two tests a piece: 11 ns a byte.
//
// Every value takes at least one piece. So with k values missing and no piece left, the next k pieces are certain to be looked at, and their
// words may be drawn at once: the generator stands where one draw at a time leaves it (the argument of Bounded32Chunk). And whether a piece is
// accepted depends on nothing but the piece. So the rule is applied to 32 of them at a time, and the accepted ones are moved together after it.
// =============================================================================

namespace NumSharp
{
    internal static partial class BoundedIntegers
    {
        /// <summary>
        ///     Test hook: on the current thread, narrow integers and bools are made one piece at a time, by the loops written like NumPy's. Both must
        ///     give the same values and leave the generator at the same place.
        /// </summary>
        [ThreadStatic] internal static bool OnePieceAtATime;

        /// <summary>The words that are drawn at once: 2 KB, which stay in the first-level cache while they are cut.</summary>
        private const int PieceWords = 512;

        /// <summary>Whether words may be cut in memory: the lowest piece of a word has to be the first one there.</summary>
        private static bool CutsWords => BitConverter.IsLittleEndian && !OnePieceAtATime;

        /// <summary>
        ///     Fills integers of 1 or 2 bytes: the values of NumPy's <c>random_bounded_uint8_fill</c> and <c>random_bounded_uint16_fill</c>, and the
        ///     generator left where they leave it.
        /// </summary>
        /// <typeparam name="T">byte or ushort; signed integers are filled as their bits.</typeparam>
        /// <param name="bg">The bit generator (the caller holds its lock).</param>
        /// <param name="to">The first value.</param>
        /// <param name="count">How many.</param>
        /// <param name="low">The low bound's bits.</param>
        /// <param name="range">The closed interval's length, not 0 (which draws nothing).</param>
        /// <param name="useMasked">Masked rejection (the legacy generator's rule) instead of Lemire's.</param>
        [SkipLocalsInit] // the words are drawn before they are read
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static unsafe void FillPieces<T>(BitGenerator bg, T* to, long count, uint low, uint range, bool useMasked) where T : unmanaged
        {
            uint all = sizeof(T) == 1 ? byte.MaxValue : ushort.MaxValue;
            int perWord = sizeof(uint) / sizeof(T);
            // Lemire's rule can't express the full range. NumPy takes the piece as it is there, which is the mask that covers everything.
            bool masked = useMasked || range == all;
            uint by = masked ? (uint)GenMask(range) : range + 1, bound = masked ? range : (all - range) % by;
            // For a power of two either rule accepts every piece.
            bool certain = masked ? by == range : bound == 0;

            uint* words = stackalloc uint[PieceWords];
            byte* accepted = stackalloc byte[PieceWords * sizeof(uint)];
            for (long done = 0; done < count;)
            {
                long left = count - done;
                int drawn = (int)Math.Min(PieceWords, (left + perWord - 1) / perWord), pieces = drawn * perWord;
                bg.FillUInt32(words, drawn);
                T* piece = (T*)words;
                Cut(piece, pieces, low, by, bound, masked, accepted);
                if (certain)
                {
                    int taken = (int)Math.Min(pieces, left);
                    Unsafe.CopyBlockUnaligned(to + done, piece, (uint)(taken * sizeof(T)));
                    done += taken;
                }
                else if (left >= pieces)
                    // Without a branch: a value that isn't accepted is written over by the next one.
                    for (int k = 0; k < pieces; k++)
                    {
                        to[done] = piece[k];
                        done += accepted[k];
                    }
                else
                    for (int k = 0; k < pieces && done < count; k++)
                    {
                        to[done] = piece[k];
                        done += accepted[k];
                    }
            }
        }

        /// <summary>Applies a rule to pieces, each of which becomes its value.</summary>
        /// <typeparam name="T">byte or ushort.</typeparam>
        /// <param name="p">The pieces; receives the values, the low bound added.</param>
        /// <param name="count">How many.</param>
        /// <param name="low">The low bound's bits.</param>
        /// <param name="by">The mask, or the factor of Lemire's rule: the number of values.</param>
        /// <param name="bound">The largest value that the mask's rule accepts, or the smallest lower half of a product that Lemire's does.</param>
        /// <param name="masked">Which rule.</param>
        /// <param name="accepted">Receives 1 for an accepted piece and 0 for another.</param>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static unsafe void Cut<T>(T* p, int count, uint low, uint by, uint bound, bool masked, byte* accepted) where T : unmanaged
        {
            int k = 0;
            if (Avx2.IsSupported)
            {
                Vector256<byte> one = Vector256.Create((byte)1), low1 = Vector256.Create((byte)low), by1 = Vector256.Create((byte)by), bound1 = Vector256.Create((byte)bound);
                Vector256<ushort> low2 = Vector256.Create((ushort)low), by2 = Vector256.Create((ushort)by), bound2 = Vector256.Create((ushort)bound), lower = Vector256.Create((ushort)0x00FF);
                for (; k <= count - 32; k += 32)
                {
                    Vector256<byte> yes;
                    if (sizeof(T) == 1)
                    {
                        Vector256<byte> v = Vector256.Load((byte*)p + k), value;
                        if (masked)
                        {
                            value = v & by1;
                            yes = Vector256.Equals(Vector256.Min(value, bound1), value);
                        }
                        else
                        {
                            // The products have 16 bits: those of the even bytes and of the odd ones. The upper byte is the value, the lower one decides.
                            Vector256<ushort> even = (v.AsUInt16() & lower) * by2, odd = Vector256.ShiftRightLogical(v.AsUInt16(), 8) * by2;
                            value = (Vector256.ShiftRightLogical(even, 8) | Vector256.AndNot(odd, lower)).AsByte();
                            Vector256<byte> rest = ((even & lower) | Vector256.ShiftLeft(odd, 8)).AsByte();
                            yes = Vector256.Equals(Vector256.Max(rest, bound1), rest);
                        }

                        (value + low1).Store((byte*)p + k);
                    }
                    else
                    {
                        ushort* q = (ushort*)p + k;
                        Vector256<ushort> a = Vector256.Load(q), b = Vector256.Load(q + 16), yesA, yesB;
                        if (masked)
                        {
                            (a, b) = (a & by2, b & by2);
                            (yesA, yesB) = (Vector256.Equals(Vector256.Min(a, bound2), a), Vector256.Equals(Vector256.Min(b, bound2), b));
                        }
                        else
                        {
                            Vector256<ushort> restA = a * by2, restB = b * by2;
                            (a, b) = (Avx2.MultiplyHigh(a, by2), Avx2.MultiplyHigh(b, by2));
                            (yesA, yesB) = (Vector256.Equals(Vector256.Max(restA, bound2), restA), Vector256.Equals(Vector256.Max(restB, bound2), restB));
                        }

                        (a + low2).Store(q);
                        (b + low2).Store(q + 16);
                        yes = Vector256.Narrow(yesA, yesB);
                    }

                    (yes & one).Store(accepted + k);
                }
            }

            for (; k < count; k++)
            {
                uint v = sizeof(T) == 1 ? ((byte*)p)[k] : ((ushort*)p)[k], product = v * by, value = masked ? v & by : product >> 8 * sizeof(T);
                bool yes = masked ? value <= bound : (sizeof(T) == 1 ? (byte)product : (ushort)product) >= bound;
                accepted[k] = yes ? (byte)1 : (byte)0;
                if (sizeof(T) == 1)
                    ((byte*)p)[k] = (byte)(value + low);
                else
                    ((ushort*)p)[k] = (ushort)(value + low);
            }
        }

        /// <summary>Fills bools with the bits of the stream's words, the lowest first: NumPy's <c>random_bounded_bool_fill</c> over both values.</summary>
        /// <param name="bg">The bit generator (the caller holds its lock).</param>
        /// <param name="to">The first bool.</param>
        /// <param name="count">How many.</param>
        [SkipLocalsInit] // the words are drawn before they are read
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static unsafe void FillBits(BitGenerator bg, byte* to, long count)
        {
            // Every byte of a word eight times, and of each the bit of its place. The shuffle works in halves of 16 bytes, and each half has the word.
            Vector256<byte> spread = Vector256.Create((byte)0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
            Vector256<byte> place = Vector256.Create(0x8040201008040201ul).AsByte(), one = Vector256.Create((byte)1);
            uint* words = stackalloc uint[PieceWords];
            for (long done = 0; done < count;)
            {
                int drawn = (int)Math.Min(PieceWords, (count - done + 31) / 32), w = 0;
                bg.FillUInt32(words, drawn);
                if (Avx2.IsSupported)
                    for (; w < drawn && count - done >= 32; w++, done += 32)
                        Vector256.Min(Avx2.Shuffle(Vector256.Create(words[w]).AsByte(), spread) & place, one).Store(to + done);
                for (; w < drawn; w++)
                    for (int bit = 0; bit < 32 && done < count; bit++, done++)
                        to[done] = (byte)(words[w] >> bit & 1);
            }
        }

        /// <summary>
        ///     Lemire's rule for eight 32-bit words, when it accepts them all, as it does nearly always for a range that is short beside 2^32.
        /// </summary>
        /// <param name="words">The words.</param>
        /// <param name="by">The factor: the number of values.</param>
        /// <param name="bound">The smallest lower half of a product that is accepted.</param>
        /// <param name="to">Receives the values, or something else when this returns false.</param>
        /// <returns>False when a word is refused: which ones are taken then is for a loop over single words.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static unsafe bool TryEightWords(uint* words, Vector256<uint> by, Vector256<uint> bound, uint* to)
        {
            // The 64-bit products of the even words and of the odd ones: the upper half is the value, the lower one decides.
            Vector256<uint> w = Vector256.Load(words);
            Vector256<ulong> even = Avx2.Multiply(w, by), odd = Avx2.Multiply(Vector256.ShiftRightLogical(w.AsUInt64(), 32).AsUInt32(), by);
            Avx2.Blend(Vector256.ShiftRightLogical(even, 32).AsUInt32(), odd.AsUInt32(), 0b10101010).Store(to);
            Vector256<uint> rest = Avx2.Blend(even.AsUInt32(), Vector256.ShiftLeft(odd, 32).AsUInt32(), 0b10101010);
            return Vector256.EqualsAll(Vector256.Max(rest, bound), rest);
        }

        /// <summary>Adds the low bound to values, wrapping.</summary>
        /// <typeparam name="T">uint or ulong.</typeparam>
        /// <param name="p">The values.</param>
        /// <param name="count">How many.</param>
        /// <param name="low">The bound.</param>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static unsafe void AddLow<T>(T* p, int count, T low) where T : unmanaged, System.Numerics.IBinaryInteger<T>
        {
            int k = 0;
            if (Vector256.IsHardwareAccelerated)
                for (Vector256<T> all = Vector256.Create(low); k <= count - Vector256<T>.Count; k += Vector256<T>.Count)
                    (Vector256.Load(p + k) + all).Store(p + k);
            for (; k < count; k++)
                p[k] = unchecked(p[k] + low);
        }

        /// <summary>Widens 32-bit values to 64 bits and adds the low bound, wrapping.</summary>
        /// <param name="from">The values.</param>
        /// <param name="to">Receives them.</param>
        /// <param name="count">How many.</param>
        /// <param name="low">The bound.</param>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static unsafe void WidenAndAddLow(uint* from, ulong* to, int count, ulong low)
        {
            int k = 0;
            if (Vector256.IsHardwareAccelerated)
                for (Vector256<ulong> all = Vector256.Create(low); k <= count - 8; k += 8)
                {
                    var (a, b) = Vector256.Widen(Vector256.Load(from + k));
                    (a + all).Store(to + k);
                    (b + all).Store(to + k + 4);
                }

            for (; k < count; k++)
                to[k] = unchecked(low + from[k]);
        }
    }
}
