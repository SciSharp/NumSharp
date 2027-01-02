using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

// =============================================================================
// SelectedElements.cs — the elements a mask selects: counted, taken out, and put back
// =============================================================================
//
// where= writes the elements its mask selects and no other. NumPy looks for runs of selected elements and calls the loop once per run,
// which is what a mask of long runs wants and costs a scattered one a call per element or two. Over a block that lies in the first-level
// cache there are two other ways (NDIter.Execution.MaskedRuns.cs), made of the pieces here:
//
//     take the selected elements of every operand out, side by side, compute those, and put the results where they belong
//     compute every element and store the selected ones
//
// No element that is not selected is written, not even with the value it has: another thread may be writing it, through a mask of its
// own. AVX2 has a store that skips lanes for elements of 4 and 8 bytes; smaller and larger ones are stored one after another.
//
// `a[mask] = value` is the same task with one value for all (Fill), and `a[mask] = values` with one for each selected element (Assign).
//
// A mask is a run of bytes, one per element, any of them but 0 being true (a bool array over somebody's bytes may hold a 2).
// =============================================================================

namespace NumSharp.Backends.Kernels
{
    /// <summary>
    ///     What <c>where=</c> does with the elements of a block that its mask selects.
    /// </summary>
    /// <remarks>Loops over raw memory without a check of their own. They are optimized from the first call on: a masked call of a program
    ///     that has just started would otherwise spend its time in unoptimized loops.</remarks>
    internal static unsafe class SelectedElements
    {
        /// <summary>The bytes <see cref="Pack(byte*, byte*, int, byte*, long)"/> writes, and
        ///     <see cref="Unpack(byte*, byte*, int, byte*, long)"/> reads, behind the last packed element.</summary>
        internal const int Slack = 32;

        /// <summary>For every way 8 elements can be selected, the positions of the selected ones, first to last, a byte each. The other
        ///     bytes are 0.</summary>
        private static readonly ulong[] s_positions = Table(ranks: false);

        /// <summary>For every way 8 elements can be selected, how many selected ones stand before each of the 8, a byte each.</summary>
        private static readonly ulong[] s_ranks = Table(ranks: true);

        /// <summary>Makes one of the two tables.</summary>
        /// <param name="ranks">Whether <see cref="s_ranks"/>; <see cref="s_positions"/> otherwise.</param>
        /// <returns>256 entries of 8 bytes, the first element's lowest.</returns>
        private static ulong[] Table(bool ranks)
        {
            var table = new ulong[256];
            for (int bits = 0; bits < 256; bits++)
                for (int i = 0, before = 0; i < 8; i++)
                {
                    bool selected = (bits >> i & 1) != 0;
                    if (ranks)
                        table[bits] |= (ulong)(before & 7) << (8 * i);
                    else if (selected)
                        table[bits] |= (ulong)i << (8 * before);
                    before += selected ? 1 : 0;
                }

            return table;
        }

        // One bit per mask byte. The JIT folds the hardware checks for this process.
        // The AVX2 pack and scatter instructions below still operate on groups of eight.
        private static int MaskWidth => Vector512.IsHardwareAccelerated ? Vector512<byte>.Count
            : Vector256.IsHardwareAccelerated ? Vector256<byte>.Count
            : Vector128.IsHardwareAccelerated ? Vector128<byte>.Count : sizeof(ulong);

        private static ulong FullMask => ulong.MaxValue >> (64 - MaskWidth);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static ulong Bits(byte* mask, long count)
        {
            if (count >= MaskWidth)
            {
                if (Vector512.IsHardwareAccelerated)
                    return ~Vector512.Equals(Vector512.Load(mask), Vector512<byte>.Zero).ExtractMostSignificantBits();
                if (Vector256.IsHardwareAccelerated)
                    return ~Vector256.Equals(Vector256.Load(mask), Vector256<byte>.Zero).ExtractMostSignificantBits();
                if (Vector128.IsHardwareAccelerated)
                    return (ushort)~Vector128.Equals(Vector128.Load(mask), Vector128<byte>.Zero).ExtractMostSignificantBits();
                count = MaskWidth;
            }

            // No padding is required behind the last mask byte.
            ulong bits = 0;
            for (int i = 0; i < count; i++)
                bits |= (mask[i] != 0 ? 1UL : 0UL) << i;
            return bits;
        }

        /// <summary>Counts the selected elements.</summary>
        /// <param name="mask">The mask.</param>
        /// <param name="count">The number of elements.</param>
        /// <param name="runs">Receives how many runs of neighbours they form.</param>
        /// <param name="mixed">Receives how many mask groups, counted from the first, are neither all selected nor all left
        ///     out: those take the time of <see cref="Store(byte*, byte*, int, byte*, long)"/>.</param>
        /// <returns>The number of selected elements.</returns>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        internal static long Count(byte* mask, long count, out long runs, out long mixed)
        {
            long selected = 0, begun = 0, partly = 0;
            ulong last = 0;   // whether the element before was selected
            for (long i = 0; i < count; i += MaskWidth)
            {
                ulong bits = Bits(mask + i, count - i);
                selected += BitOperations.PopCount(bits);
                begun += BitOperations.PopCount(bits & ~(bits << 1 | last));
                last = bits >> (MaskWidth - 1);
                partly += bits != 0 && bits != FullMask ? 1 : 0;
            }

            runs = begun;
            mixed = partly;
            return selected;
        }

        // What the pieces take, in picoseconds: orders of magnitude, measured over blocks in the first-level cache with random masks of
        // 1 to 99 % and with runs (one 2023 desktop core, .NET 10).

        /// <summary>What <see cref="Pack(byte*, byte*, int, byte*, long)"/> takes.</summary>
        /// <param name="size">An element's bytes.</param>
        /// <param name="count">The number of elements.</param>
        /// <param name="selected">How many of them are selected.</param>
        /// <returns>Picoseconds.</returns>
        internal static long PackCost(int size, long count, long selected) => Avx2.IsSupported && size <= 8 ? count * (size == 8 ? 270 : 95) : OneByOne(count, selected);

        /// <summary>What <see cref="Unpack(byte*, byte*, int, byte*, long)"/> takes.</summary>
        /// <param name="size">An element's bytes.</param>
        /// <param name="count">The number of elements.</param>
        /// <param name="selected">How many of them are selected.</param>
        /// <returns>Picoseconds.</returns>
        internal static long UnpackCost(int size, long count, long selected) => HasMaskedStore(size) ? PackCost(size, count, selected) : OneByOne(count, selected);

        /// <summary>What <see cref="Store(byte*, byte*, int, byte*, long)"/> takes: groups that are all selected are copied, and those
        ///     that are not at all are passed over.</summary>
        /// <param name="size">An element's bytes.</param>
        /// <param name="count">The number of elements.</param>
        /// <param name="selected">How many of them are selected.</param>
        /// <param name="mixed">The mask groups that are partly selected.</param>
        /// <returns>Picoseconds.</returns>
        internal static long StoreCost(int size, long count, long selected, long mixed) => 30 * count + MaskWidth * mixed * (HasMaskedStore(size) ? 28 * size : 20 + 400 * selected / count);

        /// <summary>What it takes to find the selected elements and move them one after another.</summary>
        /// <param name="count">The number of elements.</param>
        /// <param name="selected">How many of them are selected.</param>
        /// <returns>Picoseconds.</returns>
        internal static long OneByOne(long count, long selected) => 30 * count + 450 * selected;

        /// <summary>Whether there is a store that skips lanes of a width.</summary>
        /// <param name="size">An element's bytes.</param>
        /// <returns>True for 4 and 8 where there is AVX2.</returns>
        private static bool HasMaskedStore(int size) => Avx2.IsSupported && size is 4 or 8;

        /// <summary>
        ///     Takes the selected elements out: they come to lie side by side, in their order.
        /// </summary>
        /// <param name="packed">Where they go. Up to <see cref="Slack"/> bytes behind the last one are written as well.</param>
        /// <param name="from">The elements, side by side.</param>
        /// <param name="size">An element's bytes: 1, 2, 4, 8 or 16.</param>
        /// <param name="mask">The mask.</param>
        /// <param name="count">The number of elements in <paramref name="from"/>.</param>
        internal static void Pack(byte* packed, byte* from, int size, byte* mask, long count)
        {
            switch (size)
            {
                case 1: Pack<byte>(packed, from, mask, count); return;
                case 2: Pack((ushort*)packed, (ushort*)from, mask, count); return;
                case 4: Pack((uint*)packed, (uint*)from, mask, count); return;
                case 8: Pack((ulong*)packed, (ulong*)from, mask, count); return;
                default: Pack((Vector128<ulong>*)packed, (Vector128<ulong>*)from, mask, count); return;
            }
        }

        /// <summary><see cref="Pack(byte*, byte*, int, byte*, long)"/> for one width.</summary>
        /// <typeparam name="T">Bits of the width.</typeparam>
        /// <param name="packed">Where they go.</param>
        /// <param name="from">The elements.</param>
        /// <param name="mask">The mask.</param>
        /// <param name="count">The number of elements.</param>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static void Pack<T>(T* packed, T* from, byte* mask, long count) where T : unmanaged
        {
            fixed (ulong* positions = s_positions)
                for (long i = 0; i < count; i += MaskWidth, from += MaskWidth)
                {
                    ulong bits = Bits(mask + i, count - i);
                    if (!Avx2.IsSupported || sizeof(T) > 8 || count - i < MaskWidth)
                    {
                        for (; bits != 0; bits &= bits - 1)
                            *packed++ = from[(uint)BitOperations.TrailingZeroCount(bits)];
                        continue;
                    }

                    if (bits == 0)
                        continue;
                    for (int g = 0; g < MaskWidth; g += 8, bits >>= 8)
                    {
                        uint some = (uint)bits & 0xFF;
                        PackEight((byte*)packed, (byte*)(from + g), sizeof(T), some, positions);
                        packed += (uint)BitOperations.PopCount(some);
                    }
                }
        }

        /// <summary><see cref="Pack{T}"/> for 8 elements, however many of them are selected.</summary>
        /// <param name="packed">Where they go; 8 elements are written.</param>
        /// <param name="from">The elements.</param>
        /// <param name="size">An element's bytes: 1, 2, 4 or 8.</param>
        /// <param name="bits">Which are selected.</param>
        /// <param name="positions"><see cref="s_positions"/>.</param>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void PackEight(byte* packed, byte* from, int size, uint bits, ulong* positions)
        {
            if (size == 1)
                *(ulong*)packed = Ssse3.Shuffle(Vector128.CreateScalarUnsafe(*(ulong*)from).AsByte(), Vector128.CreateScalarUnsafe(positions[bits]).AsByte())
                    .AsUInt64().ToScalar();
            else if (size == 2)
            {
                // The element at p is the bytes 2p and 2p + 1.
                var at = Sse41.ConvertToVector128Int16((byte*)(positions + bits)).AsUInt16();
                Ssse3.Shuffle(Vector128.Load(from), (at * 0x0202 + Vector128.Create((ushort)0x0100)).AsByte()).Store(packed);
            }
            else if (size == 4)
                Avx2.PermuteVar8x32(Vector256.Load((uint*)from), Avx2.ConvertToVector256Int32((byte*)(positions + bits)).AsUInt32()).Store((uint*)packed);
            else
            {
                Halves(positions, from, bits & 15).Store(packed);
                Halves(positions, from + 32, bits >> 4).Store(packed + 8 * BitOperations.PopCount(bits & 15));
            }
        }

        /// <summary>Four elements of 8 bytes in the order a table says, each moved as two halves: AVX2 has no other permutation by a
        ///     variable.</summary>
        /// <param name="table">One of the tables.</param>
        /// <param name="from">The elements.</param>
        /// <param name="bits">Which of the four are selected.</param>
        /// <returns>The elements in that order.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector256<byte> Halves(ulong* table, byte* from, uint bits)
        {
            // The element at p is the halves 2p and 2p + 1.
            var at = Avx2.ConvertToVector256Int64((byte*)(table + bits)).AsUInt64();
            var halves = at + at | (at + at + Vector256<ulong>.One) << 32;
            return Avx2.PermuteVar8x32(Vector256.Load((uint*)from), halves.AsUInt32()).AsByte();
        }

        /// <summary>
        ///     Puts values that lie side by side where the selected elements belong.
        /// </summary>
        /// <param name="to">The first element, selected or not. The others follow side by side.</param>
        /// <param name="packed">One value per selected element. Up to <see cref="Slack"/> bytes behind the last are read as well.</param>
        /// <param name="size">An element's bytes: 1, 2, 4, 8 or 16.</param>
        /// <param name="mask">The mask.</param>
        /// <param name="count">The number of elements in <paramref name="to"/>.</param>
        internal static void Unpack(byte* to, byte* packed, int size, byte* mask, long count)
        {
            switch (size)
            {
                case 1: Unpack<byte>(to, packed, mask, count); return;
                case 2: Unpack((ushort*)to, (ushort*)packed, mask, count); return;
                case 4: Unpack((uint*)to, (uint*)packed, mask, count); return;
                case 8: Unpack((ulong*)to, (ulong*)packed, mask, count); return;
                default: Unpack((Vector128<ulong>*)to, (Vector128<ulong>*)packed, mask, count); return;
            }
        }

        /// <summary><see cref="Unpack(byte*, byte*, int, byte*, long)"/> for one width.</summary>
        /// <typeparam name="T">Bits of the width.</typeparam>
        /// <param name="to">The first element.</param>
        /// <param name="packed">The values.</param>
        /// <param name="mask">The mask.</param>
        /// <param name="count">The number of elements.</param>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static void Unpack<T>(T* to, T* packed, byte* mask, long count) where T : unmanaged
        {
            fixed (ulong* ranks = s_ranks)
                for (long i = 0; i < count; i += MaskWidth, to += MaskWidth)
                {
                    ulong bits = Bits(mask + i, count - i);
                    if (!Avx2.IsSupported || sizeof(T) is not (4 or 8) || count - i < MaskWidth)
                    {
                        for (; bits != 0; bits &= bits - 1)
                            to[(uint)BitOperations.TrailingZeroCount(bits)] = *packed++;
                        continue;
                    }

                    if (bits == 0)
                        continue;
                    for (int g = 0; g < MaskWidth; g += 8, bits >>= 8)
                    {
                        uint some = (uint)bits & 0xFF;
                        if (sizeof(T) == 4)
                            Avx2.MaskStore((uint*)(to + g), Lanes4(some),
                                Avx2.PermuteVar8x32(Vector256.Load((uint*)packed), Avx2.ConvertToVector256Int32((byte*)(ranks + some)).AsUInt32()));
                        else
                        {
                            Avx2.MaskStore((ulong*)(to + g), Lanes8(some & 15), Halves(ranks, (byte*)packed, some & 15).AsUInt64());
                            Avx2.MaskStore((ulong*)(to + g + 4), Lanes8(some >> 4),
                                Halves(ranks, (byte*)(packed + (uint)BitOperations.PopCount(some & 15)), some >> 4).AsUInt64());
                        }

                        packed += (uint)BitOperations.PopCount(some);
                    }
                }
        }

        /// <summary>
        ///     Stores the selected ones of a block of values.
        /// </summary>
        /// <param name="to">The first element, selected or not. The others follow side by side.</param>
        /// <param name="from">A value for every element.</param>
        /// <param name="size">An element's bytes: 1, 2, 4, 8 or 16.</param>
        /// <param name="mask">The mask.</param>
        /// <param name="count">The number of elements.</param>
        internal static void Store(byte* to, byte* from, int size, byte* mask, long count)
        {
            switch (size)
            {
                case 1: Store<byte>(to, from, mask, count); return;
                case 2: Store((ushort*)to, (ushort*)from, mask, count); return;
                case 4: Store((uint*)to, (uint*)from, mask, count); return;
                case 8: Store((ulong*)to, (ulong*)from, mask, count); return;
                default: Store((Vector128<ulong>*)to, (Vector128<ulong>*)from, mask, count); return;
            }
        }

        /// <summary><see cref="Store(byte*, byte*, int, byte*, long)"/> for one width.</summary>
        /// <typeparam name="T">Bits of the width.</typeparam>
        /// <param name="to">The first element.</param>
        /// <param name="from">The values.</param>
        /// <param name="mask">The mask.</param>
        /// <param name="count">The number of elements.</param>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static void Store<T>(T* to, T* from, byte* mask, long count) where T : unmanaged
        {
            for (long i = 0; i < count; i += MaskWidth, to += MaskWidth, from += MaskWidth)
            {
                ulong bits = Bits(mask + i, count - i);
                if (bits == FullMask)
                    new ReadOnlySpan<T>(from, MaskWidth).CopyTo(new Span<T>(to, MaskWidth));
                else if (!Avx2.IsSupported || sizeof(T) is not (4 or 8) || count - i < MaskWidth)
                    for (; bits != 0; bits &= bits - 1)
                    {
                        uint at = (uint)BitOperations.TrailingZeroCount(bits);
                        to[at] = from[at];
                    }
                else if (bits != 0 && sizeof(T) == 4)
                    for (int g = 0; g < MaskWidth; g += 8, bits >>= 8)
                        Avx2.MaskStore((uint*)(to + g), Lanes4((uint)bits & 0xFF), Vector256.Load((uint*)(from + g)));
                else if (bits != 0)
                    for (int g = 0; g < MaskWidth; g += 4, bits >>= 4)
                        Avx2.MaskStore((ulong*)(to + g), Lanes8((uint)bits & 15), Vector256.Load((ulong*)(from + g)));
            }
        }

        /// <summary>
        ///     Stores the selected ones of a row whose elements do not lie side by side.
        /// </summary>
        /// <param name="to">The first element, selected or not.</param>
        /// <param name="step">The bytes from one to the next.</param>
        /// <param name="from">The values, side by side.</param>
        /// <param name="size">An element's bytes: 1, 2, 4, 8 or 16.</param>
        /// <param name="mask">The mask.</param>
        /// <param name="count">The number of elements in the row.</param>
        /// <param name="packed">Whether <paramref name="from"/> has a value per selected element; one for each otherwise.</param>
        /// <returns>The values that belong to the row: the next row's are behind them.</returns>
        internal static long StoreApart(byte* to, long step, byte* from, int size, byte* mask, long count, bool packed)
            => size switch
            {
                1 => StoreApart(to, step, from, mask, count, packed),
                2 => StoreApart(to, step, (ushort*)from, mask, count, packed),
                4 => StoreApart(to, step, (uint*)from, mask, count, packed),
                8 => StoreApart(to, step, (ulong*)from, mask, count, packed),
                _ => StoreApart(to, step, (Vector128<ulong>*)from, mask, count, packed),
            };

        /// <summary><see cref="StoreApart(byte*, long, byte*, int, byte*, long, bool)"/> for one width.</summary>
        /// <typeparam name="T">Bits of the width.</typeparam>
        /// <param name="to">The first element.</param>
        /// <param name="step">The bytes from one to the next.</param>
        /// <param name="from">The values.</param>
        /// <param name="mask">The mask.</param>
        /// <param name="count">The number of elements.</param>
        /// <param name="packed">Whether there is a value per selected element.</param>
        /// <returns>The values that belong to the row.</returns>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static long StoreApart<T>(byte* to, long step, T* from, byte* mask, long count, bool packed) where T : unmanaged
        {
            long selected = 0;
            for (long i = 0; i < count; i += MaskWidth, to += MaskWidth * step, from += packed ? 0 : MaskWidth)
                for (ulong bits = Bits(mask + i, count - i); bits != 0; bits &= bits - 1, selected++)
                {
                    uint at = (uint)BitOperations.TrailingZeroCount(bits);
                    *(T*)(to + at * step) = from[packed ? selected : at];
                }

            return packed ? selected : count;
        }

        /// <summary>
        ///     Writes one value into the selected elements of a row.
        /// </summary>
        /// <param name="to">The first element, selected or not.</param>
        /// <param name="step">The bytes from one to the next.</param>
        /// <param name="value">The value.</param>
        /// <param name="size">An element's bytes: 1, 2, 4, 8 or 16.</param>
        /// <param name="mask">The mask.</param>
        /// <param name="count">The number of elements in the row.</param>
        internal static void Fill(byte* to, long step, byte* value, int size, byte* mask, long count)
        {
            switch (size)
            {
                case 1: Fill(to, step, *value, mask, count); return;
                case 2: Fill(to, step, *(ushort*)value, mask, count); return;
                case 4: Fill(to, step, *(uint*)value, mask, count); return;
                case 8: Fill(to, step, *(ulong*)value, mask, count); return;
                default: Fill(to, step, Unsafe.ReadUnaligned<UInt128>(value), mask, count); return;
            }
        }

        /// <summary><see cref="Fill(byte*, long, byte*, int, byte*, long)"/> for one width.</summary>
        /// <typeparam name="T">Bits of the width.</typeparam>
        /// <param name="to">The first element.</param>
        /// <param name="step">The bytes from one to the next.</param>
        /// <param name="value">The value.</param>
        /// <param name="mask">The mask.</param>
        /// <param name="count">The number of elements.</param>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static void Fill<T>(byte* to, long step, T value, byte* mask, long count) where T : unmanaged
        {
            // Broadcast once per row. A 16-byte element already fills a 128-bit lane group.
            var narrow = sizeof(T) == 16 ? Unsafe.BitCast<T, Vector128<byte>>(value) : Vector128.Create(value).AsByte();
            var wide = Vector256.Create(narrow, narrow);
            bool adjacent = step == sizeof(T);
            for (long i = 0; i < count; i += MaskWidth, to += MaskWidth * step)
            {
                ulong bits = Bits(mask + i, count - i);
                if (bits == 0)
                    continue;
                if (adjacent && bits == FullMask && Vector128.IsHardwareAccelerated)
                {
                    // MaskWidth elements occupy sizeof(T) registers.
                    for (int v = 0; v < sizeof(T); v++)
                    {
                        byte* dst = to + v * MaskWidth;
                        if (Vector512.IsHardwareAccelerated)
                            Vector512.Create(wide, wide).Store(dst);
                        else if (Vector256.IsHardwareAccelerated)
                            wide.Store(dst);
                        else
                            narrow.Store(dst);
                    }
                }
                else if (!adjacent || !HasMaskedStore(sizeof(T)) || count - i < MaskWidth)
                    for (; bits != 0; bits &= bits - 1)
                        *(T*)(to + (uint)BitOperations.TrailingZeroCount(bits) * step) = value;
                else if (sizeof(T) == 4)
                    for (int g = 0; g < MaskWidth; g += 8, bits >>= 8)
                        Avx2.MaskStore((uint*)to + g, Lanes4((uint)bits & 0xFF), wide.AsUInt32());
                else
                    for (int g = 0; g < MaskWidth; g += 4, bits >>= 4)
                        Avx2.MaskStore((ulong*)to + g, Lanes8((uint)bits & 15), wide.AsUInt64());
            }
        }

        /// <summary>
        ///     Writes values that lie side by side, one per selected element, into the selected elements of a row. Reads none behind the
        ///     last value, as <see cref="Unpack(byte*, byte*, int, byte*, long)"/> does.
        /// </summary>
        /// <param name="to">The first element, selected or not.</param>
        /// <param name="step">The bytes from one to the next.</param>
        /// <param name="values">The values: this row's first, and behind them what later rows take.</param>
        /// <param name="left">How many values there are from <paramref name="values"/> on, at least as many as the row selects.</param>
        /// <param name="size">An element's bytes: 1, 2, 4, 8 or 16.</param>
        /// <param name="mask">The mask.</param>
        /// <param name="count">The number of elements in the row.</param>
        /// <returns>The number of values that the row took.</returns>
        internal static long Assign(byte* to, long step, byte* values, long left, int size, byte* mask, long count)
        {
            if (step != size || !HasMaskedStore(size))
                return StoreApart(to, step, values, size, mask, count, packed: true);
            // Block by block, so that only the block with the last values is written one by one. Each block holds a whole number of mask groups.
            const long block = 1024;
            long taken = 0;
            for (long i = 0; i < count; i += block)
            {
                long some = Math.Min(block, count - i), selected = Count(mask + i, some, out _, out _);
                byte* from = values + taken * size;
                if ((left - taken - selected) * size >= Slack)
                    Unpack(to + i * size, from, size, mask + i, some);
                else
                    StoreApart(to + i * size, step, from, size, mask + i, some, packed: true);
                taken += selected;
            }

            return taken;
        }

        /// <summary>The mask of a vector of eight elements of 4 bytes.</summary>
        /// <param name="bits">Which are selected.</param>
        /// <returns>All bits of the lanes of the selected ones.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector256<uint> Lanes4(uint bits)
        {
            var each = Vector256.Create(1u, 2, 4, 8, 16, 32, 64, 128);
            return Vector256.Equals(Vector256.Create(bits) & each, each);
        }

        /// <summary>The mask of a vector of four elements of 8 bytes.</summary>
        /// <param name="bits">Which are selected.</param>
        /// <returns>All bits of the lanes of the selected ones.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector256<ulong> Lanes8(uint bits)
        {
            var each = Vector256.Create(1ul, 2, 4, 8);
            return Vector256.Equals(Vector256.Create((ulong)bits) & each, each);
        }
    }
}
