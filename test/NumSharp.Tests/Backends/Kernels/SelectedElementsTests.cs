using System;
using System.Collections.Generic;
using System.Linq;
using AwesomeAssertions.Execution;
using NumSharp.Backends.Kernels;

namespace NumSharp.Tests.Backends.Kernels
{
    /// <summary>
    ///     What <c>where=</c> does with the elements a mask selects (<see cref="SelectedElements"/>): counted, taken out, put back and
    ///     stored, for every width of an element, over blocks that end where mapped memory ends.
    /// </summary>
    /// <remarks>
    ///     The reference is a loop with one test per element. A vector path that reads or writes past its operand ends the test host
    ///     (<see cref="FencedMemory"/>), and so does a write to an element that is not selected in
    ///     <see cref="AnElementThatIsNotSelected_IsNotWritten"/>. The paths without AVX2 are the same tests under
    ///     <c>DOTNET_EnableAVX2=0</c> and <c>DOTNET_EnableHWIntrinsic=0</c>. What the masked evaluation makes of the pieces is
    ///     <see cref="Iterators.NDEvaluateMaskTests"/>.
    /// </remarks>
    [TestClass]
    public unsafe class SelectedElementsTests
    {
        /// <summary>The widths of an element.</summary>
        private static readonly int[] Sizes = { 1, 2, 4, 8, 16 };

        /// <summary>The lengths cover multiple groups and both sides of each vector boundary.</summary>
        private static readonly int[] Lengths = Enumerable.Range(0, 130).Append(500).ToArray();

        /// <summary>Check the platform before any test constructs its first fenced region.</summary>
        /// <exception cref="AssertInconclusiveException">The host cannot reserve the Windows guard pages.</exception>
        [TestInitialize]
        public void RequireFencedMemory()
        {
            if (!FencedMemory.IsSupported)
                Assert.Inconclusive("needs Windows' VirtualAlloc");
        }

        /// <summary>Masks of a length: none, all, sparse, dense and scattered ones, and runs.</summary>
        /// <param name="count">The number of elements.</param>
        /// <param name="seed">Of the random ones.</param>
        /// <returns>Each mask's name and bytes. A selected element's byte is any but 0, as a bool over somebody's bytes can be.</returns>
        private static IEnumerable<(string Name, byte[] Mask)> Masks(int count, int seed)
        {
            var draw = new System.Random(seed);
            byte[] Mask(Func<int, bool> selected) => Enumerable.Range(0, count).Select(i => selected(i) ? (byte)(i % 3 == 0 ? 1 : draw.Next(1, 256)) : (byte)0).ToArray();
            yield return ("none", Mask(_ => false));
            yield return ("all", Mask(_ => true));
            yield return ("every second", Mask(i => i % 2 == 1));
            yield return ("runs", Mask(i => i / 11 % 2 == 0));
            foreach (double part in new[] { 0.03, 0.3, 0.5, 0.8, 0.97 })
                yield return ($"{part} of them", Mask(_ => draw.NextDouble() < part));
        }

        /// <summary>Bytes no two neighbours of which are equal.</summary>
        /// <param name="bytes">How many.</param>
        /// <param name="seed">Which.</param>
        /// <returns>The bytes.</returns>
        private static byte[] Noise(int bytes, int seed)
        {
            var noise = new byte[bytes];
            new System.Random(seed).NextBytes(noise);
            for (int i = 1; i < bytes; i++)
                if (noise[i] == noise[i - 1])
                    noise[i]++;
            return noise;
        }

        /// <summary>Copies bytes against the end or the beginning of a region.</summary>
        /// <param name="fence">The region.</param>
        /// <param name="bytes">The bytes.</param>
        /// <param name="atEnd">Whether the last of them is the region's last; the first one its first otherwise.</param>
        /// <returns>Where they are.</returns>
        private static byte* Put(FencedMemory fence, byte[] bytes, bool atEnd)
        {
            byte* at = fence.Place(bytes.Length, atEnd);
            bytes.CopyTo(new Span<byte>(at, bytes.Length));
            return at;
        }

        /// <summary>Runs a check over every width, length, mask and end of the region.</summary>
        /// <param name="check">Gets a width, a length, a mask, whether the operands end at the fence, and a text that names all
        ///     that.</param>
        /// <exception cref="Exception">Whatever <paramref name="check"/> throws.</exception>
        private static void Everywhere(Action<int, int, byte[], bool, string> check)
        {
            foreach (int size in Sizes)
                foreach (int count in Lengths)
                    foreach (var (name, mask) in Masks(count, count + size))
                        foreach (bool atEnd in new[] { true, false })
                            check(size, count, mask, atEnd, $"{count} elements of {size} bytes, {name}, {(atEnd ? "at the end" : "at the beginning")} of their memory");
        }

        /// <summary>The selected elements, their runs and the groups that are partly selected are counted, whatever a true byte is, and no
        ///     byte behind the mask is read.</summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a wrong number.</exception>
        [TestMethod]
        public void Count_IsTheSelectedElementsAndTheirRuns()
        {
            using var fence = new FencedMemory(1);
            Everywhere((size, count, mask, atEnd, what) =>
            {
                long selected = SelectedElements.Count(Put(fence, mask, atEnd), count, out long runs, out long mixed);
                long expected = mask.LongCount(m => m != 0), begun = mask.Where((m, i) => m != 0 && (i == 0 || mask[i - 1] == 0)).LongCount();
                // The last group is stored element by element when it is short, so it counts as partly selected.
                int width = DirectILKernelGenerator.VectorBytes is 0 ? sizeof(ulong) : DirectILKernelGenerator.VectorBytes;
                long partly = mask.Chunk(width).LongCount(group => group.Any(m => m != 0) && (group.Length < width || group.Any(m => m == 0)));
                if ((selected, runs, mixed) != (expected, begun, partly))
                    Assert.Fail($"{what}: {selected} in {runs} runs, {mixed} groups mixed, not {expected} in {begun}, {partly} mixed");
            });
        }

        /// <summary>
        ///     The selected elements come to lie side by side, in their order. Nothing behind the elements is read, and no more than
        ///     <see cref="SelectedElements.Slack"/> bytes behind the last packed one are written.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a wrong element.</exception>
        [TestMethod]
        public void Pack_TakesTheSelectedOnesOut()
        {
            using FencedMemory elements = new(3), masks = new(1), packed = new(3);
            Everywhere((size, count, mask, atEnd, what) =>
            {
                byte[] from = Noise(count * size, count);
                byte[] expected = Enumerable.Range(0, count).Where(i => mask[i] != 0).SelectMany(i => from.Skip(i * size).Take(size)).ToArray();
                byte* to = packed.Place(expected.Length + SelectedElements.Slack, atEnd: true);
                SelectedElements.Pack(to, Put(elements, from, atEnd), size, Put(masks, mask, atEnd), count);
                if (!new Span<byte>(to, expected.Length).SequenceEqual(expected))
                    Assert.Fail(what);
            });
        }

        /// <summary>
        ///     Values that lie side by side go where the selected elements belong, and the others stay. No more than
        ///     <see cref="SelectedElements.Slack"/> bytes behind the last value are read, and nothing outside the elements is written.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a wrong element.</exception>
        [TestMethod]
        public void Unpack_PutsEachWhereItBelongs()
        {
            using FencedMemory elements = new(3), masks = new(1), packed = new(3);
            Everywhere((size, count, mask, atEnd, what) =>
            {
                int selected = mask.Count(m => m != 0);
                byte[] values = Noise(selected * size + SelectedElements.Slack, count), before = Noise(count * size, count + 1);
                byte* to = Put(elements, before, atEnd);
                SelectedElements.Unpack(to, Put(packed, values, atEnd: true), size, Put(masks, mask, atEnd), count);
                Compare(to, size, before, mask, i => i, values, what, packedValues: true);
            });
        }

        /// <summary>The selected ones of a block of values are stored, and the other elements stay.</summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a wrong element.</exception>
        [TestMethod]
        public void Store_WritesTheSelectedOnes()
        {
            using FencedMemory elements = new(3), masks = new(1), block = new(3);
            Everywhere((size, count, mask, atEnd, what) =>
            {
                byte[] values = Noise(count * size, count), before = Noise(count * size, count + 1);
                byte* to = Put(elements, before, atEnd);
                SelectedElements.Store(to, Put(block, values, atEnd), size, Put(masks, mask, atEnd), count);
                Compare(to, size, before, mask, i => i, values, what, packedValues: false);
            });
        }

        /// <summary>
        ///     Elements that do not lie side by side are stored one after another: with gaps, backwards, across their own alignment,
        ///     from a value for each or from the selected ones' values alone. What lies between them stays.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a wrong element, or for a wrong number of
        ///     values the row is said to have used.</exception>
        [TestMethod]
        public void StoreApart_WritesTheSelectedOnesOfARow()
        {
            using FencedMemory elements = new(16), masks = new(1), block = new(3);
            Everywhere((size, count, mask, atEnd, what) =>
            {
                if (count is 0 or > 70)
                    return;
                foreach (int step in new[] { size, 2 * size, 3 * size + 1, -size, -2 * size })
                    foreach (bool packed in new[] { false, true })
                    {
                        int selected = mask.Count(m => m != 0), span = System.Math.Abs(step) * (count - 1) + size;
                        byte[] values = Noise((packed ? selected : count) * size, count), before = Noise(span, count + 1);
                        byte* lowest = Put(elements, before, atEnd), first = step < 0 ? lowest + span - size : lowest;
                        long used = SelectedElements.StoreApart(first, step, Put(block, values, atEnd), size, Put(masks, mask, atEnd), count, packed);
                        if (used != (packed ? selected : count))
                            Assert.Fail($"{what}, {step} apart: {used} values used");
                        Compare(lowest, size, before, mask, i => (int)(first - lowest) / size == 0 || step > 0 ? i * step : span - size + i * step, values,
                            $"{what}, {step} apart{(packed ? ", packed" : "")}", packed, inBytes: true);
                    }
            });
        }

        /// <summary>Compares memory with what it should hold: the values of the selected elements, everything else as it was.</summary>
        /// <param name="actual">The memory.</param>
        /// <param name="size">An element's bytes.</param>
        /// <param name="before">What the memory held.</param>
        /// <param name="mask">The mask.</param>
        /// <param name="place">An element's place: its number, or with <paramref name="inBytes"/> its byte.</param>
        /// <param name="values">The values.</param>
        /// <param name="what">What is compared.</param>
        /// <param name="packedValues">Whether there is a value per selected element; one for each otherwise.</param>
        /// <param name="inBytes">What <paramref name="place"/> returns.</param>
        /// <exception cref="Exception">The assertion framework's failure exception for a byte that differs.</exception>
        private static void Compare(byte* actual, int size, byte[] before, byte[] mask, Func<int, int> place, byte[] values, string what, bool packedValues,
            bool inBytes = false)
        {
            var expected = (byte[])before.Clone();
            for (int i = 0, used = 0; i < mask.Length; i++)
                if (mask[i] != 0)
                    Array.Copy(values, (packedValues ? used++ : i) * size, expected, inBytes ? place(i) : place(i) * size, size);
            if (!new Span<byte>(actual, before.Length).SequenceEqual(expected))
                Assert.Fail(what);
        }

        /// <summary>
        ///     An element that is not selected is not written, not even with the value it has: the elements beside the selected ones
        ///     are on a page that cannot be written.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a wrong element.</exception>
        /// <remarks>
        ///     Two threads that fill one array through masks that exclude each other depend on it: a blend that writes the old value
        ///     back puts it over what the other thread has written meanwhile. A violation ends the test host.
        ///     <para>The boundary between the pages comes to lie before every element of a vector in turn.</para>
        /// </remarks>
        [TestMethod]
        public void AnElementThatIsNotSelected_IsNotWritten()
        {
            var draw = new System.Random(5);
            foreach (int size in Sizes)
                foreach (bool firstPageOnly in new[] { true, false })
                {
                    using var memory = new FencedMemory(2);
                    const int count = 160;
                    byte[] before = Noise((int)memory.Bytes, size), values = Noise(count * size + SelectedElements.Slack, size + 1);
                    before.CopyTo(new Span<byte>(memory.Start, before.Length));
                    memory.MakeReadOnly(firstPageOnly ? 1 : 0, 1);
                    byte* boundary = memory.Start + FencedMemory.PageBytes;
                    fixed (byte* from = values)
                        for (int onFirstPage = 0; onFirstPage <= count; onFirstPage++)
                        {
                            byte[] mask = Enumerable.Range(0, count).Select(i => i < onFirstPage == firstPageOnly && draw.Next(3) > 0 ? (byte)1 : (byte)0).ToArray();
                            byte* to = boundary - onFirstPage * size;
                            string what = $"{size} bytes, {onFirstPage} of {count} elements on the first page";
                            fixed (byte* m = mask)
                            {
                                before.CopyTo(memory, firstPageOnly);
                                SelectedElements.Store(to, from, size, m, count);
                                Compare(memory.Start, size, before, mask, i => (int)(to - memory.Start) + i * size, values, "stored: " + what, packedValues: false, inBytes: true);
                                before.CopyTo(memory, firstPageOnly);
                                SelectedElements.Unpack(to, from, size, m, count);
                                Compare(memory.Start, size, before, mask, i => (int)(to - memory.Start) + i * size, values, "unpacked: " + what, packedValues: true, inBytes: true);
                                before.CopyTo(memory, firstPageOnly);
                                SelectedElements.StoreApart(to, size, from, size, m, count, packed: false);
                                Compare(memory.Start, size, before, mask, i => (int)(to - memory.Start) + i * size, values, "one by one: " + what, packedValues: false, inBytes: true);
                            }
                        }
                }
        }
    }

    /// <summary>Puts a region with a read-only page back into the state it had.</summary>
    internal static unsafe class SelectedElementsTestMemory
    {
        /// <summary>Copies what the writable page of a region of two held.</summary>
        /// <param name="before">What the region held.</param>
        /// <param name="memory">The region.</param>
        /// <param name="first">Whether its first page is the writable one.</param>
        internal static void CopyTo(this byte[] before, FencedMemory memory, bool first)
        {
            int at = first ? 0 : FencedMemory.PageBytes;
            before.AsSpan(at, FencedMemory.PageBytes).CopyTo(new Span<byte>(memory.Start + at, FencedMemory.PageBytes));
        }
    }
}
