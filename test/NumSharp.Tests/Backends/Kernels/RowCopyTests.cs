using System;
using System.Linq;
using System.Runtime.InteropServices;
using NumSharp.Backends.Kernels;

namespace NumSharp.Tests.Backends.Kernels
{
    /// <summary>
    ///     Many short rows are copied into adjacent elements and back (<see cref="RowCopy"/>): the right bytes, none read outside the
    ///     range the rows span, none written but the ones that may be.
    /// </summary>
    /// <remarks>The copies read and write whole vectors where the rows are shorter, so on Windows every block lies directly against an
    ///     inaccessible page (<see cref="FencedMemory"/>), on either side in turn: a byte too far ends the test host. What is computed
    ///     over such rows is <see cref="Iterators.NDEvaluateShortRowTests"/>.</remarks>
    [TestClass]
    public unsafe class RowCopyTests
    {
        /// <summary>The bytes around a block that must keep their value.</summary>
        private const byte Untouched = 0x71;

        /// <summary>The elements of a row: every length around a half, a whole and two vectors of each width.</summary>
        private static readonly int[] Counts = { 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 33, 65 };

        /// <summary>The steps along a row, in elements: adjacent, from last to first, one value, three that no vector reads, and two
        ///     that leave room for the other rows between its elements, as in a transposed matrix.</summary>
        private static readonly int[] Steps = { 1, -1, 0, 2, -2, 5, 41, -41 };

        /// <summary>Memory for the two sides of a copy: fenced where the platform can, plain elsewhere.</summary>
        private sealed class Room : IDisposable
        {
            private const int Pages = 40;
            private readonly FencedMemory _fence;
            private readonly byte* _plain;

            /// <summary>Takes the memory.</summary>
            /// <exception cref="OutOfMemoryException">There is none.</exception>
            internal Room()
            {
                if (FencedMemory.IsSupported)
                    _fence = new FencedMemory(Pages);
                else
                    _plain = (byte*)NativeMemory.Alloc(Pages * FencedMemory.PageBytes);
            }

            /// <summary>A block at one of the memory's ends.</summary>
            /// <param name="bytes">Its length.</param>
            /// <param name="atEnd">Whether at the upper one.</param>
            /// <returns>Its first byte.</returns>
            /// <exception cref="ArgumentOutOfRangeException">It does not fit.</exception>
            internal byte* Place(long bytes, bool atEnd)
            {
                if (_fence is not null)
                    return _fence.Place(bytes, atEnd);
                ArgumentOutOfRangeException.ThrowIfGreaterThan(bytes, Pages * FencedMemory.PageBytes);
                return atEnd ? _plain + Pages * FencedMemory.PageBytes - bytes : _plain;
            }

            /// <summary>Gives the memory back.</summary>
            public void Dispose()
            {
                _fence?.Dispose();
                NativeMemory.Free(_plain);
            }
        }

        /// <summary>Calls a check for every kind of row at every distance between the rows.</summary>
        /// <param name="size">An element's bytes.</param>
        /// <param name="check">Receives the elements of a row, the step along it and from one row to the next in elements, the number
        ///     of rows, and the elements the rows span below and above the first one.</param>
        private static void EveryKind(int size, Action<int, int, int, int, long, long> check)
        {
            foreach (int count in Counts)
                foreach (int step in Steps)
                    foreach (int rows in new[] { 1, 2, 3, 7, 40 })
                        // Dense, with a gap, going down, overlapping, columns of a matrix, and one row over and over.
                        foreach (int outer in new[] { count, count + 3, -count, -count - 2, 1, -1, count / 2 + 1, 0 })
                        {
                            long row = (long)(count - 1) * step, all = (long)(rows - 1) * outer;
                            long below = -(System.Math.Min(0, row) + System.Math.Min(0, all)), above = System.Math.Max(0, row) + System.Math.Max(0, all);
                            check(count, step, outer, rows, below, above);
                        }
        }

        /// <summary>
        ///     Rows of any length, step and distance come out side by side. Nothing outside the range they span is read, and at most
        ///     <see cref="RowCopy.Slack"/> bytes behind the block are written.
        /// </summary>
        /// <param name="size">An element's bytes.</param>
        /// <exception cref="Exception">The assertion framework's failure exception for a wrong byte or one written before the
        ///     block.</exception>
        [TestMethod]
        [DataRow(1), DataRow(2), DataRow(4), DataRow(8), DataRow(16)]
        public void Gather_EveryKindOfRow(int size)
        {
            using var source = new Room();
            using var target = new Room();
            int seed = 0;
            EveryKind(size, (count, step, outer, rows, below, above) =>
            {
                long span = (below + above + 1) * size, bytes = (long)count * rows * size;
                foreach (bool atEnd in new[] { false, true })
                {
                    byte* from = source.Place(span, atEnd);
                    new System.Random(seed++).NextBytes(new Span<byte>(from, (int)span));
                    byte* first = from + below * size;

                    // The block ends where the bytes that may be overwritten end; 16 bytes before it must stay.
                    byte* to = target.Place(16 + bytes + RowCopy.Slack, true);
                    new Span<byte>(to, 16).Fill(Untouched);
                    to += 16;
                    RowCopy.Gather(to, first, size, count, (long)step * size, rows, (long)outer * size);

                    if (new ReadOnlySpan<byte>(to - 16, 16).IndexOfAnyExcept(Untouched) >= 0)
                        Assert.Fail($"{count} of {size} bytes, step {step}, {rows} rows {outer} apart: written before the block");
                    for (long r = 0; r < rows; r++)
                        for (long i = 0; i < count; i++)
                            if (!new ReadOnlySpan<byte>(to + (r * count + i) * size, size).SequenceEqual(new ReadOnlySpan<byte>(first + (r * outer + i * step) * size, size)))
                                Assert.Fail($"{count} of {size} bytes, step {step}, {rows} rows {outer} apart: element {i} of row {r}");
                }
            });
        }

        /// <summary>
        ///     A block goes out into rows of any length, step and distance, and no byte between or beside them is written: a masked or
        ///     sliced <c>out=</c> has somebody else's elements there.
        /// </summary>
        /// <param name="size">An element's bytes.</param>
        /// <exception cref="Exception">The assertion framework's failure exception for a wrong or a touched byte.</exception>
        /// <remarks>Where rows overlap the later one is there in the end, as when they are written one element after another.</remarks>
        [TestMethod]
        [DataRow(1), DataRow(2), DataRow(4), DataRow(8), DataRow(16)]
        public void Scatter_EveryKindOfRow(int size)
        {
            using var source = new Room();
            using var target = new Room();
            int seed = 0;
            EveryKind(size, (count, step, outer, rows, below, above) =>
            {
                if (step == 0)
                    return;   // several elements for one place: no output has that
                long span = (below + above + 1) * size, bytes = (long)count * rows * size;
                foreach (bool atEnd in new[] { false, true })
                {
                    byte* from = source.Place(bytes, atEnd);
                    new System.Random(seed++).NextBytes(new Span<byte>(from, (int)bytes));
                    byte* to = target.Place(span, atEnd);
                    new Span<byte>(to, (int)span).Fill(Untouched);
                    RowCopy.Scatter(to + below * size, from, size, count, (long)step * size, rows, (long)outer * size);

                    var expected = new byte[span];
                    Array.Fill(expected, Untouched);
                    for (long r = 0; r < rows; r++)
                        for (long i = 0; i < count; i++)
                            new ReadOnlySpan<byte>(from + (r * count + i) * size, size).CopyTo(expected.AsSpan((int)((below + r * outer + i * step) * size)));
                    if (!expected.AsSpan().SequenceEqual(new ReadOnlySpan<byte>(to, (int)span)))
                        Assert.Fail($"{count} of {size} bytes, step {step}, {rows} rows {outer} apart");
                }
            });
        }

        /// <summary>A row is repeated to the end of its block and no further, whatever its length.</summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a wrong byte.</exception>
        [TestMethod]
        public void Repeat_FillsTheBlockAndNoMore()
        {
            using var target = new Room();
            foreach (int row in new[] { 1, 2, 3, 12, 24, 31, 32, 33, 100, 1000, 4095, 4096, 5000 })
                foreach (int rows in new[] { 1, 2, 3, 5, 8, 25 })
                {
                    byte* block = target.Place((long)row * rows, true);
                    new System.Random(row).NextBytes(new Span<byte>(block, row));
                    RowCopy.Repeat(block, row, rows);
                    for (int r = 1; r < rows; r++)
                        if (!new ReadOnlySpan<byte>(block + (long)r * row, row).SequenceEqual(new ReadOnlySpan<byte>(block, row)))
                            Assert.Fail($"{rows} rows of {row} bytes: row {r}");
                }
        }

        /// <summary>
        ///     Arrays of two to five axes between two random layouts that both have the last axis adjacent: the other axes in any order, with
        ///     gaps, reversed, and in the source repeated. Every element lands in its place, the bytes between the rows keep their value, and
        ///     a copy that is not of this kind is left alone.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a wrong byte.</exception>
        [TestMethod]
        public void TryCopy_MovesShortRowsBetweenAnyTwoLayouts()
        {
            var random = new System.Random(17);
            int copied = 0, longer = 0;
            using Room from = new(), to = new();
            long* shape = stackalloc long[5], source = stackalloc long[5], target = stackalloc long[5], at = stackalloc long[5];
            for (int turn = 0; turn < 3000; turn++)
            {
                int size = 1 << random.Next(5), ndim = random.Next(2, 6), last = ndim - 1;
                shape[last] = random.Next(8) == 0 ? 512 / size + random.Next(3) : random.Next(1, System.Math.Max(2, 80 / size));
                for (int d = 0; d < last; d++)
                    shape[d] = random.Next(1, ndim > 3 ? 5 : 12);
                (long lowest, long span) sourceRange = Lay(source, repeats: true), targetRange = Lay(target, repeats: false);
                if (sourceRange.span * size > 150000 || targetRange.span * size > 150000)
                    continue;
                byte* a = from.Place(sourceRange.span * size, turn % 2 == 0), b = to.Place(targetRange.span * size, turn % 2 == 0);
                random.NextBytes(new Span<byte>(a, (int)(sourceRange.span * size)));
                new Span<byte>(b, (int)(targetRange.span * size)).Fill(Untouched);
                byte* first = a - sourceRange.lowest * size, place = b - targetRange.lowest * size;
                bool served = RowCopy.TryCopy(first, place, source, target, shape, ndim, size);
                served.Should().Be(shape[last] * size <= 512, "{0} elements of {1} bytes", shape[last], size);
                if (served)
                    copied++;
                else
                    longer++;

                // What a loop over every element writes; the rest of the block is untouched.
                var expected = new byte[targetRange.span * size];
                expected.AsSpan().Fill(Untouched);
                long elements = 1;
                for (int d = 0; d < ndim; d++)
                {
                    elements *= shape[d];
                    at[d] = 0;
                }

                for (long e = 0; e < elements && served; e++)
                {
                    long x = 0, y = -targetRange.lowest;
                    for (int d = 0; d < ndim; d++)
                    {
                        x += at[d] * source[d];
                        y += at[d] * target[d];
                    }

                    new ReadOnlySpan<byte>(first + x * size, size).CopyTo(expected.AsSpan((int)(y * size)));
                    for (int d = last; d >= 0 && ++at[d] == shape[d]; d--)
                        at[d] = 0;
                }

                if (!new ReadOnlySpan<byte>(b, expected.Length).SequenceEqual(expected))
                    Assert.Fail($"turn {turn}: {ndim} axes, {shape[last]} elements of {size} bytes");

                // Strides for the axes in a random order from the inside out, and the elements they span.
                (long, long) Lay(long* strides, bool repeats)
                {
                    long step = shape[last], lowest = 0, highest = shape[last] - 1;
                    strides[last] = 1;
                    var order = Enumerable.Range(0, last).OrderBy(_ => random.Next()).ToArray();
                    foreach (int d in order)
                    {
                        step += random.Next(3) == 0 ? random.Next(1, 4) : 0;
                        strides[d] = repeats && random.Next(6) == 0 ? 0 : random.Next(4) == 0 ? -step : step;
                        long reach = strides[d] * (shape[d] - 1);
                        lowest += System.Math.Min(reach, 0);
                        highest += System.Math.Max(reach, 0);
                        step *= shape[d];
                    }

                    return (lowest, highest - lowest + 1);
                }
            }

            copied.Should().BeGreaterThan(1500);
            longer.Should().BeGreaterThan(50);
        }

        /// <summary>A copy of one axis, or with a stepped last axis on either side, is not one of short rows.</summary>
        [TestMethod]
        public void TryCopy_LeavesOtherCopiesAlone()
        {
            byte* memory = stackalloc byte[256];
            new Span<byte>(memory, 256).Fill(Untouched);
            long* shape = stackalloc long[] { 3, 4 }, dense = stackalloc long[] { 4, 1 }, stepped = stackalloc long[] { 8, 2 };
            RowCopy.TryCopy(memory, memory + 128, dense + 1, dense + 1, shape + 1, 1, 4).Should().BeFalse("one axis");
            RowCopy.TryCopy(memory, memory + 128, stepped, dense, shape, 2, 1).Should().BeFalse("a stepped source");
            RowCopy.TryCopy(memory, memory + 128, dense, stepped, shape, 2, 1).Should().BeFalse("a stepped destination");
            new ReadOnlySpan<byte>(memory, 256).IndexOfAnyExcept(Untouched).Should().Be(-1);
        }

        /// <summary>An element of three bytes is refused: there is no such dtype, and a vector would mix its elements.</summary>
        /// <exception cref="Exception">The assertion framework's failure exception when it is copied.</exception>
        [TestMethod]
        public void AnotherSize_IsRefused()
        {
            byte* memory = stackalloc byte[256];
            var gather = () => RowCopy.Gather(memory, memory + 128, 3, 2, 6, 2, 12);
            gather.Should().Throw<NotSupportedException>().WithMessage("*1, 2, 4, 8 or 16 bytes*");
            var scatter = () => RowCopy.Scatter(memory, memory + 128, 3, 2, 6, 2, 12);
            scatter.Should().Throw<NotSupportedException>().WithMessage("*1, 2, 4, 8 or 16 bytes*");
        }
    }
}
