using System;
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
