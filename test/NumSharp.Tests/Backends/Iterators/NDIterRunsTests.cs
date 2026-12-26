using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.InteropServices;
using NumSharp.Backends.Iteration;

namespace NumSharp.Tests.Backends.Iterators
{
    /// <summary>
    ///     An operand hands out any run of its elements side by side, in the order of the iteration, however it lies in memory
    ///     (<see cref="RunOperand"/>, <c>NDIter.Execution.Runs.cs</c>).
    /// </summary>
    /// <remarks>What np.evaluate computes from such runs is <see cref="NDEvaluateShortRowTests"/>, the copies of the rows
    ///     <see cref="Kernels.RowCopyTests"/>.</remarks>
    [TestClass]
    public unsafe class NDIterRunsTests
    {
        /// <summary>An operand of random axes over memory of its own.</summary>
        /// <param name="Extents">The iteration's extents, outermost first.</param>
        /// <param name="Steps">The operand's step along each, in elements.</param>
        /// <param name="First">Where in the memory the first element lies.</param>
        /// <param name="Span">The elements of the memory.</param>
        private readonly record struct Axes(long[] Extents, long[] Steps, long First, long Span)
        {
            /// <summary>The elements of the iteration.</summary>
            internal long Total => Extents.Aggregate(1L, (a, b) => a * b);

            /// <summary>Where the elements lie, in the order of the iteration.</summary>
            /// <returns>Their places in the memory.</returns>
            internal long[] Places()
            {
                var places = new long[Total];
                var at = new long[Extents.Length];
                for (long i = 0; i < places.Length; i++)
                {
                    places[i] = First;
                    for (int d = 0; d < at.Length; d++)
                        places[i] += at[d] * Steps[d];
                    for (int d = at.Length - 1; d >= 0 && ++at[d] == Extents[d]; d--)
                        at[d] = 0;
                }

                return places;
            }

            /// <inheritdoc/>
            public override string ToString() => $"({string.Join(",", Extents)}) by ({string.Join(",", Steps)})";
        }

        /// <summary>
        ///     Draws an operand: a block in a random order of its axes, each of them as it is, repeated, with gaps, cut from a longer
        ///     one, or from last to first. One in five has few rows, long ones, and is transposed.
        /// </summary>
        /// <param name="rng">Where it comes from.</param>
        /// <param name="repeats">Whether axes may be repeated.</param>
        /// <returns>The operand.</returns>
        private static Axes Draw(System.Random rng, bool repeats)
        {
            bool columns = rng.Next(5) == 0;
            var extents = columns ? new long[] { rng.Next(2, 40), rng.Next(1, 4), rng.Next(60, 400) } : new long[rng.Next(1, 6)];
            long total = 1;
            for (int d = 0; d < extents.Length && !columns; d++)
            {
                long most = System.Math.Max(1, 3000 / total);
                extents[d] = System.Math.Min(most, new long[] { 1, 2, 3, 4, 5, 7, 16, 40, 300 }[rng.Next(9)]);
                total *= extents[d];
            }

            var order = Enumerable.Range(0, extents.Length).ToArray();
            if (columns)
                Array.Reverse(order);
            else if (rng.Next(3) == 0)
                rng.Shuffle(order);
            var steps = new long[extents.Length];
            long step = 1, first = 0;
            bool plain = rng.Next(3) == 0;
            foreach (int d in Enumerable.Reverse(order))
            {
                switch (plain ? 9 : rng.Next(repeats ? 0 : 2, 10))
                {
                    case 0 or 1: continue;                                                               // repeated: step 0
                    case 2: steps[d] = 2 * step; break;
                    case 3: steps[d] = -step; break;
                    case 4: steps[d] = -3 * step; break;
                    case 5: steps[d] = step; step *= extents[d] + 2; continue;                              // cut from a longer one
                    default: steps[d] = step; break;
                }

                step = System.Math.Abs(steps[d]) * extents[d];
                first += steps[d] < 0 ? -steps[d] * (extents[d] - 1) : 0;
            }

            // Reversed axes start at their upper end; the memory reaches to the furthest element.
            long last = first + steps.Select((s, d) => System.Math.Max(0, s) * (extents[d] - 1)).Sum();
            return new Axes(extents, steps, first, last + 1);
        }

        /// <summary>Makes the operand of a draw over real memory and hands it to a check, prepared for runs of a length.</summary>
        /// <param name="axes">The draw.</param>
        /// <param name="size">An element's bytes.</param>
        /// <param name="longest">The longest run. The memory for it ends at a fence as well.</param>
        /// <param name="written">Whether the operand is written.</param>
        /// <param name="check">Receives the operand and the first byte of its memory, which holds random bytes.</param>
        private static void With(Axes axes, int size, long longest, bool written, Check check)
        {
            int nd = axes.Extents.Length;
            // Fenced memory shows a read past either end on Windows; the operand ends at the upper fence.
            using var fence = FencedMemory.IsSupported ? new FencedMemory((int)(axes.Span * size / FencedMemory.PageBytes) + 1) : null;
            byte* plain = fence is null ? (byte*)NativeMemory.Alloc((nuint)(axes.Span * size)) : null;
            byte* memory = fence is null ? plain : fence.Place(axes.Span * size, atEnd: true);
            new System.Random(nd).NextBytes(new Span<byte>(memory, (int)(axes.Span * size)));
            long* shape = stackalloc long[nd], steps = stackalloc long[nd], extents = stackalloc long[nd];
            for (int d = 0; d < nd; d++)
                (shape[d], steps[d]) = (axes.Extents[d], axes.Steps[d] * size);
            var operand = new RunOperand(memory + axes.First * size, size, nd, shape, steps, extents, written);
            long bytes = operand.BlockBytes(longest);
            using var blockFence = FencedMemory.IsSupported ? new FencedMemory((int)(bytes / FencedMemory.PageBytes) + 1) : null;
            byte* plainBlock = blockFence is null ? (byte*)NativeMemory.Alloc((nuint)bytes) : null, block = blockFence is null ? plainBlock : blockFence.Place(bytes, atEnd: true);
            try
            {
                if (bytes > 0)
                    operand.Prepare(block, longest);
                check(ref operand, memory);
            }
            finally
            {
                NativeMemory.Free(plainBlock);
                NativeMemory.Free(plain);
            }
        }

        /// <summary>What is asked of an operand.</summary>
        /// <param name="operand">The operand, prepared.</param>
        /// <param name="memory">The first byte of its memory.</param>
        private delegate void Check(ref RunOperand operand, byte* memory);

        /// <summary>
        ///     Any run of any operand is its elements in the order of the iteration, side by side, or one value for a run of equal
        ///     places; and an operand is copied only when it has to be.
        /// </summary>
        /// <param name="size">An element's bytes.</param>
        /// <exception cref="Exception">The assertion framework's failure exception for another element, or for an operand taken for
        ///     another kind than it is.</exception>
        /// <remarks>800 draws. Each is read in the consecutive blocks an iteration asks for, in runs that begin and end anywhere, and
        ///     a few columns of one row after the other, as a reduction along the rows does.</remarks>
        [TestMethod]
        [DataRow(1), DataRow(2), DataRow(4), DataRow(8), DataRow(16)]
        public void AnyRun_IsTheElementsInOrder(int size)
        {
            var rng = new System.Random(size);
            var kinds = new Dictionary<RunKind, int>();
            int panels = 0;
            for (int draw = 0; draw < 800; draw++)
            {
                Axes axes = Draw(rng, repeats: true);
                long[] places = axes.Places();
                long longest = rng.Next(1, 700);
                With(axes, size, longest, false, (ref RunOperand operand, byte* memory) =>
                {
                    kinds[operand.Kind] = kinds.GetValueOrDefault(operand.Kind) + 1;
                    panels += operand.UsesPanel(longest) ? 1 : 0;
                    bool adjacent = places.Select((p, i) => p - i).Distinct().Count() == 1, one = places.Distinct().Count() == 1;
                    (operand.Kind == RunKind.Adjacent).Should().Be(adjacent, "{0} of {1} bytes", axes, size);
                    (operand.Kind == RunKind.OneValue).Should().Be(one && !adjacent, "{0} of {1} bytes", axes, size);
                    (operand.BlockBytes(longest) == 0).Should().Be(adjacent || one, "{0}: memory is for what has to be copied", axes);

                    // The columns of the third part: a window of the elements inside some axis.
                    int along = rng.Next(axes.Extents.Length);
                    long inside = axes.Extents.Skip(along + 1).Aggregate(1L, (a, b) => a * b), column = rng.NextInt64(inside);
                    for (int probe = 0; probe < 80; probe++)
                    {
                        long start, count;
                        if (probe < 20)
                        {
                            start = probe * longest;
                            count = System.Math.Min(longest, places.Length - start);
                            if (count <= 0)
                                continue;
                        }
                        else if (probe >= 40)
                        {
                            start = (probe - 40) * inside + column;
                            count = System.Math.Min(longest, inside - column);
                            if (start >= places.Length)
                                break;
                        }
                        else
                        {
                            start = rng.NextInt64(places.Length);
                            count = rng.NextInt64(1, System.Math.Min(longest, places.Length - start) + 1);
                        }

                        // A panel ends, and a long row that is read where it lies.
                        long reach = operand.Reach(start);
                        reach.Should().BePositive();
                        count = System.Math.Min(count, reach);
                        byte* run = operand.Run(start, count, out long step);
                        if (step != size && step != 0)
                            Assert.Fail($"{axes} of {size} bytes: a run with the step {step}");
                        for (long i = 0; i < count; i++)
                            if (!new ReadOnlySpan<byte>(run + i * step, size).SequenceEqual(new ReadOnlySpan<byte>(memory + places[start + i] * size, size)))
                                Assert.Fail($"{axes} of {size} bytes, {count} from {start}: element {i}");
                    }
                });
            }

            panels.Should().BeGreaterThan(40, "and operands that lie in columns");
            foreach (var kind in Enum.GetValues<RunKind>())
                kinds.GetValueOrDefault(kind).Should().BeGreaterThan(20, "the draws reach every kind of operand: {0}", kind);
        }

        /// <summary>
        ///     What is written as a run arrives at the elements of the operand, block after block, and nowhere else.
        /// </summary>
        /// <param name="size">An element's bytes.</param>
        /// <exception cref="Exception">The assertion framework's failure exception for a wrong or a touched byte.</exception>
        [TestMethod]
        [DataRow(1), DataRow(2), DataRow(4), DataRow(8), DataRow(16)]
        public void ARunThatIsWritten_ArrivesWhereItBelongs(int size)
        {
            var rng = new System.Random(100 + size);
            for (int draw = 0; draw < 400; draw++)
            {
                Axes axes = Draw(rng, repeats: false);
                long[] places = axes.Places();
                long longest = rng.Next(1, 700);
                With(axes, size, longest, true, (ref RunOperand operand, byte* memory) =>
                {
                    var expected = new ReadOnlySpan<byte>(memory, (int)(axes.Span * size)).ToArray();
                    var values = new byte[places.Length * size];
                    rng.NextBytes(values);
                    for (long i = 0; i < places.Length; i++)
                        values.AsSpan((int)(i * size), size).CopyTo(expected.AsSpan((int)(places[i] * size)));

                    for (long start = 0; start < places.Length; start += longest)
                    {
                        long count = System.Math.Min(longest, places.Length - start);
                        values.AsSpan((int)(start * size), (int)(count * size)).CopyTo(new Span<byte>(operand.Room(start), (int)(count * size)));
                        operand.Store(start, count);
                    }

                    if (!expected.AsSpan().SequenceEqual(new ReadOnlySpan<byte>(memory, (int)(axes.Span * size))))
                        Assert.Fail($"{axes} of {size} bytes in runs of {longest}");
                });
            }
        }

        /// <summary>
        ///     The cost of copying a row counts for operands a kernel could read as fast itself, not for one in steps: that is read
        ///     element by element either way.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for another count.</exception>
        [TestMethod]
        public void CopiedBytes_CountWhatAKernelWouldNotPay()
        {
            foreach (var (what, steps, bytes) in new (string, long[], long)[]
                     {
                         ("dense", new long[] { 3, 1 }, 0), ("a row over and over", new long[] { 0, 1 }, 0), ("one value", new long[] { 0, 0 }, 0),
                         ("three columns of six", new long[] { 6, 1 }, 24), ("a column", new long[] { 1, 0 }, 24), ("from last to first", new long[] { 3, -1 }, 24),
                         ("every second of eight", new long[] { 8, 2 }, 0), ("a transposed matrix", new long[] { 1, 40 }, 0),
                     })
                With(new Axes(new long[] { 40, 3 }, steps, steps[1] < 0 ? 2 : 0, 500), 8, 120, false, (ref RunOperand operand, byte* _) =>
                    operand.CopiedBytes(3).Should().Be(bytes, "{0}", what));
        }
    }
}
