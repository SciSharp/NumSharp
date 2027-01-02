using System;
using System.Linq;
using AwesomeAssertions.Execution;
using NumSharp.Backends.Kernels;

namespace NumSharp.Tests.Backends.Kernels
{
    /// <summary>
    ///     A loop over adjacent elements runs on operands of any steps (<see cref="StagedLoop"/>): directly, on one value in place of
    ///     an operand that repeats, or through blocks on the stack.
    /// </summary>
    /// <remarks>The engine's own loops, which are wrapped this way, are held to their functions by
    ///     <see cref="Iterators.NDEvaluateRouteTests"/>.</remarks>
    [TestClass]
    public class StagedLoopTests
    {
        /// <summary>The elements around a result that must keep their value.</summary>
        private const long Untouched = 0x7171717171717171;

        /// <summary>
        ///     Every combination of contiguous, stepped, reversed and repeating operands and outputs, at every length next to a block's
        ///     end: the values are right, no element beside the output is written, and the loop is handed only what it said it takes.
        /// </summary>
        /// <param name="takesOneValue">The operands the loop takes one value for, a bit each.</param>
        /// <exception cref="Exception">The assertion framework's failure exception for a wrong element, a touched neighbour or a
        ///     call the loop is not made for.</exception>
        /// <remarks>Three element sizes: 512 elements of the largest, 8 bytes, are a block.</remarks>
        [TestMethod]
        [DataRow(0), DataRow(1), DataRow(2), DataRow(3)]
        public unsafe void EveryPatternOfSteps(int takesOneValue)
        {
            var takes = (ulong)takesOneValue;
            long elements = 0, wrongCalls = 0, wrongTotals = 0, all = 0;
            var loop = new StagedLoop((at, repeating, n, total) =>
            {
                if ((repeating & ~takes) != 0 || repeating == 0b11 || n < 1)
                    wrongCalls++;
                if (total != all)
                    wrongTotals++;
                elements += n;
                short* a = (short*)at[0];
                int* b = (int*)at[1];
                long* r = (long*)at[2];
                for (long i = 0; i < n; i++)
                    r[i] = a[(repeating & 1) != 0 ? 0 : i] + 3L * b[(repeating & 2) != 0 ? 0 : i];
            }, takes, sizeof(short), sizeof(int), sizeof(long)).InnerLoop;

            using var scope = new AssertionScope();
            foreach (int count in new[] { 1, 2, 3, 63, 511, 512, 513, 1025 })
            {
                short[] first = Enumerable.Range(0, 3 * count).Select(i => (short)(i * 7 - 300)).ToArray();
                int[] second = Enumerable.Range(0, 3 * count).Select(i => i * 100003 - 5_000_000).ToArray();
                foreach (int stepA in new[] { 1, 0, 2, -1, -3 })
                    foreach (int stepB in new[] { 1, 0, 3, -1 })
                        foreach (int stepR in new[] { 1, 2, -1, -2 })
                        {
                            // An operand that goes backwards begins at its last element.
                            int From(int step) => step < 0 ? -step * (count - 1) : 0;
                            var result = new long[2 * count + 2];
                            Array.Fill(result, Untouched);
                            (elements, wrongCalls, wrongTotals, all) = (0, 0, 0, stepR == 2 ? 100_000 : count);
                            fixed (short* a = first)
                            fixed (int* b = second)
                            fixed (long* r = result)
                            {
                                void** at = stackalloc void*[] { a + From(stepA), b + From(stepB), r + 1 + From(stepR) };
                                long* steps = stackalloc long[] { stepA * sizeof(short), stepB * sizeof(int), stepR * sizeof(long) };
                                // Without a total the chunk is the whole call.
                                long whole = all;
                                loop(at, steps, count, stepR == 2 ? &whole : null);
                            }

                            string what = $"{count} elements, steps {stepA}, {stepB} to {stepR}";
                            wrongCalls.Should().Be(0, "{0}: one value only where the loop takes it, and never for both", what);
                            wrongTotals.Should().Be(0, "{0}: the elements of the whole call", what);
                            elements.Should().Be(stepA == 0 && stepB == 0 ? 1 : count, "{0}: every element once, or one that is repeated", what);
                            var expected = new long[result.Length];
                            Array.Fill(expected, Untouched);
                            for (int i = 0; i < count; i++)
                                expected[1 + From(stepR) + i * stepR] = first[From(stepA) + i * stepA] + 3L * second[From(stepB) + i * stepB];
                            result.AsSpan().SequenceEqual(expected).Should().BeTrue("{0}", what);
                        }
            }
        }

        /// <summary>
        ///     An output that is one of the inputs is computed from a copy of it, for a loop may write a part of its output and then
        ///     begin again: some of the engine's try a vector form first and leave a run to the ordinary one when a value does not suit
        ///     it.
        /// </summary>
        /// <param name="step">The step of the operand that is the output too.</param>
        /// <exception cref="Exception">The assertion framework's failure exception for a value computed from what the loop had
        ///     written.</exception>
        [TestMethod]
        [DataRow(1), DataRow(2), DataRow(-1)]
        public unsafe void AnOutputThatIsAnInput(int step)
        {
            var loop = new StagedLoop((at, repeating, n, _) =>
            {
                double* a = (double*)at[0], b = (double*)at[1], r = (double*)at[2];
                for (long i = 0; i < n; i++)
                    r[i] = double.NaN;   // the attempt that is given up
                for (long i = 0; i < n; i++)
                    r[i] = a[i] - 2 * b[(repeating & 2) != 0 ? 0 : i];
            }, 0b10, sizeof(double), sizeof(double), sizeof(double)).InnerLoop;

            const int count = 1200;
            double[] others = Enumerable.Range(0, count).Select(i => i * 0.25).ToArray();
            foreach (bool second in new[] { false, true })
            {
                double[] both = Enumerable.Range(0, 2 * count).Select(i => (double)i).ToArray(), before = (double[])both.Clone();
                int from = step < 0 ? count - 1 : 0;
                fixed (double* p = both)
                fixed (double* q = others)
                {
                    void* shared = p + from;
                    void** at = stackalloc void*[] { second ? q : shared, second ? shared : q, shared };
                    long* steps = stackalloc long[] { second ? sizeof(double) : step * sizeof(double), second ? step * sizeof(double) : sizeof(double), step * sizeof(double) };
                    loop(at, steps, count, null);
                }

                var expected = (double[])before.Clone();
                for (int i = 0; i < count; i++)
                    expected[from + i * step] = second ? others[i] - 2 * before[from + i * step] : before[from + i * step] - 2 * others[i];
                both.Should().Equal(expected, "the output is the {0} operand", second ? "second" : "first");
            }
        }

        /// <summary>What a staged loop cannot stage is refused where it is made, not where it runs.</summary>
        /// <exception cref="Exception">The assertion framework's failure exception when it is accepted.</exception>
        [TestMethod]
        public unsafe void WhatItCannotStage_IsRefused()
        {
            DenseLoop nothing = (_, _, _, _) => { };
            var fiveOperands = () => new StagedLoop(nothing, 0, 1, 1, 1, 1, 1);
            fiveOperands.Should().Throw<ArgumentException>().WithMessage("*at most four operands*");
            var threeBytes = () => new StagedLoop(nothing, 0, 1, 3);
            threeBytes.Should().Throw<ArgumentException>().WithMessage("*no strided move*");
        }
    }
}
