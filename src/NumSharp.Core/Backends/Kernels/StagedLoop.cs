using System;
using System.Runtime.CompilerServices;
using NumSharp.Backends.Iteration;

// =============================================================================
// StagedLoop.cs — an inner loop over any strides, made of a loop over adjacent elements
// =============================================================================
//
// The engine's fast loops (tables, vector functions, float16 bit kernels) read and write runs of adjacent elements. An iterator
// hands out chunks of any strides. NumPy's answer is buffering: copy a cache-sized piece of a strided operand into a run, compute
// on it, copy the results out. StagedLoop is that answer for one chunk, so that a fused expression can call a dense loop of the
// engine wherever its operands lie (DefaultEngine.InnerLoops.cs, NDExpr.Routes.cs).
//
//     dense       every operand a run: the loop is called once, on the operands themselves
//     repeating   an input of stride 0 is handed over as one value to a loop that takes one there, and repeated in a block for
//                 a loop that does not
//     staged      any other stride: blocks on the stack, one loop call per block
//     one value   every input of stride 0: one element is computed and repeated
// =============================================================================

namespace NumSharp.Backends.Kernels
{
    /// <summary>
    ///     A loop over runs of adjacent elements.
    /// </summary>
    /// <param name="operands">The inputs' first elements, then the output's.</param>
    /// <param name="repeating">Bit <c>k</c> set: input <c>k</c> is one value for the whole run. Only bits the loop said it takes
    ///     (<see cref="StagedLoop"/>), and never every input.</param>
    /// <param name="count">The number of elements, at least 1.</param>
    /// <param name="total">The elements of the whole call this run is a piece of: what decides whether building a table
    ///     pays.</param>
    internal unsafe delegate void DenseLoop(byte** operands, ulong repeating, long count, long total);

    /// <summary>
    ///     Runs a <see cref="DenseLoop"/> on chunks of any strides. Immutable; any number of threads may be in it.
    /// </summary>
    internal sealed unsafe class StagedLoop
    {
        /// <summary>The bytes of one operand's block: with four operands the blocks still leave most of a first-level cache to the
        ///     memory they are filled from.</summary>
        private const int BlockBytes = 4096;

        /// <summary>The most operands a loop may have, the output included.</summary>
        private const int MaxOperands = 4;

        private readonly DenseLoop _loop;
        private readonly ulong _takesOneValue;
        private readonly int[] _sizes;
        private readonly StridedMoveKernel[] _moves;
        private readonly long _block;   // elements

        /// <summary>
        ///     The loop as the iterator calls it. Its auxiliary data is null, or the address of a <c>long</c>: the elements of the
        ///     call that the chunk is a piece of.
        /// </summary>
        internal NDInnerLoopFunc InnerLoop { get; }

        /// <summary>Wraps a loop.</summary>
        /// <param name="loop">The loop. It may store a part of its output and then start again from its inputs: an output that
        ///     shares memory with an input is computed from a copy.</param>
        /// <param name="takesOneValue">Bit <c>k</c> set: the loop takes one value in place of input <c>k</c>'s run.</param>
        /// <param name="sizes">The operands' element sizes, the output's last.</param>
        /// <exception cref="ArgumentException">There are more operands than <see cref="MaxOperands"/>, or no move for an element
        ///     size.</exception>
        internal StagedLoop(DenseLoop loop, ulong takesOneValue, params int[] sizes)
        {
            if (sizes.Length > MaxOperands)
                throw new ArgumentException("a staged loop has at most four operands.", nameof(sizes));
            _loop = loop;
            _takesOneValue = takesOneValue;
            _sizes = sizes;
            _moves = Array.ConvertAll(sizes, size => DirectILKernelGenerator.GetStridedMoveKernel(size)
                ?? throw new ArgumentException("there is no strided move for one of the element sizes.", nameof(sizes)));
            int largest = 1;
            foreach (int size in sizes)
                largest = Math.Max(largest, size);
            _block = BlockBytes / largest;
            InnerLoop = Run;
        }

        /// <summary>Computes one chunk.</summary>
        /// <param name="dataptrs">Per operand, the address of its first element.</param>
        /// <param name="strides">Per operand, the bytes from one element to the next.</param>
        /// <param name="count">The number of elements.</param>
        /// <param name="total">Null, or the address of the whole call's element count.</param>
        private void Run(void** dataptrs, long* strides, long count, void* total)
        {
            if (count <= 0)
                return;
            long all = total is null ? count : *(long*)total;
            int output = _sizes.Length - 1;
            byte* first = (byte*)dataptrs[output], end = first + count * _sizes[output];
            ulong repeating = 0, staged = strides[output] == _sizes[output] ? 0 : 1UL << output;
            bool oneValue = true;
            for (int op = 0; op < output; op++)
            {
                ulong bit = 1UL << op;
                if (strides[op] == 0)
                {
                    repeating |= bit;
                    continue;
                }

                oneValue = false;
                byte* input = (byte*)dataptrs[op];
                if (strides[op] != _sizes[op] || (input < end && first < input + count * _sizes[op]))
                    staged |= bit;
            }

            staged |= repeating & ~_takesOneValue;
            if (oneValue)
                Repeat(dataptrs, strides, count, all);
            else if (staged == 0)
                _loop((byte**)dataptrs, repeating, count, all);
            else
                Staged(dataptrs, strides, staged, repeating, count, all);
        }

        /// <summary>Computes a chunk whose every input is one value: once.</summary>
        /// <param name="dataptrs">The operands' addresses.</param>
        /// <param name="strides">The operands' byte steps.</param>
        /// <param name="count">The number of elements.</param>
        /// <param name="total">The whole call's element count.</param>
        private void Repeat(void** dataptrs, long* strides, long count, long total)
        {
            int output = _sizes.Length - 1;
            decimal value;   // sixteen bytes, the largest element
            void** one = stackalloc void*[MaxOperands];
            for (int op = 0; op < output; op++)
                one[op] = dataptrs[op];
            one[output] = &value;
            _loop((byte**)one, 0, 1, total);
            _moves[output]((byte*)dataptrs[output], strides[output], (byte*)&value, 0, count);
        }

        /// <summary>Computes a chunk block by block.</summary>
        /// <param name="dataptrs">The operands' addresses.</param>
        /// <param name="strides">The operands' byte steps.</param>
        /// <param name="staged">The operands that go through a block of their own.</param>
        /// <param name="repeating">The inputs that are one value; one of them that is staged too is repeated in its block, once for
        ///     all.</param>
        /// <param name="count">The number of elements.</param>
        /// <param name="total">The whole call's element count.</param>
        /// <remarks>Its 16 KB of blocks are not cleared: a row of a strided matrix is a call of its own.</remarks>
        [SkipLocalsInit, MethodImpl(MethodImplOptions.NoInlining)]
        private void Staged(void** dataptrs, long* strides, ulong staged, ulong repeating, long count, long total)
        {
            int output = _sizes.Length - 1;
            byte* blocks = stackalloc byte[BlockBytes * MaxOperands];
            byte** at = stackalloc byte*[MaxOperands];
            for (int op = 0; op <= output; op++)
                at[op] = (staged & (1UL << op)) != 0 ? blocks + op * BlockBytes : (byte*)dataptrs[op];
            for (int op = 0; op < output; op++)
                if ((staged & repeating & (1UL << op)) != 0)
                    _moves[op](at[op], _sizes[op], (byte*)dataptrs[op], 0, Math.Min(_block, count));

            for (long done = 0; done < count; done += _block)
            {
                long elements = Math.Min(_block, count - done);
                for (int op = 0; op <= output; op++)
                {
                    ulong bit = 1UL << op;
                    if ((repeating & bit) != 0)
                        continue;
                    byte* here = (byte*)dataptrs[op] + done * strides[op];
                    if ((staged & bit) == 0)
                        at[op] = here;
                    else if (op != output)
                        _moves[op](at[op], _sizes[op], here, strides[op], elements);
                }

                _loop(at, repeating & ~staged, elements, total);
                if ((staged & (1UL << output)) != 0)
                    _moves[output]((byte*)dataptrs[output] + done * strides[output], strides[output], at[output], _sizes[output], elements);
            }
        }
    }
}
