using System;
using System.Runtime.CompilerServices;
using NumSharp.Backends.Kernels;
using NumSharp.Backends.Unmanaged.Pooling;

// =============================================================================
// NDIter.Execution.MaskedRuns.cs — where=: the elements a mask selects, computed a block at a time
// =============================================================================
//
// NumPy's masked loop looks for runs of selected elements and calls the kernel once per run. For a mask of long runs nothing is better,
// and for one that selects every other element it is a call per element. NDIterRef.ForEach does the same, row by row.
//
// Here the iteration is taken in the runs of NDIter.Execution.Runs.cs, so what a row is does not matter: a mask per point over points of
// three coordinates is a mask like any other. For each block of up to 8 KB the mask is counted first. Where it selects nothing, nothing
// is read. Where it selects everything, the kernel writes its output as if there were no mask. Between the two there are three ways, and
// the cheapest is taken, by what the block's mask looks like and what an element costs the kernel:
//
//     RUN BY RUN    a call of the kernel for each run of selected elements, in place
//     PACKED        the selected elements of every operand are taken out, side by side; the kernel computes those in one call; the
//                   values are put where they belong (SelectedElements.cs)
//     ALL           the kernel computes the whole block; the selected values are stored
//
// The last one computes elements nobody asked for. That must not show, so it is not for a kernel that calls a delegate or raises for
// some values. The first two compute the selected elements only, in the order of the iteration, as NumPy does.
//
// Whatever the way is, an element that is not selected is not written. A result of another dtype than the kernel computes is converted
// on its way out.
// =============================================================================

namespace NumSharp.Backends.Iteration
{
    public unsafe ref partial struct NDIterRef
    {
        /// <summary>The cost to give <see cref="ForEachSelected"/> for a kernel that must not compute an element the mask does not
        ///     select: one that calls a delegate, or raises for some values.</summary>
        internal const long OnlySelected = -1;

        /// <summary>What it takes to enter the kernel once more, in picoseconds: its pointers, its prologue, its last, partial vector, and
        ///     the end of a run that no processor foresees. Between 6 ns for runs in a regular pattern and 20 for scattered ones.</summary>
        private const long CallCost = 12_000;

        /// <summary>The elements from which on it pays to prepare blocks for a masked iteration.</summary>
        private const int FewestSelectable = 64;

        /// <summary>
        ///     Whether <see cref="ForEachSelected"/> can take an iteration in blocks: one <see cref="CanRun"/> would take but for its
        ///     mask, which is the last operand, of bools, right behind the output it is for.
        /// </summary>
        private bool CanRunMasked
        {
            get
            {
                uint f = _state->ItFlags;
                return (f & (uint)(NDIterFlags.BUFFER | NDIterFlags.RANGE)) == 0 && (f & (uint)(NDIterFlags.EXLOOP | NDIterFlags.ONEITERATION)) != 0
                    && _state->MaskOp >= 1 && _state->MaskOp == _state->NOp - 1 && _state->IterIndex == 0 && ResolveForEachMaskOp() >= 0;
            }
        }

        /// <summary>
        ///     Drives a whole masked iteration (<c>where=</c>) through an elementwise kernel: the selected elements are computed and
        ///     written, a block at a time (see the file header).
        /// </summary>
        /// <param name="kernel">The kernel over the inputs and the output; it is not told of the mask. The value of each element of the
        ///     output must depend on the same element of the inputs alone.</param>
        /// <param name="auxdata">Passed to every call unchanged.</param>
        /// <param name="computed">The dtype the kernel computes, when the output has another one: the values are then converted, by
        ///     NumPy's unsafe rule. Empty for a kernel that writes the output's own.</param>
        /// <param name="cost">What an element costs the kernel, in picoseconds, for the choice between the ways: its order of magnitude
        ///     matters. <see cref="OnlySelected"/> for a kernel that must not see an element the mask does not select.</param>
        /// <exception cref="ArgumentNullException"><paramref name="kernel"/> is null.</exception>
        /// <exception cref="NotSupportedException">A conversion in an iteration that cannot be taken in blocks: one that is buffered,
        ///     or whose output is repeated along an axis.</exception>
        /// <remarks>
        ///     Every selected element is computed once and in the order of the iteration. The iterator's own position is not moved by
        ///     the blocks. An exception that leaves it marks the iteration failed (<see cref="MarkFailed"/>), as in
        ///     <see cref="ForEach"/>, which small iterations and those of another kind are left to.
        /// </remarks>
        internal void ForEachSelected(NDInnerLoopFunc kernel, void* auxdata = null, NPTypeCode computed = NPTypeCode.Empty, long cost = OnlySelected)
        {
            if (kernel is null)
                throw new ArgumentNullException(nameof(kernel));
            if (_state->IterSize == 0 || CanRunMasked && TrySelected(kernel, auxdata, computed, cost))
                return;
            if (computed != NPTypeCode.Empty)
                throw new NotSupportedException("This masked iteration cannot convert its results.");
            ForEach(kernel, auxdata);
        }

        /// <summary>The blocks of <see cref="ForEachSelected"/>.</summary>
        /// <param name="kernel">The kernel.</param>
        /// <param name="auxdata">Its auxiliary data.</param>
        /// <param name="computed">The dtype it computes, or Empty.</param>
        /// <param name="cost">What an element costs it, or <see cref="OnlySelected"/>.</param>
        /// <returns>False, with nothing computed, for an iteration too small for blocks, over elements of a width no copy knows, or
        ///     into an output that is repeated along an axis.</returns>
        [SkipLocalsInit]
        private bool TrySelected(NDInnerLoopFunc kernel, void* auxdata, NPTypeCode computed, long cost)
        {
            int nop = _state->NOp, ndim = _state->NDim, inputs = nop - 2;
            long* shape = _state->Shape;
            long total = _state->IterSize, width = ndim > 0 ? shape[ndim - 1] : 1;
            bool converts = computed != NPTypeCode.Empty;
            if (total < FewestSelectable && !converts)
                return false;

            var operands = stackalloc RunOperand[nop];
            long* tables = stackalloc long[2 * ndim * nop];
            if (!DescribeRuns(operands, tables, inputs, 1, out int largest) || operands[inputs].RepeatsItself)
                return false;
            if (converts)
                largest = Math.Max(largest, computed.SizeOf());
            long block = BlockOf(width, total, largest);

            // Per block: what the kernel computes; that converted; and each input's selected elements. Vectors write and read a little
            // beyond the elements they are for.
            int made = converts ? computed.SizeOf() : operands[inputs].Size;
            long values = Aligned(block * made + SelectedElements.Slack), converted = converts ? Aligned(block * operands[inputs].Size + SelectedElements.Slack) : 0;
            long bytes = 63 + values + converted;
            for (int op = 0; op < nop; op++)
            {
                bytes += operands[op].BlockBytes(block);
                if (op < inputs && operands[op].Kind != RunKind.OneValue)
                    bytes += Aligned(block * operands[op].Size + SelectedElements.Slack);
            }

            long ends = width > block ? width : total;
            if (bytes <= RunStackBytes)
            {
                byte* memory = stackalloc byte[(int)bytes];
                Selected(kernel, auxdata, computed, cost, operands, nop, total, block, ends, memory, values, converted);
                return true;
            }

            var pooled = SizeBucketedBufferPool.Take(bytes);
            try
            {
                Selected(kernel, auxdata, computed, cost, operands, nop, total, block, ends, (byte*)pooled, values, converted);
            }
            finally
            {
                SizeBucketedBufferPool.Return(pooled, bytes);
            }

            return true;
        }

        /// <summary>Rounds up to a whole number of cache lines.</summary>
        /// <param name="bytes">A size, or an address.</param>
        /// <returns>The next multiple of 64.</returns>
        internal static long Aligned(long bytes) => (bytes + NDIterBufferManager.Alignment - 1) & -NDIterBufferManager.Alignment;

        /// <summary>Computes the selected elements, block by block.</summary>
        /// <param name="kernel">The kernel.</param>
        /// <param name="auxdata">Its auxiliary data.</param>
        /// <param name="computed">The dtype it computes, when the output has another one; Empty otherwise.</param>
        /// <param name="cost">What an element costs it, or <see cref="OnlySelected"/>.</param>
        /// <param name="operands">The operands: the inputs, the output, the mask.</param>
        /// <param name="nop">Their number.</param>
        /// <param name="total">The elements of the iteration.</param>
        /// <param name="block">The elements of the longest block.</param>
        /// <param name="ends">The elements after which a block ends in any case, so that it lies within one long row.</param>
        /// <param name="memory">Room for all below, the operands' blocks and 63 bytes more.</param>
        /// <param name="values">The bytes for what the kernel computes.</param>
        /// <param name="converted">The bytes for that in the output's dtype; 0 when it is that already.</param>
        [SkipLocalsInit]
        private void Selected(NDInnerLoopFunc kernel, void* auxdata, NPTypeCode computed, long cost, RunOperand* operands, int nop, long total, long block, long ends,
            byte* memory, long values, long converted)
        {
            int inputs = nop - 2;
            void** at = stackalloc void*[inputs + 1];
            void** moved = stackalloc void*[inputs + 1];
            long* steps = stackalloc long[inputs + 1];
            byte** packed = stackalloc byte*[inputs];
            memory = (byte*)Aligned((long)memory);
            byte* made = memory, turned = converted > 0 ? made + values : null;   // what the kernel computes, and that converted
            memory += values + converted;
            for (int op = 0; op < nop; op++)
            {
                operands[op].Prepare(memory, block);
                memory += operands[op].BlockBytes(block);
                if (op >= inputs)
                    continue;
                packed[op] = null;
                if (operands[op].Kind == RunKind.OneValue)
                    continue;
                packed[op] = memory;
                memory += Aligned(block * operands[op].Size + SelectedElements.Slack);
            }

            ref var output = ref operands[inputs];
            ref var mask = ref operands[nop - 1];
            NPTypeCode stored = _state->GetOpDType(inputs);
            int size = turned is null ? output.Size : computed.SizeOf();
            steps[inputs] = size;
            long calls = 0;
            try
            {
                for (long done = 0, count; done < total; done += count)
                {
                    count = Math.Min(block, ends - done % ends);
                    for (int op = 0; op < nop; op++)
                        if (op != inputs)
                            count = Math.Min(count, operands[op].Reach(done));

                    byte* chosen = mask.Run(done, count, out long each);
                    long runs = 1, mixed = 0, selected = each == 0 ? *chosen != 0 ? count : 0 : SelectedElements.Count(chosen, count, out runs, out mixed);
                    if (selected == 0)
                        continue;   // the inputs' elements are not even fetched
                    long byPack = CallCost + output.StoreCost(count, selected, mixed, packed: true);
                    for (int op = 0; op < inputs; op++)
                    {
                        at[op] = operands[op].Run(done, count, out steps[op]);
                        if (steps[op] != 0)
                            byPack += SelectedElements.PackCost(operands[op].Size, count, selected);
                    }

                    // What the kernel writes in place, unless it is converted or belongs elsewhere.
                    bool direct = turned is null && output.Kind == RunKind.Adjacent;
                    byte* target = direct ? output.Room(done) : made;
                    if (selected == count)
                    {
                        if (turned is null)
                            target = output.Room(done);
                        at[inputs] = target;
                        kernel(at, steps, count, auxdata);
                        calls++;
                        if (turned is not null)
                            NDIterBufferManager.CastContiguousRun(made, computed, output.Room(done), stored, count);
                        output.Store(done, count);
                        continue;
                    }

                    long store = output.StoreCost(count, selected, mixed, packed: false), byRun = runs * CallCost + (direct ? 0 : store);
                    long byAll = cost < 0 ? long.MaxValue : CallCost + (count - selected) * cost + store;
                    if (byAll <= byRun && byAll <= byPack)
                    {
                        at[inputs] = made;
                        kernel(at, steps, count, auxdata);
                        calls++;
                        if (turned is not null)
                            NDIterBufferManager.CastContiguousRun(made, computed, turned, stored, count);
                        output.StoreSelected(done, count, turned is null ? made : turned, chosen, packed: false);
                    }
                    else if (byPack < byRun)
                    {
                        for (int op = 0; op < inputs; op++)
                            if (steps[op] != 0)   // a run within a row that repeats one value has nothing to take out
                            {
                                SelectedElements.Pack(packed[op], (byte*)at[op], operands[op].Size, chosen, count);
                                at[op] = packed[op];
                            }

                        at[inputs] = made;
                        kernel(at, steps, selected, auxdata);
                        calls++;
                        if (turned is not null)
                            NDIterBufferManager.CastContiguousRun(made, computed, turned, stored, selected);
                        output.StoreSelected(done, count, turned is null ? made : turned, chosen, packed: true);
                    }
                    else
                    {
                        for (long from = SkipMaskFalse(chosen, 0, count), to; from < count; from = SkipMaskFalse(chosen, to, count))
                        {
                            to = SkipMaskTrue(chosen, from, count);
                            for (int op = 0; op < inputs; op++)
                                moved[op] = (byte*)at[op] + from * steps[op];
                            moved[inputs] = target + from * size;
                            kernel(moved, steps, to - from, auxdata);
                            calls++;
                            if (turned is not null)
                                NDIterBufferManager.CastContiguousRun(made + from * size, computed, turned + from * output.Size, stored, to - from);
                        }

                        if (!direct)
                            output.StoreSelected(done, count, turned is null ? made : turned, chosen, packed: false);
                    }
                }

                RunCalls += calls;
            }
            catch (Exception) when (MarkFailed())   // never entered: the filter only records the failure
            {
                throw;
            }
        }
    }
}
