using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using NumSharp.Backends.Kernels;
using NumSharp.Backends.Unmanaged.Pooling;

// =============================================================================
// NDIter.Execution.Runs.cs — many short rows handed to a kernel as long runs
// =============================================================================
//
// (img - mean) / std over an image of (224, 224, 3) is 50,176 rows of three: mean and std begin again after every pixel, so the
// iterator cannot walk the operands as one run, and a kernel called once per row spends its time on the call. Three elements do not
// fill a vector either. The answer of the binary ufuncs is a kernel with a second loop inside (NDIter.Execution.Rows.cs). A fused
// kernel is emitted per expression, may be several kernels that take turns, or a loop of the engine, and none of them would get
// faster for a row of three by knowing where the next one is.
//
// So the rows become a run. The iteration has one order, and in that order every operand is one of these, each for itself:
//
//     ADJACENT    its elements lie side by side: the image. A run of any length is used where it lies
//     ONE VALUE   it does not move at all: step 0
//     REPEATING   it begins again after a few elements: mean, or a row of a matrix. Its elements are written out once, over and
//                 over, in a pattern a block longer than they are, and any run of it is an address in the pattern
//     APART       anything else: three of six columns, a column beside a matrix, a reversed axis. Each run is copied into a block
//                 first (RowCopy.cs), unless it lies within one row, and a result that lies so is copied out of one
//
// The kernel then runs over a few hundred adjacent elements at a time, at the speed of a contiguous call. What a row is does not
// matter to it: the value of an element depends on the elements of its operands and on nothing else.
//
// Where rows are long the calls are cheap and the copies are not, so those keep one call per row (NDIterRef.ForEach). The limits
// below are where the two cost the same, over float32 and float64, five formulas and rows of 3 to 2,048 elements: at three elements
// the runs are 5 to 20 times faster.
//
// A result of another dtype than the kernel computes is converted run by run on its way out, whatever the rows are: NumPy's buffered
// iteration, with buffers that stay in the first-level cache.
// =============================================================================

namespace NumSharp.Backends.Iteration
{
    /// <summary>How the elements of an operand follow each other in the order of an iteration.</summary>
    internal enum RunKind : byte
    {
        /// <summary>Side by side.</summary>
        Adjacent,

        /// <summary>There is only one.</summary>
        OneValue,

        /// <summary>A few of them, over and over.</summary>
        Repeating,

        /// <summary>In any other way.</summary>
        Apart,
    }

    /// <summary>
    ///     An operand along the order of an iteration: any run of its elements, side by side, wherever they lie.
    /// </summary>
    /// <remarks>Its tables and its block are the caller's memory. Plain data, so that an array of them can be on the stack.</remarks>
    internal unsafe struct RunOperand
    {
        /// <summary>The bytes of a repeating operand's elements for which a pattern is written.</summary>
        private const int LargestPattern = 4096;

        private readonly byte* _first;      // the iteration's first element
        private readonly long* _extents;    // its own axes, outermost first: two along which it steps as along one are one
        private readonly long* _steps;      // in bytes
        private readonly int _axes;
        private readonly long _period;      // the elements after which it begins again, when it repeats
        private byte* _block;               // the pattern, or room for one run; null while there is none

        /// <summary>An element's bytes.</summary>
        internal readonly int Size;

        /// <summary>How its elements follow each other.</summary>
        internal readonly RunKind Kind;

        /// <summary>Whether several places of the iteration are one element of it: it is repeated along an axis.</summary>
        internal readonly bool RepeatsItself;

        /// <summary>Looks at an operand.</summary>
        /// <param name="first">The element the iteration begins with.</param>
        /// <param name="size">An element's bytes.</param>
        /// <param name="ndim">The number of the iteration's axes.</param>
        /// <param name="shape">Their extents, outermost first, none of them 0.</param>
        /// <param name="steps">The operand's step along each, in bytes. Overwritten with its own axes, like
        ///     <paramref name="extents"/>: both must live as long as the operand is used.</param>
        /// <param name="extents">Room for <paramref name="ndim"/> numbers.</param>
        internal RunOperand(byte* first, int size, int ndim, long* shape, long* steps, long* extents)
        {
            _first = first;
            _extents = extents;
            _steps = steps;
            _block = null;
            _period = 0;
            Size = size;
            RepeatsItself = false;
            int axes = 0;
            for (int d = 0; d < ndim; d++)
            {
                long extent = shape[d], step = steps[d];
                if (extent == 1)
                    continue;
                RepeatsItself |= step == 0;
                // The axis outside this one goes on where this one ends: together they are one.
                if (axes > 0 && steps[axes - 1] == step * extent)
                    extent *= extents[--axes];
                (extents[axes], steps[axes]) = (extent, step);
                axes++;
            }

            _axes = axes;
            if (axes == 0 || (axes == 1 && steps[0] == size))
                Kind = RunKind.Adjacent;
            else if (axes == 1 && steps[0] == 0)
                Kind = RunKind.OneValue;
            else
            {
                Kind = RunKind.Apart;
                if (steps[0] != 0)
                    return;
                long period = 1;
                for (int d = 1; d < axes; d++)
                    period *= extents[d];
                if (period > LargestPattern / size)
                    return;
                _period = period;
                Kind = RunKind.Repeating;
            }
        }

        /// <summary>
        ///     What copying a row of it costs beyond what a kernel would spend on the row where it lies, in bytes copied.
        /// </summary>
        /// <param name="width">The elements of a row.</param>
        /// <returns>0 for an operand that is not copied, and for one in steps, which a kernel reads element by element as
        ///     well.</returns>
        internal readonly long CopiedBytes(long width)
            => Kind == RunKind.Apart && (_steps[_axes - 1] == 0 || Math.Abs(_steps[_axes - 1]) == Size) ? width * Size : 0;

        /// <summary>The memory its runs need, in bytes.</summary>
        /// <param name="longest">The elements of the longest run.</param>
        /// <returns>0 for one that is used where it lies, else a multiple of 32, the space <see cref="RowCopy"/> writes past a
        ///     block's end among it.</returns>
        internal readonly long BlockBytes(long longest)
        {
            if (Kind is RunKind.Adjacent or RunKind.OneValue)
                return 0;
            // A run may begin at any element of the pattern.
            long elements = Kind == RunKind.Repeating ? (longest / _period + 2) * _period : longest;
            return (elements * Size + RowCopy.Slack + 31) & -32;
        }

        /// <summary>Gives it the memory <see cref="BlockBytes"/> asks for, and writes the pattern of a repeating operand.</summary>
        /// <param name="memory">The memory.</param>
        /// <param name="longest">The elements of the longest run.</param>
        internal void Prepare(byte* memory, long longest)
        {
            _block = memory;
            if (Kind != RunKind.Repeating)
                return;
            Move(0, _period, memory, outwards: false);   // once through, from the first element on
            RowCopy.Repeat(memory, _period * Size, longest / _period + 2);
        }

        /// <summary>A run of its elements.</summary>
        /// <param name="start">The first element's place in the iteration.</param>
        /// <param name="count">The elements, at least 1 and at most the longest run <see cref="Prepare"/> was told of.</param>
        /// <param name="step">Receives the bytes from one to the next: an element's, or 0 for one value.</param>
        /// <returns>The address of the first. The elements are only to be read, and those in the block stay until the next run is
        ///     asked for.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal readonly byte* Run(long start, long count, out long step)
        {
            step = Size;
            if (Kind == RunKind.Adjacent)
                return _first + start * Size;
            if (Kind == RunKind.Repeating)
                return _block + start % _period * Size;
            if (Kind == RunKind.Apart)
                return Together(start, count, out step);
            step = 0;
            return _first;
        }

        /// <summary><see cref="Run"/> for elements that lie apart: copied together, unless the run lies within one row.</summary>
        /// <param name="start">The first element's place in the iteration.</param>
        /// <param name="count">The number of elements.</param>
        /// <param name="step">Receives the bytes from one to the next.</param>
        /// <returns>The address of the first.</returns>
        private readonly byte* Together(long start, long count, out long step)
        {
            int inner = _axes - 1;
            long width = _extents[inner], at = start % width;
            step = _steps[inner];
            if ((step == Size || step == 0) && at + count <= width)
            {
                byte* element = _first + at * step;
                long row = start / width;
                for (int d = inner - 1; d >= 0; d--)
                {
                    long next = row / _extents[d];
                    element += (row - next * _extents[d]) * _steps[d];
                    row = next;
                }

                return element;
            }

            step = Size;
            Move(start, count, _block, outwards: false);
            return _block;
        }

        /// <summary>Where the elements of a run are to be written: where they belong, or into the block that
        ///     <see cref="Store"/> copies from.</summary>
        /// <param name="start">The first element's place in the iteration.</param>
        /// <returns>The address of the first; the others follow side by side.</returns>
        internal readonly byte* Room(long start) => Kind == RunKind.Adjacent ? _first + start * Size : _block;

        /// <summary>Copies the elements of a run from the block to where they belong. Nothing for an adjacent operand.</summary>
        /// <param name="start">The first element's place in the iteration.</param>
        /// <param name="count">The number of elements, at least 1.</param>
        internal readonly void Store(long start, long count)
        {
            if (Kind != RunKind.Adjacent)
                Move(start, count, _block, outwards: true);
        }

        /// <summary>Copies elements between where they lie and a dense block.</summary>
        /// <param name="start">The first element's place in the iteration.</param>
        /// <param name="count">The number of elements, at least 1.</param>
        /// <param name="dense">The block; into it, with <see cref="RowCopy.Slack"/> bytes behind them.</param>
        /// <param name="outwards">Whether from the block; into it otherwise.</param>
        [SkipLocalsInit]
        private readonly void Move(long start, long count, byte* dense, bool outwards)
        {
            int inner = _axes - 1;
            long width = _extents[inner], step = _steps[inner];
            long* at = stackalloc long[_axes];
            byte* element = _first;
            for (int d = inner; d >= 0; d--)
            {
                long next = d == 0 ? 0 : start / _extents[d];
                at[d] = start - next * _extents[d];
                element += at[d] * _steps[d];
                start = next;
            }

            // The rest of a row, then whole rows for as long as they are equally far apart, then the beginning of one.
            while (true)
            {
                long rows = 1, some = Math.Min(width - at[inner], count);
                if (some == width && inner > 0)
                    rows = Math.Min(count / width, _extents[inner - 1] - at[inner - 1]);
                long outer = inner > 0 ? _steps[inner - 1] : 0;
                if (outwards)
                    RowCopy.Scatter(element, dense, Size, some, step, rows, outer);
                else
                    RowCopy.Gather(dense, element, Size, some, step, rows, outer);
                count -= some * rows;
                if (count == 0)
                    return;

                // To the beginning of the row behind them, over the ends of the axes they completed.
                dense += some * rows * Size;
                element += rows * outer - at[inner] * step;
                at[inner] = 0;
                at[inner - 1] += rows;
                for (int d = inner - 1; d > 0 && at[d] == _extents[d]; d--)
                {
                    element += _steps[d - 1] - _extents[d] * _steps[d];
                    at[d] = 0;
                    at[d - 1]++;
                }
            }
        }
    }

    public unsafe ref partial struct NDIterRef
    {
        /// <summary>What one operand's block may take: with three or four of them the blocks still leave room in a first-level cache
        ///     for the operands that are read where they lie.</summary>
        private const int RunBlockBytes = 8192;

        /// <summary>The bytes of the longest rows that become runs, by the largest element among the operands.</summary>
        private const int LongestRowBytes = 2048;

        /// <summary>The bytes that may be copied per row (<see cref="RunOperand.CopiedBytes"/>): more cost what a call of a light
        ///     kernel does. A division hides the call behind its own latency and is a tenth slower from a third of this on, the
        ///     price of one limit for all kernels.</summary>
        private const int MostCopiedPerRow = 768;

        /// <summary>The rows that are worth the blocks and the patterns, which take some 80 ns to set up.</summary>
        private const int FewestRows = 12;

        /// <summary>Blocks up to this size together are taken from the stack.</summary>
        private const int RunStackBytes = 32768;

        /// <summary>Diagnostics of the calling thread: the kernel calls that <see cref="ForEachRun"/> has made over runs, not
        ///     counting an iteration it left to <see cref="ForEach"/>.</summary>
        [ThreadStatic] internal static long RunCalls;

        /// <summary>
        ///     Whether <see cref="ForEachRun"/> can drive this iteration: unbuffered, <c>EXTERNAL_LOOP</c> or a single element, no
        ///     <c>ARRAYMASK</c> operand, not ranged, still at its start.
        /// </summary>
        internal bool CanRun
        {
            get
            {
                uint f = _state->ItFlags;
                return (f & (uint)(NDIterFlags.BUFFER | NDIterFlags.RANGE)) == 0 && (f & (uint)(NDIterFlags.EXLOOP | NDIterFlags.ONEITERATION)) != 0
                    && _state->MaskOp < 0 && _state->IterIndex == 0;
            }
        }

        /// <summary>
        ///     Drives the whole iteration through an elementwise kernel, in runs of adjacent elements where its rows are short, and
        ///     row by row where they are long (see the file header).
        /// </summary>
        /// <param name="kernel">The kernel. The last operand is its output, and the value of each element of that must depend on
        ///     the same element of the others alone: the runs cross the ends of the rows.</param>
        /// <param name="auxdata">Passed to every call unchanged.</param>
        /// <param name="computed">The dtype the kernel computes, when the output has another one: every run is then converted, by
        ///     NumPy's unsafe rule. Empty for a kernel that writes the output's own.</param>
        /// <exception cref="ArgumentNullException"><paramref name="kernel"/> is null.</exception>
        /// <exception cref="InvalidOperationException"><see cref="CanRun"/> is false: a caller's mistake.</exception>
        /// <exception cref="NotSupportedException">A conversion into an output that is repeated along an axis.</exception>
        /// <remarks>
        ///     Every element is computed once and in the order of the iteration, whichever way is taken. The iterator's own position
        ///     is not moved by the runs. An exception that leaves it marks the iteration failed (<see cref="MarkFailed"/>), as in
        ///     <see cref="ForEach"/>. An output that is repeated along an axis is a reduction of the caller's own, in which one element
        ///     depends on the ones before it: that keeps a call per row.
        /// </remarks>
        internal void ForEachRun(NDInnerLoopFunc kernel, void* auxdata = null, NPTypeCode computed = NPTypeCode.Empty)
        {
            if (kernel is null)
                throw new ArgumentNullException(nameof(kernel));
            if (!CanRun)
                throw new InvalidOperationException("ForEachRun needs an unbuffered, unmasked EXTERNAL_LOOP iteration at its start.");
            if (_state->IterSize == 0 || TryRuns(kernel, auxdata, computed))
                return;
            if (computed != NPTypeCode.Empty)
                throw new NotSupportedException("An output that is repeated along an axis cannot be converted in runs.");
            ForEach(kernel, auxdata);
        }

        /// <summary>
        ///     Whether the output, the last operand, may have elements in the place of other elements of an input. An iterator made
        ///     with <c>COPY_IF_OVERLAP</c> has no such output, and its caller need not ask.
        /// </summary>
        /// <returns>False when it shares no memory with an input, or lies exactly as the input does. True as soon as the ranges the
        ///     two span meet, also where the elements lie between each other.</returns>
        internal bool OutputSharesMemory()
        {
            int nop = _state->NOp, ndim = _state->NDim, output = nop - 1;
            void** first = GetDataPtrArray();
            var (low, high) = Span(output, first);
            for (int op = 0; op < output; op++)
            {
                var (its, end) = Span(op, first);
                if (its >= high || low >= end)
                    continue;
                bool same = first[op] == first[output];
                for (int d = 0; d < ndim && same; d++)
                    same = _state->GetStride(d, op) * _state->SrcElementSizes[op] == _state->GetStride(d, output) * _state->SrcElementSizes[output];
                if (!same)
                    return true;
            }

            return false;
        }

        /// <summary>The range of memory an operand spans.</summary>
        /// <param name="op">The operand.</param>
        /// <param name="first">The operands' first elements.</param>
        /// <returns>Its lowest address and the one behind its highest.</returns>
        private (nint Low, nint High) Span(int op, void** first)
        {
            nint low = (nint)first[op], high = low + _state->SrcElementSizes[op];
            for (int d = 0; d < _state->NDim; d++)
            {
                nint reach = (nint)(_state->GetStride(d, op) * _state->SrcElementSizes[op] * (_state->Shape[d] - 1));
                if (reach < 0)
                    low += reach;
                else
                    high += reach;
            }

            return (low, high);
        }

        /// <summary>The runs of <see cref="ForEachRun"/>.</summary>
        /// <param name="kernel">The kernel.</param>
        /// <param name="auxdata">Its auxiliary data.</param>
        /// <param name="computed">The dtype it computes, or Empty.</param>
        /// <returns>False, with nothing computed, when a call per row is cheaper, or the only way.</returns>
        [SkipLocalsInit]
        private bool TryRuns(NDInnerLoopFunc kernel, void* auxdata, NPTypeCode computed)
        {
            int nop = _state->NOp, ndim = _state->NDim;
            long* shape = _state->Shape;
            long total = _state->IterSize, width = ndim > 0 ? shape[ndim - 1] : 1;
            bool converts = computed != NPTypeCode.Empty;
            if (!converts && (ndim < 2 || total / width < FewestRows))
                return false;

            // The data pointers walk source memory, so element strides scale by the source element sizes, as in ForEachRows.
            int* sizes = _state->SrcElementSizes;
            void** first = GetDataPtrArray();
            var operands = stackalloc RunOperand[nop];
            long* tables = stackalloc long[2 * ndim * nop];
            long copied = 0;
            int largest = converts ? computed.SizeOf() : 1;
            for (int op = 0; op < nop; op++, tables += 2 * ndim)
            {
                if (sizes[op] > 16 || !BitOperations.IsPow2(sizes[op]))
                    return false;   // a string: RowCopy has no element of its width
                for (int d = 0; d < ndim; d++)
                    tables[d] = _state->GetStride(d, op) * sizes[op];
                operands[op] = new RunOperand((byte*)first[op], sizes[op], ndim, shape, tables, tables + ndim);
                copied += operands[op].CopiedBytes(width);
                largest = Math.Max(largest, sizes[op]);
            }

            if (operands[nop - 1].RepeatsItself || !converts && (copied > MostCopiedPerRow || width > LongestRowBytes / largest))
                return false;

            // Whole rows, and if there is room for it whole turns of an unrolled vector loop.
            long block = RunBlockBytes / largest, turn = Turn(width);
            if (width <= block)
                block -= block % (turn <= block ? turn : width);
            block = Math.Min(block, total);

            // What the kernel computes before it is converted, on cache lines of its own like every operand's block.
            long values = converts ? (block * computed.SizeOf() + 63) & -64 : 0, bytes = values + 63;
            for (int op = 0; op < nop; op++)
                bytes += operands[op].BlockBytes(block);
            if (bytes <= RunStackBytes)
            {
                byte* memory = stackalloc byte[(int)bytes];
                Runs(kernel, auxdata, computed, operands, nop, total, block, memory, values);
                return true;
            }

            var pooled = SizeBucketedBufferPool.Take(bytes);
            try
            {
                Runs(kernel, auxdata, computed, operands, nop, total, block, (byte*)pooled, values);
            }
            finally
            {
                SizeBucketedBufferPool.Return(pooled, bytes);
            }

            return true;
        }

        /// <summary>The least common multiple of a row and 64 elements, the turn of a vector loop over the smallest ones.</summary>
        /// <param name="width">A row's elements.</param>
        /// <returns>The multiple.</returns>
        private static long Turn(long width)
        {
            long turn = 64;
            // 64 has no prime factor but 2.
            for (long rest = width; turn > 1 && (rest & 1) == 0; rest >>= 1)
                turn >>= 1;
            return turn * width;
        }

        /// <summary>Calls the kernel run by run.</summary>
        /// <param name="kernel">The kernel.</param>
        /// <param name="auxdata">Its auxiliary data.</param>
        /// <param name="computed">The dtype it computes, when the output has another one; Empty otherwise.</param>
        /// <param name="operands">The operands, the output last.</param>
        /// <param name="nop">Their number.</param>
        /// <param name="total">The elements of the iteration.</param>
        /// <param name="block">The elements of a run.</param>
        /// <param name="memory">Room for the values to convert, the operands' blocks and 63 bytes more.</param>
        /// <param name="values">The bytes of the values to convert, a multiple of 64; 0 for none.</param>
        [SkipLocalsInit]
        private void Runs(NDInnerLoopFunc kernel, void* auxdata, NPTypeCode computed, RunOperand* operands, int nop, long total, long block, byte* memory, long values)
        {
            void** at = stackalloc void*[nop];
            long* steps = stackalloc long[nop];
            memory = (byte*)(((nuint)memory + 63) & ~(nuint)63);   // a load of an aligned block crosses no cache line
            byte* unconverted = values > 0 ? memory : null;
            memory += values;
            for (int op = 0; op < nop; op++)
            {
                operands[op].Prepare(memory, block);
                memory += operands[op].BlockBytes(block);
            }

            ref var output = ref operands[nop - 1];
            steps[nop - 1] = unconverted is null ? output.Size : computed.SizeOf();
            NPTypeCode stored = _state->GetOpDType(nop - 1);
            try
            {
                for (long done = 0; done < total; done += block)
                {
                    long count = Math.Min(block, total - done);
                    for (int op = 0; op < nop - 1; op++)
                        at[op] = operands[op].Run(done, count, out steps[op]);
                    at[nop - 1] = unconverted is null ? output.Room(done) : unconverted;
                    kernel(at, steps, count, auxdata);
                    if (unconverted is not null)
                        NDIterBufferManager.CastContiguousRun(unconverted, computed, output.Room(done), stored, count);
                    output.Store(done, count);
                }

                RunCalls += (total + block - 1) / block;
            }
            catch (Exception) when (MarkFailed())   // never entered: the filter only records the failure
            {
                throw;
            }
        }
    }
}
