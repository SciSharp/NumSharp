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
// A matrix beside its transpose is apart in the worst way: the elements of one row lie a row's length from each other, each in a
// cache line of its own and, in a large matrix, on a page of its own, while the next element of that line is needed only a whole row
// later. It is the ROWS that are adjacent there, so a few of them are fetched at a time, transposed, into a PANEL, and the runs are
// read from that.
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
//
// A kernel may write several outputs (several expressions in one pass, NDExpr.Tuple.cs). Each of them is adjacent or apart for itself.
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
        internal const int LargestPattern = 4096;

        /// <summary>From this length on, a row is read where it lies, and a run that would go on into the next one is cut.</summary>
        private const int LongRowBytes = 1024;

        /// <summary>The rows a run has to span for the lines of an operand that lies in columns to be used up while it is copied
        ///     together. Where it spans fewer, more rows than that are fetched into a panel.</summary>
        private const int RowsOfALine = 8;

        /// <summary>The columns from which on a panel pays: the lines of fewer are still in the cache when the next row needs
        ///     them.</summary>
        private const int ColumnsOfAPanel = 256;

        /// <summary>The elements of the smallest iteration in which an operand can have a panel.</summary>
        internal const int LeastPanel = RowsOfALine / 2 * ColumnsOfAPanel;

        private readonly byte* _first;      // the iteration's first element
        private readonly long* _extents;    // its own axes, outermost first: two along which it steps as along one are one
        private readonly long* _steps;      // in bytes
        private readonly int _axes;
        private readonly long _period;      // the elements after which it begins again, when it repeats
        private readonly int _along;        // the axis along which its elements are adjacent, when that is not the innermost; else -1
        private readonly long _inside;      // the elements of the iteration for one step along that axis
        private byte* _block;               // the pattern, the panel, or room for one run; null while there is none
        private long _panelRows;            // the rows of a panel; 0 for none
        private long _from, _until;         // the elements of the rows the panel is for,
        private byte* _corner;              // where the first of them lies,
        private long _low, _high;           // and the columns of theirs it holds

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
        /// <param name="written">Whether its elements are written, from <see cref="Room"/>. Others are read, by <see cref="Run"/>.</param>
        internal RunOperand(byte* first, int size, int ndim, long* shape, long* steps, long* extents, bool written = false)
        {
            _first = first;
            _extents = extents;
            _steps = steps;
            _block = _corner = null;
            _period = _inside = _panelRows = _from = _until = _low = _high = 0;
            _along = -1;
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
                if (steps[0] == 0)
                {
                    long period = 1;
                    for (int d = 1; d < axes; d++)
                        period *= extents[d];
                    if (period <= LargestPattern / size)
                    {
                        _period = period;
                        Kind = RunKind.Repeating;
                        return;
                    }
                }

                if (written || Math.Abs(steps[axes - 1]) <= size)
                    return;
                long inside = extents[axes - 1];
                for (int d = axes - 2; d >= 0 && _along < 0; inside *= extents[d--])
                    if (Math.Abs(steps[d]) == size)
                        (_along, _inside) = (d, inside);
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

        /// <summary>
        ///     Whether it lies in columns and runs of a length are too short for that: they would leave most of each cache line for
        ///     later. Its rows are then fetched together, for which some of them have to be there.
        /// </summary>
        /// <param name="longest">The elements of the longest run.</param>
        /// <returns>True for an operand that <see cref="Prepare"/> gives a panel, and <see cref="Reach"/> an end.</returns>
        internal readonly bool UsesPanel(long longest)
            => _along >= 0 && _extents[_along] >= RowsOfALine / 2 && _inside >= ColumnsOfAPanel && _inside * RowsOfALine > longest;

        /// <summary>The rows of a panel: as many as leave it within a quarter of a megabyte, of 32 and 16.</summary>
        private readonly long RowsOfAPanel => Math.Min(_extents[_along], _inside * Size <= 8192 ? 32 : 16);

        /// <summary>The memory its runs need, in bytes.</summary>
        /// <param name="longest">The elements of the longest run.</param>
        /// <returns>0 for one that is used where it lies, else a multiple of 32, the space <see cref="RowCopy"/> writes past a
        ///     block's end among it.</returns>
        internal readonly long BlockBytes(long longest)
        {
            if (Kind is RunKind.Adjacent or RunKind.OneValue)
                return 0;
            if (UsesPanel(longest))
                return (RowsOfAPanel * _inside * Size + 63) & -64;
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
            _panelRows = UsesPanel(longest) ? RowsOfAPanel : 0;
            _from = _until = _low = _high = 0;
            if (Kind != RunKind.Repeating)
                return;
            Move(0, _period, memory, outwards: false);   // once through, from the first element on
            RowCopy.Repeat(memory, _period * Size, longest / _period + 2);
        }

        /// <summary>
        ///     How far a run should go: to the end of a row that is long enough to be read where it lies, and to the end of the rows
        ///     that are in the panel, where it must.
        /// </summary>
        /// <param name="start">The first element's place in the iteration.</param>
        /// <returns>The elements up to there; as many as there can be for any other operand.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal long Reach(long start) => Kind != RunKind.Apart ? long.MaxValue : ReachApart(start);

        /// <summary><see cref="Reach"/> of an operand whose elements lie apart.</summary>
        /// <param name="start">The first element's place in the iteration.</param>
        /// <returns>The elements up to there.</returns>
        private long ReachApart(long start)
        {
            if (_panelRows > 0)
            {
                if (start < _from || start >= _until)
                    Turn(start);
                return _until - start;
            }

            long width = _extents[_axes - 1], step = _steps[_axes - 1];
            return (step == Size || step == 0) && width >= LongRowBytes / Size ? width - start % width : long.MaxValue;
        }

        /// <summary>A run of its elements.</summary>
        /// <param name="start">The first element's place in the iteration.</param>
        /// <param name="count">The elements, at least 1, at most the longest run <see cref="Prepare"/> was told of and at most what
        ///     <see cref="Reach"/> says.</param>
        /// <param name="step">Receives the bytes from one to the next: an element's, or 0 for one value.</param>
        /// <returns>The address of the first. The elements are only to be read, and those in the block stay until the next run is
        ///     asked for.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal byte* Run(long start, long count, out long step)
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
        private byte* Together(long start, long count, out long step)
        {
            if (_panelRows > 0)
            {
                step = Size;
                return FromPanel(start, count);
            }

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

        /// <summary>Turns the panel to the rows around an element. None of them is fetched yet.</summary>
        /// <param name="start">The element's place in the iteration.</param>
        private void Turn(long start)
        {
            long all = _extents[_along] * _inside, outside = start / all, row = (start - outside * all) / _inside / _panelRows * _panelRows;
            _from = outside * all + row * _inside;
            _until = _from + Math.Min(_panelRows, _extents[_along] - row) * _inside;
            _low = _high = 0;
            _corner = _first + row * _steps[_along];
            for (int d = _along - 1; d >= 0; d--)
            {
                long next = outside / _extents[d];
                _corner += (outside - next * _extents[d]) * _steps[d];
                outside = next;
            }
        }

        /// <summary>A run of the panel's rows.</summary>
        /// <param name="start">The first element's place in the iteration.</param>
        /// <param name="count">The number of elements, none behind the panel's rows.</param>
        /// <returns>The address of the first in the panel.</returns>
        /// <remarks>Fetched is what is asked for, and what has been fetched stays: a reader may go along the rows, or take a few
        ///     columns of one after the other and then the next few.</remarks>
        private byte* FromPanel(long start, long count)
        {
            if (start < _from || start >= _until)
                Turn(start);
            long column = (start - _from) % _inside, low = column & -64, high = Math.Min(_inside, (column + count + 63) & -64);
            if (column + count > _inside)
                (low, high) = (0, _inside);   // into the next row
            if (_low == _high || high < _low || low > _high)
            {
                Fetch(low, high);
                (_low, _high) = (low, high);
            }
            else
            {
                if (low < _low)
                {
                    Fetch(low, _low);
                    _low = low;
                }

                if (high > _high)
                {
                    Fetch(_high, high);
                    _high = high;
                }
            }

            return _block + (start - _from) * Size;
        }

        /// <summary>Fetches some columns of the panel's rows.</summary>
        /// <param name="low">The first column, counted over all axes inside the one the rows follow each other along.</param>
        /// <param name="high">The one behind the last.</param>
        private readonly void Fetch(long low, long high)
        {
            int inner = _axes - 1;
            long columns = _extents[inner], rows = (_until - _from) / _inside;
            while (low < high)
            {
                long outside = low / columns, column = low - outside * columns, some = Math.Min(high - low, columns - column);
                byte* first = _corner + column * _steps[inner];
                for (int d = inner - 1; d > _along; d--)
                {
                    long next = outside / _extents[d];
                    first += (outside - next * _extents[d]) * _steps[d];
                    outside = next;
                }

                RowCopy.FromColumns(_block + low * Size, _inside * Size, first, Size, some, _steps[inner], rows, _steps[_along]);
                low += some;
            }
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

        /// <summary>Stores those elements of a run that a mask selects. The others are not touched.</summary>
        /// <param name="start">The first element's place in the iteration.</param>
        /// <param name="count">The number of elements, at least 1.</param>
        /// <param name="from">Their values, side by side.</param>
        /// <param name="mask">Their mask, side by side.</param>
        /// <param name="packed">Whether <paramref name="from"/> has the selected elements' values only; one for each element
        ///     otherwise.</param>
        [SkipLocalsInit]
        internal readonly void StoreSelected(long start, long count, byte* from, byte* mask, bool packed)
        {
            if (Kind == RunKind.Adjacent)
            {
                if (packed)
                    SelectedElements.Unpack(_first + start * Size, from, Size, mask, count);
                else
                    SelectedElements.Store(_first + start * Size, from, Size, mask, count);
                return;
            }

            int inner = _axes - 1;
            long* at = stackalloc long[_axes];
            byte* element = Place(start, at);
            while (true)
            {
                long some = Math.Min(_extents[inner] - at[inner], count);
                from += SelectedElements.StoreApart(element, _steps[inner], from, Size, mask, some, packed) * Size;
                count -= some;
                if (count == 0)
                    return;
                mask += some;
                element = NextRow(element, at, 1);
            }
        }

        /// <summary>What <see cref="StoreSelected"/> takes for a run.</summary>
        /// <param name="count">The number of elements.</param>
        /// <param name="selected">How many of them are selected.</param>
        /// <param name="mixed">How many groups of 32 are partly selected (<see cref="SelectedElements.Count"/>).</param>
        /// <param name="packed">Whether there are values for the selected elements only.</param>
        /// <returns>Picoseconds, the order of magnitude.</returns>
        internal readonly long StoreCost(long count, long selected, long mixed, bool packed)
            => Kind != RunKind.Adjacent ? SelectedElements.OneByOne(count, selected)
                : packed ? SelectedElements.UnpackCost(Size, count, selected)
                : SelectedElements.StoreCost(Size, count, selected, mixed);

        /// <summary>Finds an element.</summary>
        /// <param name="start">Its place in the iteration.</param>
        /// <param name="at">Receives its position along each axis.</param>
        /// <returns>Its address.</returns>
        private readonly byte* Place(long start, long* at)
        {
            byte* element = _first;
            for (int d = _axes - 1; d >= 0; d--)
            {
                long next = d == 0 ? 0 : start / _extents[d];
                at[d] = start - next * _extents[d];
                element += at[d] * _steps[d];
                start = next;
            }

            return element;
        }

        /// <summary>Goes to the beginning of a row further on, over the ends of the axes that are completed on the way.</summary>
        /// <param name="element">Where one is.</param>
        /// <param name="at">The position along each axis; receives the new one.</param>
        /// <param name="rows">How many rows further: at most as many as there are along the axis outside the rows.</param>
        /// <returns>The address of the row's first element. There must be such a row.</returns>
        private readonly byte* NextRow(byte* element, long* at, long rows)
        {
            int inner = _axes - 1;
            element += rows * _steps[inner - 1] - at[inner] * _steps[inner];
            at[inner] = 0;
            at[inner - 1] += rows;
            for (int d = inner - 1; d > 0 && at[d] == _extents[d]; d--)
            {
                element += _steps[d - 1] - _extents[d] * _steps[d];
                at[d] = 0;
                at[d - 1]++;
            }

            return element;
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
            byte* element = Place(start, at);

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

                dense += some * rows * Size;
                element = NextRow(element, at, rows);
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

        /// <summary>The rows that are worth the blocks and the patterns, which take some 80 ns to set up. A panel is worth it for
        ///     fewer: eight rows of 100,000 float32 beside eight columns take 270 us with one and 470 without.</summary>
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
        /// <param name="kernel">The kernel. The last operand is its output, or the last few, and the value of each element of those
        ///     must depend on the same element of the others alone: the runs cross the ends of the rows.</param>
        /// <param name="auxdata">Passed to every call unchanged.</param>
        /// <param name="computed">The dtype the kernel computes, when the output has another one: every run is then converted, by
        ///     NumPy's unsafe rule. Empty for a kernel that writes the output's own.</param>
        /// <param name="outputs">How many of the last operands it writes. One may lie exactly where an input does, when the kernel
        ///     reads an element of that before it writes it.</param>
        /// <exception cref="ArgumentNullException"><paramref name="kernel"/> is null.</exception>
        /// <exception cref="InvalidOperationException"><see cref="CanRun"/> is false: a caller's mistake.</exception>
        /// <exception cref="NotSupportedException">A conversion into an output that is repeated along an axis, or into one of
        ///     several.</exception>
        /// <remarks>
        ///     Every element is computed once and in the order of the iteration, whichever way is taken. The iterator's own position
        ///     is not moved by the runs. An exception that leaves it marks the iteration failed (<see cref="MarkFailed"/>), as in
        ///     <see cref="ForEach"/>. An output that is repeated along an axis is a reduction of the caller's own, in which one element
        ///     depends on the ones before it: that keeps a call per row.
        /// </remarks>
        internal void ForEachRun(NDInnerLoopFunc kernel, void* auxdata = null, NPTypeCode computed = NPTypeCode.Empty, int outputs = 1)
        {
            if (kernel is null)
                throw new ArgumentNullException(nameof(kernel));
            if (!CanRun)
                throw new InvalidOperationException("ForEachRun needs an unbuffered, unmasked EXTERNAL_LOOP iteration at its start.");
            if (computed != NPTypeCode.Empty && outputs > 1)
                throw new NotSupportedException("One of several outputs cannot be converted in runs.");
            if (_state->IterSize == 0 || TryRuns(kernel, auxdata, computed, outputs))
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
        /// <param name="outputs">How many of the last operands it writes.</param>
        /// <returns>False, with nothing computed, when a call per row is cheaper, or the only way.</returns>
        [SkipLocalsInit]
        private bool TryRuns(NDInnerLoopFunc kernel, void* auxdata, NPTypeCode computed, int outputs)
        {
            int nop = _state->NOp, ndim = _state->NDim;
            long total = _state->IterSize, width = ndim > 0 ? _state->Shape[ndim - 1] : 1;
            bool converts = computed != NPTypeCode.Empty;
            bool few = total / width < FewestRows;
            if (!converts && (ndim < 2 || few && total < RunOperand.LeastPanel))
                return false;

            var operands = stackalloc RunOperand[nop];
            long* tables = stackalloc long[2 * ndim * nop];
            if (!DescribeRuns(operands, tables, nop - outputs, outputs, out int largest))
                return false;
            if (converts)
                largest = Math.Max(largest, computed.SizeOf());
            long block = BlockOf(width, total, largest), copied = 0;
            bool panels = false, repeats = false;
            for (int op = 0; op < nop; op++)
            {
                copied += operands[op].CopiedBytes(width);
                panels |= operands[op].UsesPanel(block);   // never an output
                repeats |= op >= nop - outputs && operands[op].RepeatsItself;
            }

            if (repeats || !converts && !panels && (few || copied > MostCopiedPerRow || width > LongestRowBytes / largest))
                return false;

            // What the kernel computes before it is converted, on cache lines of its own like every operand's block.
            long values = converts ? (block * computed.SizeOf() + 63) & -64 : 0, bytes = values + 63;
            for (int op = 0; op < nop; op++)
                bytes += operands[op].BlockBytes(block);
            if (bytes <= RunStackBytes)
            {
                byte* memory = stackalloc byte[(int)bytes];
                Runs(kernel, auxdata, computed, operands, nop, outputs, total, block, width > block ? width : total, memory, values);
                return true;
            }

            var pooled = SizeBucketedBufferPool.Take(bytes);
            try
            {
                Runs(kernel, auxdata, computed, operands, nop, outputs, total, block, width > block ? width : total, (byte*)pooled, values);
            }
            finally
            {
                SizeBucketedBufferPool.Return(pooled, bytes);
            }

            return true;
        }

        /// <summary>Looks at every operand along the order of the iteration.</summary>
        /// <param name="operands">Receives them.</param>
        /// <param name="tables">Room for two numbers per operand and axis, which lives as long as <paramref name="operands"/>.</param>
        /// <param name="output">The first operand that is written.</param>
        /// <param name="outputs">How many are, one behind the other.</param>
        /// <param name="largest">Receives the bytes of the largest element.</param>
        /// <returns>False when one has elements of a width that <see cref="RowCopy"/> does not know: a string.</returns>
        private bool DescribeRuns(RunOperand* operands, long* tables, int output, int outputs, out int largest)
        {
            int nop = _state->NOp, ndim = _state->NDim;
            // The data pointers walk source memory, so element strides scale by the source element sizes, as in ForEachRows.
            int* sizes = _state->SrcElementSizes;
            void** first = GetDataPtrArray();
            largest = 1;
            for (int op = 0; op < nop; op++, tables += 2 * ndim)
            {
                if (sizes[op] > 16 || !BitOperations.IsPow2(sizes[op]))
                    return false;
                for (int d = 0; d < ndim; d++)
                    tables[d] = _state->GetStride(d, op) * sizes[op];
                operands[op] = new RunOperand((byte*)first[op], sizes[op], ndim, _state->Shape, tables, tables + ndim, written: op >= output && op < output + outputs);
                largest = Math.Max(largest, sizes[op]);
            }

            return true;
        }

        /// <summary>The elements of a run: whole rows, and if there is room for it whole turns of an unrolled vector loop. A longer row is
        ///     cut into even pieces.</summary>
        /// <param name="width">A row's elements.</param>
        /// <param name="total">The iteration's.</param>
        /// <param name="largest">The bytes of the largest element.</param>
        /// <returns>The number, at most <paramref name="total"/>.</returns>
        private static long BlockOf(long width, long total, int largest)
        {
            long block = RunBlockBytes / largest, turn = WholeTurns(width);
            if (width <= block)
                block -= block % (turn <= block ? turn : width);
            else
                block = Math.Min(block, (width / ((width + block - 1) / block) + 63) & -64);
            return Math.Min(block, total);
        }

        /// <summary>The least common multiple of a row and 64 elements, the turn of a vector loop over the smallest ones.</summary>
        /// <param name="width">A row's elements.</param>
        /// <returns>The multiple.</returns>
        private static long WholeTurns(long width)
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
        /// <param name="operands">The operands, the outputs last.</param>
        /// <param name="nop">Their number.</param>
        /// <param name="outputs">The number of the outputs; one when it is converted.</param>
        /// <param name="total">The elements of the iteration.</param>
        /// <param name="block">The elements of the longest run.</param>
        /// <param name="ends">The elements after which a run ends in any case, so that it lies within one long row.</param>
        /// <param name="memory">Room for the values to convert, the operands' blocks and 63 bytes more.</param>
        /// <param name="values">The bytes of the values to convert, a multiple of 64; 0 for none.</param>
        [SkipLocalsInit]
        private void Runs(NDInnerLoopFunc kernel, void* auxdata, NPTypeCode computed, RunOperand* operands, int nop, int outputs, long total, long block, long ends, byte* memory, long values)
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

            int inputs = nop - outputs;
            for (int op = inputs; op < nop; op++)
                steps[op] = unconverted is null ? operands[op].Size : computed.SizeOf();
            NPTypeCode stored = _state->GetOpDType(nop - 1);
            long calls = 0;
            try
            {
                for (long done = 0, count; done < total; done += count, calls++)
                {
                    count = Math.Min(block, ends - done % ends);
                    for (int op = 0; op < inputs; op++)
                        count = Math.Min(count, operands[op].Reach(done));
                    for (int op = 0; op < inputs; op++)
                        at[op] = operands[op].Run(done, count, out steps[op]);
                    for (int op = inputs; op < nop; op++)
                        at[op] = unconverted is null ? operands[op].Room(done) : unconverted;
                    kernel(at, steps, count, auxdata);
                    if (unconverted is not null)
                        NDIterBufferManager.CastContiguousRun(unconverted, computed, operands[inputs].Room(done), stored, count);
                    for (int op = inputs; op < nop; op++)
                        operands[op].Store(done, count);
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
