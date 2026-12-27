using System;
using System.Runtime.CompilerServices;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Kernels;
using NumSharp.Backends.Unmanaged.Pooling;

// =============================================================================
// DefaultEngine.Evaluate.Stream.Child.cs — the array a streamed reduction reduces, and any run of it
// =============================================================================
//
// np.sum((points - center) ** 2) is three statements to NumPy, and the last one reduces an array. That array is dense, its axes in
// the order the statements before it chose (DefaultEngine.Evaluate.Layouts.cs), and the reduction walks it as it lies in memory:
// which element is added to which follows from its dimensions and that order alone (StreamedArray). So it need not be written. Its
// elements can be computed a few thousand at a time, in the order in which they would lie, and be reduced while they are in the
// first-level cache (NDExprChildStream).
//
// Where the operands lie does not matter for that. Usually they are dense in the same order, and a run of the array is computed from
// runs of the operands. A row beside a matrix, three of six columns, a matrix beside its transpose: each operand hands out its
// elements in the array's order by itself (RunOperand, NDIter.Execution.Runs.cs), copied together where they lie apart.
//
// One array is not made by a statement: an operand itself, or a view of one (np.real). NumPy reduces that where it lies, in loops
// that follow its strides, and it streams only if the operand is dense. (Which of several NaN or zeros np.max gives depends on
// whether its loop steps over one number or two, so it does not stream np.real of complex numbers at all.)
// =============================================================================

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        /// <summary>
        ///     The array NumPy's statements would leave for a reduction, described and not written.
        /// </summary>
        /// <param name="Dims">Its dimensions.</param>
        /// <param name="Order">Its axes as they lie in memory, outermost first; null for row-major order.</param>
        /// <param name="InPlace">Whether every operand is dense in that order, so that a run of the array is computed from one run of
        ///     each.</param>
        private readonly record struct StreamedArray(long[] Dims, int[] Order, bool InPlace)
        {
            /// <summary>Its elements.</summary>
            internal long Size
            {
                get
                {
                    long size = 1;
                    foreach (long extent in Dims)
                        size *= extent;
                    return size;
                }
            }

            /// <summary>The axis at a place in memory order.</summary>
            /// <param name="place">The place, 0 for the outermost.</param>
            /// <returns>The logical axis.</returns>
            internal int AxisAt(int place) => Order is null ? place : Order[place];

            /// <summary>The array as three axes in memory: those outside one, that one, and those inside it.</summary>
            /// <param name="axis">The logical axis.</param>
            /// <returns>Their extents.</returns>
            internal (long Outer, long Length, long Inner) Around(int axis)
            {
                long outer = 1, inner = 1;
                bool passed = false;
                for (int place = 0; place < Dims.Length; place++)
                {
                    int at = AxisAt(place);
                    if (at == axis)
                        passed = true;
                    else if (passed)
                        inner *= Dims[at];
                    else
                        outer *= Dims[at];
                }

                return (outer, Dims[axis], inner);
            }

            /// <summary>
            ///     The shape and the strides of NumPy's reduction of the array: dense, the axes in their order without the reduced one,
            ///     which stays with extent 1 at its place in memory under <paramref name="keepdims"/>.
            /// </summary>
            /// <param name="axis">The reduced axis, or null for all.</param>
            /// <param name="keepdims">Whether reduced axes stay.</param>
            /// <returns>The layout, which every streamed reduction writes its results in.</returns>
            /// <remarks>Probed (NumPy 2.4.2): <c>np.sum(t, axis=0, keepdims=True)</c> of a (3, 4, 2) transpose with element strides
            ///     (4, 1, 12) has strides (32, 8, 32) bytes; a row-major (3, 4) along axis 1 (8, 8), a column-major one (8,
            ///     24). The axes with more than one element follow each other as in the array, which is the order the streams write
            ///     the results in.</remarks>
            internal Shape Reduced(int? axis, bool keepdims)
            {
                int nd = Dims.Length;
                if (axis is not { } reduced)
                {
                    if (!keepdims)
                        return Shape.NewScalar();
                    var ones = new long[nd];
                    Array.Fill(ones, 1);
                    return new Shape(ones, copy: false);
                }

                if (nd == 1 && !keepdims)
                    return Shape.NewScalar();
                var dims = new long[keepdims ? nd : nd - 1];
                if (Order is not null && Array.IndexOf(Dims, 1L) >= 0)
                {
                    // An axis of one element has no say where NumPy's iterator orders the axes, so it need not stay at its place in
                    // the array: the sum of a column-major (1, 5, 6) along its second axis is row-major.
                    for (int d = 0; d < nd; d++)
                        if (keepdims)
                            dims[d] = d == reduced ? 1 : Dims[d];
                        else if (d != reduced)
                            dims[d < reduced ? d : d - 1] = Dims[d];
                    return Shape.ReductionOutputShape(dims, DenseInOrder(Dims, Order), reduced);
                }

                var strides = new long[dims.Length];
                long stride = 1;
                for (int place = nd - 1; place >= 0; place--)
                {
                    int at = AxisAt(place);
                    if (at == reduced)
                    {
                        if (keepdims)
                            (dims[at], strides[at]) = (1, stride);
                        continue;
                    }

                    int to = keepdims || at < reduced ? at : at - 1;
                    (dims[to], strides[to]) = (Dims[at], stride);
                    stride *= Dims[at];
                }

                return new Shape(dims, strides, copy: false);
            }
        }

        /// <summary>
        ///     Describes the array a reduction's child would be written into, if it can be streamed.
        /// </summary>
        /// <param name="child">The child's elementwise program.</param>
        /// <param name="inputs">Every input of the call.</param>
        /// <param name="ops">The child's iterator operands, 0-d ones excluded.</param>
        /// <param name="array">Receives the description.</param>
        /// <returns>False when it has to be written: the program has no kernel (statements), it reads no array or too many, the
        ///     operands do not broadcast (the statement says so in NumPy's words), the test hook says so, or it is an operand that is
        ///     not dense.</returns>
        private static bool TryDescribe(NDExprProgram child, NDArray[] inputs, NDArray[] ops, out StreamedArray array)
        {
            array = default;
            if (NDExpr.DisableStreamingReduce || child?.Kernel is null || ops.Length == 0 || ops.Length > EvaluateStreamMaxOperands)
                return false;

            bool one = AllSameDims(ops), rowMajor = one;
            for (int j = 0; j < ops.Length && rowMajor; j++)
                rowMajor = ops[j].Shape.IsContiguous && !ops[j].Shape.IsBroadcasted;
            if (rowMajor)
            {
                // The usual call. np.select and np.imag make a row-major array as well.
                array = new StreamedArray(ops[0].Shape.dimensions, null, true);
                return true;
            }

            long[] dims = ops[0].Shape.dimensions;
            if (!one && !TryBroadcastInputDims(ops, out dims))
                return false;
            bool dense = one && IsSharedDensePermutation(ops);
            if (!dense && child.Layouts.LiesInAnInput)
                return false;

            int[] order = NumPyMemoryOrder(child, inputs, ops, null, new Shape(dims, copy: false));
            array = new StreamedArray(dims, order, dense && child.Layouts.KeepOneOrder);
            return true;
        }

        /// <summary>
        ///     Computes any run of a <see cref="StreamedArray"/>: the child's elementwise kernel over the operands in the array's order,
        ///     with everything that takes, and the pairwise folds a sum reduces each block with.
        /// </summary>
        /// <remarks>
        ///     Its tables, parameters, scratch and, as far as they fit, the operands' blocks are the stack memory of the method that made
        ///     it (<see cref="StackBytes"/>), so it is a <c>ref struct</c> and never outlives that frame. What does not fit comes from the
        ///     pool, so the method disposes it, in a <c>finally</c>: a kernel may throw.
        /// </remarks>
        private unsafe ref struct NDExprChildStream
        {
            /// <summary>The most stack a stream asks for: the blocks of three operands beside its own scratch.</summary>
            private const int MostStackBytes = 65536;

            private readonly NDInnerLoopFunc _kernel;
            private readonly int _nop;
            private readonly RunOperand* _operands;
            private readonly void** _at;         // the kernel's pointers: one per operand, then the output's
            private readonly long* _steps;       // and its byte strides
            private readonly void* _parameters;  // the hoisted 0-d operands and literals, slot 0 onward; null for none
            private readonly int _size;          // an element of the array, in bytes
            private readonly long _longest;      // the elements the operands' blocks hold
            private readonly IntPtr _rented;     // the pool's memory; zero for none
            private readonly long _rentedBytes;

            /// <summary>A block of <see cref="EvaluateStreamScratchBytes"/> on a cache line, for the elements that are being
            ///     reduced.</summary>
            internal readonly byte* Scratch;

            /// <summary>The elements that fit into <see cref="Scratch"/>.</summary>
            internal readonly long Block;

            /// <summary>The float64 pairwise fold (null unless the child is float64 and a sum is streamed).</summary>
            internal PairwiseFoldDouble FoldDouble;

            /// <summary>The float32 pairwise fold (null unless the child is float32 and a sum is streamed).</summary>
            internal PairwiseFoldSingle FoldSingle;

            /// <summary>The complex128 pairwise fold (null unless the child is complex128 and a sum is streamed).</summary>
            internal PairwiseFoldComplex FoldComplex;

            /// <summary>The stack memory a stream wants.</summary>
            /// <param name="child">The child's program.</param>
            /// <param name="ops">Its iterator operands.</param>
            /// <param name="array">The array it computes.</param>
            /// <returns>The bytes, for the caller's <c>stackalloc</c>.</returns>
            internal static int StackBytes(NDExprProgram child, NDArray[] ops, in StreamedArray array)
            {
                int nd = array.Dims.Length, nop = ops.Length;
                long bytes = nop * (long)sizeof(RunOperand) + (nd + 2L * nd * nop + 2 * (nop + 1)) * sizeof(long) + (long)NDExprParamPlan.SlotBytes * child.AuxSlots
                    + 63 + EvaluateStreamScratchBytes;
                if (!array.InPlace)
                    bytes = Math.Max(bytes, Math.Min(MostStackBytes, bytes + nop * (EvaluateStreamScratchBytes + 2L * RunOperand.LargestPattern + 64)));
                return checked((int)bytes);
            }

            /// <summary>Binds the child to its operands.</summary>
            /// <param name="child">The child's program.</param>
            /// <param name="inputs">Every input of the call, for the parameters.</param>
            /// <param name="ops">The child's iterator operands.</param>
            /// <param name="array">The array it computes.</param>
            /// <param name="memory">Stack memory of the method that will use the stream; it need not be cleared.</param>
            /// <param name="bytes">Its size, from <see cref="StackBytes"/>.</param>
            /// <exception cref="OverflowException">A literal does not fit the dtype it is brought in.</exception>
            internal NDExprChildStream(NDExprProgram child, NDArray[] inputs, NDArray[] ops, in StreamedArray array, byte* memory, int bytes)
            {
                byte* end = memory + bytes;
                int nd = array.Dims.Length;
                _kernel = child.Kernel;
                _nop = ops.Length;
                _size = child.ResultType.SizeOf();
                _operands = (RunOperand*)memory;
                long* table = (long*)(_operands + _nop), extents = table;
                for (int d = 0; d < nd; d++)
                    extents[d] = array.Dims[array.AxisAt(d)];
                table += nd;
                _at = (void**)table;
                _steps = table + _nop + 1;
                table = _steps + _nop + 1;

                bool inPlace = true;
                int largest = 1;
                for (int j = 0; j < _nop; j++, table += 2 * nd)
                {
                    var shape = ops[j].Shape;
                    int size = ops[j].typecode.SizeOf(), missing = nd - shape.NDim;
                    for (int d = 0; d < nd; d++)
                    {
                        // An axis the operand does not have, or has one element along, is one it is repeated along.
                        int axis = array.AxisAt(d) - missing;
                        table[d] = axis < 0 || shape.dimensions[axis] == 1 ? 0 : shape.strides[axis] * size;
                    }

                    // Logical element 0: a contiguous slice has its own address, a strided one its parent's and an offset.
                    _operands[j] = new RunOperand((byte*)ops[j].Address + shape.offset * size, size, nd, extents, table, table + nd);
                    _steps[j] = _operands[j].Kind == RunKind.OneValue ? 0 : size;
                    if (_operands[j].Kind is RunKind.Apart or RunKind.Repeating)
                    {
                        inPlace = false;
                        largest = Math.Max(largest, size);
                    }
                }

                _steps[_nop] = _size;
                memory = (byte*)table;
                if (child.AuxSlots > 0)
                {
                    // The child is an elementwise program: its parameters begin at slot 0, not behind an accumulator.
                    _parameters = memory;
                    child.PackParams(inputs, memory);
                    memory += NDExprParamPlan.SlotBytes * child.AuxSlots;
                }

                Scratch = OnCacheLine(memory);
                Block = EvaluateStreamScratchBytes / _size;
                _longest = long.MaxValue;
                if (inPlace)
                    return;

                _longest = Math.Min(array.Size, Math.Min(Block, EvaluateStreamScratchBytes / largest));
                memory = Scratch + EvaluateStreamScratchBytes;
                long blocks = 0;
                for (int j = 0; j < _nop; j++)
                    blocks += _operands[j].BlockBytes(_longest);
                if (blocks > end - memory)
                {
                    _rentedBytes = blocks;
                    _rented = SizeBucketedBufferPool.Take(blocks);
                    memory = (byte*)_rented;
                }

                for (int j = 0; j < _nop; j++)
                {
                    _operands[j].Prepare(memory, _longest);
                    memory += _operands[j].BlockBytes(_longest);
                }
            }

            /// <summary>Gives back what the pool lent. The stream is not to be used afterwards.</summary>
            internal readonly void Dispose()
            {
                if (_rented != IntPtr.Zero)
                    SizeBucketedBufferPool.Return(_rented, _rentedBytes);
            }

            /// <summary>
            ///     Computes the elements <c>[start, start + count)</c> of the array, counted as they would lie in memory.
            /// </summary>
            /// <param name="start">The first.</param>
            /// <param name="count">Their number, at least 1. Any number: what the operands' blocks do not hold is computed in
            ///     pieces.</param>
            /// <param name="dst">Where they go, side by side.</param>
            /// <exception cref="Exception">Whatever the child's kernel raises: a delegate's exception, a negative integer
            ///     power.</exception>
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            internal readonly void Produce(long start, long count, byte* dst)
            {
                if (_longest != long.MaxValue)
                {
                    ProducePieces(start, count, dst);
                    return;
                }

                for (int j = 0; j < _nop; j++)
                    _at[j] = _operands[j].Run(start, count, out _);
                _at[_nop] = dst;
                _kernel(_at, _steps, count, _parameters);
            }

            /// <summary><see cref="Produce"/> over operands that lie in another way than the array.</summary>
            /// <param name="start">The first element.</param>
            /// <param name="count">Their number.</param>
            /// <param name="dst">Where they go.</param>
            [MethodImpl(MethodImplOptions.AggressiveOptimization)]
            private readonly void ProducePieces(long start, long count, byte* dst)
            {
                while (count > 0)
                {
                    long some = Math.Min(count, _longest);
                    for (int j = 0; j < _nop; j++)
                        some = Math.Min(some, _operands[j].Reach(start));
                    for (int j = 0; j < _nop; j++)
                        _at[j] = _operands[j].Run(start, some, out _steps[j]);
                    _at[_nop] = dst;
                    _kernel(_at, _steps, some, _parameters);
                    start += some;
                    count -= some;
                    dst += some * _size;
                }
            }
        }
    }
}
