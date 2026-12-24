using System;
using System.Collections.Generic;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Kernels;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        // =============================================================================
        // The loop of a scan (NDExpr.Recurrences.cs): y[i] = body(y[i - 1], x[i], ...)
        // =============================================================================
        //
        // Along the axis every element waits for the one before it. The rows that are scanned side by side do not wait for each other.
        // So there are two ways to go, and each element is computed once and has the same bits either way:
        //
        //   A ROW AT A TIME. The kernel goes along the axis, one element after another, and keeps the last result in a register
        //     (FusedLoopSource.Carried). Where the elements of a row do not lie side by side, the rows are cut into stretches, or every
        //     row would fetch again the lines of memory that the one beside it has used.
        //   A STEP AT A TIME. The elements of one step depend on nothing in it, so the ordinary kernel computes them, in vectors
        //     where it can, and reads the step before from the result. A wide step is cut into tiles that stay in the first-level
        //     cache from one step to the next.
        //
        // Along the last axis of a row-major array it is rows; along another one it is steps, unless they are a few elements wide.
        // Without an axis all elements are one row, through as many rows of memory as there are.
        // =============================================================================

        /// <summary>The elements of a step that are worth a call of the kernel. Fewer are computed row by row.</summary>
        private const int FewestInStep = 8;

        /// <summary>What a tile of a step, or a stretch of all rows, may take with everything that is read and written: half of the
        ///     first-level cache.</summary>
        private const int ScanBlockBytes = 24576;

        /// <summary>
        /// Where the operands of a scan's kernel lie.
        /// </summary>
        private sealed unsafe class ScanOperands
        {
            /// <summary>The extents of the axes; 1 for one that <see cref="Merge"/> has made a part of another.</summary>
            internal readonly long[] Extents;

            /// <summary>The kernel's operands, the result behind them.</summary>
            internal readonly int Count;

            /// <summary>Which of them is the element before.</summary>
            internal readonly int Carried;

            /// <summary>The bytes of an element of the result.</summary>
            internal readonly int Size;

            /// <summary>Whether the rows of memory are one row of the scan.</summary>
            internal readonly bool IsFlat;

            /// <summary>Per operand its first element; of <see cref="Carried"/> init's.</summary>
            internal readonly byte*[] First;

            /// <summary>Per axis and operand the bytes from an element to the next, <see cref="Count"/> of them for each axis; of
            ///     <see cref="Carried"/> init's.</summary>
            private readonly long[] _steps;

            /// <summary>The bytes of an element of everything that is read and written, less <see cref="Carried"/>.</summary>
            internal readonly int StreamBytes;

            /// <summary>Lists the operands.</summary>
            /// <param name="whole">The shape that is computed.</param>
            /// <param name="operands">The kernel's operands.</param>
            /// <param name="carried">Which of them is the element before; what stands there is not looked at.</param>
            /// <param name="init">Init's first element.</param>
            /// <param name="initSteps">Init's bytes from an element to the next, per axis of <paramref name="whole"/>.</param>
            /// <param name="result">The result, of that shape or a row of all its elements.</param>
            /// <param name="isFlat">Whether it is such a row.</param>
            internal ScanOperands(in Shape whole, NDArray[] operands, int carried, byte* init, long[] initSteps, NDArray result, bool isFlat)
            {
                Extents = (long[])whole.dimensions.Clone();   // a shape's own are never written
                Count = operands.Length + 1;
                Carried = carried;
                Size = result.typecode.SizeOf();
                IsFlat = isFlat;
                First = new byte*[Count];
                int nd = Extents.Length;
                _steps = new long[nd * Count];
                for (int k = 0; k < Count; k++)
                {
                    if (k == carried)
                    {
                        First[k] = init;
                        for (int d = 0; d < nd; d++)
                            _steps[d * Count + k] = initSteps[d];
                        continue;
                    }

                    var array = k == Count - 1 ? result : operands[k];
                    int size = array.typecode.SizeOf();
                    StreamBytes += size;
                    First[k] = (byte*)array.Address + array.Shape.offset * size;
                    long all = size;
                    for (int d = nd - 1; d >= 0; d--)
                    {
                        // A row of all elements has them in row-major order. An operand that has not the axis, or one element on it,
                        // stands still there.
                        int own = d - (nd - array.ndim);
                        _steps[d * Count + k] = isFlat && k == Count - 1 ? all
                            : own < 0 || array.Shape.dimensions[own] == 1 ? 0
                            : array.Shape.strides[own] * size;
                        all *= Extents[d];
                    }
                }
            }

            /// <summary>Makes one axis of two along which every operand goes on where the other ends.</summary>
            /// <param name="outer">The axis whose elements lie further apart. It has one element then.</param>
            /// <param name="inner">The other one, which gets its elements.</param>
            /// <returns>False when some operand does not go on there; nothing has changed then.</returns>
            internal bool Merge(int outer, int inner)
            {
                for (int k = 0; k < Count; k++)
                    if (Step(outer, k) != Step(inner, k) * Extents[inner])
                        return false;
                Extents[inner] *= Extents[outer];
                Extents[outer] = 1;
                return true;
            }

            /// <summary>The bytes from one element of an operand to the next along an axis.</summary>
            /// <param name="axis">The axis.</param>
            /// <param name="operand">The operand.</param>
            /// <returns>The bytes, negative for a reversed axis.</returns>
            internal long Step(int axis, int operand) => _steps[axis * Count + operand];

            /// <summary>
            /// Calls a kernel along one axis at every place of the others.
            /// </summary>
            /// <param name="kernel">The kernel. Its input <see cref="Carried"/> is the element before the first, for a kernel that goes
            ///     along the scanned axis, or as many of them as it computes elements.</param>
            /// <param name="inner">The axis it goes along.</param>
            /// <param name="from">The element to begin with.</param>
            /// <param name="count">The elements of a call.</param>
            /// <param name="outer">The other axes, the one that turns fastest last.</param>
            /// <param name="scanned">The scanned axis' place among them; -1 when it is <paramref name="inner"/>.</param>
            /// <param name="aux">The kernel's numbers.</param>
            internal void Walk(NDInnerLoopFunc kernel, int inner, long from, long count, int[] outer, int scanned, void* aux)
            {
                int n = Count, result = n - 1;
                void** at = stackalloc void*[n];
                long* steps = stackalloc long[n];
                for (int k = 0; k < n; k++)
                {
                    steps[k] = Step(inner, k);
                    at[k] = First[k] + from * steps[k];
                }

                // The first element of every row has init before it, any other a result.
                byte* init = (byte*)at[Carried];
                long besideInit = steps[Carried], back = scanned < 0 ? IsFlat ? Size : steps[result] : Step(outer[scanned], result);
                byte* first = (byte*)at[result];
                var place = new long[outer.Length];
                while (true)
                {
                    byte* target = (byte*)at[result];
                    bool isFirst = scanned >= 0 ? place[scanned] == 0 : from == 0 && (!IsFlat || target == first);
                    at[Carried] = isFirst ? init : target - back;
                    steps[Carried] = scanned < 0 ? Size : isFirst ? besideInit : steps[result];
                    kernel(at, steps, count, aux);
                    NDExpr.ScanCalls++;

                    int d = outer.Length - 1;
                    for (; d >= 0; d--)
                    {
                        // On along this axis, or back to its beginning and on along the next one out.
                        int axis = outer[d];
                        bool isOn = ++place[d] < Extents[axis];
                        long by = isOn ? 1 : 1 - Extents[axis];
                        for (int k = 0; k < n; k++)
                            if (k != Carried)
                                at[k] = (byte*)at[k] + by * Step(axis, k);
                        init += by * Step(axis, Carried);
                        if (isOn)
                            break;
                        place[d] = 0;
                    }

                    if (d < 0)
                        return;
                }
            }
        }

        /// <summary>The extents of a shape without one of its axes.</summary>
        /// <param name="dims">The extents.</param>
        /// <param name="axis">The axis, from 0.</param>
        /// <returns>The others, in an array of their own.</returns>
        internal static long[] WithoutAxis(long[] dims, int axis)
        {
            var rest = new long[dims.Length - 1];
            for (int d = 0; d < rest.Length; d++)
                rest[d] = dims[d < axis ? d : d + 1];
            return rest;
        }

        /// <summary>
        /// Computes a scan: each element from the one before it along an axis.
        /// </summary>
        /// <param name="scan">The scan.</param>
        /// <param name="operands">The arrays that its body reads, in the body's order, and init behind them.</param>
        /// <returns>A new array: of the shape of the operands together, in their memory order, or a row of all elements.</returns>
        /// <exception cref="StringComputationNotSupportedException">An operand is text.</exception>
        /// <exception cref="TypeError">A statement of the body has no loop for the dtypes, or init does not go into the dtype of the
        ///     results.</exception>
        /// <exception cref="IncorrectShapeException">The body's operands do not broadcast: the text of NumPy's first statement that
        ///     fails.</exception>
        /// <exception cref="AxisError">The axis is out of range.</exception>
        /// <exception cref="ValueError">Init does not go into one step, or the body refuses a value (an integer to a negative
        ///     power).</exception>
        /// <exception cref="OverflowError">Init is an integer that the dtype of the results does not hold.</exception>
        /// <exception cref="Exception">Whatever a delegate in the body throws.</exception>
        [NDAnchored]
        internal unsafe NDArray Scan(NDExprRecurrence scan, NDArray[] operands)
        {
            foreach (var operand in operands)
                if (operand.typecode == NPTypeCode.String)
                    throw new StringComputationNotSupportedException($"NDExpr.Scan computes numbers, and one of its operands is text ({operand.dtype}).");

            var type = scan.TypeOver(operands);
            var init = operands[^1];
            bool isFlat = scan.Axis is null;

            // The body's inputs. Where the element before is, the loop says itself: a row of one stands for its dtype.
            using var before = NewArray(type, new Shape(1), true);
            var inputs = new NDArray[operands.Length];
            var shapes = new Shape[operands.Length - 1];
            for (int i = 0, k = 0; i < inputs.Length; i++)
            {
                if (i == scan.Carried)
                    inputs[i] = before;
                else
                    shapes[k] = (inputs[i] = operands[k++]).Shape;
            }

            if (!TryBroadcast(shapes, out var whole))
            {
                ThrowWhatComesFirst(scan.BodyOverSteps.GetProgram(inputs), inputs, null, null);
                throw OperandsDoNotBroadcast(shapes);
            }

            if (whole.NDim == 0)
                whole = new Shape(1);   // like np.cumsum(5)
            int nd = whole.NDim, axis = isFlat ? nd - 1 : Shape.check_and_adjust_axis(nd, scan.Axis.Value);

            // Init: one element for all rows, or one for each. (A number that the dtype does not hold is refused here.)
            byte* element = stackalloc byte[ReductionInitial.SlotBytes];
            var initSteps = new long[nd];
            NDArray start = null;
            if (init.ndim == 0)
                UnmanagedStorage.TryCopytoUnsafeScalarElement(init, type, new Span<byte>(element, ReductionInitial.SlotBytes));
            else
            {
                start = NewArray(type, new Shape(isFlat ? Array.Empty<long>() : WithoutAxis(whole.dimensions, axis), copy: false), false);
                for (int d = 0; d < nd && !isFlat; d++)
                    initSteps[d] = d == axis ? 0 : start.Shape.strides[d < axis ? d : d - 1] * type.SizeOf();
            }

            NDArray result = null;
            bool isDone = false;
            try
            {
                if (start is not null)
                    UnmanagedStorage.Copyto(start, init, NPY_CASTING.NPY_SAME_KIND_CASTING);
                result = NewArray(type, isFlat ? new Shape(whole.size) : Shape.NpyIterOutputShape((long[])whole.dimensions.Clone(), shapes), false);
                if (whole.size != 0)
                    RunScan(scan, inputs, before, whole, axis, start is null ? element : (byte*)start.Address, initSteps, result);
                isDone = true;
                return result;
            }
            finally
            {
                start?.Dispose();
                if (!isDone)
                    result?.Dispose();
            }
        }

        /// <summary>Runs the loop of a scan, by rows or by steps.</summary>
        /// <param name="scan">The scan.</param>
        /// <param name="inputs">The inputs of its body.</param>
        /// <param name="before">The one that is the element before.</param>
        /// <param name="whole">The shape that is computed, no axis of it empty.</param>
        /// <param name="axis">The axis; the last one for a scan of all elements.</param>
        /// <param name="init">Init's first element.</param>
        /// <param name="initSteps">Init's bytes from an element to the next, per axis.</param>
        /// <param name="result">The result.</param>
        /// <exception cref="Exception">Whatever the body raises.</exception>
        private static unsafe void RunScan(NDExprRecurrence scan, NDArray[] inputs, NDArray before, in Shape whole, int axis, byte* init, long[] initSteps, NDArray result)
        {
            bool isFlat = scan.Axis is null, inOrder = scan.CallsDelegates;
            // The other axes as they lie in the result, the closest elements last. All elements in a row have an order already.
            var strides = result.Shape.strides;
            var beside = new List<int>();
            for (int d = 0; d < whole.NDim; d++)
                if (d != axis)
                    beside.Add(d);
            if (!isFlat)
                beside.Sort((a, b) => Math.Abs(strides[b]).CompareTo(Math.Abs(strides[a])));

            // Which way to go depends on the shape alone: a step of a delegate's scan, or of enough elements side by side.
            long length = whole.dimensions[axis], width = 1, distance = 0;
            for (int i = beside.Count - 1; i >= 0 && width == 1 && !isFlat; i--)
                (width, distance) = (whole.dimensions[beside[i]], Math.Abs(strides[beside[i]]));
            for (int i = beside.Count - 2; i >= 0 && !isFlat; i--)
                if (Math.Abs(strides[beside[i]]) == distance * width)
                    width *= whole.dimensions[beside[i]];   // a wide step may be several axes in one piece
            bool isInnermost = width == 1 || Math.Abs(strides[isFlat ? 0 : axis]) < distance;
            bool bySteps = width > 1 && (inOrder || width >= FewestInStep && (!isInnermost || length < FewestInStep));
            NDExprProgram program = null;
            NDArray[] ordered = null;
            NDExprSupply supply = null;
            if (bySteps)
            {
                program = scan.BodyOverSteps.GetProgram(inputs, out ordered, out supply);
                bySteps = program.Kernel is not null;   // a part that needs statements of its own has none
            }

            if (!bySteps)
                program = scan.Body.GetProgram(inputs, out ordered, out supply);

            var streams = program.IteratorOperands(ordered);
            var its = new ScanOperands(whole, streams, Array.FindIndex(streams, a => ReferenceEquals(a, before)), init, initSteps, result, isFlat);
            var outer = supply is null ? null : NDExprSupply.Enter(supply);
            try
            {
                byte* aux = stackalloc byte[NDExprParamPlan.SlotBytes * Math.Max(program.AuxSlots, 1)];
                program.PackParams(ordered, aux);

                // Axes along which everything goes on where the next one ends are one. A row of all elements is so with its last axis too.
                if (isFlat)
                    beside.Add(axis);
                for (int i = beside.Count - 2; i >= 0; i--)
                    its.Merge(beside[i], beside[i + 1]);
                if (isFlat)
                    beside.Remove(axis);
                beside.RemoveAll(d => its.Extents[d] == 1);
                length = its.Extents[axis];
                int last = beside.Count - 1;

                if (bySteps)
                {
                    int along = beside[last];
                    width = its.Extents[along];
                    beside.RemoveAt(last);
                    if (inOrder)
                    {
                        // Called as the loop in Python would call it: for all rows, and then for their next elements.
                        beside.Insert(0, axis);
                        its.Walk(program.Kernel, along, 0, width, beside.ToArray(), 0, aux);
                        return;
                    }

                    beside.Add(axis);
                    var turns = beside.ToArray();
                    // A tile is a whole number of turns of any vector loop. (The step before is read from memory here.)
                    long tile = Math.Max(64, ScanBlockBytes / (its.StreamBytes + its.Size)) & -64;
                    if (width < 2 * tile)
                        tile = width;
                    for (long from = 0; from < width; from += tile)
                        its.Walk(program.Kernel, along, from, Math.Min(tile, width - from), turns, last, aux);
                    return;
                }

                long rows = 1;
                foreach (int d in beside)
                    rows *= its.Extents[d];
                long stretch = rows == 1 ? length : inOrder ? 1 : isInnermost ? length
                    : Math.Clamp(ScanBlockBytes / its.StreamBytes / rows, 16, Math.Max(length, 16));
                var others = beside.ToArray();
                for (long from = 0; from < length; from += stretch)
                    its.Walk(program.Kernel, axis, from, Math.Min(stretch, length - from), others, -1, aux);
            }
            finally
            {
                if (supply is not null)
                    NDExprSupply.Leave(outer);
            }
        }
    }
}
