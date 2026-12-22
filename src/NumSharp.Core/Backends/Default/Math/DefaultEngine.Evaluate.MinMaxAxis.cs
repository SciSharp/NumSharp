using System;
using System.Linq;
using System.Numerics;
using System.Runtime.CompilerServices;
using NumSharp.Backends.Iteration;

// =============================================================================
// DefaultEngine.Evaluate.MinMaxAxis.cs — NumPy-EXACT axis Min / Max of a computed child, streamed; and the layout of
// NumPy's temporaries (plan docs/plans/ndexpr-evaluate.md, "Perf review 2026-09-23", axis min/max lever)
// =============================================================================
//
// np.max(child, axis) in NumPy reduces the array the child's ufunc chain materializes, with the per-element schedule
// Default.Reduction.MinMax.Exact.cs ports (contiguous ROW simd_reduce_c / strided-row 8-accumulator unroll / SLAB
// sequential fold): it decides which zero sign survives a ±0 tie, and whether a NaN comes back canonical or with its
// payload. A computed child whose operands all share C or F order is STREAMED here: the child kernel evaluates rows or
// slabs block by block into L1 scratch (NumPy's ufunc output would be C / F, so its reduce walks exactly these rows /
// slabs), no temp. Everything else is the engine's np.max / np.min over the plain array, or over the child evaluated into
// the layout NumPy's own ufunc allocates (MaterializeChildNumPyLayout below: NpyIter's K-order axis permutation).
// =============================================================================

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        /// <summary>
        /// The <c>Min</c> / <c>Max</c> / <c>NanMin</c> / <c>NanMax</c> of a computed child along one axis, streamed in NumPy's
        /// per-element schedule (see the file header).
        /// </summary>
        /// <param name="child">The reduction's child elementwise program.</param>
        /// <param name="inputs">Every input of the call, in input order.</param>
        /// <param name="axis">The already-normalized reduction axis (not empty).</param>
        /// <param name="op">The reduction op.</param>
        /// <param name="reducedShape">The result shape (input shape with <paramref name="axis"/> removed; scalar for 1-D).</param>
        /// <returns>The fresh reduced array at the child's dtype (the caller owns it), C-contiguous or, for operands walked in
        /// F order, F-contiguous; or null, nothing allocated, when the hook <see cref="NDExpr.DisableExactMinMax"/> is set,
        /// the dtype has no lane schedule, or the operands do not share C or F order.</returns>
        private unsafe NDArray TryStreamAxisMinMax(NDExprProgram child, NDArray[] inputs, int axis, MinMaxOp op, Shape reducedShape)
        {
            var t = child.ResultType;
            if (NDExpr.DisableExactMinMax || !NumPyMinMaxReduce.Supports(t))
                return null;
            var ops = child.IteratorOperands(inputs);
            if (!CanStreamChild(child, ops, allowF: true))
                return null;

            var streamed = StreamExactAxisMinMax(child, inputs, ops, axis, op, t, reducedShape);
            NDExpr.StreamingReductions++;
            NDExpr.ExactMinMaxRuns++;
            return streamed;
        }

        /// <summary>
        /// The streamed form of the exact axis reduction over a computed child whose operands all share C or F order:
        /// binds the child for streaming and reduces it in its memory walk — the C order of its dims, or for an all-F
        /// operand set the C order of its REVERSED dims — so that <c>outer · K · inner</c> is exactly the layout of the
        /// C / F buffer NumPy's ufunc would materialize, and each output is folded in NumPy's schedule for that buffer.
        /// </summary>
        /// <remarks>
        /// The result is fresh and dense in the SAME walk: C-contiguous, or F-contiguous for an F walk of a
        /// rank &gt;= 2 result, so output <c>(o, i)</c> sits at memory position <c>o · inner + i</c> either way. It is
        /// disposed if a kernel throws, so a failing reduction never strands its buffer.
        /// </remarks>
        /// <param name="child">The child program (validated by <see cref="CanStreamChild"/> with F allowed).</param>
        /// <param name="inputs">Every input of the call, in input order (for the parameter block).</param>
        /// <param name="ops">The child's iterator operands.</param>
        /// <param name="axis">The already-normalized reduction axis.</param>
        /// <param name="op">The reduction op.</param>
        /// <param name="t">The child dtype (satisfies <see cref="NumPyMinMaxReduce.Supports"/>).</param>
        /// <param name="reducedShape">The result shape.</param>
        /// <returns>The fresh reduced array.</returns>
        /// <exception cref="NotSupportedException"><paramref name="t"/> is not a supported dtype.</exception>
        [SkipLocalsInit]
        private unsafe NDArray StreamExactAxisMinMax(NDExprProgram child, NDArray[] inputs, NDArray[] ops, int axis,
            MinMaxOp op, NPTypeCode t, Shape reducedShape)
        {
            var stream = new NDExprChildStream { Kernel = child.Kernel };
            int nop = ops.Length;
            byte** bases = stackalloc byte*[nop];
            long* elemBytes = stackalloc long[nop];
            void** ptrs = stackalloc void*[nop + 1];
            long* strides = stackalloc long[nop + 1];
            BindChildStream(ref stream, ops, t, bases, elemBytes, ptrs, strides);

            if (child.ParamCount > 0)
            {
                // Elementwise aux layout (slot 0 onward); stackalloc lives until the method returns.
                byte* paramBlock = stackalloc byte[NDExprParamPlan.SlotBytes * child.ParamCount];
                child.PackParams(inputs, paramBlock);
                stream.Aux = paramBlock;
            }

            byte* scratchBytes = stackalloc byte[EvaluateStreamScratchAllocation];
            byte* scratch = OnCacheLine(scratchBytes);
            stream.Scratch = scratch;
            stream.Block = EvaluateStreamScratchBytes / t.SizeOf();

            // CanStreamChild accepted all-C or all-F; an operand that is not C-contiguous means the shared order is F
            // (an operand contiguous in BOTH orders fits either, so it never decides).
            bool fOrder = false;
            for (int j = 0; j < ops.Length; j++)
            {
                if (!ops[j].Shape.IsContiguous)
                {
                    fOrder = true;
                    break;
                }
            }

            var dims = ops[0].Shape.dimensions;
            int nd = dims.Length;
            long K = dims[axis];
            long outer = 1, inner = 1;
            if (!fOrder)
            {
                for (int d = 0; d < axis; d++) outer *= dims[d];
                for (int d = axis + 1; d < nd; d++) inner *= dims[d];
            }
            else
            {
                // Memory is the C order of the reversed dims: the axes AFTER `axis` are the slow (outer) ones.
                for (int d = axis + 1; d < nd; d++) outer *= dims[d];
                for (int d = 0; d < axis; d++) inner *= dims[d];
            }

            var result = fOrder && reducedShape.NDim > 1
                ? NewArray(t, new Shape(reducedShape.dimensions, 'F', copy: false), false)
                : NewArray(t, reducedShape, false);
            try
            {
                byte* dst = (byte*)result.Address;
                // Integer lanes serve FMax / FMin through the max / min lanes (identical results, see MinMaxOp); only the
                // float P rules read the buffer size (their SLAB calls follow NumPy's call tiling).
                bool isMax = NumPyMinMaxReduce.IsMaxLike(op);
                long bufsize = NDIterBufferManager.CurrentBufferSize;
                switch (t)
                {
                    case NPTypeCode.Double:
                        switch (op)
                        {
                            case MinMaxOp.Max: StreamAxisMinMax<double, NumPyMinMaxReduce.MaxLane<double>>(ref stream, outer, K, inner, (double*)dst, scratch, bufsize); break;
                            case MinMaxOp.Min: StreamAxisMinMax<double, NumPyMinMaxReduce.MinLane<double>>(ref stream, outer, K, inner, (double*)dst, scratch, bufsize); break;
                            case MinMaxOp.FMax: StreamAxisMinMax<double, NumPyMinMaxReduce.FMaxLane<double>>(ref stream, outer, K, inner, (double*)dst, scratch, bufsize); break;
                            default: StreamAxisMinMax<double, NumPyMinMaxReduce.FMinLane<double>>(ref stream, outer, K, inner, (double*)dst, scratch, bufsize); break;
                        }

                        break;
                    case NPTypeCode.Single:
                        switch (op)
                        {
                            case MinMaxOp.Max: StreamAxisMinMax<float, NumPyMinMaxReduce.MaxLane<float>>(ref stream, outer, K, inner, (float*)dst, scratch, bufsize); break;
                            case MinMaxOp.Min: StreamAxisMinMax<float, NumPyMinMaxReduce.MinLane<float>>(ref stream, outer, K, inner, (float*)dst, scratch, bufsize); break;
                            case MinMaxOp.FMax: StreamAxisMinMax<float, NumPyMinMaxReduce.FMaxLane<float>>(ref stream, outer, K, inner, (float*)dst, scratch, bufsize); break;
                            default: StreamAxisMinMax<float, NumPyMinMaxReduce.FMinLane<float>>(ref stream, outer, K, inner, (float*)dst, scratch, bufsize); break;
                        }

                        break;
                    case NPTypeCode.SByte: if (isMax) StreamAxisMinMax<sbyte, NumPyMinMaxReduce.MaxLane<sbyte>>(ref stream, outer, K, inner, (sbyte*)dst, scratch, bufsize); else StreamAxisMinMax<sbyte, NumPyMinMaxReduce.MinLane<sbyte>>(ref stream, outer, K, inner, (sbyte*)dst, scratch, bufsize); break;
                    case NPTypeCode.Byte: if (isMax) StreamAxisMinMax<byte, NumPyMinMaxReduce.MaxLane<byte>>(ref stream, outer, K, inner, dst, scratch, bufsize); else StreamAxisMinMax<byte, NumPyMinMaxReduce.MinLane<byte>>(ref stream, outer, K, inner, dst, scratch, bufsize); break;
                    case NPTypeCode.Int16: if (isMax) StreamAxisMinMax<short, NumPyMinMaxReduce.MaxLane<short>>(ref stream, outer, K, inner, (short*)dst, scratch, bufsize); else StreamAxisMinMax<short, NumPyMinMaxReduce.MinLane<short>>(ref stream, outer, K, inner, (short*)dst, scratch, bufsize); break;
                    case NPTypeCode.UInt16: if (isMax) StreamAxisMinMax<ushort, NumPyMinMaxReduce.MaxLane<ushort>>(ref stream, outer, K, inner, (ushort*)dst, scratch, bufsize); else StreamAxisMinMax<ushort, NumPyMinMaxReduce.MinLane<ushort>>(ref stream, outer, K, inner, (ushort*)dst, scratch, bufsize); break;
                    case NPTypeCode.Int32: if (isMax) StreamAxisMinMax<int, NumPyMinMaxReduce.MaxLane<int>>(ref stream, outer, K, inner, (int*)dst, scratch, bufsize); else StreamAxisMinMax<int, NumPyMinMaxReduce.MinLane<int>>(ref stream, outer, K, inner, (int*)dst, scratch, bufsize); break;
                    case NPTypeCode.UInt32: if (isMax) StreamAxisMinMax<uint, NumPyMinMaxReduce.MaxLane<uint>>(ref stream, outer, K, inner, (uint*)dst, scratch, bufsize); else StreamAxisMinMax<uint, NumPyMinMaxReduce.MinLane<uint>>(ref stream, outer, K, inner, (uint*)dst, scratch, bufsize); break;
                    case NPTypeCode.Int64: if (isMax) StreamAxisMinMax<long, NumPyMinMaxReduce.MaxLane<long>>(ref stream, outer, K, inner, (long*)dst, scratch, bufsize); else StreamAxisMinMax<long, NumPyMinMaxReduce.MinLane<long>>(ref stream, outer, K, inner, (long*)dst, scratch, bufsize); break;
                    case NPTypeCode.UInt64: if (isMax) StreamAxisMinMax<ulong, NumPyMinMaxReduce.MaxLane<ulong>>(ref stream, outer, K, inner, (ulong*)dst, scratch, bufsize); else StreamAxisMinMax<ulong, NumPyMinMaxReduce.MinLane<ulong>>(ref stream, outer, K, inner, (ulong*)dst, scratch, bufsize); break;
                    default: throw new NotSupportedException($"NumPy axis min/max schedule: dtype {t} is not served.");
                }

                return result;
            }
            catch
            {
                result.Dispose();
                throw;
            }
        }

        /// <summary>
        /// The typed body of <see cref="StreamExactAxisMinMax"/> over the dense walk <c>outer · K · inner</c>:
        /// <list type="bullet">
        ///   <item><c>K == 1</c>: every output IS its one element — NumPy copies it (the first-visit copy, no loop), so
        ///         the child is produced straight into the result.</item>
        ///   <item>ROWS (<c>inner == 1</c>, the reduced axis is the buffer's innermost and contiguous): each output is
        ///         <see cref="NumPyMinMaxReduce.ReduceRow{T,TLane}"/> of its row — many short rows per produced block, or
        ///         a row longer than a block streamed through <see cref="StreamMinMax{T,TLane}"/> (one unbroken
        ///         <c>simd_reduce_c</c> schedule, as NumPy never splits a row).</item>
        ///   <item>SLABS (<c>inner &gt; 1</c>): slab 0 is produced straight into the output block (NumPy's first-visit
        ///         copy), then every further slab folds in with <see cref="NumPyMinMaxReduce.CombineRun{T,TLane}"/> in
        ///         increasing axis order — the elementwise sequential fold. Narrow slab sets are produced several slabs
        ///         per kernel call and folded eight per pass (<see cref="NumPyMinMaxReduce.CombineRun8{T,TLane}"/>, the
        ///         same per-element result bit for bit); a wide one block by block with the output block kept hot
        ///         across the whole axis. For the P rules (<c>np.nanmax</c> / <c>np.nanmin</c>) every step is split at
        ///         NumPy's call boundaries over the materialized child's P region — the <c>inner</c> positions, in memory
        ///         order (<see cref="NumPyMinMaxReduce.SlabCallTiling"/>, built for the dense <c>(outer, K, inner)</c>
        ///         buffer NumPy's ufunc would hand the reduction).</item>
        /// </list>
        /// </summary>
        /// <typeparam name="T">The child element type.</typeparam>
        /// <typeparam name="TLane">The lane rule (max / min, or the NaN-suppressing fmax / fmin).</typeparam>
        /// <param name="stream">The bound stream.</param>
        /// <param name="outer">Product of the walk's axes outside the reduced one.</param>
        /// <param name="K">The reduced axis' extent (&gt;= 1).</param>
        /// <param name="inner">Product of the walk's axes inside the reduced one.</param>
        /// <param name="dst">The dense result (<c>outer · inner</c> elements, same walk).</param>
        /// <param name="scratch">The stream's scratch block.</param>
        /// <param name="maximumSize">The buffer size in elements (<see cref="np.getbufsize"/>) — shapes NumPy's call tiling,
        /// read only by the P rules.</param>
        private static unsafe void StreamAxisMinMax<T, TLane>(ref NDExprChildStream stream, long outer, long K, long inner,
            T* dst, byte* scratch, long maximumSize)
            where T : unmanaged, INumber<T> where TLane : struct, NumPyMinMaxReduce.ILane<T>
        {
            long block = stream.Block;
            if (K == 1)
            {
                // Child index (o·1 + 0)·inner + i == result index o·inner + i: produce straight into the result.
                ProduceBlocked(ref stream, 0, outer * inner, (byte*)dst, sizeof(T));
                return;
            }

            if (inner == 1)
            {
                if (K > block)
                {
                    for (long o = 0; o < outer; o++)
                        dst[o] = StreamMinMax<T, TLane>(ref stream, o * K, K, scratch);
                    return;
                }

                long rowsPer = block / K;
                for (long o0 = 0; o0 < outer; o0 += rowsPer)
                {
                    long rows = Math.Min(rowsPer, outer - o0);
                    stream.Produce(o0 * K, rows * K, scratch);
                    T* x = (T*)scratch;
                    for (long r = 0; r < rows; r++, x += K)
                        dst[o0 + r] = NumPyMinMaxReduce.ReduceRow<T, TLane>(x, K);
                }

                return;
            }

            // P rules: NumPy's call tiling over the dense (outer, K, inner) buffer its ufunc would materialize (C strides of
            // the walk). Its P region is the `inner` positions of one outer index, in memory order, so an element at inner
            // index i sits at position i. The N rules never read it (their two ops agree, so any split is exact).
            bool tiled = !TLane.PropagatesNaN;
            NumPyMinMaxReduce.SlabCallTiling tiling = default;
            if (tiled)
            {
                Span<long> walkDims = stackalloc long[] { outer, K, inner };
                Span<long> walkStrides = stackalloc long[] { K * inner, inner, 1 };
                Span<long> place = stackalloc long[3];
                tiling = NumPyMinMaxReduce.SlabCallTiling.Build<T>(walkDims, walkStrides, 1, maximumSize, place, out _);
            }

            if (inner <= block)
            {
                long slabsPer = block / inner;
                for (long o = 0; o < outer; o++)
                {
                    T* d = dst + o * inner;
                    stream.Produce(o * K * inner, inner, (byte*)d);   // slab 0: NumPy's first-visit copy
                    for (long j0 = 1; j0 < K; j0 += slabsPer)
                    {
                        long jc = Math.Min(slabsPer, K - j0);
                        stream.Produce((o * K + j0) * inner, jc * inner, scratch);
                        T* x = (T*)scratch;
                        long j = 0;
                        // The produced slabs sit back to back in scratch (stride `inner`), so eight at a time fold in
                        // one pass over the output block — bit-identical to one CombineRun each (see CombineRun8).
                        for (; j + NumPyMinMaxReduce.SlabFuse <= jc; j += NumPyMinMaxReduce.SlabFuse, x += NumPyMinMaxReduce.SlabFuse * inner)
                        {
                            if (tiled)
                                NumPyMinMaxReduce.CombineRun8Tiled<T, TLane>(d, x, inner, 0, inner, tiling);
                            else
                                NumPyMinMaxReduce.CombineRun8<T, TLane>(d, x, inner, inner);
                        }

                        for (; j < jc; j++, x += inner)
                        {
                            if (tiled)
                                NumPyMinMaxReduce.CombineRunTiled<T, TLane>(d, 1, x, 1, 0, inner, tiling);
                            else
                                NumPyMinMaxReduce.CombineRun<T, TLane>(d, 1, x, 1, inner);
                        }
                    }
                }

                return;
            }

            for (long o = 0; o < outer; o++)
            {
                for (long ib = 0; ib < inner; ib += block)
                {
                    long m = Math.Min(block, inner - ib);
                    T* d = dst + o * inner + ib;
                    stream.Produce(o * K * inner + ib, m, (byte*)d);
                    for (long k = 1; k < K; k++)
                    {
                        stream.Produce((o * K + k) * inner + ib, m, scratch);
                        // This block's elements sit at P positions ib, ib + 1, … of the outer index's region.
                        if (tiled)
                            NumPyMinMaxReduce.CombineRunTiled<T, TLane>(d, 1, (T*)scratch, 1, ib, m, tiling);
                        else
                            NumPyMinMaxReduce.CombineRun<T, TLane>(d, 1, (T*)scratch, 1, m);
                    }
                }
            }
        }

        /// <summary>
        /// Materialize a computed child in the layout NumPy's last statement would allocate for it: a dense, positive-stride
        /// array in the memory order that <see cref="NumPyMemoryOrder"/> finds, usually NpyIter's K order over the child's
        /// operands (<c>npyiter_new_temp_array</c> lays the output out in the iterator's
        /// axis order and never negates its strides, even on an axis the iterator flipped). When that is the layout
        /// <see cref="EvaluateCore"/> would pick on its own (C, or F for an all-strictly-F operand set) the plain fresh
        /// evaluation is returned; otherwise a C buffer over the permuted dims is allocated and the child is evaluated
        /// into its transposed view.
        /// </summary>
        /// <remarks>
        /// Why the layout matters: a reduction over the materialized child follows the child's STRIDES — for an axis
        /// min/max, whether the reduced axis is innermost and contiguous picks the schedule; for a flat one, the memory
        /// order IS the reduction order — so a child materialized in any other layout reduces in a different order and,
        /// for floats, can differ in a ±0 tie or a NaN payload. The caller owns both returned arrays: dispose
        /// <paramref name="buffer"/>, and the returned view as well when it is a different object.
        /// </remarks>
        /// <param name="child">The child elementwise program.</param>
        /// <param name="inputs">Every input of the call, in input order.</param>
        /// <param name="ops">The child's iterator operands (at least one).</param>
        /// <param name="buffer">Receives the dense buffer in memory order (the returned array itself, or its base).</param>
        /// <returns>The materialized child in logical axis order (a view over <paramref name="buffer"/> when permuted).</returns>
        /// <exception cref="IncorrectShapeException">The child's operands do not broadcast.</exception>
        private NDArray MaterializeChildNumPyLayout(NDExprProgram child, NDArray[] inputs, NDArray[] ops, out NDArray buffer)
        {
            Shape iter = ResolveInputShape(ops);
            int nd = iter.NDim;
            int[] mem = NumPyMemoryOrder(child, inputs, ops, null, iter);
            bool heuristicF = AreAllInputsStrictFContig(ops, iter);

            bool isC = mem is null, isF = true;
            mem ??= Enumerable.Range(0, nd).ToArray();
            for (int i = 0; i < nd; i++)
                isF &= mem[i] == nd - 1 - i;

            if ((isC && !heuristicF) || (isF && heuristicF))
            {
                buffer = EvaluateCore(child, inputs, null);
                return buffer;
            }

            var memDims = new long[nd];
            var axes = new int[nd];
            for (int i = 0; i < nd; i++)
            {
                memDims[i] = iter.dimensions[mem[i]];
                axes[mem[i]] = i;   // logical axis mem[i] is memory position i
            }

            buffer = NewArray(child.ResultType, new Shape(memDims, copy: false), false);
            NDArray view = null;
            try
            {
                view = buffer.TensorEngine.Transpose(buffer, axes);
                EvaluateCore(child, inputs, view);   // writes through the view into the buffer
                return view;
            }
            catch
            {
                // Nothing escapes on failure: release the view (if made) and the buffer before rethrowing.
                view?.Dispose();
                buffer.Dispose();
                buffer = null;
                throw;
            }
        }

        /// <summary>
        /// NpyIter's K-order axis permutation for an operand set — a port of <c>npyiter_find_best_axis_ordering</c>
        /// (numpy/_core/src/multiarray/nditer_constr.c): a stable insertion sort from reversed C order by |stride|, where
        /// each operand votes only when BOTH compared axes have a non-zero stride for it (a broadcast or extent-1 axis
        /// has stride 0 there), the first operand to decide sets the direction and, on a conflict between operands,
        /// C order wins. The allocated ufunc output does not vote (its strides do not exist yet).
        /// </summary>
        /// <remarks>
        /// Strides are compared in ELEMENTS: an operand's two strides are scaled by the same item size, so the per-operand
        /// comparison NumPy makes in bytes has the same outcome. Negative strides compare by magnitude (<c>intp_abs</c>);
        /// the sign only decides whether NpyIter flips the axis, which never changes the allocated output's layout.
        /// </remarks>
        /// <param name="ops">The operands (each broadcastable to <paramref name="iter"/>).</param>
        /// <param name="iter">The iteration (broadcast) shape.</param>
        /// <returns>The logical axes in memory order, OUTERMOST first (<c>[0, 1, …]</c> is C order).</returns>
        internal static int[] NumPyIteratorAxisOrder(NDArray[] ops, Shape iter)
        {
            int nd = iter.NDim;
            int nop = ops.Length;
            // st[d * nop + iop]: operand iop's stride on AXISDATA index d, which is logical axis nd-1-d (NpyIter keeps
            // its axis data in reversed C order); broadcast and extent-1 operand axes carry 0, as npyiter_fill_axisdata
            // sets them.
            var st = new long[Math.Max(nd * nop, 1)];
            for (int iop = 0; iop < nop; iop++)
            {
                var s = ops[iop].Shape;
                int off = nd - s.NDim;
                for (int d = 0; d < nd; d++)
                {
                    int oa = nd - 1 - d - off;
                    st[d * nop + iop] = oa < 0 || s.dimensions[oa] == 1 ? 0 : s.strides[oa];
                }
            }

            var perm = new int[nd];
            for (int d = 0; d < nd; d++)
                perm[d] = d;
            SortAxesByVote(st, nop, perm);

            // perm[0] is the innermost axisdata index; memory order outermost-first reads it backwards, and axisdata index
            // d is logical axis nd-1-d.
            var mem = new int[nd];
            for (int i = 0; i < nd; i++)
                mem[i] = nd - 1 - perm[nd - 1 - i];
            return mem;
        }

        /// <summary>
        /// The sort of <c>npyiter_find_best_axis_ordering</c> (see <see cref="NumPyIteratorAxisOrder"/>) over a table of strides.
        /// </summary>
        /// <param name="st">Operand <c>k</c>'s stride along axisdata index <c>d</c>, the last logical axis first, at
        /// <c>[d * nop + k]</c>; 0 where the operand has no say.</param>
        /// <param name="nop">The number of operands.</param>
        /// <param name="perm">The axisdata indices, innermost first, in row-major order; receives the sorted ones.</param>
        private static void SortAxesByVote(ReadOnlySpan<long> st, int nop, Span<int> perm)
        {
            for (int i0 = 1; i0 < perm.Length; i0++)
            {
                int ipos = i0;
                int j0 = perm[i0];
                for (int i1 = i0 - 1; i1 >= 0; i1--)
                {
                    bool ambig = true, shouldSwap = false;
                    int j1 = perm[i1];
                    for (int iop = 0; iop < nop; iop++)
                    {
                        long s0 = st[j0 * nop + iop], s1 = st[j1 * nop + iop];
                        if (s0 != 0 && s1 != 0)
                        {
                            if (Math.Abs(s1) <= Math.Abs(s0))
                                shouldSwap = false;   // set even when already decided: C order wins a conflict
                            else if (ambig)
                                shouldSwap = true;
                            ambig = false;
                        }
                    }

                    if (!ambig)
                    {
                        if (shouldSwap)
                            ipos = i1;
                        else
                            break;
                    }
                }

                if (ipos != i0)
                {
                    for (int i1 = i0; i1 > ipos; i1--)
                        perm[i1] = perm[i1 - 1];
                    perm[ipos] = j0;
                }
            }
        }
    }
}
