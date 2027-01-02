using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Kernels;
using NumSharp.Utilities;

// =============================================================================
// DefaultEngine.Evaluate.Stream.cs — streaming (no-temp) exact reductions for np.evaluate
// (plan docs/plans/ndexpr-evaluate.md, Phase 2 M3)
// =============================================================================
//
// np.sum(a * b) writes the N-element product, then reads it back into the sum: three memory passes. np.evaluate runs the
// same two statements in one: the product is produced block by block into L1 scratch and folded there.
//
// The schedule NumPy runs depends only on the dimensions of the product and the order of its axes in memory, never on where the
// values live, so the temp is unnecessary (DefaultEngine.Evaluate.Stream.Child.cs: the array described, and any run of it
// computed). pairwise_sum(n) splits n at `n2 = n/2 - (n/2)%8` down to leaves; this file
// drives that SAME recursion from the host and, at each sub-range small enough to be cache-resident
// (EvaluateStreamScratchBytes), evaluates the fused child kernel into a stack scratch block and folds
// the block with the SAME cached pairwise fold every np.add.reduce kernel calls. Because the fold of a
// sub-range is by definition the value the full-array fold computes for that sub-tree, the result is
// bit-identical to reducing the written array — by construction, not by tuning. The sequential product
// streams the same way (the fold order is just increasing index). The child values never leave L1:
// one read of each input, no N-element write, no N-element read back, no temp allocation.
//
// Scope (everything else is the engine's own function over the evaluated child, DefaultEngine.Evaluate.Reduce.cs):
//   * any operands: dense, strided, broadcast, of different memory orders. The array they make is dense whatever they are;
//   * flat Sum/Mean over float32 / float64 / complex128 and Prod over float32 / float64, and the AXIS
//     forms of the same set: the reduced axis innermost reduces each row with the whole-row pairwise tree
//     (NumPy's PINNED loop), an outer axis accumulates slab after slab in increasing axis order (NumPy's
//     SLAB loop) — both verified against NumPy 2.4.2 on long rows (20K / 100K) and many short rows (50K x 3).
//     "Innermost" is meant in the array's memory order: along a permuted array its axes are taken as they lie;
//   * the flat Mean of an integer child (NumPy's float64 cast, one buffer fill at a time), and the bool folds (Any / All /
//     a count, and the mean of a mask, which is one), exact in any order.
// The products live in DefaultEngine.Evaluate.Stream.Product.cs.
//
// NOTHING here may use an x86-only intrinsic without an IsSupported gate: the elementwise
// accumulation below is System.Numerics.Vector<T> (portable), and the folds are the existing kernels.
// =============================================================================

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        /// <summary>
        /// The stack scratch budget, in bytes, a streaming reduction evaluates the fused child into per
        /// leaf (1024 float64 / 2048 float32 / 512 complex128 elements). Small enough to stay L1-resident
        /// beside the input streams — the whole point is that the child values never reach memory — and far
        /// above the pairwise leaf threshold (128 elements, 64 complexes), which the recursion requires.
        /// Measured on the fusion probe: 8 KB beat 4 KB at 4M and 16/32 KB at 100K–1M (the scratch then
        /// starts evicting the input streams).
        /// </summary>
        private const int EvaluateStreamScratchBytes = 8192;

        /// <summary>
        /// The first cache line inside a stack block. The stack is 16-byte aligned, and a scratch block that starts at 16 mod
        /// 32 makes every second 32-byte store of the child's kernel, and every second load of the fold behind it, cross a
        /// cache line (the reason the engine's own buffers start on one: <c>SizeBucketedBufferPool.BufferAlignment</c>).
        /// </summary>
        /// <param name="block">Stack memory of <see cref="EvaluateStreamScratchBytes"/> and 63 bytes. The method it belongs to
        ///     carries [SkipLocalsInit]: every element is produced before it is read, and zero-filling 8 KB costs as much as
        ///     producing a few hundred elements.</param>
        /// <returns>The first address in it that is a multiple of 64, with <see cref="EvaluateStreamScratchBytes"/> bytes
        ///     behind it.</returns>
        private static unsafe byte* OnCacheLine(byte* block) => (byte*)(((nuint)block + 63) & ~(nuint)63);

        /// <summary>
        /// Upper bound on the reduction's iterator operands for which the streaming path stack-allocates its
        /// per-operand pointer tables. A tree with more distinct array leaves than this is rare and simply
        /// takes the materialize path (no correctness consequence).
        /// </summary>
        private const int EvaluateStreamMaxOperands = 64;

        /// <summary>
        /// True when every operand has the first operand's dims AND element strides, and those strides tile ONE dense
        /// block with positive strides under some axis order: a C- or F-contiguous array, or any transpose of one.
        /// Then flat memory index k (from logical element 0, the block's lowest address) names the same logical element
        /// in every operand, and NumPy's K-order iteration coalesces the whole set into one inner loop over memory — so
        /// a FLAT reduction of it is a reduction in memory order.
        /// </summary>
        /// <remarks>
        /// Extent-1 axes are ignored (their stride is never stepped). A negative stride, a broadcast axis, overlapping
        /// axes or a gap all fail the check: those are not one dense ascending block, and NumPy's iteration over them is
        /// not a single memory-order loop the stream could reproduce.
        /// </remarks>
        /// <param name="ops">The operand set (at least one array).</param>
        /// <returns>Whether the set is one shared dense block in memory order.</returns>
        private static bool IsSharedDensePermutation(NDArray[] ops)
        {
            var s0 = ops[0].Shape;
            if (s0.IsBroadcasted)
                return false;
            int nd = s0.NDim;
            var dims = s0.dimensions;
            var st = s0.strides;
            for (int j = 1; j < ops.Length; j++)
            {
                var s = ops[j].Shape;
                if (s.IsBroadcasted || s.NDim != nd)
                    return false;
                for (int d = 0; d < nd; d++)
                    if (s.dimensions[d] != dims[d] || (dims[d] > 1 && s.strides[d] != st[d]))
                        return false;
            }

            // The extent > 1 axes sorted by stride must each step by the product of the extents below it (starting
            // at one element) — that is exactly "one dense block, some axis order". Insertion sort: nd is tiny.
            Span<long> sStride = nd <= 32 ? stackalloc long[nd] : new long[nd];
            Span<long> sDim = nd <= 32 ? stackalloc long[nd] : new long[nd];
            int k = 0;
            for (int d = 0; d < nd; d++)
            {
                if (dims[d] <= 1)
                    continue;
                long stv = st[d], dv = dims[d];
                int i = k++;
                while (i > 0 && sStride[i - 1] > stv)
                {
                    sStride[i] = sStride[i - 1];
                    sDim[i] = sDim[i - 1];
                    i--;
                }

                sStride[i] = stv;
                sDim[i] = dv;
            }

            long expect = 1;
            for (int i = 0; i < k; i++)
            {
                if (sStride[i] != expect)
                    return false;
                expect *= sDim[i];
            }

            return true;
        }

        /// <summary>
        /// Bind the typed pairwise fold <paramref name="childType"/> needs for a streamed SUM. Returns false
        /// when the host has no SIMD pairwise fold for it (dynamic codegen disabled, no SIMD) — the caller then
        /// keeps the materialize path, which reaches the same missing kernel and reports it its own way.
        /// </summary>
        /// <param name="stream">The stream receiving the fold.</param>
        /// <param name="childType">Double, Single or Complex.</param>
        /// <returns>True when the fold is bound.</returns>
        private static bool BindSumFold(ref NDExprChildStream stream, NPTypeCode childType)
        {
            switch (childType)
            {
                case NPTypeCode.Double:
                    stream.FoldDouble = ILKernelGenerator.TryGetPairwiseFoldDouble();
                    return stream.FoldDouble is not null;
                case NPTypeCode.Single:
                    stream.FoldSingle = ILKernelGenerator.TryGetPairwiseFoldSingle();
                    return stream.FoldSingle is not null;
                case NPTypeCode.Complex:
                    stream.FoldComplex = ILKernelGenerator.TryGetPairwiseFoldComplex();
                    return stream.FoldComplex is not null;
                default:
                    return false;
            }
        }

        /// <summary>
        /// The flat (axis=None) sum or product of a child, streamed: writes into <paramref name="accSlot"/> exactly what
        /// <c>np.add.reduce</c> / <c>np.multiply.reduce</c> gives over the written child —
        /// <c>*slot = *slot + pairwise_sum(child)</c> for a sum (the PINNED reduce contract, the slot pre-zeroed),
        /// <c>*slot = 1·x0·x1·…</c> for a product — without ever allocating the child.
        /// </summary>
        /// <param name="child">The reduction's child elementwise program (its result dtype is the reduction dtype).</param>
        /// <param name="inputs">The call's inputs (iterator operands and hoisted parameters, in input order).</param>
        /// <param name="array">The child as NumPy's statements would leave it, not empty.</param>
        /// <param name="sequentialProd">True for np.multiply.reduce (float32/float64), false for np.add.reduce.</param>
        /// <param name="accSlot">The pre-zeroed 16-byte accumulator slot the caller reads back.</param>
        /// <returns>True when the reduction was computed here; false, nothing written, when the dtype has no streamed
        ///     schedule.</returns>
        /// <exception cref="Exception">Whatever the child's kernel raises.</exception>
        [SkipLocalsInit]
        private static unsafe bool TryStreamFlatReduce(NDExprProgram child, NDArray[] inputs, in StreamedArray array, bool sequentialProd, byte* accSlot)
        {
            var childType = child.ResultType;
            if (sequentialProd ? childType != NPTypeCode.Double && childType != NPTypeCode.Single
                               : childType != NPTypeCode.Double && childType != NPTypeCode.Single && childType != NPTypeCode.Complex)
                return false;

            var ops = child.IteratorOperands(inputs);
            int bytes = NDExprChildStream.StackBytes(child, ops, array);
            byte* memory = stackalloc byte[bytes];
            var stream = new NDExprChildStream(child, inputs, ops, array, memory, bytes);
            try
            {
                if (!sequentialProd && !BindSumFold(ref stream, childType))
                    return false;
                NDExpr.StreamingReductions++;
                long n = array.Size;
                switch (childType)
                {
                    case NPTypeCode.Double:
                        if (sequentialProd)
                            *(double*)accSlot = StreamProduct<double>(ref stream, 0, n);
                        else
                            // The PINNED reduce writes *out + fold; the slot is the runtime zero, so the -0.0 of an
                            // all-negative-zero child becomes +0.0 exactly as it does over the materialized buffer.
                            *(double*)accSlot = *(double*)accSlot + StreamPairwiseDouble(ref stream, 0, n);
                        return true;

                    case NPTypeCode.Single:
                        if (sequentialProd)
                            *(float*)accSlot = StreamProduct<float>(ref stream, 0, n);
                        else
                            *(float*)accSlot = *(float*)accSlot + StreamPairwiseSingle(ref stream, 0, n);
                        return true;

                    default: // Complex (sum only — the product was rejected above)
                        Vector128.Store(
                            Vector128.Add(Vector128.Load((double*)accSlot), StreamPairwiseComplex(ref stream, 0, n)),
                            (double*)accSlot);
                        return true;
                }
            }
            finally
            {
                stream.Dispose();
            }
        }

        /// <summary>
        /// The sum or product of a child along one axis, streamed: a fresh array in the layout of NumPy's reduction
        /// (<see cref="StreamedArray.Reduced"/>) holding, element for element, what <c>np.sum(child, axis)</c> /
        /// <c>np.prod(child, axis)</c> give over the written child.
        /// <para>
        /// The child is walked as it would lie in memory, <c>(outer, axis, inner)</c>: a column-major array is the row-major one of
        /// its reversed dimensions, a transposed one that of its permuted dimensions, and NumPy's reduce iterator (K order) walks
        /// each of them so (whole-run pairwise when the reduced axis is the contiguous one, slab accumulation otherwise).
        /// </para>
        /// <list type="bullet">
        ///   <item>1-D child (reduce-all): the flat semantics — <c>0 + pairwise(child)</c> / sequential product.</item>
        ///   <item>size-1 reduced axis of a multi-D child (sum): the child is produced straight into the result, and the
        ///         identity added to it (<c>0 + x</c>: a -0.0 becomes +0.0).</item>
        ///   <item>reduced axis innermost (<c>inner == 1</c>): each output is <c>0 + pairwise(row)</c> over its
        ///         whole contiguous row (NumPy's PINNED loop), many short rows per scratch block.</item>
        ///   <item>outer reduced axis (<c>inner &gt; 1</c>): each output starts at the identity and accumulates
        ///         slab after slab in increasing axis order (NumPy's SLAB loop), per-lane exact.</item>
        ///   <item>a product, on any of these: <see cref="StreamAxisProducts{T}"/>.</item>
        /// </list>
        /// </summary>
        /// <param name="child">The reduction's child elementwise program.</param>
        /// <param name="inputs">The call's inputs (iterator operands and hoisted parameters, in input order).</param>
        /// <param name="array">The child as NumPy's statements would leave it, not empty.</param>
        /// <param name="axis">The already-normalized reduction axis.</param>
        /// <param name="sequentialProd">True for np.multiply.reduce (float32/float64), false for np.add.reduce.</param>
        /// <returns>The fresh reduced array without the axis (the caller owns it), or null when the dtype has no streamed
        ///     schedule.</returns>
        /// <exception cref="Exception">Whatever the child's kernel raises; the partial result is disposed.</exception>
        [SkipLocalsInit]
        private unsafe NDArray TryStreamAxisReduce(NDExprProgram child, NDArray[] inputs, in StreamedArray array, int axis, bool sequentialProd)
        {
            var childType = child.ResultType;
            if (sequentialProd ? childType != NPTypeCode.Double && childType != NPTypeCode.Single
                               : childType != NPTypeCode.Double && childType != NPTypeCode.Single && childType != NPTypeCode.Complex)
                return null;

            var ops = child.IteratorOperands(inputs);
            int bytes = NDExprChildStream.StackBytes(child, ops, array);
            byte* memory = stackalloc byte[bytes];
            var stream = new NDExprChildStream(child, inputs, ops, array, memory, bytes);
            NDArray result = null;
            try
            {
                if (!sequentialProd && !BindSumFold(ref stream, childType))
                    return null;

                // Dense in the array's own order, which is the order the streams below write in. Disposed on an exception so a
                // failing kernel does not strand its buffer.
                var (outer, axisSize, inner) = array.Around(axis);
                result = NewArray(childType, array.Reduced(axis, keepdims: false), false);
                NDExpr.StreamingReductions++;
                byte* dst = (byte*)result.Address;

                // A product is its own sequence for every output, whatever the rank and the axis's length.
                if (sequentialProd)
                {
                    if (childType == NPTypeCode.Double)
                        StreamAxisProducts(ref stream, outer, axisSize, inner, (double*)dst);
                    else
                        StreamAxisProducts(ref stream, outer, axisSize, inner, (float*)dst);
                }
                else if (array.Dims.Length == 1)
                    // The only axis is every element: NumPy's flat reduction, 0 + pairwise.
                    StreamRowInto(ref stream, childType, 0, axisSize, dst);
                else if (axisSize == 1)
                {
                    // A length-1 axis gives every output ONE element, and NumPy (like the engine's ReduceAdd →
                    // SumOverLengthOneAxis) still adds it to the identity: 0 + x, so a -0.0 slab sums to +0.0. Child
                    // index (o·1 + 0)·inner + i equals result index o·inner + i, so the child is produced straight
                    // into the result and the identity is added there in place (one SIMD pass over the outputs).
                    ProduceBlocked(ref stream, 0, outer * inner, dst, childType.SizeOf());
                    WriteIdentityPlus(result, result, childType);
                }
                else if (inner == 1)
                    StreamPinnedRows(ref stream, childType, outer, axisSize, dst);
                else
                    StreamSlabs(ref stream, childType, outer, axisSize, inner, dst);
                return result;
            }
            catch
            {
                result?.Dispose();
                throw;
            }
            finally
            {
                stream.Dispose();
            }
        }

        /// <summary>
        /// Plan lever 4 — a weighted average's two sums, streamed: the numerator <c>Σ(v·w)</c> over
        /// <see cref="NDExprProgram.AvgNumeratorProgram"/> and the denominator <c>Σ(w)</c> over
        /// <see cref="NDExprProgram.AvgDenominatorProgram"/>, each through the flat / axis Sum streams above — no
        /// materialized child, no product array, no weights copy (materializing wrote three n-element arrays and read them
        /// back: 17.6 ms at 4M against NumPy's 11.7). Weights that need a cast to the result dtype are summed by np.sum
        /// instead, whose buffered cast has its own schedule (see that property's remarks), and so are weights that are an array
        /// lying in another order than the values, or not dense: nothing would be computed there.
        /// </summary>
        /// <remarks>
        /// Bit-identical to NumPy's <c>np.multiply(v, w, dtype=rt).sum(axis)</c> and <c>w.sum(axis, dtype=rt)</c>: the
        /// streams run the same pairwise recursion / PINNED / SLAB schedule over the same element values (the product of
        /// the result-dtype casts is the same IEEE value however it is produced), each over its own array as it would lie in memory:
        /// the product in the order <c>np.multiply</c> gives it, the weights as they are. Declines (false, outputs null), leaving
        /// np.average's own statement to run, for:
        /// <list type="bullet">
        ///   <item>a side that is not of the operands' shape: weights along an axis, a scalar side (its shape rule or
        ///   refusal is np.average's, not a broadcast's);</item>
        ///   <item>weights that call a delegate: both sums read the weights, and NumPy evaluates them once;</item>
        ///   <item>a float16 or decimal result, whose sums have no streamed schedule;</item>
        ///   <item>anything the Sum streams decline (more than <see cref="EvaluateStreamMaxOperands"/> operands, 0-d operands
        ///   only) and an EMPTY input, whose zero total weight is np.average's error.</item>
        /// </list>
        /// </remarks>
        /// <param name="program">The weighted-average program.</param>
        /// <param name="inputs">Every input of the call, in input order.</param>
        /// <param name="avg">The bound average node (its axis / keepdims).</param>
        /// <param name="rt">The result dtype.</param>
        /// <param name="num">Receives the numerator sums in the shape and the layout of np.sum's result, keepdims applied, or null.</param>
        /// <param name="den">Receives the denominator sums, of the same shape as <paramref name="num"/>, or null.</param>
        /// <returns>True when both sums were computed; false leaves every output unset for np.average's statement.</returns>
        /// <exception cref="AxisError">The average's axis is out of range for the operands' rank (the error np.average raises).</exception>
        private unsafe bool TryStreamWeightedAverage(NDExprProgram program, NDArray[] inputs, WeightedAverageNode avg, NPTypeCode rt,
            out NDArray num, out NDArray den)
        {
            num = null;
            den = null;

            if (rt is not (NPTypeCode.Single or NPTypeCode.Double or NPTypeCode.Complex))
                return false;

            // Every input of the call, whichever side reads it, must have ONE shape: np.average has a rule of its own for weights
            // of another, which is not a broadcast. Declining before the axis is checked against ops[0]'s rank below is what keeps a valid axis
            // valid: a (4,) row named before a (2, 3, 4) block raised AxisError("axis 1 is out of bounds for array of
            // dimension 1").
            var ops = program.IteratorOperands(inputs);
            if (ops.Length == 0)
                return false;
            for (int j = 1; j < ops.Length; j++)
                if (!SameDims(ops[j].Shape, ops[0].Shape))
                    return false;

            // With one shape among the streamed inputs, a side has that shape exactly when it reads one of them; a side of
            // literals or 0-d arrays only is 0-d, and np.average has a rule for it, not a broadcast.
            NDExprStatementOperand weights = program.AvgWeights;
            if (!program.AvgValues.ReadsStreamedInput(program.IsParam) || !weights.ReadsStreamedInput(program.IsParam)
                || weights.HoldsCall)
                return false;

            long n = ops[0].size;
            if (n == 0)
                return false;
            int nd = ops[0].ndim;
            var numProgram = program.AvgNumeratorProgram;
            if (!TryDescribe(numProgram, inputs, numProgram.IteratorOperands(inputs), out var products))
                return false;
            var denProgram = program.AvgDenominatorProgram;   // null: the weights need a cast
            StreamedArray weighed = default;
            if (denProgram is not null && !TryDescribe(denProgram, inputs, denProgram.IteratorOperands(inputs), out weighed))
                denProgram = null;

            // np.average's normalize_axis_tuple(axis, a.ndim, argname="axis"): NumPy's AxisError names the argument. A tuple of
            // one axis or of every axis sums as the integer or None form does; any other is np.average's own statement.
            int? reduced = null;
            if (avg.Axis is { IsTuple: true } tuple)
            {
                if (!ReductionArguments.TryIntegerForm(nd, tuple, out reduced))
                    return false;
            }
            else if (avg.Axis is { } given)
                reduced = Shape.check_and_adjust_axis(nd, given[0], "axis");

            if (reduced is not int ax)
            {
                byte* slot = stackalloc byte[NDExprParamPlan.SlotBytes];
                *(ulong*)slot = 0; *(ulong*)(slot + 8) = 0;
                if (!TryStreamFlatReduce(numProgram, inputs, products, sequentialProd: false, slot))
                    return false;
                num = InReductionLayout(ScalarFromSlot(slot, rt), products, null, avg.Keepdims);

                if (denProgram is null)
                    den = SumOfWeights(program, inputs, null, avg.Keepdims, rt);
                else
                {
                    *(ulong*)slot = 0; *(ulong*)(slot + 8) = 0;
                    if (!TryStreamFlatReduce(denProgram, inputs, weighed, sequentialProd: false, slot))
                    {
                        // Unreachable in practice (both sums run at one dtype, so the gates agree); release the numerator and
                        // let np.average's statement compute both.
                        num.Dispose();
                        num = null;
                        return false;
                    }
                    den = InReductionLayout(ScalarFromSlot(slot, rt), weighed, null, avg.Keepdims);
                }

                return true;
            }

            var numArr = TryStreamAxisReduce(numProgram, inputs, products, ax, sequentialProd: false);
            if (numArr is null)
                return false;
            var denArr = denProgram is null
                ? SumOfWeights(program, inputs, ax, avg.Keepdims, rt)
                : TryStreamAxisReduce(denProgram, inputs, weighed, ax, sequentialProd: false);
            if (denArr is null)
            {
                // Unreachable in practice, as above.
                numArr.Dispose();
                return false;
            }

            num = InReductionLayout(numArr, products, ax, avg.Keepdims);
            den = denProgram is null ? denArr : InReductionLayout(denArr, weighed, ax, avg.Keepdims);
            return true;
        }

        /// <summary>
        /// NumPy's <c>wgt.sum(axis, dtype=result_dtype)</c> as it is written: for weights that are not of the result dtype, which
        /// np.sum casts and adds up one <c>np.getbufsize()</c> fill at a time, and for an array that is not dense in the order of the
        /// values. The weights are read where they stand when they are a leaf, and evaluated once into NumPy's temporary when they
        /// are computed.
        /// </summary>
        /// <param name="program">The weighted-average program.</param>
        /// <param name="inputs">Every input of the call, in input order.</param>
        /// <param name="axis">The normalized reduction axis, or null for every axis.</param>
        /// <param name="keepdims">Whether reduced axes stay with extent 1.</param>
        /// <param name="rt">The result dtype: the sum's loop.</param>
        /// <returns>The total weights: a fresh array in np.sum's layout.</returns>
        private NDArray SumOfWeights(NDExprProgram program, NDArray[] inputs, int? axis, bool keepdims, NPTypeCode rt)
        {
            NDArray owned1 = null, owned2 = null;
            try
            {
                return Sum(StatementOperand(program.AvgWeights, inputs, out owned1, out owned2), axis, rt, keepdims);
            }
            finally
            {
                // A view before the buffer it views.
                owned1?.Dispose();
                owned2?.Dispose();
            }
        }

        /// <summary>
        /// True for the child dtypes whose flat <c>Mean</c> NumPy computes as a float64 sum through a BUFFERED cast and
        /// <see cref="StreamIntegerMeanSum"/> streams: the eight integer widths. A mask's mean is a count
        /// (<see cref="TryStreamBoolFold"/>); char has no NumPy analog and is np.mean's own statement; the float and complex
        /// children take the pairwise stream.
        /// </summary>
        /// <param name="t">The reduction child's dtype.</param>
        /// <returns>Whether <see cref="StreamIntegerMeanSum"/> serves <paramref name="t"/>.</returns>
        private static bool IsIntegerMeanChild(NPTypeCode t)
            => t is NPTypeCode.SByte or NPTypeCode.Byte or NPTypeCode.Int16 or NPTypeCode.UInt16
                or NPTypeCode.Int32 or NPTypeCode.UInt32 or NPTypeCode.Int64 or NPTypeCode.UInt64;

        /// <summary>
        /// Per-thread float64 chunk buffer for <see cref="StreamIntegerMeanSum"/> (np.getbufsize() elements — 64 KB
        /// at the default, too large for the stack); grown on demand, never shrunk.
        /// </summary>
        [ThreadStatic] private static double[] _integerMeanChunk;

        /// <summary>
        /// The float64 sum a flat <c>Mean</c> of an INTEGER child divides, with NumPy's bits: <c>np.mean</c> runs
        /// <c>add.reduce(child, dtype=float64)</c>, whose BUFFERED iterator casts the child to float64 one buffer at a time, so
        /// the add loop sees consecutive chunks of <c>np.getbufsize()</c> elements (in the iterator's memory order) and does
        /// <c>*out += pairwise_sum(chunk)</c> for each, from the +0.0 identity. The chunking is observable — probed on NumPy
        /// 2.4.2, one pairwise sum over the whole child missed 11 of 60 large uint64 means that the per-chunk form matched, and
        /// <c>np.setbufsize</c> changed 11 of 20 results — so the chunk length follows <see cref="np.getbufsize"/>.
        /// </summary>
        /// <remarks>
        /// <para>
        /// The child is produced at its OWN dtype, by its vectorized kernel, a scratch block at a time, and summed one of two
        /// ways:
        /// </para>
        /// <list type="bullet">
        ///   <item>as integers, when no partial sum can leave the integers float64 holds exactly (<c>n * max |x| &lt;=
        ///   2^53</c>, <see cref="IntegerMaxMagnitude"/>): every order of additions then gives NumPy's sum, so the engine's
        ///   vectorized integer sum does it;</item>
        ///   <item>otherwise (int64 / uint64 always, int32 past 4 million elements) as NumPy does: the block converted by the
        ///   buffered iterator's own cast, and one pairwise sum a chunk.</item>
        /// </list>
        /// <para>
        /// The cast used to be part of the child's kernel, which made that kernel scalar: a flat mean of an int16 product ran
        /// at a third of the speed of np.mean over the written product (2026-12-22).
        /// </para>
        /// </remarks>
        /// <param name="child">The reduction's child elementwise program (an integer result dtype).</param>
        /// <param name="inputs">Every input of the call, in input order.</param>
        /// <param name="array">The child as NumPy's statements would leave it, not empty.</param>
        /// <param name="slot">Receives the float64 sum; the caller pre-zeroes it (+0.0), and the chunks' sums are ADDED into
        ///     it.</param>
        /// <exception cref="Exception">Whatever the child's kernel raises.</exception>
        [SkipLocalsInit]
        private static unsafe void StreamIntegerMeanSum(NDExprProgram child, NDArray[] inputs, in StreamedArray array, byte* slot)
        {
            NPTypeCode childType = child.ResultType;
            var ops = child.IteratorOperands(inputs);
            int bytes = NDExprChildStream.StackBytes(child, ops, array);
            byte* memory = stackalloc byte[bytes];
            var stream = new NDExprChildStream(child, inputs, ops, array, memory, bytes);
            try
            {
                NDExpr.StreamingReductions++;
                long n = array.Size;
                double magnitude = IntegerMaxMagnitude(childType);
                if (magnitude > 0 && n * magnitude <= 9007199254740992.0)   // 2^53, computed in double: no overflow
                {
                    *(double*)slot += childType.IsUnsigned()
                        ? StreamIntegerSum<ulong>(ref stream, childType, n)
                        : StreamIntegerSum<long>(ref stream, childType, n);
                    return;
                }

                long chunk = NDIterBufferManager.CurrentBufferSize;
                long want = Math.Min(chunk, n);
                // Produce can invoke a delegate that streams another mean on this thread.
                // Lend the cached buffer to just one active reduction at a time.
                var buffer = _integerMeanChunk;
                if (buffer is null || buffer.Length < want)
                    buffer = new double[want];
                _integerMeanChunk = null;
                try
                {
                    fixed (double* buf = buffer)
                    {
                        for (long start = 0; start < n; start += chunk)
                        {
                            long m = Math.Min(chunk, n - start);
                            // The conversion goes block by block, so the child's values never leave L1.
                            for (long k = 0; k < m; k += stream.Block)
                            {
                                long c = Math.Min(stream.Block, m - k);
                                stream.Produce(start + k, c, stream.Scratch);
                                NDIterBufferManager.CastContiguousRun(stream.Scratch, childType, (byte*)(buf + k), NPTypeCode.Double, c);
                            }

                            PairwiseSumInto((byte*)buf, m, NPTypeCode.Double, slot);
                        }
                    }
                }
                finally
                {
                    if (_integerMeanChunk is null || _integerMeanChunk.Length < buffer.Length)
                        _integerMeanChunk = buffer;
                }
            }
            finally
            {
                stream.Dispose();
            }
        }

        /// <summary>
        /// The exact sum of the child's integers, a scratch block at a time through the engine's vectorized integer sum.
        /// </summary>
        /// <typeparam name="T"><see cref="long"/> for a signed child, <see cref="ulong"/> for an unsigned one: the
        ///     accumulators those sums have kernels for.</typeparam>
        /// <param name="stream">The bound stream.</param>
        /// <param name="childType">The child's integer dtype.</param>
        /// <param name="n">The element count.</param>
        /// <returns>The sum as float64, exact while its magnitude stays at or below 2^53 (the caller's bound).</returns>
        /// <exception cref="NotSupportedException">No sum kernel for the dtype (dynamic code is disabled, where no child
        ///     streams at all).</exception>
        private static unsafe double StreamIntegerSum<T>(ref NDExprChildStream stream, NPTypeCode childType, long n)
            where T : unmanaged, INumber<T>
        {
            var key = new ElementReductionKernelKey(childType, InfoOf<T>.NPTypeCode, ReductionOp.Sum, true);
            var sum = DirectILKernelGenerator.TryGetTypedElementReductionKernel<T>(key)
                ?? throw new NotSupportedException($"No integer sum kernel for {childType}.");
            long stride = 1;
            T total = T.Zero;
            for (long start = 0; start < n; start += stream.Block)
            {
                long m = Math.Min(stream.Block, n - start);
                stream.Produce(start, m, stream.Scratch);
                total += sum(stream.Scratch, &stride, &m, 1, m);
            }

            return double.CreateTruncating(total);
        }

        /// <summary>
        /// Plan lever 3 (bool folds) — a FLAT <c>Any</c> / <c>All</c> / <c>Sum</c>-of-a-bool-child (<c>CountNonzero</c>)
        /// reduction streamed: the child's own SIMD elementwise kernel evaluates each ≤8 KB block into L1 scratch
        /// (one byte per element) and the block is folded with the BCL's vectorized span primitives —
        /// <c>IndexOfAnyExcept(0)</c> for Any, <c>IndexOf(0)</c> for All, <c>Count(0)</c> for the count. The scalar
        /// 4-accumulator fold kernel these kinds rode ran ~0.5 ns/element (any(a&gt;b) 0.25× NumPy at 100K, 4× slower
        /// than NumSharp's own unfused <c>np.any(a &gt; b)</c>). When the child is the factories' <c>x != 0</c> over a
        /// bool <c>x</c> (<see cref="NDExprProgram.NonzeroBoolOperandProgram"/>), <c>x</c> itself is streamed: the
        /// same bools, but through <c>x</c>'s SIMD kernel instead of the scalar int64-typed comparison.
        /// </summary>
        /// <remarks>
        /// Bit-exact BY CONSTRUCTION, not by schedule: logical OR / AND and an integer count are associative and
        /// commutative, so any blocking and any traversal order give the identical answer — which is also why any
        /// shared contiguous order (all C or all F) streams, and why Any / All may STOP at the first deciding block
        /// (a later element cannot change the answer; only a side-effecting <c>Call</c> node could observe the skipped
        /// evaluations, and element evaluation order is not contractual). The caller has already seeded
        /// <paramref name="slot"/> with the identity (Any 0, All 1, Sum 0); this folds the whole child into it.
        /// Declines (false, slot untouched) for any other kind, a non-bool child, or a Sum whose accumulator is not
        /// int64 — the function then runs over the evaluated child.
        /// </remarks>
        /// <param name="program">The flat reduction program.</param>
        /// <param name="inputs">Every input of the call, in input order.</param>
        /// <param name="array">The child as NumPy's statements would leave it, not empty.</param>
        /// <param name="kind">The reduction kind.</param>
        /// <param name="accType">The accumulator dtype the slot holds.</param>
        /// <param name="slot">The identity-seeded accumulator slot the result is folded into.</param>
        /// <returns>True when the reduction was computed here.</returns>
        /// <exception cref="Exception">Whatever the child's kernel raises.</exception>
        [SkipLocalsInit]
        private static unsafe bool TryStreamBoolFold(NDExprProgram program, NDArray[] inputs, in StreamedArray array,
            NDExprReduceKind kind, NPTypeCode accType, byte* slot)
        {
            bool any = kind == NDExprReduceKind.Any;
            bool all = kind == NDExprReduceKind.All;
            bool count = kind == NDExprReduceKind.Sum && accType == NPTypeCode.Int64;
            if (!(any || all || count))
                return false;

            // The factories spell the child `x != 0`; for a bool x that IS x, and x's own kernel keeps its SIMD body
            // where the int64-typed `bool != 0` comparison runs scalar — so stream x directly when the pattern holds
            // (the same bools, element for element), else the child exactly as written.
            // A float16 operand's test has no vector form, np.any / np.count_nonzero over the written float16s do.
            if (program.TestsFloat16)
                return false;
            var child = program.NonzeroBoolOperandProgram ?? program.ChildElementwiseProgram;
            if (child?.Kernel is null || child.ResultType != NPTypeCode.Boolean)
                return false;

            var ops = child.IteratorOperands(inputs);
            long n = array.Size, nonzero = 0;
            if (BoolsInPlace(child, ops, array) is var p && p != null)
            {
                NDExpr.StreamingReductions++;
                for (long start = 0; start < n; start += BoolScanChunkBytes)
                {
                    int m = (int)Math.Min(BoolScanChunkBytes, n - start);
                    if (FoldBoolBlock(new ReadOnlySpan<byte>(p + start, m), any, all, ref nonzero, slot))
                        return true;
                }
            }
            else
            {
                int bytes = NDExprChildStream.StackBytes(child, ops, array);
                byte* memory = stackalloc byte[bytes];
                var stream = new NDExprChildStream(child, inputs, ops, array, memory, bytes);
                try
                {
                    NDExpr.StreamingReductions++;
                    for (long start = 0; start < n; start += stream.Block)
                    {
                        int m = (int)Math.Min(stream.Block, n - start);
                        stream.Produce(start, m, stream.Scratch);
                        if (FoldBoolBlock(new ReadOnlySpan<byte>(stream.Scratch, m), any, all, ref nonzero, slot))
                            return true;
                    }
                }
                finally
                {
                    stream.Dispose();
                }
            }

            // Any: no true element — the seeded False stands; All: no false element — the seeded True stands;
            // the count joins the seeded 0 (int64 addition, the Sum fold's own arithmetic).
            if (count)
                *(long*)slot += nonzero;
            return true;
        }

        /// <summary>
        /// The bytes of a bare, dense bool array (`any(mask)`, `count_nonzero(mask)`), which are the child's elements as they
        /// stand. Running the leaf's identity kernel would only copy them into the scratch first: 0.65-0.83x NumPy's
        /// count_nonzero(bool), against 1.4x without the copy.
        /// </summary>
        /// <param name="child">The bool child's program.</param>
        /// <param name="ops">Its iterator operands.</param>
        /// <param name="array">The child, described.</param>
        /// <returns>The first element in memory order, or null for a child that has to be computed or copied together.</returns>
        private static unsafe byte* BoolsInPlace(NDExprProgram child, NDArray[] ops, in StreamedArray array)
            => array.InPlace && ops.Length == 1 && child.Bound is InputNode
                ? (byte*)ops[0].Address + ops[0].Shape.offset   // itemsize 1: the offset is in bytes
                : null;

        /// <summary>
        /// Plan lever 3, AXIS form — <c>Any</c> / <c>All</c> / <c>Sum</c>-of-a-bool-child (<c>CountNonzero</c>) along one axis,
        /// streamed: the bool child is produced block by block through its own kernel (the <c>x != 0</c> operand
        /// substitution included) and folded with vectorized byte operations — each output row scanned with span
        /// primitives when the reduced axis is the contiguous one, each output slab OR / AND / count-accumulated slab after
        /// slab otherwise. The per-output scalar axis fold these kinds rode measured 0.37x NumPy for
        /// <c>any(a &gt; b, axis=0)</c> at 100K (0.23x NumSharp's own unfused <c>np.any</c>).
        /// </summary>
        /// <remarks>
        /// Exact BY CONSTRUCTION: logical OR / AND and an integer count do not depend on the visiting order, so any walk
        /// that attributes every element to its own output gives NumPy's answer. The walk is the axis sum's
        /// (<see cref="TryStreamAxisReduce"/>): the child as <c>[outer, axis, inner]</c> in its memory order, the result in
        /// NumPy's layout for it. A bare, dense
        /// bool LEAF (<c>any(mask, axis)</c>) is read in place — its bytes ARE the child — so nothing is copied. Any / All
        /// may stop early once an output is decided: a long row at its deciding chunk, a slab group once every output of
        /// the group is decided (a side-effecting <c>Call</c> node could observe the skipped evaluations; element
        /// evaluation order is not contractual — the flat fold stops early the same way). Declines (null, nothing
        /// allocated) for any other kind, a non-bool child, a Sum whose accumulator is not int64, or a
        /// slab longer than <see cref="int.MaxValue"/> bools (the span-based folds address it with an int) — the function
        /// then runs over the evaluated child.
        /// </remarks>
        /// <param name="program">The axis reduction program.</param>
        /// <param name="inputs">Every input of the call, in input order.</param>
        /// <param name="array">The child as NumPy's statements would leave it, not empty.</param>
        /// <param name="axis">The already-normalized reduction axis.</param>
        /// <param name="kind">The reduction kind.</param>
        /// <param name="accType">The accumulator dtype (Boolean for Any / All, Int64 for the count).</param>
        /// <returns>A fresh reduced array of <paramref name="accType"/> without the axis (the caller owns it), or null to fall
        ///     back.</returns>
        /// <exception cref="OutOfMemoryException">The result (or a count's byte-counter row) cannot be allocated.</exception>
        /// <exception cref="Exception">Whatever the child kernel raises mid-stream — e.g. <see cref="OverflowException"/>
        /// from a Decimal child's arithmetic, or a <c>Call</c> node's delegate — propagates unchanged after the partially
        /// written result is disposed (the declines above are checked first, so no exception means "fall back").</exception>
        [SkipLocalsInit]
        private unsafe NDArray TryStreamAxisBoolFold(NDExprProgram program, NDArray[] inputs, in StreamedArray array, int axis,
            NDExprReduceKind kind, NPTypeCode accType)
        {
            bool any = kind == NDExprReduceKind.Any;
            bool all = kind == NDExprReduceKind.All;
            bool count = kind == NDExprReduceKind.Sum && accType == NPTypeCode.Int64;
            if (!(any || all || count))
                return null;

            // Stream the tested bool operand itself when the child is the factories' `x != 0` over a bool x (see
            // TryStreamBoolFold), else the child as written.
            // A float16 operand is np.any's / np.count_nonzero's own statement, as in the flat fold.
            if (program.TestsFloat16)
                return null;
            var child = program.NonzeroBoolOperandProgram ?? program.ChildElementwiseProgram;
            if (child?.Kernel is null || child.ResultType != NPTypeCode.Boolean)
                return null;

            var (outer, axisSize, inner) = array.Around(axis);
            if (inner > int.MaxValue)
                return null;   // the slab folds index one slab with an int span; the function handles the giant case

            var ops = child.IteratorOperands(inputs);
            byte* leaf = BoolsInPlace(child, ops, array);
            NDExprChildStream stream = default;
            byte* scratch = null;
            if (leaf == null)
            {
                int bytes = NDExprChildStream.StackBytes(child, ops, array);
                byte* memory = stackalloc byte[bytes];
                stream = new NDExprChildStream(child, inputs, ops, array, memory, bytes);
                scratch = stream.Scratch;
            }

            // Uninitialized: every output is written (Any / All seed their slab, the count clears its own). Disposed on an
            // exception so a failing kernel does not strand its buffer.
            NDArray result = null;
            try
            {
                result = NewArray(accType, array.Reduced(axis, keepdims: false), false);
                NDExpr.StreamingReductions++;
                byte* dst = (byte*)result.Address;
                if (inner == 1)
                    StreamBoolRows(ref stream, leaf, outer, axisSize, any, all, dst, scratch);
                else
                    StreamBoolSlabs(ref stream, leaf, outer, axisSize, inner, any, all, dst, scratch);
                return result;
            }
            catch
            {
                result?.Dispose();
                throw;
            }
            finally
            {
                stream.Dispose();
            }
        }

        /// <summary>
        /// The child bools at flat memory indices <c>[start, start + count)</c>: read IN PLACE from a bare bool leaf's
        /// own buffer when <paramref name="leaf"/> is set (the child's elements are its bytes), else produced into
        /// <paramref name="scratch"/> through the child kernel.
        /// </summary>
        /// <param name="stream">The bound bool stream (unused for a leaf).</param>
        /// <param name="leaf">The leaf's logical element 0, or null for a computed child.</param>
        /// <param name="start">Flat memory index of the first bool.</param>
        /// <param name="count">Number of bools (≤ <see cref="EvaluateStreamScratchBytes"/> for a computed child).</param>
        /// <param name="scratch">The stream's scratch block.</param>
        /// <returns>The address of the first requested bool (valid until the next fetch).</returns>
        /// <exception cref="Exception">Whatever the child kernel raises while producing a computed child's block (a leaf
        /// read never throws); the caller disposes its result and rethrows.</exception>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static unsafe byte* FetchBools(ref NDExprChildStream stream, byte* leaf, long start, long count, byte* scratch)
        {
            if (leaf != null)
                return leaf + start;
            stream.Produce(start, count, scratch);
            return scratch;
        }

        /// <summary>
        /// The reduced axis is the contiguous one: output <c>o</c> is the fold of the <paramref name="axisSize"/> bools of
        /// row <c>o</c>. Short rows are fetched many per scratch block and scanned one span at a time; a row longer than
        /// the scratch block is fetched in chunks, stopping at the chunk that decides an Any / All.
        /// </summary>
        /// <param name="stream">The bound bool stream.</param>
        /// <param name="leaf">A bare bool leaf read in place, or null to produce through <paramref name="stream"/>.</param>
        /// <param name="outer">Number of rows (= outputs).</param>
        /// <param name="axisSize">Row length (&gt; 0).</param>
        /// <param name="any">Fold logical OR (result bool).</param>
        /// <param name="all">Fold logical AND (result bool); neither = count (result int64).</param>
        /// <param name="dst">The result buffer (bool bytes, or int64 counts) — every output is written, none read.</param>
        /// <param name="scratch">The stream's scratch block (<see cref="EvaluateStreamScratchBytes"/> bytes).</param>
        /// <exception cref="Exception">Whatever the child kernel raises through <see cref="FetchBools"/>; outputs already
        /// written stay written — the caller disposes the whole result.</exception>
        private static unsafe void StreamBoolRows(ref NDExprChildStream stream, byte* leaf, long outer, long axisSize,
            bool any, bool all, byte* dst, byte* scratch)
        {
            long rowsPerBlock = EvaluateStreamScratchBytes / axisSize;
            if (rowsPerBlock >= 1)
            {
                for (long o = 0; o < outer; o += rowsPerBlock)
                {
                    long r = Math.Min(rowsPerBlock, outer - o);
                    byte* blk = FetchBools(ref stream, leaf, o * axisSize, r * axisSize, scratch);
                    for (long j = 0; j < r; j++)
                    {
                        // axisSize ≤ the scratch block here, so the int span length cannot overflow.
                        var row = new ReadOnlySpan<byte>(blk + j * axisSize, (int)axisSize);
                        if (any)
                            dst[o + j] = row.IndexOfAnyExcept((byte)0) >= 0 ? (byte)1 : (byte)0;
                        else if (all)
                            dst[o + j] = row.IndexOf((byte)0) < 0 ? (byte)1 : (byte)0;
                        else
                            ((long*)dst)[o + j] = axisSize - row.Count((byte)0);
                    }
                }

                return;
            }

            // Rows longer than the scratch block: chunk each row; an Any / All row stops at its deciding chunk.
            for (long o = 0; o < outer; o++)
            {
                long nonzero = 0;
                bool decided = false;
                for (long c = 0; c < axisSize && !decided; c += EvaluateStreamScratchBytes)
                {
                    int m = (int)Math.Min(EvaluateStreamScratchBytes, axisSize - c);
                    var chunk = new ReadOnlySpan<byte>(FetchBools(ref stream, leaf, o * axisSize + c, m, scratch), m);
                    if (any)
                        decided = chunk.IndexOfAnyExcept((byte)0) >= 0;
                    else if (all)
                        decided = chunk.IndexOf((byte)0) >= 0;
                    else
                        nonzero += m - chunk.Count((byte)0);
                }

                if (any)
                    dst[o] = decided ? (byte)1 : (byte)0;
                else if (all)
                    dst[o] = decided ? (byte)0 : (byte)1;
                else
                    ((long*)dst)[o] = nonzero;
            }
        }

        /// <summary>
        /// An outer axis is reduced: output slab <c>o</c> (<paramref name="inner"/> outputs) folds the
        /// <paramref name="axisSize"/> input slabs <c>(o·axisSize + k)·inner</c> element by element. Consecutive slabs are
        /// fetched many per scratch block and combined with <see cref="Vector{T}"/> byte operations: Any / All accumulate
        /// straight into the bool result (identity-seeded, kept 0 / 1) and stop once every output of the slab is decided;
        /// the count accumulates into byte counters flushed into the int64 result every 255 slabs (a byte cannot overflow
        /// in between).
        /// </summary>
        /// <param name="stream">The bound bool stream.</param>
        /// <param name="leaf">A bare bool leaf read in place, or null to produce through <paramref name="stream"/>.</param>
        /// <param name="outer">Number of output slabs.</param>
        /// <param name="axisSize">Slabs per output (&gt; 0).</param>
        /// <param name="inner">Slab length (&gt; 1, ≤ <see cref="int.MaxValue"/> — the caller declines longer slabs).</param>
        /// <param name="any">Fold logical OR (result bool).</param>
        /// <param name="all">Fold logical AND (result bool); neither = count (result int64).</param>
        /// <param name="dst">The result buffer (bool bytes, or int64 counts), uninitialized on entry — every output is seeded here.</param>
        /// <param name="scratch">The stream's scratch block (<see cref="EvaluateStreamScratchBytes"/> bytes).</param>
        /// <exception cref="OutOfMemoryException">A count's byte-counter row (<paramref name="inner"/> bytes) cannot be
        /// allocated.</exception>
        /// <exception cref="Exception">Whatever the child kernel raises through <see cref="FetchBools"/>; the caller
        /// disposes the partially written result.</exception>
        private static unsafe void StreamBoolSlabs(ref NDExprChildStream stream, byte* leaf, long outer, long axisSize,
            long inner, bool any, bool all, byte* dst, byte* scratch)
        {
            bool count = !any && !all;
            int n = (int)inner;   // the caller declined inner > int.MaxValue
            // Byte counters for the count (one per inner position), flushed before they can wrap. Allocated per call and
            // only for the count (inner bytes — an eighth of the int64 output slab); Any / All accumulate in the bool
            // result itself.
            byte[] counters = count ? new byte[n] : null;
            fixed (byte* cnt = counters)
            {
                for (long o = 0; o < outer; o++)
                {
                    long* counts = (long*)dst + o * inner;
                    byte* acc = count ? cnt : dst + o * inner;
                    // Identity: Any false, All true, count 0 (the byte counters are zero after every flush already; the
                    // fill keeps the invariant explicit). The count's int64 outputs are uninitialized memory the flushes
                    // ADD into, so they start at 0 here.
                    new Span<byte>(acc, n).Fill(all ? (byte)1 : (byte)0);
                    if (count)
                        new Span<long>(counts, n).Clear();
                    long pending = 0;   // count: slabs added into the byte counters since the last flush

                    if (inner <= EvaluateStreamScratchBytes)
                    {
                        long slabsPerBlock = EvaluateStreamScratchBytes / inner;
                        for (long k = 0; k < axisSize; k += slabsPerBlock)
                        {
                            long kc = Math.Min(slabsPerBlock, axisSize - k);
                            byte* blk = FetchBools(ref stream, leaf, (o * axisSize + k) * inner, kc * inner, scratch);
                            for (long j = 0; j < kc; j++)
                            {
                                CombineBoolSlab(acc, blk + j * inner, inner, any, all);
                                if (count && ++pending == 255)
                                {
                                    FlushByteCounters(counts, cnt, inner);
                                    pending = 0;
                                }
                            }

                            // Once every output of the slab is decided (Any: all true, All: all false) no later slab can
                            // change it; checking once per block costs one inner-byte scan per ~8 KB produced.
                            if (!count && SlabDecided(acc, n, any))
                                break;
                        }
                    }
                    else
                    {
                        // A slab longer than the scratch block: fetch and combine it chunk by chunk.
                        for (long k = 0; k < axisSize; k++)
                        {
                            long slab = (o * axisSize + k) * inner;
                            for (long c = 0; c < inner; c += EvaluateStreamScratchBytes)
                            {
                                long m = Math.Min(EvaluateStreamScratchBytes, inner - c);
                                CombineBoolSlab(acc + c, FetchBools(ref stream, leaf, slab + c, m, scratch), m, any, all);
                            }

                            if (count && ++pending == 255)
                            {
                                FlushByteCounters(counts, cnt, inner);
                                pending = 0;
                            }
                            else if (!count && SlabDecided(acc, n, any))
                            {
                                break;
                            }
                        }
                    }

                    if (count && pending > 0)
                        FlushByteCounters(counts, cnt, inner);
                }
            }
        }

        /// <summary>
        /// Is every output of an Any / All accumulator slab already final? Any is final once every byte is 1 (no later
        /// OR can clear it), All once every byte is 0 (no later AND can set it). The accumulator holds only 0 / 1.
        /// </summary>
        /// <param name="acc">The 0 / 1 accumulator slab.</param>
        /// <param name="n">Its length.</param>
        /// <param name="any">True for Any (final = all ones), false for All (final = all zeros).</param>
        /// <returns>Whether no further slab can change any output of the slab.</returns>
        private static unsafe bool SlabDecided(byte* acc, int n, bool any)
            => any ? new ReadOnlySpan<byte>(acc, n).IndexOf((byte)0) < 0
                   : new ReadOnlySpan<byte>(acc, n).IndexOf((byte)1) < 0;

        /// <summary>
        /// Fold <paramref name="n"/> bools at <paramref name="src"/> into the 0 / 1 byte accumulator <paramref name="acc"/>:
        /// OR (Any), AND (All), or +1 per nonzero (count — byte counters the caller flushes before 255 additions). Any
        /// nonzero source byte counts as True (NumPy's truthiness), and the accumulator stays 0 / 1 for Any / All.
        /// </summary>
        /// <param name="acc">The accumulator (n bytes).</param>
        /// <param name="src">The produced bools (n bytes).</param>
        /// <param name="n">Element count.</param>
        /// <param name="any">OR.</param>
        /// <param name="all">AND; neither = count.</param>
        private static unsafe void CombineBoolSlab(byte* acc, byte* src, long n, bool any, bool all)
        {
            long i = 0;
            if (Vector.IsHardwareAccelerated)
            {
                int w = Vector<byte>.Count;
                var one = Vector<byte>.One;
                // nz = (src != 0) as 0 / 1 bytes; one loop per fold so the operation is not re-chosen per vector.
                if (any)
                {
                    for (; i + w <= n; i += w)
                    {
                        var nz = ~Vector.Equals(Unsafe.ReadUnaligned<Vector<byte>>(src + i), Vector<byte>.Zero) & one;
                        Unsafe.WriteUnaligned(acc + i, Unsafe.ReadUnaligned<Vector<byte>>(acc + i) | nz);
                    }
                }
                else if (all)
                {
                    for (; i + w <= n; i += w)
                    {
                        var nz = ~Vector.Equals(Unsafe.ReadUnaligned<Vector<byte>>(src + i), Vector<byte>.Zero) & one;
                        Unsafe.WriteUnaligned(acc + i, Unsafe.ReadUnaligned<Vector<byte>>(acc + i) & nz);
                    }
                }
                else
                {
                    for (; i + w <= n; i += w)
                    {
                        var nz = ~Vector.Equals(Unsafe.ReadUnaligned<Vector<byte>>(src + i), Vector<byte>.Zero) & one;
                        Unsafe.WriteUnaligned(acc + i, Unsafe.ReadUnaligned<Vector<byte>>(acc + i) + nz);
                    }
                }
            }

            for (; i < n; i++)
            {
                byte nz = src[i] != 0 ? (byte)1 : (byte)0;
                acc[i] = any ? (byte)(acc[i] | nz) : all ? (byte)(acc[i] & nz) : (byte)(acc[i] + nz);
            }
        }

        /// <summary>
        /// Add the byte counters into the int64 counts and zero them (the count's overflow guard: a byte holds at most 255
        /// additions, so the caller flushes at least that often).
        /// </summary>
        /// <param name="counts">The int64 result counts for the slab (n values).</param>
        /// <param name="counters">The byte counters (n bytes), zeroed on return.</param>
        /// <param name="n">Element count.</param>
        private static unsafe void FlushByteCounters(long* counts, byte* counters, long n)
        {
            for (long i = 0; i < n; i++)
                counts[i] += counters[i];
            new Span<byte>(counters, checked((int)n)).Clear();
        }

        /// <summary>
        /// Largest block the in-place bool-leaf scan hands one span primitive: spans are int-length, so an operand past
        /// 2 GiB is folded in 1 GiB pieces. The pieces cost nothing measurable — the scan is bandwidth-bound — and an
        /// Any / All still stops inside the first piece that decides it.
        /// </summary>
        private const int BoolScanChunkBytes = 1 << 30;

        /// <summary>
        /// Fold one block of bools (one byte each, any nonzero byte is True — NumPy's truthiness, so a bool array
        /// holding a raw byte 2 counts as True here exactly as in the fold kernel's <c>x != 0</c>) into a streamed
        /// <c>Any</c> / <c>All</c> / count reduction.
        /// </summary>
        /// <param name="block">The bools to fold.</param>
        /// <param name="any">Folding logical OR: the first True decides the reduction.</param>
        /// <param name="all">Folding logical AND: the first False decides the reduction.</param>
        /// <param name="nonzero">The running count of True elements; advanced only when neither
        /// <paramref name="any"/> nor <paramref name="all"/> is set.</param>
        /// <param name="slot">The accumulator slot; written ONLY when this block decides the reduction.</param>
        /// <returns>True when <paramref name="block"/> decided the whole reduction (the caller must stop scanning:
        /// <paramref name="slot"/> already holds the answer); false to continue with the next block.</returns>
        private static unsafe bool FoldBoolBlock(ReadOnlySpan<byte> block, bool any, bool all, ref long nonzero, byte* slot)
        {
            if (any)
            {
                // logical_or: the first true element decides the whole reduction.
                if (block.IndexOfAnyExcept((byte)0) < 0)
                    return false;
                *slot = 1;
                return true;
            }

            if (all)
            {
                // logical_and: the first false element decides the whole reduction.
                if (block.IndexOf((byte)0) < 0)
                    return false;
                *slot = 0;
                return true;
            }

            nonzero += block.Length - block.Count((byte)0);
            return false;
        }

        /// <summary>
        /// A fresh, writeable 0-d array of <paramref name="t"/> holding the accumulator slot's value.
        /// </summary>
        /// <param name="slot">The 16-byte accumulator slot (value at offset 0, dtype <paramref name="t"/>).</param>
        /// <param name="t">The accumulator / result dtype.</param>
        /// <returns>The 0-d result.</returns>
        private unsafe NDArray ScalarFromSlot(byte* slot, NPTypeCode t)
        {
            var r = NewArray(t, Shape.NewScalar(), false);
            NDIterCasting.ConvertValue(slot, (byte*)r.Address + (long)r.Shape.offset * t.SizeOf(), t, t);
            return r;
        }

        /// <summary>
        /// Produce <paramref name="count"/> child elements starting at flat index <paramref name="start"/> straight
        /// into <paramref name="dst"/>, one kernel call per <see cref="NDExprChildStream.Block"/> (the kernel handles
        /// any count, but bounding it keeps each call's operand streams prefetch-friendly and uniform with the rest).
        /// </summary>
        /// <param name="stream">The bound stream.</param>
        /// <param name="start">First flat element index.</param>
        /// <param name="count">Number of elements to produce.</param>
        /// <param name="dst">Destination (contiguous, child dtype).</param>
        /// <param name="elemSize">Child element size in bytes.</param>
        private static unsafe void ProduceBlocked(ref NDExprChildStream stream, long start, long count, byte* dst, int elemSize)
        {
            for (long k = 0; k < count; k += stream.Block)
            {
                long m = Math.Min(stream.Block, count - k);
                stream.Produce(start + k, m, dst + k * elemSize);
            }
        }

        /// <summary>
        /// float64 pairwise sum of child elements <c>[start, start + count)</c>, bit-identical to
        /// <c>pairwise_sum</c> over the same range of the materialized child: above the scratch capacity it splits
        /// exactly as the fold does (<c>left = count/2 − (count/2)%8</c>, left subtree first), and at or below it
        /// evaluates the range into scratch and hands it to the fold, which continues the SAME recursion.
        /// </summary>
        /// <param name="stream">The bound stream (FoldDouble set).</param>
        /// <param name="start">First flat element index of the range.</param>
        /// <param name="count">Range length (&gt; 0).</param>
        /// <returns>The pairwise sum of the range.</returns>
        private static unsafe double StreamPairwiseDouble(ref NDExprChildStream stream, long start, long count)
        {
            if (count <= stream.Block)
            {
                stream.Produce(start, count, stream.Scratch);
                return stream.FoldDouble(stream.Scratch, count, 1);
            }

            long left = count / 2;
            left -= left % 8;
            // Left subtree fully before the right one: each leaf's fold consumes the scratch before the next
            // leaf overwrites it, and the two sums are added as the fold adds its own halves.
            double l = StreamPairwiseDouble(ref stream, start, left), r = StreamPairwiseDouble(ref stream, start + left, count - left);
            return ILKernelGenerator.AddPartialSums(l, r);
        }

        /// <summary>
        /// float32 twin of <see cref="StreamPairwiseDouble"/> — accumulates in float32 exactly like NumPy's
        /// <c>FLOAT_pairwise_sum</c> (C# <c>float + float</c> is a single-precision IEEE add).
        /// </summary>
        /// <param name="stream">The bound stream (FoldSingle set).</param>
        /// <param name="start">First flat element index of the range.</param>
        /// <param name="count">Range length (&gt; 0).</param>
        /// <returns>The float32 pairwise sum of the range.</returns>
        private static unsafe float StreamPairwiseSingle(ref NDExprChildStream stream, long start, long count)
        {
            if (count <= stream.Block)
            {
                stream.Produce(start, count, stream.Scratch);
                return stream.FoldSingle(stream.Scratch, count, 1);
            }

            long left = count / 2;
            left -= left % 8;
            float l = StreamPairwiseSingle(ref stream, start, left), r = StreamPairwiseSingle(ref stream, start + left, count - left);
            return ILKernelGenerator.AddPartialSums(l, r);
        }

        /// <summary>
        /// complex128 pairwise sum of child complexes <c>[start, start + count)</c> as <c>[re, im]</c>. The complex
        /// fold halves the interleaved DOUBLE count (NumPy's <c>CDOUBLE_pairwise_sum</c> works on <c>2n</c>
        /// doubles), so its split is <c>left = (count − count%8) / 2</c> complexes — mirrored here, NOT the real
        /// folds' rule; subtree sums combine component-wise (one <c>Vector128</c> add, as the fold's own).
        /// </summary>
        /// <param name="stream">The bound stream (FoldComplex set).</param>
        /// <param name="start">First flat complex index of the range.</param>
        /// <param name="count">Range length in complexes (&gt; 0).</param>
        /// <returns><c>[reSum, imSum]</c> of the range.</returns>
        private static unsafe Vector128<double> StreamPairwiseComplex(ref NDExprChildStream stream, long start, long count)
        {
            if (count <= stream.Block)
            {
                stream.Produce(start, count, stream.Scratch);
                return stream.FoldComplex(stream.Scratch, count, 16);
            }

            long left = (count - count % 8) / 2;
            Vector128<double> l = StreamPairwiseComplex(ref stream, start, left), r = StreamPairwiseComplex(ref stream, start + left, count - left);
            return Vector128.ConditionalSelect(Vector128.Equals(l, l), Vector128.Add(l, r), l);   // of two NaNs in a part the left one, the complex fold's
        }

        /// <summary>
        /// PINNED axis reduction (reduced axis innermost, <c>inner == 1</c>): <c>dst[o]</c> reduces the contiguous row
        /// <c>[o·axisSize, (o+1)·axisSize)</c> into <c>0 + pairwise(row)</c> — the engine seeds the output with +0 and the
        /// PINNED kernel adds the whole-row fold. Rows that fit the scratch are produced many at a time (one kernel call per
        /// block, not per row); longer rows stream through the pairwise recursion one row at a time.
        /// </summary>
        /// <param name="stream">The bound stream (the sum fold bound).</param>
        /// <param name="childType">Double, Single or Complex.</param>
        /// <param name="outer">Number of rows (outputs).</param>
        /// <param name="axisSize">Row length (≥ 2 — a size-1 axis is the copy branch).</param>
        /// <param name="dst">The C-contiguous result buffer (<paramref name="outer"/> elements).</param>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static unsafe void StreamPinnedRows(ref NDExprChildStream stream, NPTypeCode childType,
            long outer, long axisSize, byte* dst)
        {
            int es = childType.SizeOf();
            if (axisSize > stream.Block)
            {
                // Long rows: each row is its own streamed flat reduction.
                for (long o = 0; o < outer; o++)
                    StreamRowInto(ref stream, childType, o * axisSize, axisSize, dst + o * es);
                return;
            }

            long rowsPer = stream.Block / axisSize;
            for (long o0 = 0; o0 < outer; o0 += rowsPer)
            {
                long rows = Math.Min(rowsPer, outer - o0);
                stream.Produce(o0 * axisSize, rows * axisSize, stream.Scratch);
                if (NumPyRowReduce.TrySumDense(childType, stream.Scratch, rows, axisSize, dst + o0 * es))
                    continue;
                switch (childType)
                {
                    case NPTypeCode.Double:
                    {
                        double* x = (double*)stream.Scratch;
                        double* d = (double*)dst + o0;
                        for (long r = 0; r < rows; r++, x += axisSize)
                        {
                            d[r] = 0d;
                            d[r] = d[r] + RowFoldDouble(ref stream, x, axisSize);
                        }

                        break;
                    }
                    case NPTypeCode.Single:
                    {
                        float* x = (float*)stream.Scratch;
                        float* d = (float*)dst + o0;
                        for (long r = 0; r < rows; r++, x += axisSize)
                        {
                            d[r] = 0f;
                            d[r] = d[r] + RowFoldSingle(ref stream, x, axisSize);
                        }

                        break;
                    }
                    default: // Complex sum
                    {
                        double* x = (double*)stream.Scratch;
                        double* d = (double*)dst + 2 * o0;
                        for (long r = 0; r < rows; r++, x += 2 * axisSize, d += 2)
                        {
                            Vector128.Store(Vector128<double>.Zero, d);
                            Vector128.Store(Vector128.Add(Vector128.Load(d), RowFoldComplex(ref stream, x, axisSize)), d);
                        }

                        break;
                    }
                }
            }
        }

        /// <summary>
        /// Sum ONE run of the child, of any length, into <paramref name="dst"/>: <c>0 + pairwise(run)</c> through the streamed
        /// recursion. A row longer than the scratch, and the whole child when its only axis is reduced.
        /// </summary>
        /// <param name="stream">The bound stream (the sum fold bound).</param>
        /// <param name="childType">Double, Single or Complex.</param>
        /// <param name="start">Flat index of the run's first element.</param>
        /// <param name="count">Run length (&gt; 0).</param>
        /// <param name="dst">The output element.</param>
        /// <remarks>The slot is seeded with a RUNTIME zero and added to through memory, mirroring the PINNED kernel's
        /// <c>*out = *out + fold</c>: the -0.0 → +0.0 contract then does not depend on the JIT leaving a constant
        /// <c>0.0 + x</c> alone.</remarks>
        private static unsafe void StreamRowInto(ref NDExprChildStream stream, NPTypeCode childType,
            long start, long count, byte* dst)
        {
            switch (childType)
            {
                case NPTypeCode.Double:
                    *(double*)dst = 0d;
                    *(double*)dst = *(double*)dst + StreamPairwiseDouble(ref stream, start, count);
                    return;
                case NPTypeCode.Single:
                    *(float*)dst = 0f;
                    *(float*)dst = *(float*)dst + StreamPairwiseSingle(ref stream, start, count);
                    return;
                default: // Complex
                    Vector128.Store(Vector128<double>.Zero, (double*)dst);
                    Vector128.Store(Vector128.Add(Vector128.Load((double*)dst), StreamPairwiseComplex(ref stream, start, count)),
                        (double*)dst);
                    return;
            }
        }

        /// <summary>
        /// The float64 pairwise fold of one short, already-produced row. Rows below the fold's 8-element BASE
        /// threshold are summed inline with the fold's own BASE loop (<c>res = -0.0; res += x[k]</c>) — identical
        /// arithmetic, minus a delegate call per row, which dominates a many-short-rows reduction.
        /// </summary>
        /// <param name="stream">The bound stream (FoldDouble set).</param>
        /// <param name="x">The row's first element (in scratch).</param>
        /// <param name="m">Row length.</param>
        /// <returns><c>pairwise_sum(row)</c>.</returns>
        /// <remarks>
        /// The NaN of a row holding several is written out: once the running sum is NaN it stays (it is quiet already,
        /// from the addition that produced it). That is NumPy's BASE loop on win-amd64 (MSVC's <c>addsd res, x[k]</c>
        /// returns its first source) and the bits np.sum's fold gives for the same row. A plain <c>res += x[k]</c> here
        /// left the choice to RyuJIT, which swapped the commutative operands in this inlined copy: 112 of 21,320 rows of
        /// 2 to 7 elements holding two NaNs came back with the LATER NaN, so <c>np.evaluate(Sum(x, axis))</c> and
        /// np.sum of the same rows disagreed. Rows of 8 elements or more run the fold itself, the same compiled code as
        /// the materialize route.
        /// </remarks>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static unsafe double RowFoldDouble(ref NDExprChildStream stream, double* x, long m)
        {
            if (m < 8)
            {
                double res = -0.0;
                for (long k = 0; k < m; k++)
                    if (!double.IsNaN(res))
                        res += x[k];
                return res;
            }

            return stream.FoldDouble(x, m, 1);
        }

        /// <summary>float32 twin of <see cref="RowFoldDouble"/> (BASE seed <c>-0.0f</c>, float32 adds, the running sum's
        ///     NaN kept as written out there).</summary>
        /// <param name="stream">The bound stream (FoldSingle set).</param>
        /// <param name="x">The row's first element (in scratch).</param>
        /// <param name="m">Row length.</param>
        /// <returns><c>pairwise_sum(row)</c> in float32.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static unsafe float RowFoldSingle(ref NDExprChildStream stream, float* x, long m)
        {
            if (m < 8)
            {
                float res = -0.0f;
                for (long k = 0; k < m; k++)
                    if (!float.IsNaN(res))
                        res += x[k];
                return res;
            }

            return stream.FoldSingle(x, m, 1);
        }

        /// <summary>
        /// complex128 twin of <see cref="RowFoldDouble"/>: rows below the complex fold's 4-complex BASE threshold
        /// are summed inline component-wise from a <c>(-0.0, -0.0)</c> seed, exactly the fold's BASE loop.
        /// </summary>
        /// <param name="stream">The bound stream (FoldComplex set).</param>
        /// <param name="x">The row's first complex, as interleaved <c>(re, im)</c> doubles.</param>
        /// <param name="m">Row length in complexes.</param>
        /// <returns><c>[reSum, imSum]</c> of the row.</returns>
        /// <remarks>
        /// Each part keeps its running sum's NaN, written out as in <see cref="RowFoldDouble"/>: the bits of the emitted
        /// complex fold np.sum runs (one <c>[re, im]</c> vector add a complex, the running sum its first source). The plain
        /// <c>re += x; im += y</c> came back with the later NaN in both parts. NumPy's MSVC loop keeps the running sum's NaN
        /// in the real part but the element's in the imaginary part, which neither route reproduces (pinned by
        /// <c>OpenBugsReductionTests.Sum_Complex128_ShortRun_KeepsNumPysNaNPerPart</c>); this copy follows the fold
        /// so that streaming stays the materialize route's bits.
        /// </remarks>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static unsafe Vector128<double> RowFoldComplex(ref NDExprChildStream stream, double* x, long m)
        {
            if (m < 4)
            {
                double re = -0.0, im = -0.0;
                for (long k = 0; k < m; k++)
                {
                    if (!double.IsNaN(re))
                        re += x[2 * k];
                    if (!double.IsNaN(im))
                        im += x[2 * k + 1];
                }

                return Vector128.Create(re, im);
            }

            return stream.FoldComplex(x, m, 16);
        }

        /// <summary>
        /// SLAB axis sum (outer reduced axis, <c>inner &gt; 1</c>): every output element starts at +0 — what the engine
        /// seeds, so an all-negative-zero column still yields +0 — and adds the child's slabs in increasing axis index:
        /// <c>out[o, i] = ((0 + x[o,0,i]) + x[o,1,i]) + …</c>, NumPy's streaming SLAB loop.
        /// Each output element's operation sequence is independent of the others, so the loops are ordered for
        /// locality: a narrow slab set is produced many slabs per kernel call, a wide one block by block with the
        /// output block kept hot across the whole axis.
        /// </summary>
        /// <param name="stream">The bound stream.</param>
        /// <param name="childType">Double, Single or Complex.</param>
        /// <param name="outer">Product of the dimensions before the reduced axis.</param>
        /// <param name="axisSize">Reduced axis length.</param>
        /// <param name="inner">Product of the dimensions after the reduced axis (&gt; 1).</param>
        /// <param name="dst">The C-contiguous result buffer (<c>outer·inner</c> elements).</param>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static unsafe void StreamSlabs(ref NDExprChildStream stream, NPTypeCode childType,
            long outer, long axisSize, long inner, byte* dst)
        {
            // Complex slabs accumulate as interleaved doubles: a component-wise add is exactly the complex add.
            int lanesPerElem = childType == NPTypeCode.Complex ? 2 : 1;
            int es = childType.SizeOf();

            if (inner <= stream.Block)
            {
                long slabsPer = stream.Block / inner;
                for (long o = 0; o < outer; o++)
                {
                    byte* d = dst + o * inner * es;
                    new Span<byte>(d, checked((int)(inner * es))).Clear();   // +0 in every lane; inner fits the scratch
                    for (long j0 = 0; j0 < axisSize; j0 += slabsPer)
                    {
                        long jc = Math.Min(slabsPer, axisSize - j0);
                        stream.Produce((o * axisSize + j0) * inner, jc * inner, stream.Scratch);
                        for (long t = 0; t < jc; t++)
                            Accumulate(d, stream.Scratch + t * inner * es, inner * lanesPerElem, childType);
                    }
                }

                return;
            }

            for (long o = 0; o < outer; o++)
            {
                for (long ib = 0; ib < inner; ib += stream.Block)
                {
                    long m = Math.Min(stream.Block, inner - ib);
                    byte* d = dst + (o * inner + ib) * es;
                    new Span<byte>(d, checked((int)(m * es))).Clear();
                    for (long j = 0; j < axisSize; j++)
                    {
                        stream.Produce((o * axisSize + j) * inner + ib, m, stream.Scratch);
                        Accumulate(d, stream.Scratch, m * lanesPerElem, childType);
                    }
                }
            }
        }

        /// <summary>
        /// <c>d[k] = d[k] + x[k]</c> for <paramref name="count"/> lanes. Lanes are independent, so the portable
        /// <see cref="Vector{T}"/> body is per-lane identical to the scalar statement (no reassociation).
        /// </summary>
        /// <param name="d">Accumulator lanes (read-modify-write).</param>
        /// <param name="x">The slab's values.</param>
        /// <param name="count">Number of lanes.</param>
        /// <param name="childType">Double, Single or Complex (Complex lanes are doubles).</param>
        private static unsafe void Accumulate(byte* d, byte* x, long count, NPTypeCode childType)
        {
            if (childType == NPTypeCode.Single)
                AccumulateLanes((float*)d, (float*)x, count);
            else
                AccumulateLanes((double*)d, (double*)x, count);
        }

        /// <summary>
        /// Typed lane loop behind <see cref="Accumulate"/>: <see cref="Vector{T}"/> strides then a scalar tail. Each
        /// lane performs exactly one IEEE add per slab — the same operation, in the same order, as the engine's SLAB kernel.
        /// </summary>
        /// <typeparam name="T">float or double.</typeparam>
        /// <param name="d">Accumulator lanes.</param>
        /// <param name="x">The slab's values.</param>
        /// <param name="count">Number of lanes.</param>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static unsafe void AccumulateLanes<T>(T* d, T* x, long count) where T : unmanaged, INumber<T>
        {
            long i = 0;
            if (Vector.IsHardwareAccelerated && count >= Vector<T>.Count)
            {
                int w = Vector<T>.Count;
                // Unaligned reads/writes: the scratch block and the output are not vector-aligned in general.
                for (; i <= count - w; i += w)
                    Unsafe.WriteUnaligned(d + i,
                        Unsafe.ReadUnaligned<Vector<T>>(d + i) + Unsafe.ReadUnaligned<Vector<T>>(x + i));
            }

            for (; i < count; i++)
                d[i] = d[i] + x[i];
        }
    }
}

namespace NumSharp.Backends.Iteration
{
    public abstract partial class NDExpr
    {
        /// <summary>
        /// Test / diagnostics hook: when set on the current thread, np.evaluate SKIPS the streaming (no-temp)
        /// exact reductions (DefaultEngine.Evaluate.Stream.cs) and materializes the reduced child as the M1/M2
        /// paths always did. It exists so a test can reduce the same tree BOTH ways and prove the results are
        /// byte-identical — the whole safety claim of the streaming path. Thread-static so a parallel test never
        /// perturbs another's run.
        /// </summary>
        [System.ThreadStatic] internal static bool DisableStreamingReduce;

        /// <summary>
        /// Test / diagnostics hook: incremented (on the current thread) each time a flat or axis reduction is
        /// actually computed by the streaming path. A test resets it, evaluates, and asserts it moved — proving
        /// the fast path ENGAGED rather than silently falling back to materialization (which would still give the
        /// right answer and hide a dead optimization). Thread-static for the same reason as
        /// <see cref="DisableStreamingReduce"/>.
        /// </summary>
        [System.ThreadStatic] internal static int StreamingReductions;
    }
}
