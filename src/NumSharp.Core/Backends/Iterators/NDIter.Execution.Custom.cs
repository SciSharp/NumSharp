using System;
using System.Globalization;
using System.Numerics;
using System.Reflection.Emit;
using System.Runtime.CompilerServices;
using NumSharp.Backends.Kernels;

// =============================================================================
// NDIter.Execution.Custom.cs — Tier 3A / 3B / 3C entry points for user-defined
// inner-loop kernels. All three routes funnel into the same
// NDIterRef.ForEach(NDInnerLoopFunc, aux) driver; only kernel creation
// differs.
//
//   Tier 3A (ExecuteRawIL)        — caller emits the entire IL body
//   Tier 3B (ExecuteElementWise)  — caller emits per-element scalar + vector
//                                  bodies; the factory wraps them in the
//                                  4×-unrolled SIMD + scalar-strided shell
//   Tier 3C (ExecuteExpression)   — caller composes an NDExpr tree which is
//                                  compiled to a Tier-3B kernel
//
// All entry points validate that the iterator's NOp matches the operand type
// array length so common mistakes fail fast.
// =============================================================================

namespace NumSharp.Backends.Iteration
{
    public unsafe ref partial struct NDIterRef
    {
        // =====================================================================
        // Tier 3A — Raw IL escape hatch
        // =====================================================================

        /// <summary>
        /// Compile and run a user-authored inner-loop kernel. The delegate
        /// signature is <see cref="NDInnerLoopFunc"/>; the body must emit
        /// its own <c>ret</c>. Cached by <paramref name="cacheKey"/>, so the
        /// IL generator is invoked exactly once per key.
        /// </summary>
        /// <remarks>
        /// The caller is responsible for cacheKey uniqueness: two different
        /// IL bodies compiled under the same key will silently alias.
        /// </remarks>
        public void ExecuteRawIL(Action<ILGenerator> emitBody, string cacheKey, void* auxdata = null)
        {
            if (emitBody is null) throw new ArgumentNullException(nameof(emitBody));
            var kernel = DirectILKernelGenerator.CompileRawInnerLoop(emitBody, cacheKey);
            ForEach(kernel, auxdata);
        }

        // =====================================================================
        // Tier 3B — Templated inner loop
        // =====================================================================

        /// <summary>
        /// Compile and run an element-wise kernel using user-supplied scalar
        /// and optional vector emit bodies. The factory wraps the bodies in
        /// a 4×-unrolled SIMD loop (when the operand types allow) plus a
        /// scalar-strided fallback for non-contiguous inner axes.
        /// </summary>
        /// <param name="operandTypes">
        /// [input0, input1, ..., output] — one entry per iterator operand.
        /// Length must equal <see cref="NOp"/>.
        /// </param>
        /// <param name="scalarBody">
        /// Per-element IL body. On entry, stack holds the N input values
        /// (operand 0 deepest, operand N-1 on top). On exit, stack must hold
        /// exactly one value of the output dtype.
        /// </param>
        /// <param name="vectorBody">
        /// Per-vector IL body (optional). When supplied AND all operand
        /// dtypes are identical AND SIMD-capable, emitted as the fast path.
        /// Stack contract mirrors <paramref name="scalarBody"/> but with
        /// <c>Vector{W}&lt;T&gt;</c> in place of scalar values.
        /// </param>
        /// <param name="cacheKey">Unique identifier for this kernel.</param>
        public void ExecuteElementWise(
            NPTypeCode[] operandTypes,
            Action<ILGenerator> scalarBody,
            Action<ILGenerator>? vectorBody,
            string cacheKey)
        {
            if (operandTypes is null) throw new ArgumentNullException(nameof(operandTypes));

            // A trailing ARRAYMASK operand (NumPy ufunc where= convention:
            // op[nop] = wheremask) is driven by ForEach's masked inner loop,
            // not by the kernel — the kernel compiles over the data operands
            // only, so operandTypes excludes the mask slot.
            int kernelNOp = _state->NOp;
            if (_state->MaskOp == kernelNOp - 1 && operandTypes.Length == kernelNOp - 1)
                kernelNOp--;

            if (operandTypes.Length != kernelNOp)
                throw new ArgumentException(
                    string.Create(CultureInfo.InvariantCulture, $"operandTypes length ({operandTypes.Length}) must match iterator NOp ({_state->NOp})."),
                    nameof(operandTypes));

            // A where= ufunc over narrow strided rows: the masked 2-D block kernel runs the whole
            // coalesced block in ONE call (the mask riding as its trailing operand) instead of the
            // per-row masked driver — see DirectILKernelGenerator.InnerLoop2D.Masked.cs.
            if (kernelNOp == _state->NOp - 1 && Is2DMaskedElementwiseShape()
                && TryExecute2DMasked(operandTypes, scalarBody, vectorBody, cacheKey))
                return;

            var kernel = DirectILKernelGenerator.CompileInnerLoop(operandTypes, scalarBody, vectorBody, cacheKey);
            ForEach(kernel);
        }

        /// <summary>
        /// Packed-key form of <see cref="ExecuteElementWise(NPTypeCode[], Action{ILGenerator}, Action{ILGenerator}?, string)"/>
        /// for the production ufunc routes: a cache hit runs the kernel without building a
        /// string or touching <paramref name="operandTypes"/> beyond its length; a miss
        /// compiles under the equivalent string key (see <see cref="InnerLoopKernelKey"/>).
        /// </summary>
        public void ExecuteElementWise(
            NPTypeCode[] operandTypes,
            Action<ILGenerator> scalarBody,
            Action<ILGenerator>? vectorBody,
            in InnerLoopKernelKey key)
            => ExecuteElementWise(operandTypes, scalarBody, vectorBody, key, auxdata: null);

        /// <summary>
        /// Packed-key <see cref="ExecuteElementWise(NPTypeCode[], Action{ILGenerator}, Action{ILGenerator}?, in InnerLoopKernelKey)"/>
        /// that also hands the 1-D inner-loop kernel an <paramref name="auxdata"/> cookie — the binary ufunc routes pass a
        /// <see cref="BroadcastNaNRule"/> there (see <see cref="DirectILKernelGenerator.EmitBroadcastNaNRegion"/>).
        /// </summary>
        /// <param name="operandTypes">Data-operand dtypes (inputs then output; a trailing ARRAYMASK operand excluded).</param>
        /// <param name="scalarBody">Per-element IL body.</param>
        /// <param name="vectorBody">Optional per-vector IL body.</param>
        /// <param name="key">The kernel's packed cache key.</param>
        /// <param name="auxdata">
        /// Cookie passed to every inner-loop call, or null. It must stay valid for the whole call. The 2-D block kernels
        /// (narrow strided rows, masked or not) do not receive it: they serve multi-axis iterations, which NumPy mostly
        /// BUFFERS into one contiguous call (the second operand's NaN everywhere, which the kernel bodies already give).
        /// The multi-axis broadcasts NumPy runs one region-rule call per row (unbuffered) or per buffer fill (a 0-d or
        /// size-1 operand stays at stride 0 in its buffered loop) are open bugs, pinned with NumPy's bits in
        /// <c>test/NumSharp.Tests/OpenBugs.NaNOperandOrder.cs</c>.
        /// </param>
        /// <exception cref="ArgumentNullException"><paramref name="operandTypes"/> is null.</exception>
        /// <exception cref="ArgumentException">The operand-type count does not match the iterator.</exception>
        public void ExecuteElementWise(
            NPTypeCode[] operandTypes,
            Action<ILGenerator> scalarBody,
            Action<ILGenerator>? vectorBody,
            in InnerLoopKernelKey key,
            void* auxdata)
        {
            if (operandTypes is null) throw new ArgumentNullException(nameof(operandTypes));

            ValidateElementWiseOperandCount(operandTypes.Length);

            if (Is2DElementwiseShape(out bool reversedRow) &&
                (!reversedRow || DirectILKernelGenerator.ServesReversedRows(operandTypes, vectorBody)) &&
                TryExecute2DElementwise(operandTypes, scalarBody, vectorBody, key, reversedRow))
                return;

            // The where= routes arrive here with a packed key and the mask as the trailing
            // operand: narrow strided rows take the masked 2-D block kernel, one call per block.
            if (operandTypes.Length == _state->NOp - 1 && Is2DMaskedElementwiseShape() &&
                TryExecute2DMasked(operandTypes, scalarBody, vectorBody, key))
                return;

            NDInnerLoopFunc kernel;
            if (HasReversedInnerRun(operandTypes.Length) &&
                DirectILKernelGenerator.ServesReversedRows(operandTypes, vectorBody))
            {
                // A reversed operand: the kernel's reversed-run variant (InnerLoop.Reversed.cs).
                if (!DirectILKernelGenerator.TryGetReversedRunInnerLoop(key, out kernel))
                    kernel = DirectILKernelGenerator.CompileReversedRunInnerLoop(operandTypes, scalarBody, vectorBody, key);
            }
            else if (!DirectILKernelGenerator.TryGetInnerLoop(key, out kernel))
            {
                kernel = DirectILKernelGenerator.CompileInnerLoop(operandTypes, scalarBody, vectorBody, key);
            }
            ForEach(kernel, auxdata);
        }

        /// <summary>
        /// Whether some kernel operand walks the inner axis REVERSED (element stride −1, <c>a[::-1]</c>) in an
        /// unbuffered external-loop iteration — the iterations that run a kernel's reversed-run variant
        /// (<see cref="DirectILKernelGenerator.CompileReversedRunInnerLoop"/>). Unbuffered, the inner strides are the
        /// operands' own and the same for every call, so the variant's reversed patterns cover every call; a buffered
        /// iteration hands the kernel buffer strides and keeps the plain kernel.
        /// </summary>
        /// <param name="kernelOperandCount">The kernel's operand count (a trailing where= mask, driven by ForEach, excluded).</param>
        /// <returns>True when an operand's inner element stride is −1.</returns>
        /// <remarks>A few stride reads per call, on the routes that already built an iterator.</remarks>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private bool HasReversedInnerRun(int kernelOperandCount)
        {
            uint f = _state->ItFlags;
            if ((f & (uint)NDIterFlags.BUFFER) != 0) return false;
            if ((f & (uint)NDIterFlags.EXLOOP) == 0) return false;
            int ndim = _state->NDim;
            if (ndim < 1) return false;
            int inner = ndim - 1;
            for (int op = 0; op < kernelOperandCount; op++)
            {
                if (_state->GetStride(inner, op) == -1)
                    return true;
            }
            return false;
        }

        /// <summary>
        /// The operand-count contract of <see cref="ExecuteElementWise(NPTypeCode[], Action{ILGenerator}, Action{ILGenerator}?, string)"/>
        /// (a trailing ARRAYMASK operand is driven by ForEach, not the kernel), shared by the
        /// packed-key forms so a hit never allocates the dtype array just to count it.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private void ValidateElementWiseOperandCount(int operandTypeCount)
        {
            int kernelNOp = _state->NOp;
            if (_state->MaskOp == kernelNOp - 1 && operandTypeCount == kernelNOp - 1)
                kernelNOp--;

            if (operandTypeCount != kernelNOp)
                throw new ArgumentException(
                    string.Create(CultureInfo.InvariantCulture, $"operandTypes length ({operandTypeCount}) must match iterator NOp ({_state->NOp})."),
                    "operandTypes");
        }

        // =====================================================================
        // 2-D coalesced-block fast path (narrow strided rows)
        // =====================================================================

        /// <summary>
        /// Type-independent gate for the <see cref="ND2DElementwiseKernel"/> route: a multi-axis
        /// iteration whose inner axis is element-contiguous for the output and contiguous OR
        /// broadcast (stride 1 or 0) for every input — a <c>m[:, :w]</c> column slice, a
        /// broadcast-row or broadcast-column operand (<c>add(A, col)</c>), a 0-d scalar against a
        /// strided view (<c>multiply(view, 2.0)</c>), a trailing-narrow N-D view, a doubly-strided
        /// <c>x[::2, :, :w]</c>, …. The ordinary per-chunk route drives these one row at a time
        /// under EXTERNAL_LOOP, paying the odometer advance AND the kernel's own SIMD-viability
        /// prologue PER ROW; the block kernel loops the outer axis itself, prologue once
        /// (docs/NDITER_2D_BLOCK_KERNEL.md).
        ///
        /// Which outer axes fold into the block is decided in
        /// <see cref="TryExecute2DElementwise"/> (the trailing mutually-contiguous ones; any
        /// leading remainder is walked per BLOCK, never per row), so this gate only has to look
        /// at the inner axis. NDIter's own iteration-order coalescing already merged every
        /// axis pair all operands walk contiguously, so the common contiguous case arrives 1-D
        /// and fails <c>NDim &gt;= 2</c> immediately; the callers only build an operand-type
        /// array when this returns true.
        /// </summary>
        /// <param name="hasReversedRow">
        /// Set when an input row is REVERSED (inner element stride −1, <c>m[:, ::-1]</c>). The gate admits such a row
        /// only for the caller to confirm that its kernel runs it as a reversed-run stage
        /// (<see cref="DirectILKernelGenerator.ServesReversedRows"/>): a kernel without one would reach its scalar block,
        /// where the per-row route still had the gather. Checked only when it is set, so a call without a reversed
        /// row pays nothing for it.
        /// </param>
        /// <returns>True when the iteration can run as 2-D blocks (subject to <paramref name="hasReversedRow"/>).</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private bool Is2DElementwiseShape(out bool hasReversedRow)
        {
            hasReversedRow = false;
            uint f = _state->ItFlags;
            if ((f & (uint)NDIterFlags.BUFFER) != 0) return false;        // cast/promote → buffered path
            if ((f & (uint)NDIterFlags.EXLOOP) == 0) return false;        // need the coalesced inner axis
            if ((f & (uint)NDIterFlags.ONEITERATION) != 0) return false;  // single chunk is already optimal
            int ndim = _state->NDim;
            if (ndim < 2) return false;                                   // 1-D is the single-chunk contig path
            if (_state->MaskOp >= 0) return false;                        // where= → ForEach masked driver

            int inner = ndim - 1;
            int nop = _state->NOp;
            // The output row must be element-contiguous — that is what lets the block kernel
            // SIMD-store each row in place.
            if (_state->GetStride(inner, nop - 1) != 1) return false;
            // Each input row is contiguous (a vector load), broadcast (one scalar per row) or
            // reversed (a load and a lane reversal, if the caller's kernel has the stage). A
            // genuinely strided inner axis keeps the per-chunk route, whose gather path serves it.
            for (int op = 0; op < nop - 1; op++)
            {
                long s = _state->GetStride(inner, op);
                if (s == -1)
                {
                    hasReversedRow = true;
                    continue;
                }
                if (s != 1 && s != 0) return false;
            }
            return true;
        }

        /// <summary>
        /// Compile (or fetch) and run the 2-D block kernel for an iteration
        /// <see cref="Is2DElementwiseShape"/> has already approved. The
        /// <paramref name="scalarBody"/>/<paramref name="vectorBody"/> are the SAME emit
        /// delegates the per-chunk kernel uses, so the two routes are byte-identical
        /// (element-wise ops carry no cross-element state, so looping the outer axis inside the
        /// kernel cannot change any result); a null <paramref name="vectorBody"/> or a
        /// non-SIMD dtype set gets the kernel's scalar 2-D block. Returns false — having touched
        /// nothing — only when runtime IL generation is unavailable.
        ///
        /// The trailing outer axes that EVERY operand walks contiguously
        /// (<c>stride[d] == stride[d+1] * shape[d+1]</c>, true for any trailing-narrow slice and
        /// for a broadcast operand's 0 == 0) fold into one <c>(outerCount, outerStride)</c> block,
        /// the innermost outer axis's stride reproducing the whole odometer's walk over them.
        /// Whatever leading axes remain (a doubly-strided <c>x[::2, :, :w]</c>, a per-plane
        /// broadcast) are walked here with a small odometer — one kernel call per block, so the
        /// per-row cost is gone regardless of rank. Data pointers traverse SOURCE-array memory,
        /// so strides scale by SrcElementSizes exactly as NDIter.ExternalLoopNext does (identical
        /// to ElementSizes on this unbuffered path).
        /// </summary>
        /// <param name="operandTypes">Inputs then the output.</param>
        /// <param name="scalarBody">Per-element body.</param>
        /// <param name="vectorBody">Optional per-vector body.</param>
        /// <param name="key">The kernel's packed key.</param>
        /// <param name="reversedRow">
        /// True when an input row is reversed (<see cref="Is2DElementwiseShape"/>, confirmed by the caller): the block
        /// kernel's reversed-run variant runs it; false keeps the plain kernel, its machine code unchanged.
        /// </param>
        /// <returns>True when the blocks ran (or there was nothing to run); false only when runtime IL is unavailable.</returns>
        /// <remarks>
        ///     An exception that leaves it marks the iteration failed (<see cref="MarkFailed"/>), so
        ///     <see cref="Dispose"/> clears the held buffers and discards the COPY_IF_OVERLAP write-backs instead of
        ///     writing them into the operands, as NumPy's <c>NpyIter_Deallocate</c> does when an error is set.
        /// </remarks>
        private bool TryExecute2DElementwise(
            NPTypeCode[] operandTypes,
            Action<ILGenerator> scalarBody,
            Action<ILGenerator>? vectorBody,
            in InnerLoopKernelKey key,
            bool reversedRow)
        {
            try
            {
                if (!DirectILKernelGenerator.Enabled) return false;

                // An empty iteration runs no block (see ForEach): with an empty LEADING axis the block below would
                // still be innerCount x outerCount elements of operands that hold none. Handled: there is nothing to
                // compute.
                if (_state->IterSize == 0) return true;

                int nop = _state->NOp;
                if (operandTypes.Length != nop) return false;                 // defensive (mask already excluded)

                int ndim = _state->NDim;
                int inner = ndim - 1;
                long* shape = _state->Shape;
                int* srcSizes = _state->SrcElementSizes;

                // The block starts at the innermost outer axis and grows outward while every operand
                // walks the next axis out as a continuation of it.
                int first = inner - 1;
                while (first > 0)
                {
                    bool contiguous = true;
                    for (int op = 0; op < nop; op++)
                    {
                        if (_state->GetStride(first - 1, op) != _state->GetStride(first, op) * shape[first])
                        {
                            contiguous = false;
                            break;
                        }
                    }
                    if (!contiguous) break;
                    first--;
                }

                long innerCount = shape[inner];
                long outerCount = 1;
                for (int d = first; d < inner; d++)
                    outerCount *= shape[d];

                long* innerStrides = stackalloc long[nop];
                long* outerStrides = stackalloc long[nop];
                for (int op = 0; op < nop; op++)
                {
                    innerStrides[op] = _state->GetStride(inner, op) * srcSizes[op];
                    outerStrides[op] = _state->GetStride(inner - 1, op) * srcSizes[op];
                }

                ND2DElementwiseKernel kernel;
                if (reversedRow)
                {
                    // A reversed input row: the block kernel's reversed-run variant (InnerLoop.Reversed.cs).
                    if (!DirectILKernelGenerator.TryGet2DReversedRunKernel(key, out kernel))
                        kernel = DirectILKernelGenerator.Compile2DReversedRunKernel(operandTypes, scalarBody, vectorBody, key);
                }
                else if (!DirectILKernelGenerator.TryGet2DKernel(key, out kernel))
                {
                    kernel = DirectILKernelGenerator.Compile2DElementwiseKernel(
                        operandTypes, scalarBody, vectorBody, key);
                }

                void** basePtrs = GetDataPtrArray();
                if (first == 0)
                {
                    kernel(basePtrs, innerStrides, innerCount, outerStrides, outerCount);
                    return true;
                }

                // Leading axes 0..first-1: a per-block odometer over a private copy of the pointers
                // (the iterator's own DataPtrs stay at the iteration start, as on the single-block
                // path).
                void** ptrs = stackalloc void*[nop];
                for (int op = 0; op < nop; op++)
                    ptrs[op] = basePtrs[op];
                long* coords = stackalloc long[first];
                for (int d = 0; d < first; d++)
                    coords[d] = 0;

                while (true)
                {
                    kernel(ptrs, innerStrides, innerCount, outerStrides, outerCount);

                    int axis = first - 1;
                    for (; axis >= 0; axis--)
                    {
                        if (++coords[axis] < shape[axis])
                        {
                            for (int op = 0; op < nop; op++)
                                ptrs[op] = (byte*)ptrs[op] + _state->GetStride(axis, op) * srcSizes[op];
                            break;
                        }
                        coords[axis] = 0;
                        for (int op = 0; op < nop; op++)
                            ptrs[op] = (byte*)ptrs[op] - _state->GetStride(axis, op) * (shape[axis] - 1) * srcSizes[op];
                    }
                    if (axis < 0)
                        break;
                }
                return true;
            }
            catch (Exception) when (MarkFailed())   // never entered: the filter only records the failure
            {
                throw;
            }
        }

        // =====================================================================
        // 2-D coalesced-block fast path — where= (ARRAYMASK) form
        // =====================================================================

        /// <summary>
        /// The <see cref="Is2DElementwiseShape"/> gate for a masked ufunc: the trailing ARRAYMASK
        /// operand is admitted when its inner axis is one byte per element (stride 1) or one
        /// byte per row (stride 0 — a <c>(rows, 1)</c> broadcast mask); every other condition is
        /// the unmasked gate's (unbuffered, EXTERNAL_LOOP, NDim ≥ 2, output row contiguous,
        /// inputs contiguous or broadcast). The masked block kernel folds the same trailing
        /// outer axes and walks any leading ones per block, exactly like the unmasked route.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private bool Is2DMaskedElementwiseShape()
        {
            uint f = _state->ItFlags;
            if ((f & (uint)NDIterFlags.BUFFER) != 0) return false;
            if ((f & (uint)NDIterFlags.EXLOOP) == 0) return false;
            if ((f & (uint)NDIterFlags.ONEITERATION) != 0) return false;
            int ndim = _state->NDim;
            if (ndim < 2) return false;
            int nop = _state->NOp;
            int maskOp = _state->MaskOp;
            if (maskOp != nop - 1) return false;

            int inner = ndim - 1;
            if (_state->GetStride(inner, nop - 2) != 1) return false;          // the output row
            for (int op = 0; op < nop - 2; op++)
            {
                long s = _state->GetStride(inner, op);
                if (s != 1 && s != 0) return false;
            }
            long ms = _state->GetStride(inner, maskOp);
            return ms == 1 || ms == 0;
        }

        /// <summary>
        /// Compile (or fetch) and run the masked 2-D block kernel for an iteration
        /// <see cref="Is2DMaskedElementwiseShape"/> has approved: the same axis folding and
        /// per-block odometer as <see cref="TryExecute2DElementwise"/>, over ALL operands (the
        /// mask included — its element size is one byte, so its byte strides are its element
        /// strides). Returns false, having touched nothing, only when runtime IL generation is
        /// unavailable.
        /// </summary>
        private bool TryExecute2DMasked(
            NPTypeCode[] operandTypes,
            Action<ILGenerator> scalarBody,
            Action<ILGenerator>? vectorBody,
            string cacheKey)
        {
            if (!DirectILKernelGenerator.Enabled) return false;
            if (operandTypes.Length != _state->NOp - 1) return false;
            Run2DMaskedBlocks(DirectILKernelGenerator.Compile2DMaskedElementwiseKernel(operandTypes, scalarBody, vectorBody, cacheKey));
            return true;
        }

        /// <summary>Packed-key form of <see cref="TryExecute2DMasked(NPTypeCode[], Action{ILGenerator}, Action{ILGenerator}?, string)"/> (a hit builds no string).</summary>
        private bool TryExecute2DMasked(
            NPTypeCode[] operandTypes,
            Action<ILGenerator> scalarBody,
            Action<ILGenerator>? vectorBody,
            in InnerLoopKernelKey key)
        {
            if (!DirectILKernelGenerator.Enabled) return false;
            if (operandTypes.Length != _state->NOp - 1) return false;
            Run2DMaskedBlocks(DirectILKernelGenerator.Compile2DMaskedElementwiseKernel(operandTypes, scalarBody, vectorBody, key));
            return true;
        }

        /// <summary>
        /// Drive a masked 2-D block kernel over the iteration: fold the trailing outer axes every
        /// operand (mask included) walks contiguously into one block and walk any leading axes
        /// per block — the <see cref="TryExecute2DElementwise"/> structure over all NOp operands.
        /// </summary>
        /// <remarks>
        ///     An exception that leaves it marks the iteration failed (<see cref="MarkFailed"/>), so
        ///     <see cref="Dispose"/> clears the held buffers and discards the COPY_IF_OVERLAP write-backs instead of
        ///     writing them into the operands, as NumPy's <c>NpyIter_Deallocate</c> does when an error is set.
        /// </remarks>
        private void Run2DMaskedBlocks(ND2DElementwiseKernel kernel)
        {
            try
            {
                // An empty iteration runs no block (see ForEach and TryExecute2DElementwise).
                if (_state->IterSize == 0) return;

                int nop = _state->NOp;                                        // data operands + the mask
                int ndim = _state->NDim;
                int inner = ndim - 1;
                long* shape = _state->Shape;
                int* srcSizes = _state->SrcElementSizes;

                int first = inner - 1;
                while (first > 0)
                {
                    bool contiguous = true;
                    for (int op = 0; op < nop; op++)
                    {
                        if (_state->GetStride(first - 1, op) != _state->GetStride(first, op) * shape[first])
                        {
                            contiguous = false;
                            break;
                        }
                    }
                    if (!contiguous) break;
                    first--;
                }

                long innerCount = shape[inner];
                long outerCount = 1;
                for (int d = first; d < inner; d++)
                    outerCount *= shape[d];

                long* innerStrides = stackalloc long[nop];
                long* outerStrides = stackalloc long[nop];
                for (int op = 0; op < nop; op++)
                {
                    innerStrides[op] = _state->GetStride(inner, op) * srcSizes[op];
                    outerStrides[op] = _state->GetStride(inner - 1, op) * srcSizes[op];
                }


                void** basePtrs = GetDataPtrArray();
                if (first == 0)
                {
                    kernel(basePtrs, innerStrides, innerCount, outerStrides, outerCount);
                    return;
                }

                void** ptrs = stackalloc void*[nop];
                for (int op = 0; op < nop; op++)
                    ptrs[op] = basePtrs[op];
                long* coords = stackalloc long[first];
                for (int d = 0; d < first; d++)
                    coords[d] = 0;

                while (true)
                {
                    kernel(ptrs, innerStrides, innerCount, outerStrides, outerCount);

                    int axis = first - 1;
                    for (; axis >= 0; axis--)
                    {
                        if (++coords[axis] < shape[axis])
                        {
                            for (int op = 0; op < nop; op++)
                                ptrs[op] = (byte*)ptrs[op] + _state->GetStride(axis, op) * srcSizes[op];
                            break;
                        }
                        coords[axis] = 0;
                        for (int op = 0; op < nop; op++)
                            ptrs[op] = (byte*)ptrs[op] - _state->GetStride(axis, op) * (shape[axis] - 1) * srcSizes[op];
                    }
                    if (axis < 0)
                        break;
                }
                return;
            }
            catch (Exception) when (MarkFailed())   // never entered: the filter only records the failure
            {
                throw;
            }
        }

        /// <summary>Convenience: 1-input + 1-output (unary).</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        public void ExecuteElementWiseUnary(
            NPTypeCode inType, NPTypeCode outType,
            Action<ILGenerator> scalarBody,
            Action<ILGenerator>? vectorBody,
            string cacheKey)
            => ExecuteElementWise(new[] { inType, outType }, scalarBody, vectorBody, cacheKey);

        // Count successful dispatches per thread so tests can distinguish reuse from the general loop.
        [ThreadStatic] internal static long BroadcastUnaryRuns;

        // A column pays one scalar call and one fill per row. At 64 repeats this beat the
        // vectorized 2-D loop even for float32 exp. Reusing whole rows has no per-row call.
        private static readonly long BroadcastUnaryMinRun =
            long.TryParse(Environment.GetEnvironmentVariable("NS_BROADCAST_UNARY_MIN_RUN"), out var n) && n >= 2
                ? n : 64;

        /// <summary>
        /// Run an unbuffered numeric unary ufunc into a fresh result. A zero input stride repeats
        /// either one value within the inner loop or the entire inner loop within a block of rows.
        /// The iterator has already resolved the axis order, offsets and signed strides.
        /// </summary>
        internal bool TryExecuteBroadcastUnary(Action<ILGenerator> scalarBody, Action<ILGenerator> vectorBody,
            in InnerLoopKernelKey key)
        {
            int inner = _state->NDim - 1;
            if (inner < 0 || _state->NOp != 2 || _state->GetStride(inner, 1) != 1 || !DirectILKernelGenerator.Enabled)
                return false;

            long width = _state->Shape[inner];
            bool repeatValue = _state->GetStride(inner, 0) == 0;
            if (repeatValue)
            {
                if (width < BroadcastUnaryMinRun) return false;
            }
            else if (!CanRunRows || _state->GetStride(inner - 1, 0) != 0 ||
                     _state->GetStride(inner - 1, 1) != width)
                return false;

            if (!DirectILKernelGenerator.TryGetInnerLoop(key, out var kernel))
                kernel = DirectILKernelGenerator.CompileInnerLoop(
                    new[] { key.Type0, key.Type1 }, scalarBody, vectorBody, key);

            if (repeatValue)
            {
                ForEach((data, strides, count, aux) =>
                {
                    kernel(data, strides, 1, aux);
                    ILKernelGenerator.ReplicateFirstElement((byte*)data[1], count, (int)strides[1]);
                });
            }
            else
            {
                // ForEachRows folds only axes that continue both strides. Each remaining plane
                // gets its own first row, even if a leading axis runs backwards.
                bool complexTan = key == InnerLoopKernelKey.Unary(UnaryOp.Tan, NPTypeCode.Complex, NPTypeCode.Complex);
                ForEachRows((data, strides, count, outerStrides, rows, aux) =>
                {
                    // The iterator supplies byte strides. Reuse repeated
                    // coordinates within the one distinct input row.
                    if (!complexTan || !DenseUnaryLookup.TryRepeatedTan((Complex*)data[0], (Complex*)data[1],
                            1, count, 0, strides[0] / sizeof(Complex)))
                        kernel(data, strides, count, aux);
                    RepeatContiguousRow((byte*)data[1], outerStrides[1], rows);
                });
            }
            BroadcastUnaryRuns++;
            return true;
        }

        /// <summary>Replicate the first row of a fresh, dense output with a positive row size in bytes.</summary>
        internal static void RepeatContiguousRow(byte* output, long rowBytes, long rows)
        {
            // Double narrow rows into a small tile. Keep reading the same hot prefix for the rest.
            const int TileBytes = 4096;
            long total = rows * rowBytes;
            long filled = rowBytes;
            long tile = rowBytes;
            while (filled < total)
            {
                long chunk = Math.Min(tile, total - filled);
                Buffer.MemoryCopy(output, output + filled, chunk, chunk);
                filled += chunk;
                if (tile < TileBytes) tile = filled;
            }
        }

        /// <summary>Packed-key unary form: a cache hit allocates nothing.</summary>
        public void ExecuteElementWiseUnary(
            NPTypeCode inType, NPTypeCode outType,
            Action<ILGenerator> scalarBody,
            Action<ILGenerator>? vectorBody,
            in InnerLoopKernelKey key)
        {
            ValidateElementWiseOperandCount(2);
            if (Is2DElementwiseShape(out bool reversedRow) &&
                (!reversedRow || DirectILKernelGenerator.ServesReversedRows(inType, inType, outType, nIn: 1, vectorBody)) &&
                TryExecute2DElementwise(new[] { inType, outType }, scalarBody, vectorBody, key, reversedRow))
                return;
            NDInnerLoopFunc kernel;
            if (HasReversedInnerRun(2) &&
                DirectILKernelGenerator.ServesReversedRows(inType, inType, outType, nIn: 1, vectorBody))
            {
                // A reversed operand: the kernel's reversed-run variant (InnerLoop.Reversed.cs).
                if (!DirectILKernelGenerator.TryGetReversedRunInnerLoop(key, out kernel))
                    kernel = DirectILKernelGenerator.CompileReversedRunInnerLoop(new[] { inType, outType }, scalarBody, vectorBody, key);
            }
            else if (!DirectILKernelGenerator.TryGetInnerLoop(key, out kernel))
            {
                kernel = DirectILKernelGenerator.CompileInnerLoop(new[] { inType, outType }, scalarBody, vectorBody, key);
            }
            ForEach(kernel);
        }

        /// <summary>Packed-key binary form: a cache hit allocates nothing.</summary>
        public void ExecuteElementWiseBinary(
            NPTypeCode lhs, NPTypeCode rhs, NPTypeCode outType,
            Action<ILGenerator> scalarBody,
            Action<ILGenerator>? vectorBody,
            in InnerLoopKernelKey key)
            => ExecuteElementWiseBinary(lhs, rhs, outType, scalarBody, vectorBody, key, auxdata: null);

        /// <summary>
        /// Packed-key binary form that also hands the 1-D inner-loop kernel an <paramref name="auxdata"/> cookie (the
        /// binary ufunc routes pass a <see cref="BroadcastNaNRule"/>); a cache hit allocates nothing.
        /// </summary>
        /// <param name="lhs">The first input's dtype.</param>
        /// <param name="rhs">The second input's dtype.</param>
        /// <param name="outType">The output's dtype.</param>
        /// <param name="scalarBody">Per-element IL body.</param>
        /// <param name="vectorBody">Optional per-vector IL body.</param>
        /// <param name="key">The kernel's packed cache key.</param>
        /// <param name="auxdata">
        /// Cookie passed to every inner-loop call, or null; it must stay valid for the whole call. The 2-D block kernel
        /// (narrow strided rows) does not receive it, because NumPy mostly buffers such multi-axis iterations into one
        /// contiguous call; the ones it runs one region-rule call per row (unbuffered) or per buffer fill (a 0-d or
        /// size-1 operand stays at stride 0) are open bugs, pinned in <c>test/NumSharp.Tests/OpenBugs.NaNOperandOrder.cs</c>.
        /// </param>
        /// <exception cref="ArgumentException">The iterator does not have three data operands.</exception>
        public void ExecuteElementWiseBinary(
            NPTypeCode lhs, NPTypeCode rhs, NPTypeCode outType,
            Action<ILGenerator> scalarBody,
            Action<ILGenerator>? vectorBody,
            in InnerLoopKernelKey key,
            void* auxdata)
        {
            ValidateElementWiseOperandCount(3);
            if (Is2DElementwiseShape(out bool reversedRow) &&
                (!reversedRow || DirectILKernelGenerator.ServesReversedRows(lhs, rhs, outType, nIn: 2, vectorBody)) &&
                TryExecute2DElementwise(new[] { lhs, rhs, outType }, scalarBody, vectorBody, key, reversedRow))
                return;
            NDInnerLoopFunc kernel;
            if (HasReversedInnerRun(3) &&
                DirectILKernelGenerator.ServesReversedRows(lhs, rhs, outType, nIn: 2, vectorBody))
            {
                // A reversed operand: the kernel's reversed-run variant (InnerLoop.Reversed.cs).
                if (!DirectILKernelGenerator.TryGetReversedRunInnerLoop(key, out kernel))
                    kernel = DirectILKernelGenerator.CompileReversedRunInnerLoop(new[] { lhs, rhs, outType }, scalarBody, vectorBody, key);
            }
            else if (!DirectILKernelGenerator.TryGetInnerLoop(key, out kernel))
            {
                kernel = DirectILKernelGenerator.CompileInnerLoop(new[] { lhs, rhs, outType }, scalarBody, vectorBody, key);
            }
            ForEach(kernel, auxdata);
        }

        /// <summary>Convenience: 2-input + 1-output (binary).</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        public void ExecuteElementWiseBinary(
            NPTypeCode lhs, NPTypeCode rhs, NPTypeCode outType,
            Action<ILGenerator> scalarBody,
            Action<ILGenerator>? vectorBody,
            string cacheKey)
            => ExecuteElementWise(new[] { lhs, rhs, outType }, scalarBody, vectorBody, cacheKey);

        /// <summary>Convenience: 3-input + 1-output (ternary, FMA-shaped).</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        public void ExecuteElementWiseTernary(
            NPTypeCode a, NPTypeCode b, NPTypeCode c, NPTypeCode outType,
            Action<ILGenerator> scalarBody,
            Action<ILGenerator>? vectorBody,
            string cacheKey)
            => ExecuteElementWise(new[] { a, b, c, outType }, scalarBody, vectorBody, cacheKey);

        // =====================================================================
        // Tier 3C — Expression DSL
        // =====================================================================

        /// <summary>
        /// Compile and run an expression tree over the iterator's operands.
        /// The tree's leaves reference inputs by position (NDExpr.Input(i))
        /// and constants; interior nodes combine them via primitive ops. The
        /// compiler produces the same style of kernel as
        /// <see cref="ExecuteElementWise(NPTypeCode[], Action{ILGenerator}, Action{ILGenerator}?, string)"/>.
        /// </summary>
        /// <param name="expression">Root of the expression tree.</param>
        /// <param name="inputTypes">
        /// Dtypes of the first N operands (all inputs). Length must equal
        /// <see cref="NOp"/> - 1.
        /// </param>
        /// <param name="outputType">Dtype of the last operand (the output).</param>
        /// <param name="cacheKey">
        /// Optional cache key; if null, a key is derived from the tree's
        /// structural signature.
        /// </param>
        public void ExecuteExpression(
            NDExpr expression,
            NPTypeCode[] inputTypes,
            NPTypeCode outputType,
            string? cacheKey = null)
        {
            if (expression is null) throw new ArgumentNullException(nameof(expression));
            if (inputTypes is null) throw new ArgumentNullException(nameof(inputTypes));
            if (inputTypes.Length + 1 != _state->NOp)
                throw new ArgumentException(
                    string.Create(CultureInfo.InvariantCulture, $"inputTypes length ({inputTypes.Length}) + 1 must equal iterator NOp ({_state->NOp})."),
                    nameof(inputTypes));

            // EXTERNAL_LOOP guard (the measured ~40× foot-gun): without EXLOOP
            // the driver advances one element at a time and the per-chunk
            // kernel runs with count==1 — silently correct, catastrophically
            // slow. A single-chunk iteration (ONEITERATION) is exempt: the
            // kernel gets the whole range in one call either way.
            bool exloop = (_state->ItFlags & (uint)NDIterFlags.EXLOOP) != 0;
            bool oneiter = (_state->ItFlags & (uint)NDIterFlags.ONEITERATION) != 0;
            if (!exloop && !oneiter && _state->IterSize > 1)
                throw new InvalidOperationException(
                    "ExecuteExpression requires an iterator constructed with NDIterGlobalFlags.EXTERNAL_LOOP — " +
                    "without it the compiled kernel is invoked once per element (~40× slower). " +
                    "Add EXTERNAL_LOOP to the construction flags (np.evaluate configures this automatically).");

            var kernel = expression.Compile(inputTypes, outputType, cacheKey);
            // Rows of a few elements are handed over as long runs, as np.evaluate does. Not when a row may be computed from the
            // rows before it: an accumulation written by hand, a[1:] = a[:-1] + x, over an iterator that does not copy.
            if (CanRun && !OutputSharesMemory())
                ForEachRun(kernel);
            else
                ForEach(kernel);
        }
    }
}
