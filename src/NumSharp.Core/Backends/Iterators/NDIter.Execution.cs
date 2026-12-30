using System;
using System.Globalization;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using NumSharp.Backends.Kernels;

// =============================================================================
// NDIter.Execution.cs — Kernel Integration Layer (DESIGN)
// =============================================================================
//
// RATIONALE
// ---------
// NumPy's nditer is written in C++ with templates: each ufunc plugs a typed
// inner-loop function into the iterator and calls it in the canonical loop:
//
//     do { inner(dataptrs, strides, count, auxdata); } while (iternext(iter));
//
// NumSharp has two halves that need to meet:
//   - NDIter produces data pointers, strides, buffers, reduction scheduling
//   - DirectILKernelGenerator produces type-specific SIMD kernels by emitting IL
//
// This partial class is the bridge. It exposes NumPy-style APIs where a caller
// supplies (or lets NumSharp synthesize via IL) the inner-loop kernel, and the
// iterator drives it.
//
// LAYERS (bottom to top)
// ----------------------
// 1. ForEach(NDInnerLoopFunc, auxdata)
//      Canonical NumPy iteration. Caller-supplied native kernel runs per inner
//      loop. EXLOOP aware. This is the raw power user entry point.
//
// 2. ExecuteGeneric<TKernel>(TKernel kernel)
//      Struct-generic dispatch with zero-alloc. TKernel is a struct implementing
//      INDInnerLoop; JIT inlines the call site. Same capability as ForEach but
//      branch-free through the iteration driver.
//
// 3. ExecuteBinary/Unary/Comparison/Reduction/Scan(Op op)
//      High-level "please run this ufunc". Picks path via
//      NDIter.DetectExecutionPath and materializes the matching IL kernel.
//      Handles reduction first-visit init, buffered cast write-back, etc.
//
// BUG NOTES DISCOVERED DURING DESIGN
// ----------------------------------
// (a) `Iternext()` calls `state.Advance()` unconditionally. That ignores the
//     EXLOOP flag, so callers iterating with EXTERNAL_LOOP see NDim-1 extra
//     iterations and read past buffer end. The bridge below uses
//     `GetIterNext()` (which picks the correct advancer) and never touches the
//     broken wrapper.
//
// (b) Buffered-with-cast: after `CopyToBuffer`, the buffer is tight-packed at
//     the buffer dtype (e.g. float64), but `Strides[op]` still holds the
//     source-array stride (e.g. 1 element = 4 bytes for int32). `state.Advance`
//     multiplies by `ElementSizes[op]` which is now the buffer element size
//     (8 bytes), producing the wrong pointer delta. The bridge below routes
//     buffered paths through BufStrides, which NDIterBufferManager already
//     sets to the buffer element size.
//
// Both bugs are fixable in NDIter.cs. The bridge is careful not to trip them
// so it works on the existing iterator, and exposing it will make the fixes
// enforceable by tests.
//
// =============================================================================

namespace NumSharp.Backends.Iteration
{
    // -------------------------------------------------------------------------
    // Inner-loop delegate shapes
    // -------------------------------------------------------------------------

    /// <summary>
    /// Inner-loop callback matching NumPy's <c>PyUFuncGenericFunction</c>.
    /// Invoked once per outer iteration; processes <paramref name="count"/>
    /// elements starting at <paramref name="dataptrs"/>[op] with per-operand
    /// byte stride <paramref name="strides"/>[op].
    /// </summary>
    /// <param name="dataptrs">One byte-pointer per operand (NOp entries).</param>
    /// <param name="strides">Byte stride per operand for the inner loop (NOp).</param>
    /// <param name="count">Number of elements to process this inner loop.</param>
    /// <param name="auxdata">Opaque user cookie (may be null).</param>
    public unsafe delegate void NDInnerLoopFunc(
        void** dataptrs, long* strides, long count, void* auxdata);

    /// <summary>
    /// Struct-generic inner loop — zero-alloc alternative to
    /// <see cref="NDInnerLoopFunc"/>. Implementations should be
    /// <c>readonly struct</c>; JIT specializes <see cref="NDIterRef.ExecuteGeneric"/>
    /// per type and inlines the call.
    /// </summary>
    public unsafe interface INDInnerLoop
    {
        void Execute(void** dataptrs, long* strides, long count);
    }

    /// <summary>
    /// Reduction variant — the accumulator is threaded through the outer loop
    /// so each inner-loop invocation can accumulate into the same scalar.
    /// Return false to abort iteration (early exit for Any/All).
    /// </summary>
    public unsafe interface INDReducingInnerLoop<TAccum> where TAccum : unmanaged
    {
        bool Execute(void** dataptrs, long* strides, long count, ref TAccum accumulator);
    }

    // -------------------------------------------------------------------------
    // Execution partial of NDIterRef
    // -------------------------------------------------------------------------

    public unsafe ref partial struct NDIterRef
    {
        // =====================================================================
        // Layer 1: Canonical NumPy-style ForEach
        // =====================================================================

        /// <summary>
        /// Drive the iterator with a user-supplied inner-loop kernel. Matches
        /// the pattern used by NumPy ufuncs in C:
        ///
        ///     do { inner(dataptrs, strides, count, aux); } while (iternext);
        ///
        /// The iterator decides the semantics:
        ///   • Fully coalesced + contiguous → 1 call covering IterSize elements.
        ///   • EXTERNAL_LOOP → 1 call per outer index, count = inner dim size.
        ///   • Buffered → 1 call per buffer fill, count = BufIterEnd.
        ///   • Otherwise → 1 call per element, count = 1.
        ///   • Empty (IterSize 0) → no call at all, as NumPy's callers never enter the loop: a kernel can rely on every
        ///     call covering elements that exist. Outputs keep whatever the caller seeded (a reduction's identity).
        /// </summary>
        /// <param name="kernel">The inner-loop kernel.</param>
        /// <param name="auxdata">The kernel's extra argument, passed through to every call.</param>
        /// <exception cref="ArgumentNullException"><paramref name="kernel"/> is null.</exception>
        /// <remarks>
        ///     An exception that leaves it marks the iteration failed (<see cref="MarkFailed"/>), so
        ///     <see cref="Dispose"/> clears the held buffers and discards the COPY_IF_OVERLAP write-backs instead of
        ///     writing them into the operands, as NumPy's <c>NpyIter_Deallocate</c> does when an error is set.
        /// </remarks>
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        public void ForEach(NDInnerLoopFunc kernel, void* auxdata = null)
        {
            try
            {
                if (kernel is null) throw new ArgumentNullException(nameof(kernel));

                // An empty iteration runs no inner loop. NumPy's callers test NpyIter_GetIterSize(iter) != 0 before
                // their `do { inner(...) } while (iternext(iter))` loop, and this driver is that caller. The inner
                // count of an empty iteration is still the innermost axis' extent when an OUTER axis is the empty one
                // (an (11, 0, 14) operand reduced along its last axis hands the kernel 14), so a call would read and
                // write that many elements of operands that hold none: np.average's fused weighted sum wrote past its
                // empty outputs and corrupted the heap.
                if (_state->IterSize == 0)
                    return;

                EnsureBuffersReady();   // DELAY_BUFALLOC: materialize + prime first window

                void** dataptrs = GetDataPtrArray();
                long* byteStrides = GetInnerLoopByteStrides();
                long innerSize = ResolveInnerLoopCount();

                // Masked inner loop (NumPy ufunc where= machinery): when a
                // WRITEMASKED operand is present, each inner chunk is decomposed
                // into mask-true runs and the unmasked kernel runs per run —
                // NumPy's execute_ufunc_loop(masked=1) wrapper structure. The mask
                // is the trailing ARRAYMASK operand (1-byte dtype required; other
                // mask dtypes fall back to the plain nditer kernel contract, where
                // masking is the kernel's own responsibility).
                int maskOp = ResolveForEachMaskOp();
                int nop = _state->NOp;

                if (IsSingleInnerLoop())
                {
                    InvokeInner(kernel, dataptrs, byteStrides, innerSize, auxdata, maskOp, nop);
                    // Buffered single fill: no iternext runs, so the buffer is written back (and released) here.
                    FlushIfBuffered();
                    return;
                }

                // Buffered: the kernel consumes one whole inner loop per call (a fill, or one core of the reduce double loop),
                // so the driver advances by INNER LOOP regardless of EXLOOP (the per-element protocol is only for user-facing
                // Iternext walks). The inner loop's size is re-read per call: the last fill is shorter.
                if ((_state->ItFlags & (uint)NDIterFlags.BUFFER) != 0)
                {
                    long* bufSize = GetInnerLoopSizePtr();
                    do
                    {
                        InvokeInner(kernel, dataptrs, byteStrides, *bufSize, auxdata, maskOp, nop);
                    } while (BufferedWindowAdvance());
                    return;
                }

                // Unbuffered EXTERNAL_LOOP — the production ufunc configuration and the
                // per-chunk hot path (a strided-row op pays this loop once per row): call the
                // advancer directly so it inlines here, instead of one delegate indirection per
                // chunk on top of the kernel's own. Measured ~1 ns/chunk of the ~5.6 ns/chunk
                // driver overhead (iternext + dispatch) on 4-element rows.
                if ((_state->ItFlags & (uint)NDIterFlags.BUFFER) == 0 && IsPlainExternalLoopAdvance())
                {
                    do
                    {
                        InvokeInner(kernel, dataptrs, byteStrides, innerSize, auxdata, maskOp, nop);
                    } while (ExternalLoopNext(ref *_state));
                    return;
                }

                var iternext = GetIterNext();

                // Unbuffered: EXLOOP and non-EXLOOP both have a stable innerSize across iterations (every buffered iterator took
                // the inner-loop driver above).
                do
                {
                    InvokeInner(kernel, dataptrs, byteStrides, innerSize, auxdata, maskOp, nop);
                } while (iternext(ref *_state));
            }
            catch (Exception) when (MarkFailed())   // never entered: the filter only records the failure
            {
                throw;
            }
        }

        /// <summary>
        /// The ARRAYMASK operand index when ForEach should drive a MASKED inner
        /// loop, else -1. Requires a WRITEMASKED operand and a 1-byte
        /// nonzero-test mask dtype (bool/uint8 — same constraint NumPy's masked
        /// transfer machinery enforces); anything else keeps the plain nditer
        /// contract where masking belongs to the kernel.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        private int ResolveForEachMaskOp()
        {
            int maskOp = _state->MaskOp;
            if (maskOp < 0 || !HasWriteMaskedOperand)
                return -1;
            var maskDtype = _state->GetOpDType(maskOp);
            if (maskDtype != NPTypeCode.Boolean && maskDtype != NPTypeCode.Byte)
                return -1;
            return maskOp;
        }

        /// <summary>
        /// One inner-loop invocation, masked-aware. Unmasked: straight call.
        /// Masked: decompose <paramref name="count"/> into contiguous mask-true
        /// runs (reading the mask at <c>dataptrs[maskOp]</c> with its inner
        /// byte stride) and invoke the kernel per run with run-adjusted operand
        /// pointers — NumPy's masked inner-loop wrapper structure, so the
        /// unmasked SIMD kernel keeps working for dense masks. A stride-0 mask
        /// (fully-broadcast scalar) gates the whole chunk.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        private static void InvokeInner(
            NDInnerLoopFunc kernel, void** dataptrs, long* strides, long count,
            void* auxdata, int maskOp, int nop)
        {
            if (maskOp < 0)
            {
                kernel(dataptrs, strides, count, auxdata);
                return;
            }

            byte* mask = (byte*)dataptrs[maskOp];
            long maskStride = strides[maskOp];

            if (maskStride == 0)
            {
                if (*mask != 0)
                    kernel(dataptrs, strides, count, auxdata);
                return;
            }

            void** adjusted = stackalloc void*[nop];
            long i = 0;

            // Contiguous mask bytes (the ufunc where= case): locate each run boundary with a
            // vector compare over 16/32 mask bytes at a time instead of one byte per iteration.
            // The byte scan was the whole cost of a sparse or long-run mask — an all-false 100K
            // mask took 31.7 µs against NumPy's 5.3 (npy_memchr / a word-at-a-time skip), and a
            // half-true one 34.2 vs 22.7 — while short runs (length ≤ 8) were already ahead, being
            // kernel-call-bound (docs/NDITER_PERF_DISCOVERY.md §7 lever 3).
            if (maskStride == 1 && Vector256.IsHardwareAccelerated)
            {
                // One movemask per 32-byte block; every run inside the block is then walked with
                // two trailing-zero counts on the bit pattern — no per-run vector probe, so a
                // run-length-1 (alternating) mask costs the same as the byte loop it replaces,
                // and a block that is all-false or all-true is one compare. A run that reaches
                // the block end continues through SkipMaskTrue (which resumes vector scanning).
                while (i + 32 <= count)
                {
                    uint bits = ~Vector256.Equals(Vector256.Load(mask + i), Vector256<byte>.Zero).ExtractMostSignificantBits();
                    if (bits == 0)
                    {
                        i += 32;
                        continue;
                    }
                    long blockBase = i;
                    bool crossed = false;
                    while (bits != 0)
                    {
                        int s = BitOperations.TrailingZeroCount(bits);
                        int e = BitOperations.TrailingZeroCount(~(bits >> s));   // run length inside the block (32 - s at most)
                        long start = blockBase + s;
                        long end;
                        if (s + e >= 32)
                        {
                            end = SkipMaskTrue(mask, blockBase + 32, count);        // the run continues past this block
                            crossed = true;
                            bits = 0;
                        }
                        else
                        {
                            end = start + e;
                            bits &= ~(((1u << e) - 1u) << s);
                        }
                        for (int op = 0; op < nop; op++)
                            adjusted[op] = (byte*)dataptrs[op] + start * strides[op];
                        kernel(adjusted, strides, end - start, auxdata);
                        if (crossed)
                            i = end;
                    }
                    if (!crossed)
                        i = blockBase + 32;
                }
                while (i < count)
                {
                    while (i < count && mask[i] == 0)
                        i++;
                    long start = i;
                    while (i < count && mask[i] != 0)
                        i++;
                    if (i > start)
                    {
                        for (int op = 0; op < nop; op++)
                            adjusted[op] = (byte*)dataptrs[op] + start * strides[op];
                        kernel(adjusted, strides, i - start, auxdata);
                    }
                }
                return;
            }

            if (maskStride == 1)
            {
                while (i < count)
                {
                    i = SkipMaskFalse(mask, i, count);
                    if (i >= count)
                        break;
                    long start = i;
                    i = SkipMaskTrue(mask, i, count);
                    for (int op = 0; op < nop; op++)
                        adjusted[op] = (byte*)dataptrs[op] + start * strides[op];
                    kernel(adjusted, strides, i - start, auxdata);
                }
                return;
            }

            while (i < count)
            {
                while (i < count && mask[i * maskStride] == 0)
                    i++;
                long start = i;
                while (i < count && mask[i * maskStride] != 0)
                    i++;
                if (i > start)
                {
                    for (int op = 0; op < nop; op++)
                        adjusted[op] = (byte*)dataptrs[op] + start * strides[op];
                    kernel(adjusted, strides, i - start, auxdata);
                }
            }
        }

        /// <summary>
        /// First position at or after <paramref name="i"/> whose mask byte is non-zero, or
        /// <paramref name="count"/>. Vector blocks are tested with one compare + movemask; the
        /// first block holding a set lane is resolved with a trailing-zero count.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static long SkipMaskFalse(byte* mask, long i, long count)
        {
            if (Vector256.IsHardwareAccelerated)
            {
                while (i + 32 <= count)
                {
                    uint nonZero = ~Vector256.Equals(Vector256.Load(mask + i), Vector256<byte>.Zero).ExtractMostSignificantBits();
                    if (nonZero != 0)
                        return i + BitOperations.TrailingZeroCount(nonZero);
                    i += 32;
                }
            }
            else if (Vector128.IsHardwareAccelerated)
            {
                while (i + 16 <= count)
                {
                    uint nonZero = ~Vector128.Equals(Vector128.Load(mask + i), Vector128<byte>.Zero).ExtractMostSignificantBits() & 0xFFFFu;
                    if (nonZero != 0)
                        return i + BitOperations.TrailingZeroCount(nonZero);
                    i += 16;
                }
            }
            while (i < count && mask[i] == 0)
                i++;
            return i;
        }

        /// <summary>
        /// First position at or after <paramref name="i"/> whose mask byte is zero, or
        /// <paramref name="count"/> — the end of the current mask-true run.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static long SkipMaskTrue(byte* mask, long i, long count)
        {
            if (Vector256.IsHardwareAccelerated)
            {
                while (i + 32 <= count)
                {
                    uint zero = Vector256.Equals(Vector256.Load(mask + i), Vector256<byte>.Zero).ExtractMostSignificantBits();
                    if (zero != 0)
                        return i + BitOperations.TrailingZeroCount(zero);
                    i += 32;
                }
            }
            else if (Vector128.IsHardwareAccelerated)
            {
                while (i + 16 <= count)
                {
                    uint zero = Vector128.Equals(Vector128.Load(mask + i), Vector128<byte>.Zero).ExtractMostSignificantBits();
                    if (zero != 0)
                        return i + BitOperations.TrailingZeroCount(zero);
                    i += 16;
                }
            }
            while (i < count && mask[i] != 0)
                i++;
            return i;
        }

        /// <summary>
        /// Returns the number of elements the kernel processes per inner-loop
        /// invocation, in a way that is correct regardless of which iterator
        /// flags are set:
        ///
        /// <list type="bullet">
        ///   <item>BUFFER: size of the current buffer fill (callers that can
        ///     observe per-iteration changes should re-read it from
        ///     <see cref="GetInnerLoopSizePtr"/>).</item>
        ///   <item>EXTERNAL_LOOP (EXLOOP): innermost coalesced shape dimension —
        ///     the iterator advances in strides of that size.</item>
        ///   <item>Otherwise: 1 — the iterator's <c>iternext</c> increments
        ///     <see cref="NDIterState.IterIndex"/> by one per call, so the
        ///     kernel processes one element per invocation.</item>
        /// </list>
        ///
        /// Fixes the pre-existing inconsistency where
        /// <see cref="GetInnerLoopSizePtr"/> on a non-BUFFER, non-EXLOOP
        /// iterator reported <c>Shape[NDim - 1]</c> (the innermost dimension)
        /// while <c>Iternext</c> only advanced by one element — causing the
        /// kernel to over-read past the end of the array.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        private long ResolveInnerLoopCount()
        {
            uint f = _state->ItFlags;
            if ((f & (uint)NDIterFlags.BUFFER) != 0)
                return _state->BufTransferSize;   // the inner loop's size (NumPy's NBF_SIZE; one core in the reduce loop)
            // 0-d (scalar) iteration has no inner axis — Shape[NDim-1] would read
            // Shape[-1] (AV). One element, one call. Previously unreachable: the
            // scalar×scalar engine bypass kept 0-d out of ForEach until the ufunc
            // out= path (Wave 2.1) routed provided-out scalar ops through the
            // iterator (NumPy O17: add(scalar, scalar, out=0-d array)).
            if ((f & (uint)NDIterFlags.EXLOOP) != 0)
                return _state->NDim == 0 ? 1 : _state->Shape[_state->NDim - 1];
            return 1;
        }

        /// <summary>
        /// Struct-generic overload — the JIT devirtualizes and inlines the
        /// kernel call through the TKernel type parameter. Preferred when the
        /// kernel is known at call site.
        ///
        /// Performance note: the single-iteration fast path (coalesced + EXLOOP
        /// or ONEITERATION) avoids the do/while + delegate call so the JIT can
        /// autovectorize the kernel body. An empty iteration (IterSize 0) makes no
        /// call, as in <see cref="ForEach"/>.
        /// </summary>
        /// <typeparam name="TKernel">The inner-loop kernel type.</typeparam>
        /// <param name="kernel">The kernel.</param>
        /// <remarks>
        ///     An exception that leaves it marks the iteration failed (<see cref="MarkFailed"/>), so
        ///     <see cref="Dispose"/> clears the held buffers and discards the COPY_IF_OVERLAP write-backs instead of
        ///     writing them into the operands, as NumPy's <c>NpyIter_Deallocate</c> does when an error is set.
        /// </remarks>
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        public void ExecuteGeneric<TKernel>(TKernel kernel) where TKernel : struct, INDInnerLoop
        {
            try
            {
                // An empty iteration runs no inner loop (see ForEach: the inner count would be an outer-empty
                // iteration's innermost extent).
                if (_state->IterSize == 0)
                    return;

                EnsureBuffersReady();   // DELAY_BUFALLOC: materialize + prime first window
                if (IsSingleInnerLoop())
                    ExecuteGenericSingle(kernel);
                else
                    ExecuteGenericMulti(kernel);
            }
            catch (Exception) when (MarkFailed())   // never entered: the filter only records the failure
            {
                throw;
            }
        }

        /// <summary>
        /// Fast path: the whole iteration is one inner-loop kernel call. This
        /// method is tiny and has no delegate calls or loops, so the JIT can
        /// inline it into the caller and autovectorize the kernel's own loop.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        private void ExecuteGenericSingle<TKernel>(TKernel kernel) where TKernel : struct, INDInnerLoop
        {
            kernel.Execute(GetDataPtrArray(), GetInnerLoopByteStrides(), ResolveInnerLoopCount());
            // A buffered iteration consumed in one fill: no iternext runs, so it is written back here.
            FlushIfBuffered();
        }

        /// <summary>Multi-loop path with do/while driver.</summary>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private void ExecuteGenericMulti<TKernel>(TKernel kernel) where TKernel : struct, INDInnerLoop
        {
            void** dataptrs = GetDataPtrArray();
            long* byteStrides = GetInnerLoopByteStrides();

            // Buffered: one kernel call per inner loop (a fill, or one core of the reduce double loop).
            if ((_state->ItFlags & (uint)NDIterFlags.BUFFER) != 0)
            {
                long* winSize = GetInnerLoopSizePtr();
                do
                {
                    kernel.Execute(dataptrs, byteStrides, *winSize);
                } while (BufferedWindowAdvance());
                return;
            }

            // Unbuffered EXTERNAL_LOOP: direct (inlined) advance, no delegate per chunk.
            if (IsPlainExternalLoopAdvance())
            {
                long exlInnerSize = ResolveInnerLoopCount();
                do
                {
                    kernel.Execute(dataptrs, byteStrides, exlInnerSize);
                } while (ExternalLoopNext(ref *_state));
                return;
            }

            var iternext = GetIterNext();

            long innerSize = ResolveInnerLoopCount();
            do
            {
                kernel.Execute(dataptrs, byteStrides, innerSize);
            } while (iternext(ref *_state));
        }

        /// <summary>
        /// True when the iterator is guaranteed to complete in exactly one
        /// inner-loop kernel invocation.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        private bool IsSingleInnerLoop()
        {
            uint f = _state->ItFlags;
            // Buffered iteration overrides the EXLOOP/coalesce shortcut: even a fully-coalesced 1-D iterator needs one
            // kernel call PER INNER LOOP when the iteration is larger than a fill. Single only when the first inner loop
            // already reaches the range end — in the reduce double loop that means the whole range is one core, since
            // BufIterEnd then marks the end of the first core.
            if ((f & (uint)NDIterFlags.BUFFER) != 0)
                return _state->BufIterEnd >= _state->IterEnd;
            // ONEITERATION: iter size <= 1.
            if ((f & (uint)NDIterFlags.ONEITERATION) != 0) return true;
            // Fully coalesced to one axis + EXLOOP: whole iteration is one inner loop.
            if ((f & (uint)NDIterFlags.EXLOOP) != 0 && _state->NDim <= 1) return true;
            return false;
        }

        /// <summary>
        /// Reducing variant. The accumulator is passed by reference; return
        /// <c>false</c> from the kernel to abort (used by All/Any early exit).
        /// </summary>
        /// <typeparam name="TKernel">The inner-loop kernel type.</typeparam>
        /// <typeparam name="TAccum">The accumulator type.</typeparam>
        /// <param name="kernel">The kernel.</param>
        /// <param name="init">The accumulator's starting value.</param>
        /// <returns>The accumulator after the last call: <paramref name="init"/> itself for an empty iteration, which makes
        ///     no call (see <see cref="ForEach"/>).</returns>
        /// <remarks>
        ///     An exception that leaves it marks the iteration failed (<see cref="MarkFailed"/>), so
        ///     <see cref="Dispose"/> clears the held buffers and discards the COPY_IF_OVERLAP write-backs instead of
        ///     writing them into the operands, as NumPy's <c>NpyIter_Deallocate</c> does when an error is set.
        /// </remarks>
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        public TAccum ExecuteReducing<TKernel, TAccum>(TKernel kernel, TAccum init)
            where TKernel : struct, INDReducingInnerLoop<TAccum>
            where TAccum : unmanaged
        {
            try
            {
                // An empty iteration runs no inner loop (see ForEach): the accumulator is the reduction over no
                // element.
                if (_state->IterSize == 0)
                    return init;

                EnsureBuffersReady();   // DELAY_BUFALLOC: materialize + prime first window

                void** dataptrs = GetDataPtrArray();
                long* byteStrides = GetInnerLoopByteStrides();
                TAccum accum = init;

                if (IsSingleInnerLoop())
                {
                    kernel.Execute(dataptrs, byteStrides, ResolveInnerLoopCount(), ref accum);
                    FlushIfBuffered();
                    return accum;
                }

                // Buffered: one kernel call per inner loop. An early exit leaves the current buffer held — Dispose writes it back,
                // as NumPy's deallocation does.
                if ((_state->ItFlags & (uint)NDIterFlags.BUFFER) != 0)
                {
                    long* winSize = GetInnerLoopSizePtr();
                    do
                    {
                        if (!kernel.Execute(dataptrs, byteStrides, *winSize, ref accum))
                            break;
                    } while (BufferedWindowAdvance());
                    return accum;
                }

                // Unbuffered EXTERNAL_LOOP: direct (inlined) advance, no delegate per chunk.
                if (IsPlainExternalLoopAdvance())
                {
                    long exlInnerSize = ResolveInnerLoopCount();
                    do
                    {
                        if (!kernel.Execute(dataptrs, byteStrides, exlInnerSize, ref accum))
                            break;
                    } while (ExternalLoopNext(ref *_state));
                    return accum;
                }

                var iternext = GetIterNext();

                long innerSize = ResolveInnerLoopCount();
                do
                {
                    if (!kernel.Execute(dataptrs, byteStrides, innerSize, ref accum))
                        break;
                } while (iternext(ref *_state));
                return accum;
            }
            catch (Exception) when (MarkFailed())   // never entered: the filter only records the failure
            {
                throw;
            }
        }

        // =====================================================================
        // Layer 2: Typed helpers — generate and run an DirectILKernelGenerator kernel
        // =====================================================================

        /// <summary>
        /// True when operand <paramref name="iop"/>'s strides describe exactly
        /// C-contiguous traversal of the current iteration shape (post
        /// coalescing/reordering) — the layout the legacy whole-array kernels
        /// assume for their output operand. Size-1 and size-0 dims accept any
        /// stride.
        /// </summary>
        private bool IsOperandIterContiguous(int iop)
        {
            int ndim = _state->NDim;
            long* strides = _state->GetStridesPointer(iop);
            long expected = 1;
            for (int d = ndim - 1; d >= 0; d--)
            {
                long dim = _state->Shape[d];
                if (dim > 1 && strides[d] != expected)
                    return false;
                expected *= dim;
            }
            return true;
        }

        /// <summary>
        /// Contract guard for the Layer-2 typed helpers: they bridge to legacy
        /// whole-array Direct kernels that IGNORE output strides (the output is
        /// assumed freshly allocated and C-contiguous). A strided/offset write
        /// operand would be silently written contiguously — fail loudly instead.
        /// Per-chunk routes (ExecuteElementWise*/ForEach) honor all strides.
        /// </summary>
        private void RequireContiguousOutput(int iop, string method)
        {
            if (!IsOperandIterContiguous(iop))
                throw new InvalidOperationException(
                    string.Create(CultureInfo.InvariantCulture, $"{method} requires a C-contiguous output operand (operand {iop}): the legacy ") +
                    "whole-array kernel it bridges to ignores output strides and would write the " +
                    "result contiguously. Use ExecuteElementWise*/ForEach (per-chunk kernels honor " +
                    "operand strides) or provide a contiguous output.");
        }

        /// <summary>
        /// Run a binary ufunc over three operands [in0, in1, out].
        /// Picks SimdFull / SimdScalarRight / SimdScalarLeft / SimdChunk /
        /// General based on the iterator's stride picture after coalescing.
        /// </summary>
        /// <remarks>
        ///     An exception that leaves it marks the iteration failed (<see cref="MarkFailed"/>), so
        ///     <see cref="Dispose"/> clears the held buffers and discards the COPY_IF_OVERLAP write-backs instead of
        ///     writing them into the operands, as NumPy's <c>NpyIter_Deallocate</c> does when an error is set.
        /// </remarks>
        public void ExecuteBinary(BinaryOp op)
        {
            try
            {
                if (_state->NOp != 3)
                    throw new InvalidOperationException(
                        string.Create(CultureInfo.InvariantCulture, $"ExecuteBinary requires 3 operands (in0, in1, out); got {_state->NOp}."));

                // Buffered path first: a buffered (possibly strided/cast) output is
                // legal there — the buffer write-back honors the array's true
                // strides, so the contiguous-output guard below must not apply.
                if ((_state->ItFlags & (uint)NDIterFlags.BUFFER) != 0)
                {
                    EnsureBuffersReady();
                    RunBufferedBinary(op);
                    return;
                }

                RequireContiguousOutput(2, nameof(ExecuteBinary));

                var key = new MixedTypeKernelKey(
                    _state->GetOpDType(0),
                    _state->GetOpDType(1),
                    _state->GetOpDType(2),
                    op,
                    DetectExecutionPath());

                var kernel = DirectILKernelGenerator.GetMixedTypeKernel(key);

                // Gather byte-stride arrays per operand, sized NDim.
                int ndim = _state->NDim;
                long* lhsStrides = stackalloc long[Math.Max(1, ndim)];
                long* rhsStrides = stackalloc long[Math.Max(1, ndim)];
                FillElementStrides(0, lhsStrides, ndim);
                FillElementStrides(1, rhsStrides, ndim);

                kernel(
                    _state->GetDataPtr(0),
                    _state->GetDataPtr(1),
                    _state->GetDataPtr(2),
                    lhsStrides,
                    rhsStrides,
                    _state->Shape,
                    ndim,
                    _state->IterSize);
            }
            catch (Exception) when (MarkFailed())   // never entered: the filter only records the failure
            {
                throw;
            }
        }

        /// <summary>
        /// Run a unary op over [in, out].
        /// </summary>
        /// <remarks>
        ///     An exception that leaves it marks the iteration failed (<see cref="MarkFailed"/>), so
        ///     <see cref="Dispose"/> clears the held buffers and discards the COPY_IF_OVERLAP write-backs instead of
        ///     writing them into the operands, as NumPy's <c>NpyIter_Deallocate</c> does when an error is set.
        /// </remarks>
        public void ExecuteUnary(UnaryOp op)
        {
            try
            {
                if (_state->NOp != 2)
                    throw new InvalidOperationException(
                        string.Create(CultureInfo.InvariantCulture, $"ExecuteUnary requires 2 operands (in, out); got {_state->NOp}."));
                RequireContiguousOutput(1, nameof(ExecuteUnary));

                int ndim = _state->NDim;
                bool isContig = (_state->ItFlags & (uint)NDIterFlags.CONTIGUOUS) != 0;

                var key = new UnaryKernelKey(
                    _state->GetOpDType(0),
                    _state->GetOpDType(1),
                    op,
                    isContig);

                var kernel = DirectILKernelGenerator.GetUnaryKernel(key);

                long* strides = stackalloc long[Math.Max(1, ndim)];
                FillElementStrides(0, strides, ndim);

                kernel(
                    _state->GetDataPtr(0),
                    _state->GetDataPtr(1),
                    strides,
                    _state->Shape,
                    ndim,
                    _state->IterSize);
            }
            catch (Exception) when (MarkFailed())   // never entered: the filter only records the failure
            {
                throw;
            }
        }

        /// <summary>
        /// Reduce a single operand to a scalar of type <typeparamref name="TResult"/>: one typed element-reduction IL
        /// kernel walks the whole operand by its strides (the iterator's buffering flags are not consulted). For NumPy's
        /// double-loop reduction schedule over a BUFFER + REDUCE iterator, call
        /// <see cref="BufferedReduce{TKernel, TAccum}(TKernel)"/> instead.
        /// </summary>
        /// <typeparam name="TResult">The CLR type of the result — the accumulator's own type.</typeparam>
        /// <param name="op">The reduction.</param>
        /// <param name="accumType">The accumulator (loop) dtype the caller resolved, which must be
        /// <typeparamref name="TResult"/>'s dtype; null derives the op's default (the NEP 50 accumulator for
        /// sum / prod). The caller's dtype matters: <c>np.sum(int8, dtype=int8)</c> over an F-contiguous view
        /// asked for an int8 result, and the derived int64 accumulator generated an int8-typed kernel under the
        /// (int8, int64) cache key — a wrong sum, and every later default int8 sum found that kernel and failed
        /// its delegate cast ("IL kernel not available for Sum(SByte) -> Int64").</param>
        /// <returns>The reduced value.</returns>
        /// <exception cref="InvalidOperationException">The iterator does not hold exactly one operand.</exception>
        /// <remarks>
        ///     An exception that leaves it marks the iteration failed (<see cref="MarkFailed"/>), so
        ///     <see cref="Dispose"/> clears the held buffers and discards the COPY_IF_OVERLAP write-backs instead of
        ///     writing them into the operands, as NumPy's <c>NpyIter_Deallocate</c> does when an error is set.
        /// </remarks>
        public TResult ExecuteReduction<TResult>(ReductionOp op, NPTypeCode? accumType = null) where TResult : unmanaged
        {
            try
            {
                if (_state->NOp != 1)
                    throw new InvalidOperationException(
                        string.Create(CultureInfo.InvariantCulture, $"ExecuteReduction requires 1 operand; got {_state->NOp}."));

                uint f = _state->ItFlags;
                bool isContig = (f & (uint)NDIterFlags.CONTIGUOUS) != 0;

                var srcType = _state->GetOpSrcDType(0);
                var resolvedAccumType = accumType ?? DetermineAccumulatorType(srcType, op, typeof(TResult));

                var key = new ElementReductionKernelKey(srcType, resolvedAccumType, op, isContig);
                var kernel = DirectILKernelGenerator.GetTypedElementReductionKernel<TResult>(key);

                int ndim = _state->NDim;
                long* strides = stackalloc long[Math.Max(1, ndim)];
                FillElementStrides(0, strides, ndim);

                return kernel(_state->GetDataPtr(0), strides, _state->Shape, ndim, _state->IterSize);
            }
            catch (Exception) when (MarkFailed())   // never entered: the filter only records the failure
            {
                throw;
            }
        }

        /// <summary>
        ///     Reduction variant over a BUFFER + REDUCE iterator: one kernel call per inner loop — a core of NumPy's reduce
        ///     double loop when the buffering setup chose it (the reduce operand's element repeats along the core, or its core
        ///     repeats per outer step), else a plain fill — with <see cref="IsFirstVisit"/> telling the kernel when an output
        ///     slot starts. The NumPy-parity path for axis reductions that span multiple output elements. An empty iteration
        ///     makes no call (see <see cref="ForEach"/>).
        /// </summary>
        /// <typeparam name="TKernel">The inner-loop kernel.</typeparam>
        /// <typeparam name="TAccum">The kernel's accumulator type (threaded through every call).</typeparam>
        /// <param name="kernel">The kernel; returning false ends the walk early (the held buffer is written back at Dispose).</param>
        /// <exception cref="InvalidOperationException">The iterator is not buffered or has no reduction operand.</exception>
        /// <exception cref="ValueError">A string operand's conversion fails during a buffer transfer.</exception>
        /// <remarks>
        ///     An exception that leaves it marks the iteration failed (<see cref="MarkFailed"/>), so
        ///     <see cref="Dispose"/> clears the held buffers and discards the COPY_IF_OVERLAP write-backs instead of
        ///     writing them into the operands, as NumPy's <c>NpyIter_Deallocate</c> does when an error is set.
        /// </remarks>
        public void BufferedReduce<TKernel, TAccum>(TKernel kernel)
            where TKernel : struct, INDReducingInnerLoop<TAccum>
            where TAccum : unmanaged
        {
            try
            {
                if ((_state->ItFlags & ((uint)NDIterFlags.BUFFER | (uint)NDIterFlags.REDUCE))
                    != ((uint)NDIterFlags.BUFFER | (uint)NDIterFlags.REDUCE))
                {
                    throw new InvalidOperationException(
                        "BufferedReduce requires BUFFER + REDUCE flags on the iterator.");
                }

                // An empty iteration runs no inner loop (see ForEach): there is no fill to hand the kernel.
                if (_state->IterSize == 0)
                    return;

                EnsureBuffersReady();   // DELAY_BUFALLOC: allocate + fill the first buffer

                void** dataptrs = GetDataPtrArray();
                long* strides = GetInnerLoopByteStrides();
                long* innerSize = GetInnerLoopSizePtr();

                // The reduce-accumulator operand's pointer stays pinned (inner stride 0) or steps per outer step, so
                // *dataptrs[reduce_op] is the accumulator slot; the caller sees the current output slot via
                // IsFirstVisit.
                TAccum accum = default;
                do
                {
                    // Kernel decides whether to re-init (IsFirstVisit) or continue.
                    if (!kernel.Execute(dataptrs, strides, *innerSize, ref accum))
                        break;
                } while (BufferedWindowAdvance());   // a whole inner loop per call, EXLOOP or not
            }
            catch (Exception) when (MarkFailed())   // never entered: the filter only records the failure
            {
                throw;
            }
        }

        /// <summary>
        /// Element-wise comparison → bool output. Same 3-operand shape as
        /// ExecuteBinary but the output is always Boolean.
        /// </summary>
        /// <remarks>
        ///     An exception that leaves it marks the iteration failed (<see cref="MarkFailed"/>), so
        ///     <see cref="Dispose"/> clears the held buffers and discards the COPY_IF_OVERLAP write-backs instead of
        ///     writing them into the operands, as NumPy's <c>NpyIter_Deallocate</c> does when an error is set.
        /// </remarks>
        public void ExecuteComparison(ComparisonOp op)
        {
            try
            {
                if (_state->NOp != 3)
                    throw new InvalidOperationException(
                        string.Create(CultureInfo.InvariantCulture, $"ExecuteComparison requires 3 operands; got {_state->NOp}."));
                RequireContiguousOutput(2, nameof(ExecuteComparison));

                var key = new ComparisonKernelKey(
                    _state->GetOpDType(0),
                    _state->GetOpDType(1),
                    op,
                    DetectExecutionPath());

                var kernel = DirectILKernelGenerator.GetComparisonKernel(key);

                int ndim = _state->NDim;
                long* lhsStrides = stackalloc long[Math.Max(1, ndim)];
                long* rhsStrides = stackalloc long[Math.Max(1, ndim)];
                FillElementStrides(0, lhsStrides, ndim);
                FillElementStrides(1, rhsStrides, ndim);

                kernel(
                    _state->GetDataPtr(0),
                    _state->GetDataPtr(1),
                    (bool*)_state->GetDataPtr(2),
                    lhsStrides,
                    rhsStrides,
                    _state->Shape,
                    ndim,
                    _state->IterSize);
            }
            catch (Exception) when (MarkFailed())   // never entered: the filter only records the failure
            {
                throw;
            }
        }

        /// <summary>
        /// Run the whole-array comparison kernel (the SIMD <c>Vector.Compare</c> + mask-packing
        /// kernel the no-out comparison route uses for contiguous inputs) over
        /// [lhs, rhs, out(bool)] when the iterator's layout admits it: unbuffered, three
        /// operands, a Boolean output that is C-contiguous in iteration order (the legacy
        /// kernel ignores output strides — see <see cref="RequireContiguousOutput"/>).
        /// Returns false, having touched nothing, when it does not, so the caller can fall
        /// back to the per-chunk Tier-3B route. The ufunc <c>out=</c> route used to compile a
        /// scalar-only inner loop for EVERY layout — measured 0.28× NumPy on
        /// <c>np.less(a, b, out=)</c> at 100K elements.
        /// </summary>
        internal bool TryExecuteComparison(ComparisonOp op)
        {
            if (_state->NOp != 3)
                return false;
            if ((_state->ItFlags & (uint)NDIterFlags.BUFFER) != 0)
                return false;
            if (_state->GetOpDType(2) != NPTypeCode.Boolean)
                return false;
            if (!DirectILKernelGenerator.Enabled)
                return false;
            if (!IsOperandIterContiguous(2))
                return false;

            ExecuteComparison(op);
            return true;
        }

        /// <summary>
        /// Cumulative scan (CumSum, CumProd) over [in, out].
        /// </summary>
        /// <remarks>
        ///     An exception that leaves it marks the iteration failed (<see cref="MarkFailed"/>), so
        ///     <see cref="Dispose"/> clears the held buffers and discards the COPY_IF_OVERLAP write-backs instead of
        ///     writing them into the operands, as NumPy's <c>NpyIter_Deallocate</c> does when an error is set.
        /// </remarks>
        public void ExecuteScan(ReductionOp op)
        {
            try
            {
                if (_state->NOp != 2)
                    throw new InvalidOperationException(
                        string.Create(CultureInfo.InvariantCulture, $"ExecuteScan requires 2 operands (in, out); got {_state->NOp}."));
                RequireContiguousOutput(1, nameof(ExecuteScan));

                int ndim = _state->NDim;
                bool isContig = (_state->ItFlags & (uint)NDIterFlags.CONTIGUOUS) != 0;

                var key = new CumulativeKernelKey(
                    _state->GetOpDType(0),
                    _state->GetOpDType(1),
                    op,
                    isContig);

                var kernel = DirectILKernelGenerator.GetCumulativeKernel(key);

                long* strides = stackalloc long[Math.Max(1, ndim)];
                FillElementStrides(0, strides, ndim);

                kernel(
                    _state->GetDataPtr(0),
                    _state->GetDataPtr(1),
                    strides,
                    _state->Shape,
                    ndim,
                    _state->IterSize);
            }
            catch (Exception) when (MarkFailed())   // never entered: the filter only records the failure
            {
                throw;
            }
        }

        /// <summary>
        /// Same-type copy with broadcast. When both operands are contiguous
        /// the kernel collapses to <c>cpblk</c>.
        /// </summary>
        /// <remarks>
        ///     An exception that leaves it marks the iteration failed (<see cref="MarkFailed"/>), so
        ///     <see cref="Dispose"/> clears the held buffers and discards the COPY_IF_OVERLAP write-backs instead of
        ///     writing them into the operands, as NumPy's <c>NpyIter_Deallocate</c> does when an error is set.
        /// </remarks>
        public void ExecuteCopy()
        {
            try
            {
                if (_state->NOp != 2)
                    throw new InvalidOperationException(
                        string.Create(CultureInfo.InvariantCulture, $"ExecuteCopy requires 2 operands; got {_state->NOp}."));

                var dtype = _state->GetOpDType(1);  // target dtype
                bool bothContig = (_state->ItFlags & (uint)NDIterFlags.CONTIGUOUS) != 0;
                var path = bothContig ? CopyExecutionPath.Contiguous : CopyExecutionPath.General;
                var kernel = DirectILKernelGenerator.GetCopyKernel(new CopyKernelKey(dtype, path));

                int ndim = _state->NDim;
                long* srcStrides = stackalloc long[Math.Max(1, ndim)];
                long* dstStrides = stackalloc long[Math.Max(1, ndim)];
                FillElementStrides(0, srcStrides, ndim);
                FillElementStrides(1, dstStrides, ndim);

                kernel(
                    _state->GetDataPtr(0),
                    _state->GetDataPtr(1),
                    srcStrides,
                    dstStrides,
                    _state->Shape,
                    ndim,
                    _state->IterSize);
            }
            catch (Exception) when (MarkFailed())   // never entered: the filter only records the failure
            {
                throw;
            }
        }

        // =====================================================================
        // Path detection & helpers
        // =====================================================================

        /// <summary>
        /// Pick the right <see cref="ExecutionPath"/> for MixedType/Comparison
        /// kernel selection by scanning the post-coalesce stride picture.
        /// </summary>
        public ExecutionPath DetectExecutionPath()
        {
            if ((_state->ItFlags & (uint)NDIterFlags.CONTIGUOUS) != 0)
                return ExecutionPath.SimdFull;

            int ndim = _state->NDim;
            if (ndim == 0)
                return ExecutionPath.SimdFull;

            // "Scalar" = every stride is 0 across all dims (0-d or fully broadcast).
            bool op0Scalar = OperandIsScalar(0);
            bool op1Scalar = _state->NOp >= 2 && OperandIsScalar(1);

            if (op1Scalar && OperandIsContiguous(0)) return ExecutionPath.SimdScalarRight;
            if (op0Scalar && _state->NOp >= 2 && OperandIsContiguous(1)) return ExecutionPath.SimdScalarLeft;

            // Inner-dim contiguous for all operands = chunkable
            bool chunkable = true;
            for (int op = 0; op < _state->NOp; op++)
            {
                long inner = _state->GetStride(ndim - 1, op);
                if (inner != 0 && inner != 1) { chunkable = false; break; }
            }
            if (chunkable) return ExecutionPath.SimdChunk;

            return ExecutionPath.General;
        }

        private bool OperandIsScalar(int op)
        {
            for (int d = 0; d < _state->NDim; d++)
                if (_state->GetStride(d, op) != 0) return false;
            return true;
        }

        private bool OperandIsContiguous(int op)
        {
            long expected = 1;
            for (int d = _state->NDim - 1; d >= 0; d--)
            {
                long dim = _state->Shape[d];
                if (dim == 0) return true;
                if (dim != 1)
                {
                    if (_state->GetStride(d, op) != expected) return false;
                    expected *= dim;
                }
            }
            return true;
        }

        /// <summary>
        /// Copy operand <paramref name="op"/>'s post-coalesce element strides
        /// into <paramref name="dst"/>. The destination buffer must hold at
        /// least <paramref name="ndim"/> longs.
        ///
        /// DirectILKernelGenerator kernels expect ELEMENT strides (they multiply by
        /// elementSize internally). Do NOT convert to bytes here.
        /// </summary>
        private void FillElementStrides(int op, long* dst, int ndim)
        {
            for (int d = 0; d < ndim; d++)
                dst[d] = _state->GetStride(d, op);
        }

        /// <summary>
        /// Unified view of the inner-loop strides as bytes, regardless of
        /// whether the iterator is buffered. For buffered operands we reuse
        /// <see cref="NDIterState.BufStrides"/> (already bytes); for
        /// non-buffered we convert element strides.
        /// </summary>
        private long* GetInnerLoopByteStrides()
        {
            bool buffered = (_state->ItFlags & (uint)NDIterFlags.BUFFER) != 0;
            if (buffered)
                return _state->BufStrides;  // already bytes

            // Element strides for innermost axis × element size.
            // Stash in a heap buffer that lives as long as the state.
            // (Cheap: one per operand, reused across ForEach calls.)
            int nop = _state->NOp;
            long* cache = _state->InnerStrides;  // repurposed — filled below in bytes
            int inner = _state->NDim - 1;
            if (_state->NDim == 0)
            {
                for (int op = 0; op < nop; op++) cache[op] = 0;
            }
            else
            {
                for (int op = 0; op < nop; op++)
                    cache[op] = _state->GetStride(inner, op) * _state->SrcStrideUnits[op];
            }
            return cache;
        }

        /// <summary>
        /// Determine the accumulator dtype given the source dtype and op.
        /// Mirrors NEP50 widening (int32→int64 for Sum/Prod/CumSum, etc.).
        /// </summary>
        private static NPTypeCode DetermineAccumulatorType(NPTypeCode src, ReductionOp op, Type result)
        {
            // Sum/Prod/CumSum/CumProd widen integers to int64/uint64. Delegate to the canonical
            // GetAccumulatingType (NumPy 2.x widening) — the SAME map the direct reduction path
            // uses — so this NDIter path can never drift from it. A hand-rolled switch here had
            // drifted: it dropped SByte and Char entirely (they fell through to the input dtype,
            // so a strided sub-word PROD accumulated in 1/2 bytes and OVERFLOWED — np.prod over a
            // strided sbyte/char view returned garbage/0), and mis-widened Byte to Int64 instead
            // of UInt64.
            if (op == ReductionOp.Sum || op == ReductionOp.Prod ||
                op == ReductionOp.CumSum || op == ReductionOp.CumProd)
                return src.GetAccumulatingType();
            // Mean/Var/Std always compute in double.
            if (op == ReductionOp.Mean || op == ReductionOp.Var || op == ReductionOp.Std)
                return NPTypeCode.Double;
            return src;
        }

        // =====================================================================
        // Buffered binary path — avoids the Strides/ElementSizes mismatch bug
        // =====================================================================

        /// <summary>
        /// When BUFFERED is set, run the inner loop against the buffer instead
        /// of the source array, using BufStrides (already element-size-matched
        /// to the buffer dtype). After the kernel fills the output buffer,
        /// write-back happens via NDIterBufferManager.CopyFromBuffer on the
        /// WRITE operand.
        /// </summary>
        private void RunBufferedBinary(BinaryOp op)
        {
            // Buffered contract: DataPtrs point at tight buffers for buffered
            // operands and at the array position for unbuffered (linear) ones;
            // BufStrides holds each operand's effective inner byte stride.
            // The whole-array MixedType kernel needs dense (elemSize) or
            // scalar-broadcast (0) strides — pick the path accordingly, and
            // reject layouts it cannot express (Tier-3B handles those).
            bool dense0 = _state->BufStrides[0] == _state->GetElementSize(0);
            bool dense1 = _state->BufStrides[1] == _state->GetElementSize(1);
            bool dense2 = _state->BufStrides[2] == _state->GetElementSize(2);
            bool zero0 = _state->BufStrides[0] == 0;
            bool zero1 = _state->BufStrides[1] == 0;

            if (!dense2)
                throw new InvalidOperationException(
                    "ExecuteBinary (buffered): the output operand is neither buffered nor " +
                    "contiguous in iteration order. Route this layout through " +
                    "ExecuteElementWise*/ForEach (per-chunk kernels honor operand strides).");

            ExecutionPath path;
            if (dense0 && dense1) path = ExecutionPath.SimdFull;
            else if (zero0 && dense1) path = ExecutionPath.SimdScalarLeft;
            else if (dense0 && zero1) path = ExecutionPath.SimdScalarRight;
            else
                throw new InvalidOperationException(
                    "ExecuteBinary (buffered): input operands are neither buffered, contiguous, " +
                    "nor scalar-broadcast in iteration order. Route this layout through " +
                    "ExecuteElementWise*/ForEach.");

            var key = new MixedTypeKernelKey(
                _state->GetOpDType(0),
                _state->GetOpDType(1),
                _state->GetOpDType(2),
                op,
                path);
            var kernel = DirectILKernelGenerator.GetMixedTypeKernel(key);

            long lhsStr = 1, rhsStr = 1;

            // Drive across buffer fills. Iternext -> BufferedNext flushes the
            // window's WRITE operands (incl. the output buffer) back to the
            // arrays and refills — including after the final window, so no
            // manual write-back is needed here.
            do
            {
                long count = _state->BufTransferSize;
                if (count <= 0)
                    break;
                long shape0 = count;
                kernel(
                    (void*)_state->DataPtrs[0],
                    (void*)_state->DataPtrs[1],
                    (void*)_state->DataPtrs[2],
                    &lhsStr, &rhsStr, &shape0, 1, count);
            } while (BufferedWindowAdvance());

            // Single-fill case never enters Iternext (it returns false up front
            // only after flushing) — but if the loop exited via count<=0 or the
            // iterator was already exhausted, make sure the window is flushed.
            FlushIfBuffered();
        }

        /// <summary>
        ///     Advances a buffered iterator past the inner loop the kernel just consumed, regardless of EXTERNAL_LOOP — used by
        ///     the kernel drivers, whose kernels always consume whole inner loops: the reduce double loop's next outer step, or
        ///     the write-back, the move to the next fill and the fill (<see cref="NDIterBufferManager.BufferedNextInnerLoop"/>).
        /// </summary>
        /// <returns>True while the iteration continues; false at its end (the last buffer written back).</returns>
        /// <exception cref="ValueError">A string operand's conversion fails during a buffer transfer.</exception>
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        private bool BufferedWindowAdvance() => NDIterBufferManager.BufferedNextInnerLoop(ref *_state);

        /// <summary>
        ///     Ends a buffered iteration a kernel consumed in one inner loop: the buffers are written back and released, the
        ///     state NumPy's last iternext leaves (a no-op for an unbuffered iterator, delayed buffers, or a buffered iteration
        ///     that already ended).
        /// </summary>
        /// <exception cref="ValueError">A string operand's conversion fails during the write-back.</exception>
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        private void FlushIfBuffered()
        {
            uint f = _state->ItFlags;
            if ((f & (uint)NDIterFlags.BUFFER) != 0 && (f & (uint)NDIterFlags.DELAYBUF) == 0)
                NDIterBufferManager.FinishBufferedLoop(ref *_state);
        }

        // =====================================================================
        // Test-visible accessors (internal) — let the bridge tests poke state.
        // =====================================================================

        public NDIterState* RawState => _state;
    }
}
