using System;
using System.Collections.Concurrent;
using System.Reflection;
using System.Reflection.Emit;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

// =============================================================================
// DirectILKernelGenerator.InnerLoop2D.cs — 2-D coalesced-block element-wise kernel
// =============================================================================
//
// WHY THIS EXISTS
// ---------------
// A (rows, w) iteration that is CONTIGUOUS on the inner axis and STRIDED on the
// outer axis (the classic `m[:, :w]` column slice, `A op col`, `view op scalar`,
// a broadcast-row operand) cannot coalesce to 1-D, so the ordinary Tier-3B route
// drives it under EXTERNAL_LOOP: the iterator calls the per-chunk kernel ONCE PER
// ROW, advancing the odometer (NDIter.ExternalLoopNext) between calls. For a
// narrow w that pays, per row:
//   • the odometer advance (~4.5 ns), and
//   • the per-chunk kernel's OWN prologue — snapshot ptrs, then a runtime
//     SIMD-viability dispatch (stride==elemSize checks per operand) — which
//     re-runs on every call even though the answer is identical for every row.
// After all that, only w elements are processed.
//
// Measured on 2M f64 as (rows, w): np.positive/np.sqrt on such a view sat at
// ~0.8-0.9x NumPy for small w, while a hand-written 2-D loop (one prologue, an
// inner SIMD run, a per-row pointer bump) is ~1.7-2.1x FASTER than NumPy — the
// whole gap is the per-row overhead, not the memory traffic (docs/NDITER_PERF_
// DISCOVERY.md §7 angle 2; docs/NDITER_2D_BLOCK_KERNEL.md).
//
// THE 2-D CONTRACT
// ----------------
//   void(void** dataptrs, long* innerByteStrides, long innerCount,
//        long* outerByteStrides, long outerCount)
//
// The kernel loops the OUTER axis itself: it runs the inner-mode dispatch and the
// loop-bound setup ONCE, then for each of `outerCount` rows it executes the
// 4x-unrolled SIMD + remainder + tail inner loop over `innerCount` elements
// (addressed as ptr + i*elemSize, exactly like the 1-D EmitSimdContigLoop) and
// advances each operand pointer by its own `outerByteStrides[op]`. So neither the
// odometer nor the prologue runs per row.
//
// INNER MODES (the second-generation contract, 2026-09-03)
// --------------------------------------------------------
// Every INPUT operand's inner byte stride is either elemSize (C — contiguous row)
// or 0 (S — a value broadcast along the row: `add(A, col)`, `multiply(view, 2.0)`,
// `x - mean[:, None]`); the output's is always elemSize. The kernel dispatches on
// the (mode…) pattern once per call — unary {C, S}, binary {CC, SC, CS} — and each
// pattern owns a full 2-D loop: an S operand is loaded once per row, broadcast
// with Vector.Create, and re-used by every vector op of that row (the L3-d shape
// the per-chunk kernel emits per chunk, here hoisted per row). The first-generation
// kernel required C for every operand, so those shapes fell back to the per-row
// route at ~7x the cost of the row-broadcast case the kernel already handled.
// Three or more inputs (np.clip's (x, lo, hi): a row bound and a scalar, a column
// bound) dispatch the same way over all 2^N patterns: the all-C block stays inline
// and every other pattern is a STAGE — a DynamicMethod of its own, compiled on its
// first call, so the kernel's inline budget is not split N ways
// (DirectILKernelGenerator.InnerLoop.BroadcastPatterns.cs). Before them a ternary
// kernel with any S input ran the scalar 2-D block (np.clip(m, row, hi): 0.2-0.7x
// NumPy, now 4.7-27x at 100K).
//
// SUB-VECTOR ROWS — the masked tail
// ---------------------------------
// The row remainder `innerCount % lanes` (and the WHOLE row when innerCount <
// lanes: xyz triples, `m[:, :2]`, RGB channels) used to run a scalar loop, one
// element per compare-and-branch; for a compute op such as sqrt that is scalar-
// throughput-bound and lost to NumPy (0.4-0.5x at w=2/3), because NumPy's inner
// loops finish their tail with a masked vector (npyv_load_tillz / npyv_store_till
// = vmaskmovpd/vmaskmovps on AVX2). This kernel does the same for 32/64-bit lanes
// on AVX (floating point) or AVX2 (integers). Build the lane mask once per call.
// Masked loads and stores touch only active elements. Inactive integer inputs
// become one before the operation, preventing division by zero. Floating
// inputs stay zero. Hosts without masked memory operations and 1/2-byte
// lanes keep the scalar tail.
//
// SCALAR-ONLY BLOCK
// -----------------
// Ops WITHOUT a vector body (the f64 transcendental family, power, mod, mixed-
// dtype fused converts, Half/Decimal/Complex) get the same outer-loop treatment
// around a scalar inner loop — constant-stride addressing when every operand's
// inner stride is its own element size, runtime strides otherwise (which also
// covers an S operand). The first-generation kernel required a vector body, so
// those ops paid the per-row route (exp on 4-wide rows: +43% over contiguous).
//
// SCOPE / GATING (enforced by NDIterRef.TryExecute2DElementwise before compiling)
// ------------------------------------------------------------------------------
//   • unbuffered, no where= mask, EXTERNAL_LOOP, NDim >= 2
//   • output inner axis element-contiguous; every input inner axis contiguous OR
//     broadcast (element stride 1 or 0)
//   • the trailing outer axes that every operand walks contiguously fold into one
//     (outerCount, outerStride); any leading axes left are walked by the caller
//     with a per-BLOCK odometer (a doubly-strided x[::2, :, :w] costs one kernel
//     call per plane, not per row)
// A buffered cast, a masked ufunc, or a strided (gather) inner axis keeps the
// per-chunk ForEach route unchanged.
//
// The emitted bodies are the SAME scalarBody/vectorBody emit delegates the 1-D
// kernel uses, so the arithmetic is byte-identical to the ForEach path; only the
// loop structure differs, and element-wise ops carry no cross-element state.
//
// =============================================================================

namespace NumSharp.Backends.Kernels
{
    /// <summary>
    /// A whole-2-D-block element-wise kernel: it loops the outer (strided) axis
    /// itself, running an inner SIMD loop over <paramref name="innerCount"/>
    /// elements per row and advancing each operand pointer by
    /// <paramref name="outerByteStrides"/>[op]. One call covers the whole
    /// coalesced 2-D block.
    /// </summary>
    /// <param name="dataptrs">One byte-pointer per operand (inputs then output), at the block start.</param>
    /// <param name="innerByteStrides">Per-operand inner-axis stride in BYTES: the element size (a contiguous row) or 0 (an input broadcast along the row). The output's is always the element size.</param>
    /// <param name="innerCount">Elements per row (the inner axis length).</param>
    /// <param name="outerByteStrides">Per-operand outer-axis stride in BYTES (may be 0 for a broadcast operand, or negative).</param>
    /// <param name="outerCount">Number of rows (the outer axis length).</param>
    public unsafe delegate void ND2DElementwiseKernel(
        void** dataptrs, long* innerByteStrides, long innerCount, long* outerByteStrides, long outerCount);

    public static partial class DirectILKernelGenerator
    {
        #region 2-D coalesced-block kernel cache

        /// <summary>
        /// Packed-key cache for the 2-D block kernels. Separate from
        /// <see cref="_innerLoopKeyCache"/> because the delegate type differs
        /// (<see cref="ND2DElementwiseKernel"/> vs <see cref="NDInnerLoopFunc"/>).
        /// A (op, dtypes) key can appear in both — the same ufunc served either
        /// per-chunk (contiguous / 1-D) or as one 2-D block (strided narrow rows).
        /// </summary>
        internal static readonly ConcurrentDictionary<InnerLoopKernelKey, ND2DElementwiseKernel> _innerLoop2DCache = new();

        /// <summary>Look up a 2-D block kernel by its packed key without building a string.</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static bool TryGet2DKernel(in InnerLoopKernelKey key, out ND2DElementwiseKernel kernel)
            => _innerLoop2DCache.TryGetValue(key, out kernel!);

        /// <summary>
        /// Serve the 2-D block kernel from the cache, else compile it under the
        /// equivalent (op, dtypes) identity and register it. The bodies must be
        /// the SAME ones the per-chunk kernel for this key would use, so the two
        /// routes stay byte-identical.
        /// </summary>
        internal static ND2DElementwiseKernel Compile2DElementwiseKernel(
            NPTypeCode[] operandTypes,
            Action<ILGenerator> scalarBody,
            Action<ILGenerator>? vectorBody,
            in InnerLoopKernelKey key)
        {
            if (_innerLoop2DCache.TryGetValue(key, out var cached))
                return cached;

            var kernel = Generate2DElementwiseKernel(operandTypes, scalarBody, vectorBody, key.ToCacheKey());
            _innerLoop2DCache.TryAdd(key, kernel);
            return kernel;
        }

        #endregion

        #region Masked-tail support

        // All row drivers use the same mask representation as the vector body.
        // Masked-off integer inputs are filled with one to keep division safe.
        private readonly record struct MaskSupport(
            Type Element, int Lanes, bool Is32, MethodInfo MaskLoad, MethodInfo MaskStore,
            MethodInfo MaskBroadcast, MethodInfo MaskElements, MethodInfo MaskGreaterThan,
            MethodInfo? MaskAs, MethodInfo? One, MethodInfo? AndNot, MethodInfo? Or)
        {
            // .NET 8 exposes masked memory operations up to 256 bits. Split only
            // the memory access and leave arithmetic and the fill mask full-width.
            private bool Split => VectorBits == 512 && MaskLoad.DeclaringType != typeof(Avx512F);

            // Stack on entry: the base address. Even a partial vector must never
            // read or write disabled lanes, which can lie beyond a guard page.
            public void EmitLoad(ILGenerator il, LocalBuilder mask)
            {
                if (!Split)
                {
                    il.Emit(OpCodes.Ldloc, mask);
                    if (VectorBits == 512)
                        il.EmitCall(OpCodes.Call, VectorMethodCache.Zero(512, Element), null);
                    il.EmitCall(OpCodes.Call, MaskLoad, null);
                    return;
                }

                EmitHalves(il, mask, null);
                il.EmitCall(OpCodes.Call, VectorMethodCache.CreateFromHalves(512, Element), null);
            }

            public void EmitStore(ILGenerator il, LocalBuilder mask, LocalBuilder value)
            {
                if (Split)
                {
                    EmitHalves(il, mask, value);
                    return;
                }
                il.Emit(OpCodes.Ldloc, mask);
                il.Emit(OpCodes.Ldloc, value);
                il.EmitCall(OpCodes.Call, MaskStore, null);
            }

            private void EmitHalves(ILGenerator il, LocalBuilder mask, LocalBuilder? value)
            {
                var address = il.DeclareLocal(typeof(nint));
                il.Emit(OpCodes.Stloc, address);
                for (int half = 0; half < 2; half++)
                {
                    var get = half == 0 ? VectorMethodCache.GetLower(512, Element)
                                        : VectorMethodCache.GetUpper(512, Element);
                    il.Emit(OpCodes.Ldloc, address);
                    if (half != 0)
                    {
                        il.Emit(OpCodes.Ldc_I4, 32);
                        il.Emit(OpCodes.Add);
                    }
                    il.Emit(OpCodes.Ldloc, mask);
                    il.EmitCall(OpCodes.Call, get, null);
                    if (value != null)
                    {
                        il.Emit(OpCodes.Ldloc, value);
                        il.EmitCall(OpCodes.Call, get, null);
                    }
                    il.EmitCall(OpCodes.Call, value == null ? MaskLoad : MaskStore, null);
                }
            }
        }

        private static bool TryGetMaskSupport(NPTypeCode dtype, out MaskSupport support)
        {
            support = default;
            bool integer = dtype is NPTypeCode.Int32 or NPTypeCode.UInt32 or NPTypeCode.Int64 or NPTypeCode.UInt64;
            if (VectorBits == 0 || (integer ? !Avx2.IsSupported : !Avx.IsSupported) ||
                (!integer && dtype is not (NPTypeCode.Single or NPTypeCode.Double)))
                return false;

            var clr = GetClrType(dtype);
            bool is32 = GetTypeSize(dtype) == 4;
            Type maskElem = is32 ? typeof(int) : typeof(long);
            Type owner = integer ? typeof(Avx2) : typeof(Avx);
            int bits = VectorBits;
#if NET10_0_OR_GREATER
            if (bits == 512 && Avx512F.IsSupported)
                owner = typeof(Avx512F);
#endif
            int memoryBits = owner == typeof(Avx512F) ? 512 : Math.Min(bits, 256);
            Type vector = VectorMethodCache.V(memoryBits, clr);
            Type pointer = clr.MakePointerType();
            Type[] storeArgs = { pointer, vector, vector };
            var load = owner.GetMethod("MaskLoad", memoryBits == 512 ? storeArgs : new[] { pointer, vector })
                ?? throw new MissingMethodException(owner.Name, "MaskLoad");
            var store = owner.GetMethod("MaskStore", storeArgs)
                ?? throw new MissingMethodException(owner.Name, "MaskStore");

            support = new MaskSupport(clr, GetVectorCount(dtype), is32, load, store,
                VectorMethodCache.CreateBroadcast(bits, maskElem),
                VectorMethodCache.CreateElements(bits, maskElem),
                VectorMethodCache.GreaterThan(bits, maskElem),
                clr == maskElem ? null : VectorMethodCache.As(bits, maskElem, clr),
                integer ? VectorMethodCache.One(bits, clr) : null,
                integer ? VectorMethodCache.Generic(bits, "AndNot", clr, paramCount: 2) : null,
                integer ? VectorMethodCache.Operator(bits, clr, "op_BitwiseOr") : null);
            return true;
        }

        #endregion

        #region Generation

        private static void EmitLdarg(ILGenerator il, int index)
        {
            switch (index)
            {
                case 0: il.Emit(OpCodes.Ldarg_0); break;
                case 1: il.Emit(OpCodes.Ldarg_1); break;
                case 2: il.Emit(OpCodes.Ldarg_2); break;
                case 3: il.Emit(OpCodes.Ldarg_3); break;
                default: il.Emit(OpCodes.Ldarg_S, (byte)index); break;
            }
        }

        private const int Arg2DDataPtrs = 0, Arg2DInnerStrides = 1, Arg2DInnerCount = 2, Arg2DOuterStrides = 3, Arg2DOuterCount = 4;

        /// <summary>
        /// Emit one 2-D block kernel: the per-call inner-mode dispatch over the C / S patterns, their SIMD blocks, the
        /// scalar 2-D block, and — in the reversed-run VARIANT only — the stages for reversed input rows.
        /// </summary>
        /// <param name="operandTypes">Inputs then the output.</param>
        /// <param name="scalarBody">Per-element body.</param>
        /// <param name="vectorBody">Optional per-vector body.</param>
        /// <param name="cacheKey">The kernel's identity (names the method and its stages).</param>
        /// <param name="withReversedRuns">
        /// False: the kernel the 2-D route has always used, its IL unchanged. True: the reversed-run variant
        /// (DirectILKernelGenerator.InnerLoop.Reversed.cs) <c>NDIterRef</c> picks only for an iteration with a reversed
        /// input row. Its stage calls make the binary kernel a non-leaf method, and the JIT then allocates the whole
        /// method's registers differently (callee-saved registers, a frame, a spill — seen in the disassembly), so
        /// the iterations without a reversed row keep the plain kernel.
        /// </param>
        /// <param name="withStationaryOut">
        /// True: the stationary-out variant a reduction's rows run (DirectILKernelGenerator.InnerLoop2D.Stationary.cs) —
        /// a call whose first input IS the output at outer stride 0 holds the out row in registers across the rows,
        /// before the kernel's own dispatch. The element-wise routes never produce such a call and keep the plain kernel.
        /// </param>
        /// <returns>The kernel.</returns>
        private static ND2DElementwiseKernel Generate2DElementwiseKernel(
            NPTypeCode[] operandTypes,
            Action<ILGenerator> scalarBody,
            Action<ILGenerator>? vectorBody,
            string cacheKey,
            bool withReversedRuns = false,
            bool withStationaryOut = false)
        {
            string variant = withStationaryOut ? "_so" : withReversedRuns ? "_rv" : "";
            var dm = new DynamicMethod(
                name: $"ND2DLoop_{Sanitize(cacheKey)}{variant}",
                returnType: typeof(void),
                parameterTypes: new[] { typeof(void**), typeof(long*), typeof(long), typeof(long*), typeof(long) },
                owner: typeof(DirectILKernelGenerator),
                skipVisibility: true);

            var il = dm.GetILGenerator();

            int nOp = operandTypes.Length;
            int nIn = nOp - 1;
            var ptrLocals = new LocalBuilder[nOp];
            var innerStrideLocals = new LocalBuilder[nOp];
            var outerStrideLocals = new LocalBuilder[nOp];
            for (int op = 0; op < nOp; op++)
            {
                ptrLocals[op] = il.DeclareLocal(typeof(byte*));
                innerStrideLocals[op] = il.DeclareLocal(typeof(long));
                outerStrideLocals[op] = il.DeclareLocal(typeof(long));
            }

            // ---- Prologue (ONCE per call): ptr[op] = dataptrs[op]; inner/outer[op] = strides[op]. ----
            for (int op = 0; op < nOp; op++)
            {
                EmitLdarg(il, Arg2DDataPtrs);
                if (op > 0)
                {
                    il.Emit(OpCodes.Ldc_I4, op * IntPtr.Size);
                    il.Emit(OpCodes.Conv_I);
                    il.Emit(OpCodes.Add);
                }
                il.Emit(OpCodes.Ldind_I);
                il.Emit(OpCodes.Stloc, ptrLocals[op]);
            }
            EmitLoadStrideArray(il, Arg2DInnerStrides, nOp, innerStrideLocals);
            EmitLoadStrideArray(il, Arg2DOuterStrides, nOp, outerStrideLocals);

            var lblScalar = il.DefineLabel();
            var lblEnd = il.DefineLabel();

            bool simdPossible = vectorBody != null && CanSimdAllOperands(operandTypes);
            if (simdPossible)
            {
                int elemSize = GetTypeSize(operandTypes[0]);   // all operands same dtype here

                // The reversed-run variant only: a reversed input row (inner byte stride -elemSize)
                // runs a reversed-run stage (InnerLoop.Reversed.cs) for one- and two-input kernels the
                // host can reverse lanes for; the C / S patterns below go there instead of the scalar
                // block when they miss. In the plain kernel lblNotCS IS lblScalar, the IL unchanged.
                bool reversedPossible = withReversedRuns && nIn <= MaxReversedRunInputs && CanReverseLanes(operandTypes[0]);
                var lblTryReversed = il.DefineLabel();
                var lblNotCS = reversedPossible ? lblTryReversed : lblScalar;

                // The stationary-out variant only: a reduction's {o, x, o} call (the first input IS the output, at outer
                // stride 0) holds the out row in registers across the rows (InnerLoop2D.Stationary.cs); any other call
                // falls through to the dispatch below.
                if (withStationaryOut && nIn == 2)
                {
                    var lblNotStationary = il.DefineLabel();
                    Emit2DStationaryOutDispatch(il, operandTypes, ptrLocals, innerStrideLocals, outerStrideLocals,
                        vectorBody!, scalarBody, cacheKey, lblNotStationary, lblEnd);
                    il.MarkLabel(lblNotStationary);
                }

                // The output row must be contiguous for the vector store.
                il.Emit(OpCodes.Ldloc, innerStrideLocals[nIn]);
                il.Emit(OpCodes.Ldc_I8, (long)elemSize);
                il.Emit(OpCodes.Bne_Un, lblScalar);

                if (nIn == 1)
                {
                    // Unary: input contiguous (C) or broadcast along the row (S).
                    var lblC = il.DefineLabel();
                    var lblS = il.DefineLabel();
                    il.Emit(OpCodes.Ldloc, innerStrideLocals[0]);
                    il.Emit(OpCodes.Ldc_I8, (long)elemSize);
                    il.Emit(OpCodes.Beq, lblC);
                    il.Emit(OpCodes.Ldloc, innerStrideLocals[0]);
                    il.Emit(OpCodes.Ldc_I8, 0L);
                    il.Emit(OpCodes.Beq, lblS);
                    il.Emit(OpCodes.Br, lblNotCS);

                    il.MarkLabel(lblC);
                    Emit2DSimdBlock(il, operandTypes, ptrLocals, outerStrideLocals, new[] { false }, vectorBody!, scalarBody);
                    il.Emit(OpCodes.Br, lblEnd);

                    il.MarkLabel(lblS);
                    Emit2DSimdBlock(il, operandTypes, ptrLocals, outerStrideLocals, new[] { true }, vectorBody!, scalarBody);
                    il.Emit(OpCodes.Br, lblEnd);
                }
                else if (nIn == 2)
                {
                    // Binary: (e,e) → CC, (0,e) → SC, (e,0) → CS; (0,0) and anything else → scalar.
                    var lblCC = il.DefineLabel();
                    var lblSC = il.DefineLabel();
                    var lblCS = il.DefineLabel();
                    var lblLhsIsZero = il.DefineLabel();

                    il.Emit(OpCodes.Ldloc, innerStrideLocals[0]);
                    il.Emit(OpCodes.Ldc_I8, 0L);
                    il.Emit(OpCodes.Beq, lblLhsIsZero);

                    il.Emit(OpCodes.Ldloc, innerStrideLocals[0]);
                    il.Emit(OpCodes.Ldc_I8, (long)elemSize);
                    il.Emit(OpCodes.Bne_Un, lblNotCS);

                    il.Emit(OpCodes.Ldloc, innerStrideLocals[1]);
                    il.Emit(OpCodes.Ldc_I8, (long)elemSize);
                    il.Emit(OpCodes.Beq, lblCC);
                    il.Emit(OpCodes.Ldloc, innerStrideLocals[1]);
                    il.Emit(OpCodes.Ldc_I8, 0L);
                    il.Emit(OpCodes.Beq, lblCS);
                    il.Emit(OpCodes.Br, lblNotCS);

                    il.MarkLabel(lblLhsIsZero);
                    il.Emit(OpCodes.Ldloc, innerStrideLocals[1]);
                    il.Emit(OpCodes.Ldc_I8, (long)elemSize);
                    il.Emit(OpCodes.Bne_Un, lblNotCS);
                    il.Emit(OpCodes.Br, lblSC);

                    il.MarkLabel(lblCC);
                    // With two contiguous inputs and fewer than a quarter of the
                    // lanes live, a native AVX-512 masked integer store per row
                    // was slower on large arrays of three-column rows. Use the
                    // scalar block for these short rows, once per block.
                    if (operandTypes[0] is NPTypeCode.Int32 or NPTypeCode.UInt32 &&
                        TryGetMaskSupport(operandTypes[0], out var mask) && mask.MaskStore.DeclaringType == typeof(Avx512F))
                    {
                        EmitLdarg(il, Arg2DInnerCount);
                        il.Emit(OpCodes.Ldc_I8, (long)mask.Lanes / 4);
                        il.Emit(OpCodes.Blt, lblScalar);
                    }
                    Emit2DSimdBlock(il, operandTypes, ptrLocals, outerStrideLocals, new[] { false, false }, vectorBody!, scalarBody);
                    il.Emit(OpCodes.Br, lblEnd);

                    il.MarkLabel(lblSC);
                    Emit2DSimdBlock(il, operandTypes, ptrLocals, outerStrideLocals, new[] { true, false }, vectorBody!, scalarBody);
                    il.Emit(OpCodes.Br, lblEnd);

                    il.MarkLabel(lblCS);
                    Emit2DSimdBlock(il, operandTypes, ptrLocals, outerStrideLocals, new[] { false, true }, vectorBody!, scalarBody);
                    il.Emit(OpCodes.Br, lblEnd);
                }
                else if (nIn <= MaxBroadcastPatternInputs)
                {
                    // Ternary and wider: every input row contiguous (C) or broadcast along the row
                    // (S) — pattern 0 is the inline all-C block, each other C/S pattern a stage of
                    // its own (InnerLoop.BroadcastPatterns.cs: one method per pattern keeps the JIT's
                    // inline budget per method); any other inner stride → the scalar block.
                    Emit2DBroadcastPatternDispatch(il, operandTypes, ptrLocals, innerStrideLocals, outerStrideLocals,
                        vectorBody!, scalarBody, cacheKey, lblScalar, lblEnd);
                }
                else
                {
                    // Inputs past MaxBroadcastPatternInputs: every input contiguous, else scalar.
                    for (int op = 0; op < nIn; op++)
                    {
                        il.Emit(OpCodes.Ldloc, innerStrideLocals[op]);
                        il.Emit(OpCodes.Ldc_I8, (long)elemSize);
                        il.Emit(OpCodes.Bne_Un, lblScalar);
                    }
                    Emit2DSimdBlock(il, operandTypes, ptrLocals, outerStrideLocals, new bool[nIn], vectorBody!, scalarBody);
                    il.Emit(OpCodes.Br, lblEnd);
                }

                // Reversed input rows: the C / R / S pattern's stage, or the scalar block for any
                // other inner stride (the unary and binary checks above jump here).
                if (reversedPossible)
                {
                    il.MarkLabel(lblTryReversed);
                    Emit2DReversedRunDispatch(il, operandTypes, innerStrideLocals, vectorBody!, scalarBody, cacheKey,
                        lblScalar, lblEnd);
                }
            }

            // ---- Scalar 2-D fallback (always present). ----
            // Constant-stride addressing when every operand's inner stride is its own element
            // size (the JIT folds the multiply to a shift), runtime strides otherwise — which is
            // what serves a broadcast (stride-0) input on the scalar path.
            il.MarkLabel(lblScalar);
            var lblStrided = il.DefineLabel();
            for (int op = 0; op < nOp; op++)
            {
                il.Emit(OpCodes.Ldloc, innerStrideLocals[op]);
                il.Emit(OpCodes.Ldc_I8, (long)GetTypeSize(operandTypes[op]));
                il.Emit(OpCodes.Bne_Un, lblStrided);
            }
            Emit2DScalarBlock(il, operandTypes, ptrLocals, innerStrideLocals, outerStrideLocals, contig: true, scalarBody);
            il.Emit(OpCodes.Br, lblEnd);

            il.MarkLabel(lblStrided);
            Emit2DScalarBlock(il, operandTypes, ptrLocals, innerStrideLocals, outerStrideLocals, contig: false, scalarBody);

            il.MarkLabel(lblEnd);
            il.Emit(OpCodes.Ret);
            return dm.CreateDelegate<ND2DElementwiseKernel>();
        }

        /// <summary>locals[op] = ((long*)arg)[op] for each operand.</summary>
        private static void EmitLoadStrideArray(ILGenerator il, int argIndex, int nOp, LocalBuilder[] locals)
        {
            for (int op = 0; op < nOp; op++)
            {
                EmitLdarg(il, argIndex);
                if (op > 0)
                {
                    il.Emit(OpCodes.Ldc_I4, op * sizeof(long));
                    il.Emit(OpCodes.Conv_I);
                    il.Emit(OpCodes.Add);
                }
                il.Emit(OpCodes.Ldind_I8);
                il.Emit(OpCodes.Stloc, locals[op]);
            }
        }

        /// <summary>
        /// Emit: for each operand, ptr[op] += outerByteStride[op] (the per-row advance).
        /// </summary>
        private static void EmitAdvanceRow(ILGenerator il, LocalBuilder[] ptrLocals, LocalBuilder[] outerStrideLocals)
        {
            for (int op = 0; op < ptrLocals.Length; op++)
            {
                il.Emit(OpCodes.Ldloc, ptrLocals[op]);
                il.Emit(OpCodes.Ldloc, outerStrideLocals[op]);
                il.Emit(OpCodes.Conv_I);
                il.Emit(OpCodes.Add);
                il.Emit(OpCodes.Stloc, ptrLocals[op]);
            }
        }

        /// <summary>
        /// Emit one inner-mode pattern's 2-D loop: <paramref name="isScalar"/>[op] marks an input
        /// that is broadcast along the row (loaded and Vector.Create'd ONCE per row), every other
        /// input and the output are contiguous rows addressed as <c>ptr + i*elemSize</c>. The
        /// inner-loop bound computations (unrollEnd, vectorEnd, the tail mask) are HOISTED above
        /// the outer loop because innerCount is the same for every row, and the ROW SHAPE is
        /// decided once per call, not once per row:
        /// <list type="bullet">
        ///   <item><b>generic</b> — the 4x-unrolled SIMD + 1-vector remainder + tail inner loop
        ///   (the masked vector when the host has it, the scalar loop otherwise), mirroring
        ///   <see cref="EmitSimdContigLoop"/>'s inner shape so the two routes produce identical
        ///   results;</item>
        ///   <item><b>one-vector rows</b> (<c>innerCount == lanes</c>: an (N,4) f64, (N,8) f32,
        ///   (N,32) u8 block) — a single full vector op per row and NO inner loop, so the row costs
        ///   its loads/op/store plus the pointer bump; the generic shape paid three loop compares
        ///   and an index update per row for the same work (measured 2.03 vs 1.59 ns/row on 1M);</item>
        ///   <item><b>sub-vector rows</b> (<c>innerCount &lt; lanes</c>, masked hosts) — a single
        ///   masked vector op per row: xyz triples, pairs, RGB, all with no inner loop.</item>
        /// </list>
        /// The inner loop never mutates the base pointers; after a row the outer loop advances each
        /// by its own byte stride.
        /// </summary>
        /// <param name="il">The kernel's (or stage's) generator.</param>
        /// <param name="operandTypes">Inputs then the output; one shared SIMD dtype.</param>
        /// <param name="ptrLocals">Per-operand pointers at the block's first row.</param>
        /// <param name="outerStrideLocals">Per-operand outer (row) byte strides.</param>
        /// <param name="isScalar">Per input: broadcast along the row (S) or not.</param>
        /// <param name="vectorBody">The op's vector body.</param>
        /// <param name="scalarBody">The op's scalar body (the tail on hosts without masked tails).</param>
        /// <param name="isReversed">
        /// Null (no reversed input — the shape this block always had), or per input whether its row is REVERSED
        /// (inner byte stride −elemSize, a reversed-run stage of InnerLoop.Reversed.cs): such an input loads the
        /// V elements that end at its logical element with one contiguous load and a lane reversal, its masked tail
        /// uses the reversed lane mask, and its scalar tail walks down from the row's first element. A block with
        /// none reversed emits exactly the IL it always did.
        /// </param>
        private static void Emit2DSimdBlock(
            ILGenerator il,
            NPTypeCode[] operandTypes,
            LocalBuilder[] ptrLocals,
            LocalBuilder[] outerStrideLocals,
            bool[] isScalar,
            Action<ILGenerator> vectorBody,
            Action<ILGenerator> scalarBody,
            bool[]? isReversed = null)
        {
            int nOp = operandTypes.Length;
            int nIn = nOp - 1;
            NPTypeCode outType = operandTypes[nIn];
            int elemSize = GetTypeSize(outType);
            long vectorCount = GetVectorCount(outType);
            long unrollStep = vectorCount * 4;
            var laneClr = GetSimdLaneType(outType);
            var vecType = VectorMethodCache.V(VectorBits, laneClr);

            // A two-lane vector leaves at most one unmasked element. A scalar
            // load and store are cheaper there. A where= group still needs its mask.
            bool masked = TryGetMaskSupport(outType, out var ms) && ms.Lanes == vectorCount && vectorCount > 2;

            var ctx = new Simd2DContext
            {
                OperandTypes = operandTypes,
                PtrLocals = ptrLocals,
                OuterStrideLocals = outerStrideLocals,
                IsScalar = isScalar,
                VectorBody = vectorBody,
                ScalarBody = scalarBody,
                ElemSize = elemSize,
                VectorCount = vectorCount,
                Masked = masked,
                Mask = ms,
                LocUnrollEnd = il.DeclareLocal(typeof(long)),   // innerCount - unrollStep (hoisted)
                LocVectorEnd = il.DeclareLocal(typeof(long)),   // innerCount - vectorCount (hoisted)
                LocI = il.DeclareLocal(typeof(long)),           // inner element index
                LocOuter = il.DeclareLocal(typeof(long)),       // remaining rows
                LocVScalar = new LocalBuilder?[nIn],
                LocScalarVal = new LocalBuilder?[nIn],
            };
            if (masked)
            {
                ctx.LocTail = il.DeclareLocal(typeof(long));
                ctx.LocMask = il.DeclareLocal(vecType);
                ctx.LocOutVec = il.DeclareLocal(vecType);
                if (ms.One != null) ctx.LocFill = il.DeclareLocal(vecType);
            }
            for (int op = 0; op < nIn; op++)
            {
                if (!isScalar[op]) continue;
                ctx.LocVScalar[op] = il.DeclareLocal(vecType);
                ctx.LocScalarVal[op] = il.DeclareLocal(GetClrType(operandTypes[op]));
            }

            // ---- Reversed input rows: j = -i addresses them, the lane-reversal control is read once per call ----
            if (isReversed != null && Array.IndexOf(isReversed, true) >= 0)
            {
                ctx.IsReversed = isReversed;
                ctx.LocJ = il.DeclareLocal(typeof(long));
                ctx.LocControl = EmitReverseControl(il, outType);
                if (masked)
                    ctx.LocRevMask = il.DeclareLocal(vecType);
            }

            // ---- Hoisted bounds ----
            // unrollEnd = innerCount - unrollStep
            EmitLdarg(il, Arg2DInnerCount);
            il.Emit(OpCodes.Ldc_I8, unrollStep);
            il.Emit(OpCodes.Sub);
            il.Emit(OpCodes.Stloc, ctx.LocUnrollEnd);

            // vectorEnd = innerCount - vectorCount
            EmitLdarg(il, Arg2DInnerCount);
            il.Emit(OpCodes.Ldc_I8, vectorCount);
            il.Emit(OpCodes.Sub);
            il.Emit(OpCodes.Stloc, ctx.LocVectorEnd);

            if (masked)
            {
                // tail = innerCount & (lanes - 1)   (lanes is a power of two)
                EmitLdarg(il, Arg2DInnerCount);
                il.Emit(OpCodes.Ldc_I8, vectorCount - 1);
                il.Emit(OpCodes.And);
                il.Emit(OpCodes.Stloc, ctx.LocTail!);

                // mask = GreaterThan(Create(tail), {0, 1, …, lanes-1})  — all-ones where lane < tail
                il.Emit(OpCodes.Ldloc, ctx.LocTail!);
                if (ms.Is32) il.Emit(OpCodes.Conv_I4);
                il.EmitCall(OpCodes.Call, ms.MaskBroadcast, null);
                for (int k = 0; k < ms.Lanes; k++)
                {
                    if (ms.Is32) il.Emit(OpCodes.Ldc_I4, k);
                    else il.Emit(OpCodes.Ldc_I8, (long)k);
                }
                il.EmitCall(OpCodes.Call, ms.MaskElements, null);
                il.EmitCall(OpCodes.Call, ms.MaskGreaterThan, null);
                if (ms.MaskAs != null)
                    il.EmitCall(OpCodes.Call, ms.MaskAs, null);
                il.Emit(OpCodes.Stloc, ctx.LocMask!);

                if (ctx.LocRevMask != null)
                {
                    // revMask = GreaterThan(Create(tail), {lanes-1, …, 0}) — all-ones where lanes-1-lane < tail,
                    // i.e. the TOP `tail` lanes: a reversed row's last `tail` elements end the load that starts
                    // V-1 elements below them, so they sit in the top lanes until the reversal moves them down.
                    il.Emit(OpCodes.Ldloc, ctx.LocTail!);
                    if (ms.Is32) il.Emit(OpCodes.Conv_I4);
                    il.EmitCall(OpCodes.Call, ms.MaskBroadcast, null);
                    for (int k = ms.Lanes - 1; k >= 0; k--)
                    {
                        if (ms.Is32) il.Emit(OpCodes.Ldc_I4, k);
                        else il.Emit(OpCodes.Ldc_I8, (long)k);
                    }
                    il.EmitCall(OpCodes.Call, ms.MaskElements, null);
                    il.EmitCall(OpCodes.Call, ms.MaskGreaterThan, null);
                    if (ms.MaskAs != null)
                        il.EmitCall(OpCodes.Call, ms.MaskAs, null);
                    il.Emit(OpCodes.Stloc, ctx.LocRevMask);
                }

                if (ctx.LocFill != null)
                {
                    // fill = AndNot(One, mask) — a 1 in every masked-OFF lane, 0 elsewhere.
                    il.EmitCall(OpCodes.Call, ms.One!, null);
                    il.Emit(OpCodes.Ldloc, ctx.LocMask!);
                    il.EmitCall(OpCodes.Call, ms.AndNot!, null);
                    il.Emit(OpCodes.Stloc, ctx.LocFill);
                }
            }

            // ---- Per-CALL row-shape dispatch ----
            var lblShortFull = il.DefineLabel();
            var lblShortMasked = il.DefineLabel();
            var lblBlockEnd = il.DefineLabel();

            EmitLdarg(il, Arg2DInnerCount);
            il.Emit(OpCodes.Ldc_I8, vectorCount);
            il.Emit(OpCodes.Beq, lblShortFull);
            if (masked)
            {
                EmitLdarg(il, Arg2DInnerCount);
                il.Emit(OpCodes.Ldc_I8, vectorCount);
                il.Emit(OpCodes.Blt, lblShortMasked);
            }

            // ===== GENERIC ROWS: 4x-unrolled SIMD + 1-vector remainder + tail =====
            Emit2DOuterLoop(il, ctx, il2 =>
            {
                var lblUnroll = il2.DefineLabel();
                var lblUnrollEnd = il2.DefineLabel();
                var lblRem = il2.DefineLabel();
                var lblRemEnd = il2.DefineLabel();
                var lblTailEnd = il2.DefineLabel();

                // i = 0 (and j = -i = 0 when a reversed row is read)
                il2.Emit(OpCodes.Ldc_I8, 0L);
                il2.Emit(OpCodes.Stloc, ctx.LocI);
                if (ctx.LocJ != null)
                {
                    il2.Emit(OpCodes.Ldc_I8, 0L);
                    il2.Emit(OpCodes.Stloc, ctx.LocJ);
                }

                // --- 4x UNROLLED SIMD ---
                il2.MarkLabel(lblUnroll);
                il2.Emit(OpCodes.Ldloc, ctx.LocI);
                il2.Emit(OpCodes.Ldloc, ctx.LocUnrollEnd);
                il2.Emit(OpCodes.Bgt, lblUnrollEnd);

                for (int u = 0; u < 4; u++)
                    Emit2DVectorGroup(il2, ctx, ctx.LocI, u * vectorCount, masked: false);

                Emit2DStepIndex(il2, ctx, unrollStep);
                il2.Emit(OpCodes.Br, lblUnroll);
                il2.MarkLabel(lblUnrollEnd);

                // --- REMAINDER SIMD (1 vector at a time) ---
                il2.MarkLabel(lblRem);
                il2.Emit(OpCodes.Ldloc, ctx.LocI);
                il2.Emit(OpCodes.Ldloc, ctx.LocVectorEnd);
                il2.Emit(OpCodes.Bgt, lblRemEnd);

                Emit2DVectorGroup(il2, ctx, ctx.LocI, 0, masked: false);

                Emit2DStepIndex(il2, ctx, vectorCount);
                il2.Emit(OpCodes.Br, lblRem);
                il2.MarkLabel(lblRemEnd);

                if (masked)
                {
                    // --- MASKED TAIL: one masked vector for the 1..lanes-1 leftover elements ---
                    il2.Emit(OpCodes.Ldloc, ctx.LocTail!);
                    il2.Emit(OpCodes.Ldc_I8, 0L);
                    il2.Emit(OpCodes.Beq, lblTailEnd);
                    Emit2DVectorGroup(il2, ctx, ctx.LocI, 0, masked: true);
                }
                else
                {
                    // --- SCALAR TAIL (contiguous; broadcast inputs use the row's scalar) ---
                    var lblTail = il2.DefineLabel();
                    var locOutVal = il2.DeclareLocal(GetClrType(outType));

                    il2.MarkLabel(lblTail);
                    il2.Emit(OpCodes.Ldloc, ctx.LocI);
                    EmitLdarg(il2, Arg2DInnerCount);
                    il2.Emit(OpCodes.Bge, lblTailEnd);

                    for (int op = 0; op < nIn; op++)
                    {
                        if (isScalar[op])
                        {
                            il2.Emit(OpCodes.Ldloc, ctx.LocScalarVal[op]!);
                            continue;
                        }
                        // A reversed row's element i sits at ptr - i·e = ptr + j·e.
                        if (ctx.IsReversed?[op] == true)
                            EmitRunElementAddr(il2, ptrLocals[op], ctx.LocJ!, 0, GetTypeSize(operandTypes[op]));
                        else
                            EmitAddrIPlusOffset(il2, ptrLocals[op], ctx.LocI, 0, GetTypeSize(operandTypes[op]));
                        EmitLoadIndirect(il2, operandTypes[op]);
                    }
                    scalarBody(il2);
                    il2.Emit(OpCodes.Stloc, locOutVal);
                    EmitAddrIPlusOffset(il2, ptrLocals[nIn], ctx.LocI, 0, elemSize);
                    il2.Emit(OpCodes.Ldloc, locOutVal);
                    EmitStoreIndirect(il2, outType);

                    Emit2DStepIndex(il2, ctx, 1);
                    il2.Emit(OpCodes.Br, lblTail);
                }
                il2.MarkLabel(lblTailEnd);
            });
            il.Emit(OpCodes.Br, lblBlockEnd);

            // ===== ONE-VECTOR ROWS: innerCount == lanes — a single full vector per row, no inner loop =====
            il.MarkLabel(lblShortFull);
            Emit2DOuterLoop(il, ctx, il2 => Emit2DVectorGroup(il2, ctx, null, 0, masked: false));
            il.Emit(OpCodes.Br, lblBlockEnd);

            // ===== SUB-VECTOR ROWS: innerCount < lanes — a single masked vector per row =====
            // (tail == innerCount here, so the hoisted mask covers exactly the row; an empty row
            // yields an all-false mask and touches nothing.)
            if (masked)
            {
                il.MarkLabel(lblShortMasked);
                Emit2DOuterLoop(il, ctx, il2 => Emit2DVectorGroup(il2, ctx, null, 0, masked: true));
            }

            il.MarkLabel(lblBlockEnd);
        }

        /// <summary>Everything one <see cref="Emit2DSimdBlock"/> instantiation shares between its row shapes.</summary>
        private sealed class Simd2DContext
        {
            public NPTypeCode[] OperandTypes = null!;
            public LocalBuilder[] PtrLocals = null!;
            public LocalBuilder[] OuterStrideLocals = null!;
            public bool[] IsScalar = null!;
            public Action<ILGenerator> VectorBody = null!;
            public Action<ILGenerator> ScalarBody = null!;
            public int ElemSize;
            public long VectorCount;
            public bool Masked;
            public MaskSupport Mask;
            public LocalBuilder LocUnrollEnd = null!, LocVectorEnd = null!, LocI = null!, LocOuter = null!;
            public LocalBuilder? LocTail, LocMask, LocFill, LocOutVec;
            public LocalBuilder?[] LocVScalar = null!;
            public LocalBuilder?[] LocScalarVal = null!;

            /// <summary>Per input whether its row is reversed (inner byte stride −elemSize); null when none is.</summary>
            public bool[]? IsReversed;

            /// <summary>j = −i, the reversed rows' index (declared only when a row is reversed).</summary>
            public LocalBuilder? LocJ;

            /// <summary>The lane-reversal control (<see cref="EmitReverseControl"/>; null for 8-byte lanes or no reversed row).</summary>
            public LocalBuilder? LocControl;

            /// <summary>The masked tail's lane mask for a reversed row: its TOP <c>tail</c> lanes (masked hosts only).</summary>
            public LocalBuilder? LocRevMask;
        }

        /// <summary>
        /// Emit <c>i += step</c>, and <c>j -= step</c> when the block reads a reversed row (j stays −i). With no
        /// reversed row this is exactly the index update the block always emitted.
        /// </summary>
        /// <param name="il">The generator.</param>
        /// <param name="ctx">The block's context.</param>
        /// <param name="step">The element step.</param>
        private static void Emit2DStepIndex(ILGenerator il, Simd2DContext ctx, long step)
        {
            il.Emit(OpCodes.Ldloc, ctx.LocI);
            il.Emit(OpCodes.Ldc_I8, step);
            il.Emit(OpCodes.Add);
            il.Emit(OpCodes.Stloc, ctx.LocI);
            if (ctx.LocJ == null)
                return;
            il.Emit(OpCodes.Ldloc, ctx.LocJ);
            il.Emit(OpCodes.Ldc_I8, step);
            il.Emit(OpCodes.Sub);
            il.Emit(OpCodes.Stloc, ctx.LocJ);
        }

        /// <summary>
        /// The outer (per-row) loop: <c>for (outer = outerCount; outer &gt; 0; outer--)</c> — load
        /// and broadcast each S input's scalar for this row, run <paramref name="rowBody"/>,
        /// advance every operand pointer by its outer byte stride.
        /// </summary>
        private static void Emit2DOuterLoop(ILGenerator il, Simd2DContext ctx, Action<ILGenerator> rowBody)
        {
            int nIn = ctx.OperandTypes.Length - 1;
            var lblOuter = il.DefineLabel();
            var lblOuterEnd = il.DefineLabel();

            // locOuter = outerCount
            EmitLdarg(il, Arg2DOuterCount);
            il.Emit(OpCodes.Stloc, ctx.LocOuter);

            il.MarkLabel(lblOuter);
            il.Emit(OpCodes.Ldloc, ctx.LocOuter);
            il.Emit(OpCodes.Ldc_I8, 0L);
            il.Emit(OpCodes.Ble, lblOuterEnd);

            // Broadcast inputs: load the row's scalar once, keep it for the scalar tail, broadcast it.
            for (int op = 0; op < nIn; op++)
            {
                if (!ctx.IsScalar[op]) continue;
                il.Emit(OpCodes.Ldloc, ctx.PtrLocals[op]);
                EmitLoadIndirect(il, ctx.OperandTypes[op]);
                il.Emit(OpCodes.Dup);
                il.Emit(OpCodes.Stloc, ctx.LocScalarVal[op]!);
                EmitVectorCreate(il, ctx.OperandTypes[op]);
                il.Emit(OpCodes.Stloc, ctx.LocVScalar[op]!);
            }

            rowBody(il);

            // --- advance each operand pointer to the next row ---
            EmitAdvanceRow(il, ctx.PtrLocals, ctx.OuterStrideLocals);

            // locOuter--
            il.Emit(OpCodes.Ldloc, ctx.LocOuter);
            il.Emit(OpCodes.Ldc_I8, 1L);
            il.Emit(OpCodes.Sub);
            il.Emit(OpCodes.Stloc, ctx.LocOuter);
            il.Emit(OpCodes.Br, lblOuter);
            il.MarkLabel(lblOuterEnd);
        }

        /// <summary>
        /// One vector group at element position <c>(locI ?? 0) + offset</c>: load every C input
        /// (a full vector, or a masked one when <paramref name="masked"/>), push every S input's
        /// pre-broadcast vector, run the vector body, store the result (full or masked). With
        /// <paramref name="locI"/> null the row start is the address — the short-row shapes
        /// keep no index at all.
        /// </summary>
        /// <param name="il">The generator.</param>
        /// <param name="ctx">The block's context.</param>
        /// <param name="locI">The element index, or null for the short-row shapes (the group starts the row).</param>
        /// <param name="offset">The group's element offset from the index.</param>
        /// <param name="masked">True: the masked tail group (masked loads and store).</param>
        /// <remarks>
        /// A REVERSED input (<see cref="Simd2DContext.IsReversed"/>) loads the V elements that end at its logical
        /// element <c>i + offset</c> — the lowest one at <c>ptr + (j − offset − (V−1))·e</c> — and reverses the lanes,
        /// so lane k holds element <c>i + offset + k</c> exactly as a contiguous row's load would. Its masked tail
        /// loads with the reversed mask (the top <c>tail</c> lanes), which the reversal moves to the bottom lanes the
        /// output mask stores; the integer fill of the masked-off lanes is OR-ed in after the reversal, so it lands in
        /// the lanes it always did.
        /// </remarks>
        private static void Emit2DVectorGroup(ILGenerator il, Simd2DContext ctx, LocalBuilder? locI, long offset, bool masked)
        {
            int nIn = ctx.OperandTypes.Length - 1;
            NPTypeCode outType = ctx.OperandTypes[nIn];

            for (int op = 0; op < nIn; op++)
            {
                if (ctx.IsScalar[op])
                {
                    il.Emit(OpCodes.Ldloc, ctx.LocVScalar[op]!);
                    continue;
                }
                if (ctx.IsReversed?[op] == true)
                {
                    long lowest = offset + ctx.VectorCount - 1;
                    if (locI != null)
                        EmitRunElementAddr(il, ctx.PtrLocals[op], ctx.LocJ!, -lowest, ctx.ElemSize);
                    else
                        Emit2DRowAddr(il, ctx.PtrLocals[op], null, -lowest, ctx.ElemSize);
                    if (masked)
                    {
                        ctx.Mask.EmitLoad(il, ctx.LocRevMask!);
                    }
                    else
                    {
                        EmitVectorLoad(il, ctx.OperandTypes[op]);
                    }
                    EmitReverseLanes(il, ctx.OperandTypes[op], ctx.LocControl);
                    if (masked && ctx.LocFill != null)
                    {
                        il.Emit(OpCodes.Ldloc, ctx.LocFill);
                        il.EmitCall(OpCodes.Call, ctx.Mask.Or!, null);
                    }
                    continue;
                }
                Emit2DRowAddr(il, ctx.PtrLocals[op], locI, offset, ctx.ElemSize);
                if (masked)
                {
                    ctx.Mask.EmitLoad(il, ctx.LocMask!);
                    if (ctx.LocFill != null)
                    {
                        il.Emit(OpCodes.Ldloc, ctx.LocFill);
                        il.EmitCall(OpCodes.Call, ctx.Mask.Or!, null);
                    }
                }
                else
                {
                    EmitVectorLoad(il, ctx.OperandTypes[op]);
                }
            }

            ctx.VectorBody(il);

            if (masked)
            {
                il.Emit(OpCodes.Stloc, ctx.LocOutVec!);
                Emit2DRowAddr(il, ctx.PtrLocals[nIn], locI, offset, ctx.ElemSize);
                ctx.Mask.EmitStore(il, ctx.LocMask!, ctx.LocOutVec!);
            }
            else
            {
                Emit2DRowAddr(il, ctx.PtrLocals[nIn], locI, offset, ctx.ElemSize);
                EmitVectorStore(il, outType);
            }
        }

        /// <summary>Push <c>basePtr + ((locI ?? 0) + offset) * elemSize</c>.</summary>
        private static void Emit2DRowAddr(ILGenerator il, LocalBuilder basePtr, LocalBuilder? locI, long offset, int elemSize)
        {
            if (locI != null)
            {
                EmitAddrIPlusOffset(il, basePtr, locI, offset, elemSize);
                return;
            }
            il.Emit(OpCodes.Ldloc, basePtr);
            if (offset != 0)
            {
                il.Emit(OpCodes.Ldc_I8, offset * elemSize);
                il.Emit(OpCodes.Conv_I);
                il.Emit(OpCodes.Add);
            }
        }

        /// <summary>
        /// Emit the outer (per-row) loop around a scalar inner loop: the per-row route's
        /// scalar body without its per-row driver and prologue. <paramref name="contig"/>
        /// addresses each operand as <c>ptr + i*elemSize</c> (its own element size, a JIT
        /// constant); otherwise as <c>ptr + i*innerByteStride</c>, which serves a broadcast
        /// (stride-0) input and any other inner stride. Reuses <see cref="EmitScalarElement"/>,
        /// so the loads, the scalar body and the store are exactly the per-chunk kernel's.
        /// </summary>
        private static void Emit2DScalarBlock(
            ILGenerator il,
            NPTypeCode[] operandTypes,
            LocalBuilder[] ptrLocals,
            LocalBuilder[] innerStrideLocals,
            LocalBuilder[] outerStrideLocals,
            bool contig,
            Action<ILGenerator> scalarBody)
        {
            var locI = il.DeclareLocal(typeof(long));
            var locOuter = il.DeclareLocal(typeof(long));

            EmitLdarg(il, Arg2DOuterCount);
            il.Emit(OpCodes.Stloc, locOuter);

            var lblOuter = il.DefineLabel();
            var lblOuterEnd = il.DefineLabel();
            var lblLoop = il.DefineLabel();
            var lblLoopEnd = il.DefineLabel();

            il.MarkLabel(lblOuter);
            il.Emit(OpCodes.Ldloc, locOuter);
            il.Emit(OpCodes.Ldc_I8, 0L);
            il.Emit(OpCodes.Ble, lblOuterEnd);

            il.Emit(OpCodes.Ldc_I8, 0L);
            il.Emit(OpCodes.Stloc, locI);

            il.MarkLabel(lblLoop);
            il.Emit(OpCodes.Ldloc, locI);
            EmitLdarg(il, Arg2DInnerCount);
            il.Emit(OpCodes.Bge, lblLoopEnd);

            EmitScalarElement(il, operandTypes, ptrLocals, contig ? null : innerStrideLocals, locI, contig, scalarBody);

            il.Emit(OpCodes.Ldloc, locI);
            il.Emit(OpCodes.Ldc_I8, 1L);
            il.Emit(OpCodes.Add);
            il.Emit(OpCodes.Stloc, locI);
            il.Emit(OpCodes.Br, lblLoop);
            il.MarkLabel(lblLoopEnd);

            EmitAdvanceRow(il, ptrLocals, outerStrideLocals);

            il.Emit(OpCodes.Ldloc, locOuter);
            il.Emit(OpCodes.Ldc_I8, 1L);
            il.Emit(OpCodes.Sub);
            il.Emit(OpCodes.Stloc, locOuter);
            il.Emit(OpCodes.Br, lblOuter);
            il.MarkLabel(lblOuterEnd);
        }

        #endregion
    }
}
