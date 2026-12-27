using System;
using System.Reflection;
using System.Reflection.Emit;
using System.Runtime.CompilerServices;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Kernels;
using NumSharp.Utilities;

namespace NumSharp.Backends
{
    /// <summary>
    /// Unary operation dispatch using IL-generated kernels.
    /// </summary>
    public partial class DefaultEngine
    {
        // Call-invariant flag array for the unary NDIter route (Wave 2.2).
        private static readonly NDIterPerOpFlags[] s_unaryIterFlags =
        {
            NDIterPerOpFlags.READONLY | NDIterPerOpFlags.OVERLAP_ASSUME_ELEMENTWISE_PER_OP,
            NDIterPerOpFlags.WRITEONLY | NDIterPerOpFlags.OVERLAP_ASSUME_ELEMENTWISE_PER_OP,
        };

        /// <summary>
        ///     Whether NumPy's loop for a unary ufunc reads another dtype than the input's, i.e. casts the input
        ///     (<c>check_for_trivial_loop</c> then refuses the trivial loop for an input of two or more dimensions, and the
        ///     fresh result takes NpyIter's layout, whose extent-1 axes may carry other strides). Probed 2.4.2 over every
        ///     unary ufunc and dtype through the strides of an F-ordered (2, 1, 3) input's result.
        /// </summary>
        /// <param name="op">The op.</param>
        /// <param name="inputType">The input's dtype.</param>
        /// <param name="outputType">The resolved output dtype.</param>
        /// <returns>True when the input is cast to the loop dtype.</returns>
        /// <remarks>
        ///     Most loops read their output dtype (<c>T->T</c>), so a different input dtype is a cast (np.sqrt of int32 runs
        ///     the float64 loop). The exceptions keep a loop per input dtype with another output: the float classification
        ///     predicates and np.logical_not (every numeric dtype -> bool), np.abs of complex128 (<c>D->d</c>),
        ///     np.bitwise_count (every integer -> uint8; bool has no loop and is cast). np.signbit has float loops only, so
        ///     an integer or bool input is cast although NumSharp computes it from the input dtype.
        /// </remarks>
        private static bool UnaryLoopCastsInput(UnaryOp op, NPTypeCode inputType, NPTypeCode outputType)
        {
            switch (op)
            {
                case UnaryOp.SignBit:
                    return inputType != NPTypeCode.Half && inputType != NPTypeCode.Single
                           && inputType != NPTypeCode.Double && inputType != NPTypeCode.Decimal;
                case UnaryOp.IsFinite:
                case UnaryOp.IsNan:
                case UnaryOp.IsInf:
                case UnaryOp.IsPosInf:
                case UnaryOp.IsNegInf:
                case UnaryOp.LogicalNot:
                    return false;
                case UnaryOp.BitwiseCount:
                    return inputType == NPTypeCode.Boolean;
                case UnaryOp.Abs:
                    if (inputType == NPTypeCode.Complex)
                        return false;
                    break;
            }
            return inputType != outputType;
        }

        /// <summary>
        /// Execute a unary operation using IL-generated kernels.
        /// Handles type promotion, strided arrays, and kernel dispatch.
        /// </summary>
        /// <param name="nd">Input array</param>
        /// <param name="op">Operation to perform</param>
        /// <param name="typeCode">Optional output type (null = same as input or float for trig/sqrt)</param>
        /// <param name="@out">Optional provided output (NumPy ufunc out=).</param>
        /// <param name="where">Optional bool write mask (NumPy ufunc where=).</param>
        /// <param name="kOrderResolved">True on the K-order step's own recursive call (the operand is already in NumPy's
        /// output order): the step is not taken twice.</param>
        /// <returns>Result array with specified or promoted type (or <paramref name="@out"/>); a fresh result is laid out in
        /// NumPy's ufunc output order (the operand's K order: a permuted or flipped-F input keeps its memory order).</returns>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private unsafe NDArray ExecuteUnaryOp(NDArray nd, UnaryOp op, NPTypeCode? typeCode = null,
            NDArray @out = null, NDArray where = null, bool kOrderResolved = false)
        {
            // No unary numeric ufunc has a string loop: NumPy refuses before it looks at the size, so an empty or 0-d
            // string array raises too. The dtype= request is not known here (typeCode is the caller's resolved output
            // dtype), so this is the generic text; members that take dtype= run the guard themselves first.
            // Some op names require formatting an enum. Only text inputs need
            // the name here, for NumPy's no-loop diagnostic.
            if (nd.typecode == NPTypeCode.String)
                Strings.NDStringUfuncs.ThrowIfUnary(UfuncName(op), nd, null, @out, where);

            if (nd.size == 0 && @out is null && where is null)
            {
                // For empty arrays, return empty array with correct output dtype
                // typeCode specifies the output type (e.g., Boolean for predicate ops)
                var emptyOutputType = typeCode ?? nd.GetTypeCode;
                return NewArray(emptyOutputType, nd.Shape.Clean(), false);
            }

            var inputType = nd.GetTypeCode;

            // Determine output type:
            // - If explicit type provided, use it directly
            // - For trig/math functions (Sin, Cos, Exp, Log, Sqrt), use ResolveUnaryReturnType (promotes to float)
            // - For arithmetic functions (Negate, Abs), preserve input type
            NPTypeCode outputType;
            if (typeCode.HasValue)
            {
                outputType = typeCode.Value;
            }
            else if (op == UnaryOp.Negate || op == UnaryOp.Abs || op == UnaryOp.LogicalNot || op == UnaryOp.Conjugate)
            {
                // Arithmetic/logical operations preserve type
                // LogicalNot on boolean returns boolean
                // Conjugate preserves dtype (identity on reals, imag-flip on Complex) — NumPy parity
                outputType = inputType;
            }
            else
            {
                // Math functions promote to computing type (typically float/double)
                outputType = ResolveUnaryReturnType(nd, (NPTypeCode?)null);
            }

            // ufunc out=/where= path (Wave 2.1): the output dtype above is the
            // final loop dtype; out only constrains the write-back cast.
            // NumPy disables the trivial loop for masked/provided-out execution
            // (ufunc_object.c:2213) — same here, straight to the iterator.
            if (@out is not null || where is not null)
            {
                var delivered = ExecuteUnaryUfuncInto(nd, op, inputType, outputType, @out, where);
                return @out is null ? delivered.PyArray_Return() : delivered;
            }

            // Handle scalar case
            if (nd.Shape.IsScalar)
            {
                // NumPy's ufunc returns a 0-d result without out= as a SCALAR (PyArray_Return: np.sqrt(np.array(4.0)) is
                // np.float64(2.0)).
                return ExecuteScalarUnary(nd, op, outputType).PyArray_Return();
            }

            // NumPy's ufunc output layout (parity QA-36): the result follows the operand's K order. A C-contiguous operand,
            // and an F-contiguous one NumPy's trivial loop lays out (read in its own dtype, aligned), already get it (the
            // trivial bypass writes in the input's layout); any other layout NumPy keeps (a permuted view, a flipped F
            // array, an F array cast to the loop dtype, whose extent-1 strides come from NpyIter) is computed over the
            // operand transposed into that order and relabelled.
            if (!kOrderResolved && !IsKOrderCVoter(nd.Shape)
                && !(nd.Shape.IsFContiguous && TrivialLoopLaysOut(nd, UnaryLoopCastsInput(op, inputType, outputType), out _))
                && TryKOrderPlan(nd.Shape.dimensions, new[] { nd.Shape }, out var kLayout, out var kPerm))
            {
                NDArray t = IntoKOrder(nd, nd.ndim, kPerm);
                try
                {
                    return NDArray.AdoptLayout(ExecuteUnaryOp(t, op, typeCode, null, null, kOrderResolved: true), kLayout);
                }
                finally
                {
                    t?.Dispose();
                }
            }

            // -------- O(1) trivial-loop bypass -----------------------------
            // Same rationale as the binary/comparison routes (NumPy
            // check_for_trivial_loop): a single contiguous operand (C or F, not
            // broadcast) routes straight to the existing DirectIL whole-array unary
            // kernel, skipping NDIter construction. The result takes the input's
            // layout so the linear read/write align; in/out dtypes may differ
            // (predicate ops -> bool, Abs(complex) -> double). Returns null for
            // strided/broadcast/unsupported -> NDIter route below.
            {
                var trivial = TryTrivialContiguousUnaryOp(nd, op, inputType, outputType);
                if (trivial is not null) return trivial;
            }

            // -------- Reversed 1-D input: one load and a lane reversal -----
            // A 1-D input at element stride -1 (a[::-1], np.flip) of a same-width op
            // with a vector body loads each vector with one contiguous load and a
            // lane reversal (InnerLoop.Reversed.cs) — any SIMD dtype, where the
            // strided kernel below assembles float vectors from scalar loads and the
            // integers go through the buffered tile gather.
            {
                var reversed = TryReversedSimdUnaryOp(nd, op, inputType, outputType);
                if (reversed is not null) return reversed;
            }

            // -------- Fused strided-SIMD path for 1-D strided inputs -------
            // The fastest route for a non-contiguous 1-D *same-dtype* float/double
            // input: a single custom-IL kernel gathers each SIMD vector directly
            // from the strided source (lane-count scalar loads -> Vector.Create),
            // applies the op, and stores contiguously — one pass, no scratch tile,
            // no per-chunk delegate dispatch (cf. the gather-to-scratch buffered
            // path below). Same-width SIMD only; promoting (sqrt(int32)->double)
            // and integer cases fall through to the buffered/NDIter routes.
            // Measured ~4x the buffered path and beats NumPy on strided sqrt.
            {
                var fused = TryStridedSimdUnaryOp(nd, op, inputType, outputType);
                if (fused is not null) return fused;
            }

            // -------- Fused strided predicate path (float→bool) ------------
            // IsNan/IsInf/IsFinite over a 1-D strided Single/Double view take
            // their own fused kernel (NumPy's NCONTIG predicate loops): the
            // same strided vector-assembly as above, with the predicate mask +
            // packed bool store. Cross-dtype, so the same-width gate above can
            // never serve them, and the scalar gather tile of the buffered
            // route paid more than the whole NumPy loop.
            {
                var pred = TryStridedPredicateOp(nd, op, inputType, outputType);
                if (pred is not null) return pred;
            }

            // -------- Buffered-SIMD path for 1-D strided inputs ------------
            // A non-contiguous (stepped/reversed/strided) 1-D input can't feed
            // the SIMD inner loop directly — the elementwise NDIter route falls
            // to a scalar per-element walk. NumPy's answer is buffering: copy a
            // cache-sized chunk of the strided source into a contiguous tile,
            // run the SIMD kernel on the tile, repeat. We do exactly that here,
            // reusing the proven contiguous unary kernel, for ops whose contig
            // kernel is actually SIMD-accelerated (CanUseUnarySimd) — otherwise
            // the extra gather would just add cost over the scalar path. This
            // remains the route for the promoting (in != out) SIMD cases the
            // fused kernel above intentionally skips.
            {
                var buffered = TryBufferedStridedUnaryOp(nd, op, inputType, outputType);
                if (buffered is not null) return buffered;
            }

            // -------- NDIter Tier 3B fast path (all unary ops) ------------
            // Funnels through the NDIter inner-loop kernel factory for the
            // same architectural reasons as the binary route: unified driver,
            // coalesce + SIMD dispatch baked in, F-aware order handling.
            // Returns null only when EmitUnaryScalarOperation /
            // EmitUnaryVectorOperation can't lower (op+dtype combos those
            // emitters don't cover) — in which case we drop to the existing
            // direct UnaryKernel path below.
            {
                var routed = TryExecuteUnaryOpViaNDIter(nd, op, inputType, outputType);
                if (routed is not null) return routed;
            }

            // Determine if array is contiguous
            bool isContiguous = nd.Shape.IsContiguous;

            // Allocate result (always contiguous)
            var result = NewArray(outputType, nd.Shape.Clean(), false);

            // Get kernel key
            var key = new UnaryKernelKey(inputType, outputType, op, isContiguous);

            // Get or generate kernel
            var kernel = DirectILKernelGenerator.GetUnaryKernel(key);

            if (kernel != null)
            {
                // Execute IL kernel
                ExecuteUnaryKernel(kernel, nd, result);
            }
            else
            {
                // Fallback - should not happen for implemented operations
                throw new NotSupportedException(
                    $"IL kernel not available for {op}({inputType}) -> {outputType}. " +
                    "Please report this as a bug.");
            }

            // NumPy-aligned layout preservation: unary ops preserve F-contig.
            // The kernel writes in linear C-order; relay out when the input is strictly F-contig.
            if (ShouldProduceFContigOutput(nd, result.Shape))
                return result.copy('F');

            return result;
        }

        /// <summary>
        ///     Unary arm of the trivial-loop bypass (see the binary
        ///     <c>TryTrivialContiguousBinaryOp</c>). When the single operand is
        ///     contiguous (C or F, not broadcast), routes straight to the existing
        ///     DirectIL whole-array unary kernel (the contiguous <see cref="UnaryKernelKey"/>
        ///     variant walks input/output linearly), skipping NDIter construction.
        ///
        ///     For an F-contig input we force the contiguous kernel AND allocate an
        ///     F result: both buffers are then walked in the same physical-linear =
        ///     F-logical order, so element k of input maps to element k of output.
        ///     This matches — and pre-empts — the post-kernel
        ///     <see cref="ShouldProduceFContigOutput(NDArray, Shape)"/> copy('F').
        ///     In/out dtypes may differ (predicate ops -> bool, Abs(complex) ->
        ///     double); the kernel emits the conversion. Returns null (→ NDIter)
        ///     for strided/broadcast inputs or unsupported emit.
        /// </summary>
        private unsafe NDArray? TryTrivialContiguousUnaryOp(
            NDArray nd, UnaryOp op, NPTypeCode inputType, NPTypeCode outputType)
        {
            var s = nd.Shape;
            if (s.IsBroadcasted)
                return null;

            bool isC = s.IsContiguous;
            bool isF = !isC && s.IsFContiguous;
            if (!isC && !isF)
                return null;   // strided/transposed → NDIter

            // Contiguous kernel variant (4th arg = isContiguous): linear input[i] -> output[i].
            // Float-classification predicates (IsNan/IsInf/IsFinite over Single/Double →
            // bool) take their dedicated SIMD kernel — the generic unary SIMD gate is
            // same-dtype-only, so without this they fall to the scalar per-element body
            // (NumPy vectorizes exactly these in loops_unary_fp_le). Every other
            // (op, dtype) resolves through the general kernel as before.
            var key = new UnaryKernelKey(inputType, outputType, op, true);
            // Wide integer tables contain exact results of the promoted double
            // operation. Most calls can finish before compiling any IL.
            if (WideTableFor(op, inputType, outputType, s.size) is { } wide)
            {
                var dense = NewArray(outputType, CanonicalResultShape(s, isF), false);
                wide.ApplyWide(key, (byte*)nd.Address + s.offset * nd.dtypesize, (double*)dense.Address, s.size);
                GC.KeepAlive(nd);
                return dense;
            }
            UnaryKernel kernel;
            try
            {
                kernel = DenseUnaryKernel(key, s.size, s.size);
            }
            catch (NotSupportedException)
            {
                return null;
            }
            if (kernel == null)
                return null;

            // Reuse the input's canonical shape (offset 0, owns its buffer, right order)
            // rather than cloning dims + recomputing strides/flags. isF implies a strictly
            // column-major input (ndim > 1).
            Shape resultShape = IsClassification(op) ? ClassificationOutputShape(nd) : CanonicalResultShape(s, isF);
            var result = NewArray(outputType, resultShape, false);
            if (result.size == 0)
                return result;

            RunDenseUnary(key, kernel, (byte*)nd.Address + s.offset * nd.dtypesize, (byte*)result.Address, result.size, result.size);
            GC.KeepAlive(nd);
            return result;
        }

        /// <summary>
        ///     Reversed-run execution for a 1-D input at element stride −1 (<c>a[::-1]</c>, <c>np.flip(a)</c>) of a
        ///     same-width op with a vector body: <see cref="DirectILKernelGenerator.GetReversedUnaryKernel"/> loads each
        ///     vector with one contiguous load and a lane reversal and stores the result contiguously — for every SIMD
        ///     dtype the host can reverse lanes for, where the float route assembled each vector from lane-count scalar
        ///     loads (<see cref="TryStridedSimdUnaryOp"/>) and the integer route gathered tiles (<see cref="TryBufferedStridedUnaryOp"/>).
        /// </summary>
        /// <param name="nd">The input.</param>
        /// <param name="op">The unary op.</param>
        /// <param name="inputType">The input dtype.</param>
        /// <param name="outputType">The output dtype (must equal <paramref name="inputType"/>).</param>
        /// <returns>
        ///     A fresh contiguous 1-D result — the layout the strided routes return — or null (→ the strided / buffered /
        ///     iterator routes, unchanged) for any other input, a promoting op, an op without a vector body, or a host
        ///     without the 256-bit AVX2 lane reversal.
        /// </returns>
        /// <remarks>
        ///     The kernel's last <c>n mod V</c> elements take the op's scalar body, as in the routes it replaces, so every
        ///     result byte is unchanged.
        /// </remarks>
        private unsafe NDArray? TryReversedSimdUnaryOp(
            NDArray nd, UnaryOp op, NPTypeCode inputType, NPTypeCode outputType)
        {
            var s = nd.Shape;
            if (s.NDim != 1 || s.IsBroadcasted || s.strides[0] != -1)
                return null;
            if (inputType != outputType || !DirectILKernelGenerator.CanReverseLanes(inputType))
                return null;

            var key = new UnaryKernelKey(inputType, outputType, op, IsContiguous: true);
            if (!DirectILKernelGenerator.CanUseUnarySimd(key))
                return null;

            StridedUnaryKernel kernel;
            try { kernel = DirectILKernelGenerator.GetReversedUnaryKernel(key); }
            catch (NotSupportedException) { return null; }

            long n = s.size;
            var result = NewArray(outputType, new Shape(n), false);
            if (n == 0)
                return result;

            // Logical element 0 — the view's highest address; the kernel walks down from it.
            int elem = inputType.SizeOf();
            byte* inBase = (byte*)nd.Address + s.offset * (long)elem;
            kernel((void*)inBase, -elem, (void*)result.Address, n);
            return result;
        }

        /// <summary>
        ///     Fused strided-SIMD execution for a 1-D non-contiguous (strided / reversed /
        ///     offset) unary input — the fastest unary-over-strided route. A single
        ///     custom-IL <see cref="StridedUnaryKernel"/> assembles each SIMD vector
        ///     directly from <c>lanes</c> strided scalar loads (Vector.Create), applies the
        ///     op, and stores contiguously — no scratch tile and no per-chunk delegate
        ///     dispatch (contrast <see cref="TryBufferedStridedUnaryOp"/>, which gathers into
        ///     a stack tile then calls the contiguous kernel per chunk).
        ///
        ///     Gated to <b>same-width</b> SIMD (input == output dtype) on Single / Double:
        ///     the kernel builds <c>Vector{W}&lt;T&gt;</c> in place, so the op must have a
        ///     vector body and there is no lane-width conversion. The float/double restriction
        ///     captures the measured win (expensive vector ops like Sqrt) and keeps the
        ///     per-lane <c>Vector.Create</c> cheap (4–8 lanes). Returns null (→ buffered /
        ///     NDIter routes) for non-1-D, contiguous, broadcast, promoting (in != out),
        ///     integer, or non-SIMD-capable inputs — including the promoting cases (e.g.
        ///     <c>sqrt(int32) → double</c>) that <see cref="TryBufferedStridedUnaryOp"/> still
        ///     handles. The result is a fresh contiguous 1-D array — the same shape/layout
        ///     NumPy returns for a unary over a strided 1-D view.
        /// </summary>
        private unsafe NDArray? TryStridedSimdUnaryOp(
            NDArray nd, UnaryOp op, NPTypeCode inputType, NPTypeCode outputType)
        {
            var s = nd.Shape;
            // Only genuinely strided 1-D. (Contiguous — including a stride-1 offset slice —
            // reports IsContiguous and is handled by the trivial bypass.)
            if (s.NDim != 1 || s.IsContiguous || s.IsBroadcasted)
                return null;

            // Same-width SIMD only: the fused kernel assembles Vector<T> in place, so the
            // input and output dtype must match. Restrict to float/double — the proven win
            // and where Vector.Create over a few lanes is cheap. Promoting/integer cases
            // fall through to the buffered path / NDIter.
            if (inputType != outputType)
                return null;
            if (inputType != NPTypeCode.Single && inputType != NPTypeCode.Double)
                return null;

            // Reuse the contiguous SIMD key so the (op, in, out) triple is shared; the op
            // must have a Vector body (CanUseUnarySimd) or the fused gather has no kernel.
            var key = new UnaryKernelKey(inputType, outputType, op, IsContiguous: true);
            if (!DirectILKernelGenerator.CanUseUnarySimd(key))
                return null;

            StridedUnaryKernel kernel;
            try { kernel = DirectILKernelGenerator.GetStridedUnaryKernel(key); }
            catch (NotSupportedException) { return null; }
            if (kernel == null)
                return null;

            long n = s.size;
            var result = NewArray(outputType, new Shape(n), false);
            if (n == 0)
                return result;

            // In-memory element size via NPTypeCode.SizeOf() — NOT dtypesize (Marshal-based).
            // strides[0] is an element stride; the kernel works in BYTE strides.
            int inElem = inputType.SizeOf();
            long inByteStride = s.strides[0] * (long)inElem;
            byte* inBase = (byte*)nd.Address + s.offset * (long)inElem;

            kernel((void*)inBase, inByteStride, (void*)result.Address, n);
            return result;
        }

        /// <summary>
        ///     Fused strided execution for the float-classification predicates
        ///     (IsNan/IsInf/IsFinite) over a 1-D non-contiguous Single/Double input —
        ///     the predicate twin of <see cref="TryStridedSimdUnaryOp"/> (same 1-D
        ///     strided gate, output dtype Boolean). One
        ///     <see cref="StridedUnaryKernel"/> assembles each vector from strided
        ///     scalar loads, applies the predicate mask and stores packed bools; the
        ///     result is a fresh contiguous 1-D bool array. Returns null (→ buffered /
        ///     NDIter routes) outside the kernel's scope.
        /// </summary>
        private unsafe NDArray? TryStridedPredicateOp(
            NDArray nd, UnaryOp op, NPTypeCode inputType, NPTypeCode outputType)
        {
            var s = nd.Shape;
            if (s.NDim != 1 || s.IsContiguous || s.IsBroadcasted)
                return null;
            if (outputType != NPTypeCode.Boolean)
                return null;

            var kernel = DirectILKernelGenerator.GetPredicateStridedKernel(op, inputType);
            if (kernel == null)
                return null;

            long n = s.size;
            var result = NewArray(outputType, new Shape(n), false);
            if (n == 0)
                return result;

            // In-memory element size via NPTypeCode.SizeOf() — NOT dtypesize (Marshal-based).
            // strides[0] is an element stride; the kernel works in BYTE strides.
            int inElem = inputType.SizeOf();
            long inByteStride = s.strides[0] * (long)inElem;
            byte* inBase = (byte*)nd.Address + s.offset * (long)inElem;

            kernel((void*)inBase, inByteStride, (void*)result.Address, n);
            return result;
        }

        /// <summary>
        ///     Buffered-SIMD execution for a 1-D non-contiguous (strided / reversed)
        ///     unary input. Gathers the strided source into a contiguous stack tile
        ///     and runs the SIMD contiguous unary kernel on the tile, chunk by chunk —
        ///     NumPy's buffering strategy. Returns null (→ NDIter scalar route) when
        ///     the input isn't 1-D strided, is broadcast, or the op's contiguous kernel
        ///     isn't SIMD-accelerated (in which case the gather would be pure overhead
        ///     over the scalar walk). The result is a fresh contiguous 1-D array — the
        ///     same shape/layout NumPy returns for a unary over a strided 1-D view.
        ///
        ///     Now reached only for the promoting (in != out) SIMD-capable cases — e.g.
        ///     <c>sqrt(int32) → double</c>, <c>Abs(complex) → double</c> — since the
        ///     same-width float/double cases are taken by the faster fused
        ///     <see cref="TryStridedSimdUnaryOp"/> above.
        /// </summary>
        private unsafe NDArray? TryBufferedStridedUnaryOp(
            NDArray nd, UnaryOp op, NPTypeCode inputType, NPTypeCode outputType)
        {
            var s = nd.Shape;
            // Only genuinely strided 1-D. (Contiguous — including an offset slice with
            // stride 1 — reports IsContiguous and is handled by the trivial bypass.)
            if (s.NDim != 1 || s.IsContiguous || s.IsBroadcasted)
                return null;

            // Gate to ops whose contiguous kernel vectorizes: the point is to convert a
            // scalar strided walk into a SIMD contiguous one. For scalar-only ops
            // (exp/sin/... — no Vector intrinsic) the gather would only add cost.
            // The float→bool predicates have their own SIMD kernel (the generic gate is
            // same-dtype-only and would reject them) — same tile-gather flow, the
            // contiguous predicate kernel runs over each gathered tile.
            var key = new UnaryKernelKey(inputType, outputType, op, IsContiguous: true);
            UnaryKernel kernel = outputType == NPTypeCode.Boolean
                ? DirectILKernelGenerator.GetPredicateContiguousKernel(op, inputType)
                : null;
            if (kernel == null)
            {
                if (!DirectILKernelGenerator.CanUseUnarySimd(key))
                    return null;

                try { kernel = DirectILKernelGenerator.GetUnaryKernel(key); }
                catch (NotSupportedException) { return null; }
                if (kernel == null)
                    return null;
            }

            long n = s.size;
            var result = NewArray(outputType, new Shape(n), false);
            if (n == 0)
                return result;

            // In-memory element sizes via NPTypeCode.SizeOf() — NOT dtypesize, which is
            // Marshal-based and reports 4 for bool. strides[0] is an element stride.
            int inElem = inputType.SizeOf();
            int outElem = outputType.SizeOf();
            long inByteStride = s.strides[0] * inElem;
            byte* inBase = (byte*)nd.Address + s.offset * (long)inElem;
            byte* outBase = (byte*)result.Address;

            // Cache-resident tile reused across chunks (16B covers Complex/Decimal).
            const int TILE = 2048;
            byte* scratch = stackalloc byte[TILE * 16];
            long* dShape = stackalloc long[1];
            long* dStrides = stackalloc long[1];
            dStrides[0] = 1;

            for (long pos = 0; pos < n; pos += TILE)
            {
                int chunk = (int)Math.Min((long)TILE, n - pos);
                GatherStrided(inBase + pos * inByteStride, inByteStride, scratch, chunk, inElem);
                dShape[0] = chunk;
                // Contiguous kernel: ignores strides/shape, walks `chunk` linearly with SIMD.
                kernel((void*)scratch, (void*)(outBase + pos * outElem), dStrides, dShape, 1, chunk);
            }

            return result;
        }

        /// <summary>
        ///     Copy <paramref name="count"/> elements of <paramref name="elemSize"/> bytes
        ///     from a strided source (byte stride <paramref name="byteStride"/>, may be
        ///     negative for reversed views) into a contiguous destination. Typed per common
        ///     element width so the JIT emits a tight incremental load/store loop.
        /// </summary>
        private static unsafe void GatherStrided(byte* src, long byteStride, byte* dst, int count, int elemSize)
        {
            switch (elemSize)
            {
                case 1:
                    for (int k = 0; k < count; k++) { dst[k] = *src; src += byteStride; }
                    break;
                case 2:
                    { var d = (short*)dst; for (int k = 0; k < count; k++) { d[k] = *(short*)src; src += byteStride; } }
                    break;
                case 4:
                    { var d = (int*)dst; for (int k = 0; k < count; k++) { d[k] = *(int*)src; src += byteStride; } }
                    break;
                case 8:
                    { var d = (long*)dst; for (int k = 0; k < count; k++) { d[k] = *(long*)src; src += byteStride; } }
                    break;
                case 16:
                    { var d = (decimal*)dst; for (int k = 0; k < count; k++) { d[k] = *(decimal*)src; src += byteStride; } }
                    break;
                default:
                    for (int k = 0; k < count; k++) { Buffer.MemoryCopy(src, dst + (long)k * elemSize, elemSize, elemSize); src += byteStride; }
                    break;
            }
        }

        // The three public predicates have validated their loop dtype and any text operands.
        // A plain call returns NDArray<bool>. A supplied out is returned in its own dtype.
        private NDArray ExecuteClassification(NDArray nd, UnaryOp op, NDArray @out, NDArray where)
        {
            if (@out is not null || where is not null)
                return ExecuteUnaryOp(nd, op, NPTypeCode.Boolean, @out, where);

            bool constant = HasOnlyFiniteValues(nd.GetTypeCode);
            UnaryKernel kernel = null;
            if (!constant && DirectILKernelGenerator.Enabled)
            {
                if (nd.Shape.IsContiguous || nd.Shape.IsFContiguous)
                    kernel = DirectILKernelGenerator.GetDenseClassificationKernel(op, nd.GetTypeCode);
                if (kernel is null)
                {
                    using var result = ExecuteUnaryOp(nd, op, NPTypeCode.Boolean);
                    return result.AsGeneric<bool>();
                }
            }

            // Allocate the typed result in NumPy's order. Dense inputs and their fresh
            // masks have the same traversal order, including for F-contiguous inputs.
            var mask = NewArray<bool>(ClassificationOutputShape(nd), false);
            if (constant)
                mask.Storage.InternalArray.Fill(op == UnaryOp.IsFinite);
            else if (kernel is not null)
                RunDenseClassification(kernel, nd, mask);
            else
                // Use the iterator's input-typed loop when debugging without direct IL.
                return ExecuteUnaryUfuncInto(nd, op, nd.GetTypeCode, NPTypeCode.Boolean, mask, null).PyArray_Return();
            return mask.PyArray_Return();
        }

        // Like NumPy's integer and Boolean loops, System.Decimal has no NaN or infinity.
        private static bool HasOnlyFiniteValues(NPTypeCode type)
            => type == NPTypeCode.Decimal || IsNumPyIntegerKind(type);

        private static unsafe void RunDenseClassification(UnaryKernel kernel, NDArray input, NDArray mask)
        {
            byte* src = (byte*)input.Address + input.Shape.offset * input.Storage.ItemBytes;
            byte* dst = (byte*)mask.Address + mask.Shape.offset;
            kernel(src, dst, null, null, 0, mask.size);
            GC.KeepAlive(input);
            GC.KeepAlive(mask);
        }

        private static bool IsClassification(UnaryOp op)
            => op is UnaryOp.IsNan or UnaryOp.IsInf or UnaryOp.IsFinite;

        // Classification reads the input dtype directly. A contiguous view can still
        // have non-standard strides on length-one axes, which a fresh mask must drop.
        private static Shape ClassificationOutputShape(NDArray nd)
        {
            var s = nd.Shape;
            return Shape.UfuncOutputShape(s.dimensions, new ReadOnlySpan<Shape>(in s),
                trivialLoopEligible: s.NDim < 2 || UfuncLoopOperand.IsAligned(nd));
        }

        /// <summary>
        ///     Mirror of <c>DirectILKernelGenerator.IsPredicateOp</c> (private to
        ///     that partial) — the routing layer needs the same answer.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        private static bool IsUnaryPredicateOp(UnaryOp op)
            => IsClassification(op)
               || op == UnaryOp.IsPosInf || op == UnaryOp.IsNegInf || op == UnaryOp.SignBit;

        /// <summary>
        ///     Ops the NDIter routes must run ON THE INPUT dtype without a preceding input→output convert
        ///     (mirror of <c>DirectILKernelGenerator.EmitsResultFromInputType</c>): the float classification
        ///     predicates AND <see cref="UnaryOp.BitwiseCount"/> (uint8 out). Used to exclude them from the
        ///     buffered-promoting cast route and to select the input-typed scalar body.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        private static bool UnaryOpReadsInputType(UnaryOp op)
            => IsUnaryPredicateOp(op) || op == UnaryOp.BitwiseCount;

        /// <summary>
        ///     <see cref="NumSharp.Utilities.NDComplexMath.Abs"/> — resolved once and
        ///     cached. Routes the Complex-magnitude special case in
        ///     <see cref="TryExecuteUnaryOpViaNDIter"/> without depending on
        ///     <c>DirectILKernelGenerator.CachedMethods</c>, which is private to
        ///     the kernel partial. The helper (not <see cref="System.Numerics.Complex.Abs"/>)
        ///     gives NumPy's <c>npy_cabs</c> infinity semantics on net8.0 — see its docs.
        /// </summary>
        private static readonly MethodInfo s_complexAbs =
            typeof(NumSharp.Utilities.NDComplexMath).GetMethod(
                "Abs", BindingFlags.Public | BindingFlags.Static,
                new[] { typeof(System.Numerics.Complex) })
            ?? throw new MissingMethodException(typeof(NumSharp.Utilities.NDComplexMath).FullName, "Abs");

        /// <summary>
        ///     Try to execute a unary op via NDIter Tier 3B. Returns the
        ///     result on success or null if the route is unsupported (size
        ///     overflow vs int.MaxValue, NotSupportedException from emit).
        ///
        ///     Layout: F-allocates output when input is strict-F (matches
        ///     the post-kernel <c>result.copy('F')</c> the direct path
        ///     applies via <see cref="ShouldProduceFContigOutput(NDArray, Shape)"/>);
        ///     picks NPY_FORTRANORDER in that case, NPY_CORDER otherwise.
        ///
        ///     Same-dtype path: scalar body =
        ///     <see cref="DirectILKernelGenerator.EmitUnaryScalarOperation"/>;
        ///     vector body when SIMD is viable.
        ///
        ///     Mixed-dtype path (Abs(complex)→double, IsNan(float)→bool,
        ///     Cast(int)→float, etc.): scalar body emits
        ///     EmitUnaryScalarOperation on the INPUT type (which produces
        ///     the output type for predicate ops like IsNan) or
        ///     EmitUnaryScalarOperation + EmitConvertTo (for math ops that
        ///     compute in input type then convert). Vector body is null
        ///     because cross-type unary SIMD isn't templated in Tier 3B.
        /// </summary>
        private unsafe NDArray? TryExecuteUnaryOpViaNDIter(NDArray nd, UnaryOp op, NPTypeCode inputType, NPTypeCode outputType)
        {
            var cleanShape = nd.Shape.Clean();
            if (cleanShape.size < 0) return null;
            for (int i = 0; i < cleanShape.NDim; i++)
                if (cleanShape.dimensions[i] > int.MaxValue) return null;

            // Mirror the direct path's F-preservation: input strict-F →
            // allocate F-contig output AND iterate in F-order. Otherwise
            // C-contig output + C-order; the post-kernel copy step at the
            // end of this function handles the looser-F case.
            bool inputStrictF = nd.Shape.IsFContiguous && !nd.Shape.IsContiguous
                                 && cleanShape.NDim > 1 && cleanShape.size > 1
                                 && !nd.Shape.IsScalar;
            Shape resultShape = inputStrictF
                ? new Shape(cleanShape.dimensions, 'F', copy: false)
                : cleanShape;
            var result = NewArray(outputType, resultShape, false);

            var order = inputStrictF
                ? NPY_ORDER.NPY_FORTRANORDER
                : NPY_ORDER.NPY_CORDER;

            // The iteration order has already been resolved. Keep the ufunc's
            // fresh result layout, even when a broadcast copy would choose
            // a different order for the zero-stride axes.
            if (op is UnaryOp.Round or UnaryOp.Negate or UnaryOp.Conjugate &&
                nd.ndim is 1 or 2 && nd.size >= 512 && resultShape.IsContiguous &&
                DirectILKernelGenerator.Enabled && TrySimpleUnaryRows(nd, result, op))
            {
                GC.KeepAlive(nd);
                GC.KeepAlive(result);
                return result;
            }

            if (nd.size >= 4096 && nd.ndim is 1 or 2 && !nd.Shape.IsBroadcasted && !inputStrictF &&
                resultShape.IsContiguous && DirectILKernelGenerator.Enabled &&
                (inputType != outputType || inputType == NPTypeCode.Half ||
                 (op == UnaryOp.Tan && inputType == NPTypeCode.Complex)) &&
                DenseUnaryLookup.TryApplyStrided(op, nd, result))
            {
                GC.KeepAlive(nd);
                return result;
            }

            // The result already has the iterator's output layout. A one- or
            // two-dimensional view with unit output stride can use dense math
            // on each run after gathering any non-unit input stride.
            if ((op is UnaryOp.ASin or UnaryOp.Sinh or UnaryOp.Cosh or UnaryOp.Tanh or UnaryOp.Cbrt ||
                 (inputType == NPTypeCode.Single && SingleAngles.Supports(op)) ||
                 (inputType == NPTypeCode.Double && SupportsWideAngles(op)) ||
                 Logarithms.IsLog(op) || Exponentials.IsExp(op)) &&
                inputType == outputType && inputType is NPTypeCode.Double or NPTypeCode.Single &&
                DirectILKernelGenerator.Enabled && !nd.Shape.IsBroadcasted && !inputStrictF &&
                ((System.Runtime.Intrinsics.X86.Avx2.IsSupported && System.Runtime.Intrinsics.X86.Fma.IsSupported) ||
                 op is UnaryOp.Cbrt or UnaryOp.Log10 or UnaryOp.Expm1 or UnaryOp.ATan or UnaryOp.Tan ||
                 (inputType == NPTypeCode.Double &&
                  op is UnaryOp.Exp or UnaryOp.Exp2 or UnaryOp.Log or UnaryOp.Log2 or UnaryOp.Log1p
                      or UnaryOp.Sinh or UnaryOp.Cosh or UnaryOp.Asinh
                      or UnaryOp.Acosh or UnaryOp.Atanh or UnaryOp.ASin or UnaryOp.ACos or UnaryOp.Sin or UnaryOp.Cos)) &&
                resultShape.IsContiguous && nd.ndim is 1 or 2 && nd.size >= 512 && nd.Shape.dimensions[^1] >= 64)
            {
                bool enabled = (inputType == NPTypeCode.Single && SingleAngles.Supports(op)) ||
                    (inputType == NPTypeCode.Double && (SupportsWideAngles(op) || op == UnaryOp.ASin && DoubleAsin.Supported)) ||
                    DenseUnaryLookup.CanVectorizeHyperbolic(op, inputType) ||
                      Logarithms.Supported(op, inputType) || Exponentials.Supported(op, inputType) ||
                      (op == UnaryOp.Cbrt && CubeRoots.Supported(inputType));
                if (enabled && (inputType == NPTypeCode.Double
                        ? TryStridedRealMath<double>(nd, result, op)
                        : TryStridedRealMath<float>(nd, result, op)))
                    return result;
            }

            // SIMD viability: same-dtype only (existing rule from the
            // direct path's CanUseUnarySimd) + op-supported check.
            var key = new UnaryKernelKey(inputType, outputType, op, IsContiguous: true);
            bool simdViable = DirectILKernelGenerator.CanUseUnarySimd(key);

            // Promoting-unary buffered-cast route (NumPy ufunc parity): for
            // sqrt(i32)->f64-style ops, cast the input to the OUTPUT dtype in
            // buffer windows via the SIMD IL cast kernels and run the
            // same-dtype vector body over the buffer — NumPy's d->d loop with
            // a buffering iterator, replacing the per-element convert scalar
            // body. Predicate ops (IsNan/IsInf/...) operate on the INPUT type
            // and Complex Abs has its own scalar special case — both excluded.
            // A promoted real conjugate has no arithmetic to amortize packing a strided input.
            bool bufferedPromoting = inputType != outputType && op != UnaryOp.Conjugate
                && !UnaryOpReadsInputType(op)
                && !(op == UnaryOp.Abs && inputType == NPTypeCode.Complex)
                && DirectILKernelGenerator.CanUseUnarySimd(
                       new UnaryKernelKey(outputType, outputType, op, IsContiguous: true))
                && DirectILKernelGenerator.TryGetCastKernel(inputType, outputType) != null;

            // Scalar body — mirrors the direct path's per-element sequence
            // in DirectILKernelGenerator.Unary's emit loops:
            //   • Predicate ops (IsNan / IsInf / IsFinite) operate on the
            //     INPUT type and the emitter itself produces bool — no
            //     convert before or after.
            //   • Complex Abs is a magnitude reduction: call ComplexAbs
            //     intrinsic, then convert from double to outputType if it
            //     differs (matches the direct path's special-case block).
            //   • Everything else: convert input → output type, then run
            //     the op on output type. This is required for promoting
            //     ops like Sqrt(int32) → double where EmitMathCall expects
            //     the value to already be in the floating-point domain.
            NPTypeCode capIn = inputType, capOut = outputType;
            UnaryOp capOp = op;
            Action<ILGenerator> scalarBody;
            Action<ILGenerator>? vectorBody;
            InnerLoopKernelKey cacheKey;   // packed key (no per-call string): npy_unop_{op}_{in}_{out}
            if (bufferedPromoting)
            {
                // Kernel only ever sees the output dtype — the iterator's
                // buffered fill already performed the input cast.
                scalarBody = il => DirectILKernelGenerator.EmitUnaryScalarOperation(il, capOp, capOut);
                vectorBody = il => DirectILKernelGenerator.EmitUnaryVectorOperation(il, capOp, capOut);
                cacheKey = InnerLoopKernelKey.Unary(op, outputType, outputType);
            }
            else
            {
                scalarBody = il =>
                {
                    if (UnaryOpReadsInputType(capOp))
                    {
                        DirectILKernelGenerator.EmitUnaryScalarOperation(il, capOp, capIn);
                    }
                    else if (capOp == UnaryOp.Abs && capIn == NPTypeCode.Complex)
                    {
                        il.EmitCall(OpCodes.Call, s_complexAbs, null);
                        if (capOut != NPTypeCode.Double)
                            DirectILKernelGenerator.EmitConvertTo(il, NPTypeCode.Double, capOut);
                    }
                    else
                    {
                        if (capIn != capOut)
                            DirectILKernelGenerator.EmitConvertTo(il, capIn, capOut);
                        DirectILKernelGenerator.EmitUnaryScalarOperation(il, capOp, capOut);
                    }
                };
                vectorBody = simdViable
                    ? il => DirectILKernelGenerator.EmitUnaryVectorOperation(il, capOp, capIn)
                    : null;
                cacheKey = InnerLoopKernelKey.Unary(op, inputType, outputType);
            }

            try
            {
                // COPY_IF_OVERLAP + OVERLAP_ASSUME_ELEMENTWISE per NumPy's ufunc
                // iterator flags (ufunc_object.c:1070); cheap extent check here
                // since the result is freshly allocated.
                var globalFlags = NDIterGlobalFlags.EXTERNAL_LOOP | NDIterGlobalFlags.COPY_IF_OVERLAP;
                NPTypeCode[]? opDtypes = null;
                var casting = NPY_CASTING.NPY_SAFE_CASTING;
                if (bufferedPromoting)
                {
                    // NumPy ufunc config (loop dtypes already resolved → unsafe).
                    globalFlags |= NDIterGlobalFlags.BUFFERED
                                 | NDIterGlobalFlags.GROWINNER
                                 | NDIterGlobalFlags.DELAY_BUFALLOC;
                    opDtypes = new[] { outputType, outputType };
                    casting = NPY_CASTING.NPY_UNSAFE_CASTING;
                }

                using var iter = NDIterRef.MultiNew(
                    2, new[] { nd, result },
                    globalFlags,
                    order, casting,
                    s_unaryIterFlags,
                    opDtypes);

                if (bufferedPromoting)
                    iter.ExecuteElementWiseUnary(outputType, outputType, scalarBody, vectorBody, cacheKey);
                else if (!nd.Shape.IsBroadcasted || !CanReuseBroadcastUnary(op, inputType, outputType) ||
                         !iter.TryExecuteBroadcastUnary(scalarBody, vectorBody, cacheKey))
                    iter.ExecuteElementWiseUnary(inputType, outputType, scalarBody, vectorBody, cacheKey);
            }
            catch (NotSupportedException)
            {
                return null;
            }

            // Post-kernel "looser-F" copy step (mirrors the direct path's
            // tail branch): triggers when result is currently C-contig but
            // input is strict-F so the NumPy rule says output should be F.
            // strict-F-input cases skipped this by allocating F up front.
            if (!inputStrictF && ShouldProduceFContigOutput(nd, result.Shape))
                return result.copy('F');

            return result;
        }

        [SkipLocalsInit]
        private static unsafe bool TryStridedRealMath<T>(NDArray nd, NDArray result, UnaryOp op) where T : unmanaged
        {
            var shape = nd.Shape;
            long cols = shape.dimensions[^1], rows = shape.size / cols, step = shape.strides[^1];
            T* input = (T*)nd.Address + shape.offset;
            T* output = (T*)result.Address;
            if (Logarithms.IsLog(op) && !Logarithms.Worthwhile(input, cols, step, op, rows, shape.strides[0]))
                return false;
            if (Exponentials.IsExp(op) && !Exponentials.Worthwhile(input, cols, step, op, rows, shape.strides[0]))
                return false;
            // The AVX2 tanh loop falls back to four scalar operations
            // whenever one lane is nonfinite. Avoid gathering a copy
            // if most groups will fall back. AVX-512 handles those
            // lanes in registers. The caller requires at least 64 columns.
            if (op == UnaryOp.Tanh && typeof(T) == typeof(double) &&
                !System.Runtime.Intrinsics.X86.Avx512F.IsSupported)
            {
                int nonfinite = 0;
                for (int i = 0; i < 16; i++)
                    if (!double.IsFinite(((double*)input)[i * step])) nonfinite++;
                if (nonfinite >= 4) return false;
            }

            const int capacity = 512;
            T* values = stackalloc T[capacity];
            for (long row = 0; row < rows; row++, input += shape.strides[0], output += cols)
            {
                if (step == 1)
                {
                    if (!Apply(input, output, cols, row == 0, op)) return false;
                    continue;
                }
                for (long i = 0; i < cols; i += capacity)
                {
                    long length = Math.Min(capacity, cols - i);
                    NumPyMinMaxReduce.CopyRun(values, 1, input + i * step, step, length);
                    if (!Apply(values, output + i, length, row == 0 && i == 0, op)) return false;
                }
            }
            GC.KeepAlive(nd);
            return true;

            static bool Apply(T* src, T* dst, long length, bool first, UnaryOp operation)
            {
                if (typeof(T) == typeof(float) && SingleAngles.Supports(operation))
                    return SingleAngles.TryApply((float*)src, (float*)dst, length, operation);
                if (typeof(T) == typeof(double) && SupportsWideAngles(operation))
                    return ApplyWideAngles(operation, (double*)src, (double*)dst, length, first);
                if (operation == UnaryOp.Cbrt)
                {
                    CubeRoots.Run(src, dst, length);
                    return true;
                }
                if (Logarithms.IsLog(operation))
                {
                    Logarithms.Run(src, dst, length, operation);
                    return true;
                }
                return operation switch
                {
                    UnaryOp.ASin => DoubleAsin.TryApply((double*)src, (double*)dst, length, first),
                    UnaryOp.Exp or UnaryOp.Exp2 or UnaryOp.Expm1 => Exponentials.TryRun(src, dst, length, operation, first),
                    _ => DenseUnaryLookup.TryHyperbolicRun(src, dst, length, first, operation)
                };
            }
        }

        private static bool SupportsWideAngles(UnaryOp op) => op switch
        {
            UnaryOp.Sin or UnaryOp.Cos => DoubleAngleFour.SupportsCircular,
            UnaryOp.Tan => DoubleTangent.Supported,
            UnaryOp.ACos => DoubleAsin.SupportsAcos,
            UnaryOp.ATan => DoubleAngleFour.SupportsAtan || DoubleAtan2.SupportsAtan,
            _ => DoubleInverseHyperbolic.Supports(op)
        };

        private static unsafe bool ApplyWideAngles(UnaryOp op, double* src, double* dst, long n, bool first = true) => op switch
        {
            UnaryOp.Sin => DoubleAngleFour.Sin(src, dst, n, first),
            UnaryOp.Cos => DoubleAngleFour.Cos(src, dst, n, first),
            UnaryOp.Tan => DoubleTangent.TryApply(src, dst, n, first),
            UnaryOp.ACos => DoubleAsin.TryAcos(src, dst, n, first),
            UnaryOp.ATan => (DoubleAngleFour.SupportsAtan && DoubleAngleFour.Atan(src, dst, n, first)) ||
                            (DoubleAtan2.SupportsAtan && DoubleAtan2.TryAtan(src, dst, n)),
            _ => DoubleInverseHyperbolic.TryApply(src, dst, n, op, first)
        };

        // A strided integer rint needs only the cast to its floating loop.
        // For a same-width transformation the fresh destination doubles as
        // the packed input. Never do this with out=, a mask or a live alias.
        private static unsafe bool TrySimpleUnaryRows(NDArray src, NDArray dst, UnaryOp op)
        {
            var shape = src.Shape;
            long cols = shape.dimensions[^1];
            if (cols < 64) return false;

            var input = src.typecode;
            var output = dst.typecode;
            bool promote = op == UnaryOp.Round && IsNumPyIntegerKind(input) &&
                output is NPTypeCode.Half or NPTypeCode.Single or NPTypeCode.Double;
            if (input != output && !promote &&
                !(op == UnaryOp.Conjugate && input == NPTypeCode.Boolean && output == NPTypeCode.SByte))
                return false;

            long rows = shape.size / cols;
            long rs = rows == 1 ? 0 : shape.strides[0];
            long cs = shape.strides[^1];
            // AVX2 already has an efficient single-pass reverse loop on
            // 32-bit and 64-bit lanes. Packing adds a second memory pass.
            if (op == UnaryOp.Negate && cs == -1 && src.dtypesize is 4 or 8 &&
                System.Runtime.Intrinsics.X86.Avx2.IsSupported)
                return false;
            if (cs is not (0 or 1) && input != output)
            {
                if (!promote) return false;
                NDIter.Copy(dst, src);
                return true;
            }

            var kernel = DirectILKernelGenerator.GetUnaryKernel(new UnaryKernelKey(input, output, op, true));
            if (kernel == null) return false;
            int width = src.dtypesize, outWidth = dst.dtypesize;
            byte* p = (byte*)src.Address + shape.offset * width;
            byte* q = (byte*)dst.Address;
            if (cs == 0)
            {
                if (rs == 0) { cols = shape.size; rows = 1; }
                for (long row = 0; row < rows; row++, p += rs * width, q += cols * outWidth)
                {
                    kernel(p, q, null, null, 0, 1);
                    ILKernelGenerator.ReplicateFirstElement(q, cols, outWidth);
                }
                return true;
            }

            if (cs == 1)
            {
                long runs = rs == 0 ? 1 : rows;
                for (long row = 0; row < runs; row++)
                    kernel(p + row * rs * width, q + row * cols * outWidth, null, null, 0, cols);
            }
            else
            {
                long runs = rs == 0 ? 1 : rows;
                MatrixCopy.Copy(p, rs, cs, q, cols, runs, cols, input);
                if (op != UnaryOp.Conjugate || input == NPTypeCode.Complex)
                    kernel(q, q, null, null, 0, runs * cols);
            }
            if (rs == 0 && rows > 1) NDIterRef.RepeatContiguousRow(q, cols * outWidth, rows);
            return true;
        }

        // Only the allocating, unmasked path above can reuse a result. The unbuffered
        // inner loop includes any scalar conversion. Buffered casts keep their own schedule.
        private static bool CanReuseBroadcastUnary(UnaryOp op, NPTypeCode input, NPTypeCode output)
            => op switch
            {
                UnaryOp.Abs => input == NPTypeCode.Complex && output == NPTypeCode.Double,
                UnaryOp.Sqrt => input == NPTypeCode.Half && output == NPTypeCode.Half,
                UnaryOp.Cbrt => true,
                UnaryOp.Exp or UnaryOp.Exp2 or UnaryOp.Expm1 or
                UnaryOp.Log or UnaryOp.Log1p or UnaryOp.Log2 or UnaryOp.Log10 or
                UnaryOp.Sin or UnaryOp.Cos or UnaryOp.Tan or
                UnaryOp.ASin or UnaryOp.ACos or UnaryOp.ATan or
                UnaryOp.Sinh or UnaryOp.Cosh or UnaryOp.Tanh or
                UnaryOp.Asinh or UnaryOp.Acosh or UnaryOp.Atanh => true,
                _ => false
            };

        /// <summary>
        /// Execute scalar unary operation using IL-generated delegate.
        /// </summary>
        private NDArray ExecuteScalarUnary(NDArray nd, UnaryOp op, NPTypeCode outputType)
        {
            var inputType = nd.GetTypeCode;
            var key = new UnaryScalarKernelKey(inputType, outputType, op);
            var func = DirectILKernelGenerator.GetUnaryScalarDelegate(key);

            // Dispatch based on input type to avoid boxing
            return inputType switch
            {
                NPTypeCode.Boolean => InvokeUnaryScalar(func, nd.GetBoolean(Array.Empty<long>()), outputType),
                NPTypeCode.Byte => InvokeUnaryScalar(func, nd.GetByte(Array.Empty<long>()), outputType),
                NPTypeCode.SByte => InvokeUnaryScalar(func, nd.GetSByte(Array.Empty<long>()), outputType),
                NPTypeCode.Int16 => InvokeUnaryScalar(func, nd.GetInt16(Array.Empty<long>()), outputType),
                NPTypeCode.UInt16 => InvokeUnaryScalar(func, nd.GetUInt16(Array.Empty<long>()), outputType),
                NPTypeCode.Int32 => InvokeUnaryScalar(func, nd.GetInt32(Array.Empty<long>()), outputType),
                NPTypeCode.UInt32 => InvokeUnaryScalar(func, nd.GetUInt32(Array.Empty<long>()), outputType),
                NPTypeCode.Int64 => InvokeUnaryScalar(func, nd.GetInt64(Array.Empty<long>()), outputType),
                NPTypeCode.UInt64 => InvokeUnaryScalar(func, nd.GetUInt64(Array.Empty<long>()), outputType),
                NPTypeCode.Char => InvokeUnaryScalar(func, nd.GetChar(Array.Empty<long>()), outputType),
                NPTypeCode.Half => InvokeUnaryScalar(func, nd.GetHalf(Array.Empty<long>()), outputType),
                NPTypeCode.Single => InvokeUnaryScalar(func, nd.GetSingle(Array.Empty<long>()), outputType),
                NPTypeCode.Double => InvokeUnaryScalar(func, nd.GetDouble(Array.Empty<long>()), outputType),
                NPTypeCode.Decimal => InvokeUnaryScalar(func, nd.GetDecimal(Array.Empty<long>()), outputType),
                NPTypeCode.Complex => InvokeUnaryScalar(func, nd.GetComplex(Array.Empty<long>()), outputType),
                _ => throw new NotSupportedException($"Input type {inputType} not supported")
            };
        }

        /// <summary>
        /// Invoke a unary scalar delegate and create the result NDArray.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        private NDArray InvokeUnaryScalar<TInput>(Delegate func, TInput input, NPTypeCode outputType)
        {
            // Dispatch based on output type to avoid boxing on result
            return outputType switch
            {
                NPTypeCode.Boolean => NewScalar(((Func<TInput, bool>)func)(input)),
                NPTypeCode.Byte => NewScalar(((Func<TInput, byte>)func)(input)),
                NPTypeCode.SByte => NewScalar(((Func<TInput, sbyte>)func)(input)),
                NPTypeCode.Int16 => NewScalar(((Func<TInput, short>)func)(input)),
                NPTypeCode.UInt16 => NewScalar(((Func<TInput, ushort>)func)(input)),
                NPTypeCode.Int32 => NewScalar(((Func<TInput, int>)func)(input)),
                NPTypeCode.UInt32 => NewScalar(((Func<TInput, uint>)func)(input)),
                NPTypeCode.Int64 => NewScalar(((Func<TInput, long>)func)(input)),
                NPTypeCode.UInt64 => NewScalar(((Func<TInput, ulong>)func)(input)),
                NPTypeCode.Char => NewScalar(((Func<TInput, char>)func)(input)),
                NPTypeCode.Half => NewScalar(((Func<TInput, Half>)func)(input)),
                NPTypeCode.Single => NewScalar(((Func<TInput, float>)func)(input)),
                NPTypeCode.Double => NewScalar(((Func<TInput, double>)func)(input)),
                NPTypeCode.Decimal => NewScalar(((Func<TInput, decimal>)func)(input)),
                NPTypeCode.Complex => NewScalar(((Func<TInput, System.Numerics.Complex>)func)(input)),
                _ => throw new NotSupportedException($"Output type {outputType} not supported")
            };
        }

        /// <summary>
        ///     Runs a whole-array unary kernel from <paramref name="input"/> (its first element, any layout, read through its
        ///     own strides) into <paramref name="result"/>, written in C order.
        /// </summary>
        /// <param name="kernel">The kernel for the input's layout: its <see cref="UnaryKernelKey.IsContiguous"/> must say
        ///     whether <paramref name="input"/> is C-contiguous (the contiguous kernel reads linearly; the strided one walks
        ///     the input's strides over <paramref name="result"/>'s dimensions, the engine's slow fallback).</param>
        /// <param name="input">The operand.</param>
        /// <param name="result">A fresh C-contiguous array of the input's dimensions and the kernel's output dtype.</param>
        /// <remarks>Internal, not private: <c>LinAlgHelper.Conjugate</c> runs the conjugate kernel this way for a contiguous
        ///     operand, without the ufunc's argument handling.</remarks>
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        [NDAnchored]
        internal static unsafe void ExecuteUnaryKernel(
            UnaryKernel kernel,
            NDArray input, NDArray result)
        {
            int inputElemSize = input.dtypesize;
            var inputShape = input.Shape;

            // Calculate base address accounting for shape offset (for sliced views)
            byte* inputAddr = (byte*)input.Address + inputShape.offset * inputElemSize;

            fixed (long* strides = inputShape.strides)
            fixed (long* shape = result.Shape.dimensions)
            {
                kernel(
                    (void*)inputAddr,
                    (void*)result.Address,
                    strides,
                    shape,
                    result.ndim,
                    result.size
                );
            }
        }
    }
}
