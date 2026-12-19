using System;
using System.Reflection.Emit;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Kernels;
using NumSharp.Utilities;

namespace NumSharp.Backends
{
    /// <summary>
    /// Bit shift operations: left_shift and right_shift.
    ///
    /// NumPy alignment (probed against NumPy 2.4.2): both are integer ufuncs whose loops are
    /// all same-type (<c>bb-&gt;b</c> .. <c>QQ-&gt;Q</c>). Mixed operands therefore promote to
    /// <c>result_type(x1, x2)</c> and the shift runs at that width; bool inputs (no bool loop)
    /// promote to int8. The op is wired into the shared binary pipeline
    /// (<see cref="DefaultEngine.ExecuteBinaryOp"/>) so promotion, broadcasting, strided/sliced
    /// views and scalar×scalar all flow through NDIter + the IL scalar kernel — the per-element
    /// shift IL lives in <see cref="DirectILKernelGenerator.EmitShiftFromStack"/>. The common
    /// <c>array &lt;&lt; scalar</c> case takes a dedicated 4×-unrolled SIMD kernel
    /// (<see cref="DirectILKernelGenerator.GetShiftScalarKernel{T}"/>).
    /// </summary>
    public partial class DefaultEngine
    {
        /// <summary>
        /// Element-count cutoff below which a <c>bool_array &lt;&lt; scalar</c> shift is served by
        /// widening the bool to the promoted dtype (existing SIMD <c>astype</c>) and running the
        /// vectorized uniform-count shift kernel, instead of the single-pass fused-SCALAR NDIter
        /// route. The fused-scalar route has no per-lane SIMD body (the bool value operand is not
        /// the same dtype as the wide count/result, so <c>CanSimdAllOperands</c> drops the vector
        /// body), so its scalar inner loop loses to astype+SIMD for small/medium arrays — measured
        /// 100K <c>bool&lt;&lt;2</c> ≈ 65 µs (fused-scalar) vs ≈ 44 µs (astype+SIMD), where NumPy's
        /// own bool shift is ≈ 42.5 µs (so the scalar route is ~0.65× while astype+SIMD reaches
        /// ~0.97×). The cutoff keeps the widened int64 buffer L2-resident (256K × 8 B = 2 MB), so
        /// the two-pass traffic stays in cache; above it the second pass spills to RAM and the
        /// single-pass fused-scalar route wins (10M <c>bool&lt;&lt;2</c> ≈ 13.9 ms vs ≈ 27 ms for
        /// two passes over the 80 MB int64 buffer). Env override NS_BOOL_SHIFT_SIMD_MAX for tuning.
        /// </summary>
        internal static readonly long BoolSimdScalarShiftMaxElements =
            long.TryParse(Environment.GetEnvironmentVariable("NS_BOOL_SHIFT_SIMD_MAX"), out var t) && t >= 0
                ? t : 262144;

        /// <summary>
        /// Bitwise left shift (x1 &lt;&lt; x2), with the ufunc <c>out=</c>/<c>where=</c>/<c>dtype=</c>
        /// parameters. See <see cref="ExecuteShift"/> for the loop-selection and error contract.
        /// </summary>
        /// <param name="lhs">Value operand (integer/bool/char).</param>
        /// <param name="rhs">Shift-count operand (integer/bool/char).</param>
        /// <param name="dtype">Optional loop dtype override; must be an integer/char loop (a
        /// float/complex/decimal request raises NumPy's no-loop <see cref="TypeError"/>).</param>
        /// <param name="@out">Optional provided output (same_kind-castable from the loop dtype).</param>
        /// <param name="where">Optional bool write mask.</param>
        /// <returns>The shifted result, or <paramref name="@out"/> when provided.</returns>
        public override NDArray LeftShift(NDArray lhs, NDArray rhs, DType dtype = null, NDArray @out = null, NDArray where = null)
        {
            // The dtype= class check and NumPy's string answers (a string request's no-loop text; a string operand's
            // out= / where= parse) come before the operand-type validation, as NumPy resolves the signature first.
            var leftLoop = UfuncLoopCode(dtype, "left_shift", lhs, rhs, @out, where);
            // A StringDType operand: NumPy's dispatcher refusal names the operand classes (the legacy text below is the
            // fixed-width classes' and the numbers').
            if (Strings.NDStringUfuncs.IsVString(lhs) || Strings.NDStringUfuncs.IsVString(rhs))
                throw Strings.NDStringUfuncs.BinaryError("left_shift", lhs, rhs, @out, leftLoop, where);
            ValidateShiftType(lhs, "left_shift");
            ValidateShiftType(rhs, "left_shift");
            return ExecuteShift(lhs, rhs, isLeftShift: true, dtype, @out, where);
        }

        /// <summary>
        /// Bitwise right shift (x1 &gt;&gt; x2), with the ufunc <c>out=</c>/<c>where=</c>/<c>dtype=</c>
        /// parameters. Arithmetic shift for signed types (sign bit extended); logical shift for unsigned.
        /// </summary>
        /// <param name="lhs">Value operand (integer/bool/char).</param>
        /// <param name="rhs">Shift-count operand (integer/bool/char).</param>
        /// <param name="dtype">Optional loop dtype override; must be an integer/char loop.</param>
        /// <param name="@out">Optional provided output (same_kind-castable from the loop dtype).</param>
        /// <param name="where">Optional bool write mask.</param>
        /// <returns>The shifted result, or <paramref name="@out"/> when provided.</returns>
        public override NDArray RightShift(NDArray lhs, NDArray rhs, DType dtype = null, NDArray @out = null, NDArray where = null)
        {
            // The dtype= class check and NumPy's string answers (a string request's no-loop text; a string operand's
            // out= / where= parse) come before the operand-type validation, as NumPy resolves the signature first.
            var rightLoop = UfuncLoopCode(dtype, "right_shift", lhs, rhs, @out, where);
            // A StringDType operand: NumPy's dispatcher refusal names the operand classes.
            if (Strings.NDStringUfuncs.IsVString(lhs) || Strings.NDStringUfuncs.IsVString(rhs))
                throw Strings.NDStringUfuncs.BinaryError("right_shift", lhs, rhs, @out, rightLoop, where);
            ValidateShiftType(lhs, "right_shift");
            ValidateShiftType(rhs, "right_shift");
            return ExecuteShift(lhs, rhs, isLeftShift: false, dtype, @out, where);
        }

        /// <summary>
        /// Validate that the array dtype has a shift loop. NumPy's left_shift/right_shift loops
        /// cover bool and the integer dtypes; bool promotes to int8 (handled in
        /// <see cref="ExecuteBinaryOp"/>). Char rides along as a NumSharp integer extension.
        /// Float/complex/decimal raise NumPy's verbatim no-loop TypeError.
        /// </summary>
        private static void ValidateShiftType(NDArray arr, string opName)
        {
            var typeCode = arr.GetTypeCode;
            if (typeCode.IsInteger() || typeCode == NPTypeCode.Boolean || typeCode == NPTypeCode.Char)
                return;

            throw new TypeError($"ufunc '{opName}' not supported for the input types, and the inputs could not be safely coerced to any supported types according to the casting rule ''safe''");
        }

        /// <summary>
        /// Resolve a shift through the shared binary pipeline. The hot <c>array &lt;&lt; scalar</c>
        /// case is intercepted by the SIMD kernel; everything else (mixed dtype, strided,
        /// broadcast, scalar×scalar) flows through <see cref="ExecuteBinaryOp"/>, which handles
        /// NEP50 promotion and drives the per-element shift IL via NDIter.
        /// </summary>
        /// <remarks>
        /// The loop-selection contract (probed against NumPy 2.4.2) is enforced up front so it holds
        /// on every path (fast + out=/where=/dtype=):
        ///   • an explicit <paramref name="dtype"/> must be an integer/char loop — a float/complex/decimal
        ///     request raises the verbatim "No loop matching the specified signature and casting was
        ///     found for ufunc {left,right}_shift" (dtype=float64 has no shift loop);
        ///   • the promoted result dtype must itself be an integer/char loop — a uint64×signed pair
        ///     promotes to float64 (NEP50) with no shift loop, so it raises the same "not supported for
        ///     the input types" TypeError <see cref="ValidateShiftType"/> uses for a float operand.
        /// When <paramref name="@out"/>/<paramref name="where"/>/<paramref name="dtype"/> is present the
        /// call routes to <see cref="ExecuteBinaryOp"/>, whose ufunc out=/where= machinery drives the
        /// per-element shift kernel (EmitScalarOperation already emits EmitShiftFromStack for
        /// LeftShift/RightShift); the SIMD fast paths below are the bare-call optimizers only.
        /// </remarks>
        private unsafe NDArray ExecuteShift(NDArray lhs, NDArray rhs, bool isLeftShift,
            DType dtype = null, NDArray @out = null, NDArray where = null)
        {
            var op = isLeftShift ? BinaryOp.LeftShift : BinaryOp.RightShift;
            string opName = isLeftShift ? "left_shift" : "right_shift";

            // dtype= must select an integer/char shift loop. A float/complex/decimal request has no
            // loop to bind (shift loops are bb->b .. QQ->Q), so NumPy raises the no-loop TypeError.
            NPTypeCode? dtc = UfuncLoopCode(dtype, opName, lhs, rhs, @out, where);
            if (dtc.HasValue && !(dtc.Value.IsInteger() || dtc.Value == NPTypeCode.Boolean || dtc.Value == NPTypeCode.Char))
                throw new IncorrectTypeException(
                    $"No loop matching the specified signature and casting was found for ufunc {opName}");

            // The promoted result dtype must also be an integer/char loop. The only integer-input pair
            // that promotes OUT of the integer range is uint64×signed → float64 (NEP50), which has no
            // shift loop — NumPy reports it as "not supported for the input types" (the same text a
            // float operand gets), so reproduce that rather than shifting at float64.
            var resultType = dtc ?? ShiftResultType(lhs, rhs);
            if (!(resultType.IsInteger() || resultType == NPTypeCode.Boolean || resultType == NPTypeCode.Char))
                throw new TypeError($"ufunc '{opName}' not supported for the input types, and the inputs could not be safely coerced to any supported types according to the casting rule ''safe''");

            // out=/where=/dtype= route through the unified binary ufunc pipeline: ExecuteBinaryOp's
            // out/where machinery (ExecuteBinaryUfuncInto) drives the shift kernel via NDIter, handling
            // the provided output, the masked write, the same_kind out cast and the dtype-overridden
            // loop. The bare-call SIMD fast paths below don't take a provided output, so they're bypassed.
            if (@out is not null || where is not null || dtc.HasValue)
                return ExecuteBinaryOp(lhs, rhs, op, @out, where, dtc);

            // NEP 50: a 0-d Python-int operand is packed into the shift loop with NumPy's range check
            // (np.left_shift(int8 array, 1000) raises "Python integer 1000 out of bounds for int8", and a negative count
            // into an unsigned loop raises too), where the shift kernels below would read it wrapped. The routed
            // ExecuteBinaryOp call above runs the same check.
            CheckWeakPyIntOperand(lhs, rhs, resultType, loopFromPromotion: true);

            // NumPy's ufunc output layout for the fresh result (parity QA-36): every route below writes C (F for an all-F
            // pair), so operands whose K order is anything else are shifted transposed into it and the result relabelled.
            return KOrderBinary(lhs, rhs, (engine: this, isLeftShift),
                static (s, a, b) => s.engine.ExecuteShiftBare(a, b, s.isLeftShift),
                // The shift loop reads the result dtype: an operand of another dtype is cast (trivial loop refused for N-D).
                lhs.GetTypeCode != resultType, rhs.GetTypeCode != resultType);
        }

        /// <summary>
        ///     The bare-call routes of <see cref="ExecuteShift"/> once its checks passed: the bool zero fill, the contiguous
        ///     uniform-count SIMD kernel, the NDIter Tier-3B kernel, then the unified binary pipeline.
        /// </summary>
        /// <param name="lhs">The values.</param>
        /// <param name="rhs">The shift counts.</param>
        /// <param name="isLeftShift">True for <c>left_shift</c>, false for <c>right_shift</c>.</param>
        /// <returns>A fresh C-ordered result (F for an all-F operand pair) of the broadcast shape.</returns>
        /// <exception cref="IncorrectShapeException">The operands do not broadcast together.</exception>
        private NDArray ExecuteShiftBare(NDArray lhs, NDArray rhs, bool isLeftShift)
        {
            var op = isLeftShift ? BinaryOp.LeftShift : BinaryOp.RightShift;

            // Algebraic fast path: `bool_array >> scalar` with a nonzero count is ALL ZEROS —
            // the loop dtype's value set is {0, 1} (NumPy casts bool normalized, probed 2.4.2),
            // so 1 >> s == 0 for s in [1, bits-1] and every overflow count (s < 0, s >= bits)
            // fills with the sign bit of a non-negative value, also 0. One zeroed allocation
            // replaces a full cast-shift-write pass (10M: ~0.001 ms vs NumPy's 14.9 ms).
            var boolZero = TryBoolScalarRightShiftZeros(lhs, rhs, isLeftShift);
            if (boolZero is not null)
                return boolZero;

            // Fast path: contiguous `array << scalar` — the dedicated uniform-count SIMD kernel
            // (covers every width incl. 8/16-bit via Vector{N}.ShiftLeft).
            var fast = TrySimdScalarShift(lhs, rhs, isLeftShift);
            if (fast is not null)
                return fast;

            // Everything else (array << array, strided, broadcast, transposed, mixed dtype) goes
            // through the NDIter Tier-3B kernel: a per-vector variable shift drives the factory's
            // 4×-unrolled contiguous, scalar-broadcast, and AVX2-gather strided SIMD paths, with a
            // scalar inner loop where no per-lane SIMD shift exists (8/16-bit, int64 arith-right
            // without AVX512).
            var viaIter = ExecuteShiftViaNDIter(lhs, rhs, isLeftShift);
            if (viaIter is not null)
                return viaIter;

            // Backstop for scalar×scalar and shapes beyond int range: the unified binary pipeline
            // (with the EmitShiftFromStack scalar kernel) handles them correctly.
            return ExecuteBinaryOp(lhs, rhs, op);
        }

        /// <summary>
        /// Drive the shift through the NDIter Tier-3B inner-loop factory. Operands are cast to
        /// the promoted loop dtype so the iterator sees one dtype (same-dtype views are kept
        /// strided so the factory's hardware-gather path can SIMD them without materializing).
        /// The vector body (<see cref="DirectILKernelGenerator.EmitShiftVectorBody"/>) is supplied
        /// when the dtype/direction has a per-lane variable shift; otherwise the factory uses the
        /// overflow-correct scalar body. Returns null for scalar×scalar and over-int-range shapes
        /// so the caller can fall back to the unified pipeline.
        /// </summary>
        private unsafe NDArray? ExecuteShiftViaNDIter(NDArray lhs, NDArray rhs, bool isLeftShift)
        {
            // scalar × scalar → let ExecuteBinaryOp's dedicated scalar path handle it.
            bool lhsScalar = lhs.Shape.IsScalar || lhs.size <= 1;
            bool rhsScalar = rhs.Shape.IsScalar || rhs.size <= 1;
            if (lhsScalar && rhsScalar)
                return null;

            var resultType = ShiftResultType(lhs, rhs);

            // Cast inputs to the loop dtype (NumPy casts to the loop signature). Same-dtype
            // operands keep their view (possibly strided) — the gather SIMD path reads them in
            // place; a differing dtype materializes to a contiguous copy at the loop dtype.
            // EXCEPT a bool value operand: it always promotes (int64/int8), and materializing the
            // widened copy costs a full extra pass over the wide buffer. Keep it as bool and fuse
            // the normalize-convert into the kernel's per-element load (EmitMixedScalarBody), the
            // same one-pass structure the unified mixed-dtype binary path uses.
            bool fusedBoolValue = lhs.GetTypeCode == NPTypeCode.Boolean;
            // The loop-dtype casts are temporaries of this call (never the result, which is fresh): disposed at every
            // exit, so their pooled buffers return to the pool rather than wait for the finalizer (the leak gate's
            // scalar-first shift cases, np.left_shift(5, int8 array), left one or two of them behind).
            using var valueCast = fusedBoolValue || lhs.GetTypeCode == resultType ? null : lhs.astype(resultType);
            using var countCast = rhs.GetTypeCode == resultType ? null : rhs.astype(resultType);
            var value = valueCast ?? lhs;
            var count = countCast ?? rhs;
            var valueLoopType = fusedBoolValue ? NPTypeCode.Boolean : resultType;

            var (valueShape, countShape) = Broadcast(value.Shape, count.Shape);
            var cleanShape = valueShape.Clean();
            if (cleanShape.size < 0)
                return null;
            for (int i = 0; i < cleanShape.NDim; i++)
                if (cleanShape.dimensions[i] > int.MaxValue)
                    return null;

            // Mirror the unified path's NumPy-aligned F-order preservation.
            bool allStrictFContig = AreAllOperandsStrictFContig(value, count, cleanShape);
            Shape resultShape = allStrictFContig
                ? new Shape(cleanShape.dimensions, 'F', copy: false)
                : cleanShape;

            var result = NewArray(resultType, resultShape, false);
            if (result.size == 0)
                return result;

            var order = allStrictFContig ? NPY_ORDER.NPY_FORTRANORDER : NPY_ORDER.NPY_CORDER;

            var capType = resultType;
            bool capLeft = isLeftShift;
            // Fused bool value: the scalar body converts the raw bool byte to the loop dtype
            // (EmitConvertTo's `!= 0` normalize — NumPy's bool cast) before the shift; the vector
            // body needs same-dtype operands (CanSimdAllOperands) so it is dropped. Non-bool keeps
            // the pre-cast same-dtype operands and the per-lane variable-shift SIMD body.
            Action<ILGenerator> scalarBody = fusedBoolValue
                ? il => EmitMixedScalarBody(il, NPTypeCode.Boolean, capType, capType,
                                            capLeft ? BinaryOp.LeftShift : BinaryOp.RightShift)
                : il => DirectILKernelGenerator.EmitShiftFromStack(il, capType, capLeft);
            Action<ILGenerator>? vectorBody = !fusedBoolValue &&
                                              DirectILKernelGenerator.ShiftVariableSupported(resultType, isLeftShift)
                ? il => DirectILKernelGenerator.EmitShiftVectorBody(il, capType, capLeft)
                : null;
            // Packed key (no per-call string): npy_shift_{L|R}_{valueLoopType}_{resultType}.
            var cacheKey = InnerLoopKernelKey.Shift(isLeftShift, valueLoopType, resultType);

            using (var iter = NDIterRef.MultiNew(
                3, new[] { value, count, result },
                NDIterGlobalFlags.EXTERNAL_LOOP | NDIterGlobalFlags.COPY_IF_OVERLAP,
                order, NPY_CASTING.NPY_SAFE_CASTING, s_binaryIterFlags))
            {
                iter.ExecuteElementWiseBinary(valueLoopType, resultType, resultType, scalarBody, vectorBody, cacheKey);
            }

            if (!allStrictFContig && ShouldProduceFContigOutput(value, count, result.Shape))
            {
                // The F copy is the result; the C-order kernel output it was copied from is dead.
                var fResult = result.copy('F');
                result.Dispose();
                return fResult;
            }

            return result;
        }

        /// <summary>
        /// NumPy shift promotion: the same-type loop selected for <c>result_type(lhs, rhs)</c>,
        /// with bool bumped to int8 (no bool shift loop). Mirrors the promotion
        /// <see cref="ExecuteBinaryOp"/> applies, so the SIMD fast path and the general path agree.
        /// </summary>
        private static NPTypeCode ShiftResultType(NDArray lhs, NDArray rhs)
        {
            var rt = np._FindCommonType(lhs, rhs);
            return rt == NPTypeCode.Boolean ? NPTypeCode.SByte : rt;
        }

        /// <summary>
        /// <c>bool_array &gt;&gt; scalar</c> with any count except 0 yields all zeros (see
        /// <see cref="ExecuteShift"/>): return a zero-filled result of the promoted dtype without
        /// running a kernel. The shape/order mirror the NDIter route exactly — broadcast with the
        /// count operand, F-allocated when the value operand is strictly F. A count of 0 keeps the
        /// fused cast-copy path (result == astype), and left shifts never take this route.
        /// </summary>
        private NDArray? TryBoolScalarRightShiftZeros(NDArray lhs, NDArray rhs, bool isLeftShift)
        {
            if (isLeftShift || lhs.GetTypeCode != NPTypeCode.Boolean)
                return null;
            bool rhsScalar = rhs.Shape.IsScalar || rhs.size == 1;
            bool lhsArray = !(lhs.Shape.IsScalar || lhs.size <= 1);
            if (!rhsScalar || !lhsArray)
                return null;

            var resultType = ShiftResultType(lhs, rhs);
            int bitWidth = resultType.SizeOf() * 8;
            int s = ReadSaturatedShiftCount(rhs, bitWidth);
            if (s == 0)
                return null;

            var (valueShape, _) = Broadcast(lhs.Shape, rhs.Shape);
            var cleanShape = valueShape.Clean();
            bool allStrictFContig = AreAllOperandsStrictFContig(lhs, rhs, cleanShape);
            Shape resultShape = allStrictFContig
                ? new Shape(cleanShape.dimensions, 'F', copy: false)
                : cleanShape;
            return NewArray(resultType, resultShape, fillZeros: true);
        }

        /// <summary>
        /// SIMD fast path for <c>contiguous array &lt;&lt; scalar</c>. The shift amount is uniform,
        /// so the overflow check is resolved once and the 4×-unrolled <c>Vector{N}.Shift*</c>
        /// kernel runs over the whole buffer. Returns null (→ <see cref="ExecuteBinaryOp"/>) when
        /// the shape is not array-vs-scalar, the value operand is non-contiguous, or the promoted
        /// dtype has no vector shift (Char).
        /// </summary>
        private unsafe NDArray TrySimdScalarShift(NDArray lhs, NDArray rhs, bool isLeftShift)
        {
            // Only array (value) << scalar (count). scalar×scalar and scalar<<array fall through.
            bool rhsScalar = rhs.Shape.IsScalar || rhs.size == 1;
            bool lhsArray = !(lhs.Shape.IsScalar || lhs.size <= 1);
            if (!rhsScalar || !lhsArray)
                return null;
            // The result takes the value's shape, so a one-element count with MORE dimensions (a (1,1) count against a
            // (7,) value broadcasts to (1,7) in NumPy) goes to the broadcasting routes (plan api-parameter-parity X19).
            if (rhs.ndim > lhs.ndim)
                return null;

            // A bool value operand always promotes (int64 against a weak int count, int8 against
            // bool). Taking this path materializes the whole promoted array via astype and then
            // re-reads it (two passes over the widened buffer). For a LARGE array that costs twice
            // the wide-buffer write wall (bool<<2 at 10M ≈ 27 ms astype+SIMD vs ≈ 13.9 ms for the
            // single-pass fused-scalar NDIter route below, which fuses the bool->loop-dtype convert
            // into the shift's per-element load), so large bool shifts stay on that route. But for a
            // SMALL/MEDIUM array the fused-scalar route's per-element SCALAR inner loop (no per-lane
            // SIMD body — see BoolSimdScalarShiftMaxElements) is far slower than astype + the
            // vectorized uniform-count shift kernel, so route those here (astype widens below, then
            // the SIMD scalar-shift kernel runs). Cutoff keeps the int64 temp L2-resident.
            if (lhs.GetTypeCode == NPTypeCode.Boolean && lhs.size > BoolSimdScalarShiftMaxElements)
                return null;

            var resultType = ShiftResultType(lhs, rhs);
            if (DirectILKernelGenerator.VectorBits == 0 || !DirectILKernelGenerator.IsShiftSimdSupported(resultType))
                return null;

            // The kernel walks the value buffer linearly, so the value operand (widened to the
            // result dtype) must be contiguous. A same-dtype strided view defers to NDIter.
            NDArray value;
            if (lhs.GetTypeCode != resultType)
                value = lhs.astype(resultType);          // contiguous C-order copy at the loop dtype
            else if (lhs.Shape.IsContiguous)
                value = lhs;
            else
                return null;

            if (!value.Shape.IsContiguous)
                return null;

            int bitWidth = resultType.SizeOf() * 8;
            int shiftArg = ReadSaturatedShiftCount(rhs, bitWidth);

            // A widened value (astype produced a fresh copy at the loop dtype) is a transient the
            // kernel only reads: return its buffer to the pool the instant the kernel finishes,
            // rather than leaving it for a lagging GC/finalizer pass. The bool path always widens,
            // so this is one vs two discarded buffers per call (it is what keeps the small-N
            // astype+SIMD route at parity with NumPy). The result is a separate fresh allocation,
            // never an alias of value, so disposing value here is safe.
            bool valueIsTemp = !ReferenceEquals(value, lhs);

            var result = NewArray(resultType, new Shape(value.Shape.dimensions, copy: false), false);
            if (result.size == 0)
            {
                if (valueIsTemp) value.Dispose();
                return result;
            }

            NpFunc.Invoke(resultType, SimdScalarShiftDispatch<int>, value, result, shiftArg, isLeftShift);
            if (valueIsTemp) value.Dispose();
            return result;
        }

        /// <summary>
        /// Read the single shift count from a scalar/size-1 operand and saturate it into
        /// <c>[0, bitWidth]</c>: any count that is negative or &gt;= <paramref name="bitWidth"/>
        /// maps to <paramref name="bitWidth"/> so the kernel's once-per-call overflow branch
        /// fires (left/unsigned-right → 0, signed-right → sign fill), matching NumPy. Reading at
        /// the operand's own dtype preserves the magnitude decision regardless of promotion.
        /// </summary>
        private static unsafe int ReadSaturatedShiftCount(NDArray rhs, int bitWidth)
        {
            byte* p = (byte*)rhs.Address + (long)rhs.Shape.offset * rhs.dtypesize;
            long s;
            switch (rhs.GetTypeCode)
            {
                case NPTypeCode.Boolean: s = (*p != 0) ? 1 : 0; break;
                case NPTypeCode.Byte:    s = *p; break;
                case NPTypeCode.SByte:   s = *(sbyte*)p; break;
                case NPTypeCode.Int16:   s = *(short*)p; break;
                case NPTypeCode.UInt16:  s = *(ushort*)p; break;
                case NPTypeCode.Char:    s = *(char*)p; break;
                case NPTypeCode.Int32:   s = *(int*)p; break;
                case NPTypeCode.UInt32:  s = *(uint*)p; break;
                case NPTypeCode.Int64:   s = *(long*)p; break;
                case NPTypeCode.UInt64:
                {
                    ulong u = *(ulong*)p;
                    return u >= (ulong)bitWidth ? bitWidth : (int)u;
                }
                default: return bitWidth;
            }
            return (s < 0 || s >= bitWidth) ? bitWidth : (int)s;
        }

        /// <summary>
        /// Typecode-dispatched (via <see cref="NpFunc"/>) invocation of the SIMD scalar-shift
        /// kernel. The value operand is contiguous; its base address honours
        /// <see cref="Shape.offset"/> so a contiguous slice is handled without a copy.
        /// </summary>
        private static unsafe void SimdScalarShiftDispatch<T>(NDArray value, NDArray output, int shiftArg, bool isLeftShift) where T : unmanaged
        {
            var kernel = DirectILKernelGenerator.GetShiftScalarKernel<T>(isLeftShift);
            if (kernel == null)
                throw new NotSupportedException($"Shift SIMD kernel unavailable for {typeof(T).Name}.");

            byte* inBase = (byte*)value.Address + (long)value.Shape.offset * value.dtypesize;
            kernel((T*)inBase, (T*)output.Address, shiftArg, output.size);
        }
    }
}
