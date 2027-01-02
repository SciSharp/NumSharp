using System;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Kernels;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        /// <summary>
        /// Element-wise power: <c>x1 ** x2</c>, NumPy-aligned.
        ///
        /// Promotion / dispatch (NEP50, matches numpy 2.x):
        ///   - int^int        → integer result, dtype-native wrap (e.g. uint8 ** 8 = 0).
        ///                      Negative exponent rejected: NumPy raises ValueError unconditionally
        ///                      ("Integers to negative integer powers are not allowed.").
        ///   - int^float      → float64 (mirrors NumPy's int-base / np-float-exp rule).
        ///   - float^np.int   → float64 (NEP50 strict promotion: float32 ** np.int32 → float64).
        ///   - float^float    → wider float; float32 ** float32 → float32.
        ///   - complex^*      → complex128 (via Complex.Pow).
        ///   - decimal^*      → decimal (via DecimalMath.Pow).
        ///
        /// Stride/layout: routes through <c>ExecuteBinaryOp</c>, which handles
        /// contiguous + sliced + broadcast + F-contig via the IL kernel's
        /// SimdFull/SimdScalarRight/SimdScalarLeft/SimdChunk/General paths.
        /// The integer kernel calls <see cref="Utilities.NDIntegerPower"/> for
        /// exact dtype wrapping (replaces the previous double round-trip).
        ///
        /// float32 / float64 loops are NumPy's DOUBLE_power / FLOAT_power: when the exponent's step in NumPy's
        /// inner-loop call is 0, an exponent of -1, 0, 0.5, 1 or 2 gives 1/x, 1, sqrt(x), x or x*x, otherwise
        /// pow — on every route (plain, out=, where=, dtype=), decided by NumPy's own trivial-loop and iterator
        /// rules (<see cref="PowerFloatLoop"/>). float16 is NumPy's HALF_power (powf, no fast path).
        /// </summary>
        /// <param name="lhs">The bases.</param>
        /// <param name="rhs">The exponents.</param>
        /// <param name="dtype">The loop dtype (NumPy's <c>dtype=</c>), or null to promote the inputs.</param>
        /// <param name="out">The out= array, or null for a fresh result.</param>
        /// <param name="where">The bool where= mask, or null.</param>
        /// <returns>The powers, or <paramref name="out"/> when one is given.</returns>
        /// <exception cref="ValueError">An integer loop meets a negative integer exponent ("Integers to negative integer
        /// powers are not allowed."). NumPy raises it from inside the loop, so a call without elements does not.</exception>
        /// <exception cref="ArgumentException">A cast is not allowed, a mask is not bool, or the out is read-only.</exception>
        /// <exception cref="INumSharpException">A read-only <paramref name="out"/>: NumPy's ValueError "output array is
        /// read-only" (<see cref="NumSharpException.ThrowIfNotWriteable"/>).</exception>
        /// <exception cref="ValueError">A text <paramref name="out"/> under <paramref name="where"/> whose current text does
        /// not parse into the loop dtype (read before the loop, as NumPy's buffered iteration does).</exception>
        /// <exception cref="IncorrectShapeException">The operands do not broadcast together, or the out cannot hold
        /// the broadcast result.</exception>
        public override NDArray Power(NDArray lhs, NDArray rhs, DType dtype = null, NDArray @out = null, NDArray where = null)
        {
            NPTypeCode? typeCode = UfuncLoopCode(dtype, "power", lhs, rhs, @out, where);
            // power has no string loop; refused before the exponent checks read the operands' values.
            Strings.NDStringUfuncs.ThrowIfBinary("power", lhs, rhs, @out, typeCode, where);
            // NumPy rule: signed integer exponents cannot be negative when the LOOP is an
            // integer loop. The check is on the exponent, regardless of base value (NumPy throws
            // even for base=1 or base=-1 where the answer would be exact). An explicit dtype=
            // selects the loop, so power(2, -1, dtype=f64) = 0.5 is legal while
            // power(2, -1, dtype=i64) still raises (probed 2.4.2).
            //
            // "Integer loop" is the PROMOTED result type, NOT "both operands integer": a bool base
            // promotes to an integer loop (bool**int32 -> int32, bool**bool -> int8), so
            // power(bool, negative_int) must raise too — while uint64**signed promotes to float64
            // under NEP50 (power(uint64, -1) = 0.5, no raise). ResolvePowerResultType encodes exactly
            // that promotion (the same one the compute path uses), so keying the guard off it —
            // rather than off lhs.IsInteger(), which is false for a bool base — closes the bool-base
            // gap without over-raising the uint64 case.
            NPTypeCode promotedLoop = typeCode ?? ResolvePowerResultType(lhs, rhs);
            bool loopIsInteger = promotedLoop.IsInteger();

            // NEP 50: NumPy packs a 0-d Python-int operand into the loop BEFORE it applies the integer-power rule, and
            // the pack range-checks it: uint8 ** -1 is the pack's OverflowError ("Python integer -1 out of bounds for
            // uint8"), int8 ** -129 too, and only a negative exponent that fits meets the ValueError below (plan
            // api-parameter-parity X21). NumPy parses out= (a read-only out) and where= (the mask's dtype) before it
            // resolves the loop, so those come first; the routes below repeat them (idempotent).
            if (@out is not null)
                NumSharpException.ThrowIfNotWriteable(@out.Shape, "output array");
            if (where is not null)
                ValidateWhereMask(where);
            CheckWeakPyIntOperand(lhs, rhs, promotedLoop, loopFromPromotion: !typeCode.HasValue);

            // A text out= under where= is READWRITE: NumPy's buffered iteration parses the out's current text into the loop
            // dtype (after the output cast check and the broadcast) BEFORE the loop runs, so its parse error wins over the
            // loop's negative-exponent error (probed: power(i8, i8, out=['7', 'x', …], where=…) reports the 'x').
            if (@out is not null && @out.typecode == NPTypeCode.String && where is not null)
            {
                ThrowIfTextOutCastFails("power", 1, 2, promotedLoop, @out);
                ResolveUfuncIterationShape(BroadcastUfuncInputs(lhs, rhs, @out, where).LeftShape.Clean(), new[] { lhs, rhs },
                    @out, where);
                ReadMaskedTextOut(@out, promotedLoop, where);
            }

            // An operand without elements leaves the loop none (or does not broadcast, which the ufunc route reports).
            if (loopIsInteger && lhs.size != 0 && IsSignedInteger(rhs.GetTypeCode) && ContainsNegative(rhs, where))
            {
                if (@out is null)
                    throw new ValueError("Integers to negative integer powers are not allowed.");
                if (typeCode.HasValue && typeCode.Value != ResolvePowerResultType(lhs, rhs))
                    ValidateBinaryInputCasts(lhs.typecode, rhs.typecode, promotedLoop, "power");
                return ExecuteBinaryUfuncInto(lhs, rhs, BinaryOp.Power, lhs.typecode, rhs.typecode,
                    promotedLoop, @out, where, integerPowerError: true);
            }

            // The float32 / float64 loops branch on the exponent's STEP inside NumPy's inner-loop call, on every
            // route: NumPy's own decision is replayed there (Default.Power.StrideZero.cs).
            NPTypeCode loop = ResolvePowerLoop(lhs, rhs, typeCode);
            if (loop == NPTypeCode.Single || loop == NPTypeCode.Double)
            {
                var delivered = PowerFloatLoop(lhs, rhs, loop, typeCode, @out, where);
                return @out is null ? delivered.PyArray_Return() : delivered;
            }

            // ufunc out=/where=: skip the scalar-exponent fast paths (they return
            // fresh arrays) and route through the iterator with the provided out.
            // dtype= composes with out — the loop COMPUTES in dtype and the value
            // is same_kind-cast into out (probed 2.4.2: power(10,8,out=f64,
            // dtype=f32) stores the float32-rounded value; the out-cast error
            // reports the dtype-overridden loop, not the promoted one).
            if (@out is not null || where is not null)
                return ExecuteBinaryOp(lhs, rhs, BinaryOp.Power, @out, where, typeCode);

            // ufunc dtype= without out: the loop runs IN the requested dtype
            // (NumPy resolves the loop signature from dtype= — power(10,11,
            // dtype=f64) = 1e11 exactly, NOT int32-wrap-then-cast). The
            // scalar-exponent fast paths below substitute whole other ufunc
            // loops (sqrt/multiply/reciprocal), which resolve differently
            // under a dtype request — skip them and let the iterator compute
            // at the requested precision.
            if (typeCode.HasValue)
                return ExecuteBinaryOp(lhs, rhs, BinaryOp.Power, null, null, typeCode);

            // Scalar-exponent shortcuts for the loops whose values they cannot change: the integer loops (exact
            // arithmetic, so x*x IS NumPy's repeated squaring, wraparound included) and decimal (no NumPy dtype):
            //   - exp = 0 → ones_like(lhs) in result dtype
            //   - exp = 1 → lhs (cast to result dtype if needed)
            //   - exp = 2 → lhs * lhs (uses SIMD Multiply kernel)
            //   - exp = 0.5 (float)  → sqrt(lhs)
            //   - exp = -1.0 (float) → reciprocal(lhs)
            // Only triggered when:
            //   - rhs has size == 1 (scalar or 1-element array) and adds no dimension to lhs, so the result has
            //     lhs's shape (a (1,1) exponent would make a (3,) base a (1,3) result), AND
            //   - the trivially-substituted op produces the same result dtype the
            //     general Power path would.
            // float16 and complex never take them: NumPy's HALF_power is powf on every element (a signalling NaN
            // ** 1 is quieted, ** 0 is NaN), and every complex power goes through npy_cpow.
            if (rhs.size == 1 && rhs.ndim <= lhs.ndim && loop is not (NPTypeCode.Half or NPTypeCode.Complex64 or NPTypeCode.Complex))
            {
                var fast = TryScalarExponentFastPath(lhs, rhs);
                if (fast is not null)
                    return fast.PyArray_Return();
            }

            return ExecuteBinaryOp(lhs, rhs, BinaryOp.Power);
        }

        /// <summary>
        /// The loop dtype NumPy runs power in, exactly as <see cref="ExecuteBinaryOp"/> resolves it: the promoted
        /// dtype of the operands (NEP 50, a 0-d operand weak), or the <c>dtype=</c> request, and the int8 loop where
        /// that is bool (power has no bool loop).
        /// </summary>
        /// <param name="lhs">The bases.</param>
        /// <param name="rhs">The exponents.</param>
        /// <param name="typeCode">The <c>dtype=</c> request, or null.</param>
        /// <returns>The loop dtype.</returns>
        private static NPTypeCode ResolvePowerLoop(NDArray lhs, NDArray rhs, NPTypeCode? typeCode)
        {
            var loop = typeCode ?? np._FindCommonType(lhs, rhs);
            return loop == NPTypeCode.Boolean ? NPTypeCode.SByte : loop;
        }

        /// <summary>
        /// Try the scalar-exponent fast paths. Returns null if the exponent value isn't
        /// in {0, 1, 2, 0.5, -1.0} or if the fast substitution would produce a different
        /// dtype than the regular Power path.
        /// </summary>
        private NDArray TryScalarExponentFastPath(NDArray lhs, NDArray rhs)
        {
            var rhsTc = rhs.GetTypeCode;
            var lhsTc = lhs.GetTypeCode;

            // Complex power always goes through the faithful npy_cpow port (ComplexPowNumPy in the
            // Power kernel), never these generic substitutions: NumPy routes EVERY complex power
            // through npy_cpow, whose integer-exponent branch is EXACT repeated multiplication. The
            // fast paths do NOT reproduce it for complex — z**2 must be cmul(a,a) (== np.square), not
            // the complex Multiply kernel (measured ~4700 ULP off), and z**-1 must be cdiv(1,z), not
            // CDOUBLE_reciprocal (1 ULP off). Bail so complex stays bit-exact vs NumPy.
            if (lhsTc == NPTypeCode.Complex)
                return null;

            // exp = 0 — works for integer or float exponent
            if (IsScalarValueZero(rhs))
            {
                // ones_like preserves lhs dtype. The general Power path would promote
                // by _FindCommonType(lhs, rhs); if that promotion differs from lhs's
                // dtype the fast path would be wrong — bail out and use the slow path.
                var resultType = ResolvePowerResultType(lhs, rhs);
                if (resultType == lhsTc)
                    return NDArray.ones(PowerPlainResultShape(lhs, rhs, lhs.Shape.Clean(), resultType), lhs.dtype);
                return null;
            }

            // exp = 1 — works for integer or float exponent. Returns lhs (in result dtype).
            if (IsScalarValueOne(rhs))
            {
                // A copy, but the ufunc's: laid out like the operands (ndarray.copy() is row-major, and np.power(f_ordered, 1) was).
                var resultType = ResolvePowerResultType(lhs, rhs);
                var result = NewArray(resultType, PowerPlainResultShape(lhs, rhs, lhs.Shape.Clean(), resultType), false);
                try
                {
                    UnmanagedStorage.Copyto(result, lhs, NPY_CASTING.NPY_UNSAFE_CASTING);
                    return result;
                }
                catch
                {
                    result.Dispose();   // a float that no decimal holds: the fresh array must not outlive the call
                    throw;
                }
            }

            // exp = 2 — multiplication path (SIMD-optimized). Returns lhs * lhs.
            // The general Power path promotes via _FindCommonType; we route through
            // Multiply(lhs, lhs) so the result dtype is lhs's own dtype. For mixed-dtype
            // Power (e.g. f32_arr ** int32_scalar where NEP50 says result is f64),
            // bail out unless the resolved result type equals lhs's type.
            if (IsScalarValueTwo(rhs))
            {
                var resultType = ResolvePowerResultType(lhs, rhs);
                if (resultType == lhsTc)
                    return Multiply(lhs, lhs);
                return null;
            }

            // Float-only fast paths: exp = 0.5 (sqrt) and exp = -1.0 (reciprocal).
            // Only fire when rhs is a float dtype with the exact constant value.
            if (rhsTc == NPTypeCode.Single || rhsTc == NPTypeCode.Double || rhsTc == NPTypeCode.Half)
            {
                double v = ReadScalarAsDouble(rhs);
                if (v == 0.5)
                {
                    // Sqrt promotes int -> float64 the same way as power would,
                    // and preserves float dtypes (f32 -> f32, f64 -> f64).
                    return Sqrt(lhs);
                }
                if (v == -1.0 && lhsTc.IsFloatingPoint())
                {
                    // Reciprocal preserves float dtype. For integer base we'd need to
                    // promote, which the general path handles — let it through.
                    return Reciprocal(lhs);
                }
            }

            return null;
        }

        /// <summary>
        /// Read a size-1 NDArray's scalar value as double, regardless of dtype or rank.
        /// </summary>
        private static double ReadScalarAsDouble(NDArray nd)
        {
            object v = nd.GetAtIndex(0);
            // System.Half does not implement IConvertible, so Convert.ToDouble(object) throws for it
            // (the scalar-exponent fast paths support Half — see ScalarEqualsExact). Cast it directly.
            if (v is Half h)
                return (double)h;
            // char's IConvertible.ToDouble() throws InvalidCastException (bug 4: power with a
            // char scalar exponent crashed here). Char is a 16-bit unsigned integer — read its
            // code point directly.
            if (v is char c)
                return c;
            return Convert.ToDouble(v, System.Globalization.CultureInfo.InvariantCulture);
        }

        private static NPTypeCode ResolvePowerResultType(NDArray lhs, NDArray rhs)
        {
            // Use the NDArray overload so the weak/strict scalar rule (size-1 0-D as weak)
            // matches what ExecuteBinaryOp uses; otherwise the fast path would bail out
            // whenever NumSharp's promotion preserves the float dtype against a 0-D int.
            var resultType = np._FindCommonType(lhs, rhs);
            if (lhs.GetTypeCode.GetGroup() <= 2 && rhs.GetTypeCode.GetGroup() == 3)
                resultType = NPTypeCode.Double;
            // power has no bool loop: bool ** bool -> int8 (probed 2.4.2). Keeps the
            // scalar-exponent fast paths consistent with the general ExecuteBinaryOp path.
            if (resultType == NPTypeCode.Boolean)
                resultType = NPTypeCode.SByte;
            return resultType;
        }

        private static bool IsScalarValueZero(NDArray rhs) => ScalarEqualsExact(rhs, 0.0);
        private static bool IsScalarValueOne(NDArray rhs) => ScalarEqualsExact(rhs, 1.0);
        private static bool IsScalarValueTwo(NDArray rhs) => ScalarEqualsExact(rhs, 2.0);

        /// <summary>
        /// Compare a size-1 NDArray's value against an exact double constant. Skips Complex
        /// (the fast paths don't apply) and returns false for non-numeric or unknown dtypes.
        /// </summary>
        private static bool ScalarEqualsExact(NDArray rhs, double target)
        {
            switch (rhs.GetTypeCode)
            {
                case NPTypeCode.Boolean:
                case NPTypeCode.Byte:
                case NPTypeCode.SByte:
                case NPTypeCode.Int16:
                case NPTypeCode.UInt16:
                case NPTypeCode.Char:
                case NPTypeCode.Int32:
                case NPTypeCode.UInt32:
                case NPTypeCode.Int64:
                case NPTypeCode.UInt64:
                case NPTypeCode.Half:
                case NPTypeCode.Single:
                case NPTypeCode.Double:
                case NPTypeCode.Decimal:
                    return ReadScalarAsDouble(rhs) == target;
                default:
                    return false;
            }
        }

        private static bool IsSignedInteger(NPTypeCode tc)
            => tc == NPTypeCode.SByte
            || tc == NPTypeCode.Int16
            || tc == NPTypeCode.Int32
            || tc == NPTypeCode.Int64;

        /// <summary>
        /// Stride/broadcast-aware scan for any negative element in a signed integer array.
        /// Mirrors numpy's per-element check in <c>@TYPE@_power</c> but hoisted to a single
        /// pre-pass so the inner kernel stays branch-free.
        /// </summary>
        /// <summary>
        ///     Whether an integer power loop meets a negative exponent where it RUNS: NumPy raises inside the loop, so under a
        ///     <c>where=</c> mask only a selected element counts (<c>power([2, -1], [2, -1], out=…, where=[True, False])</c>
        ///     computes <c>[4, …]</c>, probed against NumPy 2.4.2).
        /// </summary>
        /// <param name="nd">The exponents.</param>
        /// <param name="where">The bool mask, or null (every element runs).</param>
        /// <returns>True when a running element's exponent is negative.</returns>
        /// <remarks>When the exponents and the mask do not broadcast, this answers false: the ufunc route then raises
        ///     NumPy's broadcast error, which lists every operand (NumPy builds its iterator before any loop runs).</remarks>
        private bool ContainsNegative(NDArray nd, NDArray where)
        {
            if (where is null)
                return ContainsNegative(nd);
            if (!ContainsNegative(nd))
                return false;
            try
            {
                using var negative = nd.TensorEngine.Less(nd, NewScalar(0L));
                using var selected = negative.TensorEngine.LogicalAnd(negative, where);
                return selected.TensorEngine.Any(selected);
            }
            catch (Exception e) when (e is IncorrectShapeException or ArgumentException)
            {
                return false;
            }
        }

        /// <summary>Whether any exponent of a signed integer array is negative (every element, every layout).</summary>
        /// <param name="nd">The exponents.</param>
        /// <returns>True when an element is below zero; false for an unsigned / non-integer dtype.</returns>
        private static bool ContainsNegative(NDArray nd)
        {
            switch (nd.GetTypeCode)
            {
                case NPTypeCode.SByte: return AnyNegativeSByte(nd);
                case NPTypeCode.Int16: return AnyNegativeInt16(nd);
                case NPTypeCode.Int32: return AnyNegativeInt32(nd);
                case NPTypeCode.Int64: return AnyNegativeInt64(nd);
                default: return false;
            }
        }

        // The scan reads by FLAT C-order index through Storage.GetAtIndex<T>, which maps the index
        // through Shape.TransformOffset — so it is correct for every layout (contiguous, strided,
        // broadcast stride-0, and non-zero offset). NDArray.GetXxx(long) is the COORDINATE overload
        // (params long[]), so passing a flat index there reads [i] as a 1-D coordinate into axis 0
        // and walks off a multi-dimensional or broadcast exponent — tripping the storage bounds
        // assert ("index < Count, Memory corruption expected") on exactly the (4,5) strided/broadcast
        // exponents this pre-scan is meant to reject.
        private static bool AnyNegativeSByte(NDArray nd)
        {
            var storage = nd.Storage;
            long n = nd.size;
            for (long i = 0; i < n; i++)
                if (storage.GetAtIndex<sbyte>(i) < 0) return true;
            return false;
        }

        private static bool AnyNegativeInt16(NDArray nd)
        {
            var storage = nd.Storage;
            long n = nd.size;
            for (long i = 0; i < n; i++)
                if (storage.GetAtIndex<short>(i) < 0) return true;
            return false;
        }

        private static bool AnyNegativeInt32(NDArray nd)
        {
            var storage = nd.Storage;
            long n = nd.size;
            for (long i = 0; i < n; i++)
                if (storage.GetAtIndex<int>(i) < 0) return true;
            return false;
        }

        private static bool AnyNegativeInt64(NDArray nd)
        {
            var storage = nd.Storage;
            long n = nd.size;
            for (long i = 0; i < n; i++)
                if (storage.GetAtIndex<long>(i) < 0) return true;
            return false;
        }
    }
}
