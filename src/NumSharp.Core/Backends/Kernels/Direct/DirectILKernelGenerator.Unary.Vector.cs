using System;
using System.Collections.Concurrent;
using System.Globalization;
using System.Linq;
using System.Numerics;
using System.Reflection;
using System.Reflection.Emit;
using System.Runtime.Intrinsics;

// =============================================================================
// DirectILKernelGenerator.Unary.Vector.cs - SIMD Vector IL Emission
// =============================================================================
//
// RESPONSIBILITY:
//   - EmitUnaryVectorOperation - main vector op dispatch
//   - EmitVectorSquare - x * x
//   - EmitVectorReciprocal - 1 / x
//   - EmitVectorDeg2Rad, EmitVectorRad2Deg - angle conversion
//   - EmitVectorBitwiseNot - ~x
//
// =============================================================================

namespace NumSharp.Backends.Kernels
{
    public static partial class DirectILKernelGenerator
    {
        // Each 128-bit pair is one complex number. XOR changes only the imaginary
        // sign, including on signed zeros and NaNs. The last pair is a complete load.
        private static unsafe void ConjugateComplex(void* input, void* output, long* strides, long* shape, int ndim, long n)
        {
            var src = (double*)input;
            var dst = (double*)output;
            var sign = Vector128.Create(0.0, -0.0);
            long i = 0;
            if (Vector512.IsHardwareAccelerated)
            {
                var pair = Vector256.Create(sign, sign);
                var mask = Vector512.Create(pair, pair);
                for (; i <= n - 4; i += 4)
                    (Vector512.Load(src + 2 * i) ^ mask).Store(dst + 2 * i);
            }
            if (Vector256.IsHardwareAccelerated)
            {
                var mask = Vector256.Create(sign, sign);
                for (; i <= n - 2; i += 2)
                    (Vector256.Load(src + 2 * i) ^ mask).Store(dst + 2 * i);
            }
            for (; i < n; i++)
                (Vector128.Load(src + 2 * i) ^ sign).Store(dst + 2 * i);
        }

        #region Unary Vector IL Emission
        /// <summary>
        /// Emit Vector unary operation (adapts to V128/V256/V512).
        /// </summary>
        internal static void EmitUnaryVectorOperation(ILGenerator il, UnaryOp op, NPTypeCode type)
        {
            var clrType = GetClrType(type);

            // Specialized emitters for ops that can't be expressed as a single container call.
            switch (op)
            {
                case UnaryOp.Sign:
                    EmitVectorSign(il, new VectorLane(VectorBits, type), type);
                    return;
                // 'positive' is identity at every numeric dtype — the loaded vector already IS the
                // result (same contract as EmitUnaryScalarOperation's Positive branch), so emit
                // nothing: the SIMD loop becomes a pure load→store copy. This is what lets a strided
                // narrow-row positive engage the 2-D block kernel (and gives contiguous positive a
                // SIMD copy instead of the scalar fallback). Gated by CanUseUnarySimd(Positive).
                case UnaryOp.Conjugate: // Real SIMD lanes only. Complex has its own loop.
                case UnaryOp.Positive:                                      return;
                case UnaryOp.Square:     EmitVectorSquare(il, clrType);     return;
                case UnaryOp.Reciprocal: EmitVectorReciprocal(il, clrType); return;
                case UnaryOp.Spacing:    EmitVectorSpacing(il, clrType);    return;
                // The float32 factor is the QUOTIENT OF FLOAT CONSTANTS, matching NumPy's
                // RAD2DEG/DEG2RAD macros (evaluated at the operand's precision) — not the double
                // quotient rounded to float, which is 1 ULP low for rad2deg. Must stay in step with
                // EmitRad2DegCall / EmitDeg2RadCall on the scalar side, or a strided array and a
                // contiguous one would disagree.
                case UnaryOp.Deg2Rad:    EmitVectorScale(il, clrType, Math.PI / 180.0, (float)Math.PI / 180.0f); return;
                case UnaryOp.Rad2Deg:    EmitVectorScale(il, clrType, 180.0 / Math.PI, 180.0f / (float)Math.PI); return;
                case UnaryOp.BitwiseNot:
                    il.EmitCall(OpCodes.Call, VectorMethodCache.OnesComplement(VectorBits, clrType), null);
                    return;
                // Boolean logical not over byte lanes: min(v,1) ^ 1. min normalizes any nonzero
                // byte to 1 (NumPy's byte_to_true), xor 1 flips it — output always canonical 0/1,
                // identical to the scalar `v == 0` tail (EmitUnaryScalarOperation) on every byte
                // value. Gated to Boolean input by CanUseUnarySimd.
                case UnaryOp.LogicalNot:
                {
                    var byteOnes = VectorMethodCache.CreateBroadcast(VectorBits, typeof(byte));
                    il.Emit(OpCodes.Ldc_I4_1);
                    il.EmitCall(OpCodes.Call, byteOnes, null);                       // [v, 1]
                    var min = VectorMethodCache.BinaryX86(VectorBits, "Min", typeof(byte))
                              ?? VectorMethodCache.Generic(VectorBits, "Min", typeof(byte), paramCount: 2);
                    il.EmitCall(OpCodes.Call, min, null);                            // [n]
                    il.Emit(OpCodes.Ldc_I4_1);
                    il.EmitCall(OpCodes.Call, byteOnes, null);                       // [n, 1]
                    var xor = VectorMethodCache.BinaryX86(VectorBits, "Xor", typeof(byte))
                              ?? VectorMethodCache.Generic(VectorBits, "Xor", typeof(byte), paramCount: 2);
                    il.EmitCall(OpCodes.Call, xor, null);                            // [r]
                    return;
                }
                case UnaryOp.Negate when clrType == typeof(double) || clrType == typeof(float):
                    EmitVectorSignFlip(il, clrType);
                    return;
                // float32 exp has no Vector{N} BCL method to bind: it is NumPy's own polynomial,
                // ported per width in NDFloatMath.Simd.cs. CanUseUnarySimd / the NDExpr gate have
                // already established (via ExpVectorSimdAvailable) that this overload exists and
                // that the host can run its FMA, so the call is safe here.
                case UnaryOp.Exp when clrType == typeof(float):
                    il.EmitCall(OpCodes.Call, CachedMethods.SingleExpVector, null);
                    return;
                case UnaryOp.Exp2 when clrType == typeof(float):
                    il.EmitCall(OpCodes.Call, CachedMethods.SingleExp2Vector, null);
                    return;
                case UnaryOp.Log when clrType == typeof(float):
                    il.EmitCall(OpCodes.Call, CachedMethods.SingleLogVector, null);
                    return;
                case UnaryOp.Sin when clrType == typeof(float):
                    il.EmitCall(OpCodes.Call, CachedMethods.SingleSinVector, null);
                    return;
                case UnaryOp.Cos when clrType == typeof(float):
                    il.EmitCall(OpCodes.Call, CachedMethods.SingleCosVector, null);
                    return;
                case UnaryOp.Tanh when clrType == typeof(float):
                    il.EmitCall(OpCodes.Call, CachedMethods.SingleTanhVector, null);
                    return;
            }

            string methodName = op switch
            {
                UnaryOp.Negate => "op_UnaryNegation",
                UnaryOp.Abs => "Abs",
                UnaryOp.Fabs => "Abs",   // np.fabs — Vector.Abs, same as Abs on the float loops

                UnaryOp.Sqrt => "Sqrt",
                UnaryOp.Floor => "Floor",
                UnaryOp.Ceil => "Ceiling",  // Vector uses "Ceiling" not "Ceil"
                UnaryOp.Round => "Round",
                UnaryOp.Rint => "Round",   // np.rint — Vector.Round, same kernel as Round
                UnaryOp.Truncate => "Truncate",
                _ => throw new NotSupportedException($"SIMD operation {op} not supported")
            };

            MethodInfo method;
            if (op == UnaryOp.Negate)
            {
                // Negation is an operator on Vector<T>.
                method = VectorMethodCache.V(VectorBits, clrType).GetMethod(methodName,
                    BindingFlags.Public | BindingFlags.Static,
                    null, new[] { VectorMethodCache.V(VectorBits, clrType) }, null)
                    ?? throw new InvalidOperationException(string.Create(CultureInfo.InvariantCulture, $"Could not find {methodName} for Vector{VectorBits}<{clrType.Name}>"));
            }
            else if (op == UnaryOp.Floor || op == UnaryOp.Ceil || op == UnaryOp.Round || op == UnaryOp.Rint || op == UnaryOp.Truncate)
            {
                // Floor/Ceiling/Round/Truncate are NOT generic — overloaded per-type, and only
                // exist for some (runtime, width) combinations (Floor/Ceiling .NET 7+, Round/
                // Truncate .NET 9+). CanUseUnarySimd has already probed this exact cache entry and
                // only routes here when it is non-null, so the throw is a defensive assert — it can
                // fire only if the emitter is reached without going through the eligibility gate.
                method = VectorMethodCache.ContainerUnaryOrNull(VectorBits, methodName, clrType)
                    ?? throw new InvalidOperationException(string.Create(CultureInfo.InvariantCulture, $"Could not find {methodName} for Vector{VectorBits}<{clrType.Name}>"));
            }
            else
            {
                // Abs, Sqrt are generic static methods on Vector container.
                method = VectorMethodCache.Generic(VectorBits, methodName, clrType, paramCount: 1);
            }

            il.EmitCall(OpCodes.Call, method, null);
        }

        /// <summary>
        /// Emit float/double negation as a sign-bit XOR (<c>x ^ -0.0</c>) broadcast across the
        /// vector. NumPy/IEEE negate flips the sign bit, so <c>-(+0.0) = -0.0</c>. The generic
        /// <c>Vector{N}.op_UnaryNegation</c> lowers to <c>Zero - x</c>, which yields <c>+0.0</c>
        /// for <c>-(+0.0)</c> on ARM64 (0.0 - 0.0 = +0.0 under round-to-nearest) even though the
        /// x86 JIT folds the same operator to a sign xor. The explicit XOR is bit-exact and
        /// architecture-independent for ±0, normals, ±inf and NaN (payload preserved).
        /// </summary>
        private static void EmitVectorSignFlip(ILGenerator il, Type clrType)
        {
            // Stack in: [x]. -0.0 has only the sign bit set, so XOR flips the sign of every lane.
            if (clrType == typeof(float)) il.Emit(OpCodes.Ldc_R4, -0.0f);
            else il.Emit(OpCodes.Ldc_R8, -0.0);
            il.EmitCall(OpCodes.Call, VectorMethodCache.CreateBroadcast(VectorBits, clrType), null); // [x, signMask]
            var xor = VectorMethodCache.BinaryX86(VectorBits, "Xor", clrType)
                      ?? VectorMethodCache.Generic(VectorBits, "Xor", clrType, paramCount: 2);
            il.EmitCall(OpCodes.Call, xor, null); // [result]
        }

        /// <summary>
        /// Emit the <c>np.spacing</c> SIMD body for float32/float64: the distance to the adjacent
        /// representable value away from zero (one ULP), a whole vector at a time. It is NumPy's
        /// <c>_next(x,1) - x</c> expressed as a pure bit-increment — <c>reinterpret(bits(x) + 1) - x</c>
        /// — plus a single <c>x == 0 → +Epsilon</c> select. The signedness is automatic: adding 1 to the
        /// raw integer pattern steps toward +inf for x&gt;0 and toward -inf for x&lt;0 (away from zero),
        /// so the subtracted result carries x's sign. <c>±inf</c> and <c>NaN</c> need no special lane —
        /// <c>bits+1</c> of an infinity is a NaN pattern and <c>NaN - x</c> is NaN (the exact NaN bits are
        /// tokenized by the oracle) — and the ONLY input the bare increment gets wrong is <c>-0.0</c>
        /// (it would yield <c>-minsubnormal</c>), which the <c>x == 0</c> mask corrects to <c>+Epsilon</c>
        /// (leaving <c>+0.0</c> at the same value). Lane-identical to the scalar
        /// <see cref="NumSharp.Utilities.NDSpacingMath.Spacing(double)"/> for every finite input, which is
        /// what backs the loop's remainder/tail. Reached only for float/double (gated by
        /// <see cref="CanUseUnarySimd"/>).
        /// </summary>
        private static void EmitVectorSpacing(ILGenerator il, Type clrType)
        {
            // Integer lane type matching the float width (double↔long, float↔int) for the raw increment.
            Type intType = clrType == typeof(double) ? typeof(long) : typeof(int);
            var vType = VectorMethodCache.V(VectorBits, clrType);

            var locX = il.DeclareLocal(vType);   // x, needed twice (subtract and ==0 compare)
            var locR = il.DeclareLocal(vType);   // r = nx - x, held while the mask/eps are built

            // Stack in: [xv]. Save x.
            il.Emit(OpCodes.Stloc, locX);

            // nx = reinterpret<clr>( reinterpret<int>(x) + 1 )
            il.Emit(OpCodes.Ldloc, locX);
            il.EmitCall(OpCodes.Call, VectorMethodCache.As(VectorBits, clrType, intType), null);   // [xBitsV]
            if (intType == typeof(long)) il.Emit(OpCodes.Ldc_I8, 1L); else il.Emit(OpCodes.Ldc_I4_1);
            il.EmitCall(OpCodes.Call, VectorMethodCache.CreateBroadcast(VectorBits, intType), null); // [xBitsV, onesV]
            il.EmitCall(OpCodes.Call, VectorMethodCache.Operator(VectorBits, intType, "op_Addition"), null); // [bits+1]
            il.EmitCall(OpCodes.Call, VectorMethodCache.As(VectorBits, intType, clrType), null);    // [nxV]

            // r = nx - x
            il.Emit(OpCodes.Ldloc, locX);
            il.EmitCall(OpCodes.Call, VectorMethodCache.Operator(VectorBits, clrType, "op_Subtraction"), null); // [rV]
            il.Emit(OpCodes.Stloc, locR);

            // result = ConditionalSelect(x == 0, +Epsilon, r)  — fixes -0.0 (and keeps +0.0 identical).
            il.Emit(OpCodes.Ldloc, locX);
            il.EmitCall(OpCodes.Call, VectorMethodCache.Zero(VectorBits, clrType), null);           // [xv, 0v]
            il.EmitCall(OpCodes.Call, VectorMethodCache.Equals(VectorBits, clrType), null);         // [maskV]
            if (clrType == typeof(float)) il.Emit(OpCodes.Ldc_R4, float.Epsilon);
            else il.Emit(OpCodes.Ldc_R8, double.Epsilon);
            il.EmitCall(OpCodes.Call, VectorMethodCache.CreateBroadcast(VectorBits, clrType), null); // [maskV, epsV]
            il.Emit(OpCodes.Ldloc, locR);                                                            // [maskV, epsV, rV]
            il.EmitCall(OpCodes.Call, VectorMethodCache.ConditionalSelect(VectorBits, clrType), null); // [resultV]
        }

        /// <summary>
        /// Emit Vector square: x * x using Vector.Multiply.
        /// </summary>
        private static void EmitVectorSquare(ILGenerator il, Type clrType)
        {
            // Stack has: vector x — duplicate then multiply.
            il.Emit(OpCodes.Dup);
            il.EmitCall(OpCodes.Call, VectorMethodCache.MultiplyVectorVector(VectorBits, clrType), null);
        }

        /// <summary>
        /// Emit Vector reciprocal: 1 / x using Vector.Divide with ones vector.
        /// </summary>
        private static void EmitVectorReciprocal(ILGenerator il, Type clrType)
        {
            var vectorType = VectorMethodCache.V(VectorBits, clrType);
            var locX = il.DeclareLocal(vectorType);
            il.Emit(OpCodes.Stloc, locX);

            // Create ones vector via Vector<T>.One property.
            il.EmitCall(OpCodes.Call, VectorMethodCache.One(VectorBits, clrType), null);
            il.Emit(OpCodes.Ldloc, locX);

            il.EmitCall(OpCodes.Call, VectorMethodCache.DivideVectorVector(VectorBits, clrType), null);
        }

        /// <summary>
        /// Emit <c>x * factor</c> via <c>Vector.Multiply(Vector.Create(factor), x)</c> — used by
        /// Deg2Rad and Rad2Deg with the appropriate scalar factor, given per precision.
        /// </summary>
        private static void EmitVectorScale(ILGenerator il, Type clrType, double factor, float factorF)
        {
            // Stack: [x_vector] — push the scalar, broadcast, then multiply. The float factor is
            // passed in separately rather than cast from the double: for rad2deg the two differ by
            // one ULP, and NumPy computes the constant at the operand's own precision.
            if (clrType == typeof(float))
                il.Emit(OpCodes.Ldc_R4, factorF);
            else
                il.Emit(OpCodes.Ldc_R8, factor);

            il.EmitCall(OpCodes.Call, VectorMethodCache.CreateBroadcast(VectorBits, clrType), null);

            // Swap stack so we have [x, factor] for the multiply.
            var vectorType = VectorMethodCache.V(VectorBits, clrType);
            var locFactor = il.DeclareLocal(vectorType);
            il.Emit(OpCodes.Stloc, locFactor);
            il.Emit(OpCodes.Ldloc, locFactor);

            il.EmitCall(OpCodes.Call, VectorMethodCache.MultiplyVectorVector(VectorBits, clrType), null);
        }

        #endregion
    }
}
