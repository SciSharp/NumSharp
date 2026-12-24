using System;
using System.Collections.Concurrent;
using System.Linq;
using System.Numerics;
using System.Reflection;
using System.Reflection.Emit;
using System.Runtime.Intrinsics;

// =============================================================================
// DirectILKernelGenerator.Unary.Math.cs - Math Function IL Emission
// =============================================================================
//
// RESPONSIBILITY:
//   - EmitUnaryScalarOperation - main dispatch for all unary ops
//   - EmitMathCall - Math.X/MathF.X function emission
//   - Trig functions: Sin, Cos, Tan, Asin, Acos, Atan, Sinh, Cosh, Tanh
//   - Exp/Log: Exp, Exp2, Log, Log2, Log10, Log1p, Expm1
//   - Rounding: Floor, Ceil, Round, Truncate
//   - Sign, Reciprocal, Deg2Rad, Rad2Deg
//
// =============================================================================

namespace NumSharp.Backends.Kernels
{
    public static partial class DirectILKernelGenerator
    {
        #region Unary Math IL Emission
        /// <summary>
        /// Emit unary scalar operation.
        /// </summary>
        internal static void EmitUnaryScalarOperation(ILGenerator il, UnaryOp op, NPTypeCode type)
        {
            // NumPy identity loops: 'positive' is identity at every dtype, and
            // floor/ceil/trunc register identity inner loops for every
            // bool/integer dtype ('?->?','b->b',...,'Q->Q' in ufunc.types,
            // probed 2.4.2; np.round's integer path is likewise an identity
            // copy). The loaded value already IS the result: emit nothing.
            if (op == UnaryOp.Positive)
                return;
            // np.conjugate is IDENTITY for every real dtype (bool/int/char/half/single/double/decimal):
            // the loaded value already IS the result, so emit nothing. Only the Complex loop does work
            // (routed to EmitUnaryComplexOperation below). Placed before the Decimal/Complex/Half
            // redirects so Decimal/Half take the identity here rather than their op-switch default throw.
            if (op == UnaryOp.Conjugate && type != NPTypeCode.Complex)
                return;
            if ((op == UnaryOp.Floor || op == UnaryOp.Ceil || op == UnaryOp.Truncate || op == UnaryOp.Round) &&
                (type is NPTypeCode.Boolean or NPTypeCode.Char || type.IsInteger()))
                return;

            // Special handling for decimal
            if (type == NPTypeCode.Decimal)
            {
                EmitUnaryDecimalOperation(il, op);
                return;
            }

            // Special handling for Complex
            if (type == NPTypeCode.Complex)
            {
                EmitUnaryComplexOperation(il, op);
                return;
            }

            // Special handling for Half
            if (type == NPTypeCode.Half)
            {
                EmitUnaryHalfOperation(il, op);
                return;
            }

            switch (op)
            {
                case UnaryOp.Negate:
                    // For unsigned types, use two's complement: ~val + 1
                    // For signed types, use neg opcode
                    if (IsUnsigned(type))
                    {
                        // ~val + 1 = two's complement negation
                        il.Emit(OpCodes.Not);
                        il.Emit(OpCodes.Ldc_I4_1);
                        // Need to widen to correct type before add
                        if (type == NPTypeCode.UInt64)
                        {
                            il.Emit(OpCodes.Conv_U8);
                        }
                        il.Emit(OpCodes.Add);
                    }
                    else
                    {
                        il.Emit(OpCodes.Neg);
                    }
                    break;

                case UnaryOp.Abs:
                case UnaryOp.Fabs:   // np.fabs — same op as Abs on the float loops (clear the sign bit)
                    EmitAbsCall(il, type);
                    break;

                case UnaryOp.Sqrt:
                    EmitMathCall(il, "Sqrt", type);
                    break;

                case UnaryOp.Exp:
                    // float32 gets NumPy's own kernel (NDFloatMath.Exp = simd_exp_FLOAT), which is
                    // bit-exact with NumPy where MathF.Exp differs by up to 2 ULP on ~39% of inputs.
                    // Deliberately NOT folded into EmitMathCall: Expm1 below composes "Exp then -1"
                    // and must keep tracking npy_expm1f, whose kernel is a different function.
                    if (type == NPTypeCode.Single)
                        il.EmitCall(OpCodes.Call, CachedMethods.SingleExp, null);
                    else
                        EmitMathCall(il, "Exp", type);
                    break;

                case UnaryOp.Log:
                    // float32 log is NumPy's own simd_log_FLOAT (see the Exp case above). NOT folded
                    // into EmitMathCall: Log1p below composes "1+x then Log" and tracks npy_log1pf,
                    // a different function.
                    if (type == NPTypeCode.Single)
                        il.EmitCall(OpCodes.Call, CachedMethods.SingleLog, null);
                    else
                        EmitMathCall(il, "Log", type);
                    break;

                case UnaryOp.Sin:
                    // float32 sin is NumPy's own simd_sincos_f32 kernel (see Exp/Log above).
                    if (type == NPTypeCode.Single)
                        il.EmitCall(OpCodes.Call, CachedMethods.SingleSin, null);
                    else
                        EmitMathCall(il, "Sin", type);
                    break;

                case UnaryOp.Cos:
                    // float32 cos is NumPy's own simd_sincos_f32 kernel (see Exp/Log above).
                    if (type == NPTypeCode.Single)
                        il.EmitCall(OpCodes.Call, CachedMethods.SingleCos, null);
                    else
                        EmitMathCall(il, "Cos", type);
                    break;

                case UnaryOp.Tan:
                    EmitMathCall(il, "Tan", type);
                    break;

                case UnaryOp.Sinh:
                    EmitMathCall(il, "Sinh", type);
                    break;

                case UnaryOp.Cosh:
                    EmitMathCall(il, "Cosh", type);
                    break;

                case UnaryOp.Tanh:
                    // BOTH float widths are NumPy's own simd_tanh kernel (loops_hyperbolic), not the
                    // platform libm — NumPy ships a table-driven tanh at f4 AND f8, so both BCL calls
                    // diverged (9.7% / 8.1% of inputs). Half/Decimal/Complex keep EmitMathCall.
                    if (type == NPTypeCode.Single)
                        il.EmitCall(OpCodes.Call, CachedMethods.SingleTanh, null);
                    else if (type == NPTypeCode.Double)
                        il.EmitCall(OpCodes.Call, CachedMethods.DoubleTanh, null);
                    else
                        EmitMathCall(il, "Tanh", type);
                    break;

                case UnaryOp.ASin:
                    EmitMathCall(il, "Asin", type);
                    break;

                case UnaryOp.ACos:
                    EmitMathCall(il, "Acos", type);
                    break;

                case UnaryOp.ATan:
                    EmitMathCall(il, "Atan", type);
                    break;

                case UnaryOp.Asinh:
                    // Math.Asinh/MathF.Asinh — byte-identical to NumPy 2.4.2 (npy_asinh/asinhf) on
                    // this platform: both call the MSVC ucrtbase CRT. Verified 0-diff across 4521
                    // adversarial inputs at f32 AND f64 (specials/±inf/NaN/subnormals/±0 included).
                    EmitMathCall(il, "Asinh", type);
                    break;

                case UnaryOp.Acosh:
                    // Math.Acosh/MathF.Acosh — byte-identical to NumPy 2.4.2 (npy_acosh/acoshf).
                    EmitMathCall(il, "Acosh", type);
                    break;

                case UnaryOp.Atanh:
                    // Math.Atanh/MathF.Atanh — byte-identical to NumPy 2.4.2 (npy_atanh/atanhf).
                    EmitMathCall(il, "Atanh", type);
                    break;

                case UnaryOp.Exp2:
                    // float32 routes through NDFloatMath.Exp2 (a fast 2^x, ≤1 ULP vs NumPy's scalar
                    // exp2f, ~2.4x faster and vectorizable); every other dtype keeps the Math.Pow
                    // bridge below. See the Exp case above for the same scalar/vector split.
                    if (type == NPTypeCode.Single)
                        il.EmitCall(OpCodes.Call, CachedMethods.SingleExp2, null);
                    else
                        EmitExp2Call(il, type);
                    break;

                case UnaryOp.Expm1:
                    // float32 / float64: the UCRT's expm1 / expm1f as NumPy's loops call them (NDLog1pExpm1Math), accurate
                    // near zero, where the exp(x) - 1 composition below keeps nothing (expm1(1e-300) was 0) and turns -0.0
                    // into +0.0. Only another real dtype (none reaches here today) keeps the composition.
                    if (type == NPTypeCode.Single)
                        il.EmitCall(OpCodes.Call, CachedMethods.SingleExpm1, null);
                    else if (type == NPTypeCode.Double)
                        il.EmitCall(OpCodes.Call, CachedMethods.DoubleExpm1, null);
                    else
                    {
                        // exp(x) - 1: call Exp then subtract 1
                        EmitMathCall(il, "Exp", type);
                        EmitSubtractOne(il, type);
                    }
                    break;

                case UnaryOp.Log2:
                    EmitMathCall(il, "Log2", type);
                    break;

                case UnaryOp.Log10:
                    EmitMathCall(il, "Log10", type);
                    break;

                case UnaryOp.Log1p:
                    // float32 / float64: the UCRT's log1p / log1pf, bit for bit (NDLog1pExpm1Math: Goldberg's correction
                    // over log), where log(1 + x) below loses every digit of a small x and quiets a signalling NaN.
                    if (type == NPTypeCode.Single)
                        il.EmitCall(OpCodes.Call, CachedMethods.SingleLog1p, null);
                    else if (type == NPTypeCode.Double)
                        il.EmitCall(OpCodes.Call, CachedMethods.DoubleLog1p, null);
                    else
                    {
                        // log(1 + x): add 1 then call Log
                        EmitAddOne(il, type);
                        EmitMathCall(il, "Log", type);
                    }
                    break;

                case UnaryOp.Sign:
                    EmitSignCall(il, type);
                    break;

                case UnaryOp.Ceil:
                    EmitMathCall(il, "Ceiling", type);
                    break;

                case UnaryOp.Floor:
                    EmitMathCall(il, "Floor", type);
                    break;

                case UnaryOp.Round:
                case UnaryOp.Rint:   // np.rint — same kernel as Round (half-to-even); differs only in dtype tier
                    EmitMathCall(il, "Round", type);
                    break;

                case UnaryOp.Truncate:
                    EmitMathCall(il, "Truncate", type);
                    break;

                case UnaryOp.Reciprocal:
                    // 1 / x
                    EmitReciprocalCall(il, type);
                    break;

                case UnaryOp.Square:
                    // x * x - duplicate value and multiply
                    il.Emit(OpCodes.Dup);
                    il.Emit(OpCodes.Mul);
                    break;

                case UnaryOp.Deg2Rad:
                    // x * (π/180)
                    EmitDeg2RadCall(il, type);
                    break;

                case UnaryOp.Rad2Deg:
                    // x * (180/π)
                    EmitRad2DegCall(il, type);
                    break;

                case UnaryOp.BitwiseNot:
                    // ~x, as -x - 1 for what is an int32 on the stack. The JIT (.NET 8.0.34, 10.0.1) takes the complement of a comparison
                    // for the opposite comparison where a branch asks for it, and sign(p) of a uint32 is p > 0. So
                    // where(~sign(p), where(p, p, 1), 0), whose first condition is never 0, went on inside as if p were 0. In C#:
                    //     int positive = p > 0 ? 1 : 0;  ~positive != 0 ? p != 0 ? p : 1 : 0   // 1 for every p
                    // An xor with -1 becomes the same instruction. Of 64 bits the complement is compiled correctly.
                    if (type is NPTypeCode.Int64 or NPTypeCode.UInt64)
                    {
                        il.Emit(OpCodes.Not);
                        break;
                    }

                    il.Emit(OpCodes.Neg);
                    il.Emit(OpCodes.Ldc_I4_1);
                    il.Emit(OpCodes.Sub);
                    break;

                case UnaryOp.BitwiseCount:
                    // np.bitwise_count: number of set bits in |x|. Consumes the INPUT dtype (the caller
                    // does NOT convert to the uint8 output first — that would truncate a wide value to 8
                    // bits before counting), leaves the count (int32) on the stack, and the caller stores
                    // it as uint8. Reached only for bool/integer/char here (float/complex/decimal are
                    // rejected at the np.* boundary; Decimal/Complex/Half are redirected above).
                    EmitBitwiseCount(il, type);
                    break;

                case UnaryOp.LogicalNot:
                    // Logical NOT: x == 0 (for boolean: !x)
                    // Compare to zero and return 1 if equal, 0 otherwise
                    il.Emit(OpCodes.Ldc_I4_0);
                    il.Emit(OpCodes.Ceq);
                    break;

                case UnaryOp.Cbrt:
                    // Cube root - Math.Cbrt (no SIMD intrinsic)
                    EmitMathCall(il, "Cbrt", type);
                    break;

                case UnaryOp.Spacing:
                    // np.spacing: distance to the adjacent representable value away from zero (one ULP).
                    // No Math.* analog — a bit-increment helper (NDSpacingMath.Spacing). Reached only for
                    // Single/Double here (Decimal/Complex/Half are redirected above); the SIMD body
                    // (EmitVectorSpacing) computes the SAME bits a whole vector at a time, this is its
                    // scalar tail plus the strided / int-promoted path.
                    il.EmitCall(OpCodes.Call,
                        type == NPTypeCode.Single ? CachedMethods.SpacingF : CachedMethods.SpacingD, null);
                    break;

                case UnaryOp.IsFinite:
                    // Test for finiteness (not infinity and not NaN)
                    // For integer types: always true
                    // For float/double: use IsFinite static method
                    EmitIsFiniteCall(il, type);
                    break;

                case UnaryOp.IsNan:
                    // Test for NaN
                    // For integer types: always false
                    // For float/double: use IsNaN static method
                    EmitIsNanCall(il, type);
                    break;

                case UnaryOp.IsInf:
                    // Test for infinity (positive or negative)
                    // For integer types: always false
                    // For float/double: use IsInfinity static method
                    EmitIsInfCall(il, type);
                    break;

                case UnaryOp.IsPosInf:
                    // Test for +inf (np.isposinf). Integer types: always false.
                    EmitIsPosInfCall(il, type);
                    break;

                case UnaryOp.IsNegInf:
                    // Test for -inf (np.isneginf). Integer types: always false.
                    EmitIsNegInfCall(il, type);
                    break;

                case UnaryOp.SignBit:
                    // Test the IEEE sign bit (np.signbit). Float/Double via IsNegative
                    // (sign bit of the raw pattern — -0.0/-NaN True); signed integers via
                    // x < 0; unsigned/bool always false. Half/Decimal handled above.
                    EmitSignBitCall(il, type);
                    break;

                default:
                    throw new NotSupportedException($"Unary operation {op} not supported");
            }
        }

        /// <summary><see cref="System.Numerics.BitOperations.PopCount(uint)"/> — JITs to the hardware
        /// <c>POPCNT</c> where available, software fallback otherwise (NumPy uses the same builtin/fallback split).</summary>
        private static readonly MethodInfo s_popCountUInt32 =
            typeof(BitOperations).GetMethod(nameof(BitOperations.PopCount), new[] { typeof(uint) })
            ?? throw new InvalidOperationException("BitOperations.PopCount(uint) not found");

        /// <summary><see cref="System.Numerics.BitOperations.PopCount(ulong)"/> for the 64-bit path.</summary>
        private static readonly MethodInfo s_popCountUInt64 =
            typeof(BitOperations).GetMethod(nameof(BitOperations.PopCount), new[] { typeof(ulong) })
            ?? throw new InvalidOperationException("BitOperations.PopCount(ulong) not found");

        /// <summary>
        ///     Emit the scalar per-element body of <see cref="UnaryOp.BitwiseCount"/> (np.bitwise_count) for
        ///     the strided / NDIter / 0-d / out=/where= routes (the contiguous route uses the whole-array
        ///     <see cref="BitwiseCountKernel"/>). The input value is already on the stack in its own dtype
        ///     (<paramref name="type"/> is the INPUT dtype); this leaves the popcount of its magnitude as an
        ///     int32, which the caller stores as uint8 (a count ≤ 64 fits in the low byte).
        /// </summary>
        /// <param name="il">The IL stream, with the loaded input value on top of the stack.</param>
        /// <param name="type">The INPUT dtype (bool/byte/sbyte/int16/uint16/int32/uint32/int64/uint64/char).</param>
        /// <remarks>
        ///     Signed inputs (sbyte/int16/int32/int64) apply a branchless two's-complement abs
        ///     (<c>m = x &gt;&gt; (w-1); |x| = (x ^ m) - m</c>) so the magnitude is counted — matching NumPy's
        ///     <c>a &lt; 0 ? -a : a</c>, including the signed minimum whose negation overflows to itself
        ///     (popcount 1). Narrower types arrive already sign/zero-extended to int32 by the caller's
        ///     <c>EmitLoadIndirect</c>, so counting them as uint32 is correct (the extension bits are 0 for
        ///     a non-negative magnitude). uint64/int64 count via the 64-bit overload.
        /// </remarks>
        private static void EmitBitwiseCount(ILGenerator il, NPTypeCode type)
        {
            bool is64 = type == NPTypeCode.Int64 || type == NPTypeCode.UInt64;
            bool signed = type == NPTypeCode.SByte || type == NPTypeCode.Int16
                       || type == NPTypeCode.Int32 || type == NPTypeCode.Int64;

            if (is64)
            {
                if (signed)
                {
                    // (x ^ (x >> 63)) - (x >> 63), the arithmetic (signed) shift filling the sign.
                    var m = il.DeclareLocal(typeof(long));
                    il.Emit(OpCodes.Dup);
                    il.Emit(OpCodes.Ldc_I4_S, (sbyte)63);
                    il.Emit(OpCodes.Shr);            // signed >> = arithmetic
                    il.Emit(OpCodes.Stloc, m);
                    il.Emit(OpCodes.Ldloc, m);
                    il.Emit(OpCodes.Xor);
                    il.Emit(OpCodes.Ldloc, m);
                    il.Emit(OpCodes.Sub);
                }
                il.EmitCall(OpCodes.Call, s_popCountUInt64, null);  // (ulong)value on stack -> int32 count
            }
            else
            {
                if (signed)
                {
                    var m = il.DeclareLocal(typeof(int));
                    il.Emit(OpCodes.Dup);
                    il.Emit(OpCodes.Ldc_I4_S, (sbyte)31);
                    il.Emit(OpCodes.Shr);
                    il.Emit(OpCodes.Stloc, m);
                    il.Emit(OpCodes.Ldloc, m);
                    il.Emit(OpCodes.Xor);
                    il.Emit(OpCodes.Ldloc, m);
                    il.Emit(OpCodes.Sub);
                }
                il.EmitCall(OpCodes.Call, s_popCountUInt32, null);  // (uint)value on stack -> int32 count
            }
        }

        /// <summary>
        /// Emit call to Math.X method with appropriate overload.
        /// </summary>
        private static void EmitMathCall(ILGenerator il, string methodName, NPTypeCode type)
        {
            MethodInfo method;

            if (type == NPTypeCode.Single)
            {
                method = ScalarMethodCache.MathFn1(typeof(float), methodName);
            }
            else if (type == NPTypeCode.Double)
            {
                method = ScalarMethodCache.MathFn1(typeof(double), methodName);
            }
            else
            {
                // For integer types: convert to double, call Math.X(double), convert back.
                EmitConvertToDouble(il, type);
                method = ScalarMethodCache.MathFn1(typeof(double), methodName);
                il.EmitCall(OpCodes.Call, method, null);
                EmitConvertFromDouble(il, type);
                return;
            }

            il.EmitCall(OpCodes.Call, method, null);
        }

        /// <summary>
        /// Convert stack value to double.
        /// </summary>
        /// <param name="il">The IL stream.</param>
        /// <param name="from">The integer or float type of the value on the evaluation stack.</param>
        /// <remarks>A uint64 rounds ONCE, like NumPy's C cast (conv.r.un + conv.r8 round twice from 2^63 on under .NET 8).</remarks>
        private static void EmitConvertToDouble(ILGenerator il, NPTypeCode from)
        {
            if (from == NPTypeCode.Double)
                return;

            if (from == NPTypeCode.UInt64)
            {
                il.EmitCall(OpCodes.Call, CachedMethods.ConvertsUInt64ToDouble, null);
                return;
            }

            if (IsUnsigned(from))
                il.Emit(OpCodes.Conv_R_Un);
            il.Emit(OpCodes.Conv_R8);
        }

        /// <summary>
        /// Emit abs operation with optimized bitwise implementation for integers.
        /// For signed integers: abs(x) = (x ^ (x >> (bits-1))) - (x >> (bits-1))
        /// For unsigned integers: identity (already non-negative)
        /// For float/double: use Math.Abs/MathF.Abs (hardware-optimized)
        /// </summary>
        private static void EmitAbsCall(ILGenerator il, NPTypeCode type)
        {
            switch (type)
            {
                case NPTypeCode.Single:
                    // Use MathF.Abs for float - has hardware support
                    il.EmitCall(OpCodes.Call, CachedMethods.MathFAbsFloat, null);
                    break;

                case NPTypeCode.Double:
                    // Use Math.Abs for double - has hardware support
                    il.EmitCall(OpCodes.Call, CachedMethods.MathAbsDouble, null);
                    break;

                case NPTypeCode.Byte:
                case NPTypeCode.UInt16:
                case NPTypeCode.UInt32:
                case NPTypeCode.UInt64:
                case NPTypeCode.Char:
                case NPTypeCode.Boolean:
                    // Unsigned types are already non-negative - abs is identity
                    // Value is already on stack, nothing to do
                    break;

                case NPTypeCode.SByte:
                    // abs(x) = (x ^ (x >> 7)) - (x >> 7)
                    // Stack: x
                    {
                        var locSign = il.DeclareLocal(typeof(int));
                        il.Emit(OpCodes.Dup);           // x, x
                        il.Emit(OpCodes.Ldc_I4, 7);     // x, x, 7
                        il.Emit(OpCodes.Shr);           // x, (x >> 7) = sign extension (-1 or 0)
                        il.Emit(OpCodes.Stloc, locSign);// x            ; locSign = s
                        il.Emit(OpCodes.Ldloc, locSign);// x, s
                        il.Emit(OpCodes.Xor);           // x ^ s
                        il.Emit(OpCodes.Ldloc, locSign);// (x ^ s), s
                        il.Emit(OpCodes.Sub);           // (x ^ s) - s = abs(x)
                        il.Emit(OpCodes.Conv_I1);       // Ensure result fits in sbyte
                    }
                    break;

                case NPTypeCode.Int16:
                    // abs(x) = (x ^ (x >> 15)) - (x >> 15)
                    // Stack: x
                    {
                        var locSign = il.DeclareLocal(typeof(int));
                        il.Emit(OpCodes.Dup);           // x, x
                        il.Emit(OpCodes.Ldc_I4, 15);    // x, x, 15
                        il.Emit(OpCodes.Shr);           // x, (x >> 15) = sign extension (-1 or 0)
                        il.Emit(OpCodes.Stloc, locSign);// x            ; locSign = s
                        il.Emit(OpCodes.Ldloc, locSign);// x, s
                        il.Emit(OpCodes.Xor);           // x ^ s
                        il.Emit(OpCodes.Ldloc, locSign);// (x ^ s), s
                        il.Emit(OpCodes.Sub);           // (x ^ s) - s = abs(x)
                        il.Emit(OpCodes.Conv_I2);       // Ensure result fits in short
                    }
                    break;

                case NPTypeCode.Int32:
                    // abs(x) = (x ^ (x >> 31)) - (x >> 31)
                    // Stack: x
                    {
                        var locSign = il.DeclareLocal(typeof(int));
                        il.Emit(OpCodes.Dup);           // x, x
                        il.Emit(OpCodes.Ldc_I4, 31);    // x, x, 31
                        il.Emit(OpCodes.Shr);           // x, (x >> 31) = sign extension (-1 or 0)
                        il.Emit(OpCodes.Stloc, locSign);// x            ; locSign = s
                        il.Emit(OpCodes.Ldloc, locSign);// x, s
                        il.Emit(OpCodes.Xor);           // x ^ s
                        il.Emit(OpCodes.Ldloc, locSign);// (x ^ s), s
                        il.Emit(OpCodes.Sub);           // (x ^ s) - s = abs(x)
                    }
                    break;

                case NPTypeCode.Int64:
                    // abs(x) = (x ^ (x >> 63)) - (x >> 63)
                    // Stack: x (as int64)
                    {
                        var locSign = il.DeclareLocal(typeof(long));
                        il.Emit(OpCodes.Dup);           // x, x
                        il.Emit(OpCodes.Ldc_I4, 63);    // x, x, 63
                        il.Emit(OpCodes.Shr);           // x, (x >> 63) = sign extension (-1 or 0)
                        il.Emit(OpCodes.Stloc, locSign);// x            ; locSign = s
                        il.Emit(OpCodes.Ldloc, locSign);// x, s
                        il.Emit(OpCodes.Xor);           // x ^ s
                        il.Emit(OpCodes.Ldloc, locSign);// (x ^ s), s
                        il.Emit(OpCodes.Sub);           // (x ^ s) - s = abs(x)
                    }
                    break;

                case NPTypeCode.Half:
                    // Half.Abs - convert to double, call Math.Abs, convert back
                    {
                        il.EmitCall(OpCodes.Call, CachedMethods.HalfToDouble, null);
                        il.EmitCall(OpCodes.Call, CachedMethods.MathAbsDouble, null);
                        il.EmitCall(OpCodes.Call, CachedMethods.DoubleToHalf, null);
                    }
                    break;

                case NPTypeCode.Complex:
                    // Complex.Abs returns double magnitude
                    // Note: NumPy np.abs(complex) returns float64, but here we return Complex(magnitude, 0)
                    // since DirectILKernelGenerator unary ops preserve type. The type change should be handled at higher level.
                    {
                        // Stack has Complex value, call Complex.Abs (returns double)
                        il.EmitCall(OpCodes.Call, CachedMethods.ComplexAbs, null);
                        // Stack now has double (magnitude), create new Complex(magnitude, 0)
                        il.Emit(OpCodes.Ldc_R8, 0.0);
                        il.Emit(OpCodes.Newobj, CachedMethods.ComplexCtor);
                    }
                    break;

                default:
                    throw new NotSupportedException($"Abs not supported for type {type}");
            }
        }

        /// <summary>
        /// Emit 2^x calculation using Math.Pow(2, x).
        /// </summary>
        private static void EmitExp2Call(ILGenerator il, NPTypeCode type)
        {
            if (type == NPTypeCode.Single)
            {
                // 2^x for float32: widen the exponent to double, Pow(2, x), narrow back. Math.Pow
                // takes (base, exponent), so the exponent must be stashed in a local and pushed AFTER
                // the base — identical to the Double branch below, just wrapped in Conv_R8/Conv_R4.
                il.Emit(OpCodes.Conv_R8);            // [x_d]   (exponent widened to double)
                var locExp = il.DeclareLocal(typeof(double));
                il.Emit(OpCodes.Stloc, locExp);      // []      save exponent
                il.Emit(OpCodes.Ldc_R8, 2.0);        // [2.0]   base
                il.Emit(OpCodes.Ldloc, locExp);      // [2.0, x_d]  exponent
                il.EmitCall(OpCodes.Call, CachedMethods.MathPow, null);  // [2^x]
                il.Emit(OpCodes.Conv_R4);            // [(float)2^x]
            }
            else if (type == NPTypeCode.Double)
            {
                // For double: just call Pow
                var locExp = il.DeclareLocal(typeof(double));
                il.Emit(OpCodes.Stloc, locExp);  // Save exponent
                il.Emit(OpCodes.Ldc_R8, 2.0);
                il.Emit(OpCodes.Ldloc, locExp);
                il.EmitCall(OpCodes.Call, CachedMethods.MathPow, null);
            }
            else
            {
                // For integer types: convert to double, call Pow, convert back
                EmitConvertToDouble(il, type);
                var locExp = il.DeclareLocal(typeof(double));
                il.Emit(OpCodes.Stloc, locExp);  // Save exponent
                il.Emit(OpCodes.Ldc_R8, 2.0);
                il.Emit(OpCodes.Ldloc, locExp);
                il.EmitCall(OpCodes.Call, CachedMethods.MathPow, null);
                EmitConvertFromDouble(il, type);
            }
        }

        /// <summary>
        /// Emit subtraction of 1 from the value on stack.
        /// Used for expm1 = exp(x) - 1.
        /// </summary>
        private static void EmitSubtractOne(ILGenerator il, NPTypeCode type)
        {
            switch (type)
            {
                case NPTypeCode.Single:
                    il.Emit(OpCodes.Ldc_R4, 1.0f);
                    il.Emit(OpCodes.Sub);
                    break;
                case NPTypeCode.Double:
                    il.Emit(OpCodes.Ldc_R8, 1.0);
                    il.Emit(OpCodes.Sub);
                    break;
                default:
                    // For integer types, value is already double from math call
                    il.Emit(OpCodes.Ldc_R8, 1.0);
                    il.Emit(OpCodes.Sub);
                    break;
            }
        }

        /// <summary>
        /// Emit addition of 1 to the value on stack.
        /// Used for log1p = log(1 + x).
        /// </summary>
        private static void EmitAddOne(ILGenerator il, NPTypeCode type)
        {
            // Convert to appropriate float type first, then add 1
            if (type == NPTypeCode.Single)
            {
                il.Emit(OpCodes.Ldc_R4, 1.0f);
                il.Emit(OpCodes.Add);
            }
            else if (type == NPTypeCode.Double)
            {
                il.Emit(OpCodes.Ldc_R8, 1.0);
                il.Emit(OpCodes.Add);
            }
            else
            {
                // For integer types, convert to double first, then add 1
                // The conversion to double will happen in EmitMathCall
                EmitConvertToDouble(il, type);
                il.Emit(OpCodes.Ldc_R8, 1.0);
                il.Emit(OpCodes.Add);
            }
        }

        /// <summary>
        /// Emit sign operation with optimized bitwise implementation for integers.
        /// For signed integers: sign(x) = (x >> (bits-1)) | ((-x) >> (bits-1) &amp; 1)
        ///   This produces: -1 for negative, 0 for zero, 1 for positive
        /// For unsigned integers: sign(x) = (x != 0) ? 1 : 0
        /// For float/double: use Math.Sign/MathF.Sign with NaN handling
        /// NumPy: sign(NaN) returns NaN, but .NET Math.Sign throws ArithmeticException.
        /// </summary>
        private static void EmitSignCall(ILGenerator il, NPTypeCode type)
        {
            switch (type)
            {
                case NPTypeCode.Single:
                    {
                        // NumPy: sign(NaN) = NaN. .NET MathF.Sign(NaN) throws.
                        // Check for NaN first: if (float.IsNaN(x)) return x; else return MathF.Sign(x);
                        var lblNotNaN = il.DefineLabel();
                        var lblEnd = il.DefineLabel();

                        il.Emit(OpCodes.Dup);  // duplicate for NaN check
                        il.EmitCall(OpCodes.Call, CachedMethods.FloatIsNaN, null);
                        il.Emit(OpCodes.Brfalse, lblNotNaN);

                        // Is NaN - value is already on stack, jump to end
                        il.Emit(OpCodes.Br, lblEnd);

                        il.MarkLabel(lblNotNaN);
                        // Not NaN - call MathF.Sign
                        il.EmitCall(OpCodes.Call, CachedMethods.MathFSign, null);
                        il.Emit(OpCodes.Conv_R4);

                        il.MarkLabel(lblEnd);
                    }
                    break;

                case NPTypeCode.Double:
                    {
                        // NumPy: sign(NaN) = NaN. .NET Math.Sign(NaN) throws.
                        // Check for NaN first: if (double.IsNaN(x)) return x; else return Math.Sign(x);
                        var lblNotNaN = il.DefineLabel();
                        var lblEnd = il.DefineLabel();

                        il.Emit(OpCodes.Dup);  // duplicate for NaN check
                        il.EmitCall(OpCodes.Call, CachedMethods.DoubleIsNaN, null);
                        il.Emit(OpCodes.Brfalse, lblNotNaN);

                        // Is NaN - value is already on stack, jump to end
                        il.Emit(OpCodes.Br, lblEnd);

                        il.MarkLabel(lblNotNaN);
                        // Not NaN - call Math.Sign
                        il.EmitCall(OpCodes.Call, CachedMethods.MathSignDouble, null);
                        il.Emit(OpCodes.Conv_R8);

                        il.MarkLabel(lblEnd);
                    }
                    break;

                case NPTypeCode.Decimal:
                    {
                        // Decimal has its own Sign method that returns int
                        il.EmitCall(OpCodes.Call, CachedMethods.MathSignDecimal, null);
                        // Convert int to decimal
                        il.EmitCall(OpCodes.Call, CachedMethods.DecimalImplicitFromInt, null);
                    }
                    break;

                case NPTypeCode.Boolean:
                    // sign(true) = 1, sign(false) = 0 - value is already correct (0 or 1)
                    break;

                case NPTypeCode.Byte:
                case NPTypeCode.UInt16:
                case NPTypeCode.UInt32:
                case NPTypeCode.UInt64:
                case NPTypeCode.Char:
                    // For unsigned: sign(x) = (x != 0) ? 1 : 0
                    // Stack: x
                    il.Emit(OpCodes.Ldc_I4_0);      // x, 0
                    il.Emit(OpCodes.Cgt_Un);        // (x > 0) as 0 or 1
                    // Convert back to original type
                    EmitConvertFromInt(il, type);
                    break;

                case NPTypeCode.SByte:
                    // sign(x) = (x > 0) - (x < 0)
                    // Stack: x
                    {
                        var locX = il.DeclareLocal(typeof(int));
                        il.Emit(OpCodes.Stloc, locX);   // save x

                        // (x > 0) ? 1 : 0
                        il.Emit(OpCodes.Ldloc, locX);   // x
                        il.Emit(OpCodes.Ldc_I4_0);      // x, 0
                        il.Emit(OpCodes.Cgt);           // (x > 0) as 0 or 1

                        // (x < 0) ? 1 : 0
                        il.Emit(OpCodes.Ldloc, locX);   // (x>0), x
                        il.Emit(OpCodes.Ldc_I4_0);      // (x>0), x, 0
                        il.Emit(OpCodes.Clt);           // (x>0), (x<0)

                        // result = (x > 0) - (x < 0)
                        il.Emit(OpCodes.Sub);           // (x>0) - (x<0) = -1, 0, or 1
                        il.Emit(OpCodes.Conv_I1);       // Convert to sbyte
                    }
                    break;

                case NPTypeCode.Int16:
                    // sign(x) = (x >> 15) | ((int)(-x) >> 31 & 1)
                    // Simplified: (x > 0) - (x < 0)
                    // Stack: x
                    {
                        var locX = il.DeclareLocal(typeof(int));
                        il.Emit(OpCodes.Stloc, locX);   // save x

                        // (x > 0) ? 1 : 0
                        il.Emit(OpCodes.Ldloc, locX);   // x
                        il.Emit(OpCodes.Ldc_I4_0);      // x, 0
                        il.Emit(OpCodes.Cgt);           // (x > 0) as 0 or 1

                        // (x < 0) ? 1 : 0
                        il.Emit(OpCodes.Ldloc, locX);   // (x>0), x
                        il.Emit(OpCodes.Ldc_I4_0);      // (x>0), x, 0
                        il.Emit(OpCodes.Clt);           // (x>0), (x<0)

                        // result = (x > 0) - (x < 0)
                        il.Emit(OpCodes.Sub);           // (x>0) - (x<0) = -1, 0, or 1
                        il.Emit(OpCodes.Conv_I2);       // Convert to short
                    }
                    break;

                case NPTypeCode.Int32:
                    // sign(x) = (x > 0) - (x < 0)
                    // Stack: x
                    {
                        var locX = il.DeclareLocal(typeof(int));
                        il.Emit(OpCodes.Stloc, locX);   // save x

                        // (x > 0) ? 1 : 0
                        il.Emit(OpCodes.Ldloc, locX);   // x
                        il.Emit(OpCodes.Ldc_I4_0);      // x, 0
                        il.Emit(OpCodes.Cgt);           // (x > 0) as 0 or 1

                        // (x < 0) ? 1 : 0
                        il.Emit(OpCodes.Ldloc, locX);   // (x>0), x
                        il.Emit(OpCodes.Ldc_I4_0);      // (x>0), x, 0
                        il.Emit(OpCodes.Clt);           // (x>0), (x<0)

                        // result = (x > 0) - (x < 0)
                        il.Emit(OpCodes.Sub);           // (x>0) - (x<0) = -1, 0, or 1
                    }
                    break;

                case NPTypeCode.Int64:
                    // sign(x) = (x > 0) - (x < 0)
                    // Stack: x (as int64)
                    {
                        var locX = il.DeclareLocal(typeof(long));
                        il.Emit(OpCodes.Stloc, locX);   // save x

                        // (x > 0L) ? 1 : 0
                        il.Emit(OpCodes.Ldloc, locX);   // x
                        il.Emit(OpCodes.Ldc_I8, 0L);    // x, 0L
                        il.Emit(OpCodes.Cgt);           // (x > 0) as 0 or 1

                        // (x < 0L) ? 1 : 0
                        il.Emit(OpCodes.Ldloc, locX);   // (x>0), x
                        il.Emit(OpCodes.Ldc_I8, 0L);    // (x>0), x, 0L
                        il.Emit(OpCodes.Clt);           // (x>0), (x<0)

                        // result = (x > 0) - (x < 0), then convert to long
                        il.Emit(OpCodes.Sub);           // (x>0) - (x<0) = -1, 0, or 1 (as int32)
                        il.Emit(OpCodes.Conv_I8);       // Convert to long
                    }
                    break;

                case NPTypeCode.Half:
                    {
                        // NumPy: sign(NaN) = NaN. Half.IsNaN check.
                        var lblNotNaN = il.DefineLabel();
                        var lblEnd = il.DefineLabel();

                        // Store Half value
                        var locX = il.DeclareLocal(typeof(Half));
                        il.Emit(OpCodes.Stloc, locX);

                        // Check for NaN
                        il.Emit(OpCodes.Ldloc, locX);
                        il.EmitCall(OpCodes.Call, CachedMethods.HalfIsNaN, null);
                        il.Emit(OpCodes.Brfalse, lblNotNaN);

                        // Is NaN - return NaN
                        il.EmitCall(OpCodes.Call, CachedMethods.HalfNaN, null);
                        il.Emit(OpCodes.Br, lblEnd);

                        il.MarkLabel(lblNotNaN);
                        // Convert to double, call Math.Sign, convert back to Half
                        il.Emit(OpCodes.Ldloc, locX);
                        il.EmitCall(OpCodes.Call, CachedMethods.HalfToDouble, null);
                        il.EmitCall(OpCodes.Call, CachedMethods.MathSignDouble, null);
                        il.Emit(OpCodes.Conv_R8);
                        il.EmitCall(OpCodes.Call, CachedMethods.DoubleToHalf, null);

                        il.MarkLabel(lblEnd);
                    }
                    break;

                case NPTypeCode.Complex:
                    // NumPy sign(z):
                    //   |z| == 0            → 0+0j
                    //   |z| finite, nonzero → z / |z|                         (unit vector)
                    //   |z| infinite:
                    //     both components infinite → nan+nanj                 (indeterminate direction)
                    //     only real infinite       → CopySign(1, z.R) + 0j    (pure-real unit)
                    //     only imag infinite       → 0 + CopySign(1, z.I)·j   (pure-imag unit)
                    //   any NaN in z        → nan+nanj                        (falls naturally out of z/|z|
                    //                                                          because |nan|=nan propagates)
                    //
                    // B26: the prior impl used `z / |z|` unconditionally, which for |z|=inf
                    // (single-component infinite) produced `inf/inf = nan+nanj` instead of
                    // the unit vector. Now we branch on isinf(|z|) and handle per-component.
                    {
                        var locZ = il.DeclareLocal(typeof(System.Numerics.Complex));
                        var locMag = il.DeclareLocal(typeof(double));
                        var locR = il.DeclareLocal(typeof(double));
                        var locI = il.DeclareLocal(typeof(double));
                        var lblNonZero = il.DefineLabel();
                        var lblMagNotNaN = il.DefineLabel();
                        var lblFiniteMag = il.DefineLabel();
                        var lblBothInf = il.DefineLabel();
                        var lblImagInf = il.DefineLabel();
                        var lblEnd = il.DefineLabel();
                        // NumPy sign(z) with a NaN component (no infinity) is (+NaN, +NaN) — a CANONICAL
                        // positive NaN, NOT z/|z| (which would propagate each component's own NaN sign).
                        // MSVC's NPY_NAN is positive; .NET double.NaN is 0xfff8. Match NumPy 2.4.2 bytes.
                        double signPosNaN = BitConverter.Int64BitsToDouble(unchecked((long)0x7FF8000000000000L));

                        il.Emit(OpCodes.Stloc, locZ);

                        // Compute |z|
                        il.Emit(OpCodes.Ldloc, locZ);
                        il.EmitCall(OpCodes.Call, CachedMethods.ComplexAbs, null);
                        il.Emit(OpCodes.Stloc, locMag);

                        // Check if magnitude is zero → return Zero
                        il.Emit(OpCodes.Ldloc, locMag);
                        il.Emit(OpCodes.Ldc_R8, 0.0);
                        il.Emit(OpCodes.Bne_Un, lblNonZero);
                        il.Emit(OpCodes.Ldsfld, CachedMethods.ComplexZero);
                        il.Emit(OpCodes.Br, lblEnd);

                        il.MarkLabel(lblNonZero);
                        // NaN magnitude (a NaN component, no infinity) → (+NaN, +NaN), matching NumPy
                        // (the canonical positive NaN — not the component-wise z/|z| that would keep a
                        // -NaN input's sign). |z| is NaN here because NDComplexMath.Abs returns +NaN.
                        il.Emit(OpCodes.Ldloc, locMag);
                        il.EmitCall(OpCodes.Call, CachedMethods.DoubleIsNaN, null);
                        il.Emit(OpCodes.Brfalse, lblMagNotNaN);
                        il.Emit(OpCodes.Ldc_R8, signPosNaN);
                        il.Emit(OpCodes.Ldc_R8, signPosNaN);
                        il.Emit(OpCodes.Newobj, CachedMethods.ComplexCtor);
                        il.Emit(OpCodes.Br, lblEnd);

                        il.MarkLabel(lblMagNotNaN);
                        // Check if magnitude is finite → fall through to z/|z|
                        il.Emit(OpCodes.Ldloc, locMag);
                        il.EmitCall(OpCodes.Call, CachedMethods.DoubleIsInfinity, null);
                        il.Emit(OpCodes.Brfalse, lblFiniteMag);

                        // Infinite magnitude — extract components to locals
                        il.Emit(OpCodes.Ldloca, locZ);
                        il.EmitCall(OpCodes.Call, CachedMethods.ComplexGetReal, null);
                        il.Emit(OpCodes.Stloc, locR);
                        il.Emit(OpCodes.Ldloca, locZ);
                        il.EmitCall(OpCodes.Call, CachedMethods.ComplexGetImaginary, null);
                        il.Emit(OpCodes.Stloc, locI);

                        // if (isinf(r) && isinf(i)) return nan+nanj
                        il.Emit(OpCodes.Ldloc, locR);
                        il.EmitCall(OpCodes.Call, CachedMethods.DoubleIsInfinity, null);
                        il.Emit(OpCodes.Ldloc, locI);
                        il.EmitCall(OpCodes.Call, CachedMethods.DoubleIsInfinity, null);
                        il.Emit(OpCodes.And);
                        il.Emit(OpCodes.Brfalse, lblBothInf);      // branch if NOT both-inf
                        // both components infinite → (+NaN, +NaN) — NumPy's positive NPY_NAN, not .NET's 0xfff8
                        il.Emit(OpCodes.Ldc_R8, signPosNaN);
                        il.Emit(OpCodes.Ldc_R8, signPosNaN);
                        il.Emit(OpCodes.Newobj, CachedMethods.ComplexCtor);
                        il.Emit(OpCodes.Br, lblEnd);

                        il.MarkLabel(lblBothInf);
                        // Exactly one component is infinite. Check which.
                        il.Emit(OpCodes.Ldloc, locR);
                        il.EmitCall(OpCodes.Call, CachedMethods.DoubleIsInfinity, null);
                        il.Emit(OpCodes.Brfalse, lblImagInf);
                        // Real is infinite → (CopySign(1, r), 0)
                        il.Emit(OpCodes.Ldc_R8, 1.0);
                        il.Emit(OpCodes.Ldloc, locR);
                        il.EmitCall(OpCodes.Call, CachedMethods.MathCopySign, null);
                        il.Emit(OpCodes.Ldc_R8, 0.0);
                        il.Emit(OpCodes.Newobj, CachedMethods.ComplexCtor);
                        il.Emit(OpCodes.Br, lblEnd);

                        il.MarkLabel(lblImagInf);
                        // Imag is infinite → (0, CopySign(1, i))
                        il.Emit(OpCodes.Ldc_R8, 0.0);
                        il.Emit(OpCodes.Ldc_R8, 1.0);
                        il.Emit(OpCodes.Ldloc, locI);
                        il.EmitCall(OpCodes.Call, CachedMethods.MathCopySign, null);
                        il.Emit(OpCodes.Newobj, CachedMethods.ComplexCtor);
                        il.Emit(OpCodes.Br, lblEnd);

                        il.MarkLabel(lblFiniteMag);
                        // Normal case: z / |z|. Complex.op_Division(Complex, double) handles
                        // NaN-in-z naturally by propagating NaN through component-wise divide.
                        il.Emit(OpCodes.Ldloc, locZ);
                        il.Emit(OpCodes.Ldloc, locMag);
                        il.EmitCall(OpCodes.Call, CachedMethods.ComplexDivisionByDouble, null);

                        il.MarkLabel(lblEnd);
                    }
                    break;

                default:
                    throw new NotSupportedException($"Sign not supported for type {type}");
            }
        }

        /// <summary>
        /// Convert int on stack to target type.
        /// </summary>
        private static void EmitConvertFromInt(ILGenerator il, NPTypeCode to)
        {
            switch (to)
            {
                case NPTypeCode.Boolean:
                    il.Emit(OpCodes.Ldc_I4_0);
                    il.Emit(OpCodes.Cgt_Un);
                    break;
                case NPTypeCode.Byte:
                    il.Emit(OpCodes.Conv_U1);
                    break;
                case NPTypeCode.SByte:
                    il.Emit(OpCodes.Conv_I1);
                    break;
                case NPTypeCode.Int16:
                    il.Emit(OpCodes.Conv_I2);
                    break;
                case NPTypeCode.UInt16:
                case NPTypeCode.Char:
                    il.Emit(OpCodes.Conv_U2);
                    break;
                case NPTypeCode.Int32:
                    // Already int, no conversion needed
                    break;
                case NPTypeCode.UInt32:
                    il.Emit(OpCodes.Conv_U4);
                    break;
                case NPTypeCode.Int64:
                    il.Emit(OpCodes.Conv_I8);
                    break;
                case NPTypeCode.UInt64:
                    il.Emit(OpCodes.Conv_U8);
                    break;
                case NPTypeCode.Single:
                    il.Emit(OpCodes.Conv_R4);
                    break;
                case NPTypeCode.Double:
                    il.Emit(OpCodes.Conv_R8);
                    break;
                case NPTypeCode.Half:
                    // int -> double -> Half
                    il.Emit(OpCodes.Conv_R8);
                    il.EmitCall(OpCodes.Call, CachedMethods.DoubleToHalf, null);
                    break;
                case NPTypeCode.Decimal:
                    // int -> decimal via implicit cast
                    il.EmitCall(OpCodes.Call, CachedMethods.DecimalImplicitFromInt, null);
                    break;
                case NPTypeCode.Complex:
                    // int -> double -> Complex(real, 0)
                    il.Emit(OpCodes.Conv_R8);
                    il.Emit(OpCodes.Ldc_R8, 0.0);
                    il.Emit(OpCodes.Newobj, CachedMethods.ComplexCtor);
                    break;
                default:
                    throw new NotSupportedException($"Conversion from int to {to} not supported");
            }
        }

        /// <summary>
        /// Emit reciprocal (1/x) calculation.
        /// For float/double: divide 1 by value.
        /// For integer types: convert to double, compute reciprocal, convert back (result is 0 for |x| > 1).
        /// </summary>
        private static void EmitReciprocalCall(ILGenerator il, NPTypeCode type)
        {
            if (type == NPTypeCode.Single)
            {
                // 1.0f / x
                var locX = il.DeclareLocal(typeof(float));
                il.Emit(OpCodes.Stloc, locX);
                il.Emit(OpCodes.Ldc_R4, 1.0f);
                il.Emit(OpCodes.Ldloc, locX);
                il.Emit(OpCodes.Div);
            }
            else if (type == NPTypeCode.Double)
            {
                // 1.0 / x
                var locX = il.DeclareLocal(typeof(double));
                il.Emit(OpCodes.Stloc, locX);
                il.Emit(OpCodes.Ldc_R8, 1.0);
                il.Emit(OpCodes.Ldloc, locX);
                il.Emit(OpCodes.Div);
            }
            else
            {
                // For integer types: convert to double, compute 1/x, convert back
                // Note: This will give 0 for any |x| > 1 (integer truncation)
                EmitConvertToDouble(il, type);
                var locX = il.DeclareLocal(typeof(double));
                il.Emit(OpCodes.Stloc, locX);
                il.Emit(OpCodes.Ldc_R8, 1.0);
                il.Emit(OpCodes.Ldloc, locX);
                il.Emit(OpCodes.Div);
                EmitConvertFromDouble(il, type);
            }
        }

        /// <summary>
        /// Emit degrees to radians conversion: x * (π/180).
        /// </summary>
        private static void EmitDeg2RadCall(ILGenerator il, NPTypeCode type)
        {
            // NumPy's DEG2RAD, evaluated at the operand's precision — see EmitRad2DegCall. (Here the
            // float32 quotient and the rounded double quotient agree bit-for-bit, but spelling it
            // NumPy's way keeps the two directions consistent.)
            const double Deg2RadFactor = Math.PI / 180.0;
            const float Deg2RadFactorF = (float)Math.PI / 180.0f;

            if (type == NPTypeCode.Single)
            {
                il.Emit(OpCodes.Ldc_R4, Deg2RadFactorF);
                il.Emit(OpCodes.Mul);
            }
            else if (type == NPTypeCode.Double)
            {
                il.Emit(OpCodes.Ldc_R8, Deg2RadFactor);
                il.Emit(OpCodes.Mul);
            }
            else
            {
                // For integer types: convert to double, multiply, convert back
                EmitConvertToDouble(il, type);
                il.Emit(OpCodes.Ldc_R8, Deg2RadFactor);
                il.Emit(OpCodes.Mul);
                EmitConvertFromDouble(il, type);
            }
        }

        /// <summary>
        /// Emit radians to degrees conversion: x * (180/π).
        /// </summary>
        private static void EmitRad2DegCall(ILGenerator il, NPTypeCode type)
        {
            // NumPy's RAD2DEG is (180/PI) evaluated AT THE OPERAND'S PRECISION
            // (npy_math_internal.h.src: `#define RAD2DEG (NPY__FP_SFX(180.0)/NPY__FP_SFX(NPY_PI))`,
            // so the float32 loop divides two float32 constants). Rounding the DOUBLE quotient to
            // float instead gives 0x42652ee1 where NumPy has 0x42652ee0 — one ULP low in the factor,
            // which shifted 79% of all float32 rad2deg results by 1-2 ULP. Deg2Rad happens to round
            // to the same float either way, but is written the same way here so the pair cannot
            // drift apart again.
            const double Rad2DegFactor = 180.0 / Math.PI;
            const float Rad2DegFactorF = 180.0f / (float)Math.PI;

            if (type == NPTypeCode.Single)
            {
                il.Emit(OpCodes.Ldc_R4, Rad2DegFactorF);
                il.Emit(OpCodes.Mul);
            }
            else if (type == NPTypeCode.Double)
            {
                il.Emit(OpCodes.Ldc_R8, Rad2DegFactor);
                il.Emit(OpCodes.Mul);
            }
            else
            {
                // For integer types: convert to double, multiply, convert back
                EmitConvertToDouble(il, type);
                il.Emit(OpCodes.Ldc_R8, Rad2DegFactor);
                il.Emit(OpCodes.Mul);
                EmitConvertFromDouble(il, type);
            }
        }

        #endregion
    }
}
