using System.Reflection.Emit;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace NumSharp.Backends.Kernels;

public static partial class DirectILKernelGenerator
{
    // The number of inputs is determined by the complete widening operation.
    // AVX-512 converts eight dwords directly. AVX2 + FMA processes two groups
    // of four, including when the runtime prefers narrow integer vectors.
    private static DenseIntegerPlan Division32Plan(NPTypeCode type)
    {
        if (VectorBits == 0) return default;
        if (Avx512F.IsSupported) return new(256, nameof(Divide32Wide));
        if (Avx2.IsSupported && Fma.IsSupported)
            return new(256, type == NPTypeCode.Int32 ? nameof(Divide32Signed) : nameof(Divide32Unsigned), Split: true);
        if (Sse2.IsSupported) return new(128, nameof(Divide32X86));
        // Keep the generated scalar loop on Arm64. Its integer divide
        // needs no conversions to and from double.
        return default;
    }

    private static void EmitDWordDivision(ILGenerator il, MixedTypeKernelKey key, VectorLane lane, DenseIntegerPlan plan)
    {
        var divide = GetHelper(plan.Divider!);
        bool signed = key.ResultType == NPTypeCode.Int32;
        var mod = key.Op == BinaryOp.Mod ? OpCodes.Ldc_I4_1 : OpCodes.Ldc_I4_0;
        if (!plan.Split)
        {
            il.Emit(signed ? OpCodes.Ldc_I4_1 : OpCodes.Ldc_I4_0);
            il.Emit(mod);
            il.EmitCall(OpCodes.Call, divide, null);
            return;
        }

        if (!signed)
        {
            // The unpack and shuffle operate within 128-bit lanes, so the
            // unsigned primitive consumes both halves in their original order.
            il.Emit(mod);
            il.EmitCall(OpCodes.Call, divide, null);
            return;
        }

        // Each conversion consumes half an input vector. Keep the loads,
        // stores and loop stride at full width even with four double lanes.
        var a = il.DeclareLocal(lane.Register);
        var b = il.DeclareLocal(lane.Register);
        il.Emit(OpCodes.Stloc, b);
        il.Emit(OpCodes.Stloc, a);

        void DivideHalf(bool lower)
        {
            var half = lower ? VectorMethodCache.GetLower(lane.Bits, lane.Element)
                             : VectorMethodCache.GetUpper(lane.Bits, lane.Element);
            il.Emit(OpCodes.Ldloc, a);
            il.EmitCall(OpCodes.Call, half, null);
            il.Emit(OpCodes.Ldloc, b);
            il.EmitCall(OpCodes.Call, half, null);
            il.Emit(mod);
            il.EmitCall(OpCodes.Call, divide, null);
        }

        DivideHalf(lower: true);
        DivideHalf(lower: false);
        il.EmitCall(OpCodes.Call, VectorMethodCache.CreateFromHalves(lane.Bits, lane.Element), null);
    }

    // Every int32/uint32 is exact in binary64. A non-integral quotient has
    // distance >= 1/abs(y) from an integer, more than its division rounding
    // error. Correct the truncated quotient on SSE2, or floor it directly.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<int> Divide32X86(Vector128<int> x, Vector128<int> y, bool signed, bool mod)
    {
        var zero = Vector128<int>.Zero;
        var one = Vector128<int>.One;
        var invalid = Vector128.Equals(y, zero);
        // MIN / -1 wraps to MIN with zero remainder. Dividing MIN by +1
        // gives both answers without an out-of-range floating conversion.
        var replace = invalid;
        if (signed)
            replace |= Vector128.Equals(x, Vector128.Create(int.MinValue)) & Vector128.Equals(y, Vector128.Create(-1));
        y = Vector128.ConditionalSelect(replace, one, y);

        var a = x;
        var b = y;
        // Before AVX-512 cvttpd2dq returns signed dwords. A uint quotient
        // only exceeds that range at divisor one. Pass those lanes through.
        var identity = zero;
        if (!signed)
        {
            identity = Vector128.Equals(y, one);
            var bias = Vector128.Create(int.MinValue);
            a = Vector128.AndNot(x, identity) ^ bias;
            b ^= bias;
        }

        Vector128<int> q;
        if (Avx.IsSupported)
        {
            var lhs = Avx.ConvertToVector256Double(a);
            var rhs = Avx.ConvertToVector256Double(b);
            if (!signed)
            {
                var bias = Vector256.Create(2147483648d);
                lhs += bias;
                rhs += bias;
            }
            var quotient = lhs / rhs;
            if (signed) quotient = Avx.Floor(quotient);
            q = Avx.ConvertToVector128Int32WithTruncation(quotient);
        }
        else
        {
            var lo = DividePair(a, b, signed);
            var hi = DividePair(Sse2.Shuffle(a, 0x4e), Sse2.Shuffle(b, 0x4e), signed);
            q = Sse2.UnpackLow(lo.AsInt64(), hi.AsInt64()).AsInt32();
        }
        if (!signed)
            q |= x & identity;

        // A truncated, inexact quotient with opposite signs needs one
        // step towards minus infinity. Its remainder increases by y.
        Vector128<int> result;
        if (signed && !Avx.IsSupported && !Sse41.IsSupported)
        {
            var r = x - q * y;
            var down = Vector128.AndNot(Vector128.LessThan(x ^ y, zero), Vector128.Equals(r, zero));
            result = mod ? r + (down & y) : q + down;
        }
        else
            result = mod ? x - q * y : q;
        return Vector128.AndNot(result, invalid);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<int> DividePair(Vector128<int> x, Vector128<int> y, bool signed)
    {
        var a = Sse2.ConvertToVector128Double(x);
        var b = Sse2.ConvertToVector128Double(y);
        if (!signed)
        {
            var bias = Vector128.Create(2147483648d);
            a += bias;
            b += bias;
        }
        var q = a / b;
        if (signed && Sse41.IsSupported) q = Sse41.Floor(q);
        return Sse2.ConvertToVector128Int32WithTruncation(q);
    }

    // AVX2 has no unsigned dword-to-double instruction. Interleave each
    // input with the high word of DivisionOffset. The biased doubles have
    // unit spacing and their low words hold the original UInt32 values.
    // Unpack and shuffle are lane-local, so the two groups return in order.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<int> Divide32Unsigned(Vector256<int> a, Vector256<int> b, bool mod)
    {
        var high = Vector256.Create((int)(DivisionBias >> 32));
        var lo = DivideBiased(Avx2.UnpackLow(a, high), Avx2.UnpackLow(b, high), mod);
        var hi = DivideBiased(Avx2.UnpackHigh(a, high), Avx2.UnpackHigh(b, high), mod);
        // Select low dwords 0 and 2 of each half without a cross-lane permute.
        var result = Avx.Shuffle(lo.AsSingle(), hi.AsSingle(), 0x88).AsInt32();
        return Vector256.AndNot(result, Vector256.Equals(b, Vector256<int>.Zero));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<double> DivideBiased(Vector256<int> a, Vector256<int> b, bool mod)
    {
        var offset = Vector256.Create(DivisionOffset);
        var x = a.AsDouble();
        var y = b.AsDouble() - offset;
        var q = Avx.Floor((x - offset) / y);
        // Keep the bias in the result. Both q and x - q*y fit in a dword.
        return mod ? Fma.MultiplyAddNegated(q, y, x) : q + offset;
    }

    // The x86 truncating conversions in both helpers return the indefinite
    // integer (int.MinValue) for MIN / -1, exactly the required wrap. Compute
    // the remainder in double before converting and clear zero-divisor lanes.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<int> Divide32Signed(Vector128<int> a, Vector128<int> b, bool mod)
    {
        var x = Avx.ConvertToVector256Double(a);
        var y = Avx.ConvertToVector256Double(b);
        var q = Avx.Floor(x / y);
        var value = mod ? Fma.MultiplyAddNegated(q, y, x) : q;
        var result = Avx.ConvertToVector128Int32WithTruncation(value);
        return Vector128.AndNot(result, Vector128.Equals(b, Vector128<int>.Zero));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<int> Divide32Wide(Vector256<int> a, Vector256<int> b, bool signed, bool mod)
    {
        var x = signed ? Avx512F.ConvertToVector512Double(a) : Avx512F.ConvertToVector512Double(a.AsUInt32());
        var y = signed ? Avx512F.ConvertToVector512Double(b) : Avx512F.ConvertToVector512Double(b.AsUInt32());
        var q = Avx512F.RoundScale(x / y, 1);
        var value = mod ? Avx512F.FusedMultiplyAddNegated(q, y, x) : q;
        var result = signed ? Avx512F.ConvertToVector256Int32WithTruncation(value)
            : Avx512F.ConvertToVector256UInt32WithTruncation(value).AsInt32();
        return Vector256.AndNot(result, Vector256.Equals(b, Vector256<int>.Zero));
    }
}
