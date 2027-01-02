using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace NumSharp.Backends.Kernels;

/// <summary>Signed and unsigned products have the same low 64 bits.</summary>
internal static class Int64Multiply
{
#if NET8_0
    // SSE2 multiplies the even 32-bit lanes. Only the low product and the
    // two cross products contribute to the low 64 bits of each result.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector128<ulong> Low(Vector128<ulong> a, Vector128<ulong> b)
    {
        // On .NET 8 the JIT can fold a widening multiply by a broadcast
        // 64-bit one to the full other operand. Mask off its high word here,
        // since the cross products already account for that word.
        var mask = Vector128.Create((ulong)uint.MaxValue);
        var low = Sse2.Multiply((a & mask).AsUInt32(), (b & mask).AsUInt32());
        var cross = Sse2.Multiply(Sse2.ShiftRightLogical(a, 32).AsUInt32(), b.AsUInt32())
                  + Sse2.Multiply(a.AsUInt32(), Sse2.ShiftRightLogical(b, 32).AsUInt32());
        return low + Sse2.ShiftLeftLogical(cross, 32);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector128<long> Low(Vector128<long> a, Vector128<long> b)
        => Low(a.AsUInt64(), b.AsUInt64()).AsInt64();
#endif

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector256<ulong> Low(Vector256<ulong> a, Vector256<ulong> b)
    {
#if NET8_0
        if (Avx2.IsSupported && !Avx512DQ.VL.IsSupported)
        {
            // (a0 + 2^32 a1)(b0 + 2^32 b1) mod 2^64. The a1 b1
            // term vanishes. VPMULUDQ reads the even dwords only.
            // The .NET 8 JIT extracts the four lanes for the generic
            // right shift. Request VPSRLQ directly on this AVX2 path.
            var highA = Avx2.ShiftRightLogical(a, 32);
            var highB = Avx2.ShiftRightLogical(b, 32);
            var low = Avx2.Multiply(a.AsUInt32(), b.AsUInt32());
            var cross = Avx2.Multiply(highA.AsUInt32(), b.AsUInt32())
                      + Avx2.Multiply(a.AsUInt32(), highB.AsUInt32());
            return low + (cross << 32);
        }
#endif
        return a * b;
    }

    /// <summary><see cref="Low(Vector256{ulong}, Vector256{ulong})"/> for signed numbers.</summary>
    /// <param name="a">The left factors.</param>
    /// <param name="b">The right factors.</param>
    /// <returns>The products modulo 2^64.</returns>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector256<long> Low(Vector256<long> a, Vector256<long> b) => Low(a.AsUInt64(), b.AsUInt64()).AsInt64();
}
