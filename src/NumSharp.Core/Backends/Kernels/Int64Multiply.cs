using System;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace NumSharp.Backends.Kernels;

/// <summary>Signed and unsigned products have the same low 64 bits.</summary>
internal static unsafe class Int64Multiply
{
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

#if NET8_0
    internal static MixedTypeKernel Kernel(ExecutionPath path) => path switch
    {
        ExecutionPath.SimdFull => (a, b, dst, _, _, _, _, n) => Pairs((ulong*)a, (ulong*)b, (ulong*)dst, n),
        ExecutionPath.SimdScalarLeft => (a, b, dst, _, _, _, _, n) => Scale((ulong*)b, (ulong*)a, (ulong*)dst, n),
        ExecutionPath.SimdScalarRight => (a, b, dst, _, _, _, _, n) => Scale((ulong*)a, (ulong*)b, (ulong*)dst, n),
        _ => throw new NotSupportedException()
    };

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Pairs(ulong* a, ulong* b, ulong* dst, long n)
    {
        long i = 0;
        for (; i <= n - 4; i += 4)
            Low(Vector256.Load(a + i), Vector256.Load(b + i)).Store(dst + i);
        for (; i < n; i++) dst[i] = unchecked(a[i] * b[i]);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Scale(ulong* a, ulong* scalar, ulong* dst, long n)
    {
        if (n == 0) return;
        ulong factor = *scalar;
        var scale = Vector256.Create(factor);
        long i = 0;
        if (factor == 2)
            for (; i <= n - 4; i += 4)
            {
                var x = Vector256.Load(a + i);
                (x + x).Store(dst + i);
            }
        else
            for (; i <= n - 4; i += 4)
                Low(Vector256.Load(a + i), scale).Store(dst + i);
        for (; i < n; i++) dst[i] = unchecked(a[i] * factor);
    }
#endif
}
