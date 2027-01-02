using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace NumSharp.Backends.Kernels;

/// <summary>Dense complex arithmetic on interleaved real and imaginary lanes.</summary>
internal static unsafe class ComplexArithmetic
{
    private readonly struct Add { }
    private readonly struct Subtract { }
    private readonly struct Multiply { }

    internal static MixedTypeKernel Create(BinaryOp op, ExecutionPath path, MixedTypeKernel scalar)
        => op switch
        {
            BinaryOp.Add => Select<Add>(path, scalar),
            BinaryOp.Subtract => Select<Subtract>(path, scalar),
            BinaryOp.Multiply => Select<Multiply>(path, scalar),
            _ => throw new NotSupportedException()
        };

    private static MixedTypeKernel Select<T>(ExecutionPath path, MixedTypeKernel scalar) where T : struct
    {
        bool left = path == ExecutionPath.SimdScalarLeft;
        bool right = path == ExecutionPath.SimdScalarRight;
        return (a, b, dst, sa, sb, dims, rank, n) =>
        {
            long i = n >= 16 ? Prefix<T>((double*)a, (double*)b, (double*)dst, left, right, n) : 0;
            if (i < n)
                scalar((Complex*)a + (left ? 0 : i), (Complex*)b + (right ? 0 : i),
                    (Complex*)dst + i, sa, sb, dims, rank, n - i);
        };
    }

    // Preserve the scalar loop's NaN payload and sign selection. Return
    // before storing the first ambiguous block, including for in-place
    // aliases. A size-one broadcast always reads exactly two doubles.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static long Prefix<T>(double* a, double* b, double* dst, bool left, bool right, long n) where T : struct
    {
        long i = 0;
        var x = left ? Vector256.Create(Vector128.Load(a), Vector128.Load(a)) : default;
        var y = right ? Vector256.Create(Vector128.Load(b), Vector128.Load(b)) : default;
        if (Avx512F.IsSupported)
        {
            var a4 = Vector512.Create(x, x);
            var b4 = Vector512.Create(y, y);
            for (; i <= n - 4; i += 4)
            {
                var u = left ? a4 : Vector512.Load(a + 2 * i);
                var v = right ? b4 : Vector512.Load(b + 2 * i);
                // simd_cmul_f64 rounds the imaginary products first and
                // fuses the real products with alternating subtract/add.
                var z = typeof(T) == typeof(Add) ? u + v : typeof(T) == typeof(Subtract) ? u - v :
                    Avx512F.FusedMultiplyAddSubtract(Avx512F.DuplicateEvenIndexed(u), v,
                        Avx512F.Permute4x64(u, 0xf5) * Avx512F.Permute4x64(v, 0xb1));
                if (!Vector512.EqualsAll(z, z)) return i;
                z.Store(dst + 2 * i);
            }
        }
        else if (typeof(T) == typeof(Multiply) && right)
        {
            // NumPy's contiguous array times scalar loop pairs two vectors.
            // Check both before storing either: the original one-vector loop
            // below must see untouched inputs at a NaN, even for out=a.
            for (; i <= n - 4; i += 4)
            {
                var p = PolyLaneOps.CMul(Vector256.Load(a + 2 * i), y);
                var q = PolyLaneOps.CMul(Vector256.Load(a + 2 * i + 4), y);
                if (Avx.MoveMask(Avx.CompareUnordered(p, q)) != 0) break;
                p.Store(dst + 2 * i);
                q.Store(dst + 2 * i + 4);
            }
        }
        for (; i <= n - 2; i += 2)
        {
            var u = left ? x : Vector256.Load(a + 2 * i);
            var v = right ? y : Vector256.Load(b + 2 * i);
            var z = typeof(T) == typeof(Add) ? u + v : typeof(T) == typeof(Subtract) ? u - v :
                PolyLaneOps.CMul(u, v);
            if (!Vector256.EqualsAll(z, z)) return i;
            z.Store(dst + 2 * i);
        }
        return i;
    }
}
