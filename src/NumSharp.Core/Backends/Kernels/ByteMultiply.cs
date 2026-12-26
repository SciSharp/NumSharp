using System;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace NumSharp.Backends.Kernels;

/// <summary>
/// Multiplication modulo 256 for both signed and unsigned bytes.
/// Vector byte multiplication on .NET 8 scalarizes the entire vector.
/// </summary>
internal static unsafe class ByteMultiply
{
#if NET10_0_OR_GREATER
    internal static MixedTypeKernel SelectBySize(MixedTypeKernel packed, MixedTypeKernel streaming)
        => (a, b, dst, sa, sb, shape, ndim, n) =>
            (n >= (1 << 20) ? streaming : packed)(a, b, dst, sa, sb, shape, ndim, n);
#endif

    internal static MixedTypeKernel Kernel(ExecutionPath path) => path switch
    {
        ExecutionPath.SimdFull => (a, b, dst, _, _, _, _, n) => Pairs((byte*)a, (byte*)b, (byte*)dst, n),
        ExecutionPath.SimdScalarLeft => (a, b, dst, _, _, _, _, n) => Scale((byte*)b, (byte*)a, (byte*)dst, n),
        ExecutionPath.SimdScalarRight => (a, b, dst, _, _, _, _, n) => Scale((byte*)a, (byte*)b, (byte*)dst, n),
        _ => throw new NotSupportedException()
    };

    /// <summary>The products modulo 256 of two vectors of bytes, signed or not: a product of 16-bit words gives the even ones, and one with
    ///     the odd bytes in place gives the others.</summary>
    /// <typeparam name="T">byte or sbyte.</typeparam>
    /// <param name="a">The left factors.</param>
    /// <param name="b">The right factors.</param>
    /// <returns>The products.</returns>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector128<T> Low<T>(Vector128<T> a, Vector128<T> b)
    {
        var x = a.As<T, ushort>();
        var y = b.As<T, ushort>();
        var even = Vector128.Create((ushort)255);
        return ((x * y & even) | (x >> 8) * (y & ~even)).As<ushort, T>();
    }

    /// <summary>The products modulo 256 of two vectors of bytes, signed or not: a product of 16-bit words gives the even ones, and one with
    ///     the odd bytes in place gives the others.</summary>
    /// <typeparam name="T">byte or sbyte.</typeparam>
    /// <param name="a">The left factors.</param>
    /// <param name="b">The right factors.</param>
    /// <returns>The products.</returns>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector256<T> Low<T>(Vector256<T> a, Vector256<T> b)
    {
        var x = a.As<T, ushort>();
        var y = b.As<T, ushort>();
        var even = Vector256.Create((ushort)255);
        return ((x * y & even) | (x >> 8) * (y & ~even)).As<ushort, T>();
    }

    /// <summary>The products modulo 256 of two vectors of bytes, signed or not: a product of 16-bit words gives the even ones, and one with
    ///     the odd bytes in place gives the others.</summary>
    /// <typeparam name="T">byte or sbyte.</typeparam>
    /// <param name="a">The left factors.</param>
    /// <param name="b">The right factors.</param>
    /// <returns>The products.</returns>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector512<T> Low<T>(Vector512<T> a, Vector512<T> b)
    {
        var x = a.As<T, ushort>();
        var y = b.As<T, ushort>();
        var even = Vector512.Create((ushort)255);
        return ((x * y & even) | (x >> 8) * (y & ~even)).As<ushort, T>();
    }

    // A word multiply gives the even product in its low byte. Shift
    // one odd byte to the low position and leave its partner high to
    // get the odd product already shifted into place.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Pairs(byte* a, byte* b, byte* dst, long n)
    {
        long i = 0;
        if (Avx512BW.IsSupported)
        {
            var low = Vector512.Create((ushort)255);
            for (; i <= n - 64; i += 64)
            {
                var x = Vector512.Load(a + i).AsUInt16();
                var y = Vector512.Load(b + i).AsUInt16();
                var odd = (x >> 8) * (y & ~low);
                ((x * y & low) | odd).AsByte().Store(dst + i);
            }
        }
        var mask = Vector256.Create((ushort)255);
        for (; i <= n - 32; i += 32)
        {
            var x = Vector256.Load(a + i).AsUInt16();
            var y = Vector256.Load(b + i).AsUInt16();
            var odd = (x >> 8) * (y & ~mask);
            ((x * y & mask) | odd).AsByte().Store(dst + i);
        }
        for (; i < n; i++) dst[i] = unchecked((byte)(a[i] * b[i]));
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Scale(byte* a, byte* scalar, byte* dst, long n)
    {
        if (n == 0) return;
        byte factor = *scalar;
        long i = 0;
        if (factor == 2)
        {
            if (Avx512BW.IsSupported)
                for (; i <= n - 64; i += 64)
                {
                    var x = Vector512.Load(a + i);
                    (x + x).Store(dst + i);
                }
            for (; i <= n - 32; i += 32)
            {
                var x = Vector256.Load(a + i);
                (x + x).Store(dst + i);
            }
        }
        else
        {
            if (Avx512BW.IsSupported)
            {
                var low = Vector512.Create((ushort)255);
                var multiplier = Vector512.Create((ushort)factor);
                for (; i <= n - 64; i += 64)
                {
                    var x = Vector512.Load(a + i).AsUInt16();
                    ((x * multiplier & low) | ((x & ~low) * multiplier)).AsByte().Store(dst + i);
                }
            }
            var mask = Vector256.Create((ushort)255);
            var scale = Vector256.Create((ushort)factor);
            for (; i <= n - 32; i += 32)
            {
                var x = Vector256.Load(a + i).AsUInt16();
                ((x * scale & mask) | ((x & ~mask) * scale)).AsByte().Store(dst + i);
            }
        }
        for (; i < n; i++) dst[i] = unchecked((byte)(a[i] * factor));
    }
}
