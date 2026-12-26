using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace NumSharp.Backends.Kernels;

/// <summary>
/// NumPy's cross product over a batch of three-component vectors.
/// Read the broadcast and component strides directly. Multiplication
/// rounds in the result dtype before each subtraction. If a result is
/// nonfinite, the original component loops decide NaN signs and payloads.
/// </summary>
internal static unsafe class CrossProduct
{
    internal static bool TryBatch(NDArray a, NDArray b, NDArray result)
    {
        bool ok = result.typecode switch
        {
            NPTypeCode.Byte or NPTypeCode.SByte => Run<byte>(a, b, result),
            NPTypeCode.Int16 or NPTypeCode.UInt16 or NPTypeCode.Char => Run<ushort>(a, b, result),
            NPTypeCode.Int32 or NPTypeCode.UInt32 => Run<uint>(a, b, result),
            NPTypeCode.Int64 or NPTypeCode.UInt64 => Run<ulong>(a, b, result),
            NPTypeCode.Half => Run<Half>(a, b, result),
            NPTypeCode.Single => Run<float>(a, b, result),
            NPTypeCode.Double => Run<double>(a, b, result),
            NPTypeCode.Complex => Run<Complex>(a, b, result),
            NPTypeCode.Decimal => Run<decimal>(a, b, result),
            _ => false
        };
        GC.KeepAlive(a);
        GC.KeepAlive(b);
        return ok;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static bool Run<T>(NDArray a, NDArray b, NDArray result) where T : unmanaged, INumberBase<T>
    {
        var x = (T*)a.Address + a.Shape.offset;
        var y = (T*)b.Address + b.Shape.offset;
        var dst = (T*)result.Address;
        long rx = a.ndim == 1 || a.Shape.dimensions[^2] == 1 ? 0 : a.Shape.strides[^2];
        long ry = b.ndim == 1 || b.Shape.dimensions[^2] == 1 ? 0 : b.Shape.strides[^2];
        long sx = a.Shape.strides[^1], sy = b.Shape.strides[^1];
        long n = result.Shape.dimensions[^2];
        if (result.ndim == 2)
            return Rows(x, y, dst, rx, ry, sx, sy, n);
        if (a.Shape.IsContiguous && b.Shape.IsContiguous && a.size == result.size && b.size == result.size)
            return Rows(x, y, dst, 3, 3, 1, 1, result.size / 3);

        // The last two axes form one run. Each preceding axis is
        // right-aligned for broadcast, including missing dimensions.
        long batches = result.size / 3 / n;
        for (long i = 0; i < batches; i++, dst += n * 3)
        {
            var left = x + BatchOffset(a.Shape, result.Shape, i);
            var right = y + BatchOffset(b.Shape, result.Shape, i);
            if (!Rows(left, right, dst, rx, ry, sx, sy, n)) return false;
        }
        return true;
    }

    private static long BatchOffset(in Shape source, in Shape output, long batch)
    {
        long offset = 0;
        for (int d = source.NDim - 3; d >= 0; d--)
        {
            long width = output.dimensions[d + output.NDim - source.NDim];
            if (source.dimensions[d] > 1)
                offset += batch % width * source.strides[d];
            batch /= width;
        }
        return offset;
    }

    // At least three rows remain, so the dense eight-lane load and
    // the store two lanes into the next output row both fit.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> LoadHalfPair(ushort* p, long row, long col)
    {
        var bits = row == 3 && col == 1 ? Vector128.Load(p) :
            Vector128.Create(p[0], p[col], p[2 * col], p[row], p[row + col], p[row + 2 * col], (ushort)0, (ushort)0);
        return DirectILKernelGenerator.HalfWiden8V(bits);
    }

    /// <summary>One product of a component, as <c>np.multiply</c>, of which NumPy's cross product consists, computes it.</summary>
    /// <typeparam name="T">The result dtype.</typeparam>
    /// <param name="a">A component of the first vector.</param>
    /// <param name="b">A component of the second vector.</param>
    /// <returns>The product in <typeparamref name="T"/>, wrapped for an integer; for complex numbers NumPy's fused product, whose last
    /// bit is another than the plain formula's in every second component.</returns>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static T Product<T>(T a, T b) where T : unmanaged, INumberBase<T>
        => typeof(T) == typeof(Complex) ? (T)(object)NumSharp.Utilities.NDComplexMath.Multiply((Complex)(object)a, (Complex)(object)b) : unchecked(a * b);

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static bool Rows<T>(T* x, T* y, T* dst, long rx, long ry, long sx, long sy, long n)
        where T : unmanaged, INumberBase<T>
    {
        if (typeof(T) == typeof(Half) && Avx2.IsSupported)
        {
            // Two triples per vector. Round each product back to Half
            // before subtracting, exactly as the component ufuncs do.
            var left = Vector256.Create(1, 2, 0, 4, 5, 3, 1, 2);
            var right = Vector256.Create(2, 0, 1, 5, 3, 4, 2, 0);
            for (; n >= 3; n -= 2, x += 2 * rx, y += 2 * ry, dst += 6)
            {
                var a = LoadHalfPair((ushort*)x, rx, sx);
                var b = LoadHalfPair((ushort*)y, ry, sy);
                var p = Avx2.PermuteVar8x32(a, left) * Avx2.PermuteVar8x32(b, right);
                var q = Avx2.PermuteVar8x32(a, right) * Avx2.PermuteVar8x32(b, left);
                var u = DirectILKernelGenerator.HalfWiden8V(DirectILKernelGenerator.HalfNarrow8V(p));
                var v = DirectILKernelGenerator.HalfWiden8V(DirectILKernelGenerator.HalfNarrow8V(q));
                var r = DirectILKernelGenerator.HalfNarrow8V(u - v);
                var exponent = Vector128.Create((ushort)0x7c00);
                if (Vector128.EqualsAny(r & exponent, exponent)) return false;
                r.Store((ushort*)dst);
            }
        }
        if (sx == 1 && sy == 1 && rx == 3 && ry == 3)
        {
            // A pair of vectors fits in six lanes. The last two lanes
            // are in the next row, overwritten before returning. Never
            // load a third row unless it exists.
            if (Avx2.IsSupported && sizeof(T) == 4)
            {
                var left = Vector256.Create(1, 2, 0, 4, 5, 3, 1, 2);
                var right = Vector256.Create(2, 0, 1, 5, 3, 4, 2, 0);
                for (; n >= 3; n -= 2, x += 6, y += 6, dst += 6)
                {
                    var u = Vector256.Load(x).AsInt32();
                    var v = Vector256.Load(y).AsInt32();
                    var p = Avx2.PermuteVar8x32(u, left).As<int, T>() * Avx2.PermuteVar8x32(v, right).As<int, T>();
                    var q = Avx2.PermuteVar8x32(u, right).As<int, T>() * Avx2.PermuteVar8x32(v, left).As<int, T>();
                    var r = p - q;
                    if (typeof(T) == typeof(float) &&
                        Vector256.GreaterThanAny(Vector256.Abs(r.AsSingle()).AsInt32(), Vector256.Create(0x7f7fffff)))
                        return false;
                    r.Store(dst);
                }
            }
            if (Avx512DQ.IsSupported && sizeof(T) == 8)
            {
                var left = Vector512.Create(1L, 2, 0, 4, 5, 3, 1, 2);
                var right = Vector512.Create(2L, 0, 1, 5, 3, 4, 2, 0);
                for (; n >= 3; n -= 2, x += 6, y += 6, dst += 6)
                {
                    var u = Vector512.Load(x).AsInt64();
                    var v = Vector512.Load(y).AsInt64();
                    var p = Avx512F.PermuteVar8x64(u, left).As<long, T>() * Avx512F.PermuteVar8x64(v, right).As<long, T>();
                    var q = Avx512F.PermuteVar8x64(u, right).As<long, T>() * Avx512F.PermuteVar8x64(v, left).As<long, T>();
                    var r = p - q;
                    if (typeof(T) == typeof(double) &&
                        Vector512.GreaterThanAny(Vector512.Abs(r.AsDouble()).AsInt64(), Vector512.Create(0x7fefffffffffffffL)))
                        return false;
                    r.Store(dst);
                }
            }
        }
        for (; n > 0; n--, x += rx, y += ry, dst += 3)
        {
            var x0 = Unsafe.ReadUnaligned<T>(x);
            var x1 = Unsafe.ReadUnaligned<T>(x + sx);
            var x2 = Unsafe.ReadUnaligned<T>(x + 2 * sx);
            var y0 = Unsafe.ReadUnaligned<T>(y);
            var y1 = Unsafe.ReadUnaligned<T>(y + sy);
            var y2 = Unsafe.ReadUnaligned<T>(y + 2 * sy);
            dst[0] = unchecked(Product(x1, y2) - Product(x2, y1));
            dst[1] = unchecked(Product(x2, y0) - Product(x0, y2));
            dst[2] = unchecked(Product(x0, y1) - Product(x1, y0));
            if (!T.IsFinite(dst[0]) || !T.IsFinite(dst[1]) || !T.IsFinite(dst[2])) return false;
        }
        return true;
    }
}
