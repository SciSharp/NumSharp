using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using NumSharp.Utilities;

namespace NumSharp.Backends.Kernels;

public static partial class DirectILKernelGenerator
{
    private static bool DivisionSupported(NPTypeCode type) => Avx2.IsSupported && Fma.IsSupported &&
        type is NPTypeCode.SByte or NPTypeCode.Byte or NPTypeCode.Int16 or NPTypeCode.UInt16 or NPTypeCode.Char
            or NPTypeCode.Int32 or NPTypeCode.UInt32 or NPTypeCode.Int64 or NPTypeCode.UInt64
            or NPTypeCode.Half or NPTypeCode.Single or NPTypeCode.Double;

    private static unsafe MixedTypeKernel DivisionKernel(NPTypeCode type, bool mod, ExecutionPath path)
    {
        int sa = path == ExecutionPath.SimdScalarLeft ? 0 : 1;
        int sb = path == ExecutionPath.SimdScalarRight ? 0 : 1;
        return type switch
        {
            NPTypeCode.SByte => Integers<sbyte>(),
            NPTypeCode.Byte => Integers<byte>(),
            NPTypeCode.Int16 => Integers<short>(),
            NPTypeCode.UInt16 or NPTypeCode.Char => Integers<ushort>(),
            NPTypeCode.Int32 => Integers<int>(),
            NPTypeCode.UInt32 => Integers<uint>(),
            NPTypeCode.Int64 => Integers<long>(),
            NPTypeCode.UInt64 => Integers<ulong>(),
            NPTypeCode.Half => (a, b, d, _, _, _, _, n) => HalfDivision((Half*)a, (Half*)b, (Half*)d, n, sa, sb, mod),
            NPTypeCode.Single => Reals<float>(),
            NPTypeCode.Double => Reals<double>(),
            _ => throw new NotSupportedException()
        };

        MixedTypeKernel Integers<T>() where T : unmanaged, IBinaryInteger<T>
            => (a, b, d, _, _, _, _, n) => IntegerDivision((T*)a, (T*)b, (T*)d, n, sa, sb, mod);
        MixedTypeKernel Reals<T>() where T : unmanaged, IFloatingPointIeee754<T>
            => (a, b, d, _, _, _, _, n) => RealDivision((T*)a, (T*)b, (T*)d, n, sa, sb, mod);
    }

    // NumPy's integer remainder has the sign of the divisor. For a
    // non-integral quotient its distance from the next integer is at
    // least 1/|b|. The rounding error of a/b is smaller than this
    // when |a| < 2^p, with p the significand width of the work type.
    // An integral quotient in range is represented exactly. Widen
    // before the division and take the low bits on return (MIN/-1).
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<int> DivideSmall(Vector256<int> x, Vector256<int> y, bool mod)
    {
        var q = Vector256.Floor(Vector256.ConvertToSingle(x) / Vector256.ConvertToSingle(y));
        var k = Avx.ConvertToVector256Int32WithTruncation(q);
        return Vector256.AndNot(mod ? x - k * y : k, Vector256.Equals(y, Vector256<int>.Zero));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<short> DivideWords(Vector256<short> a, Vector256<short> b, bool signed, bool mod)
    {
        if (signed)
        {
            var (al, ah) = Vector256.Widen(a);
            var (bl, bh) = Vector256.Widen(b);
            return Vector256.Narrow(DivideSmall(al, bl, mod), DivideSmall(ah, bh, mod));
        }
        else
        {
            var (al, ah) = Vector256.Widen(a.AsUInt16());
            var (bl, bh) = Vector256.Widen(b.AsUInt16());
            return Vector256.Narrow(DivideSmall(al.AsInt32(), bl.AsInt32(), mod),
                DivideSmall(ah.AsInt32(), bh.AsInt32(), mod));
        }
    }

    // Adding this exponent bias gives unit spacing throughout the
    // accepted range, including negative integers. AVX2 has no
    // packed 64-bit integer/double conversion.
    private const long DivisionBias = 0x4338000000000000L;
    private const double DivisionOffset = 6755399441055744d;
    private const ulong DivisionLimit = 1UL << 50;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<long> DivideLongs(Vector256<long> a, Vector256<long> b, bool mod)
    {
        var bias = Vector256.Create(DivisionBias);
        var offset = Vector256.Create(DivisionOffset);
        var x = (a + bias).AsDouble() - offset;
        var y = (b + bias).AsDouble() - offset;
        var q = Vector256.Floor(x / y);
        var value = mod ? Fma.MultiplyAddNegated(q, y, x) : q;
        return Vector256.AndNot((value + offset).AsInt64() - bias, Vector256.Equals(b, Vector256<long>.Zero));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<int> DivideDWords(Vector256<int> a, Vector256<int> b, bool signed, bool mod)
    {
        if (Avx512F.IsSupported)
        {
            var x = signed ? Avx512F.ConvertToVector512Double(a) : Avx512F.ConvertToVector512Double(a.AsUInt32());
            var y = signed ? Avx512F.ConvertToVector512Double(b) : Avx512F.ConvertToVector512Double(b.AsUInt32());
            var q = Avx512F.RoundScale(x / y, 1);
            var value = mod ? Avx512F.FusedMultiplyAddNegated(q, y, x) : q;
            var result = signed ? Avx512F.ConvertToVector256Int32WithTruncation(value)
                : Avx512F.ConvertToVector256UInt32WithTruncation(value).AsInt32();
            return Vector256.AndNot(result, Vector256.Equals(b, Vector256<int>.Zero));
        }
        if (signed)
        {
            var (al, ah) = Vector256.Widen(a);
            var (bl, bh) = Vector256.Widen(b);
            return Vector256.Narrow(DivideLongs(al, bl, mod), DivideLongs(ah, bh, mod));
        }
        else
        {
            var (al, ah) = Vector256.Widen(a.AsUInt32());
            var (bl, bh) = Vector256.Widen(b.AsUInt32());
            return Vector256.Narrow(DivideLongs(al.AsInt64(), bl.AsInt64(), mod),
                DivideLongs(ah.AsInt64(), bh.AsInt64(), mod));
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void IntegerDivision<T>(T* a, T* b, T* dst, long n, int sa, int sb, bool mod)
        where T : unmanaged, IBinaryInteger<T>
    {
        if (n == 0) return;
        T left = *a, right = *b;
        int width = Vector256<T>.Count;
        long i = 0;
        bool signed = T.IsNegative(T.AllBitsSet);
        for (; i <= n - width; i += width)
        {
            var x = sa == 0 ? Vector256.Create(left) : Vector256.Load(a + i);
            var y = sb == 0 ? Vector256.Create(right) : Vector256.Load(b + i);
            if (sizeof(T) == 8)
            {
                var ax = signed ? Vector256.Abs(x.AsInt64()).AsUInt64() : x.AsUInt64();
                var ay = signed ? Vector256.Abs(y.AsInt64()).AsUInt64() : y.AsUInt64();
                if (Vector256.GreaterThanOrEqualAny(ax | ay, Vector256.Create(DivisionLimit))) break;
                DivideLongs(x.AsInt64(), y.AsInt64(), mod).Store((long*)dst + i);
            }
            else if (sizeof(T) == 4)
                DivideDWords(x.AsInt32(), y.AsInt32(), signed, mod).Store((int*)dst + i);
            else if (sizeof(T) == 2)
                DivideWords(x.AsInt16(), y.AsInt16(), signed, mod).Store((short*)dst + i);
            else
            {
                Vector256<short> al, ah, bl, bh;
                if (signed)
                {
                    (al, ah) = Vector256.Widen(x.AsSByte());
                    (bl, bh) = Vector256.Widen(y.AsSByte());
                }
                else
                {
                    var (l0, l1) = Vector256.Widen(x.AsByte());
                    var (r0, r1) = Vector256.Widen(y.AsByte());
                    al = l0.AsInt16(); ah = l1.AsInt16();
                    bl = r0.AsInt16(); bh = r1.AsInt16();
                }
                Vector256.Narrow(DivideWords(al, bl, true, mod), DivideWords(ah, bh, true, mod))
                    .Store((sbyte*)dst + i);
            }
        }
        // Full-width 64-bit values and tails use the exact integer loop.
        for (; i < n; i++)
        {
            T x = sa == 0 ? left : a[i];
            T y = sb == 0 ? right : b[i];
            if (y == T.Zero) dst[i] = T.Zero;
            else if (signed && y == T.AllBitsSet) dst[i] = mod ? T.Zero : -x;
            else
            {
                bool differentSigns = T.IsNegative(x) != T.IsNegative(y);
                if (mod)
                {
                    T r = x % y;
                    dst[i] = r != T.Zero && differentSigns ? r + y : r;
                }
                else
                {
                    T q = x / y;
                    dst[i] = differentSigns && q * y != x ? q - T.One : q;
                }
            }
        }
    }

    // NumPy's npy_divmod uses fmod and then corrects the sign. In
    // this range, x/y rounds within 1/8 of the exact quotient. After
    // truncation the fused residual is exact: for |x| >= |y| it has
    // magnitude below |y| and is an integer multiple of y's ulp.
    // For |x| < |y| the residual is x itself. Even if division rounded
    // up to the next integer, the sign test recovers the floored
    // quotient and its remainder. This matters for 1.0 // 0.1.
    // The quotient limit also keeps NumPy's (x - fmod) / y within
    // half a unit of the integer it snaps to. Fall back to the
    // original helper on exceptional values and larger quotients.

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool TryDivide<T>(Vector256<T> x, Vector256<T> y, bool mod, out Vector256<T> result)
        where T : unmanaged, IFloatingPointIeee754<T>
    {
        var ratio = x / y;
        var limit = Vector256.Create(T.CreateChecked(typeof(T) == typeof(float) ? 1048576d : 562949953421312d));
        if (!Vector256.LessThanAll(Vector256.Abs(ratio), limit) ||
            !Vector256.LessThanAll(Vector256.Abs(y), Vector256.Create(T.PositiveInfinity)))
        {
            result = default;
            return false;
        }
        var q = typeof(T) == typeof(float)
            ? Avx.RoundToZero(ratio.AsSingle()).As<float, T>()
            : Avx.RoundToZero(ratio.AsDouble()).As<double, T>();
        var r = typeof(T) == typeof(float)
            ? Fma.MultiplyAddNegated(q.AsSingle(), y.AsSingle(), x.AsSingle()).As<float, T>()
            : Fma.MultiplyAddNegated(q.AsDouble(), y.AsDouble(), x.AsDouble()).As<double, T>();
        var zero = Vector256<T>.Zero;
        var exact = Vector256.Equals(r, zero);
        var adjust = Vector256.LessThan(r, zero) ^ Vector256.LessThan(y, zero);
        if (mod)
        {
            var signedZero = y & Vector256.Create(T.NegativeZero);
            result = Vector256.ConditionalSelect(exact, signedZero, Vector256.ConditionalSelect(adjust, r + y, r));
        }
        else
            result = Vector256.ConditionalSelect(Vector256.AndNot(adjust, exact), q - Vector256.Create(T.One), q);
        return true;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool TryDivide<T>(Vector512<T> x, Vector512<T> y, bool mod, out Vector512<T> result)
        where T : unmanaged, IFloatingPointIeee754<T>
    {
        var ratio = x / y;
        var limit = Vector512.Create(T.CreateChecked(typeof(T) == typeof(float) ? 1048576d : 562949953421312d));
        if (!Vector512.LessThanAll(Vector512.Abs(ratio), limit) ||
            !Vector512.LessThanAll(Vector512.Abs(y), Vector512.Create(T.PositiveInfinity)))
        {
            result = default;
            return false;
        }
        var q = typeof(T) == typeof(float)
            ? Avx512F.RoundScale(ratio.AsSingle(), 3).As<float, T>()
            : Avx512F.RoundScale(ratio.AsDouble(), 3).As<double, T>();
        var r = typeof(T) == typeof(float)
            ? Avx512F.FusedMultiplyAddNegated(q.AsSingle(), y.AsSingle(), x.AsSingle()).As<float, T>()
            : Avx512F.FusedMultiplyAddNegated(q.AsDouble(), y.AsDouble(), x.AsDouble()).As<double, T>();
        var zero = Vector512<T>.Zero;
        var exact = Vector512.Equals(r, zero);
        var adjust = Vector512.LessThan(r, zero) ^ Vector512.LessThan(y, zero);
        if (mod)
        {
            var signedZero = y & Vector512.Create(T.NegativeZero);
            result = Vector512.ConditionalSelect(exact, signedZero, Vector512.ConditionalSelect(adjust, r + y, r));
        }
        else
            result = Vector512.ConditionalSelect(Vector512.AndNot(adjust, exact), q - Vector512.Create(T.One), q);
        return true;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static T DivideOne<T>(T x, T y, bool mod) where T : unmanaged, IFloatingPointIeee754<T>
    {
        if (typeof(T) == typeof(double))
        {
            double a = Unsafe.As<T, double>(ref x), b = Unsafe.As<T, double>(ref y);
            double value = mod ? NDDivision.RemDouble(a, b) : NDDivision.FloorDivDouble(a, b);
            return Unsafe.As<double, T>(ref value);
        }
        float c = Unsafe.As<T, float>(ref x), d = Unsafe.As<T, float>(ref y);
        float single = mod ? NDDivision.RemSingle(c, d) : NDDivision.FloorDivSingle(c, d);
        return Unsafe.As<float, T>(ref single);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void RealDivision<T>(T* a, T* b, T* dst, long n, int sa, int sb, bool mod)
        where T : unmanaged, IFloatingPointIeee754<T>
    {
        if (n == 0) return;
        T left = *a, right = *b;
        long i = 0;
        if (Avx512F.IsSupported)
        {
            int w = Vector512<T>.Count;
            for (; i <= n - w; i += w)
            {
                var x = sa == 0 ? Vector512.Create(left) : Vector512.Load(a + i);
                var y = sb == 0 ? Vector512.Create(right) : Vector512.Load(b + i);
                if (TryDivide(x, y, mod, out var result))
                    result.Store(dst + i);
                else
                    for (int j = 0; j < w; j++)
                        dst[i + j] = DivideOne(sa == 0 ? left : a[i + j], sb == 0 ? right : b[i + j], mod);
            }
        }
        int width = Vector256<T>.Count;
        for (; i <= n - width; i += width)
        {
            var x = sa == 0 ? Vector256.Create(left) : Vector256.Load(a + i);
            var y = sb == 0 ? Vector256.Create(right) : Vector256.Load(b + i);
            if (TryDivide(x, y, mod, out var result))
                result.Store(dst + i);
            else
                for (int j = 0; j < width; j++)
                    dst[i + j] = DivideOne(sa == 0 ? left : a[i + j], sb == 0 ? right : b[i + j], mod);
        }
        for (; i < n; i++) dst[i] = DivideOne(sa == 0 ? left : a[i], sb == 0 ? right : b[i], mod);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void HalfDivision(Half* a, Half* b, Half* dst, long n, int sa, int sb, bool mod)
    {
        if (n == 0) return;
        Half left = *a, right = *b;
        for (long i = 0; i < n;)
        {
            if (i <= n - 8)
            {
                var x = sa == 0 ? Vector256.Create((float)left) :
                    HalfBitsToFloatExact(Avx2.ConvertToVector256Int32((ushort*)(a + i)));
                var y = sb == 0 ? Vector256.Create((float)right) :
                    HalfBitsToFloatExact(Avx2.ConvertToVector256Int32((ushort*)(b + i)));
                if (TryDivide(x, y, mod, out var result))
                {
                    var bits = FloatToHalfBits(result);
                    Sse41.PackUnsignedSaturate(bits.GetLower(), bits.GetUpper()).Store((ushort*)(dst + i));
                    i += 8;
                    continue;
                }
            }
            long stop = i + Math.Min(8, n - i);
            for (; i < stop; i++)
            {
                float x = (float)(double)(sa == 0 ? left : a[i]);
                float y = (float)(double)(sb == 0 ? right : b[i]);
                dst[i] = (Half)(double)DivideOne(x, y, mod);
            }
        }
    }
}
