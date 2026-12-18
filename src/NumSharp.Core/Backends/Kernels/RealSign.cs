#nullable enable
using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;

namespace NumSharp.Backends.Kernels
{
    /// <summary>Dense, native-width sign and real arctan2(+0, x) loops.</summary>
    internal static unsafe class RealSign
    {
        internal static UnaryKernel? Kernel(NPTypeCode type) => type switch
        {
            NPTypeCode.Single => Sign<float>,
            NPTypeCode.Double => Sign<double>,
            NPTypeCode.SByte => Sign<sbyte>,
            NPTypeCode.Byte => Sign<byte>,
            NPTypeCode.Int16 => Sign<short>,
            NPTypeCode.UInt16 or NPTypeCode.Char => Sign<ushort>,
            NPTypeCode.Int32 => Sign<int>,
            NPTypeCode.UInt32 => Sign<uint>,
            NPTypeCode.Int64 => Sign<long>,
            NPTypeCode.UInt64 => Sign<ulong>,
            _ => null // Half has its own bit kernel. Complex and Decimal use their native loops.
        };

        // NumPy loops.c.src: x > 0 ? 1 : x < 0 ? -1 : x == 0 ? 0 : x.
        // Both zero signs give positive zero. Even a signaling NaN passes through unchanged.
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static void Sign<T>(void* input, void* output, long* strides, long* shape, int ndim, long n)
            where T : unmanaged, INumber<T>
        {
            var src = (T*)input;
            var dst = (T*)output;
            long i = 0;
            if (Vector256.IsHardwareAccelerated)
            {
                var zero = Vector256<T>.Zero;
                var one = Vector256.Create(T.One);
                var minusOne = Vector256.Create(-T.One);
                for (; i <= n - Vector256<T>.Count; i += Vector256<T>.Count)
                {
                    var x = Vector256.Load(src + i);
                    var sign = (Vector256.GreaterThan(x, zero) & one) | (Vector256.LessThan(x, zero) & minusOne);
                    if (typeof(T) == typeof(float) || typeof(T) == typeof(double))
                        sign = Vector256.ConditionalSelect(Vector256.Equals(x, x), sign, x);
                    sign.Store(dst + i);
                }
            }
            for (; i < n; i++)
            {
                var x = src[i];
                dst[i] = x > T.Zero ? T.One : x < T.Zero ? -T.One : x == T.Zero ? T.Zero : x;
            }
        }

        internal static void Angle(NPTypeCode type, void* input, void* output, long n)
        {
            // The output tier is DefaultEngine.AngleRealTier. Sign masks widen
            // from signed integers to the bit width of the floating-point result.
            switch (type)
            {
                case NPTypeCode.Half:
                    FloatAngle((short*)input, (short*)output, n, (short)0x4248, (short)0x7c00, (short)0x0200);
                    break;
                case NPTypeCode.Single:
                    FloatAngle((int*)input, (int*)output, n, BitConverter.SingleToInt32Bits(MathF.PI), 0x7f800000, 0x00400000);
                    break;
                case NPTypeCode.Double:
                    FloatAngle((long*)input, (long*)output, n, BitConverter.DoubleToInt64Bits(Math.PI), 0x7ff0000000000000L, 0x0008000000000000L);
                    break;
                case NPTypeCode.SByte:
                    IntegerAngle((sbyte*)input, (short*)output, n, (short)0x4248);
                    break;
                case NPTypeCode.Int16:
                    IntegerAngle((short*)input, (int*)output, n, BitConverter.SingleToInt32Bits(MathF.PI));
                    break;
                case NPTypeCode.Int32:
                    IntegerAngle((int*)input, (long*)output, n, BitConverter.DoubleToInt64Bits(Math.PI));
                    break;
                case NPTypeCode.Int64:
                    IntegerAngle((long*)input, (long*)output, n, BitConverter.DoubleToInt64Bits(Math.PI));
                    break;
                case NPTypeCode.Decimal:
                    // Decimal can represent negative zero, which survives the double cast.
                    for (long i = 0; i < n; i++)
                        ((double*)output)[i] = decimal.IsNegative(((decimal*)input)[i]) ? Math.PI : 0;
                    break;
                default:
                    throw new NotSupportedException();
            }
        }

        // Compare the signed representation to zero so -0 maps to pi. arctan2
        // quiets signaling NaNs while preserving the sign and payload.
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static void FloatAngle<T>(T* src, T* dst, long n, T pi, T inf, T quiet)
            where T : unmanaged, IBinaryInteger<T>, IMinMaxValue<T>
        {
            long i = 0;
            if (Vector256.IsHardwareAccelerated)
            {
                var magnitude = Vector256.Create(T.MaxValue);
                var infinity = Vector256.Create(inf);
                var quietBit = Vector256.Create(quiet);
                var negative = Vector256.Create(pi);
                for (; i <= n - Vector256<T>.Count; i += Vector256<T>.Count)
                {
                    var x = Vector256.Load(src + i);
                    var nan = Vector256.GreaterThan(x & magnitude, infinity);
                    var angle = Vector256.LessThan(x, Vector256<T>.Zero) & negative;
                    Vector256.ConditionalSelect(nan, x | quietBit, angle).Store(dst + i);
                }
            }
            for (; i < n; i++)
            {
                T x = src[i];
                dst[i] = (x & T.MaxValue) > inf ? x | quiet : x < T.Zero ? pi : T.Zero;
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static void IntegerAngle<T, TOut>(T* src, TOut* dst, long n, TOut pi)
            where T : unmanaged, IBinaryInteger<T> where TOut : unmanaged
        {
            long i = 0;
            if (Vector256.IsHardwareAccelerated)
            {
                var negative = Vector256.Create(pi);
                for (; i <= n - Vector256<T>.Count; i += Vector256<T>.Count)
                {
                    var mask = Vector256.LessThan(Vector256.Load(src + i), Vector256<T>.Zero);
                    if (typeof(T) == typeof(long))
                    {
                        (mask.As<T, TOut>() & negative).Store(dst + i);
                        continue;
                    }
                    Vector256<TOut> lo, hi;
                    if (typeof(T) == typeof(int))
                    {
                        var pair = Vector256.Widen(mask.AsInt32());
                        lo = pair.Lower.As<long, TOut>();
                        hi = pair.Upper.As<long, TOut>();
                    }
                    else if (typeof(T) == typeof(short))
                    {
                        var pair = Vector256.Widen(mask.AsInt16());
                        lo = pair.Lower.As<int, TOut>();
                        hi = pair.Upper.As<int, TOut>();
                    }
                    else
                    {
                        var pair = Vector256.Widen(mask.AsSByte());
                        lo = pair.Lower.As<short, TOut>();
                        hi = pair.Upper.As<short, TOut>();
                    }
                    (lo & negative).Store(dst + i);
                    (hi & negative).Store(dst + i + Vector256<TOut>.Count);
                }
            }
            for (; i < n; i++)
                dst[i] = src[i] < T.Zero ? pi : default;
        }
    }
}
