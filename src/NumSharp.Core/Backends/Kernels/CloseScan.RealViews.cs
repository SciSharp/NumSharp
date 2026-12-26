using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using NumSharp.Backends.Iteration;
using NumSharp.Utilities;

namespace NumSharp.Backends.Kernels
{
    internal static unsafe partial class CloseScan
    {
        // Python converts an int reference to float before the formula, while
        // x == y still compares an integer x to that float exactly.
        private static bool LiteralClose(NDArray a, NDArray b, double rtol, double atol, bool equalNan, NDArray mask)
        {
            double x = NDIterCasting.ReadAsDouble(a.Address, a.typecode);
            double y = NDIterCasting.ReadAsDouble(b.Address, b.typecode);
            bool exact = x == y && (a.typecode switch
            {
                NPTypeCode.Int64 => (Int128)x == *(long*)a.Address,
                NPTypeCode.UInt64 => (Int128)x == *(ulong*)a.Address,
                _ => true,
            });
            bool match = exact || (equalNan && double.IsNaN(x) && double.IsNaN(y)) ||
                         (double.IsFinite(y) && Math.Abs(x - y) <= atol + rtol * Math.Abs(y));
            if (mask is null) return match;
            *(bool*)mask.Address = match;
            return true;
        }

        private readonly struct RealLoop : INDReducingInnerLoop<bool>
        {
            private readonly DoubleKernel _double;
            private readonly RealOperand _x, _y;
            private readonly NPTypeCode _precision, _reference;
            private readonly double _rtol, _atol;
            private readonly bool _equalNan, _write, _unbounded;

            public RealLoop(NDArray a, NDArray b, double rtol, double atol, bool equalNan, bool write)
            {
                _write = write;
                _equalNan = equalNan;
                // numeric.py promotes only the reference with result_type(y, 1.).
                // A weak Python literal adopts the precision of the other operand.
                bool weakX = a.WasPythonLiteral || a.WasPythonBool;
                bool weakY = b.WasPythonLiteral || b.WasPythonBool;
                var x = a.typecode switch
                {
                    NPTypeCode.Char => NPTypeCode.UInt16,
                    NPTypeCode.Decimal => NPTypeCode.Double,
                    _ => a.typecode,
                };
                var y = weakY ? x : b.typecode;
                _reference = y is NPTypeCode.Single or NPTypeCode.Half ? y : NPTypeCode.Double;
                _precision = weakX || weakY || _reference == NPTypeCode.Double
                    ? _reference : NDIterCasting.PromoteTypes(x, _reference);
                if (_reference == NPTypeCode.Double)
                    _double = DoubleScan(a.typecode, b.typecode);
                else if (_reference == NPTypeCode.Single && a.typecode == NPTypeCode.Decimal)
                    _double = DecimalSingle;
                _x = new RealOperand(a, _precision, _double == null);
                _y = new RealOperand(b, _precision, _double == null);

                if (weakY)
                {
                    // abs(y), multiplication and addition are Python arithmetic. Only
                    // the finished tolerance is rounded for the comparison with abs(x-y).
                    double value = NDIterCasting.ReadAsDouble((byte*)b.Address + b.Shape.offset * b.dtypesize, b.typecode);
                    atol += rtol * Math.Abs(value);
                    rtol = 0;
                    // isfinite(y) tests the original literal. When both the finite
                    // reference and its tolerance overflow on narrowing, even an
                    // infinite distance passes. Only NaN inputs can fail in this case.
                    _unbounded = double.IsFinite(value) && (_precision switch
                    {
                        NPTypeCode.Half => Half.IsInfinity((Half)value) && Half.IsPositiveInfinity((Half)atol),
                        NPTypeCode.Single => float.IsInfinity((float)value) && float.IsPositiveInfinity((float)atol),
                        _ => false,
                    });
                }
                _rtol = rtol;
                _atol = atol;
            }

            private static bool DecimalSingle(byte* x, byte* y, long sx, long sy, long count,
                    double rtol, double atol, bool equalNan, byte* output) =>
                ScanBlock<decimal, float, double, float>((decimal*)x, (float*)y, sx / sizeof(decimal), sy / sizeof(float),
                    count, (float)rtol, (float)atol, equalNan, output);

            [MethodImpl(MethodImplOptions.AggressiveOptimization)]
            public bool Execute(void** data, long* strides, long count, ref bool all)
            {
                byte* x = (byte*)data[0], y = (byte*)data[1], dst = _write ? (byte*)data[2] : null;
                long sx = strides[0], sy = strides[1], sd = _write ? strides[2] : 1;
                if (sd == 1 && _double != null)
                    return all = _double(x, y, sx, sy, count, _rtol, _atol, _equalNan, dst);
                return all = _precision switch
                {
                    NPTypeCode.Half => Walk<Half, Half>(x, y, dst, sx, sy, sd, count),
                    NPTypeCode.Single when _reference == NPTypeCode.Half => Walk<float, Half>(x, y, dst, sx, sy, sd, count),
                    NPTypeCode.Single => Walk<float, float>(x, y, dst, sx, sy, sd, count),
                    _ when _reference == NPTypeCode.Half => Walk<double, Half>(x, y, dst, sx, sy, sd, count),
                    _ when _reference == NPTypeCode.Single => Walk<double, float>(x, y, dst, sx, sy, sd, count),
                    _ => Walk<double, double>(x, y, dst, sx, sy, sd, count),
                };
            }

            [SkipLocalsInit]
            [MethodImpl(MethodImplOptions.AggressiveOptimization)]
            private bool Walk<T, TRef>(byte* x, byte* y, byte* dst, long sx, long sy, long sd, long count)
                where T : unmanaged, IFloatingPointIeee754<T>
                where TRef : unmanaged, IFloatingPointIeee754<TRef>
            {
                // Use direct pointers for native rows and scalar broadcasts. Only
                // strided lanes and casts need a bounded, contiguous scratch block.
                const int block = 256;
                bool packX = !_x.Direct(sx), packY = !_y.Direct(sy);
                T* left = stackalloc T[packX ? block : 1];
                T* right = stackalloc T[packY ? block : 1];
                byte* output = stackalloc byte[sd != 1 ? block : 1];
                if (sx == 0) *left = _x.Read<T>(x);
                if (sy == 0) *right = _unbounded ? T.Zero : _y.Read<T>(y);
                long limit = packX || packY || sd != 1 ? block : count;
                var relative = TRef.CreateTruncating(_rtol);
                var absolute = TRef.CreateTruncating(_atol);
                while (count > 0)
                {
                    long n = Math.Min(limit, count);
                    T* a = packX ? _x.Pack(x, sx, left, n) : sx == 0 ? left : (T*)x;
                    T* b = packY ? _y.Pack(y, sy, right, n) : sy == 0 ? right : (T*)y;
                    byte* mask = sd == 1 ? dst : output;
                    bool passed = typeof(T) == typeof(Half)
                        ? DirectILKernelGenerator.HalfClose((ushort*)a, (ushort*)b, sx == 0, sy == 0,
                            mask, n, (Half)_rtol, (Half)_atol, _equalNan, false)
                        : ScanBlock<T, T, T, TRef>(a, b, sx == 0 ? 0 : 1, sy == 0 ? 0 : 1,
                            n, relative, absolute, _equalNan, mask);
                    if (!passed) return false;
                    if (sd != 1)
                        for (int i = 0; i < n; i++) dst[i * sd] = mask[i];
                    x += sx * n;
                    y += sy * n;
                    if (_write) dst += sd * n;
                    count -= n;
                }
                return true;
            }
        }

        private readonly struct RealOperand
        {
            private readonly NPTypeCode _type;
            private readonly int _size;
            private readonly bool _native;
            private readonly DirectILKernelGenerator.CastKernel _cast;

            public RealOperand(NDArray source, NPTypeCode precision, bool cast)
            {
                _type = source.typecode;
                _size = source.dtypesize;
                _native = _type == precision;
                if (cast && !_native && source.ndim != 0)
                    _cast = DirectILKernelGenerator.TryGetCastKernel(_type, precision);
            }

            public bool Direct(long stride) => stride == 0 || (_native && stride == _size);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public T Read<T>(byte* src) where T : unmanaged, IFloatingPointIeee754<T> =>
                _native ? *(T*)src : T.CreateTruncating(NDIterCasting.ReadAsDouble(src, _type));

            [MethodImpl(MethodImplOptions.AggressiveOptimization)]
            public T* Pack<T>(byte* src, long stride, T* dst, long n) where T : unmanaged, IFloatingPointIeee754<T>
            {
                if (stride == _size && _cast != null)
                    _cast(src, dst, n);
                else if (_native)
                    Gather(src, stride, dst, n);
                else if (_cast != null && _size <= 8 && n >= 8)
                    GatherAndCast(src, stride, dst, (int)n);
                else
                    for (int i = 0; i < n; i++, src += stride)
                        dst[i] = T.CreateTruncating(NDIterCasting.ReadAsDouble(src, _type));
                return dst;
            }

            // Gather at storage width, then use the existing contiguous SIMD
            // conversion. Going through double per lane is costly for Half.
            [SkipLocalsInit]
            private void GatherAndCast(byte* src, long stride, void* dst, int n)
            {
                byte* raw = stackalloc byte[n * _size];
                switch (_size)
                {
                    case 1: Gather(src, stride, raw, n); break;
                    case 2: Gather(src, stride, (ushort*)raw, n); break;
                    case 4: Gather(src, stride, (uint*)raw, n); break;
                    case 8: Gather(src, stride, (ulong*)raw, n); break;
                }
                _cast(raw, dst, n);
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            private static void Gather<T>(byte* src, long stride, T* dst, long n) where T : unmanaged
            {
                int i = 0;
                if (typeof(T) == typeof(float) && stride == -sizeof(float) && Avx2.IsSupported)
                {
                    var reverse = Vector256.Create(7, 6, 5, 4, 3, 2, 1, 0);
                    for (; i <= n - 8; i += 8, src += 8 * stride)
                        Avx2.PermuteVar8x32(Vector256.Load((float*)src - 7), reverse).Store((float*)dst + i);
                }
                for (; i < n; i++, src += stride) dst[i] = *(T*)src;
            }
        }
    }
}
