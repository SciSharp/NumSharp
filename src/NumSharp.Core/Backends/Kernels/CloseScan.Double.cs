using System;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using NumSharp.Utilities;

namespace NumSharp.Backends.Kernels
{
    internal static unsafe partial class CloseScan
    {
        // Only for dense inputs promoted to float64. The size sweep in the
        // default-engine plan measured both operand orders and both runtimes.
        // A single bulk cast and unsigned 16-to-wide comparisons did not
        // consistently beat the original loop by 1.10x in the middle range.
        private const int SmallDenseCast = 4_096;
        internal const int LargeCast = 262_144;
        private const int LargeDecimalPair = 1_048_576;

        private static bool WidenInline(NPTypeCode x, NPTypeCode y, long count)
        {
            if (x == NPTypeCode.Decimal || y == NPTypeCode.Decimal)
                return x == y && count >= LargeDecimalPair;
            if (count <= SmallDenseCast || count >= LargeCast) return true;
            if (x == NPTypeCode.Double || y == NPTypeCode.Double) return false;
            return !(x is NPTypeCode.UInt16 or NPTypeCode.Char && y is NPTypeCode.UInt32 or NPTypeCode.UInt64);
        }

        // Keep the type decisions out of the loop. The two switches instantiate
        // only the pairs actually encountered, once per pair of source types.
        private delegate bool DoubleKernel(byte* x, byte* y, long sx, long sy, long count,
            double rtol, double atol, bool equalNan, byte* output);

        private static DoubleKernel DoubleScan(NPTypeCode x, NPTypeCode y) => x switch
        {
            NPTypeCode.Boolean => DoubleScan<bool>(y),
            NPTypeCode.Byte => DoubleScan<byte>(y),
            NPTypeCode.SByte => DoubleScan<sbyte>(y),
            NPTypeCode.Int16 => DoubleScan<short>(y),
            NPTypeCode.UInt16 or NPTypeCode.Char => DoubleScan<ushort>(y),
            NPTypeCode.Int32 => DoubleScan<int>(y),
            NPTypeCode.UInt32 => DoubleScan<uint>(y),
            NPTypeCode.Int64 => DoubleScan<long>(y),
            NPTypeCode.UInt64 => DoubleScan<ulong>(y),
            NPTypeCode.Single => DoubleScan<float>(y),
            NPTypeCode.Double => DoubleScan<double>(y),
            NPTypeCode.Decimal => DoubleScan<decimal>(y),
            _ => null,
        };

        private static DoubleKernel DoubleScan<TX>(NPTypeCode y) where TX : unmanaged => y switch
        {
            NPTypeCode.Boolean => CompareDouble<TX, bool>,
            NPTypeCode.Byte => CompareDouble<TX, byte>,
            NPTypeCode.SByte => CompareDouble<TX, sbyte>,
            NPTypeCode.Int16 => CompareDouble<TX, short>,
            NPTypeCode.UInt16 or NPTypeCode.Char => CompareDouble<TX, ushort>,
            NPTypeCode.Int32 => CompareDouble<TX, int>,
            NPTypeCode.UInt32 => CompareDouble<TX, uint>,
            NPTypeCode.Int64 => CompareDouble<TX, long>,
            NPTypeCode.UInt64 => CompareDouble<TX, ulong>,
            NPTypeCode.Single => CompareDouble<TX, float>,
            NPTypeCode.Double => CompareDouble<TX, double>,
            NPTypeCode.Decimal => CompareDouble<TX, decimal>,
            _ => null,
        };

        private static bool CompareDouble<TX, TY>(byte* x, byte* y, long sx, long sy, long count,
            double rtol, double atol, bool equalNan, byte* output) where TX : unmanaged where TY : unmanaged
        {
            // A small integer reference has |y| <= 65535. If even the largest
            // tolerance is below one, two integers can only match exactly.
            bool exact = sizeof(TY) <= 2 && typeof(TX) != typeof(float) && typeof(TX) != typeof(double) &&
                         typeof(TX) != typeof(decimal) && atol + Math.Max(0, rtol) * ushort.MaxValue < 1;
            return ScanBlock<TX, TY, double, double>((TX*)x, (TY*)y, sx / sizeof(TX), sy / sizeof(TY), count,
                rtol, atol, equalNan, output, exact);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static double ReadDouble<T>(T* p) where T : unmanaged
        {
            if (typeof(T) == typeof(bool)) return *(byte*)p != 0 ? 1 : 0;
            if (typeof(T) == typeof(byte)) return *(byte*)p;
            if (typeof(T) == typeof(sbyte)) return *(sbyte*)p;
            if (typeof(T) == typeof(short)) return *(short*)p;
            if (typeof(T) == typeof(ushort)) return *(ushort*)p;
            if (typeof(T) == typeof(int)) return *(int*)p;
            if (typeof(T) == typeof(uint)) return *(uint*)p;
            if (typeof(T) == typeof(long)) return *(long*)p;
            if (typeof(T) == typeof(ulong)) return Converts.ToDouble(*(ulong*)p);
            if (typeof(T) == typeof(float)) return *(float*)p;
            if (typeof(T) == typeof(double)) return *(double*)p;
            if (typeof(T) == typeof(decimal)) return (double)*(decimal*)p;
            throw new NotSupportedException();
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector256<double> LoadDoubles<T>(T* p, long stride) where T : unmanaged
        {
            if (stride == 1)
            {
                // Load exactly four elements, even for a byte or Boolean source.
                if (typeof(T) == typeof(bool))
                {
                    var raw = Vector128.CreateScalarUnsafe(Unsafe.ReadUnaligned<uint>(p)).AsByte();
                    return Avx.ConvertToVector256Double(Sse41.ConvertToVector128Int32(Sse2.Min(raw, Vector128.Create((byte)1))));
                }
                if (typeof(T) == typeof(byte)) return Avx.ConvertToVector256Double(Sse41.ConvertToVector128Int32((byte*)p));
                if (typeof(T) == typeof(sbyte)) return Avx.ConvertToVector256Double(Sse41.ConvertToVector128Int32((sbyte*)p));
                if (typeof(T) == typeof(short)) return Avx.ConvertToVector256Double(Sse41.ConvertToVector128Int32((short*)p));
                if (typeof(T) == typeof(ushort)) return Avx.ConvertToVector256Double(Sse41.ConvertToVector128Int32((ushort*)p));
                if (typeof(T) == typeof(int)) return Avx.ConvertToVector256Double(Vector128.Load((int*)p));
                if (typeof(T) == typeof(uint))
                {
                    var centered = Vector128.Load((int*)p) ^ Vector128.Create(int.MinValue);
                    return Avx.ConvertToVector256Double(centered) + Vector256.Create(2147483648d);
                }
                if (typeof(T) == typeof(long)) return Vector256.ConvertToDouble(Vector256.Load((long*)p));
                if (typeof(T) == typeof(ulong)) return Vector256.ConvertToDouble(Vector256.Load((ulong*)p));
                if (typeof(T) == typeof(float)) return Avx.ConvertToVector256Double(Vector128.Load((float*)p));
            }
            return Vector256.Create(ReadDouble(p), ReadDouble(p + stride), ReadDouble(p + 2 * stride), ReadDouble(p + 3 * stride));
        }
    }
}
