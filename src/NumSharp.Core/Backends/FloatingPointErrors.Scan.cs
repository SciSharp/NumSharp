using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Kernels;

namespace NumSharp.Backends
{
    internal static partial class FloatingPointErrors
    {
        internal static FloatingPointStatus Scan(NDArray left, NDArray right, NDArray where, NDArray output,
            NPTypeCode loop, FloatingPointStatus needed, UnaryOp unary = UnaryOp.Sqrt, BinaryOp binary = BinaryOp.Divide)
        {
            if (needed == FloatingPointStatus.None || output?.size == 0 || left.size == 0 || right?.size == 0 || where?.size == 0)
                return FloatingPointStatus.None;
            if (loop is not (NPTypeCode.Half or NPTypeCode.Single or NPTypeCode.Double))
                return FloatingPointStatus.None;
            if (right is not null && !Shape.AreBroadcastable(left.Shape, right.Shape))
                return FloatingPointStatus.None;
            if (where is not null && (where.typecode != NPTypeCode.Boolean ||
                (right is null ? !Shape.AreBroadcastable(left.Shape, where.Shape)
                               : !Shape.AreBroadcastable(left.Shape, right.Shape, where.Shape))))
                return FloatingPointStatus.None;

            int inputCount = right is null ? 1 : 2;
            int count = inputCount + (where is null ? 0 : 1);
            NDArray[] operands = new NDArray[count];
            NPTypeCode[] types = new NPTypeCode[count];
            NDIterPerOpFlags[] flags = new NDIterPerOpFlags[count];
            Array.Fill(types, loop);
            Array.Fill(flags, NDIterPerOpFlags.READONLY);
            operands[0] = left;
            if (right is not null)
                operands[1] = right;
            if (where is not null)
            {
                operands[inputCount] = where;
                types[inputCount] = NPTypeCode.Boolean;
            }

            using NDIterRef iter = NDIterRef.MultiNew(count, operands,
                NDIterGlobalFlags.EXTERNAL_LOOP | NDIterGlobalFlags.BUFFERED | NDIterGlobalFlags.ZEROSIZE_OK,
                NPY_ORDER.NPY_KEEPORDER, NPY_CASTING.NPY_UNSAFE_CASTING, flags, types);
            return loop switch
            {
                NPTypeCode.Half => ScanLoops<Half>(iter, inputCount, where is not null, needed, unary, binary),
                NPTypeCode.Single => ScanLoops<float>(iter, inputCount, where is not null, needed, unary, binary),
                _ => ScanLoops<double>(iter, inputCount, where is not null, needed, unary, binary)
            };
        }

        private static unsafe FloatingPointStatus ScanLoops<T>(NDIterRef iter, int inputCount, bool masked,
            FloatingPointStatus needed, UnaryOp unary, BinaryOp binary) where T : unmanaged, IFloatingPointIeee754<T>
        {
            ScanState state = new ScanState
            {
                InputCount = inputCount, Masked = masked, Needed = needed, Unary = unary, Binary = binary
            };
            iter.ForEach(ScanChunk<T>, &state);
            return state.Status;
        }

        private struct ScanState
        {
            internal int InputCount;
            internal bool Masked;
            internal FloatingPointStatus Needed;
            internal FloatingPointStatus Status;
            internal UnaryOp Unary;
            internal BinaryOp Binary;
        }

        private static unsafe void ScanChunk<T>(void** pointers, long* byteStrides, long count, void* aux)
            where T : unmanaged, IFloatingPointIeee754<T>
        {
            ref ScanState state = ref *(ScanState*)aux;
            FloatingPointStatus status = state.Status;
            if ((status & state.Needed) == state.Needed)
                return;

            bool binary = state.InputCount == 2;
            byte* first = (byte*)pointers[0];
            byte* second = binary ? (byte*)pointers[1] : null;
            byte* where = state.Masked ? (byte*)pointers[state.InputCount] : null;
            long leftStride = byteStrides[0];
            long rightStride = binary ? byteStrides[1] : 0;
            long whereStride = state.Masked ? byteStrides[state.InputCount] : 0;
            for (long i = 0; i < count; i++)
            {
                if (where != null && where[i * whereStride] == 0)
                    continue;
                T x = Unsafe.ReadUnaligned<T>(first + i * leftStride);
                status |= binary ? Binary(x, Unsafe.ReadUnaligned<T>(second + i * rightStride), state.Binary) : Unary(x, state.Unary);
                if ((status & state.Needed) == state.Needed)
                    break;
            }
            state.Status = status;
        }

        private static FloatingPointStatus Binary<T>(T left, T right, BinaryOp op) where T : unmanaged, IFloatingPointIeee754<T>
        {
            T result = op switch
            {
                BinaryOp.Add => left + right,
                BinaryOp.Subtract => left - right,
                BinaryOp.Divide => left / right,
                _ => left * right
            };
            if (T.IsNaN(result))
            {
                return IsSignalingNaN(left) || IsSignalingNaN(right) || (!T.IsNaN(left) && !T.IsNaN(right))
                    ? FloatingPointStatus.Invalid
                    : FloatingPointStatus.None;
            }
            if (T.IsInfinity(result))
            {
                if (!T.IsFinite(left) || !T.IsFinite(right))
                    return FloatingPointStatus.None;
                return op == BinaryOp.Divide && right == T.Zero ? FloatingPointStatus.Divide : FloatingPointStatus.Overflow;
            }
            if (op is BinaryOp.Multiply or BinaryOp.Divide && T.Abs(result) <= NormalBoundary<T>.Min &&
                IsInexactTiny(left, right, result, op == BinaryOp.Divide))
                return FloatingPointStatus.Underflow;
            return FloatingPointStatus.None;
        }

        private static class NormalBoundary<T> where T : unmanaged, IFloatingPointIeee754<T>
        {
            internal static readonly T Min = T.ScaleB(T.One,
                typeof(T) == typeof(Half) ? -14 : typeof(T) == typeof(float) ? -126 : -1022);
        }

        private static bool IsInexactTiny<T>(T left, T right, T result, bool divide)
            where T : unmanaged, IFloatingPointIeee754<T>
        {
            if (left == T.Zero || right == T.Zero || !T.IsFinite(right))
                return false;
            if (result == T.Zero)
                return true;
            if (T.Abs(result) == NormalBoundary<T>.Min)
            {
                // At the rounding boundary, scale by two so binary32/64 round at full precision
                // before testing tininess. The binary16 kernel narrows its binary32 intermediate.
                if (typeof(T) == typeof(Half))
                {
                    float x = float.CreateChecked(left);
                    float y = float.CreateChecked(right);
                    return MathF.Abs(divide ? x / y : x * y) < float.CreateChecked(NormalBoundary<T>.Min);
                }
                if (divide || T.Abs(left) <= T.Abs(right))
                    left += left;
                else
                    right += right;
                return T.Abs(divide ? left / right : left * right) < NormalBoundary<T>.Min + NormalBoundary<T>.Min;
            }
            double x64 = double.CreateChecked(left);
            double y64 = double.CreateChecked(right);
            double result64 = double.CreateChecked(result);
            return divide ? !ExactProduct(result64, y64, x64) : !ExactProduct(x64, y64, result64);
        }

        private static FloatingPointStatus Unary<T>(T value, UnaryOp op) where T : unmanaged, IFloatingPointIeee754<T>
        {
            if (T.IsNaN(value))
                return RaisesOnSignalingNaN<T>(op) && IsSignalingNaN(value) ? FloatingPointStatus.Invalid : FloatingPointStatus.None;
            return op switch
            {
                UnaryOp.Sqrt => DomainStatus(value, T.Zero, pole: false),
                UnaryOp.Log or UnaryOp.Log2 or UnaryOp.Log10 => DomainStatus(value, T.Zero, pole: true),
                UnaryOp.Log1p => Log1pStatus(value),
                UnaryOp.ASin or UnaryOp.ACos => DomainStatus(T.One, T.Abs(value), pole: false),
                UnaryOp.Acosh => DomainStatus(value, T.One, pole: false),
                UnaryOp.Atanh => DomainStatus(T.One, T.Abs(value), pole: true),
                UnaryOp.Reciprocal => Binary(T.One, value, BinaryOp.Divide),
                UnaryOp.Square => Binary(value, value, BinaryOp.Multiply),
                UnaryOp.Exp => ExpStatus(value),
                _ => FloatingPointStatus.None,
            };
        }

        private static bool RaisesOnSignalingNaN<T>(UnaryOp op) where T : unmanaged
            => op switch
            {
                UnaryOp.Exp or UnaryOp.Log => typeof(T) == typeof(float),
                UnaryOp.Log2 => typeof(T) != typeof(double),
                UnaryOp.Log10 or UnaryOp.Log1p or UnaryOp.ASin or UnaryOp.ACos or UnaryOp.Acosh or UnaryOp.Atanh => false,
                _ => true,
            };

        private static FloatingPointStatus DomainStatus<T>(T value, T lower, bool pole)
            where T : unmanaged, IFloatingPointIeee754<T>
            => value < lower ? FloatingPointStatus.Invalid
                : pole && value == lower ? FloatingPointStatus.Divide : FloatingPointStatus.None;

        private static FloatingPointStatus Log1pStatus<T>(T value) where T : unmanaged, IFloatingPointIeee754<T>
        {
            FloatingPointStatus domain = DomainStatus(value, -T.One, pole: true);
            if (domain != FloatingPointStatus.None || typeof(T) != typeof(Half))
                return domain;
            // NumPy computes binary16 log1p in binary32, then narrows. The two smallest signed
            // subnormals are returned exactly by the binary32 kernel, and -minNormal rounds as normal.
            ushort bits = Unsafe.As<T, ushort>(ref value);
            int magnitude = bits & 0x7fff;
            return (magnitude is > 1 and < 0x400) || bits == 0x0400
                ? FloatingPointStatus.Underflow : FloatingPointStatus.None;
        }

        private static FloatingPointStatus ExpStatus<T>(T value) where T : unmanaged, IFloatingPointIeee754<T>
        {
            if (!T.IsFinite(value))
                return FloatingPointStatus.None;
            T result = T.Exp(value);
            if (T.IsInfinity(result))
                return FloatingPointStatus.Overflow;
            return result == T.Zero || T.IsSubnormal(result) ? FloatingPointStatus.Underflow : FloatingPointStatus.None;
        }

        private static bool IsSignalingNaN<T>(T value) where T : unmanaged, IFloatingPointIeee754<T>
        {
            if (!T.IsNaN(value))
                return false;
            if (typeof(T) == typeof(Half))
                return (Unsafe.As<T, ushort>(ref value) & 0x0200) == 0;
            if (typeof(T) == typeof(float))
                return (Unsafe.As<T, uint>(ref value) & 0x00400000) == 0;
            return (Unsafe.As<T, ulong>(ref value) & 0x0008000000000000UL) == 0;
        }

        // Underflow requires an inexact tiny result. Comparing the exact significands avoids another rounded operation.
        private static bool ExactProduct(double x, double y, double expected)
        {
            (ulong first, int firstExponent) = OddSignificand(x);
            (ulong second, int secondExponent) = OddSignificand(y);
            (ulong result, int resultExponent) = OddSignificand(expected);
            return firstExponent + secondExponent == resultExponent && (UInt128)first * second == result;
        }

        private static (ulong significand, int exponent) OddSignificand(double value)
        {
            ulong bits = BitConverter.DoubleToUInt64Bits(value) & 0x7fffffffffffffffUL;
            int exponent = (int)(bits >> 52);
            ulong fraction = bits & 0x000fffffffffffffUL;
            ulong significand = exponent == 0 ? fraction : fraction | (1UL << 52);
            int trailing = BitOperations.TrailingZeroCount(significand);
            return (significand >> trailing, Math.Max(1, exponent) - 1075 + trailing);
        }
    }
}
