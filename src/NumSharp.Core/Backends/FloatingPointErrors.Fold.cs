using System;
using System.Collections.Generic;
using System.Numerics;
using System.Runtime.CompilerServices;
using NumSharp.Backends.Kernels;

namespace NumSharp.Backends
{
    internal static partial class FloatingPointErrors
    {
        internal static FloatingPointStatus Fold<T>(BinaryOp operation, bool temporal, NPTypeCode operand, bool stationary,
            T left, T right, T result)
            where T : unmanaged
        {
            if (temporal)
            {
                long ticks = Unsafe.BitCast<T, long>(left);
                if (stationary && operand != NPTypeCode.Double && Unsafe.BitCast<T, long>(right) == 0 &&
                    operation is BinaryOp.Divide or BinaryOp.FloorDivide)
                    return FloatingPointStatus.Divide;
                if (ticks == long.MinValue)
                    return FloatingPointStatus.None;
                if (operand == NPTypeCode.Double)
                {
                    double divisor = Unsafe.BitCast<T, double>(right);
                    double quotient = ticks / divisor;
                    if (double.IsFinite(quotient) && (quotient < long.MinValue || quotient >= 0x8000_0000_0000_0000UL))
                        return FloatingPointStatus.Invalid;
                    return Binary((double)ticks, divisor, BinaryOp.Divide);
                }
                return operation == BinaryOp.Mod && Unsafe.BitCast<T, long>(right) == 0
                    ? FloatingPointStatus.Divide : FloatingPointStatus.None;
            }
            if (typeof(T) == typeof(Half))
                return FoldReal(operation, Unsafe.BitCast<T, Half>(left), Unsafe.BitCast<T, Half>(right),
                    Unsafe.BitCast<T, Half>(result));
            if (typeof(T) == typeof(float))
                return FoldReal(operation, Unsafe.BitCast<T, float>(left), Unsafe.BitCast<T, float>(right),
                    Unsafe.BitCast<T, float>(result));
            if (typeof(T) == typeof(double))
                return FoldReal(operation, Unsafe.BitCast<T, double>(left), Unsafe.BitCast<T, double>(right),
                    Unsafe.BitCast<T, double>(result));
            if (typeof(T) == typeof(Complex64))
                return FoldComplex(operation, Unsafe.BitCast<T, Complex64>(left), Unsafe.BitCast<T, Complex64>(right),
                    Unsafe.BitCast<T, Complex64>(result));
            if (typeof(T) == typeof(Complex))
                return FoldComplex(operation, Unsafe.BitCast<T, Complex>(left), Unsafe.BitCast<T, Complex>(right),
                    Unsafe.BitCast<T, Complex>(result));
            if (operation is not (BinaryOp.FloorDivide or BinaryOp.Mod or BinaryOp.Fmod) || typeof(T) == typeof(decimal))
                return FloatingPointStatus.None;
            if (EqualityComparer<T>.Default.Equals(right, default))
                return FloatingPointStatus.Divide;
            if (operation != BinaryOp.FloorDivide)
                return FloatingPointStatus.None;
            if (typeof(T) == typeof(sbyte) && Unsafe.BitCast<T, sbyte>(left) == sbyte.MinValue && Unsafe.BitCast<T, sbyte>(right) == -1 ||
                typeof(T) == typeof(short) && Unsafe.BitCast<T, short>(left) == short.MinValue && Unsafe.BitCast<T, short>(right) == -1 ||
                typeof(T) == typeof(int) && Unsafe.BitCast<T, int>(left) == int.MinValue && Unsafe.BitCast<T, int>(right) == -1 ||
                typeof(T) == typeof(long) && Unsafe.BitCast<T, long>(left) == long.MinValue && Unsafe.BitCast<T, long>(right) == -1)
                return FloatingPointStatus.Overflow;
            return FloatingPointStatus.None;
        }

        private static FloatingPointStatus FoldReal<T>(BinaryOp op, T left, T right, T result)
            where T : unmanaged, IFloatingPointIeee754<T>
        {
            if (op is BinaryOp.CopySign or BinaryOp.Heaviside)
                return FloatingPointStatus.None;
            if (op is BinaryOp.Subtract or BinaryOp.Divide)
                return Binary(left, right, op);
            if (T.IsNaN(result))
            {
                if (op is BinaryOp.LogAddExp or BinaryOp.LogAddExp2)
                    return FloatingPointStatus.Invalid;
                return IsSignalingNaN(left) || IsSignalingNaN(right) || (!T.IsNaN(left) && !T.IsNaN(right))
                    ? FloatingPointStatus.Invalid : FloatingPointStatus.None;
            }

            if (op == BinaryOp.FloorDivide && T.IsFinite(left) && left != T.Zero && right == T.Zero ||
                op == BinaryOp.Power && left == T.Zero && T.IsFinite(right) && right < T.Zero)
                return FloatingPointStatus.Divide;
            if (T.IsInfinity(result) && T.IsFinite(left) && (T.IsFinite(right) || op == BinaryOp.NextAfter))
                return FloatingPointStatus.Overflow;
            if (op == BinaryOp.NextAfter && typeof(T) != typeof(Half) && result != left &&
                (result == T.Zero || T.IsSubnormal(result)))
                return FloatingPointStatus.Underflow;
            if (op == BinaryOp.ATan2 && typeof(T) != typeof(double) && OperatingSystem.IsWindows() &&
                T.IsFinite(left) && left != T.Zero && T.IsPositiveInfinity(right))
                return FloatingPointStatus.Underflow;
            if (T.IsFinite(left) && T.IsFinite(right))
            {
                if (op is BinaryOp.FloorDivide or BinaryOp.Mod && right != T.Zero && typeof(T) != typeof(Half))
                {
                    // npy_divmod computes a quotient even when only the remainder is returned.
                    T multiple = left - left % right;
                    if (multiple == T.Zero && T.IsNegative(left) == T.IsNegative(right))
                        multiple = left;
                    return Binary(multiple, right, BinaryOp.Divide);
                }
                if (typeof(T) != typeof(Half) && op is BinaryOp.LogAddExp or BinaryOp.LogAddExp2 &&
                    T.IsInfinity(left - right))
                    return FloatingPointStatus.Overflow;
                bool tiny = result == T.Zero || T.IsSubnormal(result);
                if (tiny && op == BinaryOp.Power && left != T.Zero && right != T.One)
                    return FloatingPointStatus.Underflow;
                if (tiny && op == BinaryOp.ATan2 && left != T.Zero && right > T.Zero && typeof(T) != typeof(double))
                    return Binary(left, right, BinaryOp.Divide) & FloatingPointStatus.Underflow;
                if (tiny && op == BinaryOp.Hypot && left != T.Zero && right != T.Zero)
                {
                    int scale = typeof(T) == typeof(Half) ? 14 : typeof(T) == typeof(float) ? 126 : 1022;
                    double scaled = double.Hypot(Math.ScaleB(double.CreateChecked(left), scale),
                        Math.ScaleB(double.CreateChecked(right), scale));
                    if (scaled != Math.ScaleB(double.CreateChecked(result), scale))
                        return FloatingPointStatus.Underflow;
                }
                if (op == BinaryOp.LogAddExp)
                {
                    // The binary16 loop computes the exponential in binary32 before narrowing.
                    double threshold = typeof(T) == typeof(double) ? -708.3964185322641 : -87.3365447505531;
                    if (-Math.Abs(double.CreateChecked(left) - double.CreateChecked(right)) < threshold)
                        return FloatingPointStatus.Underflow;
                }
            }
            return FloatingPointStatus.None;
        }

        private static FloatingPointStatus FoldComplex(BinaryOp operation, Complex left, Complex right, Complex result)
        {
            if (operation == BinaryOp.Divide && right == Complex.Zero)
            {
                FloatingPointStatus flags = left.Real == 0 || left.Imaginary == 0
                    ? FloatingPointStatus.Invalid : FloatingPointStatus.None;
                if (double.IsFinite(left.Real) && left.Real != 0 || double.IsFinite(left.Imaginary) && left.Imaginary != 0)
                    flags |= FloatingPointStatus.Divide;
                return flags;
            }
            if (Complex.IsNaN(result) && !Complex.IsNaN(left) && !Complex.IsNaN(right))
                return FloatingPointStatus.Invalid;
            return Complex.IsInfinity(result) && Complex.IsFinite(left) && Complex.IsFinite(right)
                ? FloatingPointStatus.Overflow : FloatingPointStatus.None;
        }
    }
}
