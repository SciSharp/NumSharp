using System;
using System.Numerics;
using NumSharp.Backends.Kernels;

namespace NumSharp.Backends
{
    internal static partial class FloatingPointErrors
    {
        private static unsafe IndexedStatus IndexedAdditionalCheck(DType left, DType right, DType target, BinaryOp operation)
        {
            if (operation == BinaryOp.FloorDivide && left.kind == 'm')
            {
                return right.kind switch
                {
                    'm' => static p => *(long*)p[1] == 0 ? FloatingPointStatus.Divide
                        : *(long*)p[0] == long.MinValue || *(long*)p[1] == long.MinValue
                            ? FloatingPointStatus.Invalid : FloatingPointStatus.None,
                    'i' => IntegerRemainderStatus<long>,
                    _ => static p => TimeDeltaDivisionStatus(*(long*)p[0], *(double*)p[1])
                };
            }
            if (operation is BinaryOp.FloorDivide or BinaryOp.Fmod && left.kind is 'i' or 'u')
            {
                if (operation == BinaryOp.FloorDivide && left.kind == 'i')
                {
                    return left.itemsize switch
                    {
                        1 => IntegerFloorStatus<sbyte>,
                        2 => IntegerFloorStatus<short>,
                        4 => IntegerFloorStatus<int>,
                        _ => IntegerFloorStatus<long>
                    };
                }
                return left.itemsize switch
                {
                    1 => IntegerRemainderStatus<byte>,
                    2 => IntegerRemainderStatus<ushort>,
                    4 => IntegerRemainderStatus<uint>,
                    _ => IntegerRemainderStatus<ulong>
                };
            }
            if (operation is not (BinaryOp.FloorDivide or BinaryOp.Fmod or BinaryOp.Power or BinaryOp.FloatPower or
                BinaryOp.Hypot or BinaryOp.ATan2 or BinaryOp.LogAddExp or BinaryOp.LogAddExp2 or BinaryOp.NextAfter or
                BinaryOp.Heaviside or BinaryOp.CopySign))
                return null;
            bool castsToInteger = target.kind is 'i' or 'u';
            return left.typecode switch
            {
                NPTypeCode.Half => IndexedCheckReal<Half>(operation, null, castsToInteger, target, additional: true),
                NPTypeCode.Single => IndexedCheckReal<float>(operation, null, castsToInteger, target, additional: true),
                NPTypeCode.Double => IndexedCheckReal<double>(operation, null, castsToInteger, target, additional: true),
                NPTypeCode.Complex64 when operation is BinaryOp.Power or BinaryOp.FloatPower =>
                    static p => ComplexPowerStatus(*(Complex64*)p[0], *(Complex64*)p[1], *(Complex64*)p[2], single: true),
                NPTypeCode.Complex when operation is BinaryOp.Power or BinaryOp.FloatPower =>
                    static p => ComplexPowerStatus(*(Complex*)p[0], *(Complex*)p[1], *(Complex*)p[2]),
                _ => null
            };
        }

        private static unsafe FloatingPointStatus IntegerFloorStatus<T>(void** p)
            where T : unmanaged, IBinaryInteger<T>, IMinMaxValue<T>
        {
            T a = *(T*)p[0], b = *(T*)p[1];
            return b == T.Zero ? FloatingPointStatus.Divide
                : a == T.MinValue && b == -T.One ? FloatingPointStatus.Overflow : FloatingPointStatus.None;
        }

        private static FloatingPointStatus IndexedAdditionalRealStatus<T>(T a, T b, T result, BinaryOp op)
            where T : unmanaged, IFloatingPointIeee754<T>
        {
            if (op is BinaryOp.CopySign or BinaryOp.ATan2)
                return FloatingPointStatus.None;
            if (op == BinaryOp.Heaviside)
                return IsSignalingNaN(a) ? FloatingPointStatus.Invalid : FloatingPointStatus.None;
            if (op == BinaryOp.NextAfter)
            {
                if (a == b || T.IsNaN(a) || T.IsNaN(b))
                    return FloatingPointStatus.None;
                return T.IsInfinity(result) ? FloatingPointStatus.Overflow
                    : T.Abs(result) < NormalBoundary<T>.Min ? FloatingPointStatus.Underflow : FloatingPointStatus.None;
            }
            if (op == BinaryOp.FloorDivide)
            {
                if (T.IsNaN(result) && !T.IsNaN(a) && !T.IsNaN(b))
                    return FloatingPointStatus.Invalid;
                return Binary(a, b, BinaryOp.Divide);
            }
            if (op == BinaryOp.Fmod)
                return IsSignalingNaN(a) || IsSignalingNaN(b) || T.IsNaN(result) && !T.IsNaN(a) && !T.IsNaN(b)
                    ? FloatingPointStatus.Invalid : FloatingPointStatus.None;
            if (op == BinaryOp.Power && typeof(T) != typeof(Half))
            {
                if (b == T.One || b == T.Zero)
                    return FloatingPointStatus.None;
                if (b == -T.One) return Binary(T.One, a, BinaryOp.Divide);
                if (b == T.One + T.One) return Binary(a, a, BinaryOp.Multiply);
            }
            if (IsSignalingNaN(a) || IsSignalingNaN(b) || T.IsNaN(result) && !T.IsNaN(a) && !T.IsNaN(b))
                return FloatingPointStatus.Invalid;
            if (!T.IsFinite(a) || !T.IsFinite(b))
                return FloatingPointStatus.None;
            if (T.IsInfinity(result))
                return a == T.Zero && b < T.Zero && op is BinaryOp.Power or BinaryOp.FloatPower
                    ? FloatingPointStatus.Divide : FloatingPointStatus.Overflow;
            if (op is BinaryOp.LogAddExp or BinaryOp.LogAddExp2)
            {
                T difference = a - b;
                if (T.IsInfinity(difference))
                    return FloatingPointStatus.Overflow;
                if (op == BinaryOp.LogAddExp && T.Exp(-T.Abs(difference)) < NormalBoundary<T>.Min)
                    return FloatingPointStatus.Underflow;
            }
            return FloatingPointStatus.None;
        }

        private static FloatingPointStatus ComplexPowerStatus(Complex a, Complex b, Complex result, bool single = false)
        {
            if (a == Complex.Zero && b != Complex.Zero && !(b.Real > 0))
                return FloatingPointStatus.Invalid;
            bool invalid = Complex.IsNaN(result) && !Complex.IsNaN(a) && !Complex.IsNaN(b);
            if (Complex.IsFinite(a) && Complex.IsFinite(b) && a != Complex.Zero)
            {
                if (invalid)
                    return FloatingPointStatus.Overflow | FloatingPointStatus.Invalid;
                if (Complex.IsInfinity(result))
                    return FloatingPointStatus.Overflow;
                if (result == Complex.Zero && b != Complex.One)
                {
                    if (b.Imaginary == 0 && b.Real is < 0 and > -100 && b.Real == Math.Truncate(b.Real))
                    {
                        Complex power = single
                            ? Utilities.NDComplexMath.Power64((Complex64)a, new Complex64((float)-b.Real, 0))
                            : DirectILKernelGenerator.ComplexPowNumPy(a, new Complex(-b.Real, 0));
                        double max = Math.Max(Math.Abs(power.Real), Math.Abs(power.Imaginary));
                        double min = Math.Min(Math.Abs(power.Real), Math.Abs(power.Imaginary));
                        double denominator = max + min * (min / max);
                        if (double.IsInfinity(max) || denominator > (single ? float.MaxValue : double.MaxValue))
                            return FloatingPointStatus.Overflow;
                    }
                    return FloatingPointStatus.Underflow;
                }
            }
            return invalid ? FloatingPointStatus.Invalid : FloatingPointStatus.None;
        }
    }
}
