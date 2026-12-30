using System;
using System.Numerics;
using NumSharp.Backends.Kernels;

namespace NumSharp.Backends
{
    internal static partial class FloatingPointErrors
    {
        internal unsafe delegate FloatingPointStatus IndexedStatus(void** operands);

        internal static unsafe IndexedStatus IndexedCheck(DType left, DType right, DType target,
            BinaryOp binary, UnaryOp? unary)
        {
            if (unary is { } unaryOperation && unaryOperation != UnaryOp.Square)
                return IndexedUnaryCheck(left, target, unaryOperation);

            if (!unary.HasValue && binary == BinaryOp.Ldexp)
                return (left.typecode, right.typecode) switch
                {
                    (NPTypeCode.Half, NPTypeCode.Int32) => IndexedLdexpStatus<Half, int>(target),
                    (NPTypeCode.Half, _) => IndexedLdexpStatus<Half, long>(target),
                    (NPTypeCode.Single, NPTypeCode.Int32) => IndexedLdexpStatus<float, int>(target),
                    (NPTypeCode.Single, _) => IndexedLdexpStatus<float, long>(target),
                    (NPTypeCode.Double, NPTypeCode.Int32) => IndexedLdexpStatus<double, int>(target),
                    _ => IndexedLdexpStatus<double, long>(target)
                };
            if (!unary.HasValue && IndexedAdditionalCheck(left, right, target, binary) is { } additional)
                return additional;
            if (left.kind == 'm' && binary is BinaryOp.Divide or BinaryOp.Mod)
            {
                if (binary == BinaryOp.Mod || right.kind == 'i')
                    return static p => *(long*)p[1] == 0 && *(long*)p[0] != long.MinValue
                        ? FloatingPointStatus.Divide : FloatingPointStatus.None;
                if (right.kind == 'f')
                    return static p => TimeDeltaDivisionStatus(*(long*)p[0], *(double*)p[1]);
                return static p => *(long*)p[1] == 0 && *(long*)p[0] != long.MinValue
                    ? TimeDeltaDivisionStatus(*(long*)p[0], 0) | FloatingPointStatus.Invalid
                    : FloatingPointStatus.None;
            }
            if (binary == BinaryOp.Mod && left.kind is 'i' or 'u')
            {
                return left.itemsize switch
                {
                    1 => IntegerRemainderStatus<byte>,
                    2 => IntegerRemainderStatus<ushort>,
                    4 => IntegerRemainderStatus<uint>,
                    _ => IntegerRemainderStatus<ulong>
                };
            }

            if (unary != UnaryOp.Square && binary is not (BinaryOp.Multiply or BinaryOp.Subtract or BinaryOp.Divide or BinaryOp.Mod))
                return null;

            bool castsToInteger = target.kind is 'i' or 'u';
            return left.typecode switch
            {
                NPTypeCode.Half => IndexedCheckReal<Half>(binary, unary, castsToInteger, target),
                NPTypeCode.Single => IndexedCheckReal<float>(binary, unary, castsToInteger, target),
                NPTypeCode.Double => IndexedCheckReal<double>(binary, unary, castsToInteger, target),
                _ => null
            };
        }

        private static unsafe IndexedStatus IndexedCheckReal<T>(BinaryOp binary, UnaryOp? unary,
            bool castsToInteger, DType target, bool additional = false) where T : unmanaged, IFloatingPointIeee754<T>
        {
            if (unary == UnaryOp.Square)
                return static p => Unary(*(T*)p[0], UnaryOp.Square);
            if (unary.HasValue)
                return null;
            // NumPy narrows the native float-to-integer conversion afterward. A value such
            // as 130 into int8 wraps without setting Invalid.
            int conversionBits = Math.Max(32, target.itemsize * 8);
            if (target.kind == 'u' && target.itemsize == sizeof(uint))
                conversionBits = 64;
            double lowerBound = -Math.ScaleB(1, conversionBits - 1);
            double upperBound = Math.ScaleB(1, target.typecode == NPTypeCode.UInt64 ? 64 : conversionBits - 1);
            return p =>
            {
                T left = *(T*)p[0], right = *(T*)p[1], output = *(T*)p[2];
                FloatingPointStatus status = additional ? IndexedAdditionalRealStatus(left, right, output, binary)
                    : binary == BinaryOp.Mod
                    ? T.IsNaN(output) && !T.IsNaN(left) && !T.IsNaN(right)
                        ? FloatingPointStatus.Invalid : FloatingPointStatus.None
                    : Binary(left, right, binary);
                if (castsToInteger)
                {
                    double integral = Math.Truncate(double.CreateChecked(output));
                    if (!(integral >= lowerBound && integral < upperBound))
                        status |= FloatingPointStatus.Invalid;
                }
                return status;
            };
        }

        private static unsafe FloatingPointStatus IntegerRemainderStatus<T>(void** p) where T : unmanaged, IBinaryInteger<T>
            => *(T*)p[1] == T.Zero ? FloatingPointStatus.Divide : FloatingPointStatus.None;

        private static FloatingPointStatus TimeDeltaDivisionStatus(long left, double right)
            => right != 0 || left == long.MinValue ? FloatingPointStatus.None
                : left == 0 ? FloatingPointStatus.Invalid : FloatingPointStatus.Divide;
    }
}
