using System;
using System.Runtime.CompilerServices;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Kernels;
using NumSharp.Backends.Strings;
using NumSharp.Backends.Temporal;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        private static unsafe IndexedAtTransfer IndexedTemporalUnitCast(DType from, DType to)
        {
            TemporalCasting.UnitConversion conversion = new(from, to);
            return (source, destination) =>
                Unsafe.WriteUnaligned(destination, conversion.Convert(Unsafe.ReadUnaligned<long>(source)));
        }

        private static unsafe (DType Left, DType Right, DType Output, NDInnerLoopFunc Kernel) ResolveIndexedTemporal(
            DType left, DType right, BinaryOp op)
        {
            bool leftTemporal = IsTemporal(left), rightTemporal = IsTemporal(right);
            bool leftDate = left.kind == 'M', rightDate = right.kind == 'M';
            bool leftInteger = left.kind is 'i' or 'u' or 'b';
            bool rightInteger = right.kind is 'i' or 'u' or 'b';
            string name = UfuncName(op);
            if (op is BinaryOp.BitwiseAnd or BinaryOp.BitwiseOr or BinaryOp.BitwiseXor)
                throw IndexedSafeLoopError(name);
            if (op is BinaryOp.Minimum or BinaryOp.FMin or BinaryOp.FMax)
            {
                if (!(leftTemporal && rightTemporal || leftTemporal && !leftDate && rightInteger && right.typecode != NPTypeCode.UInt64 ||
                      rightTemporal && !rightDate && leftInteger && left.typecode != NPTypeCode.UInt64))
                    throw NDStringUfuncs.VStringNoLoop(name, [left.Meta, right.Meta]);

                DType common;
                if (leftTemporal && rightTemporal && leftDate != rightDate)
                {
                    DatetimeMetaData units = DatetimeMetaData.GreatestCommonDivisor(
                        left.DatetimeMetadata.Value, right.DatetimeMetadata.Value,
                        strictWithNonlinearUnits1: false, strictWithNonlinearUnits2: false);
                    common = DTypeRegistry.DateTime64.Descr(units);
                }
                else
                    common = leftTemporal && rightTemporal ? DTypePromotion.PromoteTypes(left, right) : leftTemporal ? left : right;
                NDInnerLoopFunc kernel = op switch
                {
                    BinaryOp.Minimum => static (p, _, _, _) =>
                        *(long*)p[2] = Math.Min(*(long*)p[0], *(long*)p[1]),
                    BinaryOp.FMin => static (p, _, _, _) =>
                        *(long*)p[2] = *(long*)p[0] == long.MinValue ? *(long*)p[1]
                            : *(long*)p[1] == long.MinValue ? *(long*)p[0] : Math.Min(*(long*)p[0], *(long*)p[1]),
                    _ => static (p, _, _, _) =>
                        *(long*)p[2] = Math.Max(*(long*)p[0], *(long*)p[1])
                };
                return (common, common, common, kernel);
            }
            if (op == BinaryOp.Subtract && (leftDate || !rightDate) &&
                (leftTemporal || leftInteger) && (rightTemporal || rightInteger))
            {
                DatetimeMetaData units = leftTemporal && rightTemporal
                    ? DatetimeMetaData.GreatestCommonDivisor(left.DatetimeMetadata.Value, right.DatetimeMetadata.Value,
                        strictWithNonlinearUnits1: !leftDate && !rightDate, strictWithNonlinearUnits2: !leftDate && !rightDate)
                    : (left.DatetimeMetadata ?? right.DatetimeMetadata).Value;
                DType delta = DTypeRegistry.TimeDelta64.Descr(units);
                DType date = DTypeRegistry.DateTime64.Descr(units);
                return (leftDate ? date : delta, rightDate ? date : delta, leftDate && !rightDate ? date : delta,
                    TemporalBinaryLoop<TemporalSubtract>);
            }
            if (!leftDate && !rightDate)
            {
                if (leftTemporal && rightTemporal && op is BinaryOp.Divide or BinaryOp.Mod)
                {
                    DType common = DTypePromotion.PromoteTypes(left, right);
                    return op == BinaryOp.Mod
                        ? (common, common, common, IndexedTimeDeltaRemainder)
                        : (common, common, DType.Double, IndexedTimeDeltaRatio);
                }

                if (op == BinaryOp.Multiply && leftTemporal != rightTemporal)
                {
                    DType number = leftTemporal ? right : left;
                    DType delta = leftTemporal ? left : right;
                    if (number.kind == 'f')
                        return leftTemporal
                            ? (delta, DType.Double, delta, static (p, _, _, _) =>
                                *(long*)p[2] = MultiplyTimeDelta(*(long*)p[0], *(double*)p[1]))
                            : (DType.Double, delta, delta, static (p, _, _, _) =>
                                *(long*)p[2] = MultiplyTimeDelta(*(long*)p[1], *(double*)p[0]));
                    if (number.kind is 'i' or 'u' or 'b')
                        return leftTemporal
                            ? (delta, DType.Int64, delta, static (p, _, _, _) =>
                                *(long*)p[2] = MultiplyTimeDelta(*(long*)p[0], *(long*)p[1], true))
                            : (DType.Int64, delta, delta, static (p, _, _, _) =>
                                *(long*)p[2] = MultiplyTimeDelta(*(long*)p[1], *(long*)p[0], false));
                }
                if (op == BinaryOp.Divide && leftTemporal && !rightTemporal)
                {
                    if (right.kind == 'f')
                        return (left, DType.Double, left, static (p, _, _, _) =>
                            *(long*)p[2] = *(long*)p[0] == long.MinValue ? long.MinValue
                                : TimeDeltaTicks(*(long*)p[0] / *(double*)p[1]));
                    if (right.kind is 'i' or 'u')
                        return (left, DType.Int64, left, static (p, _, _, _) =>
                            *(long*)p[2] = *(long*)p[0] == long.MinValue || *(long*)p[1] == 0
                                ? long.MinValue : *(long*)p[0] / *(long*)p[1]);
                }
            }
            throw new UFuncBinaryResolutionError(name, left, right);
        }

        private static long MultiplyTimeDelta(long ticks, long multiplier, bool deltaFirst)
        {
            if (ticks == long.MinValue)
                return long.MinValue;
            Int128 product = (Int128)ticks * multiplier;
            if (product <= long.MinValue || product > long.MaxValue)
                throw new OverflowError(deltaFirst ? "Overflow in timedelta64 * int64 multiplication"
                    : "Overflow in int64 * timedelta64 multiplication");
            return (long)product;
        }

        private static long MultiplyTimeDelta(long ticks, double multiplier)
            => ticks == long.MinValue ? long.MinValue : TimeDeltaTicks(ticks * multiplier);

        private static long TimeDeltaTicks(double value)
            => value > long.MinValue && value < 9223372036854775808d ? (long)value : long.MinValue;

        private static unsafe void IndexedTimeDeltaRatio(void** p, long* strides, long count, void* context)
        {
            long a = *(long*)p[0], b = *(long*)p[1];
            *(double*)p[2] = a == long.MinValue || b == long.MinValue ? double.NaN : (double)a / b;
        }

        private static unsafe void IndexedTimeDeltaRemainder(void** p, long* strides, long count, void* context)
        {
            long a = *(long*)p[0], b = *(long*)p[1];
            if (a == long.MinValue || b is 0 or long.MinValue)
            {
                *(long*)p[2] = long.MinValue;
                return;
            }
            long remainder = a % b;
            *(long*)p[2] = remainder == 0 || (a > 0) == (b > 0) ? remainder : remainder + b;
        }
    }
}
