using System;
using NumSharp.Backends.Kernels;
using NumSharp.Backends.Strings;

namespace NumSharp
{
    public partial class MaskedArrayModule
    {
        internal NDMaskedArray RecordPower(NDMaskedRecords records, object other, bool reflected)
        {
            NDArray right = (other as NDMaskedArray)?._mask;
            NDMaskedRecords.CheckComparisonMasks(reflected ? right : records._mask, reflected ? records._mask : right);
            if (reflected && records.typecode != NPTypeCode.Void && other is not null &&
                other.GetType() != typeof(object) && other is not NDMaskedRecords)
                return power(other, records);
            return RecordBinary(records, other, BinaryOp.Power, reflected);
        }

        [NDScopedCovered]
        private TypeError RecordInPlaceArithmeticError(NDMaskedRecords target, object other, NDArray otherMask,
            BinaryOp operation, bool division)
        {
            if (division)
                return new UFuncNoLoopError("absolute", 1, target.dtype.Meta, null);
            if (otherMask is not null)
            {
                if (target._mask is null)
                {
                    if (otherMask.dtype.RecordLayout is not null)
                        return RecordMaskBooleanCastError(otherMask);
                    if (np.any(otherMask))
                        target.EnsureMask();
                }
                if (target._mask is { } ownMask && (ownMask.dtype.RecordLayout is not null || otherMask.dtype.RecordLayout is not null))
                    return new UFuncNoLoopError("add", 2, NDRecArray.OperatorDType(ownMask), NDRecArray.OperatorDType(otherMask), null);
                MergeArithmeticMask(target, otherMask, skipEmpty: true);
            }
            if (target._mask is { } recordMask && recordMask.dtype.RecordLayout is not null)
                return RecordWhereError(recordMask, other);
            if (other is null || other.GetType() == typeof(object))
            {
                string name = operation == BinaryOp.Add ? "add" : operation == BinaryOp.Subtract ? "subtract" : "multiply";
                return new UFuncOutputCastingError(name, 1, "same_kind", PyDescrPlaceholder.ObjectDescr,
                    NDRecArray.OperatorDType(target._data), 2);
            }
            NDArray right = StrongBareScalar(other, AsData(other));
            if (right.dtype.RecordLayout is not null)
                return new DTypePromotionError("invalid type promotion with structured datatype(s).");
            return NDRecArray.NoRecordBinaryLoop(operation, target._data, right, leftRecord: true);
        }

        private static TypeError RecordWhereError(NDArray mask, object other)
        {
            NDArray array = other is NDMaskedArray masked ? masked._data : other as NDArray;
            if (array?.dtype.RecordLayout is not null)
                return new DTypePromotionError("invalid type promotion with structured datatype(s).");
            return RecordMaskBooleanCastError(mask);
        }

        private static TypeError RecordMaskBooleanCastError(NDArray mask)
        {
            string descriptor = UFuncTypeError.DescrRepr(NDRecArray.OperatorDType(mask));
            return new TypeError($"Iterator operand 1 dtype could not be cast from {descriptor} to dtype('bool') according to the rule 'unsafe'");
        }

        private object RecordEquality(NDMaskedArray source, object other, bool equals)
        {
            bool recordSubtype = source is NDMaskedRecords;
            using NDScope scope = NDScope.Open();
            NDArray leftMask = source._mask;
            NDArray rightMask = (other as NDMaskedArray)?._mask;
            NDMaskedRecords.CheckComparisonMasks(leftMask, rightMask);
            NDArray inputMask = leftMask ?? rightMask;
            bool structuredMask = inputMask?.dtype.RecordLayout is not null;
            if (other is null)
                throw new TypeError(structuredMask
                    ? "int() argument must be a string, a bytes-like object or a real number, not 'NoneType'"
                    : "Cannot compare structured or void to non-void arrays.");
            NDArray right = other is NDMaskedArray masked ? masked._data : NDArray.FromPythonOperand(other);
            Shape shape = structuredMask ? np.broadcast_shapes(source.Shape, right.Shape) : default;
            if (right.typecode != NPTypeCode.Void)
                throw new TypeError(structuredMask && NDStringUfuncs.IsVString(right) ? "Casting from StringDType to a structured dtype is not supported."
                    : "Cannot compare structured or void to non-void arrays.");

            NDArray left = source._data;
            NDArray fullyMasked;
            if (structuredMask)
            {
                DType maskType = inputMask.dtype;
                NDArray combined = leftMask is not null && rightMask is not null ? WrapMaskOr(leftMask, rightMask) : inputMask;
                left = np.broadcast_to(left, shape).copy('K');
                NDArray fill = right.dtype == left.dtype ? right : StructuredFillValue(right, left.dtype);
                NDRecordMask.FillRecordFromMask(left, left.dtype, 0, combined, maskType, 0, fill, 0);

                // NumPy reduces the field mask by comparing it to an all-true record.
                NDArray full = np.zeros(Shape.Scalar, maskType);
                NDRecordMask.CopyMaskFields(full, maskType, 0, NDArray.Scalar(true), DType.Boolean, 0);
                fullyMasked = NDRecArray.CompareStructuredArrays(combined, full, equals: true);
            }
            else
            {
                fullyMasked = mask_or(leftMask ?? nomask, rightMask ?? nomask, copy: true);
                if (ReferenceEquals(fullyMasked, nomask))
                    fullyMasked = null;
                else if (ReferenceEquals(fullyMasked, leftMask) || ReferenceEquals(fullyMasked, rightMask))
                    fullyMasked = fullyMasked.copy('K');
            }

            NDArray check = NDRecArray.CompareStructuredArrays(left, right, equals, preserveRecordResult: recordSubtype);
            if (!recordSubtype && check.IsNumPyScalar)
                return fullyMasked is not null && (bool)fullyMasked ? NDMasked : scope.Returns(check);
            shape = check.Shape;
            if (fullyMasked is not null)
            {
                // The mask comparison is evaluated before where selects the masked rows.
                if (structuredMask && leftMask is null)
                    throw new TypeError("Cannot compare structured or void to non-void arrays.");
                if (!fullyMasked.Shape.dimensions.AsSpan().SequenceEqual(shape.dimensions))
                    fullyMasked = np.broadcast_to(fullyMasked, shape).copy('C');
                if (np.any(fullyMasked))
                {
                    NDArray sameMask = structuredMask
                        ? NDRecArray.CompareStructuredArrays(leftMask, rightMask ?? np.zeros(Shape.Scalar, inputMask.dtype), equals)
                        : equals ? np.equal(leftMask ?? nomask, rightMask ?? nomask)
                            : np.not_equal(leftMask ?? nomask, rightMask ?? nomask);
                    np.copyto(check, sameMask, where: fullyMasked);
                }
            }
            NDMaskedArray result = recordSubtype ? new NDMaskedRecords(check, fullyMasked) : new NDMaskedArray(check, fullyMasked);
            result.UpdateFrom(source);
            if (source._fill_value is { } fillValue)
                result._fill_value = NDMaskedArray.ConvertFinalizeFill(fillValue, DType.Boolean);
            return Yield(scope, result);
        }
    }
}
