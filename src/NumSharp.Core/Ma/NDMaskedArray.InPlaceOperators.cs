using System;
using NumSharp.Backends;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Kernels;

namespace NumSharp
{
    public partial class NDMaskedArray
    {
        /// <summary>Adds to this array while preserving the data of masked elements.</summary>
        public NDMaskedArray __iadd__(object other) => np.ma.InPlaceArithmetic(this, other, BinaryOp.Add);

        /// <summary>Subtracts from this array while preserving the data of masked elements.</summary>
        public NDMaskedArray __isub__(object other) => np.ma.InPlaceArithmetic(this, other, BinaryOp.Subtract);

        /// <summary>Multiplies this array while preserving the data of masked elements.</summary>
        public NDMaskedArray __imul__(object other) => np.ma.InPlaceArithmetic(this, other, BinaryOp.Multiply);

        /// <summary>Divides this array in place and masks denominators outside the safe domain.</summary>
        public NDMaskedArray __itruediv__(object other) => np.ma.InPlaceArithmetic(this, other, BinaryOp.Divide);

        /// <summary>Floor-divides this array in place and masks denominators outside the safe domain.</summary>
        public NDMaskedArray __ifloordiv__(object other) => np.ma.InPlaceArithmetic(this, other, BinaryOp.FloorDivide);

        /// <summary>Raises this array to a power in place and masks invalid results.</summary>
        public NDMaskedArray __ipow__(object other) => np.ma.InPlacePower(this, other);

        /// <summary>Writes the floored remainder and propagates the operand masks.</summary>
        public NDMaskedArray __imod__(object other) => np.ma.InPlaceWrappedBinary(this, other, BinaryOp.Mod);

        /// <summary>Applies bitwise AND in place and propagates the operand masks.</summary>
        public NDMaskedArray __iand__(object other) => np.ma.InPlaceWrappedBinary(this, other, BinaryOp.BitwiseAnd);

        /// <summary>Applies bitwise OR in place and propagates the operand masks.</summary>
        public NDMaskedArray __ior__(object other) => np.ma.InPlaceWrappedBinary(this, other, BinaryOp.BitwiseOr);

        /// <summary>Applies bitwise XOR in place and propagates the operand masks.</summary>
        public NDMaskedArray __ixor__(object other) => np.ma.InPlaceWrappedBinary(this, other, BinaryOp.BitwiseXor);

        /// <summary>Shifts the data left in place and propagates the operand masks.</summary>
        public NDMaskedArray __ilshift__(object other) => np.ma.InPlaceWrappedBinary(this, other, BinaryOp.LeftShift);

        /// <summary>Shifts the data right in place and propagates the operand masks.</summary>
        public NDMaskedArray __irshift__(object other) => np.ma.InPlaceWrappedBinary(this, other, BinaryOp.RightShift);

        /// <summary>Writes the raw matrix product in place and propagates the operand masks.</summary>
        public NDMaskedArray __imatmul__(object other) => np.ma.InPlaceMatmul(this, other);
    }

    public partial class MaskedArrayModule
    {
        internal NDMaskedArray InPlaceArithmetic(NDMaskedArray target, object other, BinaryOp operation)
        {
            if (target is NDMaskedConstant)
                return target;
            using NDScope scope = NDScope.Open();
            NDArray data = target._data;
            NDArray otherMask = (other as NDMaskedArray)?._mask;
            bool division = operation is BinaryOp.Divide or BinaryOp.FloorDivide;
            if (target is NDMaskedRecords records && records.typecode == NPTypeCode.Void)
                throw RecordInPlaceArithmeticError(records, other, otherMask, operation, division);
            // add/subtract/multiply mutate the current mask before converting the RHS.
            if (!division)
                MergeArithmeticMask(target, otherMask, skipEmpty: true);
            if (other is null || other.GetType() == typeof(object))
            {
                if (division)
                {
                    // _DomainSafeDivide reads the numerator through absolute first.
                    _ = ScaledDivideMagnitude(data);
                    throw new TypeError(other is null ? "bad operand type for abs(): 'NoneType'" : "bad operand type for abs(): 'object'");
                }
                return WriteMaskedArithmetic(target, other, operation);
            }
            NDArray right = StrongBareScalar(other, AsData(other));
            if (division)
            {
                NDArray domain = SafeDivideDomain(data, right);
                NDArray mask = MaskOrShrunk(otherMask, domain);
                MergeArithmeticMask(target, mask, skipEmpty: false);
            }
            int identity = operation is BinaryOp.Add or BinaryOp.Subtract ? 0 : 1;
            NDArray prepared = FilledInPlaceOperand(data, right, target._mask, identity);
            return WriteMaskedArithmetic(target, prepared, operation);
        }

        private static NDMaskedArray WriteMaskedArithmetic(NDMaskedArray target, object right, BinaryOp operation)
        {
            NDArray data = target._data;
            _ = operation switch
            {
                BinaryOp.Add => data.__iadd__(right),
                BinaryOp.Subtract => data.__isub__(right),
                BinaryOp.Multiply => data.__imul__(right),
                BinaryOp.Divide => data.__itruediv__(right),
                _ => data.__ifloordiv__(right)
            };
            return target;
        }

        internal NDMaskedArray InPlacePower(NDMaskedArray target, object other)
        {
            if (target is NDMaskedConstant)
                return target;
            using NDScope scope = NDScope.Open();
            NDArray data = target._data;
            if (target is NDMaskedRecords { _mask: { } recordMask } && recordMask.dtype.RecordLayout is not null)
                throw RecordWhereError(recordMask, other);
            if (target is NDMaskedRecords && data.dtype.RecordLayout is not null &&
                (other is NDMaskedArray masked ? masked._data : other as NDArray)?.dtype.RecordLayout is not null)
                throw new DTypePromotionError("invalid type promotion with structured datatype(s).");
            if (other is null || other.GetType() == typeof(object))
            {
                data.__ipow__(other);
                return target;
            }
            NDArray right = StrongBareScalar(other, AsData(other));
            NDArray prepared = FilledInPlaceOperand(data, right, target._mask, 1);
            using (FloatingPointErrors.IgnoreDomainErrors())
                data.__ipow__(prepared);

            NDArray invalid = NonFiniteMask(data);
            if (invalid is not null && np.any(invalid))
            {
                MergeArithmeticMask(target, invalid, skipEmpty: false);
                np.copyto(data, NDArray.FromPythonOperand(target.fill_value), where: invalid);
            }
            NDArray otherMask = (other as NDMaskedArray)?._mask;
            NDArray newMask = invalid is not null ? MaskOrShrunk(otherMask, invalid)
                : otherMask is not null && np.any(otherMask) ? np.broadcast_to(otherMask, data.Shape).copy() : null;
            NDArray mask = MaskOrShrunk(target._mask, newMask);
            target._mask = ReferenceEquals(target._mask, mask) ? mask : Own(mask);
            return target;
        }

        internal NDMaskedArray InPlaceWrappedBinary(NDMaskedArray target, object other, BinaryOp operation)
        {
            if (target is NDMaskedConstant)
                throw new ValueError("output array is read-only");
            using NDScope scope = NDScope.Open();
            NDArray data = target._data;
            object right = other is NDMaskedArray masked ? masked._data : other;
            _ = operation switch
            {
                BinaryOp.Mod => data.__imod__(right),
                BinaryOp.BitwiseAnd => data.__iand__(right),
                BinaryOp.BitwiseOr => data.__ior__(right),
                BinaryOp.BitwiseXor => data.__ixor__(right),
                BinaryOp.LeftShift => data.__ilshift__(right),
                _ => data.__irshift__(right)
            };
            NDArray otherMask = (other as NDMaskedArray)?._mask;
            NDArray mask = MaskOrShrunk(target._mask, otherMask);
            if (operation == BinaryOp.Mod)
            {
                NDArray domain = SafeDivideDomain(data, StrongBareScalar(other, AsData(other)));
                // _DomainSafeDivide views the already-mutated dividend as a plain array.
                if (np.any(domain))
                {
                    np.copyto(data, NDArray.PythonLiteral(1), where: domain);
                    mask = Or(mask, domain);
                }
            }
            ReplaceInPlaceWrapMask(target, mask, otherMask);
            return target;
        }

        internal NDMaskedArray InPlaceMatmul(NDMaskedArray target, object other)
        {
            if (target is NDMaskedConstant)
                throw new ValueError("output array is read-only");
            using NDScope scope = NDScope.Open();
            target._data.__imatmul__(other is NDMaskedArray masked ? masked._data : other);
            // The operands' masks broadcast against each other independently of
            // the product's core dimensions (MaskedArray.__array_wrap__).
            NDArray combined;
            try
            {
                combined = mask_or(getmaskarray(target), getmaskarray(other));
            }
            catch
            {
                // NumPy detaches its old mask before broadcasting the operands.
                if (target._mask is not null)
                    target._mask = Own(target._mask.copy());
                throw;
            }
            ReplaceInPlaceWrapMask(target, ReferenceEquals(combined, nomask) ? null : combined, (other as NDMaskedArray)?._mask);
            return target;
        }

        private static void MergeArithmeticMask(NDMaskedArray target, NDArray incoming, bool skipEmpty)
        {
            if (incoming is null)
                return;
            if (target._mask is null && (!skipEmpty || np.any(incoming)))
            {
                if (skipEmpty)
                    target._mask = Own(np.zeros(new Shape(target._data.Shape.dimensions, copy: false), DType.Boolean));
                else
                {
                    target._mask = Own(incoming.copy());
                    return;
                }
            }
            target._mask?.__ior__(incoming);
        }

        private static NDArray FilledInPlaceOperand(NDArray output, NDArray right, NDArray mask, int value)
        {
            if (right.dtype.kind == 'M')
                throw new ValueError("Converting an integer to a NumPy datetime requires a specified unit");
            if (mask is not null)
            {
                NDArray fill = right.dtype.kind switch
                {
                    'S' => NDArray.WritableScalar(Array.Empty<byte>(), right.dtype),
                    'U' or 'T' => NDArray.WritableScalar(value == 0 ? "0" : "1", right.dtype),
                    'm' => NDArray.WritableScalar(new TimeDelta64Value(value), right.dtype),
                    _ => NDArray.WritableScalar(value, right.dtype)
                };
                if (right.dtype.kind == 'm')
                {
                    Shape shape = DefaultEngine.Broadcast(mask.Shape, right.Shape).LeftShape;
                    NDArray result = new(right.dtype, shape.Clean(), fillZeros: false);
                    np.copyto(result, right);
                    np.copyto(result, fill, where: mask);
                    return result;
                }
                return np.where(mask, fill, right);
            }
            // np.where(nomask, ..., right) normally copies the RHS. A disjoint
            // operand can be read as-is. Snapshot aliases for failure ordering.
            return NDMemOverlap.SolveMayShareMemory(output, right, 1) == MemOverlap.No ? right : right.copy('K');
        }

        private static void ReplaceInPlaceWrapMask(NDMaskedArray target, NDArray mask, NDArray otherMask)
        {
            bool borrowed = ReferenceEquals(mask, target._mask) || ReferenceEquals(mask, otherMask);
            target._mask = mask is null ? null : Own(borrowed ? mask.copy() : mask);
            target._sharedmask = false;
        }
    }
}
