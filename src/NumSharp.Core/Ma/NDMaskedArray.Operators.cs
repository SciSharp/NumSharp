using NumSharp.Backends.Iteration;
using NumSharp.Backends.Kernels;
using NumSharp.Backends.Strings;

namespace NumSharp
{
    public partial class NDMaskedArray
    {
        /// <summary>Applies absolute value to the stored data and preserves the mask.</summary>
        public NDMaskedArray __abs__() => this is NDMaskedRecords && typecode == NPTypeCode.Void
            ? throw new UFuncNoLoopError("absolute", 1, dtype.Meta, null)
            : PreserveRecordClass(np.ma.UfuncOperator(this, static data => data.__abs__()));

        /// <summary>Applies unary plus to the stored data and preserves the mask.</summary>
        public NDMaskedArray __pos__() => this is NDMaskedRecords && typecode is NPTypeCode.Void or NPTypeCode.Boolean
            ? throw new UFuncNoLoopError("positive", 1, dtype.Meta, null)
            : PreserveRecordClass(np.ma.UfuncOperator(this, static data => +data));

        /// <summary>Floor-divides, masking inputs outside the division domain.</summary>
        public NDMaskedArray __floordiv__(object other) => this is NDMaskedRecords records
            ? np.ma.RecordBinary(records, other, BinaryOp.FloorDivide) : np.ma.floor_divide(this, other);

        /// <summary>Floor-divides with the operands reversed.</summary>
        public NDMaskedArray __rfloordiv__(object other) => this is NDMaskedRecords records
            ? np.ma.RecordBinary(records, other, BinaryOp.FloorDivide, reflected: true) : np.ma.floor_divide(other, this);

        /// <summary>Returns the floor quotient and remainder with the operands' combined mask.</summary>
        public (NDMaskedArray Quotient, NDMaskedArray Remainder) __divmod__(object other)
            => PreserveRecordClass(np.ma.DivmodOperator(this, other));

        /// <summary>Returns the floor quotient and remainder with the operands reversed.</summary>
        public (NDMaskedArray Quotient, NDMaskedArray Remainder) __rdivmod__(object other)
            => PreserveRecordClass(np.ma.DivmodOperator(other, this), other as NDMaskedArray);

        /// <summary>Raises the data to a power and masks invalid results.</summary>
        public NDMaskedArray __pow__(object other) => this is NDMaskedRecords records
            ? np.ma.RecordPower(records, other, reflected: false) : np.ma.power(this, other);

        /// <summary>Raises the other operand to the powers in this array.</summary>
        public NDMaskedArray __rpow__(object other) => this is NDMaskedRecords records
            ? np.ma.RecordPower(records, other, reflected: true) : np.ma.power(other, this);

        /// <summary>Shifts the data left and propagates the operand masks.</summary>
        public NDMaskedArray __lshift__(object other)
            => PreserveRecordClass(np.ma.UfuncOperator(this, other, static (left, right) => left << right, weakScalars: true));

        /// <summary>Shifts the other operand left by the counts in this array.</summary>
        public NDMaskedArray __rlshift__(object other)
            => PreserveRecordClass(np.ma.UfuncOperator(other, this, static (left, right) => left << right, weakScalars: true),
                other as NDMaskedArray);

        /// <summary>Shifts the data right and propagates the operand masks.</summary>
        public NDMaskedArray __rshift__(object other)
            => PreserveRecordClass(np.ma.UfuncOperator(this, other, static (left, right) => left >> right, weakScalars: true));

        /// <summary>Shifts the other operand right by the counts in this array.</summary>
        public NDMaskedArray __rrshift__(object other)
            => PreserveRecordClass(np.ma.UfuncOperator(other, this, static (left, right) => left >> right, weakScalars: true),
                other as NDMaskedArray);

        private NDMaskedArray PreserveRecordClass(NDMaskedArray value, NDMaskedArray source = null)
            => (source ?? this) is NDMaskedRecords ? NDMaskedRecords.WrapNumericResult(value) : value;

        private (NDMaskedArray, NDMaskedArray) PreserveRecordClass((NDMaskedArray, NDMaskedArray) values, NDMaskedArray source = null)
            => (source ?? this) is NDMaskedRecords
                ? (NDMaskedRecords.WrapNumericResult(values.Item1), NDMaskedRecords.WrapNumericResult(values.Item2))
                : values;

        /// <summary>Compares values, considering two masked positions equal.</summary>
        public object __eq__(object other) => np.ma.EqualityOperator(ComparisonOp.Equal, this, other);

        /// <summary>Compares values, considering two masked positions equal.</summary>
        public object __ne__(object other) => np.ma.EqualityOperator(ComparisonOp.NotEqual, this, other);

        /// <summary>Returns a raw matrix product with the operands' combined mask.</summary>
        public NDMaskedArray __matmul__(object other) => np.ma.MatmulOperator(this, other);

        /// <summary>Returns the raw matrix product in the opposite operand order.</summary>
        public NDMaskedArray __rmatmul__(object other) => np.ma.MatmulOperator(other, this);
    }

    public partial class MaskedArrayModule
    {
        internal object EqualityOperator(ComparisonOp operation, NDMaskedArray left, object other)
        {
            if (left is NDMaskedRecords && left.dtype.RecordLayout is not null ||
                left.typecode == NPTypeCode.Void && other is NDRecord)
                return RecordEquality(left, other, operation == ComparisonOp.Equal);
            using NDScope scope = NDScope.Open();
            NDMaskedArray result = ComparisonOperator(operation, left, other);
            if (result.ndim == 0 && result._mask is null)
                return scope.Returns(result._data.PyArray_Return());
            if (left is NDMaskedRecords)
                result = NDMaskedRecords.WrapNumericResult(result);
            return Yield(scope, result);
        }

        internal (NDMaskedArray Quotient, NDMaskedArray Remainder) DivmodOperator(object first, object second)
        {
            using NDScope scope = NDScope.Open();
            bool reflected = first is not NDMaskedArray;
            object other = reflected ? first : second;
            if (other is null || other.GetType() == typeof(object))
            {
                DType dtype = ((NDMaskedArray)(reflected ? second : first)).dtype;
                if (dtype.Meta is VStringDTypeMeta)
                    throw new UFuncNoLoopError("divmod", 2,
                        reflected ? PyDescrPlaceholder.ObjectDTypeClass : (object)dtype.Meta,
                        reflected ? (object)dtype.Meta : PyDescrPlaceholder.ObjectDTypeClass, null, null);
                if (dtype.kind is 'm' or 'M')
                    throw new UFuncBinaryResolutionError("divmod",
                        reflected ? PyDescrPlaceholder.ObjectDescr : (object)dtype,
                        reflected ? (object)dtype : PyDescrPlaceholder.ObjectDescr);
                throw NDStringUfuncs.NotSupportedForInputTypes("divmod");
            }
            NDArray left = AsPassThroughOperand(first);
            NDArray right = AsPassThroughOperand(second);
            if (left.typecode == NPTypeCode.Void || right.typecode == NPTypeCode.Void)
                throw NDStringUfuncs.NotSupportedForInputTypes("divmod");
            (NDArray quotient, NDArray remainder) = left.TensorEngine.DivMod(left, right);
            NDArray firstMask = getmaskarray(first);
            NDArray secondMask = getmaskarray(second);
            NDArray mask = mask_or(firstMask, secondMask);
            NDMaskedArray source = (first as NDMaskedArray) ?? (NDMaskedArray)second;
            NDMaskedArray q = WrapOperatorData(quotient, mask, source);
            bool borrowed = ReferenceEquals(mask, firstMask) || ReferenceEquals(mask, secondMask) || ReferenceEquals(mask, nomask);
            NDMaskedArray r = WrapOperatorData(remainder, borrowed ? mask : mask.copy(), source);
            return (Yield(scope, q), Yield(scope, r));
        }

        internal NDMaskedArray MatmulOperator(object first, object second)
        {
            using NDScope scope = NDScope.Open();
            NDArray result = first is NDMaskedArray left
                ? left._data.__matmul__(second is NDMaskedArray right ? right._data : second)
                : ((NDMaskedArray)second)._data.__rmatmul__(first);
            NDArray mask = mask_or(getmaskarray(first), getmaskarray(second));
            NDMaskedArray source = (first as NDMaskedArray) ?? (NDMaskedArray)second;
            return Yield(scope, WrapOperatorData(result, mask, source));
        }

        private NDMaskedArray WrapOperatorData(NDArray data, NDArray mask, NDMaskedArray source)
        {
            if (ReferenceEquals(mask, nomask))
                mask = null;
            if (data.ndim == 0 && mask is not null && (bool)mask)
                return NDMasked;
            NDMaskedArray result = new NDMaskedArray(data.AsArrayResult(), mask).UpdateFrom(source);
            result._sharedmask = false;
            return result;
        }
    }
}
