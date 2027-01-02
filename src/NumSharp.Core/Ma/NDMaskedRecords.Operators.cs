using System;
using NumSharp.Backends;
using NumSharp.Backends.Kernels;
using NumSharp.Backends.Strings;

namespace NumSharp
{
    public sealed partial class NDMaskedRecords
    {
        /// <summary>Resolves the structured addition loop.</summary>
        public NDMaskedArray __add__(object other) => np.ma.RecordBinary(this, other, BinaryOp.Add);

        /// <summary>Resolves the structured addition loop with the operands reversed.</summary>
        public NDMaskedArray __radd__(object other) => np.ma.RecordBinary(this, other, BinaryOp.Add, reflected: true);

        /// <summary>Resolves the structured subtraction loop.</summary>
        public NDMaskedArray __sub__(object other) => np.ma.RecordBinary(this, other, BinaryOp.Subtract);

        /// <summary>Resolves the structured subtraction loop with the operands reversed.</summary>
        public NDMaskedArray __rsub__(object other) => np.ma.RecordBinary(this, other, BinaryOp.Subtract, reflected: true);

        /// <summary>Resolves the structured multiplication loop.</summary>
        public NDMaskedArray __mul__(object other) => np.ma.RecordBinary(this, other, BinaryOp.Multiply);

        /// <summary>Resolves the structured multiplication loop with the operands reversed.</summary>
        public NDMaskedArray __rmul__(object other) => np.ma.RecordBinary(this, other, BinaryOp.Multiply, reflected: true);

        /// <summary>Resolves the structured true division loop.</summary>
        public NDMaskedArray __truediv__(object other) => np.ma.RecordBinary(this, other, BinaryOp.Divide);

        /// <summary>Resolves the structured true division loop with the operands reversed.</summary>
        public NDMaskedArray __rtruediv__(object other) => np.ma.RecordBinary(this, other, BinaryOp.Divide, reflected: true);

        /// <summary>Resolves the structured remainder loop.</summary>
        public NDMaskedArray __mod__(object other) => np.ma.RecordBinary(this, other, BinaryOp.Mod);

        /// <summary>Resolves the structured remainder loop with the operands reversed.</summary>
        public NDMaskedArray __rmod__(object other) => np.ma.RecordBinary(this, other, BinaryOp.Mod, reflected: true);

        /// <summary>Resolves the structured bitwise AND loop.</summary>
        public NDMaskedArray __and__(object other) => np.ma.RecordBinary(this, other, BinaryOp.BitwiseAnd);

        /// <summary>Resolves the structured bitwise AND loop with the operands reversed.</summary>
        public NDMaskedArray __rand__(object other) => np.ma.RecordBinary(this, other, BinaryOp.BitwiseAnd, reflected: true);

        /// <summary>Resolves the structured bitwise OR loop.</summary>
        public NDMaskedArray __or__(object other) => np.ma.RecordBinary(this, other, BinaryOp.BitwiseOr);

        /// <summary>Resolves the structured bitwise OR loop with the operands reversed.</summary>
        public NDMaskedArray __ror__(object other) => np.ma.RecordBinary(this, other, BinaryOp.BitwiseOr, reflected: true);

        /// <summary>Resolves the structured bitwise XOR loop.</summary>
        public NDMaskedArray __xor__(object other) => np.ma.RecordBinary(this, other, BinaryOp.BitwiseXor);

        /// <summary>Resolves the structured bitwise XOR loop with the operands reversed.</summary>
        public NDMaskedArray __rxor__(object other) => np.ma.RecordBinary(this, other, BinaryOp.BitwiseXor, reflected: true);

        /// <summary>Resolves the structured negative loop.</summary>
        public NDMaskedArray __neg__() => typecode == NPTypeCode.Void
            ? throw new UFuncNoLoopError("negative", 1, dtype.Meta, null)
            : WrapNumericResult(np.ma.UfuncOperator(this, static data => np.negative(data)));

        /// <summary>Resolves the structured invert loop.</summary>
        public NDMaskedArray __invert__() => typecode == NPTypeCode.Void
            ? throw NDStringUfuncs.NotSupportedForInputTypes("invert") : WrapNumericResult(np.ma.Invert(this));

        /// <summary>Applies the comparison protocol, returning null for NumPy's NotImplemented.</summary>
        public NDMaskedArray __lt__(object other) => RecordOrdering(ComparisonOp.Less, other);

        /// <summary>Applies the comparison protocol, returning null for NumPy's NotImplemented.</summary>
        public NDMaskedArray __le__(object other) => RecordOrdering(ComparisonOp.LessEqual, other);

        /// <summary>Applies the comparison protocol, returning null for NumPy's NotImplemented.</summary>
        public NDMaskedArray __gt__(object other) => RecordOrdering(ComparisonOp.Greater, other);

        /// <summary>Applies the comparison protocol, returning null for NumPy's NotImplemented.</summary>
        public NDMaskedArray __ge__(object other) => RecordOrdering(ComparisonOp.GreaterEqual, other);

        internal NDMaskedArray RecordOrdering(ComparisonOp comparison, object other)
        {
            // MaskedArray._comparison merges masks before it defers ordering of structured records.
            NDMaskedArray masked = other as NDMaskedArray;
            NDArray otherMask = masked?._mask;
            CheckComparisonMasks(_mask, otherMask);
            if ((_mask ?? otherMask)?.dtype.RecordLayout is not null)
                return null;
            if (typecode == NPTypeCode.Void)
            {
                using NDScope scope = NDScope.Open();
                NDArray right = masked?._data ?? (other is null || other.GetType() == typeof(object)
                    ? null : MaskedArrayModule.StrongBareScalar(other, NDArray.asanyarray(other, null, 'K')));
                NDRecArray left = (NDRecArray)NDRecArray.WrapRecordResult(_data);
                NDArray check = left.RecordComparisonOperator(comparison, (object)right ?? other);
                return MaskedArrayModule.Yield(scope, new NDMaskedRecords(check, _mask ?? otherMask));
            }
            return WrapNumericResult(np.ma.MaskedComparisonCore(comparison, this, other));
        }

        internal static NDMaskedArray WrapNumericResult(NDMaskedArray result)
            => result is NDMaskedConstant or NDMaskedRecords ? result : new NDMaskedRecords(result._data, result._mask).UpdateFrom(result);

        internal void CheckComparisonMask(object other) => CheckComparisonMasks(_mask, (other as NDMaskedArray)?._mask);

        internal static void CheckComparisonMasks(NDArray left, NDArray right)
        {
            if (left is null || right is null)
                return;
            if (left.dtype != right.dtype)
                throw new ValueError($"Incompatible dtypes '{MaskDTypeText(left)}'<>'{MaskDTypeText(right)}'");
            if (!left.Shape.dimensions.AsSpan().SequenceEqual(right.Shape.dimensions))
                _ = np.broadcast_shapes(left.Shape, right.Shape);
        }

        private static string MaskDTypeText(NDArray mask) => mask is NDRecArray && mask.dtype.RecordLayout is { } fields
            ? PyDescrPlaceholder.RecordDescr(fields).ToString()[6..^1] : mask.dtype.ToString();
    }

    public partial class MaskedArrayModule
    {
        internal NDMaskedArray MaskedBinaryOperator(BinaryOp operation, object left, object right)
        {
            if (left is NDMaskedRecords record)
                return RecordBinary(record, right, operation);
            if (right is NDMaskedRecords reflected)
                return RecordBinary(reflected, left, operation, reflected: true);

            return MaskedBinaryCore(operation, left, right);
        }

        private NDMaskedArray MaskedBinaryCore(BinaryOp operation, object left, object right, bool weakScalars = false)
            => operation switch
        {
            BinaryOp.Add => add(left, right),
            BinaryOp.Subtract => subtract(left, right),
            BinaryOp.Multiply => multiply(left, right),
            BinaryOp.Divide => divide(left, right),
            BinaryOp.FloorDivide => floor_divide(left, right),
            BinaryOp.Power => power(left, right),
            BinaryOp.Mod => UfuncOperator(left, right, static (x, y) => np.remainder(x, y), remainderDomain: true, weakScalars: weakScalars),
            BinaryOp.BitwiseAnd => UfuncOperator(left, right, static (x, y) => np.bitwise_and(x, y), weakScalars: weakScalars),
            BinaryOp.BitwiseOr => UfuncOperator(left, right, static (x, y) => np.bitwise_or(x, y), weakScalars: weakScalars),
            BinaryOp.BitwiseXor => UfuncOperator(left, right, static (x, y) => np.bitwise_xor(x, y), weakScalars: weakScalars),
            _ => throw new ArgumentOutOfRangeException(nameof(operation)),
        };

        internal NDMaskedArray RecordBinary(NDMaskedRecords record, object other, BinaryOp operation, bool reflected = false)
        {
            if (other is null || other.GetType() == typeof(object))
                throw NDRecArray.RecordObjectOperandError(record.dtype, operation, other is null ? "NoneType" : "object", reflected);
            NDArray knownData = other is NDMaskedArray masked ? masked._data : other as NDArray;
            if (record.typecode != NPTypeCode.Void && knownData?.typecode != NPTypeCode.Void)
                return NDMaskedRecords.WrapNumericResult(MaskedBinaryCore(operation,
                    reflected ? other : record, reflected ? record : other, weakScalars: true));
            // Masked arithmetic reads the operands' data and NumPy rejects their void loop before reading the masks.
            // Preserve the record scalar class in diagnostics even if the data came from a view or a copy.
            using NDScope scope = NDScope.Open();
            NDArray operand = knownData ?? NDArray.FromPythonOperand(other);
            bool otherRecord = other is NDMaskedRecords;
            throw reflected ? NDRecArray.NoRecordBinaryLoop(operation, operand, record._data, leftRecord: otherRecord, rightRecord: true)
                : NDRecArray.NoRecordBinaryLoop(operation, record._data, operand, leftRecord: true, rightRecord: otherRecord);
        }

        private static NDMaskedArray RecordOrderingExpression(ComparisonOp comparison, object left, object right,
            NDMaskedRecords record, bool recordIsLeft)
        {
            object other = recordIsLeft ? right : left;
            ComparisonOp recordComparison = recordIsLeft ? comparison : DirectILKernelGenerator.MirrorComparison(comparison);
            NDMaskedArray result = record.RecordOrdering(recordComparison, other);
            if (result is not null)
                return result;
            // Once the masked slot defers, only a NumPy array or scalar can try its ordinary comparison loop.
            if (other is NDArray array && !array.WasPythonLiteral)
            {
                ComparisonOp operation = recordIsLeft ? DirectILKernelGenerator.MirrorComparison(comparison) : comparison;
                string name = operation switch
                {
                    ComparisonOp.Less => "less",
                    ComparisonOp.LessEqual => "less_equal",
                    ComparisonOp.Greater => "greater",
                    _ => "greater_equal",
                };
                throw new UFuncNoLoopError(name, 2, array.dtype.Meta, record.dtype.Meta, null);
            }
            string symbol = comparison switch
            {
                ComparisonOp.Less => "<",
                ComparisonOp.LessEqual => "<=",
                ComparisonOp.Greater => ">",
                _ => ">=",
            };
            string otherType = other switch
            {
                NDMaskedRecords => "MaskedRecords",
                NDMaskedArray => "MaskedArray",
                NDArray literal => NDPyObject.TypeName(literal.item()),
                _ => NDPyObject.TypeName(other),
            };
            string leftType = recordIsLeft ? "MaskedRecords" : otherType;
            string rightType = recordIsLeft ? otherType : "MaskedRecords";
            throw new TypeError($"'{symbol}' not supported between instances of '{leftType}' and '{rightType}'");
        }
    }
}
