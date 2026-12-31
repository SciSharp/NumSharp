using System;
using NumSharp.Backends;
using NumSharp.Backends.Kernels;
using NumSharp.Backends.Strings;

namespace NumSharp
{
    public sealed partial class NDRecArray
    {
        /// <summary>Applies addition.</summary>
        public NDArray __add__(object other) => RecordBinaryOperator(BinaryOp.Add, other);

        /// <summary>Applies addition with the operands reversed.</summary>
        public NDArray __radd__(object other) => RecordBinaryOperator(BinaryOp.Add, other, reflected: true);

        /// <summary>Applies subtraction.</summary>
        public NDArray __sub__(object other) => RecordBinaryOperator(BinaryOp.Subtract, other);

        /// <summary>Applies subtraction with the operands reversed.</summary>
        public NDArray __rsub__(object other) => RecordBinaryOperator(BinaryOp.Subtract, other, reflected: true);

        /// <summary>Applies multiplication.</summary>
        public NDArray __mul__(object other) => RecordBinaryOperator(BinaryOp.Multiply, other);

        /// <summary>Applies multiplication with the operands reversed.</summary>
        public NDArray __rmul__(object other) => RecordBinaryOperator(BinaryOp.Multiply, other, reflected: true);

        /// <summary>Applies true division.</summary>
        public NDArray __truediv__(object other) => RecordBinaryOperator(BinaryOp.Divide, other);

        /// <summary>Applies true division with the operands reversed.</summary>
        public NDArray __rtruediv__(object other) => RecordBinaryOperator(BinaryOp.Divide, other, reflected: true);

        /// <summary>Applies floored remainder.</summary>
        public NDArray __mod__(object other) => RecordBinaryOperator(BinaryOp.Mod, other);

        /// <summary>Applies floored remainder with the operands reversed.</summary>
        public NDArray __rmod__(object other) => RecordBinaryOperator(BinaryOp.Mod, other, reflected: true);

        /// <summary>Applies bitwise AND.</summary>
        public NDArray __and__(object other) => RecordBinaryOperator(BinaryOp.BitwiseAnd, other);

        /// <summary>Applies bitwise AND with the operands reversed.</summary>
        public NDArray __rand__(object other) => RecordBinaryOperator(BinaryOp.BitwiseAnd, other, reflected: true);

        /// <summary>Applies bitwise OR.</summary>
        public NDArray __or__(object other) => RecordBinaryOperator(BinaryOp.BitwiseOr, other);

        /// <summary>Applies bitwise OR with the operands reversed.</summary>
        public NDArray __ror__(object other) => RecordBinaryOperator(BinaryOp.BitwiseOr, other, reflected: true);

        /// <summary>Applies bitwise XOR.</summary>
        public NDArray __xor__(object other) => RecordBinaryOperator(BinaryOp.BitwiseXor, other);

        /// <summary>Applies bitwise XOR with the operands reversed.</summary>
        public NDArray __rxor__(object other) => RecordBinaryOperator(BinaryOp.BitwiseXor, other, reflected: true);

        /// <summary>Applies left shift.</summary>
        public NDArray __lshift__(object other) => RecordBinaryOperator(BinaryOp.LeftShift, other);

        /// <summary>Applies left shift with the operands reversed.</summary>
        public NDArray __rlshift__(object other) => RecordBinaryOperator(BinaryOp.LeftShift, other, reflected: true);

        /// <summary>Applies right shift.</summary>
        public NDArray __rshift__(object other) => RecordBinaryOperator(BinaryOp.RightShift, other);

        /// <summary>Applies right shift with the operands reversed.</summary>
        public NDArray __rrshift__(object other) => RecordBinaryOperator(BinaryOp.RightShift, other, reflected: true);

        /// <summary>Applies floor division.</summary>
        public new NDArray __floordiv__(object other) => RecordBinaryOperator(BinaryOp.FloorDivide, other);

        /// <summary>Applies floor division with the operands reversed.</summary>
        public new NDArray __rfloordiv__(object other) => RecordBinaryOperator(BinaryOp.FloorDivide, other, reflected: true);

        /// <summary>Raises these values to a power.</summary>
        public new NDArray __pow__(object other, object modulo = null)
            => modulo is null ? RecordBinaryOperator(BinaryOp.Power, other) : null;

        /// <summary>Raises the other operand to the powers given here.</summary>
        public new NDArray __rpow__(object other, object modulo = null)
            => modulo is null ? RecordBinaryOperator(BinaryOp.Power, other, reflected: true) : null;

        /// <summary>Returns the floor quotient and remainder.</summary>
        public new (NDArray Quotient, NDArray Remainder)? __divmod__(object other) => RecordDivmod(other, reflected: false);

        /// <summary>Returns the floor quotient and remainder with the operands reversed.</summary>
        public new (NDArray Quotient, NDArray Remainder)? __rdivmod__(object other) => RecordDivmod(other, reflected: true);

        /// <summary>Applies absolute value to these elements.</summary>
        public new NDArray __abs__() => RecordUnaryOperator(UnaryOp.Abs);

        /// <summary>Applies unary plus to these elements.</summary>
        public NDArray __pos__() => RecordUnaryOperator(UnaryOp.Positive);

        /// <summary>Applies unary minus to these elements.</summary>
        public NDArray __neg__() => RecordUnaryOperator(UnaryOp.Negate);

        /// <summary>Applies element-wise bitwise inversion.</summary>
        public NDArray __invert__() => RecordUnaryOperator(UnaryOp.BitwiseNot);

        [NDScoped]
        private NDArray RecordBinaryOperator(BinaryOp operation, object other, bool reflected = false)
        {
            ObjectDisposedException.ThrowIf(IsDisposed, this);
            if (operation == BinaryOp.Power && !reflected && FastArrayPowerOperation(other) is { } fast)
            {
                if (typecode == NPTypeCode.Void && fast == UnaryOp.Square)
                    throw NDStringUfuncs.NotSupportedForInputTypes("square");
                return WrapRecordResult(ApplyFastArrayPower(fast));
            }
            if (other is null || other.GetType() == typeof(object))
                throw RecordObjectOperandError(dtype, operation, other is null ? "NoneType" : "object", reflected);
            NDArray operand = FromPythonOperand(other);
            NDArray left = reflected ? operand : this;
            NDArray right = reflected ? this : operand;
            if (left?.typecode == NPTypeCode.Void || right?.typecode == NPTypeCode.Void)
            {
                throw NoRecordBinaryLoop(operation, left, right);
            }
            return WrapRecordResult(RunNumericOperator(operation, left, right, null));
        }

        internal static TypeError RecordObjectOperandError(DType dtype, BinaryOp operation, string otherType, bool reflected)
        {
            string ownType = dtype.kind switch
            {
                'V' => dtype.RecordLayout is null ? "bytes" : "tuple",
                'b' => "bool",
                'i' or 'u' => "int",
                'f' => "float",
                'c' => "complex",
                'S' => "bytes",
                'U' => "str",
                _ => "numpy.ndarray"
            };
            if (!reflected && operation == BinaryOp.Add && ownType is "tuple" or "bytes")
                return new TypeError(ownType == "tuple"
                    ? $"can only concatenate tuple (not \"{otherType}\") to tuple"
                    : $"can't concat {otherType} to bytes");
            if (operation == BinaryOp.Multiply && ownType is "tuple" or "bytes" or "str")
                return new TypeError($"can't multiply sequence by non-int of type '{otherType}'");

            string symbol = operation switch
            {
                BinaryOp.Add => "+",
                BinaryOp.Subtract => "-",
                BinaryOp.Multiply => "*",
                BinaryOp.Divide => "/",
                BinaryOp.FloorDivide => "//",
                BinaryOp.Mod => "%",
                BinaryOp.Power => "** or pow()",
                BinaryOp.BitwiseAnd => "&",
                BinaryOp.BitwiseOr => "|",
                BinaryOp.BitwiseXor => "^",
                BinaryOp.LeftShift => "<<",
                BinaryOp.RightShift => ">>",
                _ => throw new ArgumentOutOfRangeException(nameof(operation))
            };
            string left = reflected ? otherType : ownType, right = reflected ? ownType : otherType;
            return new TypeError($"unsupported operand type(s) for {symbol}: '{left}' and '{right}'");
        }

        [NDScoped]
        private (NDArray, NDArray) RecordDivmod(object other, bool reflected)
        {
            if (typecode == NPTypeCode.Void || other is NDArray { typecode: NPTypeCode.Void })
                throw NDStringUfuncs.NotSupportedForInputTypes("divmod");
            (NDArray quotient, NDArray remainder) pair = (reflected ? base.__rdivmod__(other) : base.__divmod__(other)).Value;
            return (WrapRecordResult(pair.quotient), WrapRecordResult(pair.remainder));
        }

        [NDScoped]
        private NDArray RecordUnaryOperator(UnaryOp operation)
        {
            ObjectDisposedException.ThrowIf(IsDisposed, this);
            if (typecode == NPTypeCode.Void)
            {
                if (operation == UnaryOp.BitwiseNot)
                    throw NDStringUfuncs.NotSupportedForInputTypes("invert");
                string name = operation switch
                {
                    UnaryOp.Abs => "absolute",
                    UnaryOp.Negate => "negative",
                    _ => "positive"
                };
                throw new UFuncNoLoopError(name, 1, dtype.Meta, null);
            }
            NDArray result = operation switch
            {
                UnaryOp.Abs => TensorEngine.Abs(this),
                UnaryOp.Negate => TensorEngine.Negate(this),
                UnaryOp.BitwiseNot => TensorEngine.Invert(this),
                _ => TensorEngine.Positive(this)
            };
            return WrapRecordResult(result);
        }

        internal static TypeError NoRecordBinaryLoop(BinaryOp operation, NDArray left, NDArray right,
            bool leftRecord = false, bool rightRecord = false)
        {
            string name = DefaultEngine.UfuncName(operation);
            if (NDStringUfuncs.IsVString(left) || NDStringUfuncs.IsVString(right))
                return new UFuncNoLoopError(name, 2, NDStringUfuncs.DispatchMeta(left), NDStringUfuncs.DispatchMeta(right), null);
            if (operation is BinaryOp.Add or BinaryOp.Subtract or BinaryOp.Multiply)
                return new UFuncNoLoopError(name, 2, OperatorDType(left, leftRecord), OperatorDType(right, rightRecord), null);
            return NDStringUfuncs.NotSupportedForInputTypes(name);
        }

        internal static object OperatorDType(NDArray array, bool record = false)
        {
            if (array is null)
                return PyDescrPlaceholder.ObjectDescr;
            if ((record || array is NDRecArray) && array.dtype.RecordLayout is { } layout)
                return PyDescrPlaceholder.RecordDescr(layout);
            return array.WasPythonLiteral ? DTypePromotion.ResultType(array.Nep50Operand) : array.dtype;
        }

        internal static NDArray WrapRecordResult(NDArray result)
        {
            if (result is null || result is NDRecArray)
                return result;
            UnmanagedStorage storage = result.Storage.Alias();
            if (result.ndim == 0)
                storage.SetShapeUnsafe(storage.Shape.WithFlags(flagsToSet: ArrayFlags.WRITEABLE));
            NDRecArray wrapped = new(storage) { TensorEngine = result.TensorEngine };
            wrapped.MarkExplicitZeroDimArray();
            return wrapped;
        }
    }
}
