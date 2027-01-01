using System;
using System.Collections;
using System.Reflection;
using System.Runtime.CompilerServices;
using NumSharp.Backends;
using NumSharp.Backends.Kernels;
using NumSharp.Backends.Strings;

namespace NumSharp
{
    public sealed partial class NDRecord
    {
        /// <summary>Dispatches addition from this record.</summary>
        public object __add__(object other) => RecordBinary(BinaryOp.Add, other, nameof(__radd__));
        /// <summary>Dispatches addition from the other operand.</summary>
        public object __radd__(object other) => RecordBinary(BinaryOp.Add, other, nameof(__add__), reflected: true);
        /// <summary>Dispatches subtraction from this record.</summary>
        public object __sub__(object other) => RecordBinary(BinaryOp.Subtract, other, nameof(__rsub__));
        /// <summary>Dispatches subtraction from the other operand.</summary>
        public object __rsub__(object other) => RecordBinary(BinaryOp.Subtract, other, nameof(__sub__), reflected: true);
        /// <summary>Dispatches multiplication from this record.</summary>
        public object __mul__(object other) => RecordBinary(BinaryOp.Multiply, other, nameof(__rmul__));
        /// <summary>Dispatches multiplication from the other operand.</summary>
        public object __rmul__(object other) => RecordBinary(BinaryOp.Multiply, other, nameof(__mul__), reflected: true);
        /// <summary>Dispatches division from this record.</summary>
        public object __truediv__(object other) => RecordBinary(BinaryOp.Divide, other, nameof(__rtruediv__));
        /// <summary>Dispatches division from the other operand.</summary>
        public object __rtruediv__(object other) => RecordBinary(BinaryOp.Divide, other, nameof(__truediv__), reflected: true);
        /// <summary>Dispatches remainder from this record.</summary>
        public object __mod__(object other) => RecordBinary(BinaryOp.Mod, other, nameof(__rmod__));
        /// <summary>Dispatches remainder from the other operand.</summary>
        public object __rmod__(object other) => RecordBinary(BinaryOp.Mod, other, nameof(__mod__), reflected: true);
        /// <summary>Dispatches bitwise AND from this record.</summary>
        public object __and__(object other) => RecordBinary(BinaryOp.BitwiseAnd, other, nameof(__rand__));
        /// <summary>Dispatches bitwise AND from the other operand.</summary>
        public object __rand__(object other) => RecordBinary(BinaryOp.BitwiseAnd, other, nameof(__and__), reflected: true);
        /// <summary>Dispatches bitwise OR from this record.</summary>
        public object __or__(object other) => RecordBinary(BinaryOp.BitwiseOr, other, nameof(__ror__));
        /// <summary>Dispatches bitwise OR from the other operand.</summary>
        public object __ror__(object other) => RecordBinary(BinaryOp.BitwiseOr, other, nameof(__or__), reflected: true);
        /// <summary>Dispatches bitwise XOR from this record.</summary>
        public object __xor__(object other) => RecordBinary(BinaryOp.BitwiseXor, other, nameof(__rxor__));
        /// <summary>Dispatches bitwise XOR from the other operand.</summary>
        public object __rxor__(object other) => RecordBinary(BinaryOp.BitwiseXor, other, nameof(__xor__), reflected: true);
        /// <summary>Dispatches left shift from this record.</summary>
        public object __lshift__(object other) => RecordBinary(BinaryOp.LeftShift, other, nameof(__rlshift__));
        /// <summary>Dispatches left shift from the other operand.</summary>
        public object __rlshift__(object other) => RecordBinary(BinaryOp.LeftShift, other, nameof(__lshift__), reflected: true);
        /// <summary>Dispatches right shift from this record.</summary>
        public object __rshift__(object other) => RecordBinary(BinaryOp.RightShift, other, nameof(__rrshift__));
        /// <summary>Dispatches right shift from the other operand.</summary>
        public object __rrshift__(object other) => RecordBinary(BinaryOp.RightShift, other, nameof(__rshift__), reflected: true);

        /// <summary>Compares fields for equality, including NumPy's scalar and array return rules.</summary>
        public object __eq__(object other) => RecordCompare(ComparisonOp.Equal, other, nameof(__eq__));
        /// <summary>Compares fields for inequality, including NumPy's scalar and array return rules.</summary>
        public object __ne__(object other) => RecordCompare(ComparisonOp.NotEqual, other, nameof(__ne__));
        /// <summary>Dispatches a less-than comparison.</summary>
        public object __lt__(object other) => RecordCompare(ComparisonOp.Less, other, nameof(__gt__));
        /// <summary>Dispatches a less-than-or-equal comparison.</summary>
        public object __le__(object other) => RecordCompare(ComparisonOp.LessEqual, other, nameof(__ge__));
        /// <summary>Dispatches a greater-than comparison.</summary>
        public object __gt__(object other) => RecordCompare(ComparisonOp.Greater, other, nameof(__lt__));
        /// <summary>Dispatches a greater-than-or-equal comparison.</summary>
        public object __ge__(object other) => RecordCompare(ComparisonOp.GreaterEqual, other, nameof(__le__));

        private object RecordBinary(BinaryOp operation, object other, string peerSlot, bool reflected = false)
        {
            ObjectDisposedException.ThrowIf(IsDisposed, this);
            // The scalar slots defer string concatenation and Python sequence repetition at the slot boundary.
            if (operation == BinaryOp.Add && reflected && other is string or byte[] ||
                operation == BinaryOp.Multiply && IsPythonSequence(other))
                return NDArrayProtocol.NotImplemented;

            if (other is INDArrayUFunc)
            {
                NDUFunc ufunc = np.ufunc.Get(DefaultEngine.UfuncName(operation));
                return ufunc.Invoke("__call__", reflected ? [other, this] : [this, other]);
            }
            if (HasDisabledUfunc(other))
            {
                if (!reflected)
                    return NDArrayProtocol.NotImplemented;
                throw new TypeError($"operand '{OperandTypeName(other)}' does not support ufuncs (__array_ufunc__=None)");
            }

            using NDScope scope = NDScope.Open();
            NDArray operand = RecordOperand(other);
            if (operand is not null)
            {
                bool peerRecord = other is NDRecord or NDMaskedRecords;
                throw reflected ? NDRecArray.NoRecordBinaryLoop(operation, operand, this, peerRecord, true)
                    : NDRecArray.NoRecordBinaryLoop(operation, this, operand, true, peerRecord);
            }

            if (TryObjectSlot(other, peerSlot, out object result))
            {
                scope.YieldBoxed(result);
                return result;
            }
            throw NDRecArray.RecordObjectOperandError(dtype, operation, OperandTypeName(other), reflected);
        }

        private object RecordCompare(ComparisonOp operation, object other, string peerSlot)
        {
            ObjectDisposedException.ThrowIf(IsDisposed, this);
            bool equality = operation is ComparisonOp.Equal or ComparisonOp.NotEqual;
            bool equal = operation == ComparisonOp.Equal;
            if (HasDisabledUfunc(other))
                return NDArrayProtocol.NotImplemented;
            if (equality && other is NDMaskedArray masked)
                return np.ma.EqualityOperator(operation, masked, this);
            using NDScope scope = NDScope.Open();
            if (!equality && other is INDArrayUFunc)
            {
                object result = np.ufunc.Get(OrderedUfuncName(operation)).Invoke("__call__", [__array__(), other]);
                scope.YieldBoxed(result);
                return result;
            }

            NDArray operand = RecordOperand(other);
            if (operand is null)
            {
                if (TryObjectSlot(other, peerSlot, out object answer))
                {
                    scope.YieldBoxed(answer);
                    return answer;
                }
                if (equality)
                {
                    // The ndarray path tries equality even for an override with no array conversion,
                    // where PyArray_FROM_O discovers a non-structured object descriptor.
                    if (other is INDArrayUFunc)
                        throw new TypeError("Cannot compare structured or void to non-void arrays.");
                    return !equal;
                }
                string ownType = dtype.RecordLayout is null ? "bytes" : "tuple";
                throw new TypeError($"'{OrderedSymbol(operation)}' not supported between instances of '{ownType}' and '{OperandTypeName(other)}'");
            }

            if (equality)
            {
                if (operand.typecode != NPTypeCode.Void)
                    throw new TypeError("Cannot compare structured or void to non-void arrays.");
                bool recordArray = operand is NDRecArray;
                NDArray result = NDRecArray.CompareStructuredArrays(this, operand, equal, preserveRecordResult: recordArray);
                return scope.Returns(result);
            }

            // Rich comparison first gives the ndarray subclass on the right its mirrored slot.
            bool reflected = other is NDMatrix or NDCharArray or NDMemmap or NDRecArray ||
                other is NDMaskedArray && operand.dtype.RecordLayout is null;
            object selfType = NDStringUfuncs.DispatchMeta(this);
            object otherType = NDStringUfuncs.DispatchMeta(operand);
            ComparisonOp selected = reflected ? DirectILKernelGenerator.MirrorComparison(operation) : operation;
            throw new UFuncNoLoopError(OrderedUfuncName(selected), 2,
                reflected ? otherType : selfType, reflected ? selfType : otherType, null);
        }

        private static bool IsPythonSequence(object operand)
            => operand is string or byte[] or ITuple || operand is IList &&
                (operand is not System.Array || operand.GetType() == typeof(object[]));

        private static string OperandTypeName(object operand)
            => operand?.GetType() == typeof(object) ? "object" : NDPyObject.TypeName(operand);

        private static NDArray RecordOperand(object value)
        {
            switch (value)
            {
                case null: return null;
                case NDArray array: return array;
                case NDMaskedArray masked: return masked._data;
                case poly1d polynomial: return polynomial.coeffs;
                case byte[] bytes: return PythonBytesLiteral(bytes);
                case IDictionary: return null;
                case IEnumerable or ITuple: return FromPythonOperand(value);
            }
            if (isscalar(value))
                return FromPythonOperand(value);
            MethodInfo conversion = value.GetType().GetMethod("__array__", [typeof(DType), typeof(bool?)])
                ?? value.GetType().GetMethod("__array__", Type.EmptyTypes);
            return conversion is null ? null : InvokeObjectMethod(value, conversion,
                conversion.GetParameters().Length == 0 ? null : [null, null]) as NDArray
                ?? throw new ValueError("object __array__ method not producing an array");
        }

        private static bool HasDisabledUfunc(object value)
        {
            if (value is null or NDArray or NDMaskedArray or INDArrayUFunc || isscalar(value))
                return false;
            PropertyInfo property = value.GetType().GetProperty("__array_ufunc__");
            return property?.GetMethod is { } getter && getter.GetParameters().Length == 0 &&
                InvokeObjectMethod(value, getter, null) is null;
        }

        private bool TryObjectSlot(object other, string slot, out object result)
        {
            MethodInfo method = other?.GetType().GetMethod(slot, [typeof(object)]);
            if (method is null)
            {
                result = null;
                return false;
            }
            object value = item();
            result = InvokeObjectMethod(other, method, [value is object[] fields ? new RecordItemTuple(fields) : value]);
            return !ReferenceEquals(result, NDArrayProtocol.NotImplemented);
        }

        private static object InvokeObjectMethod(object target, MethodInfo method, object[] arguments)
            => method.Invoke(target, BindingFlags.DoNotWrapExceptions, null, arguments, null);

        private sealed class RecordItemTuple(object[] fields) : ITuple
        {
            public int Length => fields.Length;
            public object this[int index] => fields[index] is object[] nested ? new RecordItemTuple(nested) : fields[index];
        }

        private static string OrderedUfuncName(ComparisonOp operation) => operation switch
        {
            ComparisonOp.Less => "less", ComparisonOp.LessEqual => "less_equal",
            ComparisonOp.Greater => "greater", _ => "greater_equal"
        };

        private static string OrderedSymbol(ComparisonOp operation) => operation switch
        {
            ComparisonOp.Less => "<", ComparisonOp.LessEqual => "<=",
            ComparisonOp.Greater => ">", _ => ">="
        };
    }
}
