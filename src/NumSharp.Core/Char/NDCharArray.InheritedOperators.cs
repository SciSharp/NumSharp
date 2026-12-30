using NumSharp.Backends;
using NumSharp.Backends.Kernels;

namespace NumSharp
{
    public partial class NDCharArray
    {
        /// <summary>Applies subtraction through NumPy's ndarray slot.</summary>
        public NDArray __sub__(object other) => InheritedBinaryOperator(BinaryOp.Subtract, other);

        /// <summary>Applies subtraction with the operands reversed.</summary>
        public NDArray __rsub__(object other) => InheritedBinaryOperator(BinaryOp.Subtract, other, reflected: true);

        /// <summary>Applies true division through NumPy's ndarray slot.</summary>
        public NDArray __truediv__(object other) => InheritedBinaryOperator(BinaryOp.Divide, other);

        /// <summary>Applies true division with the operands reversed.</summary>
        public NDArray __rtruediv__(object other) => InheritedBinaryOperator(BinaryOp.Divide, other, reflected: true);

        /// <summary>Applies bitwise AND through NumPy's ndarray slot.</summary>
        public NDArray __and__(object other) => InheritedBinaryOperator(BinaryOp.BitwiseAnd, other);

        /// <summary>Applies bitwise AND with the operands reversed.</summary>
        public NDArray __rand__(object other) => InheritedBinaryOperator(BinaryOp.BitwiseAnd, other, reflected: true);

        /// <summary>Applies bitwise OR through NumPy's ndarray slot.</summary>
        public NDArray __or__(object other) => InheritedBinaryOperator(BinaryOp.BitwiseOr, other);

        /// <summary>Applies bitwise OR with the operands reversed.</summary>
        public NDArray __ror__(object other) => InheritedBinaryOperator(BinaryOp.BitwiseOr, other, reflected: true);

        /// <summary>Applies bitwise XOR through NumPy's ndarray slot.</summary>
        public NDArray __xor__(object other) => InheritedBinaryOperator(BinaryOp.BitwiseXor, other);

        /// <summary>Applies bitwise XOR with the operands reversed.</summary>
        public NDArray __rxor__(object other) => InheritedBinaryOperator(BinaryOp.BitwiseXor, other, reflected: true);

        /// <summary>Applies left shift through NumPy's ndarray slot.</summary>
        public NDArray __lshift__(object other) => InheritedBinaryOperator(BinaryOp.LeftShift, other);

        /// <summary>Applies left shift with the operands reversed.</summary>
        public NDArray __rlshift__(object other) => InheritedBinaryOperator(BinaryOp.LeftShift, other, reflected: true);

        /// <summary>Applies right shift through NumPy's ndarray slot.</summary>
        public NDArray __rshift__(object other) => InheritedBinaryOperator(BinaryOp.RightShift, other);

        /// <summary>Applies right shift with the operands reversed.</summary>
        public NDArray __rrshift__(object other) => InheritedBinaryOperator(BinaryOp.RightShift, other, reflected: true);

        /// <summary>Applies element-wise negation through NumPy's ndarray slot.</summary>
        [NDScoped]
        public NDArray __neg__()
        {
            NDArray input = NDSubclass.PlainUfuncInput(this);
            return NDSubclass.ArrayWrap(input.TensorEngine.Negate(input), null, this, null, null);
        }

        /// <summary>Applies unary plus through NumPy's ndarray slot.</summary>
        [NDScoped]
        public NDArray __pos__()
        {
            NDArray input = NDSubclass.PlainUfuncInput(this);
            return NDSubclass.ArrayWrap(input.TensorEngine.Positive(input), null, this, null, null);
        }

        /// <summary>Applies bitwise inversion through NumPy's ndarray slot.</summary>
        [NDScoped]
        public NDArray __invert__()
        {
            NDArray input = NDSubclass.PlainUfuncInput(this);
            return NDSubclass.ArrayWrap(input.TensorEngine.Invert(input), null, this, null, null);
        }

        [NDScoped]
        private NDArray InheritedBinaryOperator(BinaryOp operation, object other, bool reflected = false)
        {
            if (other is null || other.GetType() == typeof(object))
                throw new ValueError("Can only create a chararray from string data.");
            NDArray operand = NDArray.FromPythonOperand(other);
            NDArray first = reflected ? operand : this;
            NDArray second = reflected ? this : operand;
            NDArray left = NDSubclass.PlainUfuncInput(first);
            NDArray right = ReferenceEquals(first, second) ? left : NDSubclass.PlainUfuncInput(second);
            NDArray result = RunNumericOperator(operation, left, right, null);
            return NDSubclass.ArrayWrap(result, null, first, second, null);
        }
    }
}
