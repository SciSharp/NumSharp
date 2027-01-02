using System;
using System.Numerics;
using NumSharp.Backends;
using NumSharp.Backends.Kernels;
using NumSharp.Backends.Strings;

namespace NumSharp
{
    public partial class NDArray
    {
        /// <summary>Adds an operand into this array through the add ufunc's output.</summary>
        public NDArray __iadd__(object other) => InPlaceBinaryOperator(other, BinaryOp.Add, nameof(__iadd__));

        /// <summary>Subtracts an operand from this array in place.</summary>
        public NDArray __isub__(object other) => InPlaceBinaryOperator(other, BinaryOp.Subtract, nameof(__isub__));

        /// <summary>Multiplies this array in place.</summary>
        public virtual NDArray __imul__(object other) => InPlaceBinaryOperator(other, BinaryOp.Multiply, nameof(__imul__));

        /// <summary>True-divides this array in place, subject to the output casting rule.</summary>
        public NDArray __itruediv__(object other) => InPlaceBinaryOperator(other, BinaryOp.Divide, nameof(__itruediv__));

        /// <summary>Floor-divides this array in place.</summary>
        public NDArray __ifloordiv__(object other) => InPlaceBinaryOperator(other, BinaryOp.FloorDivide, nameof(__ifloordiv__));

        /// <summary>Writes the element-wise floored remainder into this array.</summary>
        public NDArray __imod__(object other) => InPlaceBinaryOperator(other, BinaryOp.Mod, nameof(__imod__));

        /// <summary>Raises this array to a power in place.</summary>
        public virtual NDArray __ipow__(object other) => InPlaceBinaryOperator(other, BinaryOp.Power, nameof(__ipow__));

        /// <summary>Raises this array to a power in place. The ndarray slot ignores the modulus.</summary>
        public NDArray __ipow__(object other, object modulo)
        {
            if (this is NDMatrix)
                throw new TypeError("matrix.__ipow__() takes 2 positional arguments but 3 were given");
            return __ipow__(other);
        }

        /// <summary>Applies bitwise AND in place.</summary>
        public NDArray __iand__(object other) => InPlaceBinaryOperator(other, BinaryOp.BitwiseAnd, nameof(__iand__));

        /// <summary>Applies bitwise OR in place.</summary>
        public NDArray __ior__(object other) => InPlaceBinaryOperator(other, BinaryOp.BitwiseOr, nameof(__ior__));

        /// <summary>Applies bitwise XOR in place.</summary>
        public NDArray __ixor__(object other) => InPlaceBinaryOperator(other, BinaryOp.BitwiseXor, nameof(__ixor__));

        /// <summary>Shifts the elements of this array left in place.</summary>
        public NDArray __ilshift__(object other) => InPlaceBinaryOperator(other, BinaryOp.LeftShift, nameof(__ilshift__));

        /// <summary>Shifts the elements of this array right in place.</summary>
        public NDArray __irshift__(object other) => InPlaceBinaryOperator(other, BinaryOp.RightShift, nameof(__irshift__));

        [NDScoped]
        private NDArray InPlaceBinaryOperator(object other, BinaryOp operation, string slot)
        {
            RequireArrayOperator(slot);
            if (!Shape.IsWriteable)
                throw new ValueError("output array is read-only");

            NDArray left = NDSubclass.PlainUfuncInput(this);
            if (operation == BinaryOp.Power && FastArrayPowerOperation(other) is { } fast)
            {
                if (typecode == NPTypeCode.Void && fast == UnaryOp.Square)
                    throw NDStringUfuncs.NotSupportedForInputTypes("square");
                NDArray fastResult = left.ApplyFastArrayPower(fast, left);
                return WrapOperatorOutput(fastResult, left);
            }

            if (other is null || other.GetType() == typeof(object))
            {
                if (left.SubclassOrigin == NDSubclassKind.CharArray)
                    throw new ValueError("Can only create a chararray from string data.");
                string name = DefaultEngine.UfuncName(operation);
                if (NDStringUfuncs.IsVString(this))
                    throw new UFuncNoLoopError(name, 2, dtype.Meta, PyDescrPlaceholder.ObjectDTypeClass, null);
                if (dtype.kind is ('M' or 'm') && operation is (BinaryOp.Add or BinaryOp.Subtract or BinaryOp.Multiply or BinaryOp.Mod))
                    throw new UFuncBinaryResolutionError(name, dtype, PyDescrPlaceholder.ObjectDescr);
                throw new UFuncOutputCastingError(name, 1, "same_kind",
                    PyDescrPlaceholder.ObjectDescr, dtype, 2);
            }

            // Integer true division selects a floating loop before the scalar cast.
            NDArray operand;
            if (operation == BinaryOp.Divide && dtype.kind is 'b' or 'i' or 'u')
                operand = other is BigInteger integer ? PythonLiteral(ProtocolIntegerAsDouble(integer)) : OperatorOperand(other);
            else
            {
                bool checkNarrowCast = operation is BinaryOp.Add or BinaryOp.Subtract or BinaryOp.Multiply or BinaryOp.Divide or BinaryOp.Power
                    || dtype.kind != 'c' && operation is (BinaryOp.Mod or BinaryOp.FloorDivide);
                operand = NumericProtocolOperand(other, reflected: false, DefaultEngine.UfuncName(operation), checkNarrowCast);
            }
            NDArray right = ReferenceEquals(operand, this) ? left : NDSubclass.PlainUfuncInput(operand);
            if (left.typecode == NPTypeCode.Void || right.typecode == NPTypeCode.Void)
                throw NDRecArray.NoRecordBinaryLoop(operation, left, right);
            NDArray result = RunNumericOperator(operation, left, right, left);
            return WrapOperatorOutput(result, left);
        }

        internal static NDArray RunNumericOperator(BinaryOp operation, NDArray left, NDArray right, NDArray output)
        {
            TensorEngine engine = left.TensorEngine;
            return operation switch
            {
                BinaryOp.Add => engine.Add(left, right, @out: output),
                BinaryOp.Subtract => engine.Subtract(left, right, @out: output),
                BinaryOp.Multiply => engine.Multiply(left, right, @out: output),
                BinaryOp.Divide => engine.Divide(left, right, @out: output),
                BinaryOp.FloorDivide => engine.FloorDivide(left, right, @out: output),
                BinaryOp.Mod => engine.Mod(left, right, @out: output),
                BinaryOp.Power => engine.Power(left, right, left.WeakComplexPowerLoop(right), @out: output),
                BinaryOp.BitwiseAnd => engine.BitwiseAnd(left, right, @out: output),
                BinaryOp.BitwiseOr => engine.BitwiseOr(left, right, @out: output),
                BinaryOp.BitwiseXor => engine.BitwiseXor(left, right, @out: output),
                BinaryOp.LeftShift => engine.LeftShift(left, right, @out: output),
                BinaryOp.RightShift => engine.RightShift(left, right, @out: output),
                _ => throw new ArgumentOutOfRangeException(nameof(operation))
            };
        }

        private NDArray WrapOperatorOutput(NDArray result, NDArray output)
            => NDSubclass.ArrayWrap(NDSubclass.Unalias(result, output, this), this, null, null, null);

        private void RequireArrayOperator(string slot)
        {
            ObjectDisposedException.ThrowIf(IsDisposed, this);
            if (IsNumPyScalar)
                throw MissingScalarMember(slot);
        }
    }
}
