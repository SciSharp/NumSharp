using System;
using System.Globalization;
using System.Numerics;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Strings;

namespace NumSharp
{
    public partial class NDArray
    {
        private static readonly int[][] VectorMatmulAxes = { new[] { -1 }, new[] { -2, -1 }, new[] { -1 } };
        private static readonly int[][] MatrixMatmulAxes = { new[] { -2, -1 }, new[] { -2, -1 }, new[] { -2, -1 } };

        /// <summary>Multiplies this array by another operand using the matrix multiplication ufunc.</summary>
        public NDArray __matmul__(object other) => MatmulOperator(other, reflected: false);

        /// <summary>Multiplies another operand by this array using the matrix multiplication ufunc.</summary>
        public NDArray __rmatmul__(object other) => MatmulOperator(other, reflected: true);

        /// <summary>Writes the matrix product into this array without changing its shape.</summary>
        [NDScoped]
        public NDArray __imatmul__(object other)
        {
            RequireArrayOperator(nameof(__imatmul__));
            if (!Shape.IsWriteable)
                throw new ValueError("output array is read-only");

            NDArray operand = MatmulOperand(other, reflected: false, inPlace: true);
            NDArray left = NDSubclass.PlainUfuncInput(this);
            NDArray right = ReferenceEquals(operand, this) ? left : NDSubclass.PlainUfuncInput(operand);
            try
            {
                // With both required cores present, the gufunc's default trailing axes are
                // identical. Keep explicit axes for invalid ranks so dtype and casting
                // errors still win before NumPy enforces the missing core dimension.
                int[][] axes = ndim >= 1 && right.ndim >= 2
                    ? null : ndim == 1 ? VectorMatmulAxes : MatrixMatmulAxes;
                NDArray result = left.TensorEngine.Matmul(left, right, left, axes, null, null, null, "same_kind", 'K');
                return WrapOperatorOutput(result, left);
            }
            catch (AxisError)
            {
                throw new ValueError("inplace matrix multiplication requires the first operand to have at least one and the second at least two dimensions.");
            }
        }

        [NDScoped]
        private NDArray MatmulOperator(object other, bool reflected)
        {
            RequireArrayOperator(reflected ? nameof(__rmatmul__) : nameof(__matmul__));
            NDArray operand = MatmulOperand(other, reflected);
            NDArray first = reflected ? operand : this;
            NDArray second = reflected ? this : operand;
            NDArray left = NDSubclass.PlainUfuncInput(first);
            NDArray right = ReferenceEquals(first, second) ? left : NDSubclass.PlainUfuncInput(second);
            NDArray result = left.TensorEngine.Matmul(left, right, null, null, null, null, null, "same_kind", 'K');
            NDArray wrapped = NDSubclass.ArrayWrap(result, null, first, second, null);
            return (first is NDRecArray || second is NDRecArray) && !NDSubclass.IsOperand(wrapped)
                ? NDRecArray.WrapRecordResult(wrapped) : wrapped;
        }

        [NDScopedCovered]
        private NDArray MatmulOperand(object other, bool reflected, bool inPlace = false)
        {
            if (other is NDArray array)
                ObjectDisposedException.ThrowIf(array.IsDisposed, array);
            // None and a bare Python object become rank-zero object arrays. Loop resolution
            // and out casting run before the core-dimension check rejects their rank.
            if (other is null || other.GetType() == typeof(object))
            {
                if (NDStringUfuncs.IsVString(this))
                    throw new UFuncNoLoopError("matmul", 2,
                        reflected ? PyDescrPlaceholder.ObjectDTypeClass : (object)dtype.Meta,
                        reflected ? (object)dtype.Meta : PyDescrPlaceholder.ObjectDTypeClass, null);
                if (inPlace)
                    throw new UFuncOutputCastingError("matmul", 1, "same_kind", PyDescrPlaceholder.ObjectDescr, dtype, 2);
                int firstScalarOperand = reflected || ndim == 0 ? 0 : 1;
                throw new ValueError(string.Create(CultureInfo.InvariantCulture,
                    $"matmul: Input operand {firstScalarOperand} does not have enough dimensions (has 0, gufunc core with signature (n?,k),(k,m?)->(n?,m?) requires 1)"));
            }
            // Unsupported loops resolve the Python integer's dtype before converting
            // its value. Retain the weak mark for the dispatcher's class diagnostic.
            if (dtype.kind is ('S' or 'U' or 'T' or 'V' or 'M' or 'm') && IsPythonInteger(other, out _))
                return PythonLiteral(0L);
            NDArray operand = NumericProtocolOperand(other, reflected, "@");
            if (operand.WasPythonLiteral && operand.dtype.kind is ('i' or 'u') && dtype.kind is ('i' or 'u'))
                NDExprTypeRules.CheckPyIntPacksIntoLoop((Int128)operand.ReadIntegerIndex(), typecode);
            return operand;
        }
    }
}
