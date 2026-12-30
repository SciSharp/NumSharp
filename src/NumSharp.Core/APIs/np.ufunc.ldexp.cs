using System.Runtime.InteropServices;
using NumSharp.Backends.Kernels;

namespace NumSharp
{
    public static partial class np
    {
        public static partial class ufunc
        {
            /// <summary>Method forms of <see cref="np.ldexp"/>.</summary>
            public static class ldexp
            {
                /// <summary>Applies the ufunc to indexed elements in selection order, writing each result back.</summary>
                public static void at(NDArray a, object indices, object b)
                    => ApplyAt(a, indices, b, BinaryOp.Ldexp);

                /// <summary>Applies the ufunc to every pair of elements of the two operands.</summary>
                public static NDArray outer(NDArray A, NDArray B, NDArray @out = null, NDArray where = null, DType dtype = null)
                    => Outer(A, B, @out, where, dtype, nameof(ldexp), np.ldexp);

                /// <summary>Resolves the floating mantissa and integer exponent descriptors.</summary>
                public static (DType Left, DType Right, DType Output) resolve_dtypes(
                    (object Left, object Right, object Output) dtypes, object signature = null,
                    string casting = "same_kind", bool reduction = false)
                    => ResolveDTypes(nameof(ldexp), dtypes, signature, casting, reduction);

                /// <summary>Reduces the input along one axis, using a floating accumulator and integer exponents.</summary>
                public static NDArray reduce(NDArray array, [Optional, DefaultParameterValue(0)] int axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial,
                    [Optional, DefaultParameterValue(null)] NDArray where)
                    => reduce(array, (NDAxis?)axis, dtype, @out, keepdims, initial, where);

                /// <summary>Reduces using an axis tuple, subject to the ufunc's axis limits.</summary>
                public static NDArray reduce(NDArray array, int[] axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial,
                    [Optional, DefaultParameterValue(null)] NDArray where)
                    => reduce(array, (NDAxis?)axis, dtype, @out, keepdims, initial, where);

                /// <summary>Reduces with NumPy's axis, dtype, output, initial and mask arguments.</summary>
                public static NDArray reduce(NDArray array, NDAxis? axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial,
                    [Optional, DefaultParameterValue(null)] NDArray where)
                    => ReduceOrdered(array, axis, dtype, @out, keepdims, initial, where, nameof(ldexp));

                /// <summary>Validates the accumulation arguments and raises when no compatible loop exists.</summary>
                public static NDArray accumulate(NDArray array, int axis = 0, DType dtype = null, NDArray @out = null)
                    => accumulate(array, (NDAxis?)axis, dtype, @out);

                /// <summary>Validates the accumulation arguments with a tuple axis.</summary>
                public static NDArray accumulate(NDArray array, int[] axis, DType dtype = null, NDArray @out = null)
                    => accumulate(array, (NDAxis?)axis, dtype, @out);

                /// <summary>Validates the accumulation arguments and raises for the incompatible loop dtypes.</summary>
                public static NDArray accumulate(NDArray array, NDAxis? axis, DType dtype = null, NDArray @out = null)
                    => AccumulateOrdered(array, axis, dtype, @out, nameof(ldexp));

                /// <summary>Validates the segment arguments and raises when no compatible loop exists.</summary>
                public static NDArray reduceat(NDArray array, object indices, int axis = 0, DType dtype = null, NDArray @out = null)
                    => reduceat(array, indices, (NDAxis?)axis, dtype, @out);

                /// <summary>Validates the segment arguments with a tuple axis.</summary>
                public static NDArray reduceat(NDArray array, object indices, int[] axis, DType dtype = null, NDArray @out = null)
                    => reduceat(array, indices, (NDAxis?)axis, dtype, @out);

                /// <summary>Validates the segment arguments and raises for the incompatible loop dtypes.</summary>
                public static NDArray reduceat(NDArray array, object indices, NDAxis? axis, DType dtype = null, NDArray @out = null)
                    => ReduceAtOrdered(array, indices, axis, dtype, @out, nameof(ldexp));
            }
        }
    }
}
