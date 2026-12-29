using System;
using NumSharp.Backends.Kernels;

namespace NumSharp
{
    public static partial class np
    {
        /// <summary>Method forms of NumPy's universal functions.</summary>
        /// <remarks>C# keeps the callable form on <see cref="np"/> and exposes the method forms here.</remarks>
        public static partial class ufunc
        {
            /// <summary>Method forms of <see cref="np.maximum"/>.</summary>
            public static partial class maximum
            {
                /// <summary>Stores the maximum of each selected value and <paramref name="b"/>, including repeated visits.</summary>
                public static void at(NDArray a, object indices, object b) => UpdateAt(a, indices, b, maximum: true);

                /// <summary>Computes the running maximum along one axis, starting with the first element.</summary>
                public static NDArray accumulate(NDArray array, int axis = 0, DType dtype = null, NDArray @out = null)
                    => accumulate(array, (NDAxis?)new NDAxis(axis), dtype, @out);

                /// <summary>Computes the running maximum with a tuple containing one axis.</summary>
                public static NDArray accumulate(NDArray array, int[] axis, DType dtype = null, NDArray @out = null)
                    => accumulate(array, (NDAxis?)axis, dtype, @out);

                /// <summary>Computes the running maximum with NumPy's axis, dtype and output arguments.</summary>
                public static NDArray accumulate(NDArray array, NDAxis? axis, DType dtype = null, NDArray @out = null)
                    => AccumulateExtremum(array, axis, dtype, @out, BinaryOp.Maximum);
            }

            /// <summary>Method forms of <see cref="np.minimum"/>.</summary>
            public static partial class minimum
            {
                /// <summary>Computes the running minimum along one axis, starting with the first element.</summary>
                public static NDArray accumulate(NDArray array, int axis = 0, DType dtype = null, NDArray @out = null)
                    => accumulate(array, (NDAxis?)new NDAxis(axis), dtype, @out);

                /// <summary>Computes the running minimum with a tuple containing one axis.</summary>
                public static NDArray accumulate(NDArray array, int[] axis, DType dtype = null, NDArray @out = null)
                    => accumulate(array, (NDAxis?)axis, dtype, @out);

                /// <summary>Computes the running minimum with NumPy's axis, dtype and output arguments.</summary>
                public static NDArray accumulate(NDArray array, NDAxis? axis, DType dtype = null, NDArray @out = null)
                    => AccumulateExtremum(array, axis, dtype, @out, BinaryOp.Minimum);
            }

            [ArrayWrap(nameof(array))]
            private static NDArray AccumulateExtremum(NDArray array, NDAxis? axis, DType dtype, NDArray @out, BinaryOp operation)
            {
                ArgumentNullException.ThrowIfNull(array);
                return array.TensorEngine.AccumulateExtremum(array, axis, dtype, @out, operation);
            }

            private static void UpdateAt(NDArray a, object indices, object b, bool maximum)
            {
                ArgumentNullException.ThrowIfNull(a);
                a.TensorEngine.UpdateAt(a, indices, b, maximum);
            }
        }
    }
}
