using System;
using System.Runtime.InteropServices;
using NumSharp.Backends.Kernels;

namespace NumSharp
{
    public static partial class np
    {
        public static partial class ufunc
        {
            public static partial class add
            {
                /// <summary>Sums the elements along an axis. The default axis is 0.</summary>
                /// <remarks>An omitted initial selects the ufunc's default. An explicit null starts from the first element.</remarks>
                public static NDArray reduce(NDArray array, [Optional, DefaultParameterValue(0)] int axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial, [Optional, DefaultParameterValue(null)] NDArray @where)
                    => reduce(array, (NDAxis?)axis, dtype, @out, keepdims, initial, @where);

                /// <summary>Reduces the given axes together. A null axis reduces every axis.</summary>
                public static NDArray reduce(NDArray array, int[] axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial, [Optional, DefaultParameterValue(null)] NDArray @where)
                    => reduce(array, (NDAxis?)axis, dtype, @out, keepdims, initial, @where);

                /// <summary>Reduces with NumPy's axis, dtype, output, initial value and mask arguments.</summary>
                public static NDArray reduce(NDArray array, NDAxis? axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial, [Optional, DefaultParameterValue(null)] NDArray @where)
                    => Reduce(array, axis, dtype, @out, keepdims, initial, @where, BinaryOp.Add);

                /// <summary>Computes running sums along one axis.</summary>
                public static NDArray accumulate(NDArray array, int axis = 0, DType dtype = null, NDArray @out = null)
                    => accumulate(array, (NDAxis?)axis, dtype, @out);

                /// <summary>Accumulates along the axis in a single-axis tuple.</summary>
                public static NDArray accumulate(NDArray array, int[] axis, DType dtype = null, NDArray @out = null)
                    => accumulate(array, (NDAxis?)axis, dtype, @out);

                /// <summary>Accumulates with NumPy's axis, dtype and output arguments.</summary>
                public static NDArray accumulate(NDArray array, NDAxis? axis, DType dtype = null, NDArray @out = null)
                    => Accumulate(array, axis, dtype, @out, multiply: false);
            }

            /// <summary>Method forms of <see cref="np.multiply"/>.</summary>
            public static partial class multiply
            {
                /// <summary>Multiplies the elements along an axis. The default axis is 0.</summary>
                /// <remarks>An omitted initial selects the ufunc's default. An explicit null starts from the first element.</remarks>
                public static NDArray reduce(NDArray array, [Optional, DefaultParameterValue(0)] int axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial, [Optional, DefaultParameterValue(null)] NDArray @where)
                    => reduce(array, (NDAxis?)axis, dtype, @out, keepdims, initial, @where);

                /// <summary>Reduces the given axes together. A null axis reduces every axis.</summary>
                public static NDArray reduce(NDArray array, int[] axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial, [Optional, DefaultParameterValue(null)] NDArray @where)
                    => reduce(array, (NDAxis?)axis, dtype, @out, keepdims, initial, @where);

                /// <summary>Reduces with NumPy's axis, dtype, output, initial value and mask arguments.</summary>
                public static NDArray reduce(NDArray array, NDAxis? axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial, [Optional, DefaultParameterValue(null)] NDArray @where)
                    => Reduce(array, axis, dtype, @out, keepdims, initial, @where, BinaryOp.Multiply);

                /// <summary>Computes running products along one axis.</summary>
                public static NDArray accumulate(NDArray array, int axis = 0, DType dtype = null, NDArray @out = null)
                    => accumulate(array, (NDAxis?)axis, dtype, @out);

                /// <summary>Accumulates along the axis in a single-axis tuple.</summary>
                public static NDArray accumulate(NDArray array, int[] axis, DType dtype = null, NDArray @out = null)
                    => accumulate(array, (NDAxis?)axis, dtype, @out);

                /// <summary>Accumulates with NumPy's axis, dtype and output arguments.</summary>
                public static NDArray accumulate(NDArray array, NDAxis? axis, DType dtype = null, NDArray @out = null)
                    => Accumulate(array, axis, dtype, @out, multiply: true);

                /// <summary>Multiplies the slices beginning at each index along an axis.</summary>
                /// <remarks>A repeated or decreasing index selects that one element. The last slice runs to the end.</remarks>
                public static NDArray reduceat(NDArray array, object indices, int axis = 0, DType dtype = null, NDArray @out = null)
                    => reduceat(array, indices, (NDAxis?)axis, dtype, @out);

                /// <summary>Reduces the indexed slices along the axis in a single-axis tuple.</summary>
                public static NDArray reduceat(NDArray array, object indices, int[] axis, DType dtype = null, NDArray @out = null)
                    => reduceat(array, indices, (NDAxis?)axis, dtype, @out);

                /// <summary>Reduces the indexed slices with NumPy's axis, dtype and output arguments.</summary>
                public static NDArray reduceat(NDArray array, object indices, NDAxis? axis, DType dtype = null, NDArray @out = null)
                    => ReduceAt(array, indices, axis, dtype, @out, BinaryOp.Multiply);
            }

            public static partial class maximum
            {
                /// <summary>Takes the maximum of the elements along an axis. The default axis is 0.</summary>
                /// <remarks>An omitted initial selects the ufunc's default. An explicit null starts from the first element.</remarks>
                public static NDArray reduce(NDArray array, [Optional, DefaultParameterValue(0)] int axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial, [Optional, DefaultParameterValue(null)] NDArray @where)
                    => reduce(array, (NDAxis?)axis, dtype, @out, keepdims, initial, @where);

                /// <summary>Reduces the given axes together. A null axis reduces every axis.</summary>
                public static NDArray reduce(NDArray array, int[] axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial, [Optional, DefaultParameterValue(null)] NDArray @where)
                    => reduce(array, (NDAxis?)axis, dtype, @out, keepdims, initial, @where);

                /// <summary>Reduces with NumPy's axis, dtype, output, initial value and mask arguments.</summary>
                public static NDArray reduce(NDArray array, NDAxis? axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial, [Optional, DefaultParameterValue(null)] NDArray @where)
                    => Reduce(array, axis, dtype, @out, keepdims, initial, @where, BinaryOp.Maximum);

                /// <summary>Takes the maximum of the slices beginning at each index along an axis.</summary>
                /// <remarks>A repeated or decreasing index selects that one element. The last slice runs to the end.</remarks>
                public static NDArray reduceat(NDArray array, object indices, int axis = 0, DType dtype = null, NDArray @out = null)
                    => reduceat(array, indices, (NDAxis?)axis, dtype, @out);

                /// <summary>Reduces the indexed slices along the axis in a single-axis tuple.</summary>
                public static NDArray reduceat(NDArray array, object indices, int[] axis, DType dtype = null, NDArray @out = null)
                    => reduceat(array, indices, (NDAxis?)axis, dtype, @out);

                /// <summary>Reduces the indexed slices with NumPy's axis, dtype and output arguments.</summary>
                public static NDArray reduceat(NDArray array, object indices, NDAxis? axis, DType dtype = null, NDArray @out = null)
                    => ReduceAt(array, indices, axis, dtype, @out, BinaryOp.Maximum);
            }

            public static partial class minimum
            {
                /// <summary>Takes the minimum of the elements along an axis. The default axis is 0.</summary>
                /// <remarks>An omitted initial selects the ufunc's default. An explicit null starts from the first element.</remarks>
                public static NDArray reduce(NDArray array, [Optional, DefaultParameterValue(0)] int axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial, [Optional, DefaultParameterValue(null)] NDArray @where)
                    => reduce(array, (NDAxis?)axis, dtype, @out, keepdims, initial, @where);

                /// <summary>Reduces the given axes together. A null axis reduces every axis.</summary>
                public static NDArray reduce(NDArray array, int[] axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial, [Optional, DefaultParameterValue(null)] NDArray @where)
                    => reduce(array, (NDAxis?)axis, dtype, @out, keepdims, initial, @where);

                /// <summary>Reduces with NumPy's axis, dtype, output, initial value and mask arguments.</summary>
                public static NDArray reduce(NDArray array, NDAxis? axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial, [Optional, DefaultParameterValue(null)] NDArray @where)
                    => Reduce(array, axis, dtype, @out, keepdims, initial, @where, BinaryOp.Minimum);

                /// <summary>Takes the minimum of the slices beginning at each index along an axis.</summary>
                /// <remarks>A repeated or decreasing index selects that one element. The last slice runs to the end.</remarks>
                public static NDArray reduceat(NDArray array, object indices, int axis = 0, DType dtype = null, NDArray @out = null)
                    => reduceat(array, indices, (NDAxis?)axis, dtype, @out);

                /// <summary>Reduces the indexed slices along the axis in a single-axis tuple.</summary>
                public static NDArray reduceat(NDArray array, object indices, int[] axis, DType dtype = null, NDArray @out = null)
                    => reduceat(array, indices, (NDAxis?)axis, dtype, @out);

                /// <summary>Reduces the indexed slices with NumPy's axis, dtype and output arguments.</summary>
                public static NDArray reduceat(NDArray array, object indices, NDAxis? axis, DType dtype = null, NDArray @out = null)
                    => ReduceAt(array, indices, axis, dtype, @out, BinaryOp.Minimum);
            }

            [ArrayWrap(nameof(array))]
            private static NDArray Reduce(NDArray array, NDAxis? axis, DType dtype, NDArray @out, bool keepdims,
                object initial, NDArray @where, BinaryOp operation)
            {
                ArgumentNullException.ThrowIfNull(array);
                return array.TensorEngine.ReduceUfunc(array, axis, dtype, @out, keepdims, initial, @where, operation);
            }

            [NDScoped]
            [ArrayWrap(nameof(array))]
            private static NDArray Accumulate(NDArray array, NDAxis? axis, DType dtype, NDArray @out, bool multiply)
            {
                ArgumentNullException.ThrowIfNull(array);
                return array.TensorEngine.AccumulateUfunc(array, axis, dtype, @out, multiply);
            }

            [ArrayWrap(nameof(array))]
            private static NDArray ReduceAt(NDArray array, object indices, NDAxis? axis, DType dtype, NDArray @out, BinaryOp operation)
            {
                ArgumentNullException.ThrowIfNull(array);
                return array.TensorEngine.ReduceAt(array, indices, axis, dtype, @out, operation);
            }
        }
    }
}
