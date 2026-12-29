using System.Runtime.InteropServices;
using NumSharp.Backends.Kernels;

namespace NumSharp
{
    public static partial class np
    {
        public static partial class ufunc
        {
            public static partial class fmax
            {
                /// <summary>Reduces to a NaN-skipping maximum. The default axis is 0.</summary>
                public static NDArray reduce(NDArray array, [Optional, DefaultParameterValue(0)] int axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial, [Optional, DefaultParameterValue(null)] NDArray @where)
                    => reduce(array, (NDAxis?)axis, dtype, @out, keepdims, initial, @where);

                /// <summary>Reduces the given axes together, or every axis when null.</summary>
                public static NDArray reduce(NDArray array, int[] axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial, [Optional, DefaultParameterValue(null)] NDArray @where)
                    => reduce(array, (NDAxis?)axis, dtype, @out, keepdims, initial, @where);

                /// <summary>Reduces with NumPy's axis, dtype, output, initial and mask arguments.</summary>
                public static NDArray reduce(NDArray array, NDAxis? axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial, [Optional, DefaultParameterValue(null)] NDArray @where)
                    => Reduce(array, axis, dtype, @out, keepdims, initial, @where, BinaryOp.FMax);

                /// <summary>Computes the running NaN-skipping maximum along one axis.</summary>
                public static NDArray accumulate(NDArray array, int axis = 0, DType dtype = null, NDArray @out = null)
                    => accumulate(array, (NDAxis?)axis, dtype, @out);

                /// <summary>Accumulates along the axis in a single-axis tuple.</summary>
                public static NDArray accumulate(NDArray array, int[] axis, DType dtype = null, NDArray @out = null)
                    => accumulate(array, (NDAxis?)axis, dtype, @out);

                /// <summary>Accumulates with NumPy's axis, dtype and output arguments.</summary>
                public static NDArray accumulate(NDArray array, NDAxis? axis, DType dtype = null, NDArray @out = null)
                    => AccumulateExtremum(array, axis, dtype, @out, BinaryOp.FMax);

                /// <summary>Computes the NaN-skipping maximum of each indexed segment.</summary>
                public static NDArray reduceat(NDArray array, object indices, int axis = 0, DType dtype = null, NDArray @out = null)
                    => reduceat(array, indices, (NDAxis?)axis, dtype, @out);

                /// <summary>Reduces indexed segments along the axis in a single-axis tuple.</summary>
                public static NDArray reduceat(NDArray array, object indices, int[] axis, DType dtype = null, NDArray @out = null)
                    => reduceat(array, indices, (NDAxis?)axis, dtype, @out);

                /// <summary>Reduces indexed segments with NumPy's axis, dtype and output arguments.</summary>
                public static NDArray reduceat(NDArray array, object indices, NDAxis? axis, DType dtype = null, NDArray @out = null)
                    => ReduceAt(array, indices, axis, dtype, @out, BinaryOp.FMax);
            }

            public static partial class fmin
            {
                /// <summary>Reduces to a NaN-skipping minimum. The default axis is 0.</summary>
                public static NDArray reduce(NDArray array, [Optional, DefaultParameterValue(0)] int axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial, [Optional, DefaultParameterValue(null)] NDArray @where)
                    => reduce(array, (NDAxis?)axis, dtype, @out, keepdims, initial, @where);

                /// <summary>Reduces the given axes together, or every axis when null.</summary>
                public static NDArray reduce(NDArray array, int[] axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial, [Optional, DefaultParameterValue(null)] NDArray @where)
                    => reduce(array, (NDAxis?)axis, dtype, @out, keepdims, initial, @where);

                /// <summary>Reduces with NumPy's axis, dtype, output, initial and mask arguments.</summary>
                public static NDArray reduce(NDArray array, NDAxis? axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial, [Optional, DefaultParameterValue(null)] NDArray @where)
                    => Reduce(array, axis, dtype, @out, keepdims, initial, @where, BinaryOp.FMin);

                /// <summary>Computes the running NaN-skipping minimum along one axis.</summary>
                public static NDArray accumulate(NDArray array, int axis = 0, DType dtype = null, NDArray @out = null)
                    => accumulate(array, (NDAxis?)axis, dtype, @out);

                /// <summary>Accumulates along the axis in a single-axis tuple.</summary>
                public static NDArray accumulate(NDArray array, int[] axis, DType dtype = null, NDArray @out = null)
                    => accumulate(array, (NDAxis?)axis, dtype, @out);

                /// <summary>Accumulates with NumPy's axis, dtype and output arguments.</summary>
                public static NDArray accumulate(NDArray array, NDAxis? axis, DType dtype = null, NDArray @out = null)
                    => AccumulateExtremum(array, axis, dtype, @out, BinaryOp.FMin);

                /// <summary>Computes the NaN-skipping minimum of each indexed segment.</summary>
                public static NDArray reduceat(NDArray array, object indices, int axis = 0, DType dtype = null, NDArray @out = null)
                    => reduceat(array, indices, (NDAxis?)axis, dtype, @out);

                /// <summary>Reduces indexed segments along the axis in a single-axis tuple.</summary>
                public static NDArray reduceat(NDArray array, object indices, int[] axis, DType dtype = null, NDArray @out = null)
                    => reduceat(array, indices, (NDAxis?)axis, dtype, @out);

                /// <summary>Reduces indexed segments with NumPy's axis, dtype and output arguments.</summary>
                public static NDArray reduceat(NDArray array, object indices, NDAxis? axis, DType dtype = null, NDArray @out = null)
                    => ReduceAt(array, indices, axis, dtype, @out, BinaryOp.FMin);
            }
        }
    }
}
