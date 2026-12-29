using System.Runtime.InteropServices;

namespace NumSharp
{
    public static partial class np
    {
        public static partial class ufunc
        {
            public static partial class subtract
            {
                /// <summary>Applies the ufunc along an axis. The default axis is 0.</summary>
                public static NDArray reduce(NDArray array, [Optional, DefaultParameterValue(0)] int axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial, [Optional, DefaultParameterValue(null)] NDArray @where)
                    => reduce(array, (NDAxis?)axis, dtype, @out, keepdims, initial, @where);

                /// <summary>Reduces the specified axes, subject to the ufunc's axis limits.</summary>
                public static NDArray reduce(NDArray array, int[] axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial, [Optional, DefaultParameterValue(null)] NDArray @where)
                    => reduce(array, (NDAxis?)axis, dtype, @out, keepdims, initial, @where);

                /// <summary>Reduces with NumPy's axis, dtype, output, initial and mask arguments.</summary>
                public static NDArray reduce(NDArray array, NDAxis? axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial, [Optional, DefaultParameterValue(null)] NDArray @where)
                    => ReduceOrdered(array, axis, dtype, @out, keepdims, initial, @where, nameof(np.subtract));

                /// <summary>Accumulates along one axis, starting from its first element.</summary>
                public static NDArray accumulate(NDArray array, int axis = 0, DType dtype = null, NDArray @out = null)
                    => accumulate(array, (NDAxis?)axis, dtype, @out);

                /// <summary>Accumulates along the axis in a single-axis tuple.</summary>
                public static NDArray accumulate(NDArray array, int[] axis, DType dtype = null, NDArray @out = null)
                    => accumulate(array, (NDAxis?)axis, dtype, @out);

                /// <summary>Accumulates with NumPy's axis, dtype and output arguments.</summary>
                public static NDArray accumulate(NDArray array, NDAxis? axis, DType dtype = null, NDArray @out = null)
                    => AccumulateOrdered(array, axis, dtype, @out, nameof(np.subtract));

                /// <summary>Reduces each indexed segment along an axis.</summary>
                public static NDArray reduceat(NDArray array, object indices, int axis = 0, DType dtype = null, NDArray @out = null)
                    => reduceat(array, indices, (NDAxis?)axis, dtype, @out);

                /// <summary>Reduces indexed segments along the axis in a single-axis tuple.</summary>
                public static NDArray reduceat(NDArray array, object indices, int[] axis, DType dtype = null, NDArray @out = null)
                    => reduceat(array, indices, (NDAxis?)axis, dtype, @out);

                /// <summary>Reduces indexed segments with NumPy's axis, dtype and output arguments.</summary>
                public static NDArray reduceat(NDArray array, object indices, NDAxis? axis, DType dtype = null, NDArray @out = null)
                    => ReduceAtOrdered(array, indices, axis, dtype, @out, nameof(np.subtract));
            }

            public static partial class true_divide
            {
                /// <summary>Applies the ufunc along an axis. The default axis is 0.</summary>
                public static NDArray reduce(NDArray array, [Optional, DefaultParameterValue(0)] int axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial, [Optional, DefaultParameterValue(null)] NDArray @where)
                    => reduce(array, (NDAxis?)axis, dtype, @out, keepdims, initial, @where);

                /// <summary>Reduces the specified axes, subject to the ufunc's axis limits.</summary>
                public static NDArray reduce(NDArray array, int[] axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial, [Optional, DefaultParameterValue(null)] NDArray @where)
                    => reduce(array, (NDAxis?)axis, dtype, @out, keepdims, initial, @where);

                /// <summary>Reduces with NumPy's axis, dtype, output, initial and mask arguments.</summary>
                public static NDArray reduce(NDArray array, NDAxis? axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial, [Optional, DefaultParameterValue(null)] NDArray @where)
                    => ReduceOrdered(array, axis, dtype, @out, keepdims, initial, @where, "divide");

                /// <summary>Accumulates along one axis, starting from its first element.</summary>
                public static NDArray accumulate(NDArray array, int axis = 0, DType dtype = null, NDArray @out = null)
                    => accumulate(array, (NDAxis?)axis, dtype, @out);

                /// <summary>Accumulates along the axis in a single-axis tuple.</summary>
                public static NDArray accumulate(NDArray array, int[] axis, DType dtype = null, NDArray @out = null)
                    => accumulate(array, (NDAxis?)axis, dtype, @out);

                /// <summary>Accumulates with NumPy's axis, dtype and output arguments.</summary>
                public static NDArray accumulate(NDArray array, NDAxis? axis, DType dtype = null, NDArray @out = null)
                    => AccumulateOrdered(array, axis, dtype, @out, "divide");

                /// <summary>Reduces each indexed segment along an axis.</summary>
                public static NDArray reduceat(NDArray array, object indices, int axis = 0, DType dtype = null, NDArray @out = null)
                    => reduceat(array, indices, (NDAxis?)axis, dtype, @out);

                /// <summary>Reduces indexed segments along the axis in a single-axis tuple.</summary>
                public static NDArray reduceat(NDArray array, object indices, int[] axis, DType dtype = null, NDArray @out = null)
                    => reduceat(array, indices, (NDAxis?)axis, dtype, @out);

                /// <summary>Reduces indexed segments with NumPy's axis, dtype and output arguments.</summary>
                public static NDArray reduceat(NDArray array, object indices, NDAxis? axis, DType dtype = null, NDArray @out = null)
                    => ReduceAtOrdered(array, indices, axis, dtype, @out, "divide");
            }

            public static partial class floor_divide
            {
                /// <summary>Applies the ufunc along an axis. The default axis is 0.</summary>
                public static NDArray reduce(NDArray array, [Optional, DefaultParameterValue(0)] int axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial, [Optional, DefaultParameterValue(null)] NDArray @where)
                    => reduce(array, (NDAxis?)axis, dtype, @out, keepdims, initial, @where);

                /// <summary>Reduces the specified axes, subject to the ufunc's axis limits.</summary>
                public static NDArray reduce(NDArray array, int[] axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial, [Optional, DefaultParameterValue(null)] NDArray @where)
                    => reduce(array, (NDAxis?)axis, dtype, @out, keepdims, initial, @where);

                /// <summary>Reduces with NumPy's axis, dtype, output, initial and mask arguments.</summary>
                public static NDArray reduce(NDArray array, NDAxis? axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial, [Optional, DefaultParameterValue(null)] NDArray @where)
                    => ReduceOrdered(array, axis, dtype, @out, keepdims, initial, @where, nameof(np.floor_divide));

                /// <summary>Accumulates along one axis, starting from its first element.</summary>
                public static NDArray accumulate(NDArray array, int axis = 0, DType dtype = null, NDArray @out = null)
                    => accumulate(array, (NDAxis?)axis, dtype, @out);

                /// <summary>Accumulates along the axis in a single-axis tuple.</summary>
                public static NDArray accumulate(NDArray array, int[] axis, DType dtype = null, NDArray @out = null)
                    => accumulate(array, (NDAxis?)axis, dtype, @out);

                /// <summary>Accumulates with NumPy's axis, dtype and output arguments.</summary>
                public static NDArray accumulate(NDArray array, NDAxis? axis, DType dtype = null, NDArray @out = null)
                    => AccumulateOrdered(array, axis, dtype, @out, nameof(np.floor_divide));

                /// <summary>Reduces each indexed segment along an axis.</summary>
                public static NDArray reduceat(NDArray array, object indices, int axis = 0, DType dtype = null, NDArray @out = null)
                    => reduceat(array, indices, (NDAxis?)axis, dtype, @out);

                /// <summary>Reduces indexed segments along the axis in a single-axis tuple.</summary>
                public static NDArray reduceat(NDArray array, object indices, int[] axis, DType dtype = null, NDArray @out = null)
                    => reduceat(array, indices, (NDAxis?)axis, dtype, @out);

                /// <summary>Reduces indexed segments with NumPy's axis, dtype and output arguments.</summary>
                public static NDArray reduceat(NDArray array, object indices, NDAxis? axis, DType dtype = null, NDArray @out = null)
                    => ReduceAtOrdered(array, indices, axis, dtype, @out, nameof(np.floor_divide));
            }

            public static partial class power
            {
                /// <summary>Applies the ufunc along an axis. The default axis is 0.</summary>
                public static NDArray reduce(NDArray array, [Optional, DefaultParameterValue(0)] int axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial, [Optional, DefaultParameterValue(null)] NDArray @where)
                    => reduce(array, (NDAxis?)axis, dtype, @out, keepdims, initial, @where);

                /// <summary>Reduces the specified axes, subject to the ufunc's axis limits.</summary>
                public static NDArray reduce(NDArray array, int[] axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial, [Optional, DefaultParameterValue(null)] NDArray @where)
                    => reduce(array, (NDAxis?)axis, dtype, @out, keepdims, initial, @where);

                /// <summary>Reduces with NumPy's axis, dtype, output, initial and mask arguments.</summary>
                public static NDArray reduce(NDArray array, NDAxis? axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial, [Optional, DefaultParameterValue(null)] NDArray @where)
                    => ReduceOrdered(array, axis, dtype, @out, keepdims, initial, @where, nameof(np.power));

                /// <summary>Accumulates along one axis, starting from its first element.</summary>
                public static NDArray accumulate(NDArray array, int axis = 0, DType dtype = null, NDArray @out = null)
                    => accumulate(array, (NDAxis?)axis, dtype, @out);

                /// <summary>Accumulates along the axis in a single-axis tuple.</summary>
                public static NDArray accumulate(NDArray array, int[] axis, DType dtype = null, NDArray @out = null)
                    => accumulate(array, (NDAxis?)axis, dtype, @out);

                /// <summary>Accumulates with NumPy's axis, dtype and output arguments.</summary>
                public static NDArray accumulate(NDArray array, NDAxis? axis, DType dtype = null, NDArray @out = null)
                    => AccumulateOrdered(array, axis, dtype, @out, nameof(np.power));

                /// <summary>Reduces each indexed segment along an axis.</summary>
                public static NDArray reduceat(NDArray array, object indices, int axis = 0, DType dtype = null, NDArray @out = null)
                    => reduceat(array, indices, (NDAxis?)axis, dtype, @out);

                /// <summary>Reduces indexed segments along the axis in a single-axis tuple.</summary>
                public static NDArray reduceat(NDArray array, object indices, int[] axis, DType dtype = null, NDArray @out = null)
                    => reduceat(array, indices, (NDAxis?)axis, dtype, @out);

                /// <summary>Reduces indexed segments with NumPy's axis, dtype and output arguments.</summary>
                public static NDArray reduceat(NDArray array, object indices, NDAxis? axis, DType dtype = null, NDArray @out = null)
                    => ReduceAtOrdered(array, indices, axis, dtype, @out, nameof(np.power));
            }

            public static partial class float_power
            {
                /// <summary>Applies the ufunc along an axis. The default axis is 0.</summary>
                public static NDArray reduce(NDArray array, [Optional, DefaultParameterValue(0)] int axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial, [Optional, DefaultParameterValue(null)] NDArray @where)
                    => reduce(array, (NDAxis?)axis, dtype, @out, keepdims, initial, @where);

                /// <summary>Reduces the specified axes, subject to the ufunc's axis limits.</summary>
                public static NDArray reduce(NDArray array, int[] axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial, [Optional, DefaultParameterValue(null)] NDArray @where)
                    => reduce(array, (NDAxis?)axis, dtype, @out, keepdims, initial, @where);

                /// <summary>Reduces with NumPy's axis, dtype, output, initial and mask arguments.</summary>
                public static NDArray reduce(NDArray array, NDAxis? axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial, [Optional, DefaultParameterValue(null)] NDArray @where)
                    => ReduceOrdered(array, axis, dtype, @out, keepdims, initial, @where, nameof(np.float_power));

                /// <summary>Accumulates along one axis, starting from its first element.</summary>
                public static NDArray accumulate(NDArray array, int axis = 0, DType dtype = null, NDArray @out = null)
                    => accumulate(array, (NDAxis?)axis, dtype, @out);

                /// <summary>Accumulates along the axis in a single-axis tuple.</summary>
                public static NDArray accumulate(NDArray array, int[] axis, DType dtype = null, NDArray @out = null)
                    => accumulate(array, (NDAxis?)axis, dtype, @out);

                /// <summary>Accumulates with NumPy's axis, dtype and output arguments.</summary>
                public static NDArray accumulate(NDArray array, NDAxis? axis, DType dtype = null, NDArray @out = null)
                    => AccumulateOrdered(array, axis, dtype, @out, nameof(np.float_power));

                /// <summary>Reduces each indexed segment along an axis.</summary>
                public static NDArray reduceat(NDArray array, object indices, int axis = 0, DType dtype = null, NDArray @out = null)
                    => reduceat(array, indices, (NDAxis?)axis, dtype, @out);

                /// <summary>Reduces indexed segments along the axis in a single-axis tuple.</summary>
                public static NDArray reduceat(NDArray array, object indices, int[] axis, DType dtype = null, NDArray @out = null)
                    => reduceat(array, indices, (NDAxis?)axis, dtype, @out);

                /// <summary>Reduces indexed segments with NumPy's axis, dtype and output arguments.</summary>
                public static NDArray reduceat(NDArray array, object indices, NDAxis? axis, DType dtype = null, NDArray @out = null)
                    => ReduceAtOrdered(array, indices, axis, dtype, @out, nameof(np.float_power));
            }

            public static partial class remainder
            {
                /// <summary>Applies the ufunc along an axis. The default axis is 0.</summary>
                public static NDArray reduce(NDArray array, [Optional, DefaultParameterValue(0)] int axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial, [Optional, DefaultParameterValue(null)] NDArray @where)
                    => reduce(array, (NDAxis?)axis, dtype, @out, keepdims, initial, @where);

                /// <summary>Reduces the specified axes, subject to the ufunc's axis limits.</summary>
                public static NDArray reduce(NDArray array, int[] axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial, [Optional, DefaultParameterValue(null)] NDArray @where)
                    => reduce(array, (NDAxis?)axis, dtype, @out, keepdims, initial, @where);

                /// <summary>Reduces with NumPy's axis, dtype, output, initial and mask arguments.</summary>
                public static NDArray reduce(NDArray array, NDAxis? axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial, [Optional, DefaultParameterValue(null)] NDArray @where)
                    => ReduceOrdered(array, axis, dtype, @out, keepdims, initial, @where, nameof(np.remainder));

                /// <summary>Accumulates along one axis, starting from its first element.</summary>
                public static NDArray accumulate(NDArray array, int axis = 0, DType dtype = null, NDArray @out = null)
                    => accumulate(array, (NDAxis?)axis, dtype, @out);

                /// <summary>Accumulates along the axis in a single-axis tuple.</summary>
                public static NDArray accumulate(NDArray array, int[] axis, DType dtype = null, NDArray @out = null)
                    => accumulate(array, (NDAxis?)axis, dtype, @out);

                /// <summary>Accumulates with NumPy's axis, dtype and output arguments.</summary>
                public static NDArray accumulate(NDArray array, NDAxis? axis, DType dtype = null, NDArray @out = null)
                    => AccumulateOrdered(array, axis, dtype, @out, nameof(np.remainder));

                /// <summary>Reduces each indexed segment along an axis.</summary>
                public static NDArray reduceat(NDArray array, object indices, int axis = 0, DType dtype = null, NDArray @out = null)
                    => reduceat(array, indices, (NDAxis?)axis, dtype, @out);

                /// <summary>Reduces indexed segments along the axis in a single-axis tuple.</summary>
                public static NDArray reduceat(NDArray array, object indices, int[] axis, DType dtype = null, NDArray @out = null)
                    => reduceat(array, indices, (NDAxis?)axis, dtype, @out);

                /// <summary>Reduces indexed segments with NumPy's axis, dtype and output arguments.</summary>
                public static NDArray reduceat(NDArray array, object indices, NDAxis? axis, DType dtype = null, NDArray @out = null)
                    => ReduceAtOrdered(array, indices, axis, dtype, @out, nameof(np.remainder));
            }

            public static partial class fmod
            {
                /// <summary>Applies the ufunc along an axis. The default axis is 0.</summary>
                public static NDArray reduce(NDArray array, [Optional, DefaultParameterValue(0)] int axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial, [Optional, DefaultParameterValue(null)] NDArray @where)
                    => reduce(array, (NDAxis?)axis, dtype, @out, keepdims, initial, @where);

                /// <summary>Reduces the specified axes, subject to the ufunc's axis limits.</summary>
                public static NDArray reduce(NDArray array, int[] axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial, [Optional, DefaultParameterValue(null)] NDArray @where)
                    => reduce(array, (NDAxis?)axis, dtype, @out, keepdims, initial, @where);

                /// <summary>Reduces with NumPy's axis, dtype, output, initial and mask arguments.</summary>
                public static NDArray reduce(NDArray array, NDAxis? axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial, [Optional, DefaultParameterValue(null)] NDArray @where)
                    => ReduceOrdered(array, axis, dtype, @out, keepdims, initial, @where, nameof(np.fmod));

                /// <summary>Accumulates along one axis, starting from its first element.</summary>
                public static NDArray accumulate(NDArray array, int axis = 0, DType dtype = null, NDArray @out = null)
                    => accumulate(array, (NDAxis?)axis, dtype, @out);

                /// <summary>Accumulates along the axis in a single-axis tuple.</summary>
                public static NDArray accumulate(NDArray array, int[] axis, DType dtype = null, NDArray @out = null)
                    => accumulate(array, (NDAxis?)axis, dtype, @out);

                /// <summary>Accumulates with NumPy's axis, dtype and output arguments.</summary>
                public static NDArray accumulate(NDArray array, NDAxis? axis, DType dtype = null, NDArray @out = null)
                    => AccumulateOrdered(array, axis, dtype, @out, nameof(np.fmod));

                /// <summary>Reduces each indexed segment along an axis.</summary>
                public static NDArray reduceat(NDArray array, object indices, int axis = 0, DType dtype = null, NDArray @out = null)
                    => reduceat(array, indices, (NDAxis?)axis, dtype, @out);

                /// <summary>Reduces indexed segments along the axis in a single-axis tuple.</summary>
                public static NDArray reduceat(NDArray array, object indices, int[] axis, DType dtype = null, NDArray @out = null)
                    => reduceat(array, indices, (NDAxis?)axis, dtype, @out);

                /// <summary>Reduces indexed segments with NumPy's axis, dtype and output arguments.</summary>
                public static NDArray reduceat(NDArray array, object indices, NDAxis? axis, DType dtype = null, NDArray @out = null)
                    => ReduceAtOrdered(array, indices, axis, dtype, @out, nameof(np.fmod));
            }
        }
    }
}
