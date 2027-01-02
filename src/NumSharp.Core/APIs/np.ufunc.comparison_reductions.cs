using System.Runtime.InteropServices;

namespace NumSharp
{
    public static partial class np
    {
        public static partial class ufunc
        {
            public static partial class equal
            {
                /// <summary>Folds the equal comparison along one axis, starting at axis 0 by default.</summary>
                public static NDArray reduce(NDArray array, [Optional, DefaultParameterValue(0)] int axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial,
                    [Optional, DefaultParameterValue(null)] NDArray @where)
                    => reduce(array, (NDAxis?)axis, dtype, @out, keepdims, initial, @where);

                /// <summary>Folds the selected axis, all axes when null, or none for an empty tuple.</summary>
                public static NDArray reduce(NDArray array, int[] axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial,
                    [Optional, DefaultParameterValue(null)] NDArray @where)
                    => reduce(array, (NDAxis?)axis, dtype, @out, keepdims, initial, @where);

                /// <summary>Folds the comparison with NumPy's axis, dtype, output, initial, and mask.</summary>
                public static NDArray reduce(NDArray array, NDAxis? axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial,
                    [Optional, DefaultParameterValue(null)] NDArray @where)
                    => ReduceOrdered(array, axis, dtype, @out, keepdims, initial, @where, nameof(np.equal));

                /// <summary>Saves the running comparison result along the selected axis.</summary>
                public static NDArray accumulate(NDArray array, int axis = 0, DType dtype = null, NDArray @out = null)
                    => accumulate(array, (NDAxis?)axis, dtype, @out);

                /// <inheritdoc cref="accumulate(NDArray, int, DType, NDArray)"/>
                public static NDArray accumulate(NDArray array, int[] axis, DType dtype = null, NDArray @out = null)
                    => accumulate(array, (NDAxis?)axis, dtype, @out);

                /// <inheritdoc cref="accumulate(NDArray, int, DType, NDArray)"/>
                public static NDArray accumulate(NDArray array, NDAxis? axis, DType dtype = null, NDArray @out = null)
                    => AccumulateOrdered(array, axis, dtype, @out, nameof(np.equal));

                /// <summary>Folds the comparison over each segment starting at an index.</summary>
                public static NDArray reduceat(NDArray array, object indices, int axis = 0, DType dtype = null, NDArray @out = null)
                    => reduceat(array, indices, (NDAxis?)axis, dtype, @out);

                /// <inheritdoc cref="reduceat(NDArray, object, int, DType, NDArray)"/>
                public static NDArray reduceat(NDArray array, object indices, int[] axis, DType dtype = null, NDArray @out = null)
                    => reduceat(array, indices, (NDAxis?)axis, dtype, @out);

                /// <inheritdoc cref="reduceat(NDArray, object, int, DType, NDArray)"/>
                public static NDArray reduceat(NDArray array, object indices, NDAxis? axis, DType dtype = null, NDArray @out = null)
                    => ReduceAtOrdered(array, indices, axis, dtype, @out, nameof(np.equal));
            }

            public static partial class not_equal
            {
                /// <summary>Folds the not_equal comparison along one axis, starting at axis 0 by default.</summary>
                public static NDArray reduce(NDArray array, [Optional, DefaultParameterValue(0)] int axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial,
                    [Optional, DefaultParameterValue(null)] NDArray @where)
                    => reduce(array, (NDAxis?)axis, dtype, @out, keepdims, initial, @where);

                /// <summary>Folds the selected axis, all axes when null, or none for an empty tuple.</summary>
                public static NDArray reduce(NDArray array, int[] axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial,
                    [Optional, DefaultParameterValue(null)] NDArray @where)
                    => reduce(array, (NDAxis?)axis, dtype, @out, keepdims, initial, @where);

                /// <summary>Folds the comparison with NumPy's axis, dtype, output, initial, and mask.</summary>
                public static NDArray reduce(NDArray array, NDAxis? axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial,
                    [Optional, DefaultParameterValue(null)] NDArray @where)
                    => ReduceOrdered(array, axis, dtype, @out, keepdims, initial, @where, nameof(np.not_equal));

                /// <summary>Saves the running comparison result along the selected axis.</summary>
                public static NDArray accumulate(NDArray array, int axis = 0, DType dtype = null, NDArray @out = null)
                    => accumulate(array, (NDAxis?)axis, dtype, @out);

                /// <inheritdoc cref="accumulate(NDArray, int, DType, NDArray)"/>
                public static NDArray accumulate(NDArray array, int[] axis, DType dtype = null, NDArray @out = null)
                    => accumulate(array, (NDAxis?)axis, dtype, @out);

                /// <inheritdoc cref="accumulate(NDArray, int, DType, NDArray)"/>
                public static NDArray accumulate(NDArray array, NDAxis? axis, DType dtype = null, NDArray @out = null)
                    => AccumulateOrdered(array, axis, dtype, @out, nameof(np.not_equal));

                /// <summary>Folds the comparison over each segment starting at an index.</summary>
                public static NDArray reduceat(NDArray array, object indices, int axis = 0, DType dtype = null, NDArray @out = null)
                    => reduceat(array, indices, (NDAxis?)axis, dtype, @out);

                /// <inheritdoc cref="reduceat(NDArray, object, int, DType, NDArray)"/>
                public static NDArray reduceat(NDArray array, object indices, int[] axis, DType dtype = null, NDArray @out = null)
                    => reduceat(array, indices, (NDAxis?)axis, dtype, @out);

                /// <inheritdoc cref="reduceat(NDArray, object, int, DType, NDArray)"/>
                public static NDArray reduceat(NDArray array, object indices, NDAxis? axis, DType dtype = null, NDArray @out = null)
                    => ReduceAtOrdered(array, indices, axis, dtype, @out, nameof(np.not_equal));
            }

            public static partial class less
            {
                /// <summary>Folds the less comparison along one axis, starting at axis 0 by default.</summary>
                public static NDArray reduce(NDArray array, [Optional, DefaultParameterValue(0)] int axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial,
                    [Optional, DefaultParameterValue(null)] NDArray @where)
                    => reduce(array, (NDAxis?)axis, dtype, @out, keepdims, initial, @where);

                /// <summary>Folds the selected axis, all axes when null, or none for an empty tuple.</summary>
                public static NDArray reduce(NDArray array, int[] axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial,
                    [Optional, DefaultParameterValue(null)] NDArray @where)
                    => reduce(array, (NDAxis?)axis, dtype, @out, keepdims, initial, @where);

                /// <summary>Folds the comparison with NumPy's axis, dtype, output, initial, and mask.</summary>
                public static NDArray reduce(NDArray array, NDAxis? axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial,
                    [Optional, DefaultParameterValue(null)] NDArray @where)
                    => ReduceOrdered(array, axis, dtype, @out, keepdims, initial, @where, nameof(np.less));

                /// <summary>Saves the running comparison result along the selected axis.</summary>
                public static NDArray accumulate(NDArray array, int axis = 0, DType dtype = null, NDArray @out = null)
                    => accumulate(array, (NDAxis?)axis, dtype, @out);

                /// <inheritdoc cref="accumulate(NDArray, int, DType, NDArray)"/>
                public static NDArray accumulate(NDArray array, int[] axis, DType dtype = null, NDArray @out = null)
                    => accumulate(array, (NDAxis?)axis, dtype, @out);

                /// <inheritdoc cref="accumulate(NDArray, int, DType, NDArray)"/>
                public static NDArray accumulate(NDArray array, NDAxis? axis, DType dtype = null, NDArray @out = null)
                    => AccumulateOrdered(array, axis, dtype, @out, nameof(np.less));

                /// <summary>Folds the comparison over each segment starting at an index.</summary>
                public static NDArray reduceat(NDArray array, object indices, int axis = 0, DType dtype = null, NDArray @out = null)
                    => reduceat(array, indices, (NDAxis?)axis, dtype, @out);

                /// <inheritdoc cref="reduceat(NDArray, object, int, DType, NDArray)"/>
                public static NDArray reduceat(NDArray array, object indices, int[] axis, DType dtype = null, NDArray @out = null)
                    => reduceat(array, indices, (NDAxis?)axis, dtype, @out);

                /// <inheritdoc cref="reduceat(NDArray, object, int, DType, NDArray)"/>
                public static NDArray reduceat(NDArray array, object indices, NDAxis? axis, DType dtype = null, NDArray @out = null)
                    => ReduceAtOrdered(array, indices, axis, dtype, @out, nameof(np.less));
            }

            public static partial class less_equal
            {
                /// <summary>Folds the less_equal comparison along one axis, starting at axis 0 by default.</summary>
                public static NDArray reduce(NDArray array, [Optional, DefaultParameterValue(0)] int axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial,
                    [Optional, DefaultParameterValue(null)] NDArray @where)
                    => reduce(array, (NDAxis?)axis, dtype, @out, keepdims, initial, @where);

                /// <summary>Folds the selected axis, all axes when null, or none for an empty tuple.</summary>
                public static NDArray reduce(NDArray array, int[] axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial,
                    [Optional, DefaultParameterValue(null)] NDArray @where)
                    => reduce(array, (NDAxis?)axis, dtype, @out, keepdims, initial, @where);

                /// <summary>Folds the comparison with NumPy's axis, dtype, output, initial, and mask.</summary>
                public static NDArray reduce(NDArray array, NDAxis? axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial,
                    [Optional, DefaultParameterValue(null)] NDArray @where)
                    => ReduceOrdered(array, axis, dtype, @out, keepdims, initial, @where, nameof(np.less_equal));

                /// <summary>Saves the running comparison result along the selected axis.</summary>
                public static NDArray accumulate(NDArray array, int axis = 0, DType dtype = null, NDArray @out = null)
                    => accumulate(array, (NDAxis?)axis, dtype, @out);

                /// <inheritdoc cref="accumulate(NDArray, int, DType, NDArray)"/>
                public static NDArray accumulate(NDArray array, int[] axis, DType dtype = null, NDArray @out = null)
                    => accumulate(array, (NDAxis?)axis, dtype, @out);

                /// <inheritdoc cref="accumulate(NDArray, int, DType, NDArray)"/>
                public static NDArray accumulate(NDArray array, NDAxis? axis, DType dtype = null, NDArray @out = null)
                    => AccumulateOrdered(array, axis, dtype, @out, nameof(np.less_equal));

                /// <summary>Folds the comparison over each segment starting at an index.</summary>
                public static NDArray reduceat(NDArray array, object indices, int axis = 0, DType dtype = null, NDArray @out = null)
                    => reduceat(array, indices, (NDAxis?)axis, dtype, @out);

                /// <inheritdoc cref="reduceat(NDArray, object, int, DType, NDArray)"/>
                public static NDArray reduceat(NDArray array, object indices, int[] axis, DType dtype = null, NDArray @out = null)
                    => reduceat(array, indices, (NDAxis?)axis, dtype, @out);

                /// <inheritdoc cref="reduceat(NDArray, object, int, DType, NDArray)"/>
                public static NDArray reduceat(NDArray array, object indices, NDAxis? axis, DType dtype = null, NDArray @out = null)
                    => ReduceAtOrdered(array, indices, axis, dtype, @out, nameof(np.less_equal));
            }

            public static partial class greater
            {
                /// <summary>Folds the greater comparison along one axis, starting at axis 0 by default.</summary>
                public static NDArray reduce(NDArray array, [Optional, DefaultParameterValue(0)] int axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial,
                    [Optional, DefaultParameterValue(null)] NDArray @where)
                    => reduce(array, (NDAxis?)axis, dtype, @out, keepdims, initial, @where);

                /// <summary>Folds the selected axis, all axes when null, or none for an empty tuple.</summary>
                public static NDArray reduce(NDArray array, int[] axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial,
                    [Optional, DefaultParameterValue(null)] NDArray @where)
                    => reduce(array, (NDAxis?)axis, dtype, @out, keepdims, initial, @where);

                /// <summary>Folds the comparison with NumPy's axis, dtype, output, initial, and mask.</summary>
                public static NDArray reduce(NDArray array, NDAxis? axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial,
                    [Optional, DefaultParameterValue(null)] NDArray @where)
                    => ReduceOrdered(array, axis, dtype, @out, keepdims, initial, @where, nameof(np.greater));

                /// <summary>Saves the running comparison result along the selected axis.</summary>
                public static NDArray accumulate(NDArray array, int axis = 0, DType dtype = null, NDArray @out = null)
                    => accumulate(array, (NDAxis?)axis, dtype, @out);

                /// <inheritdoc cref="accumulate(NDArray, int, DType, NDArray)"/>
                public static NDArray accumulate(NDArray array, int[] axis, DType dtype = null, NDArray @out = null)
                    => accumulate(array, (NDAxis?)axis, dtype, @out);

                /// <inheritdoc cref="accumulate(NDArray, int, DType, NDArray)"/>
                public static NDArray accumulate(NDArray array, NDAxis? axis, DType dtype = null, NDArray @out = null)
                    => AccumulateOrdered(array, axis, dtype, @out, nameof(np.greater));

                /// <summary>Folds the comparison over each segment starting at an index.</summary>
                public static NDArray reduceat(NDArray array, object indices, int axis = 0, DType dtype = null, NDArray @out = null)
                    => reduceat(array, indices, (NDAxis?)axis, dtype, @out);

                /// <inheritdoc cref="reduceat(NDArray, object, int, DType, NDArray)"/>
                public static NDArray reduceat(NDArray array, object indices, int[] axis, DType dtype = null, NDArray @out = null)
                    => reduceat(array, indices, (NDAxis?)axis, dtype, @out);

                /// <inheritdoc cref="reduceat(NDArray, object, int, DType, NDArray)"/>
                public static NDArray reduceat(NDArray array, object indices, NDAxis? axis, DType dtype = null, NDArray @out = null)
                    => ReduceAtOrdered(array, indices, axis, dtype, @out, nameof(np.greater));
            }

            public static partial class greater_equal
            {
                /// <summary>Folds the greater_equal comparison along one axis, starting at axis 0 by default.</summary>
                public static NDArray reduce(NDArray array, [Optional, DefaultParameterValue(0)] int axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial,
                    [Optional, DefaultParameterValue(null)] NDArray @where)
                    => reduce(array, (NDAxis?)axis, dtype, @out, keepdims, initial, @where);

                /// <summary>Folds the selected axis, all axes when null, or none for an empty tuple.</summary>
                public static NDArray reduce(NDArray array, int[] axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial,
                    [Optional, DefaultParameterValue(null)] NDArray @where)
                    => reduce(array, (NDAxis?)axis, dtype, @out, keepdims, initial, @where);

                /// <summary>Folds the comparison with NumPy's axis, dtype, output, initial, and mask.</summary>
                public static NDArray reduce(NDArray array, NDAxis? axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial,
                    [Optional, DefaultParameterValue(null)] NDArray @where)
                    => ReduceOrdered(array, axis, dtype, @out, keepdims, initial, @where, nameof(np.greater_equal));

                /// <summary>Saves the running comparison result along the selected axis.</summary>
                public static NDArray accumulate(NDArray array, int axis = 0, DType dtype = null, NDArray @out = null)
                    => accumulate(array, (NDAxis?)axis, dtype, @out);

                /// <inheritdoc cref="accumulate(NDArray, int, DType, NDArray)"/>
                public static NDArray accumulate(NDArray array, int[] axis, DType dtype = null, NDArray @out = null)
                    => accumulate(array, (NDAxis?)axis, dtype, @out);

                /// <inheritdoc cref="accumulate(NDArray, int, DType, NDArray)"/>
                public static NDArray accumulate(NDArray array, NDAxis? axis, DType dtype = null, NDArray @out = null)
                    => AccumulateOrdered(array, axis, dtype, @out, nameof(np.greater_equal));

                /// <summary>Folds the comparison over each segment starting at an index.</summary>
                public static NDArray reduceat(NDArray array, object indices, int axis = 0, DType dtype = null, NDArray @out = null)
                    => reduceat(array, indices, (NDAxis?)axis, dtype, @out);

                /// <inheritdoc cref="reduceat(NDArray, object, int, DType, NDArray)"/>
                public static NDArray reduceat(NDArray array, object indices, int[] axis, DType dtype = null, NDArray @out = null)
                    => reduceat(array, indices, (NDAxis?)axis, dtype, @out);

                /// <inheritdoc cref="reduceat(NDArray, object, int, DType, NDArray)"/>
                public static NDArray reduceat(NDArray array, object indices, NDAxis? axis, DType dtype = null, NDArray @out = null)
                    => ReduceAtOrdered(array, indices, axis, dtype, @out, nameof(np.greater_equal));
            }
        }
    }
}
