using System;

namespace NumSharp
{
    public static partial class np
    {
        public static partial class ufunc
        {
            /// <summary>Method forms of <see cref="np.add"/>.</summary>
            public static class add
            {
                /// <summary>Adds <paramref name="b"/> at each selection in order, updating repeated indices in place.</summary>
                public static void at(NDArray a, object indices, object b) => UpdateAt(a, indices, b, maximum: false);

                /// <summary>Sums the slices beginning at each index along an axis.</summary>
                /// <remarks>A repeated or decreasing index selects that one element. The last slice runs to the end.</remarks>
                public static NDArray reduceat(NDArray array, object indices, int axis = 0, DType dtype = null, NDArray @out = null)
                    => reduceat(array, indices, (NDAxis?)new NDAxis(axis), dtype, @out);

                /// <summary>Sums the indexed slices along the axis in a single-axis tuple.</summary>
                public static NDArray reduceat(NDArray array, object indices, int[] axis, DType dtype = null, NDArray @out = null)
                    => reduceat(array, indices, (NDAxis?)axis, dtype, @out);

                /// <summary>Sums the indexed slices with NumPy's axis, dtype and output arguments.</summary>
                public static NDArray reduceat(NDArray array, object indices, NDAxis? axis, DType dtype = null, NDArray @out = null)
                    => ReduceAtAdd(array, indices, axis, dtype, @out);

                [ArrayWrap(nameof(array))]
                private static NDArray ReduceAtAdd(NDArray array, object indices, NDAxis? axis, DType dtype, NDArray @out)
                {
                    ArgumentNullException.ThrowIfNull(array);
                    return array.TensorEngine.ReduceAtAdd(array, indices, axis, dtype, @out);
                }
            }
        }
    }
}
