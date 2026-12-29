using System;

namespace NumSharp
{
    public static partial class np
    {
        public static partial class ufunc
        {
            [ArrayWrap(nameof(array))]
            private static NDArray ReduceOrdered(NDArray array, NDAxis? axis, DType dtype, NDArray @out,
                bool keepdims, object initial, NDArray @where, string name)
            {
                ArgumentNullException.ThrowIfNull(array);
                return array.TensorEngine.ReduceOrderedUfunc(array, axis, dtype, @out, keepdims, initial, @where, name);
            }

            [ArrayWrap(nameof(array))]
            private static NDArray AccumulateOrdered(NDArray array, NDAxis? axis, DType dtype, NDArray @out, string name)
            {
                ArgumentNullException.ThrowIfNull(array);
                return array.TensorEngine.AccumulateOrderedUfunc(array, axis, dtype, @out, name);
            }

            [ArrayWrap(nameof(array))]
            private static NDArray ReduceAtOrdered(NDArray array, object indices, NDAxis? axis, DType dtype, NDArray @out,
                string name)
            {
                ArgumentNullException.ThrowIfNull(array);
                return array.TensorEngine.ReduceAtOrderedUfunc(array, indices, axis, dtype, @out, name);
            }
        }
    }
}
