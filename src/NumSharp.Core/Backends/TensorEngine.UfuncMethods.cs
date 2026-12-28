using System;

namespace NumSharp
{
    public abstract partial class TensorEngine
    {
        internal virtual NDArray AccumulateExtremum(NDArray array, NDAxis? axis, DType dtype, NDArray @out, bool maximum)
            => throw new NotSupportedException("This tensor engine does not implement ufunc accumulations.");

        internal virtual NDArray ReduceAtAdd(NDArray array, object indices, NDAxis? axis, DType dtype, NDArray @out)
            => throw new NotSupportedException("This tensor engine does not implement ufunc indexed reductions.");
    }
}
