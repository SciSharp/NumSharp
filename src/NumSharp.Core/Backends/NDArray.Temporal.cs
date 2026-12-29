using System;
using NumSharp.Backends;
using NumSharp.Backends.Iteration;

namespace NumSharp
{
    public partial class NDArray
    {
        private static bool TryAssignTemporalView(NDArray target, NDArray value)
        {
            if (target.dtype.Meta is DatetimeDTypeMeta || value?.dtype.Meta is DatetimeDTypeMeta)
            {
                NDArray temporalValue = target.dtype.Meta is DatetimeDTypeMeta
                    ? PackForStore(value, target.dtype, pyArrayPackRoute: true)
                    : value;
                using NDArray temporary = ReferenceEquals(temporalValue, value) ? null : temporalValue;
                UnmanagedStorage.Copyto(target, temporalValue, NPY_CASTING.NPY_UNSAFE_CASTING);
                return true;
            }
            return false;
        }
    }
}
