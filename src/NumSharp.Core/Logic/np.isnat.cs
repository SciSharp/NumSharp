using System;
using NumSharp.Backends;

namespace NumSharp
{
    public static partial class np
    {
        /// <summary>Test each datetime64 or timedelta64 element for NaT.</summary>
        /// <param name="x">The temporal array.</param>
        /// <param name="out">Optional output array. The predicate produces Boolean values.</param>
        /// <param name="where">Write only where this mask is true.</param>
        /// <param name="dtype">The optional ufunc dtype class request.</param>
        public static NDArray isnat(NDArray x, NDArray @out = null, NDArray where = null, DType dtype = null)
        {
            ArgumentNullException.ThrowIfNull(x);
            if (dtype is not null)
                DefaultEngine.ThrowIfNotGeneralDType(dtype);
            Backends.Strings.NDStringUfuncs.ThrowIfOutWhereInvalid(@out, where);
            if (x.dtype.Meta is not DatetimeDTypeMeta)
                throw new TypeError("ufunc 'isnat' is only defined for np.datetime64 and np.timedelta64.");

            using NDArray counts = x.view(DType.Int64);
            using NDArray sentinel = NDArray.Scalar(long.MinValue);
            using NDArray temporalOutput = @out?.dtype.Meta is DatetimeDTypeMeta ? @out.view(DType.Int64) : null;
            NDArray result = equal(counts, sentinel, temporalOutput ?? @out, where);
            return @out ?? result;
        }
    }
}
