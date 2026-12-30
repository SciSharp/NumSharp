using System;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        internal static NDArray IsNaT(NDArray x, NDArray @out, NDArray where, DType dtype)
        {
            ArgumentNullException.ThrowIfNull(x);
            if (dtype is not null)
                ThrowIfNotGeneralDType(dtype);
            Backends.Strings.NDStringUfuncs.ThrowIfOutWhereInvalid(@out, where);
            if (x.dtype.Meta is not DatetimeDTypeMeta)
                throw IsNaTOnlyTemporal();

            using NDArray counts = x.view(DType.Int64);
            using NDArray sentinel = NDArray.Scalar(long.MinValue);
            using NDArray temporalOutput = @out?.dtype.Meta is DatetimeDTypeMeta ? @out.view(DType.Int64) : null;
            NDArray result = counts.TensorEngine.Compare(counts, sentinel, dtype: null, temporalOutput ?? @out, where);
            return @out ?? result;
        }

        private static TypeError IsNaTOnlyTemporal()
            => new("ufunc 'isnat' is only defined for np.datetime64 and np.timedelta64.");
    }
}
