using System;

namespace NumSharp
{
    public static partial class np
    {
        public sealed unsafe partial class MemoryView
        {
            internal NDArray AsArray(DType dtype, char? order, bool? copy, NDArray like, string device)
            {
                NDArray source = CreateArrayAlias();
                NDArray result = null;
                try
                {
                    result = asarray(source, dtype, order, copy, like, device);
                    return result;
                }
                finally
                {
                    if (!ReferenceEquals(result, source))
                        source.Dispose();
                }
            }

            internal NDArray AsContiguous(DType dtype, bool fortran)
            {
                NDArray source = CreateArrayAlias();
                NDArray result = null;
                try
                {
                    result = fortran ? asfortranarray(source, dtype) : ascontiguousarray(source, dtype);
                    return result;
                }
                finally
                {
                    if (!ReferenceEquals(result, source))
                        source.Dispose();
                }
            }
        }
    }
}
