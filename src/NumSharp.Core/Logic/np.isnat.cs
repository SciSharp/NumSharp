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
            => DefaultEngine.IsNaT(x, @out, where, dtype);
    }
}
