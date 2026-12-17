using System;

namespace NumSharp
{
    public static partial class np
    {
        /// <summary>
        ///     An array with ones at and below the given diagonal and zeros elsewhere.
        /// </summary>
        /// <param name="N">Number of rows in the array.</param>
        /// <param name="M">Number of columns in the array. By default, <paramref name="M"/> is taken equal to <paramref name="N"/>.</param>
        /// <param name="k">
        ///     The sub-diagonal at and below which the array is filled. <c>k = 0</c> is the main
        ///     diagonal, while <c>k &lt; 0</c> is below it, and <c>k &gt; 0</c> is above.
        /// </param>
        /// <param name="dtype">Data type of the returned array. Defaults to <see cref="double"/>.</param>
        /// <returns>
        ///     Array with shape <c>(N, M)</c> whose lower triangle — filled with ones — is
        ///     at and below the <paramref name="k"/>-th diagonal. Always a freshly allocated,
        ///     C-contiguous, writeable array.
        /// </returns>
        /// <remarks>
        ///     https://numpy.org/doc/stable/reference/generated/numpy.tri.html
        ///     Numeric rows use a prefix of a shared row of ones. Text dtypes cast a Boolean mask
        ///     to preserve NumPy's True and False spelling. Negative dimensions give empty axes.
        /// </remarks>
        public static NDArray tri(int N, int? M = null, int k = 0, DType dtype = null)
            => NDArray.tri(N, M, k, dtype ?? DType.Double);
    }
}
