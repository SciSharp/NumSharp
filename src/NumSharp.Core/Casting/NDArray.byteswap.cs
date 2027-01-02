using NumSharp.Backends;

namespace NumSharp
{
    public partial class NDArray
    {
        /// <summary>
        ///     Swap the bytes of the array elements — toggle between low-endian and big-endian data
        ///     representation. Mirrors NumPy's <c>ndarray.byteswap(inplace=False)</c>: the dtype is
        ///     unchanged and only the raw element bytes are reversed, so the reinterpreted values change.
        ///     A complex element has its real and imaginary parts swapped individually; 1-byte dtypes are
        ///     an in-place no-op (but <c>inplace=False</c> still returns a fresh copy).
        /// </summary>
        /// <param name="inplace">
        ///     When <c>true</c>, swap this array's data in place and return this same instance. When
        ///     <c>false</c> (default), return a byte-swapped copy and leave this array untouched.
        /// </param>
        /// <returns>The byte-swapped array (this instance when <paramref name="inplace"/>, else a copy).</returns>
        /// <exception cref="ValueError">
        ///     When <paramref name="inplace"/> is <c>true</c> and the array is not writeable (e.g. a broadcast view).
        /// </exception>
        /// <exception cref="TypeError">
        ///     A NEP 55 <c>StringDType</c> array, whatever its size: <c>dtype StringDType() does not implement copyswap</c>
        ///     (raised after the in-place writeable check).
        /// </exception>
        /// <remarks>
        ///     <para>
        ///     A NEP 55 <c>StringDType</c> array has no byte order to toggle: its cells point into its buffer's allocator, and
        ///     NumPy leaves the class's <c>copyswapn</c> NULL, which NumPy 2.5 reports as a TypeError. NumPy 2.4 crashed the
        ///     process on this call, and NumSharp then answered the identity swap (a copy, or this instance in place).
        ///     </para>
        ///     <para>https://numpy.org/doc/stable/reference/generated/numpy.ndarray.byteswap.html</para>
        /// </remarks>
        public NDArray byteswap(bool inplace = false) => TakeDetachedResult(UnmanagedStorage.Byteswap(this, inplace));
    }
}
