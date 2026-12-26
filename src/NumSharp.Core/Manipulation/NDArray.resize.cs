using System;
using NumSharp.Backends;

namespace NumSharp
{
    public partial class NDArray
    {
        /// <summary>
        ///     Change shape and size of this array <b>in-place</b>.
        ///     <para>
        ///     If the new array is larger than the original array, the new array is filled with
        ///     <b>zeros</b> (note: this differs from <see cref="np.resize(NDArray, Shape)"/> which
        ///     fills with repeated copies). If smaller, the data is truncated (in C-order for
        ///     C-contiguous arrays, memory-order for F-contiguous ones).
        ///     </para>
        ///     Multi-argument form: <c>a.resize(2, 3)</c>. A no-argument call <c>a.resize()</c> is a
        ///     no-op (matches NumPy's <c>a.resize()</c> / <c>a.resize(None)</c>).
        /// </summary>
        /// <param name="new_shape">Shape of resized array (one value per dimension).</param>
        /// <remarks>https://numpy.org/doc/stable/reference/generated/numpy.ndarray.resize.html</remarks>
        /// <exception cref="IncorrectShapeException">
        ///     If this array is not single-segment (contiguous); if growing/shrinking an array that
        ///     does not own its data or is referenced by another array; or if a dimension is negative.
        /// </exception>
        public void resize(params long[] new_shape)
        {
            // NumPy: a.resize() and a.resize(None) return None (no-op). C# collapses both to an
            // empty/null params array. Explicit scalar (a.resize(())) is reachable via the Shape
            // overload with a 0-d shape.
            if (new_shape == null || new_shape.Length == 0)
                return;

            // The public Shape constructor copies the caller's array (bug 2d); inline values bind the span overload
            // below and skip that copy.
            resize(new Shape(new_shape), refcheck: true);
        }

        /// <summary>
        ///     Change shape and size of this array <b>in-place</b> (see <see cref="resize(long[])"/> for the fill and
        ///     truncate rules). This is the overload inline values bind (<c>a.resize(2, 3)</c>): the call allocates only
        ///     the dimension array the new shape keeps.
        /// </summary>
        /// <param name="new_shape">Shape of resized array (one value per dimension). Empty is a no-op, as NumPy's
        ///     <c>a.resize()</c>.</param>
        /// <exception cref="IncorrectShapeException">
        ///     If this array is not single-segment (contiguous); if growing/shrinking an array that does not own its data
        ///     or is referenced by another array; or if a dimension is negative.
        /// </exception>
        /// <exception cref="MemoryError">The new element count overflows (NumPy's <c>MemoryError</c>).</exception>
        /// <remarks>
        ///     <c>a.resize()</c> binds this overload. An array argument binds <see cref="resize(long[])"/> instead, which
        ///     copies it. https://numpy.org/doc/stable/reference/generated/numpy.ndarray.resize.html
        /// </remarks>
        public void resize(params ReadOnlySpan<long> new_shape)
        {
            // NumPy's a.resize() is a no-op; C# sends it here as an empty span (the array overload's empty/null rule).
            if (new_shape.IsEmpty)
                return;

            resize(new Shape(new_shape), refcheck: true);
        }

        /// <summary>
        ///     Change shape and size of this array <b>in-place</b>.
        ///     <para>Primary overload — see <see cref="resize(long[])"/> for the fill/truncate semantics.</para>
        /// </summary>
        /// <param name="new_shape">Shape of resized array. A 0-d shape resizes to a scalar.</param>
        /// <param name="refcheck">
        ///     If <c>true</c> (default), an array whose buffer another array uses is not resized (when the total size changes), as
        ///     in NumPy. The reference count answers while nobody has shared the buffer, or whoever did was disposed. A view that was
        ///     dropped without <see cref="NDArray.Dispose"/> is still counted, so then the garbage collector is asked whether it is
        ///     there. Set to <c>false</c> to skip the check: a view in use keeps the old buffer and its values.
        /// </param>
        /// <remarks>
        ///     https://numpy.org/doc/stable/reference/generated/numpy.ndarray.resize.html
        ///     <para><b>Dispose views before a resize that has to be fast.</b> Asking the collector takes 0.1 to 0.4 ms after a recent
        ///     view, and a full collection after an old one or while a view is in use: 14 to 60 ms beside a million live objects.</para>
        ///     <para><b>In a Debug build, and in the first calls of a method</b>, .NET keeps every temporary of a method until it
        ///     returns. After <c>np.sum(a["1:"])</c> the same method cannot resize <c>a</c> there: write
        ///     <c>using (var part = a["1:"]) ...</c>, or pass <c>refcheck: false</c>. A view that was dropped by a method that has
        ///     returned is no obstacle in any build.</para>
        /// </remarks>
        /// <exception cref="IncorrectShapeException">
        ///     If this array is not single-segment (contiguous); if growing/shrinking an array that
        ///     does not own its data or (with <paramref name="refcheck"/>) is referenced by another
        ///     array; or if a dimension is negative.
        /// </exception>
        public void resize(Shape new_shape, bool refcheck = true)
        {
            UnmanagedStorage.Resize(this, new_shape, refcheck);
        }
    }
}
