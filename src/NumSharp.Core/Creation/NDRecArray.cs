namespace NumSharp
{
    /// <summary>An array of structured records created by <see cref="np.rec.fromarrays"/>.</summary>
    public sealed class NDRecArray : NDArray
    {
        internal NDRecArray(DType dtype, Shape shape) : base(dtype, shape, fillZeros: true)
        {
        }

        /// <summary>View a field by its declared name or title.</summary>
        /// <exception cref="System.NotSupportedException">
        ///     The field byte order is non-native or the record strides are not whole multiples of the field width.
        /// </exception>
        public NDArray field(string name)
        {
            if (!dtype.fields.TryGetValue(name, out (DType fieldType, int offset) field))
                throw new ValueError($"no field of name {name}");
            return getfield(field.fieldType, field.offset);
        }
    }
}
