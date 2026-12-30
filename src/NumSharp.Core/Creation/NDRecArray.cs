using System.Buffers.Binary;
using RuntimeUnsafe = System.Runtime.CompilerServices.Unsafe;
using NumSharp.Backends;
using NumSharp.Backends.Strings;
using NumSharp.Backends.Temporal;

namespace NumSharp
{
    /// <summary>An array of structured records created by <see cref="np.rec.fromarrays"/>.</summary>
    public sealed partial class NDRecArray : NDArray
    {
        internal NDRecArray(DType dtype, Shape shape, bool fillZeros = true) : base(dtype, shape, fillZeros)
        {
        }

        internal NDRecArray(UnmanagedStorage storage) : base(storage)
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

        internal unsafe void CopyColumn(NDArray column, StructuredDTypeLayout.Field field)
        {
            if (size == 0 || field.DType.itemsize == 0)
                return;
            DType from = column.dtype;
            DType to = field.DType;
            int offset = field.Offset;
            if (from == to)
            {
                UnmanagedStorage.RawArrayAssignArray(Storage, column.Storage, null,
                    (pointers, strides, count, _) => to.Meta.copyswapn(to, (byte*)pointers[1] + offset, strides[1],
                        (byte*)pointers[0], strides[0], count, swap: false));
                return;
            }

            if (from.Meta is DatetimeDTypeMeta && from.Meta == to.Meta)
            {
                TemporalCasting.UnitConversion conversion = from.DatetimeMetadata == to.DatetimeMetadata
                    ? default : new TemporalCasting.UnitConversion(from, to);
                bool swap = !to.isnative;
                UnmanagedStorage.RawArrayAssignArray(Storage, column.Storage, null, (pointers, strides, count, _) =>
                {
                    byte* input = (byte*)pointers[0];
                    byte* output = (byte*)pointers[1] + offset;
                    for (long i = 0; i < count; i++)
                    {
                        long value = conversion.Convert(RuntimeUnsafe.ReadUnaligned<long>(input + i * strides[0]));
                        RuntimeUnsafe.WriteUnaligned(output + i * strides[1], swap ? BinaryPrimitives.ReverseEndianness(value) : value);
                    }
                });
                return;
            }

            DType native = to.isnative ? to : to.newbyteorder("=");
            VStringAllocator allocator = column.Storage.VStringSlice?.Allocator;
            NDCastInfo cast = DTypeCasting.GetDTypeTransferFunction(aligned: false, -1, -1, from, native,
                moveReferences: false, out _, srcAllocator: allocator);
            UnmanagedStorage.RawArrayAssignArray(Storage, column.Storage, null,
                (pointers, strides, count, _) =>
                {
                    byte* fieldBytes = (byte*)pointers[1] + offset;
                    cast.Run((byte*)pointers[0], strides[0], fieldBytes, strides[1], count);
                    if (!to.isnative)
                        to.Meta.copyswapn(to, fieldBytes, strides[1], null, 0, count, swap: true);
                });
        }

    }
}
