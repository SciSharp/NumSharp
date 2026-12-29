using System;
using System.Collections.Generic;
using NumSharp.Backends;
using NumSharp.Backends.Unmanaged;

namespace NumSharp.IO
{
    public static partial class NpyFormat
    {
        private static DtypeInfo VoidDtypeInfo(DType dtype)
            => new DtypeInfo(NPTypeCode.Void, dtype.itemsize, 1, BitConverter.IsLittleEndian, descr: dtype);

        private static unsafe NDArray WrapMappedRecords(DType dtype, byte* data, long count, Action release, Shape shape)
        {
            UnmanagedMemoryBlock<byte> block = new(data, checked(count * dtype.itemsize), release);
            VoidArraySlice slice = new(new ArraySlice<byte>(block), dtype, count);
            return new NDArray(new UnmanagedStorage(slice, shape));
        }

        // NumPy's descr_to_dtype deserializes each field, treating unnamed opaque voids as padding.
        internal static DType StructuredDescrToDtype(IReadOnlyList<object> fields)
        {
            List<DTypeField> layout = new(fields.Count);
            int offset = 0;
            foreach (object entry in fields)
            {
                if (entry is not PyTuple tuple || tuple.Count is not (2 or 3))
                    throw new FormatException($"Not a valid structured field: {PyLiteral.Repr(entry)}");
                if (tuple.Count == 3)
                    throw new NotSupportedException($"Structured subarray fields are not supported: {PyLiteral.Repr(entry)}");
                string name;
                string title = null;
                if (tuple[0] is string fieldName)
                    name = fieldName;
                else if (tuple[0] is PyTuple alias && alias.Count == 2 && alias[0] is string fieldTitle && alias[1] is string titledName)
                {
                    name = titledName;
                    title = fieldTitle;
                }
                else
                    throw new FormatException($"Invalid structured field name: {PyLiteral.Repr(tuple[0])}");

                DType format = tuple[1] switch
                {
                    string text => np.dtype(text),
                    IReadOnlyList<object> nested => StructuredDescrToDtype(nested),
                    _ => throw new FormatException($"Invalid structured field format: {PyLiteral.Repr(tuple[1])}"),
                };
                if (name.Length != 0 || title is not null || format.kind != 'V' || format.RecordLayout is not null)
                    layout.Add(new DTypeField(name, format, offset, title));
                if (format.itemsize > int.MaxValue - offset)
                    throw new FormatException("Structured dtype item size exceeds the supported range.");
                offset += format.itemsize;
            }
            return np.dtype(layout, itemsize: offset);
        }
    }
}
