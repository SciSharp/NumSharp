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

        // NumPy's descr_to_dtype deserializes each field, treating unnamed opaque voids as padding.
        internal static DType StructuredDescrToDtype(IReadOnlyList<object> fields)
        {
            List<DTypeField> layout = new(fields.Count);
            int offset = 0;
            foreach (object entry in fields)
            {
                if (entry is not PyTuple tuple || tuple.Count is not (2 or 3))
                    throw new FormatException($"Not a valid structured field: {PyLiteral.Repr(entry)}");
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

                DType format = FieldDescrToDtype(tuple[1]);
                if (tuple.Count == 3)
                    format = SubarrayDescrToDtype(format, tuple[2]);
                if (name.Length != 0 || title is not null || format.kind != 'V' || format.RecordLayout is not null)
                    layout.Add(new DTypeField(name, format, offset, title));
                if (format.itemsize > int.MaxValue - offset)
                    throw new FormatException("Structured dtype item size exceeds the supported range.");
                offset += format.itemsize;
            }
            return np.dtype(layout, itemsize: offset);
        }

        private static DType FieldDescrToDtype(object format)
            => format switch
            {
                string text => np.dtype(text),
                PyTuple { Count: 2 } subarray => SubarrayDescrToDtype(FieldDescrToDtype(subarray[0]), subarray[1]),
                IReadOnlyList<object> nested when format is not PyTuple => StructuredDescrToDtype(nested),
                _ => throw new FormatException($"Invalid structured field format: {PyLiteral.Repr(format)}"),
            };

        private static DType SubarrayDescrToDtype(DType baseType, object shape)
        {
            if (shape is long length)
                return DTypeRegistry.Void.Subarray(baseType, [length]);
            if (shape is not IReadOnlyList<object> dimensions || dimensions.Count > 64)
                throw new ValueError("invalid shape in fixed-type tuple.");
            Span<long> converted = stackalloc long[dimensions.Count];
            for (int i = 0; i < converted.Length; i++)
                converted[i] = dimensions[i] is long value ? value : throw new ValueError("invalid shape in fixed-type tuple.");
            return DTypeRegistry.Void.Subarray(baseType, converted);
        }
    }
}
