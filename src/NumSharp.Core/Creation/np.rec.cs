using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.Globalization;
using System.Runtime.CompilerServices;
using NumSharp.Backends;
using NumSharp.Backends.Strings;
using NumSharp.Backends.Temporal;
using NumSharp.IO;

namespace NumSharp
{
    public static partial class np
    {
        /// <summary>NumPy's record-array creation routines.</summary>
        [ModuleName("np.rec")]
        public static class rec
        {
            /// <summary>Create a structured record array by copying the supplied columns into its fields.</summary>
            public static NDRecArray fromarrays(IReadOnlyList<object> arrayList, DType dtype = null, Shape? shape = null,
                object formats = null, object names = null, IReadOnlyList<string> titles = null,
                bool aligned = false, string byteorder = null)
            {
                ArgumentNullException.ThrowIfNull(arrayList);
                if (arrayList.Count == 0)
                    throw new IndexError("list index out of range");

                NDArray[] columns = new NDArray[arrayList.Count];
                bool[] owned = null;
                try
                {
                    for (int i = 0; i < columns.Length; i++)
                    {
                        object value = arrayList[i];
                        if (value is NDArray array)
                        {
                            columns[i] = array;
                            continue;
                        }
                        owned ??= new bool[columns.Length];
                        owned[i] = true;
                        columns[i] = NDArray.asanyarray(value, null, 'K');
                    }

                    Shape dimensions = shape ?? columns[0].Shape;
                    DType descriptor = dtype ?? RecordDtype(columns, formats, names, titles, aligned, byteorder);
                    StructuredDTypeLayout layout = descriptor.RecordLayout;
                    if (layout is null || layout.Ordered.Length != columns.Length)
                        throw new ValueError("mismatch between the number of fields and the number of arrays");
                    for (int i = 0; i < columns.Length; i++)
                        if (!columns[i].Shape.dimensions.AsSpan().SequenceEqual(dimensions.dimensions))
                            throw new ValueError(string.Create(CultureInfo.InvariantCulture,
                                $"array-shape mismatch in array {i} (\"{layout.Ordered[i].Name}\")"));

                    NDRecArray records = new(descriptor, dimensions.Clean());
                    try
                    {
                        for (int i = 0; i < columns.Length; i++)
                            CopyRecordColumn(records, columns[i], layout.Ordered[i]);
                        return records;
                    }
                    catch
                    {
                        records.Dispose();
                        throw;
                    }
                }
                finally
                {
                    if (owned is not null)
                        for (int i = 0; i < columns.Length; i++)
                            if (owned[i])
                                columns[i]?.Dispose();
                }
            }

            private static DType RecordDtype(NDArray[] columns, object formats, object names, IReadOnlyList<string> titles,
                bool aligned, string byteorder)
            {
                DTypeField[] members = formats switch
                {
                    null => ColumnFormats(columns),
                    string spec => ParsedFormats(np.dtype(spec, align: aligned)),
                    DType descriptor => ParsedFormats(descriptor),
                    IReadOnlyList<DType> types => ListFormats(types),
                    IReadOnlyList<string> strings => ListFormats(strings),
                    _ => throw new TypeError("formats must be a dtype string or a list of dtypes"),
                };
                if (formats is not (string or DType) && aligned)
                {
                    DType alignedDtype = np.dtype(members, align: true);
                    members = ParsedFormats(alignedDtype);
                }

                IReadOnlyList<string> supplied = names switch
                {
                    null => Array.Empty<string>(),
                    string text => text.Length == 0 ? Array.Empty<string>() : text.Split(','),
                    IReadOnlyList<string> list => list,
                    _ => throw new TypeError("names must be a comma-separated string or a list of field names"),
                };
                HashSet<string> declared = new(members.Length, StringComparer.Ordinal);
                for (int i = 0; i < members.Length; i++)
                {
                    string name = i < supplied.Count ? supplied[i].Trim() : DefaultName(i);
                    if (!declared.Add(name))
                        throw new ValueError($"Duplicate field names: ['{name}']");
                    string title = titles is not null && i < titles.Count ? titles[i]?.Trim() : null;
                    members[i] = new DTypeField(name, members[i].DType, members[i].Offset, title);
                }
                DType result = np.dtype(members);
                if (byteorder is null)
                    return result;
                if (byteorder.Length == 0)
                    throw new IndexError("string index out of range");
                string order = byteorder[0] switch
                {
                    'b' or 'B' or '>' => ">",
                    'l' or 'L' or '<' => "<",
                    'n' or 'N' or '=' => "=",
                    's' or 'S' => "s",
                    'i' or 'I' or '|' => "|",
                    _ => throw new KeyError(PyLiteral.Repr(byteorder[..1])),
                };
                return result.newbyteorder(order);
            }

            private static DTypeField[] ColumnFormats(NDArray[] columns)
            {
                DTypeField[] members = new DTypeField[columns.Length];
                for (int i = 0; i < members.Length; i++)
                    members[i] = new DTypeField(DefaultName(i), columns[i].dtype);
                return members;
            }

            private static DTypeField[] ParsedFormats(DType parsed)
            {
                if (parsed.RecordLayout is not { } layout)
                    return [new DTypeField("f0", parsed)];
                DTypeField[] members = new DTypeField[layout.Ordered.Length];
                for (int i = 0; i < members.Length; i++)
                    members[i] = new DTypeField(DefaultName(i), layout.Ordered[i].DType, layout.Ordered[i].Offset);
                return members;
            }

            private static DTypeField[] ListFormats(IReadOnlyList<DType> formats)
            {
                DTypeField[] members = new DTypeField[formats.Count];
                for (int i = 0; i < members.Length; i++)
                    members[i] = new DTypeField(DefaultName(i), formats[i]);
                return members;
            }

            private static DTypeField[] ListFormats(IReadOnlyList<string> formats)
            {
                DTypeField[] members = new DTypeField[formats.Count];
                for (int i = 0; i < members.Length; i++)
                    members[i] = new DTypeField(DefaultName(i), np.dtype(formats[i]));
                return members;
            }

            private static string DefaultName(int index) => "f" + index.ToString(CultureInfo.InvariantCulture);

            private static unsafe void CopyRecordColumn(NDRecArray records, NDArray column, StructuredDTypeLayout.Field field)
            {
                if (records.size == 0 || field.DType.itemsize == 0)
                    return;
                DType from = column.dtype;
                DType to = field.DType;
                int offset = field.Offset;
                if (from == to)
                {
                    UnmanagedStorage.RawArrayAssignArray(records.Storage, column.Storage, null,
                        (pointers, strides, count, _) => to.Meta.copyswapn(to, (byte*)pointers[1] + offset, strides[1],
                            (byte*)pointers[0], strides[0], count, swap: false));
                    return;
                }

                if (from.Meta is DatetimeDTypeMeta && from.Meta == to.Meta)
                {
                    TemporalCasting.UnitConversion conversion = from.DatetimeMetadata == to.DatetimeMetadata
                        ? default : new TemporalCasting.UnitConversion(from, to);
                    bool swap = !to.isnative;
                    UnmanagedStorage.RawArrayAssignArray(records.Storage, column.Storage, null, (pointers, strides, count, _) =>
                    {
                        byte* input = (byte*)pointers[0];
                        byte* output = (byte*)pointers[1] + offset;
                        for (long i = 0; i < count; i++)
                        {
                            long value = conversion.Convert(Unsafe.ReadUnaligned<long>(input + i * strides[0]));
                            Unsafe.WriteUnaligned(output + i * strides[1], swap ? BinaryPrimitives.ReverseEndianness(value) : value);
                        }
                    });
                    return;
                }

                DType native = to.isnative ? to : to.newbyteorder("=");
                VStringAllocator allocator = column.Storage.VStringSlice?.Allocator;
                NDCastInfo cast = DTypeCasting.GetDTypeTransferFunction(aligned: false, -1, -1, from, native,
                    moveReferences: false, out _, srcAllocator: allocator);
                UnmanagedStorage.RawArrayAssignArray(records.Storage, column.Storage, null,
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
}
