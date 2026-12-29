using System;
using System.Buffers;
using System.Collections.Generic;
using System.Globalization;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Text;
using NumSharp.Backends;
using NumSharp.Backends.Strings;

namespace NumSharp.IO
{
    internal static partial class GenFromTxtReader
    {
        private readonly struct RecordColumn
        {
            internal readonly DType Type;
            internal readonly int Offset;

            internal RecordColumn(DType type, int offset)
            {
                Type = type;
                Offset = offset;
            }
        }

        private static bool RequiresRecordResult(DType requested, Column[] columns, string[] names)
        {
            if (names is not null || requested is null && columns.Length == 0)
                return true;
            DType first = null;
            foreach (Column column in columns)
            {
                if (requested is null && column.Converter is null && !column.Checked)
                    continue;
                DType current = column.ConvertedType ?? requested ?? InferredType(column.Inferred);
                first ??= current;
                if (!ReferenceEquals(current.Meta, first.Meta))
                    return true;
            }
            return false;
        }

        private static unsafe object ConvertRecordRows(NDScope scope, DType descriptor, DType requested, string[] names,
            Column[] columns, int rows, List<string> text, List<Range> ranges, bool loose, bool masked, bool binary,
            bool unpack, int ndmin, string defaultFormat)
        {
            if (descriptor is null && rows != 0 && names is not null && names.Length < columns.Length)
                throw new ValueError(string.Create(CultureInfo.InvariantCulture,
                    $"could not assign tuple of length {columns.Length} to structure with {names.Length} fields."));
            DTypeField[] inferred = descriptor is null ? new DTypeField[columns.Length] : null;
            object[][] cache = null;
            bool[] encodeBytes = null;
            try
            {
                if (inferred is not null)
                {
                    // Ordinary fixed-width columns can go straight into the record buffer. Inferred text widths
                    // come from the recorded tokens. Converter-produced text needs its values kept to size its field.
                    bool cacheConversions = false;
                    bool hasLegacyStrings = false;
                    bool fitsLatin1 = true;
                    HashSet<string> unique = names is null ? null : new HashSet<string>(columns.Length, StringComparer.Ordinal);
                    for (int col = 0; col < inferred.Length; col++)
                    {
                        DType type = columns[col].ConvertedType ?? requested ?? InferredType(columns[col].Inferred);
                        if (type.Meta is StringDTypeMeta && type.itemsize == 0 && columns[col].Converter is not null)
                            cacheConversions = true;
                        string name = names is not null && col < names.Length && names[col] is string supplied
                            ? supplied : GenColumnName(defaultFormat, col);
                        if (unique is not null && !unique.Add(name))
                            throw new ValueError($"field '{name}' occurs more than once");
                        inferred[col] = new DTypeField(name, type);
                    }

                    for (int col = 0; col < inferred.Length; col++)
                    {
                        DTypeField definition = inferred[col];
                        DType type = definition.DType;
                        Column column = columns[col];
                        bool flex = type.Meta is StringDTypeMeta && type.itemsize == 0;
                        int widest = 1;
                        bool legacyString = flex && binary && requested is null && type.kind == 'U';
                        hasLegacyStrings |= legacyString;
                        object[] values = null;
                        if (cacheConversions && rows != 0 && (column.Converter is not null || !loose || column.Missing is not null))
                        {
                            cache ??= new object[inferred.Length][];
                            cache[col] = values = ArrayPool<object>.Shared.Rent(rows);
                        }
                        if (flex || values is not null)
                        {
                            for (int row = 0; row < rows; row++)
                            {
                                ReadOnlySpan<char> token = RecordToken(text, ranges, row, col, columns.Length);
                                if (values is not null)
                                {
                                    object value = ConvertField(column, type, token, loose, column.IsMissing(token), binary);
                                    values[row] = value;
                                    if (flex && value is not byte[])
                                        token = (value as string ?? NDPyObject.Str(value)).AsSpan();
                                }
                                if (flex)
                                {
                                    widest = Math.Max(widest, values is null ? NDStringCodec.CodePointCount(token) : TextWidth(values[row]));
                                    if (legacyString && fitsLatin1 && token.IndexOfAnyInRange('\u0100', '\uffff') >= 0)
                                        fitsLatin1 = false;
                                }
                            }
                        }

                        if (flex)
                        {
                            DType sized = (type.kind == 'S' ? DTypeRegistry.Bytes : DTypeRegistry.Str).Descr(widest);
                            inferred[col] = new DTypeField(definition.Name, sized);
                        }
                    }
                    if (hasLegacyStrings)
                    {
                        System.Diagnostics.Trace.TraceWarning(
                            "Reading unicode strings without specifying the encoding argument is deprecated. Set the encoding, use None for the system default.");
                        if (fitsLatin1)
                        {
                            encodeBytes = new bool[columns.Length];
                            for (int col = 0; col < inferred.Length; col++)
                            {
                                DTypeField field = inferred[col];
                                if (field.DType.kind != 'U')
                                    continue;
                                encodeBytes[col] = true;
                                inferred[col] = new DTypeField(field.Name, DTypeRegistry.Bytes.Descr(field.DType.itemsize / sizeof(uint)));
                            }
                        }
                    }
                    descriptor = np.dtype(inferred);
                }

                List<RecordColumn> leaves = new(columns.Length);
                CollectRecordColumns(descriptor, 0, leaves);
                if (rows != 0 && (leaves.Count > columns.Length || leaves.Count < columns.Length && leaves.Count <= 1))
                    throw new ValueError(string.Create(CultureInfo.InvariantCulture,
                        $"could not assign tuple of length {columns.Length} to structure with {leaves.Count} fields."));
                NDArray data = np.zeros(rows, descriptor);
                DType maskType = masked ? RecordMaskDType(descriptor) : null;
                NDArray mask = masked ? np.zeros(rows, maskType) : null;
                List<RecordColumn> maskLeaves = null;
                if (mask is not null)
                {
                    maskLeaves = new List<RecordColumn>(leaves.Count);
                    CollectRecordColumns(maskType, 0, maskLeaves);
                }
                byte* address = data.Storage.Address;
                byte* maskAddress = mask is null ? null : mask.Storage.Address;
                for (int col = 0; col < leaves.Count && rows > 0; col++)
                {
                    RecordColumn leaf = leaves[col];
                    Column column = columns[col];
                    bool latin = encodeBytes?[col] ?? false;
                    object[] converted = cache?[col];
                    DType native = leaf.Type.isnative ? leaf.Type : leaf.Type.newbyteorder("=");
                    NPTypeCode code = native.GetTypeCode();
                    bool direct = converted is null && column.Converter is null;
                    for (int row = 0; row < rows; row++)
                    {
                        ReadOnlySpan<char> token = RecordToken(text, ranges, row, col, columns.Length);
                        bool missing = column.IsMissing(token);
                        if (maskAddress != null)
                            maskAddress[(long)row * maskType.itemsize + maskLeaves[col].Offset] = missing ? (byte)1 : (byte)0;
                        byte* cell = address + (long)row * descriptor.itemsize + leaf.Offset;
                        if (latin)
                        {
                            if (converted is not null)
                                token = (converted[row] as string ?? NDPyObject.Str(converted[row])).AsSpan();
                            Encoding.Latin1.GetBytes(token, new Span<byte>(cell, leaf.Type.itemsize));
                        }
                        else if (!direct || !TryWriteRecordToken(native, code, token, cell))
                        {
                            object value = converted is not null ? converted[row] : ConvertField(column, native, token, loose, missing, binary);
                            native.Meta.setitem(native, value, cell, data.Storage.InternalArray);
                        }
                    }
                    if (!leaf.Type.isnative)
                        leaf.Type.Meta.copyswapn(leaf.Type, address + leaf.Offset, descriptor.itemsize, null, 0, rows, swap: true);
                }

                data = ShapeRecords(data, ndmin);
                if (mask is not null)
                    mask = ShapeRecords(mask, ndmin);
                if (unpack)
                    return UnpackRecords(scope, data, mask);
                if (mask is null)
                    return scope.Returns(data);
                return new NDMaskedArray(scope.Returns(data), scope.Returns(mask));
            }
            finally
            {
                if (cache is not null)
                    foreach (object[] column in cache)
                        if (column is not null)
                        {
                            Array.Clear(column, 0, rows);
                            ArrayPool<object>.Shared.Return(column);
                        }
            }
        }

        private static ReadOnlySpan<char> RecordToken(List<string> rows, List<Range> fields, int row, int column, int width)
            => rows[row].AsSpan()[fields[row * width + column]];

        private static unsafe bool TryWriteRecordToken(DType type, NPTypeCode code, ReadOnlySpan<char> token, byte* cell)
        {
            switch (code)
            {
                case NPTypeCode.Boolean when TryBoolean(token, out bool boolean):
                    *cell = boolean ? (byte)1 : (byte)0;
                    return true;
                case NPTypeCode.Int64 or NPTypeCode.UInt64 when TryIntegerBits(token, code, out ulong bits):
                    Unsafe.WriteUnaligned(cell, bits);
                    return true;
                case NPTypeCode.Double when TryFloat(token, out double number):
                    Unsafe.WriteUnaligned(cell, number);
                    return true;
                case NPTypeCode.Complex64 when TryComplex(token, out Complex narrowComplex):
                    Unsafe.WriteUnaligned(cell, (Complex64)narrowComplex);
                    return true;
                case NPTypeCode.Complex when TryComplex(token, out Complex complex):
                    Unsafe.WriteUnaligned(cell, complex);
                    return true;
                case NPTypeCode.DateTime64:
                    long ticks = ((DatetimeDTypeMeta)type.Meta).ParseTicks(token, type.DatetimeMetadata.Value);
                    Unsafe.WriteUnaligned(cell, ticks);
                    return true;
                case NPTypeCode.String when type.kind == 'U':
                    NDStringCodec.WriteUcs4(token, (uint*)cell, type.itemsize / sizeof(uint));
                    return true;
                case NPTypeCode.String or NPTypeCode.Void when (type.kind == 'S' || code == NPTypeCode.Void)
                    && token.IndexOfAnyInRange('\u0100', '\uffff') < 0:
                    Encoding.Latin1.GetBytes(token[..Math.Min(token.Length, type.itemsize)], new Span<byte>(cell, type.itemsize));
                    return true;
                default:
                    return false;
            }
        }

        private static void CollectRecordColumns(DType type, int offset, List<RecordColumn> leaves)
        {
            if (type.RecordLayout is not { } record)
                leaves.Add(new RecordColumn(type, offset));
            else
                foreach (ref readonly StructuredDTypeLayout.Field field in record.Ordered)
                    CollectRecordColumns(field.DType, offset + field.Offset, leaves);
        }

        private static DType RecordMaskDType(DType record)
        {
            if (record.RecordLayout is not { } layout)
                return DType.Boolean;
            DTypeField[] fields = new DTypeField[layout.Ordered.Length];
            for (int i = 0; i < fields.Length; i++)
            {
                ref readonly StructuredDTypeLayout.Field field = ref layout.Ordered[i];
                fields[i] = new DTypeField(field.Name, RecordMaskDType(field.DType), title: field.Title);
            }
            return np.dtype(fields);
        }

        private static NDArray ShapeRecords(NDArray records, int ndmin) => ndmin switch
        {
            0 => np.squeeze(records),
            2 => records.reshape(records.size, 1),
            _ => records,
        };

        private static object UnpackRecords(NDScope scope, NDArray records, NDArray masks)
        {
            ReadOnlySpan<StructuredDTypeLayout.Field> fields = records.dtype.RecordLayout.Ordered;
            if (fields.Length == 1)
            {
                NDArray value = CopyColumn(records, fields[0]);
                if (masks is null)
                    return scope.Returns(value);
                NDArray flag = CopyColumn(masks, masks.dtype.RecordLayout.Ordered[0]);
                return new NDMaskedArray(scope.Returns(value), scope.Returns(flag));
            }
            if (masks is null)
            {
                NDArray[] columns = new NDArray[fields.Length];
                for (int i = 0; i < columns.Length; i++)
                    columns[i] = CopyColumn(records, fields[i]);
                return scope.Returns(columns);
            }

            ReadOnlySpan<StructuredDTypeLayout.Field> maskFields = masks.dtype.RecordLayout.Ordered;
            NDMaskedArray[] masked = new NDMaskedArray[fields.Length];
            NDArray[] values = new NDArray[fields.Length];
            NDArray[] flags = new NDArray[fields.Length];
            for (int i = 0; i < masked.Length; i++)
            {
                values[i] = CopyColumn(records, fields[i]);
                flags[i] = CopyColumn(masks, maskFields[i]);
                masked[i] = new NDMaskedArray(values[i], flags[i]);
            }
            scope.Returns(values);
            scope.Returns(flags);
            return masked;
        }

        private static unsafe NDArray CopyColumn(NDArray records, StructuredDTypeLayout.Field field)
        {
            DType source = field.DType;
            int offset = field.Offset;
            if (source.itemsize == 0 && source.Meta is StringDTypeMeta)
                throw new NotSupportedException("Unpacking a zero-width fixed string field requires a zero-width array view.");
            if (source.itemsize > 0 && source.isnative && records.dtype.itemsize % source.itemsize == 0)
                return records.getfield(source, offset);
            NDArray column = NDArray.ForOverwrite(source, records.Shape.AsClean());
            UnmanagedStorage.RawArrayAssignArray(column.Storage, records.Storage, null,
                (pointers, strides, count, _) => source.Meta.copyswapn(source, (byte*)pointers[1], strides[1],
                    (byte*)pointers[0] + offset, strides[0], count, swap: !source.isnative && source.RecordLayout is null));
            return column;
        }
    }
}
