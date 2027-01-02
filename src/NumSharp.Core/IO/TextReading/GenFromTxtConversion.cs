using System;
using System.Buffers;
using System.Collections.Generic;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.ExceptionServices;
using System.Text;
using NumSharp.Backends.Strings;
using NumSharp.Backends.Temporal;

namespace NumSharp.IO
{
    internal static partial class GenFromTxtReader
    {
        private static unsafe (NDArray Data, NDArray Mask) ConvertRows(DType requested, Column[] columns,
            int count, List<string> rows, List<Range> fields, bool loose, bool useMask, bool byteConverters)
        {
            DType dtype = ResultType(requested, columns);
            if (dtype.Meta is DatetimeDTypeMeta { IsTimedelta: false } dates && dtype.DatetimeMetadata.Value.IsGeneric &&
                Array.TrueForAll(columns, static column => column.Converter is null))
            {
                NPY_DATETIMEUNIT finest = NPY_DATETIMEUNIT.NPY_FR_GENERIC;
                ValueError firstError = null;
                for (int row = 0; row < count; row++)
                    for (int col = 0; col < columns.Length; col++)
                    {
                        ReadOnlySpan<char> token = RecordToken(rows, fields, row, col, columns.Length);
                        try
                        {
                            NPY_DATETIMEUNIT unit = TemporalText.ParseDate(token).Unit;
                            if (unit != NPY_DATETIMEUNIT.NPY_FR_GENERIC && (finest == NPY_DATETIMEUNIT.NPY_FR_GENERIC || unit > finest))
                                finest = unit;
                        }
                        catch (ValueError error)
                        {
                            firstError ??= error;
                        }
                    }
                if (firstError is not null)
                {
                    if (finest == NPY_DATETIMEUNIT.NPY_FR_GENERIC)
                        throw new ValueError("Cannot create a NumPy datetime other than NaT with generic units");
                    ExceptionDispatchInfo.Throw(firstError);
                }
                dtype = dates.Descr(finest);
            }
            bool flexible = dtype.Meta is StringDTypeMeta && dtype.itemsize == 0;
            if (count == 0 && requested is null && flexible)
                throw new ValueError("max() iterable argument is empty");
            int width = count == 0 ? 1 : columns.Length;
            Shape shape = new Shape(count, width);
            NDArray mask = useMask ? new NDArray(DType.Boolean, shape, false) : null;
            byte* maskAddress = mask is null ? null : (byte*)mask.Storage.Address;
            NDArray data = flexible ? null : new NDArray(dtype, shape, false);
            byte* address = data is null ? null : (byte*)data.Storage.Address;
            int used = flexible ? checked(count * columns.Length) : 0;
            object[] tokens = used == 0 ? null : ArrayPool<object>.Shared.Rent(used);
            int widest = 1;
            try
            {
                for (int col = 0; col < columns.Length; col++)
                {
                    Column column = columns[col];
                    DType parseType = requested ?? InferredType(column.Inferred);
                    DatetimeDTypeMeta dateParser = column.Converter is null && dtype.kind == 'M' ? (DatetimeDTypeMeta)dtype.Meta : null;
                    for (int row = 0; row < count; row++)
                    {
                        long index = (long)row * columns.Length + col;
                        ReadOnlySpan<char> field = rows[row].AsSpan()[fields[(int)index]];
                        bool missing = column.IsMissing(field);
                        if (maskAddress != null)
                            maskAddress[index] = missing ? (byte)1 : (byte)0;
                        if (dateParser is not null)
                        {
                            long ticks = dateParser.ParseTicks(field, dtype.DatetimeMetadata.Value);
                            Unsafe.WriteUnaligned(address + index * sizeof(long), ticks);
                            continue;
                        }
                        object value = ConvertField(column, parseType, field, loose, missing, byteConverters);
                        if (flexible)
                        {
                            tokens[(int)index] = value;
                            widest = Math.Max(widest, TextWidth(value));
                        }
                        else
                            dtype.Meta.setitem(dtype, value, address + index * dtype.itemsize, data.Storage.InternalArray);
                    }
                }
                if (flexible)
                {
                    bool encode = requested is null && byteConverters && dtype.kind == 'U' && FitsLatin1(tokens, used);
                    if (encode)
                    {
                        System.Diagnostics.Trace.TraceWarning(
                            "Reading unicode strings without specifying the encoding argument is deprecated. Set the encoding, use None for the system default.");
                    }
                    dtype = np.dtype(FormattableString.Invariant($"{(encode ? 'S' : dtype.kind)}{widest}"));
                    data = new NDArray(dtype, shape, false);
                    address = (byte*)data.Storage.Address;
                    for (int i = 0; i < used; i++)
                    {
                        byte* element = address + (long)i * dtype.itemsize;
                        if (encode)
                        {
                            Span<byte> cell = new Span<byte>(element, dtype.itemsize);
                            string text = tokens[i] as string ?? NDPyObject.Str(tokens[i]);
                            int length = Encoding.Latin1.GetBytes(text.AsSpan(), cell);
                            cell[length..].Clear();
                        }
                        else
                            dtype.Meta.setitem(dtype, tokens[i], element, data.Storage.InternalArray);
                    }
                }
                return (data, mask);
            }
            finally
            {
                if (tokens is not null)
                {
                    Array.Clear(tokens, 0, used);
                    ArrayPool<object>.Shared.Return(tokens);
                }
            }
        }

        private static bool FitsLatin1(object[] tokens, int count)
        {
            for (int i = 0; i < count; i++)
            {
                string text = tokens[i] as string ?? NDPyObject.Str(tokens[i]);
                foreach (char character in text)
                    if (character > '\u00ff')
                        return false;
            }
            return true;
        }

        private static DType ResultType(DType requested, Column[] columns)
        {
            if (requested is not null)
            {
                foreach (Column column in columns)
                {
                    if (column.Converter is null || column.ConvertedType?.Meta == requested.Meta)
                        continue;
                    if (columns.Length > 1)
                        throw new NotSupportedException("genfromtxt columns with converter-defined dtypes require structured dtypes.");
                    return column.ConvertedType ?? throw new NotSupportedException(
                        "genfromtxt could not infer a NumSharp storage dtype for the converter.");
                }
                return requested;
            }

            DType result = null;
            foreach (Column column in columns)
            {
                if (column.Converter is null && !column.Checked)
                    continue;
                DType current = column.Converter is null ? InferredType(column.Inferred) : column.ConvertedType;
                if (current is null)
                    throw new NotSupportedException("genfromtxt could not infer a NumSharp storage dtype for the converter.");
                if (result is not null && result.Meta != current.Meta)
                    throw new NotSupportedException("genfromtxt columns with different dtypes require structured dtypes.");
                result = current;
            }
            return result ?? throw new NotSupportedException("genfromtxt needs a structured dtype for this inferred result.");
        }

        private static int TextWidth(object value)
        {
            return value switch
            {
                string text => NDStringCodec.CodePointCount(text),
                byte[] bytes => bytes.Length,
                _ => NDStringCodec.CodePointCount(NDPyObject.Str(value))
            };
        }

        private static object ConvertField(Column column, DType dtype, ReadOnlySpan<char> field, bool loose, bool missing, bool byteConverters)
        {
            NPTypeCode type = dtype.GetTypeCode();
            if (column.Converter is not null)
            {
                try
                {
                    return CallConverter(column.Converter, field, byteConverters);
                }
                catch (Exception error) when (error is ValueError or FormatException) { }
            }
            else
            {
                try
                {
                    if (TryParseField(field, dtype, out object value))
                        return value;
                }
                catch (UnicodeEncodeError) { }
            }

            if (!loose && !missing)
                throw new ValueError($"Cannot convert string '{field}'");
            if (column.Fill is not null)
                return column.Fill;
            return KindOf(type) switch
            {
                FieldKind.Boolean => false,
                FieldKind.Integer => -1L,
                FieldKind.Float => PositiveNaN,
                FieldKind.Complex => new Complex(PositiveNaN, 0),
                _ => "???"
            };
        }

        private static bool TryParseField(ReadOnlySpan<char> text, DType descriptor, out object value)
        {
            NPTypeCode type = descriptor.GetTypeCode();
            if (type == NPTypeCode.DateTime64)
            {
                value = text.ToString();
                return true;
            }
            value = null;
            switch (KindOf(type))
            {
                case FieldKind.Boolean:
                    if (!TryBoolean(text, out bool boolean))
                        return false;
                    value = boolean;
                    return true;
                case FieldKind.Integer:
                    if (type is NPTypeCode.Int64 or NPTypeCode.UInt64)
                        return TryInteger(text, type, out value);
                    if (!TryFloat(text, out double integer) || double.IsNaN(integer))
                        return false;
                    if (double.IsInfinity(integer))
                        throw new OverflowError("cannot convert float infinity to integer");
                    value = integer >= long.MinValue && integer < 9223372036854775808.0
                        ? (object)(long)integer : new BigInteger(integer);
                    return true;
                case FieldKind.Float:
                    if (!TryFloat(text, out double number))
                        return false;
                    value = number;
                    return true;
                case FieldKind.Complex:
                    if (!TryComplex(text, out Complex complex))
                        return false;
                    value = complex;
                    return true;
                default:
                    if (descriptor.kind == 'S')
                    {
                        NDStringCodec.ThrowIfNotEncodable(text, '\u00ff', "latin-1", "ordinal not in range(256)");
                        byte[] bytes = new byte[text.Length];
                        Encoding.Latin1.GetBytes(text, bytes);
                        value = bytes;
                    }
                    else
                        value = text.ToString();
                    return true;
            }
        }
    }
}
