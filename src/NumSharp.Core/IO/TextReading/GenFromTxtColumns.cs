using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.Numerics;
using System.Text;
using NumSharp.Backends.Strings;

namespace NumSharp.IO
{
    internal static partial class GenFromTxtReader
    {
        private static readonly double PositiveNaN = BitConverter.UInt64BitsToDouble(0x7ff8000000000000UL);

        private sealed class Column
        {
            internal object Fill;
            internal double FloatFill;
            internal List<string> Missing;
            internal Func<string, object> Converter;
            internal DType ConvertedType;
            internal FieldKind Inferred;
            internal bool Checked;

            internal bool IsMissing(ReadOnlySpan<char> value)
            {
                value = GenFromTxtLineSplitter.TrimWhitespace(value);
                if (value.IsEmpty)
                    return true;
                if (Missing is not null)
                    foreach (string item in Missing)
                        if (value.SequenceEqual(item))
                            return true;
                return false;
            }
        }

        private enum FieldKind : byte
        {
            Boolean, Integer, Float, Complex, Unicode
        }

        private static Column[] MakeColumns(int count, object missing, object filling, int[] selection, string[] names)
        {
            Column[] columns = new Column[count];
            for (int i = 0; i < count; i++)
                columns[i] = new Column();

            if (missing is byte[] bytes)
                missing = Encoding.Latin1.GetString(bytes);
            ApplyColumnOption(columns, missing, selection, names, true);
            ApplyColumnOption(columns, filling, selection, names, false);
            return columns;
        }

        private static void ApplyColumnOption(Column[] columns, object option, int[] selection, string[] names, bool missing)
        {
            if (option is null)
                return;
            if (option is IDictionary mapping)
            {
                foreach (DictionaryEntry entry in mapping)
                {
                    if (entry.Key is null && missing)
                    {
                        foreach (Column col in columns)
                            AddMissing(col, entry.Value);
                        continue;
                    }
                    int column = OptionColumn(entry.Key, columns.Length, selection, names, converter: false, assignment: !missing);
                    if (column < 0)
                        continue;
                    if (missing)
                        AddMissing(columns[column], entry.Value);
                    else
                        columns[column].Fill = entry.Value;
                }
                return;
            }
            if (option is IList list)
            {
                for (int i = 0; i < columns.Length && i < list.Count; i++)
                {
                    if (missing)
                        AddMissing(columns[i], list[i]);
                    else
                        columns[i].Fill = list[i];
                }
                return;
            }
            object common = missing && option is string text ? text.Split(',') : option;
            foreach (Column column in columns)
            {
                if (missing)
                    AddMissing(column, common);
                else
                    column.Fill = common;
            }
        }

        private static void AddMissing(Column column, object values)
        {
            List<string> markers = column.Missing ??= new List<string>();
            if (values is IList list && values is not byte[])
            {
                foreach (object marker in list)
                    markers.Add(NDPyObject.Str(marker));
            }
            else
                markers.Add(NDPyObject.Str(values));
        }

        private static int OptionColumn(object key, int count, int[] selection, string[] names, bool converter, bool assignment = false)
        {
            if (key is string name)
            {
                if (names is null)
                    throw new TypeError("column names are required for a named column option");
                int named = Array.IndexOf(names, name);
                return named >= 0 && converter && selection is not null ? Array.IndexOf(selection, named) : named;
            }
            if (key is not int index)
                throw new TypeError($"list indices must be integers or slices, not {NDPyObject.TypeName(key)}");
            if (selection is not null)
            {
                int selected = Array.IndexOf(selection, index);
                if (selected >= 0 || converter)
                    return selected;
            }
            index = Normalize(index, count);
            if ((uint)index >= (uint)count)
                throw new IndexError(assignment ? "list assignment index out of range" : "list index out of range");
            return index;
        }

        private static void SetConverters(Column[] columns, IDictionary converters, int[] selection,
            ReadOnlySpan<char> first, List<Range> fields, bool byteConverters, string[] names)
        {
            if (converters is null)
                return;
            foreach (DictionaryEntry entry in converters)
            {
                int index = OptionColumn(entry.Key, columns.Length, selection, names, true);
                if (index < 0)
                    continue;
                if (entry.Value is not Func<string, object> converter)
                    throw new TypeError("genfromtxt column converters must be Func<string, object>.");
                Column column = columns[index];
                column.Converter = converter;
                object sample = column.Fill;
                if (sample is null)
                {
                    ReadOnlySpan<char> test = default;
                    if (fields is { Count: > 0 })
                    {
                        int fileColumn = selection is null ? index : selection[index];
                        if ((uint)fileColumn >= (uint)fields.Count)
                            throw new IndexError("list index out of range");
                        test = first[fields[fileColumn]];
                    }
                    try
                    {
                        sample = CallConverter(converter, test.IsEmpty ? "1" : test, byteConverters);
                    }
                    catch (Exception error) when (error is TypeError or ValueError or FormatException)
                    {
                        // StringConverter.update treats a rejected sample as None.
                    }
                }
                // A rejected sample infers Python's object dtype, which NumSharp cannot store.
                column.ConvertedType = sample is null ? null : DType.From(sample.GetType());
            }
        }

        private static object CallConverter(Func<string, object> converter, ReadOnlySpan<char> text, bool byteConverters)
        {
            if (byteConverters)
                NDStringCodec.ThrowIfNotEncodable(text, '\u00ff', "latin-1", "ordinal not in range(256)");
            return converter(text.ToString());
        }

        private static unsafe bool TryFloat(ReadOnlySpan<char> text, out double value)
        {
            if (text.IsEmpty)
            {
                value = default;
                return false;
            }
            if (LoadTxtReader.TryPythonFloatAscii(text, out value))
                return true;
            double parsed;
            TextParseStatus status = NDTextParse.TryParseText(text, NPTypeCode.Double, (byte*)&parsed);
            value = status == TextParseStatus.Ok ? parsed : default;
            return status == TextParseStatus.Ok;
        }

        private static unsafe bool TryInteger(ReadOnlySpan<char> text, NPTypeCode type, out object result)
        {
            if (TryIntegerBits(text, type, out ulong bits))
            {
                result = type == NPTypeCode.Int64 ? (object)unchecked((long)bits) : bits;
                return true;
            }
            result = null;
            return false;
        }

        private static unsafe bool TryIntegerBits(ReadOnlySpan<char> text, NPTypeCode type, out ulong bits)
        {
            ulong parsed;
            TextParseStatus status = NDTextParse.TryParseText(text, type, (byte*)&parsed);
            bits = status == TextParseStatus.Ok ? parsed : default;
            if (status == TextParseStatus.Ok)
                return true;
            if (status == TextParseStatus.TooLargeForCLong)
                throw new OverflowError("int too big to convert");
            if (status == TextParseStatus.OutOfBounds)
            {
                // Re-run only to obtain NumPy's value-dependent error message.
                NDTextParse.ParseObject(text.ToString(), type, (byte*)&parsed);
            }
            return false;
        }

        private static unsafe bool TryComplex(ReadOnlySpan<char> text, out Complex value)
        {
            Complex parsed;
            TextParseStatus status = NDTextParse.TryParseText(text, NPTypeCode.Complex, (byte*)&parsed);
            value = status == TextParseStatus.Ok ? parsed : default;
            return status == TextParseStatus.Ok;
        }

        private static bool TryBoolean(ReadOnlySpan<char> text, out bool value)
        {
            value = text.Equals("true", StringComparison.OrdinalIgnoreCase);
            return value || text.Equals("false", StringComparison.OrdinalIgnoreCase);
        }

        private static FieldKind KindOf(NPTypeCode type) => type switch
        {
            NPTypeCode.Boolean => FieldKind.Boolean,
            NPTypeCode.Single or NPTypeCode.Double or NPTypeCode.Half or NPTypeCode.Decimal => FieldKind.Float,
            NPTypeCode.Complex64 or NPTypeCode.Complex => FieldKind.Complex,
            NPTypeCode.String => FieldKind.Unicode,
            _ => FieldKind.Integer
        };

        private static DType InferredType(FieldKind kind) => kind switch
        {
            FieldKind.Boolean => DType.Boolean,
            FieldKind.Integer => DType.Int64,
            FieldKind.Float => DType.Double,
            FieldKind.Complex => DType.Complex,
            _ => DTypeRegistry.Str.singleton
        };

        private static TextParseStatus ParseStatus(ReadOnlySpan<char> field, NPTypeCode type)
        {
            unsafe
            {
                byte* scratch = stackalloc byte[16];
                return NDTextParse.TryParseText(field, type, scratch);
            }
        }

        private static bool Accepts(ReadOnlySpan<char> field, FieldKind kind) => kind switch
        {
            FieldKind.Boolean => TryBoolean(field, out _),
            FieldKind.Integer => ParseStatus(field, NPTypeCode.Int64) == TextParseStatus.Ok,
            FieldKind.Float => TryFloat(field, out _),
            FieldKind.Complex => TryComplex(field, out _),
            _ => true
        };

        private static void InferColumns(Column[] columns, List<string> rows, List<Range> fields, int skipHeader, bool byteConverters)
        {
            for (int col = 0; col < columns.Length; col++)
            {
                Column column = columns[col];
                column.Checked = true;
                if (column.Converter is not null)
                {
                    InferLockedColumn(column, col, columns.Length, rows, fields, skipHeader, byteConverters);
                    continue;
                }
                for (int row = 0; row < rows.Count; row++)
                {
                    ReadOnlySpan<char> field = rows[row].AsSpan()[fields[row * columns.Length + col]];
                    if (!Accepts(field, column.Inferred))
                    {
                        if (column.IsMissing(field))
                        {
                            if (column.Inferred == FieldKind.Boolean)
                                column.Checked = false;
                            continue;
                        }
                        column.Inferred++;
                        column.Checked = true;
                        // The new converter must also accept fields accepted by the old one.
                        row = -1;
                    }
                }
            }
        }

        private static void InferLockedColumn(Column column, int col, int width, List<string> rows,
            List<Range> fields, int skipHeader, bool byteConverters)
        {
            bool diagnosing = false;
            for (int row = 0; row < rows.Count; row++)
            {
                ReadOnlySpan<char> field = rows[row].AsSpan()[fields[row * width + col]];
                try
                {
                    CallConverter(column.Converter, field, byteConverters);
                }
                catch (Exception error) when (error is ValueError or FormatException)
                {
                    if (column.IsMissing(field))
                        continue;
                    if (diagnosing)
                        throw new ConverterError(string.Create(CultureInfo.InvariantCulture,
                            $"Converter #{col} is locked and cannot be upgraded: (occurred line #{(long)row + 1 + skipHeader} for value '{field}')"), error);
                    // NumPy replays the locked column to locate the rejected field.
                    diagnosing = true;
                    row = -1;
                }
            }
        }
    }
}
