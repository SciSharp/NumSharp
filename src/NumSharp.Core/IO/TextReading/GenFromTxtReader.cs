using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Text;
using NumSharp.Backends;
using NumSharp.Backends.Strings;

namespace NumSharp.IO
{
    internal static partial class GenFromTxtReader
    {
        internal static object Read(LoadTxtLineReader source, object dtype, GenFromTxtLineSplitter splitter,
            int skipHeader, int skipFooter, object converters, object missing, object filling, object usecols,
            object names, object exclude, string delete, string replaceSpace, object nameCase, string defaultFormat,
            bool unpack, bool useMask, bool loose, bool invalidRaise, int? maxRows, bool byteConverters, int ndmin)
        {
            if (converters is not (null or IDictionary))
                throw new TypeError($"The input argument 'converter' should be a valid dictionary (got '<class '{NDPyObject.TypeName(converters)}'>' instead)");

            int skipped = 0;
            while (skipped < skipHeader && source.TryReadLine(out _))
                skipped++;
            List<Range> fields = new List<Range>();
            ReadOnlyMemory<char> rawLine = default;
            ReadOnlySpan<char> first = default;
            bool readHeader = names is true;
            string[] header = null;
            long lineNumber = (long)skipHeader + 1;
            while (source.TryReadLine(out ReadOnlyMemory<char> candidate))
            {
                if (readHeader && header is null)
                {
                    ReadOnlySpan<char> headerLine = splitter.SplitHeader(candidate.Span, fields);
                    if (fields.Count != 0)
                    {
                        header = new string[fields.Count];
                        for (int i = 0; i < header.Length; i++)
                            header[i] = headerLine[fields[i]].ToString();
                    }
                    lineNumber++;
                    fields.Clear();
                    continue;
                }
                first = splitter.Split(candidate.Span, fields);
                if (fields.Count != 0)
                {
                    rawLine = candidate;
                    break;
                }
                if (readHeader)
                    lineNumber++;
            }

            if (readHeader && header is null)
                throw new IndexError("list index out of range");

            DType descr = ResolveDType(dtype);
            string[] fileNames = PrepareColumnNames(header, names, descr, exclude, delete, replaceSpace, nameCase, "f%i");
            int fileWidth = header?.Length ?? fields.Count;
            if (fileWidth == 0 && descr is { RecordLayout: null } && fileNames is not null)
                fileWidth = fileNames.Length;
            int[] selection = SelectColumns(usecols, fileWidth, fileNames);
            int count = selection?.Length ?? fileWidth;
            string[] descriptorNames = fileNames;
            if (descr is not null && fileNames is not null)
            {
                string[] toValidate = names is null && defaultFormat != "f%i" && HasDefaultColumnNames(fileNames)
                    ? new string[fileNames.Length] : fileNames;
                descriptorNames = PrepareColumnNames(null, toValidate, descr, exclude, delete, replaceSpace, nameCase, defaultFormat);
            }
            if (descr is { RecordLayout: null } && names is not null)
                descr = RepeatNamedDType(descr, descriptorNames);
            bool rename = names is not null || !fileNames.AsSpan().SequenceEqual(descriptorNames);
            DType records = PrepareRecordDescriptor(descr, descriptorNames, selection, count, rename, defaultFormat);
            string[] outputNames = records?.names ?? RequestedColumnNames(descriptorNames, selection, count, names is not null);
            Column[] columns = MakeColumns(count, missing, filling, selection, outputNames ?? records?.names);
            SetConverters(columns, converters as IDictionary, selection, first, readHeader ? null : fields, byteConverters, fileNames);

            using NDScope scope = NDScope.Open();
            bool stream = records is null && outputNames is null && descr?.Meta == DType.Double.Meta && (converters is null or IDictionary { Count: 0 }) &&
                loose && skipFooter <= 0 && PrepareFloatFills(columns);
            using LoadTxtReader.LoadTxtNumericSink numbers = stream ? new LoadTxtReader.LoadTxtNumericSink(descr, false) : null;
            using LoadTxtReader.LoadTxtNumericSink masks = stream && useMask ? new LoadTxtReader.LoadTxtNumericSink(DType.Boolean, false) : null;
            List<string> retainedRows = stream ? null : new List<string>();
            List<Range> retainedFields = stream ? null : new List<Range>();
            List<(long Line, int Fields)> invalid = null;
            int rows = 0;
            long lines = source.RemainingLines;
            if (lines >= 0)
            {
                long reserve = Math.Min(lines + 1, maxRows ?? int.MaxValue);
                numbers?.Reserve(reserve, count);
                masks?.Reserve(reserve, count);
                // Avoid repeatedly growing the lists on large sources with a known row count.
                // Cap the initial reservation because comments and invalid rows may leave most of it unused.
                if (!stream && fields.Count != 0)
                {
                    retainedRows.EnsureCapacity((int)Math.Min(reserve, 1_048_576));
                    retainedFields.EnsureCapacity((int)Math.Min(reserve * count, 1_048_576));
                }
            }

            // StringConverter probes the first row before this loop. Actual callbacks run after
            // validation and footer removal, in column order.
            ReadOnlySpan<char> line = first;
            while (true)
            {
                if (fields.Count != 0)
                {
                    if (!HasSelectedColumns(fields.Count, count, selection))
                    {
                        (invalid ??= new List<(long, int)>()).Add((lineNumber, fields.Count));
                    }
                    else
                    {
                        if (stream)
                            AppendFloatRow(numbers, masks, columns, line, fields, selection);
                        else
                            RetainRow(retainedRows, retainedFields, rawLine, line, fields, selection, count);
                        rows++;
                        if (rows == maxRows)
                            break;
                    }
                }
                if (!source.TryReadLine(out ReadOnlyMemory<char> next))
                    break;
                rawLine = next;
                line = splitter.Split(next.Span, fields);
                lineNumber++;
            }

            if (descr is null)
                InferColumns(columns, retainedRows, retainedFields, skipHeader, byteConverters);
            int footer = ValidateRows(invalid, rows, count, skipFooter, skipHeader, invalidRaise);
            rows = Math.Max(0, rows - footer);

            NDArray data;
            NDArray mask;
            if (stream)
            {
                int width = rows == 0 ? 1 : count;
                data = numbers.Finish(rows, width);
                mask = masks?.Finish(rows, width);
            }
            else
            {
                if (records is not null || RequiresRecordResult(descr, columns, outputNames))
                    return ConvertRecordRows(scope, records, descr, outputNames, columns, rows, retainedRows,
                        retainedFields, loose, useMask, byteConverters, unpack, ndmin, defaultFormat);
                (data, mask) = ConvertRows(descr, columns, rows, retainedRows, retainedFields, loose, useMask, byteConverters);
            }

            data = ShapeResult(data, ndmin, unpack);
            if (mask is null)
                return scope.Returns(data);
            mask = ShapeResult(mask, ndmin, unpack);
            return new NDMaskedArray(scope.Returns(data), scope.Returns(mask));
        }

        private static DType ResolveDType(object dtype)
        {
            DType descr = dtype switch
            {
                null => null,
                DType native => native,
                string spelling => np.dtype(spelling),
                Type clr => np.dtype(clr),
                NPTypeCode code => np.dtype(code),
                NDScalarType scalar => np.dtype(scalar),
                _ => throw new TypeError(string.Create(CultureInfo.InvariantCulture, $"Cannot interpret '{dtype}' as a data type"))
            };
            return descr is null || descr.isnative || descr.RecordLayout is not null ? descr : descr.Meta.ensure_canonical(descr);
        }

        private static int[] SelectColumns(object usecols, int length, string[] names)
        {
            int[] selected = usecols switch
            {
                null => null,
                int index => new[] { index },
                IEnumerable<int> indices => new List<int>(indices).ToArray(),
                string namesList => DecodeColumns(namesList.Split(','), names),
                IEnumerable<object> sequence => DecodeColumns(sequence, names),
                _ => throw new TypeError("usecols must be an integer or a sequence of integers.")
            };
            if (selected is null || selected.Length == 0)
                return null;
            for (int i = 0; i < selected.Length; i++)
                selected[i] = Normalize(selected[i], length);
            return selected;
        }

        private static int[] DecodeColumns(IEnumerable<object> request, string[] names)
        {
            List<int> columns = new();
            foreach (object value in request)
            {
                if (value is int index)
                    columns.Add(index);
                else if (value is string name && names is not null)
                {
                    int match = Array.IndexOf(names, name.Trim());
                    if (match < 0)
                        throw new ValueError($"'{name.Trim()}' is not in list");
                    columns.Add(match);
                }
                else
                    throw new TypeError("usecols names require named columns");
            }
            return columns.ToArray();
        }

        private static int Normalize(int index, int length) => index < 0 ? index + length : index;

        private static bool HasSelectedColumns(int current, int expected, int[] selection)
        {
            if (selection is null)
                return current == expected;
            foreach (int position in selection)
                if ((uint)Normalize(position, current) >= (uint)current)
                    return false;
            return true;
        }

        private static Range GetField(List<Range> fields, int[] selection, int col)
            => fields[selection is null ? col : Normalize(selection[col], fields.Count)];

        private static void AppendFloatRow(LoadTxtReader.LoadTxtNumericSink data, LoadTxtReader.LoadTxtNumericSink mask,
            Column[] columns, ReadOnlySpan<char> line, List<Range> fields, int[] selection)
        {
            for (int col = 0; col < columns.Length; col++)
            {
                ReadOnlySpan<char> field = line[GetField(fields, selection, col)];
                Column column = columns[col];
                if (!TryFloat(field, out double value))
                    value = column.FloatFill;
                data.AppendNative(value);
                if (mask is not null)
                    mask.AppendNative(column.IsMissing(field));
            }
        }

        private static bool PrepareFloatFills(Column[] columns)
        {
            foreach (Column column in columns)
            {
                if (column.Fill is not (null or double or float or int or long or bool))
                    return false;
                column.FloatFill = column.Fill switch
                {
                    null => PositiveNaN,
                    double value => value,
                    float value => value,
                    int value => value,
                    long value => value,
                    bool value => value ? 1.0 : 0.0,
                    _ => throw new InvalidOperationException()
                };
            }
            return true;
        }

        private static void RetainRow(List<string> rows, List<Range> ranges, ReadOnlyMemory<char> raw, ReadOnlySpan<char> line,
            List<Range> fields, int[] selection, int count)
        {
            // A string-backed source can be retained as-is. Readers over pooled or reusable char buffers need a copy.
            int start = 0;
            if (MemoryMarshal.TryGetString(raw, out string original, out int origin, out _) &&
                raw.Span.Overlaps(line, out int slice))
            {
                rows.Add(original);
                start = origin + slice;
            }
            else
            {
                rows.Add(line.ToString());
            }
            for (int col = 0; col < count; col++)
            {
                Range field = GetField(fields, selection, col);
                if (start != 0)
                {
                    (int offset, int length) = field.GetOffsetAndLength(line.Length);
                    field = new Range(start + offset, start + offset + length);
                }
                ranges.Add(field);
            }
        }

        private static int ValidateRows(List<(long Line, int Fields)> invalid, int rows, int count,
            int skipFooter, int skipHeader, bool invalidRaise)
        {
            int footer = Math.Max(skipFooter, 0);
            if (invalid is null)
                return footer;
            int toReport = invalid.Count;
            if (footer > 0)
            {
                long cutoff = (long)rows + invalid.Count - footer + skipHeader;
                while (toReport > 0 && invalid[toReport - 1].Line > cutoff)
                    toReport--;
                footer = Math.Max(0, footer - (invalid.Count - toReport));
            }
            if (toReport != 0)
            {
                StringBuilder message = new StringBuilder("Some errors were detected !");
                for (int i = 0; i < toReport; i++)
                {
                    (long line, int columns) = invalid[i];
                    message.Append(CultureInfo.InvariantCulture, $"\n    Line #{line} (got {columns} columns instead of {count})");
                }
                if (invalidRaise)
                    throw new ValueError(message.ToString());
                System.Diagnostics.Trace.TraceWarning(message.ToString());
            }
            return footer;
        }

        private static NDArray ShapeResult(NDArray value, int ndmin, bool unpack)
        {
            if (ndmin < 2)
                value = np.squeeze(value);
            if (ndmin == 1 && value.ndim == 0)
                value = np.atleast_1d(value);
            return unpack ? value.T : value;
        }
    }
}
