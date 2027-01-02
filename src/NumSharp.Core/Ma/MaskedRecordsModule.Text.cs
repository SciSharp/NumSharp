using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using NumSharp.Backends;
using NumSharp.Backends.Printing;
using NumSharp.Backends.Strings;
using NumSharp.IO;

namespace NumSharp
{
    public sealed partial class MaskedRecordsModule
    {
        /// <summary>Reads a delimited text table with a header and an optional missing-value marker.</summary>
        public NDMaskedRecords fromtextfile(object fname, string delimiter = null, string commentchar = "#", string missingchar = "",
            IReadOnlyList<string> varnames = null, IReadOnlyList<DType> vartypes = null)
        {
            if (delimiter == string.Empty)
                throw new ValueError("empty separator");
            using TextReader input = OpenText(fname);
            using NDScope scope = NDScope.Open();
            string[] header = ReadHeader(input, delimiter, commentchar, fname is not string);
            IReadOnlyList<string> names = varnames ?? header;
            List<string[]> rows = new();
            int textWidth = 1;
            string line;
            while ((line = input.ReadLine()) is not null)
            {
                if (line.Length == 0 || commentchar?.Length == 1 && line[0] == commentchar[0])
                    continue;
                string[] row = SplitText(line.Trim(), delimiter);
                if (rows.Count > 0 && row.Length != rows[0].Length)
                    throw new ValueError("setting an array element with a sequence. The requested array has an inhomogeneous shape after 1 dimensions.");
                rows.Add(row);
                foreach (string cell in row)
                    textWidth = Math.Max(textWidth, PyRepr.CodePointLength(cell));
            }
            if (rows.Count == 0)
                throw new ValueError("not enough values to unpack (expected 2, got 1)");
            int count = rows[0].Length;
            int fields = Math.Min(names.Count, count);
            if (fields == 0)
                throw new IndexError("list index out of range");

            DTypeField[] members = new DTypeField[fields];
            object[] columns = new object[fields];
            for (int col = 0; col < fields; col++)
            {
                DType type = vartypes?.Count == count ? vartypes[col] : GuessTextColumn(rows[0][col], textWidth);
                string[] values = new string[rows.Count];
                bool[] missing = new bool[rows.Count];
                for (int row = 0; row < rows.Count; row++)
                {
                    values[row] = rows[row][col];
                    missing[row] = values[row] == missingchar;
                }
                NDArray data = np.array(values, type);
                NDArray mask = np.array(missing);
                columns[col] = np.ma.masked_array(data, mask, fill_value: np.ma.default_fill_value(type));
                members[col] = new DTypeField(names[col], type);
            }
            return (NDMaskedRecords)MaskedArrayModule.Yield(scope, fromarrays(columns, np.dtype(members)));
        }

        private static TextReader OpenText(object fname)
        {
            if (fname is TextReader reader)
                return reader;
            if (fname is Stream stream)
                return new StreamReader(stream);
            if (fname is FileInfo file)
                fname = file.FullName;
            if (fname is not string path)
                throw new TypeError($"expected str, bytes or os.PathLike object, not {NDPyObject.TypeName(fname)}");
            try
            {
                return new StreamReader(NDFileShare.OpenRead(path));
            }
            catch (FileNotFoundError error)
            {
                throw new FileNotFoundError($"No such file: '{path}'", error);
            }
        }

        private static string[] ReadHeader(TextReader input, string delimiter, string commentchar, bool passedReader)
        {
            bool firstLine = true;
            string line;
            while ((line = input.ReadLine()) is not null)
            {
                if (firstLine && !passedReader && line.StartsWith("\\x", StringComparison.Ordinal))
                    throw new NotImplementedError("Wow, binary file");
                firstLine = false;
                int comment = commentchar is null ? -1 : line.IndexOf(commentchar, StringComparison.Ordinal);
                string[] fields = SplitText((comment < 0 ? line : line[..comment]).Trim(), delimiter);
                if (fields.Length > 1)
                    return fields;
            }
            throw new ValueError("not enough values to unpack (expected 2, got 1)");
        }

        private static string[] SplitText(string line, string delimiter)
            => delimiter is null ? line.Split((char[])null, StringSplitOptions.RemoveEmptyEntries) : line.Split(delimiter);

        private static unsafe DType GuessTextColumn(string text, int width)
        {
            try
            {
                PythonInt.Parse(text, 10);
                return DType.Int64;
            }
            catch (ValueError) { }
            try
            {
                double number;
                NDTextParse.ParseObject(text, NPTypeCode.Double, (byte*)&number);
                return DType.Double;
            }
            catch (ValueError) { }
            try
            {
                System.Numerics.Complex number;
                NDTextParse.ParseObject(text, NPTypeCode.Complex, (byte*)&number);
                return DType.Complex;
            }
            catch (ValueError) { }
            return np.dtype("U" + width.ToString(CultureInfo.InvariantCulture));
        }
    }
}
