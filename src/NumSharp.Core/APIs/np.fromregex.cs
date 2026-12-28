using System;
using System.IO;
using System.Text.RegularExpressions;
using NumSharp.Backends.Strings;
using NumSharp.IO;

namespace NumSharp
{
    public static partial class np
    {
        /// <summary>Read structured records from the matches of a regular expression.</summary>
        /// <param name="file">A path, open text reader or binary stream.</param>
        /// <param name="regexp">A pattern string, byte pattern or compiled .NET regular expression.</param>
        /// <param name="dtype">The structured dtype of the returned array.</param>
        /// <param name="encoding">The text encoding for path inputs. Open streams are interpreted as bytes.</param>
        public static unsafe NDArray fromregex(object file, object regexp, DType dtype, string encoding = null)
        {
            if (dtype?.RecordLayout is not { } layout)
                throw new TypeError("dtype must be a structured datatype.");
            bool binary = file is Stream;
            string content = file switch
            {
                string path => ReadRegexPath(path, encoding),
                FileInfo info => ReadRegexPath(info.FullName, encoding),
                TextReader reader => reader.ReadToEnd(),
                Stream stream => ReadRegexStream(stream, TextIOCodec.Latin1),
                _ => throw new TypeError("file must be a path or an open text or binary stream"),
            };
            RegexOptions options = binary ? RegexOptions.ECMAScript | RegexOptions.CultureInvariant : RegexOptions.None;
            Regex expression = regexp switch
            {
                Regex compiled => compiled,
                byte[] pattern when binary => new Regex(System.Text.Encoding.Latin1.GetString(pattern), options),
                byte[] => throw new TypeError("cannot use a bytes pattern on a string-like object"),
                string pattern => CompileRegexPattern(pattern, options, binary),
                _ => throw new TypeError("first argument must be string or compiled pattern"),
            };

            int count = 0;
            foreach (ValueMatch match in expression.EnumerateMatches(content.AsSpan()))
                count++;
            if (count == 0)
                return empty(0, dtype);

            int[] groupNumbers = expression.GetGroupNumbers();
            int captures = groupNumbers.Length - 1;
            if (captures <= 1)
            {
                if (layout.Ordered.IsEmpty)
                    throw new IndexError("tuple index out of range");
                int capture = groupNumbers[captures];
                DType first = layout.Ordered[0].DType;
                if (first.Meta is StringDTypeMeta text && first.itemsize == 0)
                {
                    int width = 1;
                    for (Match match = expression.Match(content); match.Success; match = match.NextMatch())
                    {
                        ReadOnlySpan<char> value = match.Groups[capture].ValueSpan;
                        width = Math.Max(width, binary ? value.Length : NDStringCodec.CodePointCount(value));
                    }
                    first = text.Descr(width);
                }
                using NDArray cells = empty(count, first);
                byte* cell = cells.Storage.Address;
                for (Match match = expression.Match(content); match.Success; match = match.NextMatch())
                {
                    first.Meta.setitem(first, RegexValue(match.Groups[capture], binary), cell, cells.Storage.InternalArray);
                    cell += first.itemsize;
                }
                return cells.view(dtype);
            }

            if (captures != layout.Ordered.Length)
                throw new ValueError(FormattableString.Invariant($"could not assign tuple of length {captures} to structure with {layout.Ordered.Length} fields."));
            NDArray result = zeros(count, dtype);
            try
            {
                object[] record = new object[captures];
                int row = 0;
                for (Match match = expression.Match(content); match.Success; match = match.NextMatch())
                {
                    for (int i = 0; i < record.Length; i++)
                        record[i] = RegexValue(match.Groups[groupNumbers[i + 1]], binary);
                    result.SetAtIndex(record, row++);
                }
                return result;
            }
            catch
            {
                result.Dispose();
                throw;
            }
        }

        private static Regex CompileRegexPattern(string pattern, RegexOptions options, bool binary)
        {
            if (binary)
                NDStringCodec.ThrowIfNotEncodable(pattern, '\u00ff', "latin-1", "ordinal not in range(256)");
            return new Regex(pattern, options);
        }

        private static object RegexValue(Group group, bool binary)
        {
            if (!binary)
                return group.Value;
            ReadOnlySpan<char> value = group.ValueSpan;
            byte[] bytes = new byte[value.Length];
            System.Text.Encoding.Latin1.GetBytes(value, bytes);
            return bytes;
        }

        private static string ReadRegexPath(string path, string encoding)
        {
            string resolved = PyDataSource.FindFile(path) ?? throw new FileNotFoundError($"{path} not found.");
            using Stream stream = PyDataSource.OpenRead(resolved);
            TextIOCodec codec = TextIOCodec.Resolve(encoding, TextIOCodec.Utf8, CodecLookupContext.Open);
            return ReadRegexStream(stream, codec).Replace("\r\n", "\n", StringComparison.Ordinal).Replace('\r', '\n');
        }

        private static string ReadRegexStream(Stream stream, TextIOCodec codec)
        {
            if (stream is MemoryStream memory && memory.TryGetBuffer(out ArraySegment<byte> contents))
            {
                int start = (int)Math.Min(memory.Position, contents.Count);
                string text = codec.Decode(contents.AsSpan(start));
                if (memory.Position < contents.Count)
                    memory.Position = contents.Count;
                return text;
            }
            using MemoryStream bytes = new();
            stream.CopyTo(bytes);
            return codec.Decode(bytes.GetBuffer().AsSpan(0, checked((int)bytes.Length)));
        }
    }
}
