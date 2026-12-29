using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text;

namespace NumSharp.IO
{
    internal static partial class GenFromTxtReader
    {
        private const string DeletedNameCharacters = " !#$%&'()*+,-./:;<=>?@[\\]^{|}~";

        private static string[] PrepareColumnNames(string[] header, object names, DType dtype, object exclude,
            string delete, string replaceSpace, object nameCase, string defaultFormat)
        {
            if (header is null && names is null)
                return dtype?.names;
            if (names is false)
                throw new TypeError("'bool' object is not iterable");

            IReadOnlyList<string> source = header ?? names switch
            {
                true => Array.Empty<string>(),
                string text => text.Split(','),
                IReadOnlyList<string> list => list,
                IEnumerable<string> sequence => new List<string>(sequence),
                _ => throw new TypeError("names must be True, a comma-separated string or a sequence of strings")
            };
            HashSet<string> excluded = new(StringComparer.Ordinal) { "return", "file", "print" };
            if (exclude is string exclusions)
                foreach (string name in exclusions.Split(','))
                    excluded.Add(name.Trim());
            else if (exclude is IEnumerable<string> sequence)
                excluded.UnionWith(sequence);

            Dictionary<string, int> counts = new(source.Count, StringComparer.Ordinal);
            HashSet<string> reserved = null;
            string[] result = new string[source.Count];
            string blacklist = delete ?? DeletedNameCharacters;
            int generated = 0;
            for (int i = 0; i < result.Length; i++)
            {
                string input = source[i]?.Trim() ?? "";
                if (replaceSpace != "")
                    input = input.Replace(" ", replaceSpace ?? "_", StringComparison.Ordinal);
                input = nameCase switch
                {
                    false => input.ToUpperInvariant(),
                    string option when option.StartsWith('u') => input.ToUpperInvariant(),
                    string option when option.StartsWith('l') => input.ToLowerInvariant(),
                    null or true => input,
                    _ => throw new ValueError(string.Create(CultureInfo.InvariantCulture,
                        $"unrecognized case_sensitive value {nameCase}.")),
                };
                StringBuilder accepted = new(input.Length);
                foreach (char character in input)
                    if (character != '"' && !blacklist.Contains(character))
                        accepted.Append(character);
                string basis;
                if (accepted.Length == 0)
                {
                    reserved ??= new HashSet<string>(source, StringComparer.Ordinal);
                    do
                    {
                        basis = GenColumnName(defaultFormat, generated++);
                    } while (reserved.Contains(basis));
                }
                else
                {
                    basis = accepted.ToString();
                    if (excluded.Contains(basis))
                        basis += "_";
                }
                counts.TryGetValue(basis, out int duplicates);
                result[i] = duplicates == 0 ? basis : basis + "_" + duplicates.ToString(CultureInfo.InvariantCulture);
                counts[basis] = duplicates + 1;
            }
            return result;
        }

        private static string GenColumnName(string defaultFormat, int index)
        {
            string format = defaultFormat ?? "f%i";
            int marker = format.IndexOf('%');
            if (marker >= 0)
            {
                int end = marker + 1;
                while (end < format.Length && char.IsAsciiDigit(format[end]))
                    end++;
                if (end < format.Length && (format[end] is 'd' or 'i'))
                {
                    ReadOnlySpan<char> padding = format.AsSpan(marker + 1, end - marker - 1);
                    string number = index.ToString(CultureInfo.InvariantCulture);
                    if (int.TryParse(padding, NumberStyles.None, CultureInfo.InvariantCulture, out int width))
                        number = number.PadLeft(width, padding[0] == '0' ? '0' : ' ');
                    return format[..marker] + number + format[(end + 1)..];
                }
            }
            throw new TypeError("defaultfmt must contain an integer format specifier");
        }

        private static bool HasDefaultColumnNames(string[] names)
        {
            for (int i = 0; i < names.Length; i++)
                if (names[i] != GenColumnName("f%i", i))
                    return false;
            return true;
        }

        private static string[] RequestedColumnNames(string[] names, int[] selection, int count, bool hasNames)
        {
            if (!hasNames || names is null)
                return null;
            if (selection is null || names.Length <= count)
                return names;
            string[] selected = new string[count];
            for (int i = 0; i < selected.Length; i++)
                if ((uint)selection[i] < (uint)names.Length)
                    selected[i] = names[selection[i]];
            return selected;
        }

        private static DType PrepareRecordDescriptor(DType dtype, string[] names, int[] selection, int count, bool rename, string defaultFormat)
        {
            if (dtype?.RecordLayout is not { } layout)
                return null;
            bool projection = selection is not null && count < layout.Ordered.Length;
            if (!projection && !rename)
                return dtype;
            int length = projection ? count : layout.Ordered.Length;
            DTypeField[] fields = new DTypeField[length];
            int generated = 0;
            for (int i = 0; i < length; i++)
            {
                int source = projection ? selection[i] : i;
                if ((uint)source >= (uint)layout.Ordered.Length)
                    throw new IndexError("list index out of range");
                ref readonly StructuredDTypeLayout.Field field = ref layout.Ordered[source];
                string name = field.Name;
                if (rename && names is not null)
                {
                    if (source < names.Length)
                        name = names[source];
                    else
                    {
                        do
                        {
                            name = GenColumnName(defaultFormat, generated++);
                        } while (Array.IndexOf(names, name) >= 0);
                    }
                }
                fields[i] = new DTypeField(name, field.DType, projection ? null : field.Offset, field.Title);
            }
            return np.dtype(fields, align: !projection && layout.Aligned, itemsize: projection ? null : layout.ItemSize);
        }

        private static DType RepeatNamedDType(DType dtype, string[] names)
        {
            DType member = np.dtype((NDScalarType)dtype);
            DTypeField[] fields = new DTypeField[names.Length];
            for (int i = 0; i < fields.Length; i++)
                fields[i] = new DTypeField(names[i], member);
            return np.dtype(fields);
        }
    }
}
