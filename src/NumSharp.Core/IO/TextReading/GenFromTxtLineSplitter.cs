using System;
using System.Collections.Generic;

namespace NumSharp.IO
{
    // NumPy's _iotools.LineSplitter yields slices of one line. Retain ranges instead of strings.
    internal sealed class GenFromTxtLineSplitter
    {
        private readonly string _separator;
        private readonly string _comments;
        private readonly bool _strip;
        private readonly int _width;
        private readonly int[] _widths;

        internal GenFromTxtLineSplitter(object delimiter, string comments, bool strip)
        {
            _comments = comments;
            _strip = strip;
            switch (delimiter)
            {
                case null:
                case "":
                    break;
                case char character:
                    _separator = character.ToString();
                    break;
                case string text:
                    _separator = text;
                    break;
                case int width:
                    _width = width;
                    break;
                case int[] widths:
                    _widths = (int[])widths.Clone();
                    break;
                case IEnumerable<int> widths:
                    _widths = new List<int>(widths).ToArray();
                    break;
                default:
                    throw new TypeError("delimiter must be a string, an integer or a sequence of integers.");
            }
        }

        internal ReadOnlySpan<char> Split(ReadOnlySpan<char> line, List<Range> fields)
        {
            fields.Clear();
            if (_comments is not null)
            {
                if (_comments.Length == 0)
                    throw new ValueError("empty separator");
                int comment = line.IndexOf(_comments.AsSpan(), StringComparison.Ordinal);
                if (comment >= 0)
                    line = line[..comment];
            }

            if (_width != 0 || _widths is not null)
            {
                line = line.Trim("\r\n".AsSpan());
                if (!line.IsEmpty)
                    SplitWidths(line, fields);
            }
            else
            {
                line = line.Trim(" \r\n".AsSpan());
                if (!line.IsEmpty)
                {
                    if (_separator is null)
                        SplitWhitespace(line, fields);
                    else
                        SplitDelimited(line, fields);
                }
            }
            return line;
        }

        internal ReadOnlySpan<char> SplitHeader(ReadOnlySpan<char> line, List<Range> fields)
        {
            if (!string.IsNullOrEmpty(_comments))
            {
                int marker = line.IndexOf(_comments.AsSpan(), StringComparison.Ordinal);
                if (marker >= 0)
                {
                    line = line[(marker + _comments.Length)..];
                    if (line.IndexOf(_comments.AsSpan(), StringComparison.Ordinal) >= 0)
                        line = line.ToString().Replace(_comments, "", StringComparison.Ordinal).AsSpan();
                }
            }
            return Split(line, fields);
        }

        private void SplitDelimited(ReadOnlySpan<char> line, List<Range> fields)
        {
            int start = 0;
            while (true)
            {
                int relative = line[start..].IndexOf(_separator.AsSpan(), StringComparison.Ordinal);
                if (relative < 0)
                    break;
                Add(line, fields, start, start + relative);
                start += relative + _separator.Length;
            }
            Add(line, fields, start, line.Length);
        }

        private static void SplitWhitespace(ReadOnlySpan<char> line, List<Range> fields)
        {
            int end = 0;
            while (end < line.Length)
            {
                while (end < line.Length && IsWhitespace(line[end]))
                    end++;
                int start = end;
                while (end < line.Length && !IsWhitespace(line[end]))
                    end++;
                if (start < end)
                    fields.Add(new Range(start, end));
            }
        }

        private void SplitWidths(ReadOnlySpan<char> line, List<Range> fields)
        {
            if (_widths is null)
            {
                int start = 0;
                while (_width > 0 && start < line.Length)
                {
                    int end = Advance(line, start, _width);
                    Add(line, fields, start, end);
                    start = end;
                }
                return;
            }

            int codePoints = 0;
            for (int i = 0; i < line.Length; i = Advance(line, i, 1))
                codePoints++;
            long stop = 0;
            int previousPosition = 0, previousOffset = 0;
            foreach (int width in _widths)
            {
                stop += width;
                int position = (int)Math.Clamp(stop < 0 ? stop + codePoints : stop, 0, codePoints);
                int end = position >= previousPosition
                    ? Advance(line, previousOffset, position - previousPosition)
                    : Advance(line, 0, position);
                Add(line, fields, previousOffset, Math.Max(previousOffset, end));
                previousPosition = position;
                previousOffset = end;
            }
        }

        private static int Advance(ReadOnlySpan<char> line, int start, int codePoints)
        {
            while (codePoints-- > 0 && start < line.Length)
            {
                start += start + 1 < line.Length && char.IsSurrogatePair(line[start], line[start + 1]) ? 2 : 1;
            }
            return start;
        }

        private void Add(ReadOnlySpan<char> line, List<Range> fields, int start, int end)
        {
            if (_strip)
            {
                while (start < end && IsWhitespace(line[start])) start++;
                while (end > start && IsWhitespace(line[end - 1])) end--;
            }
            fields.Add(new Range(start, end));
        }

        internal static ReadOnlySpan<char> TrimWhitespace(ReadOnlySpan<char> text)
        {
            int start = 0, end = text.Length;
            while (start < end && IsWhitespace(text[start])) start++;
            while (end > start && IsWhitespace(text[end - 1])) end--;
            return text[start..end];
        }

        private static bool IsWhitespace(char value) => char.IsWhiteSpace(value) || (uint)(value - '\u001c') <= 3;
    }
}
