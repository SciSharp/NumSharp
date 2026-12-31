using System;
using System.Globalization;
using System.Numerics;
using NumSharp.Utilities;

namespace NumSharp
{
    public static partial class np
    {
        public static partial class lib
        {
            /// <summary>Parses and compares NumPy release, prerelease and development version strings.</summary>
            public class NumpyVersion
            {
                /// <summary>The original version string, including any suffix.</summary>
                public string vstring { get; set; }

                /// <summary>The three decimal version components as originally spelled.</summary>
                public string version { get; set; }

                /// <summary>The major version number.</summary>
                public BigInteger major { get; set; }

                /// <summary>The minor version number.</summary>
                public BigInteger minor { get; set; }

                /// <summary>The bugfix version number.</summary>
                public BigInteger bugfix { get; set; }

                /// <summary>The first alpha, beta or release-candidate digit, or the final or unrecognized marker.</summary>
                public string pre_release { get; set; }

                /// <summary>True when the string has NumPy's development marker.</summary>
                public bool is_devversion { get; set; }

                /// <summary>Parses a NumPy version string.</summary>
                public NumpyVersion(string vstring)
                {
                    if (vstring is null)
                        throw new TypeError("expected string or bytes-like object, got 'NoneType'");

                    this.vstring = vstring;
                    int position = 0;
                    ReadDigits(vstring, ref position);
                    int majorEnd = position;
                    ReadSeparator(vstring, ref position);
                    ReadDigits(vstring, ref position);
                    int minorEnd = position;
                    ReadSeparator(vstring, ref position);
                    ReadDigits(vstring, ref position);
                    major = ParseNumber(vstring, 0, majorEnd);
                    minor = ParseNumber(vstring, majorEnd + 1, minorEnd);
                    bugfix = ParseNumber(vstring, minorEnd + 1, position);
                    version = vstring[..position];
                    pre_release = ReadPrerelease(vstring, position);
                    is_devversion = IsDevelopment(vstring);
                }

                /// <summary>Returns true when this version precedes the other version.</summary>
                public bool __lt__(object other) => Compare(other) < 0;

                /// <summary>Returns true when this version precedes or equals the other version.</summary>
                public bool __le__(object other) => Compare(other) <= 0;

                /// <summary>Returns true when the versions compare equal.</summary>
                public bool __eq__(object other) => Compare(other) == 0;

                /// <summary>Returns true when the versions compare unequal.</summary>
                public bool __ne__(object other) => Compare(other) != 0;

                /// <summary>Returns true when this version follows the other version.</summary>
                public bool __gt__(object other) => Compare(other) > 0;

                /// <summary>Returns true when this version follows or equals the other version.</summary>
                public bool __ge__(object other) => Compare(other) >= 0;

                /// <summary>Returns the NumPy representation of the original version string.</summary>
                public string __repr__() => $"NumpyVersion({vstring ?? "None"})";

                /// <inheritdoc/>
                public override string ToString() => __repr__();

                private int Compare(object other)
                {
                    NumpyVersion right = other switch
                    {
                        NumpyVersion value => value,
                        string text => new NumpyVersion(text),
                        _ => throw new ValueError("Invalid object to compare with NumpyVersion."),
                    };
                    int order = major.CompareTo(right.major);
                    if (order == 0)
                        order = minor.CompareTo(right.minor);
                    if (order == 0)
                        order = bugfix.CompareTo(right.bugfix);
                    if (order == 0)
                        order = ComparePrerelease(pre_release, right.pre_release);
                    return order == 0 ? right.is_devversion.CompareTo(is_devversion) : order;
                }

                private static int ComparePrerelease(string left, string right)
                {
                    if (left == right)
                        return 0;
                    if (left == "final")
                        return 1;
                    if (right == "final")
                        return -1;
                    if (left is null)
                        throw new TypeError("'>' not supported between instances of 'NoneType' and 'str'");
                    if (right is null)
                        throw new TypeError("'>' not supported between instances of 'str' and 'NoneType'");
                    int first = 0, second = 0;
                    while (first < left.Length && second < right.Length)
                    {
                        int order = ReadCodePoint(left, ref first).CompareTo(ReadCodePoint(right, ref second));
                        if (order != 0)
                            return order;
                    }
                    return (left.Length - first).CompareTo(right.Length - second);
                }

                private static void ReadDigits(string value, ref int position)
                {
                    int start = position;
                    while (TryReadDigit(value, ref position)) { }
                    if (position == start)
                        throw new ValueError("Not a valid numpy version string");
                }

                private static BigInteger ParseNumber(string value, int start, int end)
                {
                    ReadOnlySpan<char> digits = value.AsSpan(start, end - start);
                    // Long runs of leading zeros can fit in Int32 but still trigger Python's digit limit.
                    return digits.Length <= 10 && int.TryParse(digits, NumberStyles.None, CultureInfo.InvariantCulture, out int number)
                        ? number : PythonInt.Parse(value[start..end], 10);
                }

                private static void ReadSeparator(string value, ref int position)
                {
                    if (position == value.Length || value[position] != '.')
                        throw new ValueError("Not a valid numpy version string");
                    position++;
                }

                private static string ReadPrerelease(string value, int suffixStart)
                {
                    if (suffixStart == value.Length)
                        return "final";
                    int position = suffixStart;
                    if (value[position] is 'a' or 'b')
                        position++;
                    else if (value.AsSpan(position).StartsWith("rc", StringComparison.Ordinal))
                        position += 2;
                    else
                        return string.Empty;
                    return TryReadDigit(value, ref position) ? value[suffixStart..position] : string.Empty;
                }

                private static bool IsDevelopment(string value)
                {
                    // NumPy searches for the regex .dev, where the first character can be anything except a newline.
                    for (int position = value.IndexOf("dev", StringComparison.Ordinal); position >= 0;
                         position = value.IndexOf("dev", position + 3, StringComparison.Ordinal))
                        if (position > 0 && value[position - 1] != '\n')
                            return true;
                    return false;
                }

                private static bool TryReadDigit(string value, ref int position)
                {
                    if (position == value.Length)
                        return false;
                    int end = position;
                    int character = ReadCodePoint(value, ref end);
                    if (PyUnicode.DecimalValue(character) < 0)
                        return false;
                    position = end;
                    return true;
                }

                private static int ReadCodePoint(string value, ref int position)
                {
                    char first = value[position++];
                    return char.IsHighSurrogate(first) && position < value.Length && char.IsLowSurrogate(value[position])
                        ? char.ConvertToUtf32(first, value[position++])
                        : first;
                }
            }
        }
    }
}
