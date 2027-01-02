using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using System.Globalization;
using NumSharp.IO;

namespace NumSharp
{
    internal sealed class StructuredDTypeLayout
    {
        internal readonly struct Field
        {
            internal readonly string Name;
            internal readonly DType DType;
            internal readonly int Offset;
            internal readonly string Title;

            internal Field(string name, DType dtype, int offset, string title)
            {
                Name = name;
                DType = dtype;
                Offset = offset;
                Title = title;
            }
        }

        private readonly Field[] _ordered;
        private readonly string[] _names;
        private readonly IReadOnlyDictionary<string, (DType dtype, int offset)> _fields;
        internal ReadOnlySpan<Field> Ordered => _ordered;
        internal IReadOnlyDictionary<string, (DType dtype, int offset)> Fields => _fields;
        internal string[] CopyNames() => (string[])_names.Clone();
        internal int ItemSize { get; }
        internal int Alignment { get; }
        internal int Flags { get; }
        internal bool Aligned { get; }
        internal bool IsNative { get; }

        // PyArray_DescrAlignConverter makes the item size a multiple of the largest field alignment.
        internal StructuredDTypeLayout(IReadOnlyList<DTypeField> fields, bool align, int? itemSize)
        {
            ArgumentNullException.ThrowIfNull(fields);
            _ordered = new Field[fields.Count];
            _names = new string[fields.Count];
            Dictionary<string, (DType, int)> lookup = new(fields.Count, StringComparer.Ordinal);
            Aligned = align;
            IsNative = true;
            Alignment = 1;
            Flags = 16;
            long end = 0;
            long required = 0;
            for (int i = 0; i < fields.Count; i++)
            {
                DTypeField definition = fields[i];
                string name = definition.Name ?? throw new TypeError("Field name must be a str");
                DType dtype = definition.DType ?? throw new TypeError("Field data type is missing");
                if (dtype.hasobject)
                    throw new NotSupportedException("Structured dtypes with reference-owning fields are not supported.");
                int alignment = dtype.alignment;
                long offset = definition.Offset ?? (align ? RoundUp(end, alignment) : end);
                if (offset < 0)
                    throw new ValueError(string.Create(CultureInfo.InvariantCulture, $"offset {offset} cannot be negative"));
                if (align && offset % alignment != 0)
                    throw new ValueError(string.Create(CultureInfo.InvariantCulture, $"offset {offset} for NumPy dtype with fields is not divisible by the field alignment {alignment} with align=True"));

                end = offset + dtype.itemsize;
                if (end > int.MaxValue)
                    throw new ValueError("integer overflow computing itemsize");
                required = Math.Max(required, end);
                int start = (int)offset;
                if (!lookup.TryAdd(name, (dtype, start)) || (definition.Title is string title && !lookup.TryAdd(title, (dtype, start))))
                    throw new ValueError("name already used as a name or title");
                _ordered[i] = new Field(name, dtype, start, definition.Title);
                _names[i] = name;
                if (align)
                    Alignment = Math.Max(Alignment, alignment);
                if (!dtype.isnative)
                    IsNative = false;
                Flags |= dtype.flags & 8; // Inherit NPY_NEEDS_INIT from each field.
            }

            required = RoundUp(required, Alignment);
            if (itemSize is int actual)
            {
                if (actual < required)
                    throw new ValueError(string.Create(CultureInfo.InvariantCulture, $"NumPy dtype descriptor requires {required} bytes, cannot override to smaller itemsize of {actual}"));
                if (actual % Alignment != 0)
                    throw new ValueError(string.Create(CultureInfo.InvariantCulture, $"NumPy dtype descriptor requires alignment of {Alignment} bytes, which is not divisible into the specified itemsize {actual}"));
                required = actual;
            }
            if (required > int.MaxValue)
                throw new ValueError("integer overflow computing itemsize");
            ItemSize = (int)required;
            _fields = new ReadOnlyDictionary<string, (DType, int)>(lookup);
            if (align)
                Flags |= 128;
            if (Ordered.Length > 1)
            {
                int lastEnd = 0;
                foreach (Field field in Ordered)
                {
                    if (field.Offset < lastEnd)
                    {
                        Flags |= 256;
                        break;
                    }
                    lastEnd = field.Offset + field.DType.itemsize;
                }
            }
        }

        private static long RoundUp(long size, int alignment) => ((size + alignment - 1) / alignment) * alignment;

        internal StructuredDTypeLayout NewByteOrder(char order)
        {
            DTypeField[] fields = new DTypeField[_ordered.Length];
            string encoded = order.ToString();
            for (int i = 0; i < fields.Length; i++)
            {
                Field field = _ordered[i];
                fields[i] = new DTypeField(field.Name, field.DType.newbyteorder(encoded), field.Offset, field.Title);
            }
            return new StructuredDTypeLayout(fields, Aligned, ItemSize);
        }

        internal StructuredDTypeLayout Select(IReadOnlyList<string> selection)
        {
            DTypeField[] selected = new DTypeField[selection.Count];
            HashSet<string> names = new(selection.Count, StringComparer.Ordinal);
            for (int i = 0; i < selected.Length; i++)
            {
                string name = selection[i];
                int source = Array.IndexOf(_names, name);
                if (source < 0)
                {
                    if (name is not null && _fields.ContainsKey(name))
                        throw new KeyError("'cannot use field titles in multi-field index'");
                    throw new KeyError(PyLiteral.Repr(name));
                }
                if (!names.Add(name))
                    throw new ValueError($"duplicate field of name {PyLiteral.Repr(name)}");
                Field field = _ordered[source];
                selected[i] = new DTypeField(field.Name, field.DType, field.Offset, field.Title);
            }
            return new StructuredDTypeLayout(selected, Aligned, ItemSize);
        }

        internal IReadOnlyList<(string name, string typestr)> DescribeFlat()
        {
            List<(string, string)> fields = new(_ordered.Length);
            int end = 0;
            foreach (Field field in _ordered)
            {
                int padding = GetPadding(field.Offset, end);
                if (padding != 0)
                    fields.Add((string.Empty, VoidTypeString(padding)));
                fields.Add((field.Name, field.DType.str));
                end = field.Offset + field.DType.itemsize;
            }
            if (end != ItemSize)
                fields.Add((string.Empty, VoidTypeString(ItemSize - end)));
            return fields.AsReadOnly();
        }

        internal List<object> ArrayProtocolDescr()
        {
            List<object> fields = new(_ordered.Length);
            int end = 0;
            foreach (Field field in _ordered)
            {
                int padding = GetPadding(field.Offset, end);
                if (padding != 0)
                    fields.Add(new PyTuple([string.Empty, VoidTypeString(padding)]));
                object name = field.Title is null ? field.Name : new PyTuple([field.Title, field.Name]);
                fields.Add(FieldTuple(name, field.DType, arrayProtocol: true));
                end = field.Offset + field.DType.itemsize;
            }
            if (end != ItemSize)
                fields.Add(new PyTuple([string.Empty, VoidTypeString(ItemSize - end)]));
            return fields;
        }

        internal string Format(bool repr, bool compact = false)
        {
            object specification = Construction(alignedDictionary: !repr);
            return PyLiteral.Repr(specification, compact && specification is Dictionary<string, object>) +
                (Aligned && repr ? ", align=True" : string.Empty);
        }

        private object Construction(bool alignedDictionary = false)
        {
            bool asDictionary = Aligned && alignedDictionary;
            int end = 0;
            foreach (Field field in _ordered)
            {
                if (field.Offset != RoundUp(end, Aligned ? field.DType.alignment : 1))
                    asDictionary = true;
                end = field.Offset + field.DType.itemsize;
            }
            asDictionary |= ItemSize != RoundUp(end, Alignment);
            List<object> entries = new(_ordered.Length);
            List<object> formats = asDictionary ? new(_ordered.Length) : null;
            List<object> offsets = asDictionary ? new(_ordered.Length) : null;
            List<object> titles = asDictionary ? new(_ordered.Length) : null;
            bool hasTitles = false;
            foreach (Field field in _ordered)
            {
                if (asDictionary)
                {
                    entries.Add(field.Name);
                    formats.Add(FieldFormat(field.DType, arrayProtocol: false));
                    offsets.Add((long)field.Offset);
                    titles.Add(field.Title);
                    hasTitles |= field.Title is not null;
                }
                else
                {
                    object name = field.Title is null ? field.Name : new PyTuple([field.Title, field.Name]);
                    entries.Add(FieldTuple(name, field.DType, arrayProtocol: false));
                }
            }
            if (!asDictionary)
                return entries;
            Dictionary<string, object> dictionary = new()
            {
                ["names"] = entries,
                ["formats"] = formats,
                ["offsets"] = offsets,
            };
            if (hasTitles)
                dictionary.Add("titles", titles);
            dictionary.Add("itemsize", (long)ItemSize);
            if (Aligned && alignedDictionary)
                dictionary.Add("aligned", true);
            return dictionary;
        }

        private static PyTuple FieldTuple(object name, DType dtype, bool arrayProtocol)
            => dtype.SubarrayLayout is { } subarray
                ? new PyTuple([name, FieldFormat(subarray.BaseType, arrayProtocol), subarray.ShapeTuple()])
                : new PyTuple([name, FieldFormat(dtype, arrayProtocol)]);

        internal static object FieldFormat(DType dtype, bool arrayProtocol)
        {
            if (dtype.SubarrayLayout is { } subarray)
                return subarray.Construction(arrayProtocol);
            if (dtype.RecordLayout is { } nested)
                return arrayProtocol ? nested.ArrayProtocolDescr() : nested.Construction();
            return arrayProtocol ? dtype.str : FieldTypeString(dtype);
        }

        private static int GetPadding(int offset, int end)
            => offset >= end ? offset - end : throw new ValueError("dtype.descr is not defined for types with overlapping or out-of-order fields");

        private static string VoidTypeString(int size) => "|V" + size.ToString(CultureInfo.InvariantCulture);

        private static string FieldTypeString(DType dtype)
        {
            if (dtype.kind == 'b')
                return "?";
            string typestr = dtype.str;
            if (dtype.itemsize == 0)
                typestr = typestr[..^1];
            return typestr[0] == '|' ? typestr[1..] : typestr;
        }

        internal static bool AreEqual(StructuredDTypeLayout left, StructuredDTypeLayout right)
        {
            if (ReferenceEquals(left, right))
                return true;
            if (left is null || right is null || left._ordered.Length != right._ordered.Length)
                return false;
            for (int i = 0; i < left._ordered.Length; i++)
            {
                Field a = left._ordered[i], b = right._ordered[i];
                if (a.Name != b.Name || a.Title != b.Title || a.Offset != b.Offset || a.DType != b.DType)
                    return false;
            }
            return true;
        }

        internal int Hash()
        {
            HashCode hash = new();
            foreach (Field field in _ordered)
            {
                hash.Add(field.Name);
                hash.Add(field.Title);
                hash.Add(field.Offset);
                hash.Add(field.DType);
            }
            return hash.ToHashCode();
        }
    }
}
