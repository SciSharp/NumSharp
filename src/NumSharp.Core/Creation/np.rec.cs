using System;
using System.Collections.Generic;
using System.Globalization;
using NumSharp.Backends.Strings;
using NumSharp.IO;

namespace NumSharp
{
    public static partial class np
    {
        /// <summary>NumPy's record-array creation routines.</summary>
        [ModuleName("np.rec")]
        public static partial class rec
        {
            /// <summary>Returns each duplicated value once, in first-occurrence order.</summary>
            public static T[] find_duplicate<T>(IReadOnlyList<T> list)
            {
                ArgumentNullException.ThrowIfNull(list);
                if (list.Count == 0)
                    return [];

                IEqualityComparer<T> comparer = typeof(T) == typeof(object)
                    ? (IEqualityComparer<T>)(object)NDPyObject.DictionaryKeyComparer.Instance : null;
                HashSet<T> seen = new(comparer);
                HashSet<T> repeated = null;
                for (int i = 0; i < list.Count; i++)
                {
                    T value = list[i];
                    if (!seen.Add(value))
                    {
                        repeated ??= new HashSet<T>(comparer);
                        repeated.Add(value);
                    }
                }
                if (repeated is null)
                    return [];

                T[] result = new T[repeated.Count];
                int next = 0;
                for (int i = 0; next < result.Length; i++)
                {
                    T value = list[i];
                    if (repeated.Remove(value))
                        result[next++] = value;
                }
                return result;
            }

            /// <summary>Converts field formats, names and titles into a record dtype.</summary>
            public sealed class format_parser
            {
                public format_parser(object formats, object names, IReadOnlyList<string> titles,
                    bool aligned = false, string byteorder = null)
                {
                    if (formats is null)
                        throw new ValueError("Need formats argument");
                    dtype = RecordDtype(null, formats, names, titles, aligned, byteorder);
                }

                /// <summary>The parsed descriptor.</summary>
                public DType dtype { get; }
            }

            /// <summary>Create a structured record array by copying the supplied columns into its fields.</summary>
            public static NDRecArray fromarrays(IReadOnlyList<object> arrayList, DType dtype = null, Shape? shape = null,
                object formats = null, object names = null, IReadOnlyList<string> titles = null,
                bool aligned = false, string byteorder = null)
            {
                ArgumentNullException.ThrowIfNull(arrayList);
                if (arrayList.Count == 0)
                    throw new IndexError("list index out of range");

                NDArray[] columns = new NDArray[arrayList.Count];
                bool[] owned = null;
                try
                {
                    for (int i = 0; i < columns.Length; i++)
                    {
                        object value = arrayList[i];
                        if (value is NDArray array)
                        {
                            columns[i] = array;
                            continue;
                        }
                        owned ??= new bool[columns.Length];
                        owned[i] = true;
                        columns[i] = NDArray.asanyarray(value, null, 'K');
                    }

                    Shape dimensions = shape ?? columns[0].Shape;
                    DType descriptor = dtype ?? RecordDtype(columns, formats, names, titles, aligned, byteorder);
                    StructuredDTypeLayout layout = descriptor.RecordLayout;
                    if (layout is null || layout.Ordered.Length != columns.Length)
                        throw new ValueError("mismatch between the number of fields and the number of arrays");
                    for (int i = 0; i < columns.Length; i++)
                        if (!columns[i].Shape.dimensions.AsSpan().SequenceEqual(dimensions.dimensions))
                            throw new ValueError(string.Create(CultureInfo.InvariantCulture,
                                $"array-shape mismatch in array {i} (\"{layout.Ordered[i].Name}\")"));

                    NDRecArray records = new(descriptor, dimensions.Clean());
                    try
                    {
                        for (int i = 0; i < columns.Length; i++)
                            records.CopyColumn(columns[i], layout.Ordered[i]);
                        return records;
                    }
                    catch
                    {
                        records.Dispose();
                        throw;
                    }
                }
                finally
                {
                    if (owned is not null)
                        for (int i = 0; i < columns.Length; i++)
                            if (owned[i])
                                columns[i]?.Dispose();
                }
            }

            private static DType RecordDtype(NDArray[] columns, object formats, object names, IReadOnlyList<string> titles,
                bool aligned, string byteorder)
            {
                DTypeField[] members = formats switch
                {
                    null => ColumnFormats(columns),
                    string spec => ParsedFormats(np.dtype(spec, align: aligned)),
                    DType descriptor => ParsedFormats(descriptor),
                    IReadOnlyList<DType> types => ListFormats(types),
                    IReadOnlyList<string> strings => ListFormats(strings),
                    _ => throw new TypeError("formats must be a dtype string or a list of dtypes"),
                };
                if (formats is not (string or DType) && aligned)
                {
                    DType alignedDtype = np.dtype(members, align: true);
                    members = ParsedFormats(alignedDtype);
                }

                IReadOnlyList<string> supplied = names switch
                {
                    null => Array.Empty<string>(),
                    string text => text.Length == 0 ? Array.Empty<string>() : text.Split(','),
                    IReadOnlyList<string> list => list,
                    _ when NDPyObject.PyEq(names, 0) => Array.Empty<string>(),
                    _ => throw new NameError($"illegal input names {NDPyObject.Repr(names)}"),
                };
                string[] declared = new string[members.Length];
                for (int i = 0; i < members.Length; i++)
                {
                    string name = i < supplied.Count ? supplied[i].Trim() : DefaultName(i);
                    declared[i] = name;
                    string title = titles is not null && i < titles.Count ? titles[i]?.Trim() : null;
                    members[i] = new DTypeField(name, members[i].DType, members[i].Offset, title);
                }
                string[] repeated = find_duplicate(declared);
                if (repeated.Length != 0)
                {
                    List<object> duplicateNames = new(repeated);
                    throw new ValueError($"Duplicate field names: {PyLiteral.Repr(duplicateNames)}");
                }
                DType result = np.dtype(members);
                if (byteorder is null)
                    return result;
                if (byteorder.Length == 0)
                    throw new IndexError("string index out of range");
                string order = byteorder[0] switch
                {
                    'b' or 'B' or '>' => ">",
                    'l' or 'L' or '<' => "<",
                    'n' or 'N' or '=' => "=",
                    's' or 'S' => "s",
                    'i' or 'I' or '|' => "|",
                    _ => throw new KeyError(PyLiteral.Repr(byteorder[..1])),
                };
                return result.newbyteorder(order);
            }

            private static DTypeField[] ColumnFormats(NDArray[] columns)
            {
                DTypeField[] members = new DTypeField[columns.Length];
                for (int i = 0; i < members.Length; i++)
                    members[i] = new DTypeField(DefaultName(i), columns[i].dtype);
                return members;
            }

            private static DTypeField[] ParsedFormats(DType parsed)
            {
                if (parsed.RecordLayout is not { } layout)
                    return [new DTypeField("f0", parsed)];
                DTypeField[] members = new DTypeField[layout.Ordered.Length];
                for (int i = 0; i < members.Length; i++)
                    members[i] = new DTypeField(DefaultName(i), layout.Ordered[i].DType, layout.Ordered[i].Offset);
                return members;
            }

            private static DTypeField[] ListFormats(IReadOnlyList<DType> formats)
            {
                DTypeField[] members = new DTypeField[formats.Count];
                for (int i = 0; i < members.Length; i++)
                    members[i] = new DTypeField(DefaultName(i), formats[i]);
                return members;
            }

            private static DTypeField[] ListFormats(IReadOnlyList<string> formats)
            {
                DTypeField[] members = new DTypeField[formats.Count];
                for (int i = 0; i < members.Length; i++)
                    members[i] = new DTypeField(DefaultName(i), np.dtype(formats[i]));
                return members;
            }

            private static string DefaultName(int index) => "f" + index.ToString(CultureInfo.InvariantCulture);

        }
    }
}
