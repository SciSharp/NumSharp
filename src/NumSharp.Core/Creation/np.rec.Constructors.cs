using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using System.Runtime.CompilerServices;
using NumSharp.Backends;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Unmanaged;

namespace NumSharp
{
    public static partial class np
    {
        public static partial class rec
        {
            /// <summary>Creates a record array from rows, columns, a binary buffer or a file stream.</summary>
            [NDScoped]
            public static NDRecArray array(object obj, DType dtype = null, Shape? shape = null, long offset = 0,
                long[] strides = null, object formats = null, object names = null, IReadOnlyList<string> titles = null,
                bool aligned = false, string byteorder = null, bool copy = true)
            {
                if (obj is null or string or Stream && dtype is null && formats is null)
                    throw new ValueError("Must define formats (or dtype) if object is None, string, or an open file");
                DType descriptor = dtype ?? (formats is null ? null : RecordDtype(null, formats, names, titles, aligned, byteorder));
                if (obj is null)
                {
                    if (!shape.HasValue)
                        throw new ValueError("Must define a shape if obj is None");
                    using NDArray allocated = ndarray(shape.Value, AsRecordDType(descriptor), strides: strides);
                    return RecordArrayOver(allocated.Storage);
                }
                if (obj is byte[] or ReadOnlyMemory<byte>)
                    return fromstring(obj, descriptor, shape, offset);
                if (obj is Stream)
                    return fromfile(obj, descriptor, shape, offset);
                if (obj is NDArray source)
                {
                    ObjectDisposedException.ThrowIf(source.IsDisposed, source);
                    NDArray typed = descriptor is null || source.dtype == descriptor ? source : source.view(descriptor);
                    if (!copy && typed is NDRecArray records)
                        return records;
                    if (copy)
                        typed = typed.copy();
                    UnmanagedStorage storage = source is NDRecArray && copy ? typed.Storage : typed.Storage.Alias();
                    bool plainVoid = typed.dtype.Meta is VoidDTypeMeta && typed.dtype.RecordLayout is null &&
                        (source is not NDRecArray recordsSource || recordsSource.IsPlainVoidView);
                    return RecordArrayOver(storage, plainVoid);
                }
                if (TryRecordSequence(obj, out int count))
                {
                    if (count == 0)
                        throw new IndexError("list index out of range");
                    if (TryRecordSequence(RecordSequenceItem(obj, 0), out _))
                        return fromrecords(obj, descriptor, shape, names: names, titles: titles, aligned: aligned, byteorder: byteorder);
                    if (obj is IReadOnlyList<object> columns)
                        return fromarrays(columns, descriptor, shape, names: names, titles: titles, aligned: aligned, byteorder: byteorder);
                    object[] arrayList = new object[count];
                    for (int i = 0; i < count; i++)
                        arrayList[i] = RecordSequenceItem(obj, i);
                    return fromarrays(arrayList, descriptor, shape, names: names, titles: titles, aligned: aligned, byteorder: byteorder);
                }
                throw new ValueError("Unknown input type");
            }

            /// <summary>Constructs a record array from row data.</summary>
            [NDScoped]
            public static NDRecArray fromrecords(object recList, DType dtype = null, Shape? shape = null,
                object formats = null, object names = null, IReadOnlyList<string> titles = null,
                bool aligned = false, string byteorder = null)
            {
                if (dtype is null && formats is null)
                {
                    object[] columns = RecordColumns(recList);
                    return fromarrays(columns, shape: shape, names: names, titles: titles, aligned: aligned, byteorder: byteorder);
                }
                DType descriptor = AsRecordDType(dtype ?? RecordDtype(null, formats, names, titles, aligned, byteorder));
                if (recList is NDArray source)
                {
                    ObjectDisposedException.ThrowIf(source.IsDisposed, source);
                    if (descriptor.RecordLayout is null && descriptor.itemsize == 0)
                        descriptor = AsRecordDType(source.dtype);
                    if (source.dtype.RecordLayout is { Ordered.Length: not 1 } && descriptor.RecordLayout is null)
                        throw new TypeError("a bytes-like object is required, not 'tuple'");
                    ValidateRecordCast(source.dtype, descriptor);
                    NDArray cast = new(descriptor, NDIter.CopyAsShape(source.Shape, 'K'), fillZeros: true);
                    RecordFieldTransfer.CopyRecordFields(cast, descriptor, 0, source, source.dtype, 0,
                        matchNames: false, zeroMissing: false);
                    return RecordArrayOver((shape.HasValue ? cast.reshape(shape.Value) : cast).Storage.Alias());
                }

                // Tuples are scalar record values. A list instead expresses dimensions,
                // even when its scalar values broadcast to all the fields of a record.
                NDArray array = null;
                try
                {
                    List<long> dims = new();
                    DiscoverRecordDimensions(recList, dims, depth: 0);
                    array = new NDArray(descriptor, new Shape(dims.ToArray(), copy: false), fillZeros: true);
                    long index = 0;
                    WriteRecordRows(array, recList, ref index, 0);
                }
                catch (Exception error) when (error is TypeError or ValueError && TryRecordSequence(recList, out int count))
                {
                    array?.Dispose();
                    // NumPy's legacy retry treats the outer list as one dimension
                    // and converts each entry to a tuple before assigning it.
                    Shape fallback = shape ?? Shape.Vector(count);
                    if (fallback.NDim > 1)
                        throw new ValueError("Can only deal with 1-d array.");
                    NDRecArray records = new(descriptor, fallback);
                    for (long i = 0; i < records.size; i++)
                    {
                        if (i >= count)
                            throw new IndexError("list index out of range");
                        object row = RecordSequenceItem(recList, (int)i);
                        if (!TryRecordSequence(row, out int fields))
                            throw new TypeError($"'{NDBuffer.PythonTypeName(row)}' object is not iterable");
                        if (descriptor.RecordLayout is null)
                            throw new TypeError("a bytes-like object is required, not 'tuple'");
                        records.SetAtIndex(row is ITuple tuple ? tuple : new SequenceRecord(row, fields), i);
                    }
                    records.MarkExplicitZeroDimArray();
                    return records;
                }
                if (shape.HasValue && !array.Shape.dimensions.AsSpan().SequenceEqual(shape.Value.dimensions))
                    array = array.reshape(shape.Value);
                return RecordArrayOver(array.Storage.Alias());
            }

            private static void ValidateRecordCast(DType input, DType output)
            {
                if (input == output)
                    return;
                if (input.RecordLayout is { } source && output.RecordLayout is { } destination)
                {
                    if (source.Ordered.Length != destination.Ordered.Length)
                        throw new ValueError(FormattableString.Invariant(
                            $"could not assign tuple of length {source.Ordered.Length} to structure with {destination.Ordered.Length} fields."));
                    for (int i = 0; i < source.Ordered.Length; i++)
                        ValidateRecordCast(source.Ordered[i].DType, destination.Ordered[i].DType);
                    return;
                }
                if (input.SubarrayLayout is { } inputArray)
                {
                    ValidateRecordCast(inputArray.BaseType, output.SubarrayLayout?.BaseType ?? output);
                    return;
                }
                if (!RecordFieldTransfer.CanCastField(input, output, NPY_CASTING.NPY_UNSAFE_CASTING))
                    throw new TypeError($"Cannot cast array data from {input.ToString(true)} to {output.ToString(true)} according to the rule 'unsafe'");
            }

            private static object[] RecordColumns(object input)
            {
                if (input is Array { Rank: > 1 } rectangular)
                    input = NDArray.asanyarray(rectangular, null, 'K');
                if (input is NDArray source)
                {
                    if (source.ndim == 0)
                        throw new IndexError("tuple index out of range");
                    int fields = checked((int)source.Shape.dimensions[^1]);
                    object[] columns = new object[fields];
                    for (int i = 0; i < fields; i++)
                    {
                        NDArray view = source[Slice.Ellipsis, i];
                        columns[i] = DiscoverArrayColumn(view);
                    }
                    return columns;
                }

                List<long> dims = new();
                int rank = 64;
                DiscoverObjectGrid(input, dims, depth: 0, ref rank);
                if (rank < dims.Count)
                    dims.RemoveRange(rank, dims.Count - rank);
                if (dims.Count == 0)
                    throw new IndexError("tuple index out of range");
                int fieldCount = checked((int)dims[^1]);
                dims.RemoveAt(dims.Count - 1);
                Shape recordShape = new(dims.ToArray(), copy: false);
                object[] result = new object[fieldCount];
                for (int field = 0; field < fieldCount; field++)
                {
                    object[] column = new object[checked((int)recordShape.size)];
                    int cursor = 0;
                    CollectRecordColumn(input, recordShape.dimensions, 0, field, column, ref cursor);
                    if (cursor != column.Length)
                        throw new ValueError(FormattableString.Invariant($"array-shape mismatch in array {field} (\"f{field}\")"));
                    NDArray values = NDArray.asanyarray(recordShape.NDim == 0 ? column[0] : column, null, 'K');
                    if (recordShape.NDim <= 1)
                    {
                        result[field] = values;
                    }
                    else
                    {
                        long[] fieldShape = new long[recordShape.NDim + values.ndim - 1];
                        recordShape.dimensions.CopyTo(fieldShape, 0);
                        values.Shape.dimensions.AsSpan(1).CopyTo(fieldShape.AsSpan(recordShape.NDim));
                        result[field] = values.reshape(new Shape(fieldShape, copy: false));
                    }
                }
                return result;
            }

            private static NDArray DiscoverArrayColumn(NDArray column)
            {
                // The NumPy path round-trips through Python objects and rediscovers
                // their types. For homogeneous numeric columns this is one typed cast.
                if (column.size == 0 || column.typecode is NPTypeCode.Void or NPTypeCode.String ||
                    column.dtype.Meta is DatetimeDTypeMeta)
                    return NDArray.asanyarray(column.tolist(), null, 'K');
                DType discovered = column.typecode switch
                {
                    NPTypeCode.SByte or NPTypeCode.Byte or NPTypeCode.Int16 or NPTypeCode.UInt16 or
                        NPTypeCode.Int32 or NPTypeCode.UInt32 or NPTypeCode.Int64 => DType.Int64,
                    NPTypeCode.Half or NPTypeCode.Single or NPTypeCode.Double or NPTypeCode.Decimal => DType.Double,
                    NPTypeCode.Complex64 or NPTypeCode.Complex => DType.Complex,
                    NPTypeCode.UInt64 => InferUnsignedColumnType(column),
                    _ => column.dtype,
                };
                return column.dtype == discovered ? column : column.astype(discovered);
            }

            private static DType InferUnsignedColumnType(NDArray column)
            {
                using NDArray maximum = np.max(column);
                if (maximum.GetAtIndex<ulong>(0) <= long.MaxValue)
                    return DType.Int64;
                using NDArray minimum = np.min(column);
                return minimum.GetAtIndex<ulong>(0) > long.MaxValue ? DType.UInt64 : DType.Double;
            }

            private static void DiscoverRecordDimensions(object value, List<long> dims, int depth)
            {
                if (depth >= 64)
                    throw new ValueError("maximum supported dimension for an ndarray is currently 64");
                if (value is ITuple || !TryRecordSequence(value, out int count))
                    return;
                dims.Add(count);
                if (count != 0)
                    DiscoverRecordDimensions(RecordSequenceItem(value, 0), dims, depth + 1);
            }

            private static void DiscoverObjectGrid(object value, List<long> dims, int depth, ref int rank)
            {
                if (depth >= rank)
                    return;
                if (!TryRecordSequence(value, out int count) || depth < dims.Count && dims[depth] != count)
                {
                    rank = depth;
                    return;
                }
                if (depth == dims.Count)
                    dims.Add(count);
                for (int i = 0; i < count; i++)
                    DiscoverObjectGrid(RecordSequenceItem(value, i), dims, depth + 1, ref rank);
            }

            private static void CollectRecordColumn(object value, long[] dimensions, int axis, int field, object[] target, ref int cursor)
            {
                if (axis == dimensions.Length)
                {
                    if (TryRecordSequence(value, out int fields) && field < fields)
                        target[cursor++] = RecordSequenceItem(value, field);
                    return;
                }
                if (!TryRecordSequence(value, out int count) || count != dimensions[axis])
                    throw new ValueError("setting an array element with a sequence");
                for (int i = 0; i < count; i++)
                    CollectRecordColumn(RecordSequenceItem(value, i), dimensions, axis + 1, field, target, ref cursor);
            }

            private static void WriteRecordRows(NDArray array, object value, ref long index, int axis)
            {
                if (axis == array.ndim)
                {
                    if (value is ITuple && array.dtype.RecordLayout is null)
                        throw new TypeError("a bytes-like object is required, not 'tuple'");
                    array.SetAtIndex(value, index++);
                    return;
                }
                if (value is ITuple || !TryRecordSequence(value, out int count) ||
                    count != array.Shape.dimensions[axis])
                    throw new ValueError("setting an array element with a sequence");
                for (int i = 0; i < count; i++)
                    WriteRecordRows(array, RecordSequenceItem(value, i), ref index, axis + 1);
            }

            private static bool TryRecordSequence(object value, out int count)
            {
                count = value switch
                {
                    byte[] => -1,
                    ITuple tuple => tuple.Length,
                    IReadOnlyList<object> list => list.Count,
                    IList list when value is not Array { Rank: > 1 } => list.Count,
                    _ => -1
                };
                return count >= 0;
            }

            private static object RecordSequenceItem(object value, int index) => value switch
            {
                ITuple tuple => tuple[index],
                IReadOnlyList<object> list => list[index],
                _ => ((IList)value)[index]
            };

            private readonly struct SequenceRecord(object values, int count) : ITuple
            {
                public int Length => count;
                public object this[int index] => RecordSequenceItem(values, index);
            }

            private static NDRecArray RecordArrayOver(UnmanagedStorage storage, bool plainVoid = false)
            {
                NDRecArray array = new(storage) { IsPlainVoidView = plainVoid };
                array.MarkExplicitZeroDimArray();
                return array;
            }
        }
    }
}
