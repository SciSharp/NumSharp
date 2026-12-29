using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text;
using NumSharp.Backends;
using NumSharp.Backends.Iteration;
using NumSharp.IO;
using static NumSharp.Backends.RecordFieldTransfer;

namespace NumSharp
{
    public static partial class np
    {
        public static partial class lib
        {
            public static partial class recfunctions
            {
                [NDScopedCovered]
                private static NDArray StructuredToUnstructured(NDArray arr, DType dtype, bool copy, string casting, bool stridedView)
                {
                    ArgumentNullException.ThrowIfNull(arr);
                    if (arr.dtype.RecordLayout is null)
                        throw new ValueError("arr must be a structured array");
                    List<FieldRun> fields = FieldRuns(arr.dtype, out int elementCount);
                    if (fields.Count == 0)
                    {
                        if (dtype is null)
                            throw new ValueError("arr has no fields. Unable to guess dtype");
                        throw new NotImplementedException("arr with no fields is not supported");
                    }
                    DType resultType = dtype ?? PromoteFields(fields);
                    if (resultType.hasobject)
                        throw new TypeError("Cannot change data-type for array of references.");
                    if (resultType.itemsize == 0 && resultType.RecordLayout is null)
                        throw new ValueError("invalid itemsize in generic type tuple");
                    if (resultType.SubarrayLayout is not null)
                        return StructuredToUnstructuredSubarray(arr, resultType, fields, elementCount, casting, stridedView);
                    int? stride = CommonStride(fields, resultType);
                    int packedSize = checked(resultType.itemsize * elementCount);
                    bool packed = stride == resultType.itemsize && fields[0].Offset == 0 &&
                        arr.dtype.itemsize == packedSize;
                    if (elementCount != 0 && !copy && (stridedView || packed) && stride is int byteStride &&
                        CanViewFields(arr, resultType, byteStride))
                        return FieldMatrixView(arr, resultType, elementCount, fields[0].Offset, byteStride);

                    List<FieldRun> destinationFields = PackedRuns(resultType, fields);
                    ValidateFieldCasts(arr.dtype.itemsize, fields, packedSize, destinationFields, casting,
                        rejectSameValue: copy || !packed);
                    if (packedSize == 0)
                    {
                        long[] dimensions = new long[arr.ndim + 1];
                        arr.Shape.dimensions.CopyTo(dimensions, 0);
                        dimensions[^1] = elementCount;
                        return WrapRecord(NDArray.ForOverwrite(resultType, new Shape(dimensions, copy: false), arr.TensorEngine), arr is NDRecArray);
                    }
                    if (packed)
                    {
                        // Every field already occupies its final byte range, so move the records in one copy.
                        NDArray copied = arr.copy('K');
                        return WrapRecord(FieldMatrixView(copied, resultType, elementCount, 0, resultType.itemsize), arr is NDRecArray);
                    }
                    DType packedType = DTypeRegistry.Void.Descr(packedSize);
                    NDArray packedRows = NDArray.ForOverwrite(packedType, NDIter.CopyAsShape(arr.Shape, 'K'), arr.TensorEngine);
                    CopyFieldRuns(packedRows, destinationFields, arr, fields);
                    return WrapRecord(FieldMatrixView(packedRows, resultType, elementCount, 0, resultType.itemsize), arr is NDRecArray);
                }

                [NDScopedCovered]
                private static NDArray StructuredToUnstructuredSubarray(NDArray arr, DType dtype,
                    List<FieldRun> fields, int count, string casting, bool stridedView)
                {
                    List<FieldRun> outputFields = PackedRuns(dtype, fields);
                    int rowSize = checked(count * dtype.itemsize);
                    ValidateFieldCasts(arr.dtype.itemsize, fields, rowSize, outputFields, casting, rejectSameValue: true);
                    if (!stridedView)
                    {
                        // MaskedArray.view keeps the subarray descriptor on each item rather than expanding the result axes.
                        long[] subshape = SubarrayDTypeLayout.ExpandDimensions(ReadOnlySpan<long>.Empty, dtype, out _);
                        Shape.AssignmentBroadcastStrides([1], subshape, new long[subshape.Length], "input array", stripLeadingUnitAxes: true);
                        throw new NotSupportedException("A masked unstructured result cannot store a subarray descriptor on each item.");
                    }

                    long[] outerDimensions = new long[arr.ndim + 1];
                    arr.Shape.dimensions.CopyTo(outerDimensions, 0);
                    outerDimensions[^1] = count;
                    long[] dimensions = SubarrayDTypeLayout.ExpandDimensions(outerDimensions, dtype, out DType element);
                    AllocationGuard.CheckDimensions(dimensions, element.itemsize);
                    long size = Shape.GetSize(dimensions);
                    int itemCount = dtype.itemsize / element.itemsize;
                    Shape rows = NDIter.CopyAsShape(arr.Shape, 'K');
                    long[] strides = new long[dimensions.Length];
                    for (int axis = 0; axis < arr.ndim; axis++)
                        strides[axis] = rows.strides[axis] * count * itemCount;
                    strides[arr.ndim] = itemCount;
                    long stride = 1;
                    for (int axis = dimensions.Length - 1; axis > arr.ndim; axis--)
                    {
                        strides[axis] = stride;
                        stride *= dimensions[axis];
                    }
                    NDArray result = NDArray.ForOverwrite(element, new Shape(dimensions, strides, 0, size), arr.TensorEngine);
                    if (size != 0)
                    {
                        using NDArray flat = StructuredToUnstructured(arr, element, copy: false, casting, stridedView);
                        long[] sourceDimensions = new long[dimensions.Length];
                        sourceDimensions.AsSpan().Fill(1);
                        outerDimensions.CopyTo(sourceDimensions, 0);
                        using NDArray source = flat.reshape(new Shape(sourceDimensions, copy: false), copy: false);
                        UnmanagedStorage.Copyto(result, source, NPY_CASTING.NPY_NO_CASTING);
                    }
                    return WrapRecord(result, arr is NDRecArray);
                }

                [NDScopedCovered]
                private static NDArray UnstructuredToStructured(NDArray arr, DType dtype, IReadOnlyList<string> names,
                    bool align, bool copy, string casting)
                {
                    ArgumentNullException.ThrowIfNull(arr);
                    if (arr.ndim == 0)
                        throw new ValueError("arr must have at least one dimension");
                    long count = arr.Shape.dimensions[^1];
                    if (count == 0)
                        throw new NotImplementedException("last axis with size 0 is not supported");
                    if (dtype is not null && names is not null)
                        throw new ValueError("don't supply both dtype and names");
                    DType resultType = dtype;
                    if (resultType is null)
                    {
                        int nameCount = names?.Count ?? checked((int)count);
                        if (nameCount == 0)
                            throw new ValueError("not enough values to unpack (expected 3, got 0)");
                        resultType = PackedFields(arr.dtype, nameCount, names, align);
                    }
                    List<FieldRun> fields = FieldRuns(resultType, out int elementCount);
                    if (dtype is not null && count != elementCount)
                        throw new ValueError("The length of the last dimension of arr must be equal to the number of fields in dtype");
                    if (dtype is not null && align && !resultType.isalignedstruct)
                        throw new ValueError("align was True but dtype is not aligned");

                    DType packedType = DTypeRegistry.Void.Descr(checked(elementCount * arr.dtype.itemsize));
                    NDArray contiguous = arr.Shape.IsContiguous ? arr : arr.copy('C');
                    NDArray packed = contiguous.view(packedType);
                    List<FieldRun> sourceFields = PackedRuns(arr.dtype, fields);
                    bool identical = resultType.itemsize == packedType.itemsize && SameFieldRuns(sourceFields, fields);
                    ValidateFieldCasts(packedType.itemsize, sourceFields, resultType.itemsize, fields, casting,
                        rejectSameValue: !identical || copy);
                    if (identical)
                    {
                        NDArray rows = copy ? packed.copy('C') : packed;
                        return WithoutLastAxis(rows.view(resultType));
                    }
                    NDArray flattened = NDArray.ForOverwrite(resultType, new Shape(packed.Shape.dimensions, copy: false), arr.TensorEngine);
                    CopyFieldRuns(flattened, fields, packed, sourceFields);
                    return WithoutLastAxis(flattened);
                }

                [NDScopedCovered]
                private static NDArray WithoutLastAxis(NDArray array)
                {
                    Shape original = array.Shape;
                    long[] dimensions = original.dimensions[..^1];
                    long[] strides = original.strides[..^1];
                    Shape result = new(dimensions, strides, original.offset, original.bufferSize);
                    if (!original.IsWriteable)
                        result = result.WithFlags(flagsToClear: ArrayFlags.WRITEABLE);
                    NDArray view = new(array.Storage.Alias(result));
                    if (view.ndim == 0)
                        view.MarkExplicitZeroDimArray();
                    return view;
                }

                private static List<FieldRun> FieldRuns(DType dtype, out int elementCount)
                {
                    List<FieldRun> fields = new(Layout(dtype).Ordered.Length);
                    CollectFields(dtype, 0, fields);
                    elementCount = 0;
                    foreach (FieldRun field in fields)
                        elementCount = checked(elementCount + field.Count);
                    return fields;
                }

                private static List<FieldRun> PackedRuns(DType dtype, List<FieldRun> fields)
                {
                    List<FieldRun> packed = new(fields.Count);
                    int offset = 0;
                    foreach (FieldRun field in fields)
                    {
                        packed.Add(new FieldRun(dtype, offset, field.Count));
                        offset = checked(offset + field.Count * dtype.itemsize);
                    }
                    return packed;
                }

                private static void CollectFields(DType dtype, int offset, List<FieldRun> fields)
                {
                    int count = 1;
                    while (dtype.SubarrayLayout is { } subarray)
                    {
                        count = checked(count * subarray.Count);
                        dtype = subarray.BaseType;
                    }
                    if (dtype.RecordLayout is not { } record)
                    {
                        fields.Add(new FieldRun(dtype, offset, count));
                        return;
                    }
                    // Nested records repeat in C order, then contribute their fields in declaration order.
                    for (int i = 0; i < count; i++)
                        foreach (StructuredDTypeLayout.Field field in record.Ordered)
                            CollectFields(field.DType, offset + i * dtype.itemsize + field.Offset, fields);
                }

                private static DType PromoteFields(List<FieldRun> fields)
                {
                    DType[] types = new DType[fields.Count];
                    for (int i = 0; i < types.Length; i++)
                        types[i] = fields[i].DType;
                    return np.result_type(types);
                }

                private static DType PackedFields(DType dtype, int count, IReadOnlyList<string> names = null, bool align = false)
                {
                    DTypeField[] result = new DTypeField[count];
                    HashSet<string> supplied = names is null ? null : new HashSet<string>(count, StringComparer.Ordinal);
                    for (int i = 0; i < count; i++)
                    {
                        string name = FieldName(names is null ? string.Empty : names[i], i);
                        if (supplied is not null && !supplied.Add(name))
                            throw new ValueError($"field {PyLiteral.Repr(name)} occurs more than once");
                        result[i] = new DTypeField(name, dtype);
                    }
                    return np.dtype(result, align);
                }

                private static string FieldName(string name, int index)
                    => name == string.Empty ? string.Create(CultureInfo.InvariantCulture, $"f{index}") : name;

                private static int? CommonStride(List<FieldRun> fields, DType dtype)
                {
                    int width = dtype.itemsize;
                    if (width == 0)
                        return null;
                    foreach (FieldRun field in fields)
                        if (field.DType != dtype)
                            return null;
                    if (fields.Count <= 1)
                        return width;

                    bool reverse = fields[1].Offset < fields[0].Offset;
                    long? stride = null;
                    long? previousEnd = null;
                    for (int i = 0; i < fields.Count; i++)
                    {
                        FieldRun field = fields[reverse ? fields.Count - i - 1 : i];
                        if (field.Count != 1)
                        {
                            if (reverse || stride is long running && running != width)
                                return null;
                            stride = width;
                        }
                        if (previousEnd is long end)
                        {
                            long gap = field.Offset - end;
                            if (stride is long previous && previous != gap)
                                return null;
                            stride = gap;
                        }
                        previousEnd = field.Offset + (long)(field.Count - 1) * width;
                    }
                    long bytes = stride.GetValueOrDefault(width);
                    if (bytes > int.MaxValue || bytes % width != 0)
                        return null;
                    return reverse ? -(int)bytes : (int)bytes;
                }

                private static bool CanViewFields(NDArray source, DType dtype, int byteStride)
                {
                    int width = dtype.itemsize;
                    if (!dtype.isnative || width == 0 || byteStride % width != 0)
                        return false;
                    Shape shape = source.Shape;
                    for (int axis = 0; axis < shape.NDim; axis++)
                        if (shape.dimensions[axis] > 1 && shape.strides[axis] * source.dtype.itemsize % width != 0)
                            return false;
                    return true;
                }

                [NDScopedCovered]
                private static NDArray FieldMatrixView(NDArray source, DType dtype, int count, int offset, int byteStride)
                {
                    using NDArray first = new(source.Storage.GetFieldAliasDescr(dtype, offset));
                    Shape rows = first.Shape;
                    long[] dimensions = new long[rows.NDim + 1];
                    long[] strides = new long[rows.NDim + 1];
                    rows.dimensions.CopyTo(dimensions, 0);
                    rows.strides.CopyTo(strides, 0);
                    dimensions[^1] = count;
                    strides[^1] = byteStride / dtype.itemsize;
                    Shape matrix = new(dimensions, strides, rows.offset, rows.bufferSize);
                    matrix = source.Shape.IsWriteable ? matrix.WithFlags(flagsToSet: ArrayFlags.WRITEABLE) :
                        matrix.WithFlags(flagsToClear: ArrayFlags.WRITEABLE);
                    UnmanagedStorage alias = first.Storage.Alias(matrix);
                    NDArray view = source switch
                    {
                        NDMemmap { HasMapping: true } mapped => mapped.WrapView(alias),
                        NDRecArray => new NDRecArray(alias),
                        _ => new NDArray(alias),
                    };
                    if (!first.flags.aligned)
                        view.setflags(align: false);
                    return view;
                }

                private static bool SameFieldRuns(List<FieldRun> source, List<FieldRun> destination)
                {
                    if (source.Count != destination.Count)
                        return false;
                    for (int i = 0; i < source.Count; i++)
                        if (source[i] != destination[i])
                            return false;
                    return true;
                }

                private static void ValidateFieldCasts(int sourceSize, List<FieldRun> source, int destinationSize,
                    List<FieldRun> destination, string casting, bool rejectSameValue)
                {
                    NPY_CASTING rule = DTypeCasting.ParseCastingSameValue(casting, out bool sameValue);
                    if (sameValue ? rejectSameValue : rule == NPY_CASTING.NPY_NO_CASTING &&
                        (sourceSize != destinationSize || !SameFieldRuns(source, destination)))
                        throw FieldCastError(sourceSize, source, destinationSize, destination, casting);
                    for (int i = 0; i < source.Count; i++)
                        if (!CanCastField(source[i].DType, destination[i].DType, rule))
                            throw FieldCastError(sourceSize, source, destinationSize, destination, casting);
                }

                private static TypeError FieldCastError(int sourceSize, List<FieldRun> source, int destinationSize,
                    List<FieldRun> destination, string casting)
                    => new($"Cannot cast array data from {FieldTypeRepr(sourceSize, source)} to " +
                        $"{FieldTypeRepr(destinationSize, destination)} according to the rule {PyLiteral.Repr(casting)}");

                private static string FieldTypeRepr(int itemsize, List<FieldRun> fields)
                {
                    int packedOffset = 0;
                    bool packed = true;
                    foreach (FieldRun field in fields)
                    {
                        packed &= field.Offset == packedOffset;
                        packedOffset += field.Count * field.DType.itemsize;
                    }
                    packed &= packedOffset == itemsize;
                    StringBuilder types = new();
                    if (packed)
                    {
                        types.Append("dtype([");
                        for (int i = 0; i < fields.Count; i++)
                        {
                            if (i != 0)
                                types.Append(", ");
                            types.Append(CultureInfo.InvariantCulture, $"('f{i}', {FieldDTypeSpec(fields[i].DType)}, ({fields[i].Count},))");
                        }
                        return types.Append("])").ToString();
                    }
                    types.Append("dtype({'names':[");
                    for (int i = 0; i < fields.Count; i++)
                        types.Append(CultureInfo.InvariantCulture, $"{(i == 0 ? "" : ", ")}'f{i}'");
                    types.Append("], 'formats':[");
                    for (int i = 0; i < fields.Count; i++)
                        types.Append(CultureInfo.InvariantCulture, $"{(i == 0 ? "" : ", ")}({FieldDTypeSpec(fields[i].DType)}, ({fields[i].Count},))");
                    types.Append("], 'offsets':[");
                    for (int i = 0; i < fields.Count; i++)
                        types.Append(CultureInfo.InvariantCulture, $"{(i == 0 ? "" : ", ")}{fields[i].Offset}");
                    return types.Append(CultureInfo.InvariantCulture, $"], 'itemsize':{itemsize}}})").ToString();
                }

                private static string FieldDTypeSpec(DType dtype)
                    => PyLiteral.Repr(StructuredDTypeLayout.FieldFormat(dtype, arrayProtocol: false));
            }
        }
    }
}
