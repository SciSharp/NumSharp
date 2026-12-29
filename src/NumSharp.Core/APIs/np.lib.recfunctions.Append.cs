using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using NumSharp.Backends;
using NumSharp.IO;
using static NumSharp.Backends.RecordFieldTransfer;
using static NumSharp.NDRecordMask;

namespace NumSharp
{
    public static partial class np
    {
        public static partial class lib
        {
            public static partial class recfunctions
            {
                private readonly record struct AppendColumn(string Name, DType Type, string Title,
                    NDArray Data, int Offset, NDArray Mask, DType MaskType, int MaskOffset, bool MaskedInput);

                /// <summary>
                /// Append named fields to a flattened record array. Select an <see cref="NDMaskedArray"/> result with
                /// <paramref name="usemask"/>, or an <see cref="NDArray"/> result with missing values filled.
                /// </summary>
                public static object append_fields(object @base, object names, object data,
                    [Optional, DefaultParameterValue(null)] object dtypes,
                    [Optional, DefaultParameterValue(-1)] object fill_value, bool usemask = true, bool asrecarray = false)
                {
                    using NDScope scope = NDScope.Open();
                    (IReadOnlyList<string> fieldNames, IReadOnlyList<object> values) = AppendArguments(names, data);
                    List<AppendColumn> columns = new();
                    NDArray baseData = RecordData(@base).ravel();
                    NDArray baseMask = usemask && @base is NDMaskedArray maskedBase ? maskedBase._mask?.ravel() : null;
                    if (baseMask is not null)
                        Shape.BroadcastTo(baseMask.Shape, baseData.Shape);
                    if (baseData.dtype.RecordLayout is { } baseLayout)
                        CollectAppendColumns(baseLayout, baseData, baseMask, baseMask?.dtype, 0, 0, @base is NDMaskedArray, flatten: false, columns);
                    else
                        columns.Add(new AppendColumn("f0", baseData.dtype, null, baseData, 0, baseMask, baseMask?.dtype, 0, @base is NDMaskedArray));
                    int baseCount = columns.Count;

                    if (values.Count == 0)
                        throw new IndexError("pop from empty list");
                    long appendedLength = 0;
                    for (int i = 0; i < values.Count; i++)
                    {
                        object value = values[i];
                        DType requested = AppendType(dtypes, i, values.Count);
                        NDMaskedArray masked = value as NDMaskedArray;
                        NDArray array = masked?._data ?? NDArray.asanyarray(value, requested, 'K');
                        if (masked is not null && requested is not null && requested != array.dtype)
                            array = array.astype(requested);
                        NDArray flat = array.ravel();
                        NDArray mask = usemask || values.Count == 1 ? masked?._mask?.ravel() : null;
                        if (mask is not null)
                            Shape.BroadcastTo(mask.Shape, flat.Shape);
                        appendedLength = Math.Max(appendedLength, flat.size);
                        if (values.Count > 1 && flat.dtype.RecordLayout is { } nested)
                            CollectAppendColumns(nested, flat, mask, mask?.dtype, 0, 0, masked is not null, flatten: true, columns);
                        else
                            columns.Add(new AppendColumn(FieldName(fieldNames[i], 0), flat.dtype, null,
                                flat, 0, mask, mask?.dtype, 0, masked is not null));
                    }

                    DTypeField[] members = new DTypeField[columns.Count];
                    HashSet<string> seen = new(columns.Count, StringComparer.Ordinal);
                    for (int i = 0; i < members.Length; i++)
                    {
                        AppendColumn column = columns[i];
                        ValidateAppendField(column.Type);
                        if (!seen.Add(column.Name))
                            throw new ValueError($"field {PyLiteral.Repr(column.Name)} occurs more than once");
                        members[i] = new DTypeField(column.Name, column.Type, title: column.Title);
                    }
                    DType dtype = np.dtype(members);
                    long length = Math.Max(baseData.size, appendedLength);
                    Shape shape = Shape.Vector(length);
                    NDArray result = baseData.TensorEngine.NewArray(dtype, shape, fillZeros: true);
                    NDArray resultMask = usemask ? baseData.TensorEngine.NewArray(MaskRecordType(dtype), shape, fillZeros: true) : null;
                    NDArray fill = null;
                    ReadOnlySpan<StructuredDTypeLayout.Field> resultFields = Layout(dtype).Ordered;
                    ReadOnlySpan<StructuredDTypeLayout.Field> maskFields = resultMask is null
                        ? default : Layout(resultMask.dtype).Ordered;
                    for (int i = 0; i < columns.Count; i++)
                    {
                        AppendColumn column = columns[i];
                        StructuredDTypeLayout.Field field = resultFields[i];
                        using NDArray present = result[new Slice(0L, column.Data.size)];
                        CopyField(present, new FieldElement(field.DType, field.Offset), column.Data, new FieldElement(column.Type, column.Offset));
                        if (resultMask is not null)
                        {
                            StructuredDTypeLayout.Field maskField = maskFields[i];
                            StoreColumnMask(resultMask, maskField, column, length);
                        }
                        else if (column.Mask is not null)
                        {
                            fill ??= AppendDefaultFill(dtype);
                            FillRecordFromMask(present, field.DType, field.Offset,
                                column.Mask, column.MaskType, column.MaskOffset, fill, field.Offset);
                        }

                        long limit = i < baseCount ? baseData.size : appendedLength;
                        if (column.Data.size < limit)
                        {
                            using NDArray gap = result[new Slice(column.Data.size, limit)];
                            FieldElement into = new(field.DType, field.Offset);
                            if (fill_value is null)
                            {
                                fill ??= AppendDefaultFill(dtype);
                                CopyField(gap, into, fill, into);
                            }
                            else
                            {
                                using NDArray padding = TypedRecordFill(field.DType, fill_value);
                                CopyField(gap, into, padding, new FieldElement(field.DType, 0));
                            }
                        }
                        if (limit < length && (!usemask || column.MaskedInput || i >= baseCount))
                        {
                            using NDArray tail = result[new Slice(limit, length)];
                            fill ??= AppendDefaultFill(dtype);
                            CopyField(tail, new FieldElement(field.DType, field.Offset), fill, new FieldElement(field.DType, field.Offset));
                        }
                    }

                    result = WrapRecord(result, asrecarray);
                    if (!usemask)
                        return scope.Returns(result);
                    fill ??= AppendDefaultFill(dtype);
                    scope.Returns((result, resultMask, fill));
                    return new NDMaskedArray(result, resultMask, fill);
                }

                private static void ValidateAppendField(DType type)
                {
                    if (type.SubarrayLayout is { } subarray)
                    {
                        if (subarray.Count == 0)
                            throw new IndexError("index 0 is out of bounds for size 0");
                        ValidateAppendField(subarray.BaseType);
                    }
                    else if (type.RecordLayout is { } record)
                    {
                        foreach (StructuredDTypeLayout.Field field in record.Ordered)
                            ValidateAppendField(field.DType);
                    }
                }

                private static (IReadOnlyList<string> Names, IReadOnlyList<object> Values) AppendArguments(object names, object data)
                {
                    if (names is string name)
                        return (new[] { name }, new[] { data });
                    if (names is not IReadOnlyList<string> list || data is not IReadOnlyList<object> arrays || list.Count != arrays.Count)
                        throw new ValueError("The number of arrays does not match the number of names");
                    return (list, arrays);
                }

                private static DType AppendType(object dtypes, int index, int count)
                {
                    if (dtypes is null)
                        return null;
                    object entry;
                    if (dtypes is IReadOnlyList<DType> typed)
                    {
                        if (typed.Count != 1 && typed.Count != count)
                            throw new ValueError("The dtypes argument must be None, a dtype, or a list.");
                        entry = typed[typed.Count == 1 ? 0 : index];
                    }
                    else if (dtypes is IReadOnlyList<object> list)
                    {
                        if (list.Count != 1 && list.Count != count)
                            throw new ValueError("The dtypes argument must be None, a dtype, or a list.");
                        entry = list[list.Count == 1 ? 0 : index];
                    }
                    else
                        entry = dtypes;
                    return entry switch
                    {
                        null => null,
                        DType dtype => dtype,
                        string specification => np.dtype(specification),
                        Type type => np.dtype(type),
                        NPTypeCode type => np.dtype(type),
                        _ => throw new TypeError("The dtypes argument must be None, a dtype, or a list."),
                    };
                }

                private static void StoreColumnMask(NDArray result, StructuredDTypeLayout.Field field, AppendColumn column, long length)
                {
                    if (column.Mask is not null)
                    {
                        using NDArray prefix = result[new Slice(0L, column.Data.size)];
                        CopyMaskFields(prefix, field.DType, field.Offset,
                            column.Mask, column.MaskType, column.MaskOffset);
                    }
                    if (column.Data.size < length)
                    {
                        using NDArray tail = result[new Slice(column.Data.size, length)];
                        FillRecordField(tail, field.DType, field.Offset, true);
                    }
                }

                private static void CollectAppendColumns(StructuredDTypeLayout layout, NDArray data, NDArray mask, DType maskType,
                    int offset, int maskOffset, bool maskedInput, bool flatten, List<AppendColumn> columns)
                {
                    foreach (StructuredDTypeLayout.Field field in layout.Ordered)
                    {
                        (DType type, int offset) sourceMask = maskType?.RecordLayout is { } maskLayout
                            ? maskLayout.Fields[field.Name] : (maskType, 0);
                        int sourceMaskOffset = maskOffset + sourceMask.offset;
                        if (flatten && field.DType.RecordLayout is { } nested)
                            CollectAppendColumns(nested, data, mask, sourceMask.type, offset + field.Offset, sourceMaskOffset, maskedInput, true, columns);
                        else
                            columns.Add(new AppendColumn(field.Name, field.DType, flatten ? null : field.Title, data,
                                offset + field.Offset, mask, sourceMask.type, sourceMaskOffset, maskedInput));
                    }
                }
            }
        }
    }
}
