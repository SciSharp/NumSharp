using System;
using System.Collections.Generic;
using NumSharp.Backends;
using NumSharp.Backends.Iteration;
using static NumSharp.Backends.RecordFieldTransfer;
using static NumSharp.NDRecordMask;

namespace NumSharp
{
    public static partial class np
    {
        public static partial class lib
        {
            /// <summary>NumPy's helpers for structured arrays and their dtype descriptors.</summary>
            [ModuleName("np.lib.recfunctions")]
            public static partial class recfunctions
            {
                /// <summary>Combine the leaf fields of each record along a new last axis, sharing memory when possible.</summary>
                /// <remarks>A shared view requires every byte stride to be expressible in whole output items.
                /// Layouts with fractional item strides are copied into packed storage. An explicit subarray output dtype
                /// expands the result shape using a native-byte-order element dtype.</remarks>
                [NDScoped]
                public static NDArray structured_to_unstructured(NDArray arr, DType dtype = null, bool copy = false,
                    string casting = "unsafe")
                    => StructuredToUnstructured(arr, dtype, copy, casting, stridedView: true);

                /// <summary>Combine the leaf fields and their masks along a new last axis.</summary>
                /// <remarks>Masked results store one scalar element per field component.</remarks>
                public static NDMaskedArray structured_to_unstructured(NDMaskedArray arr, DType dtype = null, bool copy = false,
                    string casting = "unsafe")
                {
                    ArgumentNullException.ThrowIfNull(arr);
                    using NDScope scope = NDScope.Open();
                    NDArray data = StructuredToUnstructured(arr._data, dtype, copy, casting, stridedView: false);
                    NDArray mask = arr._mask?.dtype.RecordLayout is not null
                        ? StructuredToUnstructured(arr._mask, DType.Boolean, copy, "unsafe", stridedView: false)
                        : arr._mask is null ? null : np.broadcast_to(np.expand_dims(arr._mask, -1), data.Shape).copy();
                    scope.Returns((data, mask));
                    return new NDMaskedArray(data, mask);
                }

                /// <summary>Replace the last axis with a structured dtype, using the supplied names or f0, f1, ….</summary>
                [NDScoped]
                public static NDArray unstructured_to_structured(NDArray arr, DType dtype = null,
                    IReadOnlyList<string> names = null, bool align = false, bool copy = false, string casting = "unsafe")
                    => UnstructuredToStructured(arr, dtype, names, align, copy, casting);

                /// <summary>Replace the last axis with a structured dtype using the underlying unmasked data.</summary>
                [NDScoped]
                public static NDArray unstructured_to_structured(NDMaskedArray arr, DType dtype = null,
                    IReadOnlyList<string> names = null, bool align = false, bool copy = false, string casting = "unsafe")
                    => UnstructuredToStructured(arr._data, dtype, names, align, copy, casting);

                /// <summary>Rearrange a structured dtype to remove padding or satisfy field alignment.</summary>
                public static DType repack_fields(DType a, bool align = false, bool recurse = false)
                {
                    ArgumentNullException.ThrowIfNull(a);
                    if (a.RecordLayout is not { } layout)
                        return a;
                    ReadOnlySpan<StructuredDTypeLayout.Field> source = layout.Ordered;
                    DTypeField[] fields = new DTypeField[source.Length];
                    for (int i = 0; i < fields.Length; i++)
                    {
                        StructuredDTypeLayout.Field field = source[i];
                        fields[i] = new DTypeField(field.Name, recurse ? repack_fields(field.DType, align, true) : field.DType,
                            title: field.Title);
                    }
                    return np.dtype(fields, align);
                }

                /// <summary>Rearrange the records, returning the original array when its layout already matches.</summary>
                [NDScoped]
                public static NDArray repack_fields(NDArray a, bool align = false, bool recurse = false)
                {
                    ArgumentNullException.ThrowIfNull(a);
                    DType target = repack_fields(a.dtype, align, recurse);
                    if (target == a.dtype)
                        return a;
                    NDArray result = a.TensorEngine.NewArray(target, NDIter.CopyAsShape(a.Shape, 'K'), fillZeros: true);
                    CopyRecordFields(result, target, 0, a, a.dtype, 0, matchNames: false, zeroMissing: false);
                    return WrapRecord(result, a is NDRecArray);
                }

                /// <summary>Rearrange the data fields and retain the mask and fill values.</summary>
                public static NDMaskedArray repack_fields(NDMaskedArray a, bool align = false, bool recurse = false)
                {
                    ArgumentNullException.ThrowIfNull(a);
                    using NDScope scope = NDScope.Open();
                    NDArray data = repack_fields(a._data, align, recurse);
                    if (ReferenceEquals(data, a._data))
                        return a;
                    NDArray mask = a._mask?.copy();
                    NDArray fill = a._fill_value is null ? AppendDefaultFill(data.dtype) : repack_fields(a._fill_value, align, recurse);
                    scope.Returns((data, mask, fill));
                    return new NDMaskedArray(data, mask, fill);
                }

                /// <summary>Rename fields, including nested field names, in a view of the supplied array.</summary>
                [NDScoped]
                public static NDArray rename_fields(NDArray @base, IReadOnlyDictionary<string, string> namemapper)
                {
                    ArgumentNullException.ThrowIfNull(@base);
                    ArgumentNullException.ThrowIfNull(namemapper);
                    return WrapRecord(@base.view(RenameFields(@base.dtype, namemapper)), @base is NDRecArray);
                }

                /// <summary>Rename the data and mask fields, sharing their storage when the layout permits a view.</summary>
                public static NDMaskedArray rename_fields(NDMaskedArray @base, IReadOnlyDictionary<string, string> namemapper)
                {
                    ArgumentNullException.ThrowIfNull(@base);
                    using NDScope scope = NDScope.Open();
                    NDArray data = rename_fields(@base._data, namemapper);
                    NDArray mask = @base._mask?.dtype.RecordLayout is not null
                        ? @base._mask.view(MaskRecordType(data.dtype)) : @base._mask?.view();
                    if (mask is not null && !data.Shape.dimensions.AsSpan().SequenceEqual(mask.Shape.dimensions))
                        throw new IndexError("arrays used as indices must be of integer (or boolean) type");
                    NDArray fill = AppendDefaultFill(data.dtype);
                    scope.Returns((data, mask, fill));
                    return new NDMaskedArray(data, mask, fill);
                }

                /// <summary>Copy a record array while dropping the named fields at every nesting level.</summary>
                [NDScoped]
                public static NDArray drop_fields(object @base, object drop_names, bool usemask = true, bool asrecarray = false)
                {
                    NDArray source = RecordData(@base);
                    HashSet<string> names = drop_names switch
                    {
                        string name => new HashSet<string>([name], StringComparer.Ordinal),
                        IEnumerable<string> list => new HashSet<string>(list, StringComparer.Ordinal),
                        _ => throw new TypeError("drop_names must be a string or a sequence of strings"),
                    };
                    DType resultType = DropFields(source.dtype, names);
                    if (source.ndim == 0 && resultType.RecordLayout.Ordered.Length != 0)
                        RejectScalarDrop(resultType);
                    NDArray result = NDArray.ForOverwrite(resultType, new Shape(source.Shape.dimensions, copy: false), source.TensorEngine);
                    CopyRecordFields(result, resultType, 0, source, source.dtype, 0, matchNames: true, zeroMissing: false);
                    // NumPy fills a plain ndarray before fixing the result type, so usemask alone leaves it plain.
                    return WrapRecord(result, asrecarray);
                }

                /// <summary>Copy fields by name to the required dtype, assigning zero to missing fields.</summary>
                [NDScoped]
                public static NDArray require_fields(object array, DType required_dtype)
                {
                    NDArray source = RecordData(array);
                    ArgumentNullException.ThrowIfNull(required_dtype);
                    NDArray result = NDArray.ForOverwrite(required_dtype, new Shape(source.Shape.dimensions, copy: false), source.TensorEngine);
                    CopyRecordFields(result, required_dtype, 0, source, source.dtype, 0, matchNames: true, zeroMissing: true);
                    return result;
                }

                private static NDArray RecordData(object operand) => operand switch
                {
                    NDArray array => array,
                    NDMaskedArray masked => masked._data,
                    _ => throw new TypeError("argument must be an array"),
                };

                [NDScopedCovered]
                private static NDArray WrapRecord(NDArray result, bool record)
                    => record && result is not NDRecArray ? new NDRecArray(result.Storage.Alias()) : result;

                private static StructuredDTypeLayout Layout(DType dtype)
                    => dtype.RecordLayout ?? throw new TypeError("'NoneType' object is not iterable");

                private static DType RenameFields(DType dtype, IReadOnlyDictionary<string, string> names)
                {
                    ReadOnlySpan<StructuredDTypeLayout.Field> source = Layout(dtype).Ordered;
                    DTypeField[] fields = new DTypeField[source.Length];
                    for (int i = 0; i < fields.Length; i++)
                    {
                        StructuredDTypeLayout.Field field = source[i];
                        string name = names.TryGetValue(field.Name, out string replacement) ? replacement : field.Name;
                        DType fieldType = field.DType.RecordLayout is null ? field.DType : RenameFields(field.DType, names);
                        fields[i] = new DTypeField(FieldName(name, i), fieldType);
                    }
                    return np.dtype(fields);
                }

                private static DType DropFields(DType dtype, HashSet<string> names)
                {
                    ReadOnlySpan<StructuredDTypeLayout.Field> source = Layout(dtype).Ordered;
                    List<DTypeField> fields = new(source.Length);
                    foreach (StructuredDTypeLayout.Field field in source)
                    {
                        if (names.Contains(field.Name))
                            continue;
                        DType fieldType = field.DType.RecordLayout is null ? field.DType : DropFields(field.DType, names);
                        if (fieldType.RecordLayout is null || fieldType.RecordLayout.Ordered.Length != 0)
                            fields.Add(new DTypeField(field.Name, fieldType));
                    }
                    return np.dtype(fields);
                }

                private static void RejectScalarDrop(DType dtype)
                {
                    DType leaf = Layout(dtype).Ordered[0].DType;
                    while (leaf.RecordLayout is { } nested)
                        leaf = nested.Ordered[0].DType;
                    throw new TypeError($"object of type 'numpy.{leaf.name}' has no len()");
                }
            }
        }
    }
}
