using System;
using NumSharp.Backends;
using NumSharp.Backends.Iteration;

namespace NumSharp
{
    public partial class NDArray
    {
        private bool TryReadRecordIndex(object[] key, out NDArray result)
        {
            if (typecode == NPTypeCode.Void && TryRecordIndex(key, out DType field, out int offset, out bool projection))
            {
                if (projection)
                {
                    if (this is NDRecord)
                    {
                        result = new NDRecord(Storage.AliasAsDescr(field));
                        return true;
                    }
                    NDArray projected = view(field);
                    projected.IsStructuredScalar = IsStructuredScalar;
                    result = projected;
                    return true;
                }
                if (IsStructuredScalar && field.RecordLayout is null && field.SubarrayLayout is null)
                {
                    result = ReadStructuredScalarField(field, offset);
                    return true;
                }
                UnmanagedStorage fieldStorage = Storage.GetFieldAliasDescr(field, offset);
                if (this is NDRecord && field.RecordLayout is not null)
                {
                    result = new NDRecord(fieldStorage);
                    return true;
                }
                if (this is NDRecArray && fieldStorage.Descr.RecordLayout is not null)
                {
                    result = new NDRecArray(fieldStorage).MarkExplicitZeroDimArray();
                    return true;
                }
                bool keepMapping = field.SubarrayLayout is not null && fieldStorage.Shape.size != 0 &&
                    this is NDMemmap { HasMapping: true };
                NDArray fieldView = WrapStorageView(fieldStorage, subok: keepMapping);
                fieldView.IsStructuredScalar = IsStructuredScalar && field.SubarrayLayout is null;
                result = fieldView;
                return true;
            }
            if (typecode == NPTypeCode.Void && IsEmptyFieldList(key))
            {
                result = EmptyRecordIndex();
                return true;
            }
            result = null;
            return false;
        }

        private bool TrySetRecordIndex(object[] key, NDArray value)
        {
            if (typecode == NPTypeCode.Void && TryRecordIndex(key, out DType field, out int offset, out bool projection))
            {
                if (projection)
                {
                    using NDArray selection = view(field);
                    UnmanagedStorage.Copyto(selection, value, NPY_CASTING.NPY_UNSAFE_CASTING);
                }
                else
                {
                    AssignThroughView(Storage.GetFieldAliasDescr(field, offset), value);
                }
                return true;
            }
            if (typecode == NPTypeCode.Void && IsEmptyFieldList(key))
            {
                using NDArray empty = EmptyRecordIndex();
                UnmanagedStorage.Copyto(empty, value, NPY_CASTING.NPY_UNSAFE_CASTING);
                return true;
            }
            return false;
        }

        private bool TryRecordIndex(object[] key, out DType field, out int offset, out bool projection)
        {
            DType descriptor = dtype;
            if (descriptor.RecordLayout is { } layout)
            {
                if ((key as string[] ?? (key.Length == 1 ? key[0] as string[] : null)) is { Length: > 0 } fields)
                {
                    field = descriptor.__getitem__(fields);
                    offset = 0;
                    projection = true;
                    return true;
                }
                if (key.Length == 1 && key[0] is string name &&
                    layout.Fields.TryGetValue(name, out (DType DType, int Offset) selected))
                {
                    (field, offset) = selected;
                    projection = false;
                    return true;
                }
            }
            field = null;
            offset = 0;
            projection = false;
            return false;
        }

        private bool TryIndexSlices(object[] key, out Slice[] slices)
        {
            if (typecode == NPTypeCode.Void && dtype.RecordLayout is not null && key.Length == 1 && key[0] is string name)
            {
                try
                {
                    slices = Slice.ParseSlices(name);
                    if (slices.Length != 0)
                        return true;
                }
                catch (ArgumentException) { }
                throw new ValueError($"no field of name {name}");
            }
            return TryBasicIndex(key, out slices);
        }

        private bool IsEmptyFieldList(object[] key)
            => dtype.RecordLayout is not null &&
                (key is string[] { Length: 0 } || key.Length == 1 && key[0] is string[] { Length: 0 });

        private NDArray EmptyRecordIndex()
        {
            if (ndim == 0)
                throw new IndexError("too many indices for array: array is 0-dimensional, but 1 were indexed");
            long[] dims = (long[])Shape.dimensions.Clone();
            dims[0] = 0;
            return ForOverwrite(dtype, new Shape(dims, copy: false));
        }

        [NDAnchored]
        private unsafe NDArray ReadStructuredScalarField(DType field, int offset)
        {
            byte* item = Storage.Address + Shape.offset * dtype.itemsize + offset;
            if (field.Meta is StringDTypeMeta)
                return Scalar(field.Meta.getitem(field, item, Storage.InternalArray));
            DType descriptor = field;
            if (field.Meta is not DatetimeDTypeMeta)
                descriptor = ScalarDescr(field);
            else if (!field.isnative)
                descriptor = field.newbyteorder("=");
            NDArray scalar = ForOverwrite(descriptor, Shape.Scalar);
            if (field.typecode == NPTypeCode.Boolean)
                *scalar.Storage.Address = *item == 0 ? (byte)0 : (byte)1;
            else if (field.itemsize != 0)
                field.Meta.copyswapn(field, scalar.Storage.Address, field.itemsize, item, field.itemsize, 1, swap: !field.isnative);
            return scalar.PyArray_Return();
        }

    }
}
