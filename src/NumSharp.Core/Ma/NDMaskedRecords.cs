using System;
using System.Text;
using NumSharp.Backends;
using NumSharp.Backends.Printing;
using NumSharp.Backends.Strings;

namespace NumSharp
{
    /// <summary>A record array that carries independent masks for its fields.</summary>
    public sealed partial class NDMaskedRecords : NDMaskedArray
    {
        internal NDMaskedRecords(NDArray records, NDArray mask) : base(records, mask)
        {
        }

        /// <summary>Retains a masked template's mask and initializes a field mask for other templates.</summary>
        public override void __array_finalize__(object obj)
        {
            using NDScope scope = NDScope.Open();
            ObjectDisposedException.ThrowIf(_data.IsDisposed, this);
            NDMaskedArray source = obj as NDMaskedArray;
            ValidateFinalizeSource(source?._data ?? obj as NDArray, source);
            _mask = source is null
                ? MaskedArrayModule.Own(np.zeros(new Shape(Shape.dimensions, copy: false), NDRecordMask.MaskRecordType(dtype)))
                : MaskedArrayModule.Own(source._mask?.view());
            UpdateFinalizeAttributes(source);
            if (_fill_value is not null && ReferenceEquals(_fill_value, source?._fill_value))
                _fill_value = MaskedArrayModule.Own(_fill_value.view());
        }

        /// <summary>Returns the first-axis length, or the number of fields for a scalar.</summary>
        public new long __len__() => ndim == 0 ? dtype.RecordLayout?.Ordered.Length ?? 0 : base.__len__();

        /// <summary>Selects a field or a range of records.</summary>
        public object __getitem__(object index)
        {
            using NDScope scope = NDScope.Open();
            if (index is string name && dtype.RecordLayout is { } fields && fields.Fields.TryGetValue(name, out _))
            {
                if (_mask is null)
                    throw new IndexError("invalid index to scalar variable.");
                NDMaskedArray column = ReadColumn(name);
                if (column.ndim == 0 && column._mask is { dtype.RecordLayout: null } && (bool)column._mask)
                    return np.ma.masked;
                return MaskedArrayModule.Yield(scope, column);
            }
            NDArray.PreparedIndex? prepared = _data.PrepareRecordIndex(index, out Shape selected);
            NDArray data = prepared is { } key ? GatherRecords(_data, key, selected) : _data.__getitem__(index);
            if (_mask is null)
                throw new IndexError("invalid index to scalar variable.");
            bool sameShape = _mask.Shape.dimensions.AsSpan().SequenceEqual(Shape.dimensions);
            NDArray mask = sameShape && prepared is { } maskKey ? GatherRecords(_mask, maskKey, selected) : _mask.__getitem__(index);
            return MaskedArrayModule.Yield(scope, new NDMaskedRecords(data, NDRecArray.WrapRecordResult(mask)));
        }

        /// <summary>Writes a field or a selection of records.</summary>
        public void __setitem__(object index, object value)
        {
            using NDScope scope = NDScope.Open();
            if (index is string name && dtype.RecordLayout is { } fields && fields.Fields.ContainsKey(name))
            {
                (DType dataType, int dataOffset) = dtype.fields[name];
                object input = value is NDMaskedArray maskedValue ? maskedValue._data : value;
                if (dataType.SubarrayLayout is not null)
                    _data.__setitem__(name, input);
                else
                {
                    NumSharpException.ThrowIfNotWriteable(_data.Shape);
                    DType native = dataType.isnative ? dataType : dataType.newbyteorder("=");
                    NDArray incomingData = dataType.RecordLayout is not null && input is not NDArray
                        ? NDRecordMask.TypedRecordFill(native, input) : NDArray.asanyarray(input, native, 'K');
                    Shape.AssignmentBroadcastStrides(Shape.dimensions, incomingData.Shape.dimensions,
                        incomingData.Shape.strides, "input array", stripLeadingUnitAxes: true);
                    if (np.may_share_memory(_data, incomingData))
                        incomingData = incomingData.copy('K');
                    RecordFieldTransfer.CopyRecordFields(_data, dataType, dataOffset, incomingData, incomingData.dtype, 0,
                        matchNames: false, zeroMissing: false);
                }
                if (MaskForAssignment(value) is null)
                    return;
                (DType maskType, int maskOffset) = MaskField(name);
                NDArray nextMask = np.ma.getmaskarray(value);
                if (maskType.SubarrayLayout is not null)
                    _mask.__setitem__(name, nextMask);
                else
                    NDRecordMask.CopyMaskFields(_mask, maskType, maskOffset, nextMask, nextMask.dtype, 0);
                return;
            }
            bool fullyMasked = ReferenceEquals(value, np.ma.masked);
            if (hardmask && !fullyMasked)
            {
                if (index is NDArray { typecode: NPTypeCode.Boolean })
                    throw Backends.Strings.NDStringUfuncs.NotSupportedForInputTypes("logical_not");
                throw new NotImplementedError("Flexible 'hard' masks are not yet supported.");
            }
            NDArray.PreparedIndex? prepared = _data.PrepareRecordIndex(index, out Shape selected,
                freeze: true, secondTarget: _mask, out bool indexAliasesData);
            if (!fullyMasked)
            {
                NumSharpException.ThrowIfNotWriteable(_data.Shape);
                NDArray input = value switch
                {
                    NDMaskedArray data => data._data,
                    NDArray array => array,
                    _ => NDRecordMask.TypedRecordFill(dtype, value),
                };
                if (prepared is { } key)
                    ScatterRecords(_data, key, selected, input);
                else
                {
                    NDArray destination = _data.__getitem__(index);
                    RecordFieldTransfer.AssignRecordSelection(destination, PrepareRecordSource(destination, input));
                }
            }
            if (MaskForAssignment(value) is null)
                return;
            if (!fullyMasked && indexAliasesData || !_mask.Shape.dimensions.AsSpan().SequenceEqual(Shape.dimensions))
                prepared = _mask.PrepareRecordIndex(index, out selected, freeze: true, secondTarget: null, out _);
            NDArray incoming = fullyMasked ? NDArray.Scalar(true) : np.ma.getmaskarray(value);
            if (prepared is { } maskKey)
            {
                NDArray typed = np.zeros(new Shape(incoming.Shape.dimensions, copy: false), _mask.dtype);
                NDRecordMask.CopyMaskFields(typed, typed.dtype, 0, incoming, incoming.dtype, 0);
                ScatterRecords(_mask, maskKey, selected, typed);
            }
            else
            {
                NDArray mask = _mask.__getitem__(index);
                NDRecordMask.CopyMaskFields(mask, mask.dtype, 0, incoming, incoming.dtype, 0);
            }
        }

        private NDArray MaskForAssignment(object value)
        {
            if (value is NDMaskedArray { _mask: not null })
                EnsureMask();
            return _mask;
        }

        private static NDArray GatherRecords(NDArray source, NDArray.PreparedIndex index, Shape selection)
        {
            NDArray records = NDArray.ForOverwrite(source.dtype, selection);
            RecordFieldTransfer.CopyIndexedRecords(source, records, index, scatter: false);
            return records;
        }

        private static void ScatterRecords(NDArray target, NDArray.PreparedIndex index, Shape selection, NDArray values)
        {
            NumSharpException.ThrowIfNotWriteable(target.Shape);
            NDArray source = PrepareRecordSource(target, values);
            NDArray assigned = NDArray.PrepareAssignedValue(source, selection.dimensions);
            NDArray broadcast = np.broadcast_to(assigned, new Shape(selection.dimensions, copy: false));
            RecordFieldTransfer.CopyIndexedRecords(target, broadcast, index, scatter: true);
        }

        private static NDArray PrepareRecordSource(NDArray target, NDArray values)
        {
            NDArray source = values;
            if (values.dtype != target.dtype)
            {
                if (NDRecordMask.IncompatibleField(values.dtype, target.dtype) is not null)
                    throw new TypeError($"Cannot cast array data from {values.dtype.ToString(true)} to {target.dtype.ToString(true)} according to the rule 'unsafe'");
                source = np.empty(new Shape(values.Shape.dimensions, copy: false), target.dtype);
                RecordFieldTransfer.CopyRecordFields(source, source.dtype, 0, values, values.dtype, 0,
                    matchNames: false, zeroMissing: false);
            }
            return np.may_share_memory(target, source) ? source.copy('K') : source;
        }

        /// <summary>Gets or sets a field or record selection.</summary>
        public new object this[params object[] indices]
        {
            get => __getitem__(indices.Length == 1 ? indices[0] : indices);
            set => __setitem__(indices.Length == 1 ? indices[0] : indices, value);
        }

        private NDMaskedArray ReadColumn(string name, bool forDisplay = false)
        {
            (DType dataType, int dataOffset) = dtype.fields[name];
            NDArray values;
            if (forDisplay && dataType.SubarrayLayout is null && !CanViewColumn(dataType))
            {
                DType native = dataType.isnative || dataType.RecordLayout is not null ? dataType : dataType.newbyteorder("=");
                values = np.empty(new Shape(Shape.dimensions, copy: false), native);
                RecordFieldTransfer.CopyRecordFields(values, native, 0, _data, dataType, dataOffset,
                    matchNames: false, zeroMissing: false);
            }
            else
                values = new NDArray(_data.Storage.GetFieldAliasDescr(dataType, dataOffset));
            NDArray flags;
            if (!forDisplay || _mask?.dtype.fields is not null)
            {
                (DType maskType, int maskOffset) = MaskField(name);
                flags = new NDArray(_mask.Storage.GetFieldAliasDescr(maskType, maskOffset)).MarkExplicitZeroDimArray();
            }
            else
                flags = _mask?.view();
            NDArray fill = _fill_value is null ? null : _fill_value[name];
            NDMaskedArray column = new(values, flags, fill);
            column._sharedmask = true;
            return column;
        }

        private (DType, int) MaskField(string name)
        {
            if (_mask.dtype.fields is not { } fields)
                throw new IndexError(_mask.ndim == 0
                    ? "invalid index to scalar variable."
                    : "only integers, slices (`:`), ellipsis (`...`), numpy.newaxis (`None`) and integer or boolean arrays are valid indices");
            if (!fields.TryGetValue(name, out (DType, int) field))
                throw new ValueError($"no field of name {name}");
            return field;
        }

        private bool CanViewColumn(DType type)
        {
            if (type.itemsize == 0 || (!type.isnative && type.Meta is not VoidDTypeMeta))
                return false;
            for (int axis = 0; axis < ndim; axis++)
                if (Shape.dimensions[axis] > 1 && Shape.strides[axis] * dtype.itemsize % type.itemsize != 0)
                    return false;
            return true;
        }

        /// <summary>Copies data and field masks into independent storage.</summary>
        public NDMaskedRecords copy()
        {
            using NDScope scope = NDScope.Open();
            NDMaskedRecords result = new(_data.copy(), _mask?.copy());
            return (NDMaskedRecords)MaskedArrayModule.Yield(scope, result);
        }

        /// <summary>Returns a view over the same data and masks.</summary>
        public new NDMaskedArray view(DType dtype = null, object fill_value = null)
        {
            using NDScope scope = NDScope.Open();
            NDMaskedArray viewed = base.view(dtype, fill_value);
            if (viewed.dtype.RecordLayout is null)
                return MaskedArrayModule.Yield(scope, viewed);
            NDMaskedRecords result = new(viewed._data, viewed._mask);
            return MaskedArrayModule.Yield(scope, result.UpdateFrom(viewed));
        }

        /// <summary>Prevents ordinary assignment from clearing existing masks.</summary>
        public new void harden_mask() => _hardmask = true;

        /// <summary>Allows ordinary assignment to clear existing masks.</summary>
        public new void soften_mask() => _hardmask = false;

        /// <summary>Formats record values with per-field masked markers.</summary>
        public string __str__()
        {
            using NDScope scope = NDScope.Open();
            ReadOnlySpan<StructuredDTypeLayout.Field> fields = DisplayFields();
            NDMaskedArray[] columns = new NDMaskedArray[fields.Length];
            for (int i = 0; i < columns.Length; i++)
                columns[i] = ReadColumn(fields[i].Name, forDisplay: true);
            StringBuilder output = new();
            if (size > 1)
            {
                output.Append('[');
                for (long row = 0; row < Shape.dimensions[0]; row++)
                {
                    if (row > 0)
                        output.Append(", ");
                    output.Append('(');
                    for (int col = 0; col < columns.Length; col++)
                    {
                        if (col > 0)
                            output.Append(',');
                        object item = columns[col][row];
                        output.Append(ReferenceEquals(item, np.ma.masked) ? "--" : NDPyObject.Str(item));
                    }
                    output.Append(')');
                }
                return output.Append(']').ToString();
            }
            output.Append('(');
            for (int i = 0; i < columns.Length; i++)
            {
                if (i > 0)
                    output.Append(", ");
                output.Append(ColumnString(columns[i]));
            }
            return output.Append(')').ToString();
        }

        /// <summary>Formats each named column and the record's fill values.</summary>
        public string __repr__()
        {
            using NDScope scope = NDScope.Open();
            ReadOnlySpan<StructuredDTypeLayout.Field> fields = DisplayFields();
            if (fields.Length == 0)
                throw new ValueError("max() iterable argument is empty");
            int width = 0;
            foreach (StructuredDTypeLayout.Field field in fields)
                width = Math.Max(width, PyRepr.CodePointLength(field.Name));
            width += 4;
            StringBuilder output = new("masked_records(\n");
            foreach (StructuredDTypeLayout.Field field in fields)
                output.Append(' ', width - PyRepr.CodePointLength(field.Name)).Append(field.Name).Append(" : ")
                    .Append(ColumnString(ReadColumn(field.Name, forDisplay: true))).Append('\n');
            _ = fill_value;
            output.Append(' ', Math.Max(0, width - 14)).Append("    fill_value : ")
                .Append(_fill_value.ToString()).Append("\n              )");
            return output.ToString();
        }

        private static string ColumnString(NDMaskedArray column)
            => column.ndim == 0 && column._mask is { dtype.RecordLayout: null } && (bool)column._mask
                ? "--" : column.ToString();

        private ReadOnlySpan<StructuredDTypeLayout.Field> DisplayFields()
            => (dtype.RecordLayout ?? throw new TypeError("'NoneType' object is not iterable")).Ordered;

        public override string ToString() => __str__();

        /// <summary>Converts fields to CLR values and replaces masked fields with the requested fill or null.</summary>
        public new object tolist(object fill_value = null) => base.tolist(fill_value);
    }
}
