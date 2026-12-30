using System;
using System.Collections.Generic;
using System.Globalization;
using NumSharp.Backends;

namespace NumSharp
{
    public partial class MaskedArrayModule
    {
        /// <summary>Construction and field operations for NumPy masked record arrays.</summary>
        public MaskedRecordsModule mrecords { get; } = new();
    }

    /// <summary>The NumPy masked record array module.</summary>
    [ModuleName("np.ma.mrecords")]
    public sealed partial class MaskedRecordsModule
    {
        /// <summary>Constructs masked records from columns.</summary>
        public NDMaskedRecords fromarrays(IReadOnlyList<object> arraylist, DType dtype = null, Shape? shape = null,
            object formats = null, object names = null, IReadOnlyList<string> titles = null, bool aligned = false,
            string byteorder = null, object fill_value = null)
        {
            ArgumentNullException.ThrowIfNull(arraylist);
            using NDScope scope = NDScope.Open();
            NDMaskedArray[] columns = new NDMaskedArray[arraylist.Count];
            object[] data = new object[columns.Length];
            for (int i = 0; i < data.Length; i++)
            {
                columns[i] = arraylist[i] as NDMaskedArray ?? np.ma.array(arraylist[i]);
                data[i] = columns[i]._data;
            }
            NDRecArray records = np.rec.fromarrays(data, dtype, shape, formats, names, titles, aligned, byteorder);
            NDArray mask = np.ma.make_mask_none(new Shape(records.Shape.dimensions, copy: false), records.dtype);
            ReadOnlySpan<StructuredDTypeLayout.Field> fields = mask.dtype.RecordLayout.Ordered;
            for (int i = 0; i < columns.Length; i++)
            {
                NDMaskedArray column = columns[i];
                if (fields[i].DType.SubarrayLayout is null && column.ndim > 1 && column.Shape.dimensions[0] != 0 &&
                    column.size != column.Shape.dimensions[0])
                    throw new ValueError("setting an array element with a sequence.");
                NDArray source = column._mask;
                if (source is not null)
                    NDRecordMask.CopyMaskFields(mask, fields[i].DType, fields[i].Offset, source, source.dtype, 0);
            }
            return Finish(scope, records, mask, fill_value);
        }

        /// <summary>Constructs masked records from rows, optionally incorporating a field mask.</summary>
        public NDMaskedRecords fromrecords(object reclist, DType dtype = null, Shape? shape = null, object formats = null,
            object names = null, IReadOnlyList<string> titles = null, bool aligned = false, string byteorder = null,
            object fill_value = null, object mask = null)
        {
            using NDScope scope = NDScope.Open();
            NDMaskedArray source = reclist as NDMaskedArray;
            object input = source is null ? reclist : source.filled();
            dtype ??= (input as NDArray)?.dtype;
            NDRecArray records = np.rec.fromrecords(input, dtype, shape, formats, names, titles, aligned, byteorder);
            NDArray recordMask = np.ma.make_mask_none(new Shape(records.Shape.dimensions, copy: false), records.dtype);
            NDMaskedRecords result = new(records, recordMask);
            if (mask is not null && !ReferenceEquals(mask, np.ma.nomask))
            {
                NDArray values = NDArray.asanyarray(mask, null, 'K');
                if (values.ndim == 2 && values.dtype.RecordLayout is null)
                    values = np.lib.recfunctions.unstructured_to_structured(values, recordMask.dtype, copy: true);
                result.__setmask__(values);
            }
            if (source?._mask is { } inherited)
                NDRecordMask.CopyMaskFields(recordMask, recordMask.dtype, 0, inherited, inherited.dtype, 0);
            if (fill_value is not null)
                result.fill_value = fill_value;
            return (NDMaskedRecords)MaskedArrayModule.Yield(scope, result);
        }

        /// <summary>Constructs a masked record array over an optional external record buffer.</summary>
        public NDMaskedRecords MaskedRecords(Shape shape, DType dtype = null, object buf = null, long offset = 0,
            long[] strides = null, object formats = null, object names = null, IReadOnlyList<string> titles = null,
            string byteorder = null, bool aligned = false, object mask = null, bool hard_mask = false, object fill_value = null,
            bool keep_mask = true, bool copy = false)
        {
            using NDScope scope = NDScope.Open();
            DType descriptor = dtype ?? new np.rec.format_parser(formats, names, titles, aligned, byteorder).dtype;
            NDArray raw = np.ndarray(shape, descriptor, buf, offset, strides);
            NDRecArray data = new(raw.Storage);
            NDArray input = mask is null || ReferenceEquals(mask, np.ma.nomask) || mask is Array { Length: 0 }
                ? null : NDArray.asanyarray(mask, null, 'K', copy);
            NDMaskedArray prepared = np.ma.masked_array(data, input, keep_mask: keep_mask);
            NDMaskedRecords records = new(prepared._data, prepared._mask);
            return (NDMaskedRecords)MaskedArrayModule.Yield(scope, records.UpdateFrom(prepared));
        }

        /// <summary>Copies a masked record array with one additional field.</summary>
        public NDMaskedRecords addfield(NDMaskedRecords mrecord, object newfield, string newfieldname = null)
        {
            ArgumentNullException.ThrowIfNull(mrecord);
            using NDScope scope = NDScope.Open();
            NDMaskedArray extra = np.ma.array(newfield);
            DType input = mrecord.dtype;
            ReadOnlySpan<StructuredDTypeLayout.Field> fields = input.RecordLayout.Ordered;
            string name = newfieldname is null or "_data" or "_mask" or "_fieldmask" or "dtype"
                ? "f" + fields.Length.ToString(CultureInfo.InvariantCulture) : newfieldname;

            DTypeField[] members = new DTypeField[fields.Length + 1];
            for (int i = 0; i < fields.Length; i++)
                members[i] = new DTypeField(fields[i].Name, fields[i].DType, fields[i].Offset, fields[i].Title);
            members[^1] = new DTypeField(name, extra.dtype, input.itemsize);
            DType output = np.dtype(members);
            Shape extent = new(mrecord.Shape.dimensions, copy: false);
            NDRecArray data = new(output, extent);
            RecordFieldTransfer.CopyRecordFields(data, input, 0, mrecord._data, input, 0, matchNames: false, zeroMissing: false);
            Shape.AssignmentBroadcastStrides(extent.dimensions, extra.Shape.dimensions, extra.Shape.strides, "input array",
                stripLeadingUnitAxes: true);
            RecordFieldTransfer.CopyRecordFields(data, extra.dtype, input.itemsize, extra._data, extra.dtype, 0,
                matchNames: false, zeroMissing: false);
            NDArray mask = np.ma.make_mask_none(extent, output);
            NDArray originalMask = mrecord._mask;
            NDRecordMask.CopyMaskFields(mask, originalMask.dtype, 0, originalMask, originalMask.dtype, 0);
            (DType maskType, int offset) = mask.dtype.fields[name];
            if (extra._mask is { } extraMask)
                NDRecordMask.CopyMaskFields(mask, maskType, offset, extraMask, extraMask.dtype, 0);
            return Finish(scope, data, mask, null);
        }

        private static NDMaskedRecords Finish(NDScope scope, NDArray data, NDArray mask, object fill)
        {
            NDMaskedRecords result = new(data, mask);
            if (fill is not null)
                result.fill_value = fill;
            return (NDMaskedRecords)MaskedArrayModule.Yield(scope, result);
        }
    }
}
