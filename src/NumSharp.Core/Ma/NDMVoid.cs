using System;
using System.Collections.Generic;
using System.Text;
using NumSharp.Backends;
using NumSharp.Backends.Strings;
using NumSharp.Backends.Temporal;

namespace NumSharp
{
    /// <summary>A structured masked scalar with a mask for every field.</summary>
    public sealed class NDMVoid : NDMaskedArray
    {
        internal NDMVoid(NDArray data, NDArray mask, bool hardmask) : base(data, mask)
        {
            _hardmask = hardmask;
        }

        /// <summary>Returns the number of fields.</summary>
        public new long __len__() => dtype.RecordLayout.Ordered.Length;

        /// <summary>Gets a record field by index, name or title.</summary>
        public object __getitem__(object index)
        {
            string name = MaskedFieldName(index);
            using NDScope scope = NDScope.Open();
            NDArray data = _data[name];
            NDArray mask = _mask?[name];
            if (data.ndim > 0)
            {
                NDArray fill = _fill_value?[name];
                NDMaskedArray view = new(data, mask, fill);
                view._hardmask = _hardmask;
                return MaskedArrayModule.Yield(scope, view);
            }
            if (IsMaskedField(mask))
                return np.ma.masked;
            return scope.Returns(data);
        }

        /// <summary>Writes a field and updates its mask.</summary>
        public void __setitem__(object index, object value)
        {
            string name = MaskedFieldName(index);
            using NDScope scope = NDScope.Open();
            NDMaskedArray source = value as NDMaskedArray;
            _data.__setitem__(name, source is null ? value : source._data);

            NDArray mask = source?._mask;
            if (_mask is null)
            {
                if (mask is null)
                    return;
                _mask = MaskedArrayModule.Own(np.zeros(Shape.Scalar, NDRecordMask.MaskRecordType(dtype)));
            }
            (DType maskType, int offset) = _mask.dtype.fields[name];
            NDArray target = new(_mask.Storage.GetFieldAliasDescr(maskType, offset));
            if (_hardmask)
            {
                if (mask is not null)
                {
                    if (target.dtype.RecordLayout is null)
                        np.logical_or(target, mask, @out: target);
                    else
                    {
                        NDArray converted = np.zeros(new Shape(mask.Shape.dimensions, copy: false), target.dtype);
                        NDRecordMask.CopyMaskFields(converted, target.dtype, 0, mask, mask.dtype, 0);
                        NDRecordMask.OrPackedMask(target, converted);
                    }
                }
                return;
            }
            mask ??= np.zeros(Shape.Scalar, target.dtype);
            NDRecordMask.CopyMaskFields(target, target.dtype, 0, mask, mask.dtype, 0);
        }

        /// <summary>Iterates fields in descriptor order.</summary>
        public new IEnumerator<object> __iter__() => Fields().GetEnumerator();

        private IEnumerable<object> Fields()
        {
            for (int i = 0; i < dtype.RecordLayout.Ordered.Length; i++)
                yield return IteratorField(i);
        }

        private object IteratorField(int index)
        {
            string name = dtype.RecordLayout.Ordered[index].Name;
            using NDScope scope = NDScope.Open();
            NDArray mask = _mask?[name];
            return IsMaskedField(mask) ? np.ma.masked : (object)scope.Returns(_data[name]);
        }

        /// <summary>Returns the record with each masked field replaced by its fill.</summary>
        public new NDArray filled(object fill_value = null)
        {
            using NDScope scope = NDScope.Open();
            NDArray values = base.filled(fill_value);
            return scope.Returns(values[Array.Empty<object>()]);
        }

        /// <summary>Returns the record's field values, substituting null for masked fields.</summary>
        public object[] tolist()
        {
            object[] fields = new object[checked((int)__len__())];
            using NDScope scope = NDScope.Open();
            using IEnumerator<object> values = __iter__();
            for (int i = 0; values.MoveNext(); i++)
                fields[i] = values.Current is NDArray array ? array.item() : null;
            return fields;
        }

        /// <summary>Formats the record with masked fields displayed as the masked token.</summary>
        [NDAnchored]
        public unsafe string __str__()
        {
            if (_mask is null)
                return _data.ToString();
            StringBuilder result = new();
            string marker = np.ma.masked_print_option.display();
            AppendRecord(result, dtype, _data.Storage.Address + _data.Shape.offset * dtype.itemsize,
                _mask.dtype, _mask.Storage.Address + _mask.Shape.offset * _mask.dtypesize, marker);
            return result.ToString();
        }

        private static unsafe void AppendRecord(StringBuilder output, DType type, byte* data, DType maskType, byte* mask, string marker)
        {
            output.Append('(');
            ReadOnlySpan<StructuredDTypeLayout.Field> fields = type.RecordLayout.Ordered;
            ReadOnlySpan<StructuredDTypeLayout.Field> flags = maskType.RecordLayout.Ordered;
            for (int i = 0; i < fields.Length; i++)
            {
                if (i != 0)
                    output.Append(", ");
                AppendField(output, fields[i].DType, data + fields[i].Offset, flags[i].DType, mask + flags[i].Offset, marker);
            }
            if (fields.Length == 1)
                output.Append(',');
            output.Append(')');
        }

        private static unsafe void AppendField(StringBuilder output, DType type, byte* data, DType maskType, byte* mask, string marker)
        {
            if (type.SubarrayLayout is { } subarray)
                AppendSubarray(output, subarray.BaseType, ref data, maskType.SubarrayLayout.BaseType, ref mask, subarray.Dimensions, marker);
            else if (type.RecordLayout is not null)
                AppendRecord(output, type, data, maskType, mask, marker);
            else if (*mask != 0)
                output.Append(marker);
            else if (type.DatetimeMetadata is { } metadata)
                AppendTemporal(output, type, data, metadata);
            else
                output.Append(NDPyObject.Repr(type.Meta.getitem(type, data, null)));
        }

        private static unsafe void AppendTemporal(StringBuilder output, DType type, byte* data, DatetimeMetaData unit)
        {
            bool datetime = type.typecode == NPTypeCode.DateTime64;
            object item = type.Meta.getitem(type, data, null);
            long raw = datetime ? ((DateTime64Value)item).Ticks : ((TimeDelta64Value)item).Ticks;
            if (raw == long.MinValue || datetime && unit.@base == NPY_DATETIMEUNIT.NPY_FR_GENERIC)
            {
                output.Append("None");
                return;
            }
            if (unit.@base > NPY_DATETIMEUNIT.NPY_FR_us || !datetime && TemporalCalendar.IsCalendarUnit(unit.@base))
            {
                output.Append(raw);
                return;
            }
            long scaled = unchecked(raw * unit.num);
            const long usPerDay = 86_400_000_000L;
            Int128 days;
            long us;
            if (unit.@base <= NPY_DATETIMEUNIT.NPY_FR_D)
            {
                days = TemporalCalendar.ToDays(scaled, unit.@base);
                us = 0;
            }
            else
            {
                long dayUnits = (long)TemporalCalendar.UnitsPerDay(unit.@base);
                days = TemporalCalendar.FloorDivide(scaled, dayUnits);
                us = (long)(scaled - days * dayUnits) * (usPerDay / dayUnits);
            }
            if (datetime)
            {
                (Int128 year, int month, int day) = TemporalCalendar.DateFromDays(days);
                if (year < 1 || year > 9999)
                    output.Append(raw);
                else if (unit.@base <= NPY_DATETIMEUNIT.NPY_FR_D)
                    output.Append(FormattableString.Invariant($"datetime.date({year}, {month}, {day})"));
                else
                {
                    long seconds = us / 1_000_000;
                    output.Append(FormattableString.Invariant($"datetime.datetime({year}, {month}, {day}, {seconds / 3600}, {seconds / 60 % 60}"));
                    if (seconds % 60 != 0 || us % 1_000_000 != 0)
                        output.Append(FormattableString.Invariant($", {seconds % 60}"));
                    if (us % 1_000_000 != 0)
                        output.Append(FormattableString.Invariant($", {us % 1_000_000}"));
                    output.Append(')');
                }
                return;
            }
            if (days < -999_999_999 || days > 999_999_999)
            {
                output.Append(raw);
                return;
            }
            output.Append("datetime.timedelta(");
            if (days == 0 && us == 0)
                output.Append('0');
            if (days != 0)
                output.Append("days=").Append((long)days);
            if (us >= 1_000_000)
            {
                if (days != 0)
                    output.Append(", ");
                output.Append("seconds=").Append(us / 1_000_000);
            }
            if (us % 1_000_000 != 0)
            {
                if (days != 0 || us >= 1_000_000)
                    output.Append(", ");
                output.Append("microseconds=").Append(us % 1_000_000);
            }
            output.Append(')');
        }

        private static unsafe void AppendSubarray(StringBuilder output, DType type, ref byte* data, DType maskType,
            ref byte* mask, ReadOnlySpan<long> dimensions, string marker)
        {
            if (dimensions.Length == 0)
            {
                AppendField(output, type, data, maskType, mask, marker);
                data += type.itemsize;
                mask += maskType.itemsize;
                return;
            }
            output.Append('[');
            for (long i = 0; i < dimensions[0]; i++)
            {
                if (i != 0)
                    output.Append(", ");
                AppendSubarray(output, type, ref data, maskType, ref mask, dimensions[1..], marker);
            }
            output.Append(']');
        }

        /// <summary>Formats the scalar's values and masked field markers.</summary>
        public string __repr__() => __str__();

        public override string ToString() => __str__();

        private string MaskedFieldName(object index)
        {
            if (index is string name)
            {
                if (!dtype.fields.ContainsKey(name))
                    throw new ValueError($"no field of name {name}");
                return name;
            }
            if (index is not (int or long))
                throw new TypeError("record field indices must be integers or strings");
            long position = index is int integer ? integer : (long)index;
            ReadOnlySpan<StructuredDTypeLayout.Field> fields = dtype.RecordLayout.Ordered;
            if (position < 0)
                position += fields.Length;
            if ((ulong)position >= (ulong)fields.Length)
                throw new IndexError(FormattableString.Invariant($"invalid index ({position})"));
            return fields[(int)position].Name;
        }

        private static unsafe bool IsMaskedField(NDArray mask)
        {
            if (mask is null)
                return false;
            if (mask.dtype.RecordLayout is null)
                return (bool)mask;
            bool masked = new ReadOnlySpan<byte>(mask.Storage.Address + mask.Shape.offset * mask.dtypesize, mask.dtypesize)
                .ContainsAnyExcept((byte)0);
            GC.KeepAlive(mask);
            return masked;
        }
    }
}
