using System;
using System.Collections.Generic;
using System.Numerics;
using System.Threading;
using NumSharp.Backends;
using NumSharp.Backends.Strings;
using NumSharp.Backends.Temporal;
using NumSharp.Interop;

namespace NumSharp
{
    public partial class NDMaskedArray : IDLPackProvider
    {
        private const ArrayFlags IndependentFlags = ArrayFlags.ALIGNED | ArrayFlags.WRITEABLE;
        private readonly ArrayFlags _initialDataFlags;
        private NDArray _flagView;

        private NDArray FlagAwareData
        {
            get
            {
                NDArray independent = Volatile.Read(ref _flagView);
                if (independent is not null)
                    return independent;
                if (IsPlainArrayWrapper || (_dataOwner.Shape.Flags & IndependentFlags) == _initialDataFlags)
                    return _dataOwner;
                return PublishFlagView(CreateFlagView());
            }
        }

        private NDArray CreateFlagView()
        {
            ObjectDisposedException.ThrowIf(_dataOwner.IsDisposed, _dataOwner);
            UnmanagedStorage storage = _dataOwner.Storage.Alias();
            storage.WriteProtected = _dataOwner.Storage.WriteProtected;
            storage.SetShapeUnsafe(storage.Shape.WithFlags(flagsToSet: _initialDataFlags,
                flagsToClear: IndependentFlags & ~_initialDataFlags));
            return _dataOwner.WrapStorageView(storage, subok: false).MarkExplicitZeroDimArray();
        }

        private NDArray PublishFlagView(NDArray alias)
        {
            NDArray existing = Interlocked.CompareExchange(ref _flagView, MaskedArrayModule.Own(alias), null);
            if (existing is null)
                return alias;
            alias.Dispose();
            return existing;
        }

        /// <summary>The MaskedArray operand priority used by NumPy.</summary>
        public int __array_priority__ => 15;

        /// <summary>The length of the first axis.</summary>
        public long __len__() => _data.__len__();

        /// <summary>The truth value of the sole stored element.</summary>
        public bool __bool__()
            => size != 1 ? (bool)_data : typecode switch
            {
                NPTypeCode.DateTime64 or NPTypeCode.TimeDelta64 => ReadTemporalTicks() != 0,
                NPTypeCode.Void => NDRecordMask.RecordItemTruth(_data),
                _ => (bool)_data,
            };

        /// <summary>Converts a single unmasked element to a Python integer.</summary>
        public BigInteger __int__()
        {
            if (IsMaskedScalarConversion())
                throw new MaskError("Cannot convert masked element to a Python int.");
            if (typecode == NPTypeCode.Void)
            {
                if (dtype.RecordLayout is not null)
                    throw new TypeError("int() argument must be a string, a bytes-like object or a real number, not 'tuple'");
                return PythonInt.ParseBytes((byte[])_data.item(), 10);
            }
            return dtype.Meta is DatetimeDTypeMeta ? ConvertTemporalItem(floating: false) : _data.IntFromElement();
        }

        /// <summary>Converts a single element to double, returning NaN for a masked element.</summary>
        public unsafe double __float__()
        {
            if (IsMaskedScalarConversion())
                return double.NaN;
            if (typecode == NPTypeCode.Void)
            {
                if (dtype.RecordLayout is not null)
                    throw new TypeError("float() argument must be a string or a real number, not 'tuple'");
                double parsed;
                NDTextParse.ParseObject((byte[])_data.item(), NPTypeCode.Double, (byte*)&parsed);
                return parsed;
            }
            return dtype.Meta is DatetimeDTypeMeta ? ConvertTemporalItem(floating: true) : _data.FloatFromElement();
        }

        /// <summary>Converts the stored zero-dimensional value to complex.</summary>
        public Complex __complex__()
        {
            if (ndim == 0 && dtype.Meta is DatetimeDTypeMeta or VoidDTypeMeta)
                throw new TypeError($"Unable to convert {dtype.ToString(true)} to complex");
            return (Complex)_data;
        }

        private long ReadTemporalTicks() => dtype.kind == 'M' ? _data.GetAtIndex<DateTime64Value>(0).Ticks
            : _data.GetAtIndex<TimeDelta64Value>(0).Ticks;

        private long ConvertTemporalItem(bool floating)
        {
            long ticks = ReadTemporalTicks();
            DatetimeMetaData units = dtype.DatetimeMetadata.Value;
            NPY_DATETIMEUNIT unit = units.@base;
            bool date = dtype.kind == 'M';
            string type;
            if (ticks == TemporalCalendar.NaT || (date && units.IsGeneric))
                type = "NoneType";
            else if (unit > NPY_DATETIMEUNIT.NPY_FR_us || (!date && TemporalCalendar.IsCalendarUnit(unit)))
                return ticks;
            else
            {
                Int128 days = TemporalCalendar.ToDays(unchecked(ticks * units.num), unit);
                if (date)
                {
                    (Int128 year, _, _) = TemporalCalendar.DateFromDays(days);
                    if (year < 1 || year > 9999)
                        return ticks;
                    type = unit > NPY_DATETIMEUNIT.NPY_FR_D ? "datetime.datetime" : "datetime.date";
                }
                else
                {
                    if (days < -999999999 || days > 999999999)
                        return ticks;
                    type = "datetime.timedelta";
                }
            }
            throw new TypeError(floating ? $"float() argument must be a string or a real number, not '{type}'"
                : $"int() argument must be a string, a bytes-like object or a real number, not '{type}'");
        }

        /// <summary>Returns the stored zero-dimensional integer as an index.</summary>
        public BigInteger __index__()
        {
            if (ndim != 0 || dtype.kind is not ('i' or 'u'))
                throw new TypeError("only integer scalar arrays can be converted to a scalar index");
            return _data.__index__();
        }

        private bool IsMaskedScalarConversion()
        {
            if (size > 1)
                throw new TypeError("Only length-1 arrays can be converted to Python scalars");
            if (_mask is not null)
                return _mask.size == 1 && _mask.dtype.RecordLayout is not null ? NDRecordMask.RecordItemTruth(_mask) : (bool)_mask;
            if (size == 0)
                throw new ValueError("can only convert an array of size 1 to a Python scalar");
            return false;
        }

        /// <summary>Tests membership among unmasked elements.</summary>
        public bool __contains__(object value)
        {
            if (ReferenceEquals(value, np.ma.masked))
            {
                if (_mask?.dtype.RecordLayout is not null)
                    throw new ValueError($"Incompatible dtypes 'bool'<>'{_mask.dtype}'");
                if (dtype.Meta is VoidDTypeMeta)
                    throw new TypeError("Cannot compare structured or void to non-void arrays.");
                return ndim != 0 && _mask is not null && np.any(_mask);
            }
            if (_mask is null && value is not NDMaskedArray)
                return _data.__contains__(value);
            using NDScope scope = NDScope.Open();
            object equal = __eq__(value);
            if (equal is NDMaskedArray compared)
                return np.any(compared._data);
            return equal is NDArray scalar ? (bool)scalar : equal is bool truth && truth;
        }

        /// <summary>Iterates over the first axis, preserving masked elements and slices.</summary>
        public IEnumerator<object> __iter__()
        {
            if (ndim == 0)
                throw new TypeError("iteration over a 0-d array");
            return AxisItems().GetEnumerator();
        }

        private IEnumerable<object> AxisItems()
        {
            long length = Shape.dimensions[0];
            NDMaskedRecords records = this as NDMaskedRecords;
            for (long i = 0; i < length; i++)
                yield return records is null ? this[i] : records.__getitem__(i);
        }

        /// <summary>Gets the current flags and exposes setters on this masked view.</summary>
        public NDArrayFlags flags => new(this);

        /// <summary>Sets memory flags on this masked array's data view.</summary>
        public void setflags(bool? write = null, bool? align = null, bool? uic = null)
        {
            NDArray data = _data;
            ObjectDisposedException.ThrowIf(data.IsDisposed, data);
            if (!ReferenceEquals(data, _dataOwner) || IsPlainArrayWrapper || ProtocolOwnsData || (write is null && align is null && uic != true))
            {
                data.setflags(write, align, uic);
                return;
            }

            // A masked view has its own flags. Defer its extra array header until mutation.
            NDArray alias = CreateFlagView();
            try
            {
                alias.setflags(write, align, uic);
            }
            catch
            {
                alias.Dispose();
                throw;
            }
            NDArray published = PublishFlagView(alias);
            if (!ReferenceEquals(published, alias))
                published.setflags(write, align, uic);
        }

        /// <summary>Returns the real component with the corresponding mask.</summary>
        public NDMaskedArray GetReal() => real;

        /// <summary>Returns the imaginary component with the corresponding mask.</summary>
        public NDMaskedArray GetImag() => imag;

        /// <summary>Sets the mask, preserving previously masked elements when the mask is hard.</summary>
        public void __setmask__(object mask, bool copy = false) => MaskedArrayModule.SetContainerMask(this, mask, copy);

        /// <summary>Exports the underlying data to DLPack.</summary>
        public DLPackCapsule __dlpack__(int? stream = null, (int major, int minor)? max_version = null,
            (int device_type, int device_id)? dl_device = null, bool? copy = null)
            => _data.__dlpack__(stream, max_version, dl_device, copy);

        /// <summary>Returns the device of the underlying data.</summary>
        public (int device_type, int device_id) __dlpack_device__() => _data.__dlpack_device__();
    }

    public partial class MaskedArrayModule
    {
        internal static void SetContainerMask(NDMaskedArray target, object value, bool copy)
        {
            using NDScope scope = NDScope.Open();
            NDArray mask = ReferenceEquals(value, np.ma.nomask) ? null
                : value is null ? NDArray.Scalar(false)
                : ReferenceEquals(value, np.ma.masked) ? NDArray.Scalar(true)
                : value is NDMaskedArray masked ? masked._data
                : NDArray.asanyarray(value, null, 'K');
            if (target.dtype.RecordLayout is null)
            {
                if (target.hardmask && (mask is not null || target._mask is not null))
                {
                    target._mask ??= Own(np.zeros(new Shape(target.Shape.dimensions, copy: false), DType.Boolean));
                    if (value is null)
                        throw new UFuncOutputCastingError("bitwise_or", 1, "same_kind", PyDescrPlaceholder.ObjectDescr, DType.Boolean, 0);
                    np.bitwise_or(target._mask, mask ?? np.ma.nomask, @out: target._mask);
                    return;
                }
                SetMaskLikeNumPy(target, mask);
                return;
            }

            if (target._mask is null)
            {
                if (mask is null)
                    return;
                target._mask = Own(np.zeros(new Shape(target.Shape.dimensions, copy: false), NDRecordMask.MaskRecordType(target.dtype)));
            }

            DType descriptor = target._mask.dtype;
            if (mask is null)
                mask = np.zeros(Shape.Scalar, descriptor);
            else if (mask.dtype != descriptor)
            {
                if (NDRecordMask.IncompatibleField(mask.dtype, descriptor) is { } incompatible)
                {
                    if (mask.ndim == 0)
                        throw new TypeError($"Cannot cast scalar from {mask.dtype.ToString(true)} to {descriptor.ToString(true)} according to the rule 'unsafe'");
                    if (mask.dtype.RecordLayout?.Ordered.Length == descriptor.RecordLayout?.Ordered.Length)
                        throw new TypeError($"Cannot cast array data from {mask.dtype.ToString(true)} to {incompatible.ToString(true)}.");
                    mask = NDRecordMask.RecordTruth(mask);
                }
                NDArray converted = np.zeros(new Shape(mask.Shape.dimensions, copy: false), descriptor);
                NDRecordMask.CopyMaskFields(converted, descriptor, 0, mask, mask.dtype, 0);
                mask = converted;
            }
            else if (copy)
                mask = mask.copy();

            if (target.hardmask)
                SetHardRecordMask(target._mask, mask);
            else
                FlatAssign(target._mask, mask);
        }

        private static void SetHardRecordMask(NDArray target, NDArray source)
        {
            ReadOnlySpan<StructuredDTypeLayout.Field> fields = target.dtype.RecordLayout.Ordered;
            bool packed = true;
            foreach (StructuredDTypeLayout.Field field in fields)
                packed &= field.DType == DType.Boolean;
            if (packed)
            {
                if (fields.Length > 0)
                    NDRecordMask.OrPackedMask(target, source);
                return;
            }

            // NumPy applies each field's ufunc separately, so writes before a
            // nested-record or incompatible-shape refusal remain visible.
            foreach (StructuredDTypeLayout.Field field in fields)
            {
                DType element = field.DType;
                while (element.SubarrayLayout is { } subarray)
                    element = subarray.BaseType;
                if (element.RecordLayout is not null)
                    throw NDStringUfuncs.NotSupportedForInputTypes("bitwise_or");
                using NDArray into = new(target.Storage.GetFieldAliasDescr(field.DType, field.Offset));
                using NDArray from = new(source.Storage.GetFieldAliasDescr(field.DType, field.Offset));
                np.bitwise_or(into, from, @out: into);
            }
        }
    }
}
