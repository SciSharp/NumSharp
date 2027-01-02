using System;
using NumSharp.Backends;
using NumSharp.Backends.Iteration;

namespace NumSharp
{
    public partial class NDMaskedArray
    {
        /// <summary>Finalizes the mask and fill on this array using the supplied template.</summary>
        public virtual void __array_finalize__(object obj)
        {
            using NDScope scope = NDScope.Open();
            ObjectDisposedException.ThrowIf(_dataOwner.IsDisposed, this);
            NDMaskedArray masked = obj as NDMaskedArray;
            NDArray source = masked?._dataOwner ?? obj as NDArray;
            ValidateFinalizeSource(source, masked);

            UpdateFinalizeAttributes(masked);
            _mask = MaskedArrayModule.Own(FinalizeMask(source, masked?._mask));

            DType targetType = _dataOwner.dtype;
            if (_fill_value is not null && ReferenceEquals(_fill_value, masked?._fill_value))
                _fill_value = MaskedArrayModule.Own(MaskedArrayModule.StoreFill(_fill_value, targetType));
            else if (_fill_value is null && targetType.RecordLayout is not null)
                _fill_value = MaskedArrayModule.Own(MaskedArrayModule.DefaultFill(targetType));
        }

        private protected static void ValidateFinalizeSource(NDArray data, NDMaskedArray masked)
        {
            if (data is not null)
                ObjectDisposedException.ThrowIf(data.IsDisposed, data);
            if (masked?._mask is { } mask)
                ObjectDisposedException.ThrowIf(mask.IsDisposed, mask);
            if (masked?._fill_value is { } fill)
                ObjectDisposedException.ThrowIf(fill.IsDisposed, fill);
        }

        [NDScopedCovered]
        internal void UpdateFinalizeAttributes(NDMaskedArray source)
        {
            _hardmask = source?._hardmask ?? false;
            _sharedmask = source?._sharedmask ?? false;
            NDArray fill = source?._fill_value;
            DType targetType = _dataOwner.dtype;
            _fill_value = fill is null || source._dataOwner.dtype == targetType ? fill
                : MaskedArrayModule.Own(ConvertFinalizeFill(fill, targetType));
        }

        internal static NDArray ConvertFinalizeFill(NDArray fill, DType targetType)
        {
            // NumPy's unsafe cast to a scalar dtype unwraps a record with a single field.
            if (targetType.RecordLayout is null && fill.dtype.RecordLayout is not null)
            {
                int offset = 0;
                DType sourceType = fill.dtype;
                while (true)
                {
                    if (sourceType.RecordLayout is { } layout)
                    {
                        if (layout.Ordered.Length != 1)
                            return null;
                        StructuredDTypeLayout.Field field = layout.Ordered[0];
                        offset += field.Offset;
                        sourceType = field.DType;
                    }
                    else if (sourceType.SubarrayLayout is { } subarray)
                    {
                        if (subarray.Count == 0)
                            return np.zeros(new Shape(fill.Shape.dimensions, copy: false), targetType);
                        sourceType = subarray.BaseType;
                    }
                    else
                        break;
                }
                DType native = sourceType.isnative ? sourceType : sourceType.newbyteorder("=");
                NDArray value = np.empty(new Shape(fill.Shape.dimensions, copy: false), native);
                RecordFieldTransfer.CopyRecordFields(value, native, 0, fill, sourceType, offset,
                    matchNames: false, zeroMissing: false, namedFieldsFirst: true);
                fill = value;
            }

            try
            {
                return MaskedArrayModule.CheckFillValueOrDefault(fill, targetType);
            }
            catch (InvalidCastException)
            {
                return null;
            }
        }

        private unsafe NDArray FinalizeMask(NDArray source, NDArray mask)
        {
            if (source is null)
                return null;

            if (mask is null && source.dtype.RecordLayout is not null)
                mask = np.zeros(new Shape(source.Shape.dimensions, copy: false), NDRecordMask.MaskRecordType(source.dtype));
            if (mask is null)
                return null;

            // NumPy uses equality of the first data address rather than overlap of the full extents.
            // This is also why an offset view receives a copy even though it shares the source buffer.
            Shape targetShape = _dataOwner.Shape;
            if (source.Storage.DataAddress != _dataOwner.Storage.DataAddress)
            {
                DType maskType = source.dtype == _dataOwner.dtype ? mask.dtype : NDRecordMask.MaskRecordType(_dataOwner.dtype);
                char order = targetShape.IsContiguous ? 'C' : targetShape.IsFContiguous ? 'F' : 'K';
                mask = CopyFinalizeMask(mask, maskType, order);
            }

            return mask.size == targetShape.size ? mask.reshape(new Shape(targetShape.dimensions, copy: false)) : null;
        }

        private static NDArray CopyFinalizeMask(NDArray mask, DType targetType, char order)
        {
            DType sourceType = mask.dtype;
            if (sourceType == targetType)
                return mask.copy(order);
            if (!MaskedArrayModule.CanCastMaskLayout(sourceType, targetType))
                throw DTypeCasting.InvalidCastError(sourceType, targetType, NPY_CASTING.NPY_UNSAFE_CASTING, scalar: mask.ndim == 0);

            NDArray result = np.empty_like(mask, targetType, order);
            RecordFieldTransfer.CopyRecordFields(result, targetType, 0, mask, sourceType, 0,
                matchNames: false, zeroMissing: false, namedFieldsFirst: true);
            return result;
        }
    }
}
