using System;
using NumSharp.Backends;

namespace NumSharp
{
    public sealed partial class NDMaskedRecords
    {
        /// <summary>The unmasked record-array base type.</summary>
        public override Type baseclass => typeof(NDRecArray);

        /// <summary>A view of the underlying record array, including masked values.</summary>
        public override NDRecArray data => new NDRecArray(_data.Storage.Alias());

        /// <summary>A view of the real record values with a copy of the field masks.</summary>
        public override NDMaskedRecords real => new NDMaskedRecords(data, _mask?.copy());

        /// <summary>Zero-valued record fields with a copy of the field masks.</summary>
        public override NDMaskedRecords imag => new NDMaskedRecords(NDArray.ImaginaryZeros(_data), _mask?.copy());

        /// <summary>Whether every field of each record is masked.</summary>
        public override NDArray recordmask => _mask?.dtype.RecordLayout is not null ? ReduceRecordMask(_mask) : mask;

        [NDAnchored]
        private static unsafe NDArray ReduceRecordMask(NDArray fieldMask)
        {
            Shape input = fieldMask.Shape;
            if (input.size == 0)
            {
                // NumPy reduces the last existing axis after flattening an empty record list.
                if (input.NDim <= 1)
                    return NDArray.Scalar(true);
                Shape emptyReduction = new Shape(input.dimensions[..^1], copy: false);
                return np.ones(emptyReduction, DType.Boolean);
            }

            Shape shape = input.NDim == 0 ? Shape.Vector(1) : new Shape(input.dimensions, copy: false);
            NDArray result = NDArray.ForOverwrite(DType.Boolean, shape);
            DType descriptor = fieldMask.dtype;
            if (descriptor.itemsize == 0)
            {
                result.fill(true);
                return result;
            }
            UnmanagedStorage.RawArrayAssignArray(result.Storage, fieldMask.Storage, null, (pointers, strides, count, _) =>
            {
                byte* source = (byte*)pointers[0];
                bool* destination = (bool*)pointers[1];
                for (long i = 0; i < count; i++)
                {
                    *destination = AllMaskFields(descriptor, source);
                    source += strides[0];
                    destination = (bool*)((byte*)destination + strides[1]);
                }
            });
            return result;
        }

        private static unsafe bool AllMaskFields(DType dtype, byte* data)
        {
            if (dtype.RecordLayout is { } record)
            {
                foreach (StructuredDTypeLayout.Field field in record.Ordered)
                    if (!AllMaskFields(field.DType, data + field.Offset))
                        return false;
                return true;
            }
            if (dtype.SubarrayLayout is { } subarray)
            {
                DType element = subarray.BaseType;
                if (element == DType.Boolean)
                    return !new ReadOnlySpan<byte>(data, dtype.itemsize).Contains((byte)0);
                for (long i = 0; i < subarray.Count; i++)
                    if (!AllMaskFields(element, data + i * element.itemsize))
                        return false;
                return true;
            }
            return dtype == DType.Boolean ? *data != 0 : dtype.Meta.nonzero(dtype, data);
        }
    }
}
