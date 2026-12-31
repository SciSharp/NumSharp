using System;
using NumSharp.Backends;

namespace NumSharp
{
    public partial class MaskedArrayModule
    {
        private static NDArray ConvertRecordToBooleanMask(NDArray raw)
        {
            if (CanCastMaskLayout(raw.dtype, DType.Boolean))
            {
                NDArray converted = np.empty_like(raw, dtype: DType.Boolean);
                RecordFieldTransfer.CopyRecordFields(converted, DType.Boolean, 0, raw, raw.dtype, 0,
                    matchNames: false, zeroMissing: false, namedFieldsFirst: true);
                return converted;
            }

            // NumPy retries a failed mask cast with one tuple per input item. A Boolean dtype has zero fields.
            long rows = RecordMaskItemCount(raw);
            return np.empty(rows == 0 ? Shape.Vector(0) : new Shape(rows, 0), DType.Boolean);
        }

        private static NDArray FitConvertedRecordMask(NDArray converted, NDArray data, out bool sameShape)
        {
            sameShape = CheckMaskFitsData(converted, data);
            if (sameShape)
                return converted;
            return ReshapeConvertedMask(converted, data);
        }

        private static NDArray ReshapeConvertedMask(NDArray converted, NDArray data)
        {
            if (converted.size == 1)
                return np.resize(converted, DimsOf(data));
            NDArray view = converted.reshape(data.Shape.dimensions);
            if (view.size == 0)
            {
                // NumPy's reshape views skip the zero extent when computing the surrounding strides.
                Shape shape = view.Shape;
                int size = view.Storage.UsesByteStrides ? view.dtypesize : 1;
                long[] strides = Shape.FillByteStrides(shape.dimensions, size, fortran: false);
                Shape layout = new(shape.dimensions, strides, shape.offset, shape.bufferSize);
                layout = layout.WithFlags(flagsToClear: (ArrayFlags.WRITEABLE | ArrayFlags.ALIGNED) & ~shape.Flags);
                view.Storage.SetShapeUnsafe(layout);
            }
            return view;
        }

        private static long RecordMaskItemCount(NDArray raw)
        {
            if (raw.ndim != 0)
                return raw.Shape.dimensions[0];
            if (raw.IsStructuredScalar)
                return raw.dtype.RecordLayout.Ordered.Length;
            throw new TypeError("iteration over a 0-d array");
        }

        private static NDArray ConvertRecordMaskItems(NDArray raw, DType descriptor)
        {
            long count = RecordMaskItemCount(raw);
            NDArray converted = np.zeros(Shape.Vector(count), descriptor);
            if (count == 0)
                return converted;

            // A void scalar iterates over its fields. An ndarray iterates along axis zero and leaves the trailing axes
            // on each item. Repeat each item once per destination field, as MaskedArray.__new__ does on the fallback.
            if (raw.IsStructuredScalar)
            {
                ReadOnlySpan<StructuredDTypeLayout.Field> fields = raw.dtype.RecordLayout.Ordered;
                for (int i = 0; i < fields.Length; i++)
                {
                    StructuredDTypeLayout.Field field = fields[i];
                    using NDArray fieldValue = new(raw.Storage.GetFieldAliasDescr(field.DType, field.Offset));
                    using NDArray row = converted[i];
                    CopyRecordMaskItems(row, fieldValue);
                }
            }
            else
                CopyRecordMaskItems(converted, raw);
            return converted;
        }

        private static void CopyRecordMaskItems(NDArray converted, NDArray raw)
        {
            // The normal fallback item is a single record or a size-one array. Derive its Boolean truth values once
            // when a Boolean field needs them. Nested outputs still use the dtype's positional field transfer.
            long itemCount = converted.size;
            long itemWidth = raw.size / itemCount;
            NDArray values = raw.ndim == 1 || raw.ndim == 0 || itemWidth != 1 ? raw : raw.reshape(converted.Shape.dimensions);
            NDArray truth = null;
            foreach (StructuredDTypeLayout.Field field in converted.dtype.RecordLayout.Ordered)
            {
                DType target = field.DType;
                NDArray source = values;
                if (target.SubarrayLayout is null && itemWidth != 1)
                    throw new ValueError("setting an array element with a sequence.");
                if (target == DType.Boolean)
                {
                    if (values.dtype.RecordLayout is not null)
                    {
                        truth ??= NDRecordMask.RecordTruth(values);
                        source = truth;
                    }
                }
                else
                {
                    DType castTarget = target.SubarrayLayout?.BaseType ?? target;
                    if (!CanCastMaskLayout(values.dtype, castTarget))
                    {
                        string rule = raw.ndim > converted.ndim && target.SubarrayLayout is not null
                            ? " according to the rule 'unsafe'" : ".";
                        throw new TypeError($"Cannot cast array data from {values.dtype.ToString(true)} to {castTarget.ToString(true)}{rule}");
                    }
                    if (itemWidth != 1)
                    {
                        using NDArray destination = new(converted.Storage.GetFieldAliasDescr(target, field.Offset));
                        int outerRank = converted.ndim;
                        Shape.AssignmentBroadcastStrides(destination.Shape.dimensions[outerRank..],
                            values.Shape.dimensions[outerRank..], values.Shape.strides[outerRank..],
                            "input array", stripLeadingUnitAxes: true);
                        RecordFieldTransfer.CopyRecordFields(destination, destination.dtype, 0, values, values.dtype, 0,
                            matchNames: false, zeroMissing: false, namedFieldsFirst: true);
                        continue;
                    }
                }
                if (target.SubarrayLayout is not null)
                    RecordFieldTransfer.BroadcastIntoSubarrayField(converted, target, field.Offset, source, source.dtype, 0,
                        namedFieldsFirst: true);
                else
                    RecordFieldTransfer.CopyRecordFields(converted, target, field.Offset, source, source.dtype, 0,
                        matchNames: false, zeroMissing: false, namedFieldsFirst: true);
            }
        }

        internal static bool CanCastMaskLayout(DType source, DType target)
        {
            // NumPy's void cast resolves named fields before it examines unnamed subarrays.
            StructuredDTypeLayout input = source.RecordLayout;
            if (target.RecordLayout is { } output)
            {
                if (input is not null && input.Ordered.Length != output.Ordered.Length)
                    return false;
                for (int i = 0; i < output.Ordered.Length; i++)
                    if (!CanCastMaskLayout(input?.Ordered[i].DType ?? source, output.Ordered[i].DType))
                        return false;
            }
            else if (input is not null)
                return input.Ordered.Length == 1 && CanCastMaskLayout(input.Ordered[0].DType, target);
            else if (source.SubarrayLayout is not null || target.SubarrayLayout is not null)
                return CanCastMaskLayout(source.SubarrayLayout?.BaseType ?? source, target.SubarrayLayout?.BaseType ?? target);
            return true;
        }

    }
}
