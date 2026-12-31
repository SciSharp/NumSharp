using System;
using System.Runtime.CompilerServices;
using NumSharp.Backends;
using static NumSharp.Backends.RecordFieldTransfer;

namespace NumSharp
{
    internal static class NDRecordMask
    {
        internal static void CheckListIndexing(NDArray mask)
        {
            if (mask.dtype.RecordLayout is not { } record)
                return;
            // NumPy first boxes each field into an object slot and then indexes that field by its mask.
            // A structured field is an invalid index dtype. A boolean subarray index has too many axes.
            foreach (StructuredDTypeLayout.Field field in record.Ordered)
            {
                int indexed = mask.ndim;
                DType indexType = field.DType;
                while (indexType.SubarrayLayout is { } subarray)
                {
                    indexed += subarray.Dimensions.Length;
                    indexType = subarray.BaseType;
                }
                if (indexType.RecordLayout is not null)
                    throw new IndexError("arrays used as indices must be of integer (or boolean) type");
                if (indexed != mask.ndim)
                    throw new IndexError(FormattableString.Invariant(
                        $"too many indices for array: array is {mask.ndim}-dimensional, but {indexed} were indexed"));
            }
        }

        internal static DType MaskRecordType(DType dtype)
        {
            if (dtype.SubarrayLayout is { } subarray)
                return DTypeRegistry.Void.Subarray(MaskRecordType(subarray.BaseType), subarray.Dimensions);
            if (dtype.RecordLayout is not { } layout)
                return DType.Boolean;
            ReadOnlySpan<StructuredDTypeLayout.Field> fields = layout.Ordered;
            DTypeField[] mask = new DTypeField[fields.Length];
            for (int i = 0; i < fields.Length; i++)
                mask[i] = new DTypeField(fields[i].Name, MaskRecordType(fields[i].DType), title: fields[i].Title);
            return np.dtype(mask);
        }

        internal static void CopyMaskFields(NDArray result, DType resultType, int offset, NDArray mask, DType maskType, int maskOffset)
        {
            NumSharpException.ThrowIfNotWriteable(result.Shape);
            if (!result.Shape.dimensions.AsSpan().SequenceEqual(mask.Shape.dimensions))
                Shape.AssignmentBroadcastStrides(result.Shape.dimensions, mask.Shape.dimensions, mask.Shape.strides,
                    "input array", stripLeadingUnitAxes: true);
            if (IncompatibleField(maskType, resultType) is not null)
                throw new TypeError("mask descriptors must have the same number of fields");
            using NDArray snapshot = !ReferenceEquals(result, mask) && np.may_share_memory(result, mask) ? mask.copy('K') : null;
            CopyMaskFieldsUnchecked(result, resultType, offset, snapshot ?? mask, maskType, maskOffset);
        }

        private static void CopyMaskFieldsUnchecked(NDArray result, DType resultType, int offset, NDArray mask, DType maskType, int maskOffset)
        {
            if (resultType.SubarrayLayout is not null && maskType.RecordLayout is { Ordered.Length: 1 } single)
            {
                StructuredDTypeLayout.Field field = single.Ordered[0];
                CopyMaskFieldsUnchecked(result, resultType, offset, mask, field.DType, maskOffset + field.Offset);
                return;
            }
            if (resultType.RecordLayout is not null && maskType.SubarrayLayout is { } array &&
                array.BaseType.RecordLayout is { Ordered.Length: 1 } baseRecord)
            {
                if (array.Count == 0)
                {
                    FillRecordField(result, resultType, offset, false);
                    return;
                }
                StructuredDTypeLayout.Field field = baseRecord.Ordered[0];
                CopyMaskFieldsUnchecked(result, resultType, offset, mask, field.DType, maskOffset + field.Offset);
                return;
            }
            if (resultType.SubarrayLayout is not null && maskType == DType.Boolean)
            {
                BroadcastSubarrayMask(result, resultType.itemsize, offset, mask, maskOffset);
                return;
            }
            if (resultType.RecordLayout is { } layout && resultType != maskType)
            {
                for (int i = 0; i < layout.Ordered.Length; i++)
                {
                    StructuredDTypeLayout.Field field = layout.Ordered[i];
                    StructuredDTypeLayout.Field? source = maskType.RecordLayout?.Ordered[i];
                    CopyMaskFieldsUnchecked(result, field.DType, offset + field.Offset, mask,
                        source?.DType ?? maskType, maskOffset + (source?.Offset ?? 0));
                }
            }
            else
                CopyRecordFields(result, resultType, offset, mask, maskType, maskOffset, matchNames: false, zeroMissing: false);
        }

        private static unsafe void BroadcastSubarrayMask(NDArray result, int width, int offset, NDArray mask, int maskOffset)
        {
            if (width == 0)
                return;
            UnmanagedStorage.RawArrayAssignArray(result.Storage, mask.Storage, null, (pointers, strides, count, _) =>
            {
                byte* flags = (byte*)pointers[0] + maskOffset;
                byte* output = (byte*)pointers[1] + offset;
                for (long row = 0; row < count; row++)
                {
                    new Span<byte>(output, width).Fill(*flags == 0 ? (byte)0 : (byte)1);
                    flags += strides[0];
                    output += strides[1];
                }
            });
            GC.KeepAlive(result);
            GC.KeepAlive(mask);
        }

        internal static unsafe void OrPackedMask(NDArray target, NDArray mask, bool normalize = false)
        {
            NumSharpException.ThrowIfNotWriteable(target.Shape, "output array");
            if (target.dtype != mask.dtype)
                throw new TypeError("mask descriptors must match before combining packed masks");
            bool sameShape = target.Shape.dimensions.AsSpan().SequenceEqual(mask.Shape.dimensions);
            if (!sameShape)
            {
                Shape broadcast;
                try
                {
                    (broadcast, _) = Shape.Broadcast(target.Shape, mask.Shape);
                }
                catch (IncorrectShapeException)
                {
                    throw new ValueError($"operands could not be broadcast together with shapes {target.Shape.ToPythonTuple()} " +
                        $"{mask.Shape.ToPythonTuple()} {target.Shape.ToPythonTuple()} ");
                }
                if (!target.Shape.dimensions.AsSpan().SequenceEqual(broadcast.dimensions))
                    throw new ValueError($"non-broadcastable output operand with shape {target.Shape.ToPythonTuple()} doesn't match the broadcast shape {broadcast.ToPythonTuple()}");
            }
            int width = target.dtypesize;
            if (width == 0 || target.size == 0)
                return;
            if (!normalize && sameShape && target.Storage.DataAddress == mask.Storage.DataAddress &&
                target.Storage.StrideUnit == mask.Storage.StrideUnit &&
                target.Shape.strides.AsSpan().SequenceEqual(mask.Shape.strides))
                return;

            using NDArray snapshot = np.may_share_memory(target, mask) ? mask.copy('K') : null;
            UnmanagedStorage.RawArrayAssignArray(target.Storage, (snapshot ?? mask).Storage, null, (pointers, strides, count, _) =>
            {
                byte* input = (byte*)pointers[0];
                byte* output = (byte*)pointers[1];
                if (normalize)
                {
                    for (long row = 0; row < count; row++, input += strides[0], output += strides[1])
                        for (int field = 0; field < width; field++)
                            output[field] = (output[field] | input[field]) == 0 ? (byte)0 : (byte)1;
                }
                else
                {
                    for (long row = 0; row < count; row++, input += strides[0], output += strides[1])
                        for (int field = 0; field < width; field++)
                            output[field] |= input[field];
                }
            });
        }

        internal static DType IncompatibleField(DType source, DType target)
        {
            if (source.SubarrayLayout is { } sourceArray && target.SubarrayLayout is { } targetArray)
                return IncompatibleField(sourceArray.BaseType, targetArray.BaseType);
            if (target.SubarrayLayout is { } destination && source.RecordLayout is { } scalarRecord)
                return scalarRecord.Ordered.Length == 1 ? IncompatibleField(scalarRecord.Ordered[0].DType, destination.BaseType) : destination.BaseType;
            if (source.SubarrayLayout is { BaseType.RecordLayout: { } inner } && target.RecordLayout is not null)
                return inner.Ordered.Length == 1 ? IncompatibleField(inner.Ordered[0].DType, target) : target;
            if (source.RecordLayout is not { } input || target.RecordLayout is not { } output)
                return null;
            if (input.Ordered.Length != output.Ordered.Length)
                return target;
            for (int i = 0; i < input.Ordered.Length; i++)
                if (IncompatibleField(input.Ordered[i].DType, output.Ordered[i].DType) is { } incompatible)
                    return incompatible;
            return null;
        }

        internal static unsafe bool RecordItemTruth(NDArray source)
        {
            bool value = IsTrue(source.dtype, source.Storage.DataAddress);
            GC.KeepAlive(source);
            return value;
        }

        [NDScoped]
        internal static unsafe NDArray RecordTruth(NDArray source)
        {
            NDArray result = np.empty(new Shape(source.Shape.dimensions, copy: false), DType.Boolean);
            DType dtype = source.dtype;
            UnmanagedStorage.RawArrayAssignArray(result.Storage, source.Storage, null, (pointers, strides, count, _) =>
            {
                byte* input = (byte*)pointers[0];
                byte* output = (byte*)pointers[1];
                for (long row = 0; row < count; row++, input += strides[0], output += strides[1])
                    *output = IsTrue(dtype, input) ? (byte)1 : (byte)0;
            });
            return result;
        }

        private static unsafe bool IsTrue(DType dtype, byte* value)
        {
            if (dtype.RecordLayout is { } record)
            {
                foreach (StructuredDTypeLayout.Field field in record.Ordered)
                    if (IsTrue(field.DType, value + field.Offset))
                        return true;
                return false;
            }
            if (dtype.Meta is VoidDTypeMeta)
                return new ReadOnlySpan<byte>(value, dtype.itemsize).ContainsAnyExcept((byte)0);
            return dtype.Meta.nonzero(dtype, value);
        }

        [NDScopedCovered]
        internal static NDArray AppendDefaultFill(DType dtype)
        {
            NDArray fill = np.zeros(Shape.Scalar, dtype);
            StoreDefaultFields(fill, dtype, 0);
            return fill;
        }

        private static unsafe void StoreDefaultFields(NDArray fill, DType dtype, int offset)
        {
            if (dtype.SubarrayLayout is { Count: > 0 } subarray)
            {
                if (subarray.ItemSize == 0)
                    return;
                StoreDefaultFields(fill, subarray.BaseType, offset);
                Span<byte> values = new(fill.Storage.Address + offset, subarray.ItemSize);
                int written = subarray.BaseType.itemsize;
                while (written < values.Length)
                {
                    int length = Math.Min(written, values.Length - written);
                    values[..length].CopyTo(values.Slice(written, length));
                    written += length;
                }
                GC.KeepAlive(fill);
            }
            else if (dtype.SubarrayLayout is not null)
                return;
            else if (dtype.RecordLayout is { } layout)
            {
                foreach (StructuredDTypeLayout.Field field in layout.Ordered)
                    StoreDefaultFields(fill, field.DType, offset + field.Offset);
            }
            else if (dtype.typecode is NPTypeCode.DateTime64 or NPTypeCode.TimeDelta64)
                StoreNaT(fill, dtype, offset);
            else if (dtype.typecode == NPTypeCode.Void && dtype.itemsize != 0)
            {
                Span<byte> data = new(fill.Storage.Address + offset, dtype.itemsize);
                int size = Math.Min(data.Length, 3);
                "???"u8[..size].CopyTo(data);
                data[size..].Clear();
                GC.KeepAlive(fill);
            }
            else
                FillRecordField(fill, dtype, offset, dtype.typecode == NPTypeCode.Complex64
                    ? new System.Numerics.Complex(1e20d, 0d) : np.ma.default_fill_value(dtype));
        }

        private static unsafe void StoreNaT(NDArray fill, DType dtype, int offset)
        {
            byte* data = fill.Storage.Address + offset;
            Unsafe.WriteUnaligned(data, long.MinValue);
            if (!dtype.isnative)
                dtype.Meta.copyswapn(dtype, data, sizeof(long), null, 0, 1, swap: true);
            GC.KeepAlive(fill);
        }

        [NDScopedCovered]
        internal static NDArray FillMaskedRecords(NDMaskedArray array, object fillValue)
        {
            Shape.BroadcastTo(array._mask.Shape, array.Shape);
            NDArray fill = fillValue is not null ? MaskedArrayModule.StructuredFillValue(fillValue, array.dtype) :
                array._fill_value is { } existing && existing.dtype == array.dtype ? existing :
                AppendDefaultFill(array.dtype);
            NDArray result = array._data.copy();
            FillRecordFromMask(result, result.dtype, 0, array._mask, array._mask.dtype, 0, fill, 0);
            return result;
        }

        [NDScopedCovered]
        internal static unsafe NDArray TypedRecordFill(DType type, object value)
        {
            DType storageType = type.SubarrayLayout is null ? type : DTypeRegistry.Void.Descr(type.itemsize);
            NDArray fill = np.zeros(Shape.Scalar, storageType);
            type.Meta.setitem(type, value, fill.Storage.Address, fill.Storage.InternalArray);
            return fill;
        }

        internal static unsafe void FillRecordFromMask(NDArray result, DType type, int offset, NDArray mask, DType maskType,
            int maskOffset, NDArray fill, int fillOffset)
        {
            if (type.RecordLayout is { } layout)
            {
                foreach (StructuredDTypeLayout.Field field in layout.Ordered)
                {
                    (DType fieldType, int byteOffset) source = maskType.RecordLayout is { } maskLayout
                        ? maskLayout.Fields[field.Name] : (maskType, 0);
                    FillRecordFromMask(result, field.DType, offset + field.Offset,
                        mask, source.fieldType, maskOffset + source.byteOffset, fill, fillOffset + field.Offset);
                }
                return;
            }

            if (type.SubarrayLayout is not null && maskType.SubarrayLayout is not null)
            {
                FillMaskedSubarray(result, type, offset, mask, maskType, maskOffset, fill, fillOffset);
                return;
            }
            if (fill.ndim != 0)
                Shape.AssignmentBroadcastStrides(result.Shape.dimensions, fill.Shape.dimensions, fill.Shape.strides, "input array",
                    stripLeadingUnitAxes: true);
            if (result.size == 0 || type.itemsize == 0)
                return;
            if (maskType != DType.Boolean)
                throw new TypeError("structured mask fields must be boolean");
            using NDArray where = maskType == mask.dtype && maskOffset == 0
                ? null : new NDArray(mask.Storage.GetFieldAliasDescr(DType.Boolean, maskOffset));
            UnmanagedStorage.RawArrayAssignArray(result.Storage, fill.Storage, (where ?? mask).Storage,
                (pointers, strides, count, _) => type.Meta.copyswapn(type, (byte*)pointers[1] + offset,
                    strides[1], (byte*)pointers[0] + fillOffset, strides[0], count, swap: false));
            GC.KeepAlive(result);
            GC.KeepAlive(fill);
        }

        [NDAnchored]
        private static unsafe void FillMaskedSubarray(NDArray result, DType type, int offset, NDArray mask, DType maskType,
            int maskOffset, NDArray fill, int fillOffset)
        {
            if (!MaskMatchesItem(type, maskType))
                throw new TypeError("structured subarray mask fields must have the data field's shape");
            if (fill.ndim != 0)
            {
                Shape dimensions = new(result.Shape.dimensions, copy: false);
                Shape fillShape;
                try
                {
                    fillShape = AssignmentLayout(fill.Shape, dimensions);
                }
                catch (ValueError error)
                {
                    Shape expandedInput = new(SubarrayDTypeLayout.ExpandDimensions(fill.Shape.dimensions, type, out _), copy: false);
                    Shape expandedOutput = new(SubarrayDTypeLayout.ExpandDimensions(dimensions.dimensions, type, out _), copy: false);
                    throw new ValueError($"could not broadcast input array from shape {expandedInput.ToPythonTuple()} into shape {expandedOutput.ToPythonTuple()}", error);
                }
                Shape maskShape = Shape.BroadcastTo(mask.Shape, dimensions);
                for (long row = 0; row < result.size; row++)
                {
                    byte* output = RecordItemAddress(result.Storage, result.Shape, row) + offset;
                    byte* flags = RecordItemAddress(mask.Storage, maskShape, row) + maskOffset;
                    byte* seed = RecordItemAddress(fill.Storage, fillShape, row) + fillOffset;
                    FillMaskedItem(type, output, maskType, flags, seed);
                }
                return;
            }
            UnmanagedStorage.RawArrayAssignArray(result.Storage, mask.Storage, null, (pointers, strides, count, seed) =>
            {
                byte* flags = (byte*)pointers[0] + maskOffset;
                byte* output = (byte*)pointers[1] + offset;
                for (long row = 0; row < count; row++)
                {
                    FillMaskedItem(type, output, maskType, flags, (byte*)seed);
                    flags += strides[0];
                    output += strides[1];
                }
            }, fill.Storage.DataAddress + fillOffset);
        }

        private static unsafe byte* RecordItemAddress(UnmanagedStorage storage, Shape shape, long index)
            => storage.BufferAddress + (storage.UsesByteStrides
                ? shape.TransformOffsetChecked(index, storage.ItemBytes)
                : shape.TransformOffsetChecked(index) * storage.ItemBytes);

        private static Shape AssignmentLayout(Shape source, Shape destination)
        {
            long[] strides = Shape.AssignmentBroadcastStrides(destination.dimensions, source.dimensions, source.strides,
                "input array", stripLeadingUnitAxes: true);
            return new Shape(destination.dimensions, strides, source.offset, source.bufferSize);
        }

        private static bool MaskMatchesItem(DType type, DType maskType)
        {
            if (type.SubarrayLayout is { } subarray)
                return maskType.SubarrayLayout is { } maskSubarray &&
                    subarray.Dimensions.SequenceEqual(maskSubarray.Dimensions) &&
                    MaskMatchesItem(subarray.BaseType, maskSubarray.BaseType);
            if (type.RecordLayout is { } record)
            {
                if (maskType.RecordLayout is not { } maskRecord || record.Ordered.Length != maskRecord.Ordered.Length)
                    return false;
                for (int i = 0; i < record.Ordered.Length; i++)
                    if (record.Ordered[i].Name != maskRecord.Ordered[i].Name ||
                        !MaskMatchesItem(record.Ordered[i].DType, maskRecord.Ordered[i].DType))
                        return false;
                return true;
            }
            return maskType == DType.Boolean;
        }

        private static unsafe void FillMaskedItem(DType type, byte* output, DType maskType, byte* flags, byte* seed)
        {
            if (type.SubarrayLayout is { } subarray)
            {
                DType dataElement = subarray.BaseType;
                DType maskElement = maskType.SubarrayLayout.BaseType;
                int width = dataElement.itemsize;
                int maskWidth = maskElement.itemsize;
                for (int i = 0; i < subarray.Count; i++)
                    FillMaskedItem(dataElement, output + i * width, maskElement, flags + i * maskWidth, seed + i * width);
                return;
            }
            if (type.RecordLayout is { } record)
            {
                ReadOnlySpan<StructuredDTypeLayout.Field> fields = record.Ordered;
                ReadOnlySpan<StructuredDTypeLayout.Field> maskFields = maskType.RecordLayout.Ordered;
                for (int i = 0; i < fields.Length; i++)
                {
                    StructuredDTypeLayout.Field field = fields[i];
                    StructuredDTypeLayout.Field maskField = maskFields[i];
                    FillMaskedItem(field.DType, output + field.Offset, maskField.DType,
                        flags + maskField.Offset, seed + field.Offset);
                }
                return;
            }
            if (*flags != 0)
                Buffer.MemoryCopy(seed, output, type.itemsize, type.itemsize);
        }
    }
}
