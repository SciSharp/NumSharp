using System;
using System.Buffers;
using System.Collections.Generic;
using NumSharp.Backends.Iteration;

namespace NumSharp.Backends
{
    internal static class RecordFieldTransfer
    {
        internal readonly record struct FieldElement(DType DType, int Offset);
        internal readonly record struct FieldRun(DType DType, int Offset, int Count);

        internal static void CopyFieldRuns(NDArray destination, List<FieldRun> destinationFields,
            NDArray source, List<FieldRun> sourceFields)
        {
            for (int i = 0; i < sourceFields.Count; i++)
            {
                FieldRun into = destinationFields[i];
                FieldRun from = sourceFields[i];
                CopyFieldRun(destination, into, source, from, matchNames: false, zeroMissing: false);
            }
        }

        private static void CopyFieldRun(NDArray destination, FieldRun into, NDArray source, FieldRun from,
            bool matchNames, bool zeroMissing, bool namedFieldsFirst = false)
        {
            if (from.Count == 0)
                return;
            if ((from.DType.RecordLayout is null && into.DType.RecordLayout is null &&
                 from.DType.SubarrayLayout is null && into.DType.SubarrayLayout is null) || from.DType == into.DType)
            {
                CopyField(destination, new FieldElement(into.DType, into.Offset), source,
                    new FieldElement(from.DType, from.Offset), from.Count);
                return;
            }
            for (int i = 0; i < from.Count; i++)
                CopyRecordFields(destination, into.DType, into.Offset + i * into.DType.itemsize,
                    source, from.DType, from.Offset + i * from.DType.itemsize, matchNames, zeroMissing, namedFieldsFirst);
        }

        internal static bool CanCastField(DType source, DType destination, NPY_CASTING rule)
        {
            if (source == destination)
                return true;
            if (destination.SubarrayLayout is { } subarray && source.SubarrayLayout is null)
                return rule >= NPY_CASTING.NPY_SAFE_CASTING && CanCastField(source, subarray.BaseType, rule);
            if (destination.RecordLayout is { } fields && source.RecordLayout is null)
            {
                if (rule != NPY_CASTING.NPY_UNSAFE_CASTING)
                    return false;
                foreach (StructuredDTypeLayout.Field field in fields.Ordered)
                    if (!CanCastField(source, field.DType, rule))
                        return false;
                return true;
            }
            if (source.RecordLayout is { } record && destination.RecordLayout is null)
                return rule == NPY_CASTING.NPY_UNSAFE_CASTING && record.Ordered.Length == 1 &&
                    CanCastField(record.Ordered[0].DType, destination, rule);
            if (destination.Meta is VoidDTypeMeta && destination.RecordLayout is null)
                return destination.itemsize >= source.itemsize
                    ? rule >= NPY_CASTING.NPY_SAFE_CASTING : rule == NPY_CASTING.NPY_UNSAFE_CASTING;
            return DTypeCasting.CanCastTypeTo(source, destination, rule);
        }

        internal static void CopyRecordFields(NDArray destination, DType destinationType, int destinationOffset,
            NDArray source, DType sourceType, int sourceOffset, bool matchNames, bool zeroMissing,
            bool namedFieldsFirst = false)
        {
            // The void cast resolves named fields before subarray geometry. Field assignment can instead target
            // the expanded subarray directly, so callers choose this only for a cast with a validated descriptor.
            if (namedFieldsFirst && destinationType.RecordLayout is { } record && sourceType.SubarrayLayout is not null)
            {
                foreach (StructuredDTypeLayout.Field field in record.Ordered)
                    CopyRecordFields(destination, field.DType, destinationOffset + field.Offset, source, sourceType,
                        sourceOffset, matchNames, zeroMissing, namedFieldsFirst);
                return;
            }
            if (namedFieldsFirst && sourceType.RecordLayout is { } input && destinationType.SubarrayLayout is not null)
            {
                StructuredDTypeLayout.Field field = input.Ordered[0];
                CopyRecordFields(destination, destinationType, destinationOffset, source, field.DType,
                    sourceOffset + field.Offset, matchNames, zeroMissing, namedFieldsFirst);
                return;
            }

            bool dimensionsMatch = !matchNames || destination.Shape.dimensions.AsSpan().SequenceEqual(source.Shape.dimensions);
            if (!matchNames && destinationType.SubarrayLayout is not null && sourceType.SubarrayLayout is null)
            {
                BroadcastIntoSubarrayField(destination, destinationType, destinationOffset, source, sourceType,
                    sourceOffset, namedFieldsFirst);
                return;
            }
            if (matchNames && (destinationType.SubarrayLayout is not null || sourceType.SubarrayLayout is not null) &&
                (!dimensionsMatch || !HaveSameSubarrayShape(destinationType, sourceType)))
            {
                AssignExpandedField(destination, destinationType, destinationOffset, source, sourceType, sourceOffset, zeroMissing);
                return;
            }
            if (!matchNames && sourceType.SubarrayLayout is { } sourceCast && destinationType != sourceType &&
                !HaveSameSubarrayShape(destinationType, sourceType))
            {
                CastSubarray(destination, destinationType, destinationOffset, source, sourceCast, sourceOffset, namedFieldsFirst);
                return;
            }
            if (destinationType.SubarrayLayout is { } destinationSubarray &&
                sourceType.SubarrayLayout is { } sourceSubarray && destinationType != sourceType)
            {
                if (!destinationSubarray.Dimensions.SequenceEqual(sourceSubarray.Dimensions))
                    throw new ValueError("could not broadcast subarray field into the requested shape");
                CopyFieldRun(destination, new FieldRun(destinationSubarray.BaseType, destinationOffset, destinationSubarray.Count),
                    source, new FieldRun(sourceSubarray.BaseType, sourceOffset, sourceSubarray.Count), matchNames, zeroMissing,
                    namedFieldsFirst);
                return;
            }
            if (destinationType.RecordLayout is not { } destinationLayout)
            {
                if (sourceType.RecordLayout is { } sourceRecord)
                {
                    if (sourceRecord.Ordered.Length != 1)
                        throw new TypeError($"Cannot cast array data from {sourceType.ToString(true)} to " +
                            $"{destinationType.ToString(true)} according to the rule 'unsafe'");
                    StructuredDTypeLayout.Field only = sourceRecord.Ordered[0];
                    CopyRecordFields(destination, destinationType, destinationOffset,
                        source, only.DType, sourceOffset + only.Offset, matchNames, zeroMissing, namedFieldsFirst);
                    return;
                }
                if (!dimensionsMatch)
                    Shape.AssignmentBroadcastStrides(destination.Shape.dimensions, source.Shape.dimensions, source.Shape.strides,
                        "input array", stripLeadingUnitAxes: true);
                CopyField(destination, new FieldElement(destinationType, destinationOffset),
                    source, new FieldElement(sourceType, sourceOffset));
                return;
            }

            if (sourceType.RecordLayout is not { } sourceLayout)
            {
                if (matchNames)
                    throw new TypeError("argument of type 'NoneType' is not a container or iterable");
                foreach (StructuredDTypeLayout.Field field in destinationLayout.Ordered)
                    CopyRecordFields(destination, field.DType, destinationOffset + field.Offset, source, sourceType, sourceOffset,
                        matchNames: false, zeroMissing: false, namedFieldsFirst: namedFieldsFirst);
                return;
            }
            if (sourceType == destinationType && dimensionsMatch)
            {
                CopyField(destination, new FieldElement(destinationType, destinationOffset),
                    source, new FieldElement(sourceType, sourceOffset));
                return;
            }

            ReadOnlySpan<StructuredDTypeLayout.Field> fields = destinationLayout.Ordered;
            ReadOnlySpan<StructuredDTypeLayout.Field> originals = sourceLayout.Ordered;
            Dictionary<string, StructuredDTypeLayout.Field> sourceNames = null;
            for (int i = 0; i < fields.Length; i++)
            {
                StructuredDTypeLayout.Field field = fields[i];
                StructuredDTypeLayout.Field original;
                if (!matchNames || i < originals.Length && originals[i].Name == field.Name)
                    original = originals[i];
                else
                {
                    if (sourceNames is null)
                    {
                        sourceNames = new Dictionary<string, StructuredDTypeLayout.Field>(originals.Length, StringComparer.Ordinal);
                        foreach (StructuredDTypeLayout.Field member in originals)
                            sourceNames.Add(member.Name, member);
                    }
                    if (!sourceNames.TryGetValue(field.Name, out original))
                    {
                        if (zeroMissing)
                        {
                            ValidateZeroFill(field.DType);
                            FillRecordField(destination, field.DType, destinationOffset + field.Offset, 0);
                        }
                        continue;
                    }
                }
                CopyRecordFields(destination, field.DType, destinationOffset + field.Offset,
                    source, original.DType, sourceOffset + original.Offset, matchNames, zeroMissing, namedFieldsFirst);
            }
        }

        internal static void BroadcastIntoSubarrayField(NDArray destination, DType destinationType, int destinationOffset,
            NDArray source, DType sourceType, int sourceOffset, bool namedFieldsFirst)
        {
            Shape target = ExpandedByteLayout(destination, destinationType, destinationOffset, out DType element);
            Shape original = source.Shape;
            int sourceUnit = source.Storage.StrideUnit;
            long[] strides = new long[target.NDim];
            for (int axis = 0; axis < original.NDim; axis++)
                strides[axis] = original.strides[axis] * sourceUnit;
            Shape values = new(target.dimensions, strides, original.offset * sourceUnit + sourceOffset,
                original.bufferSize * sourceUnit);
            using NDArray targetBytes = ByteAlias(destination, target);
            using NDArray sourceBytes = ByteAlias(source, values);
            CopyRecordFields(targetBytes, element, 0, sourceBytes, sourceType, 0, matchNames: false, zeroMissing: false,
                namedFieldsFirst: namedFieldsFirst);
        }

        private static bool HaveSameSubarrayShape(DType destination, DType source)
        {
            while (destination.SubarrayLayout is { } shape)
            {
                if (source.SubarrayLayout is not { } other || !shape.Dimensions.SequenceEqual(other.Dimensions))
                    return false;
                destination = shape.BaseType;
                source = other.BaseType;
            }
            return source.SubarrayLayout is null;
        }

        private static unsafe void CastSubarray(NDArray destination, DType destinationType, int destinationOffset,
            NDArray source, SubarrayDTypeLayout sourceLayout, int sourceOffset, bool namedFieldsFirst)
        {
            SubarrayDTypeLayout target = destinationType.SubarrayLayout;
            int count = target?.Count ?? 1;
            DType output = target?.BaseType ?? destinationType;
            DType input = sourceLayout.BaseType;
            if (destination.size == 0 || count == 0 || output.itemsize == 0)
                return;

            ReadOnlySpan<long> targetShape = target is null ? [] : target.Dimensions;
            ReadOnlySpan<long> sourceShape = sourceLayout.Dimensions;
            int start = 0;
            while (start < count)
            {
                int first = SubarrayCastOffset(start, targetShape, sourceShape, sourceLayout.Count);
                int end = start + 1;
                while (end < count && SubarrayCastOffset(end, targetShape, sourceShape, sourceLayout.Count) ==
                    (first < 0 ? -1 : first + end - start))
                    end++;

                int into = destinationOffset + start * output.itemsize;
                int runLength = end - start;
                if (first >= 0)
                {
                    CopyFieldRun(destination, new FieldRun(output, into, runLength), source,
                        new FieldRun(input, sourceOffset + first * input.itemsize, runLength), matchNames: false, zeroMissing: false,
                        namedFieldsFirst: namedFieldsFirst);
                }
                else
                {
                    int bytes = runLength * output.itemsize;
                    UnmanagedStorage.RawArrayAssignArray(destination.Storage, source.Storage, null, (pointers, strides, rows, _) =>
                    {
                        byte* item = (byte*)pointers[1] + into;
                        for (long row = 0; row < rows; row++, item += strides[1])
                            new Span<byte>(item, bytes).Clear();
                    });
                }
                start = end;
            }
        }

        private static int SubarrayCastOffset(int index, ReadOnlySpan<long> target, ReadOnlySpan<long> source, int count)
        {
            if (count <= 1)
                return count - 1;
            int offset = 0;
            int stride = 1;
            for (int a = target.Length - 1, b = source.Length - 1; a >= 0 && b >= 0; a--, b--)
            {
                int axis = (int)target[a];
                int coordinate = index % axis;
                index /= axis;
                int length = (int)source[b];
                if (length == 1)
                    continue;
                if (coordinate >= length)
                    return -1;
                offset += coordinate * stride;
                stride *= length;
            }
            return offset;
        }

        private static void AssignExpandedField(NDArray destination, DType destinationType, int destinationOffset,
            NDArray source, DType sourceType, int sourceOffset, bool zeroMissing)
        {
            Shape target = ExpandedByteLayout(destination, destinationType, destinationOffset, out DType targetType);
            Shape values = ExpandedByteLayout(source, sourceType, sourceOffset, out DType valueType);

            // Preserve each side's expanded geometry until assignment reaches a leaf. Byte-strided aliases also
            // let packed records and non-native fields transfer without acquiring a public typed field view.
            using NDArray targetBytes = ByteAlias(destination, target);
            using NDArray valueBytes = ByteAlias(source, values);
            CopyRecordFields(targetBytes, targetType, 0, valueBytes, valueType, 0, matchNames: true, zeroMissing);
        }

        private static Shape ExpandedByteLayout(NDArray array, DType dtype, int offset, out DType element)
        {
            Shape original = array.Shape;
            long[] dims = SubarrayDTypeLayout.ExpandDimensions(original.dimensions, dtype, out element);
            AllocationGuard.CheckDimensions(dims, element.itemsize);
            int unit = array.Storage.StrideUnit;
            long[] strides = new long[dims.Length];
            for (int axis = 0; axis < original.NDim; axis++)
                strides[axis] = original.strides[axis] * unit;
            long stride = element.itemsize;
            for (int axis = dims.Length - 1; axis >= original.NDim; axis--)
            {
                strides[axis] = stride;
                stride *= dims[axis];
            }
            return new Shape(dims, strides, original.offset * unit + offset, original.bufferSize * unit);
        }

        private static NDArray ByteAlias(NDArray array, Shape shape)
        {
            // Zero-width record layouts only carry geometry. Their byte offset and strides are all zero.
            if (array.dtypesize == 0)
                return new NDArray(array.Storage.Alias(shape));
            using NDArray bytes = new(array.Storage.GetFieldAliasDescr(DType.Byte, 0));
            return new NDArray(bytes.Storage.Alias(shape));
        }

        /// <summary>Moves whole records in MapIter order without materializing a byte-level index grid.</summary>
        [NDAnchored]
        internal static unsafe void CopyIndexedRecords(NDArray array, NDArray sequence, NDArray.PreparedIndex index, bool scatter)
        {
            int width = array.dtypesize;
            if (width == 0 || sequence.size == 0)
                return;
            int rank = sequence.ndim;
            Span<long> scratch = stackalloc long[rank * 4];
            NDAtIndex iterator = new(array.Shape, sequence.Shape, index,
                scratch[..rank], scratch.Slice(rank, rank), scratch.Slice(rank * 2, rank), scratch[(rank * 3)..]);
            byte* indexed = array.Storage.BufferAddress;
            byte* values = sequence.Storage.BufferAddress;
            int indexedUnit = array.Storage.StrideUnit, valueUnit = sequence.Storage.StrideUnit;
            long capacity = array.Shape.bufferSize;
            DType dtype = array.dtype;
            bool copyPadding = !scatter || CellsArePacked(dtype);
            while (iterator.MoveNext(out long offset, out long sequenceOffset))
            {
                if ((ulong)offset >= (ulong)capacity)
                    throw new IndexError("record index points outside the array buffer");
                byte* element = indexed + offset * indexedUnit;
                byte* ordered = values + sequenceOffset * valueUnit;
                if (scatter && !copyPadding)
                    CopyRecordPayload(dtype, element, ordered);
                else if (scatter)
                    Buffer.MemoryCopy(ordered, element, width, width);
                else
                    Buffer.MemoryCopy(element, ordered, width, width);
            }
        }

        internal static bool CellsArePacked(DType type)
        {
            if (type.SubarrayLayout is { } subarray)
                return CellsArePacked(subarray.BaseType);
            if (type.RecordLayout is not { } layout)
                return true;
            int end = 0;
            foreach (StructuredDTypeLayout.Field field in layout.Ordered)
            {
                if (field.Offset != end || !CellsArePacked(field.DType))
                    return false;
                end += field.DType.itemsize;
            }
            return end == type.itemsize;
        }

        /// <summary>Writes a basic selection while preserving the padding in its existing records.</summary>
        [NDAnchored]
        internal static unsafe void AssignRecordSelection(NDArray target, NDArray source)
        {
            DType type = target.dtype;
            if (CellsArePacked(type))
            {
                UnmanagedStorage.Copyto(target, source, NPY_CASTING.NPY_UNSAFE_CASTING);
                return;
            }
            NumSharpException.ThrowIfNotWriteable(target.Shape);
            Shape.AssignmentBroadcastStrides(target.Shape.dimensions, source.Shape.dimensions, source.Shape.strides,
                "input array", stripLeadingUnitAxes: true);
            CopyRecordPayloadRuns(target.Storage, source.Storage);
        }

        internal static unsafe void CopyRecordPayloadRuns(UnmanagedStorage target, UnmanagedStorage source, UnmanagedStorage mask = null)
        {
            DType type = target.Descr;
            UnmanagedStorage.RawArrayAssignArray(target, source, mask, (pointers, strides, count, _) =>
            {
                byte* from = (byte*)pointers[0];
                byte* into = (byte*)pointers[1];
                for (long i = 0; i < count; i++, from += strides[0], into += strides[1])
                    CopyRecordPayload(type, into, from);
            });
        }

        private static unsafe void CopyRecordPayload(DType type, byte* into, byte* from)
        {
            if (type.RecordLayout is { } layout)
            {
                foreach (StructuredDTypeLayout.Field field in layout.Ordered)
                    CopyRecordPayload(field.DType, into + field.Offset, from + field.Offset);
            }
            else if (type.SubarrayLayout is { } subarray && !CellsArePacked(subarray.BaseType))
            {
                DType element = subarray.BaseType;
                for (int i = 0; i < subarray.Count; i++, into += element.itemsize, from += element.itemsize)
                    CopyRecordPayload(element, into, from);
            }
            else if (type.itemsize != 0)
                Buffer.MemoryCopy(from, into, type.itemsize, type.itemsize);
        }

        private static void ValidateZeroFill(DType dtype)
        {
            while (dtype.SubarrayLayout is { } subarray)
                dtype = subarray.BaseType;
            if (dtype.RecordLayout is { } record)
            {
                foreach (StructuredDTypeLayout.Field member in record.Ordered)
                    ValidateZeroFill(member.DType);
            }
            else if (dtype.Meta is VoidDTypeMeta)
                throw new TypeError("a bytes-like object is required, not 'int'");
        }

        internal static void FillRecordField(NDArray destination, DType type, int offset, object value)
        {
            if (destination.size == 0 || type.itemsize == 0)
                return;
            if (type.RecordLayout is { } nested)
            {
                foreach (StructuredDTypeLayout.Field field in nested.Ordered)
                    FillRecordField(destination, field.DType, offset + field.Offset, value);
                return;
            }
            if (type.SubarrayLayout is { } subarray)
            {
                DType element = subarray.BaseType;
                using NDArray seed = destination.TensorEngine.NewArray(DTypeRegistry.Void.Descr(element.itemsize),
                    Shape.Scalar, fillZeros: true);
                FillRecordField(seed, element, 0, value);
                RepeatFieldSeed(destination, type, offset, seed);
                return;
            }
            using NDArray scalar = NDArray.WritableScalar(value);
            CopyField(destination, new FieldElement(type, offset), scalar, new FieldElement(scalar.dtype, 0));
        }

        private static unsafe void RepeatFieldSeed(NDArray destination, DType type, int offset, NDArray seed)
        {
            SubarrayDTypeLayout layout = type.SubarrayLayout;
            DType element = layout.BaseType;
            int width = element.itemsize;
            UnmanagedStorage.RawArrayAssignArray(destination.Storage, seed.Storage, null, (pointers, strides, count, _) =>
            {
                byte* target = (byte*)pointers[1] + offset;
                for (long row = 0; row < count; row++)
                {
                    element.Meta.copyswapn(element, target, width, (byte*)pointers[0], 0, layout.Count, swap: false);
                    target += strides[1];
                }
            });
            GC.KeepAlive(destination);
            GC.KeepAlive(seed);
        }

        internal static unsafe void CopyField(NDArray destination, FieldElement into, NDArray source, FieldElement from,
            int components = 1)
        {
            try
            {
                CopyField(destination.Storage, into, source.Storage, from, components);
            }
            finally
            {
                GC.KeepAlive(source);
                GC.KeepAlive(destination);
            }
        }

        internal static unsafe void CopyField(UnmanagedStorage destination, FieldElement into, UnmanagedStorage source,
            FieldElement from, int components = 1, UnmanagedStorage mask = null)
        {
            if (destination.Shape.size == 0 || into.DType.itemsize == 0)
                return;

            DType input = from.DType;
            DType output = into.DType;
            if (input == output && input.Meta is not VStringDTypeMeta)
            {
                CopyMatchingFields(destination, into, source, from, components, swap: false, mask);
                return;
            }
            if (output.Meta is VoidDTypeMeta && output.RecordLayout is null)
            {
                CopyOpaqueField(destination, into, source, from, components, mask);
                return;
            }

            DType nativeInput = input.isnative ? input : input.newbyteorder("=");
            DType nativeOutput = output.isnative ? output : output.newbyteorder("=");
            if (nativeInput == nativeOutput && input.Meta is not VStringDTypeMeta)
            {
                CopyMatchingFields(destination, into, source, from, components, swap: input.isnative != output.isnative, mask);
                return;
            }

            NDCastInfo cast = DTypeCasting.GetDTypeTransferFunction(aligned: false, -1, -1, nativeInput, nativeOutput,
                moveReferences: false, out _, srcAllocator: source.VStringSlice?.Allocator,
                dstAllocator: destination.VStringSlice?.Allocator);
            if (input.isnative)
            {
                UnmanagedStorage.RawArrayAssignArray(destination, source, mask, (pointers, strides, count, _) =>
                {
                    byte* current = (byte*)pointers[0] + from.Offset;
                    byte* target = (byte*)pointers[1] + into.Offset;
                    if (components == 1)
                    {
                        RunNativeCast(cast, current, strides[0], output, target, strides[1], count);
                        return;
                    }
                    int inputWidth = input.itemsize;
                    int outputWidth = output.itemsize;
                    if (strides[0] == (long)components * inputWidth && strides[1] == (long)components * outputWidth)
                    {
                        RunNativeCast(cast, current, inputWidth, output, target, outputWidth, count * components);
                        return;
                    }
                    for (long row = 0; row < count; row++)
                    {
                        RunNativeCast(cast, current, inputWidth, output, target, outputWidth, components);
                        current += strides[0];
                        target += strides[1];
                    }
                });
            }
            else
                CopyByteSwappedField(destination, into, source, from, cast, components, mask);
        }

        private static unsafe void RunNativeCast(NDCastInfo cast, byte* source, long sourceStride, DType output,
            byte* target, long targetStride, long count)
        {
            cast.Run(source, sourceStride, target, targetStride, count);
            if (!output.isnative)
                output.Meta.copyswapn(output, target, targetStride, null, 0, count, swap: true);
        }

        private static unsafe void CopyMatchingFields(UnmanagedStorage destination, FieldElement into, UnmanagedStorage source,
            FieldElement from, int components, bool swap, UnmanagedStorage mask)
        {
            DType type = from.DType;
            int width = type.itemsize;
            UnmanagedStorage.RawArrayAssignArray(destination, source, mask, (pointers, strides, count, _) =>
            {
                byte* input = (byte*)pointers[0] + from.Offset;
                byte* output = (byte*)pointers[1] + into.Offset;
                if (components == 1)
                {
                    type.Meta.copyswapn(type, output, strides[1], input, strides[0], count, swap);
                    return;
                }
                long rowBytes = (long)components * width;
                if (strides[0] == rowBytes && strides[1] == rowBytes)
                {
                    type.Meta.copyswapn(type, output, width, input, width, count * components, swap);
                    return;
                }
                for (long row = 0; row < count; row++)
                {
                    type.Meta.copyswapn(type, output, width, input, width, components, swap);
                    input += strides[0];
                    output += strides[1];
                }
            });
        }

        private static unsafe void CopyOpaqueField(UnmanagedStorage destination, FieldElement into, UnmanagedStorage source,
            FieldElement from, int components, UnmanagedStorage mask)
        {
            int inputWidth = from.DType.itemsize;
            int outputWidth = into.DType.itemsize;
            int used = Math.Min(inputWidth, outputWidth);
            int swapWidth = from.DType.isnative ? 0 : inputWidth;
            byte[] rental = swapWidth > 256 ? ArrayPool<byte>.Shared.Rent(swapWidth) : null;
            Span<byte> scratch = rental is null ? stackalloc byte[swapWidth] : rental.AsSpan(0, swapWidth);
            try
            {
                fixed (byte* scratchBytes = scratch)
                {
                    UnmanagedStorage.RawArrayAssignArray(destination, source, mask,
                        (pointers, strides, count, state) =>
                        {
                            byte* input = (byte*)pointers[0] + from.Offset;
                            byte* output = (byte*)pointers[1] + into.Offset;
                            for (long row = 0; row < count; row++)
                            {
                                for (int i = 0; i < components; i++)
                                {
                                    byte* native = input + i * inputWidth;
                                    if (state != null)
                                    {
                                        from.DType.Meta.copyswapn(from.DType, (byte*)state, inputWidth, native, inputWidth, 1, swap: true);
                                        native = (byte*)state;
                                    }
                                    Span<byte> cell = new(output + i * outputWidth, outputWidth);
                                    new ReadOnlySpan<byte>(native, used).CopyTo(cell);
                                    cell[used..].Clear();
                                }
                                input += strides[0];
                                output += strides[1];
                            }
                        }, scratchBytes);
                }
            }
            finally
            {
                if (rental is not null)
                    ArrayPool<byte>.Shared.Return(rental);
            }
        }

        private static unsafe void CopyByteSwappedField(UnmanagedStorage destination, FieldElement into, UnmanagedStorage source,
            FieldElement from, NDCastInfo cast, int components, UnmanagedStorage mask)
        {
            const int stackBytes = 256;
            int width = from.DType.itemsize;
            int outputWidth = into.DType.itemsize;
            int chunk = width == 0 ? components : Math.Min(components, Math.Max(1, stackBytes / width));
            byte[] rental = width <= stackBytes ? null : ArrayPool<byte>.Shared.Rent(width);
            Span<byte> scratch = rental is null ? stackalloc byte[width * chunk] : rental.AsSpan(0, width);
            try
            {
                fixed (byte* buffer = scratch)
                {
                    UnmanagedStorage.RawArrayAssignArray(destination, source, mask, (pointers, strides, count, state) =>
                    {
                        byte* input = (byte*)pointers[0] + from.Offset;
                        byte* output = (byte*)pointers[1] + into.Offset;
                        for (long row = 0; row < count; row++)
                        {
                            int component = 0;
                            while (component < components)
                            {
                                int cells = Math.Min(components - component, chunk);
                                from.DType.Meta.copyswapn(from.DType, (byte*)state, width, input + component * width, width, cells, swap: true);
                                RunNativeCast(cast, (byte*)state, width, into.DType, output + component * outputWidth, outputWidth, cells);
                                component += cells;
                            }
                            input += strides[0];
                            output += strides[1];
                        }
                    }, buffer);
                }
            }
            finally
            {
                if (rental is not null)
                    ArrayPool<byte>.Shared.Return(rental);
            }
        }
    }
}
