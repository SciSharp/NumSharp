using System;
using System.Globalization;
using System.Runtime.CompilerServices;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Kernels;
using NumSharp.Backends.Unmanaged;

namespace NumSharp.Backends
{
    public partial class UnmanagedStorage
    {
        private static NotSupportedException ByteStrideAccessError() =>
            new("This operation requires element-strided storage. Use a byte-stride-aware operation for this view.");

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private long FlatStorageOffset(long index) => UsesByteStrides
            ? _shape.TransformOffsetChecked(index, ItemBytes) : _shape.TransformOffsetChecked(index);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private unsafe T ReadByteStrideItem<T>(long offset) where T : unmanaged
        {
            DType dtype = Descr;
            if (dtype.isnative)
                return Unsafe.ReadUnaligned<T>(_address + offset);
            T value = default;
            dtype.Meta.copyswapn(dtype, (byte*)&value, sizeof(T), _address + offset, sizeof(T), 1, swap: true);
            return value;
        }

        private unsafe void WriteByteStrideItem<T>(T value, long offset) where T : unmanaged
        {
            DType dtype = Descr;
            if (dtype.isnative)
                Unsafe.WriteUnaligned(_address + offset, value);
            else
                dtype.Meta.copyswapn(dtype, _address + offset, sizeof(T), (byte*)&value, sizeof(T), 1, swap: true);
        }

        private unsafe bool IsByteLayoutAligned(int alignment)
        {
            nuint bits = (nuint)(_address + _shape.offset);
            for (int axis = 0; axis < _shape.NDim; axis++)
                if (_shape.dimensions[axis] > 1)
                    bits |= (nuint)_shape.strides[axis];
            return (bits & (nuint)(alignment - 1)) == 0;
        }

        internal unsafe T[] CopyByteLayoutToArray<T>() where T : unmanaged
        {
            if (_shape.size == 0)
                return Array.Empty<T>();
            if (_shape.size > int.MaxValue)
                throw new InvalidOperationException(string.Create(CultureInfo.InvariantCulture,
                    $"Array size {_shape.size} exceeds int.MaxValue; a .NET array cannot hold it."));
            T[] result = GC.AllocateUninitializedArray<T>((int)_shape.size);
            fixed (T* output = result)
            {
                Shape shape = new(_shape.dimensions, copy: false);
                UnmanagedStorage target = new(ArraySlice.Wrap<T>(output, result.Length), shape);
                // A CLR temporal struct carries ticks alone. Keep the original unit while converting to host byte order.
                target.AdoptLaneSharingDescr(Descr);
                CopyByteLayout(target, this);
            }
            return result;
        }

        // The allocation already has a counted reference to its buffer. Keep that reference
        // while expressing its layout and descriptor in bytes.
        internal void SetByteOrderForCopy(DType dtype)
        {
            int width = dtype.itemsize;
            long[] strides = new long[_shape.NDim];
            for (int axis = 0; axis < strides.Length; axis++)
                strides[axis] = _shape.strides[axis] * width;
            _shape = new Shape(_shape.dimensions, strides, 0, _buffer.BytesLength).WithFlags(
                flagsToSet: _shape.Flags,
                flagsToClear: (ArrayFlags.C_CONTIGUOUS | ArrayFlags.F_CONTIGUOUS | ArrayFlags.WRITEABLE) & ~_shape.Flags);
            _descr = dtype;
            UsesByteStrides = true;
        }

        internal static unsafe void CopyByteLayout(UnmanagedStorage dst, UnmanagedStorage src, UnmanagedStorage mask = null,
            bool preserveDestinationPadding = true)
        {
            Shape destination = dst.Shape;
            Shape source = src.Shape;
            if (source.NDim != 0 && !destination.dimensions.AsSpan().SequenceEqual(source.dimensions))
                Shape.AssignmentBroadcastStrides(destination.dimensions, source.dimensions, source.strides,
                    "input array", stripLeadingUnitAxes: true);
            if (mask is not null && mask.Shape.NDim != 0 && !destination.dimensions.AsSpan().SequenceEqual(mask.Shape.dimensions))
                Shape.AssignmentBroadcastStrides(destination.dimensions, mask.Shape.dimensions, mask.Shape.strides,
                    "where mask", stripLeadingUnitAxes: false);
            if (dst.Shape.size == 0)
                return;
            NumSharpException.ThrowIfNotWriteable(destination);

            // Snapshot a possibly overlapping operand before its bytes can be overwritten.
            // The temporary uses the source's shape, so broadcasting doesn't increase its size.
            bool overlap = NDMemOverlap.StoragesMayShareMemory(dst, src);
            if (overlap && mask is null && TryCopyOverlappingByteRun(dst, src))
                return;
            using NDArray sourceCopy = overlap ? Snapshot(src) : null;
            using NDArray maskCopy = mask is not null && NDMemOverlap.StoragesMayShareMemory(dst, mask) ? Snapshot(mask) : null;
            UnmanagedStorage input = sourceCopy?.Storage ?? src;
            UnmanagedStorage where = maskCopy?.Storage ?? mask;
            DType outputType = dst.Descr, inputType = src.Descr;
            if (preserveDestinationPadding && outputType == inputType && !RecordFieldTransfer.CellsArePacked(outputType))
                RecordFieldTransfer.CopyRecordPayloadRuns(dst, input, where);
            else if (outputType == inputType && outputType.Meta is LegacyBuiltinDTypeMeta && outputType.itemsize is 1 or 2 or 4 or 8)
            {
                // Identical fixed-width cells can use the numeric bit-copy loop, even when their
                // addresses are unaligned or the descriptor is byte-swapped.
                int width = outputType.itemsize;
                RawArrayAssignArray(dst, input, where, static (pointers, strides, length, state) =>
                    DirectILKernelGenerator.AssignRaw1D((byte*)pointers[1], strides[1], (byte*)pointers[0], strides[0],
                        length, *(int*)state), &width);
            }
            else
                RecordFieldTransfer.CopyField(dst, new RecordFieldTransfer.FieldElement(outputType, 0),
                    input, new RecordFieldTransfer.FieldElement(inputType, 0), mask: where);
        }

        private static unsafe bool TryCopyOverlappingByteRun(UnmanagedStorage dst, UnmanagedStorage src)
        {
            if (dst.Shape.NDim != 1 || src.Shape.NDim == 0 || dst.Descr != src.Descr || !src.Descr.isnative ||
                !RecordFieldTransfer.CellsArePacked(dst.Descr) ||
                src.Shape.dimensions[^1] != dst.Shape.size || src.Descr.Meta.HasReferences)
                return false;
            long dstStride = dst.Shape.strides[0] * dst.StrideUnit;
            long srcStride = src.Shape.strides[^1] * src.StrideUnit;
            if (srcStride == 0 || (dstStride < 0) != (srcStride < 0))
                return false;
            DirectILKernelGenerator.AssignRaw1D(dst.DataAddress, dstStride, src.DataAddress, srcStride, dst.Shape.size, dst.ItemBytes);
            return true;
        }

        private static NDArray Snapshot(UnmanagedStorage source)
        {
            Shape shape = new(source.Shape.dimensions, copy: false);
            NDArray copy = NDArray.ForOverwrite(source.Descr, shape);
            try
            {
                if (copy.dtype != source.Descr)
                    copy.Storage.SetByteOrderForCopy(source.Descr);
                RecordFieldTransfer.CopyField(copy.Storage, new RecordFieldTransfer.FieldElement(source.Descr, 0),
                    source, new RecordFieldTransfer.FieldElement(source.Descr, 0));
                return copy;
            }
            catch
            {
                copy.Dispose();
                throw;
            }
        }

        private unsafe UnmanagedStorage ByteStrideView(DType dtype, Shape shape)
        {
            int width = dtype.itemsize;
            if (shape.size != 0 && width != 0)
            {
                AllocationGuard.CheckDimensions(shape.dimensions, width);
                Shape.ExactByteExtent(width, shape.dimensions, shape.strides, out Int128 low, out Int128 high);
                if (shape.offset + low < 0 || shape.offset + high > _buffer.BytesLength)
                    throw new ValueError("strides is incompatible with shape of requested array and size of buffer");
            }

            // Retain the exact byte geometry, including strides on empty and length-one axes.
            // Contiguity is measured in descriptor-sized steps, never in single-byte steps.
            shape = WithByteContiguity(shape, width).WithFlags(flagsToSet: ArrayFlags.ALIGNED);
            if (!_shape.IsWriteable)
                shape = shape.WithFlags(flagsToClear: ArrayFlags.WRITEABLE);

            return new UnmanagedStorage
            {
                UsesByteStrides = true,
                _buffer = _buffer,
                _address = _address,
                _shape = shape.WithFlags(flagsToClear: ArrayFlags.OWNDATA),
                _baseStorage = _baseStorage ?? this,
                _descr = dtype,
                _typecode = dtype.typecode,
                _dtype = dtype.type,
                Count = shape.size,
                WriteProtected = WriteProtected,
                Engine = Engine,
            };
        }

        private static Shape WithByteContiguity(Shape shape, int width)
        {
            (bool c, bool f) = Shape.ComputeContiguousFlagsStatic(shape.dimensions, shape.strides, width);
            ArrayFlags flags = (c ? ArrayFlags.C_CONTIGUOUS : 0) | (f ? ArrayFlags.F_CONTIGUOUS : 0);
            return shape.WithFlags(flagsToClear: (ArrayFlags.C_CONTIGUOUS | ArrayFlags.F_CONTIGUOUS) & ~flags,
                flagsToSet: flags);
        }
    }
}
