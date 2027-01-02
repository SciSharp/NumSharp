using System;
using System.Numerics;
using System.Runtime.CompilerServices;

namespace NumSharp.Backends.Iteration
{
    // The MapIter order is the broadcast block of index arrays, then the basic subspace.
    // Offsets are streamed, including repeated ones. No array of selected elements is built.
    internal unsafe ref struct NDAtIndex
    {
        private readonly ReadOnlySpan<long> _dimensions;
        private readonly ReadOnlySpan<long> _targetStrides;
        private readonly ReadOnlySpan<long> _valueStrides;
        private readonly IndexedAxis[] _indexedAxes;
        private readonly Span<long> _coordinate;
        private readonly int _fancyRank;
        private readonly long _targetStart;
        private long _targetOffset;
        private long _valueOffset;
        private bool _finished;
        private bool _first;

        internal readonly bool IsEmpty => _finished;

        internal readonly bool HasOneIndexedAxisOrOneValue => _indexedAxes.Length == 1 ||
            _dimensions.Length == 0 || _dimensions.Length == 1 && _dimensions[0] == 1;

        internal NDAtIndex(Shape target, Shape value, NDArray.PreparedIndex prepared,
            Span<long> dimensions, Span<long> targetStrides, Span<long> valueStrides, Span<long> coordinate)
        {
            long[] selected = NDArray.MapIterResultDims(target, prepared, out int fancyStart);
            int rank = selected.Length;
            if (rank > dimensions.Length)
                throw new IndexError("number of dimensions of the indexing result exceeds the maximum supported dimensions");
            int leading = rank - value.NDim;
            if (leading < 0)
                throw new ValueError("array is not broadcastable to correct shape");

            _fancyRank = prepared.FancyNdim;
            int numberOfAxes = 0;
            foreach (NDArray.IndexOp op in prepared.Ops)
                if (op.Kind == NDArray.IndexKind.Fancy)
                    numberOfAxes++;
            _indexedAxes = numberOfAxes == 0 ? Array.Empty<IndexedAxis>() : new IndexedAxis[numberOfAxes];
            _coordinate = coordinate[..rank];
            _coordinate.Clear();
            _targetStart = target.offset;
            _valueOffset = value.offset;
            _first = true;

            // Put dimensions in MapIter order while keeping NumPy's public indexing order for broadcasting b.
            for (int axis = 0; axis < rank; axis++)
            {
                int publicAxis = axis < _fancyRank ? fancyStart + axis : axis - _fancyRank;
                if (axis >= _fancyRank && publicAxis >= fancyStart)
                    publicAxis += _fancyRank;
                long length = selected[publicAxis];
                dimensions[axis] = length;
                _finished |= length == 0;
                int operandAxis = publicAxis - leading;
                long operandLength = operandAxis < 0 ? 1 : value.dimensions[operandAxis];
                if (operandLength != 1 && operandLength != length)
                    throw new ValueError("array is not broadcastable to correct shape");
                valueStrides[axis] = operandLength == 1 ? 0 : value.strides[operandAxis];
            }

            int sourceAxis = 0, basic = _fancyRank, index = 0;
            foreach (NDArray.IndexOp op in prepared.Ops)
            {
                switch (op.Kind)
                {
                    case NDArray.IndexKind.Integer:
                        long item = op.IntVal;
                        _targetStart += (item < 0 ? item + target.dimensions[sourceAxis] : item) * target.strides[sourceAxis];
                        sourceAxis++;
                        break;
                    case NDArray.IndexKind.Slice:
                        SliceDef slice = op.Slice.ToSliceDef(target.dimensions[sourceAxis]);
                        _targetStart += slice.Start * target.strides[sourceAxis];
                        targetStrides[basic++] = slice.Step * target.strides[sourceAxis++];
                        break;
                    case NDArray.IndexKind.Ellipsis:
                        for (int j = 0; j < op.Value; j++)
                            targetStrides[basic++] = target.strides[sourceAxis++];
                        break;
                    case NDArray.IndexKind.Fancy:
                        _indexedAxes[index++] = new IndexedAxis(op.Array, target.dimensions[sourceAxis], target.strides[sourceAxis]);
                        sourceAxis++;
                        break;
                    case NDArray.IndexKind.NewAxis:
                        targetStrides[basic++] = 0;
                        break;
                }
            }
            _dimensions = dimensions[..rank];
            _targetStrides = targetStrides[..rank];
            _valueStrides = valueStrides[..rank];
        }

        internal bool MoveNext(out long target, out long value)
        {
            target = value = 0;
            if (_finished)
                return false;

            if (_first)
            {
                _first = false;
                _targetOffset = FancyOffset();
            }
            else
            {
                int axis = _dimensions.Length - 1;
                for (; axis >= _fancyRank; axis--)
                {
                    _coordinate[axis]++;
                    _targetOffset += _targetStrides[axis];
                    _valueOffset += _valueStrides[axis];
                    if (_coordinate[axis] < _dimensions[axis])
                        break;
                    _targetOffset -= _coordinate[axis] * _targetStrides[axis];
                    _valueOffset -= _coordinate[axis] * _valueStrides[axis];
                    _coordinate[axis] = 0;
                }
                if (axis < _fancyRank)
                {
                    for (; axis >= 0; axis--)
                    {
                        _coordinate[axis]++;
                        _valueOffset += _valueStrides[axis];
                        if (_coordinate[axis] < _dimensions[axis])
                            break;
                        _valueOffset -= _coordinate[axis] * _valueStrides[axis];
                        _coordinate[axis] = 0;
                    }
                    if (axis < 0)
                    {
                        _finished = true;
                        return false;
                    }
                    _targetOffset = FancyOffset();
                }
            }
            target = _targetOffset;
            value = _valueOffset;
            return true;
        }

        private readonly long FancyOffset()
        {
            long result = _targetStart;
            foreach (IndexedAxis axis in _indexedAxes)
            {
                Shape shape = axis.Array.Shape;
                long offset = shape.offset;
                int leading = _fancyRank - shape.NDim;
                for (int i = 0; i < shape.NDim; i++)
                    if (shape.dimensions[i] != 1)
                        offset += _coordinate[leading + i] * shape.strides[i];
                long index = ReadIndex(axis.Array, offset);
                result += (index < 0 ? index + axis.Length : index) * axis.Stride;
            }
            return result;
        }

        internal static void ValidateIndices(Shape target, NDArray.PreparedIndex prepared)
        {
            foreach (NDArray.IndexOp op in prepared.Ops)
                if (op.Array is not null && op.Array.size == 0)
                    return;

            int axis = 0;
            foreach (NDArray.IndexOp op in prepared.Ops)
            {
                switch (op.Kind)
                {
                    case NDArray.IndexKind.Fancy:
                        if (op.Value < 0)
                            ValidateIndexBounds(op.Array, target.dimensions[axis], axis);
                        axis++;
                        break;
                    case NDArray.IndexKind.Ellipsis: axis += (int)op.Value; break;
                    case NDArray.IndexKind.ZeroDBool:
                    case NDArray.IndexKind.NewAxis: break;
                    default: axis++; break;
                }
            }
        }

        private static void ValidateIndexBounds(NDArray indices, long length, int axis)
        {
            Shape shape = indices.Shape;
            if (indices.Storage.IsDataAligned)
            {
                long stride = shape.NDim == 1 ? shape.strides[0] : 1;
                bool dense = shape.IsContiguous || shape.IsFContiguous;
                if (indices.typecode == NPTypeCode.Int32 && (dense || shape.NDim == 1 && stride >= 0))
                {
                    ValidateIndexBoundsLinear<int>(indices, stride, length, axis);
                    return;
                }
                if (indices.typecode == NPTypeCode.Int64 && (dense || shape.NDim == 1))
                {
                    ValidateIndexBoundsLinear<long>(indices, stride, length, axis);
                    return;
                }
            }

            // MapIter's bounds check uses KEEPORDER before the C-order update pass.
            using NDIterRef iter = NDIterRef.New(indices, NDIterGlobalFlags.EXTERNAL_LOOP);
            NPTypeCode code = indices.typecode;
            iter.ForEach((void** data, long* byteStrides, long count, void* _) =>
            {
                byte* start = (byte*)data[0];
                for (long i = 0; i < count; i++)
                    CheckIndexBounds(ReadIndex(start + i * byteStrides[0], code), length, axis);
            });
        }

        private static void ValidateIndexBoundsLinear<T>(NDArray indices, long stride, long length, int axis)
            where T : unmanaged, IBinaryInteger<T>
        {
            T* start = (T*)indices.Address + indices.Shape.offset;
            long count = indices.size;
            for (long i = 0; i < count; i++)
                CheckIndexBounds(long.CreateTruncating(start[i * stride]), length, axis);
            GC.KeepAlive(indices);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void CheckIndexBounds(long index, long length, int axis)
        {
            if (index < -length || index >= length)
                throw new IndexError(FormattableString.Invariant($"index {index} is out of bounds for axis {axis} with size {length}"));
        }

        private static long ReadIndex(NDArray array, long offset)
            => ReadIndex((byte*)array.Address + offset * array.dtypesize, array.typecode);

        private static long ReadIndex(byte* ptr, NPTypeCode code)
        {
            return code switch
            {
                NPTypeCode.Int64 or NPTypeCode.UInt64 => Unsafe.ReadUnaligned<long>(ptr),
                NPTypeCode.Int32 => Unsafe.ReadUnaligned<int>(ptr),
                NPTypeCode.UInt32 => Unsafe.ReadUnaligned<uint>(ptr),
                NPTypeCode.Int16 => Unsafe.ReadUnaligned<short>(ptr),
                NPTypeCode.UInt16 => Unsafe.ReadUnaligned<ushort>(ptr),
                NPTypeCode.SByte => *(sbyte*)ptr,
                NPTypeCode.Byte => *ptr,
                _ => throw new InvalidOperationException("An integer index array is required.")
            };
        }

        private readonly struct IndexedAxis(NDArray array, long length, long stride)
        {
            internal readonly NDArray Array = array;
            internal readonly long Length = length;
            internal readonly long Stride = stride;
        }
    }
}
