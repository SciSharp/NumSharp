using System;
using System.Globalization;
using System.Runtime.CompilerServices;
using NumSharp.Backends;

namespace NumSharp
{
    public static partial class np
    {
        public sealed partial class FlatIterator
        {
            [NDAnchored]
            private unsafe NDArray GetArrayScalar(NDArray source, long index)
            {
                ObjectDisposedException.ThrowIf(source.IsDisposed, source);
                DType dtype = source.dtype;
                if (dtype.RecordLayout is not null)
                {
                    long[] coordinates = UnravelCoords(index);
                    Slice[] slices = new Slice[coordinates.Length];
                    for (int i = 0; i < slices.Length; i++)
                        slices[i] = Slice.Index(coordinates[i]);
                    UnmanagedStorage view = source.Storage.GetView(slices);
                    return source is NDRecArray ? new NDRecord(view) : NDArray.PyArray_Scalar(view);
                }
                if (source.typecode == NPTypeCode.String)
                {
                    object value = source.GetAtIndex(index);
                    return UnmanagedStorage.FromAnyScalar(value, dtype.Meta.HasReferences ? dtype : null).PyArray_Return();
                }
                if (source.typecode == NPTypeCode.Boolean)
                    return NDArray.Scalar(*FlatAddress(source.Storage, index) != 0).PyArray_Return();
                return Gather(new FlatPositions(index, 0, 1), Shape.Scalar).PyArray_Return();
            }

            // A slice is an arithmetic progression. Keep its three numbers instead of materializing its indices.
            private readonly struct FlatPositions
            {
                private readonly long[] _indices;
                private readonly long _start;
                private readonly long _step;
                public long Count { get; }

                public FlatPositions(long[] indices)
                {
                    _indices = indices;
                    Count = indices.LongLength;
                }

                public FlatPositions(long start, long step, long count)
                {
                    _start = start;
                    _step = step;
                    Count = count;
                }

                public long this[long i] => _indices is null ? _start + i * _step : _indices[i];
            }

            private FlatPositions ResolveSlice(string range)
            {
                Slice[] slices = Slice.ParseSlices(range);
                if (slices.Length == 1 && !slices[0].IsNewAxis)
                {
                    Slice slice = slices[0].IsEllipsis ? Slice.All : slices[0];
                    if (slice.IsIndex)
                        return new FlatPositions(slice.Start.GetValueOrDefault(), 0, 1);

                    SliceDef def = slice.ToSliceDef(_size);
                    return new FlatPositions(def.Start, def.Step, def.Count);
                }

                // The legacy string spelling also accepts multi-term ndarray syntax.
                using NDArray all = arange(_size);
                using NDArray positions = all[range];
                long[] result = new long[positions.size];
                for (long i = 0; i < result.LongLength; i++)
                    result[i] = positions.GetAtIndex<long>(i);
                return new FlatPositions(result);
            }

            private static long[] WidenIndices(int[] indices)
            {
                long[] values = new long[indices.Length];
                for (int i = 0; i < values.Length; i++)
                    values[i] = indices[i];
                return values;
            }

            private void CheckIndexArray(NDArray indices)
            {
                ObjectDisposedException.ThrowIf(indices.IsDisposed, indices);
                if (indices.typecode == NPTypeCode.Boolean)
                {
                    if (indices.ndim > 1)
                        throw new IndexError(string.Create(CultureInfo.InvariantCulture,
                            $"too many indices for flat iterator: flat iterator is 1-dimensional, but {indices.ndim} were indexed"));
                    if (indices.ndim == 1 && indices.size != _size && indices.size != 0)
                        throw new IndexError(string.Create(CultureInfo.InvariantCulture,
                            $"boolean index did not match indexed flat iterator along axis 0; size of axis is {_size} but size of corresponding boolean axis is {indices.size}"));
                }
                else if (indices.dtype.kind is not ('i' or 'u'))
                {
                    throw new IndexError("arrays used as indices must be of integer (or boolean) type");
                }
            }

            private static long ReadIndexScalar(NDArray index)
            {
                if (index.dtype.kind != 'u')
                    return index.GetAtIndex<long>(0);
                ulong position = index.GetAtIndex<ulong>(0);
                if (position > long.MaxValue)
                    throw new OverflowError("int too big to convert");
                return (long)position;
            }

            private static FlatPositions ReadIndexPositions(NDArray indices)
            {
                if (indices.typecode != NPTypeCode.Boolean)
                {
                    using NDArray converted = indices.typecode == NPTypeCode.Int64 ? null : indices.astype(np.int64);
                    return new FlatPositions((converted ?? indices).ToArray<long>());
                }

                long count = 0;
                for (long i = 0; i < indices.size; i++)
                    if (indices.GetAtIndex<bool>(i))
                        count++;
                long[] positions = new long[count];
                long written = 0;
                for (long i = 0; i < indices.size; i++)
                    if (indices.GetAtIndex<bool>(i))
                        positions[written++] = i;
                return new FlatPositions(positions);
            }

            /// <summary>
            ///     The elements at <paramref name="positions"/> as a new 1-D array (NumPy's <c>iter_subscript</c> result for a
            ///     slice or an index array), of the base's class: a <see cref="NDCharArray"/> base gives a chararray, as NumPy
            ///     allocates the result with <c>Py_TYPE(self-&gt;ao)</c>.
            /// </summary>
            /// <param name="positions">The flat C-order positions, checked as they are accessed.</param>
            /// <param name="shape">The index array's shape, when the selection came from integer indices.</param>
            /// <returns>A new array that owns its data.</returns>
            /// <exception cref="ValueError">A chararray base holds data that is not string data (the subclass's finalize rule,
            ///     checked before anything is allocated).</exception>
            private NDArray Gather(FlatPositions positions, Shape? shape = null)
            {
                ObjectDisposedException.ThrowIf(_base.IsDisposed, _base);
                // The class of the iterator's ARRAY decides, at run time, as Py_TYPE does: a chararray's finalize rule runs
                // where NumPy allocates the result, before any element is read.
                NDCharArray chars = _base as NDCharArray;
                if (chars is not null)
                    NDCharArray.Finalize(_base.dtype);
                DType dtype = _base.dtype;
                Shape outputShape = shape ?? Shape.Vector(positions.Count);
                NDArray result = dtype.Meta.HasReferences ? new NDArray(dtype, outputShape) : NDArray.ForOverwrite(dtype, outputShape);
                bool release = true;
                try
                {
                    if (outputShape.NDim != 0 && result.dtype != dtype && !result.Storage.UsesByteStrides)
                        result.Storage.SetByteOrderForCopy(dtype);
                    GatherElements(_base, result, positions);
                    if (chars is null)
                    {
                        release = false;
                        return result;
                    }
                    return NDCharArray.TakeOver(result, chars);
                }
                finally
                {
                    if (release)
                        result.Dispose();
                }
            }

            /// <summary>
            ///     Writes <paramref name="values"/> (cast once to the base dtype, STRONG-scalar semantics — it wraps
            ///     rather than range-checks) into the given flat positions, through the base's strides; a
            ///     short right-hand side repeats to fill the selection.
            /// </summary>
            /// <param name="resolvePositions">Resolves the validated flat C-order positions (<see cref="ResolveSlice"/> /
            /// <see cref="ReadIndexPositions"/>) — called AFTER the value's conversion, NumPy's order: its
            /// <c>iter_ass_subscript</c> converts the value at <c>skip:</c> before it reads the slice or the index array, so a
            /// value's error wins over an out-of-bounds index (<c>a.flat[[9]] = None</c> on an integer array is the
            /// TypeError).</param>
            /// <param name="values">The caller's values. An empty array writes no elements.
            /// <c>null</c> is Python's <c>None</c> (one value, <see cref="NDArray.NoneForStore"/>).</param>
            /// <param name="updateCursor">Whether an integer fancy index should reposition the cursor as it writes.</param>
            /// <exception cref="ValueError">The base is read-only ("underlying array is read-only", raised even
            /// for zero positions, like NumPy's <c>iter_ass_subscript</c>).</exception>
            /// <exception cref="TypeError"><paramref name="values"/> is null and the base is an integer (or
            /// <c>decimal</c>) array: <c>int(None)</c>'s own text, raised even for zero positions.</exception>
            /// <exception cref="IndexError">A position is out of bounds (raised by <paramref name="resolvePositions"/>).</exception>
            private void Scatter(Func<FlatPositions> resolvePositions, NDArray values, bool updateCursor = false, NDArray indexArray = null)
            {
                ObjectDisposedException.ThrowIf(_base.IsDisposed, _base);
                if (values is not null)
                    ObjectDisposedException.ThrowIf(values.IsDisposed, values);
                // Raised at ENTRY like NumPy's iter_ass_subscript — even a zero-length fancy set on a
                // read-only base refuses.
                NumSharpException.ThrowIfNotWriteable(_base.Shape, "underlying array");

                // A C# literal (NDArray.WasPythonLiteral) is NumPy's Python scalar: iter_ass_subscript converts the value
                // with PyArray_FromAny(val, dtype, FORCECAST), which packs a Python scalar with PyArray_Pack's range checks
                // (a.flat[1:3] = 1000 on int8 raises "Python integer 1000 out of bounds for int8", even for zero
                // positions). An ndarray value is cast below. A null is Python's None, converted the same way into the
                // base's descriptor (its own errors, NOT reworded: only the integer index rewords them).
                ResetCursor();
                NDArray packed = NDArray.PackForStore(values, _base.dtype, pyArrayPackRoute: false);
                try
                {
                    if (packed.size == 0)
                        return;
                    // PyArray_FromAny borrows a same-dtype RHS, so an overlapping assignment
                    // reads through each earlier write in iterator order.
                    using NDArray casted = packed.dtype.Equals(_base.dtype) ? null : packed.astype(_base.dtype);
                    NDArray source = casted ?? packed;
                    if (indexArray is null)
                        ScatterElements(source, _base, resolvePositions(), updateCursor);
                    else
                    {
                        bool mask = indexArray.typecode == NPTypeCode.Boolean;
                        using NDArray convertedIndices = mask || indexArray.typecode == NPTypeCode.Int64 && indexArray.dtype.isnative
                            ? null : indexArray.astype(np.int64);
                        ScatterIndexed(source, _base, convertedIndices ?? indexArray, mask);
                    }
                }
                finally
                {
                    if (!ReferenceEquals(packed, values))
                        packed.Dispose();
                }
            }

            [NDAnchored]
            private void GatherElements(NDArray source, NDArray target, FlatPositions positions)
            {
                UnmanagedStorage input = source.Storage;
                UnmanagedStorage output = target.Storage;
                FlatCopyMode mode = GetFlatCopyMode(input, output);
                for (long i = 0; i < positions.Count; i++)
                    CopyFlatElement(input, Normalize(positions[i]), output, i, mode);
            }

            [NDAnchored]
            private void ScatterElements(NDArray source, NDArray target, FlatPositions positions, bool updateCursor)
            {
                UnmanagedStorage input = source.Storage;
                UnmanagedStorage output = target.Storage;
                FlatCopyMode mode = GetFlatCopyMode(input, output);
                long valueIndex = 0;
                long valueCount = source.size;
                for (long i = 0; i < positions.Count; i++)
                {
                    long position = Normalize(positions[i]);
                    CopyFlatElement(input, valueIndex, output, position, mode);
                    if (updateCursor)
                        _cursor = position;
                    if (++valueIndex == valueCount)
                        valueIndex = 0;
                }
            }

            [NDAnchored]
            private void ScatterIndexed(NDArray source, NDArray target, NDArray indices, bool mask)
            {
                UnmanagedStorage input = source.Storage;
                UnmanagedStorage output = target.Storage;
                FlatCopyMode mode = GetFlatCopyMode(input, output);
                long count = indices.size;
                long valueCount = source.size;
                long valueIndex = 0;
                for (long index = 0; index < count; index++)
                {
                    // NumPy reads each mask or native index after the previous write, even when it aliases the target.
                    if (mask && !indices.GetAtIndex<bool>(index))
                        continue;
                    long position = mask ? index : Normalize(indices.GetAtIndex<long>(index));
                    CopyFlatElement(input, valueIndex, output, position, mode);
                    if (!mask)
                        _cursor = position;
                    if (++valueIndex == valueCount)
                        valueIndex = 0;
                }
            }

            private enum FlatCopyMode { Raw, Swap, Convert }

            private static FlatCopyMode GetFlatCopyMode(UnmanagedStorage source, UnmanagedStorage target)
            {
                DType input = source.Descr;
                DType output = target.Descr;
                if (input.Meta.HasReferences)
                    return FlatCopyMode.Convert;
                if (source.ItemBytes != target.ItemBytes)
                    return FlatCopyMode.Convert;
                if (input == output)
                    return FlatCopyMode.Raw;
                if (input.isnative != output.isnative && input.newbyteorder("S") == output)
                    return FlatCopyMode.Swap;
                return FlatCopyMode.Convert;
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            private static unsafe void CopyFlatElement(UnmanagedStorage source, long from, UnmanagedStorage target, long to, FlatCopyMode mode)
            {
                if (mode == FlatCopyMode.Convert)
                {
                    target.SetAtIndex(source.GetAtIndex(from), to);
                    return;
                }

                int width = source.ItemBytes;
                if (width == 0)
                    return;
                byte* input = FlatAddress(source, from);
                byte* output = FlatAddress(target, to);
                if (mode == FlatCopyMode.Swap)
                    source.Descr.Meta.copyswapn(source.Descr, output, width, input, width, 1, swap: true);
                else
                    new ReadOnlySpan<byte>(input, width).CopyTo(new Span<byte>(output, width));
            }

            private static unsafe byte* FlatAddress(UnmanagedStorage storage, long index)
                => storage.UsesByteStrides
                    ? storage.BufferAddress + storage.Shape.TransformOffsetChecked(index, storage.ItemBytes)
                    : storage.BufferAddress + storage.Shape.TransformOffsetChecked(index) * storage.ItemBytes;
        }
    }
}
