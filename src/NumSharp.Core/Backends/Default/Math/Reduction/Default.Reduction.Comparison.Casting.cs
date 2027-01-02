using System;
using System.Buffers;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Kernels;
using NumSharp.Backends.Strings;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        private static bool CanCompareCastToBoolean(DType descriptor)
        {
            while (descriptor is not null)
            {
                if (descriptor.RecordLayout is { } layout)
                {
                    if (layout.Ordered.Length != 1)
                        return false;
                    descriptor = layout.Ordered[0].DType;
                }
                else if (descriptor.SubarrayLayout is { } subarray)
                {
                    if (subarray.Count == 0)
                        return false;
                    descriptor = subarray.BaseType;
                }
                else
                    return descriptor.typecode == NPTypeCode.Void ||
                        DTypeCasting.CanCastTypeTo(descriptor, DType.Boolean, NPY_CASTING.NPY_UNSAFE_CASTING);
            }
            return false;
        }

        private static bool ComparisonRequiresTransfer(NDArray array)
            => array.typecode is NPTypeCode.Void or NPTypeCode.String || IsTemporal(array.dtype) || !array.dtype.isnative;

        private static NDArray CastComparisonInput(NDArray input)
        {
            if (!ComparisonRequiresTransfer(input))
                return input.astype(DType.Boolean, 'K');

            NDArray result = input.TensorEngine.NewArray(DType.Boolean, NDIter.CopyAsShape(input.Shape, 'K'), fillZeros: false);
            try
            {
                CopyComparisonOutput(result, input);
                return result;
            }
            catch
            {
                result.Dispose();
                throw;
            }
        }

        private static unsafe void CopyComparisonOutput(NDArray output, NDArray source)
        {
            if (output.size == 0)
                return;
            if (!ComparisonRequiresTransfer(output) && !ComparisonRequiresTransfer(source))
            {
                UnmanagedStorage.Copyto(output, source, NPY_CASTING.NPY_UNSAFE_CASTING);
                return;
            }

            // Conversions are resolved once for the entire raw-array walk.
            NumPyReduceIterator.Transfer transfer = ResolveReductionTransfer(source.dtype, output.dtype,
                source.Storage.VStringSlice?.Allocator, output.Storage.VStringSlice?.Allocator);
            UnmanagedStorage.RawArrayAssignArray(output.Storage, source.Storage, null, (pointers, strides, count, _) =>
                transfer((byte*)pointers[0], strides[0], (byte*)pointers[1], strides[1], count));
        }

        private unsafe long InitializeComparisonReduction(NDArray result, NDArray input, bool[] flags, bool keepdims, byte* seed)
        {
            if (!ComparisonRequiresTransfer(result) && !ComparisonRequiresTransfer(input))
                return InitializeReduction(result, input, flags, keepdims, NPTypeCode.Boolean, seed);
            if (result.size == 0)
                return 0;
            if (seed is not null)
            {
                using NDArray scalar = NewArray(DType.Boolean, Shape.Scalar, fillZeros: false);
                *(byte*)scalar.Address = *seed;
                CopyComparisonOutput(result, scalar);
                return 0;
            }

            // PyArray_CopyInitialReduceValues copies from the original dtype into out before
            // the iterator reads its buffers. For a text out a false seed formats as "False"
            // and casts back to true on the first fill.
            Slice[] first = new Slice[flags.Length];
            for (int dim = 0; dim < first.Length; dim++)
                first[dim] = flags[dim] ? (keepdims ? new Slice(0, 1) : Slice.Index(0)) : Slice.All;
            Shape shape = input.Shape;
            Shape seedShape = first.Length == 0 ? shape : shape.Slice(first);
            using NDArray values = new(input.Storage.Alias(seedShape), input.TensorEngine, skipEngineResolve: true);
            CopyComparisonOutput(result, values);
            return result.size;
        }

        private static unsafe NumPyReduceIterator.Transfer ResolveReductionTransfer(DType source, DType destination,
            VStringAllocator sourceAllocator = null, VStringAllocator destinationAllocator = null)
        {
            if (source == destination && source.Meta is not VStringDTypeMeta)
                return (s, ss, d, ds, n) => source.Meta.copyswapn(source, d, ds, s, ss, n, swap: false);

            // NumPy's structured-to-scalar cast uses its single field and the first component of a subarray.
            // Multi-field descriptors were refused as unavailable casts at resolution.
            int sourceOffset = 0;
            while (source.RecordLayout is not null || source.SubarrayLayout is not null)
            {
                if (source.RecordLayout is { } layout)
                {
                    StructuredDTypeLayout.Field field = layout.Ordered[0];
                    source = field.DType;
                    sourceOffset += field.Offset;
                }
                else
                    source = source.SubarrayLayout.BaseType;
            }
            int destinationOffset = 0;
            while (destination.RecordLayout is not null || destination.SubarrayLayout is not null)
            {
                if (destination.RecordLayout is { } layout)
                {
                    StructuredDTypeLayout.Field field = layout.Ordered[0];
                    destination = field.DType;
                    destinationOffset += field.Offset;
                }
                else
                {
                    SubarrayDTypeLayout subarray = destination.SubarrayLayout;
                    if (subarray.Count > 1)
                    {
                        int width = subarray.BaseType.itemsize;
                        NumPyReduceIterator.Transfer broadcast = ResolveReductionTransfer(source, subarray.BaseType,
                            sourceAllocator, destinationAllocator);
                        return (s, ss, d, ds, n) =>
                        {
                            s += sourceOffset;
                            d += destinationOffset;
                            for (long i = 0; i < n; i++, s += ss, d += ds)
                                broadcast(s, 0, d, width, subarray.Count);
                        };
                    }
                    destination = subarray.BaseType;
                }
            }

            if (source.typecode == NPTypeCode.Void && destination == DType.Boolean)
            {
                int width = source.itemsize;
                return (s, ss, d, ds, n) =>
                {
                    s += sourceOffset;
                    d += destinationOffset;
                    for (long i = 0; i < n; i++, s += ss, d += ds)
                        *d = new ReadOnlySpan<byte>(s, width).ContainsAnyExcept((byte)0) ? (byte)1 : (byte)0;
                };
            }
            if (source.typecode == NPTypeCode.Void && destination.typecode != NPTypeCode.Void)
                throw new ValueError("setting an array element with a sequence");

            bool swapSource = !source.isnative;
            bool swapDestination = !destination.isnative;
            DType nativeSource = swapSource ? source.WithByteOrder(DType.NPY_NATIVE) : source;
            DType nativeDestination = swapDestination ? destination.WithByteOrder(DType.NPY_NATIVE) : destination;
            if (swapSource != swapDestination && nativeSource == nativeDestination)
                return (s, ss, d, ds, n) => source.Meta.copyswapn(source, d + destinationOffset, ds,
                    s + sourceOffset, ss, n, swap: true);
            NumPyReduceIterator.Transfer native = ResolveNativeReductionTransfer(nativeSource, nativeDestination, sourceAllocator, destinationAllocator);
            if (swapSource)
                return (s, ss, d, ds, n) => TransferSwappedReductionData(s + sourceOffset, ss, d + destinationOffset,
                    ds, n, source, destination, swapDestination, native);
            if (swapDestination)
                return (s, ss, d, ds, n) =>
                {
                    d += destinationOffset;
                    native(s + sourceOffset, ss, d, ds, n);
                    destination.Meta.copyswapn(destination, d, ds, null, 0, n, swap: true);
                };
            if (sourceOffset == 0 && destinationOffset == 0)
                return native;
            return (s, ss, d, ds, n) => native(s + sourceOffset, ss, d + destinationOffset, ds, n);
        }

        private static unsafe NumPyReduceIterator.Transfer ResolveNativeReductionTransfer(DType source, DType destination,
            VStringAllocator sourceAllocator, VStringAllocator destinationAllocator)
        {
            if (destination.typecode == NPTypeCode.Void)
            {
                int width = destination.itemsize;
                int copied = Math.Min(source.itemsize, width);
                return (s, ss, d, ds, n) =>
                {
                    for (long i = 0; i < n; i++, s += ss, d += ds)
                    {
                        Span<byte> output = new(d, width);
                        new ReadOnlySpan<byte>(s, copied).CopyTo(output);
                        output[copied..].Clear();
                    }
                };
            }
            if (IsTemporal(source) && destination.Meta is StringDTypeMeta ||
                IsTemporal(destination) && source.Meta is StringDTypeMeta)
                return TemporalTextComparisonTransfer(source, destination);
            if (IsTemporal(source) && destination.typecode != NPTypeCode.String ||
                IsTemporal(destination) && source.typecode != NPTypeCode.String)
            {
                TemporalReductionCast transfer = new(source, destination);
                return transfer.Run;
            }
            NDCastInfo cast = DTypeCasting.GetDTypeTransferFunction(false, -1, -1, source, destination,
                moveReferences: false, out _, sourceAllocator, destinationAllocator);
            return cast.Run;
        }

        private static unsafe void TransferSwappedReductionData(byte* src, long srcStride, byte* dst, long dstStride, long count,
            DType source, DType destination, bool swapDestination, NumPyReduceIterator.Transfer transfer)
        {
            const int stackBytes = 256;
            int width = source.itemsize;
            int elements = Math.Max(1, stackBytes / width);
            bool packWords = source.Meta is LegacyBuiltinDTypeMeta && width is 2 or 4 or 8 && srcStride != width;
            byte[] rental = width > stackBytes ? ArrayPool<byte>.Shared.Rent(width) : null;
            Span<byte> scratch = rental is null ? stackalloc byte[elements * width] : rental.AsSpan(0, width);
            try
            {
                fixed (byte* buffer = scratch)
                {
                    for (long done = 0; done < count; done += elements)
                    {
                        int chunk = (int)Math.Min(elements, count - done);
                        byte* first = src + done * srcStride;
                        if (packWords)
                        {
                            // Pack the unaligned words into an independent tile and swap it with the contiguous kernel.
                            DirectILKernelGenerator.AssignRaw1D(buffer, width, first, srcStride, chunk, width);
                            source.Meta.copyswapn(source, buffer, width, null, 0, chunk, swap: true);
                        }
                        else
                            source.Meta.copyswapn(source, buffer, width, first, srcStride, chunk, swap: true);
                        transfer(buffer, width, dst + done * dstStride, dstStride, chunk);
                    }
                }
                if (swapDestination)
                    destination.Meta.copyswapn(destination, dst, dstStride, null, 0, count, swap: true);
            }
            finally
            {
                if (rental is not null)
                    ArrayPool<byte>.Shared.Return(rental);
            }
        }
    }
}
