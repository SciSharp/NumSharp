using System;

namespace NumSharp.Backends.Iteration
{
    public static unsafe partial class NDIter
    {
        internal static void CopyVoid(UnmanagedStorage destination, UnmanagedStorage source, UnmanagedStorage mask = null)
        {
            NumSharpException.ThrowIfNotWriteable(destination.Shape);
            DType dtype = destination.Descr;
            if (dtype != source.Descr)
                throw new TypeError($"Cannot copy from {source.Descr.ToString(true)} to {dtype.ToString(true)}.");
            Shape output = destination.Shape;
            Shape input = source.Shape;
            int width = dtype.itemsize;
            if (!output.dimensions.AsSpan().SequenceEqual(input.dimensions))
                Shape.BroadcastTo(input, output);
            if (output.size == 0 || width == 0)
                return;

            if (mask is null && IsSameFlatLayout(input, output))
            {
                long bytes = checked(output.size * width);
                Buffer.MemoryCopy(source.Address + input.offset * width, destination.Address + output.offset * width, bytes, bytes);
                GC.KeepAlive(source);
                GC.KeepAlive(destination);
                return;
            }

            using NDArray owner = NDMemOverlap.StoragesMayShareMemory(source, destination) ? new NDArray(source) : null;
            using NDArray snapshot = owner?.copy('C');
            UnmanagedStorage.RawArrayAssignArray(destination, snapshot?.Storage ?? source, mask,
                (pointers, strides, count, _) => dtype.Meta.copyswapn(dtype, (byte*)pointers[1], strides[1],
                    (byte*)pointers[0], strides[0], count, swap: false));
        }
    }
}
