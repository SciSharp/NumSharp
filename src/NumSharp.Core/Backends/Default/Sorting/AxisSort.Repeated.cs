using System;
using NumSharp.Backends.Kernels;

namespace NumSharp.Backends.Sorting
{
    internal static unsafe partial class AxisSort
    {
        // Every line has the same source address and stride. Resolve all ties
        // once with the original sort/select kernel, including NaN payloads.
        internal static bool HasRepeatedLines(NDArray a, int axis)
            => a.ndim == 2 && a.size >= 2048 && a.Shape.strides[1 - axis] == 0 &&
               a.Shape.dimensions[1 - axis] >= 4 && a.Shape.dimensions[axis] >= 2;

        internal static NDArray CopyLine(NDArray a, int axis)
        {
            using var view = axis == 1 ? a["0,:"] : a[":,0"];
            return view.copy('C');
        }

        internal static NDArray RepeatLine(NDArray a, int axis, NDArray line, bool indices)
        {
            // Values follow copy('K'), whose fastest varying axis can be the
            // broadcast axis. Index results are C-order regardless of input.
            Shape shape = indices ? new Shape(a.Shape.dimensions, copy: false) : a.Shape.KeepOrder();
            var result = a.TensorEngine.NewArray(line.dtype, shape, false);
            long count = shape.dimensions[1 - axis];
            int width = line.itemsize;
            byte* src = (byte*)line.Address;
            byte* dst = (byte*)result.Address;
            if (shape.strides[axis] == 1)
            {
                long bytes = line.size * width;
                Buffer.MemoryCopy(src, dst, bytes, bytes);
                for (long done = 1; done < count; done *= 2)
                {
                    long block = Math.Min(done, count - done) * bytes;
                    Buffer.MemoryCopy(dst, dst + done * bytes, block, block);
                }
            }
            else
            {
                for (long i = 0; i < line.size; i++, dst += count * width)
                {
                    Buffer.MemoryCopy(src + i * width, dst, width, width);
                    ILKernelGenerator.ReplicateFirstElement(dst, count, width);
                }
            }
            GC.KeepAlive(line);
            return result;
        }
    }
}
