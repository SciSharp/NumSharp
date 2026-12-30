using System;
using System.Diagnostics;
using NumSharp.Backends.Kernels;

namespace NumSharp.Backends.Iteration
{
    public static unsafe partial class NDIterBufferManager
    {
        private static void TransferNumericByteRun(byte* array, long arrayStride, NPTypeCode arrayType, int arraySize,
            byte* buffer, long bufferStride, NPTypeCode bufferType, int bufferSize, long count, bool toBuffer,
            bool swap, byte* mask, long maskStride)
        {
            Debug.Assert(count == 1 || bufferStride == bufferSize);
            if (mask == null || maskStride == 0)
            {
                if (mask == null || *mask != 0)
                    CopyNumericByteRun(array, arrayStride, arrayType, arraySize, buffer, bufferType, bufferSize,
                        count, toBuffer, swap);
                return;
            }

            // The write mask selects what is scattered from the potentially uninitialized output buffer.
            long end = 0;
            while (end < count)
            {
                while (end < count && mask[end * maskStride] == 0)
                    end++;
                long start = end;
                while (end < count && mask[end * maskStride] != 0)
                    end++;
                if (end != start)
                    CopyNumericByteRun(array + start * arrayStride, arrayStride, arrayType, arraySize,
                        buffer + start * bufferStride, bufferType, bufferSize, end - start, toBuffer, swap);
            }
        }

        private static void CopyNumericByteRun(byte* array, long arrayStride, NPTypeCode arrayType, int arraySize,
            byte* buffer, NPTypeCode bufferType, int bufferSize, long count, bool toBuffer, bool swap)
        {
            if (!swap && arrayStride % arraySize == 0)
            {
                long stride = arrayStride / arraySize;
                if (toBuffer)
                    CopyRunToBuffer(array, stride, arrayType, arraySize, buffer, bufferType, count);
                else
                    CopyRunFromBuffer(buffer, bufferType, bufferSize, array, stride, arrayType, count);
                return;
            }

            DType descriptor = swap ? DType.From(arrayType) : null;
            if (arrayType == bufferType && toBuffer)
            {
                // Pack unaligned items first. The contiguous dtype swap can then use its vector loop.
                DirectILKernelGenerator.AssignRaw1D(buffer, arraySize, array, arrayStride, count, arraySize);
                if (swap)
                    descriptor.Meta.copyswapn(descriptor, buffer, arraySize, null, 0, count, swap: true);
                return;
            }

            if (!swap && arrayType == bufferType)
            {
                DirectILKernelGenerator.AssignRaw1D(array, arrayStride, buffer, bufferSize, count, arraySize);
                return;
            }

            // A bounded tile makes a numeric cast see ordinary native contiguous operands. On write-back the tile
            // also keeps a byte swap away from neighboring fields or repeated destination offsets.
            const int scratchBytes = 512;
            byte* scratch = stackalloc byte[scratchBytes];
            int capacity = scratchBytes / arraySize;
            for (long offset = 0; offset < count; offset += capacity)
            {
                long n = Math.Min(capacity, count - offset);
                byte* arrayStart = array + offset * arrayStride;
                byte* bufferStart = buffer + offset * bufferSize;
                if (toBuffer)
                {
                    DirectILKernelGenerator.AssignRaw1D(scratch, arraySize, arrayStart, arrayStride, n, arraySize);
                    if (swap)
                        descriptor.Meta.copyswapn(descriptor, scratch, arraySize, null, 0, n, swap: true);
                    CopyRunToBuffer(scratch, 1, arrayType, arraySize, bufferStart, bufferType, n);
                }
                else
                {
                    CopyRunToBuffer(bufferStart, 1, bufferType, bufferSize, scratch, arrayType, n);
                    if (swap)
                        descriptor.Meta.copyswapn(descriptor, scratch, arraySize, null, 0, n, swap: true);
                    DirectILKernelGenerator.AssignRaw1D(arrayStart, arrayStride, scratch, arraySize, n, arraySize);
                }
            }
        }
    }
}
