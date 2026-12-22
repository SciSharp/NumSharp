using System;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;

namespace NumSharp.Backends.Kernels;

/// <summary>
/// Same-dtype copies to an independent dense matrix or a row slice
/// of one. Offsets are part of the base pointers. Source strides and
/// destination pitch are in elements and may include broadcasts.
/// </summary>
internal static unsafe class MatrixCopy
{
    internal static bool TryFresh(NDArray dst, NDArray src)
    {
        if (src.ndim != 2 || src.size < 512 || src.typecode != dst.typecode ||
            src.typecode == NPTypeCode.String || !DirectILKernelGenerator.Enabled) return false;
        var s = src.Shape;
        int inner = dst.Shape.IsContiguous ? 1 : 0;
        int outer = 1 - inner;
        long rows = s.dimensions[outer], cols = s.dimensions[inner];
        long rs = s.strides[outer], cs = s.strides[inner];
        // A common flat layout already takes one memcpy.
        if (rows <= 1 || cols <= 1 || (cs == 1 && rs == cols)) return false;
        int size = src.dtypesize;
        Copy((byte*)src.Address + s.offset * size, rs, cs, (byte*)dst.Address, cols, rows, cols, size);
        return true;
    }

    internal static void Copy(byte* src, long rs, long cs, byte* dst, long pitch, long rows, long cols, int size)
    {
        if (rows == 0 || cols == 0) return;
        if (rs is 1 or -1 && cs != 0)
        {
            // Bound the number of active destination rows even when
            // the input is much wider than the L1 cache.
            long rowBytes = pitch * size;
            if (rs < 0)
            {
                src -= (rows - 1) * size;
                dst += (rows - 1) * rowBytes;
                rowBytes = -rowBytes;
            }
            for (long i = 0; i < rows; i += 32)
                DirectILKernelGenerator.TransposeTile(src + i * size, cs * size,
                    dst + i * rowBytes, rowBytes, Math.Min(32, rows - i), cols, size);
            return;
        }

        switch (size)
        {
            case 1: Rows((byte*)src, rs, cs, (byte*)dst, pitch, rows, cols); break;
            case 2: Rows((ushort*)src, rs, cs, (ushort*)dst, pitch, rows, cols); break;
            case 4: Rows((uint*)src, rs, cs, (uint*)dst, pitch, rows, cols); break;
            case 8: Rows((ulong*)src, rs, cs, (ulong*)dst, pitch, rows, cols); break;
            case 16: Rows((Vector128<byte>*)src, rs, cs, (Vector128<byte>*)dst, pitch, rows, cols); break;
            default: throw new NotSupportedException();
        }
    }

    private static void Rows<T>(T* src, long rs, long cs, T* dst, long pitch, long rows, long cols)
        where T : unmanaged
    {
        if (rs == 0 && cs == 0 && pitch == cols)
        {
            NumPyMinMaxReduce.FillRun(dst, 1, Unsafe.ReadUnaligned<T>(src), rows * cols);
        }
        else if (rs == 0)
        {
            // Copy a repeated row once, including a reversed or strided
            // source. All remaining transfers read a dense row.
            NumPyMinMaxReduce.CopyRun(dst, 1, src, cs, cols);
            long bytes = cols * sizeof(T);
            for (long i = 1; i < rows; i++)
                Buffer.MemoryCopy(dst, dst + i * pitch, bytes, bytes);
        }
        else if (cs == 0)
        {
            for (long i = 0; i < rows; i++)
                NumPyMinMaxReduce.FillRun(dst + i * pitch, 1, Unsafe.ReadUnaligned<T>(src + i * rs), cols);
        }
        else
        {
            for (long i = 0; i < rows; i++)
                NumPyMinMaxReduce.CopyRun(dst + i * pitch, 1, src + i * rs, cs, cols);
        }
    }
}
