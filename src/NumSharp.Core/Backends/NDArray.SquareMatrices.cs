using System;
using System.Numerics;
using NumSharp.Backends.Kernels;
using NumSharp.Backends.Unmanaged;
using NumSharp.Backends.Unmanaged.Pooling;

namespace NumSharp
{
    public partial class NDArray
    {
        // A range always writes every element, so it can share the one
        // bounded fill slot with full and square matrices. Keep byte-swapped
        // or otherwise specialized descriptors on the ordinary allocator.
        internal static NDArray NewRangeBuffer(DType dtype, long length)
        {
            var shape = Shape.Vector(length);
            if (length >= SizeBucketedBufferPool.MaxPoolableBytes / sizeof(double) &&
                length <= SizeBucketedBufferPool.MaxFilledBytes / sizeof(double) &&
                !SizeBucketedBufferPool.GuardPagesEnabled)
            {
                if (ReferenceEquals(dtype, DType.Double)) return RentFillBuffer<double>(dtype, shape, out _);
                if (ReferenceEquals(dtype, DType.Int64)) return RentFillBuffer<long>(dtype, shape, out _);
                if (ReferenceEquals(dtype, DType.UInt64)) return RentFillBuffer<ulong>(dtype, shape, out _);
            }
            return new NDArray(dtype, shape, false);
        }

        // Share the existing one-entry cache with fully overwritten
        // numeric results. There is still only one slot across all
        // dtypes, subject to the same cap, pressure and ARC rules.
        internal static NDArray NewNumericOverwriteBuffer(NPTypeCode type, Shape shape, TensorEngine engine)
        {
            int itemSize = type.SizeOf();
            if (shape.size >= SizeBucketedBufferPool.MaxPoolableBytes / itemSize &&
                shape.size <= SizeBucketedBufferPool.MaxFilledBytes / itemSize &&
                shape.offset == 0 && (shape.IsContiguous || shape.IsFContiguous) &&
                !SizeBucketedBufferPool.GuardPagesEnabled)
            {
                return type switch
                {
                    NPTypeCode.Boolean => RentFillBuffer<bool>(type, shape, out _, engine),
                    NPTypeCode.Byte => RentFillBuffer<byte>(type, shape, out _, engine),
                    NPTypeCode.SByte => RentFillBuffer<sbyte>(type, shape, out _, engine),
                    NPTypeCode.Int16 => RentFillBuffer<short>(type, shape, out _, engine),
                    NPTypeCode.UInt16 => RentFillBuffer<ushort>(type, shape, out _, engine),
                    NPTypeCode.Char => RentFillBuffer<char>(type, shape, out _, engine),
                    NPTypeCode.Int32 => RentFillBuffer<int>(type, shape, out _, engine),
                    NPTypeCode.UInt32 => RentFillBuffer<uint>(type, shape, out _, engine),
                    NPTypeCode.Int64 => RentFillBuffer<long>(type, shape, out _, engine),
                    NPTypeCode.UInt64 => RentFillBuffer<ulong>(type, shape, out _, engine),
                    NPTypeCode.Half => RentFillBuffer<Half>(type, shape, out _, engine),
                    NPTypeCode.Single => RentFillBuffer<float>(type, shape, out _, engine),
                    NPTypeCode.Double => RentFillBuffer<double>(type, shape, out _, engine),
                    NPTypeCode.Decimal => RentFillBuffer<decimal>(type, shape, out _, engine),
                    NPTypeCode.Complex => RentFillBuffer<Complex>(type, shape, out _, engine),
                    _ => throw new NotSupportedException()
                };
            }
            return new NDArray((DType)type, shape, false, engine);
        }

        // Preserve the typed slice, descriptor and ordinary ARC ownership. Only fresh
        // dense outputs of a known, bounded size reach this allocator. Guard pages and
        // unbounded shapes continue through the regular allocating constructor.
        private static NDArray RentFillBuffer<T>(DType dtype, Shape shape, out bool zeroed,
            TensorEngine engine = null) where T : unmanaged
        {
            var a = new NDArray(dtype, engine ?? TensorEngine.Default);
            try
            {
                var block = new UnmanagedMemoryBlock<T>(shape.size, out zeroed);
                a.Storage.Allocate(new ArraySlice<T>(block), shape);
                a.Storage.SetLaneDescr(dtype);
                a.InitializeArc();
                return a;
            }
            catch (OutOfMemoryException ex) when (ex is not MemoryError)
            {
                throw new ArrayMemoryError(shape.dimensions, dtype, ex);
            }
        }

        // On the main diagonal a square has identical physical offsets in either order.
        // Stay below the ordinary bucket limit. Large sparse eyes and off-diagonals
        // still use the zero allocator and only touch the pages containing ones.
        private static unsafe NDArray SingleEye(DType dtype, Shape shape, int side)
        {
            bool zeroed = false;
            var a = shape.size * sizeof(float) >= OsVirtualMemory.ThresholdBytes
                ? RentFillBuffer<float>(dtype, shape, out zeroed)
                : new NDArray(dtype, shape, false);
            float* p = (float*)a.Storage.Address;
            if (!zeroed)
                SquareMatrixFill.ClearEye((byte*)p, (int)(shape.size * sizeof(float)));
            for (int i = 0; i < side; i++)
                p[i * (side + 1)] = 1f;
            return a;
        }

        private static NDArray SquareTriangle(DType dtype, Shape shape, int side) => dtype.GetTypeCode() switch
        {
            NPTypeCode.Boolean => SquareTriangle<bool>(dtype, shape, side),
            NPTypeCode.Byte => SquareTriangle<byte>(dtype, shape, side),
            NPTypeCode.SByte => SquareTriangle<sbyte>(dtype, shape, side),
            NPTypeCode.Int16 => SquareTriangle<short>(dtype, shape, side),
            NPTypeCode.UInt16 => SquareTriangle<ushort>(dtype, shape, side),
            NPTypeCode.Char => SquareTriangle<char>(dtype, shape, side),
            NPTypeCode.Half => SquareTriangle<Half>(dtype, shape, side),
            NPTypeCode.Int32 => SquareTriangle<int>(dtype, shape, side),
            NPTypeCode.UInt32 => SquareTriangle<uint>(dtype, shape, side),
            NPTypeCode.Int64 => SquareTriangle<long>(dtype, shape, side),
            NPTypeCode.UInt64 => SquareTriangle<ulong>(dtype, shape, side),
            NPTypeCode.Single => SquareTriangle<float>(dtype, shape, side),
            NPTypeCode.Double => SquareTriangle<double>(dtype, shape, side),
            NPTypeCode.Decimal => SquareTriangle<decimal>(dtype, shape, side),
            NPTypeCode.Complex => SquareTriangle<Complex>(dtype, shape, side),
            _ => throw new NotSupportedException()
        };

        private static unsafe NDArray SquareTriangle<T>(DType dtype, Shape shape, int side) where T : unmanaged
        {
            bool zeroed = false;
            var a = shape.size * sizeof(T) >= SizeBucketedBufferPool.MaxPoolableBytes
                ? RentFillBuffer<T>(dtype, shape, out zeroed)
                : new NDArray(dtype, shape, false);
            // Pack once using the actual storage descriptor. A byte-swapped request
            // still produces native storage, just like the generic ones-row route.
            var descr = a.dtype;
            T one = default;
            descr.Meta.setitem(descr, 1L, (byte*)&one, null);
            SquareMatrixFill.Triangle((T*)a.Storage.Address, side, one, zeroed);
            return a;
        }
    }
}
