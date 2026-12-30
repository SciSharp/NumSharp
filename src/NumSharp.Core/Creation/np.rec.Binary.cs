using System;
using System.Collections.Generic;
using System.IO;
using NumSharp.Backends.Unmanaged;
using NumSharp.IO;

namespace NumSharp
{
    public static partial class np
    {
        public static partial class rec
        {
            /// <summary>
            /// Creates a record view of binary data. Use read-only memory for the
            /// semantics of Python bytes, or writable memory for a bytearray.
            /// </summary>
            public static NDRecArray fromstring(object datastring, DType dtype = null, Shape? shape = null,
                long offset = 0, object formats = null, object names = null, IReadOnlyList<string> titles = null,
                bool aligned = false, string byteorder = null)
            {
                RequireBinaryRecordDType(dtype, formats, nameof(fromstring));
                DType descriptor = BinaryRecordDType(dtype, formats, names, titles, aligned, byteorder);
                if (datastring is null)
                    throw new TypeError(shape.HasValue
                        ? "a bytes-like object is required, not 'NoneType'" : "object of type 'NoneType' has no len()");
                Shape dimensions = shape ?? InferRecordBufferShape(datastring, descriptor.itemsize, offset);
                using NDArray array = ndarray(dimensions, descriptor, datastring, offset);
                return RecordArrayOver(array.Storage);
            }

            /// <summary>
            /// Reads binary records from a path or from the current position of a
            /// seekable stream. A caller-owned stream stays open.
            /// </summary>
            public static NDRecArray fromfile(object fd, DType dtype = null, Shape? shape = null,
                long offset = 0, object formats = null, object names = null, IReadOnlyList<string> titles = null,
                bool aligned = false, string byteorder = null)
            {
                RequireBinaryRecordDType(dtype, formats, nameof(fromfile));
                Shape dimensions = shape ?? Shape.Vector(-1);
                if (fd is Stream input)
                    return ReadRecordFile(input, dimensions, offset, dtype, formats, names, titles, aligned, byteorder);
                if (fd is not string path)
                    throw new TypeError($"expected str, bytes or os.PathLike object, not {NDBuffer.PythonTypeName(fd)}");
                using FileStream file = NDFileShare.OpenRead(path);
                return ReadRecordFile(file, dimensions, offset, dtype, formats, names, titles, aligned, byteorder);
            }

            private static Shape InferRecordBufferShape(object buffer, int itemSize, long offset)
            {
                long length = buffer switch
                {
                    NDArray ndarray when ndarray.ndim > 0 => ndarray.Shape.dimensions[0],
                    NDArray => throw new TypeError("len() of unsized object"),
                    MemoryView memory when memory.ndim > 0 => memory.obj.Shape.dimensions[0],
                    MemoryView => throw new TypeError("0-dim memory has no length"),
                    ReadOnlyMemory<byte> bytes => bytes.Length,
                    Memory<byte> bytes => bytes.Length,
                    ArraySegment<byte> bytes => bytes.Count,
                    Array array => array.GetLongLength(0),
                    _ => throw new TypeError($"a bytes-like object is required, not '{NDBuffer.PythonTypeName(buffer)}'")
                };
                if (itemSize == 0)
                    throw new ZeroDivisionError("integer division or modulo by zero");
                if (length < offset)
                {
                    // A floor result of -1 reaches ndarray's inference path. Its
                    // C division truncates toward zero for a short overrun.
                    if (offset - length <= itemSize)
                        return Shape.Vector(-1);
                    throw new ValueError(AllocationGuard.NegativeDimensionsMessage);
                }
                if (offset < 0)
                    throw new ValueError("offset must be non-negative");
                return Shape.Vector((length - offset) / itemSize);
            }

            private static unsafe NDRecArray ReadRecordFile(Stream input, Shape shape, long offset, DType dtype,
                object formats, object names, IReadOnlyList<string> titles, bool aligned, string byteorder)
            {
                if (!input.CanSeek)
                    throw new OSError("File or stream is not seekable.");
                if (offset > 0)
                    input.Seek(offset, SeekOrigin.Current);
                long remaining = input.Length - input.Position;
                DType descriptor = BinaryRecordDType(dtype, formats, names, titles, aligned, byteorder);
                long[] dims = RecordFileDimensions(shape.dimensions, descriptor.itemsize, remaining);
                AllocationGuard.CheckDimensions(dims, Math.Max(descriptor.itemsize, 1));
                Shape layout = new(dims, copy: false);
                long bytes = layout.size * descriptor.itemsize;
                if (bytes > remaining)
                    throw new ValueError("Not enough bytes left in file for specified shape and type.");

                NDRecArray array = new(descriptor, layout, fillZeros: false);
                try
                {
                    if (ArrayFileIO.ReadInto(input, array.Storage.Address, bytes) != bytes)
                        throw new OSError("Didn't read as many bytes as expected");
                    if (layout.size == 0)
                        array.Storage.SetShapeUnsafe(new Shape(dims, new long[dims.Length], 0, 0));
                    array.MarkExplicitZeroDimArray();
                    return array;
                }
                catch
                {
                    array.Dispose();
                    throw;
                }
            }

            private static long[] RecordFileDimensions(long[] dimensions, int itemSize, long remaining)
            {
                int inferred = Array.IndexOf(dimensions, -1L);
                if (inferred < 0)
                {
                    if (itemSize > 0 && Shape.MultiplyListWrapping(dimensions) < 0 &&
                        Array.Exists(dimensions, static length => length < 0))
                        throw new ValueError("list.index(x): x not in list");
                    return dimensions;
                }

                long[] result = (long[])dimensions.Clone();
                result[inferred] = 1;
                AllocationGuard.CheckDimensions(result, Math.Max(itemSize, 1));
                long rowBytes = Shape.GetSize(result) * itemSize;
                if (rowBytes == 0 || remaining < 0)
                    throw new ValueError(AllocationGuard.NegativeDimensionsMessage);
                result[inferred] = remaining / rowBytes;
                return result;
            }

            private static DType BinaryRecordDType(DType dtype, object formats, object names,
                IReadOnlyList<string> titles, bool aligned, string byteorder)
            {
                DType descriptor = dtype ?? RecordDtype(null, formats, names, titles, aligned, byteorder);
                if (descriptor.hasobject)
                    throw new ValueError(
                        $"Cannot create record array for dtype {descriptor}. Arrays containing references are not supported.");
                return AsRecordDType(descriptor);
            }

            private static DType AsRecordDType(DType descriptor)
            {
                if (descriptor.Meta is VStringDTypeMeta)
                    throw new ValueError("invalid itemsize in generic type tuple");
                return descriptor.typecode == NPTypeCode.Void ? descriptor : DTypeRegistry.Void.Descr(descriptor.itemsize);
            }

            private static void RequireBinaryRecordDType(DType dtype, object formats, string method)
            {
                if (dtype is null && formats is null)
                    throw new TypeError($"{method}() needs a 'dtype' or 'formats' argument");
            }
        }
    }
}
