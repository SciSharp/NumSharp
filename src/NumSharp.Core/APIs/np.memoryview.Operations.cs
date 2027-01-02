using System;
using System.Collections;
using System.Collections.Generic;
using NumSharp.Backends;
using NumSharp.Backends.Unmanaged;

namespace NumSharp
{
    public static partial class np
    {
        public sealed unsafe partial class MemoryView
        {
            private readonly long[] _projectedStrides;

            private MemoryView(MemoryView parent, UnmanagedStorage storage, string format,
                bool formatted, long[] projectedStrides = null)
            {
                _array = parent.obj;
                _exporter = parent.Exporter;
                _readonly = parent.@readonly;
                _flags = formatted ? BufferFlags.FullReadOnly : BufferFlags.Indirect;
                _format = format;
                _storage = storage;
                _bytes = checked(storage.Shape.size * storage.Descr.itemsize);
                _projectedStrides = projectedStrides;
                IArraySlice owner = storage.BufferOwner;
                if (owner is null || !owner.TryAddRef())
                    throw new ValueError("operation forbidden on released memoryview object");
                _lease = owner;
            }

            private MemoryView(MemoryView parent)
            {
                UnmanagedStorage snapshot = parent.Snapshot;
                _array = parent._array;
                _exporter = parent._exporter;
                _readonly = true;
                _flags = parent._flags & ~BufferFlags.Writable;
                _format = parent._format;
                _scalarBytes = parent._scalarBytes;
                _bytes = parent._bytes;
                _storage = snapshot;
                _projectedStrides = parent._projectedStrides;
                IArraySlice owner = snapshot.BufferOwner;
                if (owner is null || !owner.TryAddRef())
                    throw new ValueError("operation forbidden on released memoryview object");
                _lease = owner;
            }

            /// <summary>Retains an independently releasable read-only view of the same bytes and layout.</summary>
            public MemoryView toreadonly() => new(this);

            /// <summary>Returns the exported values as a scalar or nested arrays in logical index order.</summary>
            public object tolist()
            {
                UnmanagedStorage snapshot = Snapshot;
                int rank = ndim;
                if (!IsByteExport && NativeFormatCode(_format) != 'c')
                    ValidateElementFormat();
                byte* address = snapshot.DataAddress;
                object result;
                if (rank == 0)
                    result = IsByteExport && _bytes == 0 ? (byte)0 : ListElement(snapshot, address);
                else if (_scalarBytes)
                {
                    object[] values = NewList(_bytes);
                    for (int i = 0; i < values.Length; i++)
                        values[i] = address[i];
                    result = values;
                }
                else
                    result = ListAxis(snapshot, address, 0);
                GC.KeepAlive(this);
                return result;
            }

            private object[] ListAxis(UnmanagedStorage snapshot, byte* address, int axis)
            {
                Shape layout = snapshot.Shape;
                object[] values = NewList(layout.dimensions[axis]);
                long stride = layout.strides[axis] * snapshot.StrideUnit;
                if (axis + 1 == layout.NDim)
                {
                    for (int i = 0; i < values.Length; i++, address += stride)
                        values[i] = ListElement(snapshot, address);
                }
                else
                {
                    for (int i = 0; i < values.Length; i++, address += stride)
                        values[i] = ListAxis(snapshot, address, axis + 1);
                }
                return values;
            }

            private object ListElement(UnmanagedStorage snapshot, byte* address)
            {
                if (IsByteExport)
                    return snapshot.ItemBytes == 0 ? (byte)0 : *address;
                if (NativeFormatCode(_format) == 'c')
                    return new byte[] { *address };
                DType descriptor = snapshot.Descr;
                return descriptor.Meta.getitem(descriptor, address, snapshot.BufferOwner);
            }

            private static object[] NewList(long count)
                => count <= Array.MaxLength ? new object[count] : throw new OverflowError("memoryview: list is too large");

            /// <summary>Iterates a one-dimensional buffer in logical index order.</summary>
            public IEnumerator<object> GetEnumerator()
            {
                int rank = ndim;
                if (rank == 0)
                    throw new TypeError("invalid indexing of 0-dim memory");
                if (rank > 1)
                    throw new NotImplementedError("multi-dimensional sub-views are not implemented");
                if (!IsByteExport && NativeFormatCode(_format) != 'c')
                    ValidateElementFormat();
                return Enumerate(Length).GetEnumerator();
            }

            IEnumerator IEnumerable.GetEnumerator() => GetEnumerator();

            private IEnumerable<object> Enumerate(long count)
            {
                for (long index = 0; index < count; index++)
                    yield return ReadLinear(index);
            }

            private object ReadLinear(long index)
            {
                UnmanagedStorage snapshot = Snapshot;
                if (!IsByteExport && NativeFormatCode(_format) != 'c')
                    ValidateElementFormat();
                long offset = _scalarBytes ? index : index * snapshot.Shape.strides[0] * snapshot.StrideUnit;
                object result = ListElement(snapshot, snapshot.DataAddress + offset);
                GC.KeepAlive(this);
                return result;
            }

            /// <summary>Creates a first-axis buffer slice from a Python slice expression, such as <c>"::-2"</c>.</summary>
            public MemoryView slice(string range)
            {
                if (ndim == 0)
                    throw new TypeError("invalid indexing of 0-dim memory");
                Slice[] dimensions = Slice.ParseSlices(range);
                if (dimensions.Length != 1)
                    throw new NotImplementedError("multi-dimensional slicing is not implemented");
                return slice(dimensions[0]);
            }

            /// <summary>Creates a first-axis buffer slice with an independent lifetime.</summary>
            public MemoryView slice(Slice range)
            {
                if (ndim == 0)
                    throw new TypeError("invalid indexing of 0-dim memory");
                ArgumentNullException.ThrowIfNull(range);
                if (range.IsIndex || range.IsNewAxis || range.IsEllipsis)
                    throw new TypeError("memoryview: invalid slice key");

                long[] exportedStrides = strides;
                exportedStrides[0] = unchecked(exportedStrides[0] * range.Step);
                using NDArray scalarBytes = _scalarBytes ? CreateArrayAlias() : null;
                UnmanagedStorage source = scalarBytes?.Storage ?? Snapshot;
                UnmanagedStorage sliced = source.GetView(range);
                return new MemoryView(this, sliced, _format, Has(BufferFlags.Format), exportedStrides);
            }

            /// <summary>
            /// Reinterprets a C-contiguous export without copying. The source or destination format
            /// must be a byte format. Optionally reshapes the result during a cast to or from rank one.
            /// </summary>
            public MemoryView cast(string format, long[] shape = null)
            {
                if (format is null)
                    throw new TypeError("cast() argument 'format' must be str, not None");
                if (!c_contiguous)
                    throw new TypeError("memoryview: casts are restricted to C-contiguous views");
                int rank = ndim;
                if (_bytes == 0 && (shape is not null || rank != 1))
                    throw new TypeError("memoryview: cannot cast view with zeros in shape or strides");
                if (shape is not null)
                {
                    if (shape.Length > 64)
                        throw new ValueError("memoryview: number of dimensions must not exceed 64");
                    if (rank != 1 && shape.Length != 1)
                        throw new TypeError("memoryview: cast must be 1D -> ND or ND -> 1D");
                }

                char code = NativeFormatCode(format);
                DType dtype = code switch
                {
                    '?' => DType.Boolean,
                    'b' => DType.SByte,
                    'B' => DType.Byte,
                    'c' => DType.From("S1"),
                    'h' => DType.Int16,
                    'H' => DType.UInt16,
                    'i' => intc,
                    'I' => uintc,
                    'l' => DTypeRegistry.CLongIs32Bit ? DType.Int32 : DType.Int64,
                    'L' => DTypeRegistry.CLongIs32Bit ? DType.UInt32 : DType.UInt64,
                    'q' => longlong,
                    'Q' => ulonglong,
                    'n' => IntPtr.Size == 8 ? DType.Int64 : DType.Int32,
                    'N' or 'P' => IntPtr.Size == 8 ? DType.UInt64 : DType.UInt32,
                    'e' => DType.Half,
                    'f' => DType.Single,
                    'd' => DType.Double,
                    _ => throw new ValueError("memoryview: destination format must be a native single character format prefixed with an optional '@'"),
                };
                if (!IsByteFormat(code) && !IsByteFormat(NativeFormatCode(_format)))
                    throw new TypeError("memoryview: cannot cast between two non-byte formats");
                int width = dtype.itemsize;
                long count = _bytes / width;
                if (_bytes % width != 0)
                    throw new TypeError("memoryview: length is not a multiple of itemsize");
                Shape layout = shape is null ? Shape.Vector(count) : CheckCastShape(shape, count);

                using NDArray alias = ndarray(layout, dtype, this);
                return new MemoryView(this, alias.Storage, format, formatted: true);
            }

            private static Shape CheckCastShape(long[] dims, long expected)
            {
                long count = 1;
                foreach (long size in dims)
                {
                    if (size <= 0)
                        throw new ValueError("memoryview.cast(): elements of shape must be integers > 0");
                    if (count > nint.MaxValue / size)
                        throw new ValueError("memoryview.cast(): product(shape) > SSIZE_MAX");
                    count *= size;
                }
                if (count != expected)
                    throw new TypeError("memoryview: product(shape) * itemsize != buffer size");
                return new Shape(dims);
            }

            private static char NativeFormatCode(string format) => format.Length switch
            {
                1 => format[0],
                2 when format[0] == '@' => format[1],
                _ => '\0',
            };

            private static bool IsByteFormat(char code) => code is 'b' or 'B' or 'c';
        }
    }
}
