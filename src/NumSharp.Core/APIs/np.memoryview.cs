using System;
using System.Collections.Generic;
using System.Globalization;
using System.Threading;
using NumSharp.Backends;
using NumSharp.Backends.Unmanaged;

namespace NumSharp
{
    /// <summary>CPython buffer request flags accepted by the NumPy buffer protocol.</summary>
    [Flags]
    public enum BufferFlags
    {
        Simple = 0,
        Writable = 0x01,
        Format = 0x04,
        Dimensions = 0x08,
        Strides = 0x18,
        CContiguous = 0x38,
        FortranContiguous = 0x58,
        AnyContiguous = 0x98,
        Indirect = 0x118,
        FullReadOnly = 0x11c,
        Full = 0x11d
    }

    public static partial class np
    {
        /// <summary>
        /// A zero-copy export with a fixed element layout and an independent reference to the backing memory.
        /// Dispose the view when finished. A pointer is valid while the view remains open.
        /// </summary>
        public sealed unsafe partial class MemoryView : IDisposable, IEnumerable<object>
        {
            private UnmanagedStorage _storage;
            private NDArray _array;
            private object _exporter;
            private readonly BufferFlags _flags;
            private readonly bool _scalarBytes;
            private readonly bool _readonly;
            private readonly string _format;
            private readonly long _bytes;
            private IArraySlice _lease;

            internal MemoryView(NDArray array, object exporter, long flags, bool scalar)
            {
                ArgumentNullException.ThrowIfNull(array);
                ObjectDisposedException.ThrowIf(array.IsDisposed, array);
                if (flags < int.MinValue || flags > int.MaxValue)
                    throw new OverflowError("buffer flags out of range");

                _flags = (BufferFlags)flags;
                UnmanagedStorage snapshot = array.Storage.Alias();
                DType dtype = snapshot.Descr;
                Shape shape = snapshot.Shape;
                bool byteString = scalar && dtype.kind == 'S';
                _scalarBytes = byteString || (scalar && dtype.kind is 'M' or 'm');
                _readonly = scalar || !shape.IsWriteable;
                if (!scalar)
                {
                    if (Has(BufferFlags.CContiguous) && !shape.IsContiguous)
                        throw new ValueError("ndarray is not C-contiguous");
                    if (Has(BufferFlags.FortranContiguous) && !shape.IsFContiguous)
                        throw new ValueError("ndarray is not Fortran contiguous");
                    if (Has(BufferFlags.AnyContiguous) && !shape.IsContiguous && !shape.IsFContiguous)
                        throw new ValueError("ndarray is not contiguous");
                    if (!Has(BufferFlags.Strides) && !shape.IsContiguous)
                        throw new ValueError("ndarray is not C-contiguous");
                }
                if (Has(BufferFlags.Writable) && _readonly)
                {
                    if (scalar)
                        throw new BufferError(byteString ? "Object is not writable." : "scalar buffer is readonly");
                    throw new ValueError("buffer source array is read-only");
                }

                // Reference-backed cells have no independent interpretation as a byte buffer.
                if (dtype.Meta.HasReferences)
                    throw new ValueError($"cannot include dtype '{dtype.Meta.FullName}' in a buffer");
                _bytes = checked(shape.size * dtype.itemsize);
                _format = !_scalarBytes && Has(BufferFlags.Format) ? BufferFormat.Describe(snapshot, scalar) : "B";

                _array = array;
                _exporter = exporter;
                _storage = snapshot;
                IArraySlice owner = snapshot.BufferOwner;
                if (owner is null || !owner.TryAddRef())
                    throw new ObjectDisposedException(nameof(array));
                _lease = owner;
            }

            ~MemoryView() => Interlocked.Exchange(ref _lease, null)?.Abandon();

            /// <summary>The array backing this view, kept for source compatibility with existing buffer clients.</summary>
            public NDArray obj
            {
                get
                {
                    EnsureOpen();
                    return _array;
                }
            }

            /// <summary>The original exported object, including a masked array when its data are exported.</summary>
            public object Exporter
            {
                get
                {
                    EnsureOpen();
                    return _exporter;
                }
            }

            /// <summary>Size of each exported element in bytes.</summary>
            public int itemsize => _scalarBytes ? EnsureOpenAndReturn(1) : Snapshot.Descr.itemsize;

            /// <summary>Number of dimensions advertised by this request.</summary>
            public int ndim => _scalarBytes ? EnsureOpenAndReturn(1) : Has(BufferFlags.Dimensions) ? Snapshot.Shape.NDim : EnsureOpenAndReturn(0);

            /// <summary>Total logical bytes exported, including repeated elements in a broadcast view.</summary>
            public long nbytes
            {
                get
                {
                    EnsureOpen();
                    return _bytes;
                }
            }

            /// <summary>Whether the export permits writes.</summary>
            public bool @readonly
            {
                get
                {
                    EnsureOpen();
                    return _readonly;
                }
            }

            /// <summary>A copy of the exported dimensions.</summary>
            public long[] shape
            {
                get
                {
                    int rank = ndim;
                    if (_scalarBytes)
                        return [_bytes];
                    return rank == 0 ? Array.Empty<long>() : (long[])_storage.Shape.dimensions.Clone();
                }
            }

            /// <summary>Exported strides in bytes.</summary>
            public long[] strides
            {
                get
                {
                    int rank = ndim;
                    if (rank == 0)
                        return Array.Empty<long>();
                    if (_scalarBytes)
                        return [1];
                    if (_projectedStrides is not null)
                        return (long[])_projectedStrides.Clone();

                    Shape layout = _storage.Shape;
                    long[] result = new long[rank];
                    long stride = _storage.ItemBytes;
                    if (layout.IsContiguous && !(Has(BufferFlags.FortranContiguous) && layout.IsFContiguous))
                    {
                        for (int axis = rank - 1; axis >= 0; axis--)
                        {
                            result[axis] = stride;
                            stride = unchecked(stride * layout.dimensions[axis]);
                        }
                    }
                    else if (layout.IsFContiguous)
                    {
                        for (int axis = 0; axis < rank; axis++)
                        {
                            result[axis] = stride;
                            stride = unchecked(stride * layout.dimensions[axis]);
                        }
                    }
                    else
                    {
                        int unit = _storage.StrideUnit;
                        for (int axis = 0; axis < rank; axis++)
                            result[axis] = layout.strides[axis] * unit;
                    }
                    return result;
                }
            }

            /// <summary>The PEP 3118 format of the export, or B when a format was not requested.</summary>
            public string format
            {
                get
                {
                    EnsureOpen();
                    return _format;
                }
            }

            /// <summary>Whether this export has a C-contiguous layout.</summary>
            public bool c_contiguous => IsContiguous(fortran: false);

            /// <summary>Whether this export has a Fortran-contiguous layout.</summary>
            public bool f_contiguous => IsContiguous(fortran: true);

            /// <summary>Whether this export has either contiguous layout.</summary>
            public bool contiguous => c_contiguous || f_contiguous;

            private bool IsContiguous(bool fortran)
            {
                int rank = ndim;
                if (rank == 0 || _scalarBytes)
                    return true;
                Shape layout = _storage.Shape;
                if (rank == 1 && _projectedStrides is not null)
                    return layout.size == 1 || _projectedStrides[0] == itemsize;
                return fortran ? layout.IsFContiguous : layout.IsContiguous;
            }

            /// <summary>Pointer to the first logical element of the exported buffer.</summary>
            public void* Pointer => Snapshot.DataAddress;

            /// <summary>Address of the first logical element of the exported buffer.</summary>
            public IntPtr Address => (IntPtr)Pointer;

            /// <summary>First dimension of the export.</summary>
            public long Length => ndim == 0
                ? throw new TypeError("0-dim memory has no length")
                : _scalarBytes ? _bytes : _storage.Shape.dimensions[0];

            /// <summary>Reads or writes a single element through the captured layout.</summary>
            /// <remarks>Complex scalar stores through a real format project the real component. Python also emits ComplexWarning.</remarks>
            public object this[params long[] indices]
            {
                get
                {
                    if (IsByteExport)
                        return ReadByte(indices);
                    if (NativeFormatCode(_format) == 'c')
                        return new byte[] { ReadByte(indices) };
                    ValidateElementFormat();
                    object value = _storage.GetValue(ResolveCoords(indices));
                    GC.KeepAlive(this);
                    return value;
                }
                set
                {
                    if (@readonly)
                        throw new InvalidOperationException("cannot modify read-only memory");
                    char code = NativeFormatCode(_format);
                    if (IsByteExport)
                        WriteByte(ResolveCoords(indices), BufferValue.Byte(value));
                    else if (code == 'c')
                    {
                        long[] coordinates = ResolveCoords(indices);
                        if (value is not byte[] bytes)
                            throw new TypeError("memoryview: invalid type for format 'c'");
                        if (bytes.Length != 1)
                            throw new ValueError("memoryview: invalid value for format 'c'");
                        WriteByte(coordinates, bytes[0]);
                    }
                    else
                    {
                        ValidateElementFormat();
                        long[] coordinates = ResolveCoords(indices);
                        _storage.SetValue(BufferValue.Convert(value, _storage.Descr, code), coordinates);
                        GC.KeepAlive(this);
                    }
                }
            }

            private bool IsByteExport => !Has(BufferFlags.Format) || _scalarBytes;

            private byte ReadByte(long[] indices)
            {
                byte value = *ByteElement(ResolveCoords(indices));
                GC.KeepAlive(this);
                return value;
            }

            private void WriteByte(long[] coords, byte value)
            {
                *ByteElement(coords) = value;
                GC.KeepAlive(this);
            }

            private void ValidateElementFormat()
            {
                EnsureOpen();
                char code = NativeFormatCode(_format);
                if (code == '\0')
                    throw new NotImplementedError($"memoryview: unsupported format {_format}");
                if (code is not ('b' or 'B' or 'h' or 'H' or 'i' or 'I' or 'l' or 'L' or 'q' or 'Q'
                    or 'n' or 'N' or 'P' or '?' or 'e' or 'f' or 'd'))
                    throw new NotImplementedError($"memoryview: format {_format} not supported");
            }

            private long[] ResolveCoords(long[] indices)
            {
                int rank = ndim;
                int count = indices?.Length ?? 0;
                if (rank > 1 && count == 1)
                    throw new NotImplementedError("multi-dimensional sub-views are not implemented");
                if (count != rank)
                    throw new ArgumentException(string.Create(CultureInfo.InvariantCulture, $"cannot index {rank}-dimensional memory with {count} indices"));
                if (rank == 0)
                    return Array.Empty<long>();
                long[] coords = new long[rank];
                for (int axis = 0; axis < rank; axis++)
                {
                    long dim = _scalarBytes ? _bytes : _storage.Shape.dimensions[axis];
                    long index = indices[axis];
                    if (index < 0)
                        index += dim;
                    if ((ulong)index >= (ulong)dim)
                        throw new IndexOutOfRangeException(string.Create(CultureInfo.InvariantCulture, $"index out of bounds on dimension {axis + 1}"));
                    coords[axis] = index;
                }
                return coords;
            }

            private byte* ByteElement(long[] coords)
            {
                if (_bytes == 0)
                    throw new IndexOutOfRangeException("index out of bounds on dimension 1");
                byte* pointer = _storage.DataAddress;
                if (_scalarBytes)
                    return pointer + coords[0];
                Shape layout = _storage.Shape;
                int unit = _storage.StrideUnit;
                for (int axis = 0; axis < coords.Length; axis++)
                    pointer += coords[axis] * layout.strides[axis] * unit;
                return pointer;
            }

            /// <summary>Copies the logical byte stream in C, Fortran, or physical (A) order.</summary>
            public byte[] tobytes(string order = "C")
            {
                if (order is not (null or "C" or "F" or "A"))
                    throw new ValueError("order must be 'C', 'F' or 'A'");
                long length = nbytes;
                if (length > int.MaxValue)
                    throw new NotSupportedException(string.Create(CultureInfo.InvariantCulture, $"tobytes(): result of {length} bytes exceeds the maximum byte[] length ({int.MaxValue})."));
                if (length == 0)
                    return Array.Empty<byte>();

                bool fortran = order == "F" || order == "A" && f_contiguous && !c_contiguous;
                byte[] result = GC.AllocateUninitializedArray<byte>((int)length);
                fixed (byte* target = result)
                {
                    byte* source = _storage.DataAddress;
                    if (fortran ? f_contiguous : c_contiguous)
                        Buffer.MemoryCopy(source, target, length, length);
                    else
                        CopyStrided(source, target, fortran);
                }
                GC.KeepAlive(this);
                return result;
            }

            private void CopyStrided(byte* input, byte* output, bool fortran)
            {
                Shape layout = _storage.Shape;
                ReadOnlySpan<long> dimensions = layout.dimensions;
                ReadOnlySpan<long> strides = layout.strides;
                int rank = dimensions.Length;
                int unit = _storage.StrideUnit;
                int width = _storage.ItemBytes;
                Span<long> coord = stackalloc long[rank];
                long offset = 0;
                int first = fortran ? 0 : rank - 1;
                int step = fortran ? 1 : -1;
                for (long i = 0; i < layout.size; i++)
                {
                    Buffer.MemoryCopy(input + offset * unit, output + i * width, width, width);
                    for (int axis = first; (uint)axis < (uint)rank; axis += step)
                    {
                        offset += strides[axis];
                        if (++coord[axis] != dimensions[axis])
                            break;
                        offset -= coord[axis] * strides[axis];
                        coord[axis] = 0;
                    }
                }
            }

            /// <summary>The logical C-order bytes as a lower-case hexadecimal string.</summary>
            public string hex() => Convert.ToHexString(tobytes()).ToLowerInvariant();

            /// <summary>Releases this view's reference. Safe to call again.</summary>
            public void release() => Dispose();

            /// <inheritdoc/>
            public void Dispose()
            {
                IArraySlice owner = Interlocked.Exchange(ref _lease, null);
                _storage = null;
                _array = null;
                _exporter = null;
                owner?.Release();
                GC.SuppressFinalize(this);
            }

            private void EnsureOpen()
            {
                if (_lease is null)
                    throw new ValueError("operation forbidden on released memoryview object");
            }

            private int EnsureOpenAndReturn(int value)
            {
                EnsureOpen();
                return value;
            }

            internal UnmanagedStorage Snapshot
            {
                get
                {
                    EnsureOpen();
                    return _storage;
                }
            }

            private bool Has(BufferFlags bits) => (_flags & bits) == bits;

            private NDArray CreateArrayAlias()
            {
                if (NativeFormatCode(format) == 'P')
                    throw new ValueError($"'{_format}' is not a valid PEP 3118 buffer format string");
                if (IsByteExport)
                {
                    int width = itemsize;
                    if (width != 1)
                        throw new RuntimeError(FormattableString.Invariant(
                            $"Item size {width} for PEP 3118 buffer format string B does not match the dtype B item size 1."));
                    if (_scalarBytes || !Has(BufferFlags.Dimensions))
                        return ndarray(_scalarBytes ? Shape.Vector(_bytes) : Shape.Scalar, DType.Byte, this);
                }

                NDArray snapshot = new(Snapshot.Alias());
                if (_readonly)
                {
                    snapshot.Storage.WriteProtected = true;
                    snapshot.Storage.SetShapeUnsafe(snapshot.Shape.WithFlags(flagsToClear: ArrayFlags.WRITEABLE));
                }
                snapshot.MarkExplicitZeroDimArray();
                if (!IsByteExport || snapshot.dtype == DType.Byte)
                    return snapshot;
                using (snapshot)
                    return snapshot.view(DType.Byte);
            }

            /// <inheritdoc/>
            public override string ToString()
                => $"<NumSharp.MemoryView shape=[{string.Join(",", shape)}] format='{format}' readonly={@readonly}>";
        }
    }

    public partial class NDArray
    {
        /// <summary>Returns a disposable view of the array's memory, shape and PEP 3118 format.</summary>
        public np.MemoryView data => new(this, this, (int)BufferFlags.FullReadOnly, this is NDRecord);

        /// <summary>Exports the array or scalar under the requested CPython buffer flags.</summary>
        public np.MemoryView __buffer__(long flags)
        {
            bool scalar = IsNumPyScalar || this is NDRecord;
            if (scalar && dtype.@char is ('g' or 'G'))
                throw new NotSupportedException("Native long-double scalar buffer export is unavailable.");
            return new(this, this, flags, scalar);
        }

        /// <summary>Exports the array or scalar under the requested buffer flags.</summary>
        public np.MemoryView __buffer__(BufferFlags flags) => __buffer__((int)flags);
    }

    public partial class NDMaskedArray
    {
        /// <summary>Exports the underlying data bytes and layout. The mask is not part of the buffer.</summary>
        public np.MemoryView __buffer__(long flags) => new(_data, this, flags, scalar: false);

        /// <summary>Exports the underlying data bytes under the requested buffer flags.</summary>
        public np.MemoryView __buffer__(BufferFlags flags) => __buffer__((int)flags);
    }
}
