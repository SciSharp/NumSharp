using System;
using System.Collections.Generic;
using System.Threading;
using NumSharp.Backends;
using NumSharp.Backends.Unmanaged;
using NumSharp.IO;

namespace NumSharp.Interop
{
    /// <summary>A snapshot of the version-3 array interface with a lease on the backing buffer.</summary>
    public sealed class NDArrayInterface : IDisposable
    {
        private IArraySlice _owner;
        private readonly Shape _shape;
        private readonly nint _address;
        private readonly int _strideUnit;

        internal DType Descriptor { get; }
        internal int StructFlags { get; }
        internal IReadOnlyList<object> StructDescr { get; }
        internal bool ReadOnly => !_shape.IsWriteable;
        internal long Size => _shape.size;
        internal int Rank => _shape.NDim;
        internal bool Aligned { get; }
        internal ReadOnlySpan<long> Dimensions => _shape.dimensions;
        internal ReadOnlySpan<long> ElementStrides => _shape.strides;
        internal int StrideUnit => _strideUnit;

        internal unsafe NDArrayInterface(NDArray source, bool includeDescriptor = true)
        {
            ObjectDisposedException.ThrowIf(source.IsDisposed, source);
            UnmanagedStorage storage = source.Storage;
            IArraySlice owner = storage.BufferOwner;
            if (owner is null || !owner.TryAddRef())
                throw new ObjectDisposedException(nameof(source));
            try
            {
                _shape = storage.Shape;
                _strideUnit = storage.StrideUnit;
                _address = (nint)storage.DataAddress;
                Descriptor = storage.Descr;
                if (!includeDescriptor)
                {
                    _owner = owner;
                    return;
                }
                if (Descriptor.typecode == NPTypeCode.Decimal)
                    throw new NotSupportedException("NumPy's array interface cannot represent System.Decimal storage.");
                typestr = Descriptor.str;
                if (Descriptor.RecordLayout is { } record)
                {
                    try
                    {
                        StructDescr = record.ArrayProtocolDescr();
                    }
                    catch (ValueError)
                    {
                        // NumPy falls back to a single void typestring for overlapping or out-of-order fields.
                    }
                }
                descr = StructDescr ?? new List<object>(1) { new PyTuple([string.Empty, typestr]) };
                // NumPy 2.5.4 clears the remaining C interface flags when a structured
                // descriptor can be exported.
                const ArrayFlags exported = ArrayFlags.C_CONTIGUOUS | ArrayFlags.F_CONTIGUOUS |
                    ArrayFlags.ALIGNED | ArrayFlags.WRITEABLE;
                int flags = _shape._flags & (int)exported;
                if (!storage.IsDataAligned)
                    flags &= ~(int)ArrayFlags.ALIGNED;
                Aligned = (flags & (int)ArrayFlags.ALIGNED) != 0;
                const int nativeByteOrder = 0x0200;
                // NPY_ARRAY_NOTSWAPPED tests the dtype's top-level byte order.
                StructFlags = StructDescr is null ? flags |
                    (Descriptor.byteorder is '|' or '=' || Descriptor.byteorder == DType.NPY_NATBYTE ? nativeByteOrder : 0) : 0;
                _owner = owner;
            }
            catch
            {
                owner.Release();
                throw;
            }
        }

        private NDArrayInterface(NDArrayInterface source)
        {
            _shape = source._shape;
            _address = source._address;
            _strideUnit = source._strideUnit;
            Descriptor = source.Descriptor;
            _owner = source.AcquireOwner();
        }

        internal NDArrayInterface RetainAddress() => new NDArrayInterface(this);

        internal unsafe long RemainingBytes
        {
            get
            {
                IArraySlice owner = Volatile.Read(ref _owner);
                ObjectDisposedException.ThrowIf(owner is null, this);
                Int128 offset = (Int128)(nuint)_address - (nuint)owner.Address;
                if (offset < 0 || offset > owner.BytesLength)
                    return 0;
                return owner.BytesLength - (long)offset;
            }
        }

        /// <summary>The view's first byte address and the read-only flag.</summary>
        public (nint pointer, bool read_only) data
        {
            get
            {
                ObjectDisposedException.ThrowIf(Volatile.Read(ref _owner) is null, this);
                return (_address, ReadOnly);
            }
        }

        /// <summary>The rank and extent of the array as captured at export.</summary>
        public long[] shape => _shape.Dimensions;

        /// <summary>Byte strides, or null for a C-contiguous array.</summary>
        public long[] strides => _shape.IsContiguous ? null : CopyByteStrides();

        /// <summary>The NumPy typestring, including byte order and item size.</summary>
        public string typestr { get; }

        /// <summary>Field tuples with padding, titles, nested layouts and subarray dimensions.</summary>
        public IReadOnlyList<object> descr { get; }

        /// <summary>The array-interface dictionary version.</summary>
        public int version => 3;

        internal long[] CopyByteStrides()
        {
            long[] byteStrides = _shape.Strides;
            for (int axis = 0; axis < byteStrides.Length; axis++)
                byteStrides[axis] = checked(byteStrides[axis] * _strideUnit);
            return byteStrides;
        }

        internal IArraySlice AcquireOwner()
        {
            IArraySlice owner = Volatile.Read(ref _owner);
            if (owner is null || !owner.TryAddRef())
                throw new ObjectDisposedException(nameof(NDArrayInterface));
            return owner;
        }

        /// <summary>Releases the buffer lease. The exported pointer must no longer be used.</summary>
        public void Dispose()
        {
            Interlocked.Exchange(ref _owner, null)?.Release();
            GC.SuppressFinalize(this);
        }

        ~NDArrayInterface() => _owner?.Abandon();
    }
}
