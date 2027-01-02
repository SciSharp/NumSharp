using System;
using System.Collections.Generic;
using NumSharp.Backends.Unmanaged;

namespace NumSharp.Interop
{
    /// <summary>A managed snapshot of NumPy's C array interface with a lease on the backing buffer.</summary>
    public sealed class NDArrayStruct : IDisposable
    {
        private readonly NDArrayInterface _layout;

        internal NDArrayStruct(NDArray source) => _layout = new NDArrayInterface(source);
        internal DType Descriptor => _layout.Descriptor;
        internal long Size => _layout.Size;
        internal bool ReadOnly => _layout.ReadOnly;
        internal bool Aligned => _layout.Aligned;
        internal IArraySlice AcquireOwner() => _layout.AcquireOwner();

        /// <summary>The protocol's array-interface structure version.</summary>
        public int two => 2;

        /// <summary>The number of dimensions.</summary>
        public int nd => _layout.Rank;

        /// <summary>The dtype kind character.</summary>
        public char typekind => Descriptor.kind;

        /// <summary>The number of bytes per item.</summary>
        public int itemsize => Descriptor.itemsize;

        /// <summary>The flags carried by the C array interface.</summary>
        public int flags => _layout.StructFlags;

        /// <summary>The dimensions, or null for rank zero.</summary>
        public long[] shape => nd == 0 ? null : _layout.shape;

        /// <summary>The exact byte strides, or null for rank zero.</summary>
        public long[] strides => nd == 0 ? null : _layout.CopyByteStrides();

        /// <summary>The view's first byte address.</summary>
        public nint data => _layout.data.pointer;

        /// <summary>The record descriptor when expressible as a field list, otherwise null.</summary>
        public IReadOnlyList<object> descr => _layout.StructDescr;

        /// <summary>Releases the buffer lease. The exported pointer must no longer be used.</summary>
        public void Dispose() => _layout.Dispose();
    }
}
