using System;
using System.Numerics;

namespace NumSharp.Interop
{
    /// <summary>Managed representation of the pointer and layout exposed by NumPy's array ctypes property.</summary>
    public sealed class NDArrayCtypes : IDisposable
    {
        private readonly NDArrayInterface _lease;

        internal NDArrayCtypes(NDArray source) => _lease = new NDArrayInterface(source, includeDescriptor: false);

        internal static bool IsCScalar(NPTypeCode type) => type is NPTypeCode.Boolean or NPTypeCode.SByte or NPTypeCode.Byte
            or NPTypeCode.Int16 or NPTypeCode.UInt16 or NPTypeCode.Int32 or NPTypeCode.UInt32 or NPTypeCode.Int64
            or NPTypeCode.UInt64 or NPTypeCode.Single or NPTypeCode.Double;

        /// <summary>The first byte address. Its lifetime is tied to this snapshot or an independently leased pointer.</summary>
        public nint data => _lease.data.pointer;

        /// <summary>The dimensions as native-sized integers, or null for a scalar.</summary>
        public nint[] shape => shape_as<nint>();

        /// <summary>The byte strides as native-sized integers, or null for a scalar.</summary>
        public nint[] strides => strides_as<nint>();

        /// <summary>True when writes through the address would violate the source array's writeability flag.</summary>
        public bool read_only => _lease.ReadOnly;

        /// <summary>The descriptor of the native buffer.</summary>
        public DType dtype => _lease.Descriptor;

        /// <summary>Casts the address to a raw unmanaged pointer with its own storage lease.</summary>
        /// <remarks>The cast does not change the data or check its dtype, alignment, writeability or contiguity.</remarks>
        public NDArrayPointer<T> data_as<T>() where T : unmanaged => new NDArrayPointer<T>(_lease.RetainAddress());

        /// <summary>Converts the dimensions to a specified unmanaged integer type, or returns null for a scalar.</summary>
        public T[] shape_as<T>() where T : unmanaged, IBinaryInteger<T> => ConvertMetadata<T>(_lease.Dimensions, 1);

        /// <summary>Converts the byte strides to a specified unmanaged integer type, or returns null for a scalar.</summary>
        public T[] strides_as<T>() where T : unmanaged, IBinaryInteger<T> => ConvertMetadata<T>(_lease.ElementStrides, _lease.StrideUnit);

        /// <summary>A byte pointer with its own storage lease, for passing to a native call.</summary>
        public NDArrayPointer<byte> _as_parameter_ => data_as<byte>();

        private static T[] ConvertMetadata<T>(ReadOnlySpan<long> source, int strideUnit) where T : unmanaged, IBinaryInteger<T>
        {
            if (source.IsEmpty)
                return null;
            T[] result = new T[source.Length];
            for (int axis = 0; axis < result.Length; axis++)
                result[axis] = T.CreateTruncating(checked(source[axis] * strideUnit));
            return result;
        }

        /// <summary>Releases this snapshot's storage lease.</summary>
        public void Dispose() => _lease.Dispose();
    }

    /// <summary>An unmanaged pointer with an independent lease on the array's storage.</summary>
    public sealed class NDArrayPointer<T> : IDisposable where T : unmanaged
    {
        private readonly NDArrayInterface _lease;

        internal NDArrayPointer(NDArrayInterface lease) => _lease = lease;

        internal NDArrayInterface RetainBuffer() => _lease.RetainAddress();

        /// <summary>The untyped first byte address.</summary>
        public nint address => _lease.data.pointer;

        /// <summary>The cast address. Keep this lease alive and undisposed while native code uses it.</summary>
        public unsafe T* pointer => (T*)address;

        /// <summary>Releases this pointer's storage lease.</summary>
        public void Dispose() => _lease.Dispose();
    }
}
