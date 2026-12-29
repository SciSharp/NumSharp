using System;
using System.Runtime.InteropServices;
using System.Threading;

namespace NumSharp.Interop
{
    /// <summary>Owns one native DLPack managed tensor until it is transferred to a consumer.</summary>
    public sealed unsafe class DLPackCapsule : IDisposable
    {
        private nint _pointer;
        private int _claimed;

        /// <summary>Whether the pointer uses DLPack's versioned managed-tensor ABI.</summary>
        public bool IsVersioned { get; }

        private DLPackCapsule(nint pointer, bool versioned)
        {
            _pointer = pointer;
            IsVersioned = versioned;
        }

        /// <summary>Takes ownership of a producer's <c>DLManagedTensor</c> or <c>DLManagedTensorVersioned</c>.</summary>
        /// <remarks>The pointer must refer to a live native structure of the stated ABI. Provide each pointer to one owner only.</remarks>
        public static DLPackCapsule TakeOwnership(nint pointer, bool versioned = false)
        {
            if (pointer == 0)
                throw new ArgumentNullException(nameof(pointer));
            return new DLPackCapsule(pointer, versioned);
        }

        /// <summary>Transfers the pointer to a native consumer, which then owns its deleter.</summary>
        public nint Detach()
        {
            Claim();
            return Interlocked.Exchange(ref _pointer, 0);
        }

        /// <summary>Calls the producer's deleter if the tensor has not been transferred.</summary>
        public void Dispose()
        {
            if (Interlocked.Exchange(ref _claimed, 1) == 0)
                ReleaseClaimed();
            GC.SuppressFinalize(this);
        }

        ~DLPackCapsule() => ReleaseClaimed();

        internal nint Claim()
        {
            if (Interlocked.Exchange(ref _claimed, 1) != 0)
                throw new ValueError("DLPack tensor has already been consumed or disposed.");
            GC.SuppressFinalize(this);
            return _pointer;
        }

        internal void ReleaseClaimed()
        {
            nint pointer = Interlocked.Exchange(ref _pointer, 0);
            if (pointer == 0)
                return;
            if (IsVersioned)
            {
                DLManagedTensorVersioned* tensor = (DLManagedTensorVersioned*)pointer;
                if (tensor->Deleter != null)
                    tensor->Deleter(tensor);
            }
            else
            {
                DLManagedTensor* tensor = (DLManagedTensor*)pointer;
                if (tensor->Deleter != null)
                    tensor->Deleter(tensor);
            }
        }
    }

    /// <summary>A producer that exports an array through the DLPack protocol.</summary>
    public interface IDLPackProvider
    {
        /// <summary>Creates a new single-use capsule for this producer's array.</summary>
        DLPackCapsule __dlpack__(int? stream = null, (int major, int minor)? max_version = null,
            (int device_type, int device_id)? dl_device = null, bool? copy = null);

        /// <summary>Gets the DLPack device type and ordinal of the array.</summary>
        (int device_type, int device_id) __dlpack_device__();
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct DLDevice
    {
        internal int Type;
        internal int Id;
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct DLDataType
    {
        internal byte Code;
        internal byte Bits;
        internal ushort Lanes;
    }

    [StructLayout(LayoutKind.Sequential)]
    internal unsafe struct DLTensor
    {
        internal void* Data;
        internal DLDevice Device;
        internal int NDim;
        internal DLDataType DType;
        internal long* Shape;
        internal long* Strides;
        internal ulong ByteOffset;
    }

    [StructLayout(LayoutKind.Sequential)]
    internal unsafe struct DLManagedTensor
    {
        internal DLTensor Tensor;
        internal nint Context;
        internal delegate* unmanaged[Cdecl]<DLManagedTensor*, void> Deleter;
    }

    [StructLayout(LayoutKind.Sequential)]
    internal unsafe struct DLManagedTensorVersioned
    {
        internal uint Major;
        internal uint Minor;
        internal nint Context;
        internal delegate* unmanaged[Cdecl]<DLManagedTensorVersioned*, void> Deleter;
        internal ulong Flags;
        internal DLTensor Tensor;
    }
}
