using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using NumSharp.Backends;
using NumSharp.Backends.Unmanaged;

namespace NumSharp.Interop
{
    internal static unsafe class DLPackInterop
    {
        internal const int Cpu = 1;
        private const int MaxDimensions = 64;
        private const ulong ReadOnly = 1;
        private const ulong IsCopied = 2;

        [NDAnchored]
        internal static DLPackCapsule Export(NDArray array, bool versioned, bool copy)
        {
            ObjectDisposedException.ThrowIf(array.IsDisposed, array);
            if (!versioned && !copy && !array.Shape.IsWriteable)
                throw new BufferError("Cannot export readonly array since signalling readonly is unsupported by DLPack " +
                    "(supported by newer DLPack version).");
            if (array.ndim > MaxDimensions)
                throw new BufferError("maxdims of DLPack tensor is higher than the supported maxdims.");
            if (!copy && array.Storage.UsesByteStrides && !array.Shape.IsContiguous && array.size != 1)
            {
                Shape sourceLayout = array.Shape;
                int itemSize = array.dtypesize;
                for (int axis = 0; axis < sourceLayout.NDim; axis++)
                    if (itemSize != 0 && sourceLayout.dimensions[axis] != 1 && sourceLayout.strides[axis] % itemSize != 0)
                        throw new BufferError("DLPack only supports strides which are a multiple of itemsize.");
            }
            if (!array.dtype.isnative)
                throw new BufferError("DLPack only supports native byte order.");
            DLDataType dtype = ExportDType(array.dtype);

            // An ARC reference prevents caller disposal or finalization from invalidating the tensor's pointer.
            using NDArray copied = copy ? CopyForExport(array) : null;
            NDArray source = copied ?? array;
            Shape layout = source.Shape;
            IArraySlice lease = source.Storage.BufferOwner;
            if (lease is null || !lease.TryAddRef())
                throw new ObjectDisposedException(nameof(array));
            GCHandle handle = default;
            void* buffer = null;
            try
            {
                int headerSize = versioned ? sizeof(DLManagedTensorVersioned) : sizeof(DLManagedTensor);
                int headerBytes = (headerSize + sizeof(long) - 1) & ~(sizeof(long) - 1);
                int ndim = layout.NDim;
                buffer = NativeMemory.Alloc((nuint)(headerBytes + 2 * ndim * sizeof(long)));
                handle = GCHandle.Alloc(lease);
                long* dims = (long*)((byte*)buffer + headerBytes);
                long* strides = dims + ndim;
                for (int i = 0; i < ndim; i++)
                {
                    dims[i] = layout.dimensions[i];
                    strides[i] = source.Storage.UsesByteStrides ? layout.strides[i] / (dtype.Bits / 8) : layout.strides[i];
                }
                DLTensor tensor = new()
                {
                    Data = layout.size == 0 ? null : source.Storage.DataAddress,
                    Device = new DLDevice { Type = Cpu, Id = 0 },
                    NDim = ndim,
                    DType = dtype,
                    Shape = ndim == 0 ? null : dims,
                    Strides = ndim == 0 ? null : strides,
                };
                nint context = GCHandle.ToIntPtr(handle);
                if (versioned)
                    *(DLManagedTensorVersioned*)buffer = new DLManagedTensorVersioned
                    {
                        Major = 1, Context = context, Deleter = &FreeVersioned, Tensor = tensor,
                        Flags = (layout.IsWriteable ? 0UL : ReadOnly) | (copy ? IsCopied : 0UL)
                    };
                else
                    *(DLManagedTensor*)buffer = new DLManagedTensor
                    {
                        Tensor = tensor, Context = context, Deleter = &FreeLegacy
                    };
                return DLPackCapsule.TakeOwnership((nint)buffer, versioned);
            }
            catch
            {
                if (handle.IsAllocated)
                    handle.Free();
                NativeMemory.Free(buffer);
                lease.Release();
                throw;
            }
        }

        private static NDArray CopyForExport(NDArray array)
        {
            IArraySlice source = array.Storage.BufferOwner;
            if (source is null || !source.TryAddRef())
                throw new ObjectDisposedException(nameof(array));
            NDArray copied = null;
            try
            {
                copied = array.copy('K');
            }
            finally
            {
                try
                {
                    source.Release();
                }
                catch
                {
                    copied?.Dispose();
                    throw;
                }
            }
            return copied;
        }

        [UnmanagedCallersOnly(CallConvs = [typeof(CallConvCdecl)])]
        private static void FreeLegacy(DLManagedTensor* tensor) => FreeExport(tensor, tensor->Context);

        [UnmanagedCallersOnly(CallConvs = [typeof(CallConvCdecl)])]
        private static void FreeVersioned(DLManagedTensorVersioned* tensor) => FreeExport(tensor, tensor->Context);

        private static void FreeExport(void* tensor, nint context)
        {
            GCHandle handle = GCHandle.FromIntPtr(context);
            try
            {
                ((IArraySlice)handle.Target).Release();
            }
            catch
            {
                // A foreign buffer can supply a managed disposal callback. The DLPack deleter cannot return an error.
            }
            finally
            {
                handle.Free();
                NativeMemory.Free(tensor);
            }
        }

        internal static NDArray Import(DLPackCapsule capsule, bool? copy)
        {
            nint pointer = capsule.Claim();
            bool transferred = false;
            try
            {
                DLTensor tensor;
                ulong flags;
                if (capsule.IsVersioned)
                {
                    DLManagedTensorVersioned* managed = (DLManagedTensorVersioned*)pointer;
                    if (managed->Major > 1)
                        throw new BufferError("from_dlpack(): the exported DLPack major version is too high to be imported by this version of NumPy.");
                    if (managed->Major != 1)
                        throw new BufferError("Unsupported versioned DLPack tensor.");
                    tensor = managed->Tensor;
                    flags = managed->Flags;
                }
                else
                {
                    tensor = ((DLManagedTensor*)pointer)->Tensor;
                    flags = ReadOnly;
                }
                if (tensor.Device.Type != Cpu)
                    throw new BufferError("Unsupported device in DLTensor.");
                if (copy == false && (flags & IsCopied) != 0)
                    throw new BufferError("A copy was made even though copy=False.");
                if (tensor.DType.Lanes != 1)
                    throw new BufferError("Unsupported lanes in DLTensor dtype.");
                NPTypeCode type = ImportDType(tensor.DType);
                DType registered = null;
                if (type == NPTypeCode.Empty)
                {
                    registered = DLPackTypeRegistry.GetImport(tensor.DType.Code, tensor.DType.Bits)
                        ?? throw new BufferError("Unsupported dtype in DLTensor.");
                    ValidateRegisteredTransfer(registered);
                    type = registered.typecode;
                }
                int itemBytes = tensor.DType.Bits / 8;
                bool writable = (flags & ReadOnly) == 0;
                Shape layout = ImportLayout(tensor, itemBytes, writable, out void* address);
                IArraySlice slice;
                if (type is NPTypeCode.String or NPTypeCode.Void)
                {
                    ArraySlice<byte> bytes = new(new UnmanagedMemoryBlock<byte>((byte*)address,
                        checked(layout.bufferSize * itemBytes), capsule.ReleaseClaimed));
                    slice = type == NPTypeCode.String ? new StringArraySlice(bytes, registered)
                        : new VoidArraySlice(bytes, registered, layout.bufferSize);
                }
                else
                {
                    slice = ArraySlice.WrapOwned(type, address, layout.bufferSize, capsule.ReleaseClaimed);
                }
                // A DLPack capsule itself does not expose a writable buffer for re-enabling a cleared flag.
                UnmanagedStorage storage = UnmanagedStorage.OverExternalBuffer(slice, layout, writeProtected: true, registered);
                NDArray array = new NDArray(storage).MarkExplicitZeroDimArray();
                transferred = true;
                if (copy != true || (flags & IsCopied) != 0)
                    return array;
                using (array)
                    return array.copy('K').MarkExplicitZeroDimArray();
            }
            finally
            {
                if (!transferred)
                    capsule.ReleaseClaimed();
            }
        }

        private static Shape ImportLayout(DLTensor tensor, int itemBytes, bool writable, out void* address)
        {
            int ndim = tensor.NDim;
            if (ndim < 0 || ndim > MaxDimensions)
                throw new BufferError("maxdims of DLPack tensor is higher than the supported maxdims.");
            if (ndim != 0 && tensor.Shape == null)
                throw new BufferError("A DLPack tensor with dimensions must have a shape.");
            long[] dims = ndim == 0 ? Array.Empty<long>() : new ReadOnlySpan<long>(tensor.Shape, ndim).ToArray();
            bool empty = false;
            foreach (long dim in dims)
            {
                if (dim < 0)
                    throw new BufferError("A DLPack tensor cannot have a negative dimension.");
                empty |= dim == 0;
            }
            if (!empty && tensor.Data == null)
                throw new BufferError("A nonempty DLPack tensor must have data.");
            AllocationGuard.CheckDimensions(dims, itemBytes);
            long[] strides = tensor.Strides == null
                ? new Shape(dims, copy: false).strides
                : new ReadOnlySpan<long>(tensor.Strides, ndim).ToArray();

            try
            {
                long lower = 0, upper = 0;
                foreach (long stride in strides)
                    _ = checked(stride * itemBytes);
                if (!empty)
                {
                    for (int i = 0; i < ndim; i++)
                    {
                        long last = checked((dims[i] - 1) * strides[i]);
                        lower = checked(lower + Math.Min(0, last));
                        upper = checked(upper + Math.Max(0, last));
                    }
                }
                long count = empty ? 0 : checked(upper - lower + 1);
                long byteCount = checked(count * itemBytes);
                Int128 first = (Int128)(nuint)tensor.Data + tensor.ByteOffset;
                Int128 start = first + (Int128)lower * itemBytes;
                if (start < 0 || (!empty && start == 0) || start + byteCount > nuint.MaxValue)
                    throw new OverflowException();
                address = (void*)(nuint)start;
                Shape shape = new(dims, strides, checked(-lower), count);
                return writable ? shape.WithFlags(flagsToSet: ArrayFlags.WRITEABLE)
                    : shape.WithFlags(flagsToClear: ArrayFlags.WRITEABLE);
            }
            catch (OverflowException)
            {
                throw new BufferError("DLPack tensor size or stride exceeds the supported address range.");
            }
        }

        private static DLDataType ExportDType(DType dtype)
        {
            int code = dtype.GetTypeCode() switch
            {
                NPTypeCode.SByte or NPTypeCode.Int16 or NPTypeCode.Int32 or NPTypeCode.Int64 => 0,
                NPTypeCode.Byte or NPTypeCode.UInt16 or NPTypeCode.UInt32 or NPTypeCode.UInt64 => 1,
                NPTypeCode.Half or NPTypeCode.Single or NPTypeCode.Double => 2,
                NPTypeCode.Complex64 or NPTypeCode.Complex => 5,
                NPTypeCode.Boolean => 6,
                _ => -1
            };
            if (code >= 0)
                return new DLDataType { Code = (byte)code, Bits = (byte)(8 * dtype.itemsize), Lanes = 1 };
            if (!DLPackTypeRegistry.TryGetExport(dtype, out (byte Code, byte Bits) key))
                throw new BufferError("DLPack only supports signed/unsigned integers, float and complex dtypes " +
                    "(or dtypes registered by third-party packages).");
            ValidateRegisteredTransfer(dtype);
            return new DLDataType { Code = key.Code, Bits = key.Bits, Lanes = 1 };
        }

        private static void ValidateRegisteredTransfer(DType dtype)
        {
            if (!dtype.isnative)
                throw new BufferError("DLPack only supports native byte order.");
            if (dtype.itemsize == 0 || dtype.hasobject || dtype.SubarrayLayout is not null || dtype.typecode == NPTypeCode.Empty)
                throw new BufferError("This registered dtype cannot be represented as DLPack tensor data in NumSharp.");
        }

        private static NPTypeCode ImportDType(DLDataType dtype) => (dtype.Code, dtype.Bits) switch
        {
            (0, 8) => NPTypeCode.SByte,
            (0, 16) => NPTypeCode.Int16,
            (0, 32) => NPTypeCode.Int32,
            (0, 64) => NPTypeCode.Int64,
            (1, 8) => NPTypeCode.Byte,
            (1, 16) => NPTypeCode.UInt16,
            (1, 32) => NPTypeCode.UInt32,
            (1, 64) => NPTypeCode.UInt64,
            (2, 16) => NPTypeCode.Half,
            (2, 32) => NPTypeCode.Single,
            (2, 64) => NPTypeCode.Double,
            (5, 64) => NPTypeCode.Complex64,
            (5, 128) => NPTypeCode.Complex,
            (6, 8) => NPTypeCode.Boolean,
            _ => NPTypeCode.Empty
        };
    }
}
