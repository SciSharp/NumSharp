using NumSharp.Interop;

namespace NumSharp
{
    public partial class NDArray : IDLPackProvider
    {
        /// <summary>Exports this CPU array as a single-use DLPack capsule.</summary>
        public DLPackCapsule __dlpack__(int? stream = null, (int major, int minor)? max_version = null,
            (int device_type, int device_id)? dl_device = null, bool? copy = null)
        {
            if (dl_device is { } device && device != __dlpack_device__())
                throw new BufferError("unsupported device requested");
            if (stream is not null)
                throw new ValueError("NumPy only supports stream=None.");
            return DLPackInterop.Export(this, max_version is { major: >= 1 }, copy == true);
        }

        /// <summary>Gets the CPU device identifier for DLPack.</summary>
        public (int device_type, int device_id) __dlpack_device__() => (DLPackInterop.Cpu, 0);
    }
}
