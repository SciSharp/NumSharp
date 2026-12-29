using NumSharp.Backends.Strings;
using NumSharp.Interop;

namespace NumSharp
{
    public static partial class np
    {
        /// <summary>Imports a CPU array from a DLPack producer or a native DLPack capsule.</summary>
        /// <param name="obj">An <see cref="IDLPackProvider"/> or <see cref="DLPackCapsule"/>.</param>
        /// <param name="device">The requested device. CPU arrays accept <c>"cpu"</c> or null.</param>
        /// <param name="copy">True requests a copy, false requires sharing, and null shares when possible.</param>
        /// <returns>An array retaining the producer's memory until its last view is disposed.</returns>
        public static NDArray from_dlpack(object obj, string device = null, bool? copy = null)
        {
            if (device is not (null or "cpu"))
                throw new ValueError($"Device not understood. Only \"cpu\" is allowed, but received: {device}");
            if (obj is DLPackCapsule capsule)
                return DLPackInterop.Import(capsule, copy);
            if (obj is not IDLPackProvider provider)
                throw new AttributeError($"'{NDPyObject.TypeName(obj)}' object has no attribute '__dlpack__'", "__dlpack__", obj);

            DLPackCapsule exported;
            try
            {
                exported = provider.__dlpack__(max_version: (1, 0),
                    dl_device: device is null ? null : (DLPackInterop.Cpu, 0), copy: copy);
            }
            catch (TypeError) when (device is null && copy is null)
            {
                exported = provider.__dlpack__();
            }
            using (exported)
                return DLPackInterop.Import(exported ?? throw new TypeError("__dlpack__ returned no DLPack capsule."), copy);
        }
    }
}
