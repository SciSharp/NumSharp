using NumSharp.Interop;

namespace NumSharp
{
    public partial class NDArray
    {
        /// <summary>A snapshot of the first byte address, shape and byte strides for native calls.</summary>
        /// <remarks>Dispose the returned snapshot when native code finishes using its address.</remarks>
        public NDArrayCtypes ctypes => new NDArrayCtypes(this);
    }
}
