using NumSharp.Interop;

namespace NumSharp
{
    public partial class NDMaskedArray
    {
        /// <summary>Exports the stored data's address, shape and byte strides, without the mask.</summary>
        public NDArrayCtypes ctypes => _data.ctypes;
    }
}
