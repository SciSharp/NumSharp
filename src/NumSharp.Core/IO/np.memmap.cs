using NumSharp.IO;

namespace NumSharp
{
    public static partial class np
    {
        /// <summary>Maps a raw file region as a NumPy array. Dispose the last view to release the mapping.</summary>
        /// <param name="filename">Path to the file.</param>
        /// <param name="dtype">Element type. The default is <c>uint8</c>.</param>
        /// <param name="mode">Read-only <c>r</c>, write-through <c>r+</c>, create <c>w+</c>, or copy-on-write <c>c</c>.</param>
        /// <param name="offset">Byte offset of the first element.</param>
        /// <param name="shape">Dimensions. Omit to infer a vector from the available bytes.</param>
        /// <param name="order">C or Fortran order.</param>
        public static NDMemmap memmap(string filename, DType dtype = null, string mode = "r+", long offset = 0,
                                     Shape? shape = null, char order = 'C')
            => NpyFormat.OpenRawMemmap(filename, dtype, mode, offset, shape, order);
    }
}
