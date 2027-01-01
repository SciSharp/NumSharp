using System.IO;
using NumSharp.IO;

namespace NumSharp
{
    public partial class NDMaskedArray
    {
        /// <summary>Writes the masked array as a NumPy-compatible protocol 2 pickle.</summary>
        public void dump(string file)
        {
            using FileStream stream = NDFileShare.Create(file);
            dump(stream);
        }

        /// <summary>Writes to the current position and leaves the stream open.</summary>
        /// <remarks>Captures the data, mask and fill value for the masked-array reconstruction state.</remarks>
        public void dump(Stream file) => ArrayPickleWriter.Write(file, this);

        /// <summary>Returns the masked array as a NumPy-compatible protocol 2 pickle.</summary>
        public byte[] dumps()
        {
            using MemoryStream stream = new();
            dump(stream);
            return stream.ToArray();
        }
    }
}
