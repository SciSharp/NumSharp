using System.IO;
using NumSharp.IO;

namespace NumSharp
{
    public partial class NDArray
    {
        /// <summary>Writes this array or scalar as a NumPy-compatible protocol 2 pickle.</summary>
        public void dump(string file)
        {
            using FileStream stream = NDFileShare.Create(file);
            dump(stream);
        }

        /// <summary>Writes to the current position and leaves the stream open.</summary>
        /// <remarks>The exported data may be shared with views. Do not mutate its elements during serialization.</remarks>
        public void dump(Stream file) => ArrayPickleWriter.Write(file, this);

        /// <summary>Returns this array or scalar as a NumPy-compatible protocol 2 pickle.</summary>
        public byte[] dumps()
        {
            using MemoryStream stream = new();
            dump(stream);
            return stream.ToArray();
        }
    }
}
