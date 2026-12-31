using System;
using System.Globalization;
using System.Runtime.CompilerServices;

namespace NumSharp
{
    public partial class Generator
    {
        /// <summary>Returns the display string followed by a process-local identity hash in hexadecimal.</summary>
        public string __repr__() => string.Create(CultureInfo.InvariantCulture, $"{this} at 0x{(uint)RuntimeHelpers.GetHashCode(this):X}");

        /// <summary>A Generator's stream is carried by its BitGenerator, with no separate serialized state.</summary>
        public object __getstate__() => null;

        /// <summary>Restores a legacy BitGenerator snapshot when supplied.</summary>
        public void __setstate__(object bit_gen)
        {
            if (bit_gen is BitGeneratorState state)
                _bitGenerator.state = state;
        }

        /// <summary>Returns the managed reconstruction callable and the BitGenerator supplying the stream.</summary>
        public (Func<BitGenerator, Generator> constructor, ValueTuple<BitGenerator> args, object state) __reduce__()
            => (static engine => new Generator(engine), ValueTuple.Create(_bitGenerator), null);
    }
}
