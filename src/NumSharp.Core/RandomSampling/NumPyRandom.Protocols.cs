using System;
using System.Globalization;
using System.Runtime.CompilerServices;
using System.Threading;

namespace NumSharp
{
    public partial class NumPyRandom
    {
        /// <summary>Returns the display string followed by a process-local identity hash in hexadecimal.</summary>
        public string __repr__() => string.Create(CultureInfo.InvariantCulture, $"{this} at 0x{(uint)RuntimeHelpers.GetHashCode(this):X}");

        /// <summary>Snapshots the bit generator and the cached Gaussian.</summary>
        public State __getstate__() => CaptureState(out _);

        /// <summary>Restores a RandomState snapshot or a legacy MT19937 state tuple.</summary>
        public void __setstate__(object state) => set_state(state);

        /// <summary>Returns the managed reconstruction callable, the underlying generator and the RandomState snapshot.</summary>
        public (Func<BitGenerator, NumPyRandom> constructor, ValueTuple<BitGenerator> args, State state) __reduce__()
        {
            State snapshot = CaptureState(out BitGenerator engine);
            return (static bitGenerator => new NumPyRandom(bitGenerator), ValueTuple.Create(engine), snapshot);
        }

        private State CaptureState(out BitGenerator engine)
        {
            while (true)
            {
                engine = Volatile.Read(ref randomizer);
                lock (engine.@lock)
                {
                    if (!ReferenceEquals(engine, Volatile.Read(ref randomizer)))
                        continue;
                    BitGeneratorState snapshot = engine.GetStateCore();
                    int hasGauss = _hasGauss;
                    double gauss = _gaussCache;
                    if (ReferenceEquals(engine, Volatile.Read(ref randomizer)))
                        return new State(snapshot, hasGauss, gauss);
                }
            }
        }
    }
}
