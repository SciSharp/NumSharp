using System;

namespace NumSharp
{
    public abstract partial class BitGenerator
    {
        /// <summary>Snapshots the random stream and returns its seed-sequence reference.</summary>
        public (BitGeneratorState state, ISeedSequence seed_seq) __getstate__()
        {
            lock (@lock)
                return (GetStateCore(), _seedSeq);
        }

        /// <summary>Restores a legacy stream snapshot, keeping the current seed sequence.</summary>
        public void __setstate__(BitGeneratorState state_seed_seq)
        {
            if (state_seed_seq is null)
                throw new TypeError("'NoneType' object is not subscriptable");
            state = state_seed_seq;
        }

        /// <summary>Restores the stream and seed sequence produced by <see cref="__getstate__"/>.</summary>
        public void __setstate__((BitGeneratorState state, ISeedSequence seed_seq) state_seed_seq)
        {
            lock (@lock)
            {
                // NumPy installs the seed sequence before validating the stream state.
                _seedSeq = state_seed_seq.seed_seq;
                state = state_seed_seq.state;
            }
        }

        /// <summary>Returns the managed reconstruction callable, its argument and the current snapshot.</summary>
        public (Func<Type, BitGenerator> constructor, ValueTuple<Type> args, (BitGeneratorState state, ISeedSequence seed_seq) state) __reduce__()
            => (ConstructFromType, ValueTuple.Create(GetType()), __getstate__());

        private static BitGenerator ConstructFromType(Type type)
        {
            if (type is null || !typeof(BitGenerator).IsAssignableFrom(type) || type.IsAbstract)
                throw new TypeError("The type must be a concrete BitGenerator.");
            return (BitGenerator)Activator.CreateInstance(type);
        }
    }
}
