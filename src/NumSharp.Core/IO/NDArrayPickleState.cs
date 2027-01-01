using System;
using NumSharp.Backends.Strings;

namespace NumSharp
{
    /// <summary>Managed representation of NumPy's ndarray pickle state.</summary>
    public sealed class NDArrayPickleState
    {
        /// <summary>The legacy state version.</summary>
        public int Version { get; }

        /// <summary>The logical dimensions of the original array.</summary>
        public ReadOnlyMemory<long> Dimensions { get; }

        /// <summary>The descriptor, including byte order and parameters.</summary>
        public DType DType { get; }

        /// <summary>Whether the byte payload is in Fortran order.</summary>
        public bool FortranOrder { get; }

        /// <summary>Raw bytes or, for reference-backed elements, their logical C-order values.</summary>
        public object Payload { get; }

        /// <summary>Creates a state for use with <see cref="NDArray.__setstate__"/>.</summary>
        public NDArrayPickleState(int version, long[] dimensions, DType dtype, bool fortranOrder, object payload)
            : this(version, dimensions, dtype, fortranOrder, payload, ownsDimensions: false)
        {
        }

        internal NDArrayPickleState(int version, long[] dimensions, DType dtype, bool fortranOrder, object payload,
            bool ownsDimensions)
        {
            Version = version;
            ArgumentNullException.ThrowIfNull(dimensions);
            Dimensions = ownsDimensions ? dimensions : (long[])dimensions.Clone();
            DType = dtype ?? throw new ArgumentNullException(nameof(dtype));
            FortranOrder = fortranOrder;
            Payload = payload;
        }

        internal DType RestoreDescriptor()
        {
            if (DType.itemsize == 0 && NDStringStorage.IsString(DType))
                throw new NotSupportedException("Pickle state requires zero-width fixed-string storage.");
            return DType;
        }
    }

    /// <summary>
    ///     A managed reconstruction recipe for an ndarray. With a state, reconstruct an empty array
    ///     of <see cref="ArrayType"/> and apply the state. With a buffer, interpret the live bytes
    ///     under <see cref="DType"/>, <see cref="Dimensions"/> and <see cref="Order"/>.
    /// </summary>
    public sealed class NDArrayPickleReduction : IDisposable
    {
        private readonly byte[] _scalarPayload;

        /// <summary>The NumSharp array type corresponding to NumPy's reconstruction argument.</summary>
        public Type ArrayType { get; }

        /// <summary>The legacy reconstruction state, or null for a buffer reduction.</summary>
        public NDArrayPickleState State { get; }

        /// <summary>The raw value bytes for the scalar reconstruction, or empty for an ndarray reconstruction.</summary>
        public ReadOnlyMemory<byte> ScalarPayload => _scalarPayload;

        /// <summary>The NumPy reconstruction callable associated with this recipe.</summary>
        public string Reconstructor => _scalarPayload is not null ? "scalar" : Buffer is not null ? "_frombuffer" : "_reconstruct";

        /// <summary>The live C-contiguous byte exporter for protocol 5, or null for a legacy reduction.</summary>
        public np.MemoryView Buffer { get; }

        /// <summary>The descriptor of the reconstruction.</summary>
        public DType DType { get; }

        /// <summary>The dimensions of the reconstruction before any inverse permutation.</summary>
        public ReadOnlyMemory<long> Dimensions { get; }

        /// <summary>C, F, or K for a dense permutation.</summary>
        public char Order { get; }

        /// <summary>Axes restoring logical dimension order after a dense K-order reconstruction.</summary>
        public ReadOnlyMemory<int> InversePermutation { get; }

        internal NDArrayPickleReduction(Type type, NDArrayPickleState state)
        {
            ArrayType = type;
            State = state;
            DType = state.DType;
            Dimensions = state.Dimensions;
            Order = state.FortranOrder ? 'F' : 'C';
        }

        internal NDArrayPickleReduction(Type type, DType dtype, byte[] scalarPayload)
        {
            ArrayType = type;
            DType = dtype;
            _scalarPayload = scalarPayload;
        }

        internal NDArrayPickleReduction(np.MemoryView buffer, DType dtype, long[] dimensions, char order, int[] inverse)
        {
            ArrayType = typeof(NDArray);
            Buffer = buffer;
            DType = dtype;
            Dimensions = dimensions;
            Order = order;
            InversePermutation = inverse;
        }

        /// <summary>Releases the retained buffer, when present.</summary>
        public void Dispose() => Buffer?.Dispose();
    }
}
