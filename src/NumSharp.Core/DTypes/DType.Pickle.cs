using System;
using System.Globalization;

namespace NumSharp
{
    /// <summary>The descriptor state of NumPy's legacy dtype pickle.</summary>
    public readonly record struct DTypePickleState(int Version, DType Descriptor)
    {
        /// <summary>The byte order explicitly recorded on the wire for a native dtype.</summary>
        public char ByteOrder => Descriptor.byteorder == '=' ? BitConverter.IsLittleEndian ? '<' : '>' : Descriptor.byteorder;

        /// <summary>Storage width for an extended dtype or -1 when taken from the constructor.</summary>
        public int ItemSize => Extended ? Descriptor.itemsize : -1;

        /// <summary>Alignment for an extended dtype or -1 when taken from the constructor.</summary>
        public int Alignment => Extended ? Descriptor.alignment : -1;

        /// <summary>The descriptor's serialized flags, omitting NumPy's internal copyability flag.</summary>
        public int Flags => Descriptor.flags & ~0x100;

        private bool Extended => Descriptor.kind is 'S' or 'U' or 'V';

        internal static DTypePickleState Capture(DType descriptor)
            => new(descriptor.metadata is not null || descriptor.DatetimeMetadata.HasValue ? 4 : 3, descriptor);
    }

    /// <summary>The reconstruction callable, arguments, and optional legacy state of a NumPy dtype.</summary>
    public readonly struct DTypePickleReduction
    {
        private readonly DType _descriptor;

        internal DTypePickleReduction(DType descriptor) => _descriptor = descriptor;

        /// <summary>The NumPy reconstruction callable name.</summary>
        public string Reconstructor => _descriptor.VString is null ? "dtype" : "_convert_to_stringdtype_kwargs";

        /// <summary>The arguments NumPy passes to the reconstruction callable.</summary>
        public object[] Arguments => _descriptor.VString is { } text
            ? text.HasNAObject ? [text.coerce ? 1 : 0, text.na_object] : [text.coerce ? 1 : 0]
            : [TypeSpecification(_descriptor), false, true];

        /// <summary>The state applied by the legacy dtype constructor. StringDType uses its arguments alone.</summary>
        public DTypePickleState? State => _descriptor.VString is null ? DTypePickleState.Capture(_descriptor) : null;

        /// <summary>Reconstructs the immutable managed descriptor.</summary>
        public DType Reconstruct() => State is { } state ? _descriptor.Copy().__setstate__(state) : _descriptor.Copy();

        internal static string TypeSpecification(DType descriptor)
        {
            int width = descriptor.kind == 'U' ? descriptor.itemsize / 4 : descriptor.itemsize;
            return string.Create(CultureInfo.InvariantCulture, $"{descriptor.kind}{width}");
        }
    }

    public sealed partial class DType
    {
        /// <summary>Returns NumPy's reconstruction recipe for the descriptor.</summary>
        public DTypePickleReduction __reduce__() => new(this);

        /// <summary>Returns the descriptor obtained by applying a legacy state to this dtype.</summary>
        /// <remarks>Canonical descriptors ignore the state as in NumPy. Other descriptors return an immutable replacement.</remarks>
        public DType __setstate__(DTypePickleState state)
        {
            if (!Meta._legacy)
                throw new RuntimeError("Cannot unpickle new style DType without custom methods.");
            if (ReferenceEquals(this, Meta.singleton))
                return this;
            if (state.Version is < 0 or > 4)
                throw new ValueError(string.Create(CultureInfo.InvariantCulture, $"can't handle version {state.Version} of numpy.dtype pickle"));

            DType restored = state.Descriptor ?? throw new ArgumentException("A pickle state must contain a dtype.", nameof(state));
            if (!ReferenceEquals(restored.Meta, Meta))
                throw new TypeError("The pickle state belongs to a different dtype class.");
            return restored.byteorder is '<' or '>' && restored.isnative ? restored.WithByteOrder('=') : restored.Copy();
        }
    }
}
