using System;

namespace NumSharp
{
    /// <summary>The managed data, mask and stored fill components of NumPy's masked-array pickle state.</summary>
    public sealed record NDMaskedArrayState(int Version, NDMaskedArrayState.ArrayPayload Data,
        ReadOnlyMemory<byte> Mask, NDMaskedArrayState.ArrayPayload FillValue)
    {
        /// <summary>An array descriptor and layout with its stored bytes or variable-width string values.</summary>
        /// <remarks>StringDType values travel in logical C order. Fixed-width payloads travel in the order required by the owning state.</remarks>
        public sealed record ArrayPayload(Shape Shape, DType DType, bool FortranOrder,
            ReadOnlyMemory<byte> Bytes, ReadOnlyMemory<object> StringValues = default);
    }

    /// <summary>The reconstruction target, argument types and data of a masked-array reduction.</summary>
    public sealed record NDMaskedArrayReduction(Type Subtype, Type BaseClass, NDMaskedArrayState State)
    {
        /// <summary>NumPy's reconstruction callable name.</summary>
        public string Reconstructor => Subtype == typeof(NDMaskedConstant) ? "MaskedConstant"
            : Subtype == typeof(NDMaskedRecords) ? "_mrreconstruct" : "_mareconstruct";

        /// <summary>Reconstructs the supported managed masked-array owner from the captured state.</summary>
        public NDMaskedArray Reconstruct() => NDMaskedArray.RestoreReduction(this);
    }
}
