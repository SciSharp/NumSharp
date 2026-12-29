using System;
using NumSharp.Backends;

namespace NumSharp.Utilities
{
    public static partial class Converts
    {
        /// <summary>Converts a scalar to the NumPy complex64 representation.</summary>
        public static Complex64 ToComplex64(object value)
        {
            if (value is Complex64 complex)
                return complex;
            Span<byte> slot = stackalloc byte[ReductionInitial.SlotBytes];
            ReductionInitial.PackStore(value, NPTypeCode.Complex64, slot);
            return ReductionInitial.Read<Complex64>(slot);
        }
    }
}
