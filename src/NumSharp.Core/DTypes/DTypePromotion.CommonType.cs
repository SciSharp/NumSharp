using System;
using System.Collections.Generic;

namespace NumSharp
{
    public static partial class DTypePromotion
    {
        internal static NPTypeCode CommonType(NPTypeCode[] types)
        {
            if (types == null)
                throw new ArgumentNullException(nameof(types));

            bool hasComplex = false;
            bool hasComplex64 = false;
            bool hasDecimal = false;
            bool hasInt = false;
            // Rank pure floats: Half=1, Single=2, Double=3.
            int maxFloatRank = 0;

            foreach (NPTypeCode t in types)
            {
                switch (t)
                {
                    case NPTypeCode.Boolean:
                    case NPTypeCode.String:
                        // NumPy parity: np.common_type rejects bool and text as "non-numeric" (neither is an np.integer
                        // nor in its array_precision table). Text used to fall through to the integer case: float64.
                        throw new TypeError("can't get common type for non-numeric array");
                    case NPTypeCode.Complex:
                        hasComplex = true;
                        break;
                    case NPTypeCode.Complex64:
                        hasComplex64 = true;
                        break;
                    case NPTypeCode.Decimal:
                        hasDecimal = true;
                        break;
                    case NPTypeCode.Half:
                        if (maxFloatRank < 1) maxFloatRank = 1;
                        break;
                    case NPTypeCode.Single:
                        if (maxFloatRank < 2) maxFloatRank = 2;
                        break;
                    case NPTypeCode.Double:
                        if (maxFloatRank < 3) maxFloatRank = 3;
                        break;
                    // byte/sbyte, int16/uint16, int32/uint32, int64/uint64, char
                    default:
                        hasInt = true;
                        break;
                }
            }

            if (hasComplex) return NPTypeCode.Complex;
            if (hasComplex64) return hasInt || hasDecimal || maxFloatRank == 3 ? NPTypeCode.Complex : NPTypeCode.Complex64;
            if (hasDecimal) return NPTypeCode.Decimal;
            // NumPy parity: any integer presence promotes to at least float64, overriding
            // smaller float precision seen elsewhere in the inputs.
            if (hasInt) return NPTypeCode.Double;

            // All pure floats. Pick max precision. Rank 0 means no input at all: NumPy's `precision = 0` start, which
            // indexes array_type[0][0] = half.
            return maxFloatRank switch
            {
                0 or 1 => NPTypeCode.Half,
                2 => NPTypeCode.Single,
                _ => NPTypeCode.Double,
            };
        }

        internal static void AddComplex64Promotions(Dictionary<(DType, DType), DType> table)
        {
            foreach (NPTypeCode code in Enum.GetValues<NPTypeCode>())
            {
                if (!code.IsNumerical())
                    continue;
                DType operand = code;
                DType result = Backends.Iteration.NDIterCasting.CanCast(code, NPTypeCode.Complex64, Backends.Iteration.NPY_CASTING.NPY_SAFE_CASTING)
                    ? DType.Complex64 : DType.Complex;
                table[(DType.Complex64, operand)] = result;
                table[(operand, DType.Complex64)] = result;
            }
        }

        internal static void AddComplex64ScalarPromotions(Dictionary<(DType, DType), DType> table,
            Dictionary<(DType, DType), DType> arrayPromotions)
        {
            foreach (NPTypeCode code in Enum.GetValues<NPTypeCode>())
            {
                if (!code.IsNumerical())
                    continue;
                DType operand = code;
                table[(DType.Complex64, operand)] = DType.Complex64;
                table[(operand, DType.Complex64)] = arrayPromotions[(operand, DType.Complex64)];
            }
        }
    }
}
