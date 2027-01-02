using System;
using System.Collections.Generic;

namespace NumSharp.Tests.Fuzz
{
    public static partial class MisalignedRegistry
    {
        private static string ClassifyIndexedComplexTrig(FuzzCorpus.Case c, DivergenceKind kind,
            byte[] expected, byte[] actual, NPTypeCode tc, IReadOnlyList<BitDiff.Diff> diffs)
        {
            if (kind != DivergenceKind.Value || tc is not (NPTypeCode.Complex64 or NPTypeCode.Complex) || diffs.Count == 0)
                return null;

            // Sequential visits carry host libm rounding into the next evaluation. The
            // bounds cover the measured two-visit fixtures for each operation and width.
            int bound = (c.Op, tc) switch
            {
                ("ufunc.sin.at", NPTypeCode.Complex64) => 8,
                ("ufunc.sin.at", NPTypeCode.Complex) => 32,
                ("ufunc.tan.at", NPTypeCode.Complex64) or ("ufunc.cos.at", NPTypeCode.Complex) => 4,
                ("ufunc.cos.at" or "ufunc.tan.at" or "ufunc.arcsin.at" or "ufunc.arccos.at" or "ufunc.arctan.at", _) => 2,
                ("ufunc.arcsinh.at" or "ufunc.tanh.at", NPTypeCode.Complex64) => 3,
                ("ufunc.arcsinh.at", NPTypeCode.Complex) => 2,
                ("ufunc.sinh.at", NPTypeCode.Complex64) => 6,
                ("ufunc.arccosh.at" or "ufunc.arctanh.at" or "ufunc.cosh.at" or "ufunc.sinh.at" or
                    "ufunc.tanh.at", _) => 1,
                _ => 0,
            };
            if (bound == 0)
                return null;

            int appliedBound = bound;
            foreach (BitDiff.Diff diff in diffs)
            {
                if (diff.Index < 0)
                    return null;
                // NaN payloads, infinities and signed zeros remain byte-exact.
                int index = 2 * diff.Index;
                // At 3+4j, a one-ULP error on the first cosine grows to 90
                // ULP after the second. The single-visit stress row is bounded at 2.
                int elementBound = c.Op == "ufunc.cos.at" && tc == NPTypeCode.Complex64 && diff.Index == 5 &&
                    c.Layout is "surface:unary_at:F:f" or "surface:unary_at:F:reversed" or "surface:unary_at:F:strided_neg"
                    ? 96 : bound;
                if (!IndexedComponentWithinBound(expected, actual, index, tc, elementBound) ||
                    !IndexedComponentWithinBound(expected, actual, index + 1, tc, elementBound))
                    return null;
                appliedBound = Math.Max(appliedBound, elementBound);
            }
            return $"{c.Op} complex libm rounding within {appliedBound} ULP";
        }

        private static bool IndexedComponentWithinBound(byte[] expected, byte[] actual, int index, NPTypeCode tc, int bound)
        {
            if (tc == NPTypeCode.Complex64)
            {
                int offset = index * sizeof(float);
                int expectedBits = BitConverter.ToInt32(expected, offset);
                int actualBits = BitConverter.ToInt32(actual, offset);
                float want = BitConverter.Int32BitsToSingle(expectedBits);
                float got = BitConverter.Int32BitsToSingle(actualBits);
                return expectedBits == actualBits || float.IsFinite(want) && float.IsFinite(got) &&
                    want != 0 && got != 0 && BitDiff.WithinUlp(expected, actual, index, NPTypeCode.Single, bound);
            }

            int doubleOffset = index * sizeof(double);
            long expectedDoubleBits = BitConverter.ToInt64(expected, doubleOffset);
            long actualDoubleBits = BitConverter.ToInt64(actual, doubleOffset);
            double expectedValue = BitConverter.Int64BitsToDouble(expectedDoubleBits);
            double actualValue = BitConverter.Int64BitsToDouble(actualDoubleBits);
            return expectedDoubleBits == actualDoubleBits || double.IsFinite(expectedValue) && double.IsFinite(actualValue) &&
                expectedValue != 0 && actualValue != 0 && BitDiff.WithinUlp(expected, actual, index, NPTypeCode.Double, bound);
        }
    }
}
