using System;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;

namespace NumSharp.Utilities
{
    public static partial class NDFloatMath
    {
        private static bool HasHardwareFma => Fma.IsSupported || AdvSimd.Arm64.IsSupported;

        // A pair of binary32 significands has at most 48 product bits, all exact in binary64.
        // Rounding the addition early can change the binary32 answer only at a midpoint. There
        // the discarded 29 bits are 100...0, unless the result would be subnormal. Let the
        // BCL handle both exceptions. The caller already handled NaNs and infinities.
        [MethodImpl(OptimizeAndInline)]
        internal static float TanhMulAdd(float a, float y, float b, bool useFma)
        {
            if (useFma)
                return MathF.FusedMultiplyAdd(a, y, b);
            double sum = (double)a * y + b;
            const double minNormal = 1.1754943508222875e-38;
            return (BitConverter.DoubleToUInt64Bits(sum) & 0x1fffffff) == 0x10000000 || Math.Abs(sum) < minNormal
                ? MathF.FusedMultiplyAdd(a, y, b)
                : (float)sum;
        }

        // A software Math.FusedMultiplyAdd call at every step dominates the cost of tanh
        // on a processor without FMA. Compute the same polynomial in ordinary binary64,
        // then prove the fused result rounds to that value. If a rounding boundary is too
        // close, step back until a prefix is proved and replay only the remaining steps.
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static double TanhSoftware(ref double c, double y, int interval)
        {
            if (interval == 15)
                return 1.0; // the last row is constant
            // Here c0 = 0, c1 = 1 and |r2| < 2^-30 for |x| <= 2^-30, so r1 rounds
            // to exactly one. This also keeps subnormals out of the error estimates.
            if (interval == 0 && y <= 1.0 / (1L << 30))
                return y;
            ref readonly var bound = ref TanhBounds.ByInterval[interval];
            double r = Unsafe.Add(ref c, 17);
            for (int i = 16; i >= 5; i--)
                r = r * y + Unsafe.Add(ref c, i);

            double c3 = Unsafe.Add(ref c, 4), c2 = Unsafe.Add(ref c, 3);
            double c1 = Unsafe.Add(ref c, 2), c0 = Unsafe.Add(ref c, 1);
            double p3 = r * y, r3 = c3 + p3;
            double p2 = r3 * y, r2 = c2 + p2;
            double p1 = r2 * y, r1 = c1 + p1;
            double p0 = r1 * y, r0 = c0 + p0;
            double ay = Math.Abs(y);

            if (RoundsTo(c0, p0, r0, bound.C0 * ay))
                return r0;
            if (!RoundsTo(c1, p1, r1, bound.C1 * ay))
            {
                if (!RoundsTo(c2, p2, r2, bound.C2 * ay))
                {
                    if (!RoundsTo(c3, p3, r3, bound.C3 * ay))
                        return TanhFused(ref c, y);
                    r2 = Math.FusedMultiplyAdd(r3, y, c2);
                }
                r1 = TanhLastStep(r2, y, c1);
            }
            // The first interval has c0 == 0. Its final multiplication already rounds once.
            return interval == 0 ? r1 * y : TanhLastStep(r1, y, c0);
        }

        // Half the distance to the nearer neighbor. Subtracting one before extracting the
        // exponent uses the smaller gap at a binade boundary. For gaps too small to encode
        // as a normal, a zero bound simply sends the caller to the fused path.
        [MethodImpl(OptimizeAndInline)]
        private static double HalfGap(double value)
        {
            long exponent = (BitConverter.DoubleToInt64Bits(Math.Abs(value)) - 1) & 0x7ff0000000000000L;
            return value == 0 || exponent <= (53L << 52) ? 0 : BitConverter.Int64BitsToDouble(exponent - (53L << 52));
        }

        // FastTwoSum yields the exact residual of the addition when the larger magnitude
        // is subtracted first. All possible pre-rounding fused sums must lie strictly
        // inside this result's rounding interval. An exact midpoint needs a tie decision.
        [MethodImpl(OptimizeAndInline)]
        private static bool RoundsTo(double c, double product, double sum, double uncertainty)
        {
            double residual = Math.Abs(c) >= Math.Abs(product) ? product - (sum - c) : c - (sum - product);
            return Math.Abs(residual) + uncertainty < HalfGap(sum);
        }

        // The previous step is now exact. If the product is small, the addend and both
        // rounding boundaries of the sum are on the product's floating-point grid. Only
        // a rounded product landing on a boundary can change the single-rounding answer.
        [MethodImpl(OptimizeAndInline)]
        private static double TanhLastStep(double a, double y, double c)
        {
            double product = a * y;
            double sum = product + c;
            if (Math.Abs(product) < 0.5 * Math.Abs(sum) && Math.Abs(product) <= Math.Abs(c)
                && Math.Abs(product - (sum - c)) < HalfGap(sum))
                return sum;
            return Math.FusedMultiplyAdd(a, y, c);
        }

        // Built once, only on the scalar software path. Bounds depend on the actual table
        // and on the maximum distance from the center of each of its first 15 intervals.
        private readonly record struct TanhBounds(double C0, double C1, double C2, double C3)
        {
            internal static readonly TanhBounds[] ByInterval = Build();

            private static TanhBounds[] Build()
            {
                const double u = 1.0 / (1L << 53); // binary64 unit roundoff
                var result = new TanhBounds[15];
                Span<double> slope = stackalloc double[4];
                for (int k = 0; k < result.Length; k++)
                {
                    int offset = 18 * k;
                    double radius = k == 0 ? 0.1875 : Math.ScaleB(1.0, (k >> 1) - 5);
                    // M bounds either prefix magnitude, E the distance between the two
                    // rounded prefixes. The exact product of the fused prefix is within
                    // (E + u M) |y| of the ordinary rounded product. The two additions
                    // can add at most twice the next magnitude's rounding error.
                    double m = Math.Abs(TanhLutF64[offset + 17]), error = 0;
                    for (int i = 15; i >= 0; i--)
                    {
                        double factor = Math.BitIncrement(error + Math.BitIncrement(u * m));
                        if (i < 4)
                            slope[i] = Math.BitIncrement(factor * (1 + 2 * u));
                        double product = Math.BitIncrement(m * radius);
                        double total = Math.BitIncrement(product + Math.Abs(TanhLutF64[offset + i + 1]));
                        m = Math.BitIncrement(total * (1 + 4 * u));
                        error = Math.BitIncrement(Math.BitIncrement(factor * radius) + 2 * u * m);
                    }
                    result[k] = new TanhBounds(slope[0], slope[1], slope[2], slope[3]);
                }
                return result;
            }
        }
    }
}
