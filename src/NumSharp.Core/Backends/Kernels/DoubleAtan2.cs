using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace NumSharp.Backends.Kernels
{
    /// <summary>
    /// Binary64 arctan2 for two dense streams and a disjoint destination. Revisit
    /// ambiguous roundings and exceptional lanes with the original host atan2.
    /// </summary>
    internal static unsafe class DoubleAtan2
    {
        // The scalar comparison is libm-specific. In particular, do not assume
        // the same last-bit behavior on musl or Darwin.
        internal static bool Supported => Avx.IsSupported &&
            RuntimeInformation.RuntimeIdentifier is "win-x64" or "linux-x64";

        // On .NET 8 the AVX loop without hardware gathers needs three
        // blocks to recover the setup cost. Use the same cutoff for staging.
#if NET8_0
        internal static int MinimumCount => Avx2.IsSupported ? 32 : 96;
#else
        internal const int MinimumCount = 32;
#endif

        // SimdFull has unit strides for all three streams. Like NumPy's
        // DOUBLE_arctan2, keep the forward scalar loop for overlapping output.
        // Vector lanes awaiting a rounding decision must still be able to read
        // both original inputs after the block has been stored.
        internal static void Apply(void* lhs, void* rhs, void* result, long* lhsStrides, long* rhsStrides,
            long* shape, int ndim, long count)
        {
            var y = (double*)lhs;
            var x = (double*)rhs;
            var dst = (double*)result;
            long i = 0;
            if (count >= MinimumCount && (y + count <= dst || dst + count <= y) && (x + count <= dst || dst + count <= x))
            {
                i = DiagonalPrefix(y, x, dst, count);
                if (i < count)
                    i += SupportsWide ? WidePrefix(y + i, x + i, dst + i, count - i)
                                      : WritePrefix(y + i, x + i, dst + i, count - i);
            }
            for (; i < count; i++)
                dst[i] = Math.Atan2(y[i], x[i]);
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        internal static long WritePrefix(double* y, double* x, double* dst, long count)
        {
            if (!Avx2.IsSupported || !Fma.IsSupported)
                return AvxPrefix(y, x, dst, count);
            long i = 0;
            fixed (double* high = High, low = Low)
            {
                for (; i <= count - 32; i += 32)
                {
                    uint uncertain = 0;
                    for (int j = 0; j < 32; j += 4)
                        uncertain |= Four(y + i + j, x + i + j, dst + i + j, high, low) << j;

                    // Stop at a dense run of exceptions. Exact axis angles
                    // need only the sign bits. Leave the rest to the host loop.
                    if (BitOperations.PopCount(uncertain) > 24)
                        return i + AxisPrefix(y + i, x + i, dst + i, count - i);
                    while (uncertain != 0)
                    {
                        long at = i + BitOperations.TrailingZeroCount(uncertain);
                        dst[at] = Math.Atan2(y[at], x[at]);
                        uncertain &= uncertain - 1;
                    }
                }
            }

            return i;
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static long AvxPrefix(double* y, double* x, double* dst, long count)
        {
            long i = 0;
            fixed (double* high = High, low = Low)
            {
                for (; i <= count - 32; i += 32)
                {
                    uint uncertain = 0;
                    for (int j = 0; j < 32; j += 4)
                        uncertain |= FourAvx(y + i + j, x == null ? null : x + i + j, dst + i + j, high, low) << j;

                    // Stop at a dense run of exceptions. Exact axis angles
                    // need only the sign bits. Leave the rest to the host loop.
                    int repairs = BitOperations.PopCount(uncertain);
                    if (repairs > 24)
                        return x == null ? i : i + AxisPrefix(y + i, x + i, dst + i, count - i);
#if NET8_0
                    // On the older AVX loop a near-horizontal stream with mixed
                    // signs can require scalar repair in half the lanes. Sample
                    // only the opening block so isolated outliers deep in a long
                    // run cannot switch all remaining ordinary values to scalar.
                    if (i == 0 && x != null && repairs > 12) return 0;
#endif
                    while (uncertain != 0)
                    {
                        long at = i + BitOperations.TrailingZeroCount(uncertain);
                        dst[at] = x == null ? Math.Atan(y[at]) : Math.Atan2(y[at], x[at]);
                        uncertain &= uncertain - 1;
                    }
                }
            }

            return i;
        }

        // In the unary case x = 1. The reduction, lookup and error
        // bounds are the same. Math.Atan and Math.Atan2 can differ
        // on the last bit, so repair with the corresponding function.
        internal static bool SupportsWide => Avx512DQ.IsSupported && OperatingSystem.IsLinux() && DoubleAsin.Supported;

        // The Windows CRT atan and atan2 differ even far from a rounding
        // midpoint. Keep unary atan on its established route there.
        internal static bool SupportsAtan => SupportsWide ||
            (Supported && OperatingSystem.IsLinux() && !Avx2.IsSupported);

        internal static bool TryAtan(double* src, double* dst, long n)
        {
            if (SupportsWide && n >= 8 && BitOperations.PopCount(Vector512.LessThan(Vector512.Abs(Vector512.Load(src)),
                    Vector512.Create(1.0 / 16)).ExtractMostSignificantBits()) > 3)
                return false;
            long i = SupportsWide ? WidePrefix(src, null, dst, n) : AvxPrefix(src, null, dst, n);
            if (i == 0) return false;
            for (; i < n; i++) dst[i] = Math.Atan(src[i]);
            return true;
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static long WidePrefix(double* y, double* x, double* dst, long count)
        {
            long i = 0;
            fixed (double* high = High, low = Low)
            {
                for (; i <= count - 32; i += 32)
                {
                    uint uncertain = 0;
                    for (int j = 0; j < 32; j += 8)
                        uncertain |= ArcTan8(y + i + j, x == null ? null : x + i + j, dst + i + j, high, low) << j;
                    if (BitOperations.PopCount(uncertain) > 24)
                        return x == null ? i : i + AxisPrefix(y + i, x + i, dst + i, count - i);
                    while (uncertain != 0)
                    {
                        long at = i + BitOperations.TrailingZeroCount(uncertain);
                        dst[at] = x == null ? Math.Atan(y[at]) : Math.Atan2(y[at], x[at]);
                        uncertain &= uncertain - 1;
                    }
                }
            }
            return i;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector512<double> Gather(double* table, Vector256<int> index) =>
            Vector512.Create(Avx2.GatherVector256(table, index.GetLower(), 8),
                             Avx2.GatherVector256(table, index.GetUpper(), 8));

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static uint ArcTan8(double* sy, double* sx, double* dst, double* high, double* low)
        {
            var y = Vector512.Load(sy);
            var x = sx == null ? Vector512.Create(1.0) : Vector512.Load(sx);
            var ay = Vector512.Abs(y);
            var ax = Vector512.Abs(x);
            var a = Avx512F.Min(ay, ax);
            var b = Avx512F.Max(ay, ax);
            var r = a / b;
            var index = Avx512F.ConvertToVector256Int32(Avx512F.Min(r, Vector512.Create(1.0)) * Vector512.Create(256.0));
            var c = Avx512F.ConvertToVector512Double(index) * Vector512.Create(1.0 / 256);
            var t = Avx512F.FusedMultiplyAddNegated(c, b, a) / Avx512F.FusedMultiplyAdd(c, a, b);
            var swapped = Vector512.GreaterThan(ay, ax);
            var negativeX = sx == null ? Vector512<double>.Zero : Vector512.LessThan(x, Vector512<double>.Zero);
            var sign = (swapped ^ x) & Vector512.Create(-0.0);
            var hi = Vector512.ConditionalSelect(swapped, Vector512.Create(PiHi / 2), negativeX & Vector512.Create(PiHi)) + (Gather(high, index) ^ sign);
            var lo = Vector512.ConditionalSelect(swapped, Vector512.Create(PiLo / 2), negativeX & Vector512.Create(PiLo)) + (Gather(low, index) ^ sign);
            var u = t * t;
            var p = Avx512F.FusedMultiplyAdd(u, Vector512.Create(-1.0 / 7), Vector512.Create(1.0 / 5));
            p = Avx512F.FusedMultiplyAdd(p, u, Vector512.Create(-1.0 / 3));
            var step = Avx512F.FusedMultiplyAdd(p * u, t ^ sign, lo) + (t ^ sign);
            var sum = hi + step;
            (sum ^ (y & Vector512.Create(-0.0))).Store(dst);
            var error = Vector512.Abs((sum - hi) - step);
            var binade = ((sum.AsInt64() - Vector512.Create(1L)) & Vector512.Create(0x7ff0000000000000L)).AsDouble();
            var margin = Vector512.ConditionalSelect(Vector512.GreaterThanOrEqual(r, Vector512.Create(1.0 / 16)),
                Vector512.Create(1.0 / (1L << 58)), Vector512.Create(1.0 / (1L << 56)));
            var limit = Avx512F.FusedMultiplySubtract(binade, Vector512.Create(1.0 / (1L << 53)), margin);
            var safe = Vector512.LessThan(error, limit) & Vector512.GreaterThan(a, Vector512.Create(1e-150)) &
                       Vector512.LessThan(ay + ax, Vector512.Create(1e150));
            return ~(uint)safe.ExtractMostSignificantBits() & 255;
        }

        // Equal magnitudes give exactly a diagonal angle, even for infinities.
        // Check every lane before storing. Zeros and NaNs return to the normal loop.
        private static long DiagonalPrefix(double* y, double* x, double* dst, long count)
        {
            long i = 0;
            var sign = Vector256.Create(-0.0);
            for (; i <= count - 4; i += 4)
            {
                var vx = Avx.LoadVector256(x + i);
                var vy = Avx.LoadVector256(y + i);
                var ay = Avx.AndNot(sign, vy);
                var same = Avx.CompareEqual(Avx.AndNot(sign, vx), ay);
                if (Avx.MoveMask(Avx.And(same, Avx.CompareGreaterThan(ay, Vector256<double>.Zero))) != 15)
                    break;
                var magnitude = Avx.BlendVariable(Vector256.Create(Math.PI / 4), Vector256.Create(3 * Math.PI / 4), vx);
                Avx.Store(dst + i, Avx.Or(magnitude, Avx.And(vy, sign)));
            }
            return i;
        }

        // NumPy npy_atan2 handles y == 0 before x == 0. Thus even for
        // (+/-0, -0) the result is +/-pi. BlendVariable tests
        // the sign bit, unlike x < 0. A NaN must always reach Math.Atan2.
        private static long AxisPrefix(double* y, double* x, double* dst, long count)
        {
            long i = 0;
            var zero = Vector256<double>.Zero;
            for (; i <= count - 4; i += 4)
            {
                var vy = Vector256.Load(y + i);
                var vx = Vector256.Load(x + i);
                var horizontal = Vector256.Equals(vy, zero);
                var axis = (horizontal & Vector256.Equals(vx, vx)) |
                           (Vector256.Equals(vx, zero) & Vector256.Equals(vy, vy));
                if (axis.ExtractMostSignificantBits() != 15u)
                    break;

                var flat = Avx.BlendVariable(zero, Vector256.Create(Math.PI), vx);
                var angle = Vector256.ConditionalSelect(horizontal, flat, Vector256.Create(Math.PI / 2));
                (angle | (vy & Vector256.Create(-0.0))).Store(dst + i);
            }
            return i;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static uint Four(double* sy, double* sx, double* dst, double* high, double* low)
        {
            var y = Vector256.Load(sy);
            var x = Vector256.Load(sx);
            var ay = Vector256.Abs(y);
            var ax = Vector256.Abs(x);
            var a = Avx.Min(ay, ax);
            var b = Avx.Max(ay, ax);
            var r = a / b;

            // Reduce atan(a/b) to atan(c) + atan(t), c = nearest k/256.
            // The quotient only selects the bin. FMA forms the small numerator
            // directly from a and b. MINPD returns its second operand for NaN,
            // keeping even exceptional gather indices in [0, 256].
            var index = Avx.ConvertToVector128Int32(Avx.Min(r, Vector256.Create(1.0)) * Vector256.Create(256.0));
            var c = Avx.ConvertToVector256Double(index) * Vector256.Create(1.0 / 256);
            var t = Fma.MultiplyAddNegated(c, b, a) / Fma.MultiplyAdd(c, a, b);

            // Fold the quadrant into the split table value before adding the
            // correction. Both high parts are multiples of 2^-36, so their sum
            // or difference is exact. Apply y's sign only after rounding.
            var swapped = Vector256.GreaterThan(ay, ax);
            var negativeX = Vector256.LessThan(x, Vector256<double>.Zero);
            var sign = (swapped ^ x) & Vector256.Create(-0.0);
            var hi = Vector256.ConditionalSelect(swapped, Vector256.Create(PiHi / 2), negativeX & Vector256.Create(PiHi))
                     + (Avx2.GatherVector256(high, index, 8) ^ sign);
            var lo = Vector256.ConditionalSelect(swapped, Vector256.Create(PiLo / 2), negativeX & Vector256.Create(PiLo))
                     + (Avx2.GatherVector256(low, index, 8) ^ sign);

            // |t| <= 1/512 up to rounding. The first omitted term is t^9/9.
            var u = t * t;
            var p = Fma.MultiplyAdd(u, Vector256.Create(-1.0 / 7), Vector256.Create(1.0 / 5));
            p = Fma.MultiplyAdd(p, u, Vector256.Create(-1.0 / 3));
            var step = Fma.MultiplyAdd(p * u, t ^ sign, lo) + (t ^ sign);
            var sum = hi + step;
            (sum ^ (y & Vector256.Create(-0.0))).Store(dst);

            // FastTwoSum residual. Use the smaller spacing at powers of two.
            // Leave room for both the reduction error and host libm rounding,
            // with a wider margin for the small-ratio polynomial region. A
            // nonpositive limit sends all such tiny angles back to Math.Atan2.
            var error = Vector256.Abs((sum - hi) - step);
            var binade = ((sum.AsInt64() - Vector256.Create(1L)) & Vector256.Create(0x7ff0000000000000L)).AsDouble();
            var margin = Vector256.ConditionalSelect(Vector256.GreaterThanOrEqual(r, Vector256.Create(1.0 / 16)),
                Vector256.Create(1.0 / (1L << 58)), Vector256.Create(1.0 / (1L << 56)));
            var limit = Fma.MultiplySubtract(binade, Vector256.Create(1.0 / (1L << 53)), margin);
            // The sum also propagates either NaN, unlike MINPD/MAXPD.
            var safe = Vector256.LessThan(error, limit) & Vector256.GreaterThan(a, Vector256.Create(1e-150)) &
                       Vector256.LessThan(ay + ax, Vector256.Create(1e150));
            return ~safe.ExtractMostSignificantBits() & 15u;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static uint FourAvx(double* sy, double* sx, double* dst, double* high, double* low)
        {
            // Use explicit AVX operations. The portable Vector256 operators split into
            // two 128-bit loops on the AVX-only .NET 8 and 10 runtimes.
            var signBit = Vector256.Create(-0.0);
            var y = Avx.LoadVector256(sy);
            var x = sx == null ? Vector256.Create(1.0) : Avx.LoadVector256(sx);
            var ay = Avx.AndNot(signBit, y);
            var ax = Avx.AndNot(signBit, x);
            var a = Avx.Min(ay, ax);
            var b = Avx.Max(ay, ax);
            var r = Avx.Divide(a, b);

            // Round the quotient only to choose the table entry. MINPD gives
            // its second operand for a NaN, keeping all indices in [0, 256].
            var scaled = Avx.Multiply(Avx.Min(r, Vector256.Create(1.0)), Vector256.Create(256.0));
            var index = Avx.ConvertToVector128Int32(scaled);
            var c = Avx.Multiply(Avx.ConvertToVector256Double(index), Vector256.Create(1.0 / 256));
            Vector256<double> numerator;
            if (Fma.IsSupported)
                numerator = Fma.MultiplyAddNegated(c, b, a);
            else
            {
                // c = k/256, so clearing eight low bits leaves enough room for
                // both products to be exact. Subtract the leading term first
                // to avoid losing the correction when a and c*b nearly cancel.
                var head = Avx.And(b, Vector256.Create(~255L).AsDouble());
                numerator = Avx.Subtract(Avx.Subtract(a, Avx.Multiply(c, head)),
                                         Avx.Multiply(c, Avx.Subtract(b, head)));
            }
            var t = Avx.Divide(numerator, MultiplyAdd(c, a, b));

            // The split high parts are multiples of 2^-36, so adding or
            // subtracting the quadrant before the correction is exact.
            var swapped = Avx.CompareGreaterThan(ay, ax);
            var negative = Avx.CompareLessThan(x, Vector256<double>.Zero);
            var sign = Avx.And(Avx.Xor(swapped, x), signBit);
            var hi = Avx.Add(Avx.BlendVariable(Avx.And(negative, Vector256.Create(PiHi)),
                Vector256.Create(PiHi / 2), swapped), Avx.Xor(Lookup(high, index), sign));
            var lo = Avx.Add(Avx.BlendVariable(Avx.And(negative, Vector256.Create(PiLo)),
                Vector256.Create(PiLo / 2), swapped), Avx.Xor(Lookup(low, index), sign));

            // |t| <= 1/512 up to rounding. The first omitted term is t^9/9.
            var u = Avx.Multiply(t, t);
            var p = MultiplyAdd(u, Vector256.Create(-1.0 / 7), Vector256.Create(1.0 / 5));
            p = MultiplyAdd(p, u, Vector256.Create(-1.0 / 3));
            t = Avx.Xor(t, sign);
            var step = Avx.Add(MultiplyAdd(Avx.Multiply(p, u), t, lo), t);
            var sum = Avx.Add(hi, step);
            Avx.Store(dst, Avx.Xor(sum, Avx.And(y, signBit)));

            // FastTwoSum residual. Use the smaller spacing at powers of two.
            var error = Avx.AndNot(signBit, Avx.Subtract(Avx.Subtract(sum, hi), step));
            var binade = Avx.And((sum.AsInt64() - Vector256.Create(1L)).AsDouble(),
                                 Vector256.Create(0x7ff0000000000000L).AsDouble());
            var margin = Avx.BlendVariable(Vector256.Create(1.0 / (1L << 56)), Vector256.Create(1.0 / (1L << 58)),
                                           Avx.CompareGreaterThanOrEqual(r, Vector256.Create(1.0 / 16)));
            var limit = Avx.Subtract(Avx.Multiply(binade, Vector256.Create(1.0 / (1L << 53))), margin);
            // The sum also propagates either NaN, unlike MINPD/MAXPD.
            var safe = Avx.And(Avx.CompareLessThan(error, limit), Avx.And(Avx.CompareGreaterThan(a, Vector256.Create(1e-150)),
                               Avx.CompareLessThan(Avx.Add(ay, ax), Vector256.Create(1e150))));
            return ~(uint)Avx.MoveMask(safe) & 15u;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector256<double> Lookup(double* table, Vector128<int> index) =>
            Avx2.IsSupported ? Avx2.GatherVector256(table, index, 8) :
            Vector256.Create(table[index.GetElement(0)], table[index.GetElement(1)],
                             table[index.GetElement(2)], table[index.GetElement(3)]);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector256<double> MultiplyAdd(Vector256<double> a, Vector256<double> b, Vector256<double> c)
            => Fma.IsSupported ? Fma.MultiplyAdd(a, b, c) : Avx.Add(Avx.Multiply(a, b), c);

        // For k = 0..256 evaluate A = atan(k/256) at 100 decimal digits.
        // High = round(A * 2^36) / 2^36, Low = round64(A - High).
        // The split of pi is four times the last entry.
        private const double PiHi = 3.1415926535846666, PiLo = 5.126688303189038e-12;
        private static ReadOnlySpan<double> High =>
        [
            0.0, 0.0039062301366357133, 0.007812341063981876, 0.011718213601852767,
            0.015623728613718413, 0.019528767035808414, 0.02343320987711195, 0.027336938263033517,
            0.03123983343539294, 0.0351417767960811, 0.03904264995071571, 0.04294233466498554,
            0.046840712922858074, 0.050737666941131465, 0.05463307924219407, 0.05852683256671298,
            0.06241880999004934, 0.06630889492225833, 0.07019697107898537, 0.07408292255422566,
            0.07796663383487612, 0.08184798980073538, 0.08572687576815952, 0.08960317749006208,
            0.09347678115591407, 0.09734757349360734, 0.10121544166759122, 0.10508027340983972,
            0.10894195699074771, 0.11280038120457903, 0.11665543544222601, 0.12050700969120953,
            0.12435499455023091, 0.1281992812291719, 0.13203976162185427, 0.13587632823328022,
            0.13970887429604772, 0.14353729369759094, 0.1473614810820436, 0.15118133179203141,
            0.15499674192687962, 0.15880760831350926, 0.16261382859374862, 0.1664153011806775,
            0.170211925287731, 0.1740036009286996, 0.17779022899048869, 0.18157171116035897,
            0.1853479499986861, 0.18911884892440867, 0.19288431225868408, 0.1966442451957846,
            0.2003985538322013, 0.2041471451811958, 0.20788992720190436, 0.21162680877023377,
            0.21535769969341345, 0.21908251078275498, 0.22280115376634058, 0.2265135413617827,
            0.23021958727622405, 0.23391920622088946, 0.2376123138674302, 0.2412988269352354,
            0.24497866313322447, 0.24865174118895084, 0.25231798089225776, 0.25597730300796684,
            0.2596296294068452, 0.2632748829491902, 0.2669129875866929, 0.27054386828967836,
            0.2741674511198653, 0.2777836631721584, 0.281392432647408, 0.28499368877965026,
            0.2885873618943151, 0.29217338339367416, 0.29575168575684074, 0.299322202525218,
            0.3028848683752585, 0.3064396190166008, 0.30998639125027694, 0.31352512298326474,
            0.31705575321393553, 0.3205782219883986, 0.32409247048781253, 0.32759844095562585,
            0.3310960766975768, 0.33458532216900494, 0.33806612284388393, 0.34153842530213296,
            0.34500217720051296, 0.3484573273017304, 0.35190382541622967, 0.35534162241674494,
            0.35877067026740406, 0.3621909220091766, 0.3656023317016661, 0.3690048545249738,
            0.3723984466778347, 0.375783065406722, 0.37915866903495044, 0.38252521690446883,
            0.38588266940496396, 0.38923098794475663, 0.3925701350090094, 0.3959000740578631,
            0.39922076957009267, 0.40253218707221095, 0.405834293080261, 0.40912705508526415,
            0.4124104415968759, 0.41568442212883383, 0.41894896714075003, 0.4222040480817668,
            0.42544963737600483, 0.4286857083934592, 0.4319122354791034, 0.4351291938946815,
            0.4383365598623641, 0.44153431052109227, 0.44472242395568173, 0.4479008791531669,
            0.451069655988249, 0.45422873526695184, 0.45737809866841417, 0.46051772877399344,
            0.4636476089945063, 0.4667677236866439, 0.4698780579783488, 0.47297859789978247,
            0.47606933032511733, 0.4791502429288812, 0.48222132422961295, 0.4852825635607587,
            0.48833395105612, 0.49137547764985356, 0.4944071350764716, 0.49742891581263393,
            0.5004408131499076, 0.5034428211074555, 0.5064349344902439, 0.509417148801731,
            0.5123894603166264, 0.5153518660081318, 0.5183043636061484, 0.5212469514954137,
            0.5241796287882607, 0.5271023952664109, 0.5300152514246292, 0.5329181983834133,
            0.5358112379617523, 0.5386943726043683, 0.541567605396267, 0.5444309400772909,
            0.5472843809839105, 0.5501279331074329, 0.5529616019921377, 0.555785393822589,
            0.5585993153363233, 0.56140337389661, 0.5641975773614831, 0.5669819342292612,
            0.569756453478476, 0.5725211446988396, 0.5752760179602774, 0.5780210838711355,
            0.5807563535636291, 0.5834818386792904, 0.5861975513544166, 0.5889035042055184,
            0.5915997103293194, 0.5942861833318602, 0.5969629372120835, 0.5996299865073524,
            0.6022873461333802, 0.6049350314860931, 0.6075730583834229, 0.6102014430653071,
            0.6128202021645848, 0.6154293527506525, 0.6180289122858085, 0.6206188985961489,
            0.6231993299297756, 0.625770224884036, 0.6283316024346277, 0.6308834819064941,
            0.6334258829738246, 0.6359588256600546, 0.6384823303524172, 0.640996417729184,
            0.6435011087887688, 0.6459964248933829, 0.6484823876380688, 0.6509590189962182,
            0.653426341174054, 0.6558843767124927, 0.6583331483852817, 0.6607726792717585,
            0.6632029927131953, 0.6656241122836946, 0.6680360618629493, 0.6704388655198272,
            0.6728325475996826, 0.6752171326661482, 0.6775926455156878, 0.6799591111775953,
            0.68231655487034, 0.6846650020452216, 0.6870044783427147, 0.6893350095924689,
            0.6916566218569642, 0.6939693413296482, 0.696273194407695, 0.6985682076774538,
            0.7008544078853447, 0.7031318219233071, 0.7054004768579034, 0.7076603999303188,
            0.7099116184690502, 0.7121541599917691, 0.7143880521616666, 0.7166133227292448,
            0.7188299996196292, 0.7210381108598085, 0.7232376845786348, 0.7254287490504794,
            0.7276113326224731, 0.729785463787266, 0.7319511711102678, 0.7341084832587512,
            0.736257428987301, 0.738398037123261, 0.7405303366103908, 0.7426543564506574,
            0.7447701257187873, 0.7468776735622669, 0.7489770291867899, 0.7510682218708098,
            0.7531512809655396, 0.7552262358367443, 0.7572931159375003, 0.7593519507499877,
            0.7614027698000427, 0.7634456026717089, 0.7654804789635818, 0.7675074283179129,
            0.7695264804060571, 0.7715376649284735, 0.7735410115856212, 0.7755365501507185,
            0.7775243103678804, 0.7795043220103253, 0.7814766148658236, 0.7834412187366979,
            0.7853981633961666,
        ];
        private static ReadOnlySpan<double> Low =>
        [
            0.0, -4.6687414516186186e-12, -3.880764480781176e-12, 5.413614667076068e-13,
            6.758417986277015e-12, 5.605293026727937e-12, 2.3556354244876735e-12, -5.209104797604265e-12,
            -5.124662300575212e-12, 6.7156792847639445e-12, 4.451280249801113e-12, -2.623364770615515e-12,
            -6.8884205552179516e-12, 4.328754708742292e-12, -2.8345963406976932e-12, -4.1121297880453157e-13,
            5.9080086431037165e-12, -2.4348444816856375e-12, -7.1148521737146685e-12, -5.191930083635639e-12,
            -3.3338135271559703e-12, 2.3411706638518048e-12, 2.5852984379118986e-12, -5.190335354311914e-12,
            2.6753952824812947e-12, -6.3836688542262925e-12, -1.2454746437257611e-13, 6.4898117267656715e-12,
            -8.819127106865937e-13, -2.9196348873420733e-12, -1.1566526147042916e-12, 1.5029111666766794e-14,
            -3.469477832853372e-12, 2.126232399337202e-12, -7.215518739746593e-12, -3.578905081139606e-12,
            -6.884079600052786e-12, 4.230293102241927e-12, 6.6080250965924635e-12, 6.548639072687858e-12,
            -2.938639738464733e-12, 2.1218105233812424e-12, 4.199953731051995e-12, 2.4374467330831762e-12,
            -2.2565873498659417e-12, 6.668108810023009e-12, 2.1873851291099984e-12, -3.267988475352825e-13,
            -2.9913252257065217e-12, 1.6753218472981474e-12, -7.094121717500357e-13, -5.439600518118469e-12,
            -6.32277249643721e-12, 9.212002380607728e-13, 3.5863712569020773e-13, -4.603989141833518e-12,
            4.324596710487154e-12, -2.697210640698446e-12, -6.946060341238233e-12, -4.863073276181746e-12,
            6.196832945990602e-13, -6.156021303937142e-12, -1.9589501890611596e-12, -4.376587992636968e-12,
            -6.360318231443825e-12, 1.5624189705138517e-12, -5.830577729585962e-12, 5.038689304516676e-12,
            1.4123339483805863e-12, 6.092200082194866e-12, 7.075270390933465e-13, 3.2582065615106493e-12,
            -2.0649322122670396e-13, 6.714840554124263e-12, 1.7704650626396629e-12, 2.3103126951220796e-13,
            -2.377130332718198e-13, -2.2754015430764767e-12, -6.4091945435870164e-12, 5.589394758053386e-12,
            -2.871146849959685e-13, -6.9706627245168135e-12, -3.39349276289561e-12, 1.7791644468398881e-12,
            -4.788521866800005e-12, 2.7584201285322465e-12, 2.059173012734285e-12, -5.094985490798214e-12,
            6.555303896288861e-12, -2.5459772846247643e-12, -7.05844997698796e-12, -5.591236402426942e-12,
            6.592148314512037e-12, 6.391637531150312e-12, -1.2648790805791953e-12, -5.766000439027601e-13,
            3.1681633104059955e-12, -4.964387938599934e-12, 5.3007565983325745e-12, 3.9906418949904564e-12,
            -1.0805049464049288e-12, 2.5268966810787324e-12, -1.5086010016022079e-12, -4.563702595688546e-12,
            -6.8901868360500905e-12, 6.5641006107717065e-12, 2.8192040961644284e-12, -2.600186694505615e-12,
            5.1598949952289335e-12, 5.471570614204104e-12, -5.456881916406922e-12, -6.095840828339071e-12,
            5.114083597713007e-13, -5.104414840966087e-12, -7.197159735714835e-12, -5.183209063584932e-12,
            -5.9625404605211235e-12, -1.8334285143319394e-12, -6.755189203043058e-12, -5.434670675891403e-12,
            -4.406278082902628e-12, 4.074439489574277e-12, 5.257607461283409e-12, -2.2296047030639743e-12,
            2.744799390433405e-13, -1.8932433722162893e-13, 1.9066521706215717e-12, -6.722353579103619e-12,
            6.29981671855921e-12, -5.777369800739349e-12, -2.661874776551108e-12, 3.4831048244551795e-12,
            -2.3561006483721748e-12, -3.0586562010788403e-12, -1.7592107863679724e-12, -1.5374532838557263e-12,
            2.8553798869740095e-13, 3.2483504900938105e-12, -5.196257179796396e-12, -4.616777194360491e-13,
            -2.613512181642704e-12, 1.880863271591328e-12, -7.147150080624019e-12, -5.374620510393065e-12,
            -5.888648385393303e-12, 4.411606011560015e-12, -2.570403205926389e-12, -3.455443865368388e-12,
            -5.34749470031541e-12, 3.168666533185635e-12, -8.361089275408687e-13, 3.468931062826801e-12,
            -1.2886399284781026e-12, -7.1216035384358715e-12, -4.422054265227538e-12, -5.68776156667232e-12,
            3.5264506302135988e-12, -2.739854136364962e-12, 1.8905909306265266e-12, -2.754302464516038e-13,
            7.239092754135322e-12, -6.720604303266926e-12, 1.014480913004622e-12, -6.560700894486012e-12,
            4.502410709126945e-12, -7.672379803801012e-13, -4.159555279354085e-12, -1.3159122503769083e-12,
            4.04130841729425e-12, 5.924531974697465e-12, 1.9439982697593928e-12, -7.802917561553447e-13,
            5.792082724423978e-12, -7.0189582467574544e-12, 3.318047311719784e-12, -3.4010192856494645e-12,
            1.583984693540083e-12, 5.820951763891247e-12, 5.599516300517419e-12, -2.2419210102878448e-12,
            6.56554344701469e-13, 2.4525772270917435e-12, -3.2466773702738835e-12, 3.780564067018635e-12,
            4.290372580400307e-12, 4.527110148784379e-12, -6.180525552738884e-13, -6.172203707794612e-12,
            -4.680061428772321e-12, 6.266906436963107e-12, 2.02037535666972e-12, -3.751893359742677e-12,
            4.515625942842951e-12, -6.611331051150331e-12, 4.2317884578101985e-12, 5.942044723686323e-13,
            6.708003315420053e-12, -1.3218061043526064e-12, -5.256747802541494e-13, -6.258373215188078e-13,
            -7.102016426773308e-12, 1.2664741430504042e-12, -6.929079572938691e-12, -5.80585341123081e-12,
            -5.919395093544044e-12, -2.3983344627351694e-12, 4.237428450019491e-12, 1.886568837404591e-12,
            4.408036440195393e-12, 1.9273326442699732e-12, -1.469719159902125e-12, 6.376958453439514e-12,
            -3.764330304445248e-12, -6.388289508458937e-12, 3.286193389620924e-13, 3.4961931021321792e-12,
            -8.945265672028319e-13, 1.1466329371056473e-12, 7.145668745866518e-12, -7.120802939518393e-12,
            -5.525292898316522e-12, 1.4095634716262519e-12, -4.897532893728915e-12, 2.1297799877060554e-12,
            1.995271341467887e-12, -4.9568859382023975e-12, -2.3169189475001527e-12, -5.96864965360714e-12,
            4.037550642980004e-12, 6.1631236455522504e-12, 5.6488452502429885e-12, 9.884717988328659e-13,
            -5.87282301628567e-12, 7.285358236646633e-13, 2.3018862745380878e-12, 2.606173997425937e-13,
            -2.7121267436983036e-12, -6.679373218806319e-12, -3.84842186742852e-12, 2.992578304321738e-12,
            -3.3452372524327184e-12, 5.727609235208852e-16, -5.078077436740809e-13, -2.297064562873796e-13,
            5.535692873113826e-12, 3.4929006484326577e-12, 2.5626312573530337e-12, 1.3954351614701813e-12,
            -3.9882916036441227e-13, -5.513952109519597e-12, 6.952376027391077e-12, 5.593169151741484e-12,
            5.467377630578094e-12, 6.861080202027489e-12, 6.864659058192761e-12, -3.5461548273376445e-12,
            1.2816720757972595e-12,
        ];
    }
}
