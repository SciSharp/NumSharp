using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace NumSharp.Utilities
{
    public static partial class NDFloatMath
    {
        // Fresh outputs only. A block's uncertain lanes reread their original inputs.
        // This leaves scalar, aliased out= and masked calls on the original kernel.
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        internal static unsafe bool TryExp2Dense(double* src, double* dst, long count, bool firstRun = true)
        {
            long i = 0;
            fixed (double* high = Exp2High, low = Exp2Low)
            {
                for (; i <= count - 32; i += 32)
                {
                    uint uncertain = 0;
                    for (int j = 0; j < 32; j += 4)
                        uncertain |= Exp2Four(src + i + j, dst + i + j, high, low) << j;

                    // The caller can hand the entire array to the original kernel
                    // when the first block is dominated by exceptional values.
                    // Never discard earlier rows when a later tile hits this limit.
                    if (firstRun && i == 0 && BitOperations.PopCount(uncertain) > 16)
                        return false;
                    while (uncertain != 0)
                    {
                        long at = i + BitOperations.TrailingZeroCount(uncertain);
                        dst[at] = Math.Pow(2, src[at]);
                        uncertain &= uncertain - 1;
                    }
                }
            }

            for (; i < count; i++)
                dst[i] = Math.Pow(2, src[i]);
            return true;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static unsafe uint Exp2Four(double* src, double* dst, double* high, double* low)
        {
            // x = k/128 + r. The low seven bits select 2^(i/128). The signed
            // high bits scale the normal result by an exact power of two.
            var x = Vector256.Load(src);
            var k = Avx.ConvertToVector128Int32(x * Vector256.Create(128.0));
            var index = k & Vector128.Create(127);
            var h = Avx2.GatherVector256(high, index, 8);
            var tail = Avx2.GatherVector256(low, index, 8);
            var r = Fma.MultiplyAdd(Avx.ConvertToVector256Double(k), Vector256.Create(-1.0 / 128), x);

            var step = Exp2Step(r, tail, h);
            var sum = h + step;
            var scale = Avx2.ConvertToVector256Int64(k >> 7) << 52;
            (sum.AsInt64() + scale).AsDouble().Store(dst);

            // FastTwoSum residual, since h dominates step. Leave a 1/16-ulp
            // margin on either side of every midpoint for the platform Pow.
            // Use the smaller spacing at 1 as well as immediately below it.
            const double limit = 7.0 / (1L << 56);
            var error = Vector256.Abs((sum - h) - step);
            var bound = Vector256.ConditionalSelect(Vector256.LessThanOrEqual(sum, Vector256.Create(1.0)),
                Vector256.Create(limit / 2), Vector256.Create(limit));
            var safe = Vector256.LessThan(error, bound) &
                       Vector256.LessThan(Vector256.Abs(x), Vector256.Create(1021.0));
            return ~safe.ExtractMostSignificantBits() & 15u;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector256<double> Exp2Step(Vector256<double> r, Vector256<double> tail, Vector256<double> h)
        {
            // Taylor coefficients log(2)^j / j! on |r| <= 1/256. Add the table's
            // relative error before the final rounding of the significand.
            var p = Fma.MultiplyAdd(Vector256.Create(0.0001540353039338161), r, Vector256.Create(0.0013333558146428443));
            p = Fma.MultiplyAdd(p, r, Vector256.Create(0.009618129107628477));
            p = Fma.MultiplyAdd(p, r, Vector256.Create(0.05550410866482158));
            p = Fma.MultiplyAdd(p, r, Vector256.Create(0.24022650695910072));
            p = Fma.MultiplyAdd(p, r, Vector256.Create(0.6931471805599453));
            return Fma.MultiplyAdd(p, r, tail) * h;
        }

        // Normal-range exp for host-checked exponential and cosh loops.
        // The shift rounds a * (128 / ln 2) to k. Its low seven bits
        // select the table row, the higher bits adjust the exponent.
        // For pow(2, x), retain the low part of x * ln(2) until after
        // reducing the high part, in the same order as the host.
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static unsafe Vector256<double> ExpReduced(Vector256<double> a, bool binary = false)
        {
            var correction = Vector256<double>.Zero;
            if (binary)
            {
                var ln2 = Vector256.Create(0.6931471805599453);
                var hi = a * ln2;
                correction = a * Vector256.Create(2.3190468138462996e-17) + Fma.MultiplySubtract(a, ln2, hi);
                a = hi;
            }
            var shift = Vector256.Create(6755399441055744.0);
            var z = Fma.MultiplyAdd(a, Vector256.Create(184.6649652337873), shift);
            var kd = z - shift;
            var index = z.AsInt64() & Vector256.Create(127L);
            Vector256<double> h, tail;
            fixed (double* high = Exp2High, low = Exp2Low)
            {
                h = Avx2.GatherVector256(high, index, 8);
                tail = Avx2.GatherVector256(low, index, 8);
            }
            var r = Fma.MultiplyAdd(kd, Vector256.Create(-0.005415212348111709), a);
            r = Fma.MultiplyAdd(kd, Vector256.Create(-1.2864023111638346e-14), r);
            if (binary) r += correction;
            var r2 = r * r;
            var p = Fma.MultiplyAdd(r, Vector256.Create(0.16666666666665886), Vector256.Create(0.49999999999996786));
            var q = Fma.MultiplyAdd(r, Vector256.Create(0.008333335853059549), Vector256.Create(0.0416666808410674));
            var t = Fma.MultiplyAdd(r2, p, r + tail);
            t = Fma.MultiplyAdd(r2 * r2, q, t);
            var scale = (h.AsInt64() + ((z.AsInt64() & Vector256.Create(-128L)) << 45)).AsDouble();
            return Fma.MultiplyAdd(t, scale, scale);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static unsafe Vector512<double> ExpReduced(Vector512<double> a, bool binary = false)
        {
            var correction = Vector512<double>.Zero;
            if (binary)
            {
                var ln2 = Vector512.Create(0.6931471805599453);
                var hi = a * ln2;
                correction = a * Vector512.Create(2.3190468138462996e-17) + Avx512F.FusedMultiplySubtract(a, ln2, hi);
                a = hi;
            }
            var shift = Vector512.Create(6755399441055744.0);
            var z = Avx512F.FusedMultiplyAdd(a, Vector512.Create(184.6649652337873), shift);
            var kd = z - shift;
            var index = z.AsInt64() & Vector512.Create(127L);
            Vector512<double> h, tail;
            fixed (double* high = Exp2High, low = Exp2Low)
            {
                h = Vector512.Create(Avx2.GatherVector256(high, index.GetLower(), 8),
                    Avx2.GatherVector256(high, index.GetUpper(), 8));
                tail = Vector512.Create(Avx2.GatherVector256(low, index.GetLower(), 8),
                    Avx2.GatherVector256(low, index.GetUpper(), 8));
            }
            var r = Avx512F.FusedMultiplyAdd(kd, Vector512.Create(-0.005415212348111709), a);
            r = Avx512F.FusedMultiplyAdd(kd, Vector512.Create(-1.2864023111638346e-14), r);
            if (binary) r += correction;
            var r2 = r * r;
            var p = Avx512F.FusedMultiplyAdd(r, Vector512.Create(0.16666666666665886), Vector512.Create(0.49999999999996786));
            var q = Avx512F.FusedMultiplyAdd(r, Vector512.Create(0.008333335853059549), Vector512.Create(0.0416666808410674));
            var t = Avx512F.FusedMultiplyAdd(r2, p, r + tail);
            t = Avx512F.FusedMultiplyAdd(r2 * r2, q, t);
            var scale = (h.AsInt64() + ((z.AsInt64() & Vector512.Create(-128L)) << 45)).AsDouble();
            return Avx512F.FusedMultiplyAdd(t, scale, scale);
        }

        // For i = 0..127, evaluate t = 2^(i/128) with 100 decimal digits.
        // High[i] = round64(t), Low[i] = round64(t / High[i] - 1).
        internal static ReadOnlySpan<double> Exp2High =>
        [
            1.0, 1.0054299011128027, 1.0108892860517005, 1.016378314910953,
            1.0218971486541166, 1.0274459491187637, 1.0330248790212284, 1.0386341019613787,
            1.0442737824274138, 1.0499440858006872, 1.0556451783605572, 1.061377227289262,
            1.0671404006768237, 1.0729348675259756, 1.0787607977571199, 1.0846183622133092,
            1.0905077326652577, 1.0964290818163769, 1.102382583307841, 1.1083684117236787,
            1.1143867425958924, 1.1204377524096067, 1.1265216186082418, 1.1326385195987192,
            1.1387886347566916, 1.1449721444318042, 1.1511892299529827, 1.1574400736337511,
            1.1637248587775775, 1.1700437696832502, 1.1763969916502812, 1.182784710984341,
            1.189207115002721, 1.1956643920398273, 1.202156731452703, 1.2086843236265816,
            1.215247359980469, 1.2218460329727576, 1.22848053610687, 1.2351510639369334,
            1.241857812073484, 1.2486009771892048, 1.255380757024691, 1.2621973503942507,
            1.2690509571917332, 1.275941778396392, 1.2828700160787783, 1.2898358734066657,
            1.2968395546510096, 1.3038812651919358, 1.3109612115247644, 1.318079601266064,
            1.3252366431597413, 1.3324325470831615, 1.339667524053303, 1.3469417862329458,
            1.3542555469368927, 1.3616090206382248, 1.3690024229745905, 1.3764359707545302,
            1.383909881963832, 1.3914243757719262, 1.3989796725383112, 1.4065759938190154,
            1.4142135623730951, 1.4218926021691656, 1.42961333839197, 1.4373759974489824,
            1.4451808069770467, 1.4530279958490526, 1.460917794180647, 1.4688504333369818,
            1.4768261459394993, 1.4848451658727524, 1.4929077282912648, 1.5010140696264256,
            1.5091644275934228, 1.5173590411982147, 1.5255981507445384, 1.533881997840956,
            1.5422108254079407, 1.550584877685, 1.559004400237837, 1.567469639965553,
            1.5759808451078865, 1.5845382652524937, 1.593142151342267, 1.6017927556826934,
            1.6104903319492543, 1.6192351351948637, 1.6280274218573478, 1.6368674497669644,
            1.645755478153965, 1.6546917676561943, 1.6636765803267364, 1.6727101796415966,
            1.681792830507429, 1.6909247992693053, 1.7001063537185235, 1.709337763100463,
            1.718619298122478, 1.7279512309618377, 1.7373338352737062, 1.746767386199169,
            1.7562521603732995, 1.7657884359332727, 1.7753764925265212, 1.785016611318935,
            1.7947090750031072, 1.804454167806624, 1.8142521755003989, 1.8241033854070534,
            1.8340080864093424, 1.843966568958626, 1.8539791250833855, 1.864046048397789,
            1.8741676341103, 1.8843441790323345, 1.8945759815869656, 1.9048633418176741,
            1.9152065613971474, 1.925605943636125, 1.9360617934922943, 1.9465744175792332,
            1.9571441241754002, 1.9677712232331759, 1.978456026387951, 1.9891988469672663
        ];

        internal static ReadOnlySpan<double> Exp2Low =>
        [
            0.0, 9.447885451727066e-17, -1.507066976926039e-17, -5.679155082825012e-17,
            4.9997448722726326e-17, -4.823683599994895e-17, 7.357846871247418e-18, 5.773230223741951e-17,
            8.189317638195515e-17, 5.326891139980878e-17, 1.6665881442326747e-18, -1.128113245461828e-17,
            -7.402825309426177e-17, -3.578659767309563e-18, -6.170654745608695e-17, 2.919139999949279e-17,
            -2.7939114859515733e-17, -5.399285355184285e-17, 4.776959425256223e-17, -7.927701432338473e-17,
            9.341710609905046e-17, -5.534520675707472e-17, 4.585670326662351e-17, 2.8582430411116143e-17,
            7.826573258636076e-17, 4.053626906769216e-17, 2.823784425951061e-17, -7.882802262487991e-17,
            3.2904726646008416e-17, -1.5792094703347882e-18, 4.721368121170128e-17, 1.3045277096919659e-17,
            3.3484623336251524e-17, 3.8611199774925664e-17, 5.527550048505249e-17, -3.927184172445234e-17,
            -6.346552106729483e-17, -8.684417614865944e-17, -1.5456342819397733e-17, -8.70763476495455e-17,
            3.750854201303127e-17, -6.616854503526488e-17, -5.346099009198751e-18, -2.443726321015018e-17,
            2.1023049675215714e-18, 7.771067937501065e-17, 1.3357510088834541e-17, 6.938291696959204e-17,
            1.9572585293112036e-17, 6.632256961675804e-17, -5.478069123926778e-17, -4.140839310392624e-17,
            -2.1571477251208752e-17, -3.8287766552120535e-17, 6.663804589232195e-17, 2.3936187400285282e-17,
            5.68648095791174e-17, 1.1264523354521684e-18, 7.007875046906994e-17, -5.0119214278381254e-17,
            -4.8923067513522756e-17, -3.5260089953269434e-17, -6.872303720902018e-17, 5.001446664133532e-18,
            -6.835808657661922e-17, -1.1307344092910212e-17, -8.416011634717156e-18, -2.9247977035436566e-17,
            -2.092304381843353e-17, -3.9778645875427124e-17, -3.833464968654295e-17, 5.763611164480894e-17,
            -2.3591094770850053e-17, 7.260074661098575e-17, 9.50689710108796e-18, -4.272956133839906e-17,
            -6.735219232374683e-17, -2.8396044410430936e-17, -7.226635472101257e-17, 5.786121003395918e-17,
            5.1548301170786783e-17, -9.416257568878152e-18, 2.4253985766689806e-17, -6.604314051707707e-17,
            -6.432131775424189e-18, -1.2204007601863921e-17, -6.336161863401293e-17, -3.7800879246373815e-17,
            1.5341410053603723e-17, 1.2932855580427452e-17, -4.123367330661149e-17, 4.703083974463456e-17,
            -6.152602891550265e-17, 5.827849326195279e-17, 3.540948262646183e-17, -3.2741571320938764e-17,
            4.875160526227062e-17, -5.718569790077838e-17, -4.719539664590972e-18, -5.773451958805706e-17,
            -1.0772487078934056e-17, -6.221808618533911e-17, 1.821405440362259e-17, -6.155536546227639e-17,
            1.685487290628973e-17, 5.3581249177694816e-17, 3.621615935336894e-17, 8.588379527574144e-18,
            1.01562190116415e-17, -2.869134889187244e-17, -5.495118966122005e-17, -5.56965572431627e-17,
            1.790126907604513e-17, -3.2211766346200164e-17, 5.265370768556274e-17, 3.5089866402403033e-17,
            -3.266924100901318e-17, -4.3657593008079375e-17, 1.7963932659833022e-17, 3.4300925275214166e-17,
            -5.545065618639427e-17, -5.149009745457733e-17, 5.336805878514151e-17, 3.498978661192973e-17,
            4.5784915277060095e-17, -5.241934575393899e-17, 2.0414278897578303e-17, 4.124842848606488e-18
        ];
    }
}
