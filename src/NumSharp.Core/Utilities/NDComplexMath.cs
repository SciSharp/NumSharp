using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;

namespace NumSharp.Utilities
{
    /// <summary>
    /// Complex-math helpers backing NumSharp's complex (<c>complex128</c>) unary ufuncs. Each entry
    /// point reproduces NumPy 2.4.2 bit-for-bit (or within 3 ULP on the finite interior), verified by
    /// a 504-point bit-exact sweep and a layout sweep (contiguous / F-contiguous / strided /
    /// transposed / reversed / sliced / broadcast / 0-d). Most are direct ports of NumPy's own
    /// routines in <c>npy_math_complex.c.src</c> (the FreeBSD msun implementations) because
    /// <c>System.Numerics.Complex</c> diverges on large magnitudes, the unit circle, tiny/subnormal
    /// values, branch cuts, and signed zeros. Every non-finite input additionally matches NumPy's
    /// exact NaN SIGN bit-for-bit (win-amd64 = MSVC UCRT complex functions): the "produce a NaN" slots
    /// emit the positive <c>NPY_NAN</c>; <c>csqrt/clog/cnc_log1p/cexp</c> PROPAGATE an input NaN's sign;
    /// <c>csinh/ccosh</c> CANONICALISE to +NaN (so <c>csin/ccos</c> follow the transform's negate),
    /// while <c>ctanh</c> propagates; and a genuine <c>0/0 · inf-inf · inf*0</c> keeps its x86-negative
    /// sign on both engines. Gated by the complex-unary NaN-contract oracle tier (raw-byte NaN compare).
    ///
    /// <para><b>Ported NumPy algorithms.</b>
    /// <see cref="Log"/> = <c>npy_clog</c> (four-regime rescale incl. the near-|z|=1 <c>log1p</c>
    /// path; drives <see cref="Log10"/> and the engine's <c>log2</c>); <see cref="Sinh"/>/
    /// <see cref="Cosh"/> = textbook <c>sinh/cosh(x)·trig(y)</c> with a <c>y==0</c> guard (so a huge
    /// real part doesn't become <c>inf·0 = NaN</c>) and the C99 Annex G non-finite tables;
    /// <see cref="Tanh"/> = Kahan's <c>npy_ctanh</c> (markedly more accurate than the BCL near
    /// <c>±π/2</c>) + the <c>|x|≥22</c> overflow-safe branch; <see cref="Sin"/>/<see cref="Cos"/>/
    /// <see cref="Tan"/> route through those exactly as NumPy defines <c>csin/ccos/ctan</c>;
    /// <see cref="Atan"/> = the full <c>npy_catanh</c> (real <c>atanh</c>/<c>atan</c> on the axes, the
    /// <c>log1p</c> interior, and an exponent-classified <c>real_part_reciprocal</c>);
    /// <see cref="Exp"/> = <c>npy_cexp</c>; <see cref="Sqrt"/> = <c>npy_csqrt</c>;
    /// <see cref="Expm1"/> = <c>nc_expm1</c> with a Goldberg real <c>expm1</c>;
    /// <see cref="Square"/> = <c>vfmaddsub</c> <c>z·z</c> (matches NumPy's SIMD complex multiply
    /// overflow/cancellation AND NaN sign); <see cref="Reciprocal"/> = the <c>CDOUBLE_reciprocal</c>
    /// ufunc loop (division-form imaginary term, NaN-sign correct);
    /// <see cref="Exp2"/>/<see cref="Log1p"/> compose the above; <see cref="Abs"/> = NumPy's SIMD
    /// <c>simd_cabsolute</c> (<c>loops_unary_complex.dispatch</c>: <c>sqrt(fma(r, r, 1))·larger</c>, with
    /// C99 <c>hypot</c>'s rule that an infinite component yields <c>+inf</c> even alongside a NaN — the
    /// .NET 8 <c>Complex.Abs</c> returns NaN there).</para>
    ///
    /// <para><b>Still delegating to the BCL (at parity):</b> <see cref="Asin"/> and <see cref="Acos"/>
    /// use <see cref="Complex.Asin"/>/<see cref="Complex.Acos"/> on the finite interior with
    /// signed-zero / branch-cut fixups, and the C99 non-finite tables otherwise.</para>
    ///
    /// <para><b>Accepted residuals (pathological FINITE inputs only, beyond 3 ULP — NaN sign is NOT
    /// among them, it is byte-exact):</b> <c>arccos</c> with a sub-<c>DBL_MIN</c> imaginary part flushes
    /// the denormal real part to 0 where NumPy's <c>cacos</c> hard-work kernel keeps it (~5.8e-309);
    /// <c>sinh/cosh</c> (and the <c>sin/cos</c> that route through them) at the <c>|x|∈[710,710.13]</c>
    /// overflow edge differ because Windows' CRT <c>sinh</c> overflows where .NET's stays finite.</para>
    ///
    /// <para><b>Perf:</b> each public entry point is a tiny finite-path wrapper marked
    /// <see cref="MethodImplOptions.AggressiveInlining"/> so the JIT folds it into the IL-emitted
    /// unary kernel (no per-element call frame); the rare non-finite / special-value tables live in
    /// cold helpers marked <see cref="MethodImplOptions.AggressiveOptimization"/> (kept out-of-line so
    /// the hot wrapper stays inlineable, fully optimized when hit). A benchmark of an IL-inlined
    /// variant vs this <c>call</c>-based form showed the per-element cost is dominated by the
    /// transcendental, so hand-emitting the formulas is not worth the duplication.</para>
    /// </summary>
    public static class NDComplexMath
    {
        // NPY_PI_2 / NPY_LOGE2 (npy_math.h). Math.PI/2 == NPY_PI_2 bit-for-bit.
        private const double PI_2 = Math.PI / 2.0;
        private const double LOGE2 = 0.6931471805599453;

        // NumPy's NPY_NAN is the POSITIVE quiet NaN (bits 0x7ff8_0000_0000_0000). .NET's
        // double.NaN is the NEGATIVE-signed quiet NaN (0xfff8...). On win-amd64 NumPy's complex
        // ufuncs run through MSVC's UCRT C99 complex functions, which emit this positive NaN in
        // every "produce a NaN" special path. A NaN produced by genuine invalid arithmetic
        // (inf-inf, 0/0, inf*0) or an explicit negate is x86-negative on BOTH engines and is left
        // as arithmetic (so it stays byte-identical to NumPy). This constant stands in wherever the
        // msun/UCRT reference "returns a dNaN" so the sign matches NumPy 2.4.2 bit-for-bit; it is
        // gated by the complex-unary NaN-contract oracle tier. See docs/bugs history for the sweep.
        private static readonly double NAN = BitConverter.Int64BitsToDouble(unchecked((long)0x7FF8000000000000L));

        // ctanh large-|x| threshold (npy_ctanh TANH_HUGE) and DBL_MAX/4 + DBL_MIN clog rescale bounds.
        internal const double TANH_HUGE = 22.0;
        private const double DBL_MAX_4 = 1.7976931348623157e+308 / 4.0;
        private const double DBL_MIN = 2.2250738585072014e-308;
        private const int DBL_MANT_DIG = 53;
        private const int DBL_MAX_EXP = 1024;

        // npy_catanh (FreeBSD msun) constants (double precision).
        private const double DBL_EPSILON = 2.2204460492503131e-16;
        private const double RECIP_EPSILON = 1.0 / DBL_EPSILON;          // ~4.5e15: switch to 1/z form
        private const double SQRT_3_EPSILON = 2.5809568279517849e-8;    // sqrt(3*EPS): tiny-input return-z bound
        private const double PIO2_LO = 6.1232339957367659e-17;          // pio2_hi + pio2_lo == pio2_hi (inexact)
        private const double SUMSQ_SQRT_MIN = 1.4916681462400413e-154;  // sqrt(DBL_MIN): _sum_squares underflow guard

        /// <summary>
        /// <c>|z|</c> — the complex magnitude exactly as NumPy 2.x's <c>np.abs</c> computes it: the
        /// <c>simd_cabsolute</c> kernel of <c>loops_unary_complex.dispatch.c.src</c>,
        /// <c>sqrt(fma(ratio, ratio, 1)) · larger</c> with <c>ratio = smaller / larger</c>. A ±infinite
        /// real or imaginary part returns <c>+inf</c> regardless of the other part (including NaN); a NaN
        /// component with no infinity returns the POSITIVE NaN (<c>0x7ff8…</c>, NumPy's <c>NPY_NAN</c>,
        /// where <see cref="Complex.Abs"/> emits .NET's negative <c>0xfff8…</c>).
        /// </summary>
        /// <param name="z">The complex value.</param>
        /// <returns>The magnitude, bit-identical to NumPy's on every FMA-capable host.</returns>
        /// <remarks>
        ///     <para><b>The multiply-add is FUSED, and that is the whole point.</b> NumPy's kernel spells
        ///     the inner term <c>npyv_muladd(ratio, ratio, 1.0)</c>, which is a real fused multiply-add on
        ///     every target its dispatcher picks on current hardware: <c>vfmaq_f64</c> on arm64 (NEON has
        ///     FMA in its baseline) and <c>_mm256_fmadd_pd</c> on x86-64 (the <c>X86_V3</c> = AVX2+FMA3
        ///     target). <see cref="Complex.Abs"/> — which this method deferred to until 2026-09 — computes
        ///     the same formula UNFUSED (<c>1.0 + ratio * ratio</c>, two roundings), and measured over 1M
        ///     random complex values on an AVX2+FMA3 host it disagreed with <c>numpy.abs</c> on 35.5% of
        ///     them, while the fused form matched all 1,000,000. The byte-exact tests had passed only
        ///     because their inputs happened to avoid the difference (integer-valued pools make
        ///     <c>ratio²</c> exact, so both forms agree); a windowed FFT spectrum on macOS did not.
        ///     <see cref="Math.FusedMultiplyAdd(double,double,double)"/> is a hardware FMA where one
        ///     exists and a correctly-rounded software FMA elsewhere, so NumSharp's answer is the same
        ///     on every host. NumPy's is not: on an x86-64 CPU WITHOUT FMA3 its dispatcher falls back to
        ///     the <c>X86_V2</c> target, whose <c>npyv_muladd</c> is an unfused mul+add, and there the two
        ///     libraries differ again — a CPU class no current runner or desktop belongs to.</para>
        ///     <para>NumPy also routes non-SIMD-loadable strides and overlapping operands through the
        ///     scalar <c>npy_hypot</c> (the platform libm's <c>hypot</c>); NumSharp always evaluates
        ///     this kernel's formula, which is what every ordinary array layout gets from NumPy.</para>
        /// </remarks>
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        public static double Abs(Complex z)
        {
            if (double.IsInfinity(z.Real) || double.IsInfinity(z.Imaginary))
                return double.PositiveInfinity;
            if (double.IsNaN(z.Real) || double.IsNaN(z.Imaginary))
                return NAN;

            double re = Math.Abs(z.Real), im = Math.Abs(z.Imaginary);
            double larger = Math.Max(re, im), smaller = Math.Min(re, im);

            // NumPy masks the division when larger == 0 (npyv_ifdivz), making ratio 0, hypot 1 and the
            // result 1·0 = +0 — returning larger (+0, both parts were |.|-ed) is that value exactly.
            if (larger == 0.0)
                return larger;

            double ratio = smaller / larger;
            return Math.Sqrt(Math.FusedMultiplyAdd(ratio, ratio, 1.0)) * larger;
        }

        // NumPy's CFLOAT absolute loop rounds the ratio, the square root and the final product in binary32.
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static float Abs64(Complex64 z)
        {
            if (float.IsInfinity(z.Real) || float.IsInfinity(z.Imaginary))
                return float.PositiveInfinity;
            if (float.IsNaN(z.Real) || float.IsNaN(z.Imaginary))
                return BitConverter.Int32BitsToSingle(0x7FC00000);

            float real = MathF.Abs(z.Real), imaginary = MathF.Abs(z.Imaginary);
            float larger = MathF.Max(real, imaginary);
            if (larger == 0f)
                return 0f;
            float ratio = MathF.Min(real, imaginary) / larger;
            return MathF.Sqrt(MathF.FusedMultiplyAdd(ratio, ratio, 1f)) * larger;
        }

        /// <summary>
        /// The direction of <paramref name="z"/>, <c>z / |z|</c> part by part: <c>np.sign</c>'s complex loop (<c>CDOUBLE_sign</c>).
        /// </summary>
        /// <param name="z">The complex value.</param>
        /// <returns>A number of magnitude 1 whose zero parts keep their sign; 0 for a zero, and for a non-finite number what
        /// <see cref="SignOfUnusual"/> says.</returns>
        /// <remarks>
        /// NumPy divides by <c>npy_hypot</c>, the C library's, and not by <c>np.abs</c>'s vector kernel (<see cref="Abs"/>), which rounds
        /// the other way for a quarter of all numbers: with it, 405,553 of 1.6 million random signs had another last bit than NumPy's.
        /// The runtime's <c>Complex / double</c> would not do either: since .NET 11 it loses the sign of a zero part.
        /// </remarks>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Complex Sign(Complex z)
        {
            double re = z.Real, im = z.Imaginary, square = re * re + im * im;
            // Between these bounds neither square has overflowed or lost bits to underflow that count, so hypot IS the root of their sum
            // (NDHypotMath.Hypot takes the same step, after looking at the exponents). A zero, an infinity and a NaN are outside.
            if (square > 1e-300 && square < 1e300)
            {
                double magnitude = Math.Sqrt(square);
                return new Complex(re / magnitude, im / magnitude);
            }

            return SignOfUnusual(re, im);
        }

        /// <summary><see cref="Sign"/> of a number that is 0, not finite, very large or very small: NumPy's branches in its order.</summary>
        /// <param name="re">The real part.</param>
        /// <param name="im">The imaginary part.</param>
        /// <returns><c>0+0j</c> for a zero; NumPy's positive NaN in both parts for a NaN without an infinity and for two infinities, which
        /// have no direction; the unit on the axis of a single infinity, <c>±1+0j</c> or <c>0±1j</c>; otherwise <c>z / |z|</c>.</returns>
        private static Complex SignOfUnusual(double re, double im)
        {
            double magnitude = NDHypotMath.Hypot(re, im);
            if (double.IsNaN(magnitude))
                return new Complex(NAN, NAN);
            if (double.IsInfinity(magnitude))
            {
                bool infiniteReal = double.IsInfinity(re);
                return infiniteReal && double.IsInfinity(im) ? new Complex(NAN, NAN)
                    : infiniteReal ? new Complex(Math.CopySign(1.0, re), 0.0)
                    : new Complex(0.0, Math.CopySign(1.0, im));
            }

            return magnitude == 0.0 ? Complex.Zero : new Complex(re / magnitude, im / magnitude);
        }

        /// <summary>
        /// The real part of <paramref name="z"/> (<c>z.Real</c>) — <c>np.real</c>'s complex loop
        /// (complex128 → float64). A <b>static</b> pass-by-value helper (not the instance
        /// <see cref="Complex.Real"/> property) so a caller with a <see cref="Complex"/> already on the
        /// evaluation stack can extract the lane with a single <c>call</c>, no local/address — the shape
        /// the fused <c>NDExpr</c> kernel emits (mirroring <see cref="Abs(Complex)"/>).
        /// </summary>
        /// <param name="z">The complex value.</param>
        /// <returns><c>z.Real</c>.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        public static double RealPart(Complex z) => z.Real;

        /// <summary>
        /// The imaginary part of <paramref name="z"/> (<c>z.Imaginary</c>) — <c>np.imag</c>'s complex loop
        /// (complex128 → float64). A <b>static</b> pass-by-value helper for the same reason as
        /// <see cref="RealPart"/>: it is called on a <see cref="Complex"/> value sitting on the fused
        /// kernel's IL stack.
        /// </summary>
        /// <param name="z">The complex value.</param>
        /// <returns><c>z.Imaginary</c>.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        public static double ImagPart(Complex z) => z.Imaginary;

        /// <summary>
        /// The phase angle of <paramref name="z"/> in radians, <c>atan2(im, re)</c> — <c>np.angle</c>'s
        /// complex loop (complex128 → float64), the counterclockwise angle from the positive real axis in
        /// <c>(-pi, pi]</c>. Bit-identical to <c>np.angle(complex)</c> on win-amd64 because both this
        /// <see cref="Math.Atan2(double, double)"/> and NumPy's <c>npy_atan2</c> resolve to the same MSVC
        /// <c>ucrtbase</c> routine (the arctanh/arctan2 host-libm class). A <b>static</b> pass-by-value
        /// helper, called on a <see cref="Complex"/> value on the fused kernel's IL stack.
        /// </summary>
        /// <param name="z">The complex value.</param>
        /// <returns><c>atan2(z.Imaginary, z.Real)</c>.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        public static double Angle(Complex z) => Math.Atan2(z.Imaginary, z.Real);

        #region helpers

        /// <summary>True when <paramref name="d"/> is negative zero (<c>-0.0</c>).</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        private static bool IsNegZero(double d) => d == 0.0 && double.IsNegative(d);

        /// <summary>True when <paramref name="d"/> is positive zero (<c>+0.0</c>).</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        private static bool IsPosZero(double d) => d == 0.0 && !double.IsNegative(d);

        /// <summary><c>hypot</c> that returns <c>+inf</c> if either part is infinite (C99), used by
        /// the large-value / non-finite inverse-trig paths.</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        private static double HypotInf(double x, double y)
        {
            x = Math.Abs(x);
            y = Math.Abs(y);
            if (double.IsInfinity(x) || double.IsInfinity(y))
                return double.PositiveInfinity;
            return Math.Sqrt(x * x + y * y);
        }

        /// <summary>NumPy <c>_clog_for_large_values</c> reduced to the (possibly-infinite) magnitudes
        /// reached by the inverse-trig non-finite paths: <c>(log hypot(x,y), atan2(y,x))</c>.</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        private static void ClogLarge(double x, double y, out double rr, out double ri)
        {
            rr = Math.Log(HypotInf(x, y));
            ri = Math.Atan2(y, x);
        }

        #endregion

        #region hyperbolic (sinh / cosh / tanh)

        /// <summary>
        /// Complex hyperbolic cosine matching NumPy. The <c>y == 0</c> guard returns <c>(cosh(x), x*y)</c>
        /// so a large <c>x</c> does not produce the BCL's <c>sinh(x)*sin(0) = inf*0 = NaN</c> imaginary
        /// part (this is what lets <see cref="Cos"/> handle a huge imaginary input); the general finite
        /// case is the textbook <c>cosh(x)cos(y) + i sinh(x)sin(y)</c>, which overflows to ±inf exactly
        /// where NumPy's libm does (probed: <c>|x| &gt;= ~710.5</c>). Non-finite inputs follow C99 Annex G.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        public static Complex Cosh(Complex z)
        {
            double x = z.Real, y = z.Imaginary;
            if (double.IsFinite(x) && double.IsFinite(y))
            {
                if (y == 0.0)                                  // cosh(x + I0) = cosh(x) + I (x*0) — keeps sign(x*0)
                    return new Complex(Math.Cosh(x), x * y);
                return new Complex(Math.Cosh(x) * Math.Cos(y), Math.Sinh(x) * Math.Sin(y));
            }
            return CoshSpecial(x, y);
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static Complex CoshSpecial(double x, double y)
        {
            // NumPy 2.4.2 (win-amd64) runs MSVC UCRT ccosh: every "dNaN" slot is the positive NPY_NAN
            // (it CANONICALISES — ccosh(-NaN, y) is still +NaN, verified vs 2.4.2), only the ±0/±Inf
            // signs are carried arithmetically. Emitting the positive NaN (not a sign-propagating x*x)
            // is also what lets the derived ccos match after its transform. Verified bit-for-bit.
            // cosh(+-0 +- I(Inf|NaN)) = NaN + I 0, zero-sign = sign(y) for Inf y, sign(x) for NaN y
            if (x == 0.0)
                return new Complex(NAN, Math.CopySign(0.0, double.IsInfinity(y) ? y : x));
            // cosh((Inf|NaN) +- I0) = (Inf|NaN) + I sign-0  (NaN x treated positive for the zero-sign)
            if (y == 0.0)
                return new Complex(double.IsInfinity(x) ? double.PositiveInfinity : NAN,
                                   Math.CopySign(0.0, double.IsNaN(x) ? 1.0 : x) * y);
            // cosh(finite +- I(Inf|NaN)) = NaN + I NaN
            if (double.IsFinite(x))
                return new Complex(NAN, NAN);
            // cosh(+-Inf + I y)  (cosh is even: +Inf magnitude either way)
            if (double.IsInfinity(x))
            {
                if (!double.IsFinite(y))            // cosh(+-Inf +- I(Inf|NaN)) = +Inf + I NaN
                    return new Complex(double.PositiveInfinity, NAN);
                // glibc uses sinh(x)'s sign on the imaginary component.
                return new Complex((x * x) * Math.Cos(y), (UseGlibc ? x : x * x) * Math.Sin(y));
            }
            // cosh(NaN + I y) = NaN + I NaN
            return new Complex(NAN, NAN);
        }

        /// <summary>
        /// Complex hyperbolic sine matching NumPy. The <c>y == 0</c> guard returns <c>(sinh(x), y)</c>
        /// (so <c>sinh(huge + I0)</c> stays <c>(±inf, ±0)</c> instead of the BCL's <c>cosh(x)*sin(0) =
        /// inf*0 = NaN</c>); the general finite case is the textbook <c>sinh(x)cos(y) + i cosh(x)sin(y)</c>,
        /// overflowing to ±inf exactly where NumPy's libm does. Non-finite inputs follow C99 Annex G.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        public static Complex Sinh(Complex z)
        {
            double x = z.Real, y = z.Imaginary;
            if (double.IsFinite(x) && double.IsFinite(y))
            {
                if (y == 0.0)                                  // sinh(x + I0) = sinh(x) + I y (keeps sign(y))
                    return new Complex(Math.Sinh(x), y);
                return new Complex(Math.Sinh(x) * Math.Cos(y), Math.Cosh(x) * Math.Sin(y));
            }
            return SinhSpecial(x, y);
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static Complex SinhSpecial(double x, double y)
        {
            // NumPy 2.4.2 (win-amd64) MSVC UCRT csinh: like ccosh it CANONICALISES every "dNaN" slot to
            // the positive NPY_NAN (csinh(-NaN, y) is +NaN, verified vs 2.4.2), carrying only the
            // ±0/±Inf signs. The positive NaN (not a sign-propagating x*x) is also what makes the
            // derived csin/ctan match after their -Re negate. Verified bit-for-bit.
            // sinh(+-0 +- I(Inf|NaN)) = sign(+-0)0 + I NaN
            if (x == 0.0)
                return new Complex(Math.CopySign(0.0, x), NAN);
            // sinh((Inf|NaN) +- I0)
            if (y == 0.0)
            {
                if (double.IsNaN(x))                // sinh(NaN + I0) = NaN + I (+-0, sign(y))
                    return new Complex(NAN, y);
                return new Complex(x, Math.CopySign(0.0, y));   // sinh(+-Inf + I0) = +-Inf +- I0
            }
            // sinh(finite +- I(Inf|NaN)) = NaN + I NaN
            if (double.IsFinite(x))
                return new Complex(NAN, NAN);
            // sinh(+-Inf + I y)   (x is +-Inf here)
            if (!double.IsNaN(x))
            {
                if (!double.IsFinite(y))            // sinh(+-Inf +- I(Inf|NaN)) = +-Inf + I NaN
                    return new Complex(x, NAN);
                return new Complex(x * Math.Cos(y), double.PositiveInfinity * Math.Sin(y));
            }
            // sinh(NaN + I y) = NaN + I NaN
            return new Complex(NAN, NAN);
        }

        /// <summary>
        /// Complex hyperbolic tangent matching NumPy (full <c>npy_ctanh</c> port, FreeBSD msun). The
        /// finite case uses Kahan's algorithm — <c>t=tan(y); beta=1+t^2; s=sinh(x); rho=sqrt(1+s^2)</c>;
        /// <c>tanh = (beta*rho*s + i t) / (1 + beta*s^2)</c> — which is materially more accurate than
        /// <see cref="Complex.Tanh"/> (e.g. <c>tan(1.5)</c> drifts ~33 ULP through the BCL). The
        /// <c>|x| &gt;= 22</c> branch avoids spurious overflow, and non-finite inputs follow C99.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        public static Complex Tanh(Complex z)
        {
            double x = z.Real, y = z.Imaginary;
            if (double.IsFinite(x) && double.IsFinite(y))
            {
                if (Math.Abs(x) >= TANH_HUGE)
                {
                    // tanh(+-huge + I y) ~= +-1 +- I 2sin(2y)/exp(2|x|); modified to avoid overflow.
                    double expmx = Math.Exp(-Math.Abs(x));
                    return new Complex(Math.CopySign(1.0, x),
                                       4.0 * Math.Sin(y) * Math.Cos(y) * expmx * expmx);
                }
                double t = Math.Tan(y);
                double beta = 1.0 + t * t;          // = 1 / cos^2(y)
                double s = Math.Sinh(x);
                double rho = Math.Sqrt(1.0 + s * s); // = cosh(x)
                return TanhFinite(t, beta, s, rho);
            }
            return TanhSpecial(x, y);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Complex TanhFinite(double t, double beta, double s, double rho)
        {
            double denom = 1.0 + beta * s * s;
            return new Complex((beta * rho * s) / denom, t / denom);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static float TanhDenominator(float sinh, float tangent) => 1f + (1f + tangent * tangent) * sinh * sinh;

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static double TanhDenominator(double sinh, double tangent) => 1 + (1 + tangent * tangent) * sinh * sinh;

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static Complex TanhSpecial(double x, double y)
        {
            if (!double.IsFinite(x))
            {
                if (double.IsNaN(x))                // tanh(NaN + I y)
                {
                    if (double.IsNaN(y))            // both NaN: MSVC ctanh sign follows y (verified vs 2.4.2)
                        return new Complex(y, y);
                    return new Complex(x, y == 0.0 ? y : x * y);  // I0 keeps +-0; finite y: sign follows x
                }
                // x = +-Inf : tanh(+-Inf + I y) = +-1 +- I0. The imaginary zero-sign is unspecified;
                // NumPy's libm takes sign(y) (not the msun source's sign(sin(2y))).
                return new Complex(Math.CopySign(1.0, x), Math.CopySign(0.0, y));
            }
            // x finite, so y is non-finite: tanh(finite +- I(Inf|NaN)) = NaN + I NaN. MSVC ctanh
            // PROPAGATES a NaN y's sign (ctan/tan depend on this — ctanh(x, -NaN) is -NaN, verified vs
            // 2.4.2) but yields +NaN for an Inf y (inf-inf would be x86-negative, which MSVC does not do).
            double n = double.IsNaN(y) ? y - y : NAN;
            return new Complex(n, n);
        }

        #endregion

        #region inverse trig (asin / acos / atan)

        /// <summary>
        /// Complex arcsine matching NumPy. Finite inputs defer to <see cref="Complex.Asin"/> with
        /// signed-zero/branch-cut fixups; non-finite inputs use the identity
        /// <c>asin(z) = i*conj(casinh(i*conj z))</c> where <c>i*conj(z) = (y, x)</c>.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        public static Complex Asin(Complex z)
        {
            double x = z.Real, y = z.Imaginary;
            if (!double.IsFinite(x) || !double.IsFinite(y))
            {
                Complex cs = CasinhNonFinite(y, x);
                return new Complex(cs.Imaginary, cs.Real);
            }
            // NumPy _do_hard_work(|y|, |x|) at a branch point. The
            // correction to pi/2 rounds away but sqrt(|y|) survives even
            // when halving the subnormal y would round it to zero.
            if (Math.Abs(x) == 1.0 && Math.Abs(y) < DBL_EPSILON * DBL_EPSILON / 128)
                return new Complex(Math.CopySign(Math.PI / 2, x), Math.CopySign(Math.Sqrt(Math.Abs(y)), y));
            Complex r = Complex.Asin(z);
            double re = r.Real, im = r.Imaginary;
            // asin is odd + conjugate-symmetric: Re follows sign(x), Im follows sign(y).
            // The BCL drops the sign of a zero component; restore it.
            if (IsNegZero(x)) re = -re;
            if (IsNegZero(y)) im = -im;
            return new Complex(re, im);
        }

        /// <summary>
        /// Complex arccosine matching NumPy. Finite inputs defer to <see cref="Complex.Acos"/> with a
        /// branch-cut fixup; non-finite inputs follow C99 (ported from <c>npy_cacos</c>).
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        public static Complex Acos(Complex z)
        {
            double x = z.Real, y = z.Imaginary;
            if (!double.IsFinite(x) || !double.IsFinite(y))
                return CacosNonFinite(x, y);
            if (Math.Abs(x) == 1.0 && Math.Abs(y) < DBL_EPSILON * DBL_EPSILON / 128)
            {
                // In the same branch as Asin, A rounds to one and
                // sqrt(A*A - x*x) reduces to sqrt(|y|) for the atan2.
                double t = Math.Sqrt(Math.Abs(y));
                return new Complex(Math.Atan2(t, x), -Math.CopySign(t, y));
            }
            Complex r = Complex.Acos(z);
            double re = r.Real, im = r.Imaginary;
            // cacos negates the imaginary part when signbit(y)==0 (NumPy npy_cacos). The BCL emits
            // the y<0 branch unconditionally, so flip the imaginary part on the y=+0 cut.
            if (IsPosZero(y)) im = -im;
            return new Complex(re, im);
        }

        /// <summary>
        /// Complex arctangent matching NumPy. NumPy defines <c>npy_catan(z) = i*conj(catanh(i*conj z))</c>
        /// verbatim (<c>i*conj(z) = (y, x)</c>, then <c>(w.Im, w.Re)</c>), so routing through the full
        /// <see cref="Catanh"/> port reproduces NumPy bit-for-bit — including the tiny-imaginary and
        /// subnormal cases where <see cref="Complex.Atan"/> cancels (its internal log) or underflows to 0.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        public static Complex Atan(Complex z)
        {
            if (z.Imaginary == 0)
                return new Complex(Math.Atan(z.Real), z.Imaginary);
            Complex w = Catanh(new Complex(z.Imaginary, z.Real));
            return new Complex(w.Imaginary, w.Real);
        }

        // ---- inverse hyperbolic (asinh / acosh / atanh) ----
        //
        // NumPy (npy_math_complex.c.src) defines the msun casinh/catanh as the BASE functions and
        // derives casin/catan from them through the involution I*conj(·), and derives cacosh from
        // cacos. NumSharp already holds byte-exact Asin/Acos/Atan(=Catanh) ports, so the three
        // inverse-hyperbolic functions are recovered by running the SAME exact relations. The
        // transform w -> (w.Imaginary, w.Real) IS I*conj(w) — a pure component swap, zero arithmetic,
        // zero rounding — so no precision is lost and the result is byte-identical to NumPy's own
        // casinh/cacosh/catanh (the three identities were verified to hold with 0 bit-diffs across
        // 20,036 complex inputs inside NumPy 2.4.2 itself, incl. every NaN/Inf corner).

        /// <summary>
        /// Complex inverse hyperbolic sine matching NumPy (<c>npy_casinh</c>). msun relation
        /// <c>casin(z) = I*conj(casinh(I*conj z))</c> inverts to <c>casinh(z) = I*conj(casin(I*conj z))</c>,
        /// run on NumSharp's byte-exact <see cref="Asin"/> — <c>I*conj(z) = (z.Im, z.Re)</c>, a pure swap.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        public static Complex Asinh(Complex z)
        {
            Complex w = Asin(new Complex(z.Imaginary, z.Real));
            return new Complex(w.Imaginary, w.Real);
        }

        /// <summary>
        /// Complex inverse hyperbolic tangent matching NumPy (<c>npy_catanh</c>). The full msun port
        /// already lives in <see cref="Catanh"/> (it drives <see cref="Atan"/>); this exposes it.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        public static Complex Atanh(Complex z) => Catanh(z);

        /// <summary>
        /// Complex inverse hyperbolic cosine matching NumPy (<c>npy_cacosh</c>): a verbatim port of
        /// the msun formula <c>cacosh(z) = ±I*cacos(z)</c> (sign chosen so <c>Re >= 0</c>) plus its
        /// NaN/Inf special-value block, run on NumSharp's byte-exact <see cref="Acos"/>.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        public static Complex Acosh(Complex z)
        {
            Complex w = Acos(z);
            double rx = w.Real, ry = w.Imaginary;
            // Hot path: for every FINITE z, cacos returns a finite result (neither part NaN), so the
            // NaN corners are never entered. One predictable branch guards them — a bitwise `|` (a
            // single test, versus the original's three branches that re-evaluated IsNaN(rx) twice) —
            // then the general result cacosh(z) = ±I*cacos(z), sign chosen so Re >= 0.
            if (double.IsNaN(rx) | double.IsNaN(ry))
                return AcoshSpecial(rx, ry);
            return new Complex(Math.Abs(ry), Math.CopySign(rx, z.Imaginary));
        }

        /// <summary>
        /// <c>npy_cacosh</c> NaN/Inf corners, split out of <see cref="Acosh"/> (the
        /// <see cref="Exp"/>/<see cref="ExpSpecial"/> pattern) so the finite hot path stays
        /// branch-light and inlinable. Entered only when <see cref="Acos"/> yielded a NaN part.
        /// </summary>
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static Complex AcoshSpecial(double rx, double ry)
        {
            if (double.IsNaN(rx))
                // cacosh(NaN + I*NaN) = NaN + I*NaN
                // cacosh(NaN + I*+-Inf) = +Inf + I*NaN ; cacosh(+-Inf + I*NaN) = +Inf + I*NaN
                return double.IsNaN(ry) ? new Complex(ry, rx) : new Complex(Math.Abs(ry), rx);
            // cacosh(0 + I*NaN) = NaN + I*NaN   (rx finite, ry is NaN)
            return new Complex(ry, ry);
        }

        // ---- non-finite kernels (C99 Annex G, ported from npy_math_complex.c.src) ----

        /// <summary>
        /// <c>npy_casinh</c> restricted to non-finite arguments (NaN/Inf in either part): the NaN
        /// special-value block plus the large-value <c>clog</c> path. Used by <see cref="Asin"/>.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static Complex CasinhNonFinite(double a, double b)
        {
            if (double.IsNaN(a) || double.IsNaN(b))
            {
                if (double.IsInfinity(a)) return new Complex(a, b + b);     // casinh(+-Inf + I NaN) = +-Inf + I NaN
                if (double.IsInfinity(b)) return new Complex(b, a + a);     // casinh(NaN +- I Inf) = +-Inf + I NaN
                if (b == 0.0) return new Complex(a + a, b);                 // casinh(NaN + I0)      = NaN + I0
                return new Complex(NAN, NAN);
            }
            // a or b is +-Inf (no NaN): large-value path.
            double wx, wy;
            if (!double.IsNegative(a)) ClogLarge(a, b, out wx, out wy);
            else ClogLarge(-a, -b, out wx, out wy);
            wx += LOGE2;
            return new Complex(Math.CopySign(wx, a), Math.CopySign(wy, b));
        }

        /// <summary>
        /// <c>npy_cacos</c> restricted to non-finite arguments. Used by <see cref="Acos"/>.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static Complex CacosNonFinite(double x, double y)
        {
            if (double.IsNaN(x) || double.IsNaN(y))
            {
                if (double.IsInfinity(x)) return new Complex(y + y, double.NegativeInfinity); // cacos(+-Inf + I NaN) = NaN - I Inf
                if (double.IsInfinity(y)) return new Complex(x + x, -y);                       // cacos(NaN +- I Inf) = NaN -+ I Inf
                if (x == 0.0) return new Complex(PI_2, y + y);                                 // cacos(0 + I NaN)    = pi/2 + I NaN
                return new Complex(NAN, NAN);
            }
            // x or y is +-Inf (no NaN): large-value path.
            double wx, wy;
            ClogLarge(x, y, out wx, out wy);
            double rx = Math.Abs(wy);
            double ry = wx + LOGE2;
            if (!double.IsNegative(y)) ry = -ry;
            return new Complex(rx, ry);
        }

        /// <summary>
        /// Complex inverse hyperbolic tangent matching NumPy (full <c>npy_catanh</c> port, FreeBSD
        /// msun). Drives <see cref="Atan"/>. The accurate paths — <c>atanh(x)</c> on the real axis,
        /// <c>atan(y)</c> on the imaginary axis, and the <c>log1p(4|x| / sumsq(|x|-1, |y|)) / 4</c>
        /// interior — are why this matches NumPy where <see cref="Complex.Atan"/> loses the tiny
        /// imaginary part to cancellation/underflow. Non-finite inputs follow C99 Annex G.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static Complex Catanh(Complex z)
        {
            double x = z.Real, y = z.Imaginary;
            double ax = Math.Abs(x), ay = Math.Abs(y);

            if (y == 0.0 && ax <= 1.0)                          // catanh(x + I0), |x|<=1: real atanh
                return new Complex(Math.Atanh(x), y);
            if (x == 0.0)                                       // catanh(+-0 + I y): filters z=0, keeps accuracy
                return new Complex(x, Math.Atan(y));
            if (double.IsNaN(x) || double.IsNaN(y))
            {
                if (double.IsInfinity(x)) return new Complex(Math.CopySign(0.0, x), y + y);                 // catanh(+-Inf + I NaN) = +-0 + I NaN
                if (double.IsInfinity(y)) return new Complex(Math.CopySign(0.0, x), Math.CopySign(PI_2 + PIO2_LO, y)); // catanh(NaN +- I Inf) = +-0 + I +-pi/2
                return new Complex(NAN, NAN);
            }
            if (ax > RECIP_EPSILON || ay > RECIP_EPSILON)       // huge: Re(1/z) overflow-safe, Im = +-pi/2
                return new Complex(RealPartReciprocal(x, y), Math.CopySign(PI_2 + PIO2_LO, y));
            if (ax < SQRT_3_EPSILON * 0.5 && ay < SQRT_3_EPSILON * 0.5)  // tiny (z!=0): catanh(z) ~= z
                return z;

            double rx;
            if (ax == 1.0 && ay < DBL_EPSILON)
                rx = (LOGE2 - Math.Log(ay)) * 0.5;
            else
                rx = MathLog1p(4.0 * ax / SumSquares(ax - 1.0, ay)) * 0.25;

            double ry;
            if (ax == 1.0)
                ry = Math.Atan2(2.0, -ay) * 0.5;
            else if (ay < DBL_EPSILON)
                ry = Math.Atan2(2.0 * ay, (1.0 - ax) * (1.0 + ax)) * 0.5;
            else
                ry = Math.Atan2(2.0 * ay, (1.0 - ax) * (1.0 + ax) - ay * ay) * 0.5;

            return new Complex(Math.CopySign(rx, x), Math.CopySign(ry, y));
        }

        /// <summary>NumPy <c>_sum_squares</c>: <c>x^2 + y^2</c> with an underflow guard that drops
        /// <c>y^2</c> when <c>y</c> is below <c>sqrt(DBL_MIN)</c> (it would flush to 0 anyway).</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        private static double SumSquares(double x, double y)
        {
            if (y < SUMSQ_SQRT_MIN) return x * x;
            return x * x + y * y;
        }

        /// <summary>NumPy <c>_real_part_reciprocal</c> (C99 n1124 G.5.1 ex.2): <c>Re(1/z) = x/(x^2+y^2)</c>
        /// computed by exponent classification so neither <c>x^2</c> nor <c>y^2</c> overflows or
        /// underflows out of range. Uses the raw biased-exponent field (in <c>[0, 2047]</c>) exactly
        /// like NumPy's <c>GET_HIGH_WORD</c> — <see cref="Math.ILogB"/> can't be used here because it
        /// maps 0/Inf to <c>int.MinValue</c>/<c>int.MaxValue</c>, overflowing the exponent subtraction.</summary>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static double RealPartReciprocal(double x, double y)
        {
            const int CUTOFF = DBL_MANT_DIG / 2 + 1;            // 27: half + 1 guard digit
            const int BIAS = DBL_MAX_EXP - 1;                   // 1023
            if (double.IsInfinity(x)) return 1.0 / x;           // +-Inf -> +-0
            int ix = (int)((BitConverter.DoubleToInt64Bits(x) >> 52) & 0x7FF);  // biased exponent of x
            int iy = (int)((BitConverter.DoubleToInt64Bits(y) >> 52) & 0x7FF);  // biased exponent of y
            if (ix - iy >= CUTOFF) return 1.0 / x;              // |x| >> |y|
            if (iy - ix >= CUTOFF) return x / y / y;            // |y| >> |x|
            if (ix <= BIAS + DBL_MAX_EXP / 2 - CUTOFF) return x / (x * x + y * y);  // no overflow risk
            double scale = BitConverter.Int64BitsToDouble((long)(0x7FF - ix) << 52);  // 2^(1-ilogb(x))
            x *= scale;
            y *= scale;
            return x / (x * x + y * y) * scale;
        }

        #endregion

        #region exp / sqrt / log10 / reciprocal / sin / cos / tan / log1p

        // NPY_LOG10E (npy_math.h) = 1/ln(10).
        private const double LOG10E = 0.4342944819032518;

        /// <summary>
        /// Complex exponential matching NumPy. A FULLY finite input defers to <see cref="Complex.Exp"/>
        /// (ULP-identical to NumPy); any non-finite component follows <see cref="ExpSpecial"/>, which
        /// reproduces MSVC UCRT <c>cexp</c> (NumPy 2.4.2 win-amd64) bit-for-bit — including the positive
        /// NaN sign that <see cref="Complex.Exp"/> emits negative for a finite real + non-finite imag.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        public static Complex Exp(Complex z)
        {
            if (double.IsFinite(z.Real) && double.IsFinite(z.Imaginary))
            {
                // glibc cexp(x +/- 0i) preserves that zero even when exp(x) overflows.
                if (UseGlibc && z.Imaginary == 0.0) return new Complex(Math.Exp(z.Real), z.Imaginary);
                return Complex.Exp(z);
            }
            return ExpSpecial(z.Real, z.Imaginary);
        }

        internal static Complex64 Conjugate64(Complex64 value) => new(value.Real, -value.Imaginary);

        internal static Complex64 Negate64(Complex64 value) => new(-value.Real, -value.Imaginary);

        internal static float Angle64(Complex64 value) => MathF.Atan2(value.Imaginary, value.Real);

        internal static Complex64 Power64(Complex64 a, Complex64 b)
        {
            if (b.Real == 0f && b.Imaginary == 0f)
                return new Complex64(1f, 0f);
            if (a.Real == 0f && a.Imaginary == 0f)
            {
                float positiveNaN = BitConverter.Int32BitsToSingle(0x7fc00000);
                return b.Real > 0f ? default : new Complex64(positiveNaN, positiveNaN);
            }
            // npy_cpowf uses the textbook product for its small integer powers, including the
            // explicit square and cube, before deferring to the platform's general complex power.
            if (b.Imaginary == 0f && b.Real is > -100f and < 100f && (int)b.Real == b.Real)
            {
                int power = (int)b.Real;
                if (power == 1) return a;
                if (power == 2) return PowerProduct64(a, a);
                if (power == 3) return PowerProduct64(a, PowerProduct64(a, a));
                Complex64 one = new(1f, 0f);
                Complex64 product = one;
                int n = Math.Abs(power);
                while (n != 0)
                {
                    if ((n & 1) != 0)
                        product = PowerProduct64(product, a);
                    n >>= 1;
                    if (n != 0)
                        a = PowerProduct64(a, a);
                }
                return power < 0 ? Divide64(one, product) : product;
            }

            if (NDLog1pExpm1Math.UseWindowsUcrt && a.Imaginary == 0f && b.Imaginary == 0f && a.Real > 0f)
                return new Complex64(MathF.Pow(a.Real, b.Real), 0f);
            return Exp64(PowerProduct64(PowerLog64(a), b));
        }

        private static Complex64 PowerLog64(Complex64 value)
        {
            if (!OperatingSystem.IsWindows())
                return (Complex64)Log((Complex)value);

            // UCRT clogf splits the magnitude before log1pf to keep intermediate products
            // representable for large or subnormal inputs, with binary32 rounding throughout.
            float a = MathF.Abs(value.Real), b = MathF.Abs(value.Imaginary);
            float angle = Angle64(value);
            if (float.IsInfinity(a) || float.IsInfinity(b))
                return new Complex64(float.PositiveInfinity, angle);
            float large = MathF.Max(a, b);
            float ratio = MathF.Min(a, b) / large;
            return new Complex64(MathF.Log(large) + 0.5f * NDLog1pExpm1Math.Log1pF(ratio * ratio), angle);
        }

        internal static Complex64 Square64(Complex64 value) => Multiply64(value, value, crossProductFirst: false);

        private static Complex64 PowerProduct64(Complex64 a, Complex64 b)
            => new(a.Real * b.Real - a.Imaginary * b.Imaginary,
                a.Real * b.Imaginary + a.Imaginary * b.Real);

        internal static Complex64 Exp64(Complex64 value)
        {
            float real = value.Real;
            float imaginary = value.Imaginary;
            if (!float.IsFinite(real) || !float.IsFinite(imaginary))
                return (Complex64)ExpSpecial(real, imaginary);

            float cosine = MathF.Cos(imaginary);
            float sine = MathF.Sin(imaginary);
            // Scale the complex exponential in the range where the real exponential would overflow
            // before multiplication by a small sine or cosine (NumPy's _npy_scaled_cexpf).
            // The Windows wheel uses UCRT cexpf and retains the direct product on overflow.
            if (!OperatingSystem.IsWindows() && real is >= 88.722839f and <= 192.69492f)
            {
                const int exponent = 235;
                float scaled = MathF.Exp(real - exponent * 0.6931471805599453f);
                return new Complex64(ScaleExpComponent(scaled, cosine, exponent), ScaleExpComponent(scaled, sine, exponent));
            }

            float magnitude = MathF.Exp(real);
            if (UseGlibc && imaginary == 0f)
                return new Complex64(magnitude, imaginary);
            return new Complex64(magnitude * cosine, magnitude * sine);
        }

        private static float ScaleExpComponent(float scaled, float component, int exponent)
        {
            if (component == 0f)
                return component;
            int shift = MathF.ILogB(component);
            return MathF.ScaleB(scaled * MathF.ScaleB(component, -shift), exponent + shift);
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static Complex ExpSpecial(double x, double y)
        {
            // Reached only when x or y is non-finite. NumPy 2.4.2 (win-amd64) runs MSVC's UCRT cexp,
            // which PROPAGATES an input NaN's sign into the NaN outputs (exp(-NaN, y) is all -NaN); an
            // Inf input carries no NaN, so its "produce a NaN" slot is the positive NPY_NAN. Genuine
            // 0*inf/inf-inf is not reached here. Verified bit-for-bit against 2.4.2 for +NaN AND -NaN.
            if (double.IsNaN(x))                                   // exp(NaN + I y): sign follows x
                return y == 0.0 ? new Complex(x, y) : new Complex(x, x);
            if (double.IsFinite(x))                                // finite x, non-finite y: sign follows y
            {
                double n = double.IsNaN(y) ? y : NAN;             // NaN y propagates; Inf y -> +NaN
                return new Complex(n, n);
            }
            if (x > 0.0)                                           // +Inf
            {
                if (y == 0.0) return new Complex(x, y);            // exp(+Inf + I0) = +Inf + I0
                if (double.IsFinite(y)) return new Complex(x * Math.Cos(y), x * Math.Sin(y));
                return new Complex(x, double.IsNaN(y) ? y : NAN);  // +Inf + I(Inf|NaN): NaN y propagates
            }
            // -Inf
            if (double.IsFinite(y))
            {
                double e = Math.Exp(x);                            // 0
                return new Complex(e * Math.Cos(y), e * Math.Sin(y));
            }
            // exp(-Inf + I(Inf|NaN)) = +0 + I copysign(0, y): MSVC cexp keeps sign(y) on the imaginary 0
            // for an Inf y, but a NaN y (either sign) yields +0 (the NaN is treated sign-agnostically).
            return new Complex(0.0, Math.CopySign(0.0, double.IsNaN(y) ? 1.0 : y));
        }

        /// <summary>
        /// Complex square root matching NumPy (<c>npy_csqrt</c>, FreeBSD msun). Ported in full
        /// (exact arithmetic, not transcendental) so the branch-cut signs and signed zeros that
        /// <see cref="Complex.Sqrt"/> drops are reproduced bit-for-bit.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        public static Complex Sqrt(Complex z)
        {
            double a = z.Real, b = z.Imaginary;
            // Hot path: finite real part and a non-infinite imaginary part (every ordinary sqrt; a
            // NaN b flows into CsqrtCore and yields (NaN,NaN) just as the original did). The three
            // non-finite corners — infinite b, NaN a, infinite a — live in the cold split below, so
            // the fast path is one combined guard instead of four sequential special branches.
            if (double.IsFinite(a) & !double.IsInfinity(b))
            {
                if (UseGlibc && double.IsNaN(b)) return new Complex(NAN, NAN);
                if (a == 0.0 && b == 0.0)                           // sqrt(+-0 +- I0) = +0 +- I0 (keeps b's sign)
                    return new Complex(0.0, b);
                return CsqrtCore(a, b);
            }
            return SqrtSpecial(a, b);
        }

        /// <summary><c>npy_csqrt</c> non-finite corners (FreeBSD msun order preserved), reached only
        /// when the real part is non-finite or the imaginary part is infinite.</summary>
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static Complex SqrtSpecial(double a, double b)
        {
            if (double.IsInfinity(b))                               // sqrt(x +- I Inf) = +Inf +- I Inf
                return new Complex(double.PositiveInfinity, b);
            if (double.IsNaN(a))
            {
                // glibc returns two positive quiet NaNs for a NaN real
                // component and a finite or NaN imaginary component.
                if (UseGlibc) return new Complex(NAN, NAN);
                double t = (b - b) / (b - b);                       // raise invalid if b is not NaN
                return new Complex(a, t);
            }
            // a is +-Inf (b finite or NaN, not infinite)
            if (double.IsNegative(a))                               // -Inf: 0 + Inf i (or NaN +- Inf i)
                return new Complex(Math.Abs(b - b), Math.CopySign(a, b));
            return new Complex(a, Math.CopySign(b - b, b));         // +Inf: +Inf + 0 i
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static Complex CsqrtCore(double a, double b)
        {
            // THRESH = 0x1.a827999fcef32p+1022 (FreeBSD csqrt.c): scale down to avoid overflow.
            const double THRESH = 7.446288774449766e+307;
            int scale = 0;
            if (Math.Abs(a) >= THRESH || Math.Abs(b) >= THRESH)
            {
                a *= 0.25;
                b *= 0.25;
                scale = 1;
            }
            double radius = UseGlibc ? GlibcHypot(a, b) : Hypot(a, b);
            double t;
            Complex result;
            if (a >= 0.0)                                           // Algorithm 312, CACM vol 10, Oct 1967.
            {
                t = Math.Sqrt((a + radius) * 0.5);
                result = new Complex(t, b / (2.0 * t));
            }
            else
            {
                t = Math.Sqrt((-a + radius) * 0.5);
                result = new Complex(Math.Abs(b) / (2.0 * t), Math.CopySign(t, b));
            }
            // glibc csqrt undoes the factor of four on both components.
            // NumPy's bundled csqrt on Windows rescales only the real part.
            if (scale == 0) return result;
            return new Complex(result.Real * 2.0, UseGlibc ? result.Imaginary * 2.0 : result.Imaginary);
        }

        /// <summary>Overflow-safe <c>hypot</c> matching NumPy's <c>npy_hypot</c>, which on win-amd64 is the
        /// UCRT's <c>hypot</c> (BCL lacks <c>Math.Hypot</c> on net8.0). Returns <c>+inf</c> when EITHER part is
        /// infinite — even if the other is NaN (C99: <c>hypot(±inf, NaN) = +inf</c>) — then the NaN when either
        /// part is NaN, before the finite core: <see cref="NDHypotMath.Hypot(double,double)"/>, UCRT's
        /// <c>sqrt(x*x + y*y)</c> with its power-of-two rescale (parity QA-25). The core used to be the block
        /// form <c>x·sqrt(1+(y/x)²)</c>, 1 ULP from UCRT on 23% of inputs — harmless in most callers, but
        /// <c>nc_log1p</c> takes <c>log(hypot(x + 1, y))</c>, and near <c>|z + 1| = 1</c> one ULP of magnitude is a
        /// 5e-4 relative error after the log. The non-finite guards mirror the C contract so
        /// <c>clog</c>/<c>csqrt</c>/<c>nc_log1p</c> agree with NumPy on infinite operands (e.g.
        /// <c>log1p(nan + inf i).real = +inf</c>).</summary>
        /// <param name="x">The first leg.</param>
        /// <param name="y">The second leg.</param>
        /// <returns>The hypotenuse, NumPy's bits.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        private static double Hypot(double x, double y)
        {
            // Hot path: both parts finite (every ordinary |z|). One combined branch replaces the
            // original two-Infinity + two-NaN guards — IsFinite is a single exponent-field compare.
            if (!double.IsFinite(x) | !double.IsFinite(y))
                return HypotNonFinite(x, y);
            // The finite core is np.hypot's own float64 kernel, so the complex functions and the ufunc share UCRT's
            // rounding (a zero pair returns +0 there, as the block form did).
            return NDHypotMath.Hypot(x, y);
        }

        /// <summary>Non-finite corners of <see cref="Hypot"/>, split out (kept off the hot path):
        /// C99 <c>hypot(±inf, *) = +inf</c> even when the other part is NaN; otherwise (a NaN is
        /// present, neither part infinite) the C library PROPAGATES that NaN's sign — so
        /// <c>hypot(2.5, -NaN)</c> is <c>-NaN</c> and <c>sqrt/log1p(2.5, -NaN).real</c> follow it. The
        /// callers that must NOT see the input sign (<c>clog</c> takes <c>hypot(|re|, |im|)</c>) have
        /// already <c>Math.Abs</c>'d their operands, so this returns <c>+NaN</c> there — matching NumPy
        /// 2.4.2 on both signs. Verified bit-for-bit.</summary>
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static double HypotNonFinite(double x, double y)
        {
            if (double.IsInfinity(x) || double.IsInfinity(y)) return double.PositiveInfinity;
            return double.IsNaN(x) ? x : y;
        }

        /// <summary>
        /// Complex natural logarithm matching NumPy (full <c>npy_clog</c> port, FreeBSD msun). The real
        /// part is <c>log|z|</c> computed by rescaling to dodge the four problem regimes the naive
        /// <c>log(hypot(re,im))</c> hits: <c>|z|</c> huge (rescale by ½), subnormal (rescale by
        /// 2^53), near 1 (<c>0.71 &lt;= |z| &lt;= 1.73</c> uses <c>½·log1p((m-1)(m+1)+n²)</c> so the
        /// real part doesn't cancel to 0), and 0 (handled by <c>-1/re</c>). The imaginary part is
        /// <c>atan2(im, re)</c>. <see cref="Complex.Log"/> reproduces only the common regime.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        public static Complex Log(Complex z)
        {
            double re = z.Real, im = z.Imaginary;
            double ax = Math.Abs(re), ay = Math.Abs(im);
            // An infinite component means |z| = +inf, so log|z| = +inf (C99 npy_hypot(inf,*) = inf,
            // which the overflow-safe Hypot below would turn into NaN). The argument still follows
            // atan2 (e.g. log(inf+inf i) = inf + I pi/4).
            if (double.IsInfinity(ax) || double.IsInfinity(ay))
                return new Complex(double.PositiveInfinity, Math.Atan2(im, re));
            double rr;
            if (ax > DBL_MAX_4 || ay > DBL_MAX_4)
            {
                rr = Math.Log(Hypot(ax * 0.5, ay * 0.5)) + LOGE2;
            }
            else if (ax < DBL_MIN && ay < DBL_MIN)
            {
                if (ax > 0.0 || ay > 0.0)                          // hypot would be subnormal: rescale up
                {
                    rr = Math.Log(Hypot(Math.ScaleB(ax, DBL_MANT_DIG), Math.ScaleB(ay, DBL_MANT_DIG)))
                         - DBL_MANT_DIG * LOGE2;
                }
                else                                               // log(+-0 +- 0i) = -inf + I carg(z)
                {
                    rr = Math.CopySign(-1.0 / re, -1.0);
                    return new Complex(rr, Math.Atan2(im, re));
                }
            }
            else
            {
                double h = Hypot(ax, ay);
                if (0.71 <= h && h <= 1.73)                        // near |z|=1: avoid cancellation
                {
                    double am = ax > ay ? ax : ay;
                    double an = ax > ay ? ay : ax;
                    // Linux clog compensates both products when the sum of
                    // squares can cancel with one. Let log1p see the low bits
                    // even when the rounded modulus is exactly one.
                    rr = UseGlibc && am < 1.0
                        ? NDLogAddExpMath.Log1p(UnitCircleDelta(am, an)) * 0.5
                        : MathLog1p((am - 1.0) * (am + 1.0) + an * an) * 0.5;
                }
                else
                {
                    rr = Math.Log(h);
                }
            }
            return new Complex(rr, Math.Atan2(im, re));
        }

        // npy_cpow's log, multiply, exp fallback. Use it only when
        // the scale is unambiguous and the BCL polar product failed.
        internal static Complex PowerOverflow(Complex a, Complex b, Complex fallback)
        {
            if (double.IsNaN(a.Real) || double.IsNaN(a.Imaginary) ||
                double.IsNaN(b.Real) || double.IsNaN(b.Imaginary))
                return fallback;
            if (NDLog1pExpm1Math.UseWindowsUcrt && a.Real > 0 && a.Imaginary == 0 && b.Imaginary == 0)
                return new Complex(Math.Pow(a.Real, b.Real), 0.0);
            Complex log = Log(a);
            double scale = log.Real * b.Real - log.Imaginary * b.Imaginary;
            if (double.IsNaN(scale)) return fallback;
            double angle = log.Real * b.Imaginary + log.Imaginary * b.Real;
            if (UseGlibc && scale < 0 && !double.IsFinite(angle))
                return new Complex(0.0, Math.CopySign(0.0, angle));
            return Exp(new Complex(scale, angle));
        }

        // a >= b >= 0 and 0.71 <= hypot(a, b) with a < 1.
        // FastTwoSum recovers the addend lost to rounding. Subtracting
        // one is exact by Sterbenz's lemma in this interval.
        private static double UnitCircleDelta(double a, double b)
        {
            double aa = a * a, bb = b * b;
            double sum = aa + bb;
            double residual = (aa - sum) + bb;
            double tail = Math.FusedMultiplyAdd(a, a, -aa) + Math.FusedMultiplyAdd(b, b, -bb);
            return (sum - 1.0) + (residual + tail);
        }

        /// <summary>Real <c>log1p</c> via the Goldberg identity <c>log1p(u) = u*log(1+u)/((1+u)-1)</c>,
        /// which cancels the rounding error of <c>log(1+u)</c> for small <c>u</c> (BCL has no
        /// <c>Math.Log1p</c> on net8.0).</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        private static double MathLog1p(double u)
        {
            double w = 1.0 + u;
            if (w == 1.0) return u;                                // u tiny: log1p(u) ~= u
            if (double.IsInfinity(w)) return Math.Log(w);
            return Math.Log(w) * (u / (w - 1.0));
        }

        /// <summary>
        /// Complex base-10 logarithm matching NumPy (<c>clog(z) * LOG10E</c>), built from
        /// <see cref="Log"/> scaled by <c>1/ln(10)</c>. <see cref="Complex.Log10"/> uses a different
        /// scaling that drifts well past 1 ULP from NumPy.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        public static Complex Log10(Complex z)
        {
            // For a positive real away from one, hypot(x, 0) is x and
            // atan2(±0, x) is ±0. Keep the near-unit correction in Log.
            if (z.Imaginary == 0 && z.Real > 1.73 && z.Real <= DBL_MAX_4)
                return new Complex(Math.Log(z.Real) * LOG10E, z.Imaginary);
            Complex l = Log(z);
            return new Complex(l.Real * LOG10E, l.Imaginary * LOG10E);
        }

        /// <summary>
        /// Complex square matching NumPy (<c>np.square(z) == z*z</c>). NumPy's SIMD complex multiply
        /// (<c>simd_cmul</c> in <c>loops_arithm_fp.dispatch.c.src</c>) is a fused multiply-add/subtract
        /// (<c>vfmaddsub</c>): <c>real = fused(re*re - im*im)</c>, <c>imag = fused(re*im + im*re)</c>. The
        /// fused subtract is what produces NumPy's <c>square(1e-10+1e-10i).real = -2.275e-37</c> (exact
        /// re² minus rounded im²) and <c>square(1e300+1e300i).real = -inf</c> (not NaN). It is spelled as
        /// a TRUE <see cref="Fma.MultiplySubtractScalar"/> rather than
        /// <c>FusedMultiplyAdd(re, re, -(im*im))</c> so that a NaN <c>im*im</c> keeps its (positive) sign
        /// instead of being flipped by the explicit unary minus — matching NumPy 2.4.2 bit-for-bit on
        /// NaN/inf-component inputs too. Off x86 (e.g. AArch64) there is no such intrinsic, so it uses
        /// the portable <see cref="Math.FusedMultiplyAdd(double,double,double)"/> — still a real fused
        /// op, so the finite AND overflow results stay bit-identical to the x86 path (validated over 2M
        /// random inputs plus the cancellation/overflow edges); only a NaN <c>im*im</c>'s sign differs
        /// there, which is host-dependent off x86 and tokenized by the oracle (nanExact is x86-gated).
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        public static Complex Square(Complex z)
        {
            double re = z.Real, im = z.Imaginary;
            if (Fma.IsSupported)
            {
                // Both lanes are the SAME fused op NumPy's `vfmaddsub` issues (real = re*re - im*im,
                // imag = re*im + im*re). The imag is spelled fma(im, re, re*im): re*im and im*re are the
                // SAME value, so the finite result is identical to NumPy, but on a mixed-sign-NaN input
                // .NET's fma propagates the ADDEND's NaN while NumPy's muladdsub propagates the PRODUCT's
                // (re*im) — putting re*im in the ADDEND slot makes the two agree bit-for-bit.
                var reV = Vector128.CreateScalarUnsafe(re);
                var imV = Vector128.CreateScalarUnsafe(im);
                double reOut = Fma.MultiplySubtractScalar(reV, reV, Vector128.CreateScalarUnsafe(im * im)).ToScalar();
                double imOut = Fma.MultiplyAddScalar(imV, reV, Vector128.CreateScalarUnsafe(re * im)).ToScalar();
                return new Complex(reOut, imOut);
            }
            // A portable FMA needs a negated addend for the real part. Negating
            // an imaginary NaN there would flip its sign. NumPy's complex square
            // propagates the first NaN, quieted, to both components.
            if (double.IsNaN(re) || double.IsNaN(im))
            {
                double nan = double.IsNaN(re) ? re : im;
                nan = BitConverter.UInt64BitsToDouble(BitConverter.DoubleToUInt64Bits(nan) | 0x0008000000000000UL);
                return new Complex(nan, nan);
            }
            // Off x86 (e.g. AArch64): the SAME fused re*re-im*im / im*re+re*im via portable
            // Math.FusedMultiplyAdd (hardware VFMA where present, correctly-rounded software FMA
            // otherwise), so complex square is arch-consistent with the vfmaddsub path above — NOT
            // the old re*re-im*im, whose separate rounding cancels 1e-20-1e-20 to 0 and overflows
            // inf-inf to NaN, diverging from NumPy by thousands of ULP on cancellation/overflow.
            return new Complex(
                Math.FusedMultiplyAdd(re, re, -(im * im)),
                Math.FusedMultiplyAdd(im, re, re * im));
        }

        /// <summary>
        /// Complex multiply matching NumPy's <c>np.multiply</c> / the <c>*</c> operator bit-for-bit —
        /// the generalisation of <see cref="Square"/> to two distinct operands. NumPy's complex multiply
        /// is the SIMD <c>simd_cmul</c> kernel (<c>loops_arithm_fp.dispatch.c.src</c>), a fused
        /// <c>vfmaddsub</c>: <c>real = fused(a_re*b_re - a_im*b_im)</c>, <c>imag = fused(a_re*b_im +
        /// a_im*b_re)</c> — and it is taken for EVERY normal layout (contiguous, strided, broadcast,
        /// in-place, transposed; the naive scalar tail only runs on genuine src/dst overlap or a
        /// non-loadable stride, which a fresh output never hits). The fused subtract/add is what keeps
        /// <c>(1e-10+1e-10i)·(…)</c> cancellation and <c>1e300</c> overflow bit-identical to NumPy where
        /// the BCL's naive <c>a_re*b_re - a_im*b_im</c> diverges by thousands of ULP (measured 14% of
        /// random operands, up to ~2840 ULP).
        /// </summary>
        /// <remarks>
        /// This must NOT be confused with the NAIVE <c>cmul</c> NumPy's <c>npy_cpow</c> uses for INTEGER
        /// complex powers (that one is un-fused, and <c>np.power(z,2) != np.multiply(z,z)</c> in NumPy
        /// itself) — see <c>ComplexPowNumPy</c>. Only the elementwise multiply / <c>*</c> takes this FMA
        /// form. The lane arrangement is NumPy's <c>vfmaddsub</c> EXACTLY, and the fused/addend split is
        /// load-bearing for the FINITE result — it must NOT be swapped the way <see cref="Square"/> can:
        /// there <c>a_re*b_im</c> and <c>a_im*b_re</c> are the SAME product, so putting either in the
        /// fused slot is finite-identical; for a GENERAL multiply they DIFFER, and the fused product is
        /// evaluated to full precision while the addend is a pre-rounded product, so swapping them shifts
        /// the last bit. NumPy fuses <c>a_re*b_re</c> (real) and <c>a_re*b_im</c> (imag), pre-rounding the
        /// <c>a_im*·</c> products as the addend — reproduced here verbatim. Consequence: on a NaN input
        /// the propagated NaN can differ from NumPy's (NumPy keeps the fused product's NaN, .NET's fma the
        /// addend's), but complex-multiply NaN is NON-contractual (a binary op — the oracle tokenizes it),
        /// so finite parity is chosen over NaN-sign parity here (unlike <see cref="Square"/>, which is
        /// under the unary NaN-sign contract and so takes the swap). The NaN choice is now an open bug,
        /// pinned with NumPy's bits in <c>test/NumSharp.Tests/OpenBugs.NaNOperandOrder.cs</c> (NumPy
        /// returns the first operand's real NaN in both parts when every part is NaN); a fix keeps this
        /// fused structure for the finite bits and selects NumPy's NaN where a part is NaN. Off x86 the portable
        /// <see cref="Math.FusedMultiplyAdd(double,double,double)"/> keeps the finite/overflow bits
        /// identical.
        /// </remarks>
        /// <param name="a">Left operand.</param>
        /// <param name="b">Right operand.</param>
        /// <returns><c>a * b</c>, fused exactly as NumPy's <c>simd_cmul</c> computes it.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        public static Complex Multiply(Complex a, Complex b)
        {
            double ar = a.Real, ai = a.Imaginary, br = b.Real, bi = b.Imaginary;
            if (Fma.IsSupported)
            {
                var arV = Vector128.CreateScalarUnsafe(ar);
                // real = fused(a_re*b_re) - (a_im*b_im);  imag = fused(a_re*b_im) + (a_im*b_re)
                // fused product a_re*b_{re,im} matches NumPy's muladdsub; the a_im*· term is the
                // pre-rounded addend (a NumPy `ab_iiir` product), so the last bit matches simd_cmul.
                double reOut = Fma.MultiplySubtractScalar(arV, Vector128.CreateScalarUnsafe(br), Vector128.CreateScalarUnsafe(ai * bi)).ToScalar();
                double imOut = Fma.MultiplyAddScalar(arV, Vector128.CreateScalarUnsafe(bi), Vector128.CreateScalarUnsafe(ai * br)).ToScalar();
                return new Complex(reOut, imOut);
            }
            return new Complex(
                Math.FusedMultiplyAdd(ar, br, -(ai * bi)),
                Math.FusedMultiplyAdd(ar, bi, ai * br));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Complex64 Add64(Complex64 a, Complex64 b, bool preferRightNaN)
        {
            Complex64 preferred = preferRightNaN ? b : a;
            return new Complex64(float.IsNaN(preferred.Real) ? QuietNaNF(preferred.Real) : a.Real + b.Real,
                float.IsNaN(preferred.Imaginary) ? QuietNaNF(preferred.Imaginary) : a.Imaginary + b.Imaginary);
        }

        // The scalar CFLOAT add uses the accumulator's NaN for the real component
        // and the new operand's NaN for the imaginary component on win-x64.
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Complex64 Add64Scalar(Complex64 a, Complex64 b)
            => new(float.IsNaN(a.Real) ? QuietNaNF(a.Real) : a.Real + b.Real,
                float.IsNaN(b.Imaginary) ? QuietNaNF(b.Imaginary) : a.Imaginary + b.Imaginary);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Complex64 Subtract64(Complex64 a, Complex64 b)
            => new Complex64(float.IsNaN(a.Real) ? QuietNaNF(a.Real) : a.Real - b.Real,
                float.IsNaN(a.Imaginary) ? QuietNaNF(a.Imaginary) : a.Imaginary - b.Imaginary);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Complex64 Extremum64(Complex64 a, Complex64 b, bool maximum, bool ignoreNaN)
        {
            bool aNaN = float.IsNaN(a.Real) || float.IsNaN(a.Imaginary);
            bool bNaN = float.IsNaN(b.Real) || float.IsNaN(b.Imaginary);
            if (aNaN || bNaN)
                return (ignoreNaN ? bNaN : aNaN) ? a : b;
            bool keep = maximum
                ? a.Real > b.Real || a.Real == b.Real && a.Imaginary >= b.Imaginary
                : a.Real < b.Real || a.Real == b.Real && a.Imaginary <= b.Imaginary;
            return keep ? a : b;
        }

        // The Windows x64 oracle records the MSVC contracted multiply even when replayed without intrinsics.
        internal static readonly bool WindowsX64ComplexContraction = OperatingSystem.IsWindows() &&
            RuntimeInformation.ProcessArchitecture == Architecture.X64;
        internal static readonly bool UseFusedComplex64Multiply = Fma.IsSupported || AdvSimd.Arm64.IsSupported || WindowsX64ComplexContraction;

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Complex64 Multiply64(Complex64 a, Complex64 b, bool crossProductFirst)
        {
            float ar = a.Real, ai = a.Imaginary, br = b.Real, bi = b.Imaginary;
            if (float.IsNaN(ar))
                return RepeatedNaNF(ar);
            if (float.IsNaN(ai) || float.IsNaN(br) || float.IsNaN(bi))
            {
                float realNaN = float.IsNaN(br) ? br : crossProductFirst && float.IsNaN(ai) ? ai : bi;
                float imagNaN = float.IsNaN(bi) ? bi : crossProductFirst && float.IsNaN(ai) ? ai : br;
                return new Complex64(QuietNaNF(float.IsNaN(realNaN) ? realNaN : ai),
                    QuietNaNF(float.IsNaN(imagNaN) ? imagNaN : ai));
            }
            if (Fma.IsSupported)
            {
                Vector128<float> real = Vector128.CreateScalarUnsafe(ar);
                float re = Fma.MultiplySubtractScalar(real, Vector128.CreateScalarUnsafe(br),
                    Vector128.CreateScalarUnsafe(ai * bi)).ToScalar();
                float im = Fma.MultiplyAddScalar(real, Vector128.CreateScalarUnsafe(bi),
                    Vector128.CreateScalarUnsafe(ai * br)).ToScalar();
                return new Complex64(re, im);
            }
            return new Complex64(SubtractComplexProduct(ar, br, ai * bi),
                MathF.FusedMultiplyAdd(ar, bi, ai * br));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Complex64 Multiply64Scalar(Complex64 a, Complex64 b)
        {
            float ar = a.Real, ai = a.Imaginary, br = b.Real, bi = b.Imaginary;
            // A NaN operand survives an invalid operation in the other product.
            // The scalar MSVC loop gives br highest priority in both components.
            if (float.IsNaN(br))
                return RepeatedNaNF(br);
            if (float.IsNaN(ar) || float.IsNaN(ai) || float.IsNaN(bi))
            {
                float realNaN = float.IsNaN(ar) ? ar : float.IsNaN(bi) ? bi : ai;
                float imaginaryNaN = float.IsNaN(ai) ? ai : float.IsNaN(bi) ? bi : ar;
                return new Complex64(QuietNaNF(realNaN), QuietNaNF(imaginaryNaN));
            }
            // The MSVC AVX2 scalar loop contracts a different imaginary product
            // from SIMD. Keep the contraction for infinities as well as finite inputs.
            if (OperatingSystem.IsWindows() && Fma.IsSupported)
            {
                float real = Fma.MultiplySubtractScalar(Vector128.CreateScalarUnsafe(ar), Vector128.CreateScalarUnsafe(br),
                    Vector128.CreateScalarUnsafe(ai * bi)).ToScalar();
                return new Complex64(real, MathF.FusedMultiplyAdd(ai, br, ar * bi));
            }
            if (WindowsX64ComplexContraction)
                return new Complex64(SubtractComplexProduct(ar, br, ai * bi),
                    MathF.FusedMultiplyAdd(ai, br, ar * bi));
            return new Complex64(ar * br - ai * bi, ar * bi + ai * br);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static float SubtractComplexProduct(float real, float factor, float cross)
            // FMSUB preserves the sign of an invalid cross product.
            => MathF.FusedMultiplyAdd(real, factor, float.IsNaN(cross) ? cross : -cross);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static float QuietNaNF(float value)
            => BitConverter.Int32BitsToSingle(BitConverter.SingleToInt32Bits(value) | 0x00400000);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Complex64 RepeatedNaNF(float value)
        {
            float quiet = QuietNaNF(value);
            return new Complex64(quiet, quiet);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Complex64 Divide64(Complex64 a, Complex64 b)
        {
            float ar = a.Real, ai = a.Imaginary, br = b.Real, bi = b.Imaginary;
            if (float.IsNaN(br) || float.IsNaN(bi))
                return RepeatedNaNF(float.IsNaN(br) ? br : bi);
            float brAbs = MathF.Abs(br), biAbs = MathF.Abs(bi);
            if (brAbs >= biAbs)
            {
                if (brAbs == 0f && biAbs == 0f)
                    return new Complex64(ar / brAbs, ai / biAbs);
                float ratio = bi / br;
                float scale = 1f / (br + bi * ratio);
                return new Complex64((ar + ai * ratio) * scale, (ai - ar * ratio) * scale);
            }
            else
            {
                float ratio = br / bi;
                float scale = 1f / (bi + br * ratio);
                return new Complex64((ar * ratio + ai) * scale, (ai * ratio - ar) * scale);
            }
        }

        /// <summary>
        /// The textbook product <c>(ar*br - ai*bi, ai*br + ar*bi)</c>, every operation rounded on its own: for the loops in which
        /// NumPy multiplies without its vector kernel, such as a matrix product without BLAS. The element-wise multiply is
        /// <see cref="Multiply"/>, whose last bits differ.
        /// </summary>
        /// <param name="a">Left operand.</param>
        /// <param name="b">Right operand.</param>
        /// <returns>The product: a part is NaN wherever its formula is.</returns>
        /// <remarks>
        /// Use this and not <see cref="Complex"/>'s <c>*</c>, which is this formula only up to .NET 10. Since .NET 11 the operator
        /// computes again when both parts are NaN and answers with an infinity, as C99's Annex G has it: <c>1j * (inf + infj)</c> is
        /// <c>-inf + infj</c> there and <c>nan + nanj</c> in NumPy, so a loop that uses the operator depends on the runtime.
        /// </remarks>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Complex TextbookMultiply(Complex a, Complex b)
            => new Complex(a.Real * b.Real - a.Imaginary * b.Imaginary, a.Imaginary * b.Real + a.Real * b.Imaginary);

        /// <summary>
        /// Smith's quotient with the division last: <c>r = bi / br</c>, then <c>(ar + ai*r) / (br + bi*r)</c> and
        /// <c>(ai - ar*r) / (br + bi*r)</c>, or the mirrored form for a divisor whose imaginary part is the larger. For the managed LU,
        /// whose contract is NumPy's value and not its last bit; <c>np.divide</c>'s bits come from a form that multiplies by a
        /// reciprocal (<c>ComplexDivideNumPy</c> in the kernels).
        /// </summary>
        /// <param name="a">The dividend.</param>
        /// <param name="b">The divisor; a zero gives NaN parts.</param>
        /// <returns>The quotient.</returns>
        /// <remarks>
        /// Written out for the reason that <see cref="TextbookMultiply"/> is: <see cref="Complex"/>'s <c>/</c> is this formula only up to
        /// .NET 10, and since .NET 11 it turns NaN parts into infinities and zeros.
        /// </remarks>
        internal static Complex SmithDivide(Complex a, Complex b)
        {
            double ar = a.Real, ai = a.Imaginary, br = b.Real, bi = b.Imaginary;
            if (Math.Abs(bi) < Math.Abs(br))
            {
                double ratio = bi / br, divisor = br + bi * ratio;
                return new Complex((ar + ai * ratio) / divisor, (ai - ar * ratio) / divisor);
            }
            else
            {
                double ratio = br / bi, divisor = bi + br * ratio;
                return new Complex((ai + ar * ratio) / divisor, (-ar + ai * ratio) / divisor);
            }
        }

        /// <summary>
        /// Complex reciprocal matching NumPy — a verbatim port of the <c>CDOUBLE_reciprocal</c> ufunc
        /// loop (<c>numpy/_core/src/umath/loops.c.src</c>), the Smith-style branch on the larger
        /// component. This is overflow-safe (so <c>1/(huge)</c> doesn't prematurely flush to 0) and
        /// reproduces NumPy's signed zeros, which <see cref="Complex.op_Division"/> does not. Critically
        /// the imaginary term is written as NumPy writes it — a DIVISION <c>-1/d</c> / <c>-r/d</c>, NOT
        /// a negate of a reciprocal — so a NaN <c>d</c> keeps its (positive) sign instead of being
        /// flipped by an explicit unary minus. Bit-identical to NumPy 2.4.2 across finite, zero,
        /// infinite AND NaN-component inputs.
        /// </summary>
        /// <param name="z">The complex value.</param>
        /// <returns><c>1 / z</c> with NumPy's rounding, signed zeros and (on x86) NaN bits.</returns>
        /// <remarks>
        /// The add and multiply of <c>d</c> are commutative, so RyuJIT may emit them in either operand order, and
        /// with TWO NaN operands the order decides which NaN survives. Measured under the x64-v1 profile (SSE2's
        /// two-operand encodings, where the JIT swaps operands to save a register copy): (NaN, -NaN) gave
        /// (NaN, -NaN) against NumPy's (NaN, NaN). <see cref="AddKeepFirstNaN"/> / <see cref="MulKeepFirstNaN"/>
        /// pin NumPy's choice, the first operand's NaN, on every CPU and every JIT tier; on non-NaN operands they
        /// compute exactly <c>a + b</c> / <c>a * b</c>.
        /// </remarks>
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        public static Complex Reciprocal(Complex z)
        {
            double re = z.Real, im = z.Imaginary;
            if (Math.Abs(im) <= Math.Abs(re))
            {
                double r = im / re;
                double d = AddKeepFirstNaN(re, MulKeepFirstNaN(im, r));
                return new Complex(1.0 / d, (-r) / d);
            }
            else
            {
                double r = re / im;
                double d = AddKeepFirstNaN(MulKeepFirstNaN(re, r), im);
                return new Complex(r / d, (-1.0) / d);
            }
        }

        /// <summary>
        /// <c>a + b</c>, with x86's rule for two NaN operands pinned to the FIRST operand's NaN whatever order
        /// RyuJIT emits the commutative add in.
        /// </summary>
        /// <param name="a">The first operand; its NaN (quieted) wins when it is NaN.</param>
        /// <param name="b">The second operand.</param>
        /// <returns><c>a + b</c>; when <paramref name="a"/> is NaN, <paramref name="a"/> quieted (sign and payload kept).</returns>
        /// <remarks>
        /// x86 <c>addsd</c> returns its first SOURCE operand's NaN, but the JIT chooses which C# operand is that source
        /// (with legacy SSE encodings it swaps to avoid a register copy), so the IL order proves nothing. When only one
        /// operand is NaN, or neither is, every order gives the same bits, so the guard only replaces the two-NaN case.
        /// <c>a + a</c> quiets a signalling NaN exactly as the hardware does.
        /// </remarks>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static double AddKeepFirstNaN(double a, double b)
        {
            double r = a + b;
            if (double.IsNaN(a))
                r = a + a;
            return r;
        }

        /// <summary>
        /// <c>a * b</c>, with x86's rule for two NaN operands pinned to the FIRST operand's NaN whatever order RyuJIT
        /// emits the commutative multiply in.
        /// </summary>
        /// <param name="a">The first operand; its NaN (quieted) wins when it is NaN.</param>
        /// <param name="b">The second operand.</param>
        /// <returns><c>a * b</c>; when <paramref name="a"/> is NaN, <paramref name="a"/> quieted (sign and payload kept).</returns>
        /// <remarks>See <see cref="AddKeepFirstNaN"/>; <c>a + a</c> is the quieting operation for a NaN <paramref name="a"/>.</remarks>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static double MulKeepFirstNaN(double a, double b)
        {
            double r = a * b;
            if (double.IsNaN(a))
                r = a + a;
            return r;
        }

        /// <summary>
        /// Complex sine matching NumPy. NumPy defines <c>npy_csin(z) = -i*sinh(i*z)</c> verbatim
        /// (<c>i*z = (-y, x)</c>, then <c>(w.Im, -w.Re)</c>), so routing through the C99-correct
        /// <see cref="Sinh"/> reproduces NumPy bit-for-bit — including the large-imaginary case where
        /// <see cref="Complex.Sin"/> returns <c>NaN</c> from <c>cosh(huge)*0</c>.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        public static Complex Sin(Complex z)
        {
            Complex s = Sinh(new Complex(-z.Imaginary, z.Real));
            return new Complex(s.Imaginary, -s.Real);
        }

        /// <summary>
        /// Complex cosine matching NumPy. NumPy defines <c>npy_ccos(z) = cosh(i*z)</c> verbatim
        /// (<c>i*z = (-y, x)</c>), so routing through the C99-correct <see cref="Cosh"/> reproduces
        /// NumPy bit-for-bit, including the large-imaginary and signed-zero cases that
        /// <see cref="Complex.Cos"/> mishandles.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        public static Complex Cos(Complex z)
        {
            return Cosh(new Complex(-z.Imaginary, z.Real));
        }

        internal static readonly bool UseGlibc = System.Runtime.InteropServices.RuntimeInformation.RuntimeIdentifier == "linux-x64";

        // Keep sinh(y)^2 and sinh(y)*cosh(y) below binary64 overflow.
        internal const double TanImagLimit = 354.0;

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Complex TanFinite(double sin, double cos, double sinh, double cosh)
        {
            double denom = cos * cos + sinh * sinh;
            return new Complex(sin * cos / denom, sinh * cosh / denom);
        }

        /// <summary>Complex tangent. Follow glibc on Linux x64 and NumPy's
        /// <c>npy_ctan(z) = -i*tanh(i*z)</c> fallback on Windows.</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        public static Complex Tan(Complex z)
        {
            // Keep the Kahan loop small enough to inline on Windows.
            if (UseGlibc) return GlibcTan(z.Real, z.Imaginary);
            if (z.Imaginary == 0 && double.IsFinite(z.Real))
                return new Complex(Math.Tan(z.Real), z.Imaginary);
            Complex t = Tanh(new Complex(-z.Imaginary, z.Real));
            return new Complex(t.Imaginary, -t.Real);
        }

        // On glibc even the real-axis result rounds as sin(x)*cos(x)/cos²(x).
        [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
        private static Complex GlibcTan(double x, double y)
        {
            if (double.IsFinite(x) && Math.Abs(y) <= TanImagLimit)
            {
                var (s, c) = Math.SinCos(x);
                if (y == 0)
                    return new Complex(s * c / (c * c), y);
                return TanFinite(s, c, Math.Sinh(y), Math.Cosh(y));
            }
            if (!double.IsFinite(x) || !double.IsFinite(y))
            {
                // glibc preserves zero components. Off the axes it
                // returns two positive quiet NaNs, even for -NaN.
                if (double.IsInfinity(y))
                    return new Complex(Math.CopySign(0d, x), Math.CopySign(1d, y));
                if (x == 0) return new Complex(x, y);
                return new Complex(NAN, y == 0 ? y : NAN);
            }
            Complex t = Tanh(new Complex(-y, x));
            return new Complex(t.Imaginary, -t.Real);
        }

        /// <summary>
        /// Complex <c>log(1+z)</c> matching NumPy's <c>nc_log1p</c> (funcs.inc.src). Computed as
        /// <c>real = log(hypot(re+1, im))</c>, <c>imag = atan2(im, re+1)</c> — the *naive* magnitude
        /// log, NOT <see cref="Log"/>'s near-|z|=1 refinement (NumPy's <c>np.log1p(1e-10j).real == 0</c>,
        /// not the <c>5e-21</c> a refined <c>clog(1+z)</c> would give). Routing through the C99
        /// <see cref="Hypot"/> (instead of the BCL <see cref="Complex.Log"/>, whose <c>Complex.Abs</c>
        /// turns <c>hypot(±inf, NaN)</c> into NaN) reproduces NumPy's non-finite results — most
        /// importantly <c>log1p(nan ± inf i) = (+inf, nan)</c>. Building <c>re+1</c> separately also
        /// keeps a negative-zero imaginary part that the naive <c>1 + z</c> would flip on the cut.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        public static Complex Log1p(Complex z)
        {
            double re1 = z.Real + 1.0;
            // Rounding the radius before taking log is observable near one.
            double l = UseGlibc ? GlibcHypot(re1, z.Imaginary) : Hypot(re1, z.Imaginary);
            return new Complex(Math.Log(l), Math.Atan2(z.Imaginary, re1));
        }

        // glibc's non-FMA hypot uses the Borges correction. The two
        // factorizations evaluate h*h - a*a - b*b without first rounding
        // the sum of the squares. Keep the scaled and NaN paths in Hypot.
        private static double GlibcHypot(double x, double y)
        {
            double a = Math.Max(Math.Abs(x), Math.Abs(y));
            double b = Math.Min(Math.Abs(x), Math.Abs(y));
            if (!(b > 1e-150 && a < 1e150)) return Hypot(x, y);
            if (b <= DBL_EPSILON * a) return a;
            double h = Math.Sqrt(a * a + b * b);
            double error;
            if (h <= 2 * b)
            {
                double d = h - b;
                error = a * (2 * d - a) + d * (d - 2 * (a - b));
            }
            else
            {
                double d = h - a;
                error = 2 * (a - 2 * b) * d + ((4 * d - b) * b + d * d);
            }
            return h - error / (2 * h);
        }

        /// <summary>
        /// Complex base-2 exponential matching NumPy: <c>exp2(z) = exp(z*ln2)</c>. Routing through the
        /// C99-correct <see cref="Exp"/> reproduces NumPy's non-finite results (e.g. exp2(+Inf+Inf i) =
        /// +Inf + I NaN) that <see cref="Complex.Pow"/> turned into (NaN, NaN).
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        public static Complex Exp2(Complex z)
        {
            return Exp(new Complex(z.Real * LOGE2, z.Imaginary * LOGE2));
        }

        /// <summary>
        /// Complex <c>exp(z)-1</c> matching NumPy (<c>nc_expm1</c>):
        /// <c>real = expm1(x)*cos(y) - 2*sin^2(y/2)</c>, <c>imag = exp(x)*sin(y)</c>. This reproduces
        /// NumPy's structure (e.g. <c>expm1(+Inf+0i).imag = exp(+Inf)*sin(0) = NaN</c>) and signed
        /// zeros. Use the same real expm1 reduction as the real-valued ufunc.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        public static Complex Expm1(Complex z)
        {
            double x = z.Real, y = z.Imaginary;
            // NumPy 2.4.2 (win-amd64) runs this through MSVC's cos/sin/exp, which PROPAGATE an input
            // NaN's sign into both NaN outputs (real takes priority over imag) — so expm1(±NaN, ·) and
            // expm1(·, ±NaN) are (sNaN, sNaN) carrying the FIRST NaN's sign. .NET's Math.Cos/Sin/Exp
            // instead always emit the negative double.NaN (0xfff8…), flipping a +NaN input to a -NaN
            // result, so the arithmetic below would diverge on any NaN input. Guard it exactly like
            // ExpSpecial (raw input NaN propagated), verified bit-for-bit vs 2.4.2 over the full
            // ±NaN × {finite,±0,±inf,±NaN} grid. Inf-only inputs carry no NaN and keep the hardware
            // path below, whose x86 "produce a NaN" sign already matches NumPy.
            if (double.IsNaN(x) || double.IsNaN(y))
            {
                double n = double.IsNaN(x) ? x : y;     // first NaN (real priority); MSVC keeps its sign
                return new Complex(n, n);
            }
            // A single rounding error in expm1 can be amplified by
            // cancellation in the real component. Keep the direct small
            // reduction when exp(x) - 1 loses its leading bits.
            if (y == 0 && x <= 709)
                return new Complex(NDLog1pExpm1Math.Expm1(x), y);
            double exp = Math.Exp(x);
            double minus;
            if (OperatingSystem.IsLinux())
                minus = NDLog1pExpm1Math.Expm1Sun(x);
            else if (x <= NDLog1pExpm1Math.Expm1BandLow || x >= NDLog1pExpm1Math.Expm1BandHigh)
                minus = exp - 1.0;
            else if (NDLog1pExpm1Math.UseWindowsUcrt)
                minus = NDLog1pExpm1Math.WindowsBand(x);
            else
                minus = Math.Abs(x) < 0.125
                    ? NDLog1pExpm1Math.Expm1Sun(x)
                    : (exp - 1.0) * (x / Math.Log(exp));
            double s = Math.Sin(y * 0.5);
            double re = minus * Math.Cos(y) - 2.0 * s * s;
            return new Complex(re, exp * Math.Sin(y));
        }

        #endregion
    }
}
