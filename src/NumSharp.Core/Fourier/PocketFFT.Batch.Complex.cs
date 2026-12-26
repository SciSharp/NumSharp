using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

// =============================================================================
// The batched pocketfft engine, complex half: pocketfft's cfftp<T0> passes (pocketfft_hdronly.h lines 878-1598)
// instantiated on a register of independent lines (Vector<TS>) instead of one line, as pocketfft's general_nd does with
// cmplx<vtype_t<T>>. numpy reaches this path through pocketfft::c2c whenever one gufunc call covers at least VLEN lines
// (numpy/fft/_pocketfft_umath.cpp fft_loop), so an n-D transform of numpy on Linux runs VLEN lines at a time.
//
// Every pass is a line-for-line transcription of the scalar engine (PocketFFT.Complex.cs / .Single.cs): the same
// expressions, the same operand grouping, the same constants (TS.CreateTruncating of the same double literal, which is
// how the float engine spells them too). Vector<TS>'s add, subtract and multiply round every lane as the scalar
// instruction does, and every lane negation is FftLanes.Neg's sign flip, so a batch gives every line the scalar
// engine's bits (PocketFFT.Batch.Lanes.cs explains why no wrapper type sits around the vector).
//
// The fixed-radix passes address their rows through plain pointers instead of the scalar engine's CH/CC/WA helpers:
//   * no helper calls - the passes run hundreds of inlined vector operations, each helper call would count against the
//     JIT's per-method inline budget, and once it is spent the remaining helpers become real calls that spill every
//     live vector register;
//   * row pointers set once per k block (cM = cc + ido*(M + N*k), hM = ch + ido*(k + l1*M), wM = the twiddle row M
//     minus one) - spelled `i + ido * (m + N * k)` at every access, RyuJIT recomputed the index (lea, imul, add, shl,
//     add) at every load and store once the passes' register pressure stopped its loop-invariant hoisting, as many
//     integer instructions as the floating-point work.
// Neither changes a floating-point expression. (The generic pass keeps the spelled-out form; it serves only radices
// above 11.)
// =============================================================================

namespace NumSharp.Fourier
{
    /// <summary>
    ///     What the batched complex passes need from a scalar <see cref="Cfftp"/> / <see cref="CfftpF"/> plan: its
    ///     factors and twiddles, shared rather than recomputed so both engines run on the very same constants.
    /// </summary>
    /// <typeparam name="TS">The precision.</typeparam>
    internal interface ICfftpData<TS> where TS : unmanaged
    {
        /// <summary>The transform length.</summary>
        long Length { get; }

        /// <summary>How many radix passes the plan runs.</summary>
        int FactorCount { get; }

        /// <summary>The radix of pass <paramref name="k"/>.</summary>
        /// <param name="k">The pass index, 0-based.</param>
        /// <returns>The factor <c>ip</c>.</returns>
        long FactorAt(int k);

        /// <summary>Pass <paramref name="k"/>'s twiddles, <c>(ip - 1) * (ido - 1)</c> of them.</summary>
        /// <param name="k">The pass index.</param>
        /// <returns>The twiddles (empty when <c>ido == 1</c>).</returns>
        ReadOnlySpan<Tw<TS>> TwiddlesAt(int k);

        /// <summary>Pass <paramref name="k"/>'s <c>ip</c> extra twiddles of the generic pass (radix above 11).</summary>
        /// <param name="k">The pass index.</param>
        /// <returns>The extra twiddles, or empty for a hard-coded radix.</returns>
        ReadOnlySpan<Tw<TS>> ExtraTwiddlesAt(int k);
    }

    /// <summary>
    ///     pocketfft's complex and real passes and Bluestein's algorithm run on <see cref="Vector{T}.Count"/>
    ///     independent lines at once — the engine behind <see cref="PocketFFTDriver"/>'s batched path. Bit-identical to
    ///     the scalar engine for every line (see the file headers); the driver uses it only where
    ///     <see cref="FftLaneWidth"/> reports more than one lane.
    /// </summary>
    /// <typeparam name="TS">The precision (<see cref="double"/> or <see cref="float"/>); the JIT specializes every
    ///     pass for it, so no generic dispatch survives into the loops.</typeparam>
    internal static unsafe partial class FftBatch<TS> where TS : unmanaged, IBinaryFloatingPointIeee754<TS>
    {
        /// <summary>
        ///     A complex value per lane: pocketfft's <c>cmplx&lt;vtype_t&lt;T&gt;&gt;</c>. As memory it is the real
        ///     register then the imaginary register, so a buffer of <see cref="C"/> holds, for element <c>k</c>, lane
        ///     <c>j</c>'s real part at scalar index <c>2 * k * Count + j</c> and its imaginary part
        ///     <c>Count</c> later.
        /// </summary>
        [StructLayout(LayoutKind.Sequential)]
        internal struct C
        {
            /// <summary>The lanes' real parts.</summary>
            public Vector<TS> r;

            /// <summary>The lanes' imaginary parts.</summary>
            public Vector<TS> i;

            /// <summary>Builds a value from its parts.</summary>
            /// <param name="r_">Real parts.</param>
            /// <param name="i_">Imaginary parts.</param>
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public C(Vector<TS> r_, Vector<TS> i_) { r = r_; i = i_; }

            // The operators fill a local instead of calling the constructor: in a pass with hundreds of inlined
            // operations every extra inlinee counts against the JIT's per-method inline budget, and a spent budget turns
            // the remaining helpers into calls that spill every live vector register.

            /// <summary>pocketfft's cmplx <c>+</c>: <c>{r + o.r, i + o.i}</c>.</summary>
            /// <param name="a">Left.</param>
            /// <param name="b">Right.</param>
            /// <returns>The sum.</returns>
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static C operator +(in C a, in C b) { C res; res.r = a.r + b.r; res.i = a.i + b.i; return res; }

            /// <summary>pocketfft's cmplx <c>-</c>: <c>{r - o.r, i - o.i}</c>.</summary>
            /// <param name="a">Left.</param>
            /// <param name="b">Right.</param>
            /// <returns>The difference.</returns>
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static C operator -(in C a, in C b) { C res; res.r = a.r - b.r; res.i = a.i - b.i; return res; }

            /// <summary>pocketfft's cmplx times a scalar: <c>{r * s, i * s}</c>.</summary>
            /// <param name="a">The value.</param>
            /// <param name="s">The scalar.</param>
            /// <returns>The product.</returns>
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static C operator *(in C a, TS s) { C res; res.r = a.r * s; res.i = a.i * s; return res; }

            /// <summary>
            ///     pocketfft's <c>special_mul&lt;fwd&gt;</c> by a twiddle: forward <c>(r*w.r + i*w.i, i*w.r - r*w.i)</c>,
            ///     backward <c>(r*w.r - i*w.i, r*w.i + i*w.r)</c> — <see cref="Cmplx.SpecialMul"/>'s order exactly.
            /// </summary>
            /// <param name="fwd">The direction.</param>
            /// <param name="v1">The lanes.</param>
            /// <param name="v2">The twiddle, shared by every lane.</param>
            /// <returns>The product.</returns>
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static C SpecialMul(bool fwd, in C v1, in Tw<TS> v2)
            {
                // Broadcast each twiddle component once: written as `v1.r * v2.r` the JIT re-reads and re-broadcasts the
                // scalar at every use (it cannot prove the twiddle table unaliased by the stores around it). A
                // vector-by-broadcast product is the scalar product in every lane, so the bits do not change.
                Vector<TS> wr = new Vector<TS>(v2.r), wi = new Vector<TS>(v2.i);
                C res;
                if (fwd)
                {
                    res.r = v1.r * wr + v1.i * wi;
                    res.i = v1.i * wr - v1.r * wi;
                }
                else
                {
                    res.r = v1.r * wr - v1.i * wi;
                    res.i = v1.r * wi + v1.i * wr;
                }
                return res;
            }
        }

        /// <summary>The scalar of a double literal, as the scalar engines spell their constants (the float engine writes
        ///     <c>(float)&lt;double literal&gt;</c>, which is this conversion).</summary>
        /// <param name="v">The literal.</param>
        /// <returns>The constant in this precision.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static TS K(double v) => TS.CreateTruncating(v);

        /// <summary><c>-1</c> forward, <c>+1</c> backward: the sign the codelets give their imaginary constants.</summary>
        /// <param name="fwd">The direction.</param>
        /// <returns>The signed one.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static TS Dir(bool fwd) => fwd ? -TS.One : TS.One;

        /// <summary>
        ///     The largest generic radix whose scalar twiddle tables a generic pass keeps on the stack: <c>2 * ip</c>
        ///     values (8 KiB of double twiddles at the limit). A larger radix allocates its tables instead; a plan meets
        ///     one only when the cost model keeps a long prime factor off Bluestein.
        /// </summary>
        private const long MaxStackRadix = 256;

        // ================= local rotation / butterfly helpers (operate on locals) =================

        /// <summary>pocketfft's <c>ROTX90&lt;fwd&gt;</c>: multiply by <c>-i</c> forward, <c>+i</c> backward.</summary>
        /// <param name="fwd">The direction.</param>
        /// <param name="a">The value, rotated in place.</param>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void ROTX90(bool fwd, ref C a)
        {
            // pocketfft: tmp = fwd ? -a.r : a.r; a.r = fwd ? a.i : -a.i; a.i = tmp - with the negations as sign flips.
            if (fwd) { Vector<TS> t = FftLanes<TS>.Neg(a.r); a.r = a.i; a.i = t; }
            else { Vector<TS> t = a.r; a.r = FftLanes<TS>.Neg(a.i); a.i = t; }
        }

        /// <summary>pocketfft's <c>PM</c> in place: <c>(a, b) = (a + b, a - b)</c>.</summary>
        /// <param name="a">Becomes the sum.</param>
        /// <param name="b">Becomes the difference.</param>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void PMINPLACE(ref C a, ref C b) { C t = a; a = a + b; b = t - b; }

        /// <summary>
        ///     pocketfft's <c>PM(a, b, c, d)</c>: <c>a = c + d</c>, <c>b = c - d</c>. The operands arrive by value, so a
        ///     row element passed in is loaded once: written inline as <c>c1[i] + c5[i]</c> then <c>c1[i] - c5[i]</c>,
        ///     the JIT loaded both rows twice and recomputed both addresses (it does not reuse a struct load).
        /// </summary>
        /// <param name="sum">Becomes <paramref name="c"/> + <paramref name="d"/>.</param>
        /// <param name="diff">Becomes <paramref name="c"/> - <paramref name="d"/>.</param>
        /// <param name="c">The first operand.</param>
        /// <param name="d">The second operand.</param>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void PM(out C sum, out C diff, C c, C d) { sum = c + d; diff = c - d; }

        /// <summary>pocketfft's <c>ROTX45&lt;fwd&gt;</c>: multiply by <c>e^(∓iπ/4)</c> with <c>hsqt2 = √½</c>.</summary>
        /// <param name="fwd">The direction.</param>
        /// <param name="a">The value, rotated in place.</param>
        /// <param name="hsqt2">√½ in this precision (the scalar engine's <c>HSQT2</c>).</param>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void ROTX45(bool fwd, ref C a, TS hsqt2)
        {
            if (fwd) { Vector<TS> t = a.r; a.r = hsqt2 * (a.r + a.i); a.i = hsqt2 * (a.i - t); }
            else { Vector<TS> t = a.r; a.r = hsqt2 * (a.r - a.i); a.i = hsqt2 * (a.i + t); }
        }

        /// <summary>pocketfft's <c>ROTX135&lt;fwd&gt;</c>: multiply by <c>e^(∓3iπ/4)</c>.</summary>
        /// <param name="fwd">The direction.</param>
        /// <param name="a">The value, rotated in place.</param>
        /// <param name="hsqt2">√½ in this precision.</param>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void ROTX135(bool fwd, ref C a, TS hsqt2)
        {
            if (fwd) { Vector<TS> t = a.r; a.r = hsqt2 * (a.i - a.r); a.i = hsqt2 * (FftLanes<TS>.Neg(t) - a.i); }
            else { Vector<TS> t = a.r; a.r = hsqt2 * (FftLanes<TS>.Neg(a.r) - a.i); a.i = hsqt2 * (t - a.i); }
        }

        /// <summary>pocketfft's radix-3 <c>PARTSTEP3</c> core: <c>ca = t0 + t1·twr</c>, <c>cb = i·t2·twi</c>.</summary>
        /// <param name="t0">The first input.</param>
        /// <param name="t1">The sum of the other two.</param>
        /// <param name="t2">Their difference.</param>
        /// <param name="twr">Real codelet constant.</param>
        /// <param name="twi">Signed imaginary codelet constant.</param>
        /// <param name="ca">The symmetric part.</param>
        /// <param name="cb">The antisymmetric part; the caller combines <c>ca ± cb</c>.</param>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void Part3(in C t0, in C t1, in C t2, TS twr, TS twi, out C ca, out C cb)
        {
            ca = t0 + t1 * twr;
            cb.r = FftLanes<TS>.Neg(t2.i) * twi;
            cb.i = t2.r * twi;
        }

        /// <summary>pocketfft's radix-5 <c>PARTSTEP5</c> core (the scalar <c>Part5</c> exactly).</summary>
        /// <param name="t0">The first input.</param>
        /// <param name="t1">Sum of inputs 1 and 4.</param>
        /// <param name="t2">Sum of inputs 2 and 3.</param>
        /// <param name="t3">Difference of inputs 2 and 3.</param>
        /// <param name="t4">Difference of inputs 1 and 4.</param>
        /// <param name="twar">First real constant.</param>
        /// <param name="twbr">Second real constant.</param>
        /// <param name="twai">First signed imaginary constant.</param>
        /// <param name="twbi">Second signed imaginary constant.</param>
        /// <param name="ca">The symmetric part.</param>
        /// <param name="cb">The antisymmetric part; the caller combines <c>ca ± cb</c>.</param>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void Part5(in C t0, in C t1, in C t2, in C t3, in C t4,
            TS twar, TS twbr, TS twai, TS twbi, out C ca, out C cb)
        {
            ca.r = t0.r + twar * t1.r + twbr * t2.r;
            ca.i = t0.i + twar * t1.i + twbr * t2.i;
            cb.i = twai * t4.r + twbi * t3.r;
            cb.r = FftLanes<TS>.Neg(twai * t4.i + twbi * t3.i);
        }

        /// <summary>pocketfft's radix-7 <c>PARTSTEP7</c> core (the scalar <c>Part7</c> exactly).</summary>
        /// <param name="t1">The first input.</param>
        /// <param name="t2">Sum of inputs 1 and 6.</param>
        /// <param name="t3">Sum of inputs 2 and 5.</param>
        /// <param name="t4">Sum of inputs 3 and 4.</param>
        /// <param name="t5">Difference of inputs 3 and 4.</param>
        /// <param name="t6">Difference of inputs 2 and 5.</param>
        /// <param name="t7">Difference of inputs 1 and 6.</param>
        /// <param name="x1">First real constant.</param>
        /// <param name="x2">Second real constant.</param>
        /// <param name="x3">Third real constant.</param>
        /// <param name="y1">First signed imaginary constant.</param>
        /// <param name="y2">Second signed imaginary constant.</param>
        /// <param name="y3">Third signed imaginary constant.</param>
        /// <param name="ca">The symmetric part.</param>
        /// <param name="cb">The antisymmetric part; the caller combines <c>ca ± cb</c>.</param>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void Part7(in C t1, in C t2, in C t3, in C t4,
            in C t5, in C t6, in C t7, TS x1, TS x2, TS x3, TS y1, TS y2, TS y3, out C ca, out C cb)
        {
            ca.r = t1.r + x1 * t2.r + x2 * t3.r + x3 * t4.r;
            ca.i = t1.i + x1 * t2.i + x2 * t3.i + x3 * t4.i;
            cb.i = y1 * t7.r + y2 * t6.r + y3 * t5.r;
            cb.r = FftLanes<TS>.Neg(y1 * t7.i + y2 * t6.i + y3 * t5.i);
        }

        /// <summary>pocketfft's radix-11 <c>PARTSTEP11</c> core (the scalar <c>Part11</c> exactly).</summary>
        /// <param name="t1">The first input.</param>
        /// <param name="t2">Sum of inputs 1 and 10.</param>
        /// <param name="t3">Sum of inputs 2 and 9.</param>
        /// <param name="t4">Sum of inputs 3 and 8.</param>
        /// <param name="t5">Sum of inputs 4 and 7.</param>
        /// <param name="t6">Sum of inputs 5 and 6.</param>
        /// <param name="t7">Difference of inputs 5 and 6.</param>
        /// <param name="t8">Difference of inputs 4 and 7.</param>
        /// <param name="t9">Difference of inputs 3 and 8.</param>
        /// <param name="t10">Difference of inputs 2 and 9.</param>
        /// <param name="t11">Difference of inputs 1 and 10.</param>
        /// <param name="x1">First real constant.</param>
        /// <param name="x2">Second real constant.</param>
        /// <param name="x3">Third real constant.</param>
        /// <param name="x4">Fourth real constant.</param>
        /// <param name="x5">Fifth real constant.</param>
        /// <param name="y1">First signed imaginary constant.</param>
        /// <param name="y2">Second signed imaginary constant.</param>
        /// <param name="y3">Third signed imaginary constant.</param>
        /// <param name="y4">Fourth signed imaginary constant.</param>
        /// <param name="y5">Fifth signed imaginary constant.</param>
        /// <param name="ca">The symmetric part.</param>
        /// <param name="cb">The antisymmetric part; the caller combines <c>ca ± cb</c>.</param>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void Part11(in C t1, in C t2, in C t3, in C t4, in C t5,
            in C t6, in C t7, in C t8, in C t9, in C t10, in C t11,
            TS x1, TS x2, TS x3, TS x4, TS x5,
            TS y1, TS y2, TS y3, TS y4, TS y5, out C ca, out C cb)
        {
            ca = t1 + t2 * x1 + t3 * x2 + t4 * x3 + t5 * x4 + t6 * x5;
            cb.i = y1 * t11.r + y2 * t10.r + y3 * t9.r + y4 * t8.r + y5 * t7.r;
            cb.r = FftLanes<TS>.Neg(y1 * t11.i + y2 * t10.i + y3 * t9.i + y4 * t8.i + y5 * t7.i);
        }

        // ================================ codelets ================================
        //
        // Each PassN is pocketfft's passN<fwd> (and the scalar engine's PassN) on a batch: `l1` blocks of `ido`
        // elements, read from `cc` (layout CC(i, m, k) = i + ido*(m + N*k)) and written to `ch`
        // (CH(i, k, m) = i + ido*(k + l1*m)); the twiddles `wa` are the plan's, (N-1)*(ido-1) of them.

        /// <summary>pocketfft's radix-2 pass on a batch.</summary>
        /// <param name="ido">Elements per block.</param>
        /// <param name="l1">Blocks.</param>
        /// <param name="cc">Input.</param>
        /// <param name="ch">Output.</param>
        /// <param name="wa">The pass's twiddles.</param>
        /// <typeparam name="D">The direction (<see cref="FftForward"/> or <see cref="FftBackward"/>): a type, so each
        ///     direction compiles to its own branch-free loops.</typeparam>
        private static void Pass2<D>(long ido, long l1, C* cc, C* ch, Tw<TS>* wa)
            where D : struct, IFftDirection
        {
            // A constant in each instantiation: every direction test below (ROTX*, SpecialMul, the signed
            // codelet constants) folds to one form, as pocketfft's template<bool fwd> does.
            bool fwd = D.IsForward;
            long hstride = ido * l1;
            Tw<TS>* w0 = wa + 0 * (ido - 1) - 1;

            if (ido == 1)
            {
                // One element per block - every transform's last pass. Input row M of block k is cc[M + 2k] and output
                // row M is ch[k + l1*M], so one input pointer steps by 2 and one output pointer by 1, the other rows at
                // fixed offsets, instead of 4 row pointers rebuilt from ido for a single element. The statements are
                // the element-0 block's.
                C* src = cc, dst = ch;
                for (long k = 0; k < l1; ++k, src += 2, ++dst)
                {
                    PM(out C s0, out C d0, src[0], src[1]);
                    dst[0] = s0;
                    dst[1 * l1] = d0;
                }
            }
            else
                for (long k = 0; k < l1; ++k)
                {
                    // Row pointers of this k block: input row M at cc + ido*(M + 2k), output row M at ch + ido*(k + l1*M).
                    C* c0 = cc + ido * (2 * k);
                    C* c1 = c0 + 1 * ido;
                    C* h0 = ch + ido * k;
                    C* h1 = h0 + 1 * hstride;
                    PM(out C s0, out C d0, c0[0], c1[0]);
                    h0[0] = s0;
                    h1[0] = d0;
                    for (long i = 1; i < ido; ++i)
                    {
                        PM(out C s, out C d, c0[i], c1[i]);
                        h0[i] = s;
                        h1[i] = C.SpecialMul(fwd, d, w0[i]);
                    }
                }
        }

        /// <summary>pocketfft's radix-3 pass on a batch.</summary>
        /// <param name="ido">Elements per block.</param>
        /// <param name="l1">Blocks.</param>
        /// <param name="cc">Input.</param>
        /// <param name="ch">Output.</param>
        /// <param name="wa">The pass's twiddles.</param>
        /// <typeparam name="D">The direction (<see cref="FftForward"/> or <see cref="FftBackward"/>): a type, so each
        ///     direction compiles to its own branch-free loops.</typeparam>
        private static void Pass3<D>(long ido, long l1, C* cc, C* ch, Tw<TS>* wa)
            where D : struct, IFftDirection
        {
            // A constant in each instantiation: every direction test below (ROTX*, SpecialMul, the signed
            // codelet constants) folds to one form, as pocketfft's template<bool fwd> does.
            bool fwd = D.IsForward;
            long hstride = ido * l1;
            Tw<TS>* w0 = wa + 0 * (ido - 1) - 1;
            Tw<TS>* w1 = wa + 1 * (ido - 1) - 1;
            TS tw1r = K(-0.5);
            TS tw1i = Dir(fwd) * K(0.8660254037844386467637231707529362);


            if (ido == 1)
            {
                // One element per block - every transform's last pass. Input row M of block k is cc[M + 3k] and output
                // row M is ch[k + l1*M], so one input pointer steps by 3 and one output pointer by 1, the other rows at
                // fixed offsets, instead of 6 row pointers rebuilt from ido for a single element. The statements are
                // the element-0 block's.
                C* src = cc, dst = ch;
                for (long k = 0; k < l1; ++k, src += 3, ++dst)
                {
                    C t0 = src[0];
                    PM(out C t1, out C t2, src[1], src[2]);
                    dst[0] = t0 + t1;
                    Part3(t0, t1, t2, tw1r, tw1i, out C ca, out C cb);
                    dst[1 * l1] = ca + cb;
                    dst[2 * l1] = ca - cb;
                }
                return;
            }

            for (long k = 0; k < l1; ++k)
            {
                // Row pointers of this k block: input row M at cc + ido*(M + 3k), output row M at ch + ido*(k + l1*M).
                C* c0 = cc + ido * (3 * k);
                C* c1 = c0 + 1 * ido;
                C* c2 = c0 + 2 * ido;
                C* h0 = ch + ido * k;
                C* h1 = h0 + 1 * hstride;
                C* h2 = h0 + 2 * hstride;
                {
                    C t0 = c0[0];
                    PM(out C t1, out C t2, c1[0], c2[0]);
                    h0[0] = t0 + t1;
                    Part3(t0, t1, t2, tw1r, tw1i, out C ca, out C cb);
                    h1[0] = ca + cb;
                    h2[0] = ca - cb;
                }
                for (long i = 1; i < ido; ++i)
                {
                    C t0 = c0[i];
                    PM(out C t1, out C t2, c1[i], c2[i]);
                    h0[i] = t0 + t1;
                    Part3(t0, t1, t2, tw1r, tw1i, out C ca, out C cb);
                    h1[i] = C.SpecialMul(fwd, ca + cb, w0[i]);
                    h2[i] = C.SpecialMul(fwd, ca - cb, w1[i]);
                }
            }
        }

        /// <summary>pocketfft's radix-4 pass on a batch.</summary>
        /// <param name="ido">Elements per block.</param>
        /// <param name="l1">Blocks.</param>
        /// <param name="cc">Input.</param>
        /// <param name="ch">Output.</param>
        /// <param name="wa">The pass's twiddles.</param>
        /// <typeparam name="D">The direction (<see cref="FftForward"/> or <see cref="FftBackward"/>): a type, so each
        ///     direction compiles to its own branch-free loops.</typeparam>
        private static void Pass4<D>(long ido, long l1, C* cc, C* ch, Tw<TS>* wa)
            where D : struct, IFftDirection
        {
            // A constant in each instantiation: every direction test below (ROTX*, SpecialMul, the signed
            // codelet constants) folds to one form, as pocketfft's template<bool fwd> does.
            bool fwd = D.IsForward;
            long hstride = ido * l1;
            Tw<TS>* w0 = wa + 0 * (ido - 1) - 1;
            Tw<TS>* w1 = wa + 1 * (ido - 1) - 1;
            Tw<TS>* w2 = wa + 2 * (ido - 1) - 1;

            if (ido == 1)
            {
                // One element per block - every transform's last pass. Input row M of block k is cc[M + 4k] and output
                // row M is ch[k + l1*M], so one input pointer steps by 4 and one output pointer by 1, the other rows at
                // fixed offsets, instead of 8 row pointers rebuilt from ido for a single element. The statements are
                // the element-0 block's.
                C* src = cc, dst = ch;
                for (long k = 0; k < l1; ++k, src += 4, ++dst)
                {
                    C t1, t2, t3, t4;
                    PM(out t2, out t1, src[0], src[2]);
                    PM(out t3, out t4, src[1], src[3]);
                    ROTX90(fwd, ref t4);
                    dst[0] = t2 + t3; dst[2 * l1] = t2 - t3;
                    dst[1 * l1] = t1 + t4; dst[3 * l1] = t1 - t4;
                }
            }
            else
                for (long k = 0; k < l1; ++k)
                {
                    // Row pointers of this k block: input row M at cc + ido*(M + 4k), output row M at ch + ido*(k + l1*M).
                    C* c0 = cc + ido * (4 * k);
                    C* c1 = c0 + 1 * ido;
                    C* c2 = c0 + 2 * ido;
                    C* c3 = c0 + 3 * ido;
                    C* h0 = ch + ido * k;
                    C* h1 = h0 + 1 * hstride;
                    C* h2 = h0 + 2 * hstride;
                    C* h3 = h0 + 3 * hstride;
                    {
                        C t1, t2, t3, t4;
                        PM(out t2, out t1, c0[0], c2[0]);
                        PM(out t3, out t4, c1[0], c3[0]);
                        ROTX90(fwd, ref t4);
                        h0[0] = t2 + t3; h2[0] = t2 - t3;
                        h1[0] = t1 + t4; h3[0] = t1 - t4;
                    }
                    for (long i = 1; i < ido; ++i)
                    {
                        C t1, t2, t3, t4;
                        C cc0 = c0[i], cc1 = c1[i], cc2 = c2[i], cc3 = c3[i];
                        t2 = cc0 + cc2; t1 = cc0 - cc2;
                        t3 = cc1 + cc3; t4 = cc1 - cc3;
                        ROTX90(fwd, ref t4);
                        h0[i] = t2 + t3;
                        h1[i] = C.SpecialMul(fwd, t1 + t4, w0[i]);
                        h2[i] = C.SpecialMul(fwd, t2 - t3, w1[i]);
                        h3[i] = C.SpecialMul(fwd, t1 - t4, w2[i]);
                    }
                }
        }

        /// <summary>pocketfft's radix-5 pass on a batch.</summary>
        /// <param name="ido">Elements per block.</param>
        /// <param name="l1">Blocks.</param>
        /// <param name="cc">Input.</param>
        /// <param name="ch">Output.</param>
        /// <param name="wa">The pass's twiddles.</param>
        /// <typeparam name="D">The direction (<see cref="FftForward"/> or <see cref="FftBackward"/>): a type, so each
        ///     direction compiles to its own branch-free loops.</typeparam>
        private static void Pass5<D>(long ido, long l1, C* cc, C* ch, Tw<TS>* wa)
            where D : struct, IFftDirection
        {
            // A constant in each instantiation: every direction test below (ROTX*, SpecialMul, the signed
            // codelet constants) folds to one form, as pocketfft's template<bool fwd> does.
            bool fwd = D.IsForward;
            long hstride = ido * l1;
            Tw<TS>* w0 = wa + 0 * (ido - 1) - 1;
            Tw<TS>* w1 = wa + 1 * (ido - 1) - 1;
            Tw<TS>* w2 = wa + 2 * (ido - 1) - 1;
            Tw<TS>* w3 = wa + 3 * (ido - 1) - 1;
            TS tw1r = K(0.3090169943749474241022934171828191);
            TS tw1i = Dir(fwd) * K(0.9510565162951535721164393333793821);
            TS tw2r = K(-0.8090169943749474241022934171828191);
            TS tw2i = Dir(fwd) * K(0.5877852522924731291687059546390728);

            if (ido == 1)
            {
                // One element per block - every transform's last pass. Input row M of block k is cc[M + 5k] and output
                // row M is ch[k + l1*M], so one input pointer steps by 5 and one output pointer by 1, the other rows at
                // fixed offsets, instead of ten row pointers recomputed for a single element. The statements are the
                // element-0 block's below.
                C* src = cc, dst = ch;
                for (long k = 0; k < l1; ++k, src += 5, ++dst)
                {
                    C t0 = src[0], t1, t2, t3, t4;
                    PM(out t1, out t4, src[1], src[4]);
                    PM(out t2, out t3, src[2], src[3]);
                    dst[0] = new C(t0.r + t1.r + t2.r, t0.i + t1.i + t2.i);
                    Part5(t0, t1, t2, t3, t4, tw1r, tw2r, tw1i, tw2i, out C ca1, out C cb1);
                    dst[l1] = ca1 + cb1; dst[4 * l1] = ca1 - cb1;
                    Part5(t0, t1, t2, t3, t4, tw2r, tw1r, tw2i, -tw1i, out C ca2, out C cb2);
                    dst[2 * l1] = ca2 + cb2; dst[3 * l1] = ca2 - cb2;
                }
                return;
            }

            for (long k = 0; k < l1; ++k)
            {
                // Row pointers of this k block: input row M at cc + ido*(M + 5k), output row M at ch + ido*(k + l1*M).
                C* c0 = cc + ido * (5 * k);
                C* c1 = c0 + 1 * ido;
                C* c2 = c0 + 2 * ido;
                C* c3 = c0 + 3 * ido;
                C* c4 = c0 + 4 * ido;
                C* h0 = ch + ido * k;
                C* h1 = h0 + 1 * hstride;
                C* h2 = h0 + 2 * hstride;
                C* h3 = h0 + 3 * hstride;
                C* h4 = h0 + 4 * hstride;
                {
                    C t0 = c0[0], t1, t2, t3, t4;
                    PM(out t1, out t4, c1[0], c4[0]);
                    PM(out t2, out t3, c2[0], c3[0]);
                    h0[0] = new C(t0.r + t1.r + t2.r, t0.i + t1.i + t2.i);
                    Part5(t0, t1, t2, t3, t4, tw1r, tw2r, tw1i, tw2i, out C ca1, out C cb1);
                    h1[0] = ca1 + cb1; h4[0] = ca1 - cb1;
                    Part5(t0, t1, t2, t3, t4, tw2r, tw1r, tw2i, -tw1i, out C ca2, out C cb2);
                    h2[0] = ca2 + cb2; h3[0] = ca2 - cb2;
                }
                for (long i = 1; i < ido; ++i)
                {
                    C t0 = c0[i], t1, t2, t3, t4;
                    PM(out t1, out t4, c1[i], c4[i]);
                    PM(out t2, out t3, c2[i], c3[i]);
                    h0[i] = new C(t0.r + t1.r + t2.r, t0.i + t1.i + t2.i);
                    Part5(t0, t1, t2, t3, t4, tw1r, tw2r, tw1i, tw2i, out C ca1, out C cb1);
                    h1[i] = C.SpecialMul(fwd, ca1 + cb1, w0[i]);
                    h4[i] = C.SpecialMul(fwd, ca1 - cb1, w3[i]);
                    Part5(t0, t1, t2, t3, t4, tw2r, tw1r, tw2i, -tw1i, out C ca2, out C cb2);
                    h2[i] = C.SpecialMul(fwd, ca2 + cb2, w1[i]);
                    h3[i] = C.SpecialMul(fwd, ca2 - cb2, w2[i]);
                }
            }
        }

        /// <summary>pocketfft's radix-7 pass on a batch.</summary>
        /// <param name="ido">Elements per block.</param>
        /// <param name="l1">Blocks.</param>
        /// <param name="cc">Input.</param>
        /// <param name="ch">Output.</param>
        /// <param name="wa">The pass's twiddles.</param>
        /// <typeparam name="D">The direction (<see cref="FftForward"/> or <see cref="FftBackward"/>): a type, so each
        ///     direction compiles to its own branch-free loops.</typeparam>
        private static void Pass7<D>(long ido, long l1, C* cc, C* ch, Tw<TS>* wa)
            where D : struct, IFftDirection
        {
            // A constant in each instantiation: every direction test below (ROTX*, SpecialMul, the signed
            // codelet constants) folds to one form, as pocketfft's template<bool fwd> does.
            bool fwd = D.IsForward;
            long hstride = ido * l1;
            Tw<TS>* w0 = wa + 0 * (ido - 1) - 1;
            Tw<TS>* w1 = wa + 1 * (ido - 1) - 1;
            Tw<TS>* w2 = wa + 2 * (ido - 1) - 1;
            Tw<TS>* w3 = wa + 3 * (ido - 1) - 1;
            Tw<TS>* w4 = wa + 4 * (ido - 1) - 1;
            Tw<TS>* w5 = wa + 5 * (ido - 1) - 1;
            TS tw1r = K(0.6234898018587335305250048840042398);
            TS tw1i = Dir(fwd) * K(0.7818314824680298087084445266740578);
            TS tw2r = K(-0.2225209339563144042889025644967948);
            TS tw2i = Dir(fwd) * K(0.9749279121818236070181316829939312);
            TS tw3r = K(-0.9009688679024191262361023195074451);
            TS tw3i = Dir(fwd) * K(0.433883739117558120475768332848359);


            if (ido == 1)
            {
                // One element per block - every transform's last pass. Input row M of block k is cc[M + 7k] and output
                // row M is ch[k + l1*M], so one input pointer steps by 7 and one output pointer by 1, the other rows at
                // fixed offsets, instead of 14 row pointers rebuilt from ido for a single element. The statements are
                // the element-0 block's.
                C* src = cc, dst = ch;
                for (long k = 0; k < l1; ++k, src += 7, ++dst)
                {
                    C t1 = src[0], t2, t3, t4, t5, t6, t7;
                    PM(out t2, out t7, src[1], src[6]);
                    PM(out t3, out t6, src[2], src[5]);
                    PM(out t4, out t5, src[3], src[4]);
                    dst[0] = new C(t1.r + t2.r + t3.r + t4.r, t1.i + t2.i + t3.i + t4.i);
                    Part7(t1, t2, t3, t4, t5, t6, t7, tw1r, tw2r, tw3r, tw1i, tw2i, tw3i, out C ca1, out C cb1);
                    dst[1 * l1] = ca1 + cb1; dst[6 * l1] = ca1 - cb1;
                    Part7(t1, t2, t3, t4, t5, t6, t7, tw2r, tw3r, tw1r, tw2i, -tw3i, -tw1i, out C ca2, out C cb2);
                    dst[2 * l1] = ca2 + cb2; dst[5 * l1] = ca2 - cb2;
                    Part7(t1, t2, t3, t4, t5, t6, t7, tw3r, tw1r, tw2r, tw3i, -tw1i, tw2i, out C ca3, out C cb3);
                    dst[3 * l1] = ca3 + cb3; dst[4 * l1] = ca3 - cb3;
                }
                return;
            }

            for (long k = 0; k < l1; ++k)
            {
                // Row pointers of this k block: input row M at cc + ido*(M + 7k), output row M at ch + ido*(k + l1*M).
                C* c0 = cc + ido * (7 * k);
                C* c1 = c0 + 1 * ido;
                C* c2 = c0 + 2 * ido;
                C* c3 = c0 + 3 * ido;
                C* c4 = c0 + 4 * ido;
                C* c5 = c0 + 5 * ido;
                C* c6 = c0 + 6 * ido;
                C* h0 = ch + ido * k;
                C* h1 = h0 + 1 * hstride;
                C* h2 = h0 + 2 * hstride;
                C* h3 = h0 + 3 * hstride;
                C* h4 = h0 + 4 * hstride;
                C* h5 = h0 + 5 * hstride;
                C* h6 = h0 + 6 * hstride;
                {
                    C t1 = c0[0], t2, t3, t4, t5, t6, t7;
                    PM(out t2, out t7, c1[0], c6[0]);
                    PM(out t3, out t6, c2[0], c5[0]);
                    PM(out t4, out t5, c3[0], c4[0]);
                    h0[0] = new C(t1.r + t2.r + t3.r + t4.r, t1.i + t2.i + t3.i + t4.i);
                    Part7(t1, t2, t3, t4, t5, t6, t7, tw1r, tw2r, tw3r, tw1i, tw2i, tw3i, out C ca1, out C cb1);
                    h1[0] = ca1 + cb1; h6[0] = ca1 - cb1;
                    Part7(t1, t2, t3, t4, t5, t6, t7, tw2r, tw3r, tw1r, tw2i, -tw3i, -tw1i, out C ca2, out C cb2);
                    h2[0] = ca2 + cb2; h5[0] = ca2 - cb2;
                    Part7(t1, t2, t3, t4, t5, t6, t7, tw3r, tw1r, tw2r, tw3i, -tw1i, tw2i, out C ca3, out C cb3);
                    h3[0] = ca3 + cb3; h4[0] = ca3 - cb3;
                }
                for (long i = 1; i < ido; ++i)
                {
                    C t1 = c0[i], t2, t3, t4, t5, t6, t7;
                    PM(out t2, out t7, c1[i], c6[i]);
                    PM(out t3, out t6, c2[i], c5[i]);
                    PM(out t4, out t5, c3[i], c4[i]);
                    h0[i] = new C(t1.r + t2.r + t3.r + t4.r, t1.i + t2.i + t3.i + t4.i);
                    Part7(t1, t2, t3, t4, t5, t6, t7, tw1r, tw2r, tw3r, tw1i, tw2i, tw3i, out C da1, out C db1);
                    h1[i] = C.SpecialMul(fwd, da1 + db1, w0[i]);
                    h6[i] = C.SpecialMul(fwd, da1 - db1, w5[i]);
                    Part7(t1, t2, t3, t4, t5, t6, t7, tw2r, tw3r, tw1r, tw2i, -tw3i, -tw1i, out C da2, out C db2);
                    h2[i] = C.SpecialMul(fwd, da2 + db2, w1[i]);
                    h5[i] = C.SpecialMul(fwd, da2 - db2, w4[i]);
                    Part7(t1, t2, t3, t4, t5, t6, t7, tw3r, tw1r, tw2r, tw3i, -tw1i, tw2i, out C da3, out C db3);
                    h3[i] = C.SpecialMul(fwd, da3 + db3, w2[i]);
                    h4[i] = C.SpecialMul(fwd, da3 - db3, w3[i]);
                }
            }
        }

        /// <summary>pocketfft's radix-8 pass on a batch.</summary>
        /// <param name="ido">Elements per block.</param>
        /// <param name="l1">Blocks.</param>
        /// <param name="cc">Input.</param>
        /// <param name="ch">Output.</param>
        /// <param name="wa">The pass's twiddles.</param>
        /// <typeparam name="D">The direction (<see cref="FftForward"/> or <see cref="FftBackward"/>): a type, so each
        ///     direction compiles to its own branch-free loops.</typeparam>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static void Pass8<D>(long ido, long l1, C* cc, C* ch, Tw<TS>* wa)
            where D : struct, IFftDirection
        {
            // A constant in each instantiation: every direction test below (ROTX*, SpecialMul, the signed
            // codelet constants) folds to one form, as pocketfft's template<bool fwd> does.
            bool fwd = D.IsForward;
            long hstride = ido * l1;
            Tw<TS>* w0 = wa + 0 * (ido - 1) - 1;
            Tw<TS>* w1 = wa + 1 * (ido - 1) - 1;
            Tw<TS>* w2 = wa + 2 * (ido - 1) - 1;
            Tw<TS>* w3 = wa + 3 * (ido - 1) - 1;
            Tw<TS>* w4 = wa + 4 * (ido - 1) - 1;
            Tw<TS>* w5 = wa + 5 * (ido - 1) - 1;
            Tw<TS>* w6 = wa + 6 * (ido - 1) - 1;
            TS hsqt2 = K(0.707106781186547524400844362104849);


            if (ido == 1)
            {
                // One element per block - every transform's last pass. Input row M of block k is cc[M + 8k] and output
                // row M is ch[k + l1*M], so one input pointer steps by 8 and one output pointer by 1, the other rows at
                // fixed offsets, instead of 16 row pointers rebuilt from ido for a single element. The statements are
                // the element-0 block's.
                C* src = cc, dst = ch;
                for (long k = 0; k < l1; ++k, src += 8, ++dst)
                {
                    C a0, a1, a2, a3, a4, a5, a6, a7;
                    PM(out a1, out a5, src[1], src[5]);
                    PM(out a3, out a7, src[3], src[7]);
                    PMINPLACE(ref a1, ref a3);
                    ROTX90(fwd, ref a3);
                    ROTX90(fwd, ref a7);
                    PMINPLACE(ref a5, ref a7);
                    ROTX45(fwd, ref a5, hsqt2);
                    ROTX135(fwd, ref a7, hsqt2);
                    PM(out a0, out a4, src[0], src[4]);
                    PM(out a2, out a6, src[2], src[6]);
                    { C s = a0 + a2; dst[0] = s + a1; dst[4 * l1] = s - a1; }
                    { C s = a0 - a2; dst[2 * l1] = s + a3; dst[6 * l1] = s - a3; }
                    ROTX90(fwd, ref a6);
                    { C s = a4 + a6; dst[1 * l1] = s + a5; dst[5 * l1] = s - a5; }
                    { C s = a4 - a6; dst[3 * l1] = s + a7; dst[7 * l1] = s - a7; }
                }
            }
            else
                for (long k = 0; k < l1; ++k)
                {
                    // Row pointers of this k block: input row M at cc + ido*(M + 8k), output row M at ch + ido*(k + l1*M).
                    C* c0 = cc + ido * (8 * k);
                    C* c1 = c0 + 1 * ido;
                    C* c2 = c0 + 2 * ido;
                    C* c3 = c0 + 3 * ido;
                    C* c4 = c0 + 4 * ido;
                    C* c5 = c0 + 5 * ido;
                    C* c6 = c0 + 6 * ido;
                    C* c7 = c0 + 7 * ido;
                    C* h0 = ch + ido * k;
                    C* h1 = h0 + 1 * hstride;
                    C* h2 = h0 + 2 * hstride;
                    C* h3 = h0 + 3 * hstride;
                    C* h4 = h0 + 4 * hstride;
                    C* h5 = h0 + 5 * hstride;
                    C* h6 = h0 + 6 * hstride;
                    C* h7 = h0 + 7 * hstride;
                    {
                        C a0, a1, a2, a3, a4, a5, a6, a7;
                        PM(out a1, out a5, c1[0], c5[0]);
                        PM(out a3, out a7, c3[0], c7[0]);
                        PMINPLACE(ref a1, ref a3);
                        ROTX90(fwd, ref a3);
                        ROTX90(fwd, ref a7);
                        PMINPLACE(ref a5, ref a7);
                        ROTX45(fwd, ref a5, hsqt2);
                        ROTX135(fwd, ref a7, hsqt2);
                        PM(out a0, out a4, c0[0], c4[0]);
                        PM(out a2, out a6, c2[0], c6[0]);
                        { C s = a0 + a2; h0[0] = s + a1; h4[0] = s - a1; }
                        { C s = a0 - a2; h2[0] = s + a3; h6[0] = s - a3; }
                        ROTX90(fwd, ref a6);
                        { C s = a4 + a6; h1[0] = s + a5; h5[0] = s - a5; }
                        { C s = a4 - a6; h3[0] = s + a7; h7[0] = s - a7; }
                    }
                    for (long i = 1; i < ido; ++i)
                    {
                        C a0, a1, a2, a3, a4, a5, a6, a7;
                        PM(out a1, out a5, c1[i], c5[i]);
                        PM(out a3, out a7, c3[i], c7[i]);
                        ROTX90(fwd, ref a7);
                        PMINPLACE(ref a1, ref a3);
                        ROTX90(fwd, ref a3);
                        PMINPLACE(ref a5, ref a7);
                        ROTX45(fwd, ref a5, hsqt2);
                        ROTX135(fwd, ref a7, hsqt2);
                        PM(out a0, out a4, c0[i], c4[i]);
                        PM(out a2, out a6, c2[i], c6[i]);
                        PMINPLACE(ref a0, ref a2);
                        h0[i] = a0 + a1;
                        h4[i] = C.SpecialMul(fwd, a0 - a1, w3[i]);
                        h2[i] = C.SpecialMul(fwd, a2 + a3, w1[i]);
                        h6[i] = C.SpecialMul(fwd, a2 - a3, w5[i]);
                        ROTX90(fwd, ref a6);
                        PMINPLACE(ref a4, ref a6);
                        h1[i] = C.SpecialMul(fwd, a4 + a5, w0[i]);
                        h5[i] = C.SpecialMul(fwd, a4 - a5, w4[i]);
                        h3[i] = C.SpecialMul(fwd, a6 + a7, w2[i]);
                        h7[i] = C.SpecialMul(fwd, a6 - a7, w6[i]);
                    }
                }
        }

        /// <summary>pocketfft's radix-11 pass on a batch.</summary>
        /// <param name="ido">Elements per block.</param>
        /// <param name="l1">Blocks.</param>
        /// <param name="cc">Input.</param>
        /// <param name="ch">Output.</param>
        /// <param name="wa">The pass's twiddles.</param>
        /// <typeparam name="D">The direction (<see cref="FftForward"/> or <see cref="FftBackward"/>): a type, so each
        ///     direction compiles to its own branch-free loops.</typeparam>
        private static void Pass11<D>(long ido, long l1, C* cc, C* ch, Tw<TS>* wa)
            where D : struct, IFftDirection
        {
            // A constant in each instantiation: every direction test below (ROTX*, SpecialMul, the signed
            // codelet constants) folds to one form, as pocketfft's template<bool fwd> does.
            bool fwd = D.IsForward;
            long hstride = ido * l1;
            Tw<TS>* w0 = wa + 0 * (ido - 1) - 1;
            Tw<TS>* w1 = wa + 1 * (ido - 1) - 1;
            Tw<TS>* w2 = wa + 2 * (ido - 1) - 1;
            Tw<TS>* w3 = wa + 3 * (ido - 1) - 1;
            Tw<TS>* w4 = wa + 4 * (ido - 1) - 1;
            Tw<TS>* w5 = wa + 5 * (ido - 1) - 1;
            Tw<TS>* w6 = wa + 6 * (ido - 1) - 1;
            Tw<TS>* w7 = wa + 7 * (ido - 1) - 1;
            Tw<TS>* w8 = wa + 8 * (ido - 1) - 1;
            Tw<TS>* w9 = wa + 9 * (ido - 1) - 1;
            TS tw1r = K(0.8412535328311811688618116489193677);
            TS tw1i = Dir(fwd) * K(0.5406408174555975821076359543186917);
            TS tw2r = K(0.4154150130018864255292741492296232);
            TS tw2i = Dir(fwd) * K(0.9096319953545183714117153830790285);
            TS tw3r = K(-0.1423148382732851404437926686163697);
            TS tw3i = Dir(fwd) * K(0.9898214418809327323760920377767188);
            TS tw4r = K(-0.6548607339452850640569250724662936);
            TS tw4i = Dir(fwd) * K(0.7557495743542582837740358439723444);
            TS tw5r = K(-0.9594929736144973898903680570663277);
            TS tw5i = Dir(fwd) * K(0.2817325568414296977114179153466169);


            if (ido == 1)
            {
                // One element per block - every transform's last pass. Input row M of block k is cc[M + 11k] and output
                // row M is ch[k + l1*M], so one input pointer steps by 11 and one output pointer by 1, the other rows
                // at fixed offsets, instead of 22 row pointers rebuilt from ido for a single element. The statements
                // are the element-0 block's.
                C* src = cc, dst = ch;
                for (long k = 0; k < l1; ++k, src += 11, ++dst)
                {
                    C t1 = src[0], t2, t3, t4, t5, t6, t7, t8, t9, t10, t11;
                    PM(out t2, out t11, src[1], src[10]);
                    PM(out t3, out t10, src[2], src[9]);
                    PM(out t4, out t9, src[3], src[8]);
                    PM(out t5, out t8, src[4], src[7]);
                    PM(out t6, out t7, src[5], src[6]);
                    dst[0] = new C(t1.r + t2.r + t3.r + t4.r + t5.r + t6.r, t1.i + t2.i + t3.i + t4.i + t5.i + t6.i);
                    Part11(t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, tw1r, tw2r, tw3r, tw4r, tw5r, tw1i, tw2i, tw3i, tw4i, tw5i, out C ca1, out C cb1);
                    dst[1 * l1] = ca1 + cb1; dst[10 * l1] = ca1 - cb1;
                    Part11(t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, tw2r, tw4r, tw5r, tw3r, tw1r, tw2i, tw4i, -tw5i, -tw3i, -tw1i, out C ca2, out C cb2);
                    dst[2 * l1] = ca2 + cb2; dst[9 * l1] = ca2 - cb2;
                    Part11(t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, tw3r, tw5r, tw2r, tw1r, tw4r, tw3i, -tw5i, -tw2i, tw1i, tw4i, out C ca3, out C cb3);
                    dst[3 * l1] = ca3 + cb3; dst[8 * l1] = ca3 - cb3;
                    Part11(t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, tw4r, tw3r, tw1r, tw5r, tw2r, tw4i, -tw3i, tw1i, tw5i, -tw2i, out C ca4, out C cb4);
                    dst[4 * l1] = ca4 + cb4; dst[7 * l1] = ca4 - cb4;
                    Part11(t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, tw5r, tw1r, tw4r, tw2r, tw3r, tw5i, -tw1i, tw4i, -tw2i, tw3i, out C ca5, out C cb5);
                    dst[5 * l1] = ca5 + cb5; dst[6 * l1] = ca5 - cb5;
                }
                return;
            }

            for (long k = 0; k < l1; ++k)
            {
                // Row pointers of this k block: input row M at cc + ido*(M + 11k), output row M at ch + ido*(k + l1*M).
                C* c0 = cc + ido * (11 * k);
                C* c1 = c0 + 1 * ido;
                C* c2 = c0 + 2 * ido;
                C* c3 = c0 + 3 * ido;
                C* c4 = c0 + 4 * ido;
                C* c5 = c0 + 5 * ido;
                C* c6 = c0 + 6 * ido;
                C* c7 = c0 + 7 * ido;
                C* c8 = c0 + 8 * ido;
                C* c9 = c0 + 9 * ido;
                C* c10 = c0 + 10 * ido;
                C* h0 = ch + ido * k;
                C* h1 = h0 + 1 * hstride;
                C* h2 = h0 + 2 * hstride;
                C* h3 = h0 + 3 * hstride;
                C* h4 = h0 + 4 * hstride;
                C* h5 = h0 + 5 * hstride;
                C* h6 = h0 + 6 * hstride;
                C* h7 = h0 + 7 * hstride;
                C* h8 = h0 + 8 * hstride;
                C* h9 = h0 + 9 * hstride;
                C* h10 = h0 + 10 * hstride;
                {
                    C t1 = c0[0], t2, t3, t4, t5, t6, t7, t8, t9, t10, t11;
                    PM(out t2, out t11, c1[0], c10[0]);
                    PM(out t3, out t10, c2[0], c9[0]);
                    PM(out t4, out t9, c3[0], c8[0]);
                    PM(out t5, out t8, c4[0], c7[0]);
                    PM(out t6, out t7, c5[0], c6[0]);
                    h0[0] = new C(t1.r + t2.r + t3.r + t4.r + t5.r + t6.r, t1.i + t2.i + t3.i + t4.i + t5.i + t6.i);
                    Part11(t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, tw1r, tw2r, tw3r, tw4r, tw5r, tw1i, tw2i, tw3i, tw4i, tw5i, out C ca1, out C cb1);
                    h1[0] = ca1 + cb1; h10[0] = ca1 - cb1;
                    Part11(t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, tw2r, tw4r, tw5r, tw3r, tw1r, tw2i, tw4i, -tw5i, -tw3i, -tw1i, out C ca2, out C cb2);
                    h2[0] = ca2 + cb2; h9[0] = ca2 - cb2;
                    Part11(t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, tw3r, tw5r, tw2r, tw1r, tw4r, tw3i, -tw5i, -tw2i, tw1i, tw4i, out C ca3, out C cb3);
                    h3[0] = ca3 + cb3; h8[0] = ca3 - cb3;
                    Part11(t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, tw4r, tw3r, tw1r, tw5r, tw2r, tw4i, -tw3i, tw1i, tw5i, -tw2i, out C ca4, out C cb4);
                    h4[0] = ca4 + cb4; h7[0] = ca4 - cb4;
                    Part11(t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, tw5r, tw1r, tw4r, tw2r, tw3r, tw5i, -tw1i, tw4i, -tw2i, tw3i, out C ca5, out C cb5);
                    h5[0] = ca5 + cb5; h6[0] = ca5 - cb5;
                }
                for (long i = 1; i < ido; ++i)
                {
                    C t1 = c0[i], t2, t3, t4, t5, t6, t7, t8, t9, t10, t11;
                    PM(out t2, out t11, c1[i], c10[i]);
                    PM(out t3, out t10, c2[i], c9[i]);
                    PM(out t4, out t9, c3[i], c8[i]);
                    PM(out t5, out t8, c4[i], c7[i]);
                    PM(out t6, out t7, c5[i], c6[i]);
                    h0[i] = new C(t1.r + t2.r + t3.r + t4.r + t5.r + t6.r, t1.i + t2.i + t3.i + t4.i + t5.i + t6.i);
                    Part11(t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, tw1r, tw2r, tw3r, tw4r, tw5r, tw1i, tw2i, tw3i, tw4i, tw5i, out C da1, out C db1);
                    h1[i] = C.SpecialMul(fwd, da1 + db1, w0[i]);
                    h10[i] = C.SpecialMul(fwd, da1 - db1, w9[i]);
                    Part11(t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, tw2r, tw4r, tw5r, tw3r, tw1r, tw2i, tw4i, -tw5i, -tw3i, -tw1i, out C da2, out C db2);
                    h2[i] = C.SpecialMul(fwd, da2 + db2, w1[i]);
                    h9[i] = C.SpecialMul(fwd, da2 - db2, w8[i]);
                    Part11(t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, tw3r, tw5r, tw2r, tw1r, tw4r, tw3i, -tw5i, -tw2i, tw1i, tw4i, out C da3, out C db3);
                    h3[i] = C.SpecialMul(fwd, da3 + db3, w2[i]);
                    h8[i] = C.SpecialMul(fwd, da3 - db3, w7[i]);
                    Part11(t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, tw4r, tw3r, tw1r, tw5r, tw2r, tw4i, -tw3i, tw1i, tw5i, -tw2i, out C da4, out C db4);
                    h4[i] = C.SpecialMul(fwd, da4 + db4, w3[i]);
                    h7[i] = C.SpecialMul(fwd, da4 - db4, w6[i]);
                    Part11(t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, tw5r, tw1r, tw4r, tw2r, tw3r, tw5i, -tw1i, tw4i, -tw2i, tw3i, out C da5, out C db5);
                    h5[i] = C.SpecialMul(fwd, da5 + db5, w4[i]);
                    h6[i] = C.SpecialMul(fwd, da5 - db5, w5[i]);
                }
            }
        }

        /// <summary>
        ///     pocketfft's generic odd-radix pass (radix above 11) on a batch. Unlike the hard-coded passes it leaves its
        ///     result in <paramref name="cc"/>, so <see cref="PassAll"/> swaps the buffers one extra time, as pocketfft.
        /// </summary>
        /// <param name="ido">Elements per block.</param>
        /// <param name="ip">The radix.</param>
        /// <param name="l1">Blocks.</param>
        /// <param name="cc">Input, and the output.</param>
        /// <param name="ch">Scratch.</param>
        /// <param name="wa">The pass's twiddles.</param>
        /// <param name="csarr">The <paramref name="ip"/> extra twiddles of the radix.</param>
        /// <typeparam name="D">The direction (<see cref="FftForward"/> or <see cref="FftBackward"/>): a type, so each
        ///     direction compiles to its own branch-free loops.</typeparam>
        private static void Passg<D>(long ido, long ip, long l1, C* cc, C* ch, Tw<TS>* wa, Tw<TS>* csarr)
            where D : struct, IFftDirection
        {
            // A constant in each instantiation: every direction test below (ROTX*, SpecialMul, the signed
            // codelet constants) folds to one form, as pocketfft's template<bool fwd> does.
            bool fwd = D.IsForward;
            long cdim = ip;
            long ipph = (ip + 1) / 2;
            long idl1 = ido * l1;


            // The rotated twiddles of this pass (pocketfft's arr<cmplx<T0>> wal(ip)) followed by one l's twiddle sequence
            // (seq, below); scalars shared by every lane. On the stack up to MaxStackRadix - a generic radix is a prime
            // of at least 13, and the plan's cost model sends long prime lengths to Bluestein - so a pass allocates
            // nothing; a larger radix falls back to a pinned array.
            Tw<TS>[] walHeap = ip <= MaxStackRadix ? null : new Tw<TS>[2 * ip];
            Tw<TS>* walStack = stackalloc Tw<TS>[ip <= MaxStackRadix ? (int)(2 * ip) : 0];
            // The precomputed term walk of this radix (FftTermIndex), shared and read-only; null past its size limit.
            int[] termTable = ip <= FftTermIndex.MaxRadix ? FftTermIndex.Get(ip, wrapAtIp: false) : null;
            fixed (Tw<TS>* walPinned = walHeap)
            fixed (int* terms = termTable)
            {
                Tw<TS>* wal = walHeap == null ? walStack : walPinned;
                Tw<TS>* seq = wal + ip;
                wal[0] = new Tw<TS> { r = TS.One, i = TS.Zero };
                for (long i = 1; i < ip; ++i)
                    wal[i] = new Tw<TS> { r = csarr[i].r, i = fwd ? -csarr[i].i : csarr[i].i };

                // The rows of each loop below are hoisted to pointers once per (j, k): written with pocketfft's index
                // expressions the JIT recomputed `i + ido * (k + l1 * j)` (two multiplies) at every access. Same
                // elements, same operations.
                for (long k = 0; k < l1; ++k)
                {
                    C* src = cc + ido * cdim * k;   // CC(i, 0, k)
                    C* dst = ch + ido * k;          // CH(i, k, 0)
                    for (long i = 0; i < ido; ++i)
                        dst[i] = src[i];
                }
                for (long j = 1, jc = ip - 1; j < ipph; ++j, --jc)
                    for (long k = 0; k < l1; ++k)
                    {
                        C* a = cc + ido * (j + cdim * k), b = cc + ido * (jc + cdim * k);   // CC(i, j, k), CC(i, jc, k)
                        C* sum = ch + ido * (k + l1 * j), diff = ch + ido * (k + l1 * jc);  // CH(i, k, j), CH(i, k, jc)
                        for (long i = 0; i < ido; ++i)
                        {
                            C x = a[i], y = b[i];
                            sum[i] = x + y;
                            diff[i] = x - y;
                        }
                    }
                for (long k = 0; k < l1; ++k)
                {
                    C* col = ch + ido * k;   // CH(i, k, j) = col[i + idl1 * j]
                    C* dst = cc + ido * k;   // CX(i, k, 0)
                    for (long i = 0; i < ido; ++i)
                    {
                        C tmp = col[i];
                        for (long j = 1; j < ipph; ++j)
                            tmp = tmp + col[i + idl1 * j];
                        dst[i] = tmp;
                    }
                }
                for (long l = 1, lc = ip - 1; l < ipph; ++l, --lc)
                {
                    // This l's twiddle for every term j >= 3, in pocketfft's order: seq[jj] is the wal entry pocketfft's
                    // j loop reads for term jj (iwal steps by l and wraps past ip; it never equals ip for a prime ip).
                    if (terms != null)
                    {
                        // The walk's indices from the radix's table: independent loads instead of a serial chain.
                        int* row = terms + l * ipph;
                        for (long jj = 3; jj < ipph; ++jj)
                            seq[jj] = wal[row[jj]];
                    }
                    else
                        for (long jj = 3, iwal = 2 * l; jj < ipph; ++jj)
                        {
                            iwal += l; if (iwal > ip) iwal -= ip;
                            seq[jj] = wal[iwal];
                        }
                    // j=0. The twiddles broadcast once for the idl1 iterations; -wal[l].i is the scalar engine's negated
                    // scalar (a constant), so its broadcast times hm1.i is the scalar product in every lane.
                    Vector<TS> wlr = new Vector<TS>(wal[l].r), w2lr = new Vector<TS>(wal[2 * l].r);
                    Vector<TS> wli = new Vector<TS>(wal[l].i), w2li = new Vector<TS>(wal[2 * l].i);
                    Vector<TS> nwli = new Vector<TS>(-wal[l].i);
                    C* outL = cc + idl1 * l, outLc = cc + idl1 * lc;
                    // The loops are interchanged against pocketfft (elements outside the term loop, not inside it): an
                    // element's four sums stay in registers through all ipph terms instead of being loaded and stored once
                    // per term pair. Each sum still adds pocketfft's terms in pocketfft's order - only independent
                    // elements trade places - so every lane keeps the scalar engine's bits. pocketfft's order costs most
                    // where its inner loop is short: 316 = 4 x 79 runs this pass with idl1 = 4. Two elements run together
                    // so each twiddle broadcast serves both (8 sums + 4 twiddles fit x64's 16 vector registers, the row
                    // values staying memory operands); an odd idl1's last element runs alone below.
                    long ik = 0;
                    for (; ik + 1 < idl1; ik += 2)
                    {
                        C* col = ch + ik;   // element ik at col[idl1 * j], element ik + 1 at col[idl1 * j + 1]
                        C h0 = col[0], h1 = col[idl1], h2 = col[2 * idl1];
                        C hm1 = col[idl1 * (ip - 1)], hm2 = col[idl1 * (ip - 2)];
                        Vector<TS> ar0 = h0.r + wlr * h1.r + w2lr * h2.r;
                        Vector<TS> ai0 = h0.i + wlr * h1.i + w2lr * h2.i;
                        Vector<TS> br0 = nwli * hm1.i - w2li * hm2.i;
                        Vector<TS> bi0 = wli * hm1.r + w2li * hm2.r;
                        h0 = col[1]; h1 = col[idl1 + 1]; h2 = col[2 * idl1 + 1];
                        hm1 = col[idl1 * (ip - 1) + 1]; hm2 = col[idl1 * (ip - 2) + 1];
                        Vector<TS> ar1 = h0.r + wlr * h1.r + w2lr * h2.r;
                        Vector<TS> ai1 = h0.i + wlr * h1.i + w2lr * h2.i;
                        Vector<TS> br1 = nwli * hm1.i - w2li * hm2.i;
                        Vector<TS> bi1 = wli * hm1.r + w2li * hm2.r;

                        // Terms two at a time while two remain, then one: pocketfft's grouping, which fixes where its
                        // pairwise sums round.
                        C* pj = col + 3 * idl1, pjc = col + (ip - 3) * idl1;
                        long jj = 3;
                        for (; jj < ipph - 1; jj += 2, pj += 2 * idl1, pjc -= 2 * idl1)
                        {
                            Vector<TS> xr = new Vector<TS>(seq[jj].r), xi = new Vector<TS>(seq[jj].i);
                            Vector<TS> x2r = new Vector<TS>(seq[jj + 1].r), x2i = new Vector<TS>(seq[jj + 1].i);
                            ar0 += pj[0].r * xr + pj[idl1].r * x2r;
                            ai0 += pj[0].i * xr + pj[idl1].i * x2r;
                            br0 -= pjc[0].i * xi + pjc[-idl1].i * x2i;
                            bi0 += pjc[0].r * xi + pjc[-idl1].r * x2i;
                            ar1 += pj[1].r * xr + pj[idl1 + 1].r * x2r;
                            ai1 += pj[1].i * xr + pj[idl1 + 1].i * x2r;
                            br1 -= pjc[1].i * xi + pjc[1 - idl1].i * x2i;
                            bi1 += pjc[1].r * xi + pjc[1 - idl1].r * x2i;
                        }
                        for (; jj < ipph; ++jj, pj += idl1, pjc -= idl1)
                        {
                            Vector<TS> xr = new Vector<TS>(seq[jj].r), xi = new Vector<TS>(seq[jj].i);
                            ar0 += pj[0].r * xr;
                            ai0 += pj[0].i * xr;
                            br0 -= pjc[0].i * xi;
                            bi0 += pjc[0].r * xi;
                            ar1 += pj[1].r * xr;
                            ai1 += pj[1].i * xr;
                            br1 -= pjc[1].i * xi;
                            bi1 += pjc[1].r * xi;
                        }
                        outL[ik].r = ar0; outL[ik].i = ai0;
                        outLc[ik].r = br0; outLc[ik].i = bi0;
                        outL[ik + 1].r = ar1; outL[ik + 1].i = ai1;
                        outLc[ik + 1].r = br1; outLc[ik + 1].i = bi1;
                    }
                    for (; ik < idl1; ++ik)
                    {
                        C* col = ch + ik;   // CH2(ik, j) = col[idl1 * j]
                        C h0 = col[0], h1 = col[idl1], h2 = col[2 * idl1];
                        C hm1 = col[idl1 * (ip - 1)], hm2 = col[idl1 * (ip - 2)];
                        Vector<TS> ar = h0.r + wlr * h1.r + w2lr * h2.r;
                        Vector<TS> ai = h0.i + wlr * h1.i + w2lr * h2.i;
                        Vector<TS> br = nwli * hm1.i - w2li * hm2.i;
                        Vector<TS> bi = wli * hm1.r + w2li * hm2.r;

                        // Terms two at a time while two remain, then one: pocketfft's grouping, which fixes where its
                        // pairwise sums round.
                        C* pj = col + 3 * idl1, pjc = col + (ip - 3) * idl1;
                        long jj = 3;
                        for (; jj < ipph - 1; jj += 2, pj += 2 * idl1, pjc -= 2 * idl1)
                        {
                            Vector<TS> xr = new Vector<TS>(seq[jj].r), xi = new Vector<TS>(seq[jj].i);
                            Vector<TS> x2r = new Vector<TS>(seq[jj + 1].r), x2i = new Vector<TS>(seq[jj + 1].i);
                            C hj = pj[0], hj1 = pj[idl1], hjc = pjc[0], hjc1 = pjc[-idl1];
                            ar += hj.r * xr + hj1.r * x2r;
                            ai += hj.i * xr + hj1.i * x2r;
                            br -= hjc.i * xi + hjc1.i * x2i;
                            bi += hjc.r * xi + hjc1.r * x2i;
                        }
                        for (; jj < ipph; ++jj, pj += idl1, pjc -= idl1)
                        {
                            Vector<TS> xr = new Vector<TS>(seq[jj].r), xi = new Vector<TS>(seq[jj].i);
                            C hj = pj[0], hjc = pjc[0];
                            ar += hj.r * xr;
                            ai += hj.i * xr;
                            br -= hjc.i * xi;
                            bi += hjc.r * xi;
                        }
                        outL[ik].r = ar; outL[ik].i = ai;
                        outLc[ik].r = br; outLc[ik].i = bi;
                    }
                }

                // shuffling and twiddling (rows hoisted to pointers, as above)
                if (ido == 1)
                    for (long j = 1, jc = ip - 1; j < ipph; ++j, --jc)
                    {
                        C* pj = cc + idl1 * j, pjc = cc + idl1 * jc;   // CX2(ik, j), CX2(ik, jc)
                        for (long ik = 0; ik < idl1; ++ik)
                        {
                            C t1 = pj[ik], t2 = pjc[ik];
                            pj[ik] = t1 + t2;
                            pjc[ik] = t1 - t2;
                        }
                    }
                else
                {
                    for (long j = 1, jc = ip - 1; j < ipph; ++j, --jc)
                    {
                        // wa(j - 1, i) = wa[(j - 1) * (ido - 1) + i - 1]: one twiddle row per j, indexed by i.
                        Tw<TS>* wj = wa + (j - 1) * (ido - 1) - 1, wjc = wa + (jc - 1) * (ido - 1) - 1;
                        for (long k = 0; k < l1; ++k)
                        {
                            C* pj = cc + ido * (k + l1 * j), pjc = cc + ido * (k + l1 * jc);   // CX(i, k, j), CX(i, k, jc)
                            C t1 = pj[0], t2 = pjc[0];
                            pj[0] = t1 + t2;
                            pjc[0] = t1 - t2;
                            for (long i = 1; i < ido; ++i)
                            {
                                PM(out C x1, out C x2, pj[i], pjc[i]);
                                pj[i] = C.SpecialMul(fwd, x1, wj[i]);
                                pjc[i] = C.SpecialMul(fwd, x2, wjc[i]);
                            }
                        }
                    }
                }
            }
        }

        // ================================ pass_all ================================

        /// <summary>
        ///     pocketfft's <c>cfftp::pass_all</c> on a batch: the radix passes ping-ponging between <paramref name="c"/>
        ///     and <paramref name="ch"/>, then the <paramref name="fct"/> scaling — <see cref="Cfftp.Exec"/>'s structure
        ///     with the scratch passed in (the driver reuses one per call instead of renting one per line).
        /// </summary>
        /// <param name="plan">The scalar plan whose factors and twiddles drive the passes.</param>
        /// <param name="c">The lanes' data, <c>plan.Length</c> elements.</param>
        /// <param name="ch">Scratch of <c>plan.Length</c> elements.</param>
        /// <param name="fct">The normalization factor applied at the end (<c>1</c> skips the multiply, as pocketfft).</param>
        /// <param name="fwd">The direction.</param>
        /// <param name="resultMayStayInScratch">
        ///     True lets an odd number of passes leave the result in <paramref name="ch"/> (scaled there) instead of
        ///     copying it back into <paramref name="c"/> as pocketfft does: the copy only moves bits, so the values are
        ///     the same, and a caller that reads the result right away (the driver's one-group-at-a-time runs) saves a
        ///     sweep of the buffer. False (Bluestein's inner transforms, multi-group sweeps) always ends in
        ///     <paramref name="c"/>.
        /// </param>
        /// <returns>The buffer holding the result: <paramref name="c"/>, or <paramref name="ch"/> when allowed.</returns>
        internal static C* PassAll(ICfftpData<TS> plan, C* c, C* ch, TS fct, bool fwd, bool resultMayStayInScratch = false)
            => fwd ? PassAll<FftForward>(plan, c, ch, fct, resultMayStayInScratch)
                   : PassAll<FftBackward>(plan, c, ch, fct, resultMayStayInScratch);

        /// <summary>
        ///     <see cref="PassAll(ICfftpData{TS}, C*, C*, TS, bool, bool)"/> with the direction as a type: the
        ///     passes it calls are the direction's own compiled copies.
        /// </summary>
        /// <typeparam name="D">The direction (<see cref="FftForward"/> or <see cref="FftBackward"/>).</typeparam>
        /// <param name="plan">The scalar plan whose factors and twiddles drive the passes.</param>
        /// <param name="c">The lanes' data, <c>plan.Length</c> elements.</param>
        /// <param name="ch">Scratch of <c>plan.Length</c> elements.</param>
        /// <param name="fct">The normalization factor applied at the end (<c>1</c> skips the multiply).</param>
        /// <param name="resultMayStayInScratch">True lets an odd number of passes leave the result in
        ///     <paramref name="ch"/>; see the bool overload.</param>
        /// <returns>The buffer holding the result: <paramref name="c"/>, or <paramref name="ch"/> when allowed.</returns>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        internal static C* PassAll<D>(ICfftpData<TS> plan, C* c, C* ch, TS fct, bool resultMayStayInScratch = false)
            where D : struct, IFftDirection
        {
            long length = plan.Length;
            if (length == 1) { c[0] = c[0] * fct; return c; }
            long l1 = 1;
            C* p1 = c, p2 = ch;
            int nf = plan.FactorCount;
            for (int k1 = 0; k1 < nf; ++k1)
            {
                long ip = plan.FactorAt(k1);
                long l2 = ip * l1;
                long ido = length / l2;
                fixed (Tw<TS>* tw = plan.TwiddlesAt(k1), tws = plan.ExtraTwiddlesAt(k1))
                {
                    if (ip == 4) Pass4<D>(ido, l1, p1, p2, tw);
                    else if (ip == 8) Pass8<D>(ido, l1, p1, p2, tw);
                    else if (ip == 2) Pass2<D>(ido, l1, p1, p2, tw);
                    else if (ip == 3) Pass3<D>(ido, l1, p1, p2, tw);
                    else if (ip == 5) Pass5<D>(ido, l1, p1, p2, tw);
                    else if (ip == 7) Pass7<D>(ido, l1, p1, p2, tw);
                    else if (ip == 11) Pass11<D>(ido, l1, p1, p2, tw);
                    else
                    {
                        Passg<D>(ido, ip, l1, p1, p2, tw, tws);
                        { C* t = p1; p1 = p2; p2 = t; }
                    }
                }
                { C* t = p1; p1 = p2; p2 = t; }
                l1 = l2;
            }
            if (p1 != c)
            {
                if (resultMayStayInScratch)
                {
                    // Scale in place where the last pass wrote: p1[i] * fct is the value pocketfft's copy would store.
                    if (fct != TS.One)
                        for (long i = 0; i < length; ++i) p1[i] = p1[i] * fct;
                    return p1;
                }
                if (fct != TS.One)
                    for (long i = 0; i < length; ++i) c[i] = p1[i] * fct;
                else
                    for (long i = 0; i < length; ++i) c[i] = p1[i];
            }
            else if (fct != TS.One)
                for (long i = 0; i < length; ++i) c[i] = c[i] * fct;
            return c;
        }
    }
}
