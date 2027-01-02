using System;
using System.Numerics;
using System.Runtime.CompilerServices;

// =============================================================================
// The batched pocketfft engine, real half: pocketfft's rfftp<T0> passes (pocketfft_hdronly.h lines 1604-2407) run on a
// register of independent lines (Vector<TS>), as pocketfft's general_r2c / general_c2r do with vtype_t<T>. numpy reaches
// them through pocketfft::r2c / c2r whenever one gufunc call covers at least VLEN lines (numpy/fft/_pocketfft_umath.cpp
// rfft_impl / irfft_loop).
//
// The codelets are generated from the scalar engine (PocketFFT.Real.cs, which PocketFFT.Real.Single.cs mirrors
// statement for statement): the index helpers expanded in place, a data value typed Vector<TS> instead of double, a
// twiddle or codelet constant typed TS (K(<the same literal>)), the one data negation spelled FftLanes.Neg, and the
// integer literals that scale data spelled K(2.0) / K(-2.0) (the scalar engine's implicit int -> double conversion).
// Every floating-point expression keeps the scalar engine's operands and grouping, so a batch gives every line the
// scalar engine's bits.
//
// Hoist note: the fixed-radix codelets address their rows through pointers set once per k block (ccM / chM, row M of
// the input / output block; waM, twiddle row M) instead of spelling `i + ido * (k + l1 * M)` at every access. RyuJIT
// recomputes such an index (lea, imul, add, shl, add) at every load and store once the codelet's register pressure stops
// its loop-invariant hoisting - as many integer instructions as the floating-point work. The pointers change no
// floating-point expression. (The generic radfg / radbg passes keep the spelled-out form; they serve only radices
// above 5.)
// =============================================================================

namespace NumSharp.Fourier
{
    /// <summary>
    ///     What the batched real passes need from a scalar <see cref="Rfftp"/> / <see cref="RfftpF"/> plan: its factors
    ///     and twiddles, shared rather than recomputed so both engines run on the very same constants.
    /// </summary>
    /// <typeparam name="TS">The precision.</typeparam>
    internal interface IRfftpData<TS> where TS : unmanaged
    {
        /// <summary>The transform length.</summary>
        long Length { get; }

        /// <summary>How many radix passes the plan runs.</summary>
        int FactorCount { get; }

        /// <summary>The radix of pass <paramref name="k"/>.</summary>
        /// <param name="k">The pass index, 0-based in factorization order.</param>
        /// <returns>The factor <c>ip</c>.</returns>
        long FactorAt(int k);

        /// <summary>Pass <paramref name="k"/>'s interleaved twiddles, <c>(ip - 1) * (ido - 1)</c> scalars.</summary>
        /// <param name="k">The pass index.</param>
        /// <returns>The twiddles; empty for the plan's last factor, which needs none.</returns>
        ReadOnlySpan<TS> TwiddlesAt(int k);

        /// <summary>Pass <paramref name="k"/>'s <c>2 * ip</c> extra twiddles of the generic pass (radix above 5).</summary>
        /// <param name="k">The pass index.</param>
        /// <returns>The extra twiddles, or empty for a hard-coded radix.</returns>
        ReadOnlySpan<TS> ExtraTwiddlesAt(int k);
    }

    internal static unsafe partial class FftBatch<TS>
    {
        /// <summary>
        ///     pocketfft's real <c>MULPM</c> with twiddle operands: <c>a = c*e + d*f</c>, <c>b = c*f - d*e</c>, i.e.
        ///     <c>(a + ib) = conj(c + id) * (e + if)</c> for a shared twiddle <c>(c, d)</c> and lane data <c>(e, f)</c>.
        /// </summary>
        /// <param name="a">The real part of the product.</param>
        /// <param name="b">The imaginary part of the product.</param>
        /// <param name="c">The twiddle's real part.</param>
        /// <param name="d">The twiddle's imaginary part.</param>
        /// <param name="e">The data's real parts.</param>
        /// <param name="f">The data's imaginary parts.</param>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void MULPM(out Vector<TS> a, out Vector<TS> b, TS c, TS d, Vector<TS> e, Vector<TS> f)
        {
            // Broadcast each twiddle component once (written as `c * e` the JIT re-reads and re-broadcasts the scalar at
            // every use); a vector-by-broadcast product is the scalar product in every lane.
            Vector<TS> vc = new Vector<TS>(c), vd = new Vector<TS>(d);
            a = vc * e + vd * f;
            b = vc * f - vd * e;
        }

        /// <summary>
        ///     pocketfft's real <c>MULPM</c> with data operands and shared constants (radb5's use):
        ///     <c>a = c*e + d*f</c>, <c>b = c*f - d*e</c>.
        /// </summary>
        /// <param name="a">The first result.</param>
        /// <param name="b">The second result.</param>
        /// <param name="c">The first lane operand.</param>
        /// <param name="d">The second lane operand.</param>
        /// <param name="e">The first shared constant.</param>
        /// <param name="f">The second shared constant.</param>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void MULPM(out Vector<TS> a, out Vector<TS> b, Vector<TS> c, Vector<TS> d, TS e, TS f)
        {
            // As above: each shared constant broadcast once.
            Vector<TS> ve = new Vector<TS>(e), vf = new Vector<TS>(f);
            a = c * ve + d * vf;
            b = c * vf - d * ve;
        }

        /// <summary>pocketfft's <c>REARRANGE</c>: <c>(rx, ix, ry, iy) = (rx + ry, ix + iy, ix - iy, ry - rx)</c>.</summary>
        /// <param name="rx">First real part, becomes <c>rx + ry</c>.</param>
        /// <param name="ix">First imaginary part, becomes <c>ix + iy</c>.</param>
        /// <param name="ry">Second real part, becomes <c>ix - iy</c>.</param>
        /// <param name="iy">Second imaginary part, becomes <c>ry - rx</c>.</param>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void Rearrange(ref Vector<TS> rx, ref Vector<TS> ix, ref Vector<TS> ry, ref Vector<TS> iy)
        {
            Vector<TS> t1 = rx + ry, t2 = ry - rx, t3 = ix + iy, t4 = ix - iy;
            rx = t1; ix = t3; ry = t4; iy = t2;
        }

        // ================================ forward (r2hc) codelets ================================
        //
        // Each RadfN / RadbN is the scalar engine's codelet on a batch: element `x` of the scalar engine's buffers is
        // lane register `x` here, the twiddles stay scalars shared by every lane.

        /// <summary>pocketfft's <c>radf2</c> (forward real radix-2 pass) on a batch: reads <paramref name="cc"/>, writes <paramref name="ch"/>.</summary>
        /// <param name="ido">Elements per block.</param>
        /// <param name="l1">Blocks.</param>
        /// <param name="cc">Input.</param>
        /// <param name="ch">Output.</param>
        /// <param name="wa">The pass's interleaved twiddles (null for the plan's last factor, whose
        ///     <c>ido</c> is 1), shared by every lane.</param>
        private static void Radf2(long ido, long l1, Vector<TS>* cc, Vector<TS>* ch, TS* wa)
        {
            long hstride = ido * l1;
            TS* wa0 = wa + 0 * (ido - 1);

            if (ido == 1)
            {
                // One element per block (ido == 1): only this element-0 loop runs. Input row M of block k is cc[k +
                // l1*M] and output row M is ch[2k + M], so one input pointer steps by 1 and one output pointer by 2,
                // the other rows at fixed offsets, instead of 4 row pointers rebuilt from ido per element. The
                // statements are the loop's below (element ido-1 is element 0).
                Vector<TS>* src = cc, dst = ch;
                for (long k = 0; k < l1; ++k, src += 1, dst += 2)
                {
                    dst[0] = src[0] + src[1 * l1];
                    dst[1] = src[0] - src[1 * l1];
                }
                return;
            }

            for (long k = 0; k < l1; k++)
            {
                // Row pointers of this k block (see hoist note in the file header).
                Vector<TS>* cc0 = cc + ido * k + 0 * hstride;
                Vector<TS>* cc1 = cc + ido * k + 1 * hstride;
                Vector<TS>* ch0 = ch + ido * (2 * k + 0);
                Vector<TS>* ch1 = ch + ido * (2 * k + 1);
                ch0[0] = cc0[0] + cc1[0];
                ch1[ido - 1] = cc0[0] - cc1[0];
            }
            if ((ido & 1) == 0)
                for (long k = 0; k < l1; k++)
                {
                    // Row pointers of this k block (see hoist note in the file header).
                    Vector<TS>* cc0 = cc + ido * k + 0 * hstride;
                    Vector<TS>* cc1 = cc + ido * k + 1 * hstride;
                    Vector<TS>* ch0 = ch + ido * (2 * k + 0);
                    Vector<TS>* ch1 = ch + ido * (2 * k + 1);
                    ch1[0] = FftLanes<TS>.Neg(cc1[ido - 1]);
                    ch0[ido - 1] = cc0[ido - 1];
                }
            if (ido <= 2) return;
            for (long k = 0; k < l1; k++)
            {
                // Row pointers of this k block (see hoist note in the file header).
                Vector<TS>* cc0 = cc + ido * k + 0 * hstride;
                Vector<TS>* cc1 = cc + ido * k + 1 * hstride;
                Vector<TS>* ch0 = ch + ido * (2 * k + 0);
                Vector<TS>* ch1 = ch + ido * (2 * k + 1);
                for (long i = 2; i < ido; i += 2)
                {
                    long ic = ido - i;
                    MULPM(out Vector<TS> tr2, out Vector<TS> ti2, wa0[i - 2], wa0[i - 1], cc1[i - 1], cc1[i]);
                    ch0[i - 1] = cc0[i - 1] + tr2;
                    ch1[ic - 1] = cc0[i - 1] - tr2;
                    ch0[i] = ti2 + cc0[i];
                    ch1[ic] = ti2 - cc0[i];
                }
            }
        }

        /// <summary>pocketfft's <c>radf3</c> (forward real radix-3 pass) on a batch: reads <paramref name="cc"/>, writes <paramref name="ch"/>.</summary>
        /// <param name="ido">Elements per block.</param>
        /// <param name="l1">Blocks.</param>
        /// <param name="cc">Input.</param>
        /// <param name="ch">Output.</param>
        /// <param name="wa">The pass's interleaved twiddles (null for the plan's last factor, whose
        ///     <c>ido</c> is 1), shared by every lane.</param>
        private static void Radf3(long ido, long l1, Vector<TS>* cc, Vector<TS>* ch, TS* wa)
        {
            long hstride = ido * l1;
            TS* wa0 = wa + 0 * (ido - 1);
            TS* wa1 = wa + 1 * (ido - 1);
            TS taur = K(-0.5), taui = K(0.8660254037844386467637231707529362);

            if (ido == 1)
            {
                // One element per block (ido == 1): only this element-0 loop runs. Input row M of block k is cc[k +
                // l1*M] and output row M is ch[3k + M], so one input pointer steps by 1 and one output pointer by 3,
                // the other rows at fixed offsets, instead of 6 row pointers rebuilt from ido per element. The
                // statements are the loop's below (element ido-1 is element 0).
                Vector<TS>* src = cc, dst = ch;
                for (long k = 0; k < l1; ++k, src += 1, dst += 3)
                {
                    Vector<TS> cr2 = src[1 * l1] + src[2 * l1];
                    dst[0] = src[0] + cr2;
                    dst[2] = taui * (src[2 * l1] - src[1 * l1]);
                    dst[1] = src[0] + taur * cr2;
                }
                return;
            }

            for (long k = 0; k < l1; k++)
            {
                // Row pointers of this k block (see hoist note in the file header).
                Vector<TS>* cc0 = cc + ido * k + 0 * hstride;
                Vector<TS>* cc1 = cc + ido * k + 1 * hstride;
                Vector<TS>* cc2 = cc + ido * k + 2 * hstride;
                Vector<TS>* ch0 = ch + ido * (3 * k + 0);
                Vector<TS>* ch1 = ch + ido * (3 * k + 1);
                Vector<TS>* ch2 = ch + ido * (3 * k + 2);
                Vector<TS> cr2 = cc1[0] + cc2[0];
                ch0[0] = cc0[0] + cr2;
                ch2[0] = taui * (cc2[0] - cc1[0]);
                ch1[ido - 1] = cc0[0] + taur * cr2;
            }
            if (ido == 1) return;
            for (long k = 0; k < l1; k++)
            {
                // Row pointers of this k block (see hoist note in the file header).
                Vector<TS>* cc0 = cc + ido * k + 0 * hstride;
                Vector<TS>* cc1 = cc + ido * k + 1 * hstride;
                Vector<TS>* cc2 = cc + ido * k + 2 * hstride;
                Vector<TS>* ch0 = ch + ido * (3 * k + 0);
                Vector<TS>* ch1 = ch + ido * (3 * k + 1);
                Vector<TS>* ch2 = ch + ido * (3 * k + 2);
                for (long i = 2; i < ido; i += 2)
                {
                    long ic = ido - i;
                    MULPM(out Vector<TS> dr2, out Vector<TS> di2, wa0[i - 2], wa0[i - 1], cc1[i - 1], cc1[i]);
                    MULPM(out Vector<TS> dr3, out Vector<TS> di3, wa1[i - 2], wa1[i - 1], cc2[i - 1], cc2[i]);
                    Rearrange(ref dr2, ref di2, ref dr3, ref di3);
                    ch0[i - 1] = cc0[i - 1] + dr2;
                    ch0[i] = cc0[i] + di2;
                    Vector<TS> tr2 = cc0[i - 1] + taur * dr2;
                    Vector<TS> ti2 = cc0[i] + taur * di2;
                    Vector<TS> tr3 = taui * dr3;
                    Vector<TS> ti3 = taui * di3;
                    ch2[i - 1] = tr2 + tr3;
                    ch1[ic - 1] = tr2 - tr3;
                    ch2[i] = ti3 + ti2;
                    ch1[ic] = ti3 - ti2;
                }
            }
        }

        /// <summary>pocketfft's <c>radf4</c> (forward real radix-4 pass) on a batch: reads <paramref name="cc"/>, writes <paramref name="ch"/>.</summary>
        /// <param name="ido">Elements per block.</param>
        /// <param name="l1">Blocks.</param>
        /// <param name="cc">Input.</param>
        /// <param name="ch">Output.</param>
        /// <param name="wa">The pass's interleaved twiddles (null for the plan's last factor, whose
        ///     <c>ido</c> is 1), shared by every lane.</param>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static void Radf4(long ido, long l1, Vector<TS>* cc, Vector<TS>* ch, TS* wa)
        {
            long hstride = ido * l1;
            TS* wa0 = wa + 0 * (ido - 1);
            TS* wa1 = wa + 1 * (ido - 1);
            TS* wa2 = wa + 2 * (ido - 1);
            TS hsqt2 = K(0.707106781186547524400844362104849);

            if (ido == 1)
            {
                // One element per block (ido == 1): only this element-0 loop runs. Input row M of block k is cc[k +
                // l1*M] and output row M is ch[4k + M], so one input pointer steps by 1 and one output pointer by 4,
                // the other rows at fixed offsets, instead of 8 row pointers rebuilt from ido per element. The
                // statements are the loop's below (element ido-1 is element 0).
                Vector<TS>* src = cc, dst = ch;
                for (long k = 0; k < l1; ++k, src += 1, dst += 4)
                {
                    Vector<TS> tr1 = src[3 * l1] + src[1 * l1];
                    dst[2] = src[3 * l1] - src[1 * l1];
                    Vector<TS> tr2 = src[0] + src[2 * l1];
                    dst[1] = src[0] - src[2 * l1];
                    dst[0] = tr2 + tr1;
                    dst[3] = tr2 - tr1;
                }
                return;
            }

            for (long k = 0; k < l1; k++)
            {
                // Row pointers of this k block (see hoist note in the file header).
                Vector<TS>* cc0 = cc + ido * k + 0 * hstride;
                Vector<TS>* cc1 = cc + ido * k + 1 * hstride;
                Vector<TS>* cc2 = cc + ido * k + 2 * hstride;
                Vector<TS>* cc3 = cc + ido * k + 3 * hstride;
                Vector<TS>* ch0 = ch + ido * (4 * k + 0);
                Vector<TS>* ch1 = ch + ido * (4 * k + 1);
                Vector<TS>* ch2 = ch + ido * (4 * k + 2);
                Vector<TS>* ch3 = ch + ido * (4 * k + 3);
                Vector<TS> tr1 = cc3[0] + cc1[0];
                ch2[0] = cc3[0] - cc1[0];
                Vector<TS> tr2 = cc0[0] + cc2[0];
                ch1[ido - 1] = cc0[0] - cc2[0];
                ch0[0] = tr2 + tr1;
                ch3[ido - 1] = tr2 - tr1;
            }
            if ((ido & 1) == 0)
                for (long k = 0; k < l1; k++)
                {
                    // Row pointers of this k block (see hoist note in the file header).
                    Vector<TS>* cc0 = cc + ido * k + 0 * hstride;
                    Vector<TS>* cc1 = cc + ido * k + 1 * hstride;
                    Vector<TS>* cc2 = cc + ido * k + 2 * hstride;
                    Vector<TS>* cc3 = cc + ido * k + 3 * hstride;
                    Vector<TS>* ch0 = ch + ido * (4 * k + 0);
                    Vector<TS>* ch1 = ch + ido * (4 * k + 1);
                    Vector<TS>* ch2 = ch + ido * (4 * k + 2);
                    Vector<TS>* ch3 = ch + ido * (4 * k + 3);
                    Vector<TS> ti1 = -hsqt2 * (cc1[ido - 1] + cc3[ido - 1]);
                    Vector<TS> tr1 = hsqt2 * (cc1[ido - 1] - cc3[ido - 1]);
                    ch0[ido - 1] = cc0[ido - 1] + tr1;
                    ch2[ido - 1] = cc0[ido - 1] - tr1;
                    ch3[0] = ti1 + cc2[ido - 1];
                    ch1[0] = ti1 - cc2[ido - 1];
                }
            if (ido <= 2) return;
            for (long k = 0; k < l1; k++)
            {
                // Row pointers of this k block (see hoist note in the file header).
                Vector<TS>* cc0 = cc + ido * k + 0 * hstride;
                Vector<TS>* cc1 = cc + ido * k + 1 * hstride;
                Vector<TS>* cc2 = cc + ido * k + 2 * hstride;
                Vector<TS>* cc3 = cc + ido * k + 3 * hstride;
                Vector<TS>* ch0 = ch + ido * (4 * k + 0);
                Vector<TS>* ch1 = ch + ido * (4 * k + 1);
                Vector<TS>* ch2 = ch + ido * (4 * k + 2);
                Vector<TS>* ch3 = ch + ido * (4 * k + 3);
                for (long i = 2; i < ido; i += 2)
                {
                    long ic = ido - i;
                    MULPM(out Vector<TS> cr2, out Vector<TS> ci2, wa0[i - 2], wa0[i - 1], cc1[i - 1], cc1[i]);
                    MULPM(out Vector<TS> cr3, out Vector<TS> ci3, wa1[i - 2], wa1[i - 1], cc2[i - 1], cc2[i]);
                    MULPM(out Vector<TS> cr4, out Vector<TS> ci4, wa2[i - 2], wa2[i - 1], cc3[i - 1], cc3[i]);
                    Vector<TS> tr1 = cr4 + cr2, tr4 = cr4 - cr2;
                    Vector<TS> ti1 = ci2 + ci4, ti4 = ci2 - ci4;
                    Vector<TS> tr2 = cc0[i - 1] + cr3, tr3 = cc0[i - 1] - cr3;
                    Vector<TS> ti2 = cc0[i] + ci3, ti3 = cc0[i] - ci3;
                    ch0[i - 1] = tr2 + tr1;
                    ch3[ic - 1] = tr2 - tr1;
                    ch0[i] = ti1 + ti2;
                    ch3[ic] = ti1 - ti2;
                    ch2[i - 1] = tr3 + ti4;
                    ch1[ic - 1] = tr3 - ti4;
                    ch2[i] = tr4 + ti3;
                    ch1[ic] = tr4 - ti3;
                }
            }
        }

        /// <summary>pocketfft's <c>radf5</c> (forward real radix-5 pass) on a batch: reads <paramref name="cc"/>, writes <paramref name="ch"/>.</summary>
        /// <param name="ido">Elements per block.</param>
        /// <param name="l1">Blocks.</param>
        /// <param name="cc">Input.</param>
        /// <param name="ch">Output.</param>
        /// <param name="wa">The pass's interleaved twiddles (null for the plan's last factor, whose
        ///     <c>ido</c> is 1), shared by every lane.</param>
        private static void Radf5(long ido, long l1, Vector<TS>* cc, Vector<TS>* ch, TS* wa)
        {
            long hstride = ido * l1;
            TS* wa0 = wa + 0 * (ido - 1);
            TS* wa1 = wa + 1 * (ido - 1);
            TS* wa2 = wa + 2 * (ido - 1);
            TS* wa3 = wa + 3 * (ido - 1);
            TS tr11 = K(0.3090169943749474241022934171828191), ti11 = K(0.9510565162951535721164393333793821),
                         tr12 = K(-0.8090169943749474241022934171828191), ti12 = K(0.5877852522924731291687059546390728);

            if (ido == 1)
            {
                // One element per block (ido == 1): only this element-0 loop runs. Input row M of block k is cc[k +
                // l1*M] and output row M is ch[5k + M], so one input pointer steps by 1 and one output pointer by 5,
                // the other rows at fixed offsets, instead of 10 row pointers rebuilt from ido per element. The
                // statements are the loop's below (element ido-1 is element 0).
                Vector<TS>* src = cc, dst = ch;
                for (long k = 0; k < l1; ++k, src += 1, dst += 5)
                {
                    Vector<TS> cr2 = src[4 * l1] + src[1 * l1], ci5 = src[4 * l1] - src[1 * l1];
                    Vector<TS> cr3 = src[3 * l1] + src[2 * l1], ci4 = src[3 * l1] - src[2 * l1];
                    dst[0] = src[0] + cr2 + cr3;
                    dst[1] = src[0] + tr11 * cr2 + tr12 * cr3;
                    dst[2] = ti11 * ci5 + ti12 * ci4;
                    dst[3] = src[0] + tr12 * cr2 + tr11 * cr3;
                    dst[4] = ti12 * ci5 - ti11 * ci4;
                }
                return;
            }

            for (long k = 0; k < l1; k++)
            {
                // Row pointers of this k block (see hoist note in the file header).
                Vector<TS>* cc0 = cc + ido * k + 0 * hstride;
                Vector<TS>* cc1 = cc + ido * k + 1 * hstride;
                Vector<TS>* cc2 = cc + ido * k + 2 * hstride;
                Vector<TS>* cc3 = cc + ido * k + 3 * hstride;
                Vector<TS>* cc4 = cc + ido * k + 4 * hstride;
                Vector<TS>* ch0 = ch + ido * (5 * k + 0);
                Vector<TS>* ch1 = ch + ido * (5 * k + 1);
                Vector<TS>* ch2 = ch + ido * (5 * k + 2);
                Vector<TS>* ch3 = ch + ido * (5 * k + 3);
                Vector<TS>* ch4 = ch + ido * (5 * k + 4);
                Vector<TS> cr2 = cc4[0] + cc1[0], ci5 = cc4[0] - cc1[0];
                Vector<TS> cr3 = cc3[0] + cc2[0], ci4 = cc3[0] - cc2[0];
                ch0[0] = cc0[0] + cr2 + cr3;
                ch1[ido - 1] = cc0[0] + tr11 * cr2 + tr12 * cr3;
                ch2[0] = ti11 * ci5 + ti12 * ci4;
                ch3[ido - 1] = cc0[0] + tr12 * cr2 + tr11 * cr3;
                ch4[0] = ti12 * ci5 - ti11 * ci4;
            }
            if (ido == 1) return;
            for (long k = 0; k < l1; ++k)
            {
                // Row pointers of this k block (see hoist note in the file header).
                Vector<TS>* cc0 = cc + ido * k + 0 * hstride;
                Vector<TS>* cc1 = cc + ido * k + 1 * hstride;
                Vector<TS>* cc2 = cc + ido * k + 2 * hstride;
                Vector<TS>* cc3 = cc + ido * k + 3 * hstride;
                Vector<TS>* cc4 = cc + ido * k + 4 * hstride;
                Vector<TS>* ch0 = ch + ido * (5 * k + 0);
                Vector<TS>* ch1 = ch + ido * (5 * k + 1);
                Vector<TS>* ch2 = ch + ido * (5 * k + 2);
                Vector<TS>* ch3 = ch + ido * (5 * k + 3);
                Vector<TS>* ch4 = ch + ido * (5 * k + 4);
                for (long i = 2, ic = ido - 2; i < ido; i += 2, ic -= 2)
                {
                    MULPM(out Vector<TS> dr2, out Vector<TS> di2, wa0[i - 2], wa0[i - 1], cc1[i - 1], cc1[i]);
                    MULPM(out Vector<TS> dr3, out Vector<TS> di3, wa1[i - 2], wa1[i - 1], cc2[i - 1], cc2[i]);
                    MULPM(out Vector<TS> dr4, out Vector<TS> di4, wa2[i - 2], wa2[i - 1], cc3[i - 1], cc3[i]);
                    MULPM(out Vector<TS> dr5, out Vector<TS> di5, wa3[i - 2], wa3[i - 1], cc4[i - 1], cc4[i]);
                    Rearrange(ref dr2, ref di2, ref dr5, ref di5);
                    Rearrange(ref dr3, ref di3, ref dr4, ref di4);
                    ch0[i - 1] = cc0[i - 1] + dr2 + dr3;
                    ch0[i] = cc0[i] + di2 + di3;
                    Vector<TS> tr2 = cc0[i - 1] + tr11 * dr2 + tr12 * dr3;
                    Vector<TS> ti2 = cc0[i] + tr11 * di2 + tr12 * di3;
                    Vector<TS> tr3 = cc0[i - 1] + tr12 * dr2 + tr11 * dr3;
                    Vector<TS> ti3 = cc0[i] + tr12 * di2 + tr11 * di3;
                    Vector<TS> tr5 = ti11 * dr5 + ti12 * dr4;
                    Vector<TS> ti5 = ti11 * di5 + ti12 * di4;
                    Vector<TS> tr4 = ti12 * dr5 - ti11 * dr4;
                    Vector<TS> ti4 = ti12 * di5 - ti11 * di4;
                    ch2[i - 1] = tr2 + tr5;
                    ch1[ic - 1] = tr2 - tr5;
                    ch2[i] = ti5 + ti2;
                    ch1[ic] = ti5 - ti2;
                    ch4[i - 1] = tr3 + tr4;
                    ch3[ic - 1] = tr3 - tr4;
                    ch4[i] = ti4 + ti3;
                    ch3[ic] = ti4 - ti3;
                }
            }
        }

        /// <summary>
        ///     pocketfft's <c>radfg</c> (the generic forward real pass, odd radix above 5) on a batch. Like
        ///     the scalar engine it works in both buffers and leaves its result in <paramref name="cc"/>;
        ///     <see cref="RealExec"/> swaps the buffers accordingly.
        /// </summary>
        /// <param name="ido">Elements per block.</param>
        /// <param name="ip">The radix.</param>
        /// <param name="l1">Blocks.</param>
        /// <param name="cc">Input (and, forward, the output).</param>
        /// <param name="ch">Scratch (and, backward, the output).</param>
        /// <param name="wa">The pass's interleaved twiddles, shared by every lane.</param>
        /// <param name="csarr">The <c>2 * ip</c> extra twiddles of the radix.</param>
        private static void Radfg(long ido, long ip, long l1, Vector<TS>* cc, Vector<TS>* ch, TS* wa, TS* csarr)
        {
            long cdim = ip;
            long ipph = (ip + 1) / 2;
            long idl1 = ido * l1;


            // Rows are hoisted to pointers once per (j, k) in the loops below: written with pocketfft's index expressions
            // the JIT recomputed `i + ido * (k + l1 * j)` at every access. Same elements, same operations.
            if (ido > 1)
            {
                for (long j = 1, jc = ip - 1; j < ipph; ++j, --jc)
                {
                    // The (cos, sin) twiddle rows of j and jc: wa[(j - 1) * (ido - 1) + i - 1] = wj[i].
                    TS* wj = wa + (j - 1) * (ido - 1) - 1, wjc = wa + (jc - 1) * (ido - 1) - 1;
                    for (long k = 0; k < l1; ++k)
                    {
                        Vector<TS>* pj = cc + ido * (k + l1 * j), pjc = cc + ido * (k + l1 * jc);   // C1(i, k, j), C1(i, k, jc)
                        for (long i = 1; i <= ido - 2; i += 2)
                        {
                            Vector<TS> t1 = pj[i], t2 = pj[i + 1], t3 = pjc[i], t4 = pjc[i + 1];
                            Vector<TS> wr = new Vector<TS>(wj[i]), wi = new Vector<TS>(wj[i + 1]);
                            Vector<TS> wr2 = new Vector<TS>(wjc[i]), wi2 = new Vector<TS>(wjc[i + 1]);
                            Vector<TS> x1 = wr * t1 + wi * t2,
                                   x2 = wr * t2 - wi * t1,
                                   x3 = wr2 * t3 + wi2 * t4,
                                   x4 = wr2 * t4 - wi2 * t3;
                            pj[i] = x3 + x1;
                            pjc[i + 1] = x3 - x1;
                            pj[i + 1] = x2 + x4;
                            pjc[i] = x2 - x4;
                        }
                    }
                }
            }

            for (long j = 1, jc = ip - 1; j < ipph; ++j, --jc)
                for (long k = 0; k < l1; ++k)
                {
                    // MPINPLACE(C1(0, k, jc), C1(0, k, j)): a = a - b, b = a + b with a's value before the update.
                    Vector<TS>* pa = cc + ido * (k + l1 * jc), pb = cc + ido * (k + l1 * j);
                    Vector<TS> av = *pa, bv = *pb;
                    *pa = av - bv;
                    *pb = av + bv;
                }

            // Output pairs l = 1 .. ipph-1 of every element: pocketfft's l / term loops (RealGenericSums).
            RealGenericSums(cc, ch, ip, idl1, csarr, wrapAtIp: true);
            for (long ik = 0; ik < idl1; ++ik)
                ch[ik] = cc[ik];
            for (long j = 1; j < ipph; ++j)
            {
                Vector<TS>* row = cc + idl1 * j;   // C2(ik, j)
                for (long ik = 0; ik < idl1; ++ik)
                    ch[ik] += row[ik];
            }

            for (long k = 0; k < l1; ++k)
            {
                Vector<TS>* dst = cc + ido * cdim * k, src = ch + ido * k;   // CC(i, 0, k), CH(i, k, 0)
                for (long i = 0; i < ido; ++i)
                    dst[i] = src[i];
            }

            for (long j = 1, jc = ip - 1; j < ipph; ++j, --jc)
            {
                long j2 = 2 * j - 1;
                for (long k = 0; k < l1; ++k)
                {
                    cc[((ido - 1) + ido * ((j2) + cdim * (k)))] = ch[((0) + ido * ((k) + l1 * (j)))];
                    cc[((0) + ido * ((j2 + 1) + cdim * (k)))] = ch[((0) + ido * ((k) + l1 * (jc)))];
                }
            }

            if (ido == 1) return;

            for (long j = 1, jc = ip - 1; j < ipph; ++j, --jc)
            {
                long j2 = 2 * j - 1;
                for (long k = 0; k < l1; ++k)
                {
                    Vector<TS>* hj = ch + ido * (k + l1 * j), hjc = ch + ido * (k + l1 * jc);   // CH(i, k, j), CH(i, k, jc)
                    Vector<TS>* up = cc + ido * (j2 + 1 + cdim * k), down = cc + ido * (j2 + cdim * k);   // CC(i, j2+1, k), CC(ic, j2, k)
                    for (long i = 1, ic = ido - i - 2; i <= ido - 2; i += 2, ic -= 2)
                    {
                        up[i] = hj[i] + hjc[i];
                        down[ic] = hj[i] - hjc[i];
                        up[i + 1] = hj[i + 1] + hjc[i + 1];
                        down[ic + 1] = hjc[i + 1] - hj[i + 1];
                    }
                }
            }
        }

        /// <summary>
        ///     The heart of pocketfft's generic real passes (<c>radfg</c> and <c>radbg</c> share it, with the buffers'
        ///     roles swapped): for every output pair <c>l = 1 .. ipph-1</c> and element <c>ik</c>,
        ///     <c>dst[l] = src[0] + c(2l)·src[1] + c(4l)·src[2] + Σ c·src[j]</c> and
        ///     <c>dst[lc] = s(2l)·src[ip-1] + s(4l)·src[ip-2] + Σ s·src[jc]</c>, the terms summed in pocketfft's groups
        ///     of 4, then 2, then 1, each group added to the running sum - exactly pocketfft's operations per element.
        /// </summary>
        /// <remarks>
        ///     The loop order differs from pocketfft's (term groups outside, elements inside) without changing a bit:
        ///     each element still sees its terms in pocketfft's order, only independent elements trade places. Elements
        ///     run outside the term loop so their sums stay in registers (pocketfft's order loads and stores both sums
        ///     once per term group), and two elements run together so each twiddle broadcast serves both - 4 sums and 4
        ///     twiddles fit the 16 vector registers of x64 and leave room for the products. The twiddle walk comes from
        ///     the radix's <see cref="FftTermIndex"/> table.
        /// </remarks>
        /// <param name="src">The rows read: <c>C2(ik, j) = src[ik + idl1·j]</c> (radfg's <c>cc</c>, radbg's <c>ch</c>).</param>
        /// <param name="dst">The rows written: <c>dst[ik + idl1·l]</c> and <c>dst[ik + idl1·lc]</c> for every pair
        ///     (radfg's <c>ch</c>, radbg's <c>cc</c>); row 0 is not touched.</param>
        /// <param name="ip">The radix (odd).</param>
        /// <param name="idl1">Elements per row: <c>ido · l1</c>.</param>
        /// <param name="csarr">The radix's <c>2·ip</c> extra twiddles (cosine, sine interleaved).</param>
        /// <param name="wrapAtIp">The pass's twiddle-walk wrap: radfg's <c>iang &gt;= ip</c> (true) or radbg's
        ///     <c>iang &gt; ip</c> (false).</param>
        private static void RealGenericSums(Vector<TS>* src, Vector<TS>* dst, long ip, long idl1, TS* csarr, bool wrapAtIp)
        {
            long ipph = (ip + 1) / 2;
            // One l's twiddle pair for every term j >= 3 (seqR / seqI): on the stack up to MaxStackRadix, else in a
            // pinned array - a pass allocates nothing for the radices plans meet in practice.
            TS[] seqHeap = ip <= MaxStackRadix ? null : new TS[2 * ip];
            TS* seqStack = stackalloc TS[ip <= MaxStackRadix ? (int)(2 * ip) : 0];
            // The precomputed term walk of this radix (FftTermIndex), shared and read-only; null past its size limit.
            int[] termTable = ip <= FftTermIndex.MaxRadix ? FftTermIndex.Get(ip, wrapAtIp) : null;
            fixed (TS* seqPinned = seqHeap)
            fixed (int* terms = termTable)
            {
                TS* seqR = seqHeap == null ? seqStack : seqPinned, seqI = seqR + ip;
                for (long l = 1, lc = ip - 1; l < ipph; ++l, --lc)
                {
                    // seqR[j] / seqI[j]: the cosine and sine pocketfft's j loop reads for term j.
                    if (terms != null)
                    {
                        // The walk's indices from the radix's table: independent loads instead of a serial chain.
                        int* row = terms + l * ipph;
                        for (long j = 3; j < ipph; ++j)
                        {
                            long iang = row[j];
                            seqR[j] = csarr[2 * iang]; seqI[j] = csarr[2 * iang + 1];
                        }
                    }
                    else
                        for (long j = 3, iang = 2 * l; j < ipph; ++j)
                        {
                            iang += l;
                            if (wrapAtIp ? iang >= ip : iang > ip) iang -= ip;
                            seqR[j] = csarr[2 * iang]; seqI[j] = csarr[2 * iang + 1];
                        }
                    // This l's four j=0 twiddles, broadcast once for the idl1 elements below.
                    Vector<TS> c2l = new Vector<TS>(csarr[2 * l]), c4l = new Vector<TS>(csarr[4 * l]);
                    Vector<TS> s2l = new Vector<TS>(csarr[2 * l + 1]), s4l = new Vector<TS>(csarr[4 * l + 1]);
                    Vector<TS>* outL = dst + idl1 * l, outLc = dst + idl1 * lc;
                    long ik = 0;
                    for (; ik + 1 < idl1; ik += 2)
                    {
                        // Elements ik and ik + 1: adjacent in every row, so col[x] and col[x + 1].
                        Vector<TS>* col = src + ik;
                        Vector<TS> a0 = col[0] + c2l * col[idl1] + c4l * col[2 * idl1];
                        Vector<TS> a1 = col[1] + c2l * col[idl1 + 1] + c4l * col[2 * idl1 + 1];
                        Vector<TS> b0 = s2l * col[idl1 * (ip - 1)] + s4l * col[idl1 * (ip - 2)];
                        Vector<TS> b1 = s2l * col[idl1 * (ip - 1) + 1] + s4l * col[idl1 * (ip - 2) + 1];
                        Vector<TS>* pj = col + 3 * idl1, pjc = col + (ip - 3) * idl1;
                        long j = 3;
                        for (; j < ipph - 3; j += 4, pj += 4 * idl1, pjc -= 4 * idl1)
                        {
                            Vector<TS> r1 = new Vector<TS>(seqR[j]), r2 = new Vector<TS>(seqR[j + 1]);
                            Vector<TS> r3 = new Vector<TS>(seqR[j + 2]), r4 = new Vector<TS>(seqR[j + 3]);
                            a0 += r1 * pj[0] + r2 * pj[idl1] + r3 * pj[2 * idl1] + r4 * pj[3 * idl1];
                            a1 += r1 * pj[1] + r2 * pj[idl1 + 1] + r3 * pj[2 * idl1 + 1] + r4 * pj[3 * idl1 + 1];
                            Vector<TS> i1 = new Vector<TS>(seqI[j]), i2 = new Vector<TS>(seqI[j + 1]);
                            Vector<TS> i3 = new Vector<TS>(seqI[j + 2]), i4 = new Vector<TS>(seqI[j + 3]);
                            b0 += i1 * pjc[0] + i2 * pjc[-idl1] + i3 * pjc[-2 * idl1] + i4 * pjc[-3 * idl1];
                            b1 += i1 * pjc[1] + i2 * pjc[1 - idl1] + i3 * pjc[1 - 2 * idl1] + i4 * pjc[1 - 3 * idl1];
                        }
                        for (; j < ipph - 1; j += 2, pj += 2 * idl1, pjc -= 2 * idl1)
                        {
                            Vector<TS> r1 = new Vector<TS>(seqR[j]), r2 = new Vector<TS>(seqR[j + 1]);
                            a0 += r1 * pj[0] + r2 * pj[idl1];
                            a1 += r1 * pj[1] + r2 * pj[idl1 + 1];
                            Vector<TS> i1 = new Vector<TS>(seqI[j]), i2 = new Vector<TS>(seqI[j + 1]);
                            b0 += i1 * pjc[0] + i2 * pjc[-idl1];
                            b1 += i1 * pjc[1] + i2 * pjc[1 - idl1];
                        }
                        for (; j < ipph; ++j, pj += idl1, pjc -= idl1)
                        {
                            Vector<TS> r1 = new Vector<TS>(seqR[j]), i1 = new Vector<TS>(seqI[j]);
                            a0 += r1 * pj[0];
                            a1 += r1 * pj[1];
                            b0 += i1 * pjc[0];
                            b1 += i1 * pjc[1];
                        }
                        outL[ik] = a0; outL[ik + 1] = a1;
                        outLc[ik] = b0; outLc[ik + 1] = b1;
                    }
                    for (; ik < idl1; ++ik)
                    {
                        // An odd idl1's last element alone: the same statements for one element.
                        Vector<TS>* col = src + ik;
                        Vector<TS> a = col[0] + c2l * col[idl1] + c4l * col[2 * idl1];
                        Vector<TS> b = s2l * col[idl1 * (ip - 1)] + s4l * col[idl1 * (ip - 2)];
                        Vector<TS>* pj = col + 3 * idl1, pjc = col + (ip - 3) * idl1;
                        long j = 3;
                        for (; j < ipph - 3; j += 4, pj += 4 * idl1, pjc -= 4 * idl1)
                        {
                            a += new Vector<TS>(seqR[j]) * pj[0] + new Vector<TS>(seqR[j + 1]) * pj[idl1]
                               + new Vector<TS>(seqR[j + 2]) * pj[2 * idl1] + new Vector<TS>(seqR[j + 3]) * pj[3 * idl1];
                            b += new Vector<TS>(seqI[j]) * pjc[0] + new Vector<TS>(seqI[j + 1]) * pjc[-idl1]
                               + new Vector<TS>(seqI[j + 2]) * pjc[-2 * idl1] + new Vector<TS>(seqI[j + 3]) * pjc[-3 * idl1];
                        }
                        for (; j < ipph - 1; j += 2, pj += 2 * idl1, pjc -= 2 * idl1)
                        {
                            a += new Vector<TS>(seqR[j]) * pj[0] + new Vector<TS>(seqR[j + 1]) * pj[idl1];
                            b += new Vector<TS>(seqI[j]) * pjc[0] + new Vector<TS>(seqI[j + 1]) * pjc[-idl1];
                        }
                        for (; j < ipph; ++j, pj += idl1, pjc -= idl1)
                        {
                            a += new Vector<TS>(seqR[j]) * pj[0];
                            b += new Vector<TS>(seqI[j]) * pjc[0];
                        }
                        outL[ik] = a;
                        outLc[ik] = b;
                    }
                }
            }
        }

        // ================================ backward (hc2r) codelets ================================

        /// <summary>pocketfft's <c>radb2</c> (backward real radix-2 pass) on a batch: reads <paramref name="cc"/>, writes <paramref name="ch"/>.</summary>
        /// <param name="ido">Elements per block.</param>
        /// <param name="l1">Blocks.</param>
        /// <param name="cc">Input.</param>
        /// <param name="ch">Output.</param>
        /// <param name="wa">The pass's interleaved twiddles (null for the plan's last factor, whose
        ///     <c>ido</c> is 1), shared by every lane.</param>
        private static void Radb2(long ido, long l1, Vector<TS>* cc, Vector<TS>* ch, TS* wa)
        {
            long hstride = ido * l1;
            TS* wa0 = wa + 0 * (ido - 1);

            if (ido == 1)
            {
                // One element per block (ido == 1): only this element-0 loop runs. Input row M of block k is cc[2k + M]
                // and output row M is ch[k + l1*M], so one input pointer steps by 2 and one output pointer by 1, the
                // other rows at fixed offsets, instead of 4 row pointers rebuilt from ido per element. The statements
                // are the loop's below (element ido-1 is element 0).
                Vector<TS>* src = cc, dst = ch;
                for (long k = 0; k < l1; ++k, src += 2, dst += 1)
                {
                    dst[0] = src[0] + src[1];
                    dst[1 * l1] = src[0] - src[1];
                }
                return;
            }

            for (long k = 0; k < l1; k++)
            {
                // Row pointers of this k block (see hoist note in the file header).
                Vector<TS>* cc0 = cc + ido * (2 * k + 0);
                Vector<TS>* cc1 = cc + ido * (2 * k + 1);
                Vector<TS>* ch0 = ch + ido * k + 0 * hstride;
                Vector<TS>* ch1 = ch + ido * k + 1 * hstride;
                ch0[0] = cc0[0] + cc1[ido - 1];
                ch1[0] = cc0[0] - cc1[ido - 1];
            }
            if ((ido & 1) == 0)
                for (long k = 0; k < l1; k++)
                {
                    // Row pointers of this k block (see hoist note in the file header).
                    Vector<TS>* cc0 = cc + ido * (2 * k + 0);
                    Vector<TS>* cc1 = cc + ido * (2 * k + 1);
                    Vector<TS>* ch0 = ch + ido * k + 0 * hstride;
                    Vector<TS>* ch1 = ch + ido * k + 1 * hstride;
                    ch0[ido - 1] = K(2.0) * cc0[ido - 1];
                    ch1[ido - 1] = K(-2.0) * cc1[0];
                }
            if (ido <= 2) return;
            for (long k = 0; k < l1; ++k)
            {
                // Row pointers of this k block (see hoist note in the file header).
                Vector<TS>* cc0 = cc + ido * (2 * k + 0);
                Vector<TS>* cc1 = cc + ido * (2 * k + 1);
                Vector<TS>* ch0 = ch + ido * k + 0 * hstride;
                Vector<TS>* ch1 = ch + ido * k + 1 * hstride;
                for (long i = 2; i < ido; i += 2)
                {
                    long ic = ido - i;
                    ch0[i - 1] = cc0[i - 1] + cc1[ic - 1];
                    Vector<TS> tr2 = cc0[i - 1] - cc1[ic - 1];
                    Vector<TS> ti2 = cc0[i] + cc1[ic];
                    ch0[i] = cc0[i] - cc1[ic];
                    MULPM(out Vector<TS> m1, out Vector<TS> m2, wa0[i - 2], wa0[i - 1], ti2, tr2);
                    ch1[i] = m1;
                    ch1[i - 1] = m2;
                }
            }
        }

        /// <summary>pocketfft's <c>radb3</c> (backward real radix-3 pass) on a batch: reads <paramref name="cc"/>, writes <paramref name="ch"/>.</summary>
        /// <param name="ido">Elements per block.</param>
        /// <param name="l1">Blocks.</param>
        /// <param name="cc">Input.</param>
        /// <param name="ch">Output.</param>
        /// <param name="wa">The pass's interleaved twiddles (null for the plan's last factor, whose
        ///     <c>ido</c> is 1), shared by every lane.</param>
        private static void Radb3(long ido, long l1, Vector<TS>* cc, Vector<TS>* ch, TS* wa)
        {
            long hstride = ido * l1;
            TS* wa0 = wa + 0 * (ido - 1);
            TS* wa1 = wa + 1 * (ido - 1);
            TS taur = K(-0.5), taui = K(0.8660254037844386467637231707529362);

            if (ido == 1)
            {
                // One element per block (ido == 1): only this element-0 loop runs. Input row M of block k is cc[3k + M]
                // and output row M is ch[k + l1*M], so one input pointer steps by 3 and one output pointer by 1, the
                // other rows at fixed offsets, instead of 6 row pointers rebuilt from ido per element. The statements
                // are the loop's below (element ido-1 is element 0).
                Vector<TS>* src = cc, dst = ch;
                for (long k = 0; k < l1; ++k, src += 3, dst += 1)
                {
                    Vector<TS> tr2 = K(2.0) * src[1];
                    Vector<TS> cr2 = src[0] + taur * tr2;
                    dst[0] = src[0] + tr2;
                    Vector<TS> ci3 = K(2.0) * taui * src[2];
                    dst[2 * l1] = cr2 + ci3;
                    dst[1 * l1] = cr2 - ci3;
                }
                return;
            }

            for (long k = 0; k < l1; k++)
            {
                // Row pointers of this k block (see hoist note in the file header).
                Vector<TS>* cc0 = cc + ido * (3 * k + 0);
                Vector<TS>* cc1 = cc + ido * (3 * k + 1);
                Vector<TS>* cc2 = cc + ido * (3 * k + 2);
                Vector<TS>* ch0 = ch + ido * k + 0 * hstride;
                Vector<TS>* ch1 = ch + ido * k + 1 * hstride;
                Vector<TS>* ch2 = ch + ido * k + 2 * hstride;
                Vector<TS> tr2 = K(2.0) * cc1[ido - 1];
                Vector<TS> cr2 = cc0[0] + taur * tr2;
                ch0[0] = cc0[0] + tr2;
                Vector<TS> ci3 = K(2.0) * taui * cc2[0];
                ch2[0] = cr2 + ci3;
                ch1[0] = cr2 - ci3;
            }
            if (ido == 1) return;
            for (long k = 0; k < l1; k++)
            {
                // Row pointers of this k block (see hoist note in the file header).
                Vector<TS>* cc0 = cc + ido * (3 * k + 0);
                Vector<TS>* cc1 = cc + ido * (3 * k + 1);
                Vector<TS>* cc2 = cc + ido * (3 * k + 2);
                Vector<TS>* ch0 = ch + ido * k + 0 * hstride;
                Vector<TS>* ch1 = ch + ido * k + 1 * hstride;
                Vector<TS>* ch2 = ch + ido * k + 2 * hstride;
                for (long i = 2, ic = ido - 2; i < ido; i += 2, ic -= 2)
                {
                    Vector<TS> tr2 = cc2[i - 1] + cc1[ic - 1];
                    Vector<TS> ti2 = cc2[i] - cc1[ic];
                    Vector<TS> cr2 = cc0[i - 1] + taur * tr2;
                    Vector<TS> ci2 = cc0[i] + taur * ti2;
                    ch0[i - 1] = cc0[i - 1] + tr2;
                    ch0[i] = cc0[i] + ti2;
                    Vector<TS> cr3 = taui * (cc2[i - 1] - cc1[ic - 1]);
                    Vector<TS> ci3 = taui * (cc2[i] + cc1[ic]);
                    Vector<TS> dr3 = cr2 + ci3, dr2 = cr2 - ci3;
                    Vector<TS> di2 = ci2 + cr3, di3 = ci2 - cr3;
                    MULPM(out Vector<TS> m1, out Vector<TS> m2, wa0[i - 2], wa0[i - 1], di2, dr2);
                    ch1[i] = m1; ch1[i - 1] = m2;
                    MULPM(out Vector<TS> n1, out Vector<TS> n2, wa1[i - 2], wa1[i - 1], di3, dr3);
                    ch2[i] = n1; ch2[i - 1] = n2;
                }
            }
        }

        /// <summary>pocketfft's <c>radb4</c> (backward real radix-4 pass) on a batch: reads <paramref name="cc"/>, writes <paramref name="ch"/>.</summary>
        /// <param name="ido">Elements per block.</param>
        /// <param name="l1">Blocks.</param>
        /// <param name="cc">Input.</param>
        /// <param name="ch">Output.</param>
        /// <param name="wa">The pass's interleaved twiddles (null for the plan's last factor, whose
        ///     <c>ido</c> is 1), shared by every lane.</param>
        private static void Radb4(long ido, long l1, Vector<TS>* cc, Vector<TS>* ch, TS* wa)
        {
            long hstride = ido * l1;
            TS* wa0 = wa + 0 * (ido - 1);
            TS* wa1 = wa + 1 * (ido - 1);
            TS* wa2 = wa + 2 * (ido - 1);
            TS sqrt2 = K(1.414213562373095048801688724209698);

            if (ido == 1)
            {
                // One element per block (ido == 1): only this element-0 loop runs. Input row M of block k is cc[4k + M]
                // and output row M is ch[k + l1*M], so one input pointer steps by 4 and one output pointer by 1, the
                // other rows at fixed offsets, instead of 8 row pointers rebuilt from ido per element. The statements
                // are the loop's below (element ido-1 is element 0).
                Vector<TS>* src = cc, dst = ch;
                for (long k = 0; k < l1; ++k, src += 4, dst += 1)
                {
                    Vector<TS> tr2 = src[0] + src[3];
                    Vector<TS> tr1 = src[0] - src[3];
                    Vector<TS> tr3 = K(2.0) * src[1];
                    Vector<TS> tr4 = K(2.0) * src[2];
                    dst[0] = tr2 + tr3;
                    dst[2 * l1] = tr2 - tr3;
                    dst[3 * l1] = tr1 + tr4;
                    dst[1 * l1] = tr1 - tr4;
                }
                return;
            }

            for (long k = 0; k < l1; k++)
            {
                // Row pointers of this k block (see hoist note in the file header).
                Vector<TS>* cc0 = cc + ido * (4 * k + 0);
                Vector<TS>* cc1 = cc + ido * (4 * k + 1);
                Vector<TS>* cc2 = cc + ido * (4 * k + 2);
                Vector<TS>* cc3 = cc + ido * (4 * k + 3);
                Vector<TS>* ch0 = ch + ido * k + 0 * hstride;
                Vector<TS>* ch1 = ch + ido * k + 1 * hstride;
                Vector<TS>* ch2 = ch + ido * k + 2 * hstride;
                Vector<TS>* ch3 = ch + ido * k + 3 * hstride;
                Vector<TS> tr2 = cc0[0] + cc3[ido - 1];
                Vector<TS> tr1 = cc0[0] - cc3[ido - 1];
                Vector<TS> tr3 = K(2.0) * cc1[ido - 1];
                Vector<TS> tr4 = K(2.0) * cc2[0];
                ch0[0] = tr2 + tr3;
                ch2[0] = tr2 - tr3;
                ch3[0] = tr1 + tr4;
                ch1[0] = tr1 - tr4;
            }
            if ((ido & 1) == 0)
                for (long k = 0; k < l1; k++)
                {
                    // Row pointers of this k block (see hoist note in the file header).
                    Vector<TS>* cc0 = cc + ido * (4 * k + 0);
                    Vector<TS>* cc1 = cc + ido * (4 * k + 1);
                    Vector<TS>* cc2 = cc + ido * (4 * k + 2);
                    Vector<TS>* cc3 = cc + ido * (4 * k + 3);
                    Vector<TS>* ch0 = ch + ido * k + 0 * hstride;
                    Vector<TS>* ch1 = ch + ido * k + 1 * hstride;
                    Vector<TS>* ch2 = ch + ido * k + 2 * hstride;
                    Vector<TS>* ch3 = ch + ido * k + 3 * hstride;
                    Vector<TS> ti1 = cc3[0] + cc1[0];
                    Vector<TS> ti2 = cc3[0] - cc1[0];
                    Vector<TS> tr2 = cc0[ido - 1] + cc2[ido - 1];
                    Vector<TS> tr1 = cc0[ido - 1] - cc2[ido - 1];
                    ch0[ido - 1] = tr2 + tr2;
                    ch1[ido - 1] = sqrt2 * (tr1 - ti1);
                    ch2[ido - 1] = ti2 + ti2;
                    ch3[ido - 1] = -sqrt2 * (tr1 + ti1);
                }
            if (ido <= 2) return;
            for (long k = 0; k < l1; ++k)
            {
                // Row pointers of this k block (see hoist note in the file header).
                Vector<TS>* cc0 = cc + ido * (4 * k + 0);
                Vector<TS>* cc1 = cc + ido * (4 * k + 1);
                Vector<TS>* cc2 = cc + ido * (4 * k + 2);
                Vector<TS>* cc3 = cc + ido * (4 * k + 3);
                Vector<TS>* ch0 = ch + ido * k + 0 * hstride;
                Vector<TS>* ch1 = ch + ido * k + 1 * hstride;
                Vector<TS>* ch2 = ch + ido * k + 2 * hstride;
                Vector<TS>* ch3 = ch + ido * k + 3 * hstride;
                for (long i = 2; i < ido; i += 2)
                {
                    long ic = ido - i;
                    Vector<TS> tr2 = cc0[i - 1] + cc3[ic - 1];
                    Vector<TS> tr1 = cc0[i - 1] - cc3[ic - 1];
                    Vector<TS> ti1 = cc0[i] + cc3[ic];
                    Vector<TS> ti2 = cc0[i] - cc3[ic];
                    Vector<TS> tr4 = cc2[i] + cc1[ic];
                    Vector<TS> ti3 = cc2[i] - cc1[ic];
                    Vector<TS> tr3 = cc2[i - 1] + cc1[ic - 1];
                    Vector<TS> ti4 = cc2[i - 1] - cc1[ic - 1];
                    ch0[i - 1] = tr2 + tr3;
                    Vector<TS> cr3 = tr2 - tr3;
                    ch0[i] = ti2 + ti3;
                    Vector<TS> ci3 = ti2 - ti3;
                    Vector<TS> cr4 = tr1 + tr4, cr2 = tr1 - tr4;
                    Vector<TS> ci2 = ti1 + ti4, ci4 = ti1 - ti4;
                    MULPM(out Vector<TS> m1, out Vector<TS> m2, wa0[i - 2], wa0[i - 1], ci2, cr2);
                    ch1[i] = m1; ch1[i - 1] = m2;
                    MULPM(out Vector<TS> n1, out Vector<TS> n2, wa1[i - 2], wa1[i - 1], ci3, cr3);
                    ch2[i] = n1; ch2[i - 1] = n2;
                    MULPM(out Vector<TS> o1, out Vector<TS> o2, wa2[i - 2], wa2[i - 1], ci4, cr4);
                    ch3[i] = o1; ch3[i - 1] = o2;
                }
            }
        }

        /// <summary>pocketfft's <c>radb5</c> (backward real radix-5 pass) on a batch: reads <paramref name="cc"/>, writes <paramref name="ch"/>.</summary>
        /// <param name="ido">Elements per block.</param>
        /// <param name="l1">Blocks.</param>
        /// <param name="cc">Input.</param>
        /// <param name="ch">Output.</param>
        /// <param name="wa">The pass's interleaved twiddles (null for the plan's last factor, whose
        ///     <c>ido</c> is 1), shared by every lane.</param>
        private static void Radb5(long ido, long l1, Vector<TS>* cc, Vector<TS>* ch, TS* wa)
        {
            long hstride = ido * l1;
            TS* wa0 = wa + 0 * (ido - 1);
            TS* wa1 = wa + 1 * (ido - 1);
            TS* wa2 = wa + 2 * (ido - 1);
            TS* wa3 = wa + 3 * (ido - 1);
            TS tr11 = K(0.3090169943749474241022934171828191), ti11 = K(0.9510565162951535721164393333793821),
                         tr12 = K(-0.8090169943749474241022934171828191), ti12 = K(0.5877852522924731291687059546390728);

            if (ido == 1)
            {
                // One element per block (ido == 1): only this element-0 loop runs. Input row M of block k is cc[5k + M]
                // and output row M is ch[k + l1*M], so one input pointer steps by 5 and one output pointer by 1, the
                // other rows at fixed offsets, instead of 10 row pointers rebuilt from ido per element. The statements
                // are the loop's below (element ido-1 is element 0).
                Vector<TS>* src = cc, dst = ch;
                for (long k = 0; k < l1; ++k, src += 5, dst += 1)
                {
                    Vector<TS> ti5 = src[2] + src[2];
                    Vector<TS> ti4 = src[4] + src[4];
                    Vector<TS> tr2 = src[1] + src[1];
                    Vector<TS> tr3 = src[3] + src[3];
                    dst[0] = src[0] + tr2 + tr3;
                    Vector<TS> cr2 = src[0] + tr11 * tr2 + tr12 * tr3;
                    Vector<TS> cr3 = src[0] + tr12 * tr2 + tr11 * tr3;
                    MULPM(out Vector<TS> ci5, out Vector<TS> ci4, ti5, ti4, ti11, ti12);
                    dst[4 * l1] = cr2 + ci5;
                    dst[1 * l1] = cr2 - ci5;
                    dst[3 * l1] = cr3 + ci4;
                    dst[2 * l1] = cr3 - ci4;
                }
                return;
            }

            for (long k = 0; k < l1; k++)
            {
                // Row pointers of this k block (see hoist note in the file header).
                Vector<TS>* cc0 = cc + ido * (5 * k + 0);
                Vector<TS>* cc1 = cc + ido * (5 * k + 1);
                Vector<TS>* cc2 = cc + ido * (5 * k + 2);
                Vector<TS>* cc3 = cc + ido * (5 * k + 3);
                Vector<TS>* cc4 = cc + ido * (5 * k + 4);
                Vector<TS>* ch0 = ch + ido * k + 0 * hstride;
                Vector<TS>* ch1 = ch + ido * k + 1 * hstride;
                Vector<TS>* ch2 = ch + ido * k + 2 * hstride;
                Vector<TS>* ch3 = ch + ido * k + 3 * hstride;
                Vector<TS>* ch4 = ch + ido * k + 4 * hstride;
                Vector<TS> ti5 = cc2[0] + cc2[0];
                Vector<TS> ti4 = cc4[0] + cc4[0];
                Vector<TS> tr2 = cc1[ido - 1] + cc1[ido - 1];
                Vector<TS> tr3 = cc3[ido - 1] + cc3[ido - 1];
                ch0[0] = cc0[0] + tr2 + tr3;
                Vector<TS> cr2 = cc0[0] + tr11 * tr2 + tr12 * tr3;
                Vector<TS> cr3 = cc0[0] + tr12 * tr2 + tr11 * tr3;
                MULPM(out Vector<TS> ci5, out Vector<TS> ci4, ti5, ti4, ti11, ti12);
                ch4[0] = cr2 + ci5;
                ch1[0] = cr2 - ci5;
                ch3[0] = cr3 + ci4;
                ch2[0] = cr3 - ci4;
            }
            if (ido == 1) return;
            for (long k = 0; k < l1; ++k)
            {
                // Row pointers of this k block (see hoist note in the file header).
                Vector<TS>* cc0 = cc + ido * (5 * k + 0);
                Vector<TS>* cc1 = cc + ido * (5 * k + 1);
                Vector<TS>* cc2 = cc + ido * (5 * k + 2);
                Vector<TS>* cc3 = cc + ido * (5 * k + 3);
                Vector<TS>* cc4 = cc + ido * (5 * k + 4);
                Vector<TS>* ch0 = ch + ido * k + 0 * hstride;
                Vector<TS>* ch1 = ch + ido * k + 1 * hstride;
                Vector<TS>* ch2 = ch + ido * k + 2 * hstride;
                Vector<TS>* ch3 = ch + ido * k + 3 * hstride;
                Vector<TS>* ch4 = ch + ido * k + 4 * hstride;
                for (long i = 2, ic = ido - 2; i < ido; i += 2, ic -= 2)
                {
                    Vector<TS> tr2 = cc2[i - 1] + cc1[ic - 1];
                    Vector<TS> tr5 = cc2[i - 1] - cc1[ic - 1];
                    Vector<TS> ti5 = cc2[i] + cc1[ic];
                    Vector<TS> ti2 = cc2[i] - cc1[ic];
                    Vector<TS> tr3 = cc4[i - 1] + cc3[ic - 1];
                    Vector<TS> tr4 = cc4[i - 1] - cc3[ic - 1];
                    Vector<TS> ti4 = cc4[i] + cc3[ic];
                    Vector<TS> ti3 = cc4[i] - cc3[ic];
                    ch0[i - 1] = cc0[i - 1] + tr2 + tr3;
                    ch0[i] = cc0[i] + ti2 + ti3;
                    Vector<TS> cr2 = cc0[i - 1] + tr11 * tr2 + tr12 * tr3;
                    Vector<TS> ci2 = cc0[i] + tr11 * ti2 + tr12 * ti3;
                    Vector<TS> cr3 = cc0[i - 1] + tr12 * tr2 + tr11 * tr3;
                    Vector<TS> ci3 = cc0[i] + tr12 * ti2 + tr11 * ti3;
                    MULPM(out Vector<TS> cr5, out Vector<TS> cr4, tr5, tr4, ti11, ti12);
                    MULPM(out Vector<TS> ci5, out Vector<TS> ci4, ti5, ti4, ti11, ti12);
                    Vector<TS> dr4 = cr3 + ci4, dr3 = cr3 - ci4;
                    Vector<TS> di3 = ci3 + cr4, di4 = ci3 - cr4;
                    Vector<TS> dr5 = cr2 + ci5, dr2 = cr2 - ci5;
                    Vector<TS> di2 = ci2 + cr5, di5 = ci2 - cr5;
                    MULPM(out Vector<TS> m1, out Vector<TS> m2, wa0[i - 2], wa0[i - 1], di2, dr2);
                    ch1[i] = m1; ch1[i - 1] = m2;
                    MULPM(out Vector<TS> n1, out Vector<TS> n2, wa1[i - 2], wa1[i - 1], di3, dr3);
                    ch2[i] = n1; ch2[i - 1] = n2;
                    MULPM(out Vector<TS> o1, out Vector<TS> o2, wa2[i - 2], wa2[i - 1], di4, dr4);
                    ch3[i] = o1; ch3[i - 1] = o2;
                    MULPM(out Vector<TS> p1, out Vector<TS> p2, wa3[i - 2], wa3[i - 1], di5, dr5);
                    ch4[i] = p1; ch4[i - 1] = p2;
                }
            }
        }

        /// <summary>
        ///     pocketfft's <c>radbg</c> (the generic backward real pass, odd radix above 5) on a batch. Like
        ///     the scalar engine it works in both buffers and leaves its result in <paramref name="ch"/>;
        ///     <see cref="RealExec"/> swaps the buffers accordingly.
        /// </summary>
        /// <param name="ido">Elements per block.</param>
        /// <param name="ip">The radix.</param>
        /// <param name="l1">Blocks.</param>
        /// <param name="cc">Input (and, forward, the output).</param>
        /// <param name="ch">Scratch (and, backward, the output).</param>
        /// <param name="wa">The pass's interleaved twiddles, shared by every lane.</param>
        /// <param name="csarr">The <c>2 * ip</c> extra twiddles of the radix.</param>
        private static void Radbg(long ido, long ip, long l1, Vector<TS>* cc, Vector<TS>* ch, TS* wa, TS* csarr)
        {
            long cdim = ip;
            long ipph = (ip + 1) / 2;
            long idl1 = ido * l1;

            // Rows are hoisted to pointers once per (j, k) in the loops below: written with pocketfft's index expressions
            // the JIT recomputed `i + ido * (k + l1 * j)` at every access. Same elements, same operations.
            for (long k = 0; k < l1; ++k)
            {
                Vector<TS>* dst = ch + ido * k, src = cc + ido * cdim * k;   // CH(i, k, 0), CC(i, 0, k)
                for (long i = 0; i < ido; ++i)
                    dst[i] = src[i];
            }
            for (long j = 1, jc = ip - 1; j < ipph; ++j, --jc)
            {
                long j2 = 2 * j - 1;
                for (long k = 0; k < l1; ++k)
                {
                    ch[ido * (k + l1 * j)] = K(2.0) * cc[(ido - 1) + ido * (j2 + cdim * k)];
                    ch[ido * (k + l1 * jc)] = K(2.0) * cc[ido * (j2 + 1 + cdim * k)];
                }
            }

            if (ido != 1)
            {
                for (long j = 1, jc = ip - 1; j < ipph; ++j, --jc)
                {
                    long j2 = 2 * j - 1;
                    for (long k = 0; k < l1; ++k)
                    {
                        Vector<TS>* hj = ch + ido * (k + l1 * j), hjc = ch + ido * (k + l1 * jc);   // CH(i, k, j), CH(i, k, jc)
                        Vector<TS>* up = cc + ido * (j2 + 1 + cdim * k), down = cc + ido * (j2 + cdim * k);   // CC(i, j2+1, k), CC(ic, j2, k)
                        for (long i = 1, ic = ido - i - 2; i <= ido - 2; i += 2, ic -= 2)
                        {
                            hj[i] = up[i] + down[ic];
                            hjc[i] = up[i] - down[ic];
                            hj[i + 1] = up[i + 1] - down[ic + 1];
                            hjc[i + 1] = up[i + 1] + down[ic + 1];
                        }
                    }
                }
            }
            // Output pairs l = 1 .. ipph-1 of every element, as in Radfg with the buffers' roles swapped.
            RealGenericSums(ch, cc, ip, idl1, csarr, wrapAtIp: false);
            for (long j = 1; j < ipph; ++j)
            {
                Vector<TS>* row = ch + idl1 * j;   // CH2(ik, j)
                for (long ik = 0; ik < idl1; ++ik)
                    ch[ik] += row[ik];
            }
            for (long j = 1, jc = ip - 1; j < ipph; ++j, --jc)
                for (long k = 0; k < l1; ++k)
                {
                    // PM(CH(0, k, jc), CH(0, k, j), C1(0, k, j), C1(0, k, jc)): the sum to jc, the difference to j.
                    Vector<TS> a = cc[ido * (k + l1 * j)], b = cc[ido * (k + l1 * jc)];
                    ch[ido * (k + l1 * jc)] = a + b;
                    ch[ido * (k + l1 * j)] = a - b;
                }

            if (ido == 1) return;

            for (long j = 1, jc = ip - 1; j < ipph; ++j, --jc)
                for (long k = 0; k < l1; ++k)
                {
                    Vector<TS>* cj = cc + ido * (k + l1 * j), cjc = cc + ido * (k + l1 * jc);   // C1(i, k, j), C1(i, k, jc)
                    Vector<TS>* hj = ch + ido * (k + l1 * j), hjc = ch + ido * (k + l1 * jc);   // CH(i, k, j), CH(i, k, jc)
                    for (long i = 1; i <= ido - 2; i += 2)
                    {
                        hj[i] = cj[i] - cjc[i + 1];
                        hjc[i] = cj[i] + cjc[i + 1];
                        hj[i + 1] = cj[i + 1] + cjc[i];
                        hjc[i + 1] = cj[i + 1] - cjc[i];
                    }
                }

            for (long j = 1; j < ip; ++j)
            {
                // The (cos, sin) twiddle row of j: wa[(j - 1) * (ido - 1) + i - 1] = wj[i].
                TS* wj = wa + (j - 1) * (ido - 1) - 1;
                for (long k = 0; k < l1; ++k)
                {
                    Vector<TS>* hj = ch + ido * (k + l1 * j);   // CH(i, k, j)
                    for (long i = 1; i <= ido - 2; i += 2)
                    {
                        Vector<TS> t1 = hj[i], t2 = hj[i + 1];
                        Vector<TS> wr = new Vector<TS>(wj[i]), wi = new Vector<TS>(wj[i + 1]);
                        hj[i] = wr * t1 - wi * t2;
                        hj[i + 1] = wr * t2 + wi * t1;
                    }
                }
            }
        }

        // ================================ exec ================================

        /// <summary>
        ///     pocketfft's <c>rfftp::exec</c> on a batch: the real radix passes (forward in reverse factor order, backward
        ///     in factor order) ping-ponging between <paramref name="c"/> and <paramref name="ch"/>, then
        ///     <c>copy_and_norm</c> — <see cref="Rfftp.Exec"/>'s structure with the scratch passed in.
        /// </summary>
        /// <param name="plan">The scalar plan whose factors and twiddles drive the passes.</param>
        /// <param name="c">The lanes' data, <c>plan.Length</c> registers: real input forward (r2hc), FFTPACK half-complex
        ///     input backward (hc2r).</param>
        /// <param name="ch">Scratch of <c>plan.Length</c> registers.</param>
        /// <param name="fct">The normalization factor applied at the end (<c>1</c> skips the multiply, as pocketfft).</param>
        /// <param name="r2hc">True for the forward real-to-half-complex transform, false for the backward one.</param>
        /// <param name="resultMayStayInScratch">True lets the result stay (scaled) in <paramref name="ch"/> when the
        ///     passes end there, instead of copy_and_norm's copy back into <paramref name="c"/>: the same values, one
        ///     sweep less (see <see cref="PassAll"/>).</param>
        /// <returns>The buffer holding the result: <paramref name="c"/>, or <paramref name="ch"/> when allowed.</returns>
        internal static Vector<TS>* RealExec(IRfftpData<TS> plan, Vector<TS>* c, Vector<TS>* ch, TS fct, bool r2hc,
            bool resultMayStayInScratch = false)
        {
            long length = plan.Length;
            if (length == 1) { c[0] = c[0] * fct; return c; }
            int nf = plan.FactorCount;
            Vector<TS>* p1 = c, p2 = ch;
            if (r2hc)
            {
                long l1 = length;
                for (int k1 = 0; k1 < nf; ++k1)
                {
                    int k = nf - 1 - k1;
                    long ip = plan.FactorAt(k);
                    long ido = length / l1;
                    l1 /= ip;
                    fixed (TS* tw = plan.TwiddlesAt(k), tws = plan.ExtraTwiddlesAt(k))
                    {
                        if (ip == 4) Radf4(ido, l1, p1, p2, tw);
                        else if (ip == 2) Radf2(ido, l1, p1, p2, tw);
                        else if (ip == 3) Radf3(ido, l1, p1, p2, tw);
                        else if (ip == 5) Radf5(ido, l1, p1, p2, tw);
                        else
                        {
                            // radfg leaves its result in its input buffer: swap once more so the swap below cancels.
                            Radfg(ido, ip, l1, p1, p2, tw, tws);
                            Vector<TS>* t = p1; p1 = p2; p2 = t;
                        }
                    }
                    { Vector<TS>* t = p1; p1 = p2; p2 = t; }
                }
            }
            else
            {
                long l1 = 1;
                for (int k = 0; k < nf; ++k)
                {
                    long ip = plan.FactorAt(k);
                    long ido = length / (ip * l1);
                    fixed (TS* tw = plan.TwiddlesAt(k), tws = plan.ExtraTwiddlesAt(k))
                    {
                        if (ip == 4) Radb4(ido, l1, p1, p2, tw);
                        else if (ip == 2) Radb2(ido, l1, p1, p2, tw);
                        else if (ip == 3) Radb3(ido, l1, p1, p2, tw);
                        else if (ip == 5) Radb5(ido, l1, p1, p2, tw);
                        else Radbg(ido, ip, l1, p1, p2, tw, tws);
                    }
                    { Vector<TS>* t = p1; p1 = p2; p2 = t; }
                    l1 *= ip;
                }
            }
            // copy_and_norm, as the scalar engine: fct * p1[i] when the result sits in the scratch, c[i] * fct in place.
            if (p1 != c)
            {
                if (resultMayStayInScratch)
                {
                    if (fct != TS.One)
                        for (long i = 0; i < length; ++i) p1[i] = fct * p1[i];
                    return p1;
                }
                if (fct != TS.One)
                    for (long i = 0; i < length; ++i) c[i] = fct * p1[i];
                else
                    for (long i = 0; i < length; ++i) c[i] = p1[i];
            }
            else if (fct != TS.One)
                for (long i = 0; i < length; ++i) c[i] = c[i] * fct;
            return c;
        }
    }
}
