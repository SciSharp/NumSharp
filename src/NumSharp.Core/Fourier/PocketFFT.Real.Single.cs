using System;
using System.Buffers;
using System.Collections.Generic;
using System.Runtime.CompilerServices;

// =============================================================================
// SINGLE-PRECISION port of pocketfft's rfftp<T0> — the real mixed-radix FFTPACK
// transform, T0 == float (numpy's rfft_*_loop<npy_float> / irfft_loop<npy_float>).
// Verbatim transcription of PocketFFT.Real.cs with the arithmetic narrowed to
// float: codelet locals are float, hardcoded constants are (float)<double-literal>
// (matching pocketfft's T0(<literal>)), stored twiddles are cast to float from the
// double table, and fct is applied in float. The FFTPACK half-complex packing is
// done by PocketFFTDriver, exactly as numpy's rfft_impl/irfft_loop. Operation
// ORDER preserved verbatim for bit-parity with numpy's complex64/float32 output.
// =============================================================================

namespace NumSharp.Fourier
{
    /// <summary>
    ///     pocketfft's real mixed-radix FFTPACK plan in single precision (<c>rfftp&lt;float&gt;</c>, numpy's float32
    ///     rfft / irfft loops): the factorization and float twiddles of one length, and the scalar transform of one line
    ///     (<see cref="Exec"/>). The batched engine runs the same passes on several lines through this plan's
    ///     <see cref="IRfftpData{TS}"/> view.
    /// </summary>
    public sealed unsafe class RfftpF : IRfftpData<float>
    {
        private sealed class FctData
        {
            public long fct;
            public Frequencies<float> frequencies;
            public float[] tw;   // (ip-1)*(ido-1) interleaved r,i twiddles; null for the last factor
            public float[] tws;  // 2*ip twiddles for radfg/radbg (ip>5); else null
        }

        private readonly long length;
        private readonly List<FctData> fact = new List<FctData>();

        public long Length => length;

        // ---- the batched engine's view of this plan (FftBatch<float>.RealExec): the very float twiddle arrays the
        //      scalar passes read ----

        /// <inheritdoc/>
        long IRfftpData<float>.Length => length;

        /// <inheritdoc/>
        int IRfftpData<float>.FactorCount => fact.Count;

        /// <inheritdoc/>
        long IRfftpData<float>.FactorAt(int k) => fact[k].fct;

        /// <inheritdoc/>
        ReadOnlySpan<float> IRfftpData<float>.TwiddlesAt(int k) => fact[k].tw;

        /// <inheritdoc/>
        ReadOnlySpan<float> IRfftpData<float>.ExtraTwiddlesAt(int k) => fact[k].tws;

        public RfftpF(long length_)
        {
            length = length_;
            if (length == 0) throw new ArgumentException("zero-length FFT requested");
            if (length == 1) return;
            Factorize();
            CompTwiddle();
        }

        private void AddFactor(long factor) => fact.Add(new FctData { fct = factor });

        private void Factorize()
        {
            long len = length;
            while ((len % 4) == 0) { AddFactor(4); len >>= 2; }
            if ((len % 2) == 0)
            {
                len >>= 1;
                AddFactor(2);
                long tmp = fact[0].fct; fact[0].fct = fact[fact.Count - 1].fct; fact[fact.Count - 1].fct = tmp;
            }
            for (long divisor = 3; divisor * divisor <= len; divisor += 2)
                while ((len % divisor) == 0) { AddFactor(divisor); len /= divisor; }
            if (len > 1) AddFactor(len);
        }

        private void CompTwiddle()
        {
            var twid = new SinCos2PiByN(length);
            long l1 = 1;
            for (int k = 0; k < fact.Count; ++k)
            {
                long ip = fact[k].fct, ido = length / (l1 * ip);
                if (k < fact.Count - 1) // last factor doesn't need twiddles
                {
                    var tw = new float[(ip - 1) * (ido - 1)];
                    for (long j = 1; j < ip; ++j)
                        for (long i = 1; i <= (ido - 1) / 2; ++i)
                        {
                            Cmplx t = twid[j * l1 * i];
                            tw[(j - 1) * (ido - 1) + 2 * i - 2] = (float)t.r;
                            tw[(j - 1) * (ido - 1) + 2 * i - 1] = (float)t.i;
                        }
                    fact[k].tw = tw;
                }
                if (ip > 5) // special factors required by *g functions
                {
                    var tws = new float[2 * ip];
                    tws[0] = 1f;
                    tws[1] = 0f;
                    for (long i = 2, ic = 2 * ip - 2; i <= ic; i += 2, ic -= 2)
                    {
                        Cmplx t = twid[i / 2 * (length / ip)];
                        tws[i] = (float)t.r;
                        tws[i + 1] = (float)t.i;
                        tws[ic] = (float)t.r;
                        tws[ic + 1] = -(float)t.i;
                    }
                    fact[k].tws = tws;
                    fixed (float* roots = tws)
                        fact[k].frequencies = Frequencies<float>.Create(ip, l1, ido, roots, complex: false);
                }
                l1 *= ip;
            }
        }

        // (a+ib) = conj(c+id) * (e+if):  a = c*e + d*f;  b = c*f - d*e
        [MethodImpl(OptimizeAndInline)]
        private static void MULPM(out float a, out float b, float c, float d, float e, float f)
        { a = c * e + d * f; b = c * f - d * e; }

        // a2=a+b; b2=i*(b-a) — pocketfft REARRANGE macro
        [MethodImpl(OptimizeAndInline)]
        private static void Rearrange(ref float rx, ref float ix, ref float ry, ref float iy)
        {
            float t1 = rx + ry, t2 = ry - rx, t3 = ix + iy, t4 = ix - iy;
            rx = t1; ix = t3; ry = t4; iy = t2;
        }

        // ============================ forward (r2hc) codelets ============================

        private static void Radf2(long ido, long l1, float* cc, float* ch, float* wa)
        {
            long WA(long x, long i) => i + x * (ido - 1);
            long CC(long a, long b, long c) => a + ido * (b + l1 * c);
            long CH(long a, long b, long c) => a + ido * (b + 2 * c);

            for (long k = 0; k < l1; k++)
            {
                ch[CH(0, 0, k)] = cc[CC(0, k, 0)] + cc[CC(0, k, 1)];
                ch[CH(ido - 1, 1, k)] = cc[CC(0, k, 0)] - cc[CC(0, k, 1)];
            }
            if ((ido & 1) == 0)
                for (long k = 0; k < l1; k++)
                {
                    ch[CH(0, 1, k)] = -cc[CC(ido - 1, k, 1)];
                    ch[CH(ido - 1, 0, k)] = cc[CC(ido - 1, k, 0)];
                }
            if (ido <= 2) return;
            for (long k = 0; k < l1; k++)
                for (long i = 2; i < ido; i += 2)
                {
                    long ic = ido - i;
                    MULPM(out float tr2, out float ti2, wa[WA(0, i - 2)], wa[WA(0, i - 1)], cc[CC(i - 1, k, 1)], cc[CC(i, k, 1)]);
                    ch[CH(i - 1, 0, k)] = cc[CC(i - 1, k, 0)] + tr2;
                    ch[CH(ic - 1, 1, k)] = cc[CC(i - 1, k, 0)] - tr2;
                    ch[CH(i, 0, k)] = ti2 + cc[CC(i, k, 0)];
                    ch[CH(ic, 1, k)] = ti2 - cc[CC(i, k, 0)];
                }
        }

        private static void Radf3(long ido, long l1, float* cc, float* ch, float* wa)
        {
            const float taur = -0.5f, taui = (float)0.8660254037844386467637231707529362;
            long WA(long x, long i) => i + x * (ido - 1);
            long CC(long a, long b, long c) => a + ido * (b + l1 * c);
            long CH(long a, long b, long c) => a + ido * (b + 3 * c);

            for (long k = 0; k < l1; k++)
            {
                float cr2 = cc[CC(0, k, 1)] + cc[CC(0, k, 2)];
                ch[CH(0, 0, k)] = cc[CC(0, k, 0)] + cr2;
                ch[CH(0, 2, k)] = taui * (cc[CC(0, k, 2)] - cc[CC(0, k, 1)]);
                ch[CH(ido - 1, 1, k)] = cc[CC(0, k, 0)] + taur * cr2;
            }
            if (ido == 1) return;
            for (long k = 0; k < l1; k++)
                for (long i = 2; i < ido; i += 2)
                {
                    long ic = ido - i;
                    MULPM(out float dr2, out float di2, wa[WA(0, i - 2)], wa[WA(0, i - 1)], cc[CC(i - 1, k, 1)], cc[CC(i, k, 1)]);
                    MULPM(out float dr3, out float di3, wa[WA(1, i - 2)], wa[WA(1, i - 1)], cc[CC(i - 1, k, 2)], cc[CC(i, k, 2)]);
                    Rearrange(ref dr2, ref di2, ref dr3, ref di3);
                    ch[CH(i - 1, 0, k)] = cc[CC(i - 1, k, 0)] + dr2;
                    ch[CH(i, 0, k)] = cc[CC(i, k, 0)] + di2;
                    float tr2 = cc[CC(i - 1, k, 0)] + taur * dr2;
                    float ti2 = cc[CC(i, k, 0)] + taur * di2;
                    float tr3 = taui * dr3;
                    float ti3 = taui * di3;
                    ch[CH(i - 1, 2, k)] = tr2 + tr3;
                    ch[CH(ic - 1, 1, k)] = tr2 - tr3;
                    ch[CH(i, 2, k)] = ti3 + ti2;
                    ch[CH(ic, 1, k)] = ti3 - ti2;
                }
        }

        private static void Radf4(long ido, long l1, float* cc, float* ch, float* wa)
        {
            const float hsqt2 = (float)0.707106781186547524400844362104849;
            long WA(long x, long i) => i + x * (ido - 1);
            long CC(long a, long b, long c) => a + ido * (b + l1 * c);
            long CH(long a, long b, long c) => a + ido * (b + 4 * c);

            for (long k = 0; k < l1; k++)
            {
                float tr1 = cc[CC(0, k, 3)] + cc[CC(0, k, 1)];
                ch[CH(0, 2, k)] = cc[CC(0, k, 3)] - cc[CC(0, k, 1)];
                float tr2 = cc[CC(0, k, 0)] + cc[CC(0, k, 2)];
                ch[CH(ido - 1, 1, k)] = cc[CC(0, k, 0)] - cc[CC(0, k, 2)];
                ch[CH(0, 0, k)] = tr2 + tr1;
                ch[CH(ido - 1, 3, k)] = tr2 - tr1;
            }
            if ((ido & 1) == 0)
                for (long k = 0; k < l1; k++)
                {
                    float ti1 = -hsqt2 * (cc[CC(ido - 1, k, 1)] + cc[CC(ido - 1, k, 3)]);
                    float tr1 = hsqt2 * (cc[CC(ido - 1, k, 1)] - cc[CC(ido - 1, k, 3)]);
                    ch[CH(ido - 1, 0, k)] = cc[CC(ido - 1, k, 0)] + tr1;
                    ch[CH(ido - 1, 2, k)] = cc[CC(ido - 1, k, 0)] - tr1;
                    ch[CH(0, 3, k)] = ti1 + cc[CC(ido - 1, k, 2)];
                    ch[CH(0, 1, k)] = ti1 - cc[CC(ido - 1, k, 2)];
                }
            if (ido <= 2) return;
            for (long k = 0; k < l1; k++)
                for (long i = 2; i < ido; i += 2)
                {
                    long ic = ido - i;
                    MULPM(out float cr2, out float ci2, wa[WA(0, i - 2)], wa[WA(0, i - 1)], cc[CC(i - 1, k, 1)], cc[CC(i, k, 1)]);
                    MULPM(out float cr3, out float ci3, wa[WA(1, i - 2)], wa[WA(1, i - 1)], cc[CC(i - 1, k, 2)], cc[CC(i, k, 2)]);
                    MULPM(out float cr4, out float ci4, wa[WA(2, i - 2)], wa[WA(2, i - 1)], cc[CC(i - 1, k, 3)], cc[CC(i, k, 3)]);
                    float tr1 = cr4 + cr2, tr4 = cr4 - cr2;
                    float ti1 = ci2 + ci4, ti4 = ci2 - ci4;
                    float tr2 = cc[CC(i - 1, k, 0)] + cr3, tr3 = cc[CC(i - 1, k, 0)] - cr3;
                    float ti2 = cc[CC(i, k, 0)] + ci3, ti3 = cc[CC(i, k, 0)] - ci3;
                    ch[CH(i - 1, 0, k)] = tr2 + tr1;
                    ch[CH(ic - 1, 3, k)] = tr2 - tr1;
                    ch[CH(i, 0, k)] = ti1 + ti2;
                    ch[CH(ic, 3, k)] = ti1 - ti2;
                    ch[CH(i - 1, 2, k)] = tr3 + ti4;
                    ch[CH(ic - 1, 1, k)] = tr3 - ti4;
                    ch[CH(i, 2, k)] = tr4 + ti3;
                    ch[CH(ic, 1, k)] = tr4 - ti3;
                }
        }

        private static void Radf5(long ido, long l1, float* cc, float* ch, float* wa)
        {
            const float tr11 = (float)0.3090169943749474241022934171828191, ti11 = (float)0.9510565162951535721164393333793821,
                        tr12 = (float)-0.8090169943749474241022934171828191, ti12 = (float)0.5877852522924731291687059546390728;
            long WA(long x, long i) => i + x * (ido - 1);
            long CC(long a, long b, long c) => a + ido * (b + l1 * c);
            long CH(long a, long b, long c) => a + ido * (b + 5 * c);

            for (long k = 0; k < l1; k++)
            {
                float cr2 = cc[CC(0, k, 4)] + cc[CC(0, k, 1)], ci5 = cc[CC(0, k, 4)] - cc[CC(0, k, 1)];
                float cr3 = cc[CC(0, k, 3)] + cc[CC(0, k, 2)], ci4 = cc[CC(0, k, 3)] - cc[CC(0, k, 2)];
                ch[CH(0, 0, k)] = cc[CC(0, k, 0)] + cr2 + cr3;
                ch[CH(ido - 1, 1, k)] = cc[CC(0, k, 0)] + tr11 * cr2 + tr12 * cr3;
                ch[CH(0, 2, k)] = ti11 * ci5 + ti12 * ci4;
                ch[CH(ido - 1, 3, k)] = cc[CC(0, k, 0)] + tr12 * cr2 + tr11 * cr3;
                ch[CH(0, 4, k)] = ti12 * ci5 - ti11 * ci4;
            }
            if (ido == 1) return;
            for (long k = 0; k < l1; ++k)
                for (long i = 2, ic = ido - 2; i < ido; i += 2, ic -= 2)
                {
                    MULPM(out float dr2, out float di2, wa[WA(0, i - 2)], wa[WA(0, i - 1)], cc[CC(i - 1, k, 1)], cc[CC(i, k, 1)]);
                    MULPM(out float dr3, out float di3, wa[WA(1, i - 2)], wa[WA(1, i - 1)], cc[CC(i - 1, k, 2)], cc[CC(i, k, 2)]);
                    MULPM(out float dr4, out float di4, wa[WA(2, i - 2)], wa[WA(2, i - 1)], cc[CC(i - 1, k, 3)], cc[CC(i, k, 3)]);
                    MULPM(out float dr5, out float di5, wa[WA(3, i - 2)], wa[WA(3, i - 1)], cc[CC(i - 1, k, 4)], cc[CC(i, k, 4)]);
                    Rearrange(ref dr2, ref di2, ref dr5, ref di5);
                    Rearrange(ref dr3, ref di3, ref dr4, ref di4);
                    ch[CH(i - 1, 0, k)] = cc[CC(i - 1, k, 0)] + dr2 + dr3;
                    ch[CH(i, 0, k)] = cc[CC(i, k, 0)] + di2 + di3;
                    float tr2 = cc[CC(i - 1, k, 0)] + tr11 * dr2 + tr12 * dr3;
                    float ti2 = cc[CC(i, k, 0)] + tr11 * di2 + tr12 * di3;
                    float tr3 = cc[CC(i - 1, k, 0)] + tr12 * dr2 + tr11 * dr3;
                    float ti3 = cc[CC(i, k, 0)] + tr12 * di2 + tr11 * di3;
                    float tr5 = ti11 * dr5 + ti12 * dr4;
                    float ti5 = ti11 * di5 + ti12 * di4;
                    float tr4 = ti12 * dr5 - ti11 * dr4;
                    float ti4 = ti12 * di5 - ti11 * di4;
                    ch[CH(i - 1, 2, k)] = tr2 + tr5;
                    ch[CH(ic - 1, 1, k)] = tr2 - tr5;
                    ch[CH(i, 2, k)] = ti5 + ti2;
                    ch[CH(ic, 1, k)] = ti5 - ti2;
                    ch[CH(i - 1, 4, k)] = tr3 + tr4;
                    ch[CH(ic - 1, 3, k)] = tr3 - tr4;
                    ch[CH(i, 4, k)] = ti4 + ti3;
                    ch[CH(ic, 3, k)] = ti4 - ti3;
                }
        }

        private static void Radfg(long ido, long ip, long l1, float* cc, float* ch, float* wa, float* csarr)
        {
            long cdim = ip;
            long ipph = (ip + 1) / 2;
            long idl1 = ido * l1;

            long CC(long a, long b, long c) => a + ido * (b + cdim * c);
            long CH(long a, long b, long c) => a + ido * (b + l1 * c);
            long C1(long a, long b, long c) => a + ido * (b + l1 * c);
            long C2(long a, long b) => a + idl1 * b;
            long CH2(long a, long b) => a + idl1 * b;

            if (ido > 1)
            {
                for (long j = 1, jc = ip - 1; j < ipph; ++j, --jc)
                {
                    long is0 = (j - 1) * (ido - 1), is2 = (jc - 1) * (ido - 1);
                    for (long k = 0; k < l1; ++k)
                    {
                        long idij = is0, idij2 = is2;
                        for (long i = 1; i <= ido - 2; i += 2)
                        {
                            float t1 = cc[C1(i, k, j)], t2 = cc[C1(i + 1, k, j)],
                                  t3 = cc[C1(i, k, jc)], t4 = cc[C1(i + 1, k, jc)];
                            float x1 = wa[idij] * t1 + wa[idij + 1] * t2,
                                  x2 = wa[idij] * t2 - wa[idij + 1] * t1,
                                  x3 = wa[idij2] * t3 + wa[idij2 + 1] * t4,
                                  x4 = wa[idij2] * t4 - wa[idij2 + 1] * t3;
                            cc[C1(i, k, j)] = x3 + x1;
                            cc[C1(i + 1, k, jc)] = x3 - x1;
                            cc[C1(i + 1, k, j)] = x2 + x4;
                            cc[C1(i, k, jc)] = x2 - x4;
                            idij += 2; idij2 += 2;
                        }
                    }
                }
            }

            for (long j = 1, jc = ip - 1; j < ipph; ++j, --jc)
                for (long k = 0; k < l1; ++k)
                {
                    // MPINPLACE(C1(0,k,jc), C1(0,k,j)): a=C1(0,k,jc), b=C1(0,k,j); t=a; a=a-b; b=t+b
                    float av = cc[C1(0, k, jc)], bv = cc[C1(0, k, j)];
                    cc[C1(0, k, jc)] = av - bv;
                    cc[C1(0, k, j)] = av + bv;
                }

            for (long l = 1, lc = ip - 1; l < ipph; ++l, --lc)
            {
                for (long ik = 0; ik < idl1; ++ik)
                {
                    ch[CH2(ik, l)] = cc[C2(ik, 0)] + csarr[2 * l] * cc[C2(ik, 1)] + csarr[4 * l] * cc[C2(ik, 2)];
                    ch[CH2(ik, lc)] = csarr[2 * l + 1] * cc[C2(ik, ip - 1)] + csarr[4 * l + 1] * cc[C2(ik, ip - 2)];
                }
                long iang = 2 * l;
                long j = 3, jc = ip - 3;
                for (; j < ipph - 3; j += 4, jc -= 4)
                {
                    iang += l; if (iang >= ip) iang -= ip;
                    float ar1 = csarr[2 * iang], ai1 = csarr[2 * iang + 1];
                    iang += l; if (iang >= ip) iang -= ip;
                    float ar2 = csarr[2 * iang], ai2 = csarr[2 * iang + 1];
                    iang += l; if (iang >= ip) iang -= ip;
                    float ar3 = csarr[2 * iang], ai3 = csarr[2 * iang + 1];
                    iang += l; if (iang >= ip) iang -= ip;
                    float ar4 = csarr[2 * iang], ai4 = csarr[2 * iang + 1];
                    for (long ik = 0; ik < idl1; ++ik)
                    {
                        ch[CH2(ik, l)] += ar1 * cc[C2(ik, j)] + ar2 * cc[C2(ik, j + 1)]
                                        + ar3 * cc[C2(ik, j + 2)] + ar4 * cc[C2(ik, j + 3)];
                        ch[CH2(ik, lc)] += ai1 * cc[C2(ik, jc)] + ai2 * cc[C2(ik, jc - 1)]
                                         + ai3 * cc[C2(ik, jc - 2)] + ai4 * cc[C2(ik, jc - 3)];
                    }
                }
                for (; j < ipph - 1; j += 2, jc -= 2)
                {
                    iang += l; if (iang >= ip) iang -= ip;
                    float ar1 = csarr[2 * iang], ai1 = csarr[2 * iang + 1];
                    iang += l; if (iang >= ip) iang -= ip;
                    float ar2 = csarr[2 * iang], ai2 = csarr[2 * iang + 1];
                    for (long ik = 0; ik < idl1; ++ik)
                    {
                        ch[CH2(ik, l)] += ar1 * cc[C2(ik, j)] + ar2 * cc[C2(ik, j + 1)];
                        ch[CH2(ik, lc)] += ai1 * cc[C2(ik, jc)] + ai2 * cc[C2(ik, jc - 1)];
                    }
                }
                for (; j < ipph; ++j, --jc)
                {
                    iang += l; if (iang >= ip) iang -= ip;
                    float ar = csarr[2 * iang], ai = csarr[2 * iang + 1];
                    for (long ik = 0; ik < idl1; ++ik)
                    {
                        ch[CH2(ik, l)] += ar * cc[C2(ik, j)];
                        ch[CH2(ik, lc)] += ai * cc[C2(ik, jc)];
                    }
                }
            }
            for (long ik = 0; ik < idl1; ++ik)
                ch[CH2(ik, 0)] = cc[C2(ik, 0)];
            for (long j = 1; j < ipph; ++j)
                for (long ik = 0; ik < idl1; ++ik)
                    ch[CH2(ik, 0)] += cc[C2(ik, j)];

            for (long k = 0; k < l1; ++k)
                for (long i = 0; i < ido; ++i)
                    cc[CC(i, 0, k)] = ch[CH(i, k, 0)];

            for (long j = 1, jc = ip - 1; j < ipph; ++j, --jc)
            {
                long j2 = 2 * j - 1;
                for (long k = 0; k < l1; ++k)
                {
                    cc[CC(ido - 1, j2, k)] = ch[CH(0, k, j)];
                    cc[CC(0, j2 + 1, k)] = ch[CH(0, k, jc)];
                }
            }

            if (ido == 1) return;

            for (long j = 1, jc = ip - 1; j < ipph; ++j, --jc)
            {
                long j2 = 2 * j - 1;
                for (long k = 0; k < l1; ++k)
                    for (long i = 1, ic = ido - i - 2; i <= ido - 2; i += 2, ic -= 2)
                    {
                        cc[CC(i, j2 + 1, k)] = ch[CH(i, k, j)] + ch[CH(i, k, jc)];
                        cc[CC(ic, j2, k)] = ch[CH(i, k, j)] - ch[CH(i, k, jc)];
                        cc[CC(i + 1, j2 + 1, k)] = ch[CH(i + 1, k, j)] + ch[CH(i + 1, k, jc)];
                        cc[CC(ic + 1, j2, k)] = ch[CH(i + 1, k, jc)] - ch[CH(i + 1, k, j)];
                    }
            }
        }

        // ============================ backward (hc2r) codelets ============================

        private static void Radb2(long ido, long l1, float* cc, float* ch, float* wa)
        {
            long WA(long x, long i) => i + x * (ido - 1);
            long CC(long a, long b, long c) => a + ido * (b + 2 * c);
            long CH(long a, long b, long c) => a + ido * (b + l1 * c);

            for (long k = 0; k < l1; k++)
            {
                ch[CH(0, k, 0)] = cc[CC(0, 0, k)] + cc[CC(ido - 1, 1, k)];
                ch[CH(0, k, 1)] = cc[CC(0, 0, k)] - cc[CC(ido - 1, 1, k)];
            }
            if ((ido & 1) == 0)
                for (long k = 0; k < l1; k++)
                {
                    ch[CH(ido - 1, k, 0)] = 2 * cc[CC(ido - 1, 0, k)];
                    ch[CH(ido - 1, k, 1)] = -2 * cc[CC(0, 1, k)];
                }
            if (ido <= 2) return;
            for (long k = 0; k < l1; ++k)
                for (long i = 2; i < ido; i += 2)
                {
                    long ic = ido - i;
                    ch[CH(i - 1, k, 0)] = cc[CC(i - 1, 0, k)] + cc[CC(ic - 1, 1, k)];
                    float tr2 = cc[CC(i - 1, 0, k)] - cc[CC(ic - 1, 1, k)];
                    float ti2 = cc[CC(i, 0, k)] + cc[CC(ic, 1, k)];
                    ch[CH(i, k, 0)] = cc[CC(i, 0, k)] - cc[CC(ic, 1, k)];
                    MULPM(out float m1, out float m2, wa[WA(0, i - 2)], wa[WA(0, i - 1)], ti2, tr2);
                    ch[CH(i, k, 1)] = m1;
                    ch[CH(i - 1, k, 1)] = m2;
                }
        }

        private static void Radb3(long ido, long l1, float* cc, float* ch, float* wa)
        {
            const float taur = -0.5f, taui = (float)0.8660254037844386467637231707529362;
            long WA(long x, long i) => i + x * (ido - 1);
            long CC(long a, long b, long c) => a + ido * (b + 3 * c);
            long CH(long a, long b, long c) => a + ido * (b + l1 * c);

            for (long k = 0; k < l1; k++)
            {
                float tr2 = 2 * cc[CC(ido - 1, 1, k)];
                float cr2 = cc[CC(0, 0, k)] + taur * tr2;
                ch[CH(0, k, 0)] = cc[CC(0, 0, k)] + tr2;
                float ci3 = 2 * taui * cc[CC(0, 2, k)];
                ch[CH(0, k, 2)] = cr2 + ci3;
                ch[CH(0, k, 1)] = cr2 - ci3;
            }
            if (ido == 1) return;
            for (long k = 0; k < l1; k++)
                for (long i = 2, ic = ido - 2; i < ido; i += 2, ic -= 2)
                {
                    float tr2 = cc[CC(i - 1, 2, k)] + cc[CC(ic - 1, 1, k)];
                    float ti2 = cc[CC(i, 2, k)] - cc[CC(ic, 1, k)];
                    float cr2 = cc[CC(i - 1, 0, k)] + taur * tr2;
                    float ci2 = cc[CC(i, 0, k)] + taur * ti2;
                    ch[CH(i - 1, k, 0)] = cc[CC(i - 1, 0, k)] + tr2;
                    ch[CH(i, k, 0)] = cc[CC(i, 0, k)] + ti2;
                    float cr3 = taui * (cc[CC(i - 1, 2, k)] - cc[CC(ic - 1, 1, k)]);
                    float ci3 = taui * (cc[CC(i, 2, k)] + cc[CC(ic, 1, k)]);
                    float dr3 = cr2 + ci3, dr2 = cr2 - ci3;
                    float di2 = ci2 + cr3, di3 = ci2 - cr3;
                    MULPM(out float m1, out float m2, wa[WA(0, i - 2)], wa[WA(0, i - 1)], di2, dr2);
                    ch[CH(i, k, 1)] = m1; ch[CH(i - 1, k, 1)] = m2;
                    MULPM(out float n1, out float n2, wa[WA(1, i - 2)], wa[WA(1, i - 1)], di3, dr3);
                    ch[CH(i, k, 2)] = n1; ch[CH(i - 1, k, 2)] = n2;
                }
        }

        private static void Radb4(long ido, long l1, float* cc, float* ch, float* wa)
        {
            const float sqrt2 = (float)1.414213562373095048801688724209698;
            long WA(long x, long i) => i + x * (ido - 1);
            long CC(long a, long b, long c) => a + ido * (b + 4 * c);
            long CH(long a, long b, long c) => a + ido * (b + l1 * c);

            for (long k = 0; k < l1; k++)
            {
                float tr2 = cc[CC(0, 0, k)] + cc[CC(ido - 1, 3, k)];
                float tr1 = cc[CC(0, 0, k)] - cc[CC(ido - 1, 3, k)];
                float tr3 = 2 * cc[CC(ido - 1, 1, k)];
                float tr4 = 2 * cc[CC(0, 2, k)];
                ch[CH(0, k, 0)] = tr2 + tr3;
                ch[CH(0, k, 2)] = tr2 - tr3;
                ch[CH(0, k, 3)] = tr1 + tr4;
                ch[CH(0, k, 1)] = tr1 - tr4;
            }
            if ((ido & 1) == 0)
                for (long k = 0; k < l1; k++)
                {
                    float ti1 = cc[CC(0, 3, k)] + cc[CC(0, 1, k)];
                    float ti2 = cc[CC(0, 3, k)] - cc[CC(0, 1, k)];
                    float tr2 = cc[CC(ido - 1, 0, k)] + cc[CC(ido - 1, 2, k)];
                    float tr1 = cc[CC(ido - 1, 0, k)] - cc[CC(ido - 1, 2, k)];
                    ch[CH(ido - 1, k, 0)] = tr2 + tr2;
                    ch[CH(ido - 1, k, 1)] = sqrt2 * (tr1 - ti1);
                    ch[CH(ido - 1, k, 2)] = ti2 + ti2;
                    ch[CH(ido - 1, k, 3)] = -sqrt2 * (tr1 + ti1);
                }
            if (ido <= 2) return;
            for (long k = 0; k < l1; ++k)
                for (long i = 2; i < ido; i += 2)
                {
                    long ic = ido - i;
                    float tr2 = cc[CC(i - 1, 0, k)] + cc[CC(ic - 1, 3, k)];
                    float tr1 = cc[CC(i - 1, 0, k)] - cc[CC(ic - 1, 3, k)];
                    float ti1 = cc[CC(i, 0, k)] + cc[CC(ic, 3, k)];
                    float ti2 = cc[CC(i, 0, k)] - cc[CC(ic, 3, k)];
                    float tr4 = cc[CC(i, 2, k)] + cc[CC(ic, 1, k)];
                    float ti3 = cc[CC(i, 2, k)] - cc[CC(ic, 1, k)];
                    float tr3 = cc[CC(i - 1, 2, k)] + cc[CC(ic - 1, 1, k)];
                    float ti4 = cc[CC(i - 1, 2, k)] - cc[CC(ic - 1, 1, k)];
                    ch[CH(i - 1, k, 0)] = tr2 + tr3;
                    float cr3 = tr2 - tr3;
                    ch[CH(i, k, 0)] = ti2 + ti3;
                    float ci3 = ti2 - ti3;
                    float cr4 = tr1 + tr4, cr2 = tr1 - tr4;
                    float ci2 = ti1 + ti4, ci4 = ti1 - ti4;
                    MULPM(out float m1, out float m2, wa[WA(0, i - 2)], wa[WA(0, i - 1)], ci2, cr2);
                    ch[CH(i, k, 1)] = m1; ch[CH(i - 1, k, 1)] = m2;
                    MULPM(out float n1, out float n2, wa[WA(1, i - 2)], wa[WA(1, i - 1)], ci3, cr3);
                    ch[CH(i, k, 2)] = n1; ch[CH(i - 1, k, 2)] = n2;
                    MULPM(out float o1, out float o2, wa[WA(2, i - 2)], wa[WA(2, i - 1)], ci4, cr4);
                    ch[CH(i, k, 3)] = o1; ch[CH(i - 1, k, 3)] = o2;
                }
        }

        private static void Radb5(long ido, long l1, float* cc, float* ch, float* wa)
        {
            const float tr11 = (float)0.3090169943749474241022934171828191, ti11 = (float)0.9510565162951535721164393333793821,
                        tr12 = (float)-0.8090169943749474241022934171828191, ti12 = (float)0.5877852522924731291687059546390728;
            long WA(long x, long i) => i + x * (ido - 1);
            long CC(long a, long b, long c) => a + ido * (b + 5 * c);
            long CH(long a, long b, long c) => a + ido * (b + l1 * c);

            for (long k = 0; k < l1; k++)
            {
                float ti5 = cc[CC(0, 2, k)] + cc[CC(0, 2, k)];
                float ti4 = cc[CC(0, 4, k)] + cc[CC(0, 4, k)];
                float tr2 = cc[CC(ido - 1, 1, k)] + cc[CC(ido - 1, 1, k)];
                float tr3 = cc[CC(ido - 1, 3, k)] + cc[CC(ido - 1, 3, k)];
                ch[CH(0, k, 0)] = cc[CC(0, 0, k)] + tr2 + tr3;
                float cr2 = cc[CC(0, 0, k)] + tr11 * tr2 + tr12 * tr3;
                float cr3 = cc[CC(0, 0, k)] + tr12 * tr2 + tr11 * tr3;
                MULPM(out float ci5, out float ci4, ti5, ti4, ti11, ti12);
                ch[CH(0, k, 4)] = cr2 + ci5;
                ch[CH(0, k, 1)] = cr2 - ci5;
                ch[CH(0, k, 3)] = cr3 + ci4;
                ch[CH(0, k, 2)] = cr3 - ci4;
            }
            if (ido == 1) return;
            for (long k = 0; k < l1; ++k)
                for (long i = 2, ic = ido - 2; i < ido; i += 2, ic -= 2)
                {
                    float tr2 = cc[CC(i - 1, 2, k)] + cc[CC(ic - 1, 1, k)];
                    float tr5 = cc[CC(i - 1, 2, k)] - cc[CC(ic - 1, 1, k)];
                    float ti5 = cc[CC(i, 2, k)] + cc[CC(ic, 1, k)];
                    float ti2 = cc[CC(i, 2, k)] - cc[CC(ic, 1, k)];
                    float tr3 = cc[CC(i - 1, 4, k)] + cc[CC(ic - 1, 3, k)];
                    float tr4 = cc[CC(i - 1, 4, k)] - cc[CC(ic - 1, 3, k)];
                    float ti4 = cc[CC(i, 4, k)] + cc[CC(ic, 3, k)];
                    float ti3 = cc[CC(i, 4, k)] - cc[CC(ic, 3, k)];
                    ch[CH(i - 1, k, 0)] = cc[CC(i - 1, 0, k)] + tr2 + tr3;
                    ch[CH(i, k, 0)] = cc[CC(i, 0, k)] + ti2 + ti3;
                    float cr2 = cc[CC(i - 1, 0, k)] + tr11 * tr2 + tr12 * tr3;
                    float ci2 = cc[CC(i, 0, k)] + tr11 * ti2 + tr12 * ti3;
                    float cr3 = cc[CC(i - 1, 0, k)] + tr12 * tr2 + tr11 * tr3;
                    float ci3 = cc[CC(i, 0, k)] + tr12 * ti2 + tr11 * ti3;
                    MULPM(out float cr5, out float cr4, tr5, tr4, ti11, ti12);
                    MULPM(out float ci5, out float ci4, ti5, ti4, ti11, ti12);
                    float dr4 = cr3 + ci4, dr3 = cr3 - ci4;
                    float di3 = ci3 + cr4, di4 = ci3 - cr4;
                    float dr5 = cr2 + ci5, dr2 = cr2 - ci5;
                    float di2 = ci2 + cr5, di5 = ci2 - cr5;
                    MULPM(out float m1, out float m2, wa[WA(0, i - 2)], wa[WA(0, i - 1)], di2, dr2);
                    ch[CH(i, k, 1)] = m1; ch[CH(i - 1, k, 1)] = m2;
                    MULPM(out float n1, out float n2, wa[WA(1, i - 2)], wa[WA(1, i - 1)], di3, dr3);
                    ch[CH(i, k, 2)] = n1; ch[CH(i - 1, k, 2)] = n2;
                    MULPM(out float o1, out float o2, wa[WA(2, i - 2)], wa[WA(2, i - 1)], di4, dr4);
                    ch[CH(i, k, 3)] = o1; ch[CH(i - 1, k, 3)] = o2;
                    MULPM(out float p1, out float p2, wa[WA(3, i - 2)], wa[WA(3, i - 1)], di5, dr5);
                    ch[CH(i, k, 4)] = p1; ch[CH(i - 1, k, 4)] = p2;
                }
        }

        private static void Radbg(long ido, long ip, long l1, float* cc, float* ch, float* wa, float* csarr)
        {
            long cdim = ip;
            long ipph = (ip + 1) / 2;
            long idl1 = ido * l1;

            long CC(long a, long b, long c) => a + ido * (b + cdim * c);
            long CH(long a, long b, long c) => a + ido * (b + l1 * c);
            long C1(long a, long b, long c) => a + ido * (b + l1 * c);
            long C2(long a, long b) => a + idl1 * b;
            long CH2(long a, long b) => a + idl1 * b;

            for (long k = 0; k < l1; ++k)
                for (long i = 0; i < ido; ++i)
                    ch[CH(i, k, 0)] = cc[CC(i, 0, k)];
            for (long j = 1, jc = ip - 1; j < ipph; ++j, --jc)
            {
                long j2 = 2 * j - 1;
                for (long k = 0; k < l1; ++k)
                {
                    ch[CH(0, k, j)] = 2 * cc[CC(ido - 1, j2, k)];
                    ch[CH(0, k, jc)] = 2 * cc[CC(0, j2 + 1, k)];
                }
            }

            if (ido != 1)
            {
                for (long j = 1, jc = ip - 1; j < ipph; ++j, --jc)
                {
                    long j2 = 2 * j - 1;
                    for (long k = 0; k < l1; ++k)
                        for (long i = 1, ic = ido - i - 2; i <= ido - 2; i += 2, ic -= 2)
                        {
                            ch[CH(i, k, j)] = cc[CC(i, j2 + 1, k)] + cc[CC(ic, j2, k)];
                            ch[CH(i, k, jc)] = cc[CC(i, j2 + 1, k)] - cc[CC(ic, j2, k)];
                            ch[CH(i + 1, k, j)] = cc[CC(i + 1, j2 + 1, k)] - cc[CC(ic + 1, j2, k)];
                            ch[CH(i + 1, k, jc)] = cc[CC(i + 1, j2 + 1, k)] + cc[CC(ic + 1, j2, k)];
                        }
                }
            }
            for (long l = 1, lc = ip - 1; l < ipph; ++l, --lc)
            {
                for (long ik = 0; ik < idl1; ++ik)
                {
                    cc[C2(ik, l)] = ch[CH2(ik, 0)] + csarr[2 * l] * ch[CH2(ik, 1)] + csarr[4 * l] * ch[CH2(ik, 2)];
                    cc[C2(ik, lc)] = csarr[2 * l + 1] * ch[CH2(ik, ip - 1)] + csarr[4 * l + 1] * ch[CH2(ik, ip - 2)];
                }
                long iang = 2 * l;
                long j = 3, jc = ip - 3;
                for (; j < ipph - 3; j += 4, jc -= 4)
                {
                    iang += l; if (iang > ip) iang -= ip;
                    float ar1 = csarr[2 * iang], ai1 = csarr[2 * iang + 1];
                    iang += l; if (iang > ip) iang -= ip;
                    float ar2 = csarr[2 * iang], ai2 = csarr[2 * iang + 1];
                    iang += l; if (iang > ip) iang -= ip;
                    float ar3 = csarr[2 * iang], ai3 = csarr[2 * iang + 1];
                    iang += l; if (iang > ip) iang -= ip;
                    float ar4 = csarr[2 * iang], ai4 = csarr[2 * iang + 1];
                    for (long ik = 0; ik < idl1; ++ik)
                    {
                        cc[C2(ik, l)] += ar1 * ch[CH2(ik, j)] + ar2 * ch[CH2(ik, j + 1)]
                                       + ar3 * ch[CH2(ik, j + 2)] + ar4 * ch[CH2(ik, j + 3)];
                        cc[C2(ik, lc)] += ai1 * ch[CH2(ik, jc)] + ai2 * ch[CH2(ik, jc - 1)]
                                        + ai3 * ch[CH2(ik, jc - 2)] + ai4 * ch[CH2(ik, jc - 3)];
                    }
                }
                for (; j < ipph - 1; j += 2, jc -= 2)
                {
                    iang += l; if (iang > ip) iang -= ip;
                    float ar1 = csarr[2 * iang], ai1 = csarr[2 * iang + 1];
                    iang += l; if (iang > ip) iang -= ip;
                    float ar2 = csarr[2 * iang], ai2 = csarr[2 * iang + 1];
                    for (long ik = 0; ik < idl1; ++ik)
                    {
                        cc[C2(ik, l)] += ar1 * ch[CH2(ik, j)] + ar2 * ch[CH2(ik, j + 1)];
                        cc[C2(ik, lc)] += ai1 * ch[CH2(ik, jc)] + ai2 * ch[CH2(ik, jc - 1)];
                    }
                }
                for (; j < ipph; ++j, --jc)
                {
                    iang += l; if (iang > ip) iang -= ip;
                    float war = csarr[2 * iang], wai = csarr[2 * iang + 1];
                    for (long ik = 0; ik < idl1; ++ik)
                    {
                        cc[C2(ik, l)] += war * ch[CH2(ik, j)];
                        cc[C2(ik, lc)] += wai * ch[CH2(ik, jc)];
                    }
                }
            }
            for (long j = 1; j < ipph; ++j)
                for (long ik = 0; ik < idl1; ++ik)
                    ch[CH2(ik, 0)] += ch[CH2(ik, j)];
            for (long j = 1, jc = ip - 1; j < ipph; ++j, --jc)
                for (long k = 0; k < l1; ++k)
                {
                    // PM(CH(0,k,jc),CH(0,k,j),C1(0,k,j),C1(0,k,jc))
                    float a = cc[C1(0, k, j)], b = cc[C1(0, k, jc)];
                    ch[CH(0, k, jc)] = a + b;
                    ch[CH(0, k, j)] = a - b;
                }

            if (ido == 1) return;

            for (long j = 1, jc = ip - 1; j < ipph; ++j, --jc)
                for (long k = 0; k < l1; ++k)
                    for (long i = 1; i <= ido - 2; i += 2)
                    {
                        ch[CH(i, k, j)] = cc[C1(i, k, j)] - cc[C1(i + 1, k, jc)];
                        ch[CH(i, k, jc)] = cc[C1(i, k, j)] + cc[C1(i + 1, k, jc)];
                        ch[CH(i + 1, k, j)] = cc[C1(i + 1, k, j)] + cc[C1(i, k, jc)];
                        ch[CH(i + 1, k, jc)] = cc[C1(i + 1, k, j)] - cc[C1(i, k, jc)];
                    }

            for (long j = 1; j < ip; ++j)
            {
                long is0 = (j - 1) * (ido - 1);
                for (long k = 0; k < l1; ++k)
                {
                    long idij = is0;
                    for (long i = 1; i <= ido - 2; i += 2)
                    {
                        float t1 = ch[CH(i, k, j)], t2 = ch[CH(i + 1, k, j)];
                        ch[CH(i, k, j)] = wa[idij] * t1 - wa[idij + 1] * t2;
                        ch[CH(i + 1, k, j)] = wa[idij] * t2 + wa[idij + 1] * t1;
                        idij += 2;
                    }
                }
            }
        }

        // ================================ exec ================================

        public void Exec(float* c, float fct, bool r2hc)
        {
            if (length == 1) { c[0] *= fct; return; }
            int nf = fact.Count;
            var chArr = ArrayPool<float>.Shared.Rent((int)length);
            try
            {
                fixed (float* chp = chArr)
                {
                    float* p1 = c, p2 = chp;
                    if (r2hc)
                    {
                        long l1 = length;
                        for (int k1 = 0; k1 < nf; ++k1)
                        {
                            int k = nf - 1 - k1;
                            long ip = fact[k].fct;
                            long ido = length / l1;
                            l1 /= ip;
                            fixed (float* tw = fact[k].tw, tws = fact[k].tws)
                            {
                                if (ip == 4) Radf4(ido, l1, p1, p2, tw);
                                else if (ip == 2) Radf2(ido, l1, p1, p2, tw);
                                else if (ip == 3) Radf3(ido, l1, p1, p2, tw);
                                else if (ip == 5) Radf5(ido, l1, p1, p2, tw);
                                else
                                {
                                    if (ido != 1 || !(fact[k].frequencies?.Real(p1, p2, forward: true)
                                        ?? RadixSums.TryReal(l1, ip, p1, p2, tws, forward: true)))
                                        Radfg(ido, ip, l1, p1, p2, tw, tws);
                                    float* t = p1; p1 = p2; p2 = t;
                                }
                            }
                            { float* t = p1; p1 = p2; p2 = t; }
                        }
                    }
                    else
                    {
                        long l1 = 1;
                        for (int k = 0; k < nf; ++k)
                        {
                            long ip = fact[k].fct;
                            long ido = length / (ip * l1);
                            fixed (float* tw = fact[k].tw, tws = fact[k].tws)
                            {
                                if (ip == 4) Radb4(ido, l1, p1, p2, tw);
                                else if (ip == 2) Radb2(ido, l1, p1, p2, tw);
                                else if (ip == 3) Radb3(ido, l1, p1, p2, tw);
                                else if (ip == 5) Radb5(ido, l1, p1, p2, tw);
                                else if (ido != 1 || !(fact[k].frequencies?.Real(p1, p2, forward: false)
                                    ?? RadixSums.TryReal(l1, ip, p1, p2, tws, forward: false)))
                                    Radbg(ido, ip, l1, p1, p2, tw, tws);
                            }
                            { float* t = p1; p1 = p2; p2 = t; }
                            l1 *= ip;
                        }
                    }
                    // copy_and_norm
                    if (p1 != c)
                    {
                        if (fct != 1f)
                            for (long i = 0; i < length; ++i) c[i] = fct * p1[i];
                        else
                            for (long i = 0; i < length; ++i) c[i] = p1[i];
                    }
                    else if (fct != 1f)
                        for (long i = 0; i < length; ++i) c[i] *= fct;
                }
            }
            finally
            {
                ArrayPool<float>.Shared.Return(chArr);
            }
        }
    }
}
