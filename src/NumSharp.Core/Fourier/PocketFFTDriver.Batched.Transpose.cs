using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;

// =============================================================================
// Row movers of the batched driver: a group of four float64 / complex128 lines that are each contiguous along the axis
// (unit axis stride - the row pass of a C-ordered array, every rfft / irfft of rows) moved between memory and the
// lane-interleaved batch buffer by AVX 4x4 transposes instead of one scalar per lane per element.
//
// Why: in the row pass element k of the four lines sits in four different rows, so the lane-by-lane mover spends two
// scalar loads and two scalar stores per complex element per lane - more instructions than the batched transform of
// short lines. A transpose reads two complex values (or four doubles) of each row with one 256-bit load and writes whole
// lane registers: 4 loads, 8 shuffles and 4 stores for what took 32 scalar moves. The values are only moved, never
// computed, so the bytes are the lane-by-lane mover's.
//
// The double engine takes them at both widths .NET gives Vector<double>: four lanes (AVX2 hosts, every x86-64-v3
// machine) through 256-bit 4x4 transposes, two lanes (x64 without AVX2 such as Ivy Bridge, and every ARM64 host)
// through 128-bit 2x2 transposes (SSE2 unpacks or AdvSimd zips). Any other width, and the float engine, keeps the
// lane-by-lane mover.
// =============================================================================

namespace NumSharp
{
    public static unsafe partial class PocketFFTDriver
    {
        /// <summary>
        ///     Whether the row movers apply: double engine, four lanes per register, a full group, unit axis stride, and
        ///     AVX (the 256-bit unpack and lane permute).
        /// </summary>
        /// <typeparam name="TS">The engine's precision.</typeparam>
        /// <param name="w">The register width.</param>
        /// <param name="g">The lines in the group.</param>
        /// <param name="s">The axis stride, in elements.</param>
        /// <returns>True to move the group with transposes.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static bool RowMovers<TS>(int w, int g, long s) where TS : unmanaged, IBinaryFloatingPointIeee754<TS>
            => typeof(TS) == typeof(double) && w == 4 && g == 4 && s == 1 && Avx.IsSupported && !DisableRowMovers;

        /// <summary>
        ///     Test hook: true keeps every group on this thread on the lane-by-lane movers, so a test can hold the
        ///     transposing movers against them (the same bytes) and a probe can time both in one process. Thread-static:
        ///     parallel tests never see it.
        /// </summary>
        [ThreadStatic] internal static bool DisableRowMovers;

        /// <summary>
        ///     Whether the two-lane row movers apply: double engine, two lanes per register (128-bit <c>Vector&lt;T&gt;</c>),
        ///     a full group, unit axis stride, and a 128-bit unpack (SSE2 or AdvSimd).
        /// </summary>
        /// <typeparam name="TS">The engine's precision.</typeparam>
        /// <param name="w">The register width.</param>
        /// <param name="g">The lines in the group.</param>
        /// <param name="s">The axis stride, in elements.</param>
        /// <returns>True to move the group with 2x2 transposes.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static bool RowMovers2<TS>(int w, int g, long s) where TS : unmanaged, IBinaryFloatingPointIeee754<TS>
            => typeof(TS) == typeof(double) && w == 2 && g == 2 && s == 1 && (Sse2.IsSupported || AdvSimd.Arm64.IsSupported)
               && !DisableRowMovers;

        /// <summary>
        ///     The 2x2 transpose of two 128-bit rows: <paramref name="lo"/> = <c>[a0 b0]</c>, <paramref name="hi"/> =
        ///     <c>[a1 b1]</c>. Its own inverse.
        /// </summary>
        /// <param name="a">Row 0, <c>[a0 a1]</c>.</param>
        /// <param name="b">Row 1, <c>[b0 b1]</c>.</param>
        /// <param name="lo">Element 0 of both rows.</param>
        /// <param name="hi">Element 1 of both rows.</param>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void Transpose2(Vector128<double> a, Vector128<double> b, out Vector128<double> lo, out Vector128<double> hi)
        {
            if (Sse2.IsSupported)
            {
                lo = Sse2.UnpackLow(a, b);
                hi = Sse2.UnpackHigh(a, b);
            }
            else
            {
                // RowMovers2 admits only SSE2 or AdvSimd.Arm64 hosts.
                lo = AdvSimd.Arm64.ZipLow(a, b);
                hi = AdvSimd.Arm64.ZipHigh(a, b);
            }
        }

        /// <summary>Gathers two complex128 rows into the two-lane complex batch buffer (element <c>k</c>:
        ///     <c>[re0 re1 im0 im1]</c>), one 2x2 transpose per element.</summary>
        /// <param name="buf">The batch buffer as doubles, 4 per element.</param>
        /// <param name="lines">The two rows' first elements.</param>
        /// <param name="ncopy">The elements to read per row.</param>
        private static void RowsGatherComplex2(double* buf, Complex** lines, long ncopy)
        {
            var a = (double*)lines[0];
            var b = (double*)lines[1];
            for (long k = 0; k < ncopy; k++)
            {
                // [ar ai] and [br bi] -> [ar br] (the real register) and [ai bi] (the imaginary one).
                Transpose2(Vector128.Load(a + 2 * k), Vector128.Load(b + 2 * k), out Vector128<double> re, out Vector128<double> im);
                re.Store(buf + 4 * k);
                im.Store(buf + 4 * k + 2);
            }
        }

        /// <summary>The inverse of <see cref="RowsGatherComplex2"/>.</summary>
        /// <param name="buf">The batch buffer as doubles, 4 per element.</param>
        /// <param name="lines">The two rows' first elements.</param>
        /// <param name="n">The elements per row.</param>
        private static void RowsScatterComplex2(double* buf, Complex** lines, long n)
        {
            var a = (double*)lines[0];
            var b = (double*)lines[1];
            for (long k = 0; k < n; k++)
            {
                Transpose2(Vector128.Load(buf + 4 * k), Vector128.Load(buf + 4 * k + 2), out Vector128<double> ra, out Vector128<double> rb);
                ra.Store(a + 2 * k);
                rb.Store(b + 2 * k);
            }
        }

        /// <summary>Gathers two float64 rows into the two-lane real batch buffer (point <c>k</c>: <c>[a_k b_k]</c>), two
        ///     points per 2x2 transpose.</summary>
        /// <param name="buf">The batch buffer as doubles, 2 per point.</param>
        /// <param name="lines">The two rows' first points.</param>
        /// <param name="ncopy">The points to read per row.</param>
        private static void RowsGatherReal2(double* buf, double** lines, long ncopy)
        {
            double* a = lines[0], b = lines[1];
            long k = 0;
            for (; k + 2 <= ncopy; k += 2)
            {
                Transpose2(Vector128.Load(a + k), Vector128.Load(b + k), out Vector128<double> p0, out Vector128<double> p1);
                p0.Store(buf + 2 * k);
                p1.Store(buf + 2 * k + 2);
            }
            for (; k < ncopy; k++)
            {
                buf[2 * k] = a[k];
                buf[2 * k + 1] = b[k];
            }
        }

        /// <summary>The inverse of <see cref="RowsGatherReal2"/>.</summary>
        /// <param name="buf">The batch buffer as doubles, 2 per point.</param>
        /// <param name="lines">The two rows' first points.</param>
        /// <param name="nout">The points per row.</param>
        private static void RowsScatterReal2(double* buf, double** lines, long nout)
        {
            double* a = lines[0], b = lines[1];
            long k = 0;
            for (; k + 2 <= nout; k += 2)
            {
                Transpose2(Vector128.Load(buf + 2 * k), Vector128.Load(buf + 2 * k + 2), out Vector128<double> ra, out Vector128<double> rb);
                ra.Store(a + k);
                rb.Store(b + k);
            }
            for (; k < nout; k++)
            {
                a[k] = buf[2 * k];
                b[k] = buf[2 * k + 1];
            }
        }

        /// <summary>
        ///     Unpacks the two-lane real batch buffer's FFTPACK half-complex results into two complex128 rows:
        ///     <c>(R0, 0)</c>, the pairs <c>(Rk, Ik)</c> one 2x2 transpose each (pair <c>k</c>'s real register is point
        ///     <c>2k - 1</c>, its imaginary one point <c>2k</c>), and for an even length <c>(R(n/2), 0)</c>; the zero
        ///     imaginary parts are +0.0 as <c>new Complex(x, 0.0)</c> writes them.
        /// </summary>
        /// <param name="buf">The batch buffer as doubles, 2 per point.</param>
        /// <param name="lines">The two rows' first outputs.</param>
        /// <param name="npts">The transform length.</param>
        /// <param name="half">The complex pairs between the two real terms, <c>(npts - 1) / 2</c>.</param>
        private static void RowsScatterHalfComplex2(double* buf, Complex** lines, long npts, long half)
        {
            var a = (double*)lines[0];
            var b = (double*)lines[1];
            a[0] = buf[0]; a[1] = 0.0;
            b[0] = buf[1]; b[1] = 0.0;
            for (long kk = 1; kk <= half; kk++)
            {
                Transpose2(Vector128.Load(buf + 2 * (2 * kk - 1)), Vector128.Load(buf + 2 * (2 * kk)),
                    out Vector128<double> ra, out Vector128<double> rb);
                ra.Store(a + 2 * kk);
                rb.Store(b + 2 * kk);
            }
            if ((npts & 1) == 0)
            {
                long o = 2 * (npts / 2);
                a[o] = buf[2 * (npts - 1)]; a[o + 1] = 0.0;
                b[o] = buf[2 * (npts - 1) + 1]; b[o + 1] = 0.0;
            }
        }

        /// <summary>
        ///     Packs two complex128 rows of half spectra into the two-lane real batch buffer in FFTPACK half-complex order:
        ///     the zero-frequency real parts, the pairs <c>1 .. ncopy</c> one 2x2 transpose each, zeros for the pairs past
        ///     the operand, and for an even length the Nyquist real parts (or zero when the operand stops short of them).
        /// </summary>
        /// <param name="buf">The batch buffer as doubles, 2 per point.</param>
        /// <param name="lines">The two rows' first elements.</param>
        /// <param name="nin">The operand's length along the axis.</param>
        /// <param name="nout">The output length.</param>
        /// <param name="half">The complex pairs between the two real terms, <c>(nout - 1) / 2</c>.</param>
        /// <param name="ncopy">The pairs read from the operand.</param>
        private static void RowsGatherHalfComplex2(double* buf, Complex** lines, long nin, long nout, long half, long ncopy)
        {
            var a = (double*)lines[0];
            var b = (double*)lines[1];
            buf[0] = nin >= 1 ? a[0] : 0.0;
            buf[1] = nin >= 1 ? b[0] : 0.0;
            if (nout <= 1)
                return;
            for (long kk = 1; kk <= ncopy; kk++)
            {
                Transpose2(Vector128.Load(a + 2 * kk), Vector128.Load(b + 2 * kk), out Vector128<double> re, out Vector128<double> im);
                re.Store(buf + 2 * (2 * kk - 1));
                im.Store(buf + 2 * (2 * kk));
            }
            for (long kk = ncopy + 1; kk <= half; kk++)
            {
                double* e = buf + 2 * (2 * kk - 1);
                e[0] = 0.0; e[1] = 0.0; e[2] = 0.0; e[3] = 0.0;
            }
            if ((nout & 1) == 0)
            {
                double* e = buf + 2 * (nout - 1);
                if (nout / 2 >= nin) { e[0] = 0.0; e[1] = 0.0; }
                else
                {
                    long o = 2 * (nout / 2);
                    e[0] = a[o]; e[1] = b[o];
                }
            }
        }

        /// <summary>
        ///     Gathers four complex128 rows into the complex batch buffer (element <c>k</c>: the four real parts, then the
        ///     four imaginary parts), two elements per step: each row's two complex values come in as one load, and
        ///     unpacking pairs of rows then exchanging 128-bit halves yields the real and imaginary registers of both
        ///     elements.
        /// </summary>
        /// <param name="buf">The batch buffer as doubles, 8 per element.</param>
        /// <param name="lines">The four rows' first elements.</param>
        /// <param name="ncopy">The elements to read per row.</param>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static void RowsGatherComplex4(double* buf, Complex** lines, long ncopy)
        {
            var a = (double*)lines[0];
            var b = (double*)lines[1];
            var c = (double*)lines[2];
            var d = (double*)lines[3];
            long k = 0;
            for (; k + 2 <= ncopy; k += 2)
            {
                long o = 2 * k;
                // A = [ar0 ai0 ar1 ai1], ... for rows a-d.
                Vector256<double> va = Avx.LoadVector256(a + o), vb = Avx.LoadVector256(b + o);
                Vector256<double> vc = Avx.LoadVector256(c + o), vd = Avx.LoadVector256(d + o);
                Vector256<double> t0 = Avx.UnpackLow(va, vb);    // [ar0 br0 ar1 br1]
                Vector256<double> t1 = Avx.UnpackHigh(va, vb);   // [ai0 bi0 ai1 bi1]
                Vector256<double> t2 = Avx.UnpackLow(vc, vd);    // [cr0 dr0 cr1 dr1]
                Vector256<double> t3 = Avx.UnpackHigh(vc, vd);   // [ci0 di0 ci1 di1]
                double* e = buf + 8 * k;
                Avx.Store(e, Avx.Permute2x128(t0, t2, 0x20));      // element k real parts
                Avx.Store(e + 4, Avx.Permute2x128(t1, t3, 0x20));  // element k imaginary parts
                Avx.Store(e + 8, Avx.Permute2x128(t0, t2, 0x31));  // element k + 1 real parts
                Avx.Store(e + 12, Avx.Permute2x128(t1, t3, 0x31)); // element k + 1 imaginary parts
            }
            for (; k < ncopy; k++)
            {
                double* e = buf + 8 * k;
                long o = 2 * k;
                e[0] = a[o]; e[1] = b[o]; e[2] = c[o]; e[3] = d[o];
                e[4] = a[o + 1]; e[5] = b[o + 1]; e[6] = c[o + 1]; e[7] = d[o + 1];
            }
        }

        /// <summary>The inverse of <see cref="RowsGatherComplex4"/>: writes the complex batch buffer back as four
        ///     complex128 rows, two elements per step.</summary>
        /// <param name="buf">The batch buffer as doubles, 8 per element.</param>
        /// <param name="lines">The four rows' first elements.</param>
        /// <param name="n">The elements per row.</param>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static void RowsScatterComplex4(double* buf, Complex** lines, long n)
        {
            var a = (double*)lines[0];
            var b = (double*)lines[1];
            var c = (double*)lines[2];
            var d = (double*)lines[3];
            long k = 0;
            for (; k + 2 <= n; k += 2)
            {
                double* e = buf + 8 * k;
                Vector256<double> re0 = Avx.LoadVector256(e), im0 = Avx.LoadVector256(e + 4);
                Vector256<double> re1 = Avx.LoadVector256(e + 8), im1 = Avx.LoadVector256(e + 12);
                Vector256<double> t0 = Avx.Permute2x128(re0, re1, 0x20);   // [ar0 br0 ar1 br1]
                Vector256<double> t2 = Avx.Permute2x128(re0, re1, 0x31);   // [cr0 dr0 cr1 dr1]
                Vector256<double> t1 = Avx.Permute2x128(im0, im1, 0x20);   // [ai0 bi0 ai1 bi1]
                Vector256<double> t3 = Avx.Permute2x128(im0, im1, 0x31);   // [ci0 di0 ci1 di1]
                long o = 2 * k;
                Avx.Store(a + o, Avx.UnpackLow(t0, t1));    // [ar0 ai0 ar1 ai1]
                Avx.Store(b + o, Avx.UnpackHigh(t0, t1));
                Avx.Store(c + o, Avx.UnpackLow(t2, t3));
                Avx.Store(d + o, Avx.UnpackHigh(t2, t3));
            }
            for (; k < n; k++)
            {
                double* e = buf + 8 * k;
                long o = 2 * k;
                a[o] = e[0]; b[o] = e[1]; c[o] = e[2]; d[o] = e[3];
                a[o + 1] = e[4]; b[o + 1] = e[5]; c[o + 1] = e[6]; d[o + 1] = e[7];
            }
        }

        /// <summary>
        ///     The 4x4 transpose of four rows of four doubles: register <c>i</c> of the result holds element <c>i</c> of
        ///     every row. Its own inverse, so it serves both the real gather and the real scatter.
        /// </summary>
        /// <param name="a">Row 0 in, element 0 of every row out.</param>
        /// <param name="b">Row 1 in, element 1 out.</param>
        /// <param name="c">Row 2 in, element 2 out.</param>
        /// <param name="d">Row 3 in, element 3 out.</param>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void Transpose4(ref Vector256<double> a, ref Vector256<double> b, ref Vector256<double> c, ref Vector256<double> d)
        {
            Vector256<double> t0 = Avx.UnpackLow(a, b);    // [a0 b0 a2 b2]
            Vector256<double> t1 = Avx.UnpackHigh(a, b);   // [a1 b1 a3 b3]
            Vector256<double> t2 = Avx.UnpackLow(c, d);    // [c0 d0 c2 d2]
            Vector256<double> t3 = Avx.UnpackHigh(c, d);   // [c1 d1 c3 d3]
            a = Avx.Permute2x128(t0, t2, 0x20);            // [a0 b0 c0 d0]
            b = Avx.Permute2x128(t1, t3, 0x20);            // [a1 b1 c1 d1]
            c = Avx.Permute2x128(t0, t2, 0x31);            // [a2 b2 c2 d2]
            d = Avx.Permute2x128(t1, t3, 0x31);            // [a3 b3 c3 d3]
        }

        /// <summary>Gathers four float64 rows into the real batch buffer (point <c>k</c>: one register of the four rows'
        ///     values), four points per step through <see cref="Transpose4"/>.</summary>
        /// <param name="buf">The batch buffer as doubles, 4 per point.</param>
        /// <param name="lines">The four rows' first points.</param>
        /// <param name="ncopy">The points to read per row.</param>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static void RowsGatherReal4(double* buf, double** lines, long ncopy)
        {
            double* a = lines[0], b = lines[1], c = lines[2], d = lines[3];
            long k = 0;
            for (; k + 4 <= ncopy; k += 4)
            {
                Vector256<double> va = Avx.LoadVector256(a + k), vb = Avx.LoadVector256(b + k);
                Vector256<double> vc = Avx.LoadVector256(c + k), vd = Avx.LoadVector256(d + k);
                Transpose4(ref va, ref vb, ref vc, ref vd);
                double* e = buf + 4 * k;
                Avx.Store(e, va);
                Avx.Store(e + 4, vb);
                Avx.Store(e + 8, vc);
                Avx.Store(e + 12, vd);
            }
            for (; k < ncopy; k++)
            {
                double* e = buf + 4 * k;
                e[0] = a[k]; e[1] = b[k]; e[2] = c[k]; e[3] = d[k];
            }
        }

        /// <summary>The inverse of <see cref="RowsGatherReal4"/>: writes the real batch buffer back as four float64
        ///     rows.</summary>
        /// <param name="buf">The batch buffer as doubles, 4 per point.</param>
        /// <param name="lines">The four rows' first points.</param>
        /// <param name="nout">The points per row.</param>
        private static void RowsScatterReal4(double* buf, double** lines, long nout)
        {
            double* a = lines[0], b = lines[1], c = lines[2], d = lines[3];
            long k = 0;
            for (; k + 4 <= nout; k += 4)
            {
                double* e = buf + 4 * k;
                Vector256<double> va = Avx.LoadVector256(e), vb = Avx.LoadVector256(e + 4);
                Vector256<double> vc = Avx.LoadVector256(e + 8), vd = Avx.LoadVector256(e + 12);
                Transpose4(ref va, ref vb, ref vc, ref vd);
                Avx.Store(a + k, va);
                Avx.Store(b + k, vb);
                Avx.Store(c + k, vc);
                Avx.Store(d + k, vd);
            }
            for (; k < nout; k++)
            {
                double* e = buf + 4 * k;
                a[k] = e[0]; b[k] = e[1]; c[k] = e[2]; d[k] = e[3];
            }
        }

        /// <summary>
        ///     Unpacks the real batch buffer's FFTPACK half-complex results into four complex128 rows: <c>(R0, 0)</c>,
        ///     then the pairs <c>(Rk, Ik)</c> two at a time through the complex row transposition (the real register of
        ///     pair <c>k</c> is point <c>2k - 1</c>, the imaginary one point <c>2k</c>), then for an even length
        ///     <c>(R(n/2), 0)</c>; the zero imaginary parts are +0.0 as <c>new Complex(x, 0.0)</c> writes them.
        /// </summary>
        /// <param name="buf">The batch buffer as doubles, 4 per point.</param>
        /// <param name="lines">The four rows' first outputs.</param>
        /// <param name="npts">The transform length.</param>
        /// <param name="half">The complex pairs between the two real terms, <c>(npts - 1) / 2</c>.</param>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static void RowsScatterHalfComplex4(double* buf, Complex** lines, long npts, long half)
        {
            var a = (double*)lines[0];
            var b = (double*)lines[1];
            var c = (double*)lines[2];
            var d = (double*)lines[3];
            a[0] = buf[0]; a[1] = 0.0;
            b[0] = buf[1]; b[1] = 0.0;
            c[0] = buf[2]; c[1] = 0.0;
            d[0] = buf[3]; d[1] = 0.0;
            long kk = 1;
            for (; kk + 2 <= half + 1; kk += 2)
            {
                // Pairs kk and kk + 1: real parts at points 2kk - 1 and 2kk + 1, imaginary parts at 2kk and 2kk + 2.
                double* e = buf + 4 * (2 * kk - 1);
                Vector256<double> re0 = Avx.LoadVector256(e), im0 = Avx.LoadVector256(e + 4);
                Vector256<double> re1 = Avx.LoadVector256(e + 8), im1 = Avx.LoadVector256(e + 12);
                Vector256<double> t0 = Avx.Permute2x128(re0, re1, 0x20);
                Vector256<double> t2 = Avx.Permute2x128(re0, re1, 0x31);
                Vector256<double> t1 = Avx.Permute2x128(im0, im1, 0x20);
                Vector256<double> t3 = Avx.Permute2x128(im0, im1, 0x31);
                long o = 2 * kk;
                Avx.Store(a + o, Avx.UnpackLow(t0, t1));
                Avx.Store(b + o, Avx.UnpackHigh(t0, t1));
                Avx.Store(c + o, Avx.UnpackLow(t2, t3));
                Avx.Store(d + o, Avx.UnpackHigh(t2, t3));
            }
            for (; kk <= half; kk++)
            {
                double* e = buf + 4 * (2 * kk - 1);
                long o = 2 * kk;
                a[o] = e[0]; b[o] = e[1]; c[o] = e[2]; d[o] = e[3];
                a[o + 1] = e[4]; b[o + 1] = e[5]; c[o + 1] = e[6]; d[o + 1] = e[7];
            }
            if ((npts & 1) == 0)
            {
                double* e = buf + 4 * (npts - 1);
                long o = 2 * (npts / 2);
                a[o] = e[0]; a[o + 1] = 0.0;
                b[o] = e[1]; b[o + 1] = 0.0;
                c[o] = e[2]; c[o + 1] = 0.0;
                d[o] = e[3]; d[o + 1] = 0.0;
            }
        }

        /// <summary>
        ///     Packs four complex128 rows of half spectra into the real batch buffer in FFTPACK half-complex order: the
        ///     zero-frequency real parts, the pairs <c>1 .. ncopy</c> two at a time through the complex row transposition,
        ///     zeros for the pairs past the operand, and for an even length the Nyquist real parts (or zero when the
        ///     operand stops short of them).
        /// </summary>
        /// <param name="buf">The batch buffer as doubles, 4 per point.</param>
        /// <param name="lines">The four rows' first elements.</param>
        /// <param name="nin">The operand's length along the axis.</param>
        /// <param name="nout">The output length.</param>
        /// <param name="half">The complex pairs between the two real terms, <c>(nout - 1) / 2</c>.</param>
        /// <param name="ncopy">The pairs read from the operand.</param>
        private static void RowsGatherHalfComplex4(double* buf, Complex** lines, long nin, long nout, long half, long ncopy)
        {
            var a = (double*)lines[0];
            var b = (double*)lines[1];
            var c = (double*)lines[2];
            var d = (double*)lines[3];
            if (nin >= 1) { buf[0] = a[0]; buf[1] = b[0]; buf[2] = c[0]; buf[3] = d[0]; }
            else { buf[0] = 0.0; buf[1] = 0.0; buf[2] = 0.0; buf[3] = 0.0; }
            if (nout <= 1)
                return;
            long kk = 1;
            for (; kk + 2 <= ncopy + 1; kk += 2)
            {
                long o = 2 * kk;
                Vector256<double> va = Avx.LoadVector256(a + o), vb = Avx.LoadVector256(b + o);
                Vector256<double> vc = Avx.LoadVector256(c + o), vd = Avx.LoadVector256(d + o);
                Vector256<double> t0 = Avx.UnpackLow(va, vb);
                Vector256<double> t1 = Avx.UnpackHigh(va, vb);
                Vector256<double> t2 = Avx.UnpackLow(vc, vd);
                Vector256<double> t3 = Avx.UnpackHigh(vc, vd);
                double* e = buf + 4 * (2 * kk - 1);
                Avx.Store(e, Avx.Permute2x128(t0, t2, 0x20));       // pair kk real parts (point 2kk - 1)
                Avx.Store(e + 4, Avx.Permute2x128(t1, t3, 0x20));   // pair kk imaginary parts (point 2kk)
                Avx.Store(e + 8, Avx.Permute2x128(t0, t2, 0x31));   // pair kk + 1 real parts
                Avx.Store(e + 12, Avx.Permute2x128(t1, t3, 0x31));  // pair kk + 1 imaginary parts
            }
            for (; kk <= ncopy; kk++)
            {
                double* e = buf + 4 * (2 * kk - 1);
                long o = 2 * kk;
                e[0] = a[o]; e[1] = b[o]; e[2] = c[o]; e[3] = d[o];
                e[4] = a[o + 1]; e[5] = b[o + 1]; e[6] = c[o + 1]; e[7] = d[o + 1];
            }
            for (kk = ncopy + 1; kk <= half; kk++)
            {
                double* e = buf + 4 * (2 * kk - 1);
                for (int j = 0; j < 8; j++) e[j] = 0.0;
            }
            if ((nout & 1) == 0)
            {
                double* e = buf + 4 * (nout - 1);
                if (nout / 2 >= nin) { e[0] = 0.0; e[1] = 0.0; e[2] = 0.0; e[3] = 0.0; }
                else
                {
                    long o = 2 * (nout / 2);
                    e[0] = a[o]; e[1] = b[o]; e[2] = c[o]; e[3] = d[o];
                }
            }
        }
    }
}
