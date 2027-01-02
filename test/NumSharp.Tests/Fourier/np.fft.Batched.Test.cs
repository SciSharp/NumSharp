using System;
using System.Collections.Generic;
using System.Numerics;
using NumSharp.Backends;
using NumSharp.Fourier;

namespace NumSharp.Tests.Fourier
{
    /// <summary>
    ///     The batched pocketfft path (numpy's vectorized general_nd / general_r2c / general_c2r, here
    ///     <see cref="FftBatch{TS}"/> over <see cref="Vector{T}.Count"/> lines and the driver's batched runners) against
    ///     the per-line scalar path it replaces for multi-line transforms: every engine, every plan kind (FFTPACK codelets,
    ///     the generic passes, Bluestein), every driver layout choice (side-by-side sweeps, AVX row movers, lane-by-lane
    ///     moves, short last groups, in-place N-D passes) must give the scalar path's bytes. The scalar path is the one the
    ///     NumPy-valued FFT suites and the oracle's fft corpus pin to NumPy, so equality here carries their parity over.
    ///     NaN payloads and signs are compared as "both NaN": the FFT contract leaves them open (the oracle's BitDiff
    ///     tokenizes NaN for every fft op).
    /// </summary>
    /// <remarks>
    ///     Each comparison flips a thread-static hook (<see cref="PocketFFTDriver.DisableBatchedRun"/>,
    ///     <see cref="PocketFFTDriver.DisableSweeps"/>, <see cref="PocketFFTDriver.DisableRowMovers"/>) on this test's own
    ///     thread, so the parallel suite never sees it, and checks the matching counter so a route that silently stopped
    ///     engaging fails instead of comparing the scalar path with itself.
    /// </remarks>
    [TestClass]
    public class FftBatchedEngineTests
    {
        /// <summary>
        ///     Lengths covering every complex codelet (2, 3, 4, 5, 7, 8, 11), every real codelet, the generic passes with
        ///     one element per row (13, 17, 31, 79, 97), an even number (158 = 2 x 79, 316 = 4 x 79) and an odd number
        ///     (85 = 5 x 17, 237 = 3 x 79) - the two-element loops of the generic passes and their single-element tail -
        ///     a real generic radix above the stack and term-table limit of 256 (514 = 2 x 257: its tables come from the
        ///     heap and its walk runs inline; the complex plan of 514 is Bluestein), Bluestein plans (101, 331, 1009), and
        ///     the length-1 plan.
        /// </summary>
        private static readonly long[] Lengths =
        {
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 20, 22, 24, 25, 27, 31, 32, 33, 36, 49, 64, 77, 79, 85,
            97, 100, 101, 121, 128, 143, 158, 210, 237, 243, 256, 316, 331, 514, 1000, 1009,
        };

        /// <summary>True when both doubles have the same bits, or both are NaN (payload and sign left open).</summary>
        /// <param name="a">One value.</param>
        /// <param name="b">The other.</param>
        /// <returns>The comparison.</returns>
        private static bool Same(double a, double b)
            => BitConverter.DoubleToInt64Bits(a) == BitConverter.DoubleToInt64Bits(b) || (double.IsNaN(a) && double.IsNaN(b));

        /// <summary>True when both floats have the same bits, or both are NaN.</summary>
        /// <param name="a">One value.</param>
        /// <param name="b">The other.</param>
        /// <returns>The comparison.</returns>
        private static bool Same(float a, float b)
            => BitConverter.SingleToInt32Bits(a) == BitConverter.SingleToInt32Bits(b) || (float.IsNaN(a) && float.IsNaN(b));

        /// <summary>
        ///     Random values in [-1, 1) with occasional signed zeros and extreme magnitudes (so sign-of-zero handling and
        ///     overflow to infinity are exercised).
        /// </summary>
        /// <param name="rng">The generator.</param>
        /// <param name="count">How many values.</param>
        /// <returns>The values.</returns>
        private static double[] Values(System.Random rng, long count)
        {
            var v = new double[count];
            for (long i = 0; i < count; i++)
            {
                int r = rng.Next(40);
                v[i] = r switch { 0 => 0.0, 1 => -0.0, 2 => 1e300, 3 => -1e-300, _ => rng.NextDouble() * 2 - 1 };
            }
            return v;
        }

        // ================================ engine level ================================

        /// <summary>
        ///     <see cref="IBatchedComplexPlan{TS}.ExecBatch"/> of every complex plan gives each lane the bits of the scalar
        ///     <c>Exec</c> of that line: double and float, both directions, a unit and a non-unit factor, a short group
        ///     (zero lanes), and the result left in place or in the scratch.
        /// </summary>
        [TestMethod]
        public unsafe void ComplexPlans_BatchMatchesScalarExecPerLane()
        {
            var rng = new System.Random(11);
            foreach (long n in Lengths)
                foreach (bool fwd in new[] { true, false })
                    foreach (double fct in new[] { 1.0, 0.37 })
                    {
                        // double: lines = width + 1 gives one full group and one short group.
                        {
                            var plan = new PocketFFTComplexPlan(n);
                            int w = Vector<double>.Count, lines = w + 1;
                            double[] data = Values(rng, lines * n * 2);
                            var expect = (double[])data.Clone();
                            fixed (double* e = expect)
                                for (int l = 0; l < lines; l++) plan.Exec((Cmplx*)(e + l * n * 2), fct, fwd);
                            var ip = (IBatchedComplexPlan<double>)plan;
                            var buf = new FftBatch<double>.C[n];
                            var scr = new FftBatch<double>.C[ip.BatchScratchLength];
                            fixed (FftBatch<double>.C* b = buf, s = scr)
                            fixed (double* src = data)
                            {
                                var bs = (double*)b;
                                for (int g = 0; g < lines; g += w)
                                {
                                    for (long k = 0; k < n; k++)
                                        for (int j = 0; j < w; j++)
                                        {
                                            int l = g + j;
                                            bs[2 * k * w + j] = l < lines ? src[(l * n + k) * 2] : 0;
                                            bs[(2 * k + 1) * w + j] = l < lines ? src[(l * n + k) * 2 + 1] : 0;
                                        }
                                    var rb = (double*)ip.ExecBatch(b, s, fct, fwd, resultMayStayInScratch: g > 0);
                                    for (long k = 0; k < n; k++)
                                        for (int j = 0; j < w && g + j < lines; j++)
                                        {
                                            int l = g + j;
                                            Assert.IsTrue(Same(rb[2 * k * w + j], expect[(l * n + k) * 2]) && Same(rb[(2 * k + 1) * w + j], expect[(l * n + k) * 2 + 1]),
                                                $"double n={n} fwd={fwd} fct={fct} line {l} element {k}");
                                        }
                                }
                            }
                        }
                        // float: the complex64 engine.
                        {
                            var plan = new PocketFFTComplexPlanF(n);
                            int w = Vector<float>.Count, lines = w + 1;
                            double[] dv = Values(rng, lines * n * 2);
                            var data = new float[dv.Length];
                            for (int i = 0; i < dv.Length; i++) data[i] = (float)dv[i];
                            var expect = (float[])data.Clone();
                            fixed (float* e = expect)
                                for (int l = 0; l < lines; l++) plan.Exec((CmplxF*)(e + l * n * 2), (float)fct, fwd);
                            var ip = (IBatchedComplexPlan<float>)plan;
                            var buf = new FftBatch<float>.C[n];
                            var scr = new FftBatch<float>.C[ip.BatchScratchLength];
                            fixed (FftBatch<float>.C* b = buf, s = scr)
                            fixed (float* src = data)
                            {
                                var bs = (float*)b;
                                for (int g = 0; g < lines; g += w)
                                {
                                    for (long k = 0; k < n; k++)
                                        for (int j = 0; j < w; j++)
                                        {
                                            int l = g + j;
                                            bs[2 * k * w + j] = l < lines ? src[(l * n + k) * 2] : 0;
                                            bs[(2 * k + 1) * w + j] = l < lines ? src[(l * n + k) * 2 + 1] : 0;
                                        }
                                    var rb = (float*)ip.ExecBatch(b, s, (float)fct, fwd, resultMayStayInScratch: g > 0);
                                    for (long k = 0; k < n; k++)
                                        for (int j = 0; j < w && g + j < lines; j++)
                                        {
                                            int l = g + j;
                                            Assert.IsTrue(Same(rb[2 * k * w + j], expect[(l * n + k) * 2]) && Same(rb[(2 * k + 1) * w + j], expect[(l * n + k) * 2 + 1]),
                                                $"float n={n} fwd={fwd} fct={fct} line {l} element {k}");
                                        }
                                }
                            }
                        }
                    }
        }

        /// <summary>
        ///     <see cref="IBatchedRealPlan{TS}.ExecBatch"/> of every real plan (FFTPACK and Bluestein) gives each lane the
        ///     bits of the scalar <c>Exec</c>: both directions, both factors, double and float, short groups, the result in
        ///     place or in the scratch.
        /// </summary>
        [TestMethod]
        public unsafe void RealPlans_BatchMatchesScalarExecPerLane()
        {
            var rng = new System.Random(13);
            foreach (long n in Lengths)
                foreach (bool r2hc in new[] { true, false })
                    foreach (double fct in new[] { 1.0, 0.37 })
                    {
                        {
                            var plan = new PocketFFTRealPlan(n);
                            int w = Vector<double>.Count, lines = w + 2;
                            double[] data = Values(rng, lines * n);
                            var expect = (double[])data.Clone();
                            fixed (double* e = expect)
                                for (int l = 0; l < lines; l++) plan.Exec(e + l * n, fct, r2hc);
                            var ip = (IBatchedRealPlan<double>)plan;
                            var buf = new Vector<double>[n];
                            var scr = new FftBatch<double>.C[System.Math.Max(1, ip.BatchScratchLength)];
                            fixed (Vector<double>* b = buf)
                            fixed (FftBatch<double>.C* s = scr)
                            fixed (double* src = data)
                            {
                                var bs = (double*)b;
                                for (int g = 0; g < lines; g += w)
                                {
                                    for (long k = 0; k < n; k++)
                                        for (int j = 0; j < w; j++) { int l = g + j; bs[k * w + j] = l < lines ? src[l * n + k] : 0; }
                                    var rb = (double*)ip.ExecBatch(b, s, fct, r2hc, resultMayStayInScratch: g > 0);
                                    for (long k = 0; k < n; k++)
                                        for (int j = 0; j < w && g + j < lines; j++)
                                            Assert.IsTrue(Same(rb[k * w + j], expect[(g + j) * n + k]), $"double n={n} r2hc={r2hc} fct={fct} line {g + j} point {k}");
                                }
                            }
                        }
                        {
                            var plan = new PocketFFTRealPlanF(n);
                            int w = Vector<float>.Count, lines = w + 2;
                            double[] dv = Values(rng, lines * n);
                            var data = new float[dv.Length];
                            for (int i = 0; i < dv.Length; i++) data[i] = (float)dv[i];
                            var expect = (float[])data.Clone();
                            fixed (float* e = expect)
                                for (int l = 0; l < lines; l++) plan.Exec(e + l * n, (float)fct, r2hc);
                            var ip = (IBatchedRealPlan<float>)plan;
                            var buf = new Vector<float>[n];
                            var scr = new FftBatch<float>.C[System.Math.Max(1, ip.BatchScratchLength)];
                            fixed (Vector<float>* b = buf)
                            fixed (FftBatch<float>.C* s = scr)
                            fixed (float* src = data)
                            {
                                var bs = (float*)b;
                                for (int g = 0; g < lines; g += w)
                                {
                                    for (long k = 0; k < n; k++)
                                        for (int j = 0; j < w; j++) { int l = g + j; bs[k * w + j] = l < lines ? src[l * n + k] : 0; }
                                    var rb = (float*)ip.ExecBatch(b, s, (float)fct, r2hc, resultMayStayInScratch: g > 0);
                                    for (long k = 0; k < n; k++)
                                        for (int j = 0; j < w && g + j < lines; j++)
                                            Assert.IsTrue(Same(rb[k * w + j], expect[(g + j) * n + k]), $"float n={n} r2hc={r2hc} fct={fct} line {g + j} point {k}");
                                }
                            }
                        }
                    }
        }

        /// <summary>
        ///     <see cref="FftTermIndex"/> holds exactly pocketfft's term walk of the generic passes (<c>iang += l</c>,
        ///     wrapped past the radix with radfg's <c>&gt;=</c> or passg / radbg's <c>&gt;</c>) for every pair and term,
        ///     refuses a radix outside 3..<see cref="FftTermIndex.MaxRadix"/>, and the length the plan tests use for the
        ///     inline-walk fallback (514) really reaches a real generic radix above that limit.
        /// </summary>
        [TestMethod]
        public void TermIndexTables_HoldPocketfftsWalk()
        {
            foreach (long ip in new long[] { 7, 13, 17, 31, 79, 97, 251 })
                foreach (bool wrapAtIp in new[] { true, false })
                {
                    int[] table = FftTermIndex.Get(ip, wrapAtIp);
                    long ipph = (ip + 1) / 2;
                    Assert.AreEqual(ipph * ipph, table.Length, $"ip={ip}: one row per pair, one column per term");
                    for (long l = 1; l < ipph; ++l)
                        for (long j = 3, iang = 2 * l; j < ipph; ++j)
                        {
                            iang += l;
                            if (wrapAtIp ? iang >= ip : iang > ip) iang -= ip;
                            Assert.AreEqual(iang, table[l * ipph + j], $"ip={ip} wrapAtIp={wrapAtIp} l={l} j={j}");
                        }
                }
            Assert.ThrowsException<ArgumentOutOfRangeException>(() => FftTermIndex.Get(FftTermIndex.MaxRadix + 1, true));
            Assert.ThrowsException<ArgumentOutOfRangeException>(() => FftTermIndex.Get(2, false));

            // 514 = 2 x 257: an FFTPACK real plan (its cost beats Bluestein's) whose generic radix 257 has no table, so
            // RealPlans_BatchMatchesScalarExecPerLane covers the heap-allocated tables and the inline walk.
            var plan = (IRfftpData<double>)new Rfftp(514);
            bool sawLargeRadix = false;
            for (int k = 0; k < plan.FactorCount; k++)
                sawLargeRadix |= plan.FactorAt(k) > FftTermIndex.MaxRadix;
            Assert.IsTrue(sawLargeRadix, "514's real plan has a generic factor above the table limit");
        }

        // ================================ driver level ================================

        /// <summary>Asserts two results have the same shape, dtype and element bits (NaN tokenized).</summary>
        /// <param name="expected">The reference result.</param>
        /// <param name="actual">The result under test.</param>
        /// <param name="label">The case, for the failure message.</param>
        private static void AssertSameBits(NDArray expected, NDArray actual, string label)
        {
            CollectionAssert.AreEqual(expected.shape, actual.shape, $"{label}: shape");
            Assert.AreEqual(expected.typecode, actual.typecode, $"{label}: dtype");
            if (expected.typecode == NPTypeCode.Complex)
            {
                Complex[] x = expected.flatten().ToArray<Complex>(), y = actual.flatten().ToArray<Complex>();
                for (int i = 0; i < x.Length; i++)
                    Assert.IsTrue(Same(x[i].Real, y[i].Real) && Same(x[i].Imaginary, y[i].Imaginary), $"{label}: element {i} {x[i]} vs {y[i]}");
            }
            else
            {
                double[] x = expected.astype(np.float64).flatten().ToArray<double>(), y = actual.astype(np.float64).flatten().ToArray<double>();
                for (int i = 0; i < x.Length; i++)
                    Assert.IsTrue(Same(x[i], y[i]), $"{label}: element {i} {x[i]} vs {y[i]}");
            }
        }

        /// <summary>A seeded complex128 array of the given shape.</summary>
        /// <param name="seed">The seed.</param>
        /// <param name="shape">The shape.</param>
        /// <returns>The array.</returns>
        private static NDArray ComplexInput(int seed, params long[] shape)
        {
            var rs = np.random.RandomState(seed);
            using var re = rs.standard_normal(shape);
            using var im = rs.standard_normal(shape);
            double[] r = re.flatten().ToArray<double>(), i = im.flatten().ToArray<double>();
            var values = new Complex[r.Length];
            for (int k = 0; k < r.Length; k++) values[k] = new Complex(r[k], i[k]);
            using var flat = np.array(values);
            return flat.reshape(shape).copy();
        }

        /// <summary>A seeded float64 array of the given shape.</summary>
        /// <param name="seed">The seed.</param>
        /// <param name="shape">The shape.</param>
        /// <returns>The array.</returns>
        private static NDArray RealInput(int seed, params long[] shape) => np.random.RandomState(seed).standard_normal(shape);

        /// <summary>
        ///     The transforms the driver tests sweep, each a fresh call over fresh inputs: every kind (fft, ifft, rfft,
        ///     irfft with short / long / odd lengths, hfft, ihfft, the 2-D and N-D forms) over C, F, transposed, strided,
        ///     reversed, offset (a view ending at its buffer's last element), broadcast and 3-D operands, with crop / pad
        ///     lengths, the three norms, float32 (the single-precision engine under ortho / forward), float16 and integer
        ///     inputs, a provided out, and out aliasing the input.
        /// </summary>
        /// <returns>(label, call) pairs.</returns>
        private static IEnumerable<(string, Func<NDArray>)> Cases()
        {
            foreach (int n in new[] { 2, 5, 8, 13, 31, 64, 79, 100, 316 })
            {
                int s = n;
                yield return ($"fft rows n={s}", () => np.fft.fft(ComplexInput(1, 9, s)));
                yield return ($"ifft rows ortho n={s}", () => np.fft.ifft(ComplexInput(2, 9, s), norm: "ortho"));
                yield return ($"fft cols n={s}", () => np.fft.fft(ComplexInput(3, s, 37), axis: 0));
                yield return ($"fft cols forward n={s}", () => np.fft.fft(ComplexInput(4, s, 6), axis: 0, norm: "forward"));
                yield return ($"fft F n={s}", () => np.fft.fft(np.asfortranarray(ComplexInput(5, 9, s))));
                yield return ($"fft T n={s}", () => np.fft.fft(ComplexInput(6, s, 9).T));
                yield return ($"fft strided n={s}", () => np.fft.fft(ComplexInput(7, 18, 2 * s)["::2, ::2"]));
                yield return ($"fft reversed n={s}", () => np.fft.fft(ComplexInput(8, 9, s)["::-1, ::-1"]));
                yield return ($"fft ends-at-last-element n={s}", () => np.fft.fft(ComplexInput(9, 10, s + 1)["1:, 1:"], axis: 0));
                yield return ($"fft crop n={s}", () => np.fft.fft(ComplexInput(10, 9, s), n: System.Math.Max(1, s / 2)));
                yield return ($"fft pad n={s}", () => np.fft.fft(ComplexInput(11, 9, s), n: s + 3));
                yield return ($"fft 3d mid axis n={s}", () => np.fft.fft(ComplexInput(12, 3, s, 5), axis: 1));
                yield return ($"rfft rows n={s}", () => np.fft.rfft(RealInput(13, 9, s)));
                yield return ($"rfft cols n={s}", () => np.fft.rfft(RealInput(14, s, 12), axis: 0));
                yield return ($"rfft pad n={s}", () => np.fft.rfft(RealInput(15, 9, s), n: 2 * s + 1));
                yield return ($"rfft strided n={s}", () => np.fft.rfft(RealInput(16, 7, 3 * s)[":, 1::3"]));
                yield return ($"irfft rows n={s}", () => np.fft.irfft(ComplexInput(17, 9, s)));
                yield return ($"irfft cols n={s}", () => np.fft.irfft(ComplexInput(18, s, 10), axis: 0));
                yield return ($"irfft odd n={s}", () => np.fft.irfft(ComplexInput(19, 9, s), n: 2 * s - 1));
                yield return ($"irfft short n={s}", () => np.fft.irfft(ComplexInput(20, 9, s), n: System.Math.Max(1, s / 2)));
                yield return ($"irfft long n={s}", () => np.fft.irfft(ComplexInput(21, 9, s), n: 3 * s + 2));
                yield return ($"hfft n={s}", () => np.fft.hfft(ComplexInput(22, 9, s)));
                yield return ($"ihfft n={s}", () => np.fft.ihfft(RealInput(23, 9, s)));
                yield return ($"fft2 n={s}", () => np.fft.fft2(ComplexInput(24, s, s)));
                yield return ($"ifft2 n={s}", () => np.fft.ifft2(ComplexInput(25, s, s + 1)));
                yield return ($"fft2 real F n={s}", () => np.fft.fft2(np.asfortranarray(RealInput(26, s, 7))));
                yield return ($"rfft2 n={s}", () => np.fft.rfft2(RealInput(27, s, s + 2)));
                yield return ($"irfft2 n={s}", () => np.fft.irfft2(ComplexInput(28, s + 1, s)));
                yield return ($"fftn 3d n={s}", () => np.fft.fftn(ComplexInput(29, 3, s, 5)));
                yield return ($"fftn s= n={s}", () => np.fft.fftn(ComplexInput(30, 4, s), s: new[] { 6, s + 1 }));
                yield return ($"rfftn 3d n={s}", () => np.fft.rfftn(RealInput(31, 4, 3, s)));
                yield return ($"irfftn 3d n={s}", () => np.fft.irfftn(ComplexInput(32, 4, s, 3)));
                yield return ($"fft broadcast rows n={s}", () => np.fft.fft(np.broadcast_to(ComplexInput(33, 1, s), new Shape(6, s))));
                yield return ($"fft broadcast cols n={s}", () => np.fft.fft(np.broadcast_to(ComplexInput(34, s, 1), new Shape(s, 6)), axis: 0));
                yield return ($"fft f32 ortho n={s}", () => np.fft.fft(RealInput(35, 5, s).astype(np.float32), norm: "ortho"));
                yield return ($"fft2 f32 forward n={s}", () => np.fft.fft2(RealInput(36, s, 6).astype(np.float32), norm: "forward"));
                yield return ($"rfft f32 ortho n={s}", () => np.fft.rfft(RealInput(37, 6, s).astype(np.float32), norm: "ortho"));
                yield return ($"rfft f32 cols n={s}", () => np.fft.rfft(RealInput(38, s, 6).astype(np.float32), axis: 0, norm: "forward"));
                yield return ($"irfft2 f32 n={s}", () => np.fft.irfft2(np.fft.rfft2(RealInput(39, 6, s).astype(np.float32)), norm: "ortho"));
                yield return ($"fft f16 n={s}", () => np.fft.fft(RealInput(40, 3, s).astype(np.float16)));
                yield return ($"fft int n={s}", () => np.fft.fft(np.arange(4 * s).reshape(4, s)));
                yield return ($"fft out= n={s}", () => { var o = np.empty(new Shape(5, s), np.complex128); np.fft.fft(ComplexInput(41, 5, s), @out: o); return o; });
                yield return ($"fft2 out= n={s}", () => { var o = np.empty(new Shape(s, 4), np.complex128); np.fft.fft2(ComplexInput(42, s, 4), @out: o); return o; });
                yield return ($"fft out=input n={s}", () => { var a = ComplexInput(43, 5, s); np.fft.fft(a, @out: a); return a; });
                yield return ($"fft two lines n={s}", () => np.fft.fft(ComplexInput(44, 2, s)));
                yield return ($"rfft two cols n={s}", () => np.fft.rfft(RealInput(45, s, 2), axis: 0));
                // An empty axis zero-padded to n: every line is all zeros (numpy's copy_input reads nothing).
                yield return ($"fft empty axis n={s}", () => np.fft.fft(np.zeros(new Shape(5, 0), np.complex128), n: s));
                yield return ($"rfft empty axis n={s}", () => np.fft.rfft(np.zeros(new Shape(0, 6)), n: s, axis: 0));
                yield return ($"irfft one-term input n={s}", () => np.fft.irfft(ComplexInput(46, 7, 1), n: s));
            }
        }

        /// <summary>
        ///     Every case gives the per-line runners' bytes through the batched runners, and the batched route engages on
        ///     the multi-line cases (its counter moves).
        /// </summary>
        [TestMethod]
        public void Driver_EveryKindLayoutAndPrecision_GivesThePerLineBytes()
        {
            long engaged = 0;
            foreach (var (label, call) in Cases())
            {
                NDArray perLine;
                PocketFFTDriver.DisableBatchedRun = true;
                try { perLine = call(); }
                finally { PocketFFTDriver.DisableBatchedRun = false; }
                long before = PocketFFTDriver.BatchedRuns;
                using NDArray batched = call();
                engaged += PocketFFTDriver.BatchedRuns - before;
                using (perLine)
                    AssertSameBits(perLine, batched, label);
            }
            if (FftLaneWidth.Double > 1)
                Assert.IsTrue(engaged > 300, $"the batched route ran {engaged} transforms");
        }

        [TestMethod]
        public void NativeSinglePrecisionOutputsKeepTheBatchedPath()
        {
            using NDArray line = np.arange(12 * 35, dtype: np.float32);
            using NDArray matrix = line.reshape(12, 35);
            using NDArray reversed = matrix[":, ::-1"];
            using NDArray spectrum = np.fft.rfft(reversed);
            foreach (string norm in new[] { "backward", "ortho" })
            {
                Func<NDArray>[] transforms =
                {
                    () => np.fft.fft(reversed, n: 33, norm: norm),
                    () => np.fft.rfft(reversed, n: 34, norm: norm),
                    () => np.fft.irfft(spectrum, n: 34, norm: norm),
                };
                foreach (Func<NDArray> transform in transforms)
                {
                    NDArray reference;
                    PocketFFTDriver.DisableBatchedRun = true;
                    try { reference = transform(); }
                    finally { PocketFFTDriver.DisableBatchedRun = false; }
                    using (reference)
                    {
                        long before = PocketFFTDriver.BatchedRuns;
                        using NDArray result = transform();
                        if (FftLaneWidth.Double > 1 && FftLaneWidth.Single > 1)
                            Assert.AreEqual(before + 1, PocketFFTDriver.BatchedRuns);
                        Assert.AreEqual(reference.dtype, result.dtype);
                        CollectionAssert.AreEqual(reference.tobytes(), result.tobytes());
                    }
                }
            }
        }

        [TestMethod]
        [DataRow(false)]
        [DataRow(true)]
        public unsafe void NativeSinglePrecisionPreservesWriteOrderInOverlappingOutput(bool ownsData)
        {
            using NDArray line = np.arange(32, dtype: np.float32);
            using NDArray input = line.reshape(8, 4);
            for (int row = 0; row < 8; row++)
                input.SetAtIndex((float)(2 * (4 * row + 1)), 4 * row + 1L);
            using NDArray backing = ownsData ? null : np.zeros(11, DType.Complex64);
            Shape shape = new(8, 4);
            long[] strides = { 8L, 8L };
            using NDArray output = ownsData ? np.ndarray(shape, dtype: DType.Complex64, strides: strides)
                : np.lib.stride_tricks.as_strided(backing, shape: shape, strides: strides, writeable: true);
            Assert.AreEqual(ownsData, output.flags.owndata);
            long before = PocketFFTDriver.BatchedRuns;
            Assert.AreSame(output, np.fft.fft(input, @out: output));
            Assert.AreEqual(before, PocketFFTDriver.BatchedRuns);
            Complex64[] expected =
            {
                new(7, 0), new(27, 0), new(47, 0), new(67, 0), new(87, 0), new(107, 0),
                new(127, 0), new(147, 0), new(-2, -27), new(-31, 0), new(-2, 27)
            };
            CollectionAssert.AreEqual(expected, new ReadOnlySpan<Complex64>(output.Address, expected.Length).ToArray());
        }

        [TestMethod]
        public void ExceptionalStridedLinesKeepTheScalarNaNPayloadAndSign()
        {
            const int rows = 9, length = 97;
            var values = new Complex[rows * 2 * length];
            for (int i = 0; i < values.Length; i++)
                values[i] = new Complex(i, 1 - i);
            // Only the imaginary components are exceptional. The view starts at
            // the final element of each row and walks backward by two.
            values[^1] = new Complex(2, BitConverter.UInt64BitsToDouble(0xfff8000000000152));
            values[^7] = new Complex(3, BitConverter.UInt64BitsToDouble(0x7ff8000000000178));
            using var owner = np.array(values);
            using var matrix = owner.reshape(rows, 2 * length);
            using var input = matrix[":, ::-2"];
            NDArray reference;
            PocketFFTDriver.DisableBatchedRun = true;
            try { reference = np.fft.fft(input); }
            finally { PocketFFTDriver.DisableBatchedRun = false; }
            using (reference)
            {
                long count = PocketFFTDriver.BatchedRuns;
                using var result = np.fft.fft(input);
                Assert.AreEqual(count, PocketFFTDriver.BatchedRuns);
                var expected = reference.ToArray<Complex>();
                var actual = result.ToArray<Complex>();
                for (int i = 0; i < expected.Length; i++)
                {
                    Assert.AreEqual(BitConverter.DoubleToInt64Bits(expected[i].Real), BitConverter.DoubleToInt64Bits(actual[i].Real));
                    Assert.AreEqual(BitConverter.DoubleToInt64Bits(expected[i].Imaginary), BitConverter.DoubleToInt64Bits(actual[i].Imaginary));
                }
            }
        }

        /// <summary>
        ///     Side-by-side lines (column passes of C-ordered arrays: complex, the rfft2 column pass, real columns, irfft
        ///     columns, a 3-D middle axis whose groups cross row boundaries) moved in sweeps give the lane-by-lane bytes.
        /// </summary>
        [TestMethod]
        public void Driver_SideBySideSweeps_GiveTheLaneByLaneBytes()
        {
            var cases = new (string, Func<NDArray>)[]
            {
                ("fft cols 316", () => np.fft.fft(ComplexInput(50, 316, 316), axis: 0)),
                ("fft cols 100x70", () => np.fft.fft(ComplexInput(51, 100, 70), axis: 0)),
                ("ifft cols pad", () => np.fft.ifft(ComplexInput(52, 64, 45), n: 80, axis: 0)),
                ("rfft2 1000x64", () => np.fft.rfft2(RealInput(53, 1000, 64))),
                ("rfft cols", () => np.fft.rfft(RealInput(54, 128, 66), axis: 0)),
                ("irfft cols", () => np.fft.irfft(ComplexInput(55, 33, 70), axis: 0)),
                ("irfft cols even short", () => np.fft.irfft(ComplexInput(56, 20, 40), n: 64, axis: 0)),
                ("fft 3d mid axis", () => np.fft.fft(ComplexInput(57, 3, 31, 10), axis: 1)),
                ("fft2 out= in place", () => { var a = ComplexInput(58, 80, 80); np.fft.fft2(a, @out: a); return a; }),
            };
            long sweeps = 0;
            foreach (var (label, call) in cases)
            {
                NDArray laneByLane;
                PocketFFTDriver.DisableSweeps = true;
                try { laneByLane = call(); }
                finally { PocketFFTDriver.DisableSweeps = false; }
                long before = PocketFFTDriver.SideBySideSweeps;
                using NDArray swept = call();
                sweeps += PocketFFTDriver.SideBySideSweeps - before;
                using (laneByLane)
                    AssertSameBits(laneByLane, swept, label);
            }
            if (FftLaneWidth.Double == 4)
                Assert.IsTrue(sweeps > 0, "the side-by-side sweeps never engaged");
        }

        /// <summary>
        ///     Row passes (lines contiguous along the axis) moved by the AVX 4x4 transposes give the lane-by-lane bytes:
        ///     complex rows, real rows into half spectra, half spectra into real rows, lengths that leave a transpose tail
        ///     and lengths whose half spectrum ends on an odd pair.
        /// </summary>
        [TestMethod]
        public void Driver_RowMovers_GiveTheLaneByLaneBytes()
        {
            var cases = new List<(string, Func<NDArray>)>();
            void Add(string label, Func<NDArray> call) => cases.Add((label, call));
            foreach (int n in new[] { 1, 2, 3, 4, 5, 6, 7, 9, 16, 31, 100, 316, 1001 })
            {
                int s = n;
                Add($"fft rows n={s}", () => np.fft.fft(ComplexInput(60, 9, s)));
                Add($"fft rows crop n={s}", () => np.fft.fft(ComplexInput(61, 8, s), n: System.Math.Max(1, s - 1)));
                Add($"rfft rows n={s}", () => np.fft.rfft(RealInput(62, 8, s)));
                Add($"rfft rows pad n={s}", () => np.fft.rfft(RealInput(63, 8, s), n: s + 3));
                Add($"irfft rows n={s}", () => np.fft.irfft(ComplexInput(64, 8, s), n: 2 * s));
                Add($"irfft rows odd n={s}", () => np.fft.irfft(ComplexInput(65, 8, s), n: 2 * s + 1));
                Add($"irfft rows short input n={s}", () => np.fft.irfft(ComplexInput(66, 8, s), n: 4 * s + 2));
            }
            foreach (var (label, call) in cases)
            {
                NDArray laneByLane;
                PocketFFTDriver.DisableRowMovers = true;
                try { laneByLane = call(); }
                finally { PocketFFTDriver.DisableRowMovers = false; }
                using NDArray moved = call();
                using (laneByLane)
                    AssertSameBits(laneByLane, moved, label);
            }
        }

        /// <summary>
        ///     The N-D forms write their later passes into their own intermediate (NumPy allocates one per pass): the
        ///     caller's operand is never written, the result is a fresh array of NumPy's layout, and the values are the
        ///     fresh-output values.
        /// </summary>
        [TestMethod]
        public void NDimensional_InPlacePasses_NeverWriteTheOperand()
        {
            using var c = ComplexInput(70, 31, 40);
            using var keep = c.copy();
            using (var r = np.fft.fft2(c))
            {
                AssertSameBits(keep, c, "fft2 operand unchanged");
                Assert.IsFalse(ReferenceEquals(r, c));
                r.flags.c_contiguous.Should().BeTrue();
            }
            using (var r = np.fft.ifftn(c, axes: new[] { 1, 0 }))
                AssertSameBits(keep, c, "ifftn operand unchanged");
            using var f = np.asfortranarray(c);
            using (var r = np.fft.fft2(f))
            {
                r.flags.f_contiguous.Should().BeTrue();
                AssertSameBits(keep, f, "fft2 F operand unchanged");
            }
            using (var spectrum = np.fft.irfftn(c, s: new[] { 31, 78 }))
                AssertSameBits(keep, c, "irfftn operand unchanged");

            // The in-place chain against pass-by-pass fresh outputs.
            using (var chained = np.fft.fft2(c))
            using (var rows = np.fft.fft(c, axis: 1))
            using (var both = np.fft.fft(rows, axis: 0))
                AssertSameBits(both, chained, "fft2 == fft(fft(rows), cols)");
            using (var r3 = ComplexInput(71, 4, 6, 9))
            using (var chained = np.fft.fftn(r3))
            using (var a1 = np.fft.fft(r3, axis: 2))
            using (var a2 = np.fft.fft(a1, axis: 1))
            using (var a3 = np.fft.fft(a2, axis: 0))
                AssertSameBits(a3, chained, "fftn == chained 1-D passes");
        }

        /// <summary>
        ///     A non-complex operand is converted into a private complex128 copy, which the first pass transforms in place
        ///     when it already has the output's layout: the result equals the transform of the operand converted by the
        ///     caller (a path that allocates a fresh output), the operand is untouched, and the output keeps NumPy's layout
        ///     (C for C, F for F).
        /// </summary>
        [TestMethod]
        public void ConvertedOperand_TransformedInPlace_GivesTheFreshOutputBytes()
        {
            using var real = RealInput(80, 33, 40);
            using var realKeep = real.copy();
            using var ints = np.arange(33 * 40).reshape(33, 40);
            var cases = new (string, NDArray)[]
            {
                ("float64 C", real), ("int64 C", ints), ("float64 F", np.asfortranarray(real)), ("float32 C", real.astype(np.float32)),
                ("float64 transposed", real.T), ("float64 strided", real["::2, 1:"]),
            };
            foreach (var (label, operand) in cases)
            {
                using var asComplex = operand.astype(np.complex128);
                foreach (var (kind, f) in new (string, Func<NDArray, NDArray>)[]
                {
                    ("fft", x => np.fft.fft(x)), ("fft axis 0", x => np.fft.fft(x, axis: 0)), ("ifft ortho", x => np.fft.ifft(x, norm: "ortho")),
                    ("fft2", x => np.fft.fft2(x)), ("fftn", x => np.fft.fftn(x)), ("fft crop", x => np.fft.fft(x, n: 7)),
                })
                {
                    using var viaCopy = f(asComplex);
                    using var direct = f(operand);
                    // float32 operands differ by design between the two routes (the converted one is complex128, the
                    // direct one keeps numpy's float32 precision rules), so they are compared with themselves only.
                    if (label != "float32 C")
                        AssertSameBits(viaCopy, direct, $"{label} {kind}");
                    direct.flags.c_contiguous.Should().Be(viaCopy.flags.c_contiguous, $"{label} {kind} C flag");
                    direct.flags.f_contiguous.Should().Be(viaCopy.flags.f_contiguous, $"{label} {kind} F flag");
                }
            }
            AssertSameBits(realKeep, real, "the float64 operand is never written");
        }
    }
}
