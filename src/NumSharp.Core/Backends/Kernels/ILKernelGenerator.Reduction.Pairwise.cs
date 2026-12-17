using System;
using System.Collections.Concurrent;
using System.Reflection;
using System.Reflection.Emit;
using System.Runtime.Intrinsics;
using System.Threading;
using NumSharp.Backends.Iteration;

// =============================================================================
// ILKernelGenerator.Reduction.Pairwise.cs — IL-EMITTED SIMD pairwise sum reduce
// =============================================================================
//
// WHY THIS EXISTS
// ---------------
// NumPy sums floats with pairwise_sum (loops_utils.h.src): O(lg n) rounding error
// AND — because the 8-accumulator block auto-vectorizes — full SIMD throughput.
// The earlier C# port (PairwiseFold<T> in ILKernelGenerator.Reduction.cs) matched
// NumPy's summation ORDER bit-for-bit but was SCALAR: the .NET JIT does not
// auto-vectorize an 8-accumulator loop the way GCC does, so the contiguous (PINNED)
// reduce gave up SIMD and ran ~2-4.6x slower than a flat vector accumulator.
//
// This file emits, per dtype, a DynamicMethod that reproduces pairwise_sum EXACTLY
// (same recursion split, same 8-accumulator block, same tree-combine → bit-identical
// to np.add.reduce) while keeping the inner block in vector registers. The 8 NumPy
// accumulators r[0..7] map onto SIMD lanes: each r[k] still accumulates elements
// {k, k+8, k+16, …}, so the result is independent of the vector width — V128/V256/
// V512 all produce the same bits. We pick the x86 intrinsic load/add path
// (Avx.LoadVector256 / Avx.Add …) which the JIT compiles ~1.8x tighter than the
// cross-platform Vector256.* helpers (see VectorMethodCache).
//
// MEASURED (f64, axis=1, 1000x1000, AVX2 host): scalar pairwise 0.267 ms →
// emitted SIMD pairwise 0.123 ms (2.18x), beating NumPy 2.4.2 (0.207 ms) by 1.69x,
// and beating the old non-bit-exact flat accumulator (0.139 ms) too.
//
// MODEL — same NDInnerLoopFunc per-chunk contract as the rest of
// ILKernelGenerator.Reduction.cs (PINNED outStride==0 vs SLAB outStride!=0). The
// emitted kernel folds a PINNED stripe with the recursive pairwise DynamicMethod and
// streams a SLAB stripe with a width-native vector add.
// =============================================================================

namespace NumSharp.Backends.Kernels
{
    /// <summary>
    /// Typed entry to the float64 recursive pairwise fold — NumPy's <c>pairwise_sum</c> over
    /// <paramref name="n"/> elements, returned WITHOUT the reduce loop's <c>*out +=</c> (so a caller can
    /// combine subtrees exactly as the fold's own recursion does). Obtain it through
    /// <see cref="ILKernelGenerator.TryGetPairwiseFoldDouble"/>.
    /// </summary>
    /// <param name="a">Address of logical element 0.</param>
    /// <param name="n">Element count (≥ 0; an empty fold returns <c>-0.0</c>, the BASE seed).</param>
    /// <param name="strideElements">Distance between consecutive elements, in ELEMENTS (1 = contiguous — the SIMD leaf).</param>
    /// <returns>The pairwise sum, bit-identical to NumPy's <c>DOUBLE_pairwise_sum</c> over the same range.</returns>
    internal unsafe delegate double PairwiseFoldDouble(void* a, long n, long strideElements);

    /// <summary>
    /// Typed entry to the float32 recursive pairwise fold (NumPy's <c>FLOAT_pairwise_sum</c>, accumulating in
    /// float32). Obtain it through <see cref="ILKernelGenerator.TryGetPairwiseFoldSingle"/>.
    /// </summary>
    /// <param name="a">Address of logical element 0.</param>
    /// <param name="n">Element count (≥ 0; an empty fold returns <c>-0.0f</c>).</param>
    /// <param name="strideElements">Distance between consecutive elements, in ELEMENTS.</param>
    /// <returns>The float32 pairwise sum, bit-identical to NumPy's over the same range.</returns>
    internal unsafe delegate float PairwiseFoldSingle(void* a, long n, long strideElements);

    /// <summary>
    /// Typed entry to the complex128 recursive pairwise fold (NumPy's <c>CDOUBLE_pairwise_sum</c>) returning the
    /// <c>(re, im)</c> sums as one <see cref="Vector128{T}"/>. Note the stride is in BYTES (the fold walks whole
    /// complexes), unlike the real folds. Obtain it through <see cref="ILKernelGenerator.TryGetPairwiseFoldComplex"/>.
    /// </summary>
    /// <param name="a">Address of logical complex 0.</param>
    /// <param name="nComplex">Complex element count (≥ 0; an empty fold returns <c>(-0.0, -0.0)</c>).</param>
    /// <param name="strideBytes">Distance between consecutive complexes in BYTES (16 = contiguous).</param>
    /// <returns><c>[reSum, imSum]</c>, bit-identical to NumPy's over the same range.</returns>
    internal unsafe delegate Vector128<double> PairwiseFoldComplex(void* a, long nComplex, long strideBytes);

    public static partial class ILKernelGenerator
    {
        // Recursive pairwise fold DynamicMethods, rooted here so cross-DynamicMethod
        // `call` sites (the kernel below, and the fold's own self-recursion) stay alive.
        internal static readonly ConcurrentDictionary<NPTypeCode, DynamicMethod> _pwFolds = new();

        // The COMPILED per-chunk pairwise-sum kernels, one per dtype — memoized like _pwFolds so the
        // ~0.2 ms DynamicMethod JIT stays off the per-call path. See TryEmitPairwiseSumKernel's remarks.
        internal static readonly ConcurrentDictionary<NPTypeCode, NDInnerLoopFunc> _pwKernels = new();

        // Typed delegates over the cached _pwFolds DynamicMethods (built once on first request, see
        // TryGetPairwiseFold). Published with Volatile so a racing reader sees a fully-built delegate.
        private static PairwiseFoldDouble s_pwFoldDouble;
        private static PairwiseFoldSingle s_pwFoldSingle;
        private static PairwiseFoldComplex s_pwFoldComplex;

        /// <summary>
        /// The float64 pairwise fold as a typed delegate — the SAME DynamicMethod every float64 pairwise-sum
        /// kernel <c>call</c>s, so a caller that folds sub-ranges with it and combines them with the fold's own
        /// split rule (<c>n2 = n/2; n2 -= n2 % 8</c>) reproduces <c>np.add.reduce</c> bit for bit. Used by the
        /// streaming (no-temp) fused reductions of <c>np.evaluate</c> (DefaultEngine.Evaluate.Stream.cs).
        /// </summary>
        /// <returns>
        /// The emitted SIMD fold, or on a process that cannot emit it (no SIMD, IL generation disabled) the scalar port
        /// <see cref="PairwiseFold{T}"/> — the same bits either way, never null.
        /// </returns>
        /// <remarks>
        /// It used to return null there, and every caller had to carry its own fallback; not all of them were NumPy's
        /// order (the oracle's x64-scalar profile found np.evaluate's flat sum throwing and complex sums 1 ULP off).
        /// </remarks>
        internal static PairwiseFoldDouble TryGetPairwiseFoldDouble()
            => TryGetPairwiseFold(NPTypeCode.Double, ref s_pwFoldDouble) ?? ScalarPairwiseFoldDouble;

        /// <summary>
        /// The float32 pairwise fold as a typed delegate (float32 accumulation, NumPy's <c>FLOAT_pairwise_sum</c>);
        /// same split rule and contract as <see cref="TryGetPairwiseFoldDouble"/>.
        /// </summary>
        /// <returns>The emitted SIMD fold, or the scalar port where it cannot be emitted — never null.</returns>
        internal static PairwiseFoldSingle TryGetPairwiseFoldSingle()
            => TryGetPairwiseFold(NPTypeCode.Single, ref s_pwFoldSingle) ?? ScalarPairwiseFoldSingle;

        /// <summary>
        /// The complex128 pairwise fold as a typed delegate. Its recursion splits a range of <c>nc</c> complexes as
        /// <c>left = (nc - nc % 8) / 2</c> (NumPy halves the interleaved DOUBLE count, keeping it a multiple of 8),
        /// which is NOT the real folds' rule — a caller combining sub-ranges must use this one.
        /// </summary>
        /// <returns>The emitted SIMD fold, or the scalar port (<see cref="PairwiseFoldComplexScalar"/>) where it cannot
        /// be emitted — never null.</returns>
        internal static PairwiseFoldComplex TryGetPairwiseFoldComplex()
            => TryGetPairwiseFold(NPTypeCode.Complex, ref s_pwFoldComplex) ?? ScalarPairwiseFoldComplex;

        /// <summary>The scalar float64 fold behind <see cref="TryGetPairwiseFoldDouble"/> where no SIMD fold exists.</summary>
        private static readonly unsafe PairwiseFoldDouble ScalarPairwiseFoldDouble =
            (a, n, strideElements) => PairwiseFold((double*)a, n, strideElements);

        /// <summary>The scalar float32 fold behind <see cref="TryGetPairwiseFoldSingle"/> where no SIMD fold exists.</summary>
        private static readonly unsafe PairwiseFoldSingle ScalarPairwiseFoldSingle =
            (a, n, strideElements) => PairwiseFold((float*)a, n, strideElements);

        /// <summary>The scalar complex128 fold behind <see cref="TryGetPairwiseFoldComplex"/> where no SIMD fold exists.</summary>
        private static readonly unsafe PairwiseFoldComplex ScalarPairwiseFoldComplex = (a, nComplex, strideBytes) =>
        {
            PairwiseFoldComplexScalar((byte*)a, nComplex, strideBytes, out double rr, out double ri);
            // Vector128.Create works without hardware acceleration (a software struct); the callers only read lanes.
            return Vector128.Create(rr, ri);
        };

        /// <summary>
        /// The exact pairwise-sum per-chunk kernel for <paramref name="tc"/>: the emitted SIMD kernel
        /// (<see cref="TryEmitPairwiseSumKernel"/>) where this process can build it, otherwise the scalar kernel with
        /// the same NDInnerLoopFunc contract and the same bits.
        /// </summary>
        /// <param name="tc">Double, Single or Complex.</param>
        /// <returns>The kernel, or null for any other dtype (no pairwise sum exists for it).</returns>
        /// <remarks>
        /// Use this, not <see cref="TryEmitPairwiseSumKernel"/>, wherever the result must be NumPy's: a null from the
        /// emitter means "no SIMD here", not "no exact sum here". The scalar kernels: <see cref="PairwiseSumSameType{T}"/>
        /// for the real dtypes (the pre-SIMD port, already NumPy's order) and <see cref="ComplexPairwiseSumScalarKernel"/>.
        /// </remarks>
        internal static unsafe NDInnerLoopFunc GetPairwiseSumKernel(NPTypeCode tc)
        {
            var emitted = TryEmitPairwiseSumKernel(tc);
            if (emitted != null)
                return emitted;
            return tc switch
            {
                NPTypeCode.Double => PairwiseSumSameType<double>,
                NPTypeCode.Single => PairwiseSumSameType<float>,
                NPTypeCode.Complex => ComplexPairwiseSumScalarKernel,
                _ => null,
            };
        }

        /// <summary>
        /// Scalar complex128 pairwise-sum kernel with the emitted kernel's contract: PINNED (output stride 0)
        /// <c>*out += pairwise(in)</c>, SLAB <c>out[k] += in[k]</c> per complex.
        /// </summary>
        /// <param name="dataptrs">[input, output] base pointers.</param>
        /// <param name="strides">[input, output] byte strides.</param>
        /// <param name="count">Complex elements in this chunk.</param>
        /// <param name="auxdata">Unused.</param>
        /// <remarks>
        /// Each add keeps the accumulator as the FIRST operand, as the emitted kernel's vector adds do, so a NaN in both
        /// keeps the same one wherever RyuJIT keeps the IL order (reductions do not pin the NaN choice further: the
        /// oracle compares a reduction's NaN as a token).
        /// </remarks>
        private static unsafe void ComplexPairwiseSumScalarKernel(void** dataptrs, long* strides, long count, void* auxdata)
        {
            byte* inp = (byte*)dataptrs[0]; long inS = strides[0];
            byte* outp = (byte*)dataptrs[1]; long outS = strides[1];
            if (outS == 0)
            {
                PairwiseFoldComplexScalar(inp, count, inS, out double rr, out double ri);
                double* o = (double*)outp;
                o[0] = o[0] + rr;
                o[1] = o[1] + ri;
                return;
            }
            for (long k = 0; k < count; k++)
            {
                double* s = (double*)(inp + k * inS);
                double* d = (double*)(outp + k * outS);
                d[0] = d[0] + s[0];
                d[1] = d[1] + s[1];
            }
        }

        /// <summary>
        ///     Scalar port of NumPy's <c>CDOUBLE_pairwise_sum</c> (loops_utils.h.src), the one implementation every
        ///     no-SIMD complex sum uses. NumPy counts DOUBLES: <c>n = 2·count</c>, a block of up to 128 doubles (64
        ///     complexes) keeps four accumulators per part, and a longer range splits at <c>n/2</c> rounded down to a
        ///     multiple of 8 doubles.
        /// </summary>
        /// <param name="a">First complex, as its real double.</param>
        /// <param name="count">Complex count (0 gives <c>(-0.0, -0.0)</c>, NumPy's seed).</param>
        /// <param name="strideBytes">Distance between consecutive complexes, in BYTES (16 = contiguous; may be negative).</param>
        /// <param name="rr">Receives the real-part sum.</param>
        /// <param name="ri">Receives the imaginary-part sum.</param>
        /// <remarks>Byte strides, unlike the real folds' element strides, because a complex view's stride need not be a
        /// multiple of 16 (a reinterpreted or sliced buffer).</remarks>
        internal static unsafe void PairwiseFoldComplexScalar(byte* a, long count, long strideBytes, out double rr, out double ri)
        {
            long n = 2 * count;
            if (n < 8)
            {
                rr = -0.0;
                ri = -0.0;
                for (long c = 0; c < count; c++)
                {
                    double* p = (double*)(a + c * strideBytes);
                    rr += p[0];
                    ri += p[1];
                }

                return;
            }

            if (n <= PairwiseBlock)
            {
                double* p0 = (double*)a, p1 = (double*)(a + strideBytes);
                double* p2 = (double*)(a + 2 * strideBytes), p3 = (double*)(a + 3 * strideBytes);
                double r0 = p0[0], r1 = p0[1], r2 = p1[0], r3 = p1[1];
                double r4 = p2[0], r5 = p2[1], r6 = p3[0], r7 = p3[1];
                long i = 8;
                for (; i < n - (n % 8); i += 8)
                {
                    long c = i / 2;
                    double* q0 = (double*)(a + c * strideBytes), q1 = (double*)(a + (c + 1) * strideBytes);
                    double* q2 = (double*)(a + (c + 2) * strideBytes), q3 = (double*)(a + (c + 3) * strideBytes);
                    r0 += q0[0]; r1 += q0[1];
                    r2 += q1[0]; r3 += q1[1];
                    r4 += q2[0]; r5 += q2[1];
                    r6 += q3[0]; r7 += q3[1];
                }

                rr = (r0 + r2) + (r4 + r6);
                ri = (r1 + r3) + (r5 + r7);
                for (; i < n; i += 2)
                {
                    double* p = (double*)(a + (i / 2) * strideBytes);
                    rr += p[0];
                    ri += p[1];
                }

                return;
            }

            // Split NumPy's way: half the DOUBLE count, rounded down to a multiple of 8 doubles (4 complexes).
            long n2 = n / 2;
            n2 -= n2 % 8;
            long split = n2 / 2;
            PairwiseFoldComplexScalar(a, split, strideBytes, out double rr1, out double ri1);
            PairwiseFoldComplexScalar(a + split * strideBytes, count - split, strideBytes, out double rr2, out double ri2);
            rr = rr1 + rr2;
            ri = ri1 + ri2;
        }

        /// <summary>
        /// Build (once) and publish a typed delegate over the cached pairwise fold for <paramref name="tc"/>.
        /// Emitting the per-chunk kernel first is what populates <see cref="_pwFolds"/> (the kernel <c>call</c>s the
        /// fold), so a host without SIMD / dynamic codegen yields null here exactly where
        /// <see cref="TryEmitPairwiseSumKernel"/> does. Two racing threads may each bind a delegate to the same
        /// immutable DynamicMethod; either one is correct, the last write wins.
        /// </summary>
        /// <typeparam name="TFold">The typed fold delegate matching <paramref name="tc"/>'s fold signature.</typeparam>
        /// <param name="tc">Double, Single or Complex.</param>
        /// <param name="cache">The static slot memoizing the delegate.</param>
        /// <returns>The typed fold, or null when no pairwise fold exists for this dtype/host.</returns>
        private static TFold TryGetPairwiseFold<TFold>(NPTypeCode tc, ref TFold cache) where TFold : Delegate
        {
            var existing = Volatile.Read(ref cache);
            if (existing != null)
                return existing;

            // The kernel emission is what creates (and roots) the fold DynamicMethod — a null kernel means no
            // SIMD pairwise path on this host, so there is no fold to hand out either.
            if (TryEmitPairwiseSumKernel(tc) == null || !_pwFolds.TryGetValue(tc, out var fold))
                return null;

            var typed = (TFold)fold.CreateDelegate(typeof(TFold));
            Volatile.Write(ref cache, typed);
            return typed;
        }

        /// <summary>
        /// The IL-emitted SIMD pairwise Sum per-chunk kernel for <paramref name="tc"/> (same-type
        /// accumulation) — bit-for-bit NumPy's <c>pairwise_sum</c>, cached per dtype. Returns null when the
        /// dtype has no clean SIMD pairwise form (Complex / Single / Double only) or the host has no SIMD /
        /// dynamic codegen, so the caller keeps the generic scalar fold.
        /// </summary>
        /// <remarks>
        /// The compiled delegate is a PURE function of the dtype: every build input derives from
        /// <paramref name="tc"/>, and the recursive fold it <c>call</c>s is itself cached in
        /// <see cref="_pwFolds"/> — so it is memoized in <see cref="_pwKernels"/> exactly as the fold is.
        /// Without this cache the per-call flat-sum divert (<c>DefaultEngine.PairwiseSumInto</c>, added with
        /// plan P2 M1) re-emitted a fresh <see cref="DynamicMethod"/> on EVERY <c>np.evaluate(Sum(float…))</c>
        /// call — a ~0.22 ms JIT that dominated small/medium flat reductions (measured 0.00× / 0.05× NumPy at
        /// 1K / 100K, amortized away only at 4M). The axis / general reduce callers
        /// (<see cref="CreateReduceInnerLoop"/>) already cache their result per <c>ReduceKernelKey</c>, so they
        /// reach this at most once per key and are unaffected. Two threads racing on a fresh dtype compile the
        /// same immutable kernel and one wins — a benign race, mirroring the fold cache.
        /// </remarks>
        /// <param name="tc">The element dtype (Single, Double or Complex); any other returns null.</param>
        /// <returns>The cached pairwise-sum kernel, or null when unavailable for this dtype/host.</returns>
        internal static unsafe NDInnerLoopFunc TryEmitPairwiseSumKernel(NPTypeCode tc)
        {
            // A hit is the whole point — the flat-sum divert calls this once per np.evaluate(Sum) call.
            if (_pwKernels.TryGetValue(tc, out var cached))
                return cached;

            var kernel = EmitPairwiseSumKernelUncached(tc);
            // Cache only a successful emission: a null (no SIMD / AOT / unsupported dtype) is the cheap
            // early-return path below, so leaving it uncached costs nothing and never stores a null.
            if (kernel != null)
                _pwKernels[tc] = kernel;
            return kernel;
        }

        /// <summary>
        /// The cold path behind <see cref="TryEmitPairwiseSumKernel"/>: bind the fold and emit a fresh
        /// per-chunk kernel for <paramref name="tc"/>. Emitted for the IEEE binary floats (Single / Double)
        /// and Complex; the same emitter generalizes to any (clrType, elemSize) whose lane count divides 8.
        /// Never throws — returns null on any unsupported dtype/host or emission failure (the caller then
        /// keeps the generic scalar fold).
        /// </summary>
        /// <param name="tc">The element dtype to emit for.</param>
        /// <returns>A freshly compiled kernel, or null when none applies.</returns>
        private static unsafe NDInnerLoopFunc EmitPairwiseSumKernelUncached(NPTypeCode tc)
        {
            if (!DirectILKernelGenerator.Enabled) return null;
            if (DirectILKernelGenerator.VectorBits < 128) return null; // no SIMD host → keep generic fold

            // Complex128: NumPy pairwise-sums the interleaved (re,im) stream. A complex is two
            // contiguous doubles, so one Vector128<double> per complex carries (re,im) through
            // the 4-accumulator block — bit-exact with np.add.reduce, for any complex stride.
            if (tc == NPTypeCode.Complex)
            {
                try
                {
                    DynamicMethod cfold = _pwFolds.GetOrAdd(tc, _ => EmitComplexPairwiseFold());
                    return EmitComplexPairwiseSumKernel(cfold);
                }
                catch (Exception ex)
                {
                    System.Diagnostics.Debug.WriteLine($"[ILKernel] TryEmitPairwiseSumKernel(Complex): {ex.GetType().Name}: {ex.Message}");
                    return null;
                }
            }

            if (tc != NPTypeCode.Double && tc != NPTypeCode.Single) return null; // IEEE binary floats

            Type clrType = DirectILKernelGenerator.GetClrType(tc);
            int elemSize = DirectILKernelGenerator.GetTypeSize(tc);

            // Pick the widest SIMD register whose lane count divides 8 (NumPy's fixed
            // 8-accumulator block). double: V128→2, V256→4, V512→8. float: V128→4,
            // V256→8, V512→16 (capped to 256 so 8 accumulators still map 1:1).
            int simdBits = DirectILKernelGenerator.VectorBits;
            if (simdBits < 128) return null; // no SIMD on this host → keep generic scalar fold
            int laneCount = (simdBits / 8) / elemSize;
            while (laneCount > 8) { simdBits /= 2; laneCount = (simdBits / 8) / elemSize; }
            if (laneCount < 2 || (8 % laneCount) != 0) return null;

            try
            {
                DynamicMethod fold = _pwFolds.GetOrAdd(tc, t => EmitPairwiseFold(t, clrType, elemSize, simdBits, laneCount));
                return EmitPairwiseSumKernel(tc, clrType, elemSize, fold);
            }
            catch (Exception ex)
            {
                System.Diagnostics.Debug.WriteLine($"[ILKernel] TryEmitPairwiseSumKernel({tc}): {ex.GetType().Name}: {ex.Message}");
                return null;
            }
        }

        // ---- scalar element helpers (float vs double) -------------------------------
        private static OpCode LdindFloat(int elemSize) => elemSize == 8 ? OpCodes.Ldind_R8 : OpCodes.Ldind_R4;
        private static OpCode StindFloat(int elemSize) => elemSize == 8 ? OpCodes.Stind_R8 : OpCodes.Stind_R4;
        private static void EmitNegZero(ILGenerator il, int elemSize)
        {
            // -0.0 seed (NumPy: summing only -0 must stay -0).
            if (elemSize == 8) il.Emit(OpCodes.Ldc_R8, -0.0);
            else il.Emit(OpCodes.Ldc_R4, -0.0f);
        }

        /// <summary>
        /// Emit the recursive pairwise fold: <c>T fold(void* a, long n, long stride)</c>
        /// (stride in ELEMENTS). 1:1 with NumPy's pairwise_sum — n&lt;8 naive (seed -0),
        /// n≤128 the eight-accumulator unrolled block then the exact tree-combine, n&gt;128
        /// split (kept a multiple of 8) and self-recurse. Bit-identical to np.add.reduce.
        /// A contiguous run (stride 1) — and on AVX2 hosts a reversed (stride -1) or
        /// every-other-element (stride 2) run — goes to its own SIMD fold
        /// (ILKernelGenerator.Reduction.Pairwise.Runs.cs) at entry; every other stride keeps
        /// the scalar eight-accumulator leaf here.
        /// </summary>
        /// <param name="tc">Double or Single.</param>
        /// <param name="clrType">The element CLR type.</param>
        /// <param name="elemSize">The element size in bytes.</param>
        /// <param name="simdBits">The vector width of the contiguous run fold.</param>
        /// <param name="laneCount">Elements per vector at <paramref name="simdBits"/> (divides 8).</param>
        /// <returns>The emitted fold.</returns>
        private static DynamicMethod EmitPairwiseFold(NPTypeCode tc, Type clrType, int elemSize, int simdBits, int laneCount)
        {
            Type pV = typeof(void).MakePointerType();
            var dm = new DynamicMethod($"PwFold_{tc}", clrType, new[] { pV, typeof(long), typeof(long) },
                typeof(ILKernelGenerator), skipVisibility: true);
            var il = dm.GetILGenerator();

            OpCode ldT = LdindFloat(elemSize);

            // The run kinds, emitted (and rooted in _pwRunFolds) before this method so its call sites bind to them. Their
            // bits equal this method's generic path for the same stride: only the loads differ.
            var runFolds = new System.Collections.Generic.List<(long Stride, DynamicMethod Fold)>
            {
                (1L, GetPairwiseRunFold(tc, PairwiseRunKind.Contiguous, clrType, elemSize, simdBits, laneCount)),
            };
            if (PairwiseRunKindsSupported)
            {
                runFolds.Add((-1L, GetPairwiseRunFold(tc, PairwiseRunKind.Reversed, clrType, elemSize, simdBits, laneCount)));
                runFolds.Add((2L, GetPairwiseRunFold(tc, PairwiseRunKind.Stride2, clrType, elemSize, simdBits, laneCount)));
            }

            var locI = il.DeclareLocal(typeof(long));
            var locRes = il.DeclareLocal(clrType);
            var locLim = il.DeclareLocal(typeof(long));
            var locN2 = il.DeclareLocal(typeof(long));
            // up to 8 scalar accumulators for the strided block
            var r = new LocalBuilder[8];
            for (int k = 0; k < 8; k++) r[k] = il.DeclareLocal(clrType);

            var LBASE = il.DefineLabel();
            var LLEAF = il.DefineLabel();
            var LSCALAR = il.DefineLabel();
            var LREC = il.DefineLabel();

            // ---- run-kind dispatch: if (stride == s) return runFold(a, n) — the stride never changes down the recursion,
            //      so only the top call of a generic stride falls through to the code below ----
            foreach (var (stride, fold) in runFolds)
            {
                var next = il.DefineLabel();
                il.Emit(OpCodes.Ldarg_2); il.Emit(OpCodes.Ldc_I8, stride); il.Emit(OpCodes.Bne_Un, next);
                il.Emit(OpCodes.Ldarg_0); il.Emit(OpCodes.Ldarg_1); il.Emit(OpCodes.Call, fold); il.Emit(OpCodes.Ret);
                il.MarkLabel(next);
            }

            // ---- pointer math: push (a + elemIndex*stride*elemSize) -----------------
            // push (a + byteOffset) where byteOffset = idxExpr * elemSize, idxExpr already in elements×stride.
            void PtrAtElems(Action pushElemIndex, bool applyStride)
            {
                il.Emit(OpCodes.Ldarg_0);            // a
                pushElemIndex();                     // element index (long)
                if (applyStride) { il.Emit(OpCodes.Ldarg_2); il.Emit(OpCodes.Mul); } // * stride
                il.Emit(OpCodes.Ldc_I8, (long)elemSize); il.Emit(OpCodes.Mul);
                il.Emit(OpCodes.Conv_I);
                il.Emit(OpCodes.Add);
            }

            // dispatch: n<8 → BASE ; n<=128 → LEAF ; else → REC
            il.Emit(OpCodes.Ldarg_1); il.Emit(OpCodes.Ldc_I8, 8L); il.Emit(OpCodes.Blt, LBASE);
            il.Emit(OpCodes.Ldarg_1); il.Emit(OpCodes.Ldc_I8, 128L); il.Emit(OpCodes.Ble, LLEAF);
            il.Emit(OpCodes.Br, LREC);

            // ---- BASE: res=-0; for i in [0,n): res += a[i*stride] -------------------
            il.MarkLabel(LBASE);
            EmitNegZero(il, elemSize); il.Emit(OpCodes.Stloc, locRes);
            il.Emit(OpCodes.Ldc_I8, 0L); il.Emit(OpCodes.Stloc, locI);
            var bL = il.DefineLabel(); var bE = il.DefineLabel();
            il.MarkLabel(bL);
            il.Emit(OpCodes.Ldloc, locI); il.Emit(OpCodes.Ldarg_1); il.Emit(OpCodes.Bge, bE);
            il.Emit(OpCodes.Ldloc, locRes);
            PtrAtElems(() => il.Emit(OpCodes.Ldloc, locI), applyStride: true); il.Emit(ldT);
            il.Emit(OpCodes.Add); il.Emit(OpCodes.Stloc, locRes);
            il.Emit(OpCodes.Ldloc, locI); il.Emit(OpCodes.Ldc_I8, 1L); il.Emit(OpCodes.Add); il.Emit(OpCodes.Stloc, locI);
            il.Emit(OpCodes.Br, bL); il.MarkLabel(bE);
            il.Emit(OpCodes.Ldloc, locRes); il.Emit(OpCodes.Ret);

            // ---- LEAF: the scalar 8-accumulator block (a stride without a run fold) ----
            // (The contiguous SIMD leaf that used to live here is the Contiguous run fold, dispatched above.)
            il.MarkLabel(LLEAF);
            il.MarkLabel(LSCALAR);
            for (int k = 0; k < 8; k++)
            {
                int kk = k;
                PtrAtElems(() => il.Emit(OpCodes.Ldc_I8, (long)kk), applyStride: true); il.Emit(ldT); il.Emit(OpCodes.Stloc, r[k]);
            }
            il.Emit(OpCodes.Ldarg_1); il.Emit(OpCodes.Ldarg_1); il.Emit(OpCodes.Ldc_I8, 8L); il.Emit(OpCodes.Rem); il.Emit(OpCodes.Sub); il.Emit(OpCodes.Stloc, locLim);
            il.Emit(OpCodes.Ldc_I8, 8L); il.Emit(OpCodes.Stloc, locI);
            var sL = il.DefineLabel(); var sE = il.DefineLabel();
            il.MarkLabel(sL);
            il.Emit(OpCodes.Ldloc, locI); il.Emit(OpCodes.Ldloc, locLim); il.Emit(OpCodes.Bge, sE);
            for (int k = 0; k < 8; k++)
            {
                int kk = k;
                il.Emit(OpCodes.Ldloc, r[k]);
                PtrAtElems(() => { il.Emit(OpCodes.Ldloc, locI); il.Emit(OpCodes.Ldc_I8, (long)kk); il.Emit(OpCodes.Add); }, applyStride: true);
                il.Emit(ldT); il.Emit(OpCodes.Add); il.Emit(OpCodes.Stloc, r[k]);
            }
            il.Emit(OpCodes.Ldloc, locI); il.Emit(OpCodes.Ldc_I8, 8L); il.Emit(OpCodes.Add); il.Emit(OpCodes.Stloc, locI);
            il.Emit(OpCodes.Br, sL); il.MarkLabel(sE);
            il.Emit(OpCodes.Ldloc, r[0]); il.Emit(OpCodes.Ldloc, r[1]); il.Emit(OpCodes.Add);
            il.Emit(OpCodes.Ldloc, r[2]); il.Emit(OpCodes.Ldloc, r[3]); il.Emit(OpCodes.Add); il.Emit(OpCodes.Add);
            il.Emit(OpCodes.Ldloc, r[4]); il.Emit(OpCodes.Ldloc, r[5]); il.Emit(OpCodes.Add);
            il.Emit(OpCodes.Ldloc, r[6]); il.Emit(OpCodes.Ldloc, r[7]); il.Emit(OpCodes.Add); il.Emit(OpCodes.Add);
            il.Emit(OpCodes.Add); il.Emit(OpCodes.Stloc, locRes);
            // strided tail: for(; i<n; i++) res += a[i*stride]
            var stL = il.DefineLabel(); var stE = il.DefineLabel();
            il.MarkLabel(stL);
            il.Emit(OpCodes.Ldloc, locI); il.Emit(OpCodes.Ldarg_1); il.Emit(OpCodes.Bge, stE);
            il.Emit(OpCodes.Ldloc, locRes);
            PtrAtElems(() => il.Emit(OpCodes.Ldloc, locI), applyStride: true); il.Emit(ldT); il.Emit(OpCodes.Add); il.Emit(OpCodes.Stloc, locRes);
            il.Emit(OpCodes.Ldloc, locI); il.Emit(OpCodes.Ldc_I8, 1L); il.Emit(OpCodes.Add); il.Emit(OpCodes.Stloc, locI);
            il.Emit(OpCodes.Br, stL); il.MarkLabel(stE);
            il.Emit(OpCodes.Ldloc, locRes); il.Emit(OpCodes.Ret);

            // ---- REC: n2 = n/2; n2 -= n2%8; fold(a,n2,s) + fold(a+n2*s, n-n2, s) ---
            il.MarkLabel(LREC);
            il.Emit(OpCodes.Ldarg_1); il.Emit(OpCodes.Ldc_I8, 2L); il.Emit(OpCodes.Div); il.Emit(OpCodes.Stloc, locN2);
            il.Emit(OpCodes.Ldloc, locN2); il.Emit(OpCodes.Ldloc, locN2); il.Emit(OpCodes.Ldc_I8, 8L); il.Emit(OpCodes.Rem); il.Emit(OpCodes.Sub); il.Emit(OpCodes.Stloc, locN2);
            // left = fold(a, n2, stride)
            il.Emit(OpCodes.Ldarg_0); il.Emit(OpCodes.Ldloc, locN2); il.Emit(OpCodes.Ldarg_2); il.Emit(OpCodes.Call, dm);
            // right = fold(a + n2*stride*elemSize, n-n2, stride)
            PtrAtElems(() => il.Emit(OpCodes.Ldloc, locN2), applyStride: true);
            il.Emit(OpCodes.Ldarg_1); il.Emit(OpCodes.Ldloc, locN2); il.Emit(OpCodes.Sub); il.Emit(OpCodes.Ldarg_2); il.Emit(OpCodes.Call, dm);
            il.Emit(OpCodes.Add); il.Emit(OpCodes.Ret);

            return dm;
        }

        /// <summary>
        /// Emit the NDInnerLoopFunc kernel. PINNED (outStride==0): fold the whole stripe
        /// with <paramref name="fold"/> and accumulate into the seeded slot
        /// (<c>*out += fold(in, count, inS/sz)</c>). SLAB (outStride!=0): stream
        /// <c>out[c] += in[c]</c> (width-native vector add + scalar tail for the
        /// contiguous case, scalar strided otherwise).
        /// </summary>
        private static NDInnerLoopFunc EmitPairwiseSumKernel(NPTypeCode tc, Type clrType, int elemSize, DynamicMethod fold)
        {
            Type pVV = typeof(void).MakePointerType().MakePointerType(); // void**
            Type pL = typeof(long).MakePointerType();                    // long*
            Type pV = typeof(void).MakePointerType();                    // void*
            var dm = new DynamicMethod($"PwSum_{tc}", typeof(void), new[] { pVV, pL, typeof(long), pV },
                typeof(ILKernelGenerator), skipVisibility: true);
            var il = dm.GetILGenerator();
            OpCode ldT = LdindFloat(elemSize), stT = StindFloat(elemSize);

            var locIn = il.DeclareLocal(pV);
            var locOut = il.DeclareLocal(pV);
            var locInS = il.DeclareLocal(typeof(long));
            var locOutS = il.DeclareLocal(typeof(long));
            var locI = il.DeclareLocal(typeof(long));

            // in = dataptrs[0]; out = dataptrs[1]; inS = strides[0]; outS = strides[1];
            il.Emit(OpCodes.Ldarg_0); il.Emit(OpCodes.Ldind_I); il.Emit(OpCodes.Stloc, locIn);
            il.Emit(OpCodes.Ldarg_0); il.Emit(OpCodes.Ldc_I8, (long)IntPtr.Size); il.Emit(OpCodes.Conv_I); il.Emit(OpCodes.Add); il.Emit(OpCodes.Ldind_I); il.Emit(OpCodes.Stloc, locOut);
            il.Emit(OpCodes.Ldarg_1); il.Emit(OpCodes.Ldind_I8); il.Emit(OpCodes.Stloc, locInS);
            il.Emit(OpCodes.Ldarg_1); il.Emit(OpCodes.Ldc_I8, 8L); il.Emit(OpCodes.Conv_I); il.Emit(OpCodes.Add); il.Emit(OpCodes.Ldind_I8); il.Emit(OpCodes.Stloc, locOutS);

            var LSLAB = il.DefineLabel();
            il.Emit(OpCodes.Ldloc, locOutS); il.Emit(OpCodes.Ldc_I8, 0L); il.Emit(OpCodes.Bne_Un, LSLAB);

            // PINNED: *out = *out + fold(in, count, inS/sz)
            il.Emit(OpCodes.Ldloc, locOut);                 // store address
            il.Emit(OpCodes.Ldloc, locOut); il.Emit(ldT);   // *out
            il.Emit(OpCodes.Ldloc, locIn);                  // a
            il.Emit(OpCodes.Ldarg_2);                       // n = count
            il.Emit(OpCodes.Ldloc, locInS); il.Emit(OpCodes.Ldc_I8, (long)elemSize); il.Emit(OpCodes.Div); // stride = inS/sz
            il.Emit(OpCodes.Call, fold);
            il.Emit(OpCodes.Add);
            il.Emit(stT);
            il.Emit(OpCodes.Ret);

            // SLAB: out[c] += in[c]
            il.MarkLabel(LSLAB);
            var LSTRIDED = il.DefineLabel();
            // contiguous? inS==sz && outS==sz
            il.Emit(OpCodes.Ldloc, locInS); il.Emit(OpCodes.Ldc_I8, (long)elemSize); il.Emit(OpCodes.Bne_Un, LSTRIDED);
            il.Emit(OpCodes.Ldloc, locOutS); il.Emit(OpCodes.Ldc_I8, (long)elemSize); il.Emit(OpCodes.Bne_Un, LSTRIDED);

            int laneSlab = DirectILKernelGenerator.GetVectorCount(tc);
            int slabBits = DirectILKernelGenerator.VectorBits;
            MethodInfo mAddSlab = VectorMethodCache.BinaryX86(slabBits, "Add", clrType)
                                  ?? VectorMethodCache.Generic(slabBits, "Add", clrType, paramCount: 2);
            il.Emit(OpCodes.Ldc_I8, 0L); il.Emit(OpCodes.Stloc, locI);
            if (DirectILKernelGenerator.VectorBits >= 128 && laneSlab > 1)
            {
                // push (base + (i + offElems)*sz)
                void PushPtr(LocalBuilder bas, int offElems)
                {
                    il.Emit(OpCodes.Ldloc, bas); il.Emit(OpCodes.Ldloc, locI);
                    if (offElems != 0) { il.Emit(OpCodes.Ldc_I8, (long)offElems); il.Emit(OpCodes.Add); }
                    il.Emit(OpCodes.Ldc_I8, (long)elemSize); il.Emit(OpCodes.Mul); il.Emit(OpCodes.Conv_I); il.Emit(OpCodes.Add);
                }
                // out[i+off] += in[i+off]  (one vector; EmitVectorStore wants [V, ptr])
                void Step(int offElems)
                {
                    PushPtr(locOut, offElems); DirectILKernelGenerator.EmitVectorLoad(il, tc);
                    PushPtr(locIn, offElems); DirectILKernelGenerator.EmitVectorLoad(il, tc);
                    il.Emit(OpCodes.Call, mAddSlab);
                    PushPtr(locOut, offElems); DirectILKernelGenerator.EmitVectorStore(il, tc);
                }
                // 4x-unrolled streaming add (matches the generic kernel's unroll factor)
                var u4L = il.DefineLabel(); var u4E = il.DefineLabel();
                il.MarkLabel(u4L);
                il.Emit(OpCodes.Ldloc, locI); il.Emit(OpCodes.Ldc_I8, (long)laneSlab * 4); il.Emit(OpCodes.Add);
                il.Emit(OpCodes.Ldarg_2); il.Emit(OpCodes.Bgt, u4E);
                Step(0); Step(laneSlab); Step(laneSlab * 2); Step(laneSlab * 3);
                il.Emit(OpCodes.Ldloc, locI); il.Emit(OpCodes.Ldc_I8, (long)laneSlab * 4); il.Emit(OpCodes.Add); il.Emit(OpCodes.Stloc, locI);
                il.Emit(OpCodes.Br, u4L); il.MarkLabel(u4E);
                // 1x remainder
                var u1L = il.DefineLabel(); var u1E = il.DefineLabel();
                il.MarkLabel(u1L);
                il.Emit(OpCodes.Ldloc, locI); il.Emit(OpCodes.Ldc_I8, (long)laneSlab); il.Emit(OpCodes.Add);
                il.Emit(OpCodes.Ldarg_2); il.Emit(OpCodes.Bgt, u1E);
                Step(0);
                il.Emit(OpCodes.Ldloc, locI); il.Emit(OpCodes.Ldc_I8, (long)laneSlab); il.Emit(OpCodes.Add); il.Emit(OpCodes.Stloc, locI);
                il.Emit(OpCodes.Br, u1L); il.MarkLabel(u1E);
            }
            // scalar tail: for(; i<count; i++) *(out+i*sz) += *(in+i*sz)
            var tcL = il.DefineLabel(); var tcE = il.DefineLabel();
            il.MarkLabel(tcL);
            il.Emit(OpCodes.Ldloc, locI); il.Emit(OpCodes.Ldarg_2); il.Emit(OpCodes.Bge, tcE);
            il.Emit(OpCodes.Ldloc, locOut); il.Emit(OpCodes.Ldloc, locI); il.Emit(OpCodes.Ldc_I8, (long)elemSize); il.Emit(OpCodes.Mul); il.Emit(OpCodes.Conv_I); il.Emit(OpCodes.Add);
            il.Emit(OpCodes.Dup); il.Emit(ldT);
            il.Emit(OpCodes.Ldloc, locIn); il.Emit(OpCodes.Ldloc, locI); il.Emit(OpCodes.Ldc_I8, (long)elemSize); il.Emit(OpCodes.Mul); il.Emit(OpCodes.Conv_I); il.Emit(OpCodes.Add); il.Emit(ldT);
            il.Emit(OpCodes.Add); il.Emit(stT);
            il.Emit(OpCodes.Ldloc, locI); il.Emit(OpCodes.Ldc_I8, 1L); il.Emit(OpCodes.Add); il.Emit(OpCodes.Stloc, locI);
            il.Emit(OpCodes.Br, tcL); il.MarkLabel(tcE);
            il.Emit(OpCodes.Ret);

            // SLAB strided: for(k=0;k<count;k++) *(out+k*outS) += *(in+k*inS)
            il.MarkLabel(LSTRIDED);
            il.Emit(OpCodes.Ldc_I8, 0L); il.Emit(OpCodes.Stloc, locI);
            var ksL = il.DefineLabel(); var ksE = il.DefineLabel();
            il.MarkLabel(ksL);
            il.Emit(OpCodes.Ldloc, locI); il.Emit(OpCodes.Ldarg_2); il.Emit(OpCodes.Bge, ksE);
            il.Emit(OpCodes.Ldloc, locOut); il.Emit(OpCodes.Ldloc, locI); il.Emit(OpCodes.Ldloc, locOutS); il.Emit(OpCodes.Mul); il.Emit(OpCodes.Conv_I); il.Emit(OpCodes.Add);
            il.Emit(OpCodes.Dup); il.Emit(ldT);
            il.Emit(OpCodes.Ldloc, locIn); il.Emit(OpCodes.Ldloc, locI); il.Emit(OpCodes.Ldloc, locInS); il.Emit(OpCodes.Mul); il.Emit(OpCodes.Conv_I); il.Emit(OpCodes.Add); il.Emit(ldT);
            il.Emit(OpCodes.Add); il.Emit(stT);
            il.Emit(OpCodes.Ldloc, locI); il.Emit(OpCodes.Ldc_I8, 1L); il.Emit(OpCodes.Add); il.Emit(OpCodes.Stloc, locI);
            il.Emit(OpCodes.Br, ksL); il.MarkLabel(ksE);
            il.Emit(OpCodes.Ret);

            return dm.CreateDelegate<NDInnerLoopFunc>();
        }

        // =====================================================================
        // Complex128 pairwise (NumPy CDOUBLE pairwise_sum, loops_utils.h.src)
        // =====================================================================

        /// <summary>
        /// Emit NumPy's complex128 pairwise_sum as a self-recursive DynamicMethod returning
        /// Vector128&lt;double&gt; = [reSum, imSum]. A complex is two contiguous doubles [re,im],
        /// so ONE Vector128 per complex carries (re,im) in lockstep through the 4-accumulator
        /// block ((v0+v1)+(v2+v3)) and the n2-=n2%8 recursion split — bit-identical to
        /// np.add.reduce(complex128) for any complex stride (Load128 of a complex is [re,im]
        /// regardless of the stride BETWEEN complexes). Signature:
        /// <c>Vector128&lt;double&gt; foldC(void* a, long nComplex, long cstrideBytes)</c>.
        /// </summary>
        private static DynamicMethod EmitComplexPairwiseFold()
        {
            Type pV = typeof(void).MakePointerType();
            Type clr = typeof(double);
            Type v128 = VectorMethodCache.V(128, clr);
            var dm = new DynamicMethod("PwFoldC", v128, new[] { pV, typeof(long), typeof(long) },
                typeof(ILKernelGenerator), skipVisibility: true);
            var il = dm.GetILGenerator();
            MethodInfo mLoad = VectorMethodCache.LoadX86(128, clr) ?? VectorMethodCache.Load(128, clr);
            MethodInfo mAdd = VectorMethodCache.BinaryX86(128, "Add", clr) ?? VectorMethodCache.Generic(128, "Add", clr, paramCount: 2);
            MethodInfo mBcast = VectorMethodCache.CreateBroadcast(128, clr);

            var c = il.DeclareLocal(typeof(long));
            var lim = il.DeclareLocal(typeof(long));
            var n2 = il.DeclareLocal(typeof(long));
            var v0 = il.DeclareLocal(v128); var v1 = il.DeclareLocal(v128);
            var v2 = il.DeclareLocal(v128); var v3 = il.DeclareLocal(v128);
            var res = il.DeclareLocal(v128);

            // push Load128(a + idxExpr * cstrideBytes)  — idxExpr is a complex index
            void LoadAt(Action pushIdx)
            {
                il.Emit(OpCodes.Ldarg_0);
                pushIdx(); il.Emit(OpCodes.Ldarg_2); il.Emit(OpCodes.Mul); il.Emit(OpCodes.Conv_I); il.Emit(OpCodes.Add);
                il.Emit(OpCodes.Call, mLoad);
            }

            var LBASE = il.DefineLabel(); var LLEAF = il.DefineLabel(); var LREC = il.DefineLabel();

            // On AVX2 hosts every run goes to a 256-bit fold (ILKernelGenerator.Reduction.Pairwise.Runs.cs: two complexes
            // per register, two-leaf nodes) — the same bits, about twice the throughput: a contiguous (16-byte stride) or
            // reversed (-16) run to its own kind, any other stride to the any-stride fold (one 128-bit load per complex).
            // The 128-bit path below remains for hosts without AVX2.
            if (PairwiseRunKindsSupported)
            {
                foreach (var (strideBytes, kind) in new[] { (16L, PairwiseRunKind.Contiguous), (-16L, PairwiseRunKind.Reversed) })
                {
                    var runFold = GetComplexPairwiseRunFold(kind);
                    var next = il.DefineLabel();
                    il.Emit(OpCodes.Ldarg_2); il.Emit(OpCodes.Ldc_I8, strideBytes); il.Emit(OpCodes.Bne_Un, next);
                    il.Emit(OpCodes.Ldarg_0); il.Emit(OpCodes.Ldarg_1); il.Emit(OpCodes.Call, runFold); il.Emit(OpCodes.Ret);
                    il.MarkLabel(next);
                }

                il.Emit(OpCodes.Ldarg_0); il.Emit(OpCodes.Ldarg_1); il.Emit(OpCodes.Ldarg_2);
                il.Emit(OpCodes.Call, GetComplexPairwiseStridedFold());
                il.Emit(OpCodes.Ret);
            }

            il.Emit(OpCodes.Ldarg_1); il.Emit(OpCodes.Ldc_I8, 4L); il.Emit(OpCodes.Blt, LBASE);
            il.Emit(OpCodes.Ldarg_1); il.Emit(OpCodes.Ldc_I8, 64L); il.Emit(OpCodes.Ble, LLEAF);
            il.Emit(OpCodes.Br, LREC);

            // BASE nc<4: acc=[-0,-0]; for c in [0,nc): acc += complex[c]
            il.MarkLabel(LBASE);
            il.Emit(OpCodes.Ldc_R8, -0.0); il.Emit(OpCodes.Call, mBcast); il.Emit(OpCodes.Stloc, res);
            il.Emit(OpCodes.Ldc_I8, 0L); il.Emit(OpCodes.Stloc, c);
            var bL = il.DefineLabel(); var bE = il.DefineLabel();
            il.MarkLabel(bL);
            il.Emit(OpCodes.Ldloc, c); il.Emit(OpCodes.Ldarg_1); il.Emit(OpCodes.Bge, bE);
            il.Emit(OpCodes.Ldloc, res); LoadAt(() => il.Emit(OpCodes.Ldloc, c)); il.Emit(OpCodes.Call, mAdd); il.Emit(OpCodes.Stloc, res);
            il.Emit(OpCodes.Ldloc, c); il.Emit(OpCodes.Ldc_I8, 1L); il.Emit(OpCodes.Add); il.Emit(OpCodes.Stloc, c);
            il.Emit(OpCodes.Br, bL); il.MarkLabel(bE);
            il.Emit(OpCodes.Ldloc, res); il.Emit(OpCodes.Ret);

            // LEAF nc<=64: v0..v3 = complexes 0..3; loop c+=4 accumulating; res=(v0+v1)+(v2+v3); tail
            il.MarkLabel(LLEAF);
            LoadAt(() => il.Emit(OpCodes.Ldc_I8, 0L)); il.Emit(OpCodes.Stloc, v0);
            LoadAt(() => il.Emit(OpCodes.Ldc_I8, 1L)); il.Emit(OpCodes.Stloc, v1);
            LoadAt(() => il.Emit(OpCodes.Ldc_I8, 2L)); il.Emit(OpCodes.Stloc, v2);
            LoadAt(() => il.Emit(OpCodes.Ldc_I8, 3L)); il.Emit(OpCodes.Stloc, v3);
            il.Emit(OpCodes.Ldarg_1); il.Emit(OpCodes.Ldarg_1); il.Emit(OpCodes.Ldc_I8, 4L); il.Emit(OpCodes.Rem); il.Emit(OpCodes.Sub); il.Emit(OpCodes.Stloc, lim);
            il.Emit(OpCodes.Ldc_I8, 4L); il.Emit(OpCodes.Stloc, c);
            var lL = il.DefineLabel(); var lE = il.DefineLabel();
            il.MarkLabel(lL);
            il.Emit(OpCodes.Ldloc, c); il.Emit(OpCodes.Ldloc, lim); il.Emit(OpCodes.Bge, lE);
            void Acc(LocalBuilder vv, int m)
            {
                il.Emit(OpCodes.Ldloc, vv);
                LoadAt(() => { il.Emit(OpCodes.Ldloc, c); if (m != 0) { il.Emit(OpCodes.Ldc_I8, (long)m); il.Emit(OpCodes.Add); } });
                il.Emit(OpCodes.Call, mAdd); il.Emit(OpCodes.Stloc, vv);
            }
            Acc(v0, 0); Acc(v1, 1); Acc(v2, 2); Acc(v3, 3);
            il.Emit(OpCodes.Ldloc, c); il.Emit(OpCodes.Ldc_I8, 4L); il.Emit(OpCodes.Add); il.Emit(OpCodes.Stloc, c);
            il.Emit(OpCodes.Br, lL); il.MarkLabel(lE);
            il.Emit(OpCodes.Ldloc, v0); il.Emit(OpCodes.Ldloc, v1); il.Emit(OpCodes.Call, mAdd);
            il.Emit(OpCodes.Ldloc, v2); il.Emit(OpCodes.Ldloc, v3); il.Emit(OpCodes.Call, mAdd);
            il.Emit(OpCodes.Call, mAdd); il.Emit(OpCodes.Stloc, res);
            var tL = il.DefineLabel(); var tE = il.DefineLabel();
            il.MarkLabel(tL);
            il.Emit(OpCodes.Ldloc, c); il.Emit(OpCodes.Ldarg_1); il.Emit(OpCodes.Bge, tE);
            il.Emit(OpCodes.Ldloc, res); LoadAt(() => il.Emit(OpCodes.Ldloc, c)); il.Emit(OpCodes.Call, mAdd); il.Emit(OpCodes.Stloc, res);
            il.Emit(OpCodes.Ldloc, c); il.Emit(OpCodes.Ldc_I8, 1L); il.Emit(OpCodes.Add); il.Emit(OpCodes.Stloc, c);
            il.Emit(OpCodes.Br, tL); il.MarkLabel(tE);
            il.Emit(OpCodes.Ldloc, res); il.Emit(OpCodes.Ret);

            // REC nc>64: n2=nc; n2-=n2%8; left=n2/2; foldC(a,left,cs) + foldC(a+left*cs, nc-left, cs)
            il.MarkLabel(LREC);
            il.Emit(OpCodes.Ldarg_1); il.Emit(OpCodes.Stloc, n2);
            il.Emit(OpCodes.Ldloc, n2); il.Emit(OpCodes.Ldloc, n2); il.Emit(OpCodes.Ldc_I8, 8L); il.Emit(OpCodes.Rem); il.Emit(OpCodes.Sub); il.Emit(OpCodes.Stloc, n2);
            il.Emit(OpCodes.Ldloc, n2); il.Emit(OpCodes.Ldc_I8, 2L); il.Emit(OpCodes.Div); il.Emit(OpCodes.Stloc, n2); // n2 := left
            il.Emit(OpCodes.Ldarg_0); il.Emit(OpCodes.Ldloc, n2); il.Emit(OpCodes.Ldarg_2); il.Emit(OpCodes.Call, dm);
            il.Emit(OpCodes.Ldarg_0); il.Emit(OpCodes.Ldloc, n2); il.Emit(OpCodes.Ldarg_2); il.Emit(OpCodes.Mul); il.Emit(OpCodes.Conv_I); il.Emit(OpCodes.Add);
            il.Emit(OpCodes.Ldarg_1); il.Emit(OpCodes.Ldloc, n2); il.Emit(OpCodes.Sub); il.Emit(OpCodes.Ldarg_2); il.Emit(OpCodes.Call, dm);
            il.Emit(OpCodes.Call, mAdd); il.Emit(OpCodes.Ret);

            return dm;
        }

        /// <summary>
        /// Emit the complex128 NDInnerLoopFunc. PINNED: <c>*out += foldC(in, count, inS)</c>
        /// as one Vector128 add. SLAB: <c>out[k] += in[k]</c> per complex (Vector128).
        /// </summary>
        private static NDInnerLoopFunc EmitComplexPairwiseSumKernel(DynamicMethod fold)
        {
            Type pVV = typeof(void).MakePointerType().MakePointerType();
            Type pL = typeof(long).MakePointerType();
            Type pV = typeof(void).MakePointerType();
            Type clr = typeof(double);
            var dm = new DynamicMethod("PwSumC", typeof(void), new[] { pVV, pL, typeof(long), pV },
                typeof(ILKernelGenerator), skipVisibility: true);
            var il = dm.GetILGenerator();
            MethodInfo mLoad = VectorMethodCache.LoadX86(128, clr) ?? VectorMethodCache.Load(128, clr);
            MethodInfo mAdd = VectorMethodCache.BinaryX86(128, "Add", clr) ?? VectorMethodCache.Generic(128, "Add", clr, paramCount: 2);
            MethodInfo mStore = VectorMethodCache.Store(128, clr); // Vector128.Store(V, ptr) — [V, ptr]
            // contiguous SLAB streams the interleaved (re,im) doubles at full width (Vector256 on AVX2)
            int slabBits = DirectILKernelGenerator.VectorBits;
            int laneD = DirectILKernelGenerator.GetVectorCount(NPTypeCode.Double);
            MethodInfo mAddD = VectorMethodCache.BinaryX86(slabBits, "Add", clr) ?? VectorMethodCache.Generic(slabBits, "Add", clr, paramCount: 2);

            var locIn = il.DeclareLocal(pV); var locOut = il.DeclareLocal(pV);
            var locInS = il.DeclareLocal(typeof(long)); var locOutS = il.DeclareLocal(typeof(long));
            var k = il.DeclareLocal(typeof(long));
            var nD = il.DeclareLocal(typeof(long));

            il.Emit(OpCodes.Ldarg_0); il.Emit(OpCodes.Ldind_I); il.Emit(OpCodes.Stloc, locIn);
            il.Emit(OpCodes.Ldarg_0); il.Emit(OpCodes.Ldc_I8, (long)IntPtr.Size); il.Emit(OpCodes.Conv_I); il.Emit(OpCodes.Add); il.Emit(OpCodes.Ldind_I); il.Emit(OpCodes.Stloc, locOut);
            il.Emit(OpCodes.Ldarg_1); il.Emit(OpCodes.Ldind_I8); il.Emit(OpCodes.Stloc, locInS);
            il.Emit(OpCodes.Ldarg_1); il.Emit(OpCodes.Ldc_I8, 8L); il.Emit(OpCodes.Conv_I); il.Emit(OpCodes.Add); il.Emit(OpCodes.Ldind_I8); il.Emit(OpCodes.Stloc, locOutS);

            var LSLAB = il.DefineLabel();
            il.Emit(OpCodes.Ldloc, locOutS); il.Emit(OpCodes.Ldc_I8, 0L); il.Emit(OpCodes.Bne_Un, LSLAB);
            // PINNED: Store(out, Add(Load(out), foldC(in, count, inS)))
            il.Emit(OpCodes.Ldloc, locOut); il.Emit(OpCodes.Call, mLoad);
            il.Emit(OpCodes.Ldloc, locIn); il.Emit(OpCodes.Ldarg_2); il.Emit(OpCodes.Ldloc, locInS); il.Emit(OpCodes.Call, fold);
            il.Emit(OpCodes.Call, mAdd);
            il.Emit(OpCodes.Ldloc, locOut); il.Emit(OpCodes.Call, mStore);
            il.Emit(OpCodes.Ret);

            // SLAB
            il.MarkLabel(LSLAB);
            var LCStrided = il.DefineLabel();
            // contiguous (inS==outS==16)? stream the 2*count interleaved doubles with a
            // full-width (Vector256) 4x-unrolled add — bit-identical to per-complex add.
            il.Emit(OpCodes.Ldloc, locInS); il.Emit(OpCodes.Ldc_I8, 16L); il.Emit(OpCodes.Bne_Un, LCStrided);
            il.Emit(OpCodes.Ldloc, locOutS); il.Emit(OpCodes.Ldc_I8, 16L); il.Emit(OpCodes.Bne_Un, LCStrided);
            il.Emit(OpCodes.Ldarg_2); il.Emit(OpCodes.Ldc_I8, 2L); il.Emit(OpCodes.Mul); il.Emit(OpCodes.Stloc, nD); // nD = 2*count doubles
            il.Emit(OpCodes.Ldc_I8, 0L); il.Emit(OpCodes.Stloc, k);
            if (slabBits >= 128 && laneD > 1)
            {
                void PushD(LocalBuilder bas, int off)
                {
                    il.Emit(OpCodes.Ldloc, bas); il.Emit(OpCodes.Ldloc, k);
                    if (off != 0) { il.Emit(OpCodes.Ldc_I8, (long)off); il.Emit(OpCodes.Add); }
                    il.Emit(OpCodes.Ldc_I8, 8L); il.Emit(OpCodes.Mul); il.Emit(OpCodes.Conv_I); il.Emit(OpCodes.Add);
                }
                void StepD(int off)
                {
                    PushD(locOut, off); DirectILKernelGenerator.EmitVectorLoad(il, NPTypeCode.Double);
                    PushD(locIn, off); DirectILKernelGenerator.EmitVectorLoad(il, NPTypeCode.Double);
                    il.Emit(OpCodes.Call, mAddD);
                    PushD(locOut, off); DirectILKernelGenerator.EmitVectorStore(il, NPTypeCode.Double);
                }
                var u4L = il.DefineLabel(); var u4E = il.DefineLabel();
                il.MarkLabel(u4L);
                il.Emit(OpCodes.Ldloc, k); il.Emit(OpCodes.Ldc_I8, (long)laneD * 4); il.Emit(OpCodes.Add); il.Emit(OpCodes.Ldloc, nD); il.Emit(OpCodes.Bgt, u4E);
                StepD(0); StepD(laneD); StepD(laneD * 2); StepD(laneD * 3);
                il.Emit(OpCodes.Ldloc, k); il.Emit(OpCodes.Ldc_I8, (long)laneD * 4); il.Emit(OpCodes.Add); il.Emit(OpCodes.Stloc, k);
                il.Emit(OpCodes.Br, u4L); il.MarkLabel(u4E);
                var u1L = il.DefineLabel(); var u1E = il.DefineLabel();
                il.MarkLabel(u1L);
                il.Emit(OpCodes.Ldloc, k); il.Emit(OpCodes.Ldc_I8, (long)laneD); il.Emit(OpCodes.Add); il.Emit(OpCodes.Ldloc, nD); il.Emit(OpCodes.Bgt, u1E);
                StepD(0);
                il.Emit(OpCodes.Ldloc, k); il.Emit(OpCodes.Ldc_I8, (long)laneD); il.Emit(OpCodes.Add); il.Emit(OpCodes.Stloc, k);
                il.Emit(OpCodes.Br, u1L); il.MarkLabel(u1E);
            }
            // scalar double tail: for(; k<nD; k++) outd[k] += ind[k]
            var dtL = il.DefineLabel(); var dtE = il.DefineLabel();
            il.MarkLabel(dtL);
            il.Emit(OpCodes.Ldloc, k); il.Emit(OpCodes.Ldloc, nD); il.Emit(OpCodes.Bge, dtE);
            il.Emit(OpCodes.Ldloc, locOut); il.Emit(OpCodes.Ldloc, k); il.Emit(OpCodes.Ldc_I8, 8L); il.Emit(OpCodes.Mul); il.Emit(OpCodes.Conv_I); il.Emit(OpCodes.Add);
            il.Emit(OpCodes.Dup); il.Emit(OpCodes.Ldind_R8);
            il.Emit(OpCodes.Ldloc, locIn); il.Emit(OpCodes.Ldloc, k); il.Emit(OpCodes.Ldc_I8, 8L); il.Emit(OpCodes.Mul); il.Emit(OpCodes.Conv_I); il.Emit(OpCodes.Add); il.Emit(OpCodes.Ldind_R8);
            il.Emit(OpCodes.Add); il.Emit(OpCodes.Stind_R8);
            il.Emit(OpCodes.Ldloc, k); il.Emit(OpCodes.Ldc_I8, 1L); il.Emit(OpCodes.Add); il.Emit(OpCodes.Stloc, k);
            il.Emit(OpCodes.Br, dtL); il.MarkLabel(dtE);
            il.Emit(OpCodes.Ret);

            // strided SLAB: for(k=0;k<count;k++) out[k] += in[k]  (Vector128 per complex)
            il.MarkLabel(LCStrided);
            il.Emit(OpCodes.Ldc_I8, 0L); il.Emit(OpCodes.Stloc, k);
            var sL = il.DefineLabel(); var sE = il.DefineLabel();
            il.MarkLabel(sL);
            il.Emit(OpCodes.Ldloc, k); il.Emit(OpCodes.Ldarg_2); il.Emit(OpCodes.Bge, sE);
            il.Emit(OpCodes.Ldloc, locOut); il.Emit(OpCodes.Ldloc, k); il.Emit(OpCodes.Ldloc, locOutS); il.Emit(OpCodes.Mul); il.Emit(OpCodes.Conv_I); il.Emit(OpCodes.Add); il.Emit(OpCodes.Call, mLoad);
            il.Emit(OpCodes.Ldloc, locIn); il.Emit(OpCodes.Ldloc, k); il.Emit(OpCodes.Ldloc, locInS); il.Emit(OpCodes.Mul); il.Emit(OpCodes.Conv_I); il.Emit(OpCodes.Add); il.Emit(OpCodes.Call, mLoad);
            il.Emit(OpCodes.Call, mAdd);
            il.Emit(OpCodes.Ldloc, locOut); il.Emit(OpCodes.Ldloc, k); il.Emit(OpCodes.Ldloc, locOutS); il.Emit(OpCodes.Mul); il.Emit(OpCodes.Conv_I); il.Emit(OpCodes.Add); il.Emit(OpCodes.Call, mStore);
            il.Emit(OpCodes.Ldloc, k); il.Emit(OpCodes.Ldc_I8, 1L); il.Emit(OpCodes.Add); il.Emit(OpCodes.Stloc, k);
            il.Emit(OpCodes.Br, sL); il.MarkLabel(sE);
            il.Emit(OpCodes.Ret);

            return dm.CreateDelegate<NDInnerLoopFunc>();
        }
    }
}
