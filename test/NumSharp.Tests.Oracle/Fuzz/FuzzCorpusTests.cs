using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Json;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using NumSharp.Tests.Fuzz;

namespace NumSharp.Tests.Fuzz
{
    /// <summary>
    ///     Differential matrix: replay every committed NumPy oracle case through NumSharp and
    ///     bit-compare. One test per corpus file; a failure lists every divergent cell so the
    ///     whole matrix is visible at once (not first-failure-wins). Runs in CI under FuzzMatrix.
    /// </summary>
    [TestClass]
    public partial class FuzzCorpusTests
    {
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void Astype_Smoke() => RunCorpus("astype_smoke.jsonl");

        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void Astype_Full() => RunCorpus("astype_full.jsonl");

        /// <summary>
        ///     float32 / float64 → int8 / uint8 / int16 / uint16 / int32 at every integer width's edges (±1 ulp, ±0.5,
        ///     2^31, 2^63, NaN payloads, a signalling NaN, ±inf, subnormals) in short, contiguous, strided and reversed
        ///     layouts: the scalar converter (<c>Converts.ToInt32(double)</c>, the whole cast body off x86) and the x86
        ///     vector body. Zero excuses (valueclass <c>castedge</c>); generator <c>gen_oracle.py cast_boundary</c>.
        /// </summary>
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void Cast_Boundary() => RunCorpus("cast_boundary.jsonl");

        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void Binary_Arith() => RunCorpus("binary_arith.jsonl");

        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void Comparison() => RunCorpus("comparison.jsonl");

        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void Creation() => RunCorpus("creation.jsonl");

        /// <summary>
        ///     <c>np.ndarray(shape, dtype, buffer, offset, strides, order)</c> against NumPy's <c>ndarray.__new__</c>: every
        ///     success as its values and its layout (flags + byte strides), every failure as NumPy's exception (plan
        ///     <c>docs/plans/np-ndarray-parity.md</c>).
        /// </summary>
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void NdarrayCtor() => RunCorpus("ndarray_ctor.jsonl");

        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void Conversion() => RunCorpus("conversion.jsonl");

        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void Unary() => RunHostLibmCorpus("unary.jsonl");

        // The float32 kernels NumSharp ports from NumPy itself — exp, log, sin, cos (and rad2deg/
        // deg2rad, whose constant is now formed at float precision like NumPy's macro) — all held
        // BIT-EXACT: the MisalignedRegistry "unary ~ULP" excuse is carved out for every one of them.
        // Curated per kernel, because the generic unary tier's shared float pool barely reaches a
        // polynomial: every NaN spelling, exp's two saturation boundaries +-1 ULP and its
        // subnormal-output band, log's 1/sqrt(2) mantissa split and subnormal rescale, the quadrant
        // seams and BOTH Cody-Waite libc cutoffs for the trig pair, each NumPy-documented
        // worst-error input, and the FMA-contraction tie — across contiguous, 2-D, F-view, strided,
        // reversed, offset, broadcast, 0-d, empty and the narrow-integer inputs that share the loop.
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void NumPyFloat32Kernels() => RunHostLibmCorpus("numpy_f32_kernels.jsonl");

        // The float64 half of the same claim, and the ONLY one of the ported kernels that has one:
        // NumPy ships its own table-driven tanh at f8 as well (loops_hyperbolic), where exp/log/sin/
        // cos fall through to the platform's scalar npy_* and already agree bit-for-bit. Same layout
        // sweep as above, over the f8 subinterval seams, the saturation cut, +-0/+-inf/NaN and the
        // integer dtypes that promote INTO this loop (int32 and wider).
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void NumPyFloat64Kernels() => RunCorpus("numpy_f64_kernels.jsonl");

        // The NaN-operand order of float add / multiply, with subtract / divide as controls: when BOTH
        // operands are NaN, numpy 2.4.2 win-amd64 keeps the SECOND operand's NaN on every loop path but
        // one — the AVX2 scalar-broadcast loop keeps the broadcast operand's NaN in its 2-vector blocks
        // and the array operand's in its tail (gen_oracle.gen_nan_order has the probed rule). Every
        // other tier tokenizes NaN; these cases carry params.nan_bits, so their NaN payloads compare
        // RAW on an x86 X86_V3 host (IsNaNOperandOrderCase) and any payload or sign difference fails.
        // Portable across operating systems: NumSharp's NaN choice is explicit, not the JIT's. Section G
        // adds the float16 scans, complex128 subtract and the other paths a 2026-10-03 probe found
        // matching; the paths that still differ are [OpenBugs] (NumSharp.Tests/OpenBugs.NaNOperandOrder.cs).
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void NaNOperandOrder() => RunCorpus("nan_order.jsonl");

        // How a reduction STARTS, seen through the sign of a zero result: NumPy's add.reduce starts from the
        // +0.0 identity (a sum of only -0.0 values is +0.0, one element included), add.accumulate copies the
        // first element, multiply's identity 1+0j shows on a lone complex element, a median is np.mean of its
        // middle elements, a size-1 np.dot operand is a scalar, and the default einsum accumulates into a
        // zero-filled output. The ordinary pools never make such a result (their size-1 layouts hold NaN), so no
        // other tier reaches the start rule. Every operand is all -0.0 (or zeros under a negative spacing) over
        // the size-1, length-1-axis and longer shapes in C / transposed / reversed / stepped layouts. The cells
        // NumSharp gets wrong are the corpus carve (gen_oracle._rs_carved, each rule naming its pin) and are
        // [OpenBugs]-pinned in NumSharp.Tests/OpenBugs.Reductions.cs; the 7,942 kept cells must stay bit-exact.
        // The comparison is the ordinary one: BitDiff tokenizes NaN, never a signed zero.
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void ReductionStart() => RunCorpus("reduce_start.jsonl");

        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void Reduce() => RunCorpus("reduce.jsonl");

        // np.sum's identity-seeded add reduction (gen_sum_identity): NumPy assigns the identity +0.0 to the
        // result and only then adds every element, so a sum of only negative zeros is +0.0 — on every route a
        // reduction can take (one element, a length-1 axis, contiguous / strided / reversed / F / broadcast,
        // every axis, keepdims) and for the reductions built on it (mean, nansum, nanmean, average,
        // ndarray.sum). Section "d" adds np.sum's dtype= loop for every pair of the 13 NumPy dtypes. Those
        // values are exact and order-independent. Section "s" is the opposite: order-SENSITIVE float sums and
        // means over every layout NpyIter schedules differently (one run, per-run calls, buffered fills,
        // np.setbufsize 16 / 32), which only NumPy's own call schedule reproduces (NumPyAddReduce). The whole
        // tier is held to ZERO excuses (MisalignedRegistry returns null for its valueclass); reduce.jsonl's
        // pools rarely reach a signed zero, and its summation-order excuse would have swallowed the -0.0 the
        // engine's copy shortcuts returned.
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void SumIdentity() => RunCorpus("sum_identity.jsonl");

        // np.var / np.std as NumPy's _var / _std (gen_varstd, plan api-parameter-parity A2): every catalog layout x
        // dtype x axis x keepdims x ddof {0, 1}, ddof at and past the reduced count, dtype= for every (input, loop)
        // pair, special values in one element, np.setbufsize fills of a cast loop and order-sensitive sizes. Held to
        // ZERO excuses (the "varstd" valueclass): before the port, the degenerate sizes, every dtype= and every ddof
        // >= n gave other values or dtypes, hidden from the older tiers, which never passed ddof= or dtype=.
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void VarStd() => RunCorpus("varstd.jsonl");

        // The same tier with the chunked deviation sums FORCED (DefaultEngine.VarStdChunkBytesTestOverride = 64
        // bytes): every axis case and every flat cast case takes ChunkedDeviationSum / RowBlockDeviationSum /
        // FlatFillDeviationSum instead of the one-buffer route, which only arrays of 8 MiB and more reach otherwise.
        // The answers must still be NumPy's to the bit, and the counter proves the routes ran.
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void VarStdChunked()
        {
            int before = NumSharp.Backends.DefaultEngine.VarStdChunkedRuns;
            NumSharp.Backends.DefaultEngine.VarStdChunkBytesTestOverride = 64;
            try
            {
                RunCorpus("varstd.jsonl");
            }
            finally
            {
                NumSharp.Backends.DefaultEngine.VarStdChunkBytesTestOverride = 0;
            }
            Assert.IsTrue(NumSharp.Backends.DefaultEngine.VarStdChunkedRuns - before > 1000,
                "the forced chunked routes ran only " + (NumSharp.Backends.DefaultEngine.VarStdChunkedRuns - before) + " times");
        }

        // np.nanvar / np.nanstd as NumPy's nanvar / nanstd (gen_nanvarstd, plan api-parameter-parity A3): every catalog
        // layout (refilled with finite values and NaNs) x dtype x axis x keepdims x ddof {0, 1}, NaN patterns (one, all,
        // an all-NaN slice per axis, NaN in a complex part, inf), ddof past the non-NaN count of uneven slices, dtype= for
        // every (input, loop) pair, special values, np.setbufsize fills of a cast loop, order-sensitive sizes, empty
        // inputs and 0-d axes. Held to ZERO excuses (the "nanvarstd" valueclass): before the port, a 1-D axis gave (1,),
        // keepdims was dropped, ddof past the count gave 0 instead of NaN, an inf gave 0, float16 / float32 summed in
        // double, and dtype= did not exist.
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void NanVarStd() => RunCorpus("nanvarstd.jsonl");

        // np.mean as NumPy's _mean (gen_mean_loops, plan api-parameter-parity X9): every catalog layout x dtype x axis x
        // keepdims, dtype= for every (input, loop) pair (nine loops incl. integer and bool ones), empty and 0-d inputs,
        // special values (complex parts, uint64 past 2**63, a broadcast operand), order-sensitive sizes (float offsets,
        // int64 near 2**62) and np.setbufsize fills. Held to ZERO excuses (the "meanloops" valueclass): before the port an
        // axis cast loop summed as doubles, a complex sum was divided part by part, an integer loop did not wrap and an
        // empty slice in it threw, float16 summed in double, and a broadcast uint64 read as int64.
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void MeanLoops() => RunCorpus("mean_loops.jsonl");

        // np.nanmean as NumPy's nanmean (gen_nanmean, plan api-parameter-parity A7): every catalog layout (refilled with
        // finite values and NaNs) x dtype x axis x keepdims, NaN patterns (one, all, an all-NaN slice per axis, NaN or inf
        // in a complex part), dtype= for every (input, loop) pair, special values, np.setbufsize fills, order-sensitive
        // sizes, empty and 0-d inputs. Held to ZERO excuses (the "nanmean" valueclass): before the port an integer input
        // dropped keepdims, float16 / float32 summed in double, a complex sum was divided part by part (an infinite part
        // left the other finite), and dtype= did not exist.
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void NanMean() => RunCorpus("nanmean.jsonl");

        // np.evaluate / NDExpr: fused trees over the pairwise + single layouts, every dtype, weak /
        // strong literals, comparisons / where / min-max / logical nodes, the unary catalog, root
        // reductions (flat + axis + keepdims) and out= (returned view + whole out base). NumPy has
        // no fusion, so the oracle is its UNFUSED node-by-node chain — exactly the contract
        // np.evaluate claims (per-node result_type incl. NEP50 weak literals, bit-compatible values).
        // Grammar + node map: OpRegistry.Evaluate.cs <-> gen_oracle.gen_evaluate. Windows-CRT-pinned
        // like the unary tier: the transcendental nodes call the same ucrtbase libm NumPy does.
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void Evaluate() => RunHostLibmCorpus("evaluate.jsonl");

        /// <summary>
        ///     np.evaluate over what is not one ufunc's loop: the functions of NumPy that other nodes compute (np.sinc, np.i0,
        ///     np.nan_to_num, np.isreal, np.modf's and np.frexp's parts, np.float_power, np.ldexp) and np.isin, which runs as a statement
        ///     of its own, over every dtype, in four layouts and between other nodes; reductions and functions over whole arrays inside an
        ///     expression, in the formulas one writes with them and anywhere in random ones, whose refusals have to come in NumPy's order;
        ///     and several expressions in one call, which share parts and are written anywhere, over their operands too.
        /// </summary>
        /// <remarks>
        ///     A corpus of its own for its size only: the grammar, the evaluator and the four ways of replaying it are
        ///     <see cref="Evaluate"/>'s. Complex np.sinc and complex np.float_power are left out: their bits are the C library's
        ///     <c>csin</c> and <c>cpow</c>.
        /// </remarks>
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void EvaluateStatements() => RunHostLibmCorpus("evaluate_statements.jsonl");

        /// <summary>
        ///     The evaluate tiers again with every tree written over positional operands: the case's operands from the last to the
        ///     first, behind one that no leaf names. The answers, their layouts and the texts of the refusals are the same
        ///     cells, because a leaf only says where its array comes from.
        /// </summary>
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void EvaluateOverPositionalOperands()
        {
            OpRegistry.EvaluatesPositionally.Value = true;
            try
            {
                RunHostLibmCorpus("evaluate.jsonl");
                RunHostLibmCorpus("evaluate_statements.jsonl");
            }
            finally
            {
                OpRegistry.EvaluatesPositionally.Value = false;
            }
        }

        /// <summary>
        ///     The evaluate tiers again with every part that a call repeats evaluated first (<c>NDExprRepeats</c>), which over the
        ///     corpus' small operands the engine finds cheaper to repeat. How an expression is divided never shows in its answer,
        ///     its layout or its refusals.
        /// </summary>
        /// <remarks>The limit is the process's own: a tier that replays at the same time divides its expressions too, to the same
        ///     answers.</remarks>
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void EvaluateInParts()
        {
            long limit = NumSharp.Backends.Iteration.NDExprRepeats.WorthAnEvaluation;
            NumSharp.Backends.Iteration.NDExprRepeats.WorthAnEvaluation = 0;
            try
            {
                RunHostLibmCorpus("evaluate.jsonl");
                RunHostLibmCorpus("evaluate_statements.jsonl");
            }
            finally
            {
                NumSharp.Backends.Iteration.NDExprRepeats.WorthAnEvaluation = limit;
            }
        }

        /// <summary>
        ///     The evaluate tiers twice more: with every expression divided by the ways of its nodes (<c>NDExprRoutes</c>), the engine's
        ///     loops beside vector and element kernels, and with every one computed element by element. The planner takes the first
        ///     for long loops where it pays and the second for short ones, which most of the corpus' operands are; neither may show
        ///     in an answer, its layout or its refusal.
        /// </summary>
        /// <param name="kernels">The <see cref="NumSharp.Backends.Iteration.NDExprKernels"/>, by name.</param>
        /// <exception cref="AssertFailedException">A case differs from NumPy's answer.</exception>
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        [DataRow("Divided"), DataRow("ByElement")]
        public void EvaluateWith(string kernels)
        {
            OpRegistry.EvaluatesWith.Value = Enum.Parse<NumSharp.Backends.Iteration.NDExprKernels>(kernels);
            try
            {
                RunHostLibmCorpus("evaluate.jsonl");
                RunHostLibmCorpus("evaluate_statements.jsonl");
            }
            finally
            {
                OpRegistry.EvaluatesWith.Value = default;
            }
        }

        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void Where() => RunCorpus("where.jsonl");

        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void Place() => RunCorpus("place.jsonl");

        // np.putmask — sibling of place, but the values cursor advances by POSITION (every element),
        // so a.flat[i] = values.flat[i % nv]. 11 dtypes x 3 value modes (scalar nv==1 / cycle nv==3 /
        // long nv==size) x 8 layouts incl. the non-contiguous writeback path (f/transposed/strided/negstride).
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void PutMask() => RunCorpus("putmask.jsonl");

        // T8 linear algebra: matmul / dot / outer across the gufunc shape space (2-D, 1-D promotion,
        // batched/broadcast stacks), 6 dtypes, and C/F operand layouts.
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void Matmul() => RunCorpus("matmul.jsonl");

        // np.dot / np.matmul BYTE parity through the opt-in NumSharp.Interop.OpenBLAS engine.
        // The ordinary Matmul tier above cannot see this: its operands are small integers and its
        // deepest contraction is k=4, where every summation order agrees. This tier sweeps k over
        // the panel boundaries with random floats, in every layout the two NumPy dispatchers route
        // differently (gemm / both gemv directions / ?dot / syrk / the portable loop / batched /
        // N-D dot) — where NumSharp's own GEMM diverges from NumPy on up to 94% of elements.
        //
        // The backend comes from the OPTIONAL NumSharp.Interop.OpenBLAS package and is assigned to
        // the cached DefaultEngine's one Blas property; NumSharp.Core itself remains 100% managed.
        // The property affects arrays already constructed as well as new ones.
        //
        // HOST-PINNED, like the MSVC-pinned cast kernels: the expected bytes come out of a
        // specific BLAS binary, dispatched to a specific CPU kernel, at a specific thread count.
        // A host that cannot load that library — or loads a different one — makes the tier
        // INCONCLUSIVE with the reason, never red: a machine without NumPy's wheel has nothing to
        // be wrong about. See matmul_parity.host.jsonl for the pin and docs/stale-docs/GEMM_PARITY.md.
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void MatmulParity()
        {
            var pin = MatmulParityPin.Load();
            string mismatch = pin.TryEnableParityBackend();
            if (mismatch != null)
                Assert.Inconclusive(mismatch);

            try
            {
                RunCorpus("matmul_parity.jsonl");
            }
            finally
            {
                NumSharp.Interop.OpenBLAS.OpenBlasEngine.Disable();
            }
        }

        // The LAPACK FACTORISATION family byte parity through the opt-in NumSharp.Interop.OpenBLAS
        // engine: np.linalg.{cholesky,eig,eigvals,eigh,eigvalsh,svd,svdvals,pinv,matrix_rank,cond,
        // lstsq,qr} and np.linalg.norm{2,-2,'nuc'}. NumSharp.Core ships NO managed LU/QR/SVD/eigen
        // solver — these compute ONLY through the backend — and the result bytes come out of a
        // specific LAPACK build dispatched to a specific CPU kernel. NumPy's linalg is "lite": it
        // factorises every operand in double/cdouble and rounds the result back once (_commonType),
        // so a float32 operand is byte-identical too and int/bool widen to float64.
        //
        // HOST-PINNED exactly like MatmulParity, but at threads=1 (the deterministic config the
        // interop live-parity suite proves — see test/NumSharp.Tests.Interop/*LiveParityTests.cs).
        // A host that cannot load the pinned library makes the tier INCONCLUSIVE with the reason,
        // never red. Only the BYTE-REPRODUCIBLE surface is recorded — complex-Hermitian eigh
        // EIGENVECTORS (heevd phase, cross-process non-reproducible), float32-eig-with-complex-
        // eigenvalues (complex64 vs complex128), and non-SVD cond/norm orders are excluded by the
        // generator and covered by the interop suite instead. See linalg_parity.host.jsonl and
        // Fuzz/README.md.
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        [DoNotParallelize]   // Enables/Disables the process-global OpenBLAS engine; must not overlap other tiers.
        public void LinalgParity()
        {
            var pin = MatmulParityPin.Load("linalg_parity.host.jsonl");
            string mismatch = pin.TryEnableParityBackend();
            if (mismatch != null)
                Assert.Inconclusive(mismatch);

            try
            {
                RunCorpus("linalg_parity.jsonl");
            }
            finally
            {
                NumSharp.Interop.OpenBLAS.OpenBlasEngine.Disable();
            }
        }

        // The np.linalg family over EMPTY operands (an empty core matrix or a zero-size batch), the open-bugs rundown's
        // bug 5: NumPy answers them without arithmetic (shapes, zeros, the identity a full SVD or a complete QR of an empty
        // matrix carries, lstsq's sum of squares for an Mx0 matrix), so NumSharp.Core gives every case WITHOUT a backend
        // (Backends/Default/LinearAlgebra/LinAlgEmpty.cs). PORTABLE: replayed managed, strict on every host, zero excuses
        // and strict error types (valueclass "linalg_empty"). The composites (pinv / matrix_rank / cond / norm / svdvals /
        // matrix_power) and the managed LU family (det / slogdet / inv / solve) ride along.
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void LinalgEmpty() => RunCorpus("linalg_empty.jsonl");

        // The axis arguments of every axis-taking function (the open-bugs rundown's bug 7 and its neighbours): each axis
        // value of the operand's rank, in range and out of it, on 0-d to 3-D operands, the repeated / out-of-range / empty
        // tuples, for the np.* functions, the ndarray methods, numpy.ma, np.linalg and np.fft (one op key, params.fn the
        // NumPy spelling; OpRegistry.AxisArgs.cs). PORTABLE, zero excuses, strict error types (valueclass "axis_args"):
        // normalize_axis_index's AxisError with its msg_prefix, normalize_axis_tuple's ValueError, the IndexError NumPy
        // leaks where it reads a.shape[axis] first, np.rollaxis' start text.
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void AxisArgs() => RunCorpus("axis_args.jsonl");

        // nditer_construct.jsonl: np.nditer's DESCRIPTOR construction (the open-bugs rundown's bug 6 and its numeric
        // neighbours) - npyiter_check_casting's read / write-back checks, npyiter_allocate_arrays' copy routes (a read-only
        // 0-d operand, copy, updateifcopy written back at close), the "required copying or buffering" TypeError, the common
        // dtype, NumPy's per-operand check order, and the advance-on-entry protocol (a buffered readwrite loop's last write
        // of every buffer reaches the array; journey4's SU42). Portable, zero excuses, STRICT error types (valueclass
        // "nditer_construct"). The string half lives in the string oracle's "striter" section.
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void NditerConstruct() => RunCorpus("nditer_construct.jsonl");

        /// <summary>
        ///     np.nditer's state contract between construction and close: scripted traces of pulls, seeks, range resets,
        ///     remove_axis / external loop, element reads and writes through <c>it[i]</c>, copies and close, against
        ///     NumPy 2.4.2's (nditer_pywrap.c's started / finished flags, "Iterator is past the end", the delayed-allocation
        ///     and closed-iterator texts, the views' write flags). Its "coalesce" section walks c_index / f_index /
        ///     multi_index iterators over coalescable and non-coalescable layouts in every order, recording each element's
        ///     flat index and iteration index, the reported shape (innermost first without a multi-index), GotoIndex and
        ///     remove_multi_index (which only coalesces). Zero excuses.
        /// </summary>
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void NditerProtocol() => RunCorpus("nditer_protocol.jsonl");

        // T9 bitwise & shift: bitwise_and/or/xor (& | ^), invert (~), left/right_shift across
        // integer + bool dtypes, pairwise layouts, and shift-count edges that straddle the bit width.
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void Bitwise() => RunCorpus("bitwise.jsonl");

        // np.gcd / np.lcm — number-theoretic binary ufuncs, integer-only. Every valid integer dtype
        // pair × pairwise layout (bit-exact incl. signed-MIN wrap and lcm overflow wrap); Char woven
        // via char_tier. Invalid-dtype no-loop errors are gated in errors_full.jsonl.
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void GcdLcm() => RunCorpus("gcd.jsonl");

        // Char dtype (NumSharp-only, bit-identical to uint16) is WOVEN into the applicable tiers:
        // each Char op is generated through the uint16 NumPy proxy and relabelled uint16->char
        // (gen_oracle.char_tier), appended into its native tier file (binary_arith/divmod_power/
        // comparison/unary/unary_extra/bitwise/reduce/scan/stat/manip/sort/tail/astype_full/
        // where/logic/matmul/rounding/copyto/creation/conversion — 20 tier files). So the existing per-tier gates
        // assert NumSharp's Char ≡ uint16. The verified Char bugs (promote(Char,Byte)->Byte,
        // reciprocal/power/invert, dot 1-D) are carved out of the green corpus and reproduced in
        // OpenBugs.Char.cs (OpenBugsCharTests) / OpenBugs.FuzzGaps.cs. The OpenBugs.Char.cs ones are
        // fixed (22589ad6) and plain regression tests since the 2026-10-05 OpenBugs run, their combos
        // still carved until a regeneration; dot 1-D is still open under [OpenBugs].

        // W3 unary stragglers: exp2/expm1/log2/log10/log1p/sinh/cosh/tanh/arcsin/arccos/arctan/
        // deg2rad/rad2deg/positive across all 13 dtypes and all 26 single-array layouts.
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void UnaryExtra() => RunCorpus("unary_extra.jsonl");

        // np.sinc — sin(pi*x)/(pi*x) over every REAL dtype (bool/all-ints/Char -> float64,
        // float16/float32/float64 preserved) × all single-array layouts. HOST-PINNED to win-amd64
        // (RunHostLibmCorpus, like the sibling Unary tier): sinc's near-zero-crossing results
        // (sin(pi*integer) ≈ 0) are catastrophically sensitive to the exact libm/CRT sin bits, so
        // they reproduce bit-for-bit only on the host that generated the corpus (Inconclusive
        // off-Windows). complex128 is deliberately absent — it amplifies the complex-sin ULP
        // envelope past the byte-reproducible threshold (pinned by an allclose unit test instead).
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void Sinc() => RunHostLibmCorpus("sinc.jsonl");

        // np.i0 — modified Bessel I_0 over every REAL dtype (bool/all-ints/Char -> float64,
        // float16/float32/float64 preserved) × all single-array layouts. HOST-PINNED to win-amd64
        // (RunHostLibmCorpus, like the sibling Unary/Sinc tiers): the cephes routine composes exp/sqrt,
        // so float64 (Math.Exp == win-amd64 ucrtbase) and float16 (BCL Half.Exp) reproduce bit-for-bit
        // only on the host that generated the corpus (Inconclusive off-Windows) — float32 rides NumPy's
        // OWN portable exp kernel but shares the tier. complex128 is absent (NumPy rejects it; the
        // rejection is pinned by a unit test). Bit-exact vs NumPy 2.4.2 across every included dtype.
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void I0() => RunHostLibmCorpus("i0.jsonl");

        // W4 NaN-aware reductions (T10): nansum/nanprod/nanmax/nanmin/nanmean/nanstd/nanvar/
        // nanmedian over NaN-laced float operands — must IGNORE NaN per NumPy contract.
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void NanReduce() => RunCorpus("nanreduce.jsonl");

        // float16 max / min / nanmax / nanmin / ptp (gen_oracle.py gen_half_minmax): NumPy's HALF loops are sequential
        // SELECTIONS, so WHICH NaN (payload, sign, a signalling NaN unquieted) and which ±0 come back is decided by the
        // reduction's visiting order — the first NaN / first extreme element of every output, each axis in increasing
        // logical index, a flat reduction in K order. Every operand holds distinct NaNs of both signs and ±0 ties, over
        // every catalog layout plus runs / rows / slabs long enough for the SIMD walks (reversed runs, 4096-lane slab
        // blocks, gathered slab rows, broadcast). Compared by RAW BYTES with no registry excuse (CompareArray's float16
        // selection contract): a selection copies an input element, so the bits are host-independent and portable.
        // ptp (= max - min through HALF_subtract) rides along, raw on x86 hosts only: inf - inf is the CPU's default NaN.
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void HalfMinMax() => RunCorpus("half_minmax.jsonl");

        // IEEE special-value parity: nan / ±inf / ±0 / smallest-subnormal / ±max FORCED through
        // the elementwise-math, reduction, scan and matmul/dot/outer ops across float16/float32/
        // float64/complex128 and every memory layout (contiguous/2-D/F/strided/negative-stride).
        // Closes three gaps the incidental front-loading in the ordinary pools leaves: the
        // cross-operand INTERACTIONS the pair layouts never pair (inf+(-inf), 0*inf, 0/0, 1**inf,
        // max*max->inf), NaN/inf PROPAGATION through the managed GEMM (the _mm_fill ramps carry no
        // specials), and the per-dtype extremes/subnormals. BitDiff tokenizes NaN (any payload ->
        // "NaN") and bit-compares ±0.0 / ±inf, so this asserts the CONTRACTUAL part of IEEE parity.
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void Specials() => RunCorpus("specials.jsonl");

        // NaN parity: "do NumSharp's functions produce NumPy's NaN?" Every UNARY op for which a NaN
        // output is reachable, over the FULL special-value grid (finite / ±0 / ±inf / BOTH NaN signs)
        // — complex128 as the 64-element re×im cross-product, plus float16/32/64 lines. NumPy 2.4.2's
        // exact output bytes are recorded (gen_nan_oracle.py). CompareArray applies the NaN-contract
        // policy: the complex-unary ops (ComplexNanContractOps) are compared BIT-EXACT on the NaN sign
        // (NumSharp reproduces NumPy's MSVC-UCRT per-path sign — sqrt/log/exp/.../sign/abs), while the
        // float widths stay tokenized so the tier still gates that a NaN is produced (right value) and
        // the non-NaN outputs are byte-exact, without false-failing the non-contractual float NaN sign.
        //
        // HOST-PINNED to win-amd64, exactly like the sibling Unary/Precision/Fft tiers (RunHostLibmCorpus):
        // the corpus records numpy 2.4.2 win-amd64/MSVC-UCRT bytes, and this tier bit-compares BOTH the
        // complex NaN SIGN and the finite-input transcendental VALUES (the grid crosses `finite` with the
        // specials, so sqrt/exp/log/... over finite operands appear). Off-Windows those bytes shift with
        // the local libm — and, on a non-x86 CPU, the FRESH default-NaN sign of a genuine 0/0·inf-inf
        // slot flips (x86 negative, AArch64 positive), which DiffHasSignFlip would hard-fail — so an
        // off-Windows divergence is a platform artifact, not a NumSharp-vs-NumPy defect. Windows (x64)
        // stays the strict reference gate; elsewhere the tier is Inconclusive (matmul_parity pattern).
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void Nan() => RunHostLibmCorpus("nan.jsonl");

        // Truthful-vs-precise: precision-adversarial inputs (wide-magnitude/cancellation/mixed
        // sums at N up to 2049, large-mean variance, near-1 products, the expm1/log1p small-|x|
        // band) where each case ALSO carries expected.truth — the correctly-rounded mathematical
        // reference (exact Fraction / 200-bit mpmath, generator-side). Policy per the project
        // vision (byte-identical NumPy parity): bit-exact to NumPy passes WITHOUT consulting
        // truth — precise never fails. Truth only adjudicates divergences: not-less-truthful
        // than NumPy => excused as "prefer-precise" parity debt (port NumPy's algorithm; being
        // MORE accurate is still a divergence, never a win); less truthful (beyond 4x/+8 ULP
        // slack) => genuine precision LOSS — falls to scoped known-bug branches (S1) or fails
        // with the loss quantified in the failure line (truth-ulp NS=... NPY=...).
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void Precision() => RunHostLibmCorpus("precision.jsonl");

        // np.random byte-parity, PORTABLE half: distributions whose math is pure MT19937 bit
        // manipulation + exactly-rounded IEEE arithmetic (uniform/rand/random_sample/randint/
        // permutation/shuffle/choice) — bit-exact on every host. The documented 1-to-1 seed
        // claim was previously guarded only by STATISTICAL tests (mean within 0.01), which
        // would pass with a completely different generator. Each case uses its own RandomState,
        // keeping the oracle independent from the process-global np.random stream.
        // CBLAS product family: inner/vdot/vecdot/matvec/vecmat/tensordot/multi_dot/
        // matrix_power — the FIRST value gate for these ops (previously only their error
        // contracts were tested). Small-exact operands across all 13 dtypes (contraction
        // depth <=4: float sums exact, so bit-parity holds even against NumPy's BLAS) incl.
        // the vdot/vecdot complex conjugation and vecdot's loop-dtype (int32 stays int32)
        // rules; plus deep-K (2049) f32/f64 cases carrying expected.truth, adjudicated by
        // the prefer-precise branches exactly like the precision tier (NumPy routes
        // inner/vdot through BLAS there, so bit-parity is not the portable contract).
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void Products() => RunCorpus("products.jsonl");

        // The PORTABLE polynomial family: poly (1-D roots), polyval (Horner), vander, polyder,
        // polyint, polyadd/polysub/polymul, polydiv (quotient+remainder tuple), and poly1d
        // (leading-zero normalisation + construction from roots). Pure array arithmetic /
        // convolution / Horner with NO backend and NO long reduction, so bit-exact vs NumPy
        // everywhere (probed). The three BACKEND polynomial ops — roots, polyfit, poly of a 2-D
        // matrix — ride the host-pinned LinalgParity tier (they reach eigvals/lstsq).
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void Poly() => RunCorpus("poly.jsonl");

        // np.einsum + np.einsum_path. einsum is byte-exact for integer/complex-integer
        // contractions (order-independent) and SMALL-EXACT float contractions, plus the whole
        // view path (transpose/diagonal/no-sum) — operands are kept small-exact because larger
        // float contractions route through matmul (NumPy's default einsum uses its own C
        // iterator). einsum_path returns the info STRING (text kind), shape-derived and
        // byte-identical for non-ellipsis subscripts.
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void Einsum() => RunCorpus("einsum.jsonl");

        // np.random byte-parity, PORTABLE half: pure MT19937 bits + exactly-rounded IEEE (uniform, rand,
        // random_sample, randint, permutation, shuffle, choice, the state surface) — plus, for every legacy
        // sampler's ARRAY-valued parameters (params["bargs"], operands = the parameters), the validation
        // contract (safe-cast gate, check_array_constraint texts and order, broadcast/size errors) and the
        // broadcast uniform draws. Hard-gated on every host.
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void RandomParity() => RunCorpus("random_parity.jsonl");

        // np.random byte-parity, HOST-LIBM half: every distribution whose transform consumes
        // libm (gauss polar log/sqrt, exponential inversion, gamma/poisson/binomial rejection
        // loops — where a 1-ulp libm difference flips an accept/reject decision and shifts
        // the whole stream). NumPy calls the CRT and NumSharp calls Math.* — the SAME CRT on
        // Windows, glibc elsewhere — so the corpus is win-amd64-authored: hard-gated on
        // Windows, Inconclusive elsewhere (the matmul_parity pattern; on Linux/macOS both
        // sides shift together against their local NumPy, so a red here would be meaningless).
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void RandomParityHostLibm()
        {
            if (!System.Runtime.InteropServices.RuntimeInformation.IsOSPlatform(
                    System.Runtime.InteropServices.OSPlatform.Windows))
                Assert.Inconclusive(
                    "random_parity_host.jsonl is authored against the win-amd64 CRT libm; " +
                    "transform/rejection sampler streams are libm-dependent by construction.");
            RunCorpus("random_parity_host.jsonl");
        }

        // PCG64 Generator (np.random.default_rng) byte-parity, PORTABLE half: pure PCG64 bits +
        // exactly-rounded IEEE (random, integers, uniform, permutation, shuffle, choice, bytes, and the
        // distributions built from next_double/sqrt/random_interval alone: triangular, the urn-walk
        // hypergeometric, the geometric search, multivariate_hypergeometric(method='count')) plus the
        // new RandomState helpers random_integers/bytes (pure MT19937 bits). Hard-gated on every
        // host — NumSharp's Generator stream is bit-identical to default_rng(seed) by construction.
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void GeneratorParity() => RunCorpus("generator_parity.jsonl");

        // PCG64 Generator byte-parity, HOST-LIBM half: the ziggurat / rejection samplers whose
        // transform consumes log1p/exp/pow (standard_normal, standard_exponential, normal,
        // exponential, standard_gamma, gamma) and the distribution surface over them (beta ...
        // logseries, multinomial, dirichlet, multivariate_hypergeometric marginals — every internal
        // branch). Byte-exact on win-amd64 (Kahan log1p + Math.* == ucrtbase) except pareto/power,
        // whose closed in-band ucrtbase expm1 MisalignedRegistry bounds per element; off-Windows both
        // sides shift with their local libm, so it is Inconclusive there (the random_parity_host /
        // matmul_parity pattern). multivariate_normal is not here: it is byte-exact only with a
        // LAPACK backend (Generator.Distributions.Test.cs pins it with OpenBLAS).
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void GeneratorParityHostLibm()
        {
            if (!System.Runtime.InteropServices.RuntimeInformation.IsOSPlatform(
                    System.Runtime.InteropServices.OSPlatform.Windows))
                Assert.Inconclusive(
                    "generator_parity_host.jsonl is authored against the win-amd64 CRT libm; " +
                    "ziggurat/rejection sampler streams are libm-dependent by construction.");
            RunCorpus("generator_parity_host.jsonl");
        }

        // W5 cumulative (T11): cumsum/cumprod (axis None + per-axis, NEP50 accumulator) and diff
        // (n=1,2; axis 0/last; output shrinks by n) across int/uint/float/complex dtypes.
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void Scan() => RunCorpus("scan.jsonl");

        // T11b NaN-aware cumulative scans: nancumsum (NaN as 0) / nancumprod (NaN as 1) across the scan
        // layouts, whose float pool front-loads nan/+-inf and whose complex pool carries a NaN in both
        // lanes — so every float/complex slice exercises the NaN -> identity replacement. NEP50
        // accumulator widening + leading-NaN/all-NaN -> identity are bit-compared against NumPy 2.4.2.
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void NanScan() => RunCorpus("nanscan.jsonl");

        /// <summary>
        ///     The long-run tier (<c>gen_oracle.py long_runs</c>): binary arithmetic and comparisons over 37 dtype pairs, the
        ///     bitwise ops, every reduction with its NaN form (axes included), the scans, clip and all 169 casts, over
        ///     operands long enough to run every vector body, remainder and scalar tail at 512, 256 and 128 bits — and
        ///     matmul across each of SimdMatMul's blocking edges, the gemv route and long 1-D inner products.
        /// </summary>
        /// <remarks>
        ///     The rest of the corpus is 97 % under 32 elements, so without this tier the CPU-profile replays
        ///     (<c>Fuzz/Cpu/</c>) would mostly prove each width's scalar tail. Rows hold 5 * 64 bytes + 7 elements (int8 327,
        ///     float32 87, float64 47, complex128 27), with the extremes planted late and tied, and late NaNs. The matmul
        ///     operands are small integers, so every summation order (blocked or not, FMA or not, NumPy's BLAS) gives the
        ///     same exact bits.
        /// </remarks>
        /// <exception cref="AssertFailedException">A case diverged from NumPy without a registered excuse.</exception>
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void LongRuns() => RunCorpus("long_runs.jsonl");

        /// <summary>
        ///     The long-run tier's libm-backed half: every unary ufunc over the long rows and divmod / power over the long
        ///     pairs, pinned to the reference host's libm like the <c>unary</c> and <c>divmod_power</c> tiers.
        /// </summary>
        /// <exception cref="AssertFailedException">A case diverged from NumPy without a registered excuse.</exception>
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void LongRunsHost() => RunHostLibmCorpus("long_runs_host.jsonl");

        // np.unwrap: the phase-unwrapping composition (diff -> fused mod/where -> cumsum), swept over
        // the scan layouts x every dtype x {default period, float period, discont, integer period
        // even/odd} x axes. Values are pure arithmetic (subtract/mod/add/cumsum, no libm), so it is a
        // PORTABLE tier — bit-exact vs NumPy 2.4.2 including the integer-preserving path, with NaN
        // results (from the catalog's nan/inf pool) tokenized by the comparator. Complex (TypeError)
        // and unsigned integer-period (OverflowError) are gated by np.unwrap.Test.cs, not here.
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void Unwrap() => RunCorpus("unwrap.jsonl");

        // W6 statistics (T12): median/average/ptp (axis+keepdims), count_nonzero, percentile/
        // quantile (q in {0,25,50,75,100}/{0,.25,.5,.75,1}, axis None/0/last), clip (a,min,max).
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void Stat() => RunCorpus("stat.jsonl");

        /// <summary>
        /// np.clip with Python-int bounds (gen_clip_pyint): numpy/_core/_methods.py::_clip's drop rule (a bound at
        /// or past an integer dtype's limit is ignored), NEP 50 packing (a kept bound that does not fit raises
        /// OverflowError, empties included), dtype= / out= casts named after the routed ufunc
        /// (positive / minimum / maximum / clip), across the 8 integer dtypes + Char (uint16 proxy), bool and the
        /// inexact dtypes.
        /// </summary>
        /// <remarks>
        /// stat.jsonl's clip cases only use in-range bounds of the array's own dtype, which is why
        /// np.clip(uint8, 0, 256) returning [0 0 0 0] went unnoticed. Portable: generated identically on Linux.
        /// </remarks>
        /// <exception cref="AssertFailedException">The tier holds fewer cases than its floor, or a case's result, dtype,
        /// shape or error differs from NumPy's and no MisalignedRegistry entry excuses it.</exception>
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void ClipPyInt() => RunCorpus("clip_pyint.jsonl");

        /// <summary>
        /// np.clip as the ufunc call it routes to (gen_clip_ufunc): array bounds that broadcast (own and wider dtype,
        /// row / column / unit / full-F shapes) over 9 layouts x 13 dtypes + Char; out= broadcast up into, in C/F/
        /// strided/reversed layouts, of another dtype, read-only, of a wrong shape; where= with out (the masked-off
        /// slots' prior contents are checked through the whole base buffer); out overlapping an input (shifted,
        /// reversed, aliased, a bound overlapping out, interleaved, transposed), with and without a mask; NumPy's
        /// const-vs-general float loop choice (signed-zero ties against broadcast, one-element, in-place, cast and
        /// buffered bounds); and the iterator's broadcast + fromnumeric's keyword-rule error texts.
        /// </summary>
        /// <exception cref="AssertFailedException">The tier holds fewer cases than its floor, or a case's result, dtype,
        /// shape, out base buffer or error differs from NumPy's and no MisalignedRegistry entry excuses it.</exception>
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void ClipUfunc() => RunCorpus("clip_ufunc.jsonl");

        /// <summary>
        /// The reductions' keyword surface (gen_reduce_kwargs, plan docs/plans/api-parameter-parity.md): each reduction
        /// through its NumPy-shaped overload with out= (dtypes, strided / F views, keepdims), where= (every broadcast
        /// form, Python bools, 0-d), every axis form, 0-d and empty inputs, and NumPy's reduce-prologue errors in
        /// NumPy's order (read-only out, the mask dtype, the axis, out's rank, the reduction iterator's shape checks).
        /// Each value case also asserts the whole buffer behind out and that out itself is returned. Zero excuses.
        /// </summary>
        [TestMethod]
        public void ReduceKwargs() => RunCorpus("reduce_kwargs.jsonl");

        /// <summary>
        /// The max / min family with NumPy's keywords (gen_minmax_kwargs, plan docs/plans/api-parameter-parity.md A4):
        /// np.max / np.min / np.amax / np.amin / np.nanmax / np.nanmin / ndarray.max / ndarray.min through their NumPy-shaped
        /// overloads with out= (every dtype pairing: the loop is promote_types(out, a); C / strided / F / reversed views;
        /// an out overlapping the input), initial= (every kind a C# caller can pass, into every loop dtype), where= (every
        /// broadcast form, Python bools), the float bits of NumPy's iterator calls (±0 ties, NaN payloads compared raw on
        /// x86-64-v3 hosts), np.setbufsize fills, and NumPy's errors in NumPy's order. Each value case also asserts the
        /// whole buffer behind out and that out itself is returned. Section W sizes its arrays for NumSharp's wide paths
        /// (complex128 blocks, several rows per call, masked float runs of every length, a broadcast input spread along a
        /// non-reduced axis), which smaller arrays leave to scalar tails. Zero excuses.
        /// </summary>
        /// <exception cref="AssertFailedException">The tier holds fewer cases than its floor, or a case's result, dtype,
        /// shape, out base buffer or error differs from NumPy's and no MisalignedRegistry entry excuses it.</exception>
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void MinMaxKwargs() => RunCorpus("minmax_kwargs.jsonl");

        // W7 logic (T13): isnan/isinf/isfinite (unary->bool), maximum/minimum (NaN-propagating),
        // fmax/fmin (NaN-ignoring), isclose (binary->bool) — NaN/inf-laced operands.
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void Logic() => RunCorpus("logic.jsonl");

        // np.real_if_close — collapse a near-real complex array to its float64 real lane (or leave it
        // complex). Exercises BOTH outcomes across the tol modes (tol>1 => eps multiples, tol<=1 =>
        // absolute, tol<=0 => nothing collapses) and every scan path (dense contiguous/F-contiguous,
        // negative-stride, strided-inner gather, broadcast, 0-d, empty vacuous-all) + NaN/inf/boundary
        // imaginary parts + non-complex passthrough. Result is pure copies of stored bits (real lane or
        // the array unchanged), so it is host-INDEPENDENT and byte-exact everywhere (RunCorpus).
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void RealIfClose() => RunCorpus("real_if_close.jsonl");

        // W8 multi-output (T15): np.modf -> (fractional, integral), each output bit-compared,
        // with C-standard signed-zero/inf edges from the float pools.
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void Modf() => RunCorpus("modf.jsonl");

        // W9 manipulation (T7): ravel/transpose/expand_dims/squeeze/roll/repeat/tile/reshape/
        // swapaxes/moveaxis/delete/atleast_* (single-array, all layouts) + concatenate/stack/
        // hstack/vstack/dstack (two-array) + pad (constant/edge/reflect/wrap) + the
        // index-expression DSL r_/c_/ix_ (directives, slice expressions incl. the imaginary-step
        // linspace branch, NEP50 weak-scalar promotion, and ix_'s bool -> nonzero branch).
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void Manip() => RunCorpus("manip.jsonl");

        // W10 sorting/searching (T14): argsort (1-D/2-D, axis 0/1/-1, distinct values),
        // searchsorted (side left/right), nonzero (1-D int64 indices).
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void Sort() => RunCorpus("sort.jsonl");

        // Group A: np.round_/around with decimals in {-2,-1,0,1,2} over every layout and dtype (banker's
        // rounding via the PyArray_Round port). Negative decimals genuinely round to tens/hundreds (int
        // computes in float64 then wraps back), float16 fractional and complex dec!=0 are bit-exact, bool
        // is float16 at dec=0 and RAISES at dec!=0 (those cells skipped by the generator, as NumPy raises).
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void Rounding() => RunCorpus("rounding.jsonl");

        // Group A Batches 4-6: shape (flatten/rollaxis/append/insert), selection (take/compress/
        // extract), math (convolve), multi-output split (one case per output piece).
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void GroupA() => RunCorpus("groupa.jsonl");

        // W13 SIMD-tail boundaries: add/sub/mul/negative/abs/sqrt/sum/prod/max/min over 1-D arrays
        // sized 1..129 straddling the V128/V256/V512 lane counts (7/8/9, 15/16/17, 31/32/33, ...).
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void Tail() => RunCorpus("tail.jsonl");

        // FFT (np.fft.*): the 1-D core (fft/ifft/rfft/irfft) + hermitian (hfft/ihfft) + the N-D forms
        // (fft2/ifft2/fftn/ifftn/rfft2/irfft2/rfftn/irfftn) + helpers (fftfreq/rfftfreq/fftshift/
        // ifftshift), swept over dtypes, transform lengths, normalization modes, axes and layouts.
        // The corpus checks NumPy 2.5.4's native output dtypes and the bits of the result.
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void Fft() => RunHostLibmCorpus("fft.jsonl");

        // Window functions (np.bartlett/blackman/hamming/hanning/kaiser): pure float64 GENERATORS
        // from a scalar M (kaiser also takes beta), swept over the empty/single/even/odd/multi-
        // SIMD-chunk corners; kaiser's beta sweep crosses the Bessel i0 Chebyshev split at x == 8.
        // The elementwise transform is fused into ONE np.evaluate pass in NumPy's exact operation
        // order, so the result is bit-identical to NumPy's unfused ufunc chain. Host-libm gated
        // like Fft: the trig windows call Math.Cos and kaiser's i0 calls Math.Exp (float64 == the
        // win-amd64 ucrtbase NumPy uses; other platforms round the last bit differently), so this
        // is HARD-GATED on Windows and INCONCLUSIVE elsewhere.
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void Windows() => RunHostLibmCorpus("windows.jsonl");

        // W12 parameter sweep: middle + negative axes (-1/-2/-3) for all reductions, ddof=1
        // sample std/var, order='F' ravel across C/transposed/F-contiguous sources, and the §C1
        // multi-axis (tuple-axis) cells for the reductions with an int[] overload
        // (median/average/nanmedian).
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void Params() => RunCorpus("params.jsonl");

        // ndarray.* INSTANCE surface (coverage plan §D / row G0): the dual-form methods through
        // their instance defaults (a.max(axis), a.reshape(-1), a.round(n), a.astype/view/byteswap/
        // getfield), the instance-only members (item/tobytes/__len__/property reads), nonzero's
        // tuple, and the IN-PLACE mutators (sort/partition/fill/put/resize) compared as
        // [post-call view, post-call whole base buffer] — NumPy's post-call operand is the oracle.
        // Portable: the covered methods are arithmetic/manipulation (no libm), so the tier is
        // strict on every host exactly like Reduce/Manip.
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void Instance() => RunCorpus("instance.jsonl");

        // np.emath scimath module (plan §A2/E5): the real->complex promotion DECISION (any(x<0),
        // |x|>1) and the promoted complex values, over the dtype lanes whose NumPy promotion lands
        // on complex128/float64 (int8/16/uint16/float32/float16 promote to complex64 — NumSharp
        // has no complex64 (#569), so those lanes stay on the np.emath.Test.cs sibling suite).
        // HOST-PINNED like Unary: the complex sqrt/log/arc family and float64 log/arccos are
        // win-amd64 CRT-libm cells.
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void Emath() => RunHostLibmCorpus("emath.jsonl");

        // numpy.polynomial evaluation family (plan docs/plans/numpy-polynomial.md U3): {p}val /
        // val2d / val3d / grid2d / grid3d / valnd for the six bases — every x dtype x coefficient dtype
        // x count class, x layouts, N-D coefficients (tensor / broadcast / coefficient layouts), Python-
        // scalar (weak) and 0-d (strong) x, special coefficients, the vector-lane matrix at 45 points
        // (every x dtype x series dtype, 1-D and per point, integer bounds and float specials, column-
        // strided per-point series for the scalar part), Python-sequence x (tuples / nested lists, NumPy's
        // np.asarray(x), replayed as ValueTuple / object[]) and Python ints past int64 (BigInteger x: inf, nan or
        // OverflowError), and the IndexError / ValueError / OverflowError cells. Portable: + - * / only, so strict on
        // every host.
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void Polyeval() => RunCorpus("polyeval.jsonl");

        // numpy.polynomial additive family + polyutils (plan docs/plans/numpy-polynomial.md U1): {p}add / {p}sub
        // (every dtype pair on the power basis, trim patterns, layouts, Python scalars and lists, the error order),
        // {p}trim / trimcoef (Python and NumPy-scalar tolerances), trimseq, as_series (tuples, arity asserted),
        // getdomain (the ±0 / NaN reduction answers), mapparms / mapdomain (CPython arithmetic for Python domains,
        // NumPy scalar math for array domains, the fused complex product for 0-d arrays, NumPy's win-amd64
        // OverflowError texts), {p}line (np.array's dtype discovery), the {p}domain/zero/one/x constants, and Python
        // tuples / nested sequences as coefficients, as_series lists, getdomain / mapdomain points (np.array's nested
        // coercion and its ragged texts). Portable: + - * / comparisons and copies only.
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void Polyseries() => RunCorpus("polyseries.jsonl");

        // numpy.polynomial calculus family (plan docs/plans/numpy-polynomial.md U4): {p}der / {p}int for the six
        // bases — every dtype x length x order at the defaults, scl kinds (Python scalars adopt the series dtype,
        // 0-d arrays may widen; array scl broadcasting in place on derivatives), integration constants (scalars,
        // Python lists, typed arrays, N-D rows) and lbnd kinds (1-D keeps a complex value's real part, N-D raises),
        // N-D series at every axis x memory layout (values AND the result's C/F/OWNDATA flags), specials and
        // full-mantissa complex values on 1-D (scalarmath: the naive product) vs N-D (ufuncs: simd_cmul) series,
        // long and wide series (the kernel's vector loops, tails and column blocks), float16's constant rounding
        // and overflow, the argument errors in NumPy's order, Python-list series, the n == 1 zero branch, the C#
        // boundary argument kinds (tuples, nested / ragged / empty lists, Python ints past int64, str k / lbnd timing)
        // and zero-size / 5-D series and extreme integers. Portable: + - * / and negation only, so strict on every host.
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void Polycalc() => RunCorpus("polycalc.jsonl");

        // numpy.polynomial Vandermonde family (plan docs/plans/numpy-polynomial.md U5): {p}vander / {p}vander2d / {p}vander3d for
        // the six bases — every dtype x length x degree (bool / int / char points computed in float64), full-mantissa and
        // special values (quiet / signalling NaNs, infinities, signed zeros, subnormals), every memory layout of x (values AND
        // the result's C/F/OWNDATA flags — NumPy's moveaxis / reshape views), float16's Python-int constants rounding past
        // 2048 and overflowing past 65504, the 2-D / 3-D outer products over every dtype and mixed pairs (np.asarray's
        // promotion), point layouts, Python-typed points, the argument kinds and errors in NumPy's order (operator.index and
        // the f-string text of a refused degree, len() / count errors of the degree containers, ragged points, the empty
        // reshape error, npy_intp / array-too-big degrees) and inputs longer than one kernel block. Portable: + - * / only.
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void Polyvander() => RunCorpus("polyvander.jsonl");

        // numpy.polynomial series algebra (plan docs/plans/numpy-polynomial.md U2): {p}mulx / {p}mul / {p}div (quo, rem) /
        // {p}pow / {p}fromroots for the six bases and X2poly / poly2X for the five non-power ones — every dtype x length at
        // the defaults (ints -> float64; the recurrence bases' float16 / float32 products turning float64 through NumPy's
        // `c1 = 0` Python int; _div's remainder in common_type(int64, dtype)), full-mantissa values (the naive complex
        // products of scalarmath vs simd_cmul of array ops), the trim / special patterns, every layout, Python-typed
        // series / roots / powers, the argument errors in NumPy's order (as_series' texts, the empty ZeroDivisionError,
        // pow's ValueError / OverflowError, fromroots' len() TypeErrors), result flags (trimseq views vs fresh arrays),
        // root kinds (NaN / inf / repeated / unsorted / subnormal) and underflow / overflow (polypow / chebpow do NOT
        // trim). PORTABLE: every np.convolve here stays in NumPy's sequential-dot regime (float64 dots under 16 terms,
        // float32 under 32 with a double accumulator, complex128 under 8 and finite), which NumSharp's managed sliding
        // engine reproduces byte for byte; the longer products are the host-pinned PolyalgebraParity tier.
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void Polyalgebra() => RunCorpus("polyalgebra.jsonl");

        // The series algebra's BLAS-bound products — polymul / chebmul / polypow / chebpow / polyfromroots /
        // chebfromroots whose np.convolve reaches OpenBLAS's vector dot kernels (float64 factors of 16+ coefficients,
        // float32 32+, complex128 8+, or a complex product of non-finite values, where the contiguous zdotu mixes lanes).
        // NumSharp reproduces those positions only through NumSharp.Interop.OpenBLAS's ISlidingDotBackend — the same
        // scipy-openblas ?dot NumPy calls — so the tier is HOST-PINNED exactly like LinalgParity (threads = 1):
        // Inconclusive, never red, on a host that cannot load the pinned library.
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        [DoNotParallelize]   // Enables/Disables the process-global OpenBLAS engine; must not overlap other tiers.
        public void PolyalgebraParity()
        {
            var pin = MatmulParityPin.Load("polyalgebra_parity.host.jsonl");
            string mismatch = pin.TryEnableParityBackend();
            if (mismatch != null)
                Assert.Inconclusive(mismatch);

            try
            {
                RunCorpus("polyalgebra_parity.jsonl");
            }
            finally
            {
                NumSharp.Interop.OpenBLAS.OpenBlasEngine.Disable();
            }
        }

        // numpy.polynomial companion matrices and roots (plan docs/plans/numpy-polynomial.md U7): {p}companion for the six
        // bases — every dtype x length (ints / bools / char through float64; the float64 helper vectors of cheb / leg /
        // herm / herme taking a float16 / float32 series' last column through float64 and ONE rounding, the power / Laguerre
        // forms staying in the series' dtype), full-mantissa values with a small leading coefficient (float16's quotient
        // overflowing), the trim / special patterns, every layout of c (0-d, stride-0 broadcast, strided, reversed,
        // offset), Python-typed series, the object / str series NumPy refuses before computing with Python objects (the
        // length check on the TRIMMED object array), errors in NumPy's order, result flags and long series — plus the
        // {p}roots calls that never reach LAPACK: a constant series' empty array in its dtype, a linear series' scalarmath
        // root (every special-value pair), float16's linalg TypeError and a non-finite companion's LinAlgError. PORTABLE:
        // + - * / sqrt and cumprod only; the roots that run geev are the host-pinned PolyrootsParity tier.
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void Polyroots() => RunCorpus("polyroots.jsonl");

        // numpy.polynomial weight functions (plan docs/plans/numpy-polynomial-remaining-compute.md §3.2, unit U8):
        // chebweight / legweight / lagweight / hermweight / hermeweight — NumPy's one statement each over every dtype x
        // length, full-mantissa / special / extreme values, every memory layout of x (values and the result's C / F /
        // OWNDATA flags), Python-typed x (CPython's float_pow and c_powu with their OverflowErrors, the int64 / uint64 /
        // object boundaries of np.exp's conversion, CPython's int-to-float OverflowError), np.float16 / np.uint16 scalars,
        // the Python objects NumPy never converts (a list / tuple / None / str: Python's operator TypeErrors) and Char.
        // PORTABLE: chebweight / legweight (IEEE arithmetic and sqrt) and the exp-based weights whose np.exp loop is
        // float32 (NumPy's own SIMD kernel, ported bit-exactly); the C-runtime exp loops are the PolyweightHost tier.
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void Polyweight() => RunCorpus("polyweight.jsonl");

        // The exp-based weights whose np.exp loop calls the C runtime on both sides — float64 exp, float16's expf and
        // complex128's — so the bytes are win-amd64's ucrtbase: HOST-PINNED (RunHostLibmCorpus), like the Unary tier.
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void PolyweightHost() => RunHostLibmCorpus("polyweight_host.jsonl");

        // numpy.polynomial's Chebyshev points and Gauss-Chebyshev quadrature (plan U8): chebpts1 / chebpts2 / chebgauss
        // over int()'s / operator.index's argument kinds (Python ints, floats, bools, strs, None, complexes, np.float16 /
        // np.uint16 scalars, 0-d arrays of every dtype, sized arrays, lists, tuples), np.arange's double length rule at the
        // int64 edge (array is too big, the 2**63 band, Maximum allowed size exceeded), the results' flags and Char.
        // PORTABLE: the errors, the empty results and the flags; the values are the PolyptsHost tier.
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void Polypts() => RunCorpus("polypts.jsonl");

        // The node values: np.sin / np.cos of float64 values, the C runtime's on both sides — HOST-PINNED.
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void PolyptsHost() => RunHostLibmCorpus("polypts_host.jsonl");

        // numpy.polynomial's printing helpers (plan docs/plans/numpy-polynomial-remaining-compute.md §3.8, unit U11):
        // polyutils.format_float over x of every kind (Python floats, np.float32 / np.float16 scalars with their own
        // digits and thresholds, Python ints / bools / complexes / strs / None / lists / tuples and ndarrays: str(x))
        // under every print option it reads, parens on and off, and NumPy's 16384-character buffer; and
        // set_default_printstyle over styles of every kind (the class flag after the call, or NumPy's ValueError).
        // PORTABLE: Dragon4 is integer arithmetic.
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void Polyprint() => RunCorpus("polyprint.jsonl");

        // numpy.polynomial's Gauss-Legendre / -Laguerre / -Hermite quadrature (plan U8): leggauss / laggauss /
        // hermgauss / hermegauss's argument errors — operator.index's kinds, a 0-d integer array (`[0] * arr` is
        // np.multiply, so the companion refuses the one-element series), CPython's list-repeat OverflowError /
        // MemoryError — raised before eigvalsh: PORTABLE.
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void Polygauss() => RunCorpus("polygauss.jsonl");

        // Their values and flags: every one comes out of np.linalg.eigvalsh (LAPACK syevd through
        // NumSharp.Interop.OpenBLAS, the scipy-openblas NumPy itself loads), so the tier is HOST-PINNED like
        // PolyrootsParity (threads = 1): Inconclusive, never red, on a host that cannot load the pinned library.
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        [DoNotParallelize]   // Enables/Disables the process-global OpenBLAS engine; must not overlap other tiers.
        public void PolygaussParity()
        {
            var pin = MatmulParityPin.Load("polygauss_parity.host.jsonl");
            string mismatch = pin.TryEnableParityBackend();
            if (mismatch != null)
                Assert.Inconclusive(mismatch);

            try
            {
                RunCorpus("polygauss_parity.jsonl");
            }
            finally
            {
                NumSharp.Interop.OpenBLAS.OpenBlasEngine.Disable();
            }
        }

        /// <summary>
        ///     numpy.polynomial's <c>chebinterpolate</c> (plan U9), PORTABLE: deg's kinds (<c>np.asarray(deg)</c> must be a
        ///     0-d integer array; <c>deg + 1</c> wraps in deg's dtype), Python's <c>*args</c> unpacking TypeErrors, a None
        ///     func, func results np.dot refuses, and the results' flags — none of which depends on the product's bits.
        /// </summary>
        /// <exception cref="AssertFailedException">A case differs from NumPy's recorded outcome.</exception>
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void Polyinterp() => RunCorpus("polyinterp.jsonl");

        /// <summary>
        ///     <c>chebinterpolate</c>'s values, HOST-PINNED like <see cref="PolygaussParity"/> (threads = 1): every value is
        ///     <c>np.dot(chebvander(x, deg).T, func(x))</c> — gemv / gemm / ddot through NumSharp.Interop.OpenBLAS, the
        ///     scipy-openblas NumPy itself calls (the managed product is within a few ULP) — so the tier runs only on a host
        ///     that loads the pinned library, and is Inconclusive, never red, elsewhere.
        /// </summary>
        /// <exception cref="AssertFailedException">A case differs from NumPy's recorded outcome.</exception>
        /// <exception cref="AssertInconclusiveException">The pinned OpenBLAS cannot be loaded on this host.</exception>
        /// <remarks>Enables and disables the process-global OpenBLAS engine, so it must not overlap other tiers.</remarks>
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        [DoNotParallelize]
        public void PolyinterpParity()
        {
            var pin = MatmulParityPin.Load("polyinterp_parity.host.jsonl");
            string mismatch = pin.TryEnableParityBackend();
            if (mismatch != null)
                Assert.Inconclusive(mismatch);

            try
            {
                RunCorpus("polyinterp_parity.jsonl");
            }
            finally
            {
                NumSharp.Interop.OpenBLAS.OpenBlasEngine.Disable();
            }
        }

        /// <summary>
        ///     numpy.polynomial's six least-squares fits (plan U6), PORTABLE: <c>polyutils._fit</c>'s argument errors in
        ///     NumPy's order — deg's kinds, x / y / w shapes and lengths, None / str arguments, a float16 x (lstsq's
        ///     TypeError), complex and str rcond — all raised before lstsq computes.
        /// </summary>
        /// <exception cref="AssertFailedException">A case differs from NumPy's recorded outcome.</exception>
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void Polyfit() => RunCorpus("polyfit.jsonl");

        /// <summary>
        ///     The fits' values, full statistics and flags, HOST-PINNED like <see cref="PolygaussParity"/> (threads = 1): every
        ///     value comes out of <c>np.linalg.lstsq</c> (LAPACK gelsd through NumSharp.Interop.OpenBLAS, the scipy-openblas
        ///     NumPy itself calls), so the tier runs only on a host that loads the pinned library, and is Inconclusive, never
        ///     red, elsewhere.
        /// </summary>
        /// <exception cref="AssertFailedException">A case differs from NumPy's recorded outcome.</exception>
        /// <exception cref="AssertInconclusiveException">The pinned OpenBLAS cannot be loaded on this host.</exception>
        /// <remarks>Enables and disables the process-global OpenBLAS engine, so it must not overlap other tiers.</remarks>
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        [DoNotParallelize]
        public void PolyfitParity()
        {
            var pin = MatmulParityPin.Load("polyfit_parity.host.jsonl");
            string mismatch = pin.TryEnableParityBackend();
            if (mismatch != null)
                Assert.Inconclusive(mismatch);

            try
            {
                RunCorpus("polyfit_parity.jsonl");
            }
            finally
            {
                NumSharp.Interop.OpenBLAS.OpenBlasEngine.Disable();
            }
        }

        /// <summary>
        ///     numpy.polynomial's six series classes (plan U10, U11's class half), PORTABLE: the constructor, Python's operator
        ///     protocol in both directions over operands of every kind, the members, the class methods (fit's and
        ///     Chebyshev.interpolate's argument errors), convert between every pair of classes, printing under the print
        ///     options, assigned state and pickling — every case that never reaches OpenBLAS.
        /// </summary>
        /// <exception cref="AssertFailedException">A case differs from NumPy's recorded outcome.</exception>
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void Polyclass() => RunCorpus("polyclass.jsonl");

        /// <summary>
        ///     The series classes' cases that reach OpenBLAS — roots of degree two and more (LAPACK geev), fit (gelsd),
        ///     Chebyshev.interpolate (np.dot's products), long products in np.convolve's vector regime — HOST-PINNED like
        ///     <see cref="PolyfitParity"/> (threads = 1): Inconclusive, never red, on a host that cannot load the pinned library.
        /// </summary>
        /// <exception cref="AssertFailedException">A case differs from NumPy's recorded outcome.</exception>
        /// <exception cref="AssertInconclusiveException">The pinned OpenBLAS cannot be loaded on this host.</exception>
        /// <remarks>Enables and disables the process-global OpenBLAS engine, so it must not overlap other tiers.</remarks>
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        [DoNotParallelize]
        public void PolyclassParity()
        {
            var pin = MatmulParityPin.Load("polyclass_parity.host.jsonl");
            string mismatch = pin.TryEnableParityBackend();
            if (mismatch != null)
                Assert.Inconclusive(mismatch);

            try
            {
                RunCorpus("polyclass_parity.jsonl");
            }
            finally
            {
                NumSharp.Interop.OpenBLAS.OpenBlasEngine.Disable();
            }
        }

        // The {p}roots calls that reach LAPACK geev (np.linalg.eigvals of the companion — rotated [::-1, ::-1] for every
        // basis but the power series — sorted in place): NumSharp computes them only through NumSharp.Interop.OpenBLAS's
        // LAPACK seam, the scipy-openblas NumPy itself calls, so the tier is HOST-PINNED exactly like LinalgParity
        // (threads = 1): Inconclusive, never red, on a host that cannot load the pinned library. Real roots of a float64
        // series are a strided VIEW of eigvals' complex result (the flags cases record it); a float32 series' complex
        // roots are NumPy's complex64 values, compared up-cast (np.linalg.eigvals rounds them exactly, #569).
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        [DoNotParallelize]   // Enables/Disables the process-global OpenBLAS engine; must not overlap other tiers.
        public void PolyrootsParity()
        {
            var pin = MatmulParityPin.Load("polyroots_parity.host.jsonl");
            string mismatch = pin.TryEnableParityBackend();
            if (mismatch != null)
                Assert.Inconclusive(mismatch);

            try
            {
                RunCorpus("polyroots_parity.jsonl");
            }
            finally
            {
                NumSharp.Interop.OpenBLAS.OpenBlasEngine.Disable();
            }
        }

        // W11 operand-relationship flags (section C): input aliasing (a op a, same buffer),
        // in-place out= (maximum/minimum/clip writing into an input operand), and np.put whose values or
        // indices are a view of the target (NumPy copies the target first, so both are the original's).
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void Aliasing() => RunCorpus("aliasing.jsonl");

        // W14 error parity: cases where NumPy raises (int**neg, broadcast/core-dim mismatch,
        // bitwise/shift on float, bad reshape, axis-out-of-range, ...) must also throw in NumSharp.
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void Errors() => RunCorpus("errors.jsonl");

        // W15 copyto: same-dtype OVERLAPPING copies (shift/reverse/strided write-before-read/2-D
        // transpose — NumPy's COPY_IF_OVERLAP) + cross-dtype copyto into contiguous/strided dst and
        // scalar-broadcast src (the cast-into-non-contiguous-dst path astype never exercises).
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void Copyto() => RunCorpus("copyto.jsonl");

        /// <summary>
        ///     np.copyto as NumPy's <c>array_copyto</c> (plan <c>docs/plans/api-parameter-parity.md</c> X16 + X11):
        ///     where= masks of every layout, sources of every layout and rank, all 13 NumPy dtypes through the masked bit
        ///     copy, cross-dtype casts, overlapping views (NumPy's temporary or its raw 1-D order), C# literal sources
        ///     (NumPy's weak Python scalars), 0-d and empty destinations, and NumPy's errors in NumPy's order. Each case
        ///     compares the destination's WHOLE buffer, so a write outside the view or into a masked-off slot fails.
        /// </summary>
        /// <remarks>Zero excuses: <see cref="MisalignedRegistry"/> never classifies a <c>copyto_full</c> case.</remarks>
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void CopytoFull() => RunCorpus("copyto_full.jsonl");

        /// <summary>
        ///     NEP 50's weak Python scalars in the six comparisons and the binary ufuncs: one operand is the C# LITERAL that
        ///     NumPy's Python int / float / complex / bool maps to (or a strong np.float16), so the comparison runs at the
        ///     array's precision with the scalar packed into it (<c>float32 [0.1, 0.5] &gt; 0.1</c> is <c>[False, True]</c>),
        ///     an int past 2^53 packs into float32 through the double (two roundings), a complex compares as complex64
        ///     against a float16 / float32 array, an integer array compares exactly with any Python int, and every route is
        ///     covered — np.*, both C# operator overloads, out=, where=, the iterator layouts —; plus binary arithmetic and
        ///     np.clip with int64 / uint64 literals past 2^53, a weak int packed into an integer loop (NumPy's OverflowError,
        ///     never a wrap), long arrays through the scalar-broadcast comparison kernels' vector loops (section W: the
        ///     4×-unrolled packed-mask body, the one-vector loop and the tail at every lane width), and empty operands
        ///     broadcast through np.* and the operators (NumPy's empty result or its broadcast error). Section S STORES the
        ///     literal at every store entry point (the indexer routes, fill, full, full_like, put, putmask, place,
        ///     put_along_axis, insert, fill_diagonal, pad, the flat iterator, asarray, copyto): a Python scalar is
        ///     PyArray_Pack'ed (range-checked, never wrapped); a NumPy scalar (C# Half / char) is int()-converted into a
        ///     signed integer on the PyArray_Pack routes and cast on the PyArray_FromAny routes. Every other tier passes
        ///     arrays, which NumPy treats as strong.
        /// </summary>
        /// <remarks>Zero excuses: <see cref="MisalignedRegistry"/> never classifies a <c>weak_scalar</c> case.</remarks>
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void WeakScalar() => RunCorpus("weak_scalar.jsonl");

        /// <summary>
        ///     np.power's float loops as NumPy's DOUBLE_power / FLOAT_power (plan <c>docs/plans/api-parameter-parity.md</c>
        ///     X13): the scalar-exponent fast path (1/x, 1, sqrt(x), x, x*x) exactly where NumPy's inner-loop calls see the
        ///     exponent with step 0 — 0-d, one-element, (1,1) and stride-0 exponents, varying exponents on both sides of
        ///     the buffering threshold, casts the trivial loop copies or the iterator buffers, every base layout, out= /
        ///     where= / dtype= — plus float16's powf and float_power (no fast path), empty results and power's errors.
        ///     Every float base holds values on which the fast path and pow differ, so each case shows which one ran; an
        ///     out case compares the out's whole buffer.
        /// </summary>
        /// <remarks>
        ///     <para>Zero excuses: <see cref="MisalignedRegistry"/> never classifies a <c>power_fast</c> case.</para>
        ///     <para>
        ///         Host-pinned (<see cref="RunHostLibmCorpus"/>): the bases discriminate the two loops only under the
        ///         win-amd64 UCRT's <c>pow</c> / <c>powf</c>, which round them one ULP away from the fast path. glibc
        ///         rounds the same calls correctly, so off Windows the pow cells give the fast path's bits and NumPy itself
        ///         would print other bytes: a WSL replay on 2026-11-02 diverged in 385 of 7,902 cases, every one a single
        ///         ULP in a pow cell (<c>powf(-9.390325f, 2)</c> <c>42b05b3d</c> against UCRT's <c>42b05b3c</c>). Which loop
        ///         runs is decided identically on every host, so the strict Windows gate loses nothing.
        ///     </para>
        /// </remarks>
        /// <exception cref="AssertInconclusiveException">On a host that is not Windows (the corpus' C library pin).</exception>
        /// <exception cref="AssertFailedException">A case diverged from NumPy.</exception>
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void PowerFast() => RunHostLibmCorpus("power_fast.jsonl");

        /// <summary>
        ///     np.arange as NumPy's <c>PyArray_ArangeObj</c> (np-layer dtype plan P3's D4 fix): float ramps (start + i * delta
        ///     in the dtype's own arithmetic, delta the difference of the two stored elements; float16 in float32), integer
        ///     ramps that wrap past their first two elements, fractional steps into integer dtypes, Python-int bounds past
        ///     2**53, the underflow and divide-by-inf lengths, the 2**63 boundary, and NumPy's errors in NumPy's order.
        /// </summary>
        /// <remarks>Zero excuses: <see cref="MisalignedRegistry"/> never classifies an <c>arange_full</c> case.</remarks>
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void ArangeFull() => RunCorpus("arange_full.jsonl");

        // Seeded random fuzzer corpus (offline-generated; reproducible from its seed).
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void FuzzRandom() => RunCorpus("random_smoke.jsonl");

        // Shrunk reproductions of divergences found by the nightly soak. Empty until the soak finds one.
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void FuzzRegression()
        {
            var dir = System.IO.Path.Combine(AppContext.BaseDirectory, "Fuzz", "corpus", "regressions");
            if (!System.IO.Directory.Exists(dir))
                return;
            foreach (var f in System.IO.Directory.GetFiles(dir, "*.jsonl"))
                RunCorpus(System.IO.Path.Combine("regressions", System.IO.Path.GetFileName(f)));
        }

        /// <summary>
        ///     The floor_divide / mod / divmod / power corpus: floor_divide and mod bit-exact with NumPy as of Phase 1 F1
        ///     (integer ÷0 -> 0, float //0 -> ±inf/nan, signed floor toward -inf, MIN/-1 wrap, mixed-precision
        ///     promotion), so a floor_divide / mod regression fails immediately.
        /// </summary>
        /// <remarks>
        ///     <para>
        ///         The only remaining divergence is complex <c>power</c> (~ULP + inf/NaN edge), excused by the registry's
        ///         complex-binary branch pending Phase 1 F5.
        ///     </para>
        ///     <para>
        ///         Host-pinned (<see cref="RunHostLibmCorpus"/>): its <c>power</c> / <c>float_power</c> cells call the C
        ///         library's pow, and the corpus holds the win-amd64 UCRT's bits. A WSL replay on 2026-11-02 diverged in 2
        ///         of 2,371 cases, both a single ULP of glibc's pow (power and float_power of uint64 by int64), which NumPy
        ///         built on glibc gives too. The floor_divide / mod cells are deterministic NumSharp kernels with the same
        ///         bytes on every host, so the Windows gate still catches their regressions.
        ///     </para>
        /// </remarks>
        /// <exception cref="AssertInconclusiveException">On a host that is not Windows (the corpus' C library pin).</exception>
        /// <exception cref="AssertFailedException">A case diverged from NumPy beyond the registry's documented excuses.</exception>
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void Binary_DivModPower() => RunHostLibmCorpus("binary_divmod_power.jsonl");

        // Decimal — the ONE NumSharp numeric dtype with no NumPy analog (System.Decimal: 16-byte,
        // base-10). NumPy cannot be the oracle, so these corpora are generated by an INDEPENDENT C#
        // oracle (test/oracle/gen_decimal_oracle.cs) that computes every expected value with naive
        // scalar System.Decimal arithmetic — NO NumSharp kernels. The replay runs the same operand
        // through NumSharp's decimal KERNELS and value-compares (BitDiff tokenizes decimal by
        // canonical value, so benign scale 1.0m≡1.00m doesn't false-fail). A divergence is a real
        // decimal kernel bug (strided/broadcast/reduction/scan iteration or accumulation).
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void DecimalUnary() => RunCorpus("decimal_unary.jsonl");

        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void DecimalBinary() => RunCorpus("decimal_binary.jsonl");

        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void DecimalReduce() => RunCorpus("decimal_reduce.jsonl");

        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void DecimalScan() => RunCorpus("decimal_scan.jsonl");

        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void DecimalPower() => RunCorpus("decimal_power.jsonl");

        // var = mean((x-mean)^2) is exact decimal arithmetic; std = sqrt(var) is oracled by an
        // INDEPENDENT Newton decimal sqrt (gen_decimal_oracle.DecSqrt), not NumSharp's DecimalMath.
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void DecimalVarStd() => RunCorpus("decimal_varstd.jsonl");

        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void DecimalMatmul() => RunCorpus("decimal_matmul.jsonl");

        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void DecimalAstype() => RunCorpus("decimal_astype.jsonl");

        // clip (elementwise Max(lo,Min(hi,x))) + the order statistics median/ptp/percentile/quantile
        // (axis=None -> scalar) over the strided/broadcast decimal layouts. Oracle: naive sort +
        // NumPy 'linear' interpolation in exact decimal (gen_decimal_oracle.Quantile/Median).
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void DecimalStat() => RunCorpus("decimal_stat.jsonl");

        // where(cond, a, b) — the 16-byte conditional-copy kernel over contiguous AND strided decimal.
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void DecimalWhere() => RunCorpus("decimal_where.jsonl");

        // sort along an axis (1-D/2-D, contiguous + strided) — independent Array.Sort oracle.
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void DecimalSort() => RunCorpus("decimal_sort.jsonl");

        // ravel/transpose/reshape — value-preserving reindex; forces the strided decimal
        // materialize/copy path (result compared C-contiguous via ascontiguousarray).
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void DecimalManip() => RunCorpus("decimal_manip.jsonl");

        // G14 (2026-09-18) coverage-audit expansion — decimal is the ONLY dtype scope this whole
        // pipeline exercises for the ops below (no other corpus file carries a decimal operand), so an
        // unexercised branch here is a live silent-bug risk (the class that hid the G13 flat-argmax bug).

        // Extended unary decimal->decimal (reciprocal/positive/fabs/rint/spacing/deg2rad/rad2deg/modf
        // split) + signbit (->bool, strictly-negative) + round_ at decimals {-1,0,1,2} (the PyArray_Round
        // path, DISTINCT from rint's UnaryOp.Round). All exact or portable-arithmetic -> strict tier.
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void DecimalExtra() => RunCorpus("decimal_extra.jsonl");

        // sqrt/cbrt/exp/log/trig/... via the kernel's EXACT (decimal)Math.X((double)v) double-bridge —
        // the oracle replicates that bridge per logical element, so a divergence is a decimal iteration
        // bug, not a math difference. HOST-PINNED (RunHostLibmCorpus): Math.Exp/Log/Sin/... are the
        // win-amd64 CRT libm, so the cast-to-decimal bytes reproduce only on the authoring host
        // (Inconclusive off-Windows — the sibling Unary/Sinc/I0 tier policy).
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void DecimalTranscend() => RunHostLibmCorpus("decimal_transcend.jsonl");

        // The 16-byte gather/scatter/conditional-copy family: take/put/place/putmask/select/choose/
        // compress/extract/take_along_axis. Only `where` was covered — yet these share the widest,
        // least-tested byte-width-keyed copy kernels (16-byte = decimal/Complex; Complex has a NumPy
        // oracle, decimal does not, so this is the only differential coverage of the 16-byte path).
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void DecimalSelect() => RunCorpus("decimal_select.jsonl");

        // dot/inner/outer/vdot/tensordot/trace/kron — matmul was the ONLY covered product, yet each of
        // these routes through a DIFFERENT decimal accumulate/iterate path (the same 16-byte scalar-
        // compare/accumulate class as the argmax bug). decimal + is exact -> byte-reproducible.
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void DecimalProducts() => RunCorpus("decimal_products.jsonl");

        // argsort/searchsorted/unique/nonzero/flatnonzero/lexsort — the decimal compare-driven sort/
        // search paths (Bgt/Blt on a 16-byte struct is exactly what silently mis-answered in flat argmax).
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void DecimalSearch() => RunCorpus("decimal_search.jsonl");

        // B9 (F26): minimum case-count floor per corpus file, ~80 % of the committed count at
        // 2026-07-07 (post G1-G5/G11/G12 regenerations). `Count > 0` alone would let a silently
        // TRUNCATED regeneration (encoding hiccup, generator early-exit, partial copy) pass the
        // gate with a fraction of its cells. Regenerations only grow tiers, so these floors stay
        // conservative; bump them after intentional expansions (WS-DOCS re-checks at D8).
        // Unknown files (e.g. regressions/*.jsonl) keep the floor of 1.
        private static readonly Dictionary<string, int> MinCases = new()
        {
            ["aliasing.jsonl"] = 320,
            ["astype_full.jsonl"] = 4056,
            ["cast_boundary.jsonl"] = 316,   // 395 at delivery (2026-11-09)
            ["astype_smoke.jsonl"] = 249,
            ["binary_arith.jsonl"] = 1782,   // +608 F-broadcast pairs (pp_fbcast_*, plan api-parameter-parity X3) - 2228
            ["ufunc_binary_at.jsonl"] = 1450,
            ["binary_divmod_power.jsonl"] = 1896,   // +668 pp_fbcast_* (X3) - 2371
            ["bitwise.jsonl"] = 700,   // +180 pp_fbcast_* (X3) - 1178
            ["gcd.jsonl"] = 334,   // +112 pp_fbcast_* (X3) - 418
            ["comparison.jsonl"] = 2587,   // +912 pp_fbcast_* (X3) - 3234
            ["comparison_reductions.jsonl"] = 678,
            ["ufunc_ordered_folds.jsonl"] = 3465,
            ["creation.jsonl"] = 241,
            ["ndarray_ctor.jsonl"] = 5900,   // np.ndarray (plan np-ndarray-parity): values + layout facets, 5,919 at delivery
            ["conversion.jsonl"] = 862,
            ["copyto.jsonl"] = 91,
            ["copyto_full.jsonl"] = 12000,
            ["weak_scalar.jsonl"] = 29500,   // NEP 50 weak scalars, the long-array vector loops (15,050 at delivery) and the stores (section S: 30,351 with it)
            ["power_fast.jsonl"] = 7500,
            ["arange_full.jsonl"] = 450,   // np.arange as PyArray_ArangeObj: 475 at delivery
            ["decimal_astype.jsonl"] = 17,
            ["decimal_binary.jsonl"] = 78,
            ["decimal_manip.jsonl"] = 28,
            ["decimal_matmul.jsonl"] = 3,
            ["decimal_power.jsonl"] = 16,
            ["decimal_reduce.jsonl"] = 48,
            ["decimal_scan.jsonl"] = 36,
            ["decimal_sort.jsonl"] = 5,
            ["decimal_stat.jsonl"] = 136,
            ["decimal_unary.jsonl"] = 72,
            ["decimal_varstd.jsonl"] = 17,
            ["decimal_where.jsonl"] = 3,
            // G14 coverage-audit expansion (2026-09-18): ~80% of the committed counts.
            ["decimal_extra.jsonl"] = 45,
            ["decimal_transcend.jsonl"] = 50,
            ["decimal_select.jsonl"] = 8,
            ["decimal_products.jsonl"] = 9,
            ["decimal_search.jsonl"] = 7,
            ["dtype_text.jsonl"] = 2094,
            ["errors.jsonl"] = 8,
            ["errors_full.jsonl"] = 720,   // +87: curated §B1 recipes (reshape/expand_dims/flip/take/put/partition/linalg/fft), 50 distinct messages
            ["evaluate.jsonl"] = 11800,   // np.evaluate fused-tree tier (14,742 at 2026-09-08)
            ["evaluate_statements.jsonl"] = 21000,   // np.evaluate over functions other nodes compute and np.isin (S1), reductions inside an expression (S2), functions over whole arrays (S3), several expressions in one call (S4), np.isclose (S5), neighbours and recurrences (S6): 22,024 at 2026-12-24
            ["fft.jsonl"] = 1700,
            ["groupa.jsonl"] = 590,   // 364 before the complex convolve / correlate section: infinities / NaNs (zdotu's C99 result) and one-element operands with their own strides (CDOUBLE_dot's plain loop) — 601
            ["iter.jsonl"] = 5800,
            ["logic.jsonl"] = 2959,   // +873: iscomplex/isreal widened to ALL dtypes (complex128) × EVERY layout; +452 pp_fbcast_* (X3) - 4227
            ["manip.jsonl"] = 13397,
            ["matmul.jsonl"] = 769,
            ["matmul_parity.jsonl"] = 470,
            ["linalg_parity.jsonl"] = 340,   // +90: LU family (solve/inv/det/slogdet/tensorinv/tensorsolve) + matrix_power(n<0)
            ["nditer_construct.jsonl"] = 9000,   // np.nditer's descriptor construction, cast checks, copy routes, check order, protocol (9,574 at delivery, 2026-10-08)
            ["nditer_protocol.jsonl"] = 2800,  // np.nditer's state contract, setters, delayed allocation, index coalescing, op_axes reductions (1,219 at delivery, 2026-10-08); + the buffered setup: reduce double loop, chunking / grow_inner, contig, writemasked, repositioning, remove_multi_index (2,987, 2026-10-14)
            ["linalg_empty.jsonl"] = 4800,   // every np.linalg factorisation over empty operands / zero-size batches, portable (5,066 at delivery, 2026-10-08)
            ["axis_args.jsonl"] = 4900,      // every axis argument of every axis-taking function, strict error types (5,184 at delivery, 2026-10-08)
            ["poly.jsonl"] = 60,
            ["einsum.jsonl"] = 35,
            ["modf.jsonl"] = 165,   // all non-complex lanes + char (the 59f99320 per-width promotion, dtype-spread gate)
            ["multioutput.jsonl"] = 680,  // 473 before the np.trapezoid section (108: broadcast / unit-axis / permuted / F y, 1-D and N-D x of any rank, bool and wrapping x, three NumPy errors — the NpyIter layout rule) — 581; +106 err_axis_outside_y (plan api-parameter-parity A5: NumPy's leaked "list assignment index out of range" IndexError, and the x errors that come first) — 687
            ["nanreduce.jsonl"] = 8300,   // + nanpercentile/nanquantile integer/bool degenerate lanes (dtype-spread gate)
            ["half_minmax.jsonl"] = 5800, // float16 max/min/nanmax/nanmin/ptp, distinct NaN payloads + ±0 ties x 45 layouts — 5,900 at delivery (2026-10-03; 1,180 per op)
            ["nanscan.jsonl"] = 525,   // nancumsum all 13 dtypes; nancumprod carves complex128 (host-FMA multiply)
            ["long_runs.jsonl"] = 10500,       // the CPU-profile long-run tier: 13,230 with the logic / shift families (2026-12-17)
            ["long_runs_host.jsonl"] = 3000,   // its host-libm half: 3,781 at delivery
            ["numpy_f32_kernels.jsonl"] = 140,
            ["numpy_f64_kernels.jsonl"] = 24,
            ["reduce_start.jsonl"] = 8300,   // reduction start rules through the sign of a zero result (2026-10-04): 7,942 at delivery (the uncarved 9,448-cell probe minus 1,506 carved cells); 8,586 once the identity-seeded add reduction fixed the sum / mean / nan-family / trapezoid / evaluate rules (862 carved cells left, pinned in NumSharp.Tests/OpenBugs.Reductions.cs)
            ["varstd.jsonl"] = 15800,  // np.var / np.std as NumPy's _var / _std (2026-10-05, plan api-parameter-parity A2): 16,108 at delivery, sections L / D / T / S / B / M + the char proxy weave
            ["nanvarstd.jsonl"] = 13000,  // np.nanvar / np.nanstd as NumPy's nanvar / nanstd (2026-10-05, plan api-parameter-parity A3): 13,382 at delivery, sections L / N / D / T / S / B / M / E + the char proxy weave
            ["mean_loops.jsonl"] = 6400,  // np.mean as NumPy's _mean (2026-10-05, plan api-parameter-parity X9): 6,550 at delivery, sections L / T / E / Z / S / M / B + the char proxy weave
            ["nanmean.jsonl"] = 4900,  // np.nanmean as NumPy's nanmean (2026-10-05, plan api-parameter-parity A7): 5,017 at delivery, sections L / N / T / S / B / M / E / Z + the char proxy weave
            ["sum_identity.jsonl"] = 23300,  // np.sum's identity add + dtype= loops + the reductions built on it (2026-10-04): 23,121 at delivery, incl. section "s" (704 flat float sum / mean schedule cases: layouts x np.setbufsize 16 / 32); +832 section "o" (one-output axis schedules, plan api-parameter-parity X5) - 23,953
            ["nan_order.jsonl"] = 2750,   // float add / multiply NaN-operand order (win-amd64), NaN payloads raw: 2,678 at delivery, + 118 the 2026-10-03 gap probe validated as matching (section G: float16 scans, complex128 subtract, buffered N-D / cast / where= / evaluate / dtype= paths) — 2,796; the paths that differ are [OpenBugs] in NumSharp.Tests/OpenBugs.NaNOperandOrder.cs
            ["out_where.jsonl"] = 6300,   // §B2 out_scan/out_round/out_clip/out_nanarg + the f16/uint8 lanes (dtype-spread gate)
            ["params.jsonl"] = 1190,      // +288 §C1: multi-axis median/average/nanmedian (tuple-axis int[] overloads)
            ["instance.jsonl"] = 7500,    // §D: ndarray.* instance surface — 13 NumPy dtypes + the char proxy weave (dtype-spread gate)
            ["emath.jsonl"] = 385,        // §A2/E5: np.emath scimath promotion (+ the unsigned lanes, dtype-spread gate)
            ["polyeval.jsonl"] = 27300,   // numpy.polynomial {p}val family (U3), 6 bases x the matrix above, + 4,392 single-element-broadcast cells, + 720 sequence / big-int x cells (J), + 1,890 array_like c / ordinate cells (K) — 19,216, + 4,650 result-layout cells (L: 3,174 "strides" facets + 1,476 small-result value twins, the N-D-series layout the 2026-10-01 review fixed) — 23,866, + 3,519 polyvalfromroots cells (M: dtypes, scalar / 0-d x, the complex128 and float16 product forms, x and r layouts with the strides facet, array_like arguments, None / str / object errors, vector lanes, specials; 2026-10-18) — 27,385
            ["polyseries.jsonl"] = 19400, // numpy.polynomial additive family + polyutils (U1): 6 bases + polyutils + constant facets — 15,950 cases at delivery, 18,437 since the parity audit's long-series / complex64-loop / block-boundary / getdomain-window sections (K-N), 18,621 with the tuple / nested-sequence section (O), 18,647 with trimseq of Python sequences (P), 18,698 with the deferred object / str refusal (Q), 19,478 with mapdomain's result layouts (R: values + "strides" facet), which this floor keeps from silently dropping out
            ["polycalc.jsonl"] = 26400,   // numpy.polynomial calculus family (U4): {p}der / {p}int x 6 bases, sections A-O of gen_polycalc — 21,646 at delivery, 27,526 with the argument-kind (M), zero-size / 5-D / extreme-int (N) and widened-scale (O) sections
            ["polyvander.jsonl"] = 31000,   // numpy.polynomial Vandermonde family (U5): {p}vander / vander2d / vander3d x 6 bases, sections A-J of gen_polyvander — 16,612 at delivery, 31,180 with the 2026-09-30 wholeness pass (J: the object stack of scalars)
            ["polyalgebra.jsonl"] = 28100,   // numpy.polynomial series algebra (U2): mulx/mul/div/pow/fromroots x 6 bases + X2poly/poly2X x 5, sections A-L of gen_polyalgebra — 26,163 at delivery, 28,144 with the wholeness section (M: pow / maxpower argument kinds, the deferred object refusal, non-finite complex products — 43 of which moved here from the host tier)
            ["polyalgebra_parity.jsonl"] = 135,   // U2's BLAS-bound products (host-pinned): 186 at delivery, 139 once complex products with infinities / NaNs below zdotu's vector block moved to the portable tier (the managed dot reproduces zdotu's C99 result and CDOUBLE_dot's plain loop)
            ["polyroots.jsonl"] = 8150,   // numpy.polynomial companion matrices + the roots that never reach LAPACK (U7): {p}companion / {p}roots x 6 bases, sections A-L of gen_polyroots — 6,681 at delivery, 8,195 with the wholeness sections (K: two-term OBJECT series NumPy still computes, 0-d-zero trims, edge numeric series; L: object series of three or more terms — the companion arithmetic's OverflowErrors and eigvals' isfinite TypeError)
            ["polyweight.jsonl"] = 1800,   // numpy.polynomial weight functions (U8): {p}weight x 5 bases, sections A-H of gen_polyweight — 1,860 at delivery
            ["polygauss.jsonl"] = 220,   // numpy.polynomial {leg,lag,herm,herme}gauss argument errors (U8), portable — 122 at delivery, 244 with the Hermite bases
            ["polygauss_parity.jsonl"] = 310,   // their eigvalsh-based values and flags, host-pinned (threads = 1) — 160 at delivery, 346 with the Hermite bases
            ["polyinterp.jsonl"] = 75,   // numpy.polynomial chebinterpolate's errors and flags (U9), portable — 83 at delivery
            ["polyinterp_parity.jsonl"] = 980,   // its np.dot-based values, host-pinned (threads = 1) — 1,030 at delivery
            ["polyfit.jsonl"] = 310,   // numpy.polynomial {p}fit x 6 argument errors (U6), portable — 324 at delivery
            ["polyfit_parity.jsonl"] = 1180,   // their lstsq-based values, statistics and flags, host-pinned (threads = 1) — 1,242 at delivery
            ["polypts.jsonl"] = 340,   // numpy.polynomial Chebyshev points / Gauss-Chebyshev quadrature (U8): errors, empties, flags, Char — 362 at delivery
            ["polyprint.jsonl"] = 6500,   // numpy.polynomial's printing helpers (U11): polyutils.format_float x kinds x print options, set_default_printstyle x style kinds — 6,797 at delivery
            ["polyclass.jsonl"] = 21200,   // numpy.polynomial's six series classes (U10 + U11's class half): constructor kinds, the binary operators forward / reflected over every operand kind, ** and maxpower, ==, the members and their argument kinds, the call, conversions, the class methods, the printers, pickling state, object identity facets, the dtype axis (G: the members over integer / complex coefficient arrays) — 21,628 at delivery
            ["polyclass_parity.jsonl"] = 205,   // their BLAS / LAPACK-bound calls (np.convolve's vector regime, roots of degree two and more, fit, the products at a series), host-pinned (threads = 1) — 213 at delivery
            ["polypts_host.jsonl"] = 320,   // their sin / cos values, host-pinned — 347 at delivery
            ["polyweight_host.jsonl"] = 1200,   // the exp-based weights' C-runtime loops (float64 / float16 / complex128), host-pinned — 1,235 at delivery
            ["polyroots_parity.jsonl"] = 1350,   // U7's roots that run LAPACK geev (host-pinned, threads = 1): 1,242 at delivery, 1,354 with section K's edge series
            ["place.jsonl"] = 12,
            ["products.jsonl"] = 326,
            ["precision.jsonl"] = 80,
            ["random_parity.jsonl"] = 300,          // + the array-parameter (broadcast) validation/uniform cases of all 29 legacy samplers
            ["random_parity_host.jsonl"] = 670,     // + the array-parameter (broadcast) value/stream cases of the legacy samplers
            ["generator_parity.jsonl"] = 375,       // + the portable distribution surface (triangular, urn hypergeometric, geometric search, mvhg count) + broadcast validation
            ["generator_parity_host.jsonl"] = 720,  // + the libm distribution surface (29 Generator samplers, every internal branch) + broadcast values/streams
            ["nan.jsonl"] = 140,   // NaN-parity grid (gen_nan_oracle.py): 27 complex + 3×31 float unary + 56 §B3 binary cross-grid
            ["random_smoke.jsonl"] = 1600,
            ["reduce.jsonl"] = 9004,
            ["rounding.jsonl"] = 1372,
            ["scan.jsonl"] = 907,
            ["sinc.jsonl"] = 338,   // sin(pi*x)/(pi*x): 12 real dtypes + Char × 26 layouts (complex excluded)
            ["sort.jsonl"] = 1280,   // +102: searchsorted expansion (dup/mixed-promotion/sorter/nan/complex-lex/strided/empty); +340: NumPy 2.5 descending=True (ties, -0.0 / NaN, complex classes) — 1,290 at delivery
            ["specials.jsonl"] = 1920,
            ["stat.jsonl"] = 3412,
            ["clip_ufunc.jsonl"] = 2100,   // np.clip as a ufunc call: 2,302 at delivery (broadcast bounds, out=, where=, overlap, the float loop choice, errors)
            ["reduce_kwargs.jsonl"] = 16000, // the reductions' keyword surface: 4,752 at delivery (np.all / np.any), 16,444 with np.sum / np.prod / np.mean / np.var / np.std (np-layer dtype plan P10 item 1)
            ["minmax_kwargs.jsonl"] = 35000, // the max / min family with out= / initial= / where= (2026-10-05, plan api-parameter-parity A4): 35,689 at delivery, sections A / M / O / V / V2 / F / P / E / X / L / K / R / W + the char proxy weave
            ["clip_pyint.jsonl"] = 3900,   // np.clip with Python-int bounds: 4,175 at delivery (8 integer dtypes + Char x bound pairs x 12 layouts, the dtype=/out= rows, bool/float/complex)
            ["tail.jsonl"] = 1872,
            ["unary.jsonl"] = 5969,
            ["unary_extra.jsonl"] = 6052,
            ["unary_dtype_resolution.jsonl"] = 2484,
            ["product_dtype_resolution.jsonl"] = 2404,
            ["ldexp_protocol.jsonl"] = 1031,
            ["text_ufunc_resolution.jsonl"] = 2900,
            ["numeric_protocols.jsonl"] = 1718,
            ["array_operators.jsonl"] = 888,
            ["mapped_array_operators.jsonl"] = 198,
            ["subtype_array_operators.jsonl"] = 388,
            ["unary_at.jsonl"] = 2768,
            ["where.jsonl"] = 75,
            ["windows.jsonl"] = 200,
            // The array-object oracle (gen_viewflags_oracle.py, 2026-10-07): the returned object, its flags and its
            // view / copy / identity facet. Delivered counts (gate files; the carved gaps live in corpus/gaps/):
            ["view_flags.jsonl"] = 7000,   // 7,294: 194 fns, sections V1-V10 + K1-K3 over 21 source layouts
            ["out_flags.jsonl"] = 1000,    // 1,072: 149 out-capable fns x 6 out layouts
            ["shape_args.jsonl"] = 500,    // 537: 12 shape-taking fns x every C# shape form
            ["array_args.jsonl"] = 320,    // 335: 55 secondary-operand positions x up to 9 layouts
            // The relayout tiers (gen_relayout_oracle.py, 2026-10-07): existing cases with one operand moved into an
            // ndarray kind its (op, position, dtype class) cell lacked. Delivered counts (the carved gaps live in
            // corpus/gaps/relayout_gaps.jsonl: 179 at delivery, 75 after the strings rebase of 2026-10-12 returned
            // RL04-RL06's 104 cases, 35 since RL07's 40 returned on 2026-10-24):
            // The NumPy 2.5.4 regeneration (2026-11-09) re-drew both from their current sources: 13,862 portable and
            // 2,311 host variants (the same counts the generator gives under NumPy 2.4.2 - the source tiers changed, not
            // NumPy; the committed files had predated those source changes).
            ["relayout.jsonl"] = 13000,    // 13,862 variants of the portable tiers, 19 kinds (14,964 at delivery)
            ["relayout_host.jsonl"] = 1600, // 2,311 variants of the host-libm tiers
            // The surface tier (gen_surface_oracle.py, 2026-10-08): the APIs the coverage inventory listed as available
            // but unproven. Delivered count (the 223 carved gaps live in corpus/gaps/surface_gaps.jsonl; 986 at delivery,
            // 602 after the strings rebase of 2026-10-12, SU17's 2 cases returned to the gate when it was fixed, 2026-10-14,
            // and the 373 of SU6-SU9 / SU18 / SU19 when the port of NumPy's dragon4.c fixed them, 2026-10-18, with SU5's 4
            // found fixed by 287c3e2e; the port added the dragon4 section's 3,330 cases):
            ["surface.jsonl"] = 25000,     // 25,698 cases over 149 op keys
            ["complex64_reductions.jsonl"] = 447,
            // The matrix tier (gen_matrix_oracle.py, 2026-10-09): numpy.matrix as NDMatrix. Delivered count (the 172
            // carved gaps of the array library below the class live in corpus/gaps/matrix_gaps.jsonl):
            ["matrix.jsonl"] = 25400,      // 26,822 cases over 87 op keys (26,761 at delivery): values, result class, memory facet, errors
            // The matrix-operand tiers (gen_matrix_operand_oracle.py, 2026-10-10): cases of the other tiers with one
            // 2-D operand typed as a numpy.matrix, for the class and shape the public np.* functions return.
            // Delivered counts (the 340 carved gaps live in corpus/gaps/matrix_operand*_gaps.jsonl):
            ["matrix_operand.jsonl"] = 3700,      // 3,885 variants of the portable tiers over 260 op keys
            ["matrix_operand_host.jsonl"] = 400,  // 420 variants of the host-libm tiers
        };

        // Corpus tiers authored against the win-amd64 CRT libm (ucrtbase) and NumSharp's host SIMD
        // reduction widths: the transcendental unary kernels at the widths that fall through to
        // Math.*/MathF.* (exp/log/sin/cos/tan/sqrt/cbrt and the sin/cos Cody-Waite libc hand-offs),
        // the FFT twiddles (Math.Cos/Sin), and the precision tier's expm1/log1p + Vector<T> var/std.
        // glibc (Linux) and clang/NEON (macOS-arm64) round the last bit differently, so these tiers
        // are HARD-GATED on Windows and INCONCLUSIVE elsewhere — the matmul_parity /
        // random_parity_host pattern.
        //
        // This weakens nothing: every PORTABLE cell in these tiers (integer/bool/sign-bit unary ops,
        // sequential/pairwise reductions) is a deterministic NumSharp kernel with identical bytes on
        // every platform, so it is green off-Windows BY CONSTRUCTION whenever it is green on Windows.
        // Only the libm/SIMD-width cells can differ off-Windows, and those are exactly the ones that
        // have no cross-platform byte contract to hold. Windows (x64) stays the strict reference gate.
        private static void RunHostLibmCorpus(string file)
        {
            if (!System.Runtime.InteropServices.RuntimeInformation.IsOSPlatform(
                    System.Runtime.InteropServices.OSPlatform.Windows))
                Assert.Inconclusive(
                    $"{file} is authored against the win-amd64 CRT libm (ucrtbase) and host SIMD " +
                    "reduction widths; its transcendental / FFT-twiddle / Vector<T> cells are libm- " +
                    "and SIMD-width-dependent, so an off-Windows divergence is a platform artifact, " +
                    "not a NumSharp-vs-NumPy defect (matmul_parity / random_parity_host pattern).");
            RunCorpus(file);
        }

        private static void RunCorpus(string file, Func<FuzzCorpus.Case, bool> include = null, int minimumSelected = 1)
        {
            // Streamed, not loaded: the count (for the floor below) comes from a line scan and each case is parsed
            // as the loop reaches it, so a 17 MB tier never holds its whole parsed list — whose promotion through the
            // GC generations cost more than the parsing did (see CorpusFile).
            using var cases = FuzzCorpus.Open(file);
            int floor = MinCases.TryGetValue(file, out var f) ? f : 1;
            Assert.IsTrue(cases.Count >= floor,
                $"corpus '{file}' has {cases.Count} cases, below the committed floor of {floor} " +
                "(truncated/partial regeneration? see MinCases in FuzzCorpusTests)");

            var failures = new List<string>();
            var documented = new Dictionary<string, int>();   // intended divergence reason -> count

            // These portable tiers include complex tangent. NumPy uses
            // glibc ctan on Linux x64, including a different imaginary part
            // for tan(inf + 0i). Keep the full bit comparison on both hosts.
            // test/oracle/gen_ctan_linux.py replays the same views in NumPy.
            Dictionary<string, string> ctan = null;
            if ((file is "specials.jsonl" or "matrix_operand.jsonl" or "relayout.jsonl" or "random_smoke.jsonl") &&
                System.Runtime.InteropServices.RuntimeInformation.RuntimeIdentifier == "linux-x64")
            {
                string path = System.IO.Path.Combine(AppContext.BaseDirectory, "Fuzz", "ctan.linux-x64.json");
                ctan = JsonSerializer.Deserialize<Dictionary<string, string>>(System.IO.File.ReadAllText(path))
                    ?? throw new InvalidOperationException("Missing Linux complex tangent references.");
            }

            // gen_libm_linux.py runs NumPy itself over the committed operands.
            // Only differing host bytes are stored. Dtype, shape, exceptions,
            // tolerances and all other cases retain the original contract.
            Dictionary<string, string> libm = null;
            if ((file is "unary.jsonl" or "specials.jsonl" or "logic.jsonl" or "matrix_operand.jsonl"
                or "relayout.jsonl" or "random_smoke.jsonl" or "tail.jsonl") &&
                System.Runtime.InteropServices.RuntimeInformation.RuntimeIdentifier == "linux-x64")
            {
                string path = System.IO.Path.Combine(AppContext.BaseDirectory, "Fuzz", "libm.linux-x64.json");
                libm = JsonSerializer.Deserialize<Dictionary<string, string>>(System.IO.File.ReadAllText(path))
                    ?? throw new InvalidOperationException("Missing Linux math references.");
            }

            Dictionary<string, NumericProtocolExpected> numericProtocols = ReadNumericProtocolReferences(file);
            int selected = 0;
            foreach (var c in cases)
            {
                if (include is not null && !include(c))
                    continue;
                selected++;
                if (libm != null && c.Op is "sqrt" or "logaddexp" or "logaddexp2" &&
                    libm.TryGetValue(c.Id, out string expectedBytes))
                    c.Expected.Buffer = expectedBytes;
                if (ctan != null && c.Op == "tan" && c.Operands[0].Dtype == "complex128")
                    c.Expected.Buffer = ctan[c.Id];
                if (numericProtocols is not null && numericProtocols.TryGetValue(c.Id, out NumericProtocolExpected expected))
                {
                    c.Error = expected.Error;
                    c.Expected.Value = expected.Value;
                    c.Expects_Throw = expected.Error is not null;
                }
                ReplayOne(c, failures, documented);
            }
            if (include is not null)
                Assert.IsTrue(selected >= minimumSelected, $"Corpus '{file}' selected {selected} cases, expected at least {minimumSelected}.");

            // Never silent: surface documented (intended) divergences even when the test passes.
            if (documented.Count > 0)
                Console.WriteLine($"[{file}] documented Misaligned divergences excused: " +
                                  string.Join("; ", documented.Select(kv => $"{kv.Value}x {kv.Key}")));

            DumpFailures(file, failures);
            if (failures.Count > 0)
                Assert.Fail($"{failures.Count}/{cases.Count} cases diverged from NumPy (unexpected):\n  " +
                            string.Join("\n  ", failures.Take(60)));
        }

        /// <summary>
        ///     Appends every failure line of a tier to the file named by <c>NUMSHARP_ORACLE_FAILURE_DUMP</c>, when that
        ///     environment variable is set — the assertion message keeps only the first 60, and classifying a new tier's
        ///     divergences (drawing carve rules) needs all of them.
        /// </summary>
        /// <param name="file">The corpus file the failures belong to (written as each line's prefix).</param>
        /// <param name="failures">The tier's failure lines.</param>
        /// <remarks>Diagnostic only: unset (the default, and CI), nothing is written.</remarks>
        private static void DumpFailures(string file, List<string> failures)
        {
            string path = Environment.GetEnvironmentVariable("NUMSHARP_ORACLE_FAILURE_DUMP");
            if (string.IsNullOrEmpty(path) || failures.Count == 0)
                return;
            lock (MinCases)
                System.IO.File.AppendAllLines(path, failures.Select(f => file + "\t" + f.Replace("\n", " ")));
        }

        /// <summary>
        ///     Replays ONE ordinary corpus case and files its verdict: nothing on a match, a documented reason when a
        ///     <see cref="MisalignedRegistry"/> branch excuses the divergence, a failure line otherwise.
        /// </summary>
        /// <param name="c">The case.</param>
        /// <param name="failures">Receives one line per unexcused divergence of this case.</param>
        /// <param name="documented">Counts the excused divergences by reason.</param>
        /// <remarks>
        ///     Shared by <see cref="RunCorpus"/> and the per-gap replay of the carved view-flags cases
        ///     (<c>RunGapCorpus</c>), which needs each case's own verdict to group it under its gap id.
        /// </remarks>
        private static void ReplayOne(FuzzCorpus.Case c, List<string> failures, Dictionary<string, int> documented)
        {
            var empty = System.Array.Empty<BitDiff.Diff>();
            try
            {
                var operands = new NumSharp.NDArray[c.Operands.Length];
                for (int i = 0; i < operands.Length; i++)
                    operands[i] = FuzzCorpus.Reconstruct(c.Operands[i]);

                // W11 input aliasing: pass the single stored operand as BOTH binary arguments
                // through the SAME reference (true a-op-a aliasing, not two equal copies).
                if (c.Alias && operands.Length == 1)
                    operands = new[] { operands[0], operands[0] };

                // W14 error parity: NumPy raised here; NumSharp must throw too (not silently
                // produce a result). Legacy cases carry no recorded exception and pass on a
                // throw of ANY kind; cases carrying NumPy's message are held to that message.
                // See CheckError in FuzzCorpusTests.Kinds.cs.
                if (c.Expects_Throw)
                {
                    CheckError(c, operands, failures, documented);
                    return;
                }

                // Result-kind dispatch. "array" is the original single-NDArray contract; the
                // other kinds gate ops whose result is not one array (see FuzzCorpus.Expected).
                switch (c.Expected.KindOrArray)
                {
                    case "array":
                    case "scalar":
                        CompareArray(c, DispatchApply(c.Op, c.Params, operands),
                                     c.Expected, null, failures, documented, operands);
                        break;
                    case "tuple":
                        CompareTuple(c, operands, failures, documented);
                        break;
                    case "dtype":
                        CompareDtypeResult(c, operands, failures, documented);
                        break;
                    case "text":
                        CompareTextResult(c, operands, failures, documented);
                        break;
                    default:
                        failures.Add($"{c.Id}: unknown expected.kind '{c.Expected.Kind}'");
                        break;
                }
            }
            catch (Exception e)
            {
                var reason = MisalignedRegistry.Classify(c, DivergenceKind.Threw, null, null, default, empty);
                if (reason != null) Bump(documented, reason);
                // NUMSHARP_ORACLE_STACK=1 appends the stack trace: a replay exception that is not the case's own outcome
                // (a registry or harness defect) is found from where it was thrown, which the message alone rarely names.
                else failures.Add($"{c.Id} [{c.Layout}]: THREW {e.GetType().Name}: {e.Message}" +
                                  (Environment.GetEnvironmentVariable("NUMSHARP_ORACLE_STACK") == "1" ? "\n" + e.StackTrace : ""));
            }
        }

        // Routes the "grnd" PCG64 Generator stream op to its dedicated handler (OpRegistry.Generator.cs)
        // without adding a case to OpRegistry.Apply's switch; every other op goes to Apply as usual.
        private static NDArray DispatchApply(string op, IReadOnlyDictionary<string, JsonElement> p, NDArray[] ops)
            => op == "grnd" ? OpRegistry.GeneratorDraw(p, ops) : OpRegistry.Apply(op, p, ops);

        private static void Bump(Dictionary<string, int> d, string key) => d[key] = d.TryGetValue(key, out var n) ? n + 1 : 1;

        private static bool ShapeEquals(long[] actual, long[] expected)
        {
            if (actual.Length != expected.Length)
                return false;
            for (int i = 0; i < actual.Length; i++)
                if (actual[i] != expected[i])
                    return false;
            return true;
        }
    }
}

