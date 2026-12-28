using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using NumSharp.Backends.Unmanaged.Pooling;
using NumSharp.Tests.Fuzz.Ownership;

namespace NumSharp.Tests.Fuzz
{
    /// <summary>
    ///     ORACLE-FREE scope gate (the MetamorphicTests pattern — no NumPy): replay the committed
    ///     corpus through <see cref="OpRegistry"/> with EVERY result disposed, and assert the
    ///     buffer pool's takes/returns balance. A surplus take is an UNDISPOSED INTERMEDIATE —
    ///     a buffer the [NDScoped] weaver / library scoping failed to dispose, reclaimable only
    ///     by a future GC + finalizer pass (the exact traffic class behind the pre-160ecbba
    ///     benchmark collapse); a surplus return is a result buffer allocated OUTSIDE the pool
    ///     (no warm reuse) whose Dispose nevertheless returns it into the pool. Both directions
    ///     fail. Value correctness is NOT asserted here — that is FuzzCorpusTests' job; this
    ///     gate only exercises the same op surface and counts buffers (see ScopeAudit).
    ///
    ///     LANDING STATE (2026-08-26): the first full sweep found pre-existing leaks in 91 ops /
    ///     ~9,900 of 102,785 measured cases — the whole axis-reduction family (all/any/sum/mean/
    ///     nan*/cum*), the product family (matmul/dot/vecdot/matvec/vecmat/vdot), fft, tri/tril/
    ///     triu/diag*, trim_zeros (up to 19 buffers per call), np.empty itself, ufunc out= paths,
    ///     and the NEP50 scalar-operand binary/comparison cells. Those were documented in
    ///     <see cref="KnownEscapes"/> (surfaced green, per-op leak CEILING enforced — a worsening
    ///     leak still fails) and worked down to ZERO across four fix waves (see the ledger on
    ///     <see cref="KnownEscapes"/>); the registry is now EMPTY, so every op is gated at zero and
    ///     the former tracking pin has been retired.
    ///
    ///     COVERAGE COMPLETION (2026-09-23): an inventory cross-reference (the
    ///     <c>coverage/NumSharp.Tools.ApiInventory</c> surface vs the op keys this sweep actually
    ///     MEASURED) found 265 of the 961 [ModuleName]-module members never leak-measured — the
    ///     sweep only replayed the ordinary op tiers. It now also replays the three families it used
    ///     to skip: the masked-array tiers (<c>ma_*</c>, NDMaskedArray operands — 84 of 149 np.ma ops
    ///     were leaking, up to 29 buffers per call), the index tiers (<c>index_*</c>, the indexer
    ///     get/set surface) and every ERROR path (NumPy-raising cases: a throwing op must strand
    ///     nothing either). Members no corpus row can reach are driven by <see cref="LeakCatalogue"/>,
    ///     the LAPACK tier by <see cref="Corpus_BackendOps_LeaveNoUndisposedIntermediates"/>, and
    ///     <see cref="LeakSurfaceCoverageTests"/> fails on any inventory member that is neither
    ///     measured nor explicitly classified.
    /// </summary>
    [TestClass]
    [DoNotParallelize]   // ScopeAudit reads process-global pool counters; nothing may run beside it.
    public partial class UndisposedIntermediateTests
    {
        // ---------------------------------------------------------------------------------
        // The corpus sweep (FuzzMatrix gate).
        // ---------------------------------------------------------------------------------

        /// <summary>
        ///     The corpus-sweep gate: every measured case of every corpus family (ordinary op tiers,
        ///     masked-array tiers, index tiers — success AND error paths) must balance pool takes and
        ///     returns, and every fresh result must have come from the pool. Unclassified escapes or
        ///     bypasses fail with the op, layout, count and a sample case.
        /// </summary>
        /// <remarks>
        ///     The sweep itself runs ONCE per process (<see cref="SharedSweep"/>) — the
        ///     <see cref="LeakSurfaceCoverageTests"/> completeness gate reads the same result to know
        ///     which op keys were actually measured, and replaying 200K+ cases twice would double the
        ///     FuzzMatrix wall time for no extra evidence.
        /// </remarks>
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        [TestCategory("ScopeAudit")]
        public void Corpus_AllOps_LeaveNoUndisposedIntermediates()
        {
            var r = SharedSweep.Value;

            Console.WriteLine($"[scope-audit] measured={r.Measured} (ordinary={r.OrdinaryMeasured} masked={r.MaskedMeasured} " +
                              $"index={r.IndexMeasured}) errorPathsMeasured={r.ErrorPathsMeasured} " +
                              $"gcInconclusive={r.GcInconclusive} threwSkipped={r.ThrewSkipped} " +
                              $"files={r.Files} measuredOpKeys={r.MeasuredByOp.Count}");
            PrintThrewRollup(r.ThrewByOp);
            PrintPerOpRollup(r.Groups);
            PrintBypassRollup(r.Bypasses);

            // Non-vacuity, per family: a schema/skip regression in ANY family must not silently gate
            // nothing. Floors sit 5% under the 2026-09-23 counts — measured IDENTICAL on net10.0 and
            // net8.0 (ordinary 138,660 / masked 68,860 / index success 5,744 / error paths 9,123 =
            // 2,441 ordinary + 6,682 index) — so a genuine corpus growth never trips them but a family
            // that stops being replayed (or half a family) does.
            Assert.IsTrue(r.OrdinaryMeasured > 131_700,
                $"scope audit measured only {r.OrdinaryMeasured} ordinary cases — corpus schema or skip-logic regression?");
            Assert.IsTrue(r.MaskedMeasured > 65_400,
                $"scope audit measured only {r.MaskedMeasured} masked-array cases — ma_* replay regression?");
            Assert.IsTrue(r.IndexMeasured > 5_450,
                $"scope audit measured only {r.IndexMeasured} index success cases — index_* replay regression?");
            Assert.IsTrue(r.ErrorPathsMeasured > 8_650,
                $"scope audit measured only {r.ErrorPathsMeasured} error paths — expects_throw / np.ok=false replay regression?");

            AssertNoUnclassifiedEscapes(r, "scope-audit");
        }

        /// <summary>
        ///     The shared verdict of every sweep-style gate: each escape family must be documented in
        ///     <see cref="KnownEscapes"/> within its per-op ceiling, and each pool-bypass family in
        ///     <see cref="KnownBypassByDesign"/>/<see cref="KnownBypassDebt"/>; anything else fails,
        ///     listing the op, layout, per-call count and a sample case.
        /// </summary>
        /// <param name="r">The sweep's observations.</param>
        /// <param name="label">Console tag distinguishing the gate (<c>scope-audit</c>, <c>scope-audit/backend</c>).</param>
        /// <exception cref="AssertFailedException">An escape or bypass family is unclassified.</exception>
        private static void AssertNoUnclassifiedEscapes(SweepResult r, string label)
        {
            // Classify each escape family: documented (a KnownEscapes entry within its recorded
            // per-op ceiling) is surfaced but green — the RunCorpus "documented divergences"
            // pattern; anything unclassified — a new leaking op, OR a known op leaking MORE
            // buffers per call than it did at landing — fails.
            var documented = new List<string>();
            var undocumented = new List<string>();
            long documentedCases = 0, escapedCases = r.Groups.Sum(g => g.Value.count);
            foreach (var kv in r.Groups.OrderByDescending(k => k.Value.count))
            {
                string line = $"{kv.Value.count}x {kv.Key.op} [{kv.Key.layout}] escaped={kv.Key.escaped}" +
                              $"  e.g. {kv.Value.file}/{kv.Value.sampleId}";
                string reason = KnownEscapes.Classify(kv.Key.op, kv.Key.layout, kv.Key.escaped);
                if (reason != null)
                {
                    documentedCases += kv.Value.count;
                    documented.Add($"{line}  — {reason}");
                }
                else
                    undocumented.Add(line);
            }

            // Bypass families: fresh result, zero bucketed-pool traffic — allocated and freed
            // outside the pool. Same classify-or-fail treatment via KnownBypass.
            long bypassCases = r.Bypasses.Sum(b => b.Value.count), bypassDocumentedCases = 0;
            var bypassDocumented = new List<string>();
            foreach (var kv in r.Bypasses.OrderByDescending(k => k.Value.count))
            {
                string line = $"{kv.Value.count}x {kv.Key.op} [{kv.Key.layout}] POOL-BYPASS " +
                              $"({kv.Value.sampleBytes} B fresh result, zero pool traffic)  " +
                              $"e.g. {kv.Value.file}/{kv.Value.sampleId}";
                if (KnownBypassByDesign.TryGetValue(kv.Key.op, out var why) ||
                    KnownBypassDebt.TryGetValue(kv.Key.op, out why))
                {
                    bypassDocumentedCases += kv.Value.count;
                    bypassDocumented.Add($"{line}  — {why}");
                }
                else
                    undocumented.Add(line);
            }

            if (documented.Count > 0)
                Console.WriteLine($"[{label}] documented known escapes ({documentedCases} cases across " +
                                  $"{documented.Count} families still in the KnownEscapes registry — " +
                                  $"remove each op's entry as its leak is fixed):\n  " +
                                  string.Join("\n  ", documented.Take(20)) +
                                  (documented.Count > 20 ? $"\n  … {documented.Count - 20} more families" : ""));
            if (bypassDocumented.Count > 0)
                Console.WriteLine($"[{label}] documented known pool bypasses ({bypassDocumentedCases} cases):\n  " +
                                  string.Join("\n  ", bypassDocumented.Take(20)) +
                                  (bypassDocumented.Count > 20 ? $"\n  … {bypassDocumented.Count - 20} more families" : ""));

            if (undocumented.Count > 0)
                Assert.Fail($"{undocumented.Count} families " +
                            $"({escapedCases - documentedCases + bypassCases - bypassDocumentedCases} cases) not covered " +
                            $"by KnownEscapes/KnownBypass — NEW undisposed intermediates or pool bypasses:\n  " +
                            string.Join("\n  ", undocumented.Take(40)));
        }

        // ---------------------------------------------------------------------------------
        // Harness teeth — prove the detector detects, in both directions, and reads zero on
        // a clean op. Without these, a counters-accounting bug reads as "everything clean".
        // ---------------------------------------------------------------------------------

        [TestMethod]
        [TestCategory("FuzzMatrix")]
        [TestCategory("ScopeAudit")]
        public void Harness_Detects_AbandonedTake()
        {
            ScopeAudit.Settle();
            var taken = new List<IntPtr>();   // each attempt escapes exactly one buffer
            long? escaped = ScopeAudit.Measure(() => taken.Add(SizeBucketedBufferPool.Take(1024)));
            foreach (var p in taken)
                SizeBucketedBufferPool.Return(p, 1024);   // balance the pool after the verdict
            Assert.AreEqual(1L, escaped, "a Take with no Return inside the region must read as escaped=+1");
        }

        [TestMethod]
        [TestCategory("FuzzMatrix")]
        [TestCategory("ScopeAudit")]
        public unsafe void Harness_Detects_ForeignReturn()
        {
            ScopeAudit.Settle();
            long? escaped = ScopeAudit.Measure(() =>
            {
                // A NativeMemory buffer the pool never handed out, returned into it — the
                // pool-bypass direction (it pools or frees it; either way it counts a return).
                var p = (IntPtr)NativeMemory.Alloc(1024);
                SizeBucketedBufferPool.Return(p, 1024);
            });
            Assert.AreEqual(-1L, escaped, "a Return with no Take inside the region must read as escaped=-1");
        }

        [TestMethod]
        [TestCategory("FuzzMatrix")]
        [TestCategory("ScopeAudit")]
        public void Harness_Detects_FullPoolBypass()
        {
            // np.frombuffer wraps caller-owned managed memory: a fresh (non-operand) NDArray with
            // ZERO bucketed-pool traffic — bypass BY DESIGN, which makes it the deterministic
            // teeth for the bypass signature (takes==0, returns==0, fresh result > a scalar slot).
            ScopeAudit.Settle();
            var buf = new byte[8192];
            long freshBytes = 0;
            var traffic = ScopeAudit.MeasureTraffic(() =>
            {
                freshBytes = 0;
                var r = np.frombuffer(buf, NumSharp.NPTypeCode.Double);
                freshBytes = FreshResultBytes(r, Array.Empty<NumSharp.NDArray>(),
                                              new List<(ulong, ulong)>());
                r.Dispose();
            });
            Assert.IsNotNull(traffic, "GC interfered on every attempt — rerun");
            Assert.AreEqual(0L, traffic.Value.Takes, "frombuffer must not touch the bucketed pool");
            Assert.AreEqual(0L, traffic.Value.Returns, "frombuffer must not return into the bucketed pool");
            Assert.AreEqual(8192L, freshBytes, "the wrap must read as a fresh non-pool result");
        }

        [TestMethod]
        [TestCategory("FuzzMatrix")]
        [TestCategory("ScopeAudit")]
        public void Harness_CleanDisposedOp_ReadsZero()
        {
            ScopeAudit.Settle();
            var tmp = np.arange(1000);
            var a = tmp.astype(np.float64);
            var b = a.copy();
            try
            {
                long? escaped = ScopeAudit.Measure(() =>
                {
                    using var r = np.add(a, b);
                });
                Assert.AreEqual(0L, escaped, "a fully-disposed np.add must balance takes and returns");
            }
            finally
            {
                b.Dispose();
                a.Dispose();
                tmp.Dispose();
            }
        }

        // ---------------------------------------------------------------------------------
        // Mechanism regression pins. The whole KnownEscapes inventory has now been worked down to
        // ZERO across four fix waves (see KnownEscapes below), so its tracking pin
        // KnownEscapeFamilies_AreFixed has been RETIRED — Corpus_AllOps gates every op at zero, and
        // the registry is empty. What remains is the one root-caused MECHANISM pin, kept as a live
        // regression guard now that its leak is fixed.
        // ---------------------------------------------------------------------------------

        /// <summary>
        ///     The engine's NEP50 scalar fast path drops its dtype-cast temp:
        ///     DefaultEngine.BinaryOp.cs does `rhs = Cast(rhs, resultType, copy: true)`,
        ///     REASSIGNING THE PARAMETER, so the fresh 0-d temp (pooled buffer + finalizable
        ///     graph) is unreachable on method exit — one escape per `array op scalar` call
        ///     whose scalar needs a dtype cast (float64[] + int 5; same-dtype scalar ops are
        ///     clean). The fix captures the temp and disposes it at every exit. The operand here
        ///     is a HELD prewrapped scalar (harness-owned) precisely so the region contains ONLY
        ///     the library's own drop — a literal `a + 5` would also count the CALL-SITE's
        ///     implicit int→NDArray wrapper, which no library fix can dispose.
        /// </summary>
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        [TestCategory("ScopeAudit")]
        public void BinaryScalarCastTemp_IsDisposed()
        {
            ScopeAudit.Settle();
            var tmp = np.arange(1000);
            var a = tmp.astype(np.float64);
            var five = NumSharp.NDArray.Scalar(5);   // int32 0-d: forces the scalar-cast path
            try
            {
                long? escaped = ScopeAudit.Measure(() =>
                {
                    using var r = np.add(a, five);
                });
                Assert.AreEqual(0L, escaped,
                    "the binary scalar fast path must dispose its dtype-cast 0-d temp (regression pin)");
            }
            finally
            {
                five.Dispose();
                a.Dispose();
                tmp.Dispose();
            }
        }

        /// <summary>
        ///     The <c>!</c> (logical-not) operator builds an untyped bool <c>result</c> then returns
        ///     <c>result.MakeGeneric&lt;bool&gt;()</c> — a typed ALIAS that takes its own ARC ref on the
        ///     shared block. The untyped <c>result</c> wrapper is then a strand reclaimable only by a
        ///     future GC + finalizer pass: one bucketed buffer escaped per <c>!arr</c> call (measured).
        ///     <c>operator !</c> is now [NDScoped], so the weaver disposes <c>result</c> at exit while
        ///     yielding the alias — the corpus sweep never invokes the operators (it drives np.* funcs),
        ///     so this is their dedicated pin. Sibling: the typed NDArray&lt;T&gt; &amp;/|/^ operators,
        ///     which carry the same MakeGeneric strand and the same [NDScoped] fix.
        /// </summary>
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        [TestCategory("ScopeAudit")]
        public void OperatorNot_ReclaimsUntypedMakeGenericWrapper()
        {
            ScopeAudit.Settle();
            var a = np.arange(1000).astype(np.int32);   // 1000-elem bool result => a bucketed buffer
            try
            {
                long? escaped = ScopeAudit.Measure(() =>
                {
                    using var r = !a;
                });
                Assert.AreEqual(0L, escaped,
                    "operator ! must reclaim its untyped MakeGeneric strand ([NDScoped] regression pin)");
            }
            finally
            {
                a.Dispose();
            }
        }

        /// <summary>
        ///     <c>np.delete(arr, indices, axis=null)</c> ravels a NON-contiguous input with a COPY
        ///     (the <c>work</c> array), which the composition then deletes from and concatenates —
        ///     the ravel copy was never disposed (measured: one bucketed buffer escaped, scoping OFF).
        ///     The corpus does not exercise this transposed-axis=None layout, so this is delete's
        ///     dedicated pin; <c>delete</c> is now [NDScoped]. The contiguous axis=None case ravels to
        ///     a VIEW (no copy, nothing to reclaim) and is a control.
        /// </summary>
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        [TestCategory("ScopeAudit")]
        public void Delete_NonContiguousAxisNull_ReclaimsRavelWorkCopy()
        {
            ScopeAudit.Settle();
            var m = np.arange(2000).astype(np.float64).reshape(40, 50);
            var mt = m.T;   // transposed => non-contiguous => np.ravel copies
            // The index array is the caller's, built outside the measurement: since API-parity batch 13 a long[] obj
            // converts to np.delete's NDArray form at the call site, and that conversion is the CALLER's temporary (left
            // to the finalizer like every implicit conversion), not one of delete's intermediates this pin measures.
            var indices = np.array(new long[] { 1, 2, 3 });
            try
            {
                long? escaped = ScopeAudit.Measure(() =>
                {
                    using var r = np.delete(mt, indices, null);
                });
                Assert.AreEqual(0L, escaped,
                    "np.delete(non-contiguous, axis=null) must reclaim its ravel work-copy ([NDScoped] pin)");
            }
            finally
            {
                indices.Dispose();
                m.Dispose();
            }
        }

        /// <summary>
        ///     <c>np.bmat</c> concatenates its blocks and wraps the result in an <c>asmatrix</c> VIEW,
        ///     so the intermediate concatenation(s) — and, for <c>bmat(ndarray)</c>, the <c>obj.copy()</c>
        ///     the view aliases — are orphaned once the view owns the buffer (measured: one bucketed
        ///     buffer escaped). <c>bmat</c> is not in the corpus, so this is its dedicated pin; it is now
        ///     [NDScoped], which reclaims the intermediates while yielding the view (ARC keeps the
        ///     view's shared buffer alive).
        /// </summary>
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        [TestCategory("ScopeAudit")]
        public void Bmat_ReclaimsIntermediateConcatenations()
        {
            ScopeAudit.Settle();
            var a = np.arange(4).astype(np.float64).reshape(2, 2);
            var b = np.arange(4).astype(np.float64).reshape(2, 2);
            try
            {
                long? escaped = ScopeAudit.Measure(() =>
                {
                    using var r = np.bmat(new[] { a, b });
                });
                Assert.AreEqual(0L, escaped,
                    "np.bmat must reclaim its intermediate concatenation ([NDScoped] pin)");
            }
            finally
            {
                a.Dispose();
                b.Dispose();
            }
        }

        // ---------------------------------------------------------------------------------
        // Known escape families. Each op below LEAKED at gate landing (2026-08-26, full-corpus
        // sweep; per-op ceiling = the worst confirmed buffers-escaped-per-call observed then).
        // Entries are surfaced green by the sweep while listed. Remove an op's entry when its leak
        // is fixed — from then on the sweep gates it at zero, and an op leaking ABOVE its recorded
        // ceiling fails immediately even while listed. The registry has been worked down to EMPTY
        // (four fix waves, ledger below), so Corpus_AllOps now gates every op at zero.
        // ---------------------------------------------------------------------------------

        private static class KnownEscapes
        {
            private static readonly Dictionary<string, long> CeilingByOp = new(StringComparer.Ordinal)
            {
                // NOTE (2026-08-26, fix wave): the composition families whose intermediates the
                // [NDScoped] weaver now reclaims have been REMOVED as they landed at zero (verified by
                // the full-corpus sweep, which from then gates each at zero forever): the whole
                // reduction/scan family (all/any/sum/mean/nan*/cum*), the product family
                // (matmul/dot/vdot/vecdot/matvec/vecmat/vector_norm), the FULL fft family
                // (fft/ifft/rfft/irfft — the 1-D transforms simply weren't marked — plus the
                // fft*shift/*freq helpers), the diagonal/triangular constructors (tri/tril/triu/diag/
                // diagflat/fill_diagonal), r_/c_, trim_zeros, angle/angle_deg, poly1d_coeffs, and the
                // NEP50 scalar-operand elementwise cells (add/subtract/multiply/divide/floor_divide/
                // mod/power/bitwise_*/maximum/minimum/fmax/fmin/clip — the engine now disposes the
                // reassigned scalar-cast temp AND the copy('F') C-contig original, mechanisms 1 & 3).
                // What remains below is the still-leaking inventory.
                //
                // SECOND fix wave (2026-08-26): the sorting/manipulation/index-generator families
                // cleared. The MULTI-OUTPUT ones were HARNESS compositions dropping un-tested
                // intermediates, disposed in OpRegistry — partition/argpartition (the `part`/kth-index
                // gather litter), modf_frac/int (the un-selected tuple half), and the tuple-selection
                // generators tril/triu_indices(_from)/mask_indices/unravel_index/ix_ (the un-picked
                // coordinate arrays, via PickAndDisposeRest). The SINGLE-CALL ones are woven
                // [NDScoped]: repeat/reshape/rot90/sort_complex/searchsorted/digitize/bincount/indices/
                // indices_sparse/argwhere/lexsort/diag_indices(_from)/reciprocal/conj/conjugate, and
                // out_unary cleared collaterally. What remains needs deeper per-op forensics — the
                // ambient scope cannot see it (raw kernel scratch, or a dtype/shape-specific temp), or
                // it is a caller-side lifetime the library op does not own:
                //
                // THIRD fix wave (2026-08-26): the raw-scratch and field-egress families cleared where
                // NDScope provably could not reach, via targeted disposal (and one hand-written scope):
                //   * copyto_overlap + pad — the shared NDIter.Copy(UnmanagedStorage) overlap clone
                //     (`src = src.Clone()`) is a bare storage no [NDScoped] scope tracks; its buffer is
                //     now returned to the pool in a finally (pad's reflect/wrap/edge modes copy
                //     padded[dst]=padded[src], so they hit the same clone).
                //   * empty + empty_like — the leak was in ndarray.fill: CoerceFillValue's integer path
                //     dropped the 1-element source + its astype cast; both now disposed.
                //   * poly1d_fromroots — the ctor's np.poly→trim_zeros(view) chain dropped np.poly's
                //     base; a hand-written NDScope yields the field via Returns and reclaims the rest
                //     (the [NDScoped] weaver can't express a ctor's field egress).
                //   * less / less_equal / greater_equal / not_equal — the residual copy('F')-path drop
                //     (mixed-dtype + mixed-layout operands force an F-contig result): the engine's
                //     `fResult.AsGeneric<bool>()` wraps the copy('F') output in a NEW NDArray<bool>,
                //     orphaning fResult's own ARC reference. Now ReferenceEquals-gate-disposed at both
                //     compare sites (ExecuteComparisonOp + TryExecuteComparisonOpViaNDIter).
                //
                // FOURTH fix wave (2026-08-26): the random samplers cleared — the last families.
                //   * rnd / grnd — the leaking distributions are LIBRARY compositions: gamma
                //     (scale*Marsaglia), lognormal (exp(normal)), f, and RandomState+Generator choice
                //     (cumsum/searchsorted chain) are now woven [NDScoped]; dirichlet's alpha copy is a
                //     RAW UnmanagedMemoryBlock (a bare pooled buffer no [NDScoped] scope can track),
                //     freed in a finally. The HARNESS scaffolding — the draws>1 multi-draw loops and
                //     grnd's per-iteration probability array — is disposed in OpRegistry (NDScope is a
                //     LIBRARY mechanism and cannot reach the test harness's own loop; the modf/partition
                //     precedent).
                //   * get_state — the harness discards a warm-up random_sample(draws); now disposed in
                //     OpRegistry.
                //
                // The registry was then EMPTY: every op was gated at zero by Corpus_AllOps.
                //
                // FOUND BY THE ARRAY-OBJECT ORACLE (2026-10-07, gen_viewflags_oracle.py): its tiers call APIs in
                // layouts and parameter combinations no earlier tier reached, and the sweep found these
                // undisposed intermediates in them. They are recorded, NOT fixed (the change that added the tiers
                // only adds coverage). The vehicle keys' families are labelled op:fn (FamilyOp), so each entry
                // names one API; "op [layout]" entries name one family. Probed through public calls
                // (escaped = pooled buffers left out of the pool after the result is disposed):
                //   * ndarray.astype(dtype, order, copy: copy) with an order that differs from the input's layout (a C
                //     input with order='F', an F / transposed input with order='C', a permuted input with 'C' or
                //     'F'), and the 0-d / broadcast inputs: 1 per call.
                ["viewflags:ndarray.astype"] = 1,
                //   * np.ascontiguousarray(x, dtype) / np.asfortranarray(x, dtype) when the dtype changes AND the
                //     layout must too (an F / transposed / permuted input to C, a C input to F; a 0-d input): 1.
                ["viewflags:ascontiguousarray"] = 1,
                ["viewflags:asfortranarray"] = 1,
                //   * np.eye(N, M, k, order='F'): 1 (order='C' is clean).
                ["viewflags:eye"] = 1,
                //   * np.nan_to_num(x, copy=False) of a non-C-contiguous input (F, transposed, permuted, stepped,
                //     reversed) or of a C-contiguous view at a non-zero offset: 3.
                ["viewflags:nan_to_num"] = 3,
                //   * np.argpartition / ndarray.argpartition of a non-C-contiguous input (F, transposed, permuted,
                //     stepped, reversed, broadcast): 1.
                ["viewflags:argpartition"] = 1,
                ["viewflags:ndarray.argpartition"] = 1,
                //   * (np.pad of an empty (0, 3) array, 1, and np.roll of it along axis 1, 2, were listed here until
                //     2026-10-12: the rebase of branch strings onto journey4 brought their fixes, and the sweep found
                //     both families clean, so they are gated at zero.)
                //   * With NumSharp.Interop.OpenBLAS installed (the backend sweep): np.inner / ndarray.dot with an
                //     operand BLAS cannot read in place (stepped, reversed, broadcast) leave the backend's copy of
                //     it undisposed — 1 per copy, so 2 when both operands need one. The managed path is clean.
                ["inner [b=step]"] = 1,
                ["inner [b=rev]"] = 1,
                ["viewflags:inner"] = 2,
                ["viewflags:ndarray.dot"] = 1,
                //
                // FOUND BY THE RELAYOUT TIERS (2026-10-07, gen_relayout_oracle.py), recorded, NOT fixed:
                //   * (The NDArray comparison operators with an EMPTY left operand left an untyped wrapper to the
                //     finalizer, 1 per call, in 12 families "<op> [relayout:empty@0 / empty_view@0]", listed here
                //     until 2026-10-12: the rebase of branch strings onto journey4 brought the operators that
                //     broadcast an empty operand like the ufuncs (relayout gap RL06 closed with them), and the sweep
                //     found the families clean, so they are gated at zero.)
                //   * the backend sweep's np.inner / ndarray.dot copy leak above (an operand BLAS cannot read in place
                //     leaves the backend's copy undisposed), reached through the relayout tier's stepped and reversed
                //     operands at either position: 1 per call.
                ["inner [relayout:reversed@0]"] = 1,
                ["inner [relayout:reversed@1]"] = 1,
                ["inner [relayout:strided@0]"] = 1,
                ["inner [relayout:strided@1]"] = 1,
                ["inner [relayout:strided_offset@0]"] = 1,
                ["inner [relayout:strided_offset@1]"] = 1,
                ["inner [relayout:strided_neg@0]"] = 1,
                ["inner [relayout:strided_neg@1]"] = 1,
                ["ndarray.dot [relayout:reversed@0]"] = 1,
                ["ndarray.dot [relayout:reversed@1]"] = 1,
                ["ndarray.dot [relayout:strided@0]"] = 1,
                ["ndarray.dot [relayout:strided@1]"] = 1,
                ["ndarray.dot [relayout:strided_offset@0]"] = 1,
                ["ndarray.dot [relayout:strided_offset@1]"] = 1,
                ["ndarray.dot [relayout:strided_neg@0]"] = 1,
                ["ndarray.dot [relayout:strided_neg@1]"] = 1,
                //
                // FOUND BY THE SURFACE TIER (2026-10-08, gen_surface_oracle.py), recorded, NOT fixed:
                //   * ndarray.data.tobytes() / .hex() of an array that is not contiguous in the requested order (F,
                //     reversed, stepped or broadcast for order 'C'): np.MemoryView.tobytes materializes
                //     `_arr.copy(order)` to read it and never disposes the copy: 1 per call. Every dtype.
                ["ndarray.data"] = 1,
                //   * (np.array_equiv with an empty operand and np.ma.fromfunction's gt2 callback over an empty grid
                //     reached the comparison operators' empty-left early return, 1 per call each, and were listed here
                //     until 2026-10-12, when that early return went with the strings rebase.)
            };

            public static bool Contains(string op) => CeilingByOp.ContainsKey(op);

            /// <summary>
            ///     Classifies one escape family against the registry: an entry for <c>"op [layout]"</c> (one family) wins
            ///     over an entry for <c>op</c> (every family of the op).
            /// </summary>
            /// <param name="op">The family's op label (<c>op:fn</c> for the array-object oracle's vehicle keys).</param>
            /// <param name="layout">The family's layout label (an error-path family ends in <c>" [error path]"</c>).</param>
            /// <param name="escaped">Buffers escaped per call.</param>
            /// <returns>The documented reason, or null when the family is undocumented or leaks above its ceiling.</returns>
            public static string Classify(string op, string layout, long escaped)
            {
                if (!CeilingByOp.TryGetValue($"{op} [{layout}]", out var ceiling) && !CeilingByOp.TryGetValue(op, out ceiling))
                    return null;
                return escaped > 0 && escaped <= ceiling
                    ? $"known leak, ceiling {ceiling}/call — still in the KnownEscapes registry (fix and remove its entry)"
                    : null;
            }
        }

        // ---------------------------------------------------------------------------------
        // Known pool-BYPASS families: ops whose fresh result reaches the caller with zero
        // bucketed-pool traffic. Two classes with different lifecycles:
        //   BY DESIGN — the result wraps caller memory or a parsed managed array, so no native
        //   allocation exists to route through a pool; documented green, never pin-tracked.
        //   DEBT — a real native alloc outside the pool (cold alloc + first-touch faults per
        //   call, no warm reuse); documented green in the sweep until routed through the pool (a
        //   non-empty KnownBypassDebt would fail Corpus_AllOps as an undocumented bypass).
        // Unlisted ops are gated at zero-bypass from day one. The landing sweep found ONLY the
        // by-design I/O wrap class (their source files carry zero raw-alloc sites — see
        // NativeAllocationChokepointTests — so by elimination the results are managed-backed);
        // internal alloc+free scratch (NDIter buffers, bincount's table) is invisible to this
        // runtime check by construction and is gated statically instead.
        // ---------------------------------------------------------------------------------

        private static readonly Dictionary<string, string> KnownBypassByDesign = new(StringComparer.Ordinal)
        {
            ["frombuffer"] = "by design — zero-copy wrap of the caller's buffer; no allocation occurs",
            // np.ndarray over a byte[] / ReadOnlyMemory<byte> buffer is a view of that pinned managed memory; without a
            // buffer it allocates through the pool like np.empty and is not a bypass.
            ["ndarray"] = "by design — a result over a caller's buffer is a zero-copy view of it; no allocation occurs",
            ["fromfile"] = "by design — result constructed from the parsed managed array (no native alloc)",
            ["loadtxt"] = "by design — result constructed from the parsed managed array (no native alloc)",
            ["np.memmap"] = "by design — the OS maps the file and releases it when the final owner is disposed",
            ["np.lib.format.open_memmap"] = "by design — the .npy payload is an OS mapping outside the pool",
            ["NDMemmap.Item"] = "by design — a basic slice retains a reference to its owner's OS mapping",
            ["np.from_dlpack"] = "by design — the result borrows the producer's buffer until the last view releases it",
        };

        private static readonly Dictionary<string, string> KnownBypassDebt = new(StringComparer.Ordinal)
        {
            // none at landing — the runtime sweep found no native-allocating bypass reaching a result
        };

        // ---------------------------------------------------------------------------------
        // The sweep core. Driven by the FuzzMatrix gate with includeOp: null (everything;
        // KnownEscapes families excused within their ceiling). The includeOp filter is retained for
        // a future focused re-sweep; the KnownEscapes-only tracking pin that used it has been retired
        // now that the registry is empty.
        //
        // THREE corpus families are replayed, each with its own case schema but the SAME measurement
        // protocol (warm invocation, then ScopeAudit.MeasureConfirmedTraffic) and the same verdicts:
        //   * ordinary op tiers  — FuzzCorpus.Case through OpRegistry.Invoke (this file);
        //   * masked-array tiers — NDMaskedArray operands through OpRegistry.ApplyMasked
        //                          (UndisposedIntermediateTests.Families.cs);
        //   * index tiers        — the indexer get/set over IndexOracleTests' bases (same file).
        // Every family measures its ERROR paths too (a NumPy-raising case must throw WITHOUT
        // stranding a buffer): the region swallows the expected exception and must still balance.
        // ---------------------------------------------------------------------------------

        /// <summary>
        ///     The one sweep of the process, shared by <see cref="Corpus_AllOps_LeaveNoUndisposedIntermediates"/>
        ///     and <see cref="LeakSurfaceCoverageTests"/> (which needs the measured op-key set). Lazy +
        ///     thread-safe so whichever test runs first pays for it and the other reuses it.
        /// </summary>
        internal static readonly Lazy<SweepResult> SharedSweep =
            new(() => RunSweep(includeOp: null), System.Threading.LazyThreadSafetyMode.ExecutionAndPublication);

        /// <summary>
        ///     Everything one sweep observed: verdict inputs (escape groups, bypass groups), the
        ///     per-family counts behind the non-vacuity floors, and the per-op-key MEASURED counts the
        ///     completeness gate cross-references against the inventory.
        /// </summary>
        /// <param name="OrdinaryMeasured">Success-path cases measured in the ordinary op tiers.</param>
        /// <param name="MaskedMeasured">Success-path cases measured in the masked-array tiers.</param>
        /// <param name="IndexMeasured">Success-path cases measured in the index tiers.</param>
        /// <param name="ErrorPathsMeasured">Error-path cases (NumPy raised) measured across all families.</param>
        /// <param name="GcInconclusive">Cases whose every attempt saw a GC (indistinguishable — never red).</param>
        /// <param name="ThrewSkipped">Success-path cases NumSharp threw on (value/throw divergences are
        /// FuzzCorpusTests' verdict; the op cannot be leak-measured there).</param>
        /// <param name="Files">Corpus files replayed.</param>
        /// <param name="Groups">Escape families keyed (op, layout, escaped-per-call).</param>
        /// <param name="Bypasses">Pool-bypass families keyed (op, layout).</param>
        /// <param name="MeasuredByOp">Success-path measured count per op key AND per derived coverage
        /// key (<c>rnd:&lt;dist&gt;</c>, <c>grnd:&lt;method&gt;</c>, <c>index.get</c>, <c>index.set</c>).</param>
        /// <param name="ErrorMeasuredByOp">Error-path measured count per op key.</param>
        /// <param name="ThrewByOp">Threw-skipped count per op key (diagnostic rollup).</param>
        /// <param name="InconclusiveIds">Op keys / surface ids with at least one SUCCESS-path measurement whose
        /// every attempt saw a GC. The completeness gate credits them like a measurement: the member ran (its
        /// warm invocation succeeded) and only the environment prevented a verdict — the same never-red policy
        /// <see cref="GcInconclusive"/> already applies to the leak verdict, so a busy host cannot turn the
        /// completeness gate red either.</param>
        /// <param name="ErrorInconclusiveIds">The error-path twin of <paramref name="InconclusiveIds"/> — kept
        /// apart because the corpus route credits SUCCESS paths only (an op whose every case raises has an
        /// unaudited success path), while the direct runners credit either.</param>
        /// <param name="DirectMeasured">Success-path DIRECT measurements — catalogue entries and property/field
        /// reads, keyed by surface id rather than a corpus op key (0 for a corpus sweep).</param>
        /// <param name="OverDisposals">Over-disposal families keyed (op, kind): the call disposed, released, under-counted
        /// or swapped an array it does not own (see <see cref="OwnershipLedger"/>); null for a runner that checks none.</param>
        /// <param name="Retentions">Retention families keyed by op: a counted reference to a caller's memory outlived the
        /// call (not an over-disposal; reported apart); null for a runner that checks none.</param>
        /// <param name="OwnershipCases">Cases (or entries) whose caller arrays were checked.</param>
        /// <param name="OwnershipRebases">Ownership checks whose dropped references could have been a finalizer's (a
        /// collection ran since the baseline): the ledger was drained and rebased, and the case's next check judged it.</param>
        internal sealed record SweepResult(
            long OrdinaryMeasured, long MaskedMeasured, long IndexMeasured, long ErrorPathsMeasured,
            long GcInconclusive, long ThrewSkipped, int Files,
            Dictionary<(string op, string layout, long escaped), (long count, string sampleId, string file)> Groups,
            Dictionary<(string op, string layout), (long count, string sampleId, string file, long sampleBytes)> Bypasses,
            Dictionary<string, long> MeasuredByOp,
            Dictionary<string, long> ErrorMeasuredByOp,
            Dictionary<string, long> ThrewByOp,
            IReadOnlySet<string> InconclusiveIds,
            IReadOnlySet<string> ErrorInconclusiveIds,
            long DirectMeasured = 0,
            Dictionary<(string op, OwnershipViolation kind), (long count, string sampleId, string file, string detail)> OverDisposals = null,
            Dictionary<string, (long count, string sampleId, string file, string detail)> Retentions = null,
            long OwnershipCases = 0,
            long OwnershipRebases = 0)
        {
            /// <summary>All success-path cases measured, across every family and the direct runners.</summary>
            public long Measured => OrdinaryMeasured + MaskedMeasured + IndexMeasured + DirectMeasured;
        }

        /// <summary>
        ///     Mutable tallies one sweep accumulates while replaying the three families — one object
        ///     instead of a dozen ref parameters threaded through every family replay.
        /// </summary>
        private sealed class SweepAccumulator
        {
            /// <summary>Success-path measured counts per family.</summary>
            public long Ordinary, Masked, Index;

            /// <summary>Success-path direct measurements (catalogue entries, property/field reads).</summary>
            public long Direct;

            /// <summary>Error-path cases measured (all families).</summary>
            public long ErrorPaths;

            /// <summary>Cases whose every measurement attempt saw a GC.</summary>
            public long GcInconclusive;

            /// <summary>Success-path cases NumSharp threw on (not leak-measurable there).</summary>
            public long ThrewSkipped;

            /// <summary>Escape families: (op, layout, escaped) → (count, sample id, file).</summary>
            public readonly Dictionary<(string op, string layout, long escaped), (long count, string sampleId, string file)> Groups = new();

            /// <summary>Bypass families: (op, layout) → (count, sample id, file, sample bytes).</summary>
            public readonly Dictionary<(string op, string layout), (long count, string sampleId, string file, long sampleBytes)> Bypasses = new();

            /// <summary>Success-path measured count per op key / derived coverage key.</summary>
            public readonly Dictionary<string, long> MeasuredByOp = new(StringComparer.Ordinal);

            /// <summary>Error-path measured count per op key.</summary>
            public readonly Dictionary<string, long> ErrorMeasuredByOp = new(StringComparer.Ordinal);

            /// <summary>Threw-skipped count per op key.</summary>
            public readonly Dictionary<string, long> ThrewByOp = new(StringComparer.Ordinal);

            /// <summary>Ids with a GC-inconclusive SUCCESS-path measurement (see <see cref="SweepResult.InconclusiveIds"/>).</summary>
            public readonly HashSet<string> InconclusiveIds = new(StringComparer.Ordinal);

            /// <summary>Ids with a GC-inconclusive ERROR-path measurement (see <see cref="SweepResult.ErrorInconclusiveIds"/>).</summary>
            public readonly HashSet<string> ErrorInconclusiveIds = new(StringComparer.Ordinal);

            /// <summary>Total measurements (success + error), for the periodic hygiene quiesce.</summary>
            private long _measurements;

            /// <summary>Over-disposal families: (op, kind) → (count, first case id, its file, the first finding).</summary>
            public readonly Dictionary<(string op, OwnershipViolation kind), (long count, string sampleId, string file, string detail)> OverDisposals = new();

            /// <summary>Retention families: op → (count, first case id, its file, the first finding).</summary>
            public readonly Dictionary<string, (long count, string sampleId, string file, string detail)> Retentions = new(StringComparer.Ordinal);

            /// <summary>Distinct cases whose caller arrays were checked.</summary>
            public long OwnershipCases;

            /// <summary>Checks whose only findings were dropped references while a collection had run since the baseline:
            ///     the ledger was drained and rebased instead of reporting them (see
            ///     <see cref="OwnershipLedger.DropMayBeFinalization"/>). Printed with the verdict, never judged.</summary>
            public long OwnershipRebases;

            /// <summary>The case the last ownership check belonged to (one case is checked after several regions).</summary>
            private string _ownershipCase;

            /// <summary>Whether the current case already recorded a retention (each case counts once per family).</summary>
            private bool _ownershipRetainedRecorded;

            /// <summary>
            ///     Checks a case's caller arrays — and the process-wide shared arrays (<see cref="SharedArrays"/>) — after one
            ///     region of the case ran, and records what it finds.
            /// </summary>
            /// <param name="op">The case's op key or the entry's surface id (the family key).</param>
            /// <param name="ledger">The case's snapshot of the arrays it does not own.</param>
            /// <param name="sampleId">The case id (the first one of a family is kept as its sample).</param>
            /// <param name="file">The corpus file, or the runner's name.</param>
            /// <param name="stage">The region that just ran (<c>warm</c>, <c>measured</c>, <c>error path</c>, …), part of the
            ///     report.</param>
            /// <returns>
            ///     True when an over-disposal was found. The caller must then stop replaying the case: its arrays may already
            ///     be back in the pool, and a further run would read or write memory another allocation now owns.
            /// </returns>
            /// <exception cref="InvalidOperationException">The ARC probe cannot read a slice (see <see cref="ArcProbe.Read"/>).</exception>
            /// <remarks>
            ///     Runs OUTSIDE every measured window: a clean check allocates nothing, but a finding builds strings, and a
            ///     collection inside a window would make that window's leak measurement inconclusive.
            /// </remarks>
            public bool CheckOwnership(string op, OwnershipLedger ledger, string sampleId, string file, string stage)
            {
                bool firstCheckOfCase = !string.Equals(sampleId, _ownershipCase, StringComparison.Ordinal);
                if (firstCheckOfCase)
                {
                    _ownershipCase = sampleId;
                    _ownershipRetainedRecorded = false;
                    OwnershipCases++;
                }

                // The pool scan walks every bucket, so it runs once per case: on its first check, right after the warm run
                // (a call that parked a caller's memory in the pool has done so by then).
                OwnershipFinding overDisposal = null, retained = null;
                bool onlyDroppedReferences = true;
                foreach (var f in ledger.Check(scanPool: firstCheckOfCase))
                {
                    if (f.IsOverDisposal)
                    {
                        overDisposal ??= f;
                        onlyDroppedReferences &= f.Kind == OwnershipViolation.ReferenceDropped;
                    }
                    else
                    {
                        retained ??= f;
                    }
                }

                // A dropped reference is the one finding a FINALIZER can fake: an undisposed view an earlier case left of
                // the same memory (a shared fixture's) abandons its reference when a collection finalizes it, possibly
                // inside this case's region. When a collection ran since the baseline, drain everything and judge the
                // case's next check against the drained baseline instead: a real under-count recurs on every execution.
                // Disposed / released / swapped / pooled memory is never a finalizer's doing, so those stay findings.
                if (overDisposal is not null && onlyDroppedReferences && ledger.DropMayBeFinalization)
                {
                    ledger.DrainAndRebase();
                    OwnershipRebases++;
                    overDisposal = null;
                    retained = null;   // judged against the old baseline; the next check judges retention afresh
                }

                // The shared arrays: only their over-disposals count (a transient extra reference to one, an op's view of
                // np.ma.nomask awaiting disposal, is ordinary). A damaged shared array stays damaged, so after one finding
                // the shared snapshot is re-taken: the cases after this one are judged on what THEY do.
                var shared = SharedArrays.CheckOverDisposal();
                if (shared is not null)
                {
                    overDisposal ??= shared;
                    SharedArrays.Rebase();
                }

                if (overDisposal is not null)
                {
                    var key = (op, overDisposal.Kind);
                    string detail = $"[{stage}] {overDisposal}";
                    OverDisposals[key] = OverDisposals.TryGetValue(key, out var g)
                        ? (g.count + 1, g.sampleId, g.file, g.detail)
                        : (1, sampleId, file, detail);
                    return true;
                }

                if (retained is not null && !_ownershipRetainedRecorded)
                {
                    _ownershipRetainedRecorded = true;
                    string detail = $"[{stage}] {retained}";
                    Retentions[op] = Retentions.TryGetValue(op, out var g)
                        ? (g.count + 1, g.sampleId, g.file, g.detail)
                        : (1, sampleId, file, detail);
                }
                return false;
            }

            /// <summary>Records one threw-skipped success-path case.</summary>
            /// <param name="op">The case's op key.</param>
            public void Threw(string op)
            {
                ThrewSkipped++;
                ThrewByOp[op] = ThrewByOp.GetValueOrDefault(op) + 1;
            }

            /// <summary>
            ///     Records a measurement whose every attempt saw a GC — indistinguishable, so never a leak
            ///     verdict — AND remembers which id it was, so the completeness gate can tell a member that
            ///     RAN but could not be judged (credited, like the verdict's never-red rule) from one that
            ///     never ran at all (uncovered). The single recording point for every family and runner.
            /// </summary>
            /// <param name="id">The case's op key or the entry's surface id; null records the count only.</param>
            /// <param name="errorPath">True for an error-path measurement (kept apart: the corpus route
            /// credits success paths only).</param>
            public void Inconclusive(string id, bool errorPath)
            {
                GcInconclusive++;
                if (id != null)
                    (errorPath ? ErrorInconclusiveIds : InconclusiveIds).Add(id);
            }

            /// <summary>Freezes the tallies into the immutable verdict input every gate consumes.</summary>
            /// <param name="files">How many corpus files (or 0 for a direct runner) were replayed.</param>
            /// <returns>The sweep result; it shares this accumulator's collections, so record nothing after.</returns>
            public SweepResult ToResult(int files)
                => new(Ordinary, Masked, Index, ErrorPaths, GcInconclusive, ThrewSkipped, files,
                       Groups, Bypasses, MeasuredByOp, ErrorMeasuredByOp, ThrewByOp,
                       InconclusiveIds, ErrorInconclusiveIds, Direct, OverDisposals, Retentions, OwnershipCases,
                       OwnershipRebases);

            /// <summary>
            ///     Records a confirmed measurement and classifies it: a non-zero balance joins an
            ///     escape group; a zero balance with zero takes and a fresh result joins a bypass group.
            /// </summary>
            /// <param name="op">The op key (the escape/bypass family key and the coverage key).</param>
            /// <param name="coverageKey">An additional derived coverage key (rnd/grnd/index), or null.</param>
            /// <param name="layout">The case's layout label (families multiply by layout).</param>
            /// <param name="traffic">The confirmed traffic.</param>
            /// <param name="freshBytes">Fresh (non-view, non-scalar-slot) result bytes, for the bypass verdict.</param>
            /// <param name="errorPath">True when the case is an error path (NumPy raised).</param>
            /// <param name="sampleId">The case id, kept for the first member of each family.</param>
            /// <param name="file">The corpus file, kept with the sample id.</param>
            /// <param name="family">The escape / bypass family label when it must be finer than <paramref name="op"/>:
            ///     the array-object oracle's vehicle keys (<c>viewflags</c> / <c>outflags</c> / <c>shapearg</c>)
            ///     multiplex every API they gate through one op key, so their families are labelled
            ///     <c>op:fn</c> (<see cref="FamilyOp"/>) — a leak is then pinned to ONE API, and a
            ///     <see cref="KnownEscapes"/> entry cannot excuse a future leak in another. Null keeps
            ///     <paramref name="op"/>; the coverage tallies always use <paramref name="op"/>.</param>
            public void Record(string op, string coverageKey, string layout, ScopeAudit.Traffic traffic,
                               long freshBytes, bool errorPath, string sampleId, string file, string family = null)
            {
                string familyOp = family ?? op;
                if (errorPath)
                {
                    ErrorPaths++;
                    ErrorMeasuredByOp[op] = ErrorMeasuredByOp.GetValueOrDefault(op) + 1;
                    layout += " [error path]";
                }
                else
                {
                    MeasuredByOp[op] = MeasuredByOp.GetValueOrDefault(op) + 1;
                    if (coverageKey != null)
                        MeasuredByOp[coverageKey] = MeasuredByOp.GetValueOrDefault(coverageKey) + 1;
                }

                // Hygiene: bound the backlog any leak-in-progress builds up across a long sweep. Young
                // collection only (ScopeAudit.Quiesce): the backlog is escaped wrappers allocated
                // moments ago, and a FULL settle here marked the whole corpus-laden heap every time.
                if (++_measurements % 1024 == 0)
                    ScopeAudit.Quiesce();

                long escaped = traffic.Escaped;
                if (escaped != 0)
                {
                    var key = (familyOp, layout, escaped);
                    Groups[key] = Groups.TryGetValue(key, out var g)
                        ? (g.count + 1, g.sampleId, g.file)
                        : (1, sampleId, file);
                }
                else if (traffic.Takes == 0 && freshBytes > 0)
                {
                    // FULL POOL BYPASS: the op handed back a fresh result (not a view of any
                    // operand, larger than a scalar-pool slot) yet the bucketed pool saw
                    // ZERO traffic — the buffer was allocated AND freed outside it, paying a
                    // cold NativeMemory alloc + first-touch faults on every call with no
                    // warm reuse (the allocator tax the pool exists to remove).
                    var key = (familyOp, layout);
                    Bypasses[key] = Bypasses.TryGetValue(key, out var b)
                        ? (b.count + 1, b.sampleId, b.file, b.sampleBytes)
                        : (1, sampleId, file, freshBytes);
                }
            }
        }

        /// <summary>
        ///     Replays every corpus family and returns the combined observations. See the section
        ///     comment above for the families and the shared protocol.
        /// </summary>
        /// <param name="includeOp">Optional op-key filter for a focused re-sweep (null = everything).</param>
        /// <returns>The sweep's observations.</returns>
        private static SweepResult RunSweep(Func<string, bool> includeOp)
        {
            var corpusDir = Path.Combine(AppContext.BaseDirectory, "Fuzz", "corpus");
            var files = Directory.GetFiles(corpusDir, "*.jsonl")
                .Select(Path.GetFileName)
                .Where(f => !f.EndsWith(".host.jsonl", StringComparison.Ordinal)) // host pins: not case files
                .OrderBy(f => f, StringComparer.Ordinal)
                .ToArray();
            Assert.IsTrue(files.Length >= 80, $"only {files.Length} corpus files found — corpus copy regression?");

            var acc = new SweepAccumulator();
            ScopeAudit.Settle();   // drain finalizer backlog left by earlier (undisposing) test classes

            foreach (var file in files)
            {
                if (file.StartsWith("index_", StringComparison.Ordinal))
                    SweepIndexFile(file, includeOp, acc);          // index oracle: its own case schema (IndexOracleTests)
                else if (file.StartsWith("ma_", StringComparison.Ordinal))
                    SweepMaskedFile(file, includeOp, acc);         // masked-array oracle: NDMaskedArray operands + ApplyMasked
                else
                    SweepOrdinaryFile(file, includeOp, acc);
            }

            return acc.ToResult(files.Length);
        }

        /// <summary>
        ///     The derived coverage key a stream case contributes besides its op key: the random
        ///     tiers multiplex MANY public samplers through one op key (<c>rnd</c> carries the
        ///     <c>NumPyRandom</c> method in <c>params.dist</c>, <c>grnd</c> the <c>Generator</c> method in
        ///     <c>params.method</c>), so the completeness gate needs the sampler, not just the key.
        /// </summary>
        /// <param name="c">The corpus case.</param>
        /// <returns><c>rnd:&lt;dist&gt;</c> / <c>grnd:&lt;method&gt;</c> / <c>random_api:&lt;Owner.member&gt;</c> (the
        ///     random-API tier's NumPy-level member, e.g. <c>random_api:RandomState.poisson</c>), or null for every other
        ///     op.</returns>
        private static string CoverageKey(FuzzCorpus.Case c)
        {
            if (c.Params == null)
                return null;
            if (c.Op == "rnd" && c.Params.TryGetValue("dist", out var dist))
                return "rnd:" + dist.GetString();
            if (c.Op == "grnd" && c.Params.TryGetValue("method", out var method))
                return "grnd:" + method.GetString();
            if (c.Op == "random_api" && c.Params.TryGetValue("member", out var member))
                return "random_api:" + member.GetString();
            return null;
        }

        /// <summary>
        ///     The escape-family label of an ordinary case: <c>op:fn</c> for the array-object oracle's vehicle keys
        ///     (<c>viewflags</c>, <c>outflags</c>, <c>shapearg</c> — one op key for every API they gate, the API in
        ///     <c>params.fn</c>), the op key itself for every other op.
        /// </summary>
        /// <param name="c">The corpus case.</param>
        /// <returns>The family label the sweep groups escapes and bypasses by.</returns>
        /// <remarks>Without it a leak in <c>np.eye</c> and one in <c>np.ascontiguousarray</c> would share the family
        ///     <c>viewflags</c>, and a <see cref="KnownEscapes"/> entry for one would excuse the other.</remarks>
        private static string FamilyOp(FuzzCorpus.Case c)
            => c.Op is "viewflags" or "outflags" or "shapearg"
               && c.Params != null && c.Params.TryGetValue("fn", out var fn)
                ? c.Op + ":" + fn.GetString()
                : c.Op;

        /// <summary>
        ///     Replays one ORDINARY op tier (the <see cref="FuzzCorpus.Case"/> schema through
        ///     <see cref="OpRegistry"/>): success paths with the freshness/bypass inspection, error
        ///     paths (NumPy raised) with the exception swallowed inside the measured region.
        /// </summary>
        /// <param name="file">The corpus file name.</param>
        /// <param name="includeOp">Optional op-key filter.</param>
        /// <param name="acc">The sweep's tallies.</param>
        private static void SweepOrdinaryFile(string file, Func<string, bool> includeOp, SweepAccumulator acc)
        {
            // Streamed (see CorpusFile): one parsed case alive at a time instead of the whole tier's list, whose
            // promotion through the GC generations was most of this sweep's managed cost.
            using var corpus = FuzzCorpus.Open(file);
            foreach (var c in corpus)
            {
                if (includeOp != null && !includeOp(c.Op))
                    continue;

                var operands = new NumSharp.NDArray[c.Operands.Length];
                var ranges = new List<(ulong lo, ulong hi)>(c.Operands.Length);
                try
                {
                    for (int i = 0; i < operands.Length; i++)
                    {
                        operands[i] = FuzzCorpus.Reconstruct(c.Operands[i]);
                        // The operand's whole base-buffer byte range, for result-freshness checks:
                        // a result whose data pointer lands inside any of these is a VIEW, not a
                        // fresh allocation. The range starts at the BASE BUFFER itself — a corpus
                        // operand is an Alias of its reconstructed base storage, whose Storage.Address
                        // is that base (the view's element offset lives in its Shape), so the range
                        // must not be shifted back by the offset (it once was: `Address - Offset*isz`
                        // placed a contiguous slice in the operand's last `offset` elements outside
                        // the range — a latent false bypass — and the bytes just below the base inside
                        // it — a latent masked one).
                        var o = c.Operands[i];
                        if (operands[i].size > 0 && o.BufferSize > 0)
                        {
                            int isz = FuzzCorpus.DtypeToTC(o.Dtype).SizeOf();
                            ulong lo = BaseAddr(operands[i]);
                            ranges.Add((lo, lo + (ulong)(o.BufferSize * isz)));
                        }
                    }
                }
                catch
                {
                    acc.Threw(c.Op);
                    DisposeOperands(operands);
                    continue;
                }

                if (c.Alias && operands.Length == 1)
                    operands = new[] { operands[0], operands[0] };

                // The arrays this call does not own: every operand. Checked after each region (OwnershipLedger: the
                // pool balance cannot see an op disposing them, because the warm run absorbs it).
                var ledger = OwnershipLedger.OfPositional(operands);

                try
                {
                    if (c.Expects_Throw)
                    {
                        // ERROR PATH: NumPy raised here and NumSharp must too — THAT verdict belongs to
                        // FuzzCorpusTests.CheckError. What this gate owns is that the throw strands
                        // nothing: every buffer the op took before raising must be back in the pool
                        // when the exception leaves it. The region swallows the exception (and disposes
                        // a result, should NumSharp diverge and return one) so it is re-executable.
                        void ErrorRegion()
                        {
                            try
                            {
                                DisposeResult(Invoke(c, operands), operands);
                            }
                            catch
                            {
                                // expected: the case is a NumPy error path
                            }
                        }

                        ErrorRegion();   // warm: exception machinery + any one-time validation caches
                        // A raising op must not have disposed its operands on the way out either; a damaged operand
                        // ends the case (another run would read memory the pool may already have handed out).
                        if (acc.CheckOwnership(c.Op, ledger, c.Id, file, "error path"))
                            continue;
                        var errTraffic = ScopeAudit.MeasureConfirmedTraffic(ErrorRegion);
                        acc.CheckOwnership(c.Op, ledger, c.Id, file, "error path, measured");
                        if (errTraffic == null)
                        {
                            acc.Inconclusive(c.Op, errorPath: true);
                            continue;
                        }
                        acc.Record(c.Op, null, c.Layout ?? "?", errTraffic.Value, 0, errorPath: true, c.Id, file,
                                   FamilyOp(c));
                        continue;
                    }

                    // Warm invocation, un-measured: absorbs one-time retained allocations
                    // (FFT plan/twiddle caches, emitted-kernel warmup) that would otherwise
                    // read as escapes on the first use of an (op, size).
                    try
                    {
                        DisposeResult(Invoke(c, operands), operands);
                    }
                    catch
                    {
                        acc.Threw(c.Op);   // value/throw divergences are FuzzCorpusTests' verdict, not ours
                        acc.CheckOwnership(c.Op, ledger, c.Id, file, "threw");
                        continue;
                    }

                    // The warm run is where an over-disposal shows: the measured runs below would replay over the
                    // damaged operands (and balance the pool regardless), so a finding ends the case here.
                    if (acc.CheckOwnership(c.Op, ledger, c.Id, file, "warm"))
                        continue;

                    // SCREEN, then CONFIRM (ScopeAudit.MeasureConfirmedTraffic). The sweep may run over a
                    // library with leaks, so escaped buffers accumulate; pacing/natural GCs collect them
                    // and the finalizer thread drains RETURNS asynchronously across later regions —
                    // invisible to GC-count detection (a drain is not a collection) and capable of huge
                    // spurious negatives / masked positives. A non-zero screen is therefore re-measured
                    // in an exact window (ScopeAudit.MeasureExactTraffic): with the queue drained when it
                    // opens and no collection inside it, that verdict is trustworthy. (The bypass verdict needs no confirm: drain
                    // interference adds RETURNS, which makes escaped negative and routes through the
                    // confirm path; takes==0 && escaped==0 implies returns==0 — arithmetically drain-free.)
                    long freshBytes = 0;
                    void Region()
                    {
                        freshBytes = 0;   // re-executed on retry — recompute, don't accumulate
                        object res = Invoke(c, operands);
                        freshBytes = FreshResultBytes(res, operands, ranges);
                        DisposeResult(res, operands);
                    }
                    var traffic = ScopeAudit.MeasureConfirmedTraffic(Region);
                    // A finding that only the second or later run shows (an op whose damage depends on the state its
                    // first run left) is still recorded; the case is complete after this either way.
                    acc.CheckOwnership(c.Op, ledger, c.Id, file, "measured");
                    if (traffic == null)
                    {
                        // A GC landed inside every attempt — indistinguishable, never red. Recorded under the
                        // op AND its derived coverage key, the keys the completeness gate credits.
                        acc.Inconclusive(c.Op, errorPath: false);
                        acc.InconclusiveIds.Add(CoverageKey(c) ?? c.Op);
                        continue;
                    }

                    acc.Ordinary++;
                    acc.Record(c.Op, CoverageKey(c), c.Layout ?? "?", traffic.Value, freshBytes, errorPath: false, c.Id, file,
                               FamilyOp(c));
                }
                finally
                {
                    DisposeOperands(operands);
                }
            }
        }

        /// <summary>Layout multiplies families, but a leak is a property of an op's code path —
        /// the op-level view is the actionable inventory.</summary>
        private static void PrintPerOpRollup(
            Dictionary<(string op, string layout, long escaped), (long count, string sampleId, string file)> groups)
        {
            if (groups.Count == 0)
                return;
            Console.WriteLine("[scope-audit] escapes by op:\n  " + string.Join("\n  ",
                groups.GroupBy(g => g.Key.op)
                      .OrderByDescending(g => g.Sum(x => x.Value.count))
                      .Select(g => $"{g.Key}: {g.Sum(x => x.Value.count)} cases / {g.Count()} families / " +
                                   $"escaped {g.Min(x => x.Key.escaped)}..{g.Max(x => x.Key.escaped)}")));
        }

        private static void PrintBypassRollup(
            Dictionary<(string op, string layout), (long count, string sampleId, string file, long sampleBytes)> bypasses)
        {
            if (bypasses.Count == 0)
                return;
            Console.WriteLine("[scope-audit] pool bypasses by op:\n  " + string.Join("\n  ",
                bypasses.GroupBy(g => g.Key.op)
                        .OrderByDescending(g => g.Sum(x => x.Value.count))
                        .Select(g => $"{g.Key}: {g.Sum(x => x.Value.count)} cases / {g.Count()} families / " +
                                     $"e.g. {g.First().Value.sampleBytes} B fresh result")));
        }

        /// <summary>
        ///     Prints which op keys had success-path cases NumSharp THREW on — cases the sweep could
        ///     not leak-measure. Diagnostic only (the known ones are backend-only LAPACK ops, measured
        ///     by <see cref="Corpus_BackendOps_LeaveNoUndisposedIntermediates"/>, and the documented
        ///     MisalignedRegistry throw cells); <see cref="LeakSurfaceCoverageTests"/> is what fails
        ///     when an API ends up with NO measured case anywhere.
        /// </summary>
        /// <param name="threwByOp">Threw-skipped count per op key.</param>
        private static void PrintThrewRollup(Dictionary<string, long> threwByOp)
        {
            if (threwByOp.Count == 0)
                return;
            Console.WriteLine("[scope-audit] success-path cases skipped because NumSharp threw (not leak-measurable there):\n  " +
                              string.Join("\n  ", threwByOp.OrderByDescending(k => k.Value).ThenBy(k => k.Key, StringComparer.Ordinal)
                                                           .Select(k => $"{k.Key}: {k.Value}")));
        }

        // ---------------------------------------------------------------------------------
        // Result-freshness inspection (the pool-bypass side).
        // ---------------------------------------------------------------------------------

        /// <summary>
        ///     Total bytes of result arrays that are FRESH allocations: not an operand instance,
        ///     not a view into any operand's base buffer (data pointer inside its byte range), and
        ///     larger than a scalar-pool slot (<see cref="ScalarSlotBytes"/> — 0-d/tiny results
        ///     ride the separate StackedMemoryPool, which these counters cannot see and which IS
        ///     a pool). Fresh bytes with zero bucketed-pool takes = the full-bypass signature.
        /// </summary>
        private static long FreshResultBytes(object result, NumSharp.NDArray[] operands,
                                             List<(ulong lo, ulong hi)> operandRanges)
        {
            switch (result)
            {
                case null:
                    return 0;
                case NumSharp.NDArray nd:
                    return FreshBytesOf(nd, operands, operandRanges);
                case NumSharp.NDArray[] tuple:
                {
                    long total = 0;
                    var seen = new HashSet<object>(ReferenceEqualityComparer.Instance);
                    foreach (var slot in tuple)
                        if (slot is not null && seen.Add(slot))
                            total += FreshBytesOf(slot, operands, operandRanges);
                    return total;
                }
                default:
                    return 0;
            }
        }

        /// <summary>StackedMemoryPool.SingleSize — the max dtype width (Complex/Decimal, 16 B).</summary>
        private const int ScalarSlotBytes = 16;

        private static long FreshBytesOf(NumSharp.NDArray nd, NumSharp.NDArray[] operands,
                                         List<(ulong lo, ulong hi)> operandRanges)
        {
            foreach (var op in operands)
                if (ReferenceEquals(op, nd))
                    return 0;
            // The element size from the array itself (a fixed-width string's width is its descriptor's).
            long bytes = nd.size * nd.dtypesize;
            if (bytes <= ScalarSlotBytes)
                return 0;
            ulong a = Addr(nd);
            foreach (var (lo, hi) in operandRanges)
                if (a >= lo && a < hi)
                    return 0;   // a view into an operand's buffer — took nothing
            return bytes;
        }

        /// <summary>The array's data pointer as the freshness check compares it (<c>Storage.Address</c>:
        /// the base for an Alias-built view, the first element for a re-seated contiguous slice).</summary>
        /// <param name="nd">The array.</param>
        /// <returns>The address as an unsigned integer.</returns>
        private static unsafe ulong Addr(NumSharp.NDArray nd) => (ulong)(byte*)nd.Address;

        /// <summary>
        ///     The start of the BASE BUFFER an array's storage aliases (its internal slice's address) —
        ///     the lower bound of the operand byte range a view result must fall inside. Independent of
        ///     how the view was built (Alias keeps the base in <c>Storage.Address</c> and the offset in
        ///     the Shape; slicing re-seats <c>Storage.Address</c>), which is why it is read from the
        ///     slice rather than derived from <see cref="Addr"/>.
        /// </summary>
        /// <param name="nd">A non-empty array.</param>
        /// <returns>The base-buffer address as an unsigned integer.</returns>
        private static unsafe ulong BaseAddr(NumSharp.NDArray nd) => (ulong)(byte*)nd.Storage.InternalArray.Address;

        // ---------------------------------------------------------------------------------
        // Plumbing.
        // ---------------------------------------------------------------------------------

        /// <summary>
        ///     Runs one ordinary-schema case the way its replay test does, so the sweep measures exactly the code path the
        ///     oracle verifies.
        /// </summary>
        /// <param name="c">The corpus case.</param>
        /// <param name="operands">Its reconstructed operands.</param>
        /// <returns>The op's result (an NDArray, a tuple of them, a scalar, text, or a random-API object result).</returns>
        /// <remarks>
        ///     The random-API tier (<c>random_api*.jsonl</c>) names an exact C# overload per case and is replayed by its own
        ///     reflective harness, not by <see cref="OpRegistry"/>; routing it anywhere else would count every one of its
        ///     success paths as "threw" and leave the random world's overloads leak-unaudited.
        /// </remarks>
        private static object Invoke(FuzzCorpus.Case c, NumSharp.NDArray[] operands)
            => c.Op switch
            {
                "grnd" => OpRegistry.GeneratorDraw(c.Params, operands),
                "random_api" => RandomApi.RandomApiHarness.Run(c.Params, operands).Result,
                _ => OpRegistry.Invoke(c.Expected.KindOrArray, c.Op, c.Params, operands),
            };

        /// <summary>
        ///     Dispose every distinct NDArray in an op result exactly once — EXCEPT any that IS an
        ///     operand instance (asanyarray-style same-reference returns; the operand pass owns
        ///     those). Views of operands dispose safely (ARC: the base keeps the buffer alive, so
        ///     no return is counted — correct, a view took nothing). Text/dtype results carry
        ///     nothing disposable.
        /// </summary>
        private static void DisposeResult(object result, NumSharp.NDArray[] operands)
        {
            switch (result)
            {
                case null:
                    return;
                case NumSharp.NDArray nd:
                    DisposeUnlessOperand(nd, operands);
                    return;
                case NumSharp.NDArray[] tuple:
                    var seen = new HashSet<object>(ReferenceEqualityComparer.Instance);
                    foreach (var slot in tuple)
                        if (slot is not null && seen.Add(slot))
                            DisposeUnlessOperand(slot, operands);
                    return;
                default:
                    return;   // string (text kind) / NPTypeCode (dtype kind)
            }
        }

        /// <summary>
        ///     Disposes a result array unless the call does not own it: an operand handed back as the result, or a
        ///     process-wide shared array (a numpy.polynomial module constant read AS the result).
        /// </summary>
        /// <param name="nd">A result array.</param>
        /// <param name="operands">The case's operands.</param>
        /// <remarks>Disposing a shared array here was a harness over-disposal the ownership gate found
        ///     (<c>polynomial.polydomain</c> and its 23 siblings: the sweep disposed the module constant it read).</remarks>
        private static void DisposeUnlessOperand(NumSharp.NDArray nd, NumSharp.NDArray[] operands)
        {
            foreach (var op in operands)
                if (ReferenceEquals(op, nd))
                    return;
            if (SharedArrays.Contains(nd))
                return;
            nd.Dispose();
        }

        private static void DisposeOperands(NumSharp.NDArray[] operands)
        {
            var seen = new HashSet<object>(ReferenceEqualityComparer.Instance);   // Alias cases repeat a reference
            foreach (var op in operands)
                if (op is not null && seen.Add(op))
                    op.Dispose();
        }
    }
}
