# NumPy Differential Fuzzer (Plan A)

Proves every NDIter-backed operation produces **bit-identical** output to NumPy 2.5.4 across the
full input space — caught systematically, not by hand-picked cases. The motivating failure (the
cast saturate-vs-wrap bug, latent in `where`/`copyto`/`concatenate`) must be impossible to ship again.

### Complex tangent on Linux x64

NumPy 2.5.4 uses glibc `ctan` on Linux x64. Its rounding, signed zero and NaN signs differ from the
Windows references in `specials`, `matrix_operand`, `relayout` and `random_smoke`. For the ten complex128
`tan` cases in those tiers the Linux replay reads the [Linux reference bytes](ctan.linux-x64.json).
The operand, class, shape, dtype and bit comparator are unchanged. A missing case ID fails the replay.

After regenerating those tiers, run `python test/oracle/gen_ctan_linux.py` on Linux x64 with glibc and
the repository's pinned NumPy. This replays the original buffer, offset and strides, including matrix
operands. The [two-host comparison](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/journey5-project-d/ctan-hosts.csv) records the
input and reference hashes for the current fixtures.

### Current measured snapshot (`journey3`, 2026-08-22)

- **116,339 committed JSONL rows / 64 files**: 103,208 ordinary op cases, 12,426 advanced-index
  cases, 703 independent Decimal cases, and two host-pin metadata rows. Char contributes 5,506
  proxy rows across 20 files.
- **363 distinct corpus op keys**. `OracleSurfaceCoverageTests` inventories the public surface
  mechanically (`np` 321 · `np.linalg` 31 · `np.fft` 18 · `np.random` 48) and makes an
  unclassified new API fail `FuzzMatrix`.
- The journey3 receipt inventories **186 touched public callables and requires 186/186 direct
  corpus keys**. The operation-strength gate additionally requires every ordinary op key to have
  at least four non-duplicate-axis cases; advanced indexing keeps explicit 2,000/100/10/10,000
  corpus floors.
- New completeness tiers: `creation.jsonl` (302 deterministic creators), `conversion.jsonl`
  (1,078 value/error/artifact cases), and `multioutput.jsonl` (64 full-tuple/arity cases). The older claim
  that creation and tuple results do not fit the corpus is no longer true.
- Managed/OpenBLAS variation: `BlasBackendDelta` finds 1,775 affected ordinary cases, deduplicates
  1,747 identical managed/backend outcomes, and byte-checks the 28 real backend changes against
  NumPy on the pinned host. Dedup includes threw/result state, dtype, shape, and bytes.
- Full gate: **85/85 green on net8.0 and net10.0**.

## How it works

NumPy is the oracle. Python (`test/oracle/`) generates a **committed, bytes-exact corpus**; the C# harness
**replays the operand bytes** and compares the results bit for bit. The portable replay requires only .NET.

```
test/oracle/                         corpus generators (NumPy 2.5.4, numpy-version.txt)
  layout_catalog.py                  the layout builders (single-array, pairwise, where-triple)
  gen_oracle.py                      deterministic matrices (astype/binary/comparison/unary/reduce/where/place);
                                     per-mode dtype axes widened to ALL_DTYPES; Char WOVEN into every tier
                                     via the uint16 proxy (char_tier) — relabelled uint16->char, bytes intact
  gen_nan_oracle.py                  STANDALONE NaN-parity oracle -> nan.jsonl (complex-unary NaN sign
                                     BIT-EXACT vs NumPy; float widths value-NaN). Owns its own numbering.
  gen_decimal_oracle.cs              INDEPENDENT C# oracle for Decimal (no NumPy analog): naive scalar
                                     System.Decimal math -> decimal_{unary,binary,reduce,scan,power,
                                     varstd,matmul,astype,stat,where,sort,manip}.jsonl (12 tiers, 703 cases)
  fuzz_random.py                     seeded random fuzzer (13 dtypes × unary/binary/comparison/where/
                                     flat-reduce/astype kinds; NumSharp-producible layouts)
  gen_random_oracle.py               the random-API oracle: every overload of the random world by exact C#
                                     signature -> random_api{,_host,_mvn,_lp64}.jsonl, against the inventory
                                     random_surface.json; writes random_numpy_signatures.json (see "The
                                     random-API oracle" below)
test/NumSharp.Tests.Oracle/Fuzz/
  FuzzCorpus.cs                      reconstructs EXACT NDArray views from (dtype,shape,strides,offset,bytes)
  CorpusFile.cs                      one tier as pooled UTF-8: case count up front, cases parsed ONE AT A TIME
                                     (replays stream it — holding a tier's parsed list cost more in GC promotion
                                     than the parse itself)
  CorpusSurvey.cs                    header-only Utf8JsonReader scan of the whole corpus, built once per process
                                     and shared by the coverage gates (surface/strength/journey3/applicability),
                                     which used to parse all ~170 MB eight times; CorpusSurveyTests pins it to
                                     the full parser
  BitDiff.cs                         bit-exact compare; NaN tokenized (payload/sign non-contractual) EXCEPT
                                     the complex-unary ops, whose NaN sign IS contractual and is raw-byte
                                     compared (Compare nanBitExact + DiffHasSignFlip), the nan_order cases
                                     (params.nan_bits, x86 X86_V3 hosts), and the float16
                                     max/min/nanmax/nanmin selections (raw bytes, any diff hard — see the
                                     half_minmax section); Decimal by canonical VALUE (scale-insensitive
                                     1.0m == 1.00m); ULP helpers (documented near-misses)
  OpRegistry.cs                      op-name -> NumSharp call
  MisalignedRegistry.cs              the explicit, documented set of intended/known divergences
  Shrinker.cs                        minimizes a failing element-wise case to a 1-element repro
  FuzzCorpusTests.cs                 one [FuzzMatrix] test per corpus file
  corpus/*.jsonl                     committed, copied to test output
```

A divergence is one of: **bit-exact** (passes), a **documented difference** in `MisalignedRegistry`
(excused + logged, never silent), or a **failure** (any unknown divergence — the gate is red).

### OpenBLAS Oracle on Windows x64

The `interop-test` Windows job replays the native byte-parity tiers and the backend ownership checks
on .NET 8 and .NET 10. It loads OpenBLAS directly from the NumPy parity environment's `numpy.libs`
directory and verifies the DLL against the manifest. The pinned Haswell kernel requires an AVX2/FMA-capable
CPU. A selected test that is missing or skipped fails the job.

To run the same check locally, install Python 3.12, the .NET SDK selected by `global.json`,
and the .NET 8 and .NET 10 runtimes. Run these commands from the repository root.

```powershell
$parityPython = python test/NumSharp.Tests.Interop/python-envs/make_env.py parity
& $parityPython test/oracle/run_openblas_oracle.py
```

The default Oracle suite still reports a native tier as inconclusive when the required backend is unavailable.

### Gate semantics — what is (and is not) asserted

- **Value / dtype / shape parity** (the ordinary case): the replay checks result **dtype**
  (NEP50 promotion), then result **shape** (broadcasting), then the raw result **bytes**
  (bit-exact; NaN tokenized, Decimal compared by canonical value). Any divergence not classified
  by `MisalignedRegistry` fails the tier.
- **Result kinds** — `expected.kind` selects what is compared, so ops whose result is not a single
  array are gated by the same corpus: `array` (default, the dtype/shape/bytes contract above),
  `scalar` (a C# scalar wrapped 0-d, the `np.allclose` pattern), `dtype` (compared by NumPy dtype
  NAME — this is how the promotion table itself gets gated, not just some binary op's result
  dtype), `text` (printing, compared verbatim), and `tuple` (N slots, **arity asserted first** —
  the older which/piece params gate one slot per case and so structurally cannot catch a wrong
  slot count). Comparators live in `FuzzCorpusTests.Kinds.cs`, callables in `OpRegistry.Kinds.cs`.
- **Error parity** — two tiers, deliberately different in strength:
  - *legacy* (`errors.jsonl`, and any case flagged `expects_throw` without an `error` object):
    NumSharp must throw **something**; a throw of ANY type passes, a normal return is the
    divergence. Exception type/message are not asserted.
  - *message parity* (`errors_full.jsonl`, and any case carrying `error: {type, text}`): NumPy's
    exception class and `str(e)` are recorded at generation time and NumSharp is held to **both** —
    the type via a NumPy-class → .NET-type map (identical names, which NumSharp uses for
    `ValueError`/`TypeError`/`IndexError`/`AxisError`, always match), and the message **verbatim**
    after stripping .NET's `" (Parameter 'x')"` framing. This tier exists because every value
    generator SKIPS the cells where NumPy raises, so those cells previously had no gate at all.
  - The reverse direction is gated on every ordinary case: NumSharp throwing where NumPy returned
    a result is a `Threw` divergence — a failure unless a registry branch excuses it.
- **Index oracle** (`IndexOracleTests`): compares result shape, values, and **which side raised**
  — if both NumPy and NumSharp raise, the case passes regardless of exception type. NumPy's
  exception name is carried in the corpus (`err`) for failure messages only, never for parity.
- **Excused divergences are logged, never silent**: every case a `MisalignedRegistry` branch
  classifies is counted and printed per tier even when the test passes —
  `[<file>] documented Misaligned divergences excused: <n>x <reason>; …` — so growth in an
  excused class stays visible in the test output. Anything unclassified is red.
- **A case that never returns ends the run, by name** (`CaseWatchdog`, 2026-10-01). Some samplers
  can never return on the values their constraint checks reject: NumPy's rejection loops never
  accept a draw for legacy/Generator `logseries` at `p = 1` or `zipf` at `a <= 1` or NaN, so for
  those error cases the check is all that stands between NumPy's ValueError and an infinite loop.
  A regressed check therefore HANGS its case instead of failing it. On 2026-09-26 an in-progress build
  whose array check read `p <= 1` replayed `rnd/logseries/bcast:viol:p>=1/857` (`p = [0.5, 1.0]`),
  and its test host was still spinning five days later, 84 CPU-hours in. Every `CorpusFile`
  enumeration now arms a per-case deadline as it hands each case out; the `rnd` replay from
  `FuzzCorpus.Load` in `OpRegistryRandomIsolationTests` arms it per case explicitly. When one case
  passes the limit (2 min; `NUMSHARP_ORACLE_CASE_TIMEOUT_SECONDS` overrides, 0 disables), the test
  host is ended with `Environment.FailFast`, and `dotnet test` reports the case id as the crash
  reason. Under an attached debugger the report is printed and the process lives. Failing the test is
  impossible: the loop runs on the test thread, and nothing in .NET stops a running thread. A
  `CorpusFile` enumeration must therefore be disposed (`foreach` does it); an abandoned enumerator
  keeps its last case armed.

### Host-dependent values — what the oracle must never assert

A float→integer conversion is **undefined in C** when the value is NaN, ±inf, or outside the
destination's range, and NumPy performs exactly that C cast. The result is the host toolchain's,
not a NumPy contract: glibc/gcc and MSVC disagree, and so do the vectorized and scalar loops of a
*single* numpy build.

```python
np.array([np.nan] * 8).astype(np.uint32)[0]   # 2147483648   (gcc, vectorized loop)
np.float64(np.nan).astype(np.uint32)          # 0            (same build, scalar loop)
```

Two tiers, two rules:

- **Committed corpora are replayed from bytes, never recomputed**, so they may keep the undefined
  edges — `layout_catalog._FLOAT_POOL` front-loads them on purpose. There they pin NumSharp's
  hand-written cast kernels against *themselves*: an internal regression gate, not NumPy parity.
  Regenerating such a tier **on a different OS or CPU rewrites those cells**, and that diff is a
  host difference, not a NumSharp bug — regenerate on the platform the corpus was authored on.
- **`fuzz_random.py` recomputes `expected` on whichever host it runs on**, so it may only emit
  conversions NumPy defines. `_defuse_cast` / `_defuse_integer_reciprocal` rewrite the undefined
  elements before the expectation is taken — keeping the defined truncation and boundary edges, so
  the cell stays covered rather than dropped — and `assert_portable` then audits the serialized
  bytes, so a regression fails generation loudly instead of producing unusable expectations.

This is precisely what broke the nightly soak (run 29722530598): it generates on Ubuntu and replays
against cast kernels that reproduce the MSVC answer, so ~950/200000 cases "diverged" every night on
`astype` float→uint32/uint64 and on `reciprocal(uint64 0)` — which NumPy computes as
`(uint64)(1.0/0)`, the same undefined conversion. No implementation can satisfy both hosts; the fix
was to stop asserting undefined values, not to chase one host's.

**The second class: complex results of the platform's C99 complex library.** NumPy computes the
complex128 `sqrt`/`log`/`exp`/`sin`/`cos`/`tan` of `fuzz_random.py`'s pool by calling the platform
library: glibc on Linux, UCRT's `cexp`/`csin`/`ccos`/`ctan` plus NumPy's own msun ports of
`csqrt`/`clog` on win-amd64 (`npy_config.h` blocklists those under `_MSC_VER`). C99 Annex G leaves
the sign of many NaN and infinite results of a non-finite argument unspecified, so the two hosts
disagree, while NumSharp reproduces the win-amd64 bits and the harness holds complex NaN signs
byte-exact on x64 (`ComplexNanContractOps`). When that contract reached master (PR #628,
2026-09-06), the soak went red every night with ~650/200000 "NaN-sign/signed-zero contract
violations", all six ops, all with a NaN or inf input component. One seed generated on both hosts
had identical operands and differed in NaN signs, infinity signs (`csin` → `(+nan, -inf)` vs
`(+nan, +inf)`) and last-bit rounding. `_defuse_complex_nonfinite` now replaces only the non-finite
COMPONENTS of those ops' complex inputs with finite pool values; finite arguments are fully
specified, so what stays is ULP-level rounding the complex-unary excuse already bounds.
`assert_portable` audits it like the casts. The committed `unary`/`specials`/`nan` tiers keep the
non-finite complex edges as win-amd64 bytes, so the NaN-sign contract stays gated there. Measured
on WSL Ubuntu with a real Linux NumPy 2.4.2: that night's 10 seeds went from ~650 divergences each
to 0.

**The runner's ISA is a host, too.** On AVX512_SKX hardware the Linux wheel links Intel SVML
(float64 `exp`/`log` and ~20 more ufuncs) and dispatches its AVX512F float32 `exp`/`log` kernels,
none of which the win-amd64 reference wheel ever runs. Hosted `ubuntu-latest` runners are a mix of
AVX2 and AVX-512 machines, so the soak job (like `interop-test`'s ubuntu leg) pins
`NPY_DISABLE_CPU_FEATURES: X86_V4 AVX512_ICL AVX512_SPR` and logs the runner's raw `AVX512F` flag
next to NumPy's effective `X86_V4` dispatch. To regenerate a corpus on Linux locally, set the same
variable, and use a real Linux interpreter: a WSL `python3` can be a shim to the Windows one.

## CPU profiles — every NumSharp CPU path against the one reference (`Fuzz/Cpu/`)

NumSharp picks its kernels per process from the CPU: `DirectILKernelGenerator.VectorBits` (512 / 256 /
128 / 0, from .NET's `Vector512/256/128.IsHardwareAccelerated`) and about 350 `Avx2` / `Avx` / `Fma` /
`Sse*` / `Bmi2` / `Avx512F` branches, with no NumSharp switch. An ordinary run therefore proves only the
host's own path. The rule (the owner's, 2026-12-17): **every CPU path reproduces the ONE committed
corpus** (NumPy's win-amd64 wheel on an x86-64-v3 host), so NumSharp answers the same on every CPU; a
profile that diverges is a NumSharp bug in that path, fixed or pinned, never excused.

`CpuProfileReplayTests.TheOracle_PassesUnder(<profile>)` (FuzzMatrix + `CpuProfileReplay`) starts this
assembly's suite as a child `dotnet test` per profile the host can reach, the profile's `DOTNET_*` switches in
the child's runsettings, as many at once as the host has logical CPUs up to 6 (`NUMSHARP_CPU_PROFILE_PARALLEL`)
and the slowest first. The host's own profile is the ordinary in-process run, or a child too with
`NUMSHARP_CPU_PROFILE_HOST=1`. `CoveredProfiles_AreListed` prints what the run covered; a profile the host
cannot reach is Inconclusive with the reason, never a silent pass.

A child runs every test that compares a number with NumPy's: CI's filter minus the source-scanning `Layering`
tests and minus the ownership sweeps (`OwnershipSweep`: lifetimes, leaks, undisposed temporaries, the library's own calls
that must reach no subclass rule). The sweeps take 7 to 8.5 minutes of a child's 9.5 to 11.5 on Linux (worker2, 2026-12-25)
and compare no number. A CPU changes their answer only by sending a call down another route of the C# code, so the
ordinary run and `x64-scalar`, where every kernel falls back, keep them. All of them passed under every x64 profile on
2026-12-25 before the other children dropped them.

CI replays the x64 profiles in a job of their own, `oracle-cpu-profiles`, beside the ordinary run: the oracle runs its tests
one after the other, so children started among them would add their time to them. A leg takes 35 minutes at most.
`arm64-scalar` is a step of `test (macos-latest)`, because macOS runners are scarce.

| profile | switches (one set serves net8.0 and net10.0) | VectorBits | stands for |
|---|---|---:|---|
| `x64-v4` | `DOTNET_PreferredVectorBitWidth=512` | 512 | AVX-512 CPUs (needs one: a CI runner that has it, or worker2) |
| `x64-v4@256` | `DOTNET_PreferredVectorBitWidth=256` | 256 | the `Avx512F` branches that do not read VectorBits |
| `x64-v3` | AVX-512 off | 256 | Haswell and later (the reference) |
| `x64-v3@128` | `DOTNET_PreferredVectorBitWidth=128` | 128 | the x86 128-bit kernel route with AVX2 helpers on |
| `x64-avx` | `EnableAVX2=0 EnableFMA=0 EnableBMI1=0 EnableBMI2=0 EnableLZCNT=0` | 128 | Sandy / Ivy Bridge |
| `x64-v2` | `EnableAVX=0` | 128 | SSE4.2 CPUs |
| `x64-v1` | `EnableSSE3=0 EnableSSE42=0` (.NET 10 and older) | 128 | SSE2 only |
| `x64-scalar` | `EnableHWIntrinsic=0` | 0 | no SIMD: every scalar route |
| `arm64` / `arm64-scalar` | — / `EnableHWIntrinsic=0` | 128 / 0 | Apple M, Graviton |

- **Every child proves its profile first.** `CpuProfileGuardTests.ThisProcess_IsInTheCpuProfileItWasStartedFor`
  runs in every child (the filter ORs it back in) and fails when VectorBits or the ISA set differs from the
  profile's: the switches are a silent no-op when a runtime ignores them. Measured 2026-12-17: .NET 10 ignores
  `DOTNET_EnableFMA=0` and every other per-ISA switch inside an x86-64 level (it switches whole levels),
  .NET 8's `DOTNET_EnableAVX2=0` alone leaves FMA and BMI on, and .NET 11 ignores `EnableSSE3/SSE42=0`
  (its baseline is x86-64-v2), hence one union set per profile and the guard. A guarded profile runs what that
  CPU would: NumSharp reads no CPUID of its own (checked 2026-12-17: no `X86Base.CpuId`, no OS feature query), so
  every path decision goes through .NET's ISA classes and `Vector*.IsHardwareAccelerated`, exactly what the
  switches set and the guard checks. The one thing no switch reaches is the platform libm: the x64 UCRT picks
  FMA3 versions of its transcendental functions from CPUID by itself (measured 2026-12-17, 400,000 random inputs
  each, `_set_FMA3_enable(0)` against the default: float64 `tan` 2.6 %, `asin` 1.2 %, `sin` / `cos` ~1 %, `acos`
  0.5 %, `cosh` 0.3 %, `exp` 0.15 % of results change bits; `log`, `log10`, `log2`, `pow`, `cbrt` and the float32
  functions but `tanhf` none). So the host-libm tiers replay the reference host's libm under every profile, which
  is what tests NumSharp's own routing there; on a real CPU without FMA3 those answers change for NumSharp with
  NumPy's, since both call the same UCRT, and the x86-64-v2 column of `outputs/cpu/CPU_DRIFT.md` measures them
  (`gen_cpu_drift.py` turns the UCRT's FMA3 routines off at that level).
- **The runner can fail.** `CpuProfileRunnerSelfTests` starts a child under a profile name the table does not
  know (the guard must fail it) and a child asked to fail a test (`NUMSHARP_CPU_PROFILE_SELFTEST_FAIL`), and
  requires both to be reported as not clean.
- **Host rules keep applying.** The corpus tests read the identity of the process they run in, so the existing
  host rules hold per profile: a generated NaN's sign on arm64, the host-libm tiers, the NaN-operand-order tier
  outside x86-64-v3 (`NaNOperandOrderHost`, which mirrors NumPy's own dispatch there).
- **Knobs:** `NUMSHARP_CPU_PROFILES` (`none`, or a comma list), `NUMSHARP_CPU_PROFILE_HOST` (`1`: a child for the host's
  own profile too, for a run of this category alone), `NUMSHARP_CPU_PROFILE_FILTER` (narrow a local
  investigation, e.g. `TestCategory=FuzzMatrix`), `NUMSHARP_CPU_PROFILE_TIMEOUT_MINUTES` (default 60),
  `NUMSHARP_CPU_PROFILE_HANG_MINUTES` (default half the timeout). A child's TRX and log are attached to its result
  when it fails.
- **A hung child names its test.** Each child runs under VSTest's hang blame: a test past the hang limit ends the
  child's test host (no dump), and the report lists the tests still running from the blame's sequence file. Such a
  child's TRX counts no failure (the hung test has no result), so a child is clean only with exit code 0 and nothing
  in flight; `AHungTestInAChild_IsCutOffAndNamed` starts a child whose guard class hangs on purpose and checks both
  (it fails against the old rule). The case watchdog still ends a hung corpus case in two minutes; the blame covers
  everything else — the net10.0 x64-scalar child once hung for an hour outside it (2026-12-17) and four reruns,
  three of them concurrent, could not make it hang again.
- **What the first replay found (2026-12-17), all fixed:** with no SIMD (`x64-scalar`), `np.sum` / `mean` /
  `var` / `std` (and their nan forms, `np.evaluate`'s flat sums, `vector_norm`, the histogram estimators) threw
  "No pairwise sum kernel", a scalar-count `left_shift` / `right_shift` threw "Shift SIMD kernel unavailable",
  numpy.polynomial's companion matrices and roots threw "SIMD width 0 not supported", and complex128 sums were
  a flat accumulator 1 ULP off NumPy (mean / var / average / trapezoid); without FMA (`x64-avx`, `x64-v2`,
  `x64-v1`), complex128 `np.square` of a finite + NaN·i value flipped the real NaN's sign; without AVX's
  three-operand encodings (`x64-v2`, `x64-v1`), complex128 `np.reciprocal`'s two-NaN choice followed RyuJIT's
  operand order. `x64-v3@128` was clean. The engine was rebuilt in these places before the replays were merged
  (2026-12-25); only the reciprocal was still wrong, on .NET 10.
- **The long-run tier (`long_runs.jsonl` → `LongRuns`, `long_runs_host.jsonl` → `LongRunsHost`).** The layout
  catalog's operands hold 1..40 elements: 97 % of the corpus is under 32 elements and 1,272 of its 1,455 op keys
  had no case of 64 or more (measured 2026-12-17), so a profile replay proved each width's scalar tail but not
  its unrolled vector body. `gen_oracle.py long_runs` runs the ordinary tier builders over rows of 5 × 64 bytes +
  7 elements (int8 327, int16 / float16 167, int32 / float32 87, int64 / float64 47, complex128 27: one unrolled
  512-bit iteration, one remainder vector and a scalar tail, more iterations of each at 256 / 128 bits) — binary
  arithmetic, comparisons, bitwise, invert / bitwise_count, every reduction and its NaN form, scans, clip,
  astype, the unary ufuncs and divmod / power — over C, strided, reversed, 2-D C and 2-D F layouts, with the
  extremes planted late and tied, ±0, and NaNs past the first vector; plus matmul across each of SimdMatMul's
  edges (past the 128 blocking threshold on each axis, a K block past KC = 256, K off the 4-deep unroll so the
  remainder's FMA and mul + add bodies run, M / N off the MR / NR panels, the gemv route, long 1-D inner products)
  over small-integer operands, exact whatever the summation order. 13,230 portable cases and 3,781 host-libm
  ones. Two classes are carved from the host half and pinned under `[OpenBugs]` in `OpenBugsFuzzGapsTests`, neither
  with a SIMD path: complex128 `np.tanh` with |re| ≥ 22 (msun's branch against the UCRT `ctanh`, up to 4 ULP in the
  tiny imaginary part, one past the complex-unary excuse) and complex128 `np.power` with a non-integer exponent at
  large magnitudes (F5, grown to 519 element-magnitude ULP).
- **What the long-run tier found (2026-12-17), fixed:** on net8.0, `np.mean` / `np.nanmean` over uint64 (2-D,
  axis 0) were one ulp off under every profile without AVX2: their scalar axis reducer converted with the
  language's `(double)ulong`, which .NET 8 compiles to convert-as-signed-and-add-2⁶⁴ (two roundings from 2⁶³ on;
  measured: 333,135 of 2,000,000 random values ≥ 2⁶³ off on .NET 8.0.34, none on .NET 10.0.1), while the host's
  AVX2 widening kernel converts its vector body exactly. A Roslyn scan of NumSharp.Core for every ulong → float64 /
  float32 conversion then found the same cast on eleven more routes (the AVX2 kernel's own scalar tail, the axis
  reducer's other reader, the elementwise mean, mixed-type matmul and its complex form, vecdot, the scalar
  arctan2, fmax / fmin, np.evaluate's uint64 literal, numpy.char's number lists, the Python-number comparison's
  float view): all go
  through `Converts.ToDouble(ulong)` / `ToSingle(ulong)` now, and `UInt64RoundOnceRouteTests` pins them (10 of its
  16 fail on net8.0 without the fix, on a CPU without AVX-512).
- **Path reach.** The [December 17 snapshot](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/test/NumSharp.Tests.Oracle/Fuzz/Cpu/REACH.md) records the earlier engine. `tools/cpu-path-reach/reach.py` runs every reachable profile under line coverage and maps the
  hits onto every CPU-dependent branch `find_gates.cs` finds (an `if` / `?:` / `switch` on a primitive or a
  derived capability, by Roslyn's semantic model): `outputs/cpu/REACH.md` lists which profile reaches which
  outcome and every outcome none reaches, classed: **needs AVX-512 / needs arm64** (this host cannot run it);
  **unreachable by design** (`EXPLAINED` in `reach.py`: a reason read from the code and written next to the
  outcome — the callers decide first, or routing never sends work there; an entry whose outcome becomes reached
  is listed as stale); **path gap** (another outcome of the same site ran: a corpus gap, or a guard not yet
  proven redundant); **site outside the oracle** (no outcome of the site ran: an API no tier calls, such as the
  C# array conversions, or code no route reaches). The long-run tier closed SimdMatMul's k-remainder FMA bodies
  and argmax / argmin's float vector loops. The open path gaps on 2026-12-17 and what would close them: the
  widening reduction's generic int64 / uint64 add and float64 multiply (reductions with `dtype=` over long
  rows), a string codec route over 16+ characters, the text lanes without BMI2, five fused-loop guards and the
  stationary prefetch (route-level proof or an `np.evaluate` case per capability), NDIter's Vector256 arm, and
  two `ToArray` stream branches (C# conversions, not NumPy API).
- **NumPy's own drift.** The [saved comparison](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/test/NumSharp.Tests.Oracle/Fuzz/Cpu/CPU_DRIFT.md) records the original CPU differences. `test/oracle/gen_cpu_drift.py` regenerates every gen_oracle mode with NumPy's
  dispatch lowered (`NPY_DISABLE_CPU_FEATURES`) and lists in `outputs/cpu/CPU_DRIFT.md` the committed cases NumPy
  itself answers differently there — where a user's local NumPy on such a CPU and NumSharp disagree. Not a gate.

## Scope gate — undisposed-intermediate detection (oracle-free)

`UndisposedIntermediateTests` (`[FuzzMatrix]` + `[ScopeAudit]`, `[DoNotParallelize]`) replays the
same corpus through `OpRegistry` with **every result disposed** and asserts the buffer pool's
takes/returns balance via `ScopeAudit` (`SizeBucketedBufferPool`'s public counters; the takes side
includes `ZeroedAllocs` — the calloc path counts there, not in Hits/Misses). In a fully-disposed
region with no GC inside it, `takes − returns` is exactly the number of buffers an op took,
dropped, and left for a future GC + finalizer pass — an **undisposed intermediate** the
[NDScoped] weaver / library scoping failed to cover (the traffic class behind the pre-160ecbba
benchmark collapse). A negative balance is the mirror defect (a result buffer allocated outside
the pool, returned into it). Values are NOT compared here — that is FuzzCorpusTests' job.

Validity rules, each encoded in the harness: a GC inside a region masks escapes (finalizers
Return them mid-window), so regions observing a collection are retried after a settle and a
persistent interference is inconclusive, never red; a **non-zero screen is re-measured after a
settle** because the sweep runs over a library with known leaks — escaped buffers accumulate,
GCs collect them, and the finalizer thread drains returns *asynchronously* across later regions,
invisible to GC-count detection (first landing showed phantom escapes of −262 from exactly this);
each case gets one un-measured **warm invocation** so one-time caches (FFT plans, emitted
kernels) don't read as escapes; and the teeth tests (`Harness_Detects_*`) prove the detector
fires in both directions, so a counters-accounting bug cannot read as "everything clean".

**Landing inventory (2026-08-26):** the first full sweep found pre-existing leaks in **91 ops /
~9,900 of 102,785 measured cases** — the axis/nan/cumulative reduction family, the product family
(matmul/dot/vecdot/matvec/vecmat/vdot), fft, the tri/tril/triu/diag* family, `trim_zeros` (up to
19 buffers per call), `np.empty` itself, ufunc `out=` paths, and the NEP50 scalar-operand binary
cells (the engine's `Cast(rhs, resultType, copy: true)` parameter-reassign drop). They were
documented in `KnownEscapes` — surfaced green with a per-op **ceiling** (an op leaking more than
its recorded worst still failed) — and worked down to **zero** across four fix waves, and again on
2026-12-23 for what the later tiers had added (the view-flags, relayout and surface tiers, the
backend's operand copies). The registry is EMPTY and its `KnownEscapeFamilies_AreFixed` tracking pin
is RETIRED: every op is gated at zero. The mechanism pin `BinaryScalarCastTemp_IsDisposed` stays. A regression is fixed, not
registered — `KnownEscapes` exists only as the documented escape hatch for a leak that must land
before its fix.

### Coverage completion — every public member is leak-measured (2026-09-23)

An inventory cross-reference (the `coverage/NumSharp.Tools.ApiInventory` surface against the op
keys the sweep actually MEASURED) found 265 of the 961 `[ModuleName]`-module members never
leak-measured: the sweep replayed only the ordinary op tiers. Five layers now close that, all
`[ScopeAudit]` + `[FuzzMatrix]`, all reading process-wide pool counters under the same protocol
(warm invocation, `ScopeAudit.MeasureConfirmedTraffic`, the same escape/bypass verdict):

| Layer | What it measures | Counts (2026-09-23, identical net10.0 / net8.0) |
|---|---|---|
| `Corpus_AllOps_…` (`SharedSweep`) | three corpus families — ordinary op tiers, masked-array tiers (`ma_*`, `NDMaskedArray` operands through `OpRegistry.ApplyMasked`), index tiers (`index_*`, the indexer get/set) — and EVERY error path (a NumPy-raising case must throw without stranding a buffer) | 213,264 success (ordinary 138,660 / masked 68,860 / index 5,744) + 9,123 error paths |
| `Corpus_BackendOps_…` (`SharedBackendSweep`) | the ordinary tiers replayed with OpenBLAS installed (threads=1): the LAPACK family Core cannot compute without a backend, the BLAS product seams, the Interop glue. `Inconclusive` where no library loads | 138,936 + 2,441 error paths |
| `Catalogue_EveryEntry_…` (`SharedCatalogue`) | `LeakCatalogue*.cs` — one direct invocation per member NO corpus row reaches (np.* conveniences, the `np.linalg` Array-API forms, `ndarray`/`NDArray<T>`/`NDMaskedArray` methods, every operator, object surfaces and indexers). Backend-only entries run under OpenBLAS; `T(...)` entries (members that always raise) are measured as error paths; an entry that cannot run is a HARNESS ERROR and fails | 474 of 482 entries measured (8 always-raise error paths) |
| `EveryPropertyAndField_Read_…` (`SharedPropertyReads`) | every surface property/field read — settable ones round-trip written — on targets built INSIDE the measured region, so a getter caching an allocation on its owner is caught when the owner is released | 539 reads + 15 error paths |
| `EveryInventoryMember_IsLeakAudited` | the COMPLETENESS gate (`LeakSurfaceCoverageTests`): every member of `LeakSurface` — the `[ModuleName]` modules, the operators of `ndarray`/`NDArray<T>`/`NDMaskedArray` and of every object owner that declares any (`DType`, `NDArrayFlags`, `poly1d`), the mapped object surfaces — must be credited by a MEASUREMENT from one of the four runs above | 1,348 / 1,348 members |

Credit follows measurement, never declaration: a catalogue entry or property read counts only when
its run actually exercised the member (`DirectRunResult.Attempted`), a LAPACK-only op only when the
backend pass measured it, and a corpus key only on a SUCCESS path (an op whose every case raises has
an unaudited success path). Two environmental outcomes are credited because they are never red
elsewhere either: a GC-inconclusive measurement (the member ran; only the host withheld the verdict)
and — only on a host where no CBLAS/LAPACK library loads — a backend-skipped one. The gate also
fails when an object owner declares an operator outside `LeakSurface.OperatorOwners`, when a
catalogue/alias-map id names no live member, or when a mapping went stale. Non-vacuity floors sit
5% under the counts above. **To audit a new public API:** give it corpus rows (`gen_oracle.py` +
`OpRegistry`) or a catalogue entry (`E(...)`/`T(...)` in `LeakCatalogue*.cs`); a new property is read
automatically unless its owner needs a new read target (`ReadTargetsFor`).

**Outside-pool allocation detection** rides the same sweep plus a static gate, because the two
halves of the bypass class need different instruments. The RUNTIME half: a result that is fresh
(not an operand instance, its data pointer outside every operand's base-buffer byte range, larger
than a `StackedMemoryPool` scalar slot — 16 B, the second pool these counters cannot see) while
the region shows **zero** bucketed-pool takes was allocated AND freed outside the pool — paying a
cold alloc + first-touch faults per call with no warm reuse. That verdict needs no drain-confirm
(drain adds returns, which turns the balance negative and routes down the escape path; takes==0
with escaped==0 is arithmetically drain-free), and its teeth is `np.frombuffer` — a bypass BY
DESIGN (zero-copy wrap), which is also what the landing sweep found: only the I/O wrap class
(`frombuffer`/`fromfile`/`loadtxt`, results wrapping caller memory or parsed managed arrays — no
native alloc exists to route), recorded in `KnownBypassByDesign` (documented, never pin-tracked)
vs `KnownBypassDebt` (pin-tracked; empty at landing). The STATIC half —
`NativeAllocationChokepointTests` — covers what the runtime check cannot see by construction: an
internal scratch buffer allocated raw and freed raw inside an op never reaches a result. It scans
`src/NumSharp.Core` for raw `NativeMemory.Alloc*`/`Marshal.AllocHGlobal`/`VirtualAlloc*` call
sites (comment lines excluded) and pins an exact file→count allowlist: the two pools + the
guard-page allocator ARE the chokepoints; NDIter's state block and buffered-mode scratch (6 sites —
`NDIter.cs` tightened 2 → 1 on 2026-09-23), the privatized counting tables of `np.bincount` and the
fused histogram kernel, the managed LU's scratch, and the >int.MaxValue-capable sort/partition line
buffers (`AxisSort`/`AxisPartition`) are carried as audit debt (each an alloc+free pair inside one
call); and ANY new raw site — new file or count growth in an allowed file — is red until pooled or
consciously allowlisted. A file whose count DROPS below its pin prints a "tighten the allowlist"
note. Inconclusive (never false-green) without a source checkout.

## Ownership gate — arrays a call does not own (`Fuzz/Ownership/`) — 2026-10-09

**The bug class (the deterministic over-disposal).** A call disposes, releases, under-counts,
swaps or pools memory it does not own: its caller's operands, masks, index and value arrays, `out=`
targets, the leak fixtures, or a process-wide shared array (`np.ma.nomask`, the masked constant,
the 24 `numpy.polynomial` module constants). The caller's next read then lands in a buffer the pool
may already have handed to another allocation.

**The leak sweep cannot see it.** `NDArray.Dispose` is idempotent and every sweep family runs one
unmeasured warm call before it measures. An op that disposes its operand returns the operand's
buffer during the warm call; the measured calls balance their own takes and returns over the
disposed operand, and the harness's own `Dispose` of the operand does nothing. The pool balance
never moves (`PoolBalance_CannotSeeADisposedOperand` proves it).

**How it is checked.** `OwnershipLedger` snapshots each array a call does not own and compares it
after the call:

| Violation | What changed |
|-----------|--------------|
| `Disposed` | the caller's array object was disposed |
| `Released` | its memory was freed, pooled, unpinned or unmapped while the caller holds it |
| `ReferenceDropped` | its counted references fell below the snapshot (freed early when the caller drops its own) |
| `StorageReplaced` | the array now refers to other memory |
| `PooledWhileHeld` | the buffer pool parks a buffer inside the caller's memory (`PoolScan`: the most recent 64 buffers of the caller memory's bucket sizes, once per case) |
| `ReferenceRetained` | a counted reference to the caller's memory outlived the call (the opposite direction: the caller's own `Dispose` then frees nothing) |

`ArcProbe` reads each memory block's ARC state (kind, counted references, freed flag) through
compiled accessors on the private `Disposer`; a renamed field fails loudly. `SharedArrays` watches
the process-wide arrays (only over-disposals count, and the snapshot is re-taken after a finding).
A collection changes no count, as an array has no finalizer (since 2026-12-23): a count below the
snapshot is always the call's doing, so every finding is reported at the first check. The checks run
in every runner, after every region of every case, outside the measured windows:

| Gate | Checked (2026-12-23) |
|------|-----------------------|
| `Corpus_AllOps_LeaveTheCallersArraysIntact` (`SharedSweep`: ordinary, masked and index tiers, success and error paths) | 852,868 cases |
| `Corpus_BackendOps_LeaveTheCallersArraysIntact` (`SharedBackendSweep`, OpenBLAS installed; Inconclusive without a library) | 547,010 cases (2026-10-09) |
| `Catalogue_EveryEntry_LeavesTheFixturesIntact` (`SharedCatalogue`; a damaged fixture is rebuilt before the next entry) | 815 entries |
| `EveryPropertyAndField_Read_LeavesTheFixturesIntact` (`SharedPropertyReads`) | 881 reads |

The corpus sweep takes 46–49 s with the checks and 48 s without them (run-to-run noise).

**Memory NumSharp never allocated** (`Corpus_ForeignOperands_StayTheCallers`). The corpus rebuilds
every operand as a pinned managed copy that NumSharp itself made, so the gates above see one kind
of memory. This gate replays one case per (op, layout, operand-0 dtype) of every ordinary tier —
74,378 cases — with each operand rebuilt (same bytes, shape, strides, offset) over each
`ForeignKind`, 446,268 runs in about 6 s:

| Kind | Memory | What a bug would do |
|------|--------|---------------------|
| `Pooled` | NumSharp's own pooled buffer (`np.empty`) | return the caller's buffer to the pool |
| `PinnedArray` | a caller's `T[]` wrapped without a copy (`new NDArray(T[], Shape)`) | unpin early (the GC may move the array) |
| `ByteBuffer` | a caller's `byte[]` under `np.ndarray(shape, dtype, buffer:)` | run the unpin action early |
| `FromBuffer` | a caller's `byte[]` under `np.frombuffer` | the same |
| `RawPointer` | a caller's unmanaged memory, non-owning block | free, pool or adopt memory nobody gave it |
| `ExternalRelease` | a caller's unmanaged memory with a release action | call the caller's release action early or twice |

Each run applies the ledger and the pool scan after the call, counts the caller's release action
after the operands are disposed (at most once), and scans the pool again before the harness frees
the caller's unmanaged memory (a parked caller buffer is leaked rather than freed under the pool).
`ForeignMemory_EveryKindIsTheMemoryItNames` proves each kind builds the memory it names.

**Findings.** No library over-disposal in any runner. Two HARNESS over-disposals, fixed: the
ordinary sweep's result disposer disposed the numpy.polynomial module constants that
`polynomial.polydomain` and its 23 siblings return (results are now never disposed when they are
shared arrays), and the masked `axis_arg` replay released its result's parts with an empty keep set,
disposing the case's own operand 0 (`ma.mask_rowcols` returns its input).

**Retentions** are judged since 2026-12-23, when the arrays' finalizer went and with it the one thing
that gave a forgotten view's reference back. `KnownRetentions` lists the functions that leave one by
contract, because they hand views of an operand to the caller's own delegate, which may keep them:
`np.apply_along_axis`, `np.apply_over_axes` (and np.ma's), `np.vectorize` with a signature. The 41
corpus and 20 catalogue families that had one before were half the library's (`np.stack`, `np.vstack`,
`np.hstack`, `np.dstack`, `np.meshgrid`, `np.inner`, `np.block`, `np.save` of an F array, a flat
reduction over a broadcast array, an assignment that broadcasts its value, char reductions and
printing) and half the harness's own views of a case's operand, which its vehicles dispose now
(`OpRegistry.DisposeMade`, `PickAndDisposeRest`). `Ownership_Verdict_FailsAForgottenView` proves the
verdict.

**Planted-bug check** (2026-10-09, clean worktree): `square` disposing its input, `flip` releasing a
reference it never took, `ma.getdata` disposing the masked operand's data, and the object indexer
setter disposing the assigned value each turn the ownership gate red (144 / 366 / 408 / 898 cases);
the leak gate stays green for the first three. The `Ownership_Detects_*` and `ForeignMemory_*`
tests plant each violation kind directly.

## Lifetime gate — operands freed mid-kernel (`Fuzz/Lifetime/`) — 2026-10-09

**The bug class (a lost GC anchor, the GC-driven over-disposal).** A NumSharp method reads an
operand's raw buffer pointer (`a.Address`, `a.Storage.Address + offset`) and runs its kernel over it,
and neither it nor any caller frame uses the operand afterwards. In OPTIMIZED code the JIT stops
reporting a parameter or local to the GC after its last use, so when the caller passed a temporary —
`np.take(a, np.arange(n)[::-1])`, `Temp().ToMuliDimArray<double>()` — a collection during the kernel
finds the operand unreachable, and its memory block's finalizer (`UnmanagedMemoryBlock.Disposer`)
returns the buffer to the pool, or frees it, while the kernel still reads or writes it. A second
thread allocating (any multi-threaded application) or the pool's own GC pacing supplies the
collection. Seen: silently wrong results, spurious `IndexError` / `LinAlgError: Singular matrix` from
poisoned operands, and fatal `AccessViolationException`s. **No other tier can see it**: every replay
holds its operands in the harness for the whole call. The deterministic twin — an op disposing,
releasing or pooling a caller's array — is the ownership gate's (the section above); the leak
sweep's pool balance cannot see it.
**The fix is structural (2026-10-09).** An `NDScope` roots the arrays it TRACKS (those built while it
is open), never the caller's operands, so a scope alone could not prevent this. The NumSharp.Build
weaver now gives every method that opens a scope — `[NDScoped]`, or a hand-written `NDScope.Open()` —
**operand roots**: each parameter that can reach an NDArray (and `this`) is copied into a shadow local
at entry and passed to `NDScope.Anchor` (a no-code `GC.KeepAlive`) before every return. An unscoped
entry point that hands an operand's address to a kernel carries `[NDAnchored]`, which weaves the same
roots without a scope (np.copyto, `NDIter.Copy` / `CopyAs`, `TensorEngine.Inner`,
`DefaultEngine.ReduceAMax` / `ReduceAMin` / `MaxMinNumPy` / `All` / `Any` / `NanSum` / `NanProd` / `NanMinMax`,
`ToArray` / `ToJaggedArray` / `ToMuliDimArray`, `NDPolyEval.Val`). That closed all 28 gaps below (LT29, found by a
probe, was closed the same way on 2026-10-18, LT30, found by the leak sweep's access violation, on 2026-10-25, and LT31,
found by this gate on CI's Linux and macOS legs, on 2026-11-07). A new site is fixed the
same way —
scope or anchor its entry point — never with a hand-placed `GC.KeepAlive` (np.nonzero, np.argwhere,
np.flatnonzero, np.unravel_index and np.ravel_multi_index keep the ones they had before).

**How it is replayed.** `test/oracle/gen_lifetime_oracle.py` writes cases whose operands are RECIPES
(2–8 MB each, so a kernel lasts long enough for a collection to land inside it; bytes would cost
~1 GB of corpus) and records the pinned NumPy's answer as (`dtype.str`, shape, SHA-256). The replay
(`Fuzz/Lifetime/`) runs the Oracle assembly as a CHILD PROCESS (`LifetimeChildProgram.Main`,
`--numsharp-lifetime`; the csproj sets `GenerateProgramFile=false`) with `DOTNET_TieredCompilation=0`:
tier-0 code reports every local live for the whole method, so the window does not exist there, and a
freed buffer can kill the process — in the child that ends one replay, and the parent
(`LifetimeChildProcess`) records the case as crashed and resumes after it. Each case runs once over
HELD operands (the reference, compared with NumPy; `parity: false` compares only dtype and shape for
LAPACK-free LU / Gram / introselect results, `host: true` compares bytes only on win-amd64), then
`reps` times with its `temp` operands built afresh inside the call expression (`LifetimeOps`: the
makers are invoked inline, never stored in a local) while `LifetimeThief` collects — gen-0, a full
collection every fourth cycle — drains finalizers and poisons the buffer each case bucket returned
last, from its end toward its start. A repetition that differs from the reference, throws or kills
the child is a lost anchor. A CONTROL (`ControlCopy`, the bug pattern written by hand) must be caught
in the same run, or the test is inconclusive: such a run could not have seen a lost anchor.
**Release only:** a Debug build of NumSharp.Core or of the Oracle assembly keeps every local live as
well (its JIT optimizer is disabled whatever the tiering), so the tests are inconclusive there at
once (`RequireOptimizedBuild`, before any child starts). CI runs Release; a local run needs
`dotnet test -c Release`.

**Gate versus gaps.** `Fuzz/Lifetime/corpus/` (its own directory: the generic sweeps of
`Fuzz/corpus/` replay every top-level file through the ordinary schema) holds `lifetime.jsonl` — the
`[FuzzMatrix]` gate `LifetimeOracleTests.Lifetime`, 361 calls held to ZERO divergences (8
repetitions; about 20 s per framework). 123 of them PIN a fixed gap (`pin` = its old id, `FIXED` in the
generator): a call that reaches a fixed site keeps every variant (each operand temporary alone, then all
of them), so a red gate names the gap and the operand it loses again (`FIXED gaps regressed: LT07, …`).
`Lifetime_CorpusContract` checks in-process that every op key has a C# body, that every fixed gap
LT01–LT31 still has pinned cases, and that every OPEN gap has its own test. `lifetime_gaps.jsonl`
holds the carved cases of OPEN gaps (`GAPS`, empty since 2026-10-09); `Lifetime_KnownGaps`
(`[OpenBugs]`) replays them at 48 repetitions and is inconclusive while none is open. The 31 fixed
gaps, each with the method that lost the operand and what roots it now:

| Gap | Call | Lost operand(s) — the method that reads them |
|-----|------|----------------------------------------------|
| LT01 | `np.take` (every mode / dtype, strings too) | source + indices — `ExecuteTakeKernel` |
| LT02 | `np.put` | indices + values — `PutKernel` |
| LT03 | `np.place` | mask + values — `ExecutePlace` |
| LT04 | `np.putmask` | mask + values — `ExecutePutMask` |
| LT05 | `np.take_along_axis` | source + indices |
| LT06 | `np.put_along_axis` | indices + values — `PutAlongAxisCore` (crashes) |
| LT07 | `np.where(c, x, y)` (numeric) | cond + x + y — `WhereKernelDispatch` |
| LT08 | `np.copyto(where=)` | source + mask — `CopytoMaskedRaw` |
| LT09 | `np.copyto` across dtypes; `np.linalg.norm` of an integer array | source — `NDIter.Copy(NDArray, NDArray)` drops the source NDArray and copies storage to storage (shared: every `TensorEngine.Cast` → `NDIter.CopyAs` whose caller does not use the source again; `astype` reads its receiver later and is safe) |
| LT10 | `np.max(initial=, where=)` | input — `RunMaxMin` |
| LT11 | `np.max` of float16 | input — `HalfMinMaxReduce` |
| LT12 | `np.cumsum` / `np.cumprod` (flat) | input — `ScanElementwiseFlat` |
| LT13 | `np.nancumsum` | input — `NanReplace.ReplaceContiguousFloat` |
| LT14 | `np.searchsorted` | a + v |
| LT15 | `np.digitize` | x + bins |
| LT16 | `np.bincount` | x + weights (crashes) |
| LT17 | `np.reciprocal` of integers | input — `ReciprocalInteger` |
| LT18 | `np.dot` / `np.inner` of vectors | both — `DotInner1D` |
| LT19 | `np.dot(M, v)` / `np.matvec` / `np.vecmat` | the matrix (the vector is kept alive) |
| LT20 | `np.dot(M, M)` | both — `MultiplyMatrix` → `TryMatMulSimd` → `SimdMatMul.MatMulDouble` / `MatMulFloat` |
| LT21 | `np.linalg.det` / `inv` / `solve` (no backend) | a + b — `ManagedLu` |
| LT22 | `np.convolve` / `np.correlate` | data (+ correlate's kernel) — `SlidingCorrelate` |
| LT23 | `polynomial.polyder` | series — `NDPolyCalc.TryDirectSource` |
| LT24 | `polynomial.polyvander` | x — `NDPolyVander` |
| LT25 | `!` of a bool array | operand — `NDArray.operator !` |
| LT26 | `np.all` of a bool array (flat) | input — `NDIter.ReduceBool` |
| LT27 | `NDArray.ToMuliDimArray<T>()` | the receiver |
| LT28 | `np.unique_values` / `np.unique_counts` (integer family, complex) | the receiver — the hash path's `ExtractKeysOnly` (`np.unique` keeps it) |
| LT29 | `ndarray.tolist()` (every dtype), `NDArray.AsStringArray` of a contiguous `U` array; also `AsString`, `GetString` and the `S` / `U` slice readers | the receiver / argument — `IArraySlice.GetItems` and `NDStringCodec.ReadUcs4` read through a raw pointer while they allocate one object per element (found by a probe on 2026-10-18: an access violation over a temporary 200 MB `U500` array, not by this gate) |
| LT30 | `np.nansum` / `np.nanprod` along an axis (and their flat routes, `np.nanmax` / `np.nanmin`) | the input — `ExecuteNanAxisReduction` hands its address to the IL axis kernel and never reads the operand again (found on 2026-10-25 by the leak sweep, whose net8.0 run ended in an access violation in `NanReduceContiguousAxis`, not by this gate) |
| LT31 | `polynomial.polyval` / `chebyshev.chebval` (every `{p}val`: they share one evaluator) | x + c — `NDPolyEval.Evaluate` runs the recurrence kernel over their raw addresses, reached through `NDPolyEval.Val`, which opened no scope (found by this gate on 2026-11-07, in PR #633's CI: the tail of the 262,144-element `polyval` / `chebval` result differed on the Linux and macOS legs; the Windows leg passed) |

**What roots them now.** The `[NDScoped]` weave of the entry point for LT01, LT02, LT05, LT06, LT12–LT17,
LT19–LT21, LT23–LT25 and LT28 (np.take, np.put, the along-axis pair, the scans, nancumsum, searchsorted,
digitize, bincount, reciprocal, np.dot / matvec / vecmat, det / inv / solve, the polynomial module
methods, `operator !`, the unique family); `PlaceCore` / `PutMaskCore` / `where_internal` (LT03, LT04,
LT07), scoped helpers the public overloads delegate to; `NDArray.convolve` / `NDArray.correlate`
(LT22); np.copyto's `[NDAnchored]` (LT08, LT09), with `NDIter.Copy` / `CopyAs` (every cast) and
np.linalg.norm's scope; `DefaultEngine.MaxMinNumPy` / `ReduceAMax` (LT10, LT11); np.dot's scope and
`TensorEngine.Inner` (LT18); `DefaultEngine.All` (LT26); `ToMuliDimArray` (LT27); `[NDAnchored]` on
`tolist`, `AsStringArray`, `AsString`, `GetString` and `StringArraySlice.GetIndex` / `GetItems` / `ToArray` (LT29);
`[NDAnchored]` on `DefaultEngine.NanSum` / `NanProd` / `NanMinMax` (LT30); `[NDAnchored]` on
`NDPolyEval.Val(PolyBasis, object, NDArray, bool)` (LT31). Two deterministic
gates back the race-based one: `OperandRootsTests` (NumSharp.Tests) reads the woven IL — every method
that opens a scope and takes an NDArray calls `NDScope.Anchor`, so does every `[NDAnchored]` method and
the entry point of each fixed site — and `WeaverOperandRootTests` (Build.Analyzer) pins the transform.
Planted-bug check (2026-10-09, the weaver's root injection switched off): the gate failed 90 cases and
named 25 of the 28 fixed gaps (LT11, LT26 and LT27 are short windows the 8-repetition gate does not
always hit); `OperandRootsTests` failed all 37 of its checks.

**How the carve was drawn — and why a red gate is never noise.** Detection is a race the stress
thread wins most of the time, never a false positive: the thread only overwrites buffers it took from
the pool, so a divergence can only come from a kernel touching freed memory. The carve came from
uncarved replays (`python gen_lifetime_oracle.py --uncarved DIR [--bits 20]`, 2 MB and 8 MB operands,
24–160 repetitions, ~600 cases) and a code read of every site: a variant is carved when an operand the
site loses is temporary, whether or not a given replay caught it. Rare sites can still be in the gate
(the sharper thread found LT26 and LT27 there) — when the gate turns red on an unpinned case, it found
one: carve it under a new gap id (LT32 next), and fix it by scoping or anchoring its entry point. Planted-bug check (2026-10-09, clean worktree, the committed corpus, 8
repetitions): removing the `GC.KeepAlive` of np.unravel_index, np.ravel_multi_index, np.argwhere,
np.nonzero or np.flatnonzero turns the gate red — unravel_index and ravel_multi_index throw NumPy's
range errors on poisoned coordinates, while argwhere, nonzero (through `np.where(cond)` too) and
flatnonzero kill the child with an access violation. A draft corpus with smaller masks missed nonzero
and flatnonzero, whose count-then-fill windows are short; the mask family is therefore `8 * N`
(2 MiB of bools). A stress thread that never poisons makes the run INCONCLUSIVE (the control is not
caught), not green.

**Retiring a gap**: fix the site (scope its entry point with `[NDScoped]`, or anchor it with
`[NDAnchored]`), run its `Lifetime_LT<nn>_*` test twice in Release (a single clean run of a
short-window gap proves little), move its id from `GAPS` to `FIXED` in the generator (the rule in
`_site_of` stays: it now pins the cases in the gate), regenerate, add the id to the C# contract's
`FixedGaps` and the site to `OperandRootsTests`, delete its `[OpenBugs]` test, and run the gate. Then
remove the scaled tier's `KnownScaledGaps` entries that name the gap
(`LifetimeScaled_KnownGapsContract` fails until you do) and run the scaled gate.

### Scaled lifetime tier — every op key with large temporary operands (`Fuzz/Lifetime/LifetimeScaled.cs`) — 2026-10-09

**Why.** The lifetime corpus is hand-written: it covers the calls someone listed. The scaled tier
needs no NumPy answer, so it reaches every op key the ordinary and masked-array corpus reaches. For
each op key it takes up to two success cases of distinct layouts (`LifetimeScaled.Select`; it skips
the random, iterator, dtype/text, relayout, error, creation, surface and nditer tiers, whose calls
are not reproducible run to run, return object traces, restate other tiers' calls or only raise; the
index tiers use another case schema). It enlarges their operands and compares the call over
temporaries with the same call over held operands — self-referential, like the leak sweep.

**Scaling.** A corpus operand of a few dozen elements gives a collection nanoseconds. `TryScale`
grows K by 4 from 1 until the call takes 2 ms (`TargetCallMs`) or the largest operand reaches 2 MiB
(`TargetBytes`), with two strategies: a new leading axis of length K, each slice keeping the corpus
layout (strides, offset, broadcast axes, the read-only flag); or, for ops that take one rank only,
K C-ordered copies along axis 0. 0-d and empty operands stay as they are (rebuilt fresh). A strategy
is not used when it raises or when the result grows faster than linearly (4x the scale may give at
most 5x the elements plus 64: an outer product, a full convolution). The reference runs twice over
held operands; two different answers (a random draw, an address) skip the case.

**Masked arrays.** A case of an `ma_*` tier builds each operand the way the masked replay does,
`np.ma.masked_array(data, mask)`, over the scaled data and K copies of the mask's C-order bytes (the
shape the data takes), and runs through `OpRegistry.ApplyMasked` / `ApplyMaskedTuple`; the masked
array, its data and its mask are all temporaries. A masked result is fingerprinted by its mask and by
its data at the UNMASKED slots only: numpy.ma leaves the data under a mask undefined
(`ma.masked_all_like` returns `np.empty_like` memory, which differed in 24 of 24 stressed runs once
the stress thread had poisoned the pool — no lost anchor at all).

**The verdict** is the lifetime tier's, in the same child process (`scaled:<selection file>`, the
parent writes the selection once so a child restarted after a crash does not parse the corpus): the
operand array is built inside the call expression (`InvokeTemporaries`), the stress thread poisons
the operands' pool buckets, and a run whose fingerprint (dtype, shape and SHA-256 of the C-order
bytes of every array in the result, through tuples and masked arrays) differs from the reference,
that raises, or that kills the child is a lost anchor. The same control and Release-only rule apply.

**Gate versus known gaps.** `LifetimeScaled_EveryOpKey` (`[FuzzMatrix]`, 4 stressed calls per case;
1,355 cases over 719 op keys of the ordinary and `ma.*` tiers, 1,242 scaled) holds every case outside
`KnownScaledGaps` to zero divergences, and at least 1,100 cases must scale (a selection or scaling
regression fails it). `KnownScaledGaps` maps each op key whose scaled cases lose an operand to the
OPEN lifetime gap whose site its call reaches, with the path it takes and, where only some of its
cases reach the site, a predicate. It is EMPTY since 2026-10-09: the 21 op keys and 35 cases in the
table below went back into the gate when the operand roots fixed every lifetime gap, and a 96-run
pass over all of them came back clean (2026-10-09: 1,355 cases over 719 op keys, 1,242 scaled, 15 min 47 s). `LifetimeScaled_KnownGapsContract` holds every
entry to a gap that is still open (its lifetime cases are still carved) and that still carves a
selected case; `LifetimeScaled_KnownGaps` (`[OpenBugs]`, 24 stressed calls per case) fails while any
carved case still loses an operand and prints the count per gap. The tier keeps no gap ids of its
own: a site it finds that no gap names gets an LT id with dedicated lifetime cases, because a gap's
pin must not depend on how far a corpus case happens to scale. LT28 came that way.

Mapped until 2026-10-09 (now gate cases):

| Op key | Gap | Path to the site |
|--------|-----|------------------|
| `ndarray.take` | LT01 | `np.take` → `ExecuteTakeKernel` reads the index buffer (IndexError from poisoned indices) |
| `ndarray.put`, `put_selfvals` | LT02 | `np.put` → `PutKernel` reads the index array |
| `take_along_axis` | LT05 | the gather reads the source and the indices |
| `ma.where` | LT07 | `np.where(cond, x._data, y._data)`: the temporary masked operands' data (no frame uses `x` or `y` after their `getmaskarray`) |
| `argpartition` (with an axis) | LT05 | the replay's `np.take_along_axis(operand, …)`; argpartition itself keeps its operand (NDIter holds it) |
| `matrix_norm` | LT09 | `ToFloating`'s `TensorEngine.Cast` of an integer matrix → `NDIter.CopyAs` → `NDIter.Copy(NDArray, NDArray)` |
| `cumsum`, `cumprod`, `out_scan` (flat) | LT12 | `ScanElementwiseFlat` (decimal and float16 scans; `out=` included) |
| `ndarray.searchsorted` | LT14 | the search kernel |
| `dot`, `inner` (vectors) | LT18 | `DotInner1D` (`DotGeneric<decimal>`) |
| `dot_ata` | LT20 | `MultiplyMatrix` → `TryMatMulSimd` → `SimdMatMul.MatMulFloat` |
| `det`, `slogdet`, `inv`, `matrix_power` (n < 0) | LT21 | `ManagedLu` (no backend) |
| `convolve`, `correlate` | LT22 | `SlidingCorrelate` |
| `unique_counts` (integer family, complex) | LT28 | `uniqueCountsFast` → the hash path's `ExtractKeysOnly` |

**What it found (2026-10-09).** Discovery runs at 24 and 96 stressed calls per case found the 21 op
keys above (`ma.where` once the masked tiers joined; a 96-run pass over all 1,320 gate cases is
clean). Most reach open gaps through paths the lifetime corpus did not exercise: decimal and
float16 flat scans, decimal vector dots, a float32 `a.T @ a`, integer `np.linalg.norm`, the `ndarray`
methods, `slogdet` and `matrix_power(n < 0)`, int32 sliding products. Three findings changed the
lifetime tier: (1) LT28, a new site: `np.unique_values` / `np.unique_counts` of integer-family and
complex arrays copy the keys out of the receiver (`ExtractKeysOnly`) after the last use of it;
(2) LT09's site is wider than `np.copyto`: `NDIter.Copy(NDArray, NDArray)` passes only the two
storages on, so every `TensorEngine.Cast` → `NDIter.CopyAs` whose caller does not read the source
again loses it (a probe of the bare cast killed the process; `np.linalg.norm` of an int64 array now
pins it); (3) LT20's site is `MultiplyMatrix` → `TryMatMulSimd`, not `DotNDMDSimdDouble` as the
lifetime tier said (a 2-D·2-D `np.dot` never reaches `DotNDMD`).

**Traps.**
- **Liveness is decided per call site over every later path.** `astype` reads `this.Shape` on its
  non-`'K'` branch, so the JIT reports its receiver live across the cast and `x.astype(np.float64)`
  of a temporary is safe, while `x.TensorEngine.Cast(x, typeof(double), false)` — the same cast, the
  call `np.linalg.norm` makes — loses `x` (probed: 0 of 24 runs against 17 of 24). `np.unique` keeps
  its receiver the same way (its instance `unique` reads `this` on the `return_inverse` branch), so
  its hash-path cases are gate cases while `np.unique_counts` loses the same receiver.
- **A pass is not proof.** Decimal `np.take` / `np.put` / `np.place` / `np.putmask` / `np.where`
  cases reach their gaps' sites but never diverged in 96 runs: at their scaled sizes the window is a
  gather of a few rows, and the stress thread fills a freed buffer from its end. The lifetime
  corpus's dedicated cases are what pin each gap.
- **Attribute a finding before you map it.** The registry's paths were checked with a standalone
  probe: build the operand inside the call (`F(Temp())`), run a stress thread that collects, drains
  finalizers and poisons the operand's pool bucket, and set `DOTNET_TieredCompilation=0`. It split
  `argpartition` (the gather loses the operand 24 of 24 times; argpartition itself 0 of 24) and
  `matrix_norm` (the cast, not the reductions).
- **numpy.ma's data under a mask is undefined.** Compare a masked result by its mask and its
  unmasked data only; hashing the whole `_data` turned `ma.masked_all_like` red every run.
- **The child watchdog is per case** (`LifetimeChildProcess.CaseTimeout`, 5 minutes without a new
  `BEGIN` line). A per-child limit of 10 minutes killed a 96-run discovery in its middle and blamed
  whatever case it had reached.

**Depth.** `NUMSHARP_LIFETIME_SCALED_REPS=N` sets the stressed calls per case (local discovery:
24 → 3 min, 96 → 11 min); `NUMSHARP_LIFETIME_SCALED_GAP=LTnn` narrows `LifetimeScaled_KnownGaps` to
one gap. The nightly `lifetime-scaled` job of `fuzz-soak.yml` runs the gate at 32 on Linux, so a
short window that an edit opens is found within a day.

## Regenerating the corpus

```bash
python test/oracle/gen_oracle.py astype_full      # 13x13 dtypes x 26 layouts (host-sensitive, see above)
python test/oracle/gen_oracle.py cast_boundary    # float32/float64 -> int8/uint8/int16/uint16/int32 at the integer edges, NaN payloads, inf (zero excuses)
python test/oracle/gen_oracle.py binary           # add/sub/mul/divide x NEP50 pairs x pairwise layouts
python test/oracle/gen_oracle.py divmod_power     # floor_divide/mod (bit-exact, F1) + complex power (integer exp bit-exact; non-integer exp Misaligned)
python test/oracle/gen_oracle.py comparison       # ==,!=,<,>,<=,>=
python test/oracle/gen_oracle.py unary            # negate/abs/sqrt/trig/exp/log/...
python test/oracle/gen_oracle.py reduce           # sum/prod/min/max/mean/std/var/argmax/argmin/all/any
python test/oracle/gen_oracle.py where            # np.where(cond,x,y)
python test/oracle/gen_oracle.py creation         # deterministic creators (+ linspace over array ends) + Char proxy
python test/oracle/gen_oracle.py conversion       # array/as*/require/frombuffer/fromstring + errors
python test/oracle/gen_oracle.py multioutput      # full tuple arity + every result slot
python test/oracle/gen_oracle.py iter             # ndindex/ndenumerate/nditer/broadcast TRACES (order gate)
python test/oracle/gen_oracle.py nditer_construct # np.nditer's descriptor construction: casts, copy routes, check order
python test/oracle/gen_oracle.py nditer_protocol  # np.nditer's state contract: scripted pulls, seeks, setters, index, op_axes
python test/oracle/gen_oracle.py axis_args        # every axis argument of every axis-taking function, strict error types
python test/oracle/gen_oracle.py dtype_text       # dtype/scalar/text/tuple result kinds
python test/oracle/gen_oracle.py errors_full      # the raising cells every value generator skips
python test/oracle/gen_oracle.py out_where        # ufunc out=/where= x out layout x mask layout
python test/oracle/gen_oracle.py place            # np.place(arr,mask,vals)
python test/oracle/gen_oracle.py matmul           # T8 linalg: matmul/dot/outer (gufunc shapes, C/F layouts)
python test/oracle/gen_oracle.py specials         # IEEE special-value parity (nan/±inf/±0/subnormal/max)
python test/oracle/gen_oracle.py nan_order        # float add/multiply NaN-operand order (win-amd64), NaN payloads raw
python test/oracle/gen_oracle.py reduce_start     # how reductions/scans/products START, via the sign of a zero result (carve: _rs_carved)
python test/oracle/gen_oracle.py sum_identity     # np.sum's identity start, dtype= loops, and the flat add.reduce schedule (np.setbufsize 16 / 32)
python test/oracle/gen_oracle.py varstd           # np.var / np.std as NumPy's _var / _std: layouts, ddof, dtype= loops, specials, np.setbufsize fills
python test/oracle/gen_oracle.py nanvarstd        # np.nanvar / np.nanstd as NumPy's nanvar / nanstd: NaN patterns, ddof, dtype=, fills, empties
python test/oracle/gen_oracle.py mean_loops       # np.mean as NumPy's _mean: layouts, dtype= for every loop, empties, specials, fills
python test/oracle/gen_oracle.py nanmean          # np.nanmean as NumPy's nanmean: NaN patterns, dtype= for every loop, fills, empties
python test/oracle/gen_oracle.py clip_ufunc       # np.clip as a ufunc: broadcast bounds, out=, where=, overlap, the float loop
python test/oracle/gen_oracle.py power_fast       # np.power's float loops: the stride-0 fast path on every route, float16 powf, float_power
python test/oracle/gen_oracle.py arange_full      # np.arange as PyArray_ArangeObj: float / int / Python-int ramps, the length's edges, errors
python test/oracle/gen_oracle.py weak_scalar      # NEP 50 Python scalars: comparisons + binary ufuncs, every route, long-array vector loops, stores
python test/oracle/gen_oracle.py reduce_kwargs    # reductions through their NumPy-shaped overload: out=, where=, axis forms, prologue errors
python test/oracle/gen_oracle.py minmax_kwargs    # the max / min family with out= / initial= / where=: loops, casts, fills, run cuts, errors
python test/oracle/gen_oracle.py precision        # truthful-vs-precise (adversarial accumulation; needs mpmath)
python test/oracle/gen_oracle.py products         # CBLAS product family values (inner/vdot/vecdot/matvec/...)
python test/oracle/gen_oracle.py fft              # np.fft.* — 1-D/N-D/hermitian transforms + freq/shift helpers
python test/oracle/gen_oracle.py random_parity    # seeded np.random stream bytes (portable + host-libm files)
python test/oracle/gen_oracle.py polyeval         # np.polynomial.* evaluation family (module-qualified keys)
python test/oracle/gen_lifetime_oracle.py         # the lifetime gate + its carved gaps (Fuzz/Lifetime/corpus/; --uncarved DIR [--bits 20] to re-classify)
python test/oracle/gen_oracle.py polyseries       # np.polynomial.* additive family + polyutils + the module constants
python test/oracle/gen_oracle.py polycalc         # np.polynomial.* calculus family ({p}der / {p}int, every parameter)
python test/oracle/gen_oracle.py polyalgebra      # np.polynomial.* series algebra (+ the host-pinned polyalgebra_parity tier)
python test/oracle/gen_oracle.py polyvander       # np.polynomial.* Vandermonde family ({p}vander / {p}vander2d / {p}vander3d)
python test/oracle/gen_oracle.py polyroots        # np.polynomial.* companion / roots (+ the host-pinned polyroots_parity tier; needs OPENBLAS_NUM_THREADS=1)
python test/oracle/gen_index_oracle.py            # the four index_* corpora (seed pinned 20240626)
python test/oracle/gen_viewflags_oracle.py        # the array-object oracle: view_flags / out_flags / shape_args / array_args + corpus/gaps/ (carve: _gap_of)
python test/oracle/gen_surface_oracle.py          # surface + corpus/gaps/surface_gaps.jsonl: the APIs the coverage inventory listed as available but unproven (carve: _gap_of)
python test/oracle/gen_ma_surface_oracle.py       # ma_surface + corpus/gaps/ma_surface_gaps.jsonl: the numpy.ma functions the inventory listed as available but unproven (carve: _gap_of)
python test/oracle/gen_relayout_oracle.py         # relayout / relayout_host + corpus/gaps/relayout*_gaps.jsonl: every corpus cell's missing ndarray kinds (run LAST: it reads the other tiers)
python test/oracle/gen_nan_oracle.py              # nan.jsonl — NaN parity grid (standalone; complex bit-exact)
python test/oracle/fuzz_random.py 1234 2000 random_smoke.jsonl
dotnet run test/oracle/gen_decimal_oracle.cs      # Decimal tiers (independent C# System.Decimal oracle)
```

The authoritative full mode list is the unknown-mode message in `gen_oracle.py`; it includes
`conversion creation multioutput iter dtype_text out_where errors_full` plus every value/parity
mode shown here.
Regeneration is deterministic: rerunning an untouched mode must produce a zero corpus diff.

The **`fft` tier** (`fft.jsonl`, 2,000 cases) gates the managed pocketfft engine
(`src/NumSharp.Core/Fourier/`): the 1-D core (`fft`/`ifft`/`rfft`/`irfft`) + hermitian
(`hfft`/`ihfft`) + the N-D forms (`fft2`/`ifft2`/`fftn`/`ifftn`/`rfft2`/`irfft2`/`rfftn`/`irfftn`)
+ helpers (`fftfreq`/`rfftfreq`/`fftshift`/`ifftshift`), swept over dtype, `n`/`s`
{default/truncate/zero-pad/prime-13 Bluestein}, `norm` {backward/ortho/forward}, `axis`/`axes`, and the
memory layouts {C, F, strided, reversed, transposed, broadcast-read}. **float64/complex128/int/bool are
bit-exact** with NumPy 2.5.4; **float32/float16 are the one documented divergence** (F1 above) —
NumSharp has no complex64, so it promotes to double (values = the correctly-rounded double result).
A generator note that bit: NumPy's 2-D forms default `axes` to `(-2,-1)` but treat an *explicit*
`axes=None` as all-axes (fftn), so the generator OMITS a `None` `s`/`axes`/`norm` to exercise each op's
real default — which is exactly what NumSharp's null-coalescing (`axes ?? {-2,-1}`) mirrors.

Char rides the applicable NumPy modes automatically (`char_tier` appends uint16-proxy cases
relabelled to `char` into 18 ordinary tier files — arith/divmod/comparison/unary×2/bitwise/reduce/
scan/stat/manip/sort/tail/astype/where/logic/matmul/rounding/copyto); creation and conversion append
their own proxy rows, for 20 Char-bearing files total. There is no separate `char` mode.
Decimal is the one dtype with no NumPy analog, so it has its own C# generator (the last line
above) rather than a `gen_oracle.py` mode.

Then `dotnet build` (copies the corpus to output) and run:

```bash
dotnet test --filter "TestCategory=FuzzMatrix&TestCategory!=CpuProfileReplay"   # the differential gate (runs every CI)
dotnet test --filter "TestCategory=CpuProfileReplay"    # the gate under every CPU profile (runs every CI, in its own job)
dotnet test --filter "TestCategory=OpenBugs&ClassName~FuzzCorpusTests"   # known-failing repros
```

The nightly **soak** (`.github/workflows/fuzz-soak.yml`) sweeps one fixed seed plus nine fresh random
seeds, 200K cases each (~2M cases/night, ~1.8M of them new draws). The generator is deterministic, so
the fixed seed replays an identical corpus every night: a deterministic canary, and a `source_sha256`
in the uploaded evidence that should repeat until the generator or the NumPy pin changes (a new value
means NumPy answered differently on that runner). A divergence prints a shrunk minimal repro — copy it
into `corpus/regressions/` so `FuzzRegression` pins it on every CI thereafter.

### Coverage join — per-API parity evidence

The API coverage tool (`coverage/generate_coverage.py`, the "NumPy API Coverage & Support" dashboard)
joins every committed contract of this corpus — plus the `.npy`, flags and layout oracles in
`test/NumSharp.Tests/` — onto the catalog row of the API it exercises, so each NumPy API reads
**available** (the compiled surface has it) and, separately, **oracle-verified** (committed NumPy output
replays against it here). The join lives in `coverage/oracle_evidence.py`; the reviewed table is
`coverage/oracle_map.json`. It is STRICT, and that has two consequences for anyone adding corpus cases:

* **A new op key must resolve.** Bare keys resolve to `np.<key>` first (then `np.linalg`/`np.fft`/
  `np.random`, then a NumSharp-only `np` row); dotted keys by namespace (`ndarray.`, `emath.`, `ma.`, the six
  polynomial bases). Anything else — a variant suffix (`std_ddof`), a parameter-driven key
  (`out_binary` + `params.ufunc`), a protocol (`get`/`set`) — needs a `fuzz.keys` entry, or the coverage
  generator fails naming the key. Entries that go unused, or merely repeat the automatic rules, fail too.
* **A new corpus file must be replayed.** A `*.jsonl` no replay suite (`FuzzCorpusTests*.cs`,
  `IndexOracleTests.cs`) names as a string literal fails the join: its contracts would prove nothing.
  Files run through `RunHostLibmCorpus(...)` are discovered as host-pinned automatically; other pinned
  tiers are declared under `host_pins`.

Aliases mirror `OracleSurfaceCoverageTests`' `EquivalentAliases`/`NdarrayAliases`/`MaAliases` (a Python
test fails if a C# alias has no counterpart), plus an automatic identity rule: a row credited to the SAME
NumSharp member as a gated row, whose NumPy object is the SAME object (`np.acos is np.arccos`), shares its
contracts. Gate: `python -m unittest discover -s coverage -p 'test_oracle_evidence.py'`.

## Documented divergence ledger (Misaligned / known bugs)

Two mechanisms, both loud: a **registry excuse** (`MisalignedRegistry` classifies the divergence at
replay time — counted + printed per tier) and a **corpus carve** (the cell is deliberately absent
from the green corpus, with a comment at the carve site and an `[OpenBugs]` pin reproducing the
bug). Every excuse branch is scoped to its exact (op set × dtype × kind) cell — a regression in a
neighbouring cell fails the gate — and `MisalignedRegistryTightnessTests` (OpenBugs.FuzzGate.cs)
pins each scope with paired not-excused/still-excused cases. "Hits" = excused-case count in the
2026-07-07 full-gate sweep (83/83 green, net10.0+net8.0); a 0-hit branch is live code kept as a
guard and a removal candidate once confirmed dead.

### Table 0 — divergences found by the result-kind / error / iterator tiers

Added with `iter.jsonl` (4,611), `dtype_text.jsonl` (2,618), `multioutput.jsonl` (64) and
`errors_full.jsonl` (688). Every
row is scoped in `MisalignedRegistry` branches K1–K9, so each is counted and printed on every run.

| Finding | Where | Status |
|---|---|---|
| `np.nditer(0-d, external_loop)` → `it[0]` **kills the process** (AccessViolation): `GetInnerLoopSizePtr` reads `Shape[-1]` | `np.nditer.cs` indexer | **FIXED** — 0-d answered directly, as `NDIterTyped.ReadInnerLoop` already did |
| `order='A'` over a transposed 3-D operand picks a different axis ordering than NumPy | K1 | **FIXED** — `'A'` is NumPy's FORCED order (Fortran when every operand is F-contiguous, else C; `npyiter_apply_forced_iteration_order`), resolved in `NDIterRef.Initialize`; the carve is gone |
| `external_loop` coalesces fewer dimensions → more/shorter chunks (values agree, chunk lengths do not) | K1 | **FIXED** (2026-09-03, `NDIterCoalescing.CoalesceAxesIterationOrder`) |
| `isscalar(0-d array)` → True, NumPy False | K2 | known bug |
| `nonzero(0-d)` returns a tuple, NumPy raises | K3 | **FIXED** (2026-11-05) — np.nonzero of a 0-d array raises NumPy 2.x's ValueError for every dtype (parity QA-02, `2840e5a5`), a bool operand with NumPy's longer text (the `arr[nonzero(cond)]` hint); the nine `nonzero_all/scalar_0d/*` cases compare type and text; excuse deleted |
| complex-input ufunc rejection (cbrt/floor/ceil/trunc/deg2rad/rad2deg/floor_divide/mod) | K4 | **FIXED** — each `Default.<Op>` guard now raises NumPy's exact `TypeError("ufunc '<name>' not supported for the input types…")` (mod→'remainder') instead of a kernel `NotSupportedException`; excuse deleted |
| …and the rejection on a **zero-size** complex operand | K5 | **FIXED** — the K4 guard keys off the input DTYPE, not the data, so a zero-size complex operand is rejected too (NumPy validates the loop, not the data); excuse deleted |
| `power(bool, negative int)` misses the integer-power guard | K6 | known bug |
| `power(int, negative int)` trips `Debug.Fail("index < Count, Memory corruption expected")` instead of NumPy's ValueError — in Release that path has no assert | K8 | known bug (memory safety) |
| `result_type(mixed signed/unsigned, 0-D operand)` throws instead of resolving | K9 | known bug |
| NEP50 weak-scalar reached via the error path (int64+uint64 succeeds where NumPy refuses). Not for `clip_pyint`, `clip_ufunc` or `trapezoid`: their 0-d operands are never weak scalars (trapezoid's are `y` and `x`; with the old axis error planted back, K7 excused 12 of its 78 axis-outside-`y` cases, 2026-10-05) | K7 | **RETIRED** 2026-11-03 (parity QA-05: only a C# literal is weak, a 0-D array promotes fully, as in NumPy). It was also swallowing six `reduce_kwargs` prod cases whose 0-D operand is a `where=True` mask: those are np.prod's documented algorithm-order divergence (the plain axis product `IsTrueScalarMask` routes them to) and now have their own narrow branch |
| ufunc `out=` on a read-only **broadcast** view (983 cases) | K10 | **FIXED** — `ThrowReadOnly` now raises NumPy's exact `ValueError("output array is read-only")` (was `NumSharpException`, same text) so these pass without an excuse; the write-through was already prevented by `ThrowIfNotWriteable` |
| `isnan` into a **strided bool `out`**: results land on the wrong elements (contiguous out is correct) | K12 | known bug |
| `exp(1.0f)` in a (4,5) float32 array returns `0x402df854` from `np.exp(x)`, `np.exp(x, out)` and `np.exp(x, out, where)` alike, while NumPy **and the committed `unary.jsonl` expectation for the same values/shape/dtype** say `0x402df855` — the unary tier is green, so the same op on the same data disagrees depending on how the array was built | K11 | **open question** |

`out=`/`where=` results that are *clean*: no out-of-window writes in any layout (strided / offset /
negstride / F / transposed all keep the bytes outside the view intact), and masked-off slots retain
their prior contents in every one of the 882 `where=all_false` cases.

**Findings from the 2026-08-21 surface-completeness expansion:** all newly exposed product defects
were fixed with their corpus cells retained as hard regression proofs: `angle(deg=True)` 0-D
float-tier widening · `full_like` selecting the fill value's CLR dtype · integer `linspace`
truncating instead of flooring · Char ones/eye/identity writing `'1'` (0x31) ·
`ascontiguousarray`/`asfortranarray` failing NumPy's ndim≥1 scalar contract · einsum's internal
order materialization leaking that public scalar promotion into a `()` contraction result. The one
algorithmic remainder is complex `corrcoef`: the complex true-division itself is now BIT-EXACT
(`ComplexDivideNumPy` ports NumPy's `CDOUBLE_divide` Smith's algorithm), so corrcoef's residual comes
solely from `cov`'s managed complex GEMM (`np.dot`) — it has its own ≤2-ULP branch scoped to that GEMM
instead of hiding under the broad complex-unary envelope.

### The 2026-09-18 coverage expansion (phases P0–P3)

The assertion-kind and parameter axes were systematically widened; every cell below is now GATED
(surface + applicability), not just present.

**New tiers.** `instance.jsonl` (5,410 — the whole `ndarray.*` INSTANCE surface, row G0: dual-form
methods through their instance defaults, instance-only members `item`/`tobytes`/`view`/`getfield`/
`byteswap`/`__len__`, the D4 property reads `T`/`mT`/`real`/`imag`/`flat`/`nbytes`/`itemsize`/
`ndim`/`size`/`strides`, `nonzero`'s tuple, and the IN-PLACE mutators `sort`/`fill`/`put`/`resize`
compared as **[post-call view, post-call whole base buffer]** — the out_where two-slot contract, so
a mutator writing outside a strided view's window is caught; op keys carry the `ndarray.` prefix and
`MisalignedRegistry` strips it so the shared excuses apply) and `emath.jsonl` (327 — the scimath
module promoted into the corpus: the real→complex promotion DECISION over the complex128/float64
lanes; int8/16/uint16/float32/float16 promote to NumPy's complex64 and stay sibling-owned, #569).

**Widened tiers.** `out_where.jsonl` +240: `out=` beyond the elementwise ufuncs — `out_scan`
(cumsum/cumprod; complex cumPROD carved exactly as nanscan carves it), `out_round`, `out_clip`
(scalar 0-D bounds; the read-only broadcast out refusal included), `out_nanarg` (nanargmax/
nanargmin). `params.jsonl` +288: the §C1 multi-axis cells — `axes` int[] for the reductions with a
tuple-axis overload (median/average/nanmedian; sum/prod/min/max have NO int[] overload yet — a
tracked feature gap the applicability matrix warns on, deliberately NOT generated). `errors_full.jsonl`
714→801 over 22→50 distinct messages: curated §B1 recipes (reshape rejection family, expand_dims OOB
both signs, flip axis/repeated-axis, matrix_transpose ndim, take/put OOB + float-index dtype
rejection, partition kth OOB, percentile/quantile q-range, linalg 1-D/non-square/float16 validation,
fft n-guard). `nan.jsonl` 120→176: the §B3 BINARY special-pair CROSS grid (FLOAT_VALS × FLOAT_VALS,
both NaN signs) over 19 f64/f32 ops + a 13-op f16 subset (the widen-compute-narrow/bit-level lanes)
+ 5 complex128 binaries against a rolled grid.

**Schema addition — `operand.writeable`.** `layout_catalog.describe()` now serializes
`"writeable": false` for a read-only view whose read-onlyness the strides CANNOT convey — a
SAME-SHAPE `np.broadcast_to` keeps ordinary strides — and `FuzzCorpus.Reconstruct` clears the flag
via the public `setflags(write: false)` route. This closed a REAL gate hole: since the K10 excuse
deletion (60024b44), the 293 one-D `out=broadcast` refusal cells reconstructed WRITEABLE, NumSharp
computed a result where NumPy raises, and the OutWhere tier had been silently red. Emitted only when
False, so every pre-flag corpus row stays byte-identical.

**Real bugs found + fixed by the new coverage** (each with its corpus cells retained as regression
proof): `np.trace`/`ndarray.trace` promoted **unsigned** narrow lanes (uint8/uint16/Char) to int64
where NumPy's add.reduce rule gives **uint64** — the pre-existing trace corpus covered only signed/
float lanes, so the wrong dtype AND wrong wrap point were invisible (`DirectILKernelGenerator.Trace`
both maps fixed); `ndarray.flat` over a **0-d** array returned 0-d where NumPy yields shape (1,);
`np.fmod` with a complex operand leaked the kernel `NotSupportedException` instead of NumPy's
verbatim no-loop `TypeError` (fmod landed after the K4/K5 sweep and missed the guard); `np.take`
mode='raise' OOB said "for axis with size" — NumPy says "for axis {n} with size" on an axis take
and drops the clause entirely on a flat one (both spellings now exact); `ndarray.item()` on size>1
and `__len__()` on 0-d now raise NumPy's verbatim texts ("can only convert an array of size 1 to a
Python scalar" / "len() of unsized object").

**New/extended excuse branches** (Table 1 additions): *argsort tie order* — NumPy's default
introsort is UNSTABLE, so ±0.0/duplicate ties resolve arbitrarily while NumSharp's radix argsort is
stable; excused ONLY when `ArgsortPermutationsEquivalent` re-derives from the operand bytes that
both index vectors are in-range permutations selecting pairwise IEEE-equal values (the main sort
tier uses distinct values and never reaches it). *K13 extended to `out_clip`* — clip IS
maximum(minimum(x, hi), lo), so a ±0-sign result inherits the same non-contractual lane-dependence;
still guarded by every-diff-is-a-pure-±0-flip. **Withdrawn 2026-10-03:** the out_clip ±0 was never lane
noise. It is NumPy's const fast path for scalar float bounds, which keeps the element on a tie, and the clip
kernel now ports it. The 10 out_clip cells whose NumPy result holds a -0.0 are held bit-exact, and out_clip is
out of K13 (see the `clip_pyint` section). The `ndarray.`/`emath.` prefixes are stripped at
`Classify` entry (the `ma.` convention), so instance/emath spellings ride the shared branches.

**New gates.** `OracleSurfaceCoverageTests` now reflects ALL 8 `[ModuleName]` facades: `ndarray`
(lowercase = NumPy-named and must be corpus/`ndarray.*`-covered or classified; PascalCase = C#
infra by convention; the property row included), `np.emath` (100% corpus-covered — no
classifications allowed), `np.ma` (`ma.*` keys + aliases + sibling ledger), `np.dtypes` (the 29
class properties, DTypes-suite-owned), each with the stale-classification self-retirement rule.
`OracleApplicabilityTests` is the plan's §M1–M3 mechanization: a 22-row declarative manifest of
(group × assertion-kind) cells — Enforced cells assert op-count floors (MinCases-style ratchets),
Warn cells PRINT their missing ops (the driven checklist for the next session), NotApplicable
requires a reason and fails if coverage appears anyway; kinds a row omits are covered by its
one-line `InapplicableNote`. Applied kinds are computed from the corpus itself (out_* vehicle keys
credit the ufunc named in their params; masked kinds normalize to array/tuple).

### The dtype-spread validation (2026-09-18, follow-up pass) — "do all oracles cover all 15 dtypes?"

A full per-op × dtype scan of every committed corpus (612 op keys) answered the question and made
the answer a GATE. The model: the NumPy corpus expresses 13 dtypes directly, **Char** rides the
uint16 proxy weave, **Decimal** rides the independent C# oracle (`decimal_*.jsonl`) — and a dtype
counts as covered for an op when it appears as an operand of a value OR error cell (a gated
rejection IS coverage of the combination).

**Axes widened by the scan** (all bit-exact on regeneration — no new NumSharp bugs, which is
itself a result: the char instance weave alone re-proved Char ≡ uint16 across ~50 instance
methods, in-place mutators included):
`instance.jsonl` 5,414→9,463 (8→13 dtypes + `char_tier("instance")` — the whole tier re-runs on
the proxy, dedicated dot/searchsorted/choose + resize jobs included; `_relabel_dtype` now recurses
into tuple `slots`, without which every char in-place mutator kept "uint16" slot dtypes and failed);
`modf.jsonl` 128→208 (the 59f99320 per-width promotion made every non-complex lane computable —
the old 4-dtype list predated it; + `char_tier("modf")`); `nanreduce.jsonl` +4,150
(nanpercentile/nanquantile integer/bool lanes — legal NumPy, degenerates to percentile; the
generator's NaN-laced float pool would RAISE at construction for unsigned/bool, so integer lanes
get an int64-built modular-astype pool — a float→uint astype is C-undefined and must never seed an
oracle); `emath.jsonl` 329→482 (unsigned lanes — no negatives means the `any(x<0)` trigger never
promotes, and `|x|>1` cells that would land complex64 auto-skip); `out_where.jsonl` +168
(float16/uint8 lanes through out_scan/out_round/out_clip/out_nanarg); `ndarray.view` gained the
int16/uint16/uint32/uint64 same-size reinterpret pairs.

**The gate** — `OracleCoverageStrengthTests.EveryOrdinaryOp_MeetsItsDtypeSpreadFloor` (same file
skips as the case-count gate: host pins, `index_`, `ma_`): every op must reach **≥ 4 distinct
dtypes** or carry a one-line entry in `FixedDtypeOps` (61 reviewed reasons in five classes:
fixed-output generators — windows/fftfreq/index-coordinate builders; dtype-axis-in-PARAMS —
can_cast/promote_types/min_scalar_type sweep dtype pairs the operand metric cannot see; PRNG
protocol; the host-pinned LAPACK/CBLAS f32/f64/c128 family; variant keys whose primary op carries
the axis — modf-tuple/std_ddof/average_returned; plus per-op semantics like einsum's small-exact
lanes and unique_values' [Misaligned] hash-order carve). The ledger is self-retiring BOTH ways: an
entry whose op vanished or whose spread grew past the floor fails. Rule 2 is 15 per-dtype GLOBAL
op-count floors (bool 298 … char 216 … decimal 117 … complex128 369 — ~95 % of the post-widening
spread), so a regeneration that silently drops a dtype axis turns the gate red.

**The sibling oracles' posture** (validated, no changes needed): the **.npy format oracle** covers
every expressible dtype map entry incl. `<U1`/Char, big-endian variants and the `<c8` widening,
with Decimal's rejection itself gated; the **advanced-indexing oracle** carries a dedicated
13-dtype tier (`index_dtype.jsonl`, 8 cases each) + a setter-dtype tier; the **flags** and
**layout-parity** oracles spot-sweep all 13 NumPy dtypes (×6 / ×1-6) around an int64/f64 bulk —
correct for their contract, since flags/view semantics depend on itemsize, not lane type (Char and
Decimal behave as uint16/16-byte lanes; the flags oracle is under active work in a parallel
session). **Decimal** remains gated exclusively by `decimal_*.jsonl` (124 op keys) — by design,
per the decimal-coverage expansion; ops absent there raise or ride shared engine paths, and
widening that set is C#-oracle work tracked in its own memory topic.

### Table 1 — live `MisalignedRegistry` excuse branches

**Intended / algorithmic differences (permanent):**

| Excuse class | Scope | Hits |
|---|---|---|
| ~~NEP50 weak-scalar: 0-D operand promoted weakly~~ RETIRED 2026-11-03 (parity QA-05: a 0-D array operand promotes fully, as NumPy's; only a C# literal is weak) | any multi-operand op × Dtype kind, 0-D operand present | 0 |
| reduce_kwargs np.prod with a 0-D `where=True` mask: the plain axis product's algorithm order (np.prod's documented divergence, reached through `IsTrueScalarMask`) | `reduce_kwargs` × `where_zerodT` × prod × float-family Value | 6 |
| **F1** `np.fft(float32/float16)`: NumPy returns complex64/float32/float16, NumSharp complex128/float64 — a dtype-ONLY divergence (values = the correctly-rounded double result; bit-verified `fft(x32) == fft(x32.astype(f8))`). NumSharp has one complex type. The unnameable complex64 is routed to a Dtype divergence by `CompareArray`. Contractual dtypes (float64/complex128/int/bool) are bit-exact; the helpers never diverge | 14 fft transforms × {float32,float16} input × Dtype kind | 516 |
| unary ~ULP (transcendental/magnitude algorithm difference) | single-operand × Value, every diff ≤2 ULP — **EXCEPT exp/log/sin/cos/rad2deg/deg2rad at a float32 result, which are gated bit-exact** (see below) | 563 |
| complex unary within 3 ULP (full NumPy-algorithm port) — FINITE interior only; the NaN SIGN of these ops is now compared **raw-byte** (`ComplexNanContractOps`, `BitDiff.Compare(nanBitExact:true)`) and a pure NaN-sign / signed-zero flip HARD-FAILS via `DiffHasSignFlip` before any ULP excuse runs (NumSharp reproduces NumPy 2.4.2 win-amd64 / MSVC UCRT NaN signs bit-for-bit) | complex unary × Value, ≤3 ULP, no sign flip | 11 |
| complex arccos/arccosh/sinh/cosh (+ sin/cos routing through sinh/cosh) pathological FINITE edge (sub-DBL_MIN denormal-real flush / \|x\|∈[710,710.13] overflow boundary) — the former "cos/sin NaN zero-sign" regime is GONE (now byte-exact) | those ops × complex × Value, finite | 0 |
| complex corrcoef: `cov`'s managed complex GEMM vs zgemm (division itself is now bit-exact) | corrcoef × complex input/result × Value, ≤2 ULP | 1 |
| complex add/subtract within 2 ULP (FMA contraction) | add/subtract × complex × Value, ≤2 ULP | 0 |
| complex power, NON-integer/complex exponent ~ULP / gross inf-NaN edge (Complex.Pow vs npy_cpow's host cpow) (F5, ledger L6) — INTEGER exponents are now BIT-EXACT (ComplexPowNumPy ports npy_cpow's exact repeated-multiplication branch), so this is scoped OFF integer exponents | power × complex × non-integer exponent × Value, ≤512 element-magnitude ULP or non-finite | 30 |
| reduction summation/two-pass precision (algorithm order) — np.sum only: np.prod left it on 2026-11-12 (the owner's D25, reversing NL3 / D24 "Keep SIMD lanes": every float product is NumPy's sequential multiply.reduce, `Math/np.prod.SequentialOrder.Test.cs`), so a prod value divergence fails the gate; np.var / np.std / ndarray.var / ndarray.std are NumPy's `_var` / `_std` since 2026-10-05 and no longer reach it (the `varstd` tier), and np.mean / ndarray.mean are NumPy's `_mean` since the same day (the `mean_loops` tier, plan X9: it had hidden a broadcast uint64 mean read through a wrapping integer sum); `ma.var` / `ma.std` / `ma.mean` / `ma.anom` are numpy.ma's statements since 2026-10-06 and left it too (`IsMaVarStd` / `IsMaMean` deleted, plan [api-parameter-parity.md](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/api-parameter-parity.md) A6) | sum × float-family result (Half/Single/Double/Complex) × Value | 106 sum + prod (2026-10-06; 358 before A6); prod excluded since 2026-11-12 |
| complex reduction/scan NaN ordering/propagation differs | reduce+cumsum/cumprod × complex × Value, diffs must contain a NaN token | 35 |
| decimal std last digit (independent 28-digit sqrts) (ledger L7) — 13 since 2026-10-05: the AXIS std carries 28 digits now (it rounded the variance through a double before, and the oracle replicated that), so it meets the same last-digit difference as the flat one | std × Decimal × Value, ≤1 unit in the 28th significant digit | 13 (2026-10-05) |
| **S1** expm1 inside `[-ln 2, ln 1.5]`: Sun's `s_expm1` against the UCRT's undocumented in-band polynomial (`NDLog1pExpm1Math`, parity QA-22, 2026-11-05). Outside the band expm1 is the UCRT's own `exp(x) - 1`, bit-exact; log1p left S1 the same day (the UCRT's log1p is Goldberg's correction over its `log`, modelled bit-exact, `UcrtModelExactKernels`), and the absolute ~ulp(1) envelope the old `Exp(x)-1` / `Log(1+x)` compositions needed is gone | expm1 × Value, every diff ≤2 ULP (float32 ≤3) | 20 (before QA-22) |
| logaddexp2: .NET's `double.Exp2` / `float.Exp2` (= `Math.Pow(2, x)`) one ULP off the UCRT's `exp2` / `exp2f` on ~0.02% / 0.04% of inputs (ucrtbase's own exp2 matches NumPy on every probed input; Core takes no P/Invoke). logaddexp left the branch on 2026-11-05 (parity QA-32: its log1p is the UCRT model, so it is bit-exact, the cancellation regime included) | logaddexp2 × Value, every diff ≤2 ULP | — |
| ~~**S2**~~ RETIRED 2026-11-05 (parity QA-20): fmax/fmin ±0-tie sign at NumPy's scalar positions. NumPy's float fmax / fmin keep the second operand inside whole AVX2 vectors and take the UCRT's +0 / -0 everywhere else (a reversed float32 operand runs every element through the C library), and NumSharp now follows NumPy's call plan (`Default.FMaxFMin.Positions.cs`); K13 dropped fmax / fmin the same day | — | 0 |
| **S3** complex matmul/dot/outer infinite-operand product: C99-unspecified complex-inf (zgemm `(nan,nan)` inf-recovery vs managed `(inf,nan)`) | matmul/dot/outer × complex × Value, every diff non-finite | 9 |
| **P1** prefer-precise: diverges from NumPy TOWARD the correctly-rounded truth — parity debt (port NumPy's algorithm), never a win | truth-bearing × Value, all diffs not-less-truthful, some strictly closer | 9 (2026-10-05) |
| **P2** prefer-precise: diverges within truth-equivalence slack (neither side less accurate) | truth-bearing × Value, all diffs ≤ max(4×dNPY, dNPY+8) ULP-vs-truth | 1 (2026-10-05) |
| **R1** rnd transform ~ULP: chisquare/wald/noncentral_f/dirichlet compose their draws with a slightly different arithmetic ordering than NumPy's C (stream bit-identical — a stream slip is gross and still fails) | rnd × those 4 dists × Value, ≤8 ULP (32 for wald) | 12 |

**Known bugs (tracked for fix — remove the branch when fixed), truth-adjudicated:**

| Excuse class | Scope | Hits |
|---|---|---|
| **P3** precision-loss (known): negative-stride reduction accumulation (sum/mean: 11–32 ULP where NumPy is EXACT on the same reversed view — no hit since the exact flat add.reduce of 2026-10-04) + f32 deep product contraction (inner/tensordot K=2049, 1–2 ULP past the prefer-precise slack vs BLAS sgemm). The f32 var/std accumulation clause (55/26 ULP vs truth where NumPy sits at 3/2) and var/std on the reversed view are gone: np.var / np.std are NumPy's `_var` since 2026-10-05, bit-exact on the precision tier | truth-bearing × Value × (negstride sum/mean, or Single product family), every diff ≤256 ULP-vs-truth | 2 (2026-10-05) |

**Narrowed: the NumPy-ported float kernels are no longer excused.** `NDFloatMath` ports the kernels NumPy
2.5.4 actually runs — `simd_exp_FLOAT`, `simd_log_FLOAT`, `simd_sincos_f32`, `simd_tanh_f32`/`simd_tanh_f64` — and
`rad2deg`/`deg2rad` now form their constant at float precision like NumPy's macros. Each agrees with NumPy 2.5.4 on
**all 2³² float32 inputs** (verified by a chunked-checksum sweep over the entire bit space, through both the SIMD and
scalar paths), so the blanket unary-ULP branch now skips `exp`/`log`/`sin`/`cos`/`tanh`/`rad2deg`/`deg2rad` at a
float32 result and any divergence there fails the gate. The `numpy_f32_kernels.jsonl` tier (140 cases) feeds each kernel the inputs that
discriminate — every NaN spelling, exp's saturation boundaries ±1 ULP and its subnormal-output band, log's
1/sqrt(2) mantissa split and 2^100 subnormal rescale, the quadrant seams and BOTH Cody-Waite libc cutoffs for the
trig pair, tanh's 32 subinterval seams ±1 ULP and its saturation cut, and each NumPy-documented worst-error
input — and `OpenBugs.FuzzGate.cs`'s B8 tests pin the carve-out from both sides (the ported ops, and log1p at float32 /
float64 since parity QA-22, must NOT be excused; expm1/exp2/arctan still must be). Deliberately still excused: every float16 loop (NumPy's separate
`loops_half` kernels) and float64 exp/log/sin/cos (the platform's scalar `npy_*`), which already agree bit-for-bit
here anyway.

**`tanh` is carved out at float64 too — the only op that is.** NumPy ships its own table-driven tanh at BOTH widths
(`loops_hyperbolic`), so `Math.Tanh` diverged on 8.1% of f8 inputs where the other kernels' f8 loops already agreed.
`NumPyPortedFloat64Kernels` holds that one name, and the **`numpy_f64_kernels.jsonl`** tier (24 cases) sweeps the
same layouts over the f8 subinterval seams, the saturation cut, ±0/±inf/NaN and the int32-and-wider dtypes that
promote INTO this loop. float64 tanh is verified over 4.83 billion values — 2³² covering every sign × exponent ×
2²⁰ mantissa prefix, plus 5.4×10⁸ full-width splitmix64 patterns — not exhaustively, which f8 does not admit.

**Measured, still divergent, NOT ported** (so the envelope still covers them): `exp2` float32 0.04% / float64
0.02% of inputs, 1 ULP; and `expm1` inside `[-ln 2, ln 1.5]`. Until parity QA-22 (2026-11-05) NumSharp computed
`expm1`/`log1p` as `Exp(x)-1` / `Log(1+x)` (31.1% / 30.7% and 33.6% / 15.1% of inputs off, catastrophic for small
|x|: `expm1(1e-8)` returned 0, `expm1(-0.0)` → `+0.0`). Both now model the UCRT routines NumPy calls
(`NDLog1pExpm1Math`): `log1p` / `log1pf` are Goldberg's correction over the UCRT's `log` / `logf`, bit-exact on 320,000
probed inputs per dtype and on 100,000-element grids, so log1p is carved out of the blanket at both widths
(`UcrtModelExactKernels`); `expm1` is the UCRT's own `exp(x) - 1` (`expf(x) - 1f`) outside the band, bit-exact, and
Sun's `s_expm1` inside it, where the UCRT runs an undocumented polynomial no public formula reproduces (58% / 57% of
in-band inputs equal, ≤2 / ≤3 ULP). Also still excused: the float16 loops, 17 differing values across all 65,536. The
**`specials` tier** DRIVES expm1/log1p into the small-|x| band the ordinary pools never reach (subnormal / tiny / -0
inputs): those cells are bit-exact now (tiny arguments come back unchanged, -0.0 keeps its sign), and the `S1` branch
keeps only expm1's in-band ULPs, bounded with no absolute envelope.

**tanh's FMA is NOT part of the host pin below.** exp/log/sincos had to reproduce MSVC's contraction of a separate
multiply and add; `simd_tanh_*` spells its Horner steps as `hn::MulAdd`, an explicit fused multiply-add, so the port
transcribes it literally rather than betting on a compiler. A negative control confirms the sweep is not vacuous: the
pre-port `MathF.Tanh` differs from NumPy in 34 of the 512 chunks (the rest of the f32 space saturates to ±1 or is
NaN, where libm already agreed), while the ported kernel matches in all 512.

**Host-pinned, like the cast kernels.** The port fuses the quadrant's `mul`+`add` because MSVC 19.44 — the
compiler of the pinned `numpy==2.5.4` win-amd64 wheel, as of 2.4.2's — contracted that intrinsic pair into a `vfmadd`. It is
observable at exactly one probed input, `x = 0xc26d0e6c`, where `x·log2(e)` is the exact tie `-85.5`: fused
rounds the quadrant to -85, unfused to -86, and the results differ by 1 ULP. A NumPy built by a toolchain that
does not contract there would differ at such ties, so this is a NumSharp regression pin against *this* wheel
rather than portable IEEE parity — the same status as the "Host-dependent values" cast cells below.

**Known bugs (tracked for fix — remove the branch when fixed):**

| Excuse class | Scope | Hits | Task |
|---|---|---|---|
| floor_divide/mod(float16): NDDivision has no Half path | float16 operand/result × Value/Threw | 38 | |
| power(uint64,int64): NEP50 →float64 not applied; int-power path throws | that dtype pair × Threw | 8 | |
| power(*,float16): result widened past float16 | power × Half-expected × Dtype | 0 | |
| dot(int8): Sum(int8)→int8 IL reduction kernel missing | dot × int8·int8 × Threw | 0 | |
| where(narrow-int) scalar-broadcast: NDExpr zero-push unsupported | where × {i8,u8,i16,u16} operand × Threw | 0 | |
| cumprod(size-1 int) NEP50 widening — FIXED (ReduceCumMul casts to GetAccumulatingType; excuse removed, now regression-guarded) | cumprod × Dtype, element-count ≤1 | 0 | |
| modf(float16/int): no Half kernel, no int→float64 promotion | modf × dtype ∉ {f32,f64} × Threw | 32 | |
| unary hyperbolic/inverse-trig/angle: no Half kernel | sinh…arctan × {bool,i8,u8,f16} (+deg2rad/rad2deg×c128) × Threw | 0 | |
| unary preserve-dtype pending: square/floor/ceil/trunc widen int→float64 | those 4 ops × Dtype | 78 | F3b |
| ~~reduction result dtype differs (NEP50 accumulator / complex→real)~~ — **REMOVED 2026-10-06.** sum/prod/cumprod became bit-exact on dtype on every size on 2026-09-13, np. / ndarray. var / std / mean on 2026-10-05 (the 11 decimal `mean` cases with plan X9, the 18 empty means with the identity-seeded add reduction), and its last 88 cases — the masked mean of a float32 (float64 in NumPy) and two float32 `ma.var` slices — went with numpy.ma's statements (plan A6). It then excused nothing in any tier; a reduction's dtype divergence is red (the ma harness's own `MaDtypeExcuse` for `ma.median` / `ma.average` runs after the registry, unchanged) | — | 0 (88 on 2026-10-05) | #10 |
| ~~np.mean along an axis of a view with a reversed axis: np.sum's order there (plan [api-parameter-parity.md](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/api-parameter-parity.md) finding 5)~~ — **REMOVED 2026-10-27.** np.sum's routes over an operand with a reversed or a broadcast axis are the port of NumPy's reduction iterator since then (plan [np-layer-dtype-logic.md](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/np-layer-dtype-logic.md) P2, the np.average family's D4-e), so the layout this branch kept for np.mean, `ma.mean` and `ma.anom` is held to NumPy's bits (`Mean_ReversedAndBroadcastLayouts_AreNotExcused` pins that no mean layout is excused; the test moved to `Math/np.sum.ReversedBroadcast.Test.cs`), and the flat classifier `IsExactFlatAddReduce` no longer leaves a broadcast operand out | — | 0 (5 on 2026-10-06: 4 mean, 1 anom) | #10 |
| axis-reduction NaN propagation: axis SIMD min/max skips NaN (flat fixed) — DEAD since 2026-10-04: every hit it still had was a var/std one-element case (fixed 2026-10-05, np.var / np.std are NumPy's `_var`; the branch skips them now, `ma.var` / `ma.std` excepted), and no min/max case reaches it; removal candidate | min/max × axis≠null × all-NaN diffs | 0 (2026-10-05) | #10 |
| bool min/max along axis diverges | min/max × Boolean × Value | 0 | #10 |
| complex 1-D axis reduction throws (NDCoordinatesAxisIncrementor) — FIXED 2026-10-04 (the complex axis nansum is NumPy's composition, np.sum of the NaN-replaced array); both registry branches removed, now regression-guarded | (nan)reductions × complex 1-D × Threw | 0 | #10 |
| nan-reduction family: value (masking·count·order) / dtype / nanmedian propagates NaN / empty throws. `nanvar` / `nanstd` left the family on 2026-10-05 (A3: NumPy's nanvar / nanstd, held bit-exact, the `nanvarstd` tier), and `nanmean` the same day (A7: NumPy's nanmean, the `nanmean` tier), as `nanmax` / `nanmin` did on 2026-09-23, and `nansum` / `nanprod` on 2026-11-05 (parity QA-15: np.sum / np.prod of NumPy's `_replace_nan` copy, held bit-exact). The shape branch is gone: its last case was nanmean's integer keepdims (117) | nanmedian, per-kind branches | 114/0/116/0 (2026-10-05; nansum / nanprod no longer counted) | #10 |
| median/percentile/quantile: ±inf-NaN interpolation · float interp precision · int-axis gross error | QuantileEngine ops × Value, three branches | 72/40/28 | |
| ~~average: summation-order precision (pairwise vs naive)~~ — **REMOVED 2026-10-27.** np.average is NumPy's statements since step 2 of its family in the np-layer dtype plan (P2): without weights np.mean's `_mean`, with weights np.sum of the weights, np.sum of np.multiply(a, w) in the result dtype and the division; the fused weighted-sum kernel whose own SIMD order this excused no longer runs. `average` joined `ByteExactArithmeticUnaryOps` (its unweighted cases carry one operand) and the axis-NaN branch's exclusions; `Average_NoDivergenceIsExcused` pins that nothing takes it | — | 0 (30 before) | |
| isclose: F-contiguous/complex strided pairing | isclose × complex-operand-present × Value | 1 | |
| ops vs raw NumPy stride/offset representation (offset≠0, junk size-1 strides) | corpus-only reconstructions unreachable via the API | n/a | #11 |

### Table 2 — corpus carves (each pinned under `[OpenBugs]`)

| Carve (generator site) | Cell | Pin |
|---|---|---|
| `char_tier` partner filter | Char × {uint8, bool} arithmetic/comparison/bitwise (promote(Char,Byte)→Byte truncation; (Boolean,Char) kernel missing) | `OpenBugsCharTests.Char_Add_Byte_*`, `Char_Compare_Byte_*`, `Char_BitwiseAnd_Bool_KeyNotFound` |
| `_CHAR_UNARY_OPS` / `_CHAR_DIVMOD_OPS` | reciprocal(char)→Double; power(char,·) crash/Double | `Char_Reciprocal_ReturnsDouble`, `Char_Power_Single_ReturnsDouble`, `Char_Power_ScalarChar_Crashes` |
| `char_tier "bitwise"` (invert absent) | invert(char) N≥16 SIMD → NotSupportedException | `Char_Invert_LargeN_NotSupported` |
| `char_tier "matmul"` filters `(dot,(4,))` | dot(char) 1-D·1-D → "Sum not supported for Char" (ledger L9) | `OpenBugsFuzzGapsTests.Dot_Char_1D_Throws` |
| `CLIP_DTYPES` excludes bool | clip(bool) non-contiguous → NotSupportedException (contiguous works) | `OpenBugsDtypeCoverageTests.Clip_Bool_*` |
| `char_tier "clip_pyint"` drops the rows whose text names `UInt16DType` | clip(char, dtype=bool) with no bound left: positive's no-loop text names the input's DType CLASS, and Char's is NumSharp's own `np.dtypes.CharDType` (not a defect — the uint16 proxy cannot spell it) | `np_clip_python_int_bounds_tests.NoBoundLeft_IsPositive` |
| `gen_round` dec ∈ {0,1,2} only | round_ dec=-1 (int throws / float wrong) | `Round_NegativeDecimals_Broken` |
| `gen_round` skips float16 dec≥1 | round_(float16) fractional diverges | `Round_Float16_Fractional_Diverges` |
| `ROUND_DTYPES` excludes bool | round_(bool) → Double, NumPy → float16 (ledger L2) | `OpenBugsFuzzGapsTests.Round_Bool_Dtype_Diverges` |
| `gen_round` complex at dec=0 only | round_(complex, dec≠0) is a no-op (ledger L3) | `OpenBugsFuzzGapsTests.Round_Complex_NonzeroDecimals_NoOp` |
| `TRACE_DTYPES` excludes uint8 | trace(unsigned) → Int64, NumPy → uint64 | `Trace_Unsigned_WrongResultDtype` |
| `gen_unary` iscomplex/isreal: real dtypes × contiguous only | complex input ignores imag; strided real garbage | `IsComplex_IgnoresImaginaryPart`, `IsReal_IgnoresImaginaryPart` |
| `gen_unique` contiguous+finite | unique on raw-offset views (#11) + inf/NaN complex ordering | documented at carve site (no pin — unreachable via API) |
| `ALIAS_DTYPES` excludes complex128 | a·a self-multiply catastrophic cancellation (NumSharp matches NumPy *scalar*; NumPy's array ufunc disagrees with itself) | documented non-bug |
| `gen_nanquantile` finite+NaN (no inf) | percentile interpolation across ±inf is ill-defined (inf−inf) | documented out-of-scope |
| `_rs_carved` (`gen_reduce_start`) | 838 all-`-0.0` cells (1,506 at delivery, 862 after the identity-seeded add reduction fixed the sum / mean / average / nansum / nanmean / trapezoid / np.evaluate-sum cells; the 24 one-element std/var dtype cells joined the gate on 2026-10-05, when np.var / np.std became NumPy's `_var`, and the 56 nanstd/nanvar cells the same day, when they became NumPy's `nanvar`; 782 cells now), one rule per root cause: complex prod/nanprod of one element (np.evaluate's too); every median/nanmedian cell; flat cumsum/nancumsum; complex and N-D size-1 cumprod/nancumprod; dot/inner with a size-1 operand; einsum's zero-filled accumulator (`i,i->i`, `i,j->ij`) | `OpenBugsReductionTests.*` (each rule names its test) |
| `gen_viewflags_oracle._gap_of` (view_flags / out_flags / shape_args / array_args) | 165 cells under 13 gap ids since VF02 (element access answered with a writeable 0-d view where NumPy returns a scalar copy) was fixed on 2026-11-11 (the scalar plan's element access); 177 cells under 14 gap ids since VF01 (fresh 0-d results NumPy returns as scalars coming back writeable 0-d arrays) was fixed the same day (its return points); 249 cells under 15 gap ids since VF14 (np.positive of a read-only operand staying read-only) and VA05 (np.ldexp reading an offset exponent from its owner's start) were fixed and VF08 narrowed to np.nanmedian on 2026-11-08 (the ufunc result-layout port); 266 cells under 17 gap ids since VF36 (np.fft results laid out in C where NumPy keeps the input's K order) was fixed on 2026-11-06 (parity QA-48) and the same replay found VF37 (np.nanmean keepdims owning its result) and VA03 (np.where reading an offset view) converged; 371 cells under 20 gap ids since VF06, VF07, VF09, VF10, VF32, VF34 and VF38 (fresh results laid out in C where NumPy keeps the K order, or the reverse) were fixed on 2026-11-05 (parity QA-36); 426 cells under 27 gap ids since VF12 (np.array's copy of a permuted / broadcast input) was fixed and VF14 narrowed to np.positive on 2026-11-05 (parity QA-35); 430 under 28 since VF30 (np.nansum / np.nanprod reading an offset view from its owner's start) was fixed on 2026-11-05 (parity QA-15); 438 under 29 since VF17 (np.broadcast_arrays of a read-only operand) was fixed on 2026-11-04; 444 cells under 30 gap ids since VO01 (np.linalg.multi_dot copying into an out= np.dot refuses) was fixed on 2026-10-26; 448 under 31 since VF27 (np.matvec / np.vecmat returning views) and VF01's np.matmul case were fixed the same day; 461 under 32 since VA01 (np.searchsorted's offset keys and sorter) was fixed on 2026-10-25; 465 under 33 after the numpy.char phase 2 of 2026-10-15 (VF31 and VF26's getfield part fixed); 474 under 34 after the strings rebase of 2026-10-12 (VF03, VF05, VF11, VF18, VF23-VF25, VF28, VF33, VF35, VF39 and VF40 fixed; VF01, VF08, VF12, VF26 and VF32 narrowed); 705 cells under 46 gap ids before it (VF15, np.asmatrix returning its operand, was fixed with NDMatrix on 2026-10-09), written to `corpus/gaps/<tier>_gaps.jsonl` instead of the gate: the returned object's flags / strides / view-copy-identity facet where NumSharp differs (the other VF ids, VS01, VA02, VA04; VO01 is fixed), and silent WRONG VALUES from C-contiguous views at a non-zero offset (VF22 a[:, idx] throws; VA01 searchsorted, VA03 where, VA05 ldexp, VF30 nansum / nanprod, VF39 repeat and VF40 unique + the set routines are fixed). The carve is exact: replayed uncarved, every carved cell diverges and no kept cell does | `FuzzCorpusTests` `*_KnownGaps` (per-gap open counts), `OpenBugs.ViewFlags.cs` (18 public-call repros, 3 of them still open; a fixed gap's pin stays untagged) |
| `gen_relayout_oracle._gap_of` (relayout / relayout_host) | no cell since RL03 (np.ldexp reading an offset mantissa from its owner's start) was fixed on 2026-11-08 (the ufunc result-layout port); 3 cells under 1 gap id since RL02 was found converged on 2026-11-06 (parity QA-48's replay); 20 cells under 2 gap ids since RL01 was fixed on 2026-10-25 (35 under 3 after RL07 was fixed on 2026-10-24; 75 under 4 after the strings rebase of 2026-10-12 fixed RL04, RL05 and RL06; 179 under 7 at delivery), written to `corpus/gaps/relayout_gaps.jsonl`: the C-contiguous-offset misreads RL01 (searchsorted, digitize, complex / float16 isin; fixed), RL02 (where, float16 / complex nancumsum / nancumprod; fixed), RL03 (ldexp; fixed), RL04 (unique, unique_values, the set routines; fixed), RL05 (repeat of a 0-d offset view; fixed), and the empty-operand early returns RL06 (comparison operators; fixed) and RL07 (logaddexp / logaddexp2; fixed). Drawn by emulating each bug (the misread window, the early return), so the carve is exact; also DROPPED (not carved): ufunc / where variants whose answer depends on NEP50's weak 0-d promotion (the registry's NEP50 branches document that divergence in every other tier), and the flat np.mean of a broadcast float operand that is not order-free (the mean_loops tier owns that residual) | `FuzzCorpusTests.Relayout_KnownGaps` (both verdicts), `OpenBugs.Relayout.cs` (8 public-call repros, none still open) |
| `gen_surface_oracle._gap_of` (surface) | 192 cells under 14 gap ids since the strings rebase of 2026-10-12 fixed SU1, SU25-SU34, SU40, SU41, SU42 and SU4's 'auto' / 'fd', SU17 (dtype.newbyteorder's explicit byte order) was fixed on 2026-10-14 and the port of NumPy's dragon4.c fixed SU6-SU9, SU18 and SU19 on 2026-10-18 (SU5 found fixed by 287c3e2e the same day; 986 cells under 42 ids before), and the scan accumulator cast fixed SU38 on 2026-10-24 (the same regeneration found SU39 fixed by f44c9579), and np.linalg.cross as np.cross fixed SU2 on 2026-10-26 (the same regeneration found SU3 and SU4 fixed by 98ea7bcf, np.histogram's complex statements), and the merge of journey4 fixed SU35 on 2026-10-31 (the dtype name 'cdouble', read by the whole string as NumPy's typeDict; its finfo.minexp cell is SU12's), written to `corpus/gaps/surface_gaps.jsonl`: error texts and refusals (SU10, SU11, SU15, SU16, SU22), silent wrong values (SU12-SU14 finfo, SU20 broadcast.iters), reporting (SU21, SU23, SU24) and the cumulative_* aliases (SU36 / SU37). Drawn by fixed predicates and models where a bug is not a fixed set (the edgeitems=0 format from the last element), so the carve is exact: replayed uncarved, every carved cell diverges and no kept cell does | `FuzzCorpusTests.Surface_KnownGaps`, `OpenBugs.Surface.cs` (36 public-call repros, 23 of them untagged regression pins) |
| `gen_ma_surface_oracle._gap_of` (ma_surface) | 6,904 cells under 19 gap ids since the strings rebase of 2026-10-12 fixed MS3, MS6-MS14, MS16, MS25, MS28, MS35 and MS2's column_stack / dstack / diagflat (10,123 cells under 37 ids before; the two set_fill_value / common_fill_value models went with MS12 / MS13), written to `corpus/gaps/ma_surface_gaps.jsonl`: the result FORM (MS1 an all-False result mask dropped to nomask, MS2 the _fromnxfunction wrappers' full mask, MS3 the *_like mask, MS4 a 0-d resize, MS5 apply_over_axes' plain ndarray, MS9 masked_object's kept all-False mask), silent wrong values (MS7 / MS12 / MS13 fill values never converted, MS11 / MS31 unsafe casts in putmask and the hard-masked setitem, MS14 the bool extremum fills, MS17 is_mask, MS34 corrcoef's masked-slot data, MS36 ids of a strided / reversed view, MS37 cov / corrcoef with a 1-D y under rowvar=False), crashes and refusals (MS15, MS26, MS33, MS35; MS22 found fixed by 32bfa4a7, np.frombuffer as NumPy's PyArray_FromBuffer, when the gaps were regenerated after the journey4 merge of 2026-10-31; MS23 found fixed on 2026-11-05 by parity QA-02 (2840e5a5) with NumPy's bool text), NumPy's refusals and texts (MS6, MS8, MS21, MS24, MS25, MS27, MS28, MS30, MS32) and the API shape (MS10, MS16, MS18, MS19, MS20, MS29). Drawn by fixed predicates and two models (NumSharp's raw fill values for set_fill_value / common_fill_value; which ids views re-seat the storage address), so the carve is exact: replayed uncarved, every carved cell diverges and no kept cell does | `FuzzCorpusTests.MaSurface_KnownGaps`, `OpenBugs.MaSurface.cs` (30 public-call repros, 1 of them an untagged regression pin) |
| `gen_ma_oracle.gen_ma_setops` (`ma_setops`), "tie order" | 221 cases (at generation): numpy.ma arraysetops whose NumPy answer depends on its unstable quicksort's order among equal keys that are not interchangeable (a masked slot tied with an unmasked value equal to the fill key — NaN, the dtype maximum, True for bool — or ±0 / NaN payloads among unmasked values). NumPy's own answer is host-dependent there (x86-simd-sort AVX2 vs AVX-512 networks); NumSharp's sort is stable | inherent, no pin (`ma_setops_reference.py` marks each case SENSITIVE; the generator stops on a drop that is not) |
| `gen_random_parity` carve list | `multivariate_normal` only: byte-identical only through a LAPACK backend's `gesdd` (the managed Jacobi SVD flips a singular vector's sign). The other seven samplers (gamma shape<1, f, pareto, standard_cauchy, binomial, negative_binomial, multinomial) were uncarved 2026-09-25 — legacy-distributions.c ports — and every sampler is also covered by the `random_api` tiers | `OpenBugsRandom.RandomParity_MultivariateNormal_Seed42_ShouldMatchNumPy` (the seven former pins are ordinary tests) |

**FIXED on this branch or before it** (classifier branch/carve removed — the matrix now verifies
these bit-exact): complex→bool imaginary drop · floor_divide/mod integer ÷0/±inf/signed-floor (F1)
· NaN `<=`/`>=` (F2) · transcendental width-based promotion (F3a) · negative(uint) + integer
reciprocal (F4) · bool arithmetic True+True (F6) · size-1 result collapse (F7) · complex np.where
zero-push · maximum/minimum/fmax/fmin direct ufuncs + NaN-propagating clip/out= SIMD ·
exp2 malformed-IL crash (W3-C) · power(float16) scalar-broadcast crash (W1-B) ·
**invert(float/complex/decimal) illegal-instruction crash** (guard @ `Default.Invert.cs`, pinned by
5 always-run tests in `FuzzGateRegressionTests`) · **convolve(complex) discarded the imaginary
dimension** + int64/decimal/bool convolve accumulator (ledger L5, @737c59d6) · **all/any Half+Complex
ignored `Shape.offset`** (ledger L4, @7804b2ad) · **round_(char)→Double** (ledger L8, @1a9cfa9f) ·
**complex convolve / correlate with infinities or NaNs** (zdotu's C99 result construction turns a non-finite
imaginary part's `im*0` into a NaN real part, while a one-element operand with a non-positive stride takes
CDOUBLE_dot's plain loop; the `groupa` tier's complex block, the U2 wholeness pass) · **dtype.newbyteorder dropped an
explicit host byte order** (surface gap SU17: `np.dtype('>i4').newbyteorder()` is `dtype('<i4')`, not `dtype('int32')`;
fixed 2026-10-14 with the numpy.dtype / DType-class oracle, `NumSharp.Tests/DTypes/corpus/dtype_oracle.*.jsonl`).

The 2026-08-21 completeness pass additionally fixed: `angle(deg=True)` scalar dtype ·
`full_like` dtype selection · integer `linspace` floor semantics · Char numeric-one creation ·
0-D `ascontiguousarray`/`asfortranarray` rank · einsum scalar-result rank after order resolution.

### IEEE special-value parity (`specials` tier)

`specials.jsonl` (2,393 cases, `gen_oracle.py specials`) FORCES nan / ±inf / ±0 / smallest-subnormal /
±max / ±tiny through the elementwise-math (unary + binary), reduction (incl. the `nan*` family), scan
and matmul/dot/outer ops across float16/float32/float64/complex128 and every layout (contiguous /
2-D / F-contiguous / step-2 strided / negative-stride). It closes three gaps the *incidental*
front-loading of specials in `layout_catalog._FLOAT_POOL` leaves:

1. **Cross-operand interactions.** The ordinary pair layouts align `A[i]` with `B[i]` from the SAME
   pool in the SAME order, so the interactions that ARE IEEE arithmetic never occur. The tier builds
   explicit aligned pairs that force `inf+(-inf)=nan`, `0*inf=nan`, `0/0=nan`, `inf/inf=nan`,
   `1**inf`, `max*max→inf`, and the signed-zero / subnormal / tiny boundaries.
2. **NaN/inf propagation through the managed GEMM.** `matmul`/`dot`/`outer` draw from `_mm_fill`
   (clean integer/half ramps), so propagation through the ONE product path a plain test run takes —
   NumSharp.Core ships no BLAS — was never gated. The operands are built so every output cell is
   order-independent (a NaN anywhere → NaN; an inf against all-positive-finite → +inf; no inf−inf
   cancellation inside a dot), isolating propagation from summation reassociation.
3. **Per-dtype extremes and the smallest subnormal**, absent from the pools entirely.

`BitDiff` tokenizes NaN (any payload → `"NaN"`) and bit-compares ±0.0 / ±inf, so the tier asserts the
CONTRACTUAL part of IEEE parity — is-NaN, the sign of a zero, the sign of an infinity.
**2,118 / 2,393 cases are bit-exact with NumPy 2.4.2**; the 275 excused are all scoped registry
branches surfaced anew by the denser inputs (chiefly the known `nan*`-family and complex-reduction
divergences) PLUS the three the tier discovered — `S1`/`S2`/`S3` in Table 1. **Headline result: every
real-dtype (f16/f32/f64) matmul/dot/outer specials case is bit-exact** — the managed float GEMM
propagates NaN/inf exactly like NumPy's BLAS on these operands; only C99-unspecified complex-infinity
arithmetic (`S3`) diverges.

### NaN parity (`nan` tier) — "do our functions produce NumPy's NaN?"

`nan.jsonl` (120 cases, `gen_nan_oracle.py` — a STANDALONE generator like the npy/decimal oracles,
so it never renumbers the shared corpus) is the dedicated NaN oracle. It runs every UNARY op for
which a NaN output is reachable over the FULL special-value grid — finite / ±0 / ±inf / **BOTH NaN
signs (+NaN `0x7ff8…` AND −NaN `0xfff8…`)** — as complex128 (the 64-element re×im cross-product) plus
float16/32/64 lines, recording the pinned NumPy's exact output bytes. `CompareArray` applies the
NaN-contract policy verbatim:

- **complex128 unary ops** (`ComplexNanContractOps`: sqrt/log/log2/log10/log1p/exp/exp2/expm1/square/
  reciprocal/sin/cos/tan/sinh/cosh/tanh/arc*/conjugate/negative/positive/**sign**/**abs**) are compared
  **BIT-EXACT** on the NaN sign — NumSharp reproduces NumPy's MSVC-UCRT per-path sign (produce-a-NaN
  slots → +NaN; csqrt/clog/cexp/ctanh propagate; csinh/ccosh canonicalise so csin/ccos follow the
  transform negate). A pure sign flip HARD-FAILS via `DiffHasSignFlip` before any ULP excuse. `abs`
  returns float64, so the trigger keys on a complex **operand**, not the result dtype.
- **float16/32/64** stay tokenized, so the tier still gates that a NaN is produced (correct VALUE)
  exactly where NumPy does and the non-NaN outputs are byte-exact, without false-failing the
  non-contractual float NaN SIGN (order/algorithm/platform-dependent — see the float32-sum note).

Green on both frameworks; the only excused entries are ~18 `unary ~ULP` on the non-portable float
`expm1`/`log1p` finite outputs. Teeth verified: reverting any per-path fix turns the tier red with an
explicit "NaN-sign/signed-zero contract violation". This is the permanent form of the one-off
103,229-case raw-byte audit that found the 73 detectable NaN-bit divergences (2 fixed — complex
`abs`/`sign`; the other 71 non-contractual/documented — float reductions, sort, log1p, complex
binary/reductions, floor_divide/mod-f16). The float add / multiply NaN ORDER (which of two NaN
operands wins) left that list on 2026-10-03 and has its own raw-byte tier, `nan_order` (next).

### Float NaN-operand order (`nan_order` tier)

`nan_order.jsonl` (`gen_oracle.py nan_order`, 2,796 cases, floor 2,750; 2026-10-03) gates WHICH NaN a
float add or multiply returns when BOTH operands are NaN. x86 `addpd`/`mulpd` return their FIRST source
operand's NaN (quieted), and the operations are commutative, so the answer is the operand order the
compiled loop emits. numpy 2.4.2 and 2.5.4 win-amd64 (MSVC 19.44), probed on every loop path:

- add / multiply keep the SECOND operand's NaN: contiguous (scalar, 4×-unrolled body, tail), strided,
  reversed, `out=` (also aliasing an input), `where=`, transposed, buffered 2-D broadcasts, 0-d × 0-d;
- except the AVX2 scalar-broadcast SIMD loop (one input stride 0, the other input and the out
  contiguous, length > 2 vectors). Its blocks of 2 vectors (8 float64 / 16 float32 lanes) keep the
  BROADCAST operand's NaN and its scalar tail the ARRAY operand's. The split restarts at every
  inner-loop call: per mask-true run under `where=`, and per `np.getbufsize()` = 8192-element chunk
  when an operand is cast;
- subtract / divide keep the FIRST operand's NaN; float16 keeps the second everywhere (no SIMD loop).

NumSharp encodes the order explicitly (`DirectILKernelGenerator.NaNOperandOrder.cs`), because RyuJIT
may swap a commutative operation's operands. Before 2026-10-03 every path returned the first
operand's NaN. Every case carries `params.nan_bits = true`, which makes `CompareArray` compare NaN
payloads RAW (`IsNaNOperandOrderCase`) and hard-fail any payload or sign difference through
`DiffHasSignFlip`, before any registry excuse.

**Sections:** all-NaN pairs over ~150 layouts × the four ufuncs × float16/float32/float64 (each
output element names its winner); signalling NaNs (quieted, payload kept); finite values mixed with
NaNs (both-NaN, one-NaN and finite lanes, a finite 0-d broadcast); a cast operand at 9 / 17 / 8197 /
8203 elements; `out=` (fresh, strided, a float64 out for a float32 loop) and `where=` (runs,
alternating) as the out_where tuple; np.evaluate trees, single nodes over every broadcast side and
multi-node trees over array-array layouts; and section G, the paths a 2026-10-03 gap probe validated
as matching (118 cases, below). **Bit-exact, 0 excused.** On the fix's parent commit (2f92d91d) 936
of the first 2,678 cases fail, and 49 of section G's 118 (the other 69 match the old first-operand
answer too: float16 scans, complex128 subtract, and the paths where both answers coincide).

**Host rule.** Linux NumPy (GCC build, same CPU, probed through WSL) orders the operands
DIFFERENTLY: its contiguous SIMD body keeps the first operand's NaN and its tail the second's; its
broadcast loop keeps the broadcast operand's NaN everywhere; strided / `out=` / `where=` paths keep
the first. So the order is a compiler artifact, and this tier is a win-amd64 contract, like the
complex NaN-sign tier. NumSharp's choice does not depend on the operating system, so the raw
comparison runs on every x86 host with NumPy's X86_V3 features (`NaNOperandOrderHost`). Hosts
without X86_V3 split at 16-byte vectors on both sides, and arm64 NumPy is a different compiler
build, so both tokenize NaN.

**The gap probe (2026-10-03).** Every path the add / multiply fix left open was replayed against
NumPy's raw bits (458 cases, `params.nan_bits` on each). The 186 that match feed section G (a
size-bounded selection of 118: a large probe shape is kept only where its size is the point, for one
ufunc / dtype). The 272 that differ are product bugs, so they stay OUT of the tier (a failing case
would turn the gate red, and a product bug is never registry-excused) and are pinned with NumPy's
bits as `[OpenBugs]` in `NumSharp.Tests/OpenBugs.NaNOperandOrder.cs`, one test per class:

- `cumsum` / `cumprod` (`add.accumulate` / `multiply.accumulate`) of float32 / float64 / complex128:
  NumPy keeps the NEW element's NaN at each step, NumSharp's scan kernels the accumulator's. complex128
  is per part (cumsum: the accumulator's real NaN, the new imaginary one; cumprod: the new real NaN
  in both parts). float16 scans match (section G).
- complex128 add (array layouts), multiply and divide, every probed layout. NumPy's add alternates
  the operand by unrolled vector pair in memory order (`bbaabb…` per element), multiply returns the
  first operand's real NaN in both parts, and divide puts the first operand's real NaN in the real
  part and the second operand's real NaN in the imaginary part. subtract, and add with a 0-d first
  operand, match (section G).
- N-D broadcasts NumPy runs one row per inner-loop call, the region rule per row: an outer product
  with two rows such as `(2,1)+(1,64)`, and `(m,n)+(m,1)` with n > 4096.
- A 0-d against an N-D view NumPy BUFFERS (a row slice `x[:, :k]`, reversed rows or columns, a 3-D
  slice): the region rule per buffer fill of whole rows (`(6,9)` is one fill of 54, `b*48 a*6`).
- A reversed cast operand, from 9 elements on (one fill), not only past one buffer.
- `where=` together with a cast: the region rule per mask run, as without the cast.
- np.evaluate trees deeper than one node with a NaN 0-d or size-1 broadcast input.

`sum` / `prod` stay out by policy (the accepted reduction-order difference).

### Reduction start (`reduce_start` tier) — 2026-10-04

`reduce_start.jsonl` (`gen_oracle.py reduce_start`, 8,666 cases, floor 8,300) gates how a reduction STARTS.
That is visible only when the result is zero: the sign of the zero tells whether the loop started from the
identity or copied the first element. NumPy 2.5.4's rules:

- `add.reduce` starts from the `+0.0` identity, so a sum of only `-0.0` values is `+0.0`, one element and a
  length-1 axis included. `mean`, `average`, `nansum`, `nanmean`, `trapezoid` and `median` (which is
  `np.mean` of the middle element(s)) inherit it.
- `multiply.reduce` starts from `1`. That is exact for a real dtype, but a lone complex element is
  multiplied by `1+0j` (`np.prod([-0-0j])` is `(+0, -0)`).
- `add.accumulate` / `multiply.accumulate` COPY the first element.
- `np.dot` / `np.inner` (float and complex): `cblas_matrixproduct` treats a size-1 operand as a scalar: the
  plain product for a one-element result, `?axpy` into a zero-filled output for a longer one.
- The default `np.einsum` (`optimize=False`) adds every term into a zero-filled output.

The ordinary pools never reach these cells: their size-1 layouts hold NaN, and their longer layouts mix
`-0.0` with nonzero values.

**Sections:** A, 20 reductions (the nan family included), flat and per axis, with and without keepdims;
B, the four scans; C, `dot` / `matmul` / `inner` / `vdot` against ±1; D, `trace`; E, 21 `einsum`
expressions; F, `trapezoid` with a `-0.0` product per interval; G, `np.evaluate` root reductions over a bare
leaf. Operands are all `-0.0` (complex `-0-0j`): 0-d, `(1,)`, `(2,)`, `(9,)`, `(1,1)`, `(1,3)`, `(3,1)`,
`(2,3)` in C order, the transposed `(1,3)` / `(3,1)` / `(2,3)`, reversed runs of 2 and 9, a stepped run of 9,
over float64 / float32 / float16 / complex128. A cell NumPy rejects is skipped (164).

**The probe and the carve.** `gen_reduce_start(carve=False)` emits the whole 9,448-cell matrix. Replayed bit
for bit through the real comparators (scratch harness, not committed), 7,985 cells matched and 1,463 differed
(1,263 bits, 164 shape, 24 dtype, 12 threw). `_rs_carved` takes the differing cells out, one rule per root
cause, and each rule names its `[OpenBugs]` pin in `NumSharp.Tests/OpenBugs.Reductions.cs` (groups 1-4, 6
and 7: 23 tests, 136 cases with NumPy's raw bits, every case failing today on net10.0 and net8.0; the
one-element float32 / float16 `std` / `var` dtype rule named group 5's test, which is fixed since 2026-10-05). The carve
held 1,506 cells at delivery:
all 1,463 that differ, plus 43 that match by chance under a carved rule (a float16 `nansum` / `nanprod` view
that reads a wrong `-0.0`, the `nansum` length-1-axis route that starts from 0, one-interval `trapezoid`
dtypes). **Bit-exact, 0 excused.** `FuzzCorpusTests.ReductionStart` replays it; the `dot` / `matmul` /
`inner` / `vdot` / `einsum` cells also join `BlasBackendDelta` (no flips). When a pinned path is fixed,
drop its rule from `_rs_carved` and regenerate, so its cells join the gate.

**Re-probe after the identity-seeded add reduction (same day).** The identity add (np.sum's size-1 and
length-1-axis routes add the element to `+0.0`, the exact flat add.reduce engine, the nan family's one-element
and 1-D-axis results, the float16 nan-axis walk reading the view's own elements) was re-probed through the same
uncarved matrix, this time with `MisalignedRegistry` held to zero excuses for the tier's valueclass (`negzero`,
the rule that now keeps the committed tier honest too): 862 of 9,448 cells differ, all inside the remaining
rules. The sum / mean / average / nansum / nanmean / trapezoid rules and np.evaluate's Sum / Mean / NanSum /
NanMean rule are gone; nanprod keeps only the complex one-element identity, nanstd / nanvar only the float32 /
float64 1-D axis shape and the one-element keepdims drop, einsum only the two bare-product expressions
(`i,i->i`, `i,j->ij`). The rules now carve exactly the 862 differing cells and no exact one, so the tier grew
from 7,942 to 8,586 cases. 13 `[OpenBugs]` tests (and the passing cases of two partial ones) moved to
`NumSharp.Tests/Math/np.sum.Identity.Test.cs`.

**np.var / np.std (2026-10-05).** np.var / np.std became NumPy's `_var` / `_std` statement for statement (plan
[api-parameter-parity.md](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/api-parameter-parity.md) A2; the `varstd` tier below). The one-element std / var dtype rule is gone: its 24
cells match NumPy and joined the tier (8,586 → 8,610), and the carve holds 838 cells. Group 5's tests moved to
`NumSharp.Tests/Math/np.var.NumPyPort.Test.cs`. The same day np.nanvar / np.nanstd became NumPy's `nanvar` / `nanstd`
(A3; the `nanvarstd` tier below): their 1-D axis shape and one-element keepdims rule is gone too, its 56 cells joined
(8,610 → 8,666), the carve holds 782 cells, and group 4's test moved to `NumSharp.Tests/Math/np.nanvar.NumPyPort.Test.cs`.

**What the probe found** (pinned until fixed; "fixed" marks what the identity add repaired):

- (fixed) size-1 shortcuts and length-1 axes that COPY the element: `sum`, `mean`, `average`, `nansum`,
  `np.evaluate`'s sum kinds, `trapezoid` over one interval, `einsum` sums;
- complex `prod` / `nanprod` (and `np.evaluate`'s) of one element skip the `1+0j` identity;
- `median` / `nanmedian` return the middle element instead of its `np.mean` (every cell);
- the flat `cumsum` / `nancumsum` start from `+0.0`; complex `cumprod` / `nancumprod` multiply element 0
  by `1+0j`;
- `dot` / `inner` with a size-1 operand take the opposite of NumPy's scalar branch;
- `einsum` composes products and `np.sum` where NumPy's default path starts every output from `+0.0` (the
  `np.sum` part is fixed; `i,i->i` and `i,j->ij`, bare products, remain);
- wrong dtype or shape: (fixed 2026-10-05) `std` / `var` of one float32 / float16 element were float64; (fixed
  2026-10-05) `nanstd` / `nanvar` of a float32 / float64 1-D array along axis 0 were `(1,)`, and dropped `keepdims` for
  one element; the flat `cumprod`
  of an N-D size-1 array is 0-d; (fixed) `nanmean` of a 1-D array along axis 0 was `(1,)`, one-element
  `nansum` / `nanprod` were `(1,)`, complex 1-D `nansum` along axis 0 threw;
- (fixed) float16 `nansum` / `nanprod` along an axis of a non-C view read the WRONG elements (garbage values,
  e.g. `np.nanprod(float16([2, 3])[::-1], axis=0)` was not 6);
- not a start rule, pinned in the same file until it was fixed (2026-10-05, plan api-parameter-parity A5):
  `np.trapezoid` with an axis outside `y` raised the axis error, where NumPy leaks
  `IndexError: list assignment index out of range`. NumSharp raises NumPy's error now; the `multioutput`
  tier's 106 `err_axis_outside_y` cases (78 of them that IndexError) hold it, and the pin moved to
  `Math/np.trapezoid.Test.cs`.

**The nanreduce blanket hid the float16 garbage.** Table 1's "nan-reduction family" known-bug branches
excuse 1,483 of the nanreduce tier's 10,416 cases today (909 shape, 378 value, 112 nanmedian NaN, 72 dtype,
8 complex throw, 4 empty throw). The value branch matches any value divergence of `nansum` / `nanprod` /
`nanmean` / `nanstd` / `nanvar` / `nanmedian`, so wrong-element reads passed as "NaN masking / count /
summation-order". Narrowing those branches to the classes they name is a separate nan-family pass. On 2026-10-05
`nanvar` / `nanstd` left the family (A3), and the branches excuse 376 nanreduce cases (117 shape — all of them
`nanmean` of an integer / bool input dropping keepdims, plan item A7 —, 147 value, 112 nanmedian NaN).

### np.sum's add reduction (`sum_identity` tier) — 2026-10-04

`sum_identity.jsonl` (`gen_oracle.py sum_identity`, 23,953 cases, floor 23,300) gates `np.sum` as NumPy's
`add.reduce` and the reductions built on it (`mean`, `nansum`, `nanmean`, `average`, `ndarray.sum`). Two NumPy rules
decide its bits:

- **The identity start.** `PyUFunc_ReduceWrapper` assigns the loop's identity (`+0.0` for every inexact loop) to the
  result and only then runs the add loop, also for one element and a length-1 axis. So a sum of only `-0.0` is
  `+0.0` (each part of a complex), and a signalling NaN comes back quiet.
- **The call schedule.** Every inner-loop call does `*out += pairwise_sum(call)`, so which elements share a call
  changes the last bits of a float sum. NpyIter sorts the axes by |stride| and coalesces them signed, and
  `npyiter_find_buffering_setup`'s cost model then picks one call per run in place, or buffered fills of whole
  runs that never cross an outer block. A cast operand (`dtype=`, `np.mean`'s float64 loop over integers and its
  float32 loop over float16) is buffered from the start, in fills of `np.getbufsize()` elements.

**Sections:**

- **z** (17,340): signed-zero value patterns over float16 / float32 / float64 / complex128. Their layouts are chosen
  so that each reaches another engine route: one element, a length-1 axis, short / blocked / SIMD-length runs,
  strided, reversed, F-order, transposed and broadcast. Every axis is covered, with and without keepdims, plus
  `np.sum(dtype=)` into the other inexact loops. Complex `mean` also carries inf / NaN parts: NumPy divides by the
  count with its complex loop (Smith's algorithm, divisor `n+0j`), so an infinite part poisons the other one.
- **d** (5,070): `np.sum(a, axis, dtype=X)` for every pair of the 13 NumPy dtypes, on small exact values. No
  float→int conversion leaves its range and no negative float meets an unsigned loop, so no cell is C-undefined.
- **s** (704): order-SENSITIVE flat `sum` / `mean` values (magnitudes over 24 binades) under `np.setbufsize(16)` and
  `np.setbufsize(32)`. The case records the size in `params.bufsize`, and the replay sets it and restores it. With
  small buffers, operands of a few hundred elements reach every regime: one run, per-run calls, buffered fills,
  3-D / 4-D outer blocks, F order, reversed runs, and the float16 `mean` whose keepdims spelling rounds twice.
- **e** (7): the axes a one-element `np.sum` must still refuse (AxisError, verbatim).
- **o** (832, 2026-10-05, emitted last so every earlier case keeps its id): an AXIS that leaves ONE output — a 1-D
  operand's only axis, or an axis whose siblings all have extent 1 (`(n,1)` along 0, `(1,n)` along 1, `(1,n,1)`
  along 1), plain, stepped and reversed — with section s's (source, loop) pairs, both axis spellings and keepdims,
  under the same small buffers. NumPy's iterator drops the extent-1 axes, so this is section s's flat schedule, the
  fills of a cast loop included. NumSharp's axis routes summed a cast loop's whole cast copy in one pairwise call,
  and walked a reversed axis in memory order even without a cast (NumPy walks it in logical order): 248 of these
  cases diverge before the fix (plan [api-parameter-parity.md](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/api-parameter-parity.md), item X5).

**Bit-exact, 0 excused.** `MisalignedRegistry` returns null for the tier's valueclass (`sum_identity`). It also
excuses nothing for a FLAT float `sum` / `mean` in any other tier (`IsExactFlatAddReduce`; an operand with a broadcast
axis was left out until 2026-10-27, when np.sum began reducing it through the port of NumPy's reduction iterator). A signed-zero flip of `sum` / `mean` / `nansum` / `nanmean` no longer reaches the
summation-order or nan-family blankets (`IsIdentitySumSignedZeroFlip`), because an identity-seeded sum cannot be
`-0.0` in any summation order. `FuzzCorpusTests.SumIdentity` replays the tier.

**What it found** (all fixed 2026-10-04):

- the one-element and length-1-axis routes copied the element (the `amin` / `amax` helpers), so the sum of a `-0.0`
  was `-0.0`;
- the flat float `sum` / `mean` used a multi-accumulator fold: right values, other bits than NumPy's schedule;
- `dtype=` loops converted per element for only a few widening pairs: float→int summed in double and truncated the
  total, a negative int saturated into an unsigned loop, and a complex or float16 loop read the input buffer as its
  own dtype;
- complex→real crashed the CLR (the IL emitter called `Complex.get_Real` on a struct value);
- an explicit same-type int8 sum over an F view put an int8 kernel under the (int8, int64) cache key, which
  poisoned every later default int8 sum;
- complex `mean` divided each part by n, where NumPy uses Smith's division;
- an empty `mean` was float64 NaN for float16 / float32 / complex128.

### np.var / np.std as NumPy's `_var` / `_std` (`varstd` tier) — 2026-10-05

`varstd.jsonl` (`gen_oracle.py varstd`, 16,120 cases, floor 15,800) gates `np.var` / `np.std` (and `ndarray.var` /
`ndarray.std`, the same engine) as NumPy 2.5.4's `_var` / `_std` (`numpy/_core/_methods.py`). `_var` has no special path
for any size or keyword, so its bits depend on the reduction schedule, the layouts and every keyword at once:

1. `rcount` is the reduced element count (`_count_reduce_items` normalizes the axis first, so an axis on a 0-d array is
   an AxisError).
2. The loop is `dtype=`, else float64 for an integer or bool input (NumSharp's Char counts as an integer), else the
   input's dtype.
3. `arrmean = umr_sum(arr, axis, dtype, keepdims=True)`, then `true_divide(arrmean, rcount, out=arrmean,
   casting='unsafe')`: a float16 / float32 mean is divided in float64 (the divisor is an `intp`), a complex one by Smith's
   division, and an integer loop truncates the quotient.
4. `x = arr - arrmean`, laid out by NpyIter from `arr` and the mean's strides. The next sum's order follows that layout.
5. `x * x` for a real or integer input (a complex `x * x` when the loop is complex); `real² + imag²` of a complex `x`
   from a complex or bool input; else `(x * conj(x)).real`.
6. `ret = umr_sum(x², axis, dtype, keepdims) / max(rcount - ddof, 0)`: NaN or `+inf` at `ddof >= rcount`, never a
   negative variance.
7. `_std`: `sqrt(ret, out=ret)` for an array, so an integer loop raises `Cannot cast ufunc 'sqrt' output from
   dtype('float64') to dtype('int32') with casting rule 'same_kind'`; `ret.dtype.type(sqrt(ret))` for a scalar, so an
   integer loop truncates.

**Sections** (the id carries the letter):

- **L** (10,080): every catalog layout × the 13 NumPy dtypes × var / std × axis {None, each axis, -1, out of range} ×
  keepdims × ddof {0, 1}. 1,680 cases are NumPy's AxisError. Char rides L, D and T through the uint16 proxy (1,168 of
  the sections' cases).
- **D** (896): `ddof` at and past the reduced count (n-1, n, n+1, n+3), flat and per axis.
- **T** (4,480): `dtype=` for every input against ten loops (bool, int8, uint8, int32, int64, uint64, float16, float32,
  float64, complex128), flat and per axis. 530 raise: std into an integer loop for an array result, and `bool - bool`
  in a bool loop.
- **S** (320): NaN, ±inf, -0.0 and complex NaN / inf parts in one element and over a length-1 axis.
- **B** (156): `np.setbufsize(16 / 32)` over cast loops, flat and per axis. The case records the size in
  `params.bufsize`, and the replay sets it and restores it.
- **M** (176): order-sensitive values (a mean offset plus noise, 129 to 1,031 elements) over C, reversed, stepped, F and
  transposed layouts, where the pairwise schedule shows in the last bits.

**Bit-exact, 0 excused.** `MisalignedRegistry` returns null for the tier's valueclass (`varstd`), and `var` / `std` are
in `ByteExactArithmeticUnaryOps`. No summation-order, unary-ULP, NaN-propagation or dtype branch excuses an `np.var` /
`np.std` case in ANY tier, and since 2026-10-06 neither do `ma.var` / `ma.std` (numpy.ma's statements, plan item A6,
the `ma_meanvar` tier below). `FuzzCorpusTests.VarStd` replays the tier. `FuzzCorpusTests.VarStdChunked` replays it
again with `DefaultEngine.VarStdChunkBytesTestOverride = 64`, which sends every reduction through the chunked deviation
sums that the default threshold (8 MiB of squared deviations) takes only for large inputs, and asserts that the chunked
routes ran more than 1,000 times.

Section B holds a pinned row (the reduced axis innermost in memory) longer than the buffer, which NumPy adds one buffer fill
at a time. Those 12 cells were carved until 2026-12-24 (np.sum took such a row in one call, plan X6).

**What it replaced** (fixed 2026-10-05, plan [api-parameter-parity.md](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/api-parameter-parity.md) A2). The old kernels computed a
two-pass variance in their own order. Their values were close but their bits were not NumPy's: float32 var / std sat
55 / 26 ULP from truth on the `precision` tier, where NumPy sits at 3 / 2, and the reversed-view path lost 11–32 ULP
where NumPy is exact. The registry's summation-precision blanket (P3 on the `precision` tier) excused those cases. One
element per output answered `0` without reading the element
(NumPy: NaN for a NaN / ±inf element or `ddof >= 1`), and `ddof >= n` gave NaN or a negative variance where NumPy has
`+inf`. One-element and empty float16 / float32 results came back float64. The decimal axis form rounded the variance
through a double.

### np.nanvar / np.nanstd as NumPy's `nanvar` / `nanstd` (`nanvarstd` tier) — 2026-10-05

`nanvarstd.jsonl` (`gen_oracle.py nanvarstd`, 13,394 cases, floor 13,000) gates `np.nanvar` / `np.nanstd` as NumPy
2.5.4's `nanvar` / `nanstd` (`numpy/lib/_nanfunctions_impl.py`). For an inexact input NumPy runs:

1. `_replace_nan(a, 0)`: a K-order copy (`np.array(a, copy=True)`, positive strides) with its NaNs zeroed, and the mask.
   An input that is not inexact has no mask, and `nanvar` returns `np.var` (the `varstd` tier's rules).
2. A non-inexact `dtype=` raises `TypeError: If a is inexact, then dtype must be inexact`, before the axis is read.
3. `cnt = np.sum(~mask, axis, dtype=intp, keepdims=True)`. This is the first statement that reads the axis, so
   ufunc.reduce's rule applies: on a 0-d input axis 0 and -1 reduce flat (np.var raises there).
4. `avg = np.sum(arr, axis, dtype, keepdims=True)`, divided by `cnt` in place (the float64 loop for a real dtype,
   Smith's complex loop).
5. `np.subtract(arr, avg, out=arr, casting='unsafe')`: the deviations are rounded into the INPUT's dtype, then zeroed
   at the NaNs again.
6. `np.multiply(arr, arr, out=arr)`, or `np.multiply(arr, arr.conj(), out=arr).real` for complex (NumPy's
   `simd_cmul`: `re*re + round(im*im)` with one rounding, not np.var's `re² + im²`).
7. `var = np.sum(sqr, axis, dtype, keepdims)`, divided by `dof = cnt - ddof` in place, and `np.nan` (the positive quiet
   NaN) wherever `dof <= 0`. `nanstd` takes `sqrt(out=var)`, or `var.dtype.type(np.sqrt(var))` for a scalar.

**Sections** (the id carries the letter):

- **L** (the bulk): every catalog layout, refilled with finite values and NaNs (the catalog's own pools start with
  NaN and ±inf, which would make most results NaN), × the 13 NumPy dtypes × nanvar / nanstd × axis {None, each axis,
  -1, out of range} × keepdims × ddof {0, 1}.
- **N**: NaN patterns over `(5,)`, `(3,4)`, `(2,3,4)`: one NaN, all NaN, an all-NaN slice along each axis, ±inf with
  NaNs, a NaN imaginary part — × each axis × ddof {0, 1, 2}.
- **D**: `ddof` 0–6 over a `(4,6)` array whose rows hold 5, 4, 3 and 2 non-NaN values, so some slices get NaN and
  others a value in the same call.
- **T**: `dtype=` for every inexact input, int32 and bool against seven loops (float16, float32, float64, complex128,
  int32, int64, bool); an integer loop over a float input is the TypeError.
- **S**: NaN, ±inf, -0.0 and complex NaN / inf parts in one element and over a length-1 axis.
- **B**: `np.setbufsize(16 / 32)` over cast loops with NaNs (`params.bufsize`, set and restored by the replay).
- **M**: order-sensitive values (a mean offset plus noise, NaN every 7th element, 129 to 1,031 elements) over C,
  reversed, stepped, F and transposed layouts.
- **E**: empty inputs, flat and per axis, with keepdims.

Char rides through the uint16 proxy (np.var's route). **Bit-exact, 0 excused.** `MisalignedRegistry` returns null for
the `nanvarstd` valueclass; `nanvar` / `nanstd` left the nan-family branches (`NanReduceOps`) and joined
`ByteExactArithmeticUnaryOps`, so no branch excuses them in any tier (`NanVarStd_NoDivergenceIsExcused` pins it).
`FuzzCorpusTests.NanVarStd` replays the tier. Nothing is carved (section B's 12 cells with a row longer than the buffer
joined on 2026-12-24).

**What it replaced** (fixed 2026-10-05, plan [api-parameter-parity.md](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/api-parameter-parity.md) A3). The old implementation was a
two-pass moment loop in double with its own shortcuts. A 1-D axis reduction came back `(1,)`, and keepdims was dropped
for one element and for every integer input. `ddof` at or past the non-NaN count gave 0 instead of NaN, and a ±inf
element gave 0. float16 / float32 were summed in double, complex was squared as `re² + im²`, and `dtype=` did not
exist. The nanreduce tier hid all of it under the nan-family branches: 841 shape and 261 value cases at the time.

### np.mean as NumPy's `_mean` (`mean_loops` tier) — 2026-10-05

`mean_loops.jsonl` (`gen_oracle.py mean_loops`, 6,595 cases, floor 6,400) gates `np.mean` (and `ndarray.mean`) as
NumPy 2.5.4's `_methods._mean`:

1. `rcount = _count_reduce_items(arr, axis)`: the reduced extent as an `np.intp` (a STRONG int64). It normalizes the
   axis itself, so a 0-d input refuses every axis (np.sum would take 0 and -1).
2. The loop dtype: `dtype=`, else float64 for bool / integers and float32 for float16 (with a float16 result).
3. `ret = umr_sum(arr, axis, dtype, keepdims)`: np.sum in the loop, so a cast loop casts each element first, an integer
   loop wraps and the bool loop is a logical OR.
4. `ret = true_divide(ret, rcount, out=ret, casting='unsafe')`: the float64 loop for every real dtype (rounded once into
   a float32 / float16 loop), Smith's complex division by `rcount + 0j` for complex, and an unsafe cast back for an
   integer or bool loop (an empty slice's `0 / 0` is INT_MIN, or True). A scalar takes `ret.dtype.type(ret / rcount)`,
   the same value except for a float16 result: the array branch rounds the float32 quotient into float16 (twice), the
   scalar branch the float64 quotient (once).

**Sections** (the id carries the letter):

- **L** (the bulk): every catalog layout, refilled with finite values that have fractional parts, × the 13 NumPy dtypes
  × axis {None, each axis, -1, out of range} × keepdims.
- **T**: `dtype=` for every input dtype against nine loops (float16, float32, float64, complex128, int8, uint8, int32,
  int64, bool), flat and per axis, keepdims, over C and F operands.
- **E**: empty inputs in every loop. **Z**: 0-d inputs with an axis (AxisError) and without one.
- **S**: NaN, ±inf, -0.0 and complex NaN / inf parts in one element, a length-1 axis and a row, with the float64 and
  complex128 loops (Smith's division turns the other part into NaN); uint64 past 2**63 over C and broadcast operands.
- **M**: order-sensitive values: float offsets plus noise (129 / 1,031 / 2,049 elements; 2-D C, F, transposed 3-D,
  stepped rows), int64 / uint64 near 2**62 (float64 rounds them: the slab order against the innermost pairwise order).
- **B**: `np.setbufsize(16 / 32)` over cast loops (`params.bufsize`).

Char rides through the uint16 proxy (float64 like an unsigned integer). **Bit-exact, 0 excused.** `MisalignedRegistry`
returns null for the `meanloops` valueclass, and `mean` joined `ByteExactArithmeticUnaryOps` and left the reduction
dtype, axis-NaN and summation branches, so no branch excuses it in any tier (`Mean_NoDivergenceIsExcused` and
`Mean_ReversedAndBroadcastLayouts_AreNotExcused` pin it; the narrow finding-5 row of Table 1 left on 2026-10-27).
`FuzzCorpusTests.MeanLoops` replays the tier. Nothing is carved: a cast loop's row longer than the buffer (5 cells, plan
X6) joined on 2026-12-24, and on 2026-10-27, when np.sum's routes over an operand with a reversed or a broadcast axis
became the port of NumPy's reduction iterator (plan [np-layer-dtype-logic.md](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/np-layer-dtype-logic.md) P2, D4-e), finding 5 (16 cells,
a reversed view along an axis) and the broadcast flat order (24 cells, finding 10).

**What it replaced** (fixed 2026-10-05, plan [api-parameter-parity.md](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/api-parameter-parity.md) X9, found while porting nanmean, A7).
np.mean along an axis ran its own kernel: a cast loop read each element as a double and summed in one sequential pass
(int32 → float16 never overflowed, float64 → float32 never rounded per element), a complex sum was divided part by
part, float16 summed in double, an integer or bool loop on an empty input threw `InvalidCastException` or gave a
float64 NaN, a flat integer loop did not wrap, a flat decimal mean returned float64, and the flat fallback summed a
broadcast uint64 in a wrapping uint64 accumulator. A 9,660-case probe found 2,936 of them off. The reduce tier hid the
broadcast uint64 case (101.8 for NumPy's 3.69e18) under the unbounded summation branch.

### np.nanmean as NumPy's `nanmean` (`nanmean` tier) — 2026-10-05

`nanmean.jsonl` (`gen_oracle.py nanmean`, 5,022 cases, floor 4,900) gates `np.nanmean` as NumPy 2.5.4's `nanmean`
(`numpy/lib/_nanfunctions_impl.py`):

1. `_replace_nan(a, 0)`: a K-order copy with its NaNs zeroed, and the mask. An input that is not inexact has no mask,
   and `nanmean` returns `np.mean` with the same keywords (the `mean_loops` tier's rules).
2. A non-inexact `dtype=` raises `TypeError: If a is inexact, then dtype must be inexact`, before the axis is read.
3. `cnt = np.sum(~mask, axis, dtype=intp, keepdims=keepdims)`: the first statement that reads the axis, so on a 0-d
   input axis 0 and -1 reduce flat (np.mean raises there, and does for a 0-d integer input).
4. `tot = np.sum(arr, axis, dtype, keepdims)`, then `avg = divide(tot, cnt, out=tot, casting='unsafe')`: the float64
   loop for a real dtype, Smith's complex division (an infinite part turns the other into NaN); an all-NaN slice keeps
   `0 / 0`.

**Sections:** L (every catalog layout refilled with finite values and NaNs × dtype × axis × keepdims), N (NaN
patterns: one, all, an all-NaN slice per axis, ±inf, a NaN or inf complex part), T (`dtype=` for every input against
nine loops), S (special values in one element, a length-1 axis and a row), B (`np.setbufsize` fills of cast loops), M
(order-sensitive sizes up to 2,049 elements over C, reversed, stepped, F, transposed, reversed-2-D and broadcast
layouts), E (empty inputs), Z (0-d inputs with an axis). Char rides through the uint16 proxy (np.mean's route).
**Bit-exact, 0 excused.** `MisalignedRegistry` returns null for the `nanmean` valueclass; `nanmean` left `NanReduceOps`
and joined `ByteExactArithmeticUnaryOps` (`NanMean_NoDivergenceIsExcused` pins it). `FuzzCorpusTests.NanMean` replays
the tier. Nothing is carved (section B's 5 cells with a row longer than the buffer joined on 2026-12-24).

**What it replaced** (fixed 2026-10-05, plan [api-parameter-parity.md](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/api-parameter-parity.md) A7). The old implementation ran its own
struct kernels in double: an integer or bool input dropped keepdims for a flat reduction, float16 / float32 were summed
in double (float16 overflow stayed finite), a complex sum was divided part by part, and `dtype=` did not exist. The
nanreduce tier hid it under the nan-family branches: 117 shape and 45 value cases at the time.

### numpy.ma's mean / var / std / anom (`ma_meanvar` tier) — 2026-10-06

`ma_meanvar.jsonl` (`gen_ma_oracle.py meanvar`, 26,544 cases, floor 21,000) gates `np.ma.mean` / `np.ma.var` /
`np.ma.std` / `np.ma.anom` as numpy.ma's statements (`numpy/ma/core.py`, plan [api-parameter-parity.md](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/api-parameter-parity.md) A6):
without a mask, ndarray's `_mean` / `_var` run on the masked array (their `true_divide(out=...)` meets
`MaskedArray.__array_wrap__`'s divide domain); with a mask (an all-False one too), `sum * 1. / count` through
ma.true_divide, `self - mean` through ma.subtract, the square in place (complex `abs(danom) ** 2` through ma.power), the
division by `count - ddof` and the replaced mask; std is ma.sqrt of the variance (and ignores `mean=`); anom is
`self - mean`.

**Two more fields, and error cases.** The other ma tiers compare `filled(0)` and `getmaskarray`, which leave a masked
slot's data a wildcard and cannot tell an all-False mask from nomask. Each case here also records `raw` (the result's
data at EVERY slot, C order, NaN tokenized) and `form` (`masked` for the singleton, `scalar` for a NumPy scalar or a
0-d result without a mask, `nomask`, or `mask` for a mask array, an all-False one included), and `RunMaCorpus` compares
both (`CompareMaskedRaw`, `MaResultForm`). NumPy's errors are cases too (294: AxisError texts, the broadcast ValueError
of a `mean=` that does not broadcast, the "output array is read-only" of a 0-d domain hit, the "Changing the dtype to a
subarray type" of a masked complex deviation, the boolean-subtract TypeError), checked by `CheckMaError` — the first ma
tier with error cases.

**Sections:** L (every catalog layout × the 13 dtypes × nomask / all-False / some; mean, var, anom over each axis),
K (all masked, one unmasked element per row, a masked first row, some; keepdims; ddof 0 / 1 / 2 / 5), T (`dtype=` in
eight loops for every input), V (the `mean=` forms of var: Python float / int / complex — weak without a mask, strong
through ma.subtract with one — np.float32 / np.float64, plain / masked / 0-d arrays carried as a second operand, a
mean that does not broadcast; std with two of them, which it ignores), S (non-finite values, squares that overflow,
-0.0, integer extremes), M (130 / 1031 elements and a 19x13 block in C, F and permuted layouts: the pairwise order),
E (empty inputs), Z (0-d inputs with an axis, out-of-range axes).

**Bit-exact, 0 excused.** `MisalignedRegistry` returns null for the `mameanvar` valueclass and `CompareMasked` runs none
of the ma harness's own excuses for it (`strict`); `ma_reduce` holds the four functions strict too, its 3 finding-5
cases included since 2026-10-27. **Nothing is carved** since then: the 165 cells carved until 2026-10-27 (26,379
cases before), whose mean sums the operand view on a layout np.sum summed in another order (a reversed view along an
axis, finding 5: 38; a broadcast operand reduced flat or along its stride-0 axis, finding 10 and X12: 127), are in
the tier since np.sum's routes over those operands became the port of NumPy's reduction iterator (plan
[np-layer-dtype-logic.md](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/np-layer-dtype-logic.md) P2, D4-e), and the carve's machinery (`_mv_carved`, `--uncarved`) left with them.
**Planted bugs:** 14 edits to the port (the mask not replaced, squares into a C-order buffer, the
domain fill 0, no `* 1.`, no put-back, no non-finite square mask, a strong `mean=` without a mask, `cnt < 0`, C-order
intermediates, no mask shrink, no float16 cast back, anom expanding axis 0, no zero-count `masked`, no domain without a
mask), each killed by the tier (2 to 3,197 cases) and separately by `Ma/np.ma.meanvar.NumPyPort.Test.cs`.

**What it replaced** (fixed 2026-10-06). The old masked reductions computed their own formula: a slice NumPy masks
carried NaN instead of the masked 0, an unmasked inf stayed where NumPy masks it into 0.0, the variance kept the
divide's mask, and the masked mean of a float32 stayed float32. `ma_reduce` hid it under the summation and dtype
blankets (`IsMaVarStd` / `IsMaMean`, 254 cases).

### numpy.ma's put (`ma_put` tier) — 2026-10-08

`ma_put.jsonl` (`gen_ma_oracle.py put`, 3,660 cases, 1,900 of them NumPy errors, floor 2,900) gates `np.ma.put` as
`MaskedArray.put` / `ma.put`'s statements (`Ma/NDMaskedArray.cs`): under a HARD mask `mask = self._mask[indices]; values
= narray(values, subok=True); values.resize(indices.shape); indices = indices[~mask]; values = values[~mask]`, then
`self._data.put` and the mask update. A section of hand cases (the rundown's and the probes' — each under a hard mask, a
soft mask, a nomask hard array and as a plain target; 3-D, (1, n), (n, 1), 0-d and empty targets; the literal
conversion of both branches) and a random section (every dtype × 260 draws over the target layouts, mask kinds, hard /
soft / plain targets, index kinds, value kinds and modes).

**Params** (`OpRegistry.Ma` `put`): `mode`; `hard` (harden the target); `plain` (the target is the plain data view:
`ma.put` runs `ndarray.put`); `vkind` — `array` (the ndarray operand; `vown`: NumPy OWNED it, so the replay copies the
reconstructed view, which never owns its data — the hard branch's resize answers an owning array with the reference-count
text and a view with the OWNDATA one), `list` (a Python list: the operand holds `np.array(list)`; the replay passes the C#
typed array, which NumPy's in-range list values convert like), `scalar` (`value` + `vtype`), `masked` (the masked-array
operand), `constant` (`ma.masked`). The ma_select tier's put cases carry no params (a plain ndarray into a soft mask).

**Bit-exact, 0 excused, STRICT types.** `MisalignedRegistry` returns null for valueclass `maput`, `CompareMasked` runs
none of the ma harness's own excuses for it, and `CheckMaError` requires NumPy's exception TYPE (only OverflowError →
`OverflowException` and ValueError → the house `IncorrectShapeException` of `ndarray.resize` are mapped,
`StrictErrorTypes`), so an IndexError regressing to `IndexOutOfRangeException` turns the tier red. Cases record the
mutated target's `form` (nomask after an all-False shrink) and `raw` data (the masked slots' data: the soft branch writes
a masked values' data, the masked constant's 0.0 included).

**Generator traps.** `np.ascontiguousarray` turns a 0-d index into shape (1,) — the index operand is `np.array(idx)`;
`describe()` serializes a base in C order, so an F-order values array is described as the transpose of a C buffer; the
operands are described BEFORE NumPy runs, because NumPy's `values.resize` relabels a values view in place.
**Replay trap:** a C# conditional of an `NDArray` and an `NDMaskedArray` arm takes one arm's type, and the implicit
`NDArray` → `NDMaskedArray` conversion wrapped the plain target in a NEW masked array (whose filled data hid the masked
slots) — cast both arms to `object`. **Leak sweep:** put mutates its target, so the sweep's measured runs start from the
state its warm run left (a nomask hard target the warm run gave a mask now refuses masked values); for the mutators
(`ma.put`, `ma.putmask`) the measured region tolerates that exception (`MaskedMutators`).

**Aliasing is the `aliasing` tier's job.** Every `ma_put` operand is its own buffer, so this tier cannot see `np.put`'s
overlap rule (PyArray_PutTo copies the target first when its values or indices may share memory with it): the planted
"put ignores overlap" bug stayed green here. The aliasing tier's `put_selfvals` (180 cases: the values a view of the
target, `params.vslice` over its flat C view, `":"` the target itself) and `put_selfidx` (63: the indices a view of an
integer target, `params.islice`; uint64 is absent — put's 'safe' index cast refuses it) rebuild the view inside the case
(`OpRegistry.PutIntoSelf`), over a COPY of the reconstructed target: the leak sweep replays each case twice over the same
operands, and a second put into the first one's result reads its written values as indices (out of bounds under
`raise`). The overlap bug turns 50 of them red.

### numpy.ma's fill value (`ma_fill` tier) — 2026-10-08

`ma_fill.jsonl` (`gen_ma_oracle.py fill`, 3,867 cases, 327 of them NumPy errors, floor 3,500) gates the fill value as
NumPy stores it (`Ma/NDMaskedArray.cs`: `CheckFillValue` = `_check_fill_value`, `DefaultFill` = its None branch, the
`fill_value` getter / setter, `UpdateFrom` = `_update_from`, `FinalizeFrom` = `__array_finalize__`). NumPy's answer
depends on CALL HISTORY — the getter materializes the default at its own dtype, the setter writes into a stored array that
derived arrays may share — so each case is a short SCRIPT the replay runs step by step (`OpRegistry.Ma` `FillScript`):

**Params:** `fill` (the constructor's fill_value, a value spec), `steps` (`read`, `set` / `setfn` (`ma.set_fill_value`)
with a value spec, `derive` with a kind — astype:<dtype>, view, view:<dtype>, viewfill, slice, fancy, copy, ravel,
reshape, transpose, sqrt, negative, add1, gt, array, arraycopy, byteswap, argpartition, sort, cumsum, take, clip,
masked_where — and `setparent`), `observe` (`fill` / `parentfill`: the getter as a 0-d array of its scalar's dtype;
`filled` / `filled_arg`; `repr` (text); `common` (`common_fill_value(x, parent)`, the text `None` when null)). A value
spec is `{"t": kind, "v": value}`: int (a decimal string past 2**53: `BigInteger` past long), float (NaN / inf as
strings), complex, bool, str, bytes, f16 (`Half`, NumPy's float16 scalar), `np:<dtype>` (a NumPy scalar: a STRONG 0-d
array in C#), `arr1:<dtype>` (the deprecated non-scalar fill), none.

**Bit-exact, 0 excused, STRICT types** (valueclass `mafill`, as for `maput`). Not cases: text DATA (a number into text
formats, bytes into a number parses: the string oracle's `strma` / `tma` sections gate them; and `describe()` serializes
no text dtype), a
`filled()` NumPy can only answer with its OBJECT-array fallback (unit-pinned: NumSharp raises NotSupportedException), and
argpartition's repr (introselect's arrangement between pivots is no NumPy contract; its fill is observed).

**Traps:** a C# conditional of a `string` arm and an `NDArray` arm is typed NDArray through the implicit string -> NDArray
conversion (`common`'s `"None"` became a text array) — cast both arms to `object`; the replay releases every masked array
a script built (data, mask, stored fill, each distinct array once, never the operand's), and the leak harness now counts
a masked result's stored fill as part of the result (`CollectDisposables`) and keeps the operands' and fixtures' fills
(`Keep()`, `LeakFixture.KeepNow`): a fill an entry materialized on a fixture is shared by every array later derived from it.

### numpy.ma's arraysetops (`ma_setops` tier) — 2026-10-08

`ma_setops.jsonl` (`gen_ma_oracle.py setops`, 7,030 cases, floor 5,580) gates `np.ma.unique` (with `return_index` /
`return_inverse`: a `masked_tuple` whose index slots are nomask), `in1d`, `isin` (both with `assume_unique` / `invert`),
`intersect1d`, `setxor1d`, `union1d` and `setdiff1d` as numpy.ma's statements (`numpy/ma/extras.py` over `_unique1d`,
`ma.concatenate`, the masked sort / argsort and the masked `==` / `!=`; `Ma/NDMaskedArray.SetOps.cs`). Cases record
`form` (masked singleton / scalar / nomask / mask), and in1d / isin also `raw` (the flag data under a masked slot is
`smask == omask`); the params `plain` and `hard` list the operands NumPy received as a plain ndarray (`ma.unique` then
runs np.unique proper) or hardened (`ma.unique`'s in-place sort ORs a hard mask).

**Sections:** H (NumPy's own `TestArraySetOps` inputs, incl. the 2x3x4 isin), R (every op variant × the 13 dtypes ×
26 random draws: sizes 0–40, pools small / special — NaN, ±inf, ±0, the dtype extremes — / wide, mask classes nomask /
all-False / some / all, 12 % plain and 15 % hard operands, the first operand contiguous / stepped / reversed / 2-D /
transposed / 0-d), P (mixed dtypes, the concatenation promotes), B (4,500 / 600-element integer operands, past the
4,096 from which NumSharp argsorts a masked integer array as "the unmasked values, then the masked slots", with and
without the dtype maximum among the unmasked values). NumPy's errors are cases too (`CheckMaError`).

**How cases are chosen.** NumPy's 'quicksort' (np.unique's argsort with `return_inverse`, `MaskedArray.sort`'s default
kind) is not stable — 32/64-bit dtypes go through x86-simd-sort's AVX2 / AVX-512 networks, the others through introsort
past 16 elements — so its order among EQUAL keys is host-dependent, and NumSharp's sort is stable. The generator replays
a stable copy of NumPy's statements (`test/oracle/ma_setops_reference.py`) and keeps a case only when NumPy's observable
answer (filled(0), mask, dtype, shape, form, raw) equals it. The reference marks a case SENSITIVE when an unstable sort
meets a group of equal keys that are not interchangeable (a masked slot keyed by the fill value beside an unmasked value
equal to it, two unmasked values that compare equal with different bits, or the NaN collapse's searchsorted reading the
raw data of masked slots whose NaN-ness differs); every dropped case must be SENSITIVE, else the generator stops (a
dropped case that is not would mean the reference is not NumPy's statements). 221 cases were dropped at generation.

**Bit-exact, 0 excused.** `MisalignedRegistry` returns null for the `masetops` valueclass and `CompareMasked` runs none
of the ma harness's own excuses for it (`strict`). **Planted bugs:** 8 edits, each killed by the tier (15 to 2,275 red
cases): the masked `==` / `!=` ignoring the masks, the NaN collapse behind a masked last slot, in1d without its inverse
indexing, the argsort keying `-0.0` below `+0.0`, complex unique keeping the last NaN, the masked sort ignoring a hard
mask, and the integer fast path putting the masked slots first or ignoring an unmasked dtype maximum (the last two only
section B reaches). `Ma/np.ma.setops.NumPyPort.Test.cs` kills the first six too.

**What it replaced.** The plain set operation over the compressed values plus one masked entry by a presence rule: an
in1d / isin flag was never masked (the 8 `ma_sortsetops` cases failed once their `[known gap]` excuse was removed), NaN
and masked slots never shared a sort, and `ma.unique` had no index outputs. `ma_sortsetops` is green with the port and
lost its complex128 unique excuse (13 cases: `np.unique`'s complex path is NumPy's hash now).

### np.copyto as NumPy's `array_copyto` (`copyto_full` tier) — 2026-10-06

`copyto_full.jsonl` (`gen_oracle.py copyto_full`, 13,462 cases, floor 12,000) gates `np.copyto(dst, src, casting,
where)` as NumPy's `array_copyto` → `PyArray_AssignArray` / `PyArray_AssignRawScalar` (plan
[api-parameter-parity.md](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/api-parameter-parity.md) X16, with X11's masked kernel). Each case records the destination's WHOLE base
buffer after the call (operand 0 carries its prior contents), so a write outside the view, into a masked-off slot or
through an overlapping source is caught, and NumPy's errors are cases too (`_error_case`, verbatim texts).

**Sections:** M1 (13 dtypes × 1-D / 2-D / 3-D × destination C / F / strided / reversed / offset / transposed × 14 masks:
none, random, all true / false, alternating, row, column, strided, reversed, 0-d true / false, the C# literals
`true` / `false`, a one-element mask), M2 (13 dtypes × source F / strided / reversed / offset / transposed / row /
column / 0-d / one element / an extra leading unit axis / a read-only `broadcast_to` view × 5 masks), M3 (131 and
4 × 37 elements: the SIMD blend's unrolled pairs, single vectors and tails at every element width), X (16 cast pairs ×
layouts × masks × `same_kind` / `unsafe`), O (1,100 overlapping views of ONE buffer, 1-D and 2-D, stepped, reversed
and transposed, masked or not: NumPy's temporary or its raw 1-D order), S (C# literal sources as NumPy's Python
scalars: weak ints from 0 to 2**64 and below -2**63, floats with ±0 / inf / NaN / 65504 / 65520, complexes, and the
strong bool, × 13 dtypes × the five casting rules × masked or not), Z (0-d and empty destinations, strong 0-d
sources: cast and wrapped, never range-checked), E (43 error jobs: every check against every later one, so the ORDER
is gated), R (a redundant self-copy, read-only or not). Cases per section: M1 2,626, M2 1,729, M3 819, X 2,688, O 1,100, S 4,266, Z 184, E 43, R 7; 2,662 of them are NumPy errors.

**Bit-exact, 0 excused.** `MisalignedRegistry` returns null for the `copyto_full` op. The generator drops two classes
it cannot gate on win-amd64: a Python int at or past 2**31 that NumPy rejects with its platform-specific C `long` text
(NumSharp pins the LP64 text, as the other Python-int tiers do), and a text naming complex64 (NumSharp has one complex
width). The C# harness binds a scalar source to `np.copyto<T>` / the `BigInteger` overload by its spec kind
(`OpRegistry.Copyto.cs`), so the weak / strong split is the C# binding a port would get.

**What it replaced** (fixed 2026-10-06). A probe of 86 calls found 54 divergences on the old build: silent wrong
values for an overlapping masked copy (251 of 1,500 overlap cases), masks and sources accepted that do not broadcast,
sources with leading unit axes refused, a read-only redundant self-copy refused, weak scalars wrapped instead of
range-checked, and other errors, texts and orders. **Planted bugs:** see the plan item (each killed by the tier or
by `Manipulation/np.copyto.NumPyPort.Test.cs`).

### NEP 50 weak Python scalars (`weak_scalar` tier) — 2026-10-07, stores 2026-10-08

`weak_scalar.jsonl` (`gen_oracle.py weak_scalar`, 30,351 cases, floor 29,500) gates the six comparisons and the binary
ufuncs with one operand a Python scalar (plan [api-parameter-parity.md](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/api-parameter-parity.md) X24, X25, X2, X21), and the stores
of a Python scalar into an array (section S, plan X27). Every other
tier passes its operands as ARRAYS, which NumPy treats as strong, so no other tier could see the rule.
- NumPy 2.x promotes a Python int / float / complex WEAKLY: the ufunc runs at the array's precision, and the scalar is
  packed into the loop dtype (`PyArray_Pack`). An int goes through the correctly rounded double (two roundings past
  2^53), overflow becomes inf, and a complex compares as complex64 against a float16 / float32 array. So
  `np.array([0.1, 0.5], np.float32) > 0.1` is `[False, True]`.
- An integer array compares EXACTLY with any Python int (`special_integer_comparisons.cpp`), in range or not.
- A weak int packed into an INTEGER loop is range-checked: `np.maximum(int8, 1000)` raises "Python integer 1000 out of
  bounds for int8".

The scalar travels as the C# literal NumPy's Python scalar maps to (`params.scalar`: kind, exact value and the C# type
`cs`, the house map of np.clip / np.copyto / `initial=`). bool, the integer primitives, float, double and `Complex` are
weak Python scalars; `Half` is a strong `np.float16` (and in section S, `char` a strong `np.uint16`).

**Sections:** C (10,824: the six comparisons, array op scalar and scalar op array, through np.*, both C# operator
overloads, out= and where=; every NumPy dtype against the scalars where the precision decides; the array holds the
scalar packed into its dtype and that value's neighbours), L (532: the iterator route over reversed, stepped,
transposed and broadcast float16 / float32 arrays), A (378: binary arithmetic and np.clip bounds over float16 /
float32 arrays with int64 / uint64 literals past 2^53), O (1,612: a weak int into an integer loop, NumPy's
OverflowError), W (1,344: arrays of 150 and 163 elements through the six comparisons, both sides; the
scalar-broadcast kernels' 4×-unrolled packed-mask body, one-vector loop and tail at every lane width, which C's short
arrays never reach), E (360: empty operands broadcast against others; NumPy's empty result or its broadcast error),
S (15,301: the scalar STORED into an array at every store entry point — `params.fn` setitem_int / _neg / _slice /
_empty / _ellipsis / _fancy / _mask, fill, full, full_like, put, putmask, place, put_along_axis, insert, fill_diagonal,
pad, flat_index, flat_slice, asarray, copyto — every dtype against the range edges, the floats whose int() decides,
complexes, bools, ints past 2^53 into float16 / float32, and the NumPy scalars Half / char; the 1-D and 2-D layouts,
reversed and stepped views for the range-edge picks; the case records the array after the store, or the result).
In section S a Python scalar is `PyArray_Pack`'ed on every route; a NumPy scalar is int()-converted into a SIGNED
integer on the `PyArray_Pack` routes (integer index, slice views, fill, flat_index, pad) and CAST on the
`PyArray_FromAny` routes (fancy, mask, put, putmask, place, put_along_axis, insert, full, asarray, flat_slice) — NumPy's
own split, probed. The C# replay (`OpRegistry.WeakStore`) spells each store as C# source would bind it: an `NDArray`
parameter gets the literal's implicit 0-d array (marked `WasPythonLiteral` / `WasNumPyScalar`), an `object` parameter
the boxed literal, np.copyto its generic overload.

**Bit-exact, 0 excused.** `MisalignedRegistry` returns null for the `weak_scalar` op. The generator leaves out four
classes: a where= comparison of an integer array with a Python int outside its dtype (NumPy 2.4.2 and 2.5.4 SEGFAULT there,
probed), a bool array against a Python int past int64 and a store error naming the C `long` ("too large to convert",
"too big to convert": the text differs by platform; unit tests pin the LP64 texts), and np.copyto's complex64 cast
text (NumSharp has one complex width).

**What it replaced** (fixed 2026-10-07): comparisons promoted a 0-d operand strongly, so a float32 / float16 array
compared with a Python float at float64. Binary ufuncs wrapped an out-of-range weak int (`int8 + 1000` gave `[-23,
-22]`) and cast an int past 2^53 into a float loop once instead of twice. **Planted bugs:** 8 edits to the pack and the
dispatch, all killed (6–1,228 cases each); section W kills a wrong lane order in the packed mask store. Section S
replaced silent wraps at every store (`a[0] = 1000` on int8 stored -24, `np.full(3, -1, dtype=np.uint8)` 255,
`uint8.fill((Half)300)` raised where NumPy casts to 44); 5 planted store bugs (an unmarked literal, the NumPy-scalar
route ignored, np.full casting its Python int, np.pad's ChangeType, flat_index's raw error) were killed with 54–2,030 red
cases each.

### np.power's float loops (`power_fast` tier) — 2026-10-06

`power_fast.jsonl` (`gen_oracle.py power_fast`, 7,902 cases, floor 7,500) gates np.power and np.float_power as NumPy
2.5.4's float power loops (plan [api-parameter-parity.md](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/api-parameter-parity.md) X13, X19, X20):
- DOUBLE_power / FLOAT_power write `1/x`, `1`, `sqrt(x)`, `x` or `x*x` for an exponent of -1, 0, 0.5, 1 or 2 when the
  exponent's STEP in the inner-loop call is 0, and call pow otherwise;
- HALF_power is powf on the exactly widened halves, with no fast path;
- np.float_power calls pow on every element.

Which calls see step 0 is NumPy's trivial-loop and NpyIter decision, so the cases walk it. Each base holds values on
which the fast path and pow differ (`757.7617475757002 ** 2`, `-0.0 ** 0.5`, `-inf ** 0.5`, `72.21291942905373 ** -1`,
a signalling NaN). With an out, the case records the out's WHOLE base buffer, so a masked-off slot or a write outside
the view is visible. `params.bufsize` sets `np.setbufsize` for the call.

**Sections:** A (3,640: plain calls; every float base layout × 0-d, one-element, `(1,1)` and broadcast exponents × the
fast values, 3, NaN and 0.50000001 — 0.5 in a float32 loop — as arrays, Python floats and Python ints), B (1,542:
integer, bool and complex bases, the float loop through a cast and the integer loops; 76 errors), C (244: casts the
trivial loop copies — 1-D, at most bufsize elements — or the iterator buffers, at `np.setbufsize(256)` and the
default), D (388: varying exponents — columns, middle axes, rows, strided, extra leading axes — across NpyIter's
buffering threshold, with out= and where=), E (1,536: out= and where= with single-valued exponents; C, F, strided,
other-dtype, in-place and overlapping outs × four masks; 132 errors), F (180: dtype= picks the loop), G (216:
float_power), I (129: two boundaries a mutation pass found unguarded — one-element operands of one shape with an out
of another dtype, which NpyIter runs at step 0, and rows of exactly bufsize with every input cast, where the buffering
setup stops the core), H (27: empties and power's errors in NumPy's order; 11 errors).

**Bit-exact, 0 excused.** `MisalignedRegistry` returns null for the `power_fast` op. The generator leaves out classes
that are other items: a 0-d float32 / float16 base with a Python-scalar exponent (NumSharp read every 0-d operand as a
weak scalar until 2026-11-03, parity QA-05; the generator still skips the class, which a regeneration can now add),
complex bases with non-integer exponents (F5, `npy_cpow`), unsigned
bases with -1 (plan X21: NumPy's OverflowError) and an out= that does not broadcast (plan X22: the text, NumPy's since
2026-10-27, pinned by `UfuncOutWhereTests`).

**What it replaced** (fixed 2026-10-06): 1,785 of the first 7,773 cases differ on the parent (`6f00ae14`). The out= and
where= routes called pow for a 0-d exponent; a `(1,) ** (1,)` call took the fast path where NumPy's trivial loop calls
pow; a column exponent never took it; float16 took the fast path or a double bridge; float_power took np.power's fast
path. **Planted bugs:** 13 edits to the step decision, the exponent handling and the kernels. The tier kills all 13;
before section I, two survived (plan finding 27).

### np.arange as NumPy's `PyArray_ArangeObj` (`arange_full` tier) — 2026-10-29

`arange_full.jsonl` (`gen_oracle.py arange_full`, 475 cases, floor 450) gates np.arange as NumPy 2.5.4's
`PyArray_ArangeObj` (`ctors.c`; np-layer dtype plan, P3's D4 fix):
- the length is `ceil((stop - start) / step)` in Python's arithmetic on the bounds (a float division, or a Python int's
  correctly rounded true division), an underflowed quotient of a nonzero difference counted by its sign, the ceiling
  range-checked against npy_intp;
- `start` and `start + step` are stored through the dtype's `setitem`, the rest by its `fill`: `start + i * delta` in the
  dtype's own arithmetic, `delta` the difference of the two stored elements (float32 in float32, float16 in float32
  rounded per element, complex by parts, integers in C's promotion, wrapping).

**Sections:** A (355: float ramps for the discovered dtype, float64, float32, float16 and complex128 — 60 random bounds
and steps each, plus the classic decimal steps, a constant ramp past 2**53, a 1e-15 step, subnormal-scale bounds, a
float16 overflow to inf), B (77: integer dtypes over float bounds — fractional steps that make `delta` 0 or round it
away, and ramps that wrap past their first two elements; bool's two-element limit), C (16: Python-int bounds through
the `(long, long, long)` overload — exact past 2**53, the 2**63 quotient that NumPy's x86 cast makes an empty array, a
zero step), D (27: the length's edges and NumPy's errors in NumPy's order — the dtype's fill function first,
ZeroDivisionError, NaN, past npy_intp, past the byte limit, the stores' OverflowErrors).

**Bit-exact, 0 excused.** `MisalignedRegistry` returns null for the `arange_full` op. The generator leaves out the stores
whose error text follows the platform C long (an int32 or wider store past 2**31).

**What it replaced:** 272 of the 475 cases fail on the parent (`95b7167e`), whose np.arange computed every float ramp as
`start + i * step` in double (68 % of random float64 calls, 92 % of float32 and 91 % of float16 differ from NumPy that
way), took the `long` bounds through double (`np.arange(2**60, 2**60 + 3)` was empty), wrapped an out-of-range `start`
or `start + step` instead of raising NumPy's OverflowError, refused a zero step and any step below 1e-15 with its own
ArgumentException, and refused text dtypes with its own error.

### The array-object oracle (`view_flags` / `out_flags` / `shape_args` / `array_args` tiers) — 2026-10-07

`test/oracle/gen_viewflags_oracle.py` gates the OBJECT an API returns, not only its values: is it a view of an
operand, a copy, or the operand itself; what are its C / F / OWNDATA / WRITEABLE / ALIGNED flags and byte strides;
for `out=`, is the returned array the out itself, and which slots of the out's buffer did the call write; and does a
shape argument mean the same in every C# spelling. Replayed by `FuzzCorpusTests.ViewFlags.cs` (the four gates) through
`OpRegistry.ViewFlags.cs`, which calls each API directly and returns its result object untouched (the ordinary registry
composes calls, and a composed result carries the harness's flags).

**Schema additions** (all optional, so older rows read unchanged): an operand's `own: true` rebuilds it as an OWNER
(OWNDATA set; without it every reconstructed operand is a view of its buffer) and `writeable: false` as read-only; the
expected record's `mem` holds `flags` (the five above), `strides` (bytes; an axis of extent 0 or 1, and every axis of
an empty array, read 0 on both sides — NumPy assigns those per loop path), `shares[i]` (`np.shares_memory` with operand
`i`), `same[i]` (the result IS operand `i`) and `scalar` (NumPy returned a NumPy scalar); a tuple's `xshare` / `xsame`
list the slot pairs that share memory or are one object (`np.diag_indices` returns one array in every slot). Compared by
`FuzzCorpusTests.CompareMem` / `CompareCrossSlots`. Values are the small integers -1..3 in every dtype, so a value
difference can only mean a wrong element was read.

| File | Op key | Gate + carved | Coverage |
|---|---|---|---|
| `view_flags.jsonl` | `viewflags` (`params.fn`: 194 APIs) | 7,695 + 209 (7,679 + 225 until 2026-11-08; 7,294 + 610 until 2026-10-12) | V1 reshape / transpose / flip / diagonal views over 21 source layouts (C and F owners, transposed, permuted, stepped, reversed, a C-contiguous view at an offset, read-only owner and view, broadcast, same-shape broadcast, 0-d owner and offset view, 1×1, a unit axis, empty); V2 complex parts; V3 conversions (`asarray` / `array` / `copy` / `require` / `astype` / `view` / `getfield` …, every order and copy flag); V4 a 13-dtype sweep; V5 indexing (basic, integer, fancy, mask); V6 tuple results (`split`, `unstack`, `nonzero`, `meshgrid`, `broadcast_arrays`, `unravel_index`); V7 creators; V8 einsum's view path; V9 the copy family; V10 `tril` / `triu` / `diagflat`, partitions, the nan-reductions, `count_nonzero`, the FFT family, `eye` / `identity` / `tri` / `mgrid` / `ogrid`, the index-tuple generators, ndarray methods; K1–K3 the layout of ufunc and reduction results |
| `out_flags.jsonl` | `outflags` (149 APIs) | 1,072 + 4 | `f(..., out=o)` for every ufunc, reduction, scan, product, FFT transform and ndarray method that takes `out=`, with `o` in six layouts (C and F owners, an offset view, a stepped view, a transposed view, a reversed view): slot 0 is the returned object (its `same` flag says it IS `o`), slot 1 the whole base buffer behind `o` after the call (prefilled with markers, so a write outside the view or a missed slot shows); NumPy's refusals are error cases |
| `shape_args.jsonl` | `shapearg` (12 APIs) | 567 + 24 (537 + 54 until 2026-10-12) | the same dims in each C# shape form: `Shape`, `long[]`, `int[]`, `int`, and `view:<layout>` (a view's Shape of the same dims, built by `RandomApi/ViewSizeLayouts.cs`) — `zeros` / `ones` / `empty` / `full` / `reshape` / `ndarray.reshape` / `broadcast_to` / `resize` / `tile` / `indices` / `indices_sparse` / `empty_like`, NumPy's refusals included |
| `array_args.jsonl` | existing op keys (`valueclass` `arrayarg`) | 356 + 16 (355 + 17 until 2026-11-08; 335 + 37 until 2026-10-12) | 55 SECONDARY operand positions (indices, condition, `v`, `sorter`, bins, weights, `xp` / `fp`, `b`, `x2`, values, `a_max`, `x` / `y`, the choice lists, `ar2`, `y` of cov …) in up to nine layouts: C, F, transposed, stepped, reversed, offset, read-only, broadcast, 0-d |

**The carve.** `_gap_of` files every case NumSharp is known to answer differently into `corpus/gaps/<tier>_gaps.jsonl`
under a gap id (the `GAPS` table in the generator describes each); the gates hold the rest with zero excuses
(`MisalignedRegistry` returns null for the three vehicle keys and for `valueclass` `arrayarg`). The `*_KnownGaps` tests
(`[TestCategory("OpenBugs")]`, excluded from CI) replay the gap files, fail while any carved case still diverges, and
print, per id, how many still diverge and how many now match NumPy — a fixed gap shows as matching. The carve was drawn from a replay of the uncarved
matrix and is exact: every carved case diverges, no kept case does. To redraw it after a change:
`python gen_viewflags_oracle.py all --uncarved <dir>`, copy the files over the build output's corpus, run the four
gates with `NUMSHARP_ORACLE_FAILURE_DUMP=<file>`, and compare the dump with `_gap_of`'s rules.

**VF29 fixed**. With `keepdims=True`, `np.median` and `np.nanmedian` return a writable 0-d view even when the input
has no axes. The four cases for 0-d owners and offset views are back in the `view_flags` gate.

**Redrawn 2026-10-12, when branch strings was rebased onto journey4** (34 ids and 474 carved cells since): strings'
fixes made VF03, VF05, VF11, VF18, VF23, VF24, VF25, VF28, VF33, VF35, VF39 and VF40 match NumPy (their rules are
dropped) and narrowed VF01 (no longer `np.unravel_index` of a 0-d), VF08 (np.median / np.nanmedian only), VF12
(`np.array(copy=True)` only), VF26 (no longer np.resize or an empty np.tile) and VF32 (`np.nan_to_num(copy=True)` only).
The replay of the gap files named the matching cases (231 moved back into the gates); the redrawn carve is exact again.
The list below is the one found at delivery.

**Redrawn 2026-11-11** (13 ids and 165 carved cells since; 14 and 177 after the first of the two steps the same day): the
scalar plan (branch `feat/numpy-scalars`) makes a 0-d NDArray NumPy's scalar unless `np.array` / `np.asarray` built it,
read-only wherever NumPy hands a scalar out. Its return points (`PyArray_Return`: every ufunc, and clip, round,
nan_to_num, conj, dot / inner / kron of 0-d or 1-D pairs) give a fresh 0-d result back as that scalar, so VF01 matches
NumPy (72 cases moved back: VF01 71, VF02 1); its element access (`array_item` / `PyArray_Scalar`: a full integer index
reads a read-only 0-d COPY of the element, `z[()]` included, and so does `np.flip` of a 0-d, whose indexer is `z[()]`)
makes VF02 match too (12 cases moved back). Both rules are dropped and their cases moved back into `view_flags` the
same way.

**Redrawn 2026-11-08** (15 ids and 249 carved cells since): the ufunc result-layout port (branch `qa/ufunc-keeporder`,
re-ported onto the 0.80.0 release) gives a fresh elementwise result NumPy's layout — `try_trivial_single_output_loop`'s
plain C / F allocation when every N-D input is aligned, uncast and C- or F-contiguous alike, NpyIter's K order otherwise
— so np.positive of a read-only owner or a same-shape broadcast is a fresh writeable array (VF14; its identity loop was a
storage clone that kept the read-only flag). np.median along an axis takes its mean's layout over the partitioned K-order
copy, so VF08's np.median half matches (np.nanmedian's numpy.ma chain stays carved), and np.ldexp's operand
materialization copies a C-contiguous view at a non-zero offset before its kernel reads it (VA05). VF14's and VA05's
rules are dropped, VF08's is narrowed to np.nanmedian, and their 17 cases (VF14 2 and VF08 14 `view_flags`, VA05 1
`array_args`) moved back into the tiers the same way; `OpenBugs.ViewFlags.cs`'s VF14 and VA05 pins are untagged.

**Redrawn 2026-11-06** (17 ids and 266 carved cells since): every np.fft transform lays its result out as NumPy's
`_raw_fft` allocates it, `empty_like(a, shape=..., dtype=...)` in the input's K order (parity QA-48), so VF36 (an F,
transposed, permuted or broadcast input's spectrum in C order) matches NumPy; its rule is dropped and its 78
`view_flags` cases moved back into the tier the same way. The same replay found two carves converged before it, with
batch 10's np.where and the reduction work that landed after it: VF37 (np.nanmean along an axis with keepdims owns its
result; 23 cases) and VA03 (np.where reads an `np.split` child from its offset; 1 `view_flags` + 3 `array_args` cases).
Their rules are dropped too and their cases moved back; VA03's two pins in `OpenBugs.ViewFlags.cs` are regression tests
now, and QA-48's pin lives on as `NumSharp.Tests/Fourier/np.fft.ResultLayout.Test.cs`.

**Redrawn 2026-11-05, once more** (20 ids and 371 carved cells since): a fresh ufunc result takes NpyIter's K layout of
its operands — the binary, comparison, float-tier, unary and two-output ufuncs, np.where's iterator, np.diff's subtract
— np.cumsum / np.cumprod allocate in the accumulate iterator's K order, np.nan_to_num copies in np.array's K order, and
np.round's decimals = 1 is `PyArray_Empty(ISFORTRAN)` (parity QA-36). VF06 (ufuncs over a permuted input), VF07
(np.arctan2 of F inputs), VF09 (the scans), VF10 (np.diff), VF32 (np.nan_to_num), VF34 (np.round) and VF38 (np.tril /
np.triu of a permuted input, an np.where) match NumPy; their rules are dropped and their 55 `view_flags` cases moved back
into the tier the same way. They had no pin in `OpenBugs.ViewFlags.cs` (QA-36's pin covered the class;
`Math/UfuncResultLayout.Test.cs` holds it now).

**Redrawn 2026-11-05, again** (27 ids and 426 carved cells since): np.array(a) of an NDArray is NumPy's
`PyArray_NewCopy(a, NPY_KEEPORDER)`, i.e. np.copy(a, 'K'): a fresh writeable owner in the source's memory order (parity
QA-35). VF12 (np.array's copy of a permuted / broadcast input in C order) matches NumPy, and VF14 keeps only
np.positive of a read-only operand. VF12's rule is dropped, VF14's narrowed, and their 4 np.array `view_flags` cases
moved back into the tier the same way; `OpenBugs.ViewFlags.cs`'s VF14 pin keeps the np.positive half.

**Redrawn 2026-11-05** (28 ids and 430 carved cells since): np.nansum / np.nanprod are NumPy's statements (np.sum /
np.prod of `_replace_nan`'s copy, parity QA-15), and their one-element shortcut reads a view from its offset, so VF30
matches NumPy. Its rule is dropped and its 8 `view_flags` cases moved back into the tier the same way;
`OpenBugs.ViewFlags.cs`'s two nansum / nanprod pins are untagged.

**Redrawn 2026-11-04** (29 ids and 438 carved cells since): np.broadcast_arrays returns an operand that already has the
broadcast shape as itself and keeps a read-only operand's views read-only, as NumPy 2.5.4 does (parity QA-34,
`f0a00d4a`), so VF17 matches NumPy. Its rule is dropped and its 6 `view_flags` cases moved back into the tier the same
way; `OpenBugs.ViewFlags.cs`'s broadcast_arrays pin is untagged, and the strings oracle's VF17 layout excuse is gone.

**Redrawn 2026-10-26, again** (30 ids and 444 carved cells since): np.linalg.multi_dot hands out= to its final
np.dot, as NumPy's does (the np-layer-dtype-logic plan's P2), so an out np.dot refuses (F, stepped, transposed,
reversed) is refused and VO01 matches NumPy. Its rule is dropped and its 4 `out_flags` cases moved back into the tier
the same way; `gaps/out_flags_gaps.jsonl` is empty, and `OpenBugs.ViewFlags.cs`'s multi_dot pin is untagged.

**Redrawn 2026-10-26** (31 ids and 448 carved cells since): np.matvec / np.vecmat relabel their product in place
instead of returning a reshaped view (the np-layer-dtype-logic plan's P2), so their results own their data and VF27
matches NumPy. Its rule is dropped and its 12 `array_args` cases moved back into the tier the same way. np.matmul's
vector-vector result is NumPy's scalar stand-in since the same day (an owner, read-only), so matmul leaves VF01's rule
and its 1 `view_flags` case moved back too.

**Redrawn 2026-10-25** (32 ids and 461 carved cells since; 33 and 465 after the numpy.char phase-2 work of 2026-10-15
fixed VF31 and VF26's `getfield` part): np.searchsorted reads its keys and its sorter from a view's offset (the
np-layer-dtype-logic plan's P2), so VA01 matches NumPy. Its two rules are dropped and its 4 cases (2 `view_flags`,
2 `array_args`) moved back into their tiers at the positions the generator gave them (the id's trailing counter), not
regenerated; `OpenBugs.ViewFlags.cs`'s two searchsorted pins are untagged.

**What it found** (47 ids and 717 carved cells at delivery; 46 and 705 since VF15 was fixed on 2026-10-09):
- *Silent wrong values* — a C-contiguous view at a non-zero offset (an `np.split` / `np.unstack` / `np.array_split`
  child) is read from its parent's start by `np.searchsorted` (`v`, `sorter`, the method too: VA01), `np.where`
  (condition, `x`, `y`: VA03, converged by 2026-11-06), `np.ldexp` (`x2`: VA05, fixed 2026-11-08), `np.nansum` / `np.nanprod` with `axis=None` (VF30),
  `np.repeat` / `ndarray.repeat` (VF39), `np.unique` and the set routines that call it (VF40); `a[:, idx]` on such a
  view throws (VF22). The offset view's owner holds the sentinel 7 outside the window, so an order-free result (a sum,
  a unique set) shows a misread too.
- *Read-only*: np.positive of a read-only array stays read-only (VF14, fixed 2026-11-08; np.array's copy is writeable
  since parity QA-35), a basic index of a read-only broadcast through the
  `object[]` indexer is writeable (VF23), `np.broadcast_arrays` hands a read-only broadcast back writeable (VF17),
  `np.median` / `np.nanmedian` of a 0-d with keepdims was read-only (VF29, fixed).
- *View, copy or the operand itself*: VF04, VF13, VF16, VF18, VF26, VF27, VF28, VF35, VF37 (converged by 2026-11-06),
  VA04; NumPy scalars
  that came back as writeable 0-d arrays (VF01, VF02, VF03: VF03 fixed by the strings rebase, VF01 and VF02 on
  2026-11-11 — a fresh 0-d result and an item are NumSharp's scalar, a read-only 0-d array).
- *Result layout* (C where NumPy keeps the input's K order, or the reverse): VF05–VF11 (VF12 fixed by parity QA-35;
  VF06, VF07, VF09, VF10, VF32, VF34 and VF38 by parity QA-36),
  VF19–VF21, VF31–VF34, VF36 (fixed by parity QA-48),
  VF38, VA02, VS01 (`np.zeros(view.Shape)` keeps the view's F layout).
- *Errors*: `np.reshape(-1)` of a broadcast view throws (VF24); `np.linalg.multi_dot` accepts an out= `np.dot` refuses
  (VO01); `np.stack` of 0-d arrays has an extra axis (VF25).
- *Leaks* (the scope gate replays these tiers too): `ndarray.astype` with an order the input lacks,
  `np.ascontiguousarray` / `np.asfortranarray` with a dtype change, `np.eye(order='F')`, `np.nan_to_num(copy=False)` of a
  non-C input, `np.argpartition` of a non-C input, `np.pad` / `np.roll` of an empty array, and — with the OpenBLAS
  backend — `np.inner` / `ndarray.dot` with an operand BLAS cannot read in place. All fixed (the last on 2026-12-23) and
  gated at zero; the vehicle keys' families are labelled `op:fn`.

`NumSharp.Tests/OpenBugs.ViewFlags.cs` reproduces the value, read-only and order findings through public calls (18
tests, NumPy 2.4.2 literals; 5 of them are untagged regression pins since the strings rebase fixed their gaps).

**Portability.** Every cell must hold on Windows, Linux and macOS. The out= rows of the libm-backed loops take an
all-zero input: on -1..3, win-amd64 NumPy's `arccosh(2)`, `expm1(1)`, `cbrt(2)` and `logaddexp(-1, 0)` are not
correctly rounded and `log2(3)` lies 0.02 ULP from a midpoint, so another libm would round them otherwise (the
-1..3 cells of `exp`, `power` and `arctan2` in the view tier are correctly rounded and at least 0.17, 0.17 and 0.06
ULP from a midpoint). FFT lengths stay in {2, 3, 4, 6}, whose twiddles `fft.jsonl` already proves on every host.

**Not expressible as a case** (API surface, found by the same audit): no `NDArray`-as-shape overloads;
`np.zeros_like` / `ones_like` / `full_like` take no `shape=`; `np.reshape` takes no `order=` / `copy=`; `np.squeeze`
takes no tuple axis; `np.zeros` / `np.empty` take a dtype only beside a `Shape` (`np.ones` beside a `Shape` or an
`int[]`); `np.sum` / `prod` / `mean` / `std` / `var` / `argmax` / `argmin` / `nansum` take no `out=`.

### The relayout tiers (`relayout` / `relayout_host`) — 2026-10-07

`test/oracle/gen_relayout_oracle.py` fills the ndarray-KIND gaps of the whole corpus. A survey classifies every
operand descriptor into one of 19 kinds (C, F, permuted, stepped, each also at an extra offset; reversed;
stepped-and-reversed; broadcast and one-element broadcast, also at an offset; 0-d owner; 0-d view at an offset;
one-element 1-D; empty; empty view inside a real buffer) plus the tags read-only and high-rank, per
(op key, operand position, dtype class: bool / signed / unsigned / float16 / float32-64 / complex). Before the tiers, of
1,775 (op, position) pairs, 42 % had ever seen a C-contiguous view at an offset, 0.1 % a permuted view at an offset, 2 %
a stepped-and-reversed view, 0 % a broadcast at an offset, 0.2 % an empty view.

**How a variant is made.** A source case qualifies only when a plain NumPy call reproduces its recorded result byte
for byte (the generator's self-validating dispatcher: the op key resolves to an np.* / np.linalg.* / np.fft.* /
module-qualified callable or an `ndarray.` method, every param is one of its keywords, and the SPECIAL table adapts
the corpus conventions that are not a plain call). For each operand position whose cell is empty, the operand is
rebuilt in the missing kind with the SAME values (offset, F, permuted, stepped, reversed, read-only) or, for the
elementwise and reduction families only (gen_oracle's own op tables), with derived values (a broadcast of the first row
or element, a one-element 1-D array, a 0-d owner, axis 0 cut to length 0). NumPy computes the new answer (or its exact
error). One variant fills a cell; an emptied operand fills two (one where the others still broadcast with it, one where
NumPy raises "could not be broadcast"). The view buffers hold the sentinel 7 wherever the view does not reach, so a
kernel that reads outside the view sees a value the operand never holds. Variants keep the source's op key, params and
valueclass, so they replay through the same `OpRegistry` entry. Excluded: the random streams, the `index_*` / `ma_*` /
`decimal_*` schemas, the backend-pinned and array-object tiers, the numpy.matrix tiers (`matrix.jsonl`, and the
matrix-operand tiers, which re-emit other tiers' cases with a matrix operand: skipped since 2026-10-24, when a
regeneration after them re-drew thousands of variants from other source cases and gained no cell), np.evaluate and
iterator traces, char / decimal operands, and np.frombuffer (its operand stands for Python `bytes`; the replay passes
NumSharp a `byte[]`).

| File | Cases | Replayed by |
|---|---|---|
| `relayout.jsonl` | 15,137 variants of 297 op keys from 40 portable tiers (15,134 until RL03's 3 returned on 2026-11-08; 15,117 until RL02's 17 returned on 2026-11-06; 14,964 until the 104 RL04-RL06 cases returned on 2026-10-12, 15,068 until RL07's 40 returned on 2026-10-24, 15,123 until the regeneration of 2026-10-27, which dropped the broadcast-mean rule and met the source tiers changed since 2026-10-25: 43 variants added, 49 cells retired because their own tiers cover them now) | `FuzzCorpusTests.Relayout` (the source tiers' rules) |
| `relayout_host.jsonl` | 1,728 variants of the host-libm tiers | `FuzzCorpusTests.RelayoutHost` (`RunHostLibmCorpus`) |
| both | 16,805 compared, 60 skipped, 0 layout-caused on 2026-11-08 (16,785 until RL02's 17 and RL03's 3 returned; 16,632 at delivery) | `FuzzCorpusTests.RelayoutLayoutInvariance` (no excuse table) |
| `gaps/relayout_gaps.jsonl` | empty since RL03 was fixed on 2026-11-08 (3 under 1 id, RL03, until then; 179 under 7 until 2026-10-12, 75 under 4 until 2026-10-24, 35 under 3 until RL01 was fixed on 2026-10-25, 20 under 2 until RL02 converged on 2026-11-06) | `Relayout_KnownGaps` (`[OpenBugs]`) |

**Two validation holes closed.** (1) A variant inherits its source tier's excuses, and an unbounded excuse swallows a
layout misread as readily as the divergence it was written for: the "[known bug]" `repeat` branch excused five 0-d
offset misreads. `RelayoutLayoutInvariance` therefore holds a contract with no registry in between: where NumPy's
outcome does not change once the moved operand is a fresh C-ordered copy (the generator marks the 60 variants where it
does `layout_sensitive`: reductions over F / permuted layouts, a read-only operand an in-place op refuses), NumSharp's
outcome on the variant must equal its own outcome on that copy. The copy comes from `FuzzCorpus.ReconstructCanonical`,
which gathers the values by index arithmetic, so a copy kernel that shared the bug could not hide it. (2) The
registry's two NEP50 0-d branches excused ANY dtype or value difference of a multi-operand case with a 0-d operand
(retired 2026-11-03, parity QA-05: a 0-d array promotes fully now, as NumPy's); they hid `np.logaddexp` returning its
empty int32 operand where NumPy returns float64. The relayout tiers were exempt from them; the generator still drops
every ufunc / np.where variant whose NumPy answer changes when its 0-d operands become Python scalars (the closed
weak-promotion divergence), so those cells can be added by a regeneration. Until 2026-10-27 it also dropped the flat np.mean of a broadcast float operand that
was not order-free (finding 10, owned by the mean_loops tier); that residual is fixed (plan
[np-layer-dtype-logic.md](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/np-layer-dtype-logic.md) P2, D4-e) and the rule left with it.

**Harness change.** An empty operand descriptor that carries a buffer is rebuilt as an empty VIEW over it
(`FuzzCorpus.Reconstruct`; it used to be a fresh empty array whatever the descriptor said). That made 176 existing
empty operands with a buffer (`manip` ix_, `minmax_kwargs`) real views too; they still pass.

**Redrawn 2026-10-12, when branch strings was rebased onto journey4:** strings' fixes made RL04, RL05 and RL06 match
NumPy. Their rules are dropped and their 104 cases moved back into `relayout.jsonl` at the positions the generator gave
them (the id's trailing counter), not regenerated: a regeneration on the merged corpus surveys strings' tiers as sources
too, which is its own step. The comparison operators' empty-left leak below went with RL06.

**Redrawn 2026-10-24:** arctan2 and the float-tier binary ufuncs (logaddexp, logaddexp2, nextafter, copysign, hypot,
heaviside) broadcast an empty operand and allocate the loop dtype (`DefaultEngine.EmptyBinaryResult`), so RL07 matches
NumPy. Its rule is dropped and its 40 cases moved back the same way; a full regeneration on strings' corpus is still
its own step.

**Redrawn 2026-10-25:** np.searchsorted reads its keys and its sorter from a view's offset (the np-layer-dtype-logic
plan's P2), so RL01 matches NumPy, np.digitize's `x` and np.isin's complex / float16 element included (both reach the
kernel through np.searchsorted). Its rule is dropped and its 15 cases moved back the same way (20 carved cells under
RL02 and RL03 left); `OpenBugs.Relayout.cs`'s two RL01 pins are untagged.

**Redrawn 2026-11-06:** parity QA-48's replay found RL02 converged: np.where reads its operands from a view's offset
since parity batch 10 (a KEEPORDER iterator over condition, x and y; the array-object oracle's VA03 converged with it),
and np.nancumsum / np.nancumprod run `_replace_nan`'s statements. Its rule is dropped and its 17 cases moved back the
same way (3 carved cells under RL03 left); `OpenBugs.Relayout.cs`'s two RL02 pins are untagged.

**Redrawn 2026-11-08:** the ufunc result-layout port (branch `qa/ufunc-keeporder`, re-ported onto the 0.80.0 release)
made np.ldexp's operand materialization (`DefaultEngine.MaterializeContiguous`) copy a C-contiguous view at a non-zero
offset instead of passing it through np.ascontiguousarray to a kernel that reads `.Address` without `Shape.offset`, so
RL03 matches NumPy (the array-object oracle's VA05 with it). Its rule is dropped and its 3 cases moved back the same
way; `gaps/relayout_gaps.jsonl` is empty, no relayout gap is open, and `OpenBugs.Relayout.cs`'s RL03 pin is untagged.

**What it found** (7 ids, 179 carved cells, every one confirmed through a public call in
`NumSharp.Tests/OpenBugs.Relayout.cs`, 8 tests with NumPy 2.4.2 literals):
- *Silent wrong values from a C-contiguous view at an offset* (the class behind VA01 / VA03 / VA05 / VF39 / VF40,
  reached through more ops, dtypes and positions): RL01 np.searchsorted (`v`, `sorter`), np.digitize (`x`), np.isin of
  a complex128 / float16 element; RL02 np.where (condition, an `x` / `y` already of the result dtype, its all-0-d
  route), np.nancumsum / np.nancumprod of float16 / complex128; RL03 np.ldexp's mantissa too (fixed 2026-11-08); RL04 np.unique,
  np.unique_values and both operands of the set routines; RL05 ndarray.repeat of a 0-d view at an offset (found only by
  the invariance contract). A cast operand is copied first and read right, which is why the dtype decides. The carve
  rules emulate the misread (`_misread_observable`: NumPy's answer for the window at offset 0), so a misread that cannot
  change the answer is not carved.
- *Empty operands*: RL06 the NDArray comparison operators return `np.empty(lhs.Shape, bool)` for an empty left
  operand (no broadcast error, the left operand's shape, and a leaked wrapper); RL07 np.logaddexp / np.logaddexp2
  return a clone of an empty operand (no broadcast error, no float promotion). Both carved by emulating the early return.
- *Leaks* (the scope sweep replays these tiers): the comparison operators' empty-left early return (1 pooled buffer per
  call, 12 families); with the OpenBLAS backend, np.inner / ndarray.dot with a stepped or reversed operand (the
  backend's copy of it, 16 families). Both fixed and gated at zero.
- *Validated clean*: F, permuted, stepped and broadcast views at an offset, one-element broadcasts at an offset, and
  empty views inside a buffer showed no misread in any op; every misread is the C-contiguous offset fast path.

After: the share of (op, position) pairs that have seen each kind rose to 55 % (C at an offset), 26 % (F at an
offset), 16 % (permuted at an offset), 29 % (stepped at an offset), 25 % (stepped-and-reversed), 8 % (broadcast and
one-element broadcast at an offset), 8 % (empty view), 49 % (read-only). The rest of the pairs belong to tiers with their
own schemas, which no plain call reproduces.

**Redraw the carve after a change** (it must stay exact: every carved case diverges, no kept case does): `python
gen_relayout_oracle.py --uncarved <dir>`, copy the two files over the build output's corpus, run `Relayout` and
`RelayoutLayoutInvariance` with `NUMSHARP_ORACLE_FAILURE_DUMP=<file>`, and compare the dump with `_gap_of`. Then
regenerate the carved files; `Relayout_KnownGaps` must report every carved case still open (no "now match").

### The surface tier (`surface`) — 2026-10-08

`test/oracle/gen_surface_oracle.py` writes contracts for the APIs that the coverage inventory
(`coverage/generate_coverage.py` over `coverage/NumSharp.Tools.ApiInventory`) listed as available but unproven. Before
the tier, 40 headline APIs had no contract. Most of them were "sibling-owned" because the operand corpus had no form
for their inputs. The tier supplies the inputs through params:

- A FUNCTION argument (apply_along_axis, apply_over_axes, frompyfunc) is a name from a fixed menu. Each side maps the
  name to the same computation (`APPLY_FUNCS`, `OVER_FUNCS` and `FROMPY_FUNCS` in the generator, `AlongAxisFunc`,
  `OverAxesFunc` and `FromPyFunc` in `OpRegistry.Surface*.cs`).
- Two VIEWS of one buffer (shares_memory, may_share_memory, ndarray.base) are recipes that each side applies to the
  same owner operand: `["s", "<slice>"]`, `["T"]`, `["r", [dims]]`, `["sw", a, b]` and `["rev"]`.
- A shape list, a dtype string, a format option, an option dict or a Python int is a param.

The op keys are the API names, so the coverage join credits the rows directly. The dotted heads `linalg`, `finfo`,
`iinfo`, `dtype`, `poly1d`, `broadcast`, `flatiter` and `nditer` are prefix rules in `coverage/oracle_map.json`.

| Section | APIs | Kinds and edges |
|---|---|---|
| linalg | np.linalg.cross / diagonal / outer / trace (the Array-API forms: last two axes, 1-D only, 3-vectors) | every dtype, 13 operand kinds, mixed dtypes, dtype=, every refusal |
| histogram | histogram, histogram_bin_edges, histogram2d, histogramdd | 13 dtypes x int / estimator / edge bins, range, density, weights, the degenerate samples, every refusal |
| memory | array_equiv, shares_memory, may_share_memory (10 view pairs x 5 max_work values x 5 dtypes), broadcast_shapes | |
| apply | apply_along_axis, apply_over_axes (13 dtypes x the function menus), bmat (nested lists, strings with ldict / gdict) | operand kinds incl. a stride-0 view at an offset |
| text | array2string (every option), format_float_positional / scientific (3 widths x 12 values x every option, and a rounding grid of carry / round-down / tie values x precision x trim), base_repr, binary_repr, typename, datetime_data | |
| dragon4 | format_float_positional / scientific as NumPy's dragon4.c (2026-10-18, appended after every other section so the earlier ids stay): 250 random bit patterns per width under a random option set each (unique and exact digits, both cutoff modes, min_digits, every trim mode, padding, exp_digits; the option errors in NumPy's order), x as the 0-d ARRAY itself (`as_array`: NumPy's float(a), every dtype as the float64 it converts to, complex a TypeError, 1-D 'only 0-dimensional arrays ...'), x as a Python int (`pyint`: correctly rounded, OverflowError past the float range); then two systematic blocks random bit patterns never reach: exact digits that END inside the precision (`exactend`: 13 values x 6 precisions x 4 trims x both notations — only scientific trim '-' shows a kept zero, '1e+22' against '1.e+22') and powers of two under min_digits (`pow2`: the 8 float64 cases whose last digit the high margin alone decides after a forced continuation, found by simulating NumPy's loop on exact integers (`_d4_min_digits_state`), with their neighbours, and a sample of every width's powers of two) | 3,330 cases |
| ndarray | tolist (Python repr), tofile (raw bytes and text), setfield, base, dtype, shape, device, to_device, data (the memoryview: 12 attributes) | 13 dtypes x 19 kinds incl. a 0-d view at an offset |
| attrs | finfo / iinfo (names and spellings), dtype (21 attributes x 24 specs incl. byte orders and datetimes), ndarray.flags (14 x 6 dtypes x 21 kinds), poly1d (coeffs and aliases, order, deriv, integ, variable, r / roots on the polynomials np.roots solves without a companion matrix — eigvals needs a LAPACK backend) | |
| objects | np.broadcast (index, iters, reset after k steps), flatiter (index, coords after k steps, copy, base), np.nditer (23 members x 9 configs x 14 operand sets, after k steps; members after k next() calls — the iteration protocol; refusals; closed and delayed iterators; close()'s write-backs for updateifcopy / buffered / buffered external-loop / plain readwrite operands, before and after close), set_printoptions / printoptions / get_printoptions, setbufsize / getbufsize, dtype.type, frompyfunc | |
| aliases | numpy.cumulative_sum / cumulative_prod (credited to np.cumsum / np.cumprod by the inventory), numpy.shape | the shared subset and the parameters the alias lacks |

| File | Cases | Replayed by |
|---|---|---|
| `surface.jsonl` | 25,729 cases over 149 op keys (15,482 until 2026-10-12, 15,866 until 2026-10-14, 21,991 until 2026-10-18, 25,717 until 2026-10-31) | `FuzzCorpusTests.Surface` (valueclass `surface`: zero registry excuses) |
| `gaps/surface_gaps.jsonl` | 192 carved under 14 ids (986 under 42 until 2026-10-12, 602 under 28 until 2026-10-14, 600 under 27 until 2026-10-18, 204 under 15 until 2026-10-31) | `Surface_KnownGaps` (`[OpenBugs]`) |

**Redrawn 2026-10-12, when branch strings was rebased onto journey4:** its np.nditer work (NumPy's descriptors,
construction checks and iteration protocol) and its axis normalization made SU1, SU25-SU34, SU40, SU41 and SU42 match
NumPy, and SU4 for the 'auto' / 'fd' estimators (np.percentile refuses complex data with NumPy's text); 384 cases moved
back into the gate, the rules are dropped, the carve is exact again. Their pins in `OpenBugs.Surface.cs` stay as
untagged regression tests, and SU4's open part ('doane', 'scott', 'stone', 'rice', 'sturges', 'sqrt') has a pin of its
own. The np.array_equiv leak below went with the comparison operators' empty-left early return. The list below is the
one found at delivery.

**Redrawn 2026-10-18, by the port of NumPy's dragon4.c** (unit 8 of [numpy-polynomial-remaining-compute.md](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/numpy-polynomial-remaining-compute.md)):
np.format_float_positional / np.format_float_scientific give NumPy's text for every option and argument kind, so SU6-SU9,
SU18 and SU19 match NumPy and their 373 cases are back in the gate (the regeneration moved exactly those, byte for
byte); their model of the old double-only formatter is dropped, and the pins moved to `Casting/Dragon4PortTests.cs`. The
replay of the gap file also reported SU5 matching (np.apply_along_axis over a stride-0 view at an offset: 287c3e2e's
`ClampToBuffer` in `UnmanagedStorage.GetData`), so its rule went too and its pin is an untagged regression test. Section
dragon4 (3,330 cases) holds the port at large (its exact-end and power-of-two blocks were added after a mutation pass:
the two defects that survived it are visible only there); the registry hands x over as the operand's element (the NumPy
scalar of its width), the operand ARRAY itself (`as_array`) or a `BigInteger` (`pyint`): `OpRegistry.Surface.cs`
`FormatFloatArgument`.

**What it found** (42 ids, 41 still open; the library defects reproduced through public calls in
`NumSharp.Tests/OpenBugs.Surface.cs`, 40 tests with NumPy 2.4.2 literals):
- *Silent wrong values*: np.cumsum / np.cumprod with dtype=complex128 over an integer input returned the input's raw
  bytes as complex values (SU38, fixed 2026-10-24 by the scan accumulator cast); np.cumsum(x, dtype=bool) stored counts 2, 3 in a bool result (SU39, fixed by f44c9579);
  np.finfo(float32 / float64).minexp is one too high, float32 resolution is not rounded to float32, and float32 tiny is
  not exactly 2**-126 (SU12-SU14); np.broadcast.iters restart at 0 where NumPy's share the cursor (SU20); np.nditer in K
  order over an F operand and a broadcast operand walks C order (NumSharp sorts axes by the smallest stride; NumPy lets
  the stride-0 operand abstain) (SU25), and remove_multi_index re-sorts the axes (SU31); the float formatters print
  .NET's `Infinity.` / `NaN.` (SU6), keep the zeros a cutoff carries into (SU18), drop the point under trim='-' (SU19)
  and ignore fractional=False (SU9).
- *Crashes*: np.apply_along_axis over a one-element np.split child broadcast to 2-D (every stride 0 at Shape.offset k)
  throws ArgumentOutOfRangeException (SU5); np.nditer.remove_axis under order='F' or over an F operand throws
  IndexOutOfRangeException (SU30).
- *np.nditer's write-backs* (added in the second pass): np.nditer refuses a readwrite `updateifcopy` operand of another
  dtype without buffering ("Casting between different dtypes requires the BUFFERED flag"), where NumPy makes the
  write-back copy close() resolves (SU41); and NumSharp's iteration protocol publishes the current element and THEN
  advances, where NumPy's `__next__` advances on entry: after k next() calls iterindex / value / multi_index are one
  element ahead, and in a buffered readwrite loop (`for x in it: x[...] = ...`) the last element of each buffer — or of
  each external-loop chunk — is flushed before the loop body writes it, so that write never reaches the operand (SU42).
- *Found by the harness, outside NumPy's contract*: `NDArray.SetAtIndex<T>(T, long)` checks T against the dtype only
  with a `Debug.Assert`, so in Release `a.SetAtIndex(7.5, 1)` on a float32 array writes the double's 8 bytes at byte
  offset 8 (elements 2 and 3), and past the buffer's end for the last element. `OpenBugs.Surface.cs` pins it; the
  write-back adapter writes each element with its own type (`SetElement`).
- *Refusals and texts*: NumPy refuses and NumSharp computed for histogram of complex with an estimator (SU4, fixed by 98ea7bcf), negative
  formatter precision (SU8), an out-of-range Python int in ndarray.setfield (SU10), iinfo(bool) (SU15), np.nditer reads
  past the end (SU28), a delayed buffer read before reset (SU32), remove_axis without multi_index (SU33),
  enable_external_loop with a multi-index (SU34); NumSharp refuses where NumPy computes for set_printoptions(precision=-1)
  over integers (SU22) and the dtype name 'cdouble' (SU35, fixed 2026-10-31); error texts differed for linalg.cross (SU1, SU2; fixed 2026-10-12 and 2026-10-26) and differ for finfo /
  iinfo (SU11, SU16), the closed np.nditer (SU29) and np.cumprod's axis (SU40).
- *Reporting*: complex histogram edges (SU3, fixed by 98ea7bcf), dtype.newbyteorder's repr (SU17, fixed 2026-10-14), get_printoptions' missing formatter /
  override_repr keys (SU21), edgeitems=0 summarization (SU23), the datetime dtype.type (SU24), np.nditer.shape's axis
  order (SU26), and c_index / f_index blocking coalescing (SU27).
- *API shape*: the float formatters take only a double, so float16 / float32 values print with float64 digits (SU7,
  fixed 2026-10-18);
  numpy.cumulative_sum / cumulative_prod do not exist and np.cumsum / np.cumprod lack include_initial and flatten N-D
  input without axis (SU36, SU37; `coverage/overrides.json` now marks both rows partial).
- *Leaks* (the scope sweep replays the tier): np.MemoryView.tobytes / hex of a non-contiguous array never dispose their
  copy (1 pooled buffer per call, every dtype); np.array_equiv with an empty operand reaches the comparison operators'
  empty-left leak. Both fixed and gated at zero. The harness's own view recipes are disposed (an empty slice owns a
  buffer).
- *Validated clean*: tolist (incl. 0-d views at an offset), tofile, shares_memory / may_share_memory, broadcast_shapes,
  bmat, array2string, base_repr, binary_repr, typename, datetime_data, the ndarray.flags attributes, poly1d, np.linalg
  diagonal / outer / trace, histogram2d / histogramdd, frompyfunc and getbufsize / setbufsize match NumPy on every case.

**Platform pins avoided**: memoryview.format and dtype.char / dtype.num of int32 / uint32 / int64 / uint64 (their codes
and type numbers follow the C long: int32 is 'l' / 7 on win-amd64 and 'i' / 5 on LP64, on NumPy's side and NumSharp's
alike), the C-long dtype spellings ('l', 'L', 'long', 'ulong') and 'longdouble' are left out, so the tier is portable
(replayed on Linux x64 through WSL).

**Redraw the carve after a change** (it must stay exact): `python gen_surface_oracle.py --uncarved <dir>`, copy the
file over the build output's corpus, run `Surface` with `NUMSHARP_ORACLE_FAILURE_DUMP=<file>`, compare the dump with
`_gap_of`, then regenerate; `Surface_KnownGaps` must report every carved case still open. The relayout generator skips
this tier (its vehicle params are no plain NumPy call).

### The numpy.ma surface tier (`ma_surface`) — 2026-10-08

`test/oracle/gen_ma_surface_oracle.py` writes contracts for the 51 numpy.ma functions the coverage inventory still
listed as available but unproven after the surface tier. Seven of them (diagflat, dstack, column_stack, resize, getmask,
putmask, hsplit) were registered in `OpRegistry.Ma.cs` but had never produced a case: the ma generator's putmask block
built a values operand that was not a view of its base (so `describe` raised and every case was skipped), and every
catalog 2-D layout has an odd last axis (so the hsplit block never ran). The tier replaces both blocks' intent.

The cases ride the ma harness (`FuzzCorpusTests.Ma`): every operand is a DATA view in one of the relayout tier's kinds
(C, F, permuted, stepped and C views at an offset, reversed, stepped-and-reversed, read-only, broadcast, one-element
1-D, 0-d, empty, an empty view inside a buffer) plus a C-contiguous mask in one of eight patterns (nomask, an explicit
all-False mask, a mixed pattern, all masked, the first / last element, alternating, runs). NumPy computes each record on
masked arrays rebuilt from the descriptors NumSharp reconstructs. Inputs with no operand form are params: a function
argument is a name from a fixed menu (`ALONG_FUNCS`, `OVER_FUNCS`, `FROMFUNCTION_FUNCS` / `AlongAxisMaFunc`,
`OverAxesMaFunc`, `FromFunctionFunc`); a Python scalar is a JSON value typed as the C# literal it stands for
(`MaPyValue`); an object's state is steps applied before the call (set a fill value, harden the mask, assign through
the indexer).

The ma harness gained two result kinds for the tier, both also used by its error cases (an error case keeps its kind,
so it is dispatched like its success case): `tuple` (a tuple of plain arrays: ma.nonzero) and `text` (a Python object
as its normalized repr: a fill value, a list of slices, an edge tuple, a shape tuple, None). The normalization
(`pyrepr` / `MaRepr`) writes a NumPy scalar or 0-d array as its `.item()` (C# has one boxed double for a Python float
and np.float64) and a slice's None step as 1 (C#'s Slice has no None step). A masked result records the FORM (the
masked singleton, a scalar, nomask, a mask array) and, where NumPy defines the masked slots' data (copies, joins,
putmask writes, products, the hard-mask assignment), the RAW data at every slot.

| Section | Functions | Variations |
|---|---|---|
| create | arange (every overload, dtype=), zeros / ones / empty (7 shapes x 14 dtypes, order=), zeros_like / ones_like / empty_like (13 dtypes x shapes x data kinds x mask patterns, dtype=), identity, indices (sparse=), frombuffer (13 dtypes x count / offset in and out of range), fromfunction (7 menu functions x shapes x dtypes) | empty / empty_like compare a `nodata` facet (data zeroed, dtype / shape / mask / form kept) |
| join | column_stack, dstack (8 shape pairs x 6 dtype pairs x mask pairs, three operands), hsplit (sections and index lists), diagflat (k), resize (8 shapes incl. () and a negative dimension) | data kinds of the first operand |
| fill | default_fill_value (dtype specs, array and scalar arguments), minimum_fill_value / maximum_fill_value (13 dtypes, scalars, dtypes), set_fill_value (13 dtypes x 19 values incl. out-of-range ints, nan, inf, bool, complex, None, str), common_fill_value (8 dtype pairs x 9 fill-value pairs) | text results |
| query | getmask, nonzero, ndim, shape, size (axis=), is_mask / isarray / isMA / isMaskedArray (8 argument forms each), ids (the byte delta between a view and its array: 9 view recipes x 5 data kinds x 3 mask forms), harden_mask / soften_mask (returns self, the hardmask flag, five assignments under a hard and a re-softened mask), masked_object (a present value, an absent one, nan; the fill_value facet; shrink=) | 13 dtypes, every data kind, every mask pattern |
| putmask | putmask (a Python int / float / bool / complex, a full array, a masked one, a broadcast row, a short array, another dtype, the masked singleton) x soft / hard target | read-only targets raise |
| products | convolve / correlate (9 dtypes x 4 length pairs x 7 mask pairs; every mode / propagate_mask pair for four dtypes and four pairs for the rest; default arguments; empty and 2-D refusals), cov / corrcoef (6 shapes x 4 dtypes x 5 mask patterns x rowvar x bias / ddof / allow_masked, a y operand) | values chosen so every product and sum is exact (`_exact_cov_values`: each variable's unmasked mean is exact), so any summation order gives NumPy's bits |
| edges | clump_masked / clump_unmasked, flatnotmasked_contiguous / flatnotmasked_edges, notmasked_contiguous / notmasked_edges (axis None / 0 / 1 / -1 / out of range), compress_nd (axis incl. a tuple) / compress_rowcols, ndenumerate (compressed=False) | every mask pattern x 8 shapes incl. 0-d and empty |
| apply | apply_along_axis (8 menu functions x every axis incl. out of range), apply_over_axes (5 menu functions x int and list axes) | 7 dtypes x 4 shapes x 5 mask patterns, every data kind |

| File | Cases | Replayed by |
|---|---|---|
| `ma_surface.jsonl` | 27,240 cases over 50 op keys (24,021 until 2026-10-12, 27,180 until 2026-10-31, 27,184 until 2026-11-05) | `FuzzCorpusTests.MaSurface` (valueclass `masurface`: zero excuses — MisalignedRegistry returns null and the ma harness's own excuses skip it) |
| `gaps/ma_surface_gaps.jsonl` | 6,904 carved under 19 ids (10,123 under 37 until 2026-10-12, 6,960 under 20 until 2026-11-05) | `MaSurface_KnownGaps` (`[OpenBugs]`) |

**Redrawn 2026-10-12, when branch strings was rebased onto journey4:** strings' numpy.ma work (the fill value stored as
NumPy stores it, masked_object's statements and `shrink=`, `default_fill_value` of any argument, putmask's same_kind
cast, the edge finders of an empty array, compress_nd's axis check, the products' 0-d / 2-D handling) made MS3, MS6-MS14,
MS16, MS25, MS28 and MS35 match NumPy, and MS2 for column_stack / dstack / diagflat; 3,136 cases moved back into the
gate and the rules are dropped. Two of them needed the registry to call the API strings added (`OpRegistry.MaSurface.cs`:
`masked_object(..., shrink:)`, `default_fill_value(object)` of an array or a Python scalar) instead of refusing the
case. MS35's 32 remaining 0-d convolve cases are MS1's class and carry that id now. The pins of the fixed gaps in
`OpenBugs.MaSurface.cs` stay as untagged regression tests (MS11's asserts np.copyto's house `InvalidCastException`), and
MS2's open part (hsplit) has a pin of its own. The ma.fromfunction leak below went with the comparison operators'
empty-left early return. The list below is the one found at delivery.

**Redrawn 2026-11-05** (19 ids and 6,904 carved cells since): np.nonzero of a 0-d array raises NumPy 2.x's ValueError
(parity QA-02, `2840e5a5`), and a bool operand gets NumPy's longer text (the `arr[nonzero(cond)]` hint, fixed with
parity batch 8's follow-up), so MS23 (ma.nonzero of a 0-d array) matches NumPy: `MaSurface_KnownGaps` first reported
52 of its 56 cases matching, the 4 bool ones differing only by that text. Its rule is dropped and its 56 cases moved back
into the tier at the positions the generator gave them (ordered by the id's trailing counter, the carve's `gap` key
removed, every other byte as generated; no regeneration): 27,184 -> 27,240 gate cases. `OpenBugs.MaSurface.cs`'s
ma.nonzero pin is untagged.

**What it found** (37 ids; the library defects reproduced through public calls in
`NumSharp.Tests/OpenBugs.MaSurface.cs`, 30 tests with NumPy 2.4.2 literals):
- *Silent wrong values*: ma.putmask and a hard-masked setitem cast unsafely where NumPy's np.copyto casts same_kind
  and raises TypeError (MS11, MS31); ma.set_fill_value stores the raw value (1.5 stays 1.5 on an int array, 7 stays 7
  on a bool array) and never raises, and common_fill_value compares raw values (3 != 3.0) (MS12, MS13); ma.masked_object
  never sets fill_value=value (MS7); zeros_like / ones_like / empty_like drop the prototype's mask (MS3); ma.resize to
  0-d keeps the mask NumPy drops (MS4); ma.cov / ma.corrcoef with a 1-D x and y under rowvar=False decide rowvar after
  concatenating y (one variable of 2N observations instead of two) (MS37); ma.corrcoef's masked slots hold +0.0 where
  NumPy keeps cov's -0.0 (MS34); ma.ids reports the buffer start for a strided or reversed view (MS36); ma.is_mask of a
  masked bool array is False (MS17); the bool extremum fills are True / False instead of the ints 1 / 0 (MS14).
- *Crashes and refusals where NumPy computes*: ma.corrcoef of one variable throws (NumPy: the masked singleton) (MS33);
  ma.convolve of a 0-d operand throws (MS35); ma.frombuffer rejects a buffer whose whole length is not a multiple of
  the item size before count / offset select a range (MS22, fixed by 32bfa4a7); notmasked_edges of a 0-d array with an axis (MS26);
  minimum_fill_value / maximum_fill_value of a dtype (MS15).
- *NumPy's refusals and texts*: NumPy raises and NumSharp computes for apply_along_axis over a narrow-int result
  (NumPy's default fill 999999 does not fit: MS6), masked_object with a value that does not fit (MS8), nonzero of a 0-d
  array (MS23), clump_* of a 0-d or empty array with a mask (MS24), compress_nd / compress_rowcols with an
  out-of-range axis (MS28), hsplit into unequal parts (NumPy's _fromnxfunction_single wraps the parts in one masked
  array: MS30); error types / texts differ for arange's zero step (MS21), notmasked_contiguous's out-of-range axis
  (MS27) and the setitem broadcast errors (MS32).
- *Reporting*: NumSharp drops an all-False result mask to nomask where NumPy keeps the array (convolve, correlate, cov,
  apply_along_axis: MS1; the _fromnxfunction wrappers over nomask operands: MS2) and keeps one where NumPy shrinks
  (masked_object: MS9); apply_over_axes returns a masked array where NumPy returns a plain ndarray (MS5);
  flatnotmasked_edges / notmasked_edges of an empty array return None (NumPy: `array([0, -1])`) (MS25).
- *API shape*: masked_object has no shrink= (MS10), default_fill_value takes a DType only (MS16), ma.size has no axis=
  (MS18), ma.ndenumerate has no compressed= (MS19), ma.arange has no dtype= and no lone float stop, the creation
  wrappers no order=, ma.indices no sparse= (MS20), compress_nd takes an int axis only (MS29).
- *Leaks*: the scope sweep replays the tier; the adapters dispose every array they build. One known escape remains:
  np.ma.fromfunction's gt2 menu callback over an empty grid reaches the comparison operators' empty-left leak
  (relayout RL06), pinned in `KnownEscapes` until the strings rebase of 2026-10-12 removed it.
- *Validated clean*: flatnotmasked_contiguous, fromfunction, getmask, identity, isMA / isarray / isMaskedArray, ndim,
  shape match NumPy on every case; the other functions match outside their carved cells.

**Hidden divergences checked**: a carve on the result form could hide a value or mask divergence behind it (the form is
compared first). `NUMSHARP_MA_SKIP_FORM=1` (a diagnostic knob of `CompareMasked`, never set in CI) skips the form
comparison; replayed with it, the form-carved cases (MS1-MS5, MS9) show only the mask divergences their own ids
describe.

**Redraw the carve after a change** (it must stay exact): `python gen_ma_surface_oracle.py --uncarved <dir>`, copy the
file over the build output's corpus, run `MaSurface` with `NUMSHARP_ORACLE_FAILURE_DUMP=<file>` (`RunMaCorpus` dumps
every failure line), compare the dump with `_gap_of`, then regenerate; `MaSurface_KnownGaps` must report every carved
case still open.

### The matrix tier (`matrix`) — 2026-10-09

`test/oracle/gen_matrix_oracle.py` writes the pinned NumPy's answers for `numpy.matrix`, which NumSharp implements as
`NDMatrix` (`src/NumSharp.Core/Matrixlib/`). The cases ride the ordinary harness (`FuzzCorpusTests.Matrix`,
`OpRegistry.Matrix.cs`), with three additions:

- **Matrix operands.** An operand descriptor with `"matrix": true` rebuilds as an `NDMatrix` over the same storage
  (`FuzzCorpus.ApplyWriteable`). The 14 source layouts are C, F, transposed, stepped, reversed, a C view at an offset,
  read-only, broadcast, a row, a column, 1 x 1, two empty shapes and a square. An EMPTY source is an owning matrix:
  a view of no element has no buffer the corpus could record.
- **Explicit 0-d arrays.** A 0-d operand stands for a NumPy scalar (`m * np.int8(2)` scales). `params.array0d` lists
  the operand positions that NumPy received as 0-d ARRAYS (`m * np.array(2)`: the product with a 1 x 1 matrix, which
  raises unless the matrix has one column; `np.array(2) * m`: `np.dot`'s scalar route). The replay marks those
  operands as `np.array` / `np.asarray` would (`NDArray.IsExplicitZeroDimArray`); 735 cases.
- **The result class.** `expected.cls` is `matrix`, `ndarray` or `scalar`, and `CompareArray` holds NumSharp to it
  (`m.round(1)` of a float matrix is a plain array in NumPy, `m.round()` a matrix).
- **The memory facet.** Every array result records the five flags, the byte strides and its relation to each
  operand (shares memory, is the same object), as in the array-object oracle. So a matrix that owns where NumPy's
  is a view of the hidden ufunc result fails the gate.

Op keys are `matrix` (the constructor), `asmatrix` and `matrix.<member>`; Python's dunder names key the operators
(`matrix.__mul__`, `matrix.__rmul__`, `matrix.__getitem__`), and `params.sym` / `params.via` say which C# form the
replay calls (operator, `__mul__` method, the `object` overload). Sections: construction (arrays of every rank,
matrices, 62 literals, nested sequences, dtype conversions and their errors), properties (T / H / A / A1 / I), getitem
and setitem (integers, slices, new axes, ellipses, index arrays, masks, 0-d arrays; values of every shape), `*` (matrix
/ array / sequence / Python scalar / NumPy scalar on either side), the elementwise operators, `**`, the reductions
(axis, dtype=, out= of seven dtypes, ddof, error forms), the methods ndarray hands down, text and iteration.

26,869 gate cases over 87 op keys (26,761 at delivery; fixes returned MX06 / MX11's 28 cases on 2026-10-12, MX03 /
MX08's 30 by 2026-10-24, MX10's 3 on 2026-10-26, MX09's 4 on 2026-11-05 and MX02 / MX04 / MX05's 43 the same day, see
below), valueclass
`matrix`, **zero excuses** (`MisalignedRegistry` returns null).

**Three replays, one per float scaling route.** `NDMatrix.Scale` (`m * 2.0`) has three routes that must give the
same bytes, and the corpus's small matrices reach only two of them in production:

| Test | Hooks | What it holds to NumPy |
|---|---|---|
| `Matrix` | none | the production routes: the direct pass over a C-contiguous float operand (the test asserts `NDMatrix.DirectScaleRuns` moved), the two ufunc passes for the rest |
| `Matrix_FusedScaling` | `DisableDirectScale`, `FusedScaleMinElementsTestOverride = 2` | the fused `np.evaluate` pass for every float and complex operand of two or more elements (in production: float views from 4,096 elements, complex matrices from 512) |
| `Matrix_TwoPassScaling` | `DisableDirectScale`, `FusedScaleMinElementsTestOverride = long.MaxValue` | the multiply ufunc plus the in-place addition of zero, for the operands the single-pass routes normally take |

The sizes past the thresholds are held by `NDMatrixTests.Scaling_EveryRoute_GivesTheUfuncBits` (70 × 70, the three
routes against `np.add(np.multiply(x, s, dtype: loop), 0)`, bit for bit).

**The gaps are below the class.** The first replay had 2,441 divergences. Fixes in `NDMatrix` and in the array library
closed 2,269 of them (the library fixes: NumPy's value rule for index-array assignment, the boolean-mask assignment
rules, owning results of `np.dot` / `np.matmul` with a 1-D operand, `np.dot`'s alignment text, a leak in
`NDArray.Equals`). The 172 that remain are carved into `gaps/matrix_gaps.jsonl` under 11 ids, and each is an `NDArray`
member or an `np.*` function that `NDMatrix` delegates to:

| Gap | Cells | What differs |
|---|---|---|
| MX01 | 56 | `a[:, index_array]`: NumPy returns its transposed MapIter view (F-contiguous); NumSharp a C-ordered array |
| MX02 | 36 | `np.cumsum` / `np.cumprod` result layout for an F, transposed or broadcast-bool operand; fixed by parity QA-36 (2026-11-05) |
| MX03 | 15 | `ndarray.imag` of a real F-contiguous array is C-ordered (NumPy: Fortran order); fixed by `012ac869` |
| MX04 | 5 | `ndarray.round` of a broadcast operand: result layout; fixed by parity QA-36 (2026-11-05) |
| MX05 | 2 | `np.conjugate` of a transposed strided / reversed complex128 view writes C order (reached through `m.H`); fixed by parity QA-36 (2026-11-05) |
| MX06 | 16 | `reshape` with -1 on a broadcast view throws NotSupportedException |
| MX07 | 8 | a two-entry fancy assignment into a C-contiguous view at an offset throws IndexOutOfRangeException |
| MX08 | 15 | `np.prod` in a cast loop: flat `dtype=bool` throws, flat complex128 / float16 loops return NaN or garbage; fixed by `d84021b8` |
| MX09 | 4 | complex128 `np.prod` over a reversed view: the sign of a zero part; fixed by parity QA-10 (`5622c4d1`) |
| MX10 | 3 | `np.dot` of an N-D operand with an M-D one computes in float64: complex128 loses its imaginary parts; fixed by np-layer-dtype-logic P2 (2026-10-26) |
| MX11 | 12 | `np.repeat` of a C-contiguous view at an offset reads from the parent's start |

Seven of them had repros through public calls in `NumSharp.Tests/OpenBugs.Matrix.cs` (one open since MX02, MX03, MX04,
MX05, MX08 and MX10 were fixed: MX07); MX01, MX06, MX09 and MX11 are pinned by older files (`OpenBugs.FancyIndex.cs`, `OpenBugs.ViewFlags.cs` VF24 / VF39, `OpenBugs.Reductions.cs`).

**Redrawn 2026-10-12, when branch strings was rebased onto journey4:** MX06 and MX11 match NumPy (strings fixed the
reshape of a broadcast view and np.repeat of an offset view, VF24 / VF39 with them); their rules are dropped and their 28
cases returned to the gate (26,789 gate cases, 144 carved under 9 ids since).

**Redrawn again by 2026-10-24:** MX03 matches NumPy since `012ac869` (numpy.char phase 2: an F-ordered `np.imag`) and
MX08 since `d84021b8` (np-layer-dtype-logic P1d: `np.prod` in a cast loop casts the input first); their rules are
dropped and their 30 cases are in the gate (26,819 gate cases, 114 carved under 7 ids: MX01, MX02, MX04, MX05, MX07,
MX09, MX10).

**Redrawn 2026-10-26:** MX10 matches NumPy since np-layer-dtype-logic P2 (`np.dot`'s N-D route converts both operands to
the result dtype and calls that dtype's dot function once per output element, as `PyArray_MatrixProduct2` does); its
rule is dropped and its 3 cases are in the gate (26,822 gate cases, 111 carved under 6 ids: MX01, MX02, MX04, MX05,
MX07, MX09). Its pin moved from `OpenBugs.Matrix.cs` to `LinearAlgebra/np.dot.Test.cs`.

**Redrawn 2026-11-05:** MX09 matches NumPy since parity QA-10 (`5622c4d1`, 2026-11-04: a complex128 `np.prod` runs
NumPy's reduction iterator, which visits a reversed view in NumPy's order, so `npy_cmul` meets the zero parts in the same
order); `Matrix_KnownGaps` reported its 4 cases matching. Its rule is dropped and its 4 cases are in the gate (26,826
gate cases, 107 carved under 5 ids: MX01, MX02, MX04, MX05, MX07).

**Redrawn 2026-11-05, again:** MX02, MX04 and MX05 match NumPy since parity QA-36: a fresh ufunc or accumulate result
takes NpyIter's K layout of its operands (np.conjugate of a transposed stepped view stays F; np.cumsum / np.cumprod
allocate in the operand's order, and the bool → int64 cast a scan does up front is laid out as the ufunc would lay out
the bool operand, so a broadcast bool operand still accumulates into C), and `PyArray_Round`'s complex branch is a
`NewCopy(KEEPORDER)` whatever the decimals, its real branch `PyArray_Empty(ISFORTRAN)`. `Matrix_KnownGaps` reported
their 36 + 5 + 2 cases matching; their rules are dropped and the 43 cases are in the gate (26,869 gate cases, 64 carved
under 2 ids: MX01, MX07). The three pins in `OpenBugs.Matrix.cs` are untagged regression tests.

**Generator rules worth keeping**: `argsort` is called with `kind="stable"` (NumPy's default sort orders equal elements
by its SIMD kernel, NumSharp's argsort is always stable); the exact-inverse cases (`I`, negative powers) use diagonal
and permutation matrices and no complex128 (the managed LU and LAPACK differ in the sign of a zero imaginary part);
literal tokens hold no NAME (a name's error text carries a CPython object address, and the emitter skips any case whose
error text does).

**Redraw the carve after a change** (it must stay exact): `python gen_matrix_oracle.py --uncarved <dir>`, copy the
file over the build output's corpus, run `Matrix` with `NUMSHARP_ORACLE_FAILURE_DUMP=<file>`, and compare the dump with
`_gap_of` in BOTH directions (failing but not carved, carved but passing): a rule read off a failure summary carves
error cases too, where NumSharp raises NumPy's text before it reaches the bug. Then regenerate; `Matrix_KnownGaps` must
report every carved case still open.

### The matrix-operand tier (`matrix_operand` / `matrix_operand_host`) — 2026-10-10

`test/oracle/gen_matrix_operand_oracle.py` writes what the pinned NumPy returns when a public `np.*` function receives a
`numpy.matrix` OPERAND. The matrix tier above holds the matrix CLASS (its members and operators); this tier holds
the functions, which NumSharp answers at run time through the mechanism declared on each function's computation and
woven into the function by NumSharp.Build (`src/NumSharp.Core/Backends/Subclass/`): the object's class decides, and
the result is an `NDMatrix` typed `NDArray`.

**How the cases are made.** Run the generator AFTER every other one: its sources are their files. A source case
qualifies when a plain NumPy call reproduces its recorded answer byte for byte. Each two-dimensional operand
position then gives a variant: that operand is marked `"matrix": true` (layout `matrix@<position>`), NumPy is called
again, and the answer is recorded: class (`expected.cls`), dtype, shape and values, or the error type and text. The
budget is 2 cases per (op, position, dtype class, param keys, axis / keepdims values) and 8 per (op, position,
axis / keepdims values), which gives 4,645 answers over 260 functions, 680 of them errors.

| File | Cases | Replay |
|---|---|---|
| `matrix_operand.jsonl` | 3,885 | `FuzzCorpusTests.MatrixOperand` |
| `matrix_operand_host.jsonl` | 420 | `MatrixOperandHost` (`RunHostLibmCorpus`: strict on win-amd64) |
| `gaps/matrix_operand_gaps.jsonl` | 330 | `MatrixOperand_KnownGaps` (`[OpenBugs]`) |
| `gaps/matrix_operand_host_gaps.jsonl` | 10 | `MatrixOperandHost_KnownGaps` (`[OpenBugs]`) |

**What is compared.** The class has no registry call: a matrix where NumPy returns a plain array, or the reverse,
always fails. `MisalignedRegistry.Classify` returns null for a shape, threw, error-text or expected-error divergence
of a case whose layout starts with `matrix@`, and the two NEP50 0-d blankets skip the tier. A VALUE excuse of the
source tier still applies (the variant keeps its source's op key, params and valueclass). Ownership is not compared:
a woven result is always a matrix view of the plain result.

**The rules NumPy applies** (one per function, each read from the truth table):

- a ufunc, and every function that ends in one or allocates through the operand's class, returns a matrix; a 1-d
  result becomes a 1 x N row, and a result with more than two long axes raises `shape too large to be a matrix.`
  (`np.stack`, `np.dstack`);
- a `fromnumeric` wrapper calls the operand's own method: `np.sum(m, 0)` is a 1 x N matrix, `np.sum(m, 1)` an N x 1
  matrix, `np.sum(m)` a scalar, and `keepdims=True` raises `TypeError: matrix.sum() got an unexpected keyword
  argument 'keepdims'`;
- a function that converts with `asarray` returns a plain array (`np.ravel`, `np.diagonal`, `np.where`,
  `np.expand_dims`, `np.cross`, `np.tensordot`, the whole `np.fft`).

**The carved gaps** (340 cells; exact: every carved case diverges and no kept case does):

| Gap | Cells | Divergence |
|---|---|---|
| MO01 | 24 | `np.isclose` returns `NDArray<bool>`, a type that cannot be a matrix object; NumPy returns a matrix |
| MO02 | 32 | `np.count_nonzero` with an axis: NumPy hands `keepdims` to `matrix.sum` and raises; NumSharp counts |
| MO03 | 211 | the median / percentile / quantile family: NumPy's `keepdims` and `ravel` paths meet matrix methods (errors, rows where a column is expected, float16 / float32 dtypes of the matrix product) |
| MO04 | 46 | `np.roll`, `np.ediff1d`, `np.vdot`, `np.union1d`, a refused `np.append`: `ravel()` of a matrix stays 1 x N inside NumPy |
| MO05 | 27 | `np.polyval`, `np.i0`, narrow-float `np.sinc`, `np.trapezoid` with a matrix x: `*` is the matrix product inside NumPy |

MO02 to MO05 are NumPy ARTIFACTS: matrix semantics leak into NumPy's own Python code. NumSharp returns the plain
result shaped by the function's declared mechanism. Two former gaps were not tier cases, because their results are
structs of arrays: MO06 (`np.gradient`) and MO07 (`np.meshgrid`) returned plain arrays where NumPy returns matrices. Both
are closed (2026-11-07): np.gradient's components are created as the operand's class, and np.meshgrid's grids keep each
input's class under the matrix finalize rule at NumPy's reshape steps; their regression pins are
`NumSharp.Tests/Matrixlib/NDMatrixOperand.Tests.cs` (`Gradient_OfAMatrix_ReturnsMatrices`,
`Meshgrid_OfMatrixRows_ReturnsMatricesUnderTheFinalizeRule`, `Meshgrid_MatrixBesideHigherRankInputs_RaisesNumPysBroadcastError`).

**The caller audit** (`MatrixOperand_LibraryNeverReachesAMatrixRule`). The woven functions rest on one contract: no
method of the library hands a matrix OBJECT to a public function (library code is written for plain results; a
1 x N row where it expects N elements would break it, and the subclass path costs a scope and a second call). The
test turns the contract into a measurement. It replays every corpus case that has a two-dimensional operand, with
those operands typed as matrices, while `NDSubclass.AuditInternalCallers` is on (it records the library caller of
every subclass path that runs): 311,725 cases from the ordinary tiers (`ReplayOne`), the numpy.ma tiers
(`ReplayMaOne`, masked operands built from matrix data) and the index tiers (a matrix base, matrix index arrays, a
matrix value). Outcomes are not compared; the set of library callers the audit records must be empty. A finding is
closed by a plain view where the operand is passed on (`NDSubclass.PlainView` / `LeasePlainView`, `NDMatrix.A`), by
calling the computation behind the facade, or by a `[PlainReceiver]` declaration for an `NDArray` member; an object
that keeps the array stores its plain view.

**Outside the truth table.** A function the generator cannot derive (tuple results, nested operands, non-deterministic
arrangements, LAPACK) took its rule from NumPy's source and two direct probes of NumPy 2.4.2. Those rules are pinned
by unit tests with the probed class and shape: `NumSharp.Tests/Matrixlib/NDMatrixOperand.Tests.cs` (24) and
`NumSharp.Tests.Interop/MatrixOperandLapackTests.cs` (5: `np.linalg.qr`, `eig`, `eigh`, `svd`, `lstsq`, `pinv`,
`cholesky`).

**Generator rules worth keeping**:

- NumPy's (2.4.2 and 2.5.4) `np.stack` / `np.dstack` with a matrix operand raise `shape too large to be a matrix.` and CORRUPT
  NumPy's heap. Every matrix call runs in a worker process, which is retired after such an error.
- A `keepdims=False` of the source case is not passed to NumPy (C# cannot tell an explicit `false` from the
  default, and NumPy's matrix methods refuse the keyword whatever its value).
- A source case with a 0-d operand is skipped (the NEP50 0-d divergence would decide the answer).

**Harness facts**:

- `CheckError` reports "NumPy raises but NumSharp produced a result" as a VALUE divergence, so a value excuse of the
  source tier hid error-parity gaps. Expected-error cases are strict for this tier (`c.Expects_Throw`).
- Operator keys (`add`, `multiply`, the comparisons) replay through the FUNCTION form for a matrix operand
  (`OpRegistry.MatrixOperand.cs`): the operators of an `NDArray` reference keep the plain meaning by design.

**Redraw the carve after a change** (it must stay exact): `python gen_matrix_operand_oracle.py --uncarved <dir>`,
copy both files over the build output's corpus, run `MatrixOperand` and `MatrixOperandHost` with
`NUMSHARP_ORACLE_FAILURE_DUMP=<file>`, and compare the dump with `_gap_of` in BOTH directions. Then copy the CARVED
files back: the uncarved copies in `bin/.../Fuzz/corpus` are newer than the repository's, so a build does not
replace them and the gate would replay the uncarved table.

### float16 selections (`half_minmax` tier + the selection contract) — 2026-10-03

`half_minmax.jsonl` (5,900 cases, 1,180 per op, `gen_oracle.py half_minmax`) runs `max` / `min` / `nanmax` / `nanmin`
/ `ptp` over float16 operands REFILLED with distinct NaNs (both signs, quiet and signalling, random payloads), dense-NaN and all-NaN
slices, and ±0 ties, over every catalog layout plus larger layouts the catalog lacks: runs of 70–300 (forward,
reversed, stepped — the SIMD cores and their reversed rescans), rows of 3 (the branch-free fold), 3×4100 slabs (the
4096-lane block seam, contiguous and reversed), a stepped slab inner run (the gather), broadcast and offset views —
flat and every axis, keepdims both ways (one fill mode and no keepdims for the three >1000-element layouts, which
store their whole base per case).

NumPy's HALF_maximum / HALF_minimum / HALF_fmax / HALF_fmin are sequential SELECTIONS: the result is an input element
copied verbatim, decided only by the reduction's visiting order (each axis in increasing logical index, a flat
reduction in K order). No libm, compiler or CPU is in that path, so `CompareArray` holds these four ops on a float16
operand to RAW BYTES in every tier (`HalfSelectionContractOps` — this tier and the float16 cells of reduce, nanreduce,
specials and instance), and ANY difference is a hard failure that never reaches `MisalignedRegistry` (a selection
has no rounding to excuse; the generic ULP branches would read NaN-vs-NaN as 0 ULP). Portable: gated on every OS.

`ptp` is NumPy's `subtract(maximum.reduce(a), minimum.reduce(a))`: the same first NaN from both walks, then one
HALF_subtract (float32 arithmetic, one narrowing) that quiets a signalling NaN. Its bits are a contract too, with one
hardware step: `inf - inf` makes the CPU's default NaN, negative on x86 (the recorded 0xfe00) and positive on arm64.
So `IsHalfPtpContractCase` compares float16 `ptp` by raw bytes, hard failures included, on x86 hosts only (this tier
and the float16 `ptp` cells of reduce, stat and specials); elsewhere its NaN stays tokenized.

Found by it (all fixed 2026-10-03; the ordinary pools hold ONE NaN, so tokenized tiers could not see any of them):
the axis kernel let a LATER NaN replace an earlier one; the flat non-contiguous path returned .NET's canonical
`Half.NaN` (0xfe00) for any NaN; the flat walk visited reversed / permuted views in another order (a different ±0);
np.evaluate's flat `Max` / `Min` over a float16 child folded last-NaN-wins too; and `ptp` inherited all of it.
Teeth: on the old code 1,789 of this tier's 5,900 cases fail, the two contracts alone turn the reduce (24), specials
(12) and stat (6, float16 `ptp`) tiers red, 15 of the 16 `HalfMinMaxLayoutTests` fail, and 876 of a 4,416-case
large-shape probe differ. A 14-mutant run over the new walks (tie order, ±0 merge, rescan direction and lane, block
seam, coalescing, the evaluate leaf, the `dtype=` cast, the Direct-kernel adapter) is killed in full by the unit tests
alone; the oracle tiers alone kill 11 of them (the three they miss — the evaluate leaf, the `dtype=` cast and the
adapter — are not reached by their op keys).

### Truthful vs precise (`precision` tier)

The vision is **byte-identical parity to NumPy**, which fixes the gate hierarchy: **"precise"
(bit-exact to NumPy) always passes, without ever consulting mathematical truth** — matching NumPy's
documented 2.52-ulp-wrong f32 exp IS the contract, and truth structurally cannot turn a
NumPy-matching result red (the comparator returns before truth is read). But when a case DIVERGES
from NumPy, the parity bytes alone cannot say which side lost precision — and the summation-order
excuses were UNBOUNDED, so any magnitude of loss was excused with the same label as a 1-ULP
reassociation.

`precision.jsonl` (72 cases, `gen_oracle.py precision`, needs `mpmath` at generation time only)
closes that. Each case carries a THIRD buffer, `expected.truth`: the correctly-rounded mathematical
reference (exact `Fraction` arithmetic for sum/mean/var/cumsum/prod; 200-bit mpmath for std's sqrt
and expm1/log1p). The inputs are precision-ADVERSARIAL — the ordinary pools cannot stress
accumulation (at 8–36 elements a f32 sum sits ≤1 ULP from exact; at N=2049 a naive loop is 512 ULP
off while NumPy's pairwise is ~2): wide-magnitude sums whose unit elements straddle ulp/2 of the
big element, cancellation triples, mixed-magnitude pseudo-noise, large-mean variance, near-1
products, the expm1/log1p small-|x| band — × contig/negstride × f32/f64.

On a divergence the registry adjudicates by ULP distance to truth (branches P1–P3):

- **not-less-truthful** than NumPy (within 4×/+8 ULP slack of NumPy's own distance) → excused as
  **prefer-precise parity debt**, in two logged flavors: *toward truth* (NumSharp strictly closer —
  still a divergence to close by porting NumPy's algorithm, exactly as exp/log/sin/cos/tanh were
  ported; being more accurate than NumPy is never a win) and *equally truthful* (reassociation
  noise). The slack absorbs cross-host SIMD lane-count variation.
- **less truthful** (beyond slack) → genuine precision LOSS: falls through to the tightly-scoped
  known-bug branches (S1, P3) or FAILS, with the loss quantified in the failure line
  (`truth-ulp NS=… NPY=…`).

The unbounded reduction blanket is gated on `truth == null` so a truth-bearing loss cannot hide in
it; truthless tiers keep it unchanged. **Findings on arrival** (then P3, bounded ≤256): f32 var/std
accumulation loses 55/26 ULP where NumPy's two-pass pairwise sits at 3/2, and the negative-stride
reduce path loses 11–32 ULP where NumPy is EXACT on the same reversed view. 59/100 cases were
bit-exact then; 90/100 are on 2026-10-05: the exact flat add.reduce (2026-10-04) and np.var / np.std as
NumPy's `_var` (2026-10-05) made every sum / mean / var / std / cumsum case bit-exact, and only `prod` near 1
(P1 / P2) and the expm1 band (S1; log1p is the UCRT model, bit-exact, since 2026-11-05) still differ. Scope pins in `MisalignedRegistryTightnessTests` (`P_*`)
hold the branch tight from both sides.

**The AXIS dimension** (28 cases): the flat cases never touch the axis kernels
(`Reduction.Axis.*`), which are different code AND different NumPy behavior — NumPy's axis-0
(outer-axis) reduction is a NAIVE sequential accumulation per column (it loses ALL 2048 unit
elements of the wide-magnitude input, 1024 ULP from truth) while axis-1 runs pairwise (~8 ULP).
Probed and now pinned: **NumSharp bit-matches both**, including reproducing the naive axis-0
order, across sum/mean/var/std × axis 0/1 × keepdims, a transposed (strided-source) view, and
cumsum along each axis. This is the prefer-precise policy protecting itself: a future "improved"
axis accumulation would diverge from NumPy and surface as P1 parity debt instead of passing
silently.

### CBLAS product family (`products` tier)

`products.jsonl` (408 cases, `gen_oracle.py products`) is the FIRST value gate for `inner`,
`vdot`, `vecdot`, `matvec`, `vecmat`, `tensordot`, `linalg.multi_dot` and `linalg.matrix_power` —
previously only their error contracts were tested, yet they carry the cells that regress silently:
vdot/vecdot conjugate the FIRST operand (complex), vecdot reduces in the LOOP dtype (int32 stays
int32, not NEP50's int64), tensordot's int/pair axes forms, matrix_power's binary exponentiation.
Two value classes: the SMALL-EXACT bulk (contraction depth ≤4 over `_mm_fill` values — float sums
exact, hence order-independent and bit-comparable even against NumPy's BLAS-backed dot/inner/vdot)
across all 13 dtypes × the call-form matrix, and DEEP-TRUTH f32/f64 cases (K=2049 mixed-magnitude)
carrying `expected.truth`, adjudicated by the prefer-precise branches since NumPy routes those
through BLAS. **397/408 bit-exact**; 8 deep cases prefer-precise-excused (NumSharp CLOSER to truth
than BLAS), 2 f32 deep contractions in P3's bounded known-loss scope, and one complex corrcoef
normalization cell in the explicit ≤2-ULP managed-complex-GEMM envelope (its complex division is now
bit-exact — `ComplexDivideNumPy` ports `CDOUBLE_divide`). The tier also caught its own
harness trap on arrival: a positional `axis` int to `np.vecdot` silently binds `out=` via the
int→NDArray implicit conversion — the registry passes it BY NAME (documented at the call).

### LAPACK factorisation family (`linalg_parity` tier)

`linalg_parity.jsonl` (366 cases, `gen_oracle.py linalg_parity`) is the FIRST *corpus* value gate for the
LAPACK factorisations — the eigen/SVD/QR/Cholesky family `cholesky`, `eig`, `eigvals`, `eigh`, `eigvalsh`,
`svd`, `svdvals`, `pinv`, `matrix_rank`, `cond`, `lstsq`, `qr`, `norm{2,-2,'nuc'}`, and the **LU family**
`solve`, `inv`, `det`, `slogdet`, `tensorinv`, `tensorsolve` and `matrix_power(n<0)` (added 2026-08-21) —
previously gated only by the interop live-parity suite. **HOST-PINNED exactly like `matmul_parity`** (`linalg_parity.host.jsonl`, same
`MatmulParityPin` shape), because `NumSharp.Core` ships NO managed LU/QR/SVD/eigensolver: these compute
ONLY through the opt-in `NumSharp.Interop.OpenBLAS` backend, and the result bytes come out of a specific
LAPACK build dispatched to a specific CPU kernel. The gate enables that backend before replay and
`Disable()`s after; a host that cannot load NumPy 2.5.4's pinned scipy-openblas (matched by CONTENT
sha256, not file name) goes **Inconclusive, never red**. Pinned at **threads=1** — the deterministic
config the interop suite proves — rather than `matmul_parity`'s ambient max; `gen_linalg_parity()` forces
single-thread via ctypes so the recorded bytes are threading-independent. NumPy's `linalg` is "lite" (it
factorises every operand in double/cdouble and rounds back once, `_commonType`), so **float32 results are
byte-identical too** and int/bool operands widen to float64 — verified across dtypes/layouts/shapes/batched/
degenerate. **366/366 bit-exact** on the pinned host (empirically probed 25/26 before wiring; the sign/phase
freedom of eigenvectors/U/Vh/Q/R is resolved identically because the SAME LAPACK routine runs on both sides).

Tuple results (`svd`→(U,S,Vh), `eig`/`eigh`→(w,v), `qr`→(Q,R)/(h,τ), `lstsq`→(x,res,rank,s)) ride the
`kind:"tuple"` comparator (arity asserted); the array siblings (incl. `svd(compute_uv=False)`→S and
`qr(mode='r')`→R) ride the ordinary bytes contract. Only the **byte-reproducible** surface is recorded —
three outputs are NOT and are deliberately EXCLUDED (covered by the interop suite's reconstruction/tolerance
checks instead, and listed in Table 1):

- **complex-Hermitian `eigh` EIGENVECTORS** — `heevd` does not canonicalize the phase and it is not
  reproducible across processes; the eigenVALUES (`eigvalsh`, and `eigh`'s `[0]` slot for REAL-symmetric
  input) are recorded, but complex-Hermitian cases contribute VALUES ONLY (via `eigvalsh`).
- **float32 `eig`/`eigvals` with COMPLEX eigenvalues** — NumPy yields complex64, NumSharp complex128 (no
  complex64 dtype); float32 eig is recorded only for all-REAL-eigenvalue matrices.
- **`cond`/`norm` orders that are NOT SVD-based** (`fro`/1/-1/±inf) — they compose an elementwise reduction
  whose summation order rounds 1 ULP off NumPy (measured: `cond(a,'fro')` differs in the last byte); only
  the SVD-based orders (`cond` None/2/-2, `norm` 2/-2/'nuc' — exactly the task scope) are recorded.

The **LU family** (`solve`/`inv`/`det`/`slogdet`/`tensorinv`/`tensorsolve` + `matrix_power(n<0)`, added
2026-08-21) reaches `getrf`/`gesv`. Unlike the eigen/SVD factorisations it has **no sign/phase ambiguity** —
LU with partial pivoting is a deterministic function of the input — so **every** output is byte-reproducible
and NOTHING here is excluded (probed 2/2 per case, cross-process). `det` of one matrix is a 0-D scalar and of
a stack is 1-D; `slogdet` is a `kind:"tuple"` `(sign, logabsdet)` where a complex operand's `sign` is a
unit-modulus complex and `logabsdet` stays real; a singular operand gives `det`→0 and `slogdet`→`(0,-inf)`
exactly (same LU product on both sides). `solve` covers NumPy 2.0's b-is-a-vector-iff-1-D rule (vector /
matrix / batched-matrix / broadcast-vector RHS); `tensorinv`/`tensorsolve` are reshape→`inv`/`solve`→reshape;
`matrix_power(n<0)` is `inv(a)**|n|` (portable positive/zero `n` stays in `products.jsonl`). float32 upcasts
to double and rounds back, so it is byte-identical too; int/bool widen to float64 — verified across
dtypes/layouts/shapes/batched/degenerate.

`roots`, `polyfit` and `poly` of a **2-D matrix** also ride this host-pinned tier (added 2026-08-21): they
reach the LAPACK seam (companion-matrix `eigvals` / `lstsq`) and THROW without the backend, so they cannot
be portable. Small operands, threads=1, byte-exact.

### The factorisations of EMPTY operands (`linalg_empty` tier) — 2026-10-08

`linalg_empty.jsonl` (5,075 cases, `gen_oracle.py linalg_empty`; the open-bugs rundown's bug 5, plan
[api-parameter-parity.md](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/api-parameter-parity.md) X34) is the PORTABLE companion of `linalg_parity`: every `np.linalg`
factorisation over an empty core matrix or a zero-size batch — `cholesky`, `eig`, `eigvals`, `eigh`, `eigvalsh`,
`svd` (full / reduced, with and without U / Vh), `svdvals`, `qr` (reduced / complete / r / raw / economic), `lstsq`,
and the composites `pinv`, `matrix_rank`, `cond` (None / ±2 / ±1 / 'fro'), `norm` (±2 / 'nuc' / ±1 / 'fro') — plus
the managed LU family (`det`, `slogdet`, `inv`, `solve`, `matrix_power` at n ∈ {0, 1, 2, -1, -2}). NumPy answers
these without arithmetic (its gufunc loops zero times over an empty batch; LAPACK returns at once for an empty
matrix, and NumPy's C wrappers write the identities LAPACK leaves out), so NumSharp.Core computes them WITHOUT a
backend (`Backends/Default/LinearAlgebra/LinAlgEmpty.cs`) and the tier replays managed, strict on every host.
Shapes `(0,0) (2,0,0) (0,3,3) (0,0,0) (2,1,0,0) (0,1,1)` (square) and `(0,3) (3,0) (2,0,3) (2,3,0) (0,2,3) (0,3,2)
(1,4,0)` (non-square: the square-only functions' LinAlgError too) × 7 dtypes (float64 in four layouts: C, F, the
transpose of a reversed-shape array, an empty slice inside a larger buffer); float16's `_commonType` TypeError;
`lstsq` of an empty `a` with values in `b` (the M×0 residuals, NumPy's SEQUENTIAL sum of squares: a 20-row column,
1-D and `(20, 1)`, whose pairwise sum differs from it — a `b` of two or more columns cannot show the order, because an
axis-0 sum with several outputs is sequential per column in either order, and the first version of the tier had only
that form, so a planted pairwise residual passed it); `solve` with empty and zero-batch operands. Held to ZERO excuses
(valueclass `linalg_empty`) and to STRICT error types: `CheckError` accepts only the house exception of NumPy's
name (`ValueError`, `LinAlgError`, `TypeError`), where every other tier keeps the class-level map. Found by it:
the complex Frobenius norm of an empty matrix threw from the typed iterator (NDIter refused a zero-stride axis of a
written zero-size operand as a reduction; NumPy's test is the operand's SHAPE), and the empty `np.max` /
`np.argmax` family raised the base `ArgumentException` where NumPy raises `ValueError`. Excluded: `lstsq` of a
non-empty `a` with an empty `b` (gelsd still computes `a`'s singular values — backend only) and text operands.

### np.nditer's construction and state contract (`nditer_construct` + `nditer_protocol` tiers) — 2026-10-08

The open-bugs rundown's bug 6 (`np.nditer` over strings) made the iterator carry DESCRIPTORS, so these two tiers gate
the numeric half of that work; the string half is the string oracle's `striter` section. Both are portable, held to
ZERO excuses and to STRICT error types (valueclasses `nditer_construct` / `nditer_protocol`).

- **`nditer_construct.jsonl`** (9,574 cases): `npyiter_check_casting`'s read and write-back checks, the copy routes of
  `npyiter_allocate_arrays` (a read-only 0-d cast operand copied whatever the flags say, `copy`, `updateifcopy`
  written back at close), the "required copying or buffering" TypeError, the common dtype, NumPy's per-operand check
  order, buffered casts and the advance-on-entry protocol, over every NumPy dtype and the layout catalog. Each case
  records the value stream, the operand after construction and the array after close. Its ranged section
  (`nditer_ranged`) walks a buffered cast over `[start, end)` for every source dtype.
- **`nditer_protocol.jsonl`** (2,987 cases; 1,219 at delivery): scripted traces of the state between construction and close —
  nditer_pywrap's started / finished flags, "Iterator is past the end", the delayed-allocation and closed-iterator
  texts, seeks (`iterindex` / `index` / `multi_index` / `iterrange`), `remove_axis`, `remove_multi_index`,
  `enable_external_loop`, `copy`, element reads and `it[i] = v` writes (NumPy's Python-int packing, the views' write
  flags), over 13 dtypes. Its `coalesce` section walks `c_index` / `f_index` / `multi_index` iterators over coalescable
  and non-coalescable layouts in every order and records each element's flat index and iteration index (`walkidx`),
  the reported shape, GotoIndex and `remove_multi_index`; its `reduce` section runs NumPy's unbuffered reduction idiom
  through `op_axes` (allocated and given outputs, -1 entries on every axis, plain / external loop / multi-index walks,
  and the reduction errors).

Found by them, all fixed: NumSharp computed the flat index from the coordinates, so an `f_index` counted in C order
once `remove_multi_index` coalesced the axes (the index now rides its own strides, NumPy's index "operand", and
coalesces with the axes); the shape without a multi-index was listed outermost first (NumPy lists the iterator's axes
innermost first); `remove_multi_index` re-sorted the axes by stride, so a forced C / F order walked memory order
instead; an allocated reduction output put the reduced axis outermost (the allocated operand does not vote in the
ordering, and the contiguous branch's coalescing cannot leave an iterator partly merged); a K-order walk with a
broadcast or reduction operand fell back to C order where NumPy's `npyiter_find_best_axis_ordering` treats a zero
stride as ambiguous (the descriptor path now runs NumPy's sort); the op_axes reduction checks raised NumSharp's own
texts and an explicit reduction axis demanded `reduce_ok` (NumPy marks it without the flag); and a construction that
failed after allocating an output leaked that output's pooled buffer to the finalizer (found by the leak gate on the
`reduce` section's error cases). The tiers leave out a buffered iterator's `index` (NumPy's is uninitialized memory
there).

**The buffered sections (2026-10-14, strings phase 1 package P1.7g).** NumSharp's buffered NDIter is a port of NumPy
2.5.4's buffering (`NDIterBufferManager.Buffering.cs`), and `gen_oracle.py`'s `_gen_nditer_protocol_buffered` adds
1,768 traces of it: `reduce_buf` (the reduce double loop over C / F / permuted 3-D inputs, four `op_axes` maps, plain /
external loop / multi-index walks, buffer sizes 0 / 3 / 5 / 7 / 13, with and without a float64 cast, allocated and
given outputs), `reduce2d` (inner and OUTER reductions, cast reduction operands in both directions), `reduce_seek`
(seeks and ranges inside a core: NumPy's lost partial cores, recorded as NumPy's answer), `reduce_copy` / `reduce_delayed`,
`rmi_buf` / `rmi_reduce` / `rmi_ranged` / `rmi_reduce4` (the setup `remove_multi_index` leaves behind: an external loop
afterwards hands out the OLD core's chunks; a ranged start leaves a smaller stale extent; the partial 4-D merges where
NumPy's kept setup walks wrong elements or reads stale axis data — `_RMI_NUMPY_WRONG` — stay out, NumSharp reruns the
setup there), `reduce_rw` (a readwrite operand iterated unbuffered as a reduce operand: a write reaches the array at
once), `reduce_reuse` (the buffer reuse rule through a truncating cast), `chunk` / `chunk2` (the external-loop chunks of every layout with and without `grow_inner`, forced orders,
two operands of which one is cast), `contig` / `contig_rw` (the CONTIG → CAST rule and its TypeError), and `writemasked`
(a WRITEMASKED operand is masked at the BUFFERED write-back only). A new step, `setwalk:k:v`, writes `v` through operand
`k`'s view at every step. Every case was bit-exact on the first replay but four, which found a NumSharp pre-check in
`NDIterRef.Iternext` that stopped a held buffer at the range end and skipped its write-back (NumPy's iternext has none:
after `NpyIter_Reset`'s early return keeps a reduce fill reaching past a new range end, NumPy iterates that whole fill).
**Generator trap — NumPy corrupts its own heap:** a ranged buffered reduction whose range end lies inside the SECOND core
of a fill (fill = one core and a part) runs NumPy's inner loop past the core; with a non-zero inner stride on the reduce
operand it writes past the output (`0xC0000374`, reported at a later free, so the generator dies at a random later
case, Git Bash exit 127). Such ranges stay out of the corpus; NumSharp runs one core per inner loop there (a
`[Misaligned]` divergence pinned in `APIs/np.nditer.BufferedReduce.Test.cs`). Find such a case with a probe that runs
each case 20–50 times in its own process and churns small allocations after it (`heap_probe.py` pattern), never
in-process.

### The axis arguments of every axis-taking function (`axis_args` tier) — 2026-10-08

`axis_args.jsonl` (15,444 cases, `gen_oracle.py axis_args`; the open-bugs rundown's bug 7 and the neighbours its sweep
found, plan [api-parameter-parity.md](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/api-parameter-parity.md) X36). ONE op key, `axis_arg`, whose `params.fn` names the NumPy
spelling — `sum`, `ndarray.argmax`, `ma.sum`, `linalg.norm`, `fft.fft` — so the replay (`OpRegistry.AxisArgs.cs`) calls
the NumSharp twin of exactly that spelling: the np.* function, the ndarray method and the numpy.ma function have
their own axis code in both libraries. Sections:

- every integer-axis function (the reductions, the nan family, the quantile family, sort / argsort / partition,
  take / take_along_axis / put_along_axis / compress / repeat / delete / insert / append / unique / flip / roll /
  rollaxis / concatenate / concat / split / array_split / unstack / diff / gradient / trapezoid / unwrap /
  apply_along_axis / apply_over_axes / trim_zeros / packbits / unpackbits / size / lexsort, np.linalg's norm /
  vector_norm / vecdot, np.vecdot, np.fft's 1-D transforms and shifts, 20 ndarray methods, 31 numpy.ma functions)
  with every axis value of a 0-d / 1-D / 2-D / 3-D operand in `[-ndim - 2, ndim + 1]`;
- the output-rank normalizers (expand_dims, stack, ma's twins) against `ndim + 1`; squeeze over shapes with unit axes;
- the two-axis functions one axis at a time (swapaxes, moveaxis, rollaxis' start, diagonal / trace and their ndarray
  and numpy.ma spellings, np.cross' axisa / axisb / axisc / axis, np.linalg.cross);
- the tuple axes (all / any / average / flip / median / percentile / quantile and their nan twins / ptp / trim_zeros /
  gradient / apply_over_axes / vector_norm / fftn / ifftn / rfftn / irfftn / fft2 family / fftshift / ifftshift /
  expand_dims / rot90 / linalg.norm / transpose / permute_dims / moveaxis): repeats direct and through a negative
  alias, out of range on both sides, empty, partial, full, and a repeat TOGETHER with an out-of-range axis in both
  orders (NumPy normalizes every axis before it looks for a repeat);
- a dtype sweep: every integer-axis job's first out-of-range axis on each side, and a far one, for 9 dtypes (a
  dtype-specific path must not skip the axis check, or must raise NumPy's dtype error first where NumPy does);
- numpy.ma over MASKED operands (`params.mask` = `every3`, the registry rebuilds the mask) for the out-of-range axes;
- the stacking family's empty operand list (np.stack / vstack / hstack / dstack / concatenate / column_stack and
  numpy.ma's twins);
- np.linalg.tensorsolve's axes, which NumPy uses as LIST VALUES (`allaxes.remove(k)`: a negative axis or one past the
  rank is Python's ValueError "list.remove(x): x not in list", a repeat is legal), over a permuted identity so every
  solve is exact;
- np.pad's dict `pad_width`, whose keys NumPy uses as LIST INDICES (`seq[axis] = …`): 164 cases over 0-d to 3-D operands
  — out-of-range keys (the list's IndexError), invalid widths (`typing.assert_never`'s AssertionError, a typed array
  included), bool rows and widths past int64 (`np.asarray(seq)`'s TypeError), negative widths (the ValueError, after
  every key), overwritten axes, both modes. Each item is encoded `{"k", "t", "v"}` so the replay rebuilds the C# values of
  the house map.

A numpy.ma result is compared through its data (the operands carry no mask). Held to ZERO excuses and to STRICT error
types (valueclass `axis_args`): NumPy's `AxisError` / `ValueError` / `IndexError` / `TypeError` must come back as the
house type of the same name; the ONE house convention kept is NumPy's broadcast `ValueError` ("shape mismatch: objects
cannot be broadcast…", np.cross over operands whose moved axes leave other shapes), which is NumSharp's
`IncorrectShapeException` library-wide (the text is compared verbatim). Found by it, all fixed: `np.count_nonzero` /
`np.squeeze` / the argmax family / cumprod / the nan axis kernels never TERMINATED for a negative axis of a 0-d input
(the wrap-then-test loop `while (axis < 0) axis += ndim` with ndim 0 — the case watchdog ended the first replay), and
accepted `-ndim - 1` (wrapping twice to the last axis) where NumPy raises; the prod / max / min / nanmax / nanmin
one-element shortcuts answered for any axis of a 0-d input; the PyArray_CheckAxis functions reported a 0-d input's
axis against rank 0 (NumPy ravels it: rank 1); 34 functions of a first probe over a 2-D operand (the tier adds their
ndarray, numpy.ma and np.fft spellings) raised `ArgumentException` / `ArgumentOutOfRangeException` / the legacy
parenthesized `AxisOutOfRangeException` / `IndexOutOfRangeException` / a bare `Exception` where NumPy raises
`AxisError` — the moveaxis / swapaxes / diagonal / cross / average / trim_zeros / unstack texts without NumPy's
argument prefix; np.split / np.array_split / np.linalg.cross raised an axis error where NumPy leaks the `IndexError` of
`a.shape[axis]`; `normalize_axis_tuple` REMOVED a repeated axis instead of raising; `np.linalg.vector_norm` over a
2-tuple computed the spectral norm (norm's matrix branch) and refused a 3-tuple; the quantile family reduced every axis
for an EMPTY tuple, accepted complex input and subtracted bools before the axis check; `np.gradient(f, null, axes)`
refused the null spacing; bool subtract / negative raised `NotSupportedException` (NumPy's `TypeError`); np.pad's dict
keys raised the base `ArgumentException`, checked the axis before the width, and let a negative tuple side through;
tensorsolve's out-of-range axes surfaced as transpose's "axes don't match array".

The evaluate tier's block C10 (330 cases, the same commit) holds np.evaluate's reductions to the axis rule of the NumPy
function each stands for: every axis of a 0-d, a 2-D, a strided and an empty child, and a 0-d leaf beside a 2-D one. The
ufunc kinds took axis 0 / -1 of a 0-d child as an error (NumPy: no axis), and the weighted average omitted np.average's
"axis: " prefix on both its routes. NumPy's AxisError texts joined that tier's verbatim errors (`_EV_VERBATIM_ERRORS`).

### Polynomial family (`poly` tier)

`poly.jsonl` (`gen_oracle.py poly`) is the FIRST value gate for the PORTABLE polynomial family — `poly`
(1-D roots→coefficients), `polyval` (Horner), `vander`, `polyder`, `polyint`, `polyadd`/`polysub`/`polymul`,
`polydiv` (quotient+remainder tuple), and `poly1d` (leading-zero normalisation + construction from roots).
These are pure array arithmetic / convolution / Horner with NO backend and NO long reduction, so they are
**bit-exact vs NumPy everywhere** — probed: Horner evaluation order, leading-zero normalisation and
polynomial long division all match byte-for-byte, across float64/float32/complex128 + small-exact int64 and
strided/reversed reads. The three BACKEND polynomial ops (`roots`/`polyfit`/`poly`-of-a-matrix) ride
`linalg_parity` instead (above). `poly` and `polyint` on int64 return **float64** (NumPy floats them), which
the corpus records; `polyder`/`vander` preserve int64. The pure single-operand ops (poly/polyder/polyint/
vander/poly1d/cov/corrcoef) are **carved out of the blanket "unary ~ULP" excuse** in `MisalignedRegistry`
(they are arithmetic, not transcendental-libm, so a ≤2-ULP drift is a regression — the same narrowing the
ported float32 kernels get).

### numpy.polynomial evaluation family (`polyeval` tier)

`polyeval.jsonl` (`gen_oracle.py polyeval`, 23,866 cases, floor 23,800) gates the PACKAGE evaluation
family — `{p}val`/`{p}val2d`/`{p}val3d`/`{p}grid2d`/`{p}grid3d` for the six bases (`polynomial`,
`chebyshev`, `legendre`, `laguerre`, `hermite`, `hermite_e`) plus NumSharp's `{p}valnd` twins — **bit-exact,
0 excused**. Op keys are MODULE-QUALIFIED (`chebyshev.chebval`) because the package reuses the legacy
`np.polyval`/`polyder` names with the OPPOSITE coefficient order: a bare key would credit one family with
the other's corpus (the coverage join and `OracleSurfaceCoverageTests.PolynomialSurface_*` both key on the
qualified name). `params.xs` records each x position's form — an ndarray operand (0-d arrays included,
STRONG) or a weak Python int/float/complex/bool (NEP 50: `chebval(2.0, float32_c)` is float32, and CPython
computes `2*x`/`x*0`/`(2*nd-1) - x` before NumPy sees them; ints may exceed 64 bits). The matrix: every x
dtype × 8 series dtypes × coefficient counts 1/2/3/4/7/12, 26 x layouts, N-D series (tensor True/False,
transposed/reversed/broadcast), Python-scalar and 0-d x, NaN/±inf/-0 coefficients, every vector-lane width
at 45 points (1-D and per-point series, at the dtype extremes, and column-strided), and the error cells
(incl. `lagval`'s OverflowError); Char rides the uint16 proxy. Section (J), 720 cells from the 2026-09-29 wholeness
pass, covers the x forms a C# caller spells differently: a Python-sequence x (tuples, nested lists and tuples, mixed
nesting, empty, complex and bool items, a float16 0-d item, ragged → NumPy's inhomogeneous ValueError), coerced by
`UnmanagedStorage.FromSequence`'s port of `np.array`, and a Python int x past int64 (a C# `BigInteger`, WEAK: CPython's int
arithmetic on the x-only terms, then NumPy's conversion — inf or nan, and OverflowError past float64). Section (K),
1,890 cells from the same pass, gives c and the ordinates as Python values too (`params["c"]` holds c's spec when it is
not an operand): a list / tuple / nested / scalar / bool / complex / NumPy-scalar-item / empty / ragged / uint64 c for
`{p}val` at a weak, an array and a list x (`tensor=False` on the N-D series); list / tuple / Python-scalar / mixed /
nested / empty ordinates for `{p}val2d`/`{p}val3d`/`{p}grid2d`/`{p}grid3d`/`valnd` against an array, a float32 array
(a strong int64 ordinate makes it float64, a weak grid scalar keeps float32), a list and a ragged c; and the three
error orders — a ragged c before a ragged x (the two ragged at DIFFERENT depths, so the texts differ), a ragged
ordinate before the shape check, the shape check before a ragged c. Section (I), 4,392 cells, covers single-element
broadcasts: an N-D series at a per-point x whose ONE-element result comes from operands of different ndim.
NumPy runs those complex products on NpyIter's stride-0 loop, i.e. `CDOUBLE_multiply`'s MSVC-contracted
fallback, not `simd_cmul`. The cells cover:
- every basis at 8 shape configurations x 4 dtype pairs x nc 1-7;
- the 2-D/3-D/N-D compositions whose passes reach it;
- the more-than-one-element near misses that must stay `simd_cmul`.

Their values are seeded random FULL-MANTISSA draws, because this tier's moderate values make the forms
coincide. Planted-bug check: 12 mutants, 11 killed, and the survivor (the complex-loop gate) is value-equivalent
by design. Design and measurements: [numpy-polynomial-review.md](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/numpy-polynomial-review.md). Cells
whose NumPy result is complex64 are skipped (one complex width, #569). `OpRegistry.Polynomial.cs` replays it;
`MisalignedRegistry`'s generic unary/complex ULP branches are carved out for these ops, so any drift fails.

**Section (L): the result LAYOUT.** 4,650 cells from the 2026-10-01 review. Every other cell compares a result's
bytes in C order, so a value stored in the wrong order passes; the N-D-series path had allocated C whatever its
operands were. NumPy's result is its last ufunc output, laid out by NpyIter from that call's operands.
- **The facet.** A cell with `params["facet"] == "strides"` records the result's element strides as an int64 array
  (`_result_strides`). The strides of every extent ≤ 1 axis, and of a zero-size result, are ZEROED: NumPy assigns
  those per loop path, and NumPy 2.x reports all-zero strides for any empty array. `PolyLayoutFacet` applies the same
  normalization to NumSharp's result before the byte compare.
- **The matrix.** For every basis, 15 series entries: nine layouts in float64 — a 1-D series, C, F, permuted, a
  transposed 2-D, reversed, stepped, a broadcast axis, and the series axis itself broadcast — plus F / permuted /
  broadcast int64, permuted float32 and F complex128, which reach the per-basis copy rules (`chebval` copies with
  order 'K', an int series converts by `astype` or polyval's `c + 0.0`). A 1-D series meets every catalogue x
  layout; an N-D one meets a 20-layout subset with one x of each layout class. x layouts add a transposed 2-D, a
  reversed 2-D, a broadcast row and a broadcast column. Every pair runs both tensor modes where the shapes broadcast,
  plus a weak scalar and a 0-d x. Also val2d / val3d / grid2d / grid3d over C and F series at nine x layouts.
- **Value twins.** A small result (≤ 24 elements) also gets a plain value cell, 1,476 in all.
- **Planted bug.** Allocating every N-D-series result C again turns 1,337 strides cells red.

### numpy.polynomial additive family + polyutils (`polyseries` tier)

`polyseries.jsonl` (`gen_oracle.py polyseries`, 19,478 cases, floor 19,400) gates plan unit U1 — `{p}add`,
`{p}sub`, `{p}trim`, `{p}line` for the six bases, the 24 module constants `{p}domain/zero/one/x`, and
`polyutils.as_series/trimseq/trimcoef/getdomain/mapparms/mapdomain` — **bit-exact, 0 excused**. Keys are
module-qualified like `polyeval`'s. Arguments are NAMED (`c1`, `c2`, `c`, `tol`, `off`, `scl`, `old`, `new`, `x`,
`alist`, `seq`) and each is `"a"` (the next operand) or a Python-typed spec (int/float/complex/bool/list/tuple/str),
so the facade sees the same KIND of argument NumPy saw — the kind decides whether CPython, NumPy's scalarmath or a
ufunc computes `mapparms`/`mapdomain`/`{p}line`. The matrix: the full dtype-pair matrix of add/sub on the power
basis (a subset on the others) × trailing-zero/all-zero/NaN-tail patterns × layouts, 0-d and broadcast operands,
Python lists; trimcoef tolerances (weak Python vs strong NumPy, NaN, negative, complex, huge ints); trimseq views;
as_series (tuple kind, arity asserted); getdomain (complex corners, signed zeros, strided); mapparms over Python
tuples/lists of ints/floats/complexes (ints past 2^53, 2^63 and 2^64; `long` overflow inside a difference or
product; `0 / -5 == -0.0`; both ZeroDivisionError texts), same-dtype 1-D array domains of every dtype (wrapping
int intermediates, float specials, strided/reversed views), mixed Python/NumPy kinds, `pycomplex op np.float64`,
2-D domains; mapdomain for every x dtype × domain form; `{p}line` over Python and NumPy scalars of every dtype; and
four FACETS of each constant (value, identity, writeable, owndata — a constant has no argument to vary).

Four sections were added by the U1 parity audit (2026-09-27/28), because the original matrix never went past 12
coefficients and so never reached the house-kernel routes a long series takes (every contiguous/strided series of
64+ elements, mapdomain's block-converting affine route): **(K) long series** — add/sub/legsub across the 64-element
threshold (63/64/65, 70/64, 257/100 … 1,000/1,000, 1,003/5) in float64/float32/float16/complex128, twelve mixed dtype
pairs, contiguous/stride-2/reversed operand pairs, trailing zeros trimmed below the threshold, a cancelling tail, and
specials (NaN, ±inf, ±0, subnormals, overflowing sums) in the updated prefix and the untouched tail; as_series/
trimcoef/getdomain/mapdomain at 100 and 1,000 points over every dtype and layout (1,458 cases). **(M) block and
staging boundaries** (45 cases, appended after L) — the 1,024-element blocks the in-place combine materializes a
converted / strided / negated operand in (add/sub of 2,100 against 2,150 coefficients: int32+float64 both ways,
float64 negated, float32 stride-2, int16 reversed, float16+float32), as_series' blocked strided cast (int16 stride-2,
int64 reversed, uint32 stride-2, float32 reversed at 2,100), mapdomain's affine route over whole blocks and a partial
last one (contiguous 8/16/64-bit integers at 2,100 points into a float64 loop, int8/uint8 at 1,030 into a float32
loop, float16 at 600; int64 reversed, int16/uint8/int32/float32 stride-2 at 2,100), and the fused pass's staging of a
transposed 2-D x (96×90 = 8,640 points, past the 8,192 threshold). **(L) complex64
ARRAY loops of mapdomain** (552 cases) — a complex64 off/scl (mapparms of a float16/float32 domain and a Python
complex tuple) with every narrow x, and a Python complex tuple domain with a float16/float32 x, at lengths 1
(NumPy's trivially-iterable single-element call still runs `simd_cmul`) through vector-body lengths and strided/
reversed layouts. NumSharp has no complex64 dtype (#569): those loops run on its float32 kernels with NumPy's
product forms, the result is carried as complex128 holding the float32-exact values, and the replay VALUE-compares
the up-cast pairs (`Complex64ValuesMatch`) — 752 complex64-result cases, 0 excused. **(N) getdomain across the
blocked pass's windows** (72 cases, appended after M) — getdomain reduces NumPy's copy 8 KB at a time (in place, or
packed into an L1 scratch) and carries its min/max accumulators across windows, so every dtype the pass serves
crosses a window boundary (window + 37 elements) contiguous / stride-2 / reversed, plus stride 3 for int64 / float64 /
uint8 (the AVX2 gather and the scalar sub-word copy); and the schedule facts the carried accumulators must keep are
pinned at float64 and float32 over two windows with no scalar tail: a -0.0 early in the HIGHEST lane against a +0.0
late in lane 0 (NumPy returns the early zero — the cascade lets the higher lane win the tie; a sequential fold would
return the late one — and the mirror for min), and one NaN with a payload that comes back canonical from a window
boundary inside the vector section and with its payload from the scalar tail. **(O) Python tuples and nested
sequences** (184 cases, appended after N, from the 2026-09-29 wholeness pass) — the C# replay's `ValueTuple` (a Python
tuple) and nested `object[]` (lists), coerced by `UnmanagedStorage.FromSequence`'s port of `np.array`: tuple operands of
`polyadd`/`polysub`/`chebadd`/`chebsub` on either side (ints, floats, mixed with a complex, nested → "not 1-d", tuples
of float32 arrays, the empty tuple, ragged → NumPy's inhomogeneous ValueError), `as_series` iterating a tuple (of
arrays, tuples, lists, scalars; nested and ragged items; trim on and off), and tuple / nested / ragged / empty inputs
of `trimcoef`, `getdomain` and `mapdomain`. **(P) `trimseq` of Python sequences** (26 cases) — NumPy returns the KIND
it was given (the list / tuple itself or its slice); the corpus records `np.asarray` of the result and the replay
compares the same coercion of what the facade returned: lists and tuples (trailing zeros, none, all, empty, a
10-item tuple past C#'s 7-item flat ValueTuple), NaN / -0.0 / complex / bool items, float16 0-d items, one-element
array items (by their truth value), and NumPy's truth-value errors for a tested array item of two elements or none.
**(Q) the deferred object / str refusal** (51 cases, from the U2 wholeness pass) — a None / str / oversized-int series
makes NumPy's array an object or str one, which as_series still checks for size and dims (every argument) before its
common type fails (str, bool) or it computes with Python objects (NumSharp refuses there — not recorded): add / sub of
the power and Chebyshev bases with the bad series on either side, as_series of mixed lists, getdomain / trimcoef (and
trimcoef's `tol < 0` check, which runs first), filtered by NumPy's outcome (`_pa_object_land`). **(R) mapdomain's result
layout** (780 cases, from the 2026-10-01 review) — NumPy lays the result out as NpyIter lays out an output over x alone
(x's memory order; a broadcast axis abstains), where NumSharp returned C for any N-D non-C x. Every layout of the
catalogue × float64 / float32 / float16 / int64 / complex128 × three domain kinds (a Python tuple pair; 1-D array
domains, whose elements are NumPy scalars; a Python complex target), each as a value cell and a "strides" facet (the
`polyeval` section-L normalization). The fix runs the routes over the transposed view and relabels, so these cells
also pin the affine / fused / complex64 routes over permuted points.

`OpRegistry.PolySeries.cs` replays it. **Every `mapparms`/`mapdomain` case runs three routes** — the object
overload, the generic tuple overload (tuples rebuilt element-typed by reflection, so a Python int is a `long`) and
`NDPolySeries.MapParmsGeneral` (the exact `BigInteger` reference) — which must agree to the byte (or raise the same
type and text) before the result is compared with NumPy; this is what proves the CPython machine-number lane and
the fused same-dtype kernel. Planted-bug checks: dropping the lane's product-overflow bail (27 red), corrupting the
list lane's `long` read (205 red), feeding the fused kernel the wrong numerator (129 red). Cells whose NumPy result
is a complex64 ARRAY outside mapdomain (a `{p}add` of float32 coefficients and a Python complex list, …) or an
object array are skipped (109) — every complex64 SCALAR result and every mapdomain complex64 array is recorded.

### numpy.polynomial calculus family (`polycalc` tier)

`polycalc.jsonl` (`gen_oracle.py polycalc`, 27,526 cases, floor 26,400) gates plan unit U4 — `{p}der` and `{p}int`
for the six bases, with every parameter (`m`, `k`, `lbnd`, `scl`, `axis`) — **bit-exact, 0 excused**. Keys are
module-qualified like `polyeval`'s (`chebyshev.chebint`). Arguments are NAMED (`c`, `m`, `k`, `lbnd`, `scl`, `axis`);
`c`/`k`/`lbnd`/`scl` are `"a"` (the next operand) or a Python-typed spec, so a weak Python `scl`/`lbnd`/constant and
a strong 0-d array reach the facade as the same KIND NumPy saw — the kind decides the NEP 50 dtype of `c *= scl`
and of the integral's correction `tmp[0] += k[i] - {p}val(lbnd, tmp)`. The sections of `gen_polycalc`:
- **(A)** every dtype × length 0–13 × order 0 … n+1 at the defaults (integer/bool series become float64);
- **(B)** scl kinds on 1-D and N-D series — weak ints/bools/floats/complexes (signed zero, NaN, inf) and strong 0-d
  arrays of every width (a 0-d float64 scl multiplies a float32 series in float64 and casts back);
- **(C)** ARRAY scl on derivatives (it broadcasts IN PLACE against the series, per order; stretching or
  non-broadcasting shapes raise NumPy's texts; the integral rejects any array scl);
- **(D)** integration constants: weak scalars, Python lists (short/long/too many), typed arrays of every width, 0-d
  arrays, lists of arrays, and N-D rows (broadcast, 2-D, complex into a real series — the in-place add's error);
- **(E)** lbnd kinds × 1-D / N-D × float dtypes: a complex value into a 1-D real series keeps its real part
  (setitem's ComplexWarning), into an N-D one raises the add's UFuncTypeError — naming NumPy's **complex64** for a
  float16/float32 series, whose 1-D `{p}val` also runs in complex64 scalarmath (reproduced exactly);
- **(F)** N-D series at every axis × memory layouts (C, F, transposed 3-D, column-strided, reversed; int32 on C/F for
  the converting direct load) — values AND a `"facet": "flags"` case recording `[C_CONTIGUOUS, F_CONTIGUOUS,
  OWNDATA]`, because NumPy's result objects differ: moveaxis views of fresh C-order buffers, the m == 0 K-order
  copy, `c[:1]*0` (hermeder alone returns it unmoved), and the n == 1 zero branch's view of the moved copy;
  broadcast and 0-d series;
- **(G)** special values (NaN, ±inf, ±0, subnormals) on 1-D (scalarmath) and N-D (ufunc) series;
- **(H)** full-mantissa complex values: a 1-D series runs NumPy scalarmath (the NAIVE complex product), an N-D one
  ufuncs (`simd_cmul`) — the integral's lbnd correction differs in the last bits between the two;
- **(I)** long 1-D series (64/257/1,000 coefficients) and widths around every lane count (1/3/7/8/9/45 columns), plus
  wider-than-one-block series (4,200 columns, float32 and complex128) for the kernel's block loop;
- **(J)** argument errors in NumPy's check order (order sign before the axis, constants before lbnd before scl before
  the axis, a complex scl caught at the first `c *= scl` even for an empty series);
- **(K)** Python-list series (ints, mixed, complex, bools, nested, empty, scalars);
- **(L)** the integral's n == 1 branch (`np.all(c[0] == 0)` keeps the series one coefficient long until a nonzero
  constant lands): zero, -0.0, NaN, complex and float16 zeros, N-D rows, with the result flags;
- float16's weak-int constants past its exact integers (2,100 coefficients: `2*(j+1)` rounds to nearest-even) and
  past its range (hermder's `2*j` and polyint's `j + 1` become inf) — 33,000 and 66,000 coefficients.

Three sections were added by the 2026-09-29 wholeness pass (5,880 cases), after a replay of every C# boundary kind
against NumPy found the sequence conversions wrong (reverting the fix turns 1,278 of them red):
- **(M) argument kinds** (3,480) — the C# replay turns a Python tuple into a `ValueTuple`, a list into `object[]`, a
  big Python int into `ulong`/`BigInteger` and a NumPy scalar item into a 0-d array, so these cells drive
  `UnmanagedStorage.FromSequence`'s port of `np.array`'s coercion: c as tuples, nested lists/tuples to depth 3, rows of arrays,
  float16 0-d items, `[2**64-1, 1]` (uint64) and `[2**63, -1]` (float64), empty sequences (`[]`, `()`, `[[], []]`, deep
  empties, an empty array leaf), and ragged input along every detection path (NumPy's texts, with the shape the walk
  still agreed on); scl as tuples/lists/nested columns (the `scl must be a scalar.` ndim check), ragged, and Python
  ints 2^20 / 2^200 / −2^70 / 2^64−1 / 2^1030 (inf in float32/float16, OverflowError past float64); k as tuples,
  lists of tuples, nested rows, big ints, strs (their characters) and ragged items — converted only when their order
  runs, AFTER that order's `{p}val`, so an overflowing lbnd wins; lbnd as tuples/lists/ragged/big ints, and a str
  lbnd, which fails only where NumPy evaluates at it (not for m == 0, not in the one-coefficient zero branch, not before
  an array scl's or a bad axis' own error);
- **(N) zero-size, 5-D and extreme-int series** (1,728) — shapes (3,0) (0,3) (1,0) (3,0,2) (2,0,0) at every axis with
  m 1/2 (values + flags, integrals with k), a (2,3,1,2,3) float64/complex128 series at every axis, and the extremes
  of every integer width (min, max, ±1 from them, ⅓ of them) through the converting direct load's vector lanes and
  scalar tail;
- **(O) the widened `c *= scl`** (672) — a strong scale that promotes the series runs NumPy's wider multiply loop and
  casts back: float16 products just past a float16 tie (`_pc_f16_hazards`; NumPy rounds float64 → float16 ONCE), NaN
  and inf coefficients and scales (the series' NaN wins), a float16 series' float32 loop (int16 2049, float32 0.1,
  int32 70000 — the exact float32 scale, not a float16 one) and a float32 series' float64 loop (1e300 → inf,
  2^40+1); 1-D series run the scalar tails, (3, n) series the vector lanes. Planted-bug check: 4 widened-lane mutants
  (an f64 → f32 → f16 chain in the vector and the scalar helper, a float16-rounded scale, a float32 multiply), 44–73
  red cases each.

Char rides the uint16 proxy (section A). Cells whose NumPy result is complex64 are skipped (#569). `OpRegistry.
PolySeries.cs` replays it; a flags case disposes the result it replaces (the leak gate reads an undisposed result
as an escaped buffer). Design and measurements: [numpy-polynomial.md](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/numpy-polynomial.md) (U4).

### numpy.polynomial series algebra (`polyalgebra` + `polyalgebra_parity` tiers)

`polyalgebra.jsonl` (`gen_oracle.py polyalgebra`, 28,144 cases, floor 28,100; 26,163 at delivery) gates plan unit U2: `{p}mulx`, `{p}mul`,
`{p}div` (a `tuple` kind: quo, rem), `{p}pow`, `{p}fromroots` for the six bases, and `X2poly`/`poly2X` for the five
non-power ones. It is **bit-exact, 0 excused**. Keys are module-qualified (`chebyshev.chebmul`). Arguments are NAMED
(`c`, `c1`, `c2`, `roots`, `pol`, `pow`, `maxpower`): `"a"` (the next operand) or a Python-typed spec (a weak
int/float/complex, a list, a tuple, a big int, a str, `{"kind": "none"}` for None, `{"kind": "npscalar"}` for
np.float16). A `maxpower` is a raw JSON int or `null` (NumPy's None) where the facades' `int?` parameter takes it, a
spec for any other kind — which, like a power the int / double overloads cannot take, binds the object-typed
overloads (`PolyPow` binds as C# source would).

**The split.** NumPy's power- and Chebyshev-basis products are `np.convolve`, whose `?dot` switches to OpenBLAS's
VECTOR kernel once a dot reaches ddot's 16 / sdot's 32 / zdotu's 8 terms. No managed engine reproduces that summation
order. (A complex product with infinities / NaNs used to count too — zdotu's C99 result construction was not
modelled; it is now, with CDOUBLE_dot's plain loop for a one-element kernel, so 43 such cases moved to the portable
file.) The generator therefore patches `np.convolve` while it runs a case
(`_PAConvRecorder`: operand lengths, dtype, finiteness) and routes every case with a BLAS-bound product to
`polyalgebra_parity.jsonl` (139 cases; 186 at delivery). That file is **host-pinned** exactly like `matmul_parity`
(`polyalgebra_parity.host.jsonl`, the same `MatmulParityPin`): it is replayed with the OpenBLAS backend at threads=1,
byte-exact on NumPy's own pinned scipy-openblas, and Inconclusive off the pinned host. Everything else, the scalar
regimes included, stays in the portable file. `BlasBackendDelta` replays the portable tier's six convolving ops
backend-on (`polymul`/`polypow`/`polyfromroots`, `chebmul`/`chebpow`/`chebfromroots`): 6,522 affected, 6,480
identical, 42 flips at delivery, every one byte-checked against NumPy (14 of the 42 differ only in a NaN's payload,
which no gate compares); 7,064 / 7,001 / 63 with the wholeness pass's cases — the new non-finite complex products and
the `groupa` complex convolve / correlate block, whose one-element-operand cases pin that the backend is bypassed
where NumPy's CDOUBLE_dot takes its plain loop.

The sections of `gen_polyalgebra`:
- **(A)** every dtype × length at the defaults: mulx, the conversions, pow 0–4, fromroots of 0–12 roots, and mul / div
  over every dtype PAIR (the full matrix for the power, Chebyshev and Legendre modules; a subset for the rest);
- **(B)** full-mantissa values (float64/float32/float16/complex128): the product forms and dot schedules differ only
  on such operands, and lengths straddle every scalar/vector boundary;
- **(C)** trim / special patterns (trailing zeros with a −0.0, all-zero, zeros after the first term, NaN/±inf/±0,
  a trailing NaN) on each operand and both;
- **(D)** layouts: contiguous, strided, reversed and offset views on either operand, 0-d arrays (a length-1 series),
  stride-0 broadcasts;
- **(E)** Python-typed arguments: scalars, lists, tuples, `[1, 2**63]` (uint64 / float64 coercion), `[2**64-1]`,
  nested and bool lists, on each side of mul / div; fromroots of lists, tuples, scalars, big ints, a str, 2-D and
  empty sequences;
- **(F)** errors in NumPy's check order: empty / 2-D / bool / str / ragged series on either side, the zero divisor
  (`ZeroDivisionError`, empty message, checked before the lengths), fromroots' `len()` TypeError before as_series;
- **(G)** pow and maxpower kinds: float powers (2.0 binds, 2.5 fails), −1, −0.0, NaN, ±inf, 1e300, 2^40 (a huge valid
  power passes `maxpower=16` explicitly: polypow's default None would run forever), and maxpower None / 0 / 3 / −1 / 16;
- **(H)** long series across the managed / BLAS boundary (power and Chebyshev at 15/16, 31/32, 7/8 terms and far past
  them; the recurrence bases at 20–40 terms), long mulx (257 / 1,000 terms), long conversions and divisions;
- **(I)** result flags (`"facet": "flags"`: C_CONTIGUOUS, F_CONTIGUOUS, OWNDATA): a trimseq slice is a VIEW, polydiv's
  remainder a view of its working copy;
- **(J)** fromroots' root kinds: NaN, ±inf, repeats, all −0.0, unsorted, huge, subnormal, conjugate pairs,
  lexicographic complex order. Only ONE zero per list: NumPy's SIMD sort orders +0.0/−0.0 by CPU (a unit-pinned
  `[Misaligned]`);
- **(K)** underflow and overflow in pow / mul / div / mulx / the conversions;
- **(L)** chebmulx's fused kernel through its vector stage: the special pattern at 40 / 101 terms per float dtype;
  every float16 bit pattern below 2^-12 plus the infinities, NaNs and extremes, once as c[j−1] and once as c[j+1] of
  an output; float32 / float64 subnormals. Planted-bug check: dropping the float16 grid rounding turns this
  section's 2 f16 cases red (nothing else in the corpus reaches it), a plain complex multiply 5 cases;
- **(M)** the wholeness pass (1,934 cases): every pow kind the object overload takes (bool, np.float16, str, None,
  list, tuple, complex, 0-d arrays of every kind, 1-D / 2-D / empty arrays, ints past int64) and every maxpower kind
  (float, NaN, ±inf, big int, bool, np.float16, complex, str, list, tuple, 0-d / one-element / two-element / empty
  arrays, uint64 / int8 / float16 / float32 0-d) with NumPy's texts; the comparison-dtype edges (2049 vs float16 2048
  computes, 70000 vs float16 65504 raises, 2**1100 against float / complex / bool / uint64 / int8 limits); the DEFERRED
  object / str refusal — None / str / oversized-int series checked by as_series, np.array's raggedness, div's zero
  divisor and pow's checks in NumPy's order, filtered to outcomes NumPy reaches before any object arithmetic
  (`_pa_object_land`); and complex series with infinities / NaNs through every function, one-term factors (the plain
  loop) included.

Char rides the uint16 proxy. Cells whose NumPy result is complex64 or an object array are skipped (#569).
`OpRegistry.PolyAlgebra.cs` replays both files. `{p}pow` binds NumPy's argument kinds: an in-range int → the int
overload, a float / huge int → the double one, and maxpower only when the case has it. Design and measurements:
[numpy-polynomial.md](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/numpy-polynomial.md) (U2).

### numpy.polynomial Vandermonde family (`polyvander` tier)

`polyvander.jsonl` (`gen_oracle.py polyvander`, 31,180 cases, floor 31,000; 16,612 at delivery) gates plan unit U5 —
`{p}vander`, `{p}vander2d` and `{p}vander3d` for the six bases — **bit-exact, 0 excused**. Keys are
module-qualified like `polyeval`'s (`legendre.legvander2d`). Arguments are NAMED (`x`, `y`, `z`, `deg`) with the
polyseries encoding (`_ps_enc`), decoded in that fixed order; `deg` keeps its Python KIND (an int, a bool, a 0-d array,
a float, a str, a list / tuple / ndarray container), because the kind decides `operator.index`'s answer and NumPy's
error. 846 cases record NumPy's error type and text (390 ValueError, 456 TypeError); 840 are `"facet": "flags"` cases
recording `[C_CONTIGUOUS, F_CONTIGUOUS, OWNDATA]` of the result — NumPy returns `np.moveaxis` VIEWS (OWNDATA false:
F-contiguous for 1-D points, C and F for a scalar / degree 0 / empty points, neither for N-D points), and which one
comes back is part of the contract. The sections of `gen_polyvander`:
- **(A)** every dtype × length 0–33 × degree 0–14 on a contiguous 1-D x (bool / integers / char become float64; the
  `+ 0.0` turns -0.0 into +0.0);
- **(B)** full-mantissa random values around every lane width (2 complex, 4 float64, 8 float32 / float16);
- **(C)** special values (`_pv_special`: signalling and negative-payload NaNs — quieted, payload kept — ±inf, ±0,
  subnormals, max bit patterns; complex built through view bit copies);
- **(D)** memory layouts of x (strided, reversed, offset, F and transposed N-D views, broadcast, 0-d) with values
  AND flags, N-D point shapes, and the zero-size shapes (`(0,)`, `(0, 3)`, `(2, 0, 2)`);
- **(E)** float16's Python-int constants past its exact integers (degree 2,100: `2*i - 1` rounds to nearest even) and
  past its range (degree 33,000 / 65,600: the constant becomes inf), and degree-300 recurrences at float32 / float64 /
  complex128;
- **(F)** 2-D / 3-D at every dtype × point shape × degree pair / triple, 14 MIXED dtype pairs (the stack's strong
  promotion: float32+int32 is float64, float16+int8 float16), special and full-mantissa values in every coordinate
  (the outer product is where two independently sourced NaNs meet: NumPy's multiply keeps the SECOND operand's NaN),
  point layouts per coordinate, the result flags, and Python-typed points (floats, ints, bools, complexes, lists,
  tuples, nested lists, np.float16 items, uint64-range ints, empty lists, lists of 0-d arrays) stacked by
  `np.asarray`'s coercion;
- **(G)** argument kinds and errors in NumPy's order: 54 degree kinds for the 1-D form (bool is an int, a 0-d integer
  array converts, a 0-d bool does not; floats, NaN, complex, str, None, lists and huge ints raise `deg must be an
  integer, received {format(deg,'')}` — NumPy formats a 0-d array through its scalar, a list through its items' repr);
  `deg must be non-negative`; `Maximum allowed dimension exceeded` at ≥ 2^63 - 1 rows and AllocationGuard's `array is
  too big` below it — the degree checked BEFORE x is converted (only where NumPy's check comes first: a valid huge
  degree over an object x lets NumPy compute `x + 0.0` with Python objects, which NumSharp refuses); ragged x;
  20 x kinds; 37 / 14 degree containers for the 2-D / 3-D forms (`object of type 'int' has no len()`, `len() of unsized object`,
  `Expected 2 dimensions of degrees, got 3`, str containers read per character, items checked dimension by dimension
  with the per-dimension allocation between them); and points' errors in NumPy's order (a ragged stack's inhomogeneous
  text, the empty stack's reshape error `cannot reshape array of size 0 into shape (0,newaxis)`);
- **(I)** inputs longer than one kernel block (cheb and lag carry it: 1,700–9,000 points, strided included);
- **(H)** Char: the uint16 section relabelled (600 cases);
- **(J)** the OBJECT stack of scalars (the 2026-09-30 wholeness pass, 14,568 cases, in its own pass after A–I so every
  earlier id is unchanged): a Python int past uint64 among scalar points makes `np.asarray((x, y[, z]))` an object
  array, and NumPy's per-element `+ 0.0` then hands every dimension its OWN number — `float(int)`, correctly rounded
  (`2**64 + 2**11 + 1` rounds up, `2**1024 - 2**970 - 1` down to the largest double) or CPython's OverflowError past
  the float range (the tie `2**1024 - 2**970` rounds up to it), a Python float / bool / complex, an np.float16 or a
  0-d array keeping NEP 50's dtype — so the dimensions' matrices can have different dtypes, promoted by the outer
  product's multiply. Twelve huge ints × 23 partner kinds (NaN, -0.0, complex NaN, np.float16 NaN / -0.0, 0-d float32 /
  int8 / bool / float16 / complex / uint64-max / NaN arrays, another huge int), both argument orders, three degree pairs,
  three 3-D arrangements, and the degree errors after the stack. A None / str partner is skipped (`_pv_refused`: NumPy
  raises TypeError at that element; NumSharp refuses the object stack there, as everywhere). Planted-bug check: a
  truncating int -> float conversion turns 3,132 cases red.

MemoryError texts (machine-dependent) and the str / object refusals are unit-test-pinned instead
(`Polynomial/PolynomialVanderTests.cs`; the C#-only argument kinds — typed arrays, `List<T>`, LINQ, `System.Tuple`,
`object[,]`, `Memory<T>`, `short` / `char` degrees binding the int overload, the typed-collection coercion — in
`Polynomial/PolynomialVanderArgumentKindsTests.cs`), and so are results past 32 MiB, whose product rows stream through
non-temporal stores (forced on and off at every alignment there; the corpus' matrices are all small). NaN payloads
through a complex product are tokenized (the house `simd_cmul` picks a different NaN operand than NumPy's; the value
is NaN either way). Planted-bug check at delivery: two kernel mutants turned 2,403 and 117 cases red. `OpRegistry.PolyVander.cs` replays it: a 1-D degree that is a C# long in int range
binds the int overload, every other kind the object one. Design and measurements: [numpy-polynomial.md](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/numpy-polynomial.md) (U5).

### numpy.polynomial companion matrices and roots (`polyroots` + `polyroots_parity` tiers)

`polyroots.jsonl` (`gen_oracle.py polyroots`, 8,195 cases, floor 8,150; 6,681 at delivery) gates plan unit U7 — `{p}companion` and
`{p}roots` for the six bases — **bit-exact, 0 excused**. Keys are module-qualified (`laguerre.lagcompanion`); the one
argument `c` uses the polyseries encoding (`_ps_enc`). The companion is NumPy's statements over the as_series copy (the
zero matrix, diagonals assigned through `mat.reshape(-1)[k::n+1]`, one in-place update of the last column) — `+ - * /`,
`sqrt` and `cumprod` only — so every companion case is portable; so is every `{p}roots` call that never reaches LAPACK
(a constant series' empty array in its dtype, a linear series' scalarmath root, float16's linalg TypeError and a
non-finite companion's LinAlgError). The roots that run geev go to `polyroots_parity.jsonl` (1,354 cases, floor 1,350; 1,242 at delivery),
**host-pinned** exactly like `linalg_parity` (`polyroots_parity.host.jsonl`, the same `MatmulParityPin`, threads=1).
The generator decides the split by replacing `np.linalg.eigvals` while it runs a case (`_PREigRecorder` — the polynomial
modules look it up at call time): geev ran exactly when eigvals received a finite float32 / float64 / complex128 matrix.
The sections of `gen_polyroots`:
- **(A)** every dtype × length 1–13 (the power, Chebyshev and Legendre modules over all 13 dtypes, a subset for the
  rest; bool is as_series' no-common-type ValueError, integers / char compute in float64);
- **(B)** full-mantissa values, and the same series with a 1000× smaller leading coefficient (float16's quotient
  overflows to inf, so its roots are the LinAlgError);
- **(C)** trim / special patterns (trailing zeros with a −0.0, all-zero, zeros after the first term, NaN / ±inf / ±0, a
  trailing NaN — never trimmed);
- **(D)** layouts: strided, reversed, offset views, a 0-d array (a one-term series) and a stride-0 broadcast;
- **(E)** Python-typed series (scalars, lists, tuples, uint64-range ints, np.float16 items, empty tuples) and the OBJECT
  series NumPy refuses before it computes with Python objects (`_pa_object_land` filters the rest): the length check
  runs on the TRIMMED object array, so `[None, 0]` and `[2**70, 0]` are companion's ValueError; a str series is
  as_series' no-common-type ValueError;
- **(F)** errors in NumPy's order (empty, 2-D, bool, str, ragged, nested-empty, a float16 NaN / inf reaching eigvals'
  finiteness check before its dtype check);
- **(G)** roots of known polynomials built by `{p}fromroots` (distinct, repeated, clustered, wide, Wilkinson's 10,
  conjugate pairs, lexicographic complex ties) and float32 series with complex roots — NumPy's complex64, which the
  replay compares by VALUE up-cast (`np.linalg.eigvals` rounds a float32 operand's complex result to float32
  components, exactly);
- **(H)** result flags (`"facet": "flags"`): the companion is a fresh C-contiguous owning matrix; a float64 series' real
  roots are a strided VIEW of eigvals' complex result (OWNDATA false), a float32 series' a fresh cast;
- **(I)** long series (companion of 40 / 65 terms, roots of 25 / 51 terms);
- **(J)** the linear roots' scalarmath over every special-value pair (float64 / float32 / float16, and complex);
- **(K)** the wholeness pass (its own pass, so A–J ids hold): two-term OBJECT series NumPy still computes — a Python
  int past uint64 makes as_series' copy an object array whose items keep their kinds (Python numbers, NumPy scalars,
  0-d ARRAYS), and the linear statement runs on the items (CPython / scalarmath / ufunc) into a NUMERIC array;
  trailing 0-d zeros are trimmed (`item != 0`); CPython's int/int OverflowError is kept, object results and
  object-arithmetic TypeErrors are filtered (`_pa_object_land`) — plus edge numeric series (±inf / NaN leading or
  interior terms, tiny / huge leading terms, subnormals, signed-zero trims, int64 / uint64 / int8 extremes, complex
  non-finite components): 1,142 portable + 112 host-pinned cases;
- **(L)** object series of THREE or more terms (its own pass after K): NumPy computes the object companion matrix, so
  `{p}companion`'s result is an object array (filtered) and `{p}roots` raises eigvals' `ufunc 'isfinite' not supported`
  TypeError before LAPACK — unless the last-column arithmetic raises first, a Python int too large for a float:
  `integer division result too large for a float` when divided by a Python int (the divisor `c[-1]` is CAST to the
  object dtype first, so a 0-d integer divisor is one there) or `int too large to convert to float` when it meets
  anything else (herm / herme multiply by their float64 helper first). 372 cases, `obj3_object_land`-filtered.
Char is the uint16 weave in both files. A result whose sorted order is not fixed by its values — two elements equal by
value but different in bits (+0.0 / −0.0) — is skipped: NumPy's SIMD sort orders such ties by CPU (none occurred in
the 7,923 generated cases). Unit tests (`Polynomial/PolynomialRootsTests.cs`) pin what the corpus cannot: the object
roots NumPy answers with an object array (`[Misaligned]`), the object series' C# spellings (BigInteger, Half, 0-d
arrays), decimal, the backend-missing path, real roots surviving a later call (the reinterpreting-alias
use-after-free, `ArcLifecycleTests.ReinterpretingAlias_*`), both write-once allocation paths and the ramp kernel. Design and measurements: [numpy-polynomial.md](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/numpy-polynomial.md) (U7).

### numpy.polynomial printing helpers (`polyprint` tier) — 2026-10-18

`polyprint.jsonl` (`gen_oracle.py polyprint`, 6,797 cases, floor 6,500) gates plan unit U11's two functions —
`polyutils.format_float` and `set_default_printstyle` — **exact, 0 excused** (valueclass `polyprint`, error cases
`error`; `MisalignedRegistry` returns null for both op keys). Text results (`"kind": "text"`, error cases too, so
`OpRegistry.Invoke` routes them to `ApplyText`):
- **format_float** (`polyutils.format_float`, 6,768 cases): x through the polyseries encoding plus `npscalar` float32
  (a C# float — np.float32 in the float formatters: `OpRegistry.PolySeries.cs` `PolyArgs`): Python floats, np.float32 and
  np.float16 scalars over the scientific thresholds and their neighbours, specials, carries, random and log-random
  values, under 18 print-option sets (precision 0-20, every floatmode, sign '+' / ' ', nanstr / infstr, suppress) with
  parens drawn per case; Python ints / bools / complexes / strs / None / lists / tuples / np.uint16 and ndarrays of 0 to
  2 dimensions (`str(x)`, which follows the print options for an array) under 10 option sets; and precision 20000 (a
  unique cut is free; fixed mode overflows NumPy's buffer: RuntimeError in positional notation, a 16387-character text
  in scientific notation). The registry runs each case inside `np.printoptions(**opts)`.
- **set_default_printstyle** (29 cases, a bare op key with its own `coverage/oracle_map.json` entry): the two accepted
  texts, near misses, Python numbers / None / lists / tuples, NumPy scalars and arrays (the truth value of their
  comparison with a str). The recorded result is the class flag after the call (`"True"` / `"False"`); the generator
  resets `ABCPolyBase._use_unicode` after every case and the registry restores `NDPolyPrinting.UseUnicode`.
Not recorded: a text array as the style and bytes (no operand text dtype / bytes spec: unit-tested in
`Polynomial/PolynomialPrintingTests.cs`).

### einsum (`einsum` tier)

`einsum.jsonl` (`gen_oracle.py einsum`) gates `np.einsum` + `np.einsum_path`. **einsum** is byte-exact vs
NumPy for INTEGER/complex-integer contractions (order-independent) and for SMALL-EXACT float contractions
(short exact sums), plus the whole VIEW path (transpose/diagonal/no-sum/copy) — probed across
matmul/transpose/diag/trace/row-sum/col-sum/full-sum/dot/outer/hadamard/frobenius/batched. **Operands are
NONZERO on purpose:** a signed zero diverges in the outer/hadamard einsums (NumPy's `sop` accumulator, seeded
`+0.0`, absorbs a `-x*0 = -0.0` term into `+0.0` while NumSharp's element-wise multiply keeps the raw
`-0.0`), so zero operands are avoided — signed-zero and larger-float-contraction handling are out of scope
(the latter routes through matmul; NumPy's default einsum uses its own C iterator, so it is NOT byte-exact
and stays small-exact here). **einsum_path** returns the contraction planner's info STRING (`text` kind); it
is shape-derived (operand values irrelevant) and byte-identical to NumPy for non-ellipsis subscripts (the
ellipsis placeholder letters are NumPy's one hash-randomised divergence and are avoided).

### cross / cov / corrcoef (in the `products` tier)

The `products` tier gained the lone product-family gap and the covariance pair (2026-08-21). **`cross`** is
multiply-subtract (`a1*b2 - a2*b1`, …) with NO reduction, so it is bit-exact for float64/float32/complex128/
int64 at every value and layout (int32-and-narrower widen to int64 in NumPy 2.x's cross — a dtype divergence
left out). **`cov`/`corrcoef`** are normalized dot products, byte-exact for the SMALL observation counts
here (the dot is an exact short float sum) across rowvar/bias/ddof/y/complex/int-widen; the WEIGHTED cov path
(`fweights`/`aweights`) rounds 1 ULP off in the `fact` normalisation (measured) and is left to cov's
tolerance battle-tests.

### np.clip with Python-int bounds (`clip_pyint` tier)

`clip_pyint.jsonl` (`gen_oracle.py clip_pyint`, 4,170 cases, floor 3,900; 2026-10-03) gates the half of
np.clip that `stat.jsonl` never reached. stat's clip bounds are 0-d arrays of the operand's own dtype,
always in range, so `np.clip(uint8, 0, 256)` returned `[0 0 0 0]` (256 wrapped to 0) while the gate stayed
green. Here the bounds are Python ints. They ride as PARAMS, and the replay passes each one as the C#
literal of that value (`PyIntLiteral`: int, uint, long, then ulong). The tier covers:
- `numpy/_core/_methods.py::_clip`'s drop rule: on an integer array, a bound at or past `iinfo` is ignored;
- NEP 50 packing: a kept bound that does not fit raises OverflowError, even on an empty array;
- the routing: no bound left → `positive`, one → `minimum`/`maximum`, two → `clip`. The routed name appears in
  every `dtype=` input-cast and `out=` output-cast error;
- `dtype=` (the drop uses the input's range, the packing the loop's);
- `out=` of a same_kind-reachable other dtype, which is legal;
- NumPy's error order.

The matrix is the 8 integer dtypes × ~28 bound pairs at, inside and past the limits × 12 layouts, plus
dtype=/out= rows on 5 layouts, Char (the uint16 proxy), and bool/float/complex arrays. **Bit-exact, 0
excused, and held strict.** `clip_pyint` is listed in `ByteExactArithmeticUnaryOps` (its one operand made
it look like a unary op, and the blanket unary ~ULP excuse hid 4 real signed-zero divergences) and is
excluded from K7 (its 0-d operand is the clipped array, not a weak scalar).

**Portable by construction.** Past ±2³¹, NumPy's OverflowError text depends on the platform's C `long`.
Windows says "Python int too large to convert to C long" / "int too big to convert"; Linux and macOS say
"Python integer … out of bounds for …". The generator therefore keeps a raising case only when its value
lies inside ±2³¹, or for a uint64 negative (64-bit on both). It skips 150 platform-dependent cases, and the
whole tier regenerates byte-identically under WSL's Linux NumPy 2.4.2. The LP64 texts past ±2³¹ are pinned
by `test/NumSharp.Tests/Math/np.clip.PythonIntBounds.Test.cs`.

**Signed zeros.** The tier surfaced NumPy's CONST fast path (clip.cpp `_npy_clip_const_minmax_`). Two
scalar float32/float64 bounds run `x < lo ? lo : x; x > hi ? hi : x`, which keeps the element on a tie, so
`np.clip(-0.0, 0, 1)` is -0.0. Array bounds run the general `MIN(MAX(x, lo), hi)`, which takes the bound
(+0.0). The clip kernel now reproduces the split (`DirectILKernelGenerator.UsesConstSelect`). That is also
why `out_clip` left K13 (see the 2026-09-18 note above). NumPy also takes the const path for ARRAY bounds
that are constant along its inner loop (a size-1 bound broadcast over n ≥ 2 elements); that decision is ported
and gated by the `clip_ufunc` tier below.

### np.clip as a ufunc (`clip_ufunc` tier)

`clip_ufunc.jsonl` (`gen_oracle.py clip_ufunc`, 2,302 cases, floor 2,100; 2026-10-03) gates np.clip as the
ufunc call NumPy routes it to (`um.clip`, or `minimum` / `maximum` / `positive` after `_methods._clip`). The
earlier tiers only clip an array by scalar bounds of its own shape. Sections:
- **A** — ARRAY bounds of other shapes (a row, a column, a `(1,1)` unit, a full F-ordered one; of the array's
  dtype or a wider one) over 9 layouts, and the result's layout;
- **B** — `out=` that the inputs broadcast up into, of another same_kind dtype, in any layout; a read-only
  out and one that would have to stretch are refused;
- **C** — `where=` (out's prior contents kept at the mask's False positions; a non-bool mask refused);
- **D** — an out overlapping an input (COPY_IF_OVERLAP), also under a mask;
- **E** — the CONST-vs-general float loop NumPy picks per call (float32 / float64): the element is -0.0 and the
  bound the opposite zero, so every result element's sign says which loop ran — trivial-loop calls, NpyIter's
  buffering decision, one-element calls off the trivial loop;
- **F** — the error texts: the iterator's two broadcast errors and fromnumeric.clip's keyword rule.

Every case is a TUPLE: slot 0 the returned array, slot 1 (with out=) the WHOLE base buffer behind out after
the call, so a write outside the view or into a masked-off slot fails. Arguments are a param grammar
(`OpRegistry.ClipUfunc.cs`): an operand, a VIEW of an operand (several arguments can alias one buffer — the
overlap cases), or a Python scalar. NumPy's error texts end the broadcast message with a space;
`CheckError` now trims BOTH sides before comparing (it trimmed only NumSharp's). Char rides the uint16
proxy without sections E/F (`extras=False`, which do not vary with the dtype). `clip_ufunc` is listed in
`ByteExactArithmeticUnaryOps` and excluded from K7 like `clip_pyint`. **Bit-exact.** The two cases the registry's
NEP 50 weak-scalar rule once excused (a 0-d array operand NumPy promotes as an array and NumSharp read as a Python
scalar) match since 2026-11-03 (parity QA-05: only a C# literal is weak).

The tier found, and the work fixed: no broadcasting of bounds / out / where (a larger bound raised), no
`where=` on np.clip at all, wrong answers for an out overlapping an input, the const loop's NaN-bound fill
using .NET's NaN bits, calls NumPy runs on its const loop (array bounds constant along the inner loop,
one-element calls off the trivial loop) running on the general one, and — library-wide — the ufunc
out=/where= routes writing heap garbage into the masked-off positions of an out that overlaps an input
(the masked out must be READWRITE, NumPy's rule).

### The reductions' keyword surface (`reduce_kwargs` tier)

`reduce_kwargs.jsonl` (`gen_oracle.py reduce_kwargs`, 4,752 cases, floor 4,500; 2026-10-05; plan
[api-parameter-parity.md](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/api-parameter-parity.md)) calls each reduction through its NumPy-shaped overload with the keywords
NumPy's `ufunc.reduce` takes. `REDUCE_KWARGS_FNS` in the generator lists the functions whose overload exists; it
starts with `np.all` / `np.any` (plan item A1) and grows with each plan item. Sections, per function and dtype
(bool, int8, uint8, int32, int64, float16, float32, float64, complex128 — the value pools' NaN / ±0 / inf exercise the
truth value):
- **A** — `where=` in every broadcast form (full C and F masks, a row, a column, 0-d True / False arrays, Python
  bools) x axis (None, 0, -1, a tuple) x keepdims, over C / F / strided / transposed / reversed inputs, and a 3-D
  input with a middle axis and a non-adjacent tuple;
- **B** — `out=` of another dtype (bool, int8, float64, complex128) and layout (C, a strided view of a larger base,
  F), keepdims-shaped, with and without a mask;
- **C** — NumPy's reduce-prologue errors and their ORDER: a read-only out first (it is checked while the arguments
  are parsed), then a non-bool mask (`Cannot cast array data|scalar from dtype(...)`), the axis, a repeated axis,
  out's rank (`...has the wrong number of dimensions...`), then the reduction iterator's shape checks — the
  remapped-shapes broadcast text, `input operand has more dimensions than allowed by the axis remapping`,
  `non-broadcastable operand with shape ... doesn't match the broadcast shape ...` (the input is never stretched),
  `operand was set up as a reduction along axis ...` and `output operand requires a reduction along dimension ...`;
- **Z / E** — a 0-d input (axis 0 and -1 mean "no axis") and an empty one.

Every value case is a TUPLE: the returned array, then (with out=) the whole base buffer behind out and a 0-d bool
that is true when out itself was returned. Arguments use the `clip_ufunc` spec grammar
(`OpRegistry.ReduceKwargs.cs`). Zero excuses: `reduce_kwargs` is in `ByteExactArithmeticUnaryOps`. The checks are one
port of NumPy's `PyUFunc_GenericReduction` / `PyUFunc_ReduceWrapper` / `npyiter_fill_axisdata`
(`ReductionArguments.cs`), which each later reduction reuses. Against the code before that port, 432 of the 4,752
cases diverge (np.all / np.any accepted a non-bool mask, stretched the input, and raised generic texts).

### The max / min family with NumPy's keywords (`minmax_kwargs` tier) — 2026-10-05

`minmax_kwargs.jsonl` (`gen_oracle.py minmax_kwargs`, 35,847 cases, floor 35,000; plan
[api-parameter-parity.md](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/api-parameter-parity.md) A4) calls `np.max` / `np.min` / `np.amax` / `np.amin` / `np.nanmax` / `np.nanmin` /
`ndarray.max` / `ndarray.min` (`params.fn`) through their NumPy-shaped overloads. Each is a ufunc reduction
(`np.maximum.reduce`, `np.minimum.reduce`, `np.fmax.reduce` / `np.fmin.reduce` for an ndarray's nanmax / nanmin), so
the keywords are `PyUFunc_ReduceWrapper`'s: the reduce prologue (the `reduce_kwargs` rules); the loop dtype
`promote_types(out, a)`; `initial=` packed into it by `PyArray_Pack`; no identity without it; then ONE buffered NpyIter
whose inner-loop calls decide the float bits and whose fills round-trip a cast out through its own dtype. Sections:
- **A** — every catalog layout × axis × keepdims × {initial, initial + where, out, out + initial + where}, four
  functions;
- **M** — the mask forms (a row, a column, an F mask, a leading-axis mask, 0-d, Python bools) and the no-identity
  errors;
- **O** — out= of every dtype pairing (the loop is the promotion) in C / strided / F / reversed layouts;
- **V / V2** — the float bits: ±0 ties and NaN payloads under where= runs, strides and SIMD-width boundaries, 2-D
  slabs in C / F / transposed layouts;
- **F** — `np.setbufsize(16 / 32)` fills and a narrowing out past 8,192 elements (the round trip at every fill:
  `np.max(int16 [300 at index 100, 100, ...], out=int8)` is 100, the first fill leaves `int8(300) = 44`);
- **P** — initial= of every kind (Python ints past every range, floats, NaN payloads, complex, np.float16 and np.uint16
  scalars, str, sequences, 0-d arrays) into every loop dtype;
- **E / X / L** — NumPy's errors in NumPy's order; an out overlapping the input; the aliases;
- **K** — the fresh result's layout (`npyiter_new_temp_array`; `params.facet == "strides"` records it);
- **R** — 3,000 seeded random combinations (permuted / reversed / stepped / offset / broadcast inputs up to 4-D, masks
  of every broadcast form, outs of every dtype and layout, small buffers);
- **W** — arrays sized for NumSharp's wide paths, which smaller arrays leave to scalar tails: complex128 past a
  1024-element block, several input rows folded per call (with zeros of both signs and NaNs of distinct payloads in
  consecutive rows, so the row order shows), masked float runs of every length and the tie of a run's lanes with the
  running value, and a broadcast input spread along a non-reduced axis (from 16,384 elements).

Every value case is a TUPLE: the returned array, then (with out=) the whole base buffer behind out and a 0-d bool that
is true when out itself was returned. `initial=` specs spell every kind a C# caller can pass (`OpRegistry.MinMaxKwargs.cs`).
NaN payloads compare raw (`params.nan_bits`). Python ints past ±2³¹ convert through the platform C long, so NumPy's
OverflowError text differs between Windows and Linux; those cases are dropped (282 + 42) and the LP64 texts are pinned by
unit tests against Linux NumPy. Char rides the uint16 proxy. **Bit-exact, 0 excused:** `minmax_kwargs` is in the strict
list. 24 planted bugs (buffer reuse, run cuts, first visit, the buffer cap, the C-wins axis rule, the initial
conversion, and the wide paths) each turn 1–558 cases red.

### F-ordered broadcast pairs (`pp_fbcast_*` in the binary tiers) — 2026-10-05

The elementwise binary tiers (`binary_arith`, `binary_divmod_power`, `comparison`, `bitwise`, `gcd` and the binary
sections of `logic`) replay four pair layouts beyond `PAIR_LAYOUTS`: two F-ordered operands where one BROADCASTS —
`(2,3,4)` F with `(2,1,4)` F (middle axis), `(1,3,4)` F (the F-innermost first axis), `(2,3,1)` F (the last axis), and
the middle case with the broadcast operand on the left (`layout_catalog.py` `FBCAST_PAIR_LAYOUTS`, plan
[api-parameter-parity.md](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/api-parameter-parity.md) item X3). They live in their own registry, `BINARY_LAYOUT_NAMES` appends them
after `PAIR_LAYOUTS`, so every existing case keeps its id and bytes and the iterator / evaluate / dtype-text tiers that
iterate `PAIR_LAYOUTS` are unchanged. 3,074 cases. The direct binary route used to allocate such a result in F order
(each operand is strictly F by its own flags) and write it in C order over dims the broadcast axis kept from
coalescing: 388 of these cases diverge on the code before the fix (add / subtract / multiply / divide, maximum /
minimum / fmax / fmin, the bitwise ops; every SIMD dtype under the small-broadcast cutoff, float16 at any size).

### np.random byte-parity (`random_parity` tiers)

The documented claim — MT19937 with 1-to-1 seed/state parity, "byte-identical sequences" — was
guarded only by STATISTICAL tests (`normal` asserts the mean within 0.01, which a completely
different generator would pass). These tiers pin the actual seeded streams: seed → draw → compare
raw bytes, including `draws: 2` cases that pin stream ADVANCEMENT. Two files because CI replays on
three OSes:

- **`random_parity.jsonl`** (38) — the PORTABLE subset: pure MT19937 bit manipulation +
  exactly-rounded arithmetic (uniform/rand/random_sample/randint/permutation/shuffle/choice incl.
  weighted `p`). Hard-gated everywhere. **All bit-exact.**
- **`random_parity_host.jsonl`** (108) — every transform/rejection sampler consuming libm (gauss
  polar log/sqrt, exponential inversion, gamma/poisson rejection loops, where a 1-ulp libm
  difference flips an accept/reject decision and shifts the whole stream). NumPy calls the CRT and
  NumSharp calls `Math.*` — the same CRT on Windows, glibc elsewhere — so the corpus is
  win-amd64-authored: hard on Windows, Inconclusive elsewhere (the matmul_parity pattern).
  96 bit-exact + 12 under the R1 ≤8-ULP envelope (chisquare/wald/noncentral_f/dirichlet —
  arithmetic-ordering noise on an IDENTICAL stream).

**Findings on arrival — the 1-to-1 claim does NOT hold for 8 samplers** (carved + pinned under
`OpenBugsRandom.RandomParity_*`): gamma(shape<1 via the two-arg API — while `standard_gamma`(any
shape) and gamma(shape≥1, any scale) match byte-for-byte), f, pareto, standard_cauchy, binomial
(both internal algorithms), negative_binomial, multinomial, multivariate_normal. Also documented:
legacy RandomState's int outputs are C-long (int32 on win-amd64, int64 on Linux) while NumSharp
fixes int64 — the corpus records those streams WIDENED to int64 so the VALUES stay hard-gated
(randint and plain `choice` are the exceptions: NumSharp returns int32 there, matching win-amd64;
`choice` WITH `p` returns int64 — an internal inconsistency noted in the generator).

### The random-API oracle (`random_api` tiers)

Plan and state: [random-oracle-coverage.md](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/random-oracle-coverage.md). The `random_parity` tiers above pin streams through a
hand-written dispatch (one C# call per NumPy call pattern); this family covers the WHOLE random world by exact
overload: every public member of `NumPyRandom`, `NumPyRandom.State`, `NativeRandomState`, `Generator`, `BitGenerator`,
the five engines (`MT19937`, `PCG64`, `PCG64DXSM`, `Philox`, `SFC64`) and their `State` classes, `SeedSequence`,
`SeedlessSeedSequence` and the two seed-sequence interfaces — 547 members in `test/oracle/random_surface.json` (439 at
the plan's P7; the wholeness pass added the 50 `np.random.<Class>(...)` factories and the `NDArray`/`BigInteger` bounds
of `integers` and `randint`), which the G1 gate keeps equal to reflection. `SeedSequence.GenerateState`, `GenerateState64`
and `DEFAULT_POOL_SIZE` are NumSharp's own: `generate_state` as managed words (`NumSharpOnlyMembers`), recorded from it.

- **Signature-addressed cases.** Each case names the canonical C# signature it exercises (`params.sig`); the harness
  (`RandomApi/RandomApiHarness.cs`) resolves it by reflection and invokes exactly that member — an omitted optional
  argument gets the declared default, as a compiled call would, while NumPy is called without it, so a default that
  differs from NumPy's is a divergence. `params.member` (`<Owner>.<member>`) is the coverage join's key.
- **Call shapes are not the replay's job.** Because the harness reflects, it proves what each overload DOES, never that
  NumPy's call spelled verbatim in C# compiles and binds that overload. The wholeness pass (plan §9) compiled 1,793
  NumPy spellings against NumPy 2.4.2 and fixed what did not bind: the size-only call of nine legacy samplers, the
  `np.random.<Class>(...)` spellings, a bare `null` seed, `size: default` against the size shims (it bound
  `multivariate_normal`'s `long` shim: size 0, silently), plus a typed null seed ARRAY that seeded the empty list — hidden
  here because entropy cases mask the state on both sides. `RandomSampling/RandomApiWholeness.Test.cs` pins each: a
  compile-time proof of the NumPy spelling, then NumPy's values. Add a pin there when a new overload could change what
  an existing NumPy spelling binds.
- **Receivers.** Legacy members run on the legacy-seeded MT19937 and on `RandomState(ENGINE(seed))` for every engine;
  `Generator` members on `Generator(ENGINE(seed))` for every engine; bit-generator members on every engine; state
  objects, seed sequences and constructors on their own receivers. Primings (`u32` buffered half, `gauss` cached
  Gaussian, `raw3` raw words) and repeated calls reach the non-trivial stream states.
- **Observations** (`RandomApi/RandomApiObservation.cs`, mirror of `obs` in the generator): arrays by dtype, shape and
  bytes; Python scalars by value; engines, Generators and RandomStates by type and canonical state text (plus the seed
  sequence); seed sequences by pool hash and repr. Every answered case on a stateful receiver ALSO records the
  receiver's full state after the call, so over- and under-drawing is caught, not only wrong values. OS-entropy words
  are masked identically on both sides.
- **Tiers.** `random_api.jsonl` (portable, 9,479), `random_api_host.jsonl` (samplers consuming libm, win-amd64
  authored, 14,122), `random_api_mvn.jsonl` (`multivariate_normal`, byte-exact only through NumPy's own
  scipy-openblas at one thread, 444) and `random_api_lp64.jsonl` (answers that depend on C long being 64-bit, from
  Linux NumPy through the generator's WSL sub-run, 222; hard-gated on x64 Windows and Linux). 10 fixed seeds; committed
  floors in `FuzzCorpusTests.RandomApi.RandomApiMinCases`. A case moves to the LP64 tier when Linux's answer leaves
  int32, when the platforms disagree on raising, or when a PORTABLE case's value differs between them (no libm is
  involved there, so the difference is the C long: `randint`'s float bounds in a non-C layout take the 64-bit
  element-wise conversion on Linux only); a Windows row is dropped when Linux NumPy raised at an earlier receiver of the
  same signature and variant.
- **Gates** (`RandomApi/RandomApiCoverageTests.cs`, corpus-only): G2 every overload has a case or a reasoned
  exemption; G3 every parameter omitted and non-default, every required one two values, every nullable one null and
  non-null, `params` arrays 0 and 2+ elements, every enumerated value NumPy accepts plus one it rejects, and NumPy's
  parameter NAMES in NumPy's order (against `test/oracle/random_numpy_signatures.json`); G4 every engine; G5 all ten
  seeds per receiver engine; G6 the post-call state on every stateful case. All exemption tables are self-retiring.
- **Soak.** `fuzz-soak.yml`'s `random-api-lp64` (Linux NumPy's LP64 rows) + `random-api-soak` (windows-latest:
  generation with `--lp64-rows`, replay on net10.0 and net8.0 through `RandomApiSoak`) regenerate every family under
  10 fresh seeds every night.
- **Intended divergences** (`RandomApi/RandomApiDivergences.cs`, each keyed on a condition and printed per replay):
  `Generator.pareto`/`power` within the in-band `expm1` ULP bound; `get_state()`'s tuple overload refusing a
  non-MT19937 engine (NumPy warns and returns the dict — the dict overload is that); MT19937 positions outside
  `[0, 624]` and a negative Philox `buffer_pos` refused where NumPy stores them and then reads outside the array; a
  string / nested / ndarray `spawn_key` stored as its flattened ints (identical pool; only the repr line differs).

Regenerate: `python test/oracle/gen_random_oracle.py` (the pinned NumPy, 2.5.4; WSL with Linux NumPy at `~/np254/bin/python` for
the LP64 tier), then rebuild. After a surface change: `NUMSHARP_WRITE_RANDOM_SURFACE=1` on the G1 test first. When the
member set changes, `python test/oracle/random_api_oracle_map.py` rebuilds the `random_api` key of
`coverage/oracle_map.json` (the strict coverage join) from the corpus and the coverage catalog.

### Decimal (independent oracle — no NumPy analog)

`Decimal` rides an **independent C# oracle** (`gen_decimal_oracle.cs`, naive scalar `System.Decimal`;
`std` is oracled by an independent Newton decimal sqrt, NOT NumSharp's `DecimalMath`) across
unary / binary / reduce (flat + **axis×keepdims** + **empty**) / scan / power (int exponents
**−2…3**) / var / std / matmul / astype (decimal↔int·float·**bool·int16·uint64**) / stat (clip +
median/ptp/percentile/quantile) / where / sort / manip × 13 single + 9 pair layouts — **1,009 cases
across 17 tiers (2026-10-05), all green** except the 24 registry-excused cells (11 result-dtype in
`decimal_reduce` + 13 std-last-digit in `decimal_varstd`, both in Table 1). Since 2026-10-05 (plan
[api-parameter-parity.md](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/api-parameter-parity.md) A2) var / std reference NumPy's `_var` in exact decimal: the mean and the
squared deviations are each summed sequentially in the memory order NumPy's sum walks (a dense operand in ADDRESS
order, anything else in logical order; per output along an axis), then divided by `n - ddof`. A 28-digit decimal
sum can round differently in another order (`f_contiguous_2d` did, in the last digit). The axis cases used to
replicate the old kernel's double intermediate (15 digits); the tier also gained one-element and `ddof` 1 / 2
cases (34 → 50). The one decimal-adjacent finding of the
remediation: `DecimalMath.Pow` matches the exact reciprocal-of-product oracle for negative integer
exponents by value — zero divergence.
