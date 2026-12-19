# DefaultEngine SIMD audit

**19 December 2026 · journey5 · audit complete, correctness fixes integrated.** The [performance plan](default-engine-performance.md) tracks subsequent work. The branch started at `6347e776`. The managed default engine keeps its existing width selection.

The [independent confirmation](simd-confirmation.md) repeats the screens at the integrated revision, measures C-order copying as a control, and checks warm-up effects. The original grid is a snapshot of one execution order. The earlier 133× example referred to Boolean argmax. Boolean argmin reached 150.40× in the original controls.

**Keep AVX2 paths available on AVX-512 machines.** On worker2, preferring 512 bits helped dense float32 transcendental loops. It also bypassed several loops compiled specifically for 256 bits. In 561 ranked grid cases a 256-bit call disappeared and no vector operation was observed in its place. The median default time divided by 512-preferred time was **0.29×** in that subset. Across all 27,884 ranked grid cases it was **0.90×**.

## Evidence

* [Public surface](simd-surface.csv) lists declared public methods grouped by declaring type and name, overload counts, direct call sites per framework and entry coverage. The [runner](../../benchmark/layout/simd/README.md) explains the build and distinguishes coverage diagnostics from correctness checks.
* [Operation × dtype × layout grid](simd-grid.csv) has one row per operation variant and dtype. Read each path string left to right in the order of the layout table below. `1`, `2`, `4`, `8` mark the widest observed computational vector API in units of 64 bits. `M` indicates vector transfers alone, `F` a selected scalar math call without a vector call, `-` neither, `E` exceptions in both, `!` a parity difference, `U` unsupported setup and `?` a diagnostic result change. A single call can include multiple widths, helpers and scalar tails.
* [Single-core measurements](simd-timings.csv) include per-call microseconds, clean round counts, best-time ratios and ratios of median times. `ratio` is NumPy/default, `gain` hardware-off/default, `wide_gain` default/512-preferred and `revision_gain` old/new at default settings. Above 1 favors the denominator. Grid CSV ratios are medians over ranked layouts. Empty ratios have no ranked sample.
* The local evidence is under `outputs/simd-audit/` in the journey5 checkout. `final-details.csv` is the full worker2 ledger. `final8-details.csv` and `final10-details.csv` cover Windows. `differences.csv` records the bit checks. `simd-evidence.zip` contains raw timings, logs, per-case signatures, monitor data, disassembly, public entry traces, IDs and a checksum manifest. Large outputs stay outside git.

## What was covered

The assembly scan covers **8,547 public overloads** across 427 types on each target, including public operators. It excludes constructors, accessors and event add/remove methods. The .NET 10 assembly had 5,569 direct computational vector sites, 2,252 transfers, 276 selected scalar math calls and 9 scalar intrinsics. The corresponding .NET 8 counts were 5,524, 2,234, 276 and 9. The tracer also hooked 956 and 961 IL-emission sites respectively. A wrapper can delegate its work, so a zero direct count cannot establish that a method runs scalar.

The unit suite and an additional diagnostic dispatch of ordinary oracle cases on Windows .NET 10 reached 5,284 distinct overloads in 3,336 of 5,023 type/name groups. For the top-level `np` type that is 710 of 815 overloads and **396 of 398 names**. The unobserved names are `asscalar` and `issubsctype`, both absent from NumPy 2.5.4. The diagnostic saw 838,565 corpus records and completed 588,904 calls across 1,226 registry names. It omitted incompatible and expected-error records and excluded 16,399 unsupported dispatches and 3,398 missing-backend calls. The ordinary oracle suite ran separately.

The detailed numerical grid has 199 variants of 176 operation names including 160 top-level `np` names, 14 Fourier methods and two NDArray methods. It exercises every [kernel operation](../../src/NumSharp.Core/Backends/Kernels/KernelOp.cs) in the 26 binary, 49 unary, 20 reduction and 6 comparison entries. The full grid is 199 × 15 × 13 = **38,805** cases, each with 33 × 257 logical elements. A second set adds 21,260 cases.

| Additional profile | Cases | Scope |
|---|---:|---|
| Boundaries | 12,960 | Scalars, empty and singleton shapes, 3-D permutations and paired negative/positive strides |
| Mixed types | 2,700 | All 225 ordered dtype pairs for add, multiply, equality and casting, each with C, step and row broadcast input |
| Special values | 1,792 | Half, Single, Double and Complex, including ±0, infinities, NaNs, extrema, tiny and subnormal inputs |
| Tails | 1,350 | Lengths one below, at and above 8, 16, 32, 64 and 128 |
| Destinations | 810 | Supplied, masked, stepped and read-only outputs, alias/overlap and keepdims |
| Right operand | 600 | Scalar, row, column and outer broadcasting |
| Repeated 16-byte blocks | 513 | C, reverse and step. Counts 2, 3, 4, 5, 7, 8, 9, 16 and 17 |
| Large | 315 | 389 × 257 on 21 operations per dtype |
| Additional layouts | 220 | 120 unaligned read-only cases and 100 rejected non-native views |

The audit samples the listed states. It does not exhaust every shape, flag combination, overload, user-defined engine or hardware architecture. The grid covers all 15 numerical engine types. Text, random, polynomial, I/O and other APIs outside the grid appear in the assembly and entry census. The measurements are for x64, single-threaded managed kernels. Neither ARM hardware nor a separately installed BLAS package was timed.

## Worker2 coverage and timing

The grid accepted 36,616 results, including proxies. In **15,028** of them the call executed a computational vector API. Of the ranked grid rows, 12,794 reached a 256-bit API as their widest operation. Their median hardware-off/default ratio was 2.69×. The 12,670 with no recognized call had a median of 1.01×. These are measurements of different workloads. A fast path can use a lookup, reuse an input or return a view with no vector API.

The following counts include all accepted checks. Timing medians exclude proxies, sub-microsecond rows and extreme ratios. Char uses uint16 as a value reference. Decimal is constructed in Decimal storage, checked for native byte changes and exported through float64 for the NumPy comparison. Neither proxy proves native NumPy dtype equivalence.

| Input | Accepted | Vector call | Ranked | NPY/NS | HW off/default |
|---|---:|---:|---:|---:|---:|
| bool | 2,444 | 794 | 1,950 | 1.11× | 1.04× |
| int8 | 2,574 | 995 | 2,056 | 1.20× | 1.07× |
| uint8 | 2,574 | 944 | 2,045 | 1.18× | 1.07× |
| int16 | 2,574 | 1,111 | 2,256 | 1.20× | 1.12× |
| uint16 | 2,574 | 1,048 | 2,257 | 1.18× | 1.11× |
| int32 | 2,587 | 1,255 | 2,308 | 1.38× | 1.20× |
| uint32 | 2,587 | 1,219 | 2,303 | 1.39× | 1.18× |
| int64 | 2,587 | 1,195 | 2,320 | 1.34× | 1.14× |
| uint64 | 2,587 | 1,198 | 2,337 | 1.44× | 1.22× |
| float16 | 2,275 | 1,026 | 1,853 | 2.02× | 1.09× |
| float32 | 2,249 | 1,419 | 2,079 | 1.48× | 1.96× |
| float64 | 2,444 | 1,338 | 2,287 | 1.34× | 1.40× |
| complex128 | 2,011 | 585 | 1,833 | 1.19× | 1.06× |
| Char | 2,522 | 789 | — | — | — |
| Decimal | 2,027 | 112 | — | — | — |

| Grid position | Input state | Accepted | Vector call | Ranked | NPY/NS | HW off/default |
|---:|---|---:|---:|---:|---:|---:|
| 1 | C | 2,815 | 1,325 | 2,038 | 1.39× | 1.25× |
| 2 | Fortran | 2,815 | 1,197 | 2,175 | 1.23× | 1.16× |
| 3 | Transposed view | 2,815 | 1,197 | 2,173 | 1.24× | 1.16× |
| 4 | Offset slice | 2,815 | 1,138 | 2,239 | 1.17× | 1.12× |
| 5 | Step 2 | 2,815 | 1,065 | 2,274 | 1.02× | 1.06× |
| 6 | Reversed last axis | 2,815 | 1,189 | 2,264 | 1.15× | 1.12× |
| 7 | Reversed first axis | 2,815 | 1,123 | 2,236 | 1.18× | 1.13× |
| 8 | Read-only | 2,815 | 1,325 | 2,039 | 1.42× | 1.25× |
| 9 | ALIGNED cleared | 2,815 | 1,325 | 2,054 | 1.83× | 1.27× |
| 10 | One-byte offset | 2,815 | 1,325 | 2,061 | 1.76× | 1.27× |
| 11 | Broadcast row | 2,817 | 1,025 | 2,173 | 1.47× | 1.08× |
| 12 | Broadcast column | 2,818 | 987 | 2,142 | 1.38× | 1.28× |
| 13 | Broadcast scalar | 2,831 | 807 | 2,016 | 1.38× | 1.13× |

## Single-core confirmations

The figures below use the 55-case controls run, ten clean rounds per case on physical CPU 10 with 12 ms of idle time before each batch. Times are best warm microseconds. The inputs are 33 × 257 except the last row. Each column uses the same corrected engine. The switch changes the runtime configuration. The two rightmost ratios compare NumPy to default and default to 512-preferred respectively.

| ID | Operation and state | NumPy | HW off | Default | Prefer 512 | NPY/NS | Default/512 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 13689 | int32 flat argmax, C | 2.13 | 10.64 | 1.33 | 1.42 | 1.60× | 0.94× |
| 13692 | int32 flat argmax, offset | 3.92 | 304.52 | 304.06 | 337.09 | 0.013× | 0.90× |
| 25275 | float32 flat argmin, offset | 4.04 | 308.35 | 307.59 | 339.76 | 0.013× | 0.91× |
| 3138 | int8 maximum, reversed | 5.12 | 34.53 | 2.01 | 51.05 | 2.56× | 0.039× |
| 23781 | float32 add, step 2 | 7.51 | 15.75 | 6.33 | 17.61 | 1.19× | 0.36× |
| 23782 | float32 add, reversed | 7.34 | 15.74 | 3.29 | 17.61 | 2.23× | 0.19× |
| 25194 | float32 flat max, C | 3.26 | 85.52 | 1.39 | 1.62 | 2.34× | 0.86× |
| 23192 | float32 exp, C | 7.04 | 245.67 | 12.47 | 7.44 | 0.57× | 1.68× |
| 23218 | float32 sin, C | 8.86 | 313.83 | 18.03 | 8.64 | 0.49× | 2.09× |
| 23244 | float32 tan, C | 8.15 | 90.18 | 90.81 | 99.85 | 0.09× | 0.91× |
| 23322 | float32 sinh, C | 6.82 | 124.03 | 124.47 | 137.56 | 0.055× | 0.90× |
| 23946 | float32 arctan2, C | 12.19 | 149.29 | 150.33 | 164.60 | 0.081× | 0.91× |
| 55143 | float32 exp, C, 389 × 257 | 60.49 | 2,892.33 | 139.93 | 81.51 | 0.43× | 1.72× |

Ratios use unrounded inputs. The preceding `focus` run used 67 cases, 11 rounds of 9 ms and no idle gap. For dense float32 sin and exp the 512-preferred gains were 2.21× and 1.68× there. Reversed int8 maximum went from 2.05 to 50.28 µs. The 55-case run also confirms a large gap versus NumPy for the scalar math calls. For example, float32 sinh took 18.25 times NumPy's time.

Worker2 advertises AVX2, FMA, AVX-512F and BW. The default engine selects 256 bits. The disassembly of the original Release binary shows float32 add using `vaddps ymm` by default, `vaddps zmm` when 512 is preferred and `addps xmm` with AVX disabled. Float32 exp uses packed fused math at 256 and 512. Float32 sinh and arctan2 call scalar math functions, and the sampled column GEMV still uses YMM operations in wide mode. NumPy reports X86_V3 for float32 add and X86_V4 for exp, sin, tan, sinh and arctan2 through `numpy.lib.introspect.opt_func_info`. Those are dispatch targets. Only disassembly of a particular loop establishes its actual instructions.

## Correctness and release gates

| Worker2 .NET 10 configuration | Engine width | Original FuzzMatrix failures | Corrected passes / skips | Changed results vs corrected default |
|---|---:|---:|---:|---|
| Stock | 256 | 0 | 238 / 34 | Reference |
| Disable AVX-512 | 256 | 0 | 238 / 34 | 0 |
| Prefer 512 | 512 | 1 | 238 / 34 | 4 with NaN payload differences |
| Disable AVX | 128 | 2 | 238 / 34 | 64 with NaN signs only, 4 with payload differences |
| Disable hardware intrinsics | 0 | 32 | 238 / 34 | 68 with NaN signs only, 8 with payload differences |

The 34 skipped Linux tests per configuration include host math, FFT, BLAS and platform-specific tiers. The unmodified oracle runs were separate from tracing. Windows .NET 8 and 10 each passed 272 FuzzMatrix and 185 companion tests. The ordinary Windows CI-filtered suites passed 24,595 and 24,601 tests respectively with nine skips each. Eleven focused guard-page tests passed per worker2 mode and per Windows framework in stock, AVX-off and intrinsics-off modes.

* **16-byte repeat, `47dbe85d`.** The 512-bit constructor received two 128-bit values. Build the 256-bit pair first, then duplicate it to form the complete store. In preferred-512 mode 399/513 repeated-block cases failed before the change, including examples for all 15 dtypes. All 513 passed afterwards. Stock passed 513/513 on both builds. The [generator](../../src/NumSharp.Core/Backends/Kernels/Direct/DirectILKernelGenerator.Repeat.cs) now constructs both halves explicitly.
* **Fallbacks, `adc24dc0`.** Keep NumPy's pairwise summation tree with scalar leaves when SIMD is disabled. Defer vector method lookup until the width is valid. Shift and direct unary callers use their scalar loops at width zero. The portable complex square path preserves the first NaN's sign and quieted payload. [Regression tests](../../test/NumSharp.Tests/Backends/Kernels/SimdFallbackParityTests.cs) cover cancellation, shifts, polynomial helpers and distinct complex NaNs.
* **Existing differences remain visible.** A fresh stock baseline and all 60,065 corrected worker2 records agreed on input checks, outcome, dtype, shape, strides, output flags and digest wherever present. Changing the width altered only NaN bits. The payload differences all affected float32/64 spacing, and some signs changed too. The AVX-off diagnostic copy independently changed 32 signatures, so its affected trace observations are excluded. No finite values, signed zeros, NaN positions or output metadata changed between the tested widths.

### Independent NumPy comparison

| Worker2 reference | Cases | Exact export | ≤4 ULP | Accumulation tolerance | Valid ordering | Both raised | Setup rejected | Outside criteria |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Native equivalents | 51,957 | 46,424 | 1,817 | 140 | 530 | 2,301 | 100 | 645 |
| Char or Decimal proxy | 8,108 | 6,605 | 299 | 171 | 81 | 272 | 0 | 680 |

The 645 native differences break down into 496 dtype differences (444 Fourier, 52 sort_complex), 99 value differences, 27 zero differences and 23 nonfinite differences. The most frequent value differences were logaddexp2, logaddexp, power, expm1 and log1p. The proxy group includes five Decimal-only exceptions. Windows had 572 native differences on .NET 8 and 571 on .NET 10. All 100 setup refusals were attempts to view non-native byte order. The checks exercised the native byte-swap operation separately.

The hand-built screen verifies the logical input bytes, first operand flags, element layout, right-hand bytes where supplied, result shape and dtype, destination identity and unintended writes. It uses the [existing comparison rules](../../benchmark/layout/groups/run.py) for alternate orderings, signed zeros, nonfinite masks, ULPs and accumulated error. It records output flags for cross-mode comparison. Its both-raised category does not imply identical exception type or wording. The full oracle handles those contracts on its own cases. Neither a green oracle nor a value-tolerance pass proves universal bit parity.

## Before and after at the default width

The reference DLL was built at `d7abcfd3`. Its Core tree is identical to the `6347e776` starting point. Both sides used the same probe executable. The candidate contains both corrections above. We checked 151 cases twice on the same isolated worker2 core, reversing the order on the second pass. Three noisy second-pass cases were repeated. There were no signature changes in either pass. For the 139 rows that met the ranking criteria on both passes, median old/new was **1.001×** and **0.993×**. These fixes restore correctness. There is no demonstrated overall throughput gain at the default width.

The last pass measured 13 selected cases for 25 rounds of approximately 25 ms per side. The table gives best warm microseconds from that pass and old/new across all three. The extra pass deliberately sampled outliers and does not represent the library average.

| Case | Earlier ratios | Before µs | After µs | Old/new |
|---|---|---:|---:|---:|
| Reversed complex128 sum along axis 0 | 1.11×, 1.11× | 25.56 | 23.22 | 1.10× |
| int16 left shift | 1.03×, 1.09× | 12.87 | 12.44 | 1.03× |
| Fortran float32 sum | 0.87×, 0.99× | 6.65 | 6.65 | 1.00× |
| Boolean 16-byte rows repeated 8 times | 0.96×, 0.96× | 3.58 | 3.39 | 1.06× |
| uint8 left shift | 1.07×, 0.88× | 10.70 | 11.82 | 0.91× |

The 104-byte stock `RepeatBroadcast_16` JIT listings were identical before and after. The Boolean timing varied in direction. The uint8 shift also varied and remains a watch item. The shift test uses two arrays, while the new fallback guard handles a scalar count. Recheck it with additional process launches before attributing a change to the guard.

## Measurement conditions

Worker2 ran first in Linux CT 905 on the Xeon Platinum 8269CY with .NET 10.0.15. The Windows i9-13900K used .NET 10.0.1 and 8.0.34. Both ran NumPy 2.5.4. Release only, warm calls, tiering and ReadyToRun disabled for the screen. The tests used the ordinary test runtime. The two Windows frameworks each checked all 60,065 stock cases and sampled 11,482 for timing. The Windows sampling used four disjoint pairs of P-cores. Worker2 used one hardware thread per physical core in an eight-core screen, then physical CPU 10 alone for follow-ups. Timings alternate separate processes on the same CPU set and include result allocation and disposal.

* The full worker2 screen used six calibrated rounds of about 1.25 ms per side. The monitor rejected 3,649 complete rounds. All 594 cases left with fewer than three clean rounds were recovered in a same-core, reversed eight-round run. A case is timed only if both implementations produced acceptable results across all modes and the destination is safe to reuse. The probe leaves aliases and overlapping writes out of timing.
* Of 60,065 cases, 4,170 were untimed. The 55,895 timed cases include 7,136 proxies, 9,395 below the one-microsecond floor on at least one side and 994 with NPY/NS above 20. Those categories are mutually exclusive in grading order. The remaining 38,370 have median NPY/NS **1.23×** and median HW off/default **1.09×**. On 6,697 rows ranked on all three targets the median NPY/NS was **1.12×** on worker2, **1.75×** on Windows .NET 10 and **1.58×** on Windows .NET 8. These are unweighted case medians. They depend on the sampled inputs and array sizes.
* The tracer works on disposable DLLs and captures both compiled calls and dynamically emitted IL. Buffer-pool maintenance is separate. The maximum width of an observed vector API can exceed the hardware width if the runtime decomposes or emulates that API. Scalar calls, library internals, allocation, output transfer and setup costs can dominate a partially vectorized operation. The HW-off switch changes JIT and runtime behavior beyond the hot kernel. Its ratio estimates the configuration effect. It cannot isolate one instruction.
* The archive SHA-256 is `da21e6bed8078760a6a6eaf1542c5b11b588afda6b45b78a8b7df0598fef804b`. Its internal manifest covers 285 files.

## Follow-up work in priority order

| Priority | Status | Evidence and next check |
|---:|---|---|
| 1 | Measured | **Flat argmax and argmin on views.** int32 argmax fell from 1.60× NPY/NS on C to 0.013× on the offset slice. [Flat dispatch](../../src/NumSharp.Core/Backends/Default/Math/DefaultEngine.ReductionOp.cs#L74) avoids reordered iteration to preserve indices. Compare C-order contiguous runs with a C-order pack and scan. Preserve the first tied index and NaN positions across run boundaries, including reverse and zero strides. |
| 2 | Measured | **Keep 256-bit loops reachable when wider vectors are available.** [Reversal](../../src/NumSharp.Core/Backends/Kernels/Direct/DirectILKernelGenerator.InnerLoop.Reversed.cs#L104), [gather](../../src/NumSharp.Core/Backends/Kernels/Direct/DirectILKernelGenerator.InnerLoop.cs#L1382) and [masked tails](../../src/NumSharp.Core/Backends/Kernels/Direct/DirectILKernelGenerator.InnerLoop2D.cs#L208) require a baked width of 256. Select a compatible complete 256-bit body for these states. Verify vector types throughout the emitted method before relaxing any guard. |
| 3 | Measured | **Float32 sinh, tan and arctan2.** The dense control gaps were 18.25×, 11.15× and 12.33× in NumPy's favor. Benchmark packed math against the existing scalar results at range boundaries, quadrant edges, signed zeros, NaN payloads and infinities. |
| 4 | Measured | **Dense float32 sin and exp.** Test per-kernel 512-bit selection for dense inputs, with independent validation of small arrays, lookup-table state, competing workloads and noncontiguous views. Reversed exp was 13.11 µs at default and 55.07 µs with 512 preferred. |
| 5 | Measured | **Contractions, reciprocal and cbrt.** Median NPY/NS across ranked grid rows was 0.105× for einsum, 0.162× for reciprocal and 0.153× for cbrt. Split by dtype and strides before choosing an implementation. Boolean matrix products and integer reciprocal need separate checks. |
| 6 | Open | **Reference differences.** Reconcile the 645 native discrepancies and the width-dependent NaN bits with the oracle divergence ledger. Keep proxy-only cases and unsupported byte order separate. Recheck uint8 shift timings, with both scalar and array counts. |
