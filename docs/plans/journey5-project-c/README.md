# Project C on journey5

24 December 2026 · DefaultEngine · NumPy 2.5.4 · [Ten-function plan](../journey5-ten-hotspots/README.md)

**Implemented and measured on journey5.** Project B was already an ancestor of the current branch. The comparison starts at `5391c60e`, which includes the newer angle changes, and ends at `9f29b3c4`. Both machines used the same [frozen Release DLLs](builds.csv). Worker2 was excluded.

The three operations together improved **1.74–1.85×** in the primary matrix. NumSharp beat NumPy in **2,248 of 2,280** comparable cases, up from 2,059. Full-range and mixed inputs improved **1.17–1.39×** in a separate check. Some individual cases remain slower. The full oracle had no failures. The independent four-ULP screen still detects complex rounding differences.

## Before and after

NPY/NS is NumPy time divided by NumSharp time. Above 1× means NumSharp finished sooner. Gain is the old NumSharp time divided by the new time. Each cell below gives the NPY/NS geometric mean before and after, then the gain in bold.

| Host | .NET | `log10` | `expm1` | `cbrt` | All three |
|---|---:|---:|---:|---:|---:|
| Windows | 8 | 5.81 → 10.95 **1.88×** | 11.86 → 13.88 **1.17×** | 9.91 → 25.25 **2.55×** | 8.78 → 15.46 **1.76×** |
| Windows | 10 | 5.59 → 10.95 **1.96×** | 12.03 → 14.72 **1.22×** | 10.03 → 27.29 **2.72×** | 8.74 → 16.17 **1.85×** |
| worker1 | 8 | 5.19 → 9.88 **1.90×** | 10.38 → 13.02 **1.25×** | 7.12 → 15.94 **2.24×** | 7.27 → 12.63 **1.74×** |
| worker1 | 10 | 5.21 → 10.44 **2.00×** | 9.86 → 12.72 **1.29×** | 6.95 → 17.11 **2.46×** | 7.10 → 13.05 **1.84×** |

[Overall](overall.csv) · [By function](summary.csv) · [By dtype](dtypes.csv) · [By layout](layouts.csv) · [By suite](suites.csv) · [Timings in ms](timings.csv) · [Exclusions](exclusions.csv) · [Cases below NumPy](below-numpy.csv)

The primary matrix gives equal weight to 38 native operation and dtype combinations, each at 1K and 100K dense and 13 layouts of 33 × 257. That is 195 cases each for `log10` and `expm1` and 180 for `cbrt` per host and runtime. Complex cube root must raise. Char uses a uint16 proxy and Decimal a float64 proxy. Both are separate from the native scores. The real-valued dense fixtures reuse the benchmark domains. Complex inputs to those fixtures lie on the real axis. Many integer inputs fit a compact table. These details matter when applying the results to another workload.

### Dense 100K float32

| Host | .NET | `log10` ms and gain | `expm1` ms and gain | `cbrt` ms and gain |
|---|---:|---:|---:|---:|
| Windows | 8 | 0.253 → 0.252 · 1.00× | 0.347 → 0.352 · 0.99× | 1.764 → 1.798 · 0.98× |
| Windows | 10 | 0.262 → 0.256 · 1.02× | 0.379 → 0.363 · 1.05× | 1.847 → 1.823 · 1.01× |
| worker1 | 8 | 0.772 → 0.520 · 1.48× | 1.089 → 0.606 · 1.80× | 0.903 → 0.361 · 2.50× |
| worker1 | 10 | 0.722 → 0.513 · 1.41× | 0.766 → 0.588 · 1.30× | 0.896 → 0.309 · 2.90× |

The [same-process trials](same-process.csv) loaded both builds into separate assembly contexts, verified the results, then alternated 41 batches of 24 calls and reversed the load order. Worker1 gains were 1.50× / 1.44×, 1.85× / 1.32× and 2.57× / 3.01× for the three columns respectively. Windows had concurrent CPU load and a large spread between best and median times. A [second Windows run](same-process-repeat.csv) after the full replay placed all six gains between 0.99× and 1.03×. Treat local dense float32 as essentially unchanged.

### Other inputs

| Gain versus baseline | Windows 8 | Windows 10 | worker1 8 | worker1 10 |
|---|---:|---:|---:|---:|
| Boolean, primary | 2.76× | 4.98× | 2.15× | 3.62× |
| Signed and unsigned 16-bit, primary | 3.24× | 3.17× | 2.34× | 2.33× |
| Signed and unsigned 32-bit, primary | 2.30× | 2.30× | 2.29× | 2.29× |
| Signed and unsigned 64-bit, primary | 2.17× | 2.26× | 2.02× | 2.17× |
| Float16, primary | 0.98× | 1.01× | 1.00× | 1.00× |
| Float64, primary | 0.98× | 0.98× | 1.39× | 1.50× |
| Complex128 on the real axis | 2.15× | 2.16× | 2.31× | 2.25× |
| Repeated and quantized inputs | 1.12× | 1.17× | 1.14× | 1.16× |
| Full-range and mixed inputs | 1.17× | 1.22× | 1.31× | 1.39× |
| 10M, second CPU pair | 1.09× | 1.01× | 1.30× | 1.31× |

The [full-range matrix](broad.csv) uses uniform integer storage bits, mixed signs and nonzero imaginary parts. It covers 100K contiguous elements, a reversed stepped view, a 3-D permutation and a 4-D Fortran array. On Windows, 16-bit integers across these inputs were 0.99× / 0.98×. The large primary gain depends on table hits. The 10M controls cover int32, float16, float32 and float64. Worker1 float32 gains there were 1.47× / 1.43× for `log10`, 1.80× / 1.32× for `expm1` and 2.53× / 3.00× for `cbrt`. Zero-stride broadcasts were close to unchanged on both hosts.

## Implementation and SIMD

* [DenseUnaryLookup](../../../src/NumSharp.Core/Backends/Kernels/DenseUnaryLookup.cs) widens Boolean masks and selects the exact float16 result bits, including noncanonical true bytes. Byte and sbyte use four independent reads. For `log10` and `cbrt`, the compact 16-bit table now covers −2048 through 2047. The wide-integer table covers −1024 through 2047. Unsigned checks precede indexing. Outliers fall back to ordinary computation. The strided integer `expm1` path uses its constant tails on AVX-only hosts too.
* Repeated float32, float64 and Decimal keys can reuse scalar results. The cache compares the entire representation. A collision recomputes the answer, and too many misses abandon the cache. The existing half table stays in place.
* [FloatTranscendentals](../../../src/NumSharp.Core/Backends/Kernels/FloatTranscendentals.cs) uses four binary64 intermediates on AVX. It reduces `log10` around one, evaluates a reduced exponential and interpolates the cube-root mantissa. Host checks, ambiguous rounding and exceptional lanes retain scalar repairs. Double cube root can load four scale factors without gather. Double `expm1` reuses the existing AVX exponential reduction on qualified Linux hosts.
* [Complex math](../../../src/NumSharp.Core/Utilities/NDComplexMath.cs) avoids unnecessary work on the real axis. Complex `expm1` uses a direct small-argument reduction and accounts for the host math library. The [Sun reduction](../../../src/NumSharp.Core/Utilities/NDLog1pExpm1Math.cs) now constructs `1 − 2⁻ᵏ` correctly for middle exponents. An explicit complex `cbrt` signature rejects every input dtype with NumPy's message, including an empty operand.

[Instrumented traces](simd.csv) found vector operations in **104 → 146** of 585 Windows grid calls and **0 → 68** on worker1 per runtime. [Coverage by function](coverage.csv) counts any observed vector operation in a call. A table hit can be fast without vector arithmetic. Windows used a Core i9-13900K with AVX2 and FMA. Worker1 used a Xeon E5-2690 v2 with AVX and neither AVX2 nor FMA. NumPy's `opt_func_info` reported `baseline(X86_V2)` for all three real loops at all three floating widths on both machines. AVX-512 and Arm were untested.

## Parity and oracle

The [main screen](parity.csv) contains 21,360 cases and the [full-range screen](broad-parity.csv) another 720. Across the 22,080 rows the native comparisons recorded 13,602 byte matches, 1,734 within four ULP, 3,760 matching refusals, 120 unsupported non-native byte-order setups and 68 differences outside four ULP. The remaining 2,796 rows use Char or Decimal proxies. Raw Decimal correctness also uses scalar bytes and the Decimal oracle. No native case passed the numerical screen at baseline and failed it after the change.

The main checks ran stock and with hardware intrinsics disabled, plus 128-bit mode on Windows. Result signatures agreed within each host and runtime. The full-range checks ran stock in both build orders. The harness checks input bytes, dtype, shape, strides and flags, output layout and destination identity, signed zeros, nonfinite classes and error text. It tests C/F, transposes, reversed and stepped views, offsets, flag-cleared and physically unaligned inputs, read-only and broadcast inputs, scalars, empty and singleton axes, masks, overlapping outputs, explicit dtypes, tails, subnormals, infinities and all 65,536 half encodings. A setup refusal records the existing non-native view restriction. Decoded inputs are separate.

| Host | .NET | Focused unit pass / skip | Focused oracle, stock and scalar | Full FuzzMatrix pass / skip / fail |
|---|---:|---:|---:|---:|
| Windows | 8 | 141 / 0 | 11 + 11 | 332 / 1 / 0 |
| Windows | 10 | 141 / 0 | 11 + 11 | 332 / 1 / 0 |
| worker1 | 8 | 138 / 3 | 11 + 11 | 293 / 40 / 0 |
| worker1 | 10 | 138 / 3 | 11 + 11 | 292 / 41 / 0 |

[All test runs](tests.csv) · [Each oracle test and retry](oracle.csv) · [Kernel tests](../../../test/NumSharp.Tests/Math/UnaryPromotionKernelTests.cs) · [New NumPy fixtures](../../../test/NumSharp.Tests.Oracle/Fuzz/UnaryPromotionOracleTests.cs)

* Windows skipped the opt-in fresh-seed soak. The first staging directory lacked the native BLAS fixture. A second run exposed a stale managed interop assembly in a lifetime test. The table uses complete fresh runs with interop rebuilt at the baseline revision and the pinned native DLL. The Core hash remained unchanged.
* Linux skips include Windows math and BLAS references, environment checks and the soak. The .NET 10 lifetime control was inconclusive in the full run. Its isolated retry caught the control in 39 of 40 repetitions and passed. The table retains the initial outcome.
* Windows used guard pages during checks. Worker1 passed [14,080 protected placements](linux-guards.csv) with read-only source mappings against both inaccessible boundaries, strides ±1 and ±2 and hardware intrinsics enabled and disabled.
* The stock unit counts include the expression-routing test. With intrinsics disabled, `NDEvaluateRouteTests.RandomExpressions_GiveTheirStatementsValues` failed independently on the baseline and candidate on both hosts and runtimes. Each counted 139 expressions against a requirement of more than 180. The other scalar unit runs passed 138 with two skips on Windows and 137 with three skips on Linux per runtime. The assertion remains unchanged.

## Remaining gaps

1. **Complex cancellation.** The original `0.03125 − 0.25i` counterexample now agrees exactly. Native rows outside the four-ULP screen fell from 138 to 68. The remaining rows comprise 60 Windows complex `expm1` and eight Linux complex `log10` cases. On the original screen the Windows peak fell from 64 to 16 ULP. On the separate mixed-domain sample it remained 1,024 ULP near cancellation, with at most 4.45 × 10⁻¹⁶ absolute error. The Linux `log10` results were unchanged, peaking at 345 ULP and 2.23 × 10⁻¹⁶ absolute error. None of these cases contribute to timing ratios.
2. **Independent component check.** On .NET 10 the [Windows](windows-complex.csv) and [worker1](worker1-complex.csv) repeated and full-range inputs contained 483,488 real and imaginary components per function per host. Windows `expm1` went from 949 to 520 components outside four ULP. Worker1 went from 999 to zero. Worker1 `log10` retained 95. No new component crossed the threshold in these samples. Reused broadcast values count at every logical position.
3. **Float64 and views.** The 32 primary cases below NumPy include 17 worker1 float64 `log10` cases. At 100K the second pair measured 0.95× / 0.97× NPY/NS. The Windows misses mostly involve float64 `log10` and `cbrt`. Repeated and full-range distributions have more losses to NumPy than the primary matrix. Retain them when selecting follow-up work.
4. **Regressions and timing variance.** The [longer runs](rechecks.csv) covered 102 flagged cases. The [second CPU pair](controls.csv) covered 133, including every 10M case, every primary case below NumPy and all 100K float32/64 inputs. Worker1 had no loss greater than 5% in both orders on either follow-up. Windows had 14 on the second pair. Two `Char` `log10` cases also lost in both longer orders. The [full-range reruns](broad-rechecks.csv) retained three Windows losses. On worker1 .NET 8, full-range Fortran int16 `expm1` averaged 0.93× of baseline while its reversed stepped view gained 4.07×.
5. **Windows same-process check.** Replaying the two Char cases and three full-range cases in [alternating batches](paired-losses.csv) gave 0.95× / 0.96× for `log10` Char grid / 100K, 1.02× for permuted int16 `expm1`, 1.05× for Fortran float16 and 1.01× for reversed stepped uint16. No case lost over 5% in both load orders by best time. The Fortran half median was 0.86×. More isolated measurements would be needed to resolve small differences.

## Reproduction

Use the [commands and fixture generators](../../../benchmark/layout/simd/README.md#project-c-unary-math). Windows ran .NET 8.0.34 and 10.0.1. Worker1 ran 8.0.34 and 10.0.15. The Release harness pins NumPy and the two managed processes to the same two CPUs, disables tiering and ReadyToRun, checks each fixture, warms the loops, rotates the order and records the best normalized batch time. The main matrix uses seven rounds in each traversal order. The score is a geometric mean across orders, then across cases. The companion median gains are 1.75× / 1.84× on Windows and 1.74× / 1.84× on worker1. Additional runs never replace the original measurements.

All reported timings are warm. First-call compilation and table construction are excluded. The one-order repeated and 10M screens, full-range matrix, controls, traces, oracle and guard runs are separate from the primary score. This is a two-host development comparison. It does not update the published dashboard.
