# Cube-root layout follow-up and final validation

**22 December 2026.** A [repeat of the layout sweep](worker2-priority-gaps-recheck.csv) found three cases that slowed down in the first [powers and roots pass](worker2-priority-gaps.md). This last comparison uses the [product build](worker2-priority-products.md) at `bf91a203` as its baseline and `c848608f` as its candidate. The changes are confined to cube roots. All eight ranked cube-root workloads and the additional [layout sweep](worker2-priority-roots-sweep.csv) ran again on both hosts and runtimes.

## Results

The float64 cases use a 17×67 input filled with a mixture of both zero signs, infinities, NaNs, ±1, extreme normals and subnormals. The stepped view skips every second element. The dense int8 input is 33×317. Each row gives microseconds per call. Speedup is previous/revised and NPY/NS is NumPy/revised.

| Host | Runtime | Case | Previous µs | Revised µs | NumPy µs | Speedup | Revised NPY/NS |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Worker2 | 8 | int8 dense | 6.492 | 5.877 | 77.648 | 1.105× | 13.212× |
| Worker2 | 8 | float64 mixed | 32.158 | 17.665 | 3.002 | 1.820× | 0.170× |
| Worker2 | 8 | float64 mixed step | 33.626 | 19.267 | 4.153 | 1.745× | 0.216× |
| Worker2 | 10 | int8 dense | 6.010 | 5.814 | 77.371 | 1.034× | 13.308× |
| Worker2 | 10 | float64 mixed | 31.960 | 17.105 | 3.006 | 1.868× | 0.176× |
| Worker2 | 10 | float64 mixed step | 33.513 | 19.111 | 4.247 | 1.754× | 0.222× |
| Windows | 8 | int8 dense | 2.197 | 1.801 | 178.443 | 1.220× | 99.069× |
| Windows | 8 | float64 mixed | 8.357 | 8.494 | 8.492 | 0.984× | 1.000× |
| Windows | 8 | float64 mixed step | 8.992 | 9.283 | 9.471 | 0.969× | 1.020× |
| Windows | 10 | int8 dense | 2.268 | 1.763 | 182.068 | 1.286× | 103.256× |
| Windows | 10 | float64 mixed | 8.128 | 7.954 | 8.328 | 1.022× | 1.047× |
| Windows | 10 | float64 mixed step | 8.927 | 8.899 | 9.480 | 1.003× | 1.065× |

| Host | Runtime | Ranked speedup | Sweep pairs | Sweep speedup | Loss flags |
| --- | ---: | ---: | ---: | ---: | ---: |
| Worker2 | 8 | 1.004× | 226 | 1.023× | 0 |
| Worker2 | 10 | 1.013× | 226 | 1.023× | 0 |
| Windows | 8 | 0.998× | 226 | 1.023× | 0 |
| Windows | 10 | 1.004× | 226 | 1.024× | 0 |

The [eight ranked rows](worker2-priority-roots-official.csv) use the same weights as in the [first comparison](worker2-priority-gaps.md#measurement). The sweep geometric mean gives each timed case equal weight. Of 239 sweep cases, 11 Complex inputs raised matching errors and two Decimal proxies differed. These 13 cases do not contribute to the timings. A loss flag requires a ratio below 0.95× on best times, both orders and the median. No ranked or layout row met that condition. Worker2 NumPy remains faster at the exceptional-value mixture. The extra results are separate from the original group means.

## Implementation

The [Linux x64 fallback](../../src/NumSharp.Core/Backends/Kernels/CubeRoots.cs) still evaluates ordinary lanes with the scalar library when a vector contains exceptional values. Adding a zero, infinity or NaN to itself preserves the zero sign and quiets a signaling NaN. For a subnormal, reconstruct the fraction in normal arithmetic, scale the input by 2¹⁰²⁰ and scale the cube root back by 2⁻³⁴⁰. This keeps the exponent negative with the same remainder modulo three. The startup comparison now includes subnormal arguments. The Windows double path is unchanged.

For signed and unsigned bytes the [existing lookup](../../src/NumSharp.Core/Backends/Kernels/DenseUnaryLookup.cs) now reads four independent indices at a time. Every entry already stores the final binary16 bits. The tail handles the last one to three elements. The [byte oracle](../../test/NumSharp.Tests.Oracle/Fuzz/PriorityGapOracleTests.cs) covers all 256 encodings for each sign convention. The [scalar-reference tests](../../test/NumSharp.Tests/Math/PriorityGapTests.cs) include both signs at each subnormal binade boundary and NaN payloads.

## Final validation

- [3,652 guard-page checks](worker2-priority-roots-checks.csv) covered all 15 dtypes across 913 cases per host and runtime. All output bytes, errors and metadata matched the previous engine. Windows had 872 exact results and three ULP comparisons. Worker2 had 265 exact results and 610 ULP comparisons. Each run also had 25 matching errors and 13 existing Decimal proxy differences. Local NumPy 2.4.2 and 2.5.4 agreed on every verdict.
- An isolated run of the final kernel on worker2 compared 33,554,432 double inputs drawn from signed subnormal bit patterns with occasional NaNs and 33,554,432 float inputs covering every mantissa at four consecutive exponents. The results matched the host runtime bit for bit with AVX-512 enabled and disabled. The sample does not establish equivalence on other math libraries.
- The combined Windows unit suites passed 24,681 tests on .NET 8 and 24,687 on .NET 10 with nine skips each. The local FuzzMatrix oracle passed all 299 tests on each runtime.
- Worker2 passed the focused guard-page runs on .NET 8 and 10 with default settings, FMA disabled, AVX disabled, AVX-512 disabled, a preferred width of 512 bits and hardware intrinsics disabled. Each run covered 78 unit tests and nine oracle tests. The same checks ran locally in default, no-FMA, no-AVX and scalar modes.
- Worker2's [FuzzMatrix ledger](worker2-priority-roots-oracle.csv) records 265 passes, zero failures and the same 34 skips as the baseline on each runtime with default settings, AVX disabled, AVX-512 disabled, preferred 512-bit width and hardware intrinsics disabled. All 297 existing test verdicts match and both added tests pass.
- The first .NET 10 scalar run had 264 passes and 35 skips. The control for `LifetimeScaled_EveryOpKey` failed to detect a deliberately lost GC anchor in 40 repetitions, so the test was inconclusive. The full 299-test scalar rerun on its own with the same binaries and environment passed the control. This was the only verdict change. The ledger preserves both the initial and repeated results.

| Release engine SHA-256 | .NET 8 | .NET 10 |
| --- | --- | --- |
| Previous | `0b18bd05cfa846c0a5227e50b085e59fc441b6019c58aac07facf205b98fc955` | `a135ff556a0a5c701264d83c65d8e46fac1e9021503095c9ab97be0670f136b9` |
| Candidate | `adc29e1f282075d9f5b326a487f3d21b71e28d3bca93b9659fb21d4971310816` | `2d3d1e05406cacd3a581771ea130c377cfc70f3cfabbb9a9a6705bf4e18dfcd6` |

Follow the [replay steps](../../benchmark/layout/groups/README.md#cube-root-controls) with the saved case IDs.
