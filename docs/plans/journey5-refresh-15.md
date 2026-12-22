# DefaultEngine performance after the journey5 kernel changes

**20 December 2026 · Windows and worker2.** The new .NET 10 screen measured all 4,163 workloads on each host at `3a99ae7e`. Among 52 groups with at least two eligible operations, **nine were slower than NumPy overall across hosts, 14 on worker2 and none on Windows**. Individual Windows workloads still have material losses. Worker2's 10M float64 `argsort` had the largest confirmed time gap at 312.85 ms per call.

The implementation pass targeted dense float64 hyperbolic functions on worker2 and a shared Fourier pass on both machines. [See the measured changes](#implementation-results) for a direct comparison against the refreshed baseline, including the unchanged controls.

**22 December follow-up.** The [new top-15 scorecard](worker2-priority-gaps.md#top-15-status) measures the same 532 ranked cases after the intervening journey5 changes. The [partition follow-up](partition-journey5.md) brings worker2 to twelve groups ahead of NumPy. All fifteen lead on Windows. The original survey below retains its historical values. See the [dtype breakdown](worker2-priority-gaps-latest.csv), [cross-host timings for remaining gaps](worker2-priority-dtypes.md), [Fourier and powers results](worker2-priority-gaps.md#paired-performance), [tensor products and broadcasts](worker2-priority-products.md), and [cube-root controls](worker2-priority-roots.md).

## Status

| Work | Status | Evidence |
| --- | --- | --- |
| Freeze the current branch and workload inventory | Complete | Identical 4,163 pair keys, operations, dtypes, tiers, input dimensions and group assignments to the [earlier survey](cross-host-groups-15.md). Release hashes below. |
| Measure and rank | Complete | [Screen](journey5-refresh-15-screen.csv) · [52 groups](journey5-refresh-15-groups.csv) · [Members](journey5-refresh-15-members.csv) · [Largest gaps](journey5-refresh-15-gaps.csv) |
| Exercise layouts and boundaries | Complete | [7,693 cases on .NET 8](journey5-refresh-15-layouts8.csv) · [The same on .NET 10](journey5-refresh-15-layouts.csv) · [Matched layouts](journey5-refresh-15-matrix.csv) · [Dtypes](journey5-refresh-15-dtypes.csv) · [Profiles](journey5-refresh-15-profiles.csv) |
| Confirm the losses in fresh processes | Complete | [33 discovery workloads](journey5-refresh-15-large.csv) · [85 state IDs](journey5-refresh-15-selection.csv) · [Confirmation on .NET 8](journey5-refresh-15-confirmation8.csv) and [.NET 10](journey5-refresh-15-confirmation10.csv) |
| Improve shared kernels | Complete | [Focused comparison](journey5-refresh-15-kernels.csv) · [Group replay](journey5-refresh-15-effect.csv) · [Group summary](journey5-refresh-15-effect-groups.csv) |
| Validate and integrate locally | Complete | [Oracle verdicts by test and mode](journey5-refresh-15-oracle.csv) · [Replay instructions](../../benchmark/layout/groups/README.md#journey5-refresh-after-arctan2) |

## Fifteen priorities

NPY/NS is NumPy time divided by NumSharp time. A ratio below 1 means NumPy was faster. The two host columns and joint ratio are uncapped. To expose losses within otherwise fast groups, take the smaller of 1 and each host's ratio for each case before combining results. **Capped** orders the priorities. A group needs losses in at least two distinct members. The six priorities with joint scores above 1 are opportunities in specific workloads.

| # | Group | Members | Cases | Windows | Worker2 | Joint | Capped | Prior rank |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Hyperbolic | 3 | 26 | 1.617× | 0.279× | 0.672× | 0.503× | 2 |
| 2 | Inverse trig | 4 | 36 | 1.531× | 0.294× | 0.671× | 0.526× | 1 |
| 3 | Inverse hyperbolic | 3 | 50 | 1.498× | 0.320× | 0.692× | 0.535× | 4 |
| 4 | Exponential | 3 | 25 | 1.637× | 0.371× | 0.780× | 0.588× | 3 |
| 5 | Logarithms | 4 | 34 | 1.554× | 0.402× | 0.790× | 0.590× | 5 |
| 6 | Complex FFT | 5 | 33 | 1.049× | 0.523× | 0.741× | 0.672× | 6 |
| 7 | Real FFT | 6 | 28 | 1.070× | 0.608× | 0.807× | 0.712× | 7 |
| 8 | Circular trig | 3 | 24 | 1.468× | 0.665× | 0.988× | 0.738× | 8 |
| 9 | Tensor products | 7 | 50 | 1.127× | 0.936× | 1.027× | 0.756× | 9 |
| 10 | Powers and roots | 5 | 63 | 1.635× | 0.837× | 1.170× | 0.758× | 10 |
| 11 | Partition | 2 | 36 | 1.267× | 0.725× | 0.959× | 0.774× | 11 |
| 12 | Ranges and grids | 4 | 26 | 2.504× | 1.097× | 1.658× | 0.853× | 12 |
| 13 | Sort | 4 | 60 | 1.720× | 1.026× | 1.328× | 0.860× | 14 |
| 14 | Unique | 2 | 12 | 1.548× | 1.224× | 1.377× | 0.866× | 13 |
| 15 | Broadcast arithmetic | 2 | 29 | 1.913× | 1.049× | 1.417× | 0.894× | 20 |

The same fifteen groups qualified using medians and retaining ratios above 20×. Median ranks moved by at most one place and removing the ceiling moved ranks by at most two. Broadcast arithmetic moved up from 20th. FFT frequencies no longer had a qualifying slow member. The largest remaining local issue depends on the workload. For example, 10M int64 floor division cost an extra 20.27 ms in discovery even though arithmetic falls outside the joint priorities.

<details>
<summary>Lowest 15 uncapped scores for each machine and for the two together</summary>

| # | Joint | NPY/NS | Windows | NPY/NS | Worker2 | NPY/NS |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Inverse trig | 0.671× | Complex FFT | 1.049× | Hyperbolic | 0.279× |
| 2 | Hyperbolic | 0.672× | Real FFT | 1.070× | Inverse trig | 0.294× |
| 3 | Inverse hyperbolic | 0.692× | Tensor products | 1.127× | Inverse hyperbolic | 0.320× |
| 4 | Complex FFT | 0.741× | Diagonal | 1.134× | Exponential | 0.371× |
| 5 | Exponential | 0.780× | Comparison | 1.235× | Logarithms | 0.402× |
| 6 | Logarithms | 0.790× | Partition | 1.267× | Complex FFT | 0.523× |
| 7 | Real FFT | 0.807× | Bins and search | 1.274× | Real FFT | 0.608× |
| 8 | Partition | 0.959× | Elementwise extrema | 1.294× | Circular trig | 0.665× |
| 9 | Circular trig | 0.988× | Extrema | 1.403× | Partition | 0.725× |
| 10 | Tensor products | 1.027× | Circular trig | 1.468× | Powers and roots | 0.837× |
| 11 | Elementwise extrema | 1.123× | Inverse hyperbolic | 1.498× | Stack and join | 0.915× |
| 12 | Comparison | 1.144× | Inverse trig | 1.531× | Tensor products | 0.936× |
| 13 | Diagonal | 1.159× | Unique | 1.548× | Elementwise extrema | 0.974× |
| 14 | Powers and roots | 1.170× | Logarithms | 1.554× | Gather and scatter | 0.978× |
| 15 | Bins and search | 1.202× | Norms | 1.598× | Arithmetic | 1.009× |

On worker2, three overall deficits fell outside the joint priorities. The independent repeat confirmed `r_` (stack and join, 0.508×), `fmax` (elementwise extrema, 0.592×) and `take_along_axis` (gather and scatter, 0.666×). The figures here refer to the selected workload in each group.

</details>

## Absolute cost and confirmation

For each priority and host, select the largest positive time difference in the screen and replay that workload on both hosts in both orders. This produced 29 distinct keys. Retain the earlier int64 sorting selection too, after recovering the slower float64 case, and add the three further worker2 cases above. The [66 host results](journey5-refresh-15-large.csv) include per-order ratios, medians, signatures and absolute times. Tier labels come from the benchmark. Matrix dimensions may be smaller than the tier label suggests.

| Group | Windows case | NPY/NS | Excess ms | Worker2 case | NPY/NS | Excess ms |
| --- | --- | --- | --- | --- | --- | --- |
| Hyperbolic | sinh float64 10M | 0.989×† | 0.891 | sinh float64 10M | 0.149× | 206.733 |
| Inverse trig | arccos float64 10M | 0.992×† | 0.801 | arcsin float64 10M | 0.157× | 189.477 |
| Inverse hyperbolic | arcsinh float64 10M | 1.008×† | -0.964 | arctanh float64 10M | 0.142× | 255.787 |
| Exponential | exp2 float64 10M | 0.870× | 4.331 | expm1 float64 10M | 0.292× | 84.232 |
| Logarithms | log2 float32 10M | 0.868× | 3.947 | log10 float64 10M | 0.228× | 108.533 |
| Complex FFT | ifft2 int32 100K | 0.798× | 1.241 | fft2 int32 10M | 0.420× | 25.308 |
| Real FFT | irfftn float64 100K | 0.800× | 0.611 | rfftn int32 10M | 0.405× | 12.879 |
| Circular trig | sin float64 10M | 0.988×† | 1.067 | tan float64 10M | 0.160× | 220.125 |
| Tensor products | matmul float64 10M | 0.597× | 1.217 | matmul float64 10M | 0.645× | 1.121 |
| Powers and roots | reciprocal float16 10M | 0.749× | 8.742 | cbrt float64 10M | 0.151× | 194.318 |
| Partition | partition int32 10M | 0.738× | 0.345 | partition int64 10M | 0.324× | 2.673 |
| Ranges and grids | meshgrid int32 100K | 0.534×† | 0.019 | indices float64 10M | 0.435× | 0.966 |
| Sort | argsort int64 100K | 0.562× | 0.533 | argsort float64 10M | 0.676× | 312.853 |
| Unique | unique_counts int32 10M | 0.894× | 1.231 | unique_values float64 10M | 0.613× | 9.991 |
| Broadcast arithmetic | multiply int32 100K | 4.383×† | -0.186 | multiply int32 10M | 0.507× | 21.773 |

Excess ms is NumSharp time minus NumPy time per call. † means the gap failed to repeat in at least one check. We required the best and median ratios to be below one in the screen and in **both** repeat orders. All 15 losses repeated on worker2 and nine on Windows. Prioritize large confirmed costs over small changes near 1×.

## Dtypes, layouts and edge cases

The separate study covers 96 operations in 34 groups. All 15 storage codes and 13 layouts appear, with applicable combinations chosen per operation. For example, Char uses a uint16 proxy and Decimal a float64 proxy. Neither contributes to the state rankings. The focused campaigns omit odd-byte Decimal inputs. Each row records input hashes, logical shape, byte strides and **CFOWA** flags in C-contiguous, F-contiguous, owns data, writeable and aligned order. A dash denotes false.

- The [layout table](journey5-refresh-15-matrix.csv) pairs C controls with the same member, dtype, shape, profile and parameter. It includes F order, transpose, offsets, positive steps, inner and outer reversal, read-only, cleared alignment, odd-address inputs, row and column broadcasts and scalar broadcasts. The dense-relative column measures how NPY/NS changes with layout.
- The [profile table](journey5-refresh-15-profiles.csv) separates scalar, empty, singleton, high-rank, irregular strides, vector boundaries, zero contractions, full-width integers, signed zeros, NaNs, infinities and subnormals. There were 4,663 ranked rows on .NET 8 and 4,579 on .NET 10. The other rows remain visible, including tiny calls and unsupported inputs.
- Across the 7,693 rows per host and runtime, the union of the two hosts' exclusions includes 78 numerical differences (68 Decimal proxies, nine Complex128 logarithm or exponential cases and one float32 `vdot`), 20 lower-precision Fourier output dtype differences and 44 cases where both sides raised. Each host and runtime reproduced its guarded check and output digest in **both** timed passes. The .NET 8 and 10 digests differ on 16 local and 22 worker2 inputs in the inverse functions and worker2 `log2`. Those are separately recorded runtime differences.
- From the .NET 10 state results, select the largest relative and absolute gaps on each machine in each priority. Include corresponding C inputs and a second operation where needed. The 85 inputs cover 32 operations. On .NET 8, 52 selected cases on Windows and 78 on worker2 consistently favored NumPy. On .NET 10, the counts were 45 and 78. These deliberately difficult inputs are unsuitable for estimating overall usage.
- Some of the largest losses arise only in the state tests. The .NET 10 column-broadcast float64 `argsort` ratios were 0.201× locally and 0.252× on worker2, versus 0.565× and 0.396× for the matching dense control. Dense float32 matrix multiplication reached just 0.160× locally, and dense float32 `cosh` on worker2 reached 0.037×. These cases are separate from the dense float64 changes below.

## What earlier work retained

The [common-case comparison](journey5-refresh-15-matched.csv) restricts both surveys to 2,743 jointly eligible keys. Rates from different runs include host variability and changes on the NumPy side. For direct evidence the confirmation workers timed the previous discovery engine (`7483cd8b`) and the refreshed `journey5` baseline together on identical inputs. All 85 matched in result bytes and layout per host and runtime. No loss above 5% persisted in both orders and the median comparison. This comparison predates the new changes below.

| Earlier optimization | .NET | Windows before → refreshed, µs | Speedup | Worker2 before → refreshed, µs | Speedup |
| --- | --- | --- | --- | --- | --- |
| Dense float64 arctan2, 389×257 | 8 | 1,543.03 → 333.92 | 4.62× | 3,157.82 → 826.09 | 3.82× |
| | 10 | 1,492.54 → 323.13 | 4.62× | 3,105.73 → 824.39 | 3.77× |
| Dense float64 exp2, 389×257 | 8 | 849.10 → 240.14 | 3.54× | 1,845.25 → 585.84 | 3.15× |
| | 10 | 861.23 → 237.61 | 3.62× | 1,757.32 → 563.75 | 3.12× |
| Float64 arange, 100,489 items | 8 | 29.83 → 10.16 | 2.94× | 69.35 → 37.48 | 1.85× |
| | 10 | 31.59 → 10.06 | 3.14× | 95.93 → 38.84 | 2.47× |

## Implementation results

The engine comparison is `3a99ae7e` → `60fb3478`. Both sides ran the same Release worker binary for each probe. Speedup is old NumSharp time divided by new NumSharp time. The NPY/NS columns compare NumPy with NumSharp in the same run.

### Group-level replay

We kept the 87 discovery keys that qualified in these three groups, including calls that use other types, short lengths and unchanged routines. The group replay ran the original benchmark workloads on .NET 10 in both process orders. It held membership fixed and used the same geometric weights as the broad screen. No fresh timing threshold was applied to the frozen set. [Per-call times](journey5-refresh-15-effect.csv) and [weighted results](journey5-refresh-15-effect-groups.csv) include the forward, reverse and median checks.

| Group | Host | Cases | NPY/NS before | NPY/NS after | Speedup | Forward | Reverse | Median |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Hyperbolic | local | 26 | 2.094× | 2.071× | 0.989× | 1.002× | 0.976× | 0.993× |
| Hyperbolic | worker2 | 26 | 0.368× | 0.414× | 1.125× | 1.126× | 1.120× | 1.121× |
| Real FFT | local | 28 | 1.172× | 1.933× | 1.650× | 1.654× | 1.632× | 1.633× |
| Real FFT | worker2 | 28 | 0.603× | 0.983× | 1.631× | 1.633× | 1.634× | 1.634× |
| Complex FFT | local | 33 | 1.039× | 1.915× | 1.843× | 1.878× | 1.774× | 1.828× |
| Complex FFT | worker2 | 33 | 0.502× | 0.917× | 1.825× | 1.825× | 1.823× | 1.828× |

The weighted joint speedups were **1.834× for complex FFT, 1.640× for real FFT and 1.055× for hyperbolic functions**. Each host reproduced the original outputs for all 87 workloads in both orders. No individual slowdown exceeded 5% in both orders and the paired median. The local hyperbolic result was 1.1% slower overall, and the two orders disagreed on direction. The new hyperbolic path is disabled on Windows. Discovery and replay are separate runs, so their NPY/NS baselines can differ.

### Throughput and controls

| Float64 source | Runtime | Windows ms | Gain | NPY/NS after | Worker2 ms | Gain | NPY/NS after |
| --- | --- | --- | --- | --- | --- | --- | --- |
| sinh 100K | 8 | 0.724 → 0.716 | 1.01× | 0.962× | 2.067 → 0.465 | 4.45× | 0.432× |
|  | 10 | 0.703 → 0.686 | 1.03× | 1.167× | 2.069 → 0.462 | 4.48× | 0.471× |
| sinh 10M | 8 | 84.134 → 84.299 | 1.00× | 0.953× | 241.972 → 81.586 | 2.97× | 0.449× |
|  | 10 | 81.006 → 80.853 | 1.00× | 1.005× | 240.842 → 81.671 | 2.95× | 0.444× |
| cosh 100K | 8 | 0.659 → 0.666 | 0.99× | 0.956× | 1.321 → 0.960 | 1.38× | 0.140× |
|  | 10 | 0.638 → 0.636 | 1.00× | 1.178× | 1.327 → 0.949 | 1.40× | 0.160× |
| cosh 10M | 8 | 77.830 → 78.792 | 0.99× | 0.961× | 167.055 → 132.739 | 1.26× | 0.221× |
|  | 10 | 76.050 → 74.876 | 1.02× | 1.017× | 166.127 → 131.060 | 1.27× | 0.228× |
| fft2 316×316 | 8 | 5.951 → 1.980 | 3.01× | 2.637× | 13.641 → 5.014 | 2.72× | 1.049× |
|  | 10 | 6.054 → 2.010 | 3.01× | 2.542× | 14.612 → 4.761 | 3.07× | 1.102× |
| ifft2 316×316 | 8 | 5.987 → 2.005 | 2.99× | 2.532× | 13.644 → 5.079 | 2.69× | 1.022× |
|  | 10 | 5.826 → 1.989 | 2.93× | 2.475× | 14.713 → 4.810 | 3.06× | 1.089× |
| rfft2 316×316 | 8 | 2.955 → 0.958 | 3.09× | 2.616× | 6.731 → 2.493 | 2.70× | 1.134× |
|  | 10 | 3.000 → 0.966 | 3.11× | 2.598× | 7.125 → 2.441 | 2.92× | 1.167× |
| irfft2 316×159 | 8 | 3.120 → 1.013 | 3.08× | 2.677× | 6.715 → 2.536 | 2.65× | 1.103× |
|  | 10 | 2.931 → 0.980 | 2.99× | 2.653× | 7.450 → 2.436 | 3.06× | 1.144× |
| fft2 1000×1000 | 8 | 20.946 → 21.480 | 0.98× | 1.271× | 40.581 → 40.867 | 0.99× | 0.527× |
|  | 10 | 21.912 → 21.162 | 1.04× | 1.330× | 43.809 → 43.895 | 1.00× | 0.481× |
| rfft2 1000×1000 | 8 | 8.372 → 8.336 | 1.00× | 1.203× | 19.545 → 19.332 | 1.01× | 0.465× |
|  | 10 | 8.948 → 8.612 | 1.04× | 1.151× | 20.751 → 20.890 | 0.99× | 0.430× |

**Fourier.** A 316-point axis factors into 4 × 79. The general radix pass can compute the four independent sums together. [RadixSums](../../src/NumSharp.Core/Fourier/PocketFFT.RadixSums.cs) uses 256-bit lanes and preserves each sum's evaluation order without fused multiplication. The complex path uses AVX. Real transforms require hardware-accelerated Vector256. Both precisions retain the original scalar passes for partial vectors, non-unit inner dimensions, oversized passes, nonfinite data and values with insufficient overflow headroom. The public dtype and shape rules are unchanged.

- The 20 original 316-square transforms cover integer, float64 and complex sources and forward and inverse directions. The geometric mean speedups on .NET 8 / .NET 10 were **3.00× / 3.03× locally** and **2.69× / 3.03× on worker2**. The 183 timed 1D layout cases reached **2.94× / 2.98×** locally and **2.61× / 2.88×** on worker2.
- The 1000-square shapes in the 10M tier use specialized radices. They remain slower than NumPy on worker2. The four large inverse controls generated different input spectra on the two hosts. Within each host both engines received matching bytes. The focused CSV flags these as `same_input_as_local=0` on worker2. The discovery screen excluded cross-host input differences before selection.
- An early attempt lost locality at 323,584 elements. The final pass limits its source to 256 KiB. The isolated complex control measured within 2% of baseline on each runtime and host. A conservative magnitude cutoff also exposed a fallback loss on large finite inverse transforms. The new bound follows the maximum term count and allows headroom for pair sums, recombination and rounding. On the stepped high-magnitude inverse case, worker2 went from 0.89× in the earlier .NET 8 candidate to 2.69× in the final isolated comparison.

**Hyperbolic.** [DoubleHyperbolic](../../src/NumSharp.Core/Backends/Kernels/DoubleHyperbolic.cs) handles dense float64 runs of at least 4,096 items on Linux x64 with AVX2 and FMA when a startup comparison agrees with the host math library. It preserves the existing repeated-value check, signed zeros, tiny values and the original scalar loop from the first vector containing an input outside |x| < 1. Windows, other dtypes and unsupported hardware retain their existing routes. A short host check and the stress runs provide empirical evidence. They cannot establish equivalence for every possible libm build or every binary64 input.

- The first version evaluated four scalar exponentials for mixed `cosh` lanes. The final version reuses the existing high/low powers-of-two table, computes the reduced exponential and rechecks uncertain rounding with `Math.Exp`. The isolated mixed-boundary case on worker2 improved from 0.92× to **1.60×** on .NET 8. The upper-only control measured **1.00×** there.
- The 1K workload is below the new dispatch threshold. The 100K and 10M float64 workloads improved on worker2 and still trail NumPy there. Windows timings provide an unchanged control. See [controls](journey5-refresh-15-controls.csv) and all [7,116 guarded comparisons and timings](journey5-refresh-15-kernels.csv). The file includes all selected controls. Only comparable, unchanged results receive timings. `solo_` and `control_` are isolated repeats, `null_` and `aa_` compare the baseline with itself and `sweep_` holds additional runs of the six hyperbolic originals.
- Two shared-sweep cases measured more than 5% slower in both orders and the paired median. The .NET 8 local float64 row broadcast measured 0.950× and then 1.012× in isolation. The .NET 8 worker2 uint32 C input measured 0.930× and then 1.046× in isolation. Baseline versus itself measured 1.004× and 0.889× respectively. Neither initial loss persisted. The controls are too variable to claim an improvement.

### Numerical and safety gates

- Each combination of host and runtime checked 1,185 Fourier cases and 594 hyperbolic cases against both the baseline and NumPy 2.5.4. **All 1,762 returned results matched the baseline bytes and metadata, and 17 error outcomes matched.** Per host and runtime, the Fourier cases had 1,064 comparable results, 104 pre-existing output dtype differences on float16/float32 and 17 cases where both sides raised. Hyperbolic had 570 comparable results and 24 Decimal proxy differences. Local NumPy 2.4.2 returned the same verdict for every focused case on both runtimes.
- Each host and runtime checked 50,331,648 float64 inputs per function against the host's original scalar `Math.Sinh` and `Math.Cosh`, including the reduction boundaries. No bit differences appeared. The Windows path is a fallback control. These checks compare with the original engine. NumPy on Linux can still differ in the last bits.
- For 2,504 Fourier stress inputs per host and runtime, the four raw transforms per input matched exactly with tiering and ReadyToRun disabled. With normal dynamic tiering, runs containing several different NaN payloads sometimes produced different digests, including baseline against itself. The baseline repeated against itself differed in one .NET 8 Windows input, nine .NET 8 worker2 inputs and three .NET 10 worker2 inputs. All observed differences involved the deliberately mixed-payload profile. After replacing NaNs with a common NaN in that profile, both versions agreed across four normal tiered launches per runtime and host. This limits claims about payload selection under tiering.
- Tests exercise guard pages, exact buffer ends, the 256 KiB cutoff, odd tails, signed zero, NaNs, large values, every exponential table transition, normalization modes, broadcast and Fortran order, aliases and masked strided destinations. The [new oracle checks](../../test/NumSharp.Tests.Oracle/Fuzz/RefreshOracleTests.cs) use independently generated NumPy outputs.

| Gate | .NET 8 | .NET 10 |
| --- | --- | --- |
| Windows CI-filtered unit suite | 24,646 passed, 9 skipped | 24,652 passed, 9 skipped |
| Windows FuzzMatrix | 286 passed | 286 passed |
| Worker2 FuzzMatrix, each of five modes | 252 passed, 34 skipped | 252 passed, 34 skipped |
| Focused guard pages per host and mode | 24 unit and 7 oracle tests passed | 24 unit and 7 oracle tests passed |

**Zero failures.** The CI unit filter excluded OpenBugs and HighMemory. Windows guard modes were stock, no FMA, no AVX and scalar. Worker2 also exercised disabled AVX-512 and preferred 512-bit width. The full worker2 oracle ran stock, no AVX-512, preferred 512-bit width, no AVX and scalar. Each run matched all 284 existing verdicts in the [previous ledger](dense-atan2-oracle.csv) and passed both new checks. The [new ledger](journey5-refresh-15-oracle.csv) lists all results. The 34 Linux skips include the general `Fft`, `Unary` and `BroadcastUnary_NumPy` tiers. The focused differentials and new oracle checks did run on Linux.

## Measurement and replay contract

**Inventory and hosts.** The [previous discovery](cross-host-groups-15.md) used `7483cd8b`. Keep its taxonomy and match the same keys, then regenerate the timings on both machines. Windows 11 used an i9-13900K, Python 3.12.12 and .NET 8.0.34 / 10.0.1. Worker2 ran Debian 13 in CT 905 on a Xeon Platinum 8269CY, Python 3.12.16 and .NET 8.0.34 / 10.0.15. The branch pins NumPy 2.5.4. Each NumSharp process used the managed DefaultEngine with no optional BLAS backend. Different host libraries and CPUs limit any inference about the cause of the gap between machines.

**Validation.** The broad screen has 249 canonical operations and 361 labels in 54 groups. The 2,759 ranked rows span 321 labels and 217 canonical members. Of 53 groups with at least one eligible case, 52 have at least two operations. For each pair, match types, shapes and input bytes on both implementations and across hosts. Compare result bytes or typed scalars. Replay the 95 Windows and 265 worker2 aggregate matches against recorded hashes and validate full values or ordering invariants. The ranked rows include 2,604 exact array results locally and 2,457 on worker2. For comparable real math, require matching special values and zero signs and at most four ULPs per finite component. For transforms and accumulations use 128 epsilons times the greater of one and the largest absolute reference component, reduced to four epsilons for float16. These numerical comparisons establish eligibility for timing. Engine-to-engine checks separately verify result bytes and layout.

**Exclusions.** The screen retained 966 sub-microsecond cases, 139 above 20×, 110 result metadata mismatches, 94 unchecked results, 34 cross-host input differences, 33 type errors, 19 within-host input differences and nine value differences outside the ranking. The nine include six `fill_diagonal` inputs plus `cov`, `inner` and `a.dot`. Investigate fixtures and engine behavior together before classifying a mismatch. Neither random state nor uninitialized outputs can support a value-based speed claim.

**Scheduling.** Use frozen Release assemblies, tiering and ReadyToRun off. Set native math libraries to one thread. Pin NumPy and the corresponding managed workers to the same CPU set. Use two local logical P-core CPUs per comparison and a dedicated physical core per worker2 comparison. For throughput, run up to four disjoint sets on Windows and eight on worker2. Run original-size confirmations one job at a time. Rotate the CPU sets between orders, calibrate, warm up and alternate participants. The independent confirmation uses 11 rounds targeting 11 ms. The focused originals use nine rounds of 10 ms, controls seven rounds of 4 ms and isolated follow-ups 13 rounds of 15 ms. The original benchmark workload replay uses seven rounds targeting 10 ms per participant per order. Inputs, validation, process startup and JIT are outside the timing windows.

**Discovery.** Target seven rounds of 7 ms, five for long calls and three for the longest. The state survey uses an independent guard-page validation and seven rounds of 5 ms per side in each order. Worker2 first requires a 60-second quiet window. Reject a whole round on a host monitor flag or observed compilation and require three surviving pairs per order. Retry noisy rows in isolation. Three persistent large calls used alternating blocks of five windows to avoid clock transitions. Recheck the same hashes and retain the original clean-round requirement. Both 10M floating `np.argsort` cases, excluded in the earlier study, qualified this time. Across the final worker2 studies, 989 of 260,476 paired rounds were excluded. These counts cover discovery and retries (287 of 27,348), layouts (571 of 211,428), confirmation (65 of 4,248), focused kernels and controls (53 of 16,234) and the three-group replay (13 of 1,218). They exclude earlier candidates. Every retained timing has at least three valid rounds per order.

**Scoring.** Use the best valid time on each side, with order-specific and median checks. Exclude cases below 1 µs on either side or above 20× on either host from the primary screen. Combine variants within tier, tiers within dtype, dtypes within operation and operations within group by geometric means. Give the two machines equal weight. A group's speedup is a geometric mean of the old/new time ratios on the same cases. It is independent of production workload frequencies.

| Runtime | Refreshed baseline SHA-256 | Candidate SHA-256 |
| --- | --- | --- |
| 8 | `0486ace05a01ec46b6f10fdff766c5f2bc71c0b2de94a7b1d950ebbc73b3ca26` | `6c7a582c423871bbd2bf42add3b7cf5caca17f3526dd567558235b72e6fb490e` |
| 10 | `21d0ebdd4335ff0cfe3466cd76b29b0865ccf8a3744fa12811d1a20a3c771c8e` | `a706b9bbb01d2a059a207d6e49ccac2b05fcfffdbc609f604b17722f40ce8880` |

The baseline engine was built at `2a5651f5`. The source tree for the library is identical at `3a99ae7e`. The benchmark workers use the same probe assembly per runtime on both sides. Reproduce rankings, group gains and focused fixtures with the [probe instructions](../../benchmark/layout/groups/README.md#journey5-refresh-after-arctan2). The local evidence archive under `outputs/resurvey15/journey5-60fb3478.zip` includes the engines, campaign scripts, raw timings, monitor data, oracle result files and a per-file SHA-256 manifest.

## Next work by priority

| Priority | Group | Next measurement and acceptance checks |
| --- | --- | --- |
| 1 | Hyperbolic | [Measured sinh, cosh and tanh across both hosts and runtimes](hyperbolic-journey5.md). Follow up on worker2 float64 cosh and the existing complex128 tanh differences. |
| 2 | Inverse trig | [Float64 arcsin measured on both hosts](dense-arcsin.md). Follow up on arccos, arctan and the float32 loops. Check exact endpoints, adjacent representable values, NaN handling and promotion. |
| 3 | Inverse hyperbolic | Start with the 10M float64 arctanh loss. Include tiny values, inputs just inside and outside ±1, and offset or broadcast views. |
| 4 | Exponential | [Measured exp, exp2 and expm1](exponential-journey5.md). Worker2 reached 1.164× on .NET 8 and 1.142× on .NET 10. Float32 expm1 remains the main gap. |
| 5 | Logarithms | [Measured log, log2, log10 and log1p on both hosts](logarithms-journey5.md). Worker2 reached 1.262× on .NET 8 and 1.323× on .NET 10. Large float32 and float64 log10 calls still trail NumPy there. |
| 6–7 | Complex FFT and real FFT | Profile specialized radices at 1000×1000, both transform directions and work-buffer traffic. Keep prime-radix, scaling and negative-stride controls. |
| 8 | Circular trig | Investigate the 10M float64 tangent path with large-argument reduction and values near poles. |
| 9 | Tensor products | Compare rectangular float32 matmul and tensordot on C, F and reversed axes. Preserve accumulation order, zero contractions and conjugation. |
| 10 | Powers and roots | Measure worker2 float64 cbrt and local float16 reciprocal. Check signed zero, subnormals, integer promotion and special values. |
| 11 | Partition | Profile int32 and int64 partition with ties, repeated pivots, boundary kth and noncontiguous axes. Check the multiset and both partitions. |
| 12 | Ranges and grids | Inspect index-grid filling and temporary allocation. Keep zero extents, sparse grids, shape and dtype checks. |
| 13 | Sort | Prioritize 10M float64 argsort by absolute cost, then repeated column broadcasts. Check stable ordering, ties, NaNs and index validity. |
| 14 | Unique | Separate value-only and count-producing paths. Check ordering, NaNs, signed zeros, inverse shape and counts. |
| 15 | Broadcast arithmetic | Measure scalar and row reuse independently. Cover singleton axes, zero strides, offset outputs, overlap and read-only inputs. |

For each next change, remeasure a frozen baseline and candidate on both hosts and runtimes. Track the original cases, representative controls, new boundary fixtures, the full oracle ledger and every repeated slowdown before integrating.
