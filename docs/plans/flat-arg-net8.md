# Flat argmax and argmin on short Complex rows and strided 64-bit vectors

19 December 2026 · [Performance plan](default-engine-performance.md) · [First view implementation](flat-arg-views.md)

The [first view implementation](flat-arg-views.md#layouts-and-controls) left 18 short Complex cases and eight 4,099-element signed and unsigned vector cases to investigate on .NET 8. This pass uses those exact 26 IDs. The baseline is the engine on journey5 at `18143965`, built from `c3f0a679`. The revised engine is `424512c4`.

## Previously slower cases

All 26 prior cases were faster on both hosts, including after reversing the .NET 8 process order and comparing with the older pre-view build. The smallest isolated .NET 8 gain against the current baseline was 1.55× on Windows and 1.65× on worker2 for integer vectors, and 1.73× and 1.59× for short Complex rows.

Speedup is the previous NumSharp time divided by the new time. The median of the individual case ratios gives each case equal weight. The isolated comparison uses one CPU set and separate warmed processes. The median-time check uses each side’s median warm time. The full sweep uses the best time for each side across the two orders.

| Target | Group | Faster | Isolated gain | Median-time check | Full sweep gain | Below 1 µs |
|---|---|---:|---:|---:|---:|---:|
| worker2 .NET 8 | Complex | 18/18 | 1.75× | 1.75× | 1.62× | 0 |
| worker2 .NET 8 | Integers | 8/8 | 2.86× | 2.77× | 2.69× | 2 |
| Windows .NET 8 | Complex | 18/18 | 2.16× | 2.15× | 2.09× | 0 |
| Windows .NET 8 | Integers | 8/8 | 1.70× | 1.68× | 1.75× | 8 |
| worker2 .NET 10 | Complex | 18/18 | 2.04× | 2.04× | 2.07× | 0 |
| worker2 .NET 10 | Integers | 8/8 | 3.64× | 3.38× | 3.40× | 2 |
| Windows .NET 10 | Complex | 18/18 | 2.33× | 2.29× | 2.32× | 0 |
| Windows .NET 10 | Integers | 8/8 | 1.87× | 1.98× | 1.68× | 8 |

The table includes the original cases even when a time is below 1 µs. The last column counts those cases in the isolated run. Treat their gains as indicative. The [larger-vector results](#larger-vectors-and-additional-controls) use the ordinary timing threshold.

### Check against the older release

On .NET 8 we also swapped the process launch order and CPU set. The historical comparison uses the release that preceded the first noncontiguous optimization (`917c0f32`, identical engine sources at `4d9da766`). All gains use old/new even when the probe roles are swapped.

| Host | Group | Current baseline | Swapped roles | Pre-view baseline | Faster than pre-view |
|---|---|---:|---:|---:|---:|
| worker2 | Complex | 1.75× | 1.74× | 1.30× | 18/18 |
| worker2 | Integers | 2.86× | 2.99× | 2.98× | 8/8 |
| Windows | Complex | 2.16× | 2.08× | 2.07× | 18/18 |
| Windows | Integers | 1.70× | 1.80× | 1.75× | 8/8 |

### Before and after on .NET 8

Times are microseconds per call. The offset Complex views have 546 rows of 15 values. Step means every second sample. Reverse means stride −1. NPY/NS divides NumPy time by the new NumSharp time, so larger than one favors NumSharp. † marks a sub-microsecond time.

| Host | Dtype | Function | Layout | Before | After | Speedup | NumPy | NPY/NS |
|---|---|---|---|---:|---:|---:|---:|---:|
| worker2 | complex128 | argmax | offset | 32.234 | 18.464 | 1.75× | 24.894 | 1.35× |
| worker2 | complex128 | argmin | offset | 32.447 | 18.514 | 1.75× | 26.721 | 1.44× |
| worker2 | int64 | argmax | step | 6.241 | 2.061 | 3.03× | 4.324 | 2.10× |
| worker2 | int64 | argmin | reverse | 5.171 | 2.123 | 2.44× | 4.054 | 1.91× |
| worker2 | uint64 | argmax | step | 3.411 | 1.957 | 1.74× | 4.321 | 2.21× |
| worker2 | uint64 | argmin | reverse | 5.758 | 0.575 | 10.02× † | 4.060 | 7.07× |
| Windows | complex128 | argmax | offset | 11.249 | 5.968 | 1.88× | 16.030 | 2.69× |
| Windows | complex128 | argmin | offset | 11.845 | 5.124 | 2.31× | 16.030 | 3.13× |
| Windows | int64 | argmax | step | 1.479 | 0.955 | 1.55× † | 2.677 | 2.80× |
| Windows | int64 | argmin | reverse | 1.526 | 0.842 | 1.81× † | 2.793 | 3.32× |
| Windows | uint64 | argmax | step | 1.596 | 0.921 | 1.73× † | 2.893 | 3.14× |
| Windows | uint64 | argmin | reverse | 1.565 | 0.234 | 6.68× † | 2.873 | 12.26× |

[Isolated timings and launch-order controls](flat-arg-net8-focus.csv) · [Original cases in both full passes](flat-arg-net8-screen.csv)

## Larger vectors and additional controls

For each target the full sweep ran 1,838 input cases in both orders. Six empty-input cases were checked for errors and excluded from timing. This table covers 440 Complex cases with 2–63 elements per row and 60 cases per integer dtype at 65,537 elements. Keep only rows with at least three valid rounds per pass, all sides at or above 1 µs and NPY/NS ≤20 in both passes. The denominator is the number left after these filters. The median-time check uses the average of the two per-pass ratios of median times per case, then the median across cases.

| Target | Dtype | Faster / ranked | Speedup | Median-time check | NPY/NS |
|---|---|---:|---:|---:|---:|
| worker2 .NET 8 | Complex128 | 440/440 | 1.62× | 1.66× | 1.29× |
| worker2 .NET 8 | int64 | 55/60 | 1.44× | 1.49× | 1.69× |
| worker2 .NET 8 | uint64 | 54/55 | 1.57× | 1.54× | 1.69× |
| Windows .NET 8 | Complex128 | 440/440 | 2.25× | 2.13× | 4.18× |
| Windows .NET 8 | int64 | 56/60 | 1.73× | 1.65× | 2.60× |
| Windows .NET 8 | uint64 | 50/55 | 1.56× | 1.58× | 2.62× |
| worker2 .NET 10 | Complex128 | 440/440 | 1.91× | 1.91× | 1.98× |
| worker2 .NET 10 | int64 | 58/60 | 1.77× | 1.74× | 1.72× |
| worker2 .NET 10 | uint64 | 52/55 | 1.78× | 1.74× | 1.72× |
| Windows .NET 10 | Complex128 | 440/440 | 2.38× | 2.22× | 4.33× |
| Windows .NET 10 | int64 | 56/60 | 1.58× | 1.80× | 3.08× |
| Windows .NET 10 | uint64 | 50/55 | 1.57× | 1.75× | 3.06× |

The following .NET 8 results separate the 65,537-element cases by stride. Parentheses give the ranked count. The harness checks random data across the full integer range, small ranges, monotone sequences, ties and late winners. NumPy and NumSharp read matching physical layouts.

| Host | Stride | int64 | uint64 |
|---|---:|---:|---:|
| worker2 | 2 | 3.07× (10) | 2.55× (10) |
| worker2 | −1 | 3.02× (10) | 2.81× (10) |
| worker2 | −2 | 2.93× (8) | 2.38× (7) |
| worker2 | 3 | 1.32× (8) | 1.15× (7) |
| worker2 | −3 | 1.39× (8) | 1.16× (7) |
| worker2 | 7 | 1.00× (8) | 1.00× (7) |
| worker2 | −7 | 1.00× (8) | 1.00× (7) |
| Windows | 2 | 1.81× (10) | 1.75× (10) |
| Windows | −1 | 2.06× (10) | 1.92× (10) |
| Windows | −2 | 2.14× (8) | 1.84× (7) |
| Windows | 3 | 1.62× (8) | 1.42× (7) |
| Windows | −3 | 1.77× (8) | 1.53× (7) |
| Windows | 7 | 1.08× (8) | 1.00× (7) |
| Windows | −7 | 1.08× (8) | 1.09× (7) |

### Neighboring paths

The [integer matrix follow-up](flat-arg-2d.md) rechecks the eight flagged cases below and four neighbors on both hosts.

The following inputs retain the existing dispatch. The last column covers multidimensional int64 and uint64 rows. Each entry gives the median gain and ranked count.

| Target | C-contiguous | Complex width 64 | 64-bit integer rows |
|---|---:|---:|---:|
| worker2 .NET 8 | 1.00× (36) | 1.00× (48) | 1.00× (132) |
| Windows .NET 8 | 1.00× (35) | 1.00× (48) | 0.99× (132) |
| worker2 .NET 10 | 1.00× (36) | 1.00× (48) | 1.00× (132) |
| Windows .NET 10 | 0.99× (35) | 1.00× (48) | 1.00× (132) |

The stride-seven integer cases were close to even. On .NET 8 the median across ranked 65,537-element integer cases was 1.52× on worker2 (109 of 115 faster) and 1.70× locally (106 of 115 faster). None of the changed paths with both managed times at least 1 µs ran below 0.90× on both the best and median times in both sweeps.

Eight two-dimensional integer controls outside the new paths did meet that slowdown criterion. On worker2 the three flagged cases repeated at 0.99–1.01× on two cores. The four Windows .NET 10 cases repeated at 0.99–1.34×. On Windows .NET 8, case 1916 (step-two int64 argmin, 2,730 × 3) remained slower at 0.86× and 0.93×. Two additional Windows .NET 10 uint64 step-two controls (2047 and 2051) varied from 1.37–2.29× in the full screen to 0.40–0.71× in isolation. The baseline and candidate disassembly for these Windows control folds agreed after normalizing addresses. The cause of that timing variation remains open. The two-dimensional cases are retained in the full ledger and excluded from the one-dimensional vector claims.

## What changed

* [The flat-view engine](../../src/NumSharp.Core/Backends/Default/Math/Reduction/Default.Reduction.ArgFlat.cs) uses two 128-bit loads to test a pair of Complex values when the run has fewer than 64 elements and the runtime accelerates 256-bit vectors. It can skip both if their real parts strictly lose with ordered imaginary components, or if neither component of either value beats the current winner. Unordered comparisons always reach the scalar lexicographic rule. The odd final sample observes the same real bound. The first NaN in either component wins.
* A rank-one int64 or uint64 view with nonzero stride needs no multidimensional cursor. AVX2 tests groups of 16 logical samples for a possible improvement. Reversed unit-stride blocks load directly. Stride two uses the even lanes of paired loads. Wider strides load only the four requested lanes. A possible hit is checked in logical order, preserving the first equal index. The scalar path covers lengths below 18 and machines without AVX2.
* The first and last samples stay outside the integer block loop so the extra lane in a stride-two load cannot cross the allocation boundary. If the final value beats the first, a bound one representable integer short of the endpoint keeps an earlier tie eligible. Monotone inputs can now skip whole blocks. The initial Complex bound uses the better endpoint real part, with the imaginary component checked for NaN even on an otherwise losing value.
* The first pilot lost time on increasing and decreasing sequences and on Complex ties. The expanded probe caught an additional stride-three slowdown in the initial scalar fallback. The final code gathers wider strides into the same vector comparison. No full-array temporary, new thread, public API or CPU width policy is involved.

## Verification

The pinned NumPy 2.5.4 and an independent 2.4.2 replay agreed on all 4,874 fixtures. There were 4,844 exact int64 index exports and 30 empty-input refusals. The 15 storage types use the same numeric conventions as the prior audit, with uint16 for Char and exactly representable float64 values for Decimal. The implementation changes concern Complex128, int64 and uint64. Only x64 hosts were measured.

| Check | worker2 | Windows |
|---|---|---|
| Deterministic fixtures | 4,874 per runtime in five configurations | 4,874 per runtime in three configurations |
| Randomized guard-page fixtures | 3,600 per runtime and configuration | 3,600 per runtime with each NumPy version |
| Focused guard-page tests | 76 unit and 4 oracle tests per runtime and configuration | 76 unit and 4 oracle tests per runtime and configuration |
| FuzzMatrix | 242 passed, 34 skipped in each of ten runs | 276 passed per runtime |
| Companion oracle tests | Windows gate | 185 passed per runtime |
| CI-filtered unit tests | Focused tests only | 24,608 passed on .NET 8 and 24,614 on .NET 10, nine skips each |

The 34 Linux skips matched the prior worker2 .NET 10 audit by name in every mode on both runtimes. Those tests ran on Windows. Both new tests passed in every configuration.

The [unit tests](../../test/NumSharp.Tests/Backends/Kernels/FlatArgViewTests.cs) include ignored gap values, endpoint ties, signed and unsigned limits and strides ending at the last buffer element. The [differential tests](../../test/NumSharp.Tests.Oracle/Fuzz/FlatArgViewOracleTests.cs) use full-width wrapping input words, arbitrary positive and negative strides, row reversals and real and imaginary NaNs. The independent randomized driver checks both indices, input preservation, shape, nontrivial strides, dtype, keepdims, out and writeability.

Worker2 ran Linux in CT 905 on a Xeon Platinum 8269CY. A private .NET 8.0.34 runtime was staged alongside .NET 10.0.15 for this run and removed after verification. Windows ran .NET 8.0.34 and 10.0.1 on an i9-13900K. Stock, AVX-off and hardware-intrinsics-off were checked on both hosts. Worker2 also ran 512-bit preferred and AVX-512-disabled. On .NET 8, `DOTNET_EnableAVX512=0` alone left AVX512F and BW active. [The harness](../../benchmark/layout/simd/audit.py) now disables AVX512F as well. The final worker headers confirm both features off. JIT disassembly on both hosts includes packed comparisons for doubles and 64-bit integers and even-lane unpacking on .NET 8.

## Reproduction

Use the [flat reduction harness](../../benchmark/layout/simd/README.md#flat-argmax-and-argmin) with the same probe binary and separately built Release engines. Take the 26 original IDs from the isolated CSV. The complete timing set comprises the three affected dtypes in the flat matrix. The library-wide SIMD audit IDs and the original flat IDs 0–3,801 stay fixed. The 1,072 appended cases stress block boundaries, wide strides, ordered data, ties, imaginary comparisons, infinities and late NaNs.

The timing driver verifies signatures before timing and rotates NumPy, baseline and candidate order within each round. Each sweep runs eight calibrated rounds at 3 ms per side. The return sweep reverses traversal and swaps the managed processes. Isolated .NET 8 measurements use 13 rounds at 8 ms per side. .NET 10 uses 11 at 7 ms. Timing uses stock dispatch, tiering and ReadyToRun disabled. Preparation, input hashing, tracing and transfer sit outside the measured loop.

On Windows each worker and its NumPy twin share a pair of P-cores. On worker2 the isolated comparisons use core 13 and the reversed-role pass uses 15. The broader sweep assigns one worker each to cores 8, 9, 10, 13, 15, 17, 19 and 22. The host interference monitor rejected 3,845 complete rounds. Only cases with fewer than three clean rounds were repeated. The retries covered 22 forward .NET 8 cases and 229 cases per return sweep after sibling-thread interference. They used cores 13 or 8, 10, 13, 15 and 17, with ten 4 ms rounds. All 480 replacement IDs matched the rejected set exactly. The original measurements remain in the archive. Every timed result used at least 6 accepted rounds.
