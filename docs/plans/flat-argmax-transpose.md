# Transposed int32 flat argmax

Integrated on `journey5` after testing engine `8977eb0d` against `c0b0f69b` (engine `979a4f8f`). On worker2 .NET 10, the original 33 × 257 transpose went from **3.640 to 1.318 µs** per call, a **2.76×** speedup. The target improved in all 40 primary comparisons across both hosts and runtimes. The [previous argmin investigation](flat-argmin-pair.md#rechecks-and-limits) recorded this case as a regression on an unchanged argmax path.

## The original case

[ID 1232](flat-argmax-transpose-targets.csv) has byte strides (4, 132). There are 553 copies of the maximum. Both NumPy 2.4.2 and 2.5.4 return the first in logical C order, at row 0, column 76. An owning Fortran copy (ID 1231) has the same values and strides.

```python
import numpy as np

x = np.random.default_rng(123).integers(-7, 8, (33, 257), dtype=np.int32)
a = x.T.copy().T
assert np.count_nonzero(a == 7) == 553
assert [np.argmax(v) for v in (a, a[::-1], a[:, ::-1], a[::-1, ::-1])] == [76, 50, 15, 25]
```

Speedup is the previous NumSharp time divided by the new time. NPY/NS is NumPy divided by the new NumSharp time. Both use the best valid time per side across the two isolated passes. Higher is better. The two Windows calls finish in less than 1 µs after the change. They are direct observations for this input and are excluded from ranked totals.

| Target | Before µs | After µs | Speedup | NumPy µs | NPY/NS |
|---|---:|---:|---:|---:|---:|
| worker2 .NET 8 | 3.084 | 1.356 | 2.27× | 7.114 | 5.25× |
| worker2 .NET 10 | 3.640 | 1.318 | 2.76× | 7.199 | 5.46× |
| Windows .NET 8 | 1.485 | 0.498 | 2.99× | 3.759 | 7.55× |
| Windows .NET 10 | 1.503 | 0.492 | 3.05× | 3.751 | 7.62× |

The [isolated panel](flat-argmax-transpose-focus.csv) includes the Fortran copy, the two previous argmin cases and 15 data and layout variations. The full sweep places the same target among 3,890 matrix cases. The [fresh processes](flat-argmax-transpose-launches.csv) time only ID 1232, with four launches per runtime on worker2 and eight per runtime on Windows. The historical column compares the new code directly with the engine before the argmin work.

| Target | Forward | Swapped | Full sweep | vs. 0202fc46 | Fresh median | Fresh range |
|---|---:|---:|---:|---:|---:|---:|
| worker2 .NET 8 | 2.63× | 2.27× | 2.22× | 2.21× | 2.25× | 2.24–2.66× |
| worker2 .NET 10 | 2.65× | 2.78× | 2.22× | 2.67× | 2.25× | 2.23–2.28× |
| Windows .NET 8 | 2.96× | 3.04× | 3.02× | 3.01× | 3.06× | 3.03–3.41× |
| Windows .NET 10 | 3.05× | 3.00× | 2.90× | 2.99× | 2.95× | 2.76–3.22× |

The earlier worker2 .NET 10 sweep recorded 3.05 → 3.64 µs (0.84×) between `0202fc46` and `979a4f8f`. Two rechecks gave 0.83× and 0.84×. The normalized JIT listings for those revisions matched. Replaying that comparison on worker2 .NET 10 gave 0.996× and 0.993× in the [two orders](flat-argmax-transpose-worker2.csv). The earlier slowdown was sensitive to the run and its cause remains unresolved. The new implementation beat both references. The starting build took 3.640–3.659 µs in the two isolated passes and 3.021–3.039 µs in the four single-case launches. Even with that faster baseline, all four single-case gains exceeded 2.22×.

## Implementation and tie handling

NumPy's `_PyArray_ArgMinMaxCommon` and the integer loops in `argfunc.dispatch.c.src` define the flattened order and first-index rule. [The engine](../../src/NumSharp.Core/Backends/Default/Math/Reduction/Default.Reduction.ArgFlat.cs) keeps that order while reading adjacent rows directly from the view. The old column loop tested whether any row in an eight-row block could improve the best value, then rescanned every row of each qualifying block.

- The existing AVX2 matrix dispatcher selects `FoldInt32MaxColumns` only for flat signed int32 maxima with two surviving axes, 16 or more rows, 16–1,024 columns, row step ±1 and absolute column step above three. Axis reductions, other dtypes, argmin and the existing fallbacks keep their paths.
- A maximum of `int.MaxValue` among the first eight logical values can end the search immediately. Otherwise eight SIMD lanes track eight row maxima. Four columns are reduced together to shorten the dependency chain. The last vector stays within the view, overlapping the preceding rows when needed.
- Improving rows are visited in increasing logical order, including when row addresses decrease. A tie never replaces an earlier winner. A final scan of the winning row finds the first matching column in either stride direction. The flat index is `row * columns + column`. No array copy or scratch allocation is required.

Disassembly of the timed function on both hosts and runtimes shows signed vector maxima (`vpmaxsd`), comparisons (`vpcmpgtd`) and bit scans for both row directions.

## Matrix and controls

The [matrix](../../benchmark/layout/simd/matrix.py) reproduced all 6,594 existing input and output signatures on both hosts and runtimes. It adds 630 cases covering 18 shapes, five layouts and seven value patterns. Each sweep checks 3,890 2D integer, Boolean and Char cases, including 20 empty inputs without timings. On each host and runtime, 542 enter the new path. Of these, 75 finish in the prefix and 467 reach the vector loop. An additional 235 int32 argmax cases exercise existing paths.

The [grouped measurements](flat-argmax-transpose-groups.csv) report medians of per-case ratios. The median check uses median round times in each order. Ranked results require at least 1 µs on all three sides in both passes, exclude Char proxies and exclude NPY/NS above 20. The timed column includes shorter calls.

| Target | Faster / timed | Gain | Median check | Faster / ranked | Ranked gain | Ranked NPY/NS |
|---|---:|---:|---:|---:|---:|---:|
| worker2 .NET 8 | 511/542 | 1.27× | 1.28× | 270/270 | 2.08× | 5.13× |
| worker2 .NET 10 | 505/542 | 1.24× | 1.24× | 258/259 | 2.08× | 5.27× |
| Windows .NET 8 | 511/542 | 1.52× | 1.51× | 66/66 | 2.32× | 5.37× |
| Windows .NET 10 | 473/542 | 1.51× | 1.36× | 89/91 | 2.12× | 5.55× |

The pattern and layout columns below include all 542 calls on the new path. Each column covers its own subset. The last column covers ranked cases outside this path.

| Target | Cross-row ties | Full range | Rising | Falling | Early | Last | All INT_MIN |
|---|---:|---:|---:|---:|---:|---:|---:|
| worker2 .NET 8 | 1.95× | 2.27× | 1.97× | 1.17× | 1.01× | 2.05× | 1.17× |
| worker2 .NET 10 | 1.96× | 2.35× | 1.99× | 1.13× | 1.01× | 2.10× | 1.13× |
| Windows .NET 8 | 2.48× | 2.97× | 2.45× | 1.32× | 1.01× | 2.38× | 1.33× |
| Windows .NET 10 | 2.28× | 2.81× | 2.23× | 1.29× | 0.99× | 2.28× | 1.25× |

| Target | Transpose | F copy | Flip rows | Flip columns | Flip both | Padded | Controls |
|---|---:|---:|---:|---:|---:|---:|---:|
| worker2 .NET 8 | 1.26× | 1.49× | 1.27× | 1.27× | 1.26× | 1.23× | 1.00× |
| worker2 .NET 10 | 1.24× | 1.47× | 1.22× | 1.24× | 1.23× | 1.24× | 1.00× |
| Windows .NET 8 | 1.53× | 1.68× | 1.50× | 1.52× | 1.52× | 1.49× | 1.00× |
| Windows .NET 10 | 1.52× | 1.76× | 1.50× | 1.45× | 1.49× | 1.60× | 1.00× |

Overall, 2,000 of 2,168 timed measurements and **683 of 686 ranked measurements** on the new path improved. All 2,168 finished faster than NumPy on the same inputs. The one ranked loss on worker2 .NET 10 was a padded 33 × 513 descending matrix (ID 7209). It took 2.811 → 2.814 µs, about 3 ns slower. The two rechecks gave 0.999× and 1.014×.

On Windows .NET 10 the two slower ranked cases had every value equal to `int.MinValue`. ID 6709 (33 × 1,024) took 3.045 → 3.254 µs and ID 6828 (33 × 513, reversed rows) took 1.565 → 1.570 µs. Median-time gains were 1.16× and 1.22×. Both improved in both isolated orders at 1.10–1.18×, and the longer checks measured 1.05–1.19×.

Early exits do little work. For example, the Windows .NET 10 sweep measured 0.82× for ID 6735 and 0.67× for ID 7148. Their median-time ratios were 0.98× each. [Four more launches](flat-argmax-transpose-prefix.csv) with just these two inputs at 17 rounds of 12 ms gave median speedups of 1.04× and 1.01× on .NET 10 and 0.98× and 1.01× on .NET 8. These sub-microsecond calls show no consistent gain.

### Control rechecks

We flagged calls taking at least 1 µs on both managed builds when best and median gains were below 0.90× in both orders. The [Windows](flat-argmax-transpose-controls.csv) and [worker2](flat-argmax-transpose-worker2.csv) rechecks compare both launch orders and each build against itself. The [additional Windows runs](flat-argmax-transpose-neighbors.csv) repeat the transpose, its Fortran copy, the previous argmin cases and ID 1303 in eight more launches per runtime. [Longer rechecks](flat-argmax-transpose-rechecks.csv) include the six slowest ranked controls by speedup on each Windows runtime, the two layouts of the target and five int32 edge cases. These measurements are separate from the original sweep.

No case using the new path met the flag criterion. No Windows control did either. Worker2 .NET 8 flagged ID 1304, an offset 1,170 × 7 int32 argmax. Both rechecks gave 1.01×. Worker2 .NET 10 flagged ID 1958, a 127 × 513 stride-two int64 argmin. Its sweep was 18.755 → 22.214 µs (0.84×) and both first rechecks gave 0.91×. The two same-build comparisons were 1.24× and 1.15×.

Across [eight further launches on worker2 .NET 10](flat-argmax-transpose-worker2-repeats.csv), ID 1958 ranged from 0.87× to 1.20× with a 1.05× median. The normalized JIT listings of its int64 dispatcher and row loop matched the starting build on both runtimes. The slow readings did not persist. In the same launches, the median gain for ID 7209 was 1.006×. The original target gained 2.24–2.68×.

## Correctness and oracle

| Check | worker2 | Windows |
|---|---|---|
| Fixed cases per runtime | 7,224 × five CPU configurations | 7,224 × three CPU configurations |
| Guarded widths 2–1,025 | 73,728 views per runtime | 73,728 views per runtime |
| Randomized guard-page checks | 5,040 per runtime and configuration | 5,040 per runtime and NumPy version |
| Focused guard pages | 81 unit and 7 oracle tests per runtime and configuration | 81 unit and 7 oracle tests per runtime and configuration |
| FuzzMatrix | 245 passed and 34 skipped per run in ten runs | 279 passed per runtime |
| Companion oracle | Run on Windows | 185 passed per runtime |
| CI-filtered unit suite | Focused tests only | 24,613 passed on .NET 8 and 24,619 on .NET 10, nine skips each |

NumPy 2.5.4 is pinned on `journey5`. An independent NumPy 2.4.2 replay agreed on 7,194 exact scalar int64 answers and 30 empty-input errors across the 15 storage types. Char uses uint16 and Decimal uses exactly representable test values with a float64 reference. Both NumPy versions generated identical width fixtures, with 147,456 matching indices per host and runtime. All 14 randomized runs matched for both operations, including shape, logical input bytes, nontrivial strides, writeability, dtype, `keepdims` and output identity. The cases include offsets, negative strides, read-only broadcasts and unaligned views. Windows rejected non-native byte order at construction in both builds, outside this kernel's scope.

A separate guard-page check makes every logical position the first maximum in 16 × 16, 17 × 17, 23 × 31 and 33 × 33 arrays in four orientations. Of 9,388 positions per host and runtime, 9,372 have a competing maximum. It varies padding, alignment, writeability and signed limits, including winners one step above `int.MinValue`. Both NumPy versions and all four managed runs agree on the input and index digest.

The [unit test](../../test/NumSharp.Tests/Backends/Kernels/FlatArgViewTests.cs) puts `int.MaxValue` in excluded padding, ends the view at the allocation boundary and checks tails, cross-row ties, all-minimum values and reversals against the fallback. The [new FuzzMatrix test](../../test/NumSharp.Tests.Oracle/Fuzz/FlatArgViewOracleTests.cs) places equal maxima in competing logical rows and columns and checks four orientations. It passed in every run. All existing worker2 outcomes matched the prior revision by test name. The 34 skipped tests ran successfully on Windows. The Windows unit filter excludes OpenBugs and HighMemory.

## Timing protocol

The [flat arg harness](../../benchmark/layout/simd/README.md#flat-argmax-and-argmin) used byte-identical probes for the three frozen Release engines per framework. Each timed case checks input and output against NumPy. Three processes share a CPU set and rotate execution order by round. Preparation, warm-up and calibration are excluded. Tiered compilation and ReadyToRun are disabled. The second comparison swaps managed binaries and reverses traversal. Isolated and historical tests used 13 rounds at 8 ms per side, fresh launches used 15 at 10 ms, and each broad pass used eight at 3 ms.

Windows ran on an i9-13900K with two P-cores per worker and .NET 8.0.34 and 10.0.1. Worker2 ran on Linux CT 905 on a Xeon Platinum 8269CY with .NET 8.0.34 and 10.0.15. Its isolated passes used cores 13 and 15 separately, with cores 8, 10, 13, 15, 17 and 22 for the full matrix. Performance uses stock SIMD. Both machines also verified correctness with AVX disabled and with all hardware intrinsics disabled. Worker2 additionally checked a 512-bit preference and disabled AVX-512, verifying the active CPU features in each process.

All worker2 timings started after the last oracle test finished. For the return pass, the first grading used the requested CPU order before the harness rotated assignments. Regrading used the CPU recorded in each launch log. Two superseded diagnostic passes of 651 cases each are in the archive and excluded from the comparison. The monitor left fewer than three valid rounds in 2,062 individual observations, so those observations alone were replaced using separate monitored runs of ten rounds at 4 ms. The original target never required a replacement.

The final check matched 19,306 worker2 case records to CPU assignments across 44 runs. The monitor rejected 16,549 of 162,526 rounds across all runs, including diagnostic runs. It recorded 16,494 sibling-thread flags, 47 gaps in monitoring and 12 clock flags. Flags can overlap. Every retained measurement had at least seven valid rounds.
