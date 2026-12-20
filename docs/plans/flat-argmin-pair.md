# Flat argmin on offset uint32 and column-contiguous int8

19 December 2026 · [Performance plan](default-engine-performance.md) · [Previous measurements](flat-arg-2d.md#checks-on-slower-and-unchanged-cases)

## The two cases

Both cases improved in every direct comparison on both hosts and runtimes. The two isolated orders, both broad sweeps and the independent launches gave 80 wins in 80 comparisons. On worker2 .NET 10, the isolated speedups were **1.26× for uint32** and **1.65× for int8**. On Windows .NET 10 they were **1.43× and 1.79×**.

The baseline is journey5 at `905ece2e` using the engine built at `0202fc46`. The updated engine is `979a4f8f`. An additional comparison uses `424512c4`, the engine from before the wider matrix optimization.

- **1717** is a 33 × 257 uint32 view starting one element into each 258-element row. The only logical zero is the last value. NumPy returns 8,480.
- **4978** is a Fortran-order 546 × 15 int8 matrix with values sampled across the full dtype range using NumPy's `default_rng(345)`. Its first −128 in C order is at row 26, column 8. NumPy returns 398.

| Target | Dtype | Before µs | After µs | Speedup | NumPy µs | NPY/NS |
|---|---:|---:|---:|---:|---:|---:|
| worker2 .NET 8 | uint32 | 1.660 | 1.224 | 1.36× | 3.892 | 3.18× |
| worker2 .NET 8 | int8 | 0.982 | 0.660 | 1.49× | 9.903 | 15.01× |
| worker2 .NET 10 | uint32 | 1.488 | 1.183 | 1.26× | 3.664 | 3.10× |
| worker2 .NET 10 | int8 | 1.079 | 0.654 | 1.65× | 9.866 | 15.09× |
| Windows .NET 8 | uint32 | 0.719 | 0.511 | 1.41× | 2.779 | 5.44× |
| Windows .NET 8 | int8 | 0.441 | 0.261 | 1.69× | 4.669 | 17.91× |
| Windows .NET 10 | uint32 | 0.696 | 0.485 | 1.43× | 2.702 | 5.57× |
| Windows .NET 10 | int8 | 0.440 | 0.246 | 1.79× | 4.470 | 18.17× |

Each time is the best accepted warm time across two isolated process orders, in microseconds per call. Speedup is the old time divided by the new time. NPY/NS is NumPy time divided by the new time. Higher is better for both ratios. Both fixed IDs stay in this table at all durations. Treat fractions of a microsecond as sensitive to launch order and clock variation.

## Independent runs

| Target | Dtype | Forward | Swapped | Full sweep | vs. 424512c4 | Fresh launch median | Fresh launch range |
|---|---:|---:|---:|---:|---:|---:|---:|
| worker2 .NET 8 | uint32 | 1.35× | 1.37× | 1.35× | 1.35× | 1.34× | 1.33–1.35× |
| worker2 .NET 8 | int8 | 1.47× | 1.64× | 1.50× | 1.60× | 1.63× | 1.45–1.67× |
| worker2 .NET 10 | uint32 | 1.26× | 1.26× | 1.30× | 1.31× | 1.24× | 1.22–1.26× |
| worker2 .NET 10 | int8 | 1.64× | 1.66× | 1.60× | 1.65× | 1.64× | 1.61–1.66× |
| Windows .NET 8 | uint32 | 1.44× | 1.28× | 1.37× | 1.51× | 1.43× | 1.38–1.47× |
| Windows .NET 8 | int8 | 1.69× | 1.78× | 1.68× | 1.83× | 1.92× | 1.59–2.00× |
| Windows .NET 10 | uint32 | 1.44× | 1.39× | 1.45× | 1.33× | 1.44× | 1.39–1.48× |
| Windows .NET 10 | int8 | 1.95× | 1.79× | 1.70× | 1.80× | 1.81× | 1.57–2.01× |

The full sweep uses both process orders among 3,260 cases. The historical column compares the candidate directly with the engine that preceded the 2D changes. The last two columns use an additional four launches per runtime on worker2 and eight on Windows. These independent runs are separate from the main table.

[Target timings](flat-argmin-pair-targets.csv) · [Both orders and historical comparison](flat-argmin-pair-focus.csv) · [Independent runs](flat-argmin-pair-launches.csv)

## Why these paths help

NumPy's `_PyArray_ArgMinMaxCommon` uses a logical C-order ravel for a flat reduction. The [managed engine](../../src/NumSharp.Core/Backends/Default/Math/Reduction/Default.Reduction.ArgFlat.cs) works directly on the view with its original offset and strides. Both changes are within the existing AVX2 matrix path and preserve the first logical index on a tie.

**Forward uint32 rows.** The row path already uses a bound derived from the corners. When it is one, either the first value is one or a corner is known to be zero. Only a zero can improve the bound. For unit inner stride and 32–1,024 columns, the engine computes packed unsigned minima across the row, then uses `IndexOf` only on the first row that contains zero. The last vector ends at the last logical element, so a zero in the padding cannot win. If no zero exists, index zero was the first minimum. This also covers padded and stepped outer rows.

**Column-contiguous int8.** A vector in the column path holds the same column from 32 adjacent rows. Reducing four columns at a time gives a minimum for each row. When a lane reaches −128, a bit mask selects the first such row in logical order. For a negative row stride, count from the high end of the mask. Scanning that one row finds the first tied column even with a negative column stride. Without −128, ordinary strict comparisons and C-order scans still resolve possible improvements. The initial prefix, overlapping final block and fallback for fewer than 64 rows remain in place. Widths two and three keep the earlier column scan. On wider matrices, a mask rules out rows whose minimum cannot beat the bound.

A prototype that called `IndexOf` on every row ran at 0.78× on worker2 .NET 10. A 512-bit screening prototype reached 1.18× versus 1.26× for 256 bits in the exploratory runs. The final implementation uses the 256-bit screen. JIT listings from both hosts and runtimes show unsigned dword and signed byte minima (`vpminud`, `vpminsb`) and mask extraction. Inputs without AVX2 continue through the previous paths. Both hosts are x64. ARM was not measured.

## Neighboring inputs

The benchmark adds 420 cases. These vary width and height near dispatch boundaries, use first and early winners, last winners, ties, arrays without the absolute minimum and full-range random values. Layouts include offset rows, padded rows, outer steps, Fortran order and reversed transposes. Other inputs cover broadcasts, both stride signs, non-unit inner steps, unaligned buffers and changes to alignment and writeability flags. The original 6,174 correctness IDs keep their meanings.

The 3,260-case timing set contains 20 empty arrays tested for errors. The two new paths apply to 125 uint32 and 149 int8 inputs per target. Classification uses the actual generated data, strides and prefix checks. Cases that return before reaching either path stay in the controls.

| Target | Dtype | Faster / timed | Gain | Median check | Faster / ranked | Ranked gain | Ranked NPY/NS |
|---|---:|---:|---:|---:|---:|---:|---:|
| worker2 .NET 8 | uint32 | 112/125 | 1.19× | 1.18× | 35/35 | 1.42× | 3.36× |
| worker2 .NET 8 | int8 | 144/149 | 1.21× | 1.23× | 13/13 | 1.18× | 14.23× |
| worker2 .NET 10 | uint32 | 108/125 | 1.11× | 1.12× | 35/35 | 1.29× | 3.30× |
| worker2 .NET 10 | int8 | 136/149 | 1.22× | 1.22× | 12/13 | 1.09× | 14.50× |
| Windows .NET 8 | uint32 | 115/125 | 1.16× | 1.19× | 6/6 | 1.49× | 4.45× |
| Windows .NET 8 | int8 | 142/149 | 1.22× | 1.22× | 5/5 | 1.14× | 17.76× |
| Windows .NET 10 | uint32 | 105/125 | 1.15× | 1.18× | 6/6 | 1.46× | 4.45× |
| Windows .NET 10 | int8 | 145/149 | 1.25× | 1.23× | 5/5 | 1.14× | 17.48× |

Timed counts include fast calls. The median check takes the median across cases of the average of each case's two ratios of median round times. Ranked comparisons require at least three valid rounds per pass, all three times at or above 1 µs and NPY/NS at or below 20× in both passes. Dashes mean no qualifying comparison. Char uses a uint16 proxy and is excluded from the native integer speed claims.

| Target | Absent | Last | Tied | Full range | Unchanged controls |
|---|---:|---:|---:|---:|---:|
| worker2 .NET 8 | 1.16× | 1.53× | 1.11× | 1.48× | 1.00× |
| worker2 .NET 10 | 1.07× | 1.49× | 1.09× | 1.57× | 1.00× |
| Windows .NET 8 | 1.13× | 1.52× | 1.09× | 1.66× | 1.00× |
| Windows .NET 10 | 1.11× | 1.52× | 1.12× | 1.70× | 1.00× |

The pattern columns are medians over all timed cases on the two new paths, with the indicated input pattern. The controls column uses ranked inputs outside both paths, including the other integer dtypes, Boolean, dense arrays and argmax. [Timing groups and counts](flat-argmin-pair-groups.csv)

### Rechecks and limits

The [transposed int32 argmax follow-up](flat-argmax-transpose.md) revisits case 1232 on both machines and runtimes.

The 546 × 33 reversed transpose without a representable minimum (ID 6567) was slower on worker2 .NET 8 with a serial chain of column minima in development. The final build reduces columns in groups of four. Its gain in the full comparison was 1.16× on worker2 .NET 8, 1.13× on worker2 .NET 10, 1.13× on Windows .NET 8 and 1.11× on Windows .NET 10.

The first candidate, `efad1fd8`, reduced all column widths. This slowed ID 438, a 4,096 × 2 int8 Fortran view, to 0.84× on worker2 .NET 10. The isolated repeat was 0.86×. The final code dispatches the case with at least four columns before the shared column method, leaving the original method intact for widths two and three. An intermediate placement inside that method (`572d786f`) ran at 0.81× on the two-column local .NET 8 control in eight further launches. The final full sweep measured 1.00× on both worker2 runtimes, 1.01× on Windows .NET 8 and 0.98× on Windows .NET 10. The local median across eight more fresh launches per runtime was 0.98× and 0.99× respectively. The JIT listings of the narrow column loop matched the baseline on Windows after normalizing addresses. [Fresh launches for narrow views](flat-argmin-pair-narrow.csv)

On the two changed paths, 1,007 of 1,096 timed comparisons improved, including 117 of 118 ranked comparisons. The exception was a 127 × 513 Fortran-order int8 input on worker2 .NET 10 (ID 481). The old and new times were 2.588 and 2.592 µs, a difference of about 4 ns. The median-time check was 1.008×.

The median gain across unchanged ranked controls was 1.00× everywhere. A control was flagged when both managed times were at least 1 µs and both best and median ratios were below 0.90× in both sweeps. No input on a changed path met that criterion. The final Windows .NET 8 controls that did were 1794 and 5363. They repeated at 0.93–1.00× and 1.10–1.22× respectively. No Windows .NET 10 control met it. Worker2 flagged 1232 on both runtimes and 4927, 5072 and 5104 on .NET 10. The [worker2 rechecks](flat-argmin-pair-worker2.csv) put 4927, 5072 and 5104 between 0.99× and 1.00×. Case 1232, a transposed 33 × 257 int32 **argmax**, repeated at 0.99× on .NET 8. On .NET 10 it went from 3.05 to 3.64 µs in the sweep, and its two rechecks were 0.83× and 0.84×. The old and new JIT listings for both the integer dispatcher and column loop matched after normalizing addresses on each runtime. The timing difference remains unexplained. The int32 argmax kernel is unchanged. [Final control rechecks](flat-argmin-pair-controls.csv)

With the first candidate, six Windows argmax controls outside the new paths ran below 0.90× on both best and median times in both full passes. Their isolated results varied by launch order. The JIT listings for their inner loops agreed after normalizing addresses. Case 1298, a reversed 4,096 × 2 int32 view, remained at a median of 0.81× across eight additional launches in fixed case order. Varying the preceding calls gave 0.73–1.32× with a median of 1.00× in 32 cross-build comparisons. The 32 same-build comparisons ranged from 0.84× to 1.29×. These timings varied with launch and warm-up order. The control kernel is unchanged. [Warm-up order experiments on the development build](flat-argmin-pair-order.csv)

## Parity and verification

| Check | worker2 | Windows |
|---|---|---|
| Fixed cases per runtime | 6,594 × five CPU configurations | 6,594 × three CPU configurations |
| Guarded widths 2–1,025 | 73,728 views per runtime | 73,728 views per runtime |
| Randomized guard-page checks | 5,040 per runtime and configuration | 5,040 per runtime and NumPy version |
| Focused guard pages | 80 unit and 6 oracle tests per runtime and configuration | 80 unit and 6 oracle tests per runtime and configuration |
| FuzzMatrix | 244 passed and 34 skipped per run in ten runs | 278 passed per runtime |
| Companion oracle | Run on Windows | 185 passed per runtime |
| CI-filtered unit suite | Focused tests only | 24,612 passed on .NET 8 and 24,618 on .NET 10, nine skips each |

NumPy 2.5.4 is pinned on journey5. A separate 2.4.2 replay matched the same 6,564 exact scalar int64 results and 30 matching empty-input errors. Both NumPy versions generated identical expectations for the width sweep, with 147,456 exact indices per host and runtime. The randomized runs agreed across all 14 configurations on both indices, logical bytes, input preservation, shape, nontrivial strides, writeability, dtype, `keepdims` and `out` identity. Non-native byte-order views were rejected at construction by both engines on Windows. They are outside the supported view states.

The [new unit cases](../../test/NumSharp.Tests/Backends/Kernels/FlatArgViewTests.cs) exercise allocation boundaries, zero-filled gaps, unsigned limits and opposite physical and logical ties. The [new FuzzMatrix case](../../test/NumSharp.Tests.Oracle/Fuzz/FlatArgViewOracleTests.cs) checks the offset minimum and competing signed-byte minima in four orientations. Worker2 retained the same 34 skipped test names as the preceding run. All ran on Windows. The Windows unit filter excludes OpenBugs and HighMemory.

The first worker2 run on the development build omitted the random API inventory files. Two tests failed with a missing-directory error in each run. After restoring the repository marker and both JSON files and checking their hashes, both tests passed on each runtime. All ten development runs were then repeated successfully. The table reports the separate final runs on `979a4f8f`, with the complete inventory in place. The archive also contains the initial failure logs and corrected development runs.

## Measurement protocol

Use the [flat arg harness](../../benchmark/layout/simd/README.md#flat-argmax-and-argmin) with identical probe binaries and separately frozen Release builds. Check input signatures and outputs against NumPy before timing. Calibration and warm-up are excluded. Three processes share a CPU set and take turns in rotating order each round. The return pass reverses traversal and swaps the managed binaries. Tiering and ReadyToRun are disabled. The main isolated and historical comparisons use 13 rounds at 8 ms per side, fresh launches use 15 at 10 ms, and the two broad passes use eight at 3 ms. Speedup summaries are medians of individual ratios.

Windows used an i9-13900K, two P-cores per worker and .NET 8.0.34 and 10.0.1. Worker2 used Linux CT 905 on a Xeon Platinum 8269CY with .NET 8.0.34 and 10.0.15. The isolated comparisons used cores 13 and 15 separately. The full sweeps used cores 8, 10, 13, 15, 17 and 22. Both machines checked stock SIMD, AVX disabled and hardware intrinsics disabled. Worker2 additionally verified a 512-bit preference and AVX-512 disabled, including AVX512F and BW.

The worker2 monitor rejected 26 of 106,130 rounds, including 18 clock flags and eight sibling-thread flags. At least seven clean rounds remained in every timed case in each pass. No case required replacement. All measured worker2 windows began after the last oracle test completed. The control follow-ups use separate measurements and do not replace the original timings.
