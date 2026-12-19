# Flat argmax and argmin on noncontiguous views

19 December 2026 · [DefaultEngine performance plan](default-engine-performance.md) · [SIMD audit follow-up](simd-confirmation.md)

This report records the first view implementation at `c3f0a679`. The
[.NET 8 follow-up](flat-arg-net8.md) revisits the short Complex rows and strided 64-bit
vectors below. It also checks the change on .NET 10.

The flat reductions now walk views in logical C order without copying the entire array. The change covers the 15 numeric storage types in the default managed engine. The existing restriction on [non-native byte order](simd-coverage.md#independent-numpy-comparison) still applies. Dense C input, text dispatch, explicit axes, output validation and result construction keep their existing paths.

## Results

The first table covers both operations on eligible noncontiguous views, including cases that retain their original loop. Speedup is old NumSharp time divided by new time. NPY/NS is NumPy time divided by new NumSharp time. Higher is better for both. Each cell summarizes paired case ratios, with equal weight per case.

| Host | Ranked views | argmax gain | argmin gain | Combined gain | Median-time check | NPY/NS after |
|---|---:|---:|---:|---:|---:|---:|
| worker2 .NET 10 | 1,496 | 27.79× | 22.73× | 25.67× | 24.67× | 1.40× |
| Windows .NET 10 | 1,223 | 16.15× | 14.85× | 15.83× | 13.20× | 2.02× |
| Windows .NET 8 | 1,230 | 14.57× | 13.41× | 14.05× | 12.16× | 1.85× |

All three targets have 1,212 ranked cases in common. On that fixed set, worker2, Windows .NET 10 and Windows .NET 8 gained **30.39×, 15.91× and 14.16×**, respectively. The corresponding NPY/NS ratios were 1.31×, 2.02× and 1.84×.

The new traversal improved every ranked call that used it on worker2 (1,440) and Windows .NET 10 (1,215). On .NET 8 it improved 1,200 of 1,218. NumPy remained faster on 358, 122 and 136 ranked views, including some narrow rows.

### Before and after

These are 33 × 257 views with one leading element omitted from each row. The physical row length is 258. Times are microseconds per call. The worker2 numbers here come from the isolated 330-case run. Windows uses the best times from the two full runs.

| Host | Dtype | Operation | Before µs | After µs | Speedup | NumPy µs | NPY/NS |
|---|---|---|---:|---:|---:|---:|---:|
| worker2 .NET 10 | int32 | argmax | 303.960 | 2.443 | 124.40× | 3.760 | 1.54× |
| worker2 .NET 10 | int32 | argmin | 303.514 | 1.988 | 152.69× | 3.734 | 1.88× |
| worker2 .NET 10 | float32 | argmax | 311.068 | 2.770 | 112.29× | 4.045 | 1.46× |
| worker2 .NET 10 | float32 | argmin | 306.865 | 2.839 | 108.09× | 4.016 | 1.41× |
| Windows .NET 10 | int32 | argmax | 72.917 | 0.743 | 98.15× † | 2.726 | 3.67× |
| Windows .NET 10 | int32 | argmin | 73.203 | 0.736 | 99.49× † | 2.796 | 3.80× |
| Windows .NET 10 | float32 | argmax | 73.187 | 1.365 | 53.61× | 3.057 | 2.24× |
| Windows .NET 10 | float32 | argmin | 74.973 | 1.470 | 50.99× | 3.107 | 2.11× |
| Windows .NET 8 | int32 | argmax | 72.565 | 0.778 | 93.22× † | 2.783 | 3.57× |
| Windows .NET 8 | int32 | argmin | 71.578 | 0.790 | 90.65× † | 2.612 | 3.31× |
| Windows .NET 8 | float32 | argmax | 71.921 | 1.377 | 52.22× | 3.015 | 2.19× |
| Windows .NET 8 | float32 | argmin | 71.187 | 1.313 | 54.22× | 2.885 | 2.20× |

† The new time is below 1 µs. The table shows these measurements for context.

The [layout grid](flat-arg-views.csv) includes all 1,350 combinations of target, operation, dtype and layout at 33 × 257. The [isolated worker2 run](flat-arg-focus.csv) also includes near-boundary and late-extremum cases. Rows marked `floor` are useful for detecting execution paths. We exclude them from the headline ratios because one or more sides took less than a microsecond.

### All 15 storage types

For this NumSharp-only comparison, both managed times must be at least 1 µs. NumPy time has no effect on inclusion. Each entry gives median speedup and the number of qualifying noncontiguous calls across the two operations. Early exits can put most Boolean and unsigned argmin calls below the threshold.

| Storage | worker2 .NET 10 | Windows .NET 10 | Windows .NET 8 |
|---|---:|---:|---:|
| bool | 120.85× (19) | 39.02× (5) | 57.41× (6) |
| int8 | 31.60× (140) | 17.66× (124) | 13.88× (122) |
| uint8 | 34.36× (85) | 17.44× (68) | 14.75× (71) |
| int16 | 39.05× (140) | 17.51× (119) | 14.92× (118) |
| uint16 | 39.17× (86) | 18.09× (67) | 13.86× (66) |
| int32 | 37.31× (140) | 27.83× (111) | 21.34× (113) |
| uint32 | 43.82× (73) | 28.00× (57) | 23.74× (59) |
| int64 | 34.74× (152) | 21.43× (122) | 20.25× (124) |
| uint64 | 29.35× (93) | 18.40× (66) | 18.75× (68) |
| float16 | 4.67× (140) | 4.95× (121) | 5.10× (126) |
| float32 | 21.35× (148) | 16.60× (126) | 16.47× (126) |
| float64 | 21.42× (153) | 13.95× (129) | 14.75× (128) |
| complex128 | 1.60× (158) | 1.46× (135) | 1.44× (132) |
| char | 39.55× (86) | 17.92× (66) | 14.40× (67) |
| decimal | 1.00× (186) | 0.99× (156) | 1.01× (157) |

Decimal's aggregate includes its unchanged large non-broadcast path. On the new path alone the managed medians were 1.17× (36 cases), 1.13× (6) and 1.20× (7), respectively. The 127 × 513 Decimal row broadcast on worker2 fell from 532.17 to 4.52 µs for argmax (117.62×) and from 525.34 to 4.72 µs for argmin (111.25×). The same two operations gained 101.41× and 95.76× on Windows .NET 10, and 107.39× and 105.21× on Windows .NET 8.

NumPy has no direct equivalents for NumSharp Char and Decimal. Char uses unsigned 16-bit values. The Decimal fixtures use integers and exactly representable binary fractions, with a float64 ordering reference. Dedicated .NET tests cover decimal scale, negative values and the minimum decimal value. The two proxy types never enter a ranked NumPy comparison.

### Layouts and controls

The same ranking rule as the first table applies here. Counts include both reduction directions and all shapes measured for that layout.

| Layout | worker2 .NET 10 | Windows .NET 10 | Windows .NET 8 |
|---|---:|---:|---:|
| Fortran | 26.34× (263) | 13.85× (263) | 13.02× (263) |
| Transpose | 18.19× (40) | 21.15× (20) | 21.23× (21) |
| Offset rows | 40.24× (283) | 19.77× (239) | 17.61× (241) |
| Step 2 | 19.57× (411) | 13.83× (345) | 12.44× (350) |
| Reversed inner axis | 21.50× (396) | 16.38× (294) | 15.02× (295) |
| Reversed outer axis | 120.75× (18) | 41.08× (12) | 36.24× (11) |
| Reversed outer axis, step 2 | 25.21× (40) | 26.04× (21) | 24.32× (22) |
| Permuted axes | 32.70× (43) | 23.85× (29) | 27.10× (27) |
| Broadcast row | 15.06× (2) | — | — |
| Broadcast column | — | — | — |
| Broadcast scalar | — | — | — |

A dash means no row passed the timing thresholds. Of 232 native-dtype broadcast cases per target, 228, 232 and 232 took less than a microsecond in the new build. The grid also records read-only and unaligned controls, including views whose C-contiguous flag stays set.

The ranked contiguous controls had median speedups of 0.998×, 1.004× and 0.989× in the same target order. Two isolated worker2 checks of the large contiguous grid returned 1.00× on core 13 and 1.01× on core 15.

The first build checked for four-way Complex ties inside the shared dense scan. On ten isolated .NET 8 dense controls that gave 0.81×. The final code checks for a constant run only in the view path. The same controls now give 0.99× by both best and median times. A separate 160-case Decimal follow-up on each Windows runtime yielded 1.00× on .NET 10 and 1.00× on .NET 8 for non-C inputs above the managed timing floor. The first .NET 8 Decimal pass was 0.92×. A second implementation protected .NET 8, but two more runs on .NET 10 confirmed losses on stepped and reversed Decimal rows. The final fallback covers both runtimes.

Of the 1,218 ranked .NET 8 calls on the new path, 18 short Complex cases were slower by best times. The lowest speedup was 0.92×. Five of the 18 were slower by both best and median times in both passes. No case on the new path with both managed times at least 1 µs was below 0.90× on all four checks on any target.

Seven controls outside that path fell below 0.90× on all four checks. Their isolated repeats varied. On worker2 the 127 × 513 contiguous int32 argmin and uint32 argmax were both about 0.89× in the full screen. They measured 0.90× and 0.89× on core 13, then 1.12× and 1.13× on core 15. The .NET 8 unaligned contiguous Complex case and the Decimal offset case repeated at 0.98× and 1.02×. Three .NET 10 Decimal controls repeated at 1.00×, 0.97× and 0.98×. The full sweeps retain their original observations.

A separate .NET 8 follow-up on eight 4,099-element stepped and reversed int64/uint64 vectors measured 0.85× and 0.86× on two CPU pairs. Swapping which build the driver started first gave 0.96× and 0.88× after orienting the ratios old/new. Two runs comparing identical DLLs showed 1.00× for the baseline and 1.13× for the candidate. These short calls still take the original incremental loop. The follow-up shows a remaining performance risk for that group, with appreciable run-to-run variation.

## Implementation

* NumPy's `PyArray_CheckAxis` with `NPY_RAVEL_AXIS` and `_PyArray_ArgMinMaxCommon` in `numpy/_core/src/multiarray/calculation.c` and `ctors.c` establish the C-order flat index. The old generic flat path repeatedly calculated addresses for multidimensional irregular views. [The view scan](../../src/NumSharp.Core/Backends/Default/Math/Reduction/Default.Reduction.ArgFlat.cs) builds a traversal once and reuses the existing axis cursor to advance physical and logical positions independently.
* Start at the original offset, collapse adjacent dimensions only when both progressions agree, and drop singleton axes. Skip subsequent copies on a stride-zero axis because the first occurrence always wins. Retain its extent in the logical strides. A broadcast case with only six stored elements returns indices 6,442,450,953 and 6,442,450,954.
* Unit-stride rows can use the dense kernels directly. Other vectorizable long runs gather in logical order into at most 16 KiB of stack space per call, plus small rank metadata. Reuse that tile across the walk. Short runs share a scalar winner across rows. Half uses ordered bit keys on the short path. The worker2 disassembly of the uninstrumented int32 scan includes 256-bit `vpmaxsd` and `vpcmpeqd`.
* Strict improvements preserve the earliest tie, including signed zeros and row or tile boundaries. The first NaN wins both operations. Either component of a Complex number can be NaN. Compare finite Complex numbers lexicographically. A Boolean search returns the first decisive byte.
* Ranks above 64 keep their existing traversal. Nonzero-stride int64 and uint64 vectors keep their incremental loops. Both runtimes keep NDIter for Decimal inputs of at least 512 elements without repeated broadcast axes. Decimal broadcast views still collapse repeated positions.

## Evidence and limitations

The engine code is `c3f0a679`. The frozen baseline was built at `917c0f32`, with identical engine, test and probe sources at `4d9da766`, the starting point on journey5. The two revisions used the same benchmark driver. The old and new libraries and NumPy ran in separate processes on the same CPU set, with interleaved rounds, at stock vector width. Build and runtime checks identified the exact assemblies used for each test. All timings use warm Release calls, tiering and ReadyToRun disabled, with setup and serialization outside the timed loop.

* worker2 ran in Linux CT 905 on a Xeon Platinum 8269CY with .NET 10.0.15. The full passes used cores 8, 9, 10, 13, 15, 17, 19 and 22 with one worker per core. Calls rotated through eight calibrated rounds targeting 3 ms per side. The isolated run on core 13 used eleven rounds targeting 7 ms. Two additional contiguous controls used thirteen rounds targeting 9 ms on cores 13 and 15. The worker2 interference monitor rejected 38 whole rounds across these runs. Each timed result retained at least 7 rounds.
* The local i9-13900K ran Windows .NET 10.0.1 and 8.0.34. Each worker and its NumPy twin shared two P-cores. The full passes ran on pairs (2,4), (6,8), (10,12) with (0,14) added to the reverse pass. Both passes used eight rounds at 2.25 ms per side. Follow-ups ran a single pair at a time.
* Each target ran 3,802 deterministic cases in both orders. Of these, 3,470 exercised non-C layouts, 302 were nonempty contiguous controls and 30 were empty. Coverage included scalar and singleton inputs, 15 layout variants, Fortran order, transpose, permutations, reversed and stepped axes, offset rows, broadcasts, read-only and unaligned buffers, cleared alignment flags, row and tile boundaries, late extrema and special values. All timing inputs and resulting signatures were checked against the first worker2 pass. The harness excludes exceptions from timing.
* For each side use the best accepted warm time over both orders. Include a native-dtype result in the ranked tables only if both orders had at least three accepted rounds, all three sides took at least 1 µs and NPY/NS did not exceed 20 in either pass. The median-time check takes the median of the two passes' ratios of median times per case, then the median across cases. These are unweighted case medians. No timing ratio is a promise about every input.
* NumPy 2.5.4 is the journey5 oracle and performance reference. An additional replay with NumPy 2.4.2 verified the input hashes, flags and strides and the exact result digests. Both versions agreed on 3,772 scalar int64 exports and 30 empty-input refusals. The screen distinguishes matching refusals from return-value equality. The tests also exercise output errors.
* worker2 repeated the 3,802 cases in five configurations. Stock selected 256 bits with AVX-512 available. The other configurations disabled AVX-512, preferred 512 bits, disabled AVX, or disabled hardware intrinsics. All results agreed. Another 780 explicit-axis calls matched both the baseline and NumPy. These are x64 results. ARM was not measured.
* An independent driver checked 3,600 deterministic randomized views per configuration on worker2 and both Windows runtimes under guard pages. It used ranks 1–7 and included 3,225 non-C views, 2,685 negative strides, 1,290 zero strides, 1,950 read-only arrays, 1,680 one-byte offsets and 720 with the alignment flag cleared. These groups overlap. It checked both indices, logical bytes, shape, nontrivial strides, writeability, input preservation, dtype, `keepdims` and `out=`. Windows repeated these tests with both NumPy versions.

### Gates

| Gate | worker2 .NET 10 | Windows .NET 10 | Windows .NET 8 |
|---|---|---|---|
| FuzzMatrix | 240 passed, 34 skipped in each of five modes | 274 passed | 274 passed |
| Companion oracle tests | Windows gate only | 185 passed | 185 passed |
| CI-filtered unit suite | Focused suite only | 24,612 passed, 9 skipped | 24,606 passed, 9 skipped |
| Guard pages | 74 unit and 2 oracle tests per mode | 74 + 2 per mode | 74 + 2 per mode |

The 34 Linux skips match the previous audit by name. All 34 ran on Windows. Windows guard modes were stock, AVX disabled and hardware intrinsics disabled. The [unit cases](../../test/NumSharp.Tests/Backends/Kernels/FlatArgViewTests.cs) compare eligible calls with the original path and exercise 64- and 65-dimensional inputs, buffer ends, raw Boolean bytes, uint64 extremes, signed zeros and NaNs. The [new oracle tests](../../test/NumSharp.Tests.Oracle/Fuzz/FlatArgViewOracleTests.cs) cover all 15 storage types and include a fixture built from every binary16 encoding.

An exploratory Windows run included the known-gap tests and forced the OpenBLAS path. Seven excluded tests failed with the same messages on the baseline and final engine, covering masked arrays, matrix operands, API behavior and view flags. Two lifetime cases skipped in that exploratory run. The override also conflicted with the bundled-library discovery test. The final Windows suites ran with normal discovery. The discovery test and both BLAS parity checks passed on each framework.

### Reproduction

Follow the [flat argmax and argmin instructions](../../benchmark/layout/simd/README.md#flat-argmax-and-argmin) with separately built Release revisions, the same NumPy installation per host and fresh output directories. The optional `--flat-arg` corpus uses a separate set of IDs and leaves the 60,065-case SIMD audit intact. The grid records input flags in C, F, ownership, writeability and alignment order. `route` follows the dispatch conditions for that input. It does not assert a particular instruction width. `a_gain` and `b_gain` are the two pass results. On .NET 8 the reversed order ran first.
