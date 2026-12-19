# Flat argmax and argmin on 2D integer views

19 December 2026 · [Performance plan](default-engine-performance.md) · [Earlier 2D findings](flat-arg-net8.md#neighboring-paths)

## Previously slower cases

All eight previously slower cases and four neighbors improved on both machines and both runtimes, in both launch orders. The median gain across the eight original IDs ranged from 2.79× to 3.46× in isolation. Across the wider test set, 4,731 of 4,733 ranked comparisons on the optimized integer paths were faster than the starting engine. The two exceptions were argmin calls on worker2 .NET 10.

The starting point was journey5 at `b8ed2d71`, with the engine built at `424512c4`. The candidate was built at `0202fc46`. The historical comparison also uses the earlier `c3f0a679` engine from journey5 at `18143965`.

All times are microseconds per call. Before and after are separate medians across the eight IDs. Gain is the median of individual before/after ratios, so dividing the two displayed medians need not reproduce it. NPY/NS is NumPy time divided by the new NumSharp time. Higher is better for both ratios. The median check uses the average of each case's two ratios of median round times. Full sweep uses the same IDs among the wider grid. These fixed-ID results retain sub-microsecond observations for completeness.

| Target | Before µs | After µs | Gain | Median check | vs. c3f0a679 | Full sweep |
|---|---:|---:|---:|---:|---:|---:|
| worker2 .NET 8 | 8.339 | 3.033 | 3.15× | 3.04× | 3.08× | 3.07× |
| worker2 .NET 10 | 8.654 | 2.494 | 3.46× | 3.44× | 3.57× | 3.36× |
| Windows .NET 8 | 3.757 | 1.193 | 2.88× | 3.05× | 3.09× | 2.79× |
| Windows .NET 10 | 3.413 | 1.001 | 2.79× | 2.74× | 2.99× | 3.08× |

The eight flagged cases are IDs 1799, 1809, 1817, 1916, 1923, 1941, 1949 and 2052. We replayed each on both hosts and runtimes. The four neighbors are 1810, 1813, 2047 and 2051. The latter two varied sharply in the previous study. [Isolated timings](flat-arg-2d-focus.csv) include each process order and the historical comparison. [Results from both full passes](flat-arg-2d-screen.csv) cover the same 12 cases.

Case 1916 is the int64, step-two `argmin` that remained slower locally on .NET 8. Cases 2047 and 2051 are uint64, step-two `argmax` controls.

| Target | ID | Shape | Before µs | After µs | Gain | NumPy µs | NPY/NS |
|---|---:|---:|---:|---:|---:|---:|---:|
| worker2 .NET 8 | 1916 | 2730 × 3 | 10.402 | 6.009 | 1.73× | 25.679 | 4.27× |
| worker2 .NET 8 | 2047 | 546 × 15 | 6.836 | 4.805 | 1.42× | 10.777 | 2.24× |
| worker2 .NET 8 | 2051 | 264 × 31 | 6.358 | 4.241 | 1.50× | 9.301 | 2.19× |
| worker2 .NET 10 | 1916 | 2730 × 3 | 11.621 | 6.400 | 1.82× | 25.671 | 4.01× |
| worker2 .NET 10 | 2047 | 546 × 15 | 9.242 | 3.611 | 2.56× | 10.789 | 2.99× |
| worker2 .NET 10 | 2051 | 264 × 31 | 8.892 | 3.187 | 2.79× | 9.320 | 2.92× |
| Windows .NET 8 | 1916 | 2730 × 3 | 5.576 | 2.422 | 2.30× | 13.951 | 5.76× |
| Windows .NET 8 | 2047 | 546 × 15 | 3.187 | 2.114 | 1.51× | 7.291 | 3.45× |
| Windows .NET 8 | 2051 | 264 × 31 | 3.471 | 1.987 | 1.75× | 6.590 | 3.32× |
| Windows .NET 10 | 1916 | 2730 × 3 | 4.037 | 1.879 | 2.15× | 13.875 | 7.38× |
| Windows .NET 10 | 2047 | 546 × 15 | 2.444 | 1.831 | 1.33× | 7.285 | 3.98× |
| Windows .NET 10 | 2051 | 264 × 31 | 3.940 | 1.788 | 2.20× | 6.080 | 3.40× |

## All eight integer dtypes

The [group results](flat-arg-2d-groups.csv) include both operations and the [individual controls](flat-arg-2d-screen.csv) retain both sweep orders. Each table below ranks a case only when both passes have at least three clean rounds, all three times are at least 1 µs and NPY/NS is at most 20×. For each side take the best accepted time across the two passes. Per target, 1,996 inputs across the eight native integer dtypes qualify for the new paths before timing filters. The table shows how many of the ranked cases improved. Controls cover other layouts, including Boolean. Char has a separate uint16 proxy.

| Target | Faster | Before µs | After µs | Gain | NPY/NS | Controls faster | Control gain |
|---|---:|---:|---:|---:|---:|---:|---:|
| worker2 .NET 8 | 1607/1607 | 7.639 | 2.195 | 3.19× | 3.55× | 84/144 | 1.00× |
| worker2 .NET 10 | 1578/1580 | 7.707 | 2.002 | 3.47× | 3.91× | 85/140 | 1.00× |
| Windows .NET 8 | 789/789 | 4.152 | 1.490 | 2.59× | 4.13× | 36/83 | 1.00× |
| Windows .NET 10 | 757/757 | 3.854 | 1.356 | 2.48× | 4.41× | 44/80 | 1.00× |

| Target | Reduction | Faster | Before µs | After µs | Gain | Median check | NPY/NS |
|---|---:|---:|---:|---:|---:|---:|---:|
| worker2 .NET 8 | argmax | 936/936 | 7.532 | 2.218 | 3.18× | 3.17× | 3.57× |
| worker2 .NET 8 | argmin | 671/671 | 7.759 | 2.164 | 3.24× | 3.23× | 3.55× |
| worker2 .NET 10 | argmax | 921/921 | 7.698 | 2.011 | 3.45× | 3.50× | 3.91× |
| worker2 .NET 10 | argmin | 657/659 | 7.712 | 1.988 | 3.50× | 3.60× | 3.90× |
| Windows .NET 8 | argmax | 460/460 | 4.110 | 1.537 | 2.50× | 2.60× | 4.09× |
| Windows .NET 8 | argmin | 329/329 | 4.306 | 1.441 | 2.73× | 2.83× | 4.25× |
| Windows .NET 10 | argmax | 444/444 | 3.922 | 1.405 | 2.44× | 2.59× | 4.39× |
| Windows .NET 10 | argmin | 313/313 | 3.815 | 1.299 | 2.53× | 2.69× | 4.46× |

Parentheses give ranked counts. Faster calls can move below the timing floor, so the ranked sample differs by host and runtime.

| Group | worker2 .NET 8 | worker2 .NET 10 | Windows .NET 8 | Windows .NET 10 |
|---|---:|---:|---:|---:|
| int8 | 4.69× (195) | 4.75× (196) | 3.50× (34) | 3.43× (36) |
| uint8 | 4.28× (140) | 4.75× (139) | 3.43× (19) | 4.03× (26) |
| int16 | 4.60× (242) | 4.52× (221) | 4.39× (67) | 3.54× (59) |
| uint16 | 4.24× (176) | 4.62× (173) | 4.07× (50) | 3.60× (50) |
| int32 | 2.80× (249) | 3.40× (248) | 2.29× (129) | 2.13× (123) |
| uint32 | 2.55× (177) | 3.05× (177) | 2.07× (90) | 2.01× (96) |
| int64 | 2.67× (250) | 2.79× (249) | 2.40× (224) | 2.35× (192) |
| uint64 | 2.35× (178) | 2.66× (177) | 2.37× (176) | 2.40× (175) |

Rows and steps use the inner stride. Tiny covers two and three columns. Columns use the unit outer stride. A dash means there was no qualifying observation. The separate Char speedups compare the two managed times after applying the same 1 µs floor.

| Group | worker2 .NET 8 | worker2 .NET 10 | Windows .NET 8 | Windows .NET 10 |
|---|---:|---:|---:|---:|
| Unit inner stride | 3.13× (660) | 3.44× (656) | 2.61× (217) | 2.45× (201) |
| Step 2 | 3.13× (387) | 3.51× (385) | 2.29× (234) | 2.22× (233) |
| Step 3 | 2.43× (200) | 2.74× (200) | 2.65× (155) | 2.61× (158) |
| Width 2–3 | 2.09× (72) | 2.33× (72) | 2.20× (72) | 2.38× (72) |
| Unit outer stride | 4.35× (288) | 4.54× (267) | 3.36× (111) | 3.36× (93) |
| Broadcast | — | — | — | — |
| Dense C | 1.00× (48) | 1.01× (48) | 1.00× (29) | 1.00× (29) |
| Boolean | 1.00× (10) | 1.00× (9) | 0.97× (1) | 1.01× (1) |
| Other fallback | 1.00× (69) | 1.00× (69) | 0.99× (47) | 1.00× (47) |
| Coalesced | 1.01× (17) | 1.01× (14) | 1.00× (6) | 0.99× (3) |
| Char proxy | 4.25× (177) | 4.58× (175) | 4.10× (50) | 3.68× (50) |

### Checks on slower and unchanged cases

See the [uint32 and int8 argmin follow-up](flat-argmin-pair.md) for subsequent work on cases 1717 and 4978.

Every ranked comparison on the changed paths was faster than NumPy, with a minimum NPY/NS of 1.58×. The two losses against the previous engine were both on worker2 .NET 10. Case 1717, an offset uint32 view, went from 1.580 to 1.605 µs (0.98×). Case 4978, a full-range Fortran int8 view, went from 1.040 to 1.083 µs (0.96×). Case 1717 first reaches zero at index 8,480, the last sample. Case 4978 reaches −128 at index 398.

All 144 integer and Char broadcast cases per target fell below the ranking floor or used the Char proxy. Their unfiltered median gain was between 0.99× and 1.00×. The control group had a median of 1.00× everywhere. Some controls still trail NumPy on worker2. Three on .NET 10 measured under 0.90× against the previous engine in the joined sweep. IDs 494 and 597 are uint8 transpose and Fortran views with fewer than two vectors of rows. ID 848 is dense int16. All use existing paths.

The [isolated worker2 checks](flat-arg-2d-checks.csv) used two cores separately, swapped launch order and 15 accepted rounds of 8 ms per side. Case 1717 ran at 0.97× and 1.04×. The three unchanged controls ranged from 0.98× to 1.11×. Case 4978 remained slightly slower in both orders at 0.98× and 0.91×. Two instances of the old build measured 0.93× against each other on that same input. The magnitude is sensitive to process placement. The full sweep still records the loss. No case with both managed times at least 1 µs ran below 0.90× on both best and median times in both passes.

## Why stride three changed twice

The first candidate, `0ffc0b4c`, left stride three on the existing gather-and-reduce fallback. Windows .NET 8 case 4878, an int8 step-three argmax, ran at 0.88× in the broad comparison and 0.91× across eight further launches despite an identical compiled inner loop. The direct masked screen in `bb409e13` fixed that case. For the 64-bit types, however, stepping by three on a four-lane vector meant advancing just one sample per vector. On .NET 10, 546 × 15 views with ties or a last winner were consistently slower.

The final build packs four selected 64-bit samples. Each row below is the [median of eight separate Windows launches](flat-arg-2d-repeats.csv) per build, with four CPU pairs and both process orders. Each gain compares against the starting engine. These measurements are separate from the full timing tables.

| Case | Windows | Intermediate | Final | Final range |
|---|---|---:|---:|---:|
| 4878 · int8 argmax, step 3 | .NET 8 | 0.91× | 8.33× | 7.33–9.13× |
| 6098 · int64 argmax, ties | .NET 10 | 0.88× | 1.68× | 1.62–1.69× |
| 6111 · int64 argmin, ties | .NET 10 | 0.88× | 1.63× | 1.54–1.69× |
| 6138 · uint64 argmin, last | .NET 10 | 0.78× | 1.63× | 1.57–1.77× |

## How the search works

NumPy's `_PyArray_ArgMinMaxCommon` scans a C-order ravel for a flat index. On a transpose the first value in memory can be a later logical tie. The [engine](../../src/NumSharp.Core/Backends/Default/Math/Reduction/Default.Reduction.ArgFlat.cs) checks for two independent physical runs after coalescing and skipping repeated axes. This leaves a row and a column coordinate with flat index `row * columns + column`. The optimization requires AVX2 and at most 1,024 columns.

- The four corners supply a bound. When a corner is better than the first element, start one representable integer short of that corner. The first equal sample must then pass the strict comparison. The adjustment stays inside the integer range even at the minimum and maximum.
- For at least eight rows and inner stride ±1, ±2 or ±3, scan widths two and three directly. Wider rows use packed comparisons to skip rows without an improvement. Small loads overlap inside the physical span. Each full vector advances by a multiple of the step. A mask ignores skipped positions. The last load counts backwards from its last lane to align with the last sample. With 64-bit values at step three, a four-lane physical load would advance by just one logical value. The kernel instead packs four selected values per comparison, reusing the strided vector loader. The first possible hit triggers a scan in logical order.
- With outer stride ±1 and at least two vectors of rows, screen blocks of adjacent rows across all the columns. A short initial prefix keeps an early absolute minimum or maximum cheap. Resolve candidate blocks in C order. Strict improvement makes the overlapping last block safe.
- Char shares the uint16 rule. Boolean retains its truth-byte checks. Dense C, repeated or collapsed axes, longer runs, other strides, higher ranks and hosts without AVX2 retain the existing reductions. Axis-specific calls are unchanged.

## Verification

NumPy 2.5.4 is pinned on journey5. An independent NumPy 2.4.2 replay agreed on all 6,174 cases, including 6,144 exact scalar int64 indices and 30 empty inputs rejected by both implementations. All 15 storage types were covered. Char uses a uint16 reference and Decimal uses exactly representable float64 fixtures. Both old and new builds refused non-native byte-order views at construction on Windows. Those views cannot reach this kernel.

| Check | worker2 | Windows |
|---|---|---|
| Deterministic inputs | 6,174 per runtime, five CPU settings | 6,174 per runtime, three CPU settings |
| Guarded widths 2–1,025 | 73,728 views per runtime | 73,728 views per runtime |
| Randomized guard-page inputs | 5,040 per runtime and CPU setting | 5,040 per runtime with each NumPy version |
| Focused guard-page tests | 78 unit and 5 oracle per runtime and CPU setting | 78 unit and 5 oracle per runtime and CPU setting |
| FuzzMatrix | 243 passed, 34 skipped per run across ten runs | 277 passed per runtime |
| Companion oracle | Windows gate | 185 passed per runtime |
| CI-filtered unit suite | Focused tests only | 24,610 passed on .NET 8 and 24,616 on .NET 10, nine skips each |

All ten Linux runs matched the preceding audit's 34 skipped test names. All 34 ran on Windows. The new FuzzMatrix test passed everywhere. The full Windows unit count excludes OpenBugs and HighMemory. The checks on worker2 include the focused unit tests and full FuzzMatrix.

An independent sweep checked every width from 2 to 1,025. For each of eight integer types and Char, it used nine offset rows with step one, two or three, and transposes with 65 rows, in both directions. NumPy 2.4.2 and 2.5.4 produced byte-identical inputs and expected outputs. Each host and runtime matched all 147,456 indices and preserved the input.

The [guard-page unit cases](../../test/NumSharp.Tests/Backends/Kernels/FlatArgViewTests.cs) end at the allocation boundary, put larger values in skipped slots and check earlier ties at integer limits. The [FuzzMatrix cases](../../test/NumSharp.Tests.Oracle/Fuzz/FlatArgViewOracleTests.cs) check read-only Fortran matrices and reversed axes with competing physical and logical winners. The independent randomized run checks both indices, input bytes, dimensions, nontrivial strides, writeability, `keepdims`, `out` identity and dtype. Its 5,040 cases include 4,665 non-C views, 3,792 negative-stride views, 2,454 read-only views, 2,400 byte-offset buffers, 1,326 broadcast views and 1,008 explicit alignment-flag changes. Counts overlap. Signatures agreed across all 14 runs.

## Reproduction

Use the [flat reduction harness](../../benchmark/layout/simd/README.md#flat-argmax-and-argmin) and separately frozen Release engines with identical probe DLLs. The first 4,874 IDs are stable. The 1,300 new IDs cover eleven layout variations per operation and type plus full-range, rising, falling, tied, last-winner and last-reset inputs. The 2,840-case timing set takes the rank-two entries for the eight integer dtypes, Char and Boolean. Twenty empty cases per target are correctness-only.

The probe verifies matching bytes, strides, flags, output signatures and unchanged inputs before timing. Stock dispatch uses separate warmed processes with tiering and ReadyToRun disabled. Each calibrated round rotates the call order of NumPy and both engines. The return sweep reverses case order, moves each shard and swaps the engine processes. Each broad pass uses eight rounds at 3 ms per side. Isolated runs use 13 rounds at 8 ms per side, except the .NET 10 forward pass at 11 rounds of 7 ms.

Windows ran .NET 8.0.34 and 10.0.1 on an i9-13900K. Each pair of engines and NumPy used the same pair of P-cores. Worker2 ran .NET 8.0.34 and 10.0.15 in Linux CT 905 on a Xeon Platinum 8269CY. The isolated measurements used CPU 13 and the reversed-role pass used 15. The full sweeps used cores 8, 10, 13, 15, 17 and 22. The worker2 interference monitor rejected 15 rounds for clock changes. All cases retained at least seven valid rounds per pass. No measurements required replacement.

Both x64 hosts ran stock, AVX disabled and hardware intrinsics disabled for correctness. Worker2 also ran with 512 bits preferred and with AVX-512 disabled. The recorded headers verified each mode, including AVX512F and BW both off. Disassembly of the production methods confirmed packed 64-bit comparisons on both runtimes and hosts. The 512-bit preference is a compatibility check. The new row and column screens use 256-bit vectors. No ARM hardware was measured.
