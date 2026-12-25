# Transposed float64 and Fortran-order uint32 sorting on journey5

**Verified on 25 December 2026.** The original inputs improved by **2.13× on Windows** and **1.79× on worker1** across .NET 8 and 10. Relative to NumPy, the geometric mean rose from 1.301× to 2.772× locally and from 3.772× to 6.748× on worker1. All eight host, runtime and input combinations improved on average.

[Combined target results](combined.csv) · [Initial comparison](targets.csv) · [All seeds](runs.csv) · [Longer comparison](longer.csv) · [Same process](paired.csv) · [Earlier revisions](anchors.csv) · [Neighboring cases](neighbors.csv) · [First 32K check](initial_upper.csv) · [Final 32K check](upper.csv) · [Full sweep](controls.csv) · [Dtype means](dtypes.csv) · [Control repeats](review.csv) · [Test counts](tests.csv)

## What the remeasurement showed

The [previous report](../journey5-sort4/README.md) flagged two results that changed direction with input seed or assembly load order. The float64 input is a 33 × 257 transpose with seed 73 and a fresh flat result. The uint32 input is a 129 × 32 Fortran-order matrix with seed 42 sorted in place along its last axis. The [replay script](../../../benchmark/layout/simd/sort_adjacent_report.py) checks the hashes, dtypes, shapes, layouts and sort modes against the historical inputs.

We compared `7b05020f` to `64a29014` first. Local .NET 8 float64 measured 0.996× and 1.098× the older speed in opposite run orders. Worker1 .NET 8 uint32 measured 1.232× and 1.003×. Neither historical slowdown reproduced consistently. The new paths reduce the work on both layouts.

## Before and after

The baseline is the frozen `7b05020f` engine. The final engine is `c0f35e0d`. NPY/NS divides NumPy time by NumSharp time. Gain divides the previous NumSharp time by the final time. The table gives equal weight to each run, using geometric means of the best warmed times for both orders of the 41-round comparison and both orders of the 81-round comparison.

| Host | .NET | Input | Before → after (µs) | Gain | NPY/NS before → after |
| --- | ---: | --- | ---: | ---: | ---: |
| Windows | 8 | float64 | 35.59 → 25.95 | 1.37× | 1.273× → 1.746× |
| Windows | 10 | float64 | 36.08 → 25.62 | 1.41× | 1.178× → 1.659× |
| Windows | 8 | uint32 | 7.18 → 2.27 | 3.16× | 1.414× → 4.474× |
| Windows | 10 | uint32 | 6.08 → 1.81 | 3.37× | 1.353× → 4.555× |
| worker1 | 8 | float64 | 109.73 → 87.55 | 1.25× | 4.590× → 5.753× |
| worker1 | 10 | float64 | 100.31 → 88.75 | 1.13× | 4.686× → 5.297× |
| worker1 | 8 | uint32 | 22.59 → 9.08 | 2.49× | 3.268× → 8.132× |
| worker1 | 10 | uint32 | 26.42 → 9.09 | 2.91× | 2.880× → 8.368× |

The candidate beat NumPy in **32 of 32** target observations and the previous engine in **31 of 32**. The one loss was the initial reverse run of float64 on worker1 .NET 10, at 0.922× the baseline speed. Its median-round speedup was 1.215×. The two 81-round checks on that same input averaged 1.293×. Using median times within each run, all 32 target observations improved.

As an independent check, both engines ran in one process, with both assembly load orders. The candidate won all 16 comparisons on the requested inputs, with geometric mean gains of 2.21× locally and 1.94× on worker1.

The other seeds and input combinations beat NumPy in 64 of 64 observations and the earlier engine in 62 of 64. Both exceptions used float64 seed 7 on .NET 10. The short Windows result of 0.825× became 1.371× and 1.381× on the longer repeats. Worker1 measured 1.234× in the short run and 1.454× and 0.949× on the longer repeats. This input was sensitive to measurement order.

## What changed

- For strided [int32 and uint32 lines](../../../src/NumSharp.Core/Backends/Default/Sorting/AxisSort.Values.cs) of length 8, 16 or 32, adjacent lines form independent SIMD lanes. The [sorting network](../../../src/NumSharp.Core/Backends/Default/Sorting/SortNetwork.cs) orders groups of eight positions and merges them. It only takes disjoint lines. A final overlapping vector can safely process already sorted lanes again without crossing the buffer boundary. Traversal accounts for negative strides and descending order. Other layouts and index sorts keep the existing paths.
- [Flat float64 sorting](../../../src/NumSharp.Core/Backends/Default/Sorting/AxisSort.FloatPrefix.cs) uses an eight-bit first digit and a nine-bit second digit. This reduces the number of active destinations in the first scatter from 512 to 256. AVX2 handles four keys per iteration. The pass keeps every original double, and AVX comparisons skip already ordered runs. Full-precision comparisons resolve prefix collisions, with a full sort if too many insertions are needed.
- The floating optimization applies to fresh, ascending flat sorts of Fortran-contiguous, non-C-contiguous inputs of 4,096–32,768 elements. A preflight checks the full range and excludes NaNs and negative zeros before physical-order traversal. Exceptional inputs retain the logical-order path, including NaN payloads and zero signs.

## Why the second change was needed

The first candidate, `39a62a8d`, reduced the time for the original transpose, but the high end of the size range exposed a worker1 regression. Across 16 measurements of 32,767 and 32,768 elements on .NET 8, every median comparison favored the baseline. The mean relative speed was 0.981×. On .NET 10 it was 0.997×.

The final version calculates two independent prefix indices per iteration when 256-bit acceleration is unavailable. It updates the counters in order, including when the indices are equal. In the 51-round repeats with the final version, **all 32 median comparisons favored the new engine**, with mean gains of 1.094× on .NET 8 and 1.083× on .NET 10. Based on best times, 26 of the 32 observations improved, with mean gains of 1.069× and 1.111× respectively. These upper-range rows all stayed above NumPy. The [first](initial_upper.csv) and [final](upper.csv) tables cover both input sizes and include the original shape with seed 42 as a control.

## Nearby inputs and broader controls

The 104 neighboring cases per configuration cover signed and unsigned 32-bit integers with 8, 16 or 32 positions, different lane counts, padding, both axes, reversed strides, stable and descending sorts, and float64 flat sorts near both size thresholds.

| Host | Int32 gain | Uint32 gain | Float64 gain | All 208 cases | Faster than baseline | Faster than NumPy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Windows | 4.60× | 4.50× | 1.31× | 3.10× | 208 / 208 | 208 / 208 |
| worker1 | 3.79× | 3.73× | 1.18× | 2.63× | 206 / 208 | 208 / 208 |

Two 15-round averages were lower on worker1 .NET 10. The 151 × 217 stable transpose measured 0.994× and the same size in Fortran order measured 0.948×. In the independent 51-round runs they averaged 1.082× and 1.145× respectively. The table retains the first measurements.

The broader sweep covers 660 cases per configuration across all 15 dtypes. It includes dense and permuted layouts, steps and reversals, offsets, read-only inputs, broadcasts and unaligned buffers. Char and decimal use proxies and are labeled separately in the dtype table. The table below covers 572 native NumPy comparisons per configuration.

| Configuration | Before NPY/NS | After NPY/NS | Gain | Below NumPy before → after |
| --- | ---: | ---: | ---: | ---: |
| Windows .NET 8 | 5.214× | 5.233× | 1.004× | 2 → 1 |
| Windows .NET 10 | 5.470× | 5.505× | 1.006× | 1 → 0 |
| worker1 .NET 8 | 5.154× | 5.108× | 0.991× | 0 → 0 |
| worker1 .NET 10 | 5.038× | 5.050× | 1.002× | 0 → 0 |

The wider sweep changed by less than 1% per host and framework. Of 2,288 native cases, 2,287 beat NumPy on the first pass. The exception was Windows .NET 8 int64 on a 64 × 128 dense input (rows 103). Its initial 0.922× and repeat 0.901× NPY/NS ratios improved to 1.344× and 1.402× in the two longer runs.

The follow-up covered 160 Windows and 62 worker1 input IDs. Twenty native Windows IDs and seven worker1 IDs qualified for the longer review on both frameworks. Every native case in this review beat NumPy, and none lost over 10% to the previous build in both longer orders. The [same-process controls](control_pairs.csv) recheck the IDs that lost more than 10% on the two-order average. The local cases averaged 0.990× to 1.031× in that check. A different read-only uint32 control (grid 85, 33 × 257, C order) on worker1 .NET 8 measured 0.854× and 1.004×. It does not use the new integer network. Two more independent process pairs averaged 1.031× and 1.056× on .NET 8. Across all three process pairs, that control averaged 1.003× on .NET 8 and 1.046× on .NET 10.

## Parity and safety

All four configurations replayed 10,177 cases, including 2,220 dedicated boundary and layout cases and 104 new neighboring timings. The [harness](../../../benchmark/layout/simd/project_b.py) compared shapes, strides, flags, dtypes, values, input preservation and error behavior. Results were identical between the baseline and candidate, with intrinsics enabled, disabled and, on Windows, capped at 128 bits. **All 2,324 new cases were exact** in every mode.

| Verdict against NumPy 2.5.4 per configuration | Count |
| --- | ---: |
| Exact output and layout | 9,990 |
| Matching exceptions | 105 |
| Existing .NET axis exception suffix | 60 |
| Equal signed zeros in different unstable order, bytes match stable NumPy | 12 |
| Unsupported non-native byte order | 10 |

[New unit tests](../../../test/NumSharp.Tests/Sorting/SortValueGapTests.cs) verify backing storage for reversed views with padding and the exact ordering of colliding double prefixes. The [oracle](../../../test/NumSharp.Tests.Oracle/Fuzz/SortValueGapOracleTests.cs) hashes the entire integer parent including untouched borders. For doubles it checks each exceptional value in all four lanes of the last full vector and all tail lengths, including collision patterns that exceed the insertion budget. Both NumPy 2.5.4, pinned on journey5, and NumPy 2.4.2 generated the same two expected digests. The separate Windows 2.4.2 compatibility check matched all 2,787 ascending cases on each runtime, including the original inputs and alternate seeds. That check excludes the newer descending option.

| Release gate | Windows .NET 8 | Windows .NET 10 | worker1 .NET 8 | worker1 .NET 10 |
| --- | ---: | ---: | ---: | ---: |
| FuzzMatrix passed / skipped | 360 / 1 | 360 / 1 | 321 / 40 | 321 / 40 |
| Sorting, hardware | 330 | 330 | 330 | 330 |
| Sorting, scalar | 330 | 330 | 330 | 330 |
| Full local CI unit suite passed / skipped | 25,615 / 9 | 25,621 / 9 | — | — |

There were zero failures. The two new sorting tests and both lifetime checks passed on all four configurations. Windows skipped the random API soak. Worker1 also skipped platform, backend and source-dependent checks. The archive lists each skipped test.

Windows also passed both focused suites and the adjacent and short matrices with guard pages. An independent clean build with analyzers passed 330 sorting tests per framework. Linux [SortGuard](../../../benchmark/layout/simd/SortGuard/Program.cs) verified 24,476 protected placements per framework and mode, **97,904 total**.

## Reproduction

The Release DLLs were staged independently of the live tree. `7b05020f` was the journey5 head and contains the same engine as `27bb3fac`. The candidate was tested after the paired-index adjustment using the same test assemblies as the first candidate, with its own matching engine DLLs. Both also passed independent clean builds. The earlier reference was `64a29014`. Windows used an i9-13900K with AVX2, .NET 8.0.34 and 10.0.1. Worker1 used a Xeon E5-2690 v2 with AVX and 128-bit integer SIMD, .NET 8.0.34 and 10.0.15. Worker1 ran under shared load. Connections that failed before producing a sample were retried. Both engines used the same input bytes in every comparison. The NumSharp campaign on worker2 was active at 09:42 UTC+02 on 25 December 2026. No tests or measurements used worker2.

1. Use [SimdAudit](../../../benchmark/layout/simd/SimdAudit.csproj) in Release and [project_b.py](../../../benchmark/layout/simd/project_b.py) with `--dll` and `--baseline`. Use one thread per kernel, disable tiered compilation and ReadyToRun, and pin NumPy and both engines to the same pair of CPUs. The Windows pairs were 2/4 and 6/14, and worker1 used 3/5 for the primary comparisons and 7/9 for the wider sweep. Check signatures before timing, restore unsorted inputs outside the timed section, warm up and rotate the order.
2. Select IDs 91 and 166 with `--suite rows --only FILE`. Run default seed 42 and `--seed 73` in both orders with 31 rounds of 9 ms for the historical comparison and 41 rounds of 10 ms for the candidate. Repeat with seeds 7 and 2026 at 23 rounds of 7 ms. Repeat seeds 42, 73 and 7 on each host and framework in both orders at 81 rounds of 16 ms. The longer series checks the targets and a local .NET 10 fluctuation on seed 7.
3. Use [SortPair](../../../benchmark/layout/simd/SortPair/Program.cs) and the archived `run_pairs.py` to load two independent assembly contexts into one process. Check the input hashes and NumPy-verified digests, then alternate 41 batches per load order.
4. Run adjacent, short, lines, buckets, partitions, edges, limits, intervals, grid, rows, values, dense and nearby with timing disabled for parity. Time nearby in both orders at 15 rounds of 4 ms. For the upper-size check on worker1, time nearby IDs 88 and 96–103 in both orders at 51 rounds and 10 ms. Use 11 rounds of 3 ms for grid, rows, dense and values. The report’s `--select HOST` selects non-target IDs below 0.90× baseline or below NumPy on a native dtype in either framework. Repeat those in reverse order at 19 rounds of 5 ms. Use `--review HOST` for native cases below NumPy in either pass or below 0.90× baseline twice, and collect both orders at 31 rounds of 9 ms.
5. Extract the local `outputs/journey5-sort2/sort2-evidence.zip`. From the checkout, run the following commands. The archive contains the TRX files, guard logs, compatibility checks, individual benchmark rounds, both digest logs and a hash manifest.

```text
python benchmark/layout/simd/sort_adjacent_report.py EXTRACTED_DIRECTORY REPORT_DIRECTORY
python EXTRACTED_DIRECTORY/verify_results.py
python EXTRACTED_DIRECTORY/verify_numpy.py
```

| Artifact | SHA-256 |
| --- | --- |
| Earlier, .NET 8 | `E4504869F018F66EE7162250D9A5CE88A410EB50F9D81B18475E2CB1B25832DA` |
| Baseline, .NET 8 | `9F509DE15230A5B25325357AD5E66B32048004FFA76A56CA64E0BB6B4C82D932` |
| Candidate, .NET 8 | `426754D125E66B289C090E374B795A942DF06B841D537A3105105B1F8FB22A08` |
| Earlier, .NET 10 | `13FC52930D9DAC7A54CCC6A8BA0743104162174F9A4E1390339702D3CA01AB29` |
| Baseline, .NET 10 | `DEC48C6C2E252557BBF4697AA509784156D25C7686A597CC49317180E97D7B09` |
| Candidate, .NET 10 | `E4165D611D12B5EE956EFCFF33CCA44191B5D0560992210CE733DA0EF90AC615` |
| Raw archive | `A1BA741A5D0597106E3DC8F220CC5C66AADB8B2D82D2BE046D415B8575E856EF` |
