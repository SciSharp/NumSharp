# Sorting on journey5, four local gaps and the uint16 comparison

**All four Windows cases improved against the previous engine and beat NumPy in both benchmark orders.** Their geometric mean speedup was **1.755×**. The two uint16 inputs ran **3.31× faster locally** and **2.78× faster on worker1** across the two frameworks. Both also beat the older engine used to investigate the reported regressions.

[Target timings](targets.csv) · [Individual runs](runs.csv) · [Earlier uint16 baseline](anchors.csv) · [Same-process comparisons](paired.csv) · [Controls](controls.csv) · [Dtype means](dtypes.csv) · [Long repeats](review.csv) · [Tests](tests.csv)

## The four Windows cases

[The previous matrix](../journey5-sort1m/controls.csv) supplied the identities. The original ratios were close to 1×. In the fresh baseline-only test all four already measured above 1×. In the interleaved runs the old engine trailed NumPy once in eight observations. This is why the gain below uses a fresh measurement of `64a29014` alongside `27bb3fac`.

| .NET | Input | Earlier NPY/NS | Before → after (µs) | Gain | Matched NPY/NS before → after |
| --- | --- | ---: | ---: | ---: | ---: |
| 8 | float64, transposed 33 × 257, flat | 0.962× | 35.70 → 33.22 | 1.07× | 1.137× → 1.222× |
| 8 | float32, 16,384 elements, 59 distinct values | 0.884× | 33.71 → 12.77 | 2.64× | 1.066× → 2.814× |
| 10 | float32, Fortran 33 × 257, last axis | 0.976× | 24.10 → 16.83 | 1.43× | 1.070× → 1.532× |
| 10 | int64, 264 × 31 | 0.939× | 18.51 → 7.93 | 2.34× | 1.003× → 2.343× |

NPY/NS is NumPy time divided by NumSharp time. Gain is old NumSharp time divided by the candidate time. The tables use geometric means of the two orders, with the best warmed time for each side in each order. The four-case mean moved from 1.068× to 1.874× NumPy.

## The two uint16 rows

The earlier comparison of `16c96087` and `64a29014` had suggested a slowdown. Repeating it on the same inputs gave 1.011× baseline speed on Windows and 0.989× on worker1, averaged across the two runtimes. For the .NET 8 dense row, reversing the order of the two assemblies in one process changed the old comparison from 1.167× to 0.879×. The size of the reported regression did not reproduce consistently.

The current change cuts time substantially versus **both** revisions. The first gain column compares against `64a29014`. The second uses an independent comparison against `16c96087`.

| Host | .NET | Input | Before → after (µs) | Gain | Gain vs older build | NPY/NS |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Windows | 8 | Dense | 12.54 → 3.91 | 3.21× | 3.52× | 17.14× |
| Windows | 8 | Offset | 6.07 → 1.84 | 3.29× | 3.64× | 6.82× |
| Windows | 10 | Dense | 12.47 → 3.78 | 3.30× | 3.40× | 17.68× |
| Windows | 10 | Offset | 6.25 → 1.81 | 3.45× | 3.38× | 7.00× |
| worker1 | 8 | Dense | 66.68 → 26.33 | 2.53× | 3.61× | 6.41× |
| worker1 | 8 | Offset | 29.90 → 10.59 | 2.82× | 2.74× | 6.97× |
| worker1 | 10 | Dense | 52.67 → 16.97 | 3.10× | 2.82× | 8.12× |
| worker1 | 10 | Offset | 28.82 → 10.68 | 2.70× | 3.04× | 6.65× |

Dense is a fresh sort of 256 × 32 elements. Offset is an in-place sort of 129 × 32, with a physical row pitch of 33 words. Against the older revision the mean gains were 3.48× locally and 3.03× on worker1. The independent single-process check was also faster against both revisions in both load orders.

## Both frameworks and hosts

All 24 combinations of the six inputs, two hosts and two frameworks beat both NumPy and `64a29014` twice. Across the six inputs and both frameworks the geometric mean gain was **2.11× locally** (1.588× → 3.349× NumPy) and **1.94× on worker1** (2.932× → 5.689× NumPy). As a sensitivity check, using each side’s median warmed round instead of its best round also favored the candidate over both references in all 48 observations. Median-based geometric mean gains against the previous engine were 2.12× locally and 1.94× on worker1.

| Input | Local .NET 8 | Local .NET 10 | worker1 .NET 8 | worker1 .NET 10 |
| --- | ---: | ---: | ---: | ---: |
| Transposed float64, flat | 1.07× | 1.04× | 1.38× | 1.38× |
| Few-value float32 | 2.64× | 2.07× | 2.81× | 2.07× |
| Fortran float32, last axis | 1.44× | 1.43× | 1.29× | 1.22× |
| int64, 31-element rows | 2.20× | 2.34× | 1.57× | 1.73× |

With seeds 7, 73 and 2026, **72 of 72** additional observations beat NumPy and **68 of 72** beat the previous engine. The four exceptions were local transposed doubles. In 41-round repeats, five of six alternate-seed double cases beat the old engine. Seed 73 on .NET 8 remained 1.5% slower but was still 1.09× NumPy. In the same process, 11 of 12 alternate-seed load-order comparisons favored the candidate. The narrowest margin is on this path, which can change sides under different timing conditions.

## Implementation

- [Integer networks](../../../src/NumSharp.Core/Backends/Default/Sorting/SortNetwork.cs) keep 8, 16 and 32 contiguous 16-bit values in their native width, using AVX2 or SSSE3 and SSE4.1. Signed keys flip the sign bit. Contiguous 29–32 element int64 and uint64 rows use the word network only when the full row fits. AVX2 masks the final load and store. The 128-bit path stages a private, padded row. A single outlier leaves the original data available to the existing sort.
- [Low-cardinality float32](../../../src/NumSharp.Core/Backends/Default/Sorting/AxisSort.Values.cs) validates four scaled coordinates at a time in the existing counting sort. Every value must round-trip bit for bit, including zero signs. The count array is private and a late miss preserves the input.
- [Strided float32](../../../src/NumSharp.Core/Backends/Default/Sorting/AxisSort.cs) gathers signed strides on AVX2 for rows of 128–1,024 elements. A vector containing a NaN or negative zero hands control back before that vector. Ordinary rows use the existing vector partitioner, then scatter through the original stride.
- [Numeric prefixes](../../../src/NumSharp.Core/Backends/Default/Sorting/AxisSort.FloatPrefix.cs) group short strided singles without AVX2 and flat Fortran-contiguous doubles of 4,096–32,768 elements. A power-of-two scale provides evenly spaced monotone buckets. Both radix passes carry every original bit. Full-value comparisons resolve collisions, with bounded insertion work before a full sort. The flat shortcut requires ascending order and excludes NaNs, negative zero and out-of-range values before reading in physical order.


## Wider sorting results

Each host and runtime ran 660 cases across 15 dtypes. The table uses only the 572 native NumPy comparisons per configuration. The [dtype report](dtypes.csv) separates the char and decimal proxies. Inputs included C and Fortran order, permutations, transposes, offsets, positive and negative strides, read-only and unaligned views, and row, column and scalar broadcasts.

| Configuration | NPY/NS before | NPY/NS after | Gain | Native cases below NumPy, before → after |
| --- | ---: | ---: | ---: | ---: |
| Windows .NET 8 | 5.046× | 5.224× | 1.035× | 2 → 0 |
| Windows .NET 10 | 5.370× | 5.586× | 1.040× | 4 → 0 |
| worker1 .NET 8 | 5.106× | 5.156× | 1.010× | 0 → 0 |
| worker1 .NET 10 | 5.225× | 5.310× | 1.016× | 0 → 0 |

All 52 native dtype means exceeded 2×. The smallest individual lead was 1.018× locally and 1.057× on worker1. These are observations for this matrix. Small leads can change between runs.

The follow-up covered 91 local and 111 worker1 input IDs on both runtimes. Every repeated native case still beat NumPy. Five local cases and ten worker1 cases lost more than 10% against `64a29014` in both initial measurements on one framework. In the two longer runs no case lost more than 10% in both orders. Individual timings on worker1 varied substantially. For example, the 1M in-place float32 control on .NET 8 ranged from 0.674× to 1.396× the prior build's speed. A further check of two char proxies on worker1 also cleared 0.90× in both orders.

The independent [same-process measurements](paired.csv) favored the new build on all six target inputs on both runtimes in both assembly load orders. The mean gain was **2.06× on Windows** and **2.02× on worker1**. The 20 native worker1 controls averaged 0.9985× against the baseline. The 1M float32 control on .NET 8 measured 0.993× and 1.007×. The weakest control was Fortran-order uint32 on .NET 8, with 1.041× and 0.851× in opposite orders (0.941× mean). Its two longer separate-process timings remained above 2.78× NumPy. Treat that as a watch item because the direction changes with assembly order.

## Correctness and memory safety

Each of the four configurations ran 7,853 cases on the candidate and the previous engine, with intrinsics enabled and disabled on the candidate. Windows also ran with SIMD capped at 128 bits. The [comparison harness](../../../benchmark/layout/simd/project_b.py) checked output signatures, layout, input preservation and errors before any timing. Verdicts were unchanged across builds and modes. All **1,024 new cases** matched NumPy exactly on every configuration.

| Per configuration against NumPy 2.5.4 | Cases |
| --- | ---: |
| Exact values and layout | 7,666 |
| Matching exceptions | 105 |
| Existing .NET axis error suffix | 60 |
| Default unstable sort permutes equal signed zeros, bytes match stable NumPy | 12 |
| Unsupported non-native byte order | 10 |

The journey5 checkout pins NumPy 2.5.4. As a separate compatibility check, NumPy 2.4.2 matched all six targets and 899 new ascending cases on Windows .NET 8 and 10, including scalar and 128-bit modes. The other 125 cases use the newer descending argument. The raw archive includes `check242.py` and both result files.

[Unit tests](../../../test/NumSharp.Tests/Sorting/SortValueGapTests.cs) check adjacent storage, read-only views, late outliers and output ownership. The [four NumPy oracle tests](../../../test/NumSharp.Tests.Oracle/Fuzz/SortValueGapOracleTests.cs) check the 16-bit networks and 64-bit narrowing, float32 histogram and gather paths, and flat double prefixes. NumPy 2.4.2 and 2.5.4 each produced the same four expected digests from 785 sorts. The archive contains the generator `oracle_digests.py` and both logs.

| Release gate | Windows .NET 8 | Windows .NET 10 | worker1 .NET 8 | worker1 .NET 10 |
| --- | ---: | ---: | ---: | ---: |
| FuzzMatrix passed / skipped | 358 / 1 | 358 / 1 | 319 / 40 | 319 / 40 |
| Sorting with intrinsics | 328 | 328 | 328 | 328 |
| Sorting with intrinsics disabled | 328 | 328 | 328 | 328 |
| Full local CI unit suite passed / skipped | 25,613 / 9 | 25,619 / 9 | — | — |

All four new oracle tests and both lifetime checks passed in all four runs, with zero failures. Windows skipped the random API soak. Worker1 also skipped platform, backend and source-dependent checks. The archive retains the list of skipped tests for each framework.

Windows used guard pages for focused sorting tests and the new short cases. Linux [SortGuard](../../../benchmark/layout/simd/SortGuard/Program.cs) passed 24,182 protected placements per runtime and mode, **96,728 total**. A clean Release rebuild with analyzers enabled also passed all 328 sorting tests per local framework.

## Reproducing the comparison

Use Release builds of the default managed engine. The isolated benchmarks used `64a29014` as the baseline, `27bb3fac` as the candidate and `16c96087` as the older uint16 comparison. Both hosts ran the same frozen [SimdAudit](../../../benchmark/layout/simd/SimdAudit.csproj) binaries with NumPy 2.5.4. Windows used an i9-13900K with AVX2, .NET 8.0.34 and 10.0.1. Worker1 used an E5-2690 v2 with AVX and 128-bit integer SIMD, .NET 8.0.34 and 10.0.15. Worker1 was under shared load, which adds noise to short timings. A read-only status check on 25 December 2026 at 09:16 UTC+02 showed the NumSharp benchmark service was still active on worker2. All tests and performance measurements used Windows and worker1.

1. Use [project_b.py](../../../benchmark/layout/simd/project_b.py) with `--dll` and `--baseline`. Pin NumPy and both engines to the same two CPUs. The Windows CPU pairs were 2/4 and 6/14. Worker1 used 3/5. Use one kernel thread, disable tiered compilation and ReadyToRun, restore inputs outside in-place timings, exclude warm-up and rotate the call order.
2. Select rows 59, 66, 100 and 166, grid 131 and values 84 via `--only`. Collect the baseline alone (23 rounds at 7 ms), then `focus` and reversed `confirm` (31 rounds at 9 ms per side). Compare the two uint16 rows independently with the older build at 31 rounds and 9 ms. Repeat the six inputs with `--seed` 7, 73 and 2026 at 17 rounds and 6 ms. Run the three local alternate inputs for rows 166 again at 41 rounds and 10 ms.
3. For parity run short, lines, buckets, partitions, edges, limits, intervals, grid, rows, values and dense without timing. Use stock and scalar modes plus narrow on Windows. For `all`, time grid, rows, dense and values at 11 rounds and 3 ms.
4. Use the [report script](../../../benchmark/layout/simd/sort_short_report.py) with `--select HOST` to collect non-target cases below 0.90× baseline or below NumPy for native dtypes in either framework. Run `extra` in reverse order at 19 rounds and 5 ms. Use `--review HOST` to select native cases below NumPy in either pass or below 0.90× baseline twice. Time both orders at 31 rounds and 9 ms.
5. The [SortPair](../../../benchmark/layout/simd/SortPair/Program.cs) comparison loads both assemblies in one process, verifies digests and alternates 41 batches in each load order. The Windows driver covers all six inputs, alternate double inputs and older builds. The worker1 driver covers the six inputs, both frameworks for every native case selected for longer review and two flagged char proxies. Both drivers and the raw batches are in the archive.
6. Extract the local archive `outputs/journey5-sort4/sort4-evidence.zip` and run the command below from the checkout. The script checks the historical case identities, input hashes, parity verdicts and timing counts before recreating the benchmark tables. Run `python PATH_TO_EXTRACTED_EVIDENCE/verify_results.py` to check the test summary, guard counts, compatibility results and median-based gains. The archive includes the test summary, TRX logs, hashes of the binaries and oracle fixtures, and individual rounds.

```text
python benchmark/layout/simd/sort_short_report.py PATH_TO_EXTRACTED_EVIDENCE OUTPUT_DIRECTORY
```

| Artifact | SHA-256 |
| --- | --- |
| Earlier build, .NET 8 | `0A658E1555626F368F04F1B7910EE7DC1D4D6D1B64447C7720F922E95BB0FC71` |
| Baseline, .NET 8 | `E4504869F018F66EE7162250D9A5CE88A410EB50F9D81B18475E2CB1B25832DA` |
| Candidate, .NET 8 | `9F509DE15230A5B25325357AD5E66B32048004FFA76A56CA64E0BB6B4C82D932` |
| Earlier build, .NET 10 | `F1D33F6E8F34D6A8127CBDCB2EC3DB0CC9E150C3DA0421458696BB0E8C60F83D` |
| Baseline, .NET 10 | `13FC52930D9DAC7A54CCC6A8BA0743104162174F9A4E1390339702D3CA01AB29` |
| Candidate, .NET 10 | `DEC48C6C2E252557BBF4697AA509784156D25C7686A597CC49317180E97D7B09` |
| Evidence archive | `C3911F8FA781827B1F08A3A42DECB1E411C3E378C6441C72E6E59A633B0E76BC` |
