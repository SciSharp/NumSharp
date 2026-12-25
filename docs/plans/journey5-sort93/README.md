# Journey5 value sorting on Windows and worker1

The 93 historical cases improved from **0.79× to 1.40× NumPy** in the main run. The new engine was **1.78× faster** than the frozen `df001fc9` baseline. A reverse-order run gave 0.78× to 1.41× and a 1.79× gain. The implementation is in `d5a0b96a`.

**67 cases beat NumPy twice, 23 stayed below it twice and three were mixed.** Of the 67, 63 crossed from below NumPy in the main comparison and four already led on that fresh baseline. The original list came from the 93 `sort` entries with both `after` and `confirm_ratio` below 1 in [the prior control list](../journey5-gap-closure/controls.csv). The first baseline-only replay reproduced 85 losses. The main interleaved replay reproduced 88. All 93 were retained and all input hashes matched.

Against the prior engine, **84 of 93 improved twice**, seven changed direction and two were slightly slower twice. The two were Windows .NET 10 float64 flat transposed rows and the 1M in-place float64 case. Their gains ranged from 0.977× to just under 1×.

[Original 93 with results](gaps.csv) · [All timings](timings.csv) · [Dtype means](dtypes.csv) · [Follow-up runs](followups.csv)

## Before and after

Times and ratios are geometric means across host, runtime, suite and case ID. Before and after divide NumPy time by NumSharp time. Ratios above 1× favor NumSharp. Gain is old NumSharp time divided by new NumSharp time. Each input has one vote. The runtime rows below contain different sets of historical cases.

| Host | Runtime | Cases | Old µs | New µs | NumPy µs | Before | After | Gain | Ahead twice | Mixed | Below twice |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Windows | .NET 8 | 48 | 35.95 | 20.05 | 27.89 | 0.78× | 1.39× | 1.79× | 35 | 2 | 11 |
| Windows | .NET 10 | 38 | 39.68 | 22.19 | 30.00 | 0.76× | 1.35× | 1.79× | 26 | 0 | 12 |
| worker1 | .NET 8 | 6 | 115.97 | 77.65 | 137.13 | 1.18× | 1.77× | 1.49× | 5 | 1 | 0 |
| worker1 | .NET 10 | 1 | 84.98 | 31.50 | 74.43 | 0.88× | 2.36× | 2.70× | 1 | 0 | 0 |
| **Total** | | **93** | **40.75** | **22.92** | **32.18** | **0.79×** | **1.40×** | **1.78×** | **67** | **3** | **23** |

| Original dtype | Cases | Before | After | Gain | Ahead twice |
|---|---:|---:|---:|---:|---:|
| Boolean | 3 | 0.79× | 4.24× | 5.40× | 3 |
| Int32 | 20 | 0.78× | 1.46× | 1.88× | 18 |
| UInt32 | 20 | 0.78× | 1.44× | 1.86× | 16 |
| Int64 | 1 | 0.99× | 1.38× | 1.39× | 1 |
| UInt64 | 1 | 1.49× | 1.83× | 1.23× | 1 |
| Float32 | 25 | 0.75× | 1.22× | 1.63× | 10 |
| Float64 | 19 | 0.80× | 1.13× | 1.42× | 14 |
| Complex128 | 4 | 1.00× | 2.72× | 2.72× | 4 |

## Implementation and status

- **Packed integer rows and strided lines.** AVX2 validates that the entire prefix fits 16-bit keys. A sorting network merges eight vectors by columns. A tail of up to four keys uses ordered insertion. Larger values retain all their bits through the full-width network. A strided row uses one gather and scatter. The 18 historical grid cases all beat NumPy twice. Windows .NET 10 in-place sorting of 1,000 uint32 values went from 2.29 to 0.87 µs.
- **Physical row traversal.** Higher-rank positive dense permutations with a unit inner stride visit each independent line exactly once. Negative, overlapping, broadcast and gapped layouts retain the ordinary iterator when this proof fails. Contiguous and strided short Boolean rows count only canonical bytes. The offset Boolean case improved from 12.40 to 0.60 µs on Windows .NET 8.
- **Order and small value ranges.** Reverse runs can include identical ties after checking for negative zero and NaN. Complex rows verify real and imaginary order. Counting exact binary fractions requires a full range and representation check. The Windows .NET 10 reversed float32 case improved from 74.78 to 3.54 µs. The .NET 8 float64 case with few distinct values improved from 240.47 to 34.42 µs.
- **Full-width keys.** Two nine-bit digits can group dispersed keys, with bounded insertion work and a fallback that retains every key. AVX2 partitions medium 32-bit key arrays between the existing buffers with a recursion bound and a network for the leaves. No index permutation uses the new value-only partitioner.
- **Rejected changes.** A 64-key leaf and extension to million-element arrays lost time in dense float32 trials. Three-digit float32 radix experiments did not give a reliable advantage over the selected paths. The eight-vector merge is limited to packed integers. Separating the four-vector block kept .NET 8 from emitting calls inside the comparison loop, checked with JIT disassembly.

## Remaining work

The [next sorting replay](../journey5-sort23/README.md) remeasures all 23 cases listed below and the corresponding worker1 inputs with the updated kernels.

The **23 repeat losses** are all on Windows. Their geometric mean improved from 0.71× to 0.85×, a 1.20× gain. The case IDs below refer to [the measured inputs](gaps.csv).

| Priority | Cases | Where NumPy still leads | Next investigation |
|---|---:|---|---|
| 1 | 11 | Float32 dense, 100K and 1M, IDs 93–98 across both runtimes except .NET 10 ID 97 | Profile scatter bandwidth and time spent converting ordered keys. Include all three copy and in-place forms. |
| 2 | 6 | Wide int32, uint32 and float32, values IDs 40, 48 and 80 on both runtimes | Reduce histogram and collision cleanup cost. The wide integers gained over 1.5× and remain near 0.73× NumPy. |
| 3 | 3 | Flat transposed float64, rows ID 166 on both runtimes, and float32 ID 152 on .NET 10 | Measure C-order materialization separately. Preserve the source order of equal signed zeros and NaN payloads. |
| 4 | 2 | Few distinct uint32 values, ID 52 on both runtimes | Check the final histogram scan and fills for a small occupied interval. |
| 5 | 1 | Float64 dense 1M in place, ID 107 on .NET 10 | Compare the high-word scatter with full-width tie handling. |

The three mixed cases were repeated twice more. These diagnostic runs do not replace earlier results.

| .NET 8 input | Main | Reverse order | Third | Fourth |
|---|---:|---:|---:|---:|
| Windows float64 dense 1K, copy then sort | 1.114× | 0.988× | 0.997× | 1.129× |
| Windows float32 transposed flat | 1.018× | 0.971× | 0.970× | 0.934× |
| worker1 float64 permuted 3D | 0.651× | 1.578× | 1.567× | 1.842× |

## Wider controls

All 15 dtypes ran on both hosts and frameworks. The primary mean covers 44 calls for each of the 13 NumPy-native dtypes on each configuration. Char uses uint16 as its reference. Decimal uses exactly representable dyadic values and a float64 reference. Their before/after data is in the CSVs, tagged as proxies and excluded from native speed claims.

| Host | Framework | Native calls | Before | After | Gain | Below NumPy |
|---|---|---:|---:|---:|---:|---:|
| Windows | .NET 8 | 572 | 4.41× | 4.91× | 1.11× | 64 → 13 |
| Windows | .NET 10 | 572 | 4.72× | 5.17× | 1.10× | 56 → 15 |
| worker1 | .NET 8 | 572 | 5.33× | 5.49× | 1.03× | 3 → 1 |
| worker1 | .NET 10 | 572 | 5.24× | 5.45× | 1.04× | 6 → 1 |
| **All** | | **2,288** | **4.91×** | **5.25×** | **1.07×** | **129 → 30** |

All 52 native dtype means exceeded 1×. The lowest was Windows .NET 8 float64 at 1.92×. Two additional native cases outside the 93 trailed NumPy twice. These were Windows .NET 10 float32 dense 1M copy then sort and worker1 .NET 10 complex128 with few values.

The separate 10-million-element suite covered all 15 dtypes. Across 52 native cases the geometric mean changed from 8.836× to 8.842× NumPy, effectively flat at 1.001× baseline. All 26 worker1 cases beat NumPy. On Windows, float32 and float64 remained below 1× on both frameworks in both measurements. The worker1 .NET 8 uint8 case measured 0.84× baseline once and 1.01× on repeat.

Eight worker1 controls had a gain under 0.90× on the main and extra runs. None stayed below 0.90× on both longer 25-round checks. Four still measured slower than baseline on both longer runs. These were int16 rows of 16 on .NET 8 and Boolean rows of 16, float32 rows of eight and constant float32 on .NET 10. They all remained faster than NumPy. Worker1 was shared and load varied. The [diagnostic timings](followups.csv) preserve that variability.

## Correctness and safety

Each of the four configurations completed 5,683 cases across the primary, edge, interval and new boundary suites, with the same verdicts. All results and exceptions matched the baseline engine. Windows covered stock, AVX disabled and all hardware intrinsics disabled. Worker1 covered stock and all hardware intrinsics disabled.

| NumPy comparison per configuration | Count | Interpretation |
|---|---:|---|
| Exact | 5,496 | Output bytes, dtype, dimensions, flags and strides, with input preservation or in-place identity as applicable. Char and Decimal use the proxies described above. |
| Matching exception | 105 | Same error type and text. |
| Axis error detail | 60 | Same error class and NumPy message with an additional .NET parameter suffix. |
| Default zero order | 12 | The unstable NumPy order differed only in signs among equal zeros. NumSharp matched the stable NumPy bytes. |
| Unsupported | 10 | Non-native byte order is rejected on setup. Decoded controls passed. |

Coverage includes C and Fortran order, rank zero to four, axis and flat forms, empty and singleton axes, transposes, higher-rank permutations, offset and padded views, positive and negative steps, zero-stride broadcast rows, columns and scalars, read-only inputs, aligned and unaligned buffers, stable and descending sorts, invalid inputs and exceptional numbers. The 1,297 new boundary cases per configuration all matched exactly. They test lengths near the packing, histogram, partition and vector tail cutoffs and include steps that end on the final element.

- The sorting suite passed 316 tests on each host and runtime, both with and without hardware intrinsics. Windows used `NUMSHARP_DEBUG_GUARD_PAGES=1` for these runs and the new boundary suite. Linux checked 23,040 protected placements per runtime per mode, 92,160 in total. Each checked a fresh result, preservation of the source and the physical bytes after in-place sorting.
- The Windows Release suite excluding `OpenBugs` and `HighMemory` passed 25,601 tests on .NET 8 and 25,607 on .NET 10, with nine skips each. Worker1 ran the sorting suite, guard checks and full oracle.
- Both [new NumPy digest tests](../../../test/NumSharp.Tests.Oracle/Fuzz/SortValueGapOracleTests.cs) and the [independent boundary tests](../../../test/NumSharp.Tests/Sorting/SortValueGapTests.cs) check the new routes. The packed merge test covers all 4,225 pairs of zero counts for two 64-element binary runs.

### Full NumPy oracle

| FuzzMatrix host | Runtime | Passed | Failed | Skipped |
|---|---|---:|---:|---:|
| Windows | .NET 8 | 345 | 0 | 1 |
| Windows | .NET 10 | 345 | 0 | 1 |
| worker1 | .NET 8 | 306 | 0 | 40 |
| worker1 | .NET 10 | 305 | 0 | 41 |

Both sorting digest tests passed in all four runs. On worker1 .NET 10 the extra skip was `Lifetime`. Its detection control was missed in all 40 attempts, making the combined run inconclusive for that test. The isolated rerun passed all 361 cases with eight control hits in 40 attempts. The [test counts](tests.csv) keep that rerun separate.

## Reproduction

- Use independent Release builds of [SimdAudit](../../../benchmark/layout/simd/SimdAudit.csproj) from `df001fc9` and `d5a0b96a`, with NumPy 2.5.4. The same frozen DLLs ran on both hosts. Windows used an i9-13900K with AVX2 and runtimes 8.0.34 and 10.0.1. Worker1 used a Xeon E5-2690 v2 with AVX and 128-bit integer SIMD and runtimes 8.0.34 and 10.0.15. Worker2's NumSharp service was active at the status checks. No work was scheduled there.
- Run [project_b.py](../../../benchmark/layout/simd/project_b.py) with `--dll` for the candidate and `--baseline` for the old DLL. Both workers and NumPy inherit the same two-CPU affinity. The main pairs were 2/4 on Windows and 3/5 on worker1. Windows used 6/14 for the reverse run. The harness disables tiering and ReadyToRun, uses a single compute thread, checks the answers before timing and rotates engine order. It excludes three calibration batches and takes the best per-call time from each engine independently. In-place inputs are restored outside the timer.
- Run [sort_gap_report.py](../../../benchmark/layout/simd/sort_gap_report.py) with `ROOT OUTPUT --ids-only` to recover the union of original IDs. The baseline-only `base-{tf}-pre-{suite}.jsonl` uses nine rounds on that union. The main `verified-{tf}-all-{suite}.jsonl` uses 11 rounds at 3 ms on each of `grid`, `rows`, `dense` and `values`. The `confirm` run uses the union, reverse order and 17 rounds at 5 ms. Only exact original host/runtime/ID matches enter the 93.
- Generate `--extra-ids` per host after both runtimes finish. Repeat the extra sets with the same reverse settings. These include cases outside the union with a gain below 0.90× or a ratio below 1× on either runtime. The `third` and `fourth` runs recheck mixed results for 25 rounds at 8 ms. Worker1's `stress` and `repeat` runs recheck controls for 25 rounds at 12 ms. The separate `big-large` file uses five rounds at 2 ms for the 10M suite. Reverse-order `repeat-large` checks use nine rounds on Windows and 11 on worker1.
- Use zero timed rounds for `verified-{tf}-parity-{suite}.jsonl`, covering the four main suites plus `edges`, `intervals` and `limits`. Collect Windows files under `ROOT/results` and Linux files under `ROOT/worker/results`. Run `python benchmark/layout/simd/sort_gap_report.py ROOT OUTPUT` to check case counts, verdicts, historical input hashes and repeated results, then regenerate the CSVs. The scorecards count a result as ahead when its unrounded ratio reaches 1.0.

### Frozen NumSharp.dll SHA-256

| Build | .NET 8 | .NET 10 |
|---|---|---|
| Baseline | `E71200A33F3498D19A35F70DC069F058BC2A1B98363B13F9377D91D54FCD3BFE` | `288AD6A7F6E7D9F01A9DAA7D6B78ADDE496C207F8333400ED94BDDC7728FC07A` |
| Candidate | `5D9B0E059AB1D1AEEC2D1831F0FAAAC26B1037C3810FE0C975D6B82B60B4442A` | `8879D6E3762983AEC4A25811827898F1A1FBEE95D3411B3227BF70B2E8754E0D` |
