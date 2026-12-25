# Journey5 sorting follow-up

The [previous replay](../journey5-sort93/README.md) left 23 Windows cases below NumPy twice. This pass compares the default engine at `d6719199` with `0485a208`. It keeps the same input hashes, labels, layouts and runtime assignments, then repeats the 23 inputs on worker1. All 23 historical cases ran faster than the baseline on Windows in both dedicated runs.

**Dense float32** went from **0.83× to 1.16× NumPy** on Windows. All 11 historical dense float32 cases led in both dedicated runs. Across all 23 cases the new engine was **1.37× faster locally** and **1.10× faster on worker1**. Twenty historical cases beat NumPy twice, two changed sides and one remained slightly below NumPy twice. All 23 corresponding worker1 cases beat NumPy twice.

[23 inputs on each host](gaps.csv) · [Individual timing runs](runs.csv) · [Wider controls](controls.csv) · [Dtype averages](dtypes.csv) · [Test results](tests.csv)

## Performance on the original inputs

Times are geometric means in microseconds. Before and after divide the NumPy time by the corresponding NumSharp time. A ratio above 1× means NumSharp is faster. Gain divides the baseline NumSharp time by the candidate NumSharp time. Each input has equal weight.

| Host | Runtime | Cases | Baseline µs | Candidate µs | NumPy µs | Before | After | Gain | Reverse gain |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Windows | .NET 8 | 11 | 282.46 | 206.24 | 237.86 | 0.84× | 1.15× | 1.37× | 1.37× |
| Windows | .NET 10 | 12 | 229.19 | 166.38 | 194.98 | 0.85× | 1.17× | 1.38× | 1.38× |
| **Windows** | **Both** | **23** | **253.28** | **184.38** | **214.43** | **0.85×** | **1.16×** | **1.37×** | **1.37×** |
| worker1 | .NET 8 | 11 | 887.55 | 814.00 | 4475.12 | 5.04× | 5.50× | 1.09× | 1.11× |
| worker1 | .NET 10 | 12 | 799.82 | 719.35 | 3671.41 | 4.59× | 5.10× | 1.11× | 1.09× |
| **worker1** | **Both** | **23** | **840.64** | **763.16** | **4035.99** | **4.80×** | **5.29×** | **1.10×** | **1.10×** |

The two runtimes had different historical inputs. The 13 unique inputs were run on both frameworks to avoid dropping a neighboring case. Only the 11 original .NET 8 and 12 original .NET 10 observations enter the table. One case was above NumPy on the fresh Windows baseline in the first dedicated run. All 23 were below in the reverse run.

### Dense float32

| Host | Size | Cases | Old µs | New µs | NumPy µs | Before | After | Gain | Reverse gain |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Windows | 100K | 6 | 407.38 | 278.35 | 335.04 | 0.82× | 1.20× | 1.46× | 1.44× |
| Windows | 1M | 5 | 5685.36 | 4272.51 | 4716.59 | 0.83× | 1.10× | 1.33× | 1.31× |
| worker1 | 100K | 6 | 1547.43 | 1515.14 | 6904.25 | 4.46× | 4.56× | 1.02× | 0.98× |
| worker1 | 1M | 5 | 18534.84 | 18514.31 | 85906.54 | 4.63× | 4.64× | 1.00× | 1.03× |

The Windows gain comes from the AVX2 path. Worker1 has AVX without AVX2, so dense float32 retained its radix path. Its 11-case gain was 1.012× in the first run and 1.003× in the second. The worker1 improvement across the full target set comes mainly from dispersed 32-bit keys. Full-range int32 improved by 1.49× and 1.53× in the two runs.

## Status of the 23 Windows cases

- **20 ahead twice.** All 14 float32 and three float64 cases, both low-cardinality uint32 cases and the .NET 8 full-range int32 case.
- **Two mixed.** Full-range .NET 10 int32 reached 0.999× and 1.048× NumPy. Full-range .NET 8 uint32 measured 1.002× and 0.984×.
- **One below twice.** Full-range .NET 10 uint32 measured 0.993× and 0.987×. The remaining margin was under 1.3% in the two dedicated runs. It is sensitive to ordering and load. Keep this case on the list.

### Longer repeats and different input data

Both extra 31-round runs were faster than the old engine in every one of the 23 cases. The first led NumPy on all 23 and the second led on 21. **18 of 23 led in all four dedicated Windows runs.** The five that changed sides across those runs are below. The wide control column is an additional 11-round run embedded in the full matrix.

| Input | Primary | Reverse | Long | Long reverse | Wide control |
|---|---:|---:|---:|---:|---:|
| .NET 10 wide int32, 16,384 | 0.999× | 1.048× | 1.037× | 1.084× | 1.039× |
| .NET 8 wide uint32, 16,384 | 1.002× | 0.984× | 1.053× | 1.044× | 1.076× |
| .NET 10 wide uint32, 16,384 | 0.993× | 0.987× | 1.067× | 1.026× | 0.812× |
| .NET 10 float32, 1M in place | 1.098× | 1.004× | 1.043× | 0.938× | 1.031× |
| .NET 10 float64, 1M in place | 1.065× | 1.037× | 1.257× | 0.951× | 1.058× |

Three additional seeds gave the following results. The checks used new bytes and the same shapes, strides, dtypes and operations. Each row represents all 23 selected inputs. These runs are separate from the original-input score.

| Seed | Windows gain | Windows vs NumPy | worker1 gain | worker1 vs NumPy |
|---|---:|---:|---:|---:|
| 7 | 1.35× | 1.15× | 1.12× | 5.15× |
| 73 | 1.37× | 1.20× | 1.10× | 4.81× |
| 2026 | 1.39× | 1.18× | 1.06× | 4.70× |

All 33 additional dense float32 cases on Windows beat NumPy. The two Windows losses among the 69 alternate-seed cases were the full-width .NET 10 int32 and uint32 rows for seed 7. Those ratios fell to 0.82×. Worker1 beat NumPy on all 69. The next investigation should control for process startup order and memory placement on full-width integers, then isolate the two in-place 1M cases without assuming that a single near-tie will repeat.

## Wider controls

The separate full matrix has 44 measured inputs for each dtype, host and runtime, covering the grid, row, distribution and dense suites. Char and Decimal are included in [the per-dtype table](dtypes.csv) as proxies. Char uses uint16 and Decimal uses exact binary fractions with a float64 reference. The native means exclude these proxies and the separate 10M suite.

| Host | Runtime | Native cases | Before | After | Gain | Below NumPy |
|---|---|---:|---:|---:|---:|---:|
| Windows | .NET 8 | 572 | 4.92× | 4.94× | 1.003× | 13 → 0 |
| Windows | .NET 10 | 572 | 5.21× | 5.27× | 1.012× | 15 → 3 |
| worker1 | .NET 8 | 572 | 4.96× | 4.94× | 0.995× | 1 → 2 |
| worker1 | .NET 10 | 572 | 5.29× | 5.28× | 0.998× | 1 → 1 |
| **Total** | | **2,288** | **5.09×** | **5.10×** | **1.002×** | **30 → 6** |

The overall change on this wider mix is negligible. The 52 native dtype means all led NumPy. The lowest was Windows .NET 10 float64 at 1.95×. The six individual losses were Windows .NET 10 float64 in place at 1K, int32 rows of 31 and full-width uint32, worker1 .NET 8 permuted int8, and low-cardinality complex128 on worker1 under both runtimes.

The Windows recheck of int32 rows of 31 and the worker1 recheck of .NET 8 low-cardinality complex128 also came in just behind NumPy. No native Windows control had a gain below 0.90× on both the wider run and its extra check.

Eleven worker1 controls had a gain below 0.90× in both the wider run and its extra check. On the [27-round rechecks](worker-checks.csv), two .NET 8 cases were still sensitive to the run. Int8 and int32 rows of length 31 measured 0.59× and 0.69× baseline on CPUs 3 and 5, then 0.99× and 1.01× on CPUs 0 and 6 after the oracle. All 11 reached at least 0.90× baseline on that last CPU pair. Load and placement both changed, so these measurements do not establish a single cause.

### Separate 10M controls

Across 52 native cases, the geometric mean changed from 8.69× to 8.91× NumPy, a 1.025× gain. Windows improved by 1.037× and worker1 by 1.014×. The four Windows float32 and float64 cases still fell below NumPy at this size. All 26 native worker1 cases were above NumPy. These controls do not enter either of the primary comparisons.

| Runtime | Windows dtype | Baseline / new gain | New vs NumPy |
|---|---|---:|---:|
| .NET 8 | Float32 | 1.03× | 0.82× |
| .NET 10 | Float32 | 1.06× | 0.88× |
| .NET 8 | Float64 | 1.30× | 0.78× |
| .NET 10 | Float64 | 1.22× | 0.85× |

Worker1 initially showed gains below 0.90× on .NET 10 int8, both int64 runs and .NET 8 uint64. The same four cases measured 0.996× to 1.012× baseline after the oracle completed. The extra timings are preserved in [the controls](controls.csv).

## What changed

- **Dense float32.** The AVX2 path checks for NaNs and negative zero while building ordered integer keys and writing the first partition to private scratch. A late exception can restart the normal path with every source bit intact. The fast path covers contiguous arrays from 4,096 through 1,048,576 elements. Eight- and 16-element rows sort in registers, with the same exceptional-value checks.
- **Wide integers.** The first partition can read a dense 1D source directly into the result of an ascending sort. A sample selects this route, leaving ordered and narrow-range inputs eligible for their existing shortcuts. Signed int32 compares in signed lanes. For eight aligned bins the counters stay in registers and the whole range is validated before writing. On hosts with 128-bit SIMD and no AVX2, dispersed keys can use the existing two-digit prefix sort.
- **Float64.** Ordinary contiguous rows of 4,096 through 32,768 elements can use the double network. Broad exponents favor the prefix path. After a large high-word radix sort the engine corrects actual inversions within a bounded budget. If that budget runs out, full sorting of tied prefixes can still recover every bit.
- **Common network.** Vector comparisons choose a median of three medians. The partition masks the incomplete first vector and commits only the active lanes. Up to 16 vectors share the column network with private padding. Both runtimes generated code with zero calls inside the eight-vector block for ushort, uint, int and double. The index-sorting path is unchanged.

The narrower partition prototype lost to radix sorting on worker1. A direct floating-point network lost to integer keys on dense float32. Extending the double network to long rows also regressed. Those routes were dropped. The first integrated version slowed small float32 rows, which prompted the final register path. The final Windows controls measured gains of 2.59× and 2.82× for eight columns, and 1.70× and 1.65× for 16 columns on .NET 8 and .NET 10, respectively.

## Parity and safety

The project on this branch pins NumPy **2.5.4**. All four host/runtime combinations returned the same classifications across 6,139 cases each. Every supported output and exception matched the frozen NumSharp baseline. Of these, 456 new cases per configuration cover partition cutoffs, unaligned and read-only inputs, late exceptions and histogram misses. All 456 matched NumPy exactly.

| Per host/runtime | Cases | Meaning |
|---|---:|---|
| Exact | 5,952 | Output bytes, dtype, shape, strides, flags and source preservation or in-place identity. Includes the Char and Decimal proxy checks. |
| Matching exception | 105 | Error class and message agree. |
| Axis error suffix | 60 | Same axis error with the existing .NET parameter suffix. |
| Signed-zero order | 12 | The unstable NumPy sort permutes equal zeros differently. The stable NumPy output matches byte for byte. |
| Unsupported | 10 | Non-native byte order is rejected at setup. Decoded controls pass. |

Cases include flat and axis-based calls, stable and descending orders, empty and scalar inputs, positive and negative strides, transposes, Fortran order, 3D permutations, zero-stride broadcasts, offsets, alignment flags, read-only views, invalid axes and exceptional numbers. Both hosts ran with intrinsics enabled and disabled. Windows also ran with AVX disabled.

The [new unit tests](../../../test/NumSharp.Tests/Sorting/SortValueGapTests.cs) exercise signed range boundaries, extreme pivots, late NaNs and a large prefix collision. The [NumPy digest tests](../../../test/NumSharp.Tests.Oracle/Fuzz/SortValueGapOracleTests.cs) check every lane of short float32 rows, all remainders of the first partition and lengths on either side of the large cutoffs. Windows used guard pages for the focused suite and the new partition cases. The Linux [protected mapping checks](../../../benchmark/layout/simd/SortGuard/Program.cs) passed 23,808 placements in each runtime and hardware mode, 95,232 total. They cover both ends of the mapping and verify fresh results, in-place bytes and untouched gaps.

| Gate | Windows .NET 8 | Windows .NET 10 | worker1 .NET 8 | worker1 .NET 10 |
|---|---:|---:|---:|---:|
| Sorting, stock | 320 | 320 | 320 | 320 |
| Sorting, intrinsics disabled | 320 | 320 | 320 | 320 |
| FuzzMatrix passed | 348 | 348 | 309 | 309 |
| FuzzMatrix skipped | 1 | 1 | 40 | 40 |
| Full Release suite passed | 25,605 | 25,611 | — | — |
| Full Release suite skipped | 9 | 9 | — | — |

There were zero failures. The full local suite excludes `OpenBugs` and `HighMemory`. Worker1 ran the sorting, memory safety and full FuzzMatrix gates. All three new NumPy digest tests passed on both runtimes and hosts.

## Reproduction

Use [SimdAudit](../../../benchmark/layout/simd/SimdAudit.csproj) in Release and [project_b.py](../../../benchmark/layout/simd/project_b.py) with `--dll` and `--baseline`. Both hosts used the same frozen binaries. The Windows i9-13900K supports AVX2 and ran .NET 8.0.34 and 10.0.1. Worker1 is a Linux Xeon E5-2690 v2 with AVX and 128-bit integer SIMD, running .NET 8.0.34 and 10.0.15. Worker2's existing NumSharp benchmark was active at the read-only checks. No measurements ran there.

The single-threaded harness pins NumPy and both .NET processes to the same CPU pair. Windows used CPUs 2 and 4, with 6 and 14 for the reverse check. The two longer runs swapped pairs. Worker1 used CPUs 2 and 4 for both dedicated runs. The baseline-only replay and seed sensitivity runs used 3 and 5 there. The machines were shared. Avoid interpreting a small difference around 1× as a guaranteed win. Tiering and ReadyToRun were disabled. Input restoration is outside the timer for in-place operations. Each row checks the results first, excludes three calibration batches, rotates the order of the timed engines and reports their individual best per-call times.

1. Run [sort_followup.py](../../../benchmark/layout/simd/sort_followup.py) with `ROOT OUTPUT --ids-only` to select the union of historical IDs per suite. Use `--only` with each ID file on both frameworks. Store Windows JSONL files in `ROOT/results` and collect worker1's under `ROOT/worker/results`.
2. For each framework and suite the filename is `verified-{tf}-{phase}-{suite}.jsonl`, where `tf` is 8 or 10. The initial `base-{tf}-pre-{suite}.jsonl` uses the baseline alone with 11 rounds at 4 ms. The two dedicated phases are `focus` and `confirm`, each with 23 rounds at 6 ms. Reverse the case order for `confirm`. Windows also runs `long` and `back` with 31 rounds at 9 ms, reversing the latter. The sensitivity phases `seed7`, `seed73` and `seed2026` use the corresponding `--seed` and 17 rounds at 5 ms, reversing the middle run.
3. Run all `grid`, `rows`, `dense` and `values` cases in phase `all` with 11 rounds at 3 ms. Generate `--extra-ids` per host, then run `extra` in reverse order with 19 rounds at 5 ms. This selection covers non-target inputs with a gain below 0.90× or a native ratio below 1× on either runtime. Use `big-large` for the separate 10M suite with five rounds at 2 ms. For the worker1 rechecks, take the union of the additional native controls that trailed NumPy in the wider run or measured a gain under 0.90× twice. Use 27 rounds at 8 ms for `cross` on CPUs 3 and 5, then repeat in reverse on CPUs 0 and 6 after the oracle for `alternate`. Worker1 also reruns large IDs 1, 7 and 8 on CPUs 0 and 6 as `bigcheck-large`, with nine rounds at 3 ms in reverse order.
4. Use `parity` with zero timed rounds on all four main suites plus `edges`, `intervals`, `limits` and `partitions`. Specify `--modes stock narrow scalar` on Windows and `--modes stock scalar` on worker1. Run `python benchmark/layout/simd/sort_followup.py ROOT OUTPUT` to verify case IDs, hashes, repeat signatures, rounds and parity counts and regenerate the timing CSVs.

### NumSharp.dll SHA-256

| Build | .NET 8 | .NET 10 |
|---|---|---|
| Baseline | `5D9B0E059AB1D1AEEC2D1831F0FAAAC26B1037C3810FE0C975D6B82B60B4442A` | `8879D6E3762983AEC4A25811827898F1A1FBEE95D3411B3227BF70B2E8754E0D` |
| Candidate | `4F06F69C4A9CEAAF268EB289D5628BDE9CFE3717D0A6BF871070EE0B7CAD603A` | `E2EF997CB1DBDAED73DB647560926A4C233C90FC71520D52357FEA065C6626EB` |
