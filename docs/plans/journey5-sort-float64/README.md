# Flat float64 sorting on journey5

**Worker1 .NET 10 improved from 66.03 to 59.49 µs on the original input.** The 1.110× speedup against `c0e3fe34` was consistent across all six runs. The candidate was 7.026× as fast as NumPy 2.5.4. The measured engine is `4879d959`.

[Combined results](combined.csv) · [Original comparison](anchors.csv) · [Main runs](runs.csv) · [Seed means](seeds.csv) · [Shorter batches](short_batches.csv) · [Same process](paired.csv) · [Layouts and distributions](states.csv) · [State repeats](state_repeats.csv) · [Fallback checks](fallback.csv) · [Broad controls](controls.csv) · [Dtype means](dtypes.csv) · [Control repeats](review.csv) · [Tests](tests.csv)

## Remeasurement

The [previous report](../journey5-sort2/README.md) recorded one 0.922× result on worker1 .NET 10 in reverse order. This is row 166, a 33 × 257 float64 transpose, flattened for a fresh ascending sort with seed 73. Replaying `c0e3fe34` against `7b05020f` with the same input bytes, order, warm-up and 41 rounds gave 1.308× in reverse order and 1.309× in forward order. The historical slowdown did not reproduce. The comparison below measures the new work against `c0e3fe34`.

## Original input

Gain divides the previous NumSharp time by the new time. NPY/NS divides NumPy time by NumSharp time. Higher is better for both. The table gives equal weight to the two orders of each of three batch lengths. Times and ratios are geometric means. The gain column uses the best warmed time on each side. The median column uses the median warmed time instead.

| Host | .NET | Before → after (µs) | Gain | Median gain | NPY/NS before → after |
| --- | ---: | ---: | ---: | ---: | ---: |
| Windows | 8 | 24.73 → 22.55 | 1.097× | 1.091× | 1.661× → 1.821× |
| Windows | 10 | 24.69 → 21.97 | 1.124× | 1.116× | 1.650× → 1.855× |
| worker1 | 8 | 67.01 → 65.31 | 1.026× | 1.132× | 6.473× → 6.641× |
| worker1 | 10 | 66.03 → 59.49 | **1.110×** | **1.111×** | **6.330× → 7.026×** |

On seed 73 the new build won 23 of 24 best-time comparisons and all 24 median comparisons. The exception was a 3 ms batch on worker1 .NET 8 at 0.824× by best time and 1.148× by median. The original 10 ms and 16 ms series improved on all four configurations in both orders. Loading both assemblies into one process gave 1.098× and 1.105× on Windows .NET 8 and 10, and 1.102× and 1.076× on worker1. All eight load-order comparisons improved.

## Sensitivity to input and batch length

The 88 runs across seeds 73, 7, 42 and 2026 all beat NumPy. Against the previous engine, 80 improved by best time and all 88 by median. All 16 seed, host and runtime combinations were above 1× on average.

Worker1 .NET 10 seed 7 had the smallest combined gain, 1.009× by best time and 1.128× by median. The four longer runs averaged 0.961× by best time. In the two shorter runs it was 1.112×. The same-process comparison averaged 1.067×, with one order at 0.999×. This is a small and variable lead by best time. The report keeps the original timings separate from the 121-round follow-up.

## Implementation and memory

The [flat double path](../../../src/NumSharp.Core/Backends/Default/Sorting/AxisSort.FloatPrefix.cs) is limited to fresh ascending flat sorts of Fortran-contiguous, non-C-contiguous float64 views with 4,096–32,768 elements. The input remains untouched. Nonfinite values, negative zero, out-of-range keys and excessive concentration in a high bucket still take the ordinary logical-order path.

- The first scan validates two prefixes at a time, counts both digits and places each original double into a bounded run for its low byte. This removes an extra scan and scatter on dispersed inputs. Visiting the runs in low-digit order preserves the ordering needed by the high-digit scatter.
- On overflow the failed element is still uncounted. The engine resumes at that element, keeps all validated counts and uses the same temporary buffer for the packed scatter. A late exceptional value can still decline the shortcut.
- AVX comparisons skip ordered values. If full-precision insertion work exceeds its budget, the high-digit end positions are still valid because insertion only crosses identical prefixes. The engine sorts within those groups. The existing AVX network handles groups of 8–1,024 elements. Other sizes and scalar execution use the framework sort. Equal eligible doubles have identical representations.

**Temporary memory increases.** The old pooled buffer contained one double per input. The new buffer has 256 equally spaced runs with an odd pitch. The heuristic adds about five square roots of the mean occupancy as slack. Bounds are checked before every staging write. The target requires 124,928 bytes (122 KiB) versus 67,848 bytes (66.3 KiB). The largest eligible size requires 374 KiB versus 256 KiB. These figures exclude the unchanged output and the 3 KiB histogram. No second scratch buffer is rented on overflow.

## Layout and distribution checks

Each configuration measured 32 random cases covering C-order flattening of transposes and Fortran inputs at eight sizes in default and stable modes. A further 30 cases varied the distribution at 4,096, 8,481 and 32,768 elements. Both orders beat NumPy in all 248 configurations. Against the previous engine, 225 of the 248 two-order averages improved.

| Population | Windows gain | worker1 gain |
| --- | ---: | ---: |
| Random transposed and Fortran inputs | 1.102× | 1.108× |
| Distribution checks | 1.440× | 1.387× |
| Many distinct values sharing prefixes | 2.478× | 2.019× |
| A run filled exactly | 1.927× | 2.008× |
| Overflow at the final value | 1.842× | 1.619× |

The last three rows are subsets of the distribution checks. The repeat set includes every input ID that lost on either host or runtime. The 104 longer observations all beat NumPy. The two short random losses, Windows .NET 8 case 75 and worker1 .NET 8 case 73, measured 1.163× and 1.097× against the previous build on repeat. The same-process [fallback checks](fallback.csv) found small mixed changes. For a late NaN, few distinct values and a wide exponent range, the gains were 0.990×, 0.979× and 0.996× on Windows, and 1.077×, 0.999× and 1.036× on worker1. The largest average local cost was about 2% for low-cardinality data.

## Broader sweep

The sweep covers all 15 dtypes across 660 cases per configuration. The table uses only the 572 native NumPy comparisons. Char and decimal proxies are separate in the [dtype report](dtypes.csv).

| Configuration | Before NPY/NS | After NPY/NS | Gain | Native cases below NumPy |
| --- | ---: | ---: | ---: | ---: |
| Windows .NET 8 | 5.235× | 5.285× | 1.010× | 0 |
| Windows .NET 10 | 5.542× | 5.548× | 1.001× | 1 |
| worker1 .NET 8 | 5.697× | 5.688× | 0.998× | 1 |
| worker1 .NET 10 | 5.837× | 5.825× | 0.998× | 0 |

The two initial losses were outside the changed path. Windows .NET 10 dense uint32 (rows 88) went from 0.934× to 1.077× and 1.074× NumPy on the longer runs. Worker1 .NET 8 permuted float32 (rows 153) went from 0.911× to 1.162× and 1.555×. All native controls in the longer review beat NumPy.

## Correctness and memory safety

Each host and runtime checked 10,778 cases against NumPy 2.5.4. All 601 new checks were exact. All verdicts matched the baseline across default and scalar execution, plus a Windows run with SIMD capped at 128 bits. The [harness](../../../benchmark/layout/simd/project_b.py) verifies values, shape, dtype, ownership, alignment and other layout flags, strides, source preservation and error behavior.

| Verdict per configuration | Count |
| --- | ---: |
| Exact output and layout | 10,591 |
| Matching exceptions | 105 |
| Existing .NET axis exception suffix | 60 |
| Different permutation of equal signed zeros in unstable order, exact stable NumPy bytes | 12 |
| Unsupported non-native byte order | 10 |

The [unit tests](../../../test/NumSharp.Tests/Sorting/SortValueGapTests.cs) cover offset and read-only inputs ending at the last element, full and overflowing runs and higher-rank transposes. Two [NumPy oracle tests](../../../test/NumSharp.Tests.Oracle/Fuzz/SortValueGapOracleTests.cs) cover 86 inputs. These include late NaNs, zero signs and infinities, overflows on either lane or the scalar tail, and collision groups ending at the last output element around the AVX cutoffs. NumPy 2.4.2 and the journey5 pin of 2.5.4 produced identical digests. A separate Windows check against 2.4.2 was exact on all 611 ascending inputs per runtime.

| Release gate | Windows .NET 8 | Windows .NET 10 | worker1 .NET 8 | worker1 .NET 10 |
| --- | ---: | ---: | ---: | ---: |
| FuzzMatrix passed / skipped | 362 / 1 | 362 / 1 | 323 / 40 | 323 / 40 |
| Sorting with intrinsics | 332 | 332 | 332 | 332 |
| Sorting with intrinsics disabled | 332 | 332 | 332 | 332 |
| Local CI unit suite passed / skipped | 25,617 / 9 | 25,623 / 9 | — | — |

Zero failures. Both added oracle cases and the two lifetime checks passed in every configuration. Windows skipped the optional random API soak. Worker1 also skipped platform, backend and source-dependent checks. The archive retains every skipped test name.

Windows used guard pages for the focused suites, the new matrices and the previous short cases. A clean Release build with analyzers also passed 332 sorting tests on both local runtimes. Linux [SortGuard](../../../benchmark/layout/simd/SortGuard/Program.cs) verified 24,782 protected placements per runtime and mode, **99,128 total**. The added placements include offsets of zero and one byte, and inputs ending immediately before a protected page.

## Reproduction

Use the frozen Release builds for `7b05020f` (earlier comparison), `c0e3fe34` (baseline) and `4879d959` (candidate) with NumPy 2.5.4. Both hosts used the same engine binaries. Windows used an i9-13900K with AVX2 and .NET 8.0.34 and 10.0.1. Worker1 used a Xeon E5-2690 v2 with AVX and 128-bit integer SIMD and .NET 8.0.34 and 10.0.15. Worker1 had shared load. A status-only check at 10:34 UTC+02 on 25 December 2026 showed that the full NumSharp campaign was still active on worker2. No tests or measurements ran there for this change.

1. Run [project_b.py](../../../benchmark/layout/simd/project_b.py) with [SimdAudit](../../../benchmark/layout/simd/SimdAudit.csproj), `--dll` and `--baseline`. Disable tiered compilation and ReadyToRun. Use one kernel thread, exclude warm-up and rotate NumPy and both engines within each round. Pin all sides to the same two CPUs. Windows used 2/4 and 6/14, with 0/12 for shorter batches and state repeats. Worker1 used 3/5 and 7/9.
2. Use `--suite rows`, case 166. The 41-round seed-73 runs include the same case 91 as the original replay, preserving case order and the reverse-order comparison. For the earlier comparison run seed 73 in both orders at 41 rounds of 10 ms and seed 7 at 23 rounds of 7 ms. For the candidate use both orders for seeds 73 and 7 at 41 rounds of 10 ms, plus one 31-round run at 8 ms for each of seeds 42 and 2026. Run all seeds in both orders at 81 rounds of 16 ms and again at 121 rounds of 3 ms. The [combined table](combined.csv) weights each run equally. The [main seed means](seeds.csv) exclude the separate shorter-batch sensitivity series.
3. The [SortPair](../../../benchmark/layout/simd/SortPair/Program.cs) driver checks a saved digest before alternating 41 batches in isolated assembly contexts. Load both ways. The archive contains the drivers, raw batches and signatures.
4. For parity use flatstage, flatcheck, adjacent, short, lines, buckets, partitions, edges, limits, intervals, grid, rows, values, dense and nearby without timing. For the distribution and layout checks use all 30 flatcheck IDs and nearby IDs 72–103, in both orders at 23 rounds of 6 ms. Repeat the union of IDs with a mean gain below 1× in either framework or host at 41 rounds of 10 ms in both orders.
5. For the broader sweep time grid, rows, dense and values at 11 rounds of 3 ms. Use the [report script](../../../benchmark/layout/simd/sort_flat_double_report.py) with `--select HOST` to select non-target cases below 0.90× the baseline speed or below NumPy for native types. Repeat in reverse order at 19 rounds of 5 ms. Use `--review HOST` for native IDs below NumPy in either pass or below 0.90× baseline twice. Repeat in both orders at 31 rounds of 9 ms.
6. Extract the local `outputs/journey5-sort-float64/flat64-evidence.zip` and run these commands from this checkout. The archive contains timing records, TRX reports, guard logs, digests, compatibility checks and a hash manifest.

```text
python benchmark/layout/simd/sort_flat_double_report.py EXTRACTED_DIRECTORY REPORT_DIRECTORY
python EXTRACTED_DIRECTORY/verify_results.py
python EXTRACTED_DIRECTORY/digest.py
```

| Artifact | SHA-256 |
| --- | --- |
| Earlier, .NET 8 | `9F509DE15230A5B25325357AD5E66B32048004FFA76A56CA64E0BB6B4C82D932` |
| Baseline, .NET 8 | `426754D125E66B289C090E374B795A942DF06B841D537A3105105B1F8FB22A08` |
| Candidate, .NET 8 | `0ADC0338613D612835D883A5578D6F8ACA41F5ECD77831196ED490663DF15B7F` |
| Earlier, .NET 10 | `DEC48C6C2E252557BBF4697AA509784156D25C7686A597CC49317180E97D7B09` |
| Baseline, .NET 10 | `E4165D611D12B5EE956EFCFF33CCA44191B5D0560992210CE733DA0EF90AC615` |
| Candidate, .NET 10 | `D8FFE5BF91B857B08A150A168987301AB3607E23059C2285400BCC9809DEE139` |
| Evidence archive | `32627B289C14A7F21AE64044FD1860CC270EA0AAAEF87732BC2CBE464DF28671` |
