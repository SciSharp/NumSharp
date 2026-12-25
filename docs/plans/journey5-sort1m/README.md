# Sorting on journey5, 1M in-place floats and 64-bit integers

**All six local controls beat NumPy and improved over the old engine in both orders.** Their geometric mean gain was **1.45×**. All five distinct inputs repeated on Windows and worker1 under .NET 8 and .NET 10 also beat both references twice. On the six original inputs, NPY/NS moved from 1.042× in the matched baseline to **1.509×**. The 1M float sorts alone improved by **1.17× locally** and **1.36× on worker1** across both runtimes.

[20 target combinations](targets.csv) · [Individual runs](runs.csv) · [All controls](controls.csv) · [Dtype means](dtypes.csv) · [Long repeats](review.csv) · [Tests](tests.csv)

## Fixed observations

The [previous run](../journey5-sort6/controls.csv) defines the six historical Windows observations. The exact input bytes, dtype, layout, shape, operation and framework are fixed. Five of the six were below NumPy in the first baseline-only check on this run. In interleaved testing the previous engine was closer to NumPy. Two of its twelve observations on these six inputs were below NumPy. The speedup uses fresh timings of both engines.

| .NET | Input | Earlier NPY/NS | Matched baseline | Candidate | Gain |
| --- | --- | ---: | ---: | ---: | ---: |
| 8 | float32 in place, 1M | 0.926× | 1.036× | 1.169× | 1.13× |
| 10 | float32 in place, 1M | 0.952× | 1.024× | 1.163× | 1.14× |
| 10 | float64 in place, 1M | 0.997× | 0.989× | 1.190× | 1.20× |
| 8 | int64, constant | 0.987× | 1.056× | 2.026× | 1.92× |
| 8 | uint64, constant | 0.922× | 1.007× | 2.079× | 2.06× |
| 10 | int64, full range | 0.908× | 1.146× | 1.735× | 1.51× |

NPY/NS is NumPy time divided by NumSharp time. Gain is old NumSharp time divided by new NumSharp time. Values above 1× favor the candidate. Ratios and times are geometric means of two independent runs, taking the best warmed time in each. Worker1 was under variable shared load. Its absolute times and ratios should be compared within that host.

## In-place floats

| Host | .NET | Dtype | Before → after (ms) | NumPy (ms) | Gain | NPY/NS |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Windows | 8 | float32 | 4.064 → 3.603 | 4.210 | 1.13× | 1.169× |
| Windows | 10 | float32 | 4.072 → 3.587 | 4.171 | 1.14× | 1.163× |
| Windows | 8 | float64 | 7.459 → 6.230 | 7.927 | 1.20× | 1.272× |
| Windows | 10 | float64 | 8.039 → 6.681 | 7.947 | 1.20× | 1.190× |
| worker1 | 8 | float32 | 18.943 → 15.335 | 85.900 | 1.24× | 5.602× |
| worker1 | 10 | float32 | 20.031 → 14.067 | 87.815 | 1.42× | 6.243× |
| worker1 | 8 | float64 | 28.720 → 19.394 | 88.142 | 1.48× | 4.545× |
| worker1 | 10 | float64 | 26.805 → 20.264 | 88.171 | 1.32× | 4.351× |

The [line sorter](../../../src/NumSharp.Core/Backends/Default/Sorting/AxisSort.cs) reuses the existing key buffer to group contiguous floating lines from 524,288 through 4,194,303 elements. [Bucket order](../../../src/NumSharp.Core/Backends/Default/Sorting/AxisSort.FloatBuckets.cs) accounts for the sign once per group. The final pass writes directly into the original view. The existing fresh-vector path still handles 4,194,304 elements and above.

- On AVX2, float32 groups use the [vector partitioner](../../../src/NumSharp.Core/Backends/Default/Sorting/VectorKeySort.cs) and short sorting networks. Within each group the sign is fixed. Negative groups are reversed to restore numeric order.
- Other CPUs use two nine-bit passes. Double precision keeps the original 64-bit values and resolves any remaining ties by comparing the full values.
- The input is qualified before any write. Exceptional values, unsuitable distributions and non-unit-stride lines retain their previous routes. Ordered runs and compact binary fractions retain their existing fast paths.

## Fresh integer sorts

All vectors below contain 16,384 elements. A constant input contains ones. Full range uses the same deterministic raw bytes as the previous run.

| Host | .NET | Input | Before → after (µs) | Gain | NPY/NS |
| --- | ---: | --- | ---: | ---: | ---: |
| Windows | 8 | int64 full range | 100.31 → 68.60 | 1.46× | 1.716× |
| Windows | 10 | int64 full range | 107.13 → 70.74 | 1.51× | 1.735× |
| Windows | 8 | int64 constant | 4.69 → 2.44 | 1.92× | 2.026× |
| Windows | 10 | int64 constant | 4.59 → 2.36 | 1.94× | 2.103× |
| Windows | 8 | uint64 constant | 4.93 → 2.39 | 2.06× | 2.079× |
| Windows | 10 | uint64 constant | 4.76 → 2.39 | 2.00× | 2.030× |
| worker1 | 8 | int64 full range | 294.94 → 207.18 | 1.42× | 3.957× |
| worker1 | 10 | int64 full range | 262.49 → 217.58 | 1.21× | 3.607× |
| worker1 | 8 | int64 constant | 24.45 → 11.73 | 2.08× | 14.981× |
| worker1 | 10 | int64 constant | 27.11 → 13.87 | 1.95× | 13.896× |
| worker1 | 8 | uint64 constant | 31.67 → 13.46 | 2.35× | 13.169× |
| worker1 | 10 | uint64 constant | 33.13 → 13.88 | 2.39× | 12.343× |

The [constant-vector copy](../../../src/NumSharp.Core/Backends/Default/Sorting/AxisSort.Values.cs) checks equality while copying into new storage using `Vector<ulong>`. A short sample only chooses the route. The complete copy, including the scalar tail, must pass before the sorter can skip ordering. One mismatch triggers the normal sort on the private copy.

For dispersed int64 and uint64 lines from 4,096 through 32,768 keys, [two leading radix digits](../../../src/NumSharp.Core/Backends/Default/Sorting/AxisSort.FloatPrefix.cs) separate most values. Every comparison still uses full-width keys. A collision-heavy input can fall back to the full radix sorter on the same permutation.

## Sensitivity

All 60 additional observations beat both references. Seeds 7, 73 and 2026 changed the float inputs and the full-range integer vector. The two constant profiles always contain ones, so the report labels their 24 observations as repeats. Independent minimum, maximum and interior values added 24 checks. All beat both references, with geometric mean gains of 2.26× on Windows and 2.14× on worker1. The same-process comparison also confirmed every targeted speedup in both load orders.

The eight fresh 10M float controls also remained faster than both references. Ratios ranged from 1.34× to 1.81× NumPy on Windows and 4.42× to 6.56× on worker1. These controls stay separate from the 1M in-place results.

## Impact on the wider matrix

Each host and runtime ran 660 inputs across 15 dtypes. The table excludes the two proxies, char and decimal, leaving 572 native cases per configuration. The [control rows](controls.csv) cover C and Fortran order, offsets, reversed and strided slices, transposes, broadcasts, read-only and unaligned views, copies, in-place sorting, and different value distributions.

| Host | .NET | NPY/NS before | NPY/NS after | Gain | Below NumPy before → after |
| --- | ---: | ---: | ---: | ---: | ---: |
| Windows | 8 | 5.030× | 5.026× | 0.999× | 6 → 2 |
| Windows | 10 | 5.348× | 5.336× | 0.998× | 2 → 2 |
| worker1 | 8 | 5.107× | 5.102× | 0.999× | 0 → 0 |
| worker1 | 10 | 5.006× | 5.072× | 1.013× | 2 → 0 |

All 52 native dtype means stayed above NumPy. The lowest was Windows .NET 8 float64 at 2.005×. The wider average changed little. All six requested observations also beat NumPy in the matrix. Four other Windows cases fell below NumPy in the first pass, then changed sides on repetition.

| .NET | Other Windows control | Matrix | Repeat | Longer AB / BA | Isolated |
| ---: | --- | ---: | ---: | ---: | ---: |
| 8 | float64 transposed, flat | 0.962× | 1.296× | 1.225× / 1.151× | 1.122× |
| 8 | float32 few distinct values | 0.884× | 1.167× | 0.981× / 1.106× | 1.064× |
| 10 | float32 Fortran order | 0.976× | 1.178× | 1.137× / 1.034× | 1.051× |
| 10 | int64, 264 × 31 | 0.939× | 0.987× | 1.028× / 1.077× | 1.039× |

In separate processes two .NET 8 uint16 controls (32-element rows, dense and offset) lost over 10% against the baseline in multiple runs. The [same-process checks](paired.csv) put the dense case at 1.12× and 0.82× baseline when reversing load order, and the offset case at 1.01× and 1.02×. Both remained faster than NumPy throughout. These baseline comparisons are inconclusive. Worker1's two controls flagged twice for a loss over 10% recovered in the longer runs.

## Correctness and validation

All four host and framework combinations produced the same classifications on **6,829** public API inputs. Each supported outcome matched the old engine, including the results and error signatures in the different SIMD modes. All 354 new cases matched NumPy 2.5.4 exactly.

| Classification | Inputs per host/runtime |
| --- | ---: |
| Exact result | 6,642 |
| Matching error type and message | 105 |
| AxisError with the existing .NET argument suffix | 60 |
| Default unstable zero signs differ, bytes match NumPy stable order | 12 |
| Unsupported non-native byte order | 10 |

[Unit tests](../../../test/NumSharp.Tests/Sorting/SortValueGapTests.cs) cover offset views, untouched neighbours, read-only inputs, ownership and late constant misses. The [oracle tests](../../../test/NumSharp.Tests.Oracle/Fuzz/SortValueGapOracleTests.cs) use NumPy-generated SHA-256 digests for the in-place thresholds, prefix collisions, signed zeros and late exceptions. The three new oracle tests passed on both hosts and runtimes.

| Final run | Windows .NET 8 | Windows .NET 10 | worker1 .NET 8 | worker1 .NET 10 |
| --- | ---: | ---: | ---: | ---: |
| FuzzMatrix passed / skipped | 354 / 1 | 354 / 1 | 315 / 40 | 315 / 40 |
| Sorting with SIMD enabled | 325 | 325 | 325 | 325 |
| Sorting with intrinsics disabled | 325 | 325 | 325 | 325 |
| Release unit suite passed / skipped | 25,610 / 9 | 25,616 / 9 | — | — |

- The first Windows .NET 8 Release suite had one failure. An unrelated wall-clock assertion for `np.nonzero` measured 43 ms against a 32 ms limit. It passed in isolation and in a complete repeat on the same binaries with the original threshold.
- The initial worker1 oracle runs lacked the random API inventory and checkout marker in the isolated lab. After restoring the six fixture files from the checkout, both inventory tests passed individually on both runtimes. The first .NET 8 scaled lifetime control was inconclusive. It passed separately and in the full rerun. Both complete FuzzMatrix reruns passed with the restored fixtures and the same tested binaries. The [test table](tests.csv) includes initial attempts and reruns.
- Windows used guard pages for the focused sorting suites and the lines, buckets and partitions cases. Linux [SortGuard](../../../benchmark/layout/simd/SortGuard/Program.cs) passed 24,056 placements per runtime and mode, **96,224** total. A clean Release rebuild with analyzers enabled passed all 325 sorting tests on each local runtime.

## Reproduction

Use the default engine at `16c96087` and `dbd96765` with the branch's NumPy 2.5.4 pin. Stage identical Release [SimdAudit](../../../benchmark/layout/simd/SimdAudit.csproj) binaries on both hosts. Windows used an i9-13900K with AVX2, .NET 8.0.34 and 10.0.1. Worker1 used an E5-2690 v2 with AVX and 128-bit integer SIMD, .NET 8.0.34 and 10.0.15. Worker2’s NumSharp benchmark remained active during the read-only status checks. No lab jobs were scheduled there.

1. Run [project_b.py](../../../benchmark/layout/simd/project_b.py) with `--dll` and `--baseline`. Pin both engines and NumPy to the same two CPUs, with one thread per kernel. Windows used 2/4 and 6/14, with 10/12 for the first extended review. Worker1 used 3/5. Disable tiered compilation and ReadyToRun. Check each result before timing. Restore the unsorted input outside the in-place timer. Warm each side and rotate the call order.
2. Use `--only` with dense cases 98 and 107 and values cases 56, 59 and 67. Retain the initial baseline-only runs (17 rounds at 6 ms), then run `focus` and `confirm` (31 rounds at 9 ms) with reversed case order. The three seed phases use 17 rounds at 6 ms. Use the constants suite for the additional values (23 rounds at 6 ms), and large cases 10 and 11 as controls (7 rounds at 3 ms).
3. Run the lines, buckets, partitions, edges, intervals, limits, grid, rows, values and dense parity suites without timing in stock and scalar modes, plus narrow on Windows. For `all`, time grid, rows, dense and values at 11 rounds and 3 ms. Use the [report script](../../../benchmark/layout/simd/sort_six_report.py) with `--million --select HOST` to select non-target native losses and any non-target gain under 0.90× across both frameworks. Run these as `extra` in reverse order at 19 rounds and 5 ms.
4. Use `--million --review HOST` for native cases below NumPy in either pass or below 0.90× baseline in both. Run both orders at 31 rounds and 9 ms, plus 41 rounds and 12 ms on Windows after other local test jobs finished. The independent [SortPair](../../../benchmark/layout/simd/SortPair/Program.cs) check loads both builds in separate assembly contexts in one Windows process, checks the previously validated digests and alternates 41 batches in each load order. The archive includes the driver and raw batches.
5. Extract `outputs/journey5-sort1m/sort1m-evidence.zip` and run the command below from the checkout. The report checks input hashes, metadata, signatures, verdict counts and timing rounds. The archive also contains the TRX reports and test summary.

```text
python benchmark/layout/simd/sort_six_report.py PATH_TO_EXTRACTED_EVIDENCE OUTPUT_DIRECTORY --million
```

| Artifact | SHA-256 |
| --- | --- |
| Baseline, .NET 8 | `0A658E1555626F368F04F1B7910EE7DC1D4D6D1B64447C7720F922E95BB0FC71` |
| Candidate, .NET 8 | `E4504869F018F66EE7162250D9A5CE88A410EB50F9D81B18475E2CB1B25832DA` |
| Baseline, .NET 10 | `F1D33F6E8F34D6A8127CBDCB2EC3DB0CC9E150C3DA0421458696BB0E8C60F83D` |
| Candidate, .NET 10 | `13FC52930D9DAC7A54CCC6A8BA0743104162174F9A4E1390339702D3CA01AB29` |
| Evidence archive | `B17C5F3B9AF9D240CE3297F90D61F3AE1D3F69D0EA6FF2E0AFD75538E2BFC5D1` |
