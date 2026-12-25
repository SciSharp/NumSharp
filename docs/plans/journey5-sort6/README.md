# Sorting on journey5, six remaining controls and 10M floats

**All six historical gaps closed.** Every one was faster than the old engine and beat NumPy in both dedicated runs. The geometric mean speedup over `b86d4566` was **2.85×**. All eight combinations of host, runtime and 10M floating dtype also improved twice, with a **1.60×** geometric mean speedup. The implementation and checks are in `b0a0935b`.

[Target timings](targets.csv) · [Individual runs and seeds](runs.csv) · [All controls](controls.csv) · [Dtype means](dtypes.csv) · [Longer repeats](review.csv) · [Tests](tests.csv)

## What was measured

The [previous control file](../journey5-sort23/controls.csv) defined six native losses outside the 10M suite. These are five distinct inputs because worker1's complex128 input was below NumPy on both runtimes. We retained those exact host, framework, shape, layout, operation and input-hash combinations. We also ran each input on the other configurations, then measured dense 10M float32 and float64 on all four. This gives 28 combinations. All 28 beat NumPy in both orders.

**Gain** is the old NumSharp time divided by the new one. **NPY/NS** is NumPy time divided by NumSharp time. Higher is better for both. Each time and ratio below is the geometric mean of the two dedicated runs. Within a run we used the best warmed time per call for each implementation.

## Six historical cases

| Host | .NET | Input | Before → after (µs) | Gain | NPY/NS before → after |
| --- | ---: | --- | ---: | ---: | ---: |
| Windows | 10 | int32, 264 × 31 | 9.37 → 6.53 | 1.44× | 0.975× → 1.399× |
| Windows | 10 | float64, 1,000 in place | 3.91 → 2.80 | 1.39× | 1.066× → 1.487× |
| Windows | 10 | uint32, 16,384 full range | 39.26 → 28.11 | 1.40× | 0.899× → 1.256× |
| worker1 | 8 | int8, permuted 7 × 11 × 129 along axis 1 | 70.71 → 19.73 | 3.58× | 1.517× → 5.437× |
| worker1 | 8 | complex128, 16,384 on a binary grid | 1,189.30 → 148.18 | 8.03× | 1.132× → 9.089× |
| worker1 | 10 | complex128, same input | 1,294.87 → 194.04 | 6.67× | 1.096× → 7.315× |

The old engine already beat NumPy on some fresh runs. Five of the twelve baseline observations were below 1×. Holding the six historical identities fixed gives **1.099× → 3.133× NPY/NS** overall. The local three went from 0.978× to 1.378× and the worker1 three from 1.235× to 7.124×. All 60 additional measurements of the five inputs with seeds 7, 73 and 2026 beat NumPy.

## Dense 10M elements

| Host | .NET | Dtype | Before → after (ms) | NumPy (ms) | Gain | NPY/NS before → after |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Windows | 8 | float32 | 67.50 → 42.62 | 59.54 | 1.58× | 0.882× → 1.397× |
| Windows | 8 | float64 | 132.64 → 65.92 | 118.50 | 2.01× | 0.893× → 1.798× |
| Windows | 10 | float32 | 68.00 → 43.65 | 61.96 | 1.56× | 0.911× → 1.419× |
| Windows | 10 | float64 | 129.07 → 66.59 | 113.77 | 1.94× | 0.881× → 1.708× |
| worker1 | 8 | float32 | 206.92 → 159.56 | 1,063.29 | 1.30× | 5.139× → 6.664× |
| worker1 | 8 | float64 | 385.38 → 225.17 | 1,061.65 | 1.71× | 2.755× → 4.715× |
| worker1 | 10 | float32 | 213.79 → 171.51 | 1,026.23 | 1.25× | 4.800× → 5.983× |
| worker1 | 10 | float64 | 442.91 → 277.61 | 1,175.78 | 1.60× | 2.655× → 4.235× |

The large suite measures a fresh ascending `np.sort` of a contiguous 1D vector. Windows improved from **0.892× to 1.571×** NumPy. Worker1 improved from **3.665× to 5.312×**. On an independent seed 7 all eight large cases stayed ahead of NumPy and improved by 1.21–1.95× over the baseline. Worker1 was under variable shared load. Compare implementations within each host, as the CPUs and runtimes also differ.

## What changed

- **Large floating arrays.** Expanding the AVX2 partition cutoff alone slowed 10M doubles by 8–12% locally. The [new path](../../../src/NumSharp.Core/Backends/Default/Sorting/AxisSort.FloatBuckets.cs) groups values by sign, exponent and five fraction bits directly into the output starting at 4,194,304 elements. Two nine-bit passes on one bucket at a time finish float32. For float64 the sorter retains each full double, resolves collisions with bounded insertion work and sorts a bucket by value if the budget runs out. NaNs, infinities, negative zero, ordered samples and unsuitable distributions use the previous paths. The benchmark's largest bucket contained 100,671 elements. Its temporary histogram plus scratch requested 468,220 bytes for singles and 1,329,656 bytes for doubles, before pool rounding and excluding the result.
- **Short integers.** The [networks](../../../src/NumSharp.Core/Backends/Default/Sorting/SortNetwork.cs) sort contiguous 8–16 byte keys with SSSE3 and SSE4.1. End loads overlap inside the row. AVX2 packs 25–32 int32 or uint32 values only after every lane fits. The final load and store are masked.
- **Full-width int32 and uint32.** [VectorKeySort](../../../src/NumSharp.Core/Backends/Default/Sorting/VectorKeySort.cs) distributes sampled wide, unordered vectors of 4,096–32,768 keys into ordered ranges before sorting each range with the existing AVX2 network or partitioner. Blocks hold 144 keys. Overflow restarts from the untouched input. Worker1 lacks AVX2, so its 32-bit paths remain unchanged.
- **Short doubles and complex values.** [Value kernels](../../../src/NumSharp.Core/Backends/Default/Sorting/AxisSort.Values.cs) dispatch eligible 896–1,024 contiguous doubles to AVX2 partitioning. For contiguous complex lines of 8,192 or more values a 64 × 64 histogram counts exact binary coordinates in real-then-imaginary order. Every coordinate must round-trip exactly, including the zero sign. One miss retains the general complex sort.

## Wider controls

[The 660-input matrix](controls.csv) covers 15 dtypes, including char and decimal proxies. The native summary below uses 572 inputs per host and runtime after excluding the two proxies. It covers dense copy, fresh and in-place sorts, C and Fortran layouts, transposes, offsets, reversed and strided slices, broadcasts, small and large rows, several distributions, and stable and descending variants.

| Host | .NET | NPY/NS before | NPY/NS after | Gain | Below NumPy before → after |
| --- | ---: | ---: | ---: | ---: | ---: |
| Windows | 8 | 4.958× | 5.049× | 1.018× | 10 → 3 |
| Windows | 10 | 5.263× | 5.341× | 1.015× | 3 → 3 |
| worker1 | 8 | 5.245× | 5.292× | 1.009× | 0 → 0 |
| worker1 | 10 | 5.159× | 5.214× | 1.011× | 1 → 0 |

All 52 native dtype means beat NumPy. The lowest was Windows .NET 10 float64 at 1.969×. All six original gaps also beat NumPy in this wider run. The six different Windows control losses were outside the requested target set.

| .NET | Windows control | First NPY/NS | Repeat | Longer runs |
| ---: | --- | ---: | ---: | --- |
| 8 | float32 1M in place | 0.926× | 0.915× | 1.029× / 1.029× |
| 8 | int64 16,384 constant | 0.987× | 1.036× | 1.081× / 1.029× |
| 8 | uint64 16,384 constant | 0.922× | 0.948× | 1.045× / 0.921× |
| 10 | float32 1M in place | 0.952× | 0.858× | 0.935× / 1.022× |
| 10 | float64 1M in place | 0.997× | 0.934× | 1.036× / 0.992× |
| 10 | int64 16,384 full range | 0.908× | 1.143× | 1.104× / 1.133× |

Both hosts ran 31-round checks of the controls with a NumPy loss in either pass or a gain below 0.90× in both. The 1M in-place float32 and float64 timings changed sides in at least one configuration, as did the constant uint64 vector. Three Windows controls initially lost over 10% twice against the baseline. None lost that much in either longer check. On worker1, four controls lost over 10% in both early passes. Three recovered in the longer runs. The .NET 8 unaligned uint32 control measured 0.801× and 0.917× baseline, then 0.999× and 0.989× when isolated on two other CPU pairs for 41 rounds at 15 ms. It beat NumPy in every pass. Treat its baseline comparison as inconclusive. See [both orders](review.csv).

The mirror cases exercise the same inputs outside their original host and runtime. Do not infer a gain from the NumPy ratio alone. For example, worker1's .NET 8 int32 rows of 31 were 2.74× NumPy but 0.91× the previous engine's speed in the dedicated pair. That host cannot execute the new AVX2 path.

## Verification

Every host and runtime recorded the same results on **6,475 parity inputs**. All supported results and exceptions matched the frozen baseline across the hardware modes. There were **6,288 exact NumPy matches**, including all 336 new cases, and **105 matching errors**. The other 82 classifications were unchanged.

| Cases | Existing difference |
| ---: | --- |
| 60 | Both sides throw AxisError. The .NET message appends the argument name and value. |
| 12 | The default unstable float sort orders equal signed zeros differently. The bytes match NumPy's stable order. |
| 10 | Non-native byte order is unsupported by NumSharp. |

The [unit cases](../../../test/NumSharp.Tests/Sorting/SortValueGapTests.cs) check both integer signs at block capacities, a failed final insertion, view gaps, large exceptional arrays and complex coordinates. The [oracle cases](../../../test/NumSharp.Tests.Oracle/Fuzz/SortValueGapOracleTests.cs) use independently computed NumPy 2.5.4 digests, including last-lane misses, signed zeros and large prefix collisions.

| Check | Windows .NET 8 | Windows .NET 10 | worker1 .NET 8 | worker1 .NET 10 |
| --- | ---: | ---: | ---: | ---: |
| FuzzMatrix passed / skipped | 351 / 1 | 351 / 1 | 312 / 40 | 312 / 40 |
| Sorting, hardware enabled | 323 | 323 | 323 | 323 |
| Sorting, intrinsics disabled | 323 | 323 | 323 | 323 |
| Release unit suite passed / skipped | 25,608 / 9 | 25,614 / 9 | — | — |

No test failed. The local oracle skipped RandomApiSoak. Linux recorded its own platform and fixture skips. All three new oracle tests ran and passed on each host and runtime. Windows ran the focused suite plus the bucket and partition cases with guard pages. A clean build with analyzers enabled passed the 323 local sorting tests under both runtimes. Linux [SortGuard](../../../benchmark/layout/simd/SortGuard/Program.cs) passed 23,812 placements per runtime and mode, **95,248** total, including protected boundaries for the large float inputs. See [test counts](tests.csv).

## Reproduction

1. Build [SimdAudit](../../../benchmark/layout/simd/SimdAudit.csproj) in Release at each revision and stage each runtime separately. The baseline binaries were preserved from the prior run. Windows used an i9-13900K with AVX2 and .NET 8.0.34 / 10.0.1. Worker1 used a Xeon E5-2690 v2 with AVX and 128-bit integer SIMD and .NET 8.0.34 / 10.0.15. Both ran the same managed binaries. Worker2's full NumSharp benchmark remained active at both read-only checks. No work was scheduled there.
2. Use [project_b.py](../../../benchmark/layout/simd/project_b.py) with the branch's pinned NumPy 2.5.4, a fresh process per suite, two CPUs for each side and one thread. Windows used CPUs 2 and 4 or 6 and 14. Worker1 used 3 and 5, with 2 and 4 then 6 and 8 for the isolated uint32 checks. Tiered compilation and ReadyToRun were disabled. Validate outputs, unchanged inputs, shapes, strides and flags before timing. Restore in-place inputs outside the clock. Rotate NumPy, baseline and candidate order within the warmed rounds.
3. Save files as `verified-{tf}-{phase}-{suite}.jsonl` in `results` and `worker/results`. Use `--only` with dense 101, rows 27 and 72, values 48 and 100, and large 10 and 11. The initial `base-{tf}-pre-*` runs measured the old engine alone against NumPy for 17 rounds at 5 ms or 5 rounds at 3 ms for large inputs. The dedicated runs used 23 rounds at 6 ms, or 7 rounds at 3 ms for the 10M inputs. Reverse the order in `confirm` relative to `focus`. Use 17 rounds at 5 ms for alternate seeds on the five smaller inputs and 7 rounds at 3 ms for seed 7 on the large inputs.
4. For `parity`, use no timed rounds and include the edges, intervals, limits, partitions, buckets, grid, rows, dense and values suites. Compare stock and scalar on both hosts plus narrow on Windows. Run grid, rows, dense and values as `all` for 11 rounds at 3 ms. Select the union across frameworks of non-target cases with a gain below 0.90× or a native loss against NumPy, using the report script's `--select` option. Repeat those as `extra` for 19 rounds at 5 ms in reverse order. Both `review` and `reverse` use 31 rounds at 9 ms.
5. The ignored evidence archive is `outputs/journey5-sort6/sort6-evidence.zip`. Extract it and run the command below from the repository root. The [report script](../../../benchmark/layout/simd/sort_six_report.py) checks the saved identities, signatures, mode verdicts, round counts and sample counts before writing the measurement tables. The archive includes the test summary and TRX files.

```text
python benchmark/layout/simd/sort_six_report.py PATH_TO_EXTRACTED_EVIDENCE OUTPUT_DIRECTORY
```

| Artifact | SHA-256 |
| --- | --- |
| Baseline, .NET 8 | `4F06F69C4A9CEAAF268EB289D5628BDE9CFE3717D0A6BF871070EE0B7CAD603A` |
| Candidate, .NET 8 | `0A658E1555626F368F04F1B7910EE7DC1D4D6D1B64447C7720F922E95BB0FC71` |
| Baseline, .NET 10 | `E2EF997CB1DBDAED73DB647560926A4C233C90FC71520D52357FEA065C6626EB` |
| Candidate, .NET 10 | `F1D33F6E8F34D6A8127CBDCB2EC3DB0CC9E150C3DA0421458696BB0E8C60F83D` |
| Evidence archive | `1EAD2716FBE3FBB23792FC0BBD2D9054FC56EE5B03F47DA7B652FDDECAB151C4` |
