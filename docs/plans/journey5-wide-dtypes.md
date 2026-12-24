# Worker2 priorities by number of slow dtypes

## Selection

The two completed managed passes of worker2 job `j5-80707ac4-20261223` measured `journey5` at `80707ac4`. Exclude ranks 1–10 from the 100 worst functions, merge aliases and method forms, and count a dtype once if at least one checked case lost in both passes. Exclude negligible timings, interference, JIT activity, unsteady cases, mismatched inputs and failed result checks. Eight functions had at least six slow dtypes. The next highest count was four.

The [167 selected cases](../../benchmark/layout/wide/selection.csv) cover 67 distinct function–dtype combinations. The worker2 measurements identify which cases to replay. The official campaign retains its original source tree, including during reruns. Worker2 still needs a separate before/after comparison of the optimized build. All before/after measurements here are local.

## Status and implementation

| Area | Status | Change |
|---|---|---|
| Six binary ufuncs | Implemented | Same-type, C-contiguous numeric operands without keywords can enter the existing trivial loop before resolving general promotions. Keep the shape and rank checks, dtype overrides, masks, output aliases and general layout paths. Arithmetic with a right-hand int32 literal retains NumPy's promotion and range checks. |
| Complex arithmetic | Implemented | A broadcast real scalar converts once to complex128 with the iterator conversion. This avoids a temporary 0-d cast array. The AVX2 complex multiply loop handles two vectors per right-hand scalar and checks both results before writing either. A NaN resumes the previous loop at the first untouched vector, including with in-place output. |
| Bitwise destinations | Implemented | Fresh fully written bitwise results can use the same single bounded slot as arithmetic results above the ordinary pool window. Reuse still requires an exact byte count, the last owner's release, the memory pressure check and the cap. |
| Flat integer extrema | Implemented | Four independent vector accumulators start at element zero. An overlapping final vector handles the tail within the allocation. On AVX2 without AVX-512VL, signed comparisons select the 64-bit lanes with a sign-bit bias for uint64. Both endpoints seed the comparisons. Blocks that improve no lane skip the blends. A run of 32 updates resumes unconditional blending. |
| Flat floating extrema | Implemented | On AVX2 the aligned loads include the seed. Put the last vector element into its lane and rotate back before NumPy's horizontal reduction. Ordered comparisons preserve signed-zero ties. NaNs through the last complete vector become canonical and the scalar tail keeps its first payload. |
| Other reductions | Retained | The new vector loops require a single unit-stride axis without an initial value. Strides, broadcasts, axis reductions, half, complex, bool, Decimal, Char and NaN-suppressing floating reductions retain their existing semantics. |
| Validation | Verified locally | See the exact checks and residuals below. |

## Local performance

[Replay instructions](../../benchmark/layout/wide/README.md) · [Full timing rows](journey5-wide-dtypes.csv) · [64-bit controls](journey5-wide-dtypes-controls.csv)

The candidate uses the library sources from commit `345377ef`. The baseline is an isolated Release build of `1823dc52`, the tip of `journey5` when work started. It includes changes since the worker2 snapshot. Both builds use the same driver in separate load contexts. Timers use .NET 8.0.34 and 10.0.1 on two P cores of the Windows i9-13900K with affinity mask `0x14`, tiered compilation and ReadyToRun disabled for the timed processes. NumPy 2.5.4 runs between the C# windows. The builds alternate first place in 13 rounds. Warm-up, input creation and validation are outside the timers. The scalar and matrix cases follow their recorded benchmark size tiers. The deterministic inputs are fresh and are shared byte for byte across the three implementations.

Each entry below is a geometric mean over the selected cases for that function, with one vote per case. NPY/NS divides NumPy time by NumSharp time. Gain divides baseline time by candidate time. Higher is better for both. The CSV includes each side's best and median window in nanoseconds per call. The tables use the best times.

| Rank | Function | Dtypes | Cases | .NET 8 NPY/NS before → after | Gain | .NET 10 NPY/NS before → after | Gain |
|---:|---|---:|---:|---:|---:|---:|---:|
| 38 | multiply | 11 | 27 | 2.589 → 2.993 | 1.156× | 2.874 → 3.222 | 1.121× |
| 77 | max | 10 | 28 | 1.198 → 1.427 | 1.191× | 1.274 → 1.530 | 1.201× |
| 81 | min | 10 | 33 | 1.253 → 1.517 | 1.211× | 1.216 → 1.576 | 1.296× |
| 46 | add | 9 | 20 | 2.608 → 2.775 | 1.064× | 2.327 → 2.766 | 1.188× |
| 43 | bitwise_xor | 7 | 15 | 2.189 → 2.820 | 1.288× | 2.061 → 2.816 | 1.366× |
| 45 | bitwise_and | 7 | 17 | 2.004 → 2.519 | 1.257× | 2.236 → 2.559 | 1.145× |
| 95 | subtract | 7 | 13 | 2.449 → 2.781 | 1.135× | 2.419 → 3.001 | 1.240× |
| 41 | bitwise_or | 6 | 14 | 1.937 → 2.465 | 1.273× | 1.859 → 2.293 | 1.233× |
| **All** | | **67** | **167** | 1.840 → 2.190 | 1.190× | 1.857 → 2.262 | 1.218× |

[Results by dtype](journey5-wide-dtypes-by-type.csv) · [19-round rechecks](journey5-wide-dtypes-rechecks.csv) · [25-round checks with build order reversed](journey5-wide-dtypes-order.csv)

| Local comparison | .NET 8 | .NET 10 |
|---|---:|---:|
| Gain using median windows | 1.208× | 1.239× |
| Improved vs baseline | 124/167 | 135/167 |
| Faster than NumPy | 160/167 | 158/167 |
| Function–dtype means above 1× NPY/NS | 67/67 | 67/67 |
| 1K array pairs, 34 cases | 1.295× | 1.223× |
| 100K flat extrema, 33 cases | 1.423× | 1.454× |
| 10M size tier, 61 cases | 1.090× | 1.138× |
| 10M 64-bit bitwise, 10 cases | 1.752× | 1.820× |
| Complex128 times an integer literal, 1K | 2.358× | 1.877× |
| 64-bit extrema controls, 12 cases | 1.831× | 1.580× |
| Rechecked cases | 20 | 23 |
| Also checked in reverse order | 7 | 3 |

The 12 controls per framework cover rising, falling and full-width random int64 and uint64 inputs for each extremum. The first AVX2 comparison loop regressed on sorted signed data. Seeding with both endpoints addresses that case. The controls alternate the two C# builds for 19 rounds and use separately measured NumPy reference times.

## Residuals

Every case with a primary gain below 0.90× or NPY/NS below 1× ran again for 19 rounds. If either condition repeated on the same metric, the builds swapped load order for a third check of 25 rounds. The order CSV normalizes the columns back to baseline and candidate. All original measurements remain in the headline figures. The machine was shared, and the largest arrays varied most as memory load changed. The memory pressure check can decline a large buffer even at the right size.

### Below NumPy in all three comparisons

- .NET 8 max (alias, uint32, 10,000,000) 0.921× / 0.959× / 0.978×
- .NET 8 min (alias, uint32, 10,000,000) 0.950× / 0.905× / 0.841×

### Gain below 0.90× in all three comparisons

- .NET 8 add (operator, int8, 10,000,000) 0.766× / 0.863× / 0.884×
- .NET 10 bitwise_and (operator, int64, 100,000) 0.671× / 0.752× / 0.876×

### Fresh-process checks

The four cases above ran in [six more fresh processes each](journey5-wide-dtypes-residuals.csv), alternating the build loaded first. Each process used 31 rounds. The figures below are medians over the six runs. Each column uses the same input and reference procedure as the main comparison.

| Runtime | Operation | Dtype and tier | Gain, best windows | Gain, median windows | NPY/NS, best windows |
|---|---|---|---:|---:|---:|
| .NET 8 | add operator | int8 10M | 1.146× | 0.932× | 4.829× |
| .NET 10 | bitwise_and operator | int64 100K | 1.031× | 0.996× | 1.297× |
| .NET 8 | amax | uint32 10M | 1.002× | 0.960× | 0.934× |
| .NET 8 | amin | uint32 10M | 0.995× | 1.013× | 0.931× |

The arithmetic and bitwise cases traded places with the baseline across fresh processes. Neither showed a consistent gain. The 10M uint32 reductions were slightly slower than NumPy on .NET 8 in this run. The [flat extrema follow-up](journey5-uint32-extrema.md) brought both above 1× for full scans. The function–dtype means also include smaller sizes, where the improvements were larger.

## Correctness

| Final build | .NET 8 | .NET 10 |
|---|---:|---:|
| Unit suite with CI exclusions | 25,495 passed, 9 skipped | 25,501 passed, 9 skipped |
| FuzzMatrix, NumPy 2.5.4 pin | 320 passed, 1 skipped | 320 passed, 1 skipped |
| Focused tests, normal | 9 passed, 0 skipped | 9 passed, 0 skipped |
| Focused tests, guard pages | 9 passed, 0 skipped | 9 passed, 0 skipped |
| Focused tests, AVX2 disabled | 9 passed, 0 skipped | 9 passed, 0 skipped |
| Guard pages, NumPy 2.5.4 | 8,769 matched | 8,769 matched |
| Guard pages, NumPy 2.4.2 | 8,769 matched | 8,769 matched |

Each timed case checks the complete output digest, shape and dtype before timing. The [edge replay](../../benchmark/layout/wide/edges.py) includes the 167 selections, vector boundaries, signed zeros, NaN payloads, raw floating bits, integer wraparound, long ordered runs and 2,028 complex arithmetic cases with a scalar on either side. The focused suite exercises 15 NumSharp storage types, C and Fortran order, offset and reversed slices, steps ending at the allocation boundary, broadcast write protection, mixed scalar promotion, masks and overlapping outputs. Char uses a uint16 proxy. Decimal uses exact whole numbers and its independent oracle.

One earlier .NET 8 unit run on efficiency cores failed the existing absolute timing test for np.nonzero (43 ms versus a 32 ms limit). It passed unchanged in isolation and in the full rerun on performance cores. The oracle's optional RandomApiSoak was skipped. No test threshold or exclusion was changed.
