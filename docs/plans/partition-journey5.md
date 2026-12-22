# Partition and argpartition on journey5

**22 December 2026.** The original [priority 11 workload](worker2-priority-gaps.md#top-15-status) includes 36 cases. This report compares `a8fc6f2f` with `8f1cc26f` on the same inputs. NPY/NS is NumPy time divided by NumSharp time. Above 1× means NumSharp is faster. Speedup divides the original NumSharp time by the revised time.

**The worker2 group cleared 1× on both runtimes.** On .NET 8 it moved from 0.700× to 1.171×. On .NET 10 it moved from 0.734× to 1.242×. Both operations now exceed 1× on each machine at the original weights, although 1.003× for worker2 .NET 8 `partition` is effectively a tie. All four ranked dtypes clear 1× when the two operations are combined. On worker2, `partition` alone still trails NumPy for int32 and int64.

| Step | Status |
| --- | --- |
| Reproduce the original ranking | Complete. The [historical screen](worker2-priority-gaps-screen.csv) measured 0.717× on worker2 .NET 10. The new paired baseline was 0.734×. |
| Accelerate single-rank selection | Complete at `c464277c` with follow-up changes at `8f1cc26f` for short AVX2 inputs, outer integer ranks and NaN indices. |
| Verify the contract | Complete. 15,496 comparisons across both machines and runtimes. Single-rank permutations can change. |
| Measure ranked cases and additional controls | Complete. Each machine and runtime ran all 36 ranked calls, 342 distribution controls and 1,156 layout and boundary controls. Both machines also ran the original .NET 10 benchmark classes. |
| Replay tests and confirm slower cases | Complete. [No new oracle failures or skips](#tests). One [repeatable loss](#longer-rechecks) for worker2 float32 at rank zero. |
| Refresh priority 11 | Complete. The [top 15](worker2-priority-gaps.md#top-15-status) now have 12 groups above 1× on worker2. Only priority 11 changed in this round. |

## What changed

The [single-rank selector](../../src/NumSharp.Core/Utilities/QuickSelect.Packed.cs) moves several keys at once. The old loop already compared a block in parallel but swapped the values one pair at a time. A comparison mask now indexes a lane permutation. The same permutation moves the original indices or Decimal payloads. Writes commit a prefix on the left and a suffix on the right. Holding a batch from each end keeps unread input safe. Refilling eight vectors at once reduced branching compared with a one-vector prototype.

- For an ordinary line the selector samples a pivot near the requested quantile and keeps only the remaining side. Repeated pivots separate equal keys from larger keys. A depth budget bounds the new loop. The existing selector finishes a short window.
- An ordered sample triggers a full check. If the line consists of one sorted run or two runs that wrap across the ends, the selector verifies their boundary and orders the line with at most three reversals. Mismatched samples return to general selection. Boolean lines split by truth value and retain the original bytes.
- The AVX2 implementation processes eight keys at once for 8-, 16- and 32-bit inputs. It uses four lanes for 64-bit keys, increasing to eight on AVX-512. Guarded cases include short lines, ranks near an endpoint, mixed zero signs, very long lines and unsupported hardware. Half uses signed ordering keys. Decimal uses the existing exact 64-bit key conversion where possible. Decimal outside that domain and complex128 retain the existing comparison kernels.
- The [axis driver](../../src/NumSharp.Core/Backends/Default/Sorting/AxisPartition.cs) gathers index inputs directly from their strides. Flattened selection avoids a redundant contiguous copy. The single-rank floating index loop compacts in one traversal and reverses the NaN indices at the end, preserving encounter order. The multiple-rank path keeps its existing NumPy introselect algorithm.

## Matched measurements

The [36 ranked calls per runtime](partition-journey5-official.csv) use the same NumPy measurement for both NumSharp builds. Forward and reverse are the speedups within each execution order. Median is the median paired speedup per case, aggregated with the same weights.

| Host | .NET | Workload | Before | After | Speedup | Forward | Reverse | Median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Worker2 | 8 | Group | 0.700× | 1.171× | 1.672× | 1.678× | 1.664× | 1.663× |
| Worker2 | 8 | partition | 0.544× | 1.003× | 1.843× | 1.850× | 1.845× | 1.836× |
| Worker2 | 8 | argpartition | 0.901× | 1.367× | 1.516× | 1.523× | 1.500× | 1.506× |
| Worker2 | 10 | Group | 0.734× | 1.242× | 1.693× | 1.701× | 1.690× | 1.690× |
| Worker2 | 10 | partition | 0.575× | 1.059× | 1.842× | 1.864× | 1.843× | 1.841× |
| Worker2 | 10 | argpartition | 0.936× | 1.456× | 1.556× | 1.553× | 1.549× | 1.552× |
| Windows | 8 | Group | 1.236× | 1.723× | 1.393× | 1.403× | 1.385× | 1.396× |
| Windows | 8 | partition | 1.063× | 1.650× | 1.552× | 1.560× | 1.544× | 1.541× |
| Windows | 8 | argpartition | 1.438× | 1.799× | 1.251× | 1.263× | 1.242× | 1.265× |
| Windows | 10 | Group | 1.360× | 1.894× | 1.393× | 1.387× | 1.386× | 1.376× |
| Windows | 10 | partition | 1.194× | 1.896× | 1.588× | 1.580× | 1.587× | 1.569× |
| Windows | 10 | argpartition | 1.549× | 1.892× | 1.222× | 1.217× | 1.211× | 1.206× |

### Per dtype

Before and after are NPY/NS. Group rows combine both operations for that dtype.

| Operation | Dtype | Worker2 .NET 8 | Worker2 .NET 10 | Windows .NET 8 | Windows .NET 10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Group | int32 | 0.545× → 1.034× | 0.579× → 1.093× | 0.923× → 1.542× | 1.001× → 1.593× |
| Group | int64 | 0.621× → 1.070× | 0.662× → 1.121× | 1.176× → 1.647× | 1.295× → 1.911× |
| Group | float32 | 0.876× → 1.432× | 0.895× → 1.552× | 1.417× → 2.139× | 1.557× → 2.233× |
| Group | float64 | 0.812× → 1.185× | 0.845× → 1.250× | 1.519× → 1.620× | 1.693× → 1.893× |
| partition | int32 | 0.352× → 0.782× | 0.378× → 0.825× | 0.630× → 1.293× | 0.694× → 1.403× |
| partition | int64 | 0.486× → 0.914× | 0.524× → 0.940× | 1.032× → 1.510× | 1.312× → 1.984× |
| partition | float32 | 0.727× → 1.307× | 0.741× → 1.430× | 1.229× → 2.187× | 1.262× → 2.291× |
| partition | float64 | 0.705× → 1.082× | 0.745× → 1.136× | 1.600× → 1.735× | 1.767× → 2.025× |
| argpartition | int32 | 0.844× → 1.368× | 0.886× → 1.449× | 1.353× → 1.840× | 1.446× → 1.808× |
| argpartition | int64 | 0.793× → 1.254× | 0.837× → 1.337× | 1.340× → 1.797× | 1.278× → 1.842× |
| argpartition | float32 | 1.055× → 1.569× | 1.080× → 1.684× | 1.634× → 2.092× | 1.922× → 2.176× |
| argpartition | float64 | 0.935× → 1.298× | 0.958× → 1.376× | 1.442× → 1.513× | 1.621× → 1.770× |

### Original benchmark classes

Independent [.NET 10 replay](partition-journey5-replay.csv) using the original class and method fixtures. Each build must reproduce the input and result hashes from its own validated probe run.

| Host | .NET | Workload | Before | After | Speedup | Forward | Reverse | Median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Worker2 | 10 | Group | 0.738× | 1.242× | 1.683× | 1.691× | 1.682× | 1.672× |
| Worker2 | 10 | partition | 0.580× | 1.056× | 1.821× | 1.847× | 1.825× | 1.817× |
| Worker2 | 10 | argpartition | 0.939× | 1.460× | 1.555× | 1.549× | 1.550× | 1.539× |
| Windows | 10 | Group | 1.170× | 1.649× | 1.410× | 1.394× | 1.406× | 1.369× |
| Windows | 10 | partition | 1.007× | 1.576× | 1.565× | 1.582× | 1.554× | 1.536× |
| Windows | 10 | argpartition | 1.360× | 1.726× | 1.270× | 1.228× | 1.271× | 1.220× |

### Representative calls

Times in microseconds per call on .NET 10. Size is the physical length.

| Host | Operation | Dtype | Elements | Before | After | NumPy | Speedup | NPY/NS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Worker2 | partition | int32 | 100K | 239.34 | 88.00 | 46.07 | 2.720× | 0.524× |
| Worker2 | partition | int32 | 1M | 2,734.72 | 997.53 | 777.29 | 2.741× | 0.779× |
| Worker2 | partition | float64 | 100K | 287.20 | 189.22 | 211.25 | 1.518× | 1.116× |
| Worker2 | partition | float64 | 1M | 4,013.89 | 2,230.37 | 2,131.91 | 1.800× | 0.956× |
| Worker2 | argpartition | int32 | 100K | 323.35 | 181.10 | 205.75 | 1.785× | 1.136× |
| Worker2 | argpartition | int32 | 1M | 3,952.80 | 1,924.90 | 2,505.52 | 2.054× | 1.302× |
| Worker2 | argpartition | float64 | 100K | 399.42 | 284.89 | 344.59 | 1.402× | 1.210× |
| Worker2 | argpartition | float64 | 1M | 5,460.30 | 3,238.86 | 3,480.97 | 1.686× | 1.075× |
| Windows | partition | int32 | 100K | 185.19 | 75.92 | 54.04 | 2.439× | 0.712× |
| Windows | partition | int32 | 1M | 2,309.23 | 994.47 | 1,783.97 | 2.322× | 1.794× |
| Windows | partition | float64 | 100K | 190.05 | 169.42 | 379.68 | 1.122× | 2.241× |
| Windows | partition | float64 | 1M | 4,079.85 | 3,341.13 | 5,816.20 | 1.221× | 1.741× |
| Windows | argpartition | int32 | 100K | 248.54 | 184.30 | 249.01 | 1.349× | 1.351× |
| Windows | argpartition | int32 | 1M | 3,928.20 | 2,448.10 | 4,361.80 | 1.605× | 1.782× |
| Windows | argpartition | float64 | 100K | 262.53 | 207.82 | 421.77 | 1.263× | 2.029× |
| Windows | argpartition | float64 | 1M | 5,484.25 | 5,028.20 | 5,935.65 | 1.091× | 1.180× |

**Remaining costs.** All 36 worker2 calls improved over the old engine on both runtimes. Ten calls on .NET 8 and nine on .NET 10 still trailed NumPy. The largest gap is int32 value selection at 100K. The .NET 10 function call fell from 239.34 to 88.00 µs on worker2, while NumPy took 46.07 µs. A counting prototype for narrow integer distributions was slower than the packed selector, so it was discarded.

The original Windows benchmark classes measured a lower ratio against NumPy than the separate probe. The replay gave a 1.410× speedup against the old engine, close to the probe's 1.393×. At 100K, the Windows NumPy replay times averaged 0.81× the corresponding probe times and the new NumSharp times averaged 1.03×. Both sets of observations are retained.

### Sensitivity to timing order

[These ratios](partition-journey5-sensitivity.csv) compare the new build with NumPy in each order. Median uses the paired NPY/NS ratios from all clean rounds. The group stays above 1× in both orders and at the median on each host. Worker2 .NET 8 `partition` alone comes out just below 1× at the median and in the forward order.

| Host | .NET | Workload | Forward | Reverse | Median |
| --- | ---: | ---: | ---: | ---: | ---: |
| Worker2 | 8 | Group | 1.163× | 1.171× | 1.153× |
| Worker2 | 8 | partition | 0.999× | 1.010× | 0.987× |
| Worker2 | 8 | argpartition | 1.355× | 1.359× | 1.348× |
| Worker2 | 10 | Group | 1.220× | 1.258× | 1.221× |
| Worker2 | 10 | partition | 1.041× | 1.083× | 1.041× |
| Worker2 | 10 | argpartition | 1.430× | 1.461× | 1.433× |
| Windows | 8 | Group | 1.636× | 1.931× | 1.740× |
| Windows | 8 | partition | 1.572× | 1.818× | 1.617× |
| Windows | 8 | argpartition | 1.702× | 2.051× | 1.872× |
| Windows | 10 | Group | 1.771× | 2.046× | 1.842× |
| Windows | 10 | partition | 1.795× | 1.989× | 1.803× |
| Windows | 10 | argpartition | 1.749× | 2.104× | 1.881× |

## Layout and distribution controls

The [stress cases](partition-journey5-stress.csv) include full-width integers, random inputs, two-value and constant arrays, ordered, reversed and rotated sequences, and repeated patterns. The [layout cases](partition-journey5-sweep.csv) include C and Fortran order, transpose, offset, positive and negative strides, outer reversals, read-only buffers, alignment flags, actual byte misalignment and three kinds of broadcast. The [breakdown](partition-journey5-controls.csv) separates the two operations for every dtype and for each layout of the same 3 × 2,051 last-axis fixture.

### Controls against NumPy

Each control contributes equally to its geometric mean. Comparisons against NumPy use the 13 shared dtypes. Char and Decimal have proxy values in the fixture and contribute only to comparisons between NumSharp builds. These controls have different weights and inputs from the ranked cases.

| Host | .NET | Workload | Cases | Before | After | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Worker2 | 8 | both | 1308 | 1.056× | 2.212× | 2.095× |
| Worker2 | 8 | partition | 654 | 0.971× | 2.090× | 2.154× |
| Worker2 | 8 | argpartition | 654 | 1.149× | 2.341× | 2.038× |
| Worker2 | 10 | both | 1308 | 1.133× | 2.286× | 2.018× |
| Worker2 | 10 | partition | 654 | 1.056× | 2.162× | 2.048× |
| Worker2 | 10 | argpartition | 654 | 1.216× | 2.417× | 1.988× |
| Windows | 8 | both | 1308 | 1.208× | 2.316× | 1.916× |
| Windows | 8 | partition | 654 | 1.166× | 2.358× | 2.022× |
| Windows | 8 | argpartition | 654 | 1.252× | 2.274× | 1.816× |
| Windows | 10 | both | 1308 | 1.275× | 2.372× | 1.861× |
| Windows | 10 | partition | 654 | 1.240× | 2.465× | 1.989× |
| Windows | 10 | argpartition | 654 | 1.311× | 2.282× | 1.742× |

### Speedup over the original engine

All 15 dtype averages and all 13 layout averages increased for both operations on both hosts and runtimes. Each control carries the same weight here. The flags identify cases for the [longer rechecks](#longer-rechecks). Profile and dtype rows describe the same calls grouped two ways.

| Host | .NET | Set | Cases | Speedup | Forward | Reverse | Median | Loss flags |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Worker2 | 8 | stress | 342 | 3.332× | 3.324× | 3.313× | 3.319× | 0 |
| Worker2 | 10 | stress | 342 | 3.085× | 3.066× | 3.081× | 3.076× | 0 |
| Windows | 8 | stress | 342 | 2.823× | 2.855× | 2.862× | 2.929× | 0 |
| Windows | 10 | stress | 342 | 2.685× | 2.714× | 2.733× | 2.796× | 1 |
| Worker2 | 8 | sweep | 1156 | 1.770× | 1.781× | 1.785× | 1.818× | 1 |
| Worker2 | 10 | sweep | 1156 | 1.732× | 1.739× | 1.743× | 1.779× | 3 |
| Windows | 8 | sweep | 1156 | 1.671× | 1.671× | 1.651× | 1.658× | 3 |
| Windows | 10 | sweep | 1156 | 1.639× | 1.654× | 1.626× | 1.650× | 0 |

| Dtype or profile | Cases | Worker2 .NET 8 | Worker2 .NET 10 | Windows .NET 8 | Windows .NET 10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| bool | 96 | 3.549× | 3.204× | 3.094× | 3.034× |
| int8 | 96 | 2.558× | 2.251× | 2.288× | 2.184× |
| uint8 | 96 | 2.674× | 2.261× | 2.240× | 2.157× |
| int16 | 96 | 2.885× | 2.779× | 2.688× | 2.548× |
| uint16 | 96 | 2.777× | 2.724× | 2.549× | 2.478× |
| int32 | 102 | 2.100× | 2.025× | 1.934× | 1.834× |
| uint32 | 96 | 2.187× | 2.150× | 2.005× | 1.892× |
| int64 | 102 | 1.923× | 1.896× | 1.652× | 1.576× |
| uint64 | 96 | 1.978× | 1.947× | 1.666× | 1.624× |
| float16 | 108 | 1.776× | 1.781× | 1.812× | 1.700× |
| float32 | 108 | 1.781× | 1.813× | 1.674× | 1.695× |
| float64 | 108 | 1.558× | 1.569× | 1.420× | 1.468× |
| complex128 | 108 | 1.059× | 1.057× | 1.083× | 1.080× |
| char | 96 | 2.793× | 2.737× | 2.601× | 2.566× |
| decimal | 94 | 1.063× | 1.058× | 1.064× | 1.068× |
| random | 30 | 2.266× | 2.185× | 1.889× | 1.785× |
| full-width | 30 | 2.568× | 2.377× | 2.104× | 2.031× |
| ascending | 30 | 4.575× | 3.861× | 4.236× | 3.938× |
| descending | 30 | 3.221× | 2.876× | 2.983× | 2.807× |
| constant | 30 | 4.283× | 3.758× | 4.139× | 3.994× |
| binary | 30 | 2.583× | 2.496× | 2.066× | 1.938× |
| rotated | 30 | 2.679× | 2.434× | 2.411× | 2.255× |
| organ-pipe | 30 | 8.456× | 7.861× | 6.535× | 6.282× |
| sawtooth | 30 | 3.817× | 3.638× | 3.150× | 2.984× |
| sparse | 30 | 2.423× | 2.359× | 1.973× | 1.862× |
| nearly-sorted | 30 | 3.580× | 3.347× | 2.782× | 2.693× |
| wide-domain | 12 | 1.854× | 1.831× | 1.495× | 1.519× |
| views | 388 | 2.310× | 2.229× | 2.122× | 2.045× |
| axis0 | 120 | 2.025× | 1.982× | 1.930× | 1.884× |
| flat | 120 | 1.824× | 1.818× | 1.799× | 1.797× |
| many | 120 | 1.018× | 1.017× | 1.024× | 1.029× |
| middle | 90 | 2.002× | 1.989× | 1.874× | 1.817× |
| boundary | 150 | 1.473× | 1.464× | 1.383× | 1.390× |
| rank | 120 | 1.488× | 1.448× | 1.360× | 1.321× |
| exceptional | 16 | 1.129× | 1.065× | 1.104× | 1.131× |
| zero | 16 | 1.038× | 1.013× | 1.050× | 1.050× |
| payload | 16 | 1.420× | 1.230× | 1.345× | 1.324× |

### Longer rechecks

A loss flag requires the speedup, both order-specific speedups and the paired median speedup all to be below 0.95×. The [56 longer rechecks](partition-journey5-recheck.csv) used fresh processes for 13 rounds per order at 15 ms. They include the first prototype's flags, every final flag, and all short ranked Windows cases. The repeated measures never replace a slower result in the main totals.

- The first packed implementation had 19 repeated losses on Windows and three on worker2. The final version keeps the block scan for short byte inputs and outer ranks of wide integers on AVX2. It builds the floating-point NaN index tail in one pass. None of those 22 cases met the loss criterion again.
- Eight cases triggered flags in the final sweep. Seven cleared on repeat. The one repeated loss is worker2 .NET 10 float32 `argpartition` on 8,193 contiguous elements with `kth=0` (ID 2776). It measured 0.949× the original engine speed, 0.941× at the median and 5.759× versus NumPy. This endpoint uses the existing minimum selector. The run does not establish which change accounts for the difference.
- Windows had six ranked comparisons below the old engine's best speed, all at 1K. None met the two-order loss criterion. A longer repeat of all twelve 1K calls per runtime gave 1.224× on .NET 8 and 1.196× on .NET 10. Three Windows repeats had a best-time ratio below 0.95× without agreement across orders (IDs 1498 and 1990 on .NET 8, ID 6 on .NET 10).

## Parity

The [case ledger](partition-journey5-checks.csv) records 3,874 guard-page comparisons for each runtime on each machine. The same checks ran locally against the NumPy 2.4.2 oracle version and the 2.5.4 benchmark version. Every local verdict agreed. Char uses its uint16 representation. Decimal uses a float64 proxy with exactly representable fixture values. The suite excludes byte-misaligned Decimal. Separate [unit tests](../../test/NumSharp.Tests/Sorting/PartitionPackedTests.cs) cover raw Decimal scale and sign, including a coefficient that forces the fallback.

For each host and runtime there were 800 byte-exact matches with NumPy, 2,999 valid alternate permutations and 75 matching error classes. For successful calls the source retained its bytes and metadata. Shape, result dtype, flags and strides matched NumPy. The 388 multiple-rank cases and 48 mixed-zero cases also retained the original NumSharp result bytes.

With hardware intrinsics disabled on Windows, both runtimes also completed the full matrix under guard pages. Each had 854 exact results, 2,945 valid other permutations and 75 matched errors. All 3,799 successful scalar outputs matched the previous scalar build byte for byte. The ledger records both scalar hashes separately.

**Observable ordering change.** NumPy leaves the order on either side of a single rank unspecified. The old build produced 854 byte-exact matches. The new build produced different bytes from the original on 2,067 Windows and 2,155 worker2 cases per runtime. Code that relies on the order of unselected values or a particular tied index can see a difference. The [validator](../../benchmark/layout/groups/partitioning.py) checks all indices form a permutation or every input bit pattern is retained, verifies the selected ranks, and sorts only the intervals between ranks to check both sides. The [new oracle tests](../../test/NumSharp.Tests.Oracle/Fuzz/PartitionRankOracleTests.cs) check values from independent NumPy runs through both operations.

## Tests

- Windows Release unit suites, excluding OpenBugs and HighMemory, passed 24,686 tests on .NET 8 and 24,692 on .NET 10 with nine skips each. All 301 FuzzMatrix oracle tests passed on both runtimes.
- The focused guard-page runs included 88 unit tests and four partition oracle tests per runtime and mode. Windows ran default, no FMA, no AVX and no hardware intrinsics. Worker2 also ran without AVX-512 and with the vector width preference set to 512 bits. All four oracle tests passed in each configuration. One existing string test, `Partition_LanesEqualScalar_EveryWidth`, skipped with AVX or all hardware intrinsics disabled. The other 87 passed in every mode.
- All 16 Python harness tests passed. A further 927 checks with the published driver reproduced identical verdicts locally across NumPy 2.4.2 on .NET 8 and 2.5.4 on .NET 10.

The [worker2 oracle ledger](partition-journey5-oracle.csv) records **267 passes, zero failures and 34 skips** in each of ten FuzzMatrix runs. Both runtimes ran with default settings, AVX disabled, AVX-512 disabled, preferred width 512 and all hardware intrinsics disabled. All 299 pre-existing verdicts match the [previous worker2 ledger](worker2-priority-roots-oracle.csv) in every configuration. Both new partition tests passed each time. The 34 skipped tests ran successfully on Windows. DLL hashes confirm that the tested and timed engines were identical.

## Measurement

[Reproduction instructions](../../benchmark/layout/groups/README.md#partition-and-argpartition) include the fixtures and [score calculator](../../benchmark/layout/groups/summarize_partition.py). These are matched Release comparisons of the managed DefaultEngine. The two NumSharp processes use the same probe with separate frozen engines. NumPy runs in its own process. Warm up, rotate the execution order and start fresh processes in reverse order. Tiering and ReadyToRun are off during timing. Windows uses logical CPUs 2 and 4, then 6 and 8. Worker2 uses CPU 13, then 15, in Linux CT 905. Disjoint CPU sets share the larger layout runs. Each worker2 timing job starts after a 60-second quiet check. Reject a whole round if any participant receives a monitoring flag.

The ranked comparison uses nine rounds per order at a 10 ms target. The benchmark-class replay uses seven rounds per order. Additional state and distribution controls use seven rounds at 4 ms. Require at least three clean rounds per order and take the best clean time for each participant. Average geometrically across equivalent spellings within a tier, then tiers, dtypes and members. Extra controls never enter the ranked scores.

The 36 original workloads cover both functions for float32, float64, int32 and int64 at the 1K, 100K and 10M tiers. The memory-heavy 10M tier is capped at 1M physical elements on both sides. The int32 and float64 rows also include the ndarray method spelling. In-place method timings include a fresh copy in both languages. All input hashes match the original screen. The integer survey uses [−50, 50). A [−1000, 1000) pilot distribution appears only in the wider controls.

The Windows host has a Core i9-13900K with .NET 8.0.34 and 10.0.1. Worker2 has a Xeon Platinum 8269CY with .NET 8.0.34 and 10.0.15 on Debian 13. Both timing environments use NumPy 2.5.4. The same engine binary ran on both hosts per revision and framework.

The first worker2 pass lost some control rounds to activity on sibling CPUs, clock variation or swap. All 36 ranked cases and the replay had sufficient clean rounds from the outset. For controls with fewer than three clean rounds in an order, the harness repeated that order in 20 rounds with a 10 ms target. The replacement had to match the engine, input and output hashes. All 711 repeated orders reached the sample minimum. The CSV columns `clean_forward` and `clean_reverse` record the sample counts.

In the [parity ledger](partition-journey5-checks.csv), strides are in bytes. The five flags are C contiguous, F contiguous, own data, writable and aligned. Digests use the first 16 hexadecimal digits of SHA-256. The local evidence archives in `outputs/partition` contain the original transcripts and monitoring logs, per-file SHA-256 manifests, and the frozen assemblies for each experiment. Use `journey5-8f1cc26f.zip` for this report and `journey5-c464277c.zip` for the earlier experiments.

| Engine | Runtime | NumSharp.dll SHA-256 |
| --- | ---: | ---: |
| a8fc6f2f | 8 | `24c5607d53cc8262ecccf8a801f11f6b6c84b071c9949c4c4cbff7869c2dc82e` |
| a8fc6f2f | 10 | `873e4e1b57c4ed0d2f33686be7b96b6aaf65c4412f0df54f6b06ad5b0d2d35fd` |
| 8f1cc26f | 8 | `c9fd26db5a2a30107d7b08e645e301c066b6a1f9cde272e0aba7a71e48a79d4a` |
| 8f1cc26f | 10 | `372ed353fb038876b38fa2ccf76fa4de170e636775c9150f3e5f247a2ffcbb26` |
