# Partition and argpartition across 15 dtypes

Measured December 18, 2026. The baseline is `journey5` at `5cef0356`. The final
managed DefaultEngine is `6ea1d9de`. Batch 2 extends the value partition
cases from the [worker2 survey](worker2-top-10-dtypes.md) to include
`argpartition` and both ndarray methods.

[One middle position, all 720 timings](partition.csv) ·
[Three positions, all 180 timings](partition-multi.csv)

## Results

The candidate improved **all 900 cases in both timing orders**. The median
gain was **2.48×**, with individual gains from 1.18× to 8.09×. NumSharp matched or beat
NumPy in 690 of 840 timed comparisons. Decimal has no native NumPy timing.

**Gain** divides old NumSharp time by new NumSharp time. **NPY/NS** divides
NumPy time by new NumSharp time. Higher is better in both. Median gains give
each tested call equal weight. Actual workloads can have a different mix.

| Platform | One position | Three positions | Faster than baseline / 300 | Faster in both orders / 300 | NPY/NS ≥ 1, one / 224 | NPY/NS ≥ 1, three / 56 |
|---|---:|---:|---:|---:|---:|---:|
| Windows .NET 8 | 2.68× | 2.73× | 300 | 300 | 192 | 56 |
| Windows .NET 10 | 2.42× | 2.44× | 300 | 300 | 192 | 56 |
| worker2 .NET 10 | 2.43× | 2.34× | 300 | 300 | 138 | 56 |

### By API

The first three columns of gains cover `kth=n//2` at 1K, 100K, 1M and 10M
elements. The survey capped its largest tier at 1M, so the last size here
adds an actual 10M line. The last three columns cover the unsorted list
`kth=[75000, 25000, 50000]` on 100K elements. The `ndarray.partition` timers
include a fresh copy per call in NumPy and NumSharp to avoid feeding a
previous partition back to the selector.

| API | .NET 8 | .NET 10 | worker2 | Three, .NET 8 | Three, .NET 10 | Three, worker2 |
|---|---:|---:|---:|---:|---:|---:|
| `np.partition` | 2.54× | 2.28× | 2.35× | 2.87× | 2.42× | 2.42× |
| `ndarray.partition` | 2.53× | 2.25× | 2.36× | 2.86× | 2.36× | 2.42× |
| `np.argpartition` | 2.80× | 2.51× | 2.48× | 2.59× | 2.60× | 2.33× |
| `ndarray.argpartition` | 2.85× | 2.50× | 2.48× | 2.60× | 2.59× | 2.33× |

### Remaining gap on 32-bit integers

The largest remaining gap on worker2 is single-position value partition on
int32 at 100K. NumPy's x86 path can reorder a whole block. The managed
scanner keeps the original sequence of swaps. The speedup in this batch
still leaves NumPy about five times faster there. Times below are in µs.

| API | Input | Before | After | NumPy | Gain | NPY/NS |
|---|---|---:|---:|---:|---:|---:|
| `np.partition` | Int32 | 456.06 | 237.35 | 46.91 | 1.92× | 0.198× |
| `ndarray.partition` | Int32 | 455.64 | 237.69 | 46.03 | 1.92× | 0.194× |
| `np.argpartition` | Int32 | 686.17 | 324.95 | 205.94 | 2.11× | 0.634× |
| `ndarray.argpartition` | Int32 | 684.23 | 325.98 | 202.13 | 2.10× | 0.620× |
| `np.partition` | UInt32 | 459.56 | 229.83 | 46.82 | 2.00× | 0.204× |
| `ndarray.partition` | UInt32 | 458.40 | 230.77 | 46.04 | 1.99× | 0.199× |
| `np.argpartition` | UInt32 | 684.77 | 323.93 | 199.40 | 2.11× | 0.616× |
| `ndarray.argpartition` | UInt32 | 686.47 | 324.35 | 194.98 | 2.12× | 0.601× |

### By dtype

The first three medians summarize 16 cases per dtype. The last three
summarize four cases per dtype. The CSVs give the individual times.

| Dtype | .NET 8 | .NET 10 | worker2 | Three, .NET 8 | Three, .NET 10 | Three, worker2 |
|---|---:|---:|---:|---:|---:|---:|
| Boolean | 2.90× | 3.39× | 2.80× | 2.77× | 2.59× | 2.51× |
| SByte | 2.79× | 2.66× | 2.81× | 2.91× | 2.59× | 2.47× |
| Byte | 2.80× | 2.65× | 2.55× | 2.98× | 2.58× | 2.48× |
| Int16 | 2.75× | 2.36× | 2.58× | 2.57× | 2.31× | 2.33× |
| UInt16 | 2.72× | 2.37× | 2.31× | 2.71× | 2.44× | 2.38× |
| Char | 2.82× | 2.36× | 2.29× | 2.68× | 2.51× | 2.37× |
| Int32 | 2.61× | 2.32× | 2.08× | 2.49× | 2.32× | 2.12× |
| UInt32 | 2.62× | 2.32× | 2.09× | 2.50× | 2.27× | 2.11× |
| Int64 | 2.17× | 1.90× | 1.76× | 2.19× | 2.02× | 1.79× |
| UInt64 | 2.04× | 1.79× | 1.75× | 2.17× | 1.96× | 1.79× |
| Half | 3.49× | 3.32× | 3.50× | 3.64× | 3.35× | 3.61× |
| Single | 2.68× | 2.43× | 2.54× | 2.63× | 2.62× | 2.24× |
| Double | 2.16× | 1.94× | 1.99× | 2.33× | 2.30× | 1.84× |
| Decimal | 2.52× | 3.04× | 3.04× | 4.09× | 5.13× | 4.61× |
| Complex | 5.41× | 3.43× | 3.72× | 4.17× | 4.08× | 3.64× |

## What changed

* The block scans compare 128 elements using Vector256 instructions where
  available. Two small tables expand comparison masks into offsets in the
  original left or right scan order. Pivot choices, swaps and the scalar
  crossing rules stay intact. Each select retains its own crossing condition.
* Boolean uses zero versus nonzero, Char uses unsigned 16-bit order and Half
  compares signed magnitude keys with both zeros equal. AVX2 complex blocks
  compare real components first and use imaginary components for ties. Any
  NaN in the pivot or block reverts to NumPy's full complex comparison.
* Vectors and matrices use their offsets and strides directly. Higher ranks
  retain NDIter. Contiguous index results serve as the working index column.
  Strided results still scatter. Float lines use a vector NaN check and rent
  a temporary tail only for single-position selection on a line with NaNs.
* Decimal lines of at least 256 elements can use exact billionths keys if
  every coefficient fits uint32 and every scale is at most nine. The value
  path carries the original coefficient, sign and scale. This costs 16 bytes
  of scratch per element, including for a contiguous in-place call. A wider
  coefficient or scale selects the full Decimal comparison path before
  mutating any input. The speedups above apply to the eligible distribution.
  An earlier random permutation of the values slowed down large lines.
  Carrying the original bits through swaps removed that extra random access.

## Parity and integration checks

The [probe](../../benchmark/nditer/probes/partition_probe.cs) and
[NumPy reference](../../benchmark/nditer/probes/partition_matrix.py) are in
`bfa3fbb8`. Every timed case checked the result dtype, shape, ownership,
writeability, the intact source, the full index permutation and the bytes of
each gathered value. The two value APIs agreed, as did the two index APIs.
The SHA-256 digests of complete NumSharp value and index outputs agreed
before and after, on each host and in both process orders.

* **One position.** Verify the selected value against an independent NumPy
  sort and compare every element on each side to it. NumPy leaves those sides
  unordered. Its single-position implementation depends on the dtype and
  CPU. All 672 comparable full arrangements in this sample differed from
  NumPy. The CSV records this in `numpy_order_matches`. The existing NumSharp
  order, including indices for ties, was preserved.
* **Several positions.** NumPy and NumSharp use the same introselect
  ordering. All 168 comparable full outputs matched NumPy byte for byte.
  Char uses uint16 as its reference. For Decimal the generator supplies signed
  int32 coefficients and the probe converts them to exact thousandths.
  It checks the complete NumPy index permutation for several positions and
  the original Decimal bytes gathered through it. Decimal has no NumPy byte
  representation, so the CSV omits the raw-order comparison for that dtype.
* **Independent fixtures.** [PartitionOracleTests](../../test/NumSharp.Tests.Oracle/Fuzz/PartitionOracleTests.cs)
  pins full NumPy permutations on two columns with duplicate and negative
  positions, full-width integers, repeated values, signed zeros, infinities
  and complex NaNs. NumPy 2.4.2 and 2.5.4 produced identical reference
  hashes. [PartitionBlockTests](../../test/NumSharp.Tests/Sorting/np.partition.Blocks.Test.cs)
  covers the exact buffer end, reversed steps, lanes around block boundaries,
  NaN payloads, signed Decimal zeros and a late Decimal fallback.
* **Additional differential run.** Under guard pages, 8,775 generated cases
  per runtime compared all four outputs and the full backing storage against
  `5cef0356`. There were no differences. The sweep covered 39 lengths from
  1 to 4,097, five input and layout combinations, three position lists and
  all 15 dtypes. It included noncanonical Boolean bytes and arrays of rank
  one through three. Worker2 also passed 180 comparison cases with hardware
  intrinsics disabled.
* **Release gates on both runtimes.** All 269 `FuzzMatrix` tests passed,
  including a 10-seed random soak of 24,250 cases. The other 185 Oracle
  tests outside `OpenBugs` and `HighMemory` passed with a fresh 7,767-case
  string soak. Neither run skipped a test. CI-filtered unit tests passed
  24,547 on .NET 8 and 24,553 on .NET 10, with nine skips each.
  The focused set passed 286 tests with guard pages and again with edge
  selection disabled. With AVX2 disabled and with hardware intrinsics
  disabled, 285 passed and one SIMD-only test skipped in each run.
* **Test maintenance.** The existing edge-path test expected a particular
  index order even when that path was explicitly disabled. The baseline
  reproduced the failure on both runtimes. The test now asserts which path
  ran and still verifies the full partition contract in either configuration.
  A separate architecture check found four C# cast files already beyond the
  recorded counts at `5cef0356`. Commit `81d061dd` records their exact counts
  and reasons under the [C# conversion rule](np-layer-dtype-logic.md). No
  casting code, NumPy expectations, divergence entries or tolerances changed.

## Reproduction

Build `src/NumSharp.Core` in Release in two detached worktrees at `5cef0356`
and `6ea1d9de`. Set `$before` and `$after` to the absolute paths of the
corresponding NumSharp.dll files for the target framework. Use the probe
from `bfa3fbb8` or later, Python with NumPy 2.5.4 and about 1 GB of scratch
space. Run from the repository root.

```powershell
$env:NS_PROBE_AFFINITY = '0x14'
$env:NUMSHARP_BENCHMARK_AFFINITY = '0x14'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:DOTNET_TC_CallCountingDelayMs = '0'
$p = 'benchmark/nditer/probes'
$d = Join-Path $env:TEMP 'partition'
python -B "$p/partition_matrix.py" $d
python -B "$p/partition_matrix.py" "$d-multi" --multi
foreach ($dir in $d, "$d-multi") {
    dotnet run -c Release --no-cache "$p/partition_probe.cs" -- $dir $before $after
    dotnet run -c Release "$p/partition_probe.cs" -- $dir $before $after --reverse
}
```

For .NET 8, compile the same source without its four file directives in a
net8.0 console project under the repository root. Use implicit usings,
unsafe blocks, the assembly name `NumSharp.DotNetRunScript`, the repository
signing settings and a reference to the baseline DLL. The same project
targeting net10.0 was used for timings. To verify without timing, add
`--check` to the probe. The generator's separate `--smoke` mode makes
untimed 1K and 100K inputs.

The generator uses RandomState seed 42. Integer values cover 100 consecutive
values, Boolean uses both truth values and real and imaginary components are
uniform on [−50, 50). Both builds run in separate assembly load contexts in
the same process and dispose each result inside the timing loop. After
verification and warm-up, the probe alternates old and new calls for eight
rounds, or three for calls over 30 ms. A second process reverses the load,
case and API order. Gains use each side's independent best time across the
two processes. Forward and reverse gains are also reported individually.

Windows used an i9-13900K, CPUs 2 and 4, .NET 8.0.34 and 10.0.1 and
above-normal timing priority. The reported Windows pairs were rerun after
the test suites finished. The two `concurrent_*` columns retain an earlier
pair run alongside the tests. That pair improved all 600 Windows cases by
best time but gave three inconsistent individual results on 64-bit integer
arrays. Worker2 used Linux x64 on a Xeon Platinum 8269CY, CPUs 2 and 4,
.NET 10 with tiered compilation and ReadyToRun disabled. NumPy used the
same two CPUs on each host. Worker2 passed its quiet check. The managed
run recorded 265 monitor samples, three swapped pages and no throttling
or memory pressure stalls. No published benchmark snapshots changed.
