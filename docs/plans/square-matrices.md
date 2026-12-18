# Faster square tri and float32 eye

**Integrated on `journey5` from `perf/tri-square`.** The default engine
already had [direct Fortran layout and earlier prefix allocation](eye-tri.md).
On worker2 the new square constructor improved all 60 combinations of
15 numeric dtypes and four sizes. At 3162 × 3162, float32 `eye` took about
0.73 ms in either memory order, down from 4.0 ms. The gains depend on reuse.
A first `eye` call with an empty pool and a float32 `tri` followed by a
sum were slower on that host.

## What changed

- [Square triangles](../../src/NumSharp.Core/Backends/NDArray.SquareMatrices.cs)
  now convert the integer one once with the output descriptor and write each
  row directly. The ordinary `np.tri(n)` case no longer rents and copies a row
  of ones. The [kernel](../../src/NumSharp.Core/Backends/Kernels/SquareMatrixFill.cs)
  writes the prefix and zero suffix of a dirty buffer. A verified zeroed
  allocation needs only the prefix. Element widths of 1, 2, 4, 8 and 16 bytes
  cover all 15 numeric dtypes. Unaligned elements and machines without
  accelerated 256-bit vectors use spans.
- Cached stores handle small and medium arrays. At 32 MiB on Windows with AVX
  the kernel switches to streaming stores for complete 64-byte cache lines,
  with cached edges and a single fence. A [threshold comparison](square-boundaries.csv)
  on prototype `677dcbd9` favored the existing 32 MiB setting over 16 MiB
  for 1024² Decimal and 3162² Char on both Windows runtimes.
  Linux defaults to cached writes. `NUMSHARP_STREAMING_FILL_MB=0` disables
  streaming.
- Square float32 `eye` with `k=0` and side 32 through 4095 can reuse storage
  up to the configured cap. The physical diagonal step is `n+1` in both C and
  F order. On Linux the vector path checks every bit of each 256-byte block
  before skipping a zero block. Dirty blocks and any tail are cleared.
  Negative zero and NaN payloads from the previous owner therefore disappear.
- The [pool](../../src/NumSharp.Core/Backends/Unmanaged/Pooling/SizeBucketedBufferPool.cs)
  shares one exact-size slot between scalar fills, square `tri` from 64 MiB
  and eligible float32 `eye` from 128 KiB. Smaller outputs use ordinary
  buckets. The shared slot retains at most the smaller of 256 MiB and 1/16 of
  available process memory. `NUMSHARP_FILL_CACHE_MB` can lower the limit to
  zero. The first return records the size. A second matching return can
  retain one block under low memory pressure. Only the final owner returns it.
  Another eligible size evicts it. A declined return is freed directly.
  Changing shapes or interleaving scalar fills can therefore lose the speedup.
- Rectangles, shifted diagonals, constant triangles and oversize arrays keep
  the earlier paths. Guard pages bypass the shared slot. Text triangles cast
  the Boolean mask as NumPy does. No API or result layout changed.

## Results against journey5

The [228 measurements after integration with the new pool](square-merged.csv)
compare `2454a8ea` with `41439801` in a separate worktree. Speedup is
previous NumSharp time divided by new NumSharp time. NPY/NS is NumPy time
divided by new NumSharp time. Higher is better for both. The CSV includes
the best and mean times, pass ranges, call counts, pool hits and collections.

### Ordinary tri

Each cell gives the median speedup across 15 dtypes and the count above
one. The 3162 side gives 9,998,244 elements. These are warmed constructors
including disposal.

| Host | 32 × 32 | 316 × 316 | 1024 × 1024 | 3162 × 3162 |
|---|---:|---:|---:|---:|
| worker2 .NET 10 | 2.14× (15) | 1.74× (15) | 1.17× (15) | 1.32× (15) |
| Windows .NET 10 | 2.01× (15) | 1.17× (15) | 1.07× (15) | 1.88× (15) |
| Windows .NET 8 | 4.86× (15) | 5.45× (15) | 1.25× (15) | 1.97× (15) |

At 3162 × 3162 all 15 types on worker2 improved in **each of three passes**
and by mean time. Float64 fell from 24.13 to 8.20 ms and complex128
from 45.77 to 17.25 ms. NumPy took 15.71 and 34.05 ms respectively.
All 14 types with a NumPy timing beat it on this workload. Char uses
uint16 as its reference. Decimal has no NumPy timing.

| Dtype at 3162 × 3162 | worker2 .NET 10 | Windows .NET 10 | Windows .NET 8 | worker2 NPY/NS |
|---|---:|---:|---:|---:|
| Boolean | 1.19× | 1.09× | 1.59× | 2.00× |
| SByte | 1.19× | 1.10× | 1.55× | 3.91× |
| Byte | 1.19× | 1.08× | 1.53× | 3.92× |
| Int16 | 1.16× | 1.04× | 1.22× | 2.50× |
| UInt16 | 1.15× | 1.08× | 1.17× | 2.49× |
| Char | 1.14× | 1.06× | 1.22× | 2.48× |
| Half | 1.14× | 1.07× | 1.22× | 45.98× |
| Int32 | 1.33× | 1.88× | 2.48× | 2.68× |
| UInt32 | 1.32× | 2.40× | 1.97× | 2.64× |
| Single | 1.34× | 2.17× | 2.44× | 2.71× |
| Int64 | 2.91× | 8.89× | 9.00× | 1.89× |
| UInt64 | 2.95× | 9.46× | 8.99× | 1.91× |
| Double | 2.94× | 8.70× | 9.07× | 1.92× |
| Decimal | 2.66× | 9.16× | 8.50× | — |
| Complex | 2.65× | 9.32× | 9.09× | 1.97× |

The [earlier Windows comparison](eye-tri-windows.csv) had dropped to
0.81× for complex128 on .NET 10. The new code improved each of the
earlier Windows regressions, including int64, uint64, Decimal, Byte,
Boolean and UInt16. On the new baseline, all 180 combinations of size,
dtype and runtime improved by best times. At 3162, twelve types improved
in all six Windows .NET 10 passes and fourteen in all six .NET 8 passes.
Mean times improved for fourteen and fifteen types respectively.

### Float32 eye at 3162 × 3162

| Host | Order | Before → after | Speedup |
|---|---|---:|---:|
| worker2 .NET 10 | C | 4.013 → 0.725 ms | 5.53× |
| worker2 .NET 10 | F | 4.003 → 0.730 ms | 5.49× |
| Windows .NET 10 | C | 2.558 → 0.750 ms | 3.41× |
| Windows .NET 10 | F | 2.561 → 0.762 ms | 3.36× |
| Windows .NET 8 | C | 2.614 → 0.788 ms | 3.32× |
| Windows .NET 8 | F | 2.596 → 0.765 ms | 3.39× |

Worker2's NPY/NS rose to 3.69× in C order and 3.72× in F order.
Including a full sum, the operation fell from 11.02 to 2.76 ms in C order
and from 10.91 to 2.71 ms in F order, gains of 3.99× and 4.02×.
At 1024 the worker2 constructor was essentially flat.

### Limits and first reads

- With the pool cleared **before every call**, worker2's float32 C-order
  `eye` took 4.010 ms after versus 3.560 ms before. F order took 4.014 ms
  versus 3.564 ms. Both measured 0.89×. Disposal is timed. Clearing the
  pool is outside the timer. The new slot frees the first return immediately.
- Empty-pool `tri` improved across all 15 dtypes on worker2, median 1.17×.
  NumPy has no equivalent pool reset in this probe.
- On worker2, `np.sum(np.tri(3162, dtype=np.float32))` took 7.061 ms
  versus 6.074 ms before (0.86×), even though construction alone improved
  from 3.510 to 2.618 ms. This repeated in all three passes. The combined
  call still beat NumPy at 1.39× NPY/NS. Byte, Int16, Double and Complex
  with a sum measured 1.03×, 1.00×, 2.17× and 2.17×. Construction time
  alone does not predict the cost of a subsequent reduction.

### Cross-checks

The [initial 276 measurements](square-matrices.csv) compared `da82be99`
with `ed3da299` before the concurrent pool changes landed. The worker2
median for 3162² `tri` was 1.31×. Float32 `eye` measured 5.33–5.36×,
0.88× with an empty pool and 4.04–4.17× with a sum. Float32 `tri` with
a sum measured 0.85×. The initial Windows 3162² `tri` medians were
2.37× on .NET 10 and 2.04× on .NET 8. On Windows the float32 `tri`
plus sum gained 1.33× and 1.45× respectively, and Int16 with a sum on
.NET 10 measured 0.97×. The initial Windows float32 `eye` gains with a
sum ranged from 4.07× to 4.49×. Empty-pool `eye` ranged from 0.89× to
1.00×. The Windows retest against the new baseline covered constructors.

The Windows host had competing work. The initial .NET 8 UInt16 result at
3162 was 0.92× despite winning two of three passes. It reached 1.17× in
the six-pass retest. At 1024 the initial slowdowns for UInt64 on both
runtimes and Int64 on .NET 10 also cleared.

A [longer warm-up check](square-steady.csv) covered all 32² cases and all
two-byte triangles at 1024² and 3162² on both Windows runtimes. It added
4,096 untimed calls at side 32 and 64 at larger sides, paused 100 ms,
warmed again and measured 48 batches per process. The .NET 10 Int16 case
at 3162 was initially 0.997× over the three forward runs, then 1.04×
over all six, and 1.07× with the longer warm-up. All six of the latter
passes improved.

Tiny cases were sensitive to run order. At 32² the .NET 10 Boolean
triangle measured 0.76–0.79× when first and 1.85–1.87× when last with
the longer warm-up. The .NET 8 Boolean case improved in all six of those
runs. The .NET 8 float32 identity took 0.295–0.297 µs versus 0.292 µs
before, or 0.98–0.99×. Treat those small sizes as variable.

## Verification

The final tree at `b940e41d` also includes the concurrent real comparison
changes from `f9949b2f`. These left the matrix and pool code unchanged.
The CI-filtered Release suites passed 24,465 tests on .NET 8 and 24,471
on .NET 10 with nine standard skips each. **All 265 FuzzMatrix tests
passed on each runtime, with no skips.** The Windows byte and differential
checks below also passed again on both final binaries.

- The [unit tests](../../test/NumSharp.Tests/Creation/SquareMatrixTests.cs)
  cover each run length through side 69, deliberately misaligned wide values,
  guard-page ends, streaming boundaries, dirty data, eviction, live views
  and reuse between Decimal fills and complex128 triangles.
- The [oracle tests](../../test/NumSharp.Tests.Oracle/Fuzz/SquareMatrixOracleTests.cs)
  check NumPy-derived SHA-256 digests, C/F strides, flags, text truncation
  and swapped inputs. An early prototype packed the requested byte order
  into native storage. The corrected code uses the output descriptor.
  NumSharp continues to normalize non-native numeric requests to native
  storage. The byte comparison for those requests uses NumPy's result
  converted to native order.
- Both Windows runtimes matched NumPy 2.4.2 and 2.5.4 in 9,828 cases each
  (21 dtype choices, 12 shapes, 13 offsets, `tri` and both `eye` orders).
  Checks included bytes or text, shape, stride, ownership, writeability,
  element width and errors. Inputs included both extremes of 32-bit `k`,
  unsized and fixed text, and both StringDType coercion settings.
- Independently, SHA-256 over the entire physical output at 3162² matched
  for each of 15 triangles and two float32 identities on Windows and worker2.
  Each case ran four times and overwrote the entire buffer with a nonzero
  pattern before disposal. The Decimal reference places the NumPy 0/1 mask
  in the third of four little-endian 32-bit words per element.
- With the new pool at `41439801`, .NET 8 passed 24,455 unit tests and
  .NET 10 passed 24,461 with the CI filter. Each had nine standard skips.
  Both passed all 265 FuzzMatrix tests. The full oracle included a fresh
  ten-seed random soak of 24,253 cases. The 132 focused unit tests and
  nine focused oracle tests passed normally, with hardware intrinsics off,
  with the fill slot disabled and with a 1 MiB streaming threshold. Guard
  pages with forced streaming passed 130 unit and nine oracle tests per
  runtime, with two expected alignment skips.

## Reproduction

Build Release DLLs in separate checkouts. The [C# probe](../../benchmark/nditer/probes/empty_allocation_probe.cs)
loads both in separate assembly load contexts, verifies the result before
each timing row and alternates measurement order each round. It times
construction through disposal. For `sum` cases, the reduction and result
check are included. Both sides use 512, 32, 4 and 4 calls per batch by
increasing side, reduced to one for 3162² elements of width 8 or 16,
reductions and empty-pool calls. The [NumPy twin](../../benchmark/nditer/probes/empty_allocation.py)
uses adaptive batches. The times in each CSV are microseconds. Per-pass speedup
ranges compare each pass's two fastest batches. The main speedup compares
the best times across all passes.

Both languages used logical CPUs 2 and 4 with one BLAS thread, without
changing clock settings. Windows ran on an i9-13900K. On Linux, worker2's
Xeon Platinum 8269CY ran with tiered compilation and ReadyToRun off.
A 60-second quiet check preceded the worker2 run. The first 100 samples
recorded no memory stalls, swap traffic, throttling or service events.
The 97 samples after the merge recorded two page-ins and three watchdog
starts and stops with no memory stalls or throttling.
Benchmarks used NumPy 2.5.4.

The initial comparison and the worker2 retest used three processes with
12 rounds each. The middle process reversed case and DLL order.
The Windows retest filtered to `tri`, `eyeC` and `eyeF` in the C# probe
and used 24 rounds per process. The first three processes ran forward.
Inspection of the DLL logs showed the intended reverse argument had not
taken effect in this retest. Three additional processes ran in reverse and
all six are included. The separate longer warm-up check used the same
three forward and three reversed orders.

Set `$before` and `$after` to the two Release DLL paths. On Windows run
the following three times, adding `--reverse` to both commands on the
second pass. For .NET 8 compile the C# source without its two file-based
directives in a net8.0 console project referencing NumSharp.dll, with
nullable annotations and implicit usings enabled.

```powershell
$env:NS_PROBE_AFFINITY = '0x14'
$env:DOTNET_TC_CallCountingDelayMs = '0'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$p = 'benchmark/nditer/probes'
python "$p/empty_allocation.py" --squares --rounds=12
dotnet run -c Release --no-cache "$p/empty_allocation_probe.cs" -- $before $after --squares --rounds=12
```
