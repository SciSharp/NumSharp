# Direct Fortran eye and the allocation order in tri

**Integrated on `journey5`.** Work started at `17a1247b` in `perf/eye-tri`.

| Step | Status |
|---|---|
| Compare NumPy and NumSharp across shapes, offsets, dtypes and errors | 9,828 matching cases per runtime against NumPy 2.4.2 and 2.5.4 |
| Allocate `eye` in its final layout | Implemented |
| Size the shared `tri` prefix and allocate it first | Implemented |
| Measure Release builds against the baseline and NumPy | Complete on Windows .NET 8 and 10 and worker2 .NET 10 |
| Verify guard pages and CI | Passed on both runtimes |
| Full NumPy oracle | 259 passed on each runtime, zero skips |

## Changes

[NDArray.eye](../../src/NumSharp.Core/Backends/NDArray.TwoDimBase.cs) now
allocates zeros once in the requested order. It advances by the sum of the
two element strides along the diagonal. For a rectangle this is the number
of **rows** plus one in Fortran order and the number of **columns** plus one
in C order. The first element is computed from the offset using 64-bit
arithmetic. Negating `int.MinValue` in 32 bits could previously overflow.
Fixed-size dtypes store one converted scalar and repeat its bytes.
StringDType stores each reference through its dtype. NumPy returns immediately
when `k >= M`, but an empty diagonal below the matrix still attempts the
scalar conversion, which can fail for strict StringDType.

[NDArray.tri](../../src/NumSharp.Core/Backends/NDArray.TwoDimBase.cs)
validates the full byte count before creating a row. A row can only need
as many ones as the final row. The longest prefix is allocated before the
output so a low pool bucket for that row cannot trigger collection on
behalf of a large, live matrix. Empty and constant triangles need no
temporary. The general numeric path keeps the existing 64 MiB policy.
Small recycled outputs get explicit zero suffixes. Large zero-initialized
outputs only need the prefixes written.

NumPy forms a Boolean comparison mask and casts to the requested dtype.
Numeric dtypes can write the equivalent zero and one values directly.
For text, `tri` now uses the Boolean mask and cast, so the elements read
`True` and `False` with the requested width and truncation. The previous
storage-code dispatch discarded the descriptor. Text `eye` uses an empty
string and `1`, as NumPy's integer assignment requires.

## Warmed performance

The [552 paired cases](eye-tri.csv) compare the managed default engine at
`17a1247b` and `b299d99d`. Speedup divides baseline time by candidate
time. NPY/NS divides NumPy time by candidate time, so a value above one
favors NumSharp.

The table shows medians for 3162 × 3162 (9,998,244 elements) across all
15 numeric dtypes. The wide triangle uses 16 × 624,890. The two constant
triangles set `k` to the number of columns minus one and to the negative of
the row count. F eye + sum includes a read of every output element for
int32, int64, float32 and float64. All other timings end at disposal.
In particular, zero-filled pages may be committed on a later read or write.

| Host | F eye | C eye | F eye + sum | tri | wide tri | all ones | all zeros |
|---|---:|---:|---:|---:|---:|---:|---:|
| worker2 .NET 10 | 37.56× | 1.00× | 6.34× | 1.03× | 1.61× | 1.68× | 48.69× |
| Windows .NET 10 | 15.57× | 1.01× | 3.61× | 0.97× | 1.34× | 1.47× | 30.32× |
| Windows .NET 8 | 18.33× | 1.00× | 3.35× | 1.04× | 1.25× | 1.48× | 46.48× |

### Worker2 by dtype at 3162 × 3162

| Dtype | F eye speedup | F eye NPY/NS | tri speedup | tri NPY/NS | tri collections before | After |
|---|---:|---:|---:|---:|---:|---:|
| Boolean | 88.54× | 1.21× | 1.00× | 1.68× | 0 | 0 |
| Byte | 89.93× | 1.23× | 1.01× | 3.34× | 0 | 0 |
| SByte | 89.28× | 1.23× | 1.00× | 3.33× | 0 | 0 |
| Int16 | 57.30× | 1.03× | 1.70× | 2.17× | 54 | 0 |
| UInt16 | 57.69× | 1.04× | 1.67× | 2.15× | 54 | 0 |
| Char | 57.44× | 1.04× | 1.74× | 2.17× | 54 | 0 |
| Half | 57.42× | 1.03× | 1.63× | 39.69× | 54 | 0 |
| Int32 | 13.43× | 0.64× | 1.12× | 1.97× | 27 | 0 |
| UInt32 | 13.37× | 0.63× | 1.10× | 1.81× | 27 | 0 |
| Single | 13.05× | 0.62× | 1.30× | 2.03× | 27 | 0 |
| Int64 | 24.50× | 2.11× | 1.03× | 0.68× | 27 | 0 |
| UInt64 | 24.37× | 2.10× | 1.03× | 0.68× | 27 | 0 |
| Double | 24.52× | 2.11× | 1.02× | 0.68× | 27 | 0 |
| Decimal | 37.50× | — | 1.02× | — | 27 | 0 |
| Complex | 37.56× | 4.91× | 1.02× | 0.76× | 27 | 0 |

- All 15 F-order cases improved in each of three passes. The median speedups
  on the smaller 32 × 32 and 316 × 316 cases were 3.60× and 6.50×.
  The float64 F-order call fell from 109.86 ms to 4.48 ms. Including a
  subsequent sum, the same case fell from 116.33 ms to 18.15 ms. NumPy
  remained faster on that read-inclusive call (NPY/NS 0.81).
- Ordinary `tri` benefits most on the 2-byte dtypes. At 10M elements,
  the one-byte cases already fit below the 16 MiB pacing window.
  For larger dtypes, writing the output accounts for most of the time.
  Float64 took 24.56 ms before and 24.01 ms after. NumPy remained faster
  on 8-byte elements and complex128. At 32 × 32 and 316 × 316 the `tri`
  medians were 1.00× and 0.99×.
- The counts are pool-initiated collections. The runtime can also collect
  independently. Worker2 recorded 432 such collections in 981 timed
  ordinary triangle calls before, and none in 1,116 calls after.
  Windows .NET 8 went from 198 in 414 calls to none in 432. Windows
  .NET 10 went from 225 in 621 calls to none in 612. Batch sizes adapt
  to a time budget, so the call counts differ.

### Rechecking ordinary tri on Windows

The initial Windows results were mixed. A [separate repeat](eye-tri-windows.csv)
ran only the ordinary 3162 × 3162 triangle across all 15 numeric types.
Three alternating-order process pairs used 12 adaptive batches each. For
float64, each pass timed 12 calls on each side and recorded **12 pool
collections before and zero after** on both .NET versions. Median speedups
were 1.04× on .NET 8 and 1.03× on .NET 10. Char on .NET 10 measured 0.68×
with different-sized timing batches.

Three more process pairs used 24 equal-sized batches per implementation.
Each batch used four calls for the 1-, 2- and 4-byte types and one for
the larger types. Both runtimes measured 1.02× at the median. Char on
.NET 10 measured 1.02×. Individual measurements still varied. For instance,
complex128 on .NET 10 measured 1.22×, 1.00× and 0.77× in those three
passes, or 0.81× comparing each implementation's fastest batch. The
collection reduction was consistent. The cost of writing the returned
matrix still dominates most large square cases.

## Verification

- The NumPy reference was run under 2.5.4 (the `journey5` pin) and 2.4.2.
  Each .NET runtime matched both on 9,828 cases covering 21 dtype choices,
  12 shapes, 13 offsets and three operations (C and F eye, tri).
  Each case checked the logical bytes or text values, shape, element width,
  strides, contiguity, writeability, ownership or the error type and text.
  Offsets included both 32-bit extremes. The cases include the 15 numeric
  types, fixed and unsized bytes and Unicode, and both StringDType coercion
  settings. Char uses uint16 as its reference. Decimal uses the NumPy mask
  with CLR Decimal storage and has no NumPy timing.
- [FuzzMatrix tests](../../test/NumSharp.Tests.Oracle/Fuzz/EyeTriOracleTests.cs)
  pin rectangular, singleton and empty layouts, diagonal offsets, constant
  triangles, exact element bytes and text conversions. [Unit tests](../../test/NumSharp.Tests/Creation/EyeTriAllocationTests.cs)
  check the number of allocations, a last-element diagonal in each direction,
  size validation before renting a row, C-type descriptors and twelve
  consecutive triangle allocations at the pacing threshold.
- The 121 focused unit tests and four focused oracle tests passed on both
  runtimes normally and under guard pages. A new assertion originally
  counted the guard allocator's own zeroed-buffer miss as an extra allocation.
  It now checks that counter according to the allocator in use. All five
  new unit tests also passed with 1 MiB and 8 MiB pacing windows and with
  pacing disabled.
- The Release suites with the CI filter passed 24,443 unit tests on .NET 8
  and 24,449 on .NET 10 with nine standard skips each. Both frameworks
  passed all 259 FuzzMatrix tests, including the lifetime checks and a
  ten-seed soak of 24,252 generated cases.

## Method and reproduction

[The C# probe](../../benchmark/nditer/probes/empty_allocation_probe.cs)
and [NumPy twin](../../benchmark/nditer/probes/empty_allocation.py)
use `--matrices`. Each row checks sample values and layout before timing.
The C# process loads the two Release DLLs in separate assembly load contexts
and alternates timing order each round. Results include disposal. Each
side uses its best warmed batch of nine rounds. The CSV includes per-pass
speedup ranges and call-weighted mean times as well. Both languages used
CPUs 2 and 4 with one BLAS thread.

Worker2 ran three process pairs on Linux with .NET 10.0.15 and NumPy
2.5.4 on a Xeon Platinum 8269CY, reversing the load and case order in
the middle pass. Tiering and ReadyToRun were off. The host was busy
at first. The run started after a 60-second quiet check passed. The
260 one-second samples recorded no memory stalls, swap traffic,
throttling or service events. Windows ran one full comparison on
.NET 8.0.34 in reverse order and one on .NET 10.0.1 in forward order
on an i9-13900K. Clocks were left unchanged on both systems.
These are focused measurements outside the dashboard.

Build `src/NumSharp.Core` in Release in separate checkouts of the
two commits. Set `$before` and `$after` to the absolute paths of the
corresponding `bin/Release/net10.0/NumSharp.dll` files. Run the following
from the checkout containing the updated probes.

```powershell
$env:NS_PROBE_AFFINITY = '0x14'
$env:DOTNET_TC_CallCountingDelayMs = '0'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$p = 'benchmark/nditer/probes'
python "$p/empty_allocation.py" --matrices --rounds=9 > numpy.csv
dotnet run -c Release --no-cache "$p/empty_allocation_probe.cs" -- $before $after --matrices --rounds=9
```

Use `--reverse` to invert case order. For .NET 8, compile the same
C# source without its two file-based directives in a `net8.0` console
project with implicit usings, nullable annotations and a reference
to NumSharp.dll. Supply the two .NET 8 DLL paths.
