# Allocation costs of empty and empty_like

**Integrated on `journey5`.** The December 6 worker2 snapshot `b0352f7a` put these
two functions first and second in the dashboard's optimization priorities. The
[342 paired measurements](empty-allocation.csv) compare `journey5` at `a40dd109`
with the allocator change in `d487957f`. The December 6 snapshot motivated the
investigation. All before/after ratios below use fresh measurements of both builds.

## What changed

[The pool](../../src/NumSharp.Core/Backends/Unmanaged/Pooling/SizeBucketedBufferPool.cs)
had counted every buffer handed out, even if the caller immediately returned it. A miss
or low bucket could force a blocking generation-zero collection for the **current**
request before the new owner's wrapper existed. With a 16 MiB window, that happened
on every call for a 40 MB result. Disabling pool pacing in a diagnostic run removed
those pauses but also removed the prompt to collect dropped owners.

The pool now checks earlier unreturned growth on a miss or low-water hit, charges the
incoming buffer after allocation succeeds and subtracts returns using compare-and-swap.
A late return can exhaust the current window but cannot give credit against future
allocations. The collector rechecks the window under its gate. Native string storage
and virtual allocations still enter the same accounting. Foreign leases retain their
separate growth window. The coarse `GC.AddMemoryPressure` accounting, the bucket caps,
the 64 MiB pooling cutoff, zeroing rules, disposal and view ownership are unchanged.

Neither [empty](../../src/NumSharp.Core/Creation/np.empty.cs) nor
[empty_like](../../src/NumSharp.Core/Backends/NDArray.Numeric.cs) needed a public API
or layout change. No numerical or fixed-width string bytes need to be initialized by
`empty`. Variable-length strings still start as valid empty strings.

## Worker2 results at 10 million elements

Each call allocates the result and disposes it immediately. Times are microseconds.
Speedup is previous NumSharp time divided by new NumSharp time. NPY/NS is NumPy time
divided by new NumSharp time, so a value above one favors NumSharp.

| Input | Empty before | After | Speedup | NPY/NS | Empty_like before | After | Speedup | NPY/NS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| bool | 208.39 | 0.928 | 224.61× | 0.80 | 210.71 | 0.959 | 219.69× | 0.85 |
| uint8 | 211.07 | 0.925 | 228.16× | 0.85 | 202.44 | 0.978 | 207.00× | 0.84 |
| int8 | 209.71 | 0.935 | 224.26× | 0.84 | 206.96 | 0.974 | 212.50× | 0.84 |
| int16 | 421.00 | 0.923 | 455.98× | 0.85 | 411.73 | 0.973 | 423.04× | 0.84 |
| uint16 | 415.65 | 0.941 | 441.71× | 0.85 | 408.05 | 0.977 | 417.73× | 0.85 |
| Char | 422.91 | 0.934 | 452.96× | 0.84 | 411.17 | 0.968 | 424.97× | 0.85 |
| float16 | 432.65 | 0.933 | 463.95× | 0.84 | 429.00 | 0.944 | 454.29× | 0.88 |
| int32 | 445.03 | 0.904 | 492.14× | 11.54 | 435.09 | 0.973 | 447.33× | 9.71 |
| uint32 | 442.50 | 0.898 | 492.97× | 9.55 | 444.39 | 0.968 | 458.96× | 9.55 |
| float32 | 437.06 | 0.921 | 474.70× | 9.56 | 430.35 | 0.948 | 453.88× | 9.65 |
| int64 | 422.07 | 7.626 | 55.34× | 1.18 | 432.92 | 8.546 | 50.66× | 1.10 |
| uint64 | 438.70 | 7.646 | 57.37× | 1.19 | 446.37 | 8.636 | 51.69× | 1.12 |
| float64 | 441.80 | 7.538 | 58.61× | 1.19 | 434.48 | 8.677 | 50.07× | 1.08 |
| Decimal | 456.09 | 8.134 | 56.07× | — | 451.39 | 8.724 | 51.74× | — |
| complex128 | 413.73 | 8.002 | 51.70× | 1.25 | 407.22 | 8.620 | 47.24× | 1.08 |

All 30 large cases improved in each of three passes. Median gains across the 15 numeric
types were **228.16×** for `np.empty` and **219.69×** for `np.empty_like`. The old build
paced 14,339 collections in 17,295 timed calls. The new build paced none in 3,867,540
calls. The counts differ because each build sizes its batch to a time budget. These are
pool-initiated collections. The runtime can still collect independently.

- For float32 `empty_like`, NumPy took 9.153 µs and NumSharp went from 430.346 to
  0.948 µs. For float64 `empty`, NumPy took 8.974 µs and NumSharp went from 441.804
  to 7.538 µs. The NumPy allocator also varies across runs. In particular the original
  December 6 float32 `empty_like` cell was 1.070 µs in NumPy.
- NumPy was still faster for the 1- and 2-byte types at 10M (NPY/NS 0.80–0.88).
  Char uses uint16 as its NumPy reference. Decimal uses a 16-byte opaque dtype for
  layout checks only. The CSV leaves the Decimal NumPy timing blank.
- Immediately below the pool cutoff, a float32 `empty` took 0.882 µs and `empty_like`
  took 0.958 µs. At 64 MiB those calls went to the native allocator and measured 7.466
  and 8.484 µs respectively. Both still improved. The matrix covers one element
  below, at and above both 16 MiB and 64 MiB.
- At 100,000 elements, fixed byte strings (S3), Unicode (U3) and variable-length
  strings (T) gained 12.47×, 1.81× and 1.74× for `empty`, and 10.01×, 1.87× and
  1.79× for `empty_like`.

## Medians across 15 numeric types

| Platform | Operation | 1,000 | 100,000 | 10,000,000 |
|---|---|---:|---:|---:|
| worker2 Linux .NET 10 | empty | 1.36× | 12.87× | 228.16× |
| worker2 Linux .NET 10 | empty_like | 1.35× | 11.65× | 219.69× |
| Windows .NET 10 | empty | 1.06× | 2.36× | 47.89× |
| Windows .NET 10 | empty_like | 1.02× | 2.22× | 44.02× |
| Windows .NET 8 | empty | 0.98× | 2.10× | 33.84× |
| Windows .NET 8 | empty_like | 1.00× | 2.09× | 37.33× |

Every numeric type improved at 100K and 10M on all three platforms. Small allocations
were mixed. The 1K Windows cases ranged from 0.88× to 1.11×. A return now updates an
additional atomic balance. There is little collection cost to save at small sizes.
Allocation timings exclude first-touch and computation. A caller filling the entire
result still has to pay for those writes.

## Parity, lifetime and stability

- [NumPy oracle](../../test/NumSharp.Tests.Oracle/Fuzz/EmptyAllocationOracleTests.cs)
  checks all 15 numeric types, S3, U3 and T. It covers C/F/A/K layout decisions, a
  permutation, negative and stepped strides, broadcast inputs, rank changes, dtype
  overrides, scalars, zero axes, independence and writeability. The reference layouts
  were checked with NumPy 2.5.4 and 2.4.2. Numeric and fixed-text contents are
  unspecified until written. The string test also checks reference initialization.
- [Pool tests](../../test/NumSharp.Tests/Backends/Unmanaged/PoolPacingTests.cs) cover
  prompt disposal above and below the pool limit, dirty and zeroed allocations,
  retained views, late returns, independent foreign bookings and concurrent returns.
  All five passed with 1 MiB and 8 MiB windows and with pacing disabled on .NET 8 and
  .NET 10. The full concurrency setting passed eight tests per runtime.
- A separate Windows run wrote both ends of every 10M numeric allocation and kept a
  last-element view alive after disposing its owner. The changes preserved the writes
  and independent storage on both runtimes, with and without guard pages.
- In a separate stress probe, 2,048 cross-thread view lifetimes balanced. Alternating
  undisposed `empty` and `empty_like` results triggered paced collections for 12,288
  allocations of 256 KiB and 128 of 16 MiB per runtime. The 80 MB burst hit the
  probe's stop at 1.28 GB outstanding on both builds before reaching 64 calls. A
  gen-0 collection cannot guarantee reclamation of promoted owners. The full GC
  and finalizer drain returned outstanding bytes to the starting value in every
  case. Callers relying on finalization can still see high peak native memory.
- On `0263ef50`, including the intervening changes on `journey5`, the CI-filtered Release
  suites passed 24,427 tests on .NET 8 and 24,433 on .NET 10 with nine skips each.
  The two frameworks ran separately for these final counts. Both passed all 253
  `FuzzMatrix` tests including a new ten-seed random soak. Each also passed 46
  focused unit tests and four focused oracle tests. With Windows guard pages the same
  checks passed with two alignment tests skipped as expected for that allocator.
- The additional Debug suite on `bb06f289` had five functional failures per runtime.
  The same five occurred on the unmodified `35fd6a38` control. Four concern NaN order
  or payloads in trapezoid, sum/product, convolution and streaming sums. The other is
  an existing stride assertion for empty jagged arrays. The separate Boolean-mask
  wall-clock assertion failed once in Debug on .NET 8 and once in Release on .NET 10
  while other jobs ran. It passed 24/24 standalone runs across candidate and baseline, both
  frameworks and both configurations. The Debug control also failed a separate
  `nonzero` timing check on .NET 8. No test thresholds or exclusions changed.

## How the comparison was run

The [C# probe](../../benchmark/nditer/probes/empty_allocation_probe.cs) loads both
Release DLLs in independent assembly load contexts in the same process. It uses the
managed default engine, checks each allocation's descriptor, length, stride and flags
before timing, warms both paths and alternates their batch order. The
[NumPy twin](../../benchmark/nditer/probes/empty_allocation.py) checks the same
contract. Both sides use a preconstructed zero-filled prototype for `empty_like`.
The NumSharp call includes deterministic disposal and the NumPy call releases its
result on return. Timing excludes prototype construction.

Worker2 used the Linux benchmark container on the Xeon Platinum 8269CY, .NET 10.0.15
with tiering and ReadyToRun off, and NumPy 2.5.4. Each of three fresh process pairs
ran 15 measured batches per case. The middle pass reversed the case and assembly load
order. The CSV pools elapsed time divided by calls for each implementation. Windows
used an i9-13900K, two passes in opposite orders and ten batches per pass. Windows
ratios use each build's best warmed batch across both passes. Both systems pinned
the processes to CPUs 2 and 4 and ran NumPy with one BLAS thread.

This was a focused comparison on worker2 with its existing clock policy. It did
not replace the fixed-clock dashboard snapshot. The first three passes showed a
brief memory stall and four host page-ins. After a cooldown and another 60-second
quiet gate, all three passes ran again. The table uses this second set. The 1 Hz
monitor showed zero memory pressure stalls, zero swap traffic and no throttling
during that set. CPU scheduling pressure was present and clock rates varied.
The first set's 10M medians were 227.80× and 218.30×.

For a local reproduction, build `src/NumSharp.Core` in Release in separate checkouts of
`a40dd109` and `d487957f`. Set `$before` and `$after` to the corresponding absolute
`bin/Release/net10.0/NumSharp.dll` paths. Run from a checkout containing the probes.

```powershell
$env:NS_PROBE_AFFINITY = '0x14'
$env:DOTNET_TC_CallCountingDelayMs = '0'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$p = 'benchmark/nditer/probes'
python "$p/empty_allocation.py" --rounds=10 > numpy-forward.csv
python "$p/empty_allocation.py" --rounds=10 --reverse > numpy-reverse.csv
dotnet run -c Release --no-cache "$p/empty_allocation_probe.cs" -- $before $after --rounds=10
dotnet run -c Release "$p/empty_allocation_probe.cs" -- $before $after --rounds=10 --reverse
```

For .NET 8 compile the same probe without its two file-based directives in a
`net8.0` console project with implicit usings and a reference to NumSharp.dll.
Use both .NET 8 assembly paths. A quick survey is available with `--quick`.
