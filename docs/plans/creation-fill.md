# Scalar fills for ones, ones_like, full and full_like

**Integrated on `journey5` from `perf/creation-fill`.** The baseline is `journey5` at
`eaa29b7b`. The storage change is `577d361f` and the empty-layout correction is
`cb9e064a`.

## Implementation

NumPy's `numeric.py` creates an empty destination and calls `copyto`. Its scalar
assignment loop converts the scalar to the destination dtype and uses a zero
source stride. NumSharp already performed the conversion once. The remaining
cost was writing the result and faulting in new pages on every large call.

- [The typed allocator](../../src/NumSharp.Core/Backends/Unmanaged/UnmanagedMemoryBlock%601.cs)
  fills the whole physical buffer in storage order. It keeps the byte fill for
  Boolean, Byte and SByte. The other sizes use the runtime's `Span<T>.Fill` in
  chunks so the count can exceed `int.MaxValue`. This also covers odd-sized
  unmanaged structs.
- On Windows with AVX, aligned 2, 4, 8 and 16 byte elements use streaming stores
  from 32 MiB. One 32-byte pattern contains copies of the converted value. The
  loop writes full 64-byte lines, fences, then fills the remaining elements.
  Misaligned buffers and non-AVX CPUs take the span path. An 8 MiB fill followed
  by a read favored cached writes on Windows. The 40 MB case favored streaming.
  On the Linux Xeon cached writes won even at 160 MB. Other systems default to
  cached stores. `NUMSHARP_STREAMING_FILL_MB` sets the threshold in MiB. Zero
  disables streaming.
- At 64 MiB and above, an element with **every byte zero** takes the existing
  zeroed allocator. This is checked after conversion. Negative zero in either
  complex component, signed floating zero and Decimal's scale and sign survive.
  Smaller arrays reuse dirty pages and write the zero. On Windows, replacing a
  40 MB float32 fill with fresh zeroed pages made creation plus sum slower.
- [The pool](../../src/NumSharp.Core/Backends/Unmanaged/Pooling/SizeBucketedBufferPool.cs)
  keeps one extra block shared across numeric types for repeated nonzero fills.
  The first return records only the size. A second matching return can retain
  the block if the last GC memory sample is below the high-load threshold.
  Only the last owner returns it. A different eligible size evicts it on checkout.
  Pool hits, outstanding bytes, pacing and `Clear()` include this slot.
  Guard pages bypass it. The ordinary 64 MiB cutoff and allocation policy for
  `empty` and `zeros` are unchanged.
- This can retain up to the smaller of 256 MiB and 1/16 of the available
  process memory budget until reuse, eviction or pool clearing.
  `NUMSHARP_FILL_CACHE_MB` lowers the cap. Zero disables retention.
  The speedup from repeated allocation requires same-sized results to be
  released before the next call. The first allocation still touches new pages.
- Scalar [full_like](../../src/NumSharp.Core/Backends/NDArray.Numeric.cs)
  now delegates to the same storage constructor as `full`. This fixes an
  existing stride mismatch for empty results. A shape of `(0, 4)` had strides
  `(4, 1)` instead of NumPy's `(0, 0)`. Nonempty KEEPORDER permutations remain
  intact. Array-valued fills still broadcast through the existing copy code.
  Fixed-width bytes, Unicode and StringDType keep their text conversion and
  ownership rules. Text zero is the character `"0"`.

## Speedups across the 15 numeric dtypes

Each cell is the median of baseline time divided by candidate time. These are
warmed construction and disposal costs. A zero fill above the pooling limit
can defer page faults until a consumer accesses the result.

| Host | Elements | ones | ones_like | full(42) | full_like(42) | full(0) | full_like(0) |
|---|---:|---:|---:|---:|---:|---:|---:|
| worker2 .NET 10 | 1,000 | 1.32× | 1.30× | 1.27× | 1.24× | 1.29× | 1.22× |
| worker2 .NET 10 | 100,000 | 3.67× | 3.10× | 3.64× | 3.01× | 3.62× | 3.02× |
| worker2 .NET 10 | 10,000,000 | 4.19× | 4.20× | 4.21× | 4.25× | 4.40× | 4.39× |
| Windows .NET 10 | 1,000 | 1.31× | 1.18× | 1.19× | 1.19× | 1.24× | 1.25× |
| Windows .NET 10 | 100,000 | 1.58× | 1.53× | 2.16× | 1.76× | 1.38× | 1.96× |
| Windows .NET 10 | 10,000,000 | 2.86× | 3.03× | 3.24× | 3.09× | 3.04× | 3.44× |
| Windows .NET 8 | 1,000 | 1.30× | 1.21× | 1.19× | 1.17× | 1.22× | 1.19× |
| Windows .NET 8 | 100,000 | 2.06× | 2.15× | 2.19× | 2.22× | 1.67× | 2.11× |
| Windows .NET 8 | 10,000,000 | 2.76× | 3.39× | 3.42× | 3.48× | 3.20× | 3.24× |

### Worker2 at ten million float64 elements

The original 2.6× deficit came from first writes to large new allocations.
Each of the 27 timed nonzero calls per operation and type at 80 and 160 MB
reused a returned block. The last row includes a consumer reading the entire
result. This is the more useful zero-fill comparison for a caller that sums
the array.

| Call | Before (ms) | After (ms) | NumPy (ms) | NPY/NS before | NPY/NS after |
|---|---:|---:|---:|---:|---:|
| ones | 37.1231 | 8.3729 | 13.8607 | 0.37× | 1.66× |
| ones_like | 37.0152 | 8.4925 | 13.8916 | 0.38× | 1.64× |
| `full(42)` | 36.9970 | 8.4862 | 13.8271 | 0.37× | 1.63× |
| `full_like(42)` | 37.0335 | 8.4899 | 13.8849 | 0.37× | 1.64× |
| `full(0)` | 37.2155 | 0.0087 | 13.8279 | 0.37× | 1597.45× |
| `full_like(0)` | 37.3735 | 0.0097 | 13.9042 | 0.37× | 1434.20× |
| `sum(full(0))` | 43.9213 | 15.5174 | 18.8802 | 0.43× | 1.22× |

### Worker2 at ten million elements by type

| Type | ones | ones_like | full(42) | full_like(42) | full(0) | full_like(0) |
|---|---:|---:|---:|---:|---:|---:|
| Boolean | 1.00× | 1.00× | 1.00× | 1.00× | 1.00× | 1.00× |
| SByte | 1.00× | 1.00× | 1.00× | 1.00× | 1.00× | 1.00× |
| Byte | 1.00× | 0.99× | 1.00× | 1.00× | 1.00× | 1.00× |
| Int16 | 4.40× | 4.36× | 4.42× | 4.37× | 4.42× | 4.39× |
| UInt16 | 4.39× | 4.40× | 4.40× | 4.42× | 4.35× | 4.41× |
| Char | 4.41× | 4.39× | 4.39× | 4.39× | 4.40× | 4.38× |
| Half | 4.44× | 4.42× | 4.44× | 4.39× | 4.42× | 4.40× |
| Int32 | 1.44× | 1.49× | 1.43× | 1.41× | 1.27× | 1.32× |
| UInt32 | 1.45× | 1.40× | 1.34× | 1.38× | 1.43× | 1.33× |
| Single | 2.17× | 2.14× | 2.18× | 2.17× | 2.08× | 2.12× |
| Int64 | 4.17× | 4.20× | 4.17× | 4.18× | 4027.73× | 3743.63× |
| UInt64 | 4.19× | 4.17× | 4.21× | 4.25× | 3994.24× | 3599.25× |
| Double | 4.43× | 4.36× | 4.36× | 4.36× | 4299.26× | 3855.03× |
| Decimal | 4.36× | 4.35× | 4.39× | 4.36× | 7951.48× | 7401.67× |
| Complex | 4.62× | 4.61× | 4.59× | 4.60× | 8631.43× | 7881.51× |

For the 10M nonzero calls NumSharp still trailed NumPy on one- and two-byte
types, with NPY/NS of 0.93–0.97. The one-byte routine was already efficient.
Forcing streaming stores on worker2 had made the 10 MB byte fill about
three times slower, so that prototype was dropped. The two-byte types
gained over 4× against the old scalar loop. The 4-, 8- and 16-byte types
with a NumPy equivalent beat NumPy.

### Creation followed by a read

These ratios time `sum(full(n, 0, dtype))` at 10M. They include deterministic
disposal of both NumSharp arrays.

| Platform | int32 | float32 | int64 | float64 |
|---|---:|---:|---:|---:|
| worker2 .NET 10 | 1.06× | 1.49× | 3.22× | 2.83× |
| Windows .NET 10 | 1.68× | 1.70× | 1.49× | 1.22× |
| Windows .NET 8 | 1.63× | 1.57× | 1.28× | 1.52× |

The first Windows sample included slower one-byte calls, down to 0.73× on
.NET 8 for Boolean `full(0)`. A separate check of the combined build ran
three process pairs and 13 batches each. Across the 18 one-byte cases the
10M median was 1.00× on .NET 8 and 0.99× on .NET 10. Boolean `full(0)` was
0.98× on .NET 8. The 64 MiB float32 zero fill plus sum on .NET 10 went from
0.94× in the first sample to 1.31× in the repeat. The CSV retains the
original measurements.

## Parity and lifetime checks

- NumPy 2.4.2 and 2.5.4 agreed for 1,890 cases per version plus overflow
  checks. Both use scalar assignment into `empty` or `empty_like`. The
  [new FuzzMatrix tests](../../test/NumSharp.Tests.Oracle/Fuzz/ScalarFillOracleTests.cs)
  check exact element bytes, strides, ownership and writeability, including
  permuted, reversed, stepped, broadcast, scalar and empty prototypes.
  Text controls cover S3, U3 and StringDType. The independent Decimal
  expectation uses CLR bytes.
- [Unit tests](../../test/NumSharp.Tests/Creation/ScalarFillTests.cs) scan
  the filled buffer up to the last partial line, including NaN payloads,
  negative zero, complex components, scaled Decimal zero, odd-sized structs,
  dirty reuse, different sizes, live views and clearing the pool.
- Before the integration build, 88 focused unit and five focused oracle tests
  passed per framework. Guard pages passed the same checks with the two
  expected cache-line alignment skips. The full differential run passed
  252 of 255 on both frameworks. A missing native test asset accounted
  for all three skips. The binary from the pinned NumPy installation and
  the staged library had identical SHA-256 hashes. All three skipped tests
  passed in a 19-test rerun on both runtimes.
- A separate stress probe read every byte of both zero-fill APIs for all
  15 numeric dtypes at 64 MiB plus seven elements. All 30 checks passed
  on Windows .NET 8 and 10 normally, under guard pages, and with intrinsics
  and retention disabled. They also passed on worker2 .NET 10. Four workers
  retained 96 last-element views while changing sizes and clearing the pool.
  Every check passed with reuse active on worker2 (six hits in eight successive
  same-sized fills) and under high memory load on Windows (no retention).
- The first .NET 8 unit run missed the unrelated 32 ms `nonzero` limit
  under contention. The check passed alone and in the next run, where the
  Boolean-mask timing check took 59 ms against 54 ms. The timing limits and CI exclusions
  stayed unchanged.
- After merging the four intervening unary-lookup commits from `journey5`,
  the combined build `cd545984` passed **257 of 257 FuzzMatrix tests on
  each runtime, zero skips**. This includes the lifetime checks and a new
  ten-seed soak with 24,252 generated rows. The pinned OpenBLAS asset was
  staged for that run. The timed creation calls use the default managed engine.
- A combined run restricted to eight CPU cores missed the pre-existing
  Boolean-mask timing limit on both runtimes. That test allocates through
  `NDArray.ForOverwrite`. The Boolean-mask and nonzero checks passed all
  24 isolated checks across baseline and combined DLLs on both runtimes,
  with three runs per combination. With the default CPU settings the final
  CI-filtered Release suites passed 24,438 tests on .NET 8 and 24,444 on
  .NET 10. Each had nine standard skips and no failures.

## Reproducing the comparison

The [paired C# probe](../../benchmark/nditer/probes/empty_allocation_probe.cs)
and [NumPy twin](../../benchmark/nditer/probes/empty_allocation.py) accept
`--fills`. Without it they continue to measure empty allocations. For each case
the C# probe loads the two Release assemblies in separate load contexts, checks
the default managed engine, dtype, layout, ownership and sample values, warms
both versions and alternates batch order. Each call includes release of the
result. The prototype for a like call is outside the timer. The read case also
sums the result and checks the returned zero.

The [1,008 measurements](creation-fill.csv) use the minimum warmed batch time
per case for each implementation. Speedup divides baseline NumSharp time by
candidate time. NPY/NS divides NumPy time by candidate time. The CSV also
records call-weighted means, the range of per-pass speedups, timed calls and
pool hits. Hits include other allocations within a call, such as sum's own
result. `full42` and `full_like42` pass the integer 42. The zero cases pass
integer 0. Boolean converts 42 to true. Char uses the uint16 reference.
Decimal has no NumPy equivalent and its NumPy timings are blank.

Each platform has 336 rows covering 15 numeric dtypes at 1K, 100K and 10M
actual elements, text controls at 1K and 100K, four dtypes with a subsequent
sum and float32 cases one element below, at and above 32 MiB and 64 MiB.
Both sides used CPUs 2 and 4, single-threaded NumPy 2.5.4 and nine timed
batches per case. Clocks were left alone. These are development measurements
and do not update the official dashboard.

- Worker2 ran in its benchmark container on a Xeon Platinum 8269CY with .NET
  10.0.15, tiering and ReadyToRun disabled. Three fresh, paired managed runs
  compared `eaa29b7b` with `cb9e064a` in reverse, forward, reverse order.
  The NumPy reference uses three separate runs on the same host. The 60-second
  quiet gate passed before each group. During the managed comparisons the
  monitor recorded no memory stalls or throttling, two host swap pages and
  some background scheduling activity. The earlier storage-only build
  `577d361f` produced similar 10M nonzero medians of 4.14–4.20×.
- Windows ran on an i9-13900K with .NET 8.0.34 and 10.0.1. The table uses
  the complete comparison of `cb9e064a` with `eaa29b7b` on each runtime, and
  a separate NumPy pass. An earlier attempt to repeat the storage-only
  measurements encountered heavy CPU and memory contention and was stopped.
  Windows numbers have more variability than the worker2 results.

Build `src/NumSharp.Core` in Release in separate checkouts. Set `$before` and
`$after` to the respective absolute paths of `bin/Release/net10.0/NumSharp.dll`.
From the checkout with the probes run the following in PowerShell.

```powershell
$env:NS_PROBE_AFFINITY = '0x14'
$env:DOTNET_TC_CallCountingDelayMs = '0'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$p = 'benchmark/nditer/probes'
python "$p/empty_allocation.py" --fills --rounds=9 > numpy.csv
dotnet run -c Release --no-cache "$p/empty_allocation_probe.cs" -- $before $after --fills --rounds=9 --reverse
```

Run again without `--reverse` for the opposite order. For .NET 8 use the
same probe without the two file-based directives as a `net8.0` console
project with implicit usings, nullable annotations and a reference to the
.NET 8 NumSharp assembly. Pass two .NET 8 DLL paths.
