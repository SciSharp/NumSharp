# Remaining float16 families below 0.90× on worker2

## Which operations qualified

The December 6 managed profile for `b0352f7a` on worker2 contains 381 float16
measurements, three sizes each for 127 names. I used the geometric mean of the
three NPY/NS ratios per name, with each size weighted equally. Of the 34 names
below 0.90×, eight were covered by the earlier `exp`, `sin` and
[six-function work](unary-tables.md). This left 26. I also included the five
names below the cutoff at only some sizes (`conj`, `conjugate`, `cumprod`,
`argmin`, `argmax`). The comparison remeasures all 39, including their aliases.

The source was `/srv/bench/finalize2/profile.managed.json` in worker2's benchmark
container. The [measurements](remaining-float16.csv) include the historical
ratio for each size. The before and after times use the same host and inputs,
with `journey5` at `17a1247b` and the candidate at `d9eef17a`. Both contain the
scalar-fill update. The later `eye` and `tri` changes were merged into the branch
at `98abdcf9` for the combined test run. The [domain checks](remaining-float16-domain.csv) separately
record the differences between NumPy and the unchanged managed result bits.

## Worker2 results

Snapshot, before and after are per-name geometric means of NumPy time divided
by NumSharp time. A value over one favors NumSharp. The three gain columns divide
old NumSharp time by new NumSharp time for warm calls at each size.

| Function | Snapshot | Before | After | 1K gain | 100K gain | 10M gain |
|---|---:|---:|---:|---:|---:|---:|
| `cosh` | 0.023× | 1.289× | 1.300× | 1.02× | 1.00× | 1.00× |
| `exp2` | 0.024× | 0.877× | 0.881× | 1.01× | 1.00× | 1.01× |
| `expm1` | 0.027× | 0.030× | 1.215× | 18.41× | 64.49× | 57.53× |
| `log10` | 0.028× | 1.052× | 1.053× | 1.00× | 1.00× | 1.00× |
| `sinh` | 0.029× | 1.609× | 1.624× | 0.99× | 1.01× | 1.03× |
| `log2` | 0.031× | 0.039× | 1.051× | 12.62× | 42.05× | 36.60× |
| `sin` | 0.032× | 1.431× | 1.437× | 1.01× | 1.00× | 1.01× |
| `log` | 0.033× | 0.040× | 1.109× | 13.54× | 42.18× | 36.65× |
| `cos` | 0.034× | 0.042× | 1.538× | 15.36× | 61.50× | 53.86× |
| `arcsin` | 0.036× | 0.043× | 1.624× | 18.12× | 58.53× | 49.81× |
| `arctan` | 0.037× | 1.901× | 1.901× | 1.00× | 1.00× | 0.99× |
| `cbrt` | 0.037× | 0.047× | 1.638× | 16.70× | 55.14× | 47.10× |
| `arccos` | 0.037× | 0.045× | 1.583× | 14.98× | 57.76× | 50.43× |
| `exp` | 0.037× | 1.118× | 1.120× | 1.01× | 1.00× | 1.00× |
| `tan` | 0.038× | 1.963× | 1.969× | 1.01× | 1.00× | 1.00× |
| `tanh` | 0.038× | 0.039× | 1.292× | 14.16× | 53.80× | 46.64× |
| `atanh` | 0.045× | 0.057× | 2.208× | 18.66× | 59.94× | 52.24× |
| `arctanh` | 0.046× | 0.056× | 2.185× | 19.03× | 61.14× | 51.37× |
| `log1p` | 0.052× | 0.063× | 2.012× | 14.81× | 50.25× | 44.31× |
| `arccosh` | 0.052× | 0.065× | 2.903× | 21.67× | 67.79× | 60.52× |
| `acosh` | 0.052× | 0.065× | 2.889× | 21.38× | 67.78× | 60.63× |
| `arcsinh` | 0.054× | 0.071× | 3.114× | 21.29× | 68.90× | 58.72× |
| `asinh` | 0.054× | 0.071× | 3.112× | 21.18× | 68.99× | 58.62× |
| `cumsum` | 0.541× | 1.913× | 1.914× | 1.00× | 1.00× | 1.00× |
| `imag` | 0.577× | 0.664× | 1.023× | 1.00× | 3.64× | 1.00× |
| `iscomplex` | 0.650× | 0.686× | 1.059× | 1.49× | 2.46× | 1.00× |
| `degrees` | 0.667× | 0.671× | 13.217× | 9.16× | 30.76× | 27.17× |
| `rad2deg` | 0.668× | 0.671× | 13.209× | 9.31× | 30.78× | 26.62× |
| `radians` | 0.678× | 0.676× | 13.132× | 9.07× | 30.80× | 26.27× |
| `deg2rad` | 0.681× | 0.676× | 13.389× | 9.34× | 30.87× | 26.98× |
| `square` | 0.729× | 0.733× | 11.550× | 7.78× | 23.91× | 21.03× |
| `absolute` | 0.749× | 0.930× | 0.992× | 1.04× | 1.14× | 1.02× |
| `abs` | 0.750× | 0.872× | 0.914× | 1.04× | 1.09× | 1.01× |
| `sqrt` | 0.852× | 0.862× | 13.261× | 6.74× | 24.78× | 21.76× |
| `cumprod` | 0.916× | 3.049× | 3.049× | 1.00× | 1.00× | 1.00× |
| `conjugate` | 0.987× | 1.086× | 2.243× | 1.40× | 5.20× | 1.21× |
| `conj` | 0.996× | 1.097× | 2.238× | 1.39× | 5.06× | 1.20× |
| `argmax` | 1.170× | 38.323× | 40.085× | 1.02× | 1.00× | 1.12× |
| `argmin` | 1.227× | 40.391× | 41.777× | 1.03× | 1.00× | 1.07× |

All **26 remaining names** exceeded 0.90× by geometric mean on worker2's
owned-array run. The 21 names backed by newly eligible lookup tables had median
NumSharp speedups of **14.98× at 1K, 55.14× at 100K and 47.10× at 10M**. The
five additional names also exceeded 0.90×. Of the eight earlier controls, only
`exp2` fell short at 0.881× (0.877× before this work).

### Exceptions and controls

A passing average does not mean every size passed. At 10M, `abs` and `absolute`
reached 0.639× and 0.649×. At 1K, `imag` and `iscomplex` reached 0.700× and
0.807×. The earlier `exp2` control measured 0.837× at 1K and 0.863× at 10M.
The slowest family average in the new set was `abs` at 0.914×.

The primary measurement uses owned arrays like the benchmark's `astype` inputs.
A second complete pass pair used pinned input views. In that control `imag` averaged
0.815× and `exp2` 0.959×. The ownership and alignment of an input can change the
cost of a case, and these timings also reflect host variance.

On Windows both runtimes exceeded 0.90× on all 39 averages. For the 21 new table
names, median gains at 1K, 100K and 10M were 36.65×, 153.31× and 99.42× on
.NET 8 and 19.24×, 93.34× and 64.81× on .NET 10. The slower individual cases
included small `imag` and `iscomplex` calls. The [Windows retests](remaining-float16-retests.csv)
use three more processes per runtime. The 10M `arctan` and `absolute` slowdowns
did not reproduce consistently. The 1K `imag` gains varied from 0.56× to 1.27×
on .NET 8 and 0.61× to 1.14× on .NET 10. The main CSV retains the original data.

A [first-pass diagnostic](remaining-float16-cold.csv) on worker2 used one fresh
process at 100K and one at 10M. The first measured operation, `log`, includes
shared startup and JIT costs. The first call at 100K typically stayed near baseline
on the ordinary loop. At 10M, the 16 new canonical operations gained 2.64–29.28×
including table construction. Later aliases can reuse a table from earlier in the
process. These single trials are diagnostic, with lower confidence than warm results.

## Implementation and tradeoffs

[HalfUnaryLookup](../../src/NumSharp.Core/Backends/Kernels/HalfUnaryLookup.cs) now selects
float16 loops independently of the wider-dtype optimizations in
[DenseUnaryLookup](../../src/NumSharp.Core/Backends/Kernels/DenseUnaryLookup.cs). The 16 new
operations are `expm1`, `log`, `log2`, `log1p`, `cos`, `arcsin`, `arccos`, `tanh`,
`arcsinh`, `arccosh`, `arctanh`, `rad2deg`, `deg2rad`, `sqrt`, `square` and `cbrt`.
The five aliases share their canonical operation's cache. No new lookup applies to
promoted integers, float32, float64, Decimal or Complex.

Each table is initialized once, from the direct engine's ordinary loop on all 65,536
encodings. The AVX2 loop gathers 16 results per iteration. The last index has a padding
word for the 32-bit read. Other CPUs and tails use a scalar lookup. The 16 new tables
cost about 2 MiB total if all are constructed. The 24 operations together can retain
about 3 MiB per loaded Core assembly. Masks, caller-provided outputs, promotions and
strided iteration keep their existing handling. Dense results retain offset and order
handling in the [dispatcher](../../src/NumSharp.Core/Backends/Default/Math/DefaultEngine.UnaryOp.cs).

A cold call of 262,144 elements builds immediately. The raw-loop prototype at this size
included construction and gained 2.18–4.92× on .NET 10 for the 16 new operations.
Repeated calls of at least 512 elements now contribute up to 65,536 elements each to
a counter per operation. At 131,072 counted elements the next execution uses the
table, including the second 100K call or the 132nd 1K call. This applies to `exp` and
`sin` as well. A positive `NS_HALF_LOOKUP_MIN` still overrides the adaptive rule.
A one-off 1K or 100K call uses the ordinary kernel. Table building and shared JIT work
can slow the call that first constructs the table.

[Half absolute value and conjugation](../../src/NumSharp.Core/Backends/Kernels/Direct/DirectILKernelGenerator.Unary.Decimal.cs)
follow NumPy's raw-word operations. The abs loop clears sign bits in four 256-bit vectors
at a time. At 100K on worker2, four vectors took 5.10 µs in the prototype versus 6.34 µs
with 512-bit operations and 7.88 µs with the old loop. Streaming stores were slower at
10M on this machine. Static half delegates now bypass the cache used for generated IL. The eight-word
remainder uses SSE2 on the AVX2 path. Conjugation of a real half is a byte copy into an independent
output, preserving zeros and signaling NaNs.

[Imaginary parts of real arrays](../../src/NumSharp.Core/Backends/NDArray.TypeCheck.cs)
reuse a canonical C shape when available. Strict Fortran inputs keep Fortran output.
[Iscomplex](../../src/NumSharp.Core/Backends/Default/Logic/Default.TypeCheck.cs) builds
the owner storage directly and returns a view for non-scalar real inputs. This avoids
constructing and immediately disposing a temporary array. The complex branch keeps
its lane view and zero scalar alive through the comparison and disposes both.

On Linux the [buffer pool](../../src/NumSharp.Core/Backends/Unmanaged/Pooling/SizeBucketedBufferPool.cs)
can reuse a returned buffer of the exact size for zero-filled allocations from 4 KiB
through 1 MiB inclusive. Every byte is either verified as zero or cleared after exclusive removal from the pool.
This shared allocation policy applies to every dtype. Misses, larger sizes, guard pages
and other operating systems retain their earlier paths. On worker2, direct clearing of
a 200 KB block took 3.8 µs against 8.5 µs for fresh allocation. On Windows the same
comparison favored fresh allocation. No new native dependency or retained cache was added.

The first version cleared every recycled byte. On worker2 the geometric mean for
`imag` was still 0.798×. Since its real output starts read-only, many returned
buffers were already zero. [ClearRecycled](../../src/NumSharp.Core/Backends/Unmanaged/Pooling/SizeBucketedBufferPool.cs)
checks complete blocks from 32 KiB on AVX2 or AVX-512BW. At the first nonzero block
it clears that block and the entire suffix. The ordinary clear also handles every
tail. Checking a clean 200 KB block took 1.26 µs versus 3.58 µs for a full clear
on worker2, with effectively the same 3.58 µs cost for a dirty first byte. A
memory-mapping prototype cut allocation time but made a full first read of 20 MB
take over 10 ms. It was discarded.

`cumsum`, `cumprod`, `argmin` and `argmax` are controls for previous changes.
Their baseline versions already cleared the family threshold on worker2.

## Parity and regression checks

[Unit tests](../../test/NumSharp.Tests/Math/UnaryTableTests.cs) compare all 65,536
encodings of each of the 24 table operations with the ordinary supplied-output loop.
They check offset and Fortran-order data, masks and reversed views, promotion,
zero signs, signaling NaNs, the last table entry in each gather lane and scalar tails.
The `abs` and `conjugate` tests check raw bits, ownership and the boundaries around
16, 64 and 128 elements. Tests with the table threshold set to one force small
oracle rows through the lookup. A separate run disables table construction.

[NumPy oracle tests](../../test/NumSharp.Tests.Oracle/Fuzz/UnaryTableOracleTests.cs)
cover dtype, shape and reference hashes for the new functions. They also check
real-input `imag` and `iscomplex` on all 14 noncomplex numeric dtypes, including
read-only, transposed, reversed, sliced, empty and broadcast views. An independently
retained base stays valid after disposing the result. [Pool tests](../../test/NumSharp.Tests/Backends/Unmanaged/PoolBufferAlignmentTests.cs)
poison returned memory and check boundary sizes, single-bit dirt and non-overlap.

All 117 timing cases and 33 whole-domain rows per host and framework require
bit-identical outputs from both NumSharp builds. There were no changed bytes.
The reference is NumPy 2.5.4. A Windows comparison with NumPy 2.4.2 produced the
same 39 domain digests as 2.5.4. On Windows, all timed results matched NumPy
exactly. Across all float16 encodings the pre-existing difference for `cbrt`,
`arcsinh`, `arccosh`, `arctanh` and the corresponding aliases concerns the 1,022
signaling NaN encodings. NumSharp quiets them. Windows NumPy preserves them. The
oracle pins the other 64,514 inputs for these operations. The managed before/after
and ordinary-loop checks include the signaling encodings too.

On Linux x64 the managed scalar functions and NumPy's platform math (including
AVX-512 SVML for some contiguous loops) can differ in the last bit of finite
results or in NaN bits. The probe checks each dense NumPy result against an
independent evaluation over the whole input domain and counts those differences.
A changed sign on a finite result, a changed infinity, a different NaN location
or a finite difference larger than one ULP fails the comparison. All benchmark
times use the original NumPy layout.

On worker2, the final build also passed direct Linux checks with AVX-512BW,
AVX2 only and hardware intrinsics disabled. The check dirtied all 256 possible byte
positions in the last full block, one at a time, on 14 lengths from 4,095 through
1,048,577 bytes. Eight concurrent callers exercised five sizes for 64 rounds each.
Two simultaneous rentals had distinct pointers and cleared contents. The 265 samples
during the timed worker2 run showed no memory pressure stalls, swap traffic or
thermal throttling. The host clock varied and the link watchdog ran periodically.

### Combined checkout

On `98abdcf9` the complete Release `FuzzMatrix` passed 261/261 with no skips
on both .NET 8 and .NET 10, including a new ten-seed random soak. With AVX2
disabled, with all hardware intrinsics disabled and with table construction
suppressed, each framework passed 79 focused unit tests and 11 focused oracle tests
per configuration. Under guard pages, 77 unit and 11 oracle tests passed per
framework. The guard allocator intentionally skips two alignment checks. Forcing
lookup at one element passed another eight oracle checks per framework.
The CI-filtered Release unit suites excluded `OpenBugs` and `HighMemory`.
.NET 8 passed 24,446 and .NET 10 passed 24,452 tests with nine skips and zero
failures on each framework.

## How to reproduce

Use the [NumPy twin](../../benchmark/nditer/probes/half_families.py) and
[managed probe](../../benchmark/nditer/probes/half_families_probe.cs).
Build the before and after commits in separate detached worktrees in Release.
Set `$before` and `$after` to the absolute NumSharp.dll paths for the target runtime.

```powershell
$env:NS_PROBE_AFFINITY = '0x14'
$env:DOTNET_TC_CallCountingDelayMs = '0'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$p = 'benchmark/nditer/probes'
$d = Join-Path $env:TEMP 'half-families'
python "$p/half_families.py" $d
dotnet run -c Release --no-cache "$p/half_families_probe.cs" -- $d $before $after
dotnet run -c Release "$p/half_families_probe.cs" -- $d $before $after --reverse
```

For .NET 8 compile the same probe without its two file directives in a net8.0 console
project with implicit usings and a reference to NumSharp.dll. Use `--check` for
verification only. Use `--first=100000` or `--first=10000000` in a fresh process for a
first-pass diagnostic. Use `--pinned` to time the view produced by `np.frombuffer`
instead of the owned input used for the main measurements. Aliases encountered later in the same process share a table.

Both sides use identical raw inputs, two logical CPUs (2 and 4) and a single BLAS
thread. The managed probe runs the public API with DefaultEngine and no BLAS provider.
It validates the results, warms the functions and times eight alternating batches.
The second process reverses assembly and input order. Each figure uses the best time
per implementation across those passes. The CSV also records each pair's minimum and
maximum gain. The 1K and 100K math rows use warm tables after the full-domain validation.
The zero-output timings measure creation and disposal. They exclude a subsequent read.

Worker2 used the Xeon Platinum 8269CY, Linux x64 and .NET 10 with tiered compilation
and ReadyToRun disabled. Windows x64 used an i9-13900K, above-normal timing priority
and both .NET 8 and .NET 10. Other builds and tests shared the Windows host. These are
focused comparisons against the current engine under the existing clock policy. They
leave the published December 6 snapshot unchanged.
