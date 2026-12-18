# Dense hyperbolic functions, log1p and log2

Measured December 18, 2026 against `journey5` at `30d7691f`. The managed
DefaultEngine changes are in `e03a82ae` and `7ec218c1`, with tests and probes in
`6d96c06c`. All reported final timings use `7ec218c1`.
The [worker2 survey](worker2-next-50.md) identified the gaps. This batch
extends the [previous dense math work](five-math.md) to six functions
and the three Array API aliases `asinh`, `acosh` and `atanh`.

[Mixed inputs](six-math.csv) · [Runs, full-width integers, zeros and edges](six-math-checks.csv) ·
[Fresh-process retests](six-math-retests.csv)

## Results

On mixed data the candidate improved **810 of 810** Boolean, integer and Char
cases across the three platforms. The median gain was **15.62×**. Repeated
float32, float64, Decimal and complex128 inputs improved in 108 of 108
cases with a median gain of 16.41×. Float64 `tanh` on irregular inputs
improved in 9 of 9 cases with a median gain of 1.20×.

Across all dtypes, 1,014 of 1,215 mixed cases beat the baseline. NumSharp
matched or beat NumPy on 1,026 of the 1,134 mixed cases with a timing
reference. Decimal has no native NumPy timing. The main remaining gap
is irregular floating-point math, especially float64 `arctanh` on worker2.

**Gain** divides old NumSharp time by new NumSharp time. **NPY/NS** divides
NumPy time by new NumSharp time. Higher is better in both cases. The figures
below are medians of the paired gains unless a row names a specific case.
Each alias was invoked, timed and checked separately. The per-platform totals
count each of the nine API names once per input. The six-function tables
below omit the aliases to avoid weighting three functions twice.

### Mixed inputs

Each platform ran 405 cases at 1K, 100K and 10M elements. The 270 integer
cases include Boolean and Char. The three float64 `tanh` cases use the new
SIMD loop on these machines. The 132 other cases are controls for workloads
that retain the usual math loop or the existing Half table.

| Platform | Integer wins / 270 | Integer wins in both orders | Integer gain | Double tanh gain | All wins / 405 | NPY/NS ≥ 1 / 378 |
|---|---:|---:|---:|---:|---:|---:|
| Windows .NET 8 | 270 | 267 | 21.37× | 1.15× | 337 | 353 |
| Windows .NET 10 | 270 | 265 | 15.62× | 1.19× | 326 | 357 |
| worker2 .NET 10 | 270 | 266 | 11.07× | 1.45× | 351 | 316 |

### Mixed int32 by function

The first three columns give gains at 100K. The last three give gains at
10M. Times include allocating and disposing the result. The 10M output
for each int32 input occupies 80 MB.

| API | .NET 8 | .NET 10 | worker2 | 10M .NET 8 | 10M .NET 10 | 10M worker2 |
|---|---:|---:|---:|---:|---:|---:|
| `arcsinh` | 41.62× | 42.28× | 22.34× | 7.93× | 7.69× | 4.47× |
| `arccosh` | 28.54× | 28.73× | 22.35× | 5.77× | 5.64× | 4.55× |
| `arctanh` | 118.03× | 106.19× | 21.94× | 13.94× | 13.12× | 4.08× |
| `tanh` | 32.06× | 33.06× | 21.00× | 4.18× | 4.16× | 3.88× |
| `log1p` | 16.04× | 15.62× | 13.15× | 3.61× | 3.38× | 3.09× |
| `log2` | 16.40× | 16.57× | 9.45× | 3.64× | 3.48× | 2.42× |

### All 15 input dtypes on worker2

Each entry is the gain at 100K mixed elements. The last column is the
median for the same six functions when each value repeats 64 times.

| Input | arcsinh | arccosh | arctanh | tanh | log1p | log2 | Repeated |
|---|---:|---:|---:|---:|---:|---:|---:|
| Boolean | 16.44× | 11.60× | 13.08× | 15.32× | 13.61× | 10.61× | 11.89× |
| SByte | 64.78× | 62.04× | 54.13× | 44.42× | 49.91× | 44.95× | 46.85× |
| Byte | 66.58× | 62.12× | 55.10× | 44.51× | 50.05× | 45.41× | 47.49× |
| Int16 | 11.38× | 10.83× | 36.94× | 18.04× | 7.93× | 4.96× | 10.33× |
| UInt16 | 11.09× | 10.84× | 20.41× | 9.91× | 8.05× | 4.91× | 8.74× |
| Char | 11.38× | 10.84× | 20.31× | 9.92× | 8.00× | 4.96× | 8.70× |
| Int32 | 22.34× | 22.35× | 21.94× | 21.00× | 13.15× | 9.45× | 12.88× |
| UInt32 | 22.36× | 21.82× | 22.52× | 20.17× | 12.73× | 9.46× | 13.28× |
| Int64 | 21.16× | 21.43× | 18.77× | 17.99× | 12.81× | 9.19× | 11.79× |
| UInt64 | 15.29× | 15.00× | 20.82× | 17.34× | 9.05× | 6.84× | 10.68× |
| Half | 1.00× | 1.00× | 1.00× | 1.00× | 1.00× | 1.00× | 1.00× |
| Single | 1.00× | 1.00× | 1.00× | 1.06× | 1.00× | 1.00× | 15.33× |
| Double | 1.00× | 1.00× | 1.00× | 1.53× | 1.00× | 1.00× | 12.09× |
| Decimal | 1.00× | 1.00× | 1.00× | 1.00× | 1.00× | 1.00× | 17.25× |
| Complex | 1.00× | 1.00× | 1.00× | 1.00× | 1.00× | 1.02× | 17.19× |

### Irregular floating-point inputs

Only float64 `tanh` gained a new vector implementation for unrelated real
values. The other five calls still use the existing host math for these
inputs. In particular, the speedups for small integers do not predict
performance on uniform random floats. Times below are in ms on worker2 for
10M float64 inputs.

| API | Before | After | NumPy | Gain | NPY/NS |
|---|---:|---:|---:|---:|---:|
| `arcsinh` | 282.804 | 282.367 | 52.896 | 1.00× | 0.187× |
| `arccosh` | 177.828 | 177.403 | 56.521 | 1.00× | 0.319× |
| `arctanh` | 296.502 | 296.393 | 40.265 | 1.00× | 0.136× |
| `tanh` | 116.320 | 87.622 | 34.742 | 1.33× | 0.396× |
| `log1p` | 111.582 | 111.016 | 34.640 | 1.01× | 0.312× |
| `log2` | 90.660 | 90.492 | 29.698 | 1.00× | 0.328× |

### Repeats and full-width inputs

On each host, 36 repeated cases use float32, float64, Decimal or complex128
at 100K elements. A separate experiment uses 1,048,579 elements per line and
exercises every 8- and 16-bit pattern and full-width random 32- and 64-bit
integers. Of those 90 cases, 66 use tables across the domain. The 24 controls
exercise a miss on values outside the small table for `arcsinh`, `arccosh`,
their aliases and both logarithms on wide integers.

| Platform | Repeated wins / 36 | Repeated gain | Full-domain table wins / 66 | Table gain | Wide fallback gain |
|---|---:|---:|---:|---:|---:|
| Windows .NET 8 | 36 | 15.54× | 66 | 37.35× | 1.00× |
| Windows .NET 10 | 36 | 16.91× | 66 | 37.12× | 0.99× |
| worker2 .NET 10 | 36 | 16.92× | 66 | 14.05× | 1.00× |

The first candidate at `e03a82ae` slowed down on random full-range int16
`tanh`. Its median gains over six fresh processes were 0.53× on .NET 8,
0.55× on .NET 10 and 0.93× on worker2. The final code clamps eight
signed indices at once with AVX2 before gathering from the compact table.
The scalar fallback maps the two signs onto one magnitude interval.
The final paired timings below use the full-width data, in µs.

| Host | Baseline | Final | Gain |
|---|---:|---:|---:|
| Windows .NET 8 | 1649.40 | 160.63 | 10.27× |
| Windows .NET 10 | 1690.00 | 151.49 | 11.16× |
| worker2 .NET 10 | 3911.50 | 359.39 | 10.88× |

The original integer `arctanh` benchmark casts numbers in [−0.9,0.9)
to int32 and consequently tests only zeros. At 100K on worker2 this
control gained 8.20×. A mix of negative, positive, zero, pole and
out-of-domain integer inputs gained 21.94×.

### Variation and retests

Every timed row with an initial gain below 0.95× was run again in six
fresh processes with alternating order. The original numbers remain in
the tables. One of the 13 rows still had a median gain below 0.95×.

| Platform | Input | API | Dtype | Size | Initial | Retest median | Range |
|---|---|---|---|---:|---:|---:|---:|
| Windows .NET 8 | mixed | arctanh | Half | 1000 | 0.940× | 0.804× | 0.566–0.951× |

This sub-microsecond case varied with warm-up and order. To check the
effect of table warm-up, [ten more processes](six-math-half-warm.csv)
each used 10M elements at both ends of the sequence, with three 1K
calls per name in between. The median of 30 paired gains per name was
0.984× for `arctanh` and 0.988× for `atanh`. The original small-case
slowdown remains in the results. Neither name gains a new Half input
path in this batch.

## Implementation

* [DenseUnaryLookup](../../src/NumSharp.Core/Backends/Kernels/DenseUnaryLookup.cs)
  runs after dtype resolution on a fresh dense output. The Boolean and
  byte paths reuse exact Half results. The signed and unsigned word paths
  first try a small float32 table built by the promoting kernel. Integer
  `tanh` saturates and `arctanh` is out of domain at both ends of the
  compact range, so the endpoints suffice for larger magnitudes. Keep the
  two NaN tails distinct. The poles at −1 and +1 remain separate entries.
* The other four functions check every index. Int16 tries [−128,127],
  UInt16 and Char try [0,127]. A miss on a cold line shorter than 262,144
  elements uses the original kernel. A longer line can build a complete
  65,536-value table. The two signedness tables are independent and Char
  shares UInt16. Wide integers use a 2,048-entry float64 table for
  [−1024,1023]. A miss recomputes the entire fresh output. No partial
  table result reaches the caller. The warm minimum is 512 elements and
  a cold wide table needs 4,096. The largest additional lazy word tables
  for the four unsaturated functions total 2 MiB if all eight are built.
* For float32, float64, Decimal and complex128, reuse the existing kernel
  once per run of at least 16 identical raw values, including the sign of
  zero, the Decimal scale and all NaN bits. A short run resumes the ordinary
  kernel for the suffix. Half inputs keep their existing exhaustive tables.
  Supplied outputs, masks and general strided inputs retain their ordinary
  routes.
* [Float64 tanh](../../src/NumSharp.Core/Utilities/NDFloatMath.TanhDense.cs)
  uses the existing NumPy polynomial on four lanes with AVX2 and FMA.
  Loading four contiguous coefficient rows and transposing them avoids
  18 separate gathers. The loop preserves the exact coefficient order,
  interval boundaries, fused rounding and sign. Exceptional vectors and
  the final one to three lanes use the scalar port. Hardware without AVX2
  or FMA retains that port.

## Parity and release gates

The timing process loads the baseline and candidate in separate assembly
load contexts. Each verifies the dtype, size, shape, stride, ownership,
writeability and every result component against NumPy before timing.
Every paired case required the same complete SHA-256 result digest before
and after. Alias digests also matched their canonical functions. The
controls include a second edge comparison with hardware intrinsics disabled.

Among 378 mixed rows per platform with a NumPy reference, full output
bytes agreed with NumPy in 356 cases on .NET 8, 356 on .NET 10 and
238 on worker2. All observed differences were already present in the
baseline. The exact comparison includes NaN payloads and signs of zero.

The only mixed-input result hashes that differed between Windows .NET 8
and .NET 10 were complex `arcsinh` and `arccosh` and their aliases.
Each runtime agreed with its own baseline. No host-to-host byte agreement
is assumed.

The same numerical comparison as batch 1 checks reference differences on
every lane, with corresponding NaNs accepted and absolute plus relative
bounds of 1e−2 for Half, 1e−4 for Single and 1e−9 for Double and complex
components. The direct NumSharp before/after comparison always uses the
unprojected bytes. Char uses uint16 as its NumPy reference. Decimal uses
a float64 projection for numerical checking and has no native NumPy
timing. The pre-existing Half inverse hyperbolic NaN representations are
visible in the edge CSV. No tolerance or divergence registry changed.

* [NumPy oracle fixtures](../../test/NumSharp.Tests.Oracle/Fuzz/SixMathOracleTests.cs)
  cover every byte and word, the entire bounded wide table and the limits
  of each integer dtype. The host-dependent hashes target Windows x64
  NumPy 2.5.4. NumPy 2.4.2 gave the same digests. The Half-only reference
  normalizes NaNs for this one digest. The float64 `tanh` digest covers all
  4,096 interval keys, mixed mantissas and a three-element tail.
* An additional guard-page check of 8,388,608 doubles matched NumPy 2.5.4
  bit for bit on both Windows runtimes. The input consists of each sign,
  exponent and leading 11 mantissa bits, permuted with
  `((i * 0x9e3779b9) & ((1 << 23) - 1)) << 41` viewed as float64.
  Output SHA-256 was
  `d1eeec73dd46b80a0c2576e43ddc8699298bc39b1e91c2abf341fe97035dde12`.
* [Unit tests](../../test/NumSharp.Tests/Math/SixMathTests.cs) check C and
  F order, offsets ending at the buffer boundary, reversed and broadcast
  views, the independent iterator path, mixed runs, late misses, signed
  zeros, NaN payloads, vector tails and masked Decimal errors.
* Both Release targets passed all 272 `FuzzMatrix` tests and the remaining
  185 Oracle project tests outside `OpenBugs` and `HighMemory`, with zero
  skips. Fresh soaks contained 24,253 random cases over ten seeds and
  7,797 string cases. The CI unit filter passed 24,552 tests on .NET 8 and
  24,558 on .NET 10 with nine skips each. Guard pages, forced Half tables,
  AVX2 off and intrinsics off each passed 159 focused unit and 17 focused
  Oracle tests per runtime. Suppressing the Half tables passed the 159
  unit tests as well.

## Reproduction

Build Core in Release from two detached worktrees at `30d7691f` and
`e03a82ae`. Set `$before` and `$after` to absolute paths to their
NumSharp.dll files for the same framework. Use
[six_math.py](../../benchmark/nditer/probes/six_math.py) and the
[shared probe](../../benchmark/nditer/probes/five_math_probe.cs)
from `6d96c06c`. Use a new scratch directory for each workload and allow
about 10 GB for inputs and NumPy references.

```powershell
$env:NS_PROBE_AFFINITY = '0x14'
$env:NUMSHARP_BENCHMARK_AFFINITY = '0x14'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:DOTNET_TC_CallCountingDelayMs = '0'
$p = 'benchmark/nditer/probes'
foreach ($mode in 'edges','mixed','runs','zeros','wide') {
    $dir = Join-Path $env:TEMP "six-math-$mode"
    python -B "$p/six_math.py" $dir --mode $mode
    if ($mode -eq 'edges') {
        dotnet run -c Release --no-cache "$p/five_math_probe.cs" -- $dir $before $after --check
    } else {
        dotnet run -c Release --no-cache "$p/five_math_probe.cs" -- $dir $before $after
        dotnet run -c Release "$p/five_math_probe.cs" -- $dir $before $after --reverse
    }
}
```

For the cross-runtime probe, build the same C# file without its four
directives in a console project under the repository root. Target
`net8.0` and `net10.0` with implicit usings, unsafe code enabled, assembly
name `NumSharp.DotNetRunScript`, repository signing and a reference to
the corresponding baseline DLL. Invoke the Release console DLL with
the arguments following `--` above. The standalone command was also
verified with the edge fixture and the original five-function probe data.

Inputs come from NumPy 2.5.4 RandomState seed 42. Signed integer inputs for
`arcsinh` and `tanh` span [−50,50), with the unsigned range [0,50).
`arccosh` uses [1,9) and logarithms [1,101). Boolean always includes both
values. Integer `arctanh` uses [−3,3] for signed inputs and [0,3] for unsigned.
Real inputs are uniform on [−4,4), [1,9), [−0.9,0.9) and [1,101) for the
respective groups. Complex components are sampled independently. Decimal
uses integer thousandths in the appropriate domain. Do not compare absolute
numbers against a survey with different distributions.

Timings exclude warm-up. The A/B process alternates both sides for eight
rounds, or three when either call exceeds 30 ms. The second process reverses
both case order and assembly order. Reported gains use the independent
best time for each side across both processes. The CSVs include both
process gains. Short calls can reuse a table warmed by an earlier case,
so these measurements do not estimate first-call cost.

Windows used an i9-13900K on CPUs 2 and 4 with above-normal timing priority.
The concurrent test runs were assigned separate CPUs. Worker2 used Linux x64
on a Xeon Platinum 8269CY on CPUs 2 and 4 with tiering and ReadyToRun
disabled. The NumPy twin used the same CPUs on each machine. Both managed
builds used the default engine with no BLAS backend. The three worker2
jobs supplying the NumPy references and final paired timings passed the
host quiet check. The monitor recorded 1,094 samples, about 11 swapped
pages and no throttling. The final managed pass recorded 49 start and
stop events for the host link watchdog and no memory pressure stalls.
Published benchmark snapshots are unchanged.
