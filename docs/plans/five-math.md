# Dense angle, sign, arcsin, arccos and expm1

Measured December 18, 2026 on the managed DefaultEngine. The baseline is
`journey5` at `fad06543` after the sort and strided reduction changes. The
candidate is `bcd36863`. The [worker2 survey](worker2-next-50.md) and its
[15-dtype follow-up](worker2-top-10-dtypes.md) identified the cases.

[Mixed inputs, by size and dtype](five-math.csv) ·
[Repeated inputs, boundary cases and immediate reads](five-math-checks.csv)

Each host ran all 75 combinations at 1K, 100K and 10M elements. The 222
timed rows per host cover all valid calls. Boolean `sign` has no loop at any
size. Both NumPy and NumSharp rejected it. The ratios below compare the best
warm times. **Gain** is old NumSharp time divided by new NumSharp time.
**NPY/NS** divides NumPy time by new NumSharp time. Higher is better for both.

## The five target cases

**All 168 mixed-input cases targeted by the new dense paths improved on
each platform** using the best times from both processes. These are all 15
`angle` dtypes, 11 `sign` dtypes (eight integers, Char, float32 and float64)
and ten inputs for each of the three promoting math functions (Boolean,
eight integers and Char), at three sizes. Looking at each process separately,
165 of those cases improved in both orders on .NET 8, 166 on .NET 10 and 167
on worker2. Including unchanged paths, 198 of 222 mixed-input cases improved
on .NET 8, 190 on .NET 10 and 194 on worker2.

### 100K elements

The last four columns refer to worker2. Times are in microseconds.

| Function | Input | .NET 8 gain | .NET 10 gain | Worker2 gain | Before µs | After µs | NumPy µs | NPY/NS |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `angle` | float32 | 98.05× | 100.03× | 77.20× | 1264.033 | 16.373 | 180.578 | 11.03× |
| `sign` | float64 | 28.99× | 25.32× | 11.31× | 692.725 | 61.271 | 97.403 | 1.59× |
| `arcsin` | int32 | 60.06× | 59.05× | 28.58× | 1269.133 | 44.402 | 259.146 | 5.84× |
| `arccos` | int32 | 54.65× | 56.05× | 28.62× | 1256.500 | 43.904 | 269.509 | 6.14× |
| `expm1` | int32 | 28.70× | 22.83× | 19.04× | 842.533 | 44.247 | 253.157 | 5.72× |

### 10M elements

The last four columns refer to worker2. Times are in milliseconds.

| Function | Input | .NET 8 gain | .NET 10 gain | Worker2 gain | Before ms | After ms | NumPy ms | NPY/NS |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `angle` | float32 | 25.59× | 22.64× | 32.63× | 204.263 | 6.261 | 23.197 | 3.71× |
| `sign` | float64 | 3.53× | 3.24× | 2.55× | 102.823 | 40.282 | 21.813 | 0.54× |
| `arcsin` | int32 | 7.22× | 7.06× | 4.36× | 159.838 | 36.625 | 37.946 | 1.04× |
| `arccos` | int32 | 6.42× | 6.81× | 4.32× | 159.004 | 36.805 | 38.855 | 1.06× |
| `expm1` | int32 | 3.81× | 3.58× | 3.20× | 117.293 | 36.700 | 37.411 | 1.02× |

The largest saving among those five cases was 198.0 ms per 10M float32
`angle` call on worker2. At 10M, float64 `sign` still took 40.28 ms against
NumPy's 21.81 ms. The three int32 math cases were close to NumPy at that size.

## Worker2 gains by input dtype

These are old/new NumSharp time ratios at 100K. A gain of 1 means unchanged.
The input distributions are uniform real values in [−50, 50) for angle and
sign, [−1, 1) for inverse trig and [0, 10) for expm1, with independently
sampled complex components. The signed integer trig inputs are −1, 0 and 1,
and the unsigned ones 0 and 1. The `edges` cases exercise invalid arguments
and integer endpoints separately.

| Input | Angle | Sign | Arcsin | Arccos | Expm1 |
|---|---:|---:|---:|---:|---:|
| bool | 290.01× | rejected | 15.62× | 10.76× | 13.19× |
| int8 | 245.07× | 31.15× | 54.71× | 51.17× | 63.19× |
| uint8 | 418.65× | 11.76× | 51.62× | 42.60× | 63.37× |
| int16 | 122.73× | 17.41× | 11.26× | 10.74× | 6.26× |
| uint16 | 219.08× | 7.45× | 16.91× | 13.37× | 9.22× |
| Char | 216.69× | 7.49× | 16.99× | 13.31× | 9.23× |
| int32 | 37.44× | 8.01× | 28.58× | 28.62× | 19.04× |
| uint32 | 128.54× | 3.84× | 23.61× | 22.88× | 18.63× |
| int64 | 22.27× | 1.71× | 20.84× | 20.81× | 13.87× |
| uint64 | 120.74× | 1.21× | 18.47× | 17.67× | 15.01× |
| float16 | 172.59× | 0.99× | 1.00× | 1.00× | 1.00× |
| float32 | 77.20× | 35.87× | 1.00× | 1.00× | 0.99× |
| float64 | 19.62× | 11.31× | 1.00× | 1.00× | 1.00× |
| Decimal | 4.17× | 1.01× | 1.00× | 1.00× | 1.00× |
| complex128 | 1.62× | 1.00× | 1.00× | 1.00× | 1.00× |

Boolean and unsigned real angles produce a fresh zero array without
reading the input. The output can use demand-zero pages, so timing allocation
and disposal alone can greatly overstate the benefit to a consumer.
The `consume` check immediately sums every output in float64. At 10M across
Boolean, Char and the four unsigned widths the median gains were 6.11× on
.NET 8, 5.51× on .NET 10 and 13.71× on worker2. For uint64 on worker2 this
took 160.08 ms before and 15.71 ms after.

### Repeated values and irregular data

The `runs` control repeats each independently generated value 64 times,
truncating the final run at 100K. The following gains are from worker2.

| Input | Sign | Arcsin | Arccos | Expm1 |
|---|---:|---:|---:|---:|
| float32 | 13.92× | 20.94× | 21.07× | 10.83× |
| float64 | 4.37× | 8.47× | 8.86× | 9.88× |
| Decimal | 1.35× | 12.58× | 12.60× | 12.47× |
| complex128 | 6.41× | 25.99× | 25.93× | 21.43× |

For these four dtypes and the last three functions, the median gain
on repeated values was 14.95× on .NET 8, 12.40× on .NET 10 and 12.59×
on worker2. The same functions on irregular float32 and float64 arrays
remain a separate optimization opportunity. At 100K, worker2 float32
`arcsin`, `arccos` and `expm1` still measured about 0.07×, 0.07× and
0.10× NumPy respectively.

Five Windows mixed-input rows were slower by enough to fall below
0.95× baseline speed. The [six fresh-process retests](five-math-retests.csv)
used those five inputs after the main timing passes. They leave the original
results unchanged.

| Runtime | Case | Size | Original gain | Retest median | Retest range |
|---|---|---:|---:|---:|---:|
| .NET 8 | complex128 `arcsin` | 1K | 0.947× | 1.001× | 0.961–1.060× |
| .NET 8 | Decimal `sign` | 1K | 0.942× | 1.042× | 1.009–1.107× |
| .NET 10 | complex128 `expm1` | 100K | 0.929× | 0.995× | 0.961–1.048× |
| .NET 10 | float64 `expm1` | 100K | 0.941× | 0.994× | 0.934–1.032× |
| .NET 10 | float16 `expm1` | 10M | 0.946× | 1.052× | 0.928–1.099× |

## Where the gains come from

* [Dense angle](../../src/NumSharp.Core/Backends/Default/Math/Default.Angle.cs)
  uses the result dtype of NumPy's `arctan2(0, x)` directly. Real values give
  positive zero, pi or NaN. Negative zero gives pi. The loop preserves NaN
  signs and payloads and quiets signaling NaNs. Integer masks widen to the
  output width, Decimal uses its stored sign, and complex128 reads interleaved
  components with the existing double-precision `Math.Atan2` operation.
  Degree conversion still multiplies in the resolved tier. Scalar, small,
  broadcast, non-dense and ambiguous singleton layouts keep the general route.
* [Dense sign](../../src/NumSharp.Core/Backends/Kernels/RealSign.cs)
  uses vector comparisons for same-dtype integers and float32/64. Both zero
  signs produce positive zero. NaNs retain their original bits. Float16 keeps
  its existing bit loop and the general path handles casts, masks and supplied
  outputs.
* [Integer promotion](../../src/NumSharp.Core/Backends/Kernels/DenseUnaryLookup.cs)
  uses the ordinary kernel to build per-operation tables. Only −1, 0 and 1
  are in the domain of integer `arcsin` and `arccos`. The two tails preserve
  the host kernel's NaN result. For `expm1`, float32 has reached −1 and
  positive infinity at −128 and 127. The double-precision table spans
  −1,024 through 1,023. The AVX2 gather clamps unsigned values before
  interpreting the offset as signed, including UInt64 above Int64.MaxValue.
  The new tables can run from 512 elements, with a 4,096-element threshold
  for first construction of the double table.
* For floating-point, Decimal and complex values the three math functions
  can compute one representative of a contiguous run of at least 16 identical
  bit patterns. This also applies to Decimal and complex `sign`. A short run
  sends the rest of the array to the ordinary loop. Float16 math retains the
  existing exhaustive tables. No new approximation is used for arbitrary
  floating-point transcendental inputs.

## Parity and safety

Both versions produced **identical managed result bytes** for every
successful comparison. Each pass used the same input bytes for both
assemblies and checked shape, stride, dtype, ownership and writeability.
The runner also compares the Boolean sign exception type and message.

Of the 207 mixed-input rows per host with a NumPy reference, 189 matched
NumPy byte-for-byte on each Windows runtime and 151 on worker2. Char uses
uint16 as a proxy. Other comparisons check every scalar component, with
equal NaNs and absolute and relative tolerances of 1e-2 for Half, 1e-4 for
Single and 1e-9 for Double and complex components. Non-complex real `angle`
and `sign` require exact bytes. The remaining host math differences already
occurred on the baseline. The `unequal_components` count compares numerical
values, so two NaNs or different zero signs can have unequal bits and a zero
count. Decimal has no native NumPy equivalent. Its projection to float64
checks numerical agreement only. The before/after digest covers all 16
bytes of each Decimal.

* Release `FuzzMatrix` passed **267/267 on .NET 8 and 267/267 on .NET 10**,
  with no skips and a fresh ten-seed random soak. The CI-filtered unit suites
  passed 24,542 and 24,548 cases respectively, with nine skips each. The
  filter excludes `OpenBugs` and `HighMemory`.
* On each runtime, guard pages, AVX2 disabled, hardware intrinsics disabled
  and float16 tables suppressed each passed 139 unit and 12 focused oracle
  tests. Forcing float16 table construction from one element passed 11 more
  oracle tests. Both hosts repeated all 75 boundary cases with hardware
  intrinsics disabled.
* [Unit coverage](../../test/NumSharp.Tests/Math/FiveMathTests.cs) includes
  offset views ending at the buffer boundary, C/F order, broadcasting,
  reversals, raw NaN payloads, signed zeros, run boundaries and the ordinary
  iterator. [Oracle coverage](../../test/NumSharp.Tests.Oracle/Fuzz/FiveMathOracleTests.cs)
  enumerates every byte and word representation, including float16, and tests
  32- and 64-bit limits. The platform-dependent transcendental digests use
  Windows x64 NumPy 2.5.4. Independent Windows checks on NumPy 2.4.2 and 2.5.4
  gave the same sampled dtypes and full-domain digests.
* Both worker2 runs passed the host quiet check. The main run had 447 monitor
  samples, nine swapped pages and no thermal throttling or memory pressure
  stalls. The immediate-read run had 23 samples, no swapping and no throttling.

## Reproduction

Build Core in separate detached checkouts at `fad06543` and `bcd36863`
in Release. Use [five_math.py](../../benchmark/nditer/probes/five_math.py)
and [five_math_probe.cs](../../benchmark/nditer/probes/five_math_probe.cs)
from `7cc83c46`. Provide absolute paths to both NumSharp.dll files for the
same target framework. Allow approximately 6 GB of scratch space for the
raw inputs and references.

```powershell
$env:NS_PROBE_AFFINITY = '0x14'
$env:NUMSHARP_BENCHMARK_AFFINITY = '0x14'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:DOTNET_TC_CallCountingDelayMs = '0'
$p = 'benchmark/nditer/probes'
$d = Join-Path $env:TEMP 'five-math'
python -B "$p/five_math.py" $d
dotnet run -c Release --no-cache "$p/five_math_probe.cs" -- $d $before $after
dotnet run -c Release "$p/five_math_probe.cs" -- $d $before $after --reverse
```

For .NET 8 compile the same probe without its three file directives in a
net8.0 console project with implicit usings, unsafe blocks enabled and a
reference to the baseline DLL. For `runs`, generate a separate directory
with `--runs`. For `edges`, use `--edges` on the generator and `--check` on
the runner, then repeat with `DOTNET_EnableHWIntrinsic=0`. For `consume`,
use the original directory with `--consume`. Repeat each timed mode with
`--reverse`. Decimal inputs are thousandths stored as int32 and reconstructed
as Decimal outside the timing window. The two application load contexts
execute the same public API with separate owned inputs, disposing results
inside the timed loop.

Windows used an i9-13900K, CPUs 2 and 4, and above-normal timing priority.
The test builds shared that host. Worker2 used a Xeon Platinum 8269CY
running Linux x64 and .NET 10 on CPUs 2 and 4, with tiered compilation
and ReadyToRun disabled. The NumPy twin used 2.5.4 on each host and the
same affinity. Each pair verifies bytes before timing and alternates the
order for eight batches, or three for operations taking over 30 ms per
call. The second process reverses both assembly and case order. Best times
are taken independently per side. The CSV includes both process gains'
minimum and maximum. These measurements exclude first-use costs. In
particular, a 1K call can reach an already built wide table in the reverse
pass. The published benchmark snapshots are unchanged.
