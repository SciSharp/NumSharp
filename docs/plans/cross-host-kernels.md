# DefaultEngine performance across ten groups

Measured December 18–19, 2026. The [original ranking](cross-host-groups.md) selected ten groups
from 52. This pass changed the managed engine in each group and reran the **326 original cases**,
including operations where the implementation stayed the same. The largest repeatable wins came
from eliminating redundant work on views and handling a matrix times a single column directly.

[Original cases replayed](cross-host-kernel-resurvey.csv) · [Timings and allocations](cross-host-kernel-cases.csv) ·
[Isolated checks](cross-host-kernel-controls.csv) · [First calls](cross-host-kernel-startup.csv) ·
[Parity by case](cross-host-kernel-parity.csv) · [Reproduction](../../benchmark/layout/groups/README.md)

## Status by group

All ten groups have measured changes. A group can still trail NumPy. **NPY/NS** is NumPy time
divided by NumSharp time on the same machine. Higher is better. **Gain** divides the previous
NumSharp time by the new NumSharp time. It compares the implementations directly and can differ
from the change in NPY/NS because NumPy was timed again.

| Group | Cases | Local NPY/NS before → after | Local gain | Worker2 NPY/NS before → after | Worker2 gain |
|---|---:|---:|---:|---:|---:|
| Inverse trig | 34 | 1.229 → 1.406 | 1.23× | 0.236 → 0.264 | 1.13× |
| Exponential | 25 | 1.170 → 1.439 | 1.40× | 0.283 → 0.343 | 1.19× |
| Hyperbolic | 25 | 1.375 → 1.653 | 1.31× | 0.242 → 0.278 | 1.17× |
| Diagonal | 16 | 0.363 → 1.165 | 3.40× | 1.179 → 1.191 | 1.03× |
| Logarithms | 34 | 1.314 → 1.537 | 1.29× | 0.345 → 0.409 | 1.18× |
| Complex FFT | 33 | 0.958 → 1.022 | 1.12× | 0.487 → 0.524 | 1.05× |
| Inverse hyperbolic | 50 | 1.495 → 1.502 | 1.08× | 0.323 → 0.327 | 1.01× |
| Tensor products | 50 | 0.739 → 1.146 | 1.58× | 0.663 → 0.939 | 1.40× |
| Real FFT | 28 | 1.000 → 1.218 | 1.16× | 0.558 → 0.606 | 1.07× |
| Circular trig | 24 | 1.423 → 1.482 | 1.26× | 0.592 → 0.659 | 1.11× |

Both hosts reproduced the inputs and results for all 326 cases. The table uses the same
**319 eligible cases** for both builds. Two fell below one microsecond and five exceeded
NPY/NS 20 on at least one host. They remain visible in the CSV. Each operation has equal weight, then each dtype and tier within it. The
[replay script](../../benchmark/layout/groups/rank.py) reproduces the table with `--progress`.
The broad screen and its replay ran at different times. Small movements, especially on Windows,
can reflect the clock or memory traffic. Use the alternating build comparisons below to judge
a change to an individual path.

## What changed

1. **Inverse trig.** The [binary dispatcher](../../src/NumSharp.Core/Backends/Default/Math/Default.ATan2.cs)
   passes signed inner strides to the existing chunk kernel. The iteration cost of resolving outer
   coordinates is paid once per row. The same path serves `hypot`, `logaddexp`, `logaddexp2`,
   `nextafter`, `copysign` and `heaviside`. Dense, same-type integer `arctan2` can evaluate
   coordinates in [−8, 7] using 256 exact results per promotion tier. Both coordinates are checked
   at their original width. The ordinary kernel resumes at the first miss. An earlier implementation
   repeated the entire prefix and lost up to 8% when the final value missed.
2. **Exponential.** Added stride-zero reuse for `exp2` and `expm1` and extended `exp` to
   eligible promoting loops. The existing Half tables retain their own initialization policy.
3. **Hyperbolic.** Reuse `sinh`, `cosh` and `tanh` on repeated values and rows. Activate the
   compact integer paths earlier for `sinh` and `cosh`.
4. **Diagonal construction.** On Windows, `eye`, `identity`, `diag` and `diagflat` can now
   [clear a pooled numeric buffer](../../src/NumSharp.Core/Backends/NDArray.TwoDimBase.cs) from
   128 KiB through 2 MiB before writing the diagonal. Existing specialized float32 squares retain
   their path. Guard pages, larger sparse results and descriptor-defined zeros keep their original
   allocation policy. The Xeon runs Linux and serves as a control for this change.
5. **Logarithms.** Extended broadcast handling to `log1p`, `log2` and `log10`. Promoting
   integer `log` now uses the same table machinery. The lookup preserves zero and domain results.
6. **Complex FFT.** The [driver](../../src/NumSharp.Core/Fourier/PocketFFTDriver.cs) can use
   a fresh, unit-stride destination for work space, following NumPy's pocketfft loop. When every
   nontrivial batch axis has stride zero, one transform supplies independent copies of every
   output signal. A zero stride on the transform axis alone cannot establish this condition.
7. **Inverse hyperbolic.** `arcsinh`, `arccosh` and `arctanh` share the repeated-row and
   repeated-value optimization. Irregular dense floating-point arrays still use the original math.
8. **Tensor products.** [Column-major matrix-vector products](../../src/NumSharp.Core/Backends/Kernels/SimdMatMul.Columns.cs)
   vectorize across independent output rows. The contraction retains its multiply and add order.
   Nonfinite input and NaN checks preserve the original fallback. For a single output column,
   integer, Boolean, Half, Decimal and complex products use a dot per row. Half accumulates in
   float32 and integers wrap in their result type. On .NET 8, scalar dots beat emulated byte
   and 64-bit vector multiplication. After that correction all 72 above-floor cases for the four
   affected integer types improved, with median gains between 1.48× and 3.58×.
9. **Real FFT.** The fresh real transform buffer packs DC and the real/imaginary pairs at their
   final offsets and clears the imaginary Nyquist element for even lengths. The inverse and
   batched cases share the layout checks. Supplied destinations, possible aliases, strided output
   and the narrower engine retain scratch storage.
10. **Circular trig.** Extended broadcast reuse to `tan`. Dense integer `cos` now shares
    the [promoting lookup](../../src/NumSharp.Core/Backends/Kernels/DenseUnaryLookup.cs) with
    `sin`. Irregular real inputs keep the existing range reduction and precision.

### Paired examples

The times below are microseconds per call. Each example has an independent baseline, a matching
NumPy measurement and a median check. The CSV contains the two directions and the time saved.

| ID and input | Local .NET 10 old → new µs | Best / median gain | Worker2 old → new µs | Best / median gain | New NPY/NS local / worker2 |
|---|---:|---:|---:|---:|---:|
| 699 · `arctan2` float32, step 2 | 2,512.85 → 1,507.12 | 1.67× / 1.65× | 5,506.55 → 1,893.10 | 2.91× / 2.98× | 0.94 / 0.08 |
| 722 · `matvec` float32, F order | 25.26 → 1.72 | 14.72× / 13.97× | 56.82 → 4.68 | 12.14× / 12.06× | 0.90 / 0.70 |
| 25 · `exp2` float64, scalar broadcast | 869.80 → 10.11 | 86.05× / 86.74× | 1,863.64 → 15.55 | 119.84× / 113.61× | 19.46 / 10.51 |
| 855 · `diag` float32, read-only | 66.87 → 5.69 | 11.75× / 12.29× | 13.58 → 13.57 | 1.00× / 1.01× | 1.26 / 1.27 |
| 896 · `fft` complex128, C order | 643.94 → 598.33 | 1.08× / 1.08× | 1,437.04 → 1,275.12 | 1.13× / 1.12× | 1.03 / 0.45 |
| 948 · `rfft` float64, C order | 314.63 → 284.58 | 1.11× / 1.17× | 671.87 → 598.37 | 1.12× / 1.13× | 0.80 / 0.54 |
| 906 · `fft` complex128, repeated row | 758.00 → 28.73 | 26.39× / 21.59× | 1,755.52 → 84.42 | 20.80× / 20.65× | 30.61 / 7.90 |
| 971 · `irfft` complex128, repeated row | 3,166.00 → 49.35 | 64.16× / 48.75× | 6,704.97 → 122.88 | 54.57× / 53.35× | 44.52 / 22.94 |

The original 62 isolated controls were rerun on all three targets. Median gains on Windows
.NET 10 and worker2 respectively were **1.62× / 2.89×** for stepped float32 `arctan2`,
**14.40× / 12.40×** for F-order float32 `matvec`, and **84.41× / 104.09×** for float64
`exp2` on a scalar broadcast. The 317-element read-only float32 `diag` gained **11.26×**
on Windows and stayed near parity with its old time on Linux.

At 10M elements, stepped float32 `arctan2` saved 98.28 ms locally and 359.36 ms on worker2.
NumPy still leads on worker2 for this operation. Contiguous inverse real FFT showed little
change in runtime. Case 961 dropped from about 12,848 to 560 managed bytes per call on
Windows .NET 10. Its isolated median gain was only 1.03× on both hosts.

### Broadcasts in the six math groups

These medians cover all 90 float32 and float64 cases of the 15 newly admitted unary functions
on row, column and scalar broadcasts of shape 389 × 257. The first four eligible functions
(`exp`, `sin`, `cos`, `log`) and binary `arctan2` are outside this calculation.
Only fresh, unmasked outputs use this optimization. A repeated scalar requires at least 64
values in an inner loop by default. Reusing an entire row requires a zero batch stride
and a dense destination. Masked calls and supplied outputs retain their original schedules.

| Group | Cases | Windows .NET 8 | Windows .NET 10 | Worker2 .NET 10 |
|---|---:|---:|---:|---:|
| Inverse trig | 18 | 30.55× | 33.25× | 55.97× |
| Exponential | 12 | 27.39× | 29.27× | 46.94× |
| Hyperbolic | 18 | 30.74× | 33.69× | 54.64× |
| Logarithms | 18 | 31.27× | 30.87× | 41.24× |
| Inverse hyperbolic | 18 | 57.44× | 59.21× | 69.73× |
| Circular trig | 6 | 31.75× | 31.52× | 70.17× |

### Startup, cache state and irregular data

The 14 first-call probes ran three times per build in new processes. They include kernel
compilation and table construction after the input was created. The startup file reports
medians. Warm measurements exclude setup and validation.

At 100K int32 elements, an earlier `log` prototype built a second kernel and took about
6% longer on first use on worker2. The final path computes the small table with the same
double scalar calls as the generated loop and defers code generation to the first miss.
Cold `log` improved from 54.80 to 40.52 ms on Windows .NET 10 and 97.59 to 72.56 ms
on worker2. The corresponding warm medians improved 49.62× and 20.29×. First-call
`arctan2` across the three integer promotion tiers improved 4.57–6.00× across the platforms.
The other short-width unary first calls and Half controls were close to their baselines.

For the archived 10M int32 inputs on worker2, `arctan2` went from 333.17 to 51.02 ms,
`cos` from 257.28 to 40.80 ms, and `log` from 95.30 to 41.19 ms. NumPy still led
on `log` with NPY/NS 0.79.

The compact 16-bit input path covers [−128, 127] for signed inputs and [0, 127] otherwise.
For the ten operations tested here a 262,144-element input selects the full 65,536-entry
table. The threshold uses the original input length. Deducting a prefix before testing it
prevented full-table initialization for a 262,145-element sweep in an earlier prototype.
Wider integers use [−1024, 1023] from 4,096 elements, or 512 with an initialized table.
A miss uses the regular loop on the remaining elements. Saturating operations keep their
existing tail rules. The 100K integer gains depend on values, the table domain and prior
calls. Full-width and first-miss rows remain in the report.

For irregular dense real numbers, [a preallocated loop](../../benchmark/nditer/probes/dense_math_floor.cs)
ran the same scalar operations on 99,973 values. All 27 function/dtype pairs on each host
matched the engine byte for byte. The preallocated loop was never faster in the best sample.
On worker2, float64 `exp2` took 1,827.56 µs in the allocating engine and 1,831.44 µs in
the loop. Changing iteration alone offers little evidence of a win there. The largest
remaining research targets are dense float64 `arctan2`, `arctanh` and `tan` on worker2.
Any vector implementation needs its own check of range reduction, exceptional bits and
the pinned NumPy results.

## Parity and integration gates

The final managed build matched the baseline on all **5,035 cases per target**, including
result bytes, dtype, shape, strides, flags and recorded exception types. The comparison includes
Decimal's raw bytes. Each probe also checked that the operation left its input unchanged.
This protects the existing contract on the tested inputs. It does not make every result identical
to NumPy.

| Comparison with NumPy 2.5.4 | Windows .NET 8 | Windows .NET 10 | Worker2 .NET 10 |
|---|---:|---:|---:|
| Exact bytes | 4,547 | 4,548 | 3,380 |
| Within four ULPs | 137 | 137 | 1,174 |
| Accumulated-error tolerance | 84 | 83 | 210 |
| Order or permutation check | 148 | 148 | 148 |
| Above tolerance | 73 | 73 | 77 |
| Different FFT dtype | 20 | 20 | 20 |
| Both raised ValueError | 26 | 26 | 26 |

The 4,916 accepted Windows and 4,912 accepted Linux cases each include 326 Char or Decimal
proxy controls. The [original comparison rules](cross-host-groups.md#measurement-record)
specify the tolerances. Remaining differences were present before the changes.

- **68 Decimal** results exceed the float64 proxy tolerance. Decimal has no native NumPy
  equivalent. Char is compared to uint16. Neither proxy contributes to a competitive score.
- **Five complex128 `expm1`** cases on both hosts and **four `log1p`** cases on worker2
  exceed the four-ULP limit. Those cases have no timing claims.
- **16 `fft` / `rfft`** outputs are complex128 where NumPy returns complex64. **Four `irfft`**
  outputs are float64 where NumPy returns float16 or float32. Both sides rejected 26 invalid
  FFT inputs. The layout probe checked the exception class, without comparing messages.
- A separate byte-level Boolean check used noncanonical true values. The old single-column
  result contained bytes `[4, 6, 0]`. The new result contains `[1, 1, 0]`, matching NumPy.
  The logical values are unchanged. These bytes fall outside the canonical Boolean fixtures
  in the 5,035-case matrix.

Windows repeated the full probe against NumPy **2.4.2** with identical fixture hashes, result
hashes and comparison categories to 2.5.4. The official `journey5` oracle uses **2.5.4**.
Windows Release test totals on the integrated source follow.

| Gate | .NET 8 passed | .NET 10 passed |
|---|---:|---:|
| Unit suite excluding OpenBugs and HighMemory | 24,591 | 24,597 |
| Focused guard-page tests | 2,361 | 2,361 |
| Focused with AVX2 disabled | 60 | 60 |
| Focused with hardware intrinsics disabled | 60 | 60 |
| FuzzMatrix including the random soak | 272 | 272 |
| Other eligible oracle tests including the string soak | 185 | 185 |

The unit suite skipped nine tests per runtime. Neither oracle gate skipped a test. The fresh
corpora contain 24,257 random cases across ten seeds including 224 LP64 cases, and 23,425
string cases across three seeds. An independent raw-data sweep passed 1,650 comparisons on
each runtime, including 270 direct integer and Boolean comparisons with NumPy. The Linux
focused runner passed 22 tests with guard pages enabled.

The companion gate initially reported a stale architecture count after `ab9306b1` added
direct CLR array and list casts on `journey5`. The R1 test explicitly permits C# conversions
with documented reasons. [Two entries](../../test/NumSharp.Tests.Oracle/Layering/facade_dtype_allowlist.tsv)
record those text reads and reduce the array numeric count from three to two in `d7abcfd3`.
The scanner and numerical expectations stayed unchanged. All 25,733 .NET 8 and 25,727
.NET 10 managed method bodies matched between the timed and oracle assemblies. For the random soak the process
uses NumPy's OpenBLAS. The separate discovery tests run with that override cleared.

### Measurement record

The worktree started on `journey5` at `96c91641`, which has the same library source as the
original `5cb0b121` screen. The baseline and each candidate used fixed Release assemblies.
The `main` batch uses `daea6460`, including `7f6cb734` and `766f94d6`. The `dot` and
`angles` reruns include `3509169f` and `534d46e5`. The `integers` batch uses `6418e48c`.
The `startup` reruns and final parity matrix use `1ac01d77`, including the parallel
`journey5` conversion change `ab9306b1`. Each rerun replaces the corresponding case on
that runtime. The [original measurement record](cross-host-groups.md#measurement-record)
documents host models, runtime versions and the paired-worker protocol.

Windows used pairs of P-cores on the i9-13900K. Worker2 used one logical CPU per pair on
the Xeon Platinum 8269CY in CT 905. Both workers on each pair shared affinity. Each library
used one compute thread, with tiering and ReadyToRun disabled and no optional NumSharp BLAS
provider. Build order was old, new, new, old in fresh processes. We rotated core assignments
and reversed the second pass. Seven rounds targeted 6 ms per side after calibration. The
worker2 host monitor rejected a round if either participant was affected. At least three
clean paired rounds were required per pass. Reruns used the same acceptance criteria.

A drop over 5% in best or median warm time on an eligible control triggered a longer
recheck. The two fixed assemblies ran in separate load contexts in one process with
alternating batches and reversed load order. The [1,298 control measurements](cross-host-kernel-controls.csv)
preserve multiple stages when a short run disagreed with a longer one. Use the last stage
for that ID and platform. The 30 full-width 16-bit controls on worker2 gave 0.99× median
gain in the final paired run. A reversed float32 `sinh` control (2252) was about 3% slower
in one Windows .NET 10 recheck. A longer run gave 1.04× and 0.93× in opposite load orders.
Treat that case as inconclusive. No control showed a loss over 5% in both final load orders.

The timing matrix has 3,620 unique cases per target, including controls and exclusions.
The case IDs, strides in bytes and `CFOWA` flag strings follow the [probe](../../benchmark/layout/groups/README.md).
A dash clears a flag. `C`, `F`, `O`, `W` and `A` denote C-contiguous, F-contiguous,
owning, writeable and aligned. Per-host `gain` uses best times, `median` uses median times
and `ratio` is NPY/NS. `saved_us` can be negative. Windows allocation counts are managed
bytes on the timing thread. Native buffers and pool residency are outside that counter.
Cases below one microsecond, proxy comparisons and failed NumPy checks do not support
competitive timing claims. The [parity file](cross-host-kernel-parity.csv) truncates
SHA-256 values for display. Comparisons used complete digests on the same host.
