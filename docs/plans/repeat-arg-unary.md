# Repeat, arg reductions and unary math across dtypes

**Integrated on `journey5`.** The comparison starts at `3c547bc8`, which already had the
float16 kernels and the count-two repeat optimization. This is the additional gain on that
baseline. The arg and unary comparison includes the independent complex close comparison
work merged from `04eca717`. The repeat kernel is unchanged since `3be3636e`.
[Repeat measurements](repeat-many.csv) cover 157 cases per runtime.
[Arg and math measurements](arg-math-dtypes.csv) cover 106 per runtime.

## Speedups at 1,048,576 elements

Rows reduce axis 1 of a 1024 × 1024 array. Flat reductions return one C-order index. Repeat
uses a scalar count of three. Exp and sin use warmed tables where available. The figures divide
the previous NumSharp time by the new time. A value below 1 means the new build measured slower.
Medians give every dtype equal weight. The CSVs include microseconds, both benchmark orders and
a separate NumPy time divided by the new NumSharp time (`npy_over_ns`).

### .NET 8

| Input | Repeat 3 | Argmax rows | Argmin rows | Argmax flat | Argmin flat | Exp | Sin |
|---|---:|---:|---:|---:|---:|---:|---:|
| bool | 16.71× | 1.20× | 1.02× | 0.93× | 1.01× | 30.85× | 34.94× |
| uint8 | 16.39× | 5.86× | 6.15× | 48.20× | 40.05× | 90.77× | 82.40× |
| int8 | 16.94× | 6.22× | 6.61× | 49.67× | 49.72× | 79.91× | 79.07× |
| int16 | 12.04× | 1.41× | 1.35× | 42.78× | 45.21× | 13.40× | 22.21× |
| uint16 | 12.98× | 1.32× | 1.11× | 20.49× | 22.93× | 3.84× | 25.06× |
| Char | 11.50× | 1.48× | 1.39× | 12.22× | 24.11× | 4.28× | 20.29× |
| float16 | 12.62× | 1.07× | 1.00× | 1.02× | 0.98× | 1.05× | 1.01× |
| int32 | 9.63× | 0.98× | 1.03× | 1.54× | 1.10× | 9.74× | 25.07× |
| uint32 | 8.67× | 0.98× | 1.03× | 1.36× | 1.74× | 10.05× | 25.03× |
| float32 | 9.58× | 1.04× | 1.05× | 1.40× | 1.37× | 1.02× | 0.86× |
| int64 | 4.22× | 1.03× | 1.04× | 1.27× | 1.27× | 6.24× | 15.80× |
| uint64 | 4.09× | 0.99× | 1.00× | 1.32× | 1.21× | 4.13× | 12.37× |
| float64 | 4.18× | 0.98× | 0.89× | 1.44× | 1.47× | 1.11× | 0.99× |
| Decimal | 3.90× | 2.78× | 2.81× | 3.80× | 3.30× | 1.10× | 1.00× |
| complex128 | 3.95× | 1.67× | 1.75× | 1.80× | 2.00× | 0.95× | 0.99× |
| **Median** | **9.63×** | **1.20×** | **1.05×** | **1.54×** | **1.74×** | **4.28×** | **20.29×** |

### .NET 10

| Input | Repeat 3 | Argmax rows | Argmin rows | Argmax flat | Argmin flat | Exp | Sin |
|---|---:|---:|---:|---:|---:|---:|---:|
| bool | 15.77× | 0.90× | 0.99× | 1.01× | 0.68× | 17.59× | 15.89× |
| uint8 | 15.37× | 5.75× | 5.57× | 45.77× | 43.63× | 95.41× | 76.97× |
| int8 | 14.34× | 4.46× | 6.67× | 40.10× | 47.68× | 81.65× | 82.95× |
| int16 | 10.65× | 1.28× | 1.19× | 55.53× | 68.85× | 13.42× | 28.00× |
| uint16 | 9.32× | 1.22× | 1.15× | 21.53× | 17.43× | 3.23× | 26.59× |
| Char | 10.21× | 1.28× | 1.19× | 10.79× | 24.76× | 3.78× | 26.33× |
| float16 | 8.94× | 1.08× | 0.94× | 1.07× | 1.15× | 0.88× | 1.06× |
| int32 | 6.86× | 0.98× | 0.94× | 1.43× | 1.09× | 8.30× | 18.02× |
| uint32 | 9.02× | 0.96× | 1.00× | 1.45× | 1.81× | 8.91× | 20.20× |
| float32 | 8.77× | 1.00× | 1.00× | 1.44× | 1.49× | 0.94× | 0.91× |
| int64 | 4.52× | 0.98× | 0.98× | 1.16× | 1.24× | 4.75× | 10.66× |
| uint64 | 3.35× | 0.97× | 1.14× | 1.30× | 1.36× | 5.41× | 11.36× |
| float64 | 3.69× | 0.97× | 0.99× | 1.28× | 1.42× | 0.94× | 1.04× |
| Decimal | 4.26× | 1.57× | 1.79× | 3.36× | 2.06× | 1.02× | 1.00× |
| complex128 | 4.57× | 1.43× | 1.46× | 1.79× | 1.88× | 1.00× | 0.99× |
| **Median** | **8.94×** | **1.08×** | **1.14×** | **1.45×** | **1.81×** | **4.75×** | **15.89×** |

### Slower controls

The full matrix includes unchanged paths. We repeated seven controls in four additional
processes per runtime, alternating the load order. In those runs, flat Boolean argmin
measured 0.97× on .NET 10 and 1.01× on .NET 8, and dense float32 sin measured 1.03× and
1.00× respectively. Flat Boolean argmax measured 0.91× and 0.88×. The existing float16
exp table measured 0.83× on .NET 10 (0.75–1.08× across processes) and 1.12× on .NET 8.
These cases have no demonstrated speedup from this change. The
[control data](arg-math-controls.csv) identifies these runs as `retest`.

## Selected .NET 10 timings

These are microseconds for 1,048,576 elements. The final column divides NumPy time by
the new NumSharp time. Values above 1 mean NumSharp was faster in this measurement.

| Operation | Input | Old | New | Speedup | NumPy | NPY/NS |
|---|---|---:|---:|---:|---:|---:|
| argmax | uint8, flat | 15.66 | 0.34 | 45.77× | 26.02 | 76.04 |
| argmin | int16, flat | 36.15 | 0.53 | 68.85× | 31.43 | 59.86 |
| argmax | float32, axis 1 | 143.25 | 143.78 | 1.00× | 117.42 | 0.82 |
| argmin | float64, flat | 209.60 | 147.27 | 1.42× | 192.92 | 1.31 |
| argmin | complex128, axis 1 | 2043.80 | 1401.03 | 1.46× | 1508.10 | 1.08 |
| exp | uint8 | 29344.10 | 307.57 | 95.41× | 18483.50 | 60.10 |
| sin | int16 | 12020.30 | 429.35 | 28.00× | 1981.30 | 4.61 |
| sin | int32, bounded | 10701.20 | 593.73 | 18.02× | 11320.00 | 19.07 |
| sin | int32, full range | 20304.90 | 18744.60 | 1.08× | 18322.40 | 0.98 |
| exp | float64, random | 4224.70 | 4489.00 | 0.94× | 4155.80 | 0.93 |
| exp | float64, 64 copies | 4450.00 | 1145.47 | 3.88× | 4381.30 | 3.82 |
| sin | complex128, 64 copies | 25695.30 | 2949.20 | 8.71× | 28550.40 | 9.68 |

## Repeat counts above two

The [allocation decision](../../src/NumSharp.Core/Backends/Unmanaged/UnmanagedStorage.ItemSelection.cs)
uses a pooled, uninitialized result for uniform counts of two or more with a nonempty output
below 64 MiB. This covers scalar and singleton count inputs, including along an axis. An axis
chunk holds all trailing dimensions. An array of separate counts keeps the original per-index loop even if all counts are equal.

For counts of at least three, [TryRepeatShortRuns](../../src/NumSharp.Core/Backends/Kernels/Direct/DirectILKernelGenerator.Repeat.cs)
uses AVX2 when there are at least 512 input bytes, the chunk is 1, 2, 4 or 8 bytes wide, and
one repeated chunk occupies less than 32 bytes. The mask maps each of the output bytes back
to the original 16-byte input group. Count three uses one 256-bit and one 128-bit store.
Larger runs can already fill a vector using the existing broadcast kernel. They benefit from
pooling. The selected kernel always writes every byte. Strings with references still go through
`NDVStringMove.Gather`.

| Count | .NET 8 median | .NET 8 range | .NET 10 median | .NET 10 range |
|---:|---:|---:|---:|---:|
| 3 | 9.63× | 3.90–16.94× | 8.94× | 3.35–15.77× |
| 4 | 16.81× | 7.44–25.90× | 14.10× | 8.20–23.52× |
| 5 | 14.91× | 6.32–24.71× | 12.35× | 7.48–22.46× |
| 8 | 10.15× | 7.97–25.07× | 12.45× | 8.38–23.66× |
| 17 | 9.17× | 6.21–23.42× | 9.98× | 7.74–21.19× |
| 64 | 9.66× | 9.03–10.69× | 9.84× | 8.80–11.31× |
| 129 | 9.87× | 7.78–11.18× | 9.69× | 6.61–11.69× |

Count three uses 1,048,576 inputs. The other counts use up to 65,536 inputs, capped at
16 MiB of output. Every numeric dtype gained at each count shown. Repeating the final axis at count
three gave medians of 9.66× on .NET 8 and 8.48× on .NET 10. On .NET 10 the flat int32 call
fell from 3,254.5 to 474.6 µs and float64 from 6,467.8 to 1,752.7 µs. Their NumPy/NumSharp
ratios were 30.07 and 8.02. Fixed byte and Unicode strings gained 2.19–14.93× at 65,536
values. Variable-width strings gained 1.73× at 4,096 values.

The four-copy complex128 cases use 1,048,575, 1,048,576 and 1,048,577 values. At one
element below the 64 MiB output boundary the gain was 4.57× on .NET 8 and 4.19× on .NET 10.
At and above the cutoff the allocation and kernel stay on the previous route, measuring
0.98–1.01×. No large-allocation speedup is claimed.

A separate allocation check on .NET 10 compared `3c547bc8` with `0d1672d0`, measuring
seven warmed count-three calls per numeric dtype at 1,048,576 values. Native buffer pool
hits rose from 0/105 to 105/105. The tradeoff was 32 extra managed bytes per call. The
median calling-thread allocation for each dtype rose from 1,136 to 1,168 bytes. These
figures exclude the native result buffer.

## Argmax and argmin

[ArgBlockExtreme](../../src/NumSharp.Core/Backends/Kernels/Direct/DirectILKernelGenerator.Reduction.Arg.cs)
uses four independent vector accumulators per block. It keeps the first winning block and
searches only that block for the first matching lane. Integer extrema can terminate early.
For byte inputs an initial search of up to 1,024 values often finds the representable limit.
Random inputs drawn from the full integer domain therefore give particularly large gains.
The result is data dependent. Float32 and float64 check each group for the first NaN before
using native min/max. Numeric equality makes opposite signed zeros tie.

The AVX2 minimum lengths are 512 for 8- and 16-bit integers, 4,096 for 32-bit integers
and float32/64, and 16,384 for 64-bit integers. An earlier trial lost time on short rows.
The 1,024-element rows for those wider types keep the previous kernels. Boolean and float16
also keep their previous kernels.

The [additional checks](arg-math-controls.csv) used four processes per runtime. Each
compared both builds on the same inputs, alternating which build loaded first across
processes. Median speedups across six row controls per runtime ranged from 0.97× to 1.06×.
In the full-scan input below, uint8 row
argmin measured 0.87× on .NET 10. If the first 1,024 values lack the representable limit,
the general block scan reads that prefix again.

An input cycling through 1 to 113 never reaches the representable limit for uint8 or
int16 in either direction. The medians below show the cost of a complete scan.

| Runtime | Input | Argmax rows | Argmin rows | Argmax flat | Argmin flat |
|---|---|---:|---:|---:|---:|
| 8 | uint8 | 1.21× | 1.31× | 1.07× | 1.32× |
| 8 | int16 | 1.44× | 1.37× | 1.09× | 1.18× |
| 10 | uint8 | 1.04× | 0.87× | 1.00× | 1.11× |
| 10 | int16 | 1.37× | 1.44× | 1.14× | 1.12× |

[Complex and Decimal](../../src/NumSharp.Core/Backends/Kernels/Direct/DirectILKernelGenerator.Reduction.Axis.Arg.cs)
share their dense scans between flat and axis reductions. The complex scan can skip four
values whose real parts strictly lose when none of the imaginary parts is NaN. Ties use real
then imaginary order. The Decimal scan checks the CLR word layout and verifies common sign,
scale and high 64 bits of the significand while reducing unsigned low words. A mismatch
returns to full decimal comparison. The timed Decimal inputs are nonnegative 32-bit integers.

## Exp and sin

[DenseUnaryLookup](../../src/NumSharp.Core/Backends/Kernels/DenseUnaryLookup.cs) acts on a fresh
contiguous output after the ufunc resolves its dtype. Warm tables and run detection start at 4,096 elements.
Masks, supplied outputs and strided inputs retain their original execution paths.

- Boolean, uint8 and int8 share a 384-element Half table per operation, built
  from 65,536 elements. Int16 and UInt16
  use separate 65,536-element tables of float32 results from `NDFloatMath`. Char uses
  UInt16. A cold 16-bit table builds only from 262,144 inputs. For exp, float32
  rounds to +0 at −104 and below and to infinity from 89 onwards. Only the intervening
  193 integers need a function evaluation in the signed table, or 89 in the unsigned table.
  Float16 keeps its prior table.
- Int32 through UInt64 use a float64 table from −1,024 through 1,023, built from
  524,288 inputs. Exp rounds to zero
  or infinity beyond the endpoints. Sin hands the entire call to the original kernel on
  an out-of-range value. The main sample uses integers in [−512, 512) for signed inputs
  and [0, 512) for unsigned inputs. On full-range random 32/64-bit integers, median exp
  gains were 5.17× and 5.46× on .NET 8 and .NET 10. Sin measured 0.99× and 1.05×.
- The float32, float64, Decimal and complex128 route reads consecutive identical bit patterns.
  It computes once per run of at least 16, fills the copies and switches to the ordinary kernel
  on an irregular suffix. Dense random values remain close to the prior speed. In a separate
  64-copy input on .NET 10, exp gained 2.51×, 3.88×, 7.88× and 6.97× respectively.
  Sin gained 3.60×, 3.90×, 4.03× and 8.71×.

### First table construction

On `425140d4`, a cold int32 exp lookup on 4,096 inputs measured 0.06× on .NET 8
and 0.04× on .NET 10. After raising the construction thresholds and limiting 16-bit exp
calculation to its finite band, every measured median at the new cutoffs exceeded 1×.
The initial 4,096-element int32 exp call measured 1.09× and 0.90× after tuning.
At that smaller size the first uint8 exp call still cost more (0.52× and 0.64×)
despite using the original math loop. That case includes one-time dispatch setup.
These figures describe first use. The main table excludes warm-up.

The [additional measurements](arg-math-controls.csv) use four fresh processes per runtime
and input size. Eight 1,024-element calls prime each ordinary loop before the first timed
lookup. Each pair reverses which build runs first. The table reports the median
of those four paired ratios. Cold timings include runtime compilation and can vary with
the machine's load.

| Runtime | Input | Cold cutoff | Exp at cutoff | Sin at cutoff | Exp at 1,048,576 | Sin at 1,048,576 |
|---|---|---:|---:|---:|---:|---:|
| 8 | uint8 | 65,536 | 1.46× | 10.61× | 12.54× | 54.32× |
| 8 | int16 | 262,144 | 1.13× | 1.69× | 3.13× | 5.14× |
| 8 | uint16 | 262,144 | 3.42× | 5.66× | 1.82× | 8.70× |
| 8 | int32 | 524,288 | 1.32× | 10.31× | 1.93× | 8.83× |
| 10 | uint8 | 65,536 | 2.24× | 10.73× | 17.21× | 42.25× |
| 10 | int16 | 262,144 | 1.14× | 1.24× | 2.52× | 4.55× |
| 10 | uint16 | 262,144 | 2.68× | 6.07× | 2.51× | 12.03× |
| 10 | int32 | 524,288 | 1.05× | 10.09× | 1.84× | 9.90× |

## Parity and safety

The [repeat oracle](../../test/NumSharp.Tests.Oracle/Fuzz/RepeatTwoOracleTests.cs)
checks 15 counts from 3 to 129 across five storage widths. The
[dtype oracle](../../test/NumSharp.Tests.Oracle/Fuzz/DenseArgMathOracleTests.cs)
checks all 15 reduction input types, the complete 8- and 16-bit integer domains,
and the small wide-integer domains. Both NumPy 2.5.4 and 2.4.2 generated identical
reference data for the 263 benchmark cases. Char uses NumPy uint16. For Decimal, the
repeat reference uses raw 16-byte copies, reductions use exactly representable integers,
and the unary probe checks the CLR decimal-to-double math and cast back independently.
The CSV omits NumPy timing for Decimal.

The arg and math probe requires exact result bytes between the two builds. For complex128 sine
on Windows, 456,635 of 1,048,576 random outputs already differed from NumPy in the
baseline. The maximum difference was three units in the last place (ULP) per component. The probe checks the
[existing tolerance](../../test/NumSharp.Tests.Oracle/Fuzz/MisalignedRegistry.cs)
and sign for these finite inputs and exact agreement between the old and new engine.
All other NumPy-backed cases checked the exact digest. StringDType compares encoded
logical values because the raw cells hold process-local references.

[Unit tests for the kernels](../../test/NumSharp.Tests/Math/DenseArgMathTests.cs) cover late
NaNs in both complex components, signed-zero ties, offset slices, exact and mixed Decimal
representations and an irregular suffix after repeated values. The
[repeat tests](../../test/NumSharp.Tests/Manipulation/RepeatTwoTests.cs) end each offset
input at the last byte of the buffer across shuffle and broadcast boundaries.
An independent comparison checked S3, S4, U3, U4 and StringDType for count five, flat and
row extrema, and rejection of exp and sin. The result was readable after disposing the source.

- The combined Release build at `0d1672d0` passed 24,401 CI-filtered unit tests on .NET 8
  and 24,407 on .NET 10, with nine skips per framework. Both runtimes passed all 249
  `FuzzMatrix` tests, including the ten-seed `RandomApiSoak` and the new dtype and repeat
  tests.
- With guard pages, 95 selected unit tests and seven selected oracle tests passed on each
  runtime. With AVX2 disabled, then all hardware intrinsics disabled, the 13 focused unit
  tests and five oracle tests passed on each runtime in both modes.
- The JIT output on both runtimes included `vbroadcasti128` and `vpshufb` in the
  repeat loops, `vptest` and `vpmaxud` for Decimal, and `vminpd` for float64.
- After merging the independent unique changes at `c5bbcf19`, the combined build
  (`63b735a3`) passed 102 selected unit tests and eight selected oracle tests per
  framework under guard pages. The repeat, reduction and unary kernels were unchanged.

## Reproduce

Build separate Release DLLs for `3c547bc8` (before), `3be3636e` (repeat) and `0d1672d0`
(arg and unary). The comparison loads the two assemblies for each benchmark into separate load contexts in
one process. Run from the integrated checkout with the three absolute DLL paths in
`$before`, `$repeat` and `$math`, and a Python installation with NumPy 2.5.4.

```powershell
$env:NS_PROBE_AFFINITY = '0x14'
$env:DOTNET_TC_CallCountingDelayMs = '0'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$p = 'benchmark/nditer/probes'
$r = Join-Path $env:TEMP 'repeat-many'
$m = Join-Path $env:TEMP 'arg-math-dtypes'
python "$p/numpy_twins.py" repeat_many $r > repeat-numpy.tsv
python "$p/numpy_twins.py" arg_math_dtypes $m > math-numpy.tsv
dotnet run -c Release --no-cache "$p/repeat_two_probe.cs" -- $r $before $repeat
dotnet run -c Release "$p/repeat_two_probe.cs" -- $r $before $repeat --reverse
dotnet run -c Release --no-cache "$p/half_arg_math_probe.cs" -- $m $before $math
dotnet run -c Release "$p/half_arg_math_probe.cs" -- $m $before $math --reverse
```

The [repeat probe](../../benchmark/nditer/probes/repeat_two_probe.cs) alternates ten warmed
batches and the [arg and math probe](../../benchmark/nditer/probes/half_arg_math_probe.cs)
alternates twelve. Each case validates results before timing. The second pass reverses
the case and load order. The ratio uses the best old and new times across both passes.
For .NET 8, compile the same probes without their two file-based directives in a net8.0
console project with implicit usings and a NumSharp.dll reference. Both runtimes and the
NumPy twin used the same two P-cores on a Windows x64 i9-13900K, at above-normal process
priority. Host load varied. The ARM64 paths were not measured.
