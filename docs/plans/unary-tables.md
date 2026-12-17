# Six dense unary functions in DefaultEngine

The December 6 worker2 report put `exp2`, `cosh`, `sinh`, `log10`, `tan` and `arctan`
in positions 5–10. The slowest individual dtype in each row was float16. This follow-up
compares `journey5` at `eaa29b7b` with the optimized engine at `b4e6564e`.
[Full measurement data](unary-tables.csv) includes short calls, strided controls,
cold calls and cases with no speedup.

## Warm float16 on worker2

These are .NET 10 timings in microseconds. Five operations beat NumPy at both sizes.
`exp2` took 31.61 µs versus NumPy's 29.34 µs at 100K and 3.278 ms versus 3.130 ms
at 10M. The input ranges follow the original benchmark. The comparison uses the
current baseline and NumPy wheel, so these ratios do not replace the historical report.

| Function | Old 100K | New 100K | Speedup | NPY/NS | Old 10M | New 10M | Speedup | NPY/NS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `exp2` | 1,823.17 | 31.61 | 57.68× | 0.93× | 182,471.30 | 3,278.40 | 55.66× | 0.95× |
| `cosh` | 2,424.15 | 31.96 | 75.86× | 1.55× | 242,801.70 | 3,408.80 | 71.23× | 1.50× |
| `sinh` | 2,424.90 | 32.06 | 75.65× | 2.35× | 242,954.90 | 3,407.50 | 71.30× | 2.23× |
| `log10` | 1,519.60 | 31.15 | 48.79× | 1.35× | 152,113.10 | 3,239.50 | 46.96× | 1.33× |
| `tan` | 2,101.40 | 32.00 | 65.67× | 2.41× | 208,063.60 | 3,436.50 | 60.55× | 2.26× |
| `arctan` | 2,079.90 | 31.98 | 65.04× | 2.25× | 208,173.30 | 3,424.70 | 60.79× | 2.10× |

An intermediate scalar lookup at `ec00e2e6` achieved 31–50× at 100K and 31–49× at 10M.
An isolated comparison of scalar, unrolled, packed and AVX2 loops on worker2 showed
a further 1.5× opportunity for `exp2` and `log10`. The table above includes AVX2.

## Cold float16 calls

The ranges cover all six operations. Each entry uses the best of three runs per
implementation. The second 100K call includes table construction. At 262,144 and
10M the first call includes it.

| Host | First 100K | Second 100K | First 262,144 | First 10M |
|---|---:|---:|---:|---:|
| worker2, .NET 10 | 1.00–1.01× | 1.37–2.05× | 3.46–5.09× | 32.94–48.18× |
| Windows, .NET 8 | 0.99–1.03× | 1.09–2.25× | 2.85–5.41× | 31.87–68.32× |
| Windows, .NET 10 | 0.96–1.12× | 0.90–2.50× | 2.21–4.96× | 25.19–44.50× |

The first table in a process also pays for shared JIT work. On worker2, `exp2` as the
first builder ran at 0.46× on the second 100K call in one trial. With the order reversed,
`arctan` was the first builder and measured 0.52×. Windows .NET 10 `log10` measured
0.90× on the second 100K call even using best times. Applications making just one or
two medium calls should not expect the warm figures.

## Windows x64

The following tables give the ratio of old to new NumSharp time.

| Function | .NET 8 100K | .NET 8 10M | .NET 10 100K | .NET 10 10M |
|---|---:|---:|---:|---:|
| `exp2` | 131.73× | 88.62× | 69.44× | 55.87× |
| `cosh` | 124.29× | 90.10× | 81.22× | 60.90× |
| `sinh` | 120.62× | 78.27× | 81.90× | 69.94× |
| `log10` | 77.17× | 60.10× | 43.75× | 44.33× |
| `tan` | 116.60× | 81.35× | 73.47× | 62.79× |
| `arctan` | 133.62× | 121.04× | 89.78× | 77.84× |

For each other numeric dtype the table gives the median over six functions on
524,288 elements. The 32-bit and 64-bit integer inputs fit the lookup range.
The runs columns use groups of 64 identical values. A dash means that case was
not timed.

| Input | .NET 8 dense | .NET 8 runs | .NET 10 dense | .NET 10 runs |
|---|---:|---:|---:|---:|
| bool | 32.16× | — | 19.46× | — |
| uint8 | 86.02× | — | 98.26× | — |
| int8 | 83.34× | — | 84.79× | — |
| int16 | 29.70× | — | 29.42× | — |
| uint16 | 15.08× | — | 16.59× | — |
| Char | 15.93× | — | 16.74× | — |
| int32 | 34.61× | — | 36.17× | — |
| uint32 | 26.55× | — | 30.87× | — |
| int64 | 34.16× | — | 30.99× | — |
| uint64 | 21.34× | — | 22.39× | — |
| float32 | 1.07× | 13.22× | 1.01× | 12.81× |
| float64 | 1.05× | 13.70× | 1.03× | 12.06× |
| Decimal | 1.02× | 9.65× | 1.05× | 8.25× |
| complex128 | 0.98× | 9.02× | 0.96× | 7.19× |

No consistent speedup was established on unrelated random float32, float64,
Decimal or complex values. The largest slowdown in the warm matrix was .NET 8
complex `log10` at 0.81×. Four separate processes, alternating assembly order,
measured 0.99×, 1.17×, 0.98× and 1.06× on .NET 8, and 1.00×, 0.92×, 0.95×
and 0.90× on .NET 10. The most pronounced slowdown did not reproduce. Some
runs on .NET 10 were still slower. The original measurements remain in the CSV.

## Dispatch and costs

[The dispatcher](../../src/NumSharp.Core/Backends/Default/Math/DefaultEngine.UnaryOp.cs)
resolves dtype and output order first. The optimization applies to fresh, unmasked,
physically dense results. It respects the input offset and the output's physical order.
Supplied outputs, masks, scalars and strided iteration keep their existing paths.
Empty inputs return before lookup. The `np.atan` alias uses the same operation as `np.arctan`.

- [Float16](../../src/NumSharp.Core/Backends/Kernels/HalfUnaryLookup.cs) uses the original
  direct kernel in place on a sequence of all 65,536 encodings. The lookup index includes
  the sign of zero and all NaN bits. A shared `Lazy<T>` publishes each operation's table
  once. On AVX2, two gathers each read eight 32-bit words at 16-bit indices with
  scale two. Narrowing discards the upper word of each lane. The extra padding
  word keeps the final index 0xffff in bounds. The scalar loop handles other
  processors and the final 0–15 values. Each float16 table costs 128 KiB plus
  two bytes, or about 768 KiB for all six.
- At 262,144 elements a cold call builds the table immediately. For these six functions,
  the second dense call of at least 65,536 elements also triggers construction. This
  lets a process working only with 100K arrays benefit. In a raw-loop prototype on .NET 10,
  building a complete table for one 100K `log10` took 782 µs against 724 µs for the
  ordinary loop. Smaller calls can reuse a warm table. As before, `exp` and `sin`
  only build at the large cutoff. A positive `NS_HALF_LOOKUP_MIN` sets a single explicit
  construction threshold and disables the second-call rule.
- [Promoting integers](../../src/NumSharp.Core/Backends/Kernels/DenseUnaryLookup.cs)
  use the same domain sizes and thresholds as `exp` and `sin`. Bool, byte and sbyte
  share 384 float16 results per operation. Int16 and UInt16 have separate arrays of
  65,536 float32 results, and Char shares UInt16. The generated promoting loop runs on
  blocks of 512 raw encodings during construction. This preserves the scalar float32
  computation even for operations with a distinct vector loop.
- Int32 through UInt64 share 2,048 float64 results per operation. Any value outside
  [−1024, 1023] sends these six functions back to the ordinary kernel for the full
  output. Saturating UInt64 conversion protects the range check. Cold integer thresholds
  are 65,536, 262,144 and 524,288 respectively. Warm integer tables require 4,096 inputs.
  All tables across all domains for all six new operations retain at most 3.85 MiB of
  element storage.
- Single, Double, Decimal and Complex reuse the ordinary kernel for runs of at least
  16 bitwise-identical inputs from 4,096 elements onward. An irregular suffix switches
  back to the original loop. Ordinary random input normally misses the initial run check.
  These timings include both random and repeated inputs.

## Verification

[Unit tests](../../test/NumSharp.Tests/Math/UnaryTableTests.cs) compare the optimized paths
with the ordinary iterator, including the full small domains, offsets ending at a guard
page, Fortran order, masked reversed input, promotion, 64-bit limits, misses at the last
element and run boundaries. [Oracle tests](../../test/NumSharp.Tests.Oracle/Fuzz/UnaryTableOracleTests.cs)
pin portable float16 examples and the Windows x64 NumPy 2.5.4 digests.

On Windows x64 every managed result in 150 cases per framework matched its previous
dtype, shape, strides and bytes. Each of the 65,536 float16 encodings appeared four times
per operation. All six operations matched NumPy 2.5.4 exactly on that full domain, including
signed zeros, infinities, signaling NaNs and payloads. A separate Windows check
against NumPy 2.4.2 produced the same six digests. The integer cases also matched
NumPy exactly. Char uses UInt16 semantics. Decimal has no corresponding NumPy loop
and uses a separate CLR check. The existing finite `exp2` differences were at most one
ULP on float32 and float64. The complex fixtures differed by at most two ULP per
component. The before/after check uses exact bytes even for those cases.

### NumPy on worker2

The first dense comparison stopped in the baseline at `cosh`. NumPy 2.5.4's
`numpy/_core/src/umath/loops_half.dispatch.c.src` selects an AVX-512 SVML loop for
non-overlapping contiguous input and output on this host. The ordinary half loop
widens each value, calls the scalar float function and narrows it. NumSharp matched
that scalar result on both sides of the change. A stride-two copy of the same values
selects NumPy's scalar loop. The twin saves the two hashes separately and always
measures the original dense NumPy input for the dense comparison.

| Function | Input encodings with a different finite result in dense NumPy | Largest difference | Different NaN bits |
|---|---|---:|---:|
| `exp2` | None | 0 | 0 |
| `cosh` | 0x2800, 0xa800 | 1 ULP | 0 |
| `sinh` | None | 0 | 0 |
| `log10` | 0x33f8, 0x4224, 0x69d0 | 1 ULP | 31,744 |
| `tan` | 0x2a9a, 0xaa9a | 1 ULP | 0 |
| `arctan` | 0x48ae, 0xc8ae | 1 ULP | 0 |

Counts are per 65,536 encodings. The NaN locations agreed. The differences in the
`log10` domain are NaN encodings on negative inputs. Keeping the scalar results preserves
the baseline's bits across dense and strided inputs. The [two reference hashes](unary-tables-worker2.tsv)
make that distinction reproducible. No production result or oracle tolerance was
changed to match the vector library on one machine.

### Test runs

- The CI-filtered Release suites excluded `OpenBugs` and `HighMemory`. During the
  concurrent run, a Boolean-mask timing check failed on .NET 8 and a `nonzero`
  timing check failed on .NET 10. Both tests time operations outside this change.
  The reruns kept the original tests and thresholds and ran one framework at a time.
  .NET 8 passed 24,434 tests and .NET 10 passed 24,440. Both had nine skips and zero
  failures, including passes for the two timing checks.
- The final `FuzzMatrix` passed 255/255 on each framework with zero skips, including
  the two new tests and a ten-seed random soak with NumPy 2.5.4 Windows and Linux
  answers. The first run skipped three backend tests in the detached checkout.
  Staging the manifest-verified win-x64 OpenBLAS binary enabled the complete rerun.
- Per framework, 30 focused unit and seven focused oracle tests passed under guard pages,
  with AVX2 off, with all hardware intrinsics off, and with table building suppressed.
  With `NS_HALF_LOOKUP_MIN=1` and guard pages, six unary oracle tests also passed.
- The 150-case comparison ran again with guard pages on each framework. JIT output
  showed the zero extension, two `vpgatherdd` instructions and narrowing in the lookup
  loop. The dedicated unit test checks the last table entry in every lane and at
  lengths 1 through 33. The benchmarks on stride-two float16 views stayed on the
  iterator and measured 0.94–1.04× on Windows and 1.00× on worker2.

## How to read the measurements

The [CSV](unary-tables.csv) reports microseconds per call. Speedup divides old NumSharp
time by new NumSharp time. NPY/NS divides NumPy time by new NumSharp time, so a value
above 1 favors NumSharp. The final two columns give the range of the paired ratios across
passes. The large gains are specific to the measured data and cache state.

Both .NET versions used Release builds, separate frozen DLLs in isolated load contexts
in the same process, and the default engine with no BLAS provider. The probes use the
public APIs and dispose each result. They validate output shape, strides, dtype, reference
data and identical old/new SHA-256 before steady-state timing. Two passes reverse the
case and assembly order. Each pass alternates twelve warmed batches. The report takes
the best elapsed time per implementation. The Python twin uses identical input bytes.
Processes were pinned to logical CPUs 2 and 4 with one BLAS thread.

Windows x64 used an i9-13900K, above-normal timing priority and .NET 8 and 10. Other work
including test runs shared the machine. The focused Linux run on worker2 used a Xeon
Platinum 8269CY, .NET 10, tiered compilation and ReadyToRun off, and the existing clock
policy. It passed the host's quiet check before each run. During the two steady passes
the monitor recorded one swapped page, no memory pressure stalls and no throttling.
These are follow-up measurements. The published fixed-clock benchmark was left untouched.

Cold measurements use three fresh processes per size, reversing the order in the
middle pass. Small calls prime the ordinary public method without building any
table. The first and second calls include any construction and JIT costs incurred at
that point. Their outputs are checked after recording the time. A steady-state run
primes every float16 table before measuring. Integer and repeated-value rows warm
each operation before timing.

## Reproduction

Build `src/NumSharp.Core` in Release in separate detached worktrees for the two
commits above. Assign their absolute DLL paths for the target framework to
`$before` and `$after`. Run the [probe](../../benchmark/nditer/probes/half_arg_math_probe.cs)
and [NumPy twin](../../benchmark/nditer/probes/numpy_twins.py) from this checkout.

```powershell
$env:NS_PROBE_AFFINITY = '0x14'
$env:DOTNET_TC_CallCountingDelayMs = '0'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$p = 'benchmark/nditer/probes'
$d = Join-Path $env:TEMP 'unary-tables'
python "$p/numpy_twins.py" unary_tables $d > numpy.tsv
dotnet run -c Release --no-cache "$p/half_arg_math_probe.cs" -- $d $before $after
dotnet run -c Release "$p/half_arg_math_probe.cs" -- $d $before $after --reverse
dotnet run -c Release "$p/half_arg_math_probe.cs" -- $d $before $after --first=100000
dotnet run -c Release "$p/half_arg_math_probe.cs" -- $d $before $after --first=262144
dotnet run -c Release "$p/half_arg_math_probe.cs" -- $d $before $after --first=10000000
```

For .NET 8, build the probe without its two file-based directives as a net8.0 console
program with implicit usings and a reference to NumSharp.dll. For the focused worker2
comparison, append `half scalar-reference` to the Python command. The twin then saves
both hashes and the difference counts in `half-reference.tsv`. The timed call always uses
the original input layout. Use `--check` for validation without steady-state timing.
