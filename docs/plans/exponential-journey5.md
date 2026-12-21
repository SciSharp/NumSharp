# Exponential performance on journey5

**The ranked group exceeded 1× on both hosts and both runtimes.** The three functions are `exp`, `exp2` and `expm1`. The final worker2 ranking reached 1.164× on .NET 8 and 1.142× on .NET 10. NumSharp won 13 and 12 of the 25 cases respectively. The largest original time loss was 10M float64 `expm1`. The worst ratio was the 100K float32 `expm1` call at 0.086×.

| Stage | Status |
| --- | --- |
| Baseline | Complete. Froze the [original survey](journey5-refresh-15-screen.csv) population and the `0b441f28` engine. |
| Implementation | Complete in `perf/exponential-journey5`. Tested the final implementation at `63982fd0`. |
| Proof | Complete. [6,660 cases](exponential-journey5-cases.csv), [managed timings](exponential-journey5-managed.csv), [independent replay](exponential-journey5-replay.csv), [oracle verdicts](exponential-journey5-oracle.csv) and [commands](../../benchmark/layout/groups/README.md#exponential-group-replay). |
| Follow up | Investigate the remaining float32 throughput gaps and the existing complex and subnormal differences. |

## Reconstructing the original 0.371× group

The following scores are historical. The paired measurements below them use fresh runs of both engines.

| Ranked operation | Cases | Local NPY/NS | Worker2 NPY/NS | Largest worker2 time gap |
| --- | ---: | ---: | ---: | --- |
| exp | 8 | 1.767× | 0.454× | float64 10M, 73.39 ms |
| exp2 | 9 | 1.743× | 0.380× | float64 10M, 73.83 ms |
| expm1 | 8 | 1.425× | 0.298× | float64 10M, 89.17 ms |
| total | 25 | 1.637× | 0.371× | float64 10M, 89.17 ms |

## Fresh paired measurements

NPY/NS divides NumPy time by NumSharp time, so a score above 1× favors NumSharp. Speedup divides the previous NumSharp time by the updated one. The ranked columns use exactly the original 25 cases. The all-case columns include all 36. Each member below uses its ranked cases.

| Host and runtime | Ranked before | Ranked after | Speedup | All 36 before | All 36 after |
| --- | ---: | ---: | ---: | ---: | ---: |
| local .NET 8 | 2.147× | 2.767× | 1.289× | 4.192× | 5.021× |
| local .NET 10 | 2.271× | 2.865× | 1.262× | 4.410× | 5.202× |
| worker2 .NET 8 | 0.480× | 1.164× | 2.426× | 0.641× | 1.216× |
| worker2 .NET 10 | 0.494× | 1.142× | 2.312× | 0.660× | 1.213× |

| Member | Local 8 | Local 10 | Worker2 8 | Worker2 10 |
| --- | ---: | ---: | ---: | ---: |
| exp | 2.134× → 2.706× | 2.180× → 2.798× | 0.578× → 1.450× | 0.527× → 1.408× |
| exp2 | 2.594× → 3.200× | 2.542× → 3.163× | 0.517× → 1.172× | 0.519× → 1.164× |
| expm1 | 1.788× → 2.447× | 2.114× → 2.658× | 0.370× → 0.928× | 0.440× → 0.909× |

### What if every case runs once?

The survey weights each operation equally. A different way to measure the group is to sum the 25 best per-case times, which gives 10M cases most of the elapsed time. These are sums of independent measurements. The last column counts cases where NumSharp beat NumPy after the change.

| Host and runtime | Before ms | After ms | NumPy ms | Speedup | NPY/NS | Faster cases |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| local .NET 8 | 217.97 | 161.12 | 320.64 | 1.35× | 1.99× | 19/25 |
| local .NET 10 | 190.20 | 142.61 | 314.03 | 1.33× | 2.20× | 22/25 |
| worker2 .NET 8 | 561.90 | 156.35 | 210.25 | 3.59× | 1.34× | 13/25 |
| worker2 .NET 10 | 522.58 | 160.04 | 206.81 | 3.27× | 1.29× | 12/25 |

### Where the time went

| Worker2 .NET | Function | Input | Size | Before ms | After ms | NumPy ms | Speedup | NPY/NS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | exp | float32 | 100K | 0.113 | 0.072 | 0.073 | 1.57× | 1.02× |
| 8 | exp | float32 | 10M | 11.498 | 9.138 | 12.502 | 1.26× | 1.37× |
| 8 | exp | float64 | 10M | 100.988 | 19.821 | 25.299 | 5.10× | 1.28× |
| 8 | exp2 | float32 | 100K | 0.172 | 0.080 | 0.039 | 2.15× | 0.49× |
| 8 | exp2 | float32 | 10M | 17.106 | 8.829 | 9.765 | 1.94× | 1.11× |
| 8 | exp2 | float64 | 10M | 95.080 | 20.250 | 23.991 | 4.70× | 1.18× |
| 8 | expm1 | float32 | 100K | 0.842 | 0.290 | 0.051 | 2.90× | 0.18× |
| 8 | expm1 | float32 | 10M | 84.369 | 29.956 | 10.718 | 2.82× | 0.36× |
| 8 | expm1 | float64 | 10M | 125.194 | 37.499 | 34.172 | 3.34× | 0.91× |
| 10 | exp | float32 | 100K | 0.136 | 0.088 | 0.074 | 1.55× | 0.85× |
| 10 | exp | float32 | 10M | 13.823 | 10.734 | 12.432 | 1.29× | 1.16× |
| 10 | exp | float64 | 10M | 96.400 | 18.382 | 25.060 | 5.24× | 1.36× |
| 10 | exp2 | float32 | 100K | 0.184 | 0.086 | 0.039 | 2.14× | 0.46× |
| 10 | exp2 | float32 | 10M | 18.396 | 9.400 | 9.822 | 1.96× | 1.04× |
| 10 | exp2 | float64 | 10M | 92.310 | 20.362 | 24.007 | 4.53× | 1.18× |
| 10 | expm1 | float32 | 100K | 0.543 | 0.307 | 0.052 | 1.77× | 0.17× |
| 10 | expm1 | float32 | 10M | 53.229 | 31.917 | 10.947 | 1.67× | 0.34× |
| 10 | expm1 | float64 | 10M | 118.675 | 38.246 | 34.237 | 3.10× | 0.90× |

On worker2 the remaining gap is concentrated in `expm1`. At 10M float32 values on .NET 10 it improved from 53.23 to 31.92 ms, while NumPy took 10.95 ms. The 10M float64 call improved from 118.67 to 38.25 ms compared with 34.24 ms for NumPy. The other two operations individually beat NumPy in both worker2 rankings.

### Independent .NET 10 replay

The original benchmark programs repeated the 25 ranked workloads with both orders. All compared results matched the previous engine. The [independent timings](exponential-journey5-replay.csv) have different per-call overhead from the layout probe.

| Host | Before | After | Gain | Forward | Reverse | Median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| local | 2.263× | 2.828× | 1.250× | 1.679× | 1.252× | 1.509× |
| worker2 | 0.493× | 1.150× | 2.332× | 3.058× | 2.301× | 2.787× |

## Implementation

The [default engine](../../src/NumSharp.Core/Backends/Default/Math/DefaultEngine.UnaryOp.cs) still runs each call on one thread. The new loops require AVX2 and FMA. They work only on fresh outputs. Broadcast, masked and supplied-output calls keep their existing handling. For eligible strided views the engine gathers a bounded tile from a one- or two-dimensional view. It checks a sample of logical positions to decide whether to try the vector path. Every lane still has its own range checks.

- [Double precision](../../src/NumSharp.Core/Utilities/NDFloatMath.Exp2Double.cs) reuses the 128-entry table and split reduction behind `cosh`. The general scale uses the full signed exponent. For `exp2` it preserves the low product of x with ln(2) before the final reduction to match the host's `pow(2, x)`. The fused rounding of the table index matters at bin midpoints. Windows keeps the existing double-precision arithmetic, including the previous guarded `exp2` loop. A faster prototype produced different Windows result bits.
- [Float32 exp and exp2](../../src/NumSharp.Core/Utilities/NDFloatMath.Simd.cs) use the existing NumPy-compatible polynomials in explicit AVX-512 loops where available. For ordinary `exp2` inputs the nearest integer is subtracted before widening. Overflow, underflow and nonfinite inputs retain the previous scaling and rounding.
- [Expm1](../../src/NumSharp.Core/Backends/Kernels/Exponentials.cs) uses the same small-argument rational expression as the scalar engine. It preserves tiny inputs and signed zero. Outside the central band it rounds the exponential before subtracting one. Linux x64 uses a host-checked float32 reduction with 32 centers. On AVX-512 those centers are selected from registers. Windows uses a bounded float32 interval and repairs values near a rounding midpoint with the original routine. The double-precision vector paths require a Linux x64 scalar-library check. Startup checks and finite test campaigns cannot prove every possible host library or binary64 input.
- [Integer promotion](../../src/NumSharp.Core/Backends/Kernels/DenseUnaryLookup.cs) uses checked or saturated lookup. For `exp2`, −1024 and +1023 are both finite nonzero powers. The expanded double-output table reaches past −1075 and +1024. The float-output table similarly covers −150 and +128. Strided inputs try a direct lookup and retry only on a miss. The first prototype clamped even values that already fit, which slowed small-integer views.
- Large, completely overwritten binary64 results use the existing one-slot buffer cache shared with logarithms. This helps 10M float64 and promoted int32 calls. Reuse depends on disposal, the memory cap and the guard-page setting. The regular benchmarks measure warm reuse. Float16, Boolean and byte lookup, Decimal and complex128 retain their previous arithmetic.

## All dtypes and views

These tables show **previous NumSharp time divided by updated NumSharp time**. Each cell is a geometric mean. The dtype table combines the three functions over 33 × 317 elements in 13 layouts. Char uses UInt16 as its NumPy counterpart. Decimal has 12 layouts because the unaligned raw-byte fixture cannot represent it. Decimal and complex128 use [direct managed comparisons](exponential-journey5-managed.csv) so existing differences against NumPy cannot contribute a spurious NumPy speedup.

| Input | Local 8 | Local 10 | Worker2 8 | Worker2 10 |
| --- | ---: | ---: | ---: | ---: |
| bool | 1.00× | 1.00× | 1.00× | 1.00× |
| int8 | 1.01× | 1.00× | 1.00× | 1.00× |
| uint8 | 1.00× | 1.00× | 1.00× | 1.00× |
| int16 | 1.67× | 1.69× | 1.97× | 1.89× |
| uint16 | 1.67× | 1.65× | 1.90× | 2.03× |
| int32 | 1.16× | 1.16× | 1.23× | 1.29× |
| uint32 | 1.17× | 1.17× | 1.26× | 1.25× |
| int64 | 1.04× | 1.05× | 1.24× | 1.26× |
| uint64 | 1.07× | 1.09× | 1.51× | 1.40× |
| float16 | 1.00× | 1.00× | 0.98× | 0.98× |
| float32 | 1.23× | 1.17× | 1.74× | 1.57× |
| float64 | 0.99× | 0.99× | 2.35× | 2.28× |
| complex128 | 1.00× | 1.00× | 1.00× | 1.00× |
| char | 1.67× | 1.65× | 1.89× | 2.02× |
| decimal | 1.00× | 1.00× | 1.00× | 1.00× |

### Large views

Each cell combines the three operations and both float widths at 389 × 257 elements. `T` is a transpose. `align-off` clears the alignment flag. `unaligned` physically offsets the input by one byte. The row, column and scalar broadcasts are read-only zero-stride views.

| Layout | Local 8 | Local 10 | Worker2 8 | Worker2 10 |
| --- | ---: | ---: | ---: | ---: |
| C | 1.07× | 1.01× | 2.65× | 2.43× |
| F | 1.06× | 1.01× | 2.61× | 2.37× |
| T | 1.06× | 1.01× | 2.57× | 2.35× |
| offset | 1.11× | 1.11× | 2.37× | 2.19× |
| step | 1.17× | 1.14× | 2.43× | 2.21× |
| reverse | 1.11× | 1.07× | 2.25× | 2.00× |
| outer-reverse | 1.13× | 1.11× | 2.33× | 2.20× |
| readonly | 1.07× | 1.02× | 2.62× | 2.39× |
| align-off | 1.06× | 0.99× | 2.65× | 2.41× |
| unaligned | 1.06× | 1.01× | 2.34× | 2.19× |
| row | 1.01× | 1.00× | 1.00× | 1.00× |
| column | 1.00× | 0.98× | 1.01× | 1.00× |
| scalar-broadcast | 0.98× | 1.00× | 1.01× | 1.01× |

### Edge cases

These geometric means use only the comparable, timed rows in each profile. The [case ledger](exponential-journey5-cases.csv) also includes correctness-only inputs such as scalars, size-zero arrays, singleton dimensions, high ranks, reversed views and tails on both sides of a vector boundary.

| Profile | Local 8 | Local 10 | Worker2 8 | Worker2 10 |
| --- | ---: | ---: | ---: | ---: |
| Sparse exceptions | 1.03× | 1.01× | 2.22× | 2.00× |
| First, middle or last exception | 1.03× | 1.01× | 2.25× | 2.04× |
| Subnormal and tiny | 1.31× | 1.30× | 3.87× | 4.02× |
| Wide exponent ranges | 0.99× | 1.00× | 1.01× | 1.01× |
| Central interval | 1.23× | 1.23× | 2.80× | 2.83× |
| Band boundaries | 1.01× | 1.00× | 2.76× | 2.74× |
| Powers and cutoffs | 1.03× | 1.02× | 1.58× | 1.52× |
| Half negative | 1.02× | 1.01× | 2.13× | 1.97× |
| Uniform from 0 to 1 | 1.01× | 0.99× | 1.85× | 1.77× |
| Negative inputs | 1.02× | 1.00× | 2.08× | 1.89× |
| Random bits | 1.00× | 1.02× | 1.03× | 1.05× |
| Specials and payloads | 1.01× | 1.00× | 1.50× | 1.44× |
| Dense and offset tails | 1.09× | 1.05× | 2.01× | 1.88× |
| Full integer range | 3.96× | 3.93× | 3.10× | 3.05× |
| Early or late lookup miss | 2.26× | 2.30× | 3.09× | 3.08× |
| Integer extremes | 5.47× | 4.93× | 5.76× | 5.55× |

### Rechecking the integer views

The first implementation clamped every integer view index. The final one checks the usual range first. Each column compares with the unmodified baseline. The selection covers 16-, 32- and 64-bit integers and Char for offset, stepped, reversed and outer-reversed views, using only cases with complete paired timings. Full-width inputs are reported separately.

| Host and runtime | Cases | Initial gain | Final gain | Final median |
| --- | ---: | ---: | ---: | ---: |
| local .NET 8 | 84 | 0.668× | 0.995× | 0.995× |
| local .NET 10 | 84 | 0.567× | 0.995× | 0.994× |
| worker2 .NET 8 | 84 | 0.423× | 1.004× | 1.005× |
| worker2 .NET 10 | 84 | 0.630× | 0.999× | 0.998× |

With all hardware intrinsics disabled, a variable integer table bound cost about one third of throughput for 100K int32 inputs on Windows. The final version keeps a constant bound in that configuration. We also removed an intermediate implementation that evaluated the small-argument rational function on every mixed AVX-512 vector. The final loops repair individual exceptions and use the previous guarded double exp2 reduction when many values span a wide exponent range.

### CPU and timing controls

These geometric means compare all comparable sweep cases, isolated repeats, the same engine pair with AVX-512 or all intrinsics disabled, and two copies of the baseline. The baseline self-comparison measures variability.

| Host and runtime | Whole sweep | Isolated | AVX-512 off | Intrinsics off | Baseline vs itself |
| --- | ---: | ---: | ---: | ---: | ---: |
| local .NET 8 | 1.27× | 1.31× | — | 0.99× | 1.00× |
| local .NET 10 | 1.26× | 1.29× | — | 1.00× | 1.00× |
| worker2 .NET 8 | 1.75× | 2.85× | 2.36× | 0.97× | 0.99× |
| worker2 .NET 10 | 1.71× | 2.70× | 2.26× | 1.00× | 1.01× |

### Repeatability

A slowdown was flagged if the best time ratio, each order separately and the median were all below 0.95×. Every such case from the main comparison was selected for a separate run. This is a screen for possible regressions. It does not establish statistical significance.

| Host and runtime | Sweep timings | Isolated replacements | Flagged | Repeated |
| --- | ---: | ---: | ---: | ---: |
| local .NET 8 | 1074 | 0 | 2 | 0 |
| local .NET 10 | 1074 | 0 | 7 | 0 |
| worker2 .NET 8 | 1068 | 17 | 2 | 1 |
| worker2 .NET 10 | 1068 | 16 | 2 | 1 |

| Host and runtime | ID | Operation | Input | State | Repeat | Baseline vs itself |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| worker2 8 | 1065 | exp2 | float64 | wide step | 0.917× | 0.998× |
| worker2 10 | 1065 | exp2 | float64 | wide step | 0.906× | 0.997× |

The repeated slowdowns remain visible in the ledger. The group score includes every original ranked workload regardless of the direction of its change.

The persistent default slowdown is the float64 stepped `exp2` case over values between −1100 and +1100. It improved over the first trial, but the old wide-range path is still faster. The second forced scalar-only comparison on worker2 .NET 8 measured 0.863× for Int16 `exp` and `exp2` (IDs 99 and 642). Their baseline self-comparisons were 0.999× and 1.001×. With normal dispatch the two cases measured 5.34× and 5.42×. The ledger keeps these forced repeats in `control2_` and `null2_`.

## Numerical checks

All 6,660 cases kept the original engine’s result bytes, dtype, shape, flags and strides on the same machine. Each host and runtime checked 1,665 distinct inputs. All original and synthetic input hashes agreed across hosts. Meaningful output strides and flags matched NumPy after accounting for element widths. The Windows checks against NumPy 2.4.2 and 2.5.4 had identical verdicts.

The independent NumPy check distinguishes byte matches from results within four ULP. It also checks signed zeros and nonfinite classifications. The maximum finite ULP below covers the 1,545 real-valued cases per host and runtime, excluding complex128 and the Decimal proxy.

| Host and runtime | Exact | Within tolerance | Value mismatch | Zero mismatch | Nonfinite mismatch | Max real ULP | Real NaN sign or payload changes vs NumPy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| local .NET 8 | 1274 | 338 | 53 | 0 | 0 | 3 | 4527 |
| local .NET 10 | 1274 | 338 | 53 | 0 | 0 | 3 | 4527 |
| worker2 .NET 8 | 943 | 658 | 52 | 6 | 6 | 2 | 6018 |
| worker2 .NET 10 | 943 | 658 | 52 | 6 | 6 | 2 | 6018 |

- On each host 39 Decimal cases differed from the NumPy float64 proxy. The previous and revised engines agreed on the raw Decimal bytes.
- Complex128 `expm1` had 14 pre-existing value differences per local runtime and 13 on worker2. The six worker2 complex `exp` and `exp2` special-input cases also had nonfinite differences.
- Six worker2 float32 `exp2` cases at underflow differ from NumPy in zero versus subnormal results. The representative difference is NumPy zero versus the smallest positive float32 in both NumSharp versions. Mismatching cases are excluded from NumPy timings. The real NaN column counts element-level sign and payload differences, which may overlap.

### Stress tests and release gates

The direct kernels matched the original scalar bits on 25,165,824 float32 inputs each for `exp` and `exp2` and 117,440,512 for `expm1` per mode. The latter includes every binary32 magnitude in [0.25, 16) with both signs. Worker2 also verified 33,554,432 double inputs per operation, including adjacent reduction bins, underflow, overflow and random bits. Both runtimes ran default dispatch on both machines and AVX-512 off on worker2. Disassembly confirmed the vector widths. These are empirical checks, without a guarantee about every future math library.

| Release gate | .NET 8 | .NET 10 |
| --- | ---: | ---: |
| Local CI units | 24,669 pass, 9 skipped | 24,675 pass, 9 skipped |
| Local FuzzMatrix | 294 pass | 294 pass |
| Worker2 FuzzMatrix per mode | 260 pass, 34 skipped | 260 pass, 34 skipped |
| Local guards per mode | 90 unit and 17 oracle pass | 90 unit and 17 oracle pass |
| Worker2 guards per mode | 89 unit pass, 1 skipped, 17 oracle pass | 89 unit pass, 1 skipped, 17 oracle pass |

CI excludes OpenBugs and HighMemory. Worker2 replayed the full oracle with default dispatch, AVX off, AVX-512 off, preferred 512-bit width and hardware intrinsics off. All 292 previous verdicts matched [the prior ledger](logarithms-journey5-oracle.csv) by name in every mode. These include skips for generic Unary and BroadcastUnary_NumPy. Both [new oracle tests](../../test/NumSharp.Tests.Oracle/Fuzz/ExponentialOracleTests.cs) ran everywhere. The [unit tests](../../test/NumSharp.Tests/Math/ExponentialVectorTests.cs) cover the bin edges, masked aliases, strided buffer ends, saturation and storage lifetime. The separate focused guards also tested FMA off. One Windows log1p digest test was skipped in each worker2 guard run.

## Time by function, dtype and size

Values are milliseconds per call before and after the change. Gain compares NumSharp with its own baseline. NPY/NS compares the new implementation with NumPy. The tables include cases outside the ranking, including float16. The ledger also gives the 1K timings.

### Worker2 at 100K and 10M

| Op | Input | Size | .NET 8 ms | Gain | NPY/NS | .NET 10 ms | Gain | NPY/NS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| exp | int32 | 100K | 0.129 → 0.045 | 2.89× | 3.24× | 0.159 → 0.044 | 3.64× | 3.56× |
| exp | int32 | 10M | 45.813 → 9.847 | 4.65× | 2.83× | 48.951 → 9.896 | 4.95× | 2.72× |
| exp | float16 | 100K | 0.026 → 0.026 | 1.00× | 1.48× | 0.026 → 0.026 | 1.00× | 1.61× |
| exp | float16 | 10M | 3.118 → 3.133 | 1.00× | 1.48× | 3.173 → 3.147 | 1.01× | 1.46× |
| exp | float32 | 100K | 0.113 → 0.072 | 1.57× | 1.02× | 0.136 → 0.088 | 1.55× | 0.85× |
| exp | float32 | 10M | 11.498 → 9.138 | 1.26× | 1.37× | 13.823 → 10.734 | 1.29× | 1.16× |
| exp | float64 | 100K | 0.666 → 0.183 | 3.64× | 0.66× | 0.616 → 0.165 | 3.74× | 0.72× |
| exp | float64 | 10M | 100.988 → 19.821 | 5.10× | 1.28× | 96.400 → 18.382 | 5.24× | 1.36× |
| exp2 | int32 | 100K | 0.058 → 0.044 | 1.33× | 3.16× | 0.058 → 0.044 | 1.33× | 3.21× |
| exp2 | int32 | 10M | 39.698 → 9.861 | 4.03× | 2.71× | 39.534 → 9.906 | 3.99× | 2.72× |
| exp2 | float16 | 100K | 0.026 → 0.026 | 1.00× | 1.14× | 0.026 → 0.026 | 1.00× | 1.14× |
| exp2 | float16 | 10M | 3.282 → 3.217 | 1.02× | 1.12× | 3.248 → 3.264 | 1.00× | 1.10× |
| exp2 | float32 | 100K | 0.172 → 0.080 | 2.15× | 0.49× | 0.184 → 0.086 | 2.14× | 0.46× |
| exp2 | float32 | 10M | 17.106 → 8.829 | 1.94× | 1.11× | 18.396 → 9.400 | 1.96× | 1.04× |
| exp2 | float64 | 100K | 0.595 → 0.186 | 3.20× | 0.56× | 0.563 → 0.190 | 2.96× | 0.55× |
| exp2 | float64 | 10M | 95.080 → 20.250 | 4.70× | 1.18× | 92.310 → 20.362 | 4.53× | 1.18× |
| expm1 | int32 | 100K | 0.044 → 0.044 | 1.00× | 5.27× | 0.043 → 0.044 | 1.00× | 5.29× |
| expm1 | int32 | 10M | 38.622 → 9.870 | 3.91× | 3.89× | 38.120 → 9.892 | 3.85× | 3.59× |
| expm1 | float16 | 100K | 0.026 → 0.026 | 1.01× | 1.81× | 0.026 → 0.026 | 1.00× | 1.81× |
| expm1 | float16 | 10M | 3.112 → 3.196 | 0.97× | 1.52× | 3.140 → 3.144 | 1.00× | 1.55× |
| expm1 | float32 | 100K | 0.842 → 0.290 | 2.90× | 0.18× | 0.543 → 0.307 | 1.77× | 0.17× |
| expm1 | float32 | 10M | 84.369 → 29.956 | 2.82× | 0.36× | 53.229 → 31.917 | 1.67× | 0.34× |
| expm1 | float64 | 100K | 0.915 → 0.365 | 2.50× | 0.59× | 0.847 → 0.371 | 2.29× | 0.59× |
| expm1 | float64 | 10M | 125.194 → 37.499 | 3.34× | 0.91× | 118.675 → 38.246 | 3.10× | 0.90× |

### Local Windows at 100K and 10M

| Op | Input | Size | .NET 8 ms | Gain | NPY/NS | .NET 10 ms | Gain | NPY/NS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| exp | int32 | 100K | 0.030 → 0.016 | 1.86× | 29.79× | 0.033 → 0.016 | 2.01× | 28.26× |
| exp | int32 | 10M | 13.637 → 5.620 | 2.43× | 7.95× | 13.670 → 5.391 | 2.54× | 8.44× |
| exp | float16 | 100K | 0.012 → 0.011 | 1.01× | 38.20× | 0.011 → 0.011 | 1.01× | 38.32× |
| exp | float16 | 10M | 1.724 → 1.673 | 1.03× | 28.23× | 1.657 → 1.602 | 1.03× | 29.31× |
| exp | float32 | 100K | 0.047 → 0.046 | 1.02× | 1.27× | 0.052 → 0.051 | 1.03× | 1.13× |
| exp | float32 | 10M | 5.021 → 5.120 | 0.98× | 1.99× | 5.280 → 5.356 | 0.99× | 1.94× |
| exp | float64 | 100K | 0.342 → 0.339 | 1.01× | 0.90× | 0.285 → 0.290 | 0.98× | 1.05× |
| exp | float64 | 10M | 42.829 → 33.679 | 1.27× | 1.04× | 36.054 → 28.920 | 1.25× | 1.21× |
| exp2 | int32 | 100K | 0.026 → 0.016 | 1.58× | 23.55× | 0.025 → 0.016 | 1.59× | 23.24× |
| exp2 | int32 | 10M | 13.784 → 5.136 | 2.68× | 7.91× | 13.473 → 5.479 | 2.46× | 7.23× |
| exp2 | float16 | 100K | 0.012 → 0.012 | 1.00× | 37.84× | 0.011 → 0.011 | 1.02× | 39.69× |
| exp2 | float16 | 10M | 1.799 → 1.741 | 1.03× | 28.38× | 1.665 → 1.638 | 1.02× | 28.74× |
| exp2 | float32 | 100K | 0.068 → 0.068 | 1.00× | 2.84× | 0.073 → 0.071 | 1.02× | 2.64× |
| exp2 | float32 | 10M | 6.749 → 6.752 | 1.00× | 3.34× | 7.193 → 7.062 | 1.02× | 3.15× |
| exp2 | float64 | 100K | 0.243 → 0.245 | 0.99× | 0.95× | 0.231 → 0.230 | 1.00× | 0.94× |
| exp2 | float64 | 10M | 31.954 → 24.623 | 1.30× | 1.16× | 30.788 → 23.248 | 1.32× | 1.22× |
| expm1 | int32 | 100K | 0.017 → 0.016 | 1.05× | 30.98× | 0.016 → 0.016 | 1.00× | 31.03× |
| expm1 | int32 | 10M | 13.881 → 5.309 | 2.61× | 10.29× | 13.082 → 5.363 | 2.44× | 9.75× |
| expm1 | float16 | 100K | 0.011 → 0.012 | 1.00× | 49.36× | 0.011 → 0.011 | 0.99× | 47.81× |
| expm1 | float16 | 10M | 1.785 → 1.742 | 1.02× | 34.67× | 1.629 → 1.692 | 0.96× | 33.91× |
| expm1 | float32 | 100K | 0.348 → 0.254 | 1.37× | 1.15× | 0.260 → 0.236 | 1.10× | 1.18× |
| expm1 | float32 | 10M | 36.376 → 27.256 | 1.33× | 1.23× | 27.539 → 25.936 | 1.06× | 1.26× |
| expm1 | float64 | 100K | 0.435 → 0.447 | 0.97× | 0.91× | 0.343 → 0.342 | 1.00× | 1.10× |
| expm1 | float64 | 10M | 52.184 → 46.178 | 1.13× | 1.05× | 41.809 → 34.591 | 1.21× | 1.32× |

## Method

The [original survey](journey5-refresh-15.md) reported 1.637× locally and 0.371× on worker2. The [screen](journey5-refresh-15-screen.csv) ranked 25 of the 36 combinations of three functions, four input types and three sizes. The ranking excludes nine float16 cases, the 1K float32 natural exponential below the time floor and the 100K int32 `expm1` above the speed cutoff. The all-case columns restore every exclusion. The [calculator](../../benchmark/layout/groups/summarize_exponential.py) uses geometric means of sizes within dtypes, dtypes within operations and operations within the group.

All 36 original inputs match their recorded hashes. The [generator](../../benchmark/layout/groups/exponential.py) draws the second seeded stream of uniform values from zero to ten. The integer inputs therefore range from zero to nine. Additional cases exercise full-width values and the saturation endpoints. NumPy 2.5.4 is the study reference. Local checks also use NumPy 2.4.2.

### Timing protocol

Separate Release processes received identical inputs. The local serial runs used logical CPUs 2 and 4, then 6 and 8. Worker2 used reserved physical cores 13 and 15 in consecutive passes in CT 905. Up to four local pairs or eight worker2 jobs ran the control sweep on disjoint CPU sets. The second pass reversed process and workload order and rotated the CPU sets. Each round rotated participant order. Tiering, ReadyToRun, extra computation threads and guard pages were disabled for timing. Input generation, verification, warm-up and calibration were excluded. Result allocation and disposal were included.

The 36 original cases used nine rounds targeting 10 ms per participant per order. The 1,119 selected controls used seven rounds targeting 4 ms. The separate .NET 10 run of the original benchmark programs used seven rounds of 10 ms. Isolated and CPU controls used 11 rounds of 9 ms. Managed-only checks used nine rounds of 6 ms. Worker2 required a quiet window, then rejected a full round if any participant was flagged. The ledger requires at least three complete rounds in each order. We take the best remaining time per participant across the orders and also report the per-order and within-round median ratios.

The [case ledger](exponential-journey5-cases.csv) includes hashes, numerical verdicts, flags, strides, times in nanoseconds and clean counts. Blank times denote unselected or ineligible rows. `solo_` is an isolated repeat, `null_` compares two baseline processes and `no512_` and `scalar_` are CPU controls. `extra_` and `aa_` cover follow-up comparisons and baseline controls. A row with `isolated_replacement=1` uses the isolated result for both orders when the sweep lacked sufficient clean rounds. [Reproduction instructions](../../benchmark/layout/groups/README.md#exponential-group-replay) include the guard pass and the timing commands.

| .NET | Baseline SHA-256 | Final SHA-256 |
| --- | ---: | ---: |
| 8 | `d9d3da4bbbe30e48b008807c18d98d0362e32b982d2d58b528bab340797ee70b` | `8ef04e085233d0c048a4fd8bae4724aaf44b90500e20090ab2465b8ffd2d34ff` |
| 10 | `505086d50fd24869c9955931a0e2e6cf9881ac0b426b87669245deb356de221d` | `54e08c33f6ba96bb4971c48050fa8ce2bcbbefb20fd0bbdb4dce10b5357d6bd1` |

The baseline assemblies were built at `5012a2cb`, which has the same library tree as `0b441f28`. The final binaries are from `63982fd0`. The local archive `outputs/expgroup/journey5-63982fd0.zip` holds the engines, raw timing samples, benchmark workers, monitor data, JIT listings, stress program, NumPy results, test logs and a SHA-256 manifest. Its `done/` directory contains the final study. The root and `ready/` contain the earlier trials used to detect the integer-view, scalar-only and mixed-input regressions.
