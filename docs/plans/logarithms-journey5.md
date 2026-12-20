# Logarithms on journey5

**NumSharp beat NumPy on the ranked group and on the sum of per-case times on both hosts and runtimes.** The worker2 ranked score reached 1.262× on .NET 8 and 1.323× on .NET 10. NumSharp won 17 of the 34 individual worker2 cases on each runtime. The largest original time gap was worker2 float64 `log10` on 10 million elements.

| Step | Status |
| --- | --- |
| Identify | Complete. Reconstructed all 48 original workloads and kept the 34 ranked cases fixed. |
| Implement | Complete in the `perf/logarithms-journey5` worktree based on `260c1644`. Profiled the real loops, integer tables and large allocations. |
| Validate | Complete at `5012a2cb`. See [8,880 guarded results](logarithms-journey5-cases.csv), [managed checks](logarithms-journey5-managed.csv), [independent replay](logarithms-journey5-replay.csv), [oracle verdicts](logarithms-journey5-oracle.csv) and [commands](../../benchmark/layout/groups/README.md#logarithms-group-replay). |
| Follow up | Inspect the remaining worker2 `log10` costs and investigate the existing Linux complex128 `log1p` and NaN bit differences separately. |

## What was in the 0.402× group?

The historical [screen](journey5-refresh-15-screen.csv) gives each of the following operations one vote. Its largest absolute deficit was the 10M float64 `log10` call. The [follow-up on that input](journey5-refresh-15-large.csv) confirmed a gap of 108.53 ms. These are historical comparisons. The before and after tables use fresh paired timings.

| Ranked operation | Cases | Local NPY/NS | Worker2 NPY/NS | Largest worker2 time gap |
| --- | ---: | ---: | ---: | --- |
| log | 8 | 1.898× | 0.716× | float64 10M, 60.43 ms |
| log2 | 8 | 1.202× | 0.347× | float64 10M, 66.05 ms |
| log10 | 9 | 1.518× | 0.263× | float64 10M, 115.01 ms |
| log1p | 9 | 1.684× | 0.398× | float64 10M, 80.92 ms |
| total | 34 | 1.554× | 0.402× | float64 10M, 115.01 ms |

## Fresh paired measurements

NPY/NS divides NumPy time by NumSharp time, so a score above 1× favors NumSharp. Speedup divides the previous NumSharp time by the updated one. The ranked columns use exactly the original 34 cases. The all-case columns include all 48. Each member below uses its ranked cases.

| Host and runtime | Ranked before | Ranked after | Speedup | All 48 before | All 48 after |
| --- | ---: | ---: | ---: | ---: | ---: |
| local .NET 8 | 1.997× | 2.998× | 1.501× | 3.977× | 5.468× |
| local .NET 10 | 2.025× | 3.090× | 1.526× | 3.954× | 5.369× |
| worker2 .NET 8 | 0.482× | 1.262× | 2.621× | 0.652× | 1.324× |
| worker2 .NET 10 | 0.442× | 1.323× | 2.991× | 0.612× | 1.383× |

| Member | Local 8 | Local 10 | Worker2 8 | Worker2 10 |
| --- | ---: | ---: | ---: | ---: |
| log | 2.399× → 2.659× | 2.527× → 3.045× | 0.844× → 1.521× | 0.707× → 1.441× |
| log2 | 1.809× → 3.679× | 1.659× → 3.498× | 0.422× → 1.220× | 0.421× → 1.364× |
| log10 | 1.684× → 2.563× | 1.904× → 2.674× | 0.323× → 0.942× | 0.291× → 1.012× |
| log1p | 2.177× → 3.224× | 2.107× → 3.202× | 0.468× → 1.454× | 0.442× → 1.540× |

### What if every case runs once?

The survey weights each operation equally. A different way to measure the group is to sum the 34 best per-case times, which gives 10M cases most of the elapsed time. These are sums of independent measurements. The last column counts cases where NumSharp beat NumPy after the change.

| Host and runtime | Before ms | After ms | NumPy ms | Speedup | NPY/NS | Faster cases |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| local .NET 8 | 476.58 | 312.56 | 690.87 | 1.52× | 2.21× | 31/34 |
| local .NET 10 | 393.87 | 242.83 | 586.36 | 1.62× | 2.41× | 32/34 |
| worker2 .NET 8 | 808.63 | 201.74 | 311.08 | 4.01× | 1.54× | 17/34 |
| worker2 .NET 10 | 793.90 | 181.67 | 300.74 | 4.37× | 1.66× | 17/34 |

### The original bottlenecks

| Host and runtime | 10M values | Before ms | After ms | NumPy ms | Gain | NPY/NS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| worker2 .NET 8 | log10 float64 | 145.20 | 41.29 | 29.99 | 3.52× | 0.73× |
| worker2 .NET 10 | log10 float64 | 141.50 | 33.42 | 28.97 | 4.23× | 0.87× |
| worker2 .NET 8 | log10 float32 | 73.84 | 13.43 | 10.13 | 5.50× | 0.75× |
| worker2 .NET 10 | log10 float32 | 70.54 | 12.11 | 10.42 | 5.83× | 0.86× |
| local .NET 8 | log2 float32 | 48.67 | 8.29 | 43.36 | 5.87× | 5.23× |
| local .NET 10 | log2 float32 | 38.33 | 7.06 | 29.90 | 5.43× | 4.23× |

On worker2, `log10` still trails NumPy on the 10M floating-point inputs. The ranked `log10` score reached 0.942× on .NET 8 and 1.012× on .NET 10. The other three members exceeded one on both runtimes.

### Independent .NET 10 replay

The original benchmark programs ran the same 34 ranked workloads in both orders. Their overhead differs from the layout probe. Every result matched the previous engine in both orders. See the [separate replay](logarithms-journey5-replay.csv).

| Host | Before NPY/NS | After NPY/NS | Gain | Forward | Reverse | Median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| local | 2.051× | 3.028× | 1.476× | 1.892× | 1.522× | 1.759× |
| worker2 | 0.472× | 1.378× | 2.920× | 3.249× | 2.918× | 3.130× |

## Implementation

The original NumPy ufunc definitions in `generate_umath.py` and its float32 log and real math loops determine the promotion and scalar behavior. The optimized paths write into fresh outputs in the default engine. All continue to use one thread per call.

- [Float32](../../src/NumSharp.Core/Backends/Kernels/SingleLogarithm.cs) uses the existing NumPy polynomial for natural log on AVX-512. For `log2` and Linux `log1p`, it splits the exponent from the mantissa and uses a table of 16 centers. Windows `log1p` and both hosts' `log10` compute in double precision inside a bounded interval. Values near a float32 rounding midpoint or outside the interval go back to the original host math. The Windows interval is [4, 128] and Linux uses [0.5, 128]. For `log1p`, the interval applies to the rounded sum 1 + x.
- [Float64](../../src/NumSharp.Core/Backends/Kernels/DoubleLogarithm.cs) uses compensated reduction with 128 intervals for natural log and 64 for binary log. It preserves the scalar order of the low terms, the separate treatment near one and the split scaling for `log10`. In the four-lane AVX2 loop a sign-bit flip and bias let the JIT use logical shifts. On .NET 8, signed 64-bit vector shifts had spilled every lane to the stack. Both precisions preserve. the `log1p` rounding correction and return tiny inputs unchanged. [Coefficient tables and attribution](../../src/NumSharp.Core/Backends/Kernels/LogReductionData.cs) are part of the managed library.
- [Dispatch](../../src/NumSharp.Core/Backends/Kernels/Logarithms.cs) requires AVX2 and FMA and checks host rounding for the library-dependent loops. It uses explicit AVX-512 instructions where available. Float64 arithmetic stays on the existing Windows route. A prototype disagreed on 393,032 of 3,932,160 Windows float64 `log10` samples. Startup probes and numerical sweeps give empirical coverage of the tested hosts. They cannot certify every runtime, math library and input.
- [Integer lookup](../../src/NumSharp.Core/Backends/Kernels/DenseUnaryLookup.cs) gathers four promoted results at a time for 32-bit and 64-bit integer inputs. Only signed indices receive a bias in the range test. Outliers, including large unsigned values, return to the original kernel. Boolean, small integers, Char and Half keep their existing tables. Decimal and complex128 keep their existing arithmetic.
- [Unary execution](../../src/NumSharp.Core/Backends/Default/Math/DefaultEngine.UnaryOp.cs) handles dense C and Fortran buffers and gathers eligible one- and two-dimensional views. The new real loops require at least 512 elements. Gathered rows need 64 or more columns. Broadcast, masked and supplied-output cases retain their previous handling. A sample of 16 positions across the input estimates whether too many lanes will need scalar repairs. Sampling affects the choice of loop only. Each vector still checks its own values.
- [Output allocation](../../src/NumSharp.Core/Backends/NDArray.SquareMatrices.cs) reuses the existing single bounded cache slot for fully overwritten float64 results from 64 MiB up to the configured limit. This helps the 10M float64 and wide-integer calls. Live views retain ownership of the original memory. Guard pages disable reuse. The timings include allocation and disposal and describe warm reuse. Holding all previous outputs live or setting `NUMSHARP_FILL_CACHE_MB=0` changes the allocation benefit.

## All dtypes and views

These tables show **previous NumSharp time divided by updated NumSharp time**. Each cell is a geometric mean. The dtype table combines the four functions over 33 × 317 elements in 13 layouts. Char uses UInt16 as its NumPy counterpart. Decimal has 12 layouts because the unaligned raw-byte fixture cannot represent it. Decimal and complex128 use [direct managed comparisons](logarithms-journey5-managed.csv) so existing differences against NumPy cannot contribute a spurious NumPy speedup.

| Input | Local 8 | Local 10 | Worker2 8 | Worker2 10 |
| --- | ---: | ---: | ---: | ---: |
| bool | 1.02× | 0.98× | 1.00× | 1.00× |
| int8 | 1.03× | 1.04× | 1.00× | 1.00× |
| uint8 | 1.02× | 1.04× | 1.00× | 1.00× |
| int16 | 0.98× | 1.00× | 1.00× | 0.94× |
| uint16 | 1.00× | 0.99× | 1.00× | 1.00× |
| int32 | 1.15× | 1.08× | 1.10× | 1.33× |
| uint32 | 1.15× | 1.16× | 1.10× | 1.13× |
| int64 | 1.07× | 1.05× | 1.09× | 1.11× |
| uint64 | 1.23× | 1.22× | 1.65× | 1.56× |
| float16 | 1.01× | 1.05× | 1.01× | 1.01× |
| float32 | 1.74× | 1.75× | 2.58× | 2.60× |
| float64 | 1.01× | 1.00× | 2.02× | 2.35× |
| complex128 | 1.02× | 1.01× | 1.00× | 1.00× |
| char | 0.98× | 1.00× | 1.00× | 1.00× |
| decimal | 1.01× | 1.00× | 1.00× | 1.00× |

### Large views

Each cell combines the four operations and both float widths at 389 × 257 elements. `T` is a transpose. `align-off` clears the alignment flag. `unaligned` physically offsets the input by one byte. The row, column and scalar broadcasts are read-only zero-stride views.

| Layout | Local 8 | Local 10 | Worker2 8 | Worker2 10 |
| --- | ---: | ---: | ---: | ---: |
| C | 1.42× | 1.33× | 3.25× | 3.49× |
| F | 1.43× | 1.24× | 3.24× | 3.48× |
| T | 1.51× | 1.26× | 3.18× | 3.52× |
| offset | 1.26× | 1.27× | 2.99× | 3.44× |
| step | 1.15× | 1.21× | 2.58× | 2.76× |
| reverse | 1.28× | 1.18× | 2.83× | 2.96× |
| outer-reverse | 1.29× | 1.31× | 2.97× | 3.42× |
| readonly | 1.47× | 1.41× | 3.18× | 3.51× |
| align-off | 1.52× | 1.35× | 3.24× | 3.49× |
| unaligned | 1.38× | 1.34× | 3.05× | 3.29× |
| row | 1.03× | 1.06× | 0.98× | 1.01× |
| column | 0.99× | 0.96× | 1.00× | 1.02× |
| scalar-broadcast | 0.99× | 1.00× | 0.98× | 1.03× |

### Edge cases

These geometric means use only the comparable, timed rows in each profile. The [case ledger](logarithms-journey5-cases.csv) also includes correctness-only inputs such as scalars, size-zero arrays, singleton dimensions, high ranks, reversed views and tails on both sides of a vector boundary.

| Profile | Local 8 | Local 10 | Worker2 8 | Worker2 10 |
| --- | ---: | ---: | ---: | ---: |
| Sparse exceptions | 1.25× | 1.29× | 2.56× | 2.76× |
| First, middle or last exception | 1.33× | 1.32× | 2.86× | 3.08× |
| Subnormal and tiny | 1.24× | 1.27× | 1.75× | 1.67× |
| Wide exponent ranges | 1.20× | 1.18× | 2.41× | 2.60× |
| Near one | 1.19× | 1.18× | 2.62× | 2.75× |
| Near −1 | 1.00× | 1.01× | 1.02× | 1.02× |
| Powers and cutoffs | 1.21× | 1.16× | 2.37× | 2.50× |
| Half negative | 0.96× | 0.97× | 1.02× | 1.03× |
| Uniform from 0 to 1 | 1.16× | 1.16× | 2.16× | 2.29× |
| Negative inputs | 1.01× | 1.04× | 1.02× | 1.03× |
| Random bits | 1.01× | 1.02× | 1.17× | 1.17× |
| Specials and payloads | 1.16× | 1.10× | 1.65× | 1.71× |
| Dense and offset tails | 1.36× | 1.32× | 2.27× | 2.45× |
| Full integer range | 1.01× | 1.01× | 1.00× | 1.00× |
| Early or late lookup miss | 1.16× | 1.18× | 1.26× | 1.31× |
| Integer extremes | 1.02× | 1.11× | 1.00× | 1.00× |

### Changes after the first trial

On Windows a run beginning with tiny powers could hide many subsequent inputs outside the float32 fast interval. On worker2 a positive prefix hid the negative half of a mixed input. Checking 16 points spread over the view before gathering avoids entering the vector loop for these distributions. The table compares the first trial at `399d8e8c` with the final build. Both columns show speedup over the same frozen baseline. The mixed selection uses ten dense and stepped cases for float64 `log`, float32 and float64 `log2`, and float32 and float64 `log10`. The powers selection uses three float32 `log1p` layouts. Values use the geometric mean of paired median ratios from the sweep.

| Host and runtime | Input | Cases | First sweep | Final sweep | Final isolated |
| --- | ---: | ---: | ---: | ---: | ---: |
| local .NET 8 | powers | 3 | 0.675× | 1.007× | 1.011× |
| local .NET 10 | powers | 3 | 0.636× | 1.014× | 0.980× |
| worker2 .NET 8 | mixed | 10 | 0.783× | 0.998× | 1.003× |
| worker2 .NET 10 | mixed | 10 | 0.820× | 1.001× | 0.999× |

On worker2 with AVX-512 disabled, .NET 8 originally emitted four scalar shifts for each signed shift of a vector of four 64-bit words. Using packed logical shifts with a bias removed those spills. Each column below uses the same CPU restriction on both engines and 100K float64 values.

| Operation | .NET 8 first | .NET 8 final | .NET 10 first | .NET 10 final |
| --- | ---: | ---: | ---: | ---: |
| log | 0.454× | 2.081× | 1.923× | 1.983× |
| log2 | 0.477× | 2.062× | 1.872× | 2.043× |
| log10 | 0.587× | 2.029× | 1.930× | 2.002× |
| log1p | 0.636× | 2.554× | 2.488× | 2.458× |

### CPU controls

The sweep uses 1,447 comparable controls locally and 1,437 on worker2 per runtime. The isolated series covers 42 inputs. The 20 forced CPU controls compare both engines with the same restrictions. The baseline self-comparison repeats 12 cases. Entries are geometric means of best-time ratios.

| Host and runtime | Whole sweep | Isolated | AVX-512 off | Intrinsics off | Baseline vs itself |
| --- | ---: | ---: | ---: | ---: | ---: |
| local .NET 8 | 1.13× | 1.20× | — | 1.00× | 1.01× |
| local .NET 10 | 1.13× | 1.19× | — | 0.99× | 1.01× |
| worker2 .NET 8 | 1.46× | 1.94× | 1.83× | 1.00× | 1.00× |
| worker2 .NET 10 | 1.50× | 2.03× | 1.95× | 1.00× | 1.00× |

### Repeatability and limitations

A slowdown was flagged when the best-time speedup, both individual orders and the within-round median were all below 0.95×. This is a screening rule. It does not establish significance. The first sweep flagged 17 local cases on .NET 8 and 12 on .NET 10. On worker2, two cases per framework met the threshold.

After local repeats of 11 rounds at 9 ms per side, two .NET 10 cases still met the threshold. A longer 21-round check with 17 ms targets measured 1.112× for stepped UInt16 `log10` and 1.000× for column-broadcast Int8 `log1p`. Two further controls show why individual times require care.

- On .NET 8 the read-only Int8 `log2` control measured 0.844× in the longer run. Two baseline copies measured 0.840×. The original sweep measured 1.127×.
- On .NET 10 the stepped float32 `log1p` powers case measured 0.937× by best time, 0.974× by median and 1.022× in the reverse order. It no longer reproduced the original 0.50× loss. A forced scalar-only stepped float64 `log10` measurement of 0.849× repeated at 1.005×.

The local controls and the full sweep remain in the ledger, including slower observations. The `extra2_` and `aa2_` columns hold the longer runs and their self-comparisons. The `control2_` and `null2_` columns hold the additional forced-scalar checks.

Worker2's monitor left too few clean rounds in 10 sweep cases on .NET 8, 24 on .NET 10 and the separate .NET 10 reversed-outer-axis complex128 `log` case (ID 318). Both orders of each case were rerun on isolated cores.

The two initial worker2 .NET 8 flags involved scalar broadcasts of float64 `log2` and `log10`. They repeated at 0.997× and 1.017×. The two .NET 10 flags were the offset and reversed-outer-axis Int16 cases (IDs 657 and 1203). Both went from 0.53× to 1.88×, while two baseline copies measured 1.00×. The dtype table retains the complete primary sweep.

An additional isolated worker2 .NET 10 pass over **all 52 Int16 views** measured 1.002× by best time and 1.002× by median. Two baseline copies measured 1.000× by best time. IDs 657 and 1203 measured 1.004× and 1.005×, respectively. The primary sweep's 0.941× Int16 result did not reproduce. The 11-round isolated series is in the worker2 `extra2_` and `aa2_` columns.

On worker2 .NET 8, a float64 `log1p` row broadcast (ID 2211) measured 0.946× in the replacement run and 1.133× on an additional 21-round test. The latter also included the two earlier scalar broadcasts. The three cases averaged 1.241× in one order and 0.889× in the other. The evidence does not establish a broadcast speedup.

## Numerical checks and tests

The guarded pass compared 2,220 cases per host and runtime against the baseline DLL on the same machine. **All 8,880 comparisons preserved result bytes, dtype, shape, flags and strides**, including raw Decimal bytes. This is a stricter check against the previous engine than the separate NumPy comparison. Output flags and meaningful strides agreed with NumPy after accounting for element sizes. Local NumPy 2.4.2 gave the same per-case verdicts as 2.5.4.

The NumPy check requires matching zero signs, infinities, NaN positions and at most four units in the last place (ULP) for finite same-sign components. The last column covers all 2,060 real-valued cases per host and runtime, excluding Decimal and complex128.

| Host and runtime | Exact NumPy cases | Within tolerance | Outside tolerance | Max real ULP |
| --- | ---: | ---: | ---: | ---: |
| local .NET 8 | 2156 | 9 | 55 | 0 |
| local .NET 10 | 2156 | 9 | 55 | 0 |
| worker2 .NET 8 | 957 | 1196 | 67 | 3 |
| worker2 .NET 10 | 986 | 1167 | 67 | 3 |

- On Windows every non-Decimal result was byte-identical to NumPy. Decimal uses a float64 proxy. Per runtime, 55 Decimal cases exceeded tolerance on each host. The [direct comparison](logarithms-journey5-managed.csv) times the two managed engines independently of that proxy.
- Worker2 also had 12 pre-existing complex128 `log1p` cases outside tolerance per runtime. Across these and the other complex cases, 274 components exceeded four ULP, with a maximum of 1,023. These discrepancies are excluded from NumPy timings.
- The numerical gate treats NaNs at the same positions as equivalent. A separate bit comparison found the differences below. All involved NaNs. Each remained identical to the baseline for that host and runtime. Sign and payload counts can overlap.

| Host and runtime | Different NaN bit patterns | Sign differences | Payload differences |
| --- | ---: | ---: | ---: |
| local .NET 8 | 0 | 0 | 0 |
| local .NET 10 | 0 | 0 | 0 |
| worker2 .NET 8 | 7,726,396 | 7,723,705 | 2,691 |
| worker2 .NET 10 | 6,641,093 | 6,638,402 | 2,691 |

The 48 original inputs and 2,148 additional cases had identical bytes across hosts. The remaining 24 float64 inputs came from two local NumPy generators. Of 65,537 elements, 3,435 wide-exponent values and 844 powers differed by one ULP between NumPy builds. Each timed comparison used the same bytes within its host. A second worker2 pass using the exact Windows bytes matched the baseline in all 24 cases per runtime, with nine exact NumPy matches and 15 within tolerance.

### Scalar and SIMD checks

Each enabled float32 loop matched the original scalar bits on **83,886,080 inputs** per runtime and mode. This includes every binary32 value in [0.5, 128), random bit patterns and neighbors of reduction bins. The dedicated AVX-512 float32 natural log ran on worker2. Each float64 function matched **33,554,432 inputs** on worker2 in both default and AVX-512-disabled modes per runtime. These include the thresholds near one, powers, subnormals and arbitrary bits. The generated code contained the expected packed instructions.

### Release gates

| Gate | .NET 8 | .NET 10 |
| --- | ---: | ---: |
| Local units, CI filter | 24,663 pass, 9 skipped | 24,669 pass, 9 skipped |
| Local FuzzMatrix | 292 pass | 292 pass |
| Worker2 FuzzMatrix per mode | 258 pass, 34 skipped | 258 pass, 34 skipped |
| Local guards per mode | 84 unit and 15 oracle pass | 84 unit and 15 oracle pass |
| Worker2 guards per mode | 83 unit pass, 1 skipped, 15 oracle pass | 83 unit pass, 1 skipped, 15 oracle pass |

The unit filter excludes OpenBugs and HighMemory. The focused guard suites exercised default, AVX-off, FMA-off and scalar modes, plus AVX-512 off and preferred 512-bit vectors on worker2. Worker2 skipped only [the Windows-specific log1p grid digest](../../test/NumSharp.Tests/Math/Log1pExpm1NumPyLoops.Test.cs) in each focused unit run. The worker2 oracle ran in five modes covering default dispatch, AVX off, AVX-512 off, preferred 512-bit vectors and all hardware intrinsics off. All 290 earlier worker2 results matched [the preceding ledger](hyperbolic-journey5-oracle.csv) by test name in each mode. The 34 skips include general Unary and BroadcastUnary_NumPy. The two new [logarithm oracle tests](../../test/NumSharp.Tests.Oracle/Fuzz/LogarithmOracleTests.cs) ran and passed in every mode. The [guard tests](../../test/NumSharp.Tests/Math/LogarithmVectorTests.cs) also cover reversed and strided buffers ending at their allocation boundary, aliasing with masks, huge unsigned indices, dirty buffers and view lifetimes. See [all oracle verdicts](logarithms-journey5-oracle.csv).

## Time by function, dtype and size

Values are milliseconds per call before and after the change. Gain compares NumSharp with its own baseline. NPY/NS compares the new implementation with NumPy. The tables include cases outside the ranking, including float16. The ledger also gives the 1K timings.

### Worker2 at 100K and 10M

| Op | Input | Size | .NET 8 ms | Gain | NPY/NS | .NET 10 ms | Gain | NPY/NS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| log | int32 | 100K | 0.060 → 0.049 | 1.21× | 4.09× | 0.096 → 0.049 | 1.95× | 3.63× |
| log | int32 | 10M | 40.380 → 9.865 | 4.09× | 3.34× | 42.872 → 9.875 | 4.34× | 3.15× |
| log | float16 | 100K | 0.026 → 0.026 | 1.00× | 1.29× | 0.026 → 0.026 | 1.00× | 1.30× |
| log | float16 | 10M | 3.118 → 3.087 | 1.01× | 1.30× | 3.126 → 3.127 | 1.00× | 1.31× |
| log | float32 | 100K | 0.108 → 0.083 | 1.30× | 0.91× | 0.113 → 0.092 | 1.22× | 0.63× |
| log | float32 | 10M | 10.993 → 9.395 | 1.17× | 1.40× | 11.529 → 9.924 | 1.16× | 1.33× |
| log | float64 | 100K | 0.561 → 0.234 | 2.40× | 0.71× | 0.527 → 0.195 | 2.70× | 0.71× |
| log | float64 | 10M | 89.678 → 23.999 | 3.74× | 1.23× | 86.410 → 20.512 | 4.21× | 1.38× |
| log2 | int32 | 100K | 0.060 → 0.049 | 1.22× | 4.20× | 0.096 → 0.049 | 1.95× | 3.88× |
| log2 | int32 | 10M | 39.842 → 9.825 | 4.06× | 3.39× | 43.024 → 9.868 | 4.36× | 3.19× |
| log2 | float16 | 100K | 0.026 → 0.026 | 1.00× | 1.24× | 0.026 → 0.026 | 1.00× | 1.26× |
| log2 | float16 | 10M | 3.107 → 3.087 | 1.01× | 1.30× | 3.067 → 3.073 | 1.00× | 1.28× |
| log2 | float32 | 100K | 0.431 → 0.082 | 5.25× | 0.43× | 0.367 → 0.072 | 5.08× | 0.48× |
| log2 | float32 | 10M | 42.644 → 8.970 | 4.75× | 1.15× | 36.858 → 8.335 | 4.42× | 1.22× |
| log2 | float64 | 100K | 0.587 → 0.232 | 2.53× | 0.61× | 0.582 → 0.179 | 3.25× | 0.95× |
| log2 | float64 | 10M | 92.844 → 24.546 | 3.78× | 1.22× | 92.308 → 21.363 | 4.32× | 1.36× |
| log10 | int32 | 100K | 0.061 → 0.049 | 1.22× | 4.26× | 0.096 → 0.049 | 1.95× | 3.67× |
| log10 | int32 | 10M | 40.087 → 9.837 | 4.08× | 3.47× | 42.730 → 9.879 | 4.33× | 3.17× |
| log10 | float16 | 100K | 0.026 → 0.026 | 1.00× | 1.31× | 0.026 → 0.026 | 1.00× | 1.28× |
| log10 | float16 | 10M | 3.105 → 3.111 | 1.00× | 1.29× | 3.082 → 3.131 | 0.98× | 1.25× |
| log10 | float32 | 100K | 0.747 → 0.133 | 5.64× | 0.26× | 0.719 → 0.119 | 6.04× | 0.28× |
| log10 | float32 | 10M | 73.843 → 13.433 | 5.50× | 0.75× | 70.539 → 12.107 | 5.83× | 0.86× |
| log10 | float64 | 100K | 1.129 → 0.396 | 2.85× | 0.36× | 1.082 → 0.321 | 3.37× | 0.44× |
| log10 | float64 | 10M | 145.195 → 41.288 | 3.52× | 0.73× | 141.500 → 33.418 | 4.23× | 0.87× |
| log1p | int32 | 100K | 0.060 → 0.049 | 1.22× | 5.24× | 0.096 → 0.049 | 1.95× | 5.15× |
| log1p | int32 | 10M | 39.956 → 9.827 | 4.07× | 3.88× | 43.196 → 9.873 | 4.38× | 3.86× |
| log1p | float16 | 100K | 0.026 → 0.026 | 1.01× | 2.99× | 0.026 → 0.026 | 1.00× | 2.99× |
| log1p | float16 | 10M | 2.917 → 2.913 | 1.00× | 2.70× | 2.942 → 2.971 | 0.99× | 2.65× |
| log1p | float32 | 100K | 0.715 → 0.125 | 5.73× | 0.63× | 0.644 → 0.117 | 5.50× | 0.69× |
| log1p | float32 | 10M | 71.968 → 12.568 | 5.73× | 1.09× | 65.177 → 11.916 | 5.47× | 1.16× |
| log1p | float64 | 100K | 0.818 → 0.241 | 3.39× | 0.75× | 0.785 → 0.206 | 3.81× | 0.88× |
| log1p | float64 | 10M | 115.859 → 26.492 | 4.37× | 1.30× | 112.587 → 23.133 | 4.87× | 1.44× |

### Local Windows at 100K and 10M

| Op | Input | Size | .NET 8 ms | Gain | NPY/NS | .NET 10 ms | Gain | NPY/NS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| log | int32 | 100K | 0.029 → 0.024 | 1.24× | 18.45× | 0.030 → 0.022 | 1.37× | 19.96× |
| log | int32 | 10M | 17.247 → 7.258 | 2.38× | 6.73× | 16.684 → 7.791 | 2.14× | 6.35× |
| log | float16 | 100K | 0.015 → 0.014 | 1.08× | 52.77× | 0.013 → 0.014 | 0.97× | 36.12× |
| log | float16 | 10M | 3.050 → 2.703 | 1.13× | 25.28× | 2.582 → 2.661 | 0.97× | 24.62× |
| log | float32 | 100K | 0.061 → 0.064 | 0.95× | 1.79× | 0.057 → 0.056 | 1.01× | 1.94× |
| log | float32 | 10M | 6.400 → 7.468 | 0.86× | 2.29× | 6.100 → 6.066 | 1.01× | 2.90× |
| log | float64 | 100K | 0.417 → 0.476 | 0.87× | 1.00× | 0.395 → 0.351 | 1.13× | 0.96× |
| log | float64 | 10M | 55.313 → 45.640 | 1.21× | 1.11× | 41.842 → 32.242 | 1.30× | 1.57× |
| log2 | int32 | 100K | 0.038 → 0.026 | 1.43× | 39.48× | 0.029 → 0.022 | 1.32× | 30.26× |
| log2 | int32 | 10M | 19.026 → 8.335 | 2.28× | 11.80× | 17.720 → 7.211 | 2.46× | 8.69× |
| log2 | float16 | 100K | 0.017 → 0.015 | 1.17× | 39.47× | 0.013 → 0.013 | 1.02× | 41.41× |
| log2 | float16 | 10M | 2.880 → 3.038 | 0.95× | 29.94× | 2.587 → 2.645 | 0.98× | 23.40× |
| log2 | float32 | 100K | 0.402 → 0.077 | 5.22× | 3.01× | 0.324 → 0.068 | 4.75× | 3.37× |
| log2 | float32 | 10M | 48.674 → 8.293 | 5.87× | 5.23× | 38.333 → 7.065 | 5.43× | 4.23× |
| log2 | float64 | 100K | 0.455 → 0.448 | 1.02× | 1.50× | 0.436 → 0.433 | 1.01× | 1.20× |
| log2 | float64 | 10M | 76.797 → 62.481 | 1.23× | 1.20× | 69.472 → 48.953 | 1.42× | 1.21× |
| log10 | int32 | 100K | 0.030 → 0.024 | 1.21× | 28.93× | 0.029 → 0.022 | 1.34× | 22.05× |
| log10 | int32 | 10M | 18.676 → 7.559 | 2.47× | 6.90× | 17.492 → 7.332 | 2.39× | 7.43× |
| log10 | float16 | 100K | 0.015 → 0.014 | 1.07× | 60.33× | 0.013 → 0.013 | 0.98× | 39.06× |
| log10 | float16 | 10M | 2.903 → 2.845 | 1.02× | 28.41× | 2.486 → 2.534 | 0.98× | 27.20× |
| log10 | float32 | 100K | 0.396 → 0.205 | 1.93× | 1.13× | 0.279 → 0.194 | 1.44× | 1.22× |
| log10 | float32 | 10M | 40.950 → 22.097 | 1.85× | 1.76× | 29.035 → 21.227 | 1.37× | 1.66× |
| log10 | float64 | 100K | 0.371 → 0.382 | 0.97× | 0.98× | 0.307 → 0.318 | 0.96× | 1.03× |
| log10 | float64 | 10M | 53.712 → 46.853 | 1.15× | 1.20× | 44.427 → 33.009 | 1.35× | 1.35× |
| log1p | int32 | 100K | 0.036 → 0.029 | 1.25× | 19.19× | 0.028 → 0.022 | 1.30× | 24.45× |
| log1p | int32 | 10M | 19.699 → 8.129 | 2.42× | 8.75× | 17.186 → 7.935 | 2.17× | 8.55× |
| log1p | float16 | 100K | 0.015 → 0.014 | 1.08× | 52.45× | 0.014 → 0.013 | 1.04× | 50.11× |
| log1p | float16 | 10M | 2.547 → 2.682 | 0.95× | 33.71× | 2.605 → 2.645 | 0.98× | 30.12× |
| log1p | float32 | 100K | 0.419 → 0.240 | 1.75× | 1.48× | 0.339 → 0.195 | 1.74× | 1.73× |
| log1p | float32 | 10M | 52.291 → 26.210 | 2.00× | 2.40× | 36.189 → 20.762 | 1.74× | 2.37× |
| log1p | float64 | 100K | 0.703 → 0.587 | 1.20× | 1.44× | 0.379 → 0.384 | 0.99× | 1.04× |
| log1p | float64 | 10M | 64.442 → 59.652 | 1.08× | 1.19× | 56.758 → 41.150 | 1.38× | 1.49× |

## How to reproduce the comparison

The [original survey](journey5-refresh-15.md) reported 1.554× locally and 0.402× on worker2. Its [screen](journey5-refresh-15-screen.csv) fixed 34 ranked cases across four functions, four input types and three sizes. The all-case score restores 12 float16 cases, the 1K float32 natural log below the timing floor and the 100K int32 binary log above the speed cutoff. The [score calculator](../../benchmark/layout/groups/summarize_logarithms.py) combines sizes within each dtype, dtypes within each member and members within the group using the survey's geometric means.

The [fixtures](../../benchmark/layout/groups/logarithms.py) use the original positive array generator with seed 42. All 48 official input hashes match the survey. The integers span 1 to 100, which makes lookup effective. Full-range random integers, overflow boundaries and early and late misses exercise the other paths. The measurements use NumPy 2.5.4 for the survey and an additional local check with NumPy 2.4.2.

### Timing protocol

Each timed call used one thread in the default engine. Frozen Release DLLs and NumPy received identical inputs in separate processes. Windows used CPUs 2 and 4, then 6 and 8. Worker2 used reserved physical cores 13 and 15 in successive passes inside CT 905. The control sweep ran up to four local or eight worker2 jobs on disjoint CPU sets, rotated on reversal. The two orders reversed case and worker order. Each timed round rotated the participants. Tiering, ReadyToRun and guard pages were off for timing. The managed workers allocated and disposed results. Input preparation, verification, warm-up and three calibration windows were outside the timings.

The 48 original cases used nine rounds with a 10 ms target per participant per order. The 1,492 selected controls used seven rounds of 4 ms. A separate run of the original benchmark programs used seven rounds of 10 ms per order on .NET 10. Worker2 required a quiet host before testing and discarded a whole paired round if its monitor flagged any participant. At least three complete rounds per order were required. Times are the best retained per participant over both orders. The tables also report the ratio of the sums to show the impact of the largest calls.

The [case ledger](logarithms-journey5-cases.csv) records nanoseconds, speedup separately by order, the median of within-round ratios, clean sample counts, flags, strides, input and result digests and numerical verdicts. Blank timings identify unselected or ineligible cases. `solo_` denotes an isolated repeat, `null_` two baseline processes, and `no512_` and `scalar_` forced CPU controls. The `extra_` and `aa_` columns contain isolated follow-ups and corresponding baseline self-comparisons. The isolated, forced-CPU and follow-up sets used 11 rounds at 9 ms per participant per order unless stated otherwise. An `isolated_replacement` of 1 means that both orders of the sweep case were replaced for insufficient clean samples. These replacements use the `extra_` timings only once. Decimal and complex128 have separate 9-round managed comparisons with 6 ms targets per order. [Reproduction commands](../../benchmark/layout/groups/README.md#logarithms-group-replay) include the guard and timing passes.

| .NET | Baseline SHA-256 | Final SHA-256 |
| --- | ---: | ---: |
| 8 | `88691b7897c67e46af7daf2a2658d4e733325bd8c57aa95a11487083b4b2250e` | `d9d3da4bbbe30e48b008807c18d98d0362e32b982d2d58b528bab340797ee70b` |
| 10 | `5dbaaf92bdbd0b282714feaa8b7bc8a9c05aa0717d8f82e69144a3cc016da2f7` | `505086d50fd24869c9955931a0e2e6cf9881ac0b426b87669245deb356de221d` |

The baseline binaries were built at `374011da`, with library source identical to `260c1644`. The measured implementation is `5012a2cb`. The local evidence archive `outputs/loggroup/journey5-5012a2cb.zip` includes the assemblies, raw samples, timing controls, monitor records, NumPy comparisons, stress source, generated assembly, test results and a SHA-256 manifest. The final evidence is in `last/`. The earlier measurements at the archive root and in `recheck/` explain the two dispatch and code-generation adjustments.
