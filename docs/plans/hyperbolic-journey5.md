# Hyperbolic performance on journey5

**The ranked group passed 1× NPY/NS on both hosts and both runtimes.** On worker2, NumSharp ran 2.72× faster than its own baseline on .NET 8 and 2.82× faster on .NET 10. The largest improvement came from float32 `sinh` and `cosh`. On worker2, `cosh` is still below 1× as an individual member, and NumPy still has the lower combined time when each case runs once.

| Stage | Status |
| --- | --- |
| Identify and freeze | Complete. The group consists of `sinh`, `cosh` and `tanh`. The baseline is `02d7b585`. |
| Implement and test | Complete. Implemented in an isolated worktree based on `journey5` and verified at `374011da` before integration. |
| Verify | Complete. [7,116 paired results](hyperbolic-journey5-cases.csv), [managed comparisons](hyperbolic-journey5-managed.csv), [oracle verdicts](hyperbolic-journey5-oracle.csv) and [reproduction instructions](../../benchmark/layout/groups/README.md#hyperbolic-group-replay). |
| Follow up | Profile worker2's large float64 `cosh` and `sinh` loops. Track the pre-existing Linux complex128 `tanh` differences separately. |

## Survey results

All scores use NumPy time divided by NumSharp time. A value above 1× favors NumSharp. Speedup compares the previous and updated NumSharp engines. The fixed ranked population is the same 26 cases as the original group. The all-case columns include all 36 cases. Each member's numbers below use the ranked population.

| Host and runtime | Ranked before | Ranked after | Speedup | All 36 before | All 36 after |
| --- | ---: | ---: | ---: | ---: | ---: |
| local .NET 8 | 2.077× | 3.785× | 1.822× | 4.877× | 7.733× |
| local .NET 10 | 2.193× | 3.984× | 1.817× | 5.008× | 7.885× |
| worker2 .NET 8 | 0.407× | 1.108× | 2.723× | 0.604× | 1.289× |
| worker2 .NET 10 | 0.411× | 1.159× | 2.820× | 0.614× | 1.347× |

| Member | Local 8 | Local 10 | Worker2 8 | Worker2 10 |
| --- | ---: | ---: | ---: | ---: |
| sinh | 1.604× → 3.854× | 1.735× → 4.152× | 0.381× → 1.229× | 0.378× → 1.278× |
| cosh | 1.740× → 4.173× | 1.782× → 4.278× | 0.271× → 0.910× | 0.272× → 0.941× |
| tanh | 3.214× → 3.371× | 3.411× → 3.560× | 0.654× → 1.218× | 0.675× → 1.294× |

### What if every case runs once?

One call at each size gives the 10M cases most of the elapsed time. The table sums the 26 best per-case times. It does not time a combined program. Although the survey score exceeds one on worker2, NumPy still has a lower sum there. The heavyweight float64 cases explain much of this difference.

| Host and runtime | Before ms | After ms | NumPy ms | Speedup | NPY/NS | Faster cases |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| local .NET 8 | 606.08 | 392.05 | 807.59 | 1.55× | 2.06× | 22/26 |
| local .NET 10 | 595.35 | 390.69 | 820.65 | 1.52× | 2.10× | 25/26 |
| worker2 .NET 8 | 738.28 | 341.17 | 249.78 | 2.16× | 0.73× | 12/26 |
| worker2 .NET 10 | 735.10 | 338.20 | 251.96 | 2.17× | 0.75× | 14/26 |

### Where the time went

- **Float32 on worker2.** The 10M `sinh` case fell from 146.13 to 10.28 ms on .NET 10. The 10M `cosh` case fell from 145.57 to 9.78 ms. Both beat NumPy there. At 100K, `cosh` improved 15.95× but still reached only 0.49× NPY/NS.
- **Float64 on worker2.** With 10M doubles, `cosh` took 75.82 ms on .NET 10, down from 130.61 ms. NumPy still won by about 2.6×. This is the largest remaining absolute gap. The 100K `tanh` case reached 1.11×, while its 10M case reached 0.67×.
- **Independent .NET 10 confirmation.** The original benchmark programs replayed all 26 ranked cases in both orders. Their scores moved from 1.980× to 3.613× locally and 0.409× to 1.156× on worker2. The [replay](hyperbolic-journey5-replay.csv) measured 1.825× and 2.827× gains. These programs have different overhead from the layout harness.
- **Large constant inputs.** Scanning an entire wide-integer input before filling the output cost 12–15% locally for the 10M int32 cases in an intermediate build. The final scan limit restored all six local 10M integer timings to 1.00–1.03× in the main replay. Isolated repeats and the baseline self-comparisons quantify remaining variation.
- **Sparse exceptions.** A preliminary loop stopped vectorizing the remainder after two nearby outliers. The final loop limits repeated attempts only when the input distribution stays outside its domain.

## Implementation

- [SingleHyperbolic](../../src/NumSharp.Core/Backends/Kernels/SingleHyperbolic.cs) widens float32 inputs to float64 and evaluates the odd or even series in independent FMA chains on |x| ≤ 1. It checks the 29 bits discarded on conversion to float32. A result within 32 double ulps of a float32 midpoint is recalculated with the original scalar function. Blocks entirely below 2⁻¹² in magnitude return the input for `sinh` and one for `cosh`. The dispatch requires AVX2, FMA and a scalar-library check on Windows or Linux x64.
- [DoubleHyperbolic](../../src/NumSharp.Core/Backends/Kernels/DoubleHyperbolic.cs) keeps the previous Linux x64 FMA reduction on |x| < 1 and adds eight-lane execution. For the upper `cosh` interval, [the exponential](../../src/NumSharp.Core/Utilities/NDFloatMath.Exp2Double.cs) reuses the high and low tables for 2ⁱ⁄¹²⁸, the host's split of −ln(2)/128 and its FMA order. The numerical check still gates this path. Windows keeps its existing float64 scalar math.
- [TanhDense](../../src/NumSharp.Core/Utilities/NDFloatMath.TanhDense.cs) transposes NumPy's coefficient tables once. Each AVX-512 coefficient selection uses two registers and a lane permutation. The Horner order, centering, sign, saturation and NaN handling follow the existing scalar implementation. The narrower paths remain available.
- [DenseUnaryLookup](../../src/NumSharp.Core/Backends/Kernels/DenseUnaryLookup.cs) maps saturated integer arguments to the corresponding table endpoint. This applies to `sinh` and `cosh` beyond the float32 and float64 overflow points. For up to 262,144 wide integers, a repeated initial run is filled from one lookup and execution resumes at the first change. Larger inputs stream directly through the lookup. UInt16 and Char use unsigned indices. The new integer specializations are gated on AVX2. A forced scalar-only control had exposed slowing from the extra sign and clamp operations for UInt16. The existing binary16 table and Boolean and byte promotions remain in use.
- [Unary dispatch](../../src/NumSharp.Core/Backends/Default/Math/DefaultEngine.UnaryOp.cs) reuses the existing gather buffer for eligible 1-D and 2-D views. This only applies to fresh contiguous outputs with at least 512 values and an inner length of 64 or more. The iterator still handles broadcasts and masked or supplied outputs. The AVX2 double `tanh` path skips gathering when at least four of the first 16 values are nonfinite. For `sinh` and `cosh`, a short probe rejects mostly out-of-range data before AVX-512 work begins. After a sparse exception the vector loop resumes. Four consecutive short runs switch the remainder to scalar execution.

The runtime library probes and stress tests are empirical. They cannot certify every possible binary64 input or every future scalar-library implementation. No native dependency, threading change or tolerance adjustment is involved.

## All dtypes and views

These tables show **old NumSharp time divided by new NumSharp time**. Each cell is a geometric mean. The dtype table uses 33 × 317 elements, all three functions and 13 layouts. Decimal has 12 layouts because the raw unaligned fixture cannot represent it. The managed tests also cover masked operations and output aliases. The float16 and complex128 implementations themselves are unchanged.

| Input | Local 8 | Local 10 | Worker2 8 | Worker2 10 |
| --- | ---: | ---: | ---: | ---: |
| bool | 1.01× | 0.99× | 1.00× | 1.00× |
| int8 | 1.02× | 0.96× | 1.00× | 1.00× |
| uint8 | 0.96× | 0.98× | 1.00× | 1.00× |
| int16 | 1.45× | 1.50× | 1.61× | 1.61× |
| uint16 | 1.66× | 1.64× | 1.85× | 1.99× |
| int32 | 1.16× | 1.18× | 1.16× | 1.18× |
| uint32 | 1.16× | 1.18× | 1.15× | 1.15× |
| int64 | 1.05× | 1.11× | 1.14× | 1.18× |
| uint64 | 1.15× | 1.03× | 1.52× | 1.32× |
| float16 | 1.02× | 0.99× | 1.02× | 1.01× |
| float32 | 3.31× | 3.30× | 4.94× | 4.92× |
| float64 | 1.04× | 1.05× | 2.16× | 2.18× |
| complex128 | 1.02× | 1.01× | 1.00× | 1.00× |
| char | 1.66× | 1.70× | 1.85× | 1.99× |
| decimal | 1.00× | 0.98× | 1.00× | 1.00× |

### Large views

Each cell combines the three operations and both floating-point widths at 389 × 257 elements. `T` is a real transpose. `align-off` clears the alignment flag. `unaligned` physically offsets the input by one byte. Row, column and scalar broadcasts are read-only zero-stride views.

| Layout | Local 8 | Local 10 | Worker2 8 | Worker2 10 |
| --- | ---: | ---: | ---: | ---: |
| C | 2.40× | 2.26× | 4.81× | 4.80× |
| F | 2.32× | 2.18× | 4.74× | 4.83× |
| T | 2.30× | 2.18× | 4.83× | 4.86× |
| offset | 2.15× | 2.35× | 5.99× | 6.04× |
| step | 2.17× | 2.21× | 4.91× | 5.04× |
| reverse | 2.14× | 2.32× | 5.37× | 5.48× |
| outer-reverse | 2.46× | 2.46× | 6.10× | 5.91× |
| readonly | 2.51× | 2.25× | 4.83× | 4.82× |
| align-off | 2.36× | 2.35× | 4.69× | 4.81× |
| unaligned | 2.19× | 2.07× | 4.47× | 4.52× |
| row | 1.02× | 0.99× | 1.00× | 0.99× |
| column | 0.98× | 1.02× | 0.99× | 1.01× |
| scalar-broadcast | 1.02× | 1.00× | 1.04× | 0.96× |

### Edges

The controls include the beginning, middle and end of a buffer, offsets, odd tails, signed zeros, special bit patterns and overflow. Full-width cases cover every 16-bit input encoding. The almost-constant integer tests repeat the maximum value and change the final element to the minimum.

| Profile | Local 8 | Local 10 | Worker2 8 | Worker2 10 |
| --- | ---: | ---: | ---: | ---: |
| Sparse exceptions | 1.82× | 1.87× | 3.78× | 3.86× |
| First, middle or last exception | 2.26× | 2.17× | 4.95× | 4.87× |
| Subnormal and tiny | 2.57× | 2.61× | 6.00× | 6.06× |
| Wider input ranges | 1.06× | 1.05× | 1.37× | 1.37× |
| Specials and payloads | 0.99× | 1.01× | 1.16× | 1.16× |
| Dense and offset tails | 1.68× | 1.71× | 3.31× | 3.31× |
| Full integer range | 2.09× | 2.13× | 1.86× | 1.89× |
| Almost constant integers | 20.46× | 19.35× | 10.83× | 11.77× |
| Integer extremes | 11.21× | 10.44× | 8.66× | 8.70× |

### CPU controls

The whole sweep is the geometric mean of every comparable timed control, with 1,072 rows locally and 1,062 on worker2 per runtime. A separate series repeats 22 cases in isolation. The CPU controls compare both engines in the **same** mode on 20 cases. Local hardware has AVX2 and FMA. Worker2 also supports AVX-512. The last column repeats 12 cases with two copies of the baseline. Values near 1× are expected there.

For the default engine, a candidate regression required the best-of-both-orders speedup, each order separately and the within-round median all to be below 0.95×. The final sweep flagged 17 local .NET 8 and 13 local .NET 10 cases, two on worker2 .NET 8 and one on worker2 .NET 10. None met that criterion again in isolated repeats. Reversed UInt64 `cosh` on worker2 .NET 8 still measured 0.94× by best time and 0.97× by median. This diagnostic does not establish statistical significance.

**Forced scalar limitations.** Disabling all hardware intrinsics on worker2 .NET 8 exposed a UInt16 `tanh` slowdown in the intermediate build. The final build keeps the original unsigned lookup loop when AVX2 is unavailable. The Fortran-order case (ID 1292) went from 0.44× in that intermediate run to 0.76× in the final sweep and 0.99× in a repeat. Three scalar-only cases remained below the threshold in both trials.

| Worker2 .NET 8 tanh input | Case | Scalar repeat | Baseline vs itself | Default dispatch |
| --- | ---: | ---: | ---: | ---: |
| UInt16 read-only | 1298 | 0.915× | 1.000× | 2.68× |
| UInt16 unaligned | 1300 | 0.935× | 1.000× | 2.66× |
| Char read-only | 1496 | 0.888× | 1.000× | 2.70× |

The reason for the remaining scalar difference is unresolved. On worker2 .NET 10, the repeated forced-scalar int32 `tanh` case measured 0.77× best and 0.93× median, while the baseline against itself measured 1.50×. That control is too variable to attribute the difference to the implementation.

| Host and runtime | Whole sweep | Isolated | AVX-512 off | Intrinsics off | Baseline vs itself |
| --- | ---: | ---: | ---: | ---: | ---: |
| local .NET 8 | 1.60× | 1.63× | — | 1.01× | 0.99× |
| local .NET 10 | 1.60× | 1.69× | — | 0.99× | 1.01× |
| worker2 .NET 8 | 2.09× | 2.10× | 2.06× | 0.95× | 0.99× |
| worker2 .NET 10 | 2.10× | 2.21× | 2.34× | 1.19× | 1.01× |

## Parity and test gates

Each host and runtime checked 1,779 cases against both the frozen baseline and NumPy 2.5.4. All 7,116 results kept their baseline bytes, dtype, shape, flags and strides. The independent comparison found no mismatched zero or nonfinite bits in any case. Output flags and meaningful strides agreed with the NumPy fixtures, allowing for different element widths. Local NumPy 2.4.2 gave the same pass or difference for every case on both runtimes.

| Per runtime | Local Windows | Worker2 |
| --- | ---: | ---: |
| Identical to baseline | 1,779 | 1,779 |
| NumPy exact | 1,683 | 1,054 |
| Within four ULPs, excluding exact matches | 51 | 668 |
| Existing Decimal differences | 45 | 45 |
| Existing complex128 differences above four ULPs | 0 | 12 |

The 1,659 real cases, including Char compared with UInt16, were bit-exact locally. On worker2 the largest finite difference was two ULPs. Decimal has no NumPy equivalent. The table reports comparisons with a float64 proxy, and the baseline comparison uses the actual Decimal bytes. On worker2, 42 complex components across 12 `tanh` cases differed from NumPy by five ULPs in each runtime. These count repeated inputs across layouts. The existing complex implementation and the four-ULP comparison limit are unchanged. No failing NumPy comparison was timed as a NumPy win.

### Direct numerical checks

- On each host and runtime, both float32 operations matched the original scalar call for **239,075,328 inputs each**. The check enumerated every encoding of both signs from 2⁻¹⁴ up to but excluding magnitude 1, plus 4,194,304 smaller or boundary samples. Endpoint and exceptional cases are in the managed tests.
- Worker2 also checked **25,165,824 float64 inputs per operation** in each of the AVX-512 and AVX2 modes, including exponential table boundaries. `tanh` compared 25,165,824 random bit patterns per width against the NumPy-derived scalar routines. No bit differences appeared. JIT assembly listings in the local archive show YMM instructions locally and with AVX-512 disabled on worker2, and ZMM arithmetic and two-source permutations in the wide runs.

### Release tests

| Gate | .NET 8 | .NET 10 |
| --- | ---: | ---: |
| Local unit suite under CI filter | 24,657 passed, 9 skipped | 24,663 passed, 9 skipped |
| Local FuzzMatrix | 290 passed | 290 passed |
| Worker2 FuzzMatrix, per mode | 256 passed, 34 skipped | 256 passed, 34 skipped |
| Focused guard-page suite, per host and mode | 67 unit and 13 oracle passed | 67 unit and 13 oracle passed |

The local unit filter excludes OpenBugs and HighMemory. The worker2 oracle ran in stock, AVX disabled, AVX-512 disabled, preferred 512-bit width and all-intrinsics-disabled modes. All 288 previous verdicts per mode match [the previous ledger](dense-arcsin-oracle.csv) by name. The 34 skips include the general Unary and BroadcastUnary_NumPy tiers. Both new [focused oracle tests](../../test/NumSharp.Tests.Oracle/Fuzz/HyperbolicOracleTests.cs) ran and passed on both hosts, alongside [the new unit tests](../../test/NumSharp.Tests/Math/HyperbolicVectorTests.cs). See the [complete oracle ledger](hyperbolic-journey5-oracle.csv) for individual outcomes.

## Call times

Each timing pair gives baseline → final milliseconds, followed by speedup and final NPY/NS. The [case ledger](hyperbolic-journey5-cases.csv) includes 1K cases and per-call times in nanoseconds.

### Worker2 at 100K and 10M

| Op | Input | Size | .NET 8 ms | Gain | NPY/NS | .NET 10 ms | Gain | NPY/NS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| sinh | int32 | 100K | 0.059 → 0.039 | 1.52× | 6.55× | 0.065 → 0.039 | 1.66× | 6.43× |
| sinh | int32 | 10M | 38.784 → 37.976 | 1.02× | 1.05× | 39.307 → 37.702 | 1.04× | 1.06× |
| sinh | float16 | 100K | 0.027 → 0.027 | 1.00× | 2.55× | 0.027 → 0.027 | 1.00× | 2.78× |
| sinh | float16 | 10M | 3.063 → 3.074 | 1.00× | 2.55× | 3.056 → 3.050 | 1.00× | 2.33× |
| sinh | float32 | 100K | 1.482 → 0.099 | 14.91× | 0.72× | 1.461 → 0.099 | 14.71× | 0.71× |
| sinh | float32 | 10M | 146.061 → 10.342 | 14.12× | 1.23× | 146.131 → 10.281 | 14.21× | 1.21× |
| sinh | float64 | 100K | 0.462 → 0.286 | 1.62× | 0.75× | 0.462 → 0.284 | 1.63× | 0.76× |
| sinh | float64 | 10M | 80.875 → 63.997 | 1.26× | 0.56× | 80.765 → 64.463 | 1.25× | 0.57× |
| cosh | int32 | 100K | 0.060 → 0.038 | 1.56× | 4.92× | 0.065 → 0.038 | 1.69× | 4.88× |
| cosh | int32 | 10M | 38.614 → 37.751 | 1.02× | 0.88× | 39.218 → 37.964 | 1.03× | 0.88× |
| cosh | float16 | 100K | 0.027 → 0.027 | 1.00× | 1.84× | 0.027 → 0.027 | 1.00× | 1.87× |
| cosh | float16 | 10M | 3.208 → 3.209 | 1.00× | 1.65× | 3.215 → 3.246 | 0.99× | 1.55× |
| cosh | float32 | 100K | 1.488 → 0.097 | 15.32× | 0.48× | 1.488 → 0.093 | 15.95× | 0.49× |
| cosh | float32 | 10M | 147.474 → 10.131 | 14.56× | 1.08× | 145.567 → 9.777 | 14.89× | 1.12× |
| cosh | float64 | 100K | 0.959 → 0.372 | 2.58× | 0.41× | 0.943 → 0.393 | 2.40× | 0.38× |
| cosh | float64 | 10M | 131.547 → 73.518 | 1.79× | 0.40× | 130.612 → 75.815 | 1.72× | 0.39× |
| tanh | int32 | 100K | 0.055 → 0.043 | 1.28× | 5.99× | 0.056 → 0.044 | 1.27× | 5.84× |
| tanh | int32 | 10M | 38.243 → 37.888 | 1.01× | 1.07× | 38.696 → 38.161 | 1.01× | 1.06× |
| tanh | float16 | 100K | 0.027 → 0.027 | 1.00× | 1.93× | 0.027 → 0.027 | 1.00× | 1.93× |
| tanh | float16 | 10M | 3.225 → 3.239 | 1.00× | 1.67× | 3.206 → 3.225 | 0.99× | 1.68× |
| tanh | float32 | 100K | 0.206 → 0.045 | 4.57× | 1.09× | 0.198 → 0.048 | 4.10× | 1.01× |
| tanh | float32 | 10M | 20.923 → 7.187 | 2.91× | 1.45× | 20.145 → 7.316 | 2.75× | 1.41× |
| tanh | float64 | 100K | 0.578 → 0.228 | 2.53× | 1.00× | 0.569 → 0.204 | 2.79× | 1.11× |
| tanh | float64 | 10M | 90.396 → 61.159 | 1.48× | 0.59× | 89.331 → 55.503 | 1.61× | 0.67× |

### Local Windows at 100K and 10M

| Op | Input | Size | .NET 8 ms | Gain | NPY/NS | .NET 10 ms | Gain | NPY/NS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| sinh | int32 | 100K | 0.048 → 0.020 | 2.41× | 22.78× | 0.041 → 0.021 | 1.97× | 22.74× |
| sinh | int32 | 10M | 21.352 → 20.696 | 1.03× | 2.11× | 21.642 → 21.280 | 1.02× | 2.01× |
| sinh | float16 | 100K | 0.019 → 0.018 | 1.03× | 91.57× | 0.017 → 0.018 | 0.96× | 73.58× |
| sinh | float16 | 10M | 3.293 → 3.229 | 1.02× | 53.43× | 3.293 → 3.322 | 0.99× | 54.87× |
| sinh | float32 | 100K | 0.993 → 0.083 | 11.94× | 12.95× | 1.004 → 0.089 | 11.32× | 11.33× |
| sinh | float32 | 10M | 113.469 → 9.810 | 11.57× | 11.56× | 108.410 → 8.997 | 12.05× | 13.04× |
| sinh | float64 | 100K | 0.846 → 0.869 | 0.97× | 0.96× | 0.841 → 0.975 | 0.86× | 0.93× |
| sinh | float64 | 10M | 134.480 → 133.192 | 1.01× | 0.95× | 129.914 → 125.134 | 1.04× | 1.02× |
| cosh | int32 | 100K | 0.044 → 0.022 | 2.01× | 23.54× | 0.042 → 0.021 | 2.00× | 22.87× |
| cosh | int32 | 10M | 21.337 → 21.041 | 1.01× | 2.28× | 21.066 → 20.842 | 1.01× | 2.10× |
| cosh | float16 | 100K | 0.018 → 0.017 | 1.10× | 90.86× | 0.018 → 0.018 | 1.00× | 68.94× |
| cosh | float16 | 10M | 2.979 → 3.273 | 0.91× | 53.29× | 3.299 → 3.313 | 1.00× | 50.61× |
| cosh | float32 | 100K | 0.855 → 0.078 | 10.92× | 12.57× | 1.005 → 0.082 | 12.19× | 12.22× |
| cosh | float32 | 10M | 104.295 → 8.353 | 12.49× | 12.97× | 102.665 → 9.010 | 11.39× | 12.26× |
| cosh | float64 | 100K | 0.984 → 1.020 | 0.97× | 1.23× | 0.922 → 0.947 | 0.97× | 1.07× |
| cosh | float64 | 10M | 122.507 → 114.672 | 1.07× | 1.04× | 124.160 → 119.227 | 1.04× | 1.04× |
| tanh | int32 | 100K | 0.028 → 0.022 | 1.24× | 46.54× | 0.028 → 0.027 | 1.03× | 44.24× |
| tanh | int32 | 10M | 20.836 → 20.493 | 1.02× | 5.60× | 20.640 → 20.633 | 1.00× | 5.59× |
| tanh | float16 | 100K | 0.016 → 0.017 | 0.98× | 83.61× | 0.019 → 0.019 | 1.00× | 94.28× |
| tanh | float16 | 10M | 3.130 → 2.784 | 1.12× | 70.80× | 3.129 → 3.163 | 0.99× | 63.04× |
| tanh | float32 | 100K | 0.123 → 0.119 | 1.03× | 1.59× | 0.121 → 0.129 | 0.94× | 1.41× |
| tanh | float32 | 10M | 13.002 → 9.092 | 1.43× | 2.51× | 12.753 → 12.434 | 1.03× | 1.97× |
| tanh | float64 | 100K | 0.358 → 0.369 | 0.97× | 2.12× | 0.373 → 0.368 | 1.01× | 2.68× |
| tanh | float64 | 10M | 50.520 → 52.100 | 0.97× | 2.00× | 49.719 → 50.477 | 0.98× | 2.14× |

## What ran

The scored functions are `sinh`, `cosh` and `tanh`. Inverse hyperbolic functions have their own group. The [earlier survey](journey5-refresh-15.md) reported 1.617× locally and 0.279× on worker2 before the first float64 change. Its subsequent replay measured 2.071× and 0.414×. The comparisons in this report start from a fresh replay of the code in `02d7b585`.

The [original screen](journey5-refresh-15-screen.csv) ranks 26 of the 36 combinations of three operations, four input dtypes and three sizes. Nine float16 cases and the 100K int32 `tanh` case were outside the survey's original timing or speed cutoffs. They are included in the all-case column. The [score calculator](../../benchmark/layout/groups/summarize_hyperbolic.py) checks that the input hashes, membership, verdicts and valid round counts match. The [original weighting](../../benchmark/layout/groups/rank15.py) takes geometric means of sizes per dtype, dtypes per operation and operations per group. A high group score can coexist with slow individual operations.

The [fixture generator](../../benchmark/layout/groups/hyperbolic.py) preserves the original 594 layout cases. The 36 official inputs match the original survey hashes. `sinh` and `cosh` use a uniform distribution from −1 to 1. These int32 samples are **all zeros** after conversion. `tanh` uses a different stream, from −4 to 4. The controls therefore include nonconstant integers, full-width values, both overflow thresholds and changes near the end of constant runs.

### Timing protocol

The default engine and NumPy ran single-threaded. Both Release engines and NumPy received identical data. The local serial pairs used logical CPUs 2 and 4, then 6 and 8. Worker2 used its reserved physical cores 13 and 15 in successive passes in CT 905. For the sweep, up to four local pairs or eight independent worker2 jobs used disjoint CPU sets. The reverse pass rotated the CPU sets and reversed the launch and case order. Tiering and ReadyToRun were off. Cases checked the result before timing. The managed worker allocated and disposed the result on each timed call. The timings exclude construction of the input, verification, process startup and warm-up.

The original sizes used nine rounds targeting 10 ms per participant per order. The 1,107-case sweep used seven rounds targeting 4 ms. The separate original benchmark programs used seven rounds of 10 ms. Timings in the tables are the best retained time per participant across both orders. Speedup divides the baseline time by the final time. NPY/NS divides NumPy time by the corresponding NumSharp time. Worker2's monitor rejected an entire paired round if any participant was flagged. At least three complete rounds in each order were required. Local measurements include a period of high desktop activity. The ledger retains both orders, within-round median gains, isolated repeats and comparisons of the baseline with itself.

The [case ledger](hyperbolic-journey5-cases.csv) has one row per host, runtime and case, with nanoseconds per call. Empty timing fields cover correctness-only or ineligible cases. `solo_` denotes isolated comparisons with 11 rounds of 9 ms, `null_` compares two baseline processes, and `no512_` and `scalar_` denote forced CPU controls. The `extra_` and `aa_` columns cover flagged cases and corresponding baseline controls in the normal mode. The `control2_` and `null2_` columns repeat the scalar-only integer cases and baseline controls. Decimal and complex128 have [separate managed comparisons](hyperbolic-journey5-managed.csv) that require the two engines to agree without treating a NumPy mismatch as a valid NumPy timing.

[Reproduction commands](../../benchmark/layout/groups/README.md#hyperbolic-group-replay) run the original cases and the sweep. The earlier local run with guard pages accidentally enabled was excluded. Two worker2 managed-only rows (IDs 162 and 170 on .NET 10) lost all clean samples in one order. Both orders were rerun in isolation and marked in the managed ledger. All scored timings ran with guard pages off.

| .NET | Baseline SHA-256 | Final SHA-256 |
| --- | ---: | ---: |
| 8 | `8bb753b7545b8e10bd98501bb4047cb057dd5cbdf9833e0bb992d3ce2d517cb8` | `88691b7897c67e46af7daf2a2658d4e733325bd8c57aa95a11487083b4b2250e` |
| 10 | `eff56ddca590549c5c1801fab750377a356aded6f184337850a3771423d5a35f` | `5dbaaf92bdbd0b282714feaa8b7bc8a9c05aa0717d8f82e69144a3cc016da2f7` |

Baseline binaries came from `490c7e6b`, which has identical library source to `02d7b585`. Final binaries came from `374011da`. The local evidence archive `outputs/hypgroup/journey5-374011da.zip` contains the engines, raw samples, CPU controls, stress source and disassembly, NumPy comparisons, monitor records and oracle result files with a SHA-256 manifest. The `proof/` directory contains the final measurements. Earlier trials stay separate, including the scan-cutoff experiment under `retest/`.
