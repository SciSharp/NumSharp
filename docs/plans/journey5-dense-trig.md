# Dense float64 sin, cos and arctan

**2026-12-24.** The [previous angle changes](journey5-dense-angles.md) were merged into journey5 at `5391c60e`. This study compares that integrated build with engine commit `1b8575e6` on `perf/j5-f64-dense-trig`. The paired benchmark changes are in `2a62469d`. The verified work was merged into journey5 at `fbdde325`.

**All 36 dense cases beat both the previous engine and NumPy in two independent runs.** Each of the three functions was measured at 1K, 100K and 10M elements on .NET 8 and .NET 10 on each host. The [complete ledger](journey5-dense-trig.csv) includes 1,824 checks and 432 paired timings.

## Status

| Work | Result |
| --- | --- |
| Integrate the previous change and remeasure | Complete. Worker1 already used AVX for arctan. The initial 100K sin and cos measurements there were just below NumPy speed. |
| Optimize the three float64 functions | Complete. The new paths use Windows AVX2 with FMA and Linux AVX without FMA. |
| Verify outputs and views | Complete. Exact on both NumPy versions and against the frozen baseline. |
| Exercise dispatch and error handling | Complete. Checked the original, restricted-instruction and scalar routes. |
| Run unit tests and FuzzMatrix | Both local CI runs and all four FuzzMatrix runs passed with zero failures. |

## Dense performance

The geomean gives each of the nine dense cases one vote. **Gain** is the previous NumSharp time divided by the new time. **NPY/NS** is NumPy time divided by NumSharp time. Ratios above 1× favor the new engine. A gain of 1.5× means the operation takes two thirds of the previous time.

| Host | Runtime | NPY/NS before | NPY/NS after | Gain | Median gain | Forward | Reverse |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| worker1 | .NET 8 | 1.193× | 1.917× | **1.61×** | 1.56× | 1.60× | 1.60× |
| worker1 | .NET 10 | 1.220× | 1.949× | **1.60×** | 1.64× | 1.60× | 1.58× |
| local | .NET 8 | 1.117× | 3.495× | **3.13×** | 3.02× | 2.99× | 3.09× |
| local | .NET 10 | 1.108× | 3.398× | **3.07×** | 2.80× | 2.78× | 3.02× |

### Per-function geomeans

Each cell gives **gain · final NPY/NS** across all three sizes.

| Function | Worker1 .NET 8 | Worker1 .NET 10 | Local .NET 8 | Local .NET 10 |
| --- | ---: | ---: | ---: | ---: |
| `sin` | 1.94× · 1.83× | 1.82× · 1.84× | 2.46× · 3.06× | 2.77× · 3.30× |
| `cos` | 1.79× · 1.75× | 1.79× · 1.80× | 2.88× · 3.16× | 2.39× · 2.63× |
| `arctan` | 1.19× · 2.21× | 1.25× · 2.24× | 4.33× · 4.42× | 4.36× · 4.50× |

### Second dense measurement

A second run started fresh processes, reversed the framework order, and ran the reverse direction first. Each direction used nine measured rounds at 12 ms after warm-up. The two runs stay separate. All per-size times below come from the primary run.

| Host | Runtime | Gain | Median gain | Final NPY/NS | Beat baseline | Beat NumPy |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| worker1 | .NET 8 | 1.632× | 1.557× | 1.949× | 9/9 | 9/9 |
| worker1 | .NET 10 | 1.604× | 1.623× | 1.946× | 9/9 | 9/9 |
| local | .NET 8 | 3.508× | 3.027× | 3.508× | 9/9 | 9/9 |
| local | .NET 10 | 3.118× | 2.704× | 3.431× | 9/9 | 9/9 |

### Public API time

Each cell gives **old → new milliseconds · gain**. The managed timer includes allocation and release of the result. Input preparation is outside the timed call.

| Size | Operation | Worker1 .NET 8 | Worker1 .NET 10 | Local .NET 8 | Local .NET 10 |
| --- | --- | ---: | ---: | ---: | ---: |
| 10M | `sin` | 246.12 → 124.82 · 1.97× | 235.14 → 118.09 · 1.99× | 120.39 → 38.26 · 3.15× | 122.36 → 33.75 · 3.63× |
| 10M | `cos` | 252.93 → 132.71 · 1.91× | 226.79 → 119.64 · 1.90× | 117.36 → 35.06 · 3.35× | 130.28 → 51.09 · 2.55× |
| 10M | `arctan` | 121.31 → 108.63 · 1.12× | 114.04 → 90.56 · 1.26× | 153.44 → 26.63 · 5.76× | 179.47 → 24.70 · 7.27× |
| 100K | `sin` | 3.031 → 1.234 · 2.46× | 2.335 → 1.182 · 1.98× | 0.997 → 0.357 · 2.79× | 1.049 → 0.331 · 3.17× |
| 100K | `cos` | 2.271 → 1.209 · 1.88× | 2.261 → 1.191 · 1.90× | 1.145 → 0.330 · 3.47× | 1.079 → 0.346 · 3.12× |
| 100K | `arctan` | 1.160 → 0.938 · 1.24× | 1.127 → 0.908 · 1.24× | 1.468 → 0.248 · 5.91× | 1.371 → 0.247 · 5.55× |
| 1K | `sin` | 0.0179 → 0.0119 · 1.50× | 0.0177 → 0.0115 · 1.54× | 0.0063 → 0.0037 · 1.69× | 0.0064 → 0.0035 · 1.84× |
| 1K | `cos` | 0.0179 → 0.0111 · 1.61× | 0.0176 → 0.0111 · 1.59× | 0.0073 → 0.0036 · 2.06× | 0.0060 → 0.0035 · 1.72× |
| 1K | `arctan` | 0.0118 → 0.0096 · 1.24× | 0.0121 → 0.0096 · 1.26× | 0.0073 → 0.0031 · 2.38× | 0.0063 → 0.0031 · 2.05× |

### Relative to NumPy at 10M

Each cell gives the **NPY/NS ratio before → after**.

| Operation | Worker1 .NET 8 | Worker1 .NET 10 | Local .NET 8 | Local .NET 10 |
| --- | ---: | ---: | ---: | ---: |
| `sin` | 1.07× → 2.10× | 1.01× → 2.02× | 1.17× → 3.69× | 1.12× → 4.05× |
| `cos` | 0.94× → 1.78× | 1.01× → 1.91× | 1.08× → 3.63× | 1.04× → 2.66× |
| `arctan` | 2.13× → 2.37× | 1.93× → 2.44× | 1.17× → 6.72× | 1.00× → 7.30× |

## Views and edge cases

The 39 view cases per host and runtime combine each operation with 13 layouts of 65 × 1,025 elements. They cover C and Fortran order, transpose, offset, step, both reversal axes, read-only input, alignment disabled, odd-byte addresses and row, column and scalar broadcasts. The 60 separate controls include tails at 511–513, restricted intervals, sorted and repeated data, tiny inputs, late and sparse exceptions, random bit patterns, extreme exponents, interval cutoffs, grid boundaries and wide ranges. The final column counts primary gains below 0.95× among all 108 timed cases per platform.

| Host | Runtime | View gain | View NPY/NS | Control gain | Control NPY/NS | Below 0.95× |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| worker1 | .NET 8 | 1.54× | 3.81× | 1.25× | 1.43× | 0 |
| worker1 | .NET 10 | 1.55× | 3.88× | 1.24× | 1.45× | 0 |
| local | .NET 8 | 2.72× | 6.05× | 1.82× | 1.87× | 11 |
| local | .NET 10 | 2.80× | 7.03× | 1.80× | 1.93× | 5 |

### Follow-up measurements

16 of 432 paired timings were below 0.95× on the first measurement. Each received 21 more rounds per order. The table retains the original gain. No follow-up was below 0.95× on all four measures.

| Host | Runtime | ID | Operation | Input | Primary | Repeat | Median | Forward | Reverse |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| local | .NET 8 | 14 | `sin` | column | 0.909× | 1.027× | 0.940× | 0.967× | 1.027× |
| local | .NET 8 | 136 | `sin` | cutoffs | 0.942× | 0.941× | 0.950× | 0.942× | 0.941× |
| local | .NET 8 | 165 | `cos` | row | 0.936× | 1.004× | 1.026× | 1.022× | 1.004× |
| local | .NET 8 | 166 | `cos` | column | 0.932× | 1.055× | 0.981× | 0.971× | 1.055× |
| local | .NET 8 | 200 | `cos` | tail | 0.921× | 0.971× | 1.029× | 1.019× | 0.971× |
| local | .NET 8 | 272 | `cos` | payloads | 0.947× | 1.073× | 1.017× | 0.993× | 1.073× |
| local | .NET 8 | 276 | `cos` | extreme | 0.910× | 1.075× | 1.029× | 1.117× | 1.075× |
| local | .NET 8 | 292 | `cos` | poles | 0.872× | 1.000× | 0.978× | 1.000× | 0.984× |
| local | .NET 8 | 318 | `arctan` | column | 0.911× | 0.985× | 1.004× | 1.000× | 0.985× |
| local | .NET 8 | 352 | `arctan` | tail | 0.942× | 0.954× | 1.008× | 0.954× | 0.980× |
| local | .NET 8 | 424 | `arctan` | payloads | 0.946× | 0.952× | 1.008× | 0.952× | 1.009× |
| local | .NET 10 | 116 | `sin` | bits | 0.940× | 1.005× | 1.006× | 1.005× | 1.037× |
| local | .NET 10 | 124 | `sin` | extreme | 0.932× | 0.999× | 0.981× | 0.999× | 0.987× |
| local | .NET 10 | 132 | `sin` | folds | 0.929× | 0.971× | 1.057× | 0.971× | 1.048× |
| local | .NET 10 | 200 | `cos` | tail | 0.933× | 0.975× | 1.003× | 0.975× | 1.006× |
| local | .NET 10 | 428 | `arctan` | extreme | 0.937× | 0.949× | 1.007× | 0.918× | 1.039× |

The two local cases still below 0.95× on the repeat received four additional runs of 31 rounds in alternating orders. Each run also compared the frozen baseline against itself. The pooled measurements did not reproduce a 5% loss.

| Input | Primary | Repeat | 124-round gain | 124-round median gain | Baseline vs itself |
| --- | ---: | ---: | ---: | ---: | ---: |
| .NET 8 `sin` near cutoffs | 0.942× | 0.941× | 1.025× | 0.990× | 0.993× |
| .NET 10 `arctan` extreme exponents | 0.937× | 0.949× | 1.013× | 0.997× | 1.000× |

Some control inputs still favor NumPy. For example, near the sine cutoffs the longer local .NET 8 measurement gave 0.771× NumPy speed. These controls are separate from the dense scores.

The first prototype evaluated both trigonometric polynomials on narrow Windows inputs. The new loop evaluates only the requested polynomial until the first vector leaves that interval. An intermediate version sent entire runs of tiny values through scalar repairs. The final dispatch uses the ordinary contiguous loop for such runs. Mixed cutoffs and batches near quadrant boundaries can also favor scalar math.

## Implementation

- **Worker1** has AVX without AVX2 or FMA. Sin and cos share a reduction to a sine grid with spacing 1/128. The nearest point supplies a split sine value and a cosine value for a small angle addition. Arctan selects a 1/32 grid directly from the argument. This avoids computing the general two-input arctan2 quotient just to select a bin. The [read-only tables](../../src/NumSharp.Core/Backends/Kernels/DoubleAngleFour.Tables.cs) contain 1,120 doubles, or 8,960 bytes of values. The tables are embedded as read-only data. Independent 180-digit recomputation matched every stored binary64 value.
- **Rounding on Linux** uses the low part of the final sum and a margin for local reduction error. The arctan guard reserves more room up to magnitude 1, following the different error estimates in [glibc's atan implementation](https://github.com/bminor/glibc/blob/glibc-2.41/sysdeps/ieee754/dbl-64/s_atan.c). This reduced scalar rechecks from about 17% to 10% in the ordinary-range trial. Host probes restrict dispatch to compatible arithmetic. Uncertain arguments go to scalar libm.
- **Windows** uses AVX2 and FMA. Sin and cos reduce by π/2 and preserve the direct and reduced rounding orders. Arctan folds five intervals to a common rational approximation, then adds a split offset. These paths adapt [AMD AOCL-LibM trigonometric arithmetic](https://github.com/amd/aocl-libm-ose/blob/155b5ab00879dd0d4fcf89aa602415ced5546218/src/isa/avx2/include/trig_func.h) and [atan](https://github.com/amd/aocl-libm-ose/blob/155b5ab00879dd0d4fcf89aa602415ced5546218/src/ref/atan.c). The [notice](../../src/NumSharp.Core/THIRD-PARTY-NOTICES.txt) ships with the assembly.
- **Shared dispatch** uses fresh outputs, groups repairs in tiles of up to 512 values, and handles partial vectors with the original scalar functions. It preserves broadcast reuse, existing wide and scalar fallbacks and result-type selection. The new paths serve the allocating float64 inner loops and eligible strided runs. They introduce no native dependency.

## Verification

Each machine compared 456 cases per runtime against its own NumPy 2.5.4 installation and a second live replay with NumPy 2.4.2. All 1,824 cases on each NumPy version matched byte for byte. Both managed versions agreed on shape, dtype, output bytes, strides and flags. The runtime pair agreed on the same host. Individual libm bits may differ between hosts.

The [angle tests](../../test/NumSharp.Tests/Math/DoubleAsinTests.cs) and [evaluation tests](../../test/NumSharp.Tests/Backends/Iterators/NDEvaluateRouteTests.cs) cover type selection across the 15 supported types, raw-bit comparisons, grid midpoints and neighbors, folds, small-to-large transitions, tails, signed zeros, NaN payloads, subnormals, masks, aliased output, and strided views ending at the last buffer element. The direct-kernel stress test compared 67,104,896 scalar results per function, host and runtime. All 805,258,752 sampled results matched.

| Gate | Local .NET 8 | Local .NET 10 | Worker1 .NET 8 | Worker1 .NET 10 |
| --- | ---: | ---: | ---: | ---: |
| Focused tests | 38 passed | 38 passed | 37 passed, 1 skipped | 37 passed, 1 skipped |
| Reduced instruction set | 37 passed | 37 passed | 37 passed | 37 passed |
| Hardware intrinsics disabled | 37 passed | 37 passed | 37 passed | 37 passed |
| Full unit CI filter | 25,283 passed, 284 skipped | 25,289 passed, 284 skipped | Focused only | Focused only |
| FuzzMatrix | 314 passed, 14 skipped | 314 passed, 14 skipped | 285 passed, 43 skipped | 285 passed, 43 skipped |

The first final-build .NET 8 CI run had one failure in the pre-existing wall-clock test `T2_NonZero_Is_Much_Slower_Than_NumPy`. Its fastest batch was 48 ms against a 32 ms ceiling. The test passed three isolated reruns. The table reports the successful full CI rerun with the same binary, filter and time limit.

The Windows focused and check-only runs used guard pages. The dispatch inventory is specific to Windows AVX2, so it skips Linux and is omitted from reduced and scalar instruction runs. The reduced runs disabled AVX2 and FMA on Windows and AVX on worker1. The CI unit filter excludes OpenBugs and HighMemory. The intermediate oracle runs were stopped when the tiny-input dispatch changed. Only the final assembly hashes and complete runs count above. All 36 Python harness tests passed, and the earlier angle fixtures reproduced 864 local comparisons. The Release package was checked against the tested binaries and third-party notice.

## Reproduction

Follow the [paired commands](../../benchmark/layout/groups/README.md#dense-float64-sin-cos-and-arctan) with the [case generator](../../benchmark/layout/groups/dense_angles.py), [verifier](../../benchmark/layout/groups/summarize_dense_hyperbolic.py) and [second-version replay](../../benchmark/layout/groups/replay_dense_hyperbolic.py). The Windows i9-13900K ran .NET 8.0.34 and 10.0.1 on CPUs 2 and 4. The Linux Xeon E5-2690 v2 ran .NET 8.0.22 and 10.0.15 on CPUs 6 and 8. Each runtime used identical managed probes and DLLs across hosts. Worker2's dashboard was left untouched.

All three processes share the same two CPUs. Windows used AboveNormal priority for all three because of concurrent local work. Tiered compilation, ReadyToRun and threaded math were disabled for timings. Every timed case passed its correctness check first. The runner discards three warm-up batches, rotates NumPy and the two managed builds, and reverses both process order and case order in the second pass. Each direction uses 11 rounds targeting 12 ms per batch for dense inputs and seven rounds at 5 ms for views and controls. Reported times are the best warmed per-call measurements across both directions. The ledger includes the ratio of medians and separate gains for each direction.
