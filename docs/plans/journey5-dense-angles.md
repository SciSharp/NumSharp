# Dense float64 arcsin, arccos and tan

**2026-12-24.** The [hyperbolic changes](journey5-dense-hyperbolic.md) were integrated into journey5 at `385f09ab`. The angle work (engine `77bf8d89`, report `b408f59f`) merged into journey5 at `5391c60e`. The [sin, cos and arctan study](journey5-dense-trig.md) uses that integrated baseline. Both machines use the managed DefaultEngine.

**All 36 dense measurements improved over the previous engine and beat the same host's NumPy.** At 10M elements, the inverse functions gained 1.57–1.68× on worker1 and 3.13–5.71× locally. Tangent gained 1.27–1.28× and 3.52–3.72× respectively.

## Status and evidence

| Work | Status |
| --- | --- |
| Integrate the dense hyperbolic work | Completed by fast-forward at `385f09ab`. |
| Accelerate the three float64 functions | Implemented on the performance branch, including the dense inner loops used by `np.evaluate` and eligible gathered rows. |
| Compare NumPy and the two managed builds | [1,728 exact checks, 408 paired timings and eight longer repeats](journey5-dense-angles.csv). Each host used both .NET 8 and .NET 10. |
| Validate dispatch, arithmetic and bounds | Passed on both hosts, including 805,258,752 direct kernel comparisons. |
| Run the CI filter and FuzzMatrix | Both local CI runs passed. All four FuzzMatrix runs passed with zero failures. |

## Dense performance

Each of the nine cases per platform has equal weight. **Gain** is the previous NumSharp time divided by the candidate time. **NPY/NS** is NumPy time divided by NumSharp time. Higher is better for both ratios. A value over 1× in the NPY/NS columns means NumSharp was faster.

| Host | Runtime | NPY/NS before | NPY/NS after | Gain | Median gain | Forward | Reverse |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| worker1 | .NET 8 | 0.993× | 1.359× | **1.37×** | 1.36× | 1.37× | 1.36× |
| worker1 | .NET 10 | 1.017× | 1.353× | **1.33×** | 1.30× | 1.28× | 1.34× |
| local | .NET 8 | 1.144× | 3.925× | **3.43×** | 3.20× | 3.09× | 3.48× |
| local | .NET 10 | 1.259× | 4.143× | **3.29×** | 3.27× | 3.32× | 3.21× |

### Per-function geomeans

Each cell gives **gain · final NPY/NS** across 1K, 100K and 10M inputs. All twelve combinations of operation, host and runtime exceeded 1× against NumPy.

| Function | Worker1 .NET 8 | Worker1 .NET 10 | Local .NET 8 | Local .NET 10 |
| --- | ---: | ---: | ---: | ---: |
| `arcsin` | 1.46× · 1.41× | 1.40× · 1.43× | 3.04× · 4.55× | 3.15× · 5.20× |
| `arccos` | 1.44× · 1.43× | 1.37× · 1.40× | 4.44× · 4.47× | 3.91× · 4.35× |
| `tan` | 1.22× · 1.24× | 1.22× · 1.24× | 3.00× · 2.97× | 2.89× · 3.14× |

### Public API time by size

Each cell gives **old → new milliseconds · gain**. The timer includes result allocation and managed disposal. Input generation is outside the measurement.

| Size | Function | Worker1 .NET 8 | Worker1 .NET 10 | Local .NET 8 | Local .NET 10 |
| --- | --- | ---: | ---: | ---: | ---: |
| 10M | `arcsin` | 181.95 → 108.26 · 1.68× | 175.06 → 108.46 · 1.61× | 71.57 → 22.86 · 3.13× | 78.51 → 21.29 · 3.69× |
| 10M | `arccos` | 181.30 → 108.84 · 1.67× | 175.26 → 111.55 · 1.57× | 122.65 → 21.49 · 5.71× | 113.45 → 23.52 · 4.82× |
| 10M | `tan` | 255.37 → 201.35 · 1.27× | 254.49 → 199.34 · 1.28× | 143.23 → 38.50 · 3.72× | 130.88 → 37.20 · 3.52× |
| 100K | `arcsin` | 1.794 → 1.097 · 1.64× | 1.742 → 1.093 · 1.59× | 0.744 → 0.193 · 3.86× | 0.746 → 0.187 · 3.99× |
| 100K | `arccos` | 1.791 → 1.087 · 1.65× | 1.729 → 1.117 · 1.55× | 1.201 → 0.212 · 5.68× | 1.220 → 0.209 · 5.85× |
| 100K | `tan` | 2.555 → 2.010 · 1.27× | 2.554 → 2.000 · 1.28× | 1.294 → 0.386 · 3.35× | 1.242 → 0.379 · 3.28× |
| 1K | `arcsin` | 0.0126 → 0.0112 · 1.12× | 0.0117 → 0.0109 · 1.07× | 0.0053 → 0.0023 · 2.32× | 0.0049 → 0.0023 · 2.12× |
| 1K | `arccos` | 0.0126 → 0.0115 · 1.09× | 0.0120 → 0.0113 · 1.06× | 0.0071 → 0.0026 · 2.70× | 0.0056 → 0.0026 · 2.12× |
| 1K | `tan` | 0.0216 → 0.0191 · 1.13× | 0.0218 → 0.0195 · 1.12× | 0.0093 → 0.0043 · 2.15× | 0.0085 → 0.0041 · 2.10× |

### At 10M elements relative to NumPy

Each cell gives the NPY/NS ratio before and after the change.

| Function | Worker1 .NET 8 | Worker1 .NET 10 | Local .NET 8 | Local .NET 10 |
| --- | ---: | ---: | ---: | ---: |
| `arcsin` | 1.00× → 1.68× | 1.03× → 1.65× | 1.97× → 6.18× | 1.88× → 6.92× |
| `arccos` | 1.03× → 1.71× | 1.05× → 1.66× | 1.07× → 6.11× | 1.28× → 6.19× |
| `tan` | 1.03× → 1.31× | 1.02× → 1.31× | 1.04× → 3.88× | 1.20× → 4.22× |

## Layouts and edge cases

The 39 layout cases combine each function with 13 views of 65 × 1,025 values. They cover C and Fortran order, transpose, offset, step, both reversal axes, read-only, alignment disabled, an odd byte address and row, column and scalar broadcasts. The 54 controls cover tails at 511–513, restricted intervals, sorted and repeated inputs, sparse and late exceptions, arbitrary bit patterns, extreme exponents, folds, cutoffs and poles. These groups are separate from the dense score. The final column counts primary timings below 0.95× out of all 102 timed cases per platform.

| Host | Runtime | Layout gain | Layout NPY/NS | Control gain | Control NPY/NS | Below 0.95× |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| worker1 | .NET 8 | 1.35× | 2.85× | 1.16× | 1.48× | 0 |
| worker1 | .NET 10 | 1.33× | 2.86× | 1.14× | 1.49× | 0 |
| local | .NET 8 | 2.90× | 7.63× | 2.08× | 2.89× | 2 |
| local | .NET 10 | 2.90× | 7.77× | 1.98× | 2.85× | 6 |

The initial worker1 trial slowed tiny `arccos` inputs and tangent inputs around folds and cutoffs. The final probe declines tiny batches on that host and accounts for the cost of repairing tangent reductions. The resulting .NET 10 ratios were 1.000×, 0.993× and 0.999×. A routing test also caught a trial that mistook identical four-element blocks for a constant input. It now checks the magnitudes against a single element, so alternating values can still enter the vector loop.

### Local repeats

Every first-pass gain under 0.95× received 21 additional warmed rounds per order. The primary results retain the original samples. No repeat fell below 0.95× on all four measures.

| Runtime | ID | Operation | Input | Primary | Repeat | Median | Forward | Reverse |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| .NET 8 | 13 | `arcsin` | row | 0.946× | 0.947× | 0.981× | 0.965× | 0.902× |
| .NET 8 | 116 | `arcsin` | bits | 0.930× | 1.077× | 1.002× | 1.067× | 1.077× |
| .NET 10 | 120 | `arcsin` | payloads | 0.903× | 1.076× | 0.994× | 1.084× | 1.068× |
| .NET 10 | 128 | `arcsin` | repeated | 0.933× | 1.082× | 1.029× | 1.067× | 1.127× |
| .NET 10 | 260 | `arccos` | bits | 0.908× | 0.986× | 0.986× | 0.986× | 1.007× |
| .NET 10 | 272 | `arccos` | repeated | 0.889× | 1.067× | 1.019× | 1.080× | 1.049× |
| .NET 10 | 284 | `arccos` | poles | 0.872× | 0.998× | 1.014× | 0.998× | 0.990× |
| .NET 10 | 380 | `tan` | lower | 0.884× | 0.988× | 1.006× | 1.083× | 0.944× |

The .NET 8 row broadcast had the lowest repeat gain. This case uses the pre-existing broadcast reuse path. Four additional runs in forward, reverse, reverse, forward order gave 0.980× pooled gain and 0.982× median gain across 124 rounds. Repeating the same procedure with the baseline on both sides gave 0.982× and 1.000×. The evidence does not establish a gain for this case. The local machine was busy during the study. The ledger includes both run directions and the medians.

## Implementation

Worker1 supports AVX and lacks AVX2 and FMA. Four doubles share a polynomial evaluation. The inverse functions fold at |x| = 1/2 and keep the low part of the square root. Tangent reduces moderate arguments by a multiple of π/4 and reconstructs the result with a compensated division. Splitting a double into high and low parts recovers product rounding error without FMA. The leading root and quotient use double precision. The approximate reciprocal only scales a low correction. Values near a rounding boundary take the original scalar path.

On Windows AVX2 with FMA, the two inverse functions share a rational approximation. Tangent reduces by π/2 and folds the outer region again. The final operation order matters for bit parity. The implementation adapts the [AMD AOCL-LibM reference functions](https://github.com/amd/aocl-libm-ose/tree/155b5ab00879dd0d4fcf89aa602415ced5546218/src/ref) and [AVX2 reduction](https://github.com/amd/aocl-libm-ose/blob/155b5ab00879dd0d4fcf89aa602415ced5546218/src/isa/avx2/include/trig_func.h). The [third-party notice](../../src/NumSharp.Core/THIRD-PARTY-NOTICES.txt) ships in the NuGet package. The code adds no native dependency.

The engine checks the host arithmetic before dispatch. The driver writes a tile of up to 512 values to a fresh output, records the lanes requiring scalar evaluation, then repairs those lanes together. This avoids alternating between scalar and vector code at each vector on .NET 8. Large tangent arguments (|x| ≥ 8), ambiguous reductions, invalid domains and exceptional values use the host function. The initial probe can decline a whole run. A later strided tile finishes its own values. Broadcast reuse, the pre-existing wide Linux paths and other result dtypes keep their existing dispatch.

## Verification

The branch uses NumPy **2.5.4** for its live comparison and FuzzMatrix corpus. A second, independent replay used **2.4.2**, the version in the checkout guide. Each version matched all 1,728 host-specific results byte for byte, including signed zeros and NaN payloads. Both runtimes matched their frozen baselines. Within each host, all 432 input and output hashes and array metadata matched across .NET 8 and .NET 10. The verifier checks shape, dtype, strides, flags and input and output hashes. The two hosts can differ in their scalar libm answers, so each compares to its own NumPy installation.

The 432 checked cases per host and runtime include scalars, empty axes, singletons, 3D shapes, interval boundaries, subnormals, infinities, signaling and quiet NaNs and partial tiles. [Managed tests](../../test/NumSharp.Tests/Math/DoubleAsinTests.cs) cover the 15 result-type routes, odd tails, masked writes, output aliases, views ending at the last buffer element and late invalid rows. The [evaluation tests](../../test/NumSharp.Tests/Backends/Iterators/NDEvaluateRouteTests.cs) check host bits for the staged expression path. Each enabled kernel separately matched 67,104,896 scalar results per platform. These tests cover sampled binary64 inputs.

| Gate | Local .NET 8 | Local .NET 10 | Worker1 .NET 8 | Worker1 .NET 10 |
| --- | ---: | ---: | ---: | ---: |
| Focused tests | 21 passed | 21 passed | 20 passed, 1 skipped | 20 passed, 1 skipped |
| Reduced instruction set | 20 passed | 20 passed | 20 passed | 20 passed |
| Hardware intrinsics off | 20 passed | 20 passed | 20 passed | 20 passed |
| Full unit CI filter | 25,258 passed, 284 skipped | 25,264 passed, 284 skipped | Focused only | Focused only |
| FuzzMatrix | 311 passed, 14 skipped | 311 passed, 14 skipped | 282 passed, 43 skipped | 282 passed, 43 skipped |

Windows ran the focused suite and the check-only benchmark with guard pages. The Windows AVX2 dispatch inventory skips Linux and was omitted from the reduced-instruction and scalar runs. Windows disabled AVX2 and FMA together for the reduced run. Linux disabled AVX. The CI filter excludes OpenBugs and HighMemory. The 35 Python harness tests passed. The shared verifier also regenerated the preceding hyperbolic CSV byte for byte. A Release pack check verified the third-party notice and both tested assemblies inside the NuGet archive.

## Reproduction

Follow the [paired commands](../../benchmark/layout/groups/README.md#dense-float64-arcsin-arccos-and-tan) with the [angle cases](../../benchmark/layout/groups/dense_angles.py), [ledger verifier](../../benchmark/layout/groups/summarize_dense_hyperbolic.py) and [second-version replay](../../benchmark/layout/groups/replay_dense_hyperbolic.py). The Windows i9-13900K ran .NET 8.0.34 and 10.0.1 on CPUs 2 and 4. Worker1's Linux Xeon E5-2690 v2 ran .NET 8.0.22 and 10.0.15 on CPUs 6 and 8. Both hosts used identical Release probe and engine binaries per runtime. These are targeted managed-engine measurements and leave the worker2 dashboard untouched.

Each host pins the three timing processes to the same two CPUs. The Windows runs use AboveNormal priority for all three. The harness disables tiering, ReadyToRun and threaded math. It validates each case before timing and discards three warm-up rounds. The two directions rotate NumPy, the frozen engine and the candidate, then reverse the starting order and case order. Dense cases use 11 rounds targeting 12 ms per process in each direction. Layouts and controls use seven rounds targeting 5 ms. The repeat uses 21 rounds at 12 ms. The primary ratios compare the best warmed time per call for each side across both orders. Median gain compares the two medians. Group ratios are geometric means of per-case ratios.
