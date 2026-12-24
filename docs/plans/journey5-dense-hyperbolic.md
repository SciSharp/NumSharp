# Dense float64 hyperbolic functions

**2026-12-24.** The [preceding float64 work](journey5-float64-waves.md) was merged into journey5 at `9a78ab9f`. This study uses that integrated Release build as the frozen baseline. The hyperbolic work (engine `b032ccd7`) was integrated into journey5 by fast-forward at `385f09ab`. The [float64 angle study](journey5-dense-angles.md) uses that build as its baseline. Both machines ran the managed DefaultEngine. Worker2 was left available for the dashboard campaign.

All five functions improved at 100K and 10M on both runtimes and hosts. These measurements use continuously distributed values. They do not depend on the previous series’ repeated-value optimization.

## Status and evidence

| Work | Result |
| --- | --- |
| Integrate the earlier branch | Complete. Kept journey5's arithmetic, bitwise, promotion and clip changes. Both runtimes passed 201 focused tests on the integrated tree. |
| Match the platform arithmetic | Complete. Separate Windows and non-FMA Linux implementations passed startup checks and live NumPy comparisons. |
| Measure the public operations | Complete. [2,800 paired checks and 540 paired timings](journey5-dense-hyperbolic.csv) with two measurement orders. |
| Check difficult inputs and expression evaluation | Complete. The new tests cover log reduction boundaries, views through the final element, masked writes and `np.evaluate`. |
| Finish the revised test and oracle runs | Complete. Both runtime pairs passed FuzzMatrix. The full local CI filter and the focused checks also passed. |

## Dense performance

The geomean gives each of the 15 cases one vote. Each function has 1K, 100K and 10M elements. **Gain** is baseline time divided by new time. **NPY/NS** is NumPy time divided by NumSharp time. A ratio above 1× favors the candidate in the first comparison and NumSharp in the second.

| Host | Runtime | NPY/NS before | NPY/NS after | Gain | Median gain | Forward | Reverse | Faster cases |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| worker1 | .NET 8 | 1.014× | 2.188× | **2.16×** | 2.09× | 2.15× | 2.10× | 15/15 |
| worker1 | .NET 10 | 1.007× | 2.107× | **2.09×** | 2.07× | 2.06× | 2.08× | 15/15 |
| local | .NET 8 | 1.024× | 1.426× | **1.39×** | 1.39× | 1.40× | 1.38× | 15/15 |
| local | .NET 10 | 1.031× | 1.460× | **1.42×** | 1.42× | 1.42× | 1.38× | 14/15 |

### 10M elements

Each cell gives **old → new milliseconds · gain**. Input construction is outside the timed call. Allocation and release of the returned array are part of the managed loop.

| Function | Worker1 .NET 8 | Worker1 .NET 10 | Local .NET 8 | Local .NET 10 |
| --- | ---: | ---: | ---: | ---: |
| `arcsinh` | 315.51 → 172.63 · 1.83× | 312.89 → 187.61 · 1.67× | 127.08 → 78.89 · 1.61× | 126.05 → 77.17 · 1.63× |
| `arccosh` | 236.88 → 141.04 · 1.68× | 236.28 → 138.12 · 1.71× | 92.73 → 71.42 · 1.30× | 85.54 → 62.99 · 1.36× |
| `arctanh` | 297.26 → 91.14 · 3.26× | 295.70 → 92.16 · 3.21× | 115.92 → 72.08 · 1.61× | 112.82 → 67.01 · 1.68× |
| `sinh` | 270.89 → 83.60 · 3.24× | 268.57 → 82.27 · 3.26× | 96.91 → 67.77 · 1.43× | 83.20 → 57.09 · 1.46× |
| `cosh` | 167.55 → 100.73 · 1.66× | 167.03 → 102.22 · 1.63× | 96.43 → 68.85 · 1.40× | 80.17 → 51.73 · 1.55× |

| 10M NPY/NS after | Worker1 .NET 8 | Worker1 .NET 10 | Local .NET 8 | Local .NET 10 |
| --- | ---: | ---: | ---: | ---: |
| `arcsinh` | 1.85× | 1.69× | 1.64× | 1.66× |
| `arccosh` | 1.72× | 1.74× | 1.28× | 1.38× |
| `arctanh` | 3.33× | 3.25× | 1.65× | 1.70× |
| `sinh` | 3.28× | 3.31× | 1.37× | 1.49× |
| `cosh` | 1.68× | 1.65× | 1.31× | 1.58× |

### Size and layout controls

Each cell gives old/new speedup. The 65 layout cases combine each of the five functions with 13 layouts on 65 × 1,025 values. The 55 controls cover small tails, one sign only, near-zero inputs, isolated exceptions, late changes, arbitrary bit patterns, extreme exponents and repeated values. These two sets are reported separately from the dense score.

| Host | Runtime | 1K | 100K | 10M | Layouts | Controls |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| worker1 | .NET 8 | 2.00× | 2.26× | 2.22× | 1.80× | 1.47× |
| worker1 | .NET 10 | 1.96× | 2.15× | 2.18× | 1.77× | 1.46× |
| local | .NET 8 | 1.15× | 1.60× | 1.46× | 1.39× | 1.12× |
| local | .NET 10 | 1.17× | 1.58× | 1.53× | 1.40× | 1.12× |

| Layout | Worker1 .NET 8 | Worker1 .NET 10 | Local .NET 8 | Local .NET 10 |
| --- | ---: | ---: | ---: | ---: |
| `C` | 2.19× | 2.14× | 1.59× | 1.59× |
| `F` | 2.20× | 2.14× | 1.57× | 1.59× |
| `T` | 2.19× | 2.14× | 1.57× | 1.58× |
| `offset` | 2.15× | 2.12× | 1.56× | 1.58× |
| `step` | 2.04× | 1.98× | 1.43× | 1.45× |
| `reverse` | 2.06× | 1.99× | 1.47× | 1.52× |
| `outer-reverse` | 2.13× | 2.11× | 1.55× | 1.59× |
| `readonly` | 2.19× | 2.14× | 1.57× | 1.59× |
| `align-off` | 2.26× | 2.15× | 1.57× | 1.57× |
| `unaligned` | 2.16× | 2.12× | 1.55× | 1.53× |
| `row` | 1.00× | 1.00× | 0.99× | 0.96× |
| `column` | 0.99× | 0.99× | 0.96× | 1.00× |
| `scalar-broadcast` | 1.00× | 1.01× | 0.98× | 1.00× |

**Limits.** The Windows 1K `sinh` and `cosh` cases remain effectively flat. On local .NET 8 they scored 0.92× and 0.96× against NumPy. The only final case below 0.95× baseline across both directions, combined best and median was a row broadcast of `sinh` on local .NET 10 (0.84×). A 21-round repeat in each order gave 0.99× and 1.01×. The original measurement remains in the ledger. Background activity varied, particularly on Windows. No AVX-512 host was tested.

## What changed

- [Windows inverse functions](../../src/NumSharp.Core/Backends/Kernels/DoubleInverseHyperbolic.Four.cs) reduce four values together. They compute the correction for rounding `1 + w` explicitly and retain the host `Math.Log` for each lane. A single common formula for Windows and Linux failed last-bit checks.
- [Linux inverse functions](../../src/NumSharp.Core/Backends/Kernels/DoubleInverseHyperbolic.Four.cs) use the unfused order on AVX without FMA. The logarithm reuses the existing Arm reduction table. Splitting each reciprocal center into a high and low part once preserves the subtraction when FMA is absent. The established wide path stays in place on supported machines.
- [Forward functions](../../src/NumSharp.Core/Backends/Kernels/DoubleHyperbolic.Avx.cs) distinguish two routes in the unit interval. Worker1 evaluates the unfused exponential reduction with explicit AVX and scalar table loads. Windows calls the original CRT functions on positive magnitudes and restores the odd sign for `sinh`. A predictable sign or a short Windows run stays on the earlier path.
- The [dispatch](../../src/NumSharp.Core/Backends/Default/Math/DefaultEngine.UnaryOp.cs) checks platform, hardware and scalar results. Masked and aliased writes keep their own paths. Strided rows use the existing gather buffer. A short last tile finishes locally so the preceding tiles do not need to be repeated.
- The first implementation lost time when mixed tiny inputs required two or three repairs per vector. The opening block can now decline that work. Values around the high-word boundary above two, poles and nonfinite inputs retain scalar handling where needed.

| Near-zero control, first candidate → final gain | Worker1 .NET 8 | Worker1 .NET 10 | Local .NET 8 | Local .NET 10 |
| --- | ---: | ---: | ---: | ---: |
| `arcsinh` | 0.58× → 0.99× | 0.63× → 0.99× | 0.66× → 0.96× | 0.69× → 0.98× |
| `arctanh` | 0.62× → 1.00× | 0.62× → 0.99× | 0.75× → 1.02× | 0.72× → 0.99× |

## Parity and test gates

The branch's `numpy-version.txt` and FuzzMatrix corpus pin NumPy **2.5.4**. The live check also replayed the results against **2.4.2**, the version named in the supplied checkout guide. Both versions matched all 2,800 outputs byte for byte, including input and result metadata checks. All candidate digests also match the frozen managed baseline. Each host compares against its own NumPy wheel because the host math libraries can disagree on individual bits.

The 700 checks per host and runtime include scalars, empty axes, singletons, rank-three shapes, boundary lengths, offset views, both stride signs, read-only and alignment flags, byte misalignment and broadcast inputs. Payload tests include signed zeros, subnormals, quiet and signaling NaNs of both signs, and infinities. The [managed tests](../../test/NumSharp.Tests/Math/DenseInverseHyperbolicTests.cs) also exercise masks, in-place writes, exact high-word and logarithmic transition points, and tails ending on the last buffer element.

The first full CI-filtered run exposed a stale Windows AVX2 scalar-only list in `EveryFunction_HasAWayOfItsOwn`. The updated [route test](../../test/NumSharp.Tests/Backends/Iterators/NDEvaluateRouteTests.cs) requires the five engine routes and checks the dense expression results against the host scalar bits. A separate preliminary integration filter also selected the existing QB37 bitwise promotion test, which is marked OpenBugs and remains outside CI.

| Gate | Local .NET 8 | Local .NET 10 | Worker1 .NET 8 | Worker1 .NET 10 |
| --- | ---: | ---: | ---: | ---: |
| Focused tests | 37 passed | 37 passed | 36 passed, 1 skipped | 36 passed, 1 skipped |
| Windows guard pages with AVX2 and FMA disabled | 36 passed, 1 skipped | 36 passed, 1 skipped | — | — |
| Windows hardware intrinsics disabled | 36 passed, 1 skipped | 36 passed, 1 skipped | — | — |
| Full unit CI filter | 25,250 passed, 284 skipped | 25,256 passed, 284 skipped | Focused only | Focused only |
| FuzzMatrix | 311 passed, 14 skipped | 311 passed, 14 skipped | 282 passed, 43 skipped | 282 passed, 43 skipped |

The initial worker1 .NET 8 baseline needed the local SDK to find its private runtime and the same Fuzz corpus as .NET 10. Once those were in place, both baseline and final builds passed 282 tests and skipped 43 per runtime. The Python harness passed all 33 tests and the ledger regenerated byte for byte.

The skipped focused test describes Windows AVX2 dispatch and is platform-specific. The native Windows focused tests used guard pages. In a separate direct-kernel stress test, each enabled function matched its scalar reference on 16,777,216 inputs per runtime on each host and again with AVX2 and FMA disabled on Windows. The scalar-only run verified the new routes were disabled. There were no bit mismatches across 503,316,480 checked results.

## Reproduction

Use the [probe commands](../../benchmark/layout/groups/README.md#continuous-float64-hyperbolic-inputs) with the [case definitions](../../benchmark/layout/groups/dense_hyperbolic.py), [verifier](../../benchmark/layout/groups/summarize_dense_hyperbolic.py) and [second-version replay](../../benchmark/layout/groups/replay_dense_hyperbolic.py). Both hosts use identical baseline, candidate and probe DLLs for each framework. The local i9-13900K runs Windows .NET 8.0.34 and 10.0.1. Worker1 uses Linux on a Xeon E5-2690 v2 with AVX but no AVX2 or FMA, .NET 8.0.22 and 10.0.15.

The harness pins the Release processes to the same two physical cores on each machine and uses single-threaded math. Tiered compilation and ReadyToRun are disabled for timing. Each direction excludes three warm-ups, rotates NumPy and the two managed implementations, and uses 11 rounds targeting 12 ms for dense cases or seven rounds targeting 5 ms for views and controls. The reverse run starts with the opposite implementation order and visits cases in reverse. Each reported time is the best warmed time per call across both passes. The ledger includes median and separate direction ratios. Group figures are geomeans of individual ratios. These are targeted public-API measurements, separate from the official worker2 dashboard.
