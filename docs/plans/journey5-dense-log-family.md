# Dense float64 exp2, log2, log10 and log1p

**2026-12-24.** The main bottleneck was `exp2` on worker1. It ran at 0.26× NumPy speed. `log2` and `log10` were close to NumPy speed, with several slower sizes. `log1p` already led NumPy but benefited from the same reduction as `log`.

The baseline is `journey5` at `161981c9`, including Project D. The optimized engine is `db455f54` on `perf/j5-f64-dense-log-family`. The benchmark changes are in `eb78d53b`. See the [2,432-case ledger](journey5-dense-log-family.csv) for the flags, output hashes, two NumPy comparisons, primary measurements and repeats.

## Status

| Work | Result |
| --- | --- |
| Measure current float64 behavior | Complete. Both hosts, .NET 8 and 10, three dense sizes and 13 layouts. |
| Speed up the four kernels | Complete on the performance branch. Worker1's dense geomean moved from 0.76–0.77× to 2.02–2.05× NumPy speed. |
| Verify the results | The new engine matched every output byte from the previous engine across the measured cases. The NumPy differences are recorded below. |
| Confirm timings | All 48 dense cases beat NumPy and the previous engine in the primary run. 47 did so on confirmation. A longer targeted measurement found a 1.19× gain for the remaining case. |
| Run unit tests and the FuzzMatrix oracle | Complete. Both local CI reruns and all four FuzzMatrix runs passed with zero failures. |

## Dense results

Each geomean gives the twelve cases equal weight. **NPY/NS** divides NumPy time by NumSharp time. **Gain** divides previous engine time by new engine time. Larger ratios favor NumSharp. The median gain is the ratio of median times.

| Host and runtime | NPY/NS before | NPY/NS after | Gain | Median gain | Forward | Reverse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Worker1 .NET 8 | 0.760× | 2.016× | **2.65×** | 2.44× | 2.55× | 2.42× |
| Worker1 .NET 10 | 0.767× | 2.046× | **2.67×** | 2.67× | 2.63× | 2.62× |
| Local .NET 8 | 1.134× | 2.182× | **1.92×** | 1.95× | 2.00× | 1.86× |
| Local .NET 10 | 1.169× | 2.374× | **2.03×** | 2.01× | 1.99× | 2.05× |

### Before optimization

These are the paired baseline NPY/NS geomeans for each function across 1K, 100K and 10M elements. An earlier screen also put `exp2` at 0.26× on worker1. The paired measurements below use the same NumPy timings for the two engines.

| Host and runtime | exp2 | log2 | log10 | log1p |
| --- | ---: | ---: | ---: | ---: |
| Worker1 .NET 8 | 0.263× | 1.015× | 0.970× | 1.290× |
| Worker1 .NET 10 | 0.265× | 0.997× | 1.004× | 1.303× |
| Local .NET 8 | 1.131× | 1.252× | 1.019× | 1.148× |
| Local .NET 10 | 1.072× | 1.133× | 1.244× | 1.234× |

### After optimization

Each cell gives **gain · final NPY/NS** for one operation and runtime across all three sizes.

| Operation | Worker1 .NET 8 | Worker1 .NET 10 | Local .NET 8 | Local .NET 10 |
| --- | ---: | ---: | ---: | ---: |
| `exp2` | 7.23× · 1.90× | 7.12× · 1.89× | 1.28× · 1.44× | 1.28× · 1.37× |
| `log2` | 1.73× · 1.76× | 1.75× · 1.75× | 2.00× · 2.51× | 2.48× · 2.81× |
| `log10` | 1.85× · 1.80× | 1.82× · 1.83× | 2.21× · 2.25× | 2.18× · 2.71× |
| `log1p` | 2.13× · 2.75× | 2.22× · 2.90× | 2.42× · 2.78× | 2.47× · 3.05× |

### Time per public call

Each cell gives **old → new milliseconds · gain**. Managed timing includes allocation and release of the result. Input generation is outside the timer.

| Size | Operation | Worker1 .NET 8 | Worker1 .NET 10 | Local .NET 8 | Local .NET 10 |
| --- | --- | ---: | ---: | ---: | ---: |
| 10M | `exp2` | 302.38 → 40.11 · 7.54× | 299.52 → 40.51 · 7.39× | 40.06 → 31.71 · 1.26× | 38.19 → 32.19 · 1.19× |
| 10M | `log2` | 115.97 → 66.02 · 1.76× | 117.88 → 66.61 · 1.77× | 45.70 → 22.80 · 2.00× | 76.71 → 29.87 · 2.57× |
| 10M | `log10` | 145.39 → 75.53 · 1.92× | 141.72 → 75.17 · 1.89× | 38.08 → 21.90 · 1.74× | 49.77 → 22.70 · 2.19× |
| 10M | `log1p` | 124.06 → 56.77 · 2.19× | 123.62 → 53.80 · 2.30× | 45.08 → 19.04 · 2.37× | 61.90 → 24.48 · 2.53× |
| 100K | `exp2` | 3.029 → 0.399 · 7.59× | 3.019 → 0.405 · 7.45× | 0.377 → 0.256 · 1.47× | 0.344 → 0.285 · 1.21× |
| 100K | `log2` | 1.160 → 0.662 · 1.75× | 1.179 → 0.665 · 1.77× | 0.450 → 0.218 · 2.07× | 0.735 → 0.292 · 2.52× |
| 100K | `log10` | 1.456 → 0.770 · 1.89× | 1.420 → 0.765 · 1.86× | 0.378 → 0.148 · 2.55× | 0.506 → 0.219 · 2.31× |
| 100K | `log1p` | 1.239 → 0.564 · 2.19× | 1.246 → 0.576 · 2.16× | 0.446 → 0.179 · 2.49× | 0.636 → 0.238 · 2.67× |
| 1K | `exp2` | 0.0310 → 0.0047 · 6.60× | 0.0308 → 0.0047 · 6.56× | 0.0039 → 0.0035 · 1.12× | 0.0041 → 0.0028 · 1.46× |
| 1K | `log2` | 0.0123 → 0.0073 · 1.68× | 0.0127 → 0.0074 · 1.72× | 0.0049 → 0.0025 · 1.94× | 0.0078 → 0.0033 · 2.34× |
| 1K | `log10` | 0.0154 → 0.0088 · 1.75× | 0.0148 → 0.0085 · 1.74× | 0.0042 → 0.0017 · 2.43× | 0.0056 → 0.0027 · 2.04× |
| 1K | `log1p` | 0.0131 → 0.0065 · 2.03× | 0.0131 → 0.0059 · 2.21× | 0.0051 → 0.0021 · 2.42× | 0.0068 → 0.0030 · 2.23× |

### Independent confirmation

Fresh processes ran .NET 8 first and the reverse direction first. Each direction used nine measured rounds at 12 ms per batch. The confirmation is separate from the primary numbers.

| Host and runtime | Gain | Median gain | Final NPY/NS | Beat baseline | Beat NumPy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Worker1 .NET 8 | 2.372× | 2.790× | 1.940× | 12/12 | 12/12 |
| Worker1 .NET 10 | 2.630× | 2.506× | 2.020× | 12/12 | 12/12 |
| Local .NET 8 | 2.092× | 2.121× | 2.428× | 12/12 | 12/12 |
| Local .NET 10 | 1.864× | 1.867× | 2.047× | 11/12 | 12/12 |

The local .NET 10 confirmation for 10M `exp2` values measured 40.57 → 54.25 ms by minimum time, a 0.748× gain. The median gain was 1.062×. The two orders gave substantially different absolute times. Four further runs of 31 rounds each alternated order, pairing each with a baseline-against-itself control. All four measured a speedup. Across 124 rounds the times were 38.55 → 32.41 ms. The self-comparison measured 0.997×. This supports a gain with noticeable sensitivity to concurrent load.

## Layouts and controls

Each host and runtime has 52 view timings and 80 controls separate from the dense scores. The layouts are C, F, transpose, offset, step, reverse, outer reverse, read-only, alignment flag off, byte-unaligned, row broadcast, column broadcast and scalar broadcast. Broadcast reuse was already in the baseline. Additional checks include scalar, empty and higher-rank arrays, singleton axes, vector tails and sliced views ending at the last buffer element.

| Host and runtime | Views gain | Views NPY/NS | Controls gain | Controls NPY/NS | Gains below 0.95× |
| --- | ---: | ---: | ---: | ---: | ---: |
| Worker1 .NET 8 | 2.09× | 3.48× | 1.77× | 1.48× | 0 |
| Worker1 .NET 10 | 2.10× | 3.53× | 1.77× | 1.50× | 0 |
| Local .NET 8 | 1.78× | 4.01× | 1.48× | 1.66× | 2 |
| Local .NET 10 | 1.61× | 3.38× | 1.40× | 1.61× | 10 |

12 of 576 gains fell below 0.95×. Each received 21 more rounds per direction. The ledger keeps both sets of results.

| Host | Runtime | ID | Operation | Input | Primary | Repeat | Median | Forward | Reverse |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| local | .NET 8 | 240 | `log2` | negative | 0.948× | 0.883× | 0.990× | 0.883× | 1.013× |
| local | .NET 8 | 408 | `log10` | tiny | 0.904× | 0.995× | 1.001× | 0.995× | 1.019× |
| local | .NET 10 | 14 | `exp2` | column | 0.906× | 0.963× | 0.984× | 1.019× | 0.948× |
| local | .NET 10 | 15 | `exp2` | scalar-broadcast | 0.947× | 1.006× | 0.973× | 1.006× | 0.990× |
| local | .NET 10 | 48 | `exp2` | tail | 0.917× | 0.986× | 0.995× | 0.986× | 0.998× |
| local | .NET 10 | 120 | `exp2` | payloads | 0.949× | 0.965× | 0.982× | 0.907× | 0.965× |
| local | .NET 10 | 166 | `log2` | column | 0.947× | 0.968× | 0.949× | 0.968× | 0.975× |
| local | .NET 10 | 318 | `log10` | column | 0.909× | 1.000× | 0.988× | 1.013× | 0.985× |
| local | .NET 10 | 400 | `log10` | band | 0.867× | 0.982× | 1.041× | 0.982× | 1.003× |
| local | .NET 10 | 428 | `log10` | extreme | 0.919× | 1.010× | 0.989× | 1.010× | 1.052× |
| local | .NET 10 | 576 | `log1p` | payloads | 0.936× | 0.995× | 1.026× | 0.995× | 0.993× |
| local | .NET 10 | 596 | `log1p` | limit | 0.863× | 1.000× | 0.982× | 1.000× | 0.948× |

The table below covers the repeat that stayed below 0.95× and the conflicting dense confirmation. **Second** is the repeat for the negative-input control or the independent confirmation for the dense input. The last four columns are from the extra 124 rounds.

| Host | Runtime | ID | Operation | Input | Primary | Second | Gain | Median | NPY/NS | Baseline vs itself |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| local | .NET 8 | 240 | `log2` | negative | 0.948× | 0.883× | 1.011× | 1.001× | 0.973× | 1.005× |
| local | .NET 10 | 2 | `exp2` | official | 1.186× | 0.748× | 1.189× | 1.180× | 1.827× | 0.997× |

No loss above 5% persisted in these longer comparisons. Some exceptional inputs still favor NumPy. The slowest control per configuration appears below. The `cutoffs` profile mixes values near ±736 and ±1021 where one or more implementations use scalar handling. The `tail` case here contains 511 elements, just below the dense SIMD threshold.

| Host and runtime | Operation | Profile | Gain | NPY/NS |
| --- | --- | --- | ---: | ---: |
| Worker1 .NET 8 | `exp2` | cutoffs | 1.00× | 0.30× |
| Worker1 .NET 10 | `exp2` | cutoffs | 1.00× | 0.31× |
| Local .NET 8 | `exp2` | cutoffs | 1.00× | 0.13× |
| Local .NET 10 | `exp2` | tail | 0.92× | 0.30× |

## What changed

- **Worker1** has AVX without AVX2 or FMA. The previous float64 `exp2` loop depended on scalar `Pow(2, x)`. The new path splits both `x` and ln 2, computes the low product separately and includes it in the existing 128-bin exponential reduction. The checked range is strictly inside ±736. The arithmetic follows the unfused product and exponential stages in [glibc pow](https://github.com/bminor/glibc/blob/glibc-2.41/sysdeps/ieee754/dbl-64/e_pow.c).
- **Logarithms on worker1** share four vector loads and a transpose of the existing Arm tables. Binary logarithm uses the 64-row table and a split product with log₂(e). Common logarithm normalizes the mantissa to the same side of one as the input, then combines the natural logarithm with split log₁₀(2). See [glibc log2](https://github.com/bminor/glibc/blob/glibc-2.41/sysdeps/ieee754/dbl-64/e_log2.c) and [log10](https://github.com/bminor/glibc/blob/glibc-2.41/sysdeps/ieee754/dbl-64/e_log10.c). Explicit AVX operations avoided vector helper calls in the .NET 8 loop. Counting near-one mantissas separately from invalid inputs kept the 10M `log10` stream on the vector path.
- **Windows** uses AVX2 and FMA. The 1/256 logarithm grid has separate split values for base two and base ten. Independent 180-digit recomputation matched all 1,028 new [table entries](../../src/NumSharp.Core/Backends/Kernels/DoubleExpLogFour.BaseTables.cs). The adaptation follows AMD AOCL-LibM [log2](https://github.com/amd/aocl-libm-ose/blob/155b5ab00879dd0d4fcf89aa602415ced5546218/src/isa/avx2/masm/log2_fma3.asm) and [log10](https://github.com/amd/aocl-libm-ose/blob/155b5ab00879dd0d4fcf89aa602415ced5546218/src/isa/avx2/masm/log10_fma3.asm). The package contains the tested DLLs and the updated [notice](../../src/NumSharp.Core/THIRD-PARTY-NOTICES.txt).
- **Rounding guards** on Windows use the residual of the final addition. The `log2` path reserves 2⁻⁵⁶ absolute distance from a rounding midpoint. The new `exp2` loop shares the original polynomial and uses a 1/32 ULP margin. The older route remains available for tiny and very wide inputs. In an extra 67,108,864-input test per function and runtime, the guards rejected 57,571 `exp2` and 282,430 `log2` results per runtime that would have differed from scalar math. All accepted lanes matched. These measurements cover the two tested host libraries and are not a proof for every possible binary64 value.
- **Both hosts** retain the scalar `log1p` correction after computing `log(1+x)` and preserve the original argument when `1+x` rounds to one. The [shared dispatcher](../../src/NumSharp.Core/Backends/Kernels/DoubleExpLogFour.Bases.cs) checks the host math library and uses the previous scalar operations for rejected lanes. The kernels write disjoint outputs. The ordinary ufunc handling still owns aliases and masked writes.

## Parity

Both versions of NumSharp received identical data. Across the 2,432 checks per reference, the baseline and candidate agreed in dtype, shape, strides, flags and output bytes. The two runtimes agreed per host. Each NumPy version gave 1,904 exact cases and 528 with existing rounding or NaN bit differences. The table combines the two runtimes on each host. **Exact** counts cases out of 304. The last two columns count differing elements.

| Host | Operation | Exact | Max finite ULP | Finite differences | NaN bit differences |
| --- | --- | ---: | ---: | ---: | ---: |
| worker1 | `exp2` | 164 | 1 | 17,646 | 0 |
| worker1 | `log2` | 304 | 0 | 0 | 0 |
| worker1 | `log10` | 304 | 0 | 0 | 0 |
| worker1 | `log1p` | 14 | 1 | 1,533,742 | 1,171,200 |
| local | `exp2` | 206 | 1 | 6,176 | 0 |
| local | `log2` | 304 | 0 | 0 | 0 |
| local | `log10` | 304 | 0 | 0 | 0 |
| local | `log1p` | 304 | 0 | 0 | 0 |

The finite differences were at most one representable step. NumPy and NumSharp agreed on zero signs, infinity signs and NaN classes. NumSharp uses `Pow(2, x)` for the scalar reference to `exp2`, while NumPy calls `exp2`. On Linux the existing `log1p` model differs from glibc in rounding and NaN bits. The focused comparisons reject any drift from the baseline, require exact finite `log2` and `log10`, and use limits of one ULP for `exp2` and two for `log1p`. No oracle tolerances changed.

[Kernel tests](../../test/NumSharp.Tests/Math/DenseExpLogTests.cs) check the reduction grids and neighboring values, representable limits, signed zero, subnormals, NaN payloads, late exceptions, masks, in-place outputs and strided gaps. [Evaluation tests](../../test/NumSharp.Tests/Backends/Iterators/NDEvaluateRouteTests.cs) cover expression routing. The direct stress test compared 67,104,896 results per function, host and runtime. All **1,073,678,336** matched the scalar functions.

The 15-dtype sweep covered 4,800 calls. All results matched the prior engine. The general benchmark comparator flagged 268 existing differences from NumPy, comprising 236 Decimal comparisons against a float64 proxy, 24 Complex128 `log1p` comparisons and 8 Complex128 `exp2` nonfinite comparisons. The complex differences occurred on worker1. Char uses uint16 as the proxy. Shared-code checks preserved the original 1,824 `exp`, `expm1` and `log` results. A further 2,240 `sinh`, `cosh`, `arcsinh` and `arccosh` comparisons matched NumPy exactly.

## Gates

| Gate | Worker1 .NET 8 | Worker1 .NET 10 | Local .NET 8 | Local .NET 10 |
| --- | ---: | ---: | ---: | ---: |
| Focused | 75 passed, 2 skipped | 75 passed, 2 skipped | 77 passed | 77 passed |
| Reduced instruction set | 75 passed, 1 skipped | 75 passed, 1 skipped | 76 passed | 76 passed |
| Hardware intrinsics off | 75 passed, 1 skipped | 75 passed, 1 skipped | 76 passed | 76 passed |
| Full CI unit filter | Focused only | Focused only | 25,315 passed, 284 skipped | 25,321 passed, 284 skipped |
| FuzzMatrix | 297 passed, 40 skipped | 297 passed, 40 skipped | 323 passed, 14 skipped | 323 passed, 14 skipped |

The Windows focused and check-only runs used guard pages. The reduced configurations disabled AVX2 and FMA on Windows and AVX on worker1. The Windows-specific route inventory and the log1p grid test skip on Linux. The route inventory was omitted on restricted instruction sets. The full CI unit filter excludes OpenBugs and HighMemory. All 43 Python harness tests passed.

The first worker1 .NET 8 test host resolved the system SDK without its private .NET 8 runtime. The retry used the isolated runtime. A cached Linux complex tangent fixture also lacked two sets of keys. The committed file from `161981c9` replaced it. All 175 corpus files matched local SHA-256 hashes on both worker runtimes before the final full FuzzMatrix runs. Both worker runs passed `UnaryExtra`, `Specials`, `FuzzRandom` and `Relayout`. Platform-specific skips include the Windows unary tier on Linux. Live NumPy checks ran on both platforms.

The first local CI passes each missed the 32 ms limit in `T2_NonZero_Is_Much_Slower_Than_NumPy`, at 38 ms on .NET 8 and 39 ms on .NET 10. This timing test does not call the four functions in this study. Two of three isolated retries passed on .NET 8 and one of three on .NET 10. Both complete CI reruns passed on performance cores with the same filter, binaries and limit.

A further test on CPUs 2 and 4 ran the same assertion twice per build in alternating order. Both builds passed both .NET 8 trials. On .NET 10 the unchanged baseline missed once at 40 ms and the new assembly missed twice at 33 and 35 ms. A separate paired check of 22 warmed batches per version validated all 500,000 nonzero indices before timing. Each batch had ten calls. Best baseline → candidate times were 29.32 → 30.41 ms on .NET 8 and 24.43 → 18.43 ms on .NET 10. These results show sensitivity to load. No `nonzero` code or timing assertion changed.

The default Windows FuzzMatrix runs each passed 323 and skipped 14. In a separate process per runtime, `NUMSHARP_OPENBLAS_LIBRARY` pointed to the NumPy 2.5.4 wheel DLL whose SHA-256 matches the committed backend pin. All 13 backend-dependent tests passed there. This gives 336 distinct passing oracle tests per Windows runtime. The opt-in random soak remained skipped. The timings used the default managed engine.

## Reproduction

Follow the [benchmark instructions](../../benchmark/layout/groups/README.md#dense-float64-exp2-log2-log10-and-log1p) with the [fixture generator](../../benchmark/layout/groups/dense_exp_log.py) and [ledger verifier](../../benchmark/layout/groups/summarize_dense_exp_log.py). The matched GroupProbe builds used Windows i9-13900K CPUs 2 and 4 with .NET 8.0.34 and 10.0.1, and Linux Xeon E5-2690 v2 CPUs 6 and 8 with .NET 8.0.22 and 10.0.15. Both hosts used the same frozen Release assemblies for each framework.

NumPy 2.5.4 supplied the timing reference. NumPy 2.4.2 ran the full check-only replay. The original benchmark draws from [0, 10) for `exp2` and [1, 101) for the logarithms. Inputs, output bytes and metadata are checked before timing. All three processes share a CPU pair and equal priority, AboveNormal on Windows. Other jobs were active on both machines. Tiered compilation, ReadyToRun and threaded math were disabled during timings. Three warm-up batches preceded rotating NumPy and the two engines. Each direction measured 11 rounds of 12 ms for dense calls and seven rounds of 5 ms for layouts and controls. The primary times are minimum warmed per-call times across both directions.
