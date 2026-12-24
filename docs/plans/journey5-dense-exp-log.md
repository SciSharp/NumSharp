# Dense float64 exp, expm1 and log

**2026-12-24.** Merged the [verified sin, cos and arctan changes](journey5-dense-trig.md) into journey5 at `fbdde325`. This study compares that revision with `93737f03` on `perf/j5-f64-dense-exp-log`. The paired benchmark and verifier are in `602583b7` and `3c94f09b`.

**36 of 36 dense cases beat both the previous engine and NumPy.** An independent run confirmed every win. All 1,824 float64 cases preserved the original output bytes on each NumPy comparison. The [case ledger](journey5-dense-exp-log.csv) records both reference versions, separate timing directions, confirmations, and the results for views and unusual values.

## Status

| Work | Result |
| --- | --- |
| Integrate the preceding kernels | Complete on journey5 |
| Accelerate allocating float64 loops | Complete on the performance branch for Windows AVX2 with FMA and for Linux AVX without FMA |
| Verify rounding and dispatch | Complete. All scalar comparisons matched. The existing `expm1` differences from NumPy are recorded below. |
| Verify layouts and other dtypes | Complete. No output drift in the float64 campaign, related hyperbolic functions, or 15-dtype checks. |
| Repeat the dense benchmarks | Complete on both hosts and both runtimes |
| Unit and oracle gates | Complete with zero failures across all four oracle runs and both local CI runs |

## Dense performance

Each host and runtime has nine cases. The geomean gives equal weight to each operation and each size. **Gain** is old NumSharp time divided by new NumSharp time. **NPY/NS** is NumPy time divided by NumSharp time. Larger is faster for NumSharp. Median gain uses the ratio of the two median times.

| Host and runtime | NPY/NS before | NPY/NS after | Gain | Median gain | Forward | Reverse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Worker1 .NET 8 | 1.394× | 2.643× | **1.90×** | 1.84× | 1.90× | 1.85× |
| Worker1 .NET 10 | 1.484× | 2.474× | **1.67×** | 1.63× | 1.58× | 1.66× |
| Local .NET 8 | 0.969× | 2.560× | **2.64×** | 2.55× | 2.64× | 2.62× |
| Local .NET 10 | 1.187× | 2.541× | **2.14×** | 2.27× | 2.09× | 2.19× |

### Per-function geomeans

Each cell gives **gain · final NPY/NS** across 1K, 100K and 10M elements.

| Operation | Worker1 .NET 8 | Worker1 .NET 10 | Local .NET 8 | Local .NET 10 |
| --- | ---: | ---: | ---: | ---: |
| `exp` | 2.98× · 2.84× | 2.59× · 2.64× | 2.74× · 3.01× | 2.09× · 2.56× |
| `expm1` | 1.25× · 3.64× | 1.23× · 3.80× | 2.52× · 2.42× | 2.11× · 2.57× |
| `log` | 1.83× · 1.79× | 1.46× · 1.51× | 2.67× · 2.30× | 2.23× · 2.50× |

### Time per public call

Each cell gives **old → new milliseconds · gain**. The managed timer includes allocation and release of the result. Preparing inputs is outside the timer.

| Size | Operation | Worker1 .NET 8 | Worker1 .NET 10 | Local .NET 8 | Local .NET 10 |
| --- | --- | ---: | ---: | ---: | ---: |
| 10M | `exp` | 104.86 → 34.14 · 3.07× | 98.68 → 37.89 · 2.60× | 40.43 → 15.43 · 2.62× | 33.17 → 14.87 · 2.23× |
| 10M | `expm1` | 66.68 → 51.11 · 1.30× | 63.58 → 50.03 · 1.27× | 49.50 → 21.59 · 2.29× | 42.60 → 20.17 · 2.11× |
| 10M | `log` | 92.51 → 49.08 · 1.88× | 88.97 → 60.72 · 1.47× | 38.78 → 14.53 · 2.67× | 33.57 → 15.04 · 2.23× |
| 100K | `exp` | 1.048 → 0.332 · 3.16× | 0.982 → 0.358 · 2.74× | 0.406 → 0.136 · 2.99× | 0.342 → 0.160 · 2.13× |
| 100K | `expm1` | 0.643 → 0.510 · 1.26× | 0.604 → 0.479 · 1.26× | 0.480 → 0.179 · 2.68× | 0.411 → 0.189 · 2.18× |
| 100K | `log` | 0.910 → 0.487 · 1.87× | 0.885 → 0.594 · 1.49× | 0.393 → 0.141 · 2.79× | 0.336 → 0.146 · 2.30× |
| 1K | `exp` | 0.0111 → 0.0040 · 2.74× | 0.0107 → 0.0044 · 2.43× | 0.0044 → 0.0017 · 2.62× | 0.0038 → 0.0020 · 1.92× |
| 1K | `expm1` | 0.0068 → 0.0057 · 1.18× | 0.0065 → 0.0056 · 1.16× | 0.0052 → 0.0020 · 2.62× | 0.0045 → 0.0022 · 2.05× |
| 1K | `log` | 0.0098 → 0.0056 · 1.74× | 0.0095 → 0.0067 · 1.41× | 0.0043 → 0.0017 · 2.56× | 0.0037 → 0.0017 · 2.15× |

### Independent confirmation

Fresh processes ran .NET 8 first and reversed the case and engine order first. Each direction had nine measured rounds at 12 ms per batch. Confirmation data are separate from the primary times.

| Host and runtime | Gain | Median gain | Final NPY/NS | Beat baseline | Beat NumPy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Worker1 .NET 8 | 1.862× | 1.683× | 2.582× | 9/9 | 9/9 |
| Worker1 .NET 10 | 1.699× | 1.642× | 2.465× | 9/9 | 9/9 |
| Local .NET 8 | 2.757× | 2.712× | 2.421× | 9/9 | 9/9 |
| Local .NET 10 | 2.090× | 2.189× | 2.354× | 9/9 | 9/9 |

## Layouts and edge cases

Each host and runtime has 39 view timings and 60 control timings. These are separate from the nine dense cases. The 13 layouts are C, F, transpose, offset, stepped, reverse, outer reverse, read-only, alignment flag cleared, byte-unaligned, row broadcast, column broadcast and scalar broadcast. Large broadcast gains include reuse already present in the baseline. Checks also cover empty and scalar arrays, singleton axes, higher ranks, partial vectors, guard pages and slices ending at the buffer boundary.

| Host and runtime | Views gain | Views NPY/NS | Controls gain | Controls NPY/NS | Primary gains below 0.95× |
| --- | ---: | ---: | ---: | ---: | ---: |
| Worker1 .NET 8 | 1.65× | 4.43× | 1.61× | 1.80× | 0 |
| Worker1 .NET 10 | 1.50× | 4.23× | 1.50× | 1.74× | 0 |
| Local .NET 8 | 2.29× | 4.76× | 2.05× | 1.98× | 1 |
| Local .NET 10 | 2.04× | 4.36× | 1.79× | 1.99× | 0 |

Only the local .NET 8 case with 511 elements fell below 0.95× in the first measurement. This size falls below the 512-element SIMD threshold. The repeat used 21 rounds per direction and measured 0.998×. The ledger keeps both sets of results.

| Host | Runtime | ID | Operation | Input | Primary | Repeat | Median | Forward | Reverse |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| local | .NET 8 | 200 | `expm1` | tail | 0.946× | 0.998× | 1.006× | 0.998× | 1.050× |

Some exceptional inputs still favor NumPy. The table shows the slowest control for each configuration. The limit profile alternates values near the overflow and underflow thresholds, where the scalar fallback remains necessary for this implementation.

| Host and runtime | Operation | Profile | Gain | NPY/NS |
| --- | --- | --- | ---: | ---: |
| Worker1 .NET 8 | `expm1` | limit | 1.00× | 0.21× |
| Worker1 .NET 10 | `expm1` | limit | 1.00× | 0.22× |
| Local .NET 8 | `exp` | payloads | 1.02× | 0.69× |
| Local .NET 10 | `expm1` | folds | 1.19× | 0.75× |

### What changed during measurement

- Sampling a power-of-two interval missed values near one in repeated four-lane groups of `log` inputs. Odd sample spacing on the affected paths varies the lane and avoids an expensive series of repairs. Sampling controls the route only. Each vector checks all its inputs.
- In the first buffered implementation, `expm1` over [−700, 700] fell back too often. A 21-round repeat in each direction confirmed gains of only 0.76× and 0.82× on worker1 .NET 8 and 10. The final gains on this control were **2.43× and 2.41×**.
- Extending the unfused reduction all the way to −700 caused six one-ULP differences per worker1 runtime in 33,554,432 negative samples. At `-699.066007656446` the correction can lose precision before the final addition. The final vector range is strictly inside ±656. This leaves more than 70 exponent steps above underflow at the negative end. The original scalar loop handles rejected values. All 536,870,912 comparisons from replaying the wide-range inputs through guarded `exp` and `expm1` matched.

## Implementation

- [Shared four-lane kernel](../../src/NumSharp.Core/Backends/Kernels/DoubleExpLogFour.cs) checks the host library before enabling each reduction. The `expm1` interval from −ln 2 to ln 1.5 uses the existing Sun arithmetic, preserving the order of each rounding. Mixed blocks queue exceptional lanes in bit masks and finish scalar repairs in tiles of up to 512 values. The dispatcher supplies disjoint buffers. Masked or aliased output retains the ufunc handling.
- [Windows](../../src/NumSharp.Core/Backends/Kernels/DoubleExpLogFour.Windows.cs) splits the exponent in steps of ln 2 / 64 and reduces the logarithm on a 1/256 grid. It uses a separate near-one path. The implementation adapts [AMD AOCL-LibM exp](https://github.com/amd/aocl-libm-ose/blob/155b5ab00879dd0d4fcf89aa602415ced5546218/src/isa/avx2/masm/exp_fma3.asm) and [log](https://github.com/amd/aocl-libm-ose/blob/155b5ab00879dd0d4fcf89aa602415ced5546218/src/isa/avx2/masm/log_fma3.asm). Independent 180-digit recomputation matched all 899 [table entries](../../src/NumSharp.Core/Backends/Kernels/DoubleExpLogFour.Tables.cs). The package contains both tested assemblies and the [notice](../../src/NumSharp.Core/THIRD-PARTY-NOTICES.txt).
- [Linux](../../src/NumSharp.Core/Backends/Kernels/DoubleExpLogFour.Linux.cs) reuses the existing AVX exponential and Arm logarithm data. A four-by-four transpose reads the split centers without AVX2 gather instructions. A biased exponent handles arguments below one. Inputs close to one retain the host's special path, consistent with the separate near-one reduction in [glibc log](https://github.com/bminor/glibc/blob/glibc-2.41/sysdeps/ieee754/dbl-64/e_log.c). The shared logarithm also serves inverse hyperbolic functions. No native dependency was added.

## Parity

Every case was run against live NumPy 2.5.4 and then NumPy 2.4.2 on the same host. Both managed versions matched in dtype, shape, strides, flags and every output bit. Both runtimes agreed on each host. Reference differences below were identical across NumPy versions.

**`exp` and `log` were bit-exact with NumPy** in all 608 cases per function per version. **`expm1` kept its previous rounding**. The table counts exact cases out of 152, plus individual differing elements across all 152 cases. One ULP is the distance between adjacent representable values at the result's magnitude. Zero signs, infinity signs and NaN classes matched throughout.

| Host | Runtime | Exact cases | Max finite ULP | Finite differences | NaN bit differences |
| --- | --- | ---: | ---: | ---: | ---: |
| worker1 | .NET 8 | 15 | 1 | 1,561,591 | 52,480 |
| worker1 | .NET 10 | 15 | 1 | 1,561,591 | 52,480 |
| local | .NET 8 | 15 | 3 | 584,305 | 0 |
| local | .NET 10 | 15 | 3 | 584,305 | 0 |

For example, Windows gives `0.49999999999972927` for `expm1(0.4054651081079838)` on both NumSharp builds. Both reference wheels give `0.4999999999997291`. This is a 3 ULP difference in the existing small-input routine. The focused comparator records differences and rejects a changed output digest. It permits finite differences only for `expm1` up to 3 ULP. The repository oracle and general benchmark tolerances are unchanged.

The [unit tests](../../test/NumSharp.Tests/Math/DenseExpLogTests.cs) exercise reduction boundaries and neighbors, signed zero, NaN payloads, tiny and extreme values, late exceptions, masks, in-place writes and gaps in strided output. The [expression tests](../../test/NumSharp.Tests/Backends/Iterators/NDEvaluateRouteTests.cs) check the engine routing and scalar bits. A separate direct comparison checked 67,104,896 values per operation, host and runtime. All 805,258,752 matched the original scalar functions. The targeted wide-range replay above brings the total to **1,342,129,664** comparisons.

The shared `arcsinh` and `arccosh` paths matched NumPy and the previous engine in all 1,120 checks. The additional 15-dtype check covered 3,600 calls across layouts, shapes and special values, all identical to the previous engine. The general benchmark comparator found 224 existing differences from NumPy there. These comprise 168 Decimal comparisons against the float64 proxy, 48 Complex128 `expm1` comparisons and 8 Complex128 `exp` nonfinite comparisons on Linux. The Char reference is uint16. No claim of exact NumPy agreement extends to those cases.

## Gates

| Gate | Worker1 .NET 8 | Worker1 .NET 10 | Local .NET 8 | Local .NET 10 |
| --- | ---: | ---: | ---: | ---: |
| Focused | 63 passed, 2 skipped | 63 passed, 2 skipped | 65 passed | 65 passed |
| Reduced instruction set | 63 passed, 1 skipped | 63 passed, 1 skipped | 64 passed | 64 passed |
| Hardware intrinsics off | 63 passed, 1 skipped | 63 passed, 1 skipped | 64 passed | 64 passed |
| Full CI unit filter | Focused only | Focused only | 25,297 passed, 284 skipped | 25,303 passed, 284 skipped |
| FuzzMatrix | 290 passed, 43 skipped | 290 passed, 43 skipped | 319 passed, 14 skipped | 319 passed, 14 skipped |

The local focused and check-only runs used guard pages. Reduced-instruction runs disabled AVX2 and FMA on Windows and AVX on worker1. The Windows dispatch inventory and the Windows log1p grid check skip on Linux. The dispatch inventory was omitted when restricting instruction sets. Local unit CI excluded OpenBugs and HighMemory. FuzzMatrix retains platform-specific skips, including the Windows-pinned unary suite on Linux. The two live NumPy comparisons ran on both hosts. All 41 Python benchmark tests passed.

## Reproduction

Follow the [paired commands](../../benchmark/layout/groups/README.md#dense-float64-exp-expm1-and-log) using the [fixtures](../../benchmark/layout/groups/dense_exp_log.py) and [verifier](../../benchmark/layout/groups/summarize_dense_exp_log.py). The Windows i9-13900K ran .NET 8.0.34 and 10.0.1 on CPUs 2 and 4. The Linux Xeon E5-2690 v2 ran .NET 8.0.22 and 10.0.15 on CPUs 6 and 8. Each framework used the same two frozen Release DLLs and one identical GroupProbe assembly on both hosts.

The original benchmark uses positive random inputs in [0, 10) for `exp` and `expm1` and [1, 101) for `log`. Each case passed the result checks before timing. NumPy and both engine processes shared a CPU pair and equal priority, AboveNormal on Windows. Tiered compilation, ReadyToRun and threaded math were disabled during timings. Three warm-up batches preceded rotation of the three processes, with the case order reversed on the second pass. Each direction used 11 rounds at 12 ms per dense batch and seven at 5 ms for views and controls. The primary time is the minimum warmed per-call time across both directions. Other jobs were active on both hosts, so the ledger also includes the median gain and separate direction estimates.

An early local run was interrupted by a machine restart. The intermediate oracle runs were stopped when the safe vector range changed. All published timings and gate counts use fresh runs of the final binary.
