# Float64 results through priority 5

**2026-12-24 · Branch `perf/journey5-f64-2412` · Engine through `41a88a73`**

Merged into journey5 at `9a78ab9f`. The [dense hyperbolic follow-up](journey5-dense-hyperbolic.md) measures the continuous-input cases left open by this series.

Worker1 gained the most on `arctan2`. All 13 float64 layouts improved on both runtimes. The workstation already had AVX2 and FMA. Its repeatable gains came from short vectors and equal magnitudes. The other large cross-host win was running independent Fourier lines together.

The [worker2 screen](journey5-float64-priority.csv) selected the 23 functions below. The frozen engine is `961b3c18`, which already includes [large-result reuse](journey5-float64-reuse.md) over journey5 at `1823dc52`. No measurements in this report come from the live worker2 campaign. Its host and the journey5 checkout were left alone.

## Status

| Priority | Work | Status on this fork |
| --- | --- | --- |
| 2 | `arctan2`, `arctan`, `arcsin`, `arccos`, `tan` | Implemented AVX angle reduction, short rows, diagonal angles and reuse. Dense random `arcsin`, `arccos` and `tan` still use the prior arithmetic. |
| 3 | `fft.ifft2`, `fft.fftn`, `fft.fft2`, `fft.rfftn`, `fft.irfftn`, `fft.rfft2`, `fft.ihfft`, `fft.irfft` | Integrated batched pocketfft. The one-dimensional screen controls have only one line. |
| 4 | `arcsinh`, `arccosh`, `arctanh`, `sinh`, `cosh` | Implemented exact reuse of periodic and low-cardinality inputs. No consistent change for continuous random inputs. |
| 5 | `sort`, `sort_complex`, `argsort`, `partition`, `setdiff1d` | Implemented shorter radix passes, AVX scans and merging sorted unique operands. Local .NET 8 selection timings varied. |

The [case ledger](journey5-float64-waves.csv) contains 7,508 paired checks and 2,392 timed rows. [Additional runs](journey5-float64-rechecks.csv) retain the earlier versions, crossover tests and repeats. Gain is old NumSharp time divided by new NumSharp time. NPY/NS is NumPy time divided by NumSharp time. Above 1× favors the new engine in the first comparison and NumSharp in the second.

### All timed layouts and distributions

Each cell gives **gain** and the NPY/NS geomean before → after. Each case gets one vote inside its group. The separate `atan2` suite below does not contribute a second vote. These are diagnostic workloads, including repeated inputs and small views. They do not predict a dashboard score.

| Priority | Cases per host and runtime | Worker1 .NET 8 | Worker1 .NET 10 | Local .NET 8 | Local .NET 10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 Angles | 125 | **1.26×** · 1.28× → 1.61× | **1.38×** · 1.31× → 1.80× | **1.13×** · 1.84× → 2.09× | **1.13×** · 1.94× → 2.18× |
| 3 FFT | 176 | **1.85×** · 0.78× → 1.44× | **1.84×** · 0.83× → 1.52× | **1.74×** · 2.17× → 3.77× | **1.85×** · 2.13× → 3.96× |
| 4 Hyperbolic | 125 | **1.18×** · 1.44× → 1.71× | **1.17×** · 1.47× → 1.72× | **1.15×** · 1.62× → 1.87× | **1.16×** · 1.61× → 1.87× |
| 5 Sorting and sets | 100 | **1.15×** · 2.11× → 2.42× | **1.15×** · 2.13× → 2.46× | **1.07×** · 1.46× → 1.56× | **1.08×** · 1.52× → 1.65× |

### Dense controls

These gains use only the 15 `official` cases per non-FFT group, and the eight FFT `screen` cases. The math sizes are 1K, 100K and 10M. Sorting uses 1K, 100K and 1M. The screen sizes for FFT are listed below.

| Host | Runtime | Angles | FFT | Hyperbolic | Sorting and sets |
| --- | --- | ---: | ---: | ---: | ---: |
| worker1 | .NET 8 | 1.26× | 1.81× | 1.00× | 1.28× |
| worker1 | .NET 10 | 1.36× | 1.86× | 1.00× | 1.28× |
| local | .NET 8 | 0.97× | 1.84× | 1.07× | 1.17× |
| local | .NET 10 | 1.00× | 1.98× | 1.00× | 1.15× |

## 2. Float64 inverse trigonometry

**10M random pairs, public `np.arctan2(y, x)`**, including output allocation, using the standalone `atan2` replay.

| Host | Runtime | Old ms | New ms | NumPy ms | Gain | Median gain | NPY/NS before → after |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| worker1 | .NET 8 | 498.95 | 266.37 | 487.24 | 1.87× | 1.50× | 0.98× → 1.83× |
| worker1 | .NET 10 | 384.46 | 126.56 | 390.36 | 3.04× | 2.75× | 1.02× → 3.08× |
| local | .NET 8 | 71.35 | 67.15 | 239.29 | 1.06× | 0.99× | 3.35× → 3.56× |
| local | .NET 10 | 42.19 | 42.17 | 196.66 | 1.00× | 1.03× | 4.66× → 4.66× |

All 936 float64 `arctan2` checks across the two suites and four host/runtime combinations matched NumPy bit for bit. The suites overlap on some inputs.

Worker1 .NET 8 also ran in the opposite order at 395.96 → 231.41 ms (1.71×). Local estimates fluctuated with the rest of the machine. The additional 17-round runs at 10M ranged from 0.97× to 1.54× on local .NET 8 and 0.78× to 0.85× on local .NET 10. The data do not establish a dense random speedup on the workstation.

| Host | Runtime | 13 layouts | Two broadcast pairs | Short runs | Equal magnitudes | Dense unary `arctan` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| worker1 | .NET 8 | 1.65× | 1.69× | 1.03× | 31.49× | 1.74× |
| worker1 | .NET 10 | 2.88× | 2.85× | 1.55× | 32.05× | 1.68× |
| local | .NET 8 | 0.98× | 0.96× | 1.39× | 5.69× | 0.99× |
| local | .NET 10 | 0.99× | 0.99× | 1.37× | 8.07× | 0.96× |

Short runs include lengths 32, 33, 63, 64, 65, 96 and 127 with C order, an offset or byte misalignment. Reverse and boundary controls at 31, 128 and 129 remain in the ledger. Every one of the 21 short, unit-stride cases improved in the local run on each runtime. The equal-magnitude input has 65,537 elements.

- [DoubleAtan2](../../src/NumSharp.Core/Backends/Kernels/DoubleAtan2.cs) now reduces four lanes on AVX without requiring integer gathers. Splitting the larger operand at the low eight bits preserves the small numerator when FMA is unavailable. The existing rounding test sends exceptional and uncertain lanes back to the host scalar function. The AVX2/FMA and AVX-512 arithmetic remains in place.
- Equal nonzero magnitudes, including infinities, give a signed diagonal angle. A zero, NaN or unequal magnitude stops the shortcut. Overlapping destinations keep the scalar order. Short strided runs use the same threshold for staging and computation.
- On .NET 8 without AVX2, 32 and 33 elements initially ran at 0.89× and 0.88× on worker1. The cutoff is now 96 there and 32 on the other accelerated paths. Near-horizontal mixed-sign data (`y` scaled by 2⁻⁵⁰) initially ran at 0.68× on worker1 .NET 8. When the opening block requires more than 12 scalar repairs out of 32, the AVX loop can stop early. The repeat measured 1.01×.
- The Linux AVX-only host can use the reduction for unary `arctan`. A Windows experiment gave different last bits from `Math.Atan`. That route stays disabled on Windows. Neither test host has AVX-512.

## 3. Fourier transforms

Integrated the existing NumSharp `perf/fft-batched` work through `20190243` with the journey5 [FFT driver](../../src/NumSharp.Core/Fourier/PocketFFTDriver.cs). The driver retains the direct real packer for a single signal and replication for a broadcast of that signal. Independent lines can run together, including passes on a private complex conversion with the correct output layout.

The first integration changed NaN payloads in exceptional transforms. The final driver checks the components and scale before batching, uses scalar transforms for nonfinite and extreme inputs and preserves the original write order on potentially overlapping outputs. An exact in-place complex pass can still batch independent lines. The test suite includes a reversed view with two different imaginary NaN payloads.

| Host | Runtime | Six matrix transforms | Two single transforms | Eight-case NPY/NS before → after |
| --- | --- | ---: | ---: | ---: |
| worker1 | .NET 8 | 2.21× | 1.01× | 0.538× → 0.977× |
| worker1 | .NET 10 | 2.29× | 0.99× | 0.531× → 0.987× |
| local | .NET 8 | 2.19× | 1.08× | 1.414× → 2.600× |
| local | .NET 10 | 2.47× | 1.03× | 1.227× → 2.430× |

The public replay uses 1000 × 1000 real data, the corresponding full or 1000 × 501 complex spectrum for inverse matrix transforms, a 1M real vector for `ihfft` and its 500,001-element half-spectrum for `irfft`. These dimensions reflect the benchmark's physical size cap. The broader matrix also measures square sides 316 and 1000 and six nonstandard layouts of 128 × 257. The eight original dimensions together are still slightly below NumPy on worker1. Independent lines help the most. A single long transform remains a separate target.

## 4. Repeated inputs for angles and hyperbolic functions

[DenseUnaryLookup](../../src/NumSharp.Core/Backends/Kernels/DenseUnaryLookup.cs) checks both ends of a dense run before trying reuse. A verified period up to 128 elements is evaluated once and copied. Otherwise a small repeated domain can use 256 stack-local entries keyed by every bit of the input. Misses call the original kernel. A block dominated by misses abandons the cache. Late changes, signed zeros and distinct NaN payloads are tested. Runs below 4,096 values skip the new probe.

| Host | Runtime | Periodic angles | Periodic hyperbolics | 64-value hyperbolics | Random hyperbolics |
| --- | --- | ---: | ---: | ---: | ---: |
| worker1 | .NET 8 | 2.18× | 2.84× | 1.38× | 1.00× |
| worker1 | .NET 10 | 2.35× | 2.84× | 1.38× | 1.00× |
| local | .NET 8 | 2.19× | 2.65× | 1.28× | 1.07× |
| local | .NET 10 | 2.12× | 2.82× | 1.28× | 1.00× |

Each repeated profile covers dense, reversed and stepped inputs. The binary angle remains a control in the angles group. Reuse has little to offer a stream of distinct values. The random hyperbolic controls on worker1 were within 0.1% of baseline as a group.

## 5. Sorting, selection and set difference

| Host | Runtime | `sort` | `sort_complex` | `argsort` | `partition` | `setdiff1d` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| worker1 | .NET 8 | 1.09× | 1.08× | 1.07× | 1.67× | 1.94× |
| worker1 | .NET 10 | 1.08× | 1.08× | 1.07× | 1.60× | 1.97× |
| local | .NET 8 | 1.13× | 1.13× | 1.17× | 0.86× | 2.36× |
| local | .NET 10 | 1.12× | 1.19× | 1.04× | 1.13× | 1.90× |

These are gains at 1M elements. Local .NET 8 `partition` measured 0.86×, then 0.89×. Four further tests alternating the run direction on the same two CPUs gave 1.51×, 1.31×, 1.07× and 1.38×. The original result remains in the table. Treat this local case as inconclusive.

- [RadixSort](../../src/NumSharp.Core/Backends/Default/Sorting/RadixSort.cs) uses three stable high-word passes when the top bits all fit two ordered bands. The histogram fits the existing scratch space. If any key fails, the full path restarts before any scatter.
- [AxisPartition](../../src/NumSharp.Core/Backends/Default/Sorting/AxisPartition.cs) detects NaNs with unordered comparisons. AVX can also find selection stops without AVX2, keeping the existing swap order.
- [Set difference](../../src/NumSharp.Core/Backends/Default/Manipulation/Default.SetOps.cs) merges the sorted outputs of two calls to `unique`. Caller-supplied `assume_unique=True` inputs may be unsorted and retain the general membership path.

## Verification

The fork pins NumPy **2.5.4** in its oracle and benchmark code. Both hosts used that version for the live comparison. The checkout guide supplied in the task mentions 2.4.2, which is not the corpus version at this revision.

- Across the two hosts and two runtimes, all **7,508** checks retained the frozen NumSharp result digest, dtype, shape, flags and strides or the same managed rejection. All 7,280 successful outputs also matched NumPy's shape, dtype mapping, flags and strides. Each checked call validates the input bytes and layout before timing.
- Against NumPy, 6,606 results matched bytes. The 60 ULP checks were the decimal proxy for `arctan2`, bounded by four ULP with matching zero signs and nonfinite classes. The 332 FFT comparisons used the repository's accumulated-error tolerance of 128 × machine epsilon × max(1, largest absolute finite reference component), with nonfinite classes checked separately.
- There were 250 valid ordering differences. The probe checks stable argsort indices or the selected rank, both sides of the pivot and permutation for partition. A further 32 signed-zero ties in sort and sort_complex matched stable NumPy exactly. NumPy's default quicksort can permute the signs of tied zeros. These 32 retain a separate `stable-zero` label.
- Both libraries rejected 228 cases. Of these, 80 are complex `arctan2` inputs where Python reports TypeError and NumSharp reports IncorrectTypeException. The other 148 matched the exception class name. This probe does not compare message text.
- The `atan2` suite checks 462 inputs per host/runtime across all 15 dtype codes, including the char and decimal proxies. The remaining suites use float64 and the complex128 spectra produced from float64 for inverse FFTs. Layouts include C, F, transpose, offset, step, reverse, outer reverse, read-only, alignment flag cleared, byte misalignment, row, column and scalar broadcast. Additional inputs cover empty axes, 0-D, singletons, rank three, tails, signed zeros, exceptional values, subnormals, near-bin ratios, sparse exceptions and late changes. The managed tests exercise masks, supplied outputs, in-place writes and overlapping views.
- A separate deterministic stress run compared 67,108,864 coordinate pairs per runtime with `Math.Atan2` on worker1, and that many per runtime in each of two Windows configurations (native and AVX2/FMA disabled). Worker1 also compared 67,108,864 unary values per runtime with `Math.Atan`. Zero bit mismatches. These are host-library comparisons, separate from the NumPy and oracle checks.

| Suite | Local .NET 8 | Local .NET 10 | Worker1 .NET 8 | Worker1 .NET 10 |
| --- | ---: | ---: | ---: | ---: |
| Focused tests | 26 passed | 26 passed | 26 passed | 26 passed |
| Windows guard pages, native and AVX2/FMA disabled | 26 + 26 passed | 26 + 26 passed | — | — |
| Full unit CI filter | 25,231 passed, 284 skipped | 25,237 passed, 284 skipped | Focused only | Focused only |
| FuzzMatrix | 307 passed, 14 skipped | 307 passed, 14 skipped | 278 passed, 43 skipped | 278 passed, 43 skipped |

The Python probe suite passed all 30 tests. Rebuilding the case ledger from raw paired runs reproduced the CSV byte for byte.

An earlier local .NET 10 run on efficiency cores exceeded the existing int32 `nonzero` stopwatch limit under load. The isolated test and the subsequent full suite passed without changing the test or that operation. The first worker1 baseline run lacked `random_surface.json`. Both affected checks passed after the missing inventory was copied. The final worker1 runs include it.

## Reproduction and limits

See the [probe instructions](../../benchmark/layout/groups/README.md#float64-priorities-25), [case generator](../../benchmark/layout/groups/float64.py) and [ledger verifier](../../benchmark/layout/groups/summarize_float64.py). Use Release single-threaded DefaultEngine and identical probes in separate processes, pin NumPy and both managed engines to the same two physical CPUs, and disable tiering and ReadyToRun for timing. Inputs and outputs are validated before each timed row. The rotation of the three implementations changes each round after three warm-ups. The ledger gives the best warmed time per implementation plus the ratio of median times.

| Host | Processor | .NET 8 | .NET 10 |
| --- | --- | --- | --- |
| worker1 | Linux Xeon E5-2690 v2, AVX without AVX2 or FMA | 8.0.22 | 10.0.15 |
| Local | Windows Core i9-13900K, AVX2 and FMA | 8.0.34 | 10.0.1 |

The ledger identifies the checked and timed assemblies separately, including the earlier builds that measured the same kernels before the last change to the .NET 8 AVX-only opening-block fallback. The verifier requires the same input and output bytes and metadata for every timed row and the same frozen baseline. The standalone angle replay uses 11 rounds on worker1 and 15 locally, with 11 for short controls. The .NET 8 worker1 result uses the reverse pass with the full output flag audit. The corresponding forward pass is in the additional runs. The group sweep uses seven rounds, plus 11 for the eight FFT screen cases. Normal .NET 8 group runs reverse the initial order. The final .NET 10 rebuild had identical IL for all 28,744 method bodies. CPU load varied over the runs, particularly on Windows. Small changes around 1× and the single-run estimates on fluctuating workloads need independent confirmation before predicting a production gain.
