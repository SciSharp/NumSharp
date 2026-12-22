# Worker2 gaps in the fifteen journey5 priorities

**22 December 2026.** The new screen measured all 532 original ranked workloads at `b094df6c` after the exponential changes. All fifteen groups led NumPy on Windows. Eight trailed NumPy on worker2. Four were between 0.8× and 1×. This round targeted those four and the float64 gap in #15. The comparisons use the original [priority numbers, members, tiers and weights](journey5-refresh-15.md#fifteen-priorities).

| Step | Status |
| --- | --- |
| Freeze the workloads and compare both machines | Complete. [All 532 workloads](worker2-priority-gaps-screen.csv) and [all 46 ranked dtype slices](worker2-priority-gaps-dtypes.csv) |
| Close #6 complex FFT, #7 real FFT and #10 powers and roots | Complete at `74f968d6`. All nine ranked dtype slices exceed 1× on both machines and both runtimes |
| Compare the original and new engines and repeat the benchmark classes | Complete. [Paired measurements](worker2-priority-gaps-paired.csv), [separate .NET 10 replay](worker2-priority-gaps-replay.csv) and [additional layouts](worker2-priority-gaps-sweep.csv) |
| Verify dtype, values, layout, errors and memory safety | Complete. [22,196 checks](worker2-priority-gaps-checks.csv) and [oracle verdicts](worker2-priority-gaps-oracle.csv) |
| Address #9 and #15 | [Tensor products and broadcast arithmetic](worker2-priority-products.md) |
| Recheck the slower cube-root layouts | [Exceptional values and byte inputs](worker2-priority-roots.md) |

## Top 15 status

**11 of 15 groups now beat NumPy on worker2, up from seven.** The count for ranked dtypes rose from 19 of 46 to 25. The six that crossed 1× were complex FFT int32 and complex128, real FFT int32, powers and roots int32 and float64, and broadcast arithmetic float64. The [latest scorecard](worker2-priority-gaps-latest.csv) compares every dtype on both hosts. Windows leads on 44 of the 46 dtype slices. Its two exceptions are tensor products float64 and partition int32.

| # | Group | Windows screen | Worker2 screen | Windows latest | Worker2 latest | Worker2 dtypes below 1× |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 1 | Hyperbolic | 3.670× | 1.093× | 3.670× | 1.093× | float32 0.902×, float64 0.613× |
| 2 | Inverse trig | 1.615× | 0.313× | 1.615× | 0.313× | float16 0.921×, float32 0.097×, float64 0.277×, int32 0.988× |
| 3 | Inverse hyperbolic | 1.463× | 0.324× | 1.463× | 0.324× | float32 0.160×, float64 0.203× |
| 4 | Exponential | 2.448× | 1.159× | 2.448× | 1.159× | float32 0.606×, float64 0.806× |
| 5 | Logarithms | 2.769× | 1.406× | 2.769× | 1.406× | float32 0.825×, float64 0.957× |
| 6 | Complex FFT | 1.956× | 0.975× | 2.674× | 1.184× | — |
| 7 | Real FFT | 2.111× | 0.996× | 2.496× | 1.131× | — |
| 8 | Circular trig | 1.574× | 0.653× | 1.574× | 0.653× | float32 0.364×, float64 0.533× |
| 9 | Tensor products | 1.172× | 0.962× | 1.962× | 1.735× | float64 0.824× |
| 10 | Powers and roots | 1.693× | 0.835× | 2.602× | 1.852× | — |
| 11 | Partition | 1.284× | 0.717× | 1.284× | 0.717× | float32 0.872×, float64 0.840×, int32 0.567×, int64 0.635× |
| 12 | Ranges and grids | 3.030× | 1.055× | 3.030× | 1.055× | — |
| 13 | Sort | 1.722× | 1.026× | 1.722× | 1.026× | float64 0.790× |
| 14 | Unique | 1.847× | 1.171× | 1.847× | 1.171× | float64 0.741× |
| 15 | Broadcast arithmetic | 2.803× | 1.068× | 2.312× | 1.455× | — |

The two screen columns are the initial .NET 10 run. Latest uses the paired results for the five groups above, and the screen elsewhere. Those five results come from the builds that changed each family. The small final cube-root follow-up is measured separately. Each column preserves the original membership. Do not divide a later result by an earlier screen result to estimate a speedup. Use the direct comparisons below. The 15-dtype stress cases have separate denominators.

### Open work by member

Using the same geometric weights at each level, focus on these members for the four groups below one. The required speedup applies to the **whole group** from its current worker2 score. The [screen](worker2-priority-gaps-screen.csv) also retains timings for each individual alias.

| Priority | Group | Worker2 member ratios | Group speedup to break even |
| --- | --- | --- | ---: |
| #11 | Partition | partition 0.559×, argpartition 0.919× | 1.40× |
| #8 | Circular trig | tan 0.227×, sin 1.099×, cos 1.115× | 1.53× |
| #3 | Inverse hyperbolic | arcsinh 0.279×, arctanh 0.320×, arccosh 0.379× | 3.09× |
| #2 | Inverse trig | arctan 0.238×, arccos 0.253×, arcsin 0.298×, arctan2 0.533× | 3.20× |

Partition loses the most on int32 values (0.362× for `partition` alone). The circular group has a specific bottleneck in `tan`, with float32 at 0.127× and float64 at 0.164×. Both inverse groups lose across the floating-point members. Among dtype slices just below one, float64 logarithms stand at 0.957×. Only `log10` trails NumPy for that dtype (0.665×). For inverse trig int32, `arctan` is lowest at 0.592×.

### Why worker2 is different

Compare both execution times on the same data before attributing a gap to the engine. At 100K float32 values `arcsin` took NumSharp 1,162 µs on Windows and 1,144 µs on worker2. The NumPy timings were 1,133 µs and 72 µs respectively. At 100K float64 values `arctanh` took NumSharp 1,267 µs and 2,604 µs while NumPy went from 1,348 µs to 282 µs. In the second case both sides contribute to the gap. These timings identify where to investigate. They cannot isolate a particular CPU instruction or math library on their own.

## Paired performance

The [paired runs](worker2-priority-gaps-paired.csv) use the same inputs, probe and NumPy timings on both sides of each comparison. Before and after are geometric means of NPY/NS. Speedup compares NumSharp with its previous build.

| Group | .NET | Worker2 before | Worker2 after | Speedup | Windows before | Windows after | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| #6 Complex FFT | 8 | 0.869× | 1.148× | 1.321× | 1.945× | 2.628× | 1.351× |
| #6 Complex FFT | 10 | 0.901× | 1.184× | 1.314× | 1.962× | 2.674× | 1.363× |
| #7 Real FFT | 8 | 0.967× | 1.150× | 1.189× | 2.071× | 2.563× | 1.237× |
| #7 Real FFT | 10 | 0.949× | 1.131× | 1.192× | 2.045× | 2.496× | 1.221× |
| #10 Powers and roots | 8 | 0.882× | 1.771× | 2.009× | 1.712× | 2.613× | 1.526× |
| #10 Powers and roots | 10 | 0.952× | 1.852× | 1.946× | 1.773× | 2.602× | 1.468× |

### Ranked dtypes

| Group | Dtype | Worker2 .NET 8 | Worker2 .NET 10 | Windows .NET 8 | Windows .NET 10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| #6 Complex FFT | complex128 | 0.858× → 1.137× | 0.870× → 1.132× | 1.897× → 2.557× | 1.887× → 2.586× |
| #6 Complex FFT | float64 | 0.897× → 1.184× | 0.926× → 1.200× | 1.986× → 2.688× | 2.003× → 2.716× |
| #6 Complex FFT | int32 | 0.854× → 1.124× | 0.908× → 1.223× | 1.952× → 2.640× | 1.997× → 2.724× |
| #7 Real FFT | float64 | 0.985× → 1.168× | 0.963× → 1.138× | 2.011× → 2.504× | 2.001× → 2.449× |
| #7 Real FFT | int32 | 0.950× → 1.132× | 0.935× → 1.124× | 2.133× → 2.623× | 2.090× → 2.544× |
| #10 Powers and roots | float16 | 2.927× → 8.017× | 3.253× → 8.799× | 1.915× → 6.314× | 2.475× → 6.370× |
| #10 Powers and roots | float32 | 0.941× → 1.213× | 1.003× → 1.251× | 1.560× → 1.564× | 1.562× → 1.555× |
| #10 Powers and roots | float64 | 0.560× → 1.330× | 0.578× → 1.347× | 1.309× → 1.832× | 1.290× → 1.806× |
| #10 Powers and roots | int32 | 0.817× → 1.675× | 0.921× → 1.781× | 2.297× → 3.971× | 2.299× → 3.985× |

### Independent .NET 10 replay

These [original benchmark classes](worker2-priority-gaps-replay.csv) used two fresh process orders. They also checked the NumPy fixtures and original output signatures.

| Group | Worker2 before | Worker2 after | Speedup | Windows before | Windows after | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| #6 Complex FFT | 0.906× | 1.230× | 1.358× | 1.985× | 2.689× | 1.355× |
| #7 Real FFT | 0.976× | 1.193× | 1.222× | 1.915× | 2.361× | 1.233× |
| #10 Powers and roots | 0.940× | 1.820× | 1.935× | 1.749× | 2.563× | 1.465× |

## Where the time went

Representative worker2 .NET 10 times in microseconds per call, taken from the paired measurements. The 1K tier uses a 31×31 matrix for two-dimensional FFTs.

| Operation | Dtype | Size | Previous | Candidate | NumPy | Speedup |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| fft2 | float64 | 31×31 | 78.27 | 23.43 | 60.43 | 3.34× |
| rfft2 | float64 | 31×31 | 42.88 | 14.65 | 44.43 | 2.93× |
| cbrt | float64 | 100K | 1,954.07 | 200.26 | 206.54 | 9.76× |
| cbrt | float32 | 100K | 747.62 | 222.97 | 68.95 | 3.35× |
| reciprocal | int32 | 100K | 315.57 | 16.57 | 63.88 | 19.05× |
| reciprocal | float16 | 100K | 775.04 | 26.18 | 735.70 | 29.60× |

The remaining float32 cube-root gap at 100K illustrates why a winning group or dtype need not win every size. On Windows the powers and roots float32 aggregate changed by less than 1% on both runtimes.

## Layout and stability checks

A loss here means previous/candidate below 0.95× in the best-time comparison, both process orders and the median. No ranked row met that condition across 496 comparisons. The separate sweep selected 731 cases per host and runtime. It timed 681 on Windows and 673 on worker2. Cases that raised, changed layout or failed the numerical or dtype comparison stayed out of timing.

Windows had no such losses. On worker2 the first sweep flagged 26 on .NET 8 and eight on .NET 10. Each ran again in new processes for 13 rounds per order at 15 ms. The 21 real FFT flags cleared. The repeat confirmed the dense and stepped float64 cube-root special cases on both runtimes at 0.88–0.89× and one dense int8 case on .NET 8 at 0.89×. See the [repeat ledger](worker2-priority-gaps-recheck.csv) and the [follow-up](worker2-priority-roots.md).

Worker2 started only after the quiet check. Reject the entire round if any participant is outside clock limits, unmonitored or affected by foreign load. Seven of the original 532 screen rows needed additional clean rounds. One .NET 8 forward-order timing in the paired comparison needed a retry. All other original orders were kept.

## What changed

**#6 Complex FFT and #7 real FFT** share an opportunity at narrow prime factors. In the previous implementation, the vector lanes held different transforms. A single 31-point transform could not fill the register. [Frequencies](../../src/NumSharp.Core/Fourier/PocketFFT.Frequencies.cs) uses consecutive output frequencies as the independent lanes. It caches the plan's own coefficients in consumption order with a 32 KiB limit. Both precisions retain the original real and complex summation order. The old implementation handles nonfinite inputs, large magnitudes, wide batches, long factors and short passes that already fill a register. A first prototype also redirected the last group of short passes and lost up to 29% in the local size sweep. The final dispatch avoids that route. The 1000×1000 smooth transforms remain separate controls.

**#10 Powers and roots** contains `sqrt`, `cbrt`, `reciprocal`, `square` and the three scalar exponent spellings of `power`. [Integer reciprocal](../../src/NumSharp.Core/Backends/Default/Math/Default.Reciprocal.cs) keeps ±1 and each type's zero sentinel using SIMD equality masks. It uses the operand's memory order and calculates the starting offset once per run. The Boolean loop normalizes nonzero bytes to one. It gathers reversed or stepped runs into the result and fills zero-stride runs directly. The [binary16 table](../../src/NumSharp.Core/Backends/Kernels/HalfUnaryLookup.cs) now includes reciprocal, with independent half-precision dispatch for views. Large, fully overwritten binary64 unary results can reuse the existing bounded buffer slot. The scalar `power` spellings stay in the comparison, including the routes that share unary kernels.

[Cube roots](../../src/NumSharp.Core/Backends/Kernels/CubeRoots.cs) use the [double-precision glibc reduction](https://codebrowser.dev/glibc/glibc/sysdeps/ieee754/dbl-64/s_cbrt.c.html) on matching Linux x64 hosts. The SIMD loop combines exponent scaling in one table, evaluates a degree-six approximation and applies one Halley step. It widens float32 and returns to the original scalar operation near a rounding midpoint. The [single-precision implementation](https://raw.githubusercontent.com/bminor/glibc/release/2.41/master/sysdeps/ieee754/flt-32/s_cbrtf.c) varies across libc versions. Separate startup checks guard the two precisions. Windows keeps its existing floating-point library calls. Small integer cube roots reuse the range-checked AVX2 gather with a scalar fallback on a miss.

The Linux prototype matched the scalar runtime on 33,554,432 random binary64 bit patterns and every binary32 mantissa at four consecutive exponents, with AVX-512 enabled and disabled. That sample and the startup checks do not prove all inputs on every future libc. The final unit tests compare random bits, special values, vector tails and strided inputs against the host's scalar operation.

## Parity and validation

The [check ledger](worker2-priority-gaps-checks.csv) lists 5,549 cases per host and runtime. It covers all 15 NumSharp dtypes, scalar and empty shapes, boundary lengths, C, F, transpose, offset, step, reversed inner and outer axes, read-only, cleared alignment flag, byte-misaligned, row, column and scalar broadcasts. Decimal uses a float64 proxy and Char uses uint16. The fixture excludes byte-misaligned Decimal. Guard pages are on for these checks. The 45 largest official inputs are separate from this ledger. All 124 ranked inputs are rechecked during paired timing.

- In each run 5,494 results retained their original bytes and 55 calls matched the original error and the NumPy error class. There were 39 metadata changes, all improvements relative to NumPy. The integer reciprocal family now preserves Fortran order on 29 views and returns immutable scalars in 10 cases.
- Local NumPy 2.4.2 and 2.5.4 agreed on every verdict on both runtimes. Windows had 4,689 exact results, 19 ULP comparisons and 48 tolerance comparisons. Worker2 had 3,771 exact results, 639 ULP comparisons and 263 tolerance comparisons. The checks allow up to four ULPs for ordinary real operations with matching zero and nonfinite behavior. Fourier checks also allow the existing scale-dependent tolerance for accumulated error.
- Each run retains 712 wider FFT result dtypes on float16 and float32. After widening NumPy's output, all 712 were byte-exact locally. On worker2 694 were exact and 18 met the Fourier tolerance. The dtype differences remain visible and excluded from timing.
- Existing numerical differences comprise 26 Decimal proxy comparisons on each machine, plus 77 uint64 reciprocal cases involving zero and six complex square-root cases on worker2. NumPy casts an out-of-range infinity to uint64 for reciprocal of zero. The [oracle ledger](../../test/NumSharp.Tests.Oracle/Fuzz/README.md) documents why the wheels disagree. NumSharp retains its tested 2⁶³ result. No difference was waived to make a new kernel pass.
- On both machines and runtimes every one of the 65,536 binary16 encodings matched NumPy exactly for reciprocal, square and square root. This includes signed zero, infinities, subnormals and all NaN encodings. The six layouts were C, offset, step, reverse, F and transpose.
- The local CI-filtered suite passed 24,677 tests on .NET 8 and 24,683 on .NET 10 with nine skips each. The [oracle by test name](worker2-priority-gaps-oracle.csv) records 297 local passes per runtime, and 263 passes with 34 unchanged skips on worker2 in every mode. Worker2 ran the default, AVX disabled, AVX-512 disabled, preferred 512-bit width and hardware intrinsics disabled configurations. The three new tests passed in every run. A focused guard-page pass ran 59 unit and ten oracle checks per runtime in four modes locally and six modes on worker2, including FMA disabled.

## Measurement

Use the [replay instructions](../../benchmark/layout/groups/README.md#worker2-priority-gaps) to reconstruct the scores. All ratios use Release builds and NumPy 2.5.4. NumPy time divided by NumSharp time is NPY/NS. Higher is better. Speedup divides the time on `b094df6c` by the time on `74f968d6`. Average geometrically over spellings within each tier, then tiers, dtypes and members. An individual dtype summary fixes the dtype and includes all ranked members represented for it.

The matched runs use separate processes for NumPy, previous and candidate with the same probe and CPU affinity. On Windows the two orders use CPUs 2 and 4, then 6 and 8. Worker2 uses CPU 13, then 15. Tiered compilation and ReadyToRun are disabled. Exclude warm-up, rotate participants, reverse the second pass and use the fastest valid time per participant across both orders. Ranked pairs use nine rounds per order at a 10 ms target. Additional layout cases use seven rounds at 4 ms. The previous and candidate input hashes, output hashes and metadata must agree for timing. A changed layout stays in the check ledger. The independent .NET 10 replay also rechecks the original benchmark classes and NumPy fixtures. Those measurements use separate denominators from the stress cases.

| Release engine SHA-256 | .NET 8 | .NET 10 |
| --- | --- | --- |
| Previous | `8ef04e085233d0c048a4fd8bae4724aaf44b90500e20090ab2465b8ffd2d34ff` | `54e08c33f6ba96bb4971c48050fa8ce2bcbbefb20fd0bbdb4dce10b5357d6bd1` |
| Candidate | `4bd4858fd13676fa9b3976b52b6be37ea27a7b0355344a5878a7b3703ab0360c` | `013d6c6f9921ea9067b9b2ffa91d95cf5344d4709c660999a13bc5b5e09090b5` |
