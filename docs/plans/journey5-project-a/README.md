# Project A on journey5

24 December 2026 · DefaultEngine · NumPy 2.5.4 · Local integration

Project A covers `clip`, `rint`, `negative` and `conjugate` (also `conj`). It addresses four of the [ten priorities](../journey5-ten-hotspots/README.md). The PC and worker1 ran the comparisons below. Worker2 stayed on its separate dashboard campaign. No figure here estimates a worker2 result.

## What changed

- **Large outputs.** Integrated [the existing shared-slot change](../journey5-float64-reuse.md) from `961b3c18`. The ordinary pool still stops at 64 MiB. An eligible uninitialized allocation can reuse one large block after repeated matching returns. The cap is the smaller of 256 MiB and one sixteenth of available memory, subject to `NUMSHARP_FILL_CACHE_MB`. The slot declines returns under high memory pressure and is bypassed with guard pages. A live view keeps its storage. This affects other uninitialized allocations as well.
- **Clip.** Two one-element bounds on dense, same-dtype C or F inputs can run in memory order. The allocation still uses the actual operands. The fast path checks NumPy's bound strides for float32 and float64 so it keeps zero signs and NaN selection. Masked writes, output aliases, offsets and casts retain their existing handling. Two-bound Boolean clip compares raw bytes. Char uses unsigned 16-bit lanes. The follow-up measurements favored the iterator for scalar-only Decimal and complex loops and for C-order byte streams with a misaligned address.
- **Rint.** After promotion, converting an integer into the selected float loop already produces an integral value. Use the matching cast kernel, including exact byte-to-Half conversion with SSE4.1. Unsigned 32- and 64-bit inputs keep the emitted loop on CPUs without AVX2. Complex128 uses the double loop on both components.
- **Negative.** Packed subtraction wraps signed and unsigned 64-bit integers as NumPy does. Char uses 16-bit unsigned lanes. Complex values use the double sign operation on each component. Boolean negation still raises.
- **Conjugate.** A fresh real result copies the input bits. Boolean input promotes to int8 and normalizes noncanonical bytes. For complex128, XOR flips only the imaginary sign, including for NaNs and zero. The complex loop supports 128, 256 and 512 bits. These machines exercised 128 and 256 bits.

## Measured performance

A ratio is NumPy time divided by NumSharp time. Above 1× favors NumSharp. A gain is old NumSharp time divided by new NumSharp time. Ratios and gains are geometric means. Each valid case has equal weight within its set. The dense set uses 1K and 100K elements. The layout set uses 33 × 257 elements in 13 layouts. The combined set has 765 NumPy-comparable cases per host and runtime. It excludes the 15 Boolean negative refusals and the 120 Char and Decimal proxy rows. Large results are separate.

| Host | .NET | NPY/NS before | NPY/NS after | Gain | Cases above 1× before → after |
|---|---:|---:|---:|---:|---:|
| Windows | 8 | 1.61× | 2.75× | 1.71× | 610 → 694 |
| Windows | 10 | 1.71× | 2.96× | 1.73× | 622 → 696 |
| worker1 | 8 | 1.13× | 1.77× | 1.56× | 458 → 613 |
| worker1 | 10 | 1.19× | 1.81× | 1.52× | 462 → 613 |

Each cell below gives **before → after NPY/NS (gain)** over the combined set. Each function contributes 195 cases except `negative`, which contributes 180.

| Function | PC .NET 8 | PC .NET 10 | worker1 .NET 8 | worker1 .NET 10 |
|---|---:|---:|---:|---:|
| `clip` | 1.42× → 2.57× (1.81×) | 1.50× → 2.73× (1.82×) | 1.02× → 1.74× (1.70×) | 1.13× → 1.83× (1.62×) |
| `rint` | 1.56× → 3.34× (2.14×) | 1.63× → 3.47× (2.12×) | 1.08× → 2.00× (1.85×) | 1.13× → 2.09× (1.85×) |
| `negative` | 1.88× → 2.05× (1.09×) | 2.06× → 2.28× (1.11×) | 1.47× → 1.60× (1.09×) | 1.55× → 1.63× (1.05×) |
| `conjugate` | 1.64× → 3.19× (1.94×) | 1.72× → 3.46× (2.01×) | 1.03× → 1.74× (1.69×) | 1.04× → 1.73× (1.67×) |

See the [dense and layout summaries](summary.csv), [all 15 dtypes](dtypes.csv), [timings by case](timings.csv) and [longer rechecks](rechecks.csv).

### Fresh 10M float64 outputs

Time in milliseconds before → after, followed by the gain. The last column lists NPY/NS after the change for Windows .NET 8, Windows .NET 10, worker1 .NET 8 and worker1 .NET 10 in that order.

| Operation | PC .NET 8 | PC .NET 10 | worker1 .NET 8 | worker1 .NET 10 | Final NPY/NS |
|---|---:|---:|---:|---:|---|
| `clip` | 16.19 → 5.47 (2.96×) | 17.71 → 6.10 (2.90×) | 61.42 → 14.85 (4.14×) | 61.11 → 14.68 (4.16×) | 3.83×, 3.43×, 1.31×, 1.32× |
| `rint` | 19.17 → 7.98 (2.40×) | 19.19 → 7.95 (2.41×) | 45.96 → 17.03 (2.70×) | 46.72 → 16.55 (2.82×) | 2.50×, 2.51×, 1.06×, 1.09× |
| `negative` | 19.92 → 8.25 (2.41×) | 19.17 → 7.99 (2.40×) | 47.99 → 18.10 (2.65×) | 46.30 → 17.30 (2.68×) | 2.55×, 2.63×, 1.01×, 1.06× |
| `conjugate` | 18.49 → 5.60 (3.30×) | 17.67 → 5.31 (3.32×) | 48.87 → 16.06 (3.04×) | 47.30 → 15.75 (3.00×) | 3.96×, 4.18×, 1.17×, 1.19× |

On worker1, median minor page faults per call fell from 19,536 to 4. The median pool-hit count was one in 64 of 64 runs. The preallocated `negative_out` control had gains of 0.93×, 1.01×, 0.99×, 1.09×. The [independent probe](large.csv) alternated two isolated copies of Core in one process, reversed the build order and operation order, and checked every element against a periodic NumPy reference before timing. Its control and the allocation-only column in [timings.csv](timings.csv) separate reuse from computation. The large gains depend on returning prior results to the pool. Cold allocations, live results and memory pressure can change the result substantially. An [earlier trial](intermediate-large.csv) captured a Windows .NET 8 `clip` run with no median pool hit and only a 1.04× gain.

### Cases that isolate the kernel

| Case | PC .NET 8 | PC .NET 10 | worker1 .NET 8 | worker1 .NET 10 |
|---|---:|---:|---:|---:|
| Conjugate int32 100K | 17.64 → 7.28 (2.42×) | 19.55 → 7.04 (2.78×) | 43.19 → 26.19 (1.65×) | 43.40 → 25.86 (1.68×) |
| Clip int8 F order | 31.05 → 1.13 (27.47×) | 32.81 → 0.74 (44.06×) | 50.82 → 2.76 (18.40×) | 51.74 → 2.61 (19.83×) |
| Clip int8 transpose | 31.53 → 1.10 (28.59×) | 33.37 → 0.90 (36.93×) | 50.88 → 2.80 (18.19×) | 50.91 → 2.56 (19.85×) |

The 100K int32 conjugate output is only 400 KB. Its gain comes from copying the real values. The `clip` cases use two rank-one singleton arrays for the bounds. All three rows give the old and new times in microseconds and the gain.

### Limits and follow-ups

We rechecked 91 cases with 13 rounds at 4 ms in both orders. A case qualified if both first-pass gains were below 0.95× or if one was below 0.80× and their product was below 0.88. After rechecking, 4 remained below 0.95× in both orders. The screening tables keep their original measurements.

| Host | .NET | Function | Dtype | Shape | Layout | Recheck gain |
|---|---:|---|---|---|---|---:|
| windows | 8 | negative | float64 | 33x257 | row | 0.93× |
| windows | 10 | rint | char | 33x257 | step | 0.91× |
| windows | 10 | rint | char | 33x257 | column | 0.89× |
| worker1 | 10 | negative | float32 | 33x257 | offset | 0.93× |

The [31-round checks](controls.csv) used 8 ms batches, reversed the build roles, and ran both frameworks for each flagged host and case. Windows then measured 1.02× for the float64 row and 1.06× and 1.04× for the Char views. The worker1 .NET 10 offset case measured 0.96× and 0.89×, or 0.92× together. An [isolated comparison](offset.csv) added the allocation-only build and used 51 rounds at 12 ms in each order. It measured 1.03× in both orders, 3.40 → 3.30 µs overall. Treat this case as timing-sensitive. The evidence does not establish a gain for that layout.

Some individual cases still trail NumPy. This table shows the slowest ratio for each machine and runtime. The last column compares the same case to its original NumSharp implementation.

| Host | .NET | Below 1× | Lowest case | NPY/NS | Gain |
|---|---:|---:|---|---:|---:|
| Windows | 8 | 71 | `clip` int8 33x257 reverse | 0.17× | 0.97× |
| Windows | 10 | 69 | `clip` int8 33x257 step | 0.15× | 0.96× |
| worker1 | 8 | 152 | `clip` int8 33x257 reverse | 0.24× | 0.98× |
| worker1 | 10 | 152 | `clip` int8 33x257 reverse | 0.23× | 0.99× |

The [intermediate controls](intermediate-controls.csv) capture an earlier regression. The first unsigned 32-bit `rint` conversion on .NET 8 without AVX2 lost about 31% at 100K. Returning to the emitted loop recovered 1.38× over that prototype in a 17-round check. The same file contains the longer local retests of two intermediate alerts with reversed process roles. In a later prototype [reversing the process roles](decimal-check.csv) confirmed a loss for dense Decimal clip on Windows .NET 10. Across the two dense sizes and six dense layout variants, the Windows .NET 10 gain moved from 0.863× with the prototype to 0.995× with the original Decimal loop restored. The prototype used two 31-round checks with reversed process roles. The final measurements use the same two passes as the rest of the matrix.

## Correctness

| Gate per framework | Windows | worker1 |
|---|---:|---:|
| [NumPy cases](parity.csv) | 4,036 exact, 508 matching errors | 4,036 exact, 508 matching errors |
| Unsupported non-native views | 40 | 40 |
| Focused tests, ordinary allocation | 334 passed | 334 passed |
| Focused tests, guard pages | 334 passed | 334 passed |
| [Full FuzzMatrix](oracle.csv) | 324 passed, 1 skipped | 285 passed, 40 skipped |

All four full oracle runs had zero failures. The optional random soak had no fresh seed corpus. Linux skipped 38 host-specific checks for Windows math or BLAS references, including the unary reference, plus the static source-location check from the Windows-built test binary. Windows passed those 39 checks. The four new [oracle tests](../../../test/NumSharp.Tests.Oracle/Fuzz/UnaryResultOracleTests.cs) ran on both platforms with hardware intrinsics enabled and disabled, and on Windows with AVX disabled. The [unit tests](../../../test/NumSharp.Tests/Math/UnaryResultTests.cs) include slices ending at the last element, permuted read-only 4-D inputs, Fortran outputs, offset bounds, signed wrapping and rounding near 2⁵³.

The probes compare input bytes and flags, result dtype, shape, strides, ownership, writability, alignment, destination identity, result bytes, masked writes and expected exceptions including their messages. The corpus includes scalar and empty arrays, singleton axes, F and C order, transposes, offsets, positive and negative steps, padded and unaligned storage, read-only views, row, column and scalar broadcasts, `out=`, `where=`, overlapping writes, special floats and vector tails. The new oracle also checks all 65,536 Half encodings and all 256 raw Boolean and byte inputs. The layout set is a finite sample.

NumSharp stores native byte order. The 40 unsupported view constructions are outside the 4,544 matched cases. The 40 equivalent native copies decoded by `np.frombuffer` are inside the exact count. NumPy has no direct numeric Char or CLR Decimal loop. Their fixtures use uint16 and exactly representable float64 reference values respectively. Decimal results are exported to doubles for comparison. The separate oracle and Char unit tests complement those proxies.

## Measurement record

- Starting Core `5fc98879`, allocation-only tree `bf25d4cd`, measured Core `c5c63cd1`. The allocation change is shared with the separate float64 effort. The measured tree includes the journey5 arithmetic merge and the independent uint32 extrema changes from `ca1f52b7`. The baseline predates those changes. The [assembly hashes](builds.csv) match across hosts and between the timed, unit and oracle copies of the final Core.
- Windows i9-13900K, CPUs 2 and 4, .NET 8.0.34 and 10.0.1. Worker1 Linux Xeon E5-2690 v2, CPUs 3 and 5, .NET 8.0.34 and 10.0.15. Release builds, default managed engine and NumPy 2.5.4 on both. Timed processes used the same CPU pair, tiered compilation and ReadyToRun disabled, warm-up excluded. These are local lab runs with other work on the machines. The dashboard uses different timing and filtering.
- The [reproduction commands](../../../benchmark/layout/simd/README.md#project-a) give the guard, trace, timing and summary runs. The [trace](simd.csv) records computational SIMD calls in 495 of 780 cases on Windows at up to 256 bits and 360 on worker1 at up to 128 bits in both frameworks. Plain copies and transfers are separate from vector computation. No AVX-512 or Arm host participated.
- Dense and layout runs used seven rounds of approximately 1.5 ms per side and two traversal orders. Take the fastest warmed sample for each side and the geometric mean of the two orders. The threshold sweep at 8,388,607, 8,388,608 and 10,000,000 doubles used one order. The independent large probe used two pairs of opposite orders with 11 warmed rounds per Core and seven per NumPy twin. Median gains remain in the CSVs for comparison.
