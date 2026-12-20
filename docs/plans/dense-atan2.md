# Dense float64 arctan2

**Status** · Verified locally and on worker2. Integrated into the local `journey5` branch.

[Case results](dense-atan2-cases.csv) · [Oracle verdicts](dense-atan2-oracle.csv) · [Replay instructions](../../benchmark/layout/groups/README.md#dense-float64-arctan2) · [Original study](cross-host-optimization.md)

## Ten million random pairs

The default engine now takes about **120 ms on worker2** and **42 ms locally**. It saves 227–229 ms per call on worker2. NumPy still finishes in about 51 ms there. On Windows, NumSharp finishes ahead of NumPy. The input hashes match the original Unary workload.

Times are milliseconds per call, including the result allocation. Speedup is the old NumSharp time divided by the new time. NPY/NS is NumPy time divided by NumSharp time. Higher is better for both ratios. The last column gives speedups for the two independent timing orders.

| Host | .NET | NumSharp before | NumSharp after | Speedup | NumPy | NPY/NS before → after | Forward / reverse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| worker2 | 8 | 351.050 | 121.601 | 2.89× | 51.726 | 0.15× → 0.43× | 2.90× / 2.88× |
| worker2 | 10 | 346.897 | 120.311 | 2.88× | 51.021 | 0.15× → 0.42× | 2.88× / 2.88× |
| local | 8 | 158.743 | 42.003 | 3.78× | 160.564 | 1.01× → 3.82× | 3.79× / 3.78× |
| local | 10 | 162.343 | 42.184 | 3.85× | 163.967 | 1.01× → 3.89× | 3.85× / 3.83× |

## Work plan and decisions

| Stage | Status | Decision |
| --- | --- | --- |
| Reproduce | Complete | Freeze `journey5` at `391207b7` and reproduce the exact random stream on both hosts. |
| Prototype | Complete | Use AVX2 and FMA with a host scalar fallback at uncertain roundings. A separate AVX-512 prototype still needed two half-width gathers per table and gave a modest additional gain in the compute-only pilot. Keep one vector implementation. |
| Integrate | Complete | The first version in `6da083fc` changed the shared dispatcher. After .NET 8 integer timing shifts, `eabb3f40` restored it and selected the double loop in the kernel cache. The integer source matches the baseline. |
| Address signed axes | Complete | The scalar bailout on zero pairs initially cost 5–8% on worker2. `2a5651f5` handles runs on the axes using sign bits. |
| Check parity | Complete | Verify every dtype, view and threshold, run the managed stress test, check guard pages and compare every FuzzMatrix verdict. |
| Measure and review | Complete | Retain both timing orders, all control results and fresh-process reruns. |

## Where the vector loop runs

[GenerateSimdFullKernel](../../src/NumSharp.Core/Backends/Kernels/Direct/DirectILKernelGenerator.MixedType.cs) chooses [DoubleAtan2](../../src/NumSharp.Core/Backends/Kernels/DoubleAtan2.cs) for two float64 inputs and float64 output. Both inputs must be dense in the resolved iteration order, with at least 128 pairs, disjoint output, AVX2 and FMA on `win-x64` or `linux-x64`. Each operand can have its own offset. Loads work at arbitrary byte alignment. The higher-level ufunc still handles dtype resolution, K order, masks, output validation and broadcasting. Mixed types and non-unit strides retain their previous kernels. Overlap goes through the forward scalar loop.

NumPy's `numpy/_core/src/umath/loops_umath_fp.dispatch.c.src` selects a vector atan2 when the wheel, CPU, strides and overlap checks permit it. Its fallback calls the host math routine through `npy_atan2`. NumPy's Linux wheel can use AVX-512 SVML on worker2. The Windows wheel returned exactly the same bytes as the scalar routine on the 10M input. NumSharp's implementation stays managed and single-threaded.

1. Reduce each pair to the smaller absolute coordinate divided by the larger. Select the nearest of 257 centers `c = k/256`. Form `t = (a − c b)/(b + c a)` from the original coordinates with FMA. The rounded quotient only chooses the center.
2. Split `atan(c)` into a high part rounded to a multiple of 2⁻³⁶ and a low residual. For regeneration at 100 decimal digits, use `w = c/(1 + sqrt(1 + c²))` and twice the first 140 terms of the alternating atan series for `w`. Four times the last pair gives the split π. Combining the high terms for each quadrant is exact. Evaluate the correction through degree seven on `|t| ≲ 1/512`.
3. Compare the addition residual with the nearer rounding midpoint. Use the smaller spacing at powers of two and reserve an absolute margin of 2⁻⁵⁸ radians, widened to 2⁻⁵⁶ below a ratio of 1/16. Values near a midpoint, zeros, NaNs, infinities and extreme scales go back to the original pair. The direct acceptance tests require the smaller magnitude above 1e−150 and the sum of magnitudes below 1e150.
4. With more than 24 uncertain lanes in a block of 32, keep the completed prefix. Resolve consecutive groups of four axis pairs using signed zero, signed π or signed π/2, checking the y-zero rule first. Leave the remaining suffix and ordinary tails to `Math.Atan2`. A NaN always exits the axis loop.

The rounding margins are empirical safeguards against differences in the tested host math libraries. Stress testing cannot prove equivalence for every double pair or every libm version.

## Views and edge cases

The matrix uses a 65 × 257 left operand and a dense right operand for layout comparisons. The general offset layout skips a column per row. The threshold rows use contiguous one-dimensional offsets. The cases from the table centers onward use 65,537 pairs. The mid-array case places 32 zero pairs after 32,768 ordinary pairs. Dense views, opposed strides and matched Fortran-order operands are also covered by unit tests.

| Float64 case | Worker2 .NET 8 | Worker2 .NET 10 | Local .NET 8 | Local .NET 10 |
| --- | ---: | ---: | ---: | ---: |
| 1K random pairs | 3.47× | 3.49× | 2.21× | 2.20× |
| 100K random pairs | 3.76× | 3.79× | 4.57× | 4.75× |
| C order | 3.86× | 3.81× | 5.39× | 5.37× |
| Read-only | 3.80× | 3.86× | 5.23× | 5.37× |
| ALIGNED cleared | 3.86× | 3.82× | 5.16× | 5.39× |
| Byte offset 1 | 4.09× | 4.00× | 5.09× | 5.12× |
| F × C | 1.00× | 0.99× | 0.97× | 1.02× |
| Transposed × C | 1.00× | 1.00× | 1.01× | 0.98× |
| Stride 2 | 1.01× | 1.00× | 1.00× | 0.99× |
| Negative inner stride | 1.00× | 1.00× | 0.98× | 1.01× |
| Negative outer stride | 1.00× | 1.00× | 1.03× | 0.97× |
| Broadcast row | 1.01× | 1.00× | 0.99× | 1.00× |
| Broadcast column | 1.01× | 1.00× | 0.97× | 1.02× |
| Broadcast scalar | 1.00× | 1.00× | 1.00× | 1.01× |
| Offset, 127 elements | 1.01× | 1.01× | 1.00× | 0.97× |
| Offset, 128 elements | 1.93× | 1.96× | 1.61× | 1.67× |
| Offset, 129 elements | 1.85× | 1.87× | 1.59× | 1.58× |
| Near table centers | 3.00× | 2.94× | 3.19× | 3.15× |
| Near bin boundaries | 3.30× | 3.28× | 3.69× | 3.54× |
| Exceptional pairs | 1.01× | 0.98× | 1.01× | 0.98× |
| Sparse exceptions | 3.03× | 2.98× | 3.52× | 3.35× |
| Signed zeros | 6.55× | 6.26× | 8.98× | 9.18× |
| Mixed axis angles | 15.09× | 14.81× | 28.87× | 31.76× |
| Mid-array fallback | 1.59× | 1.57× | 1.63× | 1.64× |
| Broad exponent range | 1.01× | 0.99× | 0.97× | 1.02× |

The smallest primary speedup among the 61 float64 timings per host and runtime was 0.968×. The four 10M median paired speedups were 2.88× and 2.86× on worker2 and 3.73× and 3.79× locally, in runtime order 8 then 10.

## Dtype coverage

The table uses the geometric mean of before/after speedups for each dtype over 13 layouts and two right-hand broadcasts. Decimal uses 14 timing cases because the probe transports Decimal as float64. An independent managed test covers a physical one-byte offset for Decimal. Complex inputs correctly raise. Integer inputs that produce float64 do not enter the new loop.

| Input | Output | Worker2 .NET 8 | Worker2 .NET 10 | Local .NET 8 | Local .NET 10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| float64 | float64 | 1.440× | 1.434× | 1.547× | 1.561× |
| bool | float16 | 1.021× | 0.969× | 0.991× | 0.998× |
| int8 | float16 | 1.000× | 1.000× | 0.989× | 0.997× |
| uint8 | float16 | 1.020× | 0.999× | 1.001× | 1.003× |
| int16 | float32 | 1.000× | 0.999× | 1.001× | 1.002× |
| uint16 | float32 | 0.990× | 0.999× | 0.989× | 0.998× |
| int32 | float64 | 1.000× | 0.971× | 1.007× | 1.002× |
| uint32 | float64 | 0.998× | 0.999× | 0.982× | 0.998× |
| int64 | float64 | 0.963× | 0.999× | 0.994× | 0.993× |
| uint64 | float64 | 0.999× | 1.000× | 0.981× | 0.997× |
| float16 | float16 | 1.000× | 1.000× | 1.003× | 0.999× |
| float32 | float32 | 1.000× | 1.000× | 1.000× | 1.002× |
| complex128 | IncorrectTypeException | — | — | — | — |
| char | float32 | 0.990× | 0.999× | 0.995× | 0.995× |
| decimal | decimal | 1.001× | 1.000× | 0.997× | 1.002× |

## Control reruns

The primary matrix included 194 timings per host and runtime with input types other than float64. Their geometric means were 0.999× and 0.995× on worker2 and 0.995× and 0.999× locally. For visibility, every main speedup below 0.95× is listed here. The repeat columns use fresh workers per ID in both orders. A/A compares the frozen baseline with a second instance of itself. The CSV retains the main measurements and the separate grouped reruns.

| Host | .NET | ID | Control | Main | Fresh A/B | A/A |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| worker2 | 8 | 84 | uint16 F | 0.89× | 1.00× | 0.99× |
| worker2 | 8 | 89 | uint16 outer-reverse | 0.87× | 1.00× | 0.88× |
| worker2 | 8 | 102 | uint16 right column | 0.88× | 0.98× | 1.00× |
| worker2 | 8 | 152 | int64 unaligned | 0.59× | 1.00× | 1.00× |
| worker2 | 8 | 264 | char F | 0.87× | 0.86× | 1.00× |
| worker2 | 8 | 269 | char outer-reverse | 0.86× | 1.00× | 1.00× |
| worker2 | 8 | 282 | char right column | 0.88× | 1.00× | 1.13× |
| worker2 | 10 | 9 | bool outer-reverse | 0.79× | 1.00× | 0.79× |
| worker2 | 10 | 22 | bool right column | 0.79× | 1.27× | 0.79× |
| worker2 | 10 | 103 | int32 C | 0.81× | 1.00× | 1.00× |
| worker2 | 10 | 111 | int32 align-off | 0.81× | 1.00× | 1.00× |
| local | 8 | 89 | uint16 outer-reverse | 0.95× | 1.01× | 1.00× |
| local | 8 | 174 | uint64 column | 0.94× | 0.99× | 1.01× |
| local | 10 | 33 | int8 row | 0.94× | 1.03× | 0.99× |

The initial sweep flagged 14 host/runtime cases below 0.95×. Thirteen rose to 0.98× or better in the per-case replay. The remaining worker2 .NET 8 Fortran-order Char row measured 0.86× in the per-case replay but 1.00× in the grouped repeat. Its forward and reverse per-case results were 0.86× and 1.01×.

[An additional 12 A/B and 12 A/A launches](dense-atan2-char-control.csv) for Char ID 264 alternated cores 15 and 13. Each retained all 13 rounds. The median of the 12 A/B speedups was 1.001×, with per-process best times centered at 64.391 and 64.394 µs. The A/A median was 0.999× and an individual A/A pair fell to 0.852×. The same integer loop ran on both builds, with identical JIT disassembly on each OS and runtime. These results show process-to-process variation and no reproducible Char slowdown. The archived listings also confirm vector gather and FMA instructions in the dense float64 loop on all four configurations.

## Correctness and safety

- The 462-case sweep ran under guard pages on each host and runtime. All 442 supported cases preserved the before/after output digest, shape, strides, flags and dtype. All 20 Complex128 cases raised `IncorrectTypeException` on each engine and `TypeError` in NumPy. The error-class check does not compare message text. The managed test suite additionally checks all 225 ordered dtype pairs.
- Every successful result matched its NumPy shape, strides and flags after accounting for Decimal storage width. Zero-dimensional results were compared to the NumPy scalar itself. Wrapping the scalar in `asarray` changes its writeability. Char uses NumPy uint16. Decimal uses a float64 numerical reference and raw Decimal digests for the engine comparison.
- Each local runtime had 427 byte-exact NumPy results, 15 Decimal proxy comparisons within two ULPs and 20 rejections. The separate NumPy 2.4.2 replay agreed with the branch pin of 2.5.4. Each worker2 runtime had 236 exact results, 206 within three ULPs and 20 rejections. The three-ULP maximum was float32. NaN and infinity bits matched the respective NumPy reference in the measured cases.
- Float64 had **16,147,144 values** in the differential sweep per runtime. Windows matched NumPy on all of them. On worker2, 1,016,419 differed by one ULP, including 774,776 of the original 10M pairs. All differences were already present in the baseline. None of the remaining float64 results differed from NumPy.
- A second test compared scalar bits with the public ufunc on 100,663,296 pairs per host and runtime. It included arbitrary encodings, a broad exponent range, representable neighbors of centers, half steps, powers of two, the diagonal and the 1/16 boundary. There were zero mismatches in all four runs. The deterministic inputs repeat across runs.
- [Unit tests](../../test/NumSharp.Tests/Math/DenseAtan2Tests.cs) cover cache selection, independent offsets ending at the last buffer element, nonwriteable and alignment flags, masks, dtype overrides, aliasing either operand, NaN payloads and recovery partway through a block sequence. [The oracle](../../test/NumSharp.Tests.Oracle/Fuzz/GroupOptimizationOracleTests.cs) adds two NumPy cases for signed axes, infinities, quadrants and tails.

| Final Release gate | .NET 8 | .NET 10 |
| --- | ---: | ---: |
| Local CI-filtered unit suite | 24,638 passed, 9 skipped | 24,644 passed, 9 skipped |
| Local FuzzMatrix | 284 passed | 284 passed |
| Worker2 FuzzMatrix per mode | 250 passed, 34 skipped | 250 passed, 34 skipped |
| Local guard pages per mode | 24 unit + 8 oracle passed | 24 unit + 8 oracle passed |
| Worker2 guard pages per mode | 23 unit + 8 oracle passed, 1 skipped | 23 unit + 8 oracle passed, 1 skipped |

The local CI filter excluded OpenBugs and HighMemory. Worker2 ran the focused unit suite and the full FuzzMatrix. All 282 previous oracle verdicts were unchanged. Both new oracle tests passed in every run. The worker2 focused skip was the existing Windows float32 digest test.

Local guard pages covered defaults, FMA off, AVX off and hardware intrinsics off. Worker2 additionally ran with AVX-512 disabled and with preferred width 512. The full worker2 oracle used all those modes except the FMA-only toggle. Local FuzzMatrix used defaults. A width preference does not imply that this kernel uses AVX-512. All eleven Python harness tests passed.

## Measurement record

The baseline binaries were frozen at `b0aaf311`. There is no source difference under `src` between that revision and `391207b7`. The measured engine is `2a5651f5`. Both builds used the same Release GroupProbe assembly per runtime. The full SHA-256 values were checked on both machines.

| Runtime | Baseline NumSharp.dll | Final NumSharp.dll |
| --- | --- | --- |
| 8 | `1680f202178f565465a37b92e2a0770678531342cb942b58601ec904b5f36304` | `0486ace05a01ec46b6f10fdff766c5f2bc71c0b2de94a7b1d950ebbc73b3ca26` |
| 10 | `c38ae364572498ef15d3d0881237dbf9a7e655ca3146b36d1d2e050800e2dab8` | `21d0ebdd4335ff0cfe3466cd76b29b0865ccf8a3744fa12811d1a20a3c771c8e` |

- Local was Windows 11 on an i9-13900K with .NET 8.0.34 and 10.0.1. Worker2 ran Debian 13 on a Xeon Platinum 8269CY with .NET 8.0.34 and 10.0.15. The original random pairs use seed 42 and coordinates in [−4, 4). The SHA-256 prefixes for y and x are `f3d4647060f775a7` and `3d5f094c7d29ffd8`.
- The Release probe used independent processes, one thread, tiering and ReadyToRun disabled, and identical affinity within each comparison. Primary cases used CPU pairs 2/4 then 6/8 locally and CPU 13 then 15 on worker2. The state sweep split the sorted IDs round-robin over four disjoint local pairs or eight worker2 cores, rotating the sets on the reverse pass. Setup, validation and three calibration batches preceded timing. Each round rotated the call order. A second process set reversed both case and engine order.
- Each host and runtime measured three official sizes with 11 rounds per order and 252 layout and edge cases with nine rounds per order. The separate 13-round grouped repeats used 34 local and 49 worker2 cases per runtime. For the main worker2 results, 35 of 9,204 paired rounds were dropped in full for monitor coverage or clock flags. All original-size rounds survived. In the case CSV, unprefixed timings are the main comparison, `solo_` denotes the grouped repeats, `extra_` the one-case A/B and `null_` the baseline A/A. The CSV reports the best valid nanoseconds per call, both order-specific speedups, median paired speedup and retained round counts. Input generation and output validation are outside the timed window. These are warm, targeted probes. Cold start and peak simultaneous output memory were outside the measurement.


The local evidence archive in the journey5 worktree is `outputs/dense-atan2/journey5-2a5651f5.zip`. It includes both Release engines, the probe, input and output hashes, per-round timings, monitor data, numerical checks, test logs and a SHA-256 manifest.
