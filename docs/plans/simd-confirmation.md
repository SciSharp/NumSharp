# Second pass on SIMD coverage

19 December 2026 · Release build at `917c0f32` · [first audit](simd-coverage.md) · [performance plan](default-engine-performance.md)

The recommendation stands. Keep the existing default width and prioritize flat argmax and argmin on noncontiguous Boolean, integer and floating-point views. The gap depends on dtype, shape and data. In the original controls, **133.08×** was the NumPy advantage on a specific offset Boolean argmax. Its argmin counterpart was **150.40×**. The shorter first summary understated that maximum.

The [confirmation measurements](simd-recheck.csv) cover isolated width comparisons and the copy experiment. The alternative column means 512-preferred for width trials and a C-order copy followed by the same reduction for copy trials. Gain divides the direct default time by the alternative time. The measurements below include the cost of the copy.

## Controlled test of the view bottleneck

The second driver changes only two calls in the probe. It evaluates `a.copy('C')` and reduces that temporary with the ordinary flat argmax or argmin. The production DLL is identical on the two sides. For each host, 390 layout cases and 150 boundary cases across **all 15 dtypes** yielded 510 exact exports and 30 matching refusals. The checked direct and copy signatures agreed on all 540. These timings compare two ways to use the existing library. The production engine has no new copy policy.

| Host and input | Direct µs | Copy + scan µs | Gain | Median-time gain | NumPy µs |
|---|---:|---:|---:|---:|---:|
| worker2 · offset int32 argmax | 304.06 | 3.28 | 92.73× | 90.60× | 3.87 |
| Windows · offset int32 argmax | 67.13 | 1.48 | 45.45× | 43.81× | 2.54 |
| worker2 · offset int32 argmin | 303.92 | 3.18 | 95.68× | 94.20× | 3.86 |
| Windows · offset int32 argmin | 67.83 | 1.53 | 44.35× | 41.82× | 2.48 |
| worker2 · step-2 int32 argmax | 304.04 | 3.84 | 79.26× | 77.30× | 6.61 |
| worker2 · offset Boolean argmin | 359.39 | 1.98 | 181.33× | 179.97× | 2.37 |
| worker2 · C-order int32 argmax | 1.23 | 2.84 | 0.43× | 0.44× | 2.13 |

These rows use 33 × 257 inputs. On worker2 the median of the ranked C-order controls was 0.50×. Decimal's offset argmax on Windows was 0.78× and uses a proxy reference. The next implementation experiment should compare C-order runs with bounded copies, protect the already-fast cases, and check the first tie, first NaN and flat index across run boundaries. Materializing a large broadcast is a memory risk.

## What repeated on worker2

The first control used CPU 10. The replay used CPU 13, reversed case order and changed the order of the five runtime modes. All 154 focused rows had ten clean rounds. The table shows the matching 33 × 257 fixtures. Times are best warm microseconds with the ordinary width preference. NPY/NS is NumPy time divided by NumSharp time. The last column divides default by 512-preferred time, so larger than one favors the 512 preference.

| Case | First NS | Second NS | Second NumPy | NPY/NS | Default / 512 |
|---|---:|---:|---:|---:|---:|
| int32 argmax, flat C | 1.33 | 1.25 | 2.09 | 1.67× | 0.89× |
| int32 argmax, flat offset | 304.06 | 305.44 | 4.33 | 0.014× | 0.91× |
| int32 argmin, flat offset | 305.01 | 304.50 | 4.23 | 0.014× | 0.90× |
| Boolean argmax, flat offset | 357.28 | 358.95 | 2.99 | 0.0083× | 0.90× |
| Boolean argmin, flat offset | 358.72 | 360.86 | 2.73 | 0.0076× | 0.91× |
| float32 sin, C | 18.03 | 17.91 | 7.77 | 0.43× | 2.10× |
| float32 exp, C | 12.47 | 12.39 | 5.54 | 0.45× | 1.67× |
| float32 sinh, C | 124.47 | 126.41 | 7.35 | 0.058× | 0.91× |
| float32 tan, C | 90.81 | 90.32 | 9.04 | 0.100× | 0.90× |
| float32 arctan2, C | 150.33 | 150.87 | 12.21 | 0.081× | 0.92× |
| int8 maximum, reversed | 2.01 | 1.99 | 5.11 | 2.56× | 0.039× |

Ratios use unrounded observations. The second pass put NumPy ahead by 120.18× on the Boolean argmax row and 132.10× on argmin. In contrast, the offset float16 cases took 41.10 and 40.17 µs in NumSharp against 60.22 and 63.05 µs in NumPy. A production change should protect the existing fast paths.

## Independent public API check

A second C# caller used the same production DLL with a different fixture generator and timer. It directly called the public APIs. The Python twin supplied independent inputs and NumPy 2.5.4 answers. It compared bytes, ownership, shape, dtype, contiguity and strides where applicable, checked the input again after timing, and rotated four backends over 12 rounds. On worker2 six of 1,728 rounds were excluded by the interference monitor. At least 11 clean rounds remained per row.

* All 144 output comparisons agreed across stock, AVX-512 disabled and 512-preferred modes. On Linux, 135 matched NumPy byte for byte and nine math results were within four ULP. Windows matched all 144 byte for byte on the i9, which lacks AVX-512. All flat arg cases passed, including integer ties, Boolean extrema near the end of the input and repeated NaNs. The three sizes were 7 × 63, 33 × 257 and 127 × 513.
* For the 33 × 257 offset int32 argmax, this caller measured 304.62 µs versus NumPy's 4.16 µs. In the Boolean fixture the only decisive value was near the end. For 127 × 513 offset Boolean argmin this produced 2,324.16 µs versus 5.61 µs. This synthetic case is specific to those inputs.
* The x64 listing of `ElemReduce_Elem_ArgMax_Int32_Int32_Strided` has **two integer divides per dimension per element** in its multidimensional loop. The [emitter](../../src/NumSharp.Core/Backends/Kernels/Direct/DirectILKernelGenerator.Reduction.cs#L872) computes the coordinate with a remainder, then computes the quotient separately. The contiguous loop avoids the coordinate walk. This explains why increasing the preferred vector width alone leaves this bottleneck.
* At 33 × 257, the independent caller confirmed a **2.09×** gain for float32 sin and **1.68×** for exp with the wider preference. Reversed int8 maximum went from 1.99 µs to 49.77 µs. The slowdowns for float32 tan, sinh and arctan2 relative to NumPy were 11.02×, 18.16× and 15.41× respectively.

## Float32 absolute

The original and reversed coverage passes both observed a 256-bit computational call in every one of the 13 grid states. All 13 results were exact. The median of the isolated NPY/NS ratios was 1.48×. Default was 3.35× as fast as the intrinsics-off configuration at the median. Disassembly of the contiguous kernel shows `vandps ymm` in stock and AVX-512-disabled modes, and `vandps zmm` when 512 is preferred.

| Layout | NumPy µs | Default µs | Prefer 512 µs | Default / 512 |
|---|---:|---:|---:|---:|
| C | 1.67 | 1.34 | 1.49 | 0.90× |
| Offset | 3.45 | 2.33 | 2.35 | 0.99× |
| Step 2 | 5.84 | 3.99 | 11.00 | 0.36× |
| Reversed columns | 5.68 | 2.22 | 11.05 | 0.20× |
| Reversed rows | 3.37 | 2.25 | 2.35 | 0.96× |
| Broadcast row | 3.24 | 2.09 | 2.06 | 1.01× |
| Broadcast scalar | 3.13 | 3.07 | 10.30 | 0.30× |

The separate caller also tested signed zeros, infinities and the smallest positive subnormal. All 18 float32 absolute fixtures passed byte comparisons. The wider preference slowed the stepped and reversed-column cases at all three sizes. The exact slowdown varied with input and layout.

## Reproducibility limits

The 285-file manifest in the first archive verified. A fresh scan produced the same public surface and direct call-site files on both runtimes. Recounting the original entry IDs confirmed 5,284 of 8,547 public overloads reached and 396 of 398 top-level `np` names reached. Entry coverage alone does not establish vector use.

All 60,065 stock signatures per host and runtime agreed with the first run. The worker2 pre-fix comparison also reproduced zero stock changes. Preferred-512 repeat failed 399 of 513 repeated-block cases on the original engine and passed all 513 on the integrated engine. The precise erroneous bytes in the old build can vary. The result categories after the fix were stable.

The 645 native NumPy differences, 680 proxy differences and 100 rejected non-native views from the [original ledger](simd-coverage.md#independent-numpy-comparison) remain. The width-dependent NaN sign and payload ledger also reproduced exactly. The audit found no change in finite values, signed zeros or NaN positions across the tested configurations.

## Full rescreen

The second run used the same pinned machines, NumPy 2.5.4, Release builds and ranking exclusions as the first pass. It reversed the case order and changed the runtime-mode order. Worker2 tested all 60,065 cases. The monitor rejected 1,187 of the first 335,370 interleaved rounds. All 148 rows with fewer than three clean rounds were recovered on their original cores. The Windows runs each sampled 11,482 rows again. For each comparison below a row must qualify for ranking on both passes. Ratios use best clean warm times per side.

| Comparison | Common rows | Initial | Confirmation |
|---|---:|---:|---:|
| worker2 · NPY/NS, all ranked profiles | 38,247 | 1.232× | 1.211× |
| Windows .NET 8 · NPY/NS | 6,908 | 1.590× | 1.601× |
| Windows .NET 10 · NPY/NS | 6,749 | 1.750× | 1.763× |
| worker2 grid · hardware off / default | 27,824 | 1.155× | 1.165× |
| worker2 grid · disable AVX-512 / default | 27,824 | 1.003× | 1.001× |
| worker2 grid · default / prefer 512 | 27,824 | 0.905× | 0.910× |
| worker2 grid · default / prefer 512 on the lost 256-bit paths | 561 | 0.290× | 0.295× |
| worker2 · default pre-fix build / corrected build | 139 | 1.001× | 0.997× |

In each pass, the 561 cases had a 256-bit call at default and no recognized computational vector call with 512 preferred. In the repeat, 532 of them ran slower with that preference by best time and 530 by median time. The recommendation to preserve 256-bit paths still holds. On 6,611 rows ranked across both passes and all three targets the second NPY/NS medians were 1.11× on worker2, 1.57× on Windows .NET 8 and 1.75× on Windows .NET 10.

Flat argmin and argmax had the lowest repeat median NPY/NS among grid variants with at least 50 matched samples, at 0.0196× and 0.0198× respectively. Next came einsum at 0.1045×, cbrt at 0.1464× and reciprocal at 0.1609×. These figures depend on the chosen set of views and give each case equal weight.

## Which coverage observations depended on warm-up?

Changing traversal order and shard assignments changed 606 stock labels out of 60,065 on worker2 and 527 per Windows target. Of the 606, 429 switched between a scalar math marker and no marker. The other 177 had a 256-bit call in the first pass but lacked one in the reverse pass. **158 of those 177 used float16.** This is distinct from the 561 cases where the CPU width preference changed the path.

We held the workers alive, primed each operation and dtype using a dense example, then revisited 39,599 cases in ascending and descending order on worker2 and Windows .NET 10. The selection included every grid cell, all changed labels and extra flat extrema and absolute cases. Each host had **zero trace-mask differences** between these two warm traversals. All 177 worker2 vector observations returned after priming. The warm grid again recorded 15,028 calls with a computational vector marker. The two different initial grid traversals recorded 15,028 and 14,916 respectively. The recorded input and output signatures agreed across traversals.

The [Half table dispatcher](../../src/NumSharp.Core/Backends/Kernels/HalfUnaryLookup.cs#L57) accumulates eligible work before building the table. [Integer lookup dispatch](../../src/NumSharp.Core/Backends/Kernels/DenseUnaryLookup.cs#L309) also depends on whether a table exists. A trace may include initialization or nested helpers. The original grid remains a record of its particular traversal, and the entry census remains a lower bound on coverage.

## Oracle and artifacts

* On worker2 the initial repeat of FuzzMatrix used two CPUs per test process. Stock, AVX-512 disabled, AVX disabled and hardware intrinsics disabled each passed 237 tests with 35 skips. The 512-preferred run passed 236 with 36 skips. No test failed. `LifetimeScaled_EveryOpKey` missed its stress control in all five runs, and `Lifetime` missed it on 512-preferred. Those six results were explicitly inconclusive.
* Both lifetime checks then passed on all five configurations with the CPU restriction removed. Each caught its positive control at least five times in 40 attempts. Joining the reports by test name reproduces the same **238 passes and 34 skips** as the first pass per configuration. None of the host-specific skips were converted to passes. The 11 focused guard-page checks passed per configuration.
* Windows passed 272 FuzzMatrix tests per framework. The first companion invocation skipped StringSoak because the fixture path was absent. With the path supplied all 185 companions passed on each framework, giving 457 passes and zero skips on each.
* The local `journey5` checkout holds `outputs/simd-confirmation/simd-confirmation.zip` with a verified 277-file manifest and SHA-256 `73d6d62ed0fb28d41255a2f1dbc6f9a712a8ebfc6541e7b57bf8d6c315bdc2c9`. It contains the independent caller, copy control, raw signatures, monitor records, disassembly, per-test oracle outcomes and analysis scripts. The neighboring `paired-cases.csv`, `paired-ops.csv`, `oracles.csv` and `changes.csv` provide direct access to the comparisons. No production source changed during the confirmation.
