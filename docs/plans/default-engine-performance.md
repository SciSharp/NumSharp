# DefaultEngine performance plan

Track each change here from measurement through integration on `journey5`. See the
[fifteen-group remeasurement](cross-host-groups-15.md), the
[implementation and proof](cross-host-optimization.md) and the
[second survey on journey5](#second-survey-on-journey5) for the implementation history.

The original estimates below compare isolated
prototypes with the managed engine at `a05a2246` on an i9-13900K, .NET 10 Release, using NumPy 2.4.2 as the
reference. They apply to the specified inputs only. Remeasure on `journey5` with its pinned NumPy before closing a row.

| Work item | Status | Original evidence | Parity checks |
|---|---|---|---|
| Reuse repeated rows in integer reductions | Integrated | 318× for `sum` of a 1024×1024 int32 broadcast row along axis 1 | Integer promotion and wraparound, output layout, masks, offsets and strides |
| [Extend row reuse to Boolean and Char](#boolean-and-char-results) | Integrated | Both operations faster across all 27 measured variants | Raw Boolean bytes, uint16 Char reference, accumulator width, tiny rows and output views |
| Cast each distinct value once and fill the output columns | Integrated | 16–42× for repeated rows, depending on dtype and size | Preserve `order='K'`, conversion semantics, aliasing and writeability |
| [Check broadcast casts across all numeric dtypes](#broadcast-casts-by-dtype) | Verified | Median speedup across 210 conversions of 54.99× for repeated rows and 5.06× for columns at 1024² | `FuzzMatrix` exercises both sides of the 64-repeat cutoff |
| [Vectorize Boolean to float16 conversion](#boolean-to-float16-conversion) | Integrated | 127× prototype, 134.46× measured for 1,048,576 contiguous values | All 256 storage bytes, strided views, SIMD tails and scalar fallback |
| [Fuse dense `isclose`](#fused-close-comparisons) | Integrated | 12–17× prototype, 15.65× at 1,048,576 float64 values and 11.60× at 4,194,304 | Preserve reference-operand asymmetry, separate rounding, equal infinities and NaNs |
| [Reuse the predicate in `allclose`](#fused-close-comparisons) | Integrated | 16.06× for a full scan of 1,048,576 float64 pairs | Validate inputs before early exit, preserve `equal_nan` and broadcasting |
| [Fuse `array_equal(equal_nan=True)` on dense real arrays](#fused-close-comparisons) | Integrated | 2.92× for a full scan of 1,048,576 float64 pairs with matching NaNs | Match paired NaNs, signed zeros, infinities and exact equality |
| [Extend close comparisons to float16](#float16-close-comparisons) | Integrated | Default full scans of 1,048,576 values sped up 42.63× for `isclose` and 58.35× for `allclose` | Half rounding, adjacent values, subnormals, overflow, signed zeros and NaN payloads |
| [Accelerate float16 cumulative sums and products](#float16-cumulative-sums-and-products) | Integrated | 4.15× for `cumsum` and 4.05× for `cumprod` at 1,048,576 contiguous elements | First-element bits, every rounding boundary, subnormals, overflow and NaN payloads |
| [Reuse the float64 sort result as radix scratch](sort-values.md) | Integrated | 1.25× for 4,194,304 random values, 27× for the strictly increasing shortcut at 1,048,576 | Pin signed zeros and NaN bits. Keep in-place and index sorts separate. |
| Reduce integer rows in physical order when the outer stride is negative | Planned | 8.7× for 1024×1024 int32 | Preserve logical output order and view offsets |
| [Fill constant masks for integer `isnan`, `isinf` and `isfinite`](#constant-integer-classification-masks) | Integrated | 10.9× prototype, 10.87× paired and 9.65× in separate processes for `isnan` on 1,048,576 int32 values | Result dtype and order, scalar flags, `out=` identity, aliasing and `where=` |
| [Extend classification to floating-point, complex and Decimal inputs](#floating-point-complex-and-decimal-classification) | Integrated | 3.13–3.54× for fresh float16 masks, 1.19–1.33× for fresh complex128 masks at 1,048,576 elements on the combined revision | NaN payloads, infinities, subnormals, component combinations, output overlap and masks |

## Second survey on journey5

The baseline is `e58b7b79`, after the float16 scan changes. Same-dtype broadcast copies and
reuse of selected unary results are integrated.
The [float16 implementation and verification](#float16-arg-reductions-and-transcendental-functions)
cover `argmax`, `argmin`, `exp` and `sin`.
The ranking weighs time saved, how broadly a change applies and how much behavior needs new proof.
Case counts describe this sample. We have no production frequency data.

| Priority | Work item | Status | Speedup at 1,048,576 inputs | Parity risk |
|---|---|---|---|---|
| 1 | [Copy a repeated row in output order](#same-dtype-broadcast-copies) | Integrated | 15.52–66.03× for `astype` in the prototype. Integrated median across 15 dtypes was 42.81× for `astype` and 36.30× for `np.copy`. | Low |
| 2 | [Compare float16 bit patterns in axis arg reductions](#float16-arg-reductions) | Integrated | 41.48× for `argmax` and 43.51× for `argmin` on .NET 10, axis 1 | Low to moderate |
| 3 | [Evaluate a broadcast unary operation once per distinct row or value](#repeated-unary-inputs) | Integrated | 134.27× for float16 `exp` in the prototype. Integrated medians across 14 pairs were 14.24× for rows and 18.34× for columns. | Moderate |
| 4 | [Extend the real close scan to views](#close-comparisons-on-views) | Prototyped | 11.03× for step two, 16.72× for reversed rows, 4.91× for a row operand | Moderate |
| 5 | [Cache float16 `exp` and `sin` results](#float16-transcendental-tables) | Integrated | 25.99× for `exp` and 23.47× for `sin` on .NET 10 with warm tables | Moderate |
| 6 | [Write repeated values directly into fresh storage](#repeat-two-across-dtypes) | Integrated | At 1,048,576 values, `repeat(a, 2)` gained 5.11× on int32 and 4.73× on float64. The median across 15 dtypes was 8.21× on .NET 10. | Low for allocation, moderate for SIMD |
| 7 | [Reuse sorted storage across the numeric `unique` family](#float64-unique-and-sort) | Integrated | Float64 `unique` gained 1.20× on random distinct values and 1.38× on 201 repeated values. Managed allocations fell by 24 MiB per call. The [follow-up](#decimal-and-short-float64-follow-up) improved the four slower cases by 1.87–5.05×. | Moderate |
| 8 | [Fuse dense complex close comparisons](#complex-close-comparisons) | Integrated | 1.38× and 8.39× in the prototype. Measured 6.36× for random `isclose` and 11.17× for `allclose` on distinct equal buffers | Moderate to high |
| 8a | [Extend complex close comparisons to views, broadcasts, mixed dtypes and scalars](#complex-close-comparisons-on-views-and-mixed-inputs) | Integrated | All 200 rows improved on each runtime. Median full-scan gain of 3.45× on .NET 10 and 4.42× on .NET 8 | Moderate to high |
| 8b | [Extend real `isclose` and `allclose` across dtypes and layouts](#real-close-comparisons-on-views-and-mixed-inputs) | Integrated | 826 rows per runtime cleared 1.10×. Median full-scan gains were 2.49× on .NET 10 and 2.63× on .NET 8 | Moderate to high |
| 9 | [Repeat with a uniform count of three or more](repeat-arg-unary.md#repeat-counts-above-two) | Integrated | For count three, the median across 15 numeric dtypes was 8.94× on .NET 10 and 9.63× on .NET 8. | Low to moderate |
| 10 | [Extend flat and row arg reductions across dtypes](repeat-arg-unary.md#argmax-and-argmin) | Integrated | On .NET 10, median flat gains were 1.45× for `argmax` and 1.81× for `argmin`. Row medians were 1.08× and 1.14×. | Moderate |
| 11 | [Extend `exp` and `sin` across dtypes](repeat-arg-unary.md#exp-and-sin) | Integrated | Warm .NET 10 medians were 4.75× for `exp` and 15.89× for `sin` with bounded 32/64-bit integer inputs. Full-range integer `sin` falls back. | Moderate |
| 12 | [Reduce GC pauses in `empty` and `empty_like`](empty-allocation.md) | Integrated | At 10M elements on worker2, median speedups across 15 numeric dtypes were 228.16× for `empty` and 219.69× for `empty_like`. | Moderate for pool pacing |
| 13 | [Accelerate `exp2`, `cosh`, `sinh`, `log10`, `tan` and `arctan`](unary-tables.md) | Integrated | Warm float16 speedups on worker2 were 48.79–75.86× at 100K and 46.96–71.30× at 10M. Five beat NumPy at both sizes. | Moderate for platform math and signed zeros |
| 14 | [Fill `ones`, `full` and their `_like` variants](creation-fill.md) | Integrated | At 10M on worker2 the medians were 4.19–4.25× for nonzero fills and 4.39–4.40× for zero fills. Filling with zero then summing improved 2.16× across four types. | Moderate for buffer reuse and signed zeros |
| 15 | [Allocate Fortran `eye` directly and size the `tri` prefix first](eye-tri.md) | Integrated | At 3162 × 3162 on worker2, F-order `eye` gained 37.56× and `tri` gained 1.03× across 15 numeric dtypes. Pool-triggered collections during `tri` fell from 432 to zero. | Low for numeric layouts, moderate for text conversions |
| 16 | [Remaining float16 families below 0.90×](remaining-float16.md) | Integrated | All 26 remaining names cleared 0.90× on worker2 by geometric mean. At 100K the 21 new table names gained a median 55.14×. Earlier control `exp2` measured 0.881×. | Moderate for platform math, NaN bits and view lifetimes |
| 17 | [Recheck the next 50 worker2 performance gaps](worker2-next-50.md) | Measured | NumPy still led on 46 of ranks 11–60. Across 564 retimed cases, `a.sort()` had the largest overall gap (5.61×), int32 `sum(col_slice)` the largest single gap (64.66×) and float64 `arctan2` the largest time difference (301.8 ms). | Output checks passed on the measured cases after matching the int32 scalars in the `r_` benchmark. |
| 18 | [Float16 results below 1.10×](float16-110.md) | Integrated, two names below target | All seven improved by 1.09–1.25× on worker2. 37 of 39 means reached 1.10×. `abs` and `absolute` measured 1.013× and 1.003×. | All result bytes preserved, 262/262 oracle tests on .NET 8 and 10 |
| 19 | [Write square `tri` directly and reuse float32 `eye` storage](square-matrices.md) | Integrated | At 3162 × 3162 on worker2 all 15 `tri` dtypes improved by 1.14–2.95×. C/F float32 `eye` gained 5.53×/5.49×. Cold `eye` measured 0.89× and float32 `tri` with a sum measured 0.86×. | Moderate for dirty buffers, alignment and view lifetimes |
| 20 | [Measure the ten largest gaps across all 15 dtypes on worker2](worker2-top-10-dtypes.md) | Measured | Boolean and integer column sums trailed NumPy by 28.2–33.1×. Float32 had the largest relative gap for all four math operations. | 417 paired timings, 30 Decimal timings and three matching rejections. The report flags Char proxies and wider complex outputs. |
| 21 | [Reduce strided Boolean and integer rows](strided-integer-reductions.md) | Integrated | At 100K on worker2, flat sums gained 118.59× and products 38.88× by median. Axis 1 gained 8.00× and 2.42×. All 120 original-layout cases on the ten targeted dtypes beat NumPy. | All 15 dtypes measured, including Char and Decimal controls. Guard pages, raw Boolean bytes, signed strides, overflow and oracle replay on both runtimes. |
| 22 | [Accelerate numeric value sorts across all 15 dtypes](sort-values.md) | Integrated | All 45 original cases improved on both runtimes. Worker2 median gains were 3.93× for the original sizes and 3.81× at 10M actual elements. | Stable NaN payloads, signed zeros, complex ties, Decimal scales, full-range integers, strides and guard pages. Default tie bits retain the existing differences from NumPy. |
| 23 | [Angle, sign, arcsin, arccos and expm1](five-math.md) | Integrated | All 168 targeted mixed-input cases improved per platform. At 100K on worker2, float32 angle gained 77.20× and float64 sign gained 11.31×. Int32 arcsin, arccos and expm1 gained 19.04–28.62×. | All 15 dtypes checked. Identical managed result bytes, 267/267 oracle tests on each runtime. |
| 24 | [Partition and argpartition, including both ndarray methods](partition.md) | Integrated | All 900 cases improved in both orders across 15 dtypes. Single-position median gains were 2.68× on .NET 8, 2.42× on .NET 10 and 2.43× on worker2. On worker2 NumPy still leads by about 5× for int32 value partition at 100K. | Managed output bytes preserved, NumPy anchors and permutations checked. Exact multi-position order. All 269 FuzzMatrix and 185 additional Oracle tests passed on each runtime. |
| 25 | [Hyperbolic functions, log1p and log2](six-math.md) | Integrated | All 810 mixed Boolean, integer and Char cases improved, with a 15.62× median gain. Repeated real, Decimal and complex values gained 16.41×. Irregular float64 tanh gained 1.45× on worker2. | Six functions plus three aliases, all 15 dtypes. Identical managed bytes, all 457 Oracle checks passed on each runtime. Includes full-width inputs, boundary probes and a 1K Half arctanh timing caveat. |
| 26 | [Rank ten groups on the local i9 and worker2](cross-host-groups.md) | Measured | 2,787 common cases across 52 eligible groups. The initial screen identified tensor products and complex FFT as trailing on both hosts. | 2,456 layout, dtype and edge cases per host, 62 isolated confirmations and the NumPy replay, flags and layout gates on both runtimes. |
| 27 | [Implement and verify the ten groups](cross-host-kernels.md) | Integrated | Stepped float32 `arctan2` gained 1.67× locally and 2.91× on worker2. F-order float32 `matvec` gained 14.72× and 12.14×. Dense floating-point math still trails on worker2. | Replayed 326 original cases. Checked 5,035 cases across 15 dtypes per target. All 272 differential and 185 companion tests passed per Windows runtime. The report lists the existing NumPy differences. |
| 28 | [Audit SIMD coverage and correct width-dependent failures](simd-coverage.md) | Audited, correctness fixes integrated | 60,065 cases per target. On worker2, preferring 512 bits sped up dense float32 `sin` 2.09× but slowed reversed int8 `maximum` 25.46×. The default width policy stays in place. [Grid](simd-grid.csv) · [Surface](simd-surface.csv) · [Timings](simd-timings.csv) | Five Linux oracle configurations passed, each with 238 passes and 34 skips. Both Windows runtimes passed 457 oracle tests each. All 513 repeated-block checks pass at 512 bits. The audit lists remaining NumPy and NaN-bit differences. |
| 29 | [Confirm SIMD priorities independently](simd-confirmation.md) | Confirmed, copy experiment only | All 561 cases that lost a 256-bit path reproduced. Copying before flat int32 argmax on a 33 × 257 offset view gained 92.73× on worker2 and 45.45× on Windows. Protect existing contiguous paths. [Measurements](simd-recheck.csv) | Replayed 60,065 cases per target. The standalone caller checked 144 additional fixtures. Direct and copy-first reductions agreed on 540 cases per host. No engine change. |
| 30 | [Flat argmax and argmin on noncontiguous views](flat-arg-views.md) | Integrated | Median speedup 25.67× on worker2, 15.83× on Windows .NET 10 and 14.05× on Windows .NET 8. [All 15 dtypes and layouts](flat-arg-views.csv) · [Isolated worker2 timings](flat-arg-focus.csv). Short Complex rows and some strided 64-bit vectors remain slower on .NET 8. | All 3,802 cases agree in five worker2 CPU modes. The 3,600 randomized views passed on both hosts. Windows passed 274 oracle and 185 companion tests per runtime. Each worker2 mode passed 240 oracle tests with 34 unchanged skips. |
| 31 | [Short Complex rows and strided int64/uint64 flat reductions](flat-arg-net8.md) | Integrated | All 26 prior cases improved. On .NET 8 the isolated Complex and integer medians were 1.75× and 2.86× on worker2, 2.16× and 1.70× locally. [Timings](flat-arg-net8-focus.csv) · [Both orders](flat-arg-net8-screen.csv). Stride 7 is close to even. | 4,874 cases agreed on both runtimes and hosts. Windows passed 276 oracle and 185 companion tests per runtime. All ten worker2 oracle runs passed 242 tests with the same 34 skips. |
| 32 | [Flat argmax and argmin on 2D integer views](flat-arg-2d.md) | Integrated | All eight regressions and four neighbors improved. Median speedup on ranked optimized paths was 3.19× / 3.47× on worker2 and 2.59× / 2.48× on Windows (.NET 8 / 10). [By dtype and layout](flat-arg-2d-groups.csv) · [Two small losses and controls](flat-arg-2d-checks.csv). | Both hosts matched 6,174 cases, 73,728 width checks and 5,040 randomized views per runtime. Windows passed 277 oracle and 185 companion tests per runtime. All ten worker2 runs passed 243 oracle tests with 34 unchanged skips. |
| 33 | [Offset uint32 and Fortran-order int8 flat argmin](flat-argmin-pair.md) | Integrated | [Both targets](flat-argmin-pair-targets.csv) improved in 80/80 comparisons. Worker2 uint32 / int8 gains were 1.36× / 1.49× on .NET 8 and 1.26× / 1.65× on .NET 10. Windows measured 1.41× / 1.69× and 1.43× / 1.79×. | Both hosts matched 6,594 cases, 73,728 guarded width checks and 5,040 randomized views per runtime. Windows passed 278 oracle and 185 companion tests per runtime. All ten worker2 runs passed 244 oracle tests with 34 unchanged skips. [Scope and controls](flat-argmin-pair.md#rechecks-and-limits). |
| 34 | [Transposed int32 flat argmax](flat-argmax-transpose.md) | Integrated | [Case 1232](flat-argmax-transpose-targets.csv) improved in all 40 primary comparisons. Worker2 measured 2.27× / 2.76× on .NET 8 / 10 and Windows measured 2.99× / 3.05×. The slower worker2 .NET 10 case dropped from 3.640 to 1.318 µs. | Both hosts matched 7,224 cases, 73,728 width checks, 9,388 winning positions and 5,040 randomized views per runtime. Windows passed all 279 oracle and 185 companion tests per runtime. The ten worker2 runs each passed 245 oracle tests with 34 unchanged skips. [Controls and limits](flat-argmax-transpose.md#control-rechecks). |

The original prototype estimates use the smaller of two runs' best-time speedups against the
managed baseline. Integrated results are measured separately and documented under each item.
That comparison answers a different question from `NPY/NS`, which divides NumPy time by NumSharp time.
A route can already beat NumPy and still spend several milliseconds on avoidable work.
The broadcast path and the dense float16 lookup apply to separate layouts. Each has its own timings.

### Gaps to NumPy at the survey baseline

Of 398 fixtures, 395 matched NumPy 2.5.4 on dtype, shape, element strides and a SHA-256 digest of the
logical C-order bytes in both runs. Of those, 332 ran at least as fast as NumPy by best time. The
[full survey](default-engine-survey.csv) includes every case, both passes and all exclusions.

| Case at 1,048,576 inputs | NumPy ms | NumSharp ms | NPY/NS | Extra ms in NumSharp |
|---|---:|---:|---:|---:|
| `unique`, flat random float64 | 12.165 | 16.121 | 0.75 | 3.956 |
| `sort`, flat random float64 | 9.432 | 12.894 | 0.73 | 3.462 |
| `sort`, flat sorted float64 | 9.222 | 12.631 | 0.73 | 3.409 |
| `sort`, 1,024 float64 rows | 6.033 | 9.414 | 0.64 | 3.381 |
| `astype(int32)`, repeated int32 row | 0.795 | 3.118 | 0.25 | 2.324 |
| `exp`, repeated float16 row | 5.013 | 6.457 | 0.78 | 1.444 |
| `sin`, flat float16 | 4.055 | 5.477 | 0.74 | 1.421 |
| `exp`, flat float16 | 4.941 | 6.196 | 0.80 | 1.255 |
| `argmax`, float16 axis 1 | 1.326 | 2.119 | 0.63 | 0.793 |

The largest absolute cost among million-element searches was float64 `searchsorted`, but it already
finished in 67.48 ms against NumPy's 135.79 ms. Keep it behind the measured opportunities.
The existing reversed int32 row reduction still takes 0.654 ms against 0.382 ms, with 97.3% of sampled
time in `AxisReductionScalarHelper`. Keep it planned. At this survey baseline `isnan(int32)` took
0.154 ms against 0.326 ms. See the [integer mask results](#constant-integer-classification-masks)
for subsequent measurements. The other pending item, float64 sort, also affects `unique`.

### Same-dtype broadcast copies

The original int32 trace spent 98.3% of sampled time in `WordCopyStrided4B`. The general copy
walked a repeated row across columns even though `order='K'` put each column in contiguous
storage. For a 1024² view the input strides are `(0, 1)` and the output strides are `(1, 1024)`.
One raw element therefore supplies all 1024 slots of a column.

The change in `98e01545` extends [NDIter.CopyAs](../../src/NumSharp.Core/Backends/Iterators/NDIter.cs)
to use the [broadcast cast traversal](#broadcast-casts) for matching numeric dtypes as well.
[ConvertValue](../../src/NumSharp.Core/Backends/Iterators/NDIterCasting.cs) already copies raw bytes
for equal types. [ReplicateFirstElement](../../src/NumSharp.Core/Backends/Kernels/ILKernelGenerator.Reduction.cs)
fills the remaining slots without a temporary row or a new kernel. Dispatch reads the allocated strides,
so a C-order copy of a repeated row still uses the existing row copy. The default minimum run is 64
elements. Scalar broadcasts, empty inputs, strings, `copy=False` identity returns, and assignments
into existing storage keep their original paths.

#### Measured copy performance

The [paired results](broadcast-copies.csv) compare `c7bb851f` with the engine in `98e01545`.
Each call allocates and returns a fresh writable array. The table shows 1024² inputs, times in
microseconds, and the speedup over the old engine. `NPY/NS` compares NumPy 2.5.4 with the new engine.

| Operation | Dtype | Repeated input | Before µs | After µs | Speedup | NumPy µs | NPY/NS |
|---|---|---|---:|---:|---:|---:|---:|
| `np.copy` | int32 | Row | 3,923.5 | 108.09 | 36.30× | 1,014.3 | 9.38 |
| `np.copy` | float16 | Row | 3,022.0 | 35.69 | 84.68× | 527.75 | 14.79 |
| `np.copy` | float64 | Row | 4,627.4 | 207.85 | 22.26× | 1,786.1 | 8.59 |
| `astype` | int32 | Row | 4,153.0 | 97.01 | 42.81× | 1,055.1 | 10.88 |
| `astype` | float16 | Row | 2,575.6 | 38.54 | 66.83× | 488.35 | 12.67 |
| `astype` | float64 | Row | 4,183.0 | 189.85 | 22.03× | 1,784.1 | 9.40 |
| `np.copy` | int32 | Column | 135.29 | 104.48 | 1.29× | 949.0 | 9.08 |
| `np.copy` | float16 | Column | 507.68 | 46.58 | 10.90× | 493.3 | 10.59 |
| `np.copy` | float64 | Column | 223.69 | 210.44 | 1.06× | 1,829.6 | 8.69 |

Across all 15 numeric dtypes, the median row speedups were **36.30×** for `np.copy` and
**42.81×** for `astype`. Both passes improved all 30 row cases. Repeated columns already write
in contiguous order. Their medians were **2.04×** and **1.78×**, with some 64-bit cases close
to parity. In each operation 14 of 15 column cases won in both passes. Use the individual pass
times when judging small differences. The independent standalone runs showed more variability.

At 64 repeats, `np.copy` improved for all five storage widths in both orientations. The 1024²
int32 test with a reversed source row gained 38.80× and explicit F order gained 40.75×.
Setting `NS_BROADCAST_CAST_MIN_RUN` to `9223372036854775807` removed the row gain (1.04× for
int32 `np.copy`, 1.01× for `astype`). Four extra passes measured 1.01× for dense and 1.03× for
explicit C order. Some small differences reversed across passes. With 64 alternating batches
in each of two further runs, int32 columns measured 1.01× at 32 repeats, 0.95× at 63
(12.53 → 13.20 µs) and 1.45× at 64. Int64 columns at 1024² measured 0.97× in that follow-up.
Treat wide columns as near parity. The 32- and 63-repeat inputs still take the general copy.

#### Copy verification

- The expanded [broadcast oracle](../../test/NumSharp.Tests.Oracle/Fuzz/BroadcastCastOracleTests.cs)
  checks `np.copy` and `astype` against the same expected bytes at 63, 64 and 65 repeats, including
  reversed sources and transposes. Char uses NumPy uint16. Decimal has independent .NET fixtures.
- [Focused tests](../../test/NumSharp.Tests/Casting/BroadcastCastTests.cs) cover raw Boolean bytes,
  signed zero, signaling NaNs, Decimal scale, offsets at the end of the buffer, independent writes,
  multiple broadcast axes and `C/F/A/K`. Guard pages passed 18 unit and two oracle tests per target
  at the default cutoff, with the minimum run set to 2, and with the shortcut disabled.
- CI-filtered Release tests passed 24,359 on .NET 8 and 24,365 on .NET 10, with nine skips each.
  The full Release `FuzzMatrix` oracle passed 241/241 on each framework, including `RandomApiSoak`
  with ten fresh seeds.
- A separate NumPy 2.5.4 sweep covered 6,756 copies, including all 65,536 float16 bit patterns,
  all Boolean storage bytes and all Char codes. Dtypes, logical bytes, shape, C/F flags, ownership
  and writeability matched in every case. Including every stride, 6,588 matched. The unchanged
  baseline, optimized engine and both forced routes produced identical lists of 168 differences,
  all confined to axes of length one.
- [ ] Track singleton strides separately. In 84 cases `broadcast_to` kept a singleton input stride
  where NumPy supplied zero, affecting KEEPORDER. With identical input strides all `np.copy` and
  `ndarray.copy` cases matched. The other 84 were explicit-order `astype` results where
  [RelayoutAstype](../../src/NumSharp.Core/Backends/NDArray.cs) accepted an already contiguous
  layout with a different singleton stride. Neither issue affects which bytes a valid index reads.

#### Reproduce the copy timings

Use detached checkouts of `c7bb851f` and `98e01545` and put the same
[C# probe](../../benchmark/nditer/probes/broadcast_cast_probe.cs) from `e75db72a` in both.
Use the [NumPy twin](../../benchmark/nditer/probes/numpy_twins.py) from `e75db72a`.
On this i9-13900K host set `NS_PROBE_AFFINITY=0x14`, `DOTNET_TC_CallCountingDelayMs=0`,
`OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1`. Run both probes twice, alternating the two C#
checkouts. Save each pass as `before.tsv`, `after.tsv` and `numpy.tsv` and use `join` for a
side-by-side summary.

```powershell
dotnet run -c Release --no-cache benchmark/nditer/probes/broadcast_cast_probe.cs -- copies
python benchmark/nditer/probes/numpy_twins.py broadcast_cast copies
python benchmark/nditer/probes/numpy_twins.py join before.tsv after.tsv numpy.tsv
```

The standalone columns contain the best times from these probes. For the paired columns, load
the two Release assemblies into separate .NET 10.0.1 assembly contexts in one process. Use
`[0, 1, 2, 3, 7, 15, 31, 127]` repeated to the row width and transpose for the column input.
Warm both paths, pause, warm again and time 12 alternating batches per case, disposing each
result. Reverse the case and assembly load orders in a second process. Compare the best batch
per side across the two runs. The CSV also retains each pass's minima and medians. `side` is the
repeat count for a broadcast input. The remaining 68 paired rows cover other sizes, widths and
control layouts. NumPy times appear only for matching inputs with a NumPy dtype or the Char proxy.

### Float16 arg reductions

At the survey baseline,
[ArgReductionAxisHalf](../../src/NumSharp.Core/Backends/Default/Math/Reduction/Default.Reduction.ArgMax.cs)
widened each half to double. The reduction and conversion together accounted for 98.2% of sampled time.
The prototype compared 16 unsigned keys at a time, mapped both zeros to one key and placed NaNs
above all numbers. For `argmin` it flipped the sign bit first. On 1024² float16 values, `argmax`
took 2.166 → 0.116 ms in the first pass. The [shared implementation](#how-the-arg-reductions-work)
reuses the existing float16 value reductions.

### Repeated unary inputs

On the original 1024² float16 `exp` case, 98.7% of samples were in the 2-D loop. A row
broadcast through `np.broadcast_to(x, (1024, 1024))` has only 1024 source values. Computing
the first result row and copying it saved most of the arithmetic in the prototype. The integrated
change also handles repeated values within a row and rows with signed input strides.

#### Which calls reuse results?

[DefaultEngine](../../src/NumSharp.Core/Backends/Default/Math/DefaultEngine.UnaryOp.cs) decides
after dtype resolution, output layout selection and dispatch of `out=` and `where=`. Only a fresh,
unmasked result can qualify. The supported loops are `exp`, `sin`, `cos` and `log` on float16,
float32 and float64 with unchanged dtype, `sqrt` on float16, and `abs` on complex128 producing
float64. The initial comparison showed little or no benefit for float32 and float64 `sqrt`.
Those loops and promoting casts keep their original paths.

The [iterator](../../src/NumSharp.Core/Backends/Iterators/NDIter.Execution.Custom.cs) checks its
coalesced strides in iteration order. It requires a contiguous inner output stride and uses
the existing unary kernel. It needs no extra array.

- **Repeated rows.** The input's next outer stride is zero and the output's is exactly one
  row. [ForEachRows](../../src/NumSharp.Core/Backends/Iterators/NDIter.Execution.Rows.cs)
  computes the first row of each block. The remaining rows get its bytes, preserving signed
  zeros and NaN payloads. For a narrow row the copy doubles a prefix up to at least 4 KiB or
  the end of the block, then keeps copying that prefix. Outer planes still advance independently.
- **Repeated values.** A zero inner input stride means each value repeats across a row.
  Compute the first element and use [ReplicateFirstElement](../../src/NumSharp.Core/Backends/Kernels/ILKernelGenerator.Reduction.cs)
  to fill it. The default minimum run is 64 elements. `NS_BROADCAST_UNARY_MIN_RUN` tunes this
  cutoff for repeated values only. A fully broadcast scalar can coalesce into one such run.
- **Fallbacks.** A nonzero stride on both inner axes, a short inner broadcast, a mask, an
  existing destination, a buffered conversion or an operation outside the list keeps the
  general loop. Public custom iterator bodies retain their original invocation counts.

#### Unary timings

The [92 paired cases](broadcast-unary.csv) compare `edcbc46b` with `b69826b5`. The table uses
1024² elements and microseconds per allocating call. Speedup is the old managed time divided
by the new time. `NPY/NS` is the NumPy time divided by the new time.

| Operation | Input | Layout | Before µs | After µs | Speedup | NumPy µs | NPY/NS |
|---|---|---|---:|---:|---:|---:|---:|
| `exp` | float16 | Row | 10,188.00 | 66.48 | 153.24× | 8,640.10 | 129.96 |
| `exp` | float16 | Column | 7,562.40 | 44.16 | 171.26× | 8,414.00 | 190.55 |
| `exp` | float32 | Row | 743.86 | 112.12 | 6.63× | 1,540.90 | 13.74 |
| `exp` | float64 | Row | 4,323.30 | 268.78 | 16.09× | 6,796.10 | 25.29 |
| `sin` | float64 | Row | 1,834.80 | 350.71 | 5.23× | 4,462.10 | 12.72 |
| `cos` | float32 | Column | 1,169.10 | 150.33 | 7.78× | 1,809.10 | 12.03 |
| `log` | float32 | Row | 1,350.80 | 140.12 | 9.64× | 2,122.50 | 15.15 |
| `sqrt` | float16 | Row | 4,335.50 | 48.02 | 90.29× | 6,684.30 | 139.20 |
| `abs` | complex128 | Row | 4,358.30 | 351.69 | 12.39× | 3,251.40 | 9.25 |
| `abs` | complex128 | Column | 4,778.60 | 254.62 | 18.77× | 4,794.60 | 18.83 |

All 76 eligible cases won in both passes by best batch time. At 1024² the median gain
across 14 operation/dtype pairs was **14.24×** for repeated rows and **18.34×** for columns.
All eight stepped or reversed row cases improved in both passes. The other 16 cases exercise
fallbacks. They had a median of 1.02×, with individual ratios from 0.68× to 1.20×.

Host load varied during testing. A separate four-pass check of the original four repeated-row
workloads measured 133.05× for float16 `exp`, 14.15× for float64 `exp`, 6.89× for float64
`sin` and 12.25× for complex128 `abs` by best times. The dense float16 `exp` control moved from
0.89× in the full sweep to 1.09× in the follow-up. The 63-repeat complex `abs` column control
moved from 0.68× to 1.04×. Neither uses the new path. Treat small differences as inconclusive.

#### Verification of broadcast unary operations

- [Unit tests](../../test/NumSharp.Tests/Backends/Iterators/BroadcastUnaryTests.cs) check
  route selection, independent writes, a sliced input ending on the buffer boundary, complex
  magnitudes on reversed planes, a permuted result, scalar and empty broadcasts, signed zero,
  promotion, masks and strided output. The [oracle extension](../../test/NumSharp.Tests.Oracle/Fuzz/BroadcastUnaryOracleTests.cs)
  repeats the existing NumPy inputs and expected bytes independently, covering 14 loop and
  dtype pairs across 63, 64 and 65 repeats, including reversed rows and transposed columns.
- With `NUMSHARP_DEBUG_GUARD_PAGES=1` the five focused unit tests and new oracle test passed
  on both .NET 8 and .NET 10.
- A separate sweep ran 7,066 cases per configuration with guard pages, including every float16 bit
  pattern in both orientations for `exp`, `sin`, `cos`, `log` and `sqrt`. All matched NumPy 2.5.4
  on raw logical bytes, dtype, shape, strides, ownership and writeability. The original assembly
  and the new one agreed. The new path ran on 5,680 cases on both frameworks and on .NET 10
  with hardware intrinsics disabled. Lowering the inner cutoff to 2 exercised it on all 7,066
  cases. Disabling repeated-value fills left 4,289 row cases. Both runs also passed.
- For float16 `exp` and `sin`, a separate check covered every binary16 encoding before and after
  initializing the [dense tables](#how-the-tables-work). Broadcasting left cold tables uninitialized,
  the dense call built them and subsequent broadcasts still used the iterator. All ten checks per
  framework matched NumPy.
- On the final base, Release `TestCategory=FuzzMatrix` passed 244/244 on both .NET 8 and
  .NET 10, including the ten-seed random soak. The CI filter passed 24,378 tests on .NET 8 and
  24,384 on .NET 10, with nine skips each. On the earlier `41fd4dca` base, the unrelated
  `np.nonzero` timing test took 59 ms against its 32 ms limit once. It passed in isolation,
  on a full rerun and on the final base without a change to that test or its limit.

#### Reproduce the unary comparison

Use separate detached checkouts for the two builds. Use the [C# probe](../../benchmark/nditer/probes/broadcast_unary_probe.cs)
and [NumPy twin](../../benchmark/nditer/probes/numpy_twins.py) from `9706fd98`. The input directory holds
the shared data and NumPy digests. Both C# paths check dtype, shape, element strides, flags and the
SHA-256 digest of every output byte before timing. Two isolated assembly contexts load the libraries
in the same process. The process warms both calls, pauses for tiering, warms again and alternates
the order of 12 timed batches. Each call disposes its result. Reverse case and load order in the
second process. Take the minimum time per side across the two runs. The CSV retains both pass
times and the managed batch medians.

Run from the benchmark checkout on the i9-13900K host with the paths to the two Release
`net10.0/NumSharp.dll` files in `$before` and `$after`. Use Python with NumPy 2.5.4.

```powershell
$env:NS_PROBE_AFFINITY = '0x14'
$env:DOTNET_TC_CallCountingDelayMs = '0'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$fixtures = Join-Path $env:TEMP 'numsharp-broadcast-unary'
$probe = 'benchmark/nditer/probes/broadcast_unary_probe.cs'
python benchmark/nditer/probes/numpy_twins.py broadcast_unary $fixtures
dotnet run -c Release --no-cache $probe -- $fixtures $before $after
python benchmark/nditer/probes/numpy_twins.py broadcast_unary $fixtures
dotnet run -c Release --no-cache $probe -- $fixtures $before $after reverse
```

### Close comparisons on views

The [dense close scan](../../src/NumSharp.Core/Backends/Kernels/CloseScan.cs) already takes 0.413 ms
on flat float64 pairs. For a step-two first input the composition requests ten buffers. The trial
loaded only the selected lanes and wrote one mask, taking 7.047 → 0.618 ms. Reversed outer rows
and a single reference row can reuse the contiguous inner scan. Retain separate multiplication and
addition, finite-reference asymmetry, equal infinities, `equal_nan` and the iterator's output order.
Check both operand directions and end-of-buffer tails before extending the same scan to `allclose`.

### Float16 transcendental tables

The float16 `sin` and `exp` kernels accounted for 98.5% and 97.3% of their respective samples. Build
one 128 KiB table per operation with the current kernel, indexed by the 16 raw input bits. All 65,536
outputs for each operation matched NumPy byte for byte on this host, including the broadcast check.
The default timing range was [0.25, 0.75). A separate shuffled full-domain workload still gained
29.32× on `exp` and 36.72× on `sin` with warm tables at 1,048,576 inputs.

Table construction on every call cost about 0.5 ms. With 16,384 values both operations fell to 0.17×.
For both operations the first winning size tested was 102,400 elements, with only 1.02–1.08× across
the four measurements. At 65,536 inputs both lost. At 147,456 both won by at least 1.35×.
The [runtime tables](#how-the-tables-work) account for first-use costs and initialize independently.
[Broadcast operands](#repeated-unary-inputs) reuse results in the iterator, even with a warm lookup
table. Dense operands still take the lookup path when eligible.

### Repeat with a scalar count

The original [repeat](../../src/NumSharp.Core/Backends/Unmanaged/UnmanagedStorage.ItemSelection.cs)
allocated zeroed storage before writing every element. A trial allocating for overwrite and keeping the existing
repeat kernel gained 2.55× on flat int32 and 2.87× on flat float64. Vector duplication for count two
raised those gains to 5.95× and 4.07×. The trial fixes the count and layout and omits general validation.
At 1984² float64 inputs (60.06 MiB output), duplication still gained 2.48×. At 2048² it lost
(0.88–0.96× in the follow-up). At 2112² results were mixed. The [pool](../../src/NumSharp.Core/Backends/Unmanaged/Pooling/SizeBucketedBufferPool.cs)
excludes allocations at or above 64 MiB. The [implementation and verification](#repeat-two-across-dtypes)
cover the cutoff and all 15 numeric storage types.

### Float64 unique and sort

The original trace attributed 62.4% of `unique` samples and 83.0% of random float64 `sort` samples
to the radix histogram and sort. The prototype saved about 24 MiB of managed allocation on
1,048,576 float64 values. It could sort twice on NaNs. The
[flat implementation](../../src/NumSharp.Core/Backends/Default/Manipulation/Default.Unique.Kwargs.cs)
handles those NaNs in one sort and covers `np.unique`, `unique_values`, `unique_counts`, `unique_inverse` and
`unique_all` across all 15 numeric dtypes. Both `NDArray.unique` forms call the same engine.
The general `np.sort` kernel, multidimensional axis comparison, text sorting and long-indexed
fallback algorithms are unchanged.

#### What is reused

- For flat float32 and float64 values or counts, the engine makes an owning C-order copy. It
  moves NaNs to the tail with NumPy 2.5.4's end swaps and uses the prefix for radix keys, then
  sorted values. Only the alternate radix column and histogram need pooled scratch.
- Indexed inputs except decimal use a stable argsort and gather, including float16 and complex128. When every
  value is distinct, the gather becomes the result and the permutation can become the indices.
  Counts are ones and the inverse scatters ranks to input positions. Decimal uses a paired BCL
  sort and takes the smallest original position per run to recover first indices.
- For duplicates the engine counts adjacent differences without allocating a mask, then emits
  the requested outputs together into exact-sized arrays. A short result cannot retain the large
  work buffer. Collapsing a NaN tail keeps its first sorted representative and includes the
  whole tail in counts and inverse indices. The inverse is reshaped to the input once.
- One-byte keys index a 256-entry frequency table. Nonzero Boolean bytes form a single run,
  including raw byte views. For other integer keys and char, small sets sort directly in their
  output buffers. At `clamp(n / 8, 2048, 131072)` observed distinct values, the engine switches
  to a full radix sort. The earlier fixed 131,072 limit left even a completely distinct
  65,536-element line doing a hash followed by a comparison sort. Complex hashing retains its
  existing NaN and cardinality rules. It sorts or gathers the non-NaN values into the final output.

#### Unique timings

Compare `04eca717` with `5862659e`. The [126-case results](unique-family.csv) include both
orders, per-call managed bytes, batch medians and NumPy measurements. Before/after is the
speedup over the prior engine. NPY/NS divides NumPy time by the optimized engine time.
The [four earlier passes](unique-family-shared.csv) used mask `0x14`. Another benchmark
shared those cores for part of the run, and individual timings varied considerably. The
main comparison uses two other P-cores, logical CPUs 10 and 12, for all three implementations.

**122 of 126 cases ran faster**, with a median gain of **1.67×**. Of those, 119 were faster
in both orders. All 126 used fewer managed bytes. On 1,048,576 random distinct float64
values, `unique` saved 5.71 ms and 24.02 MiB per call. In the four shared-core passes the
same call gained 1.46–1.59×. Across the shared-core matrix, 125 cases
improved by best time. Boolean `unique_inverse` varied from 0.72× to 2.29× there, versus
1.24× and 1.62× on the second pair. Treat absolute timings and NumPy ratios as host-specific.

The float64 measurements below use 1,048,576 elements. The repeated input has 201 distinct values.

| Float64 input | API | Before ms | After ms | Gain | NumPy ms | NPY/NS | Managed bytes before | Managed bytes after |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Random distinct | `unique` | 34.02 | 28.31 | 1.20× | 32.29 | 1.14 | 25,182,928 | 688 |
| Random distinct | `unique_values` | 34.47 | 30.37 | 1.14× | 33.06 | 1.09 | 25,183,184 | 944 |
| Random distinct | `unique_counts` | 35.61 | 30.14 | 1.18× | 33.18 | 1.10 | 25,183,752 | 1,512 |
| Random distinct | `unique_inverse` | 72.46 | 70.87 | 1.02× | 148.24 | 2.09 | 26,220,024 | 4,560 |
| Random distinct | `unique_all` | 104.81 | 77.72 | 1.35× | 275.07 | 3.54 | 26,229,016 | 5,184 |
| 201 values | `unique` | 21.80 | 15.78 | 1.38× | 11.20 | 0.71 | 25,182,928 | 1,280 |
| 201 values | `unique_values` | 18.12 | 15.77 | 1.15× | 13.71 | 0.87 | 25,183,184 | 1,536 |
| 201 values | `unique_counts` | 21.37 | 14.34 | 1.49× | 12.80 | 0.89 | 25,183,752 | 2,144 |
| 201 values | `unique_inverse` | 39.54 | 28.00 | 1.41× | 90.16 | 3.22 | 26,219,872 | 5,152 |
| 201 values | `unique_all` | 41.47 | 32.98 | 1.26× | 165.36 | 5.01 | 26,229,048 | 6,368 |
| Sorted distinct | `unique` | 30.41 | 28.39 | 1.07× | 23.24 | 0.82 | 25,182,928 | 688 |

The managed byte counts include result wrappers and disposal on the measuring thread.
They exclude native array buffers and pooled scratch. Process working set was outside this measurement.

#### Across all 15 numeric dtypes

These are before/after speedups on 65,536 random elements per dtype. The median across
these 75 cases was 1.87×. Input cardinality depends on the dtype. The CSV also includes
reversed step-two views, a 262,144-element int32 permutation and 32-element float64 controls.

| Dtype | `unique` | `unique_values` | `unique_counts` | `unique_inverse` | `unique_all` |
|---|---:|---:|---:|---:|---:|
| bool | 3.14× | 2.71× | 3.71× | 1.62× | 1.36× |
| uint8 | 5.95× | 6.27× | 8.40× | 1.58× | 1.72× |
| int8 | 6.23× | 7.28× | 9.84× | 2.00× | 1.76× |
| uint16 | 5.70× | 6.37× | 6.63× | 1.95× | 2.50× |
| int16 | 4.75× | 4.67× | 6.40× | 1.69× | 2.05× |
| uint32 | 4.91× | 4.28× | 6.43× | 2.11× | 1.65× |
| int32 | 5.18× | 5.70× | 6.46× | 1.52× | 1.87× |
| uint64 | 3.62× | 3.83× | 4.35× | 1.48× | 1.98× |
| int64 | 3.52× | 4.34× | 4.86× | 1.17× | 1.43× |
| char | 3.93× | 4.39× | 4.54× | 1.23× | 1.68× |
| float16 | 1.28× | 1.27× | 1.54× | 1.32× | 1.71× |
| float32 | 1.60× | 1.14× | 1.47× | 1.89× | 1.47× |
| float64 | 1.24× | 1.35× | 1.19× | 1.40× | 1.64× |
| decimal | 0.96× | 1.24× | 1.12× | 0.98× | 1.15× |
| complex128 | 1.21× | 1.02× | 1.05× | 1.16× | 1.11× |

Four cases took longer by best time. The 32-element float64 `unique_inverse` rose from
2.67 to 2.88 µs. Random decimal `unique` took 6.54 ms versus 6.26 ms, decimal
`unique_inverse` took 7.67 ms versus 7.54 ms, and reversed decimal `unique_values` took
2.55 ms versus 2.52 ms. These four cases improved in the shared-core measurements.
Only the allocation savings were consistent for them across both CPU pairs.
See the [decimal and short float64 follow-up](#decimal-and-short-float64-follow-up)
for the direct comparisons on these four inputs.

#### Unique verification

- Each C# build checks every requested output's dtype, shape, writeability and C-order SHA-256
  against the same NumPy fixtures before timing, including ownership of the values. The integer
  and complex `unique_values` reference is sorted outside the timer because NumPy returns
  platform-dependent hash order. NumSharp keeps its existing sorted order. For CLR char and
  decimal the benchmark uses exact uint16 and integral int64 references, respectively, with
  no NumPy timing ratio. A separate decimal test covers equal values written at different scales.
- The [focused tests](../../test/NumSharp.Tests/Manipulation/np.unique.Storage.Test.cs) check
  result isolation, final-buffer vector boundaries, NaN payloads, raw Boolean bytes and decimal
  first indices. The [additional oracle test](../../test/NumSharp.Tests.Oracle/Fuzz/UniqueStorageOracleTests.cs)
  reuses independent `unique_all` tuples from NumPy to check descending distinct values and
  three broadcast sizes across all eight output flag combinations.
- Existing sort tie differences remain. In particular, float32/64 values and counts keep
  negative zero first when both zero signs occur. NumPy's default sort can select either sign
  depending on input and CPU. Indexed operations use stable order. The [unique rules](../../.claude/rules/unique.md)
  describe the other equal-key and hash-order differences.
- The Release unit suite with `TestCategory!=OpenBugs&TestCategory!=HighMemory` passed on .NET 8
  (24,401 passed) and .NET 10 (24,407 passed). Each skipped nine unrelated tests. With
  `NUMSHARP_DEBUG_GUARD_PAGES=1`, 208 focused tests and the additional oracle test passed
  on each framework. The pool-counter test ran only in the normal suite.
- Release `TestCategory=FuzzMatrix` passed **247/247 with no skips on each framework**,
  including `UniqueStorage_NumPy`, both lifetime checks and `RandomApiSoak`. The ten fresh
  seeds were `47125154, 68802799, 582768870, 1071900442, 1527736110, 1786456444, 2182802009,
  2313654770, 3326356583, 3845747184`. The unit and oracle assemblies loaded matching engine
  builds on each framework. The measured .NET 10 DLL matched the tested one by SHA-256.

#### Reproduce the unique comparison

Build both detached trees in Release for .NET 10. Run the [probe](../../benchmark/nditer/probes/unique_probe.cs)
from the candidate, using absolute paths to the two `NumSharp.dll` files for `$before` and
`$after`. The [Python twin](../../benchmark/nditer/probes/numpy_twins.py) uses NumPy 2.5.4.
Both processes run on the same two cores of the i9-13900K, with single-threaded operations.
Two isolated assembly load contexts alternate the timed batches in one process. Each side
warms up, pauses for tiering, warms again and runs 12 batches. The second pass reverses
load and case order. Each CSV reports the best time and minimum managed allocation per side
across its own passes. Each run captures allocations on one extra call after the timing loop.

```powershell
$env:NS_PROBE_AFFINITY = '0x1400'
$env:DOTNET_TC_CallCountingDelayMs = '0'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$fixtures = Join-Path $env:TEMP 'numsharp-unique'
$probe = 'benchmark/nditer/probes/unique_probe.cs'
python benchmark/nditer/probes/numpy_twins.py unique_family $fixtures
dotnet run -c Release --no-cache $probe -- $fixtures $before $after
python benchmark/nditer/probes/numpy_twins.py unique_family $fixtures
dotnet run -c Release --no-cache $probe -- $fixtures $before $after reverse
```

#### Decimal and short float64 follow-up

**Integrated on 17 December 2026.** The initial results varied with machine load. In a replay
of `c5bbcf19` against `04eca717`, only reversed decimal `unique_values` was slower in both
orders. The follow-up compares the same inputs against two baselines.

- [Decimal sorting](../../src/NumSharp.Core/Backends/Default/Manipulation/Default.Unique.Radix.cs)
  uses integer keys on inputs of at least 4,096 elements when every value has the same scale,
  every coefficient has magnitude at most `Int64.MaxValue` and no value is negative zero.
  Ordering the signed coefficients is then exact.
  An ordered input keeps its original values and identity permutation. Otherwise
  the private copy provides both radix buffers. Expanding from the lower half runs backward
  and expanding from the upper half runs forward so an unread key survives every write.
  Restoring each coefficient at the original scale avoids floating-point conversions.
  The first failed check leaves the whole input to the existing decimal comparer.
- For a float64 index or inverse of at most 120 elements, the engine directly calls the
  stable insertion sort already used at that size. A stack buffer of up to 960 bytes holds
  keys. The zero signs compare equal, NaNs sort last in original order, and the gather
  preserves the original bits. Longer inputs still use the axis sorter.

**Choosing the decimal cutoff.** The [cutoff measurements](unique-decimal-cutoff.csv) compare
`a40dd109` with the first implementation at `534a764f`. At 128–257 elements, converting keys
and preparing the radix histogram outweighed the gain from sorting by integer coefficients.
The eight initial cases ran at 0.55–0.83×. A further 68 cases covered random, sorted, constant,
five-value and wide-coefficient inputs. Sorted `unique_inverse` was still at 0.88× at 2,048.
At 4,096 every tested distribution improved in both run orders of that sweep. A second
comparison at `ea2fafce` measured 78.93 µs for the sorted 4,096-element inverse versus
77.43 µs before. The eligibility scan now detects nondecreasing values and skips the sort.
Shorter decimal inputs keep the comparison sort. The regression tests exercise 4,095,
4,096 and 4,097 elements.

**Results.** All four cases were faster in both run orders against both baselines.
The times and managed bytes below are from the [comparison with `35fd6a38`](unique-followup.csv).
The last speedup column comes from a [separate paired comparison with `04eca717`](unique-followup-original.csv),
the build before the storage optimization.

| Case | Input | Before µs | After µs | Gain vs `35fd6a38` | Gain vs `04eca717` | Managed bytes per call |
|---|---|---:|---:|---:|---:|---:|
| decimal `unique` | random, 65,536 | 5,108.30 | 1,616.77 | 3.16× | 2.92× | 1,216 → 1,248 |
| decimal `unique_inverse` | random, 65,536 | 5,527.30 | 1,849.10 | 2.99× | 3.01× | 3,048 → 3,112 |
| decimal `unique_values` | reversed step two, 32,769 | 1,768.70 | 350.46 | 5.05× | 4.94× | 1,784 → 1,816 |
| float64 `unique_inverse` | random, 32 | 2.04 | 1.09 | 1.87× | 3.34× | 4,592 → 2,456 |

All 268 cases matched the reference checks in both orders. Every one of the 41 decimal and
38 short float64 cases using the new paths improved in both orders, with median speedups of
2.99× and 1.65× respectively. The sorted decimal inverse at 4,096 fell from 72.57 to
33.25 µs (2.18×). The three target decimal calls added 32–64 managed bytes each. The pool
also provides a 16 KiB histogram and, when indexing, an alternate 8-byte index per input
on the radix path. The short float64 inverse saved 2,136 managed bytes.

The remaining 189 controls had a median speedup of 0.995×. Individual measurements moved
in both directions. The lowest ratio was 0.91× for 1,025 random decimal values on the
comparison sort. These measurements do not establish a speedup outside the two new paths.

**Verification.** The [regression tests](../../test/NumSharp.Tests/Manipulation/np.unique.ShortAndDecimal.Test.cs)
check both radix buffers, a last-element rejection, signed zero, NaN payloads, views and
the insertion cutoff. The [oracle cases](../../test/NumSharp.Tests.Oracle/Fuzz/UniqueStorageOracleTests.cs)
extend NumPy's existing rank and count fixtures to the short float64 boundary and to
decimal scales 0, 2 and 28. Under guard pages, all 213 focused unit tests and both
focused oracle tests passed on .NET 8 and .NET 10. An additional local NumPy 2.5.4 check
with RNG seed 7091 matched 706 inputs on each framework, including 464 decimal cases
of 4,097 elements across scales 0–28 and 242 float64 inputs spanning lengths 1–121.

After integrating the latest `journey5` changes, the Release unit filter
`TestCategory!=OpenBugs&TestCategory!=HighMemory` passed 24,422 tests on .NET 8 and 24,428
on .NET 10. Both skipped nine unrelated tests. An earlier .NET 8
run hit the 10-second timeout in `ExtractShape_FromArray`. The isolated rerun took 21 ms
on .NET 8 and 18 ms on .NET 10. Both complete suites then passed with the timeout unchanged. Release
`TestCategory=FuzzMatrix` passed **251/251 on both frameworks with zero skips**.
`RandomApiSoak` ran with fresh seeds `140701394, 428500091, 1218316035, 1401476132,
1614045091, 2503055575, 2584763877, 2613889652, 3628621826, 3928292375`. The measured
.NET 10 engine matched both test projects' DLLs by SHA-256.

**Reproduction.** Use the commands above with `35fd6a38` as `$before` and `2d5490bc` as
`$after`, adding `extended` after `$fixtures` on both Python calls. The first 126 inputs
and reference digests match the original matrix. The extra 142 cover tied and distinct short float64 arrays, decimal
cents around the length cutoff, scale 28, mixed scales and the cutoff sweep. The extended
[NumPy twin](../../benchmark/nditer/probes/numpy_twins.py) computes decimal references
using Python `decimal.Decimal` object arrays and sends exact int64 coefficients for comparison.
There is no native NumPy decimal timing ratio. The C# probe verifies scale on fixed-scale
fixtures and numerical equality on mixed scales where equivalent representations can tie.
For the separate comparison with `04eca717`, use its DLL as `$before` and restrict
`cases.tsv` to the four keys in [the original comparison](unique-followup-original.csv).
Each comparison times its own candidate in both orders.

### Complex close comparisons

**Integrated on 17 December 2026.** [Engine change `d8efb0eb`](../../src/NumSharp.Core/Backends/Kernels/CloseScan.Complex.cs)
and [paired benchmark `290d6cb3`](../../benchmark/nditer/probes/complex_close_probe.cs).
The original survey assigned 41.7% of `isclose` samples to complex magnitude. Its trial gave
1.38× on a million random pairs but 0.91× at 16,384. The integrated kernel measured 6.36× and
3.33× respectively on .NET 10. The survey's equal-input `allclose` reused one array. Separate
equal buffers and near-equal pairs are measured below.

#### Eligibility and arithmetic

- [GetClosePath](../../src/NumSharp.Core/Backends/Default/Logic/Default.IsClose.cs) admits
  two nonempty complex128 arrays of the same shape that share C or F traversal order. Offsets are
  applied independently. The [follow-up](#complex-close-comparisons-on-views-and-mixed-inputs)
  covers the remaining numeric complex cases. Custom engines keep the existing composition.
  The real-valued eligibility rules are unchanged.
- [CloseScan](../../src/NumSharp.Core/Backends/Kernels/CloseScan.cs) either writes the final Boolean
  mask or returns false at the first failing block for `allclose`. It tests actual equality even
  when both arguments refer to one array, since NaNs can make that comparison fail.
- On x86 with FMA, a block contains four complex values. When all components compare equal, the
  block passes without computing either magnitude. For other finite blocks the kernel evaluates
  `abs(a - b) <= atol + rtol * abs(b)` and includes exactly equal lanes. It restores the original
  lane order when packing the result bytes.
- The vector norm follows NumPy's `simd_cabsolute_f64` in `loops_unary_complex.dispatch.c.src`.
  With `hi` and `lo` the larger and smaller component magnitudes, the result is
  `hi * sqrt(fma(lo / hi, lo / hi, 1))`. The zero vector uses a zero ratio. The tolerance
  multiplication and addition round **separately**, as in `numpy/_core/numeric.py`.
  JIT disassembly confirmed two fused instructions inside the norms and a separate multiply
  and add for the tolerance.
- Exceptional blocks, tails and hosts without x86 FMA use [NDComplexMath.Abs](../../src/NumSharp.Core/Utilities/NDComplexMath.cs).
  Only the reference `b` must be finite for the tolerance comparison. A difference of infinity
  can satisfy an infinite tolerance. Exact equality accepts equal infinities and either zero sign.
  Under `equal_nan`, a NaN anywhere in each element is sufficient, even in opposite components.

#### Parity and safety

- [x] NumPy 2.4.2 and 2.5.4 produced byte-identical references for 11,928 cases and 3,905,298
  mask elements per replay. Checks covered the Boolean dtype, shape, strides, ownership,
  writeability, C/F flags, SHA-256 of every mask, `allclose` results and unchanged input bytes.
- [x] All 119,280 comparisons passed under guard pages on .NET 8 and .NET 10. Each framework
  ran with normal hardware and with AVX2, FMA, BMI2 or all hardware intrinsics requested off.
  .NET 8 honored each switch. On this .NET 10 host the FMA and BMI2 switches alone retained
  both features. Disabling AVX2 disabled both and exercised the scalar path.
- [x] [ComplexCloseTests](../../test/NumSharp.Tests/Logic/ComplexCloseTests.cs) covers all 20,736
  pairings of 144 complex edge values, two independent one-ULP rounding decisions, NaNs in
  opposite components, end-of-buffer views and failures at every lane. The larger replay adds
  arbitrary double bit patterns, adjacent tolerances, negative and infinite tolerances, overflow,
  F order, offsets, permutations, broadcasting, mixed real inputs and strong and weak scalars.
- [x] The baseline already matched the mask bytes and reductions. The fused layout corrected
  24 singleton-stride differences. A further 264 cases repeated the same scalar ownership issue.
  The shared `isclose` fallback now returns the owned, read-only scalar for a 0-d result and keeps
  the array view for higher ranks, following NumPy's `result[()]`.
- [x] All 42 focused tests passed in eight guard-page runs across both frameworks. The CI-filtered
  unit suite passed 24,394 tests on .NET 8 and 24,400 on .NET 10, with nine skips per framework.
  `FuzzMatrix` passed 245 tests per framework and skipped only the nightly `RandomApiSoak`.
  Both suites finished with zero failures. The two engine builds had identical warning sets.

#### Performance on dense complex128 inputs

[.NET 10 measurements](complex-close.csv) and [.NET 8 measurements](complex-close-net8.csv)
contain all 72 rows for each runtime. All 64 eligible cases improved by both best time and
median paired ratio on each framework. The fewest wins for any eligible case were 21 of 24.
The eight controls used reversed views, broadcasts, mixed real/complex arrays or a scalar.
Their median best-time ratio was 0.995× on .NET 10 and 1.008× on .NET 8.

The table shows 1,048,576 pairs. Times are milliseconds per call on .NET 10 and NumPy 2.5.4.
Gain divides the best baseline batch by the best optimized batch. NPY/NS divides NumPy time
by optimized NumSharp time. The final column uses the two .NET 8 builds. All ratios use
unrounded measurements.

| Operation | Input | Before | After | NumPy | Gain | NPY/NS | .NET 8 gain |
|---|---|---:|---:|---:|---:|---:|---:|
| `isclose` | Random | 15.531 | 2.440 | 31.547 | 6.36× | 12.93 | 10.69× |
| `isclose` | Equal, distinct buffers | 15.582 | 1.380 | 24.770 | 11.29× | 17.95 | 13.72× |
| `isclose` | Near-equal | 17.041 | 2.438 | 21.686 | 6.99× | 8.90 | 8.17× |
| `isclose` | Matched NaNs | 16.716 | 2.607 | 30.521 | 6.41× | 11.71 | 8.46× |
| `isclose` | Near-equal, F order | 12.925 | 2.493 | 24.809 | 5.18× | 9.95 | 7.88× |
| `allclose` | Same buffer | 14.553 | 0.560 | 24.031 | 26.01× | 42.95 | 19.90× |
| `allclose` | Equal, distinct buffers | 13.427 | 1.202 | 24.036 | 11.17× | 19.99 | 14.36× |
| `allclose` | Near-equal | 16.099 | 2.456 | 24.044 | 6.56× | 9.79 | 9.00× |
| `allclose` | Matched NaNs | 17.601 | 2.686 | 33.071 | 6.55× | 12.31 | 8.07× |
| `allclose` | Mismatch halfway | 14.467 | 1.142 | 24.698 | 12.67× | 21.62 | 17.78× |
| `allclose` | Last pair differs | 14.819 | 2.430 | 23.520 | 6.10× | 9.68 | 8.66× |

- **Full scans.** Near-equal arrays use distinct buffers with a nonzero component difference
  at every position. The last-mismatch case changes only the last reference to zero. The NaN
  case places a real NaN on the left and an imaginary NaN on the right every 97 positions.
- **Early exits.** Random, first-mismatch and custom-tolerance `allclose` rows can stop in the
  first few positions. Their ratios in the CSV reflect skipped work and should not be treated
  as throughput gains. A midpoint mismatch and a last mismatch show how the cost grows.
- **Allocation.** The median managed allocation per fused `allclose` call was zero bytes for
  every eligible row. For `isclose` it was 872 or 912 bytes, down from 7,168–9,360 bytes. These
  counters exclude unmanaged storage. The fused scan needs only the final one-byte-per-element
  mask for `isclose` and no array-sized buffer for `allclose`.

#### Reproduce the complex comparison

Use detached worktrees at `3c547bc8` and `d8efb0eb`. Build `src/NumSharp.Core` in Release in
each. From a checkout containing the probes, use the [NumPy twin](../../benchmark/nditer/probes/numpy_twins.py)
and [C# probe](../../benchmark/nditer/probes/complex_close_probe.cs). The affinity below selects
the measured i9-13900K's two P-cores. Set `$before` and `$after` to the respective absolute paths
to `src/NumSharp.Core/bin/Release/net10.0/NumSharp.dll`.

```powershell
$env:NS_PROBE_AFFINITY = "0x14"
$env:DOTNET_TC_CallCountingDelayMs = "0"
$env:OPENBLAS_NUM_THREADS = "1"
$fixtures = Join-Path $env:TEMP "numsharp-complex-close"
python benchmark/nditer/probes/numpy_twins.py complex_close $fixtures
dotnet run -c Release --no-cache benchmark/nditer/probes/complex_close_probe.cs -- $fixtures $before $after
dotnet run -c Release --no-cache benchmark/nditer/probes/complex_close_probe.cs -- $fixtures $before $after reverse
```

The twin uses the survey's `default_rng(4901 + 2*n)` complex data and writes the input arrays
and expected results. Both builds verify the complete mask and reduction before each timing row.
The C# probe loads the two assemblies into separate contexts in one process, warms both, pauses
for compilation, then calibrates each batch separately. It alternates run order for 12 batches.
A second process reverses assembly load order, case order and which build runs first. The CSV's paired
median is the median of 24 individual baseline/optimized time ratios. The NumPy times use the
best of three warmed runs.

### Complex close comparisons on views and mixed inputs

**Integrated on 17 December 2026.** Follow-up to the [dense complex scan](#complex-close-comparisons).
The final timing comparison covers `a40dd109` through `fb64289f`. Regression tests are in
`c4d3b4c0` and `685eeea4`.

#### What changed

- [The dispatcher](../../src/NumSharp.Core/Backends/Default/Logic/Default.IsClose.cs) keeps the
  common C or F dense path. Other nonempty, broadcastable numeric pairs with at least one complex
  operand go through [NDIter](../../src/NumSharp.Core/Backends/Kernels/CloseScan.ComplexViews.cs).
  Custom engines, empty inputs and incompatible shapes retain the existing operator behavior.
  String validation still comes first. Real-only comparisons and `array_equal` are unchanged.
- The iterator supplies offsets and signed byte strides. Contiguous complex rows use the existing
  scan directly. Other rows gather at most 128 pairs at a time, including zero-stride inputs.
  `isclose` creates the Boolean mask in the order of NumPy's final OR. A broadcast reference can
  change that order once `abs(y)` has materialized. The kernel replays the layout decisions with
  shapes alone. `allclose` skips that work and stops on the first failing block.
- The reference determines the precision of `atol + rtol * abs(b)`. Integer and Boolean references
  promote to float64. Float16 and float32 round the product and sum separately in their own dtype.
  A weak complex literal beside either of those dtypes produces a complex64 difference. A strong
  zero-dimensional complex128 operand keeps the difference complex128. A weak reference evaluates
  its tolerance with Python scalar arithmetic. A zero-dimensional output owns an immutable Boolean.
- The first scalar implementation of the low-precision cases regressed in the pilot.
  [The revised loop](../../src/NumSharp.Core/Backends/Kernels/CloseScan.ComplexNarrow.cs) handles
  eight real lanes with AVX2 and FMA. Tails, exceptional blocks and unsupported hardware retain
  the scalar formula. A NaN still counts when the other component is infinite. For a repeated
  float16 or float32 column, the loop loads the value and rounds the tolerance once per row.

#### NumPy checks for views and scalars

- NumPy 2.4.2 and 2.5.4 produced identical answers for **37,780 comparisons** (37,764 distinct
  cases, with 16 repeated infinity boundaries). The first 29,908
  cover arbitrary complex bits, signed and zero strides, offsets, C/F order, permutations, 1,400
  randomized broadcast layouts, scalar forms, dtype pairs in both orders and early exits. The
  other 7,872 target adjacent representable values around the low-precision cutoffs.
  Char uses uint16 code units and Decimal uses exactly representable float64 values as proxies.
  Neither extension has a corresponding NumPy numeric dtype.
- [Regression tests](../../test/NumSharp.Tests/Logic/ComplexCloseViewTests.cs) cover the mask
  values, strides, ownership, writeability and reduction. For example, for a float32 array `[1]`
  and `rtol=0, atol=1e-9`, `isclose(1+1e-9j, array)` is true with a weak literal and false with
  a strong 0-d complex array. The two differences have different precision.
- The pre-extension build at `04eca717` differed on 337 layouts and 18 masks in the first set.
  The optimized scan matched every mask byte, dtype, shape, stride, ownership, writeability,
  contiguity and `allclose` result. The inputs stayed byte-identical. The runs used guard pages
  on .NET 8 and .NET 10. Both ran with and without hardware intrinsics. On .NET 8 we also
  disabled FMA, AVX2 and BMI2 individually. On this .NET 10 runtime disabling AVX2 disabled all
  three, while the individual FMA and BMI2 switches left those features enabled.
- All 51 focused tests passed on both runtimes under guard pages in the five requested
  configurations. Release builds had the same compiler warnings as their baseline. With
  `OpenBugs` and `HighMemory` excluded, the final unit suites passed 24,417 tests on .NET 8
  and 24,423 on .NET 10, with nine skipped per runtime. On earlier builds an unrelated
  `nonzero` wall-clock assertion exceeded its limit under load. It passed in isolation and
  on the final full runs without changing the assertion.
- The standard `FuzzMatrix` passed 249 tests per runtime and skipped the nightly random soak.
  A diagnostic replay had inherited guard pages and the AVX2-off switch. Guard pages bypass
  the pool and therefore fail pool-accounting assertions. On .NET 10 the switch also disabled
  FMA, exposing an existing complex `square` NaN-sign difference. For the same input, both the
  unchanged parent and candidate produced the same bits with each setting. No oracle exceptions
  or tolerances were added.

#### Performance on views, broadcasts, mixed dtypes and scalars

[.NET 10 measurements](complex-close-views.csv) and [.NET 8 measurements](complex-close-views-net8.csv)
include every timed input. The tables summarize best-time speedups over the previous NumSharp
build. The medians give each measured row the same weight. The two early returns are separate.

| Inputs | Rows per runtime | .NET 10 median | .NET 10 minimum | .NET 8 median | .NET 8 minimum |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stepped, reversed, permuted and conflicting C/F orders | 20 | 3.43× | 2.85× | 4.53× | 2.87× |
| Complex row, column, outer and explicit broadcasts | 18 | 2.46× | 1.72× | 3.83× | 2.16× |
| NumPy real dtypes against complex128, both directions | 96 | 3.48× | 1.47× | 4.37× | 2.79× |
| Char and Decimal, both directions | 16 | 3.47× | 1.63× | 4.23× | 2.76× |
| Mixed-dtype slices and broadcasts | 12 | 3.21× | 1.86× | 4.92× | 2.50× |
| Strong and weak complex scalars with arrays | 16 | 3.01× | 1.83× | 3.66× | 2.20× |
| Weak complex with float16 or float32 | 16 | 12.83× | 3.21× | 15.76× | 3.13× |
| Two scalar operands | 4 | 12.32× | 3.93× | 10.87× | 4.20× |
| **All full scans** | 198 | 3.45× | 1.47× | 4.42× | 2.16× |

Selected .NET 10 full scans, in microseconds. The base length is 1,048,576 unless shown otherwise.

| Operation and input | Before | After | Gain | Paired median | NumPy | NPY/NS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `isclose`, reversed complex arrays | 12,463.10 | 3,584.70 | 3.48× | 3.83× | 34,787.50 | 9.70× |
| `allclose`, C and F inputs | 34,736.00 | 12,181.80 | 2.85× | 2.59× | 82,492.20 | 6.77× |
| `isclose`, broadcast row | 6,270.90 | 2,564.00 | 2.45× | 3.13× | 15,779.50 | 6.15× |
| `allclose`, outer broadcast | 4,813.70 | 2,346.55 | 2.05× | 2.17× | 18,597.70 | 7.93× |
| `isclose`, float32 column at 16,384 | 106.12 | 28.80 | 3.68× | 3.22× | 70.78 | 2.46× |
| `allclose`, float32 column at 16,384 | 102.64 | 22.98 | 4.47× | 3.58× | 74.97 | 3.26× |
| `isclose`, float16 reference | 19,978.40 | 7,688.80 | 2.60× | 3.18× | 31,272.50 | 4.07× |
| `allclose`, uint64 first | 24,036.40 | 4,114.60 | 5.84× | 5.92× | 25,327.00 | 6.16× |
| `isclose`, weak complex reference | 7,107.90 | 2,622.50 | 2.71× | 3.65× | 14,703.40 | 5.61× |
| `allclose`, weak complex with float32 | 10,646.10 | 586.20 | 18.16× | 21.94× | 13,115.10 | 22.37× |

All 200 rows per runtime improved by both best time and paired median. The least consistent
row still won 17 of 24 paired batches on .NET 10 and 19 of 24 on .NET 8. Across the 198 full
scans, the medians of the paired ratios were 4.13× and 4.49× respectively. System load varied
during these measurements, so the paired results are useful alongside the best times.

The 16,384-element float32 column is a regression test for this work. Both best-time ratios
were about 0.92× in the first .NET 10 vector pilot at `f7ad890b`. Reusing each row's tolerance
brought them to 3.68× and 4.47× on the final parent. Both operations won all 24 pairs there.

On the 1,048,576-element first-mismatch input, `allclose` took 0.42 µs on .NET 10 and 0.36 µs
on .NET 8. These numbers measure the early exit. The equivalent full-scan timing depends on the
layout and dtype. Across the full scans, the median managed allocation per call fell from 7,872
to 1,088 bytes for `isclose` and from about 7,870 to 176 bytes for `allclose`. These counts
exclude unmanaged array storage. Only `isclose` allocates a mask the size of the broadcast.

#### Reproducing the mixed comparison

Use the [paired benchmark](../../benchmark/nditer/probes/complex_close_probe.cs) from `6cc58031`
or later. Follow the [dense instructions](#reproduce-the-complex-comparison) with detached Release
builds at `a40dd109` and `fb64289f`, and select `complex_close_views` in the Python command.
The [NumPy twin](../../benchmark/nditer/probes/numpy_twins.py) generates 200 rows. Each .NET
build must match the NumPy result before its row is timed. The `step` and `half-step` cases
select half of the base length in the case name. All `allclose` cases except `early-row`
reach the last element. The scalar pairs have zero dimensions.

The two .NET builds share one process with separate load contexts. Both that process and the
NumPy twin used CPU mask `0x14` and Windows `AboveNormal` process priority for these measurements.
An earlier timing attempt overlapped the unit suite and was discarded because the same batch
varied by over 60×. Each C# process warms both builds, pauses for compilation, calibrates
the batches and alternates their order. A second process reverses the load, case and starting
orders. For .NET 8, compile the same probe body in a `net8.0` console project with implicit
usings enabled and a reference to the .NET 8 baseline DLL, omitting the two file-app directives.
The CSV's `gain` divides the best baseline time by the best optimized time. The paired median
uses all 24 baseline/optimized ratios. `NPY_over_NS` compares NumPy to the optimized build.
The NumPy times for Char and Decimal are proxy measurements.

### Survey method and verification

- Release .NET 10.0.1, i9-13900K, AVX2, CPU mask `0x14` on both sides, one compute thread, no BLAS
  provider for the managed timings. Python 3.12.12 used NumPy 2.5.4 with one BLAS thread.
- Use the same saved inputs on both sides. Generate `2*n` elements with `default_rng(4901+2*n)`.
  Floats use `random * 0.5 + 0.25`, integers use `integers(1, 50000)` and masks split at 0.5.
  Take the first and second halves as operands. `stride` uses `base[1::2]`, `brow` and `bcol` broadcast
  the first row or column, `row` and `col` shrink only the second operand, and `missing` replaces each
  97th value starting at index zero with NaN. A suffix 0 or 1 on a reduction selects the axis.
- `side` gives the square width or the square root of a flat input's length. Sizes were 128 and 1024
  plus selected 2048 cases. Matrix products used 96 and 384. Exclude warm-up and verify both forward
  and reverse orders. The survey takes the best of seven batches per pass. A separate `dotnet-trace`
  sampled 25 warmed cases for about 750 ms each. Sample percentages use the deepest managed frame.
- [Paired measurements](default-engine-prototypes.csv) use two processes in opposite size orders,
  with ten alternating batches per variant in each. The current implementation and trial share
  a process, excluding warm-up. Trial times include result allocation. The paired baselines are
  independent of the survey. Additional trials without a NumPy timing still checked NumPy outputs.
- 104 trial measurements across the two series passed the output comparisons and a separate `NUMSHARP_DEBUG_GUARD_PAGES=1`
  run. The float64 close checks included 289 input pairs with and without `equal_nan`. Complex checks
  covered 115,522 pairs for each setting. These are fixture checks. Require production tests and a new
  oracle replay for each integrated change.
- The unchanged `e58b7b79` passed Release `TestCategory=FuzzMatrix` on .NET 8 and .NET 10
  (241/241 each, including `RandomApiSoak` with ten fresh seeds). The experimental code ran outside
  the library and was absent from those replays.
- Excluded three products with differing output bytes. The largest differences were 7 ULP for float32
  96², 17 ULP for float32 384² and 18 ULP for float64 384². The survey compared managed `matmul`
  with the installed NumPy wheel's BLAS path. Keep these as separate parity investigations.

## Repeat two across dtypes

The comparison uses `journey5` at `857510a5` and the repeat implementation at `1504448a`.
The initial change is in `235dd499`. Both measured builds include the intervening broadcast-unary work.
The [paired measurements](repeat-two.csv) report the public `np.repeat` call with an existing scalar
count, fresh result allocation and disposal. Input generation and validation are outside the timer.
Speedup divides the old managed time by the new managed time. `NPY/NS` divides NumPy time by the
new NumSharp time. Both use the best time across the two passes. Larger is faster.

### One million elements

Flat inputs of 1,048,576 values, two copies each. Timings are in microseconds. Both runtime columns use the same inputs.

| Input dtype | .NET 10 before | .NET 10 after | .NET 10 speedup | .NET 8 speedup | NPY/NS on .NET 10 |
|---|---:|---:|---:|---:|---:|
| bool | 1080.50 | 83.70 | 12.91× | 15.04× | 94.56 |
| uint8 | 1204.13 | 64.23 | 18.75× | 14.88× | 94.44 |
| int8 | 956.90 | 67.41 | 14.19× | 19.87× | 81.51 |
| int16 | 1353.40 | 149.81 | 9.03× | 10.84× | 47.78 |
| uint16 | 1189.47 | 136.63 | 8.71× | 9.35× | 51.11 |
| Char | 1209.75 | 147.38 | 8.21× | 9.36× | 47.71 |
| float16 | 1284.80 | 153.28 | 8.38× | 9.40× | 46.83 |
| int32 | 2018.75 | 395.12 | 5.11× | 6.83× | 19.89 |
| uint32 | 1939.70 | 305.92 | 6.34× | 7.23× | 26.97 |
| float32 | 2042.60 | 387.40 | 5.27× | 6.27× | 20.55 |
| int64 | 3969.60 | 632.24 | 6.28× | 6.48× | 15.97 |
| uint64 | 4246.00 | 497.93 | 8.53× | 5.70× | 22.55 |
| float64 | 4008.90 | 848.25 | 4.73× | 5.72× | 11.45 |
| Decimal | 10136.20 | 1805.80 | 5.61× | 4.58× | — |
| complex128 | 8847.30 | 1992.90 | 4.44× | 4.04× | 8.10 |

All 15 flat inputs improved in both run orders on both runtimes. Median speedup across dtypes
was **8.21×** on .NET 10 and **7.23×** on .NET 8. The original prototype targeted int32 and
float64. Their public calls measured **5.11×** and **4.73×** on .NET 10. Repeating the last
axis of a 1024 × 1024 array gave medians of 6.99× and 7.22× on .NET 10 and .NET 8 respectively.
For short flat inputs of 33 values the medians were 1.53× and 1.59×.

### Choice of allocation and kernel

NumPy's `PyArray_Repeat` in `numpy/_core/src/multiarray/item_selection.c` first normalizes the
operand to C order. A chunk holds the element and every dimension after the chosen axis.
For example, repeating a matrix along axis 0 duplicates whole rows. Repeating along axis 1
duplicates individual elements. A flat call can read an already C-contiguous input directly,
including a slice's storage offset.

[RepeatResult](../../src/NumSharp.Core/Backends/Unmanaged/UnmanagedStorage.ItemSelection.cs)
shares allocation and dispatch across both count forms and both layouts. It selects
`NDArray.ForOverwrite` for a nonempty output below 64 MiB when one scalar or singleton count
of two applies everywhere. The kernel writes every byte. An array of individual counts retains
the per-element loop even if each entry happens to be two. Validation still runs before selection.

[TryRepeatTwice](../../src/NumSharp.Core/Backends/Kernels/Direct/DirectILKernelGenerator.Repeat.cs)
processes 16 input bytes at a time. An AVX2 byte shuffle duplicates 1-, 2-, 4- or 8-byte chunks
into 32 bytes. SSSE3 and Arm64 use two 128-bit shuffles. A 16-byte chunk is copied twice as a unit.
A final full vector can overlap preceding output without changing it and ends exactly at the buffer
boundary. Inputs shorter than 16 bytes, other chunk sizes and hosts without the required instructions
use the original generated kernel. Other repeat counts retain their existing allocation strategy.

For pooled results of at least 16 MiB, AVX2 uses non-temporal stores if the start and end both
fall on a 64-byte cache-line boundary. This avoids fetching destination lines before overwriting
them. A store fence completes the writes before the result is returned. A partial line keeps
the whole call on ordinary stores so that an overlapping tail never mixes store types.

In a separate .NET 10 allocation check, each of the 15 flat million-element cases ran seven
times after warm-up. Pool hits rose from 0/105 to 105/105. For each dtype, the median number
of managed bytes allocated on the calling thread fell from 1,656 to 1,168 per call. This
excludes the native result buffer.
The [pool](../../src/NumSharp.Core/Backends/Unmanaged/Pooling/SizeBucketedBufferPool.cs)
accepts buffers strictly below 64 MiB. The write-once path stops there because the earlier
prototype lost its advantage when every call required a fresh native allocation.

### Layouts and controls

- Repeating whole 1024-element rows of uint8, int32, float64 and complex128 improved by
  2.36–6.42× on .NET 10. These wide chunks still use the generated kernel. Step-two,
  reversed and transposed inputs improved by 2.24–14.82× across those four types.
- Fixed byte and Unicode strings measured 2.26–12.44× on .NET 10 at 65,536 values.
  Variable-length strings measured 1.67× at 4,096 values.
- For float64, a 60.06 MiB result improved by 4.30× on .NET 10 and 4.25× on .NET 8.
  At 64 MiB and 68.06 MiB the original allocation and kernel remain in use. Those cases
  measured 1.01× and 1.11× on .NET 10 and 0.94× and 0.96× on .NET 8. The four count-three
  controls ranged from 0.93× to 1.26× across both runtimes.
- To check the slower controls, six more processes per runtime alternated the load order
  and ran only count three and the two outputs at or above 64 MiB. Median speedups for
  count three ranged from 0.978× to 1.043× on .NET 10 and 0.985× to 1.017× on .NET 8.
  At 64 MiB and 68.06 MiB the medians were 0.97× and 1.04× on .NET 10 and 1.00× and
  1.02× on .NET 8. Every control measured both faster and slower across the six runs.
  No speedup is claimed for these cases.

### NumPy parity and safety

- [Oracle cases](../../test/NumSharp.Tests.Oracle/Fuzz/RepeatTwoOracleTests.cs) compare hashes of
  NumPy 2.5.4 outputs for flat, negative last-axis and whole-row repeats on 5 × 53 inputs.
  The raw bytes include noncanonical Boolean values. Char uses NumPy uint16. Decimal has no
  NumPy numeric equivalent, so its independent CLR reference duplicates each decimal with sign
  and scale intact. The timing harness uses NumPy `V16` for its raw byte reference and leaves
  its NumPy time blank.
- [Unit cases](../../test/NumSharp.Tests/Manipulation/RepeatTwoTests.cs) cover lengths 1–67 ending
  at a buffer boundary for every numeric type, independent writable storage, offset, reversed,
  transposed, stepped and broadcast views, negative axes, empty arrays, scalar inputs, three-dimensional
  slabs, and varying counts. Fixed-width byte and Unicode data keep the descriptor. Variable-length
  `StringDType` still goes through `NDVStringMove.Gather`, which duplicates owned strings. Tests read the
  result after disposing the source, including a long non-inline string.
- On Windows x64 the 99 selected tests passed under guard pages on each framework. A separate run
  with AVX2 disabled exercised the 128-bit path. Another with hardware intrinsics disabled exercised
  the fallback. Each passed all six new unit tests and both new oracle tests on both frameworks.
  JIT disassembly showed `vpshufb` on 256-bit and 128-bit registers and `vmovntdq` followed by `sfence`
  on the large AVX2 path. Arm64 was not run.
- A separate guard-page comparison covered all 15 numeric types one element below, at and one
  element above the 16 MiB output threshold. All 45 cases matched in both builds on both runtimes.
- Release on `1504448a` passed 24,390 CI-filtered unit tests on .NET 10 and 24,384 on .NET 8,
  with nine skips per runtime. All 246 `FuzzMatrix` tests passed on each, including a fresh
  ten-seed random soak and both repeat cases. The 78 reference inputs and expected outputs
  also matched byte for byte when regenerated with NumPy 2.4.2.
- After merging the independent numeric predicate changes at `b76755c0`, the combined
  build (`a08911de`) passed 184 selected unit tests and both repeat oracle tests per
  runtime under guard pages. The repeat implementation and the measured probe are unchanged.

### Reproduce the repeat comparison

Use separate checkouts of `857510a5` and `1504448a`. Build `src/NumSharp.Core` in Release in each,
then set `$before` and `$after` to their absolute `bin/Release/net10.0/NumSharp.dll` paths.
From the checkout containing the [NumPy twin](../../benchmark/nditer/probes/numpy_twins.py) and
[paired probe](../../benchmark/nditer/probes/repeat_two_probe.cs), use Python with NumPy 2.5.4.

```powershell
$env:NS_PROBE_AFFINITY = '0x14'
$env:DOTNET_TC_CallCountingDelayMs = '0'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$inputs = Join-Path $env:TEMP 'numsharp-repeat-two'
$probe = 'benchmark/nditer/probes/repeat_two_probe.cs'
python benchmark/nditer/probes/numpy_twins.py repeat_two $inputs > numpy.tsv
dotnet run -c Release --no-cache $probe -- $inputs $before $after
dotnet run -c Release $probe -- $inputs $before $after --reverse
```

For .NET 8, use the same probe without the two file-based app directives in a `net8.0` console
project with implicit usings and a reference to `NumSharp.dll`. Supply the corresponding .NET 8
assembly paths. Both managed builds load into separate assembly contexts in one process.
The probe checks dtype, shape, strides, ownership, writeability and digest before each row,
then alternates ten warmed batches and repeats with load and case order reversed.
The 78 cases per framework include five text cases. StringDType uses the UTF-8 bytes of the
logical strings because raw cells contain process-local references. Both Python and .NET used
the same two P-cores of an i9-13900K with above-normal process priority. Host load varied.

## Float16 arg reductions and transcendental functions

The final comparison is `journey5` at `41fd4dca` against `67090a6a`. The implementation is in
`22ea69db`, `b87c104e` and `3f802394`. The benchmarks include the same integer classification and
broadcast-copy changes in both builds.
The [measurements](float16-arg-math.csv) cover the public calls and include result allocation.
`Speedup` divides the old managed time by the new one. `NPY/NS` divides NumPy time by the new managed
time. Both ratios use the best times in microseconds. Larger ratios are better.
The table shows .NET 10. Host load varied, so the paired comparisons are more useful than
absolute times from different sessions.

| Operation and input | Before µs | After µs | Speedup | NumPy µs | NPY/NS |
|---|---:|---:|---:|---:|---:|
| `argmax`, 1024 × 1024, axis 1 | 3064.90 | 73.89 | 41.48× | 1509.60 | 20.43 |
| `argmin`, 1024 × 1024, axis 1 | 2914.20 | 66.98 | 43.51× | 1870.80 | 27.93 |
| `argmax`, 1,048,576 flat | 2805.70 | 32.76 | 85.63× | 1492.30 | 45.55 |
| `argmin`, 1,048,576 flat | 2876.00 | 35.87 | 80.18× | 2228.90 | 62.14 |
| `exp`, 1,048,576 flat, warm | 9011.10 | 346.76 | 25.99× | 8216.90 | 23.70 |
| `sin`, 1,048,576 flat, warm | 7821.70 | 333.19 | 23.47× | 7531.10 | 22.60 |
| `exp`, 1,048,576 flat, first use | 10266.00 | 2946.80 | 3.48× | 8216.90 | 2.79 |
| `sin`, 1,048,576 flat, first use | 8093.70 | 2838.20 | 2.85× | 7531.10 | 2.65 |
| `exp`, 1,048,576 shuffled encodings | 17280.60 | 364.58 | 47.40× | 18946.00 | 51.97 |
| `sin`, 1,048,576 shuffled encodings | 18293.90 | 365.48 | 50.06× | 17886.10 | 48.94 |

At the same sizes, [.NET 8](float16-arg-math-net8.csv) gained 43.96× and 49.61× on the two row reductions,
and 55.22× and 37.81× on warm `exp` and `sin` respectively.

### How the arg reductions work

[HalfArgExtreme](../../src/NumSharp.Core/Backends/Kernels/Direct/DirectILKernelGenerator.Reduction.Arg.cs)
handles C-contiguous flat inputs and rows along a chosen axis. A unit stride, at least 16 half values
and AVX2 with SSE4.1 enable the vector path. Signed outer strides and zero outer strides are fine.
A non-C flat input still goes through NDIter in logical C order. Short or non-unit rows and machines
without the required SIMD instructions keep the scalar comparison. A zero-stride axis returns index zero.

The initial scalar path widened each half and lost time on some short and strided rows. The revised
comparison uses unsigned half ordering keys. For `argmin` it flips the sign before computing the key.
Adding the sign bit to a negative value's complemented key makes both zeros map to `0x8000`.
The first NaN still wins before the numerical comparison.

NumPy's `HALF_argmax` and `HALF_argmin` in `arraytypes.c.src` stop at the first NaN and never replace
a winner on a tie. The implementation checks the first vector for NaNs, then reuses
[HalfMinMaxBitsCore](../../src/NumSharp.Core/Backends/Kernels/Direct/DirectILKernelGenerator.Reduction.MinMax.Half.cs)
in blocks of up to 4096 elements. It preserves the first NaN's payload and the first zero's sign.
Only a strictly better value replaces the winning block. Float32 represents every finite float16
value exactly and gives `-0 == +0` across blocks. The first raw match within the winning block
is therefore the first winning index. Only block lengths are narrowed to `int`.

The initial version regressed when the fourth element was NaN. The leading vector check brought
the 1024-row case to 3.18× for `argmax` and 4.23× for `argmin`.
The corrected 15-element rows gained 1.47× and 1.59× for `argmax` and `argmin`, and the step-two
axis reductions gained 2.18× and 2.82×. The step-two unary controls ran at 0.94× and 1.10× for `exp` and `sin`.
These controls stay on the iterator. Step-two `exp` took 6.5% longer on .NET 10 in this run.

### How the tables work

[HalfUnaryLookup](../../src/NumSharp.Core/Backends/Kernels/HalfUnaryLookup.cs) builds each operation's
table independently with the same runtime `Half.Exp` or `Half.Sin` as the scalar IL. Each table holds
65,536 raw results, one for every 16-bit input. The retained data is 128 KiB per operation, 256 KiB
if both are used. `Lazy<T>` publishes a fully initialized table to concurrent callers. No native backend
or additional compute thread is required.

The [unary dispatcher](../../src/NumSharp.Core/Backends/Default/Math/DefaultEngine.UnaryOp.cs)
selects this route for a dense float16 input and float16 output in matching memory order. It keeps the
usual validation, offset and fresh output layout. Masks, supplied outputs, scalar operands and strided
or broadcast iteration retain their existing handling. The first qualifying call must have at least
262,144 elements by default. `NS_HALF_LOOKUP_MIN` overrides the construction threshold for tuning.
After construction smaller dense calls can reuse that operation's table. Calls that stay below the
threshold throughout a process never pay to build it.

The earlier prototype barely broke even around 102,400 elements including construction. The production
cutoff also allows for JIT compilation on the first use. At 262,144 elements the first calls gained 1.98× and 1.89×
for `exp` and `sin` on .NET 10 and 2.11× and 2.05× on .NET 8. At 262,143 elements both operations
still use the ordinary loop if the cache is cold. This control ranged from 0.95× to 1.08× across
both operations and frameworks. At or above the cutoff, first-use times include constructing the
table and executing the first lookup. Process and library startup are excluded.

### Verification on the integrated kernels

- [Unit checks](../../test/NumSharp.Tests/Math/HalfArgMathTests.cs) cover offset views ending on the
  last element, opposite signed zeros and ties across blocks, both signs of NaNs, early NaNs in each
  of the first 32 positions, axis order, `keepdims`, strided outputs, broadcast views, concurrent calls,
  C and F order, masks and promotion. Rows of five compare every half encoding to its opposite and both signed zeros
  in forward and reversed order. 61 selected tests passed under guard pages on each framework.
- [Oracle checks](../../test/NumSharp.Tests.Oracle/Fuzz/HalfArgMathOracleTests.cs) exercise mixed and
  finite rows and compare the SHA-256 of all 65,536 `sin` and `exp` results repeated four times with
  NumPy 2.5.4 on x64 Windows and Linux. The two NumPy hosts produced identical digests. Managed runs
  here used Windows x64. On every host the unit test also checks every encoding against the scalar
  Half operations. Seven unit and two oracle tests passed per framework with hardware intrinsics off
  and table construction suppressed.
- An extra guard-page run checked 34 cases against NumPy. Each encoding appeared
  twice among signed zeros in a 33-element row. The same buffer was also checked at row lengths
  16, 17, 31, 32, 63, 64, 65, 4095, 4096, 4097 and 8193. JIT disassembly confirmed AVX2 `vpmaxuw`
  and `vpminuw` for the arg reductions and indexed 16-bit loads for the lookup loop.
- The Release unit suites excluded `OpenBugs` and `HighMemory`. .NET 8 and .NET 10 respectively
  passed 24,373 and 24,379 tests with nine skips and zero failures on each. Both frameworks passed
  243/243 `FuzzMatrix` tests, including ten fresh random seeds. The replay assemblies were built while
  resolving a benchmark script conflict, so they carry the preceding commit label `1d33544a`.
  The compiler-recorded SHA-256 checksums of all 1,383 Core sources on .NET 8 and 1,382 on .NET 10
  matched the merged tree. The paired timing and unit builds use the merged commit.

### Reproduce the paired run

Build `src/NumSharp.Core` in separate clean checkouts at `41fd4dca` and `67090a6a` using
`dotnet build src/NumSharp.Core -c Release -f net10.0`. Run the
[NumPy twin](../../benchmark/nditer/probes/numpy_twins.py) and
[paired probe](../../benchmark/nditer/probes/half_arg_math_probe.cs) from the checkout containing
the probes. Set `$before` and `$after` to the respective absolute `bin/Release/net10.0/NumSharp.dll`
paths under each core project. Use Python with NumPy 2.5.4. Set `$env:DOTNET_TC_CallCountingDelayMs='0'`, `$env:OPENBLAS_NUM_THREADS='1'`
and `$env:OMP_NUM_THREADS='1'`. On this i9-13900K both processes used CPU mask `0x14`.

```powershell
$env:NS_PROBE_AFFINITY = '0x14'
$inputs = Join-Path $env:TEMP 'numsharp-half-arg-math'
$probe = 'benchmark/nditer/probes/half_arg_math_probe.cs'
python benchmark/nditer/probes/numpy_twins.py half_arg_math $inputs > numpy.tsv
dotnet run -c Release --no-cache $probe -- $inputs $before $after
dotnet run -c Release $probe -- $inputs $before $after --reverse
dotnet run -c Release $probe -- $inputs $before $after --first=262144
```

The probe loads each build in its own assembly context and validates the dtype, shape, strides and
raw digest of each output against NumPy. It alternates 12 warmed batches per build, then repeats
with load and case order reversed. The steady-state series primes both tables. For first-use cost
run the last command in seven fresh processes at each tested size. It warms only the ordinary path
on 33 inputs, times the first large call and checks its result before reporting. The CSV includes
the best times and first-use medians. Alternate the load order with `--reverse` on even runs.
At 1,048,576 elements the .NET 10 first-use medians went from 15.43 to 4.58 ms for `exp`
and 14.63 to 4.38 ms for `sin`.

For .NET 8, build both libraries for `net8.0` and use a `net8.0` console project with implicit usings
enabled. Use the same probe source without the two file-based app directives and reference the optimized
`NumSharp.dll`. Pass the two .NET 8 assembly paths to that executable. The timing processes used
above-normal priority on the same two logical CPUs to reduce preemption on this busy host.

## Repeated integer rows

The original integer implementation is in `9f5d7233` and `7ad3b0bb`, based on `journey5` at `a3966da8`.
The Boolean and Char extension is in `e387f84d` and `30744a98`, based on `b24125ca`.
For `sum` or `prod` along a single axis, every output reads the same row exactly when every retained axis
longer than one has zero stride. The reduced axis keeps its full length and stride. In particular, summing
along the repeated axis of a broadcast matrix must still count every repetition.

[ExecuteAxisReduction](../../src/NumSharp.Core/Backends/Default/Math/Reduction/Default.Reduction.Add.cs)
passes the row to the existing typed kernel once and fills the rest of the fresh output with the first element's
bits. For R identical rows of width W, this changes the work from O(R × W) to O(R + W). The output owns its
storage and can be written independently. The existing mask, initialization, casting and output validation still run.
The current decision checks for `sum` or `prod`, an integer **accumulator**, and a repeated row worth reusing.
This includes Boolean → int64 and Char → uint64. Floating-point reductions keep their original order.
The two private axis executors now always allocate their result. Public `out=` still goes through the
existing validation and copy into the supplied view.

- [x] Check NumPy 2.5.4 promotion, layout and empty-axis behavior.
- [x] Reuse the existing reduction kernel and materialize independent writable results.
- [x] Verify the specialized and fallback routes, including offset and reversed views.
- [x] Run the unit and oracle suites on both target frameworks and exercise guard pages.
- [x] Measure the original and optimized managed paths and the matching NumPy calls.
- [x] Integrate the verified change on `journey5`.
- [x] Check each entry condition and test the limits of reuse for other dtypes.
- [x] Enable Boolean and Char, measure the crossover and verify the integrated kernel on all 15 types.

### Which conditions are necessary?

`ExecuteAxisReduction` reduces a single row as a 1-D array and copies the result bits to a dense
output. That requires identical input rows, equivalent arithmetic and a destination safe to fill in memory order.

For reduced axis `a`, element `k` of output coordinate `j` reads element offset
`base + k * stride[a] + sum(j[d] * stride[d] for d != a)`. A singleton has only coordinate zero.
For any other retained axis, moving just that coordinate from zero to one changes the address by its stride.
Thus zero stride on **every** such axis is necessary and sufficient to prove identical address sequences
without reading the values. The reduced stride can be positive, negative or zero.

The original guard audit at `fc30e9e1` compared the helper with explicit address enumeration on 142,060
layouts and axis choices. Ranks were
1–4, lengths 1–3, strides −3, −1, 0, 1 or 3, and reduced lengths at least two. All 9,480 accepted cases
and all rejections agreed with the address test and the requirement of multiple results. Checking only
`IsBroadcasted` and multiple results would have admitted 56,832 cases with different addresses.

In a separate instrumented build, 67 of 764 calls took the shortcut. The probe covered all 15 numeric
input types, default and explicit loop types, plus layout, mask and output controls. Each row below drops
one condition, with every other condition unchanged. These are dispatch observations on that sample.

| Condition omitted | Extra calls taking shortcut | Reason for the condition |
|---|---:|---|
| `shape.IsBroadcasted` | 0 | Cheap rejection for dense inputs. With multiple outputs the retained-stride test already implies it. |
| `@out is null` | 0 | Defensive. [ReduceIntoOut](../../src/NumSharp.Core/Backends/Default/Math/Reduction/Default.Reduction.Out.cs) already computes into a fresh result and copies into the given view. Directly filling an arbitrary view could overwrite unrelated elements. |
| `Sum` or `Prod` | 2 | Scope limit. Integer `Min` and `Max` with an explicit cast also passed, with unchanged results. |
| Integer input | 13 | Conservative. Boolean and Char inputs can use integer accumulators. See below. |
| Integer output | 0 | Specifies the arithmetic contract. Broadcast floating-point loops normally dispatch elsewhere before this check. |
| More than one output | 1 | Avoids useless work. A single output has nothing to reuse. Empty reductions return earlier. |
| Zero stride on every retained non-singleton | 2 | **Both results were wrong.** Summing `broadcast_to([2,3,5], (4,3))` on axis 0 yielded `[8,8,8]` instead of `[8,12,20]`. A partial 3-D broadcast lost its second distinct row. |

### Other dtypes

**Boolean and Char.** The kernel converts a nonzero Boolean byte to one and a Char to its unsigned code unit.
Integer sums and products preserve the accumulator bits modulo its width, including overflow. Explicit
`dtype=Char` already uses the uint16 loop. The new cases are the default and explicit int64 or uint64
accumulators, plus operations that delegate to those reductions. NumPy has no matching Char type,
so the reference uses NumSharp's uint16 convention.

**Floating point and complex.** Their broadcast reductions use separate iterator paths. Relaxing both dtype
checks admitted exactly the same 13 extra calls. Replacing the iterator with a 1-D reduction can change the
addition order or when rounding occurs. Both NumPy versions and NumSharp produced these results on this host.

```python
import numpy as np

r = np.array([1e8, 1, -1e8, 1, 1, 1, 1, 1], np.float32)
b = np.broadcast_to(r, (4, 8))
assert np.all(b.sum(axis=1) == 4)
assert np.all(b.T.sum(axis=0) == 5)

h = np.broadcast_to(np.array([65504, 2, 0.5], np.float16), (4, 3))
with np.errstate(over="ignore"):
    assert np.all(h.prod(axis=1) == 65504)
    assert np.all(np.isposinf(h.T.prod(axis=0)))
```

The same 4 vs 5 difference occurs with float64 and complex128 using `1e16`. Even a single orientation can
produce **different bits across identical rows**. On this Windows x64 host, the vector body and tail choose
different NaN payloads in NumPy 2.4.2 and 2.5.4.

```python
r = np.array([0x7fc00001, 0x7fc00002], np.uint32).view(np.float32)
b = np.broadcast_to(r, (17, 2)).T
for op in (np.sum, np.prod):
    assert op(b, axis=0).view(np.uint32).tolist() == [0x7fc00002] * 16 + [0x7fc00001]
```

**Existing parity difference.** NumSharp `sum` matches the split. The [product iterator](../../src/NumSharp.Core/Backends/Default/Math/Reduction/Default.Reduction.AddMul.Keywords.cs)
keeps the second payload throughout for both float32 (17 outputs) and float64 (9 outputs). The same difference
appears at `a3966da8` and `fc30e9e1`. Neither operation reaches the integer shortcut in these examples.
Decimal also runs through a separate iterator and has no native NumPy dtype for a direct comparison.

### Boolean and Char results

**Integrated on 17 December 2026.** The entry condition in `30744a98` uses the operation, the accumulator
and `ShouldReuseReductionRow`. The helper checks the number of reads saved and the retained strides.
The cached broadcast flag and the input dtype add no information needed by this shortcut. Removing the
private `out` argument also eliminated construction of a second shape used only for an unreachable check.
The operation check keeps mixed-type extrema and the separate mean kernel on their own paths.

**Crossover.** Reusing one of R rows of width W saves `(R - 1) * W` input reads. The helper now requires
at least 32, which also excludes single outputs. An interleaved Release comparison of `e387f84d` with
the same code forced through the ordinary kernel tested both operations and both new dtypes on 24 shapes.
Two processes loaded the builds in opposite orders and alternated 32 paired batches per case in total.
At 2×2 and 2×3 the difference was a few nanoseconds and the winner varied between runs. For the 14 shapes
saving at least 32 reads, all 56 comparisons favored reuse by both best time and paired median.
The 2×32 boundary measured 1.10–1.13× by best time. This is a conservative cutoff on this machine.

**Parity.** A differential run compared `b24125ca` and `30744a98` with guard pages under .NET 8 and .NET 10,
each with normal SIMD, AVX2 off and all hardware intrinsics off. Both NumPy 2.4.2 and 2.5.4 generated the
same references. The matrix used all 15 types, 23 widths (0–1024), 11 layouts, both `keepdims` settings,
negative axes, default and explicit loops, both operations and raw Boolean bytes. Char uses the uint16
reference. The Decimal controls used exactly representable ±1 values and compared the integral results,
since NumPy has no corresponding native dtype.

- All 34,408 result signatures per configuration were unchanged from `b24125ca`. Signatures checked
  dtype, shape, strides, ownership, writeability, C/F flags and a digest of the result bytes.
- A separate instrumented build recorded 11,696 shortcut calls, **all matching NumPy**. Of these,
  2,448 were newly enabled (1,360 Boolean and 1,088 Char). This includes Boolean `prod(dtype=bool)`
  delegating to an int64 product. The other 9,248 used existing integer loops.
- The 552 pre-existing differences all occurred outside the shortcut. There were 469 stride differences
  on empty inputs, 63 on Fortran-order controls with `keepdims`, and 20 raw-byte differences on
  length-one `sum(dtype=bool)` with noncanonical true bytes. None changed with this work.
- CI-filtered unit tests passed on .NET 8 (24,333) and .NET 10 (24,339), with nine skipped on each.
  `FuzzMatrix` passed 238 on each, skipping only the nightly soak. All 11 focused tests passed in each
  of the six guard-page configurations.

**Performance.** Times are microseconds per allocating call, best of six runs of 15 timed C# batches,
with the order of separate frozen Release builds reversed on alternate runs. Each process used affinity
`0x14` on the i9-13900K, with a single compute thread. Both probes checked the answers before timing.
The 1024×1024 default reductions below compare the new engine with the revision immediately before
the extension. The Boolean input contains 0 and 128 storage bytes. Char values range from 32769 to 32777.

| Operation | `b24125ca` | `30744a98` | Speedup | NumPy 2.5.4 | NPY/NS |
|---|---:|---:|---:|---:|---:|
| Boolean `sum` | 715.550 | 1.025 | 698.23× | 135.900 | 132.61 |
| Boolean `prod` | 908.386 | 1.301 | 698.02× | 611.300 | 469.74 |
| Char `sum` | 700.888 | 0.365 | 1921.63× | 135.225 | 370.75 |
| Char `prod` | 916.837 | 0.540 | 1698.47× | 615.100 | 1139.49 |

All 27 Boolean and Char benchmark cases beat `b24125ca` in each of the six paired runs. Speedups by best
time ranged from 2.46× to 2014.58×. The smallest speedup by median time was 2.16×. Ratios use unrounded
times. The following variants use 1024×1024 unless a different size is given.

| Broadcast input or loop | Boolean sum | Boolean prod | Char sum | Char prod |
|---|---:|---:|---:|---:|
| 16×33, last axis | 2.55× | 2.58× | 2.46× | 2.50× |
| Transposed, axis 0 | 686.30× | 700.37× | 1825.74× | 1786.50× |
| Reversed, axis −1 | 749.40× | 764.18× | 722.82× | 733.02× |
| 32×1024×32, middle axis, `keepdims` | 541.52× | 673.05× | 1156.40× | 1158.15× |
| Explicit int64 or uint64 accumulator | 661.60× | 711.58× | 2014.58× | 1618.18× |

Three calls use the new paths indirectly. With an explicit integer accumulator, `mean` improved
146.15× for Boolean and 177.37× for Char. Boolean `prod(dtype=bool)` improved 460.39×.

The 16 existing 1024×1024 integer cases (eight input widths and signs, both operations) were
841–2018× faster than the original engine at `a3966da8`. They already benefited before this extension.
Against `b24125ca`, their best times varied from 0.92× to 1.11× at less than 0.6 µs per call.
In five additional int32 control runs, best-time ratios were 0.99× for a dense sum and 1.03× for
reducing the broadcast axis. The 2×3 product took 28 ns longer by best time (0.276 → 0.304 µs)
and was within 0.2% by median. It stays on the ordinary kernel under the new cutoff.

To reproduce, copy the same [C# probe](../../benchmark/nditer/probes/repeated_rows_probe.cs) into
the three detached revisions at its repository-relative path. Use the affinity and warm-up settings
in [Reproduction](#reproduction), adding the `types` argument on both sides.

```powershell
dotnet run -c Release --no-cache benchmark/nditer/probes/repeated_rows_probe.cs -- types
python benchmark/nditer/probes/numpy_twins.py repeated_rows types
```

### NumPy comparison for the original integer change

NumPy 2.4.2 and 2.5.4 generated identical expectations for 14,720 checks. The sweep covered all eight signed
and unsigned integer widths, default and same-dtype accumulation, both `keepdims` settings, `sum` and `prod`,
23 widths from 0 through 1024, and ten layouts. These included transposed, sliced, reversed, higher-rank and
partially broadcast inputs, plus C and Fortran controls.

- All 8,064 nontrivial repeated-row checks matched NumPy in bytes, dtype, shape, strides, ownership,
  writeability and C/F contiguity. The same checks ran on .NET 8 and .NET 10 with normal hardware dispatch,
  AVX2 disabled and all hardware intrinsics disabled, under guard pages.
- Across all 14,720 checks the only NumPy differences were 192 stride tuples for width-zero inputs with
  `keepdims=true`. The baseline had the same differences. Empty inputs return before this shortcut.
- Testing without SIMD exposed 6,500 baseline value mismatches. The general same-type integer fallback used
  `double` and could round or saturate. The [axis dispatcher](../../src/NumSharp.Core/Backends/Kernels/Direct/DirectILKernelGenerator.Reduction.Axis.cs)
  now uses the typed scalar addition and multiplication loops on that path. The final outputs match the baseline
  SIMD results in every configuration.
- [RepeatedIntegerRowTests](../../test/NumSharp.Tests/Math/RepeatedIntegerRowTests.cs) checks overflow,
  negative axes, mask and `out` behavior, result independence, slice boundaries and a 65,537 × 65,537 logical
  broadcast. The existing `reduce` oracle covers both operations for all eight integer widths on a 4 × 5 broadcast.

### Release checks on 17 December 2026

| Gate | .NET 8 passed | .NET 10 passed | Failures |
|---|---:|---:|---:|
| Unit suite, CI filter | 24,322 | 24,328 | 0 |
| `FuzzMatrix` | 238 | 238 | 0 |
| Repeated-row tests with guard pages | 8 | 8 | 0 |
| Same tests with guard pages and hardware intrinsics disabled | 8 | 8 | 0 |

Each framework skipped nine unit tests and the nightly `RandomApiSoak` test. The OpenBLAS oracle tests
ran with the library from NumPy 2.5.4, verified against the repository's SHA-256 pin. The optimization
and the timing probes use the managed engine.

### Matched performance measurements

All times are **microseconds per call** on one Windows x64 i9-13900K with .NET 10 Release and NumPy 2.5.4.
The input is an int32 row of repeating 1, 3, 5, 7, 9 values broadcast to the indicated size. These are allocating
public API calls. Each NumSharp result was disposed immediately. Both processes used affinity `0x14` and one
computation thread. Input construction and correctness checks were outside the timed region.

The table gives the best warmed batch from six separate runs of each implementation, alternating the order
of the two C# versions. Speedup is the previous managed time divided by the new time. NPY/NS is the NumPy
time divided by the new managed time. Ratios above 1 favor the optimized engine.

| Operation and layout | Before µs | After µs | NumPy µs | Speedup | NPY/NS |
|---|---:|---:|---:|---:|---:|
| `sum` 2×3 | 0.288 | 0.261 | 1.592 | 1.10× | 6.10 |
| `prod` 2×3 | 0.287 | 0.302 | 1.577 | 0.95× | 5.23 |
| `sum` 16×33 | 0.626 | 0.261 | 1.828 | 2.40× | 7.01 |
| `prod` 16×33 | 0.764 | 0.320 | 1.853 | 2.38× | 5.79 |
| `sum` 1024×1024 | 644.827 | 0.386 | 125.229 | 1,672× | 324.71 |
| `prod` 1024×1024 | 817.083 | 0.507 | 539.900 | 1,613× | 1,065.50 |
| `sum` 1024×1024 transposed, axis 0 | 640.557 | 0.385 | 495.500 | 1,662× | 1,285.66 |
| `sum` 1024×1024 reversed row | 644.673 | 0.961 | 124.443 | 671× | 129.46 |
| `sum` 2048×2048 | 2,560.725 | 0.539 | 466.900 | 4,751× | 866.18 |
| `prod` 2048×2048 | 3,243.167 | 0.791 | 2,302.600 | 4,101× | 2,911.77 |
| `sum` 65536×7 | 473.255 | 8.562 | 328.933 | 55.28× | 38.42 |
| `prod` 65536×7 | 560.644 | 7.899 | 352.333 | 70.98× | 44.60 |
| Control, `sum` 1024×1024 over the broadcast axis | 64.502 | 64.110 | 262.825 | 1.01× | 4.10 |
| Control, `sum` 1024×1024 dense copy | 66.343 | 66.019 | 354.600 | 1.00× | 5.37 |

The original 318× experiment created a view and a temporary scalar. The integrated route writes the first
answer straight into the result. For the 1024×1024 sum, the median of the six best batches gave a 1,704×
speedup. Both controls stayed within 1% by best time. The 2×3 product took 15 ns longer by best time and
was 2% faster by median. At that size the difference is too small to establish a gain.

### Reproduction

Use separate checkouts for `a3966da8` and the optimized revision and copy the same
[C# probe](../../benchmark/nditer/probes/repeated_rows_probe.cs) to the same relative path in both.
Set `NS_PROBE_AFFINITY=0x14`, `DOTNET_TC_CallCountingDelayMs=0` and `OPENBLAS_NUM_THREADS=1` on this host.
Run the C# command in each checkout separately and run the [Python twin](../../benchmark/nditer/probes/numpy_twins.py)
in the optimized checkout with NumPy 2.5.4. Use a fresh build after editing Core.

```powershell
dotnet run -c Release --no-cache benchmark/nditer/probes/repeated_rows_probe.cs
python benchmark/nditer/probes/numpy_twins.py repeated_rows
```

Save the three outputs as tab-separated files. The `join` command of `numpy_twins.py` takes the baseline,
optimized and NumPy files in that order. For the correctness checks run `RepeatedIntegerRowTests` with
`NUMSHARP_DEBUG_GUARD_PAGES=1`, then repeat with `DOTNET_EnableHWIntrinsic=0`. Clear both variables before
running the CI-filtered unit suite, `FuzzMatrix` and timings.

## Broadcast casts

The baseline is `journey5` at `a182d3df`. NumPy's `astype(order='K')` gives a row repeated R times
input strides `(0, 1)` and output strides `(1, R)` in elements. Each output column is contiguous.
The old iterator visited it one row at a time, converting each source value R times and writing at
stride R. A broadcast column has the opposite layout.

[NDIter.CopyAs](../../src/NumSharp.Core/Backends/Iterators/NDIter.cs) keeps the original allocation
and inspects the result strides. The smallest stride on an axis that advances the source is the length
of a consecutive run of identical inputs. For runs of at least 64 elements,
[ConvertValue](../../src/NumSharp.Core/Backends/Iterators/NDIterCasting.cs) casts the first element and
[ReplicateFirstElement](../../src/NumSharp.Core/Backends/Kernels/ILKernelGenerator.Reduction.cs) fills
the whole run with those bits, starting at the first slot so that aligned columns stay aligned. A repeated
row of width W now needs W conversions and still materializes R × W independent elements. There is no
temporary row. A slice keeps its offset and signed strides, and several repeated axes can form one run.

To see why this works, arrange the non-singleton axes by increasing destination stride. In a fresh dense
array, each stride equals the product of all preceding lengths. Every axis before the first varying input
axis has zero input stride. Traversing their full product therefore keeps the same input address. Stepping
the varying axis advances the input by its signed stride. At the next block the code recovers each outer
coordinate from the physical output index, so it also handles a transposed or partially broadcast source.

The original change covered fresh numeric outputs of a different dtype. [Same-dtype copies](#same-dtype-broadcast-copies)
now use the same traversal. Short runs, scalar broadcasts, empty arrays and strings keep their existing
routes. Assignments to existing storage still use the original overlap handling.
On this host int32 → float64 repeated rows started winning at 16 repeats,
while some byte outputs still lost at 32. `NS_BROADCAST_CAST_MIN_RUN` overrides the default for tuning.

- [x] Check NumPy's memory order, dtype conversions and copy behavior.
- [x] Specialize fresh numeric casts and retain existing handling for other layouts and assignments.
- [x] Check values, flags, strides and ownership on both target frameworks, including under guard pages.
- [x] Measure both prototype cases and control layouts relative to the baseline and NumPy.
- [x] Integrate the verified change on `journey5`.

### NumPy comparison

- All **6,736** cases matched the previous engine in logical bytes, dtype, shape, element strides,
  ownership, writeability and C/F contiguity. NumPy 2.4.2 and 2.5.4 agreed on all **6,272** cases with
  a NumPy reference, using uint16 for Char. The 464 cases involving Decimal used the managed baseline.
- The sweep crossed the 15 numeric types with ordinary values and, where applicable, extreme values.
  It covered repeated rows of length 63, 64 and 65 along the broadcast axis, columns, transposes,
  positive and negative steps, multiple broadcast axes, singleton and empty axes, scalar broadcasts
  and all four order arguments. On .NET 8 and .NET 10, guard-page runs with default dispatch, AVX2
  disabled and all intrinsics disabled matched with the shortcut both enabled and forced off.
- Another **144** row and column casts agreed byte for byte with NumPy 2.5.4 and the fallback on
  both targets. They included every float16 bit pattern, sampled float32, float64, int64, uint64
  and complex128 bit patterns, and values adjacent to integer conversion limits.
- A further 3,008 direct `CopyAs` checks under guard pages compared every output value with explicit
  logical input traversal. They covered all permutations of ranks 2–4, positive and negative steps,
  every nonempty proper subset of broadcast axes and all four orders. The run condition held for
  752 K layouts and 274 each of C, F and A. All comparisons passed.
- [BroadcastCastTests](../../test/NumSharp.Tests/Casting/BroadcastCastTests.cs) pins the cutoff,
  casting errors, copy behavior, independent writes, exceptional float conversions, unsigned wraparound,
  raw Boolean storage, NaN payloads, the 16-byte fill and layout of a reversed four-dimensional view.

### Release checks on 17 December 2026

| Gate | .NET 8 passed | .NET 10 passed | Failures |
|---|---:|---:|---:|
| Unit suite, CI filter | 24,330 | 24,336 | 0 |
| `FuzzMatrix` | 238 | 238 | 0 |
| Broadcast casts, repeated integer rows and `StridedCastFenceTests` with guard pages | 19 | 19 | 0 |
| Broadcast casts and repeated rows with guard pages and intrinsics disabled | 16 | 16 | 0 |
| Same two classes with guard pages and the original cast route forced | 16 | 16 | 0 |

Each framework skipped nine unit tests and the nightly `RandomApiSoak` test.
The shared fill also passed a repeat of the 14,720 integer reduction comparisons above in all six
framework and SIMD configurations. The same 192 empty-input stride differences remain.

An extra full run with guard pages and the cast shortcut forced off finished without a crash. On both
targets it skipped the two alignment tests and failed the four pool-accounting checks listed in the
[memory-safety guide](../../.claude/rules/tests.md#memory-safety-gates-fenced-memory-and-guard-pages).
Guard pages bypass normal pooling. The same four tests failed on the unchanged engine with guard pages
and passed under CI settings.

### Matched performance measurements

Times are **microseconds per allocating `astype` call** on the same Windows x64 i9-13900K, .NET 10
Release and NumPy 2.5.4. Both processes used affinity `0x14` and one computation thread. Each probe
checked shape, strides, dtype and all values before timing. The inputs were created once. The int32
row runs from −W/2 to W/2 − 1. The float64 row adds 0.75 to exercise truncation on both sides of zero.

Each time is the best warmed batch across six separate process runs. The two managed versions alternated
first position. Speedup is before / after and NPY/NS is NumPy / after. Median gain divides the median
of the six baseline batches by the corresponding optimized median. Ratios above 1 favor the new engine.
Column, reversed-row and dense cases use 1024 × 1024 inputs.

| Conversion and input | Before µs | After µs | NumPy µs | Speedup | NPY/NS | Median gain |
|---|---:|---:|---:|---:|---:|---:|
| int32 → float64 row 8×1024 | 7.593 | 7.265 | 5.068 | 1.05× | 0.70 | 1.02× |
| int32 → float64 row 32×1024 | 42.093 | 41.148 | 12.214 | 1.02× | 0.30 | 1.02× |
| int32 → float64 row 63×1024 | 53.303 | 54.020 | 20.163 | 0.99× | 0.37 | 1.00× |
| int32 → float64 row 64×1024 | 80.181 | 10.094 | 21.141 | 7.94× | 2.09 | 8.18× |
| int32 → float64 row 65×1024 | 56.768 | 13.013 | 20.990 | 4.36× | 1.61 | 4.47× |
| int32 → float64 row 128×128 | 30.042 | 2.438 | 5.936 | 12.32× | 2.43 | 12.50× |
| float64 → int64 row 128×128 | 46.753 | 2.505 | 5.499 | 18.67× | 2.20 | 23.08× |
| int32 → float64 row 1024×1024 | 3,335.700 | 196.555 | 1,305.800 | 16.97× | 6.64 | 21.72× |
| float64 → int64 row 1024×1024 | 8,111.300 | 200.714 | 1,311.100 | 40.41× | 6.53 | 39.94× |
| int32 → float64 column | 364.713 | 188.629 | 1,299.300 | 1.93× | 6.89 | 1.90× |
| float64 → int64 column | 1,426.600 | 190.547 | 1,343.000 | 7.49× | 7.05 | 7.17× |
| int32 → complex128 column | 459.629 | 394.604 | 2,621.500 | 1.16× | 6.64 | 1.21× |
| int32 → float64 reversed row | 3,698.650 | 193.582 | 1,323.900 | 19.11× | 6.84 | 22.04× |
| int32 → float64 dense control | 259.042 | 250.381 | 1,373.900 | 1.03× | 5.49 | 1.09× |
| int32 → float64 9×32×8×32 | 33.972 | 10.183 | 24.406 | 3.34× | 2.40 | 3.14× |
| int32 → float64 row 2048×2048 | 18,493.900 | 1,207.640 | 5,758.100 | 15.31× | 4.77 | 10.02× |
| float64 → int64 row 2048×2048 | 32,210.200 | 1,259.550 | 5,478.600 | 25.57× | 4.35 | 15.44× |

The two 1024 × 1024 repeated rows reproduced the scale of the prototype. The 2048 × 2048 outputs
each write 32 MiB, and their times varied more. The 63-row control took 0.72 µs longer by best time
and was unchanged by median. Below 64 repeats the original route remains slower than NumPy on these
inputs. The dense control stayed on its original kernel.

Four alternating runs of the [integer reduction probe](../../benchmark/nditer/probes/repeated_rows_probe.cs)
checked the shared fill against `a182d3df`. At 1024 × 1024, `sum` went from 0.406 to 0.352 µs and
`prod` from 0.531 to 0.497 µs. At 65536 × 7 they improved by 1.42× and 1.24×. The 2 × 3 product
took 16 ns longer (0.290 to 0.306 µs) and the 16 × 33 product took 8 ns longer. The two controls
were within 2% of the baseline.

### Reproduction

Use separate checkouts at `a182d3df` and the optimized revision. Place the same
[cast probe](../../benchmark/nditer/probes/broadcast_cast_probe.cs) in both. Set `NS_PROBE_AFFINITY=0x14`,
`DOTNET_TC_CallCountingDelayMs=0` and `OPENBLAS_NUM_THREADS=1` on this host. Run the C# command in
each checkout and the [NumPy twin](../../benchmark/nditer/probes/numpy_twins.py) in the optimized one.
Save stdout as TSV and use `numpy_twins.py join before.tsv after.tsv numpy.tsv` to compare the runs.

```powershell
dotnet run -c Release --no-cache benchmark/nditer/probes/broadcast_cast_probe.cs
python benchmark/nditer/probes/numpy_twins.py broadcast_cast
```

Run `BroadcastCastTests`, `RepeatedIntegerRowTests` and `StridedCastFenceTests` with
`NUMSHARP_DEBUG_GUARD_PAGES=1`. For the first two classes repeat with `DOTNET_EnableHWIntrinsic=0`,
then separately with `NS_BROADCAST_CAST_MIN_RUN=9223372036854775807` to force the original cast
route. Clear all three variables before running the CI-filtered suite, `FuzzMatrix` and benchmarks.

### Broadcast casts by dtype

The numeric path in `52c37afd` is shared by all 15 numeric storage types. Every change of
dtype can use it, including casts to and from Boolean, Char, Half, Complex and Decimal.
The same-dtype, text, short-run and scalar cases retain their existing handling.

The standard `astype_full.jsonl` repeated row has only four repeats. It misses the new path.
[BroadcastCastOracleTests](../../test/NumSharp.Tests.Oracle/Fuzz/BroadcastCastOracleTests.cs) reuses
the committed input and golden output bytes, independently of the engine's conversion functions.
The two new `FuzzMatrix` tests check every element at 63, 64 and 65 repeats, with forward and reversed
inputs in both orientations. They require the exact result dtype, shape, element strides, ownership,
writeability and bytes, including signed zeros and NaN payloads. No registry exception applies.

| Reference | Vectors | Layouts per vector | Cases per run |
|---|---:|---:|---:|
| NumPy native dtypes, 13 × 13 including copies | 169 | 12 | 2,028 |
| Char as uint16 on either or both sides | 27 | 12 | 324 |
| Decimal on either or both sides, exactly representable zero and one | 29 | 12 | 348 |
| Additional vectors from the independent CLR Decimal corpus | 13 | 12 | 156 |
| Total | 238 | 12 | 2,856 |

Direct calls to NumPy 2.5.4 and 2.4.2 agreed with the expanded golden bytes and layout for all
2,028 native cases. NumPy has no Decimal counterpart. Both tests passed on .NET 8 and .NET 10
under guard pages with default hardware dispatch, AVX2 disabled, all intrinsics disabled, and
the original route forced in a separate process.

#### Oracle result on 17 December 2026

**Passed on both targets** using the `journey5` engine at `bc97496a` and the two new tests.
The TRX reports each contain 241 passed tests, zero failures and zero skips. The standard cast
tests (`Astype_Smoke`, `Astype_Full`, `Cast_Boundary` and `DecimalAstype`) reported no excused
differences. Other families in the full suite retain their documented divergence rules.

| Release gate | .NET 8 | .NET 10 |
|---|---:|---:|
| `TestCategory=FuzzMatrix` including `RandomApiSoak` | 241/241 | 241/241 |
| Broadcast cases in each of the four guard-page configurations | 2,856/2,856 | 2,856/2,856 |
| CI-filtered unit suite, run separately | 24,333 passed | 24,339 passed |

The unit suites skipped nine tests each. With the oracle running concurrently, the separate
`np.nonzero` timing check missed its 32 ms limit on both targets (54 ms and 36 ms respectively).
Both complete unit suites passed when rerun separately with the original threshold.

The optional soak replayed 24,254 cases from ten fresh seeds. Regenerate in a scratch directory
with the pinned Windows and WSL NumPy 2.5.4 environments, as in
[the nightly workflow](../../.github/workflows/fuzz-soak.yml). Use NumPy's matching OpenBLAS
library for the backend tests. Leave guard pages, SIMD and cast overrides unset for the full suite.

```powershell
$seeds = '474840370,608081323,670103765,883785537,1245012034,1556228175,1805670847,2334411798,2360857411,2972442165'
python test/oracle/gen_random_oracle.py --seeds $seeds --out outputs/cast-soak
$env:NUMSHARP_RANDOM_SOAK_DIR = (Resolve-Path outputs/cast-soak).Path
dotnet test test/NumSharp.Tests.Oracle -c Release --filter 'TestCategory=FuzzMatrix' --logger 'trx;LogFilePrefix=fuzz'
```

For the strict cast checks alone, use `--filter 'FullyQualifiedName~BroadcastCastOracleTests'`.
These tests read the checked-in data and require no random corpus generation.

#### Performance across all 210 directed conversions

The [full measurements](broadcast-cast-dtypes.csv) cover every change of numeric dtype on 1024 × 1024
inputs. All 210 repeated rows improved in both rounds. For columns, 208 improved by best time and
205 won both rounds. The median speedups across pairs were **54.99× for rows** and **5.06× for columns**.
The general path already writes repeated columns in contiguous order. Repeated rows also gain from
eliminating the long stride between successive stores.

| Input → output | Row speedup | Column speedup | Row NPY/NS | Column NPY/NS |
|---|---:|---:|---:|---:|
| bool → float16 | 205.37× | 203.91× | 55.29 | 53.15 |
| int8 → uint16 | 65.08× | 12.29× | 14.17 | 13.82 |
| int32 → float64 | 16.96× | 1.63× | 8.63 | 8.42 |
| int64 → uint64 | 19.03× | 0.98× | 11.62 | 13.41 |
| uint64 → int64 | 17.32× | 0.99× | 11.37 | 10.79 |
| float16 → float32 | 81.70× | 7.36× | 18.17 | 17.70 |
| float32 → float64 | 18.05× | 1.72× | 11.15 | 10.44 |
| float64 → int64 | 45.15× | 7.29× | 8.11 | 8.15 |
| complex128 → float64 | 22.65× | 1.38× | 8.47 | 8.88 |
| Decimal → float64 | 35.02× | 9.37× | — | — |

The two column results below 1× were int64 ↔ uint64. Repeating the six closest or inconsistent
column comparisons for eight alternating rounds of 15 longer batches gave median paired gains of
1.020× and 1.022× for these two directions, with five and six wins out of eight. Treat them as ties.
The benchmark covers long broadcasts only. The [dense Boolean → float16 conversion](#boolean-to-float16-conversion) is measured separately.

The sweep used the same .NET 10 Release binary with the general route forced and with the default
cutoff, alternating the order across two rounds. Each C# run took the best of seven warmed batches
per pair. The NumPy 2.5.4 twin took the best of its warmed batches in a separate process. Both used
affinity `0x14` and one computation thread. Each call allocates a result. The inputs cycle through
0, 1, 2, 3, 7, 15, 31 and 127, with nonzero values mapped to true for Boolean. The probes checked
every output value, dtype and layout before timing. The CSV records microseconds per call and
the number of paired rounds won by the optimization. Speedup is general / optimized, NPY/NS is
NumPy / optimized. Char uses uint16 in NumPy. Empty NumPy cells denote Decimal.

Run the following with the affinity and thread settings above, then repeat the two managed commands
in reverse order, setting or clearing the cutoff for each invocation.

```powershell
$env:NS_BROADCAST_CAST_MIN_RUN = '9223372036854775807'
dotnet run -c Release --no-cache benchmark/nditer/probes/broadcast_cast_probe.cs -- types
$env:NS_BROADCAST_CAST_MIN_RUN = $null
dotnet run -c Release --no-cache benchmark/nditer/probes/broadcast_cast_probe.cs -- types
python benchmark/nditer/probes/numpy_twins.py broadcast_cast types
```

## Boolean to float16 conversion

**Integrated on 17 December 2026.** The engine comparison is `70e6b562` against `c288cdd4` on `journey5`.
The timed builds used the same engine sources before the broadcast oracle tests landed.
NumPy's `lowlevel_strided_loops.c.src` converts Boolean storage to float16 using `x != 0`. This matters
for `frombuffer` and foreign memory where true can be any of the 255 nonzero bytes. A numeric uint8
conversion would give the wrong value for 254 of them.

[The Boolean kernel](../../src/NumSharp.Core/Backends/Kernels/Direct/DirectILKernelGenerator.Cast.FromBool.cs)
takes the unsigned minimum of each byte and 1, widens to 16-bit lanes, then multiplies by `0x3c00`, the
binary16 encoding of +1. The only other output is `0x0000` (+0). This makes the conversion exact without a
floating-point intermediate. The loop reads only complete vectors. Remaining elements use the same nonzero
test, including the entire run when hardware intrinsics are disabled.

Contiguous calls use the runtime SIMD width. The existing strided cast driver feeds the same kernel contiguous
rows or gathers stepped and reversed input into a 4,096-byte buffer. Writes to a non-unit destination stride
use the scalar conversion. Numeric byte casts keep their original meaning. Long broadcast runs still use
[the shared broadcast fill](#broadcast-casts).

### Verification

- [x] NumPy 2.4.2 and 2.5.4 produced identical references for 7,304 cases. Both canonical Boolean data and
  raw bytes were checked over 40 widths from 0 to 32,769, 11 layouts, all four memory orders, both `copy`
  settings, scalar inputs, and masked and strided `copyto` destinations.
- [x] On .NET 8 and .NET 10, run with normal dispatch, AVX2 disabled, all hardware intrinsics disabled,
  and the direct kernel generator disabled. All 7,304 result signatures per configuration matched the
  previous engine. Every float16 bit, dtype, shape, ownership, writeability and C/F flag matched NumPy.
  The same 30 stride differences existed before and after (six empty destination buffers and 24 Fortran-order
  casts with a singleton dimension).
- [x] [BooleanToHalfCastTests](../../test/NumSharp.Tests/Casting/BooleanToHalfCastTests.cs) covers every
  storage byte in a vector and as the last element of a 65-byte slice. It checks offset and reversed views,
  the staging boundary, ownership, safe casts and untouched output words. All 22 focused tests, including
  the [fenced cast tests](../../test/NumSharp.Tests/Backends/Kernels/StridedCastFenceTests.cs), passed with
  guard pages on both frameworks under normal, AVX2-off and scalar dispatch.
- [x] The CI-filtered unit suites passed 24,338 tests on .NET 8 and 24,344 on .NET 10, with nine skipped
  per framework. `FuzzMatrix` passed 238 per framework and skipped the nightly soak. After integrating
  `70e6b562`, both new broadcast oracle tests and four existing cast tests passed on each framework with
  guard pages in four separate modes (normal, AVX2 off, intrinsics off, and broadcast fill disabled).
- [x] JIT disassembly on both frameworks showed `vpminub`, `vpmovzxbw`, `vpmullw` and two vector stores
  for both the contiguous function and the bulk function called by the strided driver. On this host the
  default loop converts 32 bytes at a time. With AVX2 disabled it converts 16.

### Matched performance

Microseconds per allocating `astype` call on the i9-13900K, .NET 10 Release and NumPy 2.5.4. Each probe
checks shape, dtype and every binary16 value before timing. Six runs alternated which frozen build ran first.
The C# probe warms up, pauses for tiering, warms again and takes the best of 15 timed batches per run.
The table uses the best times and ratios computed before rounding. Slices and matrix views contain 1,048,576
logical elements. The contiguous cases use ordinary Boolean arrays. The views include raw storage bytes.

| Input | Before | After | Speedup | NumPy | NPY/NS |
|---|---:|---:|---:|---:|---:|
| Contiguous 4,097 | 28.440 | 0.444 | 64.11× | 7.991 | 18.01 |
| Contiguous 65,536 | 452.018 | 2.305 | 196.09× | 129.171 | 56.04 |
| Contiguous 1,048,576 | 7292.300 | 54.233 | 134.46× | 2263.400 | 41.74 |
| Offset slice | 7153.500 | 59.360 | 120.51× | 2262.300 | 38.11 |
| Every second byte | 7250.600 | 250.500 | 28.94× | 2386.000 | 9.52 |
| Reversed | 7224.800 | 238.500 | 30.29× | 2209.500 | 9.26 |
| Every second row | 7360.900 | 66.041 | 111.46× | 2267.300 | 34.33 |
| Transpose, order `K` | 7069.600 | 52.782 | 133.94× | 2291.000 | 43.40 |
| Transpose, order `C` | 8290.800 | 810.227 | 10.23× | 2139.300 | 2.64 |

All nine cases above improved in every run. For 1,048,576 contiguous elements the median speedup was 134.01×,
compared with the original 127× prototype estimate. Two additional runs per configuration measured 44.74×
on .NET 8, 129.87× on .NET 10 with AVX2 disabled and 2.45× with all intrinsics disabled.

The 15-element first case showed startup noise. A separate same-process check loaded both builds in
opposite orders and alternated batches at lengths 15, 16, 17, 31, 32, 33 and 65. For the ordinary and raw-byte
patterns, each of the 14 cases won at least 56 of 64 pairs. The paired median gains ranged from 1.26×
to 2.12×. Inputs shorter than the vector width benefit from the dedicated scalar loop.

The two 1024×1024 broadcast controls use the existing fill. The `K` control measured 1.05× by best time
and 1.00× by median. Explicit `C` order includes a separate layout copy. It measured 0.90× by best time
and 1.10× by median, winning three of six runs. Neither control establishes an improvement from this change.

### Reproduce the Boolean cast comparison

Place the same [C# probe](../../benchmark/nditer/probes/bool_half_probe.cs) at the same relative path in
both detached revisions. On this host set `NS_PROBE_AFFINITY=0x14`, `DOTNET_TC_CallCountingDelayMs=0`
and `OPENBLAS_NUM_THREADS=1`. Run the C# command in each checkout and the
[NumPy twin](../../benchmark/nditer/probes/numpy_twins.py) with NumPy 2.5.4. The `join` command takes
the three saved TSV outputs in baseline, optimized, NumPy order.

```powershell
dotnet run -c Release --no-cache benchmark/nditer/probes/bool_half_probe.cs
python benchmark/nditer/probes/numpy_twins.py bool_half
```

## Fused close comparisons

Baseline `journey5` at `59090600`. [CloseScan](../../src/NumSharp.Core/Backends/Kernels/CloseScan.cs)
evaluates NumPy's real-valued predicate once per element. The reference operand is `b`.

```python
scaled = rtol * abs(b)
close = ((abs(a - b) <= atol + scaled) & isfinite(b)) | (a == b)
if equal_nan:
    close |= isnan(a) & isnan(b)
```

The multiplication and addition round separately. Exact equality accepts equal infinities and
signed zeros. Only the reference has a finiteness check. If the tolerance overflows to infinity,
even an infinite difference can satisfy `<=`. The prototype's additional check on the difference
would have rejected that case.

| Operation | Work removed | Eligibility |
|---|---|---|
| [`isclose`](../../src/NumSharp.Core/Backends/Default/Logic/Default.IsClose.cs) | Writes just the final Boolean mask in physical order | Two equally shaped C or F dense arrays in a common supported precision, or a float64 array with one float64 scalar |
| [`allclose`](../../src/NumSharp.Core/Backends/Default/Logic/Default.AllClose.cs) | Reduces the predicate directly and exits on the first failing vector or scalar | Same as `isclose`, with both promotions completed before early exit |
| [`array_equal(equal_nan=True)`](../../src/NumSharp.Core/Backends/Default/Logic/Default.ArrayEqual.cs) | Combines exact equality and paired NaNs without masks or tolerance arithmetic | Equal shapes, same real floating type (float32 or float64), common dense order |

Float32 stays float32. Float64 and int32 use float64 arithmetic, widening int32 during the scan.
Other Boolean, integer, Char and Decimal operands that promote to float64 retain their conversions
before the fused comparison. The scan respects both slice offsets. The 256-bit path packs one byte
per answer with the existing BMI2 or portable bit expansion. A scalar loop handles tails and hosts
without the required instructions.

The original scan left views, mixed precision and most scalars on the composition. Later work
covers [dense float16](#float16-close-comparisons), [complex inputs](#complex-close-comparisons)
and [other real pairs](#real-close-comparisons-on-views-and-mixed-inputs).
Shape and string errors still reach the same validators. `array_equal` without `equal_nan` and
`array_equiv` already use [EqualityScan](../../src/NumSharp.Core/Backends/Kernels/EqualityScan.cs).
The covariance checks in the multivariate normal samplers call `allclose` and can reuse the scan
when their matrices qualify. The expression evaluator already fuses its own `IsClose` node.

### Parity checks on 17 December 2026

- The [NumPy generator](../../test/oracle/gen_oracle.py) appended 33 cases to `logic.jsonl`.
  They cover all three APIs with explicit tolerances, both NaN policies, a mismatch in a scalar
  tail, integer widening, overflow and a rounding boundary where multiply-add contraction would
  change True to False. The previous 4,227 cases were unchanged.
- The logic tier passed all 4,260 cases without excused differences. The full `FuzzMatrix` gate
  passed on both frameworks, including a fresh ten-seed `RandomApiSoak`. Other tiers keep their
  existing documented divergence rules.
- [CloseScanTests](../../test/NumSharp.Tests/Logic/CloseScanTests.cs) covers slices ending at the
  last buffer element, byte packing, Fortran and mixed orders, independent writes, scalar asymmetry,
  nonfinite tolerances, early and late mismatches, empty arrays, shape errors and a derived engine.

| Release check | .NET 8 passed | .NET 10 passed | Failures |
|---|---:|---:|---:|
| CI-filtered unit suite | 24,345 | 24,351 | 0 |
| `FuzzMatrix` with no skipped tests | 241 | 241 | 0 |
| Focused tests per guard-page configuration | 46 | 46 | 0 |

The unit suite skipped nine tests per framework. The four guard-page runs used normal dispatch,
BMI2 off, AVX2 off and all hardware intrinsics off.

The independent sweep compared **8,348 inputs per configuration** against the unchanged engine.
Every result signature and error matched it in all eight runs. NumPy 2.4.2 and 2.5.4 produced the
same references. The sweep included 7,296 successful NumPy comparisons, 280 incompatible-shape
cases and 772 Decimal cases checked against the managed baseline. Char used uint16.

All `isclose` values and `allclose` answers matched NumPy. All 2,880 NumPy cases satisfying the
close scan's layout and type conditions also matched in shape, strides, ownership, writeability and
contiguity. The 282 eligible NaN-aware `array_equal` checks matched. The wider sweep found the same
three pre-existing differences before and after the change.

| Existing difference | Cases | Where it occurs |
|---|---:|---|
| Scalar ownership flag | 280 | Two scalar inputs return a 0-D typed view in NumSharp and a NumPy scalar in Python |
| Boolean mask strides and contiguity | 40 | Certain mixed-dtype repeated rows with `equal_nan=True` |
| `array_equal` compares raw Boolean bytes | 80 | The existing exact equality scan distinguishes stored true bytes 128 and 1 |

### Performance of close comparisons

The [47 measurements](close-comparisons.csv) include the four individual process timings per
implementation and the buffer and managed allocation counts. Values below are microseconds per
call. The float64 arrays cycle from 1 through 127. The reference multiplies those values by
1.000001, so the default tolerance passes every element even though no pair is identical.
The paired-NaN tests use otherwise identical arrays with NaNs every 257 elements.

| Case | Before µs | After µs | NumPy µs | Speedup | NPY/NS | Buffer requests |
|---|---:|---:|---:|---:|---:|---:|
| `isclose` 1,048,576 | 7,018.2 | 448.42 | 11,580.5 | 15.65× | 25.83 | 10 → 1 |
| `allclose` 1,048,576 | 6,816.7 | 424.36 | 11,391.1 | 16.06× | 26.84 | 10 → 0 |
| `isclose` 4,194,304 | 36,176.0 | 3,117.50 | 47,150.7 | 11.60× | 15.12 | 10 → 1 |
| `allclose` 4,194,304 | 37,912.8 | 2,976.40 | 48,344.3 | 12.74× | 16.24 | 10 → 0 |
| `isclose` Fortran 1024² | 6,610.1 | 430.45 | 11,192.4 | 15.36× | 26.00 | 10 → 1 |
| `isclose` 1,048,576 vs scalar | 1,743.7 | 374.03 | 4,975.5 | 4.66× | 13.30 | 6 → 1 |
| `isclose` paired NaNs | 7,525.7 | 514.46 | 13,862.5 | 14.63× | 26.95 | 14 → 1 |
| `allclose` paired NaNs | 7,877.2 | 419.62 | 12,429.1 | 18.77× | 29.62 | 14 → 0 |
| `array_equal` paired NaNs | 1,101.9 | 376.73 | 1,863.8 | 2.92× | 4.95 | 5 → 0 |

The first mismatch determines how much work the reductions do. A final-element mismatch in
`allclose` took 433.85 µs for 1,048,576 elements. A first-element mismatch took about 10 ns.
The full-scan comparisons above exclude these early exits. At 1,048,576 elements `isclose`
also reduced managed allocations from 9,840 to 872 bytes per call and `allclose` from 9,840 to zero.

The same-dtype sweep used two distinct, identical buffers of 1,048,576 values cycling through
0–126. Both operations improved for all 13 eligible dtypes. The int32 speedups were 28.23×
and 32.83× for `isclose` and `allclose` respectively. Float32 gained 13.45× and 15.20×.
The larger array in the main test fell slightly below the original 12–17× estimate.

Fallback controls showed variation in both directions, including 0.93× for float16 `isclose`
and 0.91× for complex128 `allclose` by best time. A separate check loaded the two compiled
engines into isolated assembly load contexts and reversed the load order in a second process.
Across 32 alternating pairs, the median ratios were 0.98–1.02 for float16 and complex128,
0.99 for reversed rows and 0.97 for broadcasting. The dense float64 full scans won all 32 pairs
at both sizes for both operations.

### Reproducing the close measurements

Use separate checkouts at `59090600` and the optimized revision. Put the identical
[C# probe](../../benchmark/nditer/probes/close_probe.cs) in both and run the
[Python twin](../../benchmark/nditer/probes/numpy_twins.py) with NumPy 2.5.4. On this Windows x64
i9-13900K the runs used .NET 10 Release, `NS_PROBE_AFFINITY=0x14`, `DOTNET_TC_CallCountingDelayMs=0`
and one computation thread. Both probes check the answers before each timed case. Take the best
warmed batch across four processes per version, alternating which managed version goes first.
Speedup is baseline / optimized and NPY/NS is NumPy / optimized. The CSV's median gain divides
the two managed medians. The managed probe writes timings to stdout and separate diagnostics
to stderr (case, buffer requests, managed bytes). Decimal has no corresponding NumPy time.

```powershell
dotnet run -c Release --no-cache benchmark/nditer/probes/close_probe.cs
python benchmark/nditer/probes/numpy_twins.py close
```

For parity, regenerate with `python test/oracle/gen_oracle.py logic` and use the `FuzzMatrix`
procedure above. The close run used soak seeds
`198558386,544842840,2018143426,2060444490,2200013892,2506986534,2971142879,3415202681,3997318393,4096404326`.
For the focused checks use `NUMSHARP_DEBUG_GUARD_PAGES=1` and the unit filter
`FullyQualifiedName~CloseScanTests|FullyQualifiedName~np_isclose|FullyQualifiedName~np_allclose|FullyQualifiedName~array_equal`.

### Real close comparisons on views and mixed inputs

**Integrated on 18 December 2026.** The final baseline is `journey5` at `2454a8ea`.
The initial worktree started at `da82be99`. The final comparison includes the intervening
float16 and buffer-pool changes on both sides. The cutoff is **strictly greater than 1.10×** over that implementation, for both
the ratio of the best times and the median of paired speedups. The [earlier dense scan](#fused-close-comparisons)
and [complex extension](#complex-close-comparisons-on-views-and-mixed-inputs) remain in place.

#### How the real scan works

- [Dispatch](../../src/NumSharp.Core/Backends/Default/Logic/Default.IsClose.cs) keeps the original
  dense scans for matching int32, float16, float32 and float64 arrays. For other pairs, the
  [double loop](../../src/NumSharp.Core/Backends/Kernels/CloseScan.Double.cs) can widen integer
  lanes as it loads them. A Boolean byte such as `0xff` is one. Unsigned 64-bit values round
  once. For an integer pair with a reference no wider than 16 bits, exact equality suffices if
  `atol + max(0, rtol) * 65535 < 1`. At one, adjacent integers can pass.
- [RealLoop](../../src/NumSharp.Core/Backends/Kernels/CloseScan.RealViews.cs) receives signed
  byte strides from NDIter. Native contiguous rows and scalar broadcasts can be read directly.
  Other casts and gathers use blocks of at most 256 elements. `isclose` allocates the Boolean mask
  with NumPy's final output order. `allclose` can stop on the first failed block without allocating
  that mask. Empty inputs, shape errors and custom engines keep their existing handling.
- NumPy promotes `b` with a weak float before evaluating `a - b`. With a float16 reference, int8,
  int16 and int32 inputs subtract in float16, float32 and float64 respectively. Multiplication
  and addition in the tolerance both round to float16. For example, with `rtol=0` and
  `atol=40.625`, int8 `67` is close to float16 `26.359375`. Int16 `67` fails the same comparison.
  The difference rounds from 40.640625 to 40.625 only in the first case.
- A Python reference computes the tolerance before rounding to the comparison dtype. Its
  finiteness is tested before that cast. A zero-dimensional array retains its dtype. When
  both operands are Python literals, `x == y` must still distinguish a large integer from
  its rounded float. A 0-d Boolean result is immutable and owns its storage.

#### Selection and controls

The pilot compared both operand orders and both runtimes over sizes from 64 to 1,048,576.
The original path remains available where the benefit did not consistently exceed the cutoff.
The size limits apply to the real-valued extension only.

- With one dense integer-to-float64 cast, the new loop runs through 4,096 elements and from
  262,144 elements up. The same limits apply to unsigned 16-bit inputs, including Char, against
  uint32 or uint64. At intermediate sizes a single bulk conversion could be competitive.
- Dense Decimal comparisons in the float64 path retain bulk conversion at every size.
  Other Decimal pairs and scalar references in this precision keep the operator composition
  between 1,024 and 262,144 elements, exclusive.
  When a Decimal first operand and a float64-promoted reference both expand, casting them
  before the broadcast avoids repeating a conversion for every pair. A narrow
  reference can still benefit from fusing the separately rounded tolerance.
- The eligibility check uses the iterator when runtime kernel generation is disabled and the
  operator composition is unavailable. Timing measurements use the default engine settings.

Examples from the selection runs on `da82be99` show why both measurements matter. These are
**rejected** candidates. The earlier implementation handles them in the final build.

| Operation and input | Runtime | Best-time ratio | Paired median |
| --- | --- | ---: | ---: |
| `isclose`, Char against uint32, 16,384 values | .NET 10 | 1.09× | 1.45× |
| `isclose`, stepped Decimal views, 8,192 values | .NET 8 | 1.15× | 1.02× |
| `allclose`, Decimal broadcast column, 16,384 results | .NET 10 | 1.06× | 1.21× |
| `isclose`, Decimal outer broadcast, 16,384 results | .NET 10 | 0.38× | 0.36× |
| `allclose`, dense Decimal, 1,048,576 values | .NET 10 | 1.02× | 1.23× |

#### Real comparison parity

NumPy 2.4.2 and 2.5.4 produced byte-identical reference files. The main 34,000 comparisons
cover all 196 ordered dtype pairs, offsets, signed and zero strides, transposes, mixed C/F
orders, scalar forms, tolerance boundaries, all 65,536 binary16 encodings, NaNs and infinities.
An additional 1,557 cases exercise the size cutoffs and rounding boundaries. Char uses uint16
code units. Decimal uses exactly representable float64 values as a proxy.

- The original build differed on 646 layouts and 11 masks. Four of those mask differences also
  changed `allclose`. The final checks compare all mask bytes in logical order, dtype, shape,
  strides, contiguity, writeability, ownership and the reduction. Inputs are checked for mutation.
- [Unit tests](../../test/NumSharp.Tests/Logic/RealCloseViewTests.cs) include guard-page boundaries,
  signed steps, scalar overflow and a failure at every position of a reversed matrix. The main
  differential replay ran with guard pages on .NET 8 and .NET 10 at normal settings, with hardware
  intrinsics off, with AVX2 off, with BMI2 requested off, and with generated kernels off. The
  additional boundary set ran in normal, scalar-only and generation-disabled modes.

- All 35,557 cases matched on both runtimes. All 183 focused tests passed under guard pages
  in five configurations. In the full Release suites, excluding `OpenBugs` and `HighMemory`,
  .NET 8 passed 24,459 tests and .NET 10 passed 24,465, with nine skipped per target. Each
  `FuzzMatrix` replay passed 261 tests and skipped the nightly random soak. The engine build
  introduced no new compiler warnings.

#### Real comparison measurements

The [.NET 10 CSV](real-close.csv) and [.NET 8 CSV](real-close-net8.csv) include all 980 rows.
The dispatch audit found **826 newly selected rows** per runtime. These are labeled `inline`
or `Iterator`. The other 154 are controls on the original dense loop (`legacy`), prior casts
(`bulk`) or the operator composition (`Composed`). Controls do not contribute to the gains.

Every newly selected row cleared 1.10× by both measures and won at least 75% of its paired
batches. The minimum paired medians were 1.21× on .NET 10 and 1.27× on .NET 8. Eight inputs
received additional runs. Across the two runtimes there were 39,840 paired batches, including
controls. The full-scan table summarizes best-time ratios and weights each row equally.

| Newly selected full scans | Rows per runtime | .NET 10 median | .NET 10 minimum | .NET 8 median | .NET 8 minimum |
| --- | ---: | ---: | ---: | ---: | ---: |
| Steps, reversals and conflicting C/F orders | 144 | 3.60× | 1.60× | 3.66× | 1.53× |
| Rows, columns, outer and mixed broadcasts | 126 | 2.65× | 1.21× | 2.55× | 1.39× |
| Literals and strong scalars | 150 | 3.61× | 1.45× | 3.66× | 1.27× |
| Dense integer and float64 pairs | 84 | 1.70× | 1.39× | 1.78× | 1.33× |
| Dense integer and Boolean pairs | 208 | 2.12× | 1.23× | 2.15× | 1.30× |
| Dense mixed floating precision | 108 | 6.03× | 1.50× | 5.42× | 1.54× |
| **All full scans** | 820 | 2.49× | 1.21× | 2.63× | 1.27× |

Selected .NET 10 full scans, in microseconds. The base length is 1,048,576 unless shown otherwise.

| Operation and operands | Before | After | Gain | Paired median | NumPy | NPY/NS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `isclose`, int32 and float64 | 1,671.50 | 728.65 | 2.29× | 2.04× | 11,674.00 | 16.02× |
| `allclose`, reversed float32 arrays | 4,228.10 | 235.90 | 17.92× | 12.09× | 6,868.80 | 29.12× |
| `isclose`, 524,288 float64 values at step two | 4,859.40 | 829.85 | 5.86× | 5.62× | 7,745.20 | 9.33× |
| `allclose`, float16 reference after float64 | 19,455.20 | 2,673.80 | 7.28× | 6.58× | 38,106.20 | 14.25× |
| `isclose`, int32 row broadcast | 26,392.20 | 479.25 | 55.07× | 51.23× | 13,466.50 | 28.10× |
| `allclose`, float64 column broadcast | 2,528.60 | 399.70 | 6.33× | 4.46× | 4,951.40 | 12.39× |
| `isclose`, float16 and a Python float | 1,680.80 | 746.70 | 2.25× | 2.11× | 7,191.60 | 9.63× |
| `allclose`, strong scalar and float32 | 2,732.00 | 174.87 | 15.62× | 14.47× | 5,803.70 | 33.19× |
| `allclose`, Char and float32 at step −2, base 16,384 | 28.42 | 10.15 | 2.80× | 2.84× | 30.34 | 2.99× |
| `isclose`, reversed Decimal arrays | 17,508.80 | 4,361.90 | 4.01× | 3.70× | 12,790.70 | 2.93× |

Six first-mismatch `allclose` rows on each runtime are separate from the full scans.
Their speedups were 5.80–127.60× on .NET 10 and 4.57–205.67× on .NET 8. Across the full scans,
median managed allocation per call dropped from 6,928 bytes to 976 for `isclose` and to 176 for
`allclose` on both targets.

The cutoff compares NumSharp with its previous implementation. Of the 710 full scans with
native NumPy dtype equivalents, NumPy remained faster in three on each runtime. These were
16,384-element broadcasts of a float16 row against float32 (`isclose`) or float64 (`isclose`
and `allclose`). The separate `NPY_over_NS` column shows that comparison.

#### Reproducing the real comparison

Build `src/NumSharp.Core` in Release in detached worktrees at `2454a8ea` and `e24b2501`.
Use the [NumPy twin](../../benchmark/nditer/probes/numpy_twins.py) and
[paired probe](../../benchmark/nditer/probes/complex_close_probe.cs) from `1090d351` or later.
Follow the [complex comparison commands](#reproduce-the-complex-comparison), changing the
Python subcommand to `real_close` and using a fresh fixture directory. For .NET 8, compile the
same probe body without the two file-app directives as a `net8.0` console application with
implicit usings and a reference to the .NET 8 baseline DLL.

Each row verifies the mask and reduction against NumPy before timing. Distinct buffers use
reproducible zero/one values so that Boolean and integer inputs represent the same data.
The stepped rows read half the named base length. Scalar pairs have a single result. The
`first` fixture deliberately fails on the first comparison. Other `allclose` fixtures reach
the last element. These are warm timings on this host. Both twins used affinity `0x14`
and temporary Windows `AboveNormal` priority. The two .NET builds share a process in separate
load contexts. After warm-up, a pause and independent calibration, they alternate order for
ten batches. A second process reverses the load order, row order and starting side.
Inputs at or below 1.20× on either metric, for either operation on either runtime, get a second
pair of runs on both runtimes and for both operations. Every original batch stays in the results.

The CSV's `gain` divides the best baseline time by the best candidate time. The paired median
uses the individual baseline/candidate ratios. `NPY_over_NS` divides the NumPy time by the
candidate time. The NumPy timings for Char and Decimal are proxy measurements. Managed byte
counts exclude unmanaged storage.

## Float16 close comparisons

Baseline `journey5` at `698b3191`. [HalfClose](../../src/NumSharp.Core/Backends/Kernels/Direct/DirectILKernelGenerator.Comparison.Half.cs)
handles dense float16 pairs with the same dimensions and a common C or Fortran order, including
offset views. `isclose` and `allclose` also accept one strong float16 scalar. Weak literals,
mixed dtypes, general broadcasts and non-dense inputs keep their existing promotion and iteration.
The exact reduction serves both `array_equal` modes and the equal-shape case of `array_equiv`.

### When the default tolerance gives exact equality

NumPy casts both tolerance scalars to binary16 for two half arrays. The defaults become
`rtol = 0.000010013580322265625` and `atol = 0`. Zero absolute tolerance and any relative tolerance
at most **2⁻¹²** suffice for equality. For a finite reference `b`, consider the smallest distance
to a different representable value.

- At `abs(b) ≤ 2⁻¹³` the relative product is at most 2⁻²⁵. This is halfway from zero to the first
  subnormal, so round-to-nearest-even gives zero.
- Above 2⁻¹³, let `g` be the smaller adjacent gap. Binary16 has 11 bits of precision, hence
  `abs(b) ≤ 2048 × g`. The product is at most `g/2`, which is exactly representable here.
  A difference of at least `g` cannot round below `g`. Negative relative tolerances cannot
  accept a positive distance either.
- At `b = 2⁻¹³`, the next binary16 relative tolerance above 2⁻¹² makes the product round **up**
  to 2⁻²⁴. The preceding value is then close. This boundary is pinned by the tests.

The exact path compares 32 binary16 encodings per AVX2 step, treating the two zero signs as equal
and accepting paired NaNs only when requested. For other tolerances the scan widens eight pairs
once and rounds the subtraction, multiplication and addition independently to binary16. The
reference alone must be finite. An infinite difference can pass an infinite tolerance. The scalar
path handles tails and hosts without AVX2. Only `isclose` needs a result buffer.

### Float16 parity on 17 December 2026

The [logic generator](../../test/oracle/gen_oracle.py) appended nine NumPy cases apiece for
`isclose`, `allclose` and `array_equal`. Each has 33 elements so the last lane reaches the scalar
tail. They cover the exact cutoff and the next representable relative tolerance, the smallest
subnormal, rounding between operations, overflow, asymmetry and NaN sign and payload differences.
The original 4,260 cases were unchanged. The logic tier passed all **4,287** without an excuse.

The [unit tests](../../test/NumSharp.Tests/Logic/CloseScanTests.cs) also compare every one of the
65,536 binary16 bit patterns to its neighbor in each direction at the default tolerances and at
the exact cutoff. For `nextafter(y, +inf)` only the positive infinity position matches, and for
`nextafter(y, -inf)` only negative infinity matches. Separate tests check the midpoint just below
the first subnormal and the next double above it, offsets ending at the buffer boundary, Fortran
order, scalar operands, nonfinite tolerances and `array_equiv`.

An additional differential sweep used NumPy 2.5.4 and 2.4.2, whose references agreed exactly.
All **2,606 configurations** matched both NumPy and the old engine. Each run compared 44,584,056
mask elements, the result shapes, strides, ownership, writeability and C/F flags, and the scalar
answers of `allclose`, `array_equal` and `array_equiv`.

| Input family | Checks |
|---|---:|
| Full binary16 domain, adjacent and opposite values, permuted bits, paired NaNs, random and near values, 23 tolerance pairs, both NaN policies | 414 |
| Strong scalar on either side | 208 |
| Fortran, offset, strided and broadcast layouts | 64 |
| Short slices and tails at 80 lengths through 1,025 | 1,920 |

The wider 8,348-case mixed-dtype sweep above also matched the old engine in all six runs.
The same three existing NumPy differences remain outside the new scans.

| Release check | .NET 8 | .NET 10 |
|---|---:|---:|
| `FuzzMatrix` including the ten-seed random soak | 241/241 | 241/241 |
| Focused tests per guard-page configuration | 61/61 | 61/61 |
| Float16 differential cases per guard-page configuration | 2,606/2,606 | 2,606/2,606 |
| CI-filtered unit suite, nine skips per framework | 24,350 passed | 24,356 passed |

The four configurations were normal dispatch, AVX2 disabled, BMI2 disabled and all hardware
intrinsics disabled. To reproduce the oracle, regenerate `logic` and follow the previous
`FuzzMatrix` instructions with seeds
`1783770899,1866570976,1981887992,2200303588,2336559939,2487086063,2657380431,2953859658,3585413303,4216388123`.
For the focused runs include `FullyQualifiedName~array_equiv` in the comparison test filter.

### Float16 results

The [23 measured cases](float16-close.csv) record times in microseconds per call on the same
Windows x64 i9-13900K, .NET 10 Release and NumPy 2.5.4. Speedup divides the best baseline time by
the best optimized time. NPY/NS divides the NumPy time by the optimized time. The machine was
under load, and in particular the NumPy times varied widely. Use the paired checks below for a
second estimate of the managed speedups.

| Case, 1,048,576 elements | Before µs | After µs | Speedup | Median paired gain | Buffer requests |
|---|---:|---:|---:|---:|---:|
| `isclose` default | 5,648.6 | 132.5 | 42.63× | 40.35× | 12 → 1 |
| `allclose` default, all true | 4,959.9 | 85.0 | 58.35× | 51.95× | 12 → 0 |
| `isclose` relative tolerance only | 5,802.2 | 1,525.9 | 3.80× | 3.79× | 12 → 1 |
| `allclose` relative tolerance only | 5,271.9 | 2,580.8 | 2.04× | 3.10× | 12 → 0 |
| `isclose` custom tolerances | 4,868.1 | 2,341.8 | 2.08× | 2.02× | 12 → 1 |
| `allclose` custom tolerances | 5,403.8 | 4,114.3 | 1.31× | 1.83× | 12 → 0 |
| `array_equal` | 171.2 | 95.0 | 1.80× | 2.06× | 1 → 0 |
| `array_equiv` | 137.7 | 86.3 | 1.60× | 1.77× | 1 → 0 |
| `array_equal` paired NaNs | 1,257.1 | 101.5 | 12.39× | 14.87× | 5 → 0 |

The default comparisons won all **32 paired batches** at both 1,048,576 and 4,194,304 elements.
This check loaded the two Release binaries in separate assembly load contexts, alternated which ran
first for 16 pairs, then repeated with the load order reversed. The paired column is the median
of the 32 individual speedup ratios. The CSV's `median_gain` instead uses the ratio of medians
from the six separate process runs.

At 1,048,576 elements, the default `isclose` also sped up 45.95× when **every** pair differed by
one half step. A mismatch in the last position of `allclose` took 188.1 µs, while a mismatch at the
first position took about 25 ns. Reversed views remain on the composition. Their six-process
best-time ratio was 1.07×, their paired median was 0.85× and they won 15 of 32 pairs. There is
no demonstrated gain for that layout.

### Float16 benchmark setup

The [C# probe](../../benchmark/nditer/probes/close_probe.cs) and its
[NumPy twin](../../benchmark/nditer/probes/numpy_twins.py) use distinct arrays cycling from
1 to 127. The adjacent input advances every value to the next half. Every adjacent comparison
fails at the defaults and passes with `rtol=0.001`. The custom mask uses `rtol=0.0005` and
`atol=0.002` for a mix of True and False. The custom full reduction uses `rtol=0.001` and
`atol=0.002`. Paired NaNs have different bit patterns at every 257th position.

Use separate checkouts at `698b3191` and the optimized revision. Copy the updated probe into the
baseline checkout. Run the managed probe in each checkout and the Python command in the optimized
one, using the affinity and thread settings from the close measurements above. Each row verifies
the result before timing. Six rounds alternate which managed version runs first. The C# probe
records microseconds on stdout and buffer requests and managed allocation bytes on stderr.

```powershell
dotnet run -c Release --no-cache benchmark/nditer/probes/close_probe.cs -- half
python benchmark/nditer/probes/numpy_twins.py close half
```

## Float16 cumulative sums and products

**Integrated on 17 December 2026.** The engine change is `1163eef7`, with the benchmark in `ed10e1e2`.
The [full results](float16-scans.csv) compare two frozen versions on `journey5`. All 25 measured cases
improved by both best and median time.

### How the scan preserves NumPy's rounding

NumPy's `PyUFunc_Accumulate` in `umath/ufunc_object.c` copies the first input of each line. The
elementwise `HALF_add` and `HALF_multiply` loops in `umath/loops.c.src` widen both operands to float32
and round each answer back to float16. The next step consumes that rounded value. For example, the
cumulative product of `[65504, 2, 0.5]` is `[65504, inf, inf]`, and the cumulative sum of 4096 ones stops at 2048.

- [ScanHalfLine](../../src/NumSharp.Core/Backends/Kernels/ILKernelGenerator.Scan.Half.cs) copies the first
  word verbatim, including negative zero and signaling NaNs. Each later operation prefers the new input's
  NaN, preserving its sign and payload and setting the quiet bit.
- For normal results, one round-to-nearest-even operation on the float32 bits gives both the stored
  binary16 word and the exact next accumulator. Subnormals widen as integer multiples of 2⁻²⁴. An
  intermediate float32 subnormal cost more than the original loop in the first prototype. To round a
  tiny answer, the kernel uses float32 spacing at 0.5, then restores the sign. Magnitudes at or above
  the overflow midpoint of 65520 become signed infinity.
- [The scan dispatcher](../../src/NumSharp.Core/Backends/Default/Math/Reduction/Default.Reduction.ScanHalf.cs)
  reads contiguous flat inputs and 1-D views directly, with their offsets and signed strides. If a flat
  scan needs a cast or a C-order ravel, the new output buffer holds that copy and is scanned in place.
  Along an axis, both operations share NumPy's accumulate layout and the existing iterator.
- [The row kernel](../../src/NumSharp.Core/Backends/Default/Math/Reduction/Default.Reduction.ScanRows.cs)
  uses AVX2 across independent positions when a dense step spans at least 32 elements. It copies the
  first row, then combines the previous output row with each input row using the existing binary16
  arithmetic kernel. Each position still sees its prefixes in sequence.
- Flat `cumprod` of a singleton matrix now keeps shape `(1,)` for every dtype. The old code squeezed
  this result to a scalar. The float16 negative-zero case moved from the open-bugs group to normal CI.

### Correctness checks

- [x] NumPy 2.4.2 and 2.5.4 produced identical reference files. The replay compared 7,776 cases per
  configuration, covering 41,381,964 result and destination elements. It included all 65,536 float16
  encodings, both operand orders against 19 selected values, conversion from all supported numeric
  input types into float16, signed strides, offsets, transposes, permutations, broadcasts, empty
  and scalar inputs, negative axes, `out=` views and in-place writes. Char uses uint16 as its reference
  and the Decimal fixtures use integers that are exact in both representations.
- [x] Every value, result shape, dtype and ownership, writeability and contiguity flag matched. The
  ordinary baseline had 620 cases with different value bits and three singleton shape differences.
  All were fixed. The six remaining stride differences were in empty backing arrays supplied to
  `out=`. They already had different strides on construction (one element in NumSharp, zero in NumPy).
  Giving NumPy the same initial stride eliminated all six differences. Neither engine changes the caller's layout.
- [x] The eight .NET 8 and .NET 10 configurations used normal hardware, AVX2 off, all hardware intrinsics
  off, and the direct kernel generator off, each under guard pages. All produced identical signatures
  before and after rebasing the scan changes onto `04663edf`. JIT disassembly confirmed both the
  sequential loop and the AVX2 row kernel, and the sequential fallback with intrinsics off.
- [x] Checked 253,956 float32 inputs including all finite half values, adjacent midpoints, the neighboring
  floats on either side, both signs, overflow and infinity. Both the stored bits and the next accumulator
  matched NumPy on .NET 8 and .NET 10 with normal and scalar dispatch.
- [x] [HalfScanTests](../../test/NumSharp.Tests/Math/HalfScanTests.cs) pins exact prefixes and four
  NumPy digests over all half encodings. It includes inaccessible pages on both sides of the input,
  aliasing and strided destinations. The existing row comparison now also covers float16. All 99
  focused tests passed in each of six guard-page runs across both frameworks and three SIMD modes.
- [x] On the combined `journey5` revision the CI-filtered unit suite passed 24,356 tests on .NET 8 and
  24,362 on .NET 10, with nine skips per framework. `FuzzMatrix` passed 240 per framework and skipped
  the nightly `RandomApiSoak` test. Neither suite reported a failure.

### Measured performance

Times are milliseconds per allocating call on the i9-13900K, .NET 10 Release, single-threaded and
pinned to logical CPUs 2 and 4. Each result was checked against NumPy 2.5.4 before timing, including
the SHA-256 digest of **every prefix in logical order**. Speedup is baseline time divided by optimized
time. NPY/NS is NumPy time divided by optimized time. Ratios use unrounded times.

| Workload | Baseline | Optimized | Speedup | NumPy | NPY/NS |
|---|---:|---:|---:|---:|---:|
| `cumsum`, flat 1,048,576 | 13.021 | 3.136 | 4.15× | 7.702 | 2.46 |
| `cumprod`, flat 1,048,576 | 13.415 | 3.310 | 4.05× | 7.113 | 2.15 |
| `cumsum`, 1024×1024, axis 1 | 15.841 | 3.082 | 5.14× | 8.442 | 2.74 |
| `cumprod`, 1024×1024, axis 1 | 14.503 | 3.447 | 4.21× | 8.879 | 2.58 |
| `cumsum`, 1024×1024, axis 0 | 19.215 | 1.166 | 16.47× | 10.328 | 8.85 |
| `cumprod`, 1024×1024, axis 0 | 20.018 | 1.015 | 19.73× | 11.596 | 11.43 |
| `cumsum`, subnormal, 1,048,576 | 13.401 | 3.285 | 4.08× | 15.026 | 4.57 |
| `cumprod`, subnormal, 1,048,576 | 13.275 | 3.695 | 3.59× | 15.561 | 4.21 |
| `cumsum`, flat 4,194,304 | 55.770 | 15.692 | 3.55× | 54.957 | 3.50 |
| `cumprod`, flat 4,194,304 | 53.416 | 15.698 | 3.40× | 51.523 | 3.28 |

The four separate-process rounds alternated the order of the two builds. Each C# round used two warm-ups
with a pause for compilation, then the best of 15 timed batches. The table uses the best batch across
rounds. The 23 cases with at least 16,384 elements won in all four rounds. Both 33-element cases won
in three. The CSV includes the four individual times for each engine and NumPy. Its `sum` and `prod` labels
mean `cumsum` and `cumprod` respectively.

The flat sum input is seeded random float16 data in [0.25, 0.75]. The flat product uses factors ±1 so
it cannot collapse to zero early. For 1,048,576 elements, a second pattern cycling through
`[1.25, -0.8, -0.5, 2]` measured 3.85× for `cumsum` and 3.84× for `cumprod`. A product that underflows to zero measured
3.51×. The subnormal sum adds the smallest positive half. The subnormal product starts at that value
and multiplies by ones.

Host load varied during the large runs. A second check loaded both frozen builds into separate .NET
assembly contexts in one process, reversed the load order in a second process, and alternated 40 paired
batches in total. At 1,048,576 flat elements the best-time gains were 4.04× and 4.45× for sum and
product. At 4,194,304 they were 4.11× and 4.00×, with paired median gains of 3.09× and 3.05×.
The 4× estimate depends on the workload and timing method.

### Reproduce the scan comparison

The timed builds were `698b3191` and `a1aa85af` before the unrelated float16 comparison work landed.
A separate run on `04663edf` and `ed10e1e2` checked the same scan source and inputs after the rebase.
All 25 timings improved in that run. Use the latter pair of detached checkouts.
Put the same [C# probe](../../benchmark/nditer/probes/half_scans_probe.cs)
at the same relative path in both. Set `NS_PROBE_AFFINITY=0x14`, `DOTNET_TC_CallCountingDelayMs=0` and
`OPENBLAS_NUM_THREADS=1` on this host. Run the [Python twin](../../benchmark/nditer/probes/numpy_twins.py)
in the optimized checkout first. It writes the input arrays and reference digests to the shared directory.
Run the C# command in each checkout. Save the three stdout streams and use `numpy_twins.py join`
with the baseline, optimized and NumPy TSVs in that order.

```powershell
$fixtures = Join-Path $env:TEMP "numsharp-half-scans"
python benchmark/nditer/probes/numpy_twins.py half_scans $fixtures
dotnet run -c Release --no-cache benchmark/nditer/probes/half_scans_probe.cs -- $fixtures
```

## Constant integer classification masks

**Integrated on 17 December 2026.** The [timings](integer-masks.csv) compare `c1c145de` on `journey5`
with `c2c29179`. The integer loop is in `7374f314`, with direct allocation of typed masks in `c2c29179`.

### Which cases can use a fill?

NumPy's `generate_umath.py` selects `loops_autovec.dispatch.c.src` for Boolean and integer inputs.
The unsigned loops write false for `isnan` and `isinf`, true for `isfinite`. Signed and Boolean
loops delegate to their unsigned counterparts. No value in the input can affect the answer.

- [ExecuteClassification](../../src/NumSharp.Core/Backends/Default/Math/DefaultEngine.UnaryOp.cs)
  runs after the public functions have checked the requested dtype and text operands. It uses
  `IsNumPyIntegerKind` for the eight signed and unsigned widths, Boolean and Char (the uint16 proxy).
  Half, Single, Double, Decimal and Complex keep their numeric kernels.
- With no `out` or `where`, the engine allocates a typed Boolean mask and fills its storage once.
  Input order affects the output strides, so `Shape.UfuncOutputShape` resolves them before the fill.
  There is no input contiguity or size requirement. A zero-dimensional result goes through
  `PyArray_Return` to make the scalar read-only.
- [ExecuteUnaryUfuncInto](../../src/NumSharp.Core/Backends/Default/Math/DefaultEngine.UfuncOut.cs)
  still checks writeability, the mask, casting and broadcasting first. A C- or F-contiguous numeric
  `out` without `where` can use `fill` because it covers one window. That operation converts the
  constant once and respects the offset. Overlap with the input is safe because the fill reads no
  input values. Strided outputs and masked writes keep the iterator, and text destinations keep
  their own conversion rules. With a fresh `where` result, only selected slots have specified values.
- The first engine version lost time on 33-element calls. Creating the `NDArray<bool>` directly removes
  a second wrapper. No small-array cutoff was needed.

### NumPy verification

- [x] NumPy 2.4.2 and 2.5.4 produced identical references for 23,625 cases, including 15,750 on the
  ten integer and Boolean input types. Checks cover all 8-bit and 16-bit storage patterns, integer
  extrema, noncanonical Boolean bytes, NaNs and infinities as controls, scalar and empty arrays,
  offsets, strides in both directions, broadcasts, F order and permutations.
- [x] Checked dtype, shape, element strides, ownership, writeability, C/F flags, the SHA-256 of the
  logical result and the backing buffer for windowed writes. The replay checks supplied-output
  identity, broadcast expansion, overlapping windows, in-place operations, mask selection and all
  15 numeric destinations. Char uses uint16. Decimal uses exactly representable integers and a
  float64 comparison of the resulting values.
- [x] All 189,000 comparisons matched across eight guard-page runs. Each framework (.NET 8 and .NET 10)
  ran normally, with AVX2 disabled, with all hardware intrinsics disabled and with direct IL disabled.
  Release JIT disassembly showed `IArraySlice.Fill` for fresh masks and `FillWithScalar` for dense
  supplied outputs.
- [x] The earlier trivial loop could reuse nonstandard singleton-axis strides. On an F-allocated
  `(2, 1, 1)` array both contiguity flags are set. NumPy gives the fresh result C strides `(1, 1, 1)`
  even when the input has strides `(1, 2, 2)`. All 45 such discrepancies were corrected across the
  three functions and 15 numeric dtypes. With direct IL disabled for debugging, the old version
  raised 3,399 exceptions per framework. The new version also fills integer scalars and uses the
  iterator for noninteger inputs in this mode. No calls in the matrix raised an exception.
- [x] [IntegerPredicateTests](../../test/NumSharp.Tests/Logic/IntegerPredicateTests.cs) also checks
  rejection order, error messages and unchanged outputs after invalid calls. All 91 focused
  tests passed on each framework in all three hardware modes. The CI-filtered unit suite passed
  24,366 tests on .NET 8 and 24,372 on .NET 10, with nine skips per framework.
  `FuzzMatrix` passed 240 tests per framework and skipped only the nightly `RandomApiSoak`.
  Neither suite had a failure.

### Mask timings

One compute thread on the i9-13900K, .NET 10 Release and NumPy 2.5.4, pinned to logical CPUs 2 and 4.
Both C# builds checked the full result digest, shape, strides, dtype and supplied-output identity
against the Python fixtures **before** timing each row. A fresh result includes allocation and disposal.

The paired comparison alternated the builds in one process using separate assembly load contexts,
with 15 paired batches per row, then reversed the load order in a second process. Both loops warmed up,
paused for compilation and warmed again. The table shows microseconds per call at 1,048,576 contiguous
int32 elements. Gain divides the best baseline batch by the best optimized batch. The median is over
the 30 individual before/after ratios.

| Operation | Output | Before (µs) | After (µs) | Gain | Median | Wins |
|---|---|---:|---:|---:|---:|---:|
| `isnan` | Fresh | 175.56 | 16.16 | 10.87× | 11.88× | 30/30 |
| `isinf` | Fresh | 181.91 | 14.78 | 12.31× | 13.48× | 29/30 |
| `isfinite` | Fresh | 172.74 | 16.01 | 10.79× | 10.84× | 30/30 |
| `isnan` | Boolean `out` | 208.91 | 15.06 | 13.87× | 19.45× | 30/30 |
| `isinf` | Boolean `out` | 213.60 | 14.59 | 14.64× | 18.62× | 30/30 |
| `isfinite` | Boolean `out` | 200.36 | 14.34 | 13.97× | 14.30× | 30/30 |

All 132 fill cases improved by both best and median paired time. Here are the best-time gains for
each input dtype at the same size. The [CSV](integer-masks.csv) also covers other sizes, layouts,
all 15 numeric destinations for int32 inputs and the six iterator controls.

| Input | `isnan` | `isinf` | `isfinite` | `isnan` with `out` | `isinf` with `out` | `isfinite` with `out` |
|---|---:|---:|---:|---:|---:|---:|
| Boolean | 4.10× | 3.80× | 8.55× | 13.77× | 14.30× | 15.05× |
| SByte | 8.95× | 9.66× | 9.52× | 14.75× | 14.07× | 14.23× |
| Byte | 10.19× | 10.23× | 9.96× | 14.18× | 14.42× | 14.48× |
| Int16 | 10.31× | 11.04× | 10.66× | 14.98× | 14.09× | 13.92× |
| UInt16 | 10.08× | 10.34× | 11.29× | 14.62× | 14.18× | 14.12× |
| Char | 10.25× | 13.95× | 11.71× | 14.01× | 14.23× | 14.81× |
| Int32 | 10.87× | 12.31× | 10.79× | 13.87× | 14.64× | 13.97× |
| UInt32 | 11.14× | 11.80× | 10.90× | 13.87× | 14.51× | 15.10× |
| Int64 | 15.33× | 15.29× | 14.65× | 16.42× | 18.02× | 16.68× |
| UInt64 | 14.24× | 17.60× | 15.02× | 17.07× | 17.75× | 27.77× |

- At 33 elements the paired gains were 1.33–1.49×. The smallest win count was 16 of 30, so individual
  tiny calls varied. At 4,096 elements the three gains were 2.93–3.03×.
- The 42 non-Boolean destination cases gained 2.25–26.20×. The three Decimal rows used the paired
  harness only. It converted the result back to float64 outside the timer to check exact zeros and
  ones. NumPy has no matching decimal dtype.
- The six controls used `where` or a noncontiguous output and stayed on the iterator. Best-time
  ratios ranged from 0.96 to 1.06, with a median of 1.01. No speedup is claimed for these paths.

Two separate-process rounds reversed the order of the C# builds. All 129 fill cases with a NumPy
timing won in both rounds. Each C# process took the best of 11 batches per row after two warm-ups
and a pause for compilation. The table takes the best across rounds. It gives a second estimate of
the speedup for the same 1,048,576-element int32 inputs. Host load varied, so the exact multiplier
depends on the timing method. NPY/NS divides NumPy time by optimized NumSharp time.

| Fresh mask | Before (µs) | After (µs) | Gain | NumPy (µs) | NPY/NS |
|---|---:|---:|---:|---:|---:|
| `isnan` | 169.605 | 17.581 | 9.65× | 400.95 | 22.81 |
| `isinf` | 160.648 | 17.617 | 9.12× | 423.15 | 24.02 |
| `isfinite` | 170.726 | 17.837 | 9.57× | 414.10 | 23.22 |

In the CSV, `wins` counts separate-process wins out of two. `median_gain` divides the two median
times. `paired_median_gain` takes the median of the 30 ratios and `wins_of_30` counts those wins.
The `out-Boolean` rows use a supplied dense mask, `strided-out` uses every other destination byte
and `where` selects two of every three positions.

### Reproduce the mask timings

Use detached checkouts of `c1c145de` and `c2c29179`. Put the same
[C# probe](../../benchmark/nditer/probes/integer_masks_probe.cs) at the same path in both.
Run the [NumPy twin](../../benchmark/nditer/probes/numpy_twins.py) in the optimized checkout first.
It writes expected result digests, shapes and strides into the shared fixture directory.
Run the C# command in each checkout. Save all three output streams and pass them to
`numpy_twins.py join before.tsv after.tsv numpy.tsv`. The affinity below selects the measured host's two P-cores.

```powershell
$env:NS_PROBE_AFFINITY = "0x14"
$env:DOTNET_TC_CallCountingDelayMs = "0"
$env:OPENBLAS_NUM_THREADS = "1"
$fixtures = Join-Path $env:TEMP "numsharp-integer-masks"
python benchmark/nditer/probes/numpy_twins.py integer_masks $fixtures
dotnet run -c Release --no-cache benchmark/nditer/probes/integer_masks_probe.cs -- $fixtures
```

## Floating-point, complex and Decimal classification

**Integrated on 17 December 2026.** The [CSV](numeric-predicates.csv) initially compares `edcbc46b`
with `19a2cda1`. After rebasing on the broadcast-unary work at `857510a5`, the engine and tests
are in `eb992cdf` and the benchmark in `f6c01806`. The broadcast shortcut covers other operations.
All ten signature files were byte-identical after rebasing. Both updated builds on .NET 8 and
.NET 10 also passed the same 180 benchmark fixtures.

### How the predicates work

- [ExecuteClassification](../../src/NumSharp.Core/Backends/Default/Math/DefaultEngine.UnaryOp.cs)
  allocates the Boolean result directly in NumPy's output order. Decimal, like the integer types,
  has no NaN or infinity. Its masks are constant for any input layout.
- [The dense kernels](../../src/NumSharp.Core/Backends/Kernels/Direct/DirectILKernelGenerator.Unary.Classification.cs)
  implement NumPy's `HALF` and `CDOUBLE` classification rules in `numpy/_core/src/umath/loops.c.src`.
  Clearing the IEEE sign bit leaves an integer magnitude. It is less than the infinity encoding
  for finite values, equal for infinity, and greater for all NaNs, including signaling NaNs.
- On AVX2, each float16 step compares two vectors of 16 words and packs 32 Boolean bytes.
  Each complex128 step tests the real and imaginary parts of eight values. Both must be finite.
  Either can be NaN or infinite, so `complex(inf, nan)` satisfies both `isinf` and `isnan`.
  The last partial block uses the same comparisons one element at a time.
- Float32 and float64 already had vectorized value checks. A prototype replacing them gave mixed
  results, so both keep those kernels. The new dispatch reuses them for a compatible `out`.
- [The output path](../../src/NumSharp.Core/Backends/Default/Math/DefaultEngine.UfuncOut.cs)
  performs the existing validation before choosing a kernel. A constant can fill any dense numeric
  output, including a cast or an expanded shape. With value-dependent results, a dense linear write
  requires a Boolean destination, the same element count after broadcasting, a common C or F traversal
  order and disjoint byte ranges. Each base address includes its view offset. The iterator still handles
  masked writes, overlap, casts and incompatible layouts.

### Numeric predicate verification

- [x] NumPy 2.4.2 and 2.5.4 produced identical references for 27,387 cases across all 15 numeric types.
  The baseline and optimized code agreed with NumPy on result bytes, shapes, strides, dtype and flags,
  supplied-output identity and writes to the backing arrays. Char uses uint16. NumPy has no direct
  Decimal equivalent, so the replay uses integers exactly representable in float64 and Decimal.
- [x] All 273,870 comparisons passed on the optimized code. Each framework ran five times under
  guard pages with default hardware, AVX2 off, BMI2 requested off, all hardware intrinsics off and
  direct IL off. Runtime flags confirmed the portable packing path on .NET 8 with AVX2 on and BMI2 off.
  On this .NET 10 host the separate BMI2 switch left BMI2 enabled. Its AVX2-off run disabled both.
- [x] [NumericPredicateTests](../../test/NumSharp.Tests/Logic/NumericPredicateTests.cs) pins NumPy
  digests for all 65,536 float16 words and all 256 pairs of 16 selected double component encodings.
  It also checks tails ending at the last input and output elements, overlapped Boolean aliases,
  destination order and Decimal extremes. JIT disassembly confirmed the AVX2 loops and the existing
  Single and Double predicate kernels.
- [x] Text retains its own dispatch. The two NumPy versions agreed on 12 text controls. Both
  NumSharp runtimes matched the values and error messages. For `StringDType`, `isinf` and
  `isfinite` report NumSharp's `UFuncNoLoopError` subclass of `UFuncTypeError`. NumPy names
  `UFuncTypeError`. `isnan` still recognizes a NaN-like missing value on the appropriate descriptor.
- [x] All 102 focused tests passed in each of eight guard-page runs on the combined revision.
  A clean checkout initially skipped 18 extra OpenBLAS packaging tests. After staging the local
  Windows DLL verified against the repository's SHA-256 pin, the CI-filtered unit suite passed
  24,383 tests on .NET 8 and 24,389 on .NET 10, with nine skips per framework.
  `FuzzMatrix` passed 243 tests and skipped only the nightly `RandomApiSoak` per framework.
  Both suites finished with zero failures.

### Numeric predicate timings

The i9-13900K ran .NET 10 Release and NumPy 2.5.4 on logical CPUs 2 and 4, with one compute
thread. Every benchmark checked the full result digest, dtype, shape, strides and supplied-output
identity before timing. A fresh mask includes allocation and disposal. Supplied buffers were reused.

The 180 rows separate 129 cases using a new kernel or fill, 24 fresh Single and Double cases that
keep their existing SIMD value checks, and 27 controls using `where` or a reversed non-Decimal
input. The fresh Single and Double cases now allocate their typed result directly. Their million-element
timings were mixed, so there is no general speedup claim for them. The controls had a 1.01× median
best-time ratio across the first paired measurements.

1. **Paired measurements.** Two assembly load contexts in the same process alternated which version
   ran first. A second process reversed load order, giving 30 paired batches per row. Of the 129
   cases with new computation, 128 improved by best time and 126 by median time.
2. **Separate processes.** Two rounds reversed build order, each using the best of 11 C# batches
   after warm-up. Comparing minima gave 127 wins. Host load varied. For example, complex128
   `isnan` with an output buffer lost by this measure (0.85×) and won in the paired run (1.51×).
3. **Longer repeat.** To investigate the discrepancies, we repeated every 33-element and
   1,048,576-element flat and Boolean-output case plus every offset-output case. These 75 rows
   used longer warm-up, 40 paired batches and fixed batch sizes (20,000 small calls or five large
   calls). All 63 cases with new computation improved by both best and median time in this repeat.
   The slowest median gain was 1.18×. The other 66 cases with new computation improved by both
   measures in the original paired run. The CSV retains every measurement method.

**1,048,576 contiguous elements**, microseconds per call before → after from the longer repeat.
Speedup divides the best baseline time by the best optimized time. Ratios use unrounded times.

| Input | Output | `isnan` | `isinf` | `isfinite` |
|---|---|---:|---:|---:|
| float16 | Fresh | 343.70 → 72.48 (4.74×) | 232.86 → 66.58 (3.50×) | 231.70 → 68.72 (3.37×) |
| float16 | Boolean `out` | 343.94 → 61.80 (5.57×) | 341.38 → 61.06 (5.59×) | 443.48 → 68.90 (6.44×) |
| float32 | Fresh | 106.26 → 105.12 (1.01×) | 108.78 → 120.20 (0.90×) | 109.08 → 109.22 (1.00×) |
| float32 | Boolean `out` | 434.12 → 112.96 (3.84×) | 462.76 → 107.36 (4.31×) | 469.80 → 111.42 (4.22×) |
| float64 | Fresh | 211.22 → 202.40 (1.04×) | 236.34 → 234.22 (1.01×) | 194.08 → 191.62 (1.01×) |
| float64 | Boolean `out` | 601.26 → 194.52 (3.09×) | 728.58 → 198.16 (3.68×) | 362.86 → 199.64 (1.82×) |
| complex128 | Fresh | 1711.68 → 1030.10 (1.66×) | 2094.20 → 1062.44 (1.97×) | 1863.28 → 1185.30 (1.57×) |
| complex128 | Boolean `out` | 1686.66 → 1320.04 (1.28×) | 2196.36 → 1402.62 (1.57×) | 2319.98 → 942.94 (2.46×) |
| Decimal | Fresh | 1059.74 → 14.74 (71.90×) | 966.32 → 15.90 (60.77×) | 997.92 → 15.46 (64.55×) |
| Decimal | Boolean `out` | 699.98 → 15.04 (46.54×) | 1065.88 → 15.02 (70.96×) | 1208.12 → 14.94 (80.86×) |

The following ratios use the separate-process runs, where the same fixtures were timed on NumPy 2.5.4.
NPY/NS divides the fastest NumPy batch by the fastest optimized NumSharp batch. Higher is better.
Decimal is absent because NumPy has no equivalent fixed-width decimal dtype.

| Input | Output | `isnan` NPY/NS | `isinf` NPY/NS | `isfinite` NPY/NS |
|---|---|---:|---:|---:|
| float16 | Fresh | 13.99 | 10.35 | 13.02 |
| float16 | Boolean `out` | 16.60 | 9.00 | 7.36 |
| float32 | Fresh | 2.60 | 4.08 | 2.73 |
| float32 | Boolean `out` | 0.78 | 0.97 | 0.78 |
| float64 | Fresh | 9.30 | 7.60 | 2.26 |
| float64 | Boolean `out` | 0.81 | 1.08 | 0.45 |
| complex128 | Fresh | 5.34 | 1.88 | 1.76 |
| complex128 | Boolean `out` | 1.09 | 3.43 | 2.35 |

The CSV uses `baseline_us`, `optimized_us`, `numpy_us` and `gain` for separate-process minima,
`paired_*` for the original paired comparison and `long_*` for the longer repeat. `median_gain` is
the ratio of the separate process medians. Each paired median is the median of individual batch
ratios. The three win counts are out of two, 30 and 40 respectively. Blank cells indicate a
measurement that does not apply to that row.

### Verification against the final journey5 parent

After rebasing, we repeated 30 paired batches per row on `857510a5` and `f6c01806`, reversing
the assembly load order after 15 batches. We checked all three predicates on all five input
types, with fresh masks and Boolean `out`, at 4,096 and 1,048,576 elements. All 48 cases using
a new kernel or fill improved by both best and median time. The median best-time gain across
those cases was 4.66× at 4,096 elements and 3.32× at 1,048,576. The other 12 rows use the
existing float32 and float64 value kernels. The CSV's `combined_*` columns hold this repeat.

Best-time gains at 1,048,576 elements are shown below. The first three columns are fresh masks.

| Input | `isnan` | `isinf` | `isfinite` | `isnan` with `out` | `isinf` with `out` | `isfinite` with `out` |
|---|---:|---:|---:|---:|---:|---:|
| float16 | 3.13× | 3.54× | 3.27× | 5.33× | 5.99× | 4.81× |
| float32 | 0.93× | 1.05× | 0.97× | 4.23× | 2.82× | 3.37× |
| float64 | 1.01× | 1.00× | 1.00× | 3.10× | 2.59× | 2.01× |
| complex128 | 1.19× | 1.33× | 1.30× | 1.59× | 1.31× | 1.61× |
| Decimal | 60.62× | 63.83× | 34.12× | 72.28× | 63.90× | 55.49× |

### Reproduce the numeric predicate comparison

Use detached checkouts of `857510a5` and `f6c01806`. Copy the
[C# probe](../../benchmark/nditer/probes/numeric_predicates_probe.cs) to the same path on the baseline.
Run the [NumPy twin](../../benchmark/nditer/probes/numpy_twins.py) once from the newer checkout.
Then run the C# command on both builds. The affinity below selects the measured machine's two P-cores.
Save the three output streams and use `numpy_twins.py join before.tsv after.tsv numpy.tsv`.

```powershell
$env:NS_PROBE_AFFINITY = "0x14"
$env:DOTNET_TC_CallCountingDelayMs = "0"
$env:OPENBLAS_NUM_THREADS = "1"
$fixtures = Join-Path $env:TEMP "numsharp-numeric-predicates"
python benchmark/nditer/probes/numpy_twins.py numeric_predicates $fixtures
dotnet run -c Release --no-cache benchmark/nditer/probes/numeric_predicates_probe.cs -- $fixtures
```
