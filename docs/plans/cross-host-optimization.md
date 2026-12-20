# Implementing the fifteen DefaultEngine priorities

See the [journey5 remeasurement after the arctan2 changes](journey5-refresh-15.md) for updated priorities and the next implementation results.

**Status** · Verified on both hosts and integrated locally into `journey5`.

The [fresh journey5 screen](cross-host-groups-15.md) ranked 52 families. This follow-up tests changes in each of its fifteen priorities. It compares the managed DefaultEngine in `5c264e9b` with `b0aaf311`, the final engine revision in this series. Both run against the same NumPy inputs. The group table measures the changed code paths and their controls. The separate large-case replay shows what happened to the original bottlenecks.

[Timings by case](cross-host-optimization-timings.csv) · [Group metrics](cross-host-optimization-groups.csv) · [Parity totals](cross-host-optimization-parity.csv) · [Oracle verdicts](cross-host-optimization-oracle.csv) · [Exceptions](cross-host-optimization-exceptions.csv) · [Corrected NaN bits](cross-host-optimization-log.csv) · [Reproduction](../../benchmark/layout/groups/README.md#replay-the-fifteen-group-optimizations)

All 15 groups improved in both timing orders on both runtimes and hosts. On the original large workloads, four cases gained more than 5% on both hosts. Those were `exp2`, `cbrt`, `arange` and `fftfreq`. The other eleven stayed within 5% of baseline. Dense float64 `arctan2` was the largest measured gap by time on worker2 in this run. The [follow-up](dense-atan2.md) reduced its 10M time by 2.88–2.89×.

## Implementation status by group

**Old/new** divides the earlier NumSharp time by the new time. Higher is better. The local machine runs Windows 11. Each cell below summarizes the targeted cases, including unchanged controls. For each operation take the geometric mean of its case ratios, then give each operation equal weight within its family. This prevents an operation with many dtype or layout cases from dominating the score. These warm results depend on the mix of dtypes and layouts.

| Rank | Group | Cases | Local .NET 8 | Local .NET 10 | Worker2 .NET 8 | Worker2 .NET 10 | Verified scope |
|---:|---|---:|---:|---:|---:|---:|---|
| 1 | Inverse trig | 220 | 2.84× | 2.85× | 2.29× | 2.57× | Small integer coordinate pairs and strided unary functions |
| 2 | Hyperbolic | 78 | 1.72× | 1.65× | 1.63× | 1.71× | Half and bounded integer views |
| 3 | Exponential | 154 | 1.86× | 1.87× | 1.77× | 1.84× | Double exp2 and strided lookups |
| 4 | Inverse hyperbolic | 78 | 1.93× | 1.89× | 1.65× | 1.74× | Half and bounded integer views |
| 5 | Logarithms | 104 | 1.73× | 1.67× | 1.58× | 1.65× | Half and bounded integer views, including corrected log signs |
| 6 | Complex FFT | 81 | 1.11× | 1.12× | 1.08× | 1.09× | Pack real samples into complex lanes during input copy |
| 7 | Real FFT | 63 | 1.04× | 1.05× | 1.05× | 1.06× | Promote a repeated real signal once while packing |
| 8 | Circular trig | 86 | 2.07× | 1.97× | 1.89× | 2.01× | Half and bounded integer views |
| 9 | Tensor products | 205 | 1.28× | 1.28× | 1.27× | 1.25× | Transposed vector products, Half products and dense double rows |
| 10 | Powers and roots | 175 | 16.80× | 16.10× | 9.24× | 9.77× | Promoted cbrt and repeated work |
| 11 | Partition | 64 | 6.32× | 6.34× | 6.17× | 6.35× | Partition identical lines once, including indices |
| 12 | Ranges and grids | 38 | 1.94× | 1.97× | 2.03× | 2.23× | Modular and floating arange fills |
| 13 | Unique | 64 | 32.56× | 33.28× | 32.78× | 32.22× | Values-only unique on repeated inputs |
| 14 | Sort | 64 | 10.34× | 10.38× | 11.44× | 10.84× | Sort identical lines once, including indices |
| 15 | FFT frequencies | 8 | 6.65× | 6.33× | 6.31× | 5.97× | Write both frequency ranges directly into their final buffer |

The primary population has 65 isolated cases and 1,425 further cases. Of those, 1,482 qualify on both machines and runtimes. The eight excluded rows compare Decimal cbrt to a float64 proxy, which does not satisfy the numeric gate. The additional 71 cases per host and runtime are isolated repeats of previously noisy or slow paths. They are labelled `again` and kept out of the group means.

The largest ratios come from zero-stride inputs and small integer domains. A row broadcast hundreds of times allows one sort or partition to serve every row. For values-only unique some of that repeated input never needs to be materialized. The FFT gains are smaller since the transform itself is unchanged. The ranges group measures arange. The unique group adds plain unique alongside unique_values. See the members column for the precise coverage.

## Before and after

The times below are microseconds per call on .NET 10. The CSV also gives .NET 8, NumPy time, old and new NPY/NS, each traversal order, the median-based gain, allocations and the number of retained rounds. **NPY/NS** is NumPy time divided by NumSharp time. A value below one still favors NumPy.

| Case | Windows before → after | Gain | NPY/NS | Worker2 before → after | Gain | NPY/NS |
|---|---:|---:|---:|---:|---:|---:|
| arctan2 · int32 step | 427.07 → 23.14 | 18.45× | 16.63× | 869.81 → 55.36 | 15.71× | 3.13× |
| cosh · int32 step | 44.06 → 3.48 | 12.67× | 12.01× | 79.60 → 6.97 | 11.42× | 2.90× |
| exp2 · float64 10M | 85,980.60 → 29,272.50 | 2.94× | 0.87× | 216,611.17 → 90,897.96 | 2.38× | 0.27× |
| arccosh · int32 step | 102.49 → 3.45 | 29.67× | 29.45× | 123.00 → 6.95 | 17.69× | 14.89× |
| log10 · int32 step | 91.13 → 3.45 | 26.43× | 26.10× | 158.24 → 6.96 | 22.74× | 12.98× |
| fft · int32 F | 915.75 → 722.29 | 1.27× | 1.45× | 2,062.84 → 1,779.28 | 1.16× | 0.49× |
| rfft · int32 row | 24.77 → 12.95 | 1.91× | 45.06× | 85.77 → 31.03 | 2.76× | 14.41× |
| sin · int32 step | 59.73 → 3.46 | 17.28× | 17.04× | 175.75 → 6.96 | 25.24× | 25.20× |
| vecmat · float32 transpose | 17.20 → 3.14 | 5.48× | 0.53× | 36.33 → 7.32 | 4.96× | 0.50× |
| cbrt · int32 10M | 110,967.70 → 13,025.10 | 8.52× | 8.65× | 230,321.97 → 39,769.60 | 5.79× | 0.94× |
| partition · int32 row | 153.86 → 7.17 | 21.45× | 21.51× | 336.32 → 14.31 | 23.50× | 25.48× |
| arange · float64 10M | 11,898.50 → 4,449.35 | 2.67× | 2.70× | 42,193.28 → 8,284.91 | 5.09× | 2.13× |
| unique · int32 row | 154.64 → 1.83 | 84.65× | 139.62× | 426.16 → 4.95 | 86.01× | 362.45× |
| sort · int32 row | 143.30 → 6.97 | 20.57× | 26.34× | 388.00 → 14.60 | 26.57× | 24.90× |
| fftfreq · 100K | 80.47 → 9.45 | 8.52× | 54.42× | 216.52 → 37.32 | 5.80× | 4.82× |

The stepped unary inputs have 33 × 257 elements. The stepped arctan2 input has 129 × 257. Transposed vecmat uses a 128 × 257 matrix. The FFTs use 128 × 768 and the broadcast ordering examples use 389 × 257. The input views are created before timing. Integer lookup cases use small values unless the profile explicitly requests the full domain or a miss.

## Original large workloads

One control per priority, chosen before the follow-up from the [worker2 absolute loss column](cross-host-15-gaps.csv). Both hosts reran the original .NET 10 benchmark declarations with the same inputs. The previous and current engines had to return identical result hashes and metadata. The original harness accepts either matching NumPy bytes or a matching dtype, shape and aggregate checksum. That weaker aggregate check is identified as `close` in the [large workload CSV](cross-host-optimization-large.csv). In particular it cannot validate sort or partition index order. The layout study separately checks permutations, selected pivots and boundaries. These controls do not enter the targeted group means.

The discovery tier is 10M. Actual input sizes differ by operation. Times in this table are **milliseconds** per call.

| Workload | Windows before → after | Gain | Worker2 before → after | Gain | Worker2 NumPy | NPY/NS |
|---|---:|---:|---:|---:|---:|---:|
| np.arctan2 · float64 · 10M | 149.731 → 148.882 | 1.01× | 347.984 → 348.677 | 1.00× | 51.521 | 0.15× |
| np.sinh · float64 · 10M | 70.907 → 70.408 | 1.01× | 241.649 → 242.151 | 1.00× | 36.570 | 0.15× |
| np.exp2 · float64 · 10M | 86.114 → 29.652 | 2.90× | 210.791 → 91.100 | 2.31× | 25.411 | 0.28× |
| np.atanh · float64 · 10M | 89.940 → 87.799 | 1.02× | 298.077 → 297.614 | 1.00× | 42.109 | 0.14× |
| np.log10 · float64 · 10M | 32.348 → 32.060 | 1.01× | 141.210 → 140.543 | 1.00× | 32.176 | 0.23× |
| np.fft.fftn · int32 · 1000x1000 | 20.039 → 19.978 | 1.00× | 45.089 → 43.358 | 1.04× | 18.175 | 0.42× |
| np.fft.rfft2 · int32 · 1000x1000 | 8.101 → 8.347 | 0.97× | 21.380 → 21.636 | 0.99× | 8.760 | 0.40× |
| np.tan · float64 · 10M | 93.061 → 93.057 | 1.00× | 262.546 → 262.544 | 1.00× | 42.471 | 0.16× |
| np.matmul · float64 · 384x384 | 2.569 → 2.617 | 0.98× | 3.159 → 3.169 | 1.00× | 2.003 | 0.63× |
| np.cbrt · int32 · 10M | 111.294 → 12.904 | 8.62× | 234.865 → 40.247 | 5.84× | 38.185 | 0.95× |
| np.argpartition · int64 · 1M | 2.428 → 2.444 | 0.99× | 5.659 → 5.573 | 1.02× | 3.121 | 0.56× |
| np.arange · float64 · 10M tier | 12.281 → 4.481 | 2.74× | 42.689 → 8.147 | 5.24× | 16.709 | 2.05× |
| np.unique_values · float64 · 1M | 11.444 → 11.673 | 0.98× | 25.806 → 25.711 | 1.00× | 15.706 | 0.61× |
| np.argsort · int64 · 10M | 196.972 → 205.944 | 0.96× | 534.458 → 539.368 | 0.99× | 422.980 | 0.78× |
| np.fft.fftfreq · float64 output · 1M | 1.154 → 0.159 | 7.25× | 2.470 → 0.378 | 6.53× | 2.157 | 5.70× |

For the frequency case the discovery label carries the suite's input dtype. The benchmark generates 1M bins at this tier. The frequency bins themselves are float64. The tier and the actual input shape are kept separately in the CSV. Both orders use seven measurements after pilot and calibration. Worker2 monitor failures and JIT activity invalidate whole rounds.

## Controls and decisions

- **Double exp2.** On fresh AVX2 and FMA outputs, reduce by multiples of 1/128, apply a short polynomial and reconstruct the exponent. Use the scalar Pow result for uncertain rounding, exceptional inputs and the scalar remainder. A first block dominated by exceptions can decline the whole operation. Restrict that choice to the first tile of the first row. Letting later rows restart the full array cost 7–8% on near-zero strided inputs on worker2. Masked and supplied outputs keep the existing path.
- **Lookup tables.** Read the original strides and offset for rank-one and rank-two views. Check table bounds before every access, including each internal lane after sampling the endpoints. A miss hands the fresh destination back to the general iterator. A final-position miss used to waste the prefix. The tables are warmed for throughput, so their construction cost is outside the ratios.
- **Vector products.** Accumulate in increasing depth, preserve fused full vectors and scalar remainders, and use the previous path for ambiguous NaN payloads. A follow-up keeps four depths in registers for contiguous double rows after the first pass exposed smaller dense regressions. Half uses float32 accumulation. Complex, Decimal and Boolean controls preserve their earlier semantics.
- **Ordering.** Use the existing one-line kernels for repeated rows or columns. Keep the value copy's K order and the index result's C order. Unique does not remove repetitions from inverse, index or count outputs. Where NaN multiplicity, signed zeros or Decimal scale can affect which representation survives, use the existing algorithm.
- **Ranges.** Vectorize modular integer progressions and the floating indices, preserving separate multiply and add. Unit-step double ranges can start at the aligned base. Large native 64-bit ranges reuse the existing bounded single fill slot when enabled. The slot is shared with other fills. Measurements include result disposal and warm reuse. They do not establish a cold allocation gain.
- **FFT.** Keep the previous UInt64 conversion after full-width .NET 8 cases exposed different rounding. Leave general real FFTs on their original route after the dense pilot lost time. A repeated real signal can still avoid the whole-array conversion. Keep the existing path for supplied outputs.

### Isolated controls

These repeats are in addition to the primary population. The near-zero exp2 inputs are uniformly distributed within one double epsilon of zero. The UInt64 FFT case deliberately uses all 64 bits. Each cell shows old/new.

| Workload | Local .NET 8 | Local .NET 10 | Worker2 .NET 8 | Worker2 .NET 10 |
|---|---:|---:|---:|---:|
| exp2, nonfinite values and boundaries | 1.00× | 1.00× | 1.00× | 1.00× |
| exp2, subnormal results | 1.01× | 1.07× | 1.00× | 1.00× |
| exp2, near-zero offset | 2.88× | 2.93× | 2.35× | 2.38× |
| exp2, near-zero step | 2.84× | 2.89× | 2.30× | 2.44× |
| exp2, near-zero reverse | 2.90× | 2.92× | 2.34× | 2.44× |
| exp2, last int16 lookup miss | 0.99× | 1.00× | 0.99× | 0.99× |
| vecmat, dense float64 128 × 128 | 1.23× | 1.51× | 1.32× | 1.46× |
| vecmat, dense float64 256 × 127 | 1.02× | 1.18× | 1.32× | 1.35× |
| rfft, dense int32 | 0.99× | 1.00× | 1.01× | 1.00× |
| fft, full-width UInt64 broadcast | 0.99× | 1.00× | 1.01× | 1.02× |
| argpartition, transposed float64 | 0.95× | 1.00× | 1.01× | 1.01× |

### Broadcast-column follow-up

A separate comparison isolates work added after `561a0812`. The prior build paid for redundant work when each column was a copy of its neighbor. Numeric sorting can reproduce the original values when every line is constant. It now reads a contiguous set of representatives directly, respecting any offset. Matrix-vector products keep repeated floating-point columns in registers. The FFT copy can fill a lane from one converted real sample. The [column results](cross-host-optimization-columns.csv) include 87 checks against the original baseline and 19 direct comparisons with the first implementation per runtime on each host. Of the 87 cases, 85 were timed. The two exceptions were float16 and float32 FFT output types.

| Workload | Baseline | Local .NET 8 | Local .NET 10 | Worker2 .NET 8 | Worker2 .NET 10 |
|---|---|---:|---:|---:|---:|
| matvec · float32 · 128 × 257 | `5c264e9b` | 1.09× | 1.15× | 1.06× | 1.07× |
| matvec · float32 · 128 × 257 | `561a0812` | 1.10× | 1.14× | 1.06× | 1.07× |
| fft · int32 · 128 × 768 | `5c264e9b` | 1.09× | 1.08× | 1.09× | 1.09× |
| fft · int32 · 128 × 768 | `561a0812` | 1.16× | 1.04× | 1.15× | 1.04× |
| sort · float64 · 389 × 257 | `5c264e9b` | 2.12× | 2.06× | 2.45× | 2.40× |
| sort · float64 · 389 × 257 | `561a0812` | 2.04× | 2.07× | 2.49× | 2.45× |
| sort · int8 · 33 × 257 | `5c264e9b` | 1.69× | 1.72× | 1.57× | 1.53× |
| sort · uint8 · 33 × 257 | `5c264e9b` | 1.64× | 1.70× | 1.58× | 1.54× |

### Slower controls

For the [extended retests](cross-host-optimization-controls.csv), flag a case when both order-specific gains fall below 0.95× and both median gains fall below 0.98×. Take the union of flagged IDs across the two runtimes on each machine, then run each ID on its own for 15 rounds per order, with a 22 ms target. Retain the original values in the main table to avoid choosing the better of the two measurements.

Of 28 extended host/runtime checks, 3 still met the same criterion in isolation.

| Host | Runtime | ID | Operation | Input | Before µs | After µs | Gain |
|---|---:|---:|---|---|---:|---:|---:|
| windows | 10 | 8668 | matvec | float64 offset 128x257 | 3.319 | 3.744 | 0.89× |
| windows | 10 | 8672 | matvec | float64 readonly 128x257 | 3.108 | 3.493 | 0.89× |
| windows | 10 | 8674 | matvec | float64 unaligned 128x257 | 3.521 | 3.890 | 0.91× |

Three [fresh process pairs across all 13 layouts](cross-host-optimization-neighbors.csv) did not reproduce a consistent loss on those three Windows .NET 10 cases. The median of the three paired speedups was 1.05× for offset, 1.00× for read-only and 1.02× for unaligned. The original slow readings remain in the table and deserve monitoring. The broadcast-row float32 vecmat control also returned to 1.00× on the longer retest.

## Correctness gates

The per-case comparison checks input identity, output bytes, shape, dtype, strides, flags and reported errors where available. Guard pages are enabled for the full correctness sweep. Char uses uint16 as its NumPy proxy. Decimal uses float64 for numerical comparisons and the raw Decimal digest for before/after comparisons.

| Host | Runtime | Checks | Unchanged | Corrected | Exact vs NumPy | Order | ULP | Tolerance | Both raise | Other |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| windows | 8 | 13,279 | 13,279 | 0 | 11,557 | 992 | 200 | 200 | 65 | 265 |
| worker2 | 8 | 13,279 | 13,258 | 21 | 8,625 | 992 | 2,131 | 1,195 | 65 | 271 |
| windows | 10 | 13,279 | 13,279 | 0 | 11,558 | 992 | 200 | 199 | 65 | 265 |
| worker2 | 10 | 13,279 | 13,279 | 0 | 8,637 | 992 | 2,119 | 1,195 | 65 | 271 |

- **The sole deliberate byte change** corrects 21 worker2 .NET 8 cases. Negative Half log inputs, including promoted signed bytes, now produce NumPy's 0xfe00 instead of 0x7e00. Every affected case became byte-exact. Replacing that sign alone in the NumPy reference reconstructed all 21 old digests. Unit checks reproduced the old failure on the baseline, including with intrinsics disabled. The new oracle covers all 65,536 Half encodings and 256 signed bytes.
- **The final double exp2 kernel** matched Math.Pow on 83,886,080 inputs per host and runtime, including arbitrary double encodings and rounding boundaries. This is empirical coverage on these libm implementations. It cannot establish equivalence for all possible inputs or guarantee that scalar Pow itself matches NumPy bit for bit.
- **The NumPy comparison** separates exact bytes from equally valid permutations, elementwise differences within four ULPs and accumulated-operation tolerances. The “Both raise” column records when both engines throw. They do not prove identical error text. Other rows include pre-existing output dtype differences, notably float16 and float32 FFTs returning complex128, Decimal proxy limits, and special-value comparisons including NaN ordering and zero signs. They remain visible in the exceptions file. No failed numerical pair contributes to the speedup table.
- **CI-filtered Windows unit tests** passed 24,629 on .NET 8 and 24,635 on .NET 10 with nine skipped per runtime. The full Windows FuzzMatrix passed 282/282 per runtime. Worker2 passed 248 with 34 platform skips in each of ten runtime and CPU configurations. Every existing oracle verdict matched the previous ledger. All three new oracle tests passed. Each guarded run passed 162 focused unit tests and six focused oracle tests. Windows covered default, AVX disabled and intrinsics disabled. Worker2 also exercised AVX-512 disabled and preferred vector width 512. A preferred width is a runtime setting. A run with that setting does not prove use of a particular instruction set.
- **Both primary comparisons** use the journey5 oracle's NumPy 2.5.4. The secondary Windows replay against 2.4.2 also qualified 1,482 of 1,490 primary cases per runtime.

## Measurement protocol

Windows 11 used an i9-13900K and .NET 8.0.34 / 10.0.1. Worker2 used the Xeon Platinum 8269CY in Linux CT 905 and .NET 8.0.34 / 10.0.15. Both used managed DefaultEngine without an optional BLAS backend. The study froze both Release builds and verified that the GroupProbe assembly was identical within each framework. The C# and NumPy processes shared their affinity mask, with two logical CPUs on Windows and one reserved CPU per Linux lane. The runtime worker count and BLAS thread count were set to one. ReadyToRun and tiered compilation were disabled.

Each case validated both builds against the same input before timing. Calibration ran before the recorded samples. The runner rotated the order of baseline, candidate and NumPy, then repeated the case in a fresh process with the opposite order and a different CPU set. The isolated sets use nine rounds per order at a target of 10 ms per side. The wider sweep uses seven rounds per order at 4 ms. Worker2 had to pass a quiet-host check. A monitor flag on any side discarded the whole paired round. At least three usable rounds had to survive in each direction. The main metric divides the best old time by the best new time across both orders. Fifteen worker2 .NET 8 case passes had too few clean rounds. Fresh passes replaced only those measurements. Both individual directions and the ratio of medians show sensitivity to that choice.

The local evidence archive at `outputs/cross-host-optimization/journey5-b0aaf311.zip` in the journey5 worktree contains the exact DLLs, per-case input and output hashes, time samples, interference judgments, raw oracle logs, TRX files and a SHA-256 manifest. The CSVs and reproduction entry points are tracked in git.

## Remaining work

1. The [dense float64 arctan2 follow-up](dense-atan2.md) brought worker2 to roughly 120 ms for 10M pairs. NumPy still takes about 51 ms. A further pass should separate allocation, vector math and scalar repairs before choosing another optimization.
2. Measure cold table construction and simultaneous large live outputs before applying warm throughput ratios to latency-sensitive workloads. Recheck the larger hyperbolic and logarithmic inputs outside the bounded domains.
3. Investigate the remaining NumPy exceptions, including FFT precision types and the special-value ordering checks. Keep those comparisons outside performance claims until resolved.
4. Run the complete 52-family discovery screen again when reprioritizing. The targeted suite deliberately samples expensive views and boundary cases more heavily.
