# DefaultEngine on two hosts · fifteen priorities

See the [journey5 remeasurement after the arctan2 changes](journey5-refresh-15.md) for updated priorities and the next implementation results.

**Measured December 20, 2026 on `journey5` at `7483cd8b`.** The .NET 10 discovery sweep ranked 52 groups. **Ten were slower than NumPy on the joint score, 15 on worker2 and none on Windows.** No group was slower overall on both machines. Those results can coexist with expensive calls on either machine.

The priorities below include all ten joint deficits and five groups with more localized losses. All timings are new. For the direct comparison with the [earlier study](cross-host-groups.md) we reran its `5cb0b121` engine alongside the current engine. No production kernel changed in this study.

[Group scores](cross-host-15-groups.csv) · [Canonical members](cross-host-15-members.csv) · [Full screen](cross-host-15-screen.csv) · [Reproduction](../../benchmark/layout/groups/README.md#fifteen-group-survey)

The [implementation report](cross-host-optimization.md) tracks subsequent kernel changes, controls and verification.

## What to work on first

1. **Start with double-precision `exp2` for a change that helps both machines.** At the 10M tier the follow-up took 141.10 ms in NumSharp versus 42.28 ms in NumPy on Windows, and 216.96 ms versus 22.91 ms on worker2. Those are 3.34× and 9.47× gaps even though Windows wins for the exponential family overall.
2. **For worker2, prioritize double-precision `arctan2` by time lost.** NumSharp took 348.83 ms versus NumPy's 50.49 ms, an extra 298.34 ms per 10M call. The Windows repeat took 221.53 ms versus 226.29 ms. Target the slow host while protecting the faster path.
3. **For views, inspect `vecmat` on transposed float32 matrices.** NumPy was 10.38× faster on Windows and 9.61× faster on worker2 in the .NET 10 confirmation. In the other contraction direction the earlier Fortran `matvec` improvement still measures 11.32× and 12.64× respectively.

## Fifteen priorities

NPY/NS is NumPy time divided by NumSharp time. Higher is better for NumSharp. The **local**, **worker2** and **joint** columns preserve eligible wins. **Capped** replaces each win above 1 with 1 before averaging. This prevents a very fast dtype from offsetting a slow one in another part of the same group. Use it to rank priorities and use the uncapped columns for speed comparisons. Only families with slow cases in at least two distinct operations qualify for this list.

| # | Family | Members | Cases | Local | Worker2 | Joint | Capped | Median rank | No ceiling rank |
|---:|---|---:|---:|---:|---|---:|---:|---:|---:|
| 1 | Inverse trig | 4 | 37 | 1.602× | 0.299× | 0.692× | 0.511× | 1 | 1 |
| 2 | Hyperbolic | 3 | 26 | 1.626× | 0.289× | 0.685× | 0.514× | 2 | 2 |
| 3 | Exponential | 3 | 26 | 1.519× | 0.334× | 0.712× | 0.525× | 3 | 3 |
| 4 | Inverse hyperbolic | 3 | 50 | 1.484× | 0.325× | 0.695× | 0.540× | 4 | 4 |
| 5 | Logarithms | 4 | 34 | 1.578× | 0.386× | 0.781× | 0.596× | 5 | 6 |
| 6 | Complex FFT | 5 | 33 | 1.101× | 0.510× | 0.749× | 0.677× | 6 | 5 |
| 7 | Real FFT | 6 | 28 | 1.167× | 0.599× | 0.836× | 0.711× | 7 | 7 |
| 8 | Circular trig | 3 | 24 | 1.498× | 0.655× | 0.991× | 0.734× | 9 | 12 |
| 9 | Tensor products | 7 | 54 | 1.052× | 0.870× | 0.957× | 0.740× | 8 | 8 |
| 10 | Powers and roots | 5 | 65 | 1.727× | 0.800× | 1.175× | 0.744× | 10 | 10 |
| 11 | Partition | 2 | 36 | 1.210× | 0.726× | 0.937× | 0.764× | 11 | 9 |
| 12 | Ranges and grids | 4 | 28 | 2.115× | 0.819× | 1.316× | 0.796× | 12 | 11 |
| 13 | Unique | 2 | 12 | 1.609× | 1.172× | 1.373× | 0.851× | 13 | 13 |
| 14 | Sort | 4 | 58 | 1.557× | 1.031× | 1.267× | 0.851× | 14 | 14 |
| 15 | FFT frequencies | 2 | 12 | 1.614× | 0.825× | 1.154× | 0.873× | 15 | 15 |

The membership of the fifteen is unchanged under either sensitivity check. The order of the leading two, and the order of Unique and Sort, are too close to drive an implementation decision. The ceiling matters to the **magnitude** of whole-family scores, especially when the fastest dtype is float16. The [dtype table](cross-host-15-dtypes.csv) separates these workloads.

### Whole-family scores

Each pair of columns is sorted independently by the full score. On worker2, **Stack and join** and **Arithmetic** also trail NumPy. The top fifteen priority groups are the same under median timings and when including the unusually large wins above 20×. Close scores should be treated as ties.

| # | Family | Joint | Windows | Local | Worker2 | Remote |
|---:|---|---:|---|---:|---|---:|
| 1 | Hyperbolic | 0.685× | Tensor products | 1.052× | Hyperbolic | 0.289× |
| 2 | Inverse trig | 0.692× | Complex FFT | 1.101× | Inverse trig | 0.299× |
| 3 | Inverse hyperbolic | 0.695× | Real FFT | 1.167× | Inverse hyperbolic | 0.325× |
| 4 | Exponential | 0.712× | Partition | 1.210× | Exponential | 0.334× |
| 5 | Complex FFT | 0.749× | Comparison | 1.248× | Logarithms | 0.386× |
| 6 | Logarithms | 0.781× | Bins and search | 1.281× | Complex FFT | 0.510× |
| 7 | Real FFT | 0.836× | Diagonal | 1.295× | Real FFT | 0.599× |
| 8 | Partition | 0.937× | Elementwise extrema | 1.400× | Circular trig | 0.655× |
| 9 | Tensor products | 0.957× | Inverse hyperbolic | 1.484× | Partition | 0.726× |
| 10 | Circular trig | 0.991× | Circular trig | 1.498× | Powers and roots | 0.800× |
| 11 | FFT frequencies | 1.154× | Exponential | 1.519× | Ranges and grids | 0.819× |
| 12 | Comparison | 1.156× | Sort | 1.557× | FFT frequencies | 0.825× |
| 13 | Powers and roots | 1.175× | Logarithms | 1.578× | Tensor products | 0.870× |
| 14 | Elementwise extrema | 1.190× | Inverse trig | 1.602× | Stack and join | 0.945× |
| 15 | Bins and search | 1.209× | Extrema | 1.607× | Arithmetic | 0.978× |

## Time lost per call

[The largest absolute and relative gaps](cross-host-15-gaps.csv) are calculated separately for every group. The following table replays the largest absolute loss found on each host in the initial screen. A negative value means NumSharp was faster on the follow-up. Sizes denote benchmark tiers. Some workloads use smaller or rectangular shapes at a given tier.

| Family | Windows | Extra ms | Worker2 | Extra ms |
|---|---|---:|---|---:|
| Inverse trig | arccos float64 10M | -0.551 † | arctan2 float64 10M | 298.339 |
| Hyperbolic | sinh float64 10M | 3.212 † | sinh float64 10M | 206.508 |
| Exponential | exp2 float64 10M | 98.814 | exp2 float64 10M | 194.047 |
| Inverse hyperbolic | arccosh float64 10M | -7.874 † | arctanh float64 10M | 258.365 |
| Logarithms | log10 float64 10M | -0.839 † | log10 float64 10M | 111.397 |
| Complex FFT | fft2 complex128 100K | 1.317 | fftn int32 10M | 26.365 |
| Real FFT | rfftn float64 100K | 0.566 | rfft2 int32 10M | 13.167 |
| Circular trig | tan float64 10M | -7.745 † | tan float64 10M | 222.188 |
| Tensor products | matmul float64 100K | 1.166 | matmul float64 10M | 1.121 |
| Powers and roots | reciprocal float16 10M | 9.379 | cbrt int32 10M | 200.942 |
| Partition | partition int32 10M | 0.432 | argpartition int64 10M | 2.073 |
| Ranges and grids | meshgrid int32 100K | -0.030 † | arange float64 10M | 25.717 |
| Unique | unique_counts int32 10M | 1.464 | unique_values float64 10M | 8.774 |
| Sort | sort float32 10M | 0.868 | argsort float64 10M | 14.965 |
| FFT frequencies | rfftfreq float64 100K | 0.005 | fftfreq int32 10M | 0.232 † |
| Stack and join | r_ int32 10M | 0.247 | r_ int32 10M | 51.995 |
| Arithmetic | floor_divide int64 10M | 21.809 | mod float64 10M | 85.541 |

[Large-case selection](cross-host-15-late-selection.csv) · [All 29 cases on both hosts](cross-host-15-large.csv)

† marks cases where the loss did not hold in all four checks, using both best and median times in the screen and the repeat. Losses persisted in 11 of 17 local selections and 16 of 17 worker2 selections. All 29 distinct cases were validated on both hosts against the original signatures and remeasured with 11 rounds per pair. The two extra families are the worker2 deficits outside the top fifteen priorities. The sort entry on worker2 uses the ndarray `a.argsort` variant. The separate `np.argsort` cases listed under exclusions did not contribute.

## Independent confirmation

We froze [159 cases across 34 families](cross-host-15-selection.csv) before the broad ranking was complete. Each family contributed its largest relative and absolute gaps from the valid .NET 10 layout measurements on each host, plus matching C controls and a second member where available. We also replayed [all 62 previous confirmation IDs](cross-host-15-prior-ids.csv). The overlap was 26 IDs, giving 195 distinct inputs per runtime and host.

The rows below use the candidate with the largest joint relative gap among each family's two host-specific relative selections. The choice used the earlier layout sweep. Each displayed ratio then comes from fresh isolated measurements, including both launch orders. Each example describes a single input within its group.

| Family | Case | Workload | Local 8 | Local 10 | Worker2 8 | Worker2 10 |
|---|---|---|---:|---:|---:|---:|
| Inverse trig | 579 | arcsin float32 · F | 1.01× | 0.98× | 0.06× | 0.05× |
| Hyperbolic | 630 | cosh float32 · C | 0.94× | 1.01× | 0.04× | 0.03× |
| Exponential | 15 | exp2 float64 · T | 0.23× | 0.27× | 0.06× | 0.06× |
| Inverse hyperbolic | 682 | arctanh float32 · C | 1.07× | 1.18× | 0.10× | 0.09× |
| Logarithms | 528 | log10 float32 · T | 0.83× | 1.01× | 0.05× | 0.05× |
| Complex FFT | 909 | fft.ifft complex128 · C | 1.10× | 0.85× | 0.44× | 0.46× |
| Real FFT | 965 | fft.irfft complex128 · step | 0.71× | 0.58× | 0.45× | 0.43× |
| Circular trig | 565 | tan float32 · C | 0.85× | 0.86× | 0.08× | 0.08× |
| Tensor products | 5570 | vecmat float32 · T | 0.10× | 0.10× | 0.07× | 0.10× |
| Powers and roots | 5798 | cbrt float64 · T | 0.87× | 1.01× | 0.09× | 0.09× |
| Partition | 773 | partition float32 · C | 0.29× | 0.33× | 0.30× | 0.31× |
| Ranges and grids | 894 | arange float32 · C | 1.16× | 1.03× | 0.98× | 0.75× |
| Unique | 5938 | unique_values float64 · scalar-broadcast | 0.23× | 0.22× | 0.16× | 0.16× |
| Sort | 306 | sort float64 · readonly | 0.34× | 0.27× | 0.15× | 0.15× |
| FFT frequencies | 6542 | fft.rfftfreq float64 · C | 0.72× | 1.11× | 0.61× | 0.68× |

[Selected cases with input shapes and times](cross-host-15-targets.csv) · [All .NET 8 confirmations](cross-host-15-confirmation8.csv) · [All .NET 10 confirmations](cross-host-15-confirmation10.csv)

| Host | Runtime | Series | Ranked | Slower twice | Faster twice | Direction repeated |
|---|---:|---|---:|---:|---:|---:|
| local | 8 | fresh | 159/159 | 53 | 72 | 137 |
| worker2 | 8 | fresh | 159/159 | 109 | 45 | 152 |
| local | 10 | fresh | 159/159 | 50 | 75 | 134 |
| worker2 | 10 | fresh | 159/159 | 108 | 45 | 155 |

“Slower twice” and “faster twice” require both best and median ratios to agree in both orders. The remaining cases changed direction. “Direction repeated” compares the combined isolated best-time ratio to the .NET 10 layout screen. These are deliberately selected cases. [Complete repeatability counts](cross-host-15-repeatability.csv)

### Previous engine versus current engine

The gain below divides the earlier engine's best time by the current engine's best time. All times are fresh .NET 10 measurements in µs. The three processes ran on the same CPU set in rotating order.

| Host | Case | Workload | Previous µs | Current µs | Gain | NumPy µs | NPY/NS |
|---|---|---|---:|---:|---:|---:|---:|
| local | 699 | arctan2 float32 · step | 2,869.700 | 1,787.671 | 1.61× | 1,837.000 | 1.03× |
| worker2 | 699 | arctan2 float32 · step | 5,496.126 | 1,898.505 | 2.89× | 162.542 | 0.09× |
| local | 722 | matvec float32 · F | 27.879 | 2.463 | 11.32× | 1.924 | 0.78× |
| worker2 | 722 | matvec float32 · F | 57.648 | 4.562 | 12.64× | 3.202 | 0.70× |
| local | 5570 | vecmat float32 · T | 19.627 | 20.089 | 0.98× | 1.935 | 0.10× |
| worker2 | 5570 | vecmat float32 · T | 36.433 | 36.113 | 1.01× | 3.756 | 0.10× |

All 195 isolated .NET 10 cases produced the same output bytes and layout on both engine revisions, within each host. Of the 192 ranked comparisons, 18 on Windows and 19 on worker2 were over 1.05× in both orders and on median times. The other three cases exceeded the NPY/NS ceiling and are shown separately in the case data.

One Windows case stayed below 0.95× in both orders and on median times. Read-only float32 `matmul` (ID 715) went from 148.30 to 156.93 µs, a gain ratio of 0.945×. [Eight more Windows launches](cross-host-15-matmul-reruns.csv) gave a median of 0.91×, ranging from 0.71× to 1.15×. The median of the median-time ratios was 0.96×. This is an open regression signal with substantial spread. Worker2 measured 1.003×. The screen does not identify a responsible change.

## NDArray states and exceptions

The two runtime sweeps each contained 7,693 inputs. They cover 34 families with eligible regular layout or construction cases. Both passes on each machine used matching logical input bytes, shapes, dtypes, strides and flags. The second pass reversed order and rotated CPU assignments. Output bytes matched between like passes on the same host and runtime. Output bytes can differ across math implementations. Each result was checked against its local NumPy reference.

The table below shows **Windows / worker2 NPY/NS** for each state. The numbers in the headings are .NET versions. The `vecmat` and `arctan2` examples use float32. The `sort` and `unique_values` examples use float64.

The [matched layout table](cross-host-15-matrix.csv) compares each state to C-order inputs with the same operation, dtype, shape and parameters. The ratio of those two NPY/NS values measures relative sensitivity to layout. Read the underlying times to compare absolute costs. The coverage varies with the operation and with exclusions.

| State | vecmat 8 | vecmat 10 | arctan2 10 | sort 10 | unique_values 10 |
|---|---:|---:|---:|---:|---:|
| C | 0.75× / 0.63× | 0.84× / 0.64× | 1.01× / 0.06× | 0.24× / 0.15× | 0.56× / 0.33× |
| F | 0.09× / 0.07× | 0.11× / 0.10× | 0.99× / 0.09× | 0.27× / 0.18× | 0.58× / 0.34× |
| T | 0.11× / 0.07× | 0.10× / 0.10× | 0.98× / 0.09× | 0.25× / 0.17× | 0.59× / 0.34× |
| offset | 0.64× / 0.65× | 0.86× / 0.68× | 0.94× / 0.07× | 0.25× / 0.15× | 0.56× / 0.33× |
| step | 0.35× / 0.45× | 0.29× / 0.33× | 0.96× / 0.09× | 0.25× / 0.16× | 0.60× / 0.34× |
| reverse | 0.38× / 0.40× | 0.31× / 0.31× | 0.94× / 0.08× | 0.26× / 0.16× | 0.57× / 0.34× |
| outer-reverse | 3.77× / 6.26× | 4.41× / 6.47× | 0.94× / 0.06× | 0.25× / 0.15× | 0.55× / 0.33× |
| readonly | 0.70× / 0.63× | 0.82× / 0.63× | 0.99× / 0.06× | 0.25× / 0.15× | 0.57× / 0.33× |
| align-off | 1.43× / 1.25× | 1.80× / 1.38× | 1.02× / 0.07× | 0.24× / 0.15× | 0.56× / 0.33× |
| unaligned | 1.65× / 1.38× | 1.77× / 1.24× | 1.04× / 0.06× | 0.23× / 0.15× | 0.60× / 0.33× |
| row | 4.69× / 6.98× | 5.44× / 7.08× | 0.94× / 0.06× | 0.24× / 0.16× | 0.33× / 0.24× |
| column | 0.15× / 0.12× | 0.16× / 0.15× | 0.92× / 0.07× | 4.83× / 2.56× | 0.31× / 0.16× |
| scalar-broadcast | 0.41× / 0.69× | 0.35× / 0.52× | 1.05× / 0.10× | 5.41× / 1.89× | 0.30× / 0.15× |

C and F owners, transposed views, offsets, stride two ending at the last allocation element, negative inner and outer strides, read-only views, a cleared alignment flag, one-byte misalignment, and three forms of read-only broadcast have separate records. Flags are C-contiguous, F-contiguous, owning, writeable and aligned in that order. Strides are in bytes. Input preservation is checked before timing.

[.NET 8 state rows](cross-host-15-layouts8.csv) · [.NET 10 state rows](cross-host-15-layouts.csv) · [By dtype](cross-host-15-dtypes.csv) · [By input pattern](cross-host-15-profiles.csv)

The common .NET 10 layout comparison retained 4,757 ranked measurements, with 1,310 below the floor, 1,046 above the ceiling and 438 timed proxy controls. On .NET 8 the corresponding counts were 4,821, 1,241, 1,051 and 438. The other 142 inputs on each framework fall into three categories.

- Both implementations raised on 44 cases. Exception parity at the message level was outside this timing probe.
- Twenty float16 or float32 FFT cases failed output dtype checks. They are from the earlier 5,035 definitions.
- Seventy-eight inputs missed a value check on one or both hosts. That includes 68 Decimal cases against a float64 proxy, nine complex128 `expm1` or `log1p` cases and a scalar-broadcast float32 `vdot`. The last input gave 4.160223007 in NumPy and 4.159988403 in NumSharp on both machines and runtimes. The float64 reference was 4.160013199. The absolute difference between the float32 answers exceeded 0.00006348. This is a numerical divergence under the chosen tolerance.

The state probe covers all 15 storage types where supported. Char uses uint16 and Decimal uses float64 as comparison proxies. Neither contributes to state ratios. The [profiles](cross-host-15-profiles.csv) separate scalar, empty and singleton inputs, higher ranks, invalid lengths, zero contractions, values near width boundaries, signed zeros, infinities, subnormals, NaNs, full-width integers and early or late misses. Coverage varies by operation.

## Method and limits

**Population.** Start from [5,002 paired definitions](cross-host-15-inventory.csv). Remove 504 fixed-cost, view and metadata rows, 285 random calls, 26 file or text I/O cases and 24 uninitialized allocations. The remaining 4,163 pairs cover 361 call labels and 249 canonical operations across 54 groups. The historical inventory limits this study. New APIs missing from that inventory have no broad rank.

**Eligibility.** Of 4,163 rows, 2,925 passed on both hosts, spanning 322 labels and 218 distinct operations. Of the 53 groups with at least one eligible row, 52 had two or more distinct operations. Exclusions were 792 below the time floor, 145 above the ceiling, 110 result metadata mismatches, 94 unchecked outputs, 34 differing cross-host inputs, 33 unsupported type combinations, 19 within-host input mismatches, nine value checks and two noisy rows. Six of the nine value checks involved `fill_diagonal`. The others involved `cov`, `inner` and ndarray `dot`. The [case ledger](cross-host-15-screen.csv) retains the paired status and each host’s result check. Do not infer an engine bug from a probe mismatch alone.

**Validation.** Match input metadata and content before timing. Compare outputs by bytes or typed scalar. The 95 local and 265 worker2 matches initially supported only by aggregates were replayed against their recorded output hashes and checked element by element or by the relevant order invariants. Bounded math comparisons allow four ULPs per finite real component, preserving the sign of zero and checking special values. Accumulation and transforms use 128 times machine epsilon times the larger of one and the maximum absolute reference component, reduced to four epsilons for float16. These checks establish timing comparability. They do not establish bitwise parity for every operation.

**Machines.** Windows 11 used an i9-13900K, Python 3.12.12 and .NET 8.0.34 / 10.0.1. Linux CT 905 on worker2 used a Xeon Platinum 8269CY, Python 3.12.16 and .NET 8.0.34 / 10.0.15. NumPy was 2.5.4 on each. Both used managed DefaultEngine without an optional BLAS backend. The .NET 10 Release engine SHA-256 was `633c12e053ec1500c4432d7d944e75f07366aef6a88557a9947f4c9a00a254dd`. Processor dispatch and linked NumPy math code can differ between installations. No causal attribution is made from the host comparison.

**Protocol.** The first local setup run stopped when the controller misread a per-result disposal flag as the build mode. We corrected the assertion, discarded those partial timings and ran the full Windows screen again. The Release binaries were checked separately. The Windows screen used four disjoint pairs of performance cores for smaller tiers and a single pair for 10M because of available memory. Worker2 used up to eight individual cores. A parallel screen can have shared memory-bandwidth effects. State measurements used two passes of seven rounds at 5 ms per side on disjoint CPU sets. The independent confirmations used one CPU set at a time, 12 rounds at 15 ms per side in each order. The previous engine was included only on .NET 10. Report best valid times per side and the ratio of median times separately. Timings exclude fixture preparation, calibration, warm-up and output comparison.

**Worker2 interference.** Check each complete round against its actual recorded CPU and the host monitor. The monitor rejected 3,579 of 252,292 timed rounds, including repeats and diagnostics. We reran 285 broad cases and 79 layout observations that had fewer than three valid rounds. All layout observations recovered. The 10M `np.argsort` float32 and float64 cases still failed the clock stability threshold after additional isolated measurements. Both remain excluded. All 195 confirmation inputs were measured in both launch orders on both hosts and runtimes.

**Status.** Measurement complete. The next changes should start in a separate worktree from the measured source. The time savings here are per call. There is no assumed application traffic mix.

## Follow-up experiments

Keep the current binaries as controls. Optimize a single dispatch path at a time. Confirm the proposed change on each host and runtime with an independent release build, then require unchanged oracle outcomes, input preservation, allocation-boundary tests and repeatable timing gains. These are proposed investigations. The measurements alone do not establish a cause.

| Family | First experiment | Checks to keep |
|---|---|---|
| Inverse trig | Separate the cost of the float64 `arctan2` loop from packing and compare the two input strides on worker2. | Signed zeros, quadrants, infinities, swapped operands, broadcast and reversed views |
| Hyperbolic | Time float32 and float64 `sinh` and `cosh` without allocation, then compare the measured cost of the math routines. | Tiny values, sign, overflow, nonfinite values and the fast Half and integer paths |
| Exponential | Start with 10M float64 `exp2` on both machines. Separate exponent reduction from allocation and traversal. | Exact powers, subnormals, underflow and overflow boundaries, Half cold starts |
| Inverse hyperbolic | Profile float64 `arctanh` near its domain limits and at small magnitudes. | Both sides of ±1, invalid arguments, zero signs and strides |
| Logarithms | Compare float64 `log10` and `log2` on dense and transposed inputs. | Signed zero, negative input, exact powers, subnormals and complex branch cuts |
| Complex FFT | Split packing, axis permutation and transform time on multi-axis and transposed batches. | Normalization, padded and prime lengths, precision and inverse transforms |
| Real FFT | Measure the cost of reconstructing the Hermitian half on multi-axis inverses. | Even and odd lengths, DC and Nyquist bins, float32 output width and repeated lanes |
| Circular trig | Isolate float64 `tan` range reduction before testing a vector fast path. | Near poles, huge arguments, signed zero, read-only and offset operands |
| Tensor products | Compare `vecmat` on F and T matrices with the earlier `matvec` traversal. Check both directions of the contraction. | Accumulation order, zero contraction, negative strides, complex conjugation, shared inputs and output aliases |
| Powers and roots | Measure the conversion and computation parts of worker2 int32 `cbrt` and local float16 reciprocal separately. | Result widths, minimum signed values, infinities, signed zeros and full-width integer inputs |
| Partition | Compare pivot selection and lane packing on large `argpartition` inputs. | Equal keys, valid permutations, pivot boundaries, NaNs and reversed rows |
| Ranges and grids | Separate `arange` filling from buffer costs and grid construction. | Fractional steps, wrap, empty ranges, dtype selection and output order |
| Sort | Profile index construction and sorting separately for realistic tie rates. | Stability, NaNs, descending views, scalar and empty inputs |
| Unique | Compare sorting and counting with the cost of materializing repeated values from broadcasts. | Counts, output order guarantees, NaNs, noncontiguous inputs and signed zeros |
| FFT frequencies | Measure frequency-grid construction at odd and even sizes, including tiny calls. | Negative frequencies, spacing, size zero, precision and ownership |

## Measurement checklist

We froze `journey5` at `7483cd8b07fc45fb62b4e6c05b2314665ab235a8` on December 20, 2026.
We used a separate worktree. Reuse only the case identities and grouping rules of the
[previous cross-host study](cross-host-groups.md). Discard its timings and eligibility decisions.
Measure one-thread managed DefaultEngine against NumPy 2.5.4 on Windows and worker2.
Use .NET 10 for discovery, as in that study. Cross-check the chosen workloads on .NET 8 and .NET 10.
Keep the source fixed through ranking and confirmation. This is a measurement baseline.

| Work | Status | Completion criterion |
|---|---|---|
| Define the population | Complete | Inventory every pair in the original 5,002-case manifest before exclusions. Include previously slow, fast or below-floor rows regardless of historical timing. |
| Measure both machines | Complete | Rebuild Release, verify engine hashes and probe versions, measure the same 1K, 100K and 10M tiers and retain raw paired observations. |
| Review eligibility | Complete | Log each rejection, inspect numerical disagreements, validate full values for aggregate-only matches and repeat contaminated samples. |
| Rank families | Complete | Export all groups, both hosts and the fifteen priorities under the fixed rules below. |
| Measure array states | Complete | Exercise the expanded layout matrix and add missing group representatives. Keep dtype, flags, shape and edge results alongside the timings. |
| Confirm | Complete | Freeze the case list before independent runs. Reverse the order and remeasure both hosts. Show times, ratios, dispersion, exceptions and unresolved gaps. |
| Publish | Complete | Verify the report from raw data, commit the replay tools and results, update the tracker and integrate the evidence locally on journey5. |

The inventory selected 4,163 of 5,002 pairs across 54 groups, with 1,401 at the 1K tier,
1,377 each at 100K and 10M, plus eight API controls. The state probe covers 7,693 cases.
Retain the independent .NET 8 and .NET 10 sweeps separately. On .NET 10, remeasure the
earlier engine from `5cb0b121` with the same probe on the isolated inputs.

### Discovery and ranking

1. Start from the paired benchmark inventory. Exclude random state, uninitialized data, file and text I/O and fixed-cost view or metadata scenarios. A tier is a benchmark setting. Record the actual shapes. A case must have a valid deterministic reference on both machines.
2. Use warm Release workers pinned to the same CPU set for each pair. Pin Windows pairs to two performance cores. Use disjoint physical workers on Linux with the existing quiet-host check and per-window interference monitor. Disable tiering and ReadyToRun, cap native math threads at one and exclude setup, validation, calibration, JIT and warm-up. Alternate sides each round. Schedule seven rounds at 7 ms per side, with five or three for long calls. Keep at least three valid pairs per case. Verify assigned CPU IDs against the timing records. Retest only missing or rejected measurements.
3. Compare input dtype, shape and content within and across machines. Check output shape, dtype and bytes or typed scalar. Replay aggregate matches for elementwise or permutation checks. Log unsupported cases and wrong results separately. Use the repository credibility filter of 1 µs per side and NPY/NS at most 20. Keep a second view with the ceiling lifted. Include the ratio of median times as a stability check.
4. NPY/NS is best valid NumPy time divided by best valid NumSharp time. Higher favors NumSharp. Merge aliases, methods, operator spellings and call variants by canonical operation. Within a family, weight variants equally per tier, tiers equally per dtype, dtypes equally per member and members equally per group. Use geometric means throughout. Give the two hosts equal weight. Require at least two distinct members.
5. Publish the full group rankings jointly and per host, including wins. A score below one indicates an overall deficit. Also rank the workload gaps by the same calculation with each eligible ratio capped at one. This second score prevents fast paths from canceling slow paths elsewhere in the family. Select fifteen groups with deficits in at least two distinct members on either host, in ascending order of this second score. Label groups with a net win explicitly. Show both views, the evidence counts, time lost per call and affected members. No production traffic distribution is assumed.

### Layout and confirmation plan

- Run the independent expanded group probe. Add state coverage for the selected families it misses. Include C and F owners, transposes, sliced offsets, step-two views ending at the parent boundary, reversed axes, read-only arrays, cleared alignment, genuinely unaligned data, row, column and scalar broadcasts where applicable. Preserve distinct ownership and flag states. Check logical bytes, shape, dtype, flags, significant strides and input preservation before timing.
- Include Boolean, signed and unsigned integers, float16/32/64 and complex128 where supported. Separate Char and Decimal proxy results. Include empty axes, singleton, scalar, high-rank and vector-tail shapes, extreme integers, NaN, infinities and signed zero. Apply operation-specific checks for transformed axes, partition boundaries, invalid inputs and zero contractions. Keep exceptions and mismatches out of the timing rollup.
- Measure representative layouts in forward and reverse passes. Freeze the most costly and largest relative gaps from both hosts with comparable dense controls before fresh-process checks. Use longer isolated alternating rounds. Report absolute times, NPY/NS and repeatability. A host-specific loss is not evidence of a universal slowdown.
- Keep the full screening population and targeted layout population separate. Preserve noisy and below-floor cases for diagnosis. A numerical tolerance used for timings cannot authorize a production change. Future changes require isolated before/after builds, NumPy tests, guard pages for pointer code, the oracle and repeats on both hosts and runtimes.
