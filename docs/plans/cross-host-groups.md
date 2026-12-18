# Ten DefaultEngine performance gaps across two hosts

**Measured December 18, 2026 on `journey5` at `5cb0b121`.** The screen compared the same managed
NumSharp build with NumPy 2.5.4 on Windows and worker2. The first two experiments to implement
are **float32 `arctan2` with a stepped operand** and **Fortran-order float32 `matvec`**.
Both lose on both hosts, and both have a contiguous control that can catch a regression.
This is a baseline. All ten implementation rows remain open.

[Screen and exclusions](cross-host-screen.csv) · [Layout and edge cases](cross-host-layouts.csv) ·
[Isolated confirmation](cross-host-confirmation.csv) · [Probe and replay instructions](../../benchmark/layout/groups/README.md)

## Group ranking

NPY/NS divides best warm NumPy time by best warm NumSharp time. A ratio of 0.25 means NumPy
ran four times as fast. The joint score gives the hosts equal weight. **It can be below 1 even
when NumSharp leads on one machine.** Members count distinct operations after merging aliases,
methods and call variants. Cases count the common eligible measurements on *each* host.

| Rank | Group | Members | Cases | Local i9 | Worker2 Xeon | Joint | Joint, median times | Joint, including ratios above 20 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | Inverse trig | 4 | 37 | 1.201 | 0.231 | 🟡 0.527 | 0.531 | 1.062 |
| 2 | Exponential | 3 | 25 | 1.170 | 0.283 | 🟡 0.575 | 0.576 | 1.150 |
| 3 | Hyperbolic | 3 | 26 | 1.364 | 0.243 | 🟡 0.576 | 0.579 | 1.312 |
| 4 | Diagonal construction | 4 | 16 | 0.363 | 1.179 | 🟡 0.654 | 0.650 | 0.654 |
| 5 | Logarithms | 4 | 34 | 1.314 | 0.345 | 🟡 0.674 | 0.678 | 1.289 |
| 6 | Complex FFT | 5 | 33 | 0.958 | 0.487 | 🟡 0.683 | 0.683 | 0.683 |
| 7 | Inverse hyperbolic | 3 | 50 | 1.495 | 0.323 | 🟡 0.695 | 0.698 | 1.775 |
| 8 | Tensor products | 7 | 50 | 0.739 | 0.663 | 🟡 0.700 | 0.704 | 0.700 |
| 9 | Real FFT | 6 | 28 | 1.000 | 0.558 | 🟡 0.747 | 0.747 | 0.747 |
| 10 | Circular trig | 3 | 27 | 1.330 | 0.548 | 🟡 0.853 | 0.851 | 1.681 |

The top ten stay in this order using the ratio of median times. Treat close scores such as
ranks 2 and 3 as tied for planning. The last column shows the effect of including 94 unusually
large NumSharp wins excluded by the benchmark credibility rule. **72 of those are float16.**
With those cases included, only diagonal construction, both FFT groups, tensor products and
partition remain below 1 jointly. Keep the accelerated dtypes in the regression suite and
target the specific slow members and layouts in each family.

### Each host on its own

Only diagonal construction, tensor products and complex FFT clearly trail on the i9 by group
score. Real FFT is effectively tied (0.99995). On worker2, 15 groups trail. The two rankings
use identical eligible rows. The partition family ranks 11th jointly at 0.961.

| Rank | Windows i9-13900K | NPY/NS | Linux worker2 | NPY/NS |
|---:|---|---:|---|---:|
| 1 | Diagonal construction | 0.363 | Inverse trig | 0.231 |
| 2 | Tensor products | 0.739 | Hyperbolic | 0.243 |
| 3 | Complex FFT | 0.958 | Exponential | 0.283 |
| 4 | Real FFT | 1.000 | Inverse hyperbolic | 0.323 |
| 5 | Exponential | 1.170 | Logarithms | 0.345 |
| 6 | Inverse trig | 1.201 | Complex FFT | 0.487 |
| 7 | Comparison | 1.264 | Circular trig | 0.548 |
| 8 | Partition | 1.278 | Real FFT | 0.558 |
| 9 | Bins and search | 1.304 | Tensor products | 0.663 |
| 10 | Logarithms | 1.314 | Partition | 0.723 |

Time per call changes the priorities. At 10M float64 elements, worker2 spent 350.946 ms on
`arctan2` against NumPy's 50.899 ms, a 300.05 ms difference. Its `atanh` gap was 260.15 ms
and its `tan` gap was 224.35 ms. On the i9, `exp2` at the same size and dtype left 74.70 ms
per call. A high group score can still hide one expensive input. No application frequency
weights or projected end-to-end savings are assumed.

## When the same operation sees a different array

Each cell is **local / worker2 NPY/NS**. Within a row, compare the same operation–dtype
pairs across the displayed states. Only pairs eligible in every applicable column contribute.
This separate experiment weights dtypes equally within a member and members equally within
the group. Diagonal construction uses 1-D inputs. See the case file for transpose, offset,
outer reversal, write protection and both alignment checks.

| Group | Pairs | C | F | Step 2 | Reverse | Row broadcast | Column broadcast | Scalar broadcast |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Inverse trig | 8 | 1.01 / 0.09 | 0.88 / 0.08 | 0.94 / 0.11 | 0.90 / 0.11 | 0.98 / 0.14 | 1.06 / 0.15 | 0.96 / 0.20 |
| Exponential | 4 | 0.75 / 0.09 | 0.73 / 0.09 | 0.78 / 0.14 | 0.80 / 0.15 | 0.80 / 0.13 | 0.76 / 0.15 | 0.83 / 0.19 |
| Hyperbolic | 6 | 1.28 / 0.10 | 1.31 / 0.11 | 1.10 / 0.15 | 1.28 / 0.15 | 1.35 / 0.13 | 1.30 / 0.14 | 1.11 / 0.14 |
| Diagonal | 4 | 0.26 / 1.27 | — | 0.16 / 1.25 | 0.20 / 1.25 | — | — | 0.15 / 1.25 |
| Logarithms | 6 | 0.98 / 0.14 | 0.99 / 0.13 | 1.20 / 0.23 | 1.12 / 0.22 | 1.13 / 0.15 | 1.07 / 0.15 | 0.98 / 0.23 |
| Complex FFT | 6 | 1.10 / 0.43 | 1.38 / 0.42 | 1.15 / 0.44 | 1.18 / 0.43 | 1.32 / 0.41 | 1.20 / 0.42 | 1.20 / 0.41 |
| Inverse hyperbolic | 6 | 1.06 / 0.12 | 1.02 / 0.12 | 1.09 / 0.17 | 1.09 / 0.16 | 1.07 / 0.16 | 1.03 / 0.17 | 0.99 / 0.26 |
| Tensor products | 6 | 0.37 / 0.19 | 0.18 / 0.10 | 0.32 / 0.22 | 0.34 / 0.27 | 0.51 / 0.29 | 0.33 / 0.28 | 0.32 / 0.26 |
| Real FFT | 8 | 0.87 / 0.44 | 0.94 / 0.45 | 0.92 / 0.45 | 1.01 / 0.44 | 0.89 / 0.44 | 0.92 / 0.43 | 0.81 / 0.42 |
| Circular trig | 3 | 1.03 / 0.22 | 0.83 / 0.22 | 0.74 / 0.27 | 1.14 / 0.33 | 3.56 / 1.18 | 2.82 / 0.92 | 4.09 / 1.83 |

### Isolated checks

For each of the ten groups and the adjacent partition group, select the largest relative
gap and the largest microsecond difference on each host from the first layout pass. Add
the corresponding C-order controls and deduplicate the set. Freeze those 62 IDs before
confirmation. The table shows **microseconds per call** on a single pair with 11 alternating
rounds of about 15 ms per side. Times in each cell are **NumPy / NumSharp**. The last columns
express the gap as NumSharp time divided by NumPy time, so **larger gaps are worse** here.

| Case | Operation and state | Local µs | Worker2 µs | Local gap | Worker2 gap |
|---:|---|---:|---:|---:|---:|
| 695 | `arctan2` float32, C | 1536.622 / 1518.160 | 98.065 / 1735.011 | 0.99× | 17.69× |
| 699 | `arctan2` float32, step 2 | 1566.900 / 2681.867 | 150.023 / 5488.043 | 1.71× | 36.58× |
| 721 | `matvec` float32, C | 2.260 / 2.681 | 3.844 / 6.564 | 1.19× | 1.71× |
| 722 | `matvec` float32, F | 2.158 / 26.609 | 3.353 / 57.154 | 12.33× | 17.04× |
| 13 | `exp2` float64, C | 381.218 / 942.786 | 107.098 / 1828.504 | 2.47× | 17.07× |
| 25 | `exp2` float64, scalar broadcast | 281.933 / 931.087 | 165.389 / 1788.869 | 3.30× | 10.82× |
| 855 | `diag` float32, read-only | 7.443 / 93.113 | 17.652 / 12.987 | 12.51× | 0.74× |
| 907 | `fft.fft` complex128, column broadcast | 827.492 / 727.385 | 535.761 / 1439.737 | 0.88× | 2.69× |
| 961 | `fft.irfft` complex128, C | 2520.725 / 3181.200 | 2438.363 / 6095.811 | 1.26× | 2.50× |

An unrelated test process started during the local layout experiment, after the broad screen had finished. Treat the Windows layout data as provisional, especially close calls. Worker2 was monitored throughout.
The two layout passes agreed on which library led in **1,593 of 1,952** eligible cases locally and
**1,937** on worker2. The additional single-pair run agreed with both previous directions
in **38 of 62** cases locally and **61 of 62** on worker2. The confirmation file marks these
as `same_direction`. Use the individual timings to judge the magnitude. A change of leader near
1× is a reason to repeat the measurement before choosing a kernel.

## What to implement and how to accept it

Each row is **measured, implementation open**. These are experiments to test. A timing difference
alone does not establish a cause. Start with rows 1 and 8 for their confirmed layout effects,
then row 2 for its cost on both hosts. Keep the working branch based on `journey5`.

| Rank | Group and first experiment | Required controls and numerical checks |
|---:|---|---|
| 1 | Inverse trig. Profile the [ATan2 dispatcher](../../src/NumSharp.Core/Backends/Default/Math/Default.ATan2.cs) with a stepped first operand and dense second operand. Measure inner-loop address calculation separately from scalar math. | Swap the strided operand, then broadcast either side. Pin quadrants, signed zero, infinities, NaNs and rejection of complex inputs. Keep `arcsin`, `arccos`, `arctan` and dense float32 as controls. |
| 2 | Exponential. Compare reuse of a stride-zero `exp2` result against scalar, row and column broadcasts. Measure dense float64 and transposed float32 `expm1` separately. | Preserve subnormals, overflow cutoffs, the sign of zero for `expm1`, promotion and cold/warm Half behavior. Include `exp` and random dense values. |
| 3 | Hyperbolic. Profile the worker2 float32 `sinh` and `cosh` loops. Split iterator overhead from time in the math function. | Check both sides of overflow, tiny arguments, NaNs and infinities. Protect the existing `tanh` and small-integer paths. |
| 4 | Diagonal. Compare allocation, clearing and diagonal writes on Windows using `eye`, `identity`, `diag` and `diagflat`. | Check off-diagonal zeros, positive and negative offsets, 0 and 1 lengths, output ownership and F order. Keep 2-D diagonal extraction and in-place filling separate. |
| 5 | Logarithms. Start with worker2 float32 `log10` and local stepped `log2`. Measure the iterator and scalar implementations separately. | Test negative inputs, powers of two, both zeros, one, and both sides of −1 for `log1p`. Preserve the existing `log`, Half and integer paths. |
| 6 | Complex FFT. Profile [PocketFFTDriver](../../src/NumSharp.Core/Fourier/PocketFFTDriver.cs) packing and transforms separately on multiple axes. Compare `fft2` and `fftn` with their inverses. | Compare prime and power-of-two lengths, batches, strided axes, normalization, padding and truncation. Preserve complex result width and input ownership. |
| 7 | Inverse hyperbolic. Prioritize float64 `arctanh` on worker2 and compare dense and F-order loops. | Test the boundary at ±1, adjacent values, subnormals and signed zeros. Include `arcsinh`, `arccosh`, aliases and existing repeated-value fast paths. |
| 8 | Tensor products. The [managed matvec path](../../src/NumSharp.Core/Backends/TensorEngine.LinearAlgebra.cs) promotes the vector to a column for `Matmul`. Compare an F-order loop over adjacent output rows. Measure the cost of packing separately. | Preserve accumulation order, integer wrap, mixed promotion and complex semantics. Check negative and broadcast strides, zero inner dimensions and `out=` overlap. Include `matmul`, `tensordot`, `einsum`, `vecmat`, `matrix_power` and `multi_dot`. |
| 9 | Real FFT. Separate batch packing and normalization from real arithmetic, starting with `irfft` and multi-axis inverses. | Compare odd and even real lengths, DC and Nyquist bins, explicit `n`, Hermitian transforms, length errors, output width and axis order. |
| 10 | Circular trig. Profile float64 `tan` on worker2 and the stepped float32 `sin` path on both machines. | Preserve range reduction near poles, large amplitudes, NaN, infinities and both zeros. Keep `cos`, Half table initialization and dense paths as controls. |

### Acceptance procedure for a candidate

1. Freeze baseline and candidate commits in separate worktrees. Use the same probe source, Release
   configuration and CPU sets. Change one kernel family at a time. Record both commit IDs and environment.
2. Add tests against NumPy before timing. Cover all supported numeric lanes for that operation, including
   explicit rejection cases. Use the independent Decimal oracle. Include scalar, empty, singleton,
   broadcast, offset, reversed, transposed, F-order and byte-misaligned inputs. A stepped view must reach
   its parent's final element. Add applicable `out=`, `where=`, overlap, aliasing, NaN and infinity tests.
3. Require unchanged baseline bytes, dtype, shape, flags, errors and mutation behavior on the affected
   paths. Resolve existing exceptions separately. Run focused tests, FuzzMatrix, flag and layout gates on
   .NET 8 and .NET 10. Exercise new pointer paths under guard pages and with hardware intrinsics disabled.
4. Rerun the affected screen rows at 1K, 100K and 10M, the matching layout cases and the isolated
   controls. Alternate build order on each host and reverse it in fresh processes. For borderline results
   run both builds interleaved in one timing process. Report old/new NumSharp best and median time,
   NPY/NS, time saved per call and allocations. Include cold initialization for tables and caches.
5. Require a repeatable gain in both best and median times on the target, with no confirmed regression
   on either host. Investigate a drop over 5% on any control with longer isolated batches. The 5% trigger
   is a proposed recheck threshold. Check smaller consistent regressions too. Withhold claims on
   unstable, mismatched or sub-microsecond cases. Integrate into `journey5` only after those gates pass.
   Update the [performance tracker](default-engine-performance.md) and this plan with the evidence.

## Measurement record

### Broad screen

The starting population was the December 6 worker2 managed profile at `b0352f7a`, also used for the
[earlier survey](worker2-next-50.md). Of 5,002 historical pairs, 4,198 passed the original credibility
filter. The new run removed random draws, uninitialized allocation and the ndarray file-write case,
leaving **3,899** attempted pairs per host. It covers the historical benchmark surface. Functions
introduced later, missing original pairs and operations outside that surface have no rank.

The archived paired workers ran against the same managed `5cb0b121` .NET 10 Release assembly on
both machines. SHA-256 was `ccdb17c36130c91e7f6da13d9c0818a7d1b65574d164853c7e7de8d7259b7418`.
The Windows machine used an i9-13900K, .NET 10.0.1 and Python 3.12.12. Worker2 used an Intel Xeon
Platinum 8269CY in Linux CT 905, .NET 10.0.15 and Python 3.12.16. Both used NumPy 2.5.4 as pinned
by this checkout, the managed DefaultEngine, one compute thread per operation and no optional
NumSharp BLAS provider. The two installations can dispatch to different math and SIMD routines.

- One NumPy worker and one NumSharp worker alternated on the same CPU set. Local pairs used logical
  CPUs 2+4, 6+8, 10+12 and 0+14, with just the first two sets at 10M. Worker2 used one physical core
  per pair, up to eight pairs in parallel. See the CSV for each retained assignment. Tiering and
  ReadyToRun were disabled. Setup, pilots, two warm-up batches, hashing and serialization were untimed.
- The screen used seven alternating rounds targeting 7 ms per side, five for slow calls and three for
  the longest. Reject rounds containing JIT activity or a worker2 monitor flag. Require at least three
  clean rounds. The worker2 quiet-host and interference checks matched the earlier paired survey.
  Of 475 cases remeasured after interference, 472 recovered. Even after longer 13-round retries,
  10M-tier float32 and float64 `argsort` and float32 `nanprod` failed the 3% clock-drift check.
- Check captured NumPy input arrays against the managed inputs by shape, dtype and content hash. Require
  the same captured NumPy inputs on both hosts. Factories without an input array use the same case
  parameters. Check result shape, dtype and bytes or scalar value. For every initial aggregate-only
  match, replay and verify the original result hashes and compare elements or order invariants.
  That replay covered 95 local and 264 worker2 cases. No ranked row relies on sums alone.
- **2,787** cases across 322 call labels and 218 canonical operations passed on both machines.
  Group methods, aliases and operators with their operation. Separate sliced and broadcast arithmetic
  from dense arithmetic. Average geometrically over variants per size, sizes per dtype, dtypes per
  member, members per group and the two hosts. Include both wins and losses. Of 55 groups in the
  screen, two had no eligible rows and one had only one eligible member, leaving **52** ranked groups
  with 2,785 cases.
  Tier means benchmark setting. For example the 10M-tier `fft2` used 1,000 × 1,000 values.
- Exclusions are mutually exclusive in the [screen CSV](cross-host-screen.csv). There were 752 below
  1 µs on at least one side, 94 above the 20× NPY/NS ceiling, 101 result metadata mismatches,
  80 unchecked results, 34 cross-host input differences, 20 file or parsing cases, 19 within-host
  input differences, nine value mismatches and three noisy cases. The nine include six
  `fill_diagonal` cases and the 10M-tier int32 `cov`, float64 `inner` and float64 ndarray `dot`
  comparisons. These findings need separate investigation of the fixtures and engine.

The CSV preserves the membership, dtype, tier, available input shapes, checks, retest count, accepted
round count, microseconds per call and ratios. A `ranked` row passed the case checks. Two `isclose` rows fall short of group eligibility because no second member qualified. The two best times are minima over clean rounds on each
side. The median column is the ratio of the corresponding medians. Use `rank.py` to reproduce the
ranking directly. Rerunning the original broad screen requires the archived paired workers and case
plan. The checked-in probe independently reproduces the follow-up experiment.

### Independent layout and edge probe

The [probe](../../benchmark/layout/groups/) makes new deterministic inputs. A 389 × 257 array
has 99,973 values and an odd row width. Products use 128 × 257 and a length-257 right vector or
257 × 23 matrix. FFTs use 128 × 768 and the diagonal input has length 317. The 1-D diagonal
cases only use layouts applicable to a vector. The screen and the independent probe have
different mixes of operations, dtypes and shapes. Keep their scores separate.

| Probe | Cases per host | Coverage |
|---|---:|---|
| Layout | 1,036 | All 20 math functions in the six ranked math groups, 14 FFT calls, three tensor products, two diagonal constructors and controls for sort, partition, reductions, replication and Vandermonde matrices |
| Dtype | 776 | Representatives across Boolean, eight integer types, float16/32/64, complex128 and two proxy types, with dense, stepped, reversed and broadcast operands |
| SIMD tails | 288 | Widths one below, at and above 16, 32, 64 and 128 on both dense and stepped rows |
| Shape and validity | 248 | Scalars, empty axes, singleton dimensions, 3-D arrays, diagonal offsets and invalid FFT lengths |
| Special values | 66 | Float16, float32 and float64 inputs with NaNs, infinities, signed zeros, extrema, normal and subnormal values |
| Constructors | 42 | `eye`, `identity` and `arange` around 0, 1, 31, 32, 33, 317 and 1,024 side lengths |

**Input states.** The CSV flags use `C` for C-contiguous, `F` for Fortran-contiguous, `O` for
owning, `W` for writeable and `A` for aligned. A dash means false. The 13 states distinguish
owning C and F arrays, a transposed view, a last-axis offset, a step of two ending at the
last buffer element, reversed inner or outer axes, an owning read-only array, an explicitly
cleared alignment flag, an actual one-byte offset, and read-only row, column and scalar
broadcasts. Strides are in bytes. A transposed view and an owning F-order array can have the
same strides. Clearing the alignment flag and misaligning a buffer test different conditions.

**Validation.** NumPy runs first. Before timing, compare the actual operands' shape, dtype,
C-order SHA-256, flags and strides, allowing immaterial strides on empty or singleton axes.
Check that the managed validation call leaves inputs unchanged. Compare output shape and dtype
before checking all output elements. The CSV stores shortened hashes for identifying fixtures.

- `exact` means identical output bytes. `scalar` in the broad screen checks scalar dtype and value.
  For `order`, check the sorted values, permutations and partition boundaries as applicable.
  Unordered unique values in the screen are compared after sorting.
- `ulp` permits at most four ULPs per finite real component, with signed zero preserved.
  `tolerance` covers accumulated rounding, including products and transforms. It allows
  128 × machine epsilon × max(1, largest absolute reference component), reduced to four
  epsilons for float16. Compare NaN positions and infinity signs. These tests establish timing
  comparability. The oracle and byte-level regressions are the gates for a kernel change.
- The independent probe tested both hosts twice in new processes. It reversed case and side order
  and rotated core assignments, taking seven alternating rounds per pass at about 5 ms per side.
  The combined times use the best clean samples. The CSV also reports each pass and the ratio
  of median times. Worker2 had six or seven retained rounds per timed pass.

**Exceptions.** All 1,036 primary layout cases passed the numerical and metadata checks.
In the wider dtype sweep, eight `fft.fft` cells returned complex128 where NumPy returned
complex64 for float16 and float32 inputs. Six complex128 `expm1` / `log1p` cells exceeded
four ULPs on at least one host. The Decimal control exceeded the proxy tolerance on 24 cells.
Char uses uint16 and Decimal uses float64 for comparison. Neither is a native NumPy dtype match.
Neither proxy affects the rankings. For 26 invalid FFT cases both sides raised `ValueError`.
The probe did not check the error messages. Failed comparisons and exceptions have no timings.

Of 2,456 distinct cases, 2,392 produced comparable timing data on both hosts, including the
80 proxy controls. After excluding the proxies, 310 below the time floor and 50 above the
ratio ceiling, 1,952 remain for layout and edge analysis.

**Independent replay.** On Windows, `TestCategory=FuzzMatrix` passed 271 tests with no failures
and the optional `RandomApiSoak` skipped on each of .NET 8 and .NET 10. The additional
`FlagsOracleTests`, `LayoutParityOracleTests` and `LayoutParityIntegrationTests` passed 76 of 76
on each runtime. These are the existing corpus and test gates, including their registered
divergences. The new probes cover inputs outside the corpus. No production kernel changed.
