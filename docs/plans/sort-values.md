# Numeric value sorting on the DefaultEngine

**Integrated on `journey5`, December 18, 2026.** Across all 15 numeric dtypes,
`np.sort` was faster on every one of the [45 original worker2 cases](worker2-top-10-dtypes.md).
The median speedup was **3.93×**. At one million elements,
int64 went from 30.38 to 2.29 ms, float16 from 267.99 to 10.75 ms and
complex128 from 238.71 to 73.09 ms. A separate run at ten million elements
showed a speedup for every dtype, with a median gain of **3.81×**.

[300 worker2 cases](sort-values.csv) · [10M and column checks](sort-values-extra.csv) ·
[Windows .NET 8](sort-values-windows.csv)

## One-dimensional results

Gain divides the baseline's time by the candidate's time. NPY/NS divides NumPy's
time by the candidate's time. Both ratios favor the candidate above 1×.
The original sorting tiers run 1K, 100K and 1M elements. The column headed 10M
uses ten million actual elements.

| Input | 1K gain | 100K gain | 1M gain | 10M gain | 1M NPY/NS | 10M NPY/NS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bool | 8.79× | 58.40× | 35.30× | 24.54× | 120.34× † | 85.94× † |
| int8 | 2.17× | 2.74× | 2.79× | 4.18× | 20.05× † | 19.87× |
| uint8 | 2.66× | 3.88× | 3.93× | 5.98× | 31.43× † | 29.58× † |
| int16 | 3.66× | 5.75× | 5.41× | 5.97× | 24.75× † | 21.64× † |
| uint16 | 2.65× | 3.54× | 3.45× | 3.78× | 23.45× † | 18.02× |
| int32 | 5.24× | 8.04× | 7.22× | 6.21× | 0.86× | 1.07× |
| uint32 | 2.79× | 3.26× | 2.98× | 3.23× | 0.74× | 0.98× |
| int64 | 9.96× | 13.75× | 13.28× | 5.68× | 1.33× | 0.84× |
| uint64 | 4.68× | 5.76× | 6.58× | 3.36× | 1.28× | 0.84× |
| float16 | 19.25× | 34.04× | 24.93× | 19.76× | 11.76× | 9.19× |
| float32 | 1.43× | 1.32× | 1.27× | 1.05× | 0.52× | 0.39× |
| float64 | 2.14× | 1.89× | 2.02× | 1.48× | 0.59× | 0.33× |
| complex128 | 4.57× | 4.79× | 3.27× | 2.37× | 1.49× | 1.05× |
| Char (uint16) | 2.66× | 3.61× | 3.43× | 3.81× | 23.36× † | 17.94× |
| decimal | 5.13× | 6.56× | 5.52× | 3.48× | — | — |

† Raw measurements outside the [dashboard's credibility limits](../../benchmark/scripts/merge-results.py).
The dashboard excludes ratios above 20× or either time below 1 µs.
Char uses uint16 as its reference. Decimal has no native NumPy time.

The big integer gains depend on the range. On one million random integers
drawn from the full bit width, the gains were 1.03× for int32,
1.05× for uint32, 1.99× for int64 and
1.99× for uint64. The original inputs use [−50, 50) or [0, 100).
Float32 and float64 still trail NumPy on the original inputs. The float32 speedup
was 1.27× at 1M and 1.05× at 10M.

### Ten million elements on worker2

| Input | Before (ms) | After (ms) | NumPy (ms) |
|---|---:|---:|---:|
| bool | 47.73 | 1.94 | 167.14 |
| int8 | 73.59 | 17.59 | 349.37 |
| uint8 | 70.78 | 11.84 | 350.17 |
| int16 | 109.05 | 18.27 | 395.32 |
| uint16 | 82.38 | 21.82 | 393.10 |
| int32 | 158.73 | 25.56 | 27.46 |
| uint32 | 90.57 | 28.01 | 27.48 |
| int64 | 424.00 | 74.61 | 62.98 |
| uint64 | 261.26 | 77.83 | 65.57 |
| float16 | 2,925.71 | 148.05 | 1,359.91 |
| float32 | 196.16 | 187.64 | 74.07 |
| float64 | 613.03 | 415.22 | 135.39 |
| complex128 | 2,936.23 | 1,241.16 | 1,305.34 |
| Char (uint16) | 83.86 | 22.01 | 394.89 |
| decimal | 3,548.93 | 1,019.11 | — |

## Layouts, kinds and related APIs

These are speedups over the baseline on worker2. The method and function forms
use the same numeric kernels. The in-place benchmark copies the source
before each `a.sort()` on both platforms. `np.sort_complex` sorts in the original
dtype before converting. Its existing output-width difference remains for
8- and 16-bit integers, where NumPy returns complex64 and NumSharp complex128.

| Workload | Cases | Minimum | Median | Maximum |
| --- | ---: | ---: | ---: | ---: |
| Original 1-D cases | 45 | 1.27× | 3.93× | 58.40× |
| Wider inputs | 30 | 1.01× | 2.42× | 57.66× |
| Already sorted | 15 | 2.62× | 43.81× | 105.20× |
| Decreasing | 15 | 1.33× | 6.93× | 65.87× |
| Constant | 15 | 6.27× | 23.72× | 62.67× |
| Stable ascending | 15 | 1.33× | 4.92× | 58.73× |
| Descending | 15 | 2.23× | 51.82× | 584.34× |
| Copy then a.sort() | 15 | 1.32× | 4.90× | 58.89× |
| np.sort_complex | 15 | 1.27× | 3.79× | 21.67× |
| Column sort, axis 0 | 15 | 0.99× | 1.31× | 7.80× |
| Row sort, axis 1 | 15 | 1.02× | 2.05× | 44.81× |
| Transpose, axis=None | 15 | 1.34× | 3.82× | 31.04× |
| Every second input | 15 | 1.36× | 4.55× | 34.05× |
| Broadcast rows | 15 | 1.00× | 2.08× | 14.62× |
| Transposed view | 15 | 0.98× | 1.32× | 7.71× |
| 16-element rows | 15 | 1.01× | 1.17× | 4.30× |
| Stable descending | 15 | 2.26× | 15.14× | 177.36× |

**Small regressions.** Of the 300 cases, 298 were faster. The two exceptions
were float64 on a transpose (0.981×) and Decimal along axis 0 (0.990×).
In five additional process passes those two measured 0.982× and 0.996×.
The extra column checks ranged from 0.994× to 1.032× for int8, uint8,
float64 and Decimal. Complex128 improved by 1.97–1.99× on those layouts.

The ordinary matrix is 128 × 512, with 16-element rows measured separately on
4096 × 16. The transpose sorts the last axis of a 512 × 128 view. The flattened
case takes `axis=None` on the same view. The strided input selects `[1::2]`
from 131,072 elements. The broadcast input repeats 512 values across 128 rows.
Sorted, decreasing, constant, stable, descending, stable descending, method and
complex-conversion cases have 100K elements. The wider cases use 100K and 1M,
with random bits for integers, varied exponents for real floating types, and
larger scaled Decimal coefficients. Boolean and complex use the original
distribution in both sets.

## Implementation

- [AxisSort](../../src/NumSharp.Core/Backends/Default/Sorting/AxisSort.cs)
  flattens once in C order for a null axis and retains KEEPORDER for a specified
  axis. One- and two-dimensional value sorts walk the exact offsets and strides
  directly. Higher ranks retain the all-but-axis iterator.
- [The value kernels](../../src/NumSharp.Core/Backends/Default/Sorting/AxisSort.Values.cs)
  share a lazily rented workspace across lines. Contiguous 32- and 64-bit
  keys can alternate with the result buffer. A narrow stepped view with the
  same byte stride still gets separate scratch. Monotone lines can skip the
  sort, and a descending value sort can reverse an ascending result when
  every tie is bit-identical and there are no NaNs.
- Canonical Boolean lines use SIMD counting where available. Noncanonical
  bytes retain their unsigned ordering. Compact integers use bounded counting
  with a range check before any writes. Long 16-bit lines can count the entire
  domain. Other inputs retain the radix fallback. Short strided byte lines
  use a radix pass after counting proved slower at 128 elements.
- [64-bit radix sorting](../../src/NumSharp.Core/Backends/Default/Sorting/RadixSort.cs)
  can order the upper words first and refine only their ties. SIMD float key
  conversion stops before negative zeros and NaNs. Float16 uses reversible
  two-byte keys. Complex values sort by real part first, then by imaginary
  part within tied groups. Eligible Decimal keys use signed billionths with
  exact integer arithmetic. The original Decimal values are gathered so their
  scales survive. Other Decimal inputs use comparison sorting.
- Stable Half and complex sorts now retain distinct zero signs and NaN
  payloads in tie order. Stable Decimal ties preserve the input encodings.
  The default comparison fallback remains for exceptional inputs. Text
  dtypes use their separate existing kernels. No new threads, dependencies,
  public options or changes to index sorting were introduced.

## Verification

The comparison uses detached builds of `081391ee` and `54b60f9e`.
NumPy used seed 42 for the original 45 cases. All input hashes
matched the earlier sweep, including Decimal after reconstructing the
original float64 reference from its integer thousandths.
The combined branch at `531e8e0b` includes the strided-reduction changes
from `journey5` at `a8d19440`.

On worker2 (Linux x64, Xeon Platinum 8269CY, .NET 10.0.15 Release, NumPy 2.5.4)
the two builds ran in separate assembly load contexts in the same process.
NumPy and that process shared a pinned core. Up to eight independent cases
ran at once. Tiering and ReadyToRun were off. Each round rotated the execution order.
Workers targeted 12 ms per window with three to nine timed rounds after warm-up.
The ratios use the best warm per-call time for each implementation. The CSVs also give pooled means and the range of
pass-level gains. Each of the 300 cases retained three process passes.
The host monitor excluded 39 rounds for clock changes, leaving 7,905 rounds.
The shared worker recorded no thermal throttling.
The 10M and repeat cases ran separately.

On Windows x64, .NET 8 Release improved all 45 original cases with a
4.12× median gain.
That local run used a two-CPU affinity mask with the same inputs and three
passes. Treat its times separately from the Linux measurements.

Every case checked shape, strides, dtype and output before timing. Both
managed builds had identical output bytes on the timing cases. NumPy values
matched including the wider complex outputs. Decimal inputs used integer
thousandths and a float64 projection check. The extra worker2 audit covered
300 cases including heapsort, mergesort and reversed views.

[Regression tests](../../test/NumSharp.Tests/Sorting/np.sort.ValueKernels.Test.cs)
cover integer limits, late outliers, full 16-bit domains, tied high words,
noncanonical Boolean bytes, stable payloads and scales, reversed and stepped
views, transposes and a three-dimensional in-place sort. A separate Windows
guard-page sweep used 25 lengths across all 15 dtypes and five sort modes
(1,875 checks per runtime), including all 65,536 Half bit patterns.

**Tie ordering.** Stable, mergesort and both descending modes matched NumPy
including the bits checked in the sweep. Stable and mergesort now match
in 88 cases per runtime where the previous Half or complex results differed.
In 52 default ascending cases per runtime the values agreed but tied bits
differed from NumPy (21 float32, 20 float64, 7 complex128 and 4 float16).
All 52 matched the original NumSharp bits. NumPy's default sort can reorder
signed zeros and NaN payloads according to the platform. Use the stable
kind when the order of ties matters.

### Release gates

| Check | .NET 8 | .NET 10 |
|---|---:|---:|
| Sorting tests under guard pages | 294 passed | 294 passed |
| Value-sort tests with hardware intrinsics disabled under guard pages | 59 passed | 59 passed |
| Candidate unit suite with CI exclusions | 24,257 passed | 24,263 passed |
| Combined unit suite with CI exclusions | 24,264 passed | 24,270 passed |
| Candidate NumPy oracle, FuzzMatrix | 252 passed | 252 passed |
| Combined NumPy oracle, FuzzMatrix | 252 passed | 252 passed |

Each unit suite skipped 284 tests. Each oracle run skipped 13 tests.
The candidate's first .NET 8 suite missed the unrelated `np.nonzero`
wall-clock assertion by 1 ms. It passed alone, on the complete rerun and
on the combined branch. With hardware intrinsics disabled, the broader
sorting suite's `argpartition` path test failed on both the original and
changed assemblies. That test requires a vectorized edge-selection path.
The ordinary guard-page runs and both targeted scalar runs passed.
