# Worker2 timings by dtype for the ten largest remaining gaps

**Measured December 18, 2026** using `journey5` at `0fba8be2`.
The [previous survey](worker2-next-50.md) identified the ten workloads.
This run measures each on **15 input dtypes and three size tiers**. It includes
417 paired timings, 30 NumSharp-only Decimal timings and three expected
rejections. Six additional int32 controls reproduce the earlier input distribution.

[All 150 operation and dtype combinations](worker2-top-10-dtypes-summary.csv) ·
[Per-size timings, inputs and checks](worker2-top-10-dtypes.csv)

The [follow-up on strided reductions](strided-integer-reductions.md) covers the
column-sum gap below, products and reductions along a matrix axis.
The [numeric sort follow-up](sort-values.md) compares all 15 dtypes on the original
inputs and at 10M elements, including `a.sort()` and `np.sort_complex` controls.

## Where NumPy leads

The table preserves the previous rank order. It compares native input dtypes
with matching result dtypes. For each operation the third column identifies
the input with the lowest geometric mean of NPY/NS. The last column shows
the largest gap at any single size. A lower NPY/NS means a larger gap.

| Prior rank | Operation | Slowest input | NPY/NS | NumPy faster by | Worst case (input · tier · gap) |
| ---: | --- | --- | ---: | ---: | --- |
| 1 | `a.sort()` | int64 | 0.130× | 7.72× | int64 · 10M · 9.36× |
| 2 | `np.sum(col_slice)` | uint64 | 0.030× | 33.08× | uint64 · 100K · 72.15× |
| 3 | `np.sort` | int64 | 0.135× | 7.40× | int64 · 10M · 9.19× |
| 4 | `np.arctan2` | float32 | 0.083× | 12.00× | float32 · 100K · 15.99× |
| 5 | `a.partition(kth)` | uint32 | 0.181× | 5.53× | int32 · 100K · 10.36× |
| 6 | `np.sort_complex` | int64 | 0.177× | 5.65× | int64 · 10M · 6.86× |
| 7 | `np.partition` | int32 | 0.195× | 5.12× | uint32 · 100K · 10.02× |
| 8 | `np.arcsin` | float32 | 0.097× | 10.34× | float32 · 100K · 15.97× |
| 9 | `np.arccos` | float32 | 0.097× | 10.28× | float32 · 100K · 15.13× |
| 10 | `np.expm1` | float32 | 0.157× | 6.36× | float32 · 100K · 10.73× |

- **Column sums** are the clearest shared target. NumPy was 28.2–33.1× faster
  for Boolean and the eight integer types by geometric mean. For float16,
  float32, float64 and complex128, NumSharp led by 1.28–3.02×.
  The largest individual loss was uint64 at the 100K tier. NumPy took
  14.10 µs and NumSharp took 1,017.41 µs for a 316 × 90 view.
- **Float32** had the largest relative gap for all four math functions.
  The largest time difference per call among native cases was
  298.4 ms for `np.arctan2` on float64 at 10M.
- **Sorting** has the largest gap on int64. For **partition**, treat int32
  and uint32 as tied. Their order reverses for both operations when using
  pooled means. Method timings include a copy before each mutation. Function
  timings include allocation of the result. Both sides partition at the middle index.

## Full matrix

Each entry is NumPy time divided by NumSharp time. **Below 0.20×** means
NumPy was more than five times faster. Above 1× favors NumSharp.
The two tables separate ordering from reductions and math. Decimal has its
own timing table because NumPy has no matching native dtype.

### Ordering

| Input | `a.sort()` | `np.sort` | `np.sort_complex` | `a.partition(kth)` | `np.partition` |
| --- | ---: | ---: | ---: | ---: | ---: |
| bool | 1.975× | 2.041× | 1.815× | 0.593× | 0.623× |
| int8 | 4.106× | 4.276× | 3.435× † | 0.690× | 0.715× |
| uint8 | 4.594× | 4.720× | 3.765× † | 0.755× | 0.782× |
| int16 | 3.096× | 3.147× | 2.731× † | 0.497× | 0.722× |
| uint16 | 4.397× | 4.494× | 3.674× † | 0.733× | 0.759× |
| int32 | **0.140×** | **0.148×** | 0.207× | **0.183×** | **0.195×** |
| uint32 | 0.281× | 0.296× | 0.373× | **0.181×** | **0.195×** |
| int64 | **0.130×** | **0.135×** | **0.177×** | 0.297× | 0.316× |
| uint64 | 0.282× | 0.285× | 0.375× | 0.297× | 0.314× |
| float16 | 0.433× | 0.433× | 0.433× | 1.025× | 1.047× |
| float32 | 0.377× | 0.393× | 0.424× | 0.263× | 0.275× |
| float64 | 0.287× | 0.300× | 0.327× | 0.316× | 0.342× |
| complex128 | 0.407× | 0.410× | 0.407× | 0.393× | 0.417× |
| Char (uint16 proxy) | 4.388× | 4.490× | 3.691× † | 0.736× | 0.762× |

† NumPy `sort_complex` returns complex64 for int8, uint8, int16 and uint16.
NumSharp returns complex128. The values matched. These timings include the
different output widths. The Char row uses the uint16 reference.

### Column reduction and math

| Input | `np.sum(col_slice)` | `np.arctan2` | `np.arcsin` | `np.arccos` | `np.expm1` |
| --- | ---: | ---: | ---: | ---: | ---: |
| bool | **0.035×** | 0.899× | 0.312× | 0.461× | 0.369× |
| int8 | **0.035×** | 0.914× | 0.490× | 0.541× | 0.263× |
| uint8 | **0.035×** | 0.921× | 0.489× | 0.600× | 0.271× |
| int16 | **0.034×** | **0.131×** | **0.136×** | **0.170×** | 0.200× |
| uint16 | **0.035×** | **0.135×** | **0.136×** | **0.186×** | 0.205× |
| int32 | **0.033×** | 0.208× | 0.307× | 0.303× | 0.324× |
| uint32 | **0.033×** | 0.270× | 0.332× | 0.353× | 0.364× |
| int64 | **0.030×** | 0.223× | 0.327× | 0.333× | 0.354× |
| uint64 | **0.030×** | 0.340× | 0.338× | 0.378× | 0.400× |
| float16 | 3.025× | 0.931× | 2.291× ‡ | 2.374× ‡ | 1.655× ‡ |
| float32 | 1.279× | **0.083×** | **0.097×** | **0.097×** | **0.157×** |
| float64 | 1.328× | **0.137×** | **0.177×** | **0.187×** | 0.282× |
| complex128 | 1.406× | Rejected | 1.077× | 1.095× | 1.043× |
| Char (uint16 proxy) | **0.035×** | **0.140×** | **0.135×** | **0.182×** | 0.201× |

‡ The 1K float16 window fell below the dashboard's 1 µs floor for these
functions. The geometric mean uses 100K and 10M. The raw 1K times are in the CSV.
Both runtimes rejected `arctan2` on two complex128 inputs at every size.

### Decimal timings on NumSharp

These are best warm milliseconds per call. Decimal `arctan2` took
**68.64 seconds** for 10M values. It used one dedicated worker,
one checked warm-up and three single-call windows.

| Operation | 1K (ms) | 100K (ms) | 10M (ms) |
| --- | ---: | ---: | ---: |
| `a.sort()` | 0.167998 | 27.616 | 317.990 |
| `np.sum(col_slice)` | 0.034218 | 1.489 | 14.921 |
| `np.sort` | 0.170983 | 27.997 | 322.706 |
| `np.arctan2` | 6.827 | 685.898 | 68,638.062 |
| `a.partition(kth)` | 0.030521 | 3.728 | 44.505 |
| `np.sort_complex` | 0.173307 | 27.760 | 319.286 |
| `np.partition` | 0.030035 | 3.736 | 44.618 |
| `np.arcsin` | 0.037686 | 5.611 | 639.890 |
| `np.arccos` | 0.039463 | 5.403 | 627.181 |
| `np.expm1` | 0.032390 | 4.072 | 487.973 |

## Result dtypes observed

Both sort forms and both partition forms preserved the input dtype.
NumSharp returned complex128 for `sort_complex` in every case. The width
exceptions for NumPy are marked † above.

| Input | Sum result | `arctan2`, `arcsin`, `arccos`, `expm1` result |
|---|---|---|
| bool, int8 | int64 | float16 |
| uint8 | uint64 | float16 |
| int16 | int64 | float32 |
| uint16, Char | uint64 | float32 |
| int32, int64 | int64 | float64 |
| uint32, uint64 | uint64 | float64 |
| float16, float32, float64 | Input dtype | Input dtype |
| complex128 | complex128 | complex128 except `arctan2`, which both reject |
| Decimal | Decimal | Decimal |

## Workloads and controls

- The sorting and partition workloads use 1K, 100K and **1M** elements. The
  benchmark caps its 10M tier for memory-heavy operations. The column sums
  use the prebuilt view `a[:, 10:100]` over near-square C-order arrays.
  Its three shapes are 31 × 22, 316 × 90 and 3162 × 90. The math functions
  use 1K, 100K and 10M elements.
- NumPy 2.5.4 generated the inputs with seed 42. For paired cases the
  runner loaded the same bytes into owned arrays, checked input hashes and
  verified shapes before timing.
  Sorting and reduction inputs used integers in [−50, 50) or [0, 100),
  Boolean values, or real components in [−50, 50). Complex inputs also had
  imaginary parts. Char used uint16 values. Decimal inputs were integer
  thousandths converted to Decimal before timing.
- The old int32 `arcsin` and `arccos` inputs truncated to zero. This sweep
  uses −1, 0 and 1 for signed integers and 0 and 1 for unsigned integers
  and Boolean inputs. Six separate all-zero controls reproduced the previous cases.
  `np.arcsin` measured 0.607× on zeros and 0.307× on mixed values.
  `np.arccos` measured 0.623× on zeros and 0.303× on mixed values.
  All 102 previously measured input hashes matched across the main and
  control runs. The controls are excluded from the matrix.
- Floating-point math inputs follow the original domains of [−4, 4) for `arctan2`,
  [−1, 1) for inverse sine and cosine, and [0, 10) for `expm1`.
  Unsigned `arctan2` uses magnitudes, Boolean inputs use both values,
  and complex cases use independently drawn imaginary parts.

## Timing and output checks

Worker2 used a Xeon Platinum 8269CY, Linux x64, Python 3.12.16 and .NET
10.0.15 Release. The managed DefaultEngine ran single-threaded. Tiering and
ReadyToRun were disabled. Each Python and C# pair shared a pinned physical
core. Up to eight pairs ran at once, with the long Decimal case on its own
core. First calls, data generation, transfers and output checks were outside
the measured windows. The NumSharp worker disposed each result inside its loop.

The workers alternated sides with a 14 ms target window and 3–9 rounds after
warm-up. The third pass shuffled case order. Cases with limited clean samples
received an extra pass. A monitor flag on either side removed the whole paired
round. Each of the 417 paired cases retained three independent process
passes. Across the 450 workload cases, 11,132 timed rounds remained after
354 exclusions. The host clock was allowed to vary.

This focused dtype sweep uses the benchmark guide's **best warm window** on
each side. The earlier ranking used pooled means. The case CSV includes both
estimators. Only ratios with both times at least 1 µs and NPY/NS at most
20× enter the geometric means. Sizes have equal weight. Differences in workload
coverage and timing methods also affect comparisons with the prior survey.

| Check | Cases |
|---|---:|
| Native input, matching result dtype and identical output bytes | 231 |
| Native input, matching dtype and elementwise tolerance | 66 |
| Native partition, same multiset, correct middle value and valid left and right sides | 78 |
| Native `sort_complex`, values match with wider NumSharp output | 12 |
| Expected complex `arctan2` rejection | 3 |
| Char checked against uint16 | 30 |
| Decimal checked through float64 projection | 30 |
| Total | 450 |

Floating-point checks used NumPy `isclose` at every position, with equal
NaNs and equal absolute and relative tolerances of 1e-2 for float16, 1e-4 for
float32 and 1e-9 for float64 or complex128. Decimal validation compares the
computed values after conversion to float64. It cannot establish agreement
in the last Decimal digits. The checks cover the benchmark inputs only.
The sweep left the production code and published benchmark unchanged.
