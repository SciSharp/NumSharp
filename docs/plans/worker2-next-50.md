# The next 50 DefaultEngine performance gaps on worker2

**Measured on December 18, 2026.** The [original order](worker2-next-50-summary.csv)
starts at rank 11 in worker2's December 6 managed profile. The first 50 names
(ranks 11–60) cover 452 dtype and size combinations. NumPy still leads on
46 of those names by geometric mean. I also measured ranks 61–74 to find 50
remaining gaps. The current ranks cover those 64 names. The original top ten
and ranks 75 onward were outside this run.

- **Largest operation gap** — NumPy runs `a.sort()` 5.61× faster across six cases.
- **Largest individual ratio** — `np.sum(col_slice)` on int32 at the 100K tier.
  The view spans 316 rows and 90 columns. It took 0.016 ms in NumPy and 1.025 ms in NumSharp
  (64.66×).
- **Largest time difference per call** — `np.arctan2(a, b)` on float64 at 10M,
  52.778 ms in NumPy and 354.591 ms in NumSharp. The gap was 301.8 ms.
- **NumSharp now leads** on `np.zeros`, `np.imag(a)`, `np.sin` and `np.iscomplex(a)`
  by geometric mean. Individual sizes and dtypes can still favor NumPy.

## Current top 50

See [all 15 dtypes for ranks 1 to 10](worker2-top-10-dtypes.md) for the follow-up measurements.

NPY/NS divides NumPy time by NumSharp time. Lower values mean larger gaps.
Each case has equal weight within its operation. The last column shows the
single lowest ratio expressed as NumPy's speed advantage. The [case data](worker2-next-50.csv)
include actual array shapes, elapsed times per call, retained passes, variation
and result checks. Each tier names a benchmark setting. For example, the 10M
value sorts use one million elements and the 10M 2-D FFTs use 1,000 × 1,000.

| Now | Dec 6 | Operation | Dec 6 NPY/NS | Now NPY/NS | NumPy faster by | Worst current case (dtype · tier · gap) |
|---:|---:|---|---:|---:|---:|---|
| 1 | 21 | `a.sort() [ndarray]` | 0.154× | 🔴 0.178× | 5.61× | int32 · 100K · 8.95× |
| 2 | 30 | `np.sum(col_slice)` | 0.205× | 🟠 0.202× | 4.95× | int32 · 100K · 64.66× |
| 3 | 26 | `np.sort(a)` | 0.174× | 🟠 0.203× | 4.92× | int64 · 10M · 9.93× |
| 4 | 28 | `np.arctan2(a, b)` | 0.195× | 🟠 0.220× | 4.55× | float32 · 100K · 17.82× |
| 5 | 29 | `a.partition(kth) [ndarray]` | 0.201× | 🟠 0.236× | 4.24× | int32 · 100K · 10.25× |
| 6 | 31 | `np.sort_complex(a)` | 0.210× | 🟠 0.250× | 4.01× | int64 · 10M · 6.89× |
| 7 | 33 | `np.partition(a, kth)` | 0.223× | 🟠 0.271× | 3.69× | int32 · 100K · 9.97× |
| 8 | 12 | `np.arcsin(a)` | 0.117× | 🟠 0.360× | 2.78× | float32 · 100K · 16.83× |
| 9 | 13 | `np.arccos(a)` | 0.118× | 🟠 0.376× | 2.66× | float32 · 100K · 16.13× |
| 10 | 14 | `np.expm1` | 0.119× | 🟠 0.382× | 2.62× | float32 · 100K · 9.21× |
| 11 | 16 | `np.arcsinh(a)` | 0.124× | 🟠 0.393× | 2.54× | float64 · 100K · 7.10× |
| 12 | 36 | `a.argpartition(kth) [ndarray]` | 0.354× | 🟠 0.401× | 2.49× | int32 · 100K · 3.58× |
| 13 | 15 | `np.asinh(a)` | 0.122× | 🟠 0.403× | 2.48× | float32 · 100K · 6.94× |
| 14 | 40 | `np.angle(a)` | 0.383× | 🟠 0.410× | 2.44× | float32 · 10M · 8.78× |
| 15 | 19 | `np.log2` | 0.140× | 🟠 0.412× | 2.43× | float32 · 100K · 8.17× |
| 16 | 17 | `np.atanh(a)` | 0.127× | 🟠 0.414× | 2.41× | float32 · 100K · 9.82× |
| 17 | 18 | `np.arctanh(a)` | 0.130× | 🟠 0.414× | 2.41× | float32 · 100K · 9.72× |
| 18 | 37 | `np.argpartition(a, kth)` | 0.362× | 🟠 0.417× | 2.40× | int64 · 10M · 3.97× |
| 19 | 23 | `np.tanh(a)` | 0.161× | 🟠 0.435× | 2.30× | float64 · 100K · 4.99× |
| 20 | 20 | `np.log1p` | 0.149× | 🟠 0.445× | 2.25× | float32 · 100K · 7.85× |
| 21 | 41 | `np.fft.fftn(a)` | 0.453× | 🟠 0.458× | 2.18× | int32 · 100K · 3.02× |
| 22 | 67 | `np.sign` | 0.611× | 🟠 0.465× | 2.15× | float32 · 100K · 9.80× |
| 23 | 44 | `np.fft.ifftn(a)` | 0.465× | 🟠 0.474× | 2.11× | float64 · 100K · 2.90× |
| 24 | 39 | `a.resize(shape) [ndarray]` | 0.364× | 🟠 0.478× | 2.09× | float64 · 100K · 2.68× |
| 25 | 42 | `np.asfortranarray(a)` | 0.462× | 🟠 0.481× | 2.08× | float64 · 10M · 2.68× |
| 26 | 48 | `np.fft.fft2(a)` | 0.491× | 🟠 0.482× | 2.07× | int32 · 100K · 2.97× |
| 27 | 47 | `np.fft.ifft2(a)` | 0.484× | 🟠 0.489× | 2.04× | float64 · 100K · 2.93× |
| 28 | 45 | `np.matvec(a, b)` | 0.475× | 🟠 0.495× | 2.02× | int32 · 10M · 2.81× |
| 29 | 25 | `np.acosh(a)` | 0.164× | 🟡 0.518× | 1.93× | float32 · 100K · 7.25× |
| 30 | 49 | `np.fft.rfftn(a)` | 0.498× | 🟡 0.519× | 1.93× | int32 · 100K · 2.61× |
| 31 | 64 | `np.meshgrid(x, y)` | 0.590× | 🟡 0.520× | 1.92× | float64 · 10M · 5.00× |
| 32 | 46 | `np.fft.irfftn(a)` | 0.482× | 🟡 0.522× | 1.92× | float64 · 100K · 2.77× |
| 33 | 24 | `np.arccosh(a)` | 0.163× | 🟡 0.522× | 1.92× | float32 · 100K · 7.31× |
| 34 | 51 | `np.fft.irfft2(a)` | 0.504× | 🟡 0.522× | 1.91× | float64 · 100K · 2.82× |
| 35 | 56 | `np.poly(roots)` | 0.544× | 🟡 0.522× | 1.91× | int32 · 1K · 1.95× |
| 36 | 27 | `np.exp` | 0.178× | 🟡 0.522× | 1.91× | float64 · 100K · 5.03× |
| 37 | 59 | `np.einsum(subscripts, operands)` | 0.564× | 🟡 0.543× | 1.84× | int32 · 100K · 5.44× |
| 38 | 55 | `np.fft.rfft2(a)` | 0.540× | 🟡 0.554× | 1.80× | int32 · 100K · 2.69× |
| 39 | 50 | `matrix * 2.0` | 0.500× | 🟡 0.564× | 1.77× | int32 · 10M · 2.22× |
| 40 | 52 | `np.linalg.matrix_power(a, 3)` | 0.527× | 🟡 0.566× | 1.77× | float64 · 100K · 4.41× |
| 41 | 53 | `np.linalg.multi_dot(arrays)` | 0.537× | 🟡 0.582× | 1.72× | float64 · 10M · 4.09× |
| 42 | 63 | `np.diag_indices(n)` | 0.584× | 🟡 0.584× | 1.71× | float64 · 10M · 1.72× |
| 43 | 32 | `np.log` | 0.212× | 🟡 0.588× | 1.70× | float64 · 100K · 3.50× |
| 44 | 68 | `np.dstack([a, b])` | 0.612× | 🟡 0.615× | 1.63× | int32 · 100K · 2.75× |
| 45 | 60 | `np.arange(N)` | 0.570× | 🟡 0.624× | 1.60× | int32 · 100K · 4.13× |
| 46 | 57 | `a.argsort() [ndarray]` | 0.553× | 🟡 0.635× | 1.57× | float64 · 10M · 2.24× |
| 47 | 34 | `np.unique_counts(a)` | 0.319× | 🟡 0.646× | 1.55× | int32 · 10M · 2.44× |
| 48 | 58 | `np.indices(shape)` | 0.560× | 🟡 0.646× | 1.55× | float64 · 10M · 2.85× |
| 49 | 71 | `np.linalg.tensordot(a, b)` | 0.631× | 🟡 0.682× | 1.47× | float64 · 10M · 3.83× |
| 50 | 62 | `np.column_stack((a, b))` | 0.579× | 🟡 0.711× | 1.41× | int32 · 100K · 2.32× |

## Other names checked

| Now | Dec 6 | Operation | Dec 6 NPY/NS | Now NPY/NS | NumPy faster by | Worst current case (dtype · tier · gap) |
|---:|---:|---|---:|---:|---:|---|
| 51 | 72 | `np.stack([a, b], axis=1)` | 0.634× | 🟡 0.720× | 1.39× | int32 · 100K · 1.99× |
| 52 | 73 | `a[N/10:9N/10] * 2` | 0.641× | 🟡 0.746× | 1.34× | float64 · 1K · 2.98× |
| 53 | 70 | `np.fft.rfftfreq(n)` | 0.630× | 🟡 0.750× | 1.33× | float64 · 1K · 1.44× |
| 54 | 43 | `np.r_(a, 0, 0, b)` † | 0.465× | 🟡 0.923× | 1.08× | float64 · 10M · 2.01× |
| 55 | 38 | `np.cos` | 0.362× | 🟡 0.952× | 1.05× | float32 · 100K · 2.23× |
| 56 | 74 | `np.r_(0:N)` | 0.646× | ✅ 1.044× | — | int32 · 10M · 2.13× |
| 57 | 35 | `np.sin` | 0.352× | ✅ 1.076× | — | float32 · 100K · 2.27× |
| 58 | 54 | `np.iscomplex(a)` | 0.539× | ✅ 1.517× | — | float64 · 10M · 1.04× |
| 59 | 61 | `np.full` | 0.579× | ✅ 1.558× | — | float64 · 1K · no loss |
| 60 | 66 | `np.full_like(a, 42)` | 0.610× | ✅ 1.599× | — | float32 · 1K · no loss |
| 61 | 65 | `np.ones` | 0.610× | ✅ 1.627× | — | int64 · 100K · no loss |
| 62 | 69 | `np.ones_like(a)` | 0.622× | ✅ 1.698× | — | float64 · 100K · no loss |
| 63 | 22 | `np.imag(a)` | 0.155× | ✅ 2.184× | — | float16 · 10M · 1.20× |
| 64 | 11 | `np.zeros` | 0.115× | ✅ 2.486× | — | float64 · 10M · 1.01× |

† The December 6 `r_` workload used double zeros in C# and dtype-matched zeros
in NumPy. That promotes the C# int32 case to float64. In a private copy of the
runner I changed only the two int32 scalar arguments for those timings and
confirmed matching int32 outputs at all three sizes. The case CSV preserves
the mixed-dtype ratios in `original_mixed_dtype_npy_over_ns`. The historical
rank still reflects the old workload.

## Where time goes on large arrays

These five operations had the largest time differences per call, counting
aliases once. Timings are milliseconds. Workload frequency
determines which gaps matter most in an application.

| Operation | Input dtype | NumPy input shapes | NumPy | NumSharp | Extra time |
|---|---|---|---:|---:|---:|
| `np.arctan2(a, b)` | float64 | 10,000,000 and 10,000,000 | 52.78 | 354.59 | 301.81 |
| `np.arctanh(a)` | float64 | 10,000,000 | 42.87 | 305.02 | 262.14 |
| `np.asinh(a)` | float64 | 10,000,000 | 54.46 | 289.07 | 234.61 |
| `np.angle(a)` | float32 | 10,000,000 | 25.35 | 222.45 | 197.10 |
| `np.arcsin(a)` | float64 | 10,000,000 | 36.20 | 229.79 | 193.59 |

Start by comparing the int32 column sum with the same reduction on a
contiguous copy. The benchmark precomputes `a[:, 10:100]` so the measured time
excludes slice construction. For large dense arrays, profile `arctan2` first.
Compare sorting and partitioning together, keeping the in-place benchmarks'
copy costs separate from the selection and ordering loops.

## Validation and interpretation

The December 6 profile at `b0352f7a` contains 5,002 managed pairs. I applied
[the dashboard exclusions](../../benchmark/scripts/merge-results.py) to its
4,969 successful cases. That left 4,198 cases across 413 operation labels and
reproduced the earlier top ten, including the 78.07× and 41.29× gaps for
`empty_like` and `empty`. The original ranks 11–60 included 144 cases at 1K,
154 at 100K and 154 at 10M. I repeated those cases and 112 from the next
14 names using the same benchmark IDs, sizes, dtypes and assigned cores.

For each case, divide total measured nanoseconds by total calls separately
for each runtime. Divide the two means, then take the geometric mean of the
case ratios per operation label. Aliases and ndarray methods keep their own
rows. The dashboard rules apply again to the retimed cases. They
exclude 13 retimed cases with either mean below 1 µs or NPY/NS above 20×.
The summary CSV also gives the fresh geometric mean over every original case
in `fixed_cohort_npy_over_ns`. Including those 13 cases changes the order but
leaves the same 50 operations in the table.

The biggest gaps have shifted away from float16.
Among the 20 original names with float16 coverage, the lowest float16
geometric mean was 0.930× for `np.arctan2(a, b)`. The slowest
`arcsin`, `arccos` and `expm1` cases are now float32.

### Timing controls

- Worker2 ran Linux x64 on a Xeon Platinum 8269CY with NumPy 2.5.4, Python
  3.12.16 and .NET 10.0.15. I built the managed engine in Release from
  `journey5` at `da82be99` and used the December 6 paired runner in a scratch
  directory. Its C# harness hash matched the archived build. Each pair used
  the same pinned core, alternating the two sides. BLAS and OpenMP used one
  thread. Tiered compilation and ReadyToRun were off. The paired worker
  released outputs where supported.
- Three independent process passes used up to 16 concurrent pairs for 1K
  and 100K, and eight for 10M. These were focused reruns with the host's
  normal clock policy, 20 ms target windows, warm-up excluded, and 15–35
  rounds for typical cases. The December campaign used a fixed 2.5 GHz clock
  and longer windows. Both sides were retimed here. Changes in NPY/NS
  between dates cannot establish a code-only speedup.
- I used the benchmark's quiet check and host monitor. A flag on either
  side excluded that pass for the entire case. I repeated affected cases
  on their assigned cores, excluded work on cores 2 and 4 during another
  benchmark, and kept at most one clean result per original pass. The runner treats
  normal paired-worker scheduling pressure as a note. No thermal throttling
  was recorded during these timings.
- The final sample has 1,624 retained case passes and 39,810 paired
  rounds across 564 cases (496 with three passes, 68 with two). The median
  relative half-width of the per-case 95% bootstrap interval is 1.24%.
  Intervals resample whole paired rounds 2,000 times. They describe variation
  within this run. The CSV includes pass ranges, steady warm-ups and timed
  JIT events. Removing rounds with a JIT event leaves the top ten unchanged.
  Treat ranks 2 and 3 as a tie for planning. The cutoff is also close, with
  `column_stack` at 0.711× and `stack(axis=1)` at 0.720×.

### Output checks

The harness recorded array inputs for 498 cases. Their dtypes, shapes
and byte hashes matched. The harness captured no array inputs for the other 66.
For methods that immediately dispose their results, I returned the arrays
in a separate untimed audit. I also unpacked both outputs of `unique_counts`
and `meshgrid` for comparison.

| Check | Original 50 | All 64 |
|---|---:|---:|
| Matching dtype, shape and C-order byte hash | 312 | 423 |
| Every floating-point element within tolerance | 101 | 102 |
| Partition multiset, pivot and both sides valid | 36 | 36 |
| Argsort permutation gives NumPy's sorted values | 3 | 3 |
| Total | 452 | 564 |

The hash is the first 16 hex digits of SHA-256. For differing floating-point
hashes, the audit checked every element with NumPy `isclose`, equal NaNs and
both tolerances set to the runner's dtype threshold (float16 1e-2, float32
1e-4, float64 and complex128 1e-9). Index results must be permutations.
Partition checks used the benchmark's middle index and compared its value
with NumPy's. These checks validate the measured inputs. They do not establish
bitwise parity for every input or replace the full oracle suite.

The source was `/srv/bench/finalize2/profile.managed.json` in worker2's
benchmark container (SHA-256
`41edd1db2d0bcfdee17a8532107fc06d9c90e4322c8011ac62e8a02e49b3c874`).
The runner ID was `268ab19af4d1`. The measured `NumSharp.dll` had SHA-256
`8610e3d0b1c7234305d4d81be869682010a7ba021f05477800b3fb6c516f35c3`.
The published dashboard and production code are unchanged.
