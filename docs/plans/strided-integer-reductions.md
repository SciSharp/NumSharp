# Strided Boolean and integer reductions

**Integrated on `journey5` on December 18, 2026.** The [dtype survey](worker2-top-10-dtypes.md)
found the largest single gap in `np.sum(a[:, 10:100])` on uint64.
At the 100K tier on worker2, this 316 × 90 view took **1,026.31 µs
before and 9.15 µs after**. NumPy took 13.99 µs on the same input.
That is a 112.12× speedup over the previous engine. NumSharp now runs
1.53× as fast as NumPy on that input.

[All 480 measurements](strided-integer-reductions.csv) ·
[Additional checks on unchanged paths](strided-integer-reductions-controls.csv) ·
[Regression tests](../../test/NumSharp.Tests/Math/StridedIntegerReductionTests.cs)

## Worker2 results

Gain is old NumSharp time divided by new NumSharp time. NPY/NS is NumPy time
divided by new NumSharp time. Higher is better in both columns. These are
medians over Boolean, the eight signed and unsigned integer dtypes, and Char
compared with NumPy uint16. The benchmark tiers describe the parent array.
The actual reduction inputs are 31 × 22, 316 × 90 and 3162 × 90, respectively.

| Operation | 1K gain | 100K gain | 10M gain | 1K NPY/NS | 100K NPY/NS | 10M NPY/NS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Flat sum | 15.63× | 118.59× | 84.48× | 1.98× | 2.02× | 1.53× |
| Flat product | 14.12× | 38.88× | 34.51× | 1.99× | 1.35× | 1.22× |
| Sum along axis 1 | 2.32× | 8.00× | 5.09× | 3.68× | 3.65× | 2.42× |
| Product along axis 1 | 2.16× | 2.42× | 2.05× | 3.51× | 1.84× | 1.54× |

All 120 column-slice cases for these ten dtypes beat NumPy. All 260 cases
that exercised the new paths improved in each of three process passes.
The gains held for pooled means too. NumSharp beat NumPy in 245 cases. NumPy retained a lead on 12 two-column slices and 3 views stepped in
both dimensions. The largest remaining gap was a two-column uint64 product
(0.71× NPY/NS).

### By input dtype at the 100K tier

The first four numeric columns cover flat reductions. The last two reduce
axis 1. The five inexact dtypes exercise the existing paths. Their median
gain over all 160 control cases was 1.00×. Decimal timings compare the
two NumSharp builds only. NumPy has no native Decimal loop.

| Input | Sum gain | Sum NPY/NS | Product gain | Product NPY/NS | Axis sum gain | Axis product gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bool | 220.37× | 4.12× | 203.64× | 7.22× | 21.06× | 19.57× |
| int8 | 122.27× | 2.24× | 39.02× | 1.38× | 9.03× | 2.55× |
| uint8 | 122.61× | 2.26× | 39.05× | 1.39× | 7.49× | 2.42× |
| int16 | 119.03× | 2.02× | 38.71× | 1.32× | 8.82× | 2.45× |
| uint16 | 118.36× | 2.02× | 38.69× | 1.31× | 8.59× | 2.42× |
| int32 | 109.97× | 1.69× | 38.64× | 1.25× | 8.50× | 2.46× |
| uint32 | 111.90× | 1.70× | 38.72× | 1.26× | 7.17× | 2.40× |
| int64 | 110.40× | 1.52× | 51.55× | 1.59× | 2.86× | 1.46× |
| uint64 | 112.12× | 1.53× | 51.87× | 1.60× | 2.90× | 1.59× |
| Char (uint16 proxy) | 118.81× | 2.04× | 38.73× | 1.32× | 7.30× | 2.40× |
| float16 | 1.00× | 3.46× | 1.00× | 1.13× | 1.00× | 1.00× |
| float32 | 0.98× | 1.24× | 1.00× | 0.78× | 1.00× | 1.00× |
| float64 | 1.01× | 1.24× | 1.00× | 0.80× | 1.01× | 1.00× |
| complex128 | 1.02× | 1.29× | 1.00× | 1.43× | 1.00× | 1.00× |
| decimal | 1.00× | — | 1.00× | — | 0.99× | 1.00× |

### Other strided layouts at the 100K tier

The first five rows reduce the full view. The last two return one value per
run. The stepped input has no unit-stride axis.

| Additional layout at 100K | Shape | Sum gain | Product gain | Sum NPY/NS | Product NPY/NS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reversed rows and columns | 316 × 90 | 118.52× | 38.85× | 2.33× | 1.43× |
| Transposed slice | 90 × 316 | 118.71× | 38.89× | 2.03× | 1.35× |
| Every second row and column | 158 × 158 | 61.99× | 36.30× | 1.28× | 1.37× |
| Two columns | 316 × 2 | 5.20× | 5.11× | 0.96× | 1.00× |
| Slice broadcast three times | 3 × 316 × 90 | 112.71× | 38.13× | 5.16× | 3.77× |
| Reversed, axis 1 | 316 × 90 | 7.50× | 2.44× | 4.08× | 1.96× |
| Transposed, axis 0 | 90 × 316 | 8.05× | 2.42× | 3.65× | 1.84× |

### Controls

The controls include dense inputs, one-dimensional stepped views and
column-slice minima and maxima. Minima and maxima already use their own
reduction paths. Their medians on the ten targeted dtypes were
1.00× for `min` and 1.00× for `max`.

The unchanged one-dimensional int16 sum measured 0.64× in the main
run and 1.56× in six additional process passes. Combining the clean
windows from both runs gave 1.00× for this case. Across 30 one-dimensional
controls the combined median was 1.00×. The controls CSV keeps the
extra run in the `extra_*` columns and the combined measurements in the
regular columns. The main CSV remains the original three passes. An earlier
control attempt overlapped another job and was discarded.

## Implementation and limits

- The [flat dispatcher](../../src/NumSharp.Core/Backends/Default/Math/DefaultEngine.ReductionOp.cs) previously
  passed a multidimensional strided view to a kernel that decoded every flat
  index with division and remainder. As in NumPy's
  `_core/src/umath/reduction.c`, the external iterator now advances between
  inner runs. It supplies the value of the inner stride in elements after
  coalescing, axis ordering and reversal. A single coalesced run keeps the
  existing whole-array route.
- [IntegerReductionRows](../../src/NumSharp.Core/Backends/Kernels/Direct/DirectILKernelGenerator.Reduction.Rows.cs)
  reuses the one-dimensional kernels. Contiguous narrow inputs can use the
  existing bounded AVX2 widening sums. Stepped inputs use the signed stride
  of the run. The accumulator retains the resolved dtype, including explicit
  narrow loops. Modular addition and multiplication permit regrouping. An
  integer product can stop once the accumulator becomes zero.
- [Matrix reductions](../../src/NumSharp.Core/Backends/Default/Math/Reduction/Default.Reduction.Add.cs)
  use the same kernels on noncontiguous 2-D inputs with a unit or reversed
  unit reduction stride, at least 16 elements per run, a nonzero retained
  stride and a signed or unsigned 64-bit accumulator. Reversed runs start at
  the low address. The signed distance between runs preserves output order.
  The existing broadcast reuse and keyword handling stay in place.
- [Boolean counting](../../src/NumSharp.Core/Backends/Kernels/Direct/DirectILKernelGenerator.Masking.Boolean.cs)
  counts every nonzero byte once. For a partial final vector, the load ends at
  the last byte and a mask excludes lanes already counted. Short rows and
  scalar-only machines use the nonzero test directly.
- Floating-point, complex and Decimal operations keep their previous order.
  No new threads, copies of strided arrays, public APIs or native dependencies
  were introduced.

## Reproduction and safeguards

Worker2 ran Linux x64 on a Xeon Platinum 8269CY with .NET 10.0.15 Release,
Python 3.12.16 and NumPy 2.5.4. The managed baseline `081391ee` and final
candidate `11f7edf7` were built in separate detached worktrees. Independent
assembly load contexts in one process held both builds. The second pass
reversed assembly order. Each case alternated baseline, candidate and NumPy
windows on the same pinned core. Up to eight independent cases ran at once.
Tiering and ReadyToRun were off. Each engine was single-threaded.

Python built the inputs with seed 42. All 45 sum inputs on the original
column slice matched the earlier survey hashes. For products the integer
inputs were odd, Boolean inputs were all true, and inexact inputs were ±1.
This forces a full scan even with zero-product termination. Construction,
slicing, validation and warm-up were excluded. NumSharp results were disposed
inside the timed loop.

Three independent passes used nine rounds per case, targeting 14 ms per
window. If the monitor flagged a window, the entire corresponding round was
excluded for all sides. 12,891 rounds remained after 69 exclusions.
The host clock varied. The table uses the best retained time per call on
each side. The CSV also records pooled means, per-pass gain ranges, exact
input and output hash prefixes, and all exclusions. In the CSV, `sumrow`
and `prodrow` mean axis 1, `sumcol` and `prodcol` mean axis 0, and
`one` is the flat parent sliced with `[1::2]`.

Before timing, both builds had to produce identical output bytes and
matching dtypes. The 416 native NumPy cases matched its bytes as well.
The 32 Char cases used uint16. The 32 Decimal cases were checked exactly
against integer thousandths, with unit factors for products. No measured
case raised an exception during reduction. A separate .NET JIT trace
confirmed that the column-sum call reached the new iterator loop and that
the axis call reached the matrix kernel.

## Correctness gates

The Release checks used the final source at `11f7edf7`. The unit filter was
`TestCategory!=OpenBugs&TestCategory!=HighMemory`. The oracle used
`TestCategory=FuzzMatrix` with the repository-pinned OpenBLAS binary for
the backend tests. Performance measurements used the managed engine.

| Check | .NET 8 | .NET 10 |
|---|---:|---:|
| CI unit suite with the pinned bundle | 24,528 passed, 9 skipped | 24,534 passed, 9 skipped |
| NumPy oracle, including the fresh random soak | 265 passed | 265 passed |
| Focused reduction tests under guard pages | 18 passed | 18 passed |
| Guard pages with AVX2 disabled | 18 passed | 18 passed |
| Guard pages with hardware intrinsics disabled | 18 passed | 18 passed |

- The oracle replay used NumPy 2.5.4. The ten fresh seeds generated 24,257
  random-API cases, including Linux C-long results generated under WSL.
- A separate 15,280-case differential check matched both builds against
  NumPy for Boolean, all eight integers and Char as uint16. It covered
  default and explicit accumulators, odd products with modular overflow,
  arbitrary nonzero Boolean bytes, negative steps, gapped rows, transposes,
  broadcasts, single-axis steps and widths up to 65,550. The check passed
  under guard pages on worker2 with NumPy 2.5.4, and on Windows with both
  NumPy 2.4.2 and 2.5.4. The Windows 2.5.4 run also passed with hardware
  intrinsics disabled.
- The regression tests include a gapped row ending immediately before a
  guard page, plus shifted starts, short tails, different retained rows,
  keepdims strides, explicit accumulator widths, empty identities, masks
  and output buffers. The iteration must read the actual inner stride.
  Using the uninitialized cached stride in the first prototype repeated
  the first value of each row and failed the NumPy check.
