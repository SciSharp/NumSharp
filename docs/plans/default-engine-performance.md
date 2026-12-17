# DefaultEngine performance plan

Track each change here from measurement through integration on `journey5`. The estimates below compare isolated
prototypes with the managed engine at `a05a2246` on an i9-13900K, .NET 10 Release, using NumPy 2.4.2 as the
reference. They apply to the specified inputs only. Remeasure on `journey5` with its pinned NumPy before closing a row.

| Work item | Status | Original evidence | Parity checks |
|---|---|---|---|
| Reuse repeated rows in integer reductions | Integrated | 318× for `sum` of a 1024×1024 int32 broadcast row along axis 1 | Integer promotion and wraparound, output layout, masks, offsets and strides |
| Cast each distinct value once and fill the output columns | Planned | 16–42× for repeated rows, depending on dtype and size | Preserve `order='K'`, conversion semantics, aliasing and writeability |
| Vectorize Boolean to float16 conversion | Planned | 127× for 1,048,576 contiguous values | Normalize all nonzero storage bytes, check SIMD tails and scalar fallback |
| Fuse dense float64 `isclose` | Planned | 12–17× for 1–4 million values with default tolerances | Preserve reference-operand asymmetry, separate rounding, equal infinities and NaNs |
| Reuse the predicate in `allclose` | Planned | The current implementation builds a full mask. Direct reduction remains unmeasured. | Validate inputs before early exit, preserve `equal_nan` and broadcasting |
| Accelerate float16 cumulative sums and products | Planned | About 4× for contiguous inputs | Pin the first element's zero sign, rounding after every step, subnormals, overflow and NaN payloads |
| Reuse the float64 sort result as radix scratch | Planned | 1.25× for 4,194,304 random values, 27× for the strictly increasing shortcut at 1,048,576 | Pin signed zeros and NaN bits. Keep in-place and index sorts separate. |
| Reduce integer rows in physical order when the outer stride is negative | Planned | 8.7× for 1024×1024 int32 | Preserve logical output order and view offsets |
| Fill constant masks for integer `isnan`, `isinf` and `isfinite` | Planned | 10.9× for `isnan` on 1,048,576 int32 values | Preserve result type and order, `out=` and `where=` |

## Repeated integer rows

The baseline is `journey5` at `a3966da8`. The implementation is in `9f5d7233` and `7ad3b0bb`.
For `sum` or `prod` along a single axis, every output reads the same row exactly when every retained axis
longer than one has zero stride. The reduced axis keeps its full length and stride. In particular, summing
along the repeated axis of a broadcast matrix must still count every repetition.

[ExecuteAxisReduction](../../src/NumSharp.Core/Backends/Default/Math/Reduction/Default.Reduction.Add.cs)
passes the row to the existing typed kernel once and fills the rest of the fresh output with the first element's
bits. For R identical rows of width W, this changes the work from O(R × W) to O(R + W). The output owns its
storage and can be written independently. The existing mask, initialization, casting and output validation still run.
The shortcut requires integer input and accumulator types. Floating-point reductions keep their original order.

- [x] Check NumPy 2.5.4 promotion, layout and empty-axis behavior.
- [x] Reuse the existing reduction kernel and materialize independent writable results.
- [x] Verify the specialized and fallback routes, including offset and reversed views.
- [x] Run the unit and oracle suites on both target frameworks and exercise guard pages.
- [x] Measure the original and optimized managed paths and the matching NumPy calls.
- [x] Integrate the verified change on `journey5`.
- [x] Check each entry condition and test the limits of reuse for other dtypes.

### Which conditions are necessary?

At `fc30e9e1`, `ExecuteAxisReduction` reduces a single row as a 1-D array and copies the result bits to a dense
output. That requires identical input rows, equivalent arithmetic and a destination safe to fill in memory order.

For reduced axis `a`, element `k` of output coordinate `j` reads element offset
`base + k * stride[a] + sum(j[d] * stride[d] for d != a)`. A singleton has only coordinate zero.
For any other retained axis, moving just that coordinate from zero to one changes the address by its stride.
Thus zero stride on **every** such axis is necessary and sufficient to prove identical address sequences
without reading the values. The reduced stride can be positive, negative or zero.

The check compared the helper with explicit address enumeration on 142,060 layouts and axis choices. Ranks were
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

**Boolean and Char.** Explicit `dtype=Char` already uses the uint16 loop and benefits today. In the experiment,
removing just the input-type check enabled the default Boolean → int64 and Char → uint64 loops. Integer sums
and products preserve the accumulator bits modulo its width, including overflow. NumPy has no matching Char
type, so the reference uses NumSharp's uint16 convention. All 2,112
results matched the current implementation and NumPy 2.4.2 and 2.5.4 with hardware intrinsics enabled
and again with them disabled. The .NET 10 Release checks used guard pages, noncanonical Boolean bytes,
22 widths, four slice layouts, three axis placements, both operations and both `keepdims` settings.
On a 1024×1024 broadcast, the instrumented A/B measured Boolean `sum` at 668 → 1.00 µs and Char `sum`
at 658 → 0.42 µs. These timings describe the experiment only.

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

### NumPy comparison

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
