---
paths:
  - "src/NumSharp.Core/Backends/Default/Math/Reduction/**"
  - "src/NumSharp.Core/Backends/Kernels/ILKernelGenerator.Reduction*.cs"
  - "src/NumSharp.Core/Statistics/**"
  - "src/NumSharp.Core/Sorting_Searching_Counting/np.{max,min,amax,amin}*.cs"
  - "src/NumSharp.Core/Ma/NDMaskedArray.cs"
  - "test/NumSharp.Tests/Statistics/**"
  - "test/NumSharp.Tests/Math/np.{sum,mean,var,nanvar,nanmean}*.cs"
---

# Reductions

## The reduce prologue

Every `ufunc.reduce`-based reduction checks its arguments in NumPy's order before it reads an element
(`Backends/Default/Math/Reduction/ReductionArguments.cs`, ported from `PyUFunc_GenericReduction`,
`PyUFunc_ReduceWrapper` and `npyiter_fill_axisdata`, with NumPy's texts): a read-only `out=` first ("output array is
read-only"), then a non-bool `where=` ("Cannot cast array data|scalar from dtype(…) to dtype('bool') according to the
rule 'safe'"), the axis, a repeated axis, `out=`'s rank, then the reduction iterator's shape checks over
`[out, input, where]`: the input is never stretched by the mask, the mask may not have more axes than the input, a kept
reduced axis of `out=` must be 1 long, and an `out=` axis of length 1 cannot broadcast. `np.all`/`np.any` (when `out=`
or `where=` is given), the max/min family and the sum family's keyword paths run it. Gates: the `reduce_kwargs` tier
(zero excuses) and `Logic/np.all_any.tuple_out_where.Test.cs`.

A keepdims result is NumPy's allocation, not a reshape: the reduction iterator sorts the kept axes AND the length-1
reduced axes into memory order, so each reduced axis returns at its sorted place with the running stride
(`DefaultEngine.ExpandReducedAxis` / `RelabelKeptAxes`, the keepdims form of `Shape.ReductionOutputShape`; an
F (2, 3, 4) float64 input's `sum(axis=1, keepdims=True)` has NumPy's byte strides (8, 16, 16)).
Every engine reduction that re-inserts axes goes through them (sum / prod / mean / var / std, the max / min family, the
NaN-aware forms, any / all / count_nonzero, the empty-input handlers); a zero-size result has all-zero strides
(`memory-views.md`).

## `np.sum` / `np.prod` / `np.mean` / `np.var` / `np.std`: one signature, NumPy's keywords

One overload each, NumPy's whole signature, and the `ndarray` methods likewise (`var` / `std` without `correction`,
which NumPy's methods refuse). A positional third argument is `dtype` and a fourth `out`; `ddof` is an `int` (0).
- Without the keywords below, each engine member keeps its own routes (the sections that follow, `out=` included).
- `initial=` / `where=` (sum, prod): `DefaultEngine.AddMulNumPy` (`Default.Reduction.AddMul.Keywords.cs`) runs
  `PyUFunc_ReduceWrapper`'s order: the parsed arguments, the axis, the text loop (a `StringDType` sum concatenates from
  `initial=` over the selected elements, `NDVStringReduction.SumNumPyKeywords`; StringDType's add has no identity, so a
  mask needs `initial=`), the loop (`dtype=`, else `promote_types(out, a)`, else NEP 50's accumulator), the shape checks,
  `initial=` packed by `ReductionInitial` or the identity, the result SET to it (an `out=`'s old values are gone), then
  `NumPyReduceIterator` with NumPy's loops: `NumPyAddLoops` (inexact), `NumPyIntegerAddMulLoops` (modular, any order),
  bool's logical OR / AND, `NumPyMultiplyLoops` (float: the SEQUENTIAL reduce form keeping the running value's NaN, the
  elementwise form the second operand's; float16 in float32, narrowed per call; complex128: MSVC's contracted
  `loop_scalar` for the reduce form, `simd_cmul` elementwise). Any 0-d true mask is no mask (add and multiply have
  identities). The add reduce form keeps the RUN's NaN over the out's (`AddRunSum`), as NumPy's compiled loop does.
- `where=` (mean): `MeanWhereNumPy` (`Default.Reduction.MeanVarStd.Keywords.cs`): `_count_reduce_items` =
  `umr_sum(broadcast_to(where), axis, intp, keepdims)` FIRST (broadcast_to's error, then ufunc.reduce's axis rule: a 0-d
  input takes axis 0), the masked sum, the per-output division, float16's result rule. Only the C# `true` literal
  (`WasPythonBool`) is NumPy's `where=True`; an explicit 0-d true array is a mask, as `np.True_` is.
- `where=` / `mean=` / `correction=` (var, std): `DdofWithCorrection` first (fromnumeric's rule), then
  `VarStdKeywordsNumPy`: the counts, `mean=` AS GIVEN (no division, no cast: the deviations take `a - mean`'s dtype, an
  int32 array with a weak integer mean wraps in int32) or the masked mean, `x` in NumPy's ufunc layout, the square in
  NumPy's three forms (a complex `x` squared into its `real` view, which the last sum reads at stride 2), the masked last
  sum into `out`, `max(count - ddof, 0)` per output (`CountsMinusDdof`), `_std`'s sqrt.
- A numpy.matrix operand takes the matrix method's rules (`matrix.md`).
- The float32 / float64 `np.prod` is NumPy's sequential `FLOAT` / `DOUBLE_multiply` reduce on every route (the owner,
  2026-11-12, reversing NL3 / D24 "Keep SIMD lanes"): each output starts at 1 and multiplies its elements in NumPy's
  iterator order (a contiguous array over every axis in MEMORY order, so an F array column by column; a reversed view in
  its INDEX order, which NumPy does not flip; an axis product in increasing reduced index). A C- or F-contiguous
  product (flat or along an axis; F as the C array of its reversed axes) takes `Default.Reduction.Product.Sequential.cs` (rows: eight independent chains at
  once; an outer axis: NumPy's elementwise form with vectors, the second operand's NaN kept; a run that ends in NaN is
  computed again by NumPy's loop for its NaN bits); every other layout and every cast loop takes `AddMulNumPy`. A flat
  product is NumPy's dependent chain, at NumPy's own speed (1M float64: 1.39 ms, NumPy 1.50; the lanes it replaced took
  0.23 ms); axis products stay fast (a (100000, 8) along axis 1: 0.27 ms, NumPy 1.84). `initial=` / `where=` give the
  same bits as the plain call. NumPy's `initial=None` (copy each output's first element) has no C# spelling. TRAP:
  NumPy's multiply loops (`NumPyMultiplyLoops`) are function-pointer targets the tiered JIT left at tier-0 (5-8x slow);
  they carry `[MethodImpl(AggressiveOptimization)]`.
- Gates: `Math/ReductionKeywords.NumPyPort.Test.cs`, `Math/np.prod.SequentialOrder.Test.cs` (NumPy's bits flat, reversed,
  float32 and along both axes; an overflow before a zero is NaN) and the `reduce_kwargs` tier's sum / prod / mean / var /
  std cells (sections A–E with I `initial=`, D `dtype=`, M `mean=` / `ddof` / `correction=`; the NL12 mask cells and
  np.prod's plain inexact cells are not generated); the fuzz tier's prod cells are strict (no order excuse).
- Axis `sum` and `prod` with an integer **accumulator** (`ExecuteAxisReduction` in `Default.Reduction.Add.cs`) include
  Boolean → int64 and Char → uint64. Callers handle `out=` before this executor, so it always owns a fresh result.
  If every retained axis longer than one has stride zero, each output sees exactly the same row.
  When this saves at least 32 input reads, run the existing kernel once with
  the reduced axis's full length and signed stride, then `ReplicateFirstElement` over the fresh output. Even a zero
  stride on the reduced axis counts every copy. A varying retained axis or a per-row mask precludes this shortcut.
  Without SIMD, same-type integer sums and products still use the typed kernel's scalar loop to keep modular arithmetic.
  Tests in `Math/RepeatedIntegerRowTests.cs`, timings in `benchmark/nditer/probes/repeated_rows_probe.cs`.
- For flat integer `sum` and `prod` on strided views, `TryExecuteElementReductionViaNDIter` uses
  `EXTERNAL_LOOP` when multiple dimensions survive coalescing. Read the unbuffered operand's element stride with
  `GetInnerLoopElementStride(0)`. The cached inner-stride array can still be uninitialized at this point.
  `IntegerReductionRows<T>` reduces each run with the resolved accumulator, so a partial product or sum wraps
  at the requested width. Boolean counting treats every nonzero byte as true. A zero modular product ends the scan.
  A noncontiguous 2-D view with a ±1 reduction stride, a varying retained axis, a run of at least 16 elements and
  a 64-bit integer accumulator can use the same kernels for an axis reduction. Walk each run forward and keep
  the signed stride between runs. Tests in `Math/StridedIntegerReductionTests.cs`, measurements in
  [strided-integer-reductions.md](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/strided-integer-reductions.md).

## `np.prod` / `np.cumprod`: the complex128 and float16 loops

NumPy's multiply loops for these two dtypes have two call forms that round differently, so which calls NumPy's iterator
makes is part of the answer:
- complex128 (`CDOUBLE_multiply`): a call whose out stride is 0 (a flat product, a row whose reduced axis is innermost)
  or whose out overlaps an input other than exactly (every `multiply.accumulate` step, `out[i] = out[i-1] * in[i]`) runs
  `loop_scalar`, which MSVC contracts (`re = fma(a.re, b.re, -(a.im*b.im))`, `im = fma(a.im, b.re, a.re*b.im)`:
  `ILKernelGenerator.PolyLoopScalarComplexMultiply`); a slab (an outer reduced axis, the out advancing with the input)
  runs `simd_cmul`. The imaginary parts often differ by an ULP.
- float16 (`HALF_multiply`): the reduce form multiplies one call in float32 and narrows once (a partial past float32 stays
  inf; one past float16 only does not); the elementwise form narrows every product.
- `np.prod` of a complex128 or float16 LOOP (the input's dtype or `dtype=`) runs `AddMulNumPy` (the keyword path's
  `NumPyReduceIterator`, from the identity) without any keyword too: the axis sort, coalescing, buffered casts (a
  `dtype=float16` cast loop narrows at every `np.getbufsize()` fill) and call forms are NumPy's. np.nanprod of complex
  rides it. One element per output is a product like any other for complex128 (`(1+0j) * x` is not `x` where a part is
  -0.0); the other dtypes' size-1 shortcuts copy it, which is exact but for a signalling NaN's quiet bit (QB-18).
- Complex128 `np.cumprod` copies element zero before multiplying with `loop_scalar` on every route (the IL
  same-type helper, the flat fallback and the axis kernel). Starting at `1+0j` can lose zero signs or propagate
  a NaN from the other component. `CumProd_Complex_CopiesTheFirstElement` and
  `ComplexCancellationOracleTests.ComplexAccumulateFirstValue` pin this distinction from `prod`.
  float16 cumprod narrows every step: NumPy's accumulate never makes a reduce-form call.
- np.evaluate's `Prod` is np.prod: these kernels over the produced blocks, or np.prod itself (`evaluate.md`).
- Gates: `Math/np.prod.ComplexAndHalfLoops.Test.cs` (NumPy-probed bits: every call form, a cast loop whose buffer fills
  change the last bit), the `reduce_kwargs` tier's prod cells.

## Native `complex64` reductions and scans

- Sum, product, extrema and the corresponding ufunc methods keep two float32 components per element.
  `NumPyComplex64Loops` follows the `CFLOAT` loop schedule. A pairwise sum has four complex lanes and
  64-element leaves. On x64 with AVX, a packed leaf adds its lanes in one vector and replays the leaf
  if a NaN needs scalar operand ordering. Product keeps NumPy's separate reduce and elementwise loops.
- Arithmetic scans copy the first value and fold each subsequent value in float32. The axis path keeps
  the input's iteration layout. The flat path reads a dense array or a strided vector directly and
  uses the destination itself for a general C-order copy or cast. An aligned, non-overlapping `out=` of the same
  dtype can be scanned directly when it is disjoint or aliases the input element for element.
- The `complex64_reductions` oracle covers public reductions, scans, `reduceat`, casts, special values
  and nontrivial layouts. `Complex64ReductionTests` checks exact aliases, shifted overlap and an
  indexed reduction on a view ending at its guard page.

## `np.cumsum` / `np.cumprod` along an axis: the accumulate layout and the row route

- Dtype: multiply.accumulate and add.accumulate keep their NEP 50 accumulator at every axis length, a length-1 axis
  included (bool and the narrow signed integers → int64, the unsigned ones and char → uint64; parity QA-09), through
  np.cumprod, ndarray.cumprod and np.nancumprod; the result is a fresh copy.
- Layout (parity QA-36): `PyUFunc_Accumulate`'s outer iterator (KEEPORDER over every axis) allocates the output in the
  input's K order (`AccumulateOutputLayout`, `DefaultEngine.TryKOrderPlan`): a permuted input keeps its memory order, F
  stays F, a reversed axis is laid out forwards. cumsum's NDIter route writes that layout directly; cumprod's routes write
  C, so they run over the input transposed into it (the scan axis renumbered) and relabel (`NDArray.AdoptLayout`). The
  bool → int64 cast of a bool input is laid out as NumPy's ufunc would lay out the bool operand
  (`DefaultEngine.CastInUfuncLayout`: NumPy casts in the iterator's buffers, which never vote, so a broadcast bool input
  still accumulates into C, where astype's K copy would rank its stride-0 axes innermost). The NaN scans inherit the
  layout from NumPy's `_replace_nan` statements (a K copy, then a masked copyto of the fill). A length-1 scan axis
  copies the input into that layout at the accumulator dtype (`LengthOneAxisScan`, cumsum and cumprod), not astype's K
  copy, which keeps a plain F array's strides on the extent-1 axis.
- The row route (`Default.Reduction.ScanRows.cs`, `TryScanRows`): a scan axis that is not innermost in memory, over an
  operand dense in the output's memory order and of the accumulator's own dtype (the eight integer widths, float32,
  float64), runs by whole rows: the first block copied (accumulate copies element 0: a -0.0 or a signalling NaN arrives as
  it is), then `out[j] = out[j-1] op in[j]` as a vector loop over each contiguous block of at least 32 positions. Each
  position sees NumPy's sequential scan, the running value first, so the bytes are the per-position kernels'; only the
  order across positions changes (np.cumsum of a (100, 100, 100) C array along axis 0: 0.6 ms by rows against 2.3 ms
  for the per-position walk; NumPy, which walks per position, 6.8 ms). Bool, char, decimal and complex128 keep
  the per-position kernels (complex128's product is NumPy's contracted loop_scalar form).
- Float16 accumulators (`Default.Reduction.ScanHalf.cs`, `ILKernelGenerator.Scan.Half.cs`) copy the first element's
  bits, then store and carry a float16-rounded prefix after each float32 operation. A new NaN wins, quieted.
  Flat scans use the result as the C-order cast buffer when needed. Both axis operations share the accumulate
  iterator and, with AVX2, use `HalfArithRun` across independent positions in the dense row route.
  `Math/HalfScanTests.cs` pins every binary16 encoding on both schedules.
- `out=` of the wrong shape (parity QA-31; `DefaultEngine.StoreIntoMisfitOut`): the text depends on
  `PyUFunc_Accumulate`'s path. Its outer ITERATOR (an input of more than one dimension after CheckAxis's ravel, a loop
  dtype not equivalent to the input's or the out's, an unaligned operand, an out overlapping the input under
  MAY_SHARE_BOUNDS) raises NpyIter's `Iterator input op_axes[0][k] (==i) is not a valid axis of op[0], which has n
  dimensions `, `operands could not be broadcast together with remapped shapes [original->remapped]: (4,3)->(4,3)
  (3,4)->(3,4) ` or `non-broadcastable output operand with shape (3,1) [remapped to (1,3)] ...` (reversed);
  the direct 1-D path `provided out is the wrong size for the accumulation.`. `AccumulateIteratorShapeError` is shared
  with the StringDType scan. The outs NumPy's accumulate ACCEPTS are stored where its iterator writes (parity QA-54,
  `StoreIntoMisfitOut`): an out with more trailing axes keeps them at index 0, the accumulated axis is cut to the input's
  extent (an extent-1 input writes the first cell only), an extent-1 input broadcasts along the other axes, and an empty
  input along the axis or an empty out returns the out untouched on both paths; the StringDType scan shares the views.
- Gates: `Math/np.cumsum.RowScan.Test.cs` (every vector dtype × C / F / permuted / 4-D × every axis, byte for byte
  against the per-position route, with NaN, ±inf, -0.0 and wrapping integers), `Math/UfuncResultLayout.Test.cs`,
  `Math/NDArray.cumprod.Test.cs`, `Math/OutShapeRefusals.NumPy.Test.cs` (the refusals),
  `Math/np.cumsum_cumprod.AcceptedOuts.Test.cs` (the accepted outs), the `scan` tier and the array-object tiers' scan rows.

## `np.sum` / `np.mean`: the add identity and NumPy's add.reduce

`Backends/Default/Math/Reduction/Default.Reduction.Add{,.Exact,.Identity}.cs`.
- The identity: NumPy's `PyUFunc_ReduceWrapper` assigns the loop's identity (`+0.0` for every inexact loop) and only
  then runs the add loop, for one element and a length-1 axis too, so a sum of only `-0.0` is `+0.0` and a signalling NaN
  comes back quiet. `SumOfOneElement` / `SumOverLengthOneAxis` add the lone element(s) to a 0-d identity with the binary
  add kernel; `amin`/`amax`/`nanmin`/`nanmax` (no identity) copy through `HandleScalarReduction` /
  `HandleTrivialAxisReduction`. Both run before the cast-loop branch (the identity add casts the element itself).
  Inherited by `np.mean` (count division; complex divides by `n+0j` with NumPy's complex loop), `np.average`,
  `np.nansum`/`np.nanprod` (one element: the fused NaN-skipping kernels, which start from the identity), `np.nanmean`,
  `np.trapezoid`, `np.einsum`'s sums and `np.evaluate`'s Sum / Mean / NanSum / NanMean.
- `dtype=` loops: a loop that is neither the input nor its NEP 50 accumulator casts every element first
  (`ReduceAddInCastLoop`: float→int truncates, complex→real keeps the real part, `dtype=bool` is logical OR). An AXIS cast
  loop takes the axis kernel's own float32→float64 widening only where that is NumPy's sequential order (the reduced axis
  not the innermost, `IsSequentialWideningAxisSum`), else casts in blocks of `CastLoopBlockElements` (128K) along the
  outermost kept axis. A FLAT integer / bool cast loop (order-free: modular addition, OR) casts and sums in blocks along
  the outermost axis in memory.
- A cast loop over a RUN longer than one buffer fill (the reduced axis is the operand's innermost in memory and holds more
  than `np.getbufsize()` elements, `IsRunLongerThanTheBuffer`) goes through the reduction iterator
  (`ReduceAddThroughIterator`): NumPy casts and sums one fill at a time, so a run is several pairwise sums, where a cast
  copy is one. It covers `np.sum(dtype=)`, `np.mean` of integers and float16, `np.var` / `np.std` in another loop, `np.nansum`
  and `np.nanmean`, and is faster than the cast copy (1.1x–3x at 10M elements). Never sum a cast copy in one call where NumPy
  passes `dtype=` to the reduction.
- The flat engine (`NumPyAddReduce`; float16 / float32 / float64 / complex128 loops, the input already the loop dtype or
  cast into it) follows NpyIter's call schedule: axes sorted by |stride| and coalesced signed
  (`NumPyMinMaxReduce.FlatIteratorAxes`), then `npyiter_find_buffering_setup`'s cost model (`FlatBufferingDim`; a cast
  operand starts at cost 2). One run is one call in place (any stride; a reversed run in logical order); several runs
  whose inner run exceeds half the buffer are one call each; otherwise the operand is buffered in fills of
  `core·⌊bufsize/core⌋` that never cross an outer block (a cast run: fills of bufsize). Every call is
  `*out += pairwise_sum(call)` (real: 8 accumulators per 128-element leaf, split `n/2` down to a multiple of 8; complex
  `CDOUBLE_pairwise_sum`, 4 accumulators per part; float16's HALF_add narrows the running float32 sum per call). Fills
  follow `np.getbufsize()`. A fill is streamed: ≤ 1024-element sub-ranges of its pairwise recursion, each folded in place
  when it lies inside one run and the fold reads that stride with SIMD loads (the real part of a complex128 array is a
  stride-2 float64 run), else copied/cast into an L1 block (the same bits, no 64 KB buffer).
- `np.mean` of the flat engine is `_mean`: int/bool → the float64 loop, float16 → the float32 loop with a float16 result
  (keepdims rounds twice, float64 → float32 → float16), the quotient by the count in float64; complex through Smith's
  division.
- The folds (`ILKernelGenerator.Reduction.Pairwise{,.Runs}.cs`, `.Half.cs`): run kinds contiguous, reversed (a load plus
  a lane reversal) and stride 2 (two overlapping loads plus blend/permute, never past the last element), a two-leaf
  interleave for nodes whose halves are both leaves, complex two per register at any stride, float16 runs and an AVX2
  gather; `PairwiseFoldIsVectorized` says which strides fold with SIMD.
- Reversed and broadcast operands: an inexact loop over an operand with a stride <= 0 on an axis longer than 1
  (`HasReversedOrBroadcastAxis`) that the exact flat engine and the one-output axis route decline (a broadcast operand
  flat; such an operand along an axis with several outputs; `out=` too) runs `ReduceAddThroughIterator`: the port of
  NumPy's reduction NpyIter (`NumPyReduceIterator`: `DONT_NEGATE_STRIDES`, the axis sort with a stride-0 operand
  abstaining, coalescing, a cast operand buffered in `np.getbufsize()` fills, the reduce double loop) with NumPy's add
  loops (`NumPyAddLoops`, `Default.Reduction.Add.Axes.cs`). So a reversed axis is added in its logical order and a
  broadcast operand is one add-loop call per broadcast row. The loops: the float64 / float32 / decimal elementwise form is
  one call of the binary ufunc's own add kernel over `{o, x, o}` (`DefaultEngine.SameDtypeBinaryInnerLoop`, its
  reversed-run variant for a reversed input), as NumPy's reduction calls DOUBLE_add's inner loop, with NumPy's broadcast
  NaN rule (`NumPyBroadcastNaNRule`: a broadcast value's NaN in the body of a call longer than two vectors, the array
  operand's in its tail, the second operand's otherwise); the several-rows form `BinaryRows` is one call of the 2-D
  kernel's stationary-out variant (`SameDtypeBinaryStationary2DKernel`) for contiguous, broadcast or reversed rows. So
  NumPy's NaN operand order has one copy, the kernels' (a mutant of it fails this gate too). The complex form stays its
  per-part statement (the shared complex add picks a part's NaN differently); `PairwiseOfCopies` (NumPy's pairwise sum of n copies of
  one value, a stride-0 run); HALF_add through `DirectILKernelGenerator.HalfArithRun` in place; a stride-0 buffer fill
  converts one element and replicates it. A decimal input and a cast without dynamic code keep their routes; integer /
  bool loops keep their kernels (exact in any order). Floor: float64 reversed rows along axis 0, memory-bound on both
  sides. Gate `Math/np.sum.ReversedBroadcast.Test.cs`.
- `out=` of another dtype (the engine's `ReduceAdd(..., out)`): the sum is computed in the loop dtype and cast into `out`
  (`DeliverReduction`). Residual: past one buffer fill NumPy carries the partial sum through out's dtype between fills;
  this route rounds into out once. Gate `Math/np.sum.OutDtype.Test.cs`.
- An EMPTY reduction without an identity raises NumPy's `ValueError` on every route (`zero-size array to reduction
  operation maximum which has no identity` from `np.max` / `np.min` / `np.nanmax` / `np.nanmin` / `np.ptp` and
  np.evaluate's `Min` / `Max`; `attempt to get argmax of an empty sequence` from `np.argmax` / `np.argmin`); `ValueError`
  derives from `ArgumentException`, so a handler for that still catches it.
- A sum of SEVERAL NaNs keeps NumPy's (win-amd64) for float16, float32 and float64: in the pairwise sum an accumulator's
  beside an element, the RIGHT one's in the tree over the eight accumulators, for the two halves of a run and for a total
  beside a later run. Every scalar addition of the folds names it (`ILKernelGenerator.AddElement` / `AddPartialSums`:
  `Sse2.AddScalar` is not commutative, so no JIT exchanges its operands; .NET 11 does exchange those of a plain `+`). A
  VECTOR addition keeps the accumulator's only beside a memory operand; between two registers (a reversed or stepped block,
  a widened float16 one) the JIT exchanges the operands since .NET 10, so such a leaf whose sum is a NaN is added again with
  a blend that keeps the accumulators' (`LeafKeepingNaN`, `HalfLeafKeepingNaN`). Gates: `Backends/Kernels/PairwiseSumNaNTests.cs`, `NDEvaluateReductionTests.StreamedReductions_*`.
- Open: a complex128 run chooses its NaN per part (group 8 of `OpenBugs.Reductions.cs`: beside an element the running
  sum's in the real part and the element's in the imaginary one; the right one's elsewhere), and the plain C-contiguous
  sum along an OUTER axis keeps a column's FIRST NaN where NumPy's elementwise add keeps the later row's (the axis
  kernel's slab fold, group 15).
- An axis reduction in a cast loop whose reduced runs exceed the buffer is added one buffer fill at a time, as NumPy does
  (`np.var` / `np.std` / `np.mean` with `dtype=` too); one whose axis leaves ONE output runs the flat schedule
  (`TryExactOneOutputAxisSum`).
- Gates: `sum_identity.jsonl` (zero excuses; section "r" holds axis runs around the buffer size; section "s" holds order-sensitive flat schedules under `np.setbufsize`
  16 / 32, section "o" one-output axis schedules), `reduce_start.jsonl` (zero excuses),
  `Math/np.sum.{Identity,FlatSchedule,CastLoopBlocks}.Test.cs`, `Backends/Kernels/{PairwiseFoldRunKind,CopyRunSubword}Tests.cs`.

## `np.var` / `np.std`: NumPy's `_var` / `_std`

`Backends/Default/Math/Reduction/Default.Reduction.VarStd.cs`, `VarStdNumPy`, statement for statement, reusing the
engine's exact pieces:
- `rcount` after the axis is normalized (an axis on a 0-d array is NumPy's AxisError). The loop is `dtype=`, else float64
  for an integer / bool / Char input, else the input's dtype. `arrmean = umr_sum(keepdims=True)` through `ReduceAdd`
  (np.sum's exact schedules), divided by the count in place as NumPy does (`DivideByCountLikeNumPy`: float16 / float32 in
  float64, complex by Smith's division, an integer loop truncates). `x = arr - arrmean` in NpyIter's layout
  (`DeviationLayout`: `Shape.NpyIterOutputShape` over `arr` and the mean's K-order keepdims layout). The square in
  NumPy's three forms (`x*x`; `real² + imag²` of a complex `x` from a complex or bool input; `(x*conj(x)).real`).
  `ret = ReduceAdd(x², axis, dtype) / max(rcount - ddof, 0)`: NaN or `+inf`, never negative. std is `sqrt(out=ret)`: an
  integer loop raises NumPy's `Cannot cast ufunc 'sqrt' output from dtype('float64') to dtype('int32') with casting rule
  'same_kind'` for an array result and truncates a scalar one.
- No x² buffer where NumPy's order allows it: a flat reduction over one memory run with no cast streams
  `Sum(Square(arr - mean))` through `np.evaluate` (the streamed pairwise sum, bit-identical). Otherwise one `np.evaluate`
  pass fills the squared deviations (`SquaredDeviationExpr`), or the eager ufuncs do for float16 and decimal. Above
  `VarStdChunkMinBytes` (8 MiB of x²) the deviations are computed and summed in chunks, each route byte-identical to the
  one-buffer route: output chunks along the outermost kept axis (`ChunkedDeviationSum`); row blocks with a running
  `np.add(acc, slab, out: acc)` per slab when the reduced axis is outermost (`RowBlockDeviationSum`, NumPy's slab order);
  fills of `np.getbufsize()` folded by `NumPyAddReduce.TryReduceFlat` for a flat cast loop (`FlatFillDeviationSum`).
  `DefaultEngine.VarStdChunkBytesTestOverride` forces them; the oracle's `VarStdChunked` replays the tier through them.
- Decimal: exact decimal arithmetic in np.sum's order (sequential, memory order) and `DecimalMath.Sqrt`; a zero divisor
  raises `DivideByZeroException` (decimal has no NaN).
- The moment kernels `DirectILKernelGenerator.Reduction.Axis.VarStd.cs` and `.Masking.VarStd.cs` have no caller in
  var/std.
- Gates: `varstd.jsonl` (zero excuses: layouts × dtypes × axis × keepdims × ddof, `ddof >= n`, `dtype=` over ten loops,
  special values, `np.setbufsize` fills, order-sensitive sizes) with `VarStdChunked`, `decimal_varstd.jsonl`,
  `Math/np.var.NumPyPort.Test.cs`.

## Dense float32 / float64 rows: eight at a time

`Backends/Default/Math/Reduction/NumPyRowReduce.cs` (sum, mean, var, std) and `Default.Reduction.MinMax.Rows.cs` (max,
min, nanmax, nanmin). One row of 32 elements is four vector additions between a call and a sum across a vector, 27 ns;
eight rows side by side take 3 to 4 ns a row.
- Which rows (`RowWalk.TryStart`): the reduced axes are one dense run from stride 1 (several axes each going on where the
  ones inside it end: an image's pixels), every kept axis has a larger positive stride, two rows or more of two elements
  or more, AVX. NumPy's iterator then hands its loop a whole row at a time, unbuffered. The kept axes may lie in any
  order. Reversed, repeated and stepped layouts keep their routes.
- The bits: each row has its own eight accumulators and NumPy's order (`pairwise_sum`: below 8 elements one after another
  from -0.0, up to 128 the eight and their tree, then the rest, above 128 two halves), and the reduction's +0 at the end.
  Only WHICH NaN comes out depends on the operands' order, which the JIT may exchange: a row whose sum is NaN is summed
  again by the emitted fold (`SumAgain`), and a variance with a NaN goes to `_var`'s statements as a whole. A maximum
  shows NumPy's schedule only in the sign of a zero and in a NaN: rows that end in a zero, and a group with a NaN
  anywhere, are reduced again by `ReduceRow`. An array of zeros therefore costs both passes.
- Callers: `ExecuteAxisReductionNDIter` (every float axis sum without a cast), `AddMulThroughIterator` (a set of axes),
  `VarStdNumPy` and `VarStdKeywordsNumPy` (`RowDeviationSums`: mean and deviations of a row while it is in the cache, no
  array of deviations), `NumPyMinMaxReduce.ReduceAxis`, `StreamPinnedRows` (np.evaluate's sum over a computed operand,
  whose blocks hold rows up to 4 KB two at a time). A new reduction over rows belongs behind `IRows<T>`, not in a loop of
  its own.
- `DivideByCountLikeNumPy` divides a dense float32 sum in float32 up to a count of 2**24 (`MostDivisor`): NumPy's float64
  quotient rounded to float32 is the same number there, because float64 has more than twice the digits.
- Hooks (thread-static): `NumPyRowReduce.Disabled` gives the other routes' bytes, `Runs` proves which route ran. Gates:
  `Math/ReductionOverRowsTests.cs` (NumPy's digests for every row length, every layout and special value against the other
  routes), and the oracle's reduce tiers.

## A few columns, and several axes

The features of samples and the pixels of an image: many short rows reduced along the outer axes. The loops that serve a slab add
one row to the result at a time, which for ten numbers is a call, a load and a store around two additions.
- `NumPySlabReduce.cs`: float32 / float64 sums (mean, var and std with them) of 2 columns up to 1 KB of them, the sums of all
  columns in registers from the first row to the last (100,000 x 10: 0.17 ms, was 1.85). NumPy's order is `out[c] += x[r, c]` row
  after row, and so is this one. Integers take several rows as one wide row through the widening kernels.
- `Default.Reduction.MinMax.Rows.cs`, `TryReduceGroupedRows`: the extremes of a dense slab with rows under 64 bytes, 2 KB of rows
  at a time.
- `Default.Reduction.Add.Stages.cs`: a sum or an extreme over a SET of axes, one axis after the other instead of the port of
  NumPy's walk (`NumPyReduceIterator`), where that gives the same bits: integer sums, their float64 sums while
  `count * max|x| <= 2^53` (`IsOrderFreeSum`), and float sums whose innermost run of memory is reduced (NumPy adds the pairwise sum
  of each run: the runs first, then their sums in the iterator's order; only while a kept axis is the innermost of what is left, because
  over a reduced one there, rows with a gap behind each, the second stage would add pairwise). The mean of the pixels of a (512, 512, 3) uint8 image:
  0.16 ms, was 13. Neighbouring reduced axes that are one run of memory are merged into one axis first (`MergeNeighbours`): as two
  stages they took longer than the walk. Integers whose float64 sum may leave 2^53 are rounded first, as NumPy's buffer does, and summed by
  `NumPySlabReduce` while the innermost axis is kept. Everything else (such sums with the innermost axis reduced, whose pairwise runs
  NumPy's buffers cut; stepped or reversed floats) keeps the walk.
- The bits that depend on the order go back to the older routes: a result that is NaN (which payload survives), and an extreme
  that is a zero when the operand holds a -0.0 at all (`HasNegativeZero`).
- The loops carry `AggressiveOptimization`: without it they run in tier 0, five to ten times slower, for the first 100 ms of a
  process, which is all that a short program sees.
- Hooks (thread-static): `NumPySlabReduce.Disabled` gives the older routes' bytes, layout included, `Runs` proves which ran. Gate:
  `Math/ReductionOverNarrowRowsTests.cs`.

## `np.mean`: NumPy's `_mean`

`Backends/Default/Math/Reduction/Default.Reduction.Mean.cs`, `MeanLikeNumPy`.
- `rcount` is an `np.intp` (a strong int64); np.mean normalizes the axis itself, so a 0-d input refuses every axis. The
  loop is `dtype=`, else float64 for bool/integers, float32 for float16 with a float16 result. `ret = ReduceAdd(arr, axis,
  keepdims, loop)` (np.sum's exact schedules: a cast loop casts each element, an integer loop wraps, the bool loop is OR).
  The division in place: the engine's dense-block division where it is NumPy's quotient (float64, complex by Smith's
  division, float32 while `n <= 2^24`), else `DivideByCountLikeNumPy` (the float64 loop and an unsafe cast back: an empty
  slice's `0 / 0` is INT_MIN, or True). A float16 result rounds twice for an array (float64 → float32 sum → float16) and
  once for a scalar, NumPy's two branches.
- Routes: every float/complex loop along an axis but a length-1 one (its identity add is exact) and every integer/bool
  loop take `MeanLikeNumPy`; the flat float loops take `TryExactFlatMean`. A flat operand that engine declines (a broadcast
  one) keeps the elementwise fold only where it is NumPy's value: the float64 loop over a narrow integer / bool / char
  input whose sum `size × max|x|` stays within 2^53 (int64/uint64 inputs, larger sums, other loops and decimal take
  `MeanLikeNumPy`; the fold costs no memory on a huge broadcast). A broadcast float16 / float32 / float64 / complex128
  operand takes `MeanLikeNumPy` with the `dtype=` loop, its sum np.sum's iterator route.
- np.sum's integer/bool axis routes: an integer → float64 axis sum runs the widening kernel when the sum is NumPy's in
  every order (32 bits or less within the 2^53 bound) or the reduced axis is not the innermost (int64/uint64: sequential
  per output, NumPy's slab order), `IsExactIntegerWideningAxisSum`; a bool axis sum (int64 or float64 loop) counts
  nonzero elements with np.evaluate's CountNonzero axis stream for C/F operands (`TryCountBoolAxisSum`).
- Open: np.sum's cast-loop rows above; the flags of an empty input's mean (over an empty (0, 9, 9) along axis 0 NumPy's
  result is F-ordered, NumSharp's C: the empty-strides gap). The oracle holds np.mean strict in every tier
  (`ByteExactArithmeticUnaryOps`, out of the reduction blankets; `ma.mean` too), without exception.
- Gates: `mean_loops.jsonl` (zero excuses), `Math/np.mean.NumPyPort.Test.cs`, the tightness tests
  `Mean_NoDivergenceIsExcused` / `Mean_ReversedAndBroadcastLayouts_AreNotExcused`.

## Tuple axes: one reduction over the axis set

sum, prod, mean, var, std, max / amax, min / amin and the nan family (nansum, nanprod,
nanmean, nanvar, nanstd, nanmax, nanmin) take NumPy's axis type on np, ndarray and numpy.matrix, and so do the 14
engine members behind them (`ReduceAdd`, `ReduceProduct`, `ReduceMean`, `ReduceVar`, `ReduceStd`, `ReduceAMax`,
`ReduceAMin`, `NanSum` ... `NanStd`: a breaking change for an engine implementer). A tuple of one axis or of every axis
takes the integer / None route (`ReductionArguments.TryIntegerForm`); any other set is NumPy's statements over the WHOLE
set, never a chain of single-axis reductions (two float32 sums over `(0, 2)` of a (3, 50, 7) array differ from the chain
in 34 of 50 outputs): sum / prod through `AddMulNumPy` (the reduction iterator from the identity, every loop), max / min
/ nanmax / nanmin through `MaxMinNumPy` (its seeded exact engines only for one axis or every axis), mean through
`MeanWhereNumPy` (the count is the product of the reduced extents, `ReduceItemCount`), var / std through
`VarStdKeywordsNumPy`, the nan family through its keyword statements (`NanReplacedReduceKeywords`, `NanMeanKeywords`,
`NanVarStdKeywords`). The empty tuple reduces nothing: identity + each element (`np.sum(-0.0, ())` is +0.0, the prod
keeps -0.0), a copy for max / min, and an empty reduced set needs no identity (`np.max(zeros((0, 3)), ())` is the
empty result). Text under a set: StringDType's add / maximum / minimum are not reorderable (two axes or more is NumPy's
"at most one axis may be specified", the None route's answer), its empty tuple computes through an appended axis of
length 1 (`VStringReduceOverNoAxis`), and every loop refusal is the axis-free one.

## `np.any` / `np.all` / `np.count_nonzero` along an axis

Laid out like NumPy's reduction: NumPy allocates the result with `npyiter_new_temp_array` over the reduce iterator, so an
F input gives an F result and a permuted one keeps its memory order. The logical reductions allocate with
`Shape.ReductionOutputShape` (`DefaultEngine.LogicalReductionShape`), `NDAxisIter.ReduceBool` writes each output through
the result's own strides, keepdims re-inserts the axis at its sorted place (`ExpandReducedAxis`; the tuple-axis chain's
result is relabelled once, `RelabelKeptAxes`), and the tuple-axis chain drops its kept
axes with their strides. `np.count_nonzero(a, axis)` is NumPy's own `a.astype(bool, copy=False).sum(axis, dtype=intp)`;
np.sum's bool count route (`TryCountBoolAxisSum`) returns an owning result (never np.evaluate's reshaped keepdims view).
A tuple (`TensorEngine.CountNonZero(a, NDAxis?, keepdims)`) is ONE add.reduce over the axis set in the intp loop
(`ReduceAddOverAxes(truth, axes, keepdims, Int64)`: np.sum's routes for one axis and every axis, the reduction iterator's
`NumPyAddLoops.Int64` for any other set, so an F operand gives an F result); `axis=None` without keepdims is the flat
count as NumPy's scalar, with keepdims a (1, ..., 1) array. A known gap: a 0-d operand's tuple `(0,)` is accepted by
np.all / np.any's tuple route (NumPy: AxisError; `[OpenBugs] ApiParity_AllAny_ZeroDOperand_TupleAxis_IsAxisError`).
A bool C/F operand of at least 16K elements reduced to rank >= 1 runs np.evaluate's Any / All axis stream
(`TryStreamLogicalAxis`; long contiguous rows of 4096 or more stay on the engine's per-row scan). Floor: the "read every
element" F-slab cells at 1M stream from L2 on both sides. Gate: `Logic/np.all_any.ResultLayout.Test.cs` (probed strides
for bool / int32 / U inputs, F, permuted, stepped, tuple axes) and the string oracle's `strcomp` section.

## `np.average`: NumPy's statements

`TensorEngine.Average` (`TensorEngine.FunctionBase.cs`), whose `DefaultEngine` override holds NumPy's
`numpy/lib/_function_base_impl.py` statements (`Backends/Default/Statistics/Default.Average.cs`); the facade keeps the
null check, and its woven subclass path answers for a numpy.matrix operand (`NDSubclassRules.Average`, a rule over the
result struct).
- `np.average(a, axis, weights, returned, keepdims)` returns `np.AverageResult` (`Statistics/np.average.cs`): the average
  (`values`) and, with NumPy's `returned`, `sum_of_weights` (null otherwise). It converts implicitly to `NDArray` and
  `NDArray[]`, deconstructs (`var (avg, sum_of_weights) = np.average(a, returned: true);`, Python's unpacking error
  without `returned`), forwards the array members callers read on an average (shape, dtype, flags, the typed getters,
  `ToArray<T>`, `reshape`, `astype`), declares the explicit scalar casts of every dtype an average can have
  (`(double)np.average(a)`: C# applies one user-defined conversion, so `(int)` needs `.values`), and is `IDisposable`
  and `INDArrayCarrier`. One computation (`NDArray.average`) serves both NumPy returns and releases a sum of weights
  nobody asked for. `np.ma.average` returns `MaskedArrayModule.AverageResult` the same way (`values` typed
  `NDMaskedArray`).
- `_weights_are_valid`: weights of another shape raise `TypeError("Axis must be specified when shapes of a and weights
  differ.")` without an axis and `ValueError("Shape of weights must be consistent with shape of a along specified
  axis.")` along one; weights along the axes are transposed and reshaped into the operand's frame. `result_dtype` is
  `np.result_type` over the descriptors (`'f8'` joins for an integer / bool operand), so text weights meet NumPy's
  refusals in the weight sum. Without weights `avg = a.mean(axis)` and the count is `avg.dtype.type(a.size / avg.size)`:
  NumPy's scalar beside a 0-d mean, the broadcast copy beside one with dimensions. With weights `scl = wgt.sum(axis,
  dtype=result_dtype)`, the zero check (`ZeroDivisionError` "Weights sum to zero, can't be normalized"),
  `np.multiply(a, wgt, dtype=result_dtype).sum(axis) / scl` (`SumOfProducts`, `Quotient`), and `returned` broadcasts and
  copies `scl` when its shape differs.
- Axis tuples: one axis is np.mean's / np.sum's axis route (tested first, so a 1-D operand's `(0,)` takes the one-output
  axis route), every axis their flat route, any other set (two axes or more, or the empty tuple) ONE reduction over the
  set: `DefaultEngine.ReduceAddOverAxes` / `MeanOverAxes` (`Default.Reduction.Add.Axes.cs`) run `NumPyReduceIterator`
  with `NumPyAddLoops`, the result owning its data in the iterator's layout.
- The products' sum streams for a float32 / float64 / complex128 result over one axis or every axis, whatever the layouts
  are, one weight per row or column included: `np.evaluate(Sum(Cast(a) * Cast(w), axis))` replaces the product buffer (the
  same products rounded in the result dtype, added in the order in which NumPy's product would lie in memory). Everything
  else forms the product in NumPy's ufunc layout (`Shape.NpyIterOutputShape`) and sums it. The fused
  weighted-sum kernel (`DirectILKernelGenerator.WeightedSum.cs`, public API shipped in 0.70.0) is no longer called: it
  added both sums in its own SIMD order, a few ULP off NumPy's pairwise sums.
- Residuals: a decimal operand with NaN weights raises np.sum's `OverflowException` (NaN into decimal); an unweighted
  complex128 mean over several NaNs keeps np.sum's NaN per part, not NumPy's (group 8).
- Gates: `Statistics/np.average.NumPyPort.Test.cs`, `Statistics/np.average.TupleAxes.Test.cs`,
  `Backends/Iterators/NDIterEmptyIterationTests.cs` (an empty iteration runs no inner loop); the oracle holds average
  strict (`ByteExactArithmeticUnaryOps`, `Average_NoDivergenceIsExcused`).

## `np.ma.mean` / `ma.var` / `ma.std` / `ma.anom`: numpy.ma's statements

`src/NumSharp.Core/Ma/NDMaskedArray.cs`.
- Without a mask: ndarray's `_mean` / `_var` run on the masked array, so their `true_divide(out=...)` meets
  `MaskedArray.__array_wrap__`'s divide domain (`ArrayWrapDivideDomainFill`: a quotient with `|q| * tiny >= count`
  becomes 1.0, masked; a masked 0-d result is `masked`). `mean=` passes to `_var` as given: a C# number is weak there.
- With a mask (an all-False one too): the mean is `dsum * 1. / cnt`, the sum of numpy.ma's K-order `filled(0)`
  (`FilledForReduction`; the data itself under an all-False mask), times a strong float64 one, divided through
  ma.true_divide (non-finite and domain quotients masked, the dividend put back); a 0-d sum is scalar arithmetic, a 0-d
  count of zero `masked`, a float16 result `np.float16(...)`. The variance subtracts through ma.subtract (a C# number is
  strong through `getdata`), squares in place (complex: `abs(danom) ** 2` through ma.power, a non-finite square masked),
  divides by `count - ddof`, and replaces the mask with `mask_or(mask.all(axis), cnt <= 0)` (shrunk to nomask); a flat
  `count - ddof < 0` is a plain negative scalar. std is ma.sqrt of the variance and ignores `mean=`. anom is
  `self - mean`, the mean expanded only for a nonzero axis.
- Layout: every intermediate a later sum walks is allocated in NumPy's ufunc layout (`UfuncResultBuffer`,
  `Shape.NpyIterOutputShape`) and written in place, so its sum adds in NumPy's order (the eager ufuncs take the same
  layout since parity QA-36). np.power's result is computed by the plain call and copied.
- Gates: `ma_meanvar.jsonl` (zero excuses, valueclass `mameanvar`: raw data at every slot and the result's form —
  singleton / scalar / nomask / mask array — beside `filled(0)` and `getmaskarray`; NumPy's errors; no carve: the
  reversed and broadcast layouts are in the gate); `ma_reduce` holds the four strict; `Ma/np.ma.meanvar.NumPyPort.Test.cs`.
  The rest of numpy.ma: `masked-arrays.md`.

## `np.max` / `np.min` / `np.ptp`: NumPy's reduction schedules

`Backends/Default/Math/Reduction/Default.Reduction.MinMax.Exact.cs`, `NumPyMinMaxReduce`, hooked first in
`Default.Reduction.AMax/AMin` (the IL kernels run only on a decline). For floats the ORDER is observable (which zero sign
survives a ±0 tie; whether a NaN comes back canonical after a lane reduce or with its payload), so the schedules are
NumPy's:
- Axis: NumPy copies each output's first reduced element, then walks a K-order `NpyIter` with `DONT_NEGATE_STRIDES`; the
  innermost axis is the smallest-|stride| axis of extent > 1 (a tie → the later axis). Reduced axis innermost → ROW mode
  (a contiguous row is `simd_reduce_c` after the copied element, a strided row the scalar 8-accumulator unroll);
  otherwise SLAB mode (the first slab copied, then `o = N(o, x_k)` per reduced index; contiguous slab runs fold eight
  indices per pass through `CombineRun8`, evaluated as the balanced tree `N(o, N(N(N(x0,x1),N(x2,x3)),N(N(x4,x5),N(x6,x7))))`,
  bit-identical because `N` is associative).
- Flat: the 0-d output never votes, so axes coalesce signed into runs; one run = one call; several runs →
  `npyiter_find_buffering_setup`'s cost model (its `size >= maximum_size` stop included): an innermost run longer than
  half the buffer → per-run calls, else the input is buffered (copied in iteration order into fills of
  `coresize·⌊bufsize/coresize⌋`, never across the outer block's end), each fill one contiguous `simd_reduce_c` call, so
  fill boundaries decide ties and re-canonicalize a running NaN. The fill follows `np.getbufsize()`.
- `N(a, b) = isnan(a) ? a : (a > b ? a : b)` is associative, so the strided unroll is "the latest of x[0], lane 0…7, the
  tail wins a tie", and its eight accumulators run as VECTOR lanes (a stride of -1 is one contiguous load plus a lane
  reverse). A NaN-free fast fold (plain `vmaxp` on groups proven NaN-free by `vcmpunordp`, switching to NumPy's blend at
  the first NaN group) keeps the contiguous path fast.
- Declines: broadcast operands and complex128 go to the keyword path's reduction iterator (NumPy's bits);
  Decimal/Bool/Char use the IL kernels (value-exact; bool along its innermost axis → the keyword path's early-exit
  `logical_or` loop); `dtype=` casts; rank > 64. float16 has its own route (below). Hooks `NDExpr.DisableExactMinMax` /
  `ExactMinMaxRuns` (shared with np.evaluate).
- Gates: `Backends/Kernels/MinMaxExactScheduleTests.cs` (NumPy-probed literals, including the every-lane-pair tie test and
  a ±0 tie / NaN pair on every node of the slab tree) and three NumPy replay oracles.

## max / min with `out=`, `initial=`, `where=`

`np.max`/`np.min`/`np.amax`/`np.amin`/`np.nanmax`/`np.nanmin`/`ndarray.max`/`ndarray.min`
(`Sorting_Searching_Counting/np.max.Keywords.cs`, `Statistics/NDArray.max.Keywords.cs`, engine
`DefaultEngine.MaxMinNumPy` in `Default.Reduction.MinMax.Keywords.cs`). Each is a ufunc reduction (`np.maximum.reduce`;
np.nanmax of an ndarray is `np.fmax.reduce`), so the keywords are `PyUFunc_ReduceWrapper`'s, in its order:
- the reduce prologue; the loop dtype `promote_types(out, a)`;
- `initial=` packed into the loop by a port of `PyArray_Pack` (`ReductionInitial.cs`): a C# integer literal is a Python
  int (range-checked with the LP64 texts, never wrapped), a `double` a Python float truncated into an integer loop,
  `Half`/`char` NumPy scalars `int()`-converted by a signed integer loop and cast by every other, a 0-d array cast, a str
  parsed, a sequence refused; without it a mask raises "... does not have an identity, so to use a where mask one has to
  specify 'initial'" and an empty axis "zero-size array to reduction operation ...";
- the result starts as the initial value or each output's first element (an unsafe cast).
- `np.ptp`'s `out=` meets the same prologue before anything is computed (`_ptp`'s first statement is
  `maximum.reduce(a, axis, out=out)`; parity QA-31): read-only, the axes, the rank text naming `maximum`, the iterator's
  shapes, so a misshapen out is reported before an empty reduction's no-identity error. Then `_ptp`'s statements (parity
  QA-55): the maxima stored into the out by that reduce, the minima reduced, `subtract(out, min, out)` in NEP 50's loop
  over the out's dtype and the minima's (an int8 range into an int64 out does not wrap) with subtract's same_kind out cast
  (its UFuncTypeError for an integer out of float data, the maxima left in the out, as NumPy leaves them).
- ONE overload per function: NumPy's `(a, axis, out, keepdims, initial, where)` and `ndarray.max/min(axis, out,
  keepdims, initial, where)`, nothing else (no positional `(a, axis, keepdims)` shim, no `dtype=` extension, no generic
  `np.amax<T>` / `a.max<T>()`, no `NDArray.amax` / `NDArray.amin`: they resolved only through
  `[OverloadResolutionPriority]`, which C# 12 ignores). A positional third argument is `out`, as in NumPy:
  `np.max(a, 1, true)` raises NumPy's `TypeError: return arrays must be of ArrayType` (the reduce prologue reads
  `NDArray.WasScalarArgument`, the implicit scalar conversions' mark), so keepdims goes by name. A typed reduction,
  NumPy's `np.maximum.reduce(a, dtype=...)`, is the engine's `TensorEngine.ReduceAMax/ReduceAMin(a, axis, keepdims,
  dtype)`. A keyword-less call keeps the engine route above. The C# literal `true` for `where=` is NumPy's `where=True`
  (no mask), and so is a 0-d bool ARRAY holding true, where NumPy treats `np.array(True)` as a mask needing `initial=`
  (`[Misaligned]`).
- Four routes: (1) a broadcast input whose answer cannot depend on how often an element recurs reduces one copy
  (`MaxMinBroadcastShortcut`: every loop but float32/float64; those only when every NumPy call is elementwise, since each
  reduce-form `simd_reduce_c` call re-canonicalizes a NaN); (2) an integer input under a wider loop reduces in its own
  dtype, then casts (`max` commutes with a monotone cast); (3) same dtype, no `where=` → the exact engines above, seeded
  with the initial; (4) everything else → `NumPyReduceIterator` (`Backends/Default/Math/Reduction/NumPyReduceIterator.cs`),
  a port of NumPy's reduction NpyIter: the axis sort (C wins a tie), coalescing, `npyiter_find_buffering_setup`, fills,
  the reduce double loop, the first-visit skip, masked runs (`generic_masked_strided_loop`), and a cast out's round trip
  through its own dtype at every fill unless the buffer is reused (`NPY_OP_ITFLAG_BUF_REUSABLE`: only from the reduce
  double loop's own iternext with the out's pointer unchanged, which is why `np.max(int16 [300, 100…], out=int8)` is 100
  past 8,192 elements).
- Its loops (`NumPyMinMaxLoops`): the SIMD rules for float32/float64/integers, `logical_or`/`logical_and` for bool
  (early exit), the sequential BINARY_LOOPs for float16/char/decimal, and complex128 vectorized (each rule is an
  associative SELECTION, so a 1024-element block folds in two vector passes: the extreme value and whether a NaN occurs,
  then the first element equal to it / the first NaN). Beyond NumPy's two loop forms: a WHOLE masked call (order-free
  loops fold the selected elements in one pass; the float SIMD loops make NumPy's per-run calls but compose each run
  through a closed form of `simd_reduce_c`, `NRunContiguous`/`PRunContiguous`) and SEVERAL ROWS per call where the out
  does not move (`Loop.BinaryRows`).
- A fresh axis result of every reduction that allocates through `AllocateReductionResult` (sum / mean / var / std / the
  nan family / min / max) is laid out like NumPy's (`Shape.ReductionOutputShape`, `npyiter_new_temp_array`: the input's
  axis order, not C order).
- Gates: `minmax_kwargs.jsonl` (zero excuses), `Selection/np.max.Keywords.Test.cs`.

## float16 max / min / nanmax / nanmin: NumPy's sequential HALF loops

`Backends/Default/Math/Reduction/Default.Reduction.MinMax.Half.cs`, `DefaultEngine.HalfMinMaxReduce`, taken before any
other route, flat and axis, every layout including broadcast. NumPy has no SIMD float16 compare loop: `HALF_maximum` is
`(ge(acc,x) || isnan(acc)) ? acc : x` (fmax: `|| isnan(x)`), a SELECTION, so the answer is the FIRST NaN verbatim
(payload, sign, a signalling NaN unquieted), else the first extreme element (fmax: NaN skipped, an all-NaN slice → its
first element), a ±0 tie keeping the earlier zero, "first" in NumPy's visiting order: each axis in increasing logical
index (`DONT_NEGATE_STRIDES`: a reversed run is visited from its high address down), a flat reduction in K order
(`NumPySequentialReduce.FlatVisitOrder`).
- The selection is associative, so the walks run SIMD and stitch run winners in order. FLAT drops broadcast axes,
  coalesces runs, sends ±1-stride runs ≥ 32 to the bit-level cores (`HalfRunWinnerBits`; reversed runs rescan from the
  top) and folds the rest by a branch-light PRIORITY KEY (`HalfPriorityKey`: the order key with ±0 merged, inverted for
  min, NaN → 0xFFFF or 0, so "take iff strictly greater" is the fold step for all four rules). AXIS picks ROW (a SIMD core
  per ±1-stride row, a branch-free masked fold for rows ≤ 16, the out-of-line branchy fold otherwise) or SLAB (the
  elementwise pair-select over 4096-lane blocks, a stepped inner run gathered first).
- np.evaluate's `Max`/`Min` of a float16 operand are np.max / np.min themselves; the `dtype=float16` flat path casts first;
  the `(Half, Half)` axis kernel key is an adapter onto the walk.
- `np.ptp` (NumPy's `subtract(maximum.reduce, minimum.reduce)`) inherits the walks: its NaN is the same first NaN,
  quieted by HALF_subtract's float32 arithmetic.
- Gates: `Math/HalfMinMaxLayoutTests.cs` (NumPy-probed bit literals), the raw-byte `half_minmax` tier, the float16
  SELECTION CONTRACT (`FuzzCorpusTests.Kinds.HalfSelectionContractOps`: these four ops on a float16 operand are compared by
  raw bytes in every tier, and any difference is a hard failure with no registry excuse), and the float16 ptp contract
  (the same, on x86 hosts only: `inf - inf` makes the CPU's default NaN, negative on x86 and positive on arm64).

## `np.cov`

`cov(m, y=None, rowvar=True, bias=False, ddof=None, fweights=None, aweights=None, dtype=None)` is a pure composition over
`average`/`dot`/`concatenate`/`atleast_2d`/`conjugate`/`squeeze`, a line-for-line port of NumPy's
`numpy/lib/_function_base_impl.cov` (`TensorEngine.Cov`, run by `Backends/Default/Statistics/Default.Cov.cs`; the facade
`Statistics/np.cov.cs`).
- `np.corrcoef(x, y=None, rowvar=True, dtype=None)` is NumPy 2.x's thin wrapper over cov (`TensorEngine.Corrcoef`,
  `Backends/Default/Statistics/Default.Corrcoef.cs`): `c` divided in place by `sqrt(diag(c).real)` along the rows and then
  the columns, then its real lane (and the imaginary one of a complex result) clipped to [-1, 1] in place with bounds in
  the lane's dtype; one variable (cov's 0-d result, which has no diagonal) gives NumPy's `c / c`. No `bias` / `ddof`
  (removed in NumPy 2.x).
- `m`/`y` are 1-D or 2-D (more → `ValueError`); `rowvar=False` transposes the variable/observation relationship; `ddof`
  overrides `bias` (defaults: `bias` → N, else N-1). The result dtype is `result_type(m[, y], float64)` (int/bool →
  float64, complex128 stays complex) unless `dtype` is given, and it is not force-cast at the end, so `dtype=float32`
  with any weights still yields float64 (the float64 weights promote `avg` → `dot`), as in NumPy.
- `fweights` (integer frequencies) / `aweights` (relative) combine to `w = fw*aw`; the `fact = w_sum - ddof*sum(w*aw)/w_sum`
  normalization, the `fact <= 0 → +inf` path, and the empty `(0,0)` float64 / single-observation `nan` / scalar `nan`
  edges are NumPy's.
- Errors: `ValueError` (`m has more than 2 dimensions`, `{f,a}weights cannot be negative`), `TypeError`
  (`fweights must be integer`), `RuntimeError` (`cannot handle multidimensional {f,a}weights`, `incompatible numbers of
  samples and {f,a}weights`); weights summing to zero raise NumPy's `ZeroDivisionError`.
- Two NumPy details ported on purpose: `X -= avg[:, None]` runs in the operand's dtype (so `dtype=float32` without
  weights keeps float32), and for complex input `fact` is complex128, so NumPy's `.../w_sum` is Smith's
  `numer*(1/w_sum)`, reproduced as a reciprocal multiply (it rounds 1 ULP off real division and decides finite versus inf
  when `fact ~ 0`).
- cov is GEMM-bound: byte-identical to NumPy with `NumSharp.Interop.OpenBLAS`, within managed-GEMM tolerance without it.
  `TryGramCov`, the managed Gram (syrk) path for ≤ 16 variables, runs only when `TensorEngine.Blas is null`: with a backend
  the product must take `np.dot`, as NumPy computes cov through BLAS.
- Gate: `Statistics/np.cov.BattleTests.cs`.

## NaN-aware reductions

### `np.nanmax` / `np.nanmin`: `np.fmax.reduce` / `np.fmin.reduce`

The ±0 sign of a tie and which NaN an all-NaN slice returns (payload intact, never canonical) match NumPy 2.5.4 on every
non-broadcast float layout (np.evaluate's `NanMax`/`NanMin` too). A numpy.matrix operand is not a base ndarray, so it
takes NumPy's other branch through its class's override of the virtual `NDArray.NanMax` / `NanMin` (`_replace_nan`, the
matrix's own `max` / `min`, `np.nan` written back into an all-NaN slice; `matrix.md`), whose bits are maximum's /
minimum's; a chararray's override is `np.amax` / `np.amin` of itself.
- fmax's loop has two per-element operations (the "P rules", header of `Default.Reduction.MinMax.Exact.cs`): the VECTOR
  op `npyv_maxp` (a tie keeps the later operand, two NaNs keep the FIRST) inside each inner-loop call's vector section,
  and the MSVC CRT `fmax` (a tie → bitwise AND, i.e. `+0`; fmin → OR, `-0`; two NaNs → the LAST) for the call's scalar
  tail and strided rows; `npyv_reduce_maxp` returns lane 0 raw when every lane is NaN. So the answer depends on where
  NumPy's calls cut the reduction: `SlabCallTiling.Build` ports that cut (`npyiter_find_buffering_setup`,
  `np.getbufsize()` honoured; a float32 in-place negative-stride input runs every call scalar), and the flat/row paths
  reuse `NumPyMinMaxReduce` with `TLane.PropagatesNaN == false`.
- float16 and complex128 run NumPy's sequential BINARY_LOOPs (`HALF_fmax`/`CDOUBLE_fmax`) in NpyIter's visiting order:
  NaN skipped (complex: a NaN in either part), the earlier of a tie kept, complex lexicographic, an all-NaN slice → its
  first NaN verbatim. float16 uses the bit-level SIMD walks above; complex128 the scalar fold of
  `Default.Reduction.Nan.Sequential.cs`. Integers, bool, char and decimal are `np.amax`/`np.amin`.
- An empty reduction raises `zero-size array to reduction operation fmax/fmin which has no identity`.
- The P rules' vector section is ONE order-free fold (`NumPyMinMaxReduce.FoldVectorsP`, `DefaultEngine.Evaluate.MinMax.cs`):
  `maxp` is an associative selection ("the LAST largest non-NaN, else the FIRST NaN"), so NumPy's group tree plus its
  single-vector loop equal, per lane, a BACKWARD scan with the plain `vmaxp(data, suffix)` from `∓inf` (the suffix never
  NaN, a NaN data lane skipped, a tie keeping the later element), read through the 32-byte-aligned vectors covering
  NumPy's `x[1:]` section, with one `vpermd` rotating positions back to NumPy's lanes and a vectorized rescan of the rare
  NaN-accumulator lane the fill cannot decide. It is used only for stretches of at least `FoldVectorsPMinElements` = 768
  elements (its fixed cost is paid per ROW), so shorter stretches keep the literal tree. `Finish` dispatches to two
  separate methods (`FinishTree`, `FinishFoldP`), because tier-1 PGO compiles one body from its early profile and a
  shared body lays the tree's loops out cold when long reductions run first.
- complex128 axis and non-C cells use the scalar fold; a broadcast float32/float64 input runs the keyword path's
  reduction iterator (NumPy's bits).
- Gates: `Backends/Kernels/NanMinMaxExactScheduleTests.cs` (NumPy-probed literals), NumPy replay oracles, and the
  `nanreduce`/`specials` tiers, where nanmax/nanmin are not excused (`MisalignedRegistry.NanReduceOps` leaves them out).

### `np.nansum` / `np.nanprod`: NumPy's statements

`Backends/Default/Math/Reduction/Default.Reduction.Nan.cs`, `NanReplacedReduceNumPy`: an inexact input (float16 /
float32 / float64 / complex128) is `np.sum(_replace_nan(a, 0))` / `np.prod(_replace_nan(a, 1))`: a K-order copy
(`Shape.KeepOrder()`) with every NaN overwritten (`np.copyto(a, val, where=isnan(a))`; a complex element with a NaN in
EITHER part is replaced whole), then `ReduceAdd` / np.prod's engine over it, so the bits are np.sum's / np.prod's on
every layout, axis and keepdims. Integers, bool, char and decimal are np.sum / np.prod.
- Routes: a dense input (one memory run flat, C/F along an axis) of a real dtype streams `Sum` / `Prod` of
  `Where(IsNaN(x), identity, x)` through np.evaluate (the same pairwise / sequential schedules, no copy); otherwise the
  copy is materialized (`UnmanagedStorage.Copyto` + `CopytoPythonScalar` under the isnan mask); float16 and a complex
  nanprod take the eager statements. A one-element input keeps the fused NaN-skipping helper (identity + replaced
  element, order-free), reading a view from its offset.
- Open: np.prod's float32 / float64 engine is not NumPy's sequential order (the accepted prod excuse), and a complex
  nanprod of one element inherits np.prod's skipped `1+0j` identity.
- Gates: the `nanreduce` / `specials` tiers (nansum / nanprod out of `NanReduceOps`), `view_flags` (VF30's cells back in
  the gate), `Math/np.nansum.nanprod.NumPyPort.Test.cs`.

### `np.nanvar` / `np.nanstd`: NumPy's `nanvar` / `nanstd`

`Backends/Default/Math/Reduction/Default.Reduction.NanVarStd.cs`, `NanVarStdNumPy`; `np.nanvar` / `np.nanstd` take
`dtype=`. NumPy's `numpy/lib/_nanfunctions_impl.py`, statement for statement:
- An input that cannot hold NaN (integer, bool, char and NumSharp's decimal) is `np.var` / `np.std`. For float16 /
  float32 / float64 / complex128: a non-inexact `dtype=` raises "If a is inexact, then dtype must be inexact" before the
  axis is read; then the axis follows ufunc.reduce's rule, because nanvar's first axis consumer is `np.sum` (on a 0-d
  input axis 0 / -1 reduce flat, where np.var raises).
- Then: the non-NaN count (int64, keepdims); the mean of the NaN-zeroed K-order copy (`Shape.KeepOrder()`) divided by it
  (the float64 loop, Smith's division for complex); the deviations rounded into the INPUT's dtype
  (`subtract(out=arr, casting='unsafe')`: with `dtype=float64` a float32 input still squares float32 deviations), zeroed at
  the NaNs, squared (complex: the real part of NumPy's `simd_cmul` `x * conj(x)`, one rounding of `re*re + round(im*im)`,
  not np.var's `re² + im²`), summed, divided by `cnt - ddof`, and `np.nan` (the positive quiet NaN) wherever
  `cnt - ddof <= 0`. np.var's `+inf` at `ddof == n` is NaN here, and an inf element is NaN (`inf - inf`).
- Engines: both sums run over NumPy's K-order copy. A dense input without a cast (one memory run flat, C/F along an axis)
  already is that copy: the mean's sum and the count stream over the input, and a flat variance streams the squared
  deviations too (three reads, no buffer). Otherwise the copy is materialized for `ReduceAdd`, and one fused
  `np.evaluate` pass writes the squared deviations into a K-order buffer. float16 and hosts without dynamic code run
  NumPy's eager statements. Because the sums never walk the view, np.sum's view divergences do not reach nanvar.
- Gates: `nanvarstd.jsonl` (zero excuses), the `nanreduce` / `specials` / `reduce_start` tiers (nanvar/nanstd out of the
  nan-family blankets and in `ByteExactArithmeticUnaryOps`), `Math/np.nanvar.NumPyPort.Test.cs`.

### `np.nanmean`: NumPy's `nanmean`

`Backends/Default/Math/Reduction/Default.Reduction.NanMean.cs`, `NanMeanNumPy`; `np.nanmean` takes `dtype=`. An input
that is not inexact (and decimal) is `np.mean` with the same keywords. An inexact input: the dtype TypeError,
ufunc.reduce's axis rule (a 0-d input takes 0 / -1 as flat), the non-NaN count (`keepdims=keepdims`), the sum of the
NaN-zeroed K-order copy in its loop, and the in-place division (`DivideByCountsLikeNumPy`: the float64 loop, Smith's
complex division; an all-NaN slice keeps `0 / 0`). Routes as nanvar's; the zero fill (`ZeroWhereMask`, shared with
nanvar) is NumPy's `np.copyto(arr, 0, where=mask)`. Gates: `nanmean.jsonl` (zero excuses; nanmean is out of
`NanReduceOps` and in `ByteExactArithmeticUnaryOps`), `Math/np.nanmean.NumPyPort.Test.cs`.
