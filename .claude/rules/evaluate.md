---
paths:
  - "src/NumSharp.Core/Backends/Iterators/NDExpr*.cs"
  - "src/NumSharp.Core/Backends/Default/Math/DefaultEngine.Evaluate*.cs"
  - "test/NumSharp.Tests/**/NDEvaluate*.cs"
  - "test/NumSharp.Tests/OpenBugs.NDExpr*.cs"
  - "benchmark/fusion/**"
---

# `np.evaluate`: fused expressions (NumSharp extension)

`np.evaluate(expr, operands = null, out = null, where = null, dtype = null, casting = null, order = 'K')` compiles an
`NDExpr` tree to one NDIter pass: every elementwise node runs inside a single inner-loop kernel, so chained expressions
allocate no intermediates and read each operand once (numexpr's `evaluate` role). One overload: the second position is
the positional operand list, so `out=` is passed by name. The whole call is `TensorEngine.Evaluate` with the same raw
keywords (`DefaultEngine` checks them in this order: a read-only `out=`, then the keyword bundle,
`DefaultEngine.BuildEvaluateOptions`, then the tree at its program build). Benchmarks: the `benchmark/fusion` subsystem of
`benchmark/run_benchmark.py`.

```csharp
NDArray r = np.evaluate((NDExpr)a * b + 2);                          // fused a*b+2
NDArray d = np.evaluate((NDExpr.Arr(a) - b) / (NDExpr.Arr(a) + b)); // a, b dedup → 3 operand streams
NDArray s = np.evaluate(NDExpr.Sum((NDExpr)a * b), @out: x);        // one-pass sum(a*b), no temp
```

Sources: `Backends/Iterators/NDExpr.cs` (nodes and emission), `NDExpr.Typing.cs` (the per-node result_type pass),
`NDExpr.Evaluate.cs` (array leaves, binding, reductions, operators, `NDExprReduceKind`, `WeightedAverageNode`, the
factories and their `keepdims` overloads), `NDExpr.{Program,Structure,Params}.cs` (programs, the structural cache,
parameters), and the host `Backends/Default/Math/DefaultEngine.Evaluate*.cs` (`EvaluateReduce`, `EvaluateAxisReduce`,
`EvaluateDelegatingReduce`, `EvaluateStatReduce`, `EvaluateWeightedAverage`, `KeepdimsFlat`, `FlatReduceShape`,
`ValidateFlatReduceOut`). Semantics are pinned in `NDEvaluateTests.cs`.

## Typing

Dtypes follow NumPy's result_type per node (`NDExpr.Typing.cs`): NEP 50 strong-strong including the int/float tier
crossing (`i4+f4 → f8`); weak Python-scalar literals (`i4+2 → i4`, `f2+2.5 → f2`, `bool+2 → i64`, out of range →
OverflowError); `true_divide` of ints → f64; `arctan2` tier floats; `power`/`remainder`/`floor_divide` bool → i8; the
unary math tiers (bool/i8 → f16, i16 → f32, i32+ → f64); comparisons → bool. `(i4*i4)+f8` wraps the multiply in int32
before promoting, as NumPy's unfused sequence does. A node NumPy has no loop for raises NumPy's plain `TypeError` at
typing, with its coercion text (bitwise / invert / bitwise_count of floats; fabs / spacing / signbit / floor / ceil /
trunc / floor_divide / remainder of complex; isposinf / isneginf of complex its ambiguity text). `Real` / `Imag` of a weak
literal is the weak literal of the part (`NDExpr.Real` / `NDExpr.Imag` fold it, as `np.real(7)` is the Python int 7:
`np.real(7) + uint8` is uint8); of a strong literal (float16, decimal, char) it stays a node.

## Text operands (plan `docs/plans/evaluate-text.md`)

- Leaves: S / U / StringDType arrays (0-d included) bind like any array, and `implicit operator NDExpr(string)` is NumPy's
  `str` (`NDArray.PythonStrLiteral`, a 0-d `<U{len}`). A text value is an INPUT, never IL: one program serves every
  literal text and every width, and a hoisted 0-d text array is read per call.
- Every node computes on text as NumPy's statement for it, each one a STAGE run over whole arrays: the six comparisons
  (`NDStringUfuncs.BinaryGuard`); the truth readers — `LogicalAnd` / `LogicalOr` / `LogicalXor`, `Where`'s condition and
  `Any` / `All` / `CountNonzero` read a text operand through a TRUTH stage (`NDStringTruth.Truth`: the bool cast for the
  logical nodes, the where and any / all; the nonzero function for a flat count; for a count with an axis or keepdims,
  `S` / `U` nonzero and StringDType the cast, NumPy's `count_nonzero` paths) and stay fused over its bool result;
  `IsNaN` (`TensorEngine.IsNan`); `Cast` with text on either side (`astype`: NumPy's parse, its formatting cut to the
  width, a recast between classes, widths and NA objects); the numpy.strings factories `StrLen`, `IsAlpha` …
  `IsNumeric`, `Find` / `RFind` / `Count` / `Index` / `RIndex`, `StartsWith` / `EndsWith` (`NDExpr.Strings.cs`,
  `StringsNode`: never IL, always `NDStringMethods`). The other nodes (`NDExpr.TextResults.cs`) run the engine member that
  is NumPy's statement: the binary ufuncs through `DefaultEngine.ExecuteBinaryOp` (np.add concatenates, np.multiply
  repeats StringDType, everything else is NumPy's no-loop error), `Maximum` / `Minimum` (StringDType only), a two-sided
  `Clip` as ONE `np.clip` stage (its refusal names all three operands; a one-sided clip is np.maximum / np.minimum),
  `Where` with text branches through `NDArray.where` (NumPy's promotion: U with int64 `<U21`, U with StringDType
  StringDType, a Python number beside fixed-width text a DTypePromotionError), the unary nodes through their
  `TensorEngine` member (np.real / np.imag compute, copied when NumPy would hand back the operand or a read-only array),
  the root reductions through their `TensorEngine` member (`ReduceAdd`, `ReduceAMax`, `ReduceArgMax`, `ReduceMean`, ...;
  a read-only 0-d stand-in for NumPy's scalar is copied writeable), `Average` through `TensorEngine.Average`. Only a
  delegate (`NDExpr.Call`) refuses text, with `StringComputationNotSupportedException`: its parameters are numbers.
- A tree holding a node only a stage runs takes the text plan even with no text input
  (`NDExprBindContext.HoldsStageOnlyNode`): a `StringsNode` (`StrLen(int array)` raises NumPy's no-loop error per call) and
  a `Cast` to a text descriptor (`Cast(age, "U5")`).
- `NDExpr.Cast(x, DType)` is the one Cast overload (an NPTypeCode, a Type or a dtype string converts to DType): a text
  target is a whole descriptor kept on the `CastNode` (`TextTarget`, part of the node identity), and
  `NPTypeCode.String` alone is refused by the conversion (no class, no width).
- `NanSum` / `NanProd` mark their `ReduceNode` (`IsNanFamily`, part of the identity): over text they are np.sum / np.prod
  of the operand (NumPy's `_replace_nan` leaves a string array as it is), not their numeric `Where(IsNaN(x), fill, x)`
  rewrite, which a user's own `Sum(Where(IsNaN(x), 0, x))` still runs statement by statement; over numbers the
  operand is lowered once and shared by the test and the selection.
- Lowering (`NDExpr.Text.cs`, at `NDExprProgram.Build` when the signature has `String` or the tree a stage-only node):
  every node lowers its children (`LowerText`, BindArrays' child order) and a stage leaves its result in its place — a
  remainder input for a numeric result, a TEXT value for a text one (`NDExprLowered.TextStage`), which later stages read
  (`NDExprStageOperand.StageResult`) and the remainder never sees. The remainder is an ordinary numeric tree over the
  numeric inputs (renumbered first) and the numeric stage results (`RemainderStages` maps them back), or nothing when the
  root is text (`NDExprTextPlan.TextRoot`: a text stage's result, or a text input — a bare text leaf as the whole tree).
  A stage operand is an input, a literal (NumPy's Python scalar), an earlier stage's result, an omitted optional
  argument (NumPy's default), or a COMPUTED numeric sub-tree, renumbered over the inputs it reads and evaluated per call
  into NumPy's temporary layout (`MaterializeChildNumPyLayout`; a constant-only one over a 0-d dummy, marked weak when its
  typing is weak), so its own errors come first, as in NumPy's statement order. A text program keeps only `TextPlan`
  (no kernel / `Reduce` / `Average`): read `IsReduction` (a reduction of text that became a stage counts,
  `RootReductionStage`), and send a text program to its plan before any route reads the other fields.
- A stage's `ResultType` is the dtype NumPy's statement has when it computes: `String` for a text result (class and width
  read per call), int64 for the arg-reductions, float64 for `Mean` / `NanMean` (a NaN-like NA's sum is NaN); a statement
  NumPy refuses for every text class is typed `String`, so no remainder input is made for it.
- Layout: a truth stage must not change the layout the original operand gives the fused result (NumPy casts inside its
  iterator, where a broadcast operand abstains): a broadcast text operand's truth is computed over its un-broadcast view
  and broadcast back (a dense cast of a row broadcast would be F). Every other stage is NumPy's own statement result.
- Per call (`DefaultEngine.Evaluate.Text.cs`): the stages run in evaluation order (operands resolved, statement run, the
  operands it made released). A numeric root goes to the remainder's program (positional cache) and `EvaluateCore` with
  the call's keywords; a remainder that is one bare stage result returns the stage's array when no keyword shapes the
  result. A TEXT root, a root reduction of text and a numeric result asked for as text (a text `out=` / `dtype=` over any
  tree, `EvaluateIntoText`) are finished by `FinishResult`: `dtype=` is NumPy's `astype`, `out=` takes the result under
  np.evaluate's casting rule (by descriptor: `U5 → U3` is same_kind, `U → S` is not; the evaluate error text) and the
  ufunc shape rules (a flat reduction's exact rank), copied under `where=`; `where=` alone writes a fresh zeroed result
  only where the mask holds; `order=` lays a fresh result out; with no keyword a borrowed result (a text input) is
  copied K-order. A root ufunc over text (`TakesOutAndWhere`: the binary and maximum / minimum stages) takes `out=` /
  `where=` itself when no `dtype=` and the default casting shape the call — NumPy's own call, the only way an S / U
  repeat exists (`np.multiply(u, 3)` needs `out=`). The reduction-keyword refusals run before any stage.
- Why whole-array stages (measured in the plan, §3): the text kernel is 82–97 % of a filter; the stage keeps the text
  kernels' rows route (narrow rows 8–24 % faster than a per-block stage) and costs ~0.5 µs at 1K; the program never
  bakes a width or class, so the cache key needs no descriptor.
- The factories' `x != 0` (`Any` / `All` / `CountNonzero`) is `ComparisonNode.TruthTest`, flagged in the node's identity
  (hash, equality; not the kernel key): over text the REDUCTION lowers it into a truth stage, while a user's
  `NotEqual(text, 0)` is NumPy's no-loop comparison. Rebuilding a `ComparisonNode` must keep the flag, a `ReduceNode` its
  NaN-family mark, a `CastNode` its text descriptor.
- Gates: `NDEvaluateTextTests`, the string oracle section `evaltext` (8,180 cases, every layout compared). The section's
  NumPy reference reads a 0-d text answer as NumPy's
  array result (its ufuncs unwrap 0-d results to scalars only as wide as their content) and a flat reduction's Python
  str / NA object as the 0-d array of the reduced dtype.

## Reductions (root only)

- `NDExpr.Sum/Prod/Min/Max/Mean(expr)` with NumPy's reduce dtypes; empty: sum = 0, prod = 1, mean = NaN, min/max raise.
- Flat float32/float64/complex `Sum`/`Mean`, float `Prod`, and their axis forms over a C-contiguous child run NumPy's own
  schedule (the pairwise `np.add.reduce`, the sequential `np.multiply.reduce`). Over contiguous inputs in one shared
  order the host streams that schedule: it drives the pairwise recursion itself, each ≤ 8 KB leaf evaluated by the fused
  child kernel into L1 scratch and folded by the same cached fold, so no intermediate is allocated and the result is
  bit-identical; strided/broadcast/mixed-order inputs are materialized first. All-F operands stream as the C reduction of
  axis `nd-1-k` over the reversed dims (`TryStreamAxisReduce`), NumPy's memory-order schedule for the F child it
  materializes. float16 at any axis and complex `Prod` (the npy_cmul FMA gap) run the 4-accumulator fold
  (`MisalignedRegistry` E1).
- `Any`/`All` (logical OR/AND; identities False/True, so an empty input gives False/True) and
  `CountNonzero`/`NanSum`/`NanProd` (the factories rewrite `Sum(x != 0)`, `Sum(Where(IsNaN(x), 0, x))`,
  `Prod(Where(IsNaN(x), 1, x))`).
- `Ptp`/`NanMin`/`NanMax` and `ArgMax`/`ArgMin` delegate (`EvaluateDelegatingReduce`: the child is materialized once,
  then `np.ptp`/`np.nanmin`/`np.nanmax`/`np.argmax`/`np.argmin` run over it), inheriting NumPy's type rules (an int child
  → plain min/max; `Ptp` keeps the dtype, so integer overflow wraps; `NanMin`/`NanMax` skip NaN, all-NaN → NaN; `Ptp`
  propagates NaN). `NanMin`/`NanMax` are bit-exact (`TryExactNanMinMaxEval` runs NumPy's fmax/fmin schedules over the
  buffer NumPy reduces); `Ptp`'s bits over a permuted computed child are not pinned. `ArgMax`/`ArgMin` return int64 and
  follow the C-order first-tie / first-NaN rule; an empty child raises.
- `NanMean`/`Var`/`Std` are host-computed (`EvaluateStatReduce`) over the materialized child, NumPy's `nanmean` / `_var`
  op for op over the same pairwise/axis sums: `NanMean = pairwise_sum(NaN → 0) / count_of_non_NaN`,
  `Var = pairwise_sum((x − mean)²) / max(N − ddof, 0)` with `mean = pairwise_sum(x) / N`, `Std = sqrt(Var)`. `ddof` is
  part of the program identity (hash, `StructureEquals`, string key). `Var`/`Std` of complex128 yield a real float64
  (`|x − mean|²` computed as `re² + im²`, not an FMA). FLAT folds the child buffer in memory order (bit-exact for a C or F
  child); AXIS rides the engine's C-contiguous axis add.reduce. float16 and decimal result dtypes are refused
  (`NotSupportedException`: NumPy accumulates a float16 variance in float16).
- The weighted `Average` (`NDExpr.Average(values, weights[, axis, keepdims])`, `WeightedAverageNode`) is
  `np.average(V, axis, W)` over the two sub-trees' VALUES, not a formula over their broadcast: weights of the values'
  shape stand as they are, weights of another shape must be one-dimensional with the axis's length and stand along it,
  and every other shape (a scalar, a row that would broadcast, no axis) is NumPy's `TypeError` / `ValueError`. So each
  sub-tree is a STATEMENT OPERAND (`NDExprStatementOperand`, `NDExprProgram.AvgValues` / `AvgWeights`: a leaf, a literal,
  or the sub-tree over exactly the inputs it reads; `DefaultEngine.StatementOperand` evaluates it into NumPy's
  temporary), as a staged `FMax`'s children are. Two sub-trees of one shape whose operands stream give the two sums
  without a temporary (`TryStreamWeightedAverage` over `AvgNumeratorProgram` / `AvgDenominatorProgram`); every other
  call runs the engine's `np.average` (`DefaultEngine.Average`) over the two operands, float16 and decimal included.
  Weights that need a cast are summed by np.sum (NumPy's buffered fills), and weights that hold a delegate
  (`NDExprStatementOperand.HoldsCall`) are evaluated once. The result dtype is keyed on the VALUES (int/bool →
  `result_type(values, weights, float64)`, else `result_type(values, weights)`), `out=` is checked over the values'
  reduced shape, and a zero total weight (an empty input included) raises `ZeroDivisionError`. Gates:
  `NDEvaluateAverageTests`, corpus blocks C8 and C11.
- `axis=None` + `keepdims` exists for every reduction kind: each flat factory has a `keepdims` overload (a REQUIRED
  `bool`, so `Sum(x)` stays 0-d and `Sum(x, keepdims: true)` is `(1,)*ndim`), relabelling the 0-d result (it keeps
  owning its buffer; a 0-d child stays 0-d; a direct `out=` is validated for the keepdims shape).
- An AXIS reduction's `out=` is checked before computing with NumPy's reduction checks and texts
  (`ValidateAxisReduceOut` → `ReductionArguments.ValidateOperands`, naming the ufunc each kind reduces through: `add` for
  Mean / Var / Std / NanMean, `maximum` for Ptp, `fmax` / `fmin` for NanMax / NanMin; np.argmax's exact-shape text for
  the index kinds, after their empty-axis check as in NumPy), then written without a rule of its own once `casting=`
  passed. A FLAT reduction's `out=` gets the same checks over every axis (`ValidateFlatReduceOut`: NumPy's
  `ValueError`, the reducing ufunc's name, the `(must match the operand's when keepdims=True)` suffix; np.argmax's text
  for the index kinds). `Min` / `Max` along an empty axis raise NumPy's zero-size `ValueError` even when the result is
  empty; `Mean` along one is NaN.
- A tuple `axis` is not supported (every NumSharp reduction is single-axis).
- Flat `Any`/`All`/`CountNonzero` stream rather than fold (`DefaultEngine.TryStreamBoolFold`): the bool child is
  evaluated block by block into L1 scratch and folded with vectorized span scans (`IndexOfAnyExcept`/`IndexOf`/`Count`);
  `Any`/`All` stop at the first deciding block. The factories' `x != 0` over a Boolean `x` is typed by NEP 50 as an int64
  compare (a scalar kernel), so `NDExprProgram.NonzeroBoolOperandProgram` streams `x` itself through its SIMD kernel; a
  bare bool leaf is scanned in place (`Address + offset`). The axis forms stream too (`DefaultEngine.TryStreamAxisBoolFold`,
  all-C or all-F operands; an F walk is the C walk of the reversed dims with an F-contiguous result): a contiguous reduced
  axis folds whole rows with the span scans; otherwise each output's slab is one contiguous run, combined into an
  accumulator row a vector at a time (`nz = ~(v == 0) & 1`; `Any`/`All` stop once every output of the current outer index
  is decided; the count runs in byte counters flushed into the int64 result every 255 slabs, the result row cleared
  first because the allocation is uninitialized). Other kinds, an empty axis/output and strided/broadcast/mixed-order
  operands decline to the seeded fold.
- Flat `Min`/`Max` are NumPy's own schedule, bit for bit (`DefaultEngine.Evaluate.MinMax.cs`, `NumPyMinMaxReduce`): a
  lane-exact port of `simd_reduce_c_{max,min}` (AVX2 build: `splat(x[0])`, 8-vector `maxn` groups, a canonical +NaN
  horizontal step, an SSE scalar tail; the second operand wins a tie), so the sign of a ±0 result and a NaN's payload
  match NumPy. It is shaped as `Vector256<T>` on every host (the lanes are the contract), the float lanes NumPy's
  `vmaxp`+`vcmpordp`+`vblendvp` under `Avx.IsSupported`. Routes: a dense bare leaf in place (memory order), a streamed
  computed child, a materialized non-streamable float child (in the layout NumPy's own ufunc would allocate); a non-dense
  bare leaf runs NumPy's iterator schedule (the engine's flat walker for `np.max`); only a broadcast leaf keeps the fold.
  The axis forms are exact too: a bare leaf reduces in place through `ReduceAxis`, a computed child over all-C/all-F
  operands streams (`DefaultEngine.Evaluate.MinMaxAxis.cs`), anything else is materialized in NumPy's layout first.
  Corpus block C9 (signed zeros kept) gates it. `MisalignedRegistry`'s generic unary ~ULP excuse does not apply to
  evaluate trees.
- complex128 `Max`/`Min` delegate to `np.max` / `np.min` (`EvaluateDelegatingReduce` → `ReduceAMax` / `ReduceAMin`,
  NumPy's scalar `CDOUBLE_maximum` / `CDOUBLE_minimum` loop in LOGICAL order): a bare leaf as it is, a computed child
  materialized in NumPy's layout first (`TryComplexMinMaxEval`), so the first NaN-bearing element in logical order sticks
  and a tie keeps the earlier element (`np.max(cn[::-1])` of `[nan+1j, 2, nan+2j, 1]` is `nan+2j`); an empty input raises
  NumPy's "zero-size array to reduction operation maximum which has no identity". Gate:
  `NDEvaluateMinMaxTests.Complex_MaxMin_PickNumPysElementInLogicalOrder`.
- Flat reductions over a shared dense axis permutation (a transposed block) stream in memory order
  (`CanStreamChild(allowPermuted)` / `IsSharedDensePermutation`, NumPy's K-order coalescing), and a flat `Mean` of an
  integer/bool child is NumPy's buffered-cast float64 sum (a pairwise sum per `np.getbufsize()` chunk; `np.setbufsize`
  changes the last bits in NumPy too).
- `ArgMax`/`ArgMin` stream over a fast engine axis argmax (`DefaultEngine.Evaluate.ArgStream.cs`, `TryStreamArgReduce`,
  tried first in `EvaluateDelegatingReduce`): a bare leaf goes straight to the engine argmax (every layout, no copy); a
  computed child over all-C operands (`CanStreamChild(allowF: false)`: only there is memory index k the logical C index
  NumPy's argmax visits) is produced block by block into L1 scratch. ROWS (the reduced axis innermost, or flat): the flat
  SIMD row kernel per row; a row longer than a block is taken chunk by chunk, the chunk winners combined in increasing
  order by the same strict rule (a later tie never replaces; stop once decided). SLABS (an outer axis): the engine's
  `SeedSlabChunk`/`FoldSlabRows` fed with the produced rows. F/strided/broadcast/mixed children, Half/Decimal/Complex,
  empty children and a bad axis decline to the materialize route (NumPy's errors kept). Hooks
  `NDExpr.DisableStreamingReduce` / `StreamingReductions`; gates `NDEvaluateStreamingTests` `ArgReduce_*`,
  `AxisArgFastPathTests`.

## Execution

- Known limits, each pinned with its cause and a direction for the fix in `test/NumSharp.Tests/OpenBugs.NDExpr*.cs` (the
  list: `tests.md`). The ones that decide how a new node or kernel should be written: the shell emits five loops with
  four or five copies of the tree into one method, and past 1,024 JIT locals (7 arrays or 14 nodes on .NET 10) every
  vector is spilled; the kernel is called once per innermost row (no 2-D block form); a node is computed once per element
  of the RESULT, a function of a broadcast row or a 0-d operand included; and a node without a vector body scalarizes the
  tree, so a function the engine has a kernel for is better staged, as float `FMax` is, than emitted.
- Repeated NDArray references deduplicate to one iterator operand; `out=` follows the ufunc rules; `ExecuteExpression`
  (Tier 3C) throws without EXTERNAL_LOOP (a per-element walk would be about 40× slower); `np.evaluate` configures the
  iterator itself.
- The fused kernel vectorizes under one of three plans (`NDExpr.Vector.cs`, `NDExprVectorPlan.TryPlan`): UNIFORM (one
  non-bool dtype W; a Boolean node rides as a `Vector<W>` lane mask), MIXED-WIDTH (no Boolean node; half-lane dtypes
  widen exactly into the root's lane; 256-bit AVX2) and SAME-WIDTH (every non-bool dtype of one element size: each node
  computes at its own dtype, a mask crosses dtypes by reinterpretation — `Where(int64 >= 0, float64, 0)`). A value edge
  between two dtypes (int64 → float64 rounds) keeps the tree scalar, and the scalar body's `Where` BRANCHES per element
  (a random mask mispredicts half the time: 0.46× the unfused np.where before the same-width plan). Every same-width rule
  reduces to the uniform one when the node's dtype is W, so uniform kernels are emitted unchanged. Gate:
  `NDEvaluateVectorTests` (vector == scalar byte for byte, the plan verdicts).
- Result layout is NumPy's. A fresh elementwise result of the caller's `order='K'` (the default) is laid out in NpyIter's
  K order over the call's leaf operands (`KeepOrderLayout`: C for C operands, F for F operands beside a broadcast or 0-d
  one, a 3-D transpose's own permutation; C wins a conflict); `'A'` is F only when every input is strictly F, `'C'` /
  `'F'` force. An internal materialization (a reduction's child; options left unset, `IsCallerKeepOrder` false) keeps
  C / strict-F, which the reduction routes read their child in. A reduction finishes in NumPy's reduce layout
  (`AsNumPyReductionLayout`: the child's K order with the axis removed, or kept at extent 1 at its memory position —
  `np.sum(t, axis=0, keepdims=True)` of a (3,4,2) transpose has strides (32,8,32) — owning its data; C for `ArgMax` /
  `ArgMin`); keepdims relabels a fresh C owner in place (`RelabelOrReshape`), anything else is copied once into the
  layout. The order is taken over the LEAVES; NumPy decides it per statement, which agrees whenever the operands agree.
- Trivially iterable calls skip NDIter (`DefaultEngine.Evaluate.Trivial.cs`, a port of NumPy's
  `try_trivial_single_output_loop`): identical dims on every non-0-d operand, each 1-D (any stride) or contiguous in one
  shared C/F order, no cast / `dtype=` / `where=`, and a provided `out` overlapping an input only exactly → the fused
  kernel runs once, the same call NDIter makes after coalescing (byte-identical). Everything else declines (never
  throws) to the NDIter pass. Hooks `NDExpr.DisableTrivialLoop` / `TrivialLoopRuns`; gate `NDEvaluateTrivialLoopTests`.
- float32 / float64 `FMax` / `FMin` nodes are STAGED, not fused (`NDExpr.FMaxStages.cs`, `NDExprProgram.FMaxPlan`,
  `DefaultEngine.Evaluate.FMaxStages.cs`). NumPy's answer to a ±0 tie or a NaN pair depends on the element's place in its
  inner-loop calls (`comparison.md`), which no fused kernel has. So each such node runs per call as NumPy's own
  `np.fmax` / `np.fmin` over its children. A leaf is passed as it is, a literal as a Python scalar, and a computed subtree
  is evaluated over exactly the inputs it reads into the fresh array NumPy's ufunc would allocate (its K-order layout).
  The node's NEP 50 dtype rides as `dtype=`, so a 0-d array stays strong. Nested nodes are staged inner first. A stage
  result read further on is relaid out to NumPy's ufunc output layout (`Shape.NpyIterOutputShape`): its layout decides a
  later stage's calls and a reduction's order. The remainder (the tree over the inputs it reads and the stage results)
  is an ordinary cached program. When the expression IS one fmax / fmin, its stage takes `out=` / `where=` itself
  (NumPy's masked or out= call has its own positions), unless `dtype=`, an explicit `order=` or a non-default `casting=`
  shapes the result; a plain root result with the layout the fused path would allocate is returned as it is.
  Constant-only fmax nodes and a stage over a literal expression stay fused. Gate:
  `Math/np.fmax.NumPyPositions.Test.cs` (`Evaluate_FollowsTheUnfusedCalls`).

## Programs, parameters and the cache

- Compiled once per STRUCTURE, not per call (`NDExprProgram` + `NDExprProgramCache`): binding, the NEP 50 typing pass,
  the vector plan and the kernel lookup run once per (tree structure, input dtype signature, 0-d mask) and are cached
  twice: on the root instance (a hoisted or `Compile()`d tree: zero walks) and in a process-wide structural cache keyed
  by a 64-bit order-sensitive structural hash and VERIFIED node by node against the cached bound tree before use (a
  hash-only hit would run the wrong kernel; one entry per hash; a 4096-entry cap with a wholesale clear when full; the
  kernels stay in the kernel cache). So the natural spelling `np.evaluate((NDExpr)a * b + c)` rebuilt inside a loop is
  cheap, and the library's consumers (`np.sinc`, the windows, `trapezoid`, `gradient`) spell their trees inline.
- A 0-d input is a hoisted PARAMETER, not a stride-0 operand (`NDExpr.Params.cs`): its single element is copied into the
  kernel's aux block once per call and loaded into a local by the kernel prologue (the scalar, or its broadcast vector /
  lane mask in the SIMD body), so it costs nothing per element and keeps one kernel per structure (`np.hanning(M)` over
  many M compiles no new kernel). Typing is unchanged (a 0-d array is strong: `int32 * 0-d int64 → int64`, where a C#
  literal is weak). The value is read before the pass (a parameter aliasing `out` keeps its original value, as NumPy's
  COPY_IF_OVERLAP gives it). When every input is 0-d nothing is hoisted (a 0-d result, the iterator path). The mask is
  part of the program identity and re-validated per call (`ndarray.resize` of a 0-d array re-resolves; a `Compile()`d
  handle refuses with a clear message); a dtype-pinned positional `Compile(types)` handle knows no shapes and streams
  everything. A program over a call's whole input list can hold a parameter it does not read (an `Average`'s values and
  weights trees are two programs over the same inputs): its prologue builds no vector for it, since the vector plan
  vets only the dtypes the tree reads.
- One binding style per tree: embedded arrays beside an operand list, and `Input(i)` leaves without one, both raise
  `ArgumentException` (the embedded form numbers its arrays from 0, so `Input(0)` would read the first; the structural
  walk records a positional leaf, `NDExprOperandScratch.SawPositionalLeaf`).
- Prefer a 0-d array over a literal for any scalar that varies at run time: a literal is baked into the IL and compiles
  one kernel per value (a JIT each and a kernel-cache entry each; the structural cache clears at 4096).
- A literal's kernel is keyed by the literal's BITS (`ConstNode.AppendSignature`): the kernel bakes the literal into its
  IL, so the text key must tell apart every two literals the IL tells apart. .NET's text does not: every NaN prints
  alike, the .NET 10 runtime prints 2^-25 and the double below it alike, and an unqualified `ToString` prints
  `Complex(1.5, 2)` and `Complex(1, 5.2)` both as `1,5,2` under a comma decimal separator; a collision runs another
  literal's kernel, a silent wrong result. Never put culture- or runtime-formatted numbers into a kernel cache key.
- `expr.Compile()` / `expr.Compile(params NPTypeCode[] inputTypes)` → `CompiledExpression`, the explicit handle
  (numexpr's `NumExpr(expr)`): eager JIT, `Evaluate(out)` for embedded arrays / `Evaluate(operands, out)` for positional
  trees, `IsPositional`/`IsReduction`/`InputTypes`/`ResultType`. A positional handle PINS its dtype signature (a
  `TypeError` naming both signatures on a mismatch, never a silent recompile). It is not the Tier-3C
  `Compile(inputTypes, outputType, cacheKey)`, which emits a raw kernel computed at one dtype.
- The inputs' broadcast is one N-ary single-allocation pass (`BroadcastInputDims`) whose mismatch lists every operand
  shape like NumPy (`operands could not be broadcast together with shapes (2,3) (2,3) (4,) `, as
  `IncorrectShapeException`); `out=` joins through `ResolveUfuncIterationShape`.
- `Call` nodes: a static method with no bound argument compiles to a direct `call`, identified by the method (a generic
  method's type arguments included: `F<int>` and `F<long>` are two kernels); any other delegate (a closure, an instance
  method, an `Expression.Compile()` lambda, a DynamicMethod bound to its `Closure`, an interpreted lambda) is called
  through its slot and typed by its delegate type's `Invoke`, the signature its callers see. The delegate/target SLOT is
  part of the kernel identity (two closures over one lambda body get separate
  kernels), and `DelegateSlots` deduplicates registration by delegate identity (target reference + method) / target
  reference, so a delegate held in a field and rebuilt into the tree per call keeps one slot and one kernel. A closure
  allocated per call is a new identity (a new slot and a new kernel JIT): hold delegates in fields.
- Gates: `NDEvaluateProgramTests`, `NDEvaluateParamTests`, the `evaluate.jsonl` tier (its `pp_scalar_*` / `scalar_0d`
  layouts drive the parameter path bit-exact), `windows.jsonl`.
