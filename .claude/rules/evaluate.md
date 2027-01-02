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
var (q, m) = np.evaluate(((NDExpr)a - b, (NDExpr)a + b));           // two results, one pass ("Several expressions in one call")
NDExpr x = a; np.evaluate(np.sqrt(np.square(x) + np.square(b)));    // np.* over an expression builds it ("NumPy's names")
```

Sources: `Backends/Iterators/NDExpr.cs` (nodes and emission), `NDExpr.Nodes.cs` (what a node is to every pass),
`NDExpr.SharedNodes.cs` (a node several others read), `NDExpr.Steps.cs` (power and clip over an operand that stands still),
`NDExpr.Clip.cs` and `NDExpr.Select.cs` (np.clip's and np.select's node), `NDExpr.Functions.cs` (functions that other nodes
compute), `NDExpr.ArrayFunctions.cs` (functions that need their operands whole: np.isin, np.take), `NDExpr.Scans.cs` (the running
totals, the differences, np.trapezoid, np.unwrap), `NDExpr.Quantiles.cs` (the quantiles and the medians), `NDExpr.SharedValues.cs`
(a value that several statements read), `NDExpr.Shifts.cs` (neighbours), `NDExpr.Recurrences.cs` (`Scan`), `NDExpr.Tuple.cs` (several expressions in one call), `NDExpr.Layouts.cs` (how the results of NumPy's statements lie in memory), `NDExpr.Blocks.cs` (a tree as several parts), `NDExpr.Routes.cs` (what computes each node),
`NDExpr.Costs.cs` (whether that pays), `NDExpr.Formula.cs` (what a tree prints), `NDIter.Execution.Runs.cs` and `.MaskedRuns.cs` (short rows and masks as runs), `NDExpr.DeepTrees.cs` (stack for the passes), `NDExpr.Typing.cs` (the per-node
result_type pass),
`NDExpr.Evaluate.cs` (array leaves, binding, operators, `NDExprReduceKind`), `NDExpr.Reductions.cs` (the reductions:
factories, arguments, `ReduceNode`, `WeightedAverageNode`), `NDExpr.Statements.cs` and `NDExpr.StatementOperand.cs` (the
parts that run as NumPy statements), `NDExpr.{Program,Structure,Params}.cs` (programs, the structural cache, parameters),
and the host `Backends/Default/Math/DefaultEngine.Evaluate*.cs` (`.cs` the entry, the elementwise pass and the weighted
average; `.Tuple.cs` several expressions; `.Shifts.cs` views for neighbours; `.Recurrences.cs` the loop of a scan; `.Reduce.cs` the reductions' two routes; `.StatementPlan.cs` the statements before the kernel; `.Statements.cs` a
statement's operand; `.Steps.cs` which loop NumPy runs; `.Layouts.cs` the memory order of a result; `.Stream.Child.cs` the array a
reduction streams, described, and any run of it; `.Stream.cs`, `.Stream.Product.cs`, `.ArgStream.cs`, `.MinMax.cs`,
`.MinMaxAxis.cs` the streams' schedules; `.Trivial.cs`; `.Text.cs`). The kernels' loops: `Backends/Kernels/Direct/DirectILKernelGenerator.FusedLoop.cs`; the engine's
functions as inner loops: `DefaultEngine.InnerLoops.cs`, over any strides through `Backends/Kernels/StagedLoop.cs`. What hands
short rows to them: `Backends/Iterators/NDIter.Execution.Runs.cs`, `Backends/Kernels/RowCopy.cs`. Semantics
are pinned in `NDEvaluateTests.cs`. After a change to the engine, run random expressions too: `test/oracle/ndexpr_tree_fuzz`
(the commands stand in its `replay.cs`) compares each with NumPy's statements and with itself on every internal route.

## Differentiating an expression

- `NDExpr.Gradient(loss, x, w)` returns reusable derivative expressions in argument order. Pass them to
  `np.evaluate`, optionally in the same array as the loss. `loss.Backward(x, w)` builds and evaluates those
  expressions once. Both use the reverse pass in `NDExpr.Gradient.*.cs`. No eager operations are recorded, and there
  is no mutable gradient state. `np.gradient` continues to take finite differences between samples.
- The loss must be built as an expression. Use `NDExpr x = array;` before the first operation. A detached eager
  loss, a positional input without shape and dtype, an alias read through another array, or a missing derivative
  raises an error. A disconnected variable of a valid graph receives zeros. Variables are identified by array
  reference, or by node identity for an intermediate. Only real floating-point variables are supported.
- An array output is differentiated as a sum. `NDExpr.Vjp(output, seed, x)` uses the caller's seed with exactly
  the output shape. `NDExpr.StopGradient(expr)` stops one path. The derivative expressions can be differentiated
  again. Rebuild after changing shapes. Ordinary value updates can reuse the same graph.
- The public graph builders include `MatMul`, `Reshape`, `Transpose`, `BroadcastTo`, `Flip`, `Slice`, `Concatenate`
  and `Pick`. These are explicit graph operations with narrower contracts than the corresponding eager functions.
  `CustomGradient` attaches reverse rules to a separate node, leaving other uses of its operand unchanged.
- A rule of the caller's gets the gradient of its node in full, in the node's shape. One number for a gradient whose
  elements are all the same goes to our own rules only (`GradientRule.TakesAnyShape`): a caller's may take its norm.
  A rule for an expression that the value does not read is refused, since the pass would never come by it.
- `CustomGradient` and `StopGradient` are a `RuledNode`: nothing but rules around a value, which an evaluation runs in
  its place. So a condition, text and a number's adapting dtype come through. `StopGradient` of a number is the number.
- An `np.matrix` in the graph is refused (`ReversePass.ResolveShape`). Its `*` is the matrix product and the graph holds
  an elementwise node, so the gradient would be that of another expression.
- A `Shift` without a fill is differentiated over the slices that an evaluation reads: `ReversePass.OpenShifts`
  (`NDExpr.Gradient.Shifts.cs`) writes them down as `Slice` nodes before the pass, each region cut as `NDExprShifts` cuts
  it. What keeps its rules or its gradient (a requested intermediate, a ruled node, an input of a rule) stays a node with
  its own places. Where such a node would have to give back places that it has lost, the gradient is refused.
- Counts are int64 and what is divided by them is float32 at least (`CountOf`): float16 ends at 65,504 elements.
- Judge a gradient by the VALUES of the expression (`NDExprGradientJudge`: difference quotients), a scan by its steps
  written out, and only then by PyTorch: a rule and its test can share a wrong idea of what an expression means.
- Consumers can inspect a graph through `IsLeaf`, `ContainsReduce`, `OperandCount`, `OperandAt` and the read-only
  properties on the concrete nodes. Keep compiler state out of this surface. The private reverse pass adds
  contributions from every reader, reduces broadcast axes and casts each gradient to its parameter's dtype.
  See `NDExprPublicSurfaceTests`, `NDExprGradientTests`, `NDExprGradientEdgeTests`, `NDExprReverseRuleTests`,
  `NDExprGradientShiftTests`, `NDExprGradientClassTests`, `NDExprCustomGradientTests`, `NDExprScanRuleTests`,
  `NDExprGradientCountTests` and `NDExprRuleBroadcastTests`.
- Snapshot `wrt` before the pass. Validate each rule as it is copied. A reshape, broadcast or transpose must
  validate, key and execute with the same private copy of its dimensions or permutation. The public compilers
  use `CheckedInputTypes` to snapshot a positional signature before validating any entry.
- Keep user callbacks on the calling thread. A caller may hold a lock the rule needs. Scan construction and
  reverse mode use `NDExprSharedNodes.PostOrder` for iterative walks over public operands. These walks detect
  cycles and propagate visitor exceptions. Reserve `NDExprStack.WithRoom` for retryable internal passes.
  Cast rule contributions before accumulating them so masks add numerically. If a callback returns the
  incoming gradient unchanged, check its full shape before using the compact representation in `Unbroadcast`.
  An empty sum is zero even when the value repeated zero times is a NaN.
- A delegate can reenter the same compiled expression. Keep the active integer mean buffer out of the thread
  cache through the last block. Snapshot positional and output lists that later statements, deferred copies or
  exception cleanup will read after a delegate runs. A single reduction can also fetch a mask or weights after
  a callback. Snapshot the operand list before validating it in both positional entry points. See
  `NDExprNestedCallbackTests` and `NDExprNestedScanGradientTests`.

### The gradient of a scan

- For a flat `Scan`, `ScanInputs` broadcasts operands before reading them in C order and restores the grid
  before summing broadcast axes. An explicit axis leaves a step against which `init` broadcasts from the right.
  Flat `CumSum` and `CumProd` also restore their operand's shape, including a scalar's.
- It is a scan the other way (`OfRecurrence`): the gradient that a step hands to the one before is a slope times the one
  that arrives. The slopes are arrays (`StepsAsArrays`), computed from the results: the step's result IS the scan's node,
  never a second copy of the step, or a rule that is no multiple of its gradient would be asked for two parts of it.
- With a rule of the caller's in the step the slope is not enough. `OfRuledRecurrence` differentiates the step for a
  symbolic gradient. Where the outcome is a multiple of it, the plain route goes on; otherwise the step's rules run inside
  the scan the other way, with the gradient that really arrives (clipping it, taking its sign).
- A narrowing cast must round the arriving gradient at each step. A wrapper such as `StopGradient(g)` can
  change a later derivative even when its value is exactly `g`. Keep both in the reverse loop. Skip the shift
  of a constant slope only when the literal stays finite in the scan dtype.
- `ReversedStep` preserves a nested rule on its definition. Evaluate independent expressions such as
  `CumSum(x)` in the original order and reverse the result. Keep the incoming gradient in its current
  order and check uses of `Prev` before substituting an array. Each callback invocation needs its own
  bindings and shape walk so two callers can differentiate the same derivative concurrently.
- What a rule reads is one step's (`WithinOneStep`): it cannot reduce, shift or reshape the gradient, and a value that the
  step reads whole, `Sum(w)`, has no gradient that one step knows. Both are refused, and the message names the way out: a
  `CustomGradient` of its own around that value, outside of the step.
- A value that does not read `Prev` is there before the loop. Under a rule of the caller's it is an operand of the scan
  (`NDExprRecurrence.Of`, `HasRulesOfTheCaller`), so the rule sees the gradient of all steps, once. So does a node of the
  body that the caller asks for (`OutOfTheSteps`).
- A second derivative through such rules is right or refused (`ForAPartOfTheGradient`): where the first one needs a value
  inside the step under a rule that is no multiple of the gradient, the rule would be asked for a part.

## Consumer-defined expressions

- The protected `NDExpr(NDExpr definition)` constructor in `NDExpr.Extensions.cs` takes a complete symbolic definition.
  The graph exposes it as operand zero. `PropagateGradient` transforms the accumulated gradient on that edge.
  Keep the original wrapper for reverse mode and `CompiledExpression.Expression`.
- A node with a definition (`HasDefinition`) is no node of a program. The hashing, comparing and binding walks go through
  it to its `Definition`, so an expression has the program of the same one without wrappers, and a graph that is built
  anew for every step finds it without a copy. Whoever asks a node what it is takes `ExpandExtensions()`: printing, a raw
  kernel, the classes of arrays. A single binding context with `KeepsLeaves` preserves shared nodes, embedded
  arrays, literals and delegate targets there. Never expand tuple outputs separately, as they can share a side effect.
- The node holds its definition (`Extended`, in the place of `_asFirst`). In a weak table the garbage collector follows a
  chain of layers link by link: a full collection over 4,000 of them took 5 s. `NDExprContent.Extension` lets native
  graphs bypass the weak table of reverse rules.
- A scan numbers its step before differentiation, so `BindScanGradient` maps both the rule inputs and the callback
  result to that step. Use `ScanLeaf` for arrays and `Prev`, and the completed `Rebuilt` map for intermediate expressions.
  A hoisted operand retains its own rules. The callback runs during differentiation and gets a fresh binding context on every call. Carry `ScanLeaf`
  through the contribution and the return to array operands so higher derivatives retain nested rules.
  Only the step's own numbered leaves may refer to its inputs. A callback's `Input(0)` can otherwise alias `Prev`.
- See `NDExprInheritanceTests` and `examples/NDExprExtensions.cs` for C# 14 static extensions on `NDExpr` and `np`.

## Nodes: one value, however many read it

- An expression is a graph. `var t = a * b; t + t * c` holds one multiply node with two readers, and it is computed once per
  element, as in the statements. EVERY pass enters a node once: it keeps an `NDExprNodeMap` of what it made of each node and
  gives the next reader the same. A pass that follows each reader's edge takes time (and emits code) per PATH: 25 nodes ended
  the process before 2026-12-22. So the walks are the base class's (`HashStructure`, `StructureEquals`, `BindArrays`,
  `InferType`, `LowerText`, `AppendSignature`) and a node class overrides its own part only (`HashNode`, `NodeEquals`,
  `BindNode`, `InferNode`, `LowerNode`, `WriteNode`), reaching its operands through the walk. `CanEmitVectorV2` / `HasSimd`
  answer for the node alone; the planner asks every node.
- In a kernel, a body emits its operands through the context (`ctx.EmitScalar(il, _left)`, never `_left.EmitScalar(il, ctx)`):
  that is where a shared node becomes one local (`NDExprSharedLocals`). The scalar `Where` branches per element, so a node
  also read outside a branch is computed BEFORE the where (`EmitBeforeBranches`, placed by `NDExprSharedNodes`: the innermost
  block that holds all readers); one read in a single branch is computed for the elements that take it.
- NumPy computes both arguments of np.where, and every choice of np.select, for all elements. A kernel may skip what an element
  does not take only while nobody can tell. A node that `Shows` (it runs the caller's code, or `MayRaise` for some values) is
  computed in the kernel's body, after the condition and before the choice, in the order of the statements. `If`, `When`,
  `Unless`, `Switch`, `Mux`, `NanTo`, `Coalesce` and the rest are the same node: no expression keeps a value from an operation
  but one that chooses before it, NumPy's way (`Power(x, Where(e >= 0, e, 0))`).
- Nodes are immutable, and none says it is shared: that is a fact about one tree. What a node carries is a process-wide unique
  serial number (`Serial`; consecutive within a thread, 0 for a leaf) and what its tree holds (`Holds(NDExprContent...)`: an
  array, a positional leaf, a reduction, a delegate, a text function), collected by the constructors, which take every operand
  through `Reads`.
- A literal is never shared: binding gives its second reader a copy (`NDExprBindContext.ForReader`), because each reader's
  array gives it its dtype.
- Sharing is part of a program's identity, since `v - v` over one delegate node calls it once and `f(x) - f(x)` twice: both
  hash walks name a met node by the position of its first visit, and a cached program must agree on those places
  (`NDExprProgram.Revisits`) before the trees are compared.
- A delegate must run once per element even when several STATEMENTS read its value (two fmax operands, a reduction and its
  `where:`, an average's values and weights, text stages): `NDExprSharedNodes.CallsReadByStatements` finds those nodes, and
  each becomes a value evaluated into an array first. A pure node read by several statements is computed again.
- Gates: `NDEvaluateSharedNodeTests` (random graphs against their statements, a counting delegate read from every place, every
  factory of the library by reflection), `NDEvaluateBranchTests` (what raises or calls in a branch, a choice, before a mask;
  random expressions of these against their statements), corpus block C14, `OpenBugs.NDExpr.SharedNodes.cs` (kernel size, walks,
  stages).

## Work done once

- EQUAL PARTS are one node: `NDExprProgram.Build` merges them (`NDExprEqualNodes`), whoever wrote them, by the text each node
  writes into the kernel key over its operands' numbers. So `WriteNode` must say every setting that changes the result. Not
  merged: a part that calls a delegate (`f(x) - f(x)` calls f twice), and parts that only different branches of a
  where compute, since a scalar kernel computes one branch per element (a part is given up only for an equal one in the same
  block of code or one around it; a statement of its own, a reduction for one, is computed before all of them).
- A FORMULA OF NUMBERS (0-d operands and literals: `x * Exp(k)`) leaves the loop: `NDExprNumbers` makes each largest one an
  input of the tree, a parameter whose value the kernel's prologue computes. The vector plan is asked about the tree without
  them and about the inputs it still reads. A part that calls a delegate stays (a prologue runs once per inner loop). A formula
  that raises does so whether or not a branch reads it, as NumPy's statement does.
- A PART OVER AN OPERAND THAT THE CALL REPEATS (`m * Exp(row)`) is evaluated first, over its own elements:
  `NDExprRepeats.PlanFor` finds the largest parts with fewer axes than what reads them, and the rest runs over their results
  through the statement plan's machinery (`NDExprStatementPlan.EvaluatingFirst`, a few plans per program). It is the CALL's
  shapes that decide, and the work it saves must be worth an evaluation (`WorthAnEvaluation`, in additions; `CostOf`): small
  calls repeat the work instead. A part that calls a delegate is always evaluated first, because how often it runs is visible.
- Never write a lambda into a method that runs per row or per call: C# allocates what it captures where the method begins, used
  or not. The choice of a kernel's loop did that, 40 bytes per row.
- Gates: `NDEvaluateRepeatedWorkTests` (nodes, formulas and plans counted; random repetitions, every pair of dtypes, divided and
  undivided calls against their statements), the oracle's third replay of the evaluate corpus with the limit at 0
  (`EvaluateInParts`), `OpenBugs.NDExpr.RepeatedWork.cs`.

## Kernels: a loop per memory pattern, parts for a large tree

- A fused kernel is a `FusedLoop`: ONE METHOD PER MEMORY PATTERN (every operand contiguous; which inputs repeat an element and
  which run backwards; an AVX2 gather into a run or into steps; any steps). The contiguous one is emitted with the kernel, the
  others when a call first has that pattern. Never put two loops into one method, and never a branch per operand into a loop:
  RyuJIT keeps 1,024 variables of a method in registers (a NaN-pinned `+` or `*` takes 8 or 9 of them on .NET 10, per copy of
  the tree), and at a branch merge it spills everything on the evaluation stack. Five loops in one method made a sum of 7 arrays
  7 times slower per element than one of 6 and ended the process at 90. A kernel that gets faster with
  `DOTNET_JitMaxLocalsToTrack=0x1000` is over that limit. A new state of an input is a bit set beside
  `MixedRuns.Repeating` / `.Backwards`.
- A body asks for an input where the tree reads it (`ctx.EmitInput`): one read at a single place is loaded there and waits in no
  register.
- A tree of more than some twenty operations (`NDExpr.VectorWork`; 80 nodes when it computes element by element) is divided
  (`NDExprParts`) into kernels of 16 that run one after the other over blocks whose temporaries stay in the L1 cache
  (`NDExprBlockLoop`, an `NDInnerLoopFunc` like any other, so no driver knows). It is faster besides: a chain of 128 operations
  waits for its own latency, eight `Exp` in a row cost four times one. A node class whose vector body is more than a few
  instructions overrides `VectorWork`, and one that raises for some values overrides `MayRaise`: it is then computed for every
  element that a statement computes, and for none that a mask leaves out. Its dtype table has no entry for a bound that np.clip
  drops (`Clip(u8, -300, 40)`), so a pass that asks every operand asks with `TryGetValue`.
- Every pass over a tree calls `NDExprStack.Descend()` before it calls itself, and whoever starts one catches
  `InsufficientExecutionStackException` and starts over with `NDExprStack.OnLargeStack`: a tree may be hundreds of thousands of
  levels deep, and a stack overflow ends the process.
- RyuJIT does algebra on numbers and forgets NaN. It folds a negation into its neighbour (`-x + c` → `c - x`, `-x / c` →
  `x / -c`), an exclusive or with `-0.0` included, so the NaN never passes the negation that flips its sign; and it drops
  `x * 1`, `x / 1`, `x - 0` and `x + -0.0`, so a signaling NaN stays signaling (.NET 11 also makes `-x` of `x * -1`). A fused body
  negates through `EmitFusedNegate` and loads such a literal through `EmitHiddenLiteral`; integers are tested for zero through
  `WhereNode.EmitTruth` (`kernels.md`). Which of two NaNs an addition or a product keeps
  costs two instructions to pin and is pinned only where both operands can be one (`BinaryNode.NaNOrder`). Not modelled: a NaN
  LITERAL or a repeated NaN beside NaN elements, where NumPy's choice depends on the element's position (`kernels.md`), and
  the payload of complex products and quotients with two NaNs.
- The raw kernels of the custom-op API (`NDExpr.Compile(types, type, key)`, `CompileNumPy`) go through the same loops and the
  same division.
- Gates: `NDEvaluateLargeTreeTests` (random trees of 300 nodes, every length around vectors and blocks, all 256 patterns of
  four inputs, 300 arrays, 60,000 levels, NaN bits, delegates and exceptions in branches, the number of kernels and of methods
  compiled), `OpenBugs.NDExpr.KernelSize.cs` (the stack a kernel writes), corpus block C15.

## The way of a node: vectors, the engine's loop, one element after another

- A tree that the vector plan refuses (a function without a vector body, an edge between two dtypes, float16 or complex128
  beside anything but arithmetic) is divided by the way of each node. `NDExprRoutes.TryPlan` asks `node.WayOf`: VECTORS, with
  the neighbours whose vectors have as many lanes; ENGINE, the loop that the np.* function itself runs (`UnaryInnerLoop`,
  `BinaryInnerLoop`, `ComparisonInnerLoop`, `WhereInnerLoop`, `CastInnerLoop`, `RoundInnerLoop`, `HalfClipInnerLoop`);
  ELEMENTS, for what has no better loop anywhere, a delegate, a decimal. The parts run over the blocks of `NDExprBlockLoop`, like a
  large tree's.
- A function that gets a fast route in the engine gets it as an inner loop too (`DenseUnaryLoop.TryCreate`, `BinaryInnerLoop`), or expressions
  become slower than the statements they stand for; the emitter never gets a second implementation.
  A new node class overrides `WayOf`. `NDEvaluateRouteTests.EveryFunction_HasAWayOfItsOwn` lists, per dtype, the functions
  computed one element after another: a new one there slows down every expression it is written into.
- An engine loop reads each operand at one dtype, which `NDExprWay.Reads` names; the plan writes the conversion out as a
  `CastNode` that two readers of a value share. It may change nothing else: the plan compares every node's dtype afterwards and
  gives up on a difference, and it leaves out a bound that np.clip drops for the dtype of the values, which would clip values
  that were converted first.
- `StagedLoop` makes an inner loop over any strides of a loop over adjacent elements (`DenseLoop`): blocks of 4 KB for a stepped
  operand, one value for a repeated one if the loop says it takes it, one computed element for a chunk that repeats
  altogether, a copy for an input that is the output too (a loop may store a part of its output and begin again). The `aux`
  pointer of these loops is null or the address of the elements of the WHOLE call, which decide whether building a table pays.
- A number (a literal, a 0-d operand, a formula of these) reaches an engine loop as a CELL, 16 bytes that are filled once per
  inner loop (`NDExprBlockLoop.Cell`).
- An estimate decides (`NDExprCosts`, picoseconds per element): `int8 * int64 + int64` is faster in one element kernel than with
  its conversions stored and loaded again. And an inner loop of fewer than `NDExprBlockLoop.Fewest` elements (8 to 64) goes to an
  element kernel of the whole tree, compiled when the first one is met. So a node needs its scalar body besides, with the same
  bytes.
- WIDER REGISTERS (`DefaultEngine.HasWiderLoop`): where .NET keeps its vectors to 256 bits though the processor has 512, the
  engine's float32 tanh, exp, exp2, log, sin and cos are faster than the bodies of a kernel (tanh 0.38 ns an element against 1.34),
  so a tree that one vector kernel holds is divided at them as well. NOT EVERYWHERE: such a processor lowers its clock for 512-bit
  code, and EVERYTHING ELSE that runs between the wide loops takes a quarter to a fifth longer. So the whole of what is evaluated
  together decides (`NDExprCosts.GainInWiderRegisters`, all expressions of a tuple), and its parts follow
  (`CompileNumPy(inVectors:)`): an exponential goes out with up to some 10 operations beside it, a tanh with some 50. Inner loops
  under `FewestForWiderLoops` (512 to 2,048 elements) take the undivided kernel, whose cache key ends in `|v`, because the same
  signature names both. Measure such a thing on ONE calm core, in CPU time, and run each variant for some milliseconds before its
  turn counts: the clock stays low for most of one after the last wide loop.
- Between two masks emit with `ctx.MaskElement`: a float16 lane has no vector type, and an operation emitted for `Half` ends the
  process when it runs.
- `NDExpr.Kernels` (`Planned`, `ByElement`, `Divided`) is the tests' hook and part of every cache key. A new way is tested with
  both forced ones: the oracle replays the whole `evaluate.jsonl` with each (`FuzzCorpusTests.EvaluateWith`).
- Gates: `NDEvaluateRouteTests` (the ways, every function over every dtype, random expressions, every length around the loops'
  limits, `out=` as an operand, numbers, threads), `StagedLoopTests`, `OpenBugs.NDExpr.ScalarTrees.cs` / `.EngineKernels.cs` (the
  division of the measured formulas).

## Rows of a few elements: runs

- A mean per channel, three of six columns, a column beside a matrix, a reversed axis: operands that do not form one run, which
  the iterator hands out a row at a time. `NDIterRef.ForEachRun` hands them to the kernel as a few long runs instead. In the
  order of the iteration each operand is, for itself, ADJACENT (used where it lies), ONE VALUE (step 0), REPEATING (its few
  elements written out over and over once, up to 4 KB) or APART (copied into a block by `RowCopy`, many rows per call; in place
  when the run lies within one row). `RunOperand` answers for any axes and any run, for the streamed reductions too.
- An operand that lies in COLUMNS (a matrix beside its transpose: its elements are adjacent along an outer axis) is apart in
  the worst way, one element of each cache line per row. A few of its rows are fetched together, transposed
  (`DirectILKernelGenerator.TransposeTile`), into a PANEL, column by column as they are asked for (`UsesPanel`: at least 4 rows
  and 256 columns; 32 rows, 16 from 8 KB a row on). The order of the iteration stays: a delegate still sees the elements one
  after another. `Reach(start)` says how far a run may go, which is to a panel's end and to the end of a long row that is read
  in place: ask it before `Run`. Only an operand that is APART gets a panel; a repeating one has a pattern for its memory.
- So a kernel sees runs, never rows: an element must get the same bits wherever in a run it lies. No kernel needs a second loop.
- The limits are measured (the constants of `NDIterRef`): 12 rows and more, of 2 KB at most, of which 768 bytes are copied at
  most; an operand in steps does not count, for a kernel reads it one by one as well. Beyond them there is a call per row. An
  operand with a panel lifts all three: a row of any length is then cut into even pieces of up to 8 KB that end with it.
- A result of another dtype (`dtype=`, `out=`) is converted run by run on its way out, for every shape. The buffered iterator is
  left for a cast into an output that is repeated along an axis.
- An output that is repeated along an axis keeps a call per row: somebody's own reduction. An iterator without
  `COPY_IF_OVERLAP` asks `OutputSharesMemory` first (`ExecuteExpression`): a row computed from the row before it is an
  accumulation. `np.where` runs its kernel this way too.
- `NDIterRef.RunCalls` counts the calls on this thread, for tests.
- Gates: `NDEvaluateShortRowTests` (every pair of eleven layouts, operands in columns, the limits, casts, results into slices,
  aliases, failures),
  `NDIterRunsTests`, `RowCopyTests` (against inaccessible pages), `OpenBugs.NDExpr.ShortRows.cs`.

## Masks: `where=` of a call

- The selected elements are written and NO other, not even with the value it has: another thread may be writing it through a mask
  of its own. So nothing is blended. AVX2 has a store that skips lanes of 4 and 8 bytes; elements of 1, 2 and 16 are stored one
  after another, which is why a scattered mask costs bytes 0.3 ns each and float32 0.2 (`SelectedElements`). `np.copyto(where=)`
  is another design: it writes every element of the run.
- `NDIterRef.ForEachSelected` takes the iteration in the runs above, cut into blocks of 8 KB, and counts the mask of a block
  first. Nothing selected: nothing is read. Everything: as without a mask. Otherwise the cheapest of three ways: RUN BY RUN (a
  call per run of selected elements, in place), PACKED (the selected elements of each operand side by side, one call, the values
  put where they belong), ALL (the block is computed whole, the selected values are stored).
- The mask is the LAST statement's: `np.add(np.power(a, b), 1, where=m)` computes the power for every element. So the operands of
  the root in which something `Shows` are evaluated first and whole (`NDExprProgram.BeforeTheMask`, through the statement plan),
  and the mask runs over the rest. A delegate's value that two of them read is a statement before them, or each would call it again.
  Everything else is computed for the selected elements, which nobody can tell.
- ALL computes elements nobody asked for. It is closed to a root that holds a `Call` or may raise (`NDExpr.MayRaise`): then
  `NDExprProgram.CostOfAnyElement` is `NDIterRef.OnlySelected`. A delegate at the root sees the selected elements only, once each,
  in the order of the iteration, however they are computed.
- The estimates stand beside what they are for: `SelectedElements.PackCost` / `UnpackCost` / `StoreCost`, `NDIterRef.CallCost`
  (12 ns: the call, and the end of a run that no processor foresees), `NDExprCosts.OfAnyElement`. An operand whose run is one
  value (step 0) is not packed.
- The eager functions keep NumPy's loop, a call per run: which of two NaNs comes out depends on where in a run its element
  stands. So does a tree that is one `fmax` / `fmin`.
- Gates: `NDEvaluateMaskTests` (NumPy's bytes for 18 dtype pairs; every layout, conversion and kind of mask; `out=` as an operand
  or as the mask; delegates; threads; a page that cannot be written), `SelectedElementsTests`, `OpenBugs.NDExpr.Masks.cs`.

## Operands that stand still (`np.power`, `np.clip`)

- Two float32 / float64 loops of NumPy depend on the STEP of an operand (`ufuncs.md`): the exponent of power (-1, 0, 0.5, 1 and
  2 are 1/x, 1, sqrt(x), x and x*x instead of pow when it is 0) and the two bounds of clip (an element equal to a bound stays
  when both are 0). A node says which operands count in `StepOperands`.
- What reads no array stands still whatever the shapes: a literal exponent is emitted as its short form, any other such
  exponent through `PowerStrideZero*` (NumPy's five comparisons, once per vector), such bounds through clip's const loop
  (`ctx.StandsStill`, `NDExprStillValues`). What has the shape of the result moves: the ordinary loop, one comparison of shapes
  per input and call.
- A call that REPEATS an exponent or a bound (a column, one element, a view that repeats itself, an `out=` with more axes)
  asks NumPy's own decision, `NumPyUfuncInputSteps`, through `NDExprStepNodes.StandingStill`. A computed operand is DESCRIBED to
  it, not computed: the array NumPy's earlier statement would have made is dense, in the order the next section finds. When some
  node stands still, the same tree compiled with the other loop in those nodes runs (`NDExprProgram.ForStepsOf`, a few
  variants per program). It is one pass either way. A route that runs a program's kernel or streams takes `ForStepsOf` first.
- An integer power by a literal 0, 1 or 2 is a product (exact in wrapping arithmetic) and has a vector body, as every float
  power has: pow runs lane by lane (`PowerLanes*`), so that the rest of the tree stays in vectors. Helpers that kernels call
  are `AggressiveOptimization`: a kernel is optimized at its first call and would wait for its helper to be promoted.
- A negative integer exponent is refused by the kernel, element by element (`ValueError`), a literal one too: an empty base and
  masked elements do not raise; one that does not fit the dtype is the literal's `OverflowError` at typing.
- `NDExpr.Clip` is np.clip: one node with the drop rule for Python-int bounds, one dtype over its three operands
  (`PromoteMixed(operands)`, NumPy's n-ary `result_type`; two at a time is another answer) and a literal first operand at its
  default dtype. `NDExpr.Clamp` / `Saturate` are `np.minimum(np.maximum(x, lo), hi)`, whose ties go to the bound.
- A delegate that reads no array (`x + f(k)`, `x + f()`) is a value NumPy computes once, so it is a statement
  (`NDExprStatementPlan.AddStillCalls`). A value per element needs an array argument.
- Gates: `NDEvaluateStepTests` (every kind of exponent and bound against np.power and np.clip, the decision against the port,
  random expressions, the order of computed operands past half the buffer), corpus block C16, `OpenBugs.NDExpr.ScalarOperands.cs`.

## How the results lie in memory

- NumPy lays out every statement's result by that statement's operands, so the expression's leaves do not tell: a broadcast
  operand has no say in the axis order, the array computed from it has. `r + b` of a broadcast row and a column-major `b` is
  column-major, `r * 2 + b` row-major. It shows in the strides of the result, in the order `np.sum` adds (its last bits) and in
  which loop a power runs.
- `NumPyMemoryOrder` (`DefaultEngine.Evaluate.Layouts.cs`) answers for a program and a call: row-major when no operand has
  anything against it, the shared order when all have one, else it follows the statements over the strides alone
  (`FollowStatements`; `NDExprProgram.Layouts` lists them on first use). The root's fresh result, a materialized child
  (`MaterializeChildNumPyLayout`) and a described operand (`NumPyResultLayout`) all ask it. Never take an order over the leaves.
- `NDExpr.ResultLayout` names the functions with a rule of their own (`NDExprLayout`): `np.select` is row-major, `astype`
  sorts the strides (a repeated axis, stride 0, comes out innermost), `np.real` / `np.imag` are views, `np.imag` of real
  numbers is row-major unless the operand is column-major, and `np.round` has three ways (`OfRound`): a copy like astype's for
  complex numbers and for integers that keep their digits, the rint ufunc without decimals, row-major unless column-major with
  some. A new node that is not a ufunc states its rule there.
- `order='A'` is the LAST statement's keyword: column-major when every operand of that statement is F-contiguous by its flags, a
  mask included, and those operands are the results of the statements before it. `ResolveAnyOrder` replaces it by `'C'` or
  `'F'` at the entry (`EvaluateForCaller`; a text root asks its stage, `AnyOrderOfStage`), so nothing below meets an `'A'`.
- `where=` is an operand of the last statement and votes with it. The array a reduction streams lies in the order this gives
  (`TryDescribe`); operands that are dense in one common order leave nothing to ask when every statement keeps it
  (`KeepOneOrder`).
- Gates: `NDEvaluateStatementLayoutTests`, `NDEvaluateLayoutTests`, `NDEvaluateHandleTests` (`order='A'`), corpus blocks C18 (random
  expressions with their strides and sums) and C21 (`order=`).

## `np.select`

- `NDExpr.Select` is one n-ary node (`SelectNode`), not a chain of `Where`s: one dtype over the choices and the default
  (`PromoteMixed(operands)`), conditions that must be bool (`TypeError` with the position; looked at after the arguments and
  the dtype, as np.select does), and literals that are CAST to the dtype (`ConstNode.CastTo`: 300 beside int8 is 44, an int past
  2^53 reaches a float32 with one rounding) where an operand of a ufunc or np.where is packed and may not fit. An int literal
  as a choice beside an unsigned dtype is np.copyto's `same_kind` refusal (`SelectNode.RefuseCasts`, run by
  `ResolveNumPyTypes`); as the default it wraps. `NDExpr.Switch` is the chain of np.where's.
- It stays one node through binding, the statements and the text lowering, so nothing evaluates half a select under another
  dtype. Every compile starts by replacing it with `Where`s that are told the dtype (`SelectNode.Expand`, `WhereNode`'s
  `dtype`), which are vectorized and divided like any where; a pass inside a compile never sees a `SelectNode`.
- Text among the operands makes it one `NDExprSelectStage`, np.select's own call.
- Python ints among themselves are int64 whatever their size (`NDExprTypeRules.DefaultOf`): `np.result_type(5, 2**64 - 1)` is
  int64, np.select wraps, a ufunc and np.where raise `OverflowError`, a comparison compares exactly.
- `Cast`, `Where` and `Select` convert with `EmitAssignmentConversion`, the arrays' own cast. It differs from an operand's
  conversion (`EmitConvertTo`) beside decimal only: `Converts` wraps and gives 0 where the C# operators raise.
- Gates: `NDEvaluateSelectTests`, corpus block C17.

## Functions of NumPy: by other nodes, and over whole arrays

- A function that other nodes compute (`NDExprFunction`: np.sinc, np.i0, np.nan_to_num, np.isreal, np.iscomplex, np.float_power,
  np.ldexp, the parts of np.modf and np.frexp, `NDExpr.Complex`) is one class: its dtype (`TypeOf`, NumPy's refusals
  included), the nodes that compute it once the dtypes are known (`Expand`), the memory order of its result, its class over a
  matrix, itself over text (`OverText`), its text. Every pass sees ONE `FunctionNode`; a compile begins by replacing it
  (`SelectNode.Expand`, as for np.select).
- The nodes must have the function's dtype: `CheckExpansions` refuses a compile where they do not (a kernel would write 8-byte
  numbers into 2-byte slots). A number that has nothing beside it to take a dtype from gets one (`Literal(value, type)`):
  np.where of two Python floats is float64.
- A step that no node has is a method of the library, `CallNode.OfLibrary`: it has no memory and no effect, so it holds no
  `NDExprContent.Call` and keeps the element where a caller's delegate would need a statement or a run of its own.
- `np.sinc` and `np.i0` themselves evaluate these nodes, so a test that compares the two proves nothing: their own tests and the
  oracle do.
- `Divmod`, `Modf` and `Frexp` give a named pair of expressions. Each is computed on its own: both parts of np.frexp in one
  expression call it twice.
- A function that needs its operands whole (`NDExprArrayFunction`: np.isin, np.nan_to_num with an array among its fills, np.take,
  the running totals, np.diff, np.ediff1d, np.trapezoid, np.unwrap, the quantiles) is one small class: a key of its settings, its
  dtype, its shape and the call of the engine's member. `NDExprStatementPlan.TryLower` makes a statement of it: its operands are evaluated
  fused, the function runs over them, the rest is fused around the result. There is no kernel to compile for one (`Compile(inputTypes, ...)`
  refuses). A text operand makes either kind a stage. For a new one:
  - a function whose dtype rules are long is asked for it, over ones (`DtypeOverOnes`). What it refuses there it refuses again when
    it runs, among its other refusals in NumPy's order, so the typing says float64 and no more. The dtype is only announced: the rest
    is typed by the array that came (`np.quantile` of float32 numbers is float64 with a float64 `q`, and a float32 NaN if one of them
    is NaN);
  - an engine function runs INSIDE a program build there, and np.trapezoid's evaluates an expression itself. What a build reads must therefore
    belong to it: `NDExpr.TakeScratch` takes the thread's scratch away until the program is built;
  - `Run` calls the engine, never np.* (`NoEngineFileGainsAnNpCall` counts). An engine's member leaves its temporaries to the scope
    of its np.* function, so the statement that calls it is `[NDScoped]`: over positional operands and in a handle there is no other
    scope (`Corpus_EvaluateOverPositionalOperands_LeavesNoUndisposedIntermediates`). Over a matrix np.* is called instead, whose class it
    follows: an arm of `NDExprOverSubclass.CallOver`, above the engine;
  - at the root it gets the evaluation's `out=` when np.*'s function has one (`HasOut`), under that function's rule; any other
    keyword makes its result an operand of the last step. The caller's own array coming back (`np.diff(x, 0)`) is copied;
  - `TryShapeOver` returning false means that np.* refuses these shapes, in its own words.
- A node whose operands do not simply broadcast overrides `TryShapeOver`: the search for the statement that does not fit
  (`DefaultEngine.Evaluate.Shapes.cs`) goes on with the shape it gives.
- What stays apart from NumPy: `np.sinc` of complex numbers and `np.float_power` of complex ones are the C library's `csin` and
  `cpow` there (F5); `Complex(re, im)` is NumSharp's own, since `re + 1j*im` makes a NaN of the real part beside an infinite
  imaginary one.
- np.median has `overwrite_input=`; no factory has it: an expression never writes into its operands.
- Gates: `NDEvaluateFunctionTests` and corpus `evaluate_statements.jsonl`, block S1; `NDEvaluateArrayFunctionTests` (random calls
  over every dtype against np.*) and block S3 (every function over every dtype, the formulas, random trees, `out=`, refusals).

## Neighbours and recurrences: `Shift` and `Scan`

- `Shift(x, k, axis)` is np.roll's shift without the wrapping: at `i` stands `x[i - k]`. Without a fill it is a `ShiftNode`, which no pass
  but the first of a program build ever sees (`NDExprProgram.BuildShifted`):
  - what is computed beside it, up to a reduction, a function over whole arrays or the root, is a REGION. The program holds the region over
    VIEWS of its operands (`NDExprShifts`), one per operand and distance; the lengths are the call's, so every call makes them (`Over`).
    Shifts on the way to an operand add up: `Shift(Shift(x, 2), -2)` is `x`, whole;
  - a reduction or a function inside a region, and a delegate's value that is read shifted, have to be arrays first: `ToEvaluateFirst` names
    the outermost, and the program is a statement plan whose remainder is built with its own shifts then;
  - a value with a shift in it is shortened together with what stands beside it, so it cannot be an array of its own there. Whoever evaluates
    a value before the rest asks `NDExprShifts.OnlyInPlace` first (`NDExprSharedValues`, a delegate of several expressions) and lowers with
    `EvaluatingFirst`, never with `TryLower`, which takes the operands of a scan and of a float fmax apart. Without that a formula worked over
    60 elements and raised over 1,000, where a shared value is evaluated first, or was one element short. One that stands alone may be
    first: `(r - Mean(r)) / Std(r)` over log returns computes one logarithm for each;
  - a program with `Shifts` has no kernel. Whoever takes a program to run it asks for them: `EvaluateForCaller`, `EvaluateCore`,
    `StatementOperand`. Several expressions with a shift among them are evaluated one by one, as over text;
  - an operand of a statement whose own program has statements exists around a shift only. Its shape is theirs to say, not the broadcast of
    its inputs.
- With a fill it is a function over whole arrays (`NDExprShifted`), as long as `x`, with np.where's dtype.
- `Scan(body, init, axis)` is the loop `prev = y[i] = body(prev, x[i])` (`NDExprRecurrence`, a function over whole arrays): its operands are what
  has a value before the loop starts, init last, and the body is a tree over numbered inputs, one of which is the element before
  (`InputNode.IsCarried`). The function holds the caller's numbers and delegates, so an evaluation BRINGS it like a delegate
  (`IsBrought`): a program knows its form and its number, and 60 formulas with other coefficients compile nothing.
- The dtype is a fixed point: the body's with init as it is, then with that dtype for `Prev`, until it stays. A C# number for init has none, and
  neither has what is computed from numbers alone, as in Python (`0 * 0.5` takes the dtype of the array it is added to).
- The loop (`DefaultEngine.Scan`) goes by ROWS (a kernel that carries the last result in a register, `FusedLoopSource.Carried`) or by STEPS (the
  body's ordinary kernel, in vectors, which reads the step before from the result; a wide step in tiles of half the first-level cache).
  Every element has the same bits either way. Delegates are called in the loop's order: a step of all rows before the next one.
- `Prev` cannot be read by a reduction, a function over whole arrays or a shift; a condition over text becomes an operand.
- Operands of a scan are read side by side (`ReadsTogether`), so a shift in the body shortens the loop: a filter that starts at its first input takes a
  fill.
- NumPy has neither function. A matrix among the operands gives the result its class, as a ufunc's would (`IsNumSharpsOwn`).
- Gates: `NDEvaluateShiftTests` (formulas against slices, 1,200 random ones against np.roll, 1,500 that share their parts with everything and with
  nothing evaluated first; test a formula over 1,000 elements too), `NDEvaluateRecurrenceTests` (every body over every
  dtype and 900 random layouts against the loop, the kernel calls, the order of delegates), corpus `evaluate_statements.jsonl`, block S6
  (slices and a loop in Python: `_EvRegion` in `gen_oracle.py`).

## NumPy's names: np.* over an expression

- `np.sqrt(x)`, `np.where(x > 0, x, 0)`, `np.mean(x, axis: 0)` over an `NDExpr` build the node. The overloads (`APIs/np.expressions.cs`)
  are written by `tools/gen_np_expressions.py`: a NEW NODE that is a function of NumPy gets its line there, then run the script
  (`--check` compares). `NDExprNpFunctionTests` asks the assembly: a factory without its function fails it, and so does an overload
  whose parameters are not its function's (less `out`, a ufunc's `where` and `dtype`, and what one call decides: `overwrite_input`,
  `returned`, `copy`).
- A call without an expression must mean what it did before there were two overloads. An array converts to an expression and not the
  other way round, so C# prefers the array, for a number or a string too. That is not enough in two cases:
  - over arrays the parameter is an `object` (the comparisons, `np.where`, `np.fmod`): an overload for each place an array may stand in,
    `NDExpr.OfArgument` makes a number of one again;
  - the parameters over arrays are no beginning of the overload's (`out` in their middle, an `object` among them): the operand is a
    `TExpr where TExpr : NDExpr`. C# infers `NDArray` for an array, finds that it breaks the constraint and drops the overload. An
    interface does the same for an array and makes `np.sum(null)` ambiguous.
- `NpExpressionResolutionTests` (NumSharp.Tests.Build.Analyzer) compiles 44,000 calls made from the signatures, as C# 12: every number of
  arguments by position, every one by name, every kind of value. It is what finds an ambiguity like `np.all(a, 0, true)`; the
  project's own tests have too few such calls.
- `np.isclose` is a function node with NumPy's dtype rules (`NDExprIsClose`): a number for the reference stays Python's, tolerance
  included, so `np.isclose(float32, 1e300)` is True there and here.
- `np.evaluate(a * b + c)` over arrays compiles and fuses nothing: C# runs NDArray's operators before the conversion. The analyzer reports it
  (NDW032, `tools/NumSharp.Build.Analyzer/EagerOperandAnalyzer.cs`), and an np function too when np.evaluate computes it element by element.
  It tells the others by their generic overload; the seven that have none are named in it, and `EagerOperandTests.EveryFunction_IsOnItsSide`
  fails when a new function is on the wrong side. A call is reported only when the overload over expressions takes every argument it has (not
  with an `out=` or a `dtype=`), so the correction in the message compiles; an `np.evaluate` inside an expression is meant.

## The text of an expression

`ToString()` prints the NumPy statement the tree stands for, as Python that runs (`NDExpr.Formula.cs`): bind the names and NumPy's
answer is the reference. `CompiledExpression.ToString()` adds the dtypes as a comment.

- Names: `in0` is `Input(0)`; `a0`, `a1` are the embedded arrays in the order the text comes to them; a 0-d array is its value
  (`np.float64(0.5)`; a text scalar with its dtype where `np.str_` would lose it); a node that several others read is written
  once, `(t0 := a0 + a1) * t0`.
- What reads right and is another statement: `a ** 0.5` (np.sqrt, so powers print as `np.power`), an operator over numbers alone
  (Python computes it, and the result adopts a dtype), `np.int8(300)` for a cast (it raises), and `a0 * a1` for `np.multiply(a0, a1)`
  over a matrix, where each prints as it was written (`NDExprFormula.IsFunction`).
- A number is written for who reads it (`NDExprLiteralText`), as it is typed: beside a ufunc's operand a C# `float` is
  `np.float32(0.1)`, numbers alone have the dtypes of their C# types, and a comparison, np.where, np.clip and np.select take
  Python's number.
- A new node implements `WriteFormula` (it does not compile without) and hands its operands to `Ufunc` / `Call` / `Operand` /
  `Argument`, never to their own `WriteFormula`: those name the shared ones, set the brackets and watch the stack. A node whose
  tree is a rewrite of the function it prints as overrides `FormulaOperands` too.
- Gates: `NDExprFormulaTests` (the texts; every factory is in its table) and, in the pythonnet suite,
  `EvaluateFormulaLiveParityTests` (the texts run in NumPy and answer what np.evaluate answers: every form, every C# number type
  beside every dtype, random expressions beside the same statement in calls alone).

## Typing

Dtypes follow NumPy's result_type per node (`NDExpr.Typing.cs`): NEP 50 strong-strong including the int/float tier
crossing (`i4+f4 → f8`); weak Python-scalar literals (`i4+2 → i4`, `f2+2.5 → f2`, `bool+2 → i64`, out of range →
OverflowError); `true_divide` of ints → f64; `arctan2` tier floats; `power`/`remainder`/`floor_divide` bool → i8; the
unary math tiers (bool/i8 → f16, i16 → f32, i32+ → f64); comparisons → bool. `(i4*i4)+f8` wraps the multiply in int32
before promoting, as NumPy's unfused sequence does. A node NumPy has no loop for raises NumPy's plain `TypeError` at
typing, with its coercion text (bitwise / invert / bitwise_count of floats; fabs / spacing / signbit / floor / ceil /
trunc / cbrt / deg2rad / rad2deg / arctan2 / floor_divide / remainder of complex; isposinf / isneginf of complex its
ambiguity text). `Real` / `Imag` of a weak
literal is the weak literal of the part (`NDExpr.Real` / `NDExpr.Imag` fold it, as `np.real(7)` is the Python int 7:
`np.real(7) + uint8` is uint8); of a strong literal (float16, decimal, char) it stays a node.

- A LITERAL KEEPS ITS C# TYPE (`ConstNode.Own`; `int` counts as int64). Between two literals the types decide
  (`NDExprTypeInfo.IsNumber`, `DTypePromotion.CommonNumberType`: `1.5f * 2` is float32, `ufuncs.md`). Beside an array it matters where
  the array's kind is lower, so that there is no dtype to adopt: the two-operand ufuncs' table gives the number its own width
  (`bool * (short)2` int16, `int8 * 2f` float32), and `BinaryNode` / `MinMaxNode` read that table (`NDExprTypeRules.PromoteUfunc`); `np.where`, `np.clip` and
  `np.select` use np.result_type, `int64` and `float64` (`PromoteMixed`). An int past int64 is refused beside a bool array in
  every two-operand ufunc, comparisons included (`CheckIntBesideBool`).
- OPERATORS (`NDExpr.Operators.cs`, generated by `tools/gen_ndexpr_operators.py`: edit the script): one overload per operand type, because
  NDArray's `(object, NDArray)` and NDMatrix's `(object, NDMatrix)` make anything less than an exact match ambiguous, and a
  number without an overload becomes an array operand. `==` and `!=` are comparisons with a form of their own
  (`NDExprComparisonForm.Operator`): text beside numbers is unequal everywhere, where the function has no loop. Nodes are
  compared by reference in code (`is null`, `ReferenceEquals`). A number or string on the left of a comparison is Python's
  reflected one. `array << expr` is declared by NDArray and NDMatrix.
- null IN A COMPARISON is Python's None (`NDExpr.CompareWithNone.cs`; the arrays' rule is in `comparison.md`), one function of the
  operand that is there, by operator (`Compare`, `OrNone`), factory (`NDExpr.Comparison`) and np.* (`OfArgumentOrNone`): equality is
  `(x == x) & False`, whose operand is computed; an ordering is a library call that raises for each element
  (`CallNode.OfLibraryThatRaises`, `NDExprFunction.MayRaise`, so it `Shows`), hence for none of an empty array or of elements that the
  ordering's own mask leaves out. Any other null operand is a missing one, refused where the node is built.
- THE CLASS OF AN OPERAND may have the operator for itself (`np.evaluate.Subclass.cs`, `HasItsOwn`): the `*` of a matrix, a chararray's
  comparisons, `+`, `*` and `%`. A node knows whether it was written as an operator (`NDExpr.IsOperator`: `BinaryNode`, `ComparisonNode`,
  a comparison with null); over plain arrays that decides nothing and is no part of a program's identity. `OverItsStatements` calls the
  class's operator (`CallOperator`) on the VALUES of the operands, whatever type the C# variable has, and the rest stays fused;
  `MayHoldAnOperatorOfAClass` keeps every other evaluation over a matrix off that path. An operator between an expression and an
  `NDCharArray` does not compile (ambiguous with its `(NDCharArray, object)` operators).
- An expression given for an `object` operand is its value (`NDArray.asanyarray`, numpy.ma's `AsData`).
- THE CLASS of the result (`APIs/np.evaluate.Subclass.cs`): np.evaluate is `[SubclassAware]`, not woven. An elementwise result is
  wrapped by the operand npy_find_array_wrap would pick, carried from node to node (`NDExpr.KeepsSubclass`: false for where,
  select and round with decimals); a reduction of a matrix calls the np.* function on the operand as a matrix. A new node whose
  function drops the class overrides `KeepsSubclass`; a new reduction kind gets an arm there too.
- Gates: `NDExprOperatorTests` (every overload by reflection, every operand type through the binder, every number type beside
  every dtype), `NDEvaluateMatrixTests` (the classes of the results, the operators of the classes).

## Text operands (plan [evaluate-text.md](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/evaluate-text.md))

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
  (`NDExprContent.TextFunction`): a `StringsNode` (`StrLen(int array)` raises NumPy's no-loop error per call) and
  a `Cast` to a text descriptor (`Cast(age, "U5")`).
- `NDExpr.Cast(x, DType)` is the one Cast overload (an NPTypeCode, a Type or a dtype string converts to DType): a text
  target is a whole descriptor kept on the `CastNode` (`TextTarget`, part of the node identity), and
  `NPTypeCode.String` alone is refused by the conversion (no class, no width).
- `NanSum` / `NanProd` mark their `ReduceNode` (`IsNanFamily`, part of the identity): over text they are np.sum / np.prod
  of the operand (NumPy's `_replace_nan` leaves a string array as it is), not their numeric `Where(IsNaN(x), fill, x)`
  rewrite, which a user's own `Sum(Where(IsNaN(x), 0, x))` still runs statement by statement.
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

## Several expressions in one call

- `np.evaluate(NDExpr[] exprs, NDArray[] operands = null, NDArray[] out = null)`, and the same over a pair or a triple, which comes
  back as a named one (`TensorEngine.Evaluate(NDExpr[], ...)`, `DefaultEngine.Evaluate.Tuple.cs`). THE CONTRACT: each result is what
  np.evaluate gives for its expression alone (dtype, shape, layout, bits, its function's own `out=` rule), from the arrays as they
  were before the call. Where two `out=` share memory the later expression's values stay. No keyword but `out`: `dtype=`, `where=` and
  `order=` belong to one statement.
- While they are compiled a `TupleNode` stands over them (`NDExpr.Tuple.cs`), so what is said above of one tree holds for all of them
  together: an array is one operand, equal parts are one node, a delegate's value is computed once, a reduction that two read is one
  statement. An expression that no other reads is a root like a single one (`ReadByNoOther`): it keeps its own `out=` rule.
- `NDExprTuplePlan` says which of them run in the PASS. By themselves are evaluated: leaves and numbers, reductions, functions over
  whole arrays, what the engine answers with bits a kernel may not give (float fmax / fmin, `a + k` and `a * k` with a 0-d array, or
  with an array of one element, which only the call shows: `DefaultEngine.RepeatsANumber`), and
  whatever may stop in the middle (a delegate, `MayRaise`: an integer power, any decimal). So a pass cannot fail once it runs. When the
  shapes of a call do not go together, or an `out=` needs a cast, all are evaluated by themselves.
- NO KERNEL HAS TWO OUTPUTS. Each expression is a part with the kernel it would have alone, and so is every value that several of them
  read (`NDExprParts.CompileTuple`); the parts take turns over blocks (`NDExprBlockLoop`), and one may read another's result where it was
  written. A block takes a quarter of the first-level cache with ALL its streams (`TupleBytes`, measured: over arrays from memory that
  is a fifth faster than most of the cache), but never fewer elements than a call of a kernel is worth (`WorthACall`, 512) while they
  take at most 64 KB (`NearBytes`).
- THE PARTS STAND IN ONE ROW. An expression that was divided itself gives its parts to the row (`NDExprParts.Row.Insert`): as a loop inside
  the loop it laid its blocks out again for every block, and told the engine's loops that the call is one block long, for which they try
  neither tables nor vectors. It stays whole in a second row alone, for inner loops too short for its blocks (`Fewest`). The loop that a
  kernel has for the strides is chosen once per call (`LoopsFor`, kept for the next call), not once per block.
- RESULTS OF SEVERAL SHAPES, as a step over the weights of a network has them, run in a pass for each group of expressions that have a
  shape and a streamed input in common (`NDExprTuplePlan.Groups`: a weight and its two averages). Evaluated one by one they were 88 calls
  a training step, each computing the averages again. The groups follow from the shapes of a call, so the plan keeps those of the last one.
  Two weights of one shape stay apart, also when a 0-d learning rate is read by both: one pass over arrays that have nothing in common
  saves no work and reads from more places. What keeps a call from its one pass (a step that asks for another loop with an `out=`, parts
  to be evaluated first) keeps it from its groups.
- An `out=` that is an operand is written in place when no part reads that operand afterwards (`MayWriteOver`) and no later group does
  (`LaterGroups`); any other overlap gets an array that stands in for it until all is computed (`TupleCall.StandInFor`).
- A TRAINING STEP HAS HUNDREDS OF ARRAYS, so nothing in a call may look at every pair of them: which arrays an `out=` may share memory
  with comes from `NDMemExtents` (sorted once per call), which places hold one expression from `TupleNode.SameBefore`, what a part still
  reads from the lists behind `MayWriteOver`. 14,000 nodes took 101 ms a call with the pairs and take 29 without.
- THE RESULT OF A STATEMENT IS RELEASED AFTER ITS LAST READER (`NDExprStatementPlan.ReadUpTo`, `ReleaseWhatIsRead`), in one expression and
  among several, so that the next one lies where the cache is warm. Kept to the end, the values between the layers of a network cost
  a third of the step in new pages. What an expression or the remainder reads stays to the end. A statement's array that is all there
  is to an expression becomes its result as it is, once.
- The order is NumPy's: the statements of the first expression, that expression, the statements of the next
  (`NDExprStatementPlan.Turns`). It shows in delegates and in refusals. One that waits for the pass can be refused for its shapes and its
  `out=` only, and is asked before a later one's refusal is raised.
- The fixed cost is 0.1 us over separate calls. The tuple of expressions that are evaluated together again is found through the first
  of them (`NDExpr.TupleOf`), WEAKLY: a strong reference would keep the others' arrays alive.
- Short rows are handed over as runs, like those of one kernel (`ForEachRun(outputs:)`): a call per row costs a kernel call for every
  expression, 20 times what separate evaluations take over (10000, 3) beside a column.
- Over a matrix each is evaluated by itself (`NDExprOverSubclass.OneByOne`). Every overload RETURNS its `[SubclassAware]` computation's
  answer as it is: one that built the pair itself would be woven, and hand the computation plain views of the operands by position.
- Gates: `NDEvaluateTupleTests` (random lists against one evaluation each, `out=` anywhere in one buffer, the order),
  `NDEvaluateShortRowTests.SeveralExpressions_InOneRun`, block S4 of `evaluate_statements.jsonl`. Hooks: `NDExpr.DisableTuplePass`,
  `NDExpr.TuplePasses`, `NDExpr.TupleStandIns` (0 in an optimizer step, which writes every array in place).

## Reductions

- A reduction may stand anywhere. One below the root is a statement of its own (`NDExprStatementPlan.TryLower`): it is evaluated
  like an expression with the reduction at its root, and its result is an operand of the rest, a 0-d parameter when every axis
  is reduced. So everything below is said of a root. `(x - mean(x)) / std(x)` is two statements and one kernel; equal
  reductions are one (`NDExprEqualNodes`, in whatever branch of a where they are written).
- A value that several statements read (`e / sum(e)`) is computed by each of them, or evaluated first where that is cheaper
  for the call: `NDExprSharedValues` (`NDExpr.SharedValues.cs`) weighs its cost against an array of it, per call, by the sizes, and
  `NDExprProgram.StatementPlanFor` gives the plan. Never decide it at the build: over ten elements a store loses, over a
  thousand an exponential does. A value that calls a delegate is evaluated once in every plan.
- PLANNING TAKES TIME IN PROPORTION TO THE GRAPH (`ThePlanOfALongGraph_TakesWorkInProportion`): a network and its gradient are thousands
  of nodes, and nearly every one of its results holds nearly all of them. So `NDExprSharedValues.Choose` tells the loops apart however
  many there are (a list per node, shared with its reader; there was a bit for each of 64). A question about many expressions in a row
  (`TurnsOf`, `NDExprTuplePlan.MayStop`) hands ONE set of nodes that are answered to all of them. And an operand of a statement is copied
  over inputs of its own when it is first evaluated (`NDExprPart.FirstUse`), because it holds everything below it and most calls run
  another plan: ask `NDExprStatementOperand.IsComputed` what it is, `Part` only to evaluate it.
- The operands of such a program need not broadcast together: a reduction's operand and `np.isin`'s keys have shapes of their
  own. Whatever broadcasts all inputs of a program (`ResolveInputShape(program.IteratorOperands(inputs))`) must not be asked of
  one with a `StatementPlan`; ask the remainder, or evaluate it (`order='A'` is resolved there, `ResolveStageOperand` evaluates).
- A statement that is refused asks whether NumPy would have got to it: `ThrowWhatComesFirst(before: node)`. The elementwise
  statements before it belong to the remainder, which has not run yet: one whose operands do not fit is raised instead, or a power
  of integers by a negative one, which only computing it finds. A delegate is not called to find out.
- Over a matrix a reduction's result has the shape of the matrix's method, which decides what the rest computes, so the
  reductions inside are evaluated by class first (`NDExprOverSubclass.OverItsStatements`), delegates that several nodes read
  as well. `NDExprBindContext.KeepsLeaves` rebuilds an expression that stays one: binding would number its arrays and delegates.
- A root reduction IS NumPy's function over the array NumPy's sequence holds for the reduced tree:
  `np.evaluate(NDExpr.Var(tree, axis))` is `np.var(t, axis)`, in bits, dtype, layout, errors and `out=` rule
  (`DefaultEngine.Evaluate.Reduce.cs`). Two routes, and nothing else computes a reduction:
  - the STATEMENT (`ReduceStatement`): the engine's function over `t`. A plain leaf is handed over as it is, every layout,
    no copy; a computed tree is evaluated over exactly the inputs it reads, in the layout NumPy's ufunc allocates
    (`StatementOperand`), so an operand of a positional list the tree does not read takes no part; `np.real` / `np.imag` of
    complex numbers reach the function as the view NumPy holds, of the caller's array or of a temporary;
  - STREAMED (`TryStreamReduction`): `t` is described and never written. Which element NumPy's function adds to which follows
    from `t`'s dimensions and the order of its axes in memory (`StreamedArray`), and from nothing about the operands. The
    tree's kernel computes `t` block by block in that order into L1 scratch (`NDExprChildStream`, 8 KB, on a cache line:
    `OnCacheLine`), each operand handing out its elements in it as for a run (above), and each block is folded in the schedule
    the function runs over `t`. A stream owns pool memory when many operands lie apart: `Dispose` it in a `finally`.
- A factory has its np.* function's signature without `out=`: NumPy's names, order and defaults, as np.*'s overload trio
  (`NDAxis? axis = null`, `int axis`, `int[] axis`; argmax / argmin `int?`), held by reflection in
  `NDEvaluateReductionKeywordTests`. What is an array in NumPy is an expression here (`where:`, `initial:`, `mean:`,
  `weights:`): a statement operand of its own, evaluated over exactly the arrays it reads, never part of the reduced
  tree's broadcast or promotion, reductions in it included (`Sum(x, where: x > Mean(x))`). All
  of it is one bundle on the node (`NDExprReduceArguments`) and part of the program's identity. np.evaluate's own
  `dtype=` / `where=` / `order=` shape elementwise results and are refused for a reduction, naming the node's argument.
- `NanVar`, `NanStd`, `NanArgMax`, `NanArgMin`, `Median` and `NanMedian` are statements in every call: NumPy partitions, or
  replaces the NaNs of, the whole array.
- A new reduction is a new arm of `ReduceStatement`. It gets a stream only with NumPy's own schedule for it, and never an
  algorithm of its own beside np.evaluate: the copies of `_var` / `nanmean` / a four-accumulator fold that once lived here
  missed NumPy's bits, refused float16 and decimal, and were slower than the functions they copied.
- The engine's OWN functions reach the streams through `TryStream(tree)` (np.sum / np.any / np.all of masks), never through
  np.evaluate: it answers a reduction of a plain array by calling them, and the two would recurse until the stack ends.
- What streams: a call in the function's default loop (no `initial` / `where` / `mean`, no other `dtype`) over one axis or
  every axis, a tuple that names one or all of them included, whatever the layouts of the operands: dense in one order or in
  several, strided, reversed, broadcast. Then: `Sum` / `Mean` of float32 / float64 / complex128 (the host drives the pairwise
  recursion, a leaf at most a block), `Prod` of float32 / float64, `Min` / `Max` / `NanMin` / `NanMax` of the numeric dtypes
  with a lane schedule (`NumPyMinMaxReduce`), `Any` / `All` / `CountNonzero` and the sum and mean of a mask (byte scans), the
  flat `Mean` of integers, `ArgMax` / `ArgMin` where `t` is row-major (they count in that order). Everything else (float16,
  decimal, integer sums, `Ptp`, `Var`, `Std`, a float `NanMean`) is the statement, and so is `t` itself being an operand or a
  view of one that is not dense (`NDExprLayouts.LiesInAnInput`): NumPy reduces that where it lies, in loops that follow its
  strides. `Min` / `Max` over the parts of complex numbers never stream (`IsOfHalves`): NumPy's loop steps over two numbers
  there and gives another one of several NaN or zeros.
- A stream keeps the function's NaN, payload and sign, not only its value, which the oracle cannot see: a commutative
  operation written plainly leaves the choice to RyuJIT. Products run np.prod's own kernels over each block
  (`NumPyMultiplyLoops`; rows eight chains at a time); where a pairwise sum is split, the right half's NaN survives for
  float32 / float64 and the left one's for complex128, as in np.sum's folds. Gate:
  `NDEvaluateReductionTests.StreamedReductions_KeepTheirFunctionsNaN`.
- The flat `Mean` of integers produces the child at its OWN dtype (a cast inside the tree would be a loop of its own) and
  sums it as integers while no partial sum can pass 2^53 (every order is exact), else as NumPy does: one pairwise sum per
  `np.getbufsize()` fill of the float64 cast (`np.setbufsize` changes the last bits in NumPy too).
- `Any` / `All` / `CountNonzero` test `x != 0`; over a Boolean `x` that is typed by NEP 50 as an int64 compare (a scalar
  kernel), so `NDExprProgram.NonzeroBoolOperandProgram` streams `x` itself. `Any` / `All` stop at the first deciding block.
  A float16 operand (`TestsFloat16`) is the statement: its test has no vector form.
- The statement reads the operand the FUNCTION is called on (`ReduceNode.StatementOperand`): `x` for the factories whose
  child is a rewrite for the streams (`x != 0`, `Where(IsNaN(x), fill, x)`).
- `Average` without weights is a `Mean` marked as np.average's (`NDExprReduceArguments.IsAverage`): the same streams, and
  np.average's refusals (`axis: axis 5 is out of bounds …`, `ZeroDivisionError` for an average of nothing) where it does not stream.
- The weighted `Average` (`NDExpr.Average(a, axis, weights, keepdims)`, `WeightedAverageNode`)
  is `np.average(V, axis, W)` over the two sub-trees' VALUES, not a formula over their broadcast: weights of the values'
  shape stand as they are, weights of another shape must be one-dimensional with the axis's length and stand along it,
  and every other shape (a scalar, a row that would broadcast, no axis) is NumPy's `TypeError` / `ValueError`. So each
  sub-tree is a STATEMENT OPERAND (`NDExprStatementOperand`, `NDExprProgram.AvgValues` / `AvgWeights`: a leaf, a literal,
  or the sub-tree over exactly the inputs it reads; `DefaultEngine.StatementOperand` evaluates it into NumPy's
  temporary), as a float `FMax`'s operands are. Two sub-trees of one shape whose operands stream give the two sums
  without a temporary (`TryStreamWeightedAverage` over `AvgNumeratorProgram` / `AvgDenominatorProgram`); every other
  call runs the engine's `np.average` (`DefaultEngine.Average`) over the two operands, float16 and decimal included.
  Weights that need a cast are summed by np.sum (NumPy's buffered fills), and weights that hold a delegate
  (`NDExprStatementOperand.HoldsCall`) are evaluated once. The result dtype is keyed on the VALUES (int/bool →
  `result_type(values, weights, float64)`, else `result_type(values, weights)`), `out=` is checked over the values'
  reduced shape, and a zero total weight (an empty input included) raises `ZeroDivisionError`. Gates:
  `NDEvaluateAverageTests`, corpus blocks C8 and C11.
- Results: an array of the caller's own, writeable, 0-d included (NumPy's scalar stand-ins are read-only;
  `AsOwnWriteableResult`), in the layout NumPy's reduction allocates (`StreamedArray.Reduced`). A stream writes in the
  array's memory order, so `InReductionLayout` only relabels it for `keepdims`.
- `out=` follows the FUNCTION's rule: np.sum picks its loop from it and stores unsafely (`np.sum(float32, out=float64)` adds
  in float64), np.argmax takes a safe cast to intp. An explicit `casting=`, which NumPy's reductions do not have, is
  np.evaluate's own promise instead: the natural result written under that rule, the dtype and the shape checked before
  anything is computed (`ValidateReduceOut`, NumPy's texts). np.count_nonzero has no `out=`: a count is written under
  `same_kind`.
- Gates: `NDEvaluateReductionTests` (every reduction x 15 dtypes x layouts x axes against its function; over products of any two
  layouts, which must stream wherever two row-major factors do),
  `NDEvaluateReductionKeywordTests` (every keyword and kind of axis), `NDEvaluateMinMaxTests`, `NDEvaluateStreamingTests`,
  corpus blocks C9 (signed zeros kept), C12 (2,130 cells against NumPy) and C13 (3,104: the keywords, tuple axes); inside an
  expression `NDEvaluateInnerReductionTests` and block S2 of `evaluate_statements.jsonl` (the formulas over every dtype, random
  trees whose refusals are compared too). `MisalignedRegistry` excuses no evaluate reduction. Hooks: `NDExpr.DisableStreamingReduce`,
  `DisableExactMinMax`, `StreamingReductions`.

## Execution

- Known limits, each pinned with its cause and a direction for the fix in `test/NumSharp.Tests/OpenBugs.NDExpr*.cs` (the
  list: `tests.md`).
- Repeated NDArray references deduplicate to one iterator operand; `out=` follows the ufunc rules; `ExecuteExpression`
  (Tier 3C) throws without EXTERNAL_LOOP (a per-element walk would be about 40× slower); `np.evaluate` configures the
  iterator itself.
- NUMPY'S NaN COSTS ONLY WHERE THERE IS ONE (`NDExpr.NaNs.cs`). A float sum or product keeps the second operand's NaN, which the JIT
  has to be made to do: two or three instructions beside each. `NaNsOf` sorts the trees: HIDDEN (the result is a bool or an integer:
  nothing is kept), WATCHED (a float32 / float64 result and two such operations or more: the loop over runs computes with
  `FusedLoopSource.WatchedBody`, compares each vector with itself before storing it, and leaves one with a NaN and the next 31 to
  `VectorBody`), KEPT (the rest). A node that can make a NUMBER from a NaN's sign or payload (signbit, copysign, a call) must have
  `ShowsTheBitsOfANaN`, which is the default: a new node that doesn't overrides it, and is added to `NDEvaluateNaNTests`.
- On a host where .NET uses 512-bit vectors by itself (Ice Lake and later, Zen 4 and 5) a formula with a bool operand or result has
  a vector body like any other (`FusedBoolLanesAvailable`; element by element until 2026-12); only the mixed-width plan and float16
  need 256 bits. `DOTNET_PreferredVectorBitWidth=512` reproduces such a host on any processor with AVX-512.
- The fused kernel vectorizes under one of three plans (`NDExpr.Vector.cs`, `NDExprVectorPlan.TryPlan`): UNIFORM (one
  non-bool dtype W; a Boolean node rides as a `Vector<W>` lane mask), MIXED-WIDTH (no Boolean node; half-lane dtypes
  widen exactly into the root's lane; 256-bit AVX2) and SAME-WIDTH (every non-bool dtype of one element size: each node
  computes at its own dtype, a mask crosses dtypes by reinterpretation — `Where(int64 >= 0, float64, 0)`). None of them has a
  value edge between two dtypes of one size (int64 → float64 rounds): such a tree is divided by the way of its nodes, as one
  with a function without a vector body is (above). An element kernel's `Where` BRANCHES (a random mask mispredicts half the
  time: 0.46× the unfused np.where), which is why a selection is a vector's or the engine's whenever it may be. Every same-width rule
  reduces to the uniform one when the node's dtype is W, so uniform kernels are emitted unchanged. Gate:
  `NDEvaluateVectorTests` (vector == scalar byte for byte, the plan verdicts).
- Result layout is NumPy's. A fresh elementwise result of the caller's `order='K'` (the default) lies as the last of
  NumPy's statements leaves it (see "How the results lie in memory"); `'A'` is F only when every input is strictly F, `'C'` /
  `'F'` force. A streamed reduction finishes in NumPy's reduce layout (`StreamedArray.Reduced`: the order of the reduced array
  with the axis removed, or kept at extent 1 at its memory position — `np.sum(t, axis=0, keepdims=True)` of a (3,4,2)
  transpose has strides (32,8,32); C for `ArgMax` / `ArgMin`).
- Trivially iterable calls skip NDIter (`DefaultEngine.Evaluate.Trivial.cs`, a port of NumPy's
  `try_trivial_single_output_loop`): identical dims on every non-0-d operand, each 1-D (any stride) or contiguous in one
  shared C/F order, no cast / `dtype=` / `where=`, and a provided `out` overlapping an input only exactly → the fused
  kernel runs once, the same call NDIter makes after coalescing (byte-identical). Everything else declines (never
  throws) to the NDIter pass. Hooks `NDExpr.DisableTrivialLoop` / `TrivialLoopRuns`; gate `NDEvaluateTrivialLoopTests`.
- float32 / float64 `FMax` / `FMin` nodes are STATEMENTS, not fused (`NDExpr.Statements.cs`, `NDExprProgram.StatementPlan`,
  `DefaultEngine.Evaluate.StatementPlan.cs`; a delegate's value that NumPy computes once is one too). NumPy's answer to a ±0 tie or a NaN pair depends on the element's place in its
  inner-loop calls (`comparison.md`), which no fused kernel has. So each such node runs per call as NumPy's own
  `np.fmax` / `np.fmin` over its children. A leaf is passed as it is, a literal as a Python scalar, and a computed subtree
  is evaluated over exactly the inputs it reads into the fresh array NumPy's ufunc would allocate (its K-order layout).
  The node's NEP 50 dtype rides as `dtype=`, so a 0-d array stays strong. Nested nodes run inner first. A result
  read further on is relaid out to NumPy's ufunc output layout (`Shape.NpyIterOutputShape`): its layout decides a
  later statement's calls and a reduction's order. The remainder (the tree over the inputs it reads and the results)
  is an ordinary cached program. When the expression IS one fmax / fmin, its call takes `out=` / `where=` itself
  (NumPy's masked or out= call has its own positions), unless `dtype=`, an explicit `order=` or a non-default `casting=`
  shapes the result; a plain root result with the layout the fused path would allocate is returned as it is.
  Constant-only fmax nodes and one over a literal expression stay fused. Gate:
  `Math/np.fmax.NumPyPositions.Test.cs` (`Evaluate_FollowsTheUnfusedCalls`).

## Programs, parameters and the cache

- Compiled once per STRUCTURE, not per call (`NDExprProgram` + `NDExprProgramCache`): binding, the NEP 50 typing pass,
  the vector plan and the kernel lookup run once per (tree structure, input dtype signature, 0-d mask) and are cached
  twice: on the root instance (a hoisted or `Compile()`d tree: zero walks) and in a process-wide structural cache keyed
  by a 64-bit order-sensitive structural hash and VERIFIED node by node against the cached bound tree before use (a
  hash-only hit would run the wrong kernel; one entry per hash; a 4096-entry cap with a wholesale clear when full, which
  takes the expressions' kernels along: `_fusedLoopCache`, apart from the ufuncs' `_innerLoopCache`, and cleared by itself at
  twice the cap when raw kernels fill it; what a program, a handle or a caller holds lives on). So the natural spelling `np.evaluate((NDExpr)a * b + c)` rebuilt inside a loop is
  cheap, and the library's consumers (`np.sinc`, the windows, `trapezoid`, `gradient`) spell their trees inline.
- A 0-d input is a hoisted PARAMETER, not a stride-0 operand (`NDExpr.Params.cs`): its single element is copied into the
  kernel's aux block once per call and loaded into a local by the kernel prologue (the scalar, or its broadcast vector /
  lane mask in the SIMD body), so it costs nothing per element and keeps one kernel per structure (`np.hanning(M)` over
  many M compiles no new kernel). Typing is unchanged (a 0-d array is strong: `int32 * 0-d int64 → int64`, where a C#
  literal is weak). The value is read before the pass (a parameter aliasing `out` keeps its original value, as NumPy's
  COPY_IF_OVERLAP gives it). When every input is 0-d nothing is hoisted (a 0-d result, the iterator path). The mask is
  part of the program identity and re-validated per call, as the dtypes are (`NDExprProgram.Matches`: `ndarray.resize` of a
  0-d array and `ReplaceData` with another dtype re-resolve a tree; a `Compile()`d handle refuses with a clear message); a
  dtype-pinned positional `Compile(types)` handle knows no shapes and streams
  everything. A program over a call's whole input list can hold a parameter it does not read (an `Average`'s values and
  weights trees are two programs over the same inputs): its prologue builds no vector for it, since the vector plan
  vets only the dtypes the tree reads.
- A kept tree or handle outlives the check its arrays had at capture, so every evaluation looks at its operands, `out=` and
  `where=` once (`DefaultEngine.ThrowIfDisposed`, `ObjectDisposedException` naming the one): a disposed array's buffer belongs
  to the next array of its size. The mixed operators (`x + array`) capture through the checked conversion; `NDExpr.Arr` does
  not check, and the evaluation does. A handle evaluates with np.evaluate's own defaults (`NDEvaluateOptions.OfHandle`), never
  with `default`, which is for internal evaluations. Gates: `NDEvaluateLifetimeTests`, `OpenBugs.NDExpr.Lifetime.cs`.
- Every leaf is an input numbered at its FIRST VISIT, whether it embeds an array, names a position of the operand list or is
  a C# string (`NDExprOperandScratch`; `NDExprBindContext.Numbering` binds a positional tree so). So `Input(2) * Input(0)` is
  the program of `a * b`, an operand that no leaf names is no input (no shape, no dtype), and a string stands in a positional
  tree. `GetProgram(operands, out inputs)` returns the input list; evaluate over THAT list, never over `operands`: they are
  the same array only when the leaves name the operands in order (`NDExprInputSources` picks otherwise). Sub-programs over a
  program's whole input list (`NDExprProgram.Build(tree, InputTypes, IsParam)`) keep its numbers.
- An expression of literals alone is NumPy's 0-d result (`np.add(2, 3)`): it is compiled for one bool that it does not read and
  evaluated over an empty input list (`NDExprProgram.ReadsNothing`, `EvaluateLiterals`).
- One binding style per tree: embedded arrays beside an operand list, and `Input(i)` leaves without one, both raise
  `ArgumentException`; the root knows whether it holds a positional leaf (`NDExprContent.Input`).
- Gates: `NDEvaluateInputTests`; the oracle replays the evaluate corpus and the string oracle's `evaltext` section a second
  time over positional operands in reverse order behind an unread one (`OpRegistry.EvaluatesPositionally`).
- A LITERAL IS AN INPUT OF THE EVALUATION (`NDExpr.Literals.cs`): the hash walk numbers the distinct values, the main build
  binds each literal to its number (`NDExprBindContext.LiteralNumbers`, given by `ResolveSlow` / `ProgramFor` alone), the
  kernel reads it behind the 0-d parameters in the aux block (`NDExprProgram.Literals`, `AuxSlots`, `PackParams`), and
  `EvaluateForCaller` or the handle publishes the values (`NDExprSupply`). One program and one kernel serve every value.
  - Compiled in, and so part of the structure by its bits: 0, 1, -1, 2, 0.5, a bool, a NaN, an exponent that rounds to one of
    these in float32, an integer that divides or shifts (`BinaryNode.IsOfTheFormula`: a known divisor is 2 to 6 times faster),
    what comes after 256 distinct ones, and every literal of a raw compile (`Compile(types, dtype, key)`, `CompileNumPy`).
  - A bound literal holds a STAND-IN of its class (`NDExprNumber.Representative`), never the value of the evaluation that built
    it. A compile may use only what a class has in common: the kind, the C# type and `RangeClass` (which integer dtypes hold it,
    and whether it is a limit). A node whose kernel depends on the class writes it into the key (`ConstNode.WriteRange`: a
    comparison, a clip, an integer power). A node that needs the value itself must keep the literal in the formula.
  - A part of an expression (a statement operand, a remainder, a derived program) brings nothing: its literals have the whole's
    numbers. `GetProgram(operands, out inputs)` is for those and throws for a tree with unbound literals; a caller that starts an
    evaluation takes the overload with `out supply` and publishes it.
  - A new route that runs a program's kernel packs `AuxSlots` slots, not `ParamCount`.
- A literal that is compiled in is keyed by its BITS (`NDExprNumber.ToKey`): .NET's text does not tell every two apart (every
  NaN prints alike, the .NET 10 runtime prints 2^-25 and the double below it alike, and an unqualified `ToString` prints
  `Complex(1.5, 2)` and `Complex(1, 5.2)` both as `1,5,2` under a comma decimal separator), and a collision runs another
  literal's kernel, a silent wrong result. Never put culture- or runtime-formatted numbers into a kernel cache key.
- A literal alone has the dtype of its C# type, as in the statement (`NDExprTypeInfo.Own`; two of them promote like two 0-d
  arrays, `PromoteUfunc`), so `Sqrt(0.5f) * f4` is float32; np.where, np.clip's bounds and np.select take Python's int64 and
  float64 (`PromoteMixed`), as their functions do. An int past int64 beside another int is NumPy's OverflowError (the library's
  own functions compute it).
- `expr.Compile()` / `expr.Compile(params NPTypeCode[] inputTypes)` → `CompiledExpression`, the explicit handle
  (numexpr's `NumExpr(expr)`): eager JIT, `Evaluate(out, where, dtype, casting, order)` for embedded arrays, the same behind an
  operand list for positional trees (np.evaluate's keywords, defaults and refusals: a keyword added there is added here,
  `NDEvaluateHandleTests`), `IsPositional`/`IsReduction`/`InputTypes`/`ResultType`. A positional handle PINS its dtype signature (a
  `TypeError` naming both signatures on a mismatch, never a silent recompile). It is not the Tier-3C
  `Compile(inputTypes, outputType, cacheKey)`, which emits a raw kernel computed at one dtype.
- The inputs' broadcast is one N-ary single-allocation pass (`BroadcastInputDims`); `out=` and `where=` join through
  `ResolveUfuncIterationShape`. Once it has failed, and only then, the statements are gone through in NumPy's order, once and
  over the whole expression (`DefaultEngine.Evaluate.Shapes.cs`: `EvaluateForCaller`, `StatementsOf`, `ThrowWhatComesFirst`; the
  parts of a divided evaluation do not run in that order), because NumPy names the operands of the first one that fails: `a*b + c` over (2,3) (2,3) (4,) says `… shapes (2,3) (4,) `. A number and a 0-d array are `()`, `out=` and `where=`
  stand at the end of the LAST statement's list, np.clip leaves out a bound it was not given, np.select has
  np.broadcast_arrays' text (`NDExpr.Misfit`). A dtype refusal comes first whatever its place in the order: a program is typed
  before a shape is read. Gates: `NDEvaluateRefusalTests`, block C19.
- `Call` nodes run the method itself where the delegate would run nothing else: a static method, and the method of a lambda,
  a closure or an instance (`call`, so the JIT can inline it). A `MethodInfo` with a target is a `callvirt`. A delegate with
  several handlers, one from `Expression.Compile()`, a DynamicMethod or one bound to its method's first argument goes through
  `Invoke` and is typed by it, the signature its callers see. The kernel names the method (a generic method's type arguments
  included: `F<int>` and `F<long>` are two kernels).
- THE OBJECTS A CALL NEEDS ARE INPUTS OF THE EVALUATION (`NDExpr.Callees.cs`): binding numbers the distinct ones as it numbers
  the arrays, `GetProgram` hands them out beside the inputs, `NDExprSupply.Enter` publishes them for the thread while the
  engine runs, and a kernel's prologue loads each into a local. So the closures of one lambda share a program and a kernel,
  nothing global refers to a closure, and whatever stores a tree for later (a plan, a handle, a divided evaluation) must bring
  the objects too. A path that runs a kernel without an evaluation wraps it (`NDExprCalleeLoop.Over`).
- `np.vectorize` over a function of several outputs evaluates one `Call` whose first output is the expression's value; the
  others go into the call's own arrays in the order in which the elements are visited (`InMemoryOrderOf`), so the function
  runs once per element.
- Gates: `NDEvaluateProgramTests`, `NDEvaluateParamTests`, `NDEvaluateLiteralTests` (every value against its statement, random
  trees against themselves with the literals compiled in, exact kernel counts; corpus block C20), `NDExprCalleeTests`, `np.vectorize.Test.cs`, the `evaluate.jsonl`
  tier (its `pp_scalar_*` / `scalar_0d` layouts drive the parameter path bit-exact), `windows.jsonl`.
- `evaluate.jsonl` is as large as a corpus file may be (48 MB). New blocks go into `evaluate_statements.jsonl`
  (`gen_evaluate_statements`), which has the same grammar (`_ev_eval` in Python, `OpRegistry.Evaluate.cs` in C#) and is replayed in
  the same ways: with embedded and with positional operands, with every repeated part evaluated first, with every node on the
  way that is best for it, and element by element.
