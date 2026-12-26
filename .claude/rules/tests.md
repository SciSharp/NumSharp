---
paths:
  - "test/**"
---

# Tests

Test categories and the filter commands are in the root CLAUDE.md; the oracle has its own rule (`oracle.md`).

## Keeping the suite fast

NumSharp.Tests runs in parallel, one test per worker (`Utilities/TestParallelization.cs`:
`[assembly: Parallelize(Workers = 0, Scope = ExecutionScope.MethodLevel)]`), then every `[DoNotParallelize]` test alone;
`-- MSTest.Parallelize.Workers=1` on the `dotnet test` line runs it serially. The other test projects (Oracle, Interop,
Analyzer) run serially.
- A test that touches process-wide state carries `[DoNotParallelize]` (the full list and the reasons are on
  `TestParallelization`): process-wide counters (pool takes/returns, `GC.CollectionCount`, kernel/program cache sizes),
  forced collections (one suspends every worker), `OpenBlasEngine.Enable`/`Disable` (`TensorEngine.Blas`), environment
  variables, `Console.SetOut`, `np.multithreading`, `np.ma.masked_print_option`, a non-`[ThreadStatic]` engine hook
  (`ComparisonRun.Disabled`, `DefaultEngine.CastLoopBlockElements`, `DirectILKernelGenerator.ClipStreamingOverride`), the
  GLOBAL `np.random` when the test expects its stream (seed a private `np.random.RandomState(seed)` instead: the same
  stream, nothing to opt out of), a wall-clock assertion (measure the FASTEST of several batches), and a race test
  calibrated to own the cores. Method level means a sibling test of the SAME class runs concurrently too.
- A new engine test hook is `[ThreadStatic]`. A bool or counter starts false/0 on every thread, but a `[ThreadStatic]`
  field's initializer runs on ONE thread only, so a hook with another default needs a separate override field.
- A raw pointer (`.Address`) does not root its array: keep the array alive (`GC.KeepAlive`) past the pointer's last read.
- Host settings: `NumSharp.Tests.runsettings` (through `RunSettingsFilePath`) batches results (`BatchSize` 1000; at
  VSTest's default 10 the host serializes every in-progress test on every start and result under a lock), and the csproj
  runs the server GC with 8 heaps. The parallel phase is CPU-bound; its queue follows the compiler's class order
  (namespaces reverse-alphabetical, so `Backends` comes last). Other load on the machine moves a run by seconds, so
  compare interleaved runs; a TRX (`--logger trx`) has each test's start and end, which separates the phases.
- Never force a FULL GC per measurement: a forced full collection marks the whole live heap, which in a full run is mostly
  MSTest's per-test bookkeeping, so a GC-drain loop that is instant alone costs a minute in the suite and grows with every
  test. Tests that read process-global counters use `test/NumSharp.Tests/Utilities/GcQuiescence.cs` (linked into the
  Oracle): `CollectYoung()` for per-window hygiene; `OpenWindow()`/`Undisturbed()` to prove no collection touched the
  window (including a background GC, whose `CollectionCount` moves at its START but whose finalizers run at its END);
  `CollectFull()` once per test at most. Lifetime tests asserting what a collection does to objects they just built use
  `CollectSince(epoch)` ("still reachable": young is exact while no collection ran since the epoch, full otherwise) and
  `WaitCollected(weakRef)` ("now collectable": young first, full as the fallback). A class whose counter windows need a
  clean backlog drains FULL once in `[ClassInitialize]` and young per test. Temp directories holding memmaps go through
  `MappedFileCleanup.DeleteDirectory`.
- Concurrent-collection storms have two budgets (`test/NumSharp.Tests/Collections/StressBudget.cs`): each call site spells
  `StressBudget.Pick(full: <authored>, ci: <per-push>)`. Per-push runs the CI budget; `NUMSHARP_TEST_STRESS=full` restores
  the authored workload, and the nightly `collections-stress` job in `fuzz-soak.yml` runs it. A wall-clock storm gets a
  short per-push window only after calibration: re-introduce the defect it pins and confirm every per-push run still
  fails, pinned to 4 CPUs and unpinned. Size a per-push LIVE SET under the large-object threshold (every interior removal
  copies the whole generation; past 4,096 entries the compact dictionary's index is ≥ 128 KB, so each copy is a gen-2
  collection). A budget shrink is calibrated like a window, at the old and new budget, pinned and unpinned. Traps: a
  MUTATED run is faster than a clean one (a reader that sees the violation throws and leaves, so its writers finish
  sooner: time only clean same-build A/Bs), and shrinking the op count can silently drop a cadence-gated operation
  (FullSurfaceChaos' mid-storm `Clear`: budget the cadence masks with the ops).
- Hot product paths use `[GeneratedRegex]`, never the static `Regex.Match/Split/Replace`: on .NET 8 the static helpers
  share a 15-entry cache whose eviction thrashes once it is full of stale entries (every string slice `nd["1:3"]` would
  re-parse its pattern). Idle polls in stress tests call `Thread.Yield()`, not `Thread.SpinWait`: on .NET 8 a `SpinWait`
  loop is an FCALL the GC cannot suspend, so blocking collections stall.
- A strided view is not a scalar-path probe: the unary kernels gather strided inputs into the vector kernel, so
  "contiguous vs `::2`" compares the vector kernel with itself. Compare against the scalar entry point
  (`NDFloatMath.X(float)`) directly, and confirm with a planted scalar-only and vector-only slip that each assertion can
  fail.
- Oracle coverage gates read `CorpusSurvey`; replays stream `FuzzCorpus.Open`. Never re-parse the whole corpus into
  `FuzzCorpus.Case` objects for a coverage question (op keys, layouts, dtypes, params, outcome kinds): `CorpusSurvey.Files`
  is a header-only scan built once per process (extend `SurveyCase` and its fidelity test if a gate needs a new field). A
  replay that visits each case once enumerates `FuzzCorpus.Open(file)` (count up front, one parsed case alive at a time):
  a materialized whole-tier `List<Case>` is promoted through the GC generations, which costs more than the parse.
- Test hosts run with `TieredPGO=false` (a short JIT-bound run never pays back PGO's instrumented tier; set in the three
  test csprojs), so what only the profiled tier gets wrong never shows in them: run a new dispatch some thousand times in a
  probe of its own, with the default settings and with `DOTNET_TieredCompilation=0`. They opt out of EcoQoS: `TestHostQualityOfService` (a `[ModuleInitializer]`, Windows-only) disables
  execution-speed power throttling, because Windows parks a windowless `testhost` on a hybrid CPU's E-cores. A/B
  single-threaded suites pinned to the P-cores (affinity `0xFFFF` on the dev box); unpinned runs mix two populations.
- A test that can never return must FAIL, not hang. NumPy's rejection samplers never accept a draw at some values their
  checks reject (`logseries` at `p = 1`; `zipf` at `a <= 1` or NaN), so a regressed check hangs instead of failing, and a
  local `dotnet test` has no timeout (CI's test steps have `timeout-minutes`). Oracle replays have the per-case
  `CaseWatchdog` (`Fuzz/README.md` → Gate semantics), which ends the host with `FailFast`, naming the case, after 2 min
  (`NUMSHARP_ORACLE_CASE_TIMEOUT_SECONDS`; 0 disables); unit tests that drive those bounds use `[Timeout]` or an explicit
  deadline thread. Give any new test that feeds a sampler its rejected boundary the same guard. Diagnose a hung testhost
  with `dotnet-dump collect -p <pid>`, then `analyze` with `clrthreads` (the Cooperative thread is the spinner),
  `setthread <n>` + `clrstack`, and `dso` → `dumpobj` on the `FuzzCorpus+Case` for its `Id`. A zombie testhost also locks
  its build output (`bin/Debug`): build Release until it is gone.
- Two shell traps: a quoted `--filter` passed from Git Bash through `cmd //c` reaches dotnet with literal quotes (read it
  from a file in the `.cmd` script); `start /b /wait X.cmd` from Git Bash runs X under `cmd /K` (wrap it in `cmd /c`).

## Memory-safety gates: fenced memory and guard pages

A kernel that READS past its operand gives right values (the extra bytes are discarded), and a sentinel margin shows
writes only, so a value test, an oracle case and a sentinel test all pass over such a read until a buffer ends where
mapped memory ends. Two tools make it fail:
- `FencedMemory` (`test/NumSharp.Tests/Utilities/FencedMemory.cs`; Windows, and Linux and macOS with pages of 4 KB, `mmap`;
  Inconclusive elsewhere): native memory with
  an inaccessible page directly below its first byte and directly above its last (the region is reserved whole, only the
  data pages committed). `fence.Place(bytes, atEnd)` gives the address of a block against the low or the high page, and
  `np.frombuffer((IntPtr)p, bytes, dtype)` makes it an array, so the public API runs over it. A violation ends the test
  host ("Test host process crashed") with the stack of the kernel that left its operand. `fence.MakeReadOnly(page, pages)`
  shows a write of the value that is there already, which no comparison can (`where=` must not touch an element it leaves out).
- `NUMSHARP_DEBUG_GUARD_PAGES=1` (the pool's diagnostic mode): every pooled buffer ends at an inaccessible page (none
  below). Run a class, the unit suite or the oracle replay with it after writing pointer code:
  `NUMSHARP_DEBUG_GUARD_PAGES=1 dotnet test --no-build -c Release --framework net10.0 --filter "TestCategory!=OpenBugs&TestCategory!=HighMemory"`.
  The tests that count pool takes and returns fail in this mode, because it bypasses the pool (in `NumSharp.Tests`:
  `NoOperationDefersItsBufferRelease`, `EightThreads_MixedOps_ZeroErrors_ZeroStrandSlope`, `ScopedSurface_ZeroStrandsPerCall`,
  `TupleCarrier_Polydiv_ZeroStrands`, `Views_AllocateNoElementData`; in the oracle project the `…LeaveNoUndisposedIntermediates` gates and
  `OperatorNot_ReclaimsUntypedMakeGenericWrapper`); a CRASH is the finding. The whole unit suite and the whole oracle
  replay run under guard pages without a crash.
- Rules:
  - A stride kernel is visible only on a view that ENDS at its buffer's last element: `a[::2]` of an even-length buffer
    leaves one element behind the view, which absorbs a one-element over-read. Test `a[1::2]`, `a[2::3]` and the
    reversed forms that start at the last element too.
  - A vector load of N elements reads N elements: a deinterleave of two loads covers one element more than the group
    needs; a gather with a full mask does not.
  - A test whose two sides share a wrong operand proves nothing (an assertion that reads the same wrong mask on both
    sides passes).
- Trap (.NET 8): the .NET 8 runtime's TIER-0 code boxes a `Half` loaded through a pointer (`object o = *(Half*)p;`, also
  `Half h = *p; return h;` and `Unsafe.ReadUnaligned<Half>(p)` boxed) with a read past its two bytes; a float16 at the end
  of mapped memory ends the process with "Fatal error. Internal CLR error. (0x80131506)" and no useful stack. .NET 10 and
  optimized code (`DOTNET_TieredCompilation=0`) do not. Box a `Half` built from its bits (`UnmanagedStorage.HalfAt`:
  `BitConverter.UInt16BitsToHalf(*(ushort*)p)`). A fenced test hits it only while the getter is still tier-0 code, so it
  shows when the test runs ALONE (never in the full parallel run): run a fenced test by itself on net8.0 too.
- An x64 host is as narrow as the macOS leg (128-bit vectors, no AVX2) with `DOTNET_EnableAVX=0`, and nearly so with
  `DOTNET_EnableAVX2=0`. Run a test with them that says which kernel, plan or number of calls a formula gets. The unit suite
  passes with either but for `Scaling_EveryRoute_GivesTheUfuncBits` (`NDMatrix.Tests.cs`).
- Trap: the depth of a call's stack is measured with a sentinel below it (`OpenBugsNDExprReviewTests.StackBytesWrittenBy`).
  Read the sentinel through the pointer the fill returned, never through a second `stackalloc` of the region: while that goes
  down page by page, a collection on another thread suspends this one, and what the runtime then writes to the stack looks like
  a call that used megabytes (one full run in ten).
- Mutation scripts: a test host that ends in the middle of a run still prints a summary line for the tests that finished
  ("Passed! - Failed: 0, Passed: 1, Total: 1"), so an out-of-bounds mutant can read as a survivor. Compare the summary's
  total with a clean run's, or look for "aborted".

## The OpenBugs category

`[OpenBugs]` tests are known-failing reproductions, excluded from CI; remove the attribute when the bug is fixed.
- The files: `OpenBugs.cs` (general), `OpenBugs.Bitmap.cs`, `OpenBugs.ApiAudit.cs`, `OpenBugs.ILKernelBattle.cs`
  (regression pins only), `OpenBugs.Random.cs`, `OpenBugs.BroadcastReduce.cs` (regression pins only), `OpenBugs.Char.cs`
  (regression pins only; `gen_oracle.char_tier` carves the same combos out of the corpus), `OpenBugs.NpLayer.cs` (the
  np-layer dtype plan's divergences, pinned and deferred, NL1 to NL11: np.copyto into StringDType under `where=`
  converting masked-off source elements, complex np.median without `_median_nancheck`, the flat float32 / float64 np.prod
  in SIMD lane order, 1-D np.polyval's complex zero, np.nested_iters / np.einsum argument order, np.array of a ragged
  jagged C# array, NL7 and NL13 now regression pins (fixed by the woven subclass paths), as is NL8 (which NaN a run of NaNs
  keeps, which was the JIT's choice and another one in a DEBUG build), NL9: np.polyder's term count and its
  missing last product, NL10: np.einsum_path's IndexOutOfRangeException for an ellipsis without its operand, NL11:
  np.isscalar of a Half, a BigInteger and a Type object), `OpenBugs.Reductions.cs` (how a reduction STARTS: flat `cumsum` loses a leading `-0.0`; the managed size-1 `dot`/`inner`
  operands take the opposite of NumPy's scalar branch; complex one-element `prod` skips the `1+0j` identity; `median`
  returns the middle element instead of its `np.mean`; complex `cumprod` multiplies element 0 by `1+0j`; the default
  `einsum`'s zero-filled accumulator for bare products; the N-D size-1 flat `cumprod` returning 0-d; a complex128 short
  run's NaN per part; the plain C-contiguous sum along an outer axis keeping a column's first NaN where NumPy
  keeps the later row's (group 15); raw-bit asserts, because `0.0 == -0.0`; regression pins now: which NaN a flat sum of
  several NaNs keeps (`Backends/Kernels/PairwiseSumNaNTests.cs`), an axis sum in a cast loop whose pinned rows are longer
  than `np.getbufsize()`, and the reversed / broadcast operands' sums and
  means and np.average over a tuple axis, whose tests are in `Math/np.sum.ReversedBroadcast.Test.cs` and
  `Statistics/np.average.TupleAxes.Test.cs`), `OpenBugs.FancyIndex.cs` (fancy indexing against NumPy's
  three `mapping.c` routes: an N-D index array that is not C-contiguous beside a slice / ellipsis / integer is read in
  memory order, and the result LAYOUT: NumPy's transposed MapIter view for an index behind a slice, the index arrays'
  order for a lone index or arrays on every axis, the source's order for the other axes of a non-C source, including
  `Generator.permutation` of a non-C 3-D source), `OpenBugs.EmptyStrides.cs` (a slice keeps its parent's strides on an
  extent-0 axis, and a reshape to an empty shape fills its strides skipping the zero extents, `(3, 0)` → `(8, 8)`; the
  allocation half, all-zero strides for a zero-size array NumPy allocates, is fixed and pinned in
  `View/Shape.ForFreshAllocation.Tests.cs`), `OpenBugs.PolynomialNaN.cs` (the
  polynomial step-table integral kernels keep the wrong NaN per statement: `lagint` float16 overflow, `hermeint` float16
  NaN in `k`, `lagint` float64 `scl=+inf`; raw-bit asserts, win-amd64), `OpenBugs.SortUniqueNaN.cs` (regression pins
  only: the unique family's value routes write NumPy's sort NaN, the positive quiet NaN, for float32 / float64, and
  `np.sort`'s `stable`/`mergesort` keep every NaN's bits), `OpenBugs.Matrix.cs` (the array library below numpy.matrix: a
  fancy assignment into an offset view throws; the result-layout pins — cumprod, round of a broadcast operand, conjugate
  of a transposed strided view, imag of a real F array — are regression tests), `OpenBugs.ErrorParity.cs`
  (regression pins only: the stacking family's empty-list texts, the moveaxis / rollaxis / swapaxes / squeeze AxisError
  texts, moveaxis' length mismatch as NumPy's ValueError), `OpenBugs.NaNOperandOrder.cs`, `OpenBugs.Surface.cs`,
  `OpenBugs.MaSurface.cs`, `OpenBugs.Relayout.cs` (regression pins only: RL01–RL07 are fixed), `OpenBugs.ViewFlags.cs`,
  `OpenBugs.Consumers.cs` (found by upgrading consumers to 0.80.0, deferred: `np.array(string[])` discovers its dtype per
  value, about 10x a sized `<U` request, a same-process wall-clock ratio; SharpCV's: `copy()` of a reversed view gathers element by element, `a[::-1]` 5.8x NumPy's and
  `a[:, ::-1]` / `a[..., ::-1]` a target beyond NumPy, same-process ratios against a contiguous copy; its tuple-axis
  reflection probe `Reductions_TakeATupleOfAxes` is a regression pin since API-parity batch 5). Their third finding, NDW003 on a `double[]` / `int[]` / `string[]` return, is
  `GateAnalyzerTests.ManagedArrayReturns_AreNotGated` in `NumSharp.Tests.Build.Analyzer`.
  `OpenBugs.Consumers.KokoroSharp.cs` holds KokoroSharp's round (desktops and two Android phones, 2026-11-09), deferred:
  `np`'s class constructor takes about 120 ms in a fresh load context (a 30 ms limit on the fastest of three collectible
  contexts, `[DoNotParallelize]`); `np.load_npy` of a file stages it through a fresh 256 KB managed buffer where NumPy
  reads straight into the array (a per-thread allocation count); no workflow runs the suite on Mono
  (`UseMonoRuntime=true`, a scan of `.github/workflows`). Its fourth finding, a memory map of a Fortran-ordered `.npy`
  that `Dispose` never released, is the regression pin `OpenBugs.Mmap_FortranOrder_DisposeReleasesTheFile` in `OpenBugs.cs`.
  `OpenBugs.Consumers.OptunaSharp.cs` holds OptunaSharp's (moving its hand-ported NumPy math onto NumSharp,
  2026-11-11), its first pin a regression test since QB43's fix (2026-11-12, as are `ParityQb_QB43_*` and
  `OpenBugsReductionTests.Median_OfNegativeZeros_IsPositiveZero`): `np.percentile` / `np.nanpercentile` /
  `np.quantile` / `np.nanquantile` at q = 0.5 of `[0.0, -0.0, -0.0, -1.0]` returned `+0.0` where NumPy returns `-0.0`,
  QB43's root cause (the short-window insertion sort
  in `Utilities/QuickSelect.cs` instead of `introselect_`'s dumb_select) seen through the default 'linear' method.
  Disabling the value path's two window sorts turns it green (QB43's argpartition half also needs the index path's).
  Also two costs of `np.sum(axis=-1)` from its TPE sampler (2026-11-12), same-process ratios whose batches alternate
  (`BestOfAlternatingBatches`: timed one route after the other, a slow stretch of the hybrid CPU passed the first
  version with the bug present): 2,400 rows of 10 cost 6.1-7.4 times the same values as 24 rows of 1,000 (NumPy
  3.3-3.5; about 18 ns per row through `ForEach`'s per-row inner-loop calls against NumPy's 8), and `out=` costs
  1.84-2.19 times the fresh call (NumPy 1.02-1.04) because `ReduceIntoOut` computes a fresh result and copies it; that
  one is calibrated for Release only (a Debug build measured 1.05-1.90).
  `OpenBugs.SessionAudit.cs` holds what the 2026-11-19 audit of the month's session transcripts found reported and never
  pinned, each re-checked on journey5 `76d80d36` and asserted with NumPy 2.5.4's printed answers: `np.dot` of an N-D
  array by a vector (NumPy's dotfunc tail, one `?dot` per output; the N-D by 2-D route is exact); the single-kth
  `partition` / `argpartition` tie arrangement (bool / int8 / uint8 / int16 / complex128 run `introselect_` on every
  host; an int32 / int64 / float64 line of 17 comes back sorted from x86-simd-sort, its ties in the AVX2 network's
  order); a non-native byte order dropped by every allocator and `astype`; `StringDType()` ordering's TypeError;
  `np.vectorize` / `np.frompyfunc` over text; `np.array` of a `DateTime[]` / `Guid[]` / `TimeSpan[]`
  (`ArgumentNullException('descr')` instead of the object-array refusal); a fractional `ddof` / `correction`; the
  no-loop text naming a C# int literal `int32` (NumPy's Python int is `int64`); `GetData<T>()` writing through a
  read-only array; the `ToMuliDimArray` name (#428); the README example against its Python twin (#580); the
  missing-backend text denying the managed LU; and `np.array(T[][])`'s `Debug.Assert` on an empty level (fails in
  Debug only). The same audit added `NDDotTests.NaNPriority_ConvolveComplex128PlainLoop_IsNumPysInEveryBuild`
  (complex128 `np.convolve` 'same' with a one-term kernel keeps another NaN in a Debug build and on arm64) and
  `SessionAuditOpenBugsTests` in `NumSharp.Tests.Build.Analyzer` (the gate lets a holder escape inside a tuple or an
  `out` parameter, whose arrays come back disposed; NDW012 on an `out=` call's result; the weave target's Inputs
  without the weaver; no `buildTransitive/` asset for transitive consumers; the interop packages without NDW020).
  `Ndw012OpenBugsTests` in the same project holds the 2026-12-17 NDW012 survey's two: an array a method creates and
  converts out of NDArray (`(double)np.sum(a)`, `(double[])`, `(List<double>)`) is never reported, because the analysis
  follows every conversion as if it were the array itself; and both NDArray texts' titles still say "never disposed,
  returned, stored, or scoped", the claim a91f2e73 took out of the message.
  `OpenBugs.NDExprReview.cs` holds the 2026-11-21 review of `NDExpr` / `np.evaluate` (64,000 random trees against NumPy
  2.5.4 through every internal route, and a read of the binding, typing and host code), each asserted with NumPy's
  printed answers. None is open. Regression pins since their fixes (2026-11-21, and
  2026-12-22 for the kernel's stack frame (it grew with the square of the operands: 90 arrays or a 600-node chain ended the
  process; the pin measures the stack a kernel writes on a 64 MB thread), a reduction's `out=` rule, the integer axis mean,
  a literal node used twice, which was typed once, `NDExpr.Clip`, two steps where np.clip is one three-operand ufunc, an
  operand of a positional list that no leaf names, which joined the broadcast, and a C# string in a positional tree, which
  was refused): a
  0-d operand bound before an array of another dtype with a cast result (`dtype=` / `out=`) gave garbage (the iterator
  was told the parameter's dtype); two instantiations of a generic method passed to `NDExpr.Call` shared a kernel;
  `Input(i)` beside embedded arrays without an operand list read the i-th embedded array; an operand one of
  `Average`'s two programs does not read failed the parameter prologue (`SIMD width 1024 not supported`);
  `Average`'s axis was checked against the first operand's rank; `Min` / `Max` along an empty axis returned their seed
  and `Mean` 0; an axis reduction's `out=` of another rank was broadcast into and its `casting='unsafe'` ignored;
  eleven no-loop nodes raised `NotSupportedException` where the library raises `TypeError`; `NDExpr.Call` refused a
  delegate compiled from an expression tree; `np.real` / `np.imag` of a literal turned strong; and
  `FixedReview_EdgeCases_AreNumPys` holds those fixes' corners.
  `OpenBugs.NDExpr.*.cs` (one partial class, `OpenBugsNDExprTests`) holds the 2026-12-22 review of the same
  engine, one file per finding; each header tells how the neighbourhood was searched and what the fix is. None is open.
  `MissingFeatures` compares the factories with np.*'s functions by reflection.
  A cost pin counts something exact where it can (stack bytes, kernels, buffers, delegate calls) and otherwise times two
  routes in one process (`BestOfAlternatingBatches`), alone. The warning about a forgotten cast (NDW032) is
  `NDExprOpenBugsTests` in `NumSharp.Tests.Build.Analyzer` (its own tests: `EagerOperandTests`). Regression pins since their fixes, a fixed cost held by an exact count (buffers,
  streams) instead of a clock: `Average`'s weights along the axis and its shape errors (the wider coverage:
  `NDEvaluateAverageTests`), `Reductions` (they are NumPy's functions, and stream whatever the operands' layouts are;
  `NDEvaluateReductionTests`) with their whole signature (`NDEvaluateReductionKeywordTests`), `SharedNodes` (a node used twice was processed once per use, so a 25-node
  recurrence ended the process and a factory that reads its argument twice called a delegate twice;
  `NDEvaluateSharedNodeTests`), `KernelSize` (a formula of 7 arrays or 14 nodes ran out of the JIT's 1,024 tracked variables;
  `NDEvaluateLargeTreeTests`), `ScalarOperands` (`Power` and `Clip` ran NumPy's array loop where NumPy runs its scalar-operand
  one; `NDEvaluateStepTests`), a delegate over a 0-d array, `NDExpr.Select` as np.select (`NDEvaluateSelectTests`), the layout of a result through an
  intermediate (`NDEvaluateStatementLayoutTests`), `Lifetime` (a hoisted tree or handle read, and `out=` wrote, a disposed
  array's memory; `NDEvaluateLifetimeTests`), `ErrorParity` (complex operands without a loop, shapes that do not fit, a char
  that rounded to float64; `NDEvaluateRefusalTests`), `RepeatedWork` (a part written twice, a function of a number or of a
  broadcast row was computed for every element of the result, a delegate too; `NDEvaluateRepeatedWorkTests`), `Delegates` (a
  lambda cost ten static calls and was never collected, a multicast delegate lost its handlers, `np.vectorize` ran a function
  once per output; `NDExprCalleeTests`, `np.vectorize.Test.cs`), `Operators` (`exprA == exprB` was the constant false, 188 of
  658 operator forms did not compile, a matrix gave a plain array; `NDExprOperatorTests`, `NDEvaluateMatrixTests`),
  `EngineKernels` and `ScalarTrees` (a function, a dtype edge or a cast without a vector body made the whole tree compute one
  element after another; held by the letters of `NDEvaluateRouteTests.WaysOf`, what computes each part), `ShortRows` (a kernel
  call per row of three made a channel-last image 6 times slower fused; held by the number of calls,
  `NDEvaluateShortRowTests`), `Masks` (`where=` called the kernel once per run of true elements, 12 to 70 times a blend; held by
  the number of calls, `NDEvaluateMaskTests`). A clock pin over the
  engine's own C# loops measures tier-0 code for a process's first 200 ms, however often it warms up in between. A garbage collection on the measuring thread writes deeper than the call, so a stack pin with
  a tight bound takes the smallest of a few measurements.
- The LIFETIME OpenBugs (lost GC anchors) live in the Oracle project, because the bug exists only in optimized code and
  needs the lifetime child process (`oracle.md`): none is open; a new open gap gets a `Lifetime_LT<nn>_*` test beside the
  aggregate `Lifetime_KnownGaps` (and `LifetimeOracleTests.Scaled.cs`'s `LifetimeScaled_KnownGaps`).
- The GitHub-answer pins live in `Issues/<issue>.cs`, beside the passing tests that back the same posted answer (the
  2026-11-08 triage after 0.80.0: each `Issue<n>` class turns one answer into assertions). An answer's "still missing"
  list is an `[OpenBugs(IssueUrl = …)]` pin: #547 and #560 (`np.asscalar` still present, complex64; their missing-name
  lists are regression pins since `np.astype` arrived), #550 (`item(1)` of a 0-d array raises `IndexOutOfRangeException`, not `IndexError`), #592 (`np.genfromtxt`,
  `np.memmap`, `np.rec`).
- Auditing the category: run `TestCategory=OpenBugs&TestCategory!=HighMemory` (`[LargeMemoryTest]` adds the OpenBugs
  category to memory-heavy NON-bug tests) in Release AND Debug on both TFMs; a test that passes in all four has its tag
  removed, its comments rewritten as a regression pin, and a `<summary>` of what it guards. Kept on purpose:
  `T2_All_Contiguous_Is_Much_Slower_Than_NumPy` (a wall-clock limit that fails in a Debug build) and
  `BufferReleaseSweepTests.KnownDeferredReleases_StillDeferring` (the tag is the empty backlog's switch).
- Discovery trap: MSTest's `TestClassAttribute` is NOT inherited, so a class with `[TestMethod]`s and no `[TestClass]` of
  its own is never discovered: no filter runs it, tagged or not, and nothing reports it. Two such classes are
  `[LargeMemoryTest]`-only (`DirectILKernelGenerator_LargeArray_BattleTest`, `Unmanaged/AllocationTests`). Find them by
  reflection over the built `NumSharp.Tests.dll` (types declaring `[TestMethod]` methods without the attribute), not by
  grep.
