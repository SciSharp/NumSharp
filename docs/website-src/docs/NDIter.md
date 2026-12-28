# NDIter - kerneling your NDArray with IL generation

NumPy's `NpyIter` is one of the core schedulers behind ufuncs, reductions, broadcasting, and advanced iteration. It decides which axes to walk, which axes can coalesce, whether operands need buffers, and which pointer/stride window a typed inner loop receives. The iterator is C; many of the specialized loops it feeds are generated from NumPy's `.src` templates.

NumSharp reaches the same boundary with a stack-only `NDIterRef`, heap-allocated unmanaged state, and two kinds of generated kernel: **per-chunk** `NDInnerLoopFunc` kernels driven by the iterator, and **whole-array** `DirectILKernelGenerator` kernels that consume the iterator's post-coalesce shape/strides directly. Those are different contracts and use different caches. This page maps both, together with the managed `np.nditer` wrapper, typed C# extensions, buffering/casting/masking, production call sites, and the known parity gaps.

The implementation claims below were rechecked against the local NumPy source clone, live NumPy 2.4.3 probes, the NumSharp tests, and the current benchmark corpus on 2026-08-28. Read this page end-to-end if you're writing a new `np.*` function, porting a ufunc, or changing iterator scheduling.

## Table of Contents

- [Overview](#overview)
- [Public Iteration Surface](#public-iteration-surface)
  - [Typed iteration - `np.nditer<T>` / `np.nditer_chunks<T>`](#typed-iteration---unboxed-elements-and-span-chunks)
  - [Managed `np.nditer` contract](#managed-npnditer-contract)
- [What NDIter Is](#what-nditer-is)
  - [Subsystem map and evidence](#subsystem-map-and-evidence)
- [Divergences from NumPy](#divergences-from-numpy)
  - [Current known gaps](#current-known-gaps)
- [Iterator State](#iterator-state)
- [Construction](#construction)
- [Coalescing, Reordering, and Flipping](#coalescing-reordering-and-flipping)
- [Memory Overlap and COPY_IF_OVERLAP](#memory-overlap-and-copy_if_overlap)
- [Iteration Mechanics](#iteration-mechanics)
- [Buffering](#buffering)
- [Masked writes](#masked-writes)
- [Buffered Reduction: The Double Loop](#buffered-reduction-the-double-loop)
- [Kernel Integration Layer](#kernel-integration-layer)
  - [Quick reference](#quick-reference)
  - [Decision tree](#decision-tree)
  - [Measured behavior](#measured-behavior)
  - [Cache state - separate families and lifetimes](#cache-state---separate-families-and-lifetimes)
  - [Layer 1 - Canonical Inner-Loop API](#layer-1---canonical-inner-loop-api)
  - [Layer 2 - Struct-Generic Dispatch](#layer-2---struct-generic-dispatch)
  - [Layer 3 - Typed ufunc Dispatch](#layer-3---typed-ufunc-dispatch)
  - [Custom Operations (Tier 3A / 3B / 3C)](#custom-operations-tier-3a--3b--3c)
    - [Tier 3A - Raw IL](#tier-3a---raw-il)
    - [Tier 3B - Templated Inner Loop](#tier-3b---templated-inner-loop)
    - [Tier 3C - Expression DSL](#tier-3c---expression-dsl)
      - [Node catalog](#node-catalog)
      - [Operator overloads](#operator-overloads)
      - [Call - invoke supported .NET numeric methods](#call---invoke-supported-net-numeric-methods)
      - [Type discipline](#type-discipline)
      - [SIMD coverage rules](#simd-coverage-rules)
      - [Caching and auto-keys](#caching-and-auto-keys)
      - [Memory model and lifetime](#memory-model-and-lifetime)
      - [Validation and errors](#validation-and-errors)
      - [Behavioral notes](#behavioral-notes)
      - [Debugging compiled kernels](#debugging-compiled-kernels)
      - [When to use Tier 3C](#when-to-use-tier-3c)
- [Path Detection](#path-detection)
- [Production consumers and legacy surfaces](#production-consumers-and-legacy-surfaces)
- [Fused kernels in production](#fused-kernels-in-production)
  - [General expression fusion - `np.evaluate`](#general-expression-fusion---npevaluate)
  - [Inspecting and differentiating graphs](#inspecting-and-differentiating-graphs)
  - [Measured fused versus unfused performance](#measured-fused-versus-unfused-performance)
  - [Specialized production fusions](#specialized-production-fusions)
- [Worked Examples](#worked-examples)
- [Performance](#performance)
  - [JIT warmup and measurement](#jit-warmup-and-measurement)
  - [Implementation Notes](#implementation-notes)
  - [When Does Each Layer Pay Off?](#when-does-each-layer-pay-off)
  - [Allocations](#allocations)
- [Summary](#summary)

---

## Overview

### What Is An Iterator?

An array is just a pointer plus a shape plus strides. Iterating "through" it means producing, one element (or chunk of elements) at a time, the byte offset into the buffer. For a contiguous row-major 3×4 array this is trivial - walk from 0 to 11 with stride 1. For a transposed view, a sliced view, a broadcasted view, or two arrays with mismatched strides, it is not.

`NDIterRef` takes that tangle and produces a deterministic schedule of pointer advances. A chunk driver can then use the canonical loop - `do { kernel(dataptrs, byteStrides, count); } while (iternext);` - while a whole-array helper can pass the post-coalesce `Shape` plus element-stride arrays to a DirectIL kernel.

### Why Build Our Own?

NumPy's iterator is a large C subsystem split across `nditer_constr.c`, `nditer_api.c`, `nditer_templ.c.src`, and the Python wrapper. NumSharp cannot copy that ABI, but it ports the same scheduling ideas: coalescing, reordering, negative-stride flipping, `ALLOCATE`, `COPY_IF_OVERLAP`, buffered casting, buffered reduction, C/F/A/K ordering, per-operand flags, and `op_axes` reduction encoding.

NumSharp.Core remains managed C#, but the iterator owns explicitly allocated unmanaged state (`NativeMemory.AllocZeroed`/`AlignedAlloc`) because its hot contract is raw pointers. `NDIter.Execution.cs` connects that schedule to chunk kernels and selected DirectIL whole-array helpers; it is not the only consumer of the iterator.

---

## Public Iteration Surface

`NDIterRef` is the kernel-author engine - the rest of this page is about it. Most application code never constructs one directly. The public, user-facing ways to walk an array are:

| You want | Use | Notes |
|----------|-----|-------|
| Every element of one array, C-order | `foreach (var x in ndarray)` or `ndarray.GetAtIndex(i)` | Resolves slices, strides, offset, and stride-0 broadcast; no intermediate copy. |
| Every element **unboxed / by reference** | `foreach (ref T x in np.nditer<T>(a))` | The fast path. See [Typed iteration](#typed-iteration---unboxed-elements-and-span-chunks). |
| A **`Span<T>` per inner loop**, to vectorize | `foreach (Span<T> c in np.nditer_chunks<T>(a))` | Hands the chunk straight to `TensorPrimitives` / `Vector<T>`. A contiguous array is one chunk. |
| NumPy's `nditer` object, with its full flag surface | `using var it = np.nditer(a, flags: …)` | `multi_index`, `external_loop`, `buffered`, `op_axes`, `itviews`, `copy()`, … - the parity surface. |
| Nested loops over disjoint axis groups | `var levels = np.nested_iters(a, axes)` | Returns linked `NDIterator` objects; advancing an outer level re-bases and resets its child. |
| `(index, value)` pairs in logical C-order | `foreach (var (idx, v) in np.ndenumerate(a))` | `np.ndenumerate<T>(a)` yields unboxed `T`. |
| Just the index space of a shape | `foreach (var idx in np.ndindex(3, 2))` | Pure odometer; no operands. |
| Each operand of a broadcast, flattened | `np.broadcast(a, b, …).iters[i]` - a `NDFlatIterator` | One flat C-order stream per operand, each stretched to the broadcast shape (e.g. `np.broadcast([1,2,3], [[10],[20]]).iters[0]` yields `1,2,3,1,2,3`). |
| The broadcast itself, as tuples | `foreach (object[] vals in np.broadcast(a, b, …))` | NumPy's `np.broadcast` object: one per-operand value tuple per step, with a live `.index` cursor, `.numiter`, `.size`, and `.reset()`. |

All of these use the same `Shape`/stride semantics, but they do **not** all use the same iterator implementation:

- `np.nditer`, `np.nditer<T>`, `np.nditer_chunks<T>`, and `np.nested_iters` are driven by `NDIterRef`.
- `np.ndindex` is a pure C-order odometer, matching modern NumPy's `itertools.product` implementation rather than routing through `nditer`.
- `np.ndenumerate` is a C-order coordinate walker plus `GetAtIndex`; `np.broadcast` and `NDFlatIterator` similarly use broadcast views plus logical flat access.

That separation is intentional: index-only and boxed convenience APIs should not pay for unmanaged multi-operand iterator state.

Like `NDIterRef`, `np.broadcast(...)` has **no explicit operand-count cap** - NumPy caps the multi-iterator at 64 (`NPY_MAXARGS`); NumSharp sizes per-operand structures dynamically (see [Divergences from NumPy](#divergences-from-numpy)).

### String operands and buffers

`np.nditer` supports `S`, `U` and `StringDType` (`T`) operands with their **full descriptors**, including fixed widths, byte order, NA objects and coercion. Use `op_dtypes: new DType[] { "U8" }` for a text iteration dtype, not an `NPTypeCode.String` entry. Text ↔ text and text ↔ number buffered casts run their descriptor-aware transfer loops.

A `T` operand requires **`refs_ok`**, even when a buffer casts it to another dtype. Each `T` buffer owns an allocator, and fills, flushes and iterator copies duplicate strings rather than copying raw cells. Operand views use the allocator of the memory they actually reference. Dispose the iterator to flush pending writes and release those allocators. The unmanaged CLR `ref T` / `Span<T>` iteration extensions are not a `ref string` interface.

The buffering used by these routes follows NumPy's core/outer schedule, including buffered reductions, `grow_inner`, buffer reuse and masked write-back. See [Iterating text](iterating-and-enumerating.md#iterating-text) for an application example and [StringDType iteration](fundamentals/strings-and-bytes.md#iterating-with-npnditer) for casts and write-back.

### Typed iteration - unboxed elements and Span chunks

A NumSharp extension with no NumPy counterpart: Python has no unboxed generics, so `np.nditer`'s `it[0]` must hand back an array object. NumSharp's can hand back a **reference**.

```csharp
// element-wise, by reference - reads and writes go straight to the array
foreach (ref double x in np.nditer<double>(a, writeable: true))
    x *= 2;

// chunk-wise - one Span per inner loop, ready to vectorize
foreach (Span<double> c in np.nditer_chunks<double>(a, writeable: true))
    TensorPrimitives.Multiply(c, 2.0, c);
```

Both build an unbuffered, single-operand `EXTERNAL_LOOP` `NDIterRef`, so contiguous, F-order, transposed, reversed, broadcast, 0-d, and empty schedules come from the same engine. `np.nditer<T>` can consume any inner stride. `np.nditer_chunks<T>` is narrower: a `Span<T>` can describe only a unit-stride inner loop, so stepped inner axes are rejected before iteration.

The performance reason for these extensions is structural rather than a fixed multiplier: they remove the per-element `NDArray` alias view and boxing. For current numbers use the canonical [NDIter benchmark report](https://scisharp.github.io/NumSharp/docs/reports/nditer_results.html), not an isolated timing embedded in this page.

**Rules of the road:**

- **The dtype must match exactly.** A `ref` cannot convert, so `np.nditer<double>` over an `int32` array **throws** rather than reinterpreting the bytes. Cast first with `astype`.
- **Order is `'K'` (memory order)**, matching `np.nditer` exactly - on a reversed view `a[:, ::-1]` of `arange(6).reshape(2,3)` both libraries yield `0 1 2 3 4 5`, and both yield `2 1 0 5 4 3` under `order: 'C'`. `'K'` is also what lets reversed / F-contiguous / transposed views coalesce into a single chunk. Pass `order: 'C'` for the logical order `np.ndenumerate` uses.
- **The returned type is always mutable.** `writeable: true` asks the iterator to validate/open the operand as `READWRITE`, and it correctly rejects a broadcast view. It is **not** a C# read-only guarantee: both overloads still return `ref T` / `Span<T>` when `writeable` is false, and assigning through either currently mutates the array. Treat `writeable: false` as a caller contract, not enforcement; never assign through that reference (especially for stride-0 broadcast views).
- **`nditer_chunks<T>` needs a unit-stride inner loop.** A `Span<T>` is contiguous by definition, so a stepped view such as `a[":, ::2"]` is rejected up front - at `GetEnumerator`, never mid-loop. Use `np.nditer<T>`, which handles any stride, or iterate a `.copy()`.
- **An empty array iterates zero times**, where `np.nditer` raises `Iteration of zero-sized operands is not enabled` unless given NumPy's `zerosize_ok`. Deliberate: forcing `if (a.size > 0)` around every `foreach` is not how C# collections behave.
- **Re-enumeration restarts.** The value returned by `np.nditer<T>(…)` holds no unmanaged state; each `foreach` builds a fresh iterator. This is deliberately unlike the class-based `np.nditer`, which is its own iterator (NumPy's `iter(x) is x`) and therefore *resumes*.
- **Disposal is automatic under `foreach`** - C# disposes a `ref struct` enumerator through the same pattern that drives it, and that is what frees the iterator state. If you drive `MoveNext()` by hand, dispose it yourself.

Being `ref struct`s, the enumerators cannot escape to a field, a lambda or an `async` frame - the compiler enforces the lifetime the `ref`/`Span` needs. For fusing several operations into one pass instead of walking elements yourself, see [Tier 3C - Expression DSL](#tier-3c---expression-dsl) and `np.evaluate`.

### Managed `np.nditer` contract

The class returned by the non-generic `np.nditer(...)` overloads is `np.NDIterator`. It owns a detached `NDIterState*`, re-borrows a non-owning `NDIterRef` for each call, and must be closed or disposed. Prefer `using`; disposal flushes a pending buffer window, resolves `COPY_IF_OVERLAP`/`UPDATEIFCOPY` write-backs, and frees state.

| Behavior | NumSharp contract |
|----------|-------------------|
| Enumeration result | Always `NDArray[]`. A one-operand iterator yields `vals[0]`; NumPy yields a bare 0-d array in that case. |
| Cursor | One shared cursor. A second `foreach` resumes; call `reset()` to rewind. Typed iterators instead create a fresh cursor per enumeration. |
| Current values | 0-d alias views, or 1-d alias views under `external_loop`. Unbuffered aliases keep pointing at the published element; buffered aliases may be overwritten on the next refill. Copy a value you need to retain. |
| Null output operand | Defaults to `writeonly, allocate`; dtype is inferred from the non-null operands when omitted. |
| `copy()` | Copies the iterator at its current cursor and duplicates active buffers; the copy advances independently. |
| `remove_multi_index()` | Clears index tracking, reorders/coalesces, and resets the cursor to the start. |
| `iterrange` | Requires `ranged`; setting `[start,end)` repositions the iterator to `start` and stops at `end`. |
| `itviews` | Exposes the internal post-reorder/coalesce operand views only when unbuffered. See the scalar gap below. |
| delayed buffers | With `delay_bufalloc`, call `reset()` before reading `it[i]` or enumerating the managed wrapper. Kernel entry points on `NDIterRef` auto-materialize delayed buffers, but the managed indexer currently does not. |

`np.nested_iters` links two or more of these managed iterators. Outer levels drop `external_loop`/`buffered`; the innermost keeps them and receives `buffersize`. Each outer advance calls `ResetBasePointers` down the child chain, then rewinds the children. Dispose **every** returned level.

---

## What NDIter Is

The stack-only engine is `NDIterRef`, a `ref partial struct` in `NumSharp.Backends.Iteration`. `NDIter` is a different type: a static compatibility/helper class that owns the production copy/cast core. Keep the names distinct:

| Name | Lifetime and boundary |
|------|-----------------------|
| `np.NDIterator` | Managed public wrapper returned by `np.nditer`; owns detached unmanaged state and has a finalizer safety net. |
| `NDIterRef` | Stack-only low-level scheduler and kernel-author API; owns or borrows `NDIterState*`. |
| `NDIterState` | Blittable unmanaged state and dynamically sized pointer arrays. |
| `NDIter` | Static copy/cast/reduction helpers (`Copy`, `CopyAs`, `TryCopySameType`, legacy state factories). It is not an iterator instance. |
| `NDIterExecution` / `NDIterPathSelector` | Unused legacy scaffolding in `NDIterKernels.cs`; the current bridge uses `NDIterRef.ForEach`/`Execute*` and `DetectExecutionPath` instead. Do not build new code on it. |

The active low-level shape is:

```
NDIterRef (ref partial struct)                ← stack-only handle (5 partial files)
    ├── _state: NDIterState*                  ← heap-allocated unmanaged state
    ├── _operands: NDArray[]                   ← kept alive by GC root
    └── _cachedIterNext: NDIterNextFunc?      ← memoized iterate-advance delegate

NDIterState (unmanaged struct)                ← unmanaged state + dynamic blocks
    ├── Scalars: NDim, NOp, IterSize, IterIndex, ItFlags, ...
    ├── Dim arrays (size = NDim): Shape*, Coords*, Strides*, Perm*
    ├── Op arrays (size = NOp):   DataPtrs*, ResetDataPtrs*, BufStrides*,
    │                              InnerStrides*, BaseOffsets*, OpDTypes*, ...
    └── Reduction arrays:         ReduceOuterStrides*, ReduceOuterPtrs*,
                                  ArrayWritebackPtrs*, CoreSize, CoreOffset, ...
```

The handle is cheap to pass, but construction performs unmanaged allocation: one state object, one dimension-dependent block when `ndim > 0`, and one per-operand block. Buffering may add one aligned block per operand. `Dispose`/`FreeState` must release the matching ownership path.

### The Files

| File | What lives there |
|------|------------------|
| `NDIter.cs` | `NDIterRef` construction/configuration/advance/indexing/lifecycle plus the static `NDIter` copy/cast core (~4,600 lines) |
| `NDIter.State.cs` | `NDIterState`, the two dynamic blocks, accessors, `Advance`, `Reset`, `GotoIterIndex`, `BufferedReduceAdvance` |
| `NDIter.Detach.cs` | Ownership transfer/borrow bridge used by the managed `np.NDIterator` wrapper |
| `NDIter.Execution.cs` | Chunk drivers plus the separate whole-array DirectIL helper family (~970 lines) |
| `NDIter.Execution.Runs.cs` | `ForEachRun` - many short rows handed to an elementwise kernel as a few long runs, results converted on their way out |
| `NDIterFlags.cs` | `NDIterFlags`, `NDIterOpFlags`, `NDIterGlobalFlags`, `NDIterPerOpFlags`, casting/order enums |
| `NDIterCoalescing.cs` | `CoalesceAxes`, `ReorderAxesForCoalescing`, `FlipNegativeStrides` |
| `NDIterCasting.cs` | Safe/same-kind/unsafe cast rules, `ConvertValue`, `FindCommonDtype` |
| `NDIterBufferManager.cs` | Aligned buffer allocation, copy-in/copy-out, `GROWINNER`, `BUF_REUSABLE` |
| `NDIter.Reduce.cs` | `NewReduce` - builds the reduction iterator (stride-ordered `op_axes`, stride-0 output axis) |
| `NDIter.Execution.Custom.cs` | Custom-op tiers: `ExecuteRawIL` (3A), `ExecuteElementWise` (3B), `ExecuteExpression` (3C) |
| `NDIterKernels.cs` | Legacy `INDIterKernel`/`NDIterExecutionPath` experiment; no current production or test call sites |
| `NDMemOverlap.cs` | Diophantine memory-overlap solver for `COPY_IF_OVERLAP` (port of NumPy's `mem_overlap.c`) |
| `NDExpr.cs`, `NDExpr.Typing.cs`, `NDExpr.Evaluate.cs` | Tier 3C / `np.evaluate` expression tree, per-node NEP50 typing, lowering to one pass |
| `NDExpr.Formula.cs` | What an expression prints: the NumPy statement it stands for |
| `NDScalarReductionKernels.cs`, `NDNanReductionKernels.cs` | Half/Complex + NaN-aware scalar (axis=None) reduction kernel structs |
| `NDAxisIter.cs`, `NDAxisIter.State.cs` | Single-axis reduction iterator for `var` / `std` / `cumsum` / `cumprod` |
| `NDLogicalReductionKernels.cs` | `All` / `Any` reduction kernel structs |

### Subsystem map and evidence

These stable area ids are useful when discussing iterator changes. Status labels mean: **operational** = implemented and a representative path was exercised; **partial** = meaningful implementation with a known boundary; **risk** = a reproduced correctness or lifetime hazard.

| Area | Status | Boundary | Primary evidence |
|------|--------|----------|------------------|
| `A1` Public surfaces | operational | `np.nditer`, typed iterators, `np.nested_iters`, plus the independent `ndindex`/`ndenumerate`/`broadcast` conveniences | `APIs/np.nditer*.cs`, `APIs/np.nested_iters.cs`, `Indexing/np.nd*.cs`, `Creation/np.broadcast.cs`; focused iterator run: 670/670 tests |
| `A2` Schedule and state | operational | broadcast shape, `op_axes`, order, permutation, flipping, coalescing, index/range tracking, ownership | `NDIter.cs`, `NDIter.State.cs`, `NDIterCoalescing.cs`, `NDIter.Detach.cs`; battle/parity/state tests |
| `A3` Transfer safety | partial / risk | casting, window buffers, masks, overlap copies, write-back | `NDIterCasting.cs`, `NDIterBufferManager.cs`, `NDMemOverlap.cs`; buffer/overlap/masked-write tests; known gaps below |
| `A4` Kernel execution | operational | per-chunk drivers, struct-generic reductions, custom compiled inner loops, whole-array DirectIL helpers | `NDIter.Execution*.cs`, `DirectILKernelGenerator.InnerLoop.cs`; custom-op/reduction/scan tests |
| `A5` Production consumers | operational | engine routing for elementwise, reductions, selection, fusion, sorting, byteswap, copy/fill/pad | `DefaultEngine.{BinaryOp,CompareOp,UnaryOp,Evaluate,ReductionOp}.cs`, `np.where.cs`, `np.diff.cs`, `NDArray.byteswap.cs`, `np.copyto.cs` |

The focused test run covers construction, ordering, indices, buffering, overlap, masks, custom kernels, public wrappers, reductions, scans, and nested iteration. The separate AuditV2 iterator class intentionally still exposes current gaps; one of its failures (`T1.2`) is a stale reflection check for an old method name-the live 20,005-element buffered probes completed as 20,005 scalar steps and three external-loop windows.

---

## Divergences from NumPy

NumPy's `nditer` has two hard-coded limits that NumSharp drops:

| Limit | NumPy | NumSharp |
|-------|-------|----------|
| `NPY_MAXDIMS` | 64 | no explicit construction cap; practical memory/stack limits remain |
| `NPY_MAXARGS` | 64 | no explicit construction cap; per-operand state is dynamic |

NumPy uses fixed-size workspaces and caps these public dimensions. NumSharp allocates its dimension and operand blocks from the actual `(ndim, nop)`, so construction has no explicit `NPY_MAXDIMS`/`NPY_MAXARGS` check. This is not literally infinite: memory and stack remain practical limits, and selected whole-array helpers still `stackalloc` stride arrays proportional to `ndim`.

Other deliberate differences:

- **Flag bit layout.** NumSharp reserves low bits 0-7 for the compatibility flags (`SourceBroadcast`, `SourceContiguous`, `DestinationContiguous`). NumPy-parity flags (`IDENTPERM`, `HASINDEX`, `REDUCE`, ...) sit at bits 8-15. Transfer flags pack into the top byte at shift 24. Semantics match NumPy; positions do not.
- **Two stride units.** NumPy's axis data is byte-strided. NumSharp keeps source-array axis strides in **elements** (`state.Strides`) and scales them with `SrcElementSizes`; `BufStrides` and the `NDInnerLoopFunc` contract are **bytes**. Whole-array DirectIL helpers receive element strides. Mixing these units is a correctness bug, not a performance detail.
- **No general Python-object dtype.** This does not make `REFS_OK` a no-op: `StringDType` holds references to text storage, requires the flag and uses allocator-aware transfers. Fixed-width text also needs descriptor-sized copies and casts; not every operand can be handled as a numeric CLR lane.
- **Int64 indexing.** Iteration counters are `long`. This matches 64-bit NumPy's `npy_intp`; the difference appears on 32-bit hosts, where NumPy's index type is pointer-sized.
- **NumSharp-only internal flag.** `PARALLEL_SAFE` records a construction-time range-splitting judgment. It is metadata for planned/selected parallel drivers, not automatic parallel execution by `ForEach`.
- **Typed empty iteration.** `np.nditer<T>` and `np.nditer_chunks<T>` treat an empty array as an empty C# collection. The managed parity wrapper follows NumPy and requires `zerosize_ok`.
- **Delayed-buffer execution entry.** `NDIterRef.ForEach`/`ExecuteGeneric`/`ExecuteReducing` auto-materialize `DELAY_BUFALLOC`; NumPy requires an explicit reset. The managed wrapper does not share that guard-see the gap below.

### Current known gaps

These are observed current-state boundaries, not target behavior:

| Surface | NumPy 2.4.x | Current NumSharp | Safe practice |
|---------|-------------|------------------|---------------|
| Scalar `itviews` / `GetIterView(0)` | Returns a 0-d view | Indexes `original.flat[0]` and throws `IndexError` | Use `it[0]`/`value[0]`; do not request `itviews` for 0-d until fixed |
| `enable_external_loop()` after index tracking | Raises `ValueError` | Sets `EXLOOP`, leaving an illegal `HASINDEX`/`HASMULTIINDEX` combination | Choose `external_loop` at construction and never combine it with index flags |
| Managed `delay_bufalloc` read before `reset()` | Raises `ValueError` | `it[i]` can reinterpret source bytes as the requested buffer dtype (garbage) | Always call `reset()` before managed access; low-level kernel entry points auto-ensure |
| Typed `writeable: false` | No NumPy equivalent | Still returns mutable `ref T`/`Span<T>` and writes succeed | Treat it as read-only by convention; set `writeable: true` for intentional writes |
| `np.nested_iters(..., order: 'A')` without `multi_index` | Resolves each axis-group traversal from Any-order rules | Six of 48 probed 3-D axis partitions produced a different value stream; C/F/K matched in that matrix | Prefer explicit `C`, `F`, or `K`, or track `multi_index` when coordinates define the contract |
| `BUFFERED + REDUCE + WRITEMASKED` write-back | Supported for valid masks | Construction succeeds, write-back throws `NotSupportedException` | Use unbuffered masked reduction or separate the mask/reduction pass |
| Low-level `GetInnerLoopSizePtr()` on 0-d | C API callers use the scalar protocol | Direct call addresses `Shape[-1]`; managed/typed/`ForEach` paths guard it | For `NDim == 0`, use `count = 1` and stride `0` |
| `NDExpr.Call` signature dtypes | Python callables are dynamically typed | The parameters and the return value have C# types, one of the 15 dtypes each | An argument is cast to its parameter's dtype: anything but 0 is `true` for a `bool`, a NaN too |

---

## Iterator State

A couple of fields deserve a closer look because every later section refers to them.

### Shape, Coords, Strides

```csharp
public long* Shape;             // [NDim]        - post-coalesce dimension sizes
public long* Coords;            // [NDim]        - current position, 0..Shape[d]
public long* Strides;           // [NOp * NDim]  - element stride per (op, axis)
public sbyte* Perm;             // [NDim]        - Perm[internal] = original_axis
                                //                 negative means axis was flipped
```

After coalescing, `NDim` can shrink. `StridesNDim` captures the stride allocation width so `GetStride(axis, op) = Strides[op * StridesNDim + axis]` still works.

`Perm[internal_axis] = original_axis` records how internal axes relate to the axes the caller passed in. If `FlipNegativeStrides` rewrote an axis, `Perm[d] = -1 - original_axis` encodes the flip. `GetMultiIndex` uses Perm to translate internal coords back into caller-space.

### DataPtrs vs ResetDataPtrs vs BaseOffsets

```csharp
public long* ResetDataPtrs;     // base pointer per operand; start of iteration
public long* BaseOffsets;       // byte accumulator from FlipNegativeStrides
public long* DataPtrs;          // live pointer; moves every Advance()
```

`Reset()` copies `ResetDataPtrs` into `DataPtrs`. When the iterator flips an axis it walks the data pointer to the end-of-axis first (since we'll iterate backwards in original memory, forwards in flipped-coord space) and records the byte delta in `BaseOffsets`. `ResetBasePointers(newPtrs)` lets the caller swap the array out while keeping the iteration schedule: new reset = new base + stored offset.

### Buffering Fields

```csharp
public long  BufferSize;        // elements per operand buffer (default 8192)
public long  BufIterEnd;        // how far into the buffer we're iterating
public long* Buffers;           // aligned-64 buffer pointer per operand (0 = no buffer)
public long* BufStrides;        // inner-loop stride per operand in bytes
                                //   == ElementSizes[op] for buffered operands
```

When buffering is active, an operand's `DataPtrs[op]` points into `Buffers[op]`, not into the original NDArray. The kernel sees a contiguous buffer at the buffer dtype; `NDIterBufferManager` handles the strided copy-in and copy-out.

### Reduction Fields (double-loop)

```csharp
public int  OuterDim;           // which internal axis is the reduce axis
public long CoreSize;           // elements per output slot (inner-loop length)
public long CoreOffset;         // NumPy's coreoffset: iterindex % CoreSize at the last reposition
public long ReduceOuterSize;    // number of output slots in current buffer
public long ReducePos;          // position within outer loop

public long* ReduceOuterStrides;  // stride per op, advances to next output slot
public long* ReduceOuterPtrs;     // saved pointer at start of current output slot
public long* ArrayWritebackPtrs;  // array-space pointer for flushing output buffer
```

These only come into play when the iterator has both `BUFFER` and `REDUCE` flags. They're explained in detail in [Buffered Reduction: The Double Loop](#buffered-reduction-the-double-loop).

---

## Construction

Creating an iterator looks like this:

```csharp
using var iter = NDIterRef.MultiNew(
    nop: 3,
    op: new[] { a, b, @out },
    flags: NDIterGlobalFlags.EXTERNAL_LOOP | NDIterGlobalFlags.BUFFERED,
    order: NPY_ORDER.NPY_KEEPORDER,
    casting: NPY_CASTING.NPY_SAFE_CASTING,
    opFlags: new[] {
        NDIterPerOpFlags.READONLY,
        NDIterPerOpFlags.READONLY,
        NDIterPerOpFlags.WRITEONLY },
    opDtypes: new[] { NPTypeCode.Double, NPTypeCode.Double, NPTypeCode.Double });
```

Behind the scenes:

```
1. Pre-check WRITEMASKED/ARRAYMASK pairing    (state-free validation)
2. Resolve broadcast shape                    (ResolveReturnShape; respects op_axes)
3. If COPY_IF_OVERLAP: solve read/write overlap, replace hazardous writers
   with forced-copy temporaries, register write-back originals
4. Allocate null ALLOCATE/VIRTUAL operands with resolved dtype and shape
5. state.AllocateDimArrays(ndim, nop)         (dimension block + operand block)
6. Set MaskOp from ARRAYMASK flag
7. Find common dtype if COMMON_DTYPE
8. For each operand:
      - SetOpSrcDType (array dtype)
      - SetOpDType (buffer dtype; equals array dtype when not casting)
      - Translate NDIterPerOpFlags → NDIterOpFlags
      - Mark CAST / FORCECOPY / HAS_WRITEBACK as needed
      - Compute strides (respecting op_axes or broadcast)
      - Set data pointer = arr.Address + offset * elemSize
      - Mark SourceBroadcast or validate/mark a stretched WRITE as REDUCE
9. Require BUFFERED when iteration dtype differs; validate casting rule
10. Apply op_axes reduction flags (implicit + REDUCTION_AXIS-encoded axes)
11. Validate WRITEMASKED reduction strides against ARRAYMASK
12. FlipNegativeStrides (K-order only; skipped for C/F/A)
13. Reorder; coalesce only when index tracking and requested order allow it;
    otherwise remove unit axes where safe
14. Set EXLOOP, GROWINNER, HASMULTIINDEX, HASINDEX; initialize flat index
15. Refresh inner-stride and contiguity caches
16. If BUFFERED: allocate/prime a window, or set DELAYBUF
17. If BUFFERED + REDUCE: allocate and configure the legacy double loop
18. If IterSize <= 1: set ONEITERATION
19. Derive PARALLEL_SAFE metadata from reduction/write-overlap state
```

The result is a state machine ready to produce pointers.

### The Flag Families

There are four mostly-disjoint flag enums. A quick reference:

**`NDIterGlobalFlags` - passed at construction, affect the whole iterator.**

| Flag | Meaning |
|------|---------|
| `C_INDEX`, `F_INDEX` | Track a flat index in C or F order |
| `MULTI_INDEX` | Track per-dim coords (needed for `GetMultiIndex`) |
| `EXTERNAL_LOOP` | Caller handles inner dim - iterator returns inner-dim-sized chunks |
| `REFS_OK` | Permit reference-holding dtypes, required for `StringDType` even when the iteration dtype is numeric |
| `COMMON_DTYPE` | Find common dtype across all operands and cast to it |
| `REDUCE_OK` | Allow reduction operands (needed for axis reductions) |
| `BUFFERED` | Enable operand buffering (required with cross-type casting) |
| `GROWINNER` | Make inner loop as large as possible within buffer |
| `DELAY_BUFALLOC` | Defer allocation. Call `reset()` before managed `NDIterator` access; low-level kernel drivers auto-ensure. |
| `DONT_NEGATE_STRIDES` | Suppress `FlipNegativeStrides` |
| `COPY_IF_OVERLAP` | Copy operand if it overlaps another in memory |
| `RANGED` | Iterator covers a sub-range |

**`NDIterPerOpFlags` - passed per operand, affect just that operand.**

| Flag | Meaning |
|------|---------|
| `READONLY`, `WRITEONLY`, `READWRITE` | Direction |
| `COPY`, `UPDATEIFCOPY` | Force copy / update on dealloc |
| `ALLOCATE` | `op[i]` is null - iterator allocates using `opDtypes[i]` |
| `CONTIG` | Require contiguous view (may force buffering) |
| `NO_BROADCAST` | Error if this operand would need to broadcast |
| `WRITEMASKED`, `ARRAYMASK` | Writemask pair for masked writes |
| `VIRTUAL` | Null temporary operand; currently materialized as a real array, matching NumPy's observable behavior |
| `OVERLAP_ASSUME_ELEMENTWISE_PER_OP` | Lets exact same-layout aliases avoid a `COPY_IF_OVERLAP` temporary when elementwise access is guaranteed |

**`NDIterFlags` - internal state, set/cleared during iteration.** (`IDENTPERM`, `NEGPERM`, `HASINDEX`, `BUFFER`, `REDUCE`, `ONEITERATION`, etc.) These flow from construction decisions.

**`NDIterOpFlags` - per-operand internal state.** (`READ`, `WRITE`, `CAST`, `REDUCE`, `VIRTUAL`, `WRITEMASKED`, `BUF_REUSABLE`, `CONTIG`.)

---

## Coalescing, Reordering, and Flipping

The single biggest performance lever the iterator has is **reducing NDim**. A 3-D contiguous array should iterate in one flat loop, not in three nested ones.

### Coalescing Rule

Two adjacent axes `d` and `d+1` can merge if, for **every** operand:

```
stride[op][d] * shape[d] == stride[op][d+1]
```

...or either axis is size 1 with stride 0 (broadcast pass-through). When that holds, the pair is collapsed: the new shape is `shape[d] * shape[d+1]`, the new stride is `stride[op][d]` (the inner one).

A contiguous 2×3×4 float32 array has strides `[12, 4, 1]` in elements. The coalescing check succeeds at both boundaries, and `CoalesceAxes` reduces NDim from 3 to 1 with shape 24 and stride 1. One flat SIMD loop, exactly.

### Reordering

Coalescing only works if adjacent axes are *already* stride-ordered. `ReorderAxesForCoalescing` sorts axes by minimum absolute stride (smallest innermost) when the requested order allows it:

```
C-order:  last axis innermost (no reorder - identity perm)
F-order:  first axis innermost (reverse axes)
K-order:  smallest stride innermost (insertion sort by stride)
A-order:  behaves like K-order
```

For K-order on a non-contiguous broadcast array, stride-based sorting produces the wrong iteration order, so the iterator falls back to C-order. This guard rail lives in the construction logic around `effectiveOrder`.

### Negative-Stride Flipping

`FlipNegativeStrides` only runs under K-order (not C/F/A - those are "forced orders" that preserve logical iteration direction). For each axis where *all* operands have zero or negative strides, the iterator:

1. Negates the stride.
2. Accumulates `(shape[d] - 1) * old_stride * elem_size` into `BaseOffsets[op]`.
3. Marks the axis flipped via `Perm[d] = (sbyte)(-1 - Perm[d])`.

The effect: a reversed slice still iterates contiguous memory in ascending order, which the SIMD kernels can chew on. Later, `GetMultiIndex` decodes the flip so the caller sees original coordinates.

An axis that only some of the operands run backwards stays as it is and does not merge with its neighbours: `np.nditer([b[:, ::-1], b])` goes through the rows of `b` from the first to the last.

### Interaction with MULTI_INDEX and HASINDEX

If `MULTI_INDEX` is set we **reorder but don't coalesce** - coalescing would lose the mapping from internal to original axes. Same for `C_INDEX`/`F_INDEX`, which need original axis structure to compute the flat index.

---

## Memory Overlap and COPY_IF_OVERLAP

When an output operand shares memory with an input - `np.add(a, a, out=a)`, `b[1:] += b[:-1]`, a transposed view written back over its source - a naive iterator can clobber input elements before they're read, producing undefined results. NumPy guards this with `NPY_ITER_COPY_IF_OVERLAP`; NumSharp ports the guard, solver and all.

### The flag's contract

Pass `NDIterGlobalFlags.COPY_IF_OVERLAP` and, for each **write** operand, the constructor checks it against every **read** operand. If they may share memory, the write operand is replaced with a fresh C-order temporary; the kernel writes into the temp, and the temp is copied back over the original when the iterator is disposed. Read operands are never copied - only the writers that would corrupt a reader. This runs in `Initialize` *before* the ALLOCATE step, so an iterator-allocated output can never be made to overlap an input.

### The overlap solver (`NDMemOverlap.cs`)

"May these two views share memory?" is not the bounding-box question it looks like. `a[::2]` and `a[1::2]` occupy the *same* address range yet never touch the same byte. The exact test is a bounded Diophantine equation - the two arrays overlap iff

```
Σ strideₐ·xₐ − Σ strideᵦ·xᵦ = baseᵦ − baseₐ      (0 ≤ x[i] < shape[i])
```

has an integer solution. `NDMemOverlap` is a faithful port of NumPy's `numpy/_core/src/common/mem_overlap.c` (Pauli Virtanen's solver), with `System.Int128` standing in for NumPy's `npy_extint128.h`:

1. **Bounds quick-check.** `GetMemoryExtents` computes each array's half-open `[start, end)` byte range. Disjoint ranges → `No` overlap, no further work (this is NumPy's `MAY_SHARE_BOUNDS`, i.e. `maxWork == 0`).
2. **Diophantine solve.** Overlapping bounds fall through to `SolveDiophantine` (an extended-Euclid GCD chain plus a depth-first bounded search), which decides whether a *real* shared element exists. The search is **work-capped** by `maxWork`: if the cap is hit the result is `TooHard`, which callers conservatively treat as "may share."

`SolveMayShareMemory(a, b, maxWork)` answers the two-array question; `SolveMayHaveInternalOverlap(a, maxWork)` answers "does one array alias itself?" (a stride-0 dim over a non-unit axis). The result enum is `{ No, Yes, TooHard, Overflow }` - anything but `No` means "copy to be safe."

### Resolution and writeback

`ComputeCopyIfOverlap` runs the write-vs-read matrix with `maxWork = 1` - exactly NumPy's budget. Operands flagged for copy go through `MaterializeForcedCopies`: each is swapped for a C-order temp (copied in first if it's also read), tagged `FORCECOPY | HAS_WRITEBACK`, and the original recorded in `_writebackOriginals`. On `Dispose()`, `ResolveWritebacks` copies each temp back over its original - but only *after* `FlushBufferWindow`, so buffered writes reach the temp before the temp lands in the user's array. Get that ordering wrong and a buffered in-place op silently drops its last window.

### The elementwise short-circuit

Forcing a copy for *every* in-place `out=` would be wasteful - `np.add(a, a, out=a)` is perfectly safe because the inner loop reads each element before it writes the same slot. The per-operand flag `OVERLAP_ASSUME_ELEMENTWISE` encodes that promise: when both operands carry it, are the same dtype, and have identical base/shape/strides with no internal self-overlap, `AssumeElementwiseExactAlias` skips the copy. Every ufunc `out=` path sets this flag, so the common in-place case pays nothing.

This is also the link to `PARALLEL_SAFE`: the same forced-copy machinery that makes a single in-place writer correct is what certifies that writer for parallel range-splitting (see [Divergences from NumPy](#divergences-from-numpy)).

---

## Iteration Mechanics

`GetIterNext()` returns the advance function for the current flag set. For unbuffered iteration there are three:

| Flavor | Picked when | Behavior |
|--------|-------------|----------|
| `SingleIterationNext` | `ONEITERATION` | One shot, done |
| `ExternalLoopNext` | `EXLOOP` | Advance *outer* coords only; inner dim is the caller's problem |
| `StandardNext` | otherwise | Full ripple-carry advance, one element at a time |

Buffered iteration adds two more: `BufferedNext` (windowed, with `EXTERNAL_LOOP`) jumps a whole buffer fill per call, and `BufferedElementNext` (without `EXTERNAL_LOOP`) walks the buffer one element at a time, refilling at the window edge. A buffered reduction uses the double-loop advance instead - see [Buffering](#buffering) and [Buffered Reduction](#buffered-reduction-the-double-loop).

`state.Advance()` is the ripple-carry primitive. For each axis from innermost to outermost:

```
for axis in (NDim-1 ... 0):
    coord[axis]++
    if coord[axis] < shape[axis]:
        dataptrs[op] += stride[op][axis] * elem_size[op]   for every op
        return
    // carry: reset this axis
    coord[axis] = 0
    dataptrs[op] -= stride[op][axis] * (shape[axis] - 1) * elem_size[op]
// fell through: iteration complete
```

Straightforward, but note the rewind on carry: when axis 2 wraps, we subtract `stride*(shape-1)*size` so the pointer lands back at the axis-2 start, then axis 1 will add one stride. The net effect is identical to `dataptr = base + sum(coord[d] * stride[d][op]) * size`, but computed incrementally.

### GetInnerLoopSizePtr()

Ideally the inner loop processes many elements per `iternext` call. The iterator exposes this via:

```csharp
long* size = iter.GetInnerLoopSizePtr();
```

- Windowed buffered (`BUFFER`, no `REDUCE`): returns `&state.BufTransferSize` - the element count of the current buffer fill (NumPy's `NBF_SIZE`).
- Buffered reduction (`BUFFER + REDUCE`): returns `&state.BufIterEnd`, which the double-loop uses as the inner-loop count.
- Otherwise: returns `&state.Shape[NDim-1]` (the innermost dimension size).

With `EXTERNAL_LOOP` set and the array coalesced to 1-D, one `iternext` call returns the entire array size - a single kernel invocation processes everything.

Two low-level traps matter to kernel authors:

- `GetInnerLoopSizePtr()` is not scalar-safe by itself; `NDim == 0` would address `Shape[-1]`. `ForEach`, the managed indexer, and both typed iterators special-case the scalar as `(count=1, stride=0)`.
- `GetInnerStrideArray()` exposes internal **element** strides. The `NDInnerLoopFunc` contract is **byte** strides. Let `ForEach`/`ExecuteGeneric` do the conversion, or multiply by the correct source element size yourself. `BufStrides` are already bytes.

---

## Buffering

Buffering solves two problems:

1. **Casting.** If the caller wants to see doubles but the NDArray is int32, the iterator gathers/converts into a double buffer. Writable operands convert/scatter back at window flush or disposal.
2. **A non-linear iteration walk.** When an operand cannot be represented as one arithmetic progression through the whole post-coalesce iteration space, a tight window simplifies the kernel contract.

`NDIterBufferManager.AllocateBuffers` allocates 64-byte-aligned blocks (AVX-512-friendly) per operand that needs buffering. Default buffer size is 8192 elements; this can be tuned per call.

`BUFFERED` does **not** imply that every operand gets a buffer. An operand stays direct (`BUFNEVER`-style) when it needs no cast/`CONTIG` requirement and its positions form one linear progression: contiguous arrays, constant-stride 1-D views, and fully broadcast scalars qualify. Its `BufStrides[op]` records the true inner **byte** stride. Only cast/`CONTIG`/reduction/non-linear operands get an aligned block and a tight element-size `BufStride`.

```
CONTIG-requested strided array          aligned 64-byte buffer (size ≤ 8192)
┌─────┬─────┬─────┬─────┐               ┌──┬──┬──┬──┬──┬──┬──┐
│ a[0]│  ?  │  ?  │  ?  │  CopyToBuffer │a0│a5│a10│...         │
│  ?  │  ?  │  ?  │ a[5]│    ────────▶  └──┴──┴──┴──┴──┴──┴──┘
│  ?  │  ?  │a[10]│  ?  │                   ^
│     ...            │                      DataPtrs[op] points here
└─────────────────────┘                     BufStrides[op] = sizeof(T)
```

Once a buffered operand is filled, its `DataPtrs[op]` points into the tight block; an unbuffered operand's pointer remains in its array. At a window boundary `FlushBufferWindow` scatters writable buffers back through the original strides (and mask, when present), `GotoIterIndex` repositions array pointers, and `FillBufferWindow` gathers the next window. `Reset`, final `iternext`, `ForEach`, and disposal all contain flush paths so a last partial window is not lost.

### GROWINNER

`GROWINNER` requests that the inner loop grow to consume as much of the buffer as possible per kernel call - more work per invocation, less loop overhead. In NumSharp the inner-loop length is set by axis coalescing together with the buffer-window size: a contiguous array coalesces to a single axis (a 5×6 contiguous array becomes one length-30 axis), so the inner loop already spans the whole contiguous run, and the buffer window is sized identically with or without the flag. The flag is carried for NumPy API parity.

### BUF_REUSABLE

For reductions, the same input block may be read multiple times (e.g. `mean` when accumulator type differs). The `BUF_REUSABLE` flag tells the iterator "the buffer contents are still valid, skip the copy." `CopyToBufferIfNeeded` honors it.

---

## Masked writes

NumPy's ufunc `where=` machinery is represented by one `ARRAYMASK` operand and one or more `WRITEMASKED` outputs. Construction enforces the pairing: exactly one mask, at least one write-masked operand, the mask is read-only, and the mask cannot itself be write-masked. For a reduction, the mask stride must not vary along an axis where the output is pinned.

The execution path depends on buffering:

1. `ForEach`/Tier 3B recognizes a trailing bool/`Byte` mask and decomposes every chunk into mask-true runs. It calls the ordinary unmasked kernel only for those runs, so dense masks keep SIMD-sized stretches. `np.evaluate(where:)` computes scattered masks block by block instead ([General expression fusion](#general-expression-fusion---npevaluate)).
2. Buffered non-reduction output uses the same run decomposition in `CopyWindowFromBufferMasked`; false slots are never scattered back.
3. A stride-0 mask gates the entire chunk/window from one byte.
4. Buffered masks must be `Boolean` or `Byte`. Other mask dtypes keep the plain low-level contract, where the custom kernel is responsible for masking.
5. Buffered **reduction** write-back is the remaining gap: it throws rather than silently corrupt false-mask slots.

---

## Buffered Reduction: The Double Loop

When you do `np.sum(a, axis=0)` on a 2-D array, the output has one fewer axis than the input. The iterator must visit every input but accumulate into a fixed output position while the reduction axis is scanned. The efficient way to do this with buffering is NumPy's **double loop**:

```
CoreSize    = length of reduce axis              ("how many inputs per output")
ReduceOuterSize = other-axes length fitted into buffer   ("how many output slots")

For each buffer fill:
    for outer in 0..ReduceOuterSize:              ← advance ReduceOuterPtrs by ReduceOuterStrides
        for core in 0..CoreSize:                  ← advance DataPtrs by BufStrides
            kernel(dataptrs, bufstrides, 1)       ← accumulate into output
        // reset inner, move outer pointer to next output slot
```

The trick: reduce operands have `BufStrides[op] = 0`, so inside the core loop their pointer stays pinned. The kernel keeps adding into the same output slot until the reduce axis is exhausted; the outer loop then moves to the next output slot.

`NDIterState.BufferedReduceAdvance()` returns:
- `1` - more elements in current buffer (inner or outer)
- `0` - buffer exhausted, caller must refill
- `-1` - iteration complete, caller must flush

The bridge's `BufferedReduce` method drives this explicitly.

### IsFirstVisit

Reduction kernels must initialize the output before accumulating. `iter.IsFirstVisit(op)` returns `true` only when every reduction-axis coordinate is zero *and*, in buffered mode, the reduce double loop is at its first outer step for an operand whose core repeats (`ReducePos == 0` when the operand's outer stride is 0). Kernels check this once at each output slot to emit identity-write semantics:

```csharp
if (iter.IsFirstVisit(reduceOp)) *(double*)ptrs[reduceOp] = 0.0;
*(double*)ptrs[reduceOp] += *(double*)ptrs[inputOp];
```

---

## Kernel Integration Layer

Everything up to this point describes scheduling. `NDIter.Execution.cs` exposes **three execution shapes** over that state. They are peers, not one seven-level call stack:

```
                         NDIterState
             (DataPtrs, Shape, strides, buffers)
                    /              |              \
                   /               |               \
  chunk delegate driver     struct-generic driver    whole-array DirectIL helpers
  ForEach(NDInnerLoopFunc)   ExecuteGeneric/Reducing  ExecuteBinary/Unary/...
           ▲                         |                        |
           |                         |                        |
  Tier 3A / 3B / 3C          JIT-specialized struct     family-specific cache
  compile NDInnerLoopFunc     no delegate indirection   direct delegate invocation
```

- **Chunk delegate driver.** `ForEach` owns delayed-buffer materialization, window advancement, byte-stride conversion, and bool/byte mask-run decomposition. Custom Tier 3A/B/C kernels compile to `NDInnerLoopFunc` and enter here.
- **Struct-generic driver.** `ExecuteGeneric` and `ExecuteReducing` repeat the scheduling logic without a delegate. The JIT specializes the concrete kernel struct; reducing kernels can early-exit.
- **Whole-array helpers.** `ExecuteBinary`, `ExecuteUnary`, `ExecuteReduction`, `ExecuteComparison`, `ExecuteScan`, and `ExecuteCopy` prepare post-coalesce element-stride arrays and call family-specific `DirectILKernelGenerator` delegates directly. Except for the buffered binary/copy cases, these helpers require a C-contiguous output because their legacy kernels ignore output strides. They do **not** funnel through `ForEach`.

### Quick reference

| Entry point | Contract | Use it when |
|-------------|----------|-------------|
| `ForEach(NDInnerLoopFunc)` | Chunk/window driver; byte strides; optional mask wrapper | You already have a reusable inner-loop delegate or need `auxdata`/a closure |
| `ExecuteGeneric<TKernel>` / `ExecuteReducing<TKernel,TAccum>` | Same schedule, struct call; early exit on reducing form | A hot custom kernel should avoid delegate dispatch |
| `ExecuteElementWiseUnary/Binary/Ternary` | Tier 3B compiler → cached chunk delegate → `ForEach` | Production elementwise routing over arbitrary inner strides; this is what `DefaultEngine` commonly uses |
| `ExecuteExpression(NDExpr)` | Tier 3C expression → Tier 3B compiler → `ForEach` | A fused expression fits the DSL and avoids temporaries |
| `ExecuteRawIL` | Tier 3A caller-authored `NDInnerLoopFunc` IL → `ForEach` | The loop body/auxdata cannot be expressed by Tier 3B/C |
| `ExecuteBinary` / `Unary` / `Comparison` / `Scan` / `Copy` | Whole-array DirectIL helper | The exact legacy helper contract fits, especially a contiguous output; do not assume it is the universal ufunc route |
| `ExecuteReduction<TResult>` | Whole-array typed reduction helper | A one-operand scalar reduction; this has a current production call site |
| `BufferedReduce<K,T>` | Legacy `BUFFER+REDUCE` double-loop driver | Specialized internal experiments only; no current production call site |

### Decision tree

```
Does an existing DefaultEngine/np.* route already implement this operation?
  yes → extend that route and its kernel family; preserve its layout/dtype gates.
  no ↓

Is it a one-operand scalar reduction handled by ExecuteReduction<TResult>?
  yes → use that whole-array helper and its family-specific cache.
  no ↓

Can I express it as a tree of DSL nodes (Add, Sqrt, Where, Exp, …)?
  yes → Tier 3C → cached inner-loop delegate → ForEach.
  no ↓

Is the missing piece a supported CLR method signature?
  yes → Tier 3C + Call (scalar-only; not SByte/Half/Complex signatures).
  no ↓

Is the computation rectangular and element-wise?
  yes → Tier 3B. Supply scalar IL and optional vector IL; the factory wraps strides/tails.
  no ↓

Need a custom emitted inner loop or auxdata?
  yes → Tier 3A.
  no ↓

Do I need an early-exit reduction (Any / All / find-first)?
  yes → ExecuteReducing. Return false from the kernel to bail out.
  no ↓

Already have a chunk delegate / closure?
       → ForEach.
```

### Measured behavior

The authoritative source is the generated [NDIter benchmark report](https://scisharp.github.io/NumSharp/docs/reports/nditer_results.html). Its 2026-08-28 snapshot measures matched NumSharp/NumPy kernels across scalar, 1K, 100K, 1M, and 10M sizes:

| Signal | Current snapshot | Interpretation |
|--------|------------------|----------------|
| 165-cell operation matrix | 1.49× NumPy÷NumSharp geomean; 114 wins / 51 losses | Overall useful, not a universal win |
| Iterator construction (9 configs) | 2.74× geomean; 9/9 wins | Dynamic state setup is competitive despite unmanaged allocation |
| Strided-row chunk width 4 | 0.44× | Per-chunk dispatch dominates very narrow loops |
| Strided-row chunk width 16 | 1.01× | Break-even is workload/host dependent |
| Early-hit `any` | about 24× at 100K–10M | Struct reducing early exit avoids the full scan |
| 10M `sqrt` | 0.23× | A prominent size-specific loss; never quote only the geomean |

The harness uses Release builds, warm pilots, time-bound best-of rounds, matched case ids, and correctness checks. Re-run it when a kernel, buffer policy, or route threshold changes; do not preserve isolated microprobe numbers in prose.

### Cache state - separate families and lifetimes

There is no single cache shared by every entry point:

- Tier 3A/B/C share `DirectILKernelGenerator._innerLoopCache`, keyed by string. `GeneratedDelegates.InnerLoopCount` observes only that cache.
- Whole-array helpers use family-specific caches such as `_mixedTypeCache`, `_unaryCache`, `_comparisonCache`, `_elementReductionCache`, `_scanCache`, and `_copyKernelCache`.
- `ExecuteGeneric`/`ExecuteReducing` rely on normal JIT generic specialization, not a DynamicMethod dictionary.
- A caller-supplied `ForEach` delegate is not inserted into a generator cache by `ForEach`.
- No cache holds a function of `NDExpr.Call`: a kernel knows the type of the object it calls, and each evaluation brings the object.

The public observability for the custom inner loops is:

```csharp
int customInnerLoops = GeneratedDelegates.InnerLoopCount;

GeneratedDelegates.ClearInnerLoop();  // internal, test-only
```

See [Memory model and lifetime](#memory-model-and-lifetime) for what each of them keeps alive.

### Layer 1 - Canonical Inner-Loop API

This is the NumPy-in-C pattern. You hand the iterator a function pointer (a delegate in C#), and it runs the canonical loop:

```csharp
public void ForEach(NDInnerLoopFunc kernel, void* auxdata = null);

public unsafe delegate void NDInnerLoopFunc(
    void** dataptrs, long* strides, long count, void* auxdata);
```

One call per *inner loop*, not per element. The iterator decides what "inner loop" means:

| Scenario | Call count | Count per call |
|----------|-----------|----------------|
| Fully coalesced + contiguous, with `EXTERNAL_LOOP` | 1 | `IterSize` |
| Non-coalesced with `EXTERNAL_LOOP` | outer product | `Shape[NDim-1]` |
| Buffered non-reduction | `ceil(IterSize / BufferSize)` | current `BufTransferSize` |
| Buffered reduction | double-loop dependent | legacy `BufIterEnd` contract |
| Neither `EXTERNAL_LOOP` nor `BUFFERED` | `IterSize` | 1 |

The strides passed to the kernel are always in **bytes** - the bridge converts from element strides for the non-buffered path. This matches NumPy's convention and makes the kernel body identical whether or not the iterator is buffering.

**Performance note.** Post-tier-1 the JIT autovectorizes both byte-pointer and typed-pointer loops into Vector256. To get there faster and to keep the fast path as simple as possible, branch on stride at the top and drop to typed pointers:

```csharp
using var iter = NDIterRef.MultiNew(3, new[] { a, b, c },
    NDIterGlobalFlags.EXTERNAL_LOOP,
    NPY_ORDER.NPY_KEEPORDER,
    NPY_CASTING.NPY_NO_CASTING,
    new[] { NDIterPerOpFlags.READONLY,
            NDIterPerOpFlags.READONLY,
            NDIterPerOpFlags.WRITEONLY });

iter.ForEach((ptrs, strides, count, _) => {
    // Fast branch: contiguous, element stride == sizeof(float).
    // The JIT autovectorizes this to Vector256 sqrt.
    if (strides[0] == 4 && strides[1] == 4 && strides[2] == 4) {
        float* a = (float*)ptrs[0], b = (float*)ptrs[1], c = (float*)ptrs[2];
        for (long i = 0; i < count; i++)
            c[i] = MathF.Sqrt(a[i] * a[i] + b[i] * b[i]);
        return;
    }
    // Slow branch: strided / broadcast. Correct but scalar.
    long sA = strides[0], sB = strides[1], sC = strides[2];
    byte* pA = (byte*)ptrs[0]; byte* pB = (byte*)ptrs[1]; byte* pC = (byte*)ptrs[2];
    for (long i = 0; i < count; i++) {
        float av = *(float*)(pA + i * sA);
        float bv = *(float*)(pB + i * sB);
        *(float*)(pC + i * sC) = MathF.Sqrt(av * av + bv * bv);
    }
});
```

Use this when you already own a reusable inner-loop delegate, need `auxdata`, or want closure ergonomics while exploring. `ForEach` itself does not allocate a delegate; a capturing lambda at the call site does.

### Layer 2 - Struct-Generic Dispatch

Delegates have an indirect call. For hot inner loops, that hurts. Layer 2 trades a delegate for a struct type parameter:

```csharp
public interface INDInnerLoop
{
    void Execute(void** dataptrs, long* strides, long count);
}

public interface INDReducingInnerLoop<TAccum> where TAccum : unmanaged
{
    bool Execute(void** dataptrs, long* strides, long count, ref TAccum accumulator);
}

public void ExecuteGeneric<TKernel>(TKernel kernel)
    where TKernel : struct, INDInnerLoop;

public TAccum ExecuteReducing<TKernel, TAccum>(TKernel kernel, TAccum init)
    where TKernel : struct, INDReducingInnerLoop<TAccum>
    where TAccum : unmanaged;
```

Because `TKernel` is constrained to `struct`, the JIT specializes one copy of `ExecuteGeneric` per struct type at codegen time and inlines `kernel.Execute(...)` at the call site. No vtable, no delegate, no boxing. It's the closest managed C# gets to C++ templates.

The bridge splits `ExecuteGeneric` internally so the single-inner-loop case (the common case: coalesced contig + `EXTERNAL_LOOP`, `ONEITERATION`, or buffered-fits-in-one-fill) goes through `ExecuteGenericSingle` - a tiny `[AggressiveInlining]` method with one `kernel.Execute` call and no `do/while`. That's what lets the JIT autovectorize the kernel's body. The multi-loop path keeps the canonical `do { kernel.Execute(...); } while (iternext); ` driver.

```csharp
readonly unsafe struct HypotKernel : INDInnerLoop
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void Execute(void** p, long* s, long n)
    {
        // Fast branch - typed pointers so the JIT autovectorizes.
        if (s[0] == 4 && s[1] == 4 && s[2] == 4) {
            float* a = (float*)p[0], b = (float*)p[1], c = (float*)p[2];
            for (long i = 0; i < n; i++)
                c[i] = MathF.Sqrt(a[i] * a[i] + b[i] * b[i]);
            return;
        }
        // Slow branch - any stride, scalar.
        long sA = s[0], sB = s[1], sC = s[2];
        byte* pA = (byte*)p[0]; byte* pB = (byte*)p[1]; byte* pC = (byte*)p[2];
        for (long i = 0; i < n; i++) {
            float av = *(float*)(pA + i * sA);
            float bv = *(float*)(pB + i * sB);
            *(float*)(pC + i * sC) = MathF.Sqrt(av * av + bv * bv);
        }
    }
}

iter.ExecuteGeneric(default(HypotKernel));  // zero-alloc, inlined
```

For early-exit reductions, the kernel returns `false` to abort:

```csharp
readonly unsafe struct AnyNonZero : INDReducingInnerLoop<bool>
{
    public bool Execute(void** p, long* s, long n, ref bool acc)
    {
        long st = s[0]; byte* pt = (byte*)p[0];
        for (long i = 0; i < n; i++)
            if (*(int*)(pt + i * st) != 0) { acc = true; return false; }  // stop
        return true;
    }
}

bool found = iter.ExecuteReducing<AnyNonZero, bool>(default, false);
```

On a 1M-element array with a non-zero near the start, this returns after one kernel call.

### Layer 3 - Typed ufunc Dispatch

This section describes the bridge's **whole-array helper family**. It is useful, but it is not the universal production ufunc layer: current `DefaultEngine` elementwise routes commonly build `EXTERNAL_LOOP` iterators and call Tier 3B `ExecuteElementWise*`. Of the helpers below, `ExecuteReduction<TResult>` has a direct current engine call site; several others are available low-level APIs with test coverage but no production callers.

```csharp
public void ExecuteBinary(BinaryOp op);       // [in0, in1, out]
public void ExecuteUnary(UnaryOp op);          // [in, out]
public void ExecuteComparison(ComparisonOp op); // [in0, in1, bool out]
public TResult ExecuteReduction<TResult>(ReductionOp op, NPTypeCode? accumType = null);  // [in] → T
public void ExecuteScan(ReductionOp op);       // [in, out]
public void ExecuteCopy();                     // [src, dst]
public void BufferedReduce<K, T>(K kernel);    // explicit BUFFER+REDUCE double-loop
```

Under the hood the non-buffered whole-array helpers do four things:

1. **Validate.** Throw if operand count or flags are wrong.
2. **Detect path.** Scan operand strides, pick `SimdFull` / `SimdScalarRight` / `SimdScalarLeft` / `SimdChunk` / `General`.
3. **Prepare args.** `stackalloc` one stride array per operand, fill with element strides, grab `_state->Shape` and data pointers.
4. **Invoke.** A family-specific `DirectILKernelGenerator.Get*Kernel(key)` - cache hit returns its delegate, cache miss emits IL and stores it in that family's dictionary.

The helpers bridge to legacy whole-array delegates whose output is implicitly dense. `RequireContiguousOutput` therefore rejects strided outputs for unary/comparison/scan and non-buffered binary. Use Tier 3B/`ForEach` when every operand stride must be honored. Buffered `ExecuteBinary` is the exception: `RunBufferedBinary` consumes windows and lets buffer write-back honor the real destination strides.

### Custom Operations (Tier 3A / 3B / 3C)

The enum-driven whole-array helpers cover a closed set of binary, unary, comparison, reduction, scan, and copy shapes. Production routes also need masking, arbitrary output strides, mixed-type emitters, and fused expressions; those are reasons to use the custom inner-loop family even for an operation whose enum already exists.

The Custom Operations extension lets the bridge **IL-generate a stride-aware rectangular elementwise kernel** while preserving the Tier 3B 4×-unrolled SIMD shell when the supplied dtype/vector body permits it. Three tiers trade control for convenience:

```
              ┌─────────────────── You provide ────────────────────┐
 Tier 3A       │  the entire inner-loop IL body                     │  Maximum control
 Tier 3B       │  per-element scalar + (optional) vector IL body    │  Shared unroll shell
 Tier 3C       │  an expression tree (NDExpr)                      │  No IL required
              └────────────────────────────────────────────────────┘
                           │
                           ▼
               ILKernelGenerator.CompileInnerLoop  (new partial)
                           │
                 ┌─────────┴─────────┐
                 ▼                   ▼
          Contig SIMD path      Scalar strided path
          (4× unroll + V256      (per-element, stride-aware
           + 1-vec remainder      pointer walk)
           + scalar tail)
                 └─────────┬─────────┘
                           ▼
                  NDInnerLoopFunc delegate (cached)
                           │
                           ▼
                 NDIterRef.ForEach → do { kernel(...); } while (iternext)
```

All three tiers produce the same delegate shape (`NDInnerLoopFunc`) and funnel through `ForEach`. The factory emits a runtime contig check at the top of the kernel: if every operand's byte stride equals its element size, take the SIMD path; otherwise fall into the scalar-strided loop. Tier 3C has loops of its own: one per memory pattern (contiguous, some inputs broadcast or reversed, gathered, strided), each compiled when a call first needs it, and several kernels run block by block for a large expression, so an expression may have any size. Cache keys are user-supplied strings; Tier 3C derives a structural signature automatically if you don't provide one.

| Method on `NDIterRef` | Tier | What you supply |
|------------------------|------|------------------|
| `ExecuteRawIL(emit, key, aux)` | A | `Action<ILGenerator>` - the entire method, including `ret` |
| `ExecuteElementWise(operandTypes, scalarBody, vectorBody, key)` | B | Two `Action<ILGenerator>` - per-element scalar and vector |
| `ExecuteElementWiseUnary/Binary/Ternary(...)` | B | Typed convenience overloads |
| `ExecuteExpression(expr, inputTypes, outputType, key?)` | C | An `NDExpr` tree |

#### Tier 3A - Raw IL

You emit everything. Arguments are the canonical inner-loop shape: `arg0 = void** dataptrs`, `arg1 = long* byteStrides`, `arg2 = long count`, `arg3 = void* auxdata`. Your body must emit its own `ret`. Cached by the string key you pass - same key returns the same compiled delegate.

```csharp
iter.ExecuteRawIL(il =>
{
    // Pull out pointers and strides once.
    var p0 = il.DeclareLocal(typeof(byte*));
    var p1 = il.DeclareLocal(typeof(byte*));
    var p2 = il.DeclareLocal(typeof(byte*));
    // ... load dataptrs[0..2], strides[0..2] ...

    // for (i = 0; i < count; i++) *p2 = *p0 + *p1
    var i = il.DeclareLocal(typeof(long));
    il.Emit(OpCodes.Ldc_I8, 0L); il.Emit(OpCodes.Stloc, i);

    var top = il.DefineLabel(); var end = il.DefineLabel();
    il.MarkLabel(top);
    il.Emit(OpCodes.Ldloc, i); il.Emit(OpCodes.Ldarg_2); il.Emit(OpCodes.Bge, end);
    // compute p2[i*s2] = p0[i*s0] + p1[i*s1]
    // ...
    il.Emit(OpCodes.Ldloc, i); il.Emit(OpCodes.Ldc_I8, 1L); il.Emit(OpCodes.Add); il.Emit(OpCodes.Stloc, i);
    il.Emit(OpCodes.Br, top);
    il.MarkLabel(end);
    il.Emit(OpCodes.Ret);
}, cacheKey: "my_int32_add");
```

Use when: you need a loop shape the templated shell can't express (gather, scatter, cross-element dependencies, non-rectangular write patterns).

#### Tier 3B - Templated Inner Loop

Supply only the per-element work; the factory wraps it in the standard 4×-unrolled SIMD + 1-vector remainder + scalar tail + scalar-strided fallback. The two `Action<ILGenerator>` callbacks are stack-based:

- **`scalarBody`** - on entry, stack holds N input scalars in order (operand 0 deepest, operand N-1 on top); on exit, stack must hold one value of the output dtype.
- **`vectorBody`** - same contract but with `Vector{W}<T>` values. Optional - pass `null` for scalar-only. If non-null **and** all operand dtypes are identical **and** the type is SIMD-capable, the factory emits the fast path.

```csharp
// out = a*b + 1 on 16 float32s, fused in one pass.
iter.ExecuteElementWiseBinary(
    NPTypeCode.Single, NPTypeCode.Single, NPTypeCode.Single,
    scalarBody: il =>
    {
        // Stack: [a, b] -> [a*b + 1]
        il.Emit(OpCodes.Mul);
        il.Emit(OpCodes.Ldc_R4, 1.0f);
        il.Emit(OpCodes.Add);
    },
    vectorBody: il =>
    {
        // Stack: [va, vb] -> [va*vb + 1]
        ILKernelGenerator.EmitVectorOperation(il, BinaryOp.Multiply, NPTypeCode.Single);
        il.Emit(OpCodes.Ldc_R4, 1.0f);
        ILKernelGenerator.EmitVectorCreate(il, NPTypeCode.Single);
        ILKernelGenerator.EmitVectorOperation(il, BinaryOp.Add, NPTypeCode.Single);
    },
    cacheKey: "fma_f32_c1");
```

The `ILKernelGenerator.Emit*` helpers (`EmitVectorOperation`, `EmitVectorCreate`, `EmitVectorLoad`, `EmitVectorStore`, `EmitScalarOperation`, `EmitConvertTo`, `EmitLoadIndirect`, `EmitStoreIndirect`, `EmitUnaryScalarOperation`, `EmitUnaryVectorOperation`) are exposed as `internal` so you can compose primitives without reinventing IL emission. The same helpers power the baked `ExecuteBinary`/`ExecuteUnary` kernels.

Convenience overloads exist for common arities:

```csharp
iter.ExecuteElementWiseUnary(inType, outType, scalarBody, vectorBody, key);
iter.ExecuteElementWiseBinary(lhs, rhs, outType, scalarBody, vectorBody, key);
iter.ExecuteElementWiseTernary(a, b, c, outType, scalarBody, vectorBody, key);
```

For arity > 3 or variable operand counts, use the array form `ExecuteElementWise(NPTypeCode[], ...)`.

**When SIMD is skipped.** The factory emits the vector path only when `CanSimdAllOperands(operandTypes)` returns true - every operand's dtype must be identical and SIMD-capable (i.e. not `Boolean`, `Char`, or `Decimal`). If either condition fails, only the scalar path is emitted. Mixed-type ufuncs (e.g. `int32 + float32 → float32`) use the scalar path with the user's `EmitConvertTo` inside the body.

**Contig runtime check.** The kernel's first act is to compare each operand's stride with its element size. If any differ, control jumps to the scalar-strided loop - inner-axis iteration that advances pointers by their declared byte strides. This means a single kernel handles both contiguous and sliced inputs without recompiling.

Use when: you want SIMD + 4× unrolling for a fused or non-standard op but don't want to hand-roll the whole loop.

#### Tier 3C - Expression DSL

The expression DSL lets you compose ops with C# operator syntax, and `Compile()` emits the IL for you. No `ILGenerator` exposure in your code.

```csharp
// out = sqrt(a² + b²)
var expr = NDExpr.Sqrt(NDExpr.Square(NDExpr.Input(0)) +
                        NDExpr.Square(NDExpr.Input(1)));

iter.ExecuteExpression(expr,
    inputTypes: new[] { NPTypeCode.Single, NPTypeCode.Single },
    outputType: NPTypeCode.Single);
```

##### Node catalog

**Leaves.**

| Factory | Semantics | NumPy |
|---------|-----------|-------|
| `NDExpr.Input(i)` | Reference operand `i` (0-based input index). Auto-converts to output dtype on load. | - |
| `NDExpr.Const(value)` | Literal of any C# number type. Emitted at the output dtype. | - |

**Binary arithmetic.**

| Factory | Operator | SIMD | NumPy equivalent | Notes |
|---------|----------|:----:|------------------|-------|
| `Add(a,b)` | `a + b` | ✓ | `np.add` | |
| `Subtract(a,b)` | `a - b` | ✓ | `np.subtract` | |
| `Multiply(a,b)` | `a * b` | ✓ | `np.multiply` | |
| `Divide(a,b)` | `a / b` | ✓ | `np.divide` | True-division for floats; integer division for ints. |
| `Mod(a,b)` | `a % b` | - | `np.mod` | Floored modulo - result sign follows divisor (like Python `%`), unlike C# `%` which truncates toward zero. |
| `Power(a,b)` | - | - | `np.power` | NumPy's loops: a float exponent that is a literal or a 0-d array and equals -1, 0, 0.5, 1 or 2 is `1/a`, `1`, `sqrt(a)`, `a` or `a*a`, any other is the C library's `pow`; integers multiply and wrap in their own dtype, and a negative integer exponent is a `ValueError`. |
| `FloorDivide(a,b)` | - | - | `np.floor_divide` | Floor toward negative infinity. For signed int operands, correctly returns `-4` (not `-3`) for `-10 // 3`. |
| `ATan2(y,x)` | - | - | `np.arctan2` | Four-quadrant arctan via `Math.Atan2`. |

**Binary bitwise.** Integer types only; floating-point operands are a compile-time IL emission error.

| Factory | Operator | SIMD | NumPy equivalent |
|---------|----------|:----:|------------------|
| `BitwiseAnd(a,b)` | `a & b` | ✓ | `np.bitwise_and` |
| `BitwiseOr(a,b)` | `a \| b` | ✓ | `np.bitwise_or` |
| `BitwiseXor(a,b)` | `a ^ b` | ✓ | `np.bitwise_xor` |

**Scalar-branchy combinators** (scalar path only).

| Factory | Semantics | NumPy equivalent |
|---------|-----------|------------------|
| `Min(a,b)` | Delegates to `Math.Min` - NaN-propagating per IEEE 754. | `np.minimum` (**not** `np.fmin`) |
| `Max(a,b)` | Delegates to `Math.Max` - NaN-propagating per IEEE 754. | `np.maximum` (**not** `np.fmax`) |
| `Clamp(x,lo,hi)` | `Min(Max(x,lo),hi)` - sugar, shares the compiled kernel structure with the underlying pair. | `np.minimum(np.maximum(x, lo), hi)` |
| `Clip(x,lo,hi)` | `np.clip` itself: either bound may be left out, an integer literal past the limits of an integer `x` is ignored, and float bounds that are literals or 0-d arrays keep a value equal to them (`-0.0` between `0.0` and `1.0` stays `-0.0`). | `np.clip` |
| `Select(conditions,choices,default)` | `np.select` itself: the first choice whose condition holds, else the default (`0` when left out). One dtype is promoted over all the choices and the default, literals are cast to it (`300` beside `int8` is `44`), and the conditions must be boolean. | `np.select` |
| `Where(cond,a,b)` | `np.where` itself: `a` where `cond` is true, else `b`, both computed for every element. `cond` is tested at its own dtype: a number is true when it is not 0. `If`, `IfNot`, `When`, `Unless` and `Switch` are other names for it. | `np.where` |

> `Where` computes **both values for every element**, as NumPy computes the arguments of `np.where`. An integer to a negative power raises, and a function called through `Call` runs, although the value is not chosen. To keep a value away from an operation, choose before it: `Power(x, Where(e >= 0, e, 0))`. What neither raises nor calls is skipped for the elements that don't need it when the kernel computes them one by one, so an expensive alternative (`Exp`) costs only where it is selected - a real optimization over `cond * a + (1-cond) * b`.

**Unary - arithmetic.**

| Factory | Operator | SIMD | NumPy equivalent |
|---------|----------|:----:|------------------|
| `Negate(x)` | unary `-x` | ✓ | `np.negative` |
| `Abs(x)` | - | ✓ | `np.abs` / `np.absolute` |
| `Sqrt(x)` | - | ✓ | `np.sqrt` |
| `Square(x)` | - | ✓ | `np.square` |
| `Reciprocal(x)` | - | ✓ | `np.reciprocal` |
| `Cbrt(x)` | - | - | `np.cbrt` |
| `Sign(x)` | - | - | `np.sign` |

**Unary - exp / log.** All route through `Math.Exp / Log / ...` (or `MathF` for `Single`); integer inputs are auto-promoted to double around the call and cast back at the end.

| Factory | Semantics | SIMD | NumPy equivalent |
|---------|-----------|:----:|------------------|
| `Exp(x)` | eˣ | - | `np.exp` |
| `Exp2(x)` | 2ˣ | - | `np.exp2` |
| `Expm1(x)` | eˣ − 1 (accurate for small x) | - | `np.expm1` |
| `Log(x)` | ln x | - | `np.log` |
| `Log2(x)` | log₂ x | - | `np.log2` |
| `Log10(x)` | log₁₀ x | - | `np.log10` |
| `Log1p(x)` | ln(1 + x) (accurate for small x) | - | `np.log1p` |

**Unary - trigonometric.**

| Factory | Semantics | SIMD | NumPy equivalent |
|---------|-----------|:----:|------------------|
| `Sin(x)`, `Cos(x)`, `Tan(x)` | Standard trig | - | `np.sin / cos / tan` |
| `Sinh(x)`, `Cosh(x)`, `Tanh(x)` | Hyperbolic | - | `np.sinh / cosh / tanh` |
| `ASin(x)`, `ACos(x)`, `ATan(x)` | Inverse | - | `np.arcsin / arccos / arctan` |
| `Deg2Rad(x)` | x · π/180 | ✓ | `np.deg2rad` / `np.radians` |
| `Rad2Deg(x)` | x · 180/π | ✓ | `np.rad2deg` / `np.degrees` |

**Unary - rounding.**

| Factory | Semantics | SIMD | NumPy equivalent |
|---------|-----------|:----:|------------------|
| `Floor(x)` | ⌊x⌋ | ✓ | `np.floor` |
| `Ceil(x)` | ⌈x⌉ | ✓ | `np.ceil` |
| `Round(x)` | Banker's rounding (half-to-even) | ✓ | `np.rint` (matches NumPy's half-to-even default) |
| `Truncate(x)` | Toward zero | ✓ | `np.trunc` |

> The vectors of `Round` and `Truncate` need .NET 9 or later, which has `Vector256.Round` and `Vector256.Truncate`. On .NET 8 both are computed element by element.

**Functions of NumPy.** Each has the dtype, the values and the refusals of the function it is named after.

| Factory | SIMD | NumPy equivalent | Notes |
|---------|:----:|------------------|-------|
| `NanToNum(x, nan, posinf, neginf)` | ✓ | `np.nan_to_num` | A fill that is left out is NumPy's: `0`, and the largest and smallest number of the dtype. A fill may be an array, which is then copied into the places it fills. |
| `IsClose(a, b, rtol, atol, equal_nan)` | ✓ | `np.isclose` | Whether two values are equal within a tolerance. `rtol` is a part of `b`, the reference. |
| `Sinc(x)` | - | `np.sinc` | `sin(πx) / (πx)`, and `1` at `0`. Vectors for `float32`. |
| `I0(x)` | - | `np.i0` | The series in the operand's own float dtype. |
| `FloatPower(a, b)` | - | `np.float_power` | `Power` in `float64` or `complex128`, whatever the operands are. |
| `Ldexp(x, i)` | - | `np.ldexp` | `x * 2**i`, rounded once. |
| `Fix(x)` | ✓ | `np.fix` | `Truncate` under its other name. |
| `IsReal(x)`, `IsComplex(x)` | ✓ | `np.isreal`, `np.iscomplex` | Whether the imaginary part is `0`, or is not. |
| `Divmod(a, b)` | - | `np.divmod` | Two expressions: `(Quotient, Remainder)`. |
| `Modf(x)` | ✓ | `np.modf` | Two expressions: `(Fractional, Integral)`. Vectors where `Truncate` has them. |
| `Frexp(x)` | - | `np.frexp` | Two expressions: `(Mantissa, Exponent)`. |
| `Complex(re, im)` | - | - | `complex128` numbers from their two parts. `re + 1j*im` multiplies, which makes a `nan` of the real part beside an infinite imaginary one; this keeps both. |

**Functions over whole arrays.** What an element of these is depends on others, so each runs as a statement of its own inside `np.evaluate`: its operands are computed into arrays, NumPy's function runs over them, and what is written around it is fused again. They have the signature, the dtypes and the refusals of their functions, and no raw kernel.

| Factory | NumPy equivalent | Notes |
|---------|------------------|-------|
| `IsIn(x, keys, ...)` | `np.isin` | Looks every element up in the whole of `keys`, which take no part in the broadcast. |
| `Take(x, indices, axis, mode)` | `np.take` | A table looked up, `Take(palette, pixels, 0) * gain`, or rows chosen by number. |
| `CumSum(x, axis)`, `CumProd(x, axis)` | `np.cumsum`, `np.cumprod` | The total so far. `NanCumSum` and `NanCumProd` skip `nan`; `CumulativeSum` and `CumulativeProd` can start from `0` or `1`. |
| `Diff(x, n, axis, prepend, append)` | `np.diff` | Each element less the one before it. `Ediff1d` takes them over all elements in order. |
| `Trapezoid(y, x, dx, axis)` | `np.trapezoid` | The area under a curve. |
| `Unwrap(p, discont, axis, period)` | `np.unwrap` | An angle without its jumps. |
| `Percentile(x, q, axis, ...)`, `Quantile(x, q, axis, ...)` | `np.percentile`, `np.quantile` | `q` may be an array, whose axis is then the first of the result. `NanPercentile` and `NanQuantile` skip `nan`. |

```csharp
// The share of every trade in its day's volume so far.
NDArray share = np.evaluate((NDExpr)volume / NDExpr.CumSum(volume, axis: 1));

// A signal stretched between its 2nd and its 98th percentile.
NDExpr s = signal;
NDArray stretched = np.evaluate(NDExpr.Clip((s - NDExpr.Percentile(s, 2)) / (NDExpr.Percentile(s, 98) - NDExpr.Percentile(s, 2)), 0, 1));

// A robust score: how many median deviations from the median.
var off = NDExpr.Abs(s - NDExpr.Median(s));
NDArray score = np.evaluate(off / NDExpr.Median(off));

// A ratio without its holes, over the rows whose code is wanted.
NDArray ratio = np.evaluate(NDExpr.NanToNum((NDExpr)won / played) * NDExpr.IsIn(code, wanted));

// The parts of a pair are expressions like any other.
var (fraction, whole) = NDExpr.Modf(hours);
NDArray minutes = np.evaluate(whole * 60 + NDExpr.Rint(fraction * 60));
```

**Neighbours and recurrences.** NumPy writes the first with slices and the second with a loop in Python.

| Factory | What it is |
|---------|------------|
| `Shift(x, shift, axis, fill)` | `x` as it stands some places further along an axis, counted as `np.roll` counts: `Shift(x, 1)` has `x[i - 1]` at `i`. |
| `Scan(body, init, axis)` | Elements computed one from another: `prev = y[i] = body`, where the body reads the result before as `NDExpr.Prev`. |

```csharp
NDExpr x = signal;

// The differences and the slope of a signal: np.diff(x), and (x[2:] - x[:-2]) / (2 * h).
NDArray differences = np.evaluate(x - NDExpr.Shift(x, 1));
NDArray slope = np.evaluate((NDExpr.Shift(x, -1) - NDExpr.Shift(x, 1)) / (2 * h));

// One step of heat flowing through a plate, for the points inside it.
NDExpr u = plate;
NDArray inside = np.evaluate(u + 0.1 * (NDExpr.Shift(u, 1, 0) + NDExpr.Shift(u, -1, 0) + NDExpr.Shift(u, 1, 1) + NDExpr.Shift(u, -1, 1) - 4 * u));

// An exponential moving average, and how long the signal has been above its threshold.
NDArray average = np.evaluate(NDExpr.Scan(0.9 * NDExpr.Prev + 0.1 * x, init: signal[0]));
NDArray above = np.evaluate(NDExpr.Scan(NDExpr.Where(x > threshold, NDExpr.Prev + 1, 0), init: 0));

// A first-order filter reads the inputs and the outputs before.
NDArray filtered = np.evaluate(NDExpr.Scan(b0 * x + b1 * NDExpr.Shift(x, 1, fill: 0) - a1 * NDExpr.Prev, init: 0));
```

*Shift* without a `fill` leaves out the places at which something is missing. The whole elementwise expression around it is shortened together, operands that are not shifted included, so do not slice them yourself: `x - Shift(x, 1)` has one element less than `x`. A reduction ends the expression, so `Mean(x - Shift(x, 1))` is one number and `x - Mean(Shift(x, 1))` is as long as `x`. Nothing is copied: the kernel reads each operand through views, in vectors. With a `fill`, a number or an array, the result is as long as `x`, and the shifted array is computed first.

*Scan* goes along an axis, or without one over all elements in row-major order, like `np.cumsum`. `init` is what `Prev` is for the first element: a number, or an array with one value for each of the rows that are scanned side by side. The dtype is the one that the loop settles at: a number for `init` takes the dtype of the arrays, and nothing the body computes is narrowed. The body may hold anything elementwise, delegates among it, which are called in the loop's order; a reduction in it is computed before the loop starts, and cannot read `Prev`.

Along the last axis of a row-major array each element waits for the one before it, so a scan costs what its operations take one after the other: 1.7 ns an element for the average above. Along another axis the rows side by side are computed in vectors, in 0.4 ns. An expression with a scan takes about 3 µs to build, so a loop over short arrays keeps it, or its compiled handle.

**Unary - bitwise / logical / predicates.**

| Factory | Operator | SIMD | NumPy equivalent | Notes |
|---------|----------|:----:|------------------|-------|
| `BitwiseNot(x)` | `~x` | ✓ | `np.invert` / `np.bitwise_not` | Integer types only. |
| `LogicalNot(x)` | `!x` | - | `np.logical_not` | Returns 1 if `x == 0` else 0. Routes through `EmitComparisonOperation(Equal, outType)` - correct for all dtypes including Int64, Single, Double, Decimal (see [Behavioral notes](#behavioral-notes)). |
| `IsNaN(x)` | - | - | `np.isnan` | Returns 0/1 at output dtype. For integer types: always 0. |
| `IsFinite(x)` | - | - | `np.isfinite` | Returns 0/1 at output dtype. For integer types: always 1. |
| `IsInf(x)` | - | - | `np.isinf` | Returns 0/1 at output dtype. For integer types: always 0. |

**Comparisons** (produce numeric 0 or 1 at output dtype; scalar path only).

| Factory | Semantics | NumPy equivalent |
|---------|-----------|------------------|
| `Equal(a,b)` | `a == b` | `np.equal` |
| `NotEqual(a,b)` | `a != b` | `np.not_equal` |
| `Less(a,b)` | `a < b` | `np.less` |
| `LessEqual(a,b)` | `a <= b` | `np.less_equal` |
| `Greater(a,b)` | `a > b` | `np.greater` |
| `GreaterEqual(a,b)` | `a >= b` | `np.greater_equal` |

Unlike NumPy's comparison ufuncs (which return `bool` arrays), Tier 3C's single-output-dtype model collapses comparisons to `0 or 1` at the output dtype. This composes cleanly with arithmetic - e.g. ReLU becomes `(x > 0) * x`.

NaN semantics match IEEE 754: any comparison involving NaN produces 0 (false). `NaN == NaN → 0`, `NaN < 5 → 0`, `NaN >= 5 → 0`. To test for NaN, use `IsNaN(x)`.

**Call - invoke a supported .NET numeric method.** The escape hatch for math not in the node catalog. Scalar path only; parameters and results are the CLR types of the 15 dtypes.

| Factory | Semantics |
|---------|-----------|
| `Call<T1…Tn, TR>(Func<T1…Tn, TR> f, NDExpr a1, …)` | Typed generic overloads for arity 0–4. Accept method groups without cast (`NDExpr.Call(Math.Sqrt, x)`, `NDExpr.Call(Math.Pow, x, y)`). |
| `Call(Delegate func, params NDExpr[] args)` | Catch-all for pre-constructed delegates. Use when the arity exceeds 4 or when the typed overload is ambiguous. |
| `Call(MethodInfo staticMethod, params NDExpr[] args)` | Invoke a reflection-obtained static method. |
| `Call(MethodInfo instanceMethod, object target, params NDExpr[] args)` | Invoke a reflection-obtained instance method against `target`. |

In `np.evaluate`, a call whose arguments read no array (`x + NDExpr.Call(f, k)` with a 0-d `k`, or a method without arguments) runs once per evaluation and gives one number, as `x + f(k)` does in NumPy. For a value per element, pass an array.

See [Call - invoke supported .NET numeric methods](#call---invoke-supported-net-numeric-methods) below for what the kernel runs, auto-conversion rules, supported signatures, performance envelope, and overload-disambiguation guidance.

##### Operator overloads

An expression tree reads like ordinary C#:

```csharp
// (a + b) * c + 1
var linear = (NDExpr.Input(0) + NDExpr.Input(1)) * NDExpr.Input(2) + NDExpr.Const(1.0f);

// ReLU via comparison × input
var relu = (NDExpr.Input(0) > 0f) * NDExpr.Input(0);

// Clamp with no named method call
var clamped = NDExpr.Min(NDExpr.Max(NDExpr.Input(0), NDExpr.Const(0f)), NDExpr.Const(1f));

// Over arrays: one cast at the head is enough, and the other operand can be anything an array's operator takes.
NDArray kept = np.evaluate(NDExpr.Where(((NDExpr)a > b) & (names != "n/a"), a, 0));
```

Every operator builds the node of its NumPy function: `+ - * / %`, `& | ^`, `<< >>`, the comparisons `< > <= >= == !=`, and the unary `- + ~ !`. The other operand is an expression, an array, a matrix, a string or any C# number, on either side.

- `==` and `!=` compare elements, as an array's do. For text beside numbers they answer that every element differs, where `NDExpr.Equal` raises NumPy's `TypeError`.
- `null` is Python's `None` to a comparison: `expr == null` is `False` for every element, and `expr < null` raises NumPy's `TypeError` when it is evaluated. Ask `expr is null` whether there is an expression; `if (expr == null)` does not compile.
- A C# number has the dtype it has beside an array: `int`, `long`, `double` and `Complex` are Python's numbers and adopt the array's dtype (`uint8 + 2` is `uint8`), and where the array is of a lower kind the narrower types keep their width (`uint8 * 0.5f` is `float32`, `uint8 * 0.5` `float64`). Numbers alone have their own types: `NDExpr.Sqrt(0.5f)` is a `float32`, and so is `(NDExpr)0.5f * 2`, because Python's number takes the other's dtype. `Half`, `char` and `decimal` promote like an array of their dtype.
- A number may change from call to call without compiling anything: `np.evaluate((NDExpr)w - rate * g)` has one kernel for every `rate`. Only an integer that divides or shifts is compiled in (`x % k`, `x << k`), which makes the division two to six times faster; pass one that changes as a 0-d array.
- An operator belongs to the class of its operands, as in NumPy. `(NDExpr)m * a` of an `NDMatrix` is the matrix product, and the comparisons, `+`, `*` and `%` of an `NDCharArray` are its own: `==` ignores trailing blanks. The functions stay element by element for every class: `np.multiply(expr, m)`, `np.equal(expr, text)`. What counts is the array and not the type of the variable that holds it, so a matrix in an `NDArray` variable multiplies as a matrix here, where C#'s `a * b` goes by the variables.
- Two spellings do not compile. `2 << expr`, because C# wants the left operand of a shift to be the declaring type: write `(NDExpr)2 << expr`. And an operator between an expression and an `NDCharArray`, which takes any object on its other side: write `(NDExpr)c`.

##### Call - invoke supported .NET numeric methods

The DSL's built-in catalog covers most element-wise math. `Call` is the escape hatch for supported numeric user-defined activations, BCL helpers without a dedicated node (for example `Math.BitDecrement`/`Math.CopySign`), plugin methods discovered through reflection, and captured-state logic. It trades SIMD for flexibility, but it is not arbitrary managed interop.

Parameters and results are the CLR types of NumSharp's 15 dtypes, `SByte`, `Half` and `Complex` included. `void`, reference types, by-ref parameters, and other structs are refused when the `CallNode` is constructed.

**One node, four factory shapes.** All four factories construct the same `CallNode`, which picks the most direct way to run the function:

| You pass | The kernel runs |
|----------|-----------------|
| A static method: `Math.Sqrt`, any method group | The method: `call <methodinfo>` |
| A lambda, a closure, a delegate to an instance method | The method, on the object C# made for it: `call <methodinfo>` |
| A `MethodInfo` and a target | The method on the target, an override if it has one: `callvirt <methodinfo>` |
| Any other delegate: one with several handlers, one from `Expression.Compile()` | The delegate: `callvirt Invoke` |

**Static methods.**

```csharp
// Func<T...> overload: compiler infers delegate signature, no cast needed
// for non-overloaded methods.
NDExpr.Call(Math.Sqrt,   NDExpr.Input(0));
NDExpr.Call(Math.Pow,    NDExpr.Input(0), NDExpr.Input(1));
NDExpr.Call(MathF.Tanh,  NDExpr.Input(0));

// MethodInfo overload: useful when reflecting.
var mi = typeof(Math).GetMethod("BitIncrement", new[] { typeof(double) });
NDExpr.Call(mi, NDExpr.Input(0));
```

The JIT may inline the target when it's small and visible.

**Lambdas and closures.**

```csharp
Func<double, double> swish = x => x / (1.0 + Math.Exp(-x));
NDExpr.Call(swish, NDExpr.Input(0));

// In place, over whatever the method has at hand.
double scale = 0.5;
NDExpr.Call((double x) => x * scale, NDExpr.Input(0));

// A pre-constructed delegate of any type.
Delegate d = swish;
NDExpr.Call(d, NDExpr.Input(0));
```

A lambda is an instance method to C#, and the kernel calls that method, so it costs what a static method costs.

**Instance methods found by reflection.**

```csharp
class Activations
{
    public double Temperature { get; set; }
    public double Softmax(double x) => Math.Exp(x / Temperature);
}

var inst = new Activations { Temperature = 1.5 };
var mi = typeof(Activations).GetMethod("Softmax");

NDExpr.Call(mi, inst, NDExpr.Input(0));
```

**The object is an input of the evaluation.** The closure, the target or the delegate belongs to the expression, as an array does. Each evaluation hands it to the kernel, which loads it once, before its first element:

- Closures of one lambda run one compiled kernel, each over its own captures. A method that builds `NDExpr.Call((double v) => v * scale, x)` whenever it runs compiles it once.
- Captured state is read while the kernel runs, so a new `inst.Temperature` or `scale` shows in the next evaluation of a kept expression.
- Nothing but the expression keeps the object alive.

**Auto-conversion at the call boundary.**

The node respects the DSL's single-output-dtype invariant:

```
        ctx.OutputType        param dtype       return dtype      ctx.OutputType
  ┌──────────────────┐  ┌─────────────┐   ┌───────────────┐   ┌──────────────────┐
  │ args evaluated   │─▶│ convert via │──▶│ method runs   │──▶│ convert via      │
  │ in outputType    │  │ EmitConvertTo│   │               │   │ EmitConvertTo    │
  └──────────────────┘  └─────────────┘   └───────────────┘   └──────────────────┘
```

So `NDExpr.Call(Math.Sqrt, Input(0))` with an `Int32` input and a `Double` output works end-to-end: the int gets loaded, converted to double at `InputNode`, arrives at the call as double (no further conversion needed for a `Double` param), `Math.Sqrt` runs, the double return flows out to the `Double` output slot. Flip the output dtype to `Single` and you'd get an extra `Conv_R4` after the call.

**Overload disambiguation.**

Non-overloaded static methods bind to the typed `Func<...>` overload via method-group conversion - no cast needed:

```csharp
NDExpr.Call(Math.Sqrt, x);        // ✓ Func<double,double>
NDExpr.Call(Math.Cbrt, x);        // ✓ same
NDExpr.Call(MathF.Tanh, x);       // ✓ Func<float,float>
NDExpr.Call(Math.Pow, x, y);      // ✓ Func<double,double,double>
```

Methods with multiple overloads (same name, different signatures) need a cast to disambiguate which one you want:

```csharp
// ERROR: 'Math.Abs' has 9 overloads.
// NDExpr.Call(Math.Abs, x);
//                ^^^^^^^^
// CS0121: The call is ambiguous between ...

// Cast to the concrete Func<...> you want:
NDExpr.Call((Func<double, double>)Math.Abs, x);       // ✓ picks Math.Abs(double)
NDExpr.Call((Func<float, float>)MathF.Abs,  x);       // ✓ picks MathF.Abs(float)
NDExpr.Call((Func<long, long>)Math.Abs,     x);       // ✓ picks Math.Abs(long)
```

Alternatively, use the `MethodInfo` overload to pick by signature explicitly:

```csharp
var mi = typeof(Math).GetMethod(nameof(Math.Abs), new[] { typeof(double) });
NDExpr.Call(mi, x);  // unambiguous - the MethodInfo is already picked
```

**Thread safety.**

Several threads can evaluate the same expression at once, and a function may evaluate another expression: every evaluation has its own operands and objects. The function itself must be safe for the threads that run it. The inner-loop cache publishes with `ConcurrentDictionary.GetOrAdd`, whose value factory is allowed to run more than once under contention; multiple equivalent DynamicMethods may be compiled transiently and only one is retained.

**Performance envelope.**

A call costs what the function costs. What you give up is SIMD. Nanoseconds per element over 100,000 values, for a square root and for Swish, `x / (1 + exp(-x))`:

| | `float64` root | `float64` Swish | `float32` root | `float32` Swish |
|---|---|---|---|---|
| Built-in nodes | 0.65 | 3.5 | 0.17 | 0.73 |
| Static method, lambda | 3.8 | 3.5 | 2.7 | 2.3 |
| Closure, `MethodInfo` with a target | 4.7 | | | |
| `Expression.Compile()` | 4.0 | 3.8 | | |

The `float64` exponential runs element by element either way, so there a call keeps up with the nodes; the `float32` one has a vector form.

##### Type discipline

Every intermediate value flows through the output dtype: `Input(i)` loads the i-th operand's dtype and auto-converts (via `EmitConvertTo`) to the output dtype; constants are emitted directly in the output dtype. This **single-type intermediate invariant** keeps the DSL simple - you don't need to reason about mixed-type arithmetic inside the tree.

**Concrete example - integer to float promotion.**

```csharp
// Input is int32, output is float64. The DSL handles the promotion automatically.
var a = np.array([1, 4, 9, 16, 25]);
var r = np.empty(new Shape(5), np.float64);

using var iter = NDIterRef.MultiNew(2, new[] { a, r }, ...);
iter.ExecuteExpression(NDExpr.Sqrt(NDExpr.Input(0)),
    inputTypes: new[] { NPTypeCode.Int32 }, outputType: NPTypeCode.Double);
// r = [1.0, 2.0, 3.0, 4.0, 5.0]
```

What the emitted IL does per element: load `int32`, `Conv_R8` (promote to double), call `Math.Sqrt(double)`, store `double`. The conversion is emitted at the `Input` node, not at the `Sqrt` node - all subsequent operations see the output-dtype value.

**SIMD gate.** The vector path is enabled only when **every** input dtype equals the output dtype (so a single `Vector<T>` instantiation covers the whole tree) **and every node in the tree has a SIMD emit**. If any node lacks a SIMD path, the whole compilation falls back to scalar - the same values, one element at a time. For mixed-dtype work you're in the scalar loop regardless.

##### SIMD coverage rules

A node's `SupportsSimd` determines whether Tier 3C emits the vector body:

- **Yes:** `Input`, `Const`, the four arithmetic binary ops (`+ - * /`), the three bitwise binary ops (`& | ^`), and the unary ops `Negate`, `Abs`, `Sqrt`, `Floor`, `Ceil`, `Square`, `Reciprocal`, `Deg2Rad`, `Rad2Deg`, `BitwiseNot`.
- **No:** `Mod`, `Power`, `FloorDivide`, `ATan2`, `Min`/`Max`/`Clamp`/`Where`, all comparisons, `Round`, `Truncate` (no net8 SIMD method), all trig (except `Deg2Rad`/`Rad2Deg`), all log/exp, `Sign`, `Cbrt`, `LogicalNot`, predicates (`IsNaN`/`IsFinite`/`IsInf`), `Call` (user methods are always scalar - there is no vectorization path for arbitrary managed calls).

**Predicate / LogicalNot result handling.** Predicates (`IsNaN`/`IsFinite`/`IsInf`) and `LogicalNot` emit an I4 0/1 on the stack, not a value of the output dtype. `UnaryNode` detects these ops and inserts a trailing `EmitConvertTo(Int32, outType)` so the factory's final `Stind` matches. `LogicalNot` in particular routes through `EmitComparisonOperation(Equal, outType)` with an output-dtype zero literal: the `Ldc_I4_0 + Ceq` sequence is correct only for I4-width values (bool/byte/int16/int32), so the typed-zero comparison is what makes the result correct for Int64, Single, Double, and Decimal too.

A tree's `SupportsSimd` is true only if **every** node in it does. One unsupported node demotes the whole tree to scalar-only: the kernel then computes one element at a time. `np.evaluate` decides node by node instead; see [General expression fusion](#general-expression-fusion---npevaluate).

##### Caching and auto-keys

Pass `cacheKey` to share the compiled delegate across iterators; omit it and the compiler auto-derives one from the tree's structural signature plus input/output dtypes. Actual examples (verified against `NDExpr.AppendSignature`):

```
NDExpr:Add(Multiply(In[0],Const1[2]),Const1[3]):in=Int32:out=Int32
NDExpr:Sqrt(Add(Square(In[0]),Square(In[1]))):in=Single,Single:out=Single
NDExpr:Where(CmpGreater(In[0],Const1[0]),In[0],Multiply(Const3[3FB999999999999A],In[0])):in=Double:out=Double
NDExpr:Min(In[0],In[1]):in=Int32,Int32:out=Int32
NDExpr:IsNan(In[0]):in=Double:out=Double
NDExpr:LogicalNot(In[0]):in=Double:out=Double
NDExpr:BitwiseNot(In[0]):in=Int32:out=Int32
NDExpr:Mod(In[0],Const1[3]):in=Double:out=Double
NDExpr:Sqrt(In[0]):in=Int32:out=Double           ← int input, double output
NDExpr:Multiply(Multiply(In[0],In[1]),@1):in=Double,Double:out=Double     ← one node read twice: its position
NDExpr:Call0[System.Math.Sqrt#100664875@<guid>](In[0]):in=Double:out=Double
```

Enum names appear verbatim (e.g. `Multiply`, not `Mul`; `IsNan`, not `IsNaN` - the enum is spelled `IsNan`).

Two trees with identical structure and types get the same auto-derived key and share a cached kernel. Each node class contributes a distinct signature prefix:

| Node class | Signature fragment |
|------------|--------------------|
| `InputNode` | `In[i]` |
| `ConstNode` | `Const<kind>[value]`: digits for an integer, the bits in hexadecimal for a float; `t<dtype>` before the bracket for a C# type other than int, long and double |
| `BinaryNode` | `<BinaryOp>(L,R)` (e.g. `Add(...)`, `Mod(...)`, `ATan2(...)`) |
| `UnaryNode` | `<UnaryOp>(C)` (e.g. `Sqrt(...)`, `IsNan(...)`, `BitwiseNot(...)`) |
| `ComparisonNode` | `Cmp<Op>(L,R)` (e.g. `CmpEqual(...)`, `CmpGreater(...)`) |
| `MinMaxNode` | `Min(L,R)` or `Max(L,R)` |
| `WhereNode` | `Where(C,A,B)` |
| `CallNode` | `Call<kind>[<declaringType>.<name>#<metadataToken>@<moduleGuid>](args)` - for a method that needs an object, additionally `,#<number of the object>` |

> **Constant value sensitivity.** A raw kernel holds its constants: `x + 1` and `x + 2` are two kernels with two keys. If the number changes, pass it as an input (a 0-d `NDArray` or a broadcast view). `np.evaluate` and the handles of `expr.Compile()` do that by themselves: there a literal is an input of the evaluation, and one kernel serves every value.

##### Memory model and lifetime

Compiled kernels stay until there are thousands of them, functions live as long as the expression that calls them, and operands as long as the iterator. That explains the steady-state memory profile of a Tier 3C-heavy program.

**1. Compiled kernels (`_fusedLoopCache`).**

Every unique `(structural signature, inputTypes, outputType)` triple has one kernel in a process-wide `ConcurrentDictionary<string, NDInnerLoopFunc>` keyed by the cache-key string. It is one `DynamicMethod` for each memory pattern the calls have had (contiguous, strided, one operand repeated, ...), compiled when a call first needs it. Under first-use contention more than one equivalent kernel may be made, but only one is published. The tree nodes are garbage once the methods are compiled.

Typical memory profile:
- A formula takes 25 to 50 KB, most of it the runtime's own for a dynamic method.
- Typical application: a few dozen unique expressions → 1-2 MB of steady-state cache.
- Worst case: a process that keeps inventing formulas. The cache is cleared when `np.evaluate` has seen 4,096 of them, or when it holds 8,192 kernels; a kernel that a handle or a caller still has lives on, and one that is needed again is compiled again.

To inspect or reset during tests:
```csharp
GeneratedDelegates.InnerLoopCount;        // count of compiled kernels (public)
GeneratedDelegates.ClearInnerLoop();  // internal - wipe for fresh-start testing
```

`ClearInnerLoop` is `internal`, so a script needs the `AssemblyName=NumSharp.DotNetRunScript` override to call it.

**2. The functions a `Call` runs.**

The expression holds the closure or the target, and a kernel holds neither. When the expression becomes garbage, so does the function with everything it captured, arrays included. A closure per call is an ordinary short-lived object.

**3. NDArrays referenced by the iterator.**

Orthogonal to Tier 3C, but worth mentioning in the same section for completeness: `NDIterRef` holds a managed `NDArray[]` field so the operands' backing memory isn't collected mid-iteration. The field is released when you `Dispose()` the ref - the `using var iter = ...` pattern handles this automatically. Forgetting to dispose keeps the NDArrays alive for however long the iterator lives.

**A library of functions.**

Activations and other per-element functions are static methods of a class, passed by name:

```csharp
static class MyActivations
{
    public static double Swish(double x) => x / (1.0 + Math.Exp(-x));

    public static double GELU(double x)
        => 0.5 * x * (1.0 + Math.Tanh(Math.Sqrt(2.0 / Math.PI) * (x + 0.044715 * x * x * x)));
}

var swished = NDExpr.Call(MyActivations.Swish, NDExpr.Input(0));
var gelud   = NDExpr.Call(MyActivations.GELU,  NDExpr.Input(0));
```

##### Validation and errors

The DSL fails fast at tree-construction time for structural errors and at compile time for type-mismatch or arity errors:

| Error condition | Where | Exception |
|----------------|-------|-----------|
| `NDExpr.Input(-1)` | Factory | `ArgumentOutOfRangeException` |
| `NDExpr.Sqrt(null)` | Node constructor | `ArgumentNullException` |
| `NDExpr.Add(null, x)` / `Add(x, null)` | Node constructor | `ArgumentNullException` |
| `ExecuteExpression(expr, null, outType)` | Bridge entry | `ArgumentNullException` |
| `ExecuteExpression(expr, inputTypes, outType)` with too-few inputs vs operand count | Bridge entry | `ArgumentException` |
| `Input(5)` when tree compiled with 2 inputs | Compile-time IL emission | `InvalidOperationException` - message: `"Input(5) out of range; compile provided 2 inputs."` |
| Tree calls a vector-only path on a non-SIMD type (shouldn't happen via public API) | Compile-time | `NotSupportedException` |

Runtime errors depend on the op and dtype:

- `Divide` / `Mod` / `FloorDivide` with a zero integer divisor → `DivideByZeroException` from the CLI. Float division by zero produces `±Infinity` / `NaN` per IEEE 754, no exception.
- `Power(neg, fractional)` → `NaN` via `Math.Pow`, no exception.
- Overflow during `Conv_*` from a float that's outside the target integer range → silently wraps or saturates per the CLI's conv opcode semantics (matches `unchecked {}` casts in C#). Use `Conv_Ovf_*` if you need checked behavior - not exposed through the DSL.

##### Behavioral notes

Non-obvious but permanent behaviors of the DSL:

- **NaN propagation in `Min`/`Max` matches `np.minimum`/`np.maximum`, not `np.fmin`/`np.fmax`.** If you need NaN-skipping min/max, compose with `IsNaN` and `Where`:
  ```csharp
  // fmin(a, b): return non-NaN if one is NaN, else min
  var fmin = NDExpr.Where(NDExpr.IsNaN(a),
      b,
      NDExpr.Where(NDExpr.IsNaN(b), a, NDExpr.Min(a, b)));
  ```

- **`Mod` doesn't match C# `%` for negative operands.** C# truncates toward zero (`-10 % 3 == -1`); NumPy (and `NDExpr.Mod`) floor toward negative infinity (`-10 mod 3 == 2`). This matches Python `%`.

- **Integer division by zero throws.** `Divide(int_arr, int_arr_with_zero)` raises `DivideByZeroException` at runtime. Float division is silent (produces `±Infinity`/`NaN`).

- **Constants widen to the output dtype.** `NDExpr.Const(1_000_000_000) + NDExpr.Input(0)` where the output is `Byte` will emit `Ldc_I4 1000000000` followed by `Conv_U1` - the billion wraps to a small byte. The DSL won't check that the constant fits; you get silent truncation.

- **Bitwise ops require integer output dtype.** `NDExpr.Input(0) & NDExpr.Input(1)` with `outputType = Double` is a malformed tree - `EmitScalarOperation(BitwiseAnd, Double)` doesn't emit `And` for floats. You'll get an `InvalidOperationException` or unverifiable IL at compile time. Use an integer output dtype, or convert through `BitwiseNot`/`BitwiseAnd` in integer land and cast to float separately.

- **`LogicalNot` is `x == 0`, not `x != 0`.** It returns 1 when the input is zero and 0 otherwise. Same as Python's `not` applied to a numeric value. If you want "non-zero as 1", use `NDExpr.NotEqual(x, NDExpr.Const(0))`.

- **Input dtype mismatch is silent.** If your `inputTypes[]` says `Int32` but the actual NDArray operand is `Int16`, the kernel reads 4 bytes starting at the int16 pointer - garbage. The iterator's buffer/cast machinery only kicks in with `BUFFERED | NPY_*_CASTING`. For ad-hoc Tier 3C use, make sure `inputTypes[i]` matches the actual NDArray dtype, or run the iterator with casting flags.

- **Comparisons in non-float arithmetic can be off-by-one.** For integer-output trees, `NDExpr.Greater(x, Const(0.5))` with `x` as `Int32` will compare two integers - `Const(0.5)` gets emitted as `Ldc_I4 0`, because a literal of a raw kernel is converted to the output dtype's CLI type. `Greater(int_x, 0)` is rarely the intended comparison. Use an explicit `Const(1)` with the correct integer threshold, or change the output dtype to a float.

- **`Where` duplicates both branches in IL.** The true-branch IL and false-branch IL are emitted sequentially with a `br` skipping the false side when cond is true. Deeply-nested `Where`s quadruple IL size (1 → 2 → 4 → 8 branches). For more than ~10 levels of nesting, consider flattening with a lookup table via Tier 3B.

- **`Call` reads captured state when it runs.** `NDExpr.Call((double v) => v * scale, x)` multiplies by the value `scale` has during the evaluation, so a kept expression follows the variable.

- **`Call` runs every handler of a delegate** and returns what the last one returned, as `Invoke` does.

- **Two `Call`s in one expression take turns, element by element.** NumPy's statements would call the one for every element and then the other. Where the two share a state, a random generator or a counter, write them as two expressions of one `np.evaluate`: those are called one after the other.

- **`Call` method-group ambiguity.** `NDExpr.Call(Math.Abs, x)` fails to compile because `Math.Abs` has nine overloads (`double`, `float`, `int`, `long`, etc.) and the compiler can't pick one. Cast to the specific `Func<...>` you want: `NDExpr.Call((Func<double, double>)Math.Abs, x)`. Single-overload methods like `Math.Sqrt`, `Math.Cbrt`, `Math.Log` bind without cast.

- **`Call` runs at scalar speed.** A managed method call per element forfeits SIMD. Use `Call` for math the DSL doesn't expose (user-defined activations, `MathNet.Numerics` routines, lookup tables via a method), not for things like `Sqrt` where `NDExpr.Sqrt(x)` is the right answer.

- **`Call` return type widening is lossy for NaN.** If a delegate returns `int` and the tree output is `double`, `Math.Floor(NaN) = NaN` gets cast to `int` (yielding `0` or some CPU-dependent value), which widens back to the float representation of that integer. NaN information is lost across integer-returning calls. Match return dtype to output dtype when NaN correctness matters.

##### Debugging compiled kernels

Tier 3C kernels are `DynamicMethod` delegates - you can't step into their IL with a debugger as-is. What you *can* do:

- **Print the expression.** `expr.ToString()` is the NumPy statement it stands for, e.g. `np.where(in0 > 0, in0, 0.1 * in0)`; a debugger shows it beside the variable.
- **Inspect the kernel cache.** `GeneratedDelegates.InnerLoopCount` (public) gives you a count. `GeneratedDelegates.ClearInnerLoop()` (internal; needs `[InternalsVisibleTo]` or a `dotnet_run` script with `AssemblyName=NumSharp.DotNetRunScript`) lets you force recompilation in a test.
- **Print the auto-derived cache key.** Create a buffer with `var sb = new StringBuilder();` and call `node.AppendSignature(sb);`. The printed signature is exactly what goes into the cache key - useful for diagnosing "why aren't these two trees sharing a kernel?". For `Call` nodes in particular, the signature includes `MetadataToken` and `ModuleVersionId` - if those differ across two calls of what you thought was the same method, the compiler loaded the method from different assemblies or modules.
- **Reduce to a minimal tree.** If a compiled kernel misbehaves, isolate the failing subtree by compiling just that fragment against a tiny input (1-3 elements). `ExecuteExpression` on a 3-element array still exercises the scalar path; crashes become reproducible in a few lines.
- **Watch the output dtype.** `ExecuteExpression` expects `outputType` to match the output NDArray's dtype. If they disagree, the kernel reads/writes wrong byte counts. Double-check both.
- **Diagnose "method group ambiguous" errors.** If you see `CS0121: The call is ambiguous between the following methods` when writing `NDExpr.Call(Math.X, ...)`, the method has multiple overloads (e.g. `Math.Abs` has 9). Cast to the specific `Func<...>` you want, or use the `MethodInfo` overload with an explicit parameter-types array to `GetMethod`.
- **Diagnose "Method X returns void"** errors - you passed a method with no return value to `Call`. Tier 3C requires every node to contribute a value to the output dtype.
- **Diagnose "Target is X, method declares Y"** errors - your instance `MethodInfo` call received a target that isn't an instance of the method's declaring type. Confirm both the method and the target came from the same type, especially if you're reflecting across a plugin boundary.
- **Enable IL dumps** by emitting into a persistent assembly instead of `DynamicMethod` - not a supported build configuration, but `ILKernelGenerator.InnerLoop.cs` is a single partial file you can modify in a workspace-only diff if you need to dump bytes during development.

##### When to use Tier 3C

Reach for Tier 3C when a fused/custom rectangular elementwise operation fits the DSL. The catalog covers arithmetic, bitwise, rounding, transcendentals, predicates, comparisons, `Min`/`Max`/`Clamp`/`Where`, and common compositions without caller-authored IL. SIMD is an all-or-nothing property of the tree, so measure the compiled route; drop to Tier 3B when you need a vector emitter the DSL lacks or need to support one of `Call`'s excluded signature dtypes.

**Decision tree: which tier do I need?**

```
Does an existing production route already implement the op?
  yes → extend that route; do not replace its layout/dtype gates with a helper by name alone.
  no ↓

Can I express it as a tree of DSL nodes (Add, Sqrt, Where, Exp, etc.)?
  yes → Tier 3C. Fused, SIMD-or-scalar automatic, no IL.
  no ↓

Is the missing piece a supported BCL/user numeric method signature?
  yes → Tier 3C with Call. Scalar but fused.
  no ↓

Do I need V256/V512 intrinsics the DSL doesn't wrap (Fma, Shuffle, ...)?
  yes → Tier 3B. Hand-write the vector body; factory wraps the shell.
  no ↓

Is the loop shape non-rectangular (gather/scatter, cross-element deps)?
  yes → Tier 3A. Emit the whole inner-loop IL yourself.
```

**Caching is shared across the three custom tiers only.** Tier 3A/B/C write into the same `_innerLoopCache` inside `DirectILKernelGenerator.InnerLoop.cs`; the whole-array helper families use other dictionaries. The first custom compile for a key emits/JITs, and later calls with that key return the cached `NDInnerLoopFunc`. `GeneratedDelegates.InnerLoopCount` exposes this custom-inner-loop cache size.

---

## Path Detection

`DetectExecutionPath()` serves the whole-array mixed-type/comparison helper family. It looks at the iterator *after* coalescing and negative-stride flipping, and picks:

```text
if (CONTIGUOUS flag set)                                return SimdFull;
if (NDim == 0)                                          return SimdFull;
if (op1 is scalar AND op0 is contiguous)                return SimdScalarRight;
if (op0 is scalar AND op1 is contiguous)                return SimdScalarLeft;
if (every operand's innermost stride ∈ {0, 1})          return SimdChunk;
otherwise                                               return General;
```

"Scalar" here means every stride is 0 across every dimension - the operand is a 0-d array or a fully broadcasted view. "Contiguous" uses the standard backward stride check.

The resulting `ExecutionPath` is baked into the `MixedTypeKernelKey`:

```csharp
var key = new MixedTypeKernelKey(LhsType, RhsType, ResultType, Op, Path);
```

Different paths get different whole-array IL. `SimdFull` emits a flat 4×-unrolled SIMD loop. `SimdScalarRight`/`Left` splat a stride-0 operand. `SimdChunk` processes a unit/zero-stride inner dimension inside an outer coordinate loop. `General` performs coordinate-based iteration. This is distinct from Tier 3B's runtime byte-stride check inside a cached `NDInnerLoopFunc`.

Do not confuse this with `NDIterPathSelector.SelectPath` in `NDIterKernels.cs`. That older selector returns a different `NDIterExecutionPath` enum, its buffered executor still contains TODO transfer hooks, and it has no call sites. `NDIterRef.DetectExecutionPath` is the active helper selector.

---

## Production consumers and legacy surfaces

The iterator is broader than `np.nditer`, and production code does not enter through one universal method:

| Consumer family | Representative files | Entry shape |
|-----------------|----------------------|-------------|
| Elementwise binary/compare/unary/out/shift | `DefaultEngine.BinaryOp.cs`, `CompareOp.cs`, `UnaryOp.cs`, `UfuncOut.cs`, `Default.Shift.cs` | Usually `NDIterRef.MultiNew(EXTERNAL_LOOP, ...)` + Tier 3B `ExecuteElementWise*`; direct contiguous bypasses stay outside NDIter |
| Fused evaluation | `DefaultEngine.Evaluate.cs` | `AdvancedNew`/`MultiNew` + compiled expression/inner-loop kernels |
| Reductions and scans | `DefaultEngine.ReductionOp.cs`, `Default.Reduction.{Add,CumAdd,Nan}.cs`, `Default.All.cs`, `Default.Any.cs` | `ExecuteReduction`, `ExecuteReducing`, `ForEach`, `NewReduce`, or dedicated axis iterators depending dtype/layout |
| Selection/indexing/sorting | `np.where.cs`, `Default.BooleanMask.cs`, `Default.NonZero.cs`, `AxisSort.cs` | Chunk `ForEach`/reducing kernels where a direct whole-array kernel does not fit |
| Copy/cast/fill/pad/concatenate | static `NDIter.Copy`/`CopyAs`, called by `np.copyto`, `NDArray.fill`, `np.pad`, `np.concatenate`, storage cloning/casting | Separate static copy-state core with contiguous, strided-IL, scalar-cast, broadcast, and overlap-temporary tiers |
| Other focused consumers | `np.diff.cs`, `NDArray.byteswap.cs`, `np.nan{mean,var,std}.cs` | Lean Tier 3B or chunk/reducing routes tailored to operation semantics |

Three older surfaces remain for compatibility or experiments:

- Static `NDIter.CreateCopyState`/`CreateReductionState` and helpers are used by the copy core; they are a smaller state model than full `NDIterRef.AdvancedNew`.
- `NDIterInnerLoopFunc` (declared in `NDIter.cs`) and `NDInnerLoopFunc` (declared in `NDIter.Execution.cs`) have the same signature but are distinct delegate types. New chunk code uses `NDInnerLoopFunc`.
- `INDIterKernel`, `NDIterPathSelector`, and `NDIterExecution` in `NDIterKernels.cs` are unused legacy scaffolding, not an alternative production backend.

---

## Fused kernels in production

Here, **fused** means that one kernel evaluates multiple array operations before it stores a result, or evaluates an elementwise expression while accumulating its reduction. It does **not** merely mean that the CPU happened to use a fused multiply-add instruction. The useful property is fewer full-array passes and no intermediate `NDArray` for values such as `a * b` or `a - b`.

There are two production shapes:

1. **General expression fusion** through `np.evaluate`: an `NDExpr` tree is typed with NumPy rules and compiled to one cached `NDInnerLoopFunc`, then `NDIterRef` supplies its broadcast/layout-aware chunks.
2. **Specialized fusion** inside an API such as contiguous `np.diff` or `np.asarray_chkfinite`: a purpose-built kernel combines the exact passes that operation needs. Some of these use `NDIterRef`; others are whole-array kernels whose own layout gate is cheaper.

That distinction matters when reading benchmark results. The dedicated fusion benchmark compares the same NumSharp expression **with and without** fusion. The unified API benchmark compares NumSharp with NumPy and may include other differences besides fusion.

### General expression fusion - `np.evaluate`

`np.evaluate` is a NumSharp extension (the closest NumPy-ecosystem analogue is `numexpr.evaluate`). The public API binds embedded `NDArray` leaves, `DefaultEngine.Evaluate` resolves each expression node's NumPy/NEP50 dtype, and `NDExpr.CompileNumPy` emits the cached inner loop. The elementwise route then executes it as:

```text
NDExpr tree
  → bind each repeated NDArray once
  → infer every node's NumPy dtype
  → compile/cache one NDInnerLoopFunc
  → NDIterRef.MultiNew(EXTERNAL_LOOP | COPY_IF_OVERLAP, ...)
  → iter.ForEachRun(kernel)
```

The result is laid out the way NumPy lays out its own statement's result. With the default `order='K'` a fresh elementwise result follows NpyIter's K order over the operands: C for C operands, F for F operands (a broadcast or 0-d operand beside them abstains), the shared permutation of a transposed operand set, C on a conflict. An axis reduction keeps its child's memory order for the remaining axes, and with `keepdims` its result owns its data, as `np.sum` does. `argmax` / `argmin` results are C-ordered.

These are real expressions from `benchmark/fusion/evaluate_bench.cs`:

```csharp
// Multiply and add without materializing a*b.
NDArray mulAdd = np.evaluate((NDExpr)a * b + c);

// Four arithmetic nodes, but still one output pass and no a-b / a+b temporaries.
NDArray normalized = np.evaluate(
    (NDExpr.Arr(a) - b) / (NDExpr.Arr(a) + b));

// The multiply and scalar reduction share one pass; a*b is never allocated.
NDArray dotLike = np.evaluate(NDExpr.Sum((NDExpr)a * b));

// Per-node typing preserves the equivalent NumPy promotion: int32 * weak int,
// then addition with float64, all inside the compiled kernel.
NDArray mixed = np.evaluate((NDExpr)ai * 2 + c);

// A caller-owned result removes the fused path's result allocation as well.
NDArray output = np.empty_like(c);
np.evaluate((NDExpr)a * b + c, @out: output);
```

NumPy's functions build expressions as well. Convert an array once, at the head, and the formula reads as it does in NumPy:

```csharp
NDExpr x = a, y = b;
NDArray length = np.evaluate(np.sqrt(np.square(x) + np.square(y)));
NDArray scores = np.evaluate((x - np.mean(x, axis: 0)) / np.std(x, axis: 0));
NDArray logs = np.evaluate(np.where(x > 0, np.log(x), 0));
NDArray colors = np.evaluate(np.take(palette, np.astype(np.clip(x, 0, 255), np.uint8), axis: 0) * 0.5);
```

The conversion matters. `np.evaluate(a * b + c)` over arrays compiles too, but C# computes `a * b + c` before the call: the temporaries are made, and only the copy is left for `np.evaluate`. The analyzer in the NumSharp package reports such a line as [NDW032](numsharp-build-compiler.md#ndw032) and says where the cast belongs.

Every function of `np` and `np.strings` that has a node takes an expression, with the parameters it has over arrays. What belongs to a whole evaluation is left to `np.evaluate`: `out`, and the `where` and `dtype` of a ufunc. A call without an expression computes an array, as ever, and one expression anywhere among the operands makes an expression: `np.maximum(0, x)`, `np.where(mask, x, 7)`. What a reduction or a running total works on has to be the expression itself, so the mean of an array under a mask that is an expression is `np.mean((NDExpr)a, where: x > 0)`.

`np.evaluate` compiles an expression on its first call and finds the compiled code again for every expression of the same form, so writing the formula inside a loop is cheap. A loop that keeps its arrays can also keep the compiled handle. It reads what the arrays hold at each call and takes the same keywords:

```csharp
CompiledExpression step = ((NDExpr)weights - rate * (NDExpr)gradient).Compile();
for (int i = 0; i < steps; i++)
{
    ComputeGradient(@out: gradient);
    step.Evaluate(@out: weights, where: trainable);   // the elements the mask leaves out are not touched
}

// Over arrays that change from call to call, by position:
CompiledExpression axpy = (NDExpr.Input(0) * NDExpr.Input(1) + NDExpr.Input(2)).Compile(np.float64, np.float64, np.float64);
NDArray y = axpy.Evaluate(new[] { a, x, b }, dtype: np.float32);
```

When a graph contains an `NDExpr.Call` delegate, both `np.evaluate` and the compiled handle save the positional array references before invoking it. Reusing the operand list inside the callback leaves the outer evaluation's weights and masks in place. The arrays still share their data, so keep their contents stable and the arrays alive during evaluation.

An expression prints as the NumPy statement it stands for. That is the quickest way to see what was built, and to compare it with NumPy:

```csharp
NDExpr points = p, weights = w;
var centered = points - mean;
Console.WriteLine(NDExpr.Sum(centered * centered * weights, axis: 0));
// np.sum((t0 := a0 - a1) * t0 * a2, axis=0)
```

The text is Python. `a0`, `a1`, … are the arrays in the order the text comes to them, `in0` is `NDExpr.Input(0)`, a 0-d array is written as its value, and a part that is read twice is written once and named. A C# number is written the way NumPy has to see it to compute the same dtype: `image / 255f` over `uint8` pixels prints `a0 / np.float32(255.0)`. A handle from `Compile` adds the dtypes it was compiled for as a comment, `in0 * in1  # (float32, int32) -> float64`.

The result has the class NumPy's functions would give it: a `np.matrix` among the operands makes it a matrix, a reduction along an axis keeps the matrix's two dimensions, and `np.where` and `np.select` make a plain array. A matrix's `*` is the matrix product, computed from the values of its two operands before the rest of the expression runs as one loop. An expression is also an array-like: `np.asanyarray(expr)` computes it, and `expr + maskedArray` is masked arithmetic with its value.

Each part of an expression runs in the fastest loop there is for it. Arithmetic, comparisons and selections over dtypes of one width share a vector kernel. A function with a loop of its own in the library (`Sign`, `Log2`, `Hypot`, every `float16` function, `Sin` of integers, which reads a table), a `Cast`, or a comparison of two dtypes runs in that same loop, and a `Call` or a `decimal` one element at a time. Such parts take turns over blocks that stay in the first-level cache, so an expression is as fast as its functions are on their own and still allocates no temporary of the operands' size:

```csharp
// Three loops, 16,384 elements: the multiply and the clip in vectors, then the library's float32 -> uint8 conversion.
NDArray pixels = np.evaluate(NDExpr.Cast(NDExpr.Clip((NDExpr)image * 255f, 0, 255), np.uint8));

// The int32 comparison makes bools, and a float64 kernel selects by them.
NDArray masked = np.evaluate(NDExpr.Where((NDExpr)count >= 0, price, 0));
```

Rows of a few values are the usual shape of images and points, and the operands beside them rarely line up: one mean per channel, three of six columns, a weight per point. The kernel still runs over long stretches. A row that repeats is written out once and read over and over, rows that lie apart are gathered a block at a time, and a result of another dtype is converted block by block, all of it in the first-level cache:

```csharp
// (224, 224, 3) pixels with one mean and one deviation per channel: 79 kernel calls, not 50,176.
NDArray normalized = np.evaluate(((NDExpr)image - mean) / std);

// The same for uint8 pixels, computed in float64 as the statements would and stored as float32.
NDArray input = np.evaluate(((NDExpr)bytes / 255.0 - mean) / std, dtype: np.float32);
```

`where:` takes a mask of the elements to write. No other element is touched, so several threads may fill one array through masks that exclude each other, and a delegate (`NDExpr.Call`) is called for the selected elements only. The time depends on the number of elements, not on how the selected ones are scattered: a block with long runs is computed run by run, any other whole, or with its selected elements moved together first.

```csharp
// Half of 16,384 float64 pixels, chosen at random: 6 us. np.add(dimmed, b, image, where: mask), which calls its loop once per run
// of selected elements, takes 32.
np.evaluate((NDExpr)a * 0.5 + b, @out: image, where: mask);
```

An operand that lies in columns beside one that lies in rows is fetched a few rows at a time, transposed, so that each cache line is read once and not once per row:

```csharp
// 2,000 x 2,000 float64: 8 ms. The two statements take 26.
NDArray mixed = np.evaluate((NDExpr)a * b.T + c.T);
```

A reduction at the root of an expression does not write the array it reduces. Its elements are computed a block at a time, in the order they would have in memory, and are reduced while they are in the first-level cache. The operands may lie in any way:

```csharp
// The squared distances of 16,000 points to a center: 24 us. The three statements take 144.
NDArray distances = np.evaluate(NDExpr.Sum(NDExpr.Square((NDExpr)points - center), axis: 1));

// One pass, no temporary, for a matrix beside a transposed one as well.
NDArray trace = np.evaluate(NDExpr.Sum((NDExpr)a * b.T));
```

That holds for `Sum`, `Mean` and `Prod` of floating-point numbers, `Min`, `Max`, `ArgMax`, `ArgMin`, `Any`, `All`, `CountNonzero` and the mean of a mask. `Var`, `Std`, `Ptp`, `Median`, their `Nan` forms and the sums of integers are NumPy's functions over the computed array, one temporary. Either way the result has the bits of the statements, because each block is reduced in the order in which NumPy adds, multiplies or compares.

A reduction can stand anywhere in an expression. It is computed before the pass that reads it, as the statement it is in NumPy, and its result broadcasts like any array:

```csharp
// A million float64: 0.85 ms. The four statements take 1.5.
NDArray standardized = np.evaluate(((NDExpr)x - NDExpr.Mean(x)) / NDExpr.Std(x));

// What lies above the mean of its column, and zeros.
NDArray peaks = np.evaluate(NDExpr.Where((NDExpr)x > NDExpr.Mean(x, axis: 0), x, 0));

// A softmax of every row.
var e = NDExpr.Exp((NDExpr)x - NDExpr.Max(x, axis: 1, keepdims: true));
NDArray softmax = np.evaluate(e / NDExpr.Sum(e, axis: 1, keepdims: true));
```

The exponentials of the softmax are read twice, by the sum and by the division. Such a value is computed twice where that is cheaper than an array of it (`x * x + 1`), and once where it is not. Each call decides by its sizes, and the answer is the same.

Several expressions go into one call. An array that all of them read is fetched from memory once, a part that two of them hold is computed once, and each result may be written over one of the arrays:

```csharp
// One step of Adam: the new moments, and the weights from them. Over 10 million float32 it takes 7 ms; three calls take 11.
NDExpr newM = 0.9f * (NDExpr)m + 0.1f * (NDExpr)g;
NDExpr newV = 0.999f * (NDExpr)v + 0.001f * NDExpr.Square(g);
np.evaluate(new[] { newM, newV, weights - rate * newM / (NDExpr.Sqrt(newV) + 1e-8f) }, @out: new[] { m, v, weights });

// Two or three expressions come back as they went in.
var (low, high) = np.evaluate(((NDExpr)x - spread, (NDExpr)x + spread));
var (quotient, remainder) = np.evaluate(NDExpr.Divmod(a, b));

// The sum is computed once, and the shares read it.
NDExpr sum = NDExpr.Sum(x);
var (total, shares) = np.evaluate((sum, x / sum));
```

Every expression reads the arrays as they were before the call, whatever is written over them: `np.evaluate((b, a), @out: new[] { a, b })` swaps two arrays. Each result is what its expression gives on its own, to the bit. The elementwise expressions of one shape run in one pass over blocks that stay in the first-level cache. A reduction, an expression of another shape and one that calls a delegate are computed by themselves in the same call, in the order of the list.

Elementwise fusion supports broadcasting, strided operands and an `out=` that overlaps an operand.

Text operands (`S`, `U` and `StringDType` arrays, and a C# `string`, which is NumPy's `str`) take every node, as NumPy's own functions do: the six comparisons, the truth value (the logical nodes, `Where`'s condition, `Any` / `All` / `CountNonzero`), `IsNaN`, `Cast` to and from text, the `np.strings` functions (`NDExpr.StrLen`, `NDExpr.IsAlpha` … `NDExpr.IsNumeric`, `NDExpr.Find`, `NDExpr.RFind`, `NDExpr.Count`, `NDExpr.Index`, `NDExpr.RIndex`, `NDExpr.StartsWith`, `NDExpr.EndsWith`), the concatenation (`+`), the `StringDType` repeat (`*`), `Maximum` / `Minimum` over `StringDType`, `Where` with text branches (NumPy's promotion of the branches) and the root reductions (`ArgMax` / `ArgMin` over every class, `Sum` / `Max` / `Min` over `StringDType`). When the program is built, each node over text is cut out of the tree: per call it runs first as NumPy's own function over whole arrays (its kernels, its `StringDType` NA rules and its errors; a computed argument such as a search's `start` is evaluated first, into the temporary NumPy would hold). A numeric result is one more operand of the fused numeric pass; a text result is read by the later text nodes or is the answer itself, which `out=`, `where=`, `dtype=` and `order=` then shape. A text value is an input, not IL, so one compiled program serves every literal and every width:

```csharp
// A text filter and a numeric filter in one call; the program is shared by every city name.
NDArray adults = np.evaluate(NDExpr.Equal(city, "paris") & ((NDExpr)age > 30));

// A count over a text test: the reduction runs on its bool result.
NDArray parisians = np.evaluate(NDExpr.CountNonzero(NDExpr.StartsWith(city, "par") & ((NDExpr)age > 30)));

// The truth value of a string (non-empty is True) and a search, fused with numbers.
NDArray named = np.evaluate(NDExpr.Where(nickname, price, price * 0.9));
NDArray hasO = np.evaluate(NDExpr.Find(city, "o") >= 0);

// A text result: NumPy's concatenation and np.where, and a reduction of text.
NDArray labels = np.evaluate(NDExpr.Where((NDExpr)age > 30, NDExpr.Add(city, " (senior)"), city));
NDArray first = np.evaluate(NDExpr.ArgMin(city));
```

Where NumPy has no loop for the operands (the square root of text, bytes with `str`, text with a number in `Add`, a Python number beside fixed-width text in `Where`), the node raises NumPy's own error when the call runs, in the order NumPy's statements would raise it. Only `NDExpr.Call` refuses text in its own words (`StringComputationNotSupportedException`): a delegate's parameters are numbers.

### Inspecting and differentiating graphs

To define a graph operation in your own assembly, derive from `NDExpr` and pass its symbolic definition to the protected constructor. The [C# 14 extension examples](advanced/extending-numsharp.md#derive-ndexpr-and-extend-both-apis) add `NDExpr.SquaredNorm(x)` and both eager and symbolic `np.squared_norm(x)` overloads. They also show how to override `PropagateGradient` on one edge.

Inspect a graph before evaluation with `OperandCount`, `OperandAt(i)`, `IsLeaf` and `ContainsReduce`. Operands appear in evaluation order. If several nodes read the same subexpression, compare references to visit it once. Concrete types expose details such as `BinaryNode.Op`, `ClipNode.Lower`, `ShiftNode.Axis` and `ReduceNode.Kind`.

For a custom function, give `CustomGradient` a rule for each input that needs a gradient. Its callback receives the upstream gradient, in the shape of the output, and the output expression. An input is an array or a node that the value reads, the same object. Keep an intermediate in a variable, because an expression that is written a second time is another node. The original node keeps its behavior wherever else you use it.

```csharp
using NumSharp;
using NumSharp.Backends.Iteration;

using var x = np.array(new[] { 1.0, 2.0, 3.0 });
NDExpr input = x;
var square = NDExpr.Call<double, double>(v => v * v, input);
var tracked = NDExpr.CustomGradient(square, (input, (g, _) => 2.0 * g * input));
var loss = NDExpr.Sum(tracked);

Console.WriteLine(loss.OperandCount);               // 1
Console.WriteLine(loss.OperandAt(0).IsLeaf);       // False
using var dx = loss.Backward(input)[0];
Console.WriteLine(dx);                             // [2. 4. 6.]
```

`loss.Backward(input)` evaluates the derivative immediately. Use `NDExpr.Gradient(loss, input)` to build reusable expressions or `NDExpr.Vjp(output, seed, input)` to supply the incoming gradient for an array result. Differentiation requires embedded arrays of known shape and real floating-point variables. Rebuild the graph when shapes change. An `np.matrix` is refused, because its `*` is the matrix product. Pass `np.asarray(m)`, a view of the same memory.

If a rule returns the incoming gradient unchanged, every broadcast copy still contributes. For example, adding a three-element bias to four rows and summing the result gives the bias a gradient of `[4, 4, 4]`. With zero rows it gets `[0, 0, 0]`.

Without an axis, `Scan`, `CumSum` and `CumProd` read the elements in row-major order. The gradient has the original input shape, even for a scalar or transposed view. With an axis, `Scan` broadcasts `init` against the shape left after removing that axis.

In the body of a `Scan`, the rule of a value that reads `NDExpr.Prev` belongs to one step. This recurrence clips what flows back from each step to the one before:

```csharp
NDExpr samples = np.array(new[] { 0.3, -0.7, 1.1 }), weight = np.array(0.8);
var state = NDExpr.Prev * weight + samples;
var clipped = NDExpr.CustomGradient(state, (state, (g, _) => NDExpr.Clip(g, -0.5, 0.5)));
var dSamples = NDExpr.Sum(NDExpr.Scan(NDExpr.Tanh(clipped), init: 0)).Backward(samples)[0];
```

Such a rule can clip or scale the gradient of its step and cannot reduce it. Around a value that does not read `Prev` the rule gets the gradient of all steps.

To differentiate a scan again, keep the symbolic result of `Gradient` or `Vjp`. A rule that returns `StopGradient(g)` passes the value of `g` to the previous step and blocks later derivatives along that edge. If it returns an `NDExpr` subclass around `g`, the next backward pass calls the subclass's `PropagateGradient`. A nested custom rule on the carried gradient must target its own definition for that pass.

| Graph operation | Contract |
|---|---|
| `MatMul(a, b, transposeA, transposeB)` | Matrices or batches of matrices. Both flags default to false and swap the last two axes when enabled. |
| `Reshape(x, dims)`, `BroadcastTo(x, dims)` | Give the full nonnegative shape. An empty shape denotes a scalar. |
| `Transpose(x, axes)`, `Flip(x, axis)` | Give a full permutation of nonnegative axes for transpose. Flip accepts one axis, including a negative index. |
| `Slice(x, axis, start, stop)` | One nonnegative axis with in-range bounds and unit stride. The stop is exclusive. |
| `Concatenate(axis, parts)` | At least one expression. Shapes must match except along the given nonnegative axis. |
| `Pick(x, indices)` | Select along the last axis with identical leading dimensions. Repeated indices add their gradients. |

### Measured fused versus unfused performance

The current [fusion benchmark report](https://scisharp.github.io/NumSharp/docs/reports/fusion_results.html) uses 4 million elements and warmed best-window measurements. In this table, **speedup is NumSharp unfused ÷ NumSharp fused**; it is not a NumPy/NumSharp ratio.

| Real expression | Fused work | Fused | Unfused | Fusion speedup |
|-----------------|------------|------:|--------:|---------------:|
| `a*b+c` (`float64`) | multiply + add | 3.38 ms | 5.76 ms | **1.70×** |
| `(a-b)/(a+b)` (`float64`) | two subtract/add branches + divide | 2.83 ms | 12.00 ms | **4.24×** |
| `sum(a*b)` (`float64`) | multiply + scalar sum | 2.23 ms | 3.64 ms | **1.63×** |
| `sum(af*bf)` (`float32`) | multiply + scalar sum | 1.20 ms | 1.45 ms | **1.21×** |
| `i4*2+f8` | mixed-dtype multiply + add | 2.68 ms | 3.79 ms | **1.41×** |

The allocating comparisons above are the fair fusion ratios. The separate `a*b+c, out=` case is a one-pass write into a preallocated result and measures **3.26 ms**; the report deliberately gives it no unfused ratio because an `out=` spelling of the unfused chain is still two passes.

Fusion pays on every layout, but not equally. The same `a*b+c` over three operands with the same 2-D layout, 2,000 x 2,000 `float64`:

| Operand layout | Fused | Unfused | Fusion speedup |
|----------------|------:|--------:|---------------:|
| C-contiguous | 3.80 ms | 6.02 ms | **1.58×** |
| F-contiguous | 3.67 ms | 6.25 ms | **1.70×** |
| Transposed | 3.61 ms | 6.08 ms | **1.68×** |
| Strided (`[:, ::2]`) | 3.21 ms | 4.54 ms | **1.41×** |
| Broadcast (stride 0) | 1.05 ms | 4.03 ms | **3.84×** |

The broadcast case is the largest win: the repeated row is written out once and read from the first-level cache, and there are no intermediates. The strided one is the smallest, because both routes read the elements one by one from cache lines they use half of. Treat fusion as a memory-traffic opportunity, and benchmark the exact dtype, layout and size you have.

The canonical NDIter benchmark also contains `fuse7`, a lower-level eight-operand inner loop that adds seven `float64` arrays in one pass and compares it with six chained `np.add(..., out=...)` calls. Its current NumPy÷NumSharp dividend is **1.41× at 100K, 1.69× at 1M, and 2.02× at 10M**. That case validates the iterator/kernel mechanism directly; the `np.evaluate` table above is the user-facing production evidence.

### Specialized production fusions

Several APIs use focused kernels because their loop shape is more specific than a general `NDExpr` tree:

| API / implementation | What is fused | Active boundary | Current benchmark evidence |
|----------------------|---------------|-----------------|----------------------------|
| `np.diff` / `DirectILKernelGenerator.AdjacentDiff.cs` | Computes `out[i] = a[i+1] - a[i]` from overlapping loads in one whole-array pass, avoiding two slice views and generic binary iteration | `n == 1`, no prepend/append, C-contiguous non-broadcast input, innermost axis, non-Boolean dtype | The unified 100K `float64` case is **0.04747 ms** and **0.490× NumPy**; the 1K case is **0.00306 ms** and **1.343× NumPy**. It is a real fused route, but the larger current case remains a performance gap. |
| `np.asarray_chkfinite` / `FiniteScan.cs` | Fuses `isfinite(a)` and `all(...)` into one NaN-poison scan with no Boolean temporary | Float-family dtypes; contiguous SIMD plus strided/transposed/negative-stride/broadcast handling | The unified 100K `float64` case is **0.01176 ms**, **1.814× faster than NumPy**. |

The last column uses the [unified benchmark report](https://scisharp.github.io/NumSharp/docs/benchmark-matrix.html), where the ratio is **NumPy ÷ NumSharp**. Do not compare those ratios directly with the dedicated fusion table's unfused-NumSharp baseline.

Weighted `np.average` used a fused weighted-sum kernel (`DirectILKernelGenerator.WeightedSum.cs`, both sums in one four-operand pass) until 2026-10-27. Its several SIMD partial sums are not NumPy's pairwise order, so its results were a few ULP off NumPy's; np.average now runs NumPy's composition (the weight sum, then `np.multiply(a, w, dtype=result_dtype).sum(axis)`), and for `float32`, `float64` and `complex128` it streams the products into that sum through `np.evaluate`, the general expression fusion above, one weight per row or column included. The kernel remains public API.

---

## Worked Examples

Nineteen worked examples grouped by execution shape.

**Chunk drivers and whole-array helpers:**
1. [Three-operand binary over a 3-D contiguous array](#1-three-operand-binary-over-a-3-d-contiguous-array)
2. [Array × scalar with broadcast detection](#2-array--scalar-with-broadcast-detection)
3. [Sliced view - non-contiguous input](#3-sliced-view---non-contiguous-input)
4. [Fused hypot via Layer 1](#4-fused-hypot-via-layer-1)
5. [Early-exit Any over 1M elements](#5-early-exit-any-over-1m-elements)

**Custom compiled inner loops:**

6. [Fused hypot via Tier 3C expression](#6-fused-hypot-via-tier-3c-expression)
7. [Fused linear transform via Tier 3B with vector body](#7-fused-linear-transform-via-tier-3b-with-vector-body)

**More Tier 3C expression DSL examples:**

8. [ReLU via Tier 3C comparison-multiply](#8-relu-via-tier-3c-comparison-multiply)
9. [Clamp with Min/Max](#9-clamp-with-minmax)
10. [Softmax-ish: exp then divide-by-sum](#10-softmax-ish-exp-then-divide-by-sum)
11. [Sigmoid via Where for numerical stability](#11-sigmoid-via-where-for-numerical-stability)
12. [NaN-replacement using IsNaN + Where](#12-nan-replacement-using-isnan--where)
13. [Leaky ReLU via piecewise Where](#13-leaky-relu-via-piecewise-where)
14. [Manual abs via comparison + Where](#14-manual-abs-via-comparison--where)
15. [Heaviside step function](#15-heaviside-step-function)
16. [Polynomial evaluation via Horner's method](#16-polynomial-evaluation-via-horners-method)
17. [Piecewise: absolute value of sine (abs(sin(x)))](#17-piecewise-absolute-value-of-sine-abssinx)
18. [User-defined activation via NDExpr.Call](#18-user-defined-activation-via-ndexprcall)
19. [Reflected MethodInfo with an instance method](#19-reflected-methodinfo-with-an-instance-method)

### 1. Three-operand binary over a 3-D contiguous array

```csharp
var a = np.arange(24, dtype: np.float32).reshape(2, 3, 4);
var b = (np.arange(24, dtype: np.float32).reshape(2, 3, 4) * 2f).astype(np.float32);
var c = np.zeros(new Shape(2, 3, 4), np.float32);

using var iter = NDIterRef.MultiNew(
    nop: 3, op: new[] { a, b, c },
    flags: NDIterGlobalFlags.None,
    order: NPY_ORDER.NPY_KEEPORDER,
    casting: NPY_CASTING.NPY_NO_CASTING,
    opFlags: new[] { NDIterPerOpFlags.READONLY,
                     NDIterPerOpFlags.READONLY,
                     NDIterPerOpFlags.WRITEONLY });

iter.ExecuteBinary(BinaryOp.Add);
// NDim = 1 after coalesce, Path = SimdFull
// ILKernelGenerator emits a 4×-unrolled V256 add loop
// c[1,2,3] = 69
```

One call. 3-D → 1-D coalesce → one SIMD kernel runs over 24 elements. The generated IL is the same regardless of whether `a` and `b` started as 3-D, 4-D, or flat - as long as they're contiguous.

### 2. Array × scalar with broadcast detection

```csharp
var vec = np.arange(8, dtype: np.float32);
var sc  = np.full(new Shape(), 100f, NPTypeCode.Single);   // 0-d scalar
var res = np.zeros(new Shape(8), np.float32);

using var iter = NDIterRef.MultiNew(3, new[] { vec, sc, res }, ...);

Console.WriteLine(iter.DetectExecutionPath());  // SimdScalarRight
iter.ExecuteBinary(BinaryOp.Multiply);
// res = vec * 100
```

The 0-d scalar comes through with all strides equal to 0, so `DetectExecutionPath` picks `SimdScalarRight`. The kernel loads the scalar once, splats it into a V256 register, and multiplies the whole LHS against it.

### 3. Sliced view - non-contiguous input

```csharp
var big   = np.arange(20, dtype: np.float32).reshape(4, 5);
var slice = big[":, 1:4"];     // 4×3 view, strides = [5, 1]
var dst   = np.zeros(new Shape(4, 3), np.float32);

using var iter = NDIterRef.MultiNew(2, new[] { slice, dst }, ...);
iter.ExecuteUnary(UnaryOp.Sqrt);
// dst[3,2] = sqrt(big[3,3]) = sqrt(18) ≈ 4.243
```

The slice can't coalesce (stride 5 on outer axis, stride 1 on inner) so NDim stays at 2 and `IsContiguous` is false. Layer 3 picks the strided `UnaryKernel`, which computes `offset = sum(coord[d] * stride[d])` at each element.

### 4. Fused hypot via Layer 1

```csharp
using var iter = NDIterRef.MultiNew(3, new[] { a, b, result },
    NDIterGlobalFlags.EXTERNAL_LOOP, ...);

iter.ForEach((ptrs, strides, count, _) => {
    if (strides[0] == 4 && strides[1] == 4 && strides[2] == 4) {
        float* pa = (float*)ptrs[0], pb = (float*)ptrs[1], pc = (float*)ptrs[2];
        for (long i = 0; i < count; i++)
            pc[i] = MathF.Sqrt(pa[i] * pa[i] + pb[i] * pb[i]);   // JIT → V256
    } else {
        byte* pA = (byte*)ptrs[0], pB = (byte*)ptrs[1], pC = (byte*)ptrs[2];
        long sA = strides[0], sB = strides[1], sC = strides[2];
        for (long i = 0; i < count; i++) {
            float av = *(float*)(pA + i * sA);
            float bv = *(float*)(pB + i * sB);
            *(float*)(pC + i * sC) = MathF.Sqrt(av * av + bv * bv);
        }
    }
});
```

Without Layer 1 this operation would be `sqrt(a * a + b * b)` - three Layer 3 calls and three temporary arrays. Fused into one kernel, it runs in a single pass with zero intermediates. The stride branch is the idiom that lets the JIT autovectorize the tight case while the outer shape keeps the kernel correct for strided inputs.

### 5. Early-exit Any over 1M elements

```csharp
var data = np.zeros(new Shape(1_000_000), NPTypeCode.Int32);
data[500] = 1;

using var iter = NDIterRef.New(data, flags: NDIterGlobalFlags.EXTERNAL_LOOP);
bool found = iter.ExecuteReducing<AnyNonZero, bool>(default, false);
// found = true, after exactly one ForEach call (SIMD early exit inside kernel).
```

### 6. Fused hypot via Tier 3C expression

The same hypot operation written as an expression tree - no IL, no hand-written stride branch. The compiler emits a V256 loop for contiguous operands, and one for each other memory pattern a call brings (broadcast, reversed, strided).

```csharp
using var iter = NDIterRef.MultiNew(3, new[] { a, b, result },
    NDIterGlobalFlags.EXTERNAL_LOOP, ...);

var expr = NDExpr.Sqrt(NDExpr.Square(NDExpr.Input(0)) +
                        NDExpr.Square(NDExpr.Input(1)));

iter.ExecuteExpression(expr,
    inputTypes: new[] { NPTypeCode.Single, NPTypeCode.Single },
    outputType: NPTypeCode.Single);
// result[i] = sqrt(a[i]² + b[i]²), fused in one pass, SIMD-vectorized
```

Compare with example 4 - same output, same performance envelope, no IL emission visible in your code. The tree's structural signature `"Sqrt(Add(Square(In[0]),Square(In[1])))"` becomes the cache key, so every iterator that runs the same expression reuses the same compiled delegate.

### 7. Fused linear transform via Tier 3B with vector body

When you want the Tier 3C ergonomics but also want the vector body under your control (e.g. to insert a Vector256 intrinsic the DSL doesn't expose):

```csharp
iter.ExecuteElementWiseBinary(
    NPTypeCode.Single, NPTypeCode.Single, NPTypeCode.Single,
    scalarBody: il =>
    {
        // Stack: [a, b] → [a*2 + b*3]
        il.Emit(OpCodes.Ldc_R4, 2.0f); il.Emit(OpCodes.Mul);  // a*2
        var tmp = il.DeclareLocal(typeof(float));
        il.Emit(OpCodes.Stloc, tmp);                           // stash a*2
        il.Emit(OpCodes.Ldc_R4, 3.0f); il.Emit(OpCodes.Mul);  // b*3
        il.Emit(OpCodes.Ldloc, tmp); il.Emit(OpCodes.Add);    // a*2 + b*3
    },
    vectorBody: il =>
    {
        // Stack: [va, vb]
        il.Emit(OpCodes.Ldc_R4, 2.0f); ILKernelGenerator.EmitVectorCreate(il, NPTypeCode.Single);
        ILKernelGenerator.EmitVectorOperation(il, BinaryOp.Multiply, NPTypeCode.Single);  // va*2
        var tmp = il.DeclareLocal(ILKernelGenerator.GetVectorType(typeof(float)));
        il.Emit(OpCodes.Stloc, tmp);
        il.Emit(OpCodes.Ldc_R4, 3.0f); ILKernelGenerator.EmitVectorCreate(il, NPTypeCode.Single);
        ILKernelGenerator.EmitVectorOperation(il, BinaryOp.Multiply, NPTypeCode.Single);  // vb*3
        il.Emit(OpCodes.Ldloc, tmp);
        ILKernelGenerator.EmitVectorOperation(il, BinaryOp.Add, NPTypeCode.Single);
    },
    cacheKey: "linear_2a_3b_f32");
```

Single pass, no temporaries, SIMD-unrolled. Conceptually the same as `2*a + 3*b` written via Tier 3C, but lets you drop in `Vector256.Fma` or similar intrinsics if you ever need them.

### 8. ReLU via Tier 3C comparison-multiply

ReLU in one fused kernel, leveraging Tier 3C's "comparison returns 0/1 at output dtype" semantics:

```csharp
using var iter = NDIterRef.MultiNew(2, new[] { input, output },
    NDIterGlobalFlags.EXTERNAL_LOOP, ...);

var relu = NDExpr.Greater(NDExpr.Input(0), NDExpr.Const(0.0f)) * NDExpr.Input(0);
iter.ExecuteExpression(relu,
    new[] { NPTypeCode.Single }, NPTypeCode.Single);
// output[i] = max(input[i], 0) for every i
```

No branch, no intermediate array. The comparison node emits an I4 0/1, gets converted to float, and the multiply folds it into the final value. Scalar path only (comparisons don't SIMD), but the JIT autovectorizes the resulting tight loop post-tier-1.

### 9. Clamp with Min/Max

```csharp
var clamped = NDExpr.Clamp(NDExpr.Input(0), NDExpr.Const(-1.0), NDExpr.Const(1.0));
iter.ExecuteExpression(clamped,
    new[] { NPTypeCode.Double }, NPTypeCode.Double);
// output[i] = min(max(input[i], -1), 1)
```

`Clamp` is just sugar for `Min(Max(x, lo), hi)` - both map to branchy scalar selects that propagate NaN (matching `np.minimum` / `np.maximum` rather than `np.fmin` / `np.fmax`).

### 10. Softmax-ish: exp then divide-by-sum

Tier 3C is element-wise; reductions (like summing all elements) aren't expressible directly. But the element-wise half of softmax is:

```csharp
// out = exp(x - max_x) / sum_exp   - where max_x and sum_exp are precomputed scalars.
var shifted = NDExpr.Subtract(NDExpr.Input(0), NDExpr.Const(maxX));
var numerator = NDExpr.Exp(shifted);
var result = numerator / NDExpr.Const(sumExp);
iter.ExecuteExpression(result,
    new[] { NPTypeCode.Double }, NPTypeCode.Double);
```

Scalar path only (Exp isn't in the vector emit set), but the tree fuses three operations into one kernel - versus three Layer 3 calls with two temporary arrays.

### 11. Sigmoid via Where for numerical stability

The naive `1 / (1 + exp(-x))` overflows for very negative `x` (exp of a large positive number). A numerically stable form uses two branches:

```csharp
//           { 1 / (1 + exp(-x))   if x >= 0
// sigmoid = { exp(x) / (1 + exp(x)) if x < 0
var x = NDExpr.Input(0);
var pos = NDExpr.Const(1.0) / (NDExpr.Const(1.0) + NDExpr.Exp(-x));
var neg = NDExpr.Exp(x) / (NDExpr.Const(1.0) + NDExpr.Exp(x));
var stable = NDExpr.Where(NDExpr.GreaterEqual(x, NDExpr.Const(0.0)), pos, neg);

iter.ExecuteExpression(stable,
    new[] { NPTypeCode.Double }, NPTypeCode.Double);
```

Every branch computes three `Exp` calls in the worst case, but only the taken branch's values are materialized - `Where` emits actual `brfalse` + jump IL, not a branchless blend. For large arrays, branch prediction handles a sign-bit pattern well. If your input is already known to be mostly positive or mostly negative, this is noticeably cheaper than the naive `1/(1+exp(-x))` kernel.

### 12. NaN-replacement using `IsNaN` + `Where`

```csharp
// replace NaN with 0
var x = NDExpr.Input(0);
var clean = NDExpr.Where(NDExpr.IsNaN(x), NDExpr.Const(0.0), x);
iter.ExecuteExpression(clean,
    new[] { NPTypeCode.Double }, NPTypeCode.Double);
```

`IsNaN(x)` emits a `double.IsNaN` call that leaves an I4 0/1 on the stack, and `UnaryNode` inserts an implicit `EmitConvertTo(Int32, Double)` so `Where`'s condition-normalizer gets the right dtype. The whole tree is scalar-only but fuses NaN-detection and replacement into a single pass.

### 13. Leaky ReLU via piecewise Where

```csharp
// leaky_relu(x, alpha=0.1) = x if x > 0 else alpha * x
var x = NDExpr.Input(0);
var leaky = NDExpr.Where(
    NDExpr.Greater(x, NDExpr.Const(0.0)),
    x,
    NDExpr.Const(0.1) * x);
iter.ExecuteExpression(leaky,
    new[] { NPTypeCode.Double }, NPTypeCode.Double);
```

Contrast with the "branchless" ReLU (`(x > 0) * x`): that works for plain ReLU because the false branch is zero, but doesn't handle Leaky ReLU's non-zero negative side. `Where` is the general escape hatch.

### 14. Manual abs via comparison + Where

A worked example of combining comparisons with `Where` for pedagogical purposes (the DSL's `Abs` is faster - it has a SIMD path):

```csharp
var x = NDExpr.Input(0);
var manualAbs = NDExpr.Where(
    NDExpr.Less(x, NDExpr.Const(0.0)),
    -x,           // operator overload for Negate
    x);
iter.ExecuteExpression(manualAbs,
    new[] { NPTypeCode.Double }, NPTypeCode.Double);
```

This is ~10% slower than `NDExpr.Abs(x)` because it runs the scalar-only `Where` instead of the SIMD-vectorized `Abs`. Use the built-in where possible; `Where` is the generalization when no built-in fits.

### 15. Heaviside step function

```csharp
// heaviside(x, h0) = 0 if x < 0, h0 if x == 0, 1 if x > 0
// NumPy's np.heaviside(x, 0.5) is the default "midpoint" convention.
var x = NDExpr.Input(0);
var step = NDExpr.Where(
    NDExpr.Less(x, NDExpr.Const(0.0)),
    NDExpr.Const(0.0),
    NDExpr.Where(
        NDExpr.Greater(x, NDExpr.Const(0.0)),
        NDExpr.Const(1.0),
        NDExpr.Const(0.5)));   // h0 value at x == 0

iter.ExecuteExpression(step,
    new[] { NPTypeCode.Double }, NPTypeCode.Double);
```

Three-way nested `Where` flattens to linear IL - two `brfalse` branches at runtime. The auto-derived cache key becomes `Where(CmpLess(In[0],Const[0]),Const[0],Where(CmpGreater(In[0],Const[0]),Const[1],Const[0.5]))`. Reused automatically across iterators.

### 16. Polynomial evaluation via Horner's method

Evaluate `p(x) = 1·x⁴ + 2·x³ + 3·x² + 4·x + 5` with optimal multiplications:

```csharp
// ((((1·x + 2)·x + 3)·x + 4)·x + 5
var x = NDExpr.Input(0);
var poly = (((NDExpr.Const(1.0) * x + NDExpr.Const(2.0)) * x
             + NDExpr.Const(3.0)) * x
             + NDExpr.Const(4.0)) * x
             + NDExpr.Const(5.0);
iter.ExecuteExpression(poly,
    new[] { NPTypeCode.Double }, NPTypeCode.Double);
```

Four `Multiply`s, four `Add`s - all SIMD-capable. The whole tree runs in V256 lanes. A polynomial of any degree stays in registers, with no intermediate array allocations: past some twenty operations the tree is compiled as several kernels that run one after the other over short blocks, and the values passing between them stay in the L1 cache. Compare with the naïve `1*x*x*x*x + 2*x*x*x + 3*x*x + 4*x + 5` - ten multiplications, same IL size after constant folding by the JIT, but less readable.

### 17. Piecewise: absolute value of sine (abs(sin(x)))

Combine the two unary SIMD-capable ops for the pattern `|sin x|`:

```csharp
var expr = NDExpr.Abs(NDExpr.Sin(NDExpr.Input(0)));
iter.ExecuteExpression(expr,
    new[] { NPTypeCode.Double }, NPTypeCode.Double);
```

`Sin` of a `double` is scalar-only, so the whole tree runs scalar. But both ops fuse into one pass - a single `Math.Sin` call + `Math.Abs` per element. The alternative - two Layer 3 calls on three arrays - would allocate a `sin(x)` temporary.

### 18. User-defined activation via `NDExpr.Call`

Say you want **Swish** (`x * sigmoid(x)`, used in EfficientNet and family) but Tier 3C doesn't have a `Sigmoid` node. Drop to `Call`:

```csharp
// Tree: out = Swish(x) + bias  (bias is a broadcast-scalar Input, not a Const)
var expr = NDExpr.Call((double x) => x / (1.0 + Math.Exp(-x)), NDExpr.Input(0)) + NDExpr.Input(1);
iter.ExecuteExpression(expr,
    new[] { NPTypeCode.Double, NPTypeCode.Double }, NPTypeCode.Double);
```

The kernel calls the lambda's method once per element, in a single pass without intermediates. It is compiled once: the cache key names the method (`MethodInfo.MetadataToken`), so every tree built around this lambda finds the same kernel.

An activation composed of DSL primitives runs in SIMD lanes where every node has a vector form. For `float32` that makes this one three times as fast as the call:
```csharp
var x = NDExpr.Input(0);
var swish = x / (NDExpr.Const(1.0) + NDExpr.Exp(-x));   // same op, no Call overhead
```

### 19. Reflected MethodInfo with an instance method

Sometimes you're calling a method you discovered via reflection (e.g. an op registered through a plugin system). Use the `MethodInfo + target` overload:

```csharp
var provider = new PluginActivations { Temperature = 1.5 };
var method = provider.GetType().GetMethod("ApplyTempered")!;
// ApplyTempered(double x) => Math.Pow(x, 1.0 / Temperature);

var expr = NDExpr.Call(method, provider, NDExpr.Input(0));
iter.ExecuteExpression(expr,
    new[] { NPTypeCode.Double }, NPTypeCode.Double);
```

The expression holds a reference to `provider`, not a snapshot: a `provider.Temperature` that changes between two calls shows in the second.

---

## Performance

Performance is a property of the **selected route, layout, dtype, size, chunk width, and warm state**, not of the `NDIter` name. The current canonical results are generated into [the NDIter benchmark report](https://scisharp.github.io/NumSharp/docs/reports/nditer_results.html); the snapshot above deliberately includes both wins and losses.

The dominant costs to reason about are:

- **Construction:** state + dimension/operand blocks, broadcast/order analysis, overlap solving, and optional aligned buffers.
- **Dispatch width:** one delegate call over a long coalesced chunk is cheap; millions of width-1/4 chunks are not. The canonical width-4 canary is slower than NumPy while width 16 is near parity.
- **Transfer:** buffering can unlock tight SIMD but adds gather/scatter and possibly casting. Linear strided operands are intentionally left direct.
- **Kernel body:** Tier 3B vector IL gets the shared 4×-unrolled shell only when every operand dtype is identical/SIMD-capable and a vector body exists. Otherwise it uses the scalar-strided body.
- **Fusion:** Tier 3C/Tier 3B can avoid intermediate arrays and memory traffic, but unsupported nodes demote the entire expression to scalar.
- **Early exit:** `ExecuteReducing` can stop on the first decisive chunk; this is why the benchmark's early-hit `any` can be dramatically faster than a full scan.
- **`Call`:** the kernel calls the method directly, whether it is static, a lambda or a closure. Use it for meaningful scalar work, not as a replacement for a built-in SIMD-capable node.

### JIT warmup and measurement

.NET uses tiered compilation: a struct-generic or caller-authored scalar loop may first run as tier-0 code and later be recompiled/optimized. DynamicMethod compilation and family-cache population also add first-use costs. A short ad-hoc benchmark can therefore measure a different program from the steady-state route.

Under-warmed measurement shows up as:
- `ExecuteGeneric` and `ForEach` swap apparent order between runs;
- a first custom compile dominates the operation;
- iterator reuse looks implausibly better because only one call site reached optimized code;
- a tiny chunk-width route measures dispatch rather than arithmetic.

Use the canonical harness's warm pilot, adaptive batching, best-of rounds, matched NumPy ids, and correctness checks. If you create a focused benchmark, record runtime, CPU, vector support, exact layout/dtype/size, construction inclusion, warmup policy, and cache state.

### Implementation Notes

The chunk bridge is tuned for the JIT in two ways:

1. **Fast-path split.** `ExecuteGeneric` dispatches to `ExecuteGenericSingle` (1 call, inlineable) or `ExecuteGenericMulti` (do/while driver). Small single-call bodies are what the autovectorizer needs to do its job - a do/while with a delegate inside prevents tier-1 SIMD promotion.

2. **`AggressiveInlining + AggressiveOptimization`.** Both attributes sit on the fast path so the JIT doesn't punt on inlining due to method size and immediately promotes to tier-1 once discovered hot.

Tier 3B instead uses an emitted runtime stride check: dense byte strides enter the optional SIMD/unroll body; any mismatch enters the scalar-strided body. Tier 3C chooses among one method per memory pattern before the loop starts. Whole-array helpers have different code shapes and caches, so do not infer their behavior from the struct-generic driver.

### When Does Each Layer Pay Off?

| Route | Good for | Boundary |
|-------|----------|----------|
| `ForEach` | Existing/capturing chunk delegate, `auxdata`, masked run wrapper | Delegate call per chunk; caller controls whether delegate allocation occurs |
| `ExecuteGeneric` | Hot reusable struct kernel; JIT specialization | Kernel implements its own scalar/SIMD body and stride branches |
| `ExecuteReducing` | Early-exit `All`/`Any`/find-first and scalar accumulators | Not an axis-output scheduler by itself |
| Tier 3B `ExecuteElementWise*` | Production rectangular elementwise ops over arbitrary inner strides | Caller emits valid scalar IL; SIMD requires compatible identical dtypes and vector IL |
| Tier 3C `ExecuteExpression` | Fused DSL expressions and no temporary arrays | One unsupported node demotes SIMD; `EXTERNAL_LOOP` is required unless one iteration |
| Whole-array `Execute*` helpers | Exact closed helper shape, especially scalar reduction/contiguous output | Separate family contracts/caches; most are not the current general elementwise route |
| `BufferedReduce` | Legacy explicit `BUFFER+REDUCE` schedule | No production callers; masked write-back remains unsupported |

For a struct-generic kernel, keep a typed-pointer fast branch and a byte-stride fallback. Add explicit vector/unroll code only after the canonical benchmark shows the route matters:

```csharp
public void Execute(void** p, long* s, long n) {
    if (s[0] == sizeof(float) && s[1] == sizeof(float)) {
        float* src = (float*)p[0]; float* dst = (float*)p[1];
        for (long i = 0; i < n; i++) dst[i] = MathF.Sqrt(src[i]);  // JIT → V256
    } else {
        byte* p0 = (byte*)p[0]; byte* p1 = (byte*)p[1];
        long s0 = s[0], s1 = s[1];
        for (long i = 0; i < n; i++)
            *(float*)(p1 + i * s1) = MathF.Sqrt(*(float*)(p0 + i * s0));
    }
}
```

The emitted Tier 3B shell already owns its vector remainder and scalar tail; do not duplicate that shell inside a Tier 3B scalar/vector body.

### Allocations

Separate iterator-state allocation from execution-call allocation:

- `NDIterRef.AdvancedNew` allocates unmanaged state plus dimension/operand blocks; buffering adds aligned blocks. `np.NDIterator` detaches and owns the same state.
- Whole-array helpers use `stackalloc` stride arrays; that is stack space, not a managed heap allocation. First use can allocate/compile a cached `DynamicMethod`.
- `ExecuteGeneric`/`ExecuteReducing` do not allocate a delegate. The iterator state already exists.
- `ForEach` does not manufacture a delegate; a capturing lambda supplied by the caller allocates, while a cached/static delegate does not.

**Custom-op tiers:**

| Tier | Per-call allocation | One-time allocation |
|------|--------------------|--------------------|
| Tier 3A (`ExecuteRawIL`) | Caller-provided emit callback; `ForEach` schedule | Compiled `DynamicMethod` cached by key for process lifetime |
| Tier 3B (`ExecuteElementWise`) | Operand-type array and caller emit callbacks (typically static/cached) | Compiled `NDInnerLoopFunc` cached by key |
| Tier 3C (`ExecuteExpression`) | Expression tree is allocated by the caller; auto-key walks the tree | Compiled inner loop cached by structural/explicit key |
| Tier 3C with `Call` | same as Tier 3C, plus the list of the objects it calls | same as Tier 3C; see [Memory model and lifetime](#memory-model-and-lifetime) |

**On several threads**, `np.evaluate` with `out:` scales with the cores, and without it hardly at all: a fresh result takes a buffer from a pool that all threads share and registers it with the garbage collector, which has one lock for that. Calls per millisecond of `x * x + 1` over 1,024 `float64`, each thread with its own arrays:

| | 1 thread | 8 threads |
|---|---|---|
| fresh result, disposed | 3,450 | 3,750 |
| `out:` | 7,590 | 45,870 |

The larger the arrays, the less it matters. Views (`a[2:5]`, `a.T`, `a.reshape(...)`) take neither the pool nor the lock.

---

## Summary

`NDIterRef` turns operands with different shapes, strides, offsets, orders, dtypes, masks, and overlap relationships into a deterministic pointer/window schedule. The public `np.NDIterator` owns that schedule across managed calls; typed iterators borrow it for allocation-free C# traversal; `np.nested_iters` links several schedules by re-basing child pointers.

**Three execution shapes.** `ForEach` drives a chunk delegate, `ExecuteGeneric`/`ExecuteReducing` drive a JIT-specialized struct, and the closed `ExecuteBinary/Unary/...` helpers call whole-array DirectIL delegates. Only custom Tier 3A/B/C kernels universally funnel through `ForEach`; caches are split by family.

**Custom ops.** `ExecuteRawIL` emits the whole `NDInnerLoopFunc`; `ExecuteElementWise` supplies scalar and optional vector value bodies inside the shared shell; `ExecuteExpression` lowers a typed DSL tree to that Tier 3B compiler. They preserve iterator chunk/window/mask semantics and share the custom inner-loop cache.

**Coalesce first.** A 3-D contiguous array should run as one flat SIMD loop, not a triple-nested loop. The iterator does this for you - as long as you don't set flags that disable it (`MULTI_INDEX`, `C_INDEX`, `F_INDEX`).

**Buffer selectively.** Cast/`CONTIG`/reduction/non-linear operands get aligned windows; contiguous, constant-stride 1-D, and scalar-broadcast operands can remain direct with true byte strides.

**Struct-generic is a template substitute.** Constraining a type parameter to `struct` lets the JIT specialize the driver for a concrete kernel type and removes delegate dispatch. Inlining and vectorization remain runtime- and body-dependent, so verify the exact hot path instead of assuming a particular tier threshold.

**Autovectorization is not a contract.** A simple typed-pointer or constant-byte-stride loop may vectorize after optimization; branch shape, runtime version, CPU, and caller context can change the result. Tier 3B's explicit vector body is the controlled SIMD route.

Everything else-flag parsing, `op_axes`, negative-stride flipping, index tracking, overlap solving, masked runs, and buffered write-back-protects correctness around the hot loop. The current gaps are explicit above; do not describe the subsystem as full parity until those boundaries are closed.

## See Also

- [IL Generation](il-generation.md) - the kernel side of the bridge
- [Broadcasting](broadcasting.md) - stride-0 iteration
- [Buffering & Memory](buffering.md) - buffer allocation and lifetime
