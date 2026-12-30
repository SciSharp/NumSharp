---
paths:
  - "src/NumSharp.Core/View/**"
  - "src/NumSharp.Core/Backends/Unmanaged/**"
  - "src/NumSharp.Core/Backends/NDArray*.cs"
  - "src/NumSharp.Core/Generics/**"
  - "test/NumSharp.Tests/View/**"
  - "test/NumSharp.Tests/Backends/Unmanaged/**"
---

# Shape, views and memory

## Shape

`Shape` is a `readonly struct` whose `ArrayFlags` are computed once, at construction:

```csharp
public readonly partial struct Shape
{
    internal readonly int _flags;         // cached ArrayFlags bitmask
    private readonly int _hashCode;       // read through GetHashCode()
    public readonly long size;            // total element count
    public readonly long[] dimensions;    // dimension sizes
    public readonly long[] strides;       // stride values (0 = broadcast dimension)
    public readonly long bufferSize;      // size of the underlying buffer
    public readonly long offset;          // base offset into storage
}
```

`ArrayFlags` (NumPy's `ndarraytypes.h`):

| Flag | Value | Meaning |
|------|-------|---------|
| `C_CONTIGUOUS` | 0x0001 | row-major contiguous |
| `F_CONTIGUOUS` | 0x0002 | column-major contiguous |
| `OWNDATA` | 0x0004 | the array owns its data buffer |
| `ALIGNED` | 0x0100 | shape bit (cleared by `setflags(align=False)`); `flags.aligned` also needs `UnmanagedStorage.IsDataAligned`, false over a caller's buffer at a misaligning byte offset |
| `WRITEABLE` | 0x0400 | false for broadcast views |
| `BROADCASTED` | 0x1000 | has a stride of 0 with a dimension > 1 |

O(1) properties: `IsContiguous` (`C_CONTIGUOUS`), `IsFContiguous`, `IsBroadcasted`, `IsWriteable` (false for broadcast
views), `IsSliced` (offset != 0, a different size, or non-contiguous), `IsSimpleSlice` (`IsSliced && !IsBroadcasted`, the
fast offset path). `GetOffset(coords)` and `GetCoordinates(offset)` translate between coordinates and a storage offset.

Shapes and arrays share dimension and stride arrays (an allocation keeps its caller's shape, an elementwise result keeps
its input's), which is safe only because nothing public writes into them: `Shape` has no setter (its indexer included);
`a.shape`, `Shape.Dimensions` and `Shape.Strides` return copies (NumPy's tuples); every public constructor, conversion
and method that takes a caller's `long[]` copies it (NumPy's `PyArray_IntpConverter`). The one opt-out is named: the
`Shape(dims, order = 'C', copy = true)` and `Shape(dims, strides, copy = true)` constructors keep the array itself under
`copy: false`, for an array nothing will write into again (a later write changes the dimensions of every array built on
the shape but not its size or buffer). Inside Core:
- read the shared fields `x.Shape.dimensions` / `x.Shape.strides`, never `x.shape`, `x.Shape.Dimensions` or
  `x.Shape.Strides`, each of which allocates on every read;
- build a shape over an array Core created with `new Shape(arr, copy: false)` (also `new Shape(arr, order, copy: false)`,
  `new Shape(dims, strides, copy: false)`, and `x.reshape(new Shape(arr, copy: false))`), never `new Shape(arr)` or
  `(Shape)arr`, which copy; `copy` goes by name (a positional `false` lands on `order` and does not compile);
- inline values (`new Shape(3, 4)`, `a.reshape(2, 3)`, `a.resize(2, 3)`) bind `params ReadOnlySpan<long>` overloads and
  allocate once.

## Views

Slicing returns a view that shares memory: `original["2:5"][0] = 999` writes `original[2]`; `.copy()` makes a copy.
A view keeps its source's engine (`UnmanagedStorage.Engine`: `Alias`, the new-storage slice paths of `GetViewInternal` /
`GetData`, broadcast and buffer views set it), and an engine binds what it computes to itself (`TensorEngine.NewArray` /
`NewScalar`), so a new view creator copies `Engine` too.

- `Slice` (`View/Slice.cs`) parses Python notation (`"1:5:2"`) into `Start` / `Stop` / `Step`; `SliceDef` holds the
  absolute indices, and `SliceDef.Merge()` composes a slice of a slice. Special instances: `Slice.All` (`:`),
  `Slice.Ellipsis` (`...`, fills the missing dimensions), `Slice.NewAxis` (inserts a dimension), `Slice.Index(n)` (one
  element; the dimension is dropped). A zero step is legal to BUILD (`new Slice(0, 5, 0)`, `np.s_["::0"]`, as Python's
  `slice`) and refused when USED: `Slice.ToSliceDef`, which every getter, setter and view resolves through, raises NumPy's
  `ValueError: slice step cannot be zero` (`PySlice_Unpack`; gate `View/Slice.Tests.cs`).
- Broadcasting aligns shapes from the right; each dimension pair must be equal or contain a 1, which stretches.
  `DefaultEngine.Broadcast` (`Backends/Default/ArrayManipulation/Default.Broadcasting.cs`) resolves the shapes.
- `np.broadcast_to` views are always read-only. `np.broadcast_arrays` is NumPy 2.5.4's
  (`NDArray.BroadcastArraysMember`, `Backends/NDArray.StrideTricks.cs`): an operand already of the broadcast shape comes
  back as itself (a matrix / chararray operand as its plain view), every other result is a view writeable exactly when
  its operand is (`_writeable_no_warn`), so the view of a read-only array or of a broadcast_to view stays read-only.
  NumPy's FutureWarning on the first write through a writeable stretched view is not modelled. Gate:
  `Creation/np.broadcast_arrays.Writeable.Test.cs`.
- The operators live in `Operations/Elementwise/`: `NDArray.Primitive.cs` (`+ - * / %` and unary `-`, delegating to
  `TensorEngine.Add` / `Subtract` / …; a scalar operand is wrapped by `NDArray.Scalar()`) and `NDArray.Equals.cs` /
  `NDArray.Greater.cs` / `NDArray.Lower.cs` (comparisons returning `NDArray<bool>`). Indexing is
  `Selection/NDArray.Indexing*.cs` (`selection-indexing.md`).

- A packed record field can start an `int32` every five bytes, and a non-native field retains its byte order.
  These views keep the same counted buffer and use byte units for `Shape.offset`, `Shape.strides` and the buffer extent.
  Use `UnmanagedStorage.StrideUnit` to scale a layout quantity, `ItemBytes` for the size of a cell, and `DataAddress`
  for the first cell's address in a byte-aware path. `Address` and `InternalArray` guard paths that assume offsets
  are typed element indices. Typed element access and descriptor transfers read and write the underlying bytes directly.

A view keeps its owner's buffer alive, and so does a byte-reinterpreting alias:
- Every NDArray holds one counted reference on its storage's slice (`TryAddRef` at construction, `Release` on `Dispose`),
  and an ordinary view shares the owner's slice.
- An array costs the garbage collector ONE finalizable object, the `OwningDisposer` of its buffer, and a view none:
  `NDArray` has no finalizer. .NET registers a finalizable object under a lock of its heap, so a second one per array (or
  one per view) made eight threads slower in all than one. So the reference of a DROPPED array stays counted: the buffer
  goes with the last `Dispose` when every array over it was disposed, else with the collection that finds the `Disposer`
  unreachable, and the count is an upper bound of the arrays alive. Never add a finalizer to `NDArray` or a view-like class; a
  holder that is no array and takes a reference of its own (a bridge's lease) gives it back with `IArraySlice.Abandon` in its
  finalizer, never `Release`. Gates: `Backends/Unmanaged/DroppedArrayTests.cs`, `ArcLifecycleTests.cs`.
- WHETHER A BUFFER IS SHARED (`ndarray.resize`'s refcheck, `UnmanagedStorage.References.cs`): a count of one is a no. A larger
  one may be a dropped view's, and only the collector knows: `TryExchange` gives the array its new storage, takes its arrays
  out of the thread's open scopes, collects, and asks a weak handle whether anything still reaches the old buffer's
  `Owner`; if so, everything goes back. It costs nothing where nobody shared the buffer, 0.1 to 0.4 ms after a recent view and a
  full collection after an old one or a refusal. Unoptimized code (a Debug build, a method's first calls) keeps a method's
  temporaries until it returns, so a view that the resizing method dropped itself still counts there: `using`, or
  `refcheck: false`. A method that runs before the collection and touches the old storage must have returned: `NoInlining`, and
  no `self.Storage` in the caller. Gate: `ResizeReferenceTests.cs`.
- A view that reinterprets the bytes as another element type (a complex array's real/imaginary lane through
  `np.real`/`np.imag`/`.real`/`.imag`, `view(dtype)`, `getfield`) gets a slice of its own from `ArraySlice.WrapShared`,
  with an `AllocationType.Forward` disposer that forwards `TryAddRef`/`Release`/`Abandon`/`IsReleased`/
  `IsUniquelyReferenced` to the owner's slice (an alias of an alias reaches the owning block).
- NumPy's consequences follow: the owner's refcount counts each live alias, so `ndarray.resize(refcheck: true)` refuses
  while one lives, and the buffer returns to the pool when the last of owner and aliases is released. Gate:
  `Backends/Unmanaged/ArcLifecycleTests.cs` (`ReinterpretingAlias_*`).
- A method that reads an operand's raw pointer and runs a kernel with no later use of the operand needs that operand
  rooted, or optimized code lets a temporary operand's block be finalized under the kernel: an `[NDScoped]` method gets
  its operands rooted by the weaver (`ScopeWeaver.InjectParameterAnchors`), an unscoped entry point carries
  `[NDAnchored]`; never a hand-placed `GC.KeepAlive` (the lifetime gate: `oracle.md`).
- An internal alias must be disposed, or created inside an `[NDScoped]` member: with an undisposed one the CALLER's own
  `Dispose` frees nothing, for good (the ownership gate of `oracle.md` fails on it). The same goes for a result returned
  through a second object: `a.reshape(...).T` and `fresh.AsGeneric<T>()` leave the first one counted on the result's
  buffer (scope the method, or hand a fresh array over with `IntoGeneric<T>()` / make a 0-d one with
  `TensorEngine.NewTypedScalar`). The `real`/`imag` setters and `setfield` are `[NDScoped]`;
  `view<T>()` and `getfield<T>()` construct the typed array directly (an untyped NDArray followed by `AsGeneric<T>()`
  would build a second NDArray).

Allocating from a view's Shape is safe. A `Shape` carries a view's strides, offset and buffer size next to its
dimensions, so `np.empty(x.Shape)` must not hand the allocator the view's addressing:
- Every allocating entry point (`UnmanagedStorage.Allocate(Shape, …)` behind `new NDArray(dtype, shape)`, `np.empty` and
  `np.zeros`, plus the `np.ones` and `np.full` cores) routes the shape through `Shape.ForFreshAllocation()`
  (`View/Shape.Allocation.cs`). A layout that already describes a fresh buffer (offset 0, buffer size == element count,
  dense C/F or a KEEPORDER permutation) is kept: the `copy(order='K')`, `NpyIterOutputShape` and `ConcatOutputShape`
  callers allocate exactly such shapes. Any view layout (a step, an offset, a negative stride, a broadcast, a contiguous
  slice reporting its parent's buffer) is laid out again in C order, NumPy's answer for a dims-only request. The result
  is always writeable.
- A zero-size allocation gets ALL-ZERO strides, whatever layout was asked for (`PyArray_NewFromDescr_int`: "Make sure all
  the strides are 0"): `np.zeros((2, 0, 3))`, an empty ufunc result, an empty keepdims reduction. A VIEW of extent 0
  is not an allocation and keeps the strides its slicing computed (`a[:0]` of a (4, 3) int64 array has `(24, 8)`).
  On an empty indexed axis NumPy resets the step to 1 and start to 0, so `Shape.Slice` uses the parent's stride.
  The buffer export recomputes
  strides for every contiguous array (`MemoryView.strides`, NumPy's `_buffer_info_new`), so
  `np.empty((0, 3)).data.strides` is `(24, 8)`.
- A shape used only for its dimensions (NumPy's `size` tuple, every `np.random` sampler) goes through the stricter
  `Shape.AsClean()`, which also re-lays out a dense F or permuted view (a sampler fills in memory order, so `x.T.Shape`
  would transpose the draws) and returns its input unchanged when it already is the C layout.
- The wrap constructors `new NDArray(Array | IArraySlice, Shape, order)` (and the `NDArray<T>` twins) are NumPy's
  `np.ndarray(shape, buffer=…, order=…)` and read only the shape's dimensions (`Shape.ForWrappedBuffer`): C strides, or F
  for `order='F'` at any rank, offset 0, writeable. `'A'`/`'K'` mean C and an invalid code is NumPy's `ValueError`
  (`OrderResolver.ResolveBufferOrder`). NumPy's size rule: a smaller buffer is `TypeError: buffer is too small for
  requested array`, a larger one is read from its start (a prefix sharing the caller's memory), and the lone `-1` takes
  every element.
- Internal code that must install a specific layout over a fresh buffer (`np.ones`'s KEEPORDER result) uses
  `new UnmanagedStorage(IArraySlice, Shape)`, which trusts its layout like NumPy's C API.
- An `order` argument is read by NumPy's `PyArray_OrderConverter` texts: `OrderResolver.Resolve` (A / K against a source
  array; without one, a creation function's `only 'C' or 'F' order is permitted`), `ResolveBufferOrder` (a caller's
  buffer: every order but F is C) and `Convert` (the parse-time conversion, for a function that decides later what each
  order means) raise the ValueError `order must be one of 'C', 'F', 'A', or 'K' (got 'Q')`, and accept every letter in
  either case (np.nditer included). `memoryview.tobytes` keeps CPython's rule (upper case only, None is C).
- Gates: `View/Shape.ForFreshAllocation.Tests.cs`, `View/Shape.Immutability.Tests.cs`, `View/Shape.CallerArrays.Tests.cs`,
  `Creation/FreshAllocation.ViewShape.Tests.cs`, `Creation/WrapConstructor.ViewShape.Tests.cs`,
  `RandomSampling/RandomSizeViewShape.Test.cs`, and the oracle replay `FuzzCorpusTests.RandomApiSizeLayouts` (every
  random overload that takes a `Shape`, its size handed over as a view's layout of the same dimensions).

`NDArray<T>.reshape(Shape)` / `reshape(ref Shape)` read only the dimensions of their argument, like the untyped
`NDArray.reshape(Shape)` (`ReshapeCore`): they pass `newShape.AsClean()` on, so a plain dimension list is kept as it is
and any other layout is laid out again in C order. `reshape_unsafe(Shape)` (typed and untyped) installs the Shape it is
given: it is the unchecked relabel broadcasting uses. The typed overloads copy a non-contiguous source where the untyped
route returns NumPy's strided view (`_attempt_nocopy_reshape`), a view/copy difference rather than an addressing error.
Gate: `Manipulation/TypedReshapeViewShapeTests.cs`.

## The buffer pool

- Each exact-size bucket holds its newest pointer in `_first` and older returns in `_overflow`.
  Both count toward the same depth limit. A take can leave the slot empty above a nonempty stack.
  Keep `PoolScan` in the ownership oracle synchronized with both fields.

- On a miss or low-water hit, `SizeBucketedBufferPool` checks for net growth of at least
  `PaceThresholdBytes` **before** charging the incoming buffer. `Take` and `TakeZeroed` charge only
  after successful allocation. `Return` and `AccountForeignRelease` reduce that window with a
  compare-and-swap loop, floored at zero because a finalizer may belong to an older window.
  `BookForeign` / `ReturnForeign` use a separate growth window. All routes still balance the shared
  outstanding bytes and coarse GC pressure. A paced gen-0 collection does not guarantee that a
  promoted wrapper has been reclaimed. See `PoolPacingTests` and [empty-allocation.md](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/empty-allocation.md).

- Zeroed requests can reuse exact-size buffers from 512 B through 1 MiB on Linux and from
  512 B up to the 128 KiB VirtualAlloc threshold (exclusive) on Windows.
  `ClearRecycled` skips writes only over complete blocks whose bytes were all checked for zero.
  It clears any other suffix in full. Never infer contents from a previous owner's flags or
  dtype. Misses and other sizes retain calloc, and guard pages bypass reuse. The handout
  increments `ZeroedAllocs` once. See [float16-110.md](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/float16-110.md).

- At 64 MiB and above, the typed scalar fill constructor uses zeroed storage only for an all-zero
  bit pattern after conversion. Signed zero and Decimal scale matter. `NUMSHARP_STREAMING_FILL_MB`
  controls aligned AVX stores for scalar fills. Zero disables them. See [creation-fill.md](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/creation-fill.md).

- All uninitialized `UnmanagedMemoryBlock<T>` requests from 64 MiB, including nonzero fills,
  can reuse one exact-size block across dtypes after the last owner releases it. The first return
  records the size. A second matching return can retain the block subject to memory pressure and
  the lower of `NUMSHARP_FILL_CACHE_MB` (default and maximum 256 MiB) and 1/16 of the process
  memory budget. Zero disables retention. This slot is separate from the ordinary buckets.
  Use `NewArray(dtype, shape, false)` when the kernel overwrites the result. Never assume a
  fresh allocation contains zeroes based on its size. See [journey5-float64-reuse.md](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/journey5-float64-reuse.md).

- The same single slot serves square `tri` from 64 MiB and square float32 `eye` from 128 KiB to below
  64 MiB. `TakeMatrix` reports a known zeroed allocation on a miss. Treat every hit as dirty, even
  for a previous diagonal matrix. Free a declined return directly so it cannot accumulate in an ordinary
  bucket for each distinct side. View lifetime, pressure checks and the cap still apply.
  See [square-matrices.md](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/square-matrices.md) and `SquareMatrixTests`.

- Buffers of one page or more (`SizeBucketedBufferPool.AlignedMinBytes` = 4096) start on a 64-byte boundary
  (`BufferAlignment`), whether fresh, zeroed, reused from a bucket or outside the pooled window. The C allocator aligns to
  16 bytes, which makes every second 32-byte vector load cross a cache line in half of all buffers; a kernel can align
  one stream with a prefix (`AlignmentPeel`), only the allocator aligns all of them.
- The pool allocates a block 80 bytes larger, hands out the first boundary a header past its start, and keeps the
  block's own pointer and the requested size in that header. A header rather than `NativeMemory.AlignedAlloc`: the zeroed
  path must stay `calloc` (lazily zeroed pages for a large `np.zeros`), and with the header both paths end in the same
  `NativeMemory.Free` on every operating system. Every Native block comes from the pool's `Take` / `TakeZeroed` (two
  sites in `UnmanagedMemoryBlock`).
- `Return(ptr, bytes)` must get the size the buffer was taken with: the size selects the bucket and tells whether the
  buffer has a header (a `Debug.Assert` compares it with the header's). Never free a pool pointer directly.
- A cache line, not a page: a page boundary would cost up to 4 KB a buffer and put every stream of a many-operand kernel
  (`np.evaluate`, `np.where`) in the same cache set at each step; the distance between operands' page offsets does not
  change kernel speed.
- Memory NumSharp did not allocate goes through the pool's accounting, never one `GC.AddMemoryPressure` per object: the
  GC counts every addition toward its next full collection even after the matching removal, so add-and-remove per
  object runs gen-2 collections in a loop that disposes everything (45 per 5,000 ORT owning views of 602 KB).
  `AccountForeignAllocation` / `AccountForeignRelease` are for memory NumSharp allocates outside the buckets (VirtualAlloc
  blocks, StringDType arenas) and count as hand-outs. `BookForeign` / `ReturnForeign` are for memory a foreign runtime
  owns that NumSharp keeps alive or handed out (a `ToOrtValue` result, an ORT owning view's lease, a pythonnet view's
  lease), and for a MANAGED array a view pins (the ML.NET, Tensors and ORT `DenseTensor<T>` leases: the GC counts the
  array, but a forgotten view's pin keeps it alive past the collection that found the view dead, and unbooked forgotten
  views of large arrays grew to 1.9-2.7 GB). They move the outstanding total and its 64 MiB pressure chunks, and pace one gen-0 collection per
  `PaceThresholdBytes` of net GROWTH of the bookings, but are NOT hand-outs. A booking counted as a hand-out made the next
  ordinary pool miss pace a collection in a loop that disposed every view. Gate:
  `Backends/Unmanaged/ForeignBookingTests.cs`.
- Gates: `Backends/Unmanaged/PoolBufferAlignmentTests.cs`, and the unit suite in a Debug build (where the `Debug.Assert`
  on the returned size is live).
