---
paths:
  - "src/NumSharp.Core/Selection/**"
  - "src/NumSharp.Core/Indexing/**"
  - "src/NumSharp.Core/Creation/np.tri.cs"
  - "src/NumSharp.Core/Backends/NDArray.{PythonLiteral,ShapeBase,TwoDimBase}.cs"
  - "src/NumSharp.Core/Backends/Unmanaged/UnmanagedStorage.{Mapping,ItemSelection}.cs"
  - "src/NumSharp.Core/Backends/Default/Indexing/Default.{RavelMultiIndex,UnravelIndex,BooleanMask}.cs"
  - "src/NumSharp.Core/Backends/Kernels/Direct/*{Take,Put,Place,PutMask,Select,GatherFlat,DiagWrite,TakeAlongAxis,PutAlongAxis,TakeLeading}*.cs"
  - "test/NumSharp.Tests/{Indexing,Selection}/**"
---

# Selection and indexing

## Index forms

- ONE indexer per array class, NumPy's `__getitem__(key)` / `__setitem__(key, value)`: `NDArray` has only
  `public virtual NDArray this[params object[] key]`, one `__getitem__(object key)` and one `__setitem__(object key,
  object value)` (an `object[]` / `Slice[]` / C# tuple key is the index tuple; a typed `int[]` / `bool[]` key is ONE
  entry, NumPy's list: an index array or a mask). Gate `Selection/NDArray.Indexer.OneSignature.Test.cs`.
  - Integer and slice-string indexing (`nd[0]`, `nd["1:3"]`, `nd["::-1"]`); boolean masks (`nd[mask]`; `nd[mask] = v` is
    `TensorEngine.BooleanMaskSet`, NumPy's `array_assign_boolean_subscript`, below); fancy indexing (`nd[indices]`).
  - Structured arrays also use field names and titles as string keys. A `string[]` selects a shared record view with the
    original item width and the selected fields' offsets, even with a packed layout. A single field uses `getfield`, so
    its byte strides must be expressible in whole field elements and its scalar dtype must use native byte order.
  - A raw `int[]`/`long[]` as the ONLY index is fancy (NumPy parity): `nd[new int[]{0,2}]` selects rows 0 and 2 (shape
    `(2,…)`), not the element at `(0,2)`. `nd[0,2]` (separate scalar ints) is a coordinate. Coordinate access by array is
    `nd.GetData(int[]/long[])` (`Backends/NDArray.cs`), and internal coordinate callers must use it.
  - The dispatch: a `Slice[]` passed whole, ONE string (slice notation, comma-separated), or entries that are each a
    `Slice`, a string (one slice) or an integer of a type C# converts to `int`/`long` (`sbyte` … `uint`, `long`, `char`,
    `nint`) take the view body (`TryBasicIndex`: `GetView` + `AssignThroughView`); a lone `NDArray<bool>` takes the mask
    body; everything else the general one. Trap: the general path has no `case long` / `case short` for a single entry,
    so without that pre-dispatch `a[5L]` would raise "only integers…"; a `ulong` keeps the general path (no implicit
    conversion to `long`).
  - `NDArray<T>` overrides the GETTER only, returning `NDArray<T>` (C# lets an override narrow its type only without a
    setter, CS1715); the setter is `NDArray`'s, so through an `NDArray<T>` variable the value must be an `NDArray<T>` or a
    `T` (`implicit operator NDArray<T>(T)`: `typed[0] = 3.14`, `mask[m] = false`); assign an untyped value through an
    `NDArray` reference or `__setitem__`. There is no scalar indexer: an element is NumPy's scalar, a read-only 0-d
    COPY (`ItemScalar` / the typed `TypedItemScalar`: `array_item`, copied from the element's offset), read with a cast
    (`(double)typed[0]`) or, in a hot loop, `GetValue<T>(…)` (about 9 ns; the item costs about 0.55 µs disposed and 1.3 µs
    left to the finalizer, most of it the 0-d allocation). Library code that needs a VIEW of an index that may name every
    axis calls `BasicIndexView(slices)`, never the indexer (a write into the item would be lost, and an undisposed item
    leaves a pooled buffer to the finalizer, which the scope gates count). Every key of a read-only NumPy scalar indexes
    a copy of its value (`gentype_subscript`: `s[...]` is a writeable 0-d array, a refused key is `IndexError: invalid
    index to scalar variable.`). Virtual dispatch reaches the
    override through an `NDArray` reference too, so a typed array's selection is an `NDArray<T>` at run time. Trap: an
    advanced result is wrapped over its OWN storage object (`new NDArray<T>(result.Storage)`, then the untyped wrapper
    disposed), never `MakeGeneric`: an alias reads as a view, so the gather would lose `flags.owndata`.
  - `NDCharArray` and `NDMatrix` HIDE the indexer (`new`), they do not override it: their rules (a stripped element; a
    matrix row or column) apply through their static type, while library code that receives such an object as `NDArray`
    indexes it as a plain array (an `NDArray` member reached through a subclass object computes on its plain view,
    `[PlainReceiver]`: `np.piecewise`'s `x[cond]` would otherwise gather a `(1, K)` matrix). `NDMatrix` also keeps
    `NDArray this[long row, long column]`. `NDListArray` (not an `NDArray`) has one `NDListArray this[params object[]
    key]`: a full integer index is the list's 0-d stand-in, an index array or mask gathers the ids (the lists are shared,
    as NumPy's object pointers), the pieces come from `item()` / `tolist()`.
- An index is read as NumPy's `prepare_index` reads it (`Selection/NDArray.Indexing.PrepareIndex.cs`), and a store
  follows `array_assign_subscript` (gates `Selection/*.NumPyPort.Test.cs`):
  - Entries: a double / float16 / decimal is refused; a C# bool is NumPy's 0-d bool array (alone the 0-d mask, beside
    other entries an advanced entry); a 0-d integer array with no index array beside it is a VIEW index
    (`HAS_SCALAR_ARRAY`: the getter copies the view in K order, the setter assigns through it); `Slice.Index(n)` and the
    notation `"n"` beside an advanced entry are NumPy's integer (`NormalizeIndexInputs` turns them into longs).
  - Errors in NumPy's order: the boolean indices' shapes (a mask with more dimensions than the array is `too many indices
    for array: array is 1-dimensional, but 2 were indexed`, checked first; then the first mask axis of non-zero length
    that differs, `boolean index did not match indexed array along axis 1; size of axis is 3 but size of corresponding
    boolean axis is 4`; a zero-length mask axis matches any length), an index array neither integer nor bool (empty and
    0-d included: `arrays used as indices must be of integer (or boolean) type`, before the too-many check), the
    integers' bounds, the index arrays' broadcast (`... with shapes (2,) (3,) `, a space after every shape), then the index
    arrays' values.
  - Placement: the advanced block goes in FRONT when a slice, a new axis or the ellipsis separates two advanced entries,
    an ellipsis that spans no axis included (`AdvancedEntriesAreConsecutive` reads the tuple as given, not the
    ellipsis-expanded list).
  - Stores: the index is validated, the value converted with the array's own descriptor (a list item by item through its
    setitem; a list into a view limited to the view's rank; an array into a view is `PyArray_AssignArray`, leading unit
    dimensions stripped), then the index arrays' values are checked. The caller's key array is never written
    (`NormalizeIndexInputs` copies it at the first conversion).
  - The typed fetch and store are `UnmanagedStorage.MapIterGet` / `MapIterSet`
    (`Backends/Unmanaged/UnmanagedStorage.Mapping.cs`); NDArray's protected `FetchIndices` / `SetIndices` / `...ND` /
    `...NDNonLinear` forward to them. The boolean-mask getter's result is not zero-filled: both of its gathers write every
    element, so `DefaultEngine.BooleanMask` allocates with `NDArray.ForOverwrite`.
  - A leading boolean mask (fewer axes than the array) names whole rows even when every trailing extent is 1: the getter's
    NDIter gather lays it across the trailing block (`BroadcastMaskAcrossBlock`), and only a mask of the array's FULL
    rank is the element mask itself. `a[mask, 0:1]`, `a[mask, -1:]` and an `(n,)` mask over a strided `(n, 1)` view are
    NumPy's `(k, 1)` selections (`Selection/BooleanMaskingTests.cs` `LeadingMask_*`).
- `a[mask] = v` with a mask whose bytes lie side by side goes through `SelectedElements.Fill` (one value) and `.Assign` (as many
  as are selected), one mask vector at a time (`Backends/Kernels/SelectedElements.cs`): a test per element mispredicts at half the
  elements of a scattered mask, 5 ns each. An element that is not selected is never written, not even with its own value, and no
  value behind the last one is read. A stepped mask keeps the loop with a test per element. A dense array under a dense mask of
  its own shape skips the iterator, too (`BooleanMaskSetRun`): over ten elements the iterator and the arrays made for the value
  were two thirds of the call. Gate: `Selection/MaskAssignmentTests.cs`, `NarrowKernelFenceTests`.
- `np.take` along the last axis of four rows or more goes through `Backends/Kernels/RowGather.cs`: the indices are resolved once, by the mode's rule and
  with its error, and each row is loads and stores of 1 to 16 bytes (a million float32: 0.6 ms, was 1.7). Other axes and widths keep
  `DirectILKernelGenerator.Take.cs`, a flat take `.GatherFlat.cs`. Gate: `Backends/Kernels/RowGatherTests.cs`.
- `NDArray.PrepareAssignedValue` (`Selection/NDArray.Indexing.AssignedValue.cs`) is NumPy's MapIter value rule for every
  index-array assignment: a value with more axes than the selection loses its leading axes (a `(1, N)` matrix row fits an
  `(N,)` selection), and a value that does not fit raises `shape mismatch: value array of shape ... could not be
  broadcast to indexing result of shape ...` before anything is written. A boolean mask of the array's own shape follows
  `array_assign_boolean_subscript` (a value with two or more axes is TypeError; a wrong length is `NumPy boolean array
  indexing assignment cannot assign 3 input values to the 6 output values where the mask is true`).
- The fancy-index operator runs the take/put kernels: `a[idx]`, `a[idx] = v`, `m[ridx]`, `m[ridx] = row` (ONE integer
  index array over a C-contiguous source of any rank) go through `Selection/FancyIndexKernelRoute.cs`: a flat
  gather/scatter (`DirectILKernelGenerator.GatherFlat.cs`: a compile-time element width, running cursors, NumPy's
  `check_and_adjust_index` as one add and one unsigned compare) for primitive-width slabs, and the general take/put
  kernels (`cpblk`) for whole-sub-array slabs. The setter pre-validates every index with a `Vector<T>` bounds scan before
  its first store (NumPy's `mapiter_trivial_set`), so a bad index leaves the array untouched. The IndexError text, the two
  value-broadcast ValueError texts, last-write-wins on duplicates, and view offsets on source and index array
  (`Storage.Address + Shape.offset × itemsize` serves contiguous and strided slices) are pinned by `Indexing.KernelRoute.Tests`.
  Two index arrays, a slice plus an index array, F-order source rows and a strided index view run the slower delegate
  route.
- int32 indices are read in place (`idx32` kernel variants; `np.array(new int[]{…})` is int32), and `np.take`/`np.put`
  read them in place too. NumSharp indexes with int64 everywhere; the int32 load width exists because widening an int32
  index array into an int64 temp costs more than reading it in place, while an int32 index costs the same as an int64 one.
  All index arithmetic stays int64 (the int32 is sign-extended on load). Drop the variants if that stops being true.
- Fancy indexing does not follow NumPy's result-layout rules (`a[:, idx]` is C-ordered and owning, where NumPy returns
  its transposed MapIter view), and an N-D index array that is not C-contiguous beside a slice / ellipsis / integer is
  read in memory order: pinned in `OpenBugs.FancyIndex.cs`.
- A subshaped fancy SET (fewer axes than ndim: `arr[[0,2]] = v` on a 2-D+ array writes a whole trailing sub-array per
  index) into a non-contiguous destination (transposed, F-contiguous, row/column-strided, negative-stride) goes through
  `SetIndicesNDNonLinear<T>`, an odometer over the trailing `subShape` axes that advances the destination offset through
  the view's strides (from the C-contiguous value buffer broadcast to `retShape`); a C-contiguous destination takes the
  block-copy `SetIndicesND<T>`. Gates: the index oracle's `order='K'` setter cases (`gen_index_oracle` copies view bases
  with `order='K'`, so the SET runs into a non-contiguous destination) and `AuditV2` `T1_15a`/`T1_15b`.

## Storing a C# literal

Every store entry point packs a C# literal as NumPy's `PyArray_Pack` of a Python scalar (gates section S of the
`weak_scalar` tier, zero excuses, and `Indexing/np.store.PythonLiteral.Test.cs`).
- The marks. An `NDArray` parameter receives the literal `1000` and an explicit `np.array(1000)` as the same 0-d array,
  and NumPy stores them differently (`a[0] = 1000` on int8 raises `OverflowError: Python integer 1000 out of bounds for
  int8`; `a[0] = np.array(1000)` casts to -24). So the implicit conversion operators MARK the 0-d array
  (`Backends/NDArray.PythonLiteral.cs`): an integer primitive / `float` / `double` / `Complex` is `WasPythonLiteral`
  (NumPy's own `NPY_ARRAY_WAS_PYTHON_LITERAL` flag), a `Half` / `char` is `WasNumPyScalar` (`np.float16` / `np.uint16`);
  `bool` and `decimal` are unmarked. The mark belongs to that one object (a view, copy, reshape or result is unmarked);
  `NDArray.Scalar(x)` / `np.array(x)` build an unmarked, strong 0-d. The store paths read the marks, and so do the ufuncs
  and the comparisons (NEP 50: only a `WasPythonLiteral` operand is weak, `ufuncs.md`); library code that means a Python
  number builds its operand with `NDArray.PythonLiteral(x)`.
- The pack. `NDArray.PackForStore(value, dtype, pyArrayPackRoute)` packs a marked value with `ReductionInitial.TryPack`
  (the complete `PyArray_Pack` port: a Python int range-checked with the LP64 texts, a float truncated then range-checked,
  NaN / inf / complex refused with Python's texts, an int past 2^53 rounded TWICE into float16 / float32, a bool dtype
  takes the truth). A NumPy scalar follows NumPy's route split: the `PyArray_Pack` routes (an integer index, a slice or
  ellipsis view, `fill`, `flat[i]`, `np.pad`) int()-convert it with the range check into a SIGNED integer
  (`a[0] = (Half)300` on int8 raises); the `PyArray_FromAny` routes (fancy, mask, `np.put`, `putmask`, `place`,
  `put_along_axis`, `insert`, `full`, `asarray`, flat slices) CAST it (44).
- The entry points: the indexer setters (`UnmanagedStorage.SetData` after an integer index's bounds check; the fancy core
  after the too-many-indices check but BEFORE the index bounds, as NumPy; the mask setter after the mask's shape check;
  an empty selection packs too), `fill` (`CoerceFillValue`, one `TryPack`), `np.full` / `full_like` (NumPy's
  `copyto(casting='unsafe')`: a Python int range-checked, a float or complex cast unsafely,
  `UnmanagedStorage.TryCopytoUnsafeScalarElement`), `np.put`, `putmask`, `place`, `put_along_axis`, `insert`,
  `fill_diagonal` (it packs before its early returns, so an empty array still refuses), the flat iterator (`flat[i]`
  reports any pack failure as NumPy's `ValueError: Error setting single item of array.`) and `np.asarray(literal, dtype)`.
  `np.pad` stores one or two constants as NumPy scalars (`ReductionInitial.PackNumPyScalar`: `_as_pairs` runs
  `np.array(constant_values)`, so int8 refuses 1000 where uint8 pads with 232) and a larger table as the Python scalars
  of its `tolist()` (`TryPack`: `-1` into uint8 raises).
- `None` is a value in every store route: a C# `null` where NumPy passes `None` stores NumPy's setitem of `None`: float
  NaN as NumPy's `NPY_NAN` (the POSITIVE quiet NaN, `0x7ff8…` / `0x7fc00000` / `0x7e00`; .NET's `double.NaN` is
  negative), complex `nan+nanj`, bool `False`, `'None'` truncated to an `S` / `U` width, a `StringDType`'s NA object or
  `'None'`; every integer dtype and `char` raise `int(None)`'s TypeError, `decimal` Python's `decimal.Decimal(None)`
  TypeError. ONE primitive: `ReductionInitial.PackNone` / `PackStore` / `BoxNone` (store paths never call `TryPack` with a
  null: there null means a reduction's `initial=None`) and `NDArray.NoneForStore(descr)` (a 0-d value of any
  descriptor). Each route converts at NumPy's point, so the errors keep NumPy's ORDER: the indexers after an integer
  index's bounds but before a fancy index's, and for an empty slice; `fill` even when empty; `np.put` / `putmask` /
  `place` after the target, index-cast and mask-size checks; `np.insert` after a scalar position's check, and for an
  EMPTY position list too; the flat iterator's slice / list setters convert the value BEFORE resolving positions. Three
  routes see `None` as NumPy's 0-d OBJECT array, cast per element: `np.full` / `np.full_like` (an empty result converts
  nothing) and `np.copyto(dst, (NDArray)null)` (`'unsafe'` only, converted once up front for a destination of more than
  one element, not for `StringDType`, whose descriptor NumPy's `REFCHK` exempts). `np.full(shape, null)` /
  `np.asarray((NDArray)null)` / `np.asanyarray(null)` WITHOUT a dtype are NumPy's object array, refused
  (`NDArray.NoneWithoutDtype`); with one they build the 0-d value (`np.asanyarray(null, dtype)` binds the `MemoryView`
  overload, which therefore treats null as None). Divergences: `np.pad(constant_values: null)` is the omitted default (C#
  cannot tell an explicit null). Gates: the string oracle's `storenone` section, `Backends/NoneStoreTests.cs`.
- Kept as casts: `SetValue` / `itemset` (NumSharp's low-level typed setters; `itemset` is gone from NumPy 2.0), an
  unmarked 0-d array everywhere, and an item from integer indexing (`a[i] = b[j]`: NumPy's `b[j]` is a NumPy scalar,
  which a SIGNED integer destination would range-check: `[Misaligned]`). Text into a numeric store is parsed like NumPy's
  setitem of a Python `str` (`float64.fill("5.5")` is 5.5, `int32[0] = "hello"` raises `invalid literal for int() with
  base 10: 'hello'`).

## Reading a scalar out: the explicit operators

`(int)a`, `(double)a`, `(bool)a` … are NumPy's `int(a)` / `float(a)` / `bool(a)`
(`Casting/Implicit/NDArray.Implicit.ValueTypes.cs`).
- The numeric targets (`int()` / `float()` / `complex()`) take a 0-d array only: any other rank, a one-element `(1,)` or
  `(1, 1)` array included, raises NumPy 2.x's `TypeError: only 0-dimensional arrays can be converted to Python scalars`,
  checked before the element (`(int)np.array(new[] { 1j })` gets this, not the complex refusal).
- `(bool)a` is NumPy's truth test (`array_nonzero`), not a 0-d conversion: the only element of a one-element array of ANY
  rank, read through the view's strides and offset (`(bool)np.array(new[,] { { 0.0 } })` is False); more than one
  element raises `ValueError: The truth value of an array with more than one element is ambiguous. Use a.any() or
  a.all()` and an empty array ``ValueError: The truth value of an empty array is ambiguous. Use `array.size > 0` to
  check that an array is not empty.``, both before any element check.
- Integer targets (`char` included): CPython's `int()` of the element as an exact integer (`PythonIntOf`: a float or
  decimal truncated toward zero, a text parsed by `int()`), then a CHECKED fit into the C# type (`ToCheckedInteger`): a
  float NaN raises `ValueError: cannot convert float NaN to integer`, an infinity `OverflowError: cannot convert float
  infinity to integer`, and a value the type cannot hold raises with NumPy's LP64 pack texts (`Python integer 3000000000
  out of bounds for int32`; past the 64-bit C long, into anything but uint32 / uint64, `Python int too large to convert
  to C long`). Python's int is unbounded, so the fixed-width C# type is where the range is enforced: nothing wraps
  (`(byte)np.array(-1L)` raises).
- `bool` is the element's truth: a NaN is True, `-0.0` False, a complex True when either part is nonzero, a text when
  non-empty. Float targets are `float(a)` rounded into the C# type (a huge value into `float` is ±inf, as NumPy's float32
  of a Python float); `decimal` (no NumPy analog) goes through the astype cast, where NaN / inf / out of range become 0.
- A complex element refuses every integer target with CPython's `int() argument must be a string, a bytes-like object or
  a real number, not 'complex'` and every float target with `float() argument must be a string or a real number, not
  'complex'` (NumSharp has no ComplexWarning, so the array cast's silent imaginary drop stays an error here); a text
  element refuses `(Complex)` (`Unable to convert dtype('<U2') to complex`).
- Gates: `Casting/NDArrayScalarCastTests.cs`, `Casting/ComplexToRealTypeErrorTests.cs`.

## Reading an array out: the explicit array, list, view and split casts

`(int[])a`, `(double[][])a`, `(string[,])a`, `(object[])a`, `(List<List<int>>)a`, `(List<object>)a`, `(Span<int>)a`,
`(NDArray[])a`, `(NDArray[,])a` … (`Casting/Implicit/NDArray.Explicit.ManagedArrays.cs`, `.ManagedLists.cs`,
`.SpanViews.cs`, `.NDArrayArrays.cs`, all GENERATED by `tools/gen_ndarray_array_casts.py`: edit the generator, never the
files; `--check` verifies all four, `--probe` marks every operator `[Obsolete("CASTPROBE:<family>:<type>")]` so a `-v m`
solution build lists each call site that binds one as CS0618 - with `-v q` the warnings are not printed). The user-facing
page of every conversion (casts, NumPy's methods, rewrapping, `nd.Unsafe`) is
`docs/website-src/docs/fundamentals/casts-and-conversions.md`, its examples executed by
`Documentation/CastsAndConversionsDocTests.cs`.
- Targets: for the 15 dtypes and `string`, the vector `T[]`, the jagged `T[][]` … `T[][][][][][]` and the rectangular
  `T[,]` … `T[,,,,,]` (MAX_RANK 6), plus `object[]` = `tolist()` as nested `object[]` rows. An exact operator beats
  `explicit operator Array` (C#'s most-specific target), so `(Array)a` keeps its rectangular same-dtype form.
- The rank must equal the target's: no padding, no flattening, `InvalidCastException` naming the shape as a Python
  tuple, checked before any element is read, parsed or formatted. A 0-d array casts to a vector as one element; null
  converts to null. An axis past `int.MaxValue` (a broadcast can make one) is `InvalidOperationException` before any
  element is touched, on every route (numbers, text, `string`, `object[]`).
- Numbers convert exactly as `astype` does (NumPy's unsafe cast: `(byte[])` of `[300]` is `[44]`, while the scalar
  `(byte)a` raises).
- Text stays text (the owner's choice over "astype everywhere", 2026-12-16): `char` reads a str / StringDType element's
  single character (`""` is `'\0'`; a longer element, a character above U+FFFF, a bytes array or an NA refuses); a
  `byte[]` leaf is a text element's bytes ONE LEVEL DEEPER than the rank (S as stored, U / T ASCII-encoded with
  CPython's `UnicodeEncodeError`, NA null), and `(byte[])` and every rectangular byte cast refuse text; `string` is the
  text (S ASCII-decoded, a number as `astype(str)` prints it, a char-dtype element as its CHARACTER while
  `astype("U")` keeps `"72"`, a decimal as its EXACT C# text - scale kept, `1.50m` is `"1.50"` - while `astype("U")`
  formats it through a double, a non-string NA object null). Every other number parses text as `astype` does,
  truthiness included (`"False"` is `true`), and text → decimal is exact (`strings.md`), so a decimal's text casts back
  to the same bits.
- C# limits: a cast with no exact operator binds the MOST SPECIFIC operator that converts into its target, plus a
  downcast: `(object[])` (`tolist()`) for an array of reference elements - a jagged cast deeper than 6, a generic
  `(T[][])a`, a class-constrained generic `(T[])a`, `(Exception[])a` - whose nested `object[]` fails every downcast after
  `tolist()` ran; `(Array)` otherwise - rank 7 and an unconstrained generic `(T[])a` - which passes for the array's own
  dtype and rank only. A cast to a type two or more jagged targets convert into by array covariance (`(Array[])a`,
  `(IList[])a`, `(ICloneable[])a`, `(IEnumerable[])a`, `(object[][])a`) is CS0457.
- Lists (the owner's choice, 2026-12-16, on a page of measured costs): `List<T>` and nested `List<List<T>>` to depth 6
  for the 15 dtypes and `string` with the jagged family's rules (rank = depth, `List<T>` also 0-d as one element,
  numbers as `astype`, text stays text, a `List<byte>` leaf = a text element's bytes one level deeper, NA null), each
  innermost list's backing array written straight from the buffer by the jagged casts' own row sources
  (`CollectionsMarshal.SetCount` + `AsSpan`, see the copy budget below), so a list holds exactly the array cast's
  values; `(List<object>)a` IS `tolist()`. C# allows no operator to an interface (CS0552), so `(IList<int>)a` /
  `(IEnumerable<int>)a` stay built-in reference conversions that always throw; a class derived from `List<T>` binds
  `List<T>` + a downcast that fails; a generic `(List<T>)a` is CS0030. The routes whose result IS one .NET array (a
  vector, a rectangular grid, `ToArray`) refuse a total past `Array.MaxLength` (a broadcast of two int-sized axes)
  BEFORE allocating (`ThrowIfMoreElementsThanAnArrayHolds`); jagged and nested-list results have no total limit (each
  leaf holds one row).
- Copy budget - view where we can, copy only when necessary or must, and then write every element ONCE (the owner's
  rule, 2026-12-18; the text element routes 2026-12-19). Every conversion that can share memory views: the span casts,
  the splits, `np.asarray` (of a C# `T[]` too: pinned), `np.frombuffer` of any `Memory<byte>` (native included),
  `astype(copy: false)`, `view(dtype)`, `np.asmatrix`, `MakeGeneric`. A copy is written straight into its result by a
  ROW SOURCE in the generated `ManagedArrays.cs` (`IRowSource<T>.Fill(start, stride, span)`: readonly structs behind a
  generic constraint, called once per innermost row in C order by `FillRowsInOrder` / `JaggedFromRows` /
  `ListFromRows`, which walk storage element indexes): `ExactRows` / `ConvertedRows` (numbers, the jagged casts'
  `RowConverter`), `ParsedTextRows` (S / U through `NDTextConversion.ParseRun`), `ParsedVStringRows` (StringDType
  through `NDVStringCasting.TransferRun`, the allocator locked per row), `NumberStringRows` (`FormatRunToStrings`),
  `TextStringRows` (str / StringDType via `GetItems` and ONE reused row buffer), `BytesStringRows` (S decoded from the
  cells), `CharTextRows` (one UTF-32 unit, or a one-character UTF-8 text of 1-3 bytes, read from the cell; anything
  else goes through element access and `CharOf`, so every refusal keeps its text; its one-slot `_position` counts the
  C-order position the coordinates come from - FOOTGUN: Fill must be called once per row in C order), and
  `ByteStringRows<TLeaf, TMaker>` (`byte[]` / `List<byte>` leaves made once from the cells; a text outside ASCII or an
  NA object through element access and `BytesOf`). The flat vector / rectangular text parse goes straight into the
  managed result (`ToArrayParsed` / `ToMuliDimArray`: `NDIter.Copy` into a non-owning `ArraySlice.Wrap` of it). These
  element-by-element routes raise at the FIRST bad element in C order, whatever its kind (a refusal or the reader's
  `SystemError` / `MemoryError`). The implicit conversion `NDArray a = arr` COPIES on purpose (the owner, 2026-12-18:
  an aliasing implicit conversion would let a later write to `arr` silently change `a`); the view is asked for by name,
  `np.asarray(arr)`. Gates: `Casting/ConversionCopyBudgetTests.cs` (`[DoNotParallelize]`: managed bytes within 4 KB of a
  typed baseline that builds the same result from scratch, no pool take, a blocking collection before each measured
  run - one inside it adds an 8 KB allocation quantum to the thread's count), `Casting/TextElementDirectReadTests.cs`
  (every char / byte-string / StringDType-parse branch against `tolist()` and the flat parse, in every layout, the
  first-bad-element rule; it and the text suites killed 5 of 5 planted mutants of the row sources), and the docs page's
  measured claims in `Documentation/CastsAndConversionsDocTests.cs` (`(List<List<double>>)` of 10 x 100 = 8,696 bytes).
- Views (same day): `(Span<T>)a`, `(ReadOnlySpan<T>)a`, `(Memory<T>)a`, `(ReadOnlyMemory<T>)a` for the 15 dtypes ALIAS
  the buffer - the views `nd.Unsafe` gives, on the owner's condition: only the array's own dtype (a view never
  converts), C-contiguous (an offset slice qualifies), at most `int.MaxValue` elements; the writable `Span` / `Memory`
  also refuse a read-only array (`flags.writeable = false`, an `NDArray.Scalar`, an integer-indexed element), as NumPy
  refuses a writable buffer of one; null gives the empty view. Refusals are `InvalidCastException` (dtype, layout,
  read-only) and `InvalidOperationException` (size). FOOTGUN: a view does not keep the array alive (keep it
  referenced; never cast a temporary). C# 14's first-class spans compile `(Span<string>)a` (no view operator) to the
  `(string[])` COPY + an implicit span conversion; C# 12 refuses it (CS0030).
- Before adding another cast family, the measured limits (2026-12-16): the CLR loads a type with at most 65,521
  methods (`TypeLoadException` at 65,522; NDArray had 1,398, 351 of them explicit operators - 362 since the 11
  splits); explicit operators cost
  nothing in code without casts, but each cast's compile time grows with the operator count (500 casts: 98 ms at 177
  operators, 280 ms at 5,000, 1.7 s at 20,000); the C# runtime binder imports every operator on the first `dynamic`
  use of NDArray per process - 5.5 ms before the casts, 9.6 ms with the 177 array casts, ~19 ms with the 157 list and
  view casts added (past the knee where the import grows faster than the count; a synthetic type: 63 ms at 1,000,
  1.5 s at 5,000, 112 s at 60,000); each operator adds ~150 B of IL and 1.6-2.3 KB of XML docs. Never mix families
  whose targets share a covariant supertype: arrays of lists would make today's `(IEnumerable<int>[])a` CS0457.
- Splits (the owner's choice, 2026-12-18: views, and both forms): `(NDArray[])a` … `(NDArray[][][][][][])a` and
  `(NDArray[,])a` … `(NDArray[,,,,,])a` are NumPy's `list(arr)` nested along the leading axes - `np.unstack` at every
  level (`SplitIntoArrays` / `UnstackLevels`), the rectangular form `((NDArray[,])a)[i, j]` = `((NDArray[][])a)[i][j]`
  laid out by the same `BuildJagged` / `BuildRectangular` builders. VIEWS (writes both ways), a read-only array's pieces
  read-only, each piece holding its own buffer reference (it outlives the array's `Dispose()`), the intermediate
  levels disposed as soon as they are split (gate: the buffer's ARC count is 1 + pieces). Levels 1 to the rank
  (`InvalidCastException` past it, 0-d included, NumPy's `iteration over a 0-d array`); a split axis past `int.MaxValue`
  or more pieces than `Array.MaxLength` is `InvalidOperationException` from the shape, before any piece. np.unstack's
  subclass rules hold: a matrix's pieces are 1 x N matrices at EVERY level (so its second level holds one piece per row),
  a chararray's rows chararray views, a 1-d chararray's pieces its STRIPPED elements as read-only 0-d COPIES (NumPy
  yields str - the one place a split copies), `NDArray<T>` gives plain NDArray pieces. Binding: before the family
  `(NDArray[])a` bound `(object[])` + a failing downcast; now `(NDMatrix[])a` / `(NDCharArray[][])a` /
  `(NDArray<int>[])a` bind the NDArray form through covariance and fail at run time, `(IDisposable[])a` binds it and
  succeeds, and `(object[,])a` (it bound the `string[,]` TEXT copy) is CS0457.
- A DISPOSED array is refused with `ObjectDisposedException` (`ThrowIfDisposedForCast`, internal, one volatile read,
  before the shape or any element) by every conversion out of an NDArray that copies or aliases its elements - the
  array, list, view and split casts, `(string)a` (it formats the whole array), `(Array)a`, and the implicit ALIAS
  conversions `NDArray<T>` → `ArraySlice<T>` (null → `default`), `NDArray` → `NDMaskedArray`, `NDArray` → `NDExpr`
  (the owner's decisions, 2026-12-17 and 2026-12-18). The SCALAR casts (`(int)a` … `(Complex)a`, `(bool)a`) are EXEMPT
  (2026-12-18: they must stay as cheap as an element read) and read a disposed array's recycled buffer unchecked; the
  methods with a conversion's effect (`NDExpr.Arr`, `new NDMaskedArray(a, null)`, `MakeGeneric`) are entry points and
  stay unchecked like `np.sum` / `ToString`. Measured why: `Dispose()` returns the buffer to the pool, the next same-size
  allocation takes it, and a cast read the new owner's values. Disposal is per array: a view of a disposed owner holds
  its own reference and stays castable.
- No conversion can target a SUBCLASS (CS0553 in the subclass, CS0554 in NDArray, generic ones too): `(NDMatrix)a`,
  `(NDCharArray)a`, `(NDArray<T>)a` are C#'s built-in downcast (a type check that gives back the class of an np.* result
  over a matrix). The converters are NumPy's: `np.asmatrix`, `a.view(typeof(NDMatrix | NDCharArray))`,
  `np.@char.asarray` (a str array COPIED, a bytes one viewed, numbers a bytes chararray - NumPy 2.4.2), and
  `MakeGeneric` / `AsGeneric` / `AsOrMakeGeneric` (gate `Casting/NDArray.SubclassConversions.Test.cs`; the owner skipped
  a build-time warning for such downcasts on 2026-12-18).
- A chararray (`NDCharArray`) casts as `tolist()` reads it: the stored text, trailing whitespace KEPT (NumPy's
  `chararray.tolist()`; only its element indexing strips).
- Gates: `Casting/NDArray.ExplicitManagedArrayCasts.Test.cs` (15 dtypes × 11 shapes by reflection, layouts, refusals),
  `Casting/NDArray.ExplicitManagedArrayCasts.Text.Test.cs` (the approved 36-cell text matrix and the edge shapes),
  `Casting/NDArray.ExplicitManagedArrayCasts.Coverage.Test.cs` (all 177 operators: null, ranks 0-7, astype bit for bit,
  14 layouts, empty axes, 0-d, `int.MaxValue` axes, freshness, every binding route, a foreign storage),
  `Casting/NDArray.ExplicitManagedArrayCasts.TextCoverage.Test.cs` (the text families at every rank and kind of source,
  NA objects, NULs and astral characters, NumPy's parse and print of every dtype's edges),
  `Casting/NDArray.ExplicitManagedArrayCasts.Compile.Test.cs` (net10.0: Roslyn compiles consumer casts against
  NumSharp.dll at C# 12 and C# 14 and checks which operator each binds and which are CS0457 / CS0030; helpers in
  `ExplicitManagedArrayCastSupport.cs`), `Casting/NDArray.ExplicitListCasts.Test.cs` (all 97 list operators: null,
  ranks 0-7, the array casts' values bit for bit, layouts, empty axes, text families, NA, `tolist()`, capacity,
  freshness, binding routes), `Casting/NDArray.ExplicitSpanViews.Test.cs` (all 60 views through a typed table: the
  buffer's own address, writes both ways, every refusal; the size refusal is `[HighMemory]`),
  `Casting/NDArray.ExplicitCasts.StateMatrix.Test.cs` (every NDArray state × every cast family: the catalog of
  `ExplicitCastStateSupport.NumberStates` / `TextStates` - ownership, C / F / neither, offset, negative and zero
  strides, read-only, a writeable broadcast, misaligned and ALIGNED-cleared, 0-d, empty along every axis, 6-D,
  `view(dtype)`, `.real` / `.imag`, `NDArray<T>`, `NDMatrix`, `NDCharArray` - plus a seeded fuzz of 400 composed
  states; each copying cast equals its contiguous copy's (refusals included) and the `item(i)` oracle in the state's
  shape, the views follow the state's flags, no cast changes the state, every non-scalar cast of a disposed state
  refuses), `Casting/NDArray.ExplicitSplitCasts.Test.cs` (all 11 splits over every number and text state against the
  indexing oracle, writes both ways, the full split's 0-d views, grid = jagged, exact refusal texts, disposal and the
  ARC count, empty axes, matrix / chararray / typed pieces, the stack back, huge broadcasts; helpers in
  `ExplicitSplitCastSupport.cs`), `Casting/NDArray.ExplicitCasts.DisposalGuards.Test.cs` (the scalar exemption on
  disposed views of live owners, the three alias conversions' refusals and live alias / copy / null behavior),
  `Casting/NDArray.ExplicitCasts.TargetStates.Test.cs` (the results' own states: exact runtime type at every level,
  zero-based / writable / fixed-size arrays that a covariant store cannot fool, each dtype's exact boxed CLR type,
  tight mutable lists, spans and memories under slicing / Clear / Fill / CopyTo / Pin / TryGetArray / the memory
  manager / AsMemory, empty, one-element and depth-6 edges; the view table in `ExplicitCastViewSupport.cs`),
  `Casting/NDArray.SubclassConversions.Test.cs`, `Documentation/NDArrayDocExamplesTests.Interop_ExplicitArrayCasts` /
  `.Interop_SplitCasts`, `Documentation/CastsAndConversionsDocTests.cs`. Coverage: every line of the four generated
  files but the unreachable `default:` arms of the builders (and the view size refusal outside `[HighMemory]` runs); the
  split file and the three alias guards every line and branch (2026-12-18). Mutation: 22/22 split and guard mutants
  killed (`IntermediateLevels_AreReleased_*` is what catches a lost intermediate `Dispose`).

## `take` / `put` / `place` / `putmask`

- `np.compress(condition, a, axis)` is `take(a, nonzero(condition), axis)` with `PyArray_TakeFrom`'s checks in its order
  (`UnmanagedStorage.ItemSelection.cs`): a take from an empty axis is refused (`cannot do a non-empty take from an empty
  axes.`) only when the RESULT is non-empty, and each index is checked inside the loop over the extents BEFORE the axis,
  so with one of them 0 a True past the axis end is accepted and the empty result keeps every True on the axis (parity
  QA-11; gate `Indexing/SelectionTests.cs`, `Compress_EmptyOuterExtent_*`).
- `np.choose(a, choices, out, mode)` (`UnmanagedStorage.ChooseCore`, NumPy's `PyArray_Choose`) converts the choices to
  ONE common dtype as `PyArray_ConvertToCommonType` does: a single `PyArray_ResultType` over all of them
  (`NDExprTypeRules.PromoteStrongSequence`; C# number literals are weak), never a left fold, so `[int16, uint16, float16]`
  is float32 and `[uint8, int8, float16]` float16 in every order (parity QA-07; gate `Indexing/np.choose.Test.cs`
  `Choose_Dtype_*`). Text choices resolve by descriptor.
- `np.put` / `np.take` are NumPy's `PyArray_PutTo` / `PyArray_TakeFrom`, statement for statement
  (`Indexing/np.{put,take}.cs`, `Indexing/ClipModes.cs`; gates `Indexing/np.put.take.NumPyPort.Test.cs`, the `ma_put`
  tier and the aliasing tier's `put_selfvals` / `put_selfidx`, where the values or indices are a view of the target):
  - The mode is `ClipmodeConverter` (NumPy's `PyArray_ClipmodeConverter` + `clipmode_parser`), shared by `put`, `take`,
    `choose` and `ravel_multi_index`, and parsed FIRST: the first character selects, the exact lowercase spelling is
    required (`"Raise"` is `ValueError: Use one of 'clip', 'raise', or 'wrap' for clip mode`), an empty or unknown string
    is `ValueError: clipmode must be one of 'clip', 'raise', or 'wrap' (got 'bogus')`, `null` is NumPy's None (raise).
    `ravel_multi_index`'s `modes` is `ConvertClipmodeSequence` (`list of clipmodes has wrong length (1 instead of 2)`),
    converted before the coordinates are counted.
  - put's order: mode → writeability → the index cast (safe; an EMPTY float index array is the TypeError too) →
    IndexError `cannot replace elements of an empty array` → the value packing (a literal is range-checked even when
    nothing is written) → the no-op of empty values → the kernel (out of bounds: IndexError, the indices before it
    written into a contiguous target, as NumPy's loop writes). NumPy writes into a copy of the target when it may share
    memory with the converted values or indices (`arrays_overlap`): `np.put(a, [1, 2, 3], a[0:3])` is `[0, 0, 1, 2, 4]`.
  - take's order: AxisError (a 0-d source is raveled first, so only axis 0 / -1) → the index cast → the `out` checks
    (ValueError `output array does not match result of ndarray.take`, the safe cast, `WRITEBACKIFCOPY base is
    read-only`) → IndexError `cannot do a non-empty take from an empty axes.` only when the RESULT is non-empty → the
    gather, whose raise loop checks every index of every outer position even when the slabs are empty
    (`np.take(np.zeros((3, 0, 0)), [0], axis=1)` raises; an empty outer block checks nothing). Out of bounds is NumPy's
    IndexError.
  - C-order casts: put's values, the take / put index cast (`CastIndicesToInt64`), place's values and mask and putmask's
    mask are converted with `order: 'C'`, because the kernels read them linearly (a `'K'` cast of an F-order operand
    would be read in memory order); unravel_index's index cast is laid out in NumPy's iteration order with its result
    (below).

- Negative indices under `mode='raise'` follow NumPy's `check_and_adjust_index`: normalized once (`idx += n`) before the
  bounds test, so `take(a, [-1])` / `put(a, -1, v)` address the last element, and an index still out of range raises with
  the original value (`SelectionTests` `Take/Put_Raise_NegativeIndices_Normalize`; the `groupa` tier's negative,
  `wrap` and `clip` cases).
- Kernels (`DirectILKernelGenerator.{Take,Put,Place}.cs`): the per-element copy is a typed `Ldind`/`Stind` move for the
  dtype width (`CopyKindFor`/`EmitElementCopy`; two 8-byte moves for 16-byte Complex/Decimal), keyed into the kernel
  cache; `cpblk` only for multi-element `take` axis slabs. The `take` gather prefetches (`Sse.Prefetch0` of the slab
  `PrefetchDistance` = 32 indices ahead), gated at emit time on SSE and at the call site on a gathered footprint above
  `IndexPrefetchThresholdBytes` = 2 MiB (below it, prefetching is overhead), with a separate `(copyKind, prefetch)` kernel
  cached. `put`/`place` keep a wrapping values cursor instead of an `i % valuesCount` division per element.
- Index dtype validation: `CastIndicesToInt64` rejects a non-castable index dtype with NumPy's `TypeError("Cannot cast
  array data from dtype('…') to dtype('int64') according to the rule '…'")`, with NumPy's split: `take` converts under
  `same_kind` (a `uint64` index is allowed), `put` under `safe` (`uint64` rejected); each names its own rule. Integer and
  bool indices pass, float and complex are refused (`SelectionTests` `Take_FloatIndices_Throws_SameKind`,
  `Put_FloatIndices_Throws_Safe`, `Take_UInt64Indices_Allowed_But_Put_Rejects`).
- `np.putmask(a, mask, values)` (NumPy's `PyArray_PutMask` / `npy_fastputmask`; `Indexing/np.putmask.cs` over
  `UnmanagedStorage.PutMaskCore`, kernel `DirectILKernelGenerator.PutMask.cs`) writes `a.flat[i] = values.flat[i %
  values.size]` wherever `mask` is True, walking both in C order. It shares `place`'s structure (the writeable check
  first, the same-`size` mask contract, a non-bool mask cast to `!= 0` with NaN/inf → True, the `ascontiguousarray` +
  `copyto` writeback for non-contiguous targets, and the `arrays_overlap` → ENSURECOPY guard:
  `NDMemOverlap.SolveMayShareMemory(maxWork: 0)`, NumPy's `NPY_MAY_SHARE_BOUNDS`, gives a fresh copy of `a` when
  `values`/`mask` may alias it). It differs from `place` in two ways: the values cursor advances by POSITION (every
  element, in lockstep with `i`, wrapping at `nv`), not per True, and an empty `values` is a silent no-op (`place`
  raises ValueError). The kernel has a cursor-free `nv == 1` broadcast path (NumPy's `if (nv == 1)`). Errors: read-only
  → `"putmask: output array is read-only"` (first, before the mask size and nv), a wrong size → `"putmask: mask and data
  must be the same size"`. `values` is converted as NumPy's `PyArray_FromAny(values, a.dtype)` converts it, after the
  mask's size check (`PutMaskCore`, shared with place's `PlaceCore`): an array of values must cast under the `'safe'`
  rule (NumPy's TypeError text), a 0-d array (a NumPy scalar) converts without it, a C# literal is packed with Python's
  range checks, and a C# array is NumPy's Python LIST, discovered into `a`'s dtype item by item (`ListValuesLikeNumPy`:
  `[1000, 2]` into int8 raises `OverflowError`, `[1, 2.5]` into `<U3` stores `['1', '2.5']`, a NaN into an integer array
  raises `int()`'s `ValueError`). A typed array is cast in one pass only where the cast stores exactly those values (a
  widening; numbers into bool; doubles into a float or complex class; numbers into an integer class when the values' min
  and max, taken by np.amin / np.amax's IL kernels on the buffer, lie in the class). Gates: `Indexing/SelectionTests.cs`
  (`PutMask_*`) and the `putmask` tier.

## `take_along_axis` / `put_along_axis` / `select`

- `np.take_along_axis(arr, indices, axis=-1)` (`numpy/lib/_shape_base_impl.py`; its statements are
  `NDArray.take_along_axis` in `Backends/NDArray.ShapeBase.cs`) is the per-slice gather that inverts
  `argsort`/`argmax(keepdims=True)` (`take_along_axis(a, a.argsort(axis), axis)` ≡ `sort(a, axis)`). One whole-array
  strided-odometer IL gather (`DirectILKernelGenerator.TakeAlongAxis.cs`: an outer odometer around a tight loop over the
  innermost axis, dtype-agnostic through a byte-width-keyed copy). `indices` must be an INTEGER array
  (`IndexError "\`indices\` must be an integer array"` for bool/float/complex) with `arr`'s ndim (`ValueError "\`indices\`
  and \`arr\` must have the same number of dimensions"`); the axis dimension of `indices` supplies `J` (need not equal
  `arr.shape[axis]`), and every other dimension broadcasts both (a stride-0 source view is read fine; a non-axis conflict
  raises NumPy's fancy-index `IndexError "shape mismatch: indexing arrays could not be broadcast together with shapes …"`).
  `axis=None` flattens `arr` in logical C order and needs 1-D `indices` (`ValueError "when axis=None, \`indices\` must
  have a single dimension."`). A negative index normalizes once (`idx += M`); anything still out of range raises
  `IndexError "index {orig} is out of bounds for axis {axis} with size {M}"` with the original value. The result is a
  fresh writeable C-contiguous copy of `arr`'s dtype; any source layout is read through its own strides.
  `[Misaligned]`: when a non-contiguous `indices` holds several out-of-range values, NumSharp reports the first in the
  RESULT's C order while NumPy reports whichever its `PyArray_MapIterCheckIndices` visits first (only the offending value
  differs; the type, axis and size match, and `argsort`/`argmax` output is always exact). There is no SIMD gather: a
  hardware `VPGATHERQD/QQ` gather is barely faster than the scalar loop on AVX2 before the bounds validation a raise-mode
  gather still needs. Gates: `Indexing/TakeAlongAxisTests.cs` and the `groupa` tier.
- `np.put_along_axis(arr, indices, values, axis)` is the setter twin (`NDArray.put_along_axis`), in place (returns
  `void`); `axis` is required.
  A whole-array strided odometer (`DirectILKernelGenerator.PutAlongAxis.cs`) sharing take's iteration shape and
  non-axis broadcast, plus three setter rules: (1) `values` is BROADCAST, not cycled, to the indexing result shape
  (right-aligned, extra leading size-1 dims stripped); a mismatch raises `shape mismatch: value array of shape … could
  not be broadcast to indexing result of shape …`; it is cast to `arr`'s dtype (floats truncate toward zero, overflow
  wraps); where several positions collapse onto one element, the last write in C order wins. (2) Atomicity: every index
  is validated against the axis bound before the first store (NumPy's `PyArray_MapIterCheckIndices`), so an out-of-bounds
  index leaves `arr` untouched: two kernels, `PutAlongAxisValidate` then a bounds-check-free `PutAlongAxisScatter`.
  (3) `axis=None` treats `arr` as `np.array(arr.flat)`: a C-contiguous `arr` is written back through the flat view, a
  non-contiguous one raises read-only (NumPy's flat copy is read-only there; the dtype check fires first). A
  COPY_IF_OVERLAP guard snapshots `values` when it may alias `arr` (`put_along_axis(a, reversing_idx, a)` reverses
  through a copy). Validation order: axis → dtype → ndim → writeable → non-axis broadcast → value broadcast → per-index
  bounds. The take divergence above applies (the offending value follows C order). Gates:
  `Indexing/PutAlongAxisTests.cs` and the `groupa` tier.
- `np.select(condlist, choicelist, default=0)` (`numpy/lib/_function_base_impl.py`) draws each element from the choice
  whose condition is true, the FIRST true condition winning, else `default`. C# shapes: `condlist` is `NDArray[]`,
  `choicelist` is `object[]` (an `NDArray[]` binds through array covariance; scalar choices need `new object[]{…}`),
  `default` is `object` (null is NumPy's `0`). Weak scalars, select's own rule: every C# integer primitive, `float`,
  `double` and `Complex` literal is weak (it adopts the other operands' dtype); `bool`, `char`, `Half`, `decimal`, arrays
  and every `NDArray` are strong (NumPy's `type(x) in (int,float,complex) else asarray(x)`), so a weak-int default that
  overflows the resolved dtype WRAPS (`int8` choice + `1000` default → -24); the result dtype is
  `result_type(*choices, default)`, one order-independent reduction (`NDExprTypeRules.PromoteStrongSequence`, never a
  left fold: `[int16, uint16, float16]` is float32 in every order; parity QA-51). Python ints alone are int64 whatever
  their size: `np.select([c], [5], 2**64 - 1)` is [5, -1], and `np.choose` and `np.r_` follow (`np.r_[5, 2**64 - 1]`
  cannot pack: `OverflowError`); only a LONE int past int64 is uint64. The copies receive what NumPy's
  `np.broadcast_arrays` makes of a weak literal (`np.asarray` of the Python scalar: int64 / float64 / complex128, of the
  choice group's shape), so a C# `byte` beside a uint8 array is refused as NumPy's Python int is (`Cannot cast array data
  from dtype('int64') to dtype('uint8') according to the rule 'same_kind'`). Conditions and choices broadcast in two
  separate groups (NumPy's `np.broadcast_arrays`, `Shape.BroadcastShape`: a mismatch names the two operands of its
  group); a non-bool condition is `TypeError("invalid entry {i} in condlist: should be boolean ndarray")`; a length
  mismatch and an empty condlist are `ValueError`. `Indexing/np.select.cs` is the facade, NumPy's statements are
  `NDArray.select` (`Manipulation/NDArray.FunctionBase.cs`). Contiguous, no-cast, full-size array choices run one fused
  IL kernel (`DirectILKernelGenerator.Select.cs`:
  a reverse `Vector.ConditionalSelect` chain seeded with the default, choices overlaid n-1 → 0 so the first true
  condition wins, 4× unrolled with four accumulators, the scalar default hoisted with `CreateBroadcast`, `np.where`'s
  `EmitInlineMaskCreation` for the bool → lane expansion). Every other shape (broadcast, strided, cast, scalar choices)
  takes NumPy's structure: allocate the default-filled result, then `np.copyto(where=cond)` each choice in reverse.
  Gates: `Indexing/np.select.Test.cs`, `Indexing/np.select.NumPyOrder.Test.cs` and the `select` op of the `groupa` tier.

## `unravel_index` / `ravel_multi_index`

- `np.unravel_index` is NumPy's statements (`TensorEngine.UnravelIndex`,
  `Backends/Default/Indexing/Default.UnravelIndex.cs`): the order letter (both cases), the dims overflow, the index
  dtype's TypeError, then `only 'C' or 'F' order is permitted`; an out-of-range index is NumPy's ValueError, the FIRST
  one in the iteration order; `shape=()` is legal. The result is the columns of ONE interleaved `indices.shape +
  (len(dims),)` buffer (element stride `len(dims)`), laid out along the index array's iteration order
  (`NpyIter_CreateCompatibleStrides`, KEEPORDER with `DONT_NEGATE_STRIDES`, is `Shape.NpyIterOutputShape` over the index
  array: an F index array gives F-strided coordinates, a broadcast or reversed one C). Every coordinate array reports
  OWNDATA false, and a 0-d index array gives NumPy's scalars (fresh read-only 0-d arrays): code that reads their raw
  buffers must use the strides. Positive dimensions take a Granlund–Montgomery reciprocal IL kernel (multiply-high and
  shifts: RyuJIT emits TWO hardware divides for `val % m` and `val / m`); a zero or negative dimension keeps the divmod
  kernel.
- `np.ravel_multi_index` is `arr_ravel_multi_index` (`TensorEngine.RavelMultiIndex`,
  `Backends/Default/Indexing/Default.RavelMultiIndex.cs`, with NumPy's `astype_anyint`, which the unravel member shares
  and which asks the descriptor's kind): the result is its iterator's ALLOCATE output (KEEPORDER over the coordinate
  arrays: an F pair gives F, a mixed pair C), the checks run in NumPy's order (order letter, modes, ravel strides, count,
  dtypes, broadcast with the iterator's text), `dims=()` gives 0, a zero dimension raises `cannot unravel if shape has
  zero entries (is empty).` in every mode, and the errors are ValueError. Its `mode` is NumPy's mode object (a string for
  every axis, a sequence of strings, None: `ClipModes.ConvertClipmodeSequence(object, int)`), and a null coordinate array
  is NumPy's None (`TypeError: only int indices permitted`).
- The keyword names are NumPy's: `unravel_index(indices, shape, order)` (the scalar `long` form too, which a named
  `indices: 5L` binds, returning `long[]`), `ravel_multi_index(multi_index, dims, mode, order)` (the scalar `long[]` form
  and the per-axis `string[] mode` form too; a bare `mode: null` is ambiguous between the two mode forms, so write
  `(string[])null` or `(string)null`).
- The shape parameters are `Shape`, so NumPy's idiom `np.unravel_index(np.argmax(a), a.shape)` binds `a.shape`
  (`long[]`), `a.Shape`, an `int[]` or a tuple; the engines (`TensorEngine.UnravelIndex` / `RavelMultiIndex`) read
  NumPy's intp dimensions as `long[]` (a `(2**40, 3)` shape unravels), and the dims products detect an overflow exactly
  (`Math.BigMul`; a divide-back test would throw on `long.MinValue / -1`).
- Gates: the layout-parity oracle's `unravel` / `ravelmi` families, the string oracle (no layout excuse) and
  `Indexing/IndexSearchLayout.Test.cs`.

## The diagonal and triangular family

NumPy's `_twodim_base_impl.py` + `_index_tricks_impl.py`; tests `Indexing/np.{diag,tri,diag_indices}.Test.cs`, oracle
tiers `manip`/`matmul`; facades `Creation/np.tri.cs`, `Indexing/np.{diag,tril,diag_indices,tril_indices,fill_diagonal}.cs`.
The statements are the array object's: `NDArray.tri` / `tril` / `triu` / `tril_indices` / `triu_indices` and the _from
forms (`Backends/NDArray.TwoDimBase.cs`, with the write-once `NDArray.ZeroBytes`), `NDArray.diag_indices` /
`diag_indices_from` and `fill_diagonal` (`Indexing/NDArray.IndexTricks.cs`, sharing `RequireEqualDimensions`).
`np.mask_indices` keeps its statements: its `mask_func`'s result goes through np.not_equal and np.nonzero, whose class
rules apply to whatever class the callback returns.
- `diag(v, k=0)`: a 1-D input CONSTRUCTS a fresh writeable C-contiguous `(n, n)` matrix (`n = v.size + |k|`) with `v` on
  the k-th diagonal, scattered down the stride-`(n+1)` diagonal by the IL strided-store kernel
  (`DirectILKernelGenerator.DiagWrite`: a byte-width-keyed MOV loop for itemsize 1/2/4/8/16; the aliased-view + `SetData`
  route when dynamic codegen is unavailable, as under AOT). A 2-D input EXTRACTS through `diagonal(v, k)`: a read-only
  view sharing storage. Anything else raises `ValueError("Input must be 1- or 2-d.")`.
- `diagflat(v, k=0)` is `diag`'s 1-D branch for any rank: the input is raveled in logical C order first; 0-d → `(1,1)`.
  The statements of both and their diagonal scatter are `NDArray.diag` / `diagflat` (`Backends/NDArray.TwoDimBase.cs`,
  beside `NDArray.eye`); the `StringDType` route asks `HasReferences`.
- `tri(N, M=None, k=0, dtype=float)` keeps the requested descriptor. Negative dimensions give an empty axis.
  For a main-diagonal square within the allocation limits, `SquareMatrixFill.Triangle` writes the two
  runs directly. Pack one using the output descriptor so a swapped request has native storage.
  Other numeric triangles rent a single ones prefix sized to the final row. Validate the full size and
  rent the prefix before the output to avoid pacing on a live matrix. Constant triangles skip the prefix.
  Text triangles cast a Boolean mask for NumPy's True/False spelling and width. See [eye-tri.md](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/eye-tri.md).
- `tril(m, k=0)` / `triu(m, k=0)`: always a fresh writeable C-contiguous copy, the dtype kept, applied to the last two
  axes. A 1-D input yields a 2-D result (`tril([1,2,3])` → `[[1,0,0],[1,2,0],[1,2,3]]`), and a 0-d input raises NumPy's
  leaked `TypeError` `tri() missing 1 required positional argument: 'N'` (parity QA-03). Rows are filled directly (copy
  the kept run, zero the rest);
  sources whose last axis is not unit-stride use `where(tri(...), m, 0)`.
- `fill_diagonal(a, val, wrap=False)`: in place, returns void. Values tile cyclically and truncate, they do not broadcast
  (`[1,2,3,4]` into a 6×6 gives `[1,2,3,4,1,2]`; an empty one is a no-op); `wrap` only affects tall matrices. Errors:
  `array must be at least 2-d`, `All dimensions of input must be of equal length`, `underlying array is read-only`. The
  targets resolve to real strides and are written by `DiagWrite` (one stride-`Σstrides` run, or `ceil(count/cols)`
  equally strided blocks when wrapping), so it writes correctly through transposed, sliced, F-order and negative-stride
  views. `val` is `object` (scalars, `NDArray`, C# arrays (a rectangular 2-D one ravels), `IEnumerable`), converted the
  way NumPy's flat assignment converts it, `PyArray_FromAny(val, a.dtype, FORCECAST)`, BEFORE the diagonal is walked,
  so an empty array still raises (`NDArray.FlatStoreValue`, `Indexing/NDArray.IndexTricks.cs`): a scalar or str by the
  dtype's setitem (a Python int range-checked, a str parsed by `int()` / `float()` / `complex()` and quoted as the str,
  its `str()` into `S` / `U`, a `BigInteger` included), an `object[]` or collection item by item the same way
  (`new object[] { 300, 2 }` into int8 raises), an `NDArray` or typed C# array by an unsafe cast. A null `val` is Python's
  `None`: NaN for a float array, `False` for bool, `'None'` for text, `int(None)`'s TypeError for an integer array,
  converted after the read-only check and before the empty-diagonal return, as NumPy's `a.flat[:end:step] = None` does.
- `diag_indices(n, ndim=2)` / `diag_indices_from(arr)` / `tril_indices(n, k=0, m=None)` / `triu_indices` /
  `tril_indices_from(arr, k=0)` / `triu_indices_from` / `mask_indices(n, mask_func, k=0)` return `NDArray<long>[]`,
  the first six OWNING arrays as NumPy's fresh ones are, `mask_indices` the views `np.nonzero` returns. `diag_indices`
  returns the same array instance in every slot (NumPy's `(idx,) * ndim` aliasing); `ndim <= 0` gives an
  empty array. `mask_indices`' arity follows the mask function's rank (`diag` yields one array). `tril_indices` /
  `triu_indices` emit the triangle's row/column runs directly in O(output), with no N×M bool mask.
- Below 64 MiB the triangular fills overwrite every byte of a dirty buffer. Above that boundary they can leave
  the zero run alone only on a known zeroed allocation. An eligible square `tri` can reuse the scalar fill slot
  and must then write both runs. See [square-matrices.md](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/square-matrices.md).
- `diag` / `diagflat` construction allocates a fresh `n×n` buffer and faults about n scattered pages on the sparse
  diagonal write; NumPy's benchmark loop reuses a warm block, which NumSharp's allocator does not cache.
