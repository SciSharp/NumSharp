---
paths:
  - "src/NumSharp.Core/Ma/**"
  - "test/NumSharp.Tests/Ma/**"
  - "test/oracle/{gen_ma_oracle,gen_ma_surface_oracle,gen_ma_ufunc_extension,ma_setops_reference}.py"
---

# `numpy.ma`: `NDMaskedArray`

`np.ma.*` and `NDMaskedArray` (`src/NumSharp.Core/Ma/`) run numpy.ma's statements in numpy.ma's order, for every dtype
the text classes included. The masked reductions' statistics (`ma.mean` / `ma.var`): `reductions.md`.

## Semantics, by result kind

- The arithmetic, bitwise and logical `np.ufunc.ma` reductions fill masked elements with the operation's fill
  (one for multiply, 1.0 for arctan2, zero for the others), pass `dtype` only for an explicit
  mask and reduce that mask with logical AND. A 0-d input is reshaped to one element. An unmasked scalar is returned
  in the usual `NDMaskedArray` scalar wrapper. Their `accumulate(target, axis=0)` uses the same fills, requires
  a non-scalar operand and a single axis, and returns a result with `nomask`. Both use the default fill and soft mask.
- Comparison `accumulate` fills with zero before applying the ordinary comparison scan's dtype restrictions.
  NumPy's masked comparison objects expose `accumulate` and `outer`.
- Their `outer(a, b)` runs the ordinary outer ufunc on the raw data, ORs the masks across all pairs, and restores the
  left data at masked positions using ordinary trailing-axis assignment. The assignment can fail the dtype cast
  or broadcast even after the outer operation succeeds. `maximum` / `minimum` outer use each operand's own fill before
  computing the outer, and their reductions use the dtype's extreme fill for masked slots. Extrema reduce defaults to
  all axes, preserves the input metadata with `nomask`, and can return a whole masked 0-d array of the operand's dtype.
- `sharedmask` follows NumPy's constructor and result metadata. Copying a supplied mask or reshaping it in the
  constructor clears the flag, slicing with a mask sets it, and ordinary views and copies inherit it. It may be set
  with `nomask` or on a copied result. `unshare_mask` copies an explicit mask when the flag is set and clears the flag.
- Inheritance of the fill value and the hard mask: the `_arraymethod` views inherit, `take` does not, the `*_like`
  functions copy the mask, `_fromnxfunction` results always carry a mask array, `concatenate` shrinks an all-False mask.
  `ma.array` is soft by default, `masked_array` inherits the hardness, and a caller's bool mask is ADOPTED
  (`getmask(x) is m`).
- `getdata`, `filled`, `compressed` and `compress_nd` return views; `shrink_mask` works in place. `.data` / `.mask` return
  a NEW view per access, as NumPy's do: read the `_data` / `_mask` FIELDS for identity or disposal (an adapter that
  disposed `x.data` disposed a fresh view instead).
- `argsort`'s default axis flattens from 2-D; `alltrue` / `sometrue` are logical reductions along axis 0; `count` without
  a mask is a writeable full array; `flatnotmasked_edges` follows NumPy's three cases. `trace` casts the diagonal first
  when there is a mask; `minimum` / `maximum` take two operands (`where(less(a, b), a, b)`: a NaN does not propagate);
  `allclose` runs statement for statement; `average` raises the 0-d `AttributeError`; `setdiff1d` keeps the first
  operand's dtype; `unique` keeps the first masked element's data.
- The masked ufuncs take the first masked operand's fill value (RAW) and hard mask; `ma.power` takes its base's only and
  fills invalid slots with it; the shifts fill masked slots with 0 and inherit nothing. `-x`, `~x`, `%`, `&`, `|` and `^`
  run ndarray's ufunc and `__array_wrap__` (no fill-back, `%`'s domain filled with 1, a weak C# number); the ordering
  operators run `_comparison` (no fill-back, a shrunk COPY of the mask, the fill value cast to bool, `getdata` making a C#
  number strong). `copy`, `astype`, `view`, `diagonal`, `clip`, `round`, `sort`, `anom` and `diff` inherit; `real`, `imag`
  and `mT` reset. Masks are shared or copied as NumPy shares or copies them (a binary ufunc that built its mask on an
  operand's own mask object masked the operand when the result was masked).
- `ma.sort` of a hard-masked array writes back through the hard `__setitem__`; a float masked slot sorts by NaN. `ma.dot`
  always carries a mask array (an empty contraction masks every slot); `ma.diff` broadcasts a 0-d prepend;
  `masked_where(copy=False)` masks the input in place. `byteswap` / `argpartition` / `ma.cumsum` / `ma.cumprod` give the
  result a COPY of the source's mask (and `byteswap` / `argpartition` keep the hardness). `view(dtype)` of an array with a
  mask and another itemsize raises NumPy's `cannot reshape array of size 4 into shape (16,)` (the house
  `IncorrectShapeException`, NumPy's ValueError). `ma.apply_along_axis` stores the default fill at its result's dtype
  (NumPy's closing `result.fill_value = ma.default_fill_value(result)`: an int8 / uint8 / int16 / uint16 result raises
  `Cannot convert fill_value 999999 to dtype uint8`). `x + 1` on an int8 / uint8 / int16 / uint16 / bool masked array is
  numpy.ma's strong int64 (the literal reaches `operator +(NDMaskedArray, NDArray)` as a marked int32 0-d array, which
  `BareScalarStrongDtype` reads as the Python int). The masked print renders float16 / float32 elements as the Python
  floats `astype(object)` makes of them (`1.732421875`, not `1.732`).
- The indexer parses a lone slice string once for the data and the mask (`GetView` rewrites its slice ARRAY, so the mask
  indexes a copy of it).
- NumPy's keywords: `zeros` / `ones` / `empty(shape, dtype, order, device, fill_value, hardmask)` and `identity(n, dtype,
  fill_value, hardmask)` are `_convert2ma` (the ndarray function, then `result.fill_value = ...` through the converting
  setter — numpy.ma's TypeErrors — and `_hardmask`; the order check precedes the device check); `zeros_like` /
  `ones_like` / `empty_like(a, dtype, order, shape, device)` follow `__array_finalize__` for a masked prototype: the mask
  is copied in the RESULT's layout (C / F / K), reshaped (C order) for a same-size `shape` and dropped for another size,
  with the fill and hardness carried; `copy(a, order)` and `MaskedArray.copy(order)` copy data and mask in that order.
  `apply_over_axes(func, a, NDAxis axes)` (+ the kept int / int[] forms, all named `axes`), `angle(a, deg)`, and
  `argmax` / `argmin(a, axis, fill_value, out, keepdims)` (the methods too: `filled(fill).argmax(axis, out=, keepdims=)`;
  the common call keeps its 0-d route) are NumPy's signatures.
- More of NumPy's signatures: `ma.array(data, dtype, copy, order, mask, fill_value, keep_mask, hard_mask, shrink, ndmin)`
  (the dtype SECOND, the mask fifth; `ndmin must be <= ndmax (64)`) and `masked_array(data, mask, dtype, copy, ndmin,
  fill_value, keep_mask, hard_mask, shrink, order)` (NumPy's MaskedArray order without subok; the data stays required),
  and `np.ma.MaskedArray(...)` is the same call under the class's name (NumPy's `ma.MaskedArray is ma.masked_array`);
  `asarray(a, dtype, order)` is `order or 'C'`; `stack(arrays, axis, dtype, casting)` / `vstack` / `hstack(tup, dtype,
  casting)` join the masks with the same keywords, then read them back as bool; `reshape(a, Shape new_shape, order)` and
  `MaskedArray.reshape(shape, order, copy)`; `squeeze(a, NDAxis axis, fill_value, hardmask)` and `expand_dims(a, NDAxis)`;
  `indices(dimensions, dtype, fill_value, hardmask)`; `make_mask(m, copy, shrink, dtype)` / `mask_or(m1, m2, copy,
  shrink)` / `make_mask_none(newshape, dtype)` (`copy=False` hands a boolean operand back ITSELF, an unmasked masked
  array's data as a view; every field-less dtype gives bool; callers that store the result as a mask of their own pass
  `copy: true`, as NumPy's `_comparison` does); `where(condition)` alone is `nonzero(condition)`;
  `atleast_1d` / `2d` / `3d(params object[] arys)` return one masked array per operand (a lone `object[]` is the operand
  list, `[Misaligned]`); `MaskedArray.item(params long[] args)` is `ndarray.item` over the data — a masked element's
  STORED value; `mask_rows` / `mask_cols(a, int? axis = null)` take NumPy's deprecated axis and ignore it, as NumPy
  does (without its DeprecationWarning); `average(a, axis, weights, returned, keepdims)` returns
  `MaskedArrayModule.AverageResult` (the masked average typed `NDMaskedArray`, the sum of weights with `returned`).
- The reductions `sum` / `prod` / `product` / `mean(a, axis, dtype, out, keepdims)`, `var` / `std(a, axis, dtype, out,
  ddof, keepdims, mean)`, `min` / `max` / `ptp(a, axis, out, fill_value, keepdims)`, `all` / `any(a, axis, out,
  keepdims)` and `count(a, axis, keepdims)` take `NDAxis` (a tuple of axes; ufunc's `duplicate value in 'axis'`) beside the
  kept int / int[] forms. Their `out=` is NumPy's per function: sum / prod write `outmask.flat = newmask` (a mask created if
  missing); min / max likewise, and a PLAIN out refuses an integer or bool dtype with `MaskError` after the data was
  written (else NaN at the masked cells); all / any `out.__setmask__(mask)` when out has dimensions or the mask is set;
  mean `out.flat = result`; var / std the nomask `_var` route with the divide domain (std through `np.power(out, 0.5)`).
  A plain `NDArray` converts to the out through the implicit operator, which marks it `IsPlainArrayWrapper`: NumPy's
  `isinstance(out, MaskedArray)` is false for it, so it receives the data only.
- `out=` of the rest (`cumsum` / `cumprod(a, axis, dtype, out)`, `take(a, indices, axis, out, mode)`, `choose(indices,
  choices, out, mode)`, `compress(condition, a, axis, out)`, `round(a, decimals, out)`, `around(a, decimals, out)`,
  `dot(a, b, strict, out)`, `trace(a, offset, axis1, axis2, dtype, NDArray out)`; the methods alike, `dot(b, out,
  strict)` in NumPy's method order): the scans and take / choose end with `out.__setmask__(...)` (`SetMaskLikeNumPy`: a
  hard mask only ORs, nomask leaves a mask-less out alone); `take` returns `out[()]` (`masked` / a scalar for 0-d);
  `compress` writes out's DATA and returns a new masked array over it; `ma.round` stores `out._mask = getmask(a)` (the
  operand's mask object); `ma.dot` needs a MASKED out (`'numpy.ndarray' object has no attribute '_data'`) and writes the
  no-valid-pair mask into it in place; `trace` returns out for a masked operand and `out.astype(dtype)` for an unmasked
  one. A masked out of the round family goes through NumPy's in-place multiply / rint / divide and their
  `__array_wrap__` (`RoundInto`): an infinite result is written as 1.0 (`10**-decimals` for negative decimals) and masked
  by the divide domain, decimals 0 leaves an all-False mask array, integer data with decimals >= 0 runs no ufunc, and
  complex data raises `property 'real' of 'MaskedArray' object has no setter`.
- `ma.around` is `_MaskedUnaryOperation(np.around)`: the masked slots keep the operand's ORIGINAL data (`ma.round`
  rounds them). `ma.choose` reads each choice FILLED with its own fill value (visible through a plain out);
  `MaskedArray.choose` is `ndarray.choose`: the stored index values over the raw choices, a copy of the index's mask.
- The 48 ufunc wrappers (`add` … `true_divide`; not `angle` / `around`) take np.add's C# keywords `(…, out, where,
  dtype)`: they reach the ufunc, then the wrapper's own statements run over what it returned — with an out, the out's
  DATA. The call returns a NEW masked array over that data (`result.view(...)`; the out itself only for a 0-d result),
  with the wrapper's mask and the operand's fill / hardness. A MASKED out first goes through the ufunc's
  `__array_wrap__` (`WrapIntoMaskedOut`): its mask is REPLACED (hard or not) — nomask for a binary ufunc, an all-False
  ARRAY for a unary one (reduce over one input never shrinks) — and a ufunc numpy.ma registered with a domain writes its
  `ufunc_fills` value where the domain fails (sqrt / tan / arcsin / arccos / arctanh 0.0, the logs / arccosh 1.0, the
  division family 1) and masks those slots. The division family's add-back is then `MaskedArray.__iadd__` on the out,
  which adds nothing where its wrap mask is set (a plain out gets the dividend back). NumPy's returned mask of a domained
  call with a masked out is itself a masked array (`tolist()` shows None); NumSharp returns the plain values
  (`[Misaligned]`). `where` without an out leaves the unselected slots unspecified, as NumPy (test with an out).
- `sort(a, axis, kind, order, endwith, fill_value, stable)` / `argsort(a, axis, kind, order, endwith, fill_value,
  stable)` and the methods are NumPy's order; the no-axis argsort (`axis=<no value>`) keeps `endwith` / `fill_value`
  first so a positional null still binds the axis form. ma.sort and both methods refuse `stable=True` (`` `stable`
  parameter is not supported for masked arrays. ``); the MODULE ma.argsort drops it (NumPy passes `stable=None`).
- `clip(a, a_min, a_max, out, min, max, fill_value, bool? hardmask, dtype)` is `_convert2ma`: np.clip over the masked
  operand viewed as masked, so the result ORs EVERY operand's mask (a masked bound masks; one input — no bounds, or
  both dropped by `_clip`'s Python-int rule — keeps `getmaskarray(a)` unshrunk), takes the first masked input's fill /
  hardness, and a masked out has its mask replaced (a view of it is returned). `hardmask` is `bool?` so an explicit
  false softens. `MaskedArray.clip(min, max, out, dtype)` is ndarray.clip: it returns the out itself.
- `median(a, NDAxis axis, out, overwrite_input, keepdims)` (+ int / int[]): `_ureduce` merges several axes into one
  (`repeated axis`), `overwrite_input` sorts a masked operand IN PLACE (fill inf; a non-contiguous flattened operand
  sorts a copy), and the out follows `_median`'s writes: an array mask (`outmask.flat`), nomask after an even-count 1-D
  median (the halving ufunc's wrap), untouched through keepdims' view of a mask-less out; a PLAIN out for an inexact
  operand on the axis path is NumPy's `return arrays must be of ArrayType` TypeError (`.data` is a memoryview).
  `amax` / `amin(a, NDAxis axis, out, keepdims, initial, where)` are np.amax / np.amin: a masked operand runs `max` /
  `min` and refuses initial / where (`MaskedArray.max() got an unexpected keyword argument 'initial'`); `fill_value` is
  gone. Also NumPy's: `row_stack(object[] tup, dtype, casting)` (= vstack), `ndenumerate(a, compressed)` (`masked` at
  the masked slots when false), `arange(…, dtype, device, fill_value, hardmask)`, `left_shift` / `right_shift(a, n)`.
- ndarray's members a masked array inherits in NumPy: `@base` is the stored data object (`ma.array(d).@base` IS `d`
  without a copy; never null; disposing it releases the masked array's data), `device` is `"cpu"`, `to_device(device,
  stream)` runs ndarray's checks on the data and returns `this`. `getfield(dtype, offset)` is a masked VIEW of the data's
  field carrying the same mask memory (a masked write through either reaches the other), the hard-mask flag and a
  converted COPY of the stored fill (`__array_finalize__`); `setfield(val, dtype, offset)` is ndarray's, on the data
  alone (masked slots and a hard mask included, the mask unchanged). `sharedmask` reports NumPy's mask-sharing flag.
  `GetFillValue()` and `SetFillValue(...)` expose NumPy's instance fill methods with C# spellings because the lowercase
  names collide with the `fill_value` property accessors (CS0571). `flags` / `setflags` and `get_real` / `get_imag`
  remain outside this surface.
- Open: a 0-d result NumPy returns as a plain scalar stays a 0-d masked array. `NDArray.view()` of a DISPOSED array
  returns a live view over the freed buffer (`InitializeArc` ignores `TryAddRef`'s failure).
- Gate: `Ma/NDMaskedArrayInheritanceTests.cs` (probed member by member against NumPy).

## The fill value

Stored as NumPy stores it, for every dtype (`Ma/NDMaskedArray.cs`; `_fill_value` is an NDArray, null = NumPy's None):
- Conversion (`MaskedArrayModule.CheckFillValue`, `_check_fill_value`): a given fill becomes a 0-d array of the DATA's
  dtype through `NDArray.AsStoreValue` (`PyArray_FromAny`): a C# number is a Python scalar, packed with the range checks
  (`5.7` on int8 is 5; `300` raises `TypeError: Cannot convert fill_value 300 to dtype int8`, the OverflowError /
  ValueError rewrapped, the value in Python's `%s`); a complex into a real dtype raises Python's own `int()` / `float()`
  TypeError; a `Half` / `char` / `decimal` (NumPy scalars) or any array is cast (`np.float16(300)` on int8 is 44).
- The default is materialized on first read (`DefaultFill`, `_check_fill_value(None)`) at the DEFAULT's own dtype: int64
  999999 for every signed integer dtype, uint64 for unsigned (char too), float64 1e20 for every float (decimal too),
  complex128, bool. So `fill_value` of int8 data is a `long`, the repr prints `fill_value=np.int64(999999)`, and `filled()`
  casts it under `same_kind` (63 in int8). The repr reads the getter, so printing materializes too.
  `ma.default_fill_value(obj)` takes an array, a scalar or a list as well as a dtype (NumPy's `_get_dtype_of`; None is
  `'?'`).
- Single-unit datetime64 and timedelta64 default to `NaT` in the array's dtype. Generic and scaled units default to
  `'?'`. If that default is needed for a masked cell, NumPy falls back to object storage and NumSharp raises
  `NotSupportedException`. An explicit fill in the array's temporal dtype uses its native storage.
- The setter writes INTO a stored array (`_fill_value[()] = target`, unsafe): `fill_value = 5` on a fresh int8 array reads
  back `(sbyte)5`, after a read of the default `5L`; `fill_value = null` after `fill_value = 5` writes 999999 into the int8
  fill (63). An array with dimensions into a stored 0-d fill is NumPy's `ValueError: setting an array element with a
  sequence.` (complex: `only 0-dimensional arrays can be converted to Python scalars`).
- The instance methods `GetFillValue()` and `SetFillValue(value)` call the same property accessors. Their NumPy
  spellings `get_fill_value` and `set_fill_value` are reserved by the C# property.
- Inheritance: `_update_from` (the `_arraymethod` family, views, the masked ufuncs, the operators) SHARES the stored
  object, so once a fill was set or read, a set on either array reaches both (`x.copy()` included);
  `__array_finalize__` (constructors, `astype`, `view`, `byteswap`, `argpartition`, `masked_where`, the `*_like`
  functions) stores a converted COPY (`astype(int64)` of a float64 array whose default 1e20 was READ gives
  `long.MinValue`, MSVC's out-of-range cast; of an unread one 999999). The masked singleton refuses both getter and setter
  (`AttributeError: attributes of masked are not writeable`).
- Lifetime: a NEW array's fill (`StoreFill`) is tracked by the ambient scope like its data and leaves with it (`Yield`);
  a fill stored into an EXISTING array (the getter's default, the setter) is detached (`Own`).
- Divergence: `filled()` whose stored fill cannot reach the data under `same_kind` (a fill of another kind shared with a
  derived array: `ma.absolute(complex_with_fill).filled()`) is NumPy's OBJECT-array fallback; NumSharp raises
  `NotSupportedException` (no object dtype).
- Gates: the zero-excuse, type-strict oracle tier `ma_fill.jsonl` (call-history scripts: `gen_ma_oracle.py fill`) and
  `Ma/np.ma.fill_value.NumPyPort.Test.cs`.

## The set routines

numpy.ma's arraysetops are NumPy's statements (`Ma/NDMaskedArray.SetOps.cs`): `unique` (one signature with NumPy's
`return_index` / `return_inverse`, always a `MaskedArrayModule.UniqueResult`: `values` typed `NDMaskedArray`, the masked
array's members forwarded to it, an implicit conversion to `NDMaskedArray`; an object-typed np.ma function receives the
struct boxed, so pass `values` or an `NDMaskedArray` variable), `in1d`, `isin`, `intersect1d`, `setxor1d`, `union1d`,
`setdiff1d` replay `numpy/ma/extras.py` over `_unique1d`, `ma.concatenate` (with `axis=None`), the masked sort / argsort
(masked slots keyed by NaN for a floating dtype, the dtype maximum otherwise) and the masked `==` / `!=` (two masked
slots equal, a masked slot unequal to every value, every comparison that reads a masked slot masked).
- So a flag whose sorted neighbour is masked is masked (`ma.in1d([3, 5], ma.array([3, 9], mask=[0, 1]))` is
  `[True, --]`), NaNs collapse only behind an UNMASKED last NaN, a masked bool slot sorts among the unmasked Trues, a hard
  mask ORs into `ma.unique`'s in-place sort, and setxor1d compares FILLED values (999999 equals a masked int slot).
- One inherent divergence: NumPy's quicksort is unstable (x86-simd-sort networks for 32/64-bit dtypes, introsort past 16
  elements) and NumSharp's sort is stable, so the two differ only where an unstable sort meets equal keys that are not
  interchangeable (a masked key tied with an equal unmasked value, ±0, NaN payloads); the generator replays a stable copy
  of NumPy's statements (`test/oracle/ma_setops_reference.py`) and drops exactly those cases.
- Speed: NumSharp's int64 masked argsort sorts the unmasked values alone when no unmasked value equals the fill key, and
  in1d's `order.argsort()` of a permutation is its inverse permutation, one scatter.
- Gates: the zero-excuse oracle tier `ma_setops.jsonl` (`gen_ma_oracle.py setops`) and `Ma/np.ma.setops.NumPyPort.Test.cs`.

## `ma.put`

NumPy's `MaskedArray.put` / `ma.put`, statement for statement (`Ma/NDMaskedArray.cs`).
- Under a HARD mask (a mask array present, even an all-False one) NumPy runs `mask = self._mask[indices]; values =
  narray(values, subok=True); values.resize(indices.shape); indices = indices[~mask]; values = values[~mask]` before
  `self._data.put`, and so does NumSharp, with every consequence: the mask lookup indexes the FIRST axis of an N-D mask, so
  every hard-masked N-D put raises IndexError before it writes (`too many indices for array: array is 1-dimensional, but
  2 were indexed`, or the lookup's own out-of-bounds text); short values are ZERO-PADDED, not cycled (`put([0, 2, 3], 5)`
  writes 5, 0, 0; a C# number or array is a fresh `np.array`, which resizes); masked values (the masked constant included)
  raise `A masked array does not own its data and therefore cannot be resized.`; an `NDArray` values of another size
  raises `ndarray.resize`'s errors (the caller holds it, so NumPy's reference check refuses; single-segment and OWNDATA
  first: the house `IncorrectShapeException`); the lookup ignores `mode`, the write does not (under `clip` a negative index
  writes, and unmasks, index 0); a literal is converted before the cast, so it wraps where the soft branch raises the
  OverflowError.
- The soft branch writes a masked values' DATA (the masked constant's 0.0, cast), a plain target goes through
  `ndarray.put`, and the mask is written in place and shrunk to nomask when all-False.
- One divergence (`[Misaligned]`): for an `NDArray` values of the indices' size but another shape NumPy reshapes the
  caller's array in place; NumSharp relabels an alias.
- Gates: the zero-excuse, type-strict oracle tier `ma_put.jsonl` (`gen_ma_oracle.py put`) and
  `Ma/np.ma.put.NumPyPort.Test.cs`.

## Text and `StringDType`

- Over fixed-width text, where the ufunc behind a member has no string loop, the member refuses with NumPy's text: the
  masked reductions, products, extrema, `clip`, `allclose`, `median`, `trace` and `masked_values` (`add.reduce`'s
  resolved-dtypes TypeError, the comparison no-loop texts that name `StrDType` / `Float64DType` classes, `isinf`'s
  safe-casting text, the str / `_PyFloatDType` DTypePromotionError, `data type must provide an itemsize`); where the member
  reads the text (a number formatted into a filled slot, truth values, a sort with masked text) it computes. The text fill
  value is MATERIALIZED at its own width (`'N/A'`, `<U3` / `|S3`) when it is first read; a later assignment writes INTO
  that stored array (`'hello'` → `'hel'`), and only `__array_finalize__` converts it to a new dtype (`<U1` → `'N'`).
- Over `StringDType` the fill value is `'N/A'` (`default_filler['T']`, stored as a `<U3`, read back as a string);
  movement, printing (an NA element prints as its NA object), fills, masks, casts, comparisons, `add`, the logical
  ufuncs and the sums compute, and `sort` / `argsort` / `median` / `unique` compute while no masked slot needs a fill
  value. Every member that orders or extremizes through numpy.ma's fill tables (`min` / `max` / `ptp` / `argmin` /
  `argmax`, `sort` and `median` with a mask, `unique` with a masked slot, the set routines) raises `Unsuitable type
  StringDType() for calculating minimum.` BEFORE it reads the mask: the fill tables are keyed by the scalar type, and a
  `StringDType`'s is Python's `str`. The
  ufunc members raise the dispatcher's refusal, which names DType CLASSES (`NDStringUfuncs.VString.cs`: `(<class
  'numpy.dtypes.StringDType'>, <class 'numpy.dtypes._PyFloatDType'>) -> None`; a C# number literal is NEP 50's abstract
  class through its literal mark).
- The set routines reach NumPy's refusal WITHOUT the uniques before it (`VStringSetOpDryRun`, stand-ins with the
  operand's dtype, masked-ness and emptiness). The legacy products (`dot`, `inner`, `convolve`, `correlate`): a
  `StringDType` first operand (or a `U` one beside it) is the legacy-only refusal (`This function currently only supports
  native NumPy dtypes ...`); beside any other class NumPy multiplies Python objects and its FIRST product decides; a
  product that does not raise is an object array, a `NotSupportedException` (`VStringProductAnswer` /
  `VStringSlidingAnswer`). `np.unique` over `T` answers at most one element and refuses an axis over two or more
  dimensions with NumPy's two texts; `np.vander` raises `promote_types`'s `DTypePromotionError`.
- Stores: a HARD mask's single-element store raises `'str' object has no attribute 'size'` (the element is a Python
  object); a C# number stored into a masked array is a Python number (literal mark): `coerce=False` refuses it and an
  integer out of range raises `OverflowError`, as in NumPy.
- Gates: string-oracle sections `strma` and `tma`; `Backends/Strings/StringMaskedArrayTests.cs`,
  `Ma/NDMaskedArrayNumPyStatementsTests.cs`, `Ma/np.ma.StringDType.Test.cs`.
