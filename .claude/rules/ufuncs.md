---
paths:
  - "src/NumSharp.Core/Math/**"
  - "src/NumSharp.Core/Operations/**"
  - "src/NumSharp.Core/Backends/Default/Math/*.cs"
  - "src/NumSharp.Core/Utilities/{NDDivision,NDGcdLcm}*.cs"
  - "test/NumSharp.Tests/Math/**"
---

# Elementwise ufuncs: arithmetic, `out=` / `where=` / `dtype=`, bitwise

## The ufunc surface

- Each elementwise ufunc exposes ONE NumPy-shaped overload, `f(x[, x2], NDArray out = null, NDArray where = null,
  NPTypeCode? dtype = null)`, mirroring `f(x1[, x2], /, out=None, *, where=True, dtype=None)`: `out` is the
  second/third positional slot as in NumPy, and `where`/`dtype` are reachable by name without `out`.
- `dtype=` selects the LOOP: the computation runs at that precision even with `out=` (`sqrt([2.], out=f64, dtype=f32)`
  stores the float32-rounded value; `add(0.1, 0.2, out=f64, dtype=f32)` stores `0.30000001…`); `power(2, -1, dtype: f64)`
  is 0.5 (the negative-integer-exponent ValueError applies only to integer loops); `power(10, 11, dtype: f64)` is 1e11
  exactly; `add(True, True, dtype: i32)` is 2 (the bool→logical-OR remap keys off the final loop dtype);
  `negative(bool, dtype: f64)` is legal. Inputs must reach the loop through same_kind casts (`Cannot cast ufunc
  '<name>' input [N] from ...`; binary errors are indexed, unary errors are not).
- Every ufunc cast refusal raises NumPy's `UFuncInputCastingError` / `UFuncOutputCastingError` (both `UFuncCastingError`
  : `UFuncTypeError` : `TypeError`) with NumPy's text and attributes (parity QA-04): an input that cannot reach a `dtype=`
  loop, a loop result that cannot reach `out=` (`Cannot cast ufunc '<name>' output from ...`), a gufunc's text operand,
  `round`/`around`'s float64 composition cast back into a bool or integer array, on every route (the validators in
  `DefaultEngine.UfuncOut.cs`, `GufuncGuard.cs`, the string loops, np.evaluate, fft, linalg, polynomial calculus); a
  missing loop for the operands' dtypes raises `UFuncNoLoopError` (its `dtypes` the classes or descriptors NumPy's
  resolver named), two text classes `UFuncBinaryResolutionError`. A Char / Decimal operand is named by the NumPy dtype it
  stands in for (`NPTypeCode.AsNumpyDescr`: uint16 / float64), as the texts always were. It is not an
  `ArgumentException`; the `where=` mask's 'safe'-cast refusal still is.
- Loop-existence gates raise `No loop matching ... ufunc <name>`: the float-only ufuncs (sqrt, exp, log, trig, `divide`,
  `true_divide`) reject an int or bool dtype; the bitwise ufuncs reject float, complex and decimal dtypes; floor_divide,
  remainder (`np.mod` quotes that name) and fmod reject a bool or complex dtype (integer and float loops only; parity
  QA-53), after the out and mask checks and before any input cast or shape check.
- `positive` is a full ufunc with identity loops at every dtype except bool: `positive(bool)` and `dtype: bool` raise the
  `did not contain a loop with signature matching types <class 'numpy.dtypes.XDType'> -> ...` texts;
  `positive(bool, dtype: f64)` works.
- `round`/`around` follow NumPy's non-ufunc shape `round(a, int decimals = 0, NDArray out = null)`, one overload each
  (NumPy 2.0's removed `round_` and the NumSharp-only `dtype` are gone): `out=` only, the second positional is `decimals`,
  and a cast error at `decimals != 0` names ufunc 'multiply' (NumPy's composition).
  Their `out=` follows `PyArray_Round` (parity QA-31): another SIZE is `invalid output shape` before anything else;
  integer data at `decimals >= 0` is `PyArray_AssignArray` (np.copyto's read-only, cast and broadcast texts); complex data
  assigns its parts (the assignment's broadcast text); float data is the rint ufunc at 0 decimals and
  `multiply(a, 10**d, out)` otherwise, whose refusal lists three operands (`(3,4) () (4,3) `).
- `rint` is the true ufunc form of round-half-to-even: float-tier (bool/i8/u8 → f16, i16/u16 → f32, i32+ → f64; floats
  and complex keep their dtype), reusing `UnaryOp.Round`'s kernel (complex rounds both parts; `dtype=<int>` has no loop).
  `round`/`around` keep integer dtypes (np.round's integer path is an identity copy).
- floor/ceil/trunc have identity loops on every bool and integer dtype. The loop dtype comes from the input tier
  (`sinh(i1, out=f8)` stores float16-precision values). `reciprocal` of an integer 0 is the signed MinValue.
  `sign`/`positive` reject bool with the no-loop text. Bitwise and invert raise the no-loop TypeError for float inputs.
- Positional-dtype overloads (`np.sqrt(x, NPTypeCode.Single)`, `(x, Type)`) exist for source compatibility; they are not
  NumPy call forms (NumPy's second positional is `out`).
- The float-tier binaries (`arctan2`, `hypot`, `copysign`, `heaviside`, `logaddexp`, `logaddexp2`, `nextafter`) promote
  a char operand as uint16 (parity QA-17): float32 beside float16, float32 or char, float64 beside int32 and wider, with
  uint16's bits.
- Tests: `Math/UfuncDtypeOverloadTests.cs`.

## Method forms of ufuncs

- Binary `outer` converts Python-equivalent scalar operands to strong arrays before resolving dtypes. It appends
  one singleton axis to the left operand for each dimension of the right operand, using a view, then calls the
  regular ufunc over the pair. The default layout, mask, casting into out and alias protection are the elementwise
  engine's. `divmod.outer` uses the fused two-output kernel and accepts independent destination arrays. Matrix
  operands and combined ranks above NumPy's limit are refused before computation.
- `fmax` and `fmin` expose `reduce`, `accumulate` and `reduceat` through the existing NaN-skipping typed loops.
  The reductions require an initial value with a mask and have no identity for an empty reduced axis.
- Logical and bitwise AND, OR and XOR share typed folds for `reduce`, `accumulate` and `reduceat`. Logical
  calls fold truth values. Bitwise calls preserve the selected integer or bool lane, with all bits set as the
  default AND identity. Numeric reductions stream through the buffered iterator. A same-dtype, aligned scan
  can write a disjoint output or an exact in-place alias directly. The logical loops also accept text and temporal
  truth values. These paths require numeric or bool outputs and do not accept void inputs.
- Arithmetic, shift, number-theoretic and real ufunc folds run a typed binary operation over the same
  reduction iterator, axis scan and indexed segments. `gcd`, `hypot`, `logaddexp` and `logaddexp2` have
  identities and can reduce multiple axes. The other operations in these families preserve sequential
  order and accept at most one reduced axis. An aligned one-dimensional input can reduce directly
  when the result is a newly allocated scalar. Buffered outputs round-trip through the given dtype
  at each iterator fill. A configured floating-point policy reports the method name after traversal.
  The portable status probes cover the committed cases. Some exceptional inputs to the real libm
  loops can produce different underflow or invalid flags on different hosts.
- All six comparison ufuncs fold the boolean loop. Nonboolean inputs generally require an explicit
  boolean dtype. The first value in a reduction is cast into a disjoint output before the first
  buffered fold. An overlapping output uses a bool scratch result and copies back after the fold.
- The `reduce` methods of `add`, `multiply`, `maximum` and `minimum` default to axis 0. An axis tuple reduces
  all its axes together, and `axis: null` reduces every axis. Omitting `initial` uses the loop identity where
  available. Passing `initial: null` seeds each output from its first element and requires a nonempty reduced axis
  and no mask. A numeric reduction can combine `dtype`, `initial`, `where` and a numeric `out`. An arithmetic
  reduction whose output dtype differs from its loop dtype reloads its running value through the output at every
  buffer fill.
- The four `accumulate` methods default to axis 0 and take a scalar axis or a one-axis tuple. Add and multiply
  use the cumulative engines, including their small-integer and bool widening without dtype or out. With a
  numeric `out`, the arithmetic engines can copy from a completed scan. An aligned `complex64` output
  in the loop dtype can receive the scan directly when it is disjoint from the input or aliases it element for
  element and has no internal overlap. The extrema preserve the input dtype unless loop resolution selects another one. An aligned,
  same-dtype extrema output that is disjoint from or identical to the input is written directly. A partially
  overlapping output is written from a temporary.
- The four `reduceat` methods seed each segment with its first indexed element, then run the selected typed
  reduction across the rest. Decreasing and repeated starts select one element. The iterator remaps the
  segment-index axis independently of the source axis and handles casts, output aliases and writeback.
- Temporal `maximum`, `minimum`, `fmax` and `fmin` implement `reduce`, `accumulate` and `reduceat`.
  The first two propagate `NaT`; the latter two use the other operand when only one is `NaT`.
  The same three methods of `add` sum `timedelta64` in the resolved unit, propagate `NaT` and raise
  `OverflowError` on a sum outside the representable tick range. `multiply` refuses the temporal lanes.
  A cast `reduce` output round-trips through its own descriptor at each iterator fill. Scans and
  indexed reductions use a typed temporary when the output needs a cast. The element lanes are native
  signed 64-bit counts, and the descriptors carry the temporal class, unit and multiplier.
- Arithmetic and extrema reductions, scans and indexed reductions have native `complex64` loops.
  Indexed reductions reject reference-backed text loops.
- Explicit numeric extrema reductions require a numeric output. Arithmetic reductions with a mask or supplied
  initial value reject text outputs whose resolved loops need text conversion. Calls without these arguments
  retain the existing text output routes.
- The binary `.at(a, indices, b)` methods cover add, subtract, multiply, true_divide, remainder, maximum, minimum,
  fmax, fmin, and logical/bitwise and, or and xor. Negative, absolute and square take only `a, indices`.
  They iterate the advanced index block before its basic subspace and broadcast `b` in the indexed result's axis
  order. Each visit casts the result back to `a` before revisiting an index. Overlapping indices or values trigger
  a destination copy with writeback after success.
- Binary `.at` also supports floor divide, power, float power, fmod, the six comparisons, both shifts, gcd, lcm,
  hypot, arctan2, logaddexp, logaddexp2, nextafter, copysign and heaviside. Comparison loops compute bool and cast
  it back on each visit, including fixed-width text, StringDType and temporal destinations.
- The aligned one-dimensional integer route runs directly over the index vector. The general route resolves casts
  once and reuses scalar buffers, including for text casts. Fixed-width text addition and repetition use the
  destination width. The `StringDType` loops use the existing cell operations and allocator.
- All routes reject read-only destinations. NumPy 2.5.4's matching-dtype fast path can bypass writeability on an
  advanced index (oracle gap SU40). NumSharp checks the flag there as well so mapped read-only buffers are safe.
- Unary `.at(a, indices)` also covers positive, sign, reciprocal, invert, logical_not, the real and complex
  exponential, logarithm and trigonometric families listed in the unary-at oracle, and the rounding and predicate
  operations. A predicate writes the boolean result through the destination descriptor for each index. Temporal
  classification recognizes NaT, and StringDType isnan writes the result through the StringDType boolean cast.
  The unary-at oracle checks exact layout, dtypes, errors and bits, with per-operation finite-component ULP bounds
  for complex sin, cos, tan and their inverses to account for sequential libm rounding.
- The indexed unary loops also cover hyperbolic functions and their inverses, angle-unit conversions,
  `conjugate`, `fabs`, `bitwise_count`, `isnat` and `spacing`. `bitwise_count` writes a uint8 loop result,
  `isnat` recognizes the temporal sentinel, and `conjugate` preserves the signed imaginary zero.
  The oracle bounds finite complex hyperbolic differences by operation and dtype. It compares zero signs and non-finite
  components exactly. Exceptional host libm inputs can differ in floating-point status, including underflow during
  the intermediate steps of a complex inverse hyperbolic function.
  Windows `sinh` and `cosh` retain the complex loop's overflow before halving the exponential.
  The large-real `tanh` loop retains the native-width denominator so its signed-zero and overflow boundary depends on phase.
- The new indexed loops report status under a configured floating-point policy for real subtract, multiply, divide,
  remainder and square, and for integer remainder and timedelta divide/remainder. The trivial real indexed loop
  reports the ufunc's name. Other reporting routes use `at`. Complex indexed loops currently do not report those
  statuses.

## Descriptor-only resolution

- The binary method hosts expose `resolve_dtypes(dtypes, signature, casting, reduction)`. The input is a tuple of
  DType descriptors (or the weak Python classes `NDScalarType.PyInt`, `PyFloat` and `PyComplex`) and a descriptor
  or null for each output. The returned tuple holds the loop descriptors in operand order. `divmod` returns both
  the quotient and remainder descriptors.
- A `signature` selects classes via a legacy type string or a tuple. An output descriptor in `dtypes` validates the
  selected loop's output cast. For reductions, the first input slot carries the accumulator descriptor (or null);
  the output slot must be null. The resolver does not allocate or execute operand arrays.
- The type rules share the execution helpers for true division, the float-tier operations, float power, temporal
  arithmetic and add/multiply reductions. The resolver computes a fresh answer. It does not reproduce NumPy's
  call-history effects from the legacy loop cache, and its descriptor set has no Python object dtype.

## The result layout: NumPy's trivial loop, else K order

A fresh ufunc result is laid out as NumPy allocates it. A call `try_trivial_single_output_loop` takes (no `where=` mask,
one output, every non-0-d input of one shape, every input of two or more dimensions aligned, read in its own dtype and C-
or F-contiguous with the same (C, F) flag pair as the first) gets a plain C array, or plain F when that pair is F-only;
0-d and 1-D inputs never fix the order. Every other call is NpyIter's allocation (parity QA-36):
`npyiter_find_best_axis_ordering` over the operands (|strides| compared pairwise, a stride-0 axis abstaining, C kept on a
tie or a conflict) and `npyiter_new_temp_array`, so a permuted operand keeps its memory order, an F set stays F, a
flipped F operand comes out F with positive strides, and a C, stepped, reversed or broadcast-row set gives C. The two
allocations differ only in the strides of extent-1 axes (np.negative of an F (2, 1, 3) int32 array: (4, 8, 8) through
the trivial loop; np.sqrt of it, a cast input: (8, 48, 16) through NpyIter). `DefaultEngine.KOrder.cs`:
- `TrivialLoopLaysOut(a, b, aCasts, bCasts, out fortran)` and its one-input form are the trivial-loop test (a cast or
  unaligned input of two or more dimensions refuses it, as `check_for_trivial_loop` does; then
  `Shape.TrivialLoopIsFortran` over the input shapes). Each caller says which inputs the loop casts: the int32 operand of
  `int32 + float64`; a comparison's operands against `ComparisonKernelKey.GetComparisonType`, where an int64 / uint64
  pair is an exact loop; a unary input whose dtype is not the output's (np.sqrt of int32), except where NumPy keeps a loop
  per input dtype (the float predicates, `logical_not`, `abs` of complex128, `bitwise_count` but for bool), while
  `signbit` casts every non-float input (`UnaryLoopCastsInput`).
- `TryKOrderPlan(dims, operands)` answers whether NpyIter's layout differs from C and how to produce it: up to 64
  dimensions it is `Shape.NpyIterOutputShape` (NumPy's sort, ported); above, only the axes longer than 1 are sorted (the
  extent-1 axes take strides that keep the sequence non-increasing), so a plan stays linear at any rank (200,000
  dimensions are tested). `IsKOrderCVoter` (a C-contiguous, 0-d / one-element, or C-ordered stepped / reversed /
  broadcast operand) and `MayNeedKOrder` decide the common case without a broadcast or an allocation.
  `TryUfuncLayoutPlan` joins the two: the trivial loop's C needs no plan, its F is plain F over the dense axis order,
  anything else is the K plan. `Shape.UfuncOutputShape(dims, inputs, trivialLoopEligible)` is the same decision as one
  allocation shape (np.clip's `ClipResultLayout`).
- The kernels write C, so the routes transpose every operand into the layout's memory order (`IntoKOrder`: views; a dense
  permuted operand becomes C-contiguous, so the SIMD kernels still take it), compute, and relabel the C result in place
  (`NDArray.AdoptLayout`). `KOrderBinary` / `KOrderBinaryPair` / `KOrderUnaryPair` wrap a route for that; the binary
  operator, comparison and unary routes carry it inline (a `kOrderResolved` flag stops the recursion), and skip it when the
  trivial loop lays the call out (a C answer needs nothing; an all-F set they already lay out plain F).
- Covered: arithmetic, comparison and logical ufuncs, the float-tier family, the unary ufuncs, `positive` (and np.clip
  with no bound left, `IdentityLoopResult`: a fresh array in the ufunc layout, never a clone, so the result of a
  read-only or broadcast operand is writeable), `ldexp`, the shifts, `np.clip`, np.power's fast path
  (`PowerPlainResultShape`), the two-output ufuncs (`frexp` / `modf` / `divmod`, both outputs, always the iterator's
  layout), `np.where` (a KEEPORDER iterator over condition, x and y), `np.diff` (its subtract), `np.isclose`, the scans
  (`reductions.md`; a length-1 axis is copied into the accumulate layout, `LengthOneAxisScan`) and `np.nan_to_num`
  (np.array's K copy). A cast an operand needs up front is laid out as the ufunc would lay out the operand
  (`CastInUfuncLayout`: NumPy's buffered cast never votes, so a broadcast operand does not become an F copy).
- A zero-size result has all-zero strides (`memory-views.md`: NumPy's `PyArray_NewFromDescr_int` zeroes every stride of
  an empty allocation).
- The other direction: `np.round` with decimals != 0 allocates `PyArray_Empty(..., ISFORTRAN(a))` (C, or F for an
  F-only input) and a complex input at any decimals is `PyArray_Round`'s `NewCopy(KEEPORDER)`; `np.asarray` /
  `np.asanyarray` with a dtype change under `order='A'` cast in K order (PyArray_FromArray without a contiguity flag),
  while the same dtype copies under `'A'` (C, F for an F-only array).
- A fresh result under `where=` (no `out=`) takes the iterator route's allocation, where the mask votes, as NumPy's.
- Reductions follow the same allocator: a keepdims result re-inserts each reduced axis at its place in NumPy's sorted
  order with the running stride (`ExpandReducedAxis` / `RelabelKeptAxes`, the keepdims form of
  `Shape.ReductionOutputShape`), np.median along one axis takes its mean's layout over the partitioned K-order copy
  (`quantile.md`), and np.tril / np.triu of a non-contiguous input whose NpyIter layout is not C take np.where's
  composition instead of the C row fill.
- Not ported: np.nanmedian over an F or permuted input (numpy.ma's median of the K copy, then `MaskedArray.filled`'s
  view: the array-object oracle's VF08).
- Gates: `Math/UfuncResultLayout.Test.cs` (NumPy's flags and strides for every route above, a 70- and a 200,000-dimension
  operand), `Backends/UfuncResultLayoutTests.cs` (the trivial loop against NpyIter per route, cast and unaligned
  inputs), the `ufunc` family of the layout-parity corpus (`Backends/LayoutParityOracleTests.cs`), the array-object
  tiers' layout facets (`view_flags`, `matrix`), the matrix-operand tier.

## `out=` and `where=`

Supported on the binary ufuncs `add`/`subtract`/`multiply`/`divide`/`true_divide`/`mod`/`power`/`floor_divide`/
`arctan2`/`bitwise_and`/`bitwise_or`/`bitwise_xor` and the unary ufuncs `sqrt`/`exp`/`log`/`sin`/`cos`/`tan`/`abs`/
`absolute`/`negative`/`square`/`log2`/`log10`/`log1p`/`exp2`/`expm1`/`cbrt`/`sign`/`floor`/`ceil`/`trunc`/`reciprocal`/
`sinh`/`cosh`/`tanh`/`arcsin`/`arccos`/`arctan`/`deg2rad` (`radians`)/`rad2deg` (`degrees`)/`invert` (`bitwise_not`)/
`rint`. Engine plumbing: `Backends/Default/Math/DefaultEngine.UfuncOut.cs`.
- `out` joins the broadcast but is never stretched, needs a same_kind cast from the loop dtype (resolved from the
  inputs), is returned itself, and may alias an input (overlap-safe through COPY_IF_OVERLAP). `where` must be bool,
  broadcasts and joins the output shape; masked-off `out` slots keep their contents.
- NumPy's order of the refusals, every ufunc: the `dtype=` class check, a read-only `out`, a non-bool mask (both parsed
  by `UfuncLoopCode` for every operand), the loop (no-loop / input cast), the out cast, then the shapes in NumPy's two
  phases: every operand broadcast together first, the failure listing the inputs, then `out`, then `where` (a trailing
  space), and only then `out`'s no-stretch check against the joint shape (`ResolveUfuncIterationShape`,
  `BroadcastUfuncInputs`). A fresh result under `where=` takes NumPy's iterator layout, the mask voting
  (`WhereResultShape`: F operands under an F mask give an F result). The ufuncs that handle `out=` themselves (`ldexp`,
  `divmod`, `modf`, `frexp`) keep their own texts and order (divmod's follows NumPy's two-output call: The divmod
  family).
- NEP 50's weak operand is the Python scalar alone: in C# the 0-d array a number literal becomes through the implicit
  conversion (`NDArray.WasPythonLiteral`: the integer primitives, `float`, `double`, `Complex`; the `object` operator
  overloads mark a boxed number the same way, `NDArray.OperatorOperand`). It adopts the other operand's dtype, an array or
  a strong 0-d array alike (`np._FindCommonType(NDArray, NDArray)`: `uint8 + 100` is uint8, `np.uint8(10) + 5` uint8).
  Every other 0-d operand is a NumPy scalar or 0-d array and promotes STRONGLY, as in NumPy 2: an element read
  (`uint8 + i64[1]` is int64), a reduction result (`f16 * f32.mean()` is float32), `np.array(x)`, `NDArray.Scalar(x)`,
  a `Half` / `char` / `decimal` value. Library code that means a Python number passes a literal-marked operand
  (`NDArray.PythonLiteral(x)`, `NDArray.FromPythonOperand(value)`), never `NDArray.Scalar`.
- C# numbers and NO array: their types decide (`NDArray.WasNumber`, `IsPythonsOwn`, `WeakOperands`; `DTypePromotion.CommonNumberType`).
  `int`, `long`, `double` and `Complex` are Python's numbers, a number of any other type is the NumPy scalar of its type:
  `np.add(2.5f, 1)` is float32, `np.add((sbyte)3, 1000)` the OverflowError of `np.int8(3) + 1000`, `np.add(int.MaxValue, 1)` int64. A
  lone C# `int` is an int64 to the ufuncs that keep an integer's dtype (`NDArray.LoopOfInt` names the loop, `AsPythonInt` converts
  where a function is more than one loop): `np.square(100000)` is 10000000000. Every new binary ufunc with a promotion of its own
  asks `WeakOperands`, never the marks. The functions that promote with np.result_type (np.where, np.select, np.choose, np.clip's
  bounds) read each number as Python's whatever its type, and an array of a number has its C# dtype (`np.array(5)` is int32). Still
  apart from NumPy: complex64 (one complex dtype), np.ldexp of an int and a narrow integer. Gate: `Math/NumbersWithoutAnArrayTests.cs`.
- A weak Python int (a C# integer literal) is range-checked against the FINAL loop dtype before any kernel runs
  (`ExecuteBinaryOp` → `CheckWeakPyIntOperand`: `np.maximum(int8, 1000)` and `np.int8(1) + 1000` are NumPy's
  `OverflowError: Python integer 1000 out of bounds for int8`; a bool array meets the int in the int64 loop; np.power
  checks it before its negative-power error), and an int past 2^53 is re-packed into a float16 / float32 loop
  (`RepackWeakIntForFloatLoop`). A strong 0-d integer is cast into the loop like any array (`int8 * np.array(1000)` is
  int64). The comparisons pack every weak scalar the same way (`comparison.md`).
- A passed-in masked out is flagged READWRITE (NumPy's masked ufunc rule), so an out that overlaps an input keeps its
  masked-off positions instead of receiving buffer contents.
- Trivial loop: a binary call whose operands are all trivially iterable (one dtype, out C- or F-contiguous, array inputs
  of out's dims in its order or one size-1 input, out disjoint from each input or the input itself) skips the iterator
  and calls the DirectIL kernel a fresh result uses (`TryTrivialBinaryOpInto`, `DefaultEngine.BinaryOp.cs`), as NumPy's
  `try_trivial_single_output_loop` does for a provided out. float16 add/subtract/multiply/divide into an out take the
  SIMD widen-compute-narrow kernels; for those four ops the route also takes broadcast and strided inputs into a C or F
  out (`TryHalfArithBroadcastInto`: the strided widen-compute-narrow kernel walks the out's memory order; an input that
  is the out itself runs in place; any other overlap stays with the iterator's copy). Gates:
  `Backends/Kernels/TrivialBinaryOutTests.cs` (every dtype through both routes, byte-compared, with the declines and the
  overlap rule) and `Math/HalfArithKernelTests.cs`.
- A one-element operand with more dimensions than the other declines the binary, comparison and shift scalar-broadcast
  shortcuts, so the result keeps NumPy's shape (`(7,) op (1,1)` is `(1,7)`). Gate:
  `Backends/Kernels/OneElementOperandRankTests.cs`.

## `np.fix`, `np.fabs`

- `fix(x, out=None)` is a verbatim delegation to `trunc(x, out=out)` (NumPy's `_ufunclike_impl.py`): dtype preservation
  (int/bool identity, floats truncated), NaN/±inf pass-through, the sign of `-0.0`, and trunc's error surface (complex
  and text raise trunc's `TypeError` texts, which name `trunc`, as NumPy's fix leaks them). No `where`/`dtype` parameter.
  The statement is `TensorEngine.Fix` (`Backends/TensorEngine.UfuncLike.cs`; `Backends/Default/Math/Default.Fix.cs` calls
  the operand engine's `Truncate`); the facade `Math/np.fix.cs` keeps the matrix rule. Gated by the `unary` tier's `trunc`
  corpus through the `fix → trunc` alias and `Math/np.fix.Test.cs`.
- `fabs` is the float-only absolute value (NumPy's `TD(flts, f='fabs', astype={'e':'f'})`): it promotes bool/int to
  float (NEP 50: bool/int8/uint8 → float16, int16/uint16/char → float32, int32/uint32/int64/uint64 → float64;
  float16/float32/float64/decimal kept) and has no complex loop. The operation is `abs` on the float loops (clear the
  sign bit), so `UnaryOp.Fabs` aliases `UnaryOp.Abs` at every kernel emit site; it is a separate enum value only so that
  `UfuncName(UnaryOp.Fabs) == "fabs"` names the ufunc in errors. The promoting path casts int→float before the abs
  (`fabs(int.MinValue)` is the exact float magnitude). Bit-exact with NumPy, including `-0.0 → +0.0`, `±inf → +inf` and a
  negative NaN whose sign bit is cleared with its payload kept. Complex is refused with NumPy's three error paths: no
  `dtype=` → `TypeError` "ufunc 'fabs' not supported for the input types…"; `dtype=` float → "Cannot cast ufunc 'fabs'
  input from complex128 to <float> with casting rule 'same_kind'"; `dtype=` complex/int → "No loop matching the
  specified signature and casting was found for ufunc fabs". Gates: `Math/np.fabs.Test.cs`, the `unary`/`errors_full`
  tiers.

## `np.clip`

A port of `numpy/_core/_methods.py::_clip` (behind `np.clip` and `ndarray.clip`), of `fromnumeric.clip`'s keyword rule
and of the ufunc call it routes to. Signature `clip(a, a_min=null, a_max=null, out=null, dtype=null, min=null, max=null,
where=null)`; `ndarray.clip(min, max, out, dtype, where)`. A C# integer literal bound (`NDArray.WasPythonLiteral`) is
NumPy's Python int (`type(min) is int`); every other bound is strong — an element read, a reduction result,
`np.array(5)`, and a `char` (NumPy's uint16 scalar in the boundary map): neither dropped nor packed, it promotes
(`np.clip(int8, i64[0], i64[1])` is int64). `np.ma.clip` hands a bare C# number through as the literal. The loop dtype is one
promotion over the array and the bounds (`PromoteClip`): the strong operands together, then the literals. Two at a time would
make (int16, uint16, float16) and (int8, 1.5, float16) float64 where NumPy's are float32 and float16.
- Keyword rule (raised before any ufunc error, a read-only out included): `min=`/`max=` alone are the bounds; both
  positionals plus a keyword → ValueError "Passing `min` or `max` keyword argument when `a_min` and `a_max` are provided
  is forbidden."; one positional plus a keyword → TypeError "clip() missing 1 required positional argument: 'a_min'" (or
  'a_max'). C# has no "omitted" distinct from null, so a null positional counts as omitted only when a keyword is given
  (`[Misaligned]`: `np.clip(a, 1)` is legal here).
- Drop rule: on an integer array, a bound at or past `iinfo(a.dtype)` (`min <= iinfo.min`, `max >= iinfo.max`) cannot
  clip anything and is dropped: `np.clip(uint8, 0, 256)` returns the array unchanged, `np.clip(uint8, -1, 100)` only
  clips from above.
- Routing: no bound left → `positive` (a typed copy with positive's rules: `np.clip(bool_array)` raises its no-loop
  TypeError); one bound → `minimum`/`maximum`; two → the clip kernel. The routed name is what every cast error quotes.
  `where=` and `dtype=` ride along.
- Packing: a kept bound that does not fit the LOOP dtype raises OverflowError "Python integer 1000 out of bounds for int8"
  before any element is read, so an empty array raises too (`NDExprTypeRules.CheckPyIntPacksIntoLoop`, NumPy's
  `@TYPE@_safe_pyint_setitem`).
- Range vs loop: the drop rule uses the INPUT's range, while `dtype=` moves the packing: `np.clip(int8, 1000, 2000,
  dtype: np.int16)` is legal (all 1000).
- Platform texts: past ±2³¹ NumPy's text follows the platform C `long`; NumSharp pins the LP64 (Linux/macOS) texts. A
  value past long.MaxValue reports "Python int too large to convert to C long", except into uint32/uint64.
- Casts: `dtype=` validates each input same_kind, in operand order (a Python int reaches any integer or inexact loop but
  not bool, named int64), so `np.clip(f64, min: 3.0, dtype: int32)` raises. `out=` accepts any same_kind-reachable dtype
  (computed at the loop dtype, then cast in through the iterator's buffers). A given `out` is returned itself.
- Broadcasting (NpyIter's joint broadcast): the array, both bounds, `out` and `where` broadcast together: a bound may be
  larger than the array (`np.clip(arange(3), zeros((2,3)), 1)` is (2,3)), and an out larger than every input receives
  the broadcast; out itself never stretches. NumPy's texts: "operands could not be broadcast together with shapes (3,)
  (4,) () (3,) " (every operand, 0-d as `()`, trailing space) and "non-broadcastable output operand with shape (3,)
  doesn't match the broadcast shape (2,3)".
- `where=` must be bool (`ArgumentException` "Cannot cast array data from dtype('int64') to dtype('bool') according to
  the rule 'safe'", NumPy's TypeError text). Masked-off positions of a given out keep their contents; of a fresh result
  they are uninitialized, as in NumPy.
- Overlap: an out that overlaps an input other than as its exact elementwise alias (`np.clip(x[:-1], 1, 4, out=x[1:])`)
  is computed as if from a copy (NDIter COPY_IF_OVERLAP); the in-place `np.clip(x, lo, hi, out=x)` is not copied. With
  `where=` the out is READWRITE, so masked-off positions come back intact.
- Error order: keyword rule → read-only out → where= dtype → packing → dtype= input casts → out cast → broadcast / out
  shape.
- Promotion: literal bounds use the ufunc array-scalar table (`np._FindCommonArrayScalarType`), so a Char array with a
  float bound promotes to float64 instead of truncating the bound into char; every other bound promotes strongly
  (`DTypePromotion.PromoteTypes`).
- The float loop: NumPy's clip loop runs its CONST fast path (`_npy_clip_const_minmax_`: `x < lo ? lo : x; x > hi ? hi :
  x`; a tie keeps the element, so `np.clip(-0.0, 0, 1)` is -0.0; a NaN bound fills the call with that NaN's bits)
  whenever both bound strides of an inner-loop call are 0, else the general `MIN(MAX())` (a tie takes the bound). Which
  one runs depends on NumPy's trivial-loop test and NpyIter's axis order, coalescing and buffering; a (2,1) bound against
  a (2,3) array runs const when NpyIter does not buffer it, and a one-element call off the trivial loop runs const.
  `Default.ClipNDArray.ConstLoop.cs` asks the shared port of that decision (`DefaultEngine.UfuncInnerSteps.cs`). On x86
  the const compare-selects are `MAXPD(lo, x)` / `MINPD(hi, x)` (the second operand on a tie or a NaN).
- The complex loop: complex128 has no const path, only `_NPY_MIN(_NPY_MAX(x, lo), hi)` with clip.cpp's own selection,
  `_NPY_MAX(a, b) = isnan(a) || CGT(a, b) ? a : b` and the STRICT `CGT(p, q) = p.re == q.re ? p.im > q.im : p.re > q.re`
  (`_NPY_MIN` the mirror with `CLT`). Only the running value is tested for NaN, so a bound's NaN wins only where the
  comparison picks the bound (`np.clip([5, 20], complex(1, nan), 10)` is `[5, 10]`; a NaN REAL part in a bound fails every
  comparison, so that bound is returned), and a tie takes the bound. These are not the maximum / minimum ufuncs' helpers
  (`CGE` / `CLE`: a tie keeps x, any NaN propagates), which a ONE-bound complex clip runs, as NumPy routes it. Two-bound
  callers pass `clipSelection: true` to `EmitScalarClamp` (`ComplexClipMax` / `ComplexClipMin`): the flat kernel's
  scalar loop and the iterator body, which is `NDExpr.Clip`'s too.
- Result layout: a fresh result takes NumPy's ufunc output layout (`Shape.UfuncOutputShape`, `ClipResultLayout`): the
  trivial loop's plain C or F when there is no mask and no input of two or more dimensions is cast or unaligned, else
  NpyIter's order (the operands' memory order, the mask votes, C wins ties); a dense F or permuted input is clipped as a
  C run and relabelled (`NDArray.AdoptLayout`). The no-bound route is positive's own result (`IdentityLoopResult`).
- Two execution routes (`Backends/Default/Math/Default.ClipNDArray{,.Iter,.ConstLoop}.cs`): the FLAT route (no `where=`,
  every operand one dense run after the layout permutation, no harmful overlap) runs the whole-array kernel
  (`DirectILKernelGenerator.Clip.cs`: an output-alignment peel, then aligned stores; past 16 MiB out of place,
  non-temporal stores + sfence); everything else is NumPy's structure, ONE NDIter over (a, lo, hi, out[, where]) driving
  a Tier-3B clip kernel (`DirectILKernelGenerator.Clip.InnerLoop.cs`) through the broadcast-pattern stages
  (`kernels.md`). The flat route reads scalar bounds in place or converts them into stack slots (no 0-d astype per call);
  kernel bodies and op-flag arrays are cached per key.
- Divergences: the keyword rule's null-as-omitted reading; `where=` with an overlapping out
  of ANOTHER dtype (NumPy round-trips the masked-off values through the loop dtype, NumSharp keeps them exactly); the
  `where=` mask's error TYPE; `np.broadcast_to` / `np.broadcast_arrays` keep an extent-1 axis's original stride where
  NumPy writes 0 (only a one-element bound built by broadcast_to can change clip's const-loop decision through it).
- Gates: the `clip_pyint` and `clip_ufunc` tiers, `Math/np.clip.{PythonIntBounds,Ufunc,Complex}.Test.cs`,
  `Backends/Kernels/BroadcastPatternStageTests.cs`.

## The divmod family

- `np.remainder` is an exact alias of `np.mod` (floored remainder; the result takes the divisor's sign).
- `np.fmod` is `BinaryOp.Fmod`, the C remainder (truncated division; the result takes the dividend's sign): `fmod(-7,3)
  == -1` where `mod(-7,3) == 2`. It rides the `Mod`/`FloorDivide` seam (`ExecuteBinaryOp` → the scalar per-element kernel
  `EmitFmodOperation` → `NDDivision.Fmod*`), so it inherits every layout, NEP 50 promotion (an integer stays integer,
  bool → int8), out=/where=/dtype= and every dtype. Integer `fmod` is C# `%` with the ÷0 → 0 and int/long MIN % -1
  guards; float `fmod` is C# `a % b` (bit-identical to C `fmod`); complex is refused (NumPy's TypeError).
- `np.divmod` returns `(floor_divide(x1, x2), remainder(x1, x2))`, byte for byte across ÷0 → (±inf, nan) / (0, 0) for
  integers, signed MIN / -1 → (MIN, 0), ±inf, nan and -0.0. The common path is one fused IL kernel
  (`DirectILKernelGenerator.DivMod.cs`: a 4×-unrolled scalar two-in/two-out loop over `NDDivision.Divmod*(a, b, out mod)`
  for contiguous, promoted operands). The integer helpers use one division (`q = n / d; r = n - q * d`).
- No complex loop (parity QA-27): a complex operand with no `dtype=` is NumPy's generic no-loop TypeError (`ufunc 'divmod'
  not supported for the input types, ...`, the text floor_divide and remainder raise), refused for the loop before any
  element is read (a zero-size operand too) and, on the keyword route, after the outs and the mask; under a real
  `dtype=` it is the `input 0` cast refusal instead. A bool or complex `dtype=` request is the no-loop text for all four
  (divmod's DivModNoLoopText; floor_divide / remainder / fmod since parity QA-53).
- `out=(q, r)` (either slot null), `where=` and `dtype=` run NumPy's two-output ufunc call (`DivModInto`,
  `Default.DivMod.cs`): ONE NDIter over `(x1, x2, out1, out2[, where])`, with np.clip's flags (COPY_IF_OVERLAP,
  OVERLAP_ASSUME_ELEMENTWISE, outputs NO_BROADCAST, a masked caller out READWRITE, buffered casts for an input or out of
  another dtype, a 0-d input cast up front), driving a C# two-output inner loop over the same `Divmod*` cores. Each
  element pair is read before either result is stored, so an out that IS an input (`np.divmod(a, 2.0, out=(a, r))`)
  still gives the remainders of the original dividends; any other overlap is COPY_IF_OVERLAP's copy. One array for
  both outs keeps NumPy's last store: the quotient for float16/32/64 (the remainder is written inside `npy_divmod`),
  the remainder for integers. Checks in NumPy's order, nothing written before they pass: both outs' writeability, the
  mask, the loop (`dtype=` bool / complex: `No loop matching … for ufunc divmod`), the Python-int pack, the `dtype=`
  input casts (`ufunc 'divmod' input 0`), the out casts numbered by operand (`output 2` / `output 3`), then the
  iterator's broadcast (every operand listed) and the no-stretch check. A fresh result takes the iterator's layout,
  every passed operand voting (`Shape.NpyIterOutputShape`); a text out is filled from a loop-dtype array after the loop.
  Gate: `Math/np.divmod.OutRoute.Test.cs`.
- float16 `mod`/`floor_divide`/`fmod` compute in float32 (NumPy's HALF loop `astype 'e'->'f'`) through the
  `NDDivision.*Single` helpers, so float16 ÷0 gives ±inf, bit-exact.
- Gates: the `divmod_power`/`multioutput` tiers and the Math unit tests.

## `np.float_power`

Power at a minimum precision of float64 (NumPy's `dd->d`/`DD->D` loops only). `Default.FloatPower` resolves the float
loop (complex128 if either operand is complex, else float64) and runs the power kernel on that loop
(`ExecuteBinaryOp(BinaryOp.Power, …)`, `Math.Pow` / `ComplexPowNumPy`), never np.power's scalar-exponent fast path:
NumPy's float_power loop has none, so `float_power(757.7617475757002, 2.0)` is pow's `...03c2`, not `x*x`'s `...03c1`.
- Every real input (bool, integers, float16, float32, decimal, char) promotes to float64 and a complex operand to
  complex128; with no integer loop, a negative integer exponent is legal (`float_power(2, -1) = 0.5`).
- `dtype=` may select only float64 or complex128 (else "No loop matching…for ufunc float_power"); out=/where= and every
  layout ride Power's machinery.
- Error order (NumPy's): read-only out → non-bool where → dtype no loop → complex input cannot cast to float64 → out cast
  → shape, raised with the `float_power` name.
- Complex inherits power's complex divergence (F5: `npy_cpow` against the host `cpow`, ~ULP for non-integer and large
  integer exponents, plus inf/NaN edges): bit-exact on the integer-exponent branch, excused otherwise.
- pow on every element on both sides: parity is the speed ceiling (no SIMD `pow` exists).
- Gates: the `divmod_power`/`out_where`/`specials`/`power_fast` tiers, `Math/np.float_power.Test.cs`.

## `np.power`'s float loops

NumPy 2.5.4's DOUBLE_power / FLOAT_power test the exponent's STEP in each inner-loop call: with `steps[1] == 0` they read
the exponent once and write `1.0/x`, `1.0`, `sqrt(x)`, `x` (raw bits; a signalling NaN kept) or `x*x` for -1, 0, 0.5,
1, 2 (compared in the loop dtype: -0.0 takes the 0 branch, NaN none); any other exponent or a nonzero step is pow. The
answers differ (`757.7617475757002 ** 2`: `x*x` `...03c1`, pow `...03c2`; `-0.0 ** 0.5`: sqrt -0.0, pow +0.0;
`-inf ** 0.5`: sqrt NaN, pow +inf), so which calls the ufunc makes is part of the answer.
- The decision is ported once (`Backends/Default/Math/DefaultEngine.UfuncInnerSteps.cs`, `NumPyUfuncInputSteps`, shared
  with np.clip's const loop): `check_for_trivial_loop` (a cast or unaligned 0-d / ≤ bufsize 1-D input is copied; any
  other, or an out of another dtype or unaligned, refuses the trivial loop), `try_trivial_single_output_loop` (a 0-d input
  has step 0, a 1-D operand its own stride, an N-D operand the item size; an operand contiguous in BOTH orders does not
  fix the operation order), then NpyIter (fill_axisdata, the axis sort, flips, COPY_IF_OVERLAP, coalescing,
  `npyiter_find_buffering_setup`'s cost model with `np.getbufsize()`; a read-only 0-d cast input is copied eagerly; a
  buffered single-stride broadcast keeps step 0). The decision is uniform over a call. The same port also yields the
  whole call plan (`NumPyUfuncCalls` → `NumPyUfuncCallPlan`, `DefaultEngine.UfuncCallPlan.cs`): the visiting order (the
  sorted, flipped axes before coalescing), the slab of one pass over the buffer core and its outer dimension, the call
  size (the slab, or the largest multiple of the core within the buffer when an operand is buffered), and the
  trivial loop's operand addresses. np.fmax / np.fmin read their positions from it (`comparison.md`).
  Consequences: a 0-d exponent is the fast path on every route (plain, out=, where=); `(1,) ** (1,)` is pow (the trivial
  loop's 1-D step) but `(5,) ** (1,)` and a one-element call with a cast out are fast (NpyIter, step 0); a column
  exponent `(R,1)` against `(R,n)` is fast only when NpyIter leaves it unbuffered (n > bufsize / 2 at the default; with
  every input cast, rows of exactly bufsize stop the core and stay fast).
- Execution (`Default.Power.StrideZero.cs`, `PowerFloatLoop`): a single-valued exponent with a fast value runs the SIMD
  unary kernel (square / sqrt / reciprocal / positive) or a fill with 1, out= included, where= as compute-then-masked
  np.copyto; a varying exponent that NumPy's calls see with step 0 runs one NDIter pass with NumPy's per-call branch per
  element and, when both inputs are the loop dtype, a vector body (`PowerStrideZeroVector128/256/512`, generic over
  float/double: the broadcast loops hand it a uniform exponent vector, one compare selects one vector op); everything
  else is pow. float16 (HALF_power) and np.float_power have no fast path.
- A negative exponent in an integer loop is NumPy's `ValueError`, raised from inside the loop: not for an operand without
  elements, not for elements a mask skips, and after a literal that does not fit the loop (`OverflowError`).
- Complex power uses unfused products for the small integral exponent loops. On Windows the general loop
  uses real power for positive real bases and real exponents. The phase reduction for extreme non-real
  operands can differ from NumPy's host `cpow`, including zero and infinity classification.
- np.evaluate's `Power` takes the same decision and the same bodies (`evaluate.md`).
- Gates: the `power_fast` tier (zero excuses), `Math/np.power.StrideZero.Test.cs`, `NDEvaluateStepTests`.

## `np.gcd` / `np.lcm`

NumPy's `npy_gcd@c@`/`npy_lcm@c@` and the `@TYPE@_gcd`/`@TYPE@_lcm` integer loops. Integer-only: bool, half, single,
double, decimal, complex and the uint64+signed → float64 NEP 50 pair name no loop and raise `ufunc '{name}' did not
contain a loop with signature matching types (…, …) -> None` (TypeError; the `dtype=` variant closes with
`-> {dtype}DType`). Both operands and the output share one integer dtype; a bool with an integer promotes to that
integer's loop. `BinaryOp.Gcd`/`BinaryOp.Lcm` ride the `Fmod` seam (`EmitGcdLcmOperation` → `Utilities/NDGcdLcm.{Gcd,Lcm}*`,
one helper per integer dtype including Char), so they inherit every layout, out=/where=/dtype= and weak scalars.
- The helpers port NumPy: an unsigned Euclidean core (`while (a != 0) { c = a; a = b % a; b = c; }`), signed = the core
  on the magnitudes reinterpreted back, `lcm = gcd == 0 ? 0 : |a| / gcd * |b|`. A signed result can be negative when the
  magnitude wraps (`gcd(int8 -128, -128) == -128`, `lcm(int32.Min, 1) == int32.Min`), and the lcm product wraps the dtype
  (`lcm(int16 21000, 14000) == -23536`).
- No SIMD (a data-dependent loop), like NumPy: there is no vector integer division or vector TZCNT, and binary/Stein's
  GCD is slower than division-based Euclid on x86. Parity is the speed ceiling.
- The no-loop refusal names the operands' classes (`DefaultEngine.OperandClass`): a C# number beside an array by NEP 50's abstract
  class (`_PyLongDType`), between two numbers by it only when it is Python's own (`NDArray.WeakOperands`). Expressions say the same.
- Gates: `Math/np.gcd.Test.cs`, the `gcd` tier.

## Bitwise

`bitwise_and`, `bitwise_or`, `bitwise_xor` (out=/where=/dtype= supported), `invert`, `left_shift`, `right_shift`.
Float/complex/decimal INPUTS raise NumPy's coercion TypeError, while a float/complex/decimal `dtype=` raises the no-loop
text (two different messages). Error order: a bad `where` → no loop → the out cast → the shape.
