---
paths:
  - "src/NumSharp.Core/Sorting_Searching_Counting/**"
  - "src/NumSharp.Core/Backends/Default/Sorting/**"
  - "src/NumSharp.Core/Backends/Default/Math/Reduction/Default.Reduction.Arg*.cs"
  - "src/NumSharp.Core/Backends/Default/Indexing/Default.{Argwhere,FlatNonZero}.cs"
  - "src/NumSharp.Core/Utilities/QuickSelect.cs"
  - "test/NumSharp.Tests/{Sorting,Sorting_Searching_Counting}/**"
---

# Sorting and searching

The engine members are DefaultEngine's `TensorEngine.Sort` / `SortInPlace` / `ArgSort` / `Partition` /
`PartitionInPlace` / `ArgPartition` (`Backends/Default/Sorting/Default.Sort.cs`) and `LexSort` (`Default.LexSort.cs`),
over the AxisSort / AxisPartition kernels; `Sorting_Searching_Counting/np.*.cs` are the facades. Text (`S` / `U` /
`StringDType`) sorts, searches and set routines: `strings-compute.md`.

## Numeric value sorts

`AxisSort.Sort` follows NumPy's `fromnumeric.sort`. With `axis=null` it flattens once in C order. A specified
axis sorts a KEEPORDER copy. `NDArray.sort` sorts the original writeable lines. `AxisSort.Values.cs` drives the
one- and two-dimensional cases with their byte strides and base offset. Higher ranks use the all-but-axis
iterator unless disjoint, packed lines can be visited in physical order. Each operation rents at most one
numeric radix workspace, lazily. A contiguous 32- or 64-bit line can serve as the alternate key column once
its input has been consumed. A stepped array of narrower elements can have the same stride and still needs
a separate column.

- A Boolean vector count requires bytes 0 and 1. Other Boolean bytes follow unsigned byte order. Short
  contiguous integer rows can use insertion sort. On SSE4.1 or AdvSimd, `SortNetwork` orders 8–64
  reversible uint keys with four-lane bitonic merges. Int64 and UInt64 must first fit one uint interval.
  AVX2 admits longer runs and short tails. The packed network validates the range of its 32-bit input
  before writing to the source. It can sort eight vectors of 16-bit lanes by column, merge adjacent columns
  and restore the original width. For wide, nonmonotone samples of a dense 1D int32 or uint32 input,
  a fresh ascending sort can partition directly into its result. The sample selects the path only.
  A block of eight integer keys can use vector counters only after checking the entire row.
  The AVX double network requires ordinary values without NaNs or negative zero. Padding belongs to private
  storage because a key column can end at the first saved NaN. Never use a value network to permute indices.
- Contiguous ordered runs can skip sorting or reverse after checking all adjacent pairs. A nonincreasing float row
  can reverse only after excluding NaNs and negative zero. Counting compact integer ranges leaves the
  input untouched until the whole line qualifies. From 128 elements, a compact histogram miss can retry a 4,096-key interval with two six-bit
  digits, switching to a direct histogram at 4,096 elements. Wide 16-bit domains use all 65,536 bins from
  262,144 elements onward. Unsigned 16-bit rows of that size skip the interval retry. The radix fallback
  covers the full type range.
- `RadixSort.SortValues64` can order the high word first, then resolve each run of matching high words
  using all key bits. Equal high words alone never establish equality. For up to 4,096 ordinary floating keys,
  `AxisSort.FloatPrefix.cs` can compress the sign and two exponent windows into a two-byte prefix. A miss
  leaves the input intact. Resolve each tied prefix by the full key, including the low word of a double.
  Dispersed keys can use two nine-bit digits with bounded insertion work. Long high-word sorts also try
  correcting actual inversions before scanning all equal-prefix runs. A budget miss retains every key.
  AVX2 partitions int32, uint32, ordered float32 keys and qualified doubles between two buffers. Its leaf
  network uses up to 16 vectors with private padding. Never apply a value-only partition to an index column.
- Ascending float32 and float64 use reversible keys. SIMD conversion stops ahead of a negative zero or NaN,
  leaving the exceptional lanes for the scalar code. Zero signs stay in input order for both ascending kinds,
  the deterministic stable answer. NumPy's default zero order is CPU-dependent. The default NaN tail follows
  NumPy 2.5's x86-simd-sort swaps. Stable sorting retains payloads in input order. A compact fractional
  grid may use counting only after checking every value for exact scaling, range and zero sign.
  Contiguous AVX2 float32 rows of 8 or 16 can sort in registers. From 4,096 to 1,048,576 values, eligible
  rows transform to keys during the first partition. The scratch column is the only destination until the
  entire input qualifies. An exceptional value restarts the ordinary path from the untouched source.
- Half values use reversible two-byte keys. For stable sorting, retain zero signs and NaN payloads separately.
  Ordinary complex values first sort by real part, then by imaginary part within each tied run. Stable complex
  lines with NaNs or negative zeros gather through `ArgLineC128`. The default kind keeps its comparison fallback
  on exceptional Half and complex lines. With ordinary real components and all positive-zero imaginary parts,
  a long complex row needs only its reversible real keys.
- Decimal keys are exact signed billionths only when the coefficient fits 32 bits and the scale is at most
  nine. The original Decimal values are gathered, preserving scale. Compare other values as Decimal, breaking
  stable ties by input index. The default sort also falls back for noncanonical representations. Skip or reverse
  ordered Decimal rows only when adjacent ties have identical representations, including scale and zero sign.
- For descending values, reverse an ascending result only when equalities cannot distinguish bits and there
  are no NaNs. All other descending cases keep the permutation in `AxisSort.Descending.cs`.

Gates include `Sorting/np.sort.ValueKernels.Test.cs`, `Sorting/np.sort.SignedZero.Test.cs` and
`Sorting/np.sort.Descending.Test.cs`, `Sorting/SortNetworkTests.cs` and `Fuzz/SortNetworkOracleTests.cs`.
The [23-case replay](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/journey5-sort23/README.md) covers the partition thresholds and short float rows.
The [93-case follow-up](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/journey5-sort93/README.md) adds `SortValueGapTests` and
`SortValueGapOracleTests`. See [the sort plan](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/sort-values.md) and [Project B](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/journey5-project-b/README.md).

## `np.argsort`: one stable radix order

`np.argsort` is one stable LSD radix order for every numeric dtype but decimal (`Backends/Default/Sorting/AxisSort.cs`
over `RadixSort.ArgSortU32/U64`). Every ascending kind gets NumPy's stable (mergesort) order. An argsort
can fold keys that compare equal because the permutation retains the original values and their bits.
- float16 (`ArgLineF16`): `HArgKey16` maps the sign-magnitude bits to an unsigned order with both zeros on one key, the
  non-NaN indices go through the 4-byte core with two key bytes, and the NaN indices follow in input order (`HALF_LT`
  with ties by index).
- complex128 (`ArgLineC128`): `CDOUBLE_LT` is lexicographic on (class, first key, second key), so the line is
  partitioned stably by class (no NaN part; `R+nanj`; `nan+Rj`; `nan+nanj`), the first class radix-sorted by its
  imaginary key and then stably by its real key, the second and third by their one key, the fourth kept in input order.
- np.unique's argsort-and-gather routes run on it (`unique.md`). Gate `Sorting/np.argsort.HalfComplex.Test.cs` (NumPy's
  stable indices under every kind, past the insertion thresholds).

## `np.nonzero` of a 0-d array

`np.nonzero` / `ndarray.nonzero` / single-argument `np.where` of a 0-d array raise NumPy 2.5.4's `ValueError: Calling
nonzero on 0d arrays is not allowed. Use np.atleast_1d(scalar).nonzero() instead.` for every dtype, before reading the
element (`DefaultEngine.NonZero`; parity QA-02, breaking: the numeric dtypes answered like `atleast_1d(a).nonzero()`).
A BOOL operand gets NumPy's longer text, the same words followed by ``If the context of this error is of the form
`arr[nonzero(cond)]`, just use `arr[cond]`.`` (`PyArray_Nonzero`; `DefaultEngine.NonZero0dMessage` picks it, and
numpy.ma's nonzero inherits it). `np.argwhere` keeps NumPy's own atleast_1d branch, and a 0-d boolean INDEX
(`a[np.array(True)]`) is not a nonzero call. Gates: `Indexing/NonzeroIlRefactorTests.cs` (`Refactor_0d_*`), the nine
`dtype_text` cases `nonzero_all/scalar_0d/*` (no excuse) and the `ma_surface` tier's ma.nonzero cases.

## `np.argwhere` / `np.flatnonzero`

Both return views of one buffer, as NumPy's do (`Backends/Default/Indexing/Default.{Argwhere,FlatNonZero}.cs`):
`np.flatnonzero` is the column of nonzero's `(k, 1)` buffer; `np.argwhere` the TRANSPOSE of the `(ndim, k)` stack
`np.asarray(np.nonzero(a))` makes, F-contiguous with byte strides `(8, 8k)` (a 0-d input: `argwhere(atleast_1d(a))[:,
:0]`). Both report OWNDATA false; code that reads their raw buffers must use the strides. Gates: the layout-parity
oracle's argwhere / flatnonzero families, the string oracle (no layout excuse) and `Indexing/IndexSearchLayout.Test.cs`.

## Axis `argmax` / `argmin`

`Backends/Default/Math/Reduction/Default.Reduction.ArgAxis.Fast.cs`, `TryExecuteAxisArgFast`, hooked into
`ExecuteAxisArgReduction` (one hook serves both). The non-axis dims coalesce, and the walk is picked from the strides:
- Zero: a broadcast axis (every stride 0; nothing is read).
- Rows: the axis contiguous → the flat SIMD row kernel per output (inline under 32 elements).
- Slab: a non-axis run at least as tight → up to 1024 lanes folded together row by row, the running best in L1 scratch,
  a `Vector256` compare per row for a ±1 run (-1 flipped), an overlapping final vector instead of a scalar tail, the
  index written only for improved lanes.
- AxisWalk: the axis is the tightest non-contiguous stride.

Short rows and narrow slabs have loops of their own (`Default.Reduction.ArgAxis.Rows.cs`): the class of a sample is the argmax
of ten scores, and a call per row costs 30 ns before anything is compared.
- Rows of at most 128 elements of 4 bytes (64 of 8 bytes) with AVX2: eight (four) rows are transposed a square at a time and
  folded column by column, `IArgRule.BetterMask` choosing the winner and its index. A row shorter than a square is filled up
  with its first element, which is never better than itself. 1M float32 in rows of ten: 0.8 ms and not 3.9.
- A slab whose rows have less than 64 bytes: as many rows as make 2 KB (512 elements at most) are folded as one row, then each
  column's lanes are compared, equal values going to the smaller index.
- Neither has a fallback: the rule leaves nothing to the order. Hooks (thread-static): `DisableArgRowsSideBySide`,
  `ArgRowsSideBySideRuns`. Gate: `Math/ArgMaxOverShortRowsTests.cs`.

Float16 has a separate shared row kernel in `DirectILKernelGenerator.Reduction.Arg.cs`.
`HalfArgExtreme` handles the contiguous flat arg reductions and `ArgReductionAxisHalf`'s rows.
On AVX2, a unit-stride row of at least 16 elements checks its leading vector for NaNs, then takes
the first winning block of up to 4096 elements using `HalfMinMaxBitsCore`. That kernel preserves the
first NaN's payload and the first zero's sign. A raw ushort search finds the first match in that
block. Compare block winners numerically so the two zero signs tie across blocks. Short and strided
rows compare `HalfKeyScalar(bits) + (bits >> 15)` after flipping the sign for argmin. The added sign
bit gives both zeros the same key. Flat non-C views use the same order keys on short runs.
See `HalfArgMathTests` and `HalfArgMathOracleTests`.

For flat non-C inputs, `Default.Reduction.ArgFlat.cs` walks logical C order from the view offset.
Coalesce axes only when both addresses and logical indices chain. Skip repeated stride-zero
axes while retaining their lengths in the logical strides. `AxisArgCursor` tracks both positions.
Unit-stride runs can use the existing dense row kernels. Long vectorizable strided runs use
at most 16 KiB of stack scratch per call. Short runs share one scalar winner. Keep strict
improvements across runs and tiles, including the first NaN and signed-zero ties.
Ranks above 64 use the original paths. Decimal keeps NDIter for inputs of at least 512
elements without repeated broadcast axes.

- Nonzero-stride int64 and uint64 vectors use `FoldInt64Vector`. AVX2 compares groups of 16
  from length 18. The first and last sample stay outside the vector loop. For stride ±2,
  unpack the even lanes of two loads, keeping all gap reads inside the view's endpoints.
  For larger strides load just the four selected samples. A group with a possible improvement
  is checked in logical order. When the last element beats the first, use one integer below
  it for max or above it for min as the initial bound, so the first earlier tie still wins.
  Short vectors and hosts without AVX2 use the scalar stride fold.
- On AVX2, two-dimensional integer views with two surviving runs and up to 1,024 columns
  can use a bound from the four corners. Keep it one integer short of a better corner
  so an earlier tie can still win. For at least eight rows and inner stride ±1, ±2 or ±3,
  scan two or three values directly or screen the physical row with packed comparisons.
  Advance by a multiple of the step and mask gaps. Align the final mask to the
  last lane of each end load, including overlapping half-width loads. For step
  three on 64-bit integers, pack four selected elements with `LoadArg64Lanes`. For unit
  outer stride and at least two vectors of rows, screen across adjacent rows instead.
  Resolve hits in logical C order. Char shares uint16. Boolean keeps its truth-byte rule.
  For uint32 argmin with forward unit inner stride, at least 32 columns and a bound of
  one, only zero can improve it. `FindZeroInUInt32Rows` screens each row with unsigned
  vector minima and searches only the first row containing zero. For int8 argmin on the
  column path with at least four columns, each minimum lane describes one row.
  `FoldInt8MinBlocks` processes rows with possible improvements in logical order,
  starting with high lanes for negative outer strides. If a lane reaches −128, only
  the first such row can win. Two and three columns keep the original mask loop.
  For flat int32 argmax on this column path, `FoldInt32MaxColumns` handles 16 or
  more columns. Each signed maximum lane tracks one logical row. Visit improving
  lanes in ascending address order for positive row stride and descending order
  for negative stride. Strict comparisons preserve the first row on ties, even
  across an overlapping tail. Only the winning row is revisited to locate its
  first matching column. An early INT_MAX in the first eight values wins immediately.
- Complex runs shorter than 64 use `FoldComplexPairs` when Vector256 is accelerated.
  Reject a pair only with ordered comparisons. Either both real parts strictly lose with
  ordered imaginary parts or neither component improves on the winner. Check remaining
  candidates in C order, including odd tails. Long runs check for a constant row before
  calling the shared dense scan.

See `FlatArgViewTests`, `FlatArgViewOracleTests` and the thread-local
`DisableFlatArgView` / `FlatArgViewRuns` hooks.

NumPy's rule in logical axis order: the first occurrence (-0 == +0), the first NaN wins argmax AND argmin, integers
strict, bool the first True/False (0 when none; bool slabs stop once every lane is decided).
`TryExecuteAxisArgFast` accepts bool, integers, Char (as u16), f32 and f64 up to rank 64.
The separate Half path uses neither of its thread-static hooks (`DefaultEngine.DisableFastAxisArg` /
`FastAxisArgRuns`).
- AVX2 `ArgBlockExtreme` in `DirectILKernelGenerator.Reduction.Arg.cs` handles dense flat inputs and
  contiguous rows from 512 elements for 8/16-bit integers, 4,096 for 32-bit integers and float32/64,
  and 16,384 for 64-bit integers. Four vector accumulators find the winning block. Check for NaNs
  before native min/max, then locate the first matching lane in the first winning block.
  Shorter 64-bit integer rows keep NumPy's single-pass `ArgMaxInt64Tournament` / `ArgMinInt64Tournament`.
- Contiguous complex flat and axis reductions share `ArgReduceAxisComplex`. Only skip four values
  when every real part strictly loses and the imaginary parts contain no NaN. For Decimal,
  `TryDecimalArg` verifies equal sign, scale and upper digits while reducing low words, falling
  back to the ordinary decimal comparison on a mismatch. See `DenseArgMathTests`.
- An out-of-range axis is NumPy's AxisError (`np.argmax(a2d, -3)`; a 0-d input is raveled first, `PyArray_CheckAxis`:
  `axis-arguments.md`). `out=` is `TensorEngine.ReduceArgMax` / `ReduceArgMin`'s contract (`Default.ArgOut.cs`: the out's
  shape, its safe cast to intp, then the unsafe copy; a text operand's out is checked before its comparison).
- Gate: `Backends/Kernels/AxisArgFastPathTests.cs`.

## `np.searchsorted`

NumPy 2.5's batched bisection: all keys share an interval length, halved once a pass, and each has its base. An unsorted haystack is answered
by the pivots the keys meet, so the schedule is part of the behaviour. Two kernels (`Backends/Default/Sorting/Default.SearchSorted.cs`):
- `Backends/Kernels/SortedSearch.cs`: float32, float64, int32 and int64 over a dense haystack without a sorter, 16 keys and more, AVX2. Blocks of 512
  keys go through their passes together, eight (four) in a vector: 7 ns a key in 1,000 elements, was 30. NaN is the largest: `less(pivot, key)` is
  not `pivot >= key` unless the pivot is NaN. Hooks: `Disabled`, `Runs`. Gate: `Backends/Kernels/SortedSearchTests.cs`.
- `DirectILKernelGenerator.Search.cs`: every other dtype, a stepped haystack and a sorter (whose entries are range-checked as the search reaches
  them), one key after another; it gets 1,024 keys at a time, because a pass goes over all it has.

## `partition`, `argpartition`, `lexsort`, `nanargmax`, `nanargmin`, `sort_complex`

Compositions and wrappers over introselect (`Utilities/QuickSelect.cs`, the median/percentile primitive), the stable
radix argsort (`AxisSort`) and the engine's `ArgMax`/`ArgMin`. Gates: `Sorting/np.{partition,lexsort,nanargmax,
sort_complex}.Test.cs` and the `sort`/`nanreduce` tiers. Sources:
`Sorting_Searching_Counting/np.{partition,argpartition,lexsort,nanargmax,sort_complex}.cs` (the facades),
`Backends/Default/Sorting/Default.NanArgMax.cs` (`TensorEngine.NanArgMax` / `NanArgMin`: the axis check, the text route,
`_replace_nan` and the arg reduction) and `Default.{Sort,LexSort}.cs`.
- `partition(a, kth, axis=-1, kind='introselect', order=null)` and the in-place `ndarray.partition`: the kth element(s)
  land in their sorted position, the sides unordered. `Backends/Default/Sorting/AxisPartition.cs` drives one introselect
  line kernel per lane. Vectors and matrices use the view offset and byte strides directly. Higher ranks
  use `AxisSort.DriveAllButAxis` (the NDIter IterAllButAxis loop the sorts use).
  - The two selects share `QuickSelect.BlockOffsets.cs`. On Vector256 hardware the scanner compares full
    128-element blocks and expands each byte of comparison bits to offsets in encounter order. Right blocks
    start at the highest address. Keep the scalar crossing rules and original swap order, including ties.
    Boolean compares truth, Char uses uint16, and Half uses a signed magnitude key with equal signed zeros.
    AVX2 complex blocks compare real parts first, then imaginary parts for ties. A NaN in either component
    of the pivot or block sends the whole block to the scalar CDOUBLE_LT comparison.
  - A contiguous value line is its own work buffer. Float lines have a vector NaN check. Only a single-kth
    line containing NaNs needs the temporary NaN tail. Decimal lines of at least 256 elements try exact
    billionths keys using `AxisSort.TryDecimalKeys`. Each coefficient must fit uint32 and each scale must be
    at most nine. Values carry coefficient and flags alongside the keys so changing order preserves scale
    and signed zeros. A failed conversion leaves the input intact for the Decimal comparison path.
  - Validation in NumPy's order with its texts: kind (`select kind must be 'introselect' (got '…')`) → order (`Cannot
    specify order when the array has no fields.`) → axis → writeable (`partition array is read-only`) → kth
    (`kth(=N) out of bounds (M)` with the post-wrap value; bounds are skipped for size-0 arrays; the kth list is sorted so
    partitions compose, and multi-kth segments confine each introselect).
  - SEVERAL kth run NumPy's `introselect_` statement for statement (`Utilities/QuickSelect.Introselect.cs`, QB43), as
    NumPy does on every host: the 50-deep pivot stack, dumb_select, the inexact last-maximum pass, median-of-3 /
    median-of-medians-5, the Hoare scan with `low = ll`, the two-element finish; no insertion or heap sort. One generic
    body serves the value and index paths (`ValueColumn` / `IndexColumn`) under NumPy's `Tag::less` (`RawLess`;
    `NaNLess`, DOUBLE_LT / FLOAT_LT / HALF_LT, for a float line holding NaN, partitioned in place with the NaNs taking
    part in the swaps; `CDoubleLess` for complex). Long windows keep the block partition, whose stops and pairing are
    Hoare's, with Hoare's own loop finishing the crossing. So equal values (±0, the argpartition index of a tie, which
    NaN ends a line) land where NumPy puts them; gate `Sorting/np.partition.IntroselectTies.Test.cs`.
  - A SINGLE kth uses `QuickSelect.SingleKth.cs`. Order within each side is unspecified, including the position
    chosen for tied indices. NumPy uses x86-simd-sort for many 32- and 64-bit types and can sort a short line whole.
    NumSharp's `QuickSelect.Packed.cs` narrows eligible long lines on AVX2, using eight lanes except for 64-bit
    keys without AVX-512. The selector verifies any ordered runs before accepting them. Short lines, outer ranks,
    signed-zero ties and lines longer than int.MaxValue retain the block or edge selector. The single-kth floating
    loops keep NaN payloads in encounter order at the tail. Complex keeps CDOUBLE_LT ordering, including (1, NaN)
    before (NaN, 1). See `PartitionPackedTests`, `PartitionRankOracleTests` and [partition-journey5.md](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/partition-journey5.md).
  - An empty `int[]` kth is NumPy's `np.array([], intp)`: a valid no-op copy (Python's bare `[]` is float64 → TypeError;
    a typed array carries no such ambiguity). The result uses NumPy's `copy(order='K')`, preserving F order for an
    F input. A null axis flattens in C order.
  - The NDArray-kth overload (NumPy's array form, on np.partition/np.argpartition and the ndarray methods) makes NumPy's
    kth-dtype rejections reachable: a bool kth `Booleans unacceptable as partition index`, a non-integer (Decimal
    included) `Partition index must be integer` (TypeError), more than 1-D `object too deep for desired array`, with
    NumPy's staging: kind → order → too-deep (before the axis: `partition(a, [[1]], axis=9)` reports too-deep) → axis →
    bool/integer dtype → wrap/bounds. Integer kth values cast to intp MODULARLY (uint64 2^63 wraps negative and its
    bounds error reports the wrapped value; 2^64−1 wraps to a legal −1); Char rides the integer route; 0-d and any layout
    are accepted.
- `argpartition` uses the same driver and returns int64 indices. The source is only read (broadcast views are legal).
  Gather input lines directly from their strides. A contiguous output line is the working index column.
  `QuickSelect.FillIota` or the Decimal key conversion initializes it. For one float rank with NaNs, compaction
  writes indices at both ends and reverses the NaN tail. A strided output scatters from a scratch column. Built on
  the index-tracking QuickSelect overloads (`PartitionAtMany(T*, long*, …)`: values and their original indices swap in
  lockstep, the `RadixSort.ArgSortU32/U64` pattern). A 0-d input ravels to `(1,)` FIRST (NumPy's arg-side
  `PyArray_CheckAxis`: axis/kth errors then report dimension/size 1, the result is `[0]`), while `np.partition(0-d)`
  raises AxisError. With one kth, float NaN indices go to the tail in encounter order (argsort's policy); with several,
  where NumPy's swaps put them. The tier pins the DERIVED kth values (`take(partition(a, ks), ks)` / the take_along_axis
  gather at ks): a single kth's arrangement between anchors is host-specific in NumPy (x86-simd-sort), so the two-sided
  ≤/≥ invariant is unit-test-pinned there; several kth are pinned byte for byte by the QB43 tie gate.
- The edge selection (`Utilities/QuickSelect.EdgeSelect.cs`, called first by the contiguous-line kernels of both
  functions): a single kth with m ≤ 64 positions on its side (the top-k idiom `argpartition(x, -k)`, or a kth near 0) of
  a contiguous line of at least max(256, 32·m, m²) elements, for the ten dtypes with `Vector<T>` lanes. One read keeps
  the m best sorted and rejects whole vectors against the worst kept; argpartition then writes every other index
  ascending (a vector iota with holes) and the kept ones from kth outwards, partition moves only the kept values that
  were outside the kth's block. Among equal values it keeps the lower index. It declines, leaving the line untouched for
  the quickselect: any NaN (the compaction's tail policy), more than m·(log2 n + 8) admissions (a line sorted the wrong
  way for its side), and the lines NumPy's own linear shortcuts serve with NumPy's tie choice (kth < 3, a float
  kth = n − 1). `NS_EDGE_SELECT_MAX` (0..64; 0 turns it off) is read once. 51,200 float32, kth = n − 5: argpartition
  206 → 23 µs (NumPy 91–96), partition 170 → 17 µs. Gate: `Sorting/np.partition.EdgeSelect.Test.cs`.
- `lexsort(keys, axis=-1)` (`TensorEngine.LexSort`): an indirect stable sort, the LAST key primary, reproducing
  `PyArray_LexSort` pass for pass:
  successive stable argsorts first → last key, each re-sorting the running permutation through `take_along_axis`
  (identical indices to NumPy's mergesort passes, ties included, because the radix argsort is stable). Errors: `need
  sequence of keys with len > 0 in lexsort` (TypeError), `all keys need to be the same shape` (ValueError); 0-d keys let
  axis 0/-1 slip (NumPy's back-compat), and size ≤ 1 returns a 0-filled int64 array. The single-NDArray overload reads
  the first axis as the key list (a 1-D input degenerates to N scalar keys → the 0-d `0`, as in NumPy).
- `nanargmax`/`nanargmin(a, axis=null, out=null, keepdims=false)`: NumPy's `_replace_nan(∓inf)` plus the all-NaN-slice
  guard (`ValueError("All-NaN slice encountered")`), then `argmax`/`argmin`; int/bool/char/decimal pass through (NumPy's
  `mask=None` branch). The flat form returns `long`; the `int?`-axis overload returns the int64 NDArray and handles
  `keepdims` with `axis=null` (shape `(1,)*ndim`).
  - `out=` follows NumPy's argmax contract: any bool/int dtype safe-castable to intp is accepted (bool through uint32;
    uint64 and floats raise `Cannot cast array data from dtype('…') to dtype('int64') according to the rule 'safe'`),
    the shape must EQUAL the keepdims-adjusted result (`output array does not match result of np.argmax.`; nanargmin's
    text says "argmin"), the int64 indices cast UNSAFELY into it (an int8 out wraps index 200 to −56, a bool out reads
    index ≠ 0), the same instance returns, a strided out writes through its base, and the all-NaN guard fires before out
    is touched. The third positional is `out` (NumPy's order), so pass `keepdims:` by name (the implicit bool → NDArray
    conversion would otherwise bind a positional bool to `out`).
  - Axis validation runs first for every dtype path, with NumPy's rule that a 0-d array accepts axis 0/-1. NumPy's
    NaN+Inf tie caveats fall out of the composition identically.
- In the flat `argmax`/`argmin` fallback, Decimal uses `ExecuteReducing` (`DecimalArg{Max,Min}Kernel`,
  since the IL arg kernel's `Bgt`/`Blt` cannot compare a 16-byte struct). Char uses a zero-copy uint16 reinterpretation.
  The strided/scalar IL step compares floats with ORDERED `Bgt`/`Blt` (the unordered `_Un` branches also fire when
  the ACCUMULATOR holds NaN, so every later finite value would steal the index). The reduce tier generates the flat
  `axis=None` argmax/argmin cells (keepdims=False flat cells replay through `NDArray.Scalar(np.argmax(a))`), and the
  decimal oracle has flat argmax cases.
- `sort_complex(a)`: copy and sort along the LAST axis in the input's own dtype (an int64 past 2^53 orders by its exact
  value), then up-cast. NumSharp's single complex type absorbs NumPy's complex64 cells (int8/16, uint8/16 inputs: the
  values are identical, the width differs; those four dtypes are unit-test-pinned and left out of the tier). A 0-d input
  raises `ndarray.sort()`'s `axis -1 is out of bounds for array of dimension 0`, as NumPy leaks it.
