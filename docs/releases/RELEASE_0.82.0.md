# NumSharp 0.82.0

This release makes NumSharp's default engine faster where it trailed NumPy: math functions, float16, reductions, casts, comparisons, array creation, sorting, partitioning, matrix-vector products and the FFT, each change measured against NumPy 2.5.4 on Windows and Linux with every result's bytes kept.
An NDArray now also casts straight into C# arrays, lists, spans and arrays of views.

### 🧭 Overview
- NumPy 2.x API coverage around 96.2%, everything except datetime, complex64 and other exotic dtypes is fully supported, with byte-to-byte equality and compatibility to NumPy.
  - Casts out of an NDArray - `(double[])a`, `(int[][])a`, `(float[,])a`, `(List<List<double>>)a`, `(Span<float>)a` and `(NDArray[])a`, with numbers converted as `astype` converts them and text kept as text.
- **A faster default engine** - on Linux the exponential, logarithm and hyperbolic groups now beat NumPy (x1.14-x1.32, they were x0.41-x0.49) and float16's transcendental functions went from x0.02-x0.05 to x1.1-x3.1; the largest single gaps found on the way closed (strided integer sums x0.014 to x1.53, flat `argmax` of a view x0.014 to x1.54, `ones` x0.37 to x1.64), and at the last survey of 52 operation groups none trailed NumPy on Windows, while 14 did on Linux, three of which have passed it since.
- **New documentation** - the Articles section with the whole NumSharp series (eight articles), Karpathy's microGPT side by side with its C# twin, the new home page and a Casts and conversions page.
- **13 NumPy-parity, memory-safety and tooling fixes**, **23 measured speedups** and **4 breaking changes**, across the release's 292 commits.
- **1,122,308 NumPy 2.5.4 oracle test cases** (0.81.0: 1,122,248) and 21,618 test methods (0.81.0: 21,115).

## Detailed Breakdown
<details>
  <summary>Show All</summary>

### 📊 Dashboards & Docs

- **[Supported Features Dashboard](https://scisharp.github.io/NumSharp/docs/coverage-support-dashboard.html)** - headline 96.2% (538 / 559 in NumPy 2.5.4's catalog), 368 with NumPy's exact signature and 539 oracle-verified, as in 0.81.0; the whole NumPy API at 70.3% (2,747 of 3,908).
- **[Tests & Oracle Dashboard](https://scisharp.github.io/NumSharp/docs/tests-oracle-dashboard.html)** - 1,122,308 committed NumPy 2.5.4 oracle test cases over 1,455 operations (0.81.0: 1,122,248), and 21,618 test declarations (0.81.0: 21,115).
- **[Benchmark Dashboard](https://scisharp.github.io/NumSharp/docs/benchmarks-dashboard.html)** - benchmark evidence for 441 of 520 benchmarkable APIs, as in 0.81.0.
- **[Documentation site](https://scisharp.github.io/NumSharp/)** - new pages and sections:
  - [Home page](https://scisharp.github.io/NumSharp/) - "Write NumPy in C#." over a NumPy / C# editor whose Pick / Crazier picker steps through real programs by topic, each pair printing the same bytes under NumPy and NumSharp, then the interactive integrations picture and a documentation map.
  - [Articles](https://scisharp.github.io/NumSharp/docs/articles/index.html) - the NumSharp series on Medium in full: The Beginner's Guide to NumSharp, Logistic Regression from Scratch, Sum Axis Intuition, PCA and SVD Explained, Turn Your Conditional Loops to NumSharp Vectors, A Neural Network in Plain NumSharp, Word2vec from Scratch and NumSharp Illustrated.
  - [microGPT](https://scisharp.github.io/NumSharp/docs/microgpt.html) - Karpathy's microgpt.py and its C# twin row by row; `dotnet run microgpt.cs` prints his output byte for byte, in 8 s against his 126 s.
  - [Casts and conversions](https://scisharp.github.io/NumSharp/docs/fundamentals/casts-and-conversions.html) - every way into and out of an NDArray, which ones view and which copy, each example run as a test.

### 🧩 ndarray surface
- Explicit casts out of an `NDArray` - one cast per C# target, numbers converted as `astype` converts them, text kept as text, the rank checked before any element is read.
  - `(T[])nd`, `(T[][])nd` ... `(T[][][][][][])nd` and `(T[,])nd` ... `(T[,,,,,])nd` - C# arrays of the 15 dtypes and `string`, rank for rank; `(object[])nd` is `tolist()`.
  - `(List<T>)nd` nested to depth 6, and `(List<object>)nd` as `tolist()`.
  - `(Span<T>)nd`, `(ReadOnlySpan<T>)nd`, `(Memory<T>)nd`, `(ReadOnlyMemory<T>)nd` - views of the buffer in the array's own dtype when it is C-contiguous and holds at most `int.MaxValue` elements; the writable ones refuse a read-only array.
  - `(NDArray[])nd` ... `(NDArray[][][][][][])nd` and `(NDArray[,])nd` ... `(NDArray[,,,,,])nd` - views split off by nested `np.unstack` (NumPy's `list(arr)`), read-only when the array is read-only or broadcast.
  - Text - `(char[])` reads one-character text, `(byte[][])` gives each element's bytes one level deeper, and `(string[])` prints numbers as `astype(str)` does and a decimal as its exact text.
  - Every copying cast writes each element once, straight into its result, and `np.asarray(T[])` is a pinned view of the C# array.

### ⚡ Performance
*Ratios are NumPy ÷ NumSharp - higher is better (`x2` = twice NumPy's speed); `xLOW->xHIGH` spans the worst→best measured cell of the cases a change targets. Cells are Linux (Xeon Platinum 8269CY, .NET 10) unless marked Windows (i9-13900K, .NET 10), and every change keeps its results byte for byte.*
- `x0.91->x1.54` - `np.exp`, `np.exp2`, `np.expm1`, `np.log`, `np.log2`, `np.log10`, `np.log1p`, `np.sinh`, `np.cosh` and `np.tanh` run vectorized real loops checked against the host's math library, exact integer lookups and reused outputs: member scores over the benchmark's original cases go from x0.91 (`expm1`) to x1.54 (`log1p`), so the three groups score x1.14-x1.32 (they were x0.41-x0.49; Windows x2.9-x4.0), while NumSharp wins about half of the individual Linux cases (12 of 25, 17 of 34, 14 of 26) and large float64 calls still trail there.
- `x0.32->x3.89` - dense float64 `np.arctan2` and `np.arcsin` run AVX2 kernels that hand uncertain roundings back to the scalar routine: at 10M Windows x3.89 / x1.57 (they were x1.01 / x0.99) and Linux x0.42 / x0.32 (they were x0.15 / x0.16).
- `x1.00->x41.8` - float16 math across 39 names (scores over 1K, 100K and 10M; the 2026-12-06 benchmark had the transcendental ones at x0.02-x0.05): exact lookup tables for `exp`, `exp2`, `expm1`, `log`, `log2`, `log10`, `log1p`, the trigonometric, inverse, hyperbolic and inverse hyperbolic functions and `cbrt` (x1.11-x3.11, the first call in a process builds its table), SIMD `sqrt`, `square`, `degrees` and `radians` (x11.6-x13.4), bit-pattern `argmax` / `argmin` (x40.1 / x41.8), and `abs` / `absolute` at parity (x1.01 / x1.00).
- `x0.66->x25.2` - math functions of Boolean, integer and Char inputs read exact tables while the values stay in a small domain: int32 `arcsin`, `arccos` and `expm1` at 100K x5.7-x6.1 (they were x0.20-x0.30), a stepped int32 view through `sin` x25.2 and `log10` x13.0, int32 `cbrt` at 10M x0.94 (Windows x8.65) and 16-bit `log2` still x0.66; full-range integers keep the computed loop.
- `x0.52->x11.0` - `np.angle` and `np.sign` vectorized: float32 `angle` x11.0 at 100K and x3.71 at 10M, float64 `sign` x1.59 and x0.54 (both were x0.14 at 100K), int64 `sign` at 10M x0.52.
- `x0.71->x7.22` - `np.sum` / `np.prod` of strided Boolean and integer views feed rows to the one-dimensional kernels: a 316 x 90 uint64 column slice sums in 9.15 µs against NumPy's 13.99 µs (x1.53, it was x0.014), medians x1.22-x3.68 across ten dtypes and three sizes, all 120 column-slice cases ahead of NumPy; a two-column uint64 product still trails (x0.71).
- `x0.33->x11.8` - numeric value sorts specialized by value range, axis and key width: at 1M float16 x11.8, complex128 x1.49, int64 x1.33, int32 x0.86 and float32 / float64 x0.52 / x0.59 (x0.39 / x0.33 at 10M); 8- and 16-bit and Boolean inputs sort by counting (x18-x120), and the integer gains shrink on full-range values.
- `x0.20->x25.5` - `np.partition`, `np.argpartition` and both `ndarray` methods scan ordered blocks and write indices directly (2.43x faster than before by median; NumPy matched or beaten in 138 of 224 single-position and all 56 three-position cases) and partition an identical broadcast line once (an int32 row x25.5); NumPy still leads 5x on 100K int32 value partitions (x0.20).
- `x0.70->x31` - flat `np.argmax` / `np.argmin` of noncontiguous views walk C-order runs instead of rescanning blocks: x1.40 over 1,496 views (Windows x2.02), an offset int32 view x1.54 (it was x0.014); NumPy still leads on some narrow rows, a Fortran-order int8 view the most (x0.70).
- `x0.82->x76` (Windows) - `np.argmax` / `np.argmin` across dtypes fold independent SIMD groups and find the first winning lane in one block: uint8 / int16 flat x76 / x60, float64 flat x1.31, complex128 along an axis x1.08, float32 along an axis unchanged at x0.82.
- `x0.39->x62.6` (Windows) - the `np.unique` family reuses its private sorted values and indices across numeric dtypes, with 24 MiB less managed memory per 1M float64 call: float64 at 1M `unique` x1.14, `unique_inverse` x2.09, `unique_all` x3.54, small integer types up to x62.6; NumPy still leads in 23 of 111 cells, a reversed float64 `unique_values` of 32,769 the most (x0.39; Linux float64 `unique_values` at 1M x0.61).
- `x0.96->x163` (Windows) - `np.repeat` with a scalar count duplicates chunks with SIMD straight into fresh storage: two copies of 1M elements run from x8.1 (complex128) to x94.6 (bool) (they were x1.8-x7.3), counts of three and more 8.9x faster by median; a transposed uint8 of 65,536 sits at x0.96.
- `x0.93->x2.08` - `np.ones`, `np.full` and their `_like` forms convert the scalar once and fill in storage order: 10M float32 x1.63-x1.66 (they were x0.37), a fill followed by a sum x1.22; 64 MiB or more of zeros takes zeroed pages (`full(0)` returns in 9 µs and the first read pays), and repeated same-size fills reuse the previous result's buffer once it is released (up to 256 MiB; `NUMSHARP_FILL_CACHE_MB` lowers or disables it).
- `x0.42->x11.5` - `np.empty` / `np.empty_like` no longer force a blocking collection per large call: at 10M x0.80-x11.5 (bool went from 208 µs to 0.93 µs, it was x0.004), while 1K and 100K calls stay at x0.42-x0.72.
- `x0.62->x46` - `np.eye` allocates its final layout directly and square `np.tri` writes each row in place: at 3162 x 3162 `tri` x1.89-x46 (float16 the highest) with no pool-triggered collection (there were 432), F-order `eye` x0.62-x2.11 and float32 `eye` 5.5x faster on a released buffer; a first `eye` with an empty pool and a float32 `tri` followed by a sum are about 10% slower than before.
- `x0.63->x500` (Windows) - `np.isclose`, `np.allclose` and `np.array_equal(equal_nan=True)` fuse into one scan for every real and complex dtype, view, broadcast, mixed pair and scalar: float64 at 1M x25.8 / x26.8 (they were x1.65), complex128 x8.9-x43, `array_equal` x4.95, float16 pairs up to x500; a float64 array against a broadcast float16 row of 16,384 still trails (x0.63).
- `x0.45->x24` (Windows) - `np.isnan`, `np.isinf` and `np.isfinite` fill a constant mask for integer inputs (int32 at 1M x22.8-x24.0, they were x2.4-x2.6) and vectorize float16, float32, float64, complex128 and Decimal inputs (fresh masks x1.76-x14.0); writing into a supplied Boolean `out=` of float32 / float64 stays at x0.45-x1.08.
- `x1.77->x11.4` (Windows) - float16 `np.cumsum` / `np.cumprod` round each prefix once with NumPy's bits and vectorize independent axis positions: flat 1M x2.46 / x2.15 (they were x0.59 / x0.53), along axis 0 x8.85 / x11.4, a 16,384-element `cumsum` x1.77.
- `x2.64->x56` (Windows) - Boolean to float16 casts vectorized: 1M contiguous values x41.7 (it was x0.31), a C-order copy of a transpose x2.64.
- `x1.6->x2,912` (Windows) - a broadcast input is read once per distinct row or value: integer and Boolean `sum` / `prod` of a broadcast row compute one row and fill the result (1024 x 1024 int32 `sum` x325, it was x0.19), casts, `np.copy` and `astype` of a row repeated 64 or more times fill in memory order (x1.6-x55; shorter repeats keep the old route at x0.30-x0.70), and unary math evaluates a repeated row or value once per block (x9.3-x190).
- `x0.50->x0.94` - matrix-vector products read F-order and transposed matrices directly and take one dot per row for Boolean, integer, float16, Decimal and complex inputs: F-order float32 `matvec` x0.70 (it was x0.06), transposed float32 `vecmat` x0.50 (it was x0.10), and the tensor-products group x0.94 (it was x0.66; Windows x1.15).
- `x0.43->x1.17` - `np.fft` passes with a factor of 4 (316-point axes) compute their four sums together with AVX, real samples pack into the work buffer in one pass and identical lanes transform once: 316 x 316 `fft2`, `ifft2`, `rfft2` and `irfft2` x1.09-x1.17 (they were x0.36-x0.40; Windows x2.5-x2.7), while 1000 x 1000 still trails at x0.43-x0.48.
- `x2.05->x2.70` - `np.arange` fills modular and floating ranges with SIMD: float64 at 10M x2.05 (it was x0.39) and Windows x2.70; `np.fft.fftfreq` / `rfftfreq` write both ranges straight into their result.

### 🎯 Parity & Fixes
- `np.evaluate` - twelve bugs found by a 64,000-tree differential review are fixed, each asserted with NumPy 2.5.4's answer.
  - A 0-d operand bound before an array no longer garbles a cast result (`np.evaluate(k * x, dtype: float32)` read the cast bytes as the array's own: `[3e-45, 6e-45, ...]`).
  - Generic method instantiations and delegates compiled from expression trees get their own `Call` kernels and signatures (`Call(F<long>)` ran `F<int>`'s kernel; a compiled lambda was refused).
  - `Input(i)` beside embedded arrays without an operand list is refused (it read the i-th embedded array).
  - `Average` takes its axis in the broadcast rank and computes beside an unread 0-d operand (it raised "SIMD width 1024 not supported").
  - `Min` / `Max` along an empty axis raise NumPy's `ValueError` and `Mean` is NaN (they returned the fold's seed).
  - Axis and flat reductions check the shape of `out=` with NumPy's reduction texts and honour `casting=` (a (2, 4) `out` received four sums twice).
  - Nodes with no NumPy loop raise `TypeError`, and `np.real` / `np.imag` of a literal stay weak (`np.real(7) + uint8` is uint8).
- Text to decimal parses the exact decimal on every route (`astype`, `np.array(texts, decimal)`, element stores, the `(decimal)` cast of a text scalar): "0.3" is 0.3 (it was 0.2999999999999999888977697537), "1.50" keeps its scale and `decimal.MaxValue`'s text parses (it raised `OverflowException`).
- A disposed array refuses every conversion out of it - the new casts, `(Array)`, `(string)` and the implicit `NDArray<T>` to `ArraySlice<T>`, `NDArray` to `NDMaskedArray` and to `NDExpr` - with `ObjectDisposedException` (they read whatever array reused the buffer); the scalar casts stay unchecked for speed.
- Machines without AVX or SIMD - float sums and means keep NumPy's pairwise tree (`np.nansum` of a long run of 1e20, 1, -1e20, ... is NumPy's 306), integer sums and products along an axis wrap at the integer's width (they accumulated in double, saturating on overflow and losing bits past 2^53), shifts and the polynomial helpers run their scalar loops, and `np.square` of a complex NaN keeps NumPy's sign and payload; the oracle passes with AVX-512 off, 512-bit vectors preferred, AVX off and hardware intrinsics off.
- float16 `np.log` of a negative number or -inf (and of the int8 inputs that promote to float16) is NumPy's NaN `0xfe00` on Linux .NET 8, where `Half.Log` returned `0x7e00`.
- `np.tri` with a text dtype spells NumPy's `True` / `False` at the requested width (the dtype was reduced to its storage type).
- `np.isnan`, `np.isinf` and `np.isfinite` of an integer array with length-1 axes give the fresh result NumPy's C strides (an F-allocated (2, 1, 1) input passed its singleton strides on).

### 🧰 Testing & Tooling
- 44 known gaps are pinned as `[OpenBugs]` reproductions, each expected value printed by NumPy 2.5.4 first: 23 problems reported in past sessions and never pinned (16 library, 7 analyzer and build), 21 from the `np.evaluate` review (12 fixed in this release), and 2 NDW012 analyzer gaps.
- Every speed change ships with its evidence under `docs/plans` - paired timings against NumPy 2.5.4 on Windows and Linux, .NET 8 and 10, CSVs and oracle verdicts - and a SIMD audit of 8,547 public overloads and 60,065 cases per target runs the oracle in five Linux CPU modes (stock, AVX-512 off, 512-bit preferred, AVX off, scalar) and three Windows ones.

### 💥 Breaking Changes
- Text to decimal parses the exact decimal: `astype(decimal)` of "0.3" is 0.3 (it was 0.2999999999999999888977697537), "1.50" keeps its scale and `decimal.MaxValue`'s text parses instead of raising `OverflowException`.
- A disposed array's `(Array)` and `(string)` casts and its implicit `ArraySlice<T>`, `NDMaskedArray` and `NDExpr` conversions raise `ObjectDisposedException` (they read whatever array reused the buffer): convert before `Dispose()`, or keep a view, which holds its own reference; `ArraySlice<T>` of a null `NDArray<T>` is the empty slice (it threw `NullReferenceException`).
- `np.evaluate` nodes with no NumPy loop - the bitwise operations and `invert` of floats, `fabs` / `spacing` / `signbit` / `isposinf` / `isneginf` of complex, `bitwise_count` of floats - raise `TypeError` (they raised `NotSupportedException`), and `floor` / `ceil` / `trunc` / `floor_divide` / `remainder` of complex are refused while typing with NumPy's text.
- `(object[,])nd` no longer compiles (CS0457: the new `string[,]` and `NDArray[,]` casts both convert to it): cast a text array with `(string[,])nd`.

</details>
