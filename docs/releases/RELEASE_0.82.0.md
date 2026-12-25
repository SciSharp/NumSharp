# NumSharp 0.82.0

This release makes NumSharp's default engine faster from a single broadcast row to a sort of ten million values. In a replay of 1,034 calls, each of the 15 selected operation groups beat NumPy 2.5.4 by geometric mean on Windows and Linux, on both .NET 8 and .NET 10.
An `NDArray` now casts straight into C# arrays, lists, spans and arrays of views. Write a formula with `np.*` calls over an `NDExpr` and `np.evaluate` can compute several results together.

### 🧭 Overview
- **NumPy 2.x API coverage** - 96.2% of the headline catalog (538 / 559). The dashboard counts availability, exact signatures and oracle coverage separately.
- **Casts out of an `NDArray`** - `(double[])a`, `(int[][])a`, `(float[,])a`, `(List<List<double>>)a`, `(Span<float>)a` and `(NDArray[])a`, with numbers converted as `astype` converts them and text kept as text.
- **Formulas in NumPy's spelling** - given `NDExpr x = a`, standardize a whole array with `np.evaluate((x - np.mean(x)) / np.std(x))`. A reduction can stand anywhere in the formula. An expression can return several arrays and share work between them.
- **A faster default engine** - over those 1,034 calls, NumSharp went from x0.98 to x1.79 NumPy's speed on Linux and from x2.04 to x3.37 on Windows (.NET 10). The separate sweep over array views and layouts reached x2.57 and x4.49.
- **Less temporary memory** - `np.unique` over 1,048,576 distinct doubles allocates 688 managed bytes per call (it was 25,182,928). `np.allclose` over two dense arrays of doubles allocates none (it was 9,840).
- **New documentation** - the Articles section with the whole NumSharp series (eight articles), Karpathy's microGPT side by side with its C# twin, the new home page and a Casts and conversions page.
- **37 measured performance comparisons** and **11 breaking changes** across the 464 commits covered since 0.81.0. If you call `NDExpr.Var(x, 1)` or `NDExpr.Std(x, 1)`, read the migration notes below - `1` now names the axis.
- **1,160,489 NumPy 2.5.4 oracle test cases** (0.81.0 had 1,122,248) and **22,332 test methods** (0.81.0 had 21,115).

### 🧩 ndarray surface
- Explicit casts out of an `NDArray` - one cast per C# target, numbers converted as `astype` converts them, text kept as text, the rank checked before any element is read.
  - `(T[])nd`, `(T[][])nd` ... `(T[][][][][][])nd` and `(T[,])nd` ... `(T[,,,,,])nd` - C# arrays of the 15 dtypes and `string`, rank for rank. `(object[])nd` is `tolist()`.
  - `(List<T>)nd` nested to depth 6, and `(List<object>)nd` as `tolist()`.
  - `(Span<T>)nd`, `(ReadOnlySpan<T>)nd`, `(Memory<T>)nd`, `(ReadOnlyMemory<T>)nd` - views of the buffer in the array's own dtype when it is C-contiguous and holds at most `int.MaxValue` elements. The writable ones refuse a read-only array.
  - `(NDArray[])nd` ... `(NDArray[][][][][][])nd` and `(NDArray[,])nd` ... `(NDArray[,,,,,])nd` - views split off by nested `np.unstack` (NumPy's `list(arr)`), read-only when the array is read-only or broadcast.
  - Text - `(char[])` reads one-character text, `(byte[][])` gives each element's bytes one level deeper, and `(string[])` prints numbers as `astype(str)` does and a decimal as its exact text.
  - Each copying cast writes each element once, straight into its result, and `np.asarray(T[])` is a pinned view of the C# array.

## Detailed Breakdown
<details>
  <summary>Show All</summary>

### 📊 Dashboards & Docs

- **[Supported Features Dashboard](https://scisharp.github.io/NumSharp/docs/coverage-support-dashboard.html)** - 538 / 559 headline APIs available (96.2%), 539 with oracle evidence, and 2,747 / 3,908 across the whole catalog (70.3%). The dashboard counts an extra overload as a signature difference. Adding `NDExpr` overloads to 143 previously exact matches brings the exact-signature count from 368 to 225.
- **[Tests & Oracle Dashboard](https://scisharp.github.io/NumSharp/docs/tests-oracle-dashboard.html)** - 1,160,489 committed NumPy 2.5.4 oracle test cases over 1,455 operations and 22,332 test method declarations.
- **[Benchmark Dashboard](https://scisharp.github.io/NumSharp/docs/benchmarks-dashboard.html)** - benchmark evidence for 441 of 520 benchmarkable APIs, as in 0.81.0.
- **[Documentation site](https://scisharp.github.io/NumSharp/)** - new pages and sections.
  - [Home page](https://scisharp.github.io/NumSharp/) - "Write NumPy in C#." over a NumPy / C# editor whose Pick / Crazier picker steps through real programs by topic, each pair printing the same bytes under NumPy and NumSharp, then the interactive integrations picture and a documentation map.
  - [Articles](https://scisharp.github.io/NumSharp/docs/articles/index.html) - the eight articles in the NumSharp series on Medium, including The Beginner's Guide to NumSharp, Logistic Regression from Scratch, Sum Axis Intuition, PCA and SVD Explained, Turn Your Conditional Loops to NumSharp Vectors, A Neural Network in Plain NumSharp, Word2vec from Scratch and NumSharp Illustrated.
  - [microGPT](https://scisharp.github.io/NumSharp/docs/microgpt.html) - Karpathy's microgpt.py and its C# twin row by row. `dotnet run microgpt.cs` prints his output byte for byte, in 8 s against his 126 s.
  - [Casts and conversions](https://scisharp.github.io/NumSharp/docs/fundamentals/casts-and-conversions.html) - every way into and out of an `NDArray`, which ones view and which copy, each example run as a test.
  - [NDIter and fused expressions](https://scisharp.github.io/NumSharp/docs/NDIter.html) - formulas with several outputs, reductions inside a formula, neighbours and running calculations.
  - [NumSharp.Build](https://scisharp.github.io/NumSharp/docs/numsharp-build-compiler.html) - how to spot the part of a formula C# computed before it reached `np.evaluate`.

### ✨ New APIs & Modules
- `np.evaluate` - 265 overloads of `np` and `np.strings` build a formula when an operand is an `NDExpr`. Calls over arrays alone still compute immediately.
  - `np.mean`, `np.std`, `np.var`, `np.average` and the other reductions accept the axes and keywords of their NumPy functions. `x - np.mean(x, axis: 1, keepdims: true)` subtracts each row's own mean.
  - `np.cumsum`, `np.diff`, `np.take`, `np.percentile`, `np.quantile`, `np.trapezoid` and `np.unwrap` can feed the rest of the formula. The elementwise work on either side runs together.
  - `np.evaluate((x - y, x + y))` returns two results. There is a three-result tuple and an `NDExpr[]` form too. All read the inputs as they stood before the call, even when `out=` writes over an input.
  - `NDExpr.Shift(x, 1)` reads the preceding element. `x - NDExpr.Shift(x, 1)` gives first differences without slicing. Supply `fill:` to keep the original length.
  - `NDExpr.Scan(0.9 * NDExpr.Prev + 0.1 * x, init: 0)` computes an exponential moving average. Pass `axis:` to run one recurrence per line.
  - `Compile()` - reuse a formula with different inputs, `out=`, `where=`, `dtype=`, `casting=` and `order=`. `ToString()` prints the corresponding NumPy statement and a compiled handle adds its input dtypes.

### ⚡ Performance
*Ratios are NumPy time ÷ NumSharp time - higher is better (`x2` = twice NumPy's speed). `xLOW->xHIGH` spans the lowest and highest results in the comparison named on that line. Groups use geometric means. A gain over an earlier NumSharp build is marked separately.*
*The default is .NET 10 on Linux (Xeon Platinum 8269CY). Windows uses a Core i9-13900K. The second Linux machine, marked AVX, is a Xeon E5-2690 v2 without AVX2 or FMA. Each comparison uses matched inputs. Individual calls can still trail NumPy even when the group leads.*

- `x1.15->x6.60` - all 15 selected groups on .NET 10, from inverse trigonometry on Linux to the `np.unique` family on Windows. On .NET 8 the same groups together went from x0.94 to x1.70 on Linux and x1.95 to x3.22 on Windows.
- `x2.39->x4.49` - the separate layout sweep ran 19,801 checks per machine and runtime, including C and Fortran order, transposes, offsets, negative and zero strides, read-only arrays and unaligned data. The scores use the timed cases with native NumPy dtypes.
- `x6.03->x8.12` (Windows and AVX, .NET 8 and 10) - the follow-up over 9,188 calls to ten functions went from x5.92 to x7.02 overall. Calls slower than NumPy fell from 740 to 186. A separate replay of 1,037 previously flagged inputs went from x0.76 to x2.04.
- `x1.23->x1.42` - in the 15-group replay, `np.exp`, `np.exp2` and `np.expm1` together score x1.23, logarithms x1.41, hyperbolic functions x1.41 and inverse hyperbolic functions x1.42. The four groups on Windows score x2.76-x4.18.
- `x0.32->x4.66` - `np.arctan2` over 10M float64 pairs takes 126.56 ms on AVX (it was 384.46 ms, NumPy 390.36 ms) and 42.17 ms on Windows (NumPy 196.66 ms). NumPy still leads on the Platinum at 10M for both `np.arctan2` (x0.42) and `np.arcsin` (x0.32).
- `x1.35->x2.47` (AVX) - dense float64 at 1K, 100K and 10M elements runs in vectors even without AVX2 or FMA. The loops check the host's math library and return uncertain lanes to the scalar function.
  - `np.sinh`, `np.cosh`, `np.arcsinh`, `np.arccosh`, `np.arctanh` - x2.11 together (they were x1.01).
  - `np.arcsin`, `np.arccos`, `np.tan` - x1.35 (x1.02), and `np.sin`, `np.cos`, `np.arctan` x1.95 (x1.22).
  - `np.exp`, `np.expm1`, `np.log` - x2.47 (x1.48). `np.exp2`, `np.log2`, `np.log10`, `np.log1p` went from x0.77 to x2.05, with `np.exp2` 7.12 times faster than before.
- `x1.63->x2.09` (AVX) - `np.clip` takes one-element bounds directly, `np.rint` converts integers straight to the result dtype, `np.negative` negates several values at once and `np.conjugate` flips the imaginary sign bits. Over two dense sizes and 13 layouts the four went from x1.19 to x1.81 (Windows x1.71 to x2.96).
- `x10.44->x17.11` (AVX) - over the tested dtypes and layouts `np.log10`, `np.expm1` and `np.cbrt` together went from x7.10 to x13.05. Bounded integer inputs and repeated values gain the most.
- `x14.20->x15.09` (AVX) - `np.arctan` and `np.tan` over the same input families went from x6.59 to x14.64 together (Windows x8.34 to x18.39). A full 16-bit table takes 256 KiB per function and signedness when first used.
- `x1.00->x41.8` - float16 over 39 names, each scored over 1K, 100K and 10M elements. The first large call builds a table for that function. The 24 float16 tables together take about 3 MiB if all are used. Aliases share their table.
  - Exponentials, logarithms, trigonometric and hyperbolic functions and `np.cbrt` went from x0.02-x0.05 in the December 6 benchmark to x1.11-x3.11 on warm calls. The 10M float16 `np.exp2` call alone went from 182.47 to 3.28 ms in the first pass.
  - `np.argmax` and `np.argmin` compare the float16 encodings in vectors (x40.1 and x41.8). `np.abs` and `np.absolute` are at parity (x1.01 and x1.00).
- `x0.66->x25.2` - math on Boolean, integer and Char inputs uses exact tables for small domains. At 100K, int32 `np.arcsin`, `np.arccos` and `np.expm1` score x5.7-x6.1. A stepped int32 view through `np.sin` scores x25.2. A 16-bit `np.log2` case still trails at x0.66. Full-range integers keep the computed loop.
- `x0.52->x11.0` - `np.angle` and `np.sign` run in vectors. At 100K, float32 `np.angle` and float64 `np.sign` score x11.0 and x1.59 (both were x0.14). At 10M, int64 `np.sign` still trails at x0.52.
- `x0.71->x7.22` - `np.sum` and `np.prod` of strided Boolean and integer views use the one-dimensional loops. A 316 x 90 uint64 slice sums in 9.15 µs against NumPy's 13.99 µs (x1.53, it was x0.014). All 120 column-slice cases beat NumPy. A two-column uint64 product still trails at x0.71.
- `x0.70->x31` - flat `np.argmax` and `np.argmin` walk noncontiguous views in logical C order and keep the first tie or NaN. Across 1,496 Linux views the median is x1.40. An offset int32 view went from x0.014 to x1.54.
- `x0.82->x76` (Windows) - `np.argmax` and `np.argmin` find the first winning lane in a block. Flat uint8 and int16 score x76 and x60, flat float64 x1.31, complex128 along an axis x1.08 and float32 along an axis x0.82.
- `x0.39->x62.6` (Windows) - `np.unique`, `np.unique_values`, `np.unique_counts`, `np.unique_inverse` and `np.unique_all` reuse the sorted values and indices. At 1,048,576 distinct doubles, `np.unique_all` takes 77.72 ms (104.81 ms before) and allocates 5,184 managed bytes (26,229,016 before). A reversed `np.unique_values` of 32,769 doubles still trails at x0.39.
- `x4.21->x6.60` - the `np.unique` family at x4.21 on Linux and x6.60 on Windows in the 15-group replay. Set operations reuse sorted keys, including `np.setdiff1d` on float64, and the set group went from x1.94 to x4.31 on Linux and x2.65 to x6.24 on Windows.
- `x0.96->x163` (Windows) - `np.repeat` writes runs straight into fresh storage. At two copies of 1M elements the 15-dtype median gain over the previous engine is 8.21x, with 1,168 managed bytes per call (1,656 before). Three copies gain 8.94x. Both counts reused the buffer in all 105 warm calls in their allocation checks.
- `x0.93->x2.08` - `np.ones`, `np.full` and their `_like` forms convert the scalar once and fill in storage order. At 10M doubles, `np.ones` went from 37.12 to 8.37 ms. A zero fill of at least 64 MiB can defer the work to first use. With a sum reading all 10M doubles the call scores x1.22.
- `x0.42->x11.5` - `np.empty` and `np.empty_like` stop charging the pool for buffers already returned. At 10M, float32 `np.empty_like` takes 0.95 µs (430.35 µs before, x9.65 against NumPy) and float64 `np.empty` 7.54 µs (441.80 µs before, x1.19). These times cover allocation and disposal, before the first write. The pool triggered no collections during 3,867,540 large calls, down from 14,339 in 17,295 calls.
- `x0.62->x46` - `np.eye` allocates its final layout directly and square `np.tri` writes each row in place. At 3162 x 3162 the pool initiated no collections during the `np.tri` runs (432 before). A float32 `np.eye` is 5.5 times faster on a released buffer and about 10% slower with an empty pool.
- `x0.63->x541` (Windows) - `np.isclose`, `np.allclose` and `np.array_equal(equal_nan: true)` fuse into one scan, including mixed inputs, broadcasts and strided views. On 1M near-equal doubles `np.isclose` requests one buffer (ten before) and allocates 872 managed bytes (9,840 before). `np.allclose` requests no buffer. They score x25.8 and x26.8. The float16 calls score x258 and x541 with default tolerances. A mixed float64 and float16 row broadcast still trails at x0.63.
- `x0.45->x24` (Windows) - `np.isnan`, `np.isinf` and `np.isfinite` fill constant masks for integers and `Decimal` and classify floating and complex inputs in vectors. On 1M int32 values they score x22.8-x24.0 (x2.4-x2.6 before). Supplied Boolean outputs for float32 and float64 score x0.45-x1.08.
- `x1.77->x11.4` (Windows) - float16 `np.cumsum` and `np.cumprod` round each prefix as NumPy does. At 1M elements they score x2.46 and x2.15 flat, x8.85 and x11.4 along axis 0.
- `x2.64->x56` (Windows) - Boolean to float16 casts run in vectors. At 1M contiguous values the cast takes 54.23 µs (7,292 µs before, x41.7 against NumPy). A C-order copy of a transpose scores x2.64.
- `x1.6->x2,912` (Windows) - repeated rows and values are read once. On a 1024 x 1024 broadcast int32 row, `np.sum` takes 0.386 µs (644.83 µs before) and `np.prod` 0.507 µs (817.08 µs before).
  - `astype` over the 210 conversions between the 15 dtypes is 54.99 times faster by median on repeated rows and 5.06 times on repeated columns. `np.copy` of repeated rows is 36.30 times faster. Short broadcasts keep the general loop.
  - Unary functions calculate one repeated row or value and fill the rest. Float64 `np.exp` on a broadcast row is 16.09 times faster and complex128 `np.abs` 12.39 times faster.
- `x5.29->x5.83` (Windows and AVX, .NET 8 and 10) - `np.sort` and `ndarray.sort` over 572 native-dtype cases per configuration, including in-place sorts, short rows, strided axes and transposes. Of 2,288 timings, two first measured below NumPy. Both beat it on two longer repeats.
  - Boolean and small integers sort by counting. Short integer rows stay in their own width where the keys fit. Adjacent strided rows sort together, including an in-place Fortran-order uint32 matrix at x8.37 on AVX (it was x2.88).
  - `np.sort` at 10M elements on Windows takes 43.65 ms for float32 (it was 68.00 ms, NumPy 61.96 ms) and 66.59 ms for float64 (it was 129.07 ms, NumPy 113.77 ms). On AVX the same calls score x5.98 and x4.24.
  - A flat sort of a transposed 33 x 257 float64 array on AVX takes 59.49 µs (it was 66.03 µs, NumPy 417.98 µs). Its pooled scratch grows from 66.3 to 122 KiB. The Windows fallback for few distinct values measured 2% slower than before.
  - `np.sort_complex` sorts values in the input dtype before conversion. Complex inputs with zero imaginary parts can use real keys. `Decimal` sorts keep the original representations. Stable sorts preserve the order of tied signed zeros. An unstable sort can order those ties differently from NumPy.
- `x1.06->x1.46` - `np.partition` and `np.argpartition` score x1.06 and x1.46 over their ranked calls. Together they went from x0.73 to x1.24 (Windows x1.36 to x1.89). All 36 Linux calls improved on both runtimes. NumPy still leads on nine of them on .NET 10, including 100K int32 values at 46.07 µs against 88.00 µs.
- `x1.19->x1.39` (Windows) - `np.min` and `np.max` over 10M uint32 values read four ranges side by side in a full scan. A zero for `min` or `uint.MaxValue` for `max` in either end vector can finish the search immediately.
- `x2.26` (Windows) - `np.multiply`, `np.add`, `np.subtract`, `np.bitwise_and`, `np.bitwise_or`, `np.bitwise_xor`, `np.min` and `np.max` together over 167 calls (x1.86 before). Complex arithmetic can read a real scalar without a temporary cast array.
- `x1.34->x1.40` - buffer conversions, stacking and joining in the 15-group replay. `np.dstack` is 11.47 times faster than before across 194 layout cases, `np.column_stack` 1.52 times and `np.asfortranarray` 1.90 times.
- `x1.73->x2.40` - the tensor and vector product groups. `np.dot`, `np.matmul`, `np.matvec`, `np.vecmat`, `np.vecdot`, `np.cross` and `np.einsum` avoid unnecessary packing and repeated work over batches. A 384 x 384 int32 `np.matmul` takes 7.75 ms (36.52 ms before, NumPy 57.87 ms).
- `x1.13->x1.18` - the real and complex FFT groups now both beat NumPy on their original inputs. `np.fft.fft2` of a 31 x 31 float64 array takes 23.43 µs (78.27 µs before) and `np.fft.rfft2` takes 14.65 µs (42.88 µs before).
  - Independent transforms run side by side. On AVX, 176 FFT cases went from x0.83 to x1.52 overall. The eight dashboard shapes alone measured x0.99.
  - `np.fft.rfft` over a repeated row of 257 doubles, 65 rows on Windows, allocates 6,784 managed bytes per call (271,496 before) and takes 10.49 µs (504.19 µs before).
- `x2.05->x2.70` - `np.arange` fills modular and floating ranges with SIMD, with float64 at 10M x2.05 (it was x0.39) and Windows x2.70. `np.indices` and `np.meshgrid` write grids in storage order. `np.fft.fftfreq` and `np.fft.rfftfreq` write both ranges straight into the result.
- `x1.40->x2.55` (AVX and Windows) - 25 calls with 10M float64 inputs can reuse a released large buffer, including `np.copy`, `np.concatenate`, `np.cumsum`, `np.cumprod` and `np.nonzero`. On AVX a fresh `np.negative` result went from 43.19 to 15.45 ms and from 19,536 to four minor page faults per call.
  - One buffer is shared with fills. It stays cached only while memory pressure allows, up to the smaller of 256 MiB and 1/16 of the process memory budget. `NUMSHARP_FILL_CACHE_MB` lowers or disables the limit. A live view keeps its buffer out of the pool.
- `x8.94` (Windows) - `np.evaluate((x - np.mean(x)) / np.std(x))` over 1M doubles takes 846 µs, against 1,475 µs for the separate NumSharp calls and 7,562 µs for NumPy.
- `x1.96->x15.59` (Windows) - `np.evaluate` with `where=` processes scattered masks in blocks. Adding 16,384 doubles into `out=` with half the positions selected at random takes 5.6 µs (36.5 µs before, NumPy 54 µs). The float32 call takes 3.4 µs (40 µs before, NumPy 53 µs). On float64, runs of 256 cost 2.3 µs (1.9 µs before).

### 🎯 Parity & Fixes
- `np.evaluate` - twelve bugs found by a 64,000-tree differential review are fixed, each asserted with NumPy 2.5.4's answer.
  - A 0-d operand bound before an array no longer garbles a cast result (`np.evaluate(k * x, dtype: float32)` read the cast bytes as the array's own and gave `[3e-45, 6e-45, ...]`).
  - Generic method instantiations and delegates compiled from expression trees get their own `Call` kernels and signatures (`Call(F<long>)` ran `F<int>`'s kernel and a compiled lambda was refused).
  - `Input(i)` beside embedded arrays without an operand list is refused (it read the i-th embedded array).
  - `Average` accepts a weight per position on the selected axis and ignores unread operands when resolving the shape.
  - `Min` / `Max` along an empty axis raise NumPy's `ValueError` and `Mean` is NaN (they returned the fold's seed).
  - Axis and flat reductions check the shape of `out=` with NumPy's reduction texts and honour `casting=` (a (2, 4) `out` received four sums twice).
  - Nodes with no NumPy loop raise `TypeError`, and `np.real` / `np.imag` of a literal stay weak (`np.real(7) + uint8` is uint8).
- Text to decimal parses the exact decimal on every route (`astype`, `np.array(texts, decimal)`, element stores, the `(decimal)` cast of a text scalar). "0.3" is 0.3 (it was 0.2999999999999999888977697537), "1.50" keeps its scale and `decimal.MaxValue`'s text parses (it raised `OverflowException`).
- A disposed array refuses every conversion out of it - the new casts, `(Array)`, `(string)` and the implicit `NDArray<T>` to `ArraySlice<T>`, `NDArray` to `NDMaskedArray` and to `NDExpr` - with `ObjectDisposedException` (they read whatever array reused the buffer). The scalar casts stay unchecked for speed.
- Machines without AVX or SIMD - float sums and means keep NumPy's pairwise tree (`np.nansum` of a long run of 1e20, 1, -1e20, ... is NumPy's 306), integer sums and products along an axis wrap at the integer's width (they accumulated in double, saturating on overflow and losing bits past 2^53), shifts and the polynomial helpers run their scalar loops, and `np.square` of a complex NaN keeps NumPy's sign and payload. The oracle passes with AVX-512 off, 512-bit vectors preferred, AVX off and hardware intrinsics off.
- float16 `np.log` of a negative number or -inf (and of the int8 inputs that promote to float16) is NumPy's NaN `0xfe00` on Linux .NET 8, where `Half.Log` returned `0x7e00`.
- `np.tri` with a text dtype spells NumPy's `True` / `False` at the requested width (the dtype was reduced to its storage type).
- `np.isnan`, `np.isinf` and `np.isfinite` of an integer array with length-1 axes give the fresh result NumPy's C strides (an F-allocated (2, 1, 1) input passed its singleton strides on).
- `np.evaluate` - shared nodes, including calls to user code, are evaluated once. A large formula no longer doubles in size each time it reads the same subexpression twice.
  - A saved expression or compiled handle refuses a disposed array and uses the current dtype after `ReplaceData`. Unused positional operands no longer change the broadcast shape.
  - Reductions use the summation order, dtype and empty-axis rules of their `np.*` functions.
  - `NDExpr.IsClose` compares unsigned integers without wrapping the difference. `NDExpr.Select` finds one result dtype across all choices. Nested integer conditions keep their branches when the JIT inlines a comparison or a complement.
- `np.vectorize` calls a function returning several outputs once per input element. A counter or a random draw now gives all parts of the same call.
- `np.clip` promotes the values and both bounds together. With int8 values, a literal `1.5` and a float16 bound the result is float16 (it was float64).
- `np.result_type` of an int8 array and the literal `300` is int8. `np.select`, `np.choose` and `np.r_` follow NumPy's integer literal and overflow rules.
- `np.sum`, `np.mean`, `np.var` and `np.std` cast long rows one buffer at a time, preserving NumPy's rounding past 8,192 elements. Sums and means of real inputs with several NaNs preserve the selected NaN's sign and payload on the tested flat and last-axis scans.
- `np.prod` and `np.nanprod` include the identity even for a single complex number, preserving NumPy's zero signs. `np.sign` and `np.cross` of complex numbers follow NumPy's magnitude and multiplication rules.
- `np.nan_to_num` leaves an infinity supplied as the replacement for a NaN alone. `np.quantile` and `np.percentile` with a 0-d `q` preserve a float16 or float32 input NaN's dtype and bits.
- `np.expm1` and `np.log10` near complex cancellation - all 60 Windows `expm1` discrepancies now match NumPy byte for byte. The eight Linux `log10` cases are within four ULP (up to 345 before).
- `np.nditer` in `K` order walks the right axis when only some operands are reversed. `np.logical_and`, `np.logical_or`, `np.logical_xor` and `np.power(x, 1)` preserve NumPy's output order.
- **NumSharp.Interop.OpenBLAS** - `np.dot`, `np.inner` and the other products keep a copied or cast operand alive until the native call returns. A collection during a product with a reversed input could silently change the answer.
- `NDArray` - one finalizer per owned buffer, none per view. `Dispose()` still releases a reference immediately. With eight threads creating transpose views under workstation GC, throughput rose from 1,870 to 61,650 views per millisecond.

### 🧰 Testing & Tooling
- The first review added `[OpenBugs]` reproductions for library, analyzer and build issues. The later expression review added 80 checks for shared values, layout, lifetimes, error handling and code generation. The resolved cases now run as regression tests.
- **NumSharp.Build** - `NDW032` warns when C# computes an array expression before `np.evaluate` sees it. Write `np.evaluate((NDExpr)a * b + c)` to fuse the multiply and add.
- The expression oracle includes 22,024 statement cases covering reductions inside formulas, several results, neighbours and recurrences. The tests also run expressions printed as Python against NumPy 2.5.4.
- The SIMD audit covers 8,547 public overloads and exercises 60,065 cases per target. The performance records under `docs/plans` keep the paired timings, input layouts, CPU modes and oracle outcomes.
- The final sorting checks cover 10,778 cases per host and runtime. All 601 new checks match exactly. Existing differences include error text, unstable signed-zero ties and unsupported non-native byte order.
- The final sorting build passed 332 sorting tests with SIMD on and 332 with it off on each host and runtime. The full oracle had no failures on .NET 8 or 10, with 362 passed and one skipped on Windows, 323 passed and 40 skipped on AVX Linux.

### 💥 Breaking Changes
- Text to decimal parses the exact decimal. `astype(decimal)` of "0.3" is 0.3 (it was 0.2999999999999999888977697537), "1.50" keeps its scale and `decimal.MaxValue`'s text parses instead of raising `OverflowException`.
- A disposed array's `(Array)` and `(string)` casts and its implicit `ArraySlice<T>`, `NDMaskedArray` and `NDExpr` conversions raise `ObjectDisposedException` (they read whatever array reused the buffer). Convert before `Dispose()`, or keep a view, which holds its own reference. `ArraySlice<T>` of a null `NDArray<T>` is the empty slice (it threw `NullReferenceException`).
- `np.evaluate` nodes with no NumPy loop - the bitwise operations and `invert` of floats, `fabs` / `spacing` / `signbit` / `isposinf` / `isneginf` of complex, `bitwise_count` of floats - raise `TypeError` (they raised `NotSupportedException`), and `floor` / `ceil` / `trunc` / `floor_divide` / `remainder` of complex are refused while typing with NumPy's text.
- `(object[,])nd` no longer compiles (CS0457, the new `string[,]` and `NDArray[,]` casts both convert to it). Cast a text array with `(string[,])nd`.
- `NDExpr.Var(x, 1)` and `NDExpr.Std(x, 1)` now reduce along axis 1. For the former sample variance or standard deviation use `NDExpr.Var(x, ddof: 1)` or `NDExpr.Std(x, ddof: 1)`.
- `NDExpr` reductions take NumPy's argument order. Write `NDExpr.Sum(x, 0, keepdims: true)` for `NDExpr.Sum(x, 0, true)` and `NDExpr.Average(x, axis: 0, weights: w)` for `NDExpr.Average(x, w, 0)`.
- `==` and `!=` on `NDExpr` build elementwise comparisons. Use `expr is null` or `expr is not null` for null checks and `ReferenceEquals` for identity.
- `np.evaluate` follows the C# operand types of the separate calls. An int8 array times `2f` now gives float32 (it was float64). Use `2.0` for double precision. `NDExpr.Select` requires Boolean conditions, so compare a numeric condition with zero first.
- `NumSharp.Backends.Iteration.DelegateSlots` is removed. An expression keeps its own delegates. Remove calls to register, count or clear global slots.
- Results combining a Fortran-order array with a stepped or reversed C-order view can now be C-contiguous. This changes strides, flags and the order of `ravel('K')`. Choose `'C'` or `'F'` explicitly when the reading order matters.
- `resize(refcheck: true)` can still refuse after a view goes out of scope. Dispose views before resizing their owner. Waiting for a collection no longer releases a dropped view's counted reference.

</details>
