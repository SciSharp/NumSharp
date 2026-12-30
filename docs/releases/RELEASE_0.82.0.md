# NumSharp 0.82.0

NumSharp 0.82.0 speeds up the default engine from a single broadcast row to a sort of ten million values. An `NDArray` now casts straight into C# arrays, lists, spans and arrays of views. Write a formula with `np.*` calls over an `NDExpr` and `np.evaluate` can compute several results together.

With this update, NumSharp moves a giant leap towards stable and optimized paths in our dynamic code generator powering the NumSharp backend. Furthermore we put a lot more emphasis on our computational graph `NDExpr` and `np.evaluate` allowing almost tensorflow-like support.

### 🧭 Overview

- ⚡ **1.38× → 2.40× NumPy’s speed** by geometric mean across 15 groups on Windows and Linux with .NET 8 and 10.
- 🏆 **All 60 group scores beat NumPy 2.5.4.** Each configuration ran the same 1,034 calls across 72 operations.
- 📈 **6.60× on Windows** for unique values and counts. **4.31× on Linux** for set operations. These led the .NET 10 groups.
- **NumPy 2.x API coverage** - 96.2% of the headline catalog (538 / 559). The dashboard counts availability, exact signatures and oracle coverage separately.
- **Casts out of an `NDArray`** - `(double[])a`, `(int[][])a`, `(float[,])a`, `(List<List<double>>)a`, `(Span<float>)a` and `(NDArray[])a`, with numbers converted as `astype` converts them and text kept as text.
- **Formulas in NumPy's spelling** - given `NDExpr x = a`, standardize a whole array with `np.evaluate((x - np.mean(x)) / np.std(x))`. A reduction can stand anywhere in the formula. An expression can return several arrays and share work between them.
- **Automatic differentiation** - for a real floating-point expression `x`, `NDExpr.Sum(x * x).Backward(x)[0]` gives `2 * x`. Build the derivative once with `NDExpr.Gradient` to reuse it as the input values change.
- **New documentation** - the Articles section with the whole NumSharp series (eight articles), Karpathy's microGPT side by side with its C# twin, the new home page and a Casts and conversions page.
- **np.evaluate/NDExpr** - 265 overloads of `np` and `np.strings` build a formula when an operand is an `NDExpr`. Calls over arrays alone still compute immediately.
- **1,177,561 NumPy 2.5.4 oracle test cases** (0.81.0 had 1,122,248) and **22,673 test methods** (0.81.0 had 21,115).

#### Performance Improvements

Improvements per group/kind:

| Group | Ops | Cases | Windows | Linux |
| --- | ---: | ---: | ---: | ---: |
| Unique values & counts | 2 | 12 | 1.61× → **6.60×** | 1.25× → **4.21×** |
| Set operations | 5 | 30 | 2.65× → **6.24×** | 1.94× → **4.31×** |
| Arithmetic | 6 | 471 | 1.75× → **4.25×** | 0.98× → **2.65×** |
| Hyperbolic | 3 | 23 | 3.24× → **4.18×** | 0.99× → **1.41×** |
| Sine, cosine & tangent | 3 | 24 | 1.51× → **3.52×** | 0.64× → **2.05×** |
| Stacking & joining | 10 | 108 | 2.40× → **3.43×** | 0.99× → **1.40×** |
| Vector products | 7 | 59 | 1.75× → **3.21×** | 1.30× → **2.40×** |
| Inverse hyperbolic | 3 | 50 | 1.47× → **3.18×** | 0.33× → **1.42×** |
| Inverse trigonometry | 4 | 38 | 1.80× → **3.03×** | 0.35× → **1.15×** |
| Ranges & grids | 4 | 26 | 2.48× → **2.86×** | 1.12× → **1.37×** |
| Exponentials | 3 | 21 | 2.46× → **2.81×** | 1.14× → **1.23×** |
| Logarithms | 4 | 28 | 2.64× → **2.76×** | 1.38× → **1.41×** |
| Sorting | 4 | 60 | 1.73× → **2.70×** | 1.03× → **1.55×** |
| Buffer conversions | 7 | 30 | 2.16× → **2.53×** | 1.16× → **1.34×** |
| Tensor products | 7 | 54 | 1.80× → **1.97×** | 1.55× → **1.73×** |
| **All 15 groups** | **72** | **1,034** | 2.04× → **3.37×** | 0.98× → **1.79×** |

Improvements per input type.

| Layout | Windows | Linux |
| --- | ---: | ---: |
| Broadcast scalar | 5.91× → **7.50×** | 4.08× → **5.24×** |
| Alignment flag cleared | 4.45× → **5.60×** | 2.25× → **3.18×** |
| Unaligned data | 4.38× → **5.52×** | 2.22× → **3.10×** |
| Read-only | 4.26× → **5.37×** | 2.12× → **2.99×** |
| C order | 4.23× → **5.17×** | 2.11× → **2.87×** |
| Broadcast row | 4.18× → **5.13×** | 2.24× → **2.75×** |
| Fortran order | 3.82× → **4.76×** | 1.91× → **2.66×** |
| Broadcast column | 3.80× → **4.70×** | 2.18× → **2.71×** |
| Reversed outer axis | 3.66× → **4.50×** | 1.94× → **2.46×** |
| Offset slice | 3.47× → **4.26×** | 1.86× → **2.35×** |
| Transposed | 3.54× → **4.23×** | 1.76× → **2.33×** |
| Reversed | 2.23× → **2.62×** | 1.25× → **1.50×** |
| Stepped slice | 2.13× → **2.50×** | 1.20× → **1.43×** |
| **All layouts** | 3.64× → **4.49×** | 1.98× → **2.57×** |


#### Memory Improvements

Geometric means by operation on .NET 8 and 10, each against its study’s earlier NumSharp build.

| Study | Speedup | Managed bytes saved |
| --- | ---: | ---: |
| Windows   | **5.30×** | **30.65%** |
| Linux  | **2.67×** | **7.62%** |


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
- **[Tests & Oracle Dashboard](https://scisharp.github.io/NumSharp/docs/tests-oracle-dashboard.html)** - 1,177,561 committed NumPy 2.5.4 oracle test cases over 1,455 operations and 22,673 test method declarations.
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
  - `np.cumsum`, `np.diff`, `np.take`, `np.percentile`, `np.quantile`, `np.trapezoid` and `np.unwrap` can feed the rest of the formula. Use `np.cumulative_sum(x, include_initial: true)` or `np.cumulative_prod(x, include_initial: true)` to include the initial zero or one.
  - `np.evaluate((x - y, x + y))` returns two results. There is a three-result tuple and an `NDExpr[]` form too. All read the inputs as they stood before the call, even when `out=` writes over an input.
  - `NDExpr.Shift(x, 1)` reads the preceding element. `x - NDExpr.Shift(x, 1)` gives first differences without slicing. Supply `fill:` to keep the original length.
  - `NDExpr.Scan(0.9 * NDExpr.Prev + 0.1 * x, init: 0)` computes an exponential moving average. Pass `axis:` to run one recurrence per line.
  - `Compile()` - reuse a formula with different inputs, `out=`, `where=`, `dtype=`, `casting=` and `order=`. `ToString()` prints the corresponding NumPy statement and a compiled handle adds its input dtypes.
- `NDExpr` gradients - differentiate a graph of real floating-point operations with respect to its inputs or intermediate expressions.
  - `loss.Backward(x, y)` evaluates both gradients at once. The caller owns the returned arrays. For an array result, `Backward` differentiates the sum of its elements.
  - `NDExpr.Gradient(loss, x, y)` returns reusable expressions. Rebuild them when shapes change. `NDExpr.Vjp(output, seed, x)` builds a vector-Jacobian product with a seed of the output's shape.
  - Each broadcast copy contributes to the original input's gradient. Summing a three-element bias broadcast over four rows gives a gradient of `[4, 4, 4]`. A flat `Scan`, `CumSum` or `CumProd` restores the input shape when differentiating.
  - `NDExpr.CustomGradient` supplies a reverse rule and `NDExpr.StopGradient` stops a derivative along one path. A subclass can pass its formula to the protected `NDExpr` constructor and override `PropagateGradient`.

### ⚡ Performance

*NPY/NS = NumPy time ÷ NumSharp time. Above 1× favors NumSharp. Speedup compares NumSharp builds.*

**🏆 Biggest wins.** Windows timings except `np.empty_like`, timed on Linux before the first write.

| Selected call | Before → after | Speedup | NPY/NS |
| --- | ---: | ---: | ---: |
| `np.sum` · 2,048 × 2,048 broadcast `int32` row | 2,560.73 → 0.539 µs | **4,751×** | 866.18× |
| `np.prod` · same broadcast row | 3,243.17 → 0.791 µs | **4,101×** | 2,911.77× |
| `np.empty_like` · 10M float32 | 430.35 → 0.948 µs | **453.88×** | 9.65× |
| `astype` · 1,048,576 bool → float16 | 7,292 → 54.23 µs | **134.46×** | 41.70× |
| `np.allclose` · 1,048,576 float16, default tolerances | 4,959.90 → 85.00 µs | **58.35×** | 541.06× |

**🚀 Six groups crossed 1×** by geometric mean on Linux .NET 10.

| Group | NPY/NS | Speedup |
| --- | ---: | ---: |
| Inverse hyperbolic | 0.33× → **1.42×** | **4.37×** |
| Inverse trigonometry | 0.35× → **1.15×** | **3.27×** |
| Sine, cosine & tangent | 0.64× → **2.05×** | **3.18×** |
| Arithmetic | 0.98× → **2.65×** | **2.71×** |
| Hyperbolic | 0.99× → **1.41×** | **1.42×** |
| Stacking & joining | 0.99× → **1.40×** | **1.41×** |

**🥇 All 15 groups beat NumPy** on both machines and runtimes. The tables show geometric means before → after.

<details>
<summary>15 groups · Windows and Linux · .NET 10</summary>

| Group | Ops | Cases | Windows | Linux |
| --- | ---: | ---: | ---: | ---: |
| Unique values & counts | 2 | 12 | 1.61× → **6.60×** | 1.25× → **4.21×** |
| Set operations | 5 | 30 | 2.65× → **6.24×** | 1.94× → **4.31×** |
| Arithmetic | 6 | 471 | 1.75× → **4.25×** | 0.98× → **2.65×** |
| Hyperbolic | 3 | 23 | 3.24× → **4.18×** | 0.99× → **1.41×** |
| Sine, cosine & tangent | 3 | 24 | 1.51× → **3.52×** | 0.64× → **2.05×** |
| Stacking & joining | 10 | 108 | 2.40× → **3.43×** | 0.99× → **1.40×** |
| Vector products | 7 | 59 | 1.75× → **3.21×** | 1.30× → **2.40×** |
| Inverse hyperbolic | 3 | 50 | 1.47× → **3.18×** | 0.33× → **1.42×** |
| Inverse trigonometry | 4 | 38 | 1.80× → **3.03×** | 0.35× → **1.15×** |
| Ranges & grids | 4 | 26 | 2.48× → **2.86×** | 1.12× → **1.37×** |
| Exponentials | 3 | 21 | 2.46× → **2.81×** | 1.14× → **1.23×** |
| Logarithms | 4 | 28 | 2.64× → **2.76×** | 1.38× → **1.41×** |
| Sorting | 4 | 60 | 1.73× → **2.70×** | 1.03× → **1.55×** |
| Buffer conversions | 7 | 30 | 2.16× → **2.53×** | 1.16× → **1.34×** |
| Tensor products | 7 | 54 | 1.80× → **1.97×** | 1.55× → **1.73×** |
| **All 15 groups** | **72** | **1,034** | 2.04× → **3.37×** | 0.98× → **1.79×** |

</details>

<details>
<summary>15 groups · Windows and Linux · .NET 8</summary>

| Group | Ops | Cases | Windows | Linux |
| --- | ---: | ---: | ---: | ---: |
| Unique values & counts | 2 | 12 | 1.64× → **5.99×** | 1.22× → **3.67×** |
| Set operations | 5 | 30 | 2.47× → **5.54×** | 1.91× → **4.06×** |
| Arithmetic | 6 | 471 | 1.57× → **4.15×** | 0.89× → **2.56×** |
| Hyperbolic | 3 | 23 | 3.20× → **3.98×** | 0.98× → **1.40×** |
| Sine, cosine & tangent | 3 | 24 | 1.43× → **3.27×** | 0.65× → **1.89×** |
| Stacking & joining | 10 | 108 | 2.45× → **3.49×** | 0.93× → **1.37×** |
| Vector products | 7 | 59 | 1.72× → **3.10×** | 1.27× → **2.36×** |
| Inverse hyperbolic | 3 | 50 | 1.41× → **3.12×** | 0.33× → **1.27×** |
| Inverse trigonometry | 4 | 38 | 1.74× → **2.92×** | 0.35× → **1.10×** |
| Ranges & grids | 4 | 26 | 2.18× → **2.64×** | 0.96× → **1.30×** |
| Exponentials | 3 | 21 | 2.46× → **2.85×** | 1.15× → **1.21×** |
| Logarithms | 4 | 28 | 2.42× → **2.64×** | 1.24× → **1.26×** |
| Sorting | 4 | 60 | 1.71× → **2.67×** | 0.93× → **1.40×** |
| Buffer conversions | 7 | 30 | 1.91× → **2.23×** | 1.16× → **1.33×** |
| Tensor products | 7 | 54 | 1.74× → **1.95×** | 1.53× → **1.73×** |
| **All 15 groups** | **72** | **1,034** | 1.95× → **3.22×** | 0.94× → **1.70×** |

</details>

**🔀 Slices, strides and broadcasts.** Seven .NET 10 highlights from 19,801 checks per configuration. Scores cover timed native NumPy dtypes.

| Layout | Windows | Linux |
| --- | ---: | ---: |
| Broadcast scalar | 5.91× → **7.50×** | 4.08× → **5.24×** |
| Read-only | 4.26× → **5.37×** | 2.12× → **2.99×** |
| Broadcast row | 4.18× → **5.13×** | 2.24× → **2.75×** |
| Fortran order | 3.82× → **4.76×** | 1.91× → **2.66×** |
| Transposed | 3.54× → **4.23×** | 1.76× → **2.33×** |
| Reversed | 2.23× → **2.62×** | 1.25× → **1.50×** |
| Stepped slice | 2.13× → **2.50×** | 1.20× → **1.43×** |
| **All layouts** | 3.64× → **4.49×** | 1.98× → **2.57×** |

<details>
<summary>All 13 layouts · .NET 10 and .NET 8</summary>

**.NET 10**

| Layout | Windows | Linux |
| --- | ---: | ---: |
| Broadcast scalar | 5.91× → **7.50×** | 4.08× → **5.24×** |
| Alignment flag cleared | 4.45× → **5.60×** | 2.25× → **3.18×** |
| Unaligned data | 4.38× → **5.52×** | 2.22× → **3.10×** |
| Read-only | 4.26× → **5.37×** | 2.12× → **2.99×** |
| C order | 4.23× → **5.17×** | 2.11× → **2.87×** |
| Broadcast row | 4.18× → **5.13×** | 2.24× → **2.75×** |
| Fortran order | 3.82× → **4.76×** | 1.91× → **2.66×** |
| Broadcast column | 3.80× → **4.70×** | 2.18× → **2.71×** |
| Reversed outer axis | 3.66× → **4.50×** | 1.94× → **2.46×** |
| Offset slice | 3.47× → **4.26×** | 1.86× → **2.35×** |
| Transposed | 3.54× → **4.23×** | 1.76× → **2.33×** |
| Reversed | 2.23× → **2.62×** | 1.25× → **1.50×** |
| Stepped slice | 2.13× → **2.50×** | 1.20× → **1.43×** |
| **All layouts** | 3.64× → **4.49×** | 1.98× → **2.57×** |

**.NET 8**

| Layout | Windows | Linux |
| --- | ---: | ---: |
| Broadcast scalar | 5.42× → **6.78×** | 3.78× → **4.84×** |
| Alignment flag cleared | 4.32× → **5.47×** | 2.22× → **3.09×** |
| Unaligned data | 4.26× → **5.37×** | 2.17× → **3.02×** |
| Read-only | 4.14× → **5.24×** | 2.08× → **2.91×** |
| C order | 4.10× → **5.01×** | 2.06× → **2.78×** |
| Broadcast row | 3.79× → **4.64×** | 2.12× → **2.58×** |
| Fortran order | 3.76× → **4.64×** | 1.88× → **2.56×** |
| Broadcast column | 3.47× → **4.26×** | 2.04× → **2.51×** |
| Reversed outer axis | 3.31× → **4.07×** | 1.65× → **2.05×** |
| Offset slice | 3.13× → **3.83×** | 1.59× → **1.97×** |
| Transposed | 3.46× → **4.12×** | 1.73× → **2.26×** |
| Reversed | 2.04× → **2.39×** | 1.14× → **1.34×** |
| Stepped slice | 1.96× → **2.28×** | 1.11× → **1.29×** |
| **All layouts** | 3.41× → **4.19×** | 1.85× → **2.39×** |

</details>

**18 functions on AVX.** Dense `float64` geometric means at 1K, 100K and 10M elements on Linux .NET 10, without AVX2 or FMA.

- 0.77× → **2.05×** · 4 functions — `np.exp2`, `np.log2`, `np.log10`, `np.log1p`. `np.exp2` replaces scalar powers with AVX and ran 7.12× faster. The logarithms reuse tables.
- 1.01× → **2.11×** · 5 functions — `np.sinh`, `np.cosh`, `np.arcsinh`, `np.arccosh`, `np.arctanh`. AVX processes four doubles together and checks difficult cases individually.
- 1.48× → **2.47×** · 3 functions — `np.exp`, `np.expm1`, `np.log`. Four doubles share a loop, with a special path near one for `np.log`.
- 1.22× → **1.95×** · 3 functions — `np.sin`, `np.cos`, `np.arctan`. Sine and cosine share an angle table. Arctangent uses its own.
- 1.02× → **1.35×** · 3 functions — `np.arcsin`, `np.arccos`, `np.tan`. Four angles share a polynomial calculation.

#### More measured improvements

<details>
<summary>Broadcasts, casts, comparisons and reductions</summary>

- **2,911.77× NumPy** · On Windows, `np.prod` reduces a row broadcast to 2,048 × 2,048 once and copies the answer. At 1,024 × 1,024, `np.prod` took 817.08 → **0.507 µs** and `np.sum` took 644.83 → **0.386 µs**.
- **541× NumPy** · `np.allclose`, `np.isclose` and `np.array_equal(equal_nan: true)` fuse the comparison into one scan. Windows float16 reached 541× and 258× for the first two with default tolerances. A mixed float64 and float16 row broadcast still scored 0.63×.
- **10 → 0 buffers** · On 1,048,576 near-equal doubles, `np.allclose` on Windows allocated 9,840 → **0 managed bytes** and scored 26.84×. `np.isclose` kept one buffer, allocated 9,840 → **872 bytes** and scored 25.83×.
- **54.99× faster** · Median `astype` speedup for repeated rows across 210 conversions between 15 dtypes on Windows. Repeated columns gained 5.06× and `np.copy` gained 36.30× on repeated rows. Short broadcasts keep the general loop.
- **16.09× faster** · Float64 `np.exp` computes one broadcast row and fills the rest. Complex128 `np.abs` gained 12.39× on Windows.
- **41.70× NumPy** · The vectorized Boolean-to-float16 cast on 1,048,576 contiguous values took 7,292 → **54.23 µs** on Windows. A C-order copy of a transpose scored 2.64×.
- **76× NumPy** · Flat uint8 `np.argmax` and `np.argmin` locate the first winning lane in a block on Windows. Int16 reached 60×, float64 1.31×. Along an axis, complex128 reached 1.08× and float32 0.82×.
- 0.014× → **1.54×** · Flat `np.argmax` and `np.argmin` on an offset int32 view. Walking views in logical C order preserves the first tie or NaN. Median across 1,496 Linux views was 1.40×.
- 0.014× → **1.53×** · A 316 × 90 uint64 slice summed in 9.15 µs against NumPy’s 13.99 µs. `np.sum` and `np.prod` use one-dimensional loops for strided Boolean and integer data. All 120 column-slice cases beat NumPy. A two-column uint64 product still scored 0.71×.
- **8.85× and 11.40× NumPy** · Windows float16 `np.cumsum` and `np.cumprod` along axis 0 at 1M elements. Flat calls scored 2.46× and 2.15×. Each prefix rounds as NumPy does.
- **1.19×–1.39× NumPy** · `np.min` and `np.max` over 10M uint32 values scan four ranges together on Windows. Either end vector can finish the search with a zero or `uint.MaxValue`.

</details>

<details>
<summary>Sorting, partitioning and sets</summary>

- **5.29×–5.83× NumPy** · `np.sort` and `ndarray.sort` across 572 native-dtype cases on each Windows and AVX configuration, including in-place, short-row, strided and transposed sorts. Two of 2,288 timings initially fell below NumPy. Both beat it on two longer repeats.
- **129.07 → 66.59 ms** · `np.sort` over 10M float64 values on Windows, against NumPy’s 113.77 ms. Float32 took 68.00 → **43.65 ms**, against 61.96 ms. On AVX, the float64 and float32 calls scored 4.24× and 5.98×.
- 2.88× → **8.37×** · An in-place Fortran-order uint32 sort on AVX. Adjacent strided rows sort together. Boolean and small integers use counting, and short rows keep narrow keys where possible.
- **66.03 → 59.49 µs** · A flat sort of a transposed 33 × 257 float64 array on AVX, against NumPy’s 417.98 µs. Pooled scratch grew from 66.3 to 122 KiB. The Windows fallback for few distinct values measured 2% slower than before.
- `np.sort_complex` sorts in the input dtype before converting. All-real complex arrays can use real keys. Decimal sorts keep original representations. Stable sorts preserve tied signed zeros in order. Unstable sorts may order them differently from NumPy.
- **104.81 → 77.72 ms** · `np.unique_all` on 1,048,576 distinct doubles on Windows. Reusing sorted values and indices cut managed allocation from 26,229,016 to **5,184 bytes**. `np.unique` went from 25,182,928 to **688 bytes**. A reversed `np.unique_values` on 32,769 doubles still scored 0.39×.
- 1.94× → **4.31×** · Set operations on Linux reuse sorted keys, including float64 `np.setdiff1d`. Windows improved from 2.65× to **6.24×**. `np.unique_counts` and `np.unique_values` together reached **6.60×** on Windows and **4.21×** on Linux.
- 0.73× → **1.24×** · `np.partition` and `np.argpartition` together on Linux, with 1.06× and 1.46× individually. Windows went from 1.36× to **1.89×**. All 36 Linux calls improved on both runtimes. Nine still trailed NumPy on .NET 10, including 100K int32 values at 88.00 µs against NumPy’s 46.07 µs.

</details>

<details>
<summary>Math, masks and fused expressions</summary>

- 6.59× → **14.64×** · `np.arctan` and `np.tan` across dtypes and layouts on AVX. Windows went from 8.34× to **18.39×**. A full 16-bit table uses 256 KiB per function and signedness when first used.
- 7.10× → **13.05×** · `np.log10`, `np.expm1` and `np.cbrt` over the tested dtypes and layouts on AVX. Bounded integers and repeated values gain the most.
- 5.92× → **7.02×** · A separate follow-up covered 9,188 calls to ten functions on Windows and AVX across both runtimes. The count trailing NumPy fell from 740 to 186. A replay of 1,037 previously flagged inputs went from 0.76× to **2.04×**.
- **41.8× NumPy** · Float16 `np.argmin` compares encodings in vectors. `np.argmax` scored 40.1×. Across 39 float16 names at 1K, 100K and 10M elements, `np.abs` and `np.absolute` were closest to parity at 1.01× and 1.00×.
- **182.47 → 3.28 ms** · The first optimization of `np.exp2` at 10M float16 values. Warm exponentials, logarithms, trigonometric and hyperbolic functions and `np.cbrt` reached 1.11×–3.11× NumPy, up from 0.02×–0.05×. The first large call builds a table. The 24 tables together use about 3 MiB and aliases share storage.
- **25.2× NumPy** · `np.sin` on a stepped int32 view. Exact tables cover small Boolean, integer and Char domains. At 100K, int32 `np.arcsin`, `np.arccos` and `np.expm1` scored 5.7×–6.1×. A 16-bit `np.log2` case still scored 0.66×. Full-range integers use the computation loop.
- **22.8×–24.0× NumPy** · `np.isnan`, `np.isinf` and `np.isfinite` on 1M int32 values on Windows, up from 2.4×–2.6×. The engine fills constant masks for integers and Decimal, and classifies floating and complex inputs in vectors. Supplied Boolean outputs for float32 and float64 scored 0.45×–1.08×.
- 0.14× → **11.00×** · Vectorized `np.angle` on 100K float32 values. Float64 `np.sign` went from 0.14× to **1.59×** at the same size. Int64 `np.sign` scored 0.52× at 10M.
- **8.94× NumPy** · On Windows, `np.evaluate((x - np.mean(x)) / np.std(x))` took 846 µs on 1M doubles. Separate NumSharp calls took 1,475 µs and NumPy took 7,562 µs.
- **40 → 3.4 µs** · Windows `np.evaluate` with `where=` processes scattered masks in blocks. Adding 16,384 float32 values to `out=` with half selected at random took NumPy 53 µs. Float64 took 36.5 → **5.6 µs** against NumPy’s 54 µs. Runs of 256 cost 2.3 µs, up from 1.9 µs.
- **384.46 → 126.56 ms** · `np.arctan2` on 10M float64 pairs on AVX, against NumPy’s 390.36 ms. Windows took 42.17 ms against 196.66 ms. On the Platinum, `np.arctan2` and `np.arcsin` still scored 0.42× and 0.32× at 10M.
- 1.19× → **1.81×** · `np.clip` reads one-element bounds directly, `np.rint` converts integers straight to the result dtype, `np.negative` negates in vectors and `np.conjugate` flips imaginary sign bits. The AVX study covered two dense sizes and 13 layouts. Windows went from 1.71× to **2.96×**.
- 1.86× → **2.26×** · 167 Windows calls to `np.multiply`, `np.add`, `np.subtract`, `np.bitwise_and`, `np.bitwise_or`, `np.bitwise_xor`, `np.min` and `np.max`. Complex arithmetic reads a real scalar without a temporary cast array.

</details>

<details>
<summary>Allocation, array creation and copies</summary>

- **441.80 → 7.54 µs** · Allocating and disposing `np.empty` for 10M doubles reached 1.19× NumPy before the first write. The pool stops charging for buffers already returned. It triggered no collections during 3,867,540 large calls, down from 14,339 in 17,295 calls.
- **432 → 0 collections** · The pool triggered no collections during the 3,162 × 3,162 `np.tri` runs. Square `np.tri` writes rows in place. `np.eye` allocates its final layout directly. Float32 `np.eye` ran 5.5× faster on a released buffer and about 10% slower with an empty pool.
- **19,536 → 4 minor page faults** · `np.negative` on AVX fell from 43.19 to **15.45 ms**. Across 25 calls with 10M float64 inputs, `np.copy`, `np.concatenate`, `np.cumsum`, `np.cumprod`, `np.nonzero` and others can reuse a released buffer.
- One buffer is shared with fills while memory pressure allows, up to the smaller of 256 MiB and 1/16 of the process memory budget. `NUMSHARP_FILL_CACHE_MB` lowers or disables the limit. A live view keeps its buffer out of the pool.
- **11.47× faster** · `np.dstack` across 194 layout cases. `np.asfortranarray` gained 1.90× and `np.column_stack` 1.52×.
- **8.94× faster** · Median for `np.repeat(a, 3)` across 15 dtypes on Windows. Two copies gained **8.21×** for 1M elements, with 1,656 → **1,168 managed bytes** per call. Both counts reused the buffer in all 105 warm calls in their allocation checks.
- **37.12 → 8.37 ms** · `np.ones` over 10M doubles. `np.ones`, `np.full` and their `_like` forms convert the scalar once and fill in storage order. A zero fill of at least 64 MiB can defer work until first use. With a sum reading all 10M doubles the call scored 1.22×.
- 0.39× → **2.05×** · `np.arange` on 10M doubles on Linux, with **2.70×** on Windows. SIMD fills modular and floating ranges. `np.indices` and `np.meshgrid` write in storage order. `np.fft.fftfreq` and `np.fft.rfftfreq` write both ranges directly into the result.

</details>

<details>
<summary>Fourier transforms and matrix products</summary>

- **504.19 → 10.49 µs** · Windows `np.fft.rfft` on a row of 257 doubles repeated 65 times. Managed allocation fell from 271,496 to **6,784 bytes** per call.
- **36.52 → 7.75 ms** · `np.matmul` on a 384 × 384 int32 input, against NumPy’s 57.87 ms. `np.dot`, `np.matmul`, `np.matvec`, `np.vecmat`, `np.vecdot`, `np.cross` and `np.einsum` avoid unnecessary packing and repeated work across batches.
- **78.27 → 23.43 µs** · `np.fft.fft2` on a 31 × 31 float64 array. `np.fft.rfft2` took 42.88 → **14.65 µs**. The original real and complex FFT groups reached 1.13×–1.18× NumPy.
- 0.83× → **1.52×** · Independent transforms run side by side across 176 AVX cases. The eight dashboard shapes alone scored 0.99×.

</details>

<details>
<summary>How to read the numbers and reproduce the comparisons</summary>

- **Ratios.** Groups use geometric means. Arrows show before → after. A range such as 1.35×–2.47× spans different results. Individual calls can trail NumPy even if their group leads.
- **Overview.** The [1,034-call replay](https://github.com/SciSharp/NumSharp/blob/47ddb53edf6967702b9fde387555a8e215a90c81/docs/plans/journey5-fresh15.md#paired-results) compared two builds during development, `45e8d06e` and `ee6721bf`. Each of the 15 groups, two machines and two runtimes has equal weight in the 1.38× → 2.40× result. The layout sweep is separate.
- **Memory.** The [43-operation study](https://github.com/SciSharp/NumSharp/blob/47ddb53edf6967702b9fde387555a8e215a90c81/docs/plans/cross-host-kernel-cases.csv) uses 2,651 Windows cases measured on both runtimes. The [37-operation study](https://github.com/SciSharp/NumSharp/blob/47ddb53edf6967702b9fde387555a8e215a90c81/docs/plans/cross-host-optimization-timings.csv) uses 1,482 qualifying cases per configuration, excluding rechecks. Each operation contributes equally after averaging its cases geometrically. Both compare earlier and revised kernels in the same study. Managed bytes cover the timing thread and exclude native buffers.
- **Hardware.** Windows used a Core i9-13900K. Linux used a Xeon Platinum 8269CY. AVX denotes a second Linux machine, a Xeon E5-2690 v2 without AVX2 or FMA. Function timings below use .NET 10 on Linux unless marked otherwise.

</details>

### 🎯 Parity & Fixes
- `np.evaluate` - twelve bugs found by a 64,000-tree differential review are fixed, each asserted with NumPy 2.5.4's answer.
  - A 0-d operand bound before an array no longer garbles a cast result (`np.evaluate(k * x, dtype: float32)` read the cast bytes as the array's own and gave `[3e-45, 6e-45, ...]`).
  - Generic method instantiations and delegates compiled from expression trees get their own `Call` kernels and signatures (`Call(F<long>)` ran `F<int>`'s kernel and a compiled lambda was refused).
  - `Input(i)` beside embedded arrays without an operand list is refused (it read the i-th embedded array).
  - `Average` accepts a weight per position on the selected axis and ignores unread operands when resolving the shape.
  - `Min` / `Max` along an empty axis raise NumPy's `ValueError` and `Mean` is NaN (they returned the fold's seed).
  - Axis and flat reductions check the shape of `out=` with NumPy's reduction texts and honour `casting=` (a (2, 4) `out` received four sums twice).
  - Nodes with no NumPy loop raise `TypeError`, and `np.real` / `np.imag` of a literal stay weak (`np.real(7) + uint8` is uint8).
  - `argmax` and `argmin` of text check the exact shape of `out=` and raise NumPy's error.
- Text to decimal parses the exact decimal on every route (`astype`, `np.array(texts, decimal)`, element stores, the `(decimal)` cast of a text scalar). "0.3" is 0.3 (it was 0.2999999999999999888977697537), "1.50" keeps its scale and `decimal.MaxValue`'s text parses (it raised `OverflowException`).
- A disposed array refuses every conversion out of it - the new casts, `(Array)`, `(string)` and the implicit `NDArray<T>` to `ArraySlice<T>`, `NDArray` to `NDMaskedArray` and to `NDExpr` - with `ObjectDisposedException` (they read whatever array reused the buffer). The scalar casts stay unchecked for speed.
- Machines without AVX or SIMD - float sums and means keep NumPy's pairwise tree (`np.nansum` of a long run of 1e20, 1, -1e20, ... is NumPy's 306), integer sums and products along an axis wrap at the integer's width (they accumulated in double, saturating on overflow and losing bits past 2^53), shifts and the polynomial helpers run their scalar loops, and `np.square` and `np.reciprocal` of a complex NaN keep NumPy's sign and payload.
- Scalar results follow NumPy's writeability rules. For example, `np.divmod` with one supplied output returns that same writable array and a read-only scalar for the other result when both inputs are zero-dimensional.
- `np.linspace` uses the runtime's vector width for float32 and float64 outputs. It rounds the product before adding the starting value and writes the exact stop when the endpoint is included and there are at least two samples.
- `a[mask] = value` reads a single value before writing, even when it comes from a view of `a`. The mask loop adapts to the processor's vector width and leaves unselected elements untouched.
- float16 `np.log` of a negative number or -inf (and of the int8 inputs that promote to float16) is NumPy's NaN `0xfe00` on Linux .NET 8, where `Half.Log` returned `0x7e00`.
- `np.tri` with a text dtype spells NumPy's `True` / `False` at the requested width (the dtype was reduced to its storage type).
- `np.isnan`, `np.isinf` and `np.isfinite` of an integer array with length-1 axes give the fresh result NumPy's C strides (an F-allocated (2, 1, 1) input passed its singleton strides on).
- `np.evaluate` - shared nodes, including calls to user code, are evaluated once. A large formula no longer doubles in size each time it reads the same subexpression twice.
  - On .NET 8 Arm64, comparing a shared Boolean mask with itself using `<` or `>` now returns false in every lane. A fused comparison could return the mask itself.
  - On .NET 8, the 128-bit path for signed and unsigned 64-bit multiplication preserves both halves of each value, including multiplication by a literal one.
  - A formula that calls user code keeps its original positional operands for the whole evaluation. Replacing a mask or weights in the caller's operand list during a callback leaves the current reduction unchanged.
  - A saved expression or compiled handle refuses a disposed array and uses the current dtype after `ReplaceData`. Unused positional operands no longer change the broadcast shape.
  - Reductions use the summation order, dtype and empty-axis rules of their `np.*` functions.
  - `NDExpr.IsClose` compares unsigned integers without wrapping the difference. `NDExpr.Select` finds one result dtype across all choices. Nested integer conditions keep their branches when the JIT inlines a comparison or a complement.
- `np.vectorize` calls a function returning several outputs once per input element. A counter or a random draw now gives all parts of the same call.
- `np.clip` promotes the values and both bounds together. With int8 values, a literal `1.5` and a float16 bound the result is float16 (it was float64).
- `np.result_type` of an int8 array and the literal `300` is int8. `np.select`, `np.choose` and `np.r_` follow NumPy's integer literal and overflow rules.
- `np.sum`, `np.mean`, `np.var` and `np.std` cast long rows one buffer at a time, preserving NumPy's rounding past 8,192 elements. Sums and means of real inputs with several NaNs preserve the selected NaN's sign and payload on the tested flat and last-axis scans, including Arm64 and the scalar fallback.
- `np.prod` and `np.nanprod` include the identity even for a single complex number, preserving NumPy's zero signs. `np.sign` and `np.cross` of complex numbers follow NumPy's magnitude and multiplication rules.
- `np.nan_to_num` leaves an infinity supplied as the replacement for a NaN alone. `np.quantile` and `np.percentile` with a 0-d `q` preserve a float16 or float32 input NaN's dtype and bits.
- `np.expm1` and `np.log10` near complex cancellation - all 60 Windows `expm1` discrepancies now match NumPy byte for byte. The eight Linux `log10` cases are within four ULP (up to 345 before).
- `np.nditer` in `K` order walks the right axis when only some operands are reversed. `np.logical_and`, `np.logical_or`, `np.logical_xor` and `np.power(x, 1)` preserve NumPy's output order.
- `ndarray.resize` works right after a view was dropped without `Dispose()`. When the buffer still counts as shared, `resize` asks the garbage collector whether anything uses it and refuses only while a view is in use, as NumPy does. 0.81.0 refused until a collection had run. Asking costs 0.16 ms or more, so dispose the views in a loop that resizes. In a Debug build .NET keeps a method's temporaries until it returns, so a view dropped by the method that resizes still counts there.
- `np.einsum` calls that sum nothing follow NumPy's own loop bit for bit. `-0.0 * 1.0` gives `0.0`, complex products are rounded one by one and three float16 operands are multiplied in float32.
- `array << matrix` and `array >> matrix` give a matrix. `np.array_repr`, `np.array_str` and `np.array2string` print a matrix as `matrix(...)` and a chararray without its trailing blanks.
- `np.gcd` and `np.lcm` name a C# number's class as NumPy does when they have no loop for the other operand (`_PyLongDType`, it was `Int32DType`).
- uint64 values from 2^63 on become float64 or float32 with a single rounding, as in NumPy. On .NET 8 they were rounded twice. `np.matmul` with a float operand, `np.arctan2` of two numbers, a uint64 number in `np.evaluate` and a list of numbers in `np.strings.mod` could be off by the last digit, and `np.mean` along an axis too on a CPU without AVX2.
- **NumSharp.Interop.OpenBLAS** - `np.dot`, `np.inner` and the other products keep a copied or cast operand alive until the native call returns. A collection during a product with a reversed input could silently change the answer.
- `NDArray` - one finalizer per owned buffer, none per view. `Dispose()` still releases a reference immediately. With eight threads creating transpose views under workstation GC, throughput rose from 1,870 to 61,650 views per millisecond.

### 🧰 Testing & Tooling
- The first review added `[OpenBugs]` reproductions for library, analyzer and build issues. The later expression review added 80 checks for shared values, layout, lifetimes, error handling and code generation. The resolved cases now run as regression tests.
- **NumSharp.Build** - `NDW032` warns when C# computes an array expression before `np.evaluate` sees it. Write `np.evaluate((NDExpr)a * b + c)` to fuse the multiply and add.
- The expression oracle includes 22,024 statement cases covering reductions inside formulas, several results, neighbours and recurrences. The tests also run expressions printed as Python against NumPy 2.5.4.
- CI replays the oracle at every CPU level its machines can reach - AVX-512, AVX2 at 256 and 128 bits, AVX, SSE4.2, SSE2 and no SIMD on x64, and no SIMD on Arm64. 17,011 new cases have rows long enough for every vector loop.
- The SIMD audit covers 8,547 public overloads and exercises 60,065 cases per target. The [performance records](https://github.com/SciSharp/NumSharp/tree/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans) include the paired timings, input layouts, CPU modes and oracle outcomes.
- The final sorting checks cover 10,778 cases per host and runtime. All 601 new checks match exactly. Existing differences include error text, unstable signed-zero ties and unsupported non-native byte order.
- The final sorting build passed 332 sorting tests with SIMD on and 332 with it off on each host and runtime. The full oracle had no failures on .NET 8 or 10, with 362 passed and one skipped on Windows, 323 passed and 40 skipped on AVX Linux.

### 💥 Breaking Changes
- Custom backends that derive from `TensorEngine` must implement or inherit `CumulativeSum` and `CumulativeProd`. Both take `x`, `axis`, `dtype`, `@out` and `include_initial`.
- Rebuild compiled consumers of the changed `NDExpr` reductions, `NDExpr.IsClose`, `CompiledExpression.Evaluate`, `np.mod` and `np.remainder` overloads. Optional arguments can keep a source call valid while changing its binary signature.
- Custom `NDExpr` subclasses now pass their symbolic definition to `base(definition)`. Use `NDExpr.Sum` and `NDExpr.Average` in place of direct construction of reduction nodes.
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
- C# numbers without an array are NumPy scalars under NEP 50. `int`, `long`, `double` and `Complex` count as Python's numbers, `2.5f` as `np.float32(2.5)` and `(short)3` as `np.int16(3)`. `np.square(100000)` is 10000000000 in int64 (it was 1410065408 in int32), `np.add(2.5f, 1)` is float32 (it was float64) and `np.equal(0.1f, 0.1)` is True (it was False). A number beside an array is unchanged.
- `np.mod(NDArray, float)` and `np.remainder(NDArray, float)` are removed, so `np.mod(ints, 3)` keeps the integer dtype (it was float64). A call with a `float` still compiles.
- Comparing an array with `null` follows Python's `None`. `a == null` is False for each element (it was a single False), `a < null` raises `TypeError` (it was False) and `np.equal(a, null)` answers per element (it threw `NullReferenceException`). Check a variable with `a is null`.
- `np.evaluate` computes both values of a choice for every element, as NumPy's statements do. This covers `np.where`, `np.select`, `NDExpr.Where`, `If`, `Switch`, `Coalesce` and the others. An integer raised to a negative power raises even where it is not chosen, and a delegate runs for every element. Guard the value first, as in `np.where(e >= 0, np.power(b, np.where(e >= 0, e, 0)), 0)`. A `where=` of the call masks only the last operation.
- An operator in an expression belongs to the class of its operands. `(NDExpr)m * q` over a matrix is the matrix product (it was the product of the elements) and `(NDExpr)t * 2` over a chararray repeats its text (it raised `TypeError`). Use `NDExpr.Multiply(m, q)` for the elements. An expression over a matrix returns a matrix (it returned a plain array).

</details>
