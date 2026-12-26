<p align="center">
  <a href="https://github.com/SciSharp/NumSharp">
    <img src="docs/website-src/images/numsharp.icon.svg" alt="NumSharp" width="96" height="96">
  </a>
</p>

<h1 align="center">NumSharp</h1>

<p align="center">
  <strong>NumPy for .NET</strong>
</p>

<p align="center">
  <a href="https://www.nuget.org/packages/NumSharp"><img alt="NuGet" src="https://img.shields.io/nuget/v/NumSharp.svg"></a>
  <a href="https://www.nuget.org/packages/NumSharp"><img alt="NuGet downloads" src="https://osscdn.nucs.workers.dev/numsharp-downloads-BlFBRHRBTF.svg"></a>
  <a href="https://github.com/SciSharp/NumSharp/actions/workflows/build-and-release.yml"><img alt="Build" src="https://github.com/SciSharp/NumSharp/actions/workflows/build-and-release.yml/badge.svg"></a>
  <a href="https://github.com/SciSharp/NumSharp/actions/workflows/docs.yml"><img alt="Docs" src="https://github.com/SciSharp/NumSharp/actions/workflows/docs.yml/badge.svg"></a>
  <a href="https://scisharp.github.io/NumSharp/docs/benchmarks-dashboard.html"><img alt="Benchmarks" src="https://img.shields.io/badge/benchmarks-dashboard-0e7490.svg"></a>
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/github/license/SciSharp/NumSharp.svg"></a>
</p>

<p align="center">
  NumSharp is a native .NET array library with a NumPy-shaped API: <code>NDArray</code>,
  broadcasting, slicing views, dtype-aware <code>np.*</code> functions, unmanaged storage,
  and runtime-generated kernels with cpu-acceleration for performance-sensitive numerical code.
</p>

<p align="center">
  The compatibility target is <strong>NumPy 2.x</strong>. When NumSharp behavior and
  NumPy behavior differ, NumPy is treated as the source of truth and aligns.
</p>

## What Is NumSharp?

NumSharp lets C# and F# code use a NumPy-like programming model without embedding
CPython. It is intended for scientific computing, numerical utilities, machine
learning infrastructure, and projects that want NumPy-style array operations in
ordinary .NET code.

NumSharp's edge is utilizing the power of [C#'s dynamic IL generation](https://scisharp.github.io/NumSharp/docs/il-generation.html) and [fused kernels](https://scisharp.github.io/NumSharp/docs/NDIter.html) translating to assembly generated with [JIT optimizations](https://learn.microsoft.com/en-us/dotnet/standard/managed-execution-process#compilation-by-the-jit-compiler) and [SIMD CPU acceleration](https://en.wikipedia.org/wiki/Hardware_acceleration).
This edge leads the design of NumSharp's backend and by that to higher performance mark than NumPy on many functions as can be seen in [Performance](#performance-1).

NumSharp focuses on:

- NumPy-shaped API names and behavior.
- N-dimensional arrays with shape, stride, offset, and view metadata.
- Broadcasting without materializing repeated values.
- Dtype-aware math, comparisons, reductions, random sampling, and formatting.
- NumPy's text dtypes and string operations, `chararray` included.
- Runtime IL generation and SIMD fast paths where layout and dtype allow it.

<p align="left">
  <a href="https://scisharp.github.io/NumSharp/docs/NDArray.html">Click here to see code <strong>Getting Started</strong></a>
</p>

<p align="center">
  <a href="https://scisharp.github.io/NumSharp/docs/microgpt.html">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="docs/website-src/images/microgpt-side-by-side-dark.png">
      <img alt="Karpathy's microgpt.py beside its C# translation on NumSharp, statement for statement: the Adam update, softmax and rmsnorm, one attention head, and the forward pass, loss and backward pass of a training step" src="docs/website-src/images/microgpt-side-by-side-light.png">
    </picture>
  </a>
</p>

<p align="center">
  <strong>Karpathy's <a href="https://gist.github.com/karpathy/8627fe009c40f57531cb18360106ce95">microgpt.py</a>, line for line in C#.</strong>
  Same data, same random numbers, the same output byte for byte.
  <a href="https://scisharp.github.io/NumSharp/docs/microgpt.html">See both files side by side</a>
</p>

## Features

### The array

- **NumPy-style `NDArray`** - N-dimensional arrays with shape, strides, offsets,
  slicing, and view semantics. Start with [NDArray fundamentals](https://scisharp.github.io/NumSharp/docs/intro.html)
  and [NDArray](https://scisharp.github.io/NumSharp/docs/NDArray.html).
- **Broadcasting** - NumPy-style shape expansion without materializing repeated
  values. See [Broadcasting](https://scisharp.github.io/NumSharp/docs/broadcasting.html).
- **NumPy's memory layouts** - C and Fortran order throughout (`order: 'C'`, `'F'`, `'A'`,
  `'K'`), and ufunc and reduction results come back with the strides NumPy gives them. See
  [Memory layout](https://scisharp.github.io/NumSharp/docs/compliance.html#memory-layout-strides-and-views).
- **Dtype-aware operations** - 15 core dtypes with NumPy-oriented promotion and
  conversion behavior. See [Dtypes](https://scisharp.github.io/NumSharp/docs/dtypes.html) and
  [NumPy compliance](https://scisharp.github.io/NumSharp/docs/compliance.html).
- **Strings and character arrays** - NumPy's fixed-width `S` / `U` and variable-width
  `StringDType` arrays with missing values, all of `np.strings`, the `np.@char` module and
  `chararray` (`NDCharArray`). See [Strings, bytes and chararrays](https://scisharp.github.io/NumSharp/docs/fundamentals/strings-and-bytes.html).

### NumPy's modules

- **96% of NumPy 2.x** - 538 of the 559 APIs in NumPy 2.5.4's catalog: creation, manipulation,
  math, reductions, statistics, sorting, sets, logic, I/O and formatting. Browse the [coverage dashboard](https://scisharp.github.io/NumSharp/docs/coverage-support-dashboard.html)
  and the [API reference](https://scisharp.github.io/NumSharp/api/index.html).
- **Linear algebra, FFT, polynomials and more** - `np.linalg` (its factorizations through
  [NumSharp.Interop.OpenBLAS](https://scisharp.github.io/NumSharp/docs/interop/openblas.html)), all 18 functions of `np.fft`,
  `np.polynomial` with its six bases and series classes, `np.einsum` with `np.einsum_path`,
  `np.matrix` as `NDMatrix`, and NumPy's index tricks and grids (`np.r_`, `np.c_`, `np.ix_`,
  `np.s_`, `np.mgrid`, `np.ogrid`, `np.meshgrid`).

### Performance

- **Generated IL and SIMD kernels** - Runtime-specialized kernels, powered by CPU acceleration,
  for supported dtype and layout combinations. See [IL generation](https://scisharp.github.io/NumSharp/docs/il-generation.html).
- **Fused expressions** - `np.evaluate((NDExpr)a * b + 2)` runs a whole expression, reductions
  included, as one pass over the data with no temporary arrays, with NumPy's dtypes and values.
  It runs on NDIter, NumPy's iterator design. See [NDIter](https://scisharp.github.io/NumSharp/docs/NDIter.html).
- **Tracked performance reports** - Release snapshots with dashboard summaries,
  raw reports, and subsystem matrices. See the
  [benchmark dashboard](https://scisharp.github.io/NumSharp/docs/benchmarks-dashboard.html).

## Integrations

NumSharp arrays cross into the Python, .NET and native libraries around them, without a copy
wherever the other side can share memory. Each color names the package that brings the
integration, and the [Interoperability](https://scisharp.github.io/NumSharp/docs/interop/index.html)
pages document every bridge: what crosses as a view, what crosses as a copy, and who frees the memory.

<p align="center">
  <a href="https://scisharp.github.io/NumSharp/docs/interop/index.html">See all interoperabilities</a>
</p>

<p align="center">
  <a href="https://scisharp.github.io/NumSharp/docs/interop/index.html"><img alt="NumSharp at the center of its integrations: NumPy, PyTorch, pandas, SciPy, scikit-learn, Matplotlib, Pillow, OpenCV, PyArrow and polars through NumSharp.Interop.pythonnet; ONNX Runtime, ML.NET, System.Numerics.Tensors, TorchSharp, System.Drawing and Numpy.NET in .NET; OpenBLAS; .npy and .npz files" src="docs/website-src/images/integrations.svg"></a>
</p>

## Features Support and Implementation Map

[NumSharp's Coverage & Support Dashboard](https://scisharp.github.io/NumSharp/docs/coverage-support-dashboard.html) is presenting the full implementation
roadmap to complete 100% NumPy porting with an explorer allowing you to quickly check your favorite functions!

<p align="center">
  <a href="https://scisharp.github.io/NumSharp/docs/coverage-support-dashboard.html"><img alt="NumSharp API coverage surface scoreboard" src="docs/website-src/images/coverage-support-surface-scoreboard.png" height="320"></a>
  <a href="https://scisharp.github.io/NumSharp/docs/coverage-support-dashboard.html"><img alt="NumSharp API coverage capability map" src="docs/website-src/images/coverage-support-capability-map.png" height="320"></a>
</p>

## Performance

[NumSharp benchmarks](https://scisharp.github.io/NumSharp/docs/benchmarks-dashboard.html) are published as tracked release snapshots, not ad hoc
numbers. The latest checked-in snapshot compares NumSharp with NumPy 2.4.2
across the operation matrix, supported dtypes, three size tiers, and the NDIter,
layout, operand, cast, and fusion subsystems.

<p align="center">
  <a href="https://scisharp.github.io/NumSharp/docs/benchmarks-dashboard.html"><img alt="NumSharp benchmark dashboard" src="docs/website-src/images/benchmark-dashboard.png" height="320"></a>
  <a href="https://scisharp.github.io/NumSharp/docs/benchmarks-dashboard.html"><img alt="NumSharp benchmark function explorer" src="docs/website-src/images/benchmark-function-explorer.png" height="320"></a>
</p>

## Build, Test and Install
Install the core package:

```bash
dotnet add package NumSharp
```

Use familiar NumPy-style calls:

```csharp
using NumSharp;

var a = np.arange(12).reshape(3, 4);
var window = a[":, 1::2"];

Console.WriteLine(window);
Console.WriteLine(np.sum(window, axis: 0));
```

For Python readers, the intended shape is deliberately close:

```python
import numpy as np

a = np.arange(12).reshape(3, 4)
window = a[:, 1::2]
print(window.sum(axis=0))
```

Build:

```bash
dotnet build test/NumSharp.Tests/NumSharp.Tests.csproj --configuration Release
```

Run the normal CI-style unit test filter:

```bash
dotnet test test/NumSharp.Tests/NumSharp.Tests.csproj \
  --configuration Release \
  --no-build \
  --framework net8.0 \
  --filter "TestCategory!=OpenBugs&TestCategory!=HighMemory"
```

CI runs on Windows, Linux, and macOS for `net8.0` and `net10.0`.

## Related Projects

If you need to call the full CPython NumPy runtime from .NET, including Python
extension modules NumSharp does not implement, see
[Numpy.NET](https://github.com/SciSharp/Numpy.NET). NumSharp is a native .NET
implementation with a NumPy-shaped API; Numpy.NET bridges into Python.

## License

NumSharp is released under the [Apache License 2.0](LICENSE).

NumSharp is part of the [SciSharp](https://github.com/SciSharp) ecosystem for
machine learning, mathematics, science, and engineering on .NET.
