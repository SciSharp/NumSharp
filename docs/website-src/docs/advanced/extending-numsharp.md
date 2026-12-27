# Extending NumSharp

NumPy is extended through its **C-API**: you write a C extension module to create and consume `ndarray`s, hand-code a custom ufunc in C, or subtype the array in C. NumSharp has **no C-API** - `NumSharp.Core` is 100% managed C# - and it does not need one. You extend it in managed code, and you still reach SIMD speed, because the hot loops are generated as IL at runtime rather than compiled from C ahead of time.

This page maps the extension seams along two axes: the **API surface** - add your own `np.*` functions and `NDArray` methods with C# 14 extension members - and the **computation** - custom kernels, fused ops, or a replacement backend. Each seam has a dedicated deep-dive; this is the map.

<!-- Tests: NumSharp.Tests.Documentation.AdvancedExtendingDocTests - the executable code examples on this page are asserted in test/NumSharp.Tests/Documentation/AdvancedExtendingDocTests.cs. Section → method:
     API surface (C# 14 extension members) → CSharp14_ExtensionMembers_ExtendNpAndNDArray (net10.0 only)
     1. Write your own element loop → TypedIteration_NditerAndChunks; Unsafe_SpanAndPointer
     2. Compose a custom op with np.evaluate → FusedExpressions_Evaluate
     7. Turn on threaded kernels → Multithreading_Toggle
     (Sections 3-6 - NDIter / IL generation / the backend seam / NumSharp.Build - are conceptual or covered by the NDIter, il-generation and numsharp-build-compiler pages.) -->

---

## The seams at a glance

| You want to… | Use | NumPy C-API analog |
|--------------|-----|--------------------|
| Add `np.*` functions / `NDArray` methods that read like built-ins | C# 14 extension members in `namespace NumSharp` | - (NumPy can't cleanly extend `np`) |
| Loop over elements yourself, fast, unboxed | `np.nditer<T>` / `np.nditer_chunks<T>` / `nd.Unsafe` | iterate a buffer via `NpyIter` / `PyArray_DATA` |
| Compose a custom elementwise/reduction op with no temporaries | `np.evaluate` / `NDExpr` | write a custom ufunc |
| Drive multi-operand, broadcasting, buffered traversal | `NDIter` | the `NpyIter` C iterator |
| Emit a specialized SIMD kernel at runtime | `ILKernelGenerator` / `DirectILKernelGenerator` | a hand-written C inner loop |
| Swap the compute backend (e.g. native BLAS) | `TensorEngine.Blas` (`IBlasBackend`) | link a different C/Fortran library |
| Weave ownership/lifetime at build time | `NumSharp.Build` | - (no analog) |
| Turn on threaded kernels | `np.multithreading` | OpenMP in a C loop |

---

## Add to the API surface with C# 14 extension members

The seams below extend *computation*. To extend the **callable surface** - add your own `np.*` functions or `NDArray` methods and properties that read exactly like built-ins - use **C# 14 extension members** and declare them in the `NumSharp` namespace. Every NumSharp consumer already has `using NumSharp;` in scope, so your additions appear on `np` and `NDArray` with no extra import:

```csharp
namespace NumSharp;   // the key move: your extensions land next to np and NDArray

public static class MyNumSharpExtras
{
    // Static extension members on the `np` static class → new np.* functions
    extension(np)
    {
        public static NDArray sumsq(NDArray a) => np.sum(a * a);
    }

    // Instance extension members on NDArray → new methods and properties
    extension(NDArray a)
    {
        public NDArray doubled() => a * 2.0;
        public double  total    => (double)np.sum(a);
    }
}
```

Any code with `using NumSharp;` now calls them as if they shipped with the library (verified end-to-end on the .NET 10 SDK):

```csharp
var x = np.array([1.0, 2.0, 3.0, 4.0]);
np.sumsq(x);      // 30.0        ← static extension on np
x.doubled();      // [2. 4. 6. 8.] ← instance extension method
x.total;          // 10           ← instance extension property
```

**What C# 14 adds here.** Before C# 14, an extension could only be an *instance method* (`this NDArray a`) - you could add `x.doubled()`, but not `np.sumsq(...)` and not a `x.total` *property*. C# 14 `extension(...)` blocks lift both limits:

- **`extension(np) { public static … }`** - static members on a **static class**, so `np.your_func(...)` becomes possible. NumPy users cannot cleanly add to the `np` namespace at all (they monkeypatch or ship a separate module); here a ported `np.your_func` call compiles and reads native.
- **`extension(NDArray a) { … }`** - instance **methods and properties**, so `x.total` is a real property (not `x.total()`).
- **`extension(NDArray) { public static … }`** - static members on the `NDArray` *type*, e.g. a custom `NDArray.FromWhatever(...)` factory.

**Requirements & notes:**

- Needs the **.NET 10 SDK** (C# 14). Set `<LangVersion>14</LangVersion>` (or `latest`) if your project doesn't already default to it - extension members are a language feature, so the *target framework* can still be `net8.0`.
- Declaring the class in `namespace NumSharp` is what makes the members resolve through the consumer's existing `using NumSharp;`, so ported code reads identically. Use your own namespace instead if you'd rather they appear only where *that* namespace is imported.
- Extensions are **purely additive and compile-time** - no runtime cost, no fork of NumSharp, and they live in *your* assembly. They can call any public `np.*`/`NDArray` API, so they compose with every compute seam below.
- When printing an `NDArray` in a quick test, use interpolation (`$"{nd}"`) or a bare `Console.WriteLine(nd)` - `"label " + nd` binds NumSharp's implicit `string → NDArray` conversion and the `+` *operator*, not string concatenation.

---

## Derive NDExpr and extend both APIs

Use a **static extension** to give a computation a convenient name. Choose a **subclass** when the operation should also have a type you can recognize during graph inspection or a reverse rule of its own. A typed operation can offer both APIs.

For example, the squared norm of a vector is the sum of its squared elements. Put the following declarations in `ExpressionExtensions.cs` in your application. Importing `MyMath` brings both sets of static members into scope.

```csharp
using NumSharp;
using NumSharp.Backends.Iteration;

namespace MyMath;

public sealed class SquaredNormExpr(NDExpr x)
    : NDExpr(NDExpr.Sum(NDExpr.Square(x))) { }

public static class ExpressionExtensions
{
    extension(NDExpr)
    {
        public static NDExpr SquaredNorm(NDExpr x) => new SquaredNormExpr(x);
    }

    extension(np)
    {
        public static NDExpr squared_norm(NDExpr x) => NDExpr.SquaredNorm(x);
        public static NDArray squared_norm(NDArray x) => np.evaluate(NDExpr.SquaredNorm(x));
    }
}
```

The argument's compile-time type selects the overload. In `Program.cs`, keep the input as an `NDExpr` when you want to compose, compile or differentiate the result.

```csharp
using System;
using NumSharp;
using NumSharp.Backends.Iteration;
using MyMath;

using var data = np.array(new[] { 1.0, 2.0, 3.0 });
using var eager = np.squared_norm(data);             // NDArray, 14.0

NDExpr x = data;
NDExpr loss = np.squared_norm(x);                    // symbolic SquaredNormExpr
using var value = loss.Compile().Evaluate();          // 14.0
using var dx = loss.Backward(x)[0];                   // [2. 4. 6.]

var plan = NDExpr.SquaredNorm(NDExpr.Input(0)).Compile(NPTypeCode.Double);
using var other = np.array(new[] { 3.0, 4.0 });
using var result = plan.Evaluate(new[] { other });    // 25.0
```

For a method alone, the body of `NDExpr.SquaredNorm` can simply return `NDExpr.Sum(NDExpr.Square(x))`.

### Customize the reverse pass

The protected `NDExpr(NDExpr definition)` constructor accepts the symbolic computation. The subclass can read it through `Definition`, and code walking the graph sees it at `OperandAt(0)`. Keep this graph immutable. The compiler expands it before dtype inference, caching and kernel selection. A repeated subexpression still shares its computation. The original subclass instance remains available through `CompiledExpression.Expression`.

By default, gradients flow through the definition unchanged. To reverse the gradient on one path, add this class to `ExpressionExtensions.cs` in the same namespace.

```csharp
public sealed class ReverseGradient(NDExpr x) : NDExpr(x)
{
    protected override NDExpr PropagateGradient(NDExpr upstream) => -upstream;
}
```

Use it in `Program.cs` with the same `x`.

```csharp
var reversedLoss = NDExpr.SquaredNorm(new ReverseGradient(x));
using var reversed = reversedLoss.Backward(x)[0];    // [-2. -4. -6.]
```

The forward value stays 14. The reverse pass combines incoming gradients before calling the override. Its argument has the shape of the node's value. Return a symbolic contribution, or `null` to stop this path. The reverse pass then differentiates the definition, so include each derivative only once. For a separate derivative per input, use [`NDExpr.CustomGradient`](../NDIter.md#inspecting-and-differentiating-graphs) inside the definition.

`Gradient`, `Vjp` and `Backward` capture the variable order before calling your rules. Each rule runs on the calling thread while the derivative graph is built. Evaluating a compiled derivative reuses that graph. If several threads differentiate the same graph, their calls can overlap, so keep mutable callback state local to each call.

Contributions are converted to the variable's floating dtype before paths are added. For example, two rules that each return a true mask element contribute a total of 2 at that position.

Inside `NDExpr.Scan`, a reverse rule sees the value of `Definition` at the current step. For example, suppose the definition is `NDExpr.Prev + x` and the override returns `upstream * Definition`. For input `[1, 2, 3]` and initial value zero, the scan produces `[1, 3, 6]`. Differentiating the sum with that custom rule gives `[22, 21, 6]`. Working backwards, the last step contributes 6, the middle step contributes `3 * (1 + 6)`, and the first contributes `1 * (1 + 21)`. A rule may clip the gradient of its step, take its sign or ignore it. Reducing it raises `NotSupportedException`, because one step does not have the others' gradients.

A scan rule can return another subclass or use `NDExpr.StopGradient`. Later derivatives honor those rules, or raise `NotSupportedException` where they would have to ask a rule for a part of its gradient. Two clipped parts are not the clipped sum. Use the original symbolic inputs, `Definition` or `NDExpr.Prev` to refer to step values. Introducing a new `NDExpr.Input(i)` in a reverse rule raises `NotSupportedException`.

A callback can evaluate the same compiled expression again. Each call has its own working storage. Keep shared input arrays alive and use separate output buffers for concurrent writes.

The subclass contract is symbolic. Use `NDExpr.Call` in a definition for a scalar function that needs your own code. An override of the low-level IL emission methods does not replace the definition used by `np.evaluate`.

Run the complete example from the repository root with the .NET 10 SDK.

```bash
dotnet run -c Release --file examples/NDExprExtensions.cs
```

---

## 1. Write your own element loop

The lowest-friction extension point: iterate the array's elements in C# and do whatever you like. Prefer the **typed, unboxed** iterators - they yield `ref T` (or a `Span<T>` per chunk) straight into the array's memory, write-through, with no allocation:

```csharp
// element-wise, by reference - writes land in the array
foreach (ref double x in np.nditer<double>(a, writeable: true))
    x = MyTransform(x);

// chunk-wise - a Span<T> per inner loop, ideal for TensorPrimitives / your own SIMD
foreach (Span<double> chunk in np.nditer_chunks<double>(a, writeable: true))
    System.Numerics.Tensors.TensorPrimitives.Multiply(chunk, 2.0, chunk);
```

These walk **any layout** (contiguous, strided, transposed, reversed, broadcast) in memory order, and are 40–250× faster than a boxed per-element loop. For the raw pointer (your own unsafe kernel), use `nd.Unsafe`:

```csharp
Span<double> s = a.Unsafe.Span<double>();     // zero-copy, C-contiguous
double* p      = a.Unsafe.Pointer<double>();  // element 0; walk with a.strides
```

See [Iterating & Enumerating](../iterating-and-enumerating.md) for the full set (`flat`, `ndindex`, `ndenumerate`, `.NET` interop) and the lifetime rules for `nd.Unsafe`.

---

## 2. Compose a custom op with `np.evaluate` / `NDExpr`

The managed analog of "write a custom ufunc" is to build an **expression tree** and let NumSharp compile it into one fused pass - every elementwise node runs inside a single inner loop, reading each operand once and allocating no intermediates:

```csharp
// a fused (a*b + c) with no temporary arrays:
NDArray r = np.evaluate((NDExpr)a * b + c);

// a fused reduction - sum(a*b) in one pass, no temp:
NDArray s = np.evaluate(NDExpr.Sum((NDExpr)a * b));

// call your own scalar function per element inside the fused loop:
NDArray t = np.evaluate(NDExpr.Call((double x) => MyScalarFn(x), a));   // the function first, then its operands
```

`np.evaluate` compiles **once per (tree structure, input dtype signature)** and caches, so building the tree inside a loop is cheap. Per-node dtypes follow the same NEP 50 rules as the built-in ufuncs. Printing an expression shows the NumPy statement it stands for (`a0 * a1 + a2`), ready to run beside NumPy. This is NumSharp's equivalent of `numexpr` and the closest thing to authoring a ufunc - see the fused-expressions section of [Universal functions](../fundamentals/ufuncs.md).

> A function can capture what it needs, written where you use it: all closures of one lambda run the same compiled kernel, each over its own captures.

---

## 3. Drive `NDIter` for a full custom kernel

For a kernel that needs broadcasting, multiple operands, buffered casting, or reductions - the jobs NumPy solves with the `NpyIter` C-API - NumSharp exposes `NDIter`, the same iterator its own engine uses. It handles C/F/A/K order, broadcasting, external loops, buffering, casting, masks, and synchronized traversal. This is the seam to reach for when the typed iterators above are too simple:

```csharp
using var it = np.nditer(new[] { a, b, null }, ...);   // allocate an output operand
// drive the inner loop; write into operand 2
```

See [NDIter (Kerneling NDArray)](../NDIter.md) for the full contract, and note the disposal rules (`NDIter` owns unmanaged state - use `using`).

---

## 4. Emit a specialized SIMD kernel (IL generation)

NumSharp reaches C-speed without C by generating kernels as IL at runtime via `System.Reflection.Emit`, with SIMD (V128/V256/V512) chosen at startup. Two generators split by contract:

- **`DirectILKernelGenerator`** - whole-array kernels (the kernel walks dimensions/strides itself). Carries most elementwise, reduction, scan, cast, and selection kernels.
- **`ILKernelGenerator`** - per-chunk kernels driven as an `NDIter` inner loop (NumPy's `PyUFuncGenericFunction` model).

You rarely emit kernels by hand - the engine does it for the built-in ops - but understanding which generator owns a kernel is how you add one to the engine. See [IL Generation](../il-generation.md).

---

## 5. Replace the compute backend (`TensorEngine.Blas`)

The heaviest extension: change *which* implementation computes an operation. NumSharp exposes a settable seam on the engine - `TensorEngine.Blas`, an `IBlasBackend` - so an optional package can route products and factorisations through a native library while everything else stays managed. This is how `NumSharp.Interop.OpenBLAS` makes `np.dot`/`np.matmul` byte-identical to NumPy. Writing your own backend is a matter of implementing `IBlasBackend` and assigning the property. This is covered in full in [Native code & backends](native-backends.md).

`np.linalg` has a second property on the same engine, `TensorEngine.Linalg` (a `LinalgEngine`, by default `DefaultLinalgEngine`): NumPy's `numpy.linalg` statements around ten kernels (`CholeskyKernel`, `SvdKernel`, ...) that ask `Blas`. A LAPACK library needs only `Blas`. To compute a factorisation another way while NumPy's argument checks, dtype rules and result layouts stay, derive from `DefaultLinalgEngine`, override its `protected virtual` kernel, and assign the instance to `TensorEngine.Linalg`; assigning `null` restores the default. Both properties sit on the cached engine, so an assignment reaches arrays that already exist.

`np.fft` has the third, `TensorEngine.Fft` (an `FftEngine`, by default `DefaultFftEngine`): NumPy's `numpy.fft` statements around three kernels, `C2CKernel`, `R2CKernel` and `C2RKernel`, that run NumSharp's managed pocketfft port. To compute the transforms with MKL, FFTW or cuFFT while NumPy's length, norm, axis and `out=` checks and the N-D, real and Hermitian compositions stay, derive from `DefaultFftEngine`, override the kernels, and assign the instance to `TensorEngine.Fft`; `null` restores the default.

---

## 6. Weave lifetime at build time (`NumSharp.Build`)

`NumSharp.Build` is a Roslyn-based source weaver/analyzer package that enforces `NDArray` ownership and disposal at compile time (the `[NDScoped]` family of rules). It is the tooling seam for authoring NumSharp-consuming code correctly - see [NumSharp.Build Compiler](../numsharp-build-compiler.md).

---

## 7. Turn on threaded kernels

NumSharp kernels are **single-threaded by default** (deterministic, no oversubscription). Opt into threaded kernels explicitly:

```csharp
np.multithreading(enabled: true, max_threads: 8);
```

Use this for large, embarrassingly-parallel workloads; leave it off for latency-sensitive or already-parallel callers.

---

## Common patterns

### A custom elementwise transform, fastest first

```csharp
// Preferred: fused, no temporaries, cached kernel
var y = np.evaluate(NDExpr.Call(Math.Tanh, (NDExpr)x * 2.0));   // a method group binds without a cast

// Or: unboxed loop when the logic doesn't fit an expression
foreach (ref double v in np.nditer<double>(x, writeable: true))
    v = CustomActivation(v);
```

### Hand the buffer to `TensorPrimitives` (BCL SIMD)

```csharp
foreach (Span<float> c in np.nditer_chunks<float>(x, writeable: true))
    TensorPrimitives.Sigmoid(c, c);
```

### A drop-in native backend

```csharp
OpenBlasEngine.Enable();     // reference NumSharp.Interop.OpenBLAS; products now route to OpenBLAS
```

---

## Troubleshooting

### "How do I wrap a C# function into a broadcasting op? (`np.vectorize` / `np.frompyfunc`)"
Both exist. `np.vectorize((int a, int b) => a > b ? a - b : a + b)` returns a `Func<NDArray, NDArray, NDArray>` that reads like NumPy's `vfunc(a, b)` and broadcasts element-wise; a tuple-returning delegate (multi-output) or a gufunc `signature:` returns a `Vectorized` object you call with `.Call(...)` / `.CallMany(...)`. `np.frompyfunc(func, nin, nout)` is the typed sibling (NumSharp has no object dtype, so it produces typed arrays). The element-wise path is a fused `np.evaluate` + `NDExpr.Call` pass - a C# delegate call is ~50–100× cheaper than NumPy's per-element Python call, so it beats NumPy's for-loop `vectorize` by 3–30×. For a hot inner loop, drop to `np.evaluate` with `NDExpr.Call` or an `np.nditer<T>` loop directly.

### "My `np.evaluate` recompiles every call"
An expression is compiled once per form and dtypes. Its arrays, its numbers and the variables a lambda captures may change from call to call. A form that has not been seen before compiles: a sum whose number of terms grows, for example, or an integer that divides or shifts (`x % k`, `x << k`), because dividing by a number that the compiler knows is two to six times faster. Pass such a `k` as a 0-d `NDArray` when it changes (`NDArray.Scalar(k)`).

### "`nd.Unsafe.Span<T>()` threw"
The Span/Memory/Bytes views require C-contiguity, the exact dtype, and ≤ `int.MaxValue` elements. Use `Pointer<T>()` + `nd.strides` for non-contiguous or huge arrays. See [Iterating & Enumerating → .NET interop](../iterating-and-enumerating.md).

---

## API reference

| Seam | Entry points |
|------|--------------|
| API-surface extension (C# 14) | `extension(np) { public static … }` / `extension(NDArray a) { … }` in `namespace NumSharp` |
| Typed iteration | `np.nditer<T>`, `np.nditer_chunks<T>`, `np.flat<T>`, `nd.Unsafe.{Span,Memory,Bytes,Pointer}<T>` |
| Fused expressions | `np.evaluate`, `NDExpr.{Arr,Sum,Prod,Min,Max,Mean,Call}`, `expr.Compile()` |
| General iterator | `np.nditer`, `NDIter` |
| IL kernels | `ILKernelGenerator`, `DirectILKernelGenerator` |
| Backend seam | `TensorEngine.Blas` (`IBlasBackend`), `ISlidingDotBackend` |
| Build weaver | `NumSharp.Build` (`[NDScoped]`) |
| Threading | `np.multithreading(enabled, max_threads)` |

---

## Related reading

- [Native code & backends](native-backends.md) - the `IBlasBackend` seam in full.
- [Under the hood - internals](under-the-hood.md) - the memory model your kernels run over.
- [NDIter (Kerneling NDArray)](../NDIter.md) · [IL Generation](../il-generation.md) · [NumSharp.Build Compiler](../numsharp-build-compiler.md) · [Iterating & Enumerating](../iterating-and-enumerating.md).
- [Universal functions](../fundamentals/ufuncs.md) - the ufunc model these seams extend.
- [Using NumPy C-API](https://numpy.org/doc/stable/user/c-info.html) - the upstream article this converts.
