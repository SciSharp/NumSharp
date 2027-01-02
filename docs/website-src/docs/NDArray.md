# NumSharp's ndarray is NDArray!

NumPy's central type is `numpy.ndarray`. NumSharp's is `NDArray`. If you know one, you know the other - same concept, same memory model, same semantics, same operator behavior, ported to .NET idioms. This page is the quick tour: what `NDArray` is, how to make one, how to read and modify it, how it compares to `numpy.ndarray`, and where the two diverge because C# is not Python.

---

## Anatomy

An `NDArray` is three things glued together:

```
NDArray              ← user-facing handle (the type you work with)
├── Storage          ← UnmanagedStorage: raw pointer to native memory
├── Shape            ← dimensions, strides, offset, flags
└── TensorEngine     ← dispatches operations (DefaultEngine by default)
```

- **Storage** holds the actual bytes in unmanaged memory (not GC-allocated). This beat every managed alternative in benchmarking and is what makes SIMD and zero-copy interop practical.
- **Shape** is a `readonly struct` describing how the 1-D byte block is viewed as N-D. It knows dimensions, strides, offset, and precomputed `ArrayFlags` (contiguous, broadcasted, writeable, owns-data).
- **TensorEngine** is where `+`, `-`, `sum`, `matmul`, etc. actually run. Different engines can plug in (GPU/SIMD/BLAS); the default is pure C# with IL-generated kernels.

You rarely touch Storage or TensorEngine directly - `NDArray` exposes everything.

---

## Creating an NDArray

The usual ways, with their `numpy` counterparts:

```csharp
np.array([1, 2, 3]);                       // np.array([1, 2, 3])
np.array([[1, 2], [3, 4]]);                // np.array([[1, 2], [3, 4]])

np.zeros((3, 4));                          // np.zeros((3, 4))
np.ones(5);                                // np.ones(5)
np.full((2, 2), 7);                        // np.full((2, 2), 7)
np.full(new Shape(2, 2), 7);               // same thing, explicit Shape form
np.empty((3, 3));                          // np.empty((3, 3))
np.eye(4);                                 // np.eye(4)
np.identity(4);                            // np.identity(4)

np.arange(10);                             // np.arange(10)
np.arange(0, 1, 0.1);                      // np.arange(0, 1, 0.1)
np.linspace(0, 1, 11);                     // np.linspace(0, 1, 11)

np.random.rand(3, 4);                      // np.random.rand(3, 4)
np.random.randn(100);                      // np.random.randn(100)
```

> **Where `(3, 4)` comes from.** NumSharp's `Shape` struct has implicit conversions from `int`, `long`, `int[]`, `long[]`, and value tuples of 2–6 dimensions, and it is a C# collection type, so a collection expression is NumPy's list shape. These calls all produce the same (3, 4) array:
>
> ```csharp
> np.zeros([3, 4]);              // collection expression → Shape, like NumPy's np.zeros([3, 4])
> np.zeros((3, 4));              // tuple → Shape
> np.zeros(new[] {3, 4});        // int[] → Shape
> np.zeros(new Shape(3, 4));     // explicit Shape
> np.zeros(new Shape(new[] {3L, 4L}));
> ```
>
> A bare `np.zeros(5)` creates a 1-D length-5 array (the int converts to the shape `(5,)`), and `np.zeros([])` is 0-d. A shape enumerates its dimensions, as Python's `for d in a.shape` does: `foreach (long d in a.Shape) ...`.

Scalars (0-d arrays) flow in implicitly:

```csharp
NDArray a = 42;                          // 0-d int32
NDArray b = 3.14;                        // 0-d double
NDArray c = Half.One;                    // 0-d float16
NDArray d = NDArray.Scalar(100.123m);    // 0-d decimal
NDArray e = NDArray.Scalar<long>(1);     // 0-d with explicit dtype
```

Implicit scalar → NDArray conversions are available for `bool`, `sbyte`, `byte`, `short`, `ushort`, `int`, `uint`, `long`, `ulong`, `char`, `Half`, `float`, `double`, `decimal`, `Complex` and `string`. `NDArray label = "cat"` is a 0-d `U3` array; `NDArray.Scalar<short>(1)` pins an integer value to `int16`.

### Text is array data

```csharp
var names = np.array(new[] { "cat", "dog", "bird" }); // U4, inferred from the longest text
var bytes = names.astype("S4");                     // byte strings, ASCII conversion
var growing = names.astype(np.dtypes.StringDType()); // variable-width UTF-8
growing[0] = "a longer label";                       // no width limit from U4
var match = names == "cat";                          // [True False False]
```

All three text families are `NDArray`, with ordinary views, indexing and movement. Read the **full descriptor** from `dtype`: their shared `typecode` is `NPTypeCode.String` and does not say which family, width or NA policy the array has. `np.@char.array(...)` instead returns the `NDCharArray` subclass with NumPy's whitespace-stripping rules. C# `Char` is separate from all of these. See [Strings, bytes and chararrays](fundamentals/strings-and-bytes.md).

See also: [Dtypes](dtypes.md) for how to pick element types, [Broadcasting](broadcasting.md) for shape rules.

---

## Wrapping Existing Buffers - `np.frombuffer`

When you already have memory - a `byte[]` read from a file, a network packet, a pointer from a native library, or even a typed `T[]` you want to reinterpret - `np.frombuffer` wraps it as an NDArray **without copying** whenever possible. Same contract as NumPy's `numpy.frombuffer`.

```csharp
// From a byte[] - creates a view (pins the array)
byte[] buffer = File.ReadAllBytes("sensor_data.bin");
var readings = np.frombuffer(buffer, typeof(float));

// Skip a header
var data = np.frombuffer(buffer, typeof(float), offset: 16);

// Read only part of the buffer
var subset = np.frombuffer(buffer, typeof(float), count: 1000, offset: 16);

// Reinterpret a typed array as a different dtype (view)
int[] ints = { 1, 2, 3, 4 };
var bytes = np.frombuffer<int>(ints, typeof(byte));   // 16 bytes: [1,0,0,0, 2,0,0,0, ...]

// From .NET buffer types
var fromSegment = np.frombuffer(new ArraySegment<byte>(buffer, 0, 128), typeof(int));
var fromMemory  = np.frombuffer((Memory<byte>)buffer, typeof(float));
// ReadOnlySpan<byte> always copies (spans can't be pinned)
ReadOnlySpan<byte> span = stackalloc byte[16];
var fromSpan = np.frombuffer(span, typeof(int));

// From native memory - NumSharp takes ownership and frees on GC
IntPtr owned = Marshal.AllocHGlobal(1024);
var arr1 = np.frombuffer(owned, 1024, typeof(float),
    dispose: () => Marshal.FreeHGlobal(owned));

// Or just borrow - caller must keep it alive and free it later
IntPtr borrowed = NativeLib.GetData(out int size);
var arr2 = np.frombuffer(borrowed, size, typeof(float));
// ... use arr2 ...
NativeLib.FreeData(borrowed);                       // after arr2 is done

// Endianness via dtype strings (big-endian triggers a copy)
byte[] networkData = ReceivePacket();
var be = np.frombuffer(networkData, ">i4");         // big-endian int32 (copy)
var le = np.frombuffer(networkData, "<i4");         // little-endian int32 (view on x86/x64)
```

### View or copy?

| Source | Behavior |
|--------|----------|
| `byte[]`, `ArraySegment<byte>`, array-backed `Memory<byte>` | view (array is pinned) |
| `T[]` via `frombuffer<T>(T[], …)` | view (reinterpret bytes) |
| `IntPtr` | view (optionally with `dispose` callback for ownership transfer) |
| `ReadOnlySpan<byte>` | copy (spans can't be pinned) |
| `Memory<byte>` not backed by an array | copy |
| Big-endian dtype string on a little-endian CPU | copy (must swap bytes) |

### Key rules (same as NumPy)

- **`offset` is in bytes, `count` is in elements.** A `float` buffer with `offset: 4, count: 10` reads 40 bytes starting at byte 4.
- **Buffer length (minus offset) must be a multiple of the element size**, or NumSharp throws.
- **Managed buffers are pinned and rooted by their views.** A `byte[]` wrapped by `np.frombuffer` remains alive until the last owning/view reference releases its pin; a local variable going out of scope does not invalidate it. An explicit raw native pointer has no such GC anchor.
- **Native memory without `dispose` is borrowed** - the caller must keep the memory alive and free it after all viewing NDArrays are gone.

See the [Buffering & Memory](buffering.md) page for the full story: memory architecture, ownership patterns (ArrayPool, COM, P/Invoke), endianness, and troubleshooting.

---

## Core Properties

| Property | Type | NumPy equivalent | Description |
|----------|------|------------------|-------------|
| `shape` | `long[]` | `ndarray.shape` | Dimensions |
| `ndim` | `int` | `ndarray.ndim` | Number of dimensions |
| `size` | `long` | `ndarray.size` | Total element count |
| `dtype` | `DType` | `ndarray.dtype` | Full descriptor, including text width / NA policy; `.type` is the CLR type |
| `typecode` | `NPTypeCode` | - | Compact enum form of dtype |
| `strides` | `long[]` | `ndarray.strides` | Byte stride per dimension |
| `T` | `NDArray` | `ndarray.T` | Transpose (view) |
| `flat` | `NDArray` | `ndarray.flat` | 1-D iterator view |
| `Shape` | `Shape` | - | Full shape object (dimensions + strides + flags) |
| `@base` | `NDArray?` | `ndarray.base` | Owner array if this is a view, else `null` |

```csharp
var a = np.arange(12).reshape(3, 4);   // arange defaults to int64 (NumPy 2.x)
a.shape;       // [3, 4]
a.ndim;        // 2
a.size;        // 12
a.dtype;       // dtype('int64'), a DType descriptor
a.dtype.type;  // typeof(long)
a.typecode;    // NPTypeCode.Int64
a.T.shape;     // [4, 3]
a.@base;       // the 1-D arange buffer - reshape returns a view (like NumPy)
var b = a["1:, :2"];
b.@base;       // wraps a's Storage (b is a view)
```

---

## Indexing & Slicing

Python's slice notation is accepted as a string:

```csharp
var a = np.arange(20).reshape(4, 5);

a[0];              // first row - reduces dim, returns (5,)
a[-1];             // last row
a[1, 2];           // single element at row 1, col 2
a["1:3"];          // rows 1-2 - keeps dim, returns (2, 5)
a["1:3, :2"];      // rows 1-2, first two cols → (2, 2)
a["::2"];          // every other row
a["::-1"];         // reversed first axis
a["..., -1"];      // ellipsis + last column
```

Boolean and fancy indexing work like NumPy:

```csharp
var arr = np.array([10, 20, 30, 40, 50]);

var mask = arr > 20;           // NDArray<bool>
arr[mask];                     // [30, 40, 50]

var idx = np.array([0, 2, 4]);
arr[idx];                      // [10, 30, 50] - fancy indexing
```

Assignment follows the same rules:

```csharp
a[1, 2] = 99;               // scalar write
a[0] = np.zeros(5);         // row write (assign a full row)
a[a > 10] = -1;             // masked write
```

> **View / copy summary for indexing:**
> - Plain slices (`a["1:3"]`, `a[0]`, `a[..., -1]`): **writeable view** - shares memory with the parent.
> - Fancy indexing (`a[indexArray]`): **writeable copy** - independent memory (matches NumPy).
> - Boolean masking (`a[mask]`): **writeable copy** - independent memory (matches NumPy). Writing into the returned array is allowed but does not touch the parent; to modify the parent use `a[mask] = value`, which goes through the setter.

---

## Views vs Copies - Most Important Rule

**Slicing returns a view, not a copy.** The view shares memory with the parent. This matches NumPy and is the source of most "why did my array change?" questions.

```csharp
var a = np.arange(10);
var v = a["2:5"];            // view - shares memory with a
v[0] = 999;                  // mutates a[2] as well!
a[2];                        // 999

var c = a["2:5"].copy();     // explicit copy - independent memory
c[0] = 0;
a[2];                        // still 999
```

Detect views with `arr.@base is not null` (use the C# `is` pattern, not `!= null` - NDArray's `==`/`!=` operators are element-wise and return an array of answers, not a bool). Force a copy with `.copy()` or `np.copy(arr)`.

Broadcasted arrays are a special case: they're views with stride=0 dimensions, and they're **read-only** (`Shape.IsWriteable == false`) to prevent cross-row corruption. See [Broadcasting](broadcasting.md#memory-behavior).

---

## Operators

Every NumPy operator that C# can express is defined on `NDArray` with matching semantics.

### Arithmetic

| NumPy | NumSharp | Broadcasts? |
|-------|----------|-------------|
| `a + b` | `a + b` | yes |
| `a - b` | `a - b` | yes |
| `a * b` | `a * b` | yes |
| `a / b` | `a / b` | yes - returns float dtype for int inputs |
| `a % b` | `a % b` | yes - result sign follows divisor (Python/NumPy convention) |
| `-a` | `-a` | - |
| `+a` | `+a` | returns a copy |

Each takes `NDArray × NDArray`, `NDArray × object`, and `object × NDArray` - so `10 - arr` works just like `arr - 10`.

### Bitwise & shift

| NumPy | NumSharp | Notes |
|-------|----------|-------|
| `a & b` | `a & b` | bool arrays: logical AND |
| `a \| b` | `a \| b` | bool arrays: logical OR |
| `a ^ b` | `a ^ b` | - |
| `~a` | `~a` | - |
| `a << b` | `a << b` | integer dtypes only |
| `a >> b` | `a >> b` | integer dtypes only |

### Comparison

| NumPy | NumSharp | Returns |
|-------|----------|---------|
| `a == b` | `a == b` | `NDArray<bool>` |
| `a != b` | `a != b` | `NDArray<bool>` |
| `a < b` | `a < b` | `NDArray<bool>` |
| `a <= b` | `a <= b` | `NDArray<bool>` |
| `a > b` | `a > b` | `NDArray<bool>` |
| `a >= b` | `a >= b` | `NDArray<bool>` |

Comparisons with `NaN` return `False` (IEEE 754), just like NumPy.

`null` is Python's `None`, which NumPy compares with every element: `a == null` is `False` and `a != null` is `True` for each of them, and `a < null` raises NumPy's `TypeError`. To ask whether there is an array, write `a is null`.

### Logical

| NumPy | NumSharp | Notes |
|-------|----------|-------|
| `np.logical_not(a)` | `!a` | `NDArray<bool>` only |

### Operators NumPy has that C# doesn't

C# has no `**`, `//`, `@` operators, and no `__abs__`/`__divmod__` protocol. Use the functions:

| NumPy | NumSharp |
|-------|----------|
| `a ** b` | `np.power(a, b)` |
| `a // b` | `np.floor_divide(a, b)` |
| `a @ b` | `np.matmul(a, b)` or `np.dot(a, b)` |
| `abs(a)` | `np.abs(a)` |
| `divmod(a, b)` | `(np.floor_divide(a, b), a % b)` |

### C# shift-operator quirk

C# requires the declaring type on the left of `<<` / `>>`, so `object << NDArray` is a compile error. Use the named form:

```csharp
object rhs = 2;
arr << 2;                     // OK - int RHS
arr << rhs;                   // OK - object RHS supported
2 << arr;                     // compile error
np.left_shift(2, arr);        // use the function instead
```

### Compound assignment

`+=`, `-=`, `*=`, `/=`, `%=`, `&=`, `|=`, `^=`, `<<=`, `>>=` all work. **But**: C# synthesizes them as `a = a op b` - they produce a new array and reassign the variable. They are **not in-place** like NumPy's compound operators. Other references to the original array do not see the change:

```csharp
var x = np.array([1, 2, 3]);
var alias = x;
x += 10;                 // x  →  new array [11, 12, 13]
// alias                 // still [1, 2, 3] - different from NumPy!
```

This is a C# language constraint - compound operators on reference types cannot be defined independently of the binary operator - not a NumSharp choice.

---

## Dtype Conversion

Three ways to change an array's type:

```csharp
var a = np.array([1, 2, 3]);

// astype - allocates a new array (default) or rewrites in place (copy: false)
var b = a.astype(np.float64);
var c = a.astype(NPTypeCode.Int64);

// explicit cast on 0-d arrays - matches NumPy's int(arr), float(arr), complex(arr)
NDArray scalar = NDArray.Scalar(42);        // 0-d
int i = (int)scalar;                        // 42
double d = (double)scalar;                  // 42.0
Half h = (Half)scalar;                      // (Half)42
Complex cx = (Complex)scalar;               // 42 + 0i
```

Rules (match NumPy 2.x):

- 0-d required. Casting an N-d array to a scalar throws NumPy's `TypeError: only 0-dimensional arrays can be converted to Python scalars`.
- Complex → non-complex throws `TypeError` (mirroring Python's `int(1+2j)` error). Use `np.real(arr)` first.
- Numeric → numeric follows NEP 50 promotion: `int32 + float64 → float64`, `int32 * 1.0 → float64`, etc.

To get a whole array out as a C# array (`(int[])arr`, `(double[][])arr`, `(string[])arr`), see [Saving, Loading, and Interop](#saving-loading-and-interop). Every way in and out of an `NDArray`, from these casts to `nd.Unsafe` pointers, is on one page: [Casts and conversions](fundamentals/casts-and-conversions.md).

See [Dtypes](dtypes.md) for the full type table and conversion rules.

---

## Scalars (0-d Arrays)

A 0-d array has no dimensions - `ndim == 0`, `shape == []`, `size == 1`. Create one with `NDArray.Scalar<T>(value)` or implicit scalar conversion:

```csharp
var s1 = NDArray.Scalar(42);       // explicit
NDArray s2 = 42;                   // implicit (same result)

s1.ndim;                           // 0
s1.size;                           // 1
(int)s1;                           // 42 - explicit cast out
```

Integer indexing always reduces one dimension:

- 1-D `a[i]` → 0-d NDArray (single element, still wrapped as an array - matches NumPy 2.x)
- 2-D `a[i]` → 1-D NDArray (a row view)
- 3-D `a[i]` → 2-D NDArray (a slab view)

To unwrap a 0-d result to a raw C# scalar, cast: `(int)a[i]` or `a.item<int>(i)`.

---

## Reading & Writing Elements

Four ways to touch individual elements, picked based on how many indices you have and whether you already know the dtype:

```csharp
var a = np.arange(12).reshape(3, 4);    // int64 (NumPy 2.x default integer)

// 1. Indexer - returns NDArray (0-d for a single element)
NDArray elem = a[1, 2];
long v = (long)elem;                    // explicit cast to scalar (converts)

// 2. .item<T>() - direct scalar extraction (NumPy parity; converts if T differs)
long v2 = a.item<long>(6);              // flat index 6 → row 1, col 2
object box = a.item(6);                 // untyped form returns object (boxed long)

// 3. GetValue<T> - N-D coordinates, typed; another T than the dtype's own type is NumPy's cast to T.
long v3 = a.GetValue<long>(1, 2);

// 4. GetAtIndex<T> - flat index, typed, no Shape math (fastest with the dtype's own type).
long v4 = a.GetAtIndex<long>(6);

// Writes mirror the reads, casting the value to the array's dtype:
a[1, 2] = 99;                           // indexer assignment (converts to the array dtype)
a.SetValue(99L, 1, 2);                  // N-D coordinates
a.SetAtIndex(99L, 6);                   // flat index
```

**Rule of thumb:** use `.item<T>()` when porting NumPy code, `GetAtIndex<T>` in a hot loop, and the indexer (`a[i, j]`) when you want NumPy-like ergonomics and don't mind the 0-d NDArray detour.

> `.item()` without arguments works on any size-1 array (0-d, 1-element 1-d, 1×1 2-d) and throws NumPy's `ValueError` otherwise (`can only convert an array of size 1 to a Python scalar`) - the NumPy 2.x replacement for the removed `np.asscalar()`.

---

## Iterating (foreach)

`NDArray` implements `IEnumerable`, so `foreach` works - and it iterates along **axis 0**, matching NumPy:

```csharp
var m = np.arange(6).reshape(2, 3);
foreach (NDArray row in m)
{
    Console.WriteLine(row);   // each `row` is shape (3,), a view of m
}
```

For a 1-D array, `foreach` yields individual elements (boxed). For higher-D arrays, each iteration yields a view of the subarray at that axis-0 index.

To iterate all elements flat, use `.flat` or index into `.ravel()`:

```csharp
foreach (var x in m.flat) { ... }
```

### Fast element iteration - `np.nditer<T>` (unboxed)

Everything above hands you a **boxed** `object` or an `NDArray` view per step, which dominates the cost of a hot loop. When you know the dtype, `np.nditer<T>` yields each element **by reference** instead - no allocation, no boxing:

```csharp
double total = 0;
foreach (ref double x in np.nditer<double>(a))
    total += x;

// writes go straight through to the array
foreach (ref double x in np.nditer<double>(a, writeable: true))
    x *= 2;
```

For anything vectorizable, `np.nditer_chunks<T>` hands out a `Span<T>` per inner loop - a contiguous array arrives as a single chunk:

```csharp
foreach (Span<double> chunk in np.nditer_chunks<double>(a, writeable: true))
    TensorPrimitives.Multiply(chunk, 2.0, chunk);
```

Measured on 100K `float64` (Release, best-of-9): `np.nditer<T>` **0.167 ms**, `np.nditer_chunks<T>` **0.162 ms**, chunks + `Vector<T>` **0.027 ms** - against **59 ms** for the boxed `np.nditer` `it[0]` loop and a 0.047 ms raw-pointer floor.

These overloads require an unmanaged CLR element type. For string values, use `item()`, `tolist()`, ordinary iteration or `np.nditer` (`refs_ok` for `StringDType`). Three things to know:

- **`T` must be the array's exact dtype** - a `ref` cannot convert, so `np.nditer<double>` on an `int32` array throws rather than reinterpreting the bytes. `astype` first.
- **Order is `'K'` (memory order)**, matching `np.nditer`. On a reversed view that is not the logical order - pass `order: 'C'` if you need the order `np.ndenumerate` uses.
- **`np.nditer_chunks<T>` needs a unit-stride inner loop**, since a `Span<T>` is contiguous by definition. A stepped view like `a[":, ::2"]` is rejected up front; use `np.nditer<T>`, which handles any stride.

Full reference: [NDIter → Typed iteration](NDIter.md#typed-iteration---unboxed-elements-and-span-chunks).

---

## Common Patterns

### Flatten to 1-D (view if possible)

```csharp
a.ravel();        // view if contiguous, copy if not
a.flatten();      // always a copy
```

### Reshape

```csharp
a.reshape(3, 4);               // explicit dims
a.reshape(-1);                 // auto-size one dim → 1-D flatten
a.reshape(-1, 4);              // infer first dim, second is 4
```

All three return a view when the source is contiguous and a copy otherwise.

### Transpose / axis shuffle

```csharp
a.T;                           // full transpose (view)
a.transpose([1, 0, 2]);        // permute axes
np.swapaxes(a, 0, 1);
np.moveaxis(a, 0, -1);
```

### Copy semantics at a glance

| Operation | Result |
|-----------|--------|
| `a["1:3"]` | view |
| `a.T` | view |
| `a.reshape(...)` | view if possible, else copy |
| `a.ravel()` | view if contiguous, else copy |
| `a.flatten()` | always copy |
| `a.copy()` | always copy |
| `a + b` | always new array |
| `a[mask]` with bool mask | copy |
| `a[idx]` with int indices | copy |

---

## Generic `NDArray<T>`

For a statically typed array, use `NDArray<T>`. Its indexer is NumPy's, like every array's, and the selection comes back typed:

```csharp
NDArray<double> a = np.zeros(10).MakeGeneric<double>();
NDArray<double> head = a["0:3"];      // a typed view
double first = (double)a[0];          // an element is a 0-d array: cast it to read the value
a[0] = 3.14;                          // a double converts to a 0-d NDArray<double>
```

Through an `NDArray<T>` variable the indexer's setter takes an `NDArray<T>` or a `T`. To assign an untyped `NDArray`, go through an `NDArray` reference (`NDArray u = a; u["0:3"] = values;`) or `a.__setitem__("0:3", values)`.

Three ways to get a typed wrapper:

| Method | Allocates? | On dtype mismatch | When to use |
|--------|------------|-------------------|-------------|
| `MakeGeneric<T>()` | never (same storage) | throws `ArgumentException` | You already know the dtype matches |
| `AsGeneric<T>()` | never (same storage) | returns `null` (like C# `as`) | Defensive typing - check for `null` |
| `AsOrMakeGeneric<T>()` | only if dtype differs (then `astype`) | converts via `astype` | Accept any dtype, convert if needed |

`NDArray<T>` is for unmanaged CLR element types. **`NDArray<string>` is not the text representation**: use an untyped `NDArray` with an `S`, `U` or `StringDType` descriptor and its text accessors. The same untyped array also serves numeric code when the dtype is dynamic.

---

## Saving, Loading, and Interop

NumSharp reads **and** writes NumPy's `.npy` / `.npz` formats and raw binary. The `.npy`/`.npz` stack is a port of NumPy 2.5.4's format code (NEP-01), so a file written by `np.save` is **byte-for-byte identical** to what NumPy itself writes - data moves between Python and C# in both directions, losslessly. To wrap an existing in-memory byte buffer (file bytes, a network packet, a native pointer) see [`np.frombuffer`](#wrapping-existing-buffers---npfrombuffer) above.

```csharp
// .npy - a single array (byte-identical to NumPy's np.save)
np.save("arr.npy", arr);
NDArray a = np.load_npy("arr.npy");                 // typed load

// .npz - many arrays in one archive
np.savez("bundle.npz", x, y);                       // positional → "arr_0", "arr_1"
np.savez("bundle.npz", new Dictionary<string, NDArray> { ["w"] = w, ["b"] = b });
np.savez_compressed("bundle.npz", w, b);            // same, Deflate-compressed

using NpzFile npz = np.load_npz("bundle.npz");      // lazy + cached; dispose it (holds the file handle)
NDArray w1 = npz["w"];                              // "w.npy" also works as a key
NDArray w2 = npz.f.w;                               // dot access, like NumPy's npz.f
foreach (string name in npz.files) { }             // "w", "b" - the ".npy" is stripped

// np.load dispatches on the file's magic bytes and returns `object`
object any = np.load("bundle.npz");                 // NDArray for .npy, NpzFile for .npz

// Raw binary - element bytes only, no header
arr.tofile("data.bin");
var raw = np.fromfile("data.bin", np.float64);
```

Format versions 1.0 / 2.0 / 3.0, C- and Fortran-order, and big-endian files all load; the writer emits the byte-exact, 64-byte-aligned, mmap-ready layout NumPy produces. `np.load` returns `object` because - like NumPy - it yields an array for a `.npy` and an archive for a `.npz`, decided by the file's contents rather than its name; prefer the typed `np.load_npy` / `np.load_npz` when you know the kind. `allow_pickle` defaults to `false` (NumPy's security default), so pickled files are rejected with a clear message instead of executed. With `allow_pickle: true`, NumSharp reads the one pickle NumPy writes for a `StringDType` array, and no other. See [NumPy Compliance](compliance.md) for the full dtype map and the handful of unsupported types.

Interop with standard .NET arrays:

```csharp
var arr = np.array(new[,] {{1, 2}, {3, 4}});

// To multi-dim array (preserves shape). Note the method name is "Muli", not "Multi" -
// a longstanding API typo preserved for backwards compatibility.
int[,] md = (int[,])arr.ToMuliDimArray<int>();

// Any layout (views, transposes, broadcasts) copies the logical C-order elements, and a T other
// than the dtype converts with astype semantics. A 0-d array yields a one-element T[].
double[,] mdT = (double[,])arr.T.ToMuliDimArray<double>();

// To jagged array
int[][] jag = (int[][])arr.ToJaggedArray<int>();

// From .NET array back (np.array accepts any rank)
NDArray fromMd = np.array(md);
```

Or cast the array itself. `NDArray` converts explicitly to the C# arrays of the 15 dtypes and of `string`: the vector `T[]`, the jagged `T[][]` … `T[][][][][][]` and the rectangular `T[,]` … `T[,,,,,]`, each from an array of its own rank (a 0-d array casts to `T[]` as one element), copied from any layout in logical C order, each element written once, straight into the result (see [Views first, one copy at most](fundamentals/casts-and-conversions.md#views-first-one-copy-at-most)); `(object[])arr` is `tolist()` as nested `object[]` rows.

```csharp
var m = np.array(new[,] {{1, 2}, {3, 4}});

int[][] rows = (int[][])m;                                  // [[1, 2], [3, 4]]
float[][] cols = (float[][])m.T;                            // [[1, 3], [2, 4]], converted as astype does
string[] text = (string[])np.array(new[] { 1.5, 2.0 });     // ["1.5", "2.0"], NumPy's text of each value
int[] parsed = (int[])np.array(new[] { "12", "-3" });       // [12, -3], parsed as astype parses
string[] money = (string[])np.array(new[] { 1.50m, 0.3m }); // ["1.50", "0.3"]: a decimal's exact text,
decimal[] back = (decimal[])np.array(money);                // [1.50m, 0.3m], which parses back exactly
char[][] board = (char[][])np.array(new[,] {{"#", "."}, {".", "#"}});   // a character grid
byte[][] ascii = (byte[][])np.array(new[] { "ab", "c" });   // [[97, 98], [99]]: each element's bytes
object[] list = (object[])m;                                // [[1, 2], [3, 4]] as object[] rows
```

Numbers convert exactly as `astype` does, with no range check (`(byte[])` of `[300]` is `[44]`, where the scalar `(byte)arr` raises `OverflowError`). Text stays text: `char` reads each element's single character (a longer element throws), a `byte[]` leaf holds a text element's bytes one level deeper than the rank (ASCII for str), `string` is the text (a char-dtype element as its character, a `decimal` as its exact text: `1.50m` is `"1.50"`), and a StringDType missing value is `null`. Every other number parses text as `astype` does, truthiness included (`(bool[])` of `["False"]` is `[true]`), and text parses to `decimal` exactly (`(decimal[])` of `["0.3"]` is `[0.3m]`), so a decimal's text casts back to the same value. A rank mismatch throws `InvalidCastException` naming the shape, an axis longer than `int.MaxValue` throws `InvalidOperationException` before any element is read, and `null` converts to `null`. Ranks above 6 go through `ToJaggedArray<T>()` / `ToMuliDimArray<T>()`, and so does generic code: with no cast of its own, C# binds `(T[])arr` with a type parameter `T`, `(T[][])arr` and a jagged cast deeper than 6 to the `(Array)` or `(object[])` conversion plus a downcast, which succeeds only for an unconstrained `(T[])arr` of the array's own dtype.

Lists follow the same rules: `List<T>` and nested `List<List<T>>` to depth 6 for the 15 dtypes and `string` (a byte list of text gives each element's bytes as a `List<byte>`, one level deeper), and `(List<object>)arr` is `tolist()` itself.

```csharp
List<List<int>> table = (List<List<int>>)m;                 // [[1, 2], [3, 4]], a fresh List per row
List<double> values = (List<double>)np.arange(3);           // [0, 1, 2], converted as astype does
List<string> names = (List<string>)np.array(new[] { "a", "b" });   // ["a", "b"]
List<object> py = (List<object>)m;                          // NumPy's tolist(): [[1, 2], [3, 4]]
```

C# allows no conversion to an interface, so `(IList<int>)arr` compiles but always throws; cast to `List<int>` instead. A generic `(List<T>)arr` does not compile.

Span and memory casts are VIEWS, not copies: `(Span<T>)arr`, `(ReadOnlySpan<T>)arr`, `(Memory<T>)arr` and `(ReadOnlyMemory<T>)arr` alias the array's buffer, the views `arr.Unsafe.Span<T>()` and its siblings give. They never convert: `T` must be the array's dtype, the array must be C-contiguous (an offset slice qualifies) with at most `int.MaxValue` elements, and a writable `Span` / `Memory` also refuses a read-only array (use the `ReadOnly` view); anything else throws `InvalidCastException`.

```csharp
var a = np.arange(6);                                       // int64
Span<long> view = (Span<long>)a;
view[0] = 100;                                              // a[0] is now 100: the span IS the buffer
ReadOnlySpan<long> middle = (ReadOnlySpan<long>)a["2:5"];   // [2, 3, 4], no copy
```

A view does not keep the array alive: keep the `NDArray` referenced while the view is in use, never cast a temporary (`(Span<long>)np.arange(3)` can be collected under the span), and never use a view after `Dispose()`.

`(NDArray[])arr` splits an array into its sub-arrays along the first axis - NumPy's `list(arr)`, `np.unstack(arr)` - as VIEWS; `(NDArray[][])arr` … `(NDArray[][][][][][])arr` split that many leading axes, and `(NDArray[,])arr` … `(NDArray[,,,,,])arr` hold the same pieces in one .NET array:

```csharp
var t = np.arange(6).reshape(2, 3);
NDArray[] pieces = (NDArray[])t;                            // two (3,) row views
pieces[1][0] = 30;                                          // t[1, 0] is now 30
NDArray[,] cells = (NDArray[,])t;                           // 2 x 3 0-d views
```

Every cast but the scalar ones - array, list, view, `NDArray[]`, `(string)` and `(Array)` - refuses a disposed array with `ObjectDisposedException`: once disposed, its buffer may already belong to another array. The scalar casts skip the check to stay as cheap as an element read. A view of a disposed array keeps working, because the view holds its own reference to the buffer.

For unsafe interop with native code, use `arr.Data<T>()` (the `ArraySlice<T>` handle: an alias of a C-contiguous array, a copy of any other layout) or the raw pointer `arr.Unsafe.Pointer<T>()` (logical element 0, any layout; walk it with `arr.strides`). Check `arr.Shape.IsContiguous` first or copy with `np.ascontiguousarray(arr)`. [Casts and conversions](fundamentals/casts-and-conversions.md#the-underlying-layers-ndunsafe-and-arrayslicet) lists the whole `nd.Unsafe` layer.

---

## Memory Layout

NumSharp supports **C and F order**, as well as stepped, reversed, transposed and broadcast views. C order is the default; an API's `order` parameter selects its traversal/allocation rules rather than being ignored. This applies to text as well as numeric arrays.

- `arr.strides` reports **byte** strides; `arr.Shape.Strides` reports element strides.
- `arr.itemsize` comes from the descriptor: `U8` is 32 bytes, `S8` is 8, and `T` is a 16-byte cell.
- `StringDType` cells may reference separately allocated text. A raw copy of cells into a different array does not copy their values; use `copy`, `copyto` and the other descriptor-aware operations.

Use `arr.flags.c_contiguous` / `arr.flags.f_contiguous` to inspect the layout and `np.ascontiguousarray(arr)` when a consumer needs a C-contiguous buffer.

---

## When Two Arrays Are "The Same"

| Comparison | Returns | Meaning |
|------------|---------|---------|
| `a == b` | `NDArray<bool>` | element-wise equality (broadcasts) |
| `np.array_equal(a, b)` | `bool` | same shape AND all elements equal |
| `np.allclose(a, b)` | `bool` | same shape AND all elements within tolerance (good for floats) |
| `ReferenceEquals(a, b)` | `bool` | same C# object (rarely what you want) |
| `a.@base is not null` | `bool` | `a` is a view (shares memory with some owner); use `is`, not `!= null` |

> Caveat: NumSharp does not expose a direct "do these two arrays share memory?" check from user code. `a.@base` returns a fresh wrapper on every call and the underlying `Storage` is `protected internal`, so strict memory-identity testing is only available inside the assembly.

---

## Troubleshooting

### "My array changed when I modified a slice!"

That's views. `a["1:3"]` shares memory with `a`. Force a copy: `a["1:3"].copy()`.

### "NumSharpException: assignment destination is read-only"

You're writing to a broadcasted view (stride=0 dimension), which is read-only. Copy first: `b.copy()["..."] = value`.

### "ScalarConversionException on `(int)arr`"

The array isn't 0-d. `(int)` casts only work on scalars. Use `arr.GetAtIndex<int>(0)` or index first: `(int)arr[0]`.

### "10 << arr doesn't compile"

C# requires the declaring type on the left of shift operators. Use `np.left_shift(10, arr)`.

### "a += 1 didn't update another reference"

C# compound assignment reassigns the variable; it doesn't mutate. See [Compound assignment](#compound-assignment) above. For in-place modification, write directly: `a["..."] = a + 1` (or `a[":"] = a + 1`).

---

## API Reference

### Properties

| Member | Type | Description |
|--------|------|-------------|
| `shape` | `long[]` | Dimensions |
| `ndim` | `int` | Rank |
| `size` | `long` | Total elements |
| `dtype` | `DType` | Full element descriptor; `.type` gives the CLR type |
| `typecode` | `NPTypeCode` | Element type enum |
| `strides` | `long[]` | Byte strides |
| `T` | `NDArray` | Transpose (view) |
| `flat` | `NDArray` | 1-D view |
| `Shape` | `Shape` | Full shape struct |
| `@base` | `NDArray?` | Owning array if view, else `null` |
| `Storage` | `UnmanagedStorage` | Raw memory handle (internal) |
| `TensorEngine` | `TensorEngine` | Operation dispatcher |

### Instance Methods

| Method | Description |
|--------|-------------|
| `astype(dtype, order, casting, copy)` | Cast to a different dtype, NumPy's order (`order='K'`, `casting="unsafe"`, a copy by default; `copy: false` hands back the array itself when nothing changes) |
| `copy()` | Deep copy |
| `Clone()` | Same as `copy()` (ICloneable) |
| `reshape(...)` | Reshape (view if possible) |
| `ravel(order)` | Flatten to 1-D (view if contiguous; `order='C'` by default) |
| `flatten()` | Flatten to 1-D (always copy) |
| `transpose(...)` | Permute axes |
| `view(dtype)` | Reinterpret bytes as a different dtype (no copy) |
| `item()` / `item<T>()` | Extract size-1 array as scalar |
| `item(index)` / `item<T>(index)` | Extract element at flat index as scalar |
| `GetAtIndex<T>(i)` | Read element at flat index (typed, fastest) |
| `SetAtIndex<T>(value, i)` | Write element at flat index |
| `GetValue<T>(indices)` | Read at N-D coordinates |
| `SetValue<T>(value, indices)` | Write at N-D coordinates |
| `MakeGeneric<T>()` | Wrap as `NDArray<T>` (same storage); throws if dtype differs |
| `AsGeneric<T>()` | Wrap as `NDArray<T>`; returns `null` if dtype differs |
| `AsOrMakeGeneric<T>()` | Wrap as `NDArray<T>`; `astype` if dtype differs |
| `Data<T>()` | Get the underlying `ArraySlice<T>` handle |
| `ToMuliDimArray<T>()` | Copy to a rank-N .NET array (any layout, C order; converts with astype semantics when `T` differs from the dtype; 0-d yields a one-element `T[]`) |
| `ToJaggedArray<T>()` | Copy to a jagged .NET array |
| `tofile(path)` | Write raw bytes to file |

### Operators

| Operator | Overloads |
|----------|-----------|
| `+`, `-`, `*`, `/`, `%` | `(NDArray, NDArray)`, `(NDArray, object)`, `(object, NDArray)` |
| unary `-`, unary `+` | `(NDArray)` |
| `&`, `\|`, `^` | `(NDArray, NDArray)`, `(NDArray, object)`, `(object, NDArray)` |
| `~`, `!` | `(NDArray)`, `(NDArray<bool>)` |
| `<<`, `>>` | `(NDArray, NDArray)`, `(NDArray, object)` - RHS only |
| `==`, `!=`, `<`, `<=`, `>`, `>=` | `(NDArray, NDArray)`, `(NDArray, object)`, `(object, NDArray)` |

### Conversions

| Direction | Kind | Notes |
|-----------|------|-------|
| scalar → `NDArray` | implicit | `bool`, `sbyte`, `byte`, `short`, `ushort`, `int`, `uint`, `long`, `ulong`, `char`, `Half`, `float`, `double`, `decimal`, `Complex`, `string` |
| `NDArray` → scalar | explicit | Numeric values and `string`; use `item()` for `S` byte strings or a StringDType NA object; complex → non-complex throws `TypeError` |
| `NDArray` → C# array | explicit | `T[]`, `T[][]` … `T[][][][][][]` and `T[,]` … `T[,,,,,]` for the 15 dtypes and `string`, plus `object[]` (`tolist()`); the rank must match; numbers convert as `astype` does, text stays text |
| `NDArray` → `List` | explicit | `List<T>` … `List<List<List<List<List<List<T>>>>>>` for the 15 dtypes and `string` (the array casts' rules), plus `List<object>` (`tolist()`) |
| `NDArray` → `Span` / `Memory` | explicit | `Span<T>`, `ReadOnlySpan<T>`, `Memory<T>`, `ReadOnlyMemory<T>` for the 15 dtypes: views of the buffer, the array's own dtype only, C-contiguous, writable views need a writeable array |
| `NDArray` → `NDArray[]` | explicit | `NDArray[]` … `NDArray[][][][][][]` and `NDArray[,]` … `NDArray[,,,,,]`: the sub-arrays along the leading axes as views (nested `np.unstack`, NumPy's `list(arr)`); at most as many levels as axes |
| `NDArray` → `NDMatrix` / `NDCharArray` / `NDArray<T>` | none | C# forbids a conversion to a subclass: `(NDMatrix)arr` is a type check; convert with `np.asmatrix`, `arr.view(typeof(NDMatrix))`, `np.@char.asarray`, `MakeGeneric<T>()` |

### Persistence & Buffers

| Call | Format | View / copy | Notes |
|------|--------|-------------|-------|
| `np.save(path, arr)` | `.npy` | - | Byte-identical to NumPy's `np.save`; `Stream` / `byte[]` overloads |
| `np.savez(path, …)` | `.npz` | - | Many arrays; positional (`arr_0`, `arr_1`, …) or `IDictionary<string, NDArray>` |
| `np.savez_compressed(path, …)` | `.npz` | - | Same as `savez`, Deflate-compressed |
| `np.load(path)` | `.npy` / `.npz` | - | Returns `object` (`NDArray` or `NpzFile`); `Stream` / `byte[]` overloads |
| `np.load_npy(path)` | `.npy` | copy | Typed → `NDArray` |
| `np.load_npz(path)` | `.npz` | lazy | Typed → `NpzFile` (`IDisposable`; NumPy's `.files`, `.keys()` / `.values()` / `.items()`, `["w"]` / `.f.w` / `.get("w")` access, `.close()`) |
| `arr.tofile(path)` | raw | - | Element bytes only, no header |
| `np.fromfile(path, dtype)` | raw | copy | Pair with `tofile` |
| `np.frombuffer(byte[], …)` | in-memory | view (pins array) | Endian-prefix dtype strings trigger a copy |
| `np.frombuffer(ArraySegment<byte>, …)` | in-memory | view | Uses segment's offset |
| `np.frombuffer(Memory<byte>, …)` | in-memory | view | Any `Memory<byte>`, native ones too: pinned through `Memory<T>.Pin()` |
| `np.frombuffer(ReadOnlySpan<byte>, …)` | in-memory | copy | Spans can't be pinned |
| `np.frombuffer(IntPtr, byteLength, …, dispose)` | native | view (optional ownership) | Pass `dispose` to transfer ownership |
| `np.frombuffer<T>(T[], …)` | in-memory | view | Reinterpret typed array as different dtype |

---

See also: [Dtypes](dtypes.md), [Broadcasting](broadcasting.md), [Exceptions](exceptions.md), [NumPy Compliance](compliance.md).
