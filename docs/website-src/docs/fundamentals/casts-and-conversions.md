# Casts and conversions

An `NDArray` meets .NET values in four layers. From the safest to the rawest:

1. **C# conversions**: implicit ones bring values in (`NDArray a = 5;`), explicit casts take them out (`(int[])a`, `(List<double>)a`, `(Span<long>)a`, `(NDArray[])a`).
2. **NumPy's conversion methods**: `astype`, `tolist`, `item`, `view`, `copy`, with NumPy's semantics.
3. **Rewrapping**: the same memory under another class (`NDMatrix`, `NDCharArray`, `NDArray<T>`, `NDMaskedArray`) or another dtype (`view(dtype)`).
4. **The underlying layers**: `nd.Unsafe` spans, pointers and storage, and the `ArraySlice<T>` handle. Fast, but they bypass every safety net.

For each one, this page says whether you get a **copy** or a **view**, what it converts, and what it refuses.

<!-- Tests: NumSharp.Tests.Documentation.CastsAndConversionsDocTests - every code example on this page is executed and asserted in test/NumSharp.Tests/Documentation/CastsAndConversionsDocTests.cs, one test per section (the method names follow the headings). -->

---

## At a glance

| You want | Write | You get |
|----------|-------|---------|
| an array from a C# value or array | `NDArray a = 5;`, `NDArray b = new[,] { { 1, 2 } };`, `np.array(x)` | a copy |
| an array over existing memory | `np.asarray(arr)` (a C# `T[]`), `np.array(arr, copy: false)`, `np.frombuffer(bytes, dtype)`, `np.asarray(nd)` | a view (the C# array pinned) |
| a C# scalar | `(int)a`, `(double)a`, `(bool)a`, `a.item<int>()` | the value |
| a C# array | `(int[])a`, `(int[][])a`, `(int[,])a`, `(string[])a`, `a.ToArray<int>()` | a copy |
| a .NET list | `(List<int>)a`, `(List<List<int>>)a`, `(List<object>)a` | a copy |
| Python's nested lists | `a.tolist()`, `(object[])a` | a copy |
| a span over the buffer | `(Span<int>)a`, `(ReadOnlyMemory<int>)a`, `a.Unsafe.Span<int>()` | a view |
| the rows (or cells) as arrays | `(NDArray[])a`, `(NDArray[][])a`, `(NDArray[,])a` | views |
| another dtype | `a.astype(np.float32)` | a copy |
| the same bytes as another dtype | `a.view(np.int32)` | a view |
| a matrix, chararray or typed array | `np.asmatrix(a)`, `a.view(typeof(NDMatrix))`, `np.@char.asarray(a)`, `a.MakeGeneric<int>()` | usually a view (see below) |
| a raw pointer | `a.Unsafe.Pointer<int>()` | the address |

---

## Views first, one copy at most

Every conversion follows one rule: **view where it can, copy only where it must.**

- **Views.** Whatever can share memory does share it:
  - span and memory casts;
  - `NDArray[]` splits;
  - `np.asarray`, `ascontiguousarray` of a contiguous array, `astype(copy: false)`;
  - `view(dtype)`, `np.asmatrix`, `MakeGeneric<T>()`;
  - `np.frombuffer` of any buffer;
  - `np.asarray` of a C# array.
- **When a copy is necessary.** Some targets cannot alias NumSharp's unmanaged memory:
  - a C# array or `List<T>` is managed memory the GC owns;
  - a span cannot express a strided layout;
  - a conversion changes the bytes;
  - NumPy's own semantics copy (`np.array`, `flatten`).
- **One copy, written once.** A copy writes every element exactly once, straight into its result:
  - a `List<List<int>>` row lands in its list's own backing array;
  - text, StringDType included, is parsed straight into a `double[]`;
  - a number is formatted straight into its `string`;
  - a `char` or a byte string is read straight from its text cell, with no `string` made per element.

  Nothing is copied twice through a temporary. Measured on a 10 × 100 float64: `(List<List<double>>)a` allocates 8,696 bytes, the lists themselves, where it used to allocate 16,720 through a flat copy. The text casts take no unmanaged temporary.

The implicit conversion `NDArray a = arr;` copies on purpose. An implicit conversion that aliases would make a later write to `arr` silently change `a`. Ask for the view by name: `np.asarray(arr)`.

---

## Into an NDArray

C# values convert into an `NDArray` **implicitly**, so you can pass them wherever an `NDArray` is expected:

```csharp
NDArray scalar = 5;                                  // 0-d int32
NDArray text = "hello";                              // 0-d str
NDArray grid = new[,] { { 1, 2 }, { 3, 4 } };        // (2, 2) int32, copied
NDArray jagged = new[] { new[] { 1.0, 2.0 }, new[] { 3.0, 4.0 } };   // (2, 2) float64
NDArray stacked = new[] { np.arange(3), np.arange(3) };              // NDArray[]: stacked to (2, 3)
```

- Every one of these **copies**: a later write to the C# array does not reach the `NDArray`.
- A ragged jagged array, or arrays of unequal shapes, is refused with NumPy's inhomogeneous-shape `ValueError`.
- A `null` C# array converts to `null`, so an optional `NDArray` parameter fed from a null `double[]` means "not given".

Three functions do the same with NumPy's options:

- `np.array(x)` always copies (`np.array(arr, copy: false)` views a C# array instead).
- `np.asarray(x)`:
  - returns `x` itself when it already is an `NDArray` of the right dtype;
  - **views** a C# `T[]`, pinned, the way NumPy's `asarray` views a buffer object.
- `np.frombuffer(bytes, dtype)` is a **view** of a `byte[]` (pinned) or another buffer. See [Rewrapping foreign memory](#rewrapping-foreign-memory).

```csharp
var source = np.arange(3);
np.asarray(source);                                  // the same object, no copy
np.array(source);                                    // a fresh copy
double[] values = { 1, 2, 3 };
NDArray view = np.asarray(values);                   // a view: values is pinned while view lives
values[0] = 10;                                      // view[0] is now 10
```

---

## Out of an NDArray: the casts

C# has no "convert to anything" operator, so `NDArray` declares one **explicit** cast per target type. In total there are 362:

- 15 scalar casts plus `(string)`.
- 177 array casts.
- 97 list casts.
- 60 span and memory views.
- 11 array-of-array casts.
- `(Array)`.

They all write as an ordinary C# cast.

### Scalars

`(int)a`, `(double)a`, `(Complex)a` and their siblings are NumPy's `int(a)`, `float(a)` and `complex(a)`. `(bool)a` is `bool(a)`.

```csharp
var three = np.array(3.7);                           // 0-d
(int)three;                                          // 3: truncated toward zero
(double)np.array("2.5");                             // 2.5: the text parsed, as float("2.5")
(bool)np.array(new[,] { { 0.0 } });                  // false: the truth of a one-element array
// (int)np.array(3e9)     → OverflowError: Python integer 3000000000 out of bounds for int32
// (int)np.arange(3)      → TypeError: only 0-dimensional arrays can be converted to Python scalars
```

- **0-d only.** A scalar cast needs a 0-d array. `(bool)` is the exception: like NumPy, it reads the only element of any one-element array.
- **Checked integers.** An integer cast raises on a value its C# type cannot hold. It never wraps.
- **Complex.** A complex element converts only to `Complex` and to `bool`.
- **Decimal.** `(decimal)` of NaN or infinity is 0. That is NumSharp's decimal convention, not an error.
- **`(string)a` is `str(a)`.** You get the printed form of the whole array. For the elements as strings, use `(string[])a`.
- **No disposal check.** Scalar casts skip the disposal check every other cast makes, so they stay as cheap as reading an element. A scalar cast of a disposed array reads whatever its recycled buffer now holds.

### C# arrays

Each of the 15 dtypes and `string` has these casts:

- The vector `T[]`.
- The jagged `T[][]` … `T[][][][][][]`.
- The rectangular `T[,]` … `T[,,,,,]`.

Each takes an array of its own rank (a 0-d array casts to `T[]` as one element). It copies the logical C-order elements from any layout: views, transposes and broadcasts included.

```csharp
var m = np.array(new[,] { { 1, 2 }, { 3, 4 } });
int[][] rows = (int[][])m;                           // [[1, 2], [3, 4]]
float[,] grid = (float[,])m.T;                       // [[1, 3], [2, 4]]: converted, transposed
string[] text = (string[])np.array(new[] { 1.5, 2.0 });          // ["1.5", "2.0"]
decimal[] exact = (decimal[])np.array(new[] { "0.3", "1.50" });  // [0.3m, 1.50m]: parsed exactly
byte[][] bytes = (byte[][])np.array(new[] { "ab", "c" });        // [[97, 98], [99]]
object[] list = (object[])m;                         // NumPy's tolist() as nested object[] rows
```

- **Numbers convert exactly as `astype` does**, with no range check: `(byte[])` of `[300]` is `[44]`, where the scalar `(byte)` raises.
- **Text stays text:**
  - `char` reads each element's single character.
  - A `byte[]` leaf holds a text element's bytes, one level deeper than the rank.
  - `string` is the text.
  - A StringDType missing value is `null`.
- **Other numbers parse text** as `astype` does.
- **Refusals:**
  - A rank mismatch throws `InvalidCastException`, naming the shape.
  - An axis longer than `int.MaxValue` throws `InvalidOperationException` before any element is read.
  - A vector or rectangular result is one .NET array, so more than `Array.MaxLength` elements in all throws `InvalidOperationException` before anything is allocated. A broadcast can hold that many. Jagged arrays and nested lists have no total limit: each leaf holds one row.
  - An element that does not convert raises at the first such element in C order: a text that is not a number, or a text of two characters cast to `char`.
- **`null` converts to `null`.**

The full rules are in [NDArray → Saving, Loading, and Interop](../NDArray.md#saving-loading-and-interop).

### Lists

`List<T>` and nested `List<List<T>>`, to depth 6, follow the array casts' rules level for level. `(List<object>)a` is `tolist()` itself.

```csharp
List<List<int>> table = (List<List<int>>)m;          // [[1, 2], [3, 4]], a fresh List per row
List<object> py = (List<object>)m;                   // NumPy's tolist()
```

C# allows no conversion operator to an interface. `(IList<int>)a` therefore compiles as a type check and always throws: cast to `List<int>`.

### Span and Memory views

`(Span<T>)a`, `(ReadOnlySpan<T>)a`, `(Memory<T>)a` and `(ReadOnlyMemory<T>)a` are **views**: they alias the buffer.

```csharp
var a = np.arange(6);                                // int64
Span<long> span = (Span<long>)a;
span[0] = 100;                                       // a[0] is now 100
ReadOnlySpan<long> middle = (ReadOnlySpan<long>)a["2:5"];   // [2, 3, 4], no copy
```

They never convert. The cast refuses with `InvalidCastException` unless:

- `T` is the array's dtype.
- The array is C-contiguous (an offset slice qualifies).
- The array has at most `int.MaxValue` elements.
- For a writable `Span` / `Memory`, the array is writeable. A read-only array takes the `ReadOnly` views.

A view does **not** keep the array alive:

- Keep the `NDArray` referenced while the view is in use.
- Never cast a temporary (`(Span<long>)np.arange(3)` can be collected under the span).
- Never use a view after `Dispose()`.

### Arrays of arrays: `NDArray[]` and `NDArray[,]`

Iterating a NumPy array yields its sub-arrays along the first axis: `list(a)` is a list of row **views**. The array-of-array casts are that iteration:

- `(NDArray[])a` is `np.unstack(a)`.
- Each deeper level unstacks every piece of the level above: `(NDArray[][])a` is `[list(r) for r in a]`.
- The rectangular forms lay the same pieces out as one .NET array: `((NDArray[,])a)[i, j]` is `((NDArray[][])a)[i][j]`.

The jagged forms go up to `NDArray[][][][][][]`, the rectangular ones up to `NDArray[,,,,,]`.

```csharp
var m = np.arange(6).reshape(2, 3);
NDArray[] rows = (NDArray[])m;                       // two (3,) views
rows[0][0] = 99;                                     // m[0, 0] is now 99
NDArray[][] cells = (NDArray[][])m;                  // 2 x 3 0-d views: cells[1][2] is m[1, 2]
NDArray[,] grid = (NDArray[,])np.arange(24).reshape(2, 3, 4);   // grid[1, 2] is the (4,) row [20, 21, 22, 23]
NDArray back = rows;                                 // stacks the rows back into a (2, 3) copy
// (NDArray[][][])m       → InvalidCastException: 3 levels, but m has 2 axes
// (NDArray[])np.array(5) → InvalidCastException: a 0-d array has no axis (NumPy: iteration over a 0-d array)
```

- **Nothing is copied.** Each piece is a view of the array's memory.
- **Writeability follows the array.** A read-only or broadcast array gives read-only pieces.
- **Lifetime.** Each piece holds its own reference to the buffer, so it keeps working after the array's `Dispose()`.
- **Depth.** A cast splits at most as many levels as the array has axes.
- **Empty axes.** An empty axis ends a jagged result at that level. A rectangular result keeps every length.
- **Subclasses keep NumPy's iteration:**
  - A matrix's pieces are 1 × N matrices at every level.
  - A 2-D chararray's rows are chararray views.
  - A 1-D chararray's pieces are its elements with the trailing whitespace stripped. These are read-only copies, because NumPy yields `str` values there.
- **Arrays of subclasses.** `(NDMatrix[])a` compiles, through array covariance, but fails at run time: the result is an `NDArray[]`. Downcast each piece instead.

### `(Array)` and `(object[])`

- `(Array)a` is the array's elements in its own dtype and rank (`double[,]` for a 2-D float64), as a copy.
- `(object[])a` is `tolist()` as nested `object[]` rows.

### Disposed arrays

Once disposed, an array's buffer may already belong to another array. Every conversion that copies or aliases elements refuses a disposed array with `ObjectDisposedException`:

- the array, list and view casts;
- `NDArray[]` / `NDArray[,]`;
- `(string)` and `(Array)`;
- the implicit `NDArray<T>` → `ArraySlice<T>`, `NDArray` → `NDMaskedArray` and `NDArray` → `NDExpr` conversions.

The scalar casts are the exception (see [Scalars](#scalars)).

```csharp
var owner = np.arange(4);
var view = owner["1:3"];
owner.Dispose();
long[] fine = (long[])view;                          // [1, 2]: the view holds its own reference
// (long[])owner          → ObjectDisposedException
```

Disposal is per array, not per buffer: a view of a disposed owner keeps working.

Methods that do the same work as a conversion skip the check, like every other NumSharp entry point:

- `NDExpr.Arr(a)`
- `new NDMaskedArray(a, null)`
- `np.sum`
- `ToString`

### How C# picks a cast

C# chooses the operator whose target is the cast's type, and this decides what an unusual cast compiles to:

| Cast | Binds | Result |
|------|-------|--------|
| `(int[])a`, `(NDArray[])a`, `(List<int>)a`, … | its own operator | as documented |
| `(int[][][][][][][])a` (deeper than 6) | `(object[])` + a downcast | throws at run time; use `ToJaggedArray<int>()` |
| `(int[,,,,,,])a` (rank 7) | `(Array)` + a downcast | throws at run time; use `ToMuliDimArray<int>()` |
| `(NDMatrix[])a`, `(NDMatrix[,])a` | the `NDArray[]` / `NDArray[,]` operator (array covariance) | throws at run time |
| `(IDisposable[])a` | the `NDArray[]` operator (covariance) | the row views |
| `(object[][])a`, `(object[,])a`, `(Array[])a`, `(IList[])a` | two or more candidates | **CS0457**: ambiguous, does not compile |
| `(IList<int>)a`, `(NDMatrix)a` | no operator (C#'s built-in type check) | throws unless the object already is one |
| `(T[])a` in generic code (an unconstrained `T`) | `(Array)` + a downcast | works only for a 0-d or 1-D array of `T`'s own dtype; `(T[][])a` and a class-constrained `(T[])a` bind `(object[])` and always throw |

- Compile-time binding is identical in C# 12 (a net8.0 project) and C# 14.
- In C# 14, `(Span<string>)a` compiles to the `(string[])` copy plus the language's own array-to-span conversion. The result is a span over a fresh array, not a view.
- A cast through `dynamic` binds the same operators at run time. The first one costs about 20 ms, while the runtime binder imports NDArray's operators.

---

## NumPy's conversion methods

These methods are NumPy's own, with NumPy's names and semantics:

```csharp
var a = np.arange(6).reshape(2, 3);
NDArray f = a.astype(np.float32);                    // a converted copy (NumPy's unsafe casting by default)
object nested = a.tolist();                          // List<object> of List<object> of long: [[0, 1, 2], [3, 4, 5]]
long one = a.item<long>(4);                          // 4: the element at flat index 4
double[] flat = a.ToArray<double>();                 // [0, 1, 2, 3, 4, 5]: C order, converted as astype does
int[,] md = (int[,])a.ToMuliDimArray<int>();         // any rank (the name's typo is historical)
int[][] jag = (int[][])a.ToJaggedArray<int>();       // any rank
NDArray c = np.ascontiguousarray(a.T);               // copies only when the layout needs it
```

- `astype(dtype, copy: false)` returns the array itself when nothing changes.
- `tolist()` of a 0-d array is the bare scalar.
- `ToArray<T>()`, `ToMuliDimArray<T>()` and `ToJaggedArray<T>()` take any rank and any layout. Use them where a cast has no operator (rank 7 and up) and in generic code.

---

## Reinterpreting without a copy

`view(dtype)` reads the same bytes as another dtype: NumPy's `a.view(np.int32)`. `.real` and `.imag` of a complex array are views too.

```csharp
var ones = np.array(new[] { 1.0f, 2.0f });
NDArray bits = ones.view(np.int32);                  // [1065353216, 1073741824]: the float32 bit patterns
var z = np.array(new[] { new System.Numerics.Complex(1, 2) });
z.real[0] = 5.0;                                     // z[0] is now 5+2j
```

A view keeps its owner's buffer alive, and a write through it changes the owner.

---

## Changing the class: matrices, chararrays, typed arrays, masked arrays

`NDMatrix`, `NDCharArray` and `NDArray<T>` derive from `NDArray`. C# forbids a user-defined conversion between a class and its subclass (CS0553 / CS0554), so **no cast can convert into a subclass**. `(NDMatrix)a` is C#'s built-in downcast. It is a type check:

- It throws `InvalidCastException` for a plain array.
- It succeeds when the object already is a matrix. An np.* result over a matrix is typed `NDArray`, but it IS an `NDMatrix`.

```csharp
NDArray plain = np.arange(4).reshape(2, 2);
// (NDMatrix)plain        → InvalidCastException: Unable to cast object of type 'NumSharp.NDArray' to type 'NumSharp.NDMatrix'.
NDMatrix m = np.asmatrix(plain);                     // NumPy's converter: a view
var sum = (NDMatrix)np.add(m, 1);                    // works: the result is a matrix
var v = (NDMatrix)plain.view(typeof(NDMatrix));      // NumPy's a.view(np.matrix): a view
NDCharArray chars = np.@char.asarray(np.array(new[] { "a", "b" }));   // a chararray
NDArray<long> typed = plain.MakeGeneric<long>();     // the typed wrapper: a view
```

| Converter | Shares memory? | Refuses |
|-----------|----------------|---------|
| `np.asmatrix(a)` | yes (a 1-D array becomes a (1, N) row) | more than two axes: `ValueError: shape too large to be a matrix.` |
| `a.view(typeof(NDMatrix))` / `a.view(typeof(NDCharArray))` | yes | a chararray of non-text data: `ValueError` |
| `np.@char.asarray(a)` | a bytes array yes, a str array **no** (as NumPy 2.4.2: its itemsize differs) | nothing: numbers become a bytes chararray of their text (`np.arange(3)` gives `S1` `[b'0', b'1', b'2']`, as NumPy) |
| `a.MakeGeneric<T>()` | yes (its own shape) | another dtype: `ArgumentException` |
| `a.AsGeneric<T>()` | the very same storage object | another dtype: returns `null` |
| `a.AsOrMakeGeneric<T>()` | yes for the dtype, else a converted copy | nothing |
| `NDMaskedArray ma = a;` (implicit) | yes: a mask-less wrapper | a disposed array |
| `np.asarray(m)`, `m.A` | yes, back to a plain `NDArray` | nothing |

- `NDMaskedArray` is not a subclass, so its conversion from `NDArray` is an implicit operator. It is what lets every `np.ma` function take a plain array.
- `NDArray` → `NDExpr` is implicit too. It captures the array by reference for a later `np.evaluate`.

---

## The underlying layers: `nd.Unsafe` and `ArraySlice<T>`

Below the casts sit the members that hand out the buffer itself. **None of them keeps the array alive, none of them checks disposal, and none of them converts.** Keep the `NDArray` referenced while you use what they return.

```csharp
var a = np.arange(6).astype(NPTypeCode.Int32);
Span<int> span = a.Unsafe.Span<int>();               // the buffer as a span (C-contiguous, exact dtype)
ReadOnlySpan<byte> raw = a.Unsafe.ReadOnlyBytes();   // its 24 bytes
UnmanagedSpan<int> big = a.Unsafe.AsSpan<int>();     // long-indexed: past int.MaxValue elements
ArraySlice<int> slice = a.Data<int>();               // NumSharp's handle (alias or copy, see below)
unsafe
{
    int* p = a.Unsafe.Pointer<int>();                // logical element 0, for ANY layout
    p[1] = 10;                                       // a[1] is now 10
}
```

| Member | What it is | Layout | Notes |
|--------|------------|--------|-------|
| `a.Unsafe.Span<T>()` / `ReadOnlySpan<T>()` / `Memory<T>()` / `ReadOnlyMemory<T>()` | views of the logical elements | C-contiguous | the same views as the casts, but a writable span of a read-only array is not refused; `TryGetSpan` / `TryGetMemory` return `false` instead of throwing |
| `a.Unsafe.Bytes()` / `ReadOnlyBytes()` | the raw bytes | C-contiguous | dtype-agnostic |
| `a.Unsafe.Pointer<T>()` | `T*` to logical element 0 | any | walk a strided array yourself with `a.strides` (bytes) |
| `a.Unsafe.AsSpan<T>()` | an `UnmanagedSpan<T>` (`NumSharp.Utilities`) over the array's elements | contiguous (an offset slice is re-seated) | long-indexable; throws for a stepped slice or a broadcast |
| `a.Unsafe.Address` | `void*` to the first element | contiguous (an offset slice is re-seated) | throws for a stepped slice or a broadcast |
| `a.Unsafe.Storage` | the `UnmanagedStorage` | any | NumSharp's own storage object |
| `a.Data<T>()`, `ArraySlice<T> s = typed;` | an `ArraySlice<T>` | any | an ALIAS for a C-contiguous array (an offset slice narrowed to its elements), a C-order COPY for any other layout |

The implicit `NDArray<T>` → `ArraySlice<T>` conversion runs wherever a typed array meets an `ArraySlice<T>` parameter:

- It refuses a disposed array.
- It converts `null` to an empty slice.
- Whether it aliases or copies depends on the layout. Check `a.Shape.IsContiguous` when writes must reach the array.

---

## Rewrapping foreign memory

`np.frombuffer` wraps memory that NumSharp did not allocate:

- a `byte[]` (pinned, a view);
- an `ArraySegment<byte>` or any `Memory<byte>`, native ones included (views: the memory is pinned through `Memory<T>.Pin()`);
- a `ReadOnlySpan<byte>` (a copy: a span cannot be pinned);
- a native pointer, optionally with ownership.

```csharp
byte[] payload = BitConverter.GetBytes(1.5).Concat(BitConverter.GetBytes(2.5)).ToArray();
NDArray values = np.frombuffer(payload, np.float64);  // [1.5, 2.5]: a view of payload
payload[0] ^= 1;                                      // the view sees the change
```

See [Any library via np.frombuffer](../interop/np-frombuffer.md) and the [interop guides](../interop/index.md) for PyTorch, pythonnet and the other bridges.

---

## Troubleshooting

### "`(int)arr` throws TypeError: only 0-dimensional arrays…"
A scalar cast needs a 0-d array. Index first (`(int)arr[0]`) or use `arr.item<int>(0)`.

### "`(int[])arr` throws InvalidCastException: … which has 1 dimension"
The cast's rank must match the array's. Use `(int[,])arr` / `(int[][])arr`, or `arr.ravel()` first.

### "`(Span<float>)arr` throws: cannot convert"
A view never converts. Cast to `float[]` for a converted copy, or view `arr.astype(np.float32)`.

### "`(NDMatrix)arr` throws InvalidCastException"
No cast converts into a subclass: use `np.asmatrix(arr)` or `arr.view(typeof(NDMatrix))`.

### "`(object[,])arr` does not compile (CS0457)"
Two casts fit it (`string[,]` and `NDArray[,]`). Write the one you mean.

### "My span reads garbage"
The array was disposed or collected while the span was in use. Keep the `NDArray` referenced for the span's lifetime.

---

## Related reading

- [Copies and views](copies-and-views.md): which operations share memory.
- [Data types](../dtypes.md): `astype`, promotion and casting rules.
- [Strings, bytes and chararrays](strings-and-bytes.md): text dtypes and `NDCharArray`.
- [NDArray](../NDArray.md): the anatomy behind all of this.
- [NumPy's array conversion methods](https://numpy.org/doc/stable/reference/arrays.ndarray.html#array-conversion): the upstream reference.
