# Structured arrays

A structured dtype describes one fixed-width record. Each field has a name, dtype and byte offset. An array of records stores those records in a single buffer.

## Define and populate records

```csharp
DType dtype = np.dtype(new DTypeField[]
{
    new("id", "i4"),
    new("score", "f8"),
}, align: true);

using NDArray records = np.zeros(2, dtype);
records.SetAtIndex((12, 4.5), 0);
records.SetAtIndex((17, 9.25), 1);

using NDArray ids = records["id"];
ids.SetAtIndex(20, 1); // writes into the second record
```

The default layout packs fields consecutively. Use `align: true` for padding based on field alignment, or pass field offsets and an optional `itemsize` explicitly. Read offsets and types through `dtype.fields`. For unnamed fields, `np.dtype("i4,f8")` generates the names `f0` and `f1`.

## Views and storage

- A string key selects a field by name or title. Sharing a single field requires native byte order and strides that are whole multiples of that field's item size.
- A string array key selects several fields and preserves the offsets and total record width. For example, `records[new[] { "score", "id" }]` is a view with the requested field order. Assignment to a projection accepts an array with the exact projected dtype.
- An integer index selects one record. A primitive field read from that record returns a scalar. Record values read through `GetAtIndex` are represented as boxed fields in declaration order.
- `np.save` and `np.load` preserve supported structured dtypes and field byte orders in `.npy` and `.npz` files.

Fixed-width nested records, opaque `V` fields and subarray fields are supported. Define a vector field with `new DTypeField("position", np.dtype(np.float32, [3]))`. A field view appends the field's shape to the record array's shape. Primitive element views require native byte order and record strides that are whole multiples of the element width on axes longer than one. Use `GetAtIndex` and `SetAtIndex` on the records for layouts outside those limits. Record fields require fixed-width storage without managed references.

## Read columns and text

```csharp
using NDRecArray fromColumns = np.rec.fromarrays(
    new object[] { new[] { 12, 17 }, new[] { 4.5, 9.25 } },
    names: "id,score", aligned: true);

using StringReader input = new("id,score\n12,4.5\n17,9.25\n");
using NDArray fromText = (NDArray)np.genfromtxt(input, dtype: null, delimiter: ",", names: true);
```

`np.rec.fromarrays` copies matching column shapes into a record array. `np.genfromtxt` supports named columns and missing-value masks. `np.fromregex` fills record fields from regex captures. For repeated numeric operations on entire columns, keeping one contiguous `NDArray` per column allows kernels to read consecutive elements.

- [Data types](../dtypes.md)
- [I/O with NumSharp](io.md)
- [NumPy structured-arrays guide](https://numpy.org/doc/stable/user/basics.rec.html)
