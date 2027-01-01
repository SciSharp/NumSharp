using NumSharp;

string output = args[0];
Directory.CreateDirectory(output);
int failures = 0;
void Write(string name, Func<NDArray> factory)
{
    try
    {
        using NDArray array = factory();
        byte[] pickle = array.dumps();
        File.WriteAllBytes(Path.Combine(output, name + ".pkl"), pickle);
        if (name == "native")
        {
            string path = Path.Combine(output, "native.dump");
            array.dump(path);
            if (!File.ReadAllBytes(path).AsSpan().SequenceEqual(pickle))
                throw new InvalidOperationException("dump and dumps differ");
        }
        Console.WriteLine($"WROTE {name} {pickle.Length} bytes");
    }
    catch (Exception error)
    {
        failures++;
        Console.WriteLine($"ERROR {name}: {error.GetType().Name}: {error.Message}");
    }
}

void WriteMasked(string name, Func<NDMaskedArray> factory)
{
    try
    {
        NDMaskedArray array = factory();
        byte[] pickle = array.dumps();
        File.WriteAllBytes(Path.Combine(output, name + ".pkl"), pickle);
        if (name == "masked_c")
        {
            string path = Path.Combine(output, "masked_c.dump");
            array.dump(path);
            if (!File.ReadAllBytes(path).AsSpan().SequenceEqual(pickle))
                throw new InvalidOperationException("masked dump and dumps differ");
        }
        Console.WriteLine($"WROTE {name} {pickle.Length} bytes");
    }
    catch (Exception error)
    {
        failures++;
        Console.WriteLine($"ERROR {name}: {error.GetType().Name}: {error.Message}");
    }
}

Write("native", () => np.array(new short[,] {{ 1, -2, 255 }, { 256, 1024, -300 }}));
Write("fortran", () =>
{
    using NDArray source = np.array(new short[,] {{ 1, -2, 255 }, { 256, 1024, -300 }});
    return source.T;
});
Write("swapped_reverse", () =>
{
    using NDArray storage = np.zeros(4, np.dtype(new[] { new DTypeField("x", np.dtype(">i2")) }));
    using NDArray lane = storage["x"];
    short[] values = { 1, 255, 256, -2 };
    for (int i = 0; i < values.Length; i++)
        lane.SetAtIndex(values[i], i);
    return lane["::-1"];
});
Write("strided_rows", () =>
{
    using NDArray numbers = np.arange(4 * 3 * 7, dtype: DType.Int16);
    using NDArray source = numbers.reshape(4, 3, 7);
    return source["::-2", "::2", "1::2"];
});
Write("broadcast_rows", () =>
{
    using NDArray source = np.array(new short[] { -1, 255, 317 });
    return np.broadcast_to(source, new Shape(3, 2, 3));
});
Write("structured", () => Structured());
Write("recarray", () =>
{
    using NDArray plain = Structured();
    return np.rec.array(plain, copy: false);
});
Write("many_titles", () =>
{
    DTypeField[] fields = new DTypeField[130];
    for (int i = 0; i < fields.Length; i++)
        fields[i] = new DTypeField($"field{i}", np.dtype(">i2"), title: $"title{i}");
    return np.zeros(1, np.dtype(fields));
});
Write("surrogate_metadata", () => np.zeros(1, np.dtype("i2", metadata: new Dictionary<string, object>
{
    ["text"] = "A\uD800B\uDFFFC\U0001F30D\uD800"
})));
Write("matrix", () =>
{
    using NDArray plain = np.array(new int[,] {{ 1, 2 }, { 3, 4 }});
    return np.asmatrix(plain);
});
Write("memmap", () =>
{
    NDMemmap mapped = np.memmap(Path.Combine(output, "mapping.raw"), DType.Int16, mode: "w+", shape: new Shape(2, 2));
    short[] data = { 5, 12, -7, 999 };
    for (int i = 0; i < data.Length; i++)
        mapped.SetAtIndex(data[i], i);
    return mapped;
});
Write("char_unicode", () => np.@char.asarray(new[] { "é ", "🌍" }, itemsize: 4, unicode: true));
Write("char_bytes", () => np.@char.asarray(new object[] { new byte[] { 0xff, 0 }, new byte[] { 49, 32, 88 } }, itemsize: 3, unicode: false));
Write("datetime", () =>
{
    using NDArray ticks = np.array(new long[] { -1, 0, 9, long.MinValue });
    return ticks.astype(np.dtype("datetime64[3us]", metadata: new Dictionary<string, object> { ["unit_note"] = "tick" }));
});
Write("large_negative", () =>
{
    using NDArray array = np.arange(524297, dtype: DType.Int32);
    return array["::-3"];
});
Write("scalar_int", () => NDArray.Scalar((short)-1234));
Write("scalar_half", () => NDArray.Scalar(BitConverter.UInt16BitsToHalf(0x8000)));
Write("scalar_unicode", () => NDArray.Scalar((object)"A\0é🌍"));
Write("scalar_bytes", () => NDArray.Scalar((object)new byte[] { 0x80, 0xff, 0 }));
Write("record_scalar", () =>
{
    using NDArray plain = Structured();
    using NDRecArray array = np.rec.array(plain, copy: false);
    return array.__getitem__(1);
});
Write("scalar_array", () => np.array((short)7));
Write("zero_dim_zeros", () => np.zeros(Shape.Scalar, DType.Int16));
Write("empty_array", () => np.empty(new Shape(0, 3), DType.Int16));
Write("strings_default", () => np.array(new[] { "A\0é🌍", "" }, dtype: np.dtypes.StringDType(coerce: false)));
Write("strings_fortran", () => np.array(new string[,] { { "a", "β" }, { "🌍", "d" } },
    dtype: np.dtypes.StringDType(), order: 'F'));
Write("strings_none", () => Variable(np.dtypes.StringDType(na_object: null, coerce: false), null));
Write("strings_text", () => Variable(np.dtypes.StringDType(na_object: "NA-é-long", coerce: false), "NA-é-long"));
Write("strings_nan", () => Variable(np.dtypes.StringDType(na_object: double.NaN), double.NaN));
WriteMasked("masked_rank0", () => np.ma.array(np.array((short)7), mask: true, fill_value: (short)-19));
WriteMasked("masked_c", () => MaskedMatrix(fortran: false));
WriteMasked("masked_f", () => MaskedMatrix(fortran: true));
WriteMasked("masked_structured", () =>
{
    DType recordType = np.dtype(new[] { new DTypeField("x", DType.Int16), new DTypeField("y", DType.Single) });
    DType maskType = np.dtype(new[] { new DTypeField("x", DType.Boolean), new DTypeField("y", DType.Boolean) });
    NDArray data = np.zeros(2, recordType);
    using (NDArray col = data["x"])
    {
        col.SetAtIndex((short)1, 0);
        col.SetAtIndex((short)-3, 1);
    }
    using (NDArray col = data["y"])
    {
        col.SetAtIndex(2.5f, 0);
        col.SetAtIndex(8.25f, 1);
    }
    NDArray mask = np.zeros(2, maskType);
    using (NDArray col = mask["x"])
        col.SetAtIndex(true, 0);
    using (NDArray col = mask["y"])
        col.SetAtIndex(true, 1);
    NDArray fill = np.zeros(Shape.Scalar, recordType);
    using (NDArray col = fill["x"])
        col.SetAtIndex((short)-77, 0);
    using (NDArray col = fill["y"])
        col.SetAtIndex(9.5f, 0);
    return np.ma.array(data, mask: mask, fill_value: fill);
});
WriteMasked("masked_records", () =>
{
    NDMaskedRecords value = np.ma.mrecords.fromarrays(new object[] {
        np.ma.array(np.array(new short[] { 1, 2 }), mask: new bool[] { true, false }),
        np.ma.array(np.array(new int[] { 3, 4 }), mask: new bool[] { false, true })
    }, names: "x,y");
    value.fill_value = ((short)-17, 50);
    return value;
});
WriteMasked("masked_nomask", () => np.ma.array(np.array(new short[] { 1, 2 })));
WriteMasked("masked_singleton", () => np.ma.masked);
WriteMasked("masked_strings_default", () => np.ma.array(
    np.array(new[] { "A\0é🌍", "xy", "z" }, dtype: np.dtypes.StringDType(coerce: false)),
    mask: new bool[] { false, false, true }, fill_value: "FÉ"));
WriteMasked("masked_strings_none", () =>
{
    DType text = np.dtypes.StringDType(na_object: null);
    NDArray input = np.empty(3, text);
    input.SetAtIndex("A\0é🌍", 0);
    input.SetAtIndex((object)null, 1);
    input.SetAtIndex("z", 2);
    return np.ma.array(input, mask: new bool[] { false, false, true });
});
WriteMasked("masked_strings_text", () =>
{
    const string na = "long missing-é";
    DType text = np.dtypes.StringDType(na_object: na, coerce: false);
    NDArray input = np.empty(3, text);
    input.SetAtIndex("A\0é🌍", 0);
    input.SetAtIndex(na, 1);
    input.SetAtIndex("z", 2);
    return np.ma.array(input, mask: new bool[] { false, false, true });
});
Console.WriteLine($"C# cases failed: {failures}");
return failures != 0 ? 1 : 0;

static NDArray Structured()
{
    DType inner = np.dtype(new[] {
        new DTypeField("tag", DType.SByte),
        new DTypeField("word", np.dtype(">i2"))
    }, align: true);
    DType real = np.dtype(DType.Single, new long[] { 2, 3 });
    DType descriptor = np.dtype(new[] {
        new DTypeField("segment", inner, title: "títle"),
        new DTypeField("vec", real),
        new DTypeField("text", np.dtype(">U2"))
    }, align: true, metadata: new Dictionary<string, object>
    {
        ["label"] = "outer-é",
        ["note"] = new object[] { 1L, null, "🌍" },
        ["raw"] = new byte[] { 0, 0xff }
    });
    NDArray array = np.zeros(2, descriptor);
    using NDArray segment = array["segment"];
    using NDArray tag = segment["tag"];
    using NDArray word = segment["word"];
    using NDArray vec = array["vec"];
    using NDArray text = array["text"];
    tag.SetAtIndex((sbyte)-1, 0);
    tag.SetAtIndex((sbyte)2, 1);
    word.SetAtIndex((short)257, 0);
    word.SetAtIndex((short)-300, 1);
    for (int i = 0; i < 12; i++)
        vec.SetAtIndex(i + 0.25f, i);
    text.SetAtIndex("é🌍", 0);
    text.SetAtIndex("X", 1);
    return array;
}

static NDArray Variable(DType dtype, object missing)
{
    NDArray result = np.empty(new Shape(2, 2), dtype, order: 'F');
    object[] data = { "A\0é🌍", missing, "second", missing };
    for (int i = 0; i < data.Length; i++)
        result.SetAtIndex(data[i], i);
    return result;
}

static NDMaskedArray MaskedMatrix(bool fortran)
{
    NDArray data = np.array(new short[,] {{ 1, 2, 3 }, { 4, 5, 6 }}, order: fortran ? 'F' : 'C');
    return np.ma.array(data, mask: new bool[,] {{ false, true, false }, { true, false, false }},
        fill_value: (short)-19);
}
