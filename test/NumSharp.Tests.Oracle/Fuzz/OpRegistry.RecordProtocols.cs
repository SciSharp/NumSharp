using System;
using System.Collections.Generic;
using System.IO;
using System.Text.Json;

namespace NumSharp.Tests.Fuzz
{
    public static partial class OpRegistry
    {
        private static string ApplyRecordProtocol(string op, IReadOnlyDictionary<string, JsonElement> parameters)
        {
            string source = parameters["source"].GetString();
            if (source == "mapped")
            {
                string path = Path.GetTempFileName();
                try
                {
                    File.WriteAllBytes(path, Convert.FromHexString(parameters["bytes"].GetString()));
                    Shape shape = new(JsonSerializer.Deserialize<long[]>(parameters["shape"]), copy: false);
                    using NDMemmap mapped = np.memmap(path, SurfDType(parameters, "dtype"), "r", shape: shape);
                    return op == "memmap.__repr__" ? mapped.__repr__() : mapped.__str__();
                }
                finally
                {
                    File.Delete(path);
                }
            }

            using NDRecArray records = RecordProtocolSource(source);
            using IDisposable options = source == "summary" ? np.printoptions(threshold: 8, edgeitems: 2) : null;
            object key = parameters.TryGetValue("key", out JsonElement arg) ? ReadRecordArgument(arg) : null;
            switch (op)
            {
                case "recarray.__repr__":
                    return parameters.ContainsKey("array_repr") ? np.array_repr(records) : records.__repr__();
                case "recarray.__str__":
                    return records.__str__();
                case "recarray.field":
                {
                    using NDArray value = parameters.TryGetValue("value", out JsonElement assigned)
                        ? NDArray.Scalar(assigned.GetInt32()) : null;
                    using NDArray selected = key is long position ? records.field(position, value) : records.field((string)key, value);
                    return DescribeRecordValue(selected ?? records, records);
                }
            }
            using NDArray reversed = parameters.ContainsKey("reverse") ? records["::-1"] : null;
            using NDArray projected = parameters.TryGetValue("project", out JsonElement fields)
                ? records[(object)JsonSerializer.Deserialize<string[]>(fields)] : null;
            using NDRecord row = (NDRecord)(reversed ?? projected ?? records)[0];
            switch (op)
            {
                case "record.__str__":
                    return row.__str__();
                case "record.__repr__":
                    return row.__repr__();
                case "record.pprint":
                    return row.pprint();
                case "record.__getitem__":
                {
                    if (key is object[] names)
                        key = Array.ConvertAll(names, static name => (string)name);
                    if (parameters.ContainsKey("ellipsis"))
                        key = Slice.Ellipsis;
                    using NDArray selected = row.__getitem__(key);
                    return DescribeRecordValue(selected, records);
                }
                default:
                    throw new InvalidOperationException($"Unknown record protocol: {op}.");
            }
        }

        private static NDRecArray RecordProtocolSource(string source) => source switch
        {
            "nested" => np.rec.fromrecords(new[] { (8, (2, 9), new[] { 1, 5 }), (3, (4, 7), new[] { 6, 8 }) },
                dtype: np.dtype([new DTypeField("id", np.dtype("i4")),
                    new DTypeField("nested", np.dtype([new DTypeField("i", np.dtype("i2")), new DTypeField("v", np.dtype("i2"))])),
                    new DTypeField("values", np.dtype("(2,)i2"))])),
            "empty-shape" => np.rec.array(null, dtype: np.dtype("i4,f4"), shape: new Shape(2, 0)),
            "empty-record" => np.rec.array(null, dtype: np.dtype(Array.Empty<DTypeField>()), shape: Shape.Vector(1)),
            "opaque" => np.rec.fromstring((ReadOnlyMemory<byte>)Convert.FromHexString("31203261207f"), np.dtype("V2")),
            "plain-opaque" => PlainOpaqueProtocolSource(),
            "temporal" => np.rec.fromrecords(new[] { (19359L, 3L), (long.MinValue, long.MinValue) },
                formats: "M8[D],m8[h]", names: "date,duration"),
            "swapped" => np.rec.fromrecords(new[] { ValueTuple.Create(new[] { 1.0f, 2.0f }) },
                formats: new[] { "(2,)>f4" }, names: "array"),
            "aligned" => np.rec.fromrecords(new[] { (1, 2) },
                dtype: np.dtype([new DTypeField("flag", np.dtype("u1"), title: "title"),
                    new DTypeField("amount", np.dtype("i8"))], align: true)),
            "summary" => SummaryRecordProtocolSource(),
            _ => np.rec.fromrecords(new[] { (1, 0.1, "A"), (-12, -0.0, "B") }, formats: "i2,f4,U2", names: "i,value,label"),
        };

        private static NDRecArray PlainOpaqueProtocolSource()
        {
            using NDArray plain = np.ndarray(Shape.Vector(1), np.dtype("V2"), new byte[] { (byte)'a', 0 });
            return np.rec.array(plain);
        }

        private static NDRecArray SummaryRecordProtocolSource()
        {
            NDRecArray records = np.rec.array(null, np.dtype("(32,)f4,(32,)c8"), Shape.Vector(1));
            using NDArray real = records.field("f0");
            using NDArray complex = records.field("f1");
            real.fill(0);
            complex.fill(0);
            real.SetAtIndex(0.0034f, 0);
            real.SetAtIndex(-123456.0f, 16);
            complex.SetAtIndex(new Complex64(0.0034f, 0.5f), 0);
            complex.SetAtIndex(new Complex64(-123456.0f, -1.0f), 16);
            return records;
        }

        private static string DescribeRecordValue(NDArray value, NDArray origin)
        {
            string name = value switch
            {
                NDRecord => "record",
                NDRecArray => "recarray",
                _ => value.IsNumPyScalar && value.ndim == 0 ? "scalar" : "ndarray",
            };
            return $"{name}:{value.dtype}:{PyRepr(value.shape)}:{Convert.ToHexString(value.tobytes()).ToLowerInvariant()}:" +
                $"{(value.flags.writeable ? 1 : 0)}:{(value.flags.owndata ? 1 : 0)}:{(np.shares_memory(value, origin) ? 1 : 0)}";
        }
    }
}
