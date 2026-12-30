using System;
using System.Collections.Generic;
using System.IO;
using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json;
using NumSharp.IO;

namespace NumSharp.Tests.Fuzz
{
    public static partial class OpRegistry
    {
        private static string ApplyRecordConstructor(string op, IReadOnlyDictionary<string, JsonElement> parameters)
        {
            DType dtype = parameters.TryGetValue("dtype", out JsonElement dtypeSpec) ? np.dtype(dtypeSpec.GetString()) : null;
            Shape? shape = parameters.TryGetValue("shape", out JsonElement dims)
                ? new Shape(JsonSerializer.Deserialize<long[]>(dims), copy: false) : (Shape?)null;
            object formats = parameters.TryGetValue("formats", out JsonElement formatsSpec) ? ReadRecordArgument(formatsSpec) : null;
            if (formats is object[] fields)
                formats = Array.ConvertAll(fields, static field => (string)field);
            object names = parameters.TryGetValue("names", out JsonElement namesSpec) ? ReadRecordArgument(namesSpec) : null;
            if (names is object[] fieldNames)
                names = Array.ConvertAll(fieldNames, static name => (string)name);
            string[] titles = parameters.TryGetValue("titles", out JsonElement titlesSpec)
                ? JsonSerializer.Deserialize<string[]>(titlesSpec) : null;
            bool aligned = parameters.TryGetValue("aligned", out JsonElement alignSpec) && alignSpec.GetBoolean();
            string byteorder = parameters.TryGetValue("byteorder", out JsonElement orderSpec) ? orderSpec.GetString() : null;
            long offset = parameters.TryGetValue("offset", out JsonElement offsetSpec) ? offsetSpec.GetInt64() : 0;
            object items = parameters.TryGetValue("items", out JsonElement itemsSpec) ? ReadRecordArgument(itemsSpec) : null;
            byte[] bytes = parameters.TryGetValue("bytes", out JsonElement payload) ? Convert.FromHexString(payload.GetString()) : null;
            string input = parameters.TryGetValue("input", out JsonElement inputSpec) ? inputSpec.GetString() : null;
            switch (op)
            {
                case "rec.find_duplicate":
                    return PyLiteral.Repr(new List<object>(np.rec.find_duplicate((object[])items)));
                case "rec.format_parser.dtype":
                    return PyLiteral.Repr(np.lib.format.dtype_to_descr(new np.rec.format_parser(formats, names, titles, aligned, byteorder).dtype));
                case "rec.fromrecords":
                {
                    using NDArray source = parameters.TryGetValue("source_dtype", out JsonElement src)
                        ? MakeRecordConstructorSource(items, np.dtype(src.GetString())) : null;
                    using NDRecArray result = np.rec.fromrecords((object)source ?? items, dtype, shape, formats, names, titles, aligned, byteorder);
                    return DescribeRecordConstructorResult(result);
                }
                case "rec.fromstring":
                {
                    using NDArray source = input == "ndarray"
                        ? MakeRecordConstructorSource(items, np.dtype(parameters["source_dtype"].GetString())) : null;
                    object buffer = input switch
                    {
                        "bytes" => (ReadOnlyMemory<byte>)bytes,
                        "mutable" => bytes,
                        "ndarray" => source,
                        _ => Encoding.ASCII.GetString(bytes)
                    };
                    using NDRecArray result = np.rec.fromstring(buffer, dtype, shape, offset, formats, names, titles, aligned, byteorder);
                    if (parameters.ContainsKey("make_writable"))
                        result.setflags(write: true);
                    if (!parameters.ContainsKey("mutate"))
                        return DescribeRecordConstructorResult(result);
                    using NDArray column = result.field("a");
                    column.SetAtIndex<byte>(17, 0);
                    return $"{DescribeRecordConstructorResult(result)}:{Convert.ToHexString(bytes).ToLowerInvariant()}";
                }
                case "rec.fromfile" when input is "path" or "shared":
                {
                    string path = Path.GetTempFileName();
                    try
                    {
                        File.WriteAllBytes(path, bytes);
                        using FileStream keepOpen = input == "shared"
                            ? new FileStream(path, FileMode.Open, FileAccess.ReadWrite, FileShare.ReadWrite) : null;
                        using NDRecArray result = np.rec.fromfile(path, dtype, shape, offset, formats, names, titles, aligned, byteorder);
                        return DescribeRecordConstructorResult(result);
                    }
                    finally
                    {
                        File.Delete(path);
                    }
                }
                case "rec.fromfile":
                {
                    using MemoryStream file = new(bytes);
                    if (parameters.TryGetValue("position", out JsonElement position))
                        file.Position = position.GetInt64();
                    using NDRecArray result = np.rec.fromfile(file, dtype, shape, offset, formats, names, titles, aligned, byteorder);
                    return $"{DescribeRecordConstructorResult(result)}:{file.Position}";
                }
                case "rec.array":
                {
                    using MemoryStream file = input == "stream" ? new MemoryStream(bytes) : null;
                    object obj = file is not null ? file : input == "bytes" ? (ReadOnlyMemory<byte>)bytes : items;
                    using NDRecArray result = np.rec.array(obj, dtype, shape, offset, formats: formats, names: names,
                        titles: titles, aligned: aligned, byteorder: byteorder);
                    string description = DescribeRecordConstructorResult(result);
                    return file is null ? description : $"{description}:{file.Position}";
                }
                default:
                    throw new InvalidOperationException($"Unknown record constructor: {op}.");
            }
        }

        private static string DescribeRecordConstructorResult(NDRecArray result)
            => $"recarray:{PackedRecordText(result)}:{(result.flags.writeable ? 1 : 0)}:{(result.flags.owndata ? 1 : 0)}";

        private static NDArray MakeRecordConstructorSource(object items, DType dtype)
        {
            if (dtype.RecordLayout is null)
                return np.array((Array)items, dtype);
            object[] rows = (object[])items;
            NDArray source = new(dtype, Shape.Vector(rows.Length), fillZeros: true);
            for (int i = 0; i < rows.Length; i++)
                source.SetAtIndex(rows[i], i);
            return source;
        }

        private static object ReadRecordArgument(JsonElement value)
        {
            if (value.ValueKind == JsonValueKind.Null)
                return null;
            if (value.ValueKind == JsonValueKind.Array)
                return Array.ConvertAll(JsonSerializer.Deserialize<JsonElement[]>(value), ReadRecordArgument);
            if (value.ValueKind == JsonValueKind.Object)
                return new OracleRecordTuple((object[])ReadRecordArgument(value.GetProperty("tuple")));
            if (value.ValueKind == JsonValueKind.String)
                return value.GetString();
            if (value.ValueKind is JsonValueKind.True or JsonValueKind.False)
                return value.GetBoolean();
            if (value.TryGetInt64(out long integer))
                return integer;
            if (value.TryGetUInt64(out ulong unsigned))
                return unsigned;
            return value.GetDouble();
        }

        private sealed class OracleRecordTuple(object[] elements) : ITuple
        {
            public int Length => elements.Length;
            public object this[int index] => elements[index];
        }
    }
}
