using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Numerics;
using System.Text.Json;

namespace NumSharp.Tests.Fuzz
{
    public static partial class OpRegistry
    {
        private static string ApplyBufferExport(IReadOnlyDictionary<string, JsonElement> parameters)
        {
            using NDScope scope = NDScope.Open();
            string owner = parameters["owner"].GetString();
            string phase = parameters["phase"].GetString();
            if (phase == "store")
                return ApplyBufferStore(parameters);
            string variant = parameters["variant"].GetString();
            long flags = phase == "buffer" ? parameters["flags"].GetInt64() : 0;
            string path = owner == "memmap" ? Path.GetTempFileName() : null;
            try
            {
                object exporter = BufferExportSource(owner, variant, path);
                using IDisposable mapped = exporter is NDMemmap memory ? memory : null;
                using np.MemoryView view = exporter is NDMaskedArray masked
                    ? masked.__buffer__(flags)
                    : phase == "buffer" ? ((NDArray)exporter).__buffer__(flags) : ((NDArray)exporter).data;
                if (phase == "snapshot")
                    ((NDArray)exporter).shape = [6];
                if (phase == "release")
                {
                    view.release();
                    view.release();
                    return view.format;
                }
                if (phase == "length")
                    return view.Length.ToString(CultureInfo.InvariantCulture);
                if (phase == "view-op")
                    return ApplyBufferViewOperation(view, exporter, parameters);

                return FormatBufferSnapshot(view, exporter, owner);
            }
            finally
            {
                if (path is not null)
                    File.Delete(path);
            }
        }

        private static string ApplyBufferStore(IReadOnlyDictionary<string, JsonElement> parameters)
        {
            DType dtype = np.dtype(parameters["dtype"].GetString());
            using NDArray array = np.zeros(2, dtype);
            using np.MemoryView view = array.data;
            JsonElement raw = parameters["value"];
            object value = raw.ValueKind == JsonValueKind.Number && raw.TryGetUInt64(out ulong unsigned) && unsigned > long.MaxValue
                ? unsigned : FromIterItem(raw);
            string result;
            try
            {
                view[0] = value;
                result = "ok";
            }
            catch (Exception error) when (error is TypeError or ValueError)
            {
                result = $"{error.GetType().Name}: {error.Message}";
            }
            return $"{result}|{view.hex()}";
        }

        private static string ApplyBufferViewOperation(np.MemoryView parent, object exporter,
            IReadOnlyDictionary<string, JsonElement> parameters)
        {
            string op = parameters["view_op"].GetString();
            if (op == "partial-index")
                return Convert.ToString(parent[1], CultureInfo.InvariantCulture);
            if (op == "tolist")
                return JsonSerializer.Serialize(parent.tolist());
            if (op == "iterate")
                return JsonSerializer.Serialize(parent.ToArray());
            string argument = parameters["argument"].GetString();
            using np.MemoryView child = op switch
            {
                "readonly" => parent.toreadonly(),
                "slice" => parent.slice(argument),
                _ => parent.cast(argument, parameters["target_shape"].Deserialize<long[]>())
            };
            if (parameters["release"].GetBoolean())
                parent.release();
            return FormatBufferSnapshot(child, exporter, "ndarray");
        }

        private static string FormatBufferSnapshot(np.MemoryView view, object exporter, string owner)
        {
            long width = view.itemsize;
            long length = view.nbytes;
            string c = view.hex();
            string f = Convert.ToHexString(view.tobytes("F")).ToLowerInvariant();
            if (owner is "long" or "ulong")
            {
                int expectedWidth = DTypeRegistry.CLongIs32Bit ? 4 : 8;
                string expected = expectedWidth == 4 ? "01000000" : "0100000000000000";
                width = width == expectedWidth ? 1 : 0;
                length = length == expectedWidth ? 1 : 0;
                c = c == expected ? "1" : "0";
                f = f == expected ? "1" : "0";
            }

            return FormattableString.Invariant(
                $"{view.format}|{view.ndim}|{string.Join(",", view.shape)}|{string.Join(",", view.strides)}|{width}|{length}|{(view.@readonly ? 1 : 0)}|{(view.c_contiguous ? 1 : 0)}|{(view.f_contiguous ? 1 : 0)}|{(ReferenceEquals(view.Exporter, exporter) ? 1 : 0)}|{c}|{f}");
        }

        private static object BufferExportSource(string owner, string variant, string path)
        {
            switch (owner)
            {
                case "memmap":
                    File.WriteAllBytes(path, [0, 0, 1, 0, 2, 0, 3, 0, 4, 0, 5, 0]);
                    return np.memmap(path, DType.Int16, mode: variant == "readonly" ? "r" : "r+", shape: new Shape(2, 3));
                case "char.chararray":
                    return np.@char.asarray(new object[] { new byte[] { 97, 99 }, new byte[] { 120, 121 } }, unicode: false);
                case "matrix":
                    return np.asmatrix(BufferArrayVariant(variant));
                case "ma.MaskedArray":
                {
                    NDArray array = BufferArrayVariant(variant);
                    return np.ma.array(array, mask: np.equal(np.remainder(array, (short)2), (short)0));
                }
                case "recarray":
                case "record":
                {
                    NDRecArray rows = np.rec.fromarrays([new short[] { 7, 8 }, new short[] { 3, 9 }], names: "x,y");
                    return owner == "record" ? rows.__getitem__(1) : rows;
                }
                case "ma.mrecords.MaskedRecords":
                    return np.ma.mrecords.fromarrays(
                        [np.ma.array(new short[] { 7, 8 }, mask: new[] { true, false }), new short[] { 3, 9 }], names: "x,y");
                case "ndarray":
                    return BufferArrayVariant(variant);
                default:
                    return BufferScalar(owner);
            }
        }

        private static NDArray BufferArrayVariant(string name)
        {
            switch (name)
            {
                case "bytes":
                    return np.arange(24, dtype: DType.Byte);
                case "empty_vector":
                    return np.zeros(0, DType.Byte);
                case "misaligned":
                {
                    DType packed = np.dtype([new DTypeField("value", DType.Int16, 1)]);
                    return np.frombuffer(new byte[] { 0, 1, 2, 3, 4, 5, 6, 7 }, packed, count: 2)["value"];
                }
                case "ordinary_scalar":
                    return np.array((short)5);
                case "empty":
                    return np.zeros(new Shape(2, 0, 3), DType.Int16, order: 'F');
                case "swapped":
                {
                    NDArray lane = np.zeros(3, np.dtype([new DTypeField("value", np.dtype(">i2"))]))["value"];
                    lane.SetAtIndex((short)1, 0);
                    lane.SetAtIndex((short)-2, 1);
                    lane.SetAtIndex((short)300, 2);
                    return lane["::-1"];
                }
                case "string":
                {
                    NDArray lane = np.zeros(2, np.dtype([new DTypeField("value", np.dtype(">U2"))]))["value"];
                    lane.SetAtIndex("é", 0);
                    lane.SetAtIndex("qr", 1);
                    return lane;
                }
                case "complex":
                    return np.array(new Complex64[] { new(1, 2), new(3, -4) });
                case "temporal":
                    return np.arange(3, dtype: DType.Int64).astype(np.dtype("timedelta64[D]"));
                case "datetime":
                    return np.array(new long[] { 19723, 19724 }).astype(np.dtype("datetime64[D]"));
                case "vstring":
                    return np.array(new[] { "0123456789abcdefghijkl", "sample" }, dtype: np.dtypes.StringDType());
                case "overlap":
                    return np.zeros(2, np.dtype([new DTypeField("a", DType.Int16), new DTypeField("b", DType.Int16, 1)]));
                case "nested":
                {
                    DType nested = np.dtype([new DTypeField("q", np.dtype(">i2")), new DTypeField("r", DType.SByte)]);
                    DType vector = np.dtype(DType.Single, [2, 3]);
                    return np.zeros(2, np.dtype([new DTypeField("nested", nested), new DTypeField("vector", vector)]));
                }
                case "bad-field-name":
                    return np.zeros(2, np.dtype([new DTypeField("x:y", DType.Int16)]));
            }
            NDArray array = np.arange(6, dtype: DType.Int16).reshape(2, 3);
            switch (name)
            {
                case "fortran": return array.T;
                case "reversed": return array[":", "::-1"];
                case "broadcast": return np.broadcast_to(array[":1"], array.Shape);
                case "readonly": array.setflags(write: false); break;
            }
            return array;
        }

        private static NDArray BufferScalar(string name)
        {
            if (name == "void")
                return np.frombuffer(new byte[] { 1, 2, 254 }, np.dtype("V3"))[0];
            if (name == "str_")
                return NDArray.Scalar("éQ");
            if (name == "datetime64")
                return np.array("2024-01-01", np.dtype("datetime64[D]")).PyArray_Return();
            if (name == "timedelta64")
                return NDArray.Scalar(3).astype(np.dtype("timedelta64[D]")).PyArray_Return();
            if (name == "csingle")
                return NDArray.Scalar(new Complex64(1, 2));
            if (name == "cdouble")
                return NDArray.Scalar(new Complex(1, 2));
            return NDArray.Scalar(1).astype(np.dtype(name)).PyArray_Return();
        }
    }
}
