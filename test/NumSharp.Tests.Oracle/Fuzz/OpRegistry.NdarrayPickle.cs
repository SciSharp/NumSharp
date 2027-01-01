using System;
using System.Collections.Generic;
using System.IO;
using System.Text.Json;
using NumSharp.Backends.Strings;

namespace NumSharp.Tests.Fuzz
{
    public static partial class OpRegistry
    {
        private static string ApplyNdarrayPickle(IReadOnlyDictionary<string, JsonElement> p)
        {
            using NDScope scope = NDScope.Open();
            string owner = p["owner"].GetString();
            string member = p["member"].GetString();
            string variant = p["variant"].GetString();
            string path = owner == "memmap" ? Path.GetTempFileName() : null;
            try
            {
                using NDArray source = MakePickleSource(owner, variant, path);
                if (member == "__setstate__")
                    return RestorePickleFixture(source, variant);

                using NDArrayPickleReduction reduction = member == "__reduce__"
                    ? source.__reduce__()
                    : source.__reduce_ex__(p["protocol"].GetInt32());
                bool mutate = p["mutate"].GetBoolean();
                string header = $"{reduction.ArrayType.Name}|{PickleTypeText(reduction.DType)}|"
                    + $"{string.Join(",", reduction.Dimensions.ToArray())}|{reduction.Order}|";
                if (reduction.State is { } state)
                {
                    string before = PickleValueText(state.Payload);
                    if (mutate)
                        source.flatiter[0] = 111;
                    return $"_reconstruct|{header}{state.Version}|{before}|{PickleValueText(state.Payload)}";
                }

                np.MemoryView buffer = reduction.Buffer;
                string rawBefore = buffer.hex();
                if (mutate)
                    source.flatiter[0] = 111;
                return $"_frombuffer|{header}{string.Join(",", reduction.InversePermutation.ToArray())}|"
                    + $"{(buffer.@readonly ? 1 : 0)}|{rawBefore}|{buffer.hex()}";
            }
            finally
            {
                if (path is not null)
                    File.Delete(path);
            }
        }

        private static NDArray MakePickleSource(string owner, string variant, string path)
        {
            if (owner != "ndarray")
                return (NDArray)BufferExportSource(owner, variant, path);
            return variant switch
            {
                "permuted" => np.arange(24, dtype: DType.Int16).reshape(2, 3, 4).transpose(1, 0, 2),
                "zero_width" => np.zeros(2, np.dtype("V0")),
                "ref_fortran" => np.array(new[,] { { "a", "b" }, { "c", "d" } },
                    dtype: np.dtypes.StringDType(), order: 'F'),
                _ => BufferArrayVariant(variant),
            };
        }

        private static string RestorePickleFixture(NDArray source, string variant)
        {
            using NDArrayPickleReduction recipe = source.__reduce__();
            NDArrayPickleState state = variant switch
            {
                "latin" => new(0, [2], DType.Int16, false, "1234"),
                "invalid_latin" => new(1, [1], DType.Int16, false, "ΩΩ"),
                "invalid_version" => new(2, [2], DType.Int16, false, new byte[4]),
                "negative_dim" => new(1, [-1], DType.Int16, false, Array.Empty<byte>()),
                "overflow" => new(1, [1L << 62, 4], DType.Int16, false, Array.Empty<byte>()),
                "overflow_before_zero" => new(1, [1L << 62, 0], DType.Int16, false, Array.Empty<byte>()),
                "wrong_size" => new(1, [2], DType.Int16, false, new byte[3]),
                "not_bytes" => new(1, [2], DType.Int16, false, new List<byte> { 1, 2, 3, 4 }),
                "not_list" => new(1, [2], np.dtypes.StringDType(), false, new byte[4]),
                "empty-c-strides" or "empty-f-strides" => new(1, [2, 0, 3], DType.Int16, variant == "empty-f-strides", Array.Empty<byte>()),
                _ => recipe.State,
            };
            source.__setstate__(state);
            if (variant is "empty-c-strides" or "empty-f-strides")
                return string.Join(",", source.strides);
            object payload;
            if (source.dtype.hasobject)
            {
                object[] items = new object[source.size];
                for (int i = 0; i < items.Length; i++)
                    items[i] = source.GetAtIndex(i);
                payload = items;
            }
            else
            {
                using np.MemoryView view = new(source, source, (int)BufferFlags.Strides, scalar: false);
                payload = view.tobytes();
            }
            return $"1|{PickleTypeText(source.dtype)}|{string.Join(",", source.shape)}|"
                + $"{(source.Shape.IsContiguous ? 1 : 0)}|{(source.Shape.IsFContiguous ? 1 : 0)}|"
                + $"{(source.Shape.IsWriteable ? 1 : 0)}|{PickleValueText(payload)}";
        }

        private static string PickleTypeText(DType dtype) => dtype.kind == 'T' ? "T" : dtype.str;

        private static string PickleValueText(object payload)
            => payload is byte[] bytes ? Convert.ToHexString(bytes).ToLowerInvariant()
                : "[" + string.Join(", ", Array.ConvertAll((object[])payload, value => NDPyObject.Repr(value))) + "]";
    }
}
