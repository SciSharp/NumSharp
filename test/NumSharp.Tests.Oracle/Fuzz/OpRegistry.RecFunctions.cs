using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text;
using System.Text.Json;
using Rfn = NumSharp.np.lib.recfunctions;

namespace NumSharp.Tests.Fuzz
{
    public static partial class OpRegistry
    {
        private static string ApplyRecFunctions(string name, IReadOnlyDictionary<string, JsonElement> p)
        {
            // The fixture inputs and any array results are local to the serialization of this case.
            using NDScope scope = NDScope.Open();
            NDArray loaded = ReadRecordFixture(p["input"], Flag(p, "source_aligned"));
            bool reverse = Flag(p, "reverse");
            NDArray input = !reverse ? loaded : name == "unstructured_to_structured" ? loaded[":, ::-1"] : loaded["::-1"];
            NDMaskedArray maskedInput = p.TryGetValue("source_mask", out JsonElement maskFixture)
                ? new NDMaskedArray(input, ReadRecordFixture(maskFixture)) : null;
            DType target = p.TryGetValue("target", out JsonElement operand)
                ? ReadRecordFixture(operand, Flag(p, "target_aligned")).dtype : null;
            DType castType = p.TryGetValue("cast_dtype", out JsonElement castSpec) ? np.dtype(castSpec.GetString()) : null;
            string casting = p.TryGetValue("casting", out JsonElement castingChoice) ? castingChoice.GetString() : "unsafe";
            bool copy = Flag(p, "copy");
            bool align = Flag(p, "align");
            bool recurse = Flag(p, "recurse");
            object result = name switch
            {
                "structured_to_unstructured" => maskedInput is null
                    ? (object)Rfn.structured_to_unstructured(input, castType, copy, casting)
                    : Rfn.structured_to_unstructured(maskedInput, castType, copy, casting),
                "unstructured_to_structured" => Rfn.unstructured_to_structured(input, target),
                "rename_fields" => Rfn.rename_fields(input, p["mapper"].Deserialize<Dictionary<string, string>>()),
                "repack_fields" => Flag(p, "descriptor") ? (object)Rfn.repack_fields(input.dtype, align, recurse) : Rfn.repack_fields(input, align, recurse),
                "drop_fields" => Rfn.drop_fields(input, p["names"].Deserialize<string[]>()),
                "require_fields" => Rfn.require_fields(input, target),
                "append_fields" => ReplayAppend(maskedInput is null ? input : maskedInput, p),
                _ => throw new NotSupportedException(name),
            };
            if (Flag(p, "flatten_result"))
                result = result is NDMaskedArray maskedRecords
                    ? Rfn.structured_to_unstructured(maskedRecords) : (object)Rfn.structured_to_unstructured((NDArray)result);
            return result switch
            {
                DType dtype => RecordFixtureLayout(dtype),
                NDMaskedArray masked => RecordFixtureLayout(masked.dtype) + "|" + JsonSerializer.Serialize(masked.shape) +
                    "|masked|" + JsonSerializer.Serialize(RecordFixtureValues(masked.tolist())),
                NDArray array => RecordFixtureLayout(array.dtype) + "|" + JsonSerializer.Serialize(array.shape) +
                    "|array|" + JsonSerializer.Serialize(RecordFixtureValues(array.tolist())),
                _ => throw new InvalidOperationException(),
            };
        }

        private static object RecordFixtureValues(object value)
            => value switch
            {
                float single => BitConverter.DoubleToUInt64Bits(single).ToString("x16", CultureInfo.InvariantCulture),
                double number => BitConverter.DoubleToUInt64Bits(number).ToString("x16", CultureInfo.InvariantCulture),
                NDArray array => RecordFixtureArrayValues(array),
                IEnumerable<object> items => items.Select(RecordFixtureValues).ToArray(),
                _ => value,
            };

        private static object RecordFixtureArrayValues(NDArray array)
        {
            using (array)
                return RecordFixtureValues(array.tolist());
        }

        private static NDArray ReadRecordFixture(JsonElement element, bool aligned = false)
        {
            NDArray input = np.load_npy(Convert.FromHexString(element.GetString()));
            if (!aligned || input.dtype.RecordLayout is not { } layout)
                return input;
            DTypeField[] fields = new DTypeField[layout.Ordered.Length];
            for (int i = 0; i < fields.Length; i++)
            {
                StructuredDTypeLayout.Field field = layout.Ordered[i];
                fields[i] = new DTypeField(field.Name, field.DType, field.Offset, field.Title);
            }
            return input.view(np.dtype(fields, align: true, itemsize: input.dtype.itemsize));
        }

        private static object ReplayAppend(object input, IReadOnlyDictionary<string, JsonElement> p)
        {
            string[] names = p["names"].Deserialize<string[]>();
            NDArray[] columns = p["data"].EnumerateArray().Select(item => ReadRecordFixture(item)).ToArray();
            object fill = p.TryGetValue("fill", out JsonElement supplied) ? supplied.GetInt32() : null;
            return names.Length == 1
                ? Rfn.append_fields(input, names[0], columns[0], usemask: Flag(p, "usemask"))
                : Rfn.append_fields(input, names, columns, fill_value: fill, usemask: Flag(p, "usemask"));
        }

        private static string RecordFixtureLayout(DType dtype)
        {
            if (dtype.SubarrayLayout is { } subarray)
                return "(" + RecordFixtureLayout(subarray.BaseType) + ":" + JsonSerializer.Serialize(subarray.CopyDimensions()) + ")";
            if (dtype.RecordLayout is not { } layout)
                return dtype.str;
            StringBuilder text = new();
            text.Append(CultureInfo.InvariantCulture, $"{dtype.itemsize}:{(dtype.isalignedstruct ? 1 : 0)}:[");
            bool comma = false;
            foreach (StructuredDTypeLayout.Field field in layout.Ordered)
            {
                if (comma)
                    text.Append(',');
                text.Append(CultureInfo.InvariantCulture, $"{field.Name}@{field.Offset}#{field.Title}=");
                text.Append(RecordFixtureLayout(field.DType));
                comma = true;
            }
            return text.Append(']').ToString();
        }

    }
}
