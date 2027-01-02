using System;
using System.Collections.Generic;
using System.Text.Json;

namespace NumSharp.Tests.Strings
{
    internal static partial class StringOracleOps
    {
        private static NDArray TextAt(NDArray operand, IReadOnlyDictionary<string, JsonElement> parameters)
        {
            JsonElement indices = parameters["indices"];
            object selection;
            if (indices.ValueKind == JsonValueKind.Object)
            {
                JsonElement tuple = indices.GetProperty("tuple");
                selection = ((object)Longs(tuple[0]), (object)Slice.All);
            }
            else
                selection = Longs(indices);

            Action<NDArray, object> update = parameters["name"].GetString() switch
            {
                "str_len" => np.ufunc.strings.str_len.at,
                "isalnum" => np.ufunc.strings.isalnum.at,
                "isalpha" => np.ufunc.strings.isalpha.at,
                "isdecimal" => np.ufunc.strings.isdecimal.at,
                "isdigit" => np.ufunc.strings.isdigit.at,
                "islower" => np.ufunc.strings.islower.at,
                "isnumeric" => np.ufunc.strings.isnumeric.at,
                "isspace" => np.ufunc.strings.isspace.at,
                "istitle" => np.ufunc.strings.istitle.at,
                "isupper" => np.ufunc.strings.isupper.at,
                _ => throw new InvalidOperationException("Unknown text ufunc method in the corpus.")
            };
            update(operand, selection);
            return operand;
        }
    }
}
