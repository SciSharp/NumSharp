using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text.Json;
using NumSharp.Backends.Strings;

namespace NumSharp.Tests.Fuzz
{
    public static partial class OpRegistry
    {
        private static string ApplyNumpyVersion(IReadOnlyDictionary<string, JsonElement> parameters)
        {
            string api = SurfStr(parameters, "api");
            string member = api[(api.LastIndexOf('.') + 1)..];
            np.lib.NumpyVersion version = new(SurfNullableStr(parameters, "version"));
            if (parameters.ContainsKey("clear_vstring"))
                version.vstring = null;
            if (parameters.ContainsKey("clear_prerelease"))
                version.pre_release = null;
            if (parameters.TryGetValue("other", out JsonElement operand))
            {
                object other = parameters.ContainsKey("version_object")
                    ? new np.lib.NumpyVersion(operand.GetString()) : operand.GetString();
                if (parameters.ContainsKey("clear_other_prerelease"))
                    ((np.lib.NumpyVersion)other).pre_release = null;
                bool comparison = member switch
                {
                    "__lt__" => version.__lt__(other),
                    "__le__" => version.__le__(other),
                    "__eq__" => version.__eq__(other),
                    "__ne__" => version.__ne__(other),
                    "__gt__" => version.__gt__(other),
                    "__ge__" => version.__ge__(other),
                    _ => throw new ArgumentOutOfRangeException(nameof(member)),
                };
                return NDPyObject.Repr(comparison);
            }

            return member switch
            {
                "vstring" => version.vstring,
                "version" => version.version,
                "major" => version.major.ToString(CultureInfo.InvariantCulture),
                "minor" => version.minor.ToString(CultureInfo.InvariantCulture),
                "bugfix" => version.bugfix.ToString(CultureInfo.InvariantCulture),
                "pre_release" => version.pre_release,
                "is_devversion" => NDPyObject.Repr(version.is_devversion),
                "__repr__" => version.__repr__(),
                _ => throw new ArgumentOutOfRangeException(nameof(member)),
            };
        }
    }
}
