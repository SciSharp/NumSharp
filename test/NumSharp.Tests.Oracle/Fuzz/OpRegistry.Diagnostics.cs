using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Runtime.InteropServices;
using System.Text.Json;
using System.Text.RegularExpressions;
using NumSharp.Backends;

namespace NumSharp.Tests.Fuzz
{
    public static partial class OpRegistry
    {
        private static string DiagnosticContract(string op, IReadOnlyDictionary<string, JsonElement> parameters)
        {
            if (op == "info")
                return InfoContract(parameters["case"].GetString());

            using StringWriter writer = new(CultureInfo.InvariantCulture);
            TextWriter original = Console.Out;
            Console.SetOut(writer);
            try
            {
                if (op == "show_config")
                    return ConfigContract(parameters["case"].GetString(), writer);
                np.show_runtime();
                using JsonDocument report = JsonDocument.Parse(writer.ToString());
                JsonElement root = report.RootElement;
                JsonElement simd = root.GetProperty("simd_extensions");
                TensorEngine engine = TensorEngine.Default;
                bool valid = SurfStr(parameters, "case") switch
                {
                    "result" => root.GetProperty("blas").GetProperty("backend").GetString() ==
                        (engine.Blas?.GetType().FullName ?? "managed"),
                    "version" => root.GetProperty("numsharp_version").GetString().Length != 0,
                    "platform" => root.GetProperty("dotnet").GetString() == RuntimeInformation.FrameworkDescription &&
                        root.GetProperty("process_architecture").GetString() == RuntimeInformation.ProcessArchitecture.ToString(),
                    "simd" => simd.GetProperty("found").ValueKind == JsonValueKind.Array &&
                        simd.GetProperty("not_found").ValueKind == JsonValueKind.Array,
                    _ => throw new InvalidOperationException("Unknown runtime diagnostic scenario.")
                };
                return valid.ToString();
            }
            finally
            {
                Console.SetOut(original);
            }
        }

        private static string InfoContract(string scenario)
        {
            using NDScope scope = NDScope.Open();
            object subject = scenario switch
            {
                "scalar" => (object)np.array(5),
                "row-major" => (object)np.arange(6L).reshape(2, 3),
                "fortran" => (object)np.asfortranarray(np.arange(6).astype(DType.Single).reshape(2, 3)),
                "swapped" => (object)np.arange(9).astype(DType.Int16).__array__(np.dtype(">i2"))["::-2"],
                "unaligned" => (object)np.ndarray(new Shape(2), DType.Int32, buffer: new byte[9], offset: 1),
                "structured-swapped-field" => (object)np.zeros(2, np.dtype([new DTypeField("v", np.dtype(">i4"))])),
                "empty" => (object)np.arange(3L)[":0"],
                "missing" => "numsharp_nonexistent", "named" => "fft", "self" => null,
                "poly-class" => "poly1d",
                "function" => (Func<NDArray, NDArray, NDArray>)np.polyval,
                _ => throw new InvalidOperationException(scenario),
            };
            using StringWriter output = new(CultureInfo.InvariantCulture) { NewLine = "\n" };
            np.info(subject, maxwidth: 40, output: output);
            string text = output.ToString();
            if (scenario == "named")
                return (text.Contains("*** Found in numpy.fft ***", StringComparison.Ordinal) &&
                    text.Contains("references found.", StringComparison.Ordinal)).ToString();
            if (scenario == "poly-class")
                return (text.Contains("*** Found in numpy ***", StringComparison.Ordinal) &&
                    text.Contains("poly1d(", StringComparison.Ordinal)).ToString();
            if (scenario == "self" || scenario == "function")
                return (!string.IsNullOrWhiteSpace(text)).ToString();
            return Regex.Replace(text, "data pointer: 0x[0-9a-f]+", "data pointer: <address>");
        }

        private static string ConfigContract(string scenario, StringWriter writer)
        {
            string mode = scenario switch
            {
                "dicts" => "dicts", "stdout" => "stdout", "unknown" => "invalid", "null" => null,
                _ => throw new InvalidOperationException(scenario),
            };
            string[] sections = ["Compilers", "Machine Information", "Build Dependencies", "SIMD Extensions"];
            Dictionary<string, object> config = np.show_config(mode);
            if (mode == "dicts")
                return (config is not null && Array.TrueForAll(sections, config.ContainsKey) &&
                    writer.GetStringBuilder().Length == 0).ToString();
            using JsonDocument report = JsonDocument.Parse(writer.ToString());
            return (config is null && Array.TrueForAll(sections, section => report.RootElement.TryGetProperty(section, out _))).ToString();
        }
    }
}
