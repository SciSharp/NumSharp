using System;
using System.Collections.Generic;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;
using System.Runtime.Versioning;
using System.Text.Json;
using NumSharp.Backends;

namespace NumSharp
{
    public static partial class np
    {
        private static readonly JsonSerializerOptions s_diagnosticJson = new() { WriteIndented = true };

        /// <summary>Reports the build and portability configuration of the loaded NumSharp assembly.</summary>
        /// <param name="mode"><c>stdout</c> writes JSON and returns null. <c>dicts</c> returns the report directly.</param>
        /// <remarks>The report describes the managed assembly and its portable kernels. Loaded native backend
        /// details belong to <see cref="show_runtime"/>.</remarks>
        public static Dictionary<string, object> show_config(string mode = "stdout")
        {
            if (mode is not ("stdout" or "dicts"))
                throw new AttributeError("Invalid `mode`, use one of: stdout, dicts");

            Assembly assembly = typeof(np).Assembly;
            assembly.ManifestModule.GetPEKind(out PortableExecutableKinds pe, out ImageFileMachine machine);
            Dictionary<string, object> configuration = new(StringComparer.Ordinal)
            {
                ["Compilers"] = new Dictionary<string, object> { ["csharp"] = ".NET SDK" },
                ["Machine Information"] = new Dictionary<string, object>
                {
                    ["target_machine"] = machine.ToString(),
                    ["portable_executable_kind"] = pe.ToString(),
                },
                ["Build Dependencies"] = new Dictionary<string, object>
                {
                    ["blas"] = new Dictionary<string, object> { ["managed_kernels"] = true, ["native_linked"] = false },
                    ["lapack"] = new Dictionary<string, object> { ["native_linked"] = false, ["backend_at_runtime"] = true },
                },
                [".NET Information"] = new Dictionary<string, object>
                {
                    ["target_framework"] = assembly.GetCustomAttribute<TargetFrameworkAttribute>()?.FrameworkName,
                    ["configuration"] = assembly.GetCustomAttribute<AssemblyConfigurationAttribute>()?.Configuration,
                    ["version"] = DiagnosticVersion(assembly),
                },
                ["SIMD Extensions"] = new Dictionary<string, object>
                {
                    ["dispatch"] = new[] { "Vector128", "Vector256", "Vector512" },
                },
            };
            if (mode == "dicts")
                return configuration;
            Console.WriteLine(JsonSerializer.Serialize(configuration, s_diagnosticJson));
            return null;
        }

        /// <summary>Writes .NET, CPU, SIMD, threading and active BLAS backend information to standard output.</summary>
        /// <remarks>The BLAS section describes the backend attached to the default tensor engine. It does not
        /// load a backend or scan unrelated native libraries in the process.</remarks>
        public static void show_runtime()
        {
            TensorEngine engine = TensorEngine.Default;
            IBlasBackend blas = engine.Blas;
            Dictionary<string, object> runtime = new(StringComparer.Ordinal)
            {
                ["numsharp_version"] = DiagnosticVersion(typeof(np).Assembly),
                ["dotnet"] = RuntimeInformation.FrameworkDescription,
                ["os"] = RuntimeInformation.OSDescription,
                ["process_architecture"] = RuntimeInformation.ProcessArchitecture.ToString(),
                ["runtime_identifier"] = RuntimeInformation.RuntimeIdentifier,
                ["simd_extensions"] = RuntimeSimd(),
                ["threads"] = new Dictionary<string, object>
                {
                    ["processor_count"] = Environment.ProcessorCount,
                    ["managed_parallelism"] = MultiThread.Enabled,
                    ["managed_thread_limit"] = MultiThread.MaxThreads,
                },
                ["blas"] = new Dictionary<string, object>
                {
                    ["engine"] = engine.GetType().FullName,
                    ["backend"] = blas?.GetType().FullName ?? "managed",
                    ["library_info"] = blas?.Info,
                },
            };
            Console.WriteLine(JsonSerializer.Serialize(runtime, s_diagnosticJson));
        }

        private static Dictionary<string, object> RuntimeSimd()
        {
            List<string> found = new(), absent = new();
            void Add(string name, bool supported) => (supported ? found : absent).Add(name);

            Add("Vector128", Vector128.IsHardwareAccelerated);
            Add("Vector256", Vector256.IsHardwareAccelerated);
            Add("Vector512", Vector512.IsHardwareAccelerated);
            if (RuntimeInformation.ProcessArchitecture is Architecture.X64 or Architecture.X86)
            {
                Add("SSE2", Sse2.IsSupported);
                Add("SSE3", Sse3.IsSupported);
                Add("SSSE3", Ssse3.IsSupported);
                Add("SSE41", Sse41.IsSupported);
                Add("SSE42", Sse42.IsSupported);
                Add("AVX", Avx.IsSupported);
                Add("AVX2", Avx2.IsSupported);
                Add("FMA3", Fma.IsSupported);
                Add("AVX512F", Avx512F.IsSupported);
            }
            if (RuntimeInformation.ProcessArchitecture is Architecture.Arm64 or Architecture.Arm)
                Add("AdvSimd", AdvSimd.IsSupported);
            return new Dictionary<string, object> { ["found"] = found, ["not_found"] = absent };
        }

        private static string DiagnosticVersion(Assembly assembly) =>
            assembly.GetCustomAttribute<AssemblyInformationalVersionAttribute>()?.InformationalVersion
            ?? assembly.GetName().Version?.ToString() ?? string.Empty;
    }
}
