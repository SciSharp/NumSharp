using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using NumSharp.Backends.Kernels;

namespace NumSharp.Tests.Fuzz.Cpu
{
    /// <summary>
    ///     One CPU configuration NumSharp's kernels can run under: the <c>DOTNET_*</c> switches that put a .NET process
    ///     into it, and the identity (<see cref="DirectILKernelGenerator.VectorBits"/> plus the instruction sets that must be
    ///     on or off) that proves a process really is in it.
    /// </summary>
    /// <remarks>
    ///     <para>
    ///         NumSharp has no switch of its own for its CPU paths: the vector width is read once per process from
    ///         <c>Vector512/256/128.IsHardwareAccelerated</c>, and about 350 branches test <c>Avx2.IsSupported</c>,
    ///         <c>Fma.IsSupported</c>, <c>Avx512F.IsSupported</c> and their siblings. Those are fixed when the runtime starts,
    ///         so a profile is a set of environment variables for a NEW process, never something a running process can
    ///         switch into.
    ///     </para>
    ///     <para>
    ///         FOOTGUN: the switches are a silent no-op when the runtime does not know them or groups them differently.
    ///         Measured 2026-12-17 on .NET 8.0.34 / 10.0.1: .NET 10 ignores <c>DOTNET_EnableFMA=0</c> (and every other
    ///         per-ISA switch inside an x86-64 level), while .NET 8's <c>DOTNET_EnableAVX2=0</c> alone leaves FMA and BMI on.
    ///         Each profile therefore carries the UNION of both runtimes' spellings, and a run is trusted only after
    ///         <see cref="Mismatch"/> confirmed the identity inside the process (<see cref="CpuProfileGuardTests"/>).
    ///     </para>
    /// </remarks>
    internal sealed class CpuProfile
    {
        /// <summary>The profile's name, used in test names, runsettings and <see cref="CpuProfiles.RequestVariable"/>.</summary>
        public string Name { get; }

        /// <summary>The process architecture the profile exists on; a profile is unreachable on any other.</summary>
        public Architecture Architecture { get; }

        /// <summary>
        ///     The <c>DOTNET_*</c> variables to set before the child runtime starts, in a stable order. Empty for a host's
        ///     unrestricted configuration.
        /// </summary>
        public IReadOnlyList<KeyValuePair<string, string>> Variables { get; }

        /// <summary>The <see cref="DirectILKernelGenerator.VectorBits"/> a process in this profile must report.</summary>
        public int VectorBits { get; }

        /// <summary>Instruction-set classes (<c>System.Runtime.Intrinsics.X86</c> / <c>Arm</c> names) that must be supported.</summary>
        public IReadOnlyList<string> On { get; }

        /// <summary>Instruction-set classes that must NOT be supported (the ones the variables switched off).</summary>
        public IReadOnlyList<string> Off { get; }

        /// <summary>
        ///     The instruction sets the HOST CPU must have for the profile to be reachable at all (the variables can only
        ///     switch features off, never on), read in an unrestricted process.
        /// </summary>
        public IReadOnlyList<string> NeedsHost { get; }

        /// <summary>Real hardware the profile stands for, for reports.</summary>
        public string RealCpus { get; }

        /// <summary>
        ///     The newest .NET major version that can still be switched into this profile, or <see cref="int.MaxValue"/>.
        /// </summary>
        /// <remarks>
        ///     Measured 2026-12-17: .NET 11 raised its x86-64 baseline to v2 (SSE4.2 + POPCNT) and ignores
        ///     <c>DOTNET_EnableSSE3=0</c> / <c>DOTNET_EnableSSE42=0</c>, so an SSE2-only process no longer exists there.
        /// </remarks>
        public int MaxRuntimeMajor { get; }

        /// <summary>
        ///     Whether a child in this profile also repeats the ownership sweeps (<see cref="CpuProfileChild.SweepCategory"/>).
        ///     Only <c>x64-scalar</c> does.
        /// </summary>
        /// <remarks>
        ///     The sweeps ask who disposes, owns and keeps alive what, and compare no number. They are most of the suite's time: 3.5
        ///     of 4.9 minutes on CI's Ubuntu runner, 4.3 of 7.9 on its Windows runner (2026-12-25). A CPU changes their answer only by
        ///     sending a call down another route of the C# code. Between the ordinary run and a process without SIMD, where every
        ///     kernel falls back, all routes are covered; the profiles in between change the width of the same kernels. Without SIMD
        ///     an Arm64 process takes the routes of an x64 one, so <c>arm64-scalar</c> does not repeat them.
        /// </remarks>
        public bool RunsTheSweeps => VectorBits == 0 && Architecture == Architecture.X64;

        /// <summary>Creates a profile; see the properties for the meaning of each argument.</summary>
        /// <param name="name">The profile's name.</param>
        /// <param name="architecture">The architecture it exists on.</param>
        /// <param name="variables">Space-separated <c>NAME=VALUE</c> pairs, or an empty string.</param>
        /// <param name="vectorBits">The VectorBits a process in the profile reports.</param>
        /// <param name="on">Space-separated ISA classes that must be supported.</param>
        /// <param name="off">Space-separated ISA classes that must not be supported.</param>
        /// <param name="needsHost">Space-separated ISA classes the host CPU must have.</param>
        /// <param name="realCpus">The real hardware the profile stands for.</param>
        /// <param name="maxRuntimeMajor">The newest .NET major version that can reach the profile (default: every one).</param>
        /// <exception cref="ArgumentException">A variable is not of the form <c>NAME=VALUE</c>.</exception>
        public CpuProfile(string name, Architecture architecture, string variables, int vectorBits, string on, string off,
            string needsHost, string realCpus, int maxRuntimeMajor = int.MaxValue)
        {
            MaxRuntimeMajor = maxRuntimeMajor;
            Name = name;
            Architecture = architecture;
            Variables = Split(variables).Select(pair =>
            {
                int eq = pair.IndexOf('=');
                if (eq <= 0)
                    throw new ArgumentException($"profile {name}: '{pair}' is not NAME=VALUE", nameof(variables));
                return new KeyValuePair<string, string>(pair.Substring(0, eq), pair.Substring(eq + 1));
            }).ToArray();
            VectorBits = vectorBits;
            On = Split(on);
            Off = Split(off);
            NeedsHost = Split(needsHost);
            RealCpus = realCpus;
        }

        /// <summary>
        ///     Why the CURRENT process is not in this profile, or <see langword="null"/> when it is.
        /// </summary>
        /// <returns>
        ///     <see langword="null"/> when the architecture, <see cref="DirectILKernelGenerator.VectorBits"/> and every
        ///     <see cref="On"/> / <see cref="Off"/> class match; otherwise one line naming each difference, so a switch the
        ///     runtime ignored shows up by name (for example <c>Fma is on, profile needs it off</c>).
        /// </returns>
        public string Mismatch()
        {
            var problems = new List<string>();
            if (RuntimeInformation.ProcessArchitecture != Architecture)
                problems.Add($"architecture is {RuntimeInformation.ProcessArchitecture}, profile needs {Architecture}");
            if (DirectILKernelGenerator.VectorBits != VectorBits)
                problems.Add($"VectorBits is {DirectILKernelGenerator.VectorBits}, profile needs {VectorBits}");
            var supported = CpuIdentity.SupportedIsas;
            foreach (string isa in On)
                if (!supported.Contains(isa))
                    problems.Add($"{isa} is off, profile needs it on");
            foreach (string isa in Off)
                if (supported.Contains(isa))
                    problems.Add($"{isa} is on, profile needs it off");
            return problems.Count == 0 ? null : string.Join("; ", problems);
        }

        /// <summary>
        ///     Whether a child process can be put into this profile on this host: the architecture matches, the runtime is
        ///     not newer than <see cref="MaxRuntimeMajor"/>, and the host's CPU has every <see cref="NeedsHost"/> instruction
        ///     set.
        /// </summary>
        /// <param name="hostIsas">The instruction sets of an unrestricted process on this host (<see cref="CpuIdentity.SupportedIsas"/>
        ///     read by the parent run).</param>
        /// <returns><see langword="true"/> when the profile is reachable from this host.</returns>
        /// <remarks>
        ///     Reads the host through the CALLING process: a parent that was itself started under restrictive variables
        ///     under-reports, so the profile runner is meant to run from an unrestricted test run (CI's, a developer's).
        ///     The child runs on the parent's runtime (same test assembly, same framework), so the parent's
        ///     <see cref="Environment.Version"/> is the child's.
        /// </remarks>
        public bool ReachableFrom(IReadOnlyCollection<string> hostIsas)
            => RuntimeInformation.ProcessArchitecture == Architecture
               && Environment.Version.Major <= MaxRuntimeMajor
               && NeedsHost.All(hostIsas.Contains);

        /// <summary>The variables as one <c>NAME=VALUE NAME=VALUE</c> string (for reports and shell replays).</summary>
        /// <returns>The variables joined by spaces, or <c>(none)</c>.</returns>
        public string VariablesText()
            => Variables.Count == 0 ? "(none)" : string.Join(" ", Variables.Select(v => v.Key + "=" + v.Value));

        /// <inheritdoc/>
        public override string ToString() => Name;

        /// <summary>Splits a space-separated list, dropping empty entries.</summary>
        /// <param name="text">The list, possibly empty.</param>
        /// <returns>The entries.</returns>
        private static string[] Split(string text)
            => text.Split(' ', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
    }

    /// <summary>
    ///     What the current process's CPU configuration is, read the same way NumSharp reads it.
    /// </summary>
    internal static class CpuIdentity
    {
        /// <summary>
        ///     Every <c>System.Runtime.Intrinsics.X86</c> / <c>Arm</c> instruction-set class whose <c>IsSupported</c> is true
        ///     in this process, by simple class name (<c>Avx2</c>, <c>Fma</c>, <c>AdvSimd</c>; nested classes as
        ///     <c>Avx512F.VL</c>).
        /// </summary>
        /// <remarks>
        ///     Read by reflection so the same code runs on net8.0 and net10.0, whose sets of ISA classes differ. The value is
        ///     a process constant (the runtime fixes it at start-up), so it is computed once.
        /// </remarks>
        public static readonly IReadOnlyCollection<string> SupportedIsas = ReadSupportedIsas();

        /// <summary>One line describing this process: architecture, runtime, VectorBits, Vector&lt;byte&gt; width and the ISA set.</summary>
        /// <returns>The description, for test output and failure messages.</returns>
        public static string Describe()
            => $"{RuntimeInformation.ProcessArchitecture} {RuntimeInformation.FrameworkDescription} " +
               $"VectorBits={DirectILKernelGenerator.VectorBits} Vector<byte>={System.Numerics.Vector<byte>.Count} " +
               $"V128={Vector128.IsHardwareAccelerated} V256={Vector256.IsHardwareAccelerated} " +
               $"V512={Vector512.IsHardwareAccelerated} | {string.Join(" ", SupportedIsas.OrderBy(s => s, StringComparer.Ordinal))}";

        /// <summary>Enumerates the supported ISA classes (see <see cref="SupportedIsas"/>).</summary>
        /// <returns>The set of supported class names.</returns>
        private static HashSet<string> ReadSupportedIsas()
        {
            var set = new HashSet<string>(StringComparer.Ordinal);
            foreach (Type t in typeof(Vector128).Assembly.GetTypes())
            {
                if (t.Namespace is not ("System.Runtime.Intrinsics.X86" or "System.Runtime.Intrinsics.Arm"))
                    continue;
                // Every ISA class (and nested .X64 / .Arm64 / .VL / .V256 / .V512 class) exposes a static bool IsSupported.
                PropertyInfo p = t.GetProperty("IsSupported", BindingFlags.Public | BindingFlags.Static);
                if (p == null || p.PropertyType != typeof(bool) || !(bool)p.GetValue(null))
                    continue;
                set.Add(t.IsNested ? t.DeclaringType!.Name + "." + t.Name : t.Name);
            }
            return set;
        }
    }

    /// <summary>
    ///     The CPU profiles the oracle replays under: every x86-64 level a .NET process can be switched down to, the AVX-512
    ///     widths, and arm64 with and without SIMD.
    /// </summary>
    /// <remarks>
    ///     <para>
    ///         The contract every profile is held to (the owner's decision of 2026-12-17): the ONE committed corpus, NumPy
    ///         2.5.4's win-amd64 wheel on an AVX2 host, bit for bit. A divergence under a profile is a NumSharp bug in that
    ///         path. Host rules that already exist (a generated NaN's sign on arm64, the host libm tiers, the NaN operand
    ///         order outside X86_V3) keep applying, because the corpus tests read the identity of the process they run in.
    ///     </para>
    ///     <para>
    ///         Variables are the union of the .NET 8 and .NET 10 spellings (see <see cref="CpuProfile"/>'s remarks):
    ///         <c>EnableAVX512F</c> / <c>EnableAVX512</c> both appear because the AVX-512 switch was renamed between the two,
    ///         and the per-ISA x86-64-v3 switches appear because only .NET 8 honours them one by one. The names each
    ///         runtime reads, taken from its <c>coreclr.dll</c> (2026-12-17): .NET 8.0.34 — <c>EnableHWIntrinsic</c>,
    ///         <c>EnableSSE</c> / <c>SSE2</c> / <c>SSE3</c> / <c>SSSE3</c> / <c>SSE41</c> / <c>SSE42</c> / <c>SSE3_4</c>,
    ///         <c>EnableAVX</c>, <c>EnableAVX2</c>, <c>EnableFMA</c>, <c>EnableBMI1</c> / <c>BMI2</c>, <c>EnableLZCNT</c>,
    ///         <c>EnableAVXVNNI</c>, <c>EnableAVX512F</c> / <c>BW</c> / <c>CD</c> / <c>DQ</c> / <c>VBMI</c> and their <c>_VL</c>
    ///         forms; .NET 10.0.1 — only groups: <c>EnableHWIntrinsic</c>, <c>EnableSSE42</c>, <c>EnableAVX</c>,
    ///         <c>EnableAVX2</c>, <c>EnableAVX512</c> / <c>AVX512v2</c> / <c>AVX512v3</c>, <c>EnableAVX10v1</c> /
    ///         <c>AVX10v2</c>, <c>EnableAPX</c> and a few extensions; .NET 11 drops <c>EnableSSE42</c> as well.
    ///     </para>
    /// </remarks>
    internal static class CpuProfiles
    {
        /// <summary>
        ///     The environment variable that names the profile a child run was started for. Set only in profile children;
        ///     its presence also stops the profile runner from recursing.
        /// </summary>
        public const string RequestVariable = "NUMSHARP_CPU_PROFILE";

        // The AVX-512 switches, both spellings: .NET 8 reads EnableAVX512F, later runtimes group the AVX-512 family.
        private const string NoAvx512 = "DOTNET_EnableAVX512F=0 DOTNET_EnableAVX512=0 DOTNET_EnableAVX10v1=0 DOTNET_EnableAVX10v2=0";

        /// <summary>Every profile, from the widest x86-64 configuration down, then arm64.</summary>
        public static readonly IReadOnlyList<CpuProfile> All = new[]
        {
            // AVX-512 at 512 bits. PreferredVectorBitWidth=512 forces the width .NET may otherwise lower on throttling parts.
            new CpuProfile("x64-v4", Architecture.X64, "DOTNET_PreferredVectorBitWidth=512", 512,
                on: "Avx512F Avx512BW Avx2 Fma", off: "", needsHost: "Avx512F Avx512BW",
                realCpus: "Skylake-X and later Xeons, Ice Lake, Sapphire Rapids, Zen 4/5"),
            // AVX-512 instruction sets at a 256-bit vector width: the Avx512F branches that do not read VectorBits.
            new CpuProfile("x64-v4@256", Architecture.X64, "DOTNET_PreferredVectorBitWidth=256", 256,
                on: "Avx512F Avx512BW Avx2 Fma", off: "", needsHost: "Avx512F Avx512BW",
                realCpus: "an AVX-512 CPU where .NET keeps 256-bit vectors"),
            // x86-64-v3: the reference configuration (the corpus host, this repository's development PC).
            new CpuProfile("x64-v3", Architecture.X64, NoAvx512, 256,
                on: "Avx2 Fma Bmi1 Bmi2 Lzcnt", off: "Avx512F", needsHost: "Avx2 Fma Bmi1 Bmi2 Lzcnt",
                realCpus: "Haswell and later, Zen 1-3"),
            // x86-64-v3 instruction sets at 128-bit width: the x86 128-bit kernel route with AVX2 helpers still on.
            new CpuProfile("x64-v3@128", Architecture.X64, "DOTNET_PreferredVectorBitWidth=128 " + NoAvx512, 128,
                on: "Avx2 Fma", off: "Avx512F", needsHost: "Avx2 Fma",
                realCpus: "an AVX2 PC run with DOTNET_PreferredVectorBitWidth=128"),
            // AVX without AVX2 / FMA / BMI / LZCNT (Sandy Bridge, Ivy Bridge: worker1).
            new CpuProfile("x64-avx", Architecture.X64,
                "DOTNET_EnableAVX2=0 DOTNET_EnableFMA=0 DOTNET_EnableBMI1=0 DOTNET_EnableBMI2=0 DOTNET_EnableLZCNT=0 " + NoAvx512,
                128, on: "Avx Sse42", off: "Avx2 Fma Bmi1 Bmi2 Lzcnt Avx512F", needsHost: "Avx",
                realCpus: "Sandy Bridge, Ivy Bridge"),
            // x86-64-v2: SSE4.2 + POPCNT, no AVX.
            new CpuProfile("x64-v2", Architecture.X64, "DOTNET_EnableAVX=0", 128,
                on: "Sse42 Popcnt", off: "Avx Avx2 Fma", needsHost: "Sse42",
                realCpus: "Nehalem, Westmere, AVX-less Pentium / Celeron / Atom"),
            // x86-64-v1: SSE2 only. .NET 8 needs SSE3=0, .NET 10 SSE42=0 (it groups SSE3..SSE4.2 + POPCNT).
            new CpuProfile("x64-v1", Architecture.X64, "DOTNET_EnableSSE3=0 DOTNET_EnableSSE42=0", 128,
                on: "Sse2", off: "Sse3 Ssse3 Sse41 Sse42", needsHost: "Sse2",
                realCpus: "early x86-64 (K8, Core 2 without SSE4)", maxRuntimeMajor: 10),
            // No hardware intrinsics: VectorBits 0, every kernel on its scalar route.
            new CpuProfile("x64-scalar", Architecture.X64, "DOTNET_EnableHWIntrinsic=0", 0,
                on: "", off: "Sse Sse2 X86Base", needsHost: "",
                realCpus: "NumSharp's VectorBits == 0 route (no SIMD)"),
            // arm64 NEON (Apple M, Graviton): the portable Vector128 route, no x86 intrinsics.
            new CpuProfile("arm64", Architecture.Arm64, "", 128,
                on: "AdvSimd", off: "", needsHost: "AdvSimd",
                realCpus: "Apple M-series, AWS Graviton, Ampere"),
            // arm64 without hardware intrinsics.
            new CpuProfile("arm64-scalar", Architecture.Arm64, "DOTNET_EnableHWIntrinsic=0", 0,
                on: "", off: "AdvSimd", needsHost: "",
                realCpus: "NumSharp's VectorBits == 0 route on arm64"),
        };

        /// <summary>Finds a profile by name.</summary>
        /// <param name="name">The profile name (case-sensitive, as in <see cref="All"/>).</param>
        /// <returns>The profile.</returns>
        /// <exception cref="ArgumentException">No profile has that name.</exception>
        public static CpuProfile Find(string name)
            => All.FirstOrDefault(p => p.Name == name)
               ?? throw new ArgumentException($"unknown CPU profile '{name}'; known: {string.Join(", ", All.Select(p => p.Name))}",
                   nameof(name));

        /// <summary>The profile this process was started for (<see cref="RequestVariable"/>), or <see langword="null"/> in an
        ///     ordinary run.</summary>
        public static string Requested => Environment.GetEnvironmentVariable(RequestVariable) is { Length: > 0 } v ? v : null;

        /// <summary>
        ///     The first profile whose identity the CURRENT process matches, or <see langword="null"/> when none does (a host
        ///     configuration no profile describes, such as AVX-512 at 128 bits).
        /// </summary>
        /// <returns>The matching profile.</returns>
        /// <remarks>
        ///     An ordinary (unrestricted) run is one of the profiles too, and the oracle's own in-process replay already covers
        ///     it; the profile runner uses this to skip spawning a child for the configuration the parent already is.
        /// </remarks>
        public static CpuProfile Current() => All.FirstOrDefault(p => p.Mismatch() == null);
    }
}
