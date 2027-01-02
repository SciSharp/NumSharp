using System;
using System.Linq;
using System.Text.Json;

namespace NumSharp.Tests.Fuzz.Cpu
{
    /// <summary>
    ///     Prints <see cref="CpuProfiles.All"/> as JSON for tools outside the test run, so they put a process into a
    ///     profile with exactly the variables the profile replays use (one source of truth for the switches).
    /// </summary>
    /// <remarks>
    ///     Used by <c>tools/cpu-path-reach/reach.py</c>, which runs the oracle once per profile under line coverage.
    ///     Invoke as <c>dotnet NumSharp.Tests.Oracle.dll --numsharp-cpu-profiles</c> from an UNRESTRICTED process: the
    ///     <c>reachable</c> flag reads this process's CPU (see <see cref="CpuProfile.ReachableFrom"/>).
    /// </remarks>
    internal static class CpuProfileTable
    {
        /// <summary>The command-line flag that selects this printer (see <c>LifetimeChildProgram.Main</c>).</summary>
        public const string Flag = "--numsharp-cpu-profiles";

        /// <summary>
        ///     Writes one JSON array to stdout: per profile its name, variables, expected VectorBits, the instruction sets
        ///     that must be on / off, whether this host can reach it, and whether this process already is in it.
        /// </summary>
        /// <returns>0 always.</returns>
        public static int Print()
        {
            var rows = CpuProfiles.All.Select(p => new
            {
                name = p.Name,
                architecture = p.Architecture.ToString(),
                variables = p.Variables.ToDictionary(v => v.Key, v => v.Value),
                vectorBits = p.VectorBits,
                on = p.On,
                off = p.Off,
                realCpus = p.RealCpus,
                reachable = p.ReachableFrom(CpuIdentity.SupportedIsas),
                current = p.Mismatch() == null,
            });
            Console.WriteLine(JsonSerializer.Serialize(rows, new JsonSerializerOptions { WriteIndented = true }));
            return 0;
        }
    }
}
