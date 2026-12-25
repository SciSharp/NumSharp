using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Security;
using System.Text;
using System.Threading;
using System.Xml.Linq;

namespace NumSharp.Tests.Fuzz.Cpu
{
    /// <summary>One failed test of a profile child, as its TRX recorded it.</summary>
    /// <param name="Test">The test's name (the TRX <c>testName</c>, data row included).</param>
    /// <param name="Message">The first part of its failure message.</param>
    internal sealed record CpuProfileFailure(string Test, string Message);

    /// <summary>The outcome of replaying the oracle in one profile child.</summary>
    /// <param name="Profile">The profile the child was started for.</param>
    /// <param name="Elapsed">Wall-clock time of the child, start to exit.</param>
    /// <param name="TimedOut">True when <see cref="CpuProfileChild.Timeout"/> expired and the child was killed.</param>
    /// <param name="ExitCode">The <c>dotnet test</c> exit code (-1 when killed).</param>
    /// <param name="Counters">The TRX result counters (total, passed, failed, ...), or null when no TRX was written.</param>
    /// <param name="Failures">Every failed test, in TRX order.</param>
    /// <param name="GuardPassed">True when <see cref="CpuProfileGuardTests"/> ran in the child and passed: only then did the
    ///     child really run in <paramref name="Profile"/>.</param>
    /// <param name="TrxPath">The child's TRX file (null when none was written).</param>
    /// <param name="LogPath">The child's captured console output.</param>
    /// <param name="InFlight">The tests VSTest's hang blame found still running when it ended the child's test host (its
    ///     sequence file's <c>Completed="False"</c> entries); empty when the blame did not fire.</param>
    /// <param name="HangLimit">The per-test limit the child's hang blame ran with.</param>
    internal sealed record CpuProfileRun(CpuProfile Profile, TimeSpan Elapsed, bool TimedOut, int ExitCode,
        IReadOnlyDictionary<string, int> Counters, IReadOnlyList<CpuProfileFailure> Failures, bool GuardPassed,
        string TrxPath, string LogPath, IReadOnlyList<string> InFlight, TimeSpan HangLimit)
    {
        /// <summary>True when the child really ran in its profile, ran to its end, and every test it ran passed.</summary>
        /// <remarks>
        ///     The exit code and <see cref="InFlight"/> matter on their own: a child whose test host the hang blame ended
        ///     still writes a TRX whose counters show no failure (the hung test has no result at all), and only exits 1.
        /// </remarks>
        public bool Clean => !TimedOut && ExitCode == 0 && InFlight.Count == 0 && GuardPassed && Counters != null
                             && Failures.Count == 0
                             && Counters.GetValueOrDefault("failed") == 0 && Counters.GetValueOrDefault("error") == 0
                             && Counters.GetValueOrDefault("timeout") == 0 && Counters.GetValueOrDefault("aborted") == 0;

        /// <summary>
        ///     A report of the run for a test failure message: what was run, the counters, and every failed test with the
        ///     start of its message (at most <paramref name="maxFailures"/> of them; the TRX holds the rest).
        /// </summary>
        /// <param name="maxFailures">How many failed tests to list.</param>
        /// <returns>The multi-line report.</returns>
        public string Report(int maxFailures = 40)
        {
            var sb = new StringBuilder();
            sb.Append($"CPU profile {Profile.Name} ({Profile.VariablesText()}): ");
            if (TimedOut)
                sb.Append($"TIMED OUT after {Elapsed.TotalMinutes:F1} min. ");
            else
                sb.Append($"exit {ExitCode} after {Elapsed.TotalMinutes:F1} min. ");
            if (Counters == null)
                sb.Append("No TRX was written (the child crashed or never started). ");
            else
                sb.Append(string.Join(", ", Counters.Where(kv => kv.Value != 0).Select(kv => $"{kv.Key} {kv.Value}"))).Append(". ");
            if (!GuardPassed)
                sb.Append("The identity guard did NOT pass, so the child cannot be trusted to have run in this profile. ");
            sb.AppendLine();
            if (InFlight.Count > 0)
                sb.AppendLine($"  HUNG: VSTest's hang blame ended the test host when a test passed {HangLimit.TotalMinutes:F1} min; " +
                              $"still running: {string.Join(", ", InFlight)}");
            foreach (CpuProfileFailure f in Failures.Take(maxFailures))
                sb.AppendLine($"  FAILED {f.Test}: {f.Message}");
            if (Failures.Count > maxFailures)
                sb.AppendLine($"  ... and {Failures.Count - maxFailures} more failed tests");
            sb.AppendLine($"  TRX: {TrxPath ?? "(none)"}");
            sb.Append($"  log: {LogPath}");
            return sb.ToString();
        }
    }

    /// <summary>
    ///     Replays the Oracle assembly's tests in a child <c>dotnet test</c> run whose test host starts in a CPU profile.
    /// </summary>
    /// <remarks>
    ///     <para>
    ///         Why a whole child test run and not a custom replay entry point: the child then runs the tests an ordinary run
    ///         does (every corpus tier, the string and text-I/O oracles, the self-tests), so no tier can silently drop out of
    ///         the profile coverage, and a test added later is covered without touching this file. The one group that is left
    ///         out has to say so itself: the ownership sweeps (<see cref="SweepCategory"/>), which compare no number, run only
    ///         in the x64 child without SIMD.
    ///     </para>
    ///     <para>
    ///         The profile's variables reach only the child's TEST HOST (through the runsettings' <c>EnvironmentVariables</c>),
    ///         never the <c>dotnet test</c> driver, so the driver is not slowed by a scalar profile. Any <c>DOTNET_Enable*</c> /
    ///         <c>DOTNET_PreferredVectorBitWidth</c> inherited from the parent is removed first: a child starts from the
    ///         host's unrestricted configuration plus exactly its profile's switches.
    ///     </para>
    /// </remarks>
    internal static class CpuProfileChild
    {
        /// <summary>
        ///     The test category of the ownership sweeps: tests that replay the corpus to see who disposes, owns and keeps alive what, or
        ///     that the library's own calls reach no rule of a subclass.
        /// </summary>
        /// <remarks>
        ///     Give it to a new test only when it compares no number with NumPy's. A test that carries it is replayed by the ordinary run
        ///     and by <c>x64-scalar</c> (<see cref="CpuProfile.RunsTheSweeps"/>), so a wrong mark takes a test of values out of
        ///     every other CPU path.
        /// </remarks>
        internal const string SweepCategory = "OwnershipSweep";

        /// <summary>The TRX namespace of a VSTest results file.</summary>
        private static readonly XNamespace Trx = "http://microsoft.com/schemas/VisualStudio/TeamTest/2010";

        /// <summary>
        ///     The longest a profile child may run before it is killed and reported as timed out: 60 minutes, or
        ///     <c>NUMSHARP_CPU_PROFILE_TIMEOUT_MINUTES</c>.
        /// </summary>
        /// <remarks>
        ///     Generous on purpose: the scalar profile runs every kernel without SIMD, and a 4-vCPU CI runner shares its cores
        ///     between the parent and several children. A HUNG case is still caught much earlier, by the corpus tests' own
        ///     per-case watchdog inside the child.
        /// </remarks>
        public static TimeSpan Timeout =>
            int.TryParse(Environment.GetEnvironmentVariable("NUMSHARP_CPU_PROFILE_TIMEOUT_MINUTES"), out int m) && m > 0
                ? TimeSpan.FromMinutes(m)
                : TimeSpan.FromMinutes(60);

        /// <summary>The variable that sets <see cref="HangTimeout"/> in minutes.</summary>
        internal const string HangVariable = "NUMSHARP_CPU_PROFILE_HANG_MINUTES";

        /// <summary>
        ///     How long ONE test in a child may run before VSTest's hang blame ends the child's test host and names the
        ///     tests in flight: half of <see cref="Timeout"/> (30 minutes by default), or <see cref="HangVariable"/>.
        /// </summary>
        /// <remarks>
        ///     The case watchdog only covers a corpus case's own work; a hang anywhere else (a class initializer, a
        ///     non-corpus test, the test framework) left nothing but the whole child's timeout: the net10.0 x64-scalar child
        ///     that hung once on 2026-12-17 reported "TIMED OUT, no TRX" and nothing else, and four reruns did not hang
        ///     again. Half the budget keeps the slowest legitimate test (a few minutes without SIMD, tens under arm64
        ///     emulation with its raised timeout) far below it, and still leaves time for the child to report.
        /// </remarks>
        public static TimeSpan HangTimeout =>
            int.TryParse(Environment.GetEnvironmentVariable(HangVariable), out int m) && m > 0
                ? TimeSpan.FromMinutes(m)
                : TimeSpan.FromTicks(Timeout.Ticks / 2);

        /// <summary>
        ///     The test filter a child runs: CI's oracle filter minus the source-scanning <c>Layering</c> tests and, except in
        ///     <c>x64-scalar</c>, the ownership sweeps (or <c>NUMSHARP_CPU_PROFILE_FILTER</c>), never the profile replay tests
        ///     themselves, and always the identity guard.
        /// </summary>
        /// <param name="profile">The child's profile; it decides whether the sweeps run.</param>
        /// <returns>A VSTest <c>--filter</c> expression.</returns>
        /// <remarks>
        ///     The guard is OR-ed back in whatever the base filter selects, because a child whose identity was never checked
        ///     proves nothing (<see cref="CpuProfileRun.GuardPassed"/>). <c>NUMSHARP_CPU_PROFILE_FILTER</c> narrows a local
        ///     investigation, for example to <c>TestCategory=FuzzMatrix</c>. <c>Layering</c> is left out by default: those
        ///     tests read the repository's source files and run no kernel, so a child would only repeat the parent's verdict
        ///     (and a layering failure would then fail every profile at once, hiding what is profile-specific).
        /// </remarks>
        public static string Filter(CpuProfile profile)
        {
            string baseFilter = Environment.GetEnvironmentVariable("NUMSHARP_CPU_PROFILE_FILTER");
            if (string.IsNullOrWhiteSpace(baseFilter))
            {
                baseFilter = "TestCategory!=OpenBugs&TestCategory!=HighMemory&TestCategory!=Layering";
                if (!profile.RunsTheSweeps)
                    baseFilter += "&TestCategory!=" + SweepCategory;
                if (!RuntimeInformation.IsOSPlatform(OSPlatform.Windows))
                    baseFilter += "&TestCategory!=WindowsOnly";
            }
            return $"(({baseFilter})&TestCategory!={CpuProfileReplayTests.Category})" +
                   $"|FullyQualifiedName~{typeof(CpuProfileGuardTests).FullName}";
        }

        /// <summary>
        ///     Runs this assembly's tests (<see cref="Filter(CpuProfile)"/>) in a child test run under <paramref name="profile"/> and
        ///     collects the outcome from its TRX.
        /// </summary>
        /// <param name="profile">The profile to start the child's test host in.</param>
        /// <param name="workRoot">The directory to write the child's runsettings, TRX and log under (one subdirectory per
        ///     profile).</param>
        /// <param name="cancel">Cancels the wait; the child is killed.</param>
        /// <param name="filterOverride">A VSTest filter to run instead of <see cref="Filter(CpuProfile)"/> (the runner's self-tests run
        ///     only the guard tests); null for the ordinary replay.</param>
        /// <param name="extraVariables">Variables added to the child's test host beside the profile's (the self-tests'
        ///     failure switch); null for none.</param>
        /// <param name="hangTimeout">The per-test hang blame limit; null for <see cref="HangTimeout"/> (the self-test
        ///     passes a few seconds).</param>
        /// <returns>The run's outcome; never null, also for a crash, a hang or a timeout.</returns>
        /// <exception cref="InvalidOperationException">The child <c>dotnet test</c> process could not be started.</exception>
        /// <exception cref="OperationCanceledException"><paramref name="cancel"/> was signalled.</exception>
        public static CpuProfileRun Replay(CpuProfile profile, string workRoot, CancellationToken cancel = default,
            string filterOverride = null, IReadOnlyDictionary<string, string> extraVariables = null,
            TimeSpan? hangTimeout = null)
        {
            TimeSpan hang = hangTimeout ?? HangTimeout;
            string dir = Path.Combine(workRoot, profile.Name.Replace('@', '_'));
            Directory.CreateDirectory(dir);
            string runsettings = Path.Combine(dir, "profile.runsettings");
            string trxName = profile.Name.Replace('@', '_') + ".trx";
            string log = Path.Combine(dir, "child.log");
            File.WriteAllText(runsettings, RunSettings(profile, extraVariables));

            string dll = typeof(CpuProfileChild).Assembly.Location;
            var psi = new ProcessStartInfo(DotnetHost())
            {
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                UseShellExecute = false,
                CreateNoWindow = true,
                WorkingDirectory = dir,
            };
            foreach (string arg in new[]
                     {
                         "test", dll, "--filter", filterOverride ?? Filter(profile), "--settings", runsettings,
                         "--logger", "trx;LogFileName=" + trxName, "--results-directory", dir,
                         // A test that runs past the limit ends the test host and leaves a sequence file naming the tests
                         // in flight (no dump: the names are what a report needs, and a dump of a big run is gigabytes).
                         "--blame-hang", "--blame-hang-timeout", $"{Math.Max(1L, (long)hang.TotalSeconds)}s",
                         "--blame-hang-dump-type", "none",
                     })
                psi.ArgumentList.Add(arg);
            // Start every child from the host's unrestricted configuration: an inherited switch would stack on top of the
            // profile's and the guard would (rightly) reject the run. The profile's own switches travel in the runsettings.
            foreach (string key in psi.Environment.Keys.ToArray())
                if (key.StartsWith("DOTNET_Enable", StringComparison.OrdinalIgnoreCase)
                    || key.Equals("DOTNET_PreferredVectorBitWidth", StringComparison.OrdinalIgnoreCase)
                    || key.Equals(CpuProfiles.RequestVariable, StringComparison.OrdinalIgnoreCase))
                    psi.Environment.Remove(key);
            // A dump of a crashed child is not wanted; its log and TRX say what happened.
            psi.Environment["DOTNET_DbgEnableMiniDump"] = "0";

            var output = new StringBuilder();
            var sw = Stopwatch.StartNew();
            using var p = Process.Start(psi) ?? throw new InvalidOperationException("could not start the profile child");
            // Both streams are drained asynchronously: a child that fills a pipe while this side waits would deadlock.
            p.OutputDataReceived += (_, e) => { if (e.Data != null) lock (output) output.AppendLine(e.Data); };
            p.ErrorDataReceived += (_, e) => { if (e.Data != null) lock (output) output.AppendLine(e.Data); };
            p.BeginOutputReadLine();
            p.BeginErrorReadLine();

            bool timedOut = false;
            using (cancel.Register(() => Kill(p)))
            {
                if (!p.WaitForExit((int)Math.Min(int.MaxValue, Timeout.TotalMilliseconds)))
                {
                    timedOut = true;
                    Kill(p);
                }
                p.WaitForExit(); // flushes the asynchronous readers
            }
            sw.Stop();
            cancel.ThrowIfCancellationRequested();
            lock (output)
                File.WriteAllText(log, output.ToString());

            IReadOnlyList<string> inFlight = ReadInFlight(dir);
            string trx = Directory.EnumerateFiles(dir, trxName, SearchOption.AllDirectories).FirstOrDefault();
            if (trx == null)
                return new CpuProfileRun(profile, sw.Elapsed, timedOut, timedOut ? -1 : p.ExitCode, null,
                    Array.Empty<CpuProfileFailure>(), false, null, log, inFlight, hang);

            var (counters, failures, guardPassed) = ReadTrx(trx);
            return new CpuProfileRun(profile, sw.Elapsed, timedOut, timedOut ? -1 : p.ExitCode, counters, failures,
                guardPassed, trx, log, inFlight, hang);
        }

        /// <summary>
        ///     The tests VSTest's hang (or crash) blame recorded as started but not completed: the <c>Completed="False"</c>
        ///     entries of every <c>Sequence_*.xml</c> under <paramref name="dir"/>. VSTest writes the file only when it ends
        ///     a test host early (a run that finishes says "Sequence file will not be generated"), and it may write the
        ///     same file twice (the attachment and its <c>In</c> copy), hence the distinct names.
        /// </summary>
        /// <param name="dir">The child's results directory.</param>
        /// <returns>The in-flight tests' fully qualified names; empty when the blame never fired.</returns>
        internal static IReadOnlyList<string> ReadInFlight(string dir)
        {
            var names = new List<string>();
            foreach (string file in Directory.EnumerateFiles(dir, "Sequence_*.xml", SearchOption.AllDirectories))
            {
                XDocument doc;
                try
                {
                    doc = XDocument.Load(file);
                }
                catch (System.Xml.XmlException)
                {
                    continue;   // a file the dying host left half-written: the other copy, or the log, still tells
                }
                foreach (XElement t in doc.Descendants("Test"))
                    if (string.Equals((string)t.Attribute("Completed"), "False", StringComparison.OrdinalIgnoreCase)
                        && (string)t.Attribute("Name") is { } name && !names.Contains(name))
                        names.Add(name);
            }
            return names;
        }

        /// <summary>
        ///     The runsettings that put the child's test host into <paramref name="profile"/>: its variables plus
        ///     <see cref="CpuProfiles.RequestVariable"/> (which the guard checks and which stops the child from recursing).
        /// </summary>
        /// <param name="profile">The profile.</param>
        /// <param name="extraVariables">More variables for the test host (null for none); they come after the profile's,
        ///     so a name that repeats one of them is the caller's bug (VSTest would keep one of the two).</param>
        /// <returns>The runsettings XML.</returns>
        internal static string RunSettings(CpuProfile profile, IReadOnlyDictionary<string, string> extraVariables = null)
        {
            var sb = new StringBuilder();
            sb.AppendLine("<RunSettings>");
            sb.AppendLine("  <RunConfiguration>");
            sb.AppendLine("    <EnvironmentVariables>");
            var extra = (extraVariables ?? new Dictionary<string, string>()).Select(kv => (kv.Key, kv.Value));
            foreach (var (name, value) in profile.Variables.Select(v => (v.Key, v.Value))
                         .Append((CpuProfiles.RequestVariable, profile.Name)).Concat(extra))
                sb.AppendLine($"      <{name}>{SecurityElement.Escape(value)}</{name}>");
            sb.AppendLine("    </EnvironmentVariables>");
            sb.AppendLine("  </RunConfiguration>");
            sb.AppendLine("</RunSettings>");
            return sb.ToString();
        }

        /// <summary>Reads a TRX file's counters, its failed tests and whether the identity guard passed.</summary>
        /// <param name="trx">The TRX path.</param>
        /// <returns>The counters by name, the failed tests, and the guard verdict.</returns>
        /// <exception cref="System.Xml.XmlException">The file is not well-formed XML (a child killed while writing it).</exception>
        internal static (Dictionary<string, int> Counters, List<CpuProfileFailure> Failures, bool GuardPassed) ReadTrx(string trx)
        {
            XDocument doc = XDocument.Load(trx);
            var counters = new Dictionary<string, int>(StringComparer.Ordinal);
            XElement c = doc.Root?.Element(Trx + "ResultSummary")?.Element(Trx + "Counters");
            if (c != null)
                foreach (XAttribute a in c.Attributes())
                    if (int.TryParse(a.Value, out int v))
                        counters[a.Name.LocalName] = v;

            var failures = new List<CpuProfileFailure>();
            bool guardPassed = false;
            string guardName = nameof(CpuProfileGuardTests.ThisProcess_IsInTheCpuProfileItWasStartedFor);
            foreach (XElement r in doc.Descendants(Trx + "UnitTestResult"))
            {
                string name = (string)r.Attribute("testName") ?? "?";
                string outcome = (string)r.Attribute("outcome") ?? "";
                if (name.StartsWith(guardName, StringComparison.Ordinal) && outcome == "Passed")
                    guardPassed = true;
                if (outcome is "Failed" or "Error" or "Timeout" or "Aborted")
                {
                    string message = (string)r.Descendants(Trx + "Message").FirstOrDefault() ?? outcome;
                    failures.Add(new CpuProfileFailure(name, Shorten(message, 600)));
                }
            }
            return (counters, failures, guardPassed);
        }

        /// <summary>Cuts a message to one line of at most <paramref name="max"/> characters.</summary>
        /// <param name="message">The message.</param>
        /// <param name="max">The longest result.</param>
        /// <returns>The shortened, single-line message.</returns>
        private static string Shorten(string message, int max)
        {
            string one = message.Replace("\r", "").Replace('\n', ' ');
            return one.Length <= max ? one : one.Substring(0, max) + " ...";
        }

        /// <summary>Kills the child and its process tree, ignoring a child that already exited.</summary>
        /// <param name="p">The child process.</param>
        private static void Kill(Process p)
        {
            try
            {
                if (!p.HasExited)
                    p.Kill(entireProcessTree: true);
            }
            catch (InvalidOperationException)
            {
                // Exited between the check and the kill.
            }
        }

        /// <summary>
        ///     The <c>dotnet</c> host to start the child with: <c>DOTNET_HOST_PATH</c> (set by the SDK for test runs), else
        ///     the host beside the running shared framework, else <c>dotnet</c> on the PATH.
        /// </summary>
        /// <returns>The host executable path.</returns>
        private static string DotnetHost()
        {
            string fromEnv = Environment.GetEnvironmentVariable("DOTNET_HOST_PATH");
            if (!string.IsNullOrEmpty(fromEnv) && File.Exists(fromEnv))
                return fromEnv;
            string exe = RuntimeInformation.IsOSPlatform(OSPlatform.Windows) ? "dotnet.exe" : "dotnet";
            // <root>/shared/Microsoft.NETCore.App/<version>/ -> <root>/dotnet
            var fw = new DirectoryInfo(RuntimeEnvironment.GetRuntimeDirectory());
            DirectoryInfo root = fw.Parent?.Parent?.Parent;
            if (root != null && File.Exists(Path.Combine(root.FullName, exe)))
                return Path.Combine(root.FullName, exe);
            return exe;
        }
    }
}
