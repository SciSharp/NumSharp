using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Fuzz.Cpu
{
    /// <summary>
    ///     The oracle under every CPU profile this machine can reach: one test per profile, each a child test run of this
    ///     assembly started in that profile (<see cref="CpuProfileChild"/>), held to the same committed corpus.
    /// </summary>
    /// <remarks>
    ///     <para>
    ///         Why: NumSharp picks its kernels per process from the CPU (<c>VectorBits</c> 512 / 256 / 128 / 0 and about 350
    ///         <c>Avx2</c> / <c>Avx</c> / <c>Fma</c> / <c>Sse*</c> / <c>Avx512F</c> branches), so an ordinary run proves only
    ///         the host's own path. The owner's rule (2026-12-17): every path must reproduce the ONE reference corpus, and
    ///         a profile that diverges is a NumSharp bug in that path, fixed or pinned, never excused.
    ///     </para>
    ///     <para>
    ///         Coverage follows the host (the owner's "runner lottery"): an x64 AVX2 machine replays six x64 profiles, an
    ///         AVX-512 machine (a CI runner that happens to have it, or worker2) adds the two AVX-512 ones, and an arm64
    ///         machine replays arm64 with and without SIMD. A profile the host cannot reach reports Inconclusive with the
    ///         reason, never a silent pass; <see cref="CoveredProfiles_AreListed"/> prints the whole picture for the run.
    ///     </para>
    ///     <para>
    ///         The children start when this class initializes, at most <see cref="Parallelism"/> at a time and the slowest first,
    ///         and the per-profile tests wait for their own child. The rest of the suite waits with them, because its tests run
    ///         one after the other: that is why CI replays the profiles in jobs of their own (<c>oracle-cpu-profiles</c> in
    ///         <c>build-and-release.yml</c>), beside the ordinary run and not after it.
    ///         Environment knobs: <c>NUMSHARP_CPU_PROFILES</c> (<c>none</c>, or a comma list of profile names),
    ///         <c>NUMSHARP_CPU_PROFILE_HOST</c> (<see cref="HostVariable"/>), <c>NUMSHARP_CPU_PROFILE_PARALLEL</c>,
    ///         <c>NUMSHARP_CPU_PROFILE_FILTER</c> and <c>NUMSHARP_CPU_PROFILE_TIMEOUT_MINUTES</c> (see
    ///         <see cref="CpuProfileChild"/>).
    ///     </para>
    /// </remarks>
    [TestClass]
    public class CpuProfileReplayTests
    {
        /// <summary>The test category of the profile replays; children exclude it so they never recurse.</summary>
        public const string Category = "CpuProfileReplay";

        /// <summary>
        ///     The environment variable (<c>1</c>) that replays the host's own profile in a child as well.
        /// </summary>
        /// <remarks>
        ///     Set it for a run of this category alone, as CI's replay jobs are. Such a run has no ordinary tests beside it that would
        ///     cover the host's profile, and the run that has them is on another machine, which may have another CPU: one of CI's
        ///     runners has AVX-512, the next has not.
        /// </remarks>
        internal const string HostVariable = "NUMSHARP_CPU_PROFILE_HOST";

        /// <summary>The children's runs by profile name; filled by <see cref="StartChildren"/>.</summary>
        private static readonly Dictionary<string, Task<CpuProfileRun>> Runs = new(StringComparer.Ordinal);

        /// <summary>Cancels the children when the class is torn down early.</summary>
        private static readonly CancellationTokenSource Cancel = new();

        /// <summary>The directory the children write under (one subdirectory per profile).</summary>
        private static string _workRoot;

        /// <summary>The MSTest context: output lines and the children's TRX / log attachments.</summary>
        public TestContext TestContext { get; set; }

        /// <summary>One data row per profile, by name, in <see cref="CpuProfiles.All"/> order.</summary>
        public static IEnumerable<object[]> Profiles => CpuProfiles.All.Select(p => new object[] { p.Name });

        /// <summary>
        ///     How many children run at once: <c>NUMSHARP_CPU_PROFILE_PARALLEL</c>, else the logical CPU count capped at 6.
        /// </summary>
        /// <remarks>
        ///     A child's test host is mostly single-threaded (the oracle suite runs its tests serially), so one child per
        ///     logical CPU keeps a 4-vCPU CI runner busy without oversubscribing it much; the parent itself only waits while
        ///     the children run. Each child takes about 2.2 GB, which the cap keeps within a 16 GB runner.
        /// </remarks>
        internal static int Parallelism =>
            int.TryParse(Environment.GetEnvironmentVariable("NUMSHARP_CPU_PROFILE_PARALLEL"), out int n) && n > 0
                ? n
                : Math.Clamp(Environment.ProcessorCount, 1, 6);

        /// <summary>
        ///     Starts one child per profile that this host can reach, that this process is not already in, and that
        ///     <c>NUMSHARP_CPU_PROFILES</c> selects.
        /// </summary>
        /// <param name="context">The class's MSTest context (unused).</param>
        /// <remarks>
        ///     Nothing starts inside a profile child (no recursion) or when the class is filtered out of the run, because
        ///     MSTest calls this only before one of the class's tests runs. The narrowest profiles start first. They take
        ///     longest, the ones without SIMD because they also run the sweeps, and a slow child that starts last runs alone at
        ///     the end while the other processors wait for it.
        /// </remarks>
        [ClassInitialize]
        public static void StartChildren(TestContext context)
        {
            if (CpuProfiles.Requested != null)
                return;
            _workRoot = Path.Combine(Path.GetTempPath(), "numsharp-cpu-profiles",
                $"{DateTime.UtcNow:yyyyMMdd-HHmmss}-{Environment.ProcessId}");
            Directory.CreateDirectory(_workRoot);

            // CpuProfiles.All runs from the widest profile to the one without SIMD, per architecture.
            var waiting = new ConcurrentQueue<CpuProfile>(CpuProfiles.All.Where(p => Verdict(p) == null).Reverse());
            var results = waiting.ToDictionary(p => p.Name,
                _ => new TaskCompletionSource<CpuProfileRun>(TaskCreationOptions.RunContinuationsAsynchronously));
            foreach (var (name, result) in results)
                Runs[name] = result.Task;
            for (int i = Math.Min(Parallelism, waiting.Count); i > 0; i--)
                // LongRunning: a worker blocks its thread for as long as its children run; the pool must not starve on them.
                Task.Factory.StartNew(() =>
                {
                    while (!Cancel.IsCancellationRequested && waiting.TryDequeue(out CpuProfile profile))
                        try
                        {
                            results[profile.Name].SetResult(CpuProfileChild.Replay(profile, _workRoot, Cancel.Token));
                        }
                        catch (Exception e)
                        {
                            // The profile's own test reports it; the worker goes on with the next profile.
                            results[profile.Name].SetException(e);
                        }
                }, CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);
        }

        /// <summary>Kills any child still running when the class is torn down (an aborted or interrupted run).</summary>
        [ClassCleanup]
        public static void StopChildren() => Cancel.Cancel();

        /// <summary>
        ///     The oracle passes in a child run started in <paramref name="profile"/>: the identity guard confirms the child
        ///     really is in the profile, and every test it ran passed.
        /// </summary>
        /// <param name="profile">The profile's name (a <see cref="Profiles"/> row).</param>
        /// <exception cref="AssertFailedException">The child failed a test, crashed, timed out, or was not in its profile;
        ///     the message lists the failed tests and the paths of the child's TRX and log (also attached to this result).</exception>
        /// <exception cref="AssertInconclusiveException">The profile is the one this run is in (covered in-process), is not
        ///     reachable on this host, was not selected, or this is itself a profile child.</exception>
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        [TestCategory(Category)]
        [DynamicData(nameof(Profiles))]
        public void TheOracle_PassesUnder(string profile)
        {
            CpuProfile p = CpuProfiles.Find(profile);
            string verdict = Verdict(p);
            if (verdict == InProcess)
            {
                // This run IS the profile: the rest of this suite replays the corpus in it, in this process.
                TestContext.WriteLine($"{p.Name}: covered in-process by this run ({CpuIdentity.Describe()})");
                return;
            }
            if (verdict != null)
                Assert.Inconclusive($"{p.Name}: {verdict}");

            CpuProfileRun run = Runs[p.Name].GetAwaiter().GetResult();
            TestContext.WriteLine(run.Report(int.MaxValue));
            if (!run.Clean)
            {
                // Attach what the child left so CI's uploaded test results carry it (the temp directory does not survive).
                if (run.TrxPath != null)
                    TestContext.AddResultFile(run.TrxPath);
                TestContext.AddResultFile(run.LogPath);
            }
            Assert.IsTrue(run.Clean, run.Report());
        }

        /// <summary>
        ///     Lists, for this run, which profile each CPU path was covered by: in-process, a child (with its result), or not
        ///     at all and why. Always passes; it is the record of what the "runner lottery" drew.
        /// </summary>
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        [TestCategory(Category)]
        public void CoveredProfiles_AreListed()
        {
            var sb = new StringBuilder();
            sb.AppendLine($"host: {CpuIdentity.Describe()}");
            foreach (CpuProfile p in CpuProfiles.All)
            {
                string verdict = Verdict(p);
                string line = verdict switch
                {
                    InProcess => "covered in-process",
                    null => Runs.TryGetValue(p.Name, out var t) && t.IsCompletedSuccessfully
                        ? (t.Result.Clean ? $"replayed in a child: clean ({t.Result.Elapsed.TotalMinutes:F1} min)"
                                          : $"replayed in a child: FAILED ({t.Result.Failures.Count} tests)")
                        : "replayed in a child (still running or failed to start)",
                    _ => "NOT covered: " + verdict,
                };
                sb.AppendLine($"  {p.Name,-13} {line}");
            }
            TestContext.WriteLine(sb.ToString());
        }

        /// <summary>The verdict text of a profile that this process already is (see <see cref="Verdict"/>).</summary>
        private const string InProcess = "in-process";

        /// <summary>
        ///     Whether a profile needs a child: <see langword="null"/> when it does, <see cref="InProcess"/> when this run is
        ///     already in it (unless <see cref="HostVariable"/> asks for a child), otherwise the reason it is not replayed here.
        /// </summary>
        /// <param name="p">The profile.</param>
        /// <returns>The verdict.</returns>
        private static string Verdict(CpuProfile p)
        {
            if (CpuProfiles.Requested != null)
                return $"this process is itself the child for {CpuProfiles.Requested}; the parent run replays the profiles";
            if (p.Mismatch() == null && Environment.GetEnvironmentVariable(HostVariable) != "1")
                return InProcess;
            if (!p.ReachableFrom(CpuIdentity.SupportedIsas))
                return $"not reachable on this host (needs {p.Architecture}" +
                       (p.NeedsHost.Count > 0 ? " with " + string.Join(" ", p.NeedsHost) : "") +
                       (p.MaxRuntimeMajor != int.MaxValue ? $" on .NET {p.MaxRuntimeMajor} or older" : "") +
                       $"; this is {System.Runtime.InteropServices.RuntimeInformation.ProcessArchitecture} .NET {Environment.Version})";
            string selection = Environment.GetEnvironmentVariable("NUMSHARP_CPU_PROFILES");
            if (!string.IsNullOrWhiteSpace(selection))
            {
                var names = selection.Split(new[] { ',', ' ', ';' }, StringSplitOptions.RemoveEmptyEntries);
                if (!names.Contains(p.Name, StringComparer.Ordinal))
                    return $"not selected by NUMSHARP_CPU_PROFILES={selection}";
            }
            return null;
        }
    }
}
