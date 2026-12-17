using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Fuzz.Cpu
{
    /// <summary>
    ///     Proves the CPU profile runner can fail: a child that is not in the profile it was started for, and a child in
    ///     which a test fails, are both reported as not clean. Without these the profile replays could pass vacuously
    ///     (a parser that never sees a failure, a guard that never runs).
    /// </summary>
    /// <remarks>
    ///     Each test starts one short child (the guard tests only, a few seconds). The class carries the
    ///     <see cref="CpuProfileReplayTests.Category"/> category, so a profile child never runs it (no recursion), and is
    ///     its own class so that running it does not start the full profile replays of <see cref="CpuProfileReplayTests"/>.
    /// </remarks>
    [TestClass]
    public class CpuProfileRunnerSelfTests
    {
        /// <summary>The filter that runs only the guard class in a self-test child.</summary>
        private static readonly string GuardOnly = $"FullyQualifiedName~{typeof(CpuProfileGuardTests).FullName}";

        /// <summary>
        ///     A child started for a profile name the table does not know fails its identity guard, and the runner reports
        ///     it as not in its profile and not clean.
        /// </summary>
        /// <exception cref="AssertFailedException">The runner reported the child as clean or its guard as passed.</exception>
        /// <exception cref="AssertInconclusiveException">This process is itself a profile child.</exception>
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        [TestCategory(CpuProfileReplayTests.Category)]
        public void AChildOutsideItsProfile_IsNotClean()
        {
            if (CpuProfiles.Requested != null)
                Assert.Inconclusive("inside a profile child");
            // No variables, so the child runs the host's own configuration, under a name the guard cannot find.
            var unknown = new CpuProfile("selftest-unknown", RuntimeInformation.ProcessArchitecture, "",
                vectorBits: -1, on: "", off: "", needsHost: "", realCpus: "none (the runner's self-test)");
            CpuProfileRun run = CpuProfileChild.Replay(unknown, WorkRoot(), filterOverride: GuardOnly);
            Assert.IsFalse(run.GuardPassed, run.Report());
            Assert.IsFalse(run.Clean, run.Report());
            Assert.IsTrue(run.Failures.Any(f => f.Test.StartsWith(nameof(CpuProfileGuardTests.ThisProcess_IsInTheCpuProfileItWasStartedFor),
                StringComparison.Ordinal)), run.Report());
        }

        /// <summary>
        ///     A child in its profile whose test fails is reported as not clean, with the failed test named — while its guard
        ///     still passes (so the failure is the test's, not the profile's).
        /// </summary>
        /// <exception cref="AssertFailedException">The runner missed the failure or blamed the profile.</exception>
        /// <exception cref="AssertInconclusiveException">This process is itself a profile child, or no profile describes it.</exception>
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        [TestCategory(CpuProfileReplayTests.Category)]
        public void AFailingTestInAChild_IsNotClean()
        {
            if (CpuProfiles.Requested != null)
                Assert.Inconclusive("inside a profile child");
            CpuProfile host = CpuProfiles.Current();
            if (host == null)
                Assert.Inconclusive("no CPU profile describes this host, so a child cannot be started in a known profile");
            CpuProfileRun run = CpuProfileChild.Replay(host, WorkRoot(), filterOverride: GuardOnly,
                extraVariables: new Dictionary<string, string> { [CpuProfileGuardTests.FailSwitch] = "1" });
            Assert.IsTrue(run.GuardPassed, run.Report());
            Assert.IsFalse(run.Clean, run.Report());
            Assert.IsTrue(run.Failures.Any(f => f.Test.StartsWith(nameof(CpuProfileGuardTests.FailsWhenTheRunnerAsks),
                StringComparison.Ordinal)), run.Report());
        }

        /// <summary>A fresh directory under the temp folder for one self-test's child.</summary>
        /// <returns>The directory path (created).</returns>
        private static string WorkRoot()
        {
            string dir = Path.Combine(Path.GetTempPath(), "numsharp-cpu-profiles", "selftest-" + Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(dir);
            return dir;
        }
    }
}
