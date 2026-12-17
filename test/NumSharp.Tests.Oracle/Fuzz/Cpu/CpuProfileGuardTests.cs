using System;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Fuzz.Cpu
{
    /// <summary>
    ///     Proves that a run started for a CPU profile really runs in it, so a profile replay can never pass on the wrong
    ///     path because the runtime ignored a switch.
    /// </summary>
    /// <remarks>
    ///     Runs in every oracle run (category FuzzMatrix). In a profile child (<see cref="CpuProfiles.RequestVariable"/> set)
    ///     it fails when the process's identity differs from the profile's; in an ordinary run it only records which profile
    ///     the host is, which is the profile the ordinary replay covered.
    /// </remarks>
    [TestClass]
    public class CpuProfileGuardTests
    {
        /// <summary>The MSTest context, used to write the identity line into the test output.</summary>
        public TestContext TestContext { get; set; }

        /// <summary>
        ///     The process is in the profile it was started for: same architecture, <c>VectorBits</c>, and instruction sets on
        ///     and off.
        /// </summary>
        /// <exception cref="AssertFailedException">A profile child whose identity differs from its profile (a switch the
        ///     runtime ignored or grouped differently), or one started for an unknown profile name.</exception>
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void ThisProcess_IsInTheCpuProfileItWasStartedFor()
        {
            string identity = CpuIdentity.Describe();
            string requested = CpuProfiles.Requested;
            if (requested == null)
            {
                // Ordinary run: nothing was requested, so record which profile the host is (null = a configuration no
                // profile describes, which is legal: the runner then replays every reachable profile in children).
                CpuProfile host = CpuProfiles.Current();
                TestContext.WriteLine($"host profile: {host?.Name ?? "(none of the profiles)"} | {identity}");
                return;
            }

            CpuProfile profile;
            try
            {
                profile = CpuProfiles.Find(requested);
            }
            catch (ArgumentException e)
            {
                Assert.Fail(e.Message);
                return;
            }

            string mismatch = profile.Mismatch();
            TestContext.WriteLine($"requested profile: {profile.Name} ({profile.VariablesText()}) | {identity}");
            Assert.IsNull(mismatch,
                $"started for CPU profile {profile.Name} with {profile.VariablesText()}, but this process differs: {mismatch}. " +
                $"Identity: {identity}. The runtime ignored or regrouped a switch; fix the profile's variables in CpuProfiles.All.");
        }

        /// <summary>
        ///     The environment variable that makes <see cref="FailsWhenTheRunnerAsks"/> fail, set only by the runner's
        ///     self-test (<see cref="CpuProfileRunnerSelfTests"/>) in a child it starts for that purpose.
        /// </summary>
        internal const string FailSwitch = "NUMSHARP_CPU_PROFILE_SELFTEST_FAIL";

        /// <summary>
        ///     Passes in every ordinary and profile run; fails only in a child started with <see cref="FailSwitch"/>, which
        ///     is how the runner's self-test proves that a failing test in a child fails that child's profile row.
        /// </summary>
        /// <exception cref="AssertFailedException">Always, when <see cref="FailSwitch"/> is set (by design).</exception>
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void FailsWhenTheRunnerAsks()
        {
            if (Environment.GetEnvironmentVariable(FailSwitch) == "1")
                Assert.Fail("failing on purpose: the CPU profile runner's self-test asked this child to fail");
        }

        /// <summary>
        ///     The environment variable that makes <see cref="HangsWhenTheRunnerAsks"/> hang, set only by the runner's
        ///     self-test (<see cref="CpuProfileRunnerSelfTests"/>) in a child it starts with a short hang blame.
        /// </summary>
        internal const string HangSwitch = "NUMSHARP_CPU_PROFILE_SELFTEST_HANG";

        /// <summary>
        ///     Passes at once in every ordinary and profile run; blocks forever only in a child started with
        ///     <see cref="HangSwitch"/>, which is how the runner's self-test proves that a hung test in a child is cut off by
        ///     VSTest's hang blame and NAMED in the profile's report (a child that hung once on net10.0 under x64-scalar, on
        ///     2026-12-17, left nothing but a 60-minute timeout).
        /// </summary>
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void HangsWhenTheRunnerAsks()
        {
            if (Environment.GetEnvironmentVariable(HangSwitch) == "1")
                System.Threading.Thread.Sleep(System.Threading.Timeout.Infinite);   // the child's hang blame ends the test host
        }
    }
}
